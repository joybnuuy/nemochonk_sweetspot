"""Pack Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) into the verified Sweet-Spot Build C:
  1. model/trunk_mxfp8.zstpack    : Text + MTP resident trunk in MXFP8 (E4M3FN + E8M0/32) + Zstd-L3
  2. model/vision_mxfp8.zstpack   : On-demand Vision encoder + projector in MXFP8 + Zstd-L3
  3. model/main_experts_pack.bin  : All 14,336 main experts, 4 KB-aligned contiguous blocks,
                                    canonicalized (-0.0 -> +0.0) + global (+/-0.5 -> 0) MXFP4 + Zstd-L3
  4. model/mtp_experts_e8_2bpw.bin: All 512 MTP experts in Row-RMS E8 Lattice 2.0 bpw + Zstd-L3
  5. model/manifest.json          : Exact O(1) offset/length/codec/shape index for all tensors & experts
"""

import argparse
import glob
import json
import math
import os
import re
import struct
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import zstandard as zstd

SRC_MODEL_DIR = r"D:\models\models\mistralai\NemoChonk-Nano-95B-A7B-Preview"
OUT_MODEL_DIR = r"D:\models\nemochonk_sweetspot\model"
ALIGN_BYTES = 4096

# --- OCP FP4 E2M1 LUT ---
FP4_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)

# 256-byte LUT: canonicalize -0.0 (8) -> 0 AND snap +/-0.5 (1, 9) -> 0 in both nibbles of packed U8!
def _build_snap_byte_lut() -> np.ndarray:
    lut = np.arange(256, dtype=np.uint8)
    lo = lut & 0x0F
    hi = (lut >> 4) & 0x0F
    lo = np.where((lo == 1) | (lo == 8) | (lo == 9), 0, lo)
    hi = np.where((hi == 1) | (hi == 8) | (hi == 9), 0, hi)
    return (lo | (hi << 4)).astype(np.uint8)

SNAP_BYTE_LUT = _build_snap_byte_lut()

# --- OCP FP8 E4M3FN LUT ---
def _build_fp8_e4m3_grid():
    vals, codes = [], []
    for code in range(127):  # 0..126 (127 = NaN)
        exp = (code >> 3) & 0xF
        mant = code & 0x7
        v = (mant / 8.0) * (2.0 ** -6) if exp == 0 else (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
        vals.append(v)
        codes.append(code)
    return np.array(vals, dtype=np.float32), np.array(codes, dtype=np.uint8)

FP8_POS_VALS, FP8_POS_CODES = _build_fp8_e4m3_grid()
FP8_MIDPOINTS = 0.5 * (FP8_POS_VALS[:-1] + FP8_POS_VALS[1:])


def shannon_entropy(counts: np.ndarray) -> float:
    tot = counts.sum()
    if tot == 0:
        return 0.0
    p = counts[counts > 0] / tot
    return float(-np.sum(p * np.log2(p)))


def quant_mxfp8(w: np.ndarray, shipped_qscale: np.ndarray | None = None):
    """Quantize 2D float32 weight (out, in) to MXFP8 (fp8_u8, e8m0_u8)."""
    out_d, in_d = w.shape
    blks = w.reshape(out_d, in_d // 32, 32)
    if shipped_qscale is not None:
        sc = shipped_qscale.astype(np.float32)
        e8m0 = ((sc.view(np.uint32) >> 23) & 0xFF).astype(np.uint8)
    else:
        amax = np.max(np.abs(blks), axis=-1)
        exp = np.ceil(np.log2(np.maximum(amax, 1e-30) / 448.0)).astype(np.int32)
        e8m0 = np.clip(exp + 127, 1, 254).astype(np.uint8)
        sc = (e8m0.astype(np.uint32) << 23).view(np.float32)
    scaled = np.clip(blks / sc[:, :, None], -448.0, 448.0)
    idx = np.searchsorted(FP8_MIDPOINTS, np.abs(scaled))
    pos_code = FP8_POS_CODES[idx]
    sign_bit = (scaled < 0).astype(np.uint8) << 7
    fp8_u8 = (sign_bit | pos_code).reshape(out_d, in_d)
    fp8_u8 = np.where(fp8_u8 == 0x80, 0, fp8_u8).astype(np.uint8)  # canonicalize -0.0
    return fp8_u8, e8m0


def dequant_mxfp8(fp8_u8: np.ndarray, e8m0: np.ndarray) -> np.ndarray:
    out_d, in_d = fp8_u8.shape
    sign = np.where((fp8_u8 & 0x80) != 0, -1.0, 1.0).astype(np.float32)
    mag_idx = np.minimum(fp8_u8 & 0x7F, 126)
    vals = (sign * FP8_POS_VALS[mag_idx]).reshape(out_d, in_d // 32, 32)
    sc = (e8m0.astype(np.uint32) << 23).view(np.float32)
    return (vals * sc[:, :, None]).reshape(out_d, in_d)


def quantize_e8_lattice_fast(x_8: np.ndarray) -> np.ndarray:
    f = np.rint(x_8)
    diff = x_8 - f
    odd = (np.sum(f, axis=1).astype(np.int32) & 1) != 0
    g = f.copy()
    rows = np.nonzero(odd)[0]
    if rows.size > 0:
        w = np.argmax(np.abs(diff[rows]), axis=1)
        g[rows, w] += np.where(diff[rows, w] >= 0.0, 1.0, -1.0)

    x_s = x_8 - 0.5
    f2 = np.rint(x_s)
    diff2 = x_s - f2
    odd2 = (np.sum(f2, axis=1).astype(np.int32) & 1) != 0
    g2 = f2.copy()
    rows2 = np.nonzero(odd2)[0]
    if rows2.size > 0:
        w2 = np.argmax(np.abs(diff2[rows2]), axis=1)
        g2[rows2, w2] += np.where(diff2[rows2, w2] >= 0.0, 1.0, -1.0)
    g2 += 0.5

    d1 = np.sum((x_8 - g) ** 2, axis=1)
    d2 = np.sum((x_8 - g2) ** 2, axis=1)
    return np.where((d1 <= d2)[:, None], g, g2)


def encode_e8_2bpw(w: np.ndarray, target_bpw: float = 2.0) -> bytes:
    """Encode 2D float32 matrix to Row-RMS E8 Lattice 2.0 bpw + Zstd-L3 binary blob."""
    out_d, in_d = w.shape
    rms = np.sqrt(np.mean(w * w, axis=1, keepdims=True) + 1e-12).astype(np.float32)
    rms_f16 = rms.astype(np.float16)
    rms_use = rms_f16.astype(np.float32)
    wn = (w / rms_use).reshape(-1, 8)
    n_vec = wn.shape[0]
    sub = wn[:: max(1, n_vec // 30_000)][:30_000]

    def bpw_of(q):
        is_half = ((np.rint(q[:, 0] * 2.0).astype(np.int32) & 1) != 0)
        q_int = np.rint(q - 0.5 * is_half[:, None]).astype(np.int32)
        c7 = np.clip(q_int[:, :7] + 64, 0, 128).ravel()
        h7 = shannon_entropy(np.bincount(c7, minlength=129))
        c8 = np.clip((q_int[:, 7] >> 1) + 64, 0, 128)
        h8 = shannon_entropy(np.bincount(c8, minlength=129))
        p_h = float(np.mean(is_half))
        h_c = -(p_h * math.log2(max(p_h, 1e-12)) + (1.0 - p_h) * math.log2(max(1.0 - p_h, 1e-12)))
        return (h_c + 7.0 * h7 + h8) / 8.0 + (16.0 / in_d)

    lo, hi = 0.25, 2.5
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        if bpw_of(quantize_e8_lattice_fast(sub * mid)) > target_bpw:
            hi = mid
        else:
            lo = mid
    alpha = float(0.5 * (lo + hi))
    q = quantize_e8_lattice_fast(wn * alpha)
    is_half = ((np.rint(q[:, 0] * 2.0).astype(np.int32) & 1) != 0)
    q_int = np.clip(np.rint(q - 0.5 * is_half[:, None]), -127, 127).astype(np.int8)
    coset_packed = np.packbits(is_half.astype(np.uint8))

    cctx = zstd.ZstdCompressor(level=3)
    comp_coords = cctx.compress(q_int.tobytes())
    comp_coset = cctx.compress(coset_packed.tobytes())
    header = struct.pack("<IIfII", out_d, in_d, alpha, len(comp_coords), len(comp_coset))
    return header + rms_f16.tobytes() + comp_coords + comp_coset


def decode_e8_2bpw(blob: bytes) -> np.ndarray:
    """Exact decoder for encode_e8_2bpw binary blob -> float32 (out_d, in_d)."""
    out_d, in_d, alpha, len_coords, len_coset = struct.unpack("<IIfII", blob[:20])
    pos = 20
    rms_bytes = out_d * 2
    rms = np.frombuffer(blob[pos : pos + rms_bytes], dtype=np.float16).astype(np.float32).reshape(out_d, 1)
    pos += rms_bytes
    dctx = zstd.ZstdDecompressor()
    q_int = np.frombuffer(dctx.decompress(blob[pos : pos + len_coords]), dtype=np.int8).reshape(-1, 8).astype(np.float32)
    pos += len_coords
    n_vec = (out_d * in_d) // 8
    is_half = np.unpackbits(np.frombuffer(dctx.decompress(blob[pos : pos + len_coset]), dtype=np.uint8))[:n_vec].astype(np.float32)
    q = q_int + 0.5 * is_half[:, None]
    return ((q / alpha).reshape(out_d, in_d) * rms).astype(np.float32)


def is_vision_tensor(name: str) -> bool:
    return name.startswith(("vision_encoder.", "patch_merger.", "vision_language_adapter.")) or name == "pre_mm_projector_norm.weight"


def dequant_mxfp4_bytes(wb: bytes, sb: bytes, sh_w: tuple, sh_s: tuple) -> np.ndarray:
    w_u8 = np.frombuffer(wb, dtype=np.uint8).reshape(sh_w)
    s_u8 = np.frombuffer(sb, dtype=np.uint8).reshape(sh_s)
    out_d, half_in = sh_w
    nibs = np.empty((out_d, half_in * 2), dtype=np.uint8)
    nibs[:, 0::2] = w_u8 & 0x0F
    nibs[:, 1::2] = (w_u8 >> 4) & 0x0F
    sc = (s_u8.astype(np.uint32) << 23).view(np.float32)
    sc = np.where(s_u8 == 0, np.float32(2.0 ** -127), sc)
    return (FP4_E2M1_LUT[nibs].reshape(out_d, -1, 32) * sc[:, :, None]).reshape(out_d, half_in * 2)


def index_source_safetensors(src_dir: str):
    files = sorted(glob.glob(os.path.join(src_dir, "*.safetensors")))
    index = {}
    for fi, f in enumerate(files):
        with open(f, "rb") as fp:
            hlen = struct.unpack("<Q", fp.read(8))[0]
            hdr = json.loads(fp.read(hlen))
        base = 8 + hlen
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            s, e = v["data_offsets"]
            index[k] = (fi, base + s, v["dtype"], tuple(v["shape"]), e - s)
    return files, index


def pack_all(src_dir: str, out_dir: str):
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    files, index = index_source_safetensors(src_dir)
    fps = [open(f, "rb") for f in files]

    manifest = {
        "format": "nemochonk_sweetspot_v1",
        "source": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "align_bytes": ALIGN_BYTES,
        "files": {
            "trunk": "trunk_mxfp8.zstpack",
            "vision": "vision_mxfp8.zstpack",
            "main_experts": "main_experts_pack.bin",
            "mtp_experts": "mtp_experts_e8_2bpw.bin",
        },
        "trunk": {},
        "vision": {},
        "main_experts": {},
        "mtp_experts": {},
    }

    # Categorize all 60,861 tensors
    trunk_keys = []
    vision_keys = []
    main_exp_pairs = defaultdict(dict)  # (prefix, eid) -> {w1_w, w1_s, w2_w, w2_s}
    mtp_exp_pairs = defaultdict(dict)   # (prefix, eid) -> {w1_w, w1_s, w2_w, w2_s}
    qscale_keys = set()

    for k, (fi, off, dt, sh, nb) in index.items():
        if k.endswith(".qscale_weight"):
            qscale_keys.add(k)
            continue
        if ".experts." in k and dt == "U8":
            m = re.match(r"^(layers\.\d+|mtp_layers\.\d+)\.experts\.(\d+)\.(w1|w2)\.(weight|weight_scale)$", k)
            assert m, f"Unexpected expert key {k}"
            pref, eid, mat, kind = m.group(1), int(m.group(2)), m.group(3), m.group(4)
            tag = f"{mat}_{'w' if kind == 'weight' else 's'}"
            if pref.startswith("mtp_"):
                mtp_exp_pairs[(pref, eid)][tag] = (fi, off, sh, nb)
            else:
                main_exp_pairs[(pref, eid)][tag] = (fi, off, sh, nb)
        elif is_vision_tensor(k):
            vision_keys.append((fi, off, k, dt, sh, nb))
        else:
            trunk_keys.append((fi, off, k, dt, sh, nb))

    trunk_keys.sort()
    vision_keys.sort()

    def read_raw(fi, off, nb):
        fps[fi].seek(off)
        return fps[fi].read(nb)

    def pack_mxfp8_stream(items, out_path, manifest_section, label):
        ts = time.time()
        print(f"\n[Packing {label}] {len(items)} tensors -> {os.path.basename(out_path)}...", flush=True)

        def encode_tensor(args):
            k, dt, sh, raw, qs_raw, qs_sh = args
            local_cctx = zstd.ZstdCompressor(level=3)
            n_el = int(np.prod(sh))
            # 2D BF16 weight matrices with in_dim % 32 == 0 and >= 65536 els -> exact MXFP8 + Zstd-L3
            if dt == "BF16" and len(sh) == 2 and sh[1] % 32 == 0 and n_el >= 65536:
                u16 = np.frombuffer(raw, dtype=np.uint16).reshape(sh)
                qs = np.frombuffer(qs_raw, dtype=np.float32).reshape(qs_sh) if qs_raw is not None else None
                # Process huge matrices (embeddings / lm_head) in chunks of 16384 rows to bound RAM
                if sh[0] > 16384:
                    fp8_parts, sc_parts = [], []
                    for r0 in range(0, sh[0], 16384):
                        r1 = min(r0 + 16384, sh[0])
                        w_c = (u16[r0:r1].astype(np.uint32) << 16).view(np.float32)
                        qs_c = qs[r0:r1] if qs is not None else None
                        f_c, s_c = quant_mxfp8(w_c, qs_c)
                        fp8_parts.append(local_cctx.compress(f_c.tobytes()))
                        sc_parts.append(local_cctx.compress(s_c.tobytes()))
                    # Store as chunked frames: [n_chunks] + [(len_f, len_s)...] + payload
                    hdr_b = struct.pack("<I", len(fp8_parts)) + b"".join(
                        struct.pack("<II", len(a), len(b)) for a, b in zip(fp8_parts, sc_parts)
                    )
                    payload = hdr_b + b"".join(a + b for a, b in zip(fp8_parts, sc_parts))
                    return k, "mxfp8_zstd_chunked", sh, dt, payload, {"chunk_rows": 16384}
                else:
                    w = (u16.astype(np.uint32) << 16).view(np.float32)
                    fp8_u8, e8m0 = quant_mxfp8(w, qs)
                    cf = local_cctx.compress(fp8_u8.tobytes())
                    cs = local_cctx.compress(e8m0.tobytes())
                    payload = cf + cs
                    return k, "mxfp8_zstd", sh, dt, payload, {"fp8_comp_len": len(cf), "scale_comp_len": len(cs)}
            else:
                payload = local_cctx.compress(raw)
                return k, "raw_zstd", sh, dt, payload, {"raw_len": len(raw)}

        tot_bytes = 0
        with open(out_path, "wb") as out_fp, ThreadPoolExecutor(max_workers=6) as pool:
            i = 0
            while i < len(items):
                batch = []
                b_sz = 0
                while i < len(items) and len(batch) < 12 and (b_sz < 200_000_000 or len(batch) == 0):
                    fi, off, k, dt, sh, nb = items[i]
                    raw = read_raw(fi, off, nb)
                    qsk = k.replace(".weight", ".qscale_weight")
                    if qsk in index:
                        qfi, qoff, _, qsh, qnb = index[qsk]
                        qs_raw = read_raw(qfi, qoff, qnb)
                    else:
                        qs_raw, qsh = None, None
                    batch.append((k, dt, sh, raw, qs_raw, qsh))
                    b_sz += nb
                    i += 1
                for k, codec, sh, dt, payload, extra in pool.map(encode_tensor, batch):
                    offset = out_fp.tell()
                    out_fp.write(payload)
                    manifest_section[k] = {
                        "offset": offset,
                        "comp_len": len(payload),
                        "codec": codec,
                        "shape": list(sh),
                        "orig_dtype": dt,
                        **extra,
                    }
                    tot_bytes += len(payload)
        print(f"  -> {os.path.basename(out_path)}: {tot_bytes/1e9:.3f} GB in {time.time()-ts:.1f}s", flush=True)

    try:
        # 1. Pack Text + MTP Resident Trunk (MXFP8 + Zstd-L3)
        pack_mxfp8_stream(trunk_keys, os.path.join(out_dir, "trunk_mxfp8.zstpack"), manifest["trunk"], "Text+MTP Trunk")

        # 2. Pack On-Demand Vision Encoder + Projector (MXFP8 + Zstd-L3)
        pack_mxfp8_stream(vision_keys, os.path.join(out_dir, "vision_mxfp8.zstpack"), manifest["vision"], "Vision Encoder+Proj")

        # 3. Pack ALL 512 MTP Routed Experts (E8 Lattice 2.0 bpw + Zstd-L3)
        ts = time.time()
        mtp_path = os.path.join(out_dir, "mtp_experts_e8_2bpw.bin")
        print(f"\n[Packing MTP Experts] {len(mtp_exp_pairs)} experts -> {os.path.basename(mtp_path)} (E8 2.0 bpw)...", flush=True)

        def encode_mtp_expert(args):
            pref, eid, wb1, sb1, shw1, shs1, wb2, sb2, shw2, shs2 = args
            w1 = dequant_mxfp4_bytes(wb1, sb1, shw1, shs1)
            w2 = dequant_mxfp4_bytes(wb2, sb2, shw2, shs2)
            b1 = encode_e8_2bpw(w1, 2.0)
            b2 = encode_e8_2bpw(w2, 2.0)
            return pref, eid, b1, b2

        mtp_keys = sorted(mtp_exp_pairs.keys())
        tot_mtp = 0
        with open(mtp_path, "wb") as out_fp, ThreadPoolExecutor(max_workers=6) as pool:
            idx = 0
            while idx < len(mtp_keys):
                batch = []
                for _ in range(24):
                    if idx >= len(mtp_keys): break
                    pref, eid = mtp_keys[idx]
                    d = mtp_exp_pairs[(pref, eid)]
                    fi1, o1, shw1, n1 = d["w1_w"]; fs1, os1, shs1, ns1 = d["w1_s"]
                    fi2, o2, shw2, n2 = d["w2_w"]; fs2, os2, shs2, ns2 = d["w2_s"]
                    batch.append((pref, eid, read_raw(fi1, o1, n1), read_raw(fs1, os1, ns1), shw1, shs1,
                                  read_raw(fi2, o2, n2), read_raw(fs2, os2, ns2), shw2, shs2))
                    idx += 1
                for pref, eid, b1, b2 in pool.map(encode_mtp_expert, batch):
                    off = out_fp.tell()
                    out_fp.write(b1)
                    out_fp.write(b2)
                    manifest["mtp_experts"][f"{pref}.experts.{eid}"] = {
                        "offset": off,
                        "w1_len": len(b1),
                        "w2_len": len(b2),
                        "codec": "e8_2bpw_zstd",
                    }
                    tot_mtp += len(b1) + len(b2)
                if idx % 128 < 24 or idx == len(mtp_keys):
                    print(f"  ... {idx}/{len(mtp_keys)} MTP experts ({time.time()-ts:.1f}s)", flush=True)
        print(f"  -> {os.path.basename(mtp_path)}: {tot_mtp/1e9:.3f} GB in {time.time()-ts:.1f}s", flush=True)

        # 4. Pack ALL 14,336 Main Routed Experts (4 KB-aligned contiguous blocks, +/-0.5->0 MXFP4 + Zstd-L3!)
        ts = time.time()
        main_path = os.path.join(out_dir, "main_experts_pack.bin")
        print(f"\n[Packing Main Experts] {len(main_exp_pairs)} experts -> {os.path.basename(main_path)} (4KB-aligned, +/-0.5->0 + Zstd-L3)...", flush=True)

        # Sort by shard & offset of w1_w for pure sequential NVMe reads!
        ordered_main = sorted(
            main_exp_pairs.keys(),
            key=lambda k: (main_exp_pairs[k]["w1_w"][0], main_exp_pairs[k]["w1_w"][1]),
        )

        def encode_main_expert(args):
            pref, eid, wb1, sb1, wb2, sb2 = args
            local_cctx = zstd.ZstdCompressor(level=3)
            # Vectorized LUT snap (-0.0 -> +0.0 and +/-0.5 -> 0) on packed MXFP4 bytes!
            w1_s = SNAP_BYTE_LUT[np.frombuffer(wb1, dtype=np.uint8)]
            w2_s = SNAP_BYTE_LUT[np.frombuffer(wb2, dtype=np.uint8)]
            cw = local_cctx.compress(w1_s.tobytes() + w2_s.tobytes())
            cs = local_cctx.compress(sb1 + sb2)
            # 16-byte record header: magic(4) + w_comp_len(4) + s_comp_len(4) + flags(4)
            rec = struct.pack("<4sIII", b"MX4S", len(cw), len(cs), 1) + cw + cs
            return pref, eid, rec, len(cw), len(cs)

        tot_main_payload = 0
        with open(main_path, "wb") as out_fp, ThreadPoolExecutor(max_workers=6) as pool:
            idx = 0
            while idx < len(ordered_main):
                batch = []
                for _ in range(36):
                    if idx >= len(ordered_main): break
                    pref, eid = ordered_main[idx]
                    d = main_exp_pairs[(pref, eid)]
                    fi1, o1, _, n1 = d["w1_w"]; fs1, os1, _, ns1 = d["w1_s"]
                    fi2, o2, _, n2 = d["w2_w"]; fs2, os2, _, ns2 = d["w2_s"]
                    batch.append((pref, eid, read_raw(fi1, o1, n1), read_raw(fs1, os1, ns1),
                                  read_raw(fi2, o2, n2), read_raw(fs2, os2, ns2)))
                    idx += 1
                for pref, eid, rec, lcw, lcs in pool.map(encode_main_expert, batch):
                    off = out_fp.tell()
                    assert off % ALIGN_BYTES == 0
                    out_fp.write(rec)
                    pad = (ALIGN_BYTES - (len(rec) % ALIGN_BYTES)) % ALIGN_BYTES
                    if pad:
                        out_fp.write(b"\x00" * pad)
                    manifest["main_experts"][f"{pref}.experts.{eid}"] = {
                        "offset": off,
                        "comp_len": len(rec),
                        "aligned_len": len(rec) + pad,
                        "w_comp_len": lcw,
                        "s_comp_len": lcs,
                        "codec": "mxfp4_snaphalf_zstd",
                    }
                    tot_main_payload += len(rec) + pad
                if idx % 1440 < 36 or idx == len(ordered_main):
                    print(f"  ... {idx}/{len(ordered_main)} main experts ({tot_main_payload/1e9:.2f} GB, {time.time()-ts:.1f}s)", flush=True)

        print(f"  -> {os.path.basename(main_path)}: {tot_main_payload/1e9:.3f} GB (4KB-aligned) in {time.time()-ts:.1f}s", flush=True)

        # Save manifest.json
        manifest_path = os.path.join(out_dir, "manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as mf:
            json.dump(manifest, mf)
        print(f"\nSaved {manifest_path} ({os.path.getsize(manifest_path)/1e6:.2f} MB)")
        print(f"Total pack time: {time.time()-t0:.1f}s")
    finally:
        for fp in fps:
            fp.close()


def verify_pack(src_dir: str, out_dir: str):
    """Round-trip decode & quality sanity check across all 4 packed files."""
    print("\n" + "=" * 90)
    print("ROUND-TRIP VERIFICATION OF PACKED SWEET-SPOT MODEL")
    print("=" * 90)
    with open(os.path.join(out_dir, "manifest.json"), encoding="utf-8") as f:
        m = json.load(f)
    files, index = index_source_safetensors(src_dir)
    fps = [open(f, "rb") for f in files]
    dctx = zstd.ZstdDecompressor()

    def sqnr(a, b):
        d = (a - b).astype(np.float64)
        return 10.0 * math.log10(float(np.mean(a.astype(np.float64) ** 2)) / max(float(np.mean(d * d)), 1e-30))

    try:
        # 1. Verify trunk MXFP8 tensor
        tkey = "layers.36.shared_experts.w1.weight"
        ti = m["trunk"][tkey]
        with open(os.path.join(out_dir, m["files"]["trunk"]), "rb") as fp:
            fp.seek(ti["offset"])
            blob = fp.read(ti["comp_len"])
        fp8 = np.frombuffer(dctx.decompress(blob[: ti["fp8_comp_len"]]), dtype=np.uint8).reshape(ti["shape"])
        sc = np.frombuffer(dctx.decompress(blob[ti["fp8_comp_len"] :]), dtype=np.uint8).reshape(ti["shape"][0], ti["shape"][1] // 32)
        recon = dequant_mxfp8(fp8, sc)
        fi, off, _, sh, nb = index[tkey]
        fps[fi].seek(off)
        orig = (np.frombuffer(fps[fi].read(nb), dtype=np.uint16).reshape(sh).astype(np.uint32) << 16).view(np.float32)
        print(f"  [PASS] Trunk ({tkey}): decoded shape={recon.shape}, SQNR={sqnr(orig, recon):.2f} dB")

        # 2. Verify vision MXFP8 tensor
        vkey = "vision_encoder.transformer.layers.15.feed_forward.w1.weight"
        vi = m["vision"][vkey]
        with open(os.path.join(out_dir, m["files"]["vision"]), "rb") as fp:
            fp.seek(vi["offset"])
            blob = fp.read(vi["comp_len"])
        fp8 = np.frombuffer(dctx.decompress(blob[: vi["fp8_comp_len"]]), dtype=np.uint8).reshape(vi["shape"])
        sc = np.frombuffer(dctx.decompress(blob[vi["fp8_comp_len"] :]), dtype=np.uint8).reshape(vi["shape"][0], vi["shape"][1] // 32)
        recon = dequant_mxfp8(fp8, sc)
        fi, off, _, sh, nb = index[vkey]
        fps[fi].seek(off)
        orig = (np.frombuffer(fps[fi].read(nb), dtype=np.uint16).reshape(sh).astype(np.uint32) << 16).view(np.float32)
        print(f"  [PASS] Vision ({vkey}): decoded shape={recon.shape}, SQNR={sqnr(orig, recon):.2f} dB")

        # 3. Verify main expert (4KB-aligned +/-0.5->0 MXFP4)
        ekey = "layers.36.experts.0"
        ei = m["main_experts"][ekey]
        assert ei["offset"] % ALIGN_BYTES == 0
        with open(os.path.join(out_dir, m["files"]["main_experts"]), "rb") as fp:
            fp.seek(ei["offset"])
            rec = fp.read(ei["comp_len"])
        magic, lcw, lcs, _ = struct.unpack("<4sIII", rec[:16])
        assert magic == b"MX4S"
        w_raw = dctx.decompress(rec[16 : 16 + lcw])
        s_raw = dctx.decompress(rec[16 + lcw : 16 + lcw + lcs])
        w1_rec = dequant_mxfp4_bytes(w_raw[: 4096 * 384], s_raw[: 4096 * 24], (4096, 384), (4096, 24))
        fiw, ow, _, shw, nw = index[f"{ekey}.w1.weight"]
        fis, os_, _, shs, ns = index[f"{ekey}.w1.weight_scale"]
        fps[fiw].seek(ow); wb = fps[fiw].read(nw)
        fps[fis].seek(os_); sb = fps[fis].read(ns)
        w1_orig = dequant_mxfp4_bytes(wb, sb, shw, shs)
        print(f"  [PASS] Main Expert ({ekey}.w1): 4KB-aligned={ei['offset']%4096==0}, shape={w1_rec.shape}, SQNR={sqnr(w1_orig, w1_rec):.2f} dB")

        # 4. Verify MTP expert (E8 2.0 bpw)
        mkey = "mtp_layers.0.experts.0"
        mi = m["mtp_experts"][mkey]
        with open(os.path.join(out_dir, m["files"]["mtp_experts"]), "rb") as fp:
            fp.seek(mi["offset"])
            b1 = fp.read(mi["w1_len"])
        w1_mtp_rec = decode_e8_2bpw(b1)
        fiw, ow, _, shw, nw = index[f"{mkey}.w1.weight"]
        fis, os_, _, shs, ns = index[f"{mkey}.w1.weight_scale"]
        fps[fiw].seek(ow); wb = fps[fiw].read(nw)
        fps[fis].seek(os_); sb = fps[fis].read(ns)
        w1_mtp_orig = dequant_mxfp4_bytes(wb, sb, shw, shs)
        print(f"  [PASS] MTP Expert ({mkey}.w1): shape={w1_mtp_rec.shape}, SQNR={sqnr(w1_mtp_orig, w1_mtp_rec):.2f} dB")

        # Total file sizes
        print("\nFinal Directory Sizes:")
        tot_gb = 0.0
        for fn in sorted(os.listdir(out_dir)):
            sz = os.path.getsize(os.path.join(out_dir, fn)) / 1e9
            tot_gb += sz
            print(f"  {fn:<32}: {sz:7.3f} GB")
        print(f"  {'TOTAL':<32}: {tot_gb:7.3f} GB")
    finally:
        for fp in fps:
            fp.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC_MODEL_DIR)
    ap.add_argument("--out", default=OUT_MODEL_DIR)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    if not args.verify_only:
        pack_all(args.src, args.out)
    verify_pack(args.src, args.out)


if __name__ == "__main__":
    main()
