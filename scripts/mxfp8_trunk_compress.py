import glob
import heapq
import json
import math
import os
import re
import struct
import time

import numpy as np
import zstandard as zstd

MODEL_DIR = r"D:\models\models\mistralai\NemoChonk-Nano-95B-A7B-Preview"

# Exact IEEE/OCP FP8 E4M3FN lookup table (256 values; 0x7F and 0xFF are NaN)
def build_fp8_e4m3_pos_grid():
    vals = []
    codes = []
    for code in range(127):  # 0..126 (127 is NaN)
        exp = (code >> 3) & 0xF
        mant = code & 0x7
        if exp == 0:
            v = (mant / 8.0) * (2.0 ** -6)
        else:
            v = (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
        vals.append(v)
        codes.append(code)
    return np.array(vals, dtype=np.float32), np.array(codes, dtype=np.uint8)

FP8_POS_VALS, FP8_POS_CODES = build_fp8_e4m3_pos_grid()
FP8_MIDPOINTS = 0.5 * (FP8_POS_VALS[:-1] + FP8_POS_VALS[1:])


def shannon_entropy(counts: np.ndarray) -> float:
    tot = counts.sum()
    if tot == 0:
        return 0.0
    p = counts[counts > 0] / tot
    return float(-np.sum(p * np.log2(p)))


def huffman_avg_bits(counts: np.ndarray) -> float:
    tot = int(counts.sum())
    if tot == 0:
        return 0.0
    nz = [int(c) for c in counts if c > 0]
    if len(nz) == 1:
        return 1.0
    heap = nz[:]
    heapq.heapify(heap)
    bits = 0
    while len(heap) > 1:
        a = heapq.heappop(heap)
        b = heapq.heappop(heap)
        s = a + b
        bits += s
        heapq.heappush(heap, s)
    return bits / tot


def quant_mxfp8(w: np.ndarray, shipped_qscale: np.ndarray | None = None):
    """Exact Mistral MXFP8 (FP8 E4M3FN + E8M0 block-32 along last axis)."""
    out_d, in_d = w.shape
    blks = w.reshape(out_d, in_d // 32, 32)
    if shipped_qscale is not None:
        # Use Mistral's exact shipped F32 power-of-2 qscale_weight!
        sc = shipped_qscale.astype(np.float32)
        bits = sc.view(np.uint32)
        e8m0 = ((bits >> 23) & 0xFF).astype(np.uint8)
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
    # Canonicalize -0.0 (0x80) -> +0.0 (0x00)
    fp8_canon = np.where(fp8_u8 == 0x80, 0, fp8_u8).astype(np.uint8)

    # Reconstruct for SQNR
    recon_abs = FP8_POS_VALS[idx]
    recon = (np.where(scaled < 0, -recon_abs, recon_abs) * sc[:, :, None]).reshape(out_d, in_d)
    diff = recon - w
    sqnr = 10.0 * math.log10(float(np.mean(w * w, dtype=np.float64)) / max(float(np.mean(diff * diff, dtype=np.float64)), 1e-30))
    return fp8_u8, fp8_canon, e8m0, sqnr


def quant_per_channel_fp8(w: np.ndarray):
    """Per-channel FP8 E4M3FN (keeps exponent concentration intact, like ECF8!)."""
    out_d, in_d = w.shape
    amax = np.max(np.abs(w), axis=1, keepdims=True)
    sc = np.where(amax == 0, 1.0, amax / 448.0).astype(np.float32)
    scaled = np.clip(w / sc, -448.0, 448.0)
    idx = np.searchsorted(FP8_MIDPOINTS, np.abs(scaled))
    pos_code = FP8_POS_CODES[idx]
    sign_bit = (scaled < 0).astype(np.uint8) << 7
    fp8_u8 = (sign_bit | pos_code)
    fp8_canon = np.where(fp8_u8 == 0x80, 0, fp8_u8).astype(np.uint8)

    recon_abs = FP8_POS_VALS[idx]
    recon = np.where(scaled < 0, -recon_abs, recon_abs) * sc
    diff = recon - w
    sqnr = 10.0 * math.log10(float(np.mean(w * w, dtype=np.float64)) / max(float(np.mean(diff * diff, dtype=np.float64)), 1e-30))
    return fp8_canon, sqnr


def main():
    t0 = time.time()
    files = sorted(glob.glob(os.path.join(MODEL_DIR, "*.safetensors")))
    index = {}
    for fi, f in enumerate(files):
        with open(f, "rb") as fp:
            hlen = struct.unpack("<Q", fp.read(8))[0]
            hdr = json.loads(fp.read(hlen))
        base = 8 + hlen
        for k, v in hdr.items():
            if k == "__metadata__": continue
            s, e = v["data_offsets"]
            index[k] = (fi, base + s, v["dtype"], tuple(v["shape"]), e - s)

    fps = [open(f, "rb") for f in files]
    cctx = zstd.ZstdCompressor(level=3)

    def read_f32(name, max_rows=None):
        fi, off, dt, sh, nb = index[name]
        fps[fi].seek(off)
        if dt == "BF16":
            if max_rows is not None and len(sh) == 2 and sh[0] > max_rows:
                raw = fps[fi].read(max_rows * sh[1] * 2)
                u16 = np.frombuffer(raw, dtype=np.uint16).reshape(max_rows, sh[1])
            else:
                u16 = np.frombuffer(fps[fi].read(nb), dtype=np.uint16).reshape(sh)
            return (u16.astype(np.uint32) << 16).view(np.float32)
        return np.frombuffer(fps[fi].read(nb), dtype=np.float32).reshape(sh).copy()

    samples = [
        ("GDP attention (3.95 GB)",     "layers.36.attention.wk.weight",          4096, 3.949),
        ("Embeddings (1.61 GB)",        "tok_embeddings.weight",                  8192, 1.611),
        ("LM Head (1.61 GB)",           "output.weight",                          8192, 1.611),
        ("Shared experts (1.41 GB)",    "layers.36.shared_experts.w1.weight",     4096, 1.409),
        ("Dense FFNs (0.60 GB)",        "layers.1.ffn.ffn.w1.weight",             4096, 0.604),
        ("Sparse MQA (0.46 GB)",        "layers.39.attention.wq.weight",          4096, 0.460),
        ("LatentMoE proj (0.35 GB)",    "layers.36.routed_expert_up_proj.weight", 4096, 0.353),
        ("MTP non-expert (0.16 GB)",    "mtp_linear.weight",                      4096, 0.158),
    ]

    print("=" * 124)
    print("COMPRESSIBILITY OF NEMOCHONK'S TRUNK IN MXFP8 (BLOCK-32 E4M3+E8M0) vs PER-CHANNEL FP8 (ECF8-STYLE)")
    print("=" * 124)
    hdr = f"{'Trunk Group (BF16 GB)':<26} | {'MXFP8 SQNR':>10} | {'MX rANS bpw':>11} | {'MX Huff':>7} | {'MX zstd':>7} | {'PC-FP8 SQNR':>11} | {'PC rANS bpw':>11} | {'PC Huff':>7}"
    print(hdr)
    print("-" * len(hdr))

    tot_bf16 = 0.0
    tot_mx_raw = tot_mx_rans = tot_mx_zstd = 0.0
    tot_pc_raw = tot_pc_rans = 0.0

    for label, tname, max_r, gb_bf16 in samples:
        w = read_f32(tname, max_rows=max_r)
        qs_name = tname.replace(".weight", ".qscale_weight")
        qs = read_f32(qs_name)[: w.shape[0]] if qs_name in index else None

        _, fp8_c, e8m0, sq_mx = quant_mxfp8(w, qs)
        h_fp8 = shannon_entropy(np.bincount(fp8_c.ravel(), minlength=256))
        hf_fp8 = huffman_avg_bits(np.bincount(fp8_c.ravel(), minlength=256))
        h_sc = shannon_entropy(np.bincount(e8m0.ravel(), minlength=256))
        hf_sc = huffman_avg_bits(np.bincount(e8m0.ravel(), minlength=256))
        mx_rans = h_fp8 + h_sc / 32.0
        mx_huff = hf_fp8 + hf_sc / 32.0
        z_mx = (len(cctx.compress(fp8_c.tobytes())) + len(cctx.compress(e8m0.tobytes()))) * 8.0 / w.size

        pc_c, sq_pc = quant_per_channel_fp8(w)
        pc_rans = shannon_entropy(np.bincount(pc_c.ravel(), minlength=256)) + 16.0 / w.shape[1]
        pc_huff = huffman_avg_bits(np.bincount(pc_c.ravel(), minlength=256)) + 16.0 / w.shape[1]

        print(f"{label:<26} | {sq_mx:>7.2f} dB | {mx_rans:>11.3f} | {mx_huff:>7.3f} | {z_mx:>7.3f} | {sq_pc:>8.2f} dB | {pc_rans:>11.3f} | {pc_huff:>7.3f}")

        tot_bf16 += gb_bf16
        tot_mx_raw += gb_bf16 * (8.25 / 16.0)
        tot_mx_rans += gb_bf16 * (mx_rans / 16.0)
        tot_mx_zstd += gb_bf16 * (z_mx / 16.0)
        tot_pc_raw += gb_bf16 * (8.005 / 16.0)
        tot_pc_rans += gb_bf16 * (pc_rans / 16.0)

    print("-" * len(hdr))
    print(f"\nExtrapolated Text + MTP Resident Trunk (vs {tot_bf16:.2f} GB BF16, DFloat11 = 6.77 GB):")
    print(f"  MXFP8 uncompressed (8.25 bpw):        {tot_mx_raw:.2f} GB  (-{(1-tot_mx_raw/tot_bf16)*100:.1f}% vs BF16)")
    print(f"  MXFP8 + lossless rANS:                {tot_mx_rans:.2f} GB  (-{(1-tot_mx_rans/tot_mx_raw)*100:.1f}% vs MXFP8, -{(1-tot_mx_rans/tot_bf16)*100:.1f}% vs BF16)")
    print(f"  MXFP8 + zstd:                         {tot_mx_zstd:.2f} GB  (-{(1-tot_mx_zstd/tot_mx_raw)*100:.1f}% vs MXFP8)")
    print(f"  Per-Channel FP8 uncompressed (8.0b):  {tot_pc_raw:.2f} GB")
    print(f"  Per-Channel FP8 + lossless rANS:      {tot_pc_rans:.2f} GB  (-{(1-tot_pc_rans/tot_pc_raw)*100:.1f}% vs FP8, -{(1-tot_pc_rans/tot_bf16)*100:.1f}% vs BF16)")
    for fp in fps: fp.close()
    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
