"""
GPU-accelerated packer for fixed-width 2.01 bpw E8P-512 + H32 main routed experts.

Reads all 14,336 MXFP4 experts from `model/main_experts_pack.bin`, trains an optimal
512x8 parity-indexed 8D lattice codebook (256 even-parity + 256 odd-parity FP16 vectors)
under Block-32 Walsh-Hadamard rotation (H32), and writes 4KB-aligned fixed-size records
to `model/main_experts_e8p.bin` (~22.73 GB, 1,585,152 bytes/expert, ~10.5 dB SQNR).

Binary format (`E8P2`, version 1):
  Header (12,288 bytes = 3 x 4KB pages):
    [0..4]       : b"E8P2"
    [4..8]       : u32 version = 1
    [8..12]      : u32 n_layers = 28
    [12..16]     : u32 n_experts = 512
    [16..20]     : u32 record_bytes = 1_585_152
    [20..24]     : u32 flags = 1 (bit 0 = H32 Walsh-Hadamard transform)
    [24..80]     : 28 x u16 physical layer IDs (sorted ascending)
    [80..4096]   : zero padding
    [4096..12288]: cb_f16[512][8] (8,192 bytes: cb0[256,8] even-parity, cb1[256,8] odd-parity)

  Records (14,336 x 1,585,152 bytes, ordered by (moe_layer_idx 0..27, expert_id 0..511)):
    [0..786_432]          : w1_codes (4096, 96) u16  (low8 = cb_idx 0..255, high8 = sign_mask)
    [786_432..1_572_864]  : w2_codes (768, 512) u16
    [1_572_864..1_581_056]: s1_rms   (4096,) f16
    [1_581_056..1_582_592]: s2_rms   (768,)  f16
    [1_582_592..1_585_152]: zero padding to 4096-byte multiple (2,560 bytes)
"""

import concurrent.futures
import json
import os
import queue
import struct
import sys
import threading
import time

import numpy as np
import torch
import zstandard as zstd

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model")
MANIFEST_PATH = os.path.join(MODEL_DIR, "manifest.json")
SRC_PACK_PATH = os.path.join(MODEL_DIR, "main_experts_pack.bin")
DST_E8P_PATH = os.path.join(MODEL_DIR, "main_experts_e8p.bin")

HEADER_BYTES = 12288
RECORD_BYTES = 1585152  # 387 * 4096
W1_CODE_BYTES = 4096 * 96 * 2   # 786,432
W2_CODE_BYTES = 768 * 512 * 2   # 786,432
S1_BYTES = 4096 * 2             # 8,192
S2_BYTES = 768 * 2              # 1,536
PAD_BYTES = RECORD_BYTES - (W1_CODE_BYTES + W2_CODE_BYTES + S1_BYTES + S2_BYTES)  # 2,560

assert PAD_BYTES == 2560 and RECORD_BYTES % 4096 == 0

FP4_LUT_CPU = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def make_h32(device="cuda"):
    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    for _ in range(5):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / (32.0 ** 0.5)


def decompress_mx4s_record(raw: bytes):
    if raw[:4] != b"MX4S":
        raise ValueError(f"Bad MX4S magic: {raw[:4]!r}")
    w_len, s_len = struct.unpack("<II", raw[4:12])
    dctx = zstd.ZstdDecompressor()
    w_bytes = dctx.decompress(raw[16 : 16 + w_len], max_output_size=3145728)
    s_bytes = dctx.decompress(raw[16 + w_len : 16 + w_len + s_len], max_output_size=196608)
    return w_bytes, s_bytes


class GpuE8PQuantizer:
    def __init__(self, device="cuda"):
        self.device = device
        self.fp4_lut = torch.from_numpy(FP4_LUT_CPU).to(device)
        self.h32 = make_h32(device)
        self.bit_weights = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.int32, device=device)
        self.cb0_h = None
        self.cb1_h = None
        self.c0_n2_h = None
        self.c1_n2_h = None
        self.cb0_f = None
        self.cb1_f = None

    @torch.no_grad()
    def dequant_mxfp4(self, w_bytes: bytes, s_bytes: bytes):
        w_u8 = torch.from_numpy(np.frombuffer(w_bytes, dtype=np.uint8).copy()).to(self.device, non_blocking=True)
        s_u8 = torch.from_numpy(np.frombuffer(s_bytes, dtype=np.uint8).copy()).to(self.device, non_blocking=True)

        def deq(wu, su, R, C):
            lo = self.fp4_lut[(wu & 0x0F).long()]
            hi = self.fp4_lut[(wu >> 4).long()]
            vals = torch.stack([lo, hi], dim=-1).reshape(R, C // 32, 32)
            sc = torch.where(
                su == 0,
                torch.tensor(2.0 ** -127, dtype=torch.float32, device=self.device),
                (su.to(torch.int32) << 23).view(torch.float32),
            )
            return (vals * sc.reshape(R, C // 32, 1)).reshape(R, C)

        w1 = deq(w_u8[: 4096 * 384], s_u8[: 4096 * 24], 4096, 768)
        w2 = deq(w_u8[4096 * 384 :], s_u8[4096 * 24 :], 768, 4096)
        return w1, w2

    @torch.no_grad()
    def fwht32(self, w: torch.Tensor) -> torch.Tensor:
        return (w.reshape(-1, 32) @ self.h32).reshape(w.shape)

    @torch.no_grad()
    def train_codebook(self, sample_pairs, iters=60):
        vecs = []
        for w_bytes, s_bytes in sample_pairs:
            w1, w2 = self.dequant_mxfp4(w_bytes, s_bytes)
            for w in (w1, w2):
                wh = self.fwht32(w)
                rms = wh.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
                vecs.append((wh / rms).reshape(-1, 8)[::16])
        X = torch.cat(vecs, dim=0)
        print(f"[Codebook] Training E8P-512 + H32 parity codebook on {X.shape[0]:,} 8-vectors ({iters} iters)...", flush=True)

        torch.manual_seed(1337)
        xa_all = X.abs()
        par_all = (X < 0).sum(dim=1) & 1
        min_all = xa_all.argmin(dim=1)

        perm = torch.randperm(xa_all.shape[0], device=self.device)[:512]
        cb0 = xa_all[perm[:256]].clone()
        cb1 = xa_all[perm[256:]].clone()

        for it in range(iters):
            c0_n2 = 0.5 * cb0.pow(2).sum(dim=1)
            c1_n2 = 0.5 * cb1.pow(2).sum(dim=1)
            s0 = torch.zeros_like(cb0)
            cnt0 = torch.zeros(256, device=self.device)
            s1 = torch.zeros_like(cb1)
            cnt1 = torch.zeros(256, device=self.device)
            for i in range(0, xa_all.shape[0], 262144):
                xa = xa_all[i : i + 262144]
                p = par_all[i : i + 262144]
                mi = min_all[i : i + 262144]
                xalt = xa.clone()
                xalt[torch.arange(xa.shape[0], device=self.device), mi] *= -1.0

                x_for_0 = torch.where((p == 0)[:, None], xa, xalt)
                x_for_1 = torch.where((p == 1)[:, None], xa, xalt)

                v0, i0 = (x_for_0 @ cb0.T - c0_n2).max(dim=1)
                v1, i1 = (x_for_1 @ cb1.T - c1_n2).max(dim=1)
                use0 = v0 >= v1
                if use0.any():
                    s0.index_add_(0, i0[use0], x_for_0[use0])
                    cnt0.index_add_(0, i0[use0], torch.ones(int(use0.sum().item()), device=self.device))
                use1 = ~use0
                if use1.any():
                    s1.index_add_(0, i1[use1], x_for_1[use1])
                    cnt1.index_add_(0, i1[use1], torch.ones(int(use1.sum().item()), device=self.device))
            a0 = cnt0 > 0
            cb0[a0] = s0[a0] / cnt0[a0, None]
            a1 = cnt1 > 0
            cb1[a1] = s1[a1] / cnt1[a1, None]

        # Store exact FP16 quantized codebook so encode and GPU decode use identical FP16 values!
        self.cb0_h = cb0.half()
        self.cb1_h = cb1.half()
        self.cb0_f = self.cb0_h.float()
        self.cb1_f = self.cb1_h.float()
        self.c0_n2_h = (0.5 * self.cb0_f.pow(2).sum(dim=1)).half()
        self.c1_n2_h = (0.5 * self.cb1_f.pow(2).sum(dim=1)).half()

        cb_np = torch.cat([self.cb0_h, self.cb1_h], dim=0).cpu().numpy()  # (512, 8) float16
        assert cb_np.shape == (512, 8) and cb_np.dtype == np.float16
        return cb_np

    @torch.no_grad()
    def encode_matrix(self, w: torch.Tensor, check_sqnr: bool = False):
        wt = self.fwht32(w)
        rms_f16 = wt.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-6).half()
        rms_f32 = rms_f16.float()
        wn = (wt / rms_f32).reshape(-1, 8)  # (N_vec, 8) f32

        xa = wn.abs()
        neg_bits = (wn < 0)
        p = neg_bits.sum(dim=1) & 1  # 0 or 1
        mi = xa.argmin(dim=1)
        rows = torch.arange(xa.shape[0], device=self.device)

        xalt = xa.clone()
        xalt[rows, mi] *= -1.0

        # FP16 Tensor Core GEMMs for both cosets
        x_for_0 = torch.where((p == 0)[:, None], xa, xalt).half()
        x_for_1 = torch.where((p == 1)[:, None], xa, xalt).half()
        v0, i0 = (x_for_0 @ self.cb0_h.T - self.c0_n2_h).max(dim=1)
        v1, i1 = (x_for_1 @ self.cb1_h.T - self.c1_n2_h).max(dim=1)

        use0 = v0 >= v1
        idx = torch.where(use0, i0, i1).to(torch.int32)  # 0..255

        # Pack 8 sign bits; flip bit `mi` whenever chosen coset != natural parity `p`!
        s_mask = (neg_bits.to(torch.int32) * self.bit_weights).sum(dim=1)
        need_flip = (use0 == (p == 1))
        s_mask = torch.where(need_flip, s_mask ^ (1 << mi.to(torch.int32)), s_mask)

        codes_u16 = (idx | (s_mask << 8)).to(torch.uint16).reshape(w.shape[0], w.shape[1] // 8)

        sqnr = None
        if check_sqnr:
            # Verify exact GPU decode path: parity = popcount(s_mask) & 1
            par_dec = ((s_mask[:, None] >> torch.arange(8, device=self.device)) & 1)
            p_bit = par_dec.sum(dim=1) & 1
            c_rec = torch.where((p_bit == 0)[:, None], self.cb0_f[idx], self.cb1_f[idx])
            sgn_rec = torch.where(par_dec != 0, -1.0, 1.0)
            rec = self.fwht32((c_rec * sgn_rec).reshape(w.shape) * rms_f32)
            sqnr = float(10.0 * torch.log10(w.pow(2).mean() / (w - rec).pow(2).mean().clamp_min(1e-30)).item())

        return codes_u16, rms_f16.squeeze(1), sqnr

    @torch.no_grad()
    def encode_expert(self, w_bytes: bytes, s_bytes: bytes, check_sqnr: bool = False):
        w1, w2 = self.dequant_mxfp4(w_bytes, s_bytes)
        c1, s1, sq1 = self.encode_matrix(w1, check_sqnr=check_sqnr)
        c2, s2, sq2 = self.encode_matrix(w2, check_sqnr=check_sqnr)
        return (
            c1.cpu().numpy().tobytes(),
            c2.cpu().numpy().tobytes(),
            s1.cpu().numpy().tobytes(),
            s2.cpu().numpy().tobytes(),
            sq1,
            sq2,
        )


def main():
    t_start = time.time()
    with open(MANIFEST_PATH, "r") as f:
        manifest = json.load(f)

    me = manifest["main_experts"]
    moe_layers = sorted(set(int(k.split(".")[1]) for k in me.keys()))
    assert len(moe_layers) == 28, f"Expected 28 MoE layers, got {len(moe_layers)}"
    print(f"[Pack E8P-512] Source: {SRC_PACK_PATH}")
    print(f"[Pack E8P-512] Output: {DST_E8P_PATH} ({len(moe_layers)} layers x 512 = 14,336 experts, {RECORD_BYTES/1e6:.3f} MB/exp -> {(HEADER_BYTES + 14336*RECORD_BYTES)/1e9:.2f} GB)", flush=True)

    # 1. Sample 56 experts (2 per layer) to train the global 512x8 parity codebook
    quant = GpuE8PQuantizer("cuda")
    sample_raws = []
    with open(SRC_PACK_PATH, "rb") as fp:
        for lid in moe_layers:
            for eid in (0, 257):
                meta = me[f"layers.{lid}.experts.{eid}"]
                fp.seek(meta["offset"])
                sample_raws.append(fp.read(meta["comp_len"]))
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        sample_pairs = list(pool.map(decompress_mx4s_record, sample_raws))

    t_cb = time.time()
    cb_f16 = quant.train_codebook(sample_pairs, iters=60)
    torch.cuda.synchronize()
    print(f"[Codebook] Ready in {time.time() - t_cb:.2f}s (range [{cb_f16.min():.3f}, {cb_f16.max():.3f}])", flush=True)

    # Build 12,288-byte header
    hdr = bytearray(HEADER_BYTES)
    struct.pack_into("<4sIIIII", hdr, 0, b"E8P2", 1, len(moe_layers), 512, RECORD_BYTES, 1)
    for i, lid in enumerate(moe_layers):
        struct.pack_into("<H", hdr, 24 + i * 2, lid)
    cb_bytes = cb_f16.tobytes()
    assert len(cb_bytes) == 8192
    hdr[4096 : 4096 + 8192] = cb_bytes

    # 2. Pipelined multi-threaded read+Zstd -> GPU E8P-512 quant -> sequential disk writer!
    tmp_path = DST_E8P_PATH + ".tmp"
    write_q = queue.Queue(maxsize=32)
    write_err = []

    def writer_fn():
        try:
            with open(tmp_path, "wb", buffering=8 * 1024 * 1024) as out_fp:
                out_fp.write(hdr)
                pad_zero = b"\x00" * PAD_BYTES
                while True:
                    item = write_q.get()
                    if item is None:
                        break
                    c1, c2, s1, s2 = item
                    out_fp.write(c1)
                    out_fp.write(c2)
                    out_fp.write(s1)
                    out_fp.write(s2)
                    out_fp.write(pad_zero)
                out_fp.flush()
        except Exception as e:
            write_err.append(e)

    wt = threading.Thread(target=writer_fn, daemon=True)
    wt.start()

    # Build ordered list of (lid, eid, offset, comp_len)
    jobs = []
    for lid in moe_layers:
        for eid in range(512):
            meta = me[f"layers.{lid}.experts.{eid}"]
            jobs.append((lid, eid, meta["offset"], meta["comp_len"]))

    # Pre-read + Zstd-decompress in batches of 32 across 8 CPU threads while GPU encodes previous batch!
    read_q = queue.Queue(maxsize=3)
    read_err = []

    def reader_fn():
        try:
            with open(SRC_PACK_PATH, "rb") as fp, concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                for b0 in range(0, len(jobs), 32):
                    batch = jobs[b0 : b0 + 32]
                    raws = []
                    for _, _, off, clen in batch:
                        fp.seek(off)
                        raws.append(fp.read(clen))
                    decoded = list(pool.map(decompress_mx4s_record, raws))
                    read_q.put((b0, batch, decoded))
            read_q.put(None)
        except Exception as e:
            read_err.append(e)
            read_q.put(None)

    rt = threading.Thread(target=reader_fn, daemon=True)
    rt.start()

    done = 0
    sqnrs = []
    t_loop = time.time()
    while True:
        pkt = read_q.get()
        if pkt is None:
            break
        b0, batch, decoded = pkt
        for i, ((lid, eid, _, _), (wb, sb)) in enumerate(zip(batch, decoded)):
            check = (eid == 13 or eid == 371)  # verify exact decode SQNR on 2 held-out experts per layer!
            c1, c2, s1, s2, sq1, sq2 = quant.encode_expert(wb, sb, check_sqnr=check)
            if check:
                sqnrs.append(sq1)
                sqnrs.append(sq2)
            write_q.put((c1, c2, s1, s2))
            done += 1

        if done % 512 == 0 or done == len(jobs):
            dt = time.time() - t_loop
            rate = done / max(dt, 1e-6)
            eta = (len(jobs) - done) / max(rate, 1e-6)
            print(
                f"  [{done:5d}/{len(jobs)}] layer={batch[-1][0]:2d} | {rate:5.1f} exp/s | ETA {eta:5.1f}s | held-out SQNR={np.mean(sqnrs):.2f} dB (min {np.min(sqnrs):.2f})",
                flush=True,
            )

    write_q.put(None)
    rt.join()
    wt.join()
    if read_err:
        raise read_err[0]
    if write_err:
        raise write_err[0]

    expected_size = HEADER_BYTES + len(jobs) * RECORD_BYTES
    actual_size = os.path.getsize(tmp_path)
    assert actual_size == expected_size, f"Size mismatch: {actual_size} != {expected_size}"
    if os.path.exists(DST_E8P_PATH):
        os.remove(DST_E8P_PATH)
    os.rename(tmp_path, DST_E8P_PATH)

    print(
        f"\n[DONE] Wrote {DST_E8P_PATH} ({actual_size/1e9:.3f} GB) in {time.time() - t_start:.1f}s!\n"
        f"       Verified 56 held-out experts across all 28 layers: mean SQNR = {np.mean(sqnrs):.2f} dB, worst = {np.min(sqnrs):.2f} dB!",
        flush=True,
    )


if __name__ == "__main__":
    main()
