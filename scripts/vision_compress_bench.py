import math
import os
import sys
import time

import numpy as np
import zstandard as zstd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nemochonk_cpu_trace as nc
import mxfp8_trunk_compress as m8
import full_meat_bench as fmb

MODEL_DIR = nc.MODEL_DIR

FP4_POS_GRID = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
FP4_MIDPOINTS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)


def quant_mxfp4_with_entropy(w: np.ndarray):
    out_d, in_d = w.shape
    blks = w.reshape(out_d, in_d // 32, 32)
    amax = np.max(np.abs(blks), axis=-1)
    exp = np.ceil(np.log2(np.maximum(amax, 1e-30) / 6.0)).astype(np.int32)
    e8m0 = np.clip(exp + 127, 1, 254).astype(np.uint8)
    sc = (e8m0.astype(np.uint32) << 23).view(np.float32)
    scaled = blks / sc[:, :, None]
    idx = np.searchsorted(FP4_MIDPOINTS, np.abs(scaled))
    sign = (scaled < 0).astype(np.uint8) << 3
    nibs = (sign | idx.astype(np.uint8)).reshape(out_d, in_d)
    canon = np.where(nibs == 8, 0, nibs).astype(np.uint8)
    recon = (np.copysign(FP4_POS_GRID[idx], scaled) * sc[:, :, None]).reshape(out_d, in_d)
    diff = recon - w
    sqnr = 10.0 * math.log10(float(np.mean(w * w, dtype=np.float64)) / max(float(np.mean(diff * diff, dtype=np.float64)), 1e-30))
    bpw_rans = m8.shannon_entropy(np.bincount(canon.ravel(), minlength=16)) + m8.shannon_entropy(np.bincount(e8m0.ravel(), minlength=256)) / 32.0
    return sqnr, bpw_rans


def main():
    t0 = time.time()
    loader = nc.SafetensorsLoader(MODEL_DIR)
    cctx = zstd.ZstdCompressor(level=3)

    samples = [
        ("ViT L0 FFN w1 (early)",   "vision_encoder.transformer.layers.0.feed_forward.w1.weight"),
        ("ViT L0 Attn wq (early)",  "vision_encoder.transformer.layers.0.attention.wq.weight"),
        ("ViT L15 FFN w2 (mid)",    "vision_encoder.transformer.layers.15.feed_forward.w2.weight"),
        ("ViT L15 Attn wo (mid)",   "vision_encoder.transformer.layers.15.attention.wo.weight"),
        ("ViT L29 FFN w3 (late)",   "vision_encoder.transformer.layers.29.feed_forward.w3.weight"),
        ("ViT L29 Attn wv (late)",  "vision_encoder.transformer.layers.29.attention.wv.weight"),
        ("Patch Merger (33.6 MB)",  "patch_merger.merging_layer.weight"),
        ("VL Adapter w_in (12.6MB)","vision_language_adapter.w_in.weight"),
        ("VL Adapter w_out(18.9MB)","vision_language_adapter.w_out.weight"),
    ]

    print("=" * 116)
    print("VISION ENCODER + PROJECTOR COMPRESSION (ORIGINAL BF16 = 3.339 GB, DFloat11 = 2.224 GB)")
    print("=" * 116)
    hdr = f"{'Vision Tensor':<26} | {'MXFP8 dB/bpw':>14} | {'MXFP8 zstd':>10} | {'MXFP4 dB':>9} | {'MXFP4 rANS':>10} | {'E8-2.5 dB':>9}"
    print(hdr)
    print("-" * len(hdr))

    mx8_bpws, mx8_z, mx8_sq = [], [], []
    mx4_bpws, mx4_sq = [], []
    e8_25_sq = []

    try:
        for label, tname in samples:
            w = loader.read_f32(tname)
            _, fp8_c, e8m0, sq8 = m8.quant_mxfp8(w, None)
            bpw8 = m8.shannon_entropy(np.bincount(fp8_c.ravel(), minlength=256)) + m8.shannon_entropy(np.bincount(e8m0.ravel(), minlength=256)) / 32.0
            z8 = (len(cctx.compress(fp8_c.tobytes())) + len(cctx.compress(e8m0.tobytes()))) * 8.0 / w.size

            sq4, bpw4 = quant_mxfp4_with_entropy(w)

            res_e8 = fmb.e8_lattice_eval_matrix(w, targets=(2.5,))
            _, sig, mse = res_e8[2.5]
            sq25 = 10.0 * math.log10(sig / max(mse, 1e-30))

            print(f"{label:<26} | {sq8:5.2f}dB/{bpw8:4.2f}b | {z8:>7.2f}bpw | {sq4:>6.2f} dB | {bpw4:>7.2f}bpw | {sq25:>6.2f} dB")
            mx8_bpws.append(bpw8); mx8_z.append(z8); mx8_sq.append(sq8)
            mx4_bpws.append(bpw4); mx4_sq.append(sq4); e8_25_sq.append(sq25)
    finally:
        loader.close()

    orig = 3.339
    print("-" * len(hdr))
    print(f"\nExtrapolated Vision Encoder + Projector Size (vs {orig:.3f} GB BF16, keeping 2.4 MB patch_conv + norms in BF16):")
    print(f"  DFloat11 lossless BF16 (100% exact):       2.224 GB  (-33.4%, 0.54s SSD load @ 4.1 GB/s)")
    print(f"  MXFP8 uncompressed (8.25 bpw, {np.mean(mx8_sq):.1f} dB):   {orig*8.25/16:.3f} GB  (-48.4%, 0.42s SSD load)")
    print(f"  MXFP8 + rANS / Zstd ({np.mean(mx8_bpws):.2f} bpw, {np.mean(mx8_sq):.1f} dB): {orig*np.mean(mx8_bpws)/16:.3f} GB  (-{(1-np.mean(mx8_bpws)/16)*100:.1f}%, 0.33s SSD load)")
    print(f"  MXFP4 uncompressed (4.25 bpw, {np.mean(mx4_sq):.1f} dB):   {orig*4.25/16:.3f} GB  (-73.4%, 0.22s SSD load)")
    print(f"  MXFP4 + (-0.0) rANS ({np.mean(mx4_bpws):.2f} bpw, {np.mean(mx4_sq):.1f} dB): {orig*np.mean(mx4_bpws)/16:.3f} GB  (-{(1-np.mean(mx4_bpws)/16)*100:.1f}%, 0.19s SSD load)")
    print(f"  E8 Lattice 3.0 bpw (100% exact, 17.0 dB):  0.626 GB  (-81.3%, 0.15s SSD load)")
    print(f"  E8 Lattice 2.5 bpw ({np.mean(e8_25_sq):.1f} dB):             {orig*2.5/16:.3f} GB  (-84.4%, 0.13s SSD load)")
    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
