import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nemochonk_cpu_trace as nc
import full_meat_bench as fmb

MODEL_DIR = nc.MODEL_DIR
TRACE_PATH = nc.TRACE_PATH


def quantize_e8_to_bpw(w: np.ndarray, target_bpw: float) -> np.ndarray:
    """Row-RMS-normalized E8 lattice quantization hitting target_bpw, returning reconstructed FP32 matrix."""
    out_d, in_d = w.shape
    rms = np.sqrt(np.mean(w * w, axis=1, keepdims=True) + 1e-12).astype(np.float32)
    wn = (w / rms).reshape(-1, 8)
    n_vec = wn.shape[0]
    sub = wn[:: max(1, n_vec // 30_000)][:30_000]

    def bpw_of(q):
        is_half = ((np.rint(q[:, 0] * 2.0).astype(np.int32) & 1) != 0)
        q_int = np.rint(q - 0.5 * is_half[:, None]).astype(np.int32)
        c7 = np.clip(q_int[:, :7] + 64, 0, 128).ravel()
        h7 = fmb.shannon_entropy(np.bincount(c7, minlength=129))
        c8 = np.clip((q_int[:, 7] >> 1) + 64, 0, 128)
        h8 = fmb.shannon_entropy(np.bincount(c8, minlength=129))
        p_h = float(np.mean(is_half))
        h_c = -(p_h * math.log2(max(p_h, 1e-12)) + (1.0 - p_h) * math.log2(max(1.0 - p_h, 1e-12)))
        return (h_c + 7.0 * h7 + h8) / 8.0 + (16.0 / in_d)

    lo, hi = 0.25, 3.2
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        if bpw_of(fmb.quantize_e8_lattice_fast(sub * mid)) > target_bpw:
            hi = mid
        else:
            lo = mid
    alpha = 0.5 * (lo + hi)
    q = fmb.quantize_e8_lattice_fast(wn * alpha)
    return ((q / alpha).reshape(out_d, in_d) * rms).astype(np.float32)


def quantize_entquant_scalar(w: np.ndarray, target_bpw: float) -> np.ndarray:
    """Scalar EntQuant uniform grid hitting target_bpw, returning reconstructed FP32 matrix."""
    std = float(np.std(w))
    if std == 0:
        return w.copy()
    sub = w.ravel()[:: max(1, w.size // 100_000)][:100_000]
    lo, hi = 0.05 * std, 3.5 * std
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        q = np.clip(np.round(sub / mid), -127, 127).astype(np.int16)
        h = fmb.shannon_entropy(np.bincount((q + 127), minlength=255))
        if h > target_bpw:
            lo = mid
        else:
            hi = mid
    delta = 0.5 * (lo + hi)
    q = np.clip(np.round(w / delta), -127, 127).astype(np.int16)
    return (q.astype(np.float32) * delta).astype(np.float32)


def read_mxfp4_snap_half(loader, prefix, eid, mat):
    fi_w, off_w, _, sh_w, nb_w = loader.index[f"{prefix}.experts.{eid}.{mat}.weight"]
    fi_s, off_s, _, sh_s, nb_s = loader.index[f"{prefix}.experts.{eid}.{mat}.weight_scale"]
    loader.fps[fi_w].seek(off_w)
    w_u8 = np.frombuffer(loader.fps[fi_w].read(nb_w), dtype=np.uint8).reshape(sh_w)
    loader.fps[fi_s].seek(off_s)
    s_u8 = np.frombuffer(loader.fps[fi_s].read(nb_s), dtype=np.uint8).reshape(sh_s)
    out_d, half_in = sh_w
    nibs = np.empty((out_d, half_in * 2), dtype=np.uint8)
    nibs[:, 0::2] = w_u8 & 0x0F
    nibs[:, 1::2] = (w_u8 >> 4) & 0x0F
    nibs = np.where((nibs == 1) | (nibs == 9), 0, nibs)
    sc = (s_u8.astype(np.uint32) << 23).view(np.float32)
    sc = np.where(s_u8 == 0, np.float32(2.0 ** -127), sc)
    return (nc.FP4_E2M1_LUT[nibs].reshape(out_d, -1, 32) * sc[:, :, None]).reshape(out_d, half_in * 2)


def eval_mtp_arm(name, main_logits, exact_mtp_logits, mod_mtp_logits):
    N = main_logits.shape[0]
    log_min_p = math.log(0.005)
    t1_matches = []
    spec_accepts = []
    kls_vs_exact = []
    hi_t1 = []
    hi_in_minp = []
    hi_spec = []
    p1_t1 = []
    p1_in_minp = []

    for i in range(1, N):  # skip BOS
        lm = main_logits[i].astype(np.float64)
        le = exact_mtp_logits[i].astype(np.float64)
        lp = mod_mtp_logits[i].astype(np.float64)

        m_max, e_max, p_max = np.max(lm), np.max(le), np.max(lp)
        pm = np.exp(lm - m_max); pm /= np.sum(pm)
        pe = np.exp(le - e_max); pe /= np.sum(pe)
        pp = np.exp(lp - p_max); pp /= np.sum(pp)

        m1 = int(np.argmax(lm))
        p1 = int(np.argmax(lp))
        conf = float(pp[p1])
        pool_sz = int(np.sum(lp >= (p_max + log_min_p)))
        in_main_mp = bool(lm[p1] >= (m_max + log_min_p))
        sa = float(np.sum(np.minimum(pm, pp)))
        kl_e = float(np.sum(pe * (np.log(np.maximum(pe, 1e-30)) - np.log(np.maximum(pp, 1e-30)))))

        t1_matches.append(m1 == p1)
        spec_accepts.append(sa)
        kls_vs_exact.append(kl_e)
        if conf >= 0.95:
            hi_t1.append(m1 == p1)
            hi_in_minp.append(in_main_mp)
            hi_spec.append(sa)
        if pool_sz == 1:
            p1_t1.append(m1 == p1)
            p1_in_minp.append(in_main_mp)

    print(
        f"{name:<32} | "
        f"{np.mean(spec_accepts)*100:>6.2f}% | "
        f"{np.mean(t1_matches)*100:>6.1f}% | "
        f"{np.mean(kls_vs_exact):>7.4f} | "
        f"{len(hi_t1):>2d} tok: {np.mean(hi_t1)*100:5.1f}% / {np.mean(hi_in_minp)*100:5.1f}% | "
        f"{len(p1_t1):>2d} tok: {np.mean(p1_t1)*100:5.1f}% / {np.mean(p1_in_minp)*100:5.1f}%"
    )


def main():
    t0 = time.time()
    tr = np.load(TRACE_PATH)
    ids = tr["ids"]
    embeds = tr["embeds"]
    h_final = tr["h_final"]
    T = len(ids)

    loader = nc.SafetensorsLoader(MODEL_DIR)
    try:
        # Compute MTP pre-MoE states ONCE (identical for all arms!)
        mtp_norm_e = loader.read_f32("mtp_norm_e.weight")
        mtp_norm_h = loader.read_f32("mtp_norm_h.weight")
        mtp_linear = loader.read_f32("mtp_linear.weight")
        mtp_norm = loader.read_f32("mtp_norm.weight")
        mtp_sc_norm = loader.read_f32("mtp_layers.0.shortcut_moe_pre_norm.weight")
        mtp_anorm = loader.read_f32("mtp_layers.0.attention_norm.weight")
        mtp_fnorm = loader.read_f32("mtp_layers.0.ffn_norm.weight")

        fused = np.concatenate(
            [nc.rms_norm(embeds[1:], mtp_norm_e, 1e-5), nc.rms_norm(h_final[:-1], mtp_norm_h, 1e-5)],
            axis=-1,
        )
        h_mtp = fused @ mtp_linear.T  # (T-1, 3072)
        routed_in = nc.rms_norm(h_mtp, mtp_sc_norm, 1e-5)
        attn_out = nc.run_mqa_mixer(loader, "mtp_layers.0", nc.rms_norm(h_mtp, mtp_anorm, 1e-5))
        h_post = h_mtp + attn_out
        shared_in = nc.rms_norm(h_post, mtp_fnorm, 1e-5)

        # Shared expert & router (identical across all arms!)
        p = "mtp_layers.0"
        gate_w = loader.read_f32(f"{p}.gate.weight")
        bias = loader.read_f32(f"{p}.router_biases")
        down_w = loader.read_f32(f"{p}.routed_expert_down_proj.weight")
        up_w = loader.read_f32(f"{p}.routed_expert_up_proj.weight")
        exp_norm = loader.read_f32(f"{p}.routed_expert_norm.weight")
        sw1 = loader.read_f32(f"{p}.shared_experts.w1.weight")
        sw2 = loader.read_f32(f"{p}.shared_experts.w2.weight")
        shared_out = nc.clamped_relu2(shared_in @ sw1.T) @ sw2.T

        Tm = routed_in.shape[0]
        rows = np.arange(Tm)[:, None]
        sig_s = nc.sigmoid(routed_in @ gate_w.T)
        sel_s = sig_s + bias[None, :]
        topk_ids = np.argpartition(-sel_s, 10, axis=-1)[:, :10]
        order = np.argsort(-sel_s[rows, topk_ids], axis=-1)
        topk_ids = topk_ids[rows, order]
        topk_w = sig_s[rows, topk_ids]
        topk_w = (topk_w / (np.sum(topk_w, axis=-1, keepdims=True) + 1e-20)) * 3.16
        z = routed_in @ down_w.T
        unique_eids = np.unique(topk_ids)
        print(f"Testing 6 MTP compression arms on {len(unique_eids)} active MTP experts (T={Tm} positions)...", flush=True)

        arms = [
            ("0. Exact MXFP4 (1.71 GB)", "exact"),
            ("1. Snap +/-0.5 global (1.36 GB)", "snap"),
            ("2. E8 Lattice 3.0 bpw (1.21 GB)", "e8_3.0"),
            ("3. E8 Lattice 2.5 bpw (1.01 GB)", "e8_2.5"),
            ("4. Scalar EntQuant 2.5b (1.01GB)", "eq_2.5"),
            ("5. E8 Lattice 2.0 bpw (0.81 GB)", "e8_2.0"),
        ]
        accs = {mode: np.zeros((Tm, 768), dtype=np.float32) for _, mode in arms}

        for idx_e, eid in enumerate(unique_eids):
            tok_idx, k_idx = np.nonzero(topk_ids == eid)
            w1_raw = loader.read_mxfp4_expert(p, int(eid), "w1")
            w2_raw = loader.read_mxfp4_expert(p, int(eid), "w2")
            w1_sn = read_mxfp4_snap_half(loader, p, int(eid), "w1")
            w2_sn = read_mxfp4_snap_half(loader, p, int(eid), "w2")

            # Compute each arm's contribution for this expert
            variants = {
                "exact": (w1_raw, w2_raw),
                "snap": (w1_sn, w2_sn),
                "e8_3.0": (quantize_e8_to_bpw(w1_raw, 3.0), quantize_e8_to_bpw(w2_raw, 3.0)),
                "e8_2.5": (quantize_e8_to_bpw(w1_raw, 2.5), quantize_e8_to_bpw(w2_raw, 2.5)),
                "eq_2.5": (quantize_entquant_scalar(w1_raw, 2.5), quantize_entquant_scalar(w2_raw, 2.5)),
                "e8_2.0": (quantize_e8_to_bpw(w1_raw, 2.0), quantize_e8_to_bpw(w2_raw, 2.0)),
            }
            z_sub = z[tok_idx]
            w_sub = topk_w[tok_idx, k_idx, None]
            for mode, (w1, w2) in variants.items():
                h_e = nc.clamped_relu2(z_sub @ w1.T) @ w2.T
                accs[mode][tok_idx] += h_e * w_sub
            if (idx_e + 1) % 60 == 0:
                print(f"  ... {idx_e+1}/{len(unique_eids)} MTP experts ({time.time()-t0:.1f}s)", flush=True)

        lm_head = loader.read_f32("output.weight")
        main_logits = h_final[1 : T - 1] @ lm_head.T  # (T-2, V)

        arm_logits = {}
        for _, mode in arms:
            r_out = nc.rms_norm(accs[mode], exp_norm, 1e-5) @ up_w.T
            h_out = nc.rms_norm(h_post + r_out + shared_out, mtp_norm, 1e-5)
            arm_logits[mode] = h_out[: T - 2] @ lm_head.T

        print("\n" + "=" * 115)
        print("MTP COMPRESSION QUALITY IMPACT (REAL END-TO-END SPECULATIVE ACCEPTANCE & CALIBRATION ON NEMOCHONK-95B)")
        print("=" * 115)
        hdr = f"{'MTP Expert Format':<32} | {'SpecAcc':>7} | {'Top1==M':>7} | {'KLvsMTP':>7} | {'Conf>=95% (T1/minP)':>21} | {'Pool==1 (T1/minP)':>19}"
        print(hdr)
        print("-" * len(hdr))
        for name, mode in arms:
            eval_mtp_arm(name, main_logits, arm_logits["exact"], arm_logits[mode])
        print(f"\nDone in {time.time()-t0:.1f}s!")
    finally:
        loader.close()


if __name__ == "__main__":
    main()
