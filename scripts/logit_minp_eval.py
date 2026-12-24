import math
import os
import re
import sys
import tempfile
import time
from collections import OrderedDict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nemochonk_cpu_trace as nc

MODEL_DIR = nc.MODEL_DIR
OUT_JSON = os.environ.get("NEMOCHONK_MINP_OUT", os.path.join(tempfile.gettempdir(), "logit_minp_results.json"))


def run_gdp_multi(loader, prefix, xs):
    """Run GDP mixer on a list of (T, 3072) arrays reading weights ONCE."""
    wq = loader.read_f32(f"{prefix}.attention.wq.weight")
    wk = loader.read_f32(f"{prefix}.attention.wk.weight")
    wv = loader.read_f32(f"{prefix}.attention.wv.weight")
    wo = loader.read_f32(f"{prefix}.attention.wo.weight")
    wo_gate = loader.read_f32(f"{prefix}.attention.wo_gate.weight")
    w_beta = loader.read_f32(f"{prefix}.attention.w_beta.weight")
    w_decay = loader.read_f32(f"{prefix}.attention.w_decay.weight")
    q_conv = loader.read_f32(f"{prefix}.attention.q_conv1d.weight")
    k_conv = loader.read_f32(f"{prefix}.attention.k_conv1d.weight")
    v_conv = loader.read_f32(f"{prefix}.attention.v_conv1d.weight")
    a_log = loader.read_f32(f"{prefix}.attention.decay.A_log")
    dt_bias = loader.read_f32(f"{prefix}.attention.decay.dt_bias")
    o_norm = loader.read_f32(f"{prefix}.attention.o_norm.weight")

    outs = []
    for x in xs:
        T = x.shape[0]
        q = nc.causal_conv1d_silu(x @ wq.T, q_conv).reshape(T, 24, 128)
        k = nc.causal_conv1d_silu(x @ wk.T, k_conv).reshape(T, 24, 3, 128)
        v = nc.causal_conv1d_silu(x @ wv.T, v_conv).reshape(T, 24, 3, 64)
        gate = x @ wo_gate.T
        b = nc.sigmoid(x @ w_beta.T).reshape(T, 24, 3)
        a = x @ w_decay.T
        alpha = np.exp(-np.exp(a_log)[None, :] * nc.softplus(a + dt_bias[None, :]))
        q = (q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + 1e-6)) * (128.0 ** -0.5)
        k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + 1e-6)
        S = np.zeros((24, 64, 128), dtype=np.float32)
        out = np.empty((T, 24, 64), dtype=np.float32)
        for t in range(T):
            S *= alpha[t, :, None, None]
            for j in range(3):
                kj = k[t, :, j, :]
                vj = v[t, :, j, :]
                u = np.einsum("hvk,hk->hv", S, kj)
                S += ((vj - u) * b[t, :, j, None])[:, :, None] * kj[:, None, :]
            out[t] = np.einsum("hvk,hk->hv", S, q[t])
        g_out = (out.reshape(T, 1536) * nc.silu(gate)).reshape(T, 24, 64)
        var = np.mean(g_out * g_out, axis=-1, keepdims=True)
        normed = (g_out / np.sqrt(var + 1e-5)).reshape(T, 1536) * o_norm[None, :]
        outs.append(normed @ wo.T)
    return outs


def run_mqa_multi(loader, prefix, xs):
    wq = loader.read_f32(f"{prefix}.attention.wq.weight")
    wk = loader.read_f32(f"{prefix}.attention.wk.weight")
    wv = loader.read_f32(f"{prefix}.attention.wv.weight")
    wo = loader.read_f32(f"{prefix}.attention.wo.weight")
    outs = []
    for x in xs:
        T = x.shape[0]
        q = (x @ wq.T).reshape(T, 16, 256)
        k = x @ wk.T
        v = x @ wv.T
        scores = np.einsum("thd,sd->hts", q, k) * (256.0 ** -0.5)
        mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)
        scores = scores + mask[None, :, :]
        scores -= np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        outs.append(np.einsum("hts,sd->thd", probs, v).reshape(T, 4096) @ wo.T)
    return outs


def run_dense_multi(loader, prefix, xs):
    w1 = loader.read_f32(f"{prefix}.ffn.ffn.w1.weight")
    w2 = loader.read_f32(f"{prefix}.ffn.ffn.w2.weight")
    return [nc.clamped_relu2(x @ w1.T) @ w2.T for x in xs]


def read_mxfp4_pair(loader, prefix, eid, snap_half=False):
    def _dec(mat):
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
        if snap_half:
            nibs = np.where((nibs == 1) | (nibs == 9), 0, nibs)
        sc = (s_u8.astype(np.uint32) << 23).view(np.float32)
        sc = np.where(s_u8 == 0, np.float32(2.0 ** -127), sc)
        return (nc.FP4_E2M1_LUT[nibs].reshape(out_d, -1, 32) * sc[:, :, None]).reshape(out_d, half_in * 2)
    return _dec("w1"), _dec("w2")


def run_moe_multi(loader, prefix, routed_ins, shared_ins, arm_specs):
    """Run MoE for all arms in one disk-read pass over the union of active experts!
    arm_specs: list of dicts with keys:
      - 'name': str
      - 'drop_last_k': int (0, 1, 2) -> drop bottom-k ranks (renormalized or unrenormalized!)
      - 'renorm_after_drop': bool
      - 'snap_half': bool (grid-preserving +/-0.5 -> 0)
    """
    gate_w = loader.read_f32(f"{prefix}.gate.weight")
    bias = loader.read_f32(f"{prefix}.router_biases")
    down_w = loader.read_f32(f"{prefix}.routed_expert_down_proj.weight")
    up_w = loader.read_f32(f"{prefix}.routed_expert_up_proj.weight")
    exp_norm = loader.read_f32(f"{prefix}.routed_expert_norm.weight")
    sw1 = loader.read_f32(f"{prefix}.shared_experts.w1.weight")
    sw2 = loader.read_f32(f"{prefix}.shared_experts.w2.weight")

    n_arms = len(arm_specs)
    T = routed_ins[0].shape[0]
    rows = np.arange(T)[:, None]

    zs = []
    arm_topk_ids = []
    arm_topk_w = []
    union_eids = set()

    for a in range(n_arms):
        spec = arm_specs[a]
        ri = routed_ins[a]
        logits = ri @ gate_w.T
        sig_s = nc.sigmoid(logits)
        sel_s = sig_s + bias[None, :]
        tk = np.argpartition(-sel_s, 10, axis=-1)[:, :10]
        order = np.argsort(-sel_s[rows, tk], axis=-1)
        tk = tk[rows, order]
        tw = sig_s[rows, tk]

        keep_k = 10 - spec["drop_last_k"]
        if keep_k < 10:
            tk = tk[:, :keep_k]
            if spec["renorm_after_drop"]:
                tw = tw[:, :keep_k]
                tw = (tw / (np.sum(tw, axis=-1, keepdims=True) + 1e-20)) * 3.16
            else:
                # Keep original 10-expert denominator (just zeroing out dropped experts)
                tw_full = (tw / (np.sum(tw, axis=-1, keepdims=True) + 1e-20)) * 3.16
                tw = tw_full[:, :keep_k]
        else:
            tw = (tw / (np.sum(tw, axis=-1, keepdims=True) + 1e-20)) * 3.16

        zs.append(ri @ down_w.T)
        arm_topk_ids.append(tk)
        arm_topk_w.append(tw)
        union_eids.update(np.unique(tk).tolist())

    routed_accs = [np.zeros((T, 768), dtype=np.float32) for _ in range(n_arms)]

    # Read each unique expert ONCE from SSD; also build snapped version in RAM if needed!
    need_snap = any(s["snap_half"] for s in arm_specs)
    for eid in sorted(union_eids):
        # Check which arms use this eid
        users = []
        for a in range(n_arms):
            tok_idx, k_idx = np.nonzero(arm_topk_ids[a] == eid)
            if tok_idx.size > 0:
                users.append((a, tok_idx, k_idx))
        if not users:
            continue

        # Load raw expert if any non-snap arm uses it
        if any(not arm_specs[a]["snap_half"] for a, _, _ in users):
            w1_raw, w2_raw = read_mxfp4_pair(loader, prefix, eid, snap_half=False)
        else:
            w1_raw = w2_raw = None

        if need_snap and any(arm_specs[a]["snap_half"] for a, _, _ in users):
            w1_sn, w2_sn = read_mxfp4_pair(loader, prefix, eid, snap_half=True)
        else:
            w1_sn = w2_sn = None

        for a, tok_idx, k_idx in users:
            w1, w2 = (w1_sn, w2_sn) if arm_specs[a]["snap_half"] else (w1_raw, w2_raw)
            h_e = nc.clamped_relu2(zs[a][tok_idx] @ w1.T) @ w2.T
            routed_accs[a][tok_idx] += h_e * arm_topk_w[a][tok_idx, k_idx, None]

    outs = []
    for a in range(n_arms):
        r_out = nc.rms_norm(routed_accs[a], exp_norm, 1e-5) @ up_w.T
        s_out = nc.clamped_relu2(shared_ins[a] @ sw1.T) @ sw2.T
        outs.append(r_out + s_out)
    return outs


def softmax_f64(logits, T=1.0):
    z = logits.astype(np.float64) / T
    z -= np.max(z)
    e = np.exp(z)
    return e / np.sum(e)


def log_Z(logits, T=1.0):
    z = logits.astype(np.float64) / T
    m = np.max(z)
    return float(m + np.log(np.sum(np.exp(z - m))))


def analyze_logits(ref_logits, mod_logits, tok, ids, arm_name, min_p=0.005):
    """Compare output logits & min_p=0.005 sampling pools across all T positions."""
    T, V = ref_logits.shape
    log_min_p = math.log(min_p)  # -5.2983

    top1_agree = 0
    top5_overlap = []
    ref_top1_new_rank = []
    kls_T1 = []
    kls_Topt = []
    best_Ts = []
    dlogZ_list = []

    pool_ref_sizes = []
    pool_mod_sizes = []
    pool_jaccards = []
    pool_mass_retained = []   # sum_{v in pool_mod} P_ref(v) / sum_{v in pool_ref} P_ref(v)
    pool_junk_mass = []       # sum_{v in pool_mod \ pool_ref} P_mod(v)
    minp_kl = []              # KL divergence INSIDE the min_p truncated distribution!

    for t in range(T):
        lr = ref_logits[t].astype(np.float64)
        lm = mod_logits[t].astype(np.float64)

        # Restrict full-vocab softmax to top-512 union for exact fast KL (tail beyond top-512 is <1e-9)
        top_r = np.argpartition(-lr, 256)[:256]
        top_m = np.argpartition(-lm, 256)[:256]
        cand = np.union1d(top_r, top_m)

        # Exact full-vocab log Z
        lz_r = log_Z(lr, 1.0)
        lz_m = log_Z(lm, 1.0)
        dlogZ_list.append(abs(lz_m - lz_r))

        pr = np.exp(lr[cand] - lz_r)
        pm = np.exp(lm[cand] - lz_m)
        pr_norm = pr / np.sum(pr)
        pm_norm = pm / np.sum(pm)

        # Top-1 & Top-5 rank stability
        r1 = int(np.argmax(lr))
        m1 = int(np.argmax(lm))
        if r1 == m1:
            top1_agree += 1
        r5 = set(np.argpartition(-lr, 5)[:5].tolist())
        m5 = set(np.argpartition(-lm, 5)[:5].tolist())
        top5_overlap.append(len(r5 & m5) / 5.0)
        # Rank of original top-1 in modified logits (1 = still #1)
        ref_top1_new_rank.append(int(np.sum(lm > lm[r1])) + 1)

        # KL(P_ref || P_mod) at T=1.0
        kl1 = float(np.sum(pr_norm * (np.log(np.maximum(pr_norm, 1e-30)) - np.log(np.maximum(pm_norm, 1e-30)))))
        kls_T1.append(kl1)

        # Can the shift be absorbed as a temperature rescaling T*?
        # Minimize KL(P_ref || softmax(lm / T)) over T in [0.7, 1.5]
        best_kl = kl1
        best_t = 1.0
        for temp in np.linspace(0.75, 1.35, 25):
            zm = lm[cand] / temp
            zm -= np.max(zm)
            q = np.exp(zm)
            q /= np.sum(q)
            kl_t = float(np.sum(pr_norm * (np.log(np.maximum(pr_norm, 1e-30)) - np.log(np.maximum(q, 1e-30)))))
            if kl_t < best_kl:
                best_kl = kl_t
                best_t = float(temp)
        kls_Topt.append(best_kl)
        best_Ts.append(best_t)

        # min_p = 0.005 candidate pool analysis!
        # v in pool iff logit[v] >= max(logit) + log(min_p)
        pool_r_mask = lr[cand] >= (np.max(lr) + log_min_p)
        pool_m_mask = lm[cand] >= (np.max(lm) + log_min_p)
        set_r = set(cand[pool_r_mask].tolist())
        set_m = set(cand[pool_m_mask].tolist())

        pool_ref_sizes.append(len(set_r))
        pool_mod_sizes.append(len(set_m))
        pool_jaccards.append(len(set_r & set_m) / max(1, len(set_r | set_m)))

        # How much of ref's min_p probability mass is still inside mod's min_p pool?
        pr_in_r = float(np.sum(pr[pool_r_mask]))
        pr_in_m = float(np.sum(pr[pool_m_mask]))
        pool_mass_retained.append(pr_in_m / max(pr_in_r, 1e-12))

        # How much probability mass in mod's min_p pool comes from tokens NOT in ref's pool ("junk")?
        junk_mask = pool_m_mask & (~pool_r_mask)
        pm_in_m = float(np.sum(pm[pool_m_mask]))
        pm_junk = float(np.sum(pm[junk_mask]))
        pool_junk_mass.append(pm_junk / max(pm_in_m, 1e-12))

        # Truncated min_p distribution KL (on union of both pools)
        u_mask = pool_r_mask | pool_m_mask
        pr_u = pr[u_mask] / np.sum(pr[u_mask])
        pm_u = pm[u_mask] / np.sum(pm[u_mask])
        minp_kl.append(float(np.sum(pr_u * (np.log(np.maximum(pr_u, 1e-30)) - np.log(np.maximum(pm_u, 1e-30))))))

    # Split into deterministic tokens (ref pool size <= 3) vs creative/ambiguous tokens (ref pool size >= 4)
    amb_idx = [i for i, s in enumerate(pool_ref_sizes) if s >= 4]
    amb_jacc = float(np.mean([pool_jaccards[i] for i in amb_idx])) if amb_idx else float("nan")
    amb_mass = float(np.mean([pool_mass_retained[i] for i in amb_idx])) if amb_idx else float("nan")
    amb_junk = float(np.mean([pool_junk_mass[i] for i in amb_idx])) if amb_idx else float("nan")

    print(f"\n[{arm_name}] (over {T} positions, {len(amb_idx)} ambiguous with min_p pool >= 4 words):")
    print(f"  Rank stability:    Top-1 match = {top1_agree}/{T} ({top1_agree/T*100:.1f}%) | Top-5 overlap = {np.mean(top5_overlap)*100:.1f}% | Mean rank of orig #1 = {np.mean(ref_top1_new_rank):.2f} (max {max(ref_top1_new_rank)})")
    print(f"  Lost Entropy (KL): KL(T=1.0) = {np.mean(kls_T1):.4f} nats (med {np.median(kls_T1):.4f}) | Temp-adjusted KL(T*) = {np.mean(kls_Topt):.4f} nats (avg T*={np.mean(best_Ts):.3f}) | mean |dlogZ| = {np.mean(dlogZ_list):.3f}")
    print(f"  min_p=0.005 Pool:  Avg pool size {np.mean(pool_ref_sizes):.1f} -> {np.mean(pool_mod_sizes):.1f} | Jaccard = {np.mean(pool_jaccards)*100:.1f}% | True mass kept = {np.mean(pool_mass_retained)*100:.2f}% | New junk mass = {np.mean(pool_junk_mass)*100:.2f}%")
    if amb_idx:
        print(f"  Ambiguous tokens:  Jaccard = {amb_jacc*100:.1f}% | True mass kept = {amb_mass*100:.2f}% | New junk mass = {amb_junk*100:.2f}%")

    return {
        "top1_match_pct": top1_agree / T * 100,
        "top5_overlap_pct": float(np.mean(top5_overlap) * 100),
        "kl_T1": float(np.mean(kls_T1)),
        "kl_Topt": float(np.mean(kls_Topt)),
        "avg_Topt": float(np.mean(best_Ts)),
        "pool_jaccard_pct": float(np.mean(pool_jaccards) * 100),
        "pool_mass_kept_pct": float(np.mean(pool_mass_retained) * 100),
        "pool_junk_mass_pct": float(np.mean(pool_junk_mass) * 100),
    }


def main():
    t0 = time.time()
    tok = nc.SimpleTekkenTokenizer(os.path.join(MODEL_DIR, "tekken.json"))
    # Mixed prompt: natural language (rich min_p pools!) + Python code (sharp deterministic pools!)
    prompt = (
        "Explain why hash tables have O(1) average lookup time, then show a short example.\n\n"
        "A hash table maps keys to buckets using a hash function. When collisions are rare, "
        "finding an item takes constant time:\n\n"
        "```python\n"
        "counts = {'apple': 3, 'banana': 5}\n"
        "print(counts.get('apple', 0))\n"
    )
    ids = np.array([1] + tok.encode_text(prompt), dtype=np.int64)
    T = len(ids)
    print(f"Prompt ({T} tokens): {[tok.decode_id(i) for i in ids[:10]]} ... {[tok.decode_id(i) for i in ids[-6:]]}", flush=True)

    arm_specs = [
        {"name": "0. Exact Shipped MXFP4 (10/10 experts)", "drop_last_k": 0, "renorm_after_drop": True, "snap_half": False},
        {"name": "1. Always Drop #10 (9/10, renormed)", "drop_last_k": 1, "renorm_after_drop": True, "snap_half": False},
        {"name": "2. Always Drop #9-#10 (8/10, renormed)", "drop_last_k": 2, "renorm_after_drop": True, "snap_half": False},
        {"name": "3. Always Drop #9-#10 (8/10, NO renorm)", "drop_last_k": 2, "renorm_after_drop": False, "snap_half": False},
        {"name": "4. Grid-Preserving +/-0.5 -> 0 GLOBAL (10/10)", "drop_last_k": 0, "renorm_after_drop": True, "snap_half": True},
    ]
    n_arms = len(arm_specs)

    loader = nc.SafetensorsLoader(MODEL_DIR)
    try:
        embeds = loader.read_embed_rows("tok_embeddings.weight", ids)
        streams = [np.repeat(embeds[:, None, :], 3, axis=1) for _ in range(n_arms)]

        layer_indices = sorted({
            int(m.group(1))
            for k in loader.index
            for m in [re.match(r"^layers\.(\d+)\.", k)]
            if m
        })
        print(f"Running {n_arms} parallel arms through {len(layer_indices)} blocks (1 disk pass)...", flush=True)

        for idx in layer_indices:
            p = f"layers.{idx}"
            has_attn = loader.has(f"{p}.attention.wq.weight")
            has_gdp = loader.has(f"{p}.attention.wo_gate.weight")
            has_moe = loader.has(f"{p}.gate.weight")
            has_dense = loader.has(f"{p}.ffn.ffn.w1.weight")

            if has_moe:
                sc_rl = loader.read_f32(f"{p}.shortcut_moe_reader.read_logit")
                sc_n = loader.read_f32(f"{p}.shortcut_moe_pre_norm.weight")
                routed_ins = [nc.wide_read(s, sc_rl, sc_n, 1e-5) for s in streams]

            if has_attn:
                r_l = loader.read_f32(f"{p}.attention_connection.reader.read_logit")
                w_l = loader.read_f32(f"{p}.attention_connection.writer.write_logit")
                ret_l = loader.read_f32(f"{p}.attention_connection.writer.discount.retention_logit")
                anorm = loader.read_f32(f"{p}.attention_norm.weight")
                mix_ins = [nc.wide_read(s, r_l, anorm, 1e-5) for s in streams]
                mix_outs = run_gdp_multi(loader, p, mix_ins) if has_gdp else run_mqa_multi(loader, p, mix_ins)
                streams = [nc.wide_write(s, mo, w_l, ret_l, 0.1) for s, mo in zip(streams, mix_outs)]

            if has_dense:
                r_l = loader.read_f32(f"{p}.ffn_connection.reader.read_logit")
                w_l = loader.read_f32(f"{p}.ffn_connection.writer.write_logit")
                ret_l = loader.read_f32(f"{p}.ffn_connection.writer.discount.retention_logit")
                fnorm = loader.read_f32(f"{p}.ffn_norm.weight")
                ffn_ins = [nc.wide_read(s, r_l, fnorm, 1e-5) for s in streams]
                ffn_outs = run_dense_multi(loader, p, ffn_ins)
                streams = [nc.wide_write(s, fo, w_l, ret_l, 0.1) for s, fo in zip(streams, ffn_outs)]

            if has_moe:
                r_l = loader.read_f32(f"{p}.ffn_connection.reader.read_logit")
                w_l = loader.read_f32(f"{p}.ffn_connection.writer.write_logit")
                ret_l = loader.read_f32(f"{p}.ffn_connection.writer.discount.retention_logit")
                fnorm = loader.read_f32(f"{p}.ffn_norm.weight")
                shared_ins = [nc.wide_read(s, r_l, fnorm, 1e-5) for s in streams]
                moe_outs = run_moe_multi(loader, p, routed_ins, shared_ins, arm_specs)
                streams = [nc.wide_write(s, mo, w_l, ret_l, 0.1) for s, mo in zip(streams, moe_outs)]
                if idx in (5, 21, 36, 52, 66):
                    print(f"  ... reached L{idx:2d} ({time.time()-t0:.1f}s)", flush=True)

        ro_l = loader.read_f32("wide_residual_readout.read_logit")
        fn = loader.read_f32("norm.weight")
        h_finals = [nc.wide_read(s, ro_l, fn, 1e-5) for s in streams]

        print("\nComputing full 262k-vocab logits for all 5 arms...", flush=True)
        lm_head = loader.read_f32("output.weight")
        all_logits = [h @ lm_head.T for h in h_finals]

        ref_logits = all_logits[0]
        # Skip pos 0 (<s>) since BOS has degenerate context
        print("\n" + "=" * 110)
        print("REAL END-TO-END LOGIT & min_p=0.005 SAMPLING POOL IMPACT (NEMOCHONK-95B, 5 PARALLEL ARMS)")
        print("=" * 110)
        summary = {}
        for a in range(1, n_arms):
            summary[arm_specs[a]["name"]] = analyze_logits(
                ref_logits[1:], all_logits[a][1:], tok, ids[1:], arm_specs[a]["name"], min_p=0.005
            )

        # Print 3 concrete token examples showing exact min_p=0.005 word pools!
        print("\n=== Concrete Examples of min_p=0.005 Word Pools (Ref vs Drop #9-#10 vs Snap +/-0.5) ===")
        for pos in [10, 25, T - 1]:
            if pos >= T:
                continue
            print(f"\nPosition {pos} (after {tok.decode_id(ids[pos])!r}):")
            for a in (0, 2, 4):
                l = all_logits[a][pos].astype(np.float64)
                p = softmax_f64(l, 1.0)
                thresh = 0.005 * np.max(p)
                pool = np.nonzero(p >= thresh)[0]
                pool = pool[np.argsort(-p[pool])]
                top_show = ", ".join(f"{tok.decode_id(v)!r}:{p[v]*100:.1f}%" for v in pool[:6])
                print(f"  {arm_specs[a]['name']:<44} | pool={len(pool):2d} | {top_show}")

        import json
        with open(OUT_JSON, "w", encoding="utf-8") as fp:
            json.dump(summary, fp, indent=2)
        print(f"\nDone in {time.time()-t0:.1f}s!")
    finally:
        loader.close()


if __name__ == "__main__":
    main()
