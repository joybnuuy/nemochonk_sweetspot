import glob
import json
import math
import os
import struct
import tempfile
import time

import numpy as np

MODEL_DIR = os.environ.get("NEMOCHONK_HF_DIR", r"D:\models\models\mistralai\NemoChonk-Nano-95B-A7B-Preview")
TRACE_PATH = os.environ.get("NEMOCHONK_TRACE", os.path.join(tempfile.gettempdir(), "nemochonk_trace.npz"))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def rms_norm(x, w, eps=1e-5):
    var = np.mean(x * x, axis=-1, keepdims=True)
    return (x * (1.0 / np.sqrt(var + eps))) * w


def load_gate_weights(model_dir, moe_layer_ids):
    files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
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

    fps = [open(f, "rb") for f in files]
    def read_f32(name):
        fi, off, dt, sh, nb = index[name]
        fps[fi].seek(off)
        raw = fps[fi].read(nb)
        if dt == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16).reshape(sh)
            return (u16.astype(np.uint32) << 16).view(np.float32)
        return np.frombuffer(raw, dtype=np.float32).reshape(sh).copy()

    gates, biases, sc_norms = [], [], []
    try:
        for idx in moe_layer_ids:
            gates.append(read_f32(f"layers.{idx}.gate.weight"))
            biases.append(read_f32(f"layers.{idx}.router_biases"))
            sc_norms.append(read_f32(f"layers.{idx}.shortcut_moe_pre_norm.weight"))
    finally:
        for fp in fps:
            fp.close()
    return np.stack(gates, axis=0), np.stack(biases, axis=0), np.stack(sc_norms, axis=0)


def topk_recall(pred_scores, true_topk, k_pred=10):
    """pred_scores: (..., 512), true_topk: (..., 10) -> mean fraction of true_topk found in pred top-k_pred."""
    pred_ids = np.argpartition(-pred_scores, k_pred, axis=-1)[..., :k_pred]
    flat_p = pred_ids.reshape(-1, k_pred)
    flat_t = true_topk.reshape(-1, 10)
    hits = 0
    for i in range(len(flat_t)):
        hits += len(set(flat_p[i].tolist()) & set(flat_t[i].tolist()))
    return hits / (len(flat_t) * 10.0)


# ==============================================================================
# Statistical Mechanics: Boltzmann vs Grand-Canonical Fermi-Dirac vs Exact Canonical Z_K
# ==============================================================================
def boltzmann_marginals(scores: np.ndarray, beta: float, K: int = 10) -> np.ndarray:
    """Boltzmann/Softmax: q_i = exp(beta*s_i)/Z(beta), scaled to expected occupancy K (clipped to [0, 1])."""
    z = scores * beta
    z = z - np.max(z, axis=-1, keepdims=True)
    ez = np.exp(z)
    q = ez / np.sum(ez, axis=-1, keepdims=True)
    return np.clip(q * K, 1e-12, 1.0 - 1e-12)


def grand_canonical_fermi_dirac(scores: np.ndarray, beta: float, K: int = 10) -> np.ndarray:
    """Solve sum_i 1 / (1 + exp(-beta*(s_i - mu))) = K for chemical potential mu per row."""
    orig_shape = scores.shape
    S = scores.reshape(-1, orig_shape[-1]).astype(np.float64)
    # Vectorized bisection for mu: lo = min(s) - 20/beta, hi = max(s) + 20/beta
    lo = np.min(S, axis=1, keepdims=True) - 30.0 / max(beta, 1e-6)
    hi = np.max(S, axis=1, keepdims=True) + 30.0 / max(beta, 1e-6)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        p = 1.0 / (1.0 + np.exp(-np.clip(beta * (S - mid), -60.0, 60.0)))
        s_sum = np.sum(p, axis=1, keepdims=True)
        # If sum > K, need higher mu to reduce occupancy
        lo = np.where(s_sum > K, mid, lo)
        hi = np.where(s_sum <= K, mid, hi)
    mu = 0.5 * (lo + hi)
    p = 1.0 / (1.0 + np.exp(-np.clip(beta * (S - mu), -60.0, 60.0)))
    return np.clip(p, 1e-12, 1.0 - 1e-12).reshape(orig_shape)


def canonical_fermi_dirac_marginals_and_nll(scores_1d: np.ndarray, beta: float, true_top10: np.ndarray, K: int = 10):
    """Exact canonical partition function Z_K(beta) = sum_{|S|=K} exp(beta * sum_{i in S} s_i)
    via log-domain elementary symmetric polynomial DP (exact O(N*K)), returning:
      - marginal inclusion probabilities P(i in S) for all N=512 experts
      - exact subset NLL = log Z_K(beta) - beta * sum_{i in true_top10} s_i
    """
    x = scores_1d.astype(np.float64) * beta
    # Shift by max for numerical stability: shifts log Z_K by K * m
    m = np.max(x)
    xs = x - m
    N = len(xs)

    # Forward DP: fwd[k] = log e_k(xs[:i]) for k = 0..K
    # Also compute backward DP to get exact marginals without division instability!
    NEG_INF = -1e300
    fwd = np.full((N + 1, K + 1), NEG_INF, dtype=np.float64)
    fwd[0, 0] = 0.0
    for i in range(N):
        xi = xs[i]
        fwd[i + 1, 0] = 0.0
        # fwd[i+1, k] = logaddexp(fwd[i, k], fwd[i, k-1] + xi)
        a = fwd[i, 1 : K + 1]
        b = fwd[i, 0:K] + xi
        fwd[i + 1, 1 : K + 1] = np.logaddexp(a, b)

    log_Z_shifted = fwd[N, K]

    bwd = np.full((N + 1, K + 1), NEG_INF, dtype=np.float64)
    bwd[N, 0] = 0.0
    for i in range(N - 1, -1, -1):
        xi = xs[i]
        bwd[i, 0] = 0.0
        a = bwd[i + 1, 1 : K + 1]
        b = bwd[i + 1, 0:K] + xi
        bwd[i, 1 : K + 1] = np.logaddexp(a, b)

    # Exact marginal: log P(i in S) = xi + logsumexp_{k=0..K-1}(fwd[i, k] + bwd[i+1, K-1-k]) - log_Z_shifted
    # Vectorized over all i=0..N-1:
    # fwd[:N, :K] + bwd[1:, K-1::-1] -> shape (N, K)
    comb = fwd[:N, :K] + bwd[1:, K - 1 :: -1]
    cmax = np.max(comb, axis=1, keepdims=True)
    log_num = xs + (cmax[:, 0] + np.log(np.sum(np.exp(comb - cmax), axis=1)))
    p_marg = np.clip(np.exp(log_num - log_Z_shifted), 1e-12, 1.0 - 1e-12)

    nll_subset = float(log_Z_shifted - np.sum(xs[true_top10]))
    return p_marg, nll_subset


def bernoulli_bce(p: np.ndarray, y: np.ndarray) -> float:
    """Lost entropy (sum of binary cross-entropy across 512 experts, averaged over tokens/layers)."""
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return float(np.mean(-np.sum(y * np.log(p) + (1.0 - y) * np.log(1.0 - p), axis=-1)))


def brier_score(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.sum((p - y) ** 2, axis=-1)))


def cross_layer_budget_recall(p_all: np.ndarray, true_topk: np.ndarray, budget_per_token: int) -> float:
    """p_all: (28, T_eval, 512), true_topk: (28, T_eval, 10).
    For each token, pick top `budget_per_token` (layer, expert) pairs globally by p_all!
    Returns fraction of all 280 true active experts prefetched!
    """
    L, T_eval, E = p_all.shape
    hits = 0
    for t in range(T_eval):
        flat_p = p_all[:, t, :].reshape(-1)  # (28 * 512,)
        chosen = set(np.argpartition(-flat_p, budget_per_token)[:budget_per_token].tolist())
        for l in range(L):
            base = l * E
            for eid in true_topk[l, t]:
                if (base + int(eid)) in chosen:
                    hits += 1
    return hits / (T_eval * L * 10.0)


def main():
    t0 = time.time()
    tr = np.load(TRACE_PATH)
    ids = tr["ids"]                     # (T,)
    embeds = tr["embeds"]               # (T, 3072)
    moe_layer_ids = tr["moe_layer_ids"] # (28,)
    router_logits = tr["router_logits"] # (28, T, 512)
    router_scores = tr["router_scores"] # (28, T, 512) = sigmoid(logits) + bias
    topk_ids = tr["topk_ids"]           # (28, T, 10)
    routed_inputs = tr["routed_inputs"] # (28, T, 3072)
    h_final = tr["h_final"]             # (T, 3072)
    h_mtp_out = tr["h_mtp_out"]         # (T-1, 3072)  -> predicts state for pos t+1!
    T = len(ids)
    L = len(moe_layer_ids)
    print(f"Loaded trace: T={T} tokens, L={L} MoE layers ({moe_layer_ids[0]}..{moe_layer_ids[-1]})")

    gates, biases, sc_norms = load_gate_weights(MODEL_DIR, moe_layer_ids)

    # Evaluate prediction of token t+1's experts (for t = 0..T-2 -> target pos 1..T-1, T_eval = T - 1)
    T_eval = T - 1
    true_topk = topk_ids[:, 1:, :]  # (28, T-1, 10)
    y_true = np.zeros((L, T_eval, 512), dtype=np.float64)
    for l in range(L):
        for t in range(T_eval):
            y_true[l, t, true_topk[l, t]] = 1.0

    # Build predictor score matrices (28, T-1, 512) for token t+1:
    # 1. Input-token embedding -> layer L's own gate + bias (knowing next token from MTP!)
    pred_tok_embed = np.empty((L, T_eval, 512), dtype=np.float32)
    # 2. MTP predicted hidden state h_mtp_out[t] -> layer L's own gate + bias
    pred_mtp_h = np.empty((L, T_eval, 512), dtype=np.float32)
    # 3. Previous token temporal reuse (layer L's own router_scores at token t)
    pred_prev_tok = router_scores[:, :-1, :].copy()
    # 4. AdapMoE lookahead: layer L-1's routed_input at token t+1 -> layer L's gate + bias
    pred_prev_layer = np.empty((L, T_eval, 512), dtype=np.float32)

    for l in range(L):
        # Token embedding of token t+1 passed through layer L's pre-norm + gate
        e_norm = rms_norm(embeds[1:], sc_norms[l], 1e-5)
        pred_tok_embed[l] = sigmoid(e_norm @ gates[l].T) + biases[l][None, :]

        # MTP hidden state (already normed by mtp_norm, also try passing through sc_norm)
        m_norm = rms_norm(h_mtp_out, sc_norms[l], 1e-5)
        pred_mtp_h[l] = sigmoid(m_norm @ gates[l].T) + biases[l][None, :]

        if l == 0:
            pred_prev_layer[l] = pred_tok_embed[l]
        else:
            pl_norm = rms_norm(routed_inputs[l - 1, 1:], sc_norms[l], 1e-5)
            pred_prev_layer[l] = sigmoid(pl_norm @ gates[l].T) + biases[l][None, :]

    # ==========================================================================
    # PART 1: LAYER-BY-LAYER PREDICTABILITY (EARLY vs MID vs LAST LAYERS!)
    # ==========================================================================
    print("\n" + "=" * 115)
    print("PART 1: NEXT-TOKEN EXPERT PREDICTABILITY ACROSS ALL 28 MoE LAYERS (TOP-10 / TOP-20 RECALL)")
    print("=" * 115)
    print(f"{'Layer':<8} | {'TokEmbed @10':>12} | {'TokEmbed @20':>12} | {'MTP_h @10':>10} | {'MTP_h @20':>10} | {'PrevTok @10':>11} | {'PrevLyr @10':>11} | {'Blend* @10':>10}")
    print("-" * 115)

    # Simple fixed blend of available next-token signals (before layer runs):
    # Early layers favor TokEmbed, late layers favor MTP_h, all layers get PrevTok
    pred_blend = np.empty_like(pred_tok_embed)
    for l in range(L):
        # Standardize each score vector per (layer, token) before blending
        def zscore(a):
            return (a - np.mean(a, axis=-1, keepdims=True)) / (np.std(a, axis=-1, keepdims=True) + 1e-6)
        # Weight early/late smoothly by depth
        depth = l / (L - 1)
        w_tok = max(0.1, 1.0 - 1.5 * depth)
        w_mtp = 0.2 + 1.2 * (depth ** 2)
        w_prev = 0.4
        pred_blend[l] = w_tok * zscore(pred_tok_embed[l]) + w_mtp * zscore(pred_mtp_h[l]) + w_prev * zscore(pred_prev_tok[l])

        r_te10 = topk_recall(pred_tok_embed[l], true_topk[l], 10) * 100
        r_te20 = topk_recall(pred_tok_embed[l], true_topk[l], 20) * 100
        r_m10 = topk_recall(pred_mtp_h[l], true_topk[l], 10) * 100
        r_m20 = topk_recall(pred_mtp_h[l], true_topk[l], 20) * 100
        r_pt10 = topk_recall(pred_prev_tok[l], true_topk[l], 10) * 100
        r_pl10 = topk_recall(pred_prev_layer[l], true_topk[l], 10) * 100
        r_bl10 = topk_recall(pred_blend[l], true_topk[l], 10) * 100
        print(f"L{moe_layer_ids[l]:<2d} (#{l:02d}) | {r_te10:>11.1f}% | {r_te20:>11.1f}% | {r_m10:>9.1f}% | {r_m20:>9.1f}% | {r_pt10:>10.1f}% | {r_pl10:>10.1f}% | {r_bl10:>9.1f}%")

    print("-" * 115)
    print(f"{'AVERAGE':<8} | {topk_recall(pred_tok_embed, true_topk, 10)*100:>11.1f}% | {topk_recall(pred_tok_embed, true_topk, 20)*100:>11.1f}% | "
          f"{topk_recall(pred_mtp_h, true_topk, 10)*100:>9.1f}% | {topk_recall(pred_mtp_h, true_topk, 20)*100:>9.1f}% | "
          f"{topk_recall(pred_prev_tok, true_topk, 10)*100:>10.1f}% | {topk_recall(pred_prev_layer, true_topk, 10)*100:>10.1f}% | "
          f"{topk_recall(pred_blend, true_topk, 10)*100:>9.1f}%")

    # Also check: what about raw logits (without bias) vs score+bias, and does MTP+TokEmbed improve at the VERY last layers?
    print(f"\n  Early 5 MoE layers (L{moe_layer_ids[0]}-L{moe_layer_ids[4]}) TokEmbed@10 = {topk_recall(pred_tok_embed[:5], true_topk[:5], 10)*100:.1f}% | @20 = {topk_recall(pred_tok_embed[:5], true_topk[:5], 20)*100:.1f}%")
    print(f"  Mid 18 MoE layers (L{moe_layer_ids[5]}-L{moe_layer_ids[22]}) TokEmbed@10 = {topk_recall(pred_tok_embed[5:23], true_topk[5:23], 10)*100:.1f}% | MTP_h@10 = {topk_recall(pred_mtp_h[5:23], true_topk[5:23], 10)*100:.1f}%")
    print(f"  Last 5 MoE layers (L{moe_layer_ids[23]}-L{moe_layer_ids[27]}) TokEmbed@10 = {topk_recall(pred_tok_embed[23:], true_topk[23:], 10)*100:.1f}% | MTP_h@10 = {topk_recall(pred_mtp_h[23:], true_topk[23:], 10)*100:.1f}% | @20 = {topk_recall(pred_mtp_h[23:], true_topk[23:], 20)*100:.1f}%")

    # ==========================================================================
    # PART 2: PARTITION FUNCTION Z & FERMI-DIRAC vs BOLTZMANN/SOFTMAX
    # ==========================================================================
    print("\n" + "=" * 115)
    print("PART 2: STATISTICAL MECHANICS -- BOLTZMANN (SOFTMAX) vs GRAND-CANONICAL FERMI-DIRAC vs EXACT CANONICAL Z_K")
    print("=" * 115)

    # Test on TWO real predictors:
    # (A) AdapMoE lookahead (pred_prev_layer — strong signal across all 28 layers!)
    # (B) Next-token MTP+TokEmbed+PrevTok blend (pred_blend — zero-lookahead next-token prediction!)
    for pname, scores_raw in [
        ("Prev-Layer Lookahead (AdapMoE)", pred_prev_layer),
        ("Next-Token Predictor (TokEmbed+MTP+PrevTok)", pred_blend),
    ]:
        print(f"\n--- Predictor: {pname} ---")
        # Split tokens into first half (tune T/beta) and second half (held-out eval!)
        split = T_eval // 2
        s_tr, y_tr = scores_raw[:, :split, :], y_true[:, :split, :]
        s_te, y_te, tk_te = scores_raw[:, split:, :], y_true[:, split:, :], true_topk[:, split:, :]

        # Tune single global beta (1/T) on train half for Boltzmann and for Grand-Canonical Fermi-Dirac
        # (Also test per-layer tuned beta!)
        betas = np.geomspace(0.2, 25.0, 28)

        best_b_boltz = min(betas, key=lambda b: bernoulli_bce(boltzmann_marginals(s_tr, b), y_tr))
        best_b_fd = min(betas, key=lambda b: bernoulli_bce(grand_canonical_fermi_dirac(s_tr, b), y_tr))

        # Per-layer beta tuning (allows each layer's temperature T_L to reflect its predictability!)
        p_boltz_perL = np.empty_like(y_te)
        p_fd_perL = np.empty_like(y_te)
        p_canon_perL = np.empty_like(y_te)
        canon_nlls = []
        for l in range(L):
            b_bl = min(betas, key=lambda b: bernoulli_bce(boltzmann_marginals(s_tr[l], b), y_tr[l]))
            b_fl = min(betas, key=lambda b: bernoulli_bce(grand_canonical_fermi_dirac(s_tr[l], b), y_tr[l]))
            p_boltz_perL[l] = boltzmann_marginals(s_te[l], b_bl)
            p_fd_perL[l] = grand_canonical_fermi_dirac(s_te[l], b_fl)
            for t in range(s_te.shape[1]):
                pm, nll = canonical_fermi_dirac_marginals_and_nll(s_te[l, t], b_fl, tk_te[l, t], K=10)
                p_canon_perL[l, t] = pm
                canon_nlls.append(nll)

        p_boltz_T1 = boltzmann_marginals(s_te, 1.0)
        p_boltz_Topt = boltzmann_marginals(s_te, best_b_boltz)
        p_fd_Topt = grand_canonical_fermi_dirac(s_te, best_b_fd)

        # Also evaluate standard fixed 10/layer baseline for cross-layer budget B=280
        fixed_280 = topk_recall(s_te, tk_te, 10) * 100

        print(f"  Held-out eval ({s_te.shape[1]} tokens x 28 layers = {s_te.shape[1]*28} routing events):")
        print(f"  {'Model':<38} | {'Lost Ent (BCE)':>14} | {'Brier':>7} | {'Budget@140':>10} | {'Budget@280':>10} | {'Budget@420':>10}")
        print("  " + "-" * 104)
        for mname, pm in [
            ("Boltzmann / Softmax (T=1.0)", p_boltz_T1),
            (f"Boltzmann / Softmax (T*={1/best_b_boltz:.2f})", p_boltz_Topt),
            (f"Grand-Canon Fermi-Dirac (T*={1/best_b_fd:.2f})", p_fd_Topt),
            ("Per-layer T_L Boltzmann / Softmax", p_boltz_perL),
            ("Per-layer T_L Grand-Canon Fermi-Dirac", p_fd_perL),
            ("Per-layer T_L Exact Canonical Z_K", p_canon_perL),
        ]:
            bce = bernoulli_bce(pm, y_te)
            br = brier_score(pm, y_te)
            r140 = cross_layer_budget_recall(pm, tk_te, 140) * 100
            r280 = cross_layer_budget_recall(pm, tk_te, 280) * 100
            r420 = cross_layer_budget_recall(pm, tk_te, 420) * 100
            print(f"  {mname:<38} | {bce:>14.3f} | {br:>7.3f} | {r140:>9.2f}% | {r280:>9.2f}% | {r420:>9.2f}%")
        print(f"  (Uniform 10/layer fixed budget @ 280 = {fixed_280:.2f}% | Canonical Z_K subset NLL = {np.mean(canon_nlls):.2f} nats)")

    # ==========================================================================
    # PART 3: BONUS EXP 2 -- TEMPORAL REUSE & REAL CACHE HIT-RATE CURVE!
    # ==========================================================================
    print("\n" + "=" * 115)
    print("PART 3: REAL EXPERT ACCESS TRACE STATS (TEMPORAL REUSE & LRU CACHE HIT-RATE CURVE)")
    print("=" * 115)
    # Consecutive-token overlap (same expert active at t and t+1 in same layer)
    reuse = []
    for l in range(L):
        for t in range(T - 1):
            reuse.append(len(set(topk_ids[l, t].tolist()) & set(topk_ids[l, t + 1].tolist())) / 10.0)
    print(f"  Consecutive-token expert reuse (t -> t+1): {np.mean(reuse)*100:.2f}%")
    uniq_per_layer = [len(np.unique(topk_ids[l])) for l in range(L)]
    print(f"  Unique experts touched over {T} tokens: avg {np.mean(uniq_per_layer):.1f}/512 per layer (total {sum(uniq_per_layer)}/{28*512})")

    # Simple LRU simulation over the trace across cache capacities (in number of experts)
    from collections import OrderedDict
    for cap in [512, 1024, 2000, 2500, 4000]:
        cache = OrderedDict()
        hits = total = 0
        for t in range(T):
            for l in range(L):
                for eid in topk_ids[l, t]:
                    key = (l, int(eid))
                    total += 1
                    if key in cache:
                        hits += 1
                        cache.move_to_end(key)
                    else:
                        cache[key] = True
                        if len(cache) > cap:
                            cache.popitem(last=False)
        print(f"  LRU Cache ({cap:4d} experts = {cap*3.34/1000:5.2f} GB MXFP4): hit rate = {hits/total*100:5.1f}% (note: cold start over {T} tokens)")

    print(f"\nOffline evaluation done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
