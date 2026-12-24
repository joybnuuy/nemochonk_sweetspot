#!/usr/bin/env python3
"""
Reproducible evaluation suite for:
  "Fermi-Dirac Occupancy Calibration for Cross-Layer MoE Expert Prefetching"

Evaluates Boltzmann/Softmax vs Grand-Canonical Fermi-Dirac vs Exact Canonical Z_K(beta)
on real NCTR v1 routing traces from Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview,
L=28 MoE layers, N=512 experts, K=10 active) across 4K (14,840 decode events) and
8K (23,632 decode events) OpenCode sessions.
"""
import argparse
import collections
import json
import math
import os
import time
import numpy as np

REC_DTYPE = np.dtype([
    ("pos", "<u4"),
    ("layer", "<u2"),
    ("flags", "<u2"),
    ("margin", "<f4"),
    ("top16_ids", "<u2", (16,)),
    ("top16_sel", "<f4", (16,)),
    ("chosen10", "<u2", (10,)),
])


def load_decode_trace(path: str):
    with open(path, "rb") as f:
        hdr = f.read(8)
        assert hdr[:4] == b"NCTR", f"Bad magic: {hdr[:4]!r}"
        raw = f.read()
    arr = np.frombuffer(raw[: (len(raw) // 128) * 128], dtype=REC_DTYPE)
    uniq_layers = sorted(set(int(x) for x in np.unique(arr["layer"])))
    lmap = {l: i for i, l in enumerate(uniq_layers)}
    L = len(uniq_layers)

    # Separate prefill and decode events
    is_dec = (arr["flags"] & 1) != 0
    pf = arr[~is_dec]
    dc = arr[is_dec]

    # Group decode records by step (each decode step emits L=28 layer records in order)
    # Build dense (L, T_dec, 16) top16_ids, top16_sel, and (L, T_dec, 10) chosen10
    per_layer_recs = [[] for _ in range(L)]
    for r in dc:
        per_layer_recs[lmap[int(r["layer"])]].append(r)
    T_dec = min(len(v) for v in per_layer_recs)

    top16_ids = np.zeros((L, T_dec, 16), dtype=np.int32)
    top16_sel = np.zeros((L, T_dec, 16), dtype=np.float32)
    chosen10 = np.zeros((L, T_dec, 10), dtype=np.int32)
    for l in range(L):
        for t in range(T_dec):
            r = per_layer_recs[l][t]
            top16_ids[l, t] = r["top16_ids"]
            top16_sel[l, t] = r["top16_sel"]
            chosen10[l, t] = r["chosen10"]

    # Also compute prefill empirical frequencies per (layer, expert) for warm initialization
    pf_counts = np.zeros((L, 512), dtype=np.float64)
    for r in pf:
        li = lmap[int(r["layer"])]
        for eid in r["chosen10"]:
            pf_counts[li, int(eid)] += 1.0
    pf_freq = pf_counts / np.maximum(pf_counts.sum(axis=1, keepdims=True), 1.0) * 10.0

    return uniq_layers, pf_freq, top16_ids, top16_sel, chosen10


def build_ema_predictor_scores(pf_freq, top16_ids, top16_sel, lam=0.25):
    """
    Causal online EMA predictor over all N=512 experts per layer:
    At step t, predicts token t's experts using ONLY observations from prefill & steps 0..t-1!
    Maintains both:
      - `score_ema[l, t, 512]`: exponentially-weighted router score + prefill log-prior
      - `score_t1[l, t, 512]`:  pure previous-token (t-1) observed top-16 score + prefill prior
    """
    L, T, _ = top16_ids.shape
    N = 512
    # Log-frequency prior from prefill (smooth baseline for unseen experts)
    prior = np.log(pf_freq + 1e-3).astype(np.float32)
    prior = (prior - prior.mean(axis=1, keepdims=True)) / (prior.std(axis=1, keepdims=True) + 1e-6)

    score_ema = np.zeros((L, T, N), dtype=np.float32)
    score_t1 = np.zeros((L, T, N), dtype=np.float32)

    state_ema = np.zeros((L, N), dtype=np.float32)
    # Seed EMA mildly with prefill frequency
    state_ema[:] = pf_freq.astype(np.float32) * 0.5

    for t in range(T):
        # Prediction for step t uses ONLY state BEFORE observing step t
        score_ema[:, t, :] = state_ema + 0.15 * prior
        if t == 0:
            score_t1[:, t, :] = 0.25 * prior
        else:
            s_prev = 0.15 * prior.copy()
            for l in range(L):
                ids = top16_ids[l, t - 1]
                sels = top16_sel[l, t - 1]
                # Normalized score boost for experts seen in top-16 of t-1
                s_min = float(sels[-1])
                s_max = float(sels[0])
                span = max(s_max - s_min, 1e-4)
                for k in range(16):
                    # Give positive boost proportional to router score + rank
                    s_prev[l, ids[k]] += 1.0 + 1.5 * ((float(sels[k]) - s_min) / span)
            score_t1[:, t, :] = s_prev

        # Now update causal EMA with step t's observed top-16 router outputs
        state_ema *= (1.0 - lam)
        for l in range(L):
            ids = top16_ids[l, t]
            sels = top16_sel[l, t]
            s_min = float(sels[-1])
            s_max = float(sels[0])
            span = max(s_max - s_min, 1e-4)
            for k in range(16):
                obs = 1.0 + 1.5 * ((float(sels[k]) - s_min) / span)
                state_ema[l, ids[k]] += lam * obs

    return score_ema, score_t1


def boltzmann_marginals(scores: np.ndarray, beta: float, K: int = 10) -> np.ndarray:
    z = scores.astype(np.float64) * beta
    z -= np.max(z, axis=-1, keepdims=True)
    ez = np.exp(z)
    q = ez / np.sum(ez, axis=-1, keepdims=True)
    return np.clip(q * K, 1e-12, 1.0 - 1e-12)


def grand_canonical_fermi_dirac(scores: np.ndarray, beta: float, K: int = 10) -> np.ndarray:
    orig_shape = scores.shape
    S = scores.reshape(-1, orig_shape[-1]).astype(np.float64)
    lo = np.min(S, axis=1, keepdims=True) - 25.0 / max(beta, 1e-6)
    hi = np.max(S, axis=1, keepdims=True) + 25.0 / max(beta, 1e-6)
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        p = 1.0 / (1.0 + np.exp(-np.clip(beta * (S - mid), -50.0, 50.0)))
        s_sum = np.sum(p, axis=1, keepdims=True)
        lo = np.where(s_sum > K, mid, lo)
        hi = np.where(s_sum <= K, mid, hi)
    mu = 0.5 * (lo + hi)
    p = 1.0 / (1.0 + np.exp(-np.clip(beta * (S - mu), -50.0, 50.0)))
    return np.clip(p, 1e-12, 1.0 - 1e-12).reshape(orig_shape)


def canonical_fd_exact_batch(scores_2d: np.ndarray, beta: float, K: int = 10) -> np.ndarray:
    """Vectorized exact O(N*K) log-domain forward-backward DP for canonical Z_K(beta) across all T rows at once!"""
    T, N = scores_2d.shape
    NEG_INF = -1e300
    x = scores_2d.astype(np.float64) * beta
    xs = x - np.max(x, axis=1, keepdims=True)  # (T, N)

    fwd = np.full((N + 1, T, K + 1), NEG_INF, dtype=np.float64)
    fwd[0, :, 0] = 0.0
    for i in range(N):
        xi = xs[:, i : i + 1]  # (T, 1)
        fwd[i + 1, :, 0] = 0.0
        fwd[i + 1, :, 1 : K + 1] = np.logaddexp(fwd[i, :, 1 : K + 1], fwd[i, :, 0:K] + xi)
    log_Z = fwd[N, :, K]  # (T,)

    bwd = np.full((N + 1, T, K + 1), NEG_INF, dtype=np.float64)
    bwd[N, :, 0] = 0.0
    for i in range(N - 1, -1, -1):
        xi = xs[:, i : i + 1]
        bwd[i, :, 0] = 0.0
        bwd[i, :, 1 : K + 1] = np.logaddexp(bwd[i + 1, :, 1 : K + 1], bwd[i + 1, :, 0:K] + xi)

    # comb: (N, T, K) -> logsumexp over K
    comb = fwd[:N, :, :K] + bwd[1:, :, K - 1 :: -1]
    cmax = np.max(comb, axis=2, keepdims=True)
    log_num = xs.T + (cmax[:, :, 0] + np.log(np.sum(np.exp(comb - cmax), axis=2)))  # (N, T)
    return np.clip(np.exp(log_num - log_Z[None, :]), 1e-12, 1.0 - 1e-12).T


def bernoulli_bce(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return float(np.mean(-np.sum(y * np.log(p) + (1.0 - y) * np.log(1.0 - p), axis=-1)))


def brier_score(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.sum((p - y) ** 2, axis=-1)))


def calibration_ece_and_bins(p: np.ndarray, y: np.ndarray, n_bins: int = 10):
    pf = p.reshape(-1)
    yf = y.reshape(-1)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins = []
    tot = len(pf)
    # Also track saturated predictions (p >= 0.999) specifically!
    sat_mask = pf >= 0.999
    sat_frac = float(np.mean(sat_mask))
    sat_acc = float(np.mean(yf[sat_mask])) if np.any(sat_mask) else None
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (pf >= lo) & (pf < hi if b < n_bins - 1 else pf <= hi)
        cnt = int(np.sum(m))
        if cnt > 0:
            conf = float(np.mean(pf[m]))
            acc = float(np.mean(yf[m]))
            ece += (cnt / tot) * abs(acc - conf)
            bins.append({"bin": [round(lo, 2), round(hi, 2)], "count": cnt, "mean_p": round(conf, 4), "emp_hit": round(acc, 4)})
        else:
            bins.append({"bin": [round(lo, 2), round(hi, 2)], "count": 0, "mean_p": None, "emp_hit": None})
    return float(ece), bins, sat_frac, sat_acc


def cross_layer_budget_recall(p_all: np.ndarray, true_topk: np.ndarray, budgets):
    L, T_eval, E = p_all.shape
    res = {}
    for B in budgets:
        hits = 0
        for t in range(T_eval):
            flat_p = p_all[:, t, :].reshape(-1)
            idx = np.argpartition(-flat_p, B)[:B]
            chosen = set(idx.tolist())
            for l in range(L):
                base = l * E
                for eid in true_topk[l, t]:
                    if (base + int(eid)) in chosen:
                        hits += 1
        res[B] = round(hits / (T_eval * L * 10.0) * 100.0, 2)
    return res


def uniform_per_layer_recall(scores_all: np.ndarray, true_topk: np.ndarray, budgets):
    L, T_eval, _ = scores_all.shape
    res = {}
    for B in budgets:
        k_per = max(1, B // L)
        hits = 0
        for l in range(L):
            pred = np.argpartition(-scores_all[l], k_per, axis=-1)[:, :k_per]
            for t in range(T_eval):
                hits += len(set(pred[t].tolist()) & set(true_topk[l, t].tolist()))
        res[B] = round(hits / (T_eval * L * 10.0) * 100.0, 2)
    return res


def cache_aware_prefetch_eval(p_all: np.ndarray, true_topk: np.ndarray, vram_cap: int = 2733, thresholds=(0.25, 0.40, 0.50, 0.65)):
    """
    Simulate global LRU VRAM cache (vram_cap=2733 slots) over held-out decode tokens:
    Only consider prefetching experts NOT currently resident in VRAM!
    Report: (1) miss-prefetch precision (% of prefetched misses actually used at step t),
            (2) miss coverage (% of all true VRAM misses caught by prefetching),
            (3) average prefetches issued per token.
    """
    L, T_eval, E = p_all.shape
    out = {}
    for tau in thresholds:
        cache = collections.OrderedDict()
        # Warm cache on first 20% of held-out tokens before measuring
        warm = min(80, T_eval // 5)
        tot_misses = 0
        pref_issued = 0
        pref_hits = 0
        for t in range(T_eval):
            if t >= warm:
                # Candidate prefetches: p >= tau AND not in VRAM
                pref_set = set()
                for l in range(L):
                    cand = np.where(p_all[l, t] >= tau)[0]
                    for eid in cand:
                        key = (l, int(eid))
                        if key not in cache:
                            pref_set.add(key)
                pref_issued += len(pref_set)
                for l in range(L):
                    for eid in true_topk[l, t]:
                        key = (l, int(eid))
                        if key not in cache:
                            tot_misses += 1
                            if key in pref_set:
                                pref_hits += 1
            # Advance true LRU cache with actual chosen experts
            for l in range(L):
                for eid in true_topk[l, t]:
                    key = (l, int(eid))
                    if key in cache:
                        cache.move_to_end(key)
                    else:
                        cache[key] = True
                        if len(cache) > vram_cap:
                            cache.popitem(last=False)
        n_meas = max(1, T_eval - warm)
        prec = (pref_hits / pref_issued * 100.0) if pref_issued > 0 else 0.0
        cov = (pref_hits / tot_misses * 100.0) if tot_misses > 0 else 0.0
        out[str(tau)] = {
            "pref_per_tok": round(pref_issued / n_meas, 2),
            "precision_pct": round(prec, 2),
            "miss_cov_pct": round(cov, 2),
            "misses_per_tok": round(tot_misses / n_meas, 2),
        }
    return out


def eval_trace(name: str, path: str, run_canonical: bool = True):
    t0 = time.time()
    uniq_layers, pf_freq, top16_ids, top16_sel, chosen10 = load_decode_trace(path)
    L, T_dec, _ = top16_ids.shape
    score_ema, score_t1 = build_ema_predictor_scores(pf_freq, top16_ids, top16_sel, lam=0.25)

    # Skip first 16 decode tokens for EMA warm-in, then 50/50 chronological train/test split
    start = 16
    split = start + (T_dec - start) // 2
    y_all = np.zeros((L, T_dec, 512), dtype=np.float64)
    for l in range(L):
        for t in range(T_dec):
            y_all[l, t, chosen10[l, t]] = 1.0

    betas = np.geomspace(0.4, 14.0, 16)
    budgets = [70, 140, 210, 280, 350]
    results = {
        "trace": name,
        "L": L,
        "T_dec_total": T_dec,
        "T_train": split - start,
        "T_test": T_dec - split,
        "test_events": (T_dec - split) * L,
        "phys_layers": uniq_layers,
        "predictors": {},
    }

    for pname, scores in [("EMA_SpatioTemporal", score_ema), ("PrevTok_Temporal", score_t1)]:
        s_tr, y_tr = scores[:, start:split, :], y_all[:, start:split, :]
        s_te, y_te, tk_te = scores[:, split:, :], y_all[:, split:, :], chosen10[:, split:, :]

        # Tune global beta
        best_b_boltz = float(min(betas, key=lambda b: bernoulli_bce(boltzmann_marginals(s_tr, b), y_tr)))
        best_b_fd = float(min(betas, key=lambda b: bernoulli_bce(grand_canonical_fermi_dirac(s_tr, b), y_tr)))

        # Tune per-layer beta_L
        p_boltz_L = np.empty_like(y_te)
        p_fd_L = np.empty_like(y_te)
        p_canon_L = np.empty_like(y_te) if run_canonical else None
        per_layer_temps = []
        for l in range(L):
            b_bl = float(min(betas, key=lambda b: bernoulli_bce(boltzmann_marginals(s_tr[l], b), y_tr[l])))
            b_fl = float(min(betas, key=lambda b: bernoulli_bce(grand_canonical_fermi_dirac(s_tr[l], b), y_tr[l])))
            p_boltz_L[l] = boltzmann_marginals(s_te[l], b_bl)
            p_fd_L[l] = grand_canonical_fermi_dirac(s_te[l], b_fl)
            if run_canonical:
                # Compute exact canonical DP on first 64 test tokens per layer (1,792 exact 512x10 DPs!)
                p_canon_L[l, :64] = canonical_fd_exact_batch(s_te[l, :64], b_fl, K=10)
                p_canon_L[l, 64:] = p_fd_L[l, 64:]
            # Per-layer empirical entropy on held-out test tokens
            cnts = np.bincount(tk_te[l].reshape(-1), minlength=512).astype(np.float64)
            probs = cnts / cnts.sum()
            ent = float(-np.sum(probs[probs > 0] * np.log2(probs[probs > 0])))
            per_layer_temps.append({
                "moe_idx": l,
                "phys_layer": uniq_layers[l],
                "entropy_bits": round(ent, 3),
                "beta_fd": round(b_fl, 4),
                "T_fd": round(1.0 / b_fl, 4),
                "beta_boltz": round(b_bl, 4),
                "T_boltz": round(1.0 / b_bl, 4),
            })

        p_b1 = boltzmann_marginals(s_te, 1.0)
        p_bg = boltzmann_marginals(s_te, best_b_boltz)
        p_fg = grand_canonical_fermi_dirac(s_te, best_b_fd)

        unif_rec = uniform_per_layer_recall(s_te, tk_te, budgets)

        models_out = {}
        model_list = [
            ("Boltzmann_T1", p_b1),
            ("Boltzmann_GlobalT", p_bg),
            ("FermiDirac_GlobalT", p_fg),
            ("Boltzmann_PerLayerT", p_boltz_L),
            ("FermiDirac_PerLayerT", p_fd_L),
        ]
        for mname, pm in model_list:
            bce = bernoulli_bce(pm, y_te)
            br = brier_score(pm, y_te)
            ece, bins, sat_frac, sat_acc = calibration_ece_and_bins(pm, y_te)
            rec = cross_layer_budget_recall(pm, tk_te, budgets)
            models_out[mname] = {
                "bce_nats": round(bce, 4),
                "brier": round(br, 4),
                "ece": round(ece, 6),
                "sat_p999_pct": round(sat_frac * 100.0, 3),
                "sat_p999_emp_hit": round(sat_acc * 100.0, 2) if sat_acc is not None else None,
                "budget_recall": rec,
                "reliability_bins": bins,
            }

        canon_cmp = None
        if run_canonical:
            # Exact comparison on the 64 * 28 = 1,792 events where exact DP was computed
            p_gc_sub = p_fd_L[:, :64, :]
            p_ex_sub = p_canon_L[:, :64, :]
            y_sub = y_te[:, :64, :]
            diff = np.abs(p_gc_sub - p_ex_sub)
            canon_cmp = {
                "n_events": 64 * L,
                "bce_gc": round(bernoulli_bce(p_gc_sub, y_sub), 4),
                "bce_exact_canon": round(bernoulli_bce(p_ex_sub, y_sub), 4),
                "mean_abs_diff": round(float(np.mean(diff)), 6),
                "p99_abs_diff": round(float(np.percentile(diff, 99)), 6),
                "max_abs_diff": round(float(np.max(diff)), 6),
            }

        # Cache-aware miss-prefetch evaluation (FD vs Boltzmann)
        cache_fd = cache_aware_prefetch_eval(p_fd_L, tk_te)
        cache_boltz = cache_aware_prefetch_eval(p_boltz_L, tk_te)

        results["predictors"][pname] = {
            "global_beta_boltz": round(best_b_boltz, 4),
            "global_beta_fd": round(best_b_fd, 4),
            "uniform_budget_recall": unif_rec,
            "models": models_out,
            "canonical_vs_grand_canonical": canon_cmp,
            "cache_aware_prefetch": {"FermiDirac_PerLayerT": cache_fd, "Boltzmann_PerLayerT": cache_boltz},
            "per_layer_temps": per_layer_temps,
        }

        print(f"\n=== {name} | {pname} (held-out {T_dec - split} tok x {L} layers = {(T_dec - split)*L} events) ===")
        print(f"  Uniform per-layer recall: {unif_rec}")
        for mname, md in models_out.items():
            print(
                f"  {mname:<22s} | BCE={md['bce_nats']:6.3f} | Brier={md['brier']:5.3f} | ECE={md['ece']:.5f} | "
                f"B@140={md['budget_recall'][140]:5.2f}% | B@280={md['budget_recall'][280]:5.2f}% | B@350={md['budget_recall'][350]:5.2f}%"
            )
        if canon_cmp:
            print(f"  GC vs Exact Canonical Z_K ({canon_cmp['n_events']} events): BCE {canon_cmp['bce_gc']} vs {canon_cmp['bce_exact_canon']} | mean|dp|={canon_cmp['mean_abs_diff']} max|dp|={canon_cmp['max_abs_diff']}")
        print(f"  Cache-aware prefetch @ tau=0.50: FD={cache_fd['0.5']} | Boltz={cache_boltz['0.5']}")

    print(f"[{name}] completed in {time.time() - t0:.1f}s")
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trace-4k", required=True)
    p.add_argument("--trace-8k", required=True)
    p.add_argument("--out-json", required=True)
    args = p.parse_args()

    out = {
        "4k": eval_trace("4K_OpenCode", args.trace_4k, run_canonical=True),
        "8k": eval_trace("8K_OpenCode", args.trace_8k, run_canonical=True),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved full paper evaluation JSON to {args.out_json}")


if __name__ == "__main__":
    main()
