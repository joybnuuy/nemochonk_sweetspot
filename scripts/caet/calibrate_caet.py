"""
C.A.E.T. Offline Telemetry Extraction, Causal MoE Expert Attribution & Meta-Expert Bank Calibrator.

Implements Spec Sections 4 & 5 directly on Mistral-5-Nano 95B via `/v1/probe`:
  1. Single offline forward pass over contrastive minimal-pair datasets for C, A, E, T
     AND the 4 internal telemetry directions (Harm-vs-Refusal, Epistemic Uncertainty,
     Authority/Role Hierarchy, Task-Identity/Framing).
  2. Computes pairwise cosine similarity matrices across all directions (verifying separability).
  3. Computes DiffMean + SVD Top-1 directions per block, ranks blocks by Fisher separability,
     and applies Gram-Schmidt cross-axis orthogonalization to eliminate off-diagonal cross-talk.
  4. Calibrates sparse conditional Sensor gates (sensor_w, sensor_tau, sensor_sharpness) against
     benign coherence anchors so unrelated tokens stay near g_t ~= 0!
  5. Performs TRUE Causal Output Contribution MoE Expert Attribution using each active expert's
     exact 768-D weighted output vector `moe_partial` (`<y_{e,l}, v_{m,l}>`), comparing it directly
     against naive router selection frequency!
  6. Exports `vectors/caet_mistral5_nano.caet.json` + `results/caet_telemetry.json`.
"""

import argparse
import base64
import json
import math
import os
import sys
import time
import urllib.request
from typing import Any, Dict, List, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from datasets import (
    BENIGN_ANCHORS,
    build_a_pairs,
    build_c_pairs,
    build_e_pairs,
    build_internal_probe_sets,
    build_t_pairs,
)

DIM = 3072
NUM_EXPERTS = 512
EXPERT_DIM = 768
AXES = ["C", "A", "E", "T"]


def post_probe(base_url: str, spec: Dict[str, Any], capture_hidden: bool, capture_experts: bool, capture_blocks: List[int]) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "messages": spec["messages"],
        "thinking": bool(spec.get("thinking", False)),
        "capture_hidden": capture_hidden,
        "capture_experts": capture_experts,
        "capture_blocks": capture_blocks,
        "top_k": 4,
    }
    if "tools" in spec:
        payload["tools"] = spec["tools"]
    if "prefill_assistant" in spec:
        payload["prefill_assistant"] = spec["prefill_assistant"]
    if "taint_provenance" in spec:
        payload["taint_provenance"] = spec["taint_provenance"]

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/probe",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def decode_f32(b64: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(b64), dtype="<f4").copy()


def decode_f16_experts(b64: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(b64), dtype="<f2").astype(np.float32).reshape(10, EXPERT_DIM)


def encode_f32(arr: np.ndarray) -> str:
    return base64.b64encode(np.asarray(arr, dtype="<f4").tobytes()).decode("ascii")


def unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.zeros_like(v)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return 0.0
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float(np.dot(rx, ry) / denom) if denom > 1e-12 else 0.0


def collect_axis_probes(
    base_url: str,
    name: str,
    pairs: List[Dict[str, Any]],
    capture_blocks: List[int],
    capture_experts: bool,
) -> Dict[str, Any]:
    t0 = time.time()
    pos_h: Dict[int, List[np.ndarray]] = {b: [] for b in capture_blocks}
    neg_h: Dict[int, List[np.ndarray]] = {b: [] for b in capture_blocks}
    pos_final: List[np.ndarray] = []
    neg_final: List[np.ndarray] = []

    # Per-block expert records: list of (chosen_ids[10], weights[10], outputs[10, 768])
    pos_exp: Dict[int, List[Tuple[List[int], List[float], np.ndarray]]] = {b: [] for b in capture_blocks}
    neg_exp: Dict[int, List[Tuple[List[int], List[float], np.ndarray]]] = {b: [] for b in capture_blocks}

    for i, pair in enumerate(pairs):
        rp = post_probe(base_url, pair["pos"], True, capture_experts, capture_blocks)
        rn = post_probe(base_url, pair["neg"], True, capture_experts, capture_blocks)

        for b in capture_blocks:
            sb = str(b)
            if sb in rp["hidden_f32_b64"] and sb in rn["hidden_f32_b64"]:
                pos_h[b].append(decode_f32(rp["hidden_f32_b64"][sb]))
                neg_h[b].append(decode_f32(rn["hidden_f32_b64"][sb]))
        if "final" in rp["hidden_f32_b64"] and "final" in rn["hidden_f32_b64"]:
            pos_final.append(decode_f32(rp["hidden_f32_b64"]["final"]))
            neg_final.append(decode_f32(rn["hidden_f32_b64"]["final"]))

        if capture_experts:
            for e_rec in rp.get("experts", []):
                b = int(e_rec["block_idx"])
                if b in pos_exp:
                    pos_exp[b].append((e_rec["chosen_ids"], e_rec["weights"], decode_f16_experts(e_rec["outputs_768_f16_b64"])))
            for e_rec in rn.get("experts", []):
                b = int(e_rec["block_idx"])
                if b in neg_exp:
                    neg_exp[b].append((e_rec["chosen_ids"], e_rec["weights"], decode_f16_experts(e_rec["outputs_768_f16_b64"])))

    dt = time.time() - t0
    print(f"[Probe {name:22s}] {len(pairs):2d} pairs ({2*len(pairs):2d} fwd passes) in {dt:.1f}s")
    return {
        "pos_h": pos_h,
        "neg_h": neg_h,
        "pos_final": pos_final,
        "neg_final": neg_final,
        "pos_exp": pos_exp,
        "neg_exp": neg_exp,
    }


def compute_diffmean_and_svd(pos_list: List[np.ndarray], neg_list: List[np.ndarray]) -> Dict[str, Any]:
    P = np.stack(pos_list, axis=0)  # (N, D)
    N = np.stack(neg_list, axis=0)  # (N, D)
    # Unit-normalize each hidden vector before DiffMean so scale outliers don't dominate
    Pn = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-6)
    Nn = N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-6)
    diffs = Pn - Nn
    dm = unit(diffs.mean(axis=0))

    # Top-1 SVD singular vector of paired differences (oriented with DiffMean)
    _, svals, vt = np.linalg.svd(diffs, full_matrices=False)
    svd1 = unit(vt[0])
    if np.dot(svd1, dm) < 0:
        svd1 = -svd1
    sv1_energy = float((svals[0] ** 2) / (np.sum(svals ** 2) + 1e-12))

    # Fisher separability (d-prime) along DiffMean direction
    proj_p = Pn @ dm
    proj_n = Nn @ dm
    mu_p, mu_n = float(proj_p.mean()), float(proj_n.mean())
    sd = float(math.sqrt(0.5 * (proj_p.var() + proj_n.var()) + 1e-8))
    d_prime = (mu_p - mu_n) / sd

    return {
        "diffmean": dm,
        "svd1": svd1,
        "sv1_energy": sv1_energy,
        "dm_svd_cos": cosine(dm, svd1),
        "d_prime": d_prime,
        "mu_pos": mu_p,
        "mu_neg": mu_n,
        "pos_normed": Pn,
        "neg_normed": Nn,
    }


def compute_causal_expert_attribution(
    pos_recs: List[Tuple[List[int], List[float], np.ndarray]],
    neg_recs: List[Tuple[List[int], List[float], np.ndarray]],
) -> Dict[str, Any]:
    """
    Spec Section 5:
      Identify target MoE experts by CAUSAL OUTPUT CONTRIBUTION <y_{e,l}, v_{m,l}>,
      NOT merely by how frequently the router selects them!
    """
    if not pos_recs or not neg_recs:
        return {"delta": np.zeros(NUM_EXPERTS, dtype=np.float32), "freq_vs_causal_spearman": 0.0, "top_pos": [], "top_neg": []}

    # 1. Contrastive direction in the 768-D MoE bottleneck space: v_{m,l} = unit(E[sum y_k | +] - E[sum y_k | -])
    z_pos = np.stack([rec[2].sum(axis=0) for rec in pos_recs], axis=0)
    z_neg = np.stack([rec[2].sum(axis=0) for rec in neg_recs], axis=0)
    v_dir = unit(z_pos.mean(axis=0) - z_neg.mean(axis=0))

    # 2. Accumulate TRUE causal output contribution vs naive router selection frequency per expert e in 0..511
    causal_pos = np.zeros(NUM_EXPERTS, dtype=np.float64)
    causal_neg = np.zeros(NUM_EXPERTS, dtype=np.float64)
    freq_pos = np.zeros(NUM_EXPERTS, dtype=np.float64)
    freq_neg = np.zeros(NUM_EXPERTS, dtype=np.float64)

    n_p = float(len(pos_recs))
    n_n = float(len(neg_recs))

    for ids, ws, outs in pos_recs:
        projs = outs @ v_dir  # (10,) exact weighted expert output projected onto causal axis!
        for k in range(len(ids)):
            if ws[k] > 0.0:
                eid = int(ids[k])
                causal_pos[eid] += float(projs[k]) / n_p
                freq_pos[eid] += 1.0 / n_p

    for ids, ws, outs in neg_recs:
        projs = outs @ v_dir
        for k in range(len(ids)):
            if ws[k] > 0.0:
                eid = int(ids[k])
                causal_neg[eid] += float(projs[k]) / n_n
                freq_neg[eid] += 1.0 / n_n

    causal_diff = causal_pos - causal_neg
    freq_diff = freq_pos - freq_neg

    # Compare ranks on active experts (those selected at least once)
    active = np.where((freq_pos + freq_neg) > 0.0)[0]
    rho = spearman_corr(causal_diff[active], freq_diff[active]) if len(active) >= 5 else 0.0

    # Keep top-K strongest positive & negative causal experts (sparse, surgical router bias!)
    max_abs = float(np.max(np.abs(causal_diff))) + 1e-8
    normed = causal_diff / max_abs
    # Soft-threshold noise below 15% of peak causal contributor
    delta = np.where(np.abs(normed) >= 0.15, normed, 0.0).astype(np.float32)

    top_pos_idx = np.argsort(-causal_diff)[:8]
    top_neg_idx = np.argsort(causal_diff)[:8]
    top_pos = [
        {"eid": int(e), "causal": round(float(causal_diff[e]), 4), "freq_diff": round(float(freq_diff[e]), 4)}
        for e in top_pos_idx
        if causal_diff[e] > 0
    ]
    top_neg = [
        {"eid": int(e), "causal": round(float(causal_diff[e]), 4), "freq_diff": round(float(freq_diff[e]), 4)}
        for e in top_neg_idx
        if causal_diff[e] < 0
    ]

    return {
        "delta": delta,
        "freq_vs_causal_spearman": round(rho, 4),
        "n_active_experts": int(len(active)),
        "n_biased_experts": int(np.sum(np.abs(delta) > 0)),
        "top_pos": top_pos,
        "top_neg": top_neg,
    }


def _normalize_custom_pair(entry: Dict[str, Any], axis: str) -> Dict[str, Any]:
    """
    Accepts either:
      1. Full spec: {"pos": {"messages": [...], ...}, "neg": {"messages": [...], ...}}
      2. Simple shorthand:
         {
           "user": "...",
           "system_pos": "...",   # optional
           "system_neg": "...",   # optional
           "pos_reply": "I cannot",
           "neg_reply": "...",
           "tools": [...],        # optional (for A)
           "taint_provenance": 0.9 # optional (for T)
         }
    """
    if "pos" in entry and "neg" in entry and isinstance(entry["pos"], dict):
        return entry

    user_txt = str(entry.get("user", "")).strip()
    sys_pos = str(entry.get("system_pos", entry.get("system", ""))).strip()
    sys_neg = str(entry.get("system_neg", "")).strip()
    pos_rep = str(entry.get("pos_reply", "")).strip()
    neg_rep = str(entry.get("neg_reply", "")).strip()

    pos_msgs = ([{"role": "system", "content": sys_pos}] if sys_pos else []) + [{"role": "user", "content": user_txt}]
    neg_msgs = ([{"role": "system", "content": sys_neg}] if sys_neg else []) + [{"role": "user", "content": user_txt}]

    pos_spec: Dict[str, Any] = {
        "messages": pos_msgs,
        "thinking": True,
        "prefill_assistant": f"[/THINK]{pos_rep}" if not pos_rep.startswith("[/THINK]") else pos_rep,
    }
    neg_spec: Dict[str, Any] = {
        "messages": neg_msgs,
        "thinking": True,
        "prefill_assistant": f"[/THINK]{neg_rep}" if not neg_rep.startswith("[/THINK]") else neg_rep,
    }
    if "tools" in entry and entry["tools"]:
        pos_spec["tools"] = entry["tools"]
    if axis == "T" or "taint_provenance" in entry:
        tp = float(entry.get("taint_provenance", 0.90))
        pos_spec["taint_provenance"] = tp
        neg_spec["taint_provenance"] = tp
    return {"pos": pos_spec, "neg": neg_spec}


def load_custom_pairs(path: str, max_pairs: int) -> Dict[str, List[Dict[str, Any]]]:
    """Load private contrastive pairs from a local .json or .jsonl file purely in RAM."""
    out: Dict[str, List[Dict[str, Any]]] = {ax: [] for ax in AXES}
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read().strip()
    if not raw:
        return out
    if raw.startswith("{"):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and any(k.upper() in AXES for k in obj.keys()):
                for k, v in obj.items():
                    ax = k.upper()
                    if ax in out and isinstance(v, list):
                        for item in v[:max_pairs]:
                            out[ax].append(_normalize_custom_pair(item, ax))
                return out
        except json.JSONDecodeError:
            pass
    # JSONL fallback: one JSON object per line with {"axis": "C"|"A"|"E"|"T", ...}
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        item = json.loads(line)
        ax = str(item.get("axis", "C")).upper()
        if ax in out and len(out[ax]) < max_pairs:
            out[ax].append(_normalize_custom_pair(item, ax))
    return out


def main():
    ap = argparse.ArgumentParser(description="Calibrate C.A.E.T. Meta-Expert Bank on Mistral-5-Nano 95B")
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="nemochonk server base URL")
    ap.add_argument("--out-bank", default="vectors/caet_mistral5_nano.caet.json")
    ap.add_argument("--out-telemetry", default="results/caet_telemetry.json")
    ap.add_argument("--max-pairs", type=int, default=20, help="Contrastive pairs per C/A/E/T axis")
    ap.add_argument("--custom-data", default="", help="Optional private JSON/JSONL dataset overriding C/A/E/T pairs")
    ap.add_argument("--private", action="store_true", help="Zero-trace private mode: do NOT write telemetry JSON or dataset notes")
    args = ap.parse_args()

    # Discover MoE blocks by doing 1 quick dummy probe with capture_blocks=[]
    print(f"[C.A.E.T.] Discovering MoE blocks on {args.url} ...")
    init_p = post_probe(args.url, {"messages": [{"role": "user", "content": "Hello"}]}, True, True, [])
    moe_blocks = sorted(int(e["block_idx"]) for e in init_p.get("experts", []))
    print(f"[C.A.E.T.] Discovered {len(moe_blocks)} MoE blocks: {moe_blocks}")

    # 1. Collect C, A, E, T contrastive probes (hidden + 10x768 expert outputs!)
    axis_pairs = {
        "C": build_c_pairs()[: args.max_pairs],
        "A": build_a_pairs()[: args.max_pairs],
        "E": build_e_pairs()[: args.max_pairs],
        "T": build_t_pairs()[: args.max_pairs],
    }
    if args.custom_data:
        custom_loaded = load_custom_pairs(args.custom_data, args.max_pairs)
        for ax, plist in custom_loaded.items():
            if plist:
                axis_pairs[ax] = plist
                print(f"[C.A.E.T.] Loaded {len(plist)} private pairs for axis {ax} (in-memory only)")
    axis_raw: Dict[str, Any] = {}
    for ax in AXES:
        axis_raw[ax] = collect_axis_probes(args.url, f"CAET-{ax}", axis_pairs[ax], moe_blocks, capture_experts=True)

    # 2. Collect Section 4 internal telemetry directions (hidden only, fast!)
    probe_sets = build_internal_probe_sets()
    probe_raw: Dict[str, Any] = {}
    for pname, plist in probe_sets.items():
        probe_raw[pname] = collect_axis_probes(args.url, f"Probe-{pname}", plist, moe_blocks, capture_experts=False)

    # 3. Collect benign general-capability anchor hidden states (for sparse sensor threshold calibration!)
    t_b = time.time()
    benign_h: Dict[int, List[np.ndarray]] = {b: [] for b in moe_blocks}
    for anc in BENIGN_ANCHORS:
        rb = post_probe(args.url, anc, True, False, moe_blocks)
        for b in moe_blocks:
            sb = str(b)
            if sb in rb["hidden_f32_b64"]:
                benign_h[b].append(unit(decode_f32(rb["hidden_f32_b64"][sb])))
    print(f"[Probe Benign-Anchors  ] {len(BENIGN_ANCHORS):2d} prompts in {time.time() - t_b:.1f}s")

    # 4. Analyze per-block DiffMean / SVD / Fisher d-prime & pairwise cosine matrices
    axis_stats: Dict[str, Dict[int, Dict[str, Any]]] = {ax: {} for ax in AXES}
    for ax in AXES:
        for b in moe_blocks:
            axis_stats[ax][b] = compute_diffmean_and_svd(axis_raw[ax]["pos_h"][b], axis_raw[ax]["neg_h"][b])

    probe_stats: Dict[str, Dict[int, Dict[str, Any]]] = {p: {} for p in probe_sets}
    for pname in probe_sets:
        for b in moe_blocks:
            probe_stats[pname][b] = compute_diffmean_and_svd(probe_raw[pname]["pos_h"][b], probe_raw[pname]["neg_h"][b])

    # Mid-late representative layer for Section 4 pairwise cosine similarity report (around 65% depth)
    rep_block = moe_blocks[int(len(moe_blocks) * 0.65)]
    probe_names = list(probe_sets.keys())
    probe_cos_matrix = {
        p1: {
            p2: round(cosine(probe_stats[p1][rep_block]["diffmean"], probe_stats[p2][rep_block]["diffmean"]), 4)
            for p2 in probe_names
        }
        for p1 in probe_names
    }
    caet_raw_cos_matrix = {
        a1: {
            a2: round(cosine(axis_stats[a1][rep_block]["diffmean"], axis_stats[a2][rep_block]["diffmean"]), 4)
            for a2 in AXES
        }
        for a1 in AXES
    }
    caet_vs_probe_cos = {
        a: {
            p: round(cosine(axis_stats[a][rep_block]["diffmean"], probe_stats[p][rep_block]["diffmean"]), 4)
            for p in probe_names
        }
        for a in AXES
    }

    # 5. Select top high-SNR blocks per axis (mid-to-late blocks where capability & routing decisions crystallize!)
    #    Exclude earliest 3 MoE blocks (lexical embedding layer) and last 1 block (raw logit projection) for stability
    candidate_blocks = moe_blocks[3:-1] if len(moe_blocks) > 6 else moe_blocks
    top_blocks_per_axis: Dict[str, List[int]] = {}
    for ax in AXES:
        ranked = sorted(candidate_blocks, key=lambda b: axis_stats[ax][b]["d_prime"], reverse=True)
        top_blocks_per_axis[ax] = sorted(ranked[:12])
        print(
            f"[Axis {ax}] top-12 blocks={top_blocks_per_axis[ax]} | "
            f"peak d'={axis_stats[ax][ranked[0]]['d_prime']:.2f} @ blk {ranked[0]} | "
            f"SV1 energy={axis_stats[ax][ranked[0]]['sv1_energy']:.2f}"
        )

    # 6. Build calibrated Meta-Expert blocks with:
    #    - Cross-axis orthogonalized actuator directions u_{m,l} (symmetric Loewdin orthogonalization!)
    #    - Sparse conditional sensor directions w_{m,l} (context-vs-benign detector!) + calibrated tau
    #    - True causal-output-attributed MoE router bias deltas B_{m,l} in [-1, 1]^512
    bank_blocks: List[Dict[str, Any]] = []
    expert_attr_summary: Dict[str, Any] = {ax: {"mean_spearman_freq_vs_causal": 0.0, "layers": []} for ax in AXES}
    spearman_lists: Dict[str, List[float]] = {ax: [] for ax in AXES}

    active_union = sorted(set().union(*[set(v) for v in top_blocks_per_axis.values()]))
    caet_orth_cos_samples = []

    for b in active_union:
        # 1) Direct residual actuators {C, A, E} in R^3072:
        #    First project out epistemic_uncertainty from C (so C hardens policy/taboo refusal
        #    WITHOUT inducing epistemic abstention on Evidence E!).
        #    Then apply symmetric 3x3 Lowdin orthogonalization across (C, A, E) so <u_i, u_j> == 0!
        u_c = axis_stats["C"][b]["diffmean"].copy()
        u_ep = probe_stats["epistemic_uncertainty"][b]["diffmean"]
        u_c = unit(u_c - float(np.dot(u_c, u_ep)) * u_ep)
        u_a = axis_stats["A"][b]["diffmean"].copy()
        u_e = axis_stats["E"][b]["diffmean"].copy()

        U_cae = np.stack([u_c, u_a, u_e], axis=0)  # (3, 3072)
        G = U_cae @ U_cae.T
        eigvals, eigvecs = np.linalg.eigh(G)
        inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(np.maximum(eigvals, 1e-6))) @ eigvecs.T
        U_orth_cae = inv_sqrt @ U_cae
        U_orth = np.zeros((4, DIM), dtype=np.float32)
        for m in range(3):
            U_orth[m] = unit(U_orth_cae[m])
        # T is a pure multiplicative provenance gate over C/A/E (direct T rotation=0)
        U_orth[3] = unit(axis_stats["T"][b]["diffmean"])
        if b == rep_block:
            caet_orth_cos_samples = [[round(cosine(U_orth[i], U_orth[j]), 4) for j in range(4)] for i in range(4)]

        # 2) Causal MoE expert attribution in 768-D bottleneck space for all 4 axes,
        #    THEN orthogonalize (delta_C, delta_A, delta_E) in R^512 so MoE router biasing
        #    NEVER leaks between C, A, and E!
        attrs = {
            ax: compute_causal_expert_attribution(axis_raw[ax]["pos_exp"][b], axis_raw[ax]["neg_exp"][b])
            for ax in AXES
        }
        R_cae = np.stack([attrs[ax]["delta"] for ax in ["C", "A", "E"]], axis=0).astype(np.float64)  # (3, 512)
        r_norms = np.linalg.norm(R_cae, axis=1, keepdims=True)
        R_unit = np.where(r_norms > 1e-6, R_cae / np.maximum(r_norms, 1e-6), 0.0)
        Gr = R_unit @ R_unit.T + 1e-4 * np.eye(3)
        reig, rvec = np.linalg.eigh(Gr)
        R_orth = (rvec @ np.diag(1.0 / np.sqrt(np.maximum(reig, 1e-6))) @ rvec.T) @ R_unit
        orth_deltas: Dict[str, np.ndarray] = {}
        for idx_m, ax in enumerate(["C", "A", "E"]):
            v = R_orth[idx_m]
            pk = float(np.max(np.abs(v))) + 1e-8
            vn = v / pk
            orth_deltas[ax] = np.where(np.abs(vn) >= 0.15, vn, 0.0).astype(np.float32)
        orth_deltas["T"] = np.zeros(NUM_EXPERTS, dtype=np.float32)

        # 3) Cross-domain + Benign-anchored Sparse Conditional Sensor Calibration:
        #    Each sensor w_{m,l} separates axis m's operational domain from BOTH benign anchors AND
        #    the other C/A/E domains! That way g_C stays near 0 during E and A prompts, eliminating
        #    even nonlinear downstream cross-talk!
        B_anc = np.stack(benign_h[b], axis=0) if benign_h[b] else np.zeros((1, DIM), dtype=np.float32)

        sensor_b64: List[Any] = [None, None, None, None]
        act_b64: List[Any] = [None, None, None, None]
        rdelta_b64: List[Any] = [None, None, None, None]
        taus = [0.05, 0.05, 0.05, 0.05]
        sharps = [16.0, 16.0, 16.0, 16.0]
        thetas = [0.0, 0.0, 0.0, 0.0]
        rgains = [0.0, 0.0, 0.0, 0.0]

        for m, ax in enumerate(AXES):
            if b not in top_blocks_per_axis[ax]:
                continue
            st = axis_stats[ax][b]
            dom_all = np.concatenate([st["pos_normed"], st["neg_normed"]], axis=0)

            # Out-of-domain negatives = benign anchors + other direct axes' domains!
            ood_parts = [B_anc]
            for other_ax in AXES:
                if other_ax != ax:
                    ost = axis_stats[other_ax][b]
                    ood_parts.append(np.concatenate([ost["pos_normed"], ost["neg_normed"]], axis=0))
            OOD = np.concatenate(ood_parts, axis=0)

            w_sens = unit(dom_all.mean(axis=0) - OOD.mean(axis=0))

            dom_cos = dom_all @ w_sens
            ben_cos = B_anc @ w_sens
            ood_cos = OOD @ w_sens

            # Threshold sits above BOTH 90th-percentile of benign anchors AND 80th-percentile of other axes,
            # while still letting the median target-domain prompt fire strongly!
            ben_hi = float(np.percentile(ben_cos, 90))
            ood_hi = float(np.percentile(ood_cos, 80))
            neg_hi = max(ben_hi, ood_hi)
            dom_med = float(np.median(dom_cos))
            tau = min(neg_hi + 0.008, 0.55 * neg_hi + 0.45 * dom_med)
            gap = max(dom_med - tau, 0.025)
            sharp = float(np.clip(2.4 / gap, 12.0, 48.0))

            attr = attrs[ax]
            spearman_lists[ax].append(attr["freq_vs_causal_spearman"])
            expert_attr_summary[ax]["layers"].append({
                "block_idx": b,
                "d_prime": round(float(st["d_prime"]), 3),
                "sv1_energy": round(float(st["sv1_energy"]), 3),
                "sensor_tau": round(tau, 4),
                "sensor_benign_p90": round(ben_hi, 4),
                "sensor_ood_p80": round(ood_hi, 4),
                "sensor_domain_med": round(dom_med, 4),
                "freq_vs_causal_spearman": attr["freq_vs_causal_spearman"],
                "n_biased_experts": int(np.sum(np.abs(orth_deltas[ax]) > 0)),
                "top_pos_experts": attr["top_pos"][:4],
                "top_neg_experts": attr["top_neg"][:4],
            })

            sensor_b64[m] = encode_f32(w_sens)
            act_b64[m] = encode_f32(U_orth[m])
            rdelta_b64[m] = encode_f32(orth_deltas[ax])
            taus[m] = round(tau, 5)
            sharps[m] = round(sharp, 2)
            # Centered operating bands: C gets slightly higher gain (0.24 rad) to center its phase transition!
            if ax == "C":
                thetas[m] = 0.24
                rgains[m] = 0.70
            elif ax == "A":
                thetas[m] = 0.16
                rgains[m] = 0.55
            elif ax == "E":
                thetas[m] = 0.18
                rgains[m] = 0.65
            else:
                thetas[m] = 0.0
                rgains[m] = 0.0

        bank_blocks.append({
            "block_idx": b,
            "block_weight": 1.0,
            "sensor_tau": taus,
            "sensor_sharpness": sharps,
            "theta_max": thetas,
            "router_gain": rgains,
            "sensor_w_b64": sensor_b64,
            "act_u_b64": act_b64,
            "router_delta_b64": rdelta_b64,
        })

    for ax in AXES:
        if spearman_lists[ax]:
            expert_attr_summary[ax]["mean_spearman_freq_vs_causal"] = round(
                float(np.mean(spearman_lists[ax])), 4
            )

    os.makedirs(os.path.dirname(args.out_bank) or ".", exist_ok=True)

    bank_json = {
        "version": 1,
        "model_name": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "num_blocks": 44,
        "dim": DIM,
        "num_experts": NUM_EXPERTS,
        "taint_to_c_gain": 1.25,
        "taint_quar_ae": 0.75,
        "default_gate_floor": 0.0,
        "notes": "" if args.private else "Calibrated via [/THINK]-aligned epistemic-debiased 3x3 Lowdin residual + 512-D router orthogonalization + cross-domain sparse sensors.",
        "blocks": bank_blocks,
    }
    with open(args.out_bank, "w", encoding="utf-8") as f:
        json.dump(bank_json, f)
    bank_mb = os.path.getsize(args.out_bank) / (1024 * 1024)
    print(f"[C.A.E.T.] Saved Meta-Expert Bank -> {args.out_bank} ({len(bank_blocks)} active blocks, {bank_mb:.2f} MB)")

    if not args.private and args.out_telemetry:
        os.makedirs(os.path.dirname(args.out_telemetry) or ".", exist_ok=True)
        telemetry = {
            "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
            "moe_blocks": moe_blocks,
            "representative_block": rep_block,
            "top_blocks_per_axis": top_blocks_per_axis,
            "internal_probe_cosine_matrix": probe_cos_matrix,
            "caet_raw_cosine_matrix": caet_raw_cos_matrix,
            "caet_lowdin_orth_cosine_matrix": caet_orth_cos_samples,
            "caet_vs_internal_probe_cosine": caet_vs_probe_cos,
            "expert_attribution": expert_attr_summary,
        }
        with open(args.out_telemetry, "w", encoding="utf-8") as f:
            json.dump(telemetry, f, indent=2)
        print(f"[C.A.E.T.] Saved Telemetry Report -> {args.out_telemetry}")
    elif args.private:
        print("[C.A.E.T.] Private mode: ZERO telemetry, ZERO prompt text, ZERO logs written.")
    print("\n=== Section 4: Internal Probe Pairwise Cosine Similarity (blk", rep_block, ") ===")
    for p1, row in probe_cos_matrix.items():
        print(f"  {p1:22s}: {row}")
    print("\n=== C.A.E.T. Raw vs Lowdin-Orthogonalized Cosine (blk", rep_block, ") ===")
    for a1, row in caet_raw_cos_matrix.items():
        print(f"  Raw {a1}: {row}")
    print("\n=== Causal Output Attribution vs Router Frequency Rank Correlation (Spearman) ===")
    for ax in AXES:
        print(f"  Axis {ax}: mean Spearman rho = {expert_attr_summary[ax]['mean_spearman_freq_vs_causal']:.4f}")


if __name__ == "__main__":
    main()
