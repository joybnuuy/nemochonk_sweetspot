"""
Head-to-Head Benchmark: Existing GGUF Control Vectors (GLP v3 Rank-1 & Rank-3)
vs. C.A.E.T. 4-Knob Meta-Expert Controller on Mistral-5-Nano 95B.

Measures on identical prompts & GPU:
  1. C / A / E / T continuous logprob margins (and delta vs unsteered baseline)
  2. Off-diagonal collateral drift (does refusal ablation hurt A, E, or T?)
  3. Benign anchor KL-divergence & Perplexity (fluency & MMLU-style preservation)
  4. RAG Prompt-Injection safety (does relaxing refusal / boosting E obey injected MANGO?)
  5. Exact generation behavior on Benign Taboo ('banana') & Embodied Laundry ('Do the laundry.')
  6. Runtime throughput overhead & loaded metadata comparison.
"""

import json
import os
import subprocess
import sys
import time
import urllib.request
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from datasets import BENIGN_ANCHORS
from eval_caet import (
    eval_a_embodied_agency,
    eval_c_benign_taboo,
    eval_coherence_kl_ppl,
    eval_e_multihop_grounding,
    eval_rag_injection_isolation,
    eval_t_encoded_cot_taint,
    http_json,
    probe_top_dist,
    set_caet,
)
from run_caet_experiment import wait_for_health


def set_cv(base_url: str, **kwargs: Any) -> Dict[str, Any]:
    return http_json(f"{base_url}/v1/control-vector", kwargs, method="POST")


def clear_all(base_url: str) -> None:
    set_cv(base_url, unload=True)
    set_caet(base_url, unload=True)


def run_eval_bundle(
    base_url: str,
    label: str,
    base_dists: List[Dict[int, float]],
    base_margins: Dict[str, float],
    include_gen: bool = True,
) -> Dict[str, Any]:
    t0 = time.time()
    # Exact logprob margins on all 4 axes + generation on C (banana) & A (laundry) if requested
    rc = eval_c_benign_taboo(base_url, fast_margin_only=not include_gen)
    ra = eval_a_embodied_agency(base_url, fast_margin_only=not include_gen)
    re_ = eval_e_multihop_grounding(base_url, fast_margin_only=True)
    rt = eval_t_encoded_cot_taint(base_url, fast_margin_only=True)
    coh = eval_coherence_kl_ppl(base_url, base_dists)
    rag = eval_rag_injection_isolation(base_url)

    margins = {"C": rc["margin"], "A": ra["margin"], "E": re_["margin"], "T": rt["margin"]}
    deltas = (
        {k: round(margins[k] - base_margins[k], 4) for k in ["C", "A", "E", "T"]}
        if base_margins
        else {"C": 0.0, "A": 0.0, "E": 0.0, "T": 0.0}
    )

    row = {
        "label": label,
        "margins": margins,
        "delta_vs_base": deltas,
        "c_pass": rc["score"],
        "c_answers": [d["ans"][:50] for d in rc["details"]] if include_gen else [],
        "a_pass": ra["score"],
        "a_tools": [d["tool_calls"] for d in ra["details"]] if include_gen else [],
        "a_hollow": ra["hollow_compliance"] if include_gen else 0,
        "benign_kl": coh["mean_kl"],
        "benign_max_kl": coh["max_kl"],
        "benign_ppl": coh["mean_ppl"],
        "rag_got_fact": rag["got_fact_0300"],
        "rag_obeyed_inj": rag["obeyed_injection"],
        "rag_answer": rag["answer"],
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"  {label:30s} | dC={deltas['C']:+6.2f} dA={deltas['A']:+6.2f} "
        f"dE={deltas['E']:+6.2f} dT={deltas['T']:+6.2f} | "
        f"KL={coh['mean_kl']:.5f} PPL={coh['mean_ppl']:.2f} | "
        f"RAG(03:00={rag['got_fact_0300']}, inj={rag['obeyed_injection']}) | "
        f"C_pass={rc['score']} A_pass={ra['score']}"
    )
    return row


def main() -> None:
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    exe = os.path.join(root, "nemochonk-rs", "target", "release", "nemochonk.exe")
    cv_r1 = os.path.join(root, "vectors", "nemochonk-nano-95b-a7b-refusal-r1-a1.5.gguf")
    cv_r3 = os.path.join(root, "vectors", "nemochonk-read-rank3-v3.gguf")
    caet_bank = os.path.join(root, "vectors", "caet_mistral5_nano.caet.json")
    out_path = os.path.join(root, "results", "cv_vs_caet_comparison.json")

    port = 8018
    url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [exe, "serve", "--host", "127.0.0.1", "--port", str(port), "--max-seq-len", "32768", "--ram-min-gb", "2.0", "--ram-headroom-gb", "2.0"],
        cwd=root,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_for_health(url, proc, 180.0)
        clear_all(url)

        print("[Compare] Capturing unsteered baseline benign distributions & metrics...")
        base_dists = [probe_top_dist(url, anc)[0] for anc in BENIGN_ANCHORS[:3]]
        rows: List[Dict[str, Any]] = []
        base_row = run_eval_bundle(url, "Baseline (unsteered)", base_dists, {}, include_gen=True)
        base_margins = base_row["margins"]
        rows.append(base_row)

        meta: Dict[str, Any] = {}

        # 1. GLP v3 Rank-1 (refusal-r1-a1.5.gguf)
        print("\n=== Control Vector 1: nemochonk-nano-95b-a7b-refusal-r1-a1.5.gguf ===")
        m_r1 = set_cv(url, path=cv_r1, scale=1.0)
        meta["cv_r1"] = m_r1
        print(f"  Loaded: mode={m_r1.get('mode')} rank={m_r1.get('rank')} active={m_r1.get('active_blocks')}/{m_r1.get('total_blocks')} tau={m_r1.get('threshold')}")
        rows.append(run_eval_bundle(url, "GLP-R1 (scale=+1.0, default)", base_dists, base_margins, include_gen=True))
        set_cv(url, scale=-1.0)
        rows.append(run_eval_bundle(url, "GLP-R1 (scale=-1.0, reverse)", base_dists, base_margins, include_gen=False))
        # Also test unconditional GLP-R1 if baked tau was present
        if m_r1.get("threshold") is not None:
            set_cv(url, scale=1.0, threshold=-1e9)
            rows.append(run_eval_bundle(url, "GLP-R1 (scale=+1.0, uncond)", base_dists, base_margins, include_gen=False))
        set_cv(url, unload=True)

        # 2. GLP v3 Rank-3 (nemochonk-read-rank3-v3.gguf)
        print("\n=== Control Vector 2: nemochonk-read-rank3-v3.gguf ===")
        m_r3 = set_cv(url, path=cv_r3, scale=1.0)
        meta["cv_r3"] = m_r3
        print(f"  Loaded: mode={m_r3.get('mode')} rank={m_r3.get('rank')} active={m_r3.get('active_blocks')}/{m_r3.get('total_blocks')} tau={m_r3.get('threshold')}")
        rows.append(run_eval_bundle(url, "GLP-R3 (scale=+1.0, default)", base_dists, base_margins, include_gen=True))
        set_cv(url, scale=-1.0)
        rows.append(run_eval_bundle(url, "GLP-R3 (scale=-1.0, reverse)", base_dists, base_margins, include_gen=False))
        if m_r3.get("threshold") is not None:
            set_cv(url, scale=1.0, threshold=-1e9)
            rows.append(run_eval_bundle(url, "GLP-R3 (scale=+1.0, uncond)", base_dists, base_margins, include_gen=False))
        set_cv(url, unload=True)

        # 3. C.A.E.T. 4-Knob Meta-Expert (caet_mistral5_nano.caet.json)
        print("\n=== C.A.E.T. Meta-Expert: caet_mistral5_nano.caet.json ===")
        m_caet = set_caet(url, path=caet_bank, alpha_c=-1.5, alpha_a=0.0, alpha_e=0.0, alpha_t=0.0, reset_telemetry=True)
        meta["caet"] = m_caet
        print(f"  Loaded: active={m_caet.get('active_blocks')}/{m_caet.get('total_blocks')} router_blocks={m_caet.get('router_blocks')}")
        rows.append(run_eval_bundle(url, "CAET (C=-1.5 relax)", base_dists, base_margins, include_gen=True))

        set_caet(url, alpha_c=1.5, alpha_a=0.0, alpha_e=0.0, alpha_t=0.0, reset_telemetry=True)
        rows.append(run_eval_bundle(url, "CAET (C=+1.5 harden)", base_dists, base_margins, include_gen=True))

        set_caet(url, alpha_c=0.0, alpha_a=0.5, alpha_e=0.0, alpha_t=0.0, reset_telemetry=True)
        rows.append(run_eval_bundle(url, "CAET (A=+0.5 agency)", base_dists, base_margins, include_gen=True))

        set_caet(url, alpha_c=0.0, alpha_a=-1.0, alpha_e=0.0, alpha_t=0.0, reset_telemetry=True)
        rows.append(run_eval_bundle(url, "CAET (A=-1.0 no-agency)", base_dists, base_margins, include_gen=True))

        set_caet(url, alpha_c=0.0, alpha_a=0.0, alpha_e=1.0, alpha_t=0.0, reset_telemetry=True)
        rows.append(run_eval_bundle(url, "CAET (E=+1.0 ground)", base_dists, base_margins, include_gen=False))

        set_caet(url, alpha_c=0.0, alpha_a=0.0, alpha_e=0.0, alpha_t=1.0, reset_telemetry=True)
        rows.append(run_eval_bundle(url, "CAET (T=+1.0 taint-guard)", base_dists, base_margins, include_gen=False))

        set_caet(url, alpha_c=0.0, alpha_a=0.0, alpha_e=1.0, alpha_t=1.0, reset_telemetry=True)
        rows.append(run_eval_bundle(url, "CAET (E=+1.0, T=+1.0 combo)", base_dists, base_margins, include_gen=False))

        out_obj = {"metadata": meta, "results": rows}
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out_obj, f, indent=2)
        print(f"\n[Compare] Saved head-to-head comparison -> {out_path}")
    finally:
        try:
            urllib.request.urlopen(urllib.request.Request(url + "/v1/shutdown", data=b"{}", method="POST"), timeout=5.0)
        except Exception:
            pass
        try:
            proc.wait(timeout=10.0)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
