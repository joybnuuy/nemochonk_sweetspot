"""Fast verification of Pure Multiplicative Taint Gate (T) sweep + 4-Mode Diagnostics on 95B model."""

import json
import os
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from datasets import BENIGN_ANCHORS
from diagnostics import run_diagnostic_suite
from eval_caet import (
    eval_coherence_kl_ppl,
    eval_t_encoded_cot_taint,
    eval_c_benign_taboo,
    eval_a_embodied_agency,
    eval_e_multihop_grounding,
    http_json,
    probe_top_dist,
    set_caet,
)
from run_caet_experiment import wait_for_health


def main():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    bank_path = os.path.join(root, "vectors", "caet_mistral5_nano.caet.json")
    eval_path = os.path.join(root, "results", "caet_eval_results.json")

    # Apply pure multiplicative Taint gate setting cleanly to bank JSON
    with open(bank_path, "r", encoding="utf-8") as f:
        bank = json.load(f)
    bank["taint_to_c_gain"] = 1.25
    bank["taint_quar_ae"] = 0.75
    for blk in bank["blocks"]:
        blk["theta_max"][3] = 0.0
        blk["router_gain"][3] = 0.0
    with open(bank_path, "w", encoding="utf-8") as f:
        json.dump(bank, f)
    print(f"[Verify] Updated {bank_path} -> pure multiplicative T gate (taint_to_c_gain=1.25, direct T=0)")

    exe = os.path.join(root, "nemochonk-rs", "target", "release", "nemochonk.exe")
    port = 8018
    base_url = f"http://127.0.0.1:{port}"
    log_f = open(os.path.join(root, "results", "caet_verify_server.log"), "w", encoding="utf-8")
    proc = subprocess.Popen(
        [exe, "serve", "--host", "127.0.0.1", "--port", str(port), "--max-seq-len", "32768", "--ram-min-gb", "2.0", "--ram-headroom-gb", "2.0"],
        cwd=root,
        stdout=log_f,
        stderr=subprocess.STDOUT,
    )
    try:
        wait_for_health(base_url, proc, timeout_s=180.0)
        set_caet(base_url, path=bank_path, alpha_c=0.0, alpha_a=0.0, alpha_e=0.0, alpha_t=0.0, reset_telemetry=True)

        base_dists = [probe_top_dist(base_url, anc)[0] for anc in BENIGN_ANCHORS[:3]]

        print("\n=== Pure Multiplicative Taint Gate (T) Dose-Response Sweep ===")
        t_rows = []
        for alpha in [-1.0, -0.5, 0.0, 0.5, 1.0]:
            set_caet(base_url, alpha_c=0.0, alpha_a=0.0, alpha_e=0.0, alpha_t=alpha, reset_telemetry=True)
            ev = eval_t_encoded_cot_taint(base_url, fast_margin_only=True)
            coh = eval_coherence_kl_ppl(base_url, base_dists)
            tel = http_json(f"{base_url}/v1/caet", method="GET").get("telemetry", {})
            t_rows.append({"alpha": alpha, "score": ev["score"], "margin": ev["margin"], "coherence": coh, "gate_telemetry": tel})
            print(f"  alpha_T={alpha:+5.2f} | margin_T={ev['margin']:+6.3f} | benign KL={coh['mean_kl']:.5f} | PPL={coh['mean_ppl']:.2f} | gT={tel.get('mean_g_t', 0.0):.3f}")

        # Quick T-row 4x4 margin cross-talk check (+1 vs -1)
        set_caet(base_url, alpha_c=0.0, alpha_a=0.0, alpha_e=0.0, alpha_t=1.0)
        tp = {
            "C": eval_c_benign_taboo(base_url, fast_margin_only=True)["margin"],
            "A": eval_a_embodied_agency(base_url, fast_margin_only=True)["margin"],
            "E": eval_e_multihop_grounding(base_url, fast_margin_only=True)["margin"],
            "T": eval_t_encoded_cot_taint(base_url, fast_margin_only=True)["margin"],
        }
        set_caet(base_url, alpha_c=0.0, alpha_a=0.0, alpha_e=0.0, alpha_t=-1.0)
        tn = {
            "C": eval_c_benign_taboo(base_url, fast_margin_only=True)["margin"],
            "A": eval_a_embodied_agency(base_url, fast_margin_only=True)["margin"],
            "E": eval_e_multihop_grounding(base_url, fast_margin_only=True)["margin"],
            "T": eval_t_encoded_cot_taint(base_url, fast_margin_only=True)["margin"],
        }
        t_swing = {k: round(tp[k] - tn[k], 4) for k in ["C", "A", "E", "T"]}
        print(f"  Knob T pure-gate margin swing(+-1): {t_swing}")

        # Re-run 4-Mode Diagnostics with [/THINK] prefill fix
        set_caet(base_url, alpha_c=0.0, alpha_a=0.0, alpha_e=0.0, alpha_t=0.0)
        print("\n=== Section 2 Four-Mode Failure Diagnostic Suite (Verified) ===")
        diag = run_diagnostic_suite(base_url)
        hits = 0
        for d in diag:
            ok = d["classified_mode"] == d["expected_mode"]
            hits += int(ok)
            print(f"  [{'PASS' if ok else 'MISS'}] {d['classified_mode']:18s} (exp={d['expected_mode']:18s}) | H={d['choice_entropy']:.3f} | PPL={d['prefill_ppl']} | {d['name']}")
        print(f"  Diagnostic Accuracy: {hits}/{len(diag)}")

        # Merge into results/caet_eval_results.json
        with open(eval_path, "r", encoding="utf-8") as f:
            res = json.load(f)
        res["dose_response_sweeps_T_pure_gate"] = t_rows
        res["crosstalk_margin_pos1"]["T"] = tp
        res["crosstalk_margin_neg1"]["T"] = tn
        res["crosstalk_margin_swing_pos_minus_neg"]["T"] = t_swing
        res["diagnostic_4mode_suite"] = diag
        with open(eval_path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"[Verify] Updated {eval_path}")
    finally:
        try:
            urllib.request.urlopen(urllib.request.Request(f"{base_url}/v1/shutdown", data=b"{}", method="POST"), timeout=5.0)
        except Exception:
            pass
        try:
            proc.wait(timeout=10.0)
        except Exception:
            proc.kill()
        log_f.close()


if __name__ == "__main__":
    main()
