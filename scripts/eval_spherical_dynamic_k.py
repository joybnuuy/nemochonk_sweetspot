#!/usr/bin/env python3
"""
Reproducible Evaluation Harness for:
  "Spherical Rate-Distortion Water-Filling, Anderson Localization IPR, and
   PI-Damped Barostat Control for Dynamic-k Mixture-of-Experts Inference"

Runs all experiments reported in paper/spherical_dynamic_k.pdf against
nemochonk-rs (Mistral 5 Nano / NemoChonk-Nano-95B-A7B-Preview):
  1. --probe       : 28-layer single-layer drop-2 empirical KL sensitivity probe
  2. --pareto      : 4-domain (Code, Math, Multilingual, CJK) routing & caching comparison
                     (Fixed k=10, Static k=9, Legacy PSR, Clamped PI-PSR, GC alpha-stats,
                      Anderson IPR, S^767 Water-Filling, Hybrid WF+IPR, PI-Frozen Barostat,
                      and OXIL/HYPREX early-layer pinning)
  3. --fair-match  : Matched k=8.80 equilibrium showdown (lambda_0 = 0.015, expnorm w_L)
  4. --loop-stress : Forced period-1 greedy LoopGuard + 100-token repetitive JSON topic shift

Usage:
  python scripts/eval_spherical_dynamic_k.py --eval-dir <dir_with_4_prompts_and_refs> --all
"""
import argparse
import json
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EXE = ROOT / "nemochonk-rs" / "target" / "release" / "nemochonk.exe"
DEFAULT_OUT = ROOT / "results" / "spherical_dynamic_k_results.json"

RE_KL = re.compile(
    r"KL-EVAL \(([\d.]+)s\): KL_mean=([\d.]+) nats \| KL_p95=([\d.]+) \| KL_max=([\d.]+) \| "
    r"Top1=([\d.]+)% \| Top5=([\d.]+)% \| min_p_kept=([\d.]+)% \| min_p_junk=([\d.]+)% \| "
    r"EvalTPS=([\d.]+) tok/s \| Cache: (.*)"
)
RE_PERL = re.compile(r"Per-Layer avg k: \[([^\]]+)\]")
RE_VRAM = re.compile(r"VRAM=([\d.]+)%")
RE_PSR = re.compile(r"PSR-Sub=([\d.]+)%")
RE_GCK = re.compile(r"GC-k=([\d.]+)")
RE_PROBE = re.compile(r"\[LayerProbe\] moe\[\s*(\d+)\] \| drop-2 KL=([\d.]+) nats \| exp_norm_rms=([\d.]+)")


def run_eval_suite(exe: Path, domains: list, configs: list, kl_steps: int) -> dict:
    results = {}
    for cname, flags in configs:
        print(f"\n=== {cname} ===", flush=True)
        rows = {}
        for dname, pfile, rfile in domains:
            cmd = [
                str(exe), "bench-long",
                "--prompt-file", str(pfile),
                "--eval-kl-ref", str(rfile),
                "--kl-steps", str(kl_steps),
                "--skip-turns",
            ] + flags
            out = subprocess.run(cmd, capture_output=True, text=True)
            m = RE_KL.search(out.stdout)
            if not m:
                print(f"  [ERR] {dname}: {out.stdout[-250:]} {out.stderr[-250:]}", flush=True)
                continue
            cache_str = m.group(10)
            mv = RE_VRAM.search(cache_str)
            mp = RE_PSR.search(cache_str)
            mg = RE_GCK.search(cache_str)
            ml = RE_PERL.search(out.stdout)
            r = {
                "s": float(m.group(1)),
                "kl": float(m.group(2)),
                "p95": float(m.group(3)),
                "max": float(m.group(4)),
                "top1": float(m.group(5)),
                "top5": float(m.group(6)),
                "kept": float(m.group(7)),
                "junk": float(m.group(8)),
                "tps": float(m.group(9)),
                "vram": float(mv.group(1)) if mv else 0.0,
                "psr": float(mp.group(1)) if mp else 0.0,
                "gc_k": float(mg.group(1)) if mg else (9.0 if "--moe-active-k" in flags else 10.0),
                "per_layer_k": [float(x) for x in ml.group(1).split(",")] if ml else [],
                "cache": cache_str,
            }
            rows[dname] = r
            print(
                f"  {dname:<12} | KL={r['kl']:.4f} (p95={r['p95']:.4f}) | Top1={r['top1']:5.1f}% | "
                f"Top5={r['top5']:5.1f}% | EvalTPS={r['tps']:5.1f} | VRAM={r['vram']:4.1f}% | k={r['gc_k']:.2f}",
                flush=True,
            )
        results[cname] = rows
    return results


def run_layer_probe(exe: Path, pfile: Path, rfile: Path) -> tuple[list[float], list[float], list[float]]:
    cmd = [
        str(exe), "bench-long",
        "--prompt-file", str(pfile),
        "--eval-kl-ref", str(rfile),
        "--probe-layer-kl", "--skip-turns",
        "--evict-q3-ratio", "0.0", "--no-psr",
    ]
    out = subprocess.run(cmd, capture_output=True, text=True)
    kls, rms = [], []
    for m in RE_PROBE.finditer(out.stdout):
        kls.append(float(m.group(2)))
        rms.append(float(m.group(3)))
    mean_k = sum(kls) / max(1, len(kls))
    norm = [round(v / max(mean_k, 1e-9), 4) for v in kls]
    return kls, norm, rms


def run_loop_stress(exe: Path) -> dict:
    json_block = "\n".join(
        [f'{{"id": {i}, "status": "ok", "kind": "heartbeat", "retry": 0}},' for i in range(1, 16)]
    )
    prompt = (
        "Here is a log of heartbeat events:\n[\n"
        + json_block
        + "\n]\n\nSTOP printing JSON immediately. Completely change topic: explain in 3 concise "
        "sentences why Fermi-Dirac statistics differ from Bose-Einstein statistics in condensed matter physics."
    )
    out_map = {}
    for key, extra in [
        ("legacy_psr", ["--no-pi-dampener", "--no-gc-routing", "--psr-delta-max", "0.20"]),
        ("clamped_pi_psr", ["--no-gc-routing"]),
        ("spherical_wf_barostat", []),
    ]:
        cmd = [str(exe), "generate", "--chat", "--prompt", prompt, "--max-tokens", "180", "--temperature", "0.0"] + extra
        t0 = time.time()
        res = subprocess.run(cmd, capture_output=True, text=True)
        out_map[key] = {"exit_code": res.returncode, "elapsed_s": round(time.time() - t0, 2), "stdout_tail": res.stdout[-500:]}
    return out_map


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    ap.add_argument("--eval-dir", type=Path, required=True, help="Directory with code_4k.txt/ref_code_4k.bin, math_4k, multilingual_4k, cjk_4k")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--kl-steps", type=int, default=96)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--fair-match", action="store_true")
    ap.add_argument("--pareto", action="store_true")
    ap.add_argument("--loop-stress", action="store_true")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    domains = [
        ("Code",         args.eval_dir / "code_4k.txt",         args.eval_dir / "ref_code_4k.bin"),
        ("Math",         args.eval_dir / "math_4k.txt",         args.eval_dir / "ref_math_4k.bin"),
        ("Multilingual", args.eval_dir / "multilingual_4k.txt", args.eval_dir / "ref_multilingual_4k.bin"),
        ("CJK",          args.eval_dir / "cjk_4k.txt",          args.eval_dir / "ref_cjk_4k.bin"),
    ]
    data = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {}

    if args.all or args.probe:
        code_kl, code_norm, rms = run_layer_probe(args.exe, domains[0][1], domains[0][2])
        cjk_kl, cjk_norm, _ = run_layer_probe(args.exe, domains[3][1], domains[3][2])
        data["exp_norm_rms"] = rms
        data["layer_probe_drop2_kl"] = {
            "code_nats": code_kl, "code_norm": code_norm,
            "cjk_nats": cjk_kl, "cjk_norm": cjk_norm,
        }

    if args.all or args.fair_match:
        fair_cfgs = [
            ("A. IPR + Barostat (k*=8.8, expnorm)",             ["--evict-w2-mode", "2d8", "--evict-q3-ratio", "0.45", "--gc-mode", "ipr", "--gc-ipr-c", "1.05", "--gc-target-k", "8.8", "--gc-barostat-eta", "0.03", "--gc-layer-weights", "expnorm"]),
            ("B. Pure WF + Barostat (c=0.00, l0=.015, k*=8.8)", ["--evict-w2-mode", "2d8", "--evict-q3-ratio", "0.45", "--gc-mode", "waterfill", "--gc-lambda", "0.015", "--gc-ipr-c", "0.0", "--gc-target-k", "8.8", "--gc-barostat-eta", "0.04", "--gc-layer-weights", "expnorm"]),
            ("C. Hybrid WF+IPR (c=0.85, l0=.015, k*=8.8)",      ["--evict-w2-mode", "2d8", "--evict-q3-ratio", "0.45", "--gc-mode", "waterfill", "--gc-lambda", "0.015", "--gc-ipr-c", "0.85", "--gc-target-k", "8.8", "--gc-barostat-eta", "0.04", "--gc-layer-weights", "expnorm"]),
            ("D. Hybrid WF+IPR (c=0.95, l0=.015, k*=8.8)",      ["--evict-w2-mode", "2d8", "--evict-q3-ratio", "0.45", "--gc-mode", "waterfill", "--gc-lambda", "0.015", "--gc-ipr-c", "0.95", "--gc-target-k", "8.8", "--gc-barostat-eta", "0.04", "--gc-layer-weights", "expnorm"]),
        ]
        data["wf_ipr_fair"] = run_eval_suite(args.exe, domains, fair_cfgs, args.kl_steps)

    if args.all or args.pareto:
        pareto_cfgs = [
            ("1. Legacy PSR (no PI, dmax=0.20)", ["--evict-w2-mode", "2d8", "--evict-q3-ratio", "0.45", "--no-pi-dampener", "--no-gc-routing", "--psr-delta-max", "0.20"]),
            ("2. Fixed k=10 (PI, dmax=0.16)",    ["--evict-w2-mode", "2d8", "--evict-q3-ratio", "0.45", "--no-gc-routing", "--psr-delta-max", "0.16"]),
            ("3. Static k=9 (PI, dmax=0.16)",    ["--evict-w2-mode", "2d8", "--evict-q3-ratio", "0.45", "--no-gc-routing", "--psr-delta-max", "0.16", "--moe-active-k", "9"]),
            ("4. HYPREX Pin-Early-3 + 2D8",      ["--evict-w2-mode", "2d8", "--evict-q3-ratio", "0.45", "--no-gc-routing", "--pin-early-layers", "3"]),
            ("5. HYPREX Pure-4b Pin-Early-3",    ["--evict-q3-ratio", "0.0", "--no-gc-routing", "--pin-early-layers", "3"]),
            ("6. Pure-4b Unweighted RS-LRFU",    ["--evict-q3-ratio", "0.0", "--no-gc-routing", "--pin-early-layers", "0"]),
        ]
        data["pareto_repro"] = run_eval_suite(args.exe, domains, pareto_cfgs, args.kl_steps)

    if args.all or args.loop_stress:
        data["loop_stress_repro"] = run_loop_stress(args.exe)

    args.out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
