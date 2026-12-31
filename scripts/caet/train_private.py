"""
Zero-Trace Private Local C.A.E.T. Trainer (`train_private.py`).

Trains a custom `.caet.json` capability-steering addon 100% locally on your own GPU using
private contrastive datasets — leaving ZERO traces on disk except the output `.caet.json`
numeric parameter file:
  - Binds strictly to `127.0.0.1` (no external network calls, ever).
  - Redirects server stdout/stderr to `os.devnull` (no server log written to disk).
  - Runs `/v1/probe` with immediate state reset (no KV stash or backup written).
  - Passes `--private` to `calibrate_caet.py` (no telemetry JSON, no prompt text, no dataset notes).
  - Also supports `--retune` to adjust gains/thresholds on an existing `.caet.json` in <0.1s!
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request


def wait_ready(base_url: str, proc: subprocess.Popen, timeout_s: float = 240.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"nemochonk.exe exited early (code {proc.returncode}). Close any other running instance first.")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as r:
                if r.status == 200 and json.loads(r.read().decode("utf-8")).get("status") == "ok":
                    print(f"[Private C.A.E.T.] Local GPU ready in {time.time() - t0:.1f}s")
                    return
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError(f"Local server did not start within {timeout_s}s")


def retune_existing(bank_path: str, out_path: str, args: argparse.Namespace) -> None:
    with open(bank_path, "r", encoding="utf-8") as f:
        bank = json.load(f)
    axis_map = {"C": 0, "A": 1, "E": 2, "T": 3}
    theta_ov = {"C": args.theta_c, "A": args.theta_a, "E": args.theta_e, "T": args.theta_t}
    router_ov = {"C": args.router_c, "A": args.router_a, "E": args.router_e, "T": args.router_t}
    if args.taint_to_c is not None:
        bank["taint_to_c_gain"] = args.taint_to_c
    if args.taint_quar is not None:
        bank["taint_quar_ae"] = args.taint_quar
    if args.gate_floor is not None:
        bank["default_gate_floor"] = args.gate_floor
    bank["notes"] = ""
    for blk in bank.get("blocks", []):
        for ax, idx in axis_map.items():
            if theta_ov[ax] is not None and blk["act_u_b64"][idx] is not None:
                blk["theta_max"][idx] = theta_ov[ax]
            if router_ov[ax] is not None and blk["router_delta_b64"][idx] is not None:
                blk["router_gain"][idx] = router_ov[ax]
            if args.tau_shift != 0.0 and blk["sensor_w_b64"][idx] is not None:
                blk["sensor_tau"][idx] = round(blk["sensor_tau"][idx] + args.tau_shift, 5)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(bank, f)
    print(f"[Private C.A.E.T.] Retuned parameters saved -> {out_path} (zero traces)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-trace private local C.A.E.T. trainer")
    ap.add_argument("--data", default="", help="Path to local private .json or .jsonl contrastive pairs file")
    ap.add_argument("--out", required=True, help="Output path for trained .caet.json parameter file")
    ap.add_argument("--max-pairs", type=int, default=24, help="Max contrastive pairs per axis (15-40 recommended)")
    ap.add_argument("--port", type=int, default=8019, help="Temporary localhost port (127.0.0.1 only)")
    # Optional fast parameter retuning on an existing .caet.json (no GPU needed)
    ap.add_argument("--retune", default="", help="Existing .caet.json to retune gains/tau without re-running GPU probes")
    ap.add_argument("--theta-c", type=float, default=None)
    ap.add_argument("--theta-a", type=float, default=None)
    ap.add_argument("--theta-e", type=float, default=None)
    ap.add_argument("--theta-t", type=float, default=None)
    ap.add_argument("--router-c", type=float, default=None)
    ap.add_argument("--router-a", type=float, default=None)
    ap.add_argument("--router-e", type=float, default=None)
    ap.add_argument("--router-t", type=float, default=None)
    ap.add_argument("--taint-to-c", type=float, default=None)
    ap.add_argument("--taint-quar", type=float, default=None)
    ap.add_argument("--gate-floor", type=float, default=None)
    ap.add_argument("--tau-shift", type=float, default=0.0, help="Shift all sensor thresholds (+ tighter/sparser, - looser)")
    args = ap.parse_args()

    if args.retune:
        retune_existing(args.retune, args.out, args)
        return

    if not args.data or not os.path.isfile(args.data):
        raise SystemExit("Error: pass --data <path/to/private_pairs.json|jsonl> (or --retune <existing.caet.json>).")

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    exe = os.path.join(root, "nemochonk-rs", "target", "release", "nemochonk.exe")
    base_url = f"http://127.0.0.1:{args.port}"

    print("[Private C.A.E.T.] Starting isolated localhost engine (logs -> NUL, zero disk traces)...")
    proc = subprocess.Popen(
        [
            exe,
            "serve",
            "--host", "127.0.0.1",
            "--port", str(args.port),
            "--max-seq-len", "16384",
            "--ram-min-gb", "2.0",
            "--ram-headroom-gb", "2.0",
        ],
        cwd=root,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_ready(base_url, proc, timeout_s=240.0)
        subprocess.run(
            [
                sys.executable,
                "-u",
                os.path.join(root, "scripts", "caet", "calibrate_caet.py"),
                "--url", base_url,
                "--custom-data", os.path.abspath(args.data),
                "--max-pairs", str(args.max_pairs),
                "--out-bank", os.path.abspath(args.out),
                "--out-telemetry", "",
                "--private",
            ],
            cwd=root,
            check=True,
        )
        # Apply optional gain/tau overrides immediately if requested
        if any(
            x is not None
            for x in [
                args.theta_c, args.theta_a, args.theta_e, args.theta_t,
                args.router_c, args.router_a, args.router_e, args.router_t,
                args.taint_to_c, args.taint_quar, args.gate_floor,
            ]
        ) or args.tau_shift != 0.0:
            retune_existing(args.out, args.out, args)
    finally:
        try:
            urllib.request.urlopen(urllib.request.Request(f"{base_url}/v1/shutdown", data=b"{}", method="POST"), timeout=5.0)
        except Exception:
            pass
        try:
            proc.wait(timeout=10.0)
        except Exception:
            proc.kill()
        print("[Private C.A.E.T.] Engine stopped & VRAM freed. Only the trained .caet.json remains.")


if __name__ == "__main__":
    main()
