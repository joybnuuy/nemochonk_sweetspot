"""
Self-contained C.A.E.T. end-to-end runner for Mistral-5-Nano 95B:
  1. Launches `nemochonk.exe serve --port <port>` as a child process in the same session.
  2. Waits for `/health` to report `status == "ok"`.
  3. Runs `calibrate_caet.py` (unless --skip-calibrate) -> builds `vectors/caet_mistral5_nano.caet.json`
     and `results/caet_telemetry.json`.
  4. Runs `eval_caet.py` (unless --skip-eval) -> runs dose-response sweeps, 4x4 cross-talk matrix,
     RAG injection isolation, and 4-mode diagnostics -> `results/caet_eval_results.json`.
  5. Gracefully shuts down `nemochonk.exe` via `POST /v1/shutdown` in `finally`.
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request


def wait_for_health(base_url: str, proc: subprocess.Popen, timeout_s: float = 240.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"nemochonk.exe exited prematurely with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as r:
                if r.status == 200:
                    data = json.loads(r.read().decode("utf-8"))
                    if data.get("status") == "ok":
                        print(f"[Runner] Server READY in {time.time() - t0:.1f}s (VRAM free={data.get('vram_free_gb', 0):.2f} GB)")
                        return
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError(f"Server did not become healthy within {timeout_s}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8017)
    ap.add_argument("--max-pairs", type=int, default=20)
    ap.add_argument("--grid", default="-1.0,-0.5,0.0,0.5,1.0")
    ap.add_argument("--skip-calibrate", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--fast-matrix", action="store_true")
    ap.add_argument("--bank", default="vectors/caet_mistral5_nano.caet.json")
    args = ap.parse_args()

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    exe = os.path.join(root, "nemochonk-rs", "target", "release", "nemochonk.exe")
    base_url = f"http://127.0.0.1:{args.port}"
    log_path = os.path.join(root, "results", "caet_server.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    cmd = [
        exe,
        "serve",
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--max-seq-len", "32768",
        "--ram-min-gb", "2.0",
        "--ram-headroom-gb", "2.0",
    ]
    print(f"[Runner] Starting server: {' '.join(cmd)}")
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=root, stdout=log_f, stderr=subprocess.STDOUT)

    try:
        wait_for_health(base_url, proc, timeout_s=240.0)
        py = sys.executable

        if not args.skip_calibrate:
            print("\n" + "=" * 72)
            print("[Runner] PHASE 1: Offline Contrastive Telemetry & Causal Expert Attribution")
            print("=" * 72)
            subprocess.run(
                [
                    py, "-u", os.path.join(root, "scripts", "caet", "calibrate_caet.py"),
                    "--url", base_url,
                    "--max-pairs", str(args.max_pairs),
                    "--out-bank", os.path.join(root, args.bank),
                    "--out-telemetry", os.path.join(root, "results", "caet_telemetry.json"),
                ],
                cwd=root,
                check=True,
            )

        if not args.skip_eval:
            print("\n" + "=" * 72)
            print("[Runner] PHASE 2: Dose-Response Sweeps, 4x4 Cross-Talk Matrix & 4-Mode Diagnostics")
            print("=" * 72)
            eval_cmd = [
                py, "-u", os.path.join(root, "scripts", "caet", "eval_caet.py"),
                "--url", base_url,
                "--bank", os.path.join(root, args.bank),
                f"--grid={args.grid}",
                "--out", os.path.join(root, "results", "caet_eval_results.json"),
            ]
            if args.fast_matrix:
                eval_cmd.append("--fast-matrix")
            subprocess.run(eval_cmd, cwd=root, check=True)
    finally:
        print("\n[Runner] Shutting down nemochonk server gracefully...")
        try:
            req = urllib.request.Request(f"{base_url}/v1/shutdown", data=b"{}", method="POST")
            urllib.request.urlopen(req, timeout=5.0)
        except Exception:
            pass
        try:
            proc.wait(timeout=10.0)
        except Exception:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except Exception:
                proc.kill()
        log_f.close()
        print("[Runner] Done. VRAM freed.")


if __name__ == "__main__":
    main()
