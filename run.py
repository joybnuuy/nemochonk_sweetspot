"""Unified CLI for the NemoChonk-Nano-95B Sweet-Spot Blackwell SM120 Inference Engine.

Commands:
  python run.py verify                   # Standalone pack & direct I/O integrity check
  python run.py generate --prompt "..."  # Single-shot streaming generation
  python run.py chat                     # Interactive multi-turn Mistral v15 chat
  python run.py bench                    # Cold + warm-cache throughput & accuracy benchmark
  python run.py serve --port 8000        # OpenAI-compatible HTTP/SSE server
"""

from __future__ import annotations

import argparse
import sys

from engine.config import EngineConfig, SamplingParams
from engine.loader import SweetSpotPack
from engine.model import NemoChonkEngine


def add_engine_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model-dir", default="model", help="Path to packed model directory")
    p.add_argument("--device", default="cuda", help="Compute device (cuda or cpu)")
    p.add_argument("--vram-slots", type=int, default=0, help="Hot VRAM MXFP4 expert slots (0=auto-fit with WDDM headroom)")
    p.add_argument("--ram-slots", type=int, default=1200, help="Exclusive warm RAM unpacked expert slots (3.34 MB each)")
    p.add_argument("--io-threads", type=int, default=8, help="NVMe read + Zstd decode worker threads")
    p.add_argument("--max-seq-len", type=int, default=16384, help="Pre-allocated KV cache length")
    p.add_argument("--kv-fp8", action="store_true", help="Store MQA KV cache in FP8")
    p.add_argument("--gpu-embeddings", action="store_true", help="Keep tok_embeddings in VRAM instead of CPU")
    p.add_argument("--prefetch", action="store_true", help="Enable speculative 1-layer Fermi-Dirac lookahead prefetch")
    p.add_argument("--no-psr", action="store_true", help="Disable decode-only PSR cache-aware routing")
    p.add_argument("--psr-protect-k", type=int, default=5, help="Top-k exact experts protected from PSR")
    p.add_argument("--psr-delta-min", type=float, default=0.02, help="Min PSR cache bonus")
    p.add_argument("--psr-delta-max", type=float, default=0.15, help="Max PSR cache bonus")
    p.add_argument("--no-unbuffered-io", action="store_true", help="Disable Windows FILE_FLAG_NO_BUFFERING")
    p.add_argument("--mtp", action="store_true", help="Enable CPU-pinned MTP head for MTP-PSR modulation (+1.1 GB RAM)")
    p.add_argument("--no-triton", action="store_true", help="Disable custom SM120 Triton kernels")


def build_engine_cfg(args: argparse.Namespace) -> EngineConfig:
    return EngineConfig(
        model_dir=args.model_dir,
        device=args.device,
        vram_expert_slots=args.vram_slots,
        ram_expert_slots=args.ram_slots,
        embeddings_on_cpu=not args.gpu_embeddings,
        max_seq_len=args.max_seq_len,
        kv_cache_fp8=args.kv_fp8,
        use_unbuffered_io=not args.no_unbuffered_io,
        io_threads=args.io_threads,
        prefetch_enabled=args.prefetch,
        psr_enabled=not args.no_psr,
        psr_protect_k=args.psr_protect_k,
        psr_delta_min=args.psr_delta_min,
        psr_delta_max=args.psr_delta_max,
        enable_mtp=args.mtp,
        use_triton_kernels=not args.no_triton,
    )


def cmd_verify(args: argparse.Namespace) -> None:
    print(f"[Verify] Inspecting packed model in {args.model_dir}...", flush=True)
    pack = SweetSpotPack(args.model_dir)
    report = pack.verify_integrity()
    for k, v in report.items():
        print(f"  {k:<48} {v}")
    print("[Verify] ALL PACK CHECKS PASSED!")


def cmd_generate(args: argparse.Namespace) -> None:
    engine = NemoChonkEngine(build_engine_cfg(args))
    try:
        if args.chat:
            msgs = []
            if args.system:
                msgs.append({"role": "system", "content": args.system})
            msgs.append({"role": "user", "content": args.prompt})
            prompt_ids = engine.tokenizer.format_chat(msgs, add_generation_prompt=True, thinking=args.thinking)
        else:
            prompt_ids = engine.tokenizer.encode(args.prompt, add_bos=True)

        sp = SamplingParams(
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            min_p=args.min_p,
            repetition_penalty=args.rep_penalty,
            seed=args.seed,
        )

        print("\n--- OUTPUT ---", flush=True)
        final_stats = None
        for text, stats in engine.generate_stream(prompt_ids, sp, reset=True):
            if text:
                sys.stdout.write(text)
                sys.stdout.flush()
            if stats is not None:
                final_stats = stats
        print("\n--- STATS ---")
        if final_stats is not None:
            print(
                f"Prompt: {final_stats.prompt_tokens} tok ({final_stats.prefill_tps:.1f} tok/s, {final_stats.prefill_s:.2f}s) | "
                f"Gen: {final_stats.generated_tokens} tok ({final_stats.decode_tps:.2f} tok/s, {final_stats.decode_s:.2f}s) | "
                f"TTFT: {final_stats.ttft_s:.2f}s"
            )
            print(f"Cache:  {final_stats.cache_summary}")
    finally:
        engine.close()


def cmd_chat(args: argparse.Namespace) -> None:
    engine = NemoChonkEngine(build_engine_cfg(args))
    history: list[dict[str, str]] = []
    if args.system:
        history.append({"role": "system", "content": args.system})
    thinking = args.thinking
    print("\nInteractive NemoChonk-95B Chat. Commands: /reset, /think, /exit", flush=True)
    try:
        while True:
            try:
                user_in = input("\nYou> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_in:
                continue
            if user_in == "/exit":
                break
            if user_in == "/reset":
                history = [{"role": "system", "content": args.system}] if args.system else []
                engine.reset_state()
                print("[Conversation reset]")
                continue
            if user_in == "/think":
                thinking = not thinking
                print(f"[Thinking mode: {'ON' if thinking else 'OFF'}]")
                continue

            history.append({"role": "user", "content": user_in})
            prompt_ids = engine.tokenizer.format_chat(history, add_generation_prompt=True, thinking=thinking)
            sp = SamplingParams(
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                min_p=args.min_p,
            )

            print("NemoChonk> ", end="", flush=True)
            reply_parts = []
            final_stats = None
            for text, stats in engine.generate_stream(prompt_ids, sp, reset=True):
                if text:
                    sys.stdout.write(text)
                    sys.stdout.flush()
                    reply_parts.append(text)
                if stats is not None:
                    final_stats = stats
            history.append({"role": "assistant", "content": "".join(reply_parts)})
            if final_stats is not None:
                print(
                    f"\n  [{final_stats.decode_tps:.2f} tok/s | {final_stats.generated_tokens} tok | {final_stats.cache_summary}]"
                )
    finally:
        engine.close()


def cmd_bench(args: argparse.Namespace) -> None:
    engine = NemoChonkEngine(build_engine_cfg(args))
    try:
        prompt = (
            "def fibonacci(n, memo={}):\n"
            "    if n <= 1:\n"
            "        return n\n"
            "    if n not in memo:\n"
            "        memo[n] = fibonacci(n - 1, memo) + fibonacci(n - 2, memo)\n"
            "    return memo[n]\n"
            "\n"
            "# Write a fast iterative version and explain the time/space complexity:\n"
        )
        ids = engine.tokenizer.encode(prompt, add_bos=True)
        sp = SamplingParams(max_tokens=args.tokens, temperature=0.0)

        for run_idx, label in [(1, "COLD CACHE"), (2, "WARM CACHE")]:
            print(f"\n=== BENCHMARK PASS {run_idx}: {label} ({len(ids)} prompt tok -> {args.tokens} gen tok) ===", flush=True)
            parts = []
            final_stats = None
            for text, stats in engine.generate_stream(ids, sp, reset=True):
                if text:
                    parts.append(text)
                if stats is not None:
                    final_stats = stats
            sample_out = "".join(parts)[:240].replace("\n", "\\n")
            print(f"Sample: {sample_out}")
            if final_stats is not None:
                print(
                    f"Prefill: {final_stats.prompt_tokens} tok in {final_stats.prefill_s:.2f}s ({final_stats.prefill_tps:.1f} tok/s) | "
                    f"Decode: {final_stats.generated_tokens} tok in {final_stats.decode_s:.2f}s ({final_stats.decode_tps:.2f} tok/s)"
                )
                print(f"Cache:   {final_stats.cache_summary}")
    finally:
        engine.close()


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn
    from engine.server import create_app

    engine = NemoChonkEngine(build_engine_cfg(args))
    app = create_app(engine)
    try:
        uvicorn.run(app, host=args.host, port=args.port)
    finally:
        engine.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="NemoChonk-Nano-95B Sweet-Spot Blackwell SM120 Engine")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ver = sub.add_parser("verify", help="Verify packed model files without loading full model")
    p_ver.add_argument("--model-dir", default="model")

    p_gen = sub.add_parser("generate", help="Generate text from a prompt")
    add_engine_args(p_gen)
    p_gen.add_argument("--prompt", required=True)
    p_gen.add_argument("--system", default="")
    p_gen.add_argument("--chat", action="store_true", help="Wrap prompt in Mistral v15 [INST] chat template")
    p_gen.add_argument("--thinking", action="store_true", help="Open [THINK] block in chat mode")
    p_gen.add_argument("--max-tokens", type=int, default=128)
    p_gen.add_argument("--temperature", type=float, default=0.6)
    p_gen.add_argument("--top-p", type=float, default=0.95)
    p_gen.add_argument("--top-k", type=int, default=0)
    p_gen.add_argument("--min-p", type=float, default=0.005)
    p_gen.add_argument("--rep-penalty", type=float, default=1.0)
    p_gen.add_argument("--seed", type=int, default=None)

    p_chat = sub.add_parser("chat", help="Interactive multi-turn chat")
    add_engine_args(p_chat)
    p_chat.add_argument("--system", default="")
    p_chat.add_argument("--thinking", action="store_true")
    p_chat.add_argument("--max-tokens", type=int, default=512)
    p_chat.add_argument("--temperature", type=float, default=0.6)
    p_chat.add_argument("--top-p", type=float, default=0.95)
    p_chat.add_argument("--min-p", type=float, default=0.005)

    p_bench = sub.add_parser("bench", help="Run cold + warm cache decode benchmark")
    add_engine_args(p_bench)
    p_bench.add_argument("--tokens", type=int, default=48, help="Tokens to generate per pass")

    p_srv = sub.add_parser("serve", help="Start OpenAI-compatible HTTP/SSE server")
    add_engine_args(p_srv)
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)

    args = ap.parse_args()
    if args.cmd == "verify":
        cmd_verify(args)
    elif args.cmd == "generate":
        cmd_generate(args)
    elif args.cmd == "chat":
        cmd_chat(args)
    elif args.cmd == "bench":
        cmd_bench(args)
    elif args.cmd == "serve":
        cmd_serve(args)


if __name__ == "__main__":
    main()
