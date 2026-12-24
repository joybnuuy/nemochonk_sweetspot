# Building, Packing & OpenCode Setup

← Back to [README](../README.md) · See also: [Architecture](architecture.md) · [Benchmarks](benchmarks.md) · [Control Vectors](control_vectors.md) · [Hardware Guide](hardware_guide.md)

---

## 1. Prerequisites

- **OS:** Windows 11 x64 (tested; Linux CUDA supported with standard `libcuda.so.1` / `libnvcomp.so`)
- **GPU:** NVIDIA Blackwell SM120 GPU (e.g. RTX 5060 Ti 16 GB, RTX 5070/5080/5090) with recent Game Ready / Studio driver (`nvcuda.dll` + `nvrtc64_120_0.dll`)
- **nvCOMP:** `nvcomp64_*.dll` on `PATH` or inside `nemochonk-rs/` (used for ~96–296 GB/s GPU batched rANS expert decompression; optional if running legacy Zstd packs)
- **Toolchain:**
  - Rust toolchain (`rustup` / `cargo`, stable 1.80+)
  - Visual Studio 2022 Build Tools (`Desktop development with C++`, `vcvars64.bat`)
  - Python 3.10+ (only for initial model packing, OpenCode config patching, and optional control-vector packing)

---

## 2. Building `nemochonk-rs`

Open an **x64 Native Tools Command Prompt for VS 2022** (or initialize `vcvars64.bat`) and compile in release mode:

```cmd
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
cd nemochonk-rs
cargo build --release
```

Run unit tests (verifies SplitZip-BF16 bit-exact round-trip, FP8(g32) K >30 dB SQNR, 544 B/tok swap unpack, 16-tok coarse DSA exact upper bound & needle recall, and `.safetensors` control vector parsing):

```cmd
cargo test --release -- --nocapture
```

The release binary is output to `nemochonk-rs\target\release\nemochonk.exe`. On first run, NVRTC compiles `kernels/sm120_kernels.cu` to `.cuda_cache/` (`~35–45 s` once); subsequent launches load the cached cubin/PTX in **`~0.15 s`** (`~8.4–9.2 s` total startup).

---

## 3. Packing the Model (`model/`)

Download `mistralai/NemoChonk-Nano-95B-A7B-Preview` from Hugging Face, then convert it into the 4 KB-aligned `nemochonk_sweetspot_v1` GPU-rANS pack (**41.9 GiB** total vs `63.4 GB` upstream):

```powershell
# Step 1: Pack trunk (MXFP8+Zstd), MTP (E8-4bit), vision (MXFP8), and initial MXFP4 experts
python scripts/pack_sweetspot_model.py --src <PATH_TO_HF_MODEL> --dst model

# Step 2: Repack main experts into 4KB-aligned 128 KiB-chunked nvCOMP GPU-rANS (MX4A)
python scripts/repack_experts_nvcomp_ans.py --model-dir model

# Step 3 (Optional): Delete the intermediate Zstd expert pack to reclaim ~35.7 GiB
Remove-Item model\main_experts_pack.bin, model\manifest.json
```

### Final `model/` Layout (`41.93 GiB`)

| File | Size | Contents |
|---|---:|---|
| `main_experts_ans.bin` | `35.65 GiB` | All 14,336 routed experts (`MX4A` GPU-rANS, 4 KB-aligned for Win32 unbuffered direct I/O) |
| `trunk_mxfp8.zstpack` | `3.94 GiB` | Text + MTP resident non-expert weights (`MXFP8` + Zstd) |
| `vision_mxfp8.zstpack` | `1.30 GiB` | 30-layer Pixtral Vision Encoder + Projector (on-demand) |
| `mtp_experts_e8_2bpw.bin` | `1.00 GiB` | All 512 MTP `mtp_layers.0` experts (RAM-resident `E8` lattice) |
| `tekken.json` | `32 MiB` | Mistral v15 tokenizer (`262,144` vocab, native `[THINK]` / `[TOOL_CALLS]`) |
| `manifest_ans.json` / `params.json` | `~3 MiB` | $O(1)$ tensor offset index & model config |

Verify pack integrity and direct NVMe read path:
```powershell
.\nemochonk-rs\target\release\nemochonk.exe verify --model-dir model
```

---

## 4. OpenCode Desktop & CLI Integration

OpenCode Desktop on Windows reads **two** files:
1. `%USERPROFILE%\.config\opencode\opencode.jsonc` (provider + model config)
2. `%APPDATA%\ai.opencode.desktop\opencode.global.dat` (UI model-picker visibility flag)

Use the included launcher script to safely back up and patch both files, then start the local OpenAI-compatible server:

```powershell
# Default: 1M context, Q3 r=0.45, PSR 0.85, port 8000
.\scripts\start_opencode_server.ps1

# Custom port / thinking off / runtime control vector
.\scripts\start_opencode_server.ps1 -Port 8000 -NoThinking -ControlVector vectors\my_vec.safetensors -ControlVectorScale 0.75
```

> **Note:** Close OpenCode Desktop once before running `patch_opencode_desktop.ps1` so `opencode.global.dat` isn't overwritten by a running Desktop instance. After patching, open OpenCode Desktop and pick **`NemoChonk-Nano-95B (Q3+4b, 1M DSA)`**.

---

## 5. CLI & Server Reference

### Subcommands
- `nemochonk serve` — OpenAI-compatible HTTP/1.1 SSE server (`/health`, `/v1/models`, `/v1/chat/completions`, `GET/POST /v1/control-vector`)
- `nemochonk generate --chat --prompt "..."` — Single-shot streaming generation
- `nemochonk chat` — Interactive terminal chat
- `nemochonk bench --tokens 128 --profile` — 4-pass decode + latency profile benchmark
- `nemochonk bench-ctx --prompt-file <txt> --tokens 64 --json-out curve.json` — Live `4K → 1M` context scaling sweep
- `nemochonk bench-long --prompt-file <txt> --kl-ref <bin>` — Multi-turn 4K/8K benchmark & exact 96-step KL divergence evaluator

### Key Flags (`CommonArgs`)

| Flag | Default | Description |
|---|---|---|
| `--max-seq-len` | `1048576` | Max context length (`0` extra VRAM vs 16K!) |
| `--dsa-thresh` | `16384` | Context length above which Native DSA `top-2048` activates |
| `--kv-ram-mb` | `1800` | Cold KV RAM budget before spilling to QD=12 `544 B/tok` NVMe swap (`1800 MB` = `0 MB` swap up to `~384K`) |
| `--evict-q3-ratio` | `0.45` | Fraction of expert VRAM for async On-GPU `Q3-H32-g128` (`0.0` = ultra-low-drift Pure 4-bit) |
| `--e8p-psr-scale` | `0.85` | PSR bonus multiplier on warm Q3 slots (`1.0` = equal to 4-bit) |
| `--rs-lrfu` | *auto-on with Q3* | Exact 14,336-expert Router-Shadow LRFU + 32-slot bypass ring |
| `--no-psr` | `false` | Disable Predictive Speculative Routing (exact top-10 routing) |
| `--compress-trunk` | `false` | Opt-in lossless Huff-MXFP8 trunk (`-437 MB` VRAM → `+88` 4-bit slots; slightly slower prefill) |
| `--mtp-k` | `3` | MTP speculative draft depth (`0` to disable, `1..=3`) |
| `--control-vector` | *(none)* | Path to `.safetensors` runtime control vector (see [Control Vectors](control_vectors.md)) |
| `--control-vector-scale` | `1.0` | Live steering strength (`0.0` = bypassed) |
| `--control-vector-layers` | *(all)* | Inclusive physical block range `0..=43`, e.g. `12:34` |

---

Next: **[Benchmarks & Divergence Metrics →](benchmarks.md)** · **[Runtime Control Vectors →](control_vectors.md)**
