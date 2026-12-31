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
- `nemochonk serve` — OpenAI-compatible HTTP/1.1 SSE server (`/ui`, `/health`, `/v1/models`, `/v1/chat/completions`, `GET/POST /v1/policy`, `GET /v1/kv/status`, `POST /v1/kv/backup`, `POST /v1/kv/restore`, `DELETE /v1/kv/stash`, `POST /v1/shutdown`, `GET/POST /v1/control-vector`)
- `nemochonk-tray` — Native pure-Win32 Windows System Tray watchdog (`~420 KB`, zero console window): auto-loads `nemochonk serve` when any watched app in `tray_config.json` runs, flushes dirty KV & unloads after 180s cooldown, and exposes 1-click live presets + left-click `/ui` dashboard (`.\scripts\start_tray.ps1`, optional `-InstallStartup`)
- `nemochonk generate --chat --prompt "..."` — Single-shot streaming generation (supports repeatable `--image <PATH>`)
- `nemochonk chat` — Interactive terminal chat
- `nemochonk bench --tokens 128 --profile` — 4-pass decode + latency profile benchmark
- `nemochonk bench-ctx --prompt-file <txt> --tokens 64 --json-out curve.json` — Live `4K → 1M` context scaling sweep
- `nemochonk bench-long --prompt-file <txt> --kl-ref <bin>` — Multi-turn 4K/8K benchmark & exact 96-step KL divergence evaluator

### Key Flags (`CommonArgs`)

| Flag | Default | Description |
|---|---|---|
| `--max-seq-len` | `1048576` | Max context length (`0` extra VRAM vs 16K!) |
| `--dsa-thresh` | `16384` | Context length above which Native DSA activates |
| `--dsa-topk` | `2048` | Top-scoring KV tokens attended per MQA layer under DSA (`512..=2048`; `1024` in `Max Speed`) |
| `--moe-active-k` | `10` | Active routed MoE experts per token (`6..=10`; `10` lossless default, `9` in `Max Speed`) |
| `--kv-ram-mb` | `1800` | Cold KV RAM budget before spilling to QD=12 `544 B/tok` NVMe swap (`1800 MB` = `0 MB` swap up to `~384K`) |
| `--evict-q3-ratio` | `0.45` | Fraction of expert VRAM for async On-GPU warm eviction (`0.0` = ultra-fidelity Pure 4-bit) |
| `--evict-w2-mode` | `2d8` | Warm W2 eviction quantization format: `2d8` (`2.16 MiB`, best KL/slot), `q2` (`1.97 MiB`, max speed/slots), or `q3` (`2.34 MiB`, highest W2 SQNR) |
| `--ram-min-gb` | `2.0` | Guaranteed floor (GB) for the Exclusive Warm-Victim RAM Cache (`884` `2D8` / `968` `Q2` slots) |
| `--ram-headroom-gb` | `2.0` | Target free OS RAM headroom (GB) for dynamic cache expansion & Win32 `VirtualFree` trimming (`0` = static floor only) |
| `--no-cpu-ram-experts` | `false` | Disable direct CPU AVX2 execution of warm RAM-resident experts (default ON: overlaps inside GPU mixer, `0` OCuLink H2D & `0` VRAM eviction) |
| `--e8p-psr-scale` | `0.85` | PSR bonus multiplier on warm evicted slots (`1.0` = equal to 4-bit) |
| `--rs-lrfu` | *auto-on with warm slab* | Exact 14,336-expert Router-Shadow LRFU + 32-slot bypass ring (`1.08×` eviction hysteresis) |
| `--no-psr` | `false` | Disable Predictive Speculative Routing (exact top-10 routing) |
| `--no-e3flip-trunk` | `false` | Disable default lossless `E3FLIP-7B` trunk + `lm_head` compression (`-377 MB` VRAM, `0.0000` KLD, L2-strip `TC32` prefill) |
| `--no-delta-e8m0` | `false` | Disable default lossless `Delta-E8M0` 2b/4b scale packing (`-60 MB` VRAM, `0.0000` KLD) |
| `--compress-trunk` | `false` | Legacy lossless Huff-MXFP8 trunk (superseded by default `E3FLIP-7B + Delta-E8M0`) |
| `--mtp-k` | `3` | MTP speculative draft depth (`0` to disable, `1..=4`; `K=3` default) |
| `--mtp-vocab-limit` | `65536` | Lossless MTP draft LM-head vocabulary shortlist (`0` = full `262,144`) |
| `--control-vector` | *(none)* | Path to `.gguf` or `.safetensors` runtime control vector (see [Control Vectors](control_vectors.md)) |
| `--control-vector-scale` | `1.0` | Live steering strength (`0.0` = bypassed) |
| `--control-vector-layers` | *(all)* | Inclusive physical block range `0..=43`, e.g. `12:34` |

---

## 6. Windows Tray Addon, Live `/ui` Policy & NVMe KV Session Stash

### Native Tray Watchdog (`nemochonk-tray.exe`)
- Copy [tray_config.example.json](../tray_config.example.json) to `tray_config.json` (created automatically on first launch) and run:
  ```powershell
  .\scripts\start_tray.ps1                  # start in system tray
  .\scripts\start_tray.ps1 -InstallStartup  # also add Windows Startup shortcut
  ```
- **Icon Colors:** Gray = Unloaded (`0 MB` VRAM) · Amber = Loading or 180s Grace Cooldown · Green = Ready.
- **Left-Click:** Opens the built-in dark-mode **`http://127.0.0.1:8000/ui`** Live Policy & KV Stash dashboard.
- **Right-Click:** Switch lifecycle mode (`Auto` / `Pin Loaded` / `Unload Now`), apply live 1-click presets (`Balanced`, `Max Speed`, `Ultra-Fidelity`, `Bit-Exact`), trigger `Backup KV Session Now`, or edit/reload `tray_config.json`.

### Live Policy API (`GET/POST /v1/policy`)
- **Zero-latency (`0 ms`) live tweaks:** `psr_enabled`, `psr_protect_k`, `psr_delta*`, `e8p_psr_scale`, `moe_active_k`, `dsa_topk`, `mtp_draft_k`, `mtp_conf_margin`, `lookahead`, `dsa_thresh`, `kv_fp8_k_mode` (`splitzip_256k` / `eager_fp8` / `lossless_bf16`), `kv_ram_mb`, `default_thinking`.
- **Zero-VRAM-spike in-place slab rebuild (`~50 ms`):** Changing `evict_q3_ratio` or `rs_lrfu` (or switching presets like `balanced` ↔ `ultra_fidelity`) frees and reallocates expert slabs in place **without restarting the server or losing your active KV cache**.

### Multi-Slot NVMe KV + GDP + MTP Session Stash (`.kv_backups/*.nckv`)
- **Subagent KV Thrash Protection:** Right before a short OpenCode subagent prompt calls `reset_state()`, any active session `≥ 256` tokens is stashed atomically to `.kv_backups/*.nckv` (Zstd-L1, `~50–150 ms`). When the Main Agent resumes, in-RAM header lookup (`<10 µs`) automatically revives the full session — **including pre-`[THINK]` turn-boundary rewind when OpenCode strips `[THINK]...[/THINK]` from history**.
- **Periodic / Idle / Pre-Unload Persistence:** Dirty sessions auto-backup after **45 s idle** or every **10 minutes** (0 bytes written when clean), and `POST /v1/shutdown` flushes dirty state right before tray unload. Bounded to **6 slots / 4 GB / 24h TTL** with same-conversation in-place deduplication.

---

Next: **[Benchmarks & Divergence Metrics →](benchmarks.md)** · **[Runtime Control Vectors →](control_vectors.md)**
