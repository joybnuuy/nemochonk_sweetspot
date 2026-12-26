# NemoChonk-SweetSpot (`nemochonk-rs`)

Native Rust + Blackwell SM120 CUDA inference engine, compression suite, and runtime steering toolkit for **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)** — running a **95.2B-parameter, 1M-context Sparse MoE model** at **`37–43 tok/s` (Balanced) and up to `50 tok/s` (Max Speed)** with **`483–528 tok/s` long prefill** on a single **16 GB consumer GPU over OCuLink (PCIe 4.0 x4)** with **16 GB host RAM** and a **1 TB NVMe SSD**.

> **Reference Rig:** RTX 5060 Ti 16 GB (SM 12.0, OCuLink PCIe 4.0 x4) · Ryzen 5 PRO 6650H (6C/12T AVX2) · 16 GB DDR5 RAM · WD SN740 1 TB NVMe (Windows 11 WDDM).

### Headline Verified Results

| Metric | Measured Result | Notes |
|---|---:|---|
| **Balanced Decode (`2D-Abs8 r=0.45`)** | **`37.6 – 43.3 tok/s`** | **`37.6 tok/s`** @ 6.8K OpenCode · **`39.2 – 43.3 tok/s`** warm bench (`68–77 tok/s` VRAM burst, `K=3`) |
| **Max Speed Decode (`Q2 r=0.50`)** | **`43.5 – 50.0 tok/s`** | **`44.5 tok/s`** cold Pass 1 · peaks **`49.95 tok/s`** (`20.0 ms/tok`, `94.3%` VRAM hit) |
| **Long Prefill (6.8K OpenCode)** | **`483 – 528 tok/s`** | `12.8 – 14.0 s` @ 6,774 tok via VRAM-Resident Layer-Major + `TC16` Tensor-Core MoE (`~1.7–2.1×` over v1) |
| **Short Warm Prefill / Turn 2+ TTFT** | **`57 – 121 tok/s`** | `0.07 s` @ 9 tok · `1.18 – 1.25 s` @ 71 tok warm · `1.35 s` @ 18K cached delta (`27.7 MB` GDP) |
| **Full 1M Context Decode** | **`6.94 tok/s`** @ 1,048,064 | `20.4 tok/s` @ 128K · `16.1` @ 256K (`0 MB` swap) · `10.6` @ 512K |
| **VRAM Ceiling (4K → 1M)** | **`15.25 – 15.62 GB`** flat | Never exceeds 16 GB budget across a 256× context span |
| **Fidelity vs Pure 4-bit Exact** | **`KL = 0.0077 – 0.0092 nats`** | `2D-Abs8` Balanced @ 6.8K: **`100.0%` Top-5** · **`99.93%` `min_p` kept** (`0.0065` in `Q3` / `0.0033` pure-4b) |
| **Total Disk Footprint** | **`41.93 GiB`** | `35.65 GiB` GPU-rANS MXFP4 + `3.94 GiB` MXFP8 + `1.00 GiB` MTP + `1.30 GiB` vision |

---

## Key Innovations

1. **4 KB-Aligned Lossless GPU-rANS MXFP4 Streaming (`main_experts_ans.bin`, `35.65 GiB`):** Cold experts stream directly from NVMe over OCuLink PCIe 4.0 x4 and unpack on-GPU via `nvCOMP` ANS (`~1.05–1.10×` lossless ratio on MXFP4).
2. **Async On-GPU Sub-Q3 Eviction Quantization (`2D-Abs8` Default, `Q2` Max Speed, `Q3` Fidelity — `0 GB` extra SSD):** Evicted hot 4-bit experts are asynchronously Hadamard-32 quantized on `transfer_stream` using **2D-Abs8 (`2.16 MiB/slot`, `12.37 dB` W2, `76 µs`)**, **Bit-Planar Q2 (`1.97 MiB/slot`, `65 µs`)**, or **Q3-LM (`2.34 MiB/slot`, `14.68 dB`)** with exact least-squares group scales, expanding VRAM to **`~3,950 – 4,270+` total slots** with `0` extra SSD and `0` upgrade reads.
3. **Full-Duplex Exclusive Warm-Victim Dynamic RAM Cache (`--ram-min-gb 6.0 --ram-headroom-gb 2.0`):** Victims evicted from the warm VRAM slab stream out over full-duplex D2H (max 1 in-flight, zero stall) into an exclusive host RAM pool holding **`2,653` `2D-Abs8` / `2,906` `Q2` slots** guaranteed floor, dynamically expanding into idle OS RAM and trimming back via Win32 `VirtualFree` whenever free RAM dips below the `2.0 GB` headroom target (so games/apps never choke).
4. **Blackwell SM 12.0 Zero-SMEM / Warp-Split / Tensor-Core Kernels (`6,160+ LOC CUDA`):**
   - **Zero-SMEM `PRMT` Q3 W1** (`__byte_perm` hardware lookup, `212.5 GB/s` at `M=4`) + **32-lane warp-register `SHFL.IDX` signed LUT** for `2D-Abs8` + **Warp-Split `(24, U, 1)` Sparse W2** (`2.41–2.97 µs/exp` at `M=4`, `1.63×` faster).
   - **Templated `f16x2` Shared-`X` MXFP8 GEMM** (`371.7 GB/s` @ `M=2`, `58.3 dB` SQNR) + **Tight Packed Single-H2D Wave Metadata** (`moe_launch` `1.46 → 0.63 ms/tok`, `2.3×`).
   - **Batched `M ≤ 16` Tensor-Core MoE Prefill (`mma.sync.m16n8k16`) + VRAM-Resident Long Prefill + Warm-Tier Async Prefetch:** Eliminates `~23 GB` pageable PCIe ping-pong and `~2,000` per-chunk GPU sync stalls (`6.33 µs/exp` MXFP4 / `9.28 µs/exp` `2D-Abs8`, **`4.0–4.2×`** vs `M=4`), lifting 6.8K prefill to **`483–528 tok/s`**.
5. **`RS-LRFU-Bypass` Cache Policy (`1.08×` Hysteresis):** Combines recency-frequency (`LRFU`) with bypass protection so high-entropy lexical layers (`L5–L14`, `H ≈ 8.2` bits) cannot evict heavily reused deep semantic experts (`L39/L52`, `H ≈ 5.8` bits).
6. **4-Tier 1M (`1,048,576`) Context KV Stack:**
   - **0 – 16K (Hot GPU, `98 MB` flat):** Exact `BF16 K` + native `FP8(g32) V`.
   - **16K – 256K (Cold RAM, `0 MB` swap):** Lossless `SplitZip-BF16 K` (`1.326×`, bit-exact) + `FP8(g32) V`.
   - **> 256K – 1M (Overflow + NVMe Swap):** Auto-demotes `K` to `FP8(g32)` (`>30 dB` SQNR), enables a **16-token INT8 `[k_min, k_max]` coarse block-max DSA pre-filter** (`23×` less PCIe, `0` upper-bound violations, `#1` needle rank, `98.4%` top-64 recall), and streams cold `544 B/tok` slots over `QD=12` parallel NVMe handles.
7. **E8-Quantized MTP (`K=3`, `V=65,536` Lossless Shortlist) + CUDA Graphs:** Lightweight `1.00 GiB` MTP draft head runs `K=3` speculative verification (`K=4` opt-in) inside captured CUDA Graphs with a `65,536`-token lossless draft shortlist, sustaining `2.2–3.1` accepted tokens per verify step.
8. **CUDA-Graph-Safe Runtime Control Vectors (`.gguf` & `.safetensors`):** Supports both rank-`R` symmetric refusal/concept projection (`project`, GLP v3 spec — mapping 40 fused GGUF layers onto 44 physical blocks) and additive steering (`add`) with a live HTTP scale knob (`POST /v1/control-vector`) and zero graph recapture.
9. **On-Demand Streaming Vision Encoder (`vision_mxfp8.zstpack`, `0 MB` Idle VRAM):** Streams all 30 Pixtral ViT layers + `Mistral3PatchMerger` + `vision_language_adapter` one layer at a time through a reusable `~56 MB` GPU buffer overlapped with Rayon Zstd decompression (`~1.49 s` for `672×448` / `384` tokens), then frees 100% of vision VRAM before LLM prefill. Supports OpenAI multimodal `image_url` (`data:image/...;base64,...` & local paths), OpenCode Desktop image attachments, multi-turn image KV prefix reuse, and CLI `--image`.
10. **Native Windows Tray Watchdog, Live `/ui` Policy Control & Multi-Slot NVMe KV Stash (`nemochonk-tray.exe`):** Pure-Win32 `~420 KB` tray utility watches target apps (e.g. OpenCode Desktop / CLI), auto-loads `nemochonk.exe serve` on demand, and after a 3-minute grace cooldown flushes dirty KV+GDP sessions to `.kv_backups/*.nckv` and unloads to free all 16 GB VRAM. Includes a built-in zero-dependency **`/ui` web control panel** + `GET/POST /v1/policy` for live presets & zero-VRAM-spike slab swaps without losing KV cache, plus a **6-slot Zstd-compressed NVMe KV+GDP+MTP stash** that prevents OpenCode subagent KV thrashing (including pre-`[THINK]` turn-boundary rewind!) and auto-saves every 45s idle / 10 minutes.
11. **Fermi-Dirac Expert Load Calibration (Included Paper):** Derives why Top-$K$ MoE prefetching obeys Fermi-Dirac statistics (Pauli exclusion) rather than scaled softmax — included in full as **[paper/main.pdf](paper/main.pdf)**.

---

## Architecture at a Glance

```mermaid
flowchart LR
    NVMe["WD SN740 NVMe<br/>main_experts_ans.bin (35.6 GiB)<br/>4KB-aligned MX4A GPU-rANS"] -->|Async Direct I/O<br/>+ nvCOMP H2D| V4["Hot 4-bit MXFP4 VRAM<br/>~1,850 slots (exact 4b)<br/>RS-LRFU-Bypass"]
    V4 -->|Async transfer_stream<br/>65-76 us FWHT-32| VQ["Warm 2D-Abs8 / Q2 / Q3 VRAM<br/>~2,100-2,400 slots (0 GB SSD)<br/>PRMT + Warp-Split W2"]
    VQ <-->|Full-Duplex D2H/H2D<br/>Dynamic VirtualFree| RAM["Exclusive Warm Victim RAM<br/>2,653-2,906+ slots (6GB floor / 2GB headroom)<br/>+ 512 MTP E8-4b Experts"]
    KV0["Hot GPU KV (0-16K)<br/>BF16 K + FP8(g32) V<br/>98 MB flat"] -->|Evict 256-tok page| KV1["Cold RAM KV (16K-256K)<br/>Lossless SplitZip-BF16 K (1.33x)<br/>+ FP8(g32) V"]
    KV1 -->|>256K Demote| KV2["Overflow KV (256K-1M)<br/>FP8(g32) K + 16-tok Coarse DSA<br/>+ QD=12 544B/tok Swap"]
```

---

## Benchmarks & Fidelity

All measurements below were run live on the RTX 5060 Ti 16 GB OCuLink rig. Full kernel microbenchmarks, sweep logs, and ablations live in **[docs/benchmarks.md](docs/benchmarks.md)**.

### 1. Field Prefill & Decode Speeds (Current SM120 Engine)

| Operation | Measured Speed | Typical Latency | Notes |
|---|---:|---:|---|
| **Cold Startup** (PTX cached) | — | **`~8.4 – 9.2 s`** | Disk `tok_emb` LRU + MXFP8 trunk upload |
| **Long Prefill (`6,774` tok OpenCode)** | **`483 – 528 tok/s`** | **`12.8 – 14.0 s`** | VRAM-Resident Layer-Major + `TC16` Tensor-Core MoE + Warm-Tier Prefetch |
| **Short Warm Prefill (`9` / `71` tok)** | **`120.8` / `57.0 – 59.9 tok/s`** | **`0.07 s` / `1.18 – 1.25 s`** | Overlapped next-chunk prefetch + warm RAM/VRAM hit |
| **Turn 2+ Cached Delta (`24–64` tok)** | — | **`1.1 – 1.4 s`** | `17,896 / 17,920` cached in `1.35 s` via `27.7 MB` GDP checkpoint |
| **Balanced Decode (`2D-Abs8 r=0.45`)** | **`37.6 – 43.3 tok/s`** | **`23.1 – 26.6 ms/tok`** | `37.61 tok/s` @ 6.8K OpenCode (`93.4%` VRAM) · `40.7–43.3` warmed bench · `68–77` burst |
| **Max Speed Decode (`Q2 r=0.50`)** | **`43.5 – 50.0 tok/s`** | **`20.0 – 23.0 ms/tok`** | `44.50 tok/s` cold Pass 1 · peaks **`49.95 tok/s`** (`94.3%` VRAM hit) |
| **18K Warm Turn-2 Needle Recall** | **`28.75 tok/s`** *(v1)* | `1.35 s` delta prefill | Verbatim recall of buried token from cold SplitZip RAM |

### 2. Exact Logit Divergence (vs. Pure 4-Bit MXFP4 Exact Reference)

Measured via 96-step exact teacher-forced evaluation against **Pure 4-bit MXFP4 Exact (`--no-psr`, `b=1` dense BF16 KV)** on real 4K–8K OpenCode Rust/CUDA code-review sessions:

| Configuration | Context / Mode | `KL_mean` (nats) | Eff. PPL (`e^KL`) | `KL_p95` | Top-1 % | Top-5 % | `min_p=0.005` Kept | `min_p=0.005` Junk |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| *Self-KL Floor* (`Pure 4b --no-psr`, `b=4` vs `b=1`) | 4K Dense | `0.0006` | `1.0006×` | `0.0033` | `100.0%` | `100.0%` | `99.97%` | `0.03%` |
| *Ultra-Fidelity* (`Pure 4b + RS-LRFU + PSR`) | 4K–8K Dense | `0.0032 – 0.0034` | `1.0033×` | `0.0173` | `97.9%` | `100.0%` | `99.97%` | `0.05%` |
| **Q3 Fidelity (`Q3 r=0.45 + SplitZip + FP8-V`)** | **4K / 8K Sparse** | **`0.0065 – 0.0074`** | **`1.007×`** | **`0.0319`** | **`96.9%`** | **`100.0%`** | **`99.98%`** | **`0.15%`** |
| **Balanced Default (`2D-Abs8 r=0.45 + SplitZip`)** | **4-Domain / 6.8K** | **`0.0092 – 0.0097`** | **`1.0095×`** | **`0.0341`** | **`97.4%`** *(4-dom)* | **`100.0%`** | **`99.93%`** | **`0.18%`** |
| **Max Speed (`Q2 r=0.50 + protect-2`)** | **4-Domain (4K–64K)** | **`0.0150`** | **`1.0151×`** | **`0.0754`** | **`96.6%`** *(4-dom)* | **`100.0%`** | **`99.91%`** | **`0.19%`** |
| *(Dropped)* Static 2-bit E8P Hybrid (`wild`) | 4K–8K Dense | `0.0150 – 0.0166` | `1.016×` | `0.0801` | `96.9%` | — | `99.88%` | `0.15%` |

### 3. Full `4K → 1,048,064` (1M) Context Scaling Curve

Live 64-token decode sweep (`nemochonk.exe bench-ctx`) comparing our three 1M KV stack iterations (`v1 → v2 → v3` final):

| Context | v1 Baseline | v2 (`>256K FP8-K`) | **v3 Final (`+16-tok Coarse + QD=12`)** | Gain (v1 → v3) | Mix/DSA (`ms/tok`) | VRAM (`GB`) | KV RAM / Swap (`MB`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **4K** | 30.85 | 29.47 | **28.23 tok/s** | — | 0.43 | 15.25 | `0 / 0` |
| **8K** | 23.12 | 30.02 | **28.95 tok/s** | +25% | 0.35 | 15.25 | `0 / 0` |
| **32K** | 25.06 | 23.35 | **18.95 tok/s** | *(MTP var.)* | 6.98 | 15.30 | `84 / 0` |
| **128K** | 17.77 | 18.53 | **20.38 tok/s** | +15% | 9.39 | 15.51 | `577 / 0` |
| **256K** | 12.65 | 17.14 | **16.14 tok/s** | +28% | 18.47 | 15.52 | `1,234 / 0` |
| **384K** | 11.95 | 14.43 | **14.49 tok/s** | +21% | 36.00 | 15.55 | `1,565 / 0` |
| **512K** | 4.51 | 7.84 | **10.59 tok/s** | **2.35×** | 48.68 | 15.58 | `1,800 / 309` |
| **768K** | 2.08 | 3.96 | **9.25 tok/s** | **4.45×** | 56.07 | 15.62 | `1,800 / 1,397` |
| **1M (1,048,064)** | **0.89** | **2.45** | **6.94 tok/s** | **7.80×** | **81.28** *(was 1,067)* | **15.62** | `1,800 / 2,483` |

### 4. Tuning Presets (Speed vs. Drift Trade-Off)

| Preset | CLI Flag / `/ui` Mode | Speed (4K–8K / Warmed) | `KL_mean` (4-Domain Avg) |
|---|---|---:|---:|
| **Balanced Default** *(Async `2D-Abs8 r=0.45` + `RS-LRFU` + `PSR protect-4`)* | *(default)* | **`37.6 – 43.3 tok/s`** | `0.0097` (`97.4%` Top-1) |
| **Max Speed** *(Async `Q2 r=0.50` + `PSR protect-2` + Eager FP8-K)* | `--evict-w2-mode q2 --evict-q3-ratio 0.50` | **`43.5 – 50.0 tok/s`** | `0.0150` (`96.6%` Top-1) |
| **Q3 Fidelity** *(Async `Q3-LM r=0.45` + `RS-LRFU` + `PSR protect-4`)* | `--evict-w2-mode q3` | `32 – 38 tok/s` | `0.0086` (`96.1%` Top-1) |
| **Ultra-Fidelity** *(Pure 4-bit VRAM, zero eviction quant)* | `--evict-q3-ratio 0` | `25 – 27 tok/s` | **`0.0030`** (`97.7%` Top-1) |
| **Bit-Exact Routing** *(Pure 4-bit, no tail substitution)* | `--evict-q3-ratio 0 --no-psr` | `16.4 – 17.4 tok/s` | **`0.0006`** (`100.0%` Top-1) |

---

## Runtime Control Vectors (On-Demand Steering)

`nemochonk-rs` supports zero-repack, CUDA-Graph-safe runtime steering vectors in both **`.gguf`** (standard community refusal/abliteration/GLP v3 vectors) and **`.safetensors`** formats — supporting both symmetric rank-`R` projection (`project`) and additive steering (`add`). See **[docs/control_vectors.md](docs/control_vectors.md)** for full details and format specs.

- **Drop your vectors in `vectors/`** (not redistributed here — download community Mistral 5 Nano vectors or pack your own with `scripts/build_control_vector.py`).
- **Load at startup:**
  ```powershell
  .\scripts\start_opencode_server.ps1 -ControlVector vectors\my_vector.gguf -ControlVectorScale 1.0
  ```
- **Dial live mid-session with zero restart (`scale = 0.0` bypasses completely):**
  ```powershell
  curl -X POST http://127.0.0.1:8080/v1/control-vector -H "Content-Type: application/json" -d '{"scale": 1.0}'
  ```
- **Per-request override:** Pass `"control_vector_scale": 0.0` (or `1.5`, etc.) in any `/v1/chat/completions` JSON payload.

---

## Research Paper Included (`paper/`)

**[Fermi-Dirac Occupancy Calibration for Cross-Layer Mixture-of-Experts Prefetching (PDF)](paper/main.pdf)** · [Markdown](paper/fermi_dirac_moe_prefetch.md) · [LaTeX](paper/main.tex) · [BibTeX](paper/references.bib)

Evaluated on **20,832 held-out decode routing events** from Mistral 5 Nano (`L=28, N=512, K=10`) plus 1-layer lookahead traces:
- Shows Top-$K$ expert inclusion obeys **Pauli exclusion** ($n_i \in \{0,1\}, \sum_i n_i = K$), making **Fermi-Dirac statistics** — not scaled softmax — the canonical probability calibration law for global cross-layer I/O budgeting.
- $O(N)$ Grand-Canonical solver matches exact $O(NK)$ Canonical $Z_{10}$ DP marginals to **`mean |Δp| = 2.0–2.5 × 10⁻⁴`** across 7,168 exact evaluations (`<5 µs` online).
- Cuts Bernoulli cross-entropy by **`-1.76` to `-3.21 nats`** on temporal/EMA (`-20%` to `-54%` ECE) and **`-7.0 nats`** on 1-layer lookahead, boosts tight-budget (`B=70`) cross-layer recall by **`+34–37%` relative**, and lowers exact-routing NVMe stall by **`30–42%`** with zero head-of-line blocking.

Reproduce the paper HTML preview directly from the checked-in results JSON:
```powershell
python scripts/render_paper_pdf.py
```

---

## Quick Start

### 1. Prerequisites
- **GPU:** NVIDIA Blackwell (SM 12.0, e.g., RTX 5060 Ti 16 GB / RTX 5070+ — kernels target `sm_120a` via NVRTC). For 12 GB / 32 GB RAM sizing or AMD/Vulkan porting notes, see **[docs/hardware_guide.md](docs/hardware_guide.md)**.
- **Toolchain (Windows):** Rust (`cargo`), Visual Studio 2022 Build Tools (`x64`), CUDA Driver + NVRTC, `nvCOMP`, Python 3.10+ (for model packing). Full instructions in **[docs/building_and_setup.md](docs/building_and_setup.md)**.

### 2. Build `nemochonk-rs`
```powershell
# Inside a VS 2022 x64 Native Tools Command Prompt (or after vcvars64.bat):
cd nemochonk-rs
cargo build --release
```

### 3. Pack `NemoChonk-Nano-95B-A7B-Preview` from Hugging Face
```powershell
python scripts/pack_sweetspot_model.py --src <HF_NEMOCHONK_DIR> --dst model
python scripts/repack_experts_nvcomp_ans.py --model-dir model
```

### 4. Launch OpenCode Desktop + Local 1M-Context Server (or Auto-Load Tray)
Patches `%USERPROFILE%\.config\opencode\opencode.jsonc` and OpenCode Desktop's `%APPDATA%\ai.opencode.desktop\opencode.global.dat` (creating `.bak_*` backups first) and starts the OpenAI-compatible SSE endpoint on `http://127.0.0.1:8000` (with built-in control panel at **`http://127.0.0.1:8000/ui`**):

```powershell
# Direct console server:
.\scripts\start_opencode_server.ps1

# Or native Windows System Tray watchdog (auto-loads when OpenCode opens, flushes KV & unloads 3 min after closing):
.\scripts\start_tray.ps1                  # add -InstallStartup to launch automatically at Windows login
```

### 5. CLI Benchmarks & Direct Modes
```powershell
# 4-pass decode benchmark (default: Async Q3 r=0.45 + RS-LRFU-Bypass + MTP K=3)
.\nemochonk-rs\target\release\nemochonk.exe bench --tokens 128 --profile

# On-demand vision inference (0 MB idle VRAM; PNG/JPEG/WebP/BMP/GIF)
.\nemochonk-rs\target\release\nemochonk.exe generate --image screenshot.png --prompt "Explain the error in this screenshot."

# Full 4K -> 1M context scaling sweep
.\nemochonk-rs\target\release\nemochonk.exe bench-ctx --prompt-file prompt.txt --tokens 64

# Ultra-low-drift Pure 4-bit mode (KL ~0.0033 nats, zero Q3 quantization)
.\nemochonk-rs\target\release\nemochonk.exe serve --evict-q3-ratio 0 --rs-lrfu
```

---

## Documentation Map

| Document | What It Covers |
|---|---|
| **[Architecture & Engine Design](docs/architecture.md)** | 72-sublayer runtime, Split-Wave MoE, `RS-LRFU-Bypass`, async On-GPU `Q3-H32-g128` eviction quant, `E8` MTP `K=3`, and the 4-tier 1M `SplitZip-BF16 K → FP8 K` + 16-tok coarse DSA pre-filter |
| **[Building, Packing & OpenCode Setup](docs/building_and_setup.md)** | Windows/CUDA/nvCOMP build instructions, packing from Hugging Face safetensors, CLI flags, OpenAI SSE server, and one-command OpenCode Desktop integration |
| **[Benchmarks & Divergence Metrics](docs/benchmarks.md)** | Full 70-run 4K/8K sweep, 48-run Q3 + Layer-Major verification, KL / PPL / `min_p` / SQNR tables, 13-format eviction quant microbenchmark, and `4K → 1M` (v1 → v2 → v3) scaling curves |
| **[Runtime Control Vectors (Steering)](docs/control_vectors.md)** | CUDA-Graph-safe activation steering (`.gguf` & `.safetensors`, `project` + `add`, live HTTP knob `POST /v1/control-vector`), packing script, and Mistral 5 vector licensing |
| **[Hardware Sizing & Porting Guide](docs/hardware_guide.md)** | 16 GB OCuLink vs 12 GB / 32 GB RAM desktop math (e.g., RX 6700 XT / RTX 4070), tuning knobs, and Vulkan/HIP porting roadmap |
| **[Fermi-Dirac Prefetch Paper (PDF)](paper/main.pdf)** | 4-page technical paper on Fermi-Dirac occupancy calibration for cross-layer MoE prefetching ([Markdown](paper/fermi_dirac_moe_prefetch.md) · [LaTeX](paper/main.tex)) |
| **[SM120 Kernel Blueprint](KERNEL_OPTIMIZATION_GUIDE.md)** | Low-level Blackwell SM120a kernel roofline & memory layout notes |
| **[Initial Research Log](mistral5_nano_experiments.md)** | Early exploratory experiments, tensor inventory, and Fermi-Dirac prefetch hypotheses |

---

## Repository Structure

```text
nemochonk-sweetspot/
├── nemochonk-rs/            # Primary Rust + Blackwell SM120 CUDA runtime (6,160+ LOC CUDA)
│   ├── kernels/             # sm120_kernels.cu (MXFP8/MXFP4/Q3/2D-Abs8/Q2/TC16/GDP/MQA/DSA/Coarse/Steer/Vision)
│   └── src/                 # model.rs, vision.rs, expert_cache.rs, kv_cache.rs, kv_backup.rs, server.rs, dashboard.html, bin/nemochonk_tray.rs...
├── scripts/                 # Model packers, OpenCode launchers, control vector packer, eval & paper renderers
├── docs/                    # Architecture, setup, full benchmarks, control vectors, hardware guide
├── paper/                   # Fermi-Dirac MoE prefetching technical paper (main.pdf, main.tex, references.bib)
├── vectors/                 # Drop-in folder for local .gguf / .safetensors control vectors (+ Mistral 5 license)
├── results/                 # Sweep & paper calibration JSONs (including fermi_dirac_paper_results.json)
├── engine/ & run.py         # Legacy Python/Triton proof-of-concept prototype (historical reference)
├── LICENSE                  # MIT + NO CLAUDE License (MITNC-1.0)
└── README.md
```

---

## Licensing

- **Engine, CUDA Kernels, Scripts, Paper & Documentation:** Licensed under the **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)** (`LicenseRef-MITNC-1.0`).
- **Model Weights & Derived Control Vectors (`vectors/`):** Any artifacts derived from `mistralai/NemoChonk-Nano-95B-A7B-Preview` (such as `.gguf` or `.safetensors` runtime control vectors) are governed separately by the **Mistral 5 Ecosystem Open-Weight License** (`Copyright (c) 2026 - Mistral`) — see **[vectors/LICENSE-MISTRAL5.md](vectors/LICENSE-MISTRAL5.md)**.
