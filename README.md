# NemoChonk-SweetSpot (`nemochonk-rs`)

Native Rust + Blackwell SM120 CUDA inference engine, compression suite, and runtime steering toolkit for **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)** — running a **95.2B-parameter, 1M-context Sparse MoE model** at **`37–44 tok/s` (Balanced, up to `70.4 tok/s` @ `64K` & `53.3 tok/s` @ `256K`) and `45–53 tok/s` (Max Speed)** with **`389–528 tok/s` cold long prefill (`490 tok/s` @ `65K` Max Speed)** on a single **16 GB consumer GPU over OCuLink (PCIe 4.0 x4)** with **16 GB host RAM** and a **1 TB NVMe SSD**.

> **Reference Rig:** RTX 5060 Ti 16 GB (SM 12.0, OCuLink PCIe 4.0 x4) · Ryzen 5 PRO 6650H (6C/12T AVX2) · 16 GB DDR5 RAM · WD SN740 1 TB NVMe (Windows 11 WDDM).

### Headline Verified Results

| Metric | Measured Result | Notes |
|---|---:|---|
| **Balanced Decode (`2D-Abs8 r=0.45`, `k=10`)** | **`37.2 – 44.4 tok/s`** | **`37.2 tok/s`** 4K multi-turn (`44.4` Turn 2 w/ 1-Fork Tree) · **`70.4 tok/s`** @ 64K · **`53.3 tok/s`** @ 256K |
| **Max Speed Decode (`Q2 r=0.70`, `k=9`, `dsa=1024`)** | **`44.8 – 53.3 tok/s`** | `4,655` VRAM slots · **`44.8 tok/s`** 4K multi-turn (`+30%` vs Balanced) · **`53.3 tok/s`** Turn 2 (`96.1%` VRAM hit) |
| **Cold Long Prefill (`6.8K` / `65.5K`)** | **`389 – 528 tok/s`** | `12.8–14.0 s` @ 6.8K (`483–528 tok/s`) · `168.5 s` @ 65.5K Balanced (`388.6 tok/s`, W=32K DMA) · **`133.7 s` @ 65.5K Max Speed (`489.8 tok/s`)** |
| **Short Warm Prefill / Turn 2+ TTFT** | **`57 – 121 tok/s`** | `0.07 s` @ 9 tok · `1.18 – 1.25 s` @ 71 tok warm · `1.35 s` @ 18K cached delta (`27.7 MB` GDP) |
| **Long-Context Decode (`64K → 512K → 1M`)** | **`70.4 → 53.3 → 29.3 tok/s`** | `70.4 tok/s` @ 64K · `59.3` @ 128K · **`53.3` @ 256K** (`0 MB` swap) · **`29.3` @ 512K** · `12.8` @ 1M |
| **VRAM Ceiling (4K → 1M)** | **`16.04 – 16.48 GB`** flat | Lazy `38.5 MB` GPU Sparse-KV Delta Cache (`0 MB` ≤ 16K); never exceeds 16.65 GB budget |
| **Fidelity vs Pure 4-bit Exact** | **`KL = 0.0089 – 0.0109 nats`** | Balanced (`2D-Abs8`): **`100.0%` Top-5** · **`99.93%` `min_p` kept** (`0.0268–0.0289` in Max Speed `k=9`, `99–100%` Top-5) |
| **Total Disk Footprint** | **`41.93 GiB`** | `35.65 GiB` GPU-rANS MXFP4 + `3.94 GiB` MXFP8 + `1.00 GiB` MTP + `1.30 GiB` vision |

---

## Key Innovations

1. **4 KB-Aligned Lossless GPU-rANS MXFP4 Streaming (`main_experts_ans.bin`, `35.65 GiB`):** Cold experts stream directly from NVMe over OCuLink PCIe 4.0 x4 and unpack on-GPU via `nvCOMP` ANS (`~1.05–1.10×` lossless ratio on MXFP4).
2. **Async On-GPU Sub-Q3 Eviction Quantization (`2D-Abs8` Default, `Q2` Max Speed, `Q3` Fidelity — `0 GB` extra SSD):** Evicted hot 4-bit experts are asynchronously Hadamard-32 quantized on `transfer_stream` using **2D-Abs8 (`2.16 MiB/slot`, `12.37 dB` W2, `76 µs`)**, **Bit-Planar Q2 (`1.97 MiB/slot`, `65 µs`)**, or **Q3-LM (`2.34 MiB/slot`, `14.68 dB`)** with exact least-squares group scales, expanding VRAM to **`~3,950 – 4,270+` total slots** with `0` extra SSD and `0` upgrade reads.
3. **Full-Duplex Exclusive Warm-Victim Dynamic RAM Cache + Direct CPU AVX2 Execution (`--ram-min-gb 2.0 --ram-headroom-gb 2.0`):** Victims evicted from the warm VRAM slab stream out over full-duplex D2H (max 1 in-flight, zero stall) into an exclusive host RAM pool (`884` `2D-Abs8` / `968` `Q2` slots guaranteed floor, dynamically expanding into idle OS RAM and trimming back via Win32 `VirtualFree` whenever free RAM dips below `2.0 GB`). During decode, RAM-resident warm hits execute **directly on host CPU cores (`cpu_warm.rs`, AVX2+FMA+Rayon, `66.7–67.0 dB` GPU parity)** hidden inside the GPU's `ver_body` mixer window — eliminating OCuLink H2D expert transfers & warm VRAM evictions (**`+10.1%`** live decode, **`-52.6%`** Turn-2 stall, **`-34%`** NVMe misses, lower KLD `0.0110 → 0.0100`, higher Top-1 `+1.05%`!).
4. **Blackwell SM 12.0 Zero-SMEM / Warp-Split / Tensor-Core Kernels (`6,500+ LOC CUDA`):**
   - **Zero-SMEM `PRMT` Q3 W1** (`__byte_perm` hardware lookup, `212.5 GB/s` at `M=4`) + **32-lane warp-register `SHFL.IDX` signed LUT** for `2D-Abs8` + **Warp-Split `(24, U, 1)` Sparse W2** (`2.41–2.97 µs/exp` at `M=4`, `1.63×` faster).
   - **Default Lossless `E3FLIP-7B` + `Delta-E8M0` Trunk & `lm_head` Compression (`0.0000` KLD, `-437 MB` VRAM → `+155` Extra MoE Slots):** Drops the `98.8%`-constant FP8 bit 6 (`e3`) into a fixed-stride 7-bit SWAR stream + `~1.2%` sparse flip list + 2b/4b `Delta-E8M0` scales, paired with zero-sync L1-`X16` split `m1`/`m4` kernels (peaking **`453.5 GB/s`** raw-eq on `lm_head_full`) and `12.6 MB` L2-hot strip decompress → `TC32` prefill (`0 B` extra scratch) — cutting Turn-2 NVMe stall `-20%` and pushing live `code_4k` decode `31.14 → 33.05 tok/s` (`+6.1%`, `4,043` VRAM slots).
   - **SM120 Tensor-Core Tiled Lightning Indexer (`dsa_score_fp8_tiled_sm120` & `dsa_score_fp8_blocks_sm120`):** Hardware `cvt.rn.f16x2.e4m3x2` + `mma.sync.m16n8k16` cuts exact `64K` DSA indexing **`15.0×` in decode (`202.4 → 13.5 µs`)** and **`22.2×` in prefill (`806.7 → 36.3 µs`)** (`max_abs_err = 3.05e-5`).
   - **FlashDecoding Split-K=4 Sparse MQA (`mqa_attn_sparse_fp8v_splitk_sm120`):** Saturates 32 SMs during decode (`394.1 → 103.7 µs`, **`3.80×` faster**, `85.4 dB` SQNR).
   - **Fused Cold-Start Large-Window Prefill (`W = 16K–32K` Direct-Pinned DMA) + `TC16` Tensor-Core MoE + `mb=16` Block-Union DSA:** Fuses `Pass 3(L) + Pass 1(L+1)` (`2.17×` fewer stream transfers) and stages `16K–32K` cold-start streams in direct-pinned Host DMA memory (`2` NVMe sweeps instead of `8–16` at `65K`), pushing cold `65.5K` prefill from `235.0 s → 168.5 s` (`388.6 tok/s`, Balanced) and **`133.7 s` (`489.8 tok/s`, Max Speed)**!
5. **Two-Tier Multi-Scale `RS-LRFU-Bypass` Cache Policy (`tau=24` / `24+96`, `1.08×` Hysteresis):** Fast `tau=24` admission for hot 4-bit slots paired with blended `24+96` retention for warm `2D8/Q2/RAM` tiers cuts GPU eviction churn `>2×` and `KL_p95` (`0.0457 → 0.0346`) while protecting deep semantic experts (`L39/L52`) from lexical misses (`L5–L14`).
6. **4-Tier 1M (`1,048,576`) Context KV Stack + Persistent GPU Sparse-KV Delta Cache:**
   - **0 – 16K (Hot GPU, `98 MB` flat):** Exact `BF16 K` + native `FP8(g32) V`.
   - **16K – 256K (Cold RAM + Lazy `6,144`-Slot GPU Delta Cache, `0 MB` swap):** Lossless `SplitZip-BF16 K` (`1.326×`, bit-exact) + `FP8(g32) V`, backed by a **`38.5 MB` lazy CLOCK-LRU GPU Delta Cache** (`0 MB` ≤ 16K) that cuts SplitZip unpack + OCuLink H2D by `46–66%` (decode) and `56–82%` (prefill), halving `Mix/DSA` across `32K–256K` (`53.3 tok/s` @ `256K`, `70.4 tok/s` @ `64K`!).
   - **> 256K – 1M (Overflow + NVMe Swap):** Auto-demotes `K` to `FP8(g32)` (`>30 dB` SQNR), enables a **16-token INT8 `[k_min, k_max]` coarse block-max DSA pre-filter** (`23×` less PCIe, `0` upper-bound violations, `#1` needle rank, `98.4%` top-64 recall) with Tensor-Core Stage-2 scoring, and streams cold `544 B/tok` slots over `QD=12` parallel NVMe handles.
7. **E8-Quantized MTP (`K=3`, `V=65,536` Shortlist) + Zero-Cost 1-Fork 2nd-Rank Tree Speculation + CUDA Graphs:** Lightweight `1.00 GiB` MTP draft head verifies `[last, d1_a, (d2_a), d1_b]` inside captured CUDA Graphs — automatically forking the **already-computed 2nd-rank token `id2`** (`0` extra MTP calls, register-only GDP state fork, `<5 µs` MQA commit) on split-confidence tokens (`25–40%` rescue rate, **`+13.7%` lossless real-world decode speedup**, `0.0000` KLD). Also features **3-token / 65 ms SSE delta coalescing** (`0 ms` TTFT) for smooth `~10–15 FPS` OpenCode streaming.
8. **CUDA-Graph-Safe Runtime Control Vectors (`.gguf` & `.safetensors`) with Cosine Diode Gate:** Supports rank-`R` symmetric projection (`project`, GLP v3 spec — 1D `[3072]` & native 2D `[3072, R]`/`[R, 3072]` GGUF, `glp.indexing=physical_blocks`, scale-invariant **Cosine Diode Gate `d_tau`** leaving benign tokens bit-exact, unsteered L+1/L+2 lookahead routers) and additive steering (`add`) with live HTTP knobs (`scale`, `threshold`) and `LoopGuard`/PI-coupled muting.
9. **Unified $S^{767}$ Spherical Water-Filling Dynamic-$k$ + PI-Frozen Online Barostat + `LoopGuard`:** Replaces fixed-$k$ over-fetching with zero-transcendental $S^{767}$ angular-variance water-filling ($w_L p_i^2 k_{\text{IPR}}(x) \ge \lambda_t$, `~2 ns/layer`, automatic `exp_norm^0.35` inverted sensitivity) locked to $\langle k \rangle = 8.8$ across Code/Math/Multilingual/CJK (`0.05` spread) — matching Fixed `k=10` KL (`0.0095`, CJK `0.0094`, `96.62%` Top-1, `100%` Top-5) at **`40.1 tok/s`** (`+2.3 tok/s` faster, **`-32.6%` lower KL / `-52%` on CJK** vs Static `k=9`) — paired with a 512-bit POPCNT **Jaccard PI Dampener** + **O(1) `LoopGuard`** that eliminates 1M-context cache-substitution loops.
10. **On-Demand Streaming Vision Encoder (`vision_mxfp8.zstpack`, `0 MB` Idle VRAM):** Streams all 30 Pixtral ViT layers + `Mistral3PatchMerger` + `vision_language_adapter` one layer at a time through a reusable `~56 MB` GPU buffer overlapped with Rayon Zstd decompression (`~1.49 s` for `672×448` / `384` tokens), then frees 100% of vision VRAM before LLM prefill. Supports OpenAI multimodal `image_url` (`data:image/...;base64,...` & local paths), OpenCode Desktop image attachments, multi-turn image KV prefix reuse, and CLI `--image`.
11. **Native Windows Tray Watchdog, OCuLink GPU-Loss Auto-Recovery, Live `/ui` Policy Control & Multi-Slot NVMe KV Stash (`nemochonk-tray.exe`):** Pure-Win32 `~420 KB` tray utility watches target apps (e.g. OpenCode Desktop / CLI), auto-loads `nemochonk.exe serve` on demand, and after a 3-minute grace cooldown flushes dirty KV+GDP sessions to `.kv_backups/*.nckv` and unloads to free all 16 GB VRAM. On sticky CUDA/OCuLink drops (`700/702/719/999`), `nemochonk.exe` immediately signals HTTP `503 gpu_lost` and self-exits instead of hanging as a zombie, while the tray switches to a red recovery icon and auto-respawns + revives the last KV backup once the eGPU returns. Includes a built-in **`/ui` web control panel** + `GET/POST /v1/policy` and a **6-slot Zstd-compressed NVMe KV+GDP+MTP stash**.
12. **Three Included Research Papers (`paper/`):** Covers Fermi-Dirac occupancy calibration (`main.pdf`), Dynamic On-GPU Eviction Requantization (`eviction_requant.pdf`), and $S^{767}$ Spherical Water-Filling Dynamic-$k$ + PI-Frozen Barostat (`spherical_dynamic_k.pdf`).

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

Live decode sweep (`nemochonk.exe bench-ctx`) comparing our v1–v3 1M stack against the **current v4/v5 SM120 Tensor-Core DSA + Split-K=4 + GPU Delta Cache** engine:

| Context | v1 Baseline | v3 (`Coarse + QD=12`) | **v4/v5 Current (`+TC-DSA + SplitK + DeltaCache`)** | Mix/DSA (`ms/tok`, v3 → Now) | VRAM (`GB`) | KV RAM / Swap (`MB`) |
|---:|---:|---:|---:|---:|---:|---:|
| **8K** | 23.12 | 28.95 | **`44.8 – 56.1 tok/s`** | `0.35 → 0.12` | 16.04 | `0 / 0` |
| **32K** | 25.06 | 18.95 | **`54.09 tok/s`** | `6.98 → 2.48` (**2.8×**) | 16.14 | `84 / 0` |
| **64K** | 16.26 | 16.26 | **`70.42 tok/s`** | `9.06 → 2.80` (**3.2×**) | 16.22 | `248 / 0` |
| **128K** | 17.77 | 20.38 | **`59.31 tok/s`** | `9.39 → 3.63` (**2.6×**) | 16.36 | `577 / 0` |
| **256K** | 12.65 | 16.14 | **`53.25 tok/s`** | `18.47 → 5.22` (**3.5×**) | 16.37 | `1,234 / 0` |
| **384K** | 11.95 | 14.49 | **`27.23 tok/s`** | `36.00 → 19.15` (**1.9×**) | 16.41 | `1,565 / 0` |
| **512K** | 4.51 | 10.59 | **`29.31 tok/s`** | `48.68 → 21.27` (**2.3×**) | 16.45 | `1,800 / 309` |
| **1M (1,048,064)** | **0.89** | **6.94** | **`12.75 tok/s`** (`14.3×` vs v1) | `81.28 → 50.93` | **16.48** | `1,800 / 2,483` |

### 4. Tuning Presets (Speed vs. Drift Trade-Off)

| Preset | CLI Flag / `/ui` Mode | 4K Multi-Turn / 65K Cold Prefill | `KL_mean` (Code / 65K) |
|---|---|---:|---:|
| **Balanced Default** *(`2D-Abs8 r=0.45`, `k=10`, `dsa=2048` + 1-Fork Tree)* | *(default)* | **`37.2 – 44.4 tok/s`** · **`389 tok/s`** (`168.5 s` @ 65K) | `0.0089 – 0.0109` (`100%` Top-5) |
| **Max Speed** *(`Q2 r=0.70` `4,655` sl, `k=9`, `dsa=1024`, Eager FP8-K)* | `--evict-w2-mode q2 --evict-q3-ratio 0.70 --moe-active-k 9 --dsa-topk 1024` | **`44.8 – 53.3 tok/s`** · **`490 tok/s`** (`133.7 s` @ 65K) | `0.0268 – 0.0289` (`99–100%` Top-5) |
| **Q3 Fidelity** *(`Q3-LM r=0.45`, `k=10`, `dsa=2048`)* | `--evict-w2-mode q3` | `32 – 38 tok/s` | `0.0086` (`100%` Top-5) |
| **Ultra-Fidelity** *(Pure 4-bit VRAM, zero eviction quant)* | `--evict-q3-ratio 0` | `25 – 27 tok/s` | **`0.0030`** (`100%` Top-5) |
| **Bit-Exact Routing** *(Pure 4-bit, no tail substitution)* | `--evict-q3-ratio 0 --no-psr` | `16.4 – 21.1 tok/s` | **`0.0006`** (`100%` Top-1) |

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

## Research Papers Included (`paper/`)

1. **[Fermi-Dirac Occupancy Calibration for Cross-Layer Mixture-of-Experts Prefetching (PDF)](paper/main.pdf)** · [Markdown](paper/fermi_dirac_moe_prefetch.md) · [LaTeX](paper/main.tex) · [BibTeX](paper/references.bib)
   - Evaluated on **20,832 held-out decode routing events** from Mistral 5 Nano (`L=28, N=512, K=10`) plus 1-layer lookahead traces: derives the Fermi-Dirac Pauli-exclusion calibration law, matches exact $O(NK)$ Canonical $Z_{10}$ DP to **`2.0–2.5 × 10⁻⁴`** in $O(N)$ (`<5 µs`), cuts BCE by `-1.76` to `-7.0` nats, and lowers exact-routing NVMe stall by **`30–42%`**.
2. **[Dynamic On-GPU Eviction Requantization for Consumer-GPU Offloaded Mixture-of-Experts Inference (PDF)](paper/eviction_requant.pdf)** · [LaTeX](paper/eviction_requant.tex) · [HTML Preview](paper/eviction_requant.html)
   - Diagnoses why static dual-file 4b/2b MoE caches fail (`50.3–52.9%` tail-to-core rank inversion, `849–940` wasted SSD upgrade reads, `6.27% → 0.88%` inclusive RAM collapse) and introduces zero-calibration warp-register `FWHT-32` + asymmetric `2D-Abs8` (`2.16 MiB`, `76 µs`, `12.37 dB`) / `Q2` (`1.97 MiB`, `65 µs`) on-GPU eviction requantization + exclusive dynamic RAM — matching `49.9 GB` `UD-Q3_K_XL` fidelity (`KL = 0.0097`) inside `16+16 GB` at `37–53 tok/s` (`0.7K → 361.5K` field logs).
3. **[Spherical Rate-Distortion Water-Filling, Anderson Localization IPR, and PI-Damped Barostat Control for Dynamic-$k$ MoE Inference (PDF)](paper/spherical_dynamic_k.pdf)** · [LaTeX](paper/spherical_dynamic_k.tex) · [HTML Preview](paper/spherical_dynamic_k.html) · [Results JSON](results/spherical_dynamic_k_results.json)
   - Extends Paper #1 from canonical fixed-$k$ prefetching to grand-canonical dynamic-$k$ routing: exposes NemoChonk's isotropic $O(768)$ bottleneck + `2.5×` `L45` gain jump (`scripts/probe_physics_768.py`) and **inverted** 28-layer KL sensitivity (`L16 = 0.75× → L45 = 1.32× → L66 = 1.44×`), derives unified $S^{767}$ spherical water-filling ($w_L p_i^2 k_{\text{IPR}}(x) \ge \lambda_t$) + PI-frozen online dual-ascent barostat (`k = 8.79 ± 0.025`, `KL = 0.0095`, CJK `0.0094`, `Top-1 = 96.62%`, `40.1 tok/s` — beating Fixed `k=10`, Static `k=9`, Pure IPR, and OXIL/HYPREX early-layer pinning), and validates Jaccard PI loop damping + `LoopGuard` across 100+ RTX 5060 Ti runs.

Reproduce the paper previews & PDFs directly from the checked-in results JSON:
```powershell
python scripts/render_paper_pdf.py
python scripts/render_spherical_dynamic_k_paper.py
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
