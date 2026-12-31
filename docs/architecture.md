# Engine Architecture (`nemochonk-rs`)

← Back to [README](../README.md) · See also: [Benchmarks](benchmarks.md) · [Building & Setup](building_and_setup.md) · [Control Vectors](control_vectors.md) · [SM120 Kernel Blueprint](../KERNEL_OPTIMIZATION_GUIDE.md)

`nemochonk-rs` is a zero-framework Rust + CUDA Driver API (`nvcuda.dll` + NVRTC `sm_120a`) inference engine purpose-built for **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)** under tight consumer VRAM (`16 GB`), host RAM (`16 GB`), and PCIe 4.0 x4 (`OCuLink`) constraints.

---

## 1. Model Topology & 3-Stream Wide Residual

NemoChonk-Nano-95B consists of **72 sublayers** organized into **44 physical blocks** (`dim = 3072`, `vocab = 262,144`):
- **32 × Gated DeltaProduct (GDP)** recurrent linear-attention mixers (constant `~27.7 MB` recurrent state across any context length!)
- **8 × Sparse MQA** full-attention mixers (`16` query heads, `1` KV head, `head_dim = 256`, Native DSA Lightning Indexer `topk = 2048`)
- **4 × Dense FFNs** + **28 × Shortcut LatentMoE** layers (`512` routed experts, `top-10` active + `1` shared expert; latent dim `768`, hidden dim `4096`, `clamped_relu2`)
- **1 × MTP Speculative Drafter (`mtp_layers.0`, `K = 3`)**: NoPE MQA + `512` E8-4bit experts resident in host RAM (`~1.0 GB`, AVX2 sparse-ReLU² GEMV).

All sublayers communicate via a **3-stream FP32 Wide Residual** (`[T, 3, 3072]`). Because Shortcut-MoE reads its router input *before* the block's mixer runs, the router fires immediately at block entry — giving the entire GDP/MQA mixer + shared expert execution window to overlap async NVMe reads and GPU rANS decompression!

---

## 2. Tiered MoE Expert Cache, Sub-Q3 Eviction & Exclusive Dynamic RAM

On a 16 GB GPU (`~15.25 GB` active, `~10.86 GB` expert budget), static 2-bit dual-file caches (`main_experts_e8p.bin`, `22.7 GB`) suffer from severe rank instability (`50.3–52.9%` of tail experts later jump into top-3 core ranks) and 1.5× SSD upgrade-read storms. Instead, `nemochonk-rs` uses a **single-file 4-bit MX4A store** with a **3-tier dynamic hierarchy + full-duplex warm-victim RAM cache**:

```mermaid
flowchart TD
    Miss["VRAM Miss (layer, eid)"] --> Lookup{"In Exclusive Warm RAM<br/>(884-968+ slots,<br/>2GB floor / 2GB headroom)?"}
    Lookup -- Yes --> WarmH2D["Direct H2D Warm Restore<br/>(No NVMe read, no re-quant!)"] --> VQ
    Lookup -- No --> NVMe["Win32 Unbuffered Direct NVMe<br/>4KB-aligned 2.67 MB MX4A read"] --> H2D["Async H2D -> nvCOMP GPU-rANS<br/>(~0.03 ms decompress on GPU)"]
    H2D --> Gate{"RS-LRFU Score ><br/>1.08x Min(Hot 4-bit Slab)?"}
    Gate -- Yes --> Admit["Admit into Hot 4b MXFP4 Slab (~1,850 slots)"]
    Admit --> Evict["Evict 4b Victim v -> transfer_stream<br/>FWHT-32 + 2D-Abs8 / Q2 / Q3 (65-76 us)"]
    Evict --> VQ["Warm Sub-Q3 VRAM Slab<br/>(~2,100-2,400 slots, 0 GB extra SSD)"]
    VQ -->|Full-Duplex D2H<br/>max 1 in-flight| RamEv["Exclusive Warm Victim RAM<br/>(Dynamic VirtualFree trim)"]
    Gate -- No --> Bypass["32-slot Transient 4b Bypass Ring<br/>(Never evicts hot coding experts!)"]
```

### Key Mechanisms (`expert_cache.rs` + `sm120_kernels.cu`)
1. **Two-Tier Multi-Scale `RS-LRFU-Bypass` (`tau=24` / `24+96`, `1.08×` Hysteresis):** Tracks an exact `14,336`-entry `(fast_f32, slow_f32, last_clock_u32)` table in CPU L2, refreshed for free using the router's top-16 shadow ranks (`10..15`). Fast `tau=24` admission gates hot 4-bit slots while blended `24+96` scoring governs warm `2D8/Q2/RAM` retention (cutting GPU eviction churn `>2×` and `KL_p95` `0.0457 → 0.0346`). Cold one-hit misses (especially from high-entropy lexical layers `L5/L7/L14`) route through a **32-slot transient bypass ring** instead of evicting ultra-hot mid/late semantic experts (`L39/L52`).
2. **Async On-GPU Sub-Q3 Eviction Quantization (`2D-Abs8`, `Q2`, `Q3`) + Zero-SMEM / Warp-Split Kernels:**
   - When a 4-bit expert is evicted from the MXFP4 slab, `transfer_stream` asynchronously quantizes it via a warp-per-row FWHT-32 pipeline (`25,344 → 1,792` blocks, zero smem/sync, hardware `cvt.rn.f16x2.e2m1x2`, coalesced SOA stores) with exact per-group least-squares scale `s_opt = <h,q>/<q,q>`:
     - **`2D-Abs8` (Default, `2.16 MiB/slot`, `76.0 µs`):** Q3 W1 + 2D 8-centroid abs-codebook W2 (`12.37 dB` W2 SQNR) using full-warp 2× SIMD search + `REDUX.SYNC.OR`, decoded via a **32-lane warp-register signed LUT** (1 `SHFL.IDX`) + contiguous 3-bit packing (`2.97 µs/exp` at `M=4`).
     - **`Q2` (Max Speed, `1.97 MiB/slot`, `64.7 µs`):** Q3 W1 + zero-shuffle bit-planar 2-bit W2 (`2.41 µs/exp` at `M=4`), fitting `4,257+` total VRAM slots.
     - **`Q3` (Fidelity, `2.34 MiB/slot`, `14.68 dB`):** Full 3-bit Lloyd-Max W1+W2 (`2.92 µs/exp` W2 at `M=4`).
   - **Zero-SMEM `PRMT` Q3 W1 (`q3_verify_w1_sm120`, `q3_prefill_w1_tc16_sm120`):** Replaces shared-memory LUTs with SM 12.0 hardware `__byte_perm` (`0x4E600CD8`, `0x403D3A33`) + coalesced SOA loads (`5.78 µs/exp`, `212.5 GB/s`).
   - **Warp-Split `(24, U, 1)` Sparse W2:** Splits active post-`clamped_relu2` neurons across 24 warps per expert, cutting `M=4` W2 execution by up to `1.63×`.
3. **Full-Duplex Exclusive Warm-Victim Dynamic RAM Cache + Direct CPU AVX2 Execution (`cpu_warm.rs`):**
   - Warm VRAM victims stream out over asynchronous D2H (`max 1 in-flight`, zero `compute_stream` stall) into an exclusive host RAM pool sized with a guaranteed floor (`--ram-min-gb 2.0`, `884` `2D-Abs8` / `968` `Q2` slots) plus dynamic expansion up to free OS RAM minus `--ram-headroom-gb 2.0`. Whenever system free RAM dips below headroom, surplus slots are trimmed and released back to Windows via `VirtualFree`.
   - **Direct CPU AVX2+FMA Execution (`--no-cpu-ram-experts` to disable, default ON):** Instead of shipping RAM-resident warm experts (`2.16 MiB`) back over OCuLink PCIe 4.0 x4 (`~370 µs`) and evicting another warm VRAM slot, `forward_verify` uses a 3-way split (`VRAM Wave-1` / `CPU-RAM` / `NVMe Wave-2`). RAM hits execute directly on host CPU cores (`_mm256_permutevar8x32_ps` Q3 W1 + sparse active-neuron `2D-Abs8`/`Q2`/`Q3` W2, `66.7–67.0 dB` GPU parity) overlapped inside the GPU's `ver_body` mixer window and copy only the `<=15.4 KB` `[t, 768]` FP32 delta directly into `ws.moe_acc` (**`+10.1%`** live decode, **`-52.6%`** Turn-2 stall, **`-34%`** NVMe misses, lower KLD `0.0110 → 0.0100`).
   - **2-Phase Split GDP Prefill Scan + Final-MoE `skip_tail`:** `gdp_prefill_prep_sm120` normalizes `q/k` in-place once per `(t, h)` with double-precision Taylor `exp` near 0, feeding `gdp_prefill_scan8_sm120` (`24×8 = 192` blocks, 2 rows/warp, 1 barrier/8 tok — bit-exact `0.000e0` parity); `skip_tail` skips routed Pass-2 experts on prefix tokens never read by LM Head or MTP KV.
   - **Default Lossless `E3FLIP-7B` + `Delta-E8M0` Trunk & `lm_head` Compression (`0.0000` KLD, `-437 MB` VRAM → `+155` Hot VRAM Slots):** Drops bit 6 (`e3`, which is `1` for `~98.8%` of normal FP8 E4M3FN trunk weights) into a single fixed-stride 7-bit SWAR stream + tiny `~1.2%` sparse `u16` flip list (auto-gated at `>= 5%` savings so outlier `shared_w2`/`dense.w2` layers stay Raw), paired with 2-bit/4-bit `Delta-E8M0` scale packing, zero-sync L1-`X16` split `m1`/`m4` decode kernels (`453.5 GB/s` raw-eq on `lm_head_full`), and `12.6 MB` L2-hot strip decompress → `TC32` prefill (reusing idle `ws.dsa_scores` for `0 B` extra scratch). Lifts live `code_4k` decode `31.14 → 33.05 tok/s` (`+6.1%`) and cuts Turn-2 NVMe stall `-20%` (`7.46 → 5.95 ms/tok`). Opt out via `--no-e3flip-trunk` / `--no-delta-e8m0`.
4. **Split-Wave Verify + Zero-Cost 1-Fork 2nd-Rank Tree Speculation + Lossless `V=65,536` MTP Shortlist:**
   - During MTP `K=3` verification (`t <= 4`; `K=4` / `M=5` supported opt-in), Wave-1 executes all VRAM-resident 4-bit & warm experts immediately while Wave-2 fetches missing experts in the background.
   - **Zero-Cost 1-Fork 2nd-Rank Tree Speculation (`0.0000` KLD):** `vocab_top2_stage1/2` emits `(id1, v1, id2, v2)` at `0.00 ms` extra cost. When `d_step == 0` is split-confidence (`margin < 1.5` greedy, or `p1 < 0.70 && p2 ≥ 0.20` sampling), `id2` is appended as a sibling branch `[last, d1_a, (d2_a), d1_b]` (`0` extra MTP calls!). All 32 GDP layers fork `state_s`/`conv_buf` from `t=0` purely in registers (`0` extra VRAM traffic), dense MQA and Tensor-Core DSA mask sibling keys cleanly, and a winning 2nd-rank branch commits in `<5 µs` via `mqa_kv_move_tok_sm120` (**`+13.7%`** live decode speedup, `25–40%` rescue rate, 100% bit-exact).
   - `pack_verify_meta` packs wave descriptors into a single H2D copy (`moe_launch` `1.46 → 0.63 ms/tok`, `2.3×`), while templated `f16x2` + 5 KB Shared-`X` `mxfp8_gemm_prefill_sm120` pushes `M=2..5` trunk GEMMs to `307–372 GB/s` (`58.3 dB` SQNR).
   - **Predictive Speculative Routing (`PSR`, `--e8p-psr-scale 0.85`) & Optional Tail Pruning (`--moe-active-k`):** Protects top-4 core router choices bit-exact while gently substituting tail ranks (`4..9`) within a confidence-modulated delta (`0.03–0.20`). In `Max Speed`, `--moe-active-k 9` + `Q2 r=0.70` (`4,655` slots) drops only the 10th weakest tail expert while keeping `~60%` MTP acceptance (`+30.1%` over Balanced).
5. **Fused Layer-Major Prefill + Direct-Pinned Cold-Start (`W = 16K–32K`) + `TC16` Tensor-Core MoE:**
   - Fuses `Pass 3(L)` (routed `up_proj` + `add_wide_write`) directly into `Pass 1(L+1)` (`Router + Mixer + Shared`), cutting stream transfers **`2.17×`**.
   - For `≤8K` prompts, streams remain 100% VRAM-resident (`483–528 tok/s` @ 6.8K). For uncached **Cold-Start prompts `>8K`** (e.g. `32K–128K` session takeover), streams automatically stage into **direct-pinned Host DMA buffers** (`W = 16K–32K`, `0` CPU `memcpy`, `0` per-chunk syncs, VRAM `ids/ws`) so `65.5K` completes in **2 NVMe sweeps** (`168.5 s` / `388.6 tok/s` Balanced, **`133.7 s` / `489.8 tok/s` Max Speed**, `-35%` evictions).
   - Active experts (`M ≤ 16` token tiles) run on **SM 12.0 Tensor Cores (`mma.sync.m16n8k16`)** paired with Warp-Split Sparse W2 (`6.33 µs/exp` MXFP4 / `9.28 µs/exp` `2D-Abs8`, **`4.0–4.2×`** vs `4 × M=4`).

---

## 3. Full 1M (`1,048,576`) Context Tiered KV & Coarse DSA Stack

Every MQA layer uses a **4-tier aging pipeline** (`kv_cache.rs` + `model.rs` + `sm120_kernels.cu`) that keeps VRAM usage completely flat (`15.85–16.34 / 16.65 GB`) from 4K to 1,048,576 tokens:

| Context Span | Key (`K`) Format | Value (`V`) Format | DSA `k_idx` Location & Scoring | Memory Tier |
|---|---|---|---|---|
| **0 – 16K** (`HOT_KV_TOKENS`) | **BF16** (bit-exact) | **FP8 E4M3 (g32)** | GPU VRAM (`9 MB` @ 16K, `INT4(g32)`); dense CUDA-graphed MQA | **GPU VRAM** (`98 MB` fixed ring) |
| **16K – 256K** | **SplitZip-BF16** (`1.326×` lossless) | **FP8 E4M3 (g32)** | GPU VRAM (`144 MB` @ 256K, `INT4(g32)`); `dsa_score_i4_tiled` + `Split-16` TopK | **Host RAM** (`~5.39 KB/tok`, `0 MB` swap!) |
| **256K – 528K** (`540,672` tok) | Auto-demoted **FP8 E4M3 (g32)** (`>30 dB` SQNR) | Auto-demoted **INT4(g32) V** (`>21 dB` SQNR, 16-B LUT → FP8) at 85% RAM watermark | **100% GPU VRAM** (`297 MB` @ 528K, **0 MB RAM overflow**, 1-Fork active!) | **Host RAM** (`≤1,800 MB`, **`0 MB` swap @ 512K!**) |
| **528K – 1M** | **FP8 E4M3 (g32)** | **FP8 E4M3 (g32)** (in swap) | Host RAM + **16-tok GPU INT8 `[k_min, k_max]` coarse boxes** (`dsa_score_i4_blocks`) | **NVMe Swap** (fixed `544 B/tok`, **12 independent OS handles**, 4KB coalescing, 32K LRU) |

### Why Each Piece Matters
- **SM120 Tensor-Core `INT4(g32)` Lightning Indexer (`dsa_score_i4_tiled_sm120` + `dsa_score_i4_blocks_sm120`):** Packs `k_idx` into `64 B` nibbles + `4 × FP16` scales (`72 B/tok`, `-45%` VRAM bandwidth vs FP8) so **528K tokens (`512K + 16K` gen headroom)** stay 100% resident in GPU VRAM (`297 MB`). Uses a zero-float `__byte_perm` + IEEE-754 FP16 magic-bias (`0x6400 | q - 0x6408`) unpacker into `mma.sync.m16n8k16` (`13.6 µs` @ 64K `T=4`, `25.1 dB` Score SQNR, `0.0099` 65K KLD).
- **Multi-SM `Split-16` `float4` Warp-Aggregated Top-K (`dsa_topk_zero/hist1/hist2/compact`):** Replaces the 4-block single-pass radix Top-K above `64K` with a 64-block lock-free `__match_any_sync` histogram + single-pass strict/tie compactor (`542.3 µs → 121.1 µs` @ 512K `T=4` = **`4.48×` faster**, 100% exact).
- **Persistent Native `FP8(g32)` GPU Sparse-KV Delta Cache (`10,240` slots/layer = `44.6 MB` lazy, `0 MB` at `≤16K`) + `mb=16` Block-Union Prefill:** Stores cold archived `K` natively as `FP8(g32)` (`544 B/slot`, `+67%` more slots, `-47%` OCuLink H2D, zero CPU `K` decompression on `FP8`/`Swap` pages) via `scatter_sparse_kv_fp8k_sm120` and `mqa_attn_sparse_fp8kv[_splitk]_sm120` while keeping the hot 16K ring in exact BF16.
- **Cold `INT4(g32) V` Demotion Tier (`ArchivedV::Int4`):** Starting at the `85%` RAM-budget watermark (`~384K`), oldest `FP8 V` pages (`69.6 KB`) demote to `INT4(g32) V` (`36.9 KB`, `>21 dB` SQNR). Because every integer `-8..=+7` is bit-exact in OCP FP8 E4M3FN, unpacking back to GPU FP8 V is a zero-math 16-byte LUT lookup — keeping **full `512K` context 100% RAM-resident (`0 MB` NVMe swap)** and keeping KV Stash active up to 512K.
- **SplitZip-BF16 K (`16K–256K`):** BF16 has an 8-bit exponent whose top-15 values cover >97% of keys per 256-token page. Storing a 15-entry exponent LUT + 4-bit codes + per-token `esc_offsets[256]` + sign/mantissa bytes achieves **`1.326×` 100% bit-exact lossless compression** with $O(1)$ per-token random access (no page-level decompression!).
- **16-Token Coarse Block-Max Pre-Filter (`>528K` only, `0 B` at `<=528K`):**
  - Each 16-token RAM block stores conservative `floor`/`ceil` INT8 `[k_min, k_max]` + `f32` scale on GPU (`8.5 MB/layer` at 1M).
  - Stage 1 (`dsa_coarse_score_i8_sm120`) computes an exact L1 upper bound (`dm + dr`) for **0%-error pruning** against `vram_cut` (`dsa_vram_cutoff_sm120`) and ranks surviving blocks with a sub-Gaussian L2 extreme-value score (`dm + 0.75 * sqrt(sum (q * rad)^2)`).
  - Stage 2 packs at most `2,048` blocks (`32,768` tokens = `2.36 MB/layer`) into pinned staging memory for one async H2D + Tensor-Core `dsa_score_i4_blocks_sm120` merge.
- **QD=12 Parallel `544 B/tok` NVMe Swap (`>550K`):**
  - Windows serializes concurrent `seek_read` calls on a single synchronous `HANDLE` inside `ntoskrnl`. Opening **12 independent read-only `File` handles** + coalescing nearby offsets within 4 KB unlocks true QD=12 NVMe parallelism, paired with a lazy `32,768`-token/layer LRU cache.
- **MTP Sliding Ring (`8,192` tokens):** Constant `8 MB` VRAM up to 1M tokens (valid because `mtp_layers.0` is NoPE).

---

## 4. Multi-Turn Prefix Reuse & OpenAI Streaming (`server.rs`)

Because OpenCode strips assistant `reasoning_content` (`[THINK]...[/THINK]`) on follow-up turns, `nemochonk-rs` splits prefill right *before* the primed trailing `[THINK]` token and checkpoints all 32 GDP recurrent states + MTP conditioning vector (`~27.7 MB` in host RAM) at the `[/INST]` / `[/TOOL_RESULTS]` boundary. Subsequent turns match the exact token prefix and rewind in `~4 ms`, processing only the newly appended delta tokens (`~1.1–1.4 s` TTFT even at 18K+ context). Outbound SSE token deltas use **3-token / 65 ms coalescing** (with immediate `0 ms` TTFT first-token flush and mode-boundary flushes) for smooth `~10–15 FPS` OpenCode UI rendering with zero throughput drop.

---

## 5. Weight Spectroscopy: 3-Band Inversion, $O(768)$ Spherical Bottleneck & Layer-45 Gain Jump

Static read-only spectroscopy directly on the frozen `NemoChonk-Nano-95B-A7B-Preview` checkpoint weights (`trunk_mxfp8.bin`, input-independent — applies identically to **every token of any prompt**) reveals three structural properties that explain why this architecture tolerates aggressive sub-3-bit eviction and Fermi-Dirac PSR unusually well:

```mermaid
flowchart LR
    subgraph Bus["3-Stream Wide Residual (3 x 3072)"]
        B0["Band 0<br/>L5-L41: Routed MoE<br/>L52-L64: Shared Expert"]
        B1["Band 1<br/>L5-L34: Shared Expert"]
        B2["Band 2<br/>L5-L41: Express Memory Bus<br/>L45: Dumps into BOTH!<br/>L52-L64: Routed MoE"]
    end
    B1 --> Shared["Shared Expert Bypass<br/>(3072 -> 4096 -> 3072)"]
    B0 --> Down["down_proj (4:1 Funnel)<br/>3072 -> 768 (MP Isotropic)"]
    Down --> Moe["10 of 512 Experts<br/>768 -> 4096 ReLU^2 -> 768<br/>(~95% diode-blocked)"]
    Moe --> Norm["exp_norm (RMSNorm 768)<br/>S^767 Spherical AGC<br/>1.88x (L5) -> 12.44x (L45) -> 13.69x (L66)"]
    Norm --> Up["up_proj (1:4 Step-Up)<br/>768 -> 3072"]
    Shared --> Out["Add & Wide-Write -> 3-Stream Bus"]
    Up --> Out
```

### 5.1 Isotropic Marchenko-Pastur `768`-Dim Bottleneck ($O(768)$ Spherical Model)

| MoE Layer | `down_proj` EffRank (`90% / 99%`) | `s_max / s_min` | `up_proj` EffRank (`90% / 99%`) | Effective `ChanGain` `‖up·exp_norm‖` (`min / med / max`, **CV**) | Top-50% Energy | `Tr(W_down W_up)` |
|---:|---:|---:|---:|---|---:|---:|
| **L5** | `627 / 750 / 768` | `2.36 / 0.65` (`3.6×`) | `626 / 750 / 768` | `1.95 / 2.02 / 2.09` (**`0.01`**) | `50.9%` | `-0.0003` |
| **L14** | `635 / 752 / 768` | `2.61 / 0.77` (`3.4×`) | `643 / 751 / 768` | `3.33 / 3.52 / 3.61` (**`0.01`**) | `50.8%` | `-0.0012` |
| **L27** | `635 / 753 / 768` | `2.98 / 0.85` (`3.5×`) | `646 / 752 / 768` | `4.03 / 4.25 / 4.37` (**`0.01`**) | `50.8%` | `-0.0019` |
| **L41** | `647 / 755 / 768` | `3.38 / 0.97` (`3.5×`) | `648 / 753 / 768` | `4.47 / 5.00 / 5.17` (**`0.02`**) | `51.1%` | `-0.0008` |
| **L54** | `656 / 756 / 768` | `3.95 / 0.89` (`4.4×`) | `655 / 754 / 768` | `2.07 / 9.93 / 10.12` (**`0.03`**) | `50.6%` | `-0.0005` |
| **L66** | `650 / 755 / 768` | `4.44 / 1.11` (`4.0×`) | `651 / 752 / 768` | `2.82 / 17.31 / 17.69` (**`0.03`**) | `50.8%` | `+0.0014` |

- **No low-rank slack in the `768` bottleneck:** All 768 coordinates have `1%–3%` channel-gain CV, `50.6–51.1%` top-half energy, and `s_max / s_min ≈ 3.4–4.0×` (matching the theoretical Marchenko-Pastur bulk ratio `(1 + √0.25)/(1 - √0.25) = 3.0×`). `Tr(W_down W_up) ≈ 0` (zero linear feedthrough), and `shared_expert.w1` overlaps `21.8–29.6%` with the `768`-D subspace (exact isotropic `768 / 3072 = 25%` baseline).
- **Why cramming into `768` stays clean:** `clamped ReLU²` acts as a square-law Schottky diode — negative crosstalk is blocked to `0`, and `O(1/√768) ≈ 0.036` positive superposition overlap is squared down to `0.0013` (`~30×` interference suppression).
- **Why radial quantization error self-heals:** `routed_expert_norm` (`exp_norm`) projects `Σ w_e y_e` onto the 768-D hypersphere $S^{767}$ *before* `up_proj`. Any uniform L2 norm shrinkage from `2D-Abs8` / `Q2` quantization, hard `ReLU²` deadzone clipping (`τ`), or tail-expert dropping is automatically normalized away — leaving only pure angular error on $S^{767}$.

### 5.2 Depth Phase Transition: 3-Band Track Inversion & `7.3×` `exp_norm` Gain Ramp

| Depth Regime | MoE Layers | `SC_Rd` (Routed MoE Input) | `ReadW` (Shared Expert Input) | `exp_norm` Median Gain | `router_bias` Std | Working-Set Character (4K/8K Traces) |
|---|---|---|---|---:|---:|---|
| **Regime I (Quiet & Broad)** | `L5 – L41` (17 layers) | **Band 0** (`~0.9–1.0`) | **Band 1** (`~0.8–1.0`) · **Band 2 untouched express bus** (`retent 0.32–0.44`) | `1.88 – 4.22×` | `0.026 – 0.068` | High entropy (`H ≈ 8.2` bits), `~455–475` unique experts active |
| **Phase Jump** | **`L43 → L45`** | Snaps **100% → Band 2** (`0.99`) | Snaps **100% → Band 2** (`1.00`) | **`5.03 → 12.44×`** (`2.5×` jump!) | `0.066 – 0.072` | Express bus dumps into both MoE branches simultaneously |
| **Regime II (Loud & Focused)** | `L48 – L66` (10 layers) | **Band 2** (`0.89–0.99`, `L66` merges Band 0) | **Band 0** (`0.88–1.00`, tracks inverted!) | **`7.00 – 13.69×`** (`up to 8.5× ChanGain` vs L5) | `0.056 – 0.090` | Low entropy (`H ≈ 5.8` bits), `~100–175` hot experts carry `~98%` of hits |

### 5.3 Empirical A/B Verification (`48` Runs Across Code, Math, Multilingual & CJK)
Testing explicit per-layer `exp_norm^γ` 4-bit retention weighting (`γ ∈ {-1.0, -0.5, 0.0, +0.75, +1.0, +1.5}`) across 4 diverse domains (`Code 6.5K`, `Math 5.2K`, `Multilingual 3.8K`, and dedicated `CJK 3.8K`) confirmed **both** the physics and why unweighted `RS-LRFU` already wins:
- **Physics confirmed at equal 4-bit hit rate (`37.8%` 4b / `44.3%` `2D-Abs8`):** Protecting loud deep layers (`γ = +0.75`, `Avg KL = 0.0131`, `CJK = 0.0130`) strictly beat protecting quiet early layers (`γ = -1.00`, `Avg KL = 0.0167`, `CJK = 0.0215` — **`+65%` worse on CJK**; and on `Q2`, `γ = +1.0` beat `γ = -1.0` on CJK `0.0282` vs `0.0391`).
- **Why pure unweighted `RS-LRFU` (`γ = 0.0`) still won globally (`Avg KL = 0.0095`, `CJK = 0.0106`, `4b = 51.8%`):** Because `L45–L66` already have `~3.8×` higher per-expert hit frequency (`~120` hot experts vs `~460` in `L5–L14`), unweighted `RS-LRFU` **already** gives loud deep layers natural `~3.8×` 4-bit preference without letting cold 1-hit deep experts steal 4-bit slots from genuinely hot early experts (which caused explicit `γ > 0` to drop 4-bit hits from `51.8% → 30.6–37.8%`).
- **Conclusion:** Keep `RS-LRFU` unweighted (`γ = 0.0`) — no model-specific hardcoded layer table needed, and portable to future Mistral 5 checkpoints out of the box.

---

## 6. Loop-Damped Routing, Grand Canonical Dynamic-$k$, Cosine Diode Steering & OCuLink Crash Recovery

1. **Unified $S^{767}$ Spherical Rate-Distortion Water-Filling + PI-Frozen Online Dual-Ascent Barostat (`--gc-mode waterfill --gc-target-k 8.8 --gc-lambda 0.015 --gc-layer-weights expnorm`):**
   - Unifies Rate-Distortion squared-variance Water-Filling ($w_L p_i^2$) and Anderson Localization IPR ($k_{\text{IPR}}(x) = 1 / \sum_{i=1}^{10} p_i^2$) on NemoChonk's $S^{767}$ hypersphere into a single zero-transcendental rule (`~2 ns/layer`):
     $$\text{Drop expert } i \iff w_L \cdot \frac{p_i^2}{\sum_{j=1}^{10} p_j^2} = w_L \cdot p_i^2 \cdot k_{\text{IPR}}(x) < \lambda_t$$
   - Flat/hard tokens ($p_i = 0.1$) automatically get $p_i^2 k_{\text{IPR}} = 0.10 \gg \lambda_t \approx 0.015$ (keeping all 10 experts), while peaked/localized tokens drop only tiny-angular-variance tail experts.
   - **Automatic sensitivity weighting ($w_L \propto \text{exp\_norm}_L^{0.35}$):** A 28-layer empirical single-layer KL probe (`--probe-layer-kl`) proved NemoChonk's sensitivity **inverts** textbook descending schedules — peaking at the `L45` phase-jump layer (`1.32×`) and final `L66` layer (`1.44×`), nearly `2×` the forgiving Regime I valley (`L16 = 0.75×`). Spherical Water-Filling protects `L5–L14` (`10.0`) and `L45–L66` (`9.7–10.0`) while pruning localized middle layers (`L16, L21, L25, L36`) down to `4.3–6.9` experts!
   - **Online Dual-Ascent Barostat ($\eta = 0.04$) with PI-Freeze Guardrail:** Adjusts $\log \lambda_t$ once per token to lock $\langle k \rangle = 8.8$ across wildly different domains (`Code 8.80 / Math 8.81 / Multi 8.76 / CJK 8.78` — `0.05` spread!), automatically **freezing** whenever the Jaccard PI Dampener detects elevated loop persistence ($\alpha_t < 0.5$) or `LoopGuard` fires.
   - Dropped tail experts (`w == 0.0`) are skipped from **both** NVMe/RAM fetches and GPU launches: hits **`KL = 0.0095`** (**CJK `0.0094`**), **`Top-1 = 96.62%`**, **`Top-5 = 100.0%`**, **`40.1 tok/s`** (`+2.3 tok/s` over Fixed `k = 10`, **`-32.6%` lower KL** and **`-52%` lower CJK KL** than Static `k = 9`!). Also supports `--gc-mode ipr` and `--gc-mode alpha`.
2. **Clamped PSR + Per-Layer Jaccard PI Dampener + `LoopGuard`:**
   - Removed the `c_t >= 0.85` `psr_protect_k - 1` relaxation that caused positive-feedback repetition latching in long agentic sessions, and added a zero-allocation 512-bit POPCNT **Jaccard EMA $J_t$ + Substitution Debt $D_t$ PI Dampener** ($\alpha_t = \exp(-\lambda_J(J_t - J_0)_+ - \lambda_D D_t)$) with 3 structural guardrails (Drop-instead-of-Substitute below `0.35`, per-expert 16-step refractory cooldown after 6 substitute uses in 32 steps, and Exact-Fetch escape below `0.15`).
   - Paired with an O(1) (`<300 ns`) **`LoopGuard`** cycle watchdog that breaks even positive-logit / steering-sustained attractors via exact routing, control-vector muting/escalation (`16→24→32` tok bursts), additive frequency penalties, and invisible special-token bans — maintaining 100% exact MTP KV parity.
3. **Scale-Invariant Cosine Diode Gate (`d_tau`) & 2D GGUF Control Vectors:**
   - Fused per-block `d_tau` cosine diode gate into `wide_read_rmsnorm_project_sm120` (bit-exact on benign tokens with $\cos(\mathbf{m}, \hat{\mathbf{u}}_k) \le \tau_c$), unsteered L+1/L+2 lookahead routers, native 2D `[3072, R]`/`[R, 3072]` GGUF loading, and CUDA-Graph-safe `set_temp_scale_mult`.
4. **GPU / OCuLink Crash Self-Exit & Tray Auto-Recovery (`cuda.rs`, `server.rs`, `nemochonk_tray.rs`):**
   - Sticky/fatal CUDA driver errors (`700` Illegal Address, `702` TDR Timeout, `719` Launch Failed, `999` Unknown, `100`/`46` Device Lost) immediately set `CUDA_CTX_POISONED`.
   - `nemochonk.exe serve` returns HTTP `503 {"status":"gpu_lost"}` on `/health`, probes GPU health every 10s while idle, and exits non-zero immediately instead of lingering as a zombie or spamming KV auto-backup errors. `nemochonk-tray.exe` switches to a red recovery icon and automatically respawns `nemochonk.exe` once the eGPU/OCuLink link re-attaches (reviving the last `.kv_backups/` snapshot transparently).

---

Next: **[Building, Packing & OpenCode Setup →](building_and_setup.md)** · **[Benchmarks & Divergence Metrics →](benchmarks.md)**
