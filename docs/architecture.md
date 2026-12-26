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
    Miss["VRAM Miss (layer, eid)"] --> Lookup{"In Exclusive Warm RAM<br/>(2,653-2,906+ slots,<br/>6GB floor / 2GB headroom)?"}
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
1. **Exact Epoch-Frozen `RS-LRFU-Bypass` (`1.08×` Hysteresis):** Tracks an exact `14,336`-entry `(score_f32, last_clock_u32)` table (`114 KB` in CPU L2), refreshed for free using the router's top-16 shadow ranks (`10..15`). Cold one-hit misses (especially from high-entropy lexical layers `L5/L7/L14`) route through a **32-slot transient bypass ring** instead of evicting ultra-hot mid/late semantic experts (`L39/L52`).
2. **Async On-GPU Sub-Q3 Eviction Quantization (`2D-Abs8`, `Q2`, `Q3`) + Zero-SMEM / Warp-Split Kernels:**
   - When a 4-bit expert is evicted from the MXFP4 slab, `transfer_stream` asynchronously quantizes it via a warp-per-row FWHT-32 pipeline (`25,344 → 1,792` blocks, zero smem/sync, hardware `cvt.rn.f16x2.e2m1x2`, coalesced SOA stores) with exact per-group least-squares scale `s_opt = <h,q>/<q,q>`:
     - **`2D-Abs8` (Default, `2.16 MiB/slot`, `76.0 µs`):** Q3 W1 + 2D 8-centroid abs-codebook W2 (`12.37 dB` W2 SQNR) using full-warp 2× SIMD search + `REDUX.SYNC.OR`, decoded via a **32-lane warp-register signed LUT** (1 `SHFL.IDX`) + contiguous 3-bit packing (`2.97 µs/exp` at `M=4`).
     - **`Q2` (Max Speed, `1.97 MiB/slot`, `64.7 µs`):** Q3 W1 + zero-shuffle bit-planar 2-bit W2 (`2.41 µs/exp` at `M=4`), fitting `4,257+` total VRAM slots.
     - **`Q3` (Fidelity, `2.34 MiB/slot`, `14.68 dB`):** Full 3-bit Lloyd-Max W1+W2 (`2.92 µs/exp` W2 at `M=4`).
   - **Zero-SMEM `PRMT` Q3 W1 (`q3_verify_w1_sm120`, `q3_prefill_w1_tc16_sm120`):** Replaces shared-memory LUTs with SM 12.0 hardware `__byte_perm` (`0x4E600CD8`, `0x403D3A33`) + coalesced SOA loads (`5.78 µs/exp`, `212.5 GB/s`).
   - **Warp-Split `(24, U, 1)` Sparse W2:** Splits active post-`clamped_relu2` neurons across 24 warps per expert, cutting `M=4` W2 execution by up to `1.63×`.
3. **Full-Duplex Exclusive Warm-Victim Dynamic RAM Cache:**
   - Warm VRAM victims stream out over asynchronous D2H (`max 1 in-flight`, zero `compute_stream` stall) into an exclusive host RAM pool sized with a guaranteed floor (`--ram-min-gb 6.0`, `2,653` `2D-Abs8` / `2,906` `Q2` slots) plus dynamic expansion up to free OS RAM minus `--ram-headroom-gb 2.0`. Whenever system free RAM dips below headroom, surplus slots are trimmed and released back to Windows via `VirtualFree`.
4. **Split-Wave Verify + Tight Packed Wave Metadata + Lossless `V=65,536` MTP Shortlist:**
   - During MTP `K=3` verification (`t <= 4`; `K=4` / `M=5` supported opt-in), Wave-1 executes all VRAM-resident 4-bit & warm experts immediately while Wave-2 fetches missing experts in the background.
   - `pack_verify_meta` packs wave descriptors into a single H2D copy (`moe_launch` `1.46 → 0.63 ms/tok`, `2.3×`), while templated `f16x2` + 5 KB Shared-`X` `mxfp8_gemm_prefill_sm120` pushes `M=2..5` trunk GEMMs to `307–372 GB/s` (`58.3 dB` SQNR).
   - **Predictive Speculative Routing (`PSR`, `--e8p-psr-scale 0.85`):** Protects top-4 core router choices bit-exact while gently substituting tail ranks (`4..9`) within a confidence-modulated delta (`0.03–0.20`), cutting NVMe stalls by ~60% at `<0.003` nats KL cost.
5. **VRAM-Resident Layer-Major Prefill + `TC16` Tensor-Core MoE + Warm-Tier Async Prefetch:**
   - Long prompts (`8,192`-tok windows) keep residual/shared/routing buffers resident on GPU (`d_streams_all`, `d_shared_all`, `d_all_ids/ws`) — eliminating `~23 GB` of pageable PCIe ping-pong and `~2,000` per-chunk sync stalls.
   - Active experts (`M ≤ 16` token tiles) run on **SM 12.0 Tensor Cores (`mma.sync.m16n8k16`)** for W1 (`mxfp4_prefill_w1_tc16`, `q3_prefill_w1_tc16`) paired with Warp-Split Sparse W2 (`6.33 µs/exp` MXFP4 / `9.28 µs/exp` `2D-Abs8`, **`4.0–4.2×`** faster than `4 × M=4`), while `fetch_experts_mixed` reuses warm RAM experts directly and overlaps next-chunk prefetch — delivering **`483–528 tok/s`** on 6.8K OpenCode prompts and **`57–121 tok/s`** on short warm prompts.

---

## 3. Full 1M (`1,048,576`) Context Tiered KV & Coarse DSA Stack

Every MQA layer uses a **4-tier aging pipeline** (`kv_cache.rs` + `model.rs` + `sm120_kernels.cu`) that keeps VRAM usage completely flat (`15.25–15.62 / 17.10 GB`) from 4K to 1,048,576 tokens:

| Context Span | Key (`K`) Format | Value (`V`) Format | DSA `k_idx` Location & Scoring | Memory Tier |
|---|---|---|---|---|
| **0 – 16K** (`HOT_KV_TOKENS`) | **BF16** (bit-exact) | **FP8 E4M3 (g32)** | GPU VRAM (`16.5 MB` @ 16K); dense CUDA-graphed MQA | **GPU VRAM** (`98 MB` fixed ring) |
| **16K – 256K** | **SplitZip-BF16** (`1.326×` lossless) | **FP8 E4M3 (g32)** | GPU VRAM (`≤264 MB` @ 256K); exact GPU `dsa_score_fp8` + `dsa_topk2048` | **Host RAM** (`~5.39 KB/tok`, `0 MB` swap!) |
| **256K – ~415K** | Auto-demoted **FP8 E4M3 (g32)** (`>30 dB` SQNR, `-29%` RAM) | **FP8 E4M3 (g32)** | Host RAM + **16-tok GPU INT8 `[k_min, k_max]` coarse boxes** (`23×` less PCIe) | **Host RAM** (`≤1,800 MB`, `0 MB` swap @ 384K!) |
| **~415K – 1M** | **FP8 E4M3 (g32)** | **FP8 E4M3 (g32)** | Same 2-stage coarse-to-fine DSA (`≤32K` candidate tokens/step via pinned async H2D) | **NVMe Swap** (fixed `544 B/tok`, **12 independent OS handles**, 4KB coalescing, 32K LRU) |

### Why Each Piece Matters
- **SplitZip-BF16 K (`16K–256K`):** BF16 has an 8-bit exponent whose top-15 values cover >97% of keys per 256-token page. Storing a 15-entry exponent LUT + 4-bit codes + per-token `esc_offsets[256]` + sign/mantissa bytes achieves **`1.326×` 100% bit-exact lossless compression** with $O(1)$ per-token random access (no page-level decompression!).
- **16-Token Coarse Block-Max Pre-Filter (`>256K` only, `0 B` at `<=256K`):**
  - Each 16-token RAM block stores conservative `floor`/`ceil` INT8 `[k_min, k_max]` + `f32` scale on GPU (`12.8 MB/layer` at 1M).
  - Stage 1 (`dsa_coarse_score_i8_sm120`, `~28 µs/layer`) computes an exact L1 upper bound (`dm + dr`) for **0%-error pruning** against `vram_cut` (`dsa_vram_cutoff_sm120`) and ranks surviving blocks with a sub-Gaussian L2 extreme-value score (`dm + 0.75 * sqrt(sum (q * rad)^2)`).
  - Stage 2 packs at most `2,048` blocks (`32,768` tokens = `4.3 MB/layer` vs `101 MB/layer`) into pinned staging memory for one async H2D + exact `dsa_score_fp8_blocks_sm120` merge.
- **QD=12 Parallel `544 B/tok` NVMe Swap (`>415K`):**
  - Windows serializes concurrent `seek_read` calls on a single synchronous `HANDLE` inside `ntoskrnl`. Opening **12 independent read-only `File` handles** + coalescing nearby offsets within 4 KB unlocks true QD=12 NVMe parallelism, paired with a lazy `32,768`-token/layer LRU cache.
- **MTP Sliding Ring (`8,192` tokens):** Constant `8 MB` VRAM up to 1M tokens (valid because `mtp_layers.0` is NoPE).

---

## 4. Multi-Turn Prefix Reuse & OpenAI Streaming (`server.rs`)

Because OpenCode strips assistant `reasoning_content` (`[THINK]...[/THINK]`) on follow-up turns, `nemochonk-rs` splits prefill right *before* the primed trailing `[THINK]` token and checkpoints all 32 GDP recurrent states + MTP conditioning vector (`~27.7 MB` in host RAM) at the `[/INST]` / `[/TOOL_RESULTS]` boundary. Subsequent turns match the exact token prefix and rewind in `~4 ms`, processing only the newly appended delta tokens (`~1.1–1.4 s` TTFT even at 18K+ context).

---

Next: **[Building, Packing & OpenCode Setup →](building_and_setup.md)** · **[Benchmarks & Divergence Metrics →](benchmarks.md)**
