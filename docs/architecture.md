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

## 2. Tiered MoE Expert Cache & Async On-GPU Q3 Eviction Quantization

On a 16 GB GPU (`~15.25 GB` active, `~9.05 GB` hot expert budget), static 2-bit dual-file caches (`main_experts_e8p.bin`, `22.7 GB`) suffer from severe rank instability (`50.3–52.9%` of tail experts later jump into top-3 core ranks) and 1.5× SSD upgrade-read storms. Instead, `nemochonk-rs` uses a **single-file 4-bit MX4A store** with a **3-tier dynamic hierarchy**:

```mermaid
flowchart TD
    Miss["VRAM Miss (layer, eid)"] --> Lookup{"In Exclusive RAM<br/>(1,400 MX4A slots)?"}
    Lookup -- Yes --> H2D["Async H2D -> nvCOMP GPU-rANS<br/>(~0.03 ms decompress on GPU)"]
    Lookup -- No --> NVMe["Win32 Unbuffered Direct NVMe<br/>4KB-aligned 2.67 MB read"] --> H2D
    H2D --> Gate{"RS-LRFU Score ><br/>Min(Hot 4-bit Slab)?"}
    Gate -- Yes --> Admit["Admit into Hot 4b MXFP4 Slab (1,490 slots)"]
    Admit --> Evict["Evict 4b Victim v -> transfer_stream<br/>Vectorized FWHT-32 + Q3-H32-g128 (~85 us)"]
    Evict --> Q3["Warm Q3 VRAM Slab (1,658 slots, 14.68 dB)"]
    Q3 --> RamEv["Demoted Q3 Victim -> Exclusive RAM"]
    Gate -- No --> Bypass["32-slot Transient 4b Bypass Ring<br/>(Never evicts hot coding experts!)"]
```

### Key Mechanisms (`expert_cache.rs` + `sm120_kernels.cu`)
1. **Exact Epoch-Frozen `RS-LRFU-Bypass`:** Tracks an exact `14,336`-entry `(score_f32, last_clock_u32)` table (`114 KB` in CPU L2), refreshed for free using the router's top-16 shadow ranks (`10..15`). Cold one-hit misses (especially from high-entropy lexical layers `L5/L7/L14`) route through a **32-slot transient bypass ring** instead of evicting ultra-hot mid/late semantic experts (`L39/L52`).
2. **Async On-GPU `4b → Q3-H32-g128` Eviction Quantization:**
   - When a 4-bit expert is evicted from the `1,490`-slot MXFP4 slab, `evict_mxfp4_to_q3_h32_g128_sm120` runs asynchronously on `transfer_stream` (zero `compute_stream` stall!).
   - Applies a warp-shuffle 32-point Walsh-Hadamard transform (`fwht32_warp`), quantizes to 3-bit Lloyd-Max (`g128` FP16 scale, `2.34 MiB/exp` = **`1.36×` slot density**), achieving **`14.68 dB` SQNR** (**`2.6×` lower MSE** than offline E8P-2bit's `10.49 dB`), with **`0 GB` extra disk** and **`0` upgrade reads**.
   - Execute path uses half2 LUT + `f16x2_fma` (`q3_verify_w1_sm120`, `q3_verify_w2_sm120`).
3. **Split-Wave Verify + Confidence-Gated Lookahead + PSR:**
   - During MTP `K=3` verification (`t <= 4`), Wave-1 executes all VRAM-resident 4-bit & Q3 experts immediately while Wave-2 fetches missing experts in the background.
   - **Predictive Speculative Routing (`PSR`, `--e8p-psr-scale 0.85`):** Protects the top-4 core router choices bit-exact while gently substituting tail ranks (`4..9`) within a confidence-modulated delta (`0.03–0.20`), cutting NVMe stalls by ~60% at `<0.003` nats KL cost.
4. **8K-Windowed Layer-Major Prefill:**
   - Processes up to `8,192` tokens one MoE layer at a time so every active expert is loaded from NVMe **at most once** per 8K window (`~250–304 tok/s`, **8–9× faster** than chunk-major prefill), while sorting experts ascending by token count so the hottest experts remain MRU in VRAM for Turn-1 decode.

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
