# Custom Kernel & Runtime Optimization Blueprint — NemoChonk-Nano-95B on RTX 5060 Ti 16 GB (SM120)

Target hardware:
- **GPU:** RTX 5060 Ti 16 GB (**Blackwell SM120**, 448 GB/s GDDR7, native FP4/FP8 Tensor Cores) over **OCuLink (PCIe 4.0 x4, ~6 GB/s)**
- **CPU / RAM:** Ryzen 5 PRO 6650H (6C/12T Zen 3+, AVX2, ~50 GB/s DDR5, Radeon 660M iGPU) · **16 GB system RAM**
- **Expert Store:** WD SN740 1 TB NVMe (PCIe 4.0 x4, ~4.1–5.1 GB/s seq read)

---

## 1. Memory Layout & Residency Plan (14 GB Usable VRAM + 6 GB RAM)

| Tier | Contents | Format | Size |
|---|---|---|---:|
| **GPU Resident** | Text + MTP non-expert trunk | MXFP8 (raw `5.24 GB` or ECF8/rANS `4.17 GB`) | **4.17–5.24 GB** |
| **GPU Resident** | 128K KV cache (8 MQA + 8 DSA + FP8 MTP) + 32 GDP FP32 states | FP8 KV + FP32 GDP state | **0.75 GB** |
| **GPU Hot Cache** | **2,400–2,720** hottest routed experts | **Native unpacked MXFP4** (3.34 MB/ea) | **8.01–9.08 GB** |
| **RAM Pinned** | All 512 MTP routed experts (`mtp_layers.0`) + MTP FP8 KV | **$E_8$ Lattice 2.0 bpw** (decoded on CPU) | **0.81–0.88 GB** |
| **RAM Warm Cache** | **1,965–2,270** warm main routed experts | Compressed `±0.5 → 0` MXFP4 (2.64 MB/ea) | **5.19–6.00 GB** |
| **NVMe Cold Store** | All 14,336 main experts (`main_experts_pack.bin`) + Vision (`1.38 GB`, on-demand) | 4 KB-aligned contiguous blocks | **~39.5 GB** |

---

## 2. Custom GPU Kernels (SM120 Blackwell)

### A. Fused MXFP4 Expert GEMM (Zero Format Mixing!)
Because both hot VRAM experts and unpacked warm/cold experts share the **exact same native OCP MXFP4 layout** (`w1`: `[4096, 384]` U8 + `[4096, 24]` E8M0; `w2`: `[768, 2048]` U8 + `[768, 128]` E8M0):
- **Single GEMM path:** Use FlashInfer / CUTLASS **SM120 Blackwell `mma.sync.aligned.block_scale` (W4A8 or W4A16)** directly on hot VRAM experts.
- **Activation fusion:** Fuse `clamped_relu2(x) = relu(16 * tanh(x / 16))^2` directly into the `w1` GEMM epilogue (eliminates writing the 4,096-wide intermediate vector to global memory!).
- **LatentMoE epilogue fusion:** Accumulate all 10 experts' 768-d outputs in FP32 shared memory/registers, then fuse `RMSNorm(routed_expert_norm)` + `routed_expert_up_proj` (`768 → 3072`) in one launch.
- **Keep VRAM hot cache uncompressed:** Never decode all 10 active experts per layer every token — decode **only on cache miss/promotion** into a VRAM slot, then execute directly with native FP4 Tensor Cores.

### B. GPU-Side Miss Decompression (Separate CUDA Stream, Zero CPU Copy!)
- **Pipeline (SSD-LLaMA style):**
  1. CPU issues a **single 4 KB-aligned `O_DIRECT` / DirectStorage async read** from `main_experts_pack.bin` into a pinned host staging ring buffer (`2.64 MB` compressed per expert).
  2. Immediately fire `cudaMemcpyAsync` (H2D over OCuLink, ~0.44 ms for 2.64 MB) on a dedicated **transfer/decode CUDA stream** (overlapped with compute!).
  3. Run a **lightweight GPU decoder** directly into the target VRAM cache slot:
     - **Option 1 (Fastest to ship):** `nvCOMP` batched Zstd/ANS on the decode stream (~40–80 GB/s on 5060 Ti → **< 0.05 ms/expert**!).
     - **Option 2 (Peak throughput):** Custom **warp-level tANS / rANS** kernel (`MINE / dtANS-LLM` pair-mode, 2 nibbles = 1 byte symbol, 4 KB shared-memory lookup table) + **2-bit Pezzulli CSF** for E8M0 scales (~90 GB/s).
- **Why GPU decode beats CPU decode:** Over OCuLink (6 GB/s), sending **2.64 MB compressed** instead of **3.34 MB uncompressed** saves **21% of PCIe transfer time** too, and frees your 6-core 6650H CPU to run NVMe I/O + CPU-side MTP!

### C. Resident Trunk: MXFP8 + Optional ECF8/rANS
- **Start with uncompressed MXFP8 (5.24 GB):** Native SM120 FP8 Tensor Cores (`W8A8` / `W8A16`), zero decompression kernel needed, already gives **2,400 hot VRAM experts** (**~8.9–10.9 ms/tok** SSD stall).
- **Upgrade to ECF8/rANS MXFP8 (4.17 GB) if you want +320 more hot VRAM experts:** Use fused tile-level tANS (`MINE` / `Tan et al. 2606.15789`) or `ZipServ` fixed-length bitmap decoding into Tensor Core registers for the largest trunk tensors (`GDP wk/wv`, `output.weight` LM head, `tok_embeddings`).
- **Critical conversion note:** Do **not** blindly multiply BF16 trunk weights by raw `qscale_weight` — follow Mistral's exact `quantize_weight_to_mxfp8` (divide by power-of-2 scale, clamp to `[-448, 448]`, cast to `float8_e4m3fn`, store exponent as `uint8` E8M0).

### D. Shortcut-MoE + Wide-Residual Kernel Fusion
- Because NemoChonk's 28 MoE layers read from the **pre-attention** wide-residual stream:
  - Fuse `wide_residual_write + next_read + RMSNorm` for **both** the mixer branch and the shortcut-MoE branch into a single kernel (`wide_residual.py` style).
  - Launch the **tiny 768-d router (`gate.weight`)** at the *very start* of the block — **before** the GDP/MQA mixer runs! That gives you the **entire mixer compute time** to overlap any demand miss or PSR resolution!

---

## 3. NVMe I/O & Scheduling Architecture (The `< 10 ms/tok` Secret Sauce)

### A. Contiguous Expert-Pack (`main_experts_pack.bin`)
- Never read from 4 scattered safetensors shards at runtime.
- `main_experts_pack.bin` packs `[w1 + w2 + w1_scale + w2_scale]` into **one 4 KB-aligned contiguous block** per `(layer, expert)`, indexed by `manifest.json` in $O(1)$.
- Use **unbuffered async I/O** (`io_uring` + `O_DIRECT` on Linux, or `OVERLAPPED` + `FILE_FLAG_NO_BUFFERING` / DirectStorage on Windows) so the OS page cache doesn't steal your 16 GB RAM!

### B. Fermi-Dirac Queue-Capped Prefetching (No Head-of-Line Blocking!)
- **Never** run naive FIFO top-10 prefetching — wrong prefetches clog the NVMe queue and make SSD stall **worse** (`32.5 → 43.2 ms/tok`).
- Instead:
  1. Compute 1-layer lookahead router scores (`gate_{L+1} @ RMSNorm(routed_in_L)`).
  2. Convert to calibrated $[0, 1]$ probabilities via **Grand-Canonical Fermi-Dirac**:
     $$p_i^{\text{FD}} = \sigma\big(\beta (s_i - \mu)\big), \quad \text{solving } \sum_{i=1}^{512} p_i^{\text{FD}} = 10 \text{ (takes ~15 bisection steps, <5 }\mu\text{s on CPU!)}$$
  3. Only issue prefetches for misses with **$p_i^{\text{FD}} \ge 0.5$**, capped to `1.5×` the layer compute window, and **cancel unstarted prefetches** whenever an urgent demand miss arrives.
  4. If `L+1` has 0 prefetches and the NVMe is idle, issue `L+2` prefetches with $p_i^{\text{FD}} \ge 0.75$.

### C. MTP-Confidence-Modulated PSR (Decode Only!)
- From MTP's top-1 vs. top-2 logit margin $\Delta_{\text{MTP}} = \ell_1^{\text{MTP}} - \ell_2^{\text{MTP}}$:
  $$c_t = \operatorname{clip}\!\left(\frac{\Delta_{\text{MTP}}}{5.30},\; 0,\; 1\right)^{\gamma}, \qquad \tilde{s}_{L,i} = s_{L,i} + \Big(\delta_{\min} + (\delta_{\max} - \delta_{\min}) c_t\Big) \cdot \mathbb{I}[i \in \text{Cache}_L]$$
- Recommended defaults: **`\delta_min = 0.02`, `\delta_max = 0.15`, `\gamma = 1.5`, `protect_k = 5`** (or `0.03 → 0.20, prot = 4` for max speed).
- **Always set `\delta = 0` during prefill** so long-context KV caches stay 100% exact.

### D. Split CPU-MTP + GPU LM-Head (Zero VRAM, ~6–7 ms/draft!)
- Pin all 512 MTP experts (`mtp_experts_e8_2bpw.bin`, **0.81 GB**) + MTP's FP8 KV cache (**~72 MB @ 128K**) in host RAM.
- Run `mtp_layers.0` (~0.14B active params, **~3–4 ms** on Ryzen 6650H AVX2) on CPU, send the **6 KB** `h_mtp_out` vector to the GPU over OCuLink (~10 µs), and run the GPU's already-resident `output.weight` (**~2.5 ms**).
- **Confidence-gated draft depth:** Draft **3 tokens** only when `MTP conf ≥ 95%` (or `min_p pool == 1`), **1 token** at `80–95%`, and **0 tokens** when `< 80%` — eliminating rejected-draft NVMe waste!

---

## 4. Implemented Runtime Status & Benchmarks (`nemochonk-rs`)

All core blueprint optimizations plus hybrid 4-bit/2-bit precision caching have been implemented and verified in `nemochonk-rs/`.

### A. Implemented SM120a Kernels (`nemochonk-rs/kernels/sm120_kernels.cu`)
- **MXFP4 Verify & Batched Prefill MoE (`mxfp4_verify_w1_v3_8t_sm120`, `mxfp4_verify_w2_v3_sm120`):**
  - W1: 8 threads/row (100% active warp lanes), 2 simultaneous rows/group, `fma.rn.f16x2` + FP16-scaled `mid_f16`, `__launch_bounds__(256, 2)` (117 regs, 0 spills) → **396 GB/s** (`0.093 ms` for `U=22`, **6.6× faster** than v1).
  - W2: Templated `M_CNT ∈ 1..4`, 4 rows/warp, `fma.rn.f16x2` (90 regs, 0 spills) → **417 GB/s** (93% GDDR7 peak, `0.088 ms` for `U=22`).
  - Also reused for batched prefill MoE directly from `ws.moe_gd` (zero D2D copies).
- **L2-Swizzled SM120a Tensor Core MXFP8 Prefill (`mxfp8_gemm_tc32_l2_sm120`):**
  - `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`, L2-swizzled grid `(ceil(M/32), ceil(N/64))`, padded `s_x[32][72]` → **3.7–6.1× faster** prefill (`m >= 16` or `m >= 8` with `2048 <= N <= 4608`). `mxfp8_gemm_prefill_sm120` retained for `M <= 7` (410–420 GB/s).
- **Fused Multi-Step GDP (`gdp_conv1d_verify_sm120`, `gdp_multi_step_verify_sm120`, `gdp_prefill_recur_split4_sm120`, `gdp_onorm_batch_sm120`):**
  - Verify (`M <= 4`): reads `state_s` once and writes `snap_s[0..T-2]` from registers (`448 → 64` graph ops, **1.45×**, `0.0e+00` bit-exact).
  - Prefill (`T > 1`): 96-block split-4 register-resident recurrence (`2,272 → 64` launches, **3.28×**, `0.0e+00` bit-exact).
- **Tiled 8-Head Warp-Per-Head MQA (`mqa_attn_tiled_prefill_sm120`, `mqa_attn_tiled_dpos_sm120`):**
  - 8 Q-heads share a 16-token KV tile in shared memory (zero per-token `__syncthreads()`) → **2.8× faster verify**, **7.6–12.0× faster prefill**; also wired into `MtpDrafter`.
- **Batched Warp-Only Lookahead Top-16 (`router_topk16_la_batch_v2_sm120`):** Single 32-thread warp launch per lookahead layer (**4.2× faster**, exact).
- **Opt-In Bit-Exact `Huff-MXFP8` Compressed Trunk (`huff_mxfp8_gemm_sm120`, `--compress-trunk`):**
  - Universal 5-bit canonical Huffman exponent codebook decoded via 1-cycle `__shfl_sync` LUT + coalesced shared-memory loads (`0.0e+00` bit-exact, zero scratch buffer, saves **437 MB VRAM → +88 4-bit slots**; raw MXFP8 kept default for peak GPU speed and 8.5s startup).
- **Fused 2-Bit `E8P-512 + H32` MoE Kernels (`e8p_verify_w1_sm120`, `e8p_verify_w2_sm120`):**
  - Inline 5-shuffle warp `H32` Walsh-Hadamard on `z` and `mid`, 8 KB shared-memory parity-indexed `512 × 8` FP16 codebook (`__popc` parity + sign XOR), accumulating into the same FP32 `ws.moe_acc` as MXFP4 (**`4.43 ms/step`** across 28L, `rel_diff = 0.00051` vs FP32, `10.50 dB` mean SQNR across all 28 layers).

### B. Runtime, MTP, I/O & Hybrid 4-Bit/2-Bit Eviction (`nemochonk-rs/src/`)
- **CUDA Graphs + Zero-Alloc Hot Path:** Static CUDA graphs for trunk segments, rollback, top-2, and `MtpDrafter` (`Stage 1A` router, `Stage 1B` MQA+Shared overlapped via `ev_router_ready` with CPU AVX2 sparse-ReLU² E8, `Stage 2` epilogue+LM head). Stack arrays (`[u8; 512]`, `[u64; 8]` bitset) eliminate per-layer heap allocations in `forward_verify` and `expert_cache`.
- **Lossless MTP Vocab Shortlist (`--mtp-vocab-limit 131072`):** Scans top 50% frequency-ranked Tekken rows during MTP drafting (0 extra VRAM, 2× faster draft LM head), verified losslessly over full 262,144 vocab.
- **Batched `nvCOMP` rANS + Per-Demand `Arc<CudaEvent>`:** `h2d_dispatcher` batches up to 4 ready same-priority `MX4A` jobs into one `nvcompBatchedANSDecompressAsync` (104 chunks); demand misses wait only on their own `Arc<CudaEvent>` (no HoL blocking behind trailing lookahead).
- **Hybrid 4-Bit MXFP4 + 2-Bit `E8P-512` Tiered Cache (`--e8p-vram-ratio 0.60 --e8p-rank-thresh 3 --e8p-policy wild --e8p-promote-hits 8`):**
  - Splits 9.14 GB VRAM into **1,093 × 4-bit MXFP4 + 3,464 × 2-bit E8P-512 = 4,557 VRAM slots** (+ byte-budgeted 3.74 GB RAM holding ~1,800+ mixed slots = **~6,400 cached experts**, ~45% of the 95B model).
  - **`wild` policy:** Rank #1 & recurring core (`< thresh`) → 4-bit MXFP4; 1st-time ranks `#2..#7` → 2-bit E8P LRU; 1st-time tail ranks `#8..#10` → **32-slot zero-eviction transient ring** (executes and vanishes without evicting any cached expert).
  - **Ping-pong-free 2→4 importance promotion (`--e8p-promote-hits 8`):** 4-bit slab evicts by `(core_hits << 16) | access_counts`; 2-bit experts promote to 4-bit on low-priority idle I/O (`n_demand <= 1 && inflight <= 4`, max 1/layer) only when `core_hits >= max(promote_hits, coldest_4b_victim + 2)`, eagerly dropping and reclaiming the 2-bit slot on completion (while keeping `vram2_lru` intact during prefill).
  - **No NVMe-based 4→2 demotion** (avoiding wasted NVMe reads; 4-bit victims stay backed in compressed RAM).

### C. Current Performance & Remaining Hard Caps (RTX 5060 Ti 16 GB, Windows WDDM)
- **Pure 4-bit MXFP4 (`--e8p-vram-ratio 0`, `2,733` VRAM slots):**
  - Pure VRAM-Hit (`PASS 0`): **80.90 tok/s** (`12.36 ms/tok`, ~80% of 448 GB/s GDDR7 roofline) · Cold Code: **24.21 tok/s** · Warm Code: **24.84 tok/s** · Cold `[THINK]` Chat: **25.62 tok/s**.
- **Hybrid 4b+2b `wild@r=0.60, t=3, up@8` (default, `4,557` VRAM slots):**
  - Pure VRAM-Hit (`PASS 0`): **51.93 tok/s** · Cold Code: **26.51 tok/s** · Warm Code: **35.13 tok/s** (`Stall 7.88 ms/tok`) · Warmed 360-tok: **29.79 tok/s** · Cold `[THINK]` Chat: **29.37 tok/s** (`1.74s` TTFT, `LA=95%`).
- **Hybrid 4b+2b `wild@r=0.60, t=3, up@0` (max speed, `--e8p-promote-hits 0`):**
  - Cold Code: **29.33 tok/s** · Warm Code: **34.74 tok/s** (**41.36 tok/s** @ `r=0.70`) · Warmed 360-tok: **41.95 tok/s** (`23.84 ms/tok`, `Stall 7.21 ms/tok`, MTP `81.6%`) · Cold `[THINK]` Chat: **29.70 tok/s**.
- **Remaining physical walls:** WD SN740 QD4 NVMe (`3.93 GB/s`) / OCuLink x4 (`6.0 GB/s`) (~96% of 71-tok prefill, ~30–50% of decode); Windows WDDM VRAM reservation (~1.9 GB headroom) and per-submit overhead (~1.4 ms/tok); potential future ideas: **on-GPU 4-bit → 2-bit quantization on eviction** (zero NVMe), **FP8 KV cache** for 64K–128K context, and **Linux (`io_uring` + native CUDA)** for +1 GB VRAM (+300–600 slots) and faster QD4 I/O.
