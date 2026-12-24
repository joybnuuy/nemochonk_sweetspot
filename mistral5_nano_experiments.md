# Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) — Experiment Shortlist

Target box: Ryzen 5 PRO 6650H (6C/12T, Zen 3+, AVX2, Radeon 660M iGPU) · 16 GB system RAM · RTX 5060 Ti 16 GB over OCuLink · WD SN740 1 TB (PCIe 4.0 x4, via 2230→2280 adapter) as the expert store.
Goal: single-GPU decoding with expert streaming from NVMe, **~4-bit-class error**, minimising bytes read per token and hiding the rest behind compute.

Legend: **[V]** = verified against a primary source (link in References) · **[E]** = my estimate / derivation, must be measured.

---

## 1. Model facts that matter for streaming

| Item | Value | Status |
|---|---|---|
| Total / active params | 95.2B / 6.7B | [V] HF card |
| Released format | MXFP4 (card spec table); hardware line says "1x H100 or 1x H200 (FP8)"; card mentions "both checkpoints" without naming dtypes | [V] |
| Checkpoint size | 63.4 GB (MXFP4) | [V] third-party write-up of the repo |
| `dim` | 3072 | [V] params.json |
| `n_layers` (sublayers) | 72 | [V] |
| Layer pattern | `M-M-M*EMEMEM*EMEMEMEM*…*EMEM-M-` → 28 × E (MoE), 32 × M (Gated DeltaProduct), 8 × `*` (sparse MQA), 4 × `-` | [V] string; [E] my count |
| Experts | 512 routed, top-10, 1 shared | [V] |
| LatentMoE | `expert_latent_dim` 768, `expert_hidden_dim` 4096 | [V] |
| Attention | n_heads 16, n_kv_heads 1, head_dim 256 | [V] |
| Vocab | 262,144 | [V] |
| MTP | 3-token MTP speculative decoding in both checkpoints | [V] |
| Reference runtime | Mistral-maintained vLLM fork (no official llama.cpp path) | [V] |
| License | Modified MIT; separate deal only for MaaS operators / >$1B revenue orgs | [V] |
| Status | Public preview — weights may change before GA | [V] |

### Derived numbers [E]

- **Expert shape.** A gated 3-matrix expert (3 × 768 × 4096) gives 28 × 512 × 9.4M ≈ 135B, i.e. more than the 95.2B total, so this can't be the shape. A 2-matrix (non-gated) expert gives ≈ 6.3M params each → ≈ 90B for all experts, which fits the total. **Confirm from tensor names/shapes in the safetensors header.**
- **Expert size at MXFP4 (4.25 bpw):** ≈ 3.3 MB each; 28 × 512 = 14,336 experts ≈ 48 GB in total.
- **Routed bytes per token:** 28 layers × 10 experts ≈ 1.76B params ≈ 0.94 GB at MXFP4 (shared experts excluded; they stay resident).
- **Non-expert residue:** 63.4 GB − ~48 GB ≈ 15 GB, which looks like non-expert weights kept in higher precision (embeddings ~0.8B params per direction, GDP/MQA, MTP heads, maybe a vision encoder). **That would leave almost no VRAM for an expert cache on a 16 GB card.** This is the first thing to check (Exp. 1).
- **Compared with Qwen3.8-Flash-Next:** about 25% fewer routed params per token (1.76B vs ~2.36B), larger experts (better for sequential reads), and fewer expert objects (14,336 vs 24,576) to manage.

---

## 2. Experiments, in priority order

### P0 — Measure before optimising

#### Exp 0. Storage sanity check
- Check that the SN740 actually links at **PCIe 4.0 x4** through the 2230→2280 adapter (CrystalDiskInfo "Transfer Mode"). Adapters often drop the link to Gen3.
- Measure sequential read at high queue depth with **expert-sized requests (~3.3 MB)**, not just 1 MB CDM blocks.
- Spec: 5,150 MB/s seq read [V]. Notebookcheck measured an AS-SSD seq-read average of ~4.1 GB/s for the same 2230 1 TB SKU [V].

#### Exp 1. Tensor inventory (safetensors header only, no weight loading)
- Get dtype and bytes per tensor group: routed experts / shared expert / GDP / MQA / embeddings / LM head / MTP / vision.
- Settle the expert shape (2- vs 3-matrix) and the non-expert residue size.
- **Decides:** how much VRAM is left for the expert cache, and whether Exp 3 is worth doing.

#### Exp 2. Expert-access trace + cache simulation
- Log `(token, layer, expert_id)` over realistic prompts (coding, chat, long context).
- Run offline LRU/LFU simulations over a sweep of hot-cache sizes (VRAM) and warm-cache sizes (RAM) → **hit-rate curve**, then **miss bytes/token** at each point.
- Also measure **temporal reuse** (same expert at the same layer on consecutive tokens) and **cross-layer correlation** (feeds Exp 4).
- Prior art: MoE-Infinity (activation-trace-based expert cache), ProMoE (proactive caching on consumer hardware).
- This sets the ceiling for every other experiment: compression only helps by moving you along this curve.

### P1 — Highest expected payoff

#### Exp 3. Lossless compression of resident non-expert BF16 weights → more VRAM for experts
- If Exp 1 shows ~15 GB of BF16 residue, DFloat11-style exponent Huffman coding gives about **30% smaller, bit-exact** weights [V: DFloat11].
- Freed VRAM (≈4–5 GB [E]) goes to the hot expert cache. Exp 2's curve tells you what that buys.
- Alternatives / tools: ZipServ (fixed-length TCA-TBE, fused decode-GEMM, consumer GPUs, BF16 only); Unweight (Cloudflare, H100-oriented).
- Cheaper lossy fallback: move vision encoder / MTP heads off the GPU, or cast non-expert weights to FP8.

#### Exp 4. Expert prefetch overlapped with compute
- Every MoE sublayer is separated from the next by at least one GDP/MQA sublayer, so there's a natural window for prefetching.
- Ideas to test:
  - Apply layer *L+1*'s router to layer *L*'s hidden state (AdapMoE-style). Measure top-10 recall against the true routing.
  - Cross-layer gate correlation (Fate).
  - A small learned predictor in a sliding window (ProMoE).
  - Pre-gated MoE needs retraining, so it's reference only.
- Metric: fraction of miss bytes issued ≥1 sublayer ahead, and NVMe idle time.
- LatentMoE note: routing and expert compute happen in the 768-d latent space, so a look-ahead predictor can be cheap.

### P2 — Small, cheap wins on the shipped MXFP4 weights

#### Exp 5. Entropy of MXFP4 codes and E8M0 scales (10-minute measurement)
- Expected: **FP4 codes ≈ incompressible.** Heilper & Singer found FP4 value bits "close to uniformly random" and could only compress the scales.
- Expected: **scales compressible, but MXFP4 scales are only 0.25 bpw** (8 bits per 32 values), so even a 2× scale compression saves only ~3% [E].
- Reference point: Pezzulli (arXiv 2612.19178) compressed the NVFP4 routed-expert scales of a Flash-Next MoE checkpoint from 7.03 to 3.87 GiB (1.82×) losslessly, at a cost of 2.3–3.5% decode throughput. That is NVFP4 (FP8 scale per 16 values), not MXFP4.
- Do it only if Exp 2 shows you're right at a hit-rate knee where 3% of capacity matters.

### P3 — Bigger changes; need a higher-precision source

> Re-quantising **from MXFP4** stacks a second rounding on top of the first. These experiments only make sense if a BF16/FP8 source exists. The card's "both checkpoints" / "(FP8)" wording leaves this open, so check Files and versions.

#### Exp 6. Entropy-friendly 4-bit experts: rotated per-channel INT4 + ANS
- Why: with entropy coding allowed, a uniform grid + entropy coder is optimal at high resolution, within ~0.255 bit/sample of the Shannon bound (Gish–Pierce, restated in arXiv 2608.25188). Block-scaled or non-uniform 4-bit formats (MXFP4, NF4, IQ4_NL) spend that redundancy on accuracy instead, so there's nothing left for lossless coding.
- Evidence:
  - EntroLLM: tensor-level 4-bit leaves ~2.4–2.6 bits of Huffman savings vs ~0.2 for block quantisation (≤7B models).
  - Tan et al. (2606.15789): tile-level ANS tracks the Shannon bound within ~0.01–0.05 bit across bf16/fp8/int8/int4.
- Variants to compare **at equal bytes read**:
  1. Per-channel INT4 + ANS
  2. Hadamard-rotated (QuaRot R1/R2, folded offline; free for weight-only) + per-channel INT4 + ANS
  3. 0.5% dense-and-sparse outlier split (SqueezeLLM) + per-channel INT4 + ANS
- Caveat [E]: rotation and outlier removal raise code entropy (more even level usage). A Gaussian back-of-envelope gives ~2.9 bits after rotation, i.e. only ~1 bit saved. Accuracy goes up and compression goes down, so judge on (bytes, PPL, coding benchmark) together.
- Architecture risk: the computational-invariance trick behind R1 needs checking against GDP layers / shortcut MoE.

#### Exp 7. EntQuant as a ~3-bit reference point
- Float8/Int8 grid with an entropy-regularised scale fit + nvCOMP rANS, one bitstream per transformer block.
- Reported: Llama-2-70B at 3 bits: C4 PPL 5.74 vs 5.52 (bf16), between GPTQ-3bit and QuIP#-3bit. Larger drop on Llama-3.1 (8B: 8.43 → 9.74).
- Lossy and block-granular (no sub-block random access). Useful as a "what if we give up 4-bit fidelity" baseline, not the main path.

#### Exp 8. Tiered compressed expert cache ("zswap for experts")
- **Hot:** VRAM, fixed-rate INT4, used directly by kernels.
- **Warm:** VRAM leftovers + RAM, ANS-compressed; decoded on access and promoted.
- **Cold:** NVMe, ANS-compressed.
- All tiers hold the same INT4 codes, losslessly transformed, so error stays at 4-bit level regardless of tier.
- **Decode placement:** decode only *misses* on the 5060 Ti (separate CUDA stream). Never decode all active experts every token: that cost would rival the compute time.
- **CPU decode budget** [E]: an AVX2 rANS reference does ~1 G byte-symbols/s/core on an old CPU (jkbonfield rans_static). With nibble pairs as symbols that's ≈2 G weights/s/core, so a 4.5 GB/s NVMe at 2.9 bpw would need ~6 cores. That's why the dGPU (or the 660M iGPU, zero-copy in shared RAM) is the preferred decoder.
- Prerequisite: Exp 6 (MXFP4 codes don't compress, see Exp 5).

---

## 3. Suggested order

1. Exp 0 → Exp 1 → Exp 2 (one evening; produces the hit-rate curve and the VRAM budget)
2. Exp 3 and Exp 4 in parallel (biggest wins, no requantisation)
3. Exp 5 only if a few % matters at the knee
4. Exp 6 → 8 only if a higher-precision checkpoint is available, and accuracy on coding tasks holds

## 4. Open questions

- Are there BF16/FP8 weights, or only MXFP4?
- Expert shape: 2- or 3-matrix? Where do the latent down/up projections live (resident, non-routed)?
- What exactly is "shortcut MoE"? (Not documented on the card.) Could it skip expert loads for some tokens?
- Does 3-token MTP speculation increase distinct experts per verification step? (Prefetch and caching interact with this.)
- Preview weights may change before GA, so keep tooling model-agnostic (same pipeline as Qwen3.8-Flash-Next: 512 experts, top-10 + 1 shared).

---

## References

**Model / hardware**
- Mistral 5 Nano HF card — https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview (params.json in the same repo)
- Mistral release note (2026-12-17) — https://docs.mistral.ai/resources/release-notes/2026-12-17-mistral-5-nano-and-flash-public-preview
- Architecture gallery entry (32 GDP + 8 sparse MQA) — https://sebastianraschka.com/llm-architecture-gallery/models/mistral-5-nano-preview-95b-a7b/
- MXFP4 63.4 GB checkpoint write-up — https://www.orcarouter.ai/blog/nemochonk-2026-nano-what-the-repo-confirms
- NVIDIA Nemotron 3 (LatentMoE) — arXiv 2512.20856
- WD SN740 product page / Notebookcheck SDDPTQD-1T00 benchmarks
- AMD Ryzen 5 PRO 6650H specs (TechPowerUp / AMD)

**Lossless weight compression**
- DFloat11 — arXiv 2504.11651
- ZipNN (IBM) — research.ibm.com/blog/Zip-NN-AI-compression
- ZipServ — arXiv 2603.17435
- Unweight (Cloudflare) — blog.cloudflare.com/unweight-tensor-compression
- ECF8 — arXiv 2510.02676
- Heilper & Singer, lossless compression in FP8/FP4 — arXiv 2508.19263
- Pezzulli, lossless NVFP4 expert-scale compression — arXiv 2612.19178
- Tan et al., Approaching Shannon Bound with Lossless LLM Weight Compression — arXiv 2606.15789
- EntroLLM — arXiv 2505.02380
- Transforms for LLM Quantization (Gish–Pierce discussion) — arXiv 2608.25188

**Quantisation**
- EntQuant / Float8@2bits — arXiv 2601.22787
- SqueezeLLM (dense-and-sparse) — arXiv 2306.07629
- QuaRot / SpinQuant rotations (offline R1/R2 vs online R3/R4) — AMD Quark docs summary
- PolarQuant (Hadamard rotation, near-lossless Q5) — arXiv 2603.29078
- QLoRA / NF4 — arXiv 2305.14314; Yoshida, "NF4 isn't information theoretically optimal" — arXiv 2306.06965

**Expert offloading / prefetch**
- ProMoE — arXiv 2410.22134
- AdapMoE — arXiv 2408.10284
- Fate (cross-layer gate) — arXiv 2502.12224
- MoE inference optimisation survey (expert cache, Pre-gated MoE, EdgeMoE) — arXiv 2412.14219
- CPU rANS reference implementations (AVX2 decode benchmarks) — github.com/jkbonfield/rans_static (mirror: da0ka/rans_static)

---

## 5. Verified Measurements on Local Checkpoint (2026-12-22)

Measured directly on `D:\models\models\mistralai\NemoChonk-Nano-95B-A7B-Preview` (4 shards, **63.28 GB / 58.94 GiB**, **60,861 tensors**, **100.16B total params** incl. vision + MTP).

### 5.1 Tensor Inventory & Settled Architecture Facts (Exp 1)
- **Expert shape:** Confirmed **2-matrix non-gated** (`ffn_type: "squared_relu"`, clamped at 16.0): `w1` `(4096, 768)` + `w2` `(768, 4096)` = **3.342 MB (3.1875 MiB)** per expert (3.00 MiB FP4 codes + 0.1875 MiB E8M0 scales).
- **MXFP4 QAT:** Confirmed `"experts_fake_quant": "mxfp4"` in `params.json`. No higher-precision routed-expert checkpoint is on disk.
- **Shortcut MoE:** All 28 `E` sublayers are merged into the preceding `M`/`*` block index and read from the pre-attention wide-residual stream (`shortcut_moe_reader` + `shortcut_moe_pre_norm`), allowing routed MoE to overlap with GDP/MQA.
- **Exact size breakdown:**
  - Main routed experts (28 × 512, `U8` MXFP4): **47.92 GB**
  - MTP routed experts (1 × 512, `U8` MXFP4): **1.71 GB**
  - Vision encoder + projector (`BF16`, load on-demand): **3.34 GB**
  - Resident Text + MTP non-expert (`BF16` 10.15 GB + `F32` qscales/biases 0.16 GB): **10.32 GB** (GDP 3.95 GB, Embeddings 1.61 GB, LM head 1.61 GB, Shared experts 1.50 GB, Dense FFNs 0.64 GB, Sparse MQA+DSA 0.49 GB, LatentMoE proj+router 0.35 GB, MTP non-expert 0.17 GB).
- **KV cache + GDP state:** 32 GDP layers = **27 MB constant**; 8 Sparse MQA + DSA indexers (native FP8) + MTP (if FP8) = **~5.6 KB/tok** → **~0.22 GB @ 32K**, **~0.75 GB @ 128K**, **~5.6 GB @ 1M** (or ~1.15 GB @ 1M via DSA top-2048 host-RAM KV offloading).

### 5.2 Full-Checkpoint Compression Results (100% Exact Scans)
- **Resident BF16 lossless (100% of all 1,328 BF16 tensors):**
  - **DFloat11 (exponent Huffman):** Text + MTP **10.15 GB → 6.77 GB (-33.35%, saves 3.39 GB)**; all BF16 **13.49 GB → 8.99 GB (-33.36%)**. Resident non-expert VRAM drops **10.32 GB → 6.93 GB**.
  - **Byte-grouped Zstd (ZipNN):** Text + MTP **10.15 GB → 7.17 GB (-29.4%)**.
- **Routed MXFP4 experts (100% of all 14,848 experts / 49.63 GB, native Blackwell MXFP4 output):**
  - **Scales-only 2-bit Pezzulli CSF** (~90 GB/s GPU decode, 1.25% escapes, 2.41 b/s): **47.59 GB (-4.1%)**
  - **Scales-only rANS** (0.896 b/s, ~9× scale compression): **47.04 GB (-5.2%)**
  - **Full lossless (`-0.0 → +0.0` canonicalization + rANS):** **3.805 bpw → 44.43 GB (-10.5%, saves 5.19 GB)** *(0.0 dB error; checkpoint stores `+0.0` and `-0.0` equally at 5.9% each)*.
  - **Grid-preserving `±0.5 → 0` + rANS (bot-75% scales):** **3.632 bpw → 42.41 GB (-14.5%)**, 23.09 dB SQNR.
  - **Grid-preserving `±0.5 → 0` + rANS (GLOBAL):** **3.357 bpw → 39.19 GB (-21.0%, 2.64 MB/expert)**, 18.60 dB SQNR. End-to-end 72-sublayer logit test: **0.0208 nats KL**, **95.7% top-1 match** (worst rank #2), **100% `min_p=0.005` mass kept** (0.52% junk mass).
- **Lossy codecs (100% of 647 2D BF16 + 1,024 MTP matrices):**
  - **EntroPack ($E_8$ Lattice + entropy coding)** dominated all other lossy codecs with zero outlier failures (worst matrix 16.85 dB @ 3.0 bpw across all 647 BF16 matrices, beating scalar EntQuant by +0.5–0.84 dB).
  - **Plain per-channel INT4+rANS** collapsed on outlier layers (MTP `7.92 dB`, LM head `12.50 dB`, Dense FFNs `12.68 dB`); **0.5% Outlier + INT4 + rANS** fixed it (3.41 bpw, 18.40 dB).
  - **Eliminated (dead on LatentMoE):** Cross-expert SVD/merging (MoBE/D²-MoE — all 512 experts are nearly mutually orthogonal, max pairwise `|cos| = 0.0205`, mean expert = 0.3% variance); 2D neighbor context coding on FP4 codes (0.002 bits gain); training-free MXCode/PRQ VQ; Tied Trit-Planes (dominated by $E_8$).

### 5.3 Real CPU Forward-Pass Routing, Prefetching, Skipping & MTP Results
- **Layer predictability (76-tok Python trace, verified exact top-1 & 67.6% MTP acc):**
  - Early 5 MoE layers (`L5–L14`): input-token driven (`TokEmbed` = **26.7% @10 / 35.0% @20**, `L5` = **42.9% / 52.8%**).
  - Late 5 MoE layers (`L57–L66`): aligned with MTP hidden state (`L59` = **19.5% @10 / 28.5% @20**).
  - 1-layer lookahead (AdapMoE): **57.8% @10** average across all 28 layers (up to **75.3%**).
  - Consecutive-token reuse: **28.1%** avg (30–43% in mid/late layers).
- **Fermi-Dirac vs. Boltzmann/Softmax:** Grand-Canonical Fermi-Dirac ($\sigma(\beta(s_i-\mu)), \sum p_i = 10$) matched exact Canonical $Z_{10}(\beta)$ to within 0.01 nats and beat tuned Softmax by **+5.6%–8.7%** cross-layer prefetch recall (**-7.0 nats** lost entropy) on 1-layer lookahead.
- **NVMe stall simulation (14 GB GPU = 1,890 hot + 6 GB RAM = 2,270 warm, SN740 @ 4.1 GB/s, verified on 360-tok mixed markdown+bash session, 240-tok warm-up + 120-tok eval):**
  - Exact LRU plateaus at **81.6–84.9%** (`35.2–41.9 ms/tok` demand-only; dips to 79% across markdown→bash domain shift). Naive FIFO prefetch **hurt** (`43.2 ms/tok`, head-of-line blocking).
  - **Exact + FD `p ≥ 0.5` + Idle `L+2` (`±0.5 → 0`, 2.64 MB):** **24.5 ms/tok** (10.8% naive, 22.7 tok/s, 0% routing changes).
  - **MTP-Confidence-Modulated PSR** (`s_tilde = s + (d_min + (d_max-d_min)*clip(Delta_MTP/5.30, 0, 1)^gamma) * 1[cached]`, protect top-`k`, prefill `delta=0`):
    - Sweet (`0.02→0.10, g=1.5, p6`): **14.4 ms/tok** (6.3% naive, **93.1% hit**, 5.9% sub, ~29.4 tok/s single-token).
    - Strong (`0.02→0.15, g=1.5, p5`): **13.1 ms/tok** (5.7% naive, **93.9% hit**, 7.0% sub, ~30.6 tok/s single-token).
    - Max (`0.03→0.20, g=1.5, p4`): **10.9 ms/tok** (4.8% naive, **95.0% hit**, 8.5% sub, ~32.7 tok/s single-token; **~7–9 ms/tok** with confidence-gated 3-token MTP).
- **Expert skipping & miss-handling quality / KV drift (71-tok mixed prompt, worst-case every token across all 28 MoE layers):**
  - Always dropping `#9–#10` (8/10): **0.0080–0.0099 nats KL**, **97.1–97.2% top-1** (max rank #2), **99.93–100% `min_p=0.005` mass kept** (0.18–0.30% junk).
  - **PSR Boundary Substitution (`#9–#10 → resident #11–#12`, 10/10):** **Beats dropping on every metric** — **0.0074 nats KL** (`0.0058` temp-adj), **95.6% top-5**, **96.5% `min_p` Jaccard**, **0.09% junk** (2× less junk!), resolves **98% of `#9–#10` misses** with zero calibration & zero extra VRAM.
  - **MoNE Novice Fallback (`#9–#10 → 768-d mean`, 22 MB VRAM):** Virtual tie (**0.0073 nats KL**, **96.1% top-5**, $T^*=0.999$); great 0-compute fallback if no `#11–#14` neighbor is resident.
  - **Aggressive Drop `#8–#10` (7/10):** KL doubles to **0.0178 nats** (`94.4%` top-1) — safe only on `MTP conf ≥ 99%` syntax tokens.
  - **Cache note:** Global LRU pool (**84.8%**) decisively beat hard non-uniform per-layer partitioning (**76.1%**).
  - **KV/GDP drift:** Bounded (**K/V cos = 0.994–1.000**, GDP `S` cos = **0.995–0.999**); logit KL did **not** snowball (`0.013 → 0.004 nats`). Still: **never skip/substitute during prefill**; apply only to decode misses.
- **MTP calibration & aggressive quantization (`mtp_layers.0`):**
  - When `MTP min_p pool == 1` (~41% of coding tokens): **96.7% top-1 match** (max rank #2), **100.0% inside main `min_p`**, **96.4% lossless spec accept**.
  - Compressing all 512 MTP experts to **$E_8$ 2.5 bpw (1.01 GB)** kept **75.12%** accept on code (vs 75.21% exact, `0.0074` KL) and **50.08%** on hard English prose (vs 50.62% exact); **$E_8$ 2.0 bpw (0.81 GB, -53%)** kept **74.52%** on code / **49.73%** on prose (`0.029–0.042` KL, **100% `min_p` calibration** on `Pool == 1` and `Conf ≥ 95%`); **$E_8$ 1.5 bpw (0.60 GB, -65%)** still held **49.08%** on prose (KL jumps to `0.117`, making **2.0 bpw** the clean knee). At **0.81 GB**, all 512 MTP experts can stay permanently pinned in RAM and run `mtp_layers.0` (~0.14B active, ~3–4 ms) on CPU while keeping `output.weight` (1.61 GB) on GPU (6 KB transfer).
