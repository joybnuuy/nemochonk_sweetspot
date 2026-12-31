# Benchmarks, Divergence & 1M Scaling Archive

← Back to [README](../README.md) · See also: [Architecture](architecture.md) · [Building & Setup](building_and_setup.md) · [Hardware Guide](hardware_guide.md) · [Initial Research Log](../mistral5_nano_experiments.md)

**Reference Rig:** RTX 5060 Ti 16 GB (SM 12.0, OCuLink PCIe 4.0 x4) · Ryzen 5 PRO 6650H (6C/12T AVX2) · 16 GB DDR5 RAM · WD SN740 1 TB NVMe.

---

## 1. Current SM120 Engine Results (`2D-Abs8` / `Q2` + Exclusive D2H Dynamic RAM + `TC16` Prefill)

Verified live on RTX 5060 Ti 16 GB (OCuLink PCIe 4.0 x4, `10.86 GB` expert VRAM + `6.0 GB` min / `2.0 GB` dyn RAM, `V=65,536` MTP shortlist, `K=3`):

### 1.1 Live End-to-End Prefill, Decode & 6.8K OpenCode Benchmarks

| Workload / Mode | Prefill Speed | Decode Speed | Notes |
|---|---:|---:|---|
| **Balanced (`2D-Abs8 r=0.45`) — Pass 0 (9 tok / 24 dec)** | **`120.8 tok/s`** (`0.07 s`) | **`67.9 – 77.4 tok/s`** | Pure-VRAM burst after short warm prompt |
| **Balanced (`2D-Abs8 r=0.45`) — Pass 1 (71 tok Cold)** | **`35.2 tok/s`** (`2.01 s`) | **`36.72 tok/s`** | Cold cache warmup |
| **Balanced (`2D-Abs8 r=0.45`) — Pass 2 (71 tok Warm)** | **`57.0 tok/s`** (`1.25 s`) | **`39.22 tok/s`** | Warm RAM/VRAM reuse + overlapped prefetch |
| **Balanced (`2D-Abs8 r=0.45`) — Pass 3 (360 tok Warmed)** | **`30.5 – 34.2 tok/s`** | **`40.65 – 43.27 tok/s`** | `router+sync 7.86–8.02 ms`, `moe_launch 0.63–0.66 ms` (`2.3×` down) |
| **Balanced (`2D-Abs8 r=0.45`) — 6,774-tok OpenCode** | **`483 – 528 tok/s`** (`12.8–14.0 s`) | **`37.61 tok/s`** | `93.4%` VRAM hit, `5.5%` NVMe · **`KL = 0.0092 nats`** (`100%` Top-5, `99.93%` `min_p`) |
| **Max Speed (`Q2 r=0.50, protect-2`) — Pass 0 / Pass 1** | **`93.3 – 100.9 tok/s`** | **`44.50 tok/s`** | `4,257+` VRAM slots + `2,906` RAM floor |
| **Max Speed (`Q2 r=0.50, protect-2`) — Pass 2 / Pass 3** | **`59.9 tok/s`** (`1.18 s` warm) | **`43.45 – 49.95 tok/s`** | Peaks **`49.95 tok/s`** (`20.02 ms/tok`, `94.3%` VRAM hit) |

### 1.2 Isolated Blackwell SM 12.0 Kernel Microbenchmarks

| Kernel / Operation | Before | **After (Current)** | Speedup / Bandwidth | Parity / Fidelity |
|---|---:|---:|---:|---|
| **`2D-Abs8` Eviction (`evict_mxfp4_to_q3d28`)** | `131.6 µs` | **`76.0 µs`** | **`1.73×`** (SIMD + `REDUX.SYNC.OR`) | `12.37 dB` W2 SQNR |
| **`Q2` Eviction (`evict_mxfp4_to_q3q2`)** | `105.2 µs` | **`64.7 µs`** | **`1.63×`** (warp-per-row W1) | Zero-shuffle bit-planar |
| **`2D-Abs8` W2 Decode (`M=4`, `SHFL.IDX` LUT + Warp-Split)** | `4.85 µs/exp` | **`2.97 µs/exp`** | **`1.63×`** | Bit-exact vs scalar ref |
| **`Q2` W2 Decode (`M=4`, Warp-Split `(24, U, 1)`)** | `3.30 µs/exp` | **`2.41 µs/exp`** | **`1.37×`** | Bit-exact vs scalar ref |
| **`Q3` W2 Decode (`M=4`, Warp-Split `(24, U, 1)`)** | `3.22 µs/exp` | **`2.92 µs/exp`** | **`1.10×`** | `14.68 dB` SQNR |
| **`Q3` W1 Decode (`M=4`, Zero-SMEM `PRMT` `__byte_perm`)** | `6.28 µs/exp` | **`5.78 µs/exp`** | **`212.5 GB/s`** | Zero shared memory |
| **`MXFP8` Trunk GEMM (`18528×3072`, `f16x2` + 5 KB Shmem)** | — | **`371.7 / 355.2 / 335.3 / 306.6 GB/s`** | `M = 2 / 3 / 4 / 5` | `58.2 – 58.3 dB` SQNR |
| **Batched `TC16` MoE Prefill (`MXFP4`, `M=16`)** | `4 × M=4` | **`6.33 µs/exp`** | **`4.22×`** (`mma.sync.m16n8k16`) | `60.6 – 82.0 dB` parity |
| **Batched `TC16` MoE Prefill (`2D-Abs8`, `M=16`)** | `4 × M=4` | **`9.28 µs/exp`** | **`3.99×`** (`mma.sync.m16n8k16`) | `60.6 – 82.0 dB` parity |
| **Packed Verify Wave Metadata (`moe_launch`)** | `1.46 ms/tok` | **`0.63 – 0.66 ms/tok`** | **`2.3×`** (single H2D) | Exact |
| **SM120 TC Lightning Indexer (`dsa_score_i4_tiled`, 64K `T=4`)** | `202.4 µs` (v1) / `13.8 µs` (FP8) | **`13.6 µs`** (`-45%` VRAM BW) | **`14.9×`** (FP16 magic-bias + `mma`) | `25.1 dB` Score SQNR · **`0.0099` 65K KLD** |
| **Multi-SM Split-16 `float4` `dsa_topk` (512K `T=4`)** | `542.3 µs` (4-block) | **`121.1 µs`** | **`4.48×`** (`__match_any_sync`) | **100% Exact Top-2048** |
| **FlashDecoding Split-K=4 Native FP8-K Sparse MQA (`T=4`)** | `394.1 µs` | **`103.7 µs`** (`-47%` H2D) | **`3.80×`** (`10,240`-slot Delta Cache) | `92.2 dB` SplitK parity · `30.8 dB` vs BF16 |
| **1-Fork Tree Speculation (`Top2-ID2 + GDP + Dense-MQA`)** | — | **`0` extra MTP calls** | **`+13.7%`** live decode | **100% Bit-Exact** |

### 1.3 Long-Context DSA, 1-Fork Tree Speculation, Cold-Start 32K Prefill & Rebuilt `Max Speed`

Verified on real `65,484`-token `longctx_32k.txt`, `6,497`-token `code_4k.txt`, and `4,045`-token `prompt_opencode_4k.txt` (2 turns × 160 tok = `318` decode tokens):

| Experiment / Preset | Metric | Baseline | **New Result** | Delta / Fidelity |
|---|---|---:|---:|---|
| **1-Fork 2nd-Rank Tree Speculation (`K=3`, Balanced)** | 4K Multi-Turn Decode (`318` tok) | `32.73 tok/s` (`2.01 tok/step`) | **`37.22 tok/s`** (`2.30 tok/step`, Turn 2 **`44.37`**) | **`+13.7%`** · `25–40%` rescue · **100% deterministic parity** (`0.0000` KLD) |
| **SM120 TC-DSA + Split-K + GPU Delta Cache (`mb=16`)** | `65,484`-tok Cold Prefill (Balanced, `W=4K/8K`) | `235.0 s` (`278.7 tok/s`) | **`177.10 s`** (`369.8 tok/s`) | **`-57.9 s` (`+32.7%`)** · `KL_mean = 0.0094`, `Top-5 = 100.0%` |
| **+ Fused Direct-Pinned Cold-Start (`W=32K`, 2 sweeps)** | `65,484`-tok Cold Prefill (Balanced) | `175.82 s` (Fused `W=8K`) | **`168.50 s`** (`388.6 tok/s`, **`+39.5%`** vs 235s) | **`-35%` evictions** (`19,945 → 12,935`), `-23%` stall, `KL = 0.0109` |
| **+ 512K Stack (`INT4 k_idx` + `10K` FP8-K Cache + `Split16` TopK)** | `65,484`-tok Cold Prefill + KLD (Balanced) | `168.50 s` (`388.6 tok/s`) | **`155.85 s`** (**`420.2 tok/s`**) | **`-12.65 s` faster** · **`KL_mean = 0.0099`**, `Top-1 = 96.9%`, **`Top-5 = 100.0%`** |
| **Rebuilt `Max Speed` (`Q2 0.70`, `4,655` sl, `k=9`, `dsa=1024`)** | 4K Multi-Turn Decode (`318` tok) | `32.08 tok/s` (old Max Speed) | **`44.78 tok/s`** (Turn 2 **`53.33 tok/s`**) | **`+39.6%` vs old Max Speed** / **`+30.1%` vs Balanced** · `code_4k KL = 0.0268` |
| **Rebuilt `Max Speed` (`Q2 0.70`, `k=9`, `dsa=1024`)** | `65,484`-tok Cold Prefill + KLD | `235.0 s` (baseline) | **`133.69 s`** (**`489.8 tok/s`**) | **`1.76×` faster** · `KL_mean = 0.0289`, `Top-1 = 93.8%`, **`Top-5 = 100.0%`** |

*(Why `k=9` beat `k=8`: dropping the 10th weakest tail expert preserves `~60%` MTP acceptance with the `k=10` drafter (`44.78 tok/s`, `KL = 0.0268`), whereas `k=8` dropped MTP acceptance to `48–55%` and ran slower at `41.05 tok/s` with `KL = 0.0377`.)*

---

## 2. Historical v1 Baseline (`Q3` + 1,400-Slot Static MX4A RAM)

| Operation | Measured Speed | Latency (TTFT / Turn) | Notes |
|---|---:|---:|---|
| **Cold Startup** (PTX cached) | — | **`~8.4 – 9.2 s`** | Disk `tok_emb` LRU + MXFP8 trunk upload |
| **Cold Prefill (`4,045` tok)** | **`248 – 256 tok/s`** | **`15.8 – 16.3 s`** | 8K-windowed Layer-Major (`8.1×` faster than chunk-major) |
| **Cold Prefill (`7,116` tok)** | **`298 – 304 tok/s`** | **`23.5 – 23.9 s`** | Peak single-window efficiency (`8.9×` faster than chunk-major) |
| **Cold Prefill (`17,896` tok)** | **`263.5 tok/s`** | **`67.9 s`** | Multi-window + SplitZip-BF16 cold archival (`9.0 MB` RAM) |
| **Turn 2+ Cached Delta (`24–64` tok)** | — | **`1.1 – 1.4 s`** | `17,896 / 17,920` cached in `1.35 s` via 27.7 MB GDP checkpoint |
| **4K OpenCode Decode (v1 Async Q3)** | **`28.95 tok/s`** avg | **`31.26 tok/s`** Turn 3 | `89.7%` Turn-3 VRAM hit (`55.4%` 4b + `34.3%` Q3) |
| **8K OpenCode Decode (v1 Async Q3)** | **`28.58 tok/s`** avg | **`33.08 tok/s`** Turn 3 | `89.0%` Turn-3 VRAM hit (`62.9%` 4b + `26.1%` Q3) |
| **18K Warm Turn-2 Needle Recall** | **`28.75 tok/s`** | `1.35 s` delta prefill | Verbatim recall of `"AZURE-FALCON-7492"` from cold SplitZip RAM |

---

## 3. Exact Logit Divergence & Fidelity Metrics

Measured via 96-step exact teacher-forced evaluation (`eval_kl_reference`) against **Pure 4-bit MXFP4 Exact (`--no-psr`, `b=1` dense BF16 KV)** on real 4K–8K OpenCode Rust/CUDA code-review sessions.

| Configuration | Context / Mode | `KL_mean` (nats) | Eff. PPL (`e^KL`) | `KL_p95` | `KL_max` | Top-1 % | Top-5 % | `min_p=0.005` Kept | `min_p=0.005` Junk |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Self-KL Floor* (`Pure 4b --no-psr`, `b=4` vs `b=1`) | 4K Dense | `0.0006` | `1.0006×` | `0.0033` | `0.0069` | `100.0%` | `100.0%` | `99.97%` | `0.03%` |
| *Ultra-Fidelity* (`Pure 4b + RS-LRFU + PSR`) | 4K–8K Dense | `0.0032 – 0.0034` | `1.0033×` | `0.0173 – 0.0229` | — | `97.9%` | `100.0%` | `99.97%` | `0.05%` |
| **Q3 Fidelity (`Q3 r=0.45 + SplitZip + FP8-V`)** | **4K Dense (`1M` stack)** | **`0.0065`** | **`1.0065×`** | **`0.0319`** | **`0.0591`** | **`96.9%`** | **`100.0%`** | **`99.98%`** | **`0.17%`** |
| **Q3 Fidelity (`Q3 r=0.45 + SplitZip + FP8-V`)** | **8K Sparse (`dsa=2048`)** | **`0.0074`** | **`1.0074×`** | **`0.0342`** | **`0.0840`** | **`94.8%`** | **`100.0%`** | **`99.99%`** | **`0.15%`** |
| **Balanced Default (`2D-Abs8 r=0.45 + SplitZip`)** | **6.8K OpenCode** | **`0.0092`** *(0.0077 dense)* | **`1.0092×`** | **`0.0341`** | — | **`94.8%`** | **`100.0%`** | **`99.93%`** | **`0.18%`** |
| *(Superseded)* 2-bit E8P Hybrid (`wild r=0.60, up=8`) | 4K–8K Dense | `0.0150 – 0.0166` | `1.016×` | `0.0801 – 0.0886` | `0.2318` | `96.9–99.0%` | — | `99.88%` | `0.07–0.15%` |

### 3.1 Multi-Domain KLD & Top-1 Suite (Unsloth-Protocol Comparison)

Measured across **4 domains** (`Code` `6,497` tok, `Math` `5,205` tok, 8-language `Multilingual` `3,756` tok, and `Long Context 64K` `65,484` tok with SplitZip-BF16 K + FP8 V + Native DSA `top-2048`), `96` greedy trajectory steps per domain (`384` positions/preset, `b=4` verify batches) against our exact **Pure-4b MXFP4 + MXFP8 + Lossless SplitZip-BF16 K (`--no-psr`)** reference. All prompts are sized so `28–44%` of decode expert hits actively execute from the warm evicted slab (`7.4K–21.1K` evictions). Shown alongside Unsloth's published `NemoChonk-Nano-95B-A7B-Preview-GGUF` Dynamic quant table (evaluated against `UD-Q8_K_XL` lossless reference on Unsloth's 300-prompt suite):

| Engine / Quant | Disk / Memory Requirement | Avg Top-1 | **Avg KLD** | Code Top-1 *(KLD)* | Math Top-1 *(KLD)* | Multilingual Top-1 *(KLD)* | Long Ctx Top-1 *(KLD)* |
|---|---|---:|---:|---:|---:|---:|---:|
| *Unsloth `UD-IQ2_XXS`* | `26.76 GB` (`32 GB` RAM) | `81.84%` | `0.2286` | `89.2%` | `91.7%` | `77.6%` | `82.3%` *(32K)* |
| *Unsloth `UD-Q2_K_XL`* | `38.33 GB` (`48 GB` RAM) | `91.27%` | `0.0512` | `94.6%` | `96.5%` | `89.4%` | `90.9%` *(32K)* |
| *Unsloth `UD-IQ3_XXS`* | `41.40 GB` (`48 GB` RAM) | `92.19%` | `0.0418` | `95.3%` | `96.9%` | `90.5%` | `91.9%` *(32K)* |
| *Unsloth `UD-Q3_K_XL`* | `49.91 GB` (`48–64 GB` RAM) | `96.28%` | `0.0081` | `98.0%` | `98.5%` | `95.4%` | `95.9%` *(32K)* |
| *Unsloth `UD-Q4_K_XL`* | `53.38 GB` (`64 GB` RAM) | `98.28%` | `0.0016` | `99.0%` | `99.2%` | `98.0%` | `98.0%` *(32K)* |
| *Unsloth `UD-Q8_K_XL`* | `58.02 GB` (`64+ GB` RAM) | *Ref* | *0.0000* | *Ref* | *Ref* | *Ref* | *Ref* |
| **`nemochonk-rs` Max Speed (`Q2 r=0.50`)** | **`41.9 GiB` · `16+16 GB`** | **`96.60%`** | **`0.0150`** | `95.8%` *(0.0159)* | `95.8%` *(0.0040)* | **`97.9%`** *(0.0240)* | `96.9%` *(64K, 0.0159)* |
| **`nemochonk-rs` Balanced (`2D-Abs8 r=0.45`)** | **`41.9 GiB` · `16+16 GB`** | **`97.40%`** | **`0.0097`** | `95.8%` *(0.0095)* | **`99.0%`** *(0.0024)* | `95.8%` *(0.0164)* | **`99.0%`** *(64K, 0.0107)* |
| **`nemochonk-rs` Q3 Fidelity (`Q3 r=0.45`)** | **`41.9 GiB` · `16+16 GB`** | **`96.08%`** | **`0.0086`** | `94.8%` *(0.0093)* | `95.8%` *(0.0022)* | **`97.9%`** *(0.0130)* | `95.8%` *(64K, 0.0101)* |
| **`nemochonk-rs` Ultra-Fidelity (`Pure 4b+PSR`)** | **`41.9 GiB` · `16+16 GB`** | **`97.68%`** | **`0.0030`** | `96.9%` *(0.0032)* | **`99.0%`** *(0.0010)* | `96.9%` *(0.0041)* | `97.9%` *(64K, 0.0038)* |

> **Notes:** Across all 16 `nemochonk-rs` runs (`1,536` steps), **Top-5 agreement was `100.0%`** and **`min_p=0.005` mass kept was `99.82–99.98%`**. Unsloth's numbers come from their separate 300-prompt suite (`32`-tok greedy) while ours use 4 long prompts (`96`-tok greedy, `64K` long context), so individual-domain Top-1 has `~1%` step granularity while Avg KLD directly compares drift against the native MXFP4+MXFP8 checkpoint.
>
> **5-Domain Check (+ Dedicated `CJK 3.8K` Suite — Korean, Japanese, Simplified/Traditional Chinese classical + technical + dialogue):** Re-verified on the current 512K stack (`INT4 k_idx + 10K FP8-K cache`, 96 greedy steps/domain):
> - **Balanced (`2D-Abs8 r=0.45`):** `Code = 0.0081`, `Math = 0.0027`, `Multilingual = 0.0168`, **`CJK = 0.0106`** (`p95 = 0.0270`, `Top-1 = 94.8%`, `Top-5 = 100.0%`), `65K LongCtx = 0.0099` → **5-Domain Avg `KL = 0.0096 nats`, `Top-1 = 96.26%`, `Top-5 = 100.0%`**.
> - **Q2-Fast (`Q2 r=0.50, k=10`):** `Code = 0.0140`, `Math = 0.0043`, `Multilingual = 0.0188`, **`CJK = 0.0182`** (`Top-1 = 95.8%`, `Top-5 = 100.0%`) → **4-Domain Avg `KL = 0.0138`, `Top-1 = 96.35%`**.
> - **Max Speed (`Q2 r=0.70, k=9, dsa=1024`):** `Code = 0.0266`, `Math = 0.0096`, `Multilingual = 0.0382`, **`CJK = 0.0416`** (`Top-1 = 90.6%`, `Top-5 = 99.0%`) → **4-Domain Avg `KL = 0.0290`, `Top-1 = 92.20%`**.

### 3.2 Component SQNR & Compression Verification
- **On-GPU `Q3-H32-g128` Eviction Quant:** **`14.68 dB`** SQNR (`18.4%` Rel-L2, `0.085 ms` unvectorized on RTX 5060 Ti, async on `transfer_stream`) vs offline `E8P-512` 2-bit's `10.49 dB` (`29.9%` Rel-L2, `17.93 ms` online) — **`2.6×` lower MSE**, `0 GB` extra SSD, `0` upgrade reads.
- **Real NemoChonk `SplitZip-BF16 K` Ratio:** **`1.326×`** (`16,384 KB → 12,355 KB` across 8 MQA layers × 4,096 real tokens), **100% bit-exact lossless**.
- **Overflow `FP8(g32) K` Demotion (`>256K`):** **`>30 dB`** SQNR (`69,632 B/page`, `-29.4%` vs SplitZip-BF16 K).
- **16-Token Coarse DSA Pre-Filter (`>256K`):** `0` exact upper-bound violations across 16,384 keys, buried single-token needle ranked **#1 / 1,024 blocks**, **`98.4%` (63/64)** top-64 recall in top 12.5% of blocks.

---

## 4. Full `4K → 1,048,064` (1M) Context Scaling Curve

### 4.1 Evolution Across All 1M Stack Iterations (`bench-ctx` live decode/point)

| Context | **v1 Baseline** (`SplitZip + 168KB swap`) | **v3** (`+16-tok Coarse + QD=12`) | **v5** (`+TC-DSA + SplitK + 6K BF16 Cache`) | **v8 Current (`528K INT4 k_idx + INT4-V + 10K FP8-K + Split16 TopK`)** | Mix/DSA (`ms/tok`, v1 → v5 → Now) |
|---:|---:|---:|---:|---:|---:|
| **4K** | 30.85 | 28.23 | 33.46 | **54.13 tok/s** | 0.33 → 0.50 → **0.13** |
| **8K** | 23.12 | 28.95 | 56.05 | **46.53 tok/s** | 0.38 → 0.12 → **0.20** |
| **16K** | — | 17.20 | 60.06 | **63.69 tok/s** | 5.27 → 1.76 → **1.26** |
| **32K** | 25.06 | 18.95 | 47.85 | **53.86 tok/s** | 9.08 → 2.98 → **2.56** (**3.5×**) |
| **64K** | — | 16.26 | 58.15 | **41.59 tok/s** | 9.06 → 3.05 → **3.53** |
| **128K** | 17.77 | 20.38 | 56.77 | **38.73 tok/s** *(v7)* | 18.63 → 3.57 → **4.52** |
| **256K** | 12.65 | 16.14 | 14.54 *(53.25 v4)* | **28.25 tok/s** *(v6)* | 33.06 → 15.37 → **6.46** (**5.1×**) |
| **384K** | 11.95 | 14.49 | 27.23 | **36.21 tok/s** *(v6, 0 MB swap!)* | 50.77 → 19.15 → **9.47** (**5.4×**) |
| **512K** | 4.51 | 10.59 | 15.78 *(309M swap)* | **29.72 tok/s (`0 MB` swap!!)** | 179.57 → 30.25 → **9.93** (**18.1× vs v1, 3.05× vs v5!**) |
| **768K** | 2.08 | 9.25 | 11.60 *(1,397M swap)* | **16.97 tok/s** *(843M swap)* | 441.37 → 47.42 → **33.45** (**13.2×**) |
| **1M (1,048,064)** | **0.89** | **6.94** | **12.75** *(2,483M swap)* | **15.48 tok/s (`17.4×` vs v1, 1,929M swap!)** | 1,067.25 → 50.93 → **35.97** (**29.7×**) |

### 4.2 Complete v8 Per-Token Latency & Memory Breakdown (`--vram-headroom-gb 0.85`, 0 MB Swap up to 512K!)

| Context | DecTPS | `ms/tok` | Mix/DSA | RtrSync | FetchW | VRAM (GB) | KV RAM (MB) | KV Swap (MB) | `k_idx` V+R (MB) | MTP % |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **4,096** | **54.13** | 18.48 | 0.13 | 9.26 | 4.07 | 15.85 | 0 | 0 | 9 + 0 | 69.0 |
| **8,192** | **46.53** | 21.49 | 0.20 | 11.37 | 4.49 | 15.86 | 0 | 0 | 9 + 0 | 67.2 |
| **16,384** | **63.69** | 15.70 | 1.26 | 7.08 | 2.35 | 15.95 | 1 | 0 | 18 + 0 | 66.1 |
| **32,768** | **53.86** | 18.57 | 2.56 | 7.36 | 3.82 | 15.97 | 84 | 0 | 36 + 0 | 74.1 |
| **65,536** | **41.59** | 24.04 | 3.53 | 8.47 | 6.32 | 16.01 | 248 | 0 | 72 + 0 | 65.5 |
| **131,072** | **25.57** | 39.11 | 5.87 | 11.03 | 14.92 | 16.09 | 577 | 0 | 144 + 0 | 43.3 |
| **262,144** | **22.54** | 44.36 | 8.07 | 12.28 | 15.85 | 16.27 | 1,234 | **0** | 297 + 0 | 34.8 |
| **393,216** | **36.21** *(v6)* | 27.62 | **9.47** | 6.86 | 6.21 | 16.27 | 1,549 | **0** | 297 + 0 | 72.7 |
| **524,288** | **29.72** | 33.65 | **9.93** | 9.45 | 6.99 | 16.27 | 1,800 | **0** | **297 + 0** | 40.0 |
| **786,432** | **16.97** | 58.93 | **33.45** | 9.20 | 8.71 | 16.31 | 1,800 | 843 | 353 + 111 | 38.9 |
| **1,048,064** | **15.48** | 64.58 | **35.97** | 10.00 | 10.22 | **16.34** | 1,800 | 1,929 | 353 + 286 | 32.0 |

---

## 5. Historical Ablation Summary: Why We Dropped Static 2-Bit E8P

Across **118 long-context GPU runs** (70 initial hybrid/pure-4b runs + 48 Option B+C verification runs):
1. **Static 2-bit `wild` (`up=8`) was strictly dominated:** `KL = 0.0150–0.0166` (2.5× worse than Q3), wasted `849–940` 1.5× SSD upgrade reads per session (`2.6–3.0 GB` extra NVMe traffic), required a `22.7 GB` companion file, and started every decode session with its 2-bit slab 100% empty after prefill.
2. **Real Expert Trace Structure (`133,700` 4K records / `224,420` 8K records):**
   - `97.3–97.6%` of decode experts are already touched during prefill (making Layer-Major prefill + warm Q3 eviction ideal).
   - **Per-layer entropy skew is huge:** Early lexical layers (`L5/L7/L14`) touch `455–475 / 512` experts (`H = 8.23` bits), whereas deep semantic layers (`L39/L52`) touch only `174–176` (`H = 5.81` bits, top-98 = `97.9%` coverage). `RS-LRFU-Bypass` prevents lexical cold misses from evicting deep semantic residents.
   - **RAM cache must stay strictly exclusive:** Making the 1,400-slot RAM cache inclusive collapsed RAM hits from `6.27% → 0.88%` and nearly doubled NVMe misses.

### 5.1 Research Memo: Character-Invariant BPE Token Jiggling (Tested & Rejected)
- **Hypothesis:** Splitting canonical BPE tokens into byte-identical subword pairs (`bytes(A) + bytes(B) == bytes(t)`) or applying BPE-dropout to repeated prompt spans might break induction-head copy locks without altering output text (avoiding path corruption like `rm -rf / home`).
- **Live `NemoChonk-Nano-95B` Findings** (3× repeated technical-article prompt + `"Do NOT repeat; write DONE:"`, plus verbatim `rm -rf` path test):
  - **Canonical BPE baseline** cleanly obeyed the stop instruction (`0 / 81` copied chars).
  - **Prompt-side BPE-dropout** (`p = 0.35 / 0.75 / 1.00`) *induced* verbatim copy loops (`105 / 394` chars at `p = 0.35`, **`432 / 432` chars at `p = 0.75` with `p1 = 0.9917`**, and stuttering at `p = 1.00`) by pushing instruction-following attention heads off-distribution.
  - **Decode-side half-split (`A`)** yielded `0 / 17` (`0%`) clean `B` completions and injected space/character typos (`"ver batim"`, `"z ero"`). Even **100% byte-invariant full-split (`[A, B]`)** caused off-distribution double-letter typos on the following token (`"verbatiim"`).
- **Conclusion:** Never perturb BPE boundaries to fight repetition; use **Mode-Aware DRY** (`Thinking` / `Normal` prose only, assistant-only span index, `allowed_len = 24`, **zero logit mutation inside `ToolArgs`**) instead.

### 5.2 Research Memo: Small-Model "Vibe Mode" + 95B Batched Saneness Checking (Tested & Rejected for Streaming Decode)
- **Hypothesis:** Run a tiny drafter model alongside 95B `NemoChonk` so the small model blasts out long draft chunks (`64–256` tokens) while 95B acts as a batched `TC16` **Saneness Checker** (`min_p` or sliding-window 8-token mean logit-gap), intervening only when the drafter drifts or hallucinates.
- **Hardware & Drafter Benchmarks** (RTX 5060 Ti 16 GB SM 12.0 + Ryzen 5 PRO 6650H 6C/12T AVX2, `llama.cpp b13729` CUDA 13.5):
  - **CPU-only drafters cannot outrun 95B + MTP** on ~22–24 GB/s laptop DDR5: `Granite-4.0-H-Tiny` (7B-A1B `Q4_0`, `3.69 GB`) hit `27.5 tok/s`; `Qwen3.5-0.8B-Q4_K_M` hit `36.4` / `24.2 tok/s` (`d=0` / `d=4096`); `LFM2.5-1.2B-Instruct-QAD-Q4_0` hit `30.2` / `21.4 tok/s`.
  - **GPU-resident tiny drafters** fly on GDDR7 while costing only `~275–325` hot expert slots out of `3,946`: `Qwen3.5-0.8B` (`497 MiB`) hit **`476.3`** / **`438.3 tok/s`** (`pp512 = 22,809 tok/s`); `LFM2.5-1.2B-Instruct` (`661 MiB`) hit **`487.3`** / **`458.5 tok/s`** (`pp512 = 21,516 tok/s`).
- **Live End-to-End 95B Saneness Checker Results** (progressive early-exit verification `32→64→128→256`, AIMD chunking, async overlapped drafting, and MTP K=3 + 1-Fork accelerated 95B corrections):
  - **Rust Lock-Free SPSC Ring Buffer (`384` tok):** Standalone 95B + MTP K=3 + 1-Fork = **`35.55 tok/s`** (cold start; `40–53 tok/s` warm, 100% 95B quality). Optimized `LFM2.5-1.2B` Vibe hit **`20.41 tok/s`** strict (`min_p=0.02`, `40.5%` accepted, 10 interventions) and **`22.33 tok/s`** windowed (`gap=2.5`, `44.3%` accepted, 4 interventions; caught `RefCell` attempt → forced `UnsafeCell`). `Qwen3.5-0.8B` was strictly weaker (`9.40 tok/s` strict at `9.5%` acceptance; loosening to `gap=3.5` reached `61.22 tok/s` only by accepting non-compiling `Arc<RefCell<AtomicUsize>>` and repetition loops).
  - **Technical Prose / TCP Congestion Control Tutorial (`512` tok):** Standalone 95B + MTP K=3 + 1-Fork = **`31.05 tok/s`** (cold start). Optimized `LFM2.5-1.2B` Vibe hit **`12.09 tok/s`** strict (`min_p=0.02`), **`15.82 tok/s`** (`gap=2.2`), and **`28.21 tok/s`** (`gap=2.8`, **`82.1%` accepted**, `0.37 s` draft wait, 3 interventions—including catching LFM2.5 claiming packet loss `" raised"` `cwnd` instead of `" hal"`ving it).
- **Root Cause (MoE Batch-Size Physics on 16 GB VRAM):**
  - Native **MTP K=3 + 1-Fork (`B = 1..4`)** touches only `~10–18` unique experts per layer, preserving an **87–91% hot VRAM hit rate** at `31–53 tok/s` with 100% lossless 95B distribution.
  - Verifying `54–145`-token Vibe chunks activates **`~90–115` unique experts per layer** at once, thrashing the 16 GB VRAM cache into RAM/NVMe and capping raw 95B verification at **`28–53 tok/s`** (`12.59 s` verify alone on the `82.1%`-accepted prose run).
  - Bulk `~400 tok/s` Layer-Major prefill only amortizes all 128 experts at **`B >= 1,024–4,096` tokens**.
- **Conclusion:** Keep native **MTP K=3 + 1-Fork** for interactive streaming decode; cross-model Vibe Mode only makes mathematical sense as an **offline 1,000+ token draft-then-audit pass**, not streaming generation.

### 5.3 Head-to-Head Routing & Caching Comparison (`Code / Math / Multilingual / CJK`, `96` Steps Each)

Comparing **Legacy PSR**, **Clamped PSR + Jaccard PI Dampener**, **Grand Canonical $\alpha$-Statistics Dynamic-$k$**, **Static $k=9$**, and **OXIL/HYPREX-style Early-Layer Pinning (`--pin-early-layers 3`)** against the exact Pure-4b Bit-Exact baseline on RTX 5060 Ti 16 GB:

| Method / Config | Avg $k$ | Spread $\Delta\bar{k}$ | **4-Dom Avg KL** | Code KL | Math KL | Multi KL | **CJK KL** | Top-1 | Top-5 | EvalTPS | VRAM % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **🏆 New Default: $S^{767}$ Spherical Waterfill ($w_L p_i^2 k_{\text{IPR}} \ge \lambda_t$) + Barostat (`k*=8.8`, zero-calib `expnorm`)** | **`8.79`** | **`0.05`** | **`0.0095`** | `0.0108` | `0.0029` | `0.0149` | **`0.0094`** | **`96.62%`** | **`100.0%`** | **`40.1`** | `78.8%` |
| Hybrid $S^{767}$ Waterfill + IPR Floor (`c=0.85`) + Barostat (`k*=8.8`, `expnorm`) | `8.79` | `0.05` | `0.0097` | `0.0103` | `0.0032` | `0.0142` | `0.0109` | **`96.62%`** | `100.0%` | `39.9` | `78.7%` |
| Pure Anderson IPR + Barostat (`k*=8.8`, `expnorm`) | `8.79` | **`0.03`** | `0.0100` | `0.0107` | `0.0027` | `0.0145` | `0.0120` | `96.10%` | `100.0%` | `40.1` | `78.8%` |
| Pure Anderson IPR + Barostat (`k*=8.8`, empirical $w_L$) | `8.79` | `0.03` | `0.0094` | `0.0115` | `0.0028` | `0.0132` | `0.0102` | `96.62%` | `100.0%` | `40.0` | `78.8%` |
| Pure Anderson IPR (`c=1.02`, zero calibration / uniform) | `8.46` | `0.23` | `0.0103` | `0.0102` | `0.0038` | `0.0153` | `0.0121` | `95.05%` | `100.0%` | `40.4` | `78.5%` |
| Hybrid $S^{767}$ Waterfill + IPR + Barostat (`k*=8.5`) | `8.16` | `0.06` | `0.0131` | `0.0145` | `0.0058` | `0.0196` | `0.0126` | `95.58%` | `100.0%` | **`41.3`** | `78.3%` |
| GC $\alpha$-Statistics (`g=0.12, a=-0.25, b=1.0`) + PI PSR | `9.23` | `0.19` | `0.0099` | `0.0107` | `0.0027` | `0.0148` | `0.0113` | `96.10%` | `100.0%` | `38.7` | `79.0%` |
| Clamped PSR (`dmax=0.16`) + Jaccard PI (Fixed `k=10`) | `10.00` | — | `0.0093` | `0.0088` | `0.0026` | `0.0149` | `0.0108` | `96.10%` | `100.0%` | `37.8` | `79.7%` |
| Legacy Undamped PSR (`dmax=0.20`, no PI, Fixed `k=10`) | `10.00` | — | `0.0095` | `0.0095` | `0.0024` | `0.0157` | `0.0103` | `95.83%` | `100.0%` | `42.3` | `82.2%` |
| Static `moe_active_k = 9` (PI + `dmax=0.16`) | `9.00` | — | `0.0141` | `0.0122` | `0.0041` | `0.0206` | `0.0196` | `94.80%` | `100.0%` | `39.5` | `79.2%` |
| **HYPREX Early-Layer Pin-3** + `2D-Abs8` (`k=10`) | `10.00` | — | `0.0090` | `0.0110` | `0.0031` | `0.0123` | `0.0097` | `95.58%` | `100.0%` | `37.0` | `79.3%` |
| **HYPREX Pure-4b Pin-3** (0-ULP slab, no eviction quant) | `10.00` | — | `0.0024` | `0.0024` | `0.0008` | `0.0041` | `0.0023` | `97.40%` | `100.0%` | `30.2` | `73.5%` |
| **Our Pure-4b Unweighted `RS-LRFU`** (0-ULP, no pinning) | `10.00` | — | `0.0026` | `0.0020` | `0.0011` | `0.0044` | `0.0027` | **`97.95%`** | `100.0%` | `29.8` | `73.5%` |

- **Key Takeaways:**
  1. **Anderson Localization IPR + PI-Frozen Online Barostat (`k* = 8.8`) wins the Pareto crown:** matches Fixed `k = 10` KL (`0.0094` vs `0.0093`) with **higher Top-1 (`96.62%` vs `96.10%`)** and **`+2.2 tok/s` faster decode (`40.0` vs `37.8 tok/s`)**, while beating Static `k = 9` by **`-33.3%` lower KL (`-48%` on CJK!)**, **`+1.82%` higher Top-1**, and faster speed using *fewer* active experts (`8.79` vs `9.00`) — and locks $\bar{k}$ across all 4 domains within a **`0.03`** spread (`8.78–8.81`)!
  2. **28-Layer Empirical KL Probe (`--probe-layer-kl`) reveals Inverted Sensitivity:** On NemoChonk-95B, dropping 2 tail experts hurts **`moe[18]` (`L45` phase jump, `1.32×`)** and **`moe[27]` (`L66`, `1.44×`)** nearly `2×` more than the Regime I valley (`moe[5]` `L16 = 0.75×`). IPR automatically allocates `9.4–10.0` experts to early (`L5–L14`) & loud deep (`L45–L66`) layers while dropping localized middle layers (`L16, L21, L25, L36`) to `4.5–7.2` experts!
  3. **Unweighted `RS-LRFU` + `2D-Abs8` beats HYPREX Early-Layer Pinning:** pinning early high-entropy layers `L0–L2` in `2D-Abs8` degraded Top-1 (`96.62% → 95.58%`) and speed (`40.0 → 37.0 tok/s`), while omitting eviction requantization (0-ULP Pure-4b) cost **`-9.8 tok/s` (`-24.5%`)**.

### 5.4 Direct CPU AVX2 Warm-RAM Execution & 2-Phase GDP Prefill A/B (`--ram-min-gb 2.0`)

Verified on RTX 5060 Ti 16 GB (OCuLink PCIe 4.0 x4) + Ryzen 5 PRO 6650H (6C/12T AVX2) + 16 GB DDR5 across both the 4-domain KL suite (`Code / Math / Multilingual / CJK`, 96 exact steps each) and live 2-turn `code_4k.txt` decode (`318` generated tokens):

| Configuration | Hot VRAM | 4-Dom Avg `KL` | 4-Dom `Top-1` *(Top-5)* | 4-Dom `EvalTPS` | **Live 2-Turn Decode (`code_4k`)** | Turn-2 NVMe % | Turn-2 Stall |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline** (`MXFP8 GDP + GPU-H2D RAM`) | `3,888` sl | `0.0110` | `94.80%` *(100%)* | `40.1 tok/s` | `28.28 tok/s` (`35.36 ms/tok`) | `12.4%` | `15.58 ms/tok` |
| **🏆 New Default (`MXFP8 GDP + CPU AVX2 RAM Experts`)** | `3,888` sl | **`0.0100`** (**`-9.1%`**) | **`95.85%`** *(100%)* | **`40.9 tok/s`** | **`31.14 tok/s`** (**`+10.1%`**) | **`8.2%`** (**`-34%`**) | **`7.38 ms/tok`** (**`-52.6%`**) |
| *(Evaluated & Dropped)* `RHT-128 NVFP4 GDP + CPU AVX2 RAM` | `4,198` sl | `0.0146` *(65K: `0.0225`)* | `95.83%` *(100%)* | `43.0 tok/s` | `32.84 tok/s` | `7.1%` | `6.89 ms/tok` |

- **Why CPU AVX2 RAM Experts won strictly:** Running `3,264` Turn-2 warm RAM hits directly on Ryzen 6650H (`cpu_warm.rs`, `66.7–67.0 dB` GPU parity across `Q3`/`Q2`/`2D-Abs8`) inside the GPU `ver_body` mixer window eliminated OCuLink H2D transfers and warm VRAM evictions — improving speed, NVMe wear, KLD, and Top-1 simultaneously.
- **Why RHT-128 NVFP4 GDP was dropped:** While it freed `847 MB` VRAM (`+310` slots, `+5.5%` decode), double-quantizing `MXFP8 → NVFP4` compounded error in GDP recurrent state `S` (`+0.0046` 4K KLD, `+0.0079` 65K KLD) and added ~600 lines of extra kernel maintenance for marginal gain.

### 5.5 Lossless `E3FLIP-7B` + `Delta-E8M0` Trunk Compression & Zero-Sync L1-`X16` 2×2 A/B (`0.0000` KLD)

In OCP FP8 E4M3FN (`[s | e3 | e2..e0 | m2..m0]`), bit 6 (`e3`) is `1` for `~98.8%` of normal trunk + `lm_head` weights. **`E3FLIP-7B`** drops only bit 6 into a single fixed-stride 7-bit SWAR stream + a tiny `~1.2%` sparse `u16` flip list (auto-gated at `>= 5%` savings so high-entropy outlier `shared_w2` / `dense.w2` layers stay Raw), paired with **`Delta-E8M0`** 2b/4b scale packing, zero-sync L1-`X16` split `m1`/`m4` decode kernels (breaking the `448 GB/s` GDDR7 wall at **`453.5 GB/s`** raw-eq on `lm_head_full`), and **`12.6 MB` L2-hot strip decompress → `TC32`** prefill (`0 B` extra scratch by reusing idle `ws.dsa_scores`).

Verified across **3 interleaved live rounds** on `code_4k.txt` (`6,524` prefill tok + `2×160` decode tok, Balanced `2D-Abs8 r=0.45`):

| 2×2 Config (`E3FLIP × Delta-E8M0`) | Trunk VRAM Saved | Hot VRAM Slots | Prefill (`6.5K`) | **Live 2-Turn Decode** | Turn-2 Decode | T2 `lm` / `rtr` | **T2 NVMe Stall** | Pure-4b KL *(Top-1)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Prev `b7ce602` (`s_x` Raw)* | `0 MB` | `3,888` | `~450 tok/s` | `31.14 tok/s` | — | — | `7.38 ms/tok` | — |
| **`NN` (Raw + Zero-Sync L1-`X16`)** | `0 MB` | `3,888` | **`449.4 ± 2.9`** | `32.44 ± 0.96 tok/s` | `39.72 ± 1.44` | `1.20 / 8.12` | `7.46 ms/tok` | `0.0018` *(99.0%)* |
| **`YN` (`E3FLIP-7B` only)** | `-377 MB` | `4,021` (`+133`) | `442.6 ± 2.9` | `33.01 ± 0.98 tok/s` | **`41.63 ± 3.11`** | `1.20 / 8.44` | `6.48 ms/tok` | `0.0019` *(99.0%)* |
| **`NY` (`Delta-E8M0` only)** | `-60 MB` | `3,911` (`+23`) | `449.6 ± 1.4` | `31.64 ± 1.88 tok/s` | `36.39 ± 3.14` | `1.41 / 9.39` | `7.05 ms/tok` | `0.0016` *(99.0%)* |
| **🏆 Default `YY` (`E3FLIP-7B + Delta-E8M0`)** | **`-437 MB`** | **`4,043` (`+155`)** | `441.4 ± 1.6` | **`33.05 ± 0.33 tok/s`** | `41.13 ± 1.62` | **`1.20 / 8.50`** | **`5.95 ms/tok`** (**`-20%`**) | **`0.0020`** *(99.0%)* |

- **Why Q3 / `2D-Abs8` warm experts are NOT further compressed:** FWHT-32 whitening + Lloyd-Max already pushes symbol entropy to `2.80–2.83 / 3.00` bits (`5.8–6.6%` Shannon headroom on `Q3`, `3.1–3.9%` on `2D-Abs8`) with no dominant constant bit (`[41%, 31%, 20%, 8%]` magnitudes), so any variable-length coder would destroy the `212.5 GB/s` zero-SMEM `PRMT` & CPU AVX2 fast paths for negligible gain.

---

Next: **[Runtime Control Vectors →](control_vectors.md)** · **[Hardware Sizing & Porting →](hardware_guide.md)**
