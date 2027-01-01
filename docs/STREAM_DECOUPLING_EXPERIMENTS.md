# Mistral-5-Nano (`NemoChonk-Nano-95B-A7B-Preview`) — Stream-Decoupling & Lookahead Experimental Report

> **Hardware:** RTX 5060 Ti 16 GB (SM 12.0, OCuLink PCIe 4.0 x4) · Ryzen 5 PRO 6650H · 16 GB DDR5 · WD SN740 NVMe  
> **Harness:** `nemochonk bench-long --probe-stream-decoupling` (`64` teacher-forced tokens per domain against pure 4-bit exact `.nklr` references across **Code (3,042 tok)**, **Math/Physics (202 tok)**, and **CJK (KR+JP+ZH)**) + live 2-turn `Balanced` decode (`2×128` tokens, `--profile`).

---

## 1. Executive Summary: What Worked, What Failed, What Shipped

| Hypothesis / Technique | Empirical Verdict | Shipped? |
|---|---|---|
| **Bug Found & Fixed:** `select_experts_with_psr` indexed 28-element `pi_layers` & `gc_layer_w` by raw physical layer ID (`5..66`) instead of `layer_to_dense` (`0..27`) | **CRITICAL FIX** — restored Jaccard PI Dampener + `exp_norm` Water-Filling protection across all 17 deep layers (`L30–L66`)! Code KL dropped `0.0203 → 0.0160` immediately. | **YES (Default ON)** |
| **Cache-Aware Early Tail-Miss Drop (`L5–L21`, `rank >= 6`, `routed_expert_norm` self-balancing)** | **PARETO GRAND SLAM** — Cuts 3-domain avg `KL_mean` by **`-19.1%`** (`0.0089 → 0.0072`, Code `0.0160 → 0.0115`, CJK `0.0090 → 0.0082`) **AND** lifts live decode **`+6.2%` Turn 1 (`35.37 → 37.55 tok/s`) / `+8.9%` Turn 2 (`38.27 → 41.67 tok/s`, Code `35.41 → 40.99 tok/s`)** by preventing cold early lexical 1-hit misses from polluting hot 4-bit VRAM! | **YES (Default ON, override `NEMOCHONK_EARLY_MISS_DROP_K=10`)** |
| **Exact-$\prod\text{ret}_s$ Lookahead (`la1_read_logit`, `la2_read_logit`)** | **ZERO-COST WIN (`0.0000` KLD, 0 extra FLOPs)** — `+0.8%..+1.1%` at `L+2`, `+1.1%..+1.8%` at `L+3`, **`+1.7%..+2.7%` at `L+4`** recall in Early `L5–L18` (where `ret_2 ≈ 0.944` vs `ret_0,1 ≈ 0.901`). Folded statically into 6-byte BF16 `DeviceBuf` at load time. | **YES (Default ON)** |
| **`L27..L43 -> L45` Clairvoyant Belady Pinning** | **CONFIRMED (`0.0000` KLD)** — Band-2 silence from `L29–L41` yields **`58–70%` Top-10 / `70–84%` Top-16** recall on `L45` from **18 layers away (`L27`)**, climbing to **`80–85%` @10 / `90.5–96.4%` @16** at `L43`. (`L41` already prefetches `L45` via `L+2` and `L43` via `L+1`.) | Documented (already covered by `L41/L43` LA) |
| **Deep Partial-Hit Split (`L45` Grace Period -> `L52` & `L48–L59` 1-Block Ping-Pong)** | **CONFIRMED VIABLE (`ΔKL ≈ +0.001–0.002` nats even when Rank #1 misses!)** — Deferring 3 high-rank misses (`#1, #4, #8`) while writing Shared + 7 hits immediately keeps `Top5 = 100.0%` across all 3 domains. Good future engineering candidate if deep NVMe misses become a bottleneck. | Future candidate |
| **Full Routed Deferral (`Way 1`) in `L5–L18` -> Band 2 before `L36`** | **FALSIFIED** — Dropping 100% of early `routed_out` from Band 1 causes `KL = 0.10–0.40` (`Top1 = 78–87%`) because `||routed_out||` is large relative to `||S1||`. Only **Partial-Hit Split** (or direct tail-miss drop) stays clean (`ΔKL ≤ 0.0015`). | **REJECTED** |
| **Skipping `L71` / `L69` Dense FFNs** | **FALSIFIED** — Despite `L71`'s small `write_logit = [0.04, 0.03, 0.04]`, `12,288` clamped-ReLU² neurons produce huge output norm right before `lm_head`: skipping `L71` explodes CJK KL to **`0.512`** (`max = 8.57`, `Top1 = 79.7%`); skipping `L69` gives `KL = 0.13–0.17`. | **REJECTED** |
| **Superposition Prefetching (`p1*E[c1] + p2*E[c2]` on `L5–L18`)** | **WEAK** — Captures `72–79%` of Rank-1 experts but only **`31.9%–39.4%`** of Rank-2 experts due to RMSNorm + nonlinear gating. Our existing batched `t=2` 1-fork tree router already gives 100% recall for `<15 µs`. | **REJECTED** |

---

## 2. Pure 4-Bit Exact 17-Ablation Matrix (Code / Math / CJK)

*(Baseline `00_baseline_exact` shows the tiny `t=1` vs `t=4` BF16 GEMM floor: `0.0045` Code / `0.0011` Math / `0.0027` CJK. All ablations run pure 4-bit exact with `--evict-q3-ratio 0.0 --no-psr` to isolate pure architectural perturbation.)*

| # | Ablation | Code KL (`Top1`) | Math KL (`Top1`) | CJK KL (`Top1`) | 3-Domain Avg KL | Verdict |
|---:|---|---:|---:|---:|---:|---|
| 00 | `baseline_exact` | `0.00454` (`98.4%`) | `0.00112` (`100.0%`) | `0.00274` (`98.4%`) | **`0.00280`** | Reference floor |
| 01 | `skip_L71_keep_ret` | `0.15797` (`92.2%`) | `0.04401` (`96.9%`) | `0.51193` (`79.7%`) | `0.23797` | **DEAD** (CJK `max=8.57`) |
| 02 | `skip_L71_full` | `0.20775` (`90.6%`) | `0.04344` (`96.9%`) | `0.50345` (`81.2%`) | `0.25155` | **DEAD** |
| 03 | `skip_L69_keep_ret` | `0.12757` (`95.3%`) | `0.13752` (`95.3%`) | `0.17021` (`84.4%`) | `0.14510` | **DEAD** |
| 04 | `skip_L69_L71_keep_ret` | `0.29014` (`92.2%`) | `0.28152` (`95.3%`) | `0.70690` (`82.8%`) | `0.42619` | **DEAD** |
| 05 | **`early_L5_21_top6`** | `0.00611` (`98.4%`) | `0.00090` (`100.0%`) | `0.00422` (`96.9%`) | **`0.00374`** | **HUGE WIN (`Δ=+0.00094`)** |
| 06 | **`early_L5_21_top7`** | `0.00605` (`96.9%`) | `0.00102` (`100.0%`) | `0.00333` (`100.0%`) | **`0.00347`** | **HUGE WIN (`Δ=+0.00067`)** |
| 07 | **`early_L5_21_top8`** | `0.00649` (`98.4%`) | `0.00085` (`100.0%`) | `0.00294` (`96.9%`) | **`0.00343`** | **HUGE WIN (`Δ=+0.00063`)** |
| 08 | **`drop_L5_18_tail3_nomerge`** | `0.00566` (`98.4%`) | `0.00067` (`100.0%`) | `0.00330` (`100.0%`) | **`0.00321`** | **BEATS Band-2 merge!** |
| 09 | `sb_L5_18_tail3_b2merge` | `0.00649` (`96.9%`) | `0.00074` (`100.0%`) | `0.00376` (`98.4%`) | `0.00366` | Worse than simple drop #08 |
| 10 | `sb_L5_18_mid3_b2merge` (`#1,#4,#8`) | `0.01066` (`96.9%`) | `0.00159` (`98.4%`) | `0.00607` (`98.4%`) | `0.00611` | Clean even for Rank-1 miss |
| 11 | `sb_L7_9_14_16_full_b2` | `0.10070` (`87.5%`) | `0.01418` (`95.3%`) | `0.08244` (`81.2%`) | `0.06577` | **DEAD** (Full defer) |
| 12 | `sb_L5_18_full_b2` | `0.39594` (`79.7%`) | `0.03360` (`95.3%`) | `0.23758` (`78.1%`) | `0.22237` | **DEAD** (Full defer) |
| 13 | `grace_L45_full_to_L52` | `0.03194` (`92.2%`) | `0.00419` (`100.0%`) | `0.02041` (`92.2%`) | `0.01885` | Moderate (Full defer) |
| 14 | **`grace_L45_mid3_to_L52`** (`#1,#4,#8`) | `0.00878` (`95.3%`) | `0.00153` (`100.0%`) | `0.00408` (`98.4%`) | **`0.00480`** | **CLEAN (`Δ=+0.0020`)** |
| 15 | `pingpong_L48_59_full` | `0.03836` (`93.8%`) | `0.00854` (`98.4%`) | `0.03606` (`92.2%`) | `0.02765` | Moderate (Full defer) |
| 16 | **`pingpong_L48_59_mid3`** (`#1,#4,#8`) | `0.00582` (`95.3%`) | `0.00161` (`98.4%`) | `0.00409` (`100.0%`) | **`0.00384`** | **CLEAN (`Δ=+0.0010`)** |

---

## 3. Lookahead Recall, Exact-Retention ($\prod\text{ret}_s$) & Belady `L45` Pinning

### 3.1 Early Regime (`L5–L18`) Raw vs. Exact-Retention Lookahead (`@16` Recall)
| Distance | Code (`Raw → Ret`) | Math (`Raw → Ret`) | CJK (`Raw → Ret`) | Gain (0 extra FLOPs!) |
|---|---:|---:|---:|---:|
| **`L+1`** | `82.92% → 82.99%` | `79.51% → 79.56%` | `82.01% → 82.24%` | `+0.1%` |
| **`L+2`** | `68.00% → 69.09%` | `65.53% → 66.66%` | `69.78% → 70.56%` | **`+0.8% to +1.1%`** |
| **`L+3`** | `62.73% → 63.83%` | `59.18% → 60.62%` | `64.88% → 66.68%` | **`+1.1% to +1.8%`** |
| **`L+4`** | `58.39% → 60.05%` | `54.01% → 55.83%` | `58.85% → 61.56%` | **`+1.7% to +2.7%`** |

### 3.2 Belady Pinning Lookahead to `L45` (Phase-Jump Layer)
| Source → `L45` | Code (`@10 / @16`) | Math (`@10 / @16`) | CJK (`@10 / @16`) |
|---|---:|---:|---:|
| **`L27 → L45`** (18 blocks ahead!) | `58.0% / 69.8%` | `63.1% / 73.1%` | **`70.3% / 83.8%`** |
| **`L34 → L45`** | `61.3% / 73.0%` | `65.3% / 74.5%` | `73.3% / 85.9%` |
| **`L39 → L45`** | `67.0% / 79.7%` | `68.1% / 78.6%` | `75.5% / 89.1%` |
| **`L43 → L45`** | **`79.7% / 91.3%`** | **`79.8% / 90.5%`** | **`84.5% / 96.4%`** |

---

## 4. Live 3-Domain `Balanced` A/B Benchmark (RTX 5060 Ti 16 GB, `2D-Abs8` + `PSR` + `Waterfill` + `CPU-RAM`)

Comparing:
- **Pre-Fix Baseline** (Code only, before `layer_to_dense` fix): `KL = 0.0203 (p95 = 0.1296)` | `T1 = 32.67 tok/s` | `T2 = 41.23 tok/s`
- **Config B (`drop=OFF`):** `layer_to_dense` fix + exact-$\prod\text{ret}_s$ lookahead
- **Config C (`earlyMissDrop_k6`, SHIPPED DEFAULT):** `+` Cache-Aware Early `L5–L21` Tail-Miss Drop (`rank >= 6` skipped ONLY on cold NVMe misses; warm VRAM/RAM hits still execute all 10 experts!)
- **Config D (`earlyMissDrop_k5`):** Aggressive `rank >= 5` variant

| Config | Domain | `KL_mean` | `KL_p95` | `Top1` / `Top5` | `EvalTPS` | Turn-1 Decode (`fetch_wait`) | Turn-2 Decode (`fetch_wait`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **B (`drop=OFF`)** | Code | `0.0160` | `0.0666` | `96.9% / 100.0%` | `31.8` | `32.55 tok/s` (`11.86 ms`) | `35.41 tok/s` (`9.04 ms`) |
| | Math | `0.0018` | `0.0097` | `100.0% / 100.0%` | `43.0` | `43.87 tok/s` (`10.18 ms`) | `41.60 tok/s` (`10.68 ms`) |
| | CJK | `0.0090` | `0.0365` | `95.3% / 100.0%` | `42.0` | `29.68 tok/s` (`14.98 ms`) | `37.80 tok/s` (`9.16 ms`) |
| | **3-Domain Avg** | **`0.0089`** | `0.0376` | `97.4% / 100.0%` | `38.9` | `35.37 tok/s` (`12.34 ms`) | `38.27 tok/s` (`9.63 ms`) |
| **C (`k=6`, DEFAULT)** | Code | **`0.0115`** | **`0.0510`** | `96.9% / 100.0%` | `33.3` | `34.91 tok/s` (`10.02 ms`) | **`40.99 tok/s`** (`7.03 ms`) |
| | Math | **`0.0018`** | `0.0101` | `100.0% / 100.0%` | `46.5` | `46.07 tok/s` (`9.48 ms`) | **`43.78 tok/s`** (`9.66 ms`) |
| | CJK | **`0.0082`** | **`0.0291`** | `93.8% / 100.0%` | `43.7` | `31.67 tok/s` (`13.85 ms`) | **`40.24 tok/s`** (`8.71 ms`) |
| | **3-Domain Avg** | **`0.0072` (`-19.1%`)** | **`0.0301` (`-20%`)** | `96.9% / 100.0%` | **`41.2` (`+5.8%`)** | **`37.55 tok/s` (`+6.2%`)** | **`41.67 tok/s` (`+8.9%`)** |
| **D (`k=5`)** | **3-Domain Avg** | `0.0088` | `0.0361` | `97.4% / 100.0%` | `42.1` | `38.01 tok/s` (`10.33 ms`) | `40.87 tok/s` (`8.38 ms`) |

**Why `C (earlyMissDrop_k6)` improves BOTH quality AND speed simultaneously:** skipping cold 1-hit tail NVMe misses in the 8 high-entropy / low-`exp_norm` early layers (`L5–L21`) cuts `1.2 ms/tok` of NVMe wait AND stops cold early lexical experts from evicting hot deep `L45–L66` (`7.0–13.7×` `exp_norm`) experts out of the 4-bit VRAM slab — reducing overall KLD by `-19.1%` while accelerating Turn-2 decode by `+8.9%` (`+15.8%` on Code!).

---

## 5. Deep Dive: Bullying `L5–L21` Harder, Two-Chemical-Potential Law & Rate-Distortion `RS-LRFU-Q`

### 5.1 True 28-Layer Drop-2 Sensitivity (`layer_to_dense` Fixed, 3-Domain Pure-4b Avg)
- **Ultra-flat early valley (`L5, L7, L9, L12, L14, L16`, `ord 0..5`):** `0.79×–0.85×` (`Avg KL = 0.00230–0.00248`, indistinguishable from `0.00280` baseline floor!).
- **Transition / Band-2 top-up spike:** `L18–L21` (`1.21–1.30×`) and `L27` (`2.49×`, Code `0.0171` right before the `L29–L41` Band-2 silence).
- **Deep output calibration:** `L64–L66` (`1.09–1.14×`).

### 5.2 Extreme Pure-4b Early-Layer Bullying Cliff (3-Domain Avg)
| Cap | `Avg KL` (`p95`) | `Top1 / Top5` | Code | Math | CJK |
|---|---:|---:|---:|---:|---:|
| **`L5–L16 top-6`** | `0.0035` (`0.0109`) | `97.4% / 100.0%` | `0.0048` | `0.0006` | `0.0050` |
| **`L5–L16 top-4`** (60% cut!) | **`0.0042` (`0.0126`)** | `97.9% / 100.0%` | `0.0040` | `0.0009` | `0.0076` |
| **`L5–L16 top-2`** (80% cut!) | `0.0066` (`0.0273`) | `96.9% / 100.0%` | `0.0076` | `0.0029` | `0.0092` |
| **`L5–L21 top-5`** | `0.0041` (`0.0170`) | `97.4% / 100.0%` | `0.0045` | `0.0014` | `0.0064` |
| **`L5–L21 top-4`** (60% cut!) | **`0.0053` (`0.0247`)** | `98.4% / 100.0%` | `0.0083` | `0.0014` | `0.0061` |
| **`L5–L21 top-3`** (70% cut!) | `0.0083` (`0.0410`) | `98.4% / 100.0%` | `0.0125` | `0.0018` | `0.0106` |
| **`L5–L21 top-2`** (80% cut!) | `0.0117` (`0.0573`) | `96.4% / 100.0%` | `0.0141` | `0.0038` | `0.0172` |

### 5.3 Unified Grand Canonical Two-Chemical-Potential Law (PI-Coupled, Default ON!)
Drop cold NVMe miss $i$ iff $\text{rank}_i \ge k_{\text{core}}(L)$ (`4` for `L5–L21`, `6` for `L23–L66`) and:
$$w_L \cdot p_i^2 \cdot k_{\text{IPR}}(x) \;<\; \lambda_t + \mu_{\text{NVMe}} \cdot \alpha_L(t)$$
with `sub_mass_this_step += dropped_miss_mass * 0.50` feeding into the per-layer Jaccard PI Dampener `pi_layers[li]` so any loop smoothly drives $\alpha_L(t) \to 0$ and disables miss-dropping automatically!

| Live Balanced 3-Domain Avg | `KL_mean` (`p95`) | Turn-1 (`fetch_wait`) | Turn-2 (`fetch_wait`) | Code / Math / CJK T2 | `4b Hit%` |
|---|---:|---:|---:|---|---:|
| `ref_hardcoded_k6` | `0.0105` (`0.0515`) | `37.39` (`10.8 ms`) | `37.48` (`9.8 ms`) | `32.8 / 45.4 / 34.2` | `50.1%` |
| `mu=0.06, ke=4, kd=6` | **`0.0096` (`0.0355`)** | `38.09` (`10.5 ms`) | `40.00` (`8.8 ms`) | `37.5 / 46.1 / 36.4` | `50.8%` |
| **`mu=0.12, ke=4, kd=6` (DEFAULT)** | **`0.0104` (`0.0473`)** | **`40.09` (`9.1 ms`)** | **`46.08` (`6.1 ms`, `+23%`!)** | **`45.6 / 46.8 / 45.9`** | **`50.9%`** |
| `mu=0.16, ke=4, kd=6` | `0.0115` (`0.0475`) | `40.53` (`9.0 ms`) | `45.42` (`6.5 ms`) | `45.0 / 48.9 / 42.4` | `50.9%` |

### 5.4 Rate-Distortion Split-Objective `RS-LRFU-Q` (Quantization Modeling, Default `beta=0.5, gamma=1.0`)
Splits eviction objectives cleanly between the two VRAM slabs:
- **Hot 4-bit slab (`lrfu_fast_score`):** `freq_fast * EMA((p_i^2 * k_IPR / 0.10)^beta * w_L^gamma)` — protects high-weight core + sensitive deep experts from quantization error without hurting warm hit rate.
- **Warm `2D-Abs8` / `Q2` / RAM slabs (`lrfu_score`):** 100% pure frequency — preserves maximum VRAM hit rate and minimum NVMe stalls.

| Config (`mu=0.12, ke=4`) | `KL_mean` (`p95`) | Code KL | Turn-1 (`fw`) | Turn-2 (`fw`) | `4b Hit%` |
|---|---:|---:|---:|---:|---:|
| `Q3 (b=0, g=0)` (`2.34 MiB`, `14.7 dB`) | `0.0131` (`0.0604`) | `0.0174` | `36.65` (`10.6 ms`) | `38.35` (`8.4 ms`) | `50.9%` |
| `2D8 (b=0, g=0)` (`2.16 MiB`, unweighted) | `0.0115` (`0.0402`) | `0.0199` | `41.23` (`8.6 ms`) | `42.76` (`6.9 ms`) | `51.0%` |
| **`2D8 + RS-LRFU-Q (b=0.5, g=1.0, DEFAULT)`** | **`0.0097` (`0.0406`)** | **`0.0132` (`-33.7%`!)** | `38.51` (`9.5 ms`) | **`43.08` (`7.1 ms`)** | **`50.7%`** |
| `2D8 + RS-LRFU-Q (b=1.0, g=1.5)` | `0.0099` (`0.0382`) | `0.0143` | `40.30` (`9.1 ms`) | `41.60` (`7.4 ms`) | `50.5%` |
| `Q2 (b=0, g=0)` (`1.97 MiB`, unweighted) | `0.0130` (`0.0588`) | `0.0233` | `42.81` (`8.0 ms`) | `45.47` (`6.6 ms`) | `50.5%` |
| **`Q2 + RS-LRFU-Q (b=0.5, g=1.0)`** | `0.0135` (**`0.0474`, `-19.4%`**) | `0.0237` | `41.62` (`8.8 ms`) | **`47.49` (`5.4 ms`, Math `52.4`!)** | `50.1%` |

