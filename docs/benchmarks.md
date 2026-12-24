# Benchmarks, Divergence & 1M Scaling Archive

← Back to [README](../README.md) · See also: [Architecture](architecture.md) · [Building & Setup](building_and_setup.md) · [Hardware Guide](hardware_guide.md) · [Initial Research Log](../mistral5_nano_experiments.md)

**Reference Rig:** RTX 5060 Ti 16 GB (SM 12.0, OCuLink PCIe 4.0 x4) · Ryzen 5 PRO 6650H (6C/12T AVX2) · 16 GB DDR5 RAM · WD SN740 1 TB NVMe.

---

## 1. Field Prefill & Multi-Turn OpenCode Speeds

| Operation | Measured Speed | Latency (TTFT / Turn) | Notes |
|---|---:|---:|---|
| **Cold Startup** (PTX cached) | — | **`~8.4 – 9.2 s`** | Disk `tok_emb` LRU + MXFP8 trunk upload |
| **Cold Prefill (`4,045` tok)** | **`248 – 256 tok/s`** | **`15.8 – 16.3 s`** | 8K-windowed Layer-Major (`8.1×` faster than chunk-major) |
| **Cold Prefill (`7,116` tok)** | **`298 – 304 tok/s`** | **`23.5 – 23.9 s`** | Peak single-window efficiency (`8.9×` faster than chunk-major) |
| **Cold Prefill (`17,896` tok)** | **`263.5 tok/s`** | **`67.9 s`** | Multi-window + SplitZip-BF16 cold archival (`9.0 MB` RAM) |
| **Turn 2+ Cached Delta (`24–64` tok)** | — | **`1.1 – 1.4 s`** | `17,896 / 17,920` cached in `1.35 s` via 27.7 MB GDP checkpoint |
| **4K OpenCode Decode (Default Async Q3)** | **`28.95 tok/s`** avg | **`31.26 tok/s`** Turn 3 | `89.7%` Turn-3 VRAM hit (`55.4%` 4b + `34.3%` Q3) |
| **8K OpenCode Decode (Default Async Q3)** | **`28.58 tok/s`** avg | **`33.08 tok/s`** Turn 3 | `89.0%` Turn-3 VRAM hit (`62.9%` 4b + `26.1%` Q3) |
| **18K Warm Turn-2 Needle Recall** | **`28.75 tok/s`** | `1.35 s` delta prefill | Verbatim recall of `"AZURE-FALCON-7492"` from cold SplitZip RAM |

---

## 2. Exact Logit Divergence & Fidelity Metrics

Measured via 96-step exact teacher-forced evaluation (`eval_kl_reference`) against **Pure 4-bit MXFP4 Exact (`--no-psr`, `b=1` dense BF16 KV)** on real 4K (`4,045` tok) and 8K (`7,116` tok) OpenCode Rust/CUDA code-review sessions.

| Configuration | Context / Mode | `KL_mean` (nats) | Eff. PPL (`e^KL`) | `KL_p95` | `KL_max` | Top-1 % | Top-5 % | `min_p=0.005` Kept | `min_p=0.005` Junk |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Self-KL Floor* (`Pure 4b --no-psr`, `b=4` vs `b=1`) | 4K Dense | `0.0006` | `1.0006×` | `0.0033` | `0.0069` | `100.0%` | `100.0%` | `99.97%` | `0.03%` |
| *Ultra-Low-Drift* (`Pure 4b + RS-LRFU + PSR`) | 4K–8K Dense | `0.0032 – 0.0034` | `1.0033×` | `0.0173 – 0.0229` | — | `97.9%` | `100.0%` | `99.97%` | `0.05%` |
| **Production Default (`Q3 r=0.45 + SplitZip + FP8-V`)** | **4K Dense (`1M` stack)** | **`0.0065`** | **`1.0065×`** | **`0.0319`** | **`0.0591`** | **`96.9%`** | **`100.0%`** | **`99.98%`** | **`0.17%`** |
| **Production Default (`Q3 r=0.45 + SplitZip + FP8-V`)** | **8K Dense** | **`0.0083`** | **`1.0083×`** | **`0.0327`** | **`0.1581`** | **`96.9%`** | **`100.0%`** | **`99.97%`** | **`0.18%`** |
| **Production Default (+ Native DSA `top-2048`)** | **8K Sparse (`dsa=2048`)** | **`0.0074`** | **`1.0074×`** | **`0.0342`** | **`0.0840`** | **`94.8%`** | **`100.0%`** | **`99.99%`** | **`0.15%`** |
| *(Superseded)* 2-bit E8P Hybrid (`wild r=0.60, up=8`) | 4K–8K Dense | `0.0150 – 0.0166` | `1.016×` | `0.0801 – 0.0886` | `0.2318` | `96.9–99.0%` | — | `99.88%` | `0.07–0.15%` |

### Component SQNR & Compression Verification
- **On-GPU `Q3-H32-g128` Eviction Quant:** **`14.68 dB`** SQNR (`18.4%` Rel-L2, `0.085 ms` unvectorized on RTX 5060 Ti, async on `transfer_stream`) vs offline `E8P-512` 2-bit's `10.49 dB` (`29.9%` Rel-L2, `17.93 ms` online) — **`2.6×` lower MSE**, `0 GB` extra SSD, `0` upgrade reads.
- **Real NemoChonk `SplitZip-BF16 K` Ratio:** **`1.326×`** (`16,384 KB → 12,355 KB` across 8 MQA layers × 4,096 real tokens), **100% bit-exact lossless**.
- **Overflow `FP8(g32) K` Demotion (`>256K`):** **`>30 dB`** SQNR (`69,632 B/page`, `-29.4%` vs SplitZip-BF16 K).
- **16-Token Coarse DSA Pre-Filter (`>256K`):** `0` exact upper-bound violations across 16,384 keys, buried single-token needle ranked **#1 / 1,024 blocks**, **`98.4%` (63/64)** top-64 recall in top 12.5% of blocks.

---

## 3. Full `4K → 1,048,064` (1M) Context Scaling Curve

### 3.1 Evolution Across All Three 1M Stack Iterations (`bench-ctx`, 64-tok live decode/point)

| Context | **v1 Baseline** (`SplitZip + 168KB swap`) | **v2** (`>256K FP8-K + 544B swap + Pinned`) | **v3 Final** (`+16-tok Coarse k_idx + QD=12 swap`) | Total Gain (v1 → v3) | Mix/DSA (`ms/tok`, v1 → v3) |
|---:|---:|---:|---:|---:|---:|
| **4K** | 30.85 | 29.47 | **28.23 tok/s** | — | 0.33 → **0.43** |
| **8K** | 23.12 | 30.02 | **28.95 tok/s** | +25% | 0.38 → **0.35** |
| **32K** | 25.06 | 23.35 | **18.95 tok/s** | *(MTP var.)* | 9.08 → **6.98** |
| **128K** | 17.77 | 18.53 | **20.38 tok/s** | +15% | 18.63 → **9.39** (**2.0×**) |
| **256K** | 12.65 | 17.14 | **16.14 tok/s** | +28% | 33.06 → **18.47** (**1.8×**) |
| **384K** | 11.95 | 14.43 | **14.49 tok/s** | +21% | 50.77 → **36.00** (`0 MB` swap!) |
| **512K** | 4.51 | 7.84 | **10.59 tok/s** | **2.35×** | 179.57 → **48.68** (**3.7×**) |
| **768K** | 2.08 | 3.96 | **9.25 tok/s** | **4.45×** | 441.37 → **56.07** (**7.9×**) |
| **1M (1,048,064)** | **0.89** | **2.45** | **6.94 tok/s** | **7.80×** | 1,067.25 → **81.28** (**13.1×**) |

### 3.2 Complete v3 Per-Token Latency & Memory Breakdown

| Context | DecTPS | `ms/tok` | Mix/DSA | RtrSync | FetchW | MoE+LM | VRAM (GB) | KV RAM (MB) | KV Swap (MB) | `k_idx` V+R (MB) | MTP % |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **4,096** | **28.23** | 35.42 | 0.43 | 14.08 | 12.46 | 3.35 | 15.25 | 0 | 0 | 16 + 0 | 65.0 |
| **8,192** | **28.95** | 34.54 | 0.35 | 16.31 | 10.47 | 3.05 | 15.25 | 0 | 0 | 16 + 0 | 68.4 |
| **16,384** | **17.20** | 58.15 | 5.27 | 20.60 | 22.79 | 4.11 | 15.27 | 1 | 0 | 33 + 0 | 46.0 |
| **32,768** | **18.95** | 52.78 | 6.98 | 22.84 | 14.14 | 3.85 | 15.30 | 84 | 0 | 66 + 0 | 48.4 |
| **65,536** | **16.26** | 61.50 | 9.06 | 22.86 | 20.35 | 4.29 | 15.37 | 248 | 0 | 132 + 0 | 38.7 |
| **131,072** | **20.38** | 49.08 | 9.39 | 19.10 | 11.74 | 3.67 | 15.51 | 577 | 0 | 264 + 0 | 42.0 |
| **262,144** | **16.14** | 61.97 | 18.47 | 21.39 | 13.44 | 4.05 | 15.52 | 1,234 | **0** | 272 + 0 | 52.7 |
| **393,216** | **14.49** | 69.03 | 36.00 | 14.76 | 8.89 | 4.00 | 15.55 | 1,565 | **0** | 296 + 132 | 53.3 |
| **524,288** | **10.59** | 94.44 | 48.68 | 18.67 | 15.04 | 4.78 | 15.58 | 1,800 | 309 | 329 + 264 | 43.5 |
| **786,432** | **9.25** | 108.13 | 56.07 | 20.80 | 20.15 | 4.61 | 15.62 | 1,800 | 1,397 | 362 + 528 | 39.7 |
| **1,048,064** | **6.94** | 144.18 | 81.28 | 22.26 | 23.62 | 5.99 | **15.62** | 1,800 | 2,483 | 362 + 792 | 28.6 |

---

## 4. Historical Ablation Summary: Why We Dropped Static 2-Bit E8P

Across **118 long-context GPU runs** (70 initial hybrid/pure-4b runs + 48 Option B+C verification runs):
1. **Static 2-bit `wild` (`up=8`) was strictly dominated:** `KL = 0.0150–0.0166` (2.5× worse than Q3), wasted `849–940` 1.5× SSD upgrade reads per session (`2.6–3.0 GB` extra NVMe traffic), required a `22.7 GB` companion file, and started every decode session with its 2-bit slab 100% empty after prefill.
2. **Real Expert Trace Structure (`133,700` 4K records / `224,420` 8K records):**
   - `97.3–97.6%` of decode experts are already touched during prefill (making Layer-Major prefill + warm Q3 eviction ideal).
   - **Per-layer entropy skew is huge:** Early lexical layers (`L5/L7/L14`) touch `455–475 / 512` experts (`H = 8.23` bits), whereas deep semantic layers (`L39/L52`) touch only `174–176` (`H = 5.81` bits, top-98 = `97.9%` coverage). `RS-LRFU-Bypass` prevents lexical cold misses from evicting deep semantic residents.
   - **RAM cache must stay strictly exclusive:** Making the 1,400-slot RAM cache inclusive collapsed RAM hits from `6.27% → 0.88%` and nearly doubled NVMe misses.

---

Next: **[Runtime Control Vectors →](control_vectors.md)** · **[Hardware Sizing & Porting →](hardware_guide.md)**
