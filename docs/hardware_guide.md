# Hardware Sizing, Tuning & Porting Guide

← Back to [README](../README.md) · See also: [Architecture](architecture.md) · [Benchmarks](benchmarks.md) · [Building & Setup](building_and_setup.md)

---

## 1. Reference Rig vs Other Hardware Tiers

`nemochonk-rs` is tuned around **three interacting bottlenecks**: GPU VRAM (expert residency), Host RAM + PCIe bandwidth (warm expert & KV overflow), and NVMe sequential read throughput (cold expert misses).

| Hardware Configuration | Hot Expert VRAM | Host RAM Experts | PCIe H2D | Est. Decode (4K–8K) | Est. Cold Prefill | 1M Context Behavior |
|---|---|---|---|---:|---:|---|
| **Reference:** RTX 5060 Ti 16 GB (OCuLink x4) + 16 GB RAM *(Measured)* | `9.05 GB` (`3,148` slots: 4b+Q3) | `1,400` slots (`3.7 GB`) | ~5.5 GB/s | **`28–33 tok/s`** | **`250–304 tok/s`** | `1.8 GB` RAM + `2.48 GB` swap (`6.94 tok/s`) |
| **Desktop 16 GB Blackwell** (RTX 5060 Ti / 5070 Ti PCIe x16) + 32 GB RAM *(Est.)* | `~9.1–9.5 GB` (`3,150+` slots) | `6,500+` slots (`~17 GB`) | ~24 GB/s | **`~35–45 tok/s`** | **`~300–400 tok/s`** | **0 MB swap at 1M** (`~15–22 tok/s`) |
| **24–32 GB Blackwell** (RTX 5090 32 GB) + 64 GB RAM *(Est.)* | `~23 GB` (`~8,000+` slots, >96% hit) | All remaining experts in RAM! | ~48 GB/s (Gen5) | **`~70–110+ tok/s`** | **`~700+ tok/s`** | **0 MB swap, 0 NVMe misses** |
| **12 GB Desktop AMD** (RX 6700 XT 12 GB PCIe x16 + 32 GB RAM) *(Requires Vulkan/HIP port)* | `~4.8 GB` (`~1,710–1,880` slots) | `6,500` slots (`~17 GB` → ~96–98% combined hit!) | ~24 GB/s | **`~14–22 tok/s`** *(or `20–26` w/ Q4 trunk)* | **`~80–140 tok/s`** (FP16 only) | **0 MB swap at 1M** (`~8–12 tok/s`) |

---

## 2. Tuning Knobs by Goal

| Scenario | Recommended CLI Flags | Effect |
|---|---|---|
| **Everyday OpenCode (16 GB VRAM / 16 GB RAM)** | *(default — no flags needed)* | `28–33 tok/s` @ 4K–8K, `16–17 tok/s` @ 256K, `KL = 0.0065` |
| **32 GB+ Host RAM System** | `--ram-slots 5500 --kv-ram-mb 4500` | Cuts NVMe decode misses to `~2–3%` and eliminates 1M KV swap completely |
| **Ultra-Low Drift (Zero Q3 Quant)** | `--evict-q3-ratio 0 --rs-lrfu` | `24.5–28.9 tok/s` @ 4K–8K, `KL = 0.0032–0.0034` nats |
| **Bit-Exact Routing (Reference Check)** | `--evict-q3-ratio 0 --no-psr` | `16.4–17.4 tok/s`, `KL = 0.0006–0.0008` nats |
| **Tight VRAM (12 GB GPU or Heavy Desktop Load)** | `--compress-trunk --evict-q3-ratio 0.65 --vram-headroom-gb 1.4` | Reclaims `~437 MB` via Huff-MXFP8 trunk and boosts warm Q3 slot density |

---

## 3. Porting Notes (Non-Blackwell / AMD / Vulkan)

Currently `nemochonk-rs` targets **NVIDIA SM120 (`sm_120a`)** via `nvcuda.dll` + NVRTC + `nvCOMP`. To port to **Ada/Ampere (SM86/89)** or **AMD RDNA 2/3/4 (e.g. RX 6700 XT `gfx1031`)**:
1. **SM86 / SM89 (RTX 30/40 series):** `sm120_kernels.cu` already has software fallback paths (`#if __CUDA_ARCH__ >= 900`) for `fp8x2_to_f32` and `f32x2_to_fp8_e4m3x2`; only the `cvt.rn.f16x2.e2m1x2` PTX FP4 unpack (used in MXFP4 verify/eviction kernels) needs a 16-entry FP4 LUT fallback.
2. **AMD RX 6700 XT / Cross-Vendor (Vulkan Compute):**
   - RDNA 2 natively executes **Wave32** (same 32-lane warp width as CUDA), so all `fwht32_warp`, `warp_sum`, and `mqa_attn_*` reductions map 1:1 to subgroup-32 GLSL/Slang shaders.
   - Replace `nvCOMP` GPU-rANS with either a lightweight GPU rANS compute shader or uncompressed MXFP4 in 32 GB host RAM (over PCIe 4.0 x16, transferring `3.19 MB` raw takes `~0.13 ms`).
   - Targeting **Vulkan Compute** (`ash` + SPIR-V) avoids AMD's incomplete Windows ROCm support on `gfx1031` while supporting Windows & Linux identically.
