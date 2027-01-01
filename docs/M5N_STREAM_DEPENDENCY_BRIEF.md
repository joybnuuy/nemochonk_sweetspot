# Mistral-5-Nano (`NemoChonk-Nano-95B-A7B-Preview`): Architecture, 3-Stream Wide-Residual Coupling & Data-Dependency Decoupling Brief

> **Purpose:** Self-contained technical brief prepared directly from the frozen `NemoChonk-Nano-95B-A7B-Preview` checkpoint weights (`params.json` + `trunk_mxfp8.zstpack`) and `nemochonk-rs` CUDA kernels, intended for brainstorming data-dependency decoupling, out-of-order / multi-layer pipelining, and hardware optimization ideas.

---

## 1. Exact Model Topology (72 Sublayers = 44 Physical Blocks)

Mistral-5-Nano is a **95.2B total / 6.7B active** hybrid recurrent-attention + sparse-MQA + Shortcut-LatentMoE transformer (`dim = 3072`, `vocab = 262,144`, `max_seq_len = 1,048,576`, NoPE throughout, no tied embeddings).

Its exact 72-sublayer `hybrid_layer_pattern` is:
```text
M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-
```
Where each symbol maps to a sublayer type:
- **`M` (32 sublayers) — Gated DeltaProduct (GDP) Linear Attention Mixer:**
  - `24` QK heads (`d_qk = 128`), `24` V heads (`d_v = 64`), `num_householder = 3`, depthwise causal `conv1d` (`k = 4`), Mamba2-style output gate.
  - **Mutable state across tokens:** fixed-size recurrent matrix `S` (`24 × 64 × 128` FP32 = `768 KB/layer`) + `conv_buf` (`3 × 16,896` BF16 = `101 KB/layer`). Total across all 32 GDP layers = **~27.7 MB constant** at any context length (4K or 1M).
- **`*` (8 sublayers) — Sparse MQA Full Attention + DSA Lightning Indexer:**
  - Located at physical block indices **`L5, L12, L21, L30, L39, L48, L57, L64`** ONLY.
  - `16` Q heads, `1` KV head, `head_dim = 256`, NoPE.
  - Paired with a 4-head (`d = 128`) DSA Lightning Indexer selecting `topk = 2048` past tokens (`<=16K` runs dense; `>16K` runs sparse top-2048).
  - **Mutable state across tokens:** **ONLY these 8 layers touch the KV cache** (`K`, `V`, and DSA `k_idx`).
- **`-` (4 sublayers) — Dense FFN:**
  - Located at **`L1, L3, L69, L71`** (2 at the very start, 2 at the very end).
  - Non-gated 2-matrix FFN (`3072 → 12288 → 3072`, `clamped_relu2` clamped at `16.0`). **100% stateless across tokens.**
- **`E` (28 sublayers) — Shortcut LatentMoE:**
  - Fused into the preceding `M` or `*` physical block (`L5, L7, L9, L12, L14, L16, L18, L21, L23, L25, L27, L30, L32, L34, L36, L39, L41, L43, L45, L48, L50, L52, L54, L57, L59, L61, L64, L66`).
  - **Routed branch:** reads from the **pre-mixer** 3-stream bus via `shortcut_moe_reader`, projects `3072 → 512 router logits + 768 latent` (`w_gate_down`), activates `top-10` of `512` MXFP4 experts (`768 → 4096 clamped_relu2 → 768`, `3.34 MB` each, `47.9 GB` total), normalizes via `routed_expert_norm` (`RMSNorm(768)`), and steps up `768 → 3072` (`up_proj`).
  - **Shared branch:** reads from the **post-mixer** 3-stream bus via `ffn_connection.reader`, runs 1 resident full-width expert (`3072 → 4096 clamped_relu2 → 3072`).
  - **Merge:** `u_ffn = shared_out + routed_out`, written once to the 3-stream bus via `ffn_connection.writer`. **100% stateless across tokens.**
- **Bonus MTP Drafter (`mtp_layers.0`, `K = 3`):** 1 NoPE MQA + Shortcut-MoE layer (`512` experts) reading final hidden state for speculative decoding.

### Target Hardware Context (Why Dependency Decoupling Matters)
- **GPU:** RTX 5060 Ti 16 GB (SM 12.0) over **OCuLink PCIe 4.0 x4** (`~4–5 GB/s`), **16 GB DDR5 RAM**, **WD SN740 NVMe** (`~4.1–5.1 GB/s`).
- **Bottleneck:** All non-expert weights + KV hot ring + ~4,000 hot/warm expert slots fit in 16 GB VRAM; remaining ~10,300 cold experts stream on-demand from NVMe (`~0.5–0.6 ms` per missed expert, `2.67 MB` compressed MX4A).
- Currently, Shortcut-MoE hides **1 block's** mixer (`GDP`/`MQA` + `Shared`) behind the current block's MoE NVMe fetches, plus speculative `L+1 / L+2` lookahead prefetching. **If layers are detached across the 3 residual streams, we may be able to widen that latency-hiding window across multiple blocks!**

---

## 2. The 3-Stream Diagonal Wide Residual (Critical Structural Fact!)

All 44 physical blocks communicate through a **3-stream FP32 Wide Residual bus**: $S = [S_0, S_1, S_2] \in \mathbb{R}^{3 \times 3072}$ (initialized from token embedding broadcast).

### Exact Kernel Equations (Verified from `sm120_kernels.cu`)
Unlike DeepSeek's Hyper-Connections / mHC (which multiply residual streams by a dense $N \times N$ mixing matrix $H_{\text{res}}$ at every sublayer), **Mistral-5-Nano has NO cross-stream mixing matrix** — its residual evolution is **strictly diagonal**:

1. **Wide Read + RMSNorm** (used by `shortcut_moe_reader`, `attention_connection.reader`, `ffn_connection.reader`, and `wide_residual_readout`):
   $$f_s = \sigma(r_s) \in (0, 1), \qquad m = f_0 S_0 + f_1 S_1 + f_2 S_2, \qquad x = \text{RMSNorm}(m) \odot \gamma$$
   *(Because RMSNorm immediately normalizes scale, only the relative share $\hat{f}_s = f_s / \sum_k f_k$ determines which stream(s) a reader listens to.)*

2. **Wide Write + Diagonal Retention** (used by `attention_connection.writer` and `ffn_connection.writer`):
   $$\text{ret}_s = 1 - 0.1\,\sigma(-\rho_s) \in [0.90, 1.00], \qquad \text{wr}_s = 2\,\sigma(w_s) \in [0.00, 2.00]$$
   $$S_s \;\leftarrow\; \text{ret}_s \cdot S_s + \text{wr}_s \cdot u \qquad \forall s \in \{0, 1, 2\}$$

### Why Diagonal Evolution Is a Game-Changer for Data Dependencies
- Streams $S_0, S_1, S_2$ **never mix directly with each other**. Information can only cross from Stream $a$ to Stream $b$ when a sublayer explicitly **reads** $a$ ($\hat{f}_a > 0$) and **writes** $b$ ($\text{wr}_b > 0$).
- Even though every sublayer multiplies untouched stream $S_s$ by $\text{ret}_s \in [0.9, 1.0]$, **$\text{ret}_s$ is a frozen, input-independent constant**:
  - For a single-stream reader ($\hat{f}_s \approx 1$), scalar scaling cancels out **identically (`0.0000` error)** inside `RMSNorm`!
  - For a multi-stream reader, pre-multiplying $S_a, S_b$ by the known product $\prod \text{ret}_s$ is **completely deterministic ahead of time** — zero dependency on any intermediate sublayer's output $u$!
- **Therefore, a true data dependency $A \to B$ exists if and only if there is a stream $s$ where $\text{wr}_A[s] > 0$ AND $\hat{f}_B[s] > 0$.**

### Execution Order Inside a Physical Block $L$ (with MoE)
```text
             ┌──► [1] SC_Rd (pre-mixer) ──► Router + 10/512 Routed Experts ──┐
S = [S0,S1,S2]                                                                ├──► (+) ──► FFN_Wr ──► S'
             └──► [2] Attn_Rd ──► Mixer (GDP or MQA) ──► Attn_Wr ──► [3] FFN_Rd ──► Shared ─┘
```
*(Notice: `[1]` Routed MoE is already **100% architecturally decoupled** from `[2]` Mixer $L$ and `[3]` Shared $L$!)*

---

## 3. Complete 44-Block / 72-Sublayer Measured Stream-Coupling Table

Extracted directly from `model/trunk_mxfp8.zstpack` (`SC_Rd`, `Attn_Rd`, `FFN_Rd` shown as normalized read share $\hat{f}_s = \sigma(r_s)/\sum \sigma(r)$; `Attn_Wr`, `FFN_Wr` shown as exact write gain $\text{wr}_s = 2\sigma(w_s) \in [0, 2]$; `exp_norm` = median gain of `routed_expert_norm`):

| Block | State | FFN | `SC_Rd` (Routed MoE) | `Attn_Rd` (Mixer) | `Attn_Wr` (Mixer) | `FFN_Rd` (Shared/Dense) | `FFN_Wr` (FFN Out) | `exp_norm` |
|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---:|
| **L0** | GDP (`S`) | — | — | `[0.33, 0.33, 0.33]` | `[0.02, 0.00, 0.06]` | — | — | — |
| **L1** | — | Dense | — | — | — | `[0.37, 0.37, 0.26]` | `[0.00, 0.00, 0.07]` | — |
| **L2** | GDP (`S`) | — | — | `[0.94, 0.00, 0.06]` | `[0.00, 0.05, 0.00]` | — | — | — |
| **L3** | — | Dense | — | — | — | `[0.00, 1.00, 0.00]` | `[0.00, 0.00, 0.06]` | — |
| **L4** | GDP (`S`) | — | — | `[0.35, 0.63, 0.02]` | `[0.06, 0.02, 0.00]` | — | — | — |
| **L5** | **MQA (KV)** | MoE | `[0.99, 0.00, 0.01]` | `[0.70, 0.29, 0.01]` | `[0.00, 0.02, 0.00]` | `[0.05, 0.95, 0.00]` | `[0.00, 0.02, 0.00]` | `1.88×` |
| **L7** | GDP (`S`) | MoE | `[0.89, 0.11, 0.00]` | `[0.00, 0.99, 0.01]` | `[0.01, 0.05, 0.00]` | `[0.00, 1.00, 0.00]` | `[0.00, 0.01, 0.22]` | `3.89×` |
| **L9** | GDP (`S`) | MoE | `[0.78, 0.22, 0.00]` | `[0.09, 0.89, 0.02]` | `[0.00, 0.07, 0.00]` | `[0.00, 0.98, 0.02]` | `[0.00, 0.02, 0.22]` | `3.31×` |
| **L11** | GDP (`S`) | — | — | `[0.00, 0.97, 0.03]` | `[0.09, 0.00, 0.13]` | — | — | — |
| **L12** | **MQA (KV)** | MoE | `[0.82, 0.18, 0.01]` | `[0.58, 0.42, 0.00]` | `[0.00, 0.06, 0.15]` | `[0.36, 0.64, 0.00]` | `[0.01, 0.03, 0.01]` | `2.34×` |
| **L14** | GDP (`S`) | MoE | `[0.99, 0.00, 0.01]` | `[0.41, 0.58, 0.00]` | `[0.06, 0.15, 0.00]` | `[0.17, 0.83, 0.00]` | `[0.01, 0.03, 0.16]` | `3.28×` |
| **L16** | GDP (`S`) | MoE | `[0.98, 0.00, 0.02]` | `[0.43, 0.56, 0.01]` | `[0.18, 0.00, 0.06]` | `[0.69, 0.29, 0.03]` | `[0.02, 0.04, 0.26]` | `2.91×` |
| **L18** | GDP (`S`) | MoE | `[0.90, 0.08, 0.01]` | `[0.46, 0.53, 0.01]` | `[0.00, 0.34, 0.65]` | `[0.29, 0.71, 0.00]` | `[0.03, 0.05, 0.02]` | `2.95×` |
| **L20** | GDP (`S`) | — | — | `[0.44, 0.55, 0.00]` | `[0.34, 0.00, 0.09]` | — | — | — |
| **L21** | **MQA (KV)** | MoE | `[0.77, 0.21, 0.02]` | `[0.59, 0.39, 0.02]` | `[0.14, 0.17, 0.10]` | `[0.52, 0.48, 0.00]` | `[0.05, 0.09, 0.02]` | `2.91×` |
| **L23** | GDP (`S`) | MoE | `[0.91, 0.00, 0.09]` | `[0.29, 0.71, 0.00]` | `[0.55, 0.37, 0.00]` | `[0.39, 0.58, 0.03]` | `[0.08, 0.08, 0.16]` | `3.20×` |
| **L25** | GDP (`S`) | MoE | `[0.98, 0.00, 0.02]` | `[0.27, 0.70, 0.03]` | `[1.00, 0.74, 0.36]` | `[0.34, 0.57, 0.09]` | `[0.13, 0.11, 0.05]` | `3.33×` |
| **L27** | GDP (`S`) | MoE | `[0.72, 0.28, 0.00]` | `[0.00, 0.97, 0.03]` | `[0.40, 1.11, 0.48]` | `[0.00, 1.00, 0.00]` | `[0.05, 0.18, 0.01]` | `3.73×` |
| **L29** | GDP (`S`) | — | — | `[0.00, 1.00, 0.00]` | `[0.27, 0.94, 0.04]` | — | — | — |
| **L30** | **MQA (KV)** | MoE | `[0.27, 0.71, 0.02]` | `[0.00, 1.00, 0.00]` | `[0.21, 0.73, 0.00]` | `[0.00, 1.00, 0.00]` | `[0.06, 0.27, 0.01]` | `3.50×` |
| **L32** | GDP (`S`) | MoE | `[0.38, 0.51, 0.11]` | `[0.01, 0.94, 0.05]` | `[0.19, 2.00, 0.00]` | `[0.00, 0.73, 0.27]` | `[0.03, 0.51, 0.00]` | `3.22×` |
| **L34** | GDP (`S`) | MoE | `[0.72, 0.20, 0.08]` | `[0.00, 0.87, 0.13]` | `[0.00, 2.00, 0.00]` | `[0.00, 0.98, 0.02]` | `[0.10, 0.63, 0.00]` | `3.47×` |
| **L36** | GDP (`S`) | MoE | `[0.20, 0.40, 0.41]` | `[0.62, 0.30, 0.09]` | `[0.44, 2.00, 0.00]` | `[0.71, 0.12, 0.17]` | `[0.08, 0.90, 0.01]` | `4.06×` |
| **L38** | GDP (`S`) | — | — | `[0.80, 0.19, 0.02]` | `[0.87, 0.00, 0.00]` | — | — | — |
| **L39** | **MQA (KV)** | MoE | `[0.98, 0.00, 0.02]` | `[0.87, 0.13, 0.00]` | `[1.01, 0.87, 0.00]` | `[0.90, 0.10, 0.00]` | `[0.29, 0.15, 0.00]` | `3.86×` |
| **L41** | GDP (`S`) | MoE | `[0.53, 0.05, 0.42]` | `[0.65, 0.21, 0.14]` | `[2.00, 0.00, 0.00]` | `[0.86, 0.14, 0.00]` | `[0.27, 0.55, 0.01]` | `4.22×` |
| **L43** | GDP (`S`) | MoE | `[0.77, 0.00, 0.23]` | `[0.34, 0.19, 0.47]` | `[1.20, 2.00, 0.19]` | `[0.15, 0.08, 0.76]` | `[0.55, 0.13, 0.00]` | `5.03×` |
| **L45** | GDP (`S`) | MoE | `[0.12, 0.03, 0.84]` | `[0.42, 0.30, 0.28]` | `[1.11, 2.00, 0.28]` | `[0.00, 0.00, 1.00]` | `[0.00, 0.85, 0.00]` | **`12.44×`** |
| **L47** | GDP (`S`) | — | — | `[0.28, 0.08, 0.64]` | `[0.00, 1.30, 0.91]` | — | — | — |
| **L48** | **MQA (KV)** | MoE | `[0.12, 0.05, 0.83]` | `[0.26, 0.06, 0.68]` | `[0.00, 0.03, 1.86]` | `[0.22, 0.03, 0.75]` | `[0.40, 0.40, 0.00]` | `7.25×` |
| **L50** | GDP (`S`) | MoE | `[0.33, 0.04, 0.63]` | `[0.67, 0.17, 0.16]` | `[0.00, 0.00, 2.00]` | `[0.41, 0.04, 0.54]` | `[0.44, 0.36, 0.03]` | `7.00×` |
| **L52** | GDP (`S`) | MoE | `[0.28, 0.00, 0.72]` | `[0.76, 0.24, 0.00]` | `[1.40, 2.00, 0.00]` | `[0.65, 0.12, 0.23]` | `[0.38, 0.01, 0.21]` | `7.69×` |
| **L54** | GDP (`S`) | MoE | `[0.26, 0.00, 0.74]` | `[0.58, 0.42, 0.00]` | `[0.02, 2.00, 0.00]` | `[0.71, 0.17, 0.11]` | `[0.44, 0.34, 0.03]` | `8.56×` |
| **L56** | GDP (`S`) | — | — | `[0.57, 0.22, 0.21]` | `[1.18, 1.97, 1.98]` | — | — | — |
| **L57** | **MQA (KV)** | MoE | `[0.25, 0.02, 0.74]` | `[0.21, 0.59, 0.20]` | `[2.00, 1.53, 0.21]` | `[0.66, 0.08, 0.26]` | `[0.47, 0.00, 0.00]` | `9.06×` |
| **L59** | GDP (`S`) | MoE | `[0.20, 0.02, 0.78]` | `[0.58, 0.33, 0.09]` | `[2.00, 0.00, 0.58]` | `[0.86, 0.00, 0.14]` | `[0.42, 0.03, 0.00]` | `11.00×` |
| **L61** | GDP (`S`) | MoE | `[0.29, 0.02, 0.70]` | `[0.49, 0.51, 0.00]` | `[2.00, 0.00, 1.19]` | `[1.00, 0.00, 0.00]` | `[0.63, 0.28, 0.00]` | `9.88×` |
| **L63** | GDP (`S`) | — | — | `[0.56, 0.44, 0.00]` | `[2.00, 1.87, 1.06]` | — | — | — |
| **L64** | **MQA (KV)** | MoE | `[0.28, 0.11, 0.61]` | `[0.00, 0.93, 0.07]` | `[2.00, 1.35, 2.00]` | `[0.69, 0.01, 0.30]` | `[0.42, 0.02, 0.32]` | `11.25×` |
| **L66** | GDP (`S`) | MoE | `[0.60, 0.08, 0.33]` | `[0.47, 0.53, 0.00]` | `[1.00, 0.00, 2.00]` | `[0.56, 0.01, 0.42]` | `[0.20, 0.60, 0.42]` | **`13.69×`** |
| **L68** | GDP (`S`) | — | — | `[0.76, 0.24, 0.00]` | `[0.67, 1.42, 2.00]` | — | — | — |
| **L69** | — | Dense | — | — | — | `[0.52, 0.04, 0.44]` | `[0.05, 1.47, 0.16]` | — |
| **L70** | GDP (`S`) | — | — | `[0.76, 0.16, 0.08]` | `[0.35, 2.00, 2.00]` | — | — | — |
| **L71** | — | Dense | — | — | — | `[0.51, 0.07, 0.43]` | `[0.04, 0.03, 0.04]` | — |
| **Out** | Readout | LM Head | — | — | — | **`[0.58, 0.04, 0.38]`** | — | — |

---

## 4. What the Weights Reveal: Natural Decouplings in Mistral-5-Nano

### 4.1 Band Lifecycle Summary (Cumulative Read/Write Activity per Regime)

| Regime | Blocks | Mixer Read `[B0, B1, B2]` | Mixer Write `[B0, B1, B2]` | FFN Read `[B0, B1, B2]` | FFN Write `[B0, B1, B2]` | MoE Router `SC_Rd` `[B0, B1, B2]` |
|---|---:|:---:|:---:|:---:|:---:|:---:|
| **Early** | `L0–L18` | `[4.3, 6.2, 0.5]` | `[0.4, 0.8, 1.1]` | `[1.9, 6.8, 0.3]` | `[0.1, 0.2, 1.0]` | **`[6.3, 0.6, 0.1]`** |
| **Mid-1** | `L20–L34` | `[1.6, 7.1, 0.3]` | `[3.1, 8.1, 1.1]` | `[1.2, 5.3, 0.4]` | `[0.5, 1.9, 0.3]` | `[4.7, 1.9, 0.3]` |
| **Transition** | `L36–L45` | `[3.7, 1.3, 1.0]` | `[6.6, 6.9, 0.5]` | `[2.6, 0.5, 1.9]` | `[1.2, 2.6, 0.0]` | `[2.6, 0.5, 1.9]` |
| **Deep** | `L47–L66` | `[5.4, 4.5, 2.0]` | `[13.6, 12.1, 13.8]` | **`[5.8, 0.5, 2.8]`** | **`[3.8, 2.0, 1.0]`** | **`[2.6, 0.3, 6.1]`** |
| **Tail** | `L68–L71` | `[1.5, 0.4, 0.1]` | `[1.0, 3.4, 4.0]` | `[1.0, 0.1, 0.9]` | `[0.1, 1.5, 0.2]` | — |

### 4.2 Five Concrete Detachments Found Directly in the Weights

#### Detachment A — **Early Regime (`L5–L18`): Write-Only Band 2 Express Bus & Detached Early MoEs**
- Across `L5, L7, L9, L12, L14, L16, L18`, **Band 0 is almost untouched by FFNs** (`cumulative FFNWr[0] = 0.1` across 7 MoE layers!), while **all 7 MoE routers read `78%–99%` from Band 0**!
- Meanwhile, **`L7, L9, L14, L16` MoEs dump `85%–96%` of their write gain into Band 2** (`wr = [0.00–0.02, 0.01–0.04, 0.16–0.26]`) — and **virtually nobody reads Band 2 until `L36–L45`**!
- Look at the exact write-to-next-read leakage on those transitions:
  - `L1 (Dense) → L2 (GDP)`: `Wr=[0.00, 0.00, 0.07] → Rd=[0.94, 0.00, 0.06]` (raw leak `0.004`)
  - `L3 (Dense) → L4 (GDP)`: `Wr=[0.00, 0.00, 0.06] → Rd=[0.35, 0.63, 0.02]` (raw leak `0.004`)
  - `L7 (MoE) → L9 (GDP & MoE)`: `Wr=[0.00, 0.01, 0.22]` → `L9 GDP Rd=[0.09, 0.89, 0.02]` (`0.011` leak), `L9 SC_Rd=[0.78, 0.22, 0.00]` (`0.002` leak!)
  - `L9 (MoE) → L11 (GDP)`: `Wr=[0.00, 0.02, 0.22] → Rd=[0.00, 0.97, 0.03]` (`0.022` leak)
  - `L14 (MoE) → L16 (GDP & MoE)`: `Wr=[0.01, 0.03, 0.16]` → `L16 GDP Rd=[0.43, 0.56, 0.01]` (`0.022` leak), `L16 SC_Rd=[0.98, 0.00, 0.02]` (`0.01` leak!)
  - `L16 (MoE) → L18 (GDP & MoE)`: `Wr=[0.02, 0.04, 0.26]` → `L18 GDP Rd=[0.46, 0.53, 0.01]` (`0.032` leak), `L18 SC_Rd=[0.90, 0.08, 0.01]` (`0.02` leak!)
- **Crucial Hardware Synergy:** Early layers `L5–L18` are empirically the **highest-entropy, worst-cache-hit-rate MoE layers** (`H ≈ 8.2` bits, `~455–475` unique experts active — generating the largest share of NVMe misses during decode!), AND they have the lowest `exp_norm` gain (`1.88–3.89×` vs `12.44–13.69×` deep). Because their routed outputs barely touch Band 0/1, **the exact layers that stall NVMe the most are also the most decoupled from the immediate next layers!**

#### Detachment B — **Deep Regime (`L48–L61`): MoEs Don't Feed Next MoE Routers Directly!**
- After the `L45` phase jump (`exp_norm` jumps `2.5×`, Band 2 dumps into both branches), the tracks **invert**:
  - Routed MoE routers (`SC_Rd`) read **63–83% Band 2**.
  - Shared experts (`FFN_Rd`) read **65–100% Band 0**.
  - **MoE writes (`FFN_Wr`) go almost exclusively to Band 0 & Band 1 — ZERO (or `≤0.03`) to Band 2** on `L45, L48, L50, L54, L57, L59, L61`!
- Specifically:
  - `L43 MoE → L45 SC_Rd`: `Wr=[0.55, 0.13, 0.00] → SC_Rd=[0.12, 0.03, 0.84]` (**0% Band 2 write!**)
  - `L45 MoE → L47 GDP`: `Wr=[0.00, 0.85, 0.00] → Rd=[0.28, 0.08, 0.64]` (8% leak)
  - `L48 MoE → L50 SC_Rd`: `Wr=[0.40, 0.40, 0.00] → SC_Rd=[0.33, 0.04, 0.63]`
  - `L50 MoE → L52 SC_Rd`: `Wr=[0.44, 0.36, 0.03] → SC_Rd=[0.28, 0.00, 0.72]`
  - `L57 MoE → L59 SC_Rd`: `Wr=[0.47, 0.00, 0.00] → SC_Rd=[0.20, 0.02, 0.78]`
  - `L59 MoE → L61 SC_Rd`: `Wr=[0.42, 0.03, 0.00] → SC_Rd=[0.29, 0.02, 0.70]`
- Instead, Band 2 in the deep regime is written by the **Mixers** (`L48 MQA`, `L50 GDP`, `L56 GDP`, `L59 GDP`, `L61 GDP`, `L63 GDP`, `L64 MQA`).
- Also note **`L50 GDP → L52/L54 GDP`**: `L50 GDP` writes **100% Band 2 (`[0.00, 0.00, 2.00]`)**, while `L52 GDP` (`[0.76, 0.24, 0.00]`) and `L54 GDP` (`[0.58, 0.42, 0.00]`) read **0% Band 2**!

#### Detachment C — **Intra-Block Mixer $\perp$ Shared FFN Decoupling (`L43, L45`, plus small write at `L5, L7, L12`)**
- At `L45`, `GDP` writes `[1.11, 2.00, 0.28]` while `Shared_L45` reads **100% Band 2 (`[0.00, 0.00, 1.00]`)** (only 8.3% fractional overlap).
- At `L43`, `GDP` writes `[1.20, 2.00, 0.19]` while `Shared_L43` reads `76% Band 2`.
- At `L12`, `MQA` writes `[0.00, 0.06, 0.15]` while `Shared_L12` reads `[0.36, 0.64, 0.00]` (0% Band 2).

#### Detachment D — **KV-Cache vs. `S`-Matrix vs. Stateless Layer Separation**
- Only **8 blocks** (`L5, L12, L21, L30, L39, L48, L57, L64`) touch the MQA KV cache.
- **32 blocks** touch GDP `S` (constant 27.7 MB).
- **32 sublayers** (`4 Dense + 28 MoE`) have **zero cross-token state**.
- Notice also: **`L66–L71`** (after the final MQA `L64`) has NO KV cache — only 2 GDP layers (`L68, L70`), 1 MoE (`L66`), and 2 Dense FFNs (`L69, L71`). And `FINAL_READOUT` reads **`[57.6% Band 0, 4.1% Band 1, 38.3% Band 2]`** (Band 1 is almost ignored at final readout!).

#### Detachment E — **Hard Coupling Barriers (Where You CANNOT Break Dependencies)**
- **`L23–L39` (Mid-1 / Transition):** Mixers (`Attn_Wr`) and FFNs (`FFN_Wr`) heavily read and write **Band 1** back-and-forth (`MixWr[1]=8.1, MixRd[1]=7.1`). Breaking dependencies here would cause large activation drift.
- **Deep Mixers (`L48, L52, L56, L57, L59, L61, L63, L64`):** Write with huge gain (`1.4–2.0`) to Band 0/1/2 and feed the loud `7.0–13.7×` `exp_norm` regime — deep errors amplify `~5–8×` more than early errors.
- **Shared vs. Routed Coupling:** Because `FFN_Wr` writes `u = shared_out + routed_out` using the same `write_logit`, any deferred-write scheme should execute the resident `Shared_L` **immediately** (0 NVMe stall!) and defer **only** the slow NVMe-backed `routed_out`!

---

## 5. Concrete Ideas & Questions to Discuss with Gemini Chat

Here are the highest-leverage research directions unlocked by this dependency graph:

1. **Asynchronous / Deferred-Write Early MoE Pipeline (`L5–L18` "Super-Block"):**
   - **Idea:** Run `L5–L18` Mixers (`GDP`/`MQA`) + resident `Shared` experts straight through without waiting for NVMe-missed `Routed` experts in `L5, L7, L9, L12, L14, L16`! Instead:
     1. Fire routers for `L5, L7, L9, L12, L14, L16` early (since Band 0 is almost frozen, even `L7..L16` routers can be evaluated early or right as each block's GDP completes!).
     2. Issue **all** missing NVMe reads across `L5–L16` together as one deep **QD=32–64** parallel batch (massive NVMe + OCuLink throughput boost over per-layer serialized stalls!).
     3. Keep running `L5..L18` GPU mixers/shared experts on `Band 0/1`, while completed early MoEs asynchronously accumulate their `wr_s * routed_out` onto `Band 2` (weighted by the exact known scalar `prod(ret_2)` product up to the merge point!) **before `L36` reads Band 2**.
   - **Key Question for Gemini:** How much KLD error comes from dropping/deferring the tiny `0.01–0.04` Band-1 leak of `L7, L9, L14, L16` routed outputs (while keeping `Shared` exact on Band 1 and keeping `Band 2` 100% exact by the time `L36` reads it)? Could a **1-step stale or deferred Band-1 correction** (or only deferring the 1–3 NVMe-missed experts out of 10, while applying the 7–9 VRAM-hit experts immediately!) keep KLD `< 0.002`?

2. **Exact-Retention-Adjusted Multi-Layer Router Lookahead (`L+1, L+2, L+3`):**
   - Today, `nemochonk-rs` evaluates `L+1 / L+2` routers directly on the current `[S0, S1, S2]` stream.
   - Because `ret_s` is known statically for every intervening sublayer, we can pre-scale `[S0, S1, S2]` by `prod(ret_s)` and **subtract/account for** known near-zero writes on Band 0 (`L5–L18`) or Band 2 (`L48–L61`).
   - **Key Question:** In `L5–L18` (Band 0 frozen) and `L48–L61` (Band 2 untouched by MoE writes), how far ahead (`L+2, L+3, L+4`) can we predict exact routing with `>70–85%` recall without any learned predictor?

3. **Split-Band Staggered Execution (Band-2 MoE Wave vs. Band-0/1 Mixer Wave in `L48–L61`):**
   - In `L48–L61`, `SC_Rd` reads ~70–80% Band 2, while `FFN_Wr` writes ~0% to Band 2 (writes Band 0/1).
   - **Key Question:** If `L57` and `L59` MoE outputs only touch Band 0 (`[0.47, 0, 0]` and `[0.42, 0.03, 0]`), and `L59/L61` routers read 70–78% Band 2 + 20–29% Band 0, can we overlap **CPU AVX2 RAM-expert execution** or **NVMe wave-2 prefetch** of `L57` across `L59`'s router/GDP without stalling the critical path?

4. **Token-Level Pipelining / Micro-Batching Across Detached Bands (Prefill & MTP Verify):**
   - During **MTP verify (`T=4` tokens)** or **prefill**, GPU utilization on small MQA/GDP kernels can be memory-bound while NVMe waits.
   - **Key Question:** Can we pipeline **Token `t+1`'s Early Band-0/1 work** concurrently with **Token `t`'s Deep Band-2/MoE NVMe stall**, or does GDP's sequential `S` recurrence per layer force intra-layer token serialization (meaning pipelining must be **layer-staggered**, i.e., Token `t` in Deep Regime `L48–L71` while Token `t+1` is already in Early Regime `L0–L18` — GPipe-style single-GPU pipeline)?
   - *(Note on single-token decode: Token `t+1` doesn't exist until Token `t`'s LM head finishes, EXCEPT during **MTP speculative decoding** where we already have `K=3` draft tokens in hand!)*

5. **Selective Recompute / Partial-State Checkpointing & Early-Exit Drafting:**
   - Only 8 layers have KV cache; Band 2 is write-only until `L36–L45`; Band 1 is only `4.1%` of `FINAL_READOUT`.
   - **Key Question:** Can a tiny **Band-0/Band-2 linear probe** at `L45` or `L54` predict easy syntax tokens early (layer-skipping / early-exit self-speculation), OR does the `L45–L66` `exp_norm` ramp (`12.4–13.7×`) mean late MoEs are mandatory for calibration?

6. **Mathematical Formalization (DAG Critical Path & Perturbation Bound):**
   - Ask Gemini to analyze the **weighted directed acyclic graph (DAG)** defined by Table 3 where edge weight $e(A \to B) = \sum_{s=0}^2 \text{wr}_A[s] \cdot \hat{f}_B[s]$:
     - What is the **minimum critical-path depth** if we prune/defer edges with $e(A \to B) < \epsilon$ (separating **Routed MoE misses** vs **VRAM hits + Shared + Mixers**)?
     - Can we bound output logit KLD as a function of $\epsilon \cdot \text{exp\_norm}_A \cdot \|u_{\text{miss}}\| / \|S_s\|$?
     - Is there a clean **predictor-corrector** scheme (compute next block speculatively assuming missing early-MoE Band-1 leak = 0, and only add the exact Band-2 contribution before `L36`, since Band 2 isn't read yet)?
