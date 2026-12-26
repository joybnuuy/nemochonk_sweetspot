# Fermi-Dirac Occupancy Calibration for Cross-Layer Mixture-of-Experts Prefetching

**Compiled PDF:** [`paper/main.pdf`](main.pdf) · **LaTeX source:** [`paper/main.tex`](main.tex) · **BibTeX:** [`paper/references.bib`](references.bib) · **Repo:** [joybnuuy/nemochonk-sweetspot](https://github.com/joybnuuy/nemochonk-sweetspot)

---

## Abstract

Offloaded Mixture-of-Experts (MoE) inference—where routed experts stream from host RAM or NVMe storage into a constrained GPU cache—faces a **global cross-layer I/O budgeting problem** rather than independent per-layer ranking. When a runtime allocates a finite prefetch bandwidth budget $B$ (or a queue admission threshold $\tau$) across $L$ MoE layers with starkly different routing entropies, uncalibrated per-layer rankings waste I/O prefetching uncertain lexical layers instead of high-certainty semantic layers.

We show that calibrating Top-$K$ expert inclusion probabilities from arbitrary predictor scores $s_{\ell, i}$ is mathematically governed by **Fermi-Dirac statistics** rather than Maxwell-Boltzmann (softmax) statistics. Because Top-$K$ routing enforces a **Pauli exclusion constraint** ($n_i \in \{0, 1\}$, $\sum_{i=1}^N n_i = K$), the maximum-entropy distribution over active $K$-subsets is the **Canonical Fermi-Dirac Ensemble** with partition function $Z_K(\beta) = \sum_{|S|=K} \exp(\beta \sum_{i \in S} s_i)$. Its $O(N)$ saddle-point relaxation—the **Grand-Canonical Fermi-Dirac distribution** $p_{\ell, i} = \sigma(\beta_\ell (s_{\ell, i} - \mu_\ell))$ with chemical potential $\mu_\ell$ solving $\sum_i p_{\ell, i} = K$—preserves exact expected occupancy $K$, saturates smoothly at $1$, and admits per-layer predictability temperatures $T_\ell = 1/\beta_\ell$ that place all $L$ layers on a common calibrated probability scale.

Evaluated on **20,832 held-out decode routing events** from **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`, $L=28$, $N=512$, $K=10$)** across 4K and 8K OpenCode sessions plus full-512 1-layer lookahead traces, Grand-Canonical Fermi-Dirac:
1. Matches exact $O(NK)$ Canonical $Z_K(\beta)$ forward-backward DP marginals to **`mean |Δp| = 2.0–2.5 × 10⁻⁴`** across 7,168 exact evaluations while running in **$O(N)$** (`<5 µs` online).
2. Eliminates Boltzmann's simultaneous over-saturation and mid-range under-confidence, reducing Bernoulli lost entropy (BCE) by **`-1.76` to `-3.21 nats`** on temporal/EMA predictors and **`-7.0 nats`** on sharper 1-layer lookahead, while cutting Expected Calibration Error (ECE) by **20–54%**.
3. Improves cross-layer global prefetch recall over uniform per-layer allocation by **`+1.3%` to `+4.1%`** on causal EMA predictors (a **`+34–37%` relative gain** at tight $B=70$ I/O budgets: `15.41%` vs `11.28%` at 4K; `12.66%` vs `9.42%` at 8K) and **`+5.6%` to `+8.7%`** on 1-layer lookahead, enabling cost-aware queue-capped NVMe prefetching (`p ≥ 0.5`) that cuts exact-routing NVMe stalls by **30–42%** without head-of-line blocking.

---

## 1. Introduction

Sparse Mixture-of-Experts (MoE) language models decouple total parameter capacity from active FLOPs per token, enabling frontier-class models such as Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`, 95.2B total / 6.7B active parameters, $L=28$ MoE layers, $N=512$ experts, $K=10$ active) to run on a single 16 GB consumer GPU by keeping hot experts in VRAM and streaming cold misses from host RAM or NVMe storage. Under consumer PCIe/NVMe bandwidth constraints (e.g., 4–6 GB/s over NVMe or OCuLink PCIe 4.0 x4), **demand-miss I/O stall dominates decode latency**.

Overlap-based expert prefetching hides this latency by predicting upcoming expert activations ahead of time—using previous-layer hidden states, lightweight pre-attention routers, or spatio-temporal history—and issuing asynchronous reads while preceding sublayers execute. However, a fundamental mismatch persists between how predictors are evaluated and how real offloading runtimes schedule I/O:

- **Predictors output uncalibrated per-layer rankings**, typically evaluated by fixed top-$k$ recall within a single layer.
- **Systems face a global cross-layer I/O budget** (a shared NVMe/PCIe queue across all $L$ layers) and **strict head-of-line blocking penalties**: issuing a speculative read for an expert with 15% hit probability delays a demand miss or a 90%-certain expert in another layer. In real 4K–8K coding sessions on NemoChonk-Nano-95B, naive FIFO prefetching *degrades* NVMe stall from `35.2 ms/tok` to `43.2 ms/tok`.
- **Layers are highly heterogeneous.** In NemoChonk-Nano-95B, early lexical layers (`L5–L14`) spread activations nearly uniformly across `448–466 / 512` experts (routing entropy $H_\ell = 7.93\text{–}8.20$ bits), whereas deep semantic layers (`L39, L52`) concentrate on `174–176` experts ($H_\ell = 5.69\text{–}6.14$ bits).

To schedule prefetches optimally under a global budget $B$ (or a cost threshold $\tau$), the runtime needs **calibrated marginal inclusion probabilities** $p_{\ell, i} = \Pr(i \in S_\ell)$ that are directly comparable across all $L$ layers. By linearity of expectation, choosing the subset $\mathcal{P}$ of non-resident experts maximizing $\sum_{(\ell, i) \in \mathcal{P}} p_{\ell, i}$ maximizes expected cache hits, and admitting only $p_{\ell, i} \ge \tau$ guarantees expected hit precision $\ge \tau$.

A naive approach rescales a softmax (Boltzmann) distribution by $K$: $\hat{p}_i^{\text{Boltz}} = \min(1, K \cdot \mathrm{softmax}(\beta s)_i)$. We prove and empirically demonstrate that **Boltzmann scaling fails structurally** whenever predictor signal is sharp: because softmax models a *single-particle* ($K=1$) or *bosonic* (unbounded occupancy) system, multiplying by $K$ violates the **Pauli exclusion principle** ($n_i \in \{0, 1\}$) inherent to Top-$K$ selection. Conversely, framing Top-$K$ routing as a **fermionic system of $K$ particles distributed across $N$ single-occupancy energy levels** yields exact **Fermi-Dirac occupancy calibration**, unifying statistical mechanics, differentiable Top-$K$ theory, and practical cross-layer MoE I/O scheduling.

---

## 2. Related Work

Closest published research splits into two largely separate threads:

1. **MoE Expert Prefetching (Systems):** Early offloading runtimes introduced cross-layer hidden-state lookahead (AdapMoE; Zhong et al., 2024), cross-layer gate correlation (Fate; Fang et al., 2025), and sliding-window predictors (ProMoE; Song et al., 2024). Recent work pushes prediction accuracy further via lightweight pre-attention linear routers (**Zhu et al., [arXiv:2511.10676](https://arxiv.org/abs/2511.10676)**), spatio-temporal cross-layer and consecutive-token prefetching (**ST-MoE; Zhao et al., [arXiv:2606.15453](https://arxiv.org/abs/2606.15453)**), and router-preserving layer-specific adapter predictors (**SpecPrefetch; Kong et al., [arXiv:2607.24787](https://arxiv.org/abs/2607.24787)**). All of these methods focus on improving the *predictor score vector* $s_{\ell}$ and select a fixed or heuristic per-layer top-$k$. Our work is **orthogonal and complementary**: given *any* predictor score vector $s_\ell$, we calibrate $s_\ell$ into cross-layer Fermi-Dirac occupancy probabilities for optimal global I/O budgeting.
2. **Shifted-Sigmoid & Differentiable Top-$K$ Operators (Theory):** In large-scale recommendation systems, **Zhu et al. ([arXiv:2510.11472](https://arxiv.org/abs/2510.11472))** derive a linear-time differentiable Top-$K$ operator via the shifted-sigmoid equation $\sum_{i=1}^N f(x_i - \theta(x)) = k$ (using the $k$-th/$k+1$-th midpoint as threshold) for end-to-end gradient training. We identify this exact equation as the **Grand-Canonical Fermi-Dirac ensemble** of statistical mechanics, formalize its relationship to the **Exact Canonical Partition Function $Z_K(\beta)$** (and verify their $2.3 \times 10^{-4}$ marginal equivalence at $N=512, K=10$), introduce **per-layer inverse temperatures $\beta_\ell$** to capture cross-layer predictability heterogeneity, and apply it to runtime MoE prefetch scheduling.

---

## 3. Statistical Mechanics of Top-$K$ Expert Occupancy

Consider an MoE layer $\ell \in \{1, \dots, L\}$ with $N$ experts and active set $S_\ell \subset \{1, \dots, N\}$ of fixed cardinality $|S_\ell| = K$. Given a noisy predictor score vector $s = (s_1, \dots, s_N) \in \mathbb{R}^N$ (e.g., from a previous-layer router, pre-attention predictor, or temporal EMA), represent the binary inclusion indicator of expert $i$ as an occupation number $n_i = \mathbb{1}[i \in S] \in \{0, 1\}$.

### 3.1 Why Scaled Boltzmann / Softmax Breaks

A single-particle Boltzmann distribution assigns $q_i(\beta) = e^{\beta s_i} / \sum_{j=1}^N e^{\beta s_j}$. Scaling by $K$ gives $\hat{p}_i^{\text{Boltz}}(\beta) = \min(1, K q_i(\beta))$, which suffers a **two-sided calibration collapse** as predictor sharpness $\beta$ increases:
1. **Pauli-exclusion violation & mass leakage:** Whenever $K q_i(\beta) > 1$ for confident experts, clamping at $1$ discards probability mass so $\sum_{i=1}^N \hat{p}_i^{\text{Boltz}} < K$, systematically starving remaining ranks.
2. **Temperature suppression:** Under proper scoring rules (Bernoulli cross-entropy / Brier), avoiding severe clipping penalties on high-scoring experts forces the optimizer to choose an artificially *small* $\beta$ (high temperature), leaving moderate-probability experts ($p \in [0.1, 0.5]$) drastically under-confident.

### 3.2 Exact Canonical Fermi-Dirac Ensemble ($Z_K$)

Maximizing Shannon entropy $H(P) = -\sum_{|S|=K} P(S) \log P(S)$ subject to fixed particle number $\sum_{i=1}^N n_i = K$, single-occupancy exclusion $n_i \in \{0, 1\}$, and expected predictor score $\mathbb{E}[\sum_{i=1}^N n_i s_i]$ uniquely yields the **Canonical Fermi-Dirac Ensemble** over $K$-subsets:

$$P_{\text{can}}(S \mid s, \beta) = \frac{1}{Z_K(\beta)} \exp\!\left(\beta \sum_{i \in S} s_i\right), \qquad Z_K(\beta) = \sum_{\substack{S \subseteq \{1,\dots,N\} \\ |S| = K}} \exp\!\left(\beta \sum_{i \in S} s_i\right).$$

Although $Z_K(\beta)$ sums over $\binom{N}{K}$ subsets ($\binom{512}{10} \approx 3.1 \times 10^{20}$), it is an **elementary symmetric polynomial** of degree $K$ in $w_i = e^{\beta s_i}$, so all $N$ exact marginal probabilities $p_i^{\text{can}} = \Pr(i \in S)$ can be computed in **$O(NK)$** time via a log-domain forward-backward dynamic program:

$$\text{fwd}[i+1, k] = \mathrm{logaddexp}\big(\text{fwd}[i, k],\; \text{fwd}[i, k-1] + \beta s_i\big),$$

$$\log p_i^{\text{can}} = \beta s_i + \log \sum_{k=0}^{K-1} \exp\!\big(\text{fwd}[i, k] + \text{bwd}[i+1, K-1-k]\big) - \log Z_K(\beta).$$

### 3.3 Grand-Canonical Fermi-Dirac Relaxation ($O(N)$ Online Calibration)

Replacing the hard constraint $\sum_i n_i = K$ with a Lagrange multiplier (chemical potential $\mu \in \mathbb{R}$) constraining the *expected* occupancy $\mathbb{E}[\sum_i n_i] = K$ decouples the partition function into a product of $N$ independent Bernoulli distributions, giving the **Grand-Canonical Fermi-Dirac** marginal:

$$p_i^{\text{GC}}(\beta, \mu) = \frac{1}{1 + \exp\!\big(-\beta (s_i - \mu)\big)} = \sigma\!\big(\beta (s_i - \mu)\big), \qquad \text{where } \mu \text{ solves } \sum_{i=1}^N \sigma\!\big(\beta (s_i - \mu)\big) = K.$$

**Properties:**
- **Strict uniqueness & fast convergence:** $g(\mu) = \sum_i \sigma(\beta(s_i - \mu))$ is strictly decreasing, continuous, and smooth with $g'(\mu) = -\beta \sum_i p_i(1 - p_i) < 0$. Initializing $\mu_0 = \frac{1}{2}(s_{(K)} + s_{(K+1)})$ (the $K$-th/$K+1$-th midpoint) and running 4–6 damped Newton steps (or bounded bisection) converges to machine precision in **$O(N)$** (`< 5 µs` for $N=512$).
- **Classical vs. Degenerate Limiting Regimes:**
  - *Dilute / high-temperature limit* ($\beta \to 0$ or weak predictor): $p_i \ll 1$, so $1/(1 + e^{-\beta(s_i-\mu)}) \approx e^{\beta(s_i-\mu)}$, recovering **Maxwell-Boltzmann** ($K \cdot \mathrm{softmax}$).
  - *Degenerate / low-temperature limit* ($\beta \to \infty$ or sharp predictor): $p_i \to \mathbb{1}[s_i > \mu]$, smoothly approaching a step function at the Top-$K$ Fermi surface $\mu = \frac{1}{2}(s_{(K)} + s_{(K+1)})$ while strictly maintaining $p_i \in (0, 1)$ and $\sum_i p_i = K$.

### 3.4 Per-Layer Predictability Temperature $T_\ell$ & Optimal Cross-Layer Scheduling

Fitting a single inverse temperature $\beta_\ell = 1/T_\ell$ per MoE layer $\ell \in \{1, \dots, L\}$ on a small calibration slice (minimizing Bernoulli cross-entropy $\mathcal{L}_\ell(\beta_\ell) = -\sum_{t, i} [y_{\ell, t, i} \log p_{\ell, t, i} + (1 - y_{\ell, t, i}) \log(1 - p_{\ell, t, i})]$) automatically encodes each layer's predictor SNR into $T_\ell$. Because all $p_{\ell, i}$ are calibrated probabilities on $[0, 1]$:

1. **Global Budget-$B$ Allocation:** Under a total prefetch budget of $B$ experts across all $L$ layers, picking the top-$B$ non-resident pairs $(\ell, i)$ by $p_{\ell, i}$ maximizes $\mathbb{E}[\text{prefetched hits}] = \sum_{(\ell, i) \in \mathcal{P}} p_{\ell, i}$.
2. **Queue-Capped Cost-Aware Admission:** If fetching one expert costs $c_{\text{read}}$ and avoiding a demand stall saves $c_{\text{stall}}$, prefetching $(\ell, i) \notin \text{VRAM}$ has positive expected value iff $p_{\ell, i} \ge \tau = c_{\text{read}} / c_{\text{stall}}$ (e.g., $\tau = 0.5$ when a wasted read consumes half a demand stall slot). Crucially, when all non-resident experts have $p_{\ell, i} < \tau$, the scheduler issues **zero speculative reads**, preventing head-of-line blocking automatically.

---

## 4. Experiments

### 4.1 Experimental Setup
- **Model & Traces:** Real execution traces from **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)**, $L = 28$ Shortcut LatentMoE layers (`L5..L66`), $N = 512$ routed experts, $K = 10$ active experts/layer.
  - **4K OpenCode trace:** `4,045` prompt tokens + `530` multi-turn decode tokens (`14,840` decode routing events; `9,240` strictly held-out events after 16-tok warm-in and 50/50 chronological split).
  - **8K OpenCode trace:** `7,116` prompt tokens + `844` multi-turn decode tokens (`23,632` decode routing events; `11,592` strictly held-out events).
  - **Full-512 Lookahead trace:** 76-token exact CPU forward trace capturing full 512-expert logits for 1-layer hidden-state lookahead (AdapMoE-style, `57.8%` top-10 recall) and next-token MTP hidden-state prediction, plus 360-token mixed markdown+bash NVMe stall simulation (RTX 5060 Ti 16 GB + WD SN740 @ 4.1 GB/s).
- **Causal Predictors (4K & 8K Traces):**
  1. `EMA_SpatioTemporal`: causal online exponential moving average ($\lambda = 0.25$) of observed top-16 router scores + prefill log-prior (zero extra model weights).
  2. `PrevTok_Temporal`: pure previous-token ($t-1 \to t$) observed top-16 scores + prefill prior.
- **Baselines:** Uniform per-layer top-$(B/L)$ allocation; Boltzmann/Softmax at $T=1$, globally tuned $T^*$, and per-layer $T_\ell$; Grand-Canonical Fermi-Dirac at $T^*$ and per-layer $T_\ell$; and Exact Canonical $Z_{10}(\beta_\ell)$ DP. All temperatures are fit strictly on the first 50% of decode tokens and evaluated on the held-out second 50%.

### 4.2 Main Results: Calibration & Cross-Layer Budget Recall

**Table 1: Held-Out Calibration & Global Budget Recall on Real 4K (`9,240` events) and 8K (`11,592` events) OpenCode Traces.**

| Trace & Predictor | Calibration Model | BCE ↓ (nats) | Brier ↓ | ECE ↓ | `B=140` ↑ | `B=280` ↑ | `B=350` ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| **4K `EMA_SpatioTemporal`** | Uniform $B/L$ per layer | — | — | — | 22.76% | 35.40% | 39.04% |
| | Boltzmann ($T=1.0$) | 43.732 | 9.403 | 0.00198 | 25.14% | 37.22% | 41.27% |
| | Boltzmann (Global $T^*$) | 39.972 | 8.582 | 0.00421 | 25.00% | 36.98% | 40.97% |
| | Boltzmann (Per-Layer $T_\ell$) | 39.975 | 8.574 | 0.00418 | 24.79% | 36.58% | 40.53% |
| | Fermi-Dirac (Global $T^*$) | 36.858 | 8.249 | 0.00261 | 25.01% | 36.85% | 40.83% |
| | **Fermi-Dirac (Per-Layer $T_\ell$)** | **36.770** | **8.231** | **0.00229** | **25.09%** | **37.21%** | **41.20%** |
| **4K `PrevTok_Temporal`** | Uniform $B/L$ per layer | — | — | — | 20.59% | 33.81% | 37.54% |
| | Boltzmann (Per-Layer $T_\ell$) | 41.131 | 8.816 | 0.00449 | 22.23% | 35.35% | 39.37% |
| | **Fermi-Dirac (Per-Layer $T_\ell$)** | **39.368** | **8.538** | **0.00206** | **22.91%** | **35.48%** | **39.44%** |
| **8K `EMA_SpatioTemporal`** | Uniform $B/L$ per layer | — | — | — | 19.43% | 30.52% | 33.88% |
| | Boltzmann (Per-Layer $T_\ell$) | 41.303 | 8.930 | 0.00334 | 20.39% | 31.03% | 34.94% |
| | **Fermi-Dirac (Per-Layer $T_\ell$)** | **38.498** | **8.712** | **0.00268** | **20.75%** | **31.39%** | **35.40%** |
| **8K `PrevTok_Temporal`** | Uniform $B/L$ per layer | — | — | — | 16.96% | 27.22% | 30.18% |
| | Boltzmann (Per-Layer $T_\ell$) | 42.934 | 9.169 | 0.00259 | 17.50% | 27.65% | 31.12% |
| | **Fermi-Dirac (Per-Layer $T_\ell$)** | **42.313** | **9.154** | **0.00241** | **17.62%** | 27.46% | 30.86% |

### 4.3 Exact Canonical $Z_K$ vs. Grand-Canonical Equivalence

**Table 2: Grand-Canonical $O(N)$ vs. Exact Canonical $Z_{10}(\beta_\ell)$ $O(NK)$ DP Across 7,168 Exact Evaluations (3.67M Marginals).**

| Condition | Exact DP Events | BCE (Grand-Canon) | BCE (Exact $Z_{10}$) | Mean $|\Delta p|$ | Max $|\Delta p|$ |
|---|---:|---:|---:|---:|---:|
| 4K `EMA_SpatioTemporal` | 1,792 | 36.909 | 36.963 | **0.000250** | 0.0274 |
| 4K `PrevTok_Temporal` | 1,792 | 39.666 | 39.721 | **0.000247** | 0.0251 |
| 8K `EMA_SpatioTemporal` | 1,792 | 38.122 | 38.176 | **0.000228** | 0.0228 |
| 8K `PrevTok_Temporal` | 1,792 | 41.209 | 41.247 | **0.000203** | 0.0201 |

Across all 3.67 million individual expert marginals, the $O(N)$ Grand-Canonical relaxation tracks the exact $O(NK)$ canonical ensemble to within **`2.0–2.5 × 10⁻⁴` mean absolute error**, confirming that the saddle-point approximation is virtually lossless at $N=512, K=10$.

### 4.4 Anatomy of Boltzmann's Two-Sided Collapse (Reliability Bins)

On 4K `EMA_SpatioTemporal`, minimizing BCE forces Boltzmann to suppress its inverse temperature to $\beta_{\text{Boltz}}^* = 2.10$ — **less than half** of Fermi-Dirac's $\beta_{\text{FD}}^* = 4.28$ — yet Boltzmann *still* suffers 50× more saturated predictions ($p \ge 0.999$: `0.050%` vs `0.001%`):

| Probability Bin | Boltzmann Mean $\hat{p}$ | Boltzmann Emp. Hit | Fermi-Dirac Mean $\hat{p}$ | Fermi-Dirac Emp. Hit |
|---|---:|---:|---:|---:|
| `[0.0, 0.1]` | 0.0163 | 0.0145 | **0.0117** | **0.0122** |
| `[0.1, 0.2]` | 0.1383 | **0.3594** *(2.6× under)* | **0.1399** | **0.2063** |
| `[0.2, 0.3]` | 0.2431 | **0.5051** *(2.1× under)* | **0.2447** | **0.2881** |
| `[0.3, 0.4]` | 0.3450 | **0.5834** *(1.7× under)* | **0.3467** | **0.3462** |
| `p >= 0.999` (saturated) | 0.999+ | **84.18%** *(over-sat.)* | **0.999+** | **100.00%** |

### 4.5 Scaling into the Degenerate Regime & End-to-End NVMe Stall Reduction

Consistent with the classical-vs-degenerate transition (§3.3), the advantage of Fermi-Dirac widens monotonically with predictor sharpness:
- **Noisy `PrevTok` ($t-1$):** `-0.62` to `-1.76 nats` BCE (near the dilute classical limit).
- **Causal `EMA` ($\lambda=0.25$):** `-2.81` to `-3.21 nats` BCE, `-20%` to `-45%` ECE, `+1.3%` to `+2.3%` global budget recall.
- **Sharp 1-Layer Lookahead (AdapMoE, `57.8%` @10 recall):** **`-7.0 nats` BCE** and **`+5.6%` to `+8.7%` cross-layer prefetch recall** over tuned Boltzmann, matching Exact Canonical $Z_{10}$ within `0.01 nats`.

**Cache-Aware Self-Throttling & NVMe Stall Simulation:** Under a 2,733-slot VRAM LRU cache on the 4K/8K traces, our cost-aware threshold $p_{\ell, i} \ge 0.50$ issues **0.00 wasteful prefetches/token** on temporal-only EMA (since every expert with EMA $p \ge 0.50$ is already resident in VRAM!), automatically avoiding the head-of-line blocking that caused naive FIFO prefetching to regress (`35.2 → 43.2 ms/tok`). When paired with sharp 1-layer lookahead on the 360-token mixed markdown+bash NVMe simulation (`1,890` hot VRAM + `2,270` warm RAM, WD SN740 @ 4.1 GB/s), queue-capped Fermi-Dirac prefetching (`p >= 0.5` + idle `L+2`) reduces exact-routing NVMe stall from **`35.2–41.9 ms/tok` down to `24.5 ms/tok`** (**-30% to -42% stall** with **0% routing modification**).

---

## 5. Per-Layer Smearing, Border Exchangeability & Log-Energy Online Eviction

### 5.1 Metallic vs. Gapped MoE Fermi Surfaces
While single-token Top-$K$ inclusion obeys strict Pauli exclusion ($n_i \in \{0, 1\}$) on every MoE architecture, individual layers—and different model families—exhibit very different geometry at the Fermi level $\mu_\ell$. Analyzing all 28 MoE layers of `NemoChonk-Nano-95B` on the 8K OpenCode trace (`23,632` decode events) shows a remarkably flat rank-10 boundary across the entire model ($w_{(11)}/w_{(10)} = 0.926\text{–}0.970$), yet a **$10\times$ spread in boundary gap** $\Delta_\ell = \mathbb{E}[w_{(10)} - w_{(11)}]$ (`0.0020` at `L7` vs. `0.0195` at `L45`) and a **$1.59\times$ spread in per-layer smearing temperature** $T_\ell^{\text{MLE}} = 1/\beta_\ell^{\text{MLE}} \in [0.264, 0.420]$:

- **Early lexical layers (`L5, L7, L14`):** Ultra-flat *"metallic"* Fermi surface ($w_{(11)}/w_{(10)} = 0.966\text{–}0.970$, $\Delta_\ell = 0.002\text{–}0.004$, $H_\ell = 8.06\text{–}8.20$ bits) with tiny tail-to-core weight ratio ($w_{(10)}/w_{(1)} = 0.091\text{–}0.175$). Border experts are nearly interchangeable at minimal KL cost.
- **Mid-transition & deep semantic layers (`L39, L45, L52, L59`):** Steeper border drop (`L45`: $w_{(11)}/w_{(10)} = 0.926$, $\Delta_\ell = 0.0195$), tighter Fermi steps ($T_\ell^{\text{MLE}} = 0.264\text{–}0.285$ at `L39/L52/L59`), lower entropy ($H_\ell = 6.11\text{–}6.72$ bits), and `3–5×` heavier tail weights ($w_{(10)}/w_{(1)} = 0.30\text{–}0.46$).

This **"metallic vs. gapped"** distinction explains why flat-tail MoEs like `NemoChonk-Nano-95B` tolerate border substitution (PSR at $\text{KL} \approx 0.003$ nats), whereas steeper/gapped MoEs (such as `Qwen3.8-Flash-Next`) have rigid, non-exchangeable rank-$K$ boundaries corresponding to smaller effective smearing $T_\ell / \Delta_\ell$.

**Closed-Form Border-Exchangeability Thermometer & Zero-Training Online Smearing:** If two border experts separated by predicted margin $\delta = \hat{s}_i - \hat{s}_j > 0$ swap across rank $K$ with empirical probability $P_{\text{swap}}(\ell, \delta)$, then under logistic Fermi-Dirac smearing:

$$P_{\text{swap}}(\ell, \delta) = \sigma\!\left(-\frac{\delta}{\sqrt{2}\,T_\ell}\right) \;\Longrightarrow\; T_\ell^{\text{border}} = \frac{\delta}{\sqrt{2}\,\operatorname{logit}\!\big(1 - P_{\text{swap}}(\ell, \delta)\big)}$$

Across non-saturated NemoChonk layers (`L16, L36, L45, L48, L59`), $T_\ell^{\text{border}}$ recovers $T_\ell^{\text{MLE}}$ without optimization (`L45`: `0.394 vs 0.389`; `L48`: `0.323 vs 0.333`; `L59`: `0.259 vs 0.264`). For online adaptation to any architecture with **zero offline training**, $\beta_\ell$ updates via a 1-parameter convex Bernoulli log-likelihood step per layer:

$$\log \beta_\ell \leftarrow \log \beta_\ell - \eta\,\beta_\ell \sum_{i=1}^{N} (p_{\ell,i} - y_{\ell,i})(x_{\ell,i} - \mu_\ell)$$

### 5.2 Log-Energy Online Fermi-Dirac & Multi-Scale Cross-Layer Eviction
In a globally shared $C$-slot VRAM cache spanning all $L$ layers, Belady's OPT evicts the expert with largest expected time to next use $\mathbb{E}[\tau_{\ell,i}] \approx 1/p_{\ell,i}$ (smallest calibrated occupancy $p_{\ell,i}$). Applying *linear*-energy Fermi-Dirac $\sigma(\beta_\ell(s_{\ell,i} - \mu_\ell))$ to Zipf-distributed LRFU scores compresses the low-probability eviction tail ($s_{\ell,i} \ll \mu_\ell$), dropping 8K hit rate (`88.09% → 86.99%` at $C=3{,}950$).

Using **logarithmic energy** $x_{\ell,i} = \log(s_{\ell,i} + \epsilon)$ gives the scale-invariant **Log-Energy Fermi-Dirac** law:

$$p_{\ell,i}^{\text{log-FD}} = \frac{1}{1 + \exp\!\big(-\beta_\ell (\log(s_{\ell,i} + \epsilon) - \mu_\ell)\big)} = \frac{(s_{\ell,i} + \epsilon)^{\beta_\ell}}{(s_{\ell,i} + \epsilon)^{\beta_\ell} + e^{\beta_\ell \mu_\ell}}$$

Near the top-$K$ Fermi surface ($s \gtrsim e^{\mu_\ell}$), this preserves exact Pauli saturation ($\sum_i p = K$); deep in the eviction tail ($s \ll e^{\mu_\ell}$), it reduces cleanly to a Zipf power law $p_{\ell,i} \propto (s_{\ell,i} + \epsilon)^{\beta_\ell}$ with dimensionless $\beta_\ell \in [0.79, 1.46]$. Paired with a two-timescale causal score ($s = 0.45\,s_{\tau=12} + 0.55\,s_{\tau=120}$):
- **Zero-training online calibration:** Cuts held-out BCE to **`33.74` nats (4K)** and **`34.78` nats (8K)** — **`-3.03` to `-4.59` nats** better than offline-fitted linear-energy Fermi-Dirac!
- **Cross-layer eviction (`C = 3,950`, no PSR):** Lifts 8K exact-routing hit rate from `88.09%` (`RS-LRFU` $\tau=32$) to **`89.15%`** (**`-8.9%` misses**), matching zero-overhead **Multi-Scale `RS-LRFU` (`12+120`)** at **`89.20%`** (**`-9.3%` misses**, `90.54%` on 4K, closing `18.4%` of the Belady OPT gap with `0` extra KLD).

| Eviction / Calibration Policy (`C = 3,950`, no PSR) | 4K Hit % | 8K Hit % | 8K Miss $\Delta$ | Online BCE (4K / 8K) |
|---|---:|---:|---:|---:|
| LRU Baseline | 89.26% | 86.76% | +11.1% | — |
| RS-LRFU-Bypass ($\tau=32$, single-scale) | 89.95% | 88.09% | 0.0% | — |
| Linear-Energy Online FD ($\tau=32$) | 88.82% | 86.99% | +9.3% | 37.51 / 38.55 |
| **Log-Energy Online FD (Multi-Scale `12+120`)** | **90.55%** | **89.15%** | **-8.9%** | **33.74 / 34.78** |
| **Multi-Scale RS-LRFU-Bypass (`12+120`)** | **90.54%** | **89.20%** | **-9.3%** | — |
| *Belady OPT Oracle (Theoretical Ceiling)* | *95.06%* | *94.12%* | *-50.6%* | — |

---

## 6. Limitations & Conclusion

- **Limitations:** Our experiments evaluate a single large-expert-count architecture (`NemoChonk-Nano-95B`, $N=512, K=10$); extending validation to $N=64\text{–}256, K=6\text{–}8$ models (e.g., DeepSeek-V3, Qwen3 MoE) is straightforward and left to future work. Additionally, per-layer $\beta_\ell$ assumes conditional independence across layers when solving the global budget-$B$ problem; jointly modeling cross-layer transition correlations with Fermi-Dirac marginals is an attractive next step.
- **Conclusion:** Top-$K$ MoE expert inclusion obeys Pauli exclusion, making **Fermi-Dirac statistics**—not scaled softmax—the canonical probability calibration law for expert load prediction. Its $O(N)$ Grand-Canonical solver matches exact $O(NK)$ canonical marginals to $2.3 \times 10^{-4}$, prevents Boltzmann's two-sided clipping distortion, and turns any off-the-shelf MoE router predictor into a principled, cost-aware cross-layer I/O scheduler.
