//! Native Rust 2-tier VRAM hot slab + Zero-D2H Compressed `MX4A` RAM warm cache
//! + Dedicated Async H2D/nvCOMP-rANS Dispatcher Thread + Direct Win32 NVMe I/O
//! + MTP-Confidence-Modulated PSR & Grand-Canonical Fermi-Dirac Lookahead!

use crate::cuda::{CudaContext, CudaEvent, DeviceBuf, PinnedBuf};
use crate::loader::{
    DirectThreadReader, SweetSpotPack, E8P_PAYLOAD_BYTES, E8P_RECORD_BYTES, E8P_S1_BYTES,
    E8P_S2_BYTES, E8P_W1_BYTES, E8P_W2_BYTES, EXPERT_UNPACKED_BYTES, TOTAL_S_BYTES, TOTAL_W_BYTES,
    W1_DATA_BYTES, W1_SCALE_BYTES, W2_DATA_BYTES, W2_SCALE_BYTES,
};
use crate::nvcomp::{AnsBatchItem, NvcompAnsDecoder, MAX_ANS_BATCH};
use anyhow::{anyhow, Result};
use crossbeam_channel::{bounded, unbounded, Receiver, Sender};
use lru::LruCache;
use std::collections::{HashMap, HashSet};
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Instant;

const OFF_W1: usize = 0;
const OFF_W2: usize = W1_DATA_BYTES;
const OFF_S1: usize = TOTAL_W_BYTES;
const OFF_S2: usize = TOTAL_W_BYTES + W1_SCALE_BYTES;

const NUM_H2D_STAGING: usize = 48;
const NUM_D2H_STAGING: usize = 8;           // 8 pinned slots (~16-19 MB) for full-duplex D2H warm victim RAM saves!
const ANS_STAGING_BYTES: usize = 3_670_016; // 3.5 MiB (exact multiple of 4096 B for direct NVMe DMA!)
const NUM_TRANSIENT_E8P: usize = 32;        // 32 zero-pollution transient 2-bit slots (~50 MB)
const NUM_TRANSIENT_4B: usize = 32;         // 32 zero-pollution 4-bit bypass ring slots (~107 MB; covers 16+12 prefill overlap!)

/// Query current OS `(available_physical_bytes, total_physical_bytes)` via Win32 `GlobalMemoryStatusEx`.
#[cfg(windows)]
pub fn query_system_ram_bytes() -> Option<(u64, u64)> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }
    unsafe {
        let mut ms: MemoryStatusEx = std::mem::zeroed();
        ms.dw_length = std::mem::size_of::<MemoryStatusEx>() as u32;
        if GlobalMemoryStatusEx(&mut ms) != 0 && ms.ull_total_phys > 0 {
            Some((ms.ull_avail_phys, ms.ull_total_phys))
        } else {
            None
        }
    }
}

#[cfg(not(windows))]
pub fn query_system_ram_bytes() -> Option<(u64, u64)> {
    None
}

/// Pure hysteresis controller for Dynamic Target-Free-RAM budgeting with a guaranteed minimum floor:
/// - Always guarantees at least `min_ram_gb` (`floor`) even when OS free RAM is below `headroom_gb`.
/// - Under pressure (`avail_phys < target_free`): immediately shrinks extra RAM above `floor`
///   by `deficit + 64 MiB` back to the OS (never dropping below `floor`).
/// - Surplus (`avail_phys > target_free + 256 MiB`): allows organic growth above `floor` up to
///   `avail_phys - target_free - 256 MiB` above `ram_used`, capped at `max_cap_bytes`.
/// - Deadband (`target_free .. target_free + 256 MiB`): holds steady to prevent thrashing.
pub fn compute_dynamic_ram_budget(
    avail_phys: u64,
    total_phys: u64,
    ram_used: usize,
    cur_budget: usize,
    min_ram_gb: f64,
    headroom_gb: f64,
    max_cap_bytes: usize,
) -> usize {
    let floor = ((min_ram_gb.max(0.0) * 1e9) as usize).min(max_cap_bytes);
    if headroom_gb <= 0.0 {
        return cur_budget.max(floor).min(max_cap_bytes);
    }
    let target_free = (headroom_gb.max(0.25) * 1e9) as u64;
    let hysteresis: u64 = 256 * 1024 * 1024;
    let shrink_margin: u64 = 64 * 1024 * 1024;
    let hard_cap = (total_phys.saturating_sub(target_free) as usize)
        .max(floor)
        .min(max_cap_bytes);

    let raw = if avail_phys < target_free {
        let deficit = (target_free - avail_phys).saturating_add(shrink_margin) as usize;
        ram_used.saturating_sub(deficit)
    } else if avail_phys > target_free.saturating_add(hysteresis) {
        let surplus = (avail_phys - target_free - hysteresis) as usize;
        ram_used.saturating_add(surplus)
    } else {
        cur_budget.min(ram_used.saturating_add(shrink_margin as usize))
    };
    raw.clamp(floor, hard_cap)
}

// On-GPU Q3-LM + H32 + g128 VRAM slab geometry (2,457,600 B/expert = 2.34375 MiB, 14.85 dB SQNR!)
pub const Q3_W1_BYTES: usize = 4096 * 24 * 3 * 4;  // 1,179,648 B
pub const Q3_W2_BYTES: usize = 768 * 128 * 3 * 4;  // 1,179,648 B
pub const Q3_S1_BYTES: usize = 4096 * 6 * 2;       //    49,152 B
pub const Q3_S2_BYTES: usize = 768 * 32 * 2;       //    49,152 B
pub const Q3_PAYLOAD_BYTES: usize = Q3_W1_BYTES + Q3_W2_BYTES + Q3_S1_BYTES + Q3_S2_BYTES; // 2,457,600 B

// Asymmetric sub-Q3 W2 slab geometries (0 extra disk files, zero-shuffle bit-planar!)
// Mode 1: Q3 W1 + Bit-Planar Q2 W2 (2.00 bpw W2 -> 1.96875 MiB/slot, -16% vs Q3!)
pub const Q3Q2_W2_BYTES: usize = 6 * 4096 * 8 * 4;  //   786,432 B
pub const Q3Q2_PAYLOAD_BYTES: usize = Q3_W1_BYTES + Q3Q2_W2_BYTES + Q3_S1_BYTES + Q3_S2_BYTES; // 2,064,384 B
// Mode 2: Q3 W1 + Bit-Planar 2D-Abs8 W2 (2.50 bpw W2, 12.37 dB -> 2.15625 MiB/slot, -8% vs Q3!)
pub const Q3D28_W2_BYTES: usize = 6 * 4096 * 10 * 4; //  983,040 B
pub const Q3D28_PAYLOAD_BYTES: usize = Q3_W1_BYTES + Q3D28_W2_BYTES + Q3_S1_BYTES + Q3_S2_BYTES; // 2,260,992 B

// Two-Tier Multi-Scale RS-LRFU (fast 24-tok for hot 4b admission + slow 96-tok blended for warm 2D8/Q2/RAM retention):
// Hot 4b slab adapts rapidly across topic switches (keeping exact 4b hits high & KLD low), while warm VRAM/RAM
// retains session-wide staples via Multi-Scale (0.45*fast + 0.55*slow), ZERO exp() calls per touch!
const LRFU_EXP_FAST: f32 = 1.0001488206; // exp(1.0 / (24.0 * 280.0))
const LRFU_EXP_SLOW: f32 = 1.0000372031; // exp(1.0 / (96.0 * 280.0))
const LRFU_ALPHA_FAST: f32 = 0.45;
const LRFU_ALPHA_SLOW: f32 = 0.55;
const EV_RING_LEN: usize = 128;          // Pre-allocated CudaEvent pool (>2.5x NUM_H2D_STAGING -> ZERO cuEventCreate!)

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum E8pPolicy {
    /// Ranks < rank_thresh -> 4-bit MXFP4; ranks >= rank_thresh -> 2-bit E8P-512.
    Rank,
    /// 2-Hit TinyLFU admission: 1st-ever miss at rank >= 1 -> 2-bit E8P; recurring core or rank 0 -> 4-bit.
    TwoHit,
    /// Ranks < rank_thresh -> 4-bit; [rank_thresh..7) -> 2-bit LRU; 1st-time rank >= 7 -> transient ring (never evicts!).
    Transient,
    /// Wild: rank 0 or recurring core (< rank_thresh) -> 4-bit; 1st-time rank 1..6 -> 2-bit LRU; 1st-time rank >= 7 -> transient ring!
    Wild,
}

impl E8pPolicy {
    pub fn from_str(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "2hit" | "twohit" => Self::TwoHit,
            "transient" => Self::Transient,
            "wild" => Self::Wild,
            _ => Self::Rank,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Rank => "rank",
            Self::TwoHit => "2hit",
            Self::Transient => "transient",
            Self::Wild => "wild",
        }
    }
}

#[derive(Default, Debug, Clone)]
pub struct CacheStats {
    pub total_calls: u64,
    pub vram_hits: u64,
    pub vram2_hits: u64,
    pub ram_hits: u64,
    pub ram2_hits: u64,
    pub cpu_ram_hits: u64,
    pub nvme_misses: u64,
    pub nvme2_misses: u64,
    pub transient_loads: u64,
    pub upgrades_2to4: u64,
    pub q3_evict_quants: u64,
    pub d2h_saves: u64,
    pub q3_mode: bool,
    pub psr_subs: u64,
    pub pi_exact_escapes: u64,
    pub pi_drop_modes: u64,
    pub gc_dropped_experts: u64,
    pub gc_layer_evals: u64,
    pub gc_layer_active: [u64; 28],
    pub gc_layer_calls: [u64; 28],
    pub baro_frozen: u64,
    pub baro_final_lambda: f32,
    pub la_submitted: u64,
    pub la_hits: u64,
    pub la_ram_hits: u64,
    pub la_nvme_hid: u64,
    pub ram_used: usize,
    pub wait_ms: f64,
    pub demote_block_ms: f64,
    pub decode_tokens: u64,
}

impl CacheStats {
    pub fn reset(&mut self) {
        let ru = self.ram_used;
        let q3m = self.q3_mode;
        *self = Self::default();
        self.ram_used = ru;
        self.q3_mode = q3m;
    }

    pub fn summary(&self) -> String {
        let c = self.total_calls.max(1) as f64;
        let t = self.decode_tokens.max(1) as f64;
        let la_pct = if self.la_submitted > 0 {
            self.la_hits as f64 / self.la_submitted as f64 * 100.0
        } else {
            0.0
        };
        let vram_tot = self.vram_hits + self.vram2_hits;
        let ram_tot = self.ram_hits + self.ram2_hits;
        let nvme_tot = self.nvme_misses + self.nvme2_misses;
        let gc_str = if self.gc_layer_evals > 0 {
            let avg_k = 10.0 - (self.gc_dropped_experts as f64 / self.gc_layer_evals as f64);
            if self.baro_final_lambda > 0.0 {
                format!(
                    " | GC-k={:.2} (PI-esc={}, lam={:.4}, frz={})",
                    avg_k, self.pi_exact_escapes, self.baro_final_lambda, self.baro_frozen
                )
            } else {
                format!(" | GC-k={:.2} (PI-esc={})", avg_k, self.pi_exact_escapes)
            }
        } else if self.pi_exact_escapes > 0 {
            format!(" | PI-esc={}", self.pi_exact_escapes)
        } else {
            String::new()
        };
        if self.q3_mode {
            format!(
                "VRAM={:.1}% (4b={:.1}%+Q3={:.1}%) | RAM={:.1}% ({}sl, cpu={}, d2h={}) | NVMe={:.1}% (tr={}, q3ev={}, LA-hid={}) | PSR-Sub={:.1}%{} | LA={}/{} ({:.0}%) | Stall={:.2} ms/tok",
                vram_tot as f64 / c * 100.0,
                self.vram_hits as f64 / c * 100.0,
                self.vram2_hits as f64 / c * 100.0,
                ram_tot as f64 / c * 100.0,
                self.ram_used,
                self.cpu_ram_hits,
                self.d2h_saves,
                nvme_tot as f64 / c * 100.0,
                self.transient_loads,
                self.q3_evict_quants,
                self.la_nvme_hid,
                self.psr_subs as f64 / c * 100.0,
                gc_str,
                self.la_hits,
                self.la_submitted,
                la_pct,
                self.wait_ms / t
            )
        } else if self.vram2_hits + self.ram2_hits + self.nvme2_misses > 0 {
            format!(
                "VRAM={:.1}% (4b={:.1}%+2b={:.1}%) | RAM={:.1}% ({}sl) | NVMe={:.1}% (4b={:.1}%+2b={:.1}%, tr={}, up4={}, LA-hid={}) | PSR-Sub={:.1}% | LA={}/{} ({:.0}%) | Stall={:.2} ms/tok",
                vram_tot as f64 / c * 100.0,
                self.vram_hits as f64 / c * 100.0,
                self.vram2_hits as f64 / c * 100.0,
                ram_tot as f64 / c * 100.0,
                self.ram_used,
                nvme_tot as f64 / c * 100.0,
                self.nvme_misses as f64 / c * 100.0,
                self.nvme2_misses as f64 / c * 100.0,
                self.transient_loads,
                self.upgrades_2to4,
                self.la_nvme_hid,
                self.psr_subs as f64 / c * 100.0,
                self.la_hits,
                self.la_submitted,
                la_pct,
                self.wait_ms / t
            )
        } else {
            format!(
                "VRAM={:.1}% | RAM={:.1}% ({}sl) | NVMe={:.1}% (LA-hid={}) | PSR-Sub={:.1}% | LA={}/{} ({:.0}%) | Stall={:.2} ms/tok",
                self.vram_hits as f64 / c * 100.0,
                self.ram_hits as f64 / c * 100.0,
                self.ram_used,
                self.nvme_misses as f64 / c * 100.0,
                self.la_nvme_hid,
                self.psr_subs as f64 / c * 100.0,
                self.la_hits,
                self.la_submitted,
                la_pct,
                self.wait_ms / t
            )
        }
    }
}

struct IoJob {
    key: (u16, u16),
    offset: u64,
    aligned_len: usize,
    comp_len: usize,
    vram_slot: usize,
    staging_ptr: usize,
    high_prio: bool,
    is_e8p: bool,
    ev_before_write: Option<Arc<CudaEvent>>,
    q3_demote: Option<(usize, usize)>,
}

struct RamPromoteJob {
    key: (u16, u16),
    vram_slot: usize,
    staging_ptr: usize,
    src_buf: Arc<Vec<u8>>,
    high_prio: bool,
    is_e8p: bool,
    is_q3_revive: bool,
    ev_before_write: Option<Arc<CudaEvent>>,
    q3_demote: Option<(usize, usize)>,
}

struct RamSaveJob {
    key: (u16, u16),
    staging_idx: usize,
    staging_ptr: usize,
    comp_len: usize,
    is_e8p: bool,
    is_q3: bool,
    from_d2h: bool,
    dst_buf: Option<Vec<u8>>,
}

struct RamSaveDone {
    key: (u16, u16),
    staging_idx: usize,
    is_e8p: bool,
    is_q3: bool,
    from_d2h: bool,
    buf: Vec<u8>,
}

struct RamEntry {
    is_e8p: bool,
    is_q3: bool,
    buf: Arc<Vec<u8>>,
}

/// Sent directly from NVMe workers OR RAM promoter thread to the dedicated GPU H2D+nvCOMP thread!
/// Runs IMMEDIATELY when I/O finishes — zero main-thread polling delay!
struct H2dJob {
    key: (u16, u16),
    vram_slot: usize,
    staging_ptr: usize,
    ok: bool,
    is_e8p: bool,
    is_q3_revive: bool,
    ev_before_write: Option<Arc<CudaEvent>>,
    q3_demote: Option<(usize, usize)>,
}

struct RetiringD2h {
    key: (u16, u16),
    d2h_idx: usize,
    payload_len: usize,
    event: Arc<CudaEvent>,
}

struct H2dKicked {
    key: (u16, u16),
    ok: bool,
    event: Option<Arc<CudaEvent>>,
}

struct InFlight {
    key: (u16, u16),
    vram_slot: usize,
    staging_idx: usize,
    comp_len: usize,
    from_ram: bool,
    from_lookahead: bool,
    save_to_ram: bool,
    is_e8p: bool,
    is_transient: bool,
    is_upgrade: bool,
    gpu_kicked: bool,
    event: Option<Arc<CudaEvent>>,
    q3_demote_commit: Option<((u16, u16), usize)>,
}

struct RetiringStaging {
    key: (u16, u16),
    staging_idx: usize,
    comp_len: usize,
    save_to_ram: bool,
    is_e8p: bool,
    event: Arc<CudaEvent>,
}

/// Grand-Canonical Fermi-Dirac inclusion probability estimator (<0.2 us on CPU!).
pub fn fermi_dirac_probs(scores: &[f32], k_target: f32, tau: f32) -> [f32; 16] {
    let n = scores.len().min(16);
    let mut probs = [0.0f32; 16];
    if n == 0 {
        return probs;
    }
    let mut lo = scores[n - 1] - 10.0 * tau;
    let mut hi = scores[0] + 10.0 * tau;
    let inv_tau = 1.0 / tau.max(1e-4);
    for _ in 0..14 {
        let mid = 0.5 * (lo + hi);
        let mut s = 0.0f32;
        for i in 0..n {
            let x = ((mid - scores[i]) * inv_tau).clamp(-30.0, 30.0);
            s += 1.0 / (1.0 + x.exp());
        }
        if s > k_target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mu = 0.5 * (lo + hi);
    for i in 0..n {
        let x = ((mu - scores[i]) * inv_tau).clamp(-30.0, 30.0);
        probs[i] = 1.0 / (1.0 + x.exp());
    }
    probs
}

/// Dynamic-k MoE routing algorithm family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GcMode {
    /// Grand Canonical log-energy alpha-statistics occupancy: n_i = s_i^beta / (s_0^beta + alpha * s_i^beta)
    Alpha,
    /// Anderson Localization Inverse Participation Ratio: k_L(x) = clip(ceil(c_L * (1 / sum p_i^2)), k_min, 10)
    Ipr,
    /// Unified S^767 Spherical Rate-Distortion Water-Filling + IPR floor: drop i iff w_L * p_i^2 * k_IPR < lambda
    Waterfill,
}

impl GcMode {
    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "ipr" | "localization" => Self::Ipr,
            "waterfill" | "wf" | "rd" | "hybrid" => Self::Waterfill,
            _ => Self::Alpha,
        }
    }
}

/// Zero-allocation per-layer Jaccard Proportional-Integral (PI) Dampener + 3 Structural Guardrails
/// to prevent Kramers-escape cache-substitution repetition collapse at ultra-long contexts (up to 1M).
#[derive(Clone)]
struct LayerPiDampener {
    prev_mask: [u64; 8],
    has_prev: bool,
    j_ema: f32,
    debt: f32,
    last_alpha: f32,
    step: u32,
    // Sliding 32-step window of substituted experts (up to 6 per step) for O(1) Guardrail B refractory checks
    sub_ring: [[u16; 6]; 32],
    sub_ring_len: [u8; 32],
    sub_cursor: usize,
    sub_counts: [u8; 512],
    cooldown_until: [u32; 512],
}

impl LayerPiDampener {
    const J0: f32 = 0.35;
    const BETA_J: f32 = 0.15;
    // Faster debt decay (0.88 -> 8.33x gain, half-life ~5.4 tok) + normal-entropy leaky-bucket
    // deadband (0.06/tok when j_ema <= j0) prevent non-looping long turns from suppressing PSR/mu_nvme
    // while preserving full 100% debt integration & fast (<9 tok) escape whenever j_ema > j0!
    const BETA_D: f32 = 0.88;
    const LAMBDA_J: f32 = 6.5;
    const LAMBDA_D: f32 = 2.5;
    const NORMAL_DEBT_DEADBAND: f32 = 0.06;
    const ALPHA_DROP: f32 = 0.35;
    const ALPHA_FETCH: f32 = 0.15;
    const SUB_LIMIT: u8 = 6;
    const REFRACTORY_STEPS: u32 = 16;

    fn new() -> Self {
        Self {
            prev_mask: [0u64; 8],
            has_prev: false,
            j_ema: Self::J0,
            debt: 0.0,
            last_alpha: 1.0,
            step: 0,
            sub_ring: [[0u16; 6]; 32],
            sub_ring_len: [0u8; 32],
            sub_cursor: 0,
            sub_counts: [0u8; 512],
            cooldown_until: [0u32; 512],
        }
    }

    fn reset(&mut self) {
        self.prev_mask = [0u64; 8];
        self.has_prev = false;
        self.j_ema = Self::J0;
        self.debt = 0.0;
        self.last_alpha = 1.0;
        self.step = 0;
        self.sub_ring = [[0u16; 6]; 32];
        self.sub_ring_len = [0u8; 32];
        self.sub_cursor = 0;
        self.sub_counts = [0u8; 512];
        self.cooldown_until = [0u32; 512];
    }

    /// Update Jaccard EMA against the true Top-10 router set and compute dampened gain `alpha_t`.
    #[inline]
    fn step_and_alpha(&mut self, top10_ids: &[i32; 32], j0: f32) -> f32 {
        self.step = self.step.wrapping_add(1);
        let mut cur_mask = [0u64; 8];
        for i in 0..10 {
            let e = top10_ids[i] as usize;
            if e < 512 {
                cur_mask[e >> 6] |= 1u64 << (e & 63);
            }
        }
        if self.has_prev {
            let mut inter = 0u32;
            let mut union = 0u32;
            for w in 0..8 {
                inter += (cur_mask[w] & self.prev_mask[w]).count_ones();
                union += (cur_mask[w] | self.prev_mask[w]).count_ones();
            }
            let j = inter as f32 / union.max(1) as f32;
            self.j_ema = (1.0 - Self::BETA_J) * self.j_ema + Self::BETA_J * j;
        } else {
            self.has_prev = true;
            self.j_ema = j0;
        }
        self.prev_mask = cur_mask;
        let excess_j = (self.j_ema - j0).max(0.0);
        let alpha = (-(Self::LAMBDA_J * excess_j + Self::LAMBDA_D * self.debt)).exp().clamp(0.0, 1.0);
        self.last_alpha = alpha;
        alpha
    }

    /// Guardrail B: returns `true` if `eid` is eligible to act as a cached substitute on this step.
    #[inline]
    fn eligible_substitute(&mut self, eid: u16) -> bool {
        let idx = eid as usize;
        if idx >= 512 {
            return false;
        }
        if self.cooldown_until[idx] > self.step {
            return false;
        }
        if self.sub_counts[idx] >= Self::SUB_LIMIT {
            self.cooldown_until[idx] = self.step.saturating_add(Self::REFRACTORY_STEPS);
            return false;
        }
        true
    }

    /// Commit substituted mass and update the 32-step sliding refractory window.
    #[inline]
    fn commit(&mut self, sub_mass: f32, subs: &[u16], n_subs: usize, j0: f32) {
        // When routing diversity is healthy (j_ema <= j0), normal orthogonal tail substitutions
        // (~0.05-0.06 mass/tok) do not accumulate directional attractor energy; apply leaky-bucket
        // deadband so alpha_t stays ~0.85-1.0 on long normal turns. Whenever j_ema > j0, integrate
        // 100% of sub_mass with zero deadband so true repetition loops escape within 5-9 tokens!
        let in_debt = if self.j_ema > j0 {
            sub_mass
        } else {
            (sub_mass - Self::NORMAL_DEBT_DEADBAND).max(0.0)
        };
        self.debt = Self::BETA_D * self.debt + in_debt;
        let slot = self.sub_cursor & 31;
        let old_len = self.sub_ring_len[slot] as usize;
        for i in 0..old_len {
            let e = self.sub_ring[slot][i] as usize;
            if e < 512 {
                self.sub_counts[e] = self.sub_counts[e].saturating_sub(1);
            }
        }
        let keep = n_subs.min(6);
        self.sub_ring_len[slot] = keep as u8;
        for i in 0..keep {
            let e = subs[i];
            self.sub_ring[slot][i] = e;
            if (e as usize) < 512 {
                self.sub_counts[e as usize] = self.sub_counts[e as usize].saturating_add(1);
            }
        }
        self.sub_cursor = self.sub_cursor.wrapping_add(1);
    }
}

pub struct TieredExpertCache {
    ctx: Arc<CudaContext>,
    pack: Arc<SweetSpotPack>,
    pub vram_cap: usize,
    pub vram_lru_cap: usize,
    pub e8p_vram_cap: usize,
    pub e8p_lru_cap: usize,
    pub ram_cap: usize,
    pub ram_budget_bytes: usize,
    pub ram_min_gb: f64,
    pub ram_headroom_gb: f64,
    last_ram_check: Instant,
    ram_used_bytes: usize,
    pub is_ans_gpu: bool,
    pub e8p_enabled: bool,
    pub q3_enabled: bool,
    pub q3_w2_mode: u8, // 0=Q3 (14.8dB), 1=Q2 bit-planar (2.0b, 1.97M), 2=2D-Abs8 bit-planar (2.5b, 12.4dB, 2.16M)
    pub use_rs_lrfu: bool,
    pub e8p_rank_thresh: usize,
    pub e8p_policy: E8pPolicy,
    pub e8p_promote_hits: u16,

    // Pre-allocated contiguous native MXFP4 VRAM slabs (4-bit hot tier + optional 24-slot bypass ring)
    pub w1_slab: DeviceBuf,
    pub s1_slab: DeviceBuf,
    pub w2_slab: DeviceBuf,
    pub s2_slab: DeviceBuf,

    // Optional contiguous 2.01 bpw E8P-512 + H32 VRAM slabs (offline 2-bit warm/transient tier)
    pub e8p_w1_slab: Option<DeviceBuf>,
    pub e8p_w2_slab: Option<DeviceBuf>,
    pub e8p_s1_slab: Option<DeviceBuf>,
    pub e8p_s2_slab: Option<DeviceBuf>,
    pub e8p_cb_gpu: Option<DeviceBuf>,

    // Optional contiguous 3.125 bpw Q3-LM + H32 + g128 VRAM slabs (on-GPU eviction-quantized warm tier!)
    pub q3_w1_slab: Option<DeviceBuf>,
    pub q3_w2_slab: Option<DeviceBuf>,
    pub q3_s1_slab: Option<DeviceBuf>,
    pub q3_s2_slab: Option<DeviceBuf>,

    // Pinned host H2D staging ring (48 slots, 4 KB page-aligned for direct NVMe DMA!)
    staging_bufs: Vec<PinnedBuf>,
    free_staging: Vec<usize>,
    retiring_staging: Vec<RetiringStaging>,

    // Pinned host D2H staging ring (8 slots, ~16-19 MB) for full-duplex exclusive warm victim RAM saves!
    d2h_staging_bufs: Vec<PinnedBuf>,
    d2h_free_staging: Vec<usize>,
    retiring_d2h: Vec<RetiringD2h>,
    d2h_ev_ring: Vec<Arc<CudaEvent>>,
    d2h_ev_cursor: usize,
    ram_saving_d2h_count: usize,

    // Hot 4-bit VRAM LRU + Warm 2-bit E8P VRAM LRU + Zero-Pollution Transient 2-bit Ring + Byte-Budgeted RAM Warm Cache!
    vram_lru: LruCache<(u16, u16), usize>,
    free_vram: Vec<usize>,
    pinned_vram: HashSet<usize>,
    vram2_lru: Option<LruCache<(u16, u16), usize>>,
    free_vram2: Vec<usize>,
    pinned_vram2: HashSet<usize>,
    pending_free_vram2: Vec<usize>,
    transient2_cursor: usize,
    transient4_cursor: usize,
    ram_lru: Option<LruCache<(u16, u16), RamEntry>>,
    ram_free_bufs: Vec<Vec<u8>>,
    ram_saving_count: usize,
    was_evicted_from_vram: HashSet<(u16, u16)>,
    access_counts: HashMap<(u16, u16), u16>,
    core_hits: HashMap<(u16, u16), u16>,

    // Exact 14,336-expert Multi-Scale RS-LRFU global metadata table (~168 KB, CPU L2, ZERO exp() calls!)
    layer_to_dense: [u8; 72],
    lrfu_m: Vec<f32>,
    lrfu_slow: Vec<f32>,
    lrfu_rd_w: Vec<f32>, // Rate-Distortion 4-bit hot-slab weight: EMA(p_i^2 * k_IPR)^beta * w_L^gamma
    lrfu_scale: f32,
    lrfu_scale_slow: f32,

    // Flat L1-cache-resident slot arrays for ~0.9 us exact-min Multi-Scale eviction scan (ZERO stale scores!)
    // slot*_busy bitmask: bit 0 = pinned, bit 1 = protected, bit 2 = empty/free
    slot4_key: Vec<(u16, u16)>,
    slot4_idx: Vec<u16>,
    slot4_busy: Vec<u8>,
    slot2_key: Vec<(u16, u16)>,
    slot2_idx: Vec<u16>,
    slot2_busy: Vec<u8>,

    // Pre-allocated reusable CudaEvent pool on compute_stream (zero WDDM cuEventCreate/Destroy per eviction!)
    ev_ring: Vec<Arc<CudaEvent>>,
    ev_ring_cursor: usize,

    // Truly Asynchronous 2-Priority Pipeline (ZERO Head-of-Line Blocking!):
    inflight: HashMap<(u16, u16), InFlight>,
    /// Lookahead-completed keys now in vram_lru / vram2_lru: value = `(from_ram, is_e8p)`.
    la_ready_keys: HashMap<(u16, u16), (bool, bool)>,
    demand_tx: Option<Sender<IoJob>>,
    prefetch_tx: Option<Sender<IoJob>>,
    ram_promote_tx: Option<Sender<RamPromoteJob>>,
    ram_save_tx: Option<Sender<RamSaveJob>>,
    ram_save_done_rx: Receiver<RamSaveDone>,
    h2d_hi_tx_keep: Option<Sender<H2dJob>>,
    h2d_lo_tx_keep: Option<Sender<H2dJob>>,
    h2d_kicked_rx: Receiver<H2dKicked>,
    workers: Vec<JoinHandle<()>>,
    h2d_thread: Option<JoinHandle<()>>,
    ram_promote_thread: Option<JoinHandle<()>>,
    ram_saver_thread: Option<JoinHandle<()>>,

    // PSR settings (fixed + MTP-Confidence-Modulated range + LoopGuard override)
    pub psr_enabled: bool,
    pub psr_suppressed: bool,
    pub psr_protect_k: usize,
    pub psr_delta: f32,
    pub psr_delta_min: f32,
    pub psr_delta_max: f32,
    pub e8p_psr_scale: f32,

    // Jaccard PI Dampener + Grand Canonical / IPR / Spherical Water-Filling Dynamic-k + Online Barostat
    pub pi_dampener_enabled: bool,
    pi_layers: Vec<LayerPiDampener>,
    pub gc_routing: bool,
    pub gc_mode: GcMode,
    pub gc_gamma: f32,
    pub gc_alpha: f32,
    pub gc_beta: f32,
    pub gc_renorm_exp: f32,
    pub gc_lambda: f32,
    pub gc_ipr_c: f32,
    pub gc_target_k: f32,
    pub gc_barostat_eta: f32,
    pub gc_layer_w: [f32; 28],
    pub gc_probe_drop_layer: Option<usize>,
    baro_log_lambda: f32,
    baro_tok_k_sum: f32,
    baro_tok_layers: u32,
    // HYPREX comparison knob: pin early MoE layers `0..pin_early_layers` in 4-bit VRAM
    pub pin_early_layers: usize,

    pub stats: CacheStats,
}

impl TieredExpertCache {
    pub fn new(
        ctx: Arc<CudaContext>,
        pack: Arc<SweetSpotPack>,
        vram_slots: usize,
        vram_headroom_gb: f64,
        ram_slots: usize,
        ram_min_gb: f64,
        ram_headroom_gb: f64,
        io_threads: usize,
        unbuffered_io: bool,
        psr_enabled: bool,
        psr_protect_k: usize,
        psr_delta: f32,
        psr_delta_min: f32,
        psr_delta_max: f32,
        e8p_vram_ratio: f64,
        e8p_rank_thresh: usize,
        e8p_policy: E8pPolicy,
        e8p_promote_hits: u16,
        e8p_psr_scale: f32,
        evict_q3_ratio: f64,
        q3_w2_mode: u8,
        rs_lrfu: bool,
    ) -> Result<Self> {
        let is_ans_gpu = pack.is_ans_pack;
        let nvcomp_ans = if is_ans_gpu {
            Some(NvcompAnsDecoder::new(&ctx)?)
        } else {
            None
        };

        let q3_enabled = evict_q3_ratio > 0.0;
        let q3_w2_mode = if q3_enabled { q3_w2_mode } else { 0 };
        let (q3_payload_bytes, q3_w2_bytes) = match q3_w2_mode {
            1 => (Q3Q2_PAYLOAD_BYTES, Q3Q2_W2_BYTES),
            2 => (Q3D28_PAYLOAD_BYTES, Q3D28_W2_BYTES),
            _ => (Q3_PAYLOAD_BYTES, Q3_W2_BYTES),
        };
        let e8p_enabled = !q3_enabled && e8p_vram_ratio > 0.0 && pack.e8p.is_some();
        let use_rs_lrfu = rs_lrfu || q3_enabled;

        let (vram_cap, e8p_vram_cap) = if vram_slots > 0 {
            if q3_enabled {
                let r = evict_q3_ratio.clamp(0.05, 0.85);
                let tot_bytes = vram_slots * EXPERT_UNPACKED_BYTES;
                let q3 = ((tot_bytes as f64 * r) as usize / q3_payload_bytes).clamp(64, 6144);
                let e4 = (tot_bytes.saturating_sub(q3 * q3_payload_bytes) / EXPERT_UNPACKED_BYTES).clamp(64, 4096);
                (e4, q3)
            } else if e8p_enabled {
                let r = e8p_vram_ratio.clamp(0.05, 0.95);
                let tot_bytes = vram_slots * EXPERT_UNPACKED_BYTES;
                let e2 = ((tot_bytes as f64 * r) as usize / E8P_PAYLOAD_BYTES).clamp(64, 6144);
                let e4 = (tot_bytes.saturating_sub(e2 * E8P_PAYLOAD_BYTES) / EXPERT_UNPACKED_BYTES).clamp(64, 4096);
                (e4, e2)
            } else {
                (vram_slots, 0)
            }
        } else {
            let (free_b, _) = ctx.mem_get_info()?;
            let headroom = (vram_headroom_gb * 1e9) as usize;
            let usable = free_b.saturating_sub(headroom).max(256 * EXPERT_UNPACKED_BYTES);
            if q3_enabled {
                let r = evict_q3_ratio.clamp(0.05, 0.85);
                let q3_bytes = (usable as f64 * r) as usize;
                let q3 = (q3_bytes / q3_payload_bytes).clamp(64, 6144);
                let rem = usable.saturating_sub(q3 * q3_payload_bytes);
                let e4 = (rem / EXPERT_UNPACKED_BYTES).clamp(64, 4096);
                (e4, q3)
            } else if e8p_enabled {
                let r = e8p_vram_ratio.clamp(0.05, 0.98);
                let e2_bytes = (usable as f64 * r) as usize;
                let e2 = (e2_bytes / E8P_PAYLOAD_BYTES).clamp(64, 6144);
                let rem = usable.saturating_sub(e2 * E8P_PAYLOAD_BYTES + 16_384);
                let e4 = (rem / EXPERT_UNPACKED_BYTES).clamp(64, 4096);
                (e4, e2)
            } else {
                ((usable / EXPERT_UNPACKED_BYTES).clamp(128, 4096), 0)
            }
        };

        let vram_lru_cap = if use_rs_lrfu && vram_cap >= 128 {
            vram_cap - NUM_TRANSIENT_4B
        } else {
            vram_cap
        };

        let use_transient = e8p_enabled
            && matches!(e8p_policy, E8pPolicy::Transient | E8pPolicy::Wild)
            && e8p_vram_cap >= 128;
        let e8p_lru_cap = if use_transient {
            e8p_vram_cap - NUM_TRANSIENT_E8P
        } else {
            e8p_vram_cap
        };

        let w1_slab = ctx.alloc(vram_cap * W1_DATA_BYTES)?;
        let s1_slab = ctx.alloc(vram_cap * W1_SCALE_BYTES)?;
        let w2_slab = ctx.alloc(vram_cap * W2_DATA_BYTES)?;
        let s2_slab = ctx.alloc(vram_cap * W2_SCALE_BYTES)?;

        let (e8p_w1_slab, e8p_w2_slab, e8p_s1_slab, e8p_s2_slab, e8p_cb_gpu) = if e8p_enabled && e8p_vram_cap > 0 {
            let ew1 = ctx.alloc(e8p_vram_cap * E8P_W1_BYTES)?;
            let ew2 = ctx.alloc(e8p_vram_cap * E8P_W2_BYTES)?;
            let es1 = ctx.alloc(e8p_vram_cap * E8P_S1_BYTES)?;
            let es2 = ctx.alloc(e8p_vram_cap * E8P_S2_BYTES)?;
            let cb = ctx.alloc(8192)?;
            cb.copy_from_host(&pack.e8p.as_ref().unwrap().cb_f16_bytes)?;
            (Some(ew1), Some(ew2), Some(es1), Some(es2), Some(cb))
        } else {
            (None, None, None, None, None)
        };

        let (q3_w1_slab, q3_w2_slab, q3_s1_slab, q3_s2_slab) = if q3_enabled && e8p_vram_cap > 0 {
            let qw1 = ctx.alloc(e8p_vram_cap * Q3_W1_BYTES)?;
            let qw2 = ctx.alloc(e8p_vram_cap * q3_w2_bytes)?;
            let qs1 = ctx.alloc(e8p_vram_cap * Q3_S1_BYTES)?;
            let qs2 = ctx.alloc(e8p_vram_cap * Q3_S2_BYTES)?;
            (Some(qw1), Some(qw2), Some(qs1), Some(qs2))
        } else {
            (None, None, None, None)
        };

        let staging_sz = if is_ans_gpu { ANS_STAGING_BYTES } else { EXPERT_UNPACKED_BYTES };
        let mut staging_bufs = Vec::with_capacity(NUM_H2D_STAGING);
        let mut free_staging = Vec::with_capacity(NUM_H2D_STAGING);
        for i in 0..NUM_H2D_STAGING {
            staging_bufs.push(ctx.alloc_pinned(staging_sz)?);
            free_staging.push(NUM_H2D_STAGING - 1 - i);
        }

        let ram_enabled = ram_slots > 0 || ram_min_gb > 0.0 || ram_headroom_gb > 0.0;
        let mut d2h_staging_bufs = Vec::new();
        let mut d2h_free_staging = Vec::new();
        let mut d2h_ev_ring = Vec::new();
        if q3_enabled && e8p_vram_cap > 0 && ram_enabled {
            d2h_staging_bufs.reserve(NUM_D2H_STAGING);
            d2h_free_staging.reserve(NUM_D2H_STAGING);
            for i in 0..NUM_D2H_STAGING {
                d2h_staging_bufs.push(ctx.alloc_pinned(q3_payload_bytes)?);
                d2h_free_staging.push(NUM_D2H_STAGING - 1 - i);
            }
            d2h_ev_ring.reserve(16);
            for _ in 0..16 {
                d2h_ev_ring.push(Arc::new(ctx.create_event()?));
            }
        }

        // Dedicated 2-Priority GPU H2D + nvCOMP-rANS (4-bit) & Direct E8P-512 / Q3-Revive Dispatcher Thread!
        let (h2d_hi_tx, h2d_hi_rx) = bounded::<H2dJob>(128);
        let (h2d_lo_tx, h2d_lo_rx) = bounded::<H2dJob>(128);
        let (h2d_kicked_tx, h2d_kicked_rx) = bounded::<H2dKicked>(128);
        let h2d_thread = {
            let ctx_t = ctx.clone();
            let w1_base = w1_slab.ptr;
            let s1_base = s1_slab.ptr;
            let w2_base = w2_slab.ptr;
            let s2_base = s2_slab.ptr;
            let ew1_base = e8p_w1_slab.as_ref().map_or(0, |b| b.ptr);
            let ew2_base = e8p_w2_slab.as_ref().map_or(0, |b| b.ptr);
            let es1_base = e8p_s1_slab.as_ref().map_or(0, |b| b.ptr);
            let es2_base = e8p_s2_slab.as_ref().map_or(0, |b| b.ptr);
            let qw1_base = q3_w1_slab.as_ref().map_or(0, |b| b.ptr);
            let qs1_base = q3_s1_slab.as_ref().map_or(0, |b| b.ptr);
            let qw2_base = q3_w2_slab.as_ref().map_or(0, |b| b.ptr);
            let qs2_base = q3_s2_slab.as_ref().map_or(0, |b| b.ptr);
            let mut ans_dec = nvcomp_ans;
            thread::spawn(move || {
                if ctx_t.set_current().is_err() {
                    return;
                }
                let st = ctx_t.transfer_stream;
                let mut h2d_ev_ring: Vec<Arc<CudaEvent>> = Vec::with_capacity(EV_RING_LEN);
                for _ in 0..EV_RING_LEN {
                    match ctx_t.create_event() {
                        Ok(e) => h2d_ev_ring.push(Arc::new(e)),
                        Err(_) => return,
                    }
                }
                let mut h2d_ev_cur: usize = 0;
                // Reusable 6.7 MB staging buffer on transfer_stream for lossless row-major -> neuron-major W2 transpose
                let d_w2_tmp = match ctx_t.alloc(MAX_ANS_BATCH * W2_DATA_BYTES) { Ok(b) => b, Err(_) => return };
                let d_s2_tmp = match ctx_t.alloc(MAX_ANS_BATCH * W2_SCALE_BYTES) { Ok(b) => b, Err(_) => return };
                let d_dst_slots = match ctx_t.alloc(EV_RING_LEN * MAX_ANS_BATCH * 4) { Ok(b) => b, Err(_) => return };
                let h_dst_slots = match ctx_t.alloc_pinned(EV_RING_LEN * MAX_ANS_BATCH * 4) { Ok(b) => b, Err(_) => return };
                let mut batch: Vec<H2dJob> = Vec::with_capacity(MAX_ANS_BATCH);
                let mut ans_items: Vec<AnsBatchItem> = Vec::with_capacity(MAX_ANS_BATCH);
                let mut pending_other: Option<(H2dJob, bool)> = None;
                loop {
                    batch.clear();
                    let (first, is_hi) = if let Some(p) = pending_other.take() {
                        p
                    } else {
                        match h2d_hi_rx.try_recv() {
                            Ok(j) => (j, true),
                            Err(_) => crossbeam_channel::select! {
                                recv(h2d_hi_rx) -> msg => match msg { Ok(j) => (j, true), Err(_) => break },
                                recv(h2d_lo_rx) -> msg => match msg { Ok(j) => (j, false), Err(_) => break },
                            },
                        }
                    };
                    if !first.ok {
                        let _ = h2d_kicked_tx.send(H2dKicked {
                            key: first.key,
                            ok: false,
                            event: None,
                        });
                        continue;
                    }

                    // Fast path A: Direct Full-Duplex Q3/2D8/Q2 Warm Victim RAM Revive (~0.37 ms H2D, 0 nvCOMP, 0 transpose!)
                    if first.is_q3_revive {
                        if let Some(ref ev) = first.ev_before_write {
                            let _ = ev.stream_wait(st);
                        }
                        let ptr = first.staging_ptr as *const u8;
                        let sl = first.vram_slot;
                        let res = unsafe {
                            let api = &ctx_t.api;
                            let r1 = (api.cu_memcpy_htod_async)(qw1_base + (sl * Q3_W1_BYTES) as u64, ptr as _, Q3_W1_BYTES, st);
                            let r2 = (api.cu_memcpy_htod_async)(qw2_base + (sl * q3_w2_bytes) as u64, ptr.add(Q3_W1_BYTES) as _, q3_w2_bytes, st);
                            let r3 = (api.cu_memcpy_htod_async)(qs1_base + (sl * Q3_S1_BYTES) as u64, ptr.add(Q3_W1_BYTES + q3_w2_bytes) as _, Q3_S1_BYTES, st);
                            let r4 = (api.cu_memcpy_htod_async)(qs2_base + (sl * Q3_S2_BYTES) as u64, ptr.add(Q3_W1_BYTES + q3_w2_bytes + Q3_S1_BYTES) as _, Q3_S2_BYTES, st);
                            if r1 == 0 && r2 == 0 && r3 == 0 && r4 == 0 {
                                Ok(())
                            } else {
                                Err(anyhow!("Async Q3/2D8/Q2 revive H2D failed"))
                            }
                        };
                        let kicked = match res.and_then(|_| {
                            let ev = Arc::clone(&h2d_ev_ring[h2d_ev_cur & (EV_RING_LEN - 1)]);
                            h2d_ev_cur = h2d_ev_cur.wrapping_add(1);
                            ev.record(st)?;
                            Ok(ev)
                        }) {
                            Ok(ev) => H2dKicked { key: first.key, ok: true, event: Some(ev) },
                            Err(_) => H2dKicked { key: first.key, ok: false, event: None },
                        };
                        let _ = h2d_kicked_tx.send(kicked);
                        continue;
                    }

                    // Fast path B: 2-bit E8P-512 requires ZERO nvCOMP decode — direct 1.582 MB async H2D (~0.26 ms)!
                    if first.is_e8p {
                        if let Some(ref ev) = first.ev_before_write {
                            let _ = ev.stream_wait(st);
                        }
                        let ptr = first.staging_ptr as *const u8;
                        let sl = first.vram_slot;
                        let res = unsafe {
                            let api = &ctx_t.api;
                            let r1 = (api.cu_memcpy_htod_async)(ew1_base + (sl * E8P_W1_BYTES) as u64, ptr as _, E8P_W1_BYTES, st);
                            let r2 = (api.cu_memcpy_htod_async)(ew2_base + (sl * E8P_W2_BYTES) as u64, ptr.add(E8P_W1_BYTES) as _, E8P_W2_BYTES, st);
                            let r3 = (api.cu_memcpy_htod_async)(es1_base + (sl * E8P_S1_BYTES) as u64, ptr.add(E8P_W1_BYTES + E8P_W2_BYTES) as _, E8P_S1_BYTES, st);
                            let r4 = (api.cu_memcpy_htod_async)(es2_base + (sl * E8P_S2_BYTES) as u64, ptr.add(E8P_W1_BYTES + E8P_W2_BYTES + E8P_S1_BYTES) as _, E8P_S2_BYTES, st);
                            if r1 == 0 && r2 == 0 && r3 == 0 && r4 == 0 {
                                Ok(())
                            } else {
                                Err(anyhow!("Async E8P H2D failed"))
                            }
                        };
                        let kicked = match res.and_then(|_| {
                            let ev = Arc::clone(&h2d_ev_ring[h2d_ev_cur & (EV_RING_LEN - 1)]);
                            h2d_ev_cur = h2d_ev_cur.wrapping_add(1);
                            ev.record(st)?;
                            Ok(ev)
                        }) {
                            Ok(ev) => H2dKicked { key: first.key, ok: true, event: Some(ev) },
                            Err(_) => H2dKicked { key: first.key, ok: false, event: None },
                        };
                        let _ = h2d_kicked_tx.send(kicked);
                        continue;
                    }

                    batch.push(first);

                    // Non-blocking drain up to MAX_ANS_BATCH-1 additional ready MX4A jobs (ZERO wait!)
                    if ans_dec.is_some() {
                        while batch.len() < MAX_ANS_BATCH {
                            let next_opt = match h2d_hi_rx.try_recv() {
                                Ok(j) => Some((j, true)),
                                Err(_) if !is_hi => h2d_lo_rx.try_recv().ok().map(|j| (j, false)),
                                Err(_) => None,
                            };
                            match next_opt {
                                Some((j, j_hi)) if j.ok && !j.is_e8p && !j.is_q3_revive => {
                                    let _ = j_hi;
                                    batch.push(j);
                                }
                                Some((j, j_hi)) if j.ok && (j.is_e8p || j.is_q3_revive) => {
                                    pending_other = Some((j, j_hi));
                                    break;
                                }
                                Some((j, _)) => {
                                    let _ = h2d_kicked_tx.send(H2dKicked {
                                        key: j.key,
                                        ok: false,
                                        event: None,
                                    });
                                }
                                None => break,
                            }
                        }
                    }

                    // Wait on compute-stream eviction events, then run On-GPU Q3 eviction quantization
                    // asynchronously on `transfer_stream` (100% overlapped with `compute_stream`!) BEFORE
                    // nvCOMP overwrites the evicted 4-bit slot!
                    for job in &batch {
                        if let Some(ref ev) = job.ev_before_write {
                            let _ = ev.stream_wait(st);
                        }
                        if let Some((src_4b, dst_q3)) = job.q3_demote {
                            let mut w1_4 = w1_base;
                            let mut s1_4 = s1_base;
                            let mut w2_4 = w2_base;
                            let mut s2_4 = s2_base;
                            let mut qw1 = qw1_base;
                            let mut qs1 = qs1_base;
                            let mut qw2 = qw2_base;
                            let mut qs2 = qs2_base;
                            let mut src_i = src_4b as i32;
                            let mut dst_i = dst_q3 as i32;
                            let mut args: [*mut std::ffi::c_void; 10] = [
                                &mut w1_4 as *mut _ as *mut std::ffi::c_void,
                                &mut s1_4 as *mut _ as *mut std::ffi::c_void,
                                &mut w2_4 as *mut _ as *mut std::ffi::c_void,
                                &mut s2_4 as *mut _ as *mut std::ffi::c_void,
                                &mut qw1 as *mut _ as *mut std::ffi::c_void,
                                &mut qs1 as *mut _ as *mut std::ffi::c_void,
                                &mut qw2 as *mut _ as *mut std::ffi::c_void,
                                &mut qs2 as *mut _ as *mut std::ffi::c_void,
                                &mut src_i as *mut _ as *mut std::ffi::c_void,
                                &mut dst_i as *mut _ as *mut std::ffi::c_void,
                            ];
                            let ev_k = match q3_w2_mode {
                                1 => ctx_t.k.evict_mxfp4_to_q3q2,
                                2 => ctx_t.k.evict_mxfp4_to_q3d28,
                                _ => ctx_t.k.evict_mxfp4_to_q3,
                            };
                            let _ = unsafe {
                                ctx_t.launch(ev_k, (1792, 1, 1), (128, 1, 1), 0, st, &mut args)
                            };
                        }
                    }

                    let ring_idx = h2d_ev_cur & (EV_RING_LEN - 1);
                    let sl_off_bytes = ring_idx * MAX_ANS_BATCH * 4;
                    let batch_n = if ans_dec.is_some() { batch.len() } else { 1 };
                    let res = unsafe {
                        let up_res = if let Some(dec) = ans_dec.as_mut() {
                            ans_items.clear();
                            for (bi, job) in batch.iter().enumerate() {
                                let sl = job.vram_slot;
                                ans_items.push(AnsBatchItem {
                                    h_rec_ptr: job.staging_ptr as *const u8,
                                    w1_dst: w1_base + (sl * W1_DATA_BYTES) as u64,
                                    w2_dst: d_w2_tmp.ptr + (bi * W2_DATA_BYTES) as u64,
                                    s1_dst: s1_base + (sl * W1_SCALE_BYTES) as u64,
                                    s2_dst: d_s2_tmp.ptr + (bi * W2_SCALE_BYTES) as u64,
                                });
                            }
                            dec.upload_and_decompress_batch_async(&ans_items, st)
                        } else {
                            let job = &batch[0];
                            let ptr = job.staging_ptr as *const u8;
                            let sl = job.vram_slot;
                            let api = &ctx_t.api;
                            let r1 = (api.cu_memcpy_htod_async)(w1_base + (sl * W1_DATA_BYTES) as u64, ptr.add(OFF_W1) as _, W1_DATA_BYTES, st);
                            let r2 = (api.cu_memcpy_htod_async)(d_w2_tmp.ptr, ptr.add(OFF_W2) as _, W2_DATA_BYTES, st);
                            let r3 = (api.cu_memcpy_htod_async)(s1_base + (sl * W1_SCALE_BYTES) as u64, ptr.add(OFF_S1) as _, W1_SCALE_BYTES, st);
                            let r4 = (api.cu_memcpy_htod_async)(d_s2_tmp.ptr, ptr.add(OFF_S2) as _, W2_SCALE_BYTES, st);
                            if r1 == 0 && r2 == 0 && r3 == 0 && r4 == 0 {
                                Ok(())
                            } else {
                                Err(anyhow!("Async H2D failed"))
                            }
                        };
                        up_res.and_then(|_| {
                            let h_sl = h_dst_slots.ptr.add(sl_off_bytes) as *mut i32;
                            for bi in 0..batch_n {
                                *h_sl.add(bi) = batch[bi].vram_slot as i32;
                            }
                            let d_sl_ptr = d_dst_slots.ptr + sl_off_bytes as u64;
                            let rc = (ctx_t.api.cu_memcpy_htod_async)(d_sl_ptr, h_sl as _, batch_n * 4, st);
                            if rc != 0 {
                                return Err(anyhow!("Async dst_slots H2D failed"));
                            }
                            let mut ws = d_w2_tmp.ptr;
                            let mut ss = d_s2_tmp.ptr;
                            let mut wd = w2_base;
                            let mut sd = s2_base;
                            let mut slp = d_sl_ptr;
                            let mut t_args: [*mut std::ffi::c_void; 5] = [
                                &mut ws as *mut _ as *mut std::ffi::c_void,
                                &mut ss as *mut _ as *mut std::ffi::c_void,
                                &mut wd as *mut _ as *mut std::ffi::c_void,
                                &mut sd as *mut _ as *mut std::ffi::c_void,
                                &mut slp as *mut _ as *mut std::ffi::c_void,
                            ];
                            ctx_t.launch(ctx_t.k.transpose_mxfp4_w2, (128, 12, batch_n as u32), (256, 1, 1), 0, st, &mut t_args)
                        })
                    };
                    match res.and_then(|_| {
                        let ev = Arc::clone(&h2d_ev_ring[h2d_ev_cur & (EV_RING_LEN - 1)]);
                        h2d_ev_cur = h2d_ev_cur.wrapping_add(1);
                        ev.record(st)?;
                        Ok(ev)
                    }) {
                        Ok(ev) => {
                            for job in &batch {
                                let _ = h2d_kicked_tx.send(H2dKicked {
                                    key: job.key,
                                    ok: true,
                                    event: Some(Arc::clone(&ev)),
                                });
                            }
                        }
                        Err(_) => {
                            for job in &batch {
                                let _ = h2d_kicked_tx.send(H2dKicked {
                                    key: job.key,
                                    ok: false,
                                    event: None,
                                });
                            }
                        }
                    }
                }
            })
        };

        // Background RAM Promoter + Zero-D2H / Full-Duplex D2H RAM Saver threads
        let (ram_promote_tx, ram_promote_thread, ram_save_tx, ram_save_done_rx, ram_saver_thread) =
            if ram_enabled {
                let (ptx, prx) = bounded::<RamPromoteJob>(64);
                let h2d_hi_p = h2d_hi_tx.clone();
                let h2d_lo_p = h2d_lo_tx.clone();
                let ph = thread::spawn(move || {
                    while let Ok(job) = prx.recv() {
                        unsafe {
                            let dst = std::slice::from_raw_parts_mut(job.staging_ptr as *mut u8, job.src_buf.len());
                            dst.copy_from_slice(&job.src_buf);
                        }
                        let msg = H2dJob {
                            key: job.key,
                            vram_slot: job.vram_slot,
                            staging_ptr: job.staging_ptr,
                            ok: true,
                            is_e8p: job.is_e8p,
                            is_q3_revive: job.is_q3_revive,
                            ev_before_write: job.ev_before_write,
                            q3_demote: job.q3_demote,
                        };
                        if job.high_prio {
                            let _ = h2d_hi_p.send(msg);
                        } else {
                            let _ = h2d_lo_p.send(msg);
                        }
                    }
                });

                let (stx, srx) = bounded::<RamSaveJob>(64);
                let (sdtx, sdrx) = bounded::<RamSaveDone>(64);
                let sh = thread::spawn(move || {
                    while let Ok(job) = srx.recv() {
                        let mut buf = job.dst_buf.unwrap_or_else(|| Vec::with_capacity(job.comp_len));
                        buf.resize(job.comp_len, 0);
                        unsafe {
                            let src = std::slice::from_raw_parts(job.staging_ptr as *const u8, job.comp_len);
                            buf.copy_from_slice(src);
                        }
                        let _ = sdtx.send(RamSaveDone {
                            key: job.key,
                            staging_idx: job.staging_idx,
                            is_e8p: job.is_e8p,
                            is_q3: job.is_q3,
                            from_d2h: job.from_d2h,
                            buf,
                        });
                    }
                });

                (Some(ptx), Some(ph), Some(stx), sdrx, Some(sh))
            } else {
                let (_sdtx, sdrx) = bounded::<RamSaveDone>(1);
                (None, None, None, sdrx, None)
            };

        // 2-Priority NVMe direct I/O worker pool (4 threads = SN740 3.93 GB/s QD4 peak!)
        let eff_io_threads = if io_threads > 0 {
            io_threads
        } else if is_ans_gpu {
            4
        } else {
            10
        };
        let (demand_tx, demand_rx) = unbounded::<IoJob>();
        let (prefetch_tx, prefetch_rx) = unbounded::<IoJob>();
        let e8p_path_opt = if e8p_enabled {
            pack.e8p.as_ref().map(|e| e.path.clone())
        } else {
            None
        };
        let mut workers = Vec::with_capacity(eff_io_threads);
        for _ in 0..eff_io_threads.max(1) {
            let drx = demand_rx.clone();
            let prx = prefetch_rx.clone();
            let h2d_hi_w = h2d_hi_tx.clone();
            let h2d_lo_w = h2d_lo_tx.clone();
            let path = pack.main_experts_path.clone();
            let e8p_path = e8p_path_opt.clone();
            workers.push(thread::spawn(move || {
                let mut reader = match DirectThreadReader::open(&path, unbuffered_io) {
                    Ok(r) => r,
                    Err(_) => return,
                };
                let mut e8p_reader = e8p_path.and_then(|p| DirectThreadReader::open(&p, unbuffered_io).ok());
                loop {
                    let job = match drx.try_recv() {
                        Ok(j) => j,
                        Err(_) => crossbeam_channel::select! {
                            recv(drx) -> msg => match msg { Ok(j) => j, Err(_) => break },
                            recv(prx) -> msg => match msg { Ok(j) => j, Err(_) => break },
                        },
                    };
                    let base = job.staging_ptr as *mut u8;
                    let ok = unsafe {
                        if job.is_e8p {
                            if let Some(er) = e8p_reader.as_mut() {
                                er.read_raw_record(
                                    job.offset,
                                    job.aligned_len,
                                    job.comp_len,
                                    base,
                                    ANS_STAGING_BYTES,
                                )
                                .is_ok()
                            } else {
                                false
                            }
                        } else if is_ans_gpu {
                            reader
                                .read_raw_record(
                                    job.offset,
                                    job.aligned_len,
                                    job.comp_len,
                                    base,
                                    ANS_STAGING_BYTES,
                                )
                                .is_ok()
                        } else {
                            let w12 = std::slice::from_raw_parts_mut(base.add(OFF_W1), TOTAL_W_BYTES);
                            let s12 = std::slice::from_raw_parts_mut(base.add(OFF_S1), TOTAL_S_BYTES);
                            reader
                                .read_and_decode_mx4s_direct(
                                    job.offset,
                                    job.aligned_len,
                                    job.comp_len,
                                    w12,
                                    s12,
                                )
                                .is_ok()
                        }
                    };
                    let msg = H2dJob {
                        key: job.key,
                        vram_slot: job.vram_slot,
                        staging_ptr: job.staging_ptr,
                        ok,
                        is_e8p: job.is_e8p,
                        is_q3_revive: false,
                        ev_before_write: job.ev_before_write,
                        q3_demote: job.q3_demote,
                    };
                    if job.high_prio {
                        let _ = h2d_hi_w.send(msg);
                    } else {
                        let _ = h2d_lo_w.send(msg);
                    }
                }
            }));
        }

        let free_vram = (0..vram_lru_cap).rev().collect();
        let free_vram2 = (0..e8p_lru_cap).rev().collect();
        let vram2_lru = NonZeroUsize::new(e8p_lru_cap).map(LruCache::new);
        let slot_bytes = if q3_enabled { q3_payload_bytes } else { 2_670_000 };
        let max_model_ram = 14_336 * slot_bytes;
        let static_budget = (ram_slots * slot_bytes).max((ram_min_gb.max(0.0) * 1e9) as usize).min(max_model_ram);
        let ram_budget_bytes = if ram_headroom_gb > 0.0 {
            if let Some((avail, total)) = query_system_ram_bytes() {
                compute_dynamic_ram_budget(avail, total, 0, static_budget, ram_min_gb, ram_headroom_gb, max_model_ram)
            } else {
                static_budget
            }
        } else {
            static_budget
        };
        let eff_ram_cap = if slot_bytes > 0 { ram_budget_bytes / slot_bytes } else { 0 };
        let max_ram_entries = if ram_enabled {
            if ram_headroom_gb > 0.0 || ram_min_gb > 0.0 {
                14_336
            } else {
                (ram_budget_bytes / E8P_PAYLOAD_BYTES).max(ram_slots) + 16
            }
        } else {
            0
        };
        let ram_lru = NonZeroUsize::new(max_ram_entries).map(LruCache::new);

        // Build exact physical_layer -> dense 0..27 MoE layer index map for 14,336-entry RS-LRFU table!
        let mut moe_layers: Vec<u16> = pack.expert_index.keys().map(|&(l, _)| l).collect();
        moe_layers.sort_unstable();
        moe_layers.dedup();
        let mut layer_to_dense = [0u8; 72];
        for (di, &phys_l) in moe_layers.iter().enumerate() {
            if (phys_l as usize) < 72 {
                layer_to_dense[phys_l as usize] = di.min(27) as u8;
            }
        }
        let n_lrfu = moe_layers.len().max(28) * 512;

        let mut ev_ring = Vec::with_capacity(EV_RING_LEN);
        for _ in 0..EV_RING_LEN {
            ev_ring.push(Arc::new(ctx.create_event()?));
        }

        let mut stats = CacheStats::default();
        stats.q3_mode = q3_enabled;

        Ok(Self {
            ctx,
            pack,
            vram_cap,
            vram_lru_cap,
            e8p_vram_cap,
            e8p_lru_cap,
            ram_cap: eff_ram_cap,
            ram_budget_bytes,
            ram_min_gb,
            ram_headroom_gb,
            last_ram_check: Instant::now(),
            ram_used_bytes: 0,
            is_ans_gpu,
            e8p_enabled,
            q3_enabled,
            q3_w2_mode,
            use_rs_lrfu,
            e8p_rank_thresh,
            e8p_policy,
            e8p_promote_hits,
            w1_slab,
            s1_slab,
            w2_slab,
            s2_slab,
            e8p_w1_slab,
            e8p_w2_slab,
            e8p_s1_slab,
            e8p_s2_slab,
            e8p_cb_gpu,
            q3_w1_slab,
            q3_w2_slab,
            q3_s1_slab,
            q3_s2_slab,
            staging_bufs,
            free_staging,
            retiring_staging: Vec::with_capacity(NUM_H2D_STAGING),
            d2h_staging_bufs,
            d2h_free_staging,
            retiring_d2h: Vec::with_capacity(NUM_D2H_STAGING),
            d2h_ev_ring,
            d2h_ev_cursor: 0,
            ram_saving_d2h_count: 0,
            vram_lru: LruCache::new(NonZeroUsize::new(vram_lru_cap).unwrap()),
            free_vram,
            pinned_vram: HashSet::with_capacity(128),
            vram2_lru,
            free_vram2,
            pinned_vram2: HashSet::with_capacity(128),
            pending_free_vram2: Vec::with_capacity(16),
            transient2_cursor: 0,
            transient4_cursor: 0,
            ram_lru,
            ram_free_bufs: Vec::new(),
            ram_saving_count: 0,
            was_evicted_from_vram: HashSet::with_capacity(4096),
            access_counts: HashMap::with_capacity(4096),
            core_hits: HashMap::with_capacity(4096),
            layer_to_dense,
            lrfu_m: vec![0.0f32; n_lrfu],
            lrfu_slow: vec![0.0f32; n_lrfu],
            lrfu_rd_w: vec![1.0f32; n_lrfu],
            lrfu_scale: 1.0f32,
            lrfu_scale_slow: 1.0f32,
            slot4_key: vec![(u16::MAX, u16::MAX); vram_lru_cap],
            slot4_idx: vec![u16::MAX; vram_lru_cap],
            slot4_busy: vec![4u8; vram_cap], // bit 2 = empty
            slot2_key: vec![(u16::MAX, u16::MAX); e8p_lru_cap],
            slot2_idx: vec![u16::MAX; e8p_lru_cap],
            slot2_busy: vec![4u8; e8p_vram_cap],
            ev_ring,
            ev_ring_cursor: 0,
            inflight: HashMap::with_capacity(64),
            la_ready_keys: HashMap::with_capacity(64),
            demand_tx: Some(demand_tx),
            prefetch_tx: Some(prefetch_tx),
            ram_promote_tx,
            ram_save_tx,
            ram_save_done_rx,
            h2d_hi_tx_keep: Some(h2d_hi_tx),
            h2d_lo_tx_keep: Some(h2d_lo_tx),
            h2d_kicked_rx,
            workers,
            h2d_thread: Some(h2d_thread),
            ram_promote_thread,
            ram_saver_thread,
            psr_enabled,
            psr_suppressed: false,
            psr_protect_k,
            psr_delta,
            psr_delta_min,
            psr_delta_max,
            e8p_psr_scale,
            pi_dampener_enabled: true,
            pi_layers: (0..28).map(|_| LayerPiDampener::new()).collect(),
            gc_routing: true,
            gc_mode: GcMode::Waterfill,
            gc_gamma: 0.12,
            gc_alpha: -0.25,
            gc_beta: 1.0,
            gc_renorm_exp: 0.5,
            gc_lambda: 0.015,
            gc_ipr_c: 0.0,
            gc_target_k: 8.8,
            gc_barostat_eta: 0.04,
            gc_layer_w: [1.0f32; 28],
            gc_probe_drop_layer: None,
            baro_log_lambda: 0.015f32.ln(),
            baro_tok_k_sum: 0.0,
            baro_tok_layers: 0,
            pin_early_layers: 0,
            stats,
        })
    }

    pub fn reset_pi_state(&mut self) {
        for p in &mut self.pi_layers {
            p.reset();
        }
        self.psr_suppressed = false;
        self.baro_log_lambda = match self.gc_mode {
            GcMode::Waterfill => self.gc_lambda.max(1e-4).ln(),
            GcMode::Ipr | GcMode::Alpha => 0.0,
        };
        self.baro_tok_k_sum = 0.0;
        self.baro_tok_layers = 0;
    }

    /// Format per-layer average active expert count `k_L` across all 28 MoE layers.
    pub fn per_layer_avg_k(&self) -> Vec<f32> {
        (0..28)
            .map(|l| {
                if self.stats.gc_layer_calls[l] > 0 {
                    self.stats.gc_layer_active[l] as f32 / self.stats.gc_layer_calls[l] as f32
                } else {
                    10.0
                }
            })
            .collect()
    }

    /// Mean Jaccard PI dampener gain `alpha_t` across all 28 MoE layers (1.0 = normal, <0.5 = elevated loop risk).
    pub fn mean_pi_alpha(&self) -> f32 {
        if self.pi_layers.is_empty() {
            return 1.0;
        }
        let s: f32 = self.pi_layers.iter().map(|p| p.last_alpha).sum();
        s / (self.pi_layers.len() as f32)
    }

    /// Mean Jaccard EMA `J_t` across all 28 MoE layers (for Forced-Attractor relaxation telemetry).
    pub fn mean_pi_jaccard(&self) -> f32 {
        if self.pi_layers.is_empty() {
            return 0.0;
        }
        let s: f32 = self.pi_layers.iter().map(|p| p.j_ema).sum();
        s / (self.pi_layers.len() as f32)
    }

    pub fn vram_gb(&self) -> f64 {
        let warm_bytes = if self.q3_enabled {
            self.e8p_vram_cap * match self.q3_w2_mode {
                1 => Q3Q2_PAYLOAD_BYTES,
                2 => Q3D28_PAYLOAD_BYTES,
                _ => Q3_PAYLOAD_BYTES,
            }
        } else {
            self.e8p_vram_cap * E8P_PAYLOAD_BYTES
        };
        (self.vram_cap * EXPERT_UNPACKED_BYTES + warm_bytes) as f64 / 1e9
    }

    pub fn reset_stats(&mut self) {
        self.stats.reset();
        self.la_ready_keys.clear();
    }

    #[inline]
    pub fn q3_w2_bytes(&self) -> usize {
        match self.q3_w2_mode {
            1 => Q3Q2_W2_BYTES,
            2 => Q3D28_W2_BYTES,
            _ => Q3_W2_BYTES,
        }
    }

    #[inline]
    pub fn q3_payload_bytes(&self) -> usize {
        match self.q3_w2_mode {
            1 => Q3Q2_PAYLOAD_BYTES,
            2 => Q3D28_PAYLOAD_BYTES,
            _ => Q3_PAYLOAD_BYTES,
        }
    }

    #[inline]
    pub fn ram_slot_bytes(&self) -> usize {
        if self.q3_enabled {
            self.q3_payload_bytes()
        } else {
            2_670_000
        }
    }

    #[inline]
    pub fn ram_used_bytes(&self) -> usize {
        self.ram_used_bytes
    }

    /// Live-update guaranteed minimum RAM cache floor (GB) and target free OS RAM headroom (GB).
    pub fn set_ram_policy(&mut self, min_gb: f64, headroom_gb: f64) {
        self.ram_min_gb = min_gb.max(0.0);
        self.ram_headroom_gb = headroom_gb.max(0.0);
        let slot_b = self.ram_slot_bytes().max(1);
        let max_model = 14_336 * slot_b;
        let floor = ((self.ram_min_gb * 1e9) as usize).min(max_model);
        if self.ram_headroom_gb <= 0.0 {
            self.ram_budget_bytes = floor;
            self.ram_cap = self.ram_budget_bytes / slot_b;
            if self.ram_used_bytes > self.ram_budget_bytes {
                self.trim_ram_to_budget();
            }
            return;
        }
        self.last_ram_check = Instant::now() - std::time::Duration::from_secs(1);
        self.poll_dynamic_ram_budget();
    }

    /// Re-evaluate system available physical RAM (`GlobalMemoryStatusEx`, throttled to 250 ms)
    /// and immediately free extra RAM cache buffers above `ram_min_gb` back to the OS whenever
    /// free RAM dips below `ram_headroom_gb`!
    pub fn poll_dynamic_ram_budget(&mut self) {
        if self.ram_headroom_gb <= 0.0 || self.ram_lru.is_none() {
            return;
        }
        if self.last_ram_check.elapsed() < std::time::Duration::from_millis(250) {
            return;
        }
        self.last_ram_check = Instant::now();
        let Some((avail, total)) = query_system_ram_bytes() else {
            return;
        };
        let slot_b = self.ram_slot_bytes().max(1);
        let max_model = 14_336 * slot_b;
        let new_budget = compute_dynamic_ram_budget(
            avail,
            total,
            self.ram_used_bytes,
            self.ram_budget_bytes,
            self.ram_min_gb,
            self.ram_headroom_gb,
            max_model,
        );
        self.ram_budget_bytes = new_budget;
        self.ram_cap = new_budget / slot_b;
        if self.ram_used_bytes > self.ram_budget_bytes {
            self.trim_ram_to_budget();
        }
    }

    /// Immediately release any dynamically expanded RAM above `ram_min_gb` back to the OS
    /// (called before large cold-start 32K prefills so `/compact` gets the full 32K window!).
    pub fn trim_dynamic_ram_to_floor(&mut self) {
        if self.ram_headroom_gb <= 0.0 || self.ram_lru.is_none() {
            return;
        }
        let slot_b = self.ram_slot_bytes().max(1);
        let floor_bytes = ((self.ram_min_gb.max(0.0) * 1e9) as usize).max(slot_b);
        if self.ram_budget_bytes > floor_bytes {
            self.ram_budget_bytes = floor_bytes;
            self.ram_cap = floor_bytes / slot_b;
        }
        if self.ram_used_bytes > self.ram_budget_bytes {
            self.trim_ram_to_budget();
        }
    }

    /// Evict coldest RAM entries and drop their `Vec<u8>` allocations immediately (VirtualFree on Win32)
    /// until `ram_used_bytes <= ram_budget_bytes`.
    fn trim_ram_to_budget(&mut self) {
        self.ram_free_bufs.clear();
        while self.ram_used_bytes > self.ram_budget_bytes {
            let Some((vkey, _)) = self.pick_ram_victim() else {
                break;
            };
            if let Some(ram) = self.ram_lru.as_mut() {
                if let Some(old_entry) = ram.pop(&vkey) {
                    self.ram_used_bytes = self.ram_used_bytes.saturating_sub(old_entry.buf.len());
                    self.stats.ram_used = ram.len();
                    drop(old_entry);
                } else {
                    break;
                }
            } else {
                break;
            }
        }
    }

    #[inline]
    fn ram_key_score(&self, key: (u16, u16)) -> f32 {
        if self.use_rs_lrfu {
            self.lrfu_score(key)
        } else {
            self.access_counts.get(&key).copied().unwrap_or(0) as f32
        }
    }

    /// Pick the coldest victim among the 32 oldest entries in `ram_lru` (unified RS-LRFU or Sampled LFU-LRU).
    fn pick_ram_victim(&self) -> Option<((u16, u16), f32)> {
        let ram = self.ram_lru.as_ref()?;
        let mut best: Option<((u16, u16), f32)> = None;
        for (checked, (k, _)) in ram.iter().rev().enumerate() {
            if checked >= 32 {
                break;
            }
            let sc = self.ram_key_score(*k);
            if best.map_or(true, |(_, bc)| sc < bc) {
                best = Some((*k, sc));
                if sc <= 0.0 {
                    break;
                }
            }
        }
        best
    }

    #[inline]
    fn drop_ram_if_present(&mut self, key: &(u16, u16)) {
        if let Some(ram) = self.ram_lru.as_mut() {
            if let Some(old) = ram.pop(key) {
                self.ram_used_bytes = self.ram_used_bytes.saturating_sub(old.buf.len());
                self.stats.ram_used = ram.len();
                if self.ram_used_bytes <= self.ram_budget_bytes && self.ram_free_bufs.len() < 32 {
                    if let Ok(v) = Arc::try_unwrap(old.buf) {
                        self.ram_free_bufs.push(v);
                    }
                }
            }
        }
    }

    fn insert_saved_ram(&mut self, saved: RamSaveDone) {
        if saved.from_d2h {
            self.ram_saving_d2h_count = self.ram_saving_d2h_count.saturating_sub(1);
        } else {
            self.ram_saving_count = self.ram_saving_count.saturating_sub(1);
        }
        let new_len = saved.buf.len();
        // Enforce 100% strict exclusivity for warm victim D2H saves: if key re-entered VRAM while in flight, drop it!
        if saved.is_q3 && self.is_resident_vram(&saved.key) {
            if self.ram_used_bytes <= self.ram_budget_bytes && self.ram_free_bufs.len() < 32 {
                self.ram_free_bufs.push(saved.buf);
            }
            return;
        }
        if self.ram_budget_bytes < new_len {
            return;
        }
        let new_sc = self.ram_key_score(saved.key);
        let already_in = self.ram_lru.as_ref().map_or(false, |r| r.contains(&saved.key));
        if !already_in {
            while self.ram_used_bytes + new_len > self.ram_budget_bytes {
                let Some((vkey, vsc)) = self.pick_ram_victim() else { break; };
                if new_sc < vsc && self.ram_used_bytes + new_len > self.ram_budget_bytes {
                    if self.ram_free_bufs.len() < 32 {
                        self.ram_free_bufs.push(saved.buf);
                    }
                    return;
                }
                if let Some(ram) = self.ram_lru.as_mut() {
                    if let Some(old_entry) = ram.pop(&vkey) {
                        self.ram_used_bytes = self.ram_used_bytes.saturating_sub(old_entry.buf.len());
                        if self.ram_free_bufs.len() < 32 {
                            if let Ok(old_vec) = Arc::try_unwrap(old_entry.buf) {
                                self.ram_free_bufs.push(old_vec);
                            }
                        }
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
        }
        if let Some(ram) = self.ram_lru.as_mut() {
            if let Some(prev) = ram.put(
                saved.key,
                RamEntry {
                    is_e8p: saved.is_e8p,
                    is_q3: saved.is_q3,
                    buf: Arc::new(saved.buf),
                },
            ) {
                self.ram_used_bytes = self.ram_used_bytes.saturating_sub(prev.buf.len());
            }
            self.ram_used_bytes += new_len;
            self.stats.ram_used = ram.len();
        }
    }

    /// Launch non-blocking Full-Duplex D2H copy of an evicted warm `Q3/2D8/Q2` VRAM slot into pinned host
    /// staging on `ctx.d2h_stream` (strictly ordered AFTER `ev_comp` on `compute_stream`).
    /// Returns `Some(ev_d2h)` so `transfer_stream` waits on `ev_d2h` before overwriting `qsl`!
    fn kick_d2h_save_q3(
        &mut self,
        qk: (u16, u16),
        qsl: usize,
        qscore: f32,
        ev_comp: &CudaEvent,
    ) -> Option<Arc<CudaEvent>> {
        if !self.q3_enabled || self.ram_lru.is_none() || self.ram_save_tx.is_none() {
            return None;
        }
        // Rule 1: Never build a FIFO queue on d2h_stream (at most 1 D2H in flight -> 0 ms queue backup,
        // 100% hidden inside the ~0.75 ms NVMe read shadow on opposite PCIe duplex direction!).
        if !self.retiring_d2h.is_empty() {
            return None;
        }
        // Rule 2: Admission filter — never waste WDDM D2H fences on 1-hit wonders!
        if self.access_counts.get(&qk).copied().unwrap_or(0) < 2 {
            return None;
        }
        let payload = self.q3_payload_bytes();
        if self.ram_budget_bytes < payload {
            return None;
        }
        if self.ram_lru.as_ref().map_or(false, |r| r.contains(&qk)) {
            return None;
        }
        if self.ram_used_bytes + payload > self.ram_budget_bytes {
            if let Some((_, vsc)) = self.pick_ram_victim() {
                // 15% hysteresis margin prevents RAM ping-pong thrashing & excess WDDM fences
                if qscore <= vsc * 1.15 {
                    return None;
                }
            }
        }
        let d2h_idx = self.d2h_free_staging.pop()?;
        let dst_ptr = self.d2h_staging_bufs[d2h_idx].ptr;
        let w2_b = self.q3_w2_bytes();
        let qw1 = self.q3_w1_slab.as_ref()?.ptr + (qsl * Q3_W1_BYTES) as u64;
        let qw2 = self.q3_w2_slab.as_ref()?.ptr + (qsl * w2_b) as u64;
        let qs1 = self.q3_s1_slab.as_ref()?.ptr + (qsl * Q3_S1_BYTES) as u64;
        let qs2 = self.q3_s2_slab.as_ref()?.ptr + (qsl * Q3_S2_BYTES) as u64;
        let d2h_st = self.ctx.d2h_stream;

        let ev_d2h = Arc::clone(&self.d2h_ev_ring[self.d2h_ev_cursor % self.d2h_ev_ring.len()]);
        self.d2h_ev_cursor = self.d2h_ev_cursor.wrapping_add(1);

        let ok = ev_comp.stream_wait(d2h_st).is_ok()
            && unsafe {
                let api = &self.ctx.api;
                let r1 = (api.cu_memcpy_dtoh_async)(dst_ptr as _, qw1, Q3_W1_BYTES, d2h_st);
                let r2 = (api.cu_memcpy_dtoh_async)(dst_ptr.add(Q3_W1_BYTES) as _, qw2, w2_b, d2h_st);
                let r3 = (api.cu_memcpy_dtoh_async)(dst_ptr.add(Q3_W1_BYTES + w2_b) as _, qs1, Q3_S1_BYTES, d2h_st);
                let r4 = (api.cu_memcpy_dtoh_async)(dst_ptr.add(Q3_W1_BYTES + w2_b + Q3_S1_BYTES) as _, qs2, Q3_S2_BYTES, d2h_st);
                r1 == 0 && r2 == 0 && r3 == 0 && r4 == 0
            }
            && ev_d2h.record(d2h_st).is_ok();

        if !ok {
            self.d2h_free_staging.push(d2h_idx);
            return None;
        }
        self.retiring_d2h.push(RetiringD2h {
            key: qk,
            d2h_idx,
            payload_len: payload,
            event: Arc::clone(&ev_d2h),
        });
        self.stats.d2h_saves += 1;
        Some(ev_d2h)
    }

    fn reap_async_queues(&mut self) {
        self.poll_dynamic_ram_budget();

        while let Ok(saved) = self.ram_save_done_rx.try_recv() {
            let sidx = saved.staging_idx;
            let from_d2h = saved.from_d2h;
            self.insert_saved_ram(saved);
            if from_d2h {
                self.d2h_free_staging.push(sidx);
            } else {
                self.free_staging.push(sidx);
            }
        }

        let mut di = 0;
        while di < self.retiring_d2h.len() {
            if self.retiring_d2h[di].event.query_done() {
                let r = self.retiring_d2h.swap_remove(di);
                if let Some(tx) = &self.ram_save_tx {
                    let dst_buf = self.ram_free_bufs.pop();
                    if tx
                        .send(RamSaveJob {
                            key: r.key,
                            staging_idx: r.d2h_idx,
                            staging_ptr: self.d2h_staging_bufs[r.d2h_idx].ptr as usize,
                            comp_len: r.payload_len,
                            is_e8p: false,
                            is_q3: true,
                            from_d2h: true,
                            dst_buf,
                        })
                        .is_ok()
                    {
                        self.ram_saving_d2h_count += 1;
                        continue;
                    }
                }
                self.d2h_free_staging.push(r.d2h_idx);
            } else {
                di += 1;
            }
        }

        let mut i = 0;
        while i < self.retiring_staging.len() {
            if self.retiring_staging[i].event.query_done() {
                let r = self.retiring_staging.swap_remove(i);
                if r.save_to_ram && self.free_staging.len() >= 4 {
                    if let Some(tx) = &self.ram_save_tx {
                        let dst_buf = self.ram_free_bufs.pop();
                        if tx
                            .send(RamSaveJob {
                                key: r.key,
                                staging_idx: r.staging_idx,
                                staging_ptr: self.staging_bufs[r.staging_idx].ptr as usize,
                                comp_len: r.comp_len,
                                is_e8p: r.is_e8p,
                                is_q3: false,
                                from_d2h: false,
                                dst_buf,
                            })
                            .is_ok()
                        {
                            self.ram_saving_count += 1;
                            continue;
                        }
                    }
                }
                self.free_staging.push(r.staging_idx);
            } else {
                i += 1;
            }
        }
    }

    pub fn poll_io_completions(&mut self) -> Result<()> {
        self.reap_async_queues();

        while let Ok(kicked) = self.h2d_kicked_rx.try_recv() {
            if !kicked.ok {
                return Err(anyhow!("NVMe/H2D/nvCOMP pipeline failed for expert {:?}", kicked.key));
            }
            if let Some(entry) = self.inflight.get_mut(&kicked.key) {
                entry.gpu_kicked = true;
                entry.event = kicked.event;
            }
        }

        let mut completed_la = [(0u16, 0u16); 64];
        let mut n_la = 0usize;
        for (&k, e) in &self.inflight {
            if n_la < 64
                && e.from_lookahead
                && e.gpu_kicked
                && e.event.as_ref().map_or(false, |ev| ev.query_done())
            {
                completed_la[n_la] = k;
                n_la += 1;
            }
        }
        for &k in &completed_la[..n_la] {
            if let Some(entry) = self.inflight.remove(&k) {
                self.commit_q3_demote(entry.q3_demote_commit);
                if entry.is_e8p {
                    self.unpin_vram2_slot(entry.vram_slot);
                    if !entry.is_transient {
                        self.put_vram2(entry.key, entry.vram_slot);
                    }
                } else {
                    self.unpin_vram4(entry.vram_slot);
                    if !entry.is_transient {
                        self.put_vram4(entry.key, entry.vram_slot);
                        // Eagerly drop duplicate 2-bit/Q3 slot so 4b & warm VRAM slabs remain 100% disjoint!
                        self.drop_vram2_if_present(&entry.key);
                    }
                    if entry.is_upgrade {
                        self.stats.upgrades_2to4 += 1;
                    }
                }
                if entry.save_to_ram {
                    if let Some(ev) = entry.event {
                        self.retiring_staging.push(RetiringStaging {
                            key: entry.key,
                            staging_idx: entry.staging_idx,
                            comp_len: entry.comp_len,
                            save_to_ram: true,
                            is_e8p: entry.is_e8p,
                            event: ev,
                        });
                    } else {
                        self.free_staging.push(entry.staging_idx);
                    }
                } else {
                    self.free_staging.push(entry.staging_idx);
                }
                if !entry.is_transient && !entry.is_upgrade {
                    self.la_ready_keys.insert(entry.key, (entry.from_ram, entry.is_e8p));
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn record_compute_ev(&mut self) -> Result<Arc<CudaEvent>> {
        let ev = Arc::clone(&self.ev_ring[self.ev_ring_cursor & (EV_RING_LEN - 1)]);
        self.ev_ring_cursor = self.ev_ring_cursor.wrapping_add(1);
        ev.record(self.ctx.compute_stream)?;
        Ok(ev)
    }

    #[inline]
    fn pin_vram4(&mut self, sl: usize) {
        self.pinned_vram.insert(sl);
        if sl < self.slot4_busy.len() {
            self.slot4_busy[sl] |= 1;
        }
    }

    #[inline]
    fn unpin_vram4(&mut self, sl: usize) {
        self.pinned_vram.remove(&sl);
        if sl < self.slot4_busy.len() {
            self.slot4_busy[sl] &= !1;
        }
    }

    #[inline]
    fn pin_vram2(&mut self, sl: usize) {
        self.pinned_vram2.insert(sl);
        if sl < self.slot2_busy.len() {
            self.slot2_busy[sl] |= 1;
        }
    }

    #[inline]
    fn put_vram4(&mut self, key: (u16, u16), sl: usize) {
        if let Some((old_k, old_sl)) = self.vram_lru.push(key, sl) {
            if old_sl != sl {
                if old_sl < self.vram_lru_cap {
                    self.slot4_key[old_sl] = (u16::MAX, u16::MAX);
                    self.slot4_idx[old_sl] = u16::MAX;
                    self.slot4_busy[old_sl] |= 4;
                }
                self.la_ready_keys.remove(&old_k);
                self.pinned_vram.remove(&old_sl);
                if old_sl < self.vram_lru_cap && !self.free_vram.contains(&old_sl) {
                    self.free_vram.push(old_sl);
                }
            }
        }
        if sl < self.vram_lru_cap {
            self.slot4_key[sl] = key;
            self.slot4_idx[sl] = self.lrfu_idx(key) as u16;
            self.slot4_busy[sl] &= !4;
        }
        if self.q3_enabled {
            self.drop_ram_if_present(&key);
        }
    }

    #[inline]
    fn pop_vram4(&mut self, key: &(u16, u16)) -> Option<usize> {
        let sl = self.vram_lru.pop(key)?;
        if sl < self.vram_lru_cap {
            self.slot4_key[sl] = (u16::MAX, u16::MAX);
            self.slot4_idx[sl] = u16::MAX;
            self.slot4_busy[sl] |= 4;
        }
        Some(sl)
    }

    #[inline]
    fn put_vram2(&mut self, key: (u16, u16), sl: usize) {
        // Use `push` (not `put`) so any displaced/overwritten warm slot is cleanly retired and never
        // left stranded with `slot2_busy[old_sl] == 0` while missing from `vram2_lru`!
        let displaced = self.vram2_lru.as_mut().and_then(|v2| v2.push(key, sl));
        if let Some((old_k, old_sl)) = displaced {
            if old_sl != sl {
                if old_sl < self.e8p_lru_cap {
                    self.slot2_key[old_sl] = (u16::MAX, u16::MAX);
                    self.slot2_idx[old_sl] = u16::MAX;
                    self.slot2_busy[old_sl] |= 4;
                }
                self.la_ready_keys.remove(&old_k);
                if self.pinned_vram2.contains(&old_sl) {
                    if !self.pending_free_vram2.contains(&old_sl) {
                        self.pending_free_vram2.push(old_sl);
                    }
                } else if old_sl < self.e8p_lru_cap && !self.free_vram2.contains(&old_sl) {
                    self.free_vram2.push(old_sl);
                }
            }
        }
        if sl < self.e8p_lru_cap {
            self.slot2_key[sl] = key;
            self.slot2_idx[sl] = self.lrfu_idx(key) as u16;
            self.slot2_busy[sl] &= !4;
        }
    }

    #[inline]
    fn pop_vram2(&mut self, key: &(u16, u16)) -> Option<usize> {
        let sl = self.vram2_lru.as_mut().and_then(|v2| v2.pop(key))?;
        if sl < self.e8p_lru_cap {
            self.slot2_key[sl] = (u16::MAX, u16::MAX);
            self.slot2_idx[sl] = u16::MAX;
            self.slot2_busy[sl] |= 4;
        }
        Some(sl)
    }

    /// Eagerly drop a 2-bit E8P / Q3 VRAM copy once a 4-bit MXFP4 copy is promoted/loaded (100% disjoint!).
    #[inline]
    fn drop_vram2_if_present(&mut self, key: &(u16, u16)) {
        if let Some(old_sl2) = self.pop_vram2(key) {
            self.la_ready_keys.remove(key);
            if self.pinned_vram2.contains(&old_sl2) {
                self.pending_free_vram2.push(old_sl2);
            } else {
                self.free_vram2.push(old_sl2);
            }
        }
    }

    #[inline]
    fn unpin_vram2_slot(&mut self, sl: usize) {
        self.pinned_vram2.remove(&sl);
        if sl < self.slot2_busy.len() {
            self.slot2_busy[sl] &= !1;
        }
        if let Some(pos) = self.pending_free_vram2.iter().position(|&x| x == sl) {
            self.pending_free_vram2.swap_remove(pos);
            self.free_vram2.push(sl);
        }
    }

    fn acquire_staging(&mut self) -> Result<usize> {
        loop {
            self.poll_io_completions()?;
            if let Some(idx) = self.free_staging.pop() {
                return Ok(idx);
            }
            if !self.retiring_staging.is_empty() {
                let r = self.retiring_staging.remove(0);
                r.event.synchronize()?;
                return Ok(r.staging_idx);
            }
            if self.ram_saving_count > 0 {
                let saved = self
                    .ram_save_done_rx
                    .recv()
                    .map_err(|_| anyhow!("RAM saver closed"))?;
                let sidx = saved.staging_idx;
                let from_d2h = saved.from_d2h;
                self.insert_saved_ram(saved);
                if from_d2h {
                    self.d2h_free_staging.push(sidx);
                    continue;
                }
                return Ok(sidx);
            }
            let kicked = self.h2d_kicked_rx.recv().map_err(|_| anyhow!("H2D dispatcher closed"))?;
            if !kicked.ok {
                return Err(anyhow!("NVMe/H2D/nvCOMP failed for {:?}", kicked.key));
            }
            let is_la = self.inflight.get(&kicked.key).map_or(false, |e| e.from_lookahead);
            if is_la {
                if let Some(entry) = self.inflight.remove(&kicked.key) {
                    if let Some(ev) = kicked.event {
                        ev.synchronize()?;
                    }
                    self.commit_q3_demote(entry.q3_demote_commit);
                    if entry.is_e8p {
                        self.unpin_vram2_slot(entry.vram_slot);
                        if !entry.is_transient {
                            self.put_vram2(entry.key, entry.vram_slot);
                        }
                    } else {
                        self.unpin_vram4(entry.vram_slot);
                        if !entry.is_transient {
                            self.put_vram4(entry.key, entry.vram_slot);
                            self.drop_vram2_if_present(&entry.key);
                        }
                        if entry.is_upgrade {
                            self.stats.upgrades_2to4 += 1;
                        }
                    }
                    if !entry.is_transient && !entry.is_upgrade {
                        self.la_ready_keys.insert(entry.key, (entry.from_ram, entry.is_e8p));
                    }
                    return Ok(entry.staging_idx);
                }
            } else if let Some(entry) = self.inflight.get_mut(&kicked.key) {
                entry.gpu_kicked = true;
                entry.event = kicked.event;
            }
        }
    }

    #[inline]
    fn lrfu_idx(&self, key: (u16, u16)) -> usize {
        let dl = if (key.0 as usize) < 72 {
            self.layer_to_dense[key.0 as usize] as usize
        } else {
            0
        };
        let idx = dl * 512 + (key.1 as usize);
        idx.min(self.lrfu_m.len().saturating_sub(1))
    }

    #[inline]
    fn lrfu_fast_score(&self, key: (u16, u16)) -> f32 {
        let idx = self.lrfu_idx(key);
        (self.lrfu_m[idx] / self.lrfu_scale) * self.lrfu_rd_w[idx]
    }

    #[inline]
    fn lrfu_score(&self, key: (u16, u16)) -> f32 {
        let idx = self.lrfu_idx(key);
        self.lrfu_m[idx] * (LRFU_ALPHA_FAST / self.lrfu_scale)
            + self.lrfu_slow[idx] * (LRFU_ALPHA_SLOW / self.lrfu_scale_slow)
    }

    #[inline]
    fn lrfu_touch(&mut self, key: (u16, u16), weight: f32, advance_clk: bool) -> f32 {
        if advance_clk {
            self.lrfu_scale *= LRFU_EXP_FAST;
            if self.lrfu_scale > 1e15f32 {
                const INV: f32 = 1e-15f32;
                self.lrfu_scale *= INV;
                for v in &mut self.lrfu_m {
                    *v *= INV;
                }
            }
            self.lrfu_scale_slow *= LRFU_EXP_SLOW;
            if self.lrfu_scale_slow > 1e15f32 {
                const INV: f32 = 1e-15f32;
                self.lrfu_scale_slow *= INV;
                for v in &mut self.lrfu_slow {
                    *v *= INV;
                }
            }
        }
        let idx = self.lrfu_idx(key);
        let nf = self.lrfu_m[idx] + weight * self.lrfu_scale;
        let ns = self.lrfu_slow[idx] + weight * self.lrfu_scale_slow;
        self.lrfu_m[idx] = nf;
        self.lrfu_slow[idx] = ns;
        nf * (LRFU_ALPHA_FAST / self.lrfu_scale) + ns * (LRFU_ALPHA_SLOW / self.lrfu_scale_slow)
    }

    /// Seed RS-LRFU frequencies & classic access_counts from Layer-Major Prefill's exact per-expert token counts!
    /// Keeps `lrfu_clock` frozen during prefill so Layer 0..27 share the exact same time epoch —
    /// allowing VRAM to retain the global top-(V4 + VQ3) hottest experts across ALL 28 layers!
    pub fn touch_prefill_counts(&mut self, layer_idx: u16, counts: &[(u16, usize)]) {
        for &(eid, cnt) in counts {
            let key = (layer_idx, eid);
            let ac = self.access_counts.entry(key).or_insert(0);
            *ac = ac.saturating_add((cnt as u16).min(16));
            if self.use_rs_lrfu {
                // Smooth log-frequency (0.24..1.80) so decode hits (+1.0) compete immediately while
                // high-skew semantic layers (L25..L64) naturally outrank flat early layers (L5..L14)!
                let w = (cnt as f32).ln_1p() * 0.35;
                self.lrfu_touch(key, w, false);
            }
        }
    }

    /// Launch fused SM120 On-GPU Eviction Quantization: MXFP4 `src_4b_slot` -> Q3-H32-g128 `dst_q3_slot` (~85 us).
    /// Runs asynchronously on `compute_stream` strictly AFTER any prior compute on both slots!
    fn launch_evict_4b_to_q3(&self, src_4b_slot: usize, dst_q3_slot: usize) -> Result<()> {
        let mut w1_4 = self.w1_slab.ptr;
        let mut s1_4 = self.s1_slab.ptr;
        let mut w2_4 = self.w2_slab.ptr;
        let mut s2_4 = self.s2_slab.ptr;
        let mut qw1 = self.q3_w1_slab.as_ref().unwrap().ptr;
        let mut qs1 = self.q3_s1_slab.as_ref().unwrap().ptr;
        let mut qw2 = self.q3_w2_slab.as_ref().unwrap().ptr;
        let mut qs2 = self.q3_s2_slab.as_ref().unwrap().ptr;
        let mut src_i = src_4b_slot as i32;
        let mut dst_i = dst_q3_slot as i32;
        let mut args: [*mut std::ffi::c_void; 10] = [
            &mut w1_4 as *mut _ as *mut std::ffi::c_void,
            &mut s1_4 as *mut _ as *mut std::ffi::c_void,
            &mut w2_4 as *mut _ as *mut std::ffi::c_void,
            &mut s2_4 as *mut _ as *mut std::ffi::c_void,
            &mut qw1 as *mut _ as *mut std::ffi::c_void,
            &mut qs1 as *mut _ as *mut std::ffi::c_void,
            &mut qw2 as *mut _ as *mut std::ffi::c_void,
            &mut qs2 as *mut _ as *mut std::ffi::c_void,
            &mut src_i as *mut _ as *mut std::ffi::c_void,
            &mut dst_i as *mut _ as *mut std::ffi::c_void,
        ];
        let ev_k = match self.q3_w2_mode {
            1 => self.ctx.k.evict_mxfp4_to_q3q2,
            2 => self.ctx.k.evict_mxfp4_to_q3d28,
            _ => self.ctx.k.evict_mxfp4_to_q3,
        };
        unsafe {
            self.ctx.launch(
                ev_k,
                (1792, 1, 1),
                (128, 1, 1),
                0,
                self.ctx.compute_stream,
                &mut args,
            )
        }
    }

    /// Reserve a Q3/2D8/Q2 destination slot for async `transfer_stream` eviction quantization (`4b -> Q3`).
    /// If evicting a warm resident `qk` from `vram2_lru`, kicks off a full-duplex async D2H save into
    /// Exclusive Warm Victim RAM on `d2h_stream` strictly AFTER `ev_comp`!
    fn reserve_q3_demote_slot(
        &mut self,
        vkey: (u16, u16),
        vscore: f32,
        protect: &[(u16, u16)],
        ev_comp: &CudaEvent,
    ) -> Option<(((u16, u16), usize), Option<Arc<CudaEvent>>)> {
        if !self.q3_enabled || self.vram2_lru.as_ref().map_or(true, |v2| v2.contains(&vkey)) {
            return None;
        }
        let mut ev_d2h_out: Option<Arc<CudaEvent>> = None;
        let q3_slot_opt = if let Some(sl) = self.free_vram2.pop() {
            Some(sl)
        } else {
            let mut prot_slots = [0usize; 64];
            let mut n_ps = 0usize;
            if let Some(v2) = self.vram2_lru.as_ref() {
                for pk in protect {
                    if let Some(&sl) = v2.peek(pk) {
                        if sl < self.e8p_lru_cap && n_ps < 64 {
                            self.slot2_busy[sl] |= 2;
                            prot_slots[n_ps] = sl;
                            n_ps += 1;
                        }
                    }
                }
            }
            let mut best_sl = usize::MAX;
            let mut best_sc = f32::INFINITY;
            let inv_f = LRFU_ALPHA_FAST / self.lrfu_scale;
            let inv_s = LRFU_ALPHA_SLOW / self.lrfu_scale_slow;
            let n_lrfu = self.lrfu_m.len();
            for sl in 0..self.e8p_lru_cap {
                if self.slot2_busy[sl] == 0 {
                    let idx = self.slot2_idx[sl] as usize;
                    let sc = if idx < n_lrfu {
                        self.lrfu_m[idx] * inv_f + self.lrfu_slow[idx] * inv_s
                    } else {
                        f32::INFINITY
                    };
                    if sc < best_sc {
                        best_sc = sc;
                        best_sl = sl;
                    }
                }
            }
            for &sl in &prot_slots[..n_ps] {
                self.slot2_busy[sl] &= !2;
            }
            if best_sl != usize::MAX && vscore >= best_sc * 1.08 {
                let qk = self.slot2_key[best_sl];
                let qsl = match self.pop_vram2(&qk) {
                    Some(s) => s,
                    None => {
                        self.slot2_key[best_sl] = (u16::MAX, u16::MAX);
                        self.slot2_idx[best_sl] = u16::MAX;
                        self.slot2_busy[best_sl] |= 4;
                        best_sl
                    }
                };
                self.la_ready_keys.remove(&qk);
                self.was_evicted_from_vram.insert(qk);
                ev_d2h_out = self.kick_d2h_save_q3(qk, qsl, best_sc, ev_comp);
                Some(qsl)
            } else {
                None
            }
        };

        if let Some(qsl) = q3_slot_opt {
            self.pin_vram2(qsl);
            self.stats.q3_evict_quants += 1;
            Some(((vkey, qsl), ev_d2h_out))
        } else {
            None
        }
    }

    /// Acquire a warm `Q3/2D8/Q2` VRAM slot to revive an Exclusive Warm Victim RAM hit via H2D.
    /// If no free warm slot exists, evicts the coldest unpinned warm resident via flat RS-LRFU scan
    /// and swaps it out to RAM on `d2h_stream` in full-duplex!
    fn acquire_vram2_slot_for_q3_revive(
        &mut self,
        protect: &[(u16, u16)],
        allow_d2h: bool,
    ) -> Result<(usize, Option<Arc<CudaEvent>>)> {
        if let Some(sl) = self.free_vram2.pop() {
            return Ok((sl, None));
        }
        let mut prot_slots = [0usize; 64];
        let mut n_ps = 0usize;
        if let Some(v2) = self.vram2_lru.as_ref() {
            for pk in protect {
                if let Some(&sl) = v2.peek(pk) {
                    if sl < self.e8p_lru_cap && n_ps < 64 {
                        self.slot2_busy[sl] |= 2;
                        prot_slots[n_ps] = sl;
                        n_ps += 1;
                    }
                }
            }
        }
        let mut best_sl = usize::MAX;
        let mut best_sc = f32::INFINITY;
        let inv_f = LRFU_ALPHA_FAST / self.lrfu_scale;
        let inv_s = LRFU_ALPHA_SLOW / self.lrfu_scale_slow;
        let n_lrfu = self.lrfu_m.len();
        for sl in 0..self.e8p_lru_cap {
            if self.slot2_busy[sl] == 0 {
                let idx = self.slot2_idx[sl] as usize;
                let sc = if idx < n_lrfu {
                    self.lrfu_m[idx] * inv_f + self.lrfu_slow[idx] * inv_s
                } else {
                    f32::INFINITY
                };
                if sc < best_sc {
                    best_sc = sc;
                    best_sl = sl;
                }
            }
        }
        for &sl in &prot_slots[..n_ps] {
            self.slot2_busy[sl] &= !2;
        }
        if best_sl == usize::MAX {
            return Err(anyhow!("No evictable warm Q3/2D8/Q2 VRAM slot available"));
        }
        let qk = self.slot2_key[best_sl];
        let qsl = match self.pop_vram2(&qk) {
            Some(s) => s,
            None => {
                self.slot2_key[best_sl] = (u16::MAX, u16::MAX);
                self.slot2_idx[best_sl] = u16::MAX;
                self.slot2_busy[best_sl] |= 4;
                best_sl
            }
        };
        self.la_ready_keys.remove(&qk);
        self.was_evicted_from_vram.insert(qk);
        let ev_comp = self.record_compute_ev()?;
        // Rule 3: Never block a synchronous demand RAM revive behind a D2H copy (only swap out on lookahead!)
        let ev_d2h = if allow_d2h {
            self.kick_d2h_save_q3(qk, qsl, best_sc, &ev_comp)
        } else {
            None
        };
        Ok((qsl, Some(ev_d2h.unwrap_or(ev_comp))))
    }

    /// Expose an asynchronously quantized Q3 expert in `vram2_lru` once `transfer_stream` has finished
    /// (or ordered via `stream_wait(compute_stream)`). Prevents duplicates if `vkey` re-entered 4b VRAM.
    #[inline]
    fn commit_q3_demote(&mut self, commit: Option<((u16, u16), usize)>) {
        if let Some((vkey, qsl)) = commit {
            self.unpin_vram2_slot(qsl);
            if !self.vram_lru.contains(&vkey)
                && !self.vram2_lru.as_ref().map_or(false, |v2| v2.contains(&vkey))
            {
                self.put_vram2(vkey, qsl);
            } else {
                self.free_vram2.push(qsl);
            }
        }
    }

    /// Demote a bypassed transient 4-bit expert into the Warm Q3-H32-g128 VRAM tier on `compute_stream`.
    fn try_demote_4b_to_q3(&mut self, vkey: (u16, u16), vslot: usize, vscore: f32, protect: &[(u16, u16)]) -> Result<bool> {
        let ev_comp = self.record_compute_ev()?;
        if let Some(((_, qsl), ev_d2h)) = self.reserve_q3_demote_slot(vkey, vscore, protect, &ev_comp) {
            if let Some(ev) = ev_d2h {
                ev.stream_wait(self.ctx.compute_stream)?;
            }
            self.launch_evict_4b_to_q3(vslot, qsl)?;
            self.unpin_vram2_slot(qsl);
            self.put_vram2(vkey, qsl);
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn acquire_vram_slot_for(
        &mut self,
        key: (u16, u16),
        protect: &[(u16, u16)],
        allow_bypass: bool,
    ) -> Result<(usize, bool, Option<Arc<CudaEvent>>, Option<((u16, u16), usize)>)> {
        if let Some(sl) = self.free_vram.pop() {
            return Ok((sl, false, None, None));
        }

        if self.use_rs_lrfu {
            // Flat L1-cache-resident exact-min scan across all unpinned 4-bit VRAM slots (~0.8 us, ZERO exp()!)
            let mut prot_slots = [0usize; 64];
            let mut n_ps = 0usize;
            for pk in protect {
                if let Some(&sl) = self.vram_lru.peek(pk) {
                    if sl < self.vram_lru_cap && n_ps < 64 {
                        self.slot4_busy[sl] |= 2;
                        prot_slots[n_ps] = sl;
                        n_ps += 1;
                    }
                }
            }
            let mut best_sl = usize::MAX;
            let mut best_sc = f32::INFINITY;
            // Hot 4-bit slab uses fast timescale (tau=24) so new topics enter exact 4-bit VRAM promptly
            // while evicted 4-bit experts get evaluated by Multi-Scale (24+96) for warm 2D8/Q2/RAM retention!
            let inv_f = 1.0f32 / self.lrfu_scale;
            let n_lrfu = self.lrfu_m.len();
            let pin_early = self.pin_early_layers as u16;
            for sl in 0..self.vram_lru_cap {
                if self.slot4_busy[sl] == 0 {
                    let idx = self.slot4_idx[sl] as usize;
                    let mut sc = if idx < n_lrfu {
                        self.lrfu_m[idx] * inv_f * self.lrfu_rd_w[idx]
                    } else {
                        f32::INFINITY
                    };
                    if pin_early > 0 && self.slot4_key[sl].0 < pin_early {
                        sc += 1.0e6;
                    }
                    if sc < best_sc {
                        best_sc = sc;
                        best_sl = sl;
                    }
                }
            }
            for &sl in &prot_slots[..n_ps] {
                self.slot4_busy[sl] &= !2;
            }
            if best_sl == usize::MAX {
                return Err(anyhow!("No evictable 4-bit VRAM slot available"));
            }
            let vkey = self.slot4_key[best_sl];
            let vscore_fast = best_sc;
            let vscore = self.lrfu_score(vkey);

            // Selective Admission (Bypass): if incoming cold miss loses to coldest hot resident (fast timescale),
            // execute transiently in the 32-slot 4-bit bypass ring without evicting ANY hot expert!
            let n_tr4 = self.vram_cap.saturating_sub(self.vram_lru_cap);
            let q3_has_free = self.q3_enabled && !self.free_vram2.is_empty();
            if allow_bypass && n_tr4 > 0 && !q3_has_free {
                let kscore = self.lrfu_fast_score(key);
                if kscore <= vscore_fast {
                    for _ in 0..n_tr4 {
                        let tsl = self.vram_lru_cap + (self.transient4_cursor % n_tr4);
                        self.transient4_cursor = self.transient4_cursor.wrapping_add(1);
                        if (self.slot4_busy[tsl] & 1) == 0 {
                            let ev = self.record_compute_ev()?;
                            return Ok((tsl, true, Some(ev), None));
                        }
                    }
                }
            }

            let vslot = match self.pop_vram4(&vkey) {
                Some(s) => s,
                None => {
                    self.slot4_key[best_sl] = (u16::MAX, u16::MAX);
                    self.slot4_idx[best_sl] = u16::MAX;
                    self.slot4_busy[best_sl] |= 4;
                    best_sl
                }
            };
            self.la_ready_keys.remove(&vkey);
            let ev_comp = self.record_compute_ev()?;
            // Reserve Warm Q3 destination slot for async `transfer_stream` quantization (100% overlapped with compute!)
            let (q3_commit, ev_d2h) = match self.reserve_q3_demote_slot(vkey, vscore, protect, &ev_comp) {
                Some((c, d2h)) => (Some(c), d2h),
                None => (None, None),
            };
            if q3_commit.is_none() {
                self.was_evicted_from_vram.insert(vkey);
                if let Some(ram) = self.ram_lru.as_mut() {
                    ram.promote(&vkey);
                }
            }
            return Ok((vslot, false, Some(ev_d2h.unwrap_or(ev_comp)), q3_commit));
        }

        let mut victim: Option<((u16, u16), u32)> = None;
        let mut checked = 0usize;
        for (k, &sl) in self.vram_lru.iter().rev() {
            if self.pinned_vram.contains(&sl) || protect.contains(k) {
                continue;
            }
            let ch = self.core_hits.get(k).copied().unwrap_or(0) as u32;
            let ac = self.access_counts.get(k).copied().unwrap_or(0) as u32;
            let score = if self.e8p_enabled { (ch << 16) | ac } else { ac };
            if victim.map_or(true, |(_, bc)| score < bc) {
                victim = Some((*k, score));
                if score <= 1 {
                    break;
                }
            }
            checked += 1;
            if checked >= 32 {
                break;
            }
        }
        let (vkey, _) = victim.ok_or_else(|| anyhow!("No evictable 4-bit VRAM slot available"))?;
        let vslot = self.pop_vram4(&vkey).unwrap();
        self.la_ready_keys.remove(&vkey);
        self.was_evicted_from_vram.insert(vkey);
        if let Some(ram) = self.ram_lru.as_mut() {
            ram.promote(&vkey);
        }
        let ev = self.record_compute_ev()?;
        Ok((vslot, false, Some(ev), None))
    }

    fn acquire_vram2_slot(&mut self, protect: &[(u16, u16)]) -> Result<usize> {
        if let Some(sl) = self.free_vram2.pop() {
            return Ok(sl);
        }
        let v2 = self.vram2_lru.as_mut().ok_or_else(|| anyhow!("E8P VRAM slab disabled"))?;
        let mut victim: Option<((u16, u16), u16)> = None;
        let mut checked = 0usize;
        for (k, &sl) in v2.iter().rev() {
            if self.pinned_vram2.contains(&sl) || protect.contains(k) {
                continue;
            }
            let c = self.access_counts.get(k).copied().unwrap_or(0);
            if victim.map_or(true, |(_, bc)| c < bc) {
                victim = Some((*k, c));
                if c <= 1 {
                    break;
                }
            }
            checked += 1;
            if checked >= 32 {
                break;
            }
        }
        let (vkey, _) = victim.ok_or_else(|| anyhow!("No evictable 2-bit E8P VRAM slot available"))?;
        let vslot = self.pop_vram2(&vkey).unwrap();
        self.la_ready_keys.remove(&vkey);
        self.was_evicted_from_vram.insert(vkey);
        if let Some(ram) = self.ram_lru.as_mut() {
            ram.promote(&vkey);
        }
        Ok(vslot)
    }

    fn acquire_transient2_slot(&mut self, protect: &[(u16, u16)]) -> Result<(usize, bool)> {
        let n_tr = self.e8p_vram_cap.saturating_sub(self.e8p_lru_cap);
        if n_tr > 0 {
            for _ in 0..n_tr {
                let sl = self.e8p_lru_cap + (self.transient2_cursor % n_tr);
                self.transient2_cursor = self.transient2_cursor.wrapping_add(1);
                if !self.pinned_vram2.contains(&sl) {
                    return Ok((sl, true));
                }
            }
        }
        Ok((self.acquire_vram2_slot(protect)?, false))
    }

    /// Policy router deciding `(use_e8p, is_transient)` for a cache miss at router rank `min_rank` (0..9).
    #[inline]
    fn decide_e8p_route(&self, key: (u16, u16), min_rank: usize, is_decode: bool) -> (bool, bool) {
        if !self.e8p_enabled || !is_decode {
            return (false, false);
        }
        let seen = self.access_counts.get(&key).copied().unwrap_or(0);
        let has_tr = self.e8p_vram_cap > self.e8p_lru_cap;
        match self.e8p_policy {
            E8pPolicy::Rank => (min_rank >= self.e8p_rank_thresh, false),
            E8pPolicy::TwoHit => (min_rank >= self.e8p_rank_thresh || (min_rank >= 1 && seen == 0), false),
            E8pPolicy::Transient => {
                if has_tr && min_rank >= 7 && seen == 0 {
                    (true, true)
                } else {
                    (min_rank >= self.e8p_rank_thresh, false)
                }
            }
            E8pPolicy::Wild => {
                if has_tr && min_rank >= 7 && seen == 0 {
                    (true, true)
                } else if min_rank >= self.e8p_rank_thresh || (min_rank >= 1 && seen == 0) {
                    (true, false)
                } else {
                    (false, false)
                }
            }
        }
    }

    #[inline]
    fn is_resident_vram(&self, key: &(u16, u16)) -> bool {
        self.vram_lru.contains(key) || self.vram2_lru.as_ref().map_or(false, |v2| v2.contains(key))
    }

    fn enqueue_load(
        &mut self,
        key: (u16, u16),
        protect: &[(u16, u16)],
        from_lookahead: bool,
        is_decode: bool,
        min_rank: usize,
        force_4bit: bool,
        is_upgrade: bool,
    ) -> Result<bool> {
        if self.vram_lru.contains(&key) || self.inflight.contains_key(&key) {
            return Ok(false);
        }
        if !force_4bit && self.vram2_lru.as_ref().map_or(false, |v2| v2.contains(&key)) {
            return Ok(false);
        }
        let high_prio = !from_lookahead;
        if self.use_rs_lrfu && is_decode && !from_lookahead {
            self.lrfu_touch(key, 1.0, true);
        }
        // Enable selective bypass on BOTH decode AND Layer-Major prefill (protects global top-K across all 28 layers!)
        let allow_bypass_4b = self.use_rs_lrfu && !from_lookahead;

        // 1. Check RAM Warm Cache FIRST — if resident in RAM (and matches force_4bit), promote directly!
        let ram_hit_opt = self.ram_lru.as_mut().and_then(|ram| {
            let (is_e8p, is_q3) = ram.peek(&key).map(|e| (e.is_e8p, e.is_q3))?;
            if is_q3 {
                if self.q3_enabled && !force_4bit {
                    // Strictly exclusive: POP out of RAM as it moves back into warm VRAM!
                    let entry = ram.pop(&key)?;
                    Some((false, true, entry.buf, true))
                } else {
                    None
                }
            } else if !is_e8p || (self.e8p_enabled && !force_4bit) {
                ram.get(&key).map(|e| (e.is_e8p, false, Arc::clone(&e.buf), false))
            } else {
                None
            }
        });
        if let Some((ram_is_e8p, ram_is_q3, src_buf, popped_from_ram)) = ram_hit_opt {
            if popped_from_ram {
                self.ram_used_bytes = self.ram_used_bytes.saturating_sub(src_buf.len());
                if let Some(ram) = self.ram_lru.as_ref() {
                    self.stats.ram_used = ram.len();
                }
            }
            let (vslot, is_transient, ev_bw, q3_commit) = if ram_is_q3 {
                let (s, ev) = self.acquire_vram2_slot_for_q3_revive(protect, from_lookahead)?;
                self.pin_vram2(s);
                (s, false, ev, None)
            } else if ram_is_e8p {
                let s = self.acquire_vram2_slot(protect)?;
                self.pin_vram2(s);
                (s, false, None, None)
            } else {
                let (s, tr, ev, q3c) = self.acquire_vram_slot_for(key, protect, allow_bypass_4b)?;
                self.pin_vram4(s);
                (s, tr, ev, q3c)
            };
            let sidx = self.acquire_staging()?;
            let sptr = self.staging_bufs[sidx].ptr as usize;
            let clen = src_buf.len();
            let cnt = self.access_counts.entry(key).or_insert(0);
            *cnt = cnt.saturating_add(1);
            self.ram_promote_tx
                .as_ref()
                .unwrap()
                .send(RamPromoteJob {
                    key,
                    vram_slot: vslot,
                    staging_ptr: sptr,
                    src_buf,
                    high_prio,
                    is_e8p: ram_is_e8p,
                    is_q3_revive: ram_is_q3,
                    ev_before_write: ev_bw,
                    q3_demote: q3_commit.map(|(_, qsl)| (vslot, qsl)),
                })
                .map_err(|_| anyhow!("RAM promote thread stopped"))?;
            self.inflight.insert(
                key,
                InFlight {
                    key,
                    vram_slot: vslot,
                    staging_idx: sidx,
                    comp_len: clen,
                    from_ram: true,
                    from_lookahead,
                    save_to_ram: false,
                    is_e8p: ram_is_e8p || ram_is_q3,
                    is_transient,
                    is_upgrade,
                    gpu_kicked: false,
                    event: None,
                    q3_demote_commit: q3_commit,
                },
            );
            return Ok(true);
        }

        // 2. NVMe miss: choose 4-bit MXFP4 vs 2-bit E8P-512 (+ optional zero-pollution transient ring!)
        let (use_e8p, want_transient) = if force_4bit || self.q3_enabled {
            (false, false)
        } else {
            self.decide_e8p_route(key, min_rank, is_decode)
        };
        let (vslot, is_transient, ev_bw, q3_commit) = if use_e8p {
            if want_transient && !from_lookahead {
                let (s, tr) = self.acquire_transient2_slot(protect)?;
                self.pin_vram2(s);
                (s, tr, None, None)
            } else {
                let s = self.acquire_vram2_slot(protect)?;
                self.pin_vram2(s);
                (s, false, None, None)
            }
        } else {
            let (s, tr, ev, q3c) = self.acquire_vram_slot_for(key, protect, allow_bypass_4b)?;
            self.pin_vram4(s);
            (s, tr, ev, q3c)
        };
        let sidx = self.acquire_staging()?;
        let sptr = self.staging_bufs[sidx].ptr as usize;

        let cnt = {
            let e = self.access_counts.entry(key).or_insert(0);
            *e = e.saturating_add(1);
            *e
        };
        let is_spillover = self.was_evicted_from_vram.contains(&key);
        let key_sc = self.ram_key_score(key);
        // When Q3/2D8/Q2 warm tier is active, RAM operates as a 100% STRICTLY EXCLUSIVE Full-Duplex D2H
        // warm victim cache (zero inclusive MX4A duplicates with VRAM!).
        let ram_can_admit = if self.q3_enabled || (is_transient && use_e8p) {
            false
        } else if let Some(ram) = self.ram_lru.as_ref() {
            if let Some(existing) = ram.peek(&key) {
                // Allow upgrading a 2-bit RAM entry to 4-bit MX4A when promoted!
                existing.is_e8p && !use_e8p
            } else if self.ram_used_bytes < self.ram_budget_bytes {
                is_decode || is_spillover
            } else if is_spillover || cnt >= 2 || is_transient {
                self.pick_ram_victim().map_or(true, |(_, vc)| key_sc >= vc)
            } else {
                false
            }
        } else {
            false
        };
        let save_to_ram = ram_can_admit && self.free_staging.len() >= 6;

        let (off, alen, clen, eff_len) = if use_e8p {
            let e8p_meta = self.pack.e8p.as_ref().ok_or_else(|| anyhow!("Missing E8P pack"))?;
            let off = e8p_meta
                .record_offset(key.0, key.1)
                .ok_or_else(|| anyhow!("Expert {:?} not in E8P pack", key))?;
            (off, E8P_RECORD_BYTES, E8P_RECORD_BYTES, E8P_PAYLOAD_BYTES)
        } else {
            let (off, alen, clen) = *self
                .pack
                .expert_index
                .get(&key)
                .ok_or_else(|| anyhow!("Expert {:?} not in manifest", key))?;
            let eff = if self.is_ans_gpu { clen } else { EXPERT_UNPACKED_BYTES };
            (off, alen, clen, eff)
        };

        let job = IoJob {
            key,
            offset: off,
            aligned_len: alen,
            comp_len: clen,
            vram_slot: vslot,
            staging_ptr: sptr,
            high_prio,
            is_e8p: use_e8p,
            ev_before_write: ev_bw,
            q3_demote: q3_commit.map(|(_, qsl)| (vslot, qsl)),
        };
        let tx = if high_prio {
            self.demand_tx.as_ref().unwrap()
        } else {
            self.prefetch_tx.as_ref().unwrap()
        };
        tx.send(job).map_err(|_| anyhow!("I/O worker thread pool stopped"))?;

        self.inflight.insert(
            key,
            InFlight {
                key,
                vram_slot: vslot,
                staging_idx: sidx,
                comp_len: eff_len,
                from_ram: false,
                from_lookahead,
                save_to_ram,
                is_e8p: use_e8p,
                is_transient,
                is_upgrade,
                gpu_kicked: false,
                event: None,
                q3_demote_commit: q3_commit,
            },
        );
        Ok(true)
    }

    /// Select top-10 (or Grand Canonical dynamic-k <= 10) experts with Clamped PSR,
    /// Per-Layer Jaccard PI Dampener + 3 Structural Guardrails, and optional Grand Canonical
    /// alpha-statistics dynamic-k truncation!
    ///
    /// Dropped tail experts (under Grand Canonical routing) are returned with `sigs[k] == 0.0`
    /// so callers skip both NVMe/RAM fetches and GPU launches for dropped experts.
    pub fn select_experts_with_psr(
        &mut self,
        layer_idx: u16,
        ids32: &[i32; 32],
        sel32: &[f32; 32],
        sig32: &[f32; 32],
        is_decode: bool,
        batch_chosen: Option<&[u64; 8]>,
        mtp_margin: Option<f32>,
    ) -> ([u16; 10], [f32; 10]) {
        let mut chosen = [0u16; 10];
        let mut sigs = [0.0f32; 10];

        // Router-Shadow Top-16 Refresh (ranks 10..15): refresh RS-LRFU score for borderline warm experts
        // using free router logits already computed by the gate (zero extra loads or GPU work!).
        if self.use_rs_lrfu && is_decode {
            for j in 10..16 {
                let eid = ids32[j] as u16;
                self.lrfu_touch((layer_idx, eid), 0.25, false);
            }
        }

        let li = if (layer_idx as usize) < 72 {
            self.layer_to_dense[layer_idx as usize] as usize
        } else {
            28
        };
        // Deep Regime II layers (L45-L66, li >= 18) have ~100-175 hot experts vs ~460 in early layers,
        // so their normal non-looping consecutive-token Jaccard overlap is higher (~0.40-0.48 vs ~0.25).
        let j0_layer = if li >= 18 { 0.50f32 } else { LayerPiDampener::J0 };
        let alpha_t = if is_decode && self.pi_dampener_enabled && li < self.pi_layers.len() {
            self.pi_layers[li].step_and_alpha(ids32, j0_layer)
        } else {
            1.0f32
        };

        let pi_exact_escape = is_decode
            && self.pi_dampener_enabled
            && alpha_t < LayerPiDampener::ALPHA_FETCH;
        let pi_drop_only = is_decode
            && self.pi_dampener_enabled
            && alpha_t >= LayerPiDampener::ALPHA_FETCH
            && alpha_t < LayerPiDampener::ALPHA_DROP;

        if pi_exact_escape {
            self.stats.pi_exact_escapes += 1;
        } else if pi_drop_only {
            self.stats.pi_drop_modes += 1;
        }

        let mut sub_mass_this_step = 0.0f32;
        let mut subs_used = [0u16; 6];
        let mut n_subs_used = 0usize;

        if !is_decode
            || !self.psr_enabled
            || self.psr_suppressed
            || self.psr_protect_k >= 10
            || pi_exact_escape
            || pi_drop_only
        {
            for i in 0..10 {
                chosen[i] = ids32[i] as u16;
                sigs[i] = sig32[i];
            }
        } else {
            // Clamped PSR: NEVER relax `psr_protect_k` below configured core count!
            // Scale substitution delta smoothly by PI dampener `alpha_t`.
            let base_delta = if let Some(margin) = mtp_margin {
                let c_t = (margin / 5.30f32).clamp(0.0, 1.0).powf(1.5);
                self.psr_delta_min + (self.psr_delta_max - self.psr_delta_min) * c_t
            } else {
                self.psr_delta
            };
            let eff_delta = base_delta * alpha_t;
            let pk = self.psr_protect_k;

            for i in 0..pk {
                chosen[i] = ids32[i] as u16;
                sigs[i] = sig32[i];
            }
            let mut rem: [(f32, u16, f32); 32] = [(0.0, 0, 0.0); 32];
            let rem_n = 32 - pk;
            for j in 0..rem_n {
                let idx = pk + j;
                let eid = ids32[idx] as u16;
                let key = (layer_idx, eid);
                let is_non_orig_sub = idx >= 10;
                // Guardrail B: per-expert substitution refractory check!
                let eligible = if is_non_orig_sub && self.pi_dampener_enabled && li < self.pi_layers.len() {
                    self.pi_layers[li].eligible_substitute(eid)
                } else {
                    true
                };
                let bonus = if !eligible {
                    0.0
                } else {
                    let in_batch = batch_chosen.map_or(false, |bs| {
                        let e = eid as usize;
                        e < 512 && ((bs[e >> 6] >> (e & 63)) & 1) != 0
                    });
                    if in_batch || self.vram_lru.contains(&key) {
                        eff_delta
                    } else if self.vram2_lru.as_ref().map_or(false, |v2| v2.contains(&key)) {
                        eff_delta * self.e8p_psr_scale
                    } else if let Some(inf) = self.inflight.get(&key) {
                        if inf.is_e8p {
                            eff_delta * self.e8p_psr_scale
                        } else {
                            eff_delta
                        }
                    } else if let Some(re) = self.ram_lru.as_ref().and_then(|r| r.peek(&key)) {
                        if re.is_e8p || re.is_q3 {
                            eff_delta * 0.80 * self.e8p_psr_scale
                        } else {
                            eff_delta * 0.80
                        }
                    } else {
                        0.0
                    }
                };
                rem[j] = (sel32[idx] + bonus, eid, sig32[idx]);
            }
            rem[..rem_n].sort_by(|a, b| b.0.total_cmp(&a.0));
            let orig_sig_sum: f32 = sig32[..10].iter().sum::<f32>().max(1e-8);
            for j in 0..(10 - pk) {
                chosen[pk + j] = rem[j].1;
                sigs[pk + j] = rem[j].2;
            }
            let mut subs = 0u64;
            for k in pk..10 {
                let c = chosen[k];
                if !ids32[..10].iter().any(|&orig| orig as u16 == c) {
                    subs += 1;
                    sub_mass_this_step += sigs[k] / orig_sig_sum;
                    if n_subs_used < 6 {
                        subs_used[n_subs_used] = c;
                        n_subs_used += 1;
                    }
                }
            }
            self.stats.psr_subs += subs;
        }

        let sum_all: f32 = sigs.iter().sum::<f32>() + 1e-20;

        // Optional pure-4b extreme early-layer bullying sweep (`NEMOCHONK_BULLY_EARLY_SPEC="max_ord:cap_k"`).
        static BULLY_EARLY: std::sync::OnceLock<Option<(usize, usize)>> = std::sync::OnceLock::new();
        let bully_spec = *BULLY_EARLY.get_or_init(|| {
            let s = std::env::var("NEMOCHONK_BULLY_EARLY_SPEC").ok()?;
            let mut it = s.split(':');
            let max_ord = it.next()?.parse::<usize>().ok()?;
            let cap_k = it.next()?.parse::<usize>().ok()?;
            Some((max_ord, cap_k.clamp(1, 10)))
        });

        // Offline empirical sensitivity probe: drop lowest 2 experts in `probe_layer` ONLY (exact k=10 elsewhere).
        let mut kept_sum = sum_all;
        if let Some((max_ord, cap_k)) = bully_spec {
            if is_decode && li < max_ord && cap_k < 10 {
                let mut order = [0usize; 10];
                for i in 0..10 {
                    order[i] = i;
                }
                order.sort_by(|&a, &b| sigs[b].total_cmp(&sigs[a]));
                kept_sum = 0.0;
                for (rank_i, &idx) in order.iter().enumerate() {
                    if rank_i < cap_k {
                        kept_sum += sigs[idx];
                    } else {
                        sigs[idx] = 0.0;
                    }
                }
            }
        } else if let Some(probe_l) = self.gc_probe_drop_layer {
            if is_decode && li == probe_l {
                let mut order = [0usize; 10];
                for i in 0..10 {
                    order[i] = i;
                }
                order.sort_by(|&a, &b| sigs[b].total_cmp(&sigs[a]));
                kept_sum = 0.0;
                for (rank_i, &idx) in order.iter().enumerate() {
                    if rank_i < 8 {
                        kept_sum += sigs[idx];
                    } else {
                        sigs[idx] = 0.0;
                    }
                }
            }
        } else if is_decode && self.gc_routing && !self.psr_suppressed && !pi_exact_escape {
            // Dynamic-k Truncation (post-Top-10): Alpha-Statistics | Anderson IPR | Spherical S^767 Water-Filling + Online Barostat!
            // Bypassed during LoopGuard (`psr_suppressed`) or PI Guardrail C (`pi_exact_escape`) so attractors break cleanly!
            let mut order = [0usize; 10];
            for i in 0..10 {
                order[i] = i;
            }
            order.sort_by(|&a, &b| sigs[b].total_cmp(&sigs[a]));

            // Compute zero-transcendental Anderson Localization IPR: k_IPR(x) = 1 / sum_i p_i^2
            let mut sum_p2 = 0.0f32;
            for i in 0..10 {
                let p = (sigs[i] / sum_all).max(0.0);
                sum_p2 += p * p;
            }
            let k_ipr = (1.0f32 / sum_p2.max(1e-12)).clamp(1.0, 10.0);
            let w_l = if li < 28 { self.gc_layer_w[li] } else { 1.0 };

            let mut dropped = 0u64;
            let mut dropped_mass = 0.0f32;
            kept_sum = 0.0f32;

            match self.gc_mode {
                GcMode::Alpha => {
                    let s_max = (sigs[order[0]] / sum_all).max(1e-8);
                    let s0 = s_max * 1.08;
                    let beta = self.gc_beta.clamp(0.25, 4.0);
                    let alpha = self.gc_alpha.clamp(-0.98, 1.0);
                    let s0_b = s0.powf(beta);
                    let occ_max = {
                        let sb = s_max.powf(beta);
                        sb / (s0_b + alpha * sb).max(1e-12)
                    };
                    let baro_mult = if self.gc_target_k > 0.0 {
                        self.baro_log_lambda.exp()
                    } else {
                        1.0
                    };
                    let (min_k, gamma_l) = if li < 5 {
                        (8usize, self.gc_gamma * 0.45 * baro_mult)
                    } else if li < 16 {
                        (6usize, self.gc_gamma * 0.85 * baro_mult)
                    } else {
                        (4usize, self.gc_gamma * 1.10 * baro_mult)
                    };
                    for (rank_i, &idx) in order.iter().enumerate() {
                        let s_i = (sigs[idx] / sum_all).max(0.0);
                        let keep = if rank_i < min_k {
                            true
                        } else {
                            let sb = s_i.powf(beta);
                            let occ = sb / (s0_b + alpha * sb).max(1e-12);
                            let rel_occ = occ / occ_max.max(1e-12);
                            rel_occ >= gamma_l
                        };
                        if keep {
                            kept_sum += sigs[idx];
                        } else {
                            dropped_mass += s_i;
                            sigs[idx] = 0.0;
                            dropped += 1;
                        }
                    }
                }
                GcMode::Ipr => {
                    // Method 2: Pure Anderson Localization IPR (zero transcendentals per expert!)
                    let c_base = if self.gc_target_k > 0.0 {
                        self.gc_ipr_c * (-self.baro_log_lambda).exp()
                    } else {
                        self.gc_ipr_c
                    };
                    let c_l = c_base * w_l.powf(0.25);
                    let k_keep = (c_l * k_ipr).ceil().clamp(4.0, 10.0) as usize;
                    for (rank_i, &idx) in order.iter().enumerate() {
                        let s_i = (sigs[idx] / sum_all).max(0.0);
                        if rank_i < k_keep {
                            kept_sum += sigs[idx];
                        } else {
                            dropped_mass += s_i;
                            sigs[idx] = 0.0;
                            dropped += 1;
                        }
                    }
                }
                GcMode::Waterfill => {
                    // Method 1 + 2 Unified on S^767: Spherical Rate-Distortion Water-Filling + IPR Floor!
                    // Angular variance on S^767 from dropping expert i: Delta_theta^2(i) = p_i^2 / sum(p_j^2) = p_i^2 * k_IPR.
                    // Drop expert i iff w_L * p_i^2 * k_IPR < lambda_t AND rank_i >= k_floor(IPR).
                    let eff_lambda = if self.gc_target_k > 0.0 {
                        self.baro_log_lambda.exp()
                    } else {
                        self.gc_lambda
                    };
                    let k_floor = if self.gc_ipr_c > 0.0 {
                        (self.gc_ipr_c * k_ipr).ceil().clamp(4.0, 10.0) as usize
                    } else {
                        4usize
                    };
                    for (rank_i, &idx) in order.iter().enumerate() {
                        let s_i = (sigs[idx] / sum_all).max(0.0);
                        let score = w_l * s_i * s_i * k_ipr;
                        if rank_i < k_floor || score >= eff_lambda {
                            kept_sum += sigs[idx];
                        } else {
                            dropped_mass += s_i;
                            sigs[idx] = 0.0;
                            dropped += 1;
                        }
                    }
                }
            }

            // Rate-Distortion Split-Objective RS-LRFU-Q (4-bit Hot-Slab Quantization Priority):
            // Updates per-expert EMA of (p_i^2 * k_IPR / 0.10)^beta * w_L^gamma so the 4-bit hot slab
            // preferentially protects high-weight core + sensitive deep experts without hurting warm hit rate!
            static RD_PARAMS: std::sync::OnceLock<(f32, f32)> = std::sync::OnceLock::new();
            let (rd_beta, rd_gamma) = *RD_PARAMS.get_or_init(|| {
                let b = std::env::var("NEMOCHONK_RD_BETA")
                    .ok()
                    .and_then(|s| s.parse::<f32>().ok())
                    .unwrap_or(0.5);
                let g = std::env::var("NEMOCHONK_RD_GAMMA")
                    .ok()
                    .and_then(|s| s.parse::<f32>().ok())
                    .unwrap_or(1.0);
                (b, g)
            });
            if self.use_rs_lrfu && (rd_beta != 0.0 || rd_gamma != 0.0) {
                let wl_g = w_l.max(0.25).powf(rd_gamma);
                for &idx in &order {
                    if sigs[idx] <= 0.0 {
                        continue;
                    }
                    let s_i = (sigs[idx] / sum_all).max(1e-4);
                    let p2_rel = (s_i * s_i * k_ipr / 0.10f32).clamp(0.05, 10.0);
                    let target = (p2_rel.powf(rd_beta) * wl_g).clamp(0.15, 6.0);
                    let lidx = self.lrfu_idx((layer_idx, chosen[idx]));
                    self.lrfu_rd_w[lidx] = 0.75 * self.lrfu_rd_w[lidx] + 0.25 * target;
                }
            }

            // Grand Canonical Two-Chemical-Potential Law (with PI Loop-Dampener Coupling alpha_L(t)):
            //   - Fast/resident hit:  drop iff w_L * p_i^2 * k_IPR < lambda_t
            //   - Cold NVMe miss:     drop iff rank >= k_core(L) && w_L * p_i^2 * k_IPR < lambda_t + mu_nvme * alpha_t
            //   When NEMOCHONK_GC_MU_NVME > 0, uses the continuous two-chemical-potential rule across all 28 layers
            //   and feeds dropped miss mass into `pi_layers[li]` so repetition loops smoothly shut off miss-dropping!
            //   Otherwise falls back to the verified cache-aware early tail-miss drop (`li < 8, rank >= 6`).
            static GC_MU_CFG: std::sync::OnceLock<(f32, usize, usize)> = std::sync::OnceLock::new();
            let (mu_nvme, kcore_early, kcore_deep) = *GC_MU_CFG.get_or_init(|| {
                let mu = std::env::var("NEMOCHONK_GC_MU_NVME")
                    .ok()
                    .and_then(|s| s.parse::<f32>().ok())
                    .unwrap_or(0.12);
                let ke = std::env::var("NEMOCHONK_GC_KCORE_EARLY")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(4);
                let kd = std::env::var("NEMOCHONK_GC_KCORE_DEEP")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(6);
                (mu, ke.clamp(2, 10), kd.clamp(4, 10))
            });
            static EARLY_MISS_K: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let early_miss_k = *EARLY_MISS_K.get_or_init(|| {
                std::env::var("NEMOCHONK_EARLY_MISS_DROP_K")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(6)
            });

            if mu_nvme > 0.0 {
                let eff_lambda = if self.gc_target_k > 0.0 {
                    self.baro_log_lambda.exp()
                } else {
                    self.gc_lambda
                };
                // Smoothly throttle NVMe chemical potential by per-layer Jaccard PI Dampener alpha_t!
                let miss_thresh = eff_lambda + mu_nvme * alpha_t;
                let k_core = if li < 8 { kcore_early } else { kcore_deep };
                let mut miss_dropped_mass = 0.0f32;
                for (rank_i, &idx) in order.iter().enumerate() {
                    if rank_i < k_core || sigs[idx] <= 0.0 {
                        continue;
                    }
                    let s_i = (sigs[idx] / sum_all).max(0.0);
                    let score = w_l * s_i * s_i * k_ipr;
                    if score >= miss_thresh {
                        continue;
                    }
                    let eid = chosen[idx];
                    let key = (layer_idx, eid);
                    let in_batch = batch_chosen.map_or(false, |bc| {
                        let e = eid as usize;
                        (bc[e >> 6] & (1u64 << (e & 63))) != 0
                    });
                    let is_fast = in_batch
                        || self.is_resident_vram(&key)
                        || self.inflight.contains_key(&key)
                        || self.ram_lru.as_ref().map_or(false, |r| r.contains(&key));
                    if !is_fast {
                        kept_sum = (kept_sum - sigs[idx]).max(1e-12);
                        dropped_mass += s_i;
                        miss_dropped_mass += s_i;
                        sigs[idx] = 0.0;
                        dropped += 1;
                    }
                }
                // Only feed miss-drop debt into the PI integrator when actual routing repetition
                // (`j_ema > j0_layer`) is elevated! Unconditionally adding 0.50 * miss_dropped_mass
                // on normal non-looping turns pumped `debt` via 16.7x EMA gain past 0.76, driving
                // `alpha_t < 0.15` (`pi_exact_escape`) and killing BOTH PSR and dynamic-k on long turns!
                if miss_dropped_mass > 0.0 && li < self.pi_layers.len() && self.pi_layers[li].j_ema > j0_layer {
                    sub_mass_this_step += miss_dropped_mass * 0.25;
                }
            } else if li < 8 && early_miss_k < 10 {
                for (rank_i, &idx) in order.iter().enumerate() {
                    if rank_i < early_miss_k || sigs[idx] <= 0.0 {
                        continue;
                    }
                    let eid = chosen[idx];
                    let key = (layer_idx, eid);
                    let in_batch = batch_chosen.map_or(false, |bc| {
                        let e = eid as usize;
                        (bc[e >> 6] & (1u64 << (e & 63))) != 0
                    });
                    let is_fast = in_batch
                        || self.is_resident_vram(&key)
                        || self.inflight.contains_key(&key)
                        || self.ram_lru.as_ref().map_or(false, |r| r.contains(&key));
                    if !is_fast {
                        let s_i = (sigs[idx] / sum_all).max(0.0);
                        kept_sum = (kept_sum - sigs[idx]).max(1e-12);
                        dropped_mass += s_i;
                        sigs[idx] = 0.0;
                        dropped += 1;
                    }
                }
            }

            // Guardrail A: light debt for dropped mass ONLY when routing repetition is still elevated,
            // preventing a self-sustaining `pi_drop_only` latch (`debt -> 0.50 -> alpha = 0.287 < 0.35`)
            // after a transient boilerplate/table spike!
            if pi_drop_only
                && dropped_mass > 0.0
                && li < self.pi_layers.len()
                && self.pi_layers[li].j_ema > j0_layer
            {
                sub_mass_this_step += dropped_mass * 0.25;
            }
            let kept_count = 10u64.saturating_sub(dropped);
            self.stats.gc_dropped_experts += dropped;
            self.stats.gc_layer_evals += 1;
            if li < 28 {
                self.stats.gc_layer_active[li] += kept_count;
                self.stats.gc_layer_calls[li] += 1;
            }

            // Method 3: Grand Canonical Online Dual-Ascent Barostat (1 update per full 28-layer token!)
            // Mandatory Guardrail: FREEZE whenever Jaccard PI Dampener detects elevated loop risk (alpha < 0.5)!
            if self.gc_target_k > 0.0 {
                self.baro_tok_k_sum += kept_count as f32;
                self.baro_tok_layers += 1;
                if self.baro_tok_layers >= 28 {
                    let k_tok = self.baro_tok_k_sum / (self.baro_tok_layers as f32);
                    let pi_busy = self.psr_suppressed
                        || (self.pi_dampener_enabled && self.mean_pi_alpha() < 0.5);
                    if !pi_busy {
                        let err = k_tok - self.gc_target_k;
                        self.baro_log_lambda = (self.baro_log_lambda + self.gc_barostat_eta * err)
                            .clamp(-7.0, 0.5);
                    } else {
                        self.stats.baro_frozen += 1;
                    }
                    self.stats.baro_final_lambda = self.baro_log_lambda.exp();
                    self.baro_tok_k_sum = 0.0;
                    self.baro_tok_layers = 0;
                }
            }
        }

        // Commit PI dampener debt & sliding refractory window
        if is_decode && self.pi_dampener_enabled && li < self.pi_layers.len() {
            self.pi_layers[li].commit(sub_mass_this_step, &subs_used, n_subs_used, j0_layer);
        }

        let kept_ratio = (kept_sum / sum_all).clamp(1e-4, 1.0);
        let renorm_scale = if (self.gc_routing || self.gc_probe_drop_layer.is_some()) && kept_sum < sum_all {
            (3.16f32 / sum_all) / kept_ratio.powf(self.gc_renorm_exp.clamp(0.0, 1.0))
        } else {
            3.16f32 / sum_all
        };
        for w in &mut sigs {
            *w *= renorm_scale;
        }
        (chosen, sigs)
    }

    /// Launch async NVMe/RAM fetches for current layer BEFORE GDP/MQA mixer runs (single-token decode: 4-bit)!
    pub fn start_fetch_async(&mut self, layer_idx: u16, eids: &[u16]) -> Result<()> {
        self.poll_io_completions()?;
        let mut protect_buf = [(0u16, 0u16); 64];
        let n_prot = eids.len().min(64);
        for i in 0..n_prot {
            protect_buf[i] = (layer_idx, eids[i]);
        }
        let protect = &protect_buf[..n_prot];
        for &eid in eids {
            let key = (layer_idx, eid);
            if self.vram_lru.contains(&key) || self.inflight.contains_key(&key) {
                continue;
            }
            if self.free_staging.len() < 4 {
                break;
            }
            self.enqueue_load(key, protect, false, true, 0, true, false)?;
        }
        Ok(())
    }

    /// Launch rank-aware async NVMe/RAM fetches for verify batch (4-bit MXFP4 vs 2-bit E8P-512)
    /// AND trigger zero-stall background 2-bit -> 4-bit upgrades when a 2-bit expert proves important!
    pub fn start_fetch_async_ranked(
        &mut self,
        layer_idx: u16,
        eids: &[u16],
        min_ranks: &[u8],
        skip_cpu_ram: bool,
    ) -> Result<()> {
        self.poll_io_completions()?;
        let mut protect_buf = [(0u16, 0u16); 64];
        let n_prot = eids.len().min(64);
        for i in 0..n_prot {
            protect_buf[i] = (layer_idx, eids[i]);
        }
        let protect = &protect_buf[..n_prot];
        let bypass_ram_q3 = skip_cpu_ram && self.q3_enabled;

        // Pass 1 (HIGH PRIO): fire all actual demand misses first so upgrades never delay misses!
        let mut n_demand_enq = 0usize;
        for (&eid, &mr) in eids.iter().zip(min_ranks.iter()) {
            let key = (layer_idx, eid);
            if (mr as usize) < self.e8p_rank_thresh {
                let e = self.core_hits.entry(key).or_insert(0);
                *e = e.saturating_add(1);
            }
            if self.is_resident_vram(&key) || self.inflight.contains_key(&key) {
                continue;
            }
            if bypass_ram_q3
                && self
                    .ram_lru
                    .as_ref()
                    .and_then(|r| r.peek(&key))
                    .map_or(false, |e| e.is_q3)
            {
                continue;
            }
            if self.free_staging.len() < 4 {
                break;
            }
            if self.enqueue_load(key, protect, false, true, mr as usize, false, false)? {
                n_demand_enq += 1;
            }
        }

        // Pass 2 (ZERO-THRASH FREQUENCY-GATED 2-bit -> 4-bit UPGRADE):
        // Only fires when the current layer has <= 1 demand miss and NVMe queue is quiet (inflight <= 4),
        // upgrades AT MOST 1 expert per layer, and ONLY if its core_hits strictly beats the coldest 4-bit
        // VRAM victim by >= 2 (mathematically prevents 4b <-> 2b ping-pong thrashing!).
        if self.e8p_enabled
            && self.e8p_promote_hits > 0
            && n_demand_enq <= 1
            && self.free_staging.len() >= 18
            && self.inflight.len() <= 4
        {
            // Find coldest victim's core_hits in vram_lru (0 if vram_lru still has free slots!)
            let min_victim_ch: u16 = if !self.free_vram.is_empty() {
                0
            } else {
                let mut best_c = u16::MAX;
                let mut checked = 0usize;
                for (k, &sl) in self.vram_lru.iter().rev() {
                    if self.pinned_vram.contains(&sl) || protect.contains(k) {
                        continue;
                    }
                    let c = self.core_hits.get(k).copied().unwrap_or(0);
                    if c < best_c {
                        best_c = c;
                        if c == 0 {
                            break;
                        }
                    }
                    checked += 1;
                    if checked >= 32 {
                        break;
                    }
                }
                best_c
            };

            let mut best_cand: Option<((u16, u16), u16)> = None;
            for (&eid, &mr) in eids.iter().zip(min_ranks.iter()) {
                if (mr as usize) >= self.e8p_rank_thresh {
                    continue;
                }
                let key = (layer_idx, eid);
                if self.vram_lru.contains(&key) || self.inflight.contains_key(&key) {
                    continue;
                }
                if self.vram2_lru.as_ref().map_or(false, |v2| v2.contains(&key)) {
                    let ch = self.core_hits.get(&key).copied().unwrap_or(0);
                    if ch >= self.e8p_promote_hits && ch >= min_victim_ch.saturating_add(2) {
                        if best_cand.map_or(true, |(_, bc)| ch > bc) {
                            best_cand = Some((key, ch));
                        }
                    }
                }
            }
            if let Some((key, _)) = best_cand {
                self.enqueue_load(key, protect, true, true, 0, true, true)?;
            }
        }
        Ok(())
    }

    /// Surgical Grand-Canonical Fermi-Dirac Lookahead Prefetch for L+1 / L+2!
    pub fn prefetch_lookahead(
        &mut self,
        target_layer: u16,
        ids16: &[i32; 16],
        sel16: &[f32; 16],
        protect: &[(u16, u16)],
        p_thresh: f32,
        max_enqueue: usize,
        rank_cap: usize,
        record_stats: bool,
        allow_ram: bool,
    ) -> Result<()> {
        self.poll_io_completions()?;
        if self.free_staging.len() < 12 || self.inflight.len() >= 16 || max_enqueue == 0 {
            return Ok(());
        }
        let base_limit = if self.psr_enabled {
            self.psr_protect_k.clamp(1, 10)
        } else {
            10
        };
        let rank_limit = base_limit.min(rank_cap.clamp(1, 10));
        let probs = fermi_dirac_probs(sel16, 10.0, 0.05);
        let mut enqueued = 0usize;
        for i in 0..rank_limit {
            if enqueued >= max_enqueue || self.free_staging.len() < 12 || self.inflight.len() >= 16 {
                break;
            }
            if probs[i] < p_thresh {
                break;
            }
            let eid = ids16[i] as u16;
            let key = (target_layer, eid);
            if self.is_resident_vram(&key)
                || self.inflight.contains_key(&key)
                || (!allow_ram && self.ram_lru.as_ref().map_or(false, |r| r.contains(&key)))
            {
                continue;
            }
            if self.enqueue_load(key, protect, true, true, i, false, false)? {
                enqueued += 1;
                if record_stats {
                    self.stats.la_submitted += 1;
                }
            }
        }
        Ok(())
    }

    /// Ensure all requested experts for layer_idx are in 4-bit MXFP4 VRAM (used by prefill & M=1 decode).
    pub fn fetch_experts(&mut self, layer_idx: u16, eids: &[u16], record_stats: bool) -> Result<Vec<i32>> {
        let t0 = Instant::now();
        self.poll_io_completions()?;

        let protect: Vec<(u16, u16)> = eids.iter().map(|&e| (layer_idx, e)).collect();
        let mut slots = vec![0i32; eids.len()];
        let mut pending_keys: Vec<(usize, (u16, u16))> = Vec::new();

        for (pos, &eid) in eids.iter().enumerate() {
            let key = (layer_idx, eid);
            if record_stats {
                self.stats.total_calls += 1;
            }
            if let Some(&vsl) = self.vram_lru.get(&key) {
                self.pin_vram4(vsl);
                slots[pos] = vsl as i32;
                if record_stats {
                    let cnt = self.access_counts.entry(key).or_insert(0);
                    *cnt = cnt.saturating_add(1);
                    if let Some((from_ram, _)) = self.la_ready_keys.remove(&key) {
                        self.stats.la_hits += 1;
                        if from_ram {
                            self.stats.ram_hits += 1;
                            self.stats.la_ram_hits += 1;
                        } else {
                            self.stats.nvme_misses += 1;
                            self.stats.la_nvme_hid += 1;
                        }
                    } else {
                        self.stats.vram_hits += 1;
                    }
                }
                continue;
            }
            // If an E8P lookahead was inflight for this key, wait/drain it before forcing 4-bit
            if let Some(entry) = self.inflight.get_mut(&key) {
                if !entry.is_e8p {
                    if record_stats && entry.from_lookahead {
                        self.stats.la_hits += 1;
                        entry.from_lookahead = false;
                    }
                    pending_keys.push((pos, key));
                    continue;
                }
            }
            // Drain any conflicting 2-bit inflight for this key first (check gpu_kicked so we never block on an already-consumed event!)
            while self.inflight.get(&key).map_or(false, |e| e.is_e8p) {
                if self.inflight.get(&key).map_or(false, |e| e.gpu_kicked) {
                    if let Some(entry) = self.inflight.remove(&key) {
                        if let Some(ev) = entry.event {
                            ev.synchronize()?;
                        }
                        self.unpin_vram2_slot(entry.vram_slot);
                        if !entry.is_transient {
                            self.put_vram2(entry.key, entry.vram_slot);
                        }
                        self.free_staging.push(entry.staging_idx);
                    }
                    break;
                }
                let kicked = self.h2d_kicked_rx.recv().map_err(|_| anyhow!("H2D dispatcher closed"))?;
                if !kicked.ok {
                    return Err(anyhow!("NVMe/H2D/nvCOMP failed for {:?}", kicked.key));
                }
                if let Some(entry) = self.inflight.get_mut(&kicked.key) {
                    entry.gpu_kicked = true;
                    entry.event = kicked.event;
                }
            }
            self.enqueue_load(key, &protect, false, record_stats, 0, true, false)?;
            pending_keys.push((pos, key));
        }

        while pending_keys
            .iter()
            .any(|(_, k)| self.inflight.get(k).map_or(false, |e| !e.gpu_kicked))
        {
            self.reap_async_queues();
            let kicked = self.h2d_kicked_rx.recv().map_err(|_| anyhow!("H2D dispatcher closed"))?;
            if !kicked.ok {
                return Err(anyhow!("NVMe/H2D/nvCOMP failed for {:?}", kicked.key));
            }
            if let Some(entry) = self.inflight.get_mut(&kicked.key) {
                entry.gpu_kicked = true;
                entry.event = kicked.event;
            }
        }

        if !pending_keys.is_empty() {
            let mut waited_ptrs: Vec<usize> = Vec::with_capacity(pending_keys.len());
            for (pos, key) in pending_keys {
                if let Some(entry) = self.inflight.remove(&key) {
                    if record_stats {
                        if entry.from_ram {
                            self.stats.ram_hits += 1;
                        } else {
                            self.stats.nvme_misses += 1;
                        }
                    }
                    if let Some(ev) = entry.event {
                        let ptr_id = Arc::as_ptr(&ev) as usize;
                        if !waited_ptrs.contains(&ptr_id) {
                            ev.stream_wait(self.ctx.compute_stream)?;
                            waited_ptrs.push(ptr_id);
                        }
                        self.retiring_staging.push(RetiringStaging {
                            key: entry.key,
                            staging_idx: entry.staging_idx,
                            comp_len: entry.comp_len,
                            save_to_ram: entry.save_to_ram,
                            is_e8p: entry.is_e8p,
                            event: ev,
                        });
                    } else {
                        self.free_staging.push(entry.staging_idx);
                    }
                    self.commit_q3_demote(entry.q3_demote_commit);
                    if !entry.is_transient {
                        self.put_vram4(key, entry.vram_slot);
                        // Keep 4b & Q3/2b disjoint (on prefill with Q3, drop_vram2 avoids duplicates!).
                        if record_stats || self.q3_enabled {
                            self.drop_vram2_if_present(&key);
                        }
                    } else if self.q3_enabled && !entry.is_e8p {
                        // Bypassed Hot 4b -> still promote into Warm Q3 if hotter than coldest Q3 resident!
                        let ksc = self.lrfu_score(key);
                        let _ = self.try_demote_4b_to_q3(key, entry.vram_slot, ksc, &protect);
                    }
                    slots[pos] = entry.vram_slot as i32;
                } else if let Some(&vsl) = self.vram_lru.get(&key) {
                    slots[pos] = vsl as i32;
                }
            }
            if record_stats {
                self.stats.wait_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }
        }

        for &sl in &slots {
            self.unpin_vram4(sl as usize);
        }
        Ok(slots)
    }

    /// Mixed-tier prefill fetch: hits BOTH Hot 4-bit VRAM (`vram_lru`) AND Warm Q3/2D8/Q2 VRAM (`vram2_lru`),
    /// revives Exclusive D2H Warm RAM victims via fast H2D (zero NVMe!), and falls back to NVMe 4-bit only on
    /// genuine cold misses. When `q3_enabled == false` (Ultra-Fidelity / Bit-Exact), stays 100% pure 4-bit!
    pub fn fetch_experts_mixed(
        &mut self,
        layer_idx: u16,
        eids: &[u16],
        record_stats: bool,
    ) -> Result<Vec<(i32, bool)>> {
        if !self.q3_enabled {
            let s4 = self.fetch_experts(layer_idx, eids, record_stats)?;
            return Ok(s4.into_iter().map(|s| (s, false)).collect());
        }

        let t0 = Instant::now();
        self.poll_io_completions()?;

        let protect: Vec<(u16, u16)> = eids.iter().map(|&e| (layer_idx, e)).collect();
        let mut slots = vec![(0i32, false); eids.len()];
        let mut pending_keys: Vec<(usize, (u16, u16))> = Vec::new();

        for (pos, &eid) in eids.iter().enumerate() {
            let key = (layer_idx, eid);
            if record_stats {
                self.stats.total_calls += 1;
            }
            if let Some(&vsl) = self.vram_lru.get(&key) {
                self.pin_vram4(vsl);
                slots[pos] = (vsl as i32, false);
                if record_stats {
                    let cnt = self.access_counts.entry(key).or_insert(0);
                    *cnt = cnt.saturating_add(1);
                    self.stats.vram_hits += 1;
                }
                continue;
            }
            if let Some(&vsl2) = self.vram2_lru.as_mut().and_then(|v2| v2.get(&key)) {
                self.pin_vram2(vsl2);
                slots[pos] = (vsl2 as i32, true);
                if record_stats {
                    let cnt = self.access_counts.entry(key).or_insert(0);
                    *cnt = cnt.saturating_add(1);
                    self.stats.vram2_hits += 1;
                }
                continue;
            }
            if let Some(entry) = self.inflight.get_mut(&key) {
                if record_stats && entry.from_lookahead {
                    self.stats.la_hits += 1;
                    entry.from_lookahead = false;
                }
                pending_keys.push((pos, key));
                continue;
            }
            // force_4bit = false -> fast-revives Q3/2D8/Q2 victims from Exclusive RAM, else loads 4-bit from NVMe!
            self.enqueue_load(key, &protect, false, record_stats, 0, false, false)?;
            pending_keys.push((pos, key));
        }

        while pending_keys
            .iter()
            .any(|(_, k)| self.inflight.get(k).map_or(false, |e| !e.gpu_kicked))
        {
            self.reap_async_queues();
            let kicked = self.h2d_kicked_rx.recv().map_err(|_| anyhow!("H2D dispatcher closed"))?;
            if !kicked.ok {
                return Err(anyhow!("NVMe/H2D/nvCOMP failed for {:?}", kicked.key));
            }
            if let Some(entry) = self.inflight.get_mut(&kicked.key) {
                entry.gpu_kicked = true;
                entry.event = kicked.event;
            }
        }

        if !pending_keys.is_empty() {
            let mut waited_ptrs: Vec<usize> = Vec::with_capacity(pending_keys.len());
            for (pos, key) in pending_keys {
                if let Some(entry) = self.inflight.remove(&key) {
                    if record_stats {
                        if entry.from_ram {
                            if entry.is_e8p {
                                self.stats.ram2_hits += 1;
                            } else {
                                self.stats.ram_hits += 1;
                            }
                        } else if entry.is_e8p {
                            self.stats.nvme2_misses += 1;
                        } else {
                            self.stats.nvme_misses += 1;
                        }
                    }
                    if let Some(ev) = entry.event {
                        let ptr_id = Arc::as_ptr(&ev) as usize;
                        if !waited_ptrs.contains(&ptr_id) {
                            ev.stream_wait(self.ctx.compute_stream)?;
                            waited_ptrs.push(ptr_id);
                        }
                        self.retiring_staging.push(RetiringStaging {
                            key: entry.key,
                            staging_idx: entry.staging_idx,
                            comp_len: entry.comp_len,
                            save_to_ram: entry.save_to_ram,
                            is_e8p: entry.is_e8p,
                            event: ev,
                        });
                    } else {
                        self.free_staging.push(entry.staging_idx);
                    }
                    self.commit_q3_demote(entry.q3_demote_commit);
                    if !entry.is_transient {
                        if entry.is_e8p {
                            self.put_vram2(key, entry.vram_slot);
                        } else {
                            self.put_vram4(key, entry.vram_slot);
                            self.drop_vram2_if_present(&key);
                        }
                    } else if !entry.is_e8p {
                        let ksc = self.lrfu_score(key);
                        let _ = self.try_demote_4b_to_q3(key, entry.vram_slot, ksc, &protect);
                    }
                    slots[pos] = (entry.vram_slot as i32, entry.is_e8p);
                } else if let Some(&vsl) = self.vram_lru.get(&key) {
                    slots[pos] = (vsl as i32, false);
                } else if let Some(&vsl2) = self.vram2_lru.as_mut().and_then(|v2| v2.get(&key)) {
                    slots[pos] = (vsl2 as i32, true);
                }
            }
            if record_stats {
                self.stats.wait_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }
        }

        for &(sl, is_q3) in &slots {
            if is_q3 {
                self.unpin_vram2_slot(sl as usize);
            } else {
                self.unpin_vram4(sl as usize);
            }
        }
        Ok(slots)
    }

    /// Overlap next chunk's NVMe/RAM loads with current chunk's GPU W1/W2 during Layer-Major Prefill!
    /// Protects `cur_chunk` from eviction so GPU kernels reading `cur_chunk` on `compute_stream` are 100% safe.
    /// Skips experts already resident in Warm Q3/2D8/Q2 VRAM and fast-revives Exclusive RAM victims!
    pub fn prefetch_prefill_batch(&mut self, layer_idx: u16, next_chunk: &[u16], cur_chunk: &[u16]) -> Result<()> {
        self.poll_io_completions()?;
        let mut protect: Vec<(u16, u16)> = Vec::with_capacity(cur_chunk.len() + next_chunk.len());
        for &e in cur_chunk {
            protect.push((layer_idx, e));
        }
        for &e in next_chunk {
            protect.push((layer_idx, e));
        }
        let force_4b = !self.q3_enabled;
        for &eid in next_chunk.iter().take(16) {
            let key = (layer_idx, eid);
            if self.vram_lru.contains(&key)
                || (!force_4b && self.vram2_lru.as_ref().map_or(false, |v2| v2.contains(&key)))
                || self.inflight.contains_key(&key)
            {
                continue;
            }
            if self.free_staging.len() < 4 {
                break;
            }
            self.enqueue_load(key, &protect, false, false, 0, force_4b, false)?;
        }
        Ok(())
    }

    /// 3-way Split-Wave Phase 1 (ZERO wait, ZERO stream_wait!):
    /// Splits routed experts into:
    /// - `hits`: VRAM-resident 4b + warm Q3/2D8/Q2 (pinned for immediate GPU Wave-1)
    /// - `cpu_ram`: RAM-resident warm Q3/2D8/Q2 (zero-copy Arc buffers for direct CPU AVX2 execution —
    ///   bypasses OCuLink H2D & avoids warm VRAM eviction when `allow_cpu_ram` is true!)
    /// - `misses`: remaining NVMe-only misses (fetched asynchronously for GPU Wave-2)
    pub fn split_pin_vram_and_cpu_ram(
        &mut self,
        layer_idx: u16,
        eids: &[u16],
        min_ranks: &[u8],
        record_stats: bool,
        allow_cpu_ram: bool,
        hits: &mut Vec<(usize, i32, bool)>,
        cpu_ram: &mut Vec<(usize, Arc<Vec<u8>>)>,
        misses: &mut Vec<(usize, u16, u8)>,
    ) -> Result<()> {
        self.poll_io_completions()?;
        hits.clear();
        cpu_ram.clear();
        misses.clear();

        let use_cpu_ram = allow_cpu_ram && self.q3_enabled;

        for (pos, (&eid, &mr)) in eids.iter().zip(min_ranks.iter()).enumerate() {
            let key = (layer_idx, eid);
            if record_stats {
                self.stats.total_calls += 1;
            }
            if let Some(&vsl) = self.vram_lru.get(&key) {
                self.pin_vram4(vsl);
                hits.push((pos, vsl as i32, false));
                if self.use_rs_lrfu && record_stats {
                    self.lrfu_touch(key, 1.0, true);
                }
                if record_stats {
                    let cnt = self.access_counts.entry(key).or_insert(0);
                    *cnt = cnt.saturating_add(1);
                    if let Some((from_ram, _)) = self.la_ready_keys.remove(&key) {
                        self.stats.la_hits += 1;
                        if from_ram {
                            self.stats.ram_hits += 1;
                            self.stats.la_ram_hits += 1;
                        } else {
                            self.stats.nvme_misses += 1;
                            self.stats.la_nvme_hid += 1;
                        }
                    } else {
                        self.stats.vram_hits += 1;
                    }
                }
            } else if let Some(&vsl2) = self.vram2_lru.as_mut().and_then(|v2| v2.get(&key)) {
                self.pin_vram2(vsl2);
                hits.push((pos, vsl2 as i32, true));
                if self.use_rs_lrfu && record_stats {
                    self.lrfu_touch(key, 1.0, true);
                }
                if record_stats {
                    let cnt = self.access_counts.entry(key).or_insert(0);
                    *cnt = cnt.saturating_add(1);
                    if let Some((from_ram, _)) = self.la_ready_keys.remove(&key) {
                        self.stats.la_hits += 1;
                        if from_ram {
                            self.stats.ram2_hits += 1;
                            self.stats.la_ram_hits += 1;
                        } else {
                            self.stats.nvme2_misses += 1;
                            self.stats.la_nvme_hid += 1;
                        }
                    } else {
                        self.stats.vram2_hits += 1;
                    }
                }
            } else if use_cpu_ram
                && !self.inflight.contains_key(&key)
                && self
                    .ram_lru
                    .as_ref()
                    .and_then(|r| r.peek(&key))
                    .map_or(false, |e| e.is_q3)
            {
                let buf = Arc::clone(&self.ram_lru.as_mut().unwrap().get(&key).unwrap().buf);
                cpu_ram.push((pos, buf));
                if self.use_rs_lrfu && record_stats {
                    self.lrfu_touch(key, 1.0, true);
                }
                if record_stats {
                    let cnt = self.access_counts.entry(key).or_insert(0);
                    *cnt = cnt.saturating_add(1);
                    self.stats.ram2_hits += 1;
                    self.stats.cpu_ram_hits += 1;
                }
            } else {
                misses.push((pos, eid, mr));
            }
        }
        Ok(())
    }

    /// Split-Wave Phase 2A (non-blocking): enqueue NVMe/RAM loads for `misses` immediately so I/O
    /// overlaps with BOTH GPU Wave-1 AND CPU AVX2 execution of RAM-resident warm experts!
    pub fn enqueue_verify_misses(
        &mut self,
        layer_idx: u16,
        misses: &[(usize, u16, u8)],
        record_stats: bool,
        out: &mut Vec<(usize, i32, bool)>,
    ) -> Result<([(usize, (u16, u16)); 64], usize)> {
        self.poll_io_completions()?;
        out.clear();

        let mut protect_buf = [(0u16, 0u16); 64];
        let n_prot = misses.len().min(64);
        for i in 0..n_prot {
            protect_buf[i] = (layer_idx, misses[i].1);
        }
        let protect = &protect_buf[..n_prot];

        let mut pending = [(0usize, (0u16, 0u16)); 64];
        let mut n_pend = 0usize;

        for &(orig_idx, eid, mr) in misses {
            let key = (layer_idx, eid);
            if let Some(&vsl) = self.vram_lru.get(&key) {
                self.pin_vram4(vsl);
                out.push((orig_idx, vsl as i32, false));
                if record_stats {
                    let cnt = self.access_counts.entry(key).or_insert(0);
                    *cnt = cnt.saturating_add(1);
                    if let Some((from_ram, _)) = self.la_ready_keys.remove(&key) {
                        self.stats.la_hits += 1;
                        if from_ram {
                            self.stats.ram_hits += 1;
                            self.stats.la_ram_hits += 1;
                        } else {
                            self.stats.nvme_misses += 1;
                            self.stats.la_nvme_hid += 1;
                        }
                    } else {
                        self.stats.vram_hits += 1;
                    }
                }
                continue;
            }
            if let Some(&vsl2) = self.vram2_lru.as_mut().and_then(|v2| v2.get(&key)) {
                self.pin_vram2(vsl2);
                out.push((orig_idx, vsl2 as i32, true));
                if record_stats {
                    let cnt = self.access_counts.entry(key).or_insert(0);
                    *cnt = cnt.saturating_add(1);
                    if let Some((from_ram, _)) = self.la_ready_keys.remove(&key) {
                        self.stats.la_hits += 1;
                        if from_ram {
                            self.stats.ram2_hits += 1;
                            self.stats.la_ram_hits += 1;
                        } else {
                            self.stats.nvme2_misses += 1;
                            self.stats.la_nvme_hid += 1;
                        }
                    } else {
                        self.stats.vram2_hits += 1;
                    }
                }
                continue;
            }
            if let Some(entry) = self.inflight.get_mut(&key) {
                if record_stats && entry.from_lookahead && !entry.is_upgrade {
                    self.stats.la_hits += 1;
                    entry.from_lookahead = false;
                }
            } else {
                self.enqueue_load(key, protect, false, record_stats, mr as usize, false, false)?;
            }
            pending[n_pend] = (orig_idx, key);
            n_pend += 1;
        }
        Ok((pending, n_pend))
    }

    /// Split-Wave Phase 2B: wait for previously enqueued `pending[..n_pend]`, insert non-blocking
    /// `stream_wait` for GPU Wave-2, and unpin all Wave-1 + Wave-2 slots.
    pub fn wait_verify_misses_and_unpin(
        &mut self,
        layer_idx: u16,
        misses: &[(usize, u16, u8)],
        pending: &[(usize, (u16, u16))],
        pinned_hits: &[(usize, i32, bool)],
        record_stats: bool,
        out: &mut Vec<(usize, i32, bool)>,
    ) -> Result<()> {
        let t0 = Instant::now();
        let mut protect_buf = [(0u16, 0u16); 64];
        let n_prot = misses.len().min(64);
        for i in 0..n_prot {
            protect_buf[i] = (layer_idx, misses[i].1);
        }
        let protect = &protect_buf[..n_prot];

        while pending
            .iter()
            .any(|(_, k)| self.inflight.get(k).map_or(false, |e| !e.gpu_kicked))
        {
            self.reap_async_queues();
            let kicked = self.h2d_kicked_rx.recv().map_err(|_| anyhow!("H2D dispatcher closed"))?;
            if !kicked.ok {
                return Err(anyhow!("NVMe/H2D/nvCOMP failed for {:?}", kicked.key));
            }
            if let Some(entry) = self.inflight.get_mut(&kicked.key) {
                entry.gpu_kicked = true;
                entry.event = kicked.event;
            }
        }

        if !pending.is_empty() {
            let mut waited_ptrs = [0usize; 64];
            let mut n_waited = 0usize;
            for &(orig_idx, key) in pending {
                if let Some(entry) = self.inflight.remove(&key) {
                    if record_stats {
                        if entry.is_transient {
                            self.stats.transient_loads += 1;
                        }
                        if entry.from_ram {
                            if entry.is_e8p {
                                self.stats.ram2_hits += 1;
                            } else {
                                self.stats.ram_hits += 1;
                            }
                        } else if entry.is_e8p {
                            self.stats.nvme2_misses += 1;
                        } else {
                            self.stats.nvme_misses += 1;
                        }
                    }
                    if let Some(ev) = entry.event {
                        let ptr_id = Arc::as_ptr(&ev) as usize;
                        if !waited_ptrs[..n_waited].contains(&ptr_id) {
                            ev.stream_wait(self.ctx.compute_stream)?;
                            waited_ptrs[n_waited] = ptr_id;
                            n_waited += 1;
                        }
                        self.retiring_staging.push(RetiringStaging {
                            key: entry.key,
                            staging_idx: entry.staging_idx,
                            comp_len: entry.comp_len,
                            save_to_ram: entry.save_to_ram,
                            is_e8p: entry.is_e8p,
                            event: ev,
                        });
                    } else {
                        self.free_staging.push(entry.staging_idx);
                    }
                    self.commit_q3_demote(entry.q3_demote_commit);
                    if entry.is_e8p {
                        if !entry.is_transient {
                            self.put_vram2(key, entry.vram_slot);
                        }
                    } else {
                        if !entry.is_transient {
                            self.put_vram4(key, entry.vram_slot);
                            self.drop_vram2_if_present(&key);
                        } else if self.q3_enabled {
                            let ksc = self.lrfu_score(key);
                            let _ = self.try_demote_4b_to_q3(key, entry.vram_slot, ksc, protect);
                        }
                        if entry.is_upgrade {
                            self.stats.upgrades_2to4 += 1;
                        }
                    }
                    out.push((orig_idx, entry.vram_slot as i32, entry.is_e8p));
                } else if let Some(&vsl) = self.vram_lru.get(&key) {
                    out.push((orig_idx, vsl as i32, false));
                } else if let Some(&vsl2) = self.vram2_lru.as_mut().and_then(|v2| v2.get(&key)) {
                    out.push((orig_idx, vsl2 as i32, true));
                }
            }
            if record_stats {
                self.stats.wait_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }
        }

        for &(_, sl, is_e8p) in pinned_hits {
            if is_e8p {
                self.unpin_vram2_slot(sl as usize);
            } else {
                self.unpin_vram4(sl as usize);
            }
        }
        for &(_, sl, is_e8p) in out.iter() {
            if is_e8p {
                self.unpin_vram2_slot(sl as usize);
            } else {
                self.unpin_vram4(sl as usize);
            }
        }
        Ok(())
    }

    /// Split-Wave Phase 1 (ZERO wait, ZERO stream_wait!):
    /// Checks BOTH 4-bit MXFP4 (`vram_lru`) and 2-bit E8P-512 (`vram2_lru`), pinning hits
    /// as `(orig_idx, slot, is_e8p)` so Wave 1 computes BOTH precisions immediately!
    pub fn split_pin_vram_hits(
        &mut self,
        layer_idx: u16,
        eids: &[u16],
        min_ranks: &[u8],
        record_stats: bool,
        hits: &mut Vec<(usize, i32, bool)>,
        misses: &mut Vec<(usize, u16, u8)>,
    ) -> Result<()> {
        self.poll_io_completions()?;
        hits.clear();
        misses.clear();

        for (pos, (&eid, &mr)) in eids.iter().zip(min_ranks.iter()).enumerate() {
            let key = (layer_idx, eid);
            if record_stats {
                self.stats.total_calls += 1;
            }
            if let Some(&vsl) = self.vram_lru.get(&key) {
                self.pin_vram4(vsl);
                hits.push((pos, vsl as i32, false));
                if self.use_rs_lrfu && record_stats {
                    self.lrfu_touch(key, 1.0, true);
                }
                if record_stats {
                    let cnt = self.access_counts.entry(key).or_insert(0);
                    *cnt = cnt.saturating_add(1);
                    if let Some((from_ram, _)) = self.la_ready_keys.remove(&key) {
                        self.stats.la_hits += 1;
                        if from_ram {
                            self.stats.ram_hits += 1;
                            self.stats.la_ram_hits += 1;
                        } else {
                            self.stats.nvme_misses += 1;
                            self.stats.la_nvme_hid += 1;
                        }
                    } else {
                        self.stats.vram_hits += 1;
                    }
                }
            } else if let Some(&vsl2) = self.vram2_lru.as_mut().and_then(|v2| v2.get(&key)) {
                self.pin_vram2(vsl2);
                hits.push((pos, vsl2 as i32, true));
                if self.use_rs_lrfu && record_stats {
                    self.lrfu_touch(key, 1.0, true);
                }
                if record_stats {
                    let cnt = self.access_counts.entry(key).or_insert(0);
                    *cnt = cnt.saturating_add(1);
                    if let Some((from_ram, _)) = self.la_ready_keys.remove(&key) {
                        self.stats.la_hits += 1;
                        if from_ram {
                            self.stats.ram2_hits += 1;
                            self.stats.la_ram_hits += 1;
                        } else {
                            self.stats.nvme2_misses += 1;
                            self.stats.la_nvme_hid += 1;
                        }
                    } else {
                        self.stats.vram2_hits += 1;
                    }
                }
            } else {
                misses.push((pos, eid, mr));
            }
        }
        Ok(())
    }

    #[inline]
    pub fn unpin_hit_slots(&mut self, hits: &[(usize, i32, bool)]) {
        for &(_, sl, is_e8p) in hits {
            if is_e8p {
                self.unpin_vram2_slot(sl as usize);
            } else {
                self.unpin_vram4(sl as usize);
            }
        }
    }

    /// Split-Wave Phase 2: runs on CPU while Wave 1 computes on GPU!
    /// Fetches missed experts in 4-bit MXFP4 or 2-bit E8P-512 (or zero-pollution transient 2-bit ring!),
    /// inserts non-blocking per-demand `stream_wait` for Wave 2, and unpins all Wave 1 + Wave 2 slots.
    pub fn fetch_misses_and_unpin(
        &mut self,
        layer_idx: u16,
        misses: &[(usize, u16, u8)],
        pinned_hits: &[(usize, i32, bool)],
        record_stats: bool,
        out: &mut Vec<(usize, i32, bool)>,
    ) -> Result<()> {
        let t0 = Instant::now();
        self.poll_io_completions()?;
        out.clear();

        let mut protect_buf = [(0u16, 0u16); 64];
        let n_prot = misses.len().min(64);
        for i in 0..n_prot {
            protect_buf[i] = (layer_idx, misses[i].1);
        }
        let protect = &protect_buf[..n_prot];

        let mut pending = [(0usize, (0u16, 0u16)); 64];
        let mut n_pend = 0usize;

        for &(orig_idx, eid, mr) in misses {
            let key = (layer_idx, eid);
            if let Some(&vsl) = self.vram_lru.get(&key) {
                self.pin_vram4(vsl);
                out.push((orig_idx, vsl as i32, false));
                if record_stats {
                    let cnt = self.access_counts.entry(key).or_insert(0);
                    *cnt = cnt.saturating_add(1);
                    if let Some((from_ram, _)) = self.la_ready_keys.remove(&key) {
                        self.stats.la_hits += 1;
                        if from_ram {
                            self.stats.ram_hits += 1;
                            self.stats.la_ram_hits += 1;
                        } else {
                            self.stats.nvme_misses += 1;
                            self.stats.la_nvme_hid += 1;
                        }
                    } else {
                        self.stats.vram_hits += 1;
                    }
                }
                continue;
            }
            if let Some(&vsl2) = self.vram2_lru.as_mut().and_then(|v2| v2.get(&key)) {
                self.pin_vram2(vsl2);
                out.push((orig_idx, vsl2 as i32, true));
                if record_stats {
                    let cnt = self.access_counts.entry(key).or_insert(0);
                    *cnt = cnt.saturating_add(1);
                    if let Some((from_ram, _)) = self.la_ready_keys.remove(&key) {
                        self.stats.la_hits += 1;
                        if from_ram {
                            self.stats.ram2_hits += 1;
                            self.stats.la_ram_hits += 1;
                        } else {
                            self.stats.nvme2_misses += 1;
                            self.stats.la_nvme_hid += 1;
                        }
                    } else {
                        self.stats.vram2_hits += 1;
                    }
                }
                continue;
            }
            if let Some(entry) = self.inflight.get_mut(&key) {
                if record_stats && entry.from_lookahead && !entry.is_upgrade {
                    self.stats.la_hits += 1;
                    entry.from_lookahead = false;
                }
            } else {
                self.enqueue_load(key, protect, false, record_stats, mr as usize, false, false)?;
            }
            pending[n_pend] = (orig_idx, key);
            n_pend += 1;
        }

        while pending[..n_pend]
            .iter()
            .any(|(_, k)| self.inflight.get(k).map_or(false, |e| !e.gpu_kicked))
        {
            self.reap_async_queues();
            let kicked = self.h2d_kicked_rx.recv().map_err(|_| anyhow!("H2D dispatcher closed"))?;
            if !kicked.ok {
                return Err(anyhow!("NVMe/H2D/nvCOMP failed for {:?}", kicked.key));
            }
            if let Some(entry) = self.inflight.get_mut(&kicked.key) {
                entry.gpu_kicked = true;
                entry.event = kicked.event;
            }
        }

        if n_pend > 0 {
            let mut waited_ptrs = [0usize; 64];
            let mut n_waited = 0usize;
            for &(orig_idx, key) in &pending[..n_pend] {
                if let Some(entry) = self.inflight.remove(&key) {
                    if record_stats {
                        if entry.is_transient {
                            self.stats.transient_loads += 1;
                        }
                        if entry.from_ram {
                            if entry.is_e8p {
                                self.stats.ram2_hits += 1;
                            } else {
                                self.stats.ram_hits += 1;
                            }
                        } else if entry.is_e8p {
                            self.stats.nvme2_misses += 1;
                        } else {
                            self.stats.nvme_misses += 1;
                        }
                    }
                    if let Some(ev) = entry.event {
                        let ptr_id = Arc::as_ptr(&ev) as usize;
                        if !waited_ptrs[..n_waited].contains(&ptr_id) {
                            ev.stream_wait(self.ctx.compute_stream)?;
                            waited_ptrs[n_waited] = ptr_id;
                            n_waited += 1;
                        }
                        self.retiring_staging.push(RetiringStaging {
                            key: entry.key,
                            staging_idx: entry.staging_idx,
                            comp_len: entry.comp_len,
                            save_to_ram: entry.save_to_ram,
                            is_e8p: entry.is_e8p,
                            event: ev,
                        });
                    } else {
                        self.free_staging.push(entry.staging_idx);
                    }
                    self.commit_q3_demote(entry.q3_demote_commit);
                    if entry.is_e8p {
                        if !entry.is_transient {
                            self.put_vram2(key, entry.vram_slot);
                        }
                    } else {
                        if !entry.is_transient {
                            self.put_vram4(key, entry.vram_slot);
                            self.drop_vram2_if_present(&key);
                        } else if self.q3_enabled {
                            let ksc = self.lrfu_score(key);
                            let _ = self.try_demote_4b_to_q3(key, entry.vram_slot, ksc, protect);
                        }
                        if entry.is_upgrade {
                            self.stats.upgrades_2to4 += 1;
                        }
                    }
                    out.push((orig_idx, entry.vram_slot as i32, entry.is_e8p));
                } else if let Some(&vsl) = self.vram_lru.get(&key) {
                    out.push((orig_idx, vsl as i32, false));
                } else if let Some(&vsl2) = self.vram2_lru.as_mut().and_then(|v2| v2.get(&key)) {
                    out.push((orig_idx, vsl2 as i32, true));
                }
            }
            if record_stats {
                self.stats.wait_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }
        }

        for &(_, sl, is_e8p) in pinned_hits {
            if is_e8p {
                self.unpin_vram2_slot(sl as usize);
            } else {
                self.unpin_vram4(sl as usize);
            }
        }
        for &(_, sl, is_e8p) in out.iter() {
            if is_e8p {
                self.unpin_vram2_slot(sl as usize);
            } else {
                self.unpin_vram4(sl as usize);
            }
        }
        Ok(())
    }

    /// Gracefully stop background I/O + H2D threads and free all VRAM slabs immediately,
    /// enabling zero-VRAM-spike in-place policy rebuild (e.g., changing Q4:Q3 ratio live!).
    pub fn release_for_rebuild(&mut self) {
        self.demand_tx.take();
        self.prefetch_tx.take();
        self.ram_promote_tx.take();
        self.ram_save_tx.take();
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
        if let Some(h) = self.ram_promote_thread.take() {
            let _ = h.join();
        }
        if let Some(h) = self.ram_saver_thread.take() {
            let _ = h.join();
        }
        self.h2d_hi_tx_keep.take();
        self.h2d_lo_tx_keep.take();
        if let Some(h) = self.h2d_thread.take() {
            let _ = h.join();
        }
        let _ = self.ctx.sync_compute();
        let _ = self.ctx.sync_transfer();
        let _ = self.ctx.sync_d2h();
        self.w1_slab = DeviceBuf::empty(&self.ctx);
        self.s1_slab = DeviceBuf::empty(&self.ctx);
        self.w2_slab = DeviceBuf::empty(&self.ctx);
        self.s2_slab = DeviceBuf::empty(&self.ctx);
        self.e8p_w1_slab = None;
        self.e8p_w2_slab = None;
        self.e8p_s1_slab = None;
        self.e8p_s2_slab = None;
        self.e8p_cb_gpu = None;
        self.q3_w1_slab = None;
        self.q3_w2_slab = None;
        self.q3_s1_slab = None;
        self.q3_s2_slab = None;
        self.staging_bufs.clear();
        self.d2h_staging_bufs.clear();
        self.retiring_d2h.clear();
        self.ram_lru = None;
        self.ram_used_bytes = 0;
        self.ram_free_bufs.clear();
    }
}

impl Drop for TieredExpertCache {
    fn drop(&mut self) {
        self.demand_tx.take();
        self.prefetch_tx.take();
        self.ram_promote_tx.take();
        self.ram_save_tx.take();
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
        if let Some(h) = self.ram_promote_thread.take() {
            let _ = h.join();
        }
        if let Some(h) = self.ram_saver_thread.take() {
            let _ = h.join();
        }
        // Drop remaining H2D senders so h2d_thread exits cleanly
        self.h2d_hi_tx_keep.take();
        self.h2d_lo_tx_keep.take();
        if let Some(h) = self.h2d_thread.take() {
            let _ = h.join();
        }
        let _ = self.ctx.sync_d2h();
    }
}

#[cfg(test)]
mod ram_budget_tests {
    use super::*;

    #[test]
    fn dynamic_ram_budget_surplus_deadband_and_pressure() {
        let total = 32_000_000_000u64; // 32 GB system
        let max_cap = 14_336 * Q3D28_PAYLOAD_BYTES;
        let min_ram = 6.0;  // Always keep >= 6.0 GB floor
        let headroom = 2.0; // Target >= 2.0 GB free OS RAM

        // 1) Plenty of free RAM (12.0 GB free, 6.0 GB currently used) -> expands to ~15.73 GB!
        let b_grow = compute_dynamic_ram_budget(12_000_000_000, total, 6_000_000_000, 6_000_000_000, min_ram, headroom, max_cap);
        assert!(b_grow > 15_500_000_000 && b_grow < 16_000_000_000, "unexpected grow budget: {}", b_grow);

        // 2) Inside 256 MiB deadband (2.1 GB free, 10.0 GB used) -> holds steady without thrashing
        let b_hold = compute_dynamic_ram_budget(2_100_000_000, total, 10_000_000_000, 10_200_000_000, min_ram, headroom, max_cap);
        assert!(b_hold >= 10_000_000_000 && b_hold <= 10_100_000_000, "unexpected deadband budget: {}", b_hold);

        // 3) Another app starts -> free RAM drops to 1.2 GB (< 2.0 GB) while using 10.0 GB
        //    -> shrinks extra RAM down by (0.8 GB + 64 MiB) -> ~9.13 GB immediately!
        let b_shrink = compute_dynamic_ram_budget(1_200_000_000, total, 10_000_000_000, 11_000_000_000, min_ram, headroom, max_cap);
        assert!(b_shrink > 9_000_000_000 && b_shrink < 9_200_000_000, "unexpected shrink budget: {}", b_shrink);

        // 4) Zero headroom pressure -> free RAM drops to 0.3 GB while using 7.0 GB
        //    -> shrinks down to guaranteed 6.0 GB floor (NEVER below 6.0 GB!)
        let b_floor = compute_dynamic_ram_budget(300_000_000, total, 7_000_000_000, 8_000_000_000, min_ram, headroom, max_cap);
        assert_eq!(b_floor, 6_000_000_000);

        // 5) With min_ram = 0.0, heavy pressure drops all the way to 0
        let b_zero = compute_dynamic_ram_budget(300_000_000, total, 1_000_000_000, 2_000_000_000, 0.0, headroom, max_cap);
        assert_eq!(b_zero, 0);

        // 6) Disabled dynamic (headroom = 0.0) -> respects static budget & floor
        let b_static = compute_dynamic_ram_budget(500_000_000, total, 1_000_000_000, 3_738_000_000, min_ram, 0.0, max_cap);
        assert_eq!(b_static, 6_000_000_000);
    }

    #[test]
    fn windows_query_system_ram_is_sane() {
        #[cfg(windows)]
        {
            let (avail, total) = query_system_ram_bytes().expect("GlobalMemoryStatusEx failed");
            assert!(total >= 4_000_000_000, "total RAM too small: {}", total);
            assert!(avail <= total, "avail {} > total {}", avail, total);
        }
    }
}
