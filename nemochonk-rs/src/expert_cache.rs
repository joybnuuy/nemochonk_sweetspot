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
const ANS_STAGING_BYTES: usize = 3_670_016; // 3.5 MiB (exact multiple of 4096 B for direct NVMe DMA!)
const NUM_TRANSIENT_E8P: usize = 32;        // 32 zero-pollution transient 2-bit slots (~50 MB)
const NUM_TRANSIENT_4B: usize = 32;         // 32 zero-pollution 4-bit bypass ring slots (~107 MB; covers 16+12 prefill overlap!)

// On-GPU Q3-LM + H32 + g128 VRAM slab geometry (2,457,600 B/expert = 2.34375 MiB, 1.36x slots, 14.68 dB SQNR!)
pub const Q3_W1_BYTES: usize = 4096 * 24 * 3 * 4;  // 1,179,648 B
pub const Q3_W2_BYTES: usize = 768 * 128 * 3 * 4;  // 1,179,648 B
pub const Q3_S1_BYTES: usize = 4096 * 6 * 2;       //    49,152 B
pub const Q3_S2_BYTES: usize = 768 * 32 * 2;       //    49,152 B
pub const Q3_PAYLOAD_BYTES: usize = Q3_W1_BYTES + Q3_W2_BYTES + Q3_S1_BYTES + Q3_S2_BYTES; // 2,457,600 B

const LRFU_EXP_STEP: f32 = 1.0001116134; // exp(1.0 / (32.0 * 280.0)) -> 32-token half-life, ZERO exp() calls!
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
    pub nvme_misses: u64,
    pub nvme2_misses: u64,
    pub transient_loads: u64,
    pub upgrades_2to4: u64,
    pub q3_evict_quants: u64,
    pub q3_mode: bool,
    pub psr_subs: u64,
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
        if self.q3_mode {
            format!(
                "VRAM={:.1}% (4b={:.1}%+Q3={:.1}%) | RAM={:.1}% ({}sl) | NVMe={:.1}% (tr={}, q3ev={}, LA-hid={}) | PSR-Sub={:.1}% | LA={}/{} ({:.0}%) | Stall={:.2} ms/tok",
                vram_tot as f64 / c * 100.0,
                self.vram_hits as f64 / c * 100.0,
                self.vram2_hits as f64 / c * 100.0,
                ram_tot as f64 / c * 100.0,
                self.ram_used,
                nvme_tot as f64 / c * 100.0,
                self.transient_loads,
                self.q3_evict_quants,
                self.la_nvme_hid,
                self.psr_subs as f64 / c * 100.0,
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
    ev_before_write: Option<Arc<CudaEvent>>,
    q3_demote: Option<(usize, usize)>,
}

struct RamSaveJob {
    key: (u16, u16),
    staging_idx: usize,
    staging_ptr: usize,
    comp_len: usize,
    is_e8p: bool,
    dst_buf: Option<Vec<u8>>,
}

struct RamSaveDone {
    key: (u16, u16),
    staging_idx: usize,
    is_e8p: bool,
    buf: Vec<u8>,
}

struct RamEntry {
    is_e8p: bool,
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
    ev_before_write: Option<Arc<CudaEvent>>,
    q3_demote: Option<(usize, usize)>,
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

pub struct TieredExpertCache {
    ctx: Arc<CudaContext>,
    pack: Arc<SweetSpotPack>,
    pub vram_cap: usize,
    pub vram_lru_cap: usize,
    pub e8p_vram_cap: usize,
    pub e8p_lru_cap: usize,
    pub ram_cap: usize,
    pub ram_budget_bytes: usize,
    ram_used_bytes: usize,
    pub is_ans_gpu: bool,
    pub e8p_enabled: bool,
    pub q3_enabled: bool,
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

    // Exact 14,336-expert RS-LRFU global metadata table (57 KB, fits in CPU L1/L2, ZERO exp() calls!)
    layer_to_dense: [u8; 72],
    lrfu_m: Vec<f32>,
    lrfu_scale: f32,

    // Flat L1-cache-resident slot arrays for ~0.8 us exact-min eviction scan (zero pointer chasing / HashSet!)
    // slot*_busy bitmask: bit 0 = pinned, bit 1 = protected, bit 2 = empty/free
    slot4_key: Vec<(u16, u16)>,
    slot4_score: Vec<f32>,
    slot4_busy: Vec<u8>,
    slot2_key: Vec<(u16, u16)>,
    slot2_score: Vec<f32>,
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

    // PSR settings (fixed + MTP-Confidence-Modulated range!)
    pub psr_enabled: bool,
    pub psr_protect_k: usize,
    pub psr_delta: f32,
    pub psr_delta_min: f32,
    pub psr_delta_max: f32,
    pub e8p_psr_scale: f32,

    pub stats: CacheStats,
}

impl TieredExpertCache {
    pub fn new(
        ctx: Arc<CudaContext>,
        pack: Arc<SweetSpotPack>,
        vram_slots: usize,
        vram_headroom_gb: f64,
        ram_slots: usize,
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
        rs_lrfu: bool,
    ) -> Result<Self> {
        let is_ans_gpu = pack.is_ans_pack;
        let nvcomp_ans = if is_ans_gpu {
            Some(NvcompAnsDecoder::new(&ctx)?)
        } else {
            None
        };

        let q3_enabled = evict_q3_ratio > 0.0;
        let e8p_enabled = !q3_enabled && e8p_vram_ratio > 0.0 && pack.e8p.is_some();
        let use_rs_lrfu = rs_lrfu || q3_enabled;

        let (vram_cap, e8p_vram_cap) = if vram_slots > 0 {
            if q3_enabled {
                let r = evict_q3_ratio.clamp(0.05, 0.85);
                let tot_bytes = vram_slots * EXPERT_UNPACKED_BYTES;
                let q3 = ((tot_bytes as f64 * r) as usize / Q3_PAYLOAD_BYTES).clamp(64, 4096);
                let e4 = (tot_bytes.saturating_sub(q3 * Q3_PAYLOAD_BYTES) / EXPERT_UNPACKED_BYTES).clamp(64, 4096);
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
                let q3 = (q3_bytes / Q3_PAYLOAD_BYTES).clamp(64, 4096);
                let rem = usable.saturating_sub(q3 * Q3_PAYLOAD_BYTES);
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
            let qw2 = ctx.alloc(e8p_vram_cap * Q3_W2_BYTES)?;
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

        // Dedicated 2-Priority GPU H2D + nvCOMP-rANS (4-bit) & Direct E8P-512 (2-bit) Dispatcher Thread!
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

                    // Fast path: 2-bit E8P-512 requires ZERO nvCOMP decode — direct 1.582 MB async H2D (~0.26 ms)!
                    if first.is_e8p {
                        if let Some(ref ev) = first.ev_before_write {
                            let _ = ev.stream_wait(st);
                        }
                        let ptr = first.staging_ptr as *const u8;
                        let sl = first.vram_slot;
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
                            let _ = unsafe {
                                ctx_t.launch(ctx_t.k.evict_mxfp4_to_q3, (49152, 1, 1), (128, 1, 1), 0, st, &mut args)
                            };
                        }
                    }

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
                                Some((j, j_hi)) if j.ok && !j.is_e8p => {
                                    let _ = j_hi;
                                    batch.push(j);
                                }
                                Some((j, j_hi)) if j.ok && j.is_e8p => {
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
                            let _ = unsafe {
                                ctx_t.launch(ctx_t.k.evict_mxfp4_to_q3, (49152, 1, 1), (128, 1, 1), 0, st, &mut args)
                            };
                        }
                    }

                    let res = unsafe {
                        if let Some(dec) = ans_dec.as_mut() {
                            ans_items.clear();
                            for job in &batch {
                                let sl = job.vram_slot;
                                ans_items.push(AnsBatchItem {
                                    h_rec_ptr: job.staging_ptr as *const u8,
                                    w1_dst: w1_base + (sl * W1_DATA_BYTES) as u64,
                                    w2_dst: w2_base + (sl * W2_DATA_BYTES) as u64,
                                    s1_dst: s1_base + (sl * W1_SCALE_BYTES) as u64,
                                    s2_dst: s2_base + (sl * W2_SCALE_BYTES) as u64,
                                });
                            }
                            dec.upload_and_decompress_batch_async(&ans_items, st)
                        } else {
                            let job = &batch[0];
                            let ptr = job.staging_ptr as *const u8;
                            let sl = job.vram_slot;
                            let api = &ctx_t.api;
                            let r1 = (api.cu_memcpy_htod_async)(w1_base + (sl * W1_DATA_BYTES) as u64, ptr.add(OFF_W1) as _, W1_DATA_BYTES, st);
                            let r2 = (api.cu_memcpy_htod_async)(w2_base + (sl * W2_DATA_BYTES) as u64, ptr.add(OFF_W2) as _, W2_DATA_BYTES, st);
                            let r3 = (api.cu_memcpy_htod_async)(s1_base + (sl * W1_SCALE_BYTES) as u64, ptr.add(OFF_S1) as _, W1_SCALE_BYTES, st);
                            let r4 = (api.cu_memcpy_htod_async)(s2_base + (sl * W2_SCALE_BYTES) as u64, ptr.add(OFF_S2) as _, W2_SCALE_BYTES, st);
                            if r1 == 0 && r2 == 0 && r3 == 0 && r4 == 0 {
                                Ok(())
                            } else {
                                Err(anyhow!("Async H2D failed"))
                            }
                        }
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

        // Background RAM Promoter + Zero-D2H Compressed RAM Saver threads
        let (ram_promote_tx, ram_promote_thread, ram_save_tx, ram_save_done_rx, ram_saver_thread) =
            if ram_slots > 0 {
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
        let ram_budget_bytes = ram_slots * 2_670_000;
        let max_ram_entries = if ram_slots > 0 {
            (ram_budget_bytes / E8P_PAYLOAD_BYTES).max(ram_slots) + 16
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
            ram_cap: ram_slots,
            ram_budget_bytes,
            ram_used_bytes: 0,
            is_ans_gpu,
            e8p_enabled,
            q3_enabled,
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
            lrfu_scale: 1.0f32,
            slot4_key: vec![(u16::MAX, u16::MAX); vram_lru_cap],
            slot4_score: vec![f32::INFINITY; vram_lru_cap],
            slot4_busy: vec![4u8; vram_cap], // bit 2 = empty
            slot2_key: vec![(u16::MAX, u16::MAX); e8p_lru_cap],
            slot2_score: vec![f32::INFINITY; e8p_lru_cap],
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
            psr_protect_k,
            psr_delta,
            psr_delta_min,
            psr_delta_max,
            e8p_psr_scale,
            stats,
        })
    }

    pub fn vram_gb(&self) -> f64 {
        let warm_bytes = if self.q3_enabled {
            self.e8p_vram_cap * Q3_PAYLOAD_BYTES
        } else {
            self.e8p_vram_cap * E8P_PAYLOAD_BYTES
        };
        (self.vram_cap * EXPERT_UNPACKED_BYTES + warm_bytes) as f64 / 1e9
    }

    pub fn reset_stats(&mut self) {
        self.stats.reset();
        self.la_ready_keys.clear();
    }

    /// Pick the coldest victim among the 32 oldest entries in `ram_lru` (Sampled LFU-LRU).
    /// Returns `(victim_key, victim_access_count)`.
    fn pick_ram_victim(&self) -> Option<((u16, u16), u16)> {
        let ram = self.ram_lru.as_ref()?;
        let mut best: Option<((u16, u16), u16)> = None;
        for (checked, (k, _)) in ram.iter().rev().enumerate() {
            if checked >= 32 {
                break;
            }
            let c = self.access_counts.get(k).copied().unwrap_or(0);
            if best.map_or(true, |(_, bc)| c < bc) {
                best = Some((*k, c));
                if c <= 1 {
                    break;
                }
            }
        }
        best
    }

    fn insert_saved_ram(&mut self, saved: RamSaveDone) {
        self.ram_saving_count = self.ram_saving_count.saturating_sub(1);
        let new_cnt = self.access_counts.get(&saved.key).copied().unwrap_or(1);
        let new_len = saved.buf.len();
        let already_in = self.ram_lru.as_ref().map_or(false, |r| r.contains(&saved.key));
        if !already_in {
            while self.ram_used_bytes + new_len > self.ram_budget_bytes {
                let Some((vkey, vcnt)) = self.pick_ram_victim() else { break; };
                if new_cnt < vcnt && self.ram_used_bytes + new_len > self.ram_budget_bytes {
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
            if let Some(prev) = ram.put(saved.key, RamEntry { is_e8p: saved.is_e8p, buf: Arc::new(saved.buf) }) {
                self.ram_used_bytes = self.ram_used_bytes.saturating_sub(prev.buf.len());
            }
            self.ram_used_bytes += new_len;
            self.stats.ram_used = ram.len();
        }
    }

    fn reap_async_queues(&mut self) {
        while let Ok(saved) = self.ram_save_done_rx.try_recv() {
            let sidx = saved.staging_idx;
            self.insert_saved_ram(saved);
            self.free_staging.push(sidx);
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
        self.vram_lru.put(key, sl);
        if sl < self.vram_lru_cap {
            self.slot4_key[sl] = key;
            self.slot4_score[sl] = self.lrfu_m[self.lrfu_idx(key)];
            self.slot4_busy[sl] &= !4;
        }
    }

    #[inline]
    fn pop_vram4(&mut self, key: &(u16, u16)) -> Option<usize> {
        let sl = self.vram_lru.pop(key)?;
        if sl < self.vram_lru_cap {
            self.slot4_key[sl] = (u16::MAX, u16::MAX);
            self.slot4_score[sl] = f32::INFINITY;
            self.slot4_busy[sl] |= 4;
        }
        Some(sl)
    }

    #[inline]
    fn put_vram2(&mut self, key: (u16, u16), sl: usize) {
        if let Some(v2) = self.vram2_lru.as_mut() {
            v2.put(key, sl);
        }
        if sl < self.e8p_lru_cap {
            self.slot2_key[sl] = key;
            self.slot2_score[sl] = self.lrfu_m[self.lrfu_idx(key)];
            self.slot2_busy[sl] &= !4;
        }
    }

    #[inline]
    fn pop_vram2(&mut self, key: &(u16, u16)) -> Option<usize> {
        let sl = self.vram2_lru.as_mut().and_then(|v2| v2.pop(key))?;
        if sl < self.e8p_lru_cap {
            self.slot2_key[sl] = (u16::MAX, u16::MAX);
            self.slot2_score[sl] = f32::INFINITY;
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
                self.insert_saved_ram(saved);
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
    fn lrfu_score(&self, key: (u16, u16)) -> f32 {
        self.lrfu_m[self.lrfu_idx(key)]
    }

    #[inline]
    fn lrfu_touch(&mut self, key: (u16, u16), weight: f32, advance_clk: bool) -> f32 {
        if advance_clk {
            self.lrfu_scale *= LRFU_EXP_STEP;
            if self.lrfu_scale > 1e15f32 {
                const INV: f32 = 1e-15f32;
                self.lrfu_scale *= INV;
                for v in &mut self.lrfu_m {
                    *v *= INV;
                }
                for s in &mut self.slot4_score {
                    if s.is_finite() {
                        *s *= INV;
                    }
                }
                for s in &mut self.slot2_score {
                    if s.is_finite() {
                        *s *= INV;
                    }
                }
            }
        }
        let idx = self.lrfu_idx(key);
        let nv = self.lrfu_m[idx] + weight * self.lrfu_scale;
        self.lrfu_m[idx] = nv;
        if let Some(&sl) = self.vram_lru.peek(&key) {
            if sl < self.vram_lru_cap {
                self.slot4_score[sl] = nv;
            }
        } else if let Some(&sl2) = self.vram2_lru.as_ref().and_then(|v2| v2.peek(&key)) {
            if sl2 < self.e8p_lru_cap {
                self.slot2_score[sl2] = nv;
            }
        }
        nv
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
        unsafe {
            self.ctx.launch(
                self.ctx.k.evict_mxfp4_to_q3,
                (49152, 1, 1),
                (128, 1, 1),
                0,
                self.ctx.compute_stream,
                &mut args,
            )
        }
    }

    /// Reserve a Q3 destination slot for async `transfer_stream` eviction quantization (`4b -> Q3`).
    /// Pins `qsl` without exposing `vkey` in `vram2_lru` until `commit_q3_demote` runs after `h2d_ev`!
    fn reserve_q3_demote_slot(
        &mut self,
        vkey: (u16, u16),
        vscore: f32,
        protect: &[(u16, u16)],
    ) -> Option<((u16, u16), usize)> {
        if !self.q3_enabled || self.vram2_lru.as_ref().map_or(true, |v2| v2.contains(&vkey)) {
            return None;
        }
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
            for sl in 0..self.e8p_lru_cap {
                if self.slot2_busy[sl] == 0 {
                    let sc = self.slot2_score[sl];
                    if sc < best_sc {
                        best_sc = sc;
                        best_sl = sl;
                    }
                }
            }
            for &sl in &prot_slots[..n_ps] {
                self.slot2_busy[sl] &= !2;
            }
            if best_sl != usize::MAX && vscore >= best_sc {
                let qk = self.slot2_key[best_sl];
                let qsl = self.pop_vram2(&qk).unwrap();
                self.la_ready_keys.remove(&qk);
                self.was_evicted_from_vram.insert(qk);
                if let Some(ram) = self.ram_lru.as_mut() {
                    ram.promote(&qk);
                }
                Some(qsl)
            } else {
                None
            }
        };

        if let Some(qsl) = q3_slot_opt {
            self.pin_vram2(qsl);
            self.stats.q3_evict_quants += 1;
            Some((vkey, qsl))
        } else {
            None
        }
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
        if let Some((_, qsl)) = self.reserve_q3_demote_slot(vkey, vscore, protect) {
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
            for sl in 0..self.vram_lru_cap {
                if self.slot4_busy[sl] == 0 {
                    let sc = self.slot4_score[sl];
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
            let vscore = best_sc;

            // Selective Admission (Bypass): if incoming cold miss loses to coldest hot resident,
            // execute transiently in the 32-slot 4-bit bypass ring without evicting ANY hot expert!
            let n_tr4 = self.vram_cap.saturating_sub(self.vram_lru_cap);
            let q3_has_free = self.q3_enabled && !self.free_vram2.is_empty();
            if allow_bypass && n_tr4 > 0 && !q3_has_free {
                let kscore = self.lrfu_score(key);
                if kscore <= vscore {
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

            let vslot = self.pop_vram4(&vkey).unwrap();
            self.la_ready_keys.remove(&vkey);
            // Reserve Warm Q3 destination slot for async `transfer_stream` quantization (100% overlapped with compute!)
            let q3_commit = self.reserve_q3_demote_slot(vkey, vscore, protect);
            if q3_commit.is_none() {
                self.was_evicted_from_vram.insert(vkey);
                if let Some(ram) = self.ram_lru.as_mut() {
                    ram.promote(&vkey);
                }
            }
            let ev = self.record_compute_ev()?;
            return Ok((vslot, false, Some(ev), q3_commit));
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
            ram.get(&key).map(|e| (e.is_e8p, Arc::clone(&e.buf)))
        });
        if let Some((ram_is_e8p, src_buf)) = ram_hit_opt {
            if !ram_is_e8p || (self.e8p_enabled && !force_4bit) {
                let (vslot, is_transient, ev_bw, q3_commit) = if ram_is_e8p {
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
                        is_e8p: ram_is_e8p,
                        is_transient,
                        is_upgrade,
                        gpu_kicked: false,
                        event: None,
                        q3_demote_commit: q3_commit,
                    },
                );
                return Ok(true);
            }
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
        let ram_can_admit = if is_transient && use_e8p {
            false
        } else if let Some(ram) = self.ram_lru.as_ref() {
            if let Some(existing) = ram.peek(&key) {
                // Allow upgrading a 2-bit RAM entry to 4-bit MX4A when promoted!
                existing.is_e8p && !use_e8p
            } else if self.ram_used_bytes < self.ram_budget_bytes {
                is_decode || is_spillover
            } else if is_spillover || cnt >= 2 || is_transient {
                self.pick_ram_victim().map_or(true, |(_, vc)| cnt >= vc)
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

    /// Select top-10 experts with optional Batch-Aware & MTP-Confidence-Modulated PSR!
    /// When `mtp_margin` is `Some(delta_mtp)` (from MTP's l1 - l2 logit gap):
    ///   c_t = clip(delta_mtp / 5.30, 0, 1)^1.5
    ///   eff_delta = psr_delta_min + (psr_delta_max - psr_delta_min) * c_t
    ///   eff_protect_k = psr_protect_k - 1 (min 3) when c_t >= 0.85 (>99% confident token!)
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

        if !is_decode || !self.psr_enabled || self.psr_protect_k >= 10 {
            for i in 0..10 {
                chosen[i] = ids32[i] as u16;
                sigs[i] = sig32[i];
            }
        } else {
            let (eff_delta, pk) = if let Some(margin) = mtp_margin {
                let c_t = (margin / 5.30f32).clamp(0.0, 1.0).powf(1.5);
                let d = self.psr_delta_min + (self.psr_delta_max - self.psr_delta_min) * c_t;
                let pk_adj = if c_t >= 0.85 && self.psr_protect_k > 3 {
                    self.psr_protect_k - 1
                } else {
                    self.psr_protect_k
                };
                (d, pk_adj)
            } else {
                (self.psr_delta, self.psr_protect_k)
            };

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
                let in_batch = batch_chosen.map_or(false, |bs| {
                    let e = eid as usize;
                    e < 512 && ((bs[e >> 6] >> (e & 63)) & 1) != 0
                });
                let bonus = if in_batch || self.vram_lru.contains(&key) {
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
                    if re.is_e8p {
                        eff_delta * 0.80 * self.e8p_psr_scale
                    } else {
                        eff_delta * 0.80
                    }
                } else {
                    0.0
                };
                rem[j] = (sel32[idx] + bonus, eid, sig32[idx]);
            }
            rem[..rem_n].sort_by(|a, b| b.0.total_cmp(&a.0));
            for j in 0..(10 - pk) {
                chosen[pk + j] = rem[j].1;
                sigs[pk + j] = rem[j].2;
            }
            let mut subs = 0u64;
            for &c in &chosen[pk..10] {
                if !ids32[..10].iter().any(|&orig| orig as u16 == c) {
                    subs += 1;
                }
            }
            self.stats.psr_subs += subs;
        }

        let sum_w: f32 = sigs.iter().sum::<f32>() + 1e-20;
        let scale = 3.16f32 / sum_w;
        for w in &mut sigs {
            *w *= scale;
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
    pub fn start_fetch_async_ranked(&mut self, layer_idx: u16, eids: &[u16], min_ranks: &[u8]) -> Result<()> {
        self.poll_io_completions()?;
        let mut protect_buf = [(0u16, 0u16); 64];
        let n_prot = eids.len().min(64);
        for i in 0..n_prot {
            protect_buf[i] = (layer_idx, eids[i]);
        }
        let protect = &protect_buf[..n_prot];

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

    /// Overlap next chunk's NVMe/RAM loads with current chunk's GPU W1/W2 during Layer-Major Prefill!
    /// Protects `cur_chunk` from eviction so GPU kernels reading `cur_chunk` on `compute_stream` are 100% safe.
    pub fn prefetch_prefill_batch(&mut self, layer_idx: u16, next_chunk: &[u16], cur_chunk: &[u16]) -> Result<()> {
        self.poll_io_completions()?;
        let mut protect: Vec<(u16, u16)> = Vec::with_capacity(cur_chunk.len() + next_chunk.len());
        for &e in cur_chunk {
            protect.push((layer_idx, e));
        }
        for &e in next_chunk {
            protect.push((layer_idx, e));
        }
        for &eid in next_chunk.iter().take(12) {
            let key = (layer_idx, eid);
            if self.vram_lru.contains(&key) || self.inflight.contains_key(&key) {
                continue;
            }
            if self.free_staging.len() < 8 {
                break;
            }
            self.enqueue_load(key, &protect, false, false, 0, true, false)?;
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
    }
}
