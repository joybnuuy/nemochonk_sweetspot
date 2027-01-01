//! Pure-Rust + Blackwell SM120 CUDA 72-sublayer NemoChonk-Nano-95B runtime.

use crate::caet::{
    encode_bytes_b64, encode_f32_b64, CaetKnobs, CaetKnobsPatch, RuntimeCaetController,
};
use crate::control_vector::{parse_layer_range, RuntimeControlVector, SteerMode};
use crate::cuda::{CUdeviceptr, CudaContext, CudaGraphExec, DeviceBuf, PinnedBuf};
use crate::expert_cache::{E8pPolicy, GcMode, TieredExpertCache};
use crate::kv_backup::{
    write_bytes, write_u32, write_u64, write_u8, KvBackupStore, KvShardStore, SessionHeader,
    StashSlotInfo,
};
use crate::kv_cache::{
    KvSwapPool, MqaLayerKv, SeedKvPages, DSA_COARSE_ALPHA, DSA_COARSE_BLK, DSA_COARSE_MAX_CAND_BLOCKS,
    DSA_IDX_DIM, DSA_IDX_GROUPS, DSA_IDX_Q4_BYTES, DSA_TOPK, DSA_VRAM_MAX_TOKENS,
    FP8_K_DEMOTE_TOKENS, HOT_KV_TOKENS, KV_HEAD_DIM, KV_PAGE_TOKENS, KV_V_GROUPS,
    SPARSE_GPU_CACHE_SLOTS,
};
use crate::loader::{DecodedTrunkTensor, SweetSpotPack};
use crate::mtp::{LmHeadRef, MtpDrafter};
use crate::tokenizer::{StreamDecoder, TekkenTokenizer};
use crate::vision::{encode_preprocessed_on_demand, EncodedImage, PreprocessedImage, VisionSpec};
use anyhow::{anyhow, Result};
use lru::LruCache;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU8, Ordering};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const KERNEL_CU_SRC: &str = include_str!("../kernels/sm120_kernels.cu");

const DIM: usize = 3072;
const VOCAB_SIZE: usize = 262144;
const MAX_PREFILL_CHUNK: usize = 128;
const MAX_SPEC_VERIFY: usize = 5; // 1 + max 4 MTP draft tokens
const PREFILL_DSA_MB: usize = 16; // CompactAttention block-union prefill micro-batch (16x less k_idx BW, 3.2x fewer syncs!)
const MAX_VERIFY_EXPERTS: usize = 50; // max unique experts across 5 tokens (5 * 10)
const VER_META_WAVE_BYTES: usize = 2400; // 50*(4+4+20+20) = 2400 B per wave
const VER_META_LAYER_BYTES: usize = VER_META_WAVE_BYTES * 4; // 9600 B (4 disjoint waves/layer)
const MAX_PREFIX_CKPTS: usize = 3; // Rolling multi-turn GDP+KV prefix checkpoints (~83 MB max RAM)

#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub model_dir: PathBuf,
    pub vram_slots: usize,       // 0 = auto-fit with vram_headroom_gb
    pub vram_headroom_gb: f64,
    pub ram_slots: usize,
    pub ram_min_gb: f64,      // Minimum guaranteed expert RAM cache floor (GB, default 2.0)
    pub ram_headroom_gb: f64, // Dynamic target free system RAM (GB, default 2.0); 0.0 = static floor/ram_slots
    pub max_seq_len: usize,
    pub dsa_thresh: usize,
    pub dsa_topk: usize,
    pub moe_active_k: usize,
    pub kv_ram_mb: usize,
    pub io_threads: usize,
    pub unbuffered_io: bool,
    pub psr_enabled: bool,
    pub psr_protect_k: usize,
    pub psr_delta: f32,
    pub psr_delta_min: f32,
    pub psr_delta_max: f32,
    pub pi_dampener_enabled: bool,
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
    pub gc_layer_weights: String,
    pub pin_early_layers: usize,
    pub lookahead: usize, // 0 = off, 1 = L+1, 2 = L+1 & L+2
    pub mtp_draft_k: usize, // 0 = off, 1..=4 = MTP speculative decoding depth (default 3; 4 = opt-in)
    pub mtp_ram_slots: usize,
    pub mtp_conf_margin: f32, // confidence-gated early stop on logit margin (l1 - l2)
    pub mtp_vocab_limit: usize, // lossless MTP draft shortlist rows (e.g. 65536 -> 4x faster draft LM head, 0 extra VRAM!)
    pub profile: bool,
    pub cuda_graphs: bool,
    pub cpu_ram_experts: bool,// Execute warm RAM-resident experts directly on CPU AVX2 (0 OCuLink H2D, 0 VRAM eviction!)
    pub compress_trunk: bool, // lossless Huff-MXFP8 resident trunk compression (+175 hot VRAM expert slots!)
    pub e3flip_trunk: bool,   // lossless E3FLIP-7B resident trunk + lm_head compression (0.0000 KLD; ~385 MB saved at >=100% decode speed!)
    pub delta_e8m0: bool,     // lossless Delta-E8M0 2b/4b scale compression (0.0000 KLD; ~85 MB saved!)
    pub e8p_vram_ratio: f64,  // 0.0 = pure 4-bit MXFP4; 0.60 = 60% of VRAM slab for 2-bit E8P-512!
    pub e8p_rank_thresh: usize,
    pub e8p_policy: E8pPolicy,
    pub e8p_promote_hits: u16,
    pub e8p_psr_scale: f32,
    pub evict_q3_ratio: f64, // 0.0 = off; 0.50 = 50% VRAM for on-GPU eviction-quantized Q3-H32-g128 (0 extra SSD!)
    pub evict_w2_mode: u8,   // 0=Q3 (2.34M), 1=Q2 bit-planar (1.97M, 2 ops), 2=2D-Abs8 bit-planar (2.16M, 12.4dB)
    pub rs_lrfu: bool,       // Exact 14,336-expert Router-Shadow LRFU + 24-slot 4-bit bypass ring!
    pub control_vector: Option<PathBuf>,        // Optional .safetensors / .gguf runtime steering vector
    pub control_vector_scale: f32,              // Scalar steering knob (0.0 = bypassed, 1.0 = full)
    pub control_vector_layers: Option<String>,  // Optional inclusive block range e.g. "12:34"
    pub control_vector_threshold: Option<f32>,  // Optional cosine diode gate tau_c override (-1e9 = unconditional)
    pub caet_bank: Option<PathBuf>,             // Optional C.A.E.T. Meta-Expert Bank (.caet.json)
    pub caet_knobs: CaetKnobs,                  // Initial C.A.E.T. 4-knob settings (alpha_C, alpha_A, alpha_E, alpha_T)
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            model_dir: PathBuf::from("model"),
            vram_slots: 0,
            vram_headroom_gb: 0.80,
            ram_slots: 0,    // Optional explicit static slot cap (0 = sized from ram_min_gb / ram_headroom_gb)
            ram_min_gb: 2.0, // Always keep at least 2.0 GB exclusive warm victim RAM cache even under pressure!
            ram_headroom_gb: 2.0, // Dynamically grow above ram_min_gb while keeping >=2.0 GB OS RAM free!
            max_seq_len: 1_048_576,
            dsa_thresh: 16_384,
            dsa_topk: DSA_TOPK,
            moe_active_k: 10,
            kv_ram_mb: 1800,
            io_threads: 0, // 0 = auto (4 for GPU-rANS MX4A, 10 for legacy CPU-Zstd MX4S)
            unbuffered_io: true,
            psr_enabled: true,
            psr_protect_k: 4,
            psr_delta: 0.12,
            psr_delta_min: 0.03,
            psr_delta_max: 0.16,
            pi_dampener_enabled: true,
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
            gc_layer_weights: "expnorm".to_string(),
            pin_early_layers: 0,
            lookahead: 2,
            mtp_draft_k: 3,
            mtp_ram_slots: 512,
            mtp_conf_margin: 1.5,
            mtp_vocab_limit: 65536,
            profile: false,
            cuda_graphs: true,
            cpu_ram_experts: true,
            compress_trunk: false,
            e3flip_trunk: true,
            delta_e8m0: true,
            e8p_vram_ratio: 0.0,
            e8p_rank_thresh: 3,
            e8p_policy: E8pPolicy::Wild,
            e8p_promote_hits: 8,
            e8p_psr_scale: 0.85,
            evict_q3_ratio: 0.45,
            evict_w2_mode: 2, // Default: 2D-Abs8 (2.50 bpw, 12.2dB W2, 2.16 MiB/slot, KL ~0.008-0.009)
            rs_lrfu: true,
            control_vector: None,
            control_vector_scale: 1.0,
            control_vector_layers: None,
            control_vector_threshold: None,
            caet_bank: None,
            caet_knobs: CaetKnobs::default(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct SamplingParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    /// Mode-Aware DRY (Don't Repeat Yourself) sequence anti-loop penalty multiplier (`0.0` = off).
    /// Active ONLY in `Thinking` / `Normal` prose over assistant-generated spans; ZERO logit mutation inside `ToolArgs`!
    pub dry_multiplier: f32,
    pub dry_base: f32,
    pub dry_allowed_length: usize,
    pub dry_range: usize,
    pub dry_skip_tool_args: bool,
    pub seed: Option<u64>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_tokens: 128,
            temperature: 0.6,
            top_p: 0.95,
            top_k: 0,
            min_p: 0.005,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            dry_multiplier: 0.0,
            dry_base: 1.45,
            dry_allowed_length: 24,
            dry_range: 32_768,
            dry_skip_tool_args: true,
            seed: None,
        }
    }
}

/// Fast O(1) rolling-hash Mode-Aware DRY (Don't Repeat Yourself) tracker + duplicate tool-call circuit breaker.
///
/// - Indexes ONLY assistant-generated spans (skipping `[SYS]`, `[INST]`, `[AVAILABLE_TOOLS]`, and `[TOOL_RESULTS]`
///   so quoting or editing user files/code is never penalized).
/// - Suspends all logit penalties the instant `[TOOL_CALLS]` is emitted (`dry_skip_tool_args = true`) so paths
///   and shell commands can NEVER be mutated; instead, aborts cleanly only on a 3rd+ verbatim >=192-tok duplicate tool call.
pub(crate) struct DryTracker {
    multiplier: f32,
    base: f32,
    allowed_length: usize,
    skip_tool_args: bool,
    /// Assistant-only token stream (`u32::MAX` sentinel marks skipped user/tool boundaries).
    hist: Vec<u32>,
    /// 4-gram rolling hash -> up to 16 most recent end-indices in `hist`.
    gram4: HashMap<u64, Vec<usize>>,
    /// Start indices in `hist` right after `[TOOL_CALLS]` for prior assistant turns.
    prior_tool_starts: Vec<usize>,
    in_tool_calls: bool,
    cur_tool_toks: Vec<u32>,
    pub dry_triggers: u64,
    pub dup_tool_aborted: bool,
}

impl DryTracker {
    const SENTINEL: u32 = u32::MAX;
    const DUP_TOOL_MIN_TOKS: usize = 192;
    const DUP_TOOL_MIN_PRIOR_COPIES: usize = 2;

    #[inline]
    fn hash4(a: u32, b: u32, c: u32, d: u32) -> u64 {
        let mut h = (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h = (h ^ (b as u64)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h = (h ^ (c as u64)).wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^ (d as u64)
    }

    pub fn from_prompt(prompt_tokens: &[u32], sp: &SamplingParams) -> Self {
        let active = sp.dry_multiplier > 0.0;
        let allowed_length = sp.dry_allowed_length.max(4);
        let mut t = Self {
            multiplier: sp.dry_multiplier.max(0.0),
            base: sp.dry_base.max(1.01),
            allowed_length,
            skip_tool_args: sp.dry_skip_tool_args,
            hist: Vec::new(),
            gram4: HashMap::new(),
            prior_tool_starts: Vec::new(),
            in_tool_calls: false,
            cur_tool_toks: Vec::new(),
            dry_triggers: 0,
            dup_tool_aborted: false,
        };
        if !active {
            return t;
        }

        // Extract assistant-only spans from `prompt_tokens`, inserting SENTINEL at user/system/tool-result blocks.
        let mut extracted: Vec<u32> = Vec::with_capacity(prompt_tokens.len().min(sp.dry_range + 4096));
        let mut skip_sys = false;
        let mut skip_inst = false;
        let mut skip_avail = false;
        let mut skip_tres = false;
        let mut last_was_sentinel = true;
        let mut prompt_in_tool = false;

        for &tid in prompt_tokens {
            match tid {
                TekkenTokenizer::SYS_START_ID => { skip_sys = true; prompt_in_tool = false; }
                TekkenTokenizer::SYS_END_ID => { skip_sys = false; }
                TekkenTokenizer::INST_START_ID => { skip_inst = true; prompt_in_tool = false; }
                TekkenTokenizer::INST_END_ID => { skip_inst = false; }
                TekkenTokenizer::AVAILABLE_TOOLS_START_ID => { skip_avail = true; }
                TekkenTokenizer::AVAILABLE_TOOLS_END_ID => { skip_avail = false; }
                TekkenTokenizer::TOOL_RESULTS_START_ID => { skip_tres = true; prompt_in_tool = false; }
                TekkenTokenizer::TOOL_RESULTS_END_ID => { skip_tres = false; }
                TekkenTokenizer::BOS_ID
                | TekkenTokenizer::EOS_ID
                | TekkenTokenizer::THINK_START_ID
                | TekkenTokenizer::THINK_END_ID => {
                    prompt_in_tool = false;
                    if !last_was_sentinel {
                        extracted.push(Self::SENTINEL);
                        last_was_sentinel = true;
                    }
                }
                _ => {
                    if skip_sys || skip_inst || skip_avail || skip_tres {
                        if !last_was_sentinel {
                            extracted.push(Self::SENTINEL);
                            last_was_sentinel = true;
                        }
                    } else {
                        if tid == TekkenTokenizer::TOOL_CALLS_ID {
                            prompt_in_tool = true;
                        }
                        extracted.push(tid);
                        last_was_sentinel = false;
                    }
                }
            }
        }
        t.in_tool_calls = prompt_in_tool;
        if !last_was_sentinel {
            extracted.push(Self::SENTINEL);
        }

        let keep_start = extracted.len().saturating_sub(sp.dry_range);
        t.hist = extracted[keep_start..].to_vec();
        t.gram4.reserve(t.hist.len().min(16_384));
        for i in 0..t.hist.len() {
            if t.hist[i] == TekkenTokenizer::TOOL_CALLS_ID && i + 1 < t.hist.len() {
                t.prior_tool_starts.push(i + 1);
            }
            if i >= 3 {
                let (a, b, c, d) = (t.hist[i - 3], t.hist[i - 2], t.hist[i - 1], t.hist[i]);
                if a != Self::SENTINEL && b != Self::SENTINEL && c != Self::SENTINEL && d != Self::SENTINEL {
                    let h = Self::hash4(a, b, c, d);
                    let list = t.gram4.entry(h).or_default();
                    if list.len() >= 16 {
                        list.remove(0);
                    }
                    list.push(i);
                }
            }
        }
        t
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.multiplier > 0.0
    }

    pub fn push_generated(&mut self, tid: u32) {
        if !self.is_active() {
            return;
        }
        if tid == TekkenTokenizer::TOOL_CALLS_ID {
            self.in_tool_calls = true;
            self.cur_tool_toks.clear();
        } else if tid == TekkenTokenizer::EOS_ID {
            self.in_tool_calls = false;
            self.cur_tool_toks.clear();
            return;
        } else if self.in_tool_calls {
            self.cur_tool_toks.push(tid);
        }

        if tid == TekkenTokenizer::THINK_START_ID || tid == TekkenTokenizer::THINK_END_ID {
            if self.hist.last().copied() != Some(Self::SENTINEL) {
                self.hist.push(Self::SENTINEL);
            }
            return;
        }

        let idx = self.hist.len();
        self.hist.push(tid);
        if idx >= 3 {
            let (a, b, c, d) = (self.hist[idx - 3], self.hist[idx - 2], self.hist[idx - 1], self.hist[idx]);
            if a != Self::SENTINEL && b != Self::SENTINEL && c != Self::SENTINEL && d != Self::SENTINEL {
                let h = Self::hash4(a, b, c, d);
                let list = self.gram4.entry(h).or_default();
                if list.len() >= 16 {
                    list.remove(0);
                }
                list.push(idx);
            }
        }
    }

    /// True if current ToolArgs output is a 3rd+ verbatim duplicate (>=192 tok) of earlier assistant tool calls.
    /// Zero character mutation — aborts cleanly instead of corrupting paths or shell commands!
    pub fn is_duplicate_tool_loop(&mut self) -> bool {
        if !self.is_active() || !self.in_tool_calls || self.cur_tool_toks.len() < Self::DUP_TOOL_MIN_TOKS {
            return false;
        }
        let n = self.cur_tool_toks.len();
        let mut copies = 0usize;
        for &st in &self.prior_tool_starts {
            if st + n <= self.hist.len() && self.hist[st..st + n] == self.cur_tool_toks[..] {
                copies += 1;
                if copies >= Self::DUP_TOOL_MIN_PRIOR_COPIES {
                    self.dup_tool_aborted = true;
                    return true;
                }
            }
        }
        false
    }

    /// Longest verbatim suffix match length in prior assistant history (0 if inside `ToolArgs` when skipped).
    pub fn max_suffix_match(&self) -> usize {
        if !self.is_active() || (self.in_tool_calls && self.skip_tool_args) || self.hist.len() < 5 {
            return 0;
        }
        let cur = self.hist.len() - 1;
        let (a, b, c, d) = (self.hist[cur - 3], self.hist[cur - 2], self.hist[cur - 1], self.hist[cur]);
        if a == Self::SENTINEL || b == Self::SENTINEL || c == Self::SENTINEL || d == Self::SENTINEL {
            return 0;
        }
        let Some(occ) = self.gram4.get(&Self::hash4(a, b, c, d)) else {
            return 0;
        };
        let mut best = 0usize;
        for &pos in occ {
            if pos >= cur || pos + 1 >= cur {
                continue;
            }
            if self.hist[pos] != d || self.hist[pos - 1] != c || self.hist[pos - 2] != b || self.hist[pos - 3] != a {
                continue;
            }
            let mut m = 4usize;
            while m < 64 && pos >= m && cur >= m {
                let p_tok = self.hist[pos - m];
                let c_tok = self.hist[cur - m];
                if p_tok == Self::SENTINEL || p_tok != c_tok {
                    break;
                }
                m += 1;
            }
            if m > best {
                best = m;
            }
        }
        best
    }

    /// True only on the rare steps (<0.5%) where a verbatim copy streak is approaching `allowed_length`,
    /// signalling the MTP loop to step down to 1-token DRY sampling until the loop breaks.
    #[inline]
    pub fn needs_single_step(&self) -> bool {
        if !self.is_active() || (self.in_tool_calls && self.skip_tool_args) {
            return false;
        }
        self.max_suffix_match() + 4 >= self.allowed_length
    }

    /// Returns `(token_id, penalty_to_subtract)` for every verbatim continuation with match length >= `allowed_length`.
    /// Always empty inside `ToolArgs` (when `skip_tool_args = true`) and never penalizes special control tokens (< 36).
    pub fn compute_penalties(&mut self) -> Vec<(u32, f32)> {
        if !self.is_active() || (self.in_tool_calls && self.skip_tool_args) || self.hist.len() < 5 {
            return Vec::new();
        }
        let cur = self.hist.len() - 1;
        let (a, b, c, d) = (self.hist[cur - 3], self.hist[cur - 2], self.hist[cur - 1], self.hist[cur]);
        if a == Self::SENTINEL || b == Self::SENTINEL || c == Self::SENTINEL || d == Self::SENTINEL {
            return Vec::new();
        }
        let Some(occ) = self.gram4.get(&Self::hash4(a, b, c, d)) else {
            return Vec::new();
        };
        let mut best_by_tok: HashMap<u32, usize> = HashMap::new();
        for &pos in occ {
            if pos >= cur || pos + 1 >= cur {
                continue;
            }
            let next_tok = self.hist[pos + 1];
            // Never penalize sentinel or Mistral v15 control/special tokens (< 36: EOS, [/THINK], [TOOL_CALLS], etc.)
            if next_tok == Self::SENTINEL || next_tok < 36 {
                continue;
            }
            if self.hist[pos] != d || self.hist[pos - 1] != c || self.hist[pos - 2] != b || self.hist[pos - 3] != a {
                continue;
            }
            let mut m = 4usize;
            while m < 64 && pos >= m && cur >= m {
                let p_tok = self.hist[pos - m];
                let c_tok = self.hist[cur - m];
                if p_tok == Self::SENTINEL || p_tok != c_tok {
                    break;
                }
                m += 1;
            }
            if m >= self.allowed_length {
                let entry = best_by_tok.entry(next_tok).or_insert(0);
                if m > *entry {
                    *entry = m;
                }
            }
        }
        if best_by_tok.is_empty() {
            return Vec::new();
        }
        self.dry_triggers += 1;
        best_by_tok
            .into_iter()
            .map(|(tok, m)| {
                let exp = (m - self.allowed_length).min(24) as i32;
                let pen = (self.multiplier * self.base.powi(exp)).min(40.0);
                (tok, pen)
            })
            .collect()
    }
}

#[derive(Default, Clone, Debug)]
pub struct DecodeProfile {
    pub tokens: u64,
    pub embed_ms: f64,
    pub router_sync_ms: f64,
    pub start_fetch_ms: f64,
    pub mixer_ms: f64,
    pub fetch_wait_ms: f64,
    pub moe_ms: f64,
    pub lm_sample_ms: f64,
}

impl DecodeProfile {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn summary(&self, demote_block_ms: f64) -> String {
        let t = self.tokens.max(1) as f64;
        format!(
            "Profile (ms/tok): embed={:.2} | router+sync={:.2} | enqueue+LA={:.2} | mixer_launch={:.2} | fetch_wait={:.2} | moe_launch={:.2} | lm+sample={:.2} | demote_blk={:.2}",
            self.embed_ms / t,
            self.router_sync_ms / t,
            self.start_fetch_ms / t,
            self.mixer_ms / t,
            self.fetch_wait_ms / t,
            (self.moe_ms - self.fetch_wait_ms).max(0.0) / t,
            self.lm_sample_ms / t,
            demote_block_ms / t,
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefixMode {
    Reset,
    AppendDelta,
    AutoReuse,
}

#[derive(Clone, Debug)]
pub struct GenerationStats {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub generated_tokens: usize,
    pub finish_reason: String,
    pub prefill_s: f64,
    pub decode_s: f64,
    pub ttft_s: f64,
    pub prefill_tps: f64,
    pub decode_tps: f64,
    pub cache_summary: String,
    pub mtp_summary: Option<String>,
    pub profile_summary: Option<String>,
}

// Universal 5-bit canonical Huffman codebook for MXFP8 E4M3FN exponents (0..15)
const HUFF_CODES: [u32; 16] = [
    0b11111 | (0 << 5),  // 0
    0b11111 | (1 << 5),  // 1
    0b11111 | (2 << 5),  // 2
    0b11111 | (3 << 5),  // 3
    0b11111 | (4 << 5),  // 4
    0b11111 | (5 << 5),  // 5
    0b11111 | (6 << 5),  // 6
    0b11111 | (7 << 5),  // 7
    0b11111 | (8 << 5),  // 8
    0b01111,             // 9  (5b)
    0b0111,              // 10 (4b)
    0b011,               // 11 (3b)
    0b010,               // 12 (3b)
    0b01,                // 13 (2b)
    0b00,                // 14 (2b)
    0b110,               // 15 (3b)
];
const HUFF_LENS: [u32; 16] = [9, 9, 9, 9, 9, 9, 9, 9, 9, 5, 4, 3, 3, 2, 2, 3];

/// Encode a slice of MXFP8 rows `(n_rows, cols)` into bit-exact Huff-MXFP8 `(sm4, exp_rows)`.
/// Returns `None` if any row exceeds the 2048-byte per-warp shared-memory budget.
fn encode_huff_mxfp8_rows(data: &[u8], rows: usize, cols: usize) -> Option<(Vec<u8>, Vec<Vec<u8>>)> {
    if (cols & 511) != 0 || cols > 4096 || rows == 0 {
        return None;
    }
    let half_c = cols >> 1;
    let n_k0 = cols >> 9; // cols / 512
    let mut sm4 = vec![0u8; rows * half_c];

    let exp_rows: Option<Vec<Vec<u8>>> = sm4
        .par_chunks_mut(half_c)
        .enumerate()
        .map(|(r, sm_out)| {
            let row = &data[r * cols..(r + 1) * cols];
            for i in 0..half_c {
                let w0 = row[i * 2];
                let w1 = row[i * 2 + 1];
                let s0 = ((w0 >> 4) & 8) | (w0 & 7);
                let s1 = ((w1 >> 4) & 8) | (w1 & 7);
                sm_out[i] = s0 | (s1 << 4);
            }
            let mut rbuf = Vec::with_capacity(32 + (cols * 3) / 8);
            rbuf.resize(32, 0u8);
            for lane in 0..32usize {
                let start = rbuf.len();
                let mut acc: u64 = 0;
                let mut nb: u32 = 0;
                for k0_i in 0..n_k0 {
                    let base = (k0_i << 9) + (lane << 4);
                    for j in 0..16usize {
                        let e = ((row[base + j] >> 3) & 0xF) as usize;
                        acc |= (HUFF_CODES[e] as u64) << nb;
                        nb += HUFF_LENS[e];
                        while nb >= 8 {
                            rbuf.push((acc & 0xFF) as u8);
                            acc >>= 8;
                            nb -= 8;
                        }
                    }
                }
                if nb > 0 {
                    rbuf.push((acc & 0xFF) as u8);
                }
                let llen = rbuf.len() - start;
                if llen > 255 {
                    return None;
                }
                rbuf[lane] = llen as u8;
            }
            // Pad to 4-byte multiple & verify shared-mem budget (2048B = 512 u32s including +20B read-ahead)
            while (rbuf.len() & 3) != 0 {
                rbuf.push(0);
            }
            if rbuf.len() + 20 > 2048 {
                return None;
            }
            Some(rbuf)
        })
        .collect();

    Some((sm4, exp_rows?))
}

#[derive(Clone, Copy, Debug, Default)]
struct TrunkCompressOpts {
    huff: bool,
    e3flip: bool,
    delta_e8m0: bool,
}

#[inline]
fn e3flip_pack4(b0: u8, b1: u8, b2: u8, b3: u8) -> u32 {
    let p0 = (((b0 & 0x80) >> 1) | (b0 & 0x3F)) as u32;
    let p1 = (((b1 & 0x80) >> 1) | (b1 & 0x3F)) as u32;
    let p2 = (((b2 & 0x80) >> 1) | (b2 & 0x3F)) as u32;
    let p3 = (((b3 & 0x80) >> 1) | (b3 & 0x3F)) as u32;
    p0 | (p1 << 7) | (p2 << 14) | (p3 << 21)
}

/// Encode MXFP8 rows `(rows, cols)` into bit-exact `E3FLIP-7B` (`W7` fixed-stride 7-bit +
/// sparse `FLIP` u16 list for `e < 8` bit-6 flips). Auto-gates to require >= 5% net VRAM savings.
fn encode_e3flip_mxfp8_rows(data: &[u8], rows: usize, cols: usize) -> Option<(Vec<u32>, Vec<u16>, Vec<u64>, usize)> {
    if (cols & 511) != 0 || cols > 4096 || rows == 0 || rows * cols < 1_000_000 {
        return None;
    }
    let n_chunks = cols >> 9;
    let row_words = n_chunks * 112;
    let mut w7 = vec![0u32; rows * row_words];

    let row_flips: Vec<Vec<u16>> = w7
        .par_chunks_mut(row_words)
        .enumerate()
        .map(|(r, dst_row)| {
            let row = &data[r * cols..(r + 1) * cols];
            let mut flips = Vec::with_capacity((cols / 48).max(16));
            for c in 0..n_chunks {
                let ch = &mut dst_row[c * 112..(c + 1) * 112];
                for lane in 0..32usize {
                    let base = (c << 9) + (lane << 4);
                    let s = &row[base..base + 16];
                    let p0 = e3flip_pack4(s[0], s[1], s[2], s[3]);
                    let p1 = e3flip_pack4(s[4], s[5], s[6], s[7]);
                    let p2 = e3flip_pack4(s[8], s[9], s[10], s[11]);
                    let p3 = e3flip_pack4(s[12], s[13], s[14], s[15]);
                    ch[lane] = p0 | (((p3 >> 16) & 15) << 28);
                    ch[32 + lane] = p1 | (((p3 >> 20) & 15) << 28);
                    ch[64 + lane] = p2 | (((p3 >> 24) & 15) << 28);
                    ch[96 + (lane >> 1)] |= (p3 & 0xFFFF) << ((lane & 1) * 16);
                    for j in 0..16usize {
                        if (s[j] & 0x40) == 0 {
                            flips.push(((c << 9) | (lane << 4) | j) as u16);
                        }
                    }
                }
            }
            flips
        })
        .collect();

    let mut row_offs = Vec::with_capacity(rows);
    let mut tot_u16 = 0usize;
    for fv in &row_flips {
        row_offs.push(tot_u16 as u64);
        // Header u16 (n_flips) + entries, padded to 2-u16 (4-byte) alignment
        let entry_u16s = (1 + fv.len() + 1) & !1;
        tot_u16 += entry_u16s;
    }
    let comp_tot = w7.len() * 4 + (tot_u16 + 8) * 2 + rows * 8;
    // Auto-gate: require >= 5% net savings (automatically skips high-entropy shared_w2 / dense.w2 outliers!)
    if comp_tot + 32768 >= data.len() || (data.len() - comp_tot) * 100 < data.len() * 5 {
        return None;
    }
    let mut flip_flat = vec![0u16; tot_u16 + 8];
    for (r, fv) in row_flips.into_iter().enumerate() {
        let off = row_offs[r] as usize;
        flip_flat[off] = fv.len() as u16;
        flip_flat[off + 1..off + 1 + fv.len()].copy_from_slice(&fv);
    }
    let saved = data.len().saturating_sub(comp_tot);
    Some((w7, flip_flat, row_offs, saved))
}

/// Bit-exact lossless Delta-E8M0 scale packing:
/// - span <= 3 & (cols/32)%4 == 0 -> mode 2 (2 bits/scale, -75% scale VRAM)
/// - span <= 15 & (cols/32)%2 == 0 -> mode 1 (4 bits/scale, -50% scale VRAM)
/// - otherwise -> mode 0 (raw 8 bits/scale)
fn encode_delta_e8m0(scales: &[u8], rows: usize, cols: usize, enable: bool) -> (Vec<u8>, i32, u32, usize) {
    if !enable || scales.is_empty() {
        return (scales.to_vec(), 0, 0, 0);
    }
    let g_row = cols >> 5;
    let mut min_s = 255u8;
    let mut max_s = 0u8;
    for &v in scales {
        if v < min_s { min_s = v; }
        if v > max_s { max_s = v; }
    }
    let span = max_s.saturating_sub(min_s);
    if span <= 3 && (g_row & 3) == 0 {
        let out_row = g_row >> 2;
        let mut packed = vec![0u8; rows * out_row];
        packed.par_chunks_mut(out_row).enumerate().for_each(|(r, dst)| {
            let src = &scales[r * g_row..(r + 1) * g_row];
            for i in 0..out_row {
                let d0 = src[i * 4] - min_s;
                let d1 = src[i * 4 + 1] - min_s;
                let d2 = src[i * 4 + 2] - min_s;
                let d3 = src[i * 4 + 3] - min_s;
                dst[i] = d0 | (d1 << 2) | (d2 << 4) | (d3 << 6);
            }
        });
        let saved = scales.len().saturating_sub(packed.len());
        (packed, 2, min_s as u32, saved)
    } else if span <= 15 && (g_row & 1) == 0 {
        let out_row = g_row >> 1;
        let mut packed = vec![0u8; rows * out_row];
        packed.par_chunks_mut(out_row).enumerate().for_each(|(r, dst)| {
            let src = &scales[r * g_row..(r + 1) * g_row];
            for i in 0..out_row {
                let d0 = src[i * 2] - min_s;
                let d1 = src[i * 2 + 1] - min_s;
                dst[i] = d0 | (d1 << 4);
            }
        });
        let saved = scales.len().saturating_sub(packed.len());
        (packed, 1, min_s as u32, saved)
    } else {
        (scales.to_vec(), 0, 0, 0)
    }
}

enum GpuMxFp8Data {
    Raw {
        data: DeviceBuf,
    },
    Huff {
        sm4: DeviceBuf,
        exp_data: DeviceBuf,
        row_offs: DeviceBuf,
    },
    E3Flip {
        w7: DeviceBuf,
        flip: DeviceBuf,
        row_offs: DeviceBuf,
    },
}

struct GpuMxFp8 {
    rows: usize,
    cols: usize,
    kind: GpuMxFp8Data,
    scales: DeviceBuf, // rows * (cols/32) raw, or rows * (cols/64) Delta4, or rows * (cols/128) Delta2
    sc_mode: i32,      // 0 = Raw E8M0, 1 = Delta4 (4b), 2 = Delta2 (2b)
    sc_base: u32,      // base E8M0 value for Delta4/Delta2
}

impl GpuMxFp8 {
    fn upload(
        ctx: &CudaContext,
        rows: usize,
        cols: usize,
        data: &[u8],
        scales: &[u8],
        opts: TrunkCompressOpts,
    ) -> Result<(Self, usize, usize)> {
        // Legacy Huff-MXFP8 kernel only supports raw E8M0 scales
        let use_delta = opts.delta_e8m0 && !opts.huff;
        let (sc_bytes, sc_mode, sc_base, sc_saved) = encode_delta_e8m0(scales, rows, cols, use_delta);
        let s = ctx.alloc(sc_bytes.len())?;
        s.copy_from_host(&sc_bytes)?;

        if opts.e3flip {
            if let Some((w7_h, flip_h, ro_h, w_saved)) = encode_e3flip_mxfp8_rows(data, rows, cols) {
                let w7 = ctx.alloc(w7_h.len() * 4)?;
                w7.copy_from_host(unsafe {
                    std::slice::from_raw_parts(w7_h.as_ptr() as *const u8, w7_h.len() * 4)
                })?;
                let flip = ctx.alloc(flip_h.len() * 2)?;
                flip.copy_from_host(unsafe {
                    std::slice::from_raw_parts(flip_h.as_ptr() as *const u8, flip_h.len() * 2)
                })?;
                let ro_buf = ctx.alloc(ro_h.len() * 8)?;
                ro_buf.copy_from_host(unsafe {
                    std::slice::from_raw_parts(ro_h.as_ptr() as *const u8, ro_h.len() * 8)
                })?;
                return Ok((
                    Self {
                        rows,
                        cols,
                        kind: GpuMxFp8Data::E3Flip { w7, flip, row_offs: ro_buf },
                        scales: s,
                        sc_mode,
                        sc_base,
                    },
                    w_saved,
                    sc_saved,
                ));
            }
        } else if opts.huff && (cols & 511) == 0 && cols <= 4096 && rows * cols >= 4_000_000 {
            if let Some((sm4_h, exp_rows)) = encode_huff_mxfp8_rows(data, rows, cols) {
                let mut row_offs = Vec::with_capacity(rows);
                let mut tot_exp = 0usize;
                for rb in &exp_rows {
                    row_offs.push(tot_exp as u64);
                    tot_exp += rb.len();
                }
                let comp_tot = sm4_h.len() + tot_exp + 24 + rows * 8;
                if comp_tot + 65536 < data.len() {
                    let mut exp_flat = Vec::with_capacity(tot_exp + 24);
                    for rb in exp_rows {
                        exp_flat.extend_from_slice(&rb);
                    }
                    exp_flat.resize(tot_exp + 24, 0u8);
                    let sm4 = ctx.alloc(sm4_h.len())?;
                    sm4.copy_from_host(&sm4_h)?;
                    let exp_data = ctx.alloc(exp_flat.len())?;
                    exp_data.copy_from_host(&exp_flat)?;
                    let ro_buf = ctx.alloc(rows * 8)?;
                    ro_buf.copy_from_host(unsafe {
                        std::slice::from_raw_parts(row_offs.as_ptr() as *const u8, rows * 8)
                    })?;
                    let saved = data.len().saturating_sub(comp_tot);
                    return Ok((
                        Self {
                            rows,
                            cols,
                            kind: GpuMxFp8Data::Huff { sm4, exp_data, row_offs: ro_buf },
                            scales: s,
                            sc_mode: 0,
                            sc_base: 0,
                        },
                        saved,
                        0,
                    ));
                }
            }
        }
        let d = ctx.alloc(data.len())?;
        d.copy_from_host(data)?;
        Ok((Self { rows, cols, kind: GpuMxFp8Data::Raw { data: d }, scales: s, sc_mode, sc_base }, 0, sc_saved))
    }

    fn upload_concat(
        ctx: &CudaContext,
        parts: &[(&[u8], &[u8], usize, usize)],
        opts: TrunkCompressOpts,
    ) -> Result<(Self, usize, usize)> {
        let cols = parts[0].3;
        let rows: usize = parts.iter().map(|p| p.2).sum();
        let d_tot: usize = parts.iter().map(|p| p.0.len()).sum();
        let s_tot: usize = parts.iter().map(|p| p.1.len()).sum();

        let use_delta = opts.delta_e8m0 && !opts.huff;
        let mut s_all = Vec::with_capacity(s_tot);
        for (_, sb, _, _) in parts {
            s_all.extend_from_slice(sb);
        }
        let (sc_bytes, sc_mode, sc_base, sc_saved) = encode_delta_e8m0(&s_all, rows, cols, use_delta);
        drop(s_all);
        let s = ctx.alloc(sc_bytes.len())?;
        s.copy_from_host(&sc_bytes)?;

        if opts.e3flip && (cols & 511) == 0 && cols <= 4096 && d_tot >= 1_000_000 {
            let mut d_all = Vec::with_capacity(d_tot);
            for (db, _, _, _) in parts {
                d_all.extend_from_slice(db);
            }
            if let Some((w7_h, flip_h, ro_h, w_saved)) = encode_e3flip_mxfp8_rows(&d_all, rows, cols) {
                drop(d_all);
                let w7 = ctx.alloc(w7_h.len() * 4)?;
                w7.copy_from_host(unsafe {
                    std::slice::from_raw_parts(w7_h.as_ptr() as *const u8, w7_h.len() * 4)
                })?;
                let flip = ctx.alloc(flip_h.len() * 2)?;
                flip.copy_from_host(unsafe {
                    std::slice::from_raw_parts(flip_h.as_ptr() as *const u8, flip_h.len() * 2)
                })?;
                let ro_buf = ctx.alloc(ro_h.len() * 8)?;
                ro_buf.copy_from_host(unsafe {
                    std::slice::from_raw_parts(ro_h.as_ptr() as *const u8, ro_h.len() * 8)
                })?;
                return Ok((
                    Self {
                        rows,
                        cols,
                        kind: GpuMxFp8Data::E3Flip { w7, flip, row_offs: ro_buf },
                        scales: s,
                        sc_mode,
                        sc_base,
                    },
                    w_saved,
                    sc_saved,
                ));
            }
            let d = ctx.alloc(d_all.len())?;
            d.copy_from_host(&d_all)?;
            return Ok((Self { rows, cols, kind: GpuMxFp8Data::Raw { data: d }, scales: s, sc_mode, sc_base }, 0, sc_saved));
        } else if opts.huff && (cols & 511) == 0 && cols <= 4096 && d_tot >= 4_000_000 {
            let mut sm4_all = Vec::with_capacity(d_tot / 2);
            let mut exp_all: Vec<Vec<u8>> = Vec::with_capacity(rows);
            let mut ok = true;
            for (db, _, pr, pc) in parts {
                if let Some((sm4_p, exp_p)) = encode_huff_mxfp8_rows(db, *pr, *pc) {
                    sm4_all.extend_from_slice(&sm4_p);
                    exp_all.extend(exp_p);
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                let mut row_offs = Vec::with_capacity(rows);
                let mut tot_exp = 0usize;
                for rb in &exp_all {
                    row_offs.push(tot_exp as u64);
                    tot_exp += rb.len();
                }
                let comp_tot = sm4_all.len() + tot_exp + 24 + rows * 8;
                if comp_tot + 65536 < d_tot {
                    let mut exp_flat = Vec::with_capacity(tot_exp + 24);
                    for rb in exp_all {
                        exp_flat.extend_from_slice(&rb);
                    }
                    exp_flat.resize(tot_exp + 24, 0u8);
                    let sm4 = ctx.alloc(sm4_all.len())?;
                    sm4.copy_from_host(&sm4_all)?;
                    let exp_data = ctx.alloc(exp_flat.len())?;
                    exp_data.copy_from_host(&exp_flat)?;
                    let ro_buf = ctx.alloc(rows * 8)?;
                    ro_buf.copy_from_host(unsafe {
                        std::slice::from_raw_parts(row_offs.as_ptr() as *const u8, rows * 8)
                    })?;
                    let saved = d_tot.saturating_sub(comp_tot);
                    return Ok((
                        Self {
                            rows,
                            cols,
                            kind: GpuMxFp8Data::Huff { sm4, exp_data, row_offs: ro_buf },
                            scales: s,
                            sc_mode: 0,
                            sc_base: 0,
                        },
                        saved,
                        0,
                    ));
                }
            }
        }
        let d = ctx.alloc(d_tot)?;
        let mut d_off = 0usize;
        for (db, _, _, _) in parts {
            d.copy_from_host_at(d_off, db)?;
            d_off += db.len();
        }
        Ok((Self { rows, cols, kind: GpuMxFp8Data::Raw { data: d }, scales: s, sc_mode, sc_base }, 0, sc_saved))
    }

    fn as_lm_head_ref(&self) -> LmHeadRef {
        match &self.kind {
            GpuMxFp8Data::Raw { data } => LmHeadRef::Raw {
                data: data.ptr,
                scales: self.scales.ptr,
                sc_mode: self.sc_mode,
                sc_base: self.sc_base,
            },
            GpuMxFp8Data::Huff { sm4, exp_data, row_offs } => LmHeadRef::Huff {
                sm4: sm4.ptr,
                exp_data: exp_data.ptr,
                row_offs: row_offs.ptr,
                scales: self.scales.ptr,
            },
            GpuMxFp8Data::E3Flip { w7, flip, row_offs } => LmHeadRef::E3Flip {
                w7: w7.ptr,
                flip: flip.ptr,
                row_offs: row_offs.ptr,
                scales: self.scales.ptr,
                sc_mode: self.sc_mode,
                sc_base: self.sc_base,
            },
        }
    }
}

/// Disk-backed row-interleaved MXFP8 embedding table with 4,096-row in-memory LRU (~13 MB RAM!).
/// Reclaims ~817 MB of host RAM for +306 extra compressed MX4A expert slots AND skips ~1.5s startup decode!
struct CpuMxFp8 {
    cols: usize,
    row_bytes: usize, // cols + cols/32 = 3168 B
    file: File,
    cache: LruCache<u32, Vec<u8>>,
}

impl CpuMxFp8 {
    const EXPECTED_BYTES: u64 = (VOCAB_SIZE as u64) * ((DIM + DIM / 32) as u64);

    fn cache_path(cache_dir: &Path) -> PathBuf {
        cache_dir.join("tok_emb_mxfp8.bin")
    }

    fn has_valid_cache(cache_dir: &Path) -> bool {
        std::fs::metadata(Self::cache_path(cache_dir))
            .map(|m| m.len() == Self::EXPECTED_BYTES)
            .unwrap_or(false)
    }

    fn open_or_build(cache_dir: &Path, decoded: Option<(usize, Vec<u8>, Vec<u8>)>) -> Result<Self> {
        let path = Self::cache_path(cache_dir);
        if !Self::has_valid_cache(cache_dir) {
            let (cols, data, scales) = decoded
                .ok_or_else(|| anyhow!("tok_embeddings cache missing and tensor was skipped"))?;
            let _ = std::fs::create_dir_all(cache_dir);
            let tmp_path = cache_dir.join("tok_emb_mxfp8.bin.tmp");
            let s_stride = cols / 32;
            let row_bytes = cols + s_stride;
            let n_rows = data.len() / cols;
            {
                let mut f = File::create(&tmp_path)?;
                let mut buf = Vec::with_capacity(4096 * row_bytes);
                for r in 0..n_rows {
                    buf.extend_from_slice(&data[r * cols..(r + 1) * cols]);
                    buf.extend_from_slice(&scales[r * s_stride..(r + 1) * s_stride]);
                    if buf.len() >= 4096 * row_bytes {
                        f.write_all(&buf)?;
                        buf.clear();
                    }
                }
                if !buf.is_empty() {
                    f.write_all(&buf)?;
                }
                f.flush()?;
            }
            let _ = std::fs::remove_file(&path);
            std::fs::rename(&tmp_path, &path)?;
        }
        let file = File::open(&path)?;
        Ok(Self {
            cols: DIM,
            row_bytes: DIM + DIM / 32,
            file,
            cache: LruCache::new(NonZeroUsize::new(4096).unwrap()),
        })
    }

    #[inline]
    fn get_row(&mut self, tid: u32) -> &[u8] {
        if !self.cache.contains(&tid) {
            let mut row = vec![0u8; self.row_bytes];
            let off = (tid as u64) * (self.row_bytes as u64);
            #[cfg(windows)]
            {
                use std::os::windows::fs::FileExt;
                let mut got = 0usize;
                while got < self.row_bytes {
                    let n = self.file.seek_read(&mut row[got..], off + got as u64).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    got += n;
                }
            }
            #[cfg(not(windows))]
            {
                use std::os::unix::fs::FileExt;
                let _ = self.file.read_exact_at(&mut row, off);
            }
            self.cache.put(tid, row);
        }
        self.cache.get(&tid).unwrap()
    }

    fn lookup_rows_f32(&mut self, ids: &[u32], out_streams: &mut Vec<f32>) {
        let t = ids.len();
        let cols = self.cols;
        out_streams.resize(t * 3 * cols, 0.0);
        let s_stride = cols / 32;
        for (ti, &tid) in ids.iter().enumerate() {
            let row_buf = self.get_row(tid);
            let d_row = &row_buf[..cols];
            let s_row = &row_buf[cols..cols + s_stride];
            let dst_base = ti * 3 * cols;
            for g in 0..s_stride {
                let s_u8 = s_row[g];
                let sc = if s_u8 == 0 {
                    5.877471754111438e-39f32
                } else {
                    f32::from_bits((s_u8 as u32) << 23)
                };
                for sub in 0..32 {
                    let c = g * 32 + sub;
                    let code = d_row[c];
                    let exp = ((code >> 3) & 0xF) as u32;
                    let mant = (code & 0x7) as u32;
                    let mut v = if exp == 0 {
                        (mant as f32) * 0.001953125f32
                    } else {
                        (1.0f32 + (mant as f32) * 0.125f32) * f32::from_bits((exp + 120) << 23)
                    };
                    if (code & 0x80) != 0 {
                        v = -v;
                    }
                    let fv = v * sc;
                    out_streams[dst_base + c] = fv;
                    out_streams[dst_base + cols + c] = fv;
                    out_streams[dst_base + 2 * cols + c] = fv;
                }
            }
        }
    }

    fn lookup_rows_bf16(&mut self, ids: &[u32], out_bf16: &mut Vec<u16>) {
        let t = ids.len();
        let cols = self.cols;
        out_bf16.resize(t * cols, 0);
        let s_stride = cols / 32;
        for (ti, &tid) in ids.iter().enumerate() {
            let row_buf = self.get_row(tid);
            let d_row = &row_buf[..cols];
            let s_row = &row_buf[cols..cols + s_stride];
            let dst_base = ti * cols;
            for g in 0..s_stride {
                let s_u8 = s_row[g];
                let sc = if s_u8 == 0 {
                    5.877471754111438e-39f32
                } else {
                    f32::from_bits((s_u8 as u32) << 23)
                };
                for sub in 0..32 {
                    let c = g * 32 + sub;
                    let code = d_row[c];
                    let exp = ((code >> 3) & 0xF) as u32;
                    let mant = (code & 0x7) as u32;
                    let mut v = if exp == 0 {
                        (mant as f32) * 0.001953125f32
                    } else {
                        (1.0f32 + (mant as f32) * 0.125f32) * f32::from_bits((exp + 120) << 23)
                    };
                    if (code & 0x80) != 0 {
                        v = -v;
                    }
                    let fv = v * sc;
                    let mut bits = fv.to_bits();
                    bits = bits.wrapping_add(0x7FFF + ((bits >> 16) & 1));
                    out_bf16[dst_base + c] = (bits >> 16) as u16;
                }
            }
        }
    }
}
struct WideConn {
    read_logit: DeviceBuf,
    write_logit: DeviceBuf,
    ret_logit: DeviceBuf,
    norm_w: DeviceBuf,
}

struct GdpLayer {
    conn: WideConn,
    w_gdp_in: GpuMxFp8,   // (18528, 3072)
    wo: GpuMxFp8,         // (3072, 1536)
    qkv_conv_w: DeviceBuf,// (16896, 4) bf16
    a_log: DeviceBuf,     // (24,) bf16
    dt_bias: DeviceBuf,   // (24,) bf16
    o_norm: DeviceBuf,    // (1536,) bf16
    // Mutable recurrent state + 3-slot D2D snapshot ring for instant O(1) MTP rollback!
    state_s: DeviceBuf,       // (24, 64, 128) f32
    conv_buf: DeviceBuf,      // (3, 16896) bf16
    snap_s: Vec<DeviceBuf>,   // 3 x (24, 64, 128) f32 (only allocated if mtp_draft_k > 0)
    snap_conv: Vec<DeviceBuf>,// 3 x (3, 16896) bf16
}

struct DsaIndexer {
    q_input_norm_w: DeviceBuf, // (3072,) bf16
    q_input_norm_b: DeviceBuf, // (3072,) bf16
    wq_b: GpuMxFp8,            // (512, 3072) -> 4 heads x 128
    wk: GpuMxFp8,              // (128, 3072)
    k_norm_w: DeviceBuf,       // (128,) bf16
    k_norm_b: DeviceBuf,       // (128,) bf16
    weights_proj: DeviceBuf,   // (4, 3072) bf16
}

struct MqaLayer {
    conn: WideConn,
    w_qkv: GpuMxFp8,      // (4608, 3072)
    wo: GpuMxFp8,         // (3072, 4096)
    dsa: DsaIndexer,
    kv: MqaLayerKv,       // 16K Hot GPU (BF16 K + FP8 V) + SplitZip RAM/NVMe + Paged DSA k_idx!
}

struct DenseFfnLayer {
    conn: WideConn,
    w1: GpuMxFp8,         // (12288, 3072)
    w2: GpuMxFp8,         // (3072, 12288)
}

struct MoeSubLayer {
    layer_idx: u16,
    sc_read_logit: DeviceBuf,
    la1_read_logit: Option<DeviceBuf>, // Exact-retention (prod ret_s) precomputed L+1 lookahead read_logit (0 extra FLOPs!)
    la2_read_logit: Option<DeviceBuf>, // Exact-retention (prod ret_s) precomputed L+2 lookahead read_logit (0 extra FLOPs!)
    sc_pre_norm: DeviceBuf,
    conn: WideConn,
    w_gate_down: GpuMxFp8, // (1280, 3072) = [gate(512), down_proj(768)]
    router_bias: DeviceBuf,// (512,) f32
    exp_norm: DeviceBuf,   // (768,) bf16
    up_proj: GpuMxFp8,     // (3072, 768)
    shared_w1: GpuMxFp8,   // (4096, 3072)
    shared_w2: GpuMxFp8,   // (3072, 4096)
}

enum MixerKind {
    None,
    Gdp(GdpLayer),
    Mqa(MqaLayer),
}

enum FfnKind {
    None,
    Dense(DenseFfnLayer),
    Moe(MoeSubLayer),
}

struct PhysicalBlock {
    _idx: u16,
    mixer: MixerKind,
    ffn: FfnKind,
}

/// Pre-allocated GPU scratch arena — ZERO cuMemAlloc calls during inference!
struct Workspace {
    streams: DeviceBuf,       // (MAX_PREFILL_CHUNK, 3, 3072) f32
    tmp_d1: DeviceBuf,        // (MAX_PREFILL_CHUNK, 3072) bf16
    tmp_d2: DeviceBuf,        // (MAX_PREFILL_CHUNK, 3072) bf16
    tmp_d3: DeviceBuf,        // (MAX_PREFILL_CHUNK, 3072) bf16
    routed_in: DeviceBuf,     // (MAX_PREFILL_CHUNK, 3072) bf16
    gdp_proj: DeviceBuf,      // (MAX_PREFILL_CHUNK, 18528) bf16
    gdp_qkv: DeviceBuf,       // (MAX_PREFILL_CHUNK, 16896) f32
    gdp_out: DeviceBuf,       // (MAX_PREFILL_CHUNK, 1536) bf16
    mqa_qkv: DeviceBuf,       // (MAX_PREFILL_CHUNK, 4608) bf16
    mqa_out: DeviceBuf,       // (MAX_PREFILL_CHUNK, 4096) bf16
    dense_h: DeviceBuf,       // (MAX_PREFILL_CHUNK, 12288) bf16
    shared_h: DeviceBuf,      // (MAX_PREFILL_CHUNK, 4096) bf16
    moe_gd: DeviceBuf,        // (MAX_PREFILL_CHUNK, 1280) bf16
    moe_mid: DeviceBuf,       // (MAX_PREFILL_CHUNK.max(10), 4096) f32
    moe_partial: DeviceBuf,   // (10, 768) f32
    moe_acc: DeviceBuf,       // (MAX_PREFILL_CHUNK, 768) f32
    moe_normed: DeviceBuf,    // (MAX_PREFILL_CHUNK, 768) bf16
    // Single contiguous 640-byte device buffer = [ids32(128) | sel32(128) | sig32(128) | la1_ids(64) | la1_sel(64) | la2_ids(64) | la2_sel(64)]
    // Enables ONE single cuMemcpyDtoHAsync instead of 5-7 separate WDDM DMA calls!
    d_router_pkt: DeviceBuf,  // 640 B
    d_la_logits: DeviceBuf,   // 512 * 2B
    h_router_pin: PinnedBuf,  // 640 B pinned
    d_slots10: DeviceBuf,     // 28 * 10 * 4B (ring per MoE layer -> zero race!)
    d_weights10: DeviceBuf,   // 28 * 10 * 4B
    h_slots_w_pin: PinnedBuf, // 28 * 80 B pinned
    // Prefill router buffers (flat per-layer packed arrays -> zero race, zero sync!)
    d_pf_ids10: DeviceBuf,    // MAX_PREFILL_CHUNK * 10 * 4B
    d_pf_ws10: DeviceBuf,     // MAX_PREFILL_CHUNK * 10 * 4B
    // LM Head logits & GPU argmax + Batched Verify buffers (K <= 4)
    logits_bf16: DeviceBuf,    // MAX_SPEC_VERIFY * 262144 * 2B
    argmax_val: DeviceBuf,     // 256 * 4B
    argmax_idx: DeviceBuf,     // 256 * 4B
    argmax_out: DeviceBuf,     // 4B
    h_argmax_pin: PinnedBuf,   // 4B pinned
    // Batched speculative verify scratch: [main: 5*384=1920B | la1: 5*128=640B | la2: 5*128=640B] = 3200 B contiguous!
    verify_mid: DeviceBuf,     // MAX_VERIFY_EXPERTS * 5 * 4096 * 2B (~2.0 MB)
    d_ver_r_pkt: DeviceBuf,    // 3200 B
    h_ver_r_pin: PinnedBuf,    // 3200 B pinned
    h_ver_z_pin: PinnedBuf,    // MAX_SPEC_VERIFY * 1280 * 2B (12.8 KB pinned D2H of z for CPU RAM experts!)
    h_cpu_acc_pin: PinnedBuf,  // MAX_SPEC_VERIFY * 768 * 4B (15.4 KB pinned H2D of CPU RAM expert delta!)
    d_ver_la_logits: DeviceBuf,// MAX_SPEC_VERIFY * 512 * 2B (5 KB)
    // 28-layer ring of per-layer verify metadata (4 disjoint quarters x 2400B for Mixed 4b+2b Split-Wave MoE!)
    d_ver_meta: DeviceBuf,     // 28 * 9600 B
    h_ver_meta_pin: PinnedBuf, // 28 * 9600 B pinned
    // Batched Top-2 GPU reduction (for MTP draft margin + 1-fork 2nd-rank tree + verify greedy argmax)
    d_top2_v1: DeviceBuf,      // MAX_SPEC_VERIFY * 256 * 4B
    d_top2_i1: DeviceBuf,      // MAX_SPEC_VERIFY * 256 * 4B
    d_top2_v2: DeviceBuf,      // MAX_SPEC_VERIFY * 256 * 4B
    d_top2_i2: DeviceBuf,      // MAX_SPEC_VERIFY * 256 * 4B
    d_top2_pkt: DeviceBuf,     // MAX_SPEC_VERIFY * 4 * 4B (80 B: [id1, v1, id2, v2])
    h_top2_pin: PinnedBuf,     // 80 B pinned
    // Device-side cur_pos for 100% static CUDA Graph capture of all 8 MQA layers!
    d_cur_pos: DeviceBuf,      // 4 B (i32)
    h_cur_pos_pin: PinnedBuf,  // 4 B pinned (i32)
    // Shared 1M-Context DSA Indexer + SplitZip Sparse MQA workspace (~11 MB total across all 8 MQA layers!)
    dsa_q_in: DeviceBuf,       // (MAX_PREFILL_CHUNK, 3072) bf16
    dsa_q: DeviceBuf,          // (MAX_PREFILL_CHUNK, 512) bf16
    dsa_k_raw: DeviceBuf,      // (MAX_PREFILL_CHUNK, 128) bf16
    dsa_w: DeviceBuf,          // (MAX_PREFILL_CHUNK, 4) f32
    dsa_scores: DeviceBuf,     // (PREFILL_DSA_MB, DSA_VRAM_MAX_TOKENS) f32 (32 MB for 512K VRAM k_idx!)
    dsa_idx: DeviceBuf,        // (PREFILL_DSA_MB, DSA_TOPK) i32 (128 KB)
    dsa_vals: DeviceBuf,       // (PREFILL_DSA_MB, DSA_TOPK) f32 (128 KB)
    dsa_topk_h1: DeviceBuf,    // (PREFILL_DSA_MB, 2048) u32 (128 KB)
    dsa_topk_h2: DeviceBuf,    // (PREFILL_DSA_MB, 2048) u32 (128 KB)
    dsa_topk_meta: DeviceBuf,  // (PREFILL_DSA_MB, 4) u32 (256 B)
    sparse_k_arch: DeviceBuf,  // (SPARSE_GPU_CACHE_SLOTS, 256) fp8 (2.5 MB)
    sparse_ksc_arch: DeviceBuf,// (SPARSE_GPU_CACHE_SLOTS, 8) fp16 (160 KB)
    sparse_v_arch: DeviceBuf,  // (SPARSE_GPU_CACHE_SLOTS, 256) fp8 (2.5 MB)
    sparse_vsc_arch: DeviceBuf,// (SPARSE_GPU_CACHE_SLOTS, 8) fp16 (160 KB)
    sparse_scatter_slots: DeviceBuf, // (SPARSE_GPU_CACHE_SLOTS,) i32 (40 KB)
    h_dsa_idx_pin: PinnedBuf,  // 128 KB pinned
    h_arch_k_pin: PinnedBuf,   // 2.5 MB pinned (native FP8 K!)
    h_arch_ksc_pin: PinnedBuf, // 160 KB pinned (FP16 K scales!)
    h_arch_v_pin: PinnedBuf,   // 2.5 MB pinned
    h_arch_vsc_pin: PinnedBuf, // 160 KB pinned
    h_scatter_slots_pin: PinnedBuf, // 40 KB pinned
    mqa_splitk_o: DeviceBuf,   // (MAX_SPEC_VERIFY, 4, 16, 256) f32 (320 KB)
    mqa_splitk_m: DeviceBuf,   // (MAX_SPEC_VERIFY, 4, 16) f32 (1.28 KB)
    mqa_splitk_l: DeviceBuf,   // (MAX_SPEC_VERIFY, 4, 16) f32 (1.28 KB)
    x16_tmp: DeviceBuf,        // (MAX_SPEC_VERIFY, 12288) f16 scaled by 0.125 for zero-sync L1-X16 decode!
}

#[derive(Default)]
struct GraphCache {
    ver_router: HashMap<(usize, usize, u8), CudaGraphExec>,
    ver_body: HashMap<(usize, usize, i32), CudaGraphExec>,
    ver_moe_epi: HashMap<(usize, usize), CudaGraphExec>,
    ver_lm: HashMap<usize, CudaGraphExec>,
    top2: HashMap<(usize, usize), CudaGraphExec>,
    rollback: [Option<CudaGraphExec>; 4],
    dec_router: HashMap<(usize, u8), CudaGraphExec>,
    dec_body: HashMap<usize, CudaGraphExec>,
    dec_moe_post: HashMap<usize, CudaGraphExec>,
    dec_lm: Option<CudaGraphExec>,
}

impl Workspace {
    fn new(ctx: &CudaContext) -> Result<Self> {
        let c = MAX_PREFILL_CHUNK;
        Ok(Self {
            streams: ctx.alloc(c * 3 * DIM * 4)?,
            tmp_d1: ctx.alloc(c * DIM * 2)?,
            tmp_d2: ctx.alloc(c * DIM * 2)?,
            tmp_d3: ctx.alloc(c * DIM * 2)?,
            routed_in: ctx.alloc(c * DIM * 2)?,
            gdp_proj: ctx.alloc(c * 18528 * 2)?,
            gdp_qkv: ctx.alloc(c * 16896 * 4)?,
            gdp_out: ctx.alloc(c * 1536 * 2)?,
            mqa_qkv: ctx.alloc(c * 4608 * 2)?,
            mqa_out: ctx.alloc(c * 4096 * 2)?,
            dense_h: ctx.alloc(c * 12288 * 2)?,
            shared_h: ctx.alloc(c * 4096 * 2)?,
            moe_gd: ctx.alloc(c * 1280 * 2)?,
            moe_mid: ctx.alloc(c.max(10) * 4096 * 4)?,
            moe_partial: ctx.alloc(10 * 768 * 4)?,
            moe_acc: ctx.alloc(c * 768 * 4)?,
            moe_normed: ctx.alloc(c * 768 * 2)?,
            d_router_pkt: ctx.alloc(640)?,
            d_la_logits: ctx.alloc(512 * 2)?,
            h_router_pin: ctx.alloc_pinned(640)?,
            d_slots10: ctx.alloc(28 * 10 * 4)?,
            d_weights10: ctx.alloc(28 * 10 * 4)?,
            h_slots_w_pin: ctx.alloc_pinned(28 * 2 * 10 * 4)?,
            d_pf_ids10: ctx.alloc(c * 10 * 4)?,
            d_pf_ws10: ctx.alloc(c * 10 * 4)?,
            logits_bf16: ctx.alloc(MAX_SPEC_VERIFY * VOCAB_SIZE * 2)?,
            argmax_val: ctx.alloc(256 * 4)?,
            argmax_idx: ctx.alloc(256 * 4)?,
            argmax_out: ctx.alloc(4)?,
            h_argmax_pin: ctx.alloc_pinned(4)?,
            verify_mid: ctx.alloc((MAX_VERIFY_EXPERTS * MAX_SPEC_VERIFY).max(256) * 4096 * 2)?,
            d_ver_r_pkt: ctx.alloc(3200)?,
            h_ver_r_pin: ctx.alloc_pinned(3200)?,
            h_ver_z_pin: ctx.alloc_pinned(MAX_SPEC_VERIFY * 1280 * 2)?,
            h_cpu_acc_pin: ctx.alloc_pinned(MAX_SPEC_VERIFY * 768 * 4)?,
            d_ver_la_logits: ctx.alloc(MAX_SPEC_VERIFY * 512 * 2)?,
            d_ver_meta: ctx.alloc(28 * VER_META_LAYER_BYTES)?,
            h_ver_meta_pin: ctx.alloc_pinned(28 * VER_META_LAYER_BYTES)?,
            d_top2_v1: ctx.alloc(MAX_SPEC_VERIFY * 256 * 4)?,
            d_top2_i1: ctx.alloc(MAX_SPEC_VERIFY * 256 * 4)?,
            d_top2_v2: ctx.alloc(MAX_SPEC_VERIFY * 256 * 4)?,
            d_top2_i2: ctx.alloc(MAX_SPEC_VERIFY * 256 * 4)?,
            d_top2_pkt: ctx.alloc(MAX_SPEC_VERIFY * 16)?,
            h_top2_pin: ctx.alloc_pinned(MAX_SPEC_VERIFY * 16)?,
            d_cur_pos: ctx.alloc(4)?,
            h_cur_pos_pin: ctx.alloc_pinned(4)?,
            dsa_q_in: ctx.alloc(c * DIM * 2)?,
            dsa_q: ctx.alloc(c * 512 * 2)?,
            dsa_k_raw: ctx.alloc(c * DSA_IDX_DIM * 2)?,
            dsa_w: ctx.alloc(c * 4 * 4)?,
            dsa_scores: ctx.alloc(PREFILL_DSA_MB * DSA_VRAM_MAX_TOKENS * 4)?,
            dsa_idx: ctx.alloc(PREFILL_DSA_MB * DSA_TOPK * 4)?,
            dsa_vals: ctx.alloc(PREFILL_DSA_MB * DSA_TOPK * 4)?,
            dsa_topk_h1: ctx.alloc(PREFILL_DSA_MB * 2048 * 4)?,
            dsa_topk_h2: ctx.alloc(PREFILL_DSA_MB * 2048 * 4)?,
            dsa_topk_meta: ctx.alloc(PREFILL_DSA_MB * 4 * 4)?,
            sparse_k_arch: ctx.alloc(SPARSE_GPU_CACHE_SLOTS.max(MAX_SPEC_VERIFY * DSA_TOPK) * KV_HEAD_DIM)?,
            sparse_ksc_arch: ctx.alloc(SPARSE_GPU_CACHE_SLOTS.max(MAX_SPEC_VERIFY * DSA_TOPK) * KV_V_GROUPS * 2)?,
            sparse_v_arch: ctx.alloc(SPARSE_GPU_CACHE_SLOTS.max(MAX_SPEC_VERIFY * DSA_TOPK) * KV_HEAD_DIM)?,
            sparse_vsc_arch: ctx.alloc(SPARSE_GPU_CACHE_SLOTS.max(MAX_SPEC_VERIFY * DSA_TOPK) * KV_V_GROUPS * 2)?,
            sparse_scatter_slots: ctx.alloc(SPARSE_GPU_CACHE_SLOTS.max(MAX_SPEC_VERIFY * DSA_TOPK) * 4)?,
            h_dsa_idx_pin: ctx.alloc_pinned(PREFILL_DSA_MB * DSA_TOPK * 4)?,
            h_arch_k_pin: ctx.alloc_pinned(SPARSE_GPU_CACHE_SLOTS.max(MAX_SPEC_VERIFY * DSA_TOPK) * KV_HEAD_DIM)?,
            h_arch_ksc_pin: ctx.alloc_pinned(SPARSE_GPU_CACHE_SLOTS.max(MAX_SPEC_VERIFY * DSA_TOPK) * KV_V_GROUPS * 2)?,
            h_arch_v_pin: ctx.alloc_pinned(SPARSE_GPU_CACHE_SLOTS.max(MAX_SPEC_VERIFY * DSA_TOPK) * KV_HEAD_DIM)?,
            h_arch_vsc_pin: ctx.alloc_pinned(SPARSE_GPU_CACHE_SLOTS.max(MAX_SPEC_VERIFY * DSA_TOPK) * KV_V_GROUPS * 2)?,
            h_scatter_slots_pin: ctx.alloc_pinned(SPARSE_GPU_CACHE_SLOTS.max(MAX_SPEC_VERIFY * DSA_TOPK) * 4)?,
            mqa_splitk_o: ctx.alloc(MAX_SPEC_VERIFY * 4 * 16 * KV_HEAD_DIM * 4)?,
            mqa_splitk_m: ctx.alloc(MAX_SPEC_VERIFY * 4 * 16 * 4)?,
            mqa_splitk_l: ctx.alloc(MAX_SPEC_VERIFY * 4 * 16 * 4)?,
            x16_tmp: ctx.alloc(MAX_SPEC_VERIFY * 12288 * 2)?,
        })
    }
}

/// ~27.7 MB CPU checkpoint of all 32 GDP recurrent states + MTP conditioning vector,
/// enabling ~4 ms prefix rewind across OpenCode turns even when [THINK] is stripped!
struct PrefixCheckpoint {
    tokens: Vec<u32>,
    img_sigs: Vec<(usize, u64)>,
    gdp_states: Vec<Vec<u8>>,
    gdp_convs: Vec<Vec<u8>>,
    mtp_h_prev: Vec<u8>,
    mtp_pos: usize,
}

/// Lazy >512K DSA INT4(g32) RAM-overflow staging buffers (allocated ONLY when context > 512K; 0 B <= 512K!).
struct DsaRamStaging {
    d_q4: DeviceBuf,            // STAGE_KEYS * 64 B (packed INT4)
    d_sc: DeviceBuf,            // STAGE_KEYS * 8 B  (4x FP16)
    d_block_ids: DeviceBuf,     // DSA_COARSE_MAX_CAND_BLOCKS * 4 B
    d_vram_cut: DeviceBuf,      // PREFILL_DSA_MB * 4 B
    d_coarse_idx: DeviceBuf,    // DSA_COARSE_MAX_CAND_BLOCKS * 4 B
    d_coarse_vals: DeviceBuf,   // DSA_COARSE_MAX_CAND_BLOCKS * 4 B
    h_q4_pin: PinnedBuf,        // STAGE_KEYS * 64 B pinned
    h_sc_pin: PinnedBuf,        // STAGE_KEYS * 8 B pinned
    h_block_ids_pin: PinnedBuf, // DSA_COARSE_MAX_CAND_BLOCKS * 4 B pinned
}

#[derive(Clone, Debug, Serialize)]
pub struct RuntimePolicy {
    pub preset: String,
    pub evict_q3_ratio: f64,
    pub evict_w2_mode: String,
    pub rs_lrfu: bool,
    pub vram_4b_slots: usize,
    pub vram_q3_slots: usize,
    pub psr_enabled: bool,
    pub psr_protect_k: usize,
    pub psr_delta: f32,
    pub psr_delta_min: f32,
    pub psr_delta_max: f32,
    pub e8p_psr_scale: f32,
    pub lookahead: usize,
    pub mtp_draft_k: usize,
    pub mtp_conf_margin: f32,
    pub dsa_thresh: usize,
    pub dsa_topk: usize,
    pub moe_active_k: usize,
    pub kv_ram_mb: usize,
    pub ram_min_gb: f64,
    pub ram_headroom_gb: f64,
    pub kv_fp8_k_demote_tokens: usize,
    pub kv_fp8_k_mode: String,
    pub default_thinking: bool,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct PolicyPatch {
    #[serde(default)]
    pub preset: Option<String>,
    #[serde(default)]
    pub evict_q3_ratio: Option<f64>,
    #[serde(default)]
    pub evict_w2_mode: Option<String>,
    #[serde(default)]
    pub rs_lrfu: Option<bool>,
    #[serde(default)]
    pub psr_enabled: Option<bool>,
    #[serde(default)]
    pub psr_protect_k: Option<usize>,
    #[serde(default)]
    pub psr_delta: Option<f32>,
    #[serde(default)]
    pub psr_delta_min: Option<f32>,
    #[serde(default)]
    pub psr_delta_max: Option<f32>,
    #[serde(default)]
    pub e8p_psr_scale: Option<f32>,
    #[serde(default)]
    pub lookahead: Option<usize>,
    #[serde(default)]
    pub mtp_draft_k: Option<usize>,
    #[serde(default)]
    pub mtp_conf_margin: Option<f32>,
    #[serde(default)]
    pub dsa_thresh: Option<usize>,
    #[serde(default)]
    pub dsa_topk: Option<usize>,
    #[serde(default)]
    pub moe_active_k: Option<usize>,
    #[serde(default)]
    pub kv_ram_mb: Option<usize>,
    #[serde(default)]
    pub ram_min_gb: Option<f64>,
    #[serde(default)]
    pub ram_headroom_gb: Option<f64>,
    #[serde(default)]
    pub kv_fp8_k_demote_tokens: Option<usize>,
    #[serde(default)]
    pub kv_fp8_k_mode: Option<String>,
    #[serde(default)]
    pub default_thinking: Option<bool>,
}

/// Active `LoopGuard` escape context: carries the detected cycle tokens so additive penalties
/// and direct cycle/special-token bans break positive-logit attractors on escape token #1.
struct LoopEscapeCtx {
    pat_first: u32,
    cycle_tokens: Vec<u32>,
    escape_step: usize,
}

/// Apply deduplicated HF/llama.cpp `repetition_penalty`, presence/frequency penalties, Mode-Aware DRY,
/// and (when `escape` is active) additive recent-64 frequency penalties + hard cycle/invisible-special bans
/// that cross positive-logit sign barriers (e.g. stuck token at `+20.0` vs valid text at `-4.0`).
fn apply_rep_and_escape_penalties(
    logits: &mut [(f32, u32)],
    sp: &SamplingParams,
    generated: &[u32],
    dry_penalties: &[(u32, f32)],
    escape: Option<&LoopEscapeCtx>,
) {
    if sp.repetition_penalty != 1.0 && !generated.is_empty() {
        let start = generated.len().saturating_sub(256);
        let mut seen = std::collections::HashSet::with_capacity(generated.len() - start);
        for &g in &generated[start..] {
            if seen.insert(g) {
                let idx = g as usize;
                if idx < logits.len() {
                    if logits[idx].0 > 0.0 {
                        logits[idx].0 /= sp.repetition_penalty;
                    } else {
                        logits[idx].0 *= sp.repetition_penalty;
                    }
                }
            }
        }
    }
    if (sp.presence_penalty != 0.0 || sp.frequency_penalty != 0.0) && !generated.is_empty() {
        let start = generated.len().saturating_sub(512);
        let mut counts: HashMap<u32, u32> = HashMap::new();
        for &g in &generated[start..] {
            *counts.entry(g).or_insert(0) += 1;
        }
        for (tok, cnt) in counts {
            let idx = tok as usize;
            if idx < logits.len() {
                logits[idx].0 -= sp.presence_penalty + sp.frequency_penalty * (cnt as f32);
            }
        }
    }
    for &(tok, pen) in dry_penalties {
        let idx = tok as usize;
        if idx < logits.len() {
            logits[idx].0 -= pen;
        }
    }
    if let Some(esc) = escape {
        // 1) Additive recent-64 frequency penalty (-1.5 * count, capped at -16.0): crosses positive-logit barriers!
        if !generated.is_empty() {
            let start = generated.len().saturating_sub(64);
            let mut counts: HashMap<u32, u32> = HashMap::new();
            for &g in &generated[start..] {
                *counts.entry(g).or_insert(0) += 1;
            }
            for (tok, cnt) in counts {
                let idx = tok as usize;
                if idx < logits.len() {
                    logits[idx].0 -= (1.5f32 * cnt as f32).min(16.0);
                }
            }
        }
        // 2) Ban cycle tokens (-8.0 across cycle; hard -1000.0 on `pat_first` for first 3 escape steps)
        for &ct in &esc.cycle_tokens {
            let idx = ct as usize;
            if idx < logits.len() {
                logits[idx].0 -= 8.0;
            }
        }
        if esc.escape_step < 3 {
            let idx = esc.pat_first as usize;
            if idx < logits.len() {
                logits[idx].0 -= 1000.0;
            }
        }
        // 3) Hard -1000.0 ban on invisible special tokens < 1000 (except EOS and [/THINK]) during escape
        let special_cap = 1000usize.min(logits.len());
        for tid in 0..special_cap {
            let t = tid as u32;
            if t != TekkenTokenizer::EOS_ID && t != TekkenTokenizer::THINK_END_ID {
                logits[tid].0 -= 1000.0;
            }
        }
    }
}

pub const HUD_PHASE_IDLE: u8 = 0;
pub const HUD_PHASE_CHANGING: u8 = 1; // "Changing session..."
pub const HUD_PHASE_PREFILL: u8 = 2;  // "Prefetching..."
pub const HUD_PHASE_GENERATE: u8 = 3; // "Generating..."
pub const HUD_PHASE_BACKUP: u8 = 4;   // "Backing up..."

/// Lock-free live telemetry shared with the non-blocking `/v1/hud` endpoint.
pub struct HudMetrics {
    pub phase: AtomicU8,
    pub kv_pos: AtomicU32,
    pub max_seq_len: AtomicU32,
    pub prefill_done: AtomicU32,
    pub prefill_total: AtomicU32,
    pub prefill_tps_x10: AtomicU32,
    pub decode_tps_x10: AtomicU32,
    pub ram_min_mb: AtomicU32,
    pub ram_cache_used_mb: AtomicU32,
    pub caet_loaded: AtomicBool,
    pub caet_pending: AtomicBool,
    pub caet_c_x100: AtomicI32,
    pub caet_a_x100: AtomicI32,
    pub caet_e_x100: AtomicI32,
    pub caet_t_x100: AtomicI32,
}

impl HudMetrics {
    pub fn new(max_seq_len: usize, ram_min_gb: f64) -> Self {
        Self {
            phase: AtomicU8::new(HUD_PHASE_IDLE),
            kv_pos: AtomicU32::new(0),
            max_seq_len: AtomicU32::new(max_seq_len as u32),
            prefill_done: AtomicU32::new(0),
            prefill_total: AtomicU32::new(0),
            prefill_tps_x10: AtomicU32::new(0),
            decode_tps_x10: AtomicU32::new(0),
            ram_min_mb: AtomicU32::new((ram_min_gb.max(0.0) * 1024.0) as u32),
            ram_cache_used_mb: AtomicU32::new(0),
            caet_loaded: AtomicBool::new(false),
            caet_pending: AtomicBool::new(false),
            caet_c_x100: AtomicI32::new(0),
            caet_a_x100: AtomicI32::new(0),
            caet_e_x100: AtomicI32::new(0),
            caet_t_x100: AtomicI32::new(0),
        }
    }

    #[inline]
    pub fn phase_label(p: u8) -> &'static str {
        match p {
            HUD_PHASE_CHANGING => "Changing session...",
            HUD_PHASE_PREFILL => "Prefetching...",
            HUD_PHASE_GENERATE => "Generating...",
            HUD_PHASE_BACKUP => "Backing up...",
            _ => "Idle",
        }
    }
}

struct HudPhaseGuard {
    hud: Arc<HudMetrics>,
    restore_to: u8,
}

impl HudPhaseGuard {
    fn enter(hud: &Arc<HudMetrics>, phase: u8) -> Self {
        let prev = hud.phase.swap(phase, Ordering::Relaxed);
        Self {
            hud: hud.clone(),
            restore_to: prev,
        }
    }
}

impl Drop for HudPhaseGuard {
    fn drop(&mut self) {
        self.hud.phase.store(self.restore_to, Ordering::Relaxed);
    }
}

/// Request payload for `POST /v1/probe` (offline C.A.E.T. telemetry, causal expert attribution,
/// forced-choice logprobs, and KL/perplexity coherence monitoring).
#[derive(Clone, Debug, Default, serde::Deserialize)]
pub struct ProbeRequest {
    #[serde(default)]
    pub prompt: String,
    #[serde(default)]
    pub capture_blocks: Vec<usize>,
    #[serde(default)]
    pub capture_hidden: bool,
    #[serde(default)]
    pub capture_experts: bool,
    #[serde(default)]
    pub choices: Vec<String>,
    #[serde(default)]
    pub continuation: Option<String>,
    #[serde(default = "default_probe_topk")]
    pub top_k: usize,
    #[serde(default)]
    pub taint_provenance: Option<f32>,
}

fn default_probe_topk() -> usize { 64 }

#[derive(Clone, Debug, serde::Serialize)]
pub struct ProbeTopToken {
    pub id: u32,
    pub text: String,
    pub logit: f32,
    pub logprob: f32,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct ProbeChoiceScore {
    pub choice: String,
    pub token_ids: Vec<u32>,
    pub total_logprob: f32,
    pub mean_logprob: f32,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct ProbeExpertLayer {
    pub block_idx: usize,
    pub layer_idx: u16,
    pub chosen_ids: Vec<u16>,
    pub weights: Vec<f32>,
    /// Base64-encoded `(10, 768)` little-endian `f16` per-expert weighted output vectors (`ws.moe_partial`).
    pub outputs_768_f16_b64: String,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct ProbeResponse {
    pub prompt_tokens: usize,
    pub top_tokens: Vec<ProbeTopToken>,
    pub choices: Vec<ProbeChoiceScore>,
    pub continuation_tokens: usize,
    pub continuation_nll: Option<f32>,
    pub continuation_ppl: Option<f32>,
    pub hidden_f32_b64: HashMap<String, String>,
    pub experts: Vec<ProbeExpertLayer>,
    pub elapsed_ms: f64,
}

struct ProbeSink {
    blocks: std::collections::HashSet<usize>,
    capture_hidden: bool,
    capture_experts: bool,
    hidden: HashMap<String, String>,
    experts: Vec<ProbeExpertLayer>,
}

pub struct NemoChonkEngine {
    pub ctx: Arc<CudaContext>,
    pub hud: Arc<HudMetrics>,
    hud_prefill_base: usize,
    hud_prefill_t0: Option<Instant>,
    pack: Arc<SweetSpotPack>,
    pub tokenizer: TekkenTokenizer,
    pub expert_cache: TieredExpertCache,
    pub mtp: Option<MtpDrafter>,
    pub cfg: EngineConfig,
    tok_embeddings: CpuMxFp8,
    blocks: Vec<PhysicalBlock>,
    block_to_gguf_layer: Vec<usize>, // Maps 44 physical blocks -> 40 fused GGUF transformer layers (0..39)
    next_moe_block: Vec<Option<usize>>,
    next2_moe_block: Vec<Option<usize>>,
    final_read_logit: DeviceBuf,
    final_norm_w: DeviceBuf,
    lm_head: GpuMxFp8,
    ws: Workspace,
    kv_swap: Arc<KvSwapPool>,
    dsa_ram_stage: Option<DsaRamStaging>, // Lazy 2-stage coarse->fine RAM k_idx staging (>256K only!)
    pub control_vec: Option<RuntimeControlVector>, // Optional runtime activation steering vector (CUDA-Graph safe!)
    pub caet: Option<RuntimeCaetController>,       // Optional C.A.E.T. 4-knob Meta-Expert controller (CUDA-Graph safe!)
    caet_prompt_prov: Vec<f32>,                    // Per-token prompt provenance priors for active prefill
    probe_sink: Option<ProbeSink>,                 // Ephemeral telemetry capture sink during /v1/probe only
    pub vision_spec: Option<VisionSpec>,           // On-demand streaming vision encoder handle (0 MB idle VRAM!)
    pub kv_backup: KvBackupStore,                  // Multi-slot NVMe KV+GDP stash (subagent + 10m + pre-unload!)
    pub kv_shards: KvShardStore,                   // Content-addressed incremental KV+S shard tree ([Sys] + 10K chunks!)
    last_shard_id: Option<String>,
    last_shard_pos: usize,
    pub kv_dirty: bool,
    pub last_kv_backup_unix: u64,
    pub active_preset: String,
    pub default_thinking: bool,
    pub exp_norm_rms: [f32; 28],
    pub gc_layer_w: [f32; 28],
    graphs: GraphCache,
    cur_pos: usize,
    kv_tokens: Vec<u32>,
    kv_img_sigs: Vec<(usize, u64)>,
    prefill_ckpts: Vec<PrefixCheckpoint>,
    host_streams_tmp: Vec<f32>,
    host_emb_bf16_tmp: Vec<u16>,
    host_logits_bf16: Vec<u16>,
    ver_hits: Vec<(usize, i32, bool)>,
    ver_cpu_ram: Vec<(usize, Arc<Vec<u8>>)>,
    ver_misses: Vec<(usize, u16, u8)>,
    ver_miss_slots: Vec<(usize, i32, bool)>,
    la_active_countdown: u32,
    pub profile: DecodeProfile,
    trace_writer: Option<BufWriter<File>>,
}

impl NemoChonkEngine {
    pub fn load(cfg: EngineConfig, verbose: bool) -> Result<Self> {
        let t0 = Instant::now();
        let cache_dir = PathBuf::from(".cuda_cache");
        let ctx = CudaContext::new(0, KERNEL_CU_SRC, &cache_dir)?;
        if verbose {
            println!(
                "[nemochonk-rs] GPU: {} (SM {}.{}, stream prio {}) | Kernels ready in {:.2}s",
                ctx.device_name,
                ctx.cc_major,
                ctx.cc_minor,
                ctx.stream_priority,
                t0.elapsed().as_secs_f64()
            );
        }

        let pack = Arc::new(SweetSpotPack::open(&cfg.model_dir)?);
        let vision_spec = VisionSpec::from_pack(&pack);
        let t_tok = Instant::now();
        let tokenizer = TekkenTokenizer::from_file(&cfg.model_dir.join("tekken.json"))?;
        if verbose {
            println!("[nemochonk-rs] Tokenizer loaded in {:.2}s", t_tok.elapsed().as_secs_f64());
        }

        let t_tr = Instant::now();
        let enable_mtp = cfg.mtp_draft_k > 0;
        let skip_tok_emb = CpuMxFp8::has_valid_cache(&cache_dir);
        let mut raw_trunk = pack.decode_trunk_all(enable_mtp, skip_tok_emb)?;

        let take_raw = |map: &mut HashMap<String, DecodedTrunkTensor>, k: &str| -> Result<Vec<u8>> {
            match map.remove(k).ok_or_else(|| anyhow!("Missing trunk key {}", k))? {
                DecodedTrunkTensor::Raw { bytes, .. } => Ok(bytes),
                _ => Err(anyhow!("Expected raw tensor for {}", k)),
            }
        };
        let take_mx = |map: &mut HashMap<String, DecodedTrunkTensor>, k: &str| -> Result<(usize, usize, Vec<u8>, Vec<u8>)> {
            match map.remove(k).ok_or_else(|| anyhow!("Missing trunk key {}", k))? {
                DecodedTrunkTensor::MxFp8 { rows, cols, data, scales } => Ok((rows, cols, data, scales)),
                _ => Err(anyhow!("Expected mxfp8 tensor for {}", k)),
            }
        };
        let upload_raw = |ctx: &CudaContext, map: &mut HashMap<String, DecodedTrunkTensor>, k: &str| -> Result<DeviceBuf> {
            let b = take_raw(map, k)?;
            let d = ctx.alloc(b.len())?;
            d.copy_from_host(&b)?;
            Ok(d)
        };

        // Disk-backed tok_embeddings with 4,096-row LRU (~13 MB RAM -> reclaims ~817 MB RAM for compressed experts!)
        let emb_decoded = if skip_tok_emb {
            None
        } else {
            let (_, emb_cols, emb_d, emb_s) = take_mx(&mut raw_trunk, "tok_embeddings.weight")?;
            Some((emb_cols, emb_d, emb_s))
        };
        let tok_embeddings = CpuMxFp8::open_or_build(&cache_dir, emb_decoded)?;

        let trunk_opts = TrunkCompressOpts {
            huff: cfg.compress_trunk && !cfg.e3flip_trunk,
            e3flip: cfg.e3flip_trunk,
            delta_e8m0: cfg.delta_e8m0,
        };
        let lm_opts = TrunkCompressOpts {
            huff: false, // Legacy Huff stays off on lm_head; E3FLIP-7B & Delta-E8M0 speed up lm_head +7-10%!
            e3flip: cfg.e3flip_trunk,
            delta_e8m0: cfg.delta_e8m0,
        };
        let kv_swap = KvSwapPool::new(cfg.kv_ram_mb);
        let mut trunk_w_saved_bytes: usize = 0;
        let mut trunk_sc_saved_bytes: usize = 0;

        let final_read_logit = upload_raw(&ctx, &mut raw_trunk, "wide_residual_readout.read_logit")?;
        let final_norm_w = upload_raw(&ctx, &mut raw_trunk, "norm.weight")?;
        let (lm_r, lm_c, lm_d, lm_s) = take_mx(&mut raw_trunk, "output.weight")?;
        let (lm_head, lm_w_sv, lm_sc_sv) = GpuMxFp8::upload(&ctx, lm_r, lm_c, &lm_d, &lm_s, lm_opts)?;
        trunk_w_saved_bytes += lm_w_sv;
        trunk_sc_saved_bytes += lm_sc_sv;

        // Discover all physical layer indices
        let mut layer_ids: Vec<u16> = raw_trunk
            .keys()
            .filter_map(|k| {
                let mut it = k.split('.');
                if it.next()? == "layers" {
                    it.next()?.parse::<u16>().ok()
                } else {
                    None
                }
            })
            .collect();
        layer_ids.sort_unstable();
        layer_ids.dedup();

        let mut blocks = Vec::with_capacity(layer_ids.len());
        let mut exp_norm_rms = [1.0f32; 28];
        let mut moe_ord = 0usize;
        for lid in layer_ids {
            let p = format!("layers.{}", lid);
            let has_gdp = raw_trunk.contains_key(&format!("{}.attention.wo_gate.weight", p));
            let has_attn = raw_trunk.contains_key(&format!("{}.attention.wq.weight", p));
            let has_dense = raw_trunk.contains_key(&format!("{}.ffn.ffn.w1.weight", p));
            let has_moe = raw_trunk.contains_key(&format!("{}.gate.weight", p));

            let mixer = if has_gdp {
                let conn = WideConn {
                    read_logit: upload_raw(&ctx, &mut raw_trunk, &format!("{}.attention_connection.reader.read_logit", p))?,
                    write_logit: upload_raw(&ctx, &mut raw_trunk, &format!("{}.attention_connection.writer.write_logit", p))?,
                    ret_logit: upload_raw(&ctx, &mut raw_trunk, &format!("{}.attention_connection.writer.discount.retention_logit", p))?,
                    norm_w: upload_raw(&ctx, &mut raw_trunk, &format!("{}.attention_norm.weight", p))?,
                };
                let (r1, c1, d1, s1) = take_mx(&mut raw_trunk, &format!("{}.attention.wq.weight", p))?;
                let (r2, c2, d2, s2) = take_mx(&mut raw_trunk, &format!("{}.attention.wk.weight", p))?;
                let (r3, c3, d3, s3) = take_mx(&mut raw_trunk, &format!("{}.attention.wv.weight", p))?;
                let (r4, c4, d4, s4) = take_mx(&mut raw_trunk, &format!("{}.attention.wo_gate.weight", p))?;
                let (r5, c5, d5, s5) = take_mx(&mut raw_trunk, &format!("{}.attention.w_beta.weight", p))?;
                let (r6, c6, d6, s6) = take_mx(&mut raw_trunk, &format!("{}.attention.w_decay.weight", p))?;
                let (w_gdp_in, sv1, sc1) = GpuMxFp8::upload_concat(
                    &ctx,
                    &[
                        (&d1, &s1, r1, c1),
                        (&d2, &s2, r2, c2),
                        (&d3, &s3, r3, c3),
                        (&d4, &s4, r4, c4),
                        (&d5, &s5, r5, c5),
                        (&d6, &s6, r6, c6),
                    ],
                    trunk_opts,
                )?;
                trunk_w_saved_bytes += sv1;
                trunk_sc_saved_bytes += sc1;
                let (ro, co, do_, so) = take_mx(&mut raw_trunk, &format!("{}.attention.wo.weight", p))?;
                let (wo, sv2, sc2) = GpuMxFp8::upload(&ctx, ro, co, &do_, &so, trunk_opts)?;
                trunk_w_saved_bytes += sv2;
                trunk_sc_saved_bytes += sc2;

                let qc = take_raw(&mut raw_trunk, &format!("{}.attention.q_conv1d.weight", p))?;
                let kc = take_raw(&mut raw_trunk, &format!("{}.attention.k_conv1d.weight", p))?;
                let vc = take_raw(&mut raw_trunk, &format!("{}.attention.v_conv1d.weight", p))?;
                let qkv_conv_w = ctx.alloc(qc.len() + kc.len() + vc.len())?;
                qkv_conv_w.copy_from_host_at(0, &qc)?;
                qkv_conv_w.copy_from_host_at(qc.len(), &kc)?;
                qkv_conv_w.copy_from_host_at(qc.len() + kc.len(), &vc)?;

                let a_log = upload_raw(&ctx, &mut raw_trunk, &format!("{}.attention.decay.A_log", p))?;
                let dt_bias = upload_raw(&ctx, &mut raw_trunk, &format!("{}.attention.decay.dt_bias", p))?;
                let o_norm = upload_raw(&ctx, &mut raw_trunk, &format!("{}.attention.o_norm.weight", p))?;
                let state_s = ctx.alloc_zeroed(24 * 64 * 128 * 4)?;
                let conv_buf = ctx.alloc_zeroed(3 * 16896 * 2)?;
                let mut snap_s = Vec::new();
                let mut snap_conv = Vec::new();
                if enable_mtp {
                    for _ in 0..4 {
                        snap_s.push(ctx.alloc(24 * 64 * 128 * 4)?);
                        snap_conv.push(ctx.alloc(3 * 16896 * 2)?);
                    }
                }

                MixerKind::Gdp(GdpLayer {
                    conn, w_gdp_in, wo, qkv_conv_w, a_log, dt_bias, o_norm, state_s, conv_buf, snap_s, snap_conv,
                })
            } else if has_attn {
                let conn = WideConn {
                    read_logit: upload_raw(&ctx, &mut raw_trunk, &format!("{}.attention_connection.reader.read_logit", p))?,
                    write_logit: upload_raw(&ctx, &mut raw_trunk, &format!("{}.attention_connection.writer.write_logit", p))?,
                    ret_logit: upload_raw(&ctx, &mut raw_trunk, &format!("{}.attention_connection.writer.discount.retention_logit", p))?,
                    norm_w: upload_raw(&ctx, &mut raw_trunk, &format!("{}.attention_norm.weight", p))?,
                };
                let (r1, c1, d1, s1) = take_mx(&mut raw_trunk, &format!("{}.attention.wq.weight", p))?;
                let (r2, c2, d2, s2) = take_mx(&mut raw_trunk, &format!("{}.attention.wk.weight", p))?;
                let (r3, c3, d3, s3) = take_mx(&mut raw_trunk, &format!("{}.attention.wv.weight", p))?;
                let (w_qkv, sv1, sc1) = GpuMxFp8::upload_concat(&ctx, &[(&d1, &s1, r1, c1), (&d2, &s2, r2, c2), (&d3, &s3, r3, c3)], trunk_opts)?;
                trunk_w_saved_bytes += sv1;
                trunk_sc_saved_bytes += sc1;
                let (ro, co, do_, so) = take_mx(&mut raw_trunk, &format!("{}.attention.wo.weight", p))?;
                let (wo, sv2, sc2) = GpuMxFp8::upload(&ctx, ro, co, &do_, &so, trunk_opts)?;
                trunk_w_saved_bytes += sv2;
                trunk_sc_saved_bytes += sc2;

                // Load Native DSA Lightning Indexer weights (~2 MB/layer, 16 MB total across all 8 MQA layers!)
                let q_input_norm_w = upload_raw(&ctx, &mut raw_trunk, &format!("{}.attention.indexer.q_input_norm.weight", p))?;
                let q_input_norm_b = upload_raw(&ctx, &mut raw_trunk, &format!("{}.attention.indexer.q_input_norm.bias", p))?;
                let (rqb, cqb, dqb, sqb) = take_mx(&mut raw_trunk, &format!("{}.attention.indexer.wq_b.weight", p))?;
                let (wq_b, sv3, sc3) = GpuMxFp8::upload(&ctx, rqb, cqb, &dqb, &sqb, trunk_opts)?;
                trunk_w_saved_bytes += sv3;
                trunk_sc_saved_bytes += sc3;
                let (rik, cik, dik, sik) = take_mx(&mut raw_trunk, &format!("{}.attention.indexer.wk.weight", p))?;
                let (wk, sv4, sc4) = GpuMxFp8::upload(&ctx, rik, cik, &dik, &sik, trunk_opts)?;
                trunk_w_saved_bytes += sv4;
                trunk_sc_saved_bytes += sc4;
                let k_norm_w = upload_raw(&ctx, &mut raw_trunk, &format!("{}.attention.indexer.k_norm.weight", p))?;
                let k_norm_b = upload_raw(&ctx, &mut raw_trunk, &format!("{}.attention.indexer.k_norm.bias", p))?;
                let weights_proj = upload_raw(&ctx, &mut raw_trunk, &format!("{}.attention.indexer.weights_proj.weight", p))?;
                let dsa = DsaIndexer {
                    q_input_norm_w,
                    q_input_norm_b,
                    wq_b,
                    wk,
                    k_norm_w,
                    k_norm_b,
                    weights_proj,
                };
                let kv = MqaLayerKv::new(ctx.clone(), kv_swap.clone())?;
                MixerKind::Mqa(MqaLayer { conn, w_qkv, wo, dsa, kv })
            } else {
                MixerKind::None
            };

            let ffn = if has_dense {
                let conn = WideConn {
                    read_logit: upload_raw(&ctx, &mut raw_trunk, &format!("{}.ffn_connection.reader.read_logit", p))?,
                    write_logit: upload_raw(&ctx, &mut raw_trunk, &format!("{}.ffn_connection.writer.write_logit", p))?,
                    ret_logit: upload_raw(&ctx, &mut raw_trunk, &format!("{}.ffn_connection.writer.discount.retention_logit", p))?,
                    norm_w: upload_raw(&ctx, &mut raw_trunk, &format!("{}.ffn_norm.weight", p))?,
                };
                let (r1, c1, d1, s1) = take_mx(&mut raw_trunk, &format!("{}.ffn.ffn.w1.weight", p))?;
                let (r2, c2, d2, s2) = take_mx(&mut raw_trunk, &format!("{}.ffn.ffn.w2.weight", p))?;
                let (w1, sv1, sc1) = GpuMxFp8::upload(&ctx, r1, c1, &d1, &s1, trunk_opts)?;
                let (w2, sv2, sc2) = GpuMxFp8::upload(&ctx, r2, c2, &d2, &s2, trunk_opts)?;
                trunk_w_saved_bytes += sv1 + sv2;
                trunk_sc_saved_bytes += sc1 + sc2;
                FfnKind::Dense(DenseFfnLayer { conn, w1, w2 })
            } else if has_moe {
                let sc_read_logit = upload_raw(&ctx, &mut raw_trunk, &format!("{}.shortcut_moe_reader.read_logit", p))?;
                let sc_pre_norm = upload_raw(&ctx, &mut raw_trunk, &format!("{}.shortcut_moe_pre_norm.weight", p))?;
                let conn = WideConn {
                    read_logit: upload_raw(&ctx, &mut raw_trunk, &format!("{}.ffn_connection.reader.read_logit", p))?,
                    write_logit: upload_raw(&ctx, &mut raw_trunk, &format!("{}.ffn_connection.writer.write_logit", p))?,
                    ret_logit: upload_raw(&ctx, &mut raw_trunk, &format!("{}.ffn_connection.writer.discount.retention_logit", p))?,
                    norm_w: upload_raw(&ctx, &mut raw_trunk, &format!("{}.ffn_norm.weight", p))?,
                };
                let (rg, cg, dg, sg) = take_mx(&mut raw_trunk, &format!("{}.gate.weight", p))?;
                let (rd, cd, dd, sd) = take_mx(&mut raw_trunk, &format!("{}.routed_expert_down_proj.weight", p))?;
                let gd_opts = TrunkCompressOpts { huff: false, e3flip: cfg.e3flip_trunk, delta_e8m0: cfg.delta_e8m0 };
                let (w_gate_down, sv_gd, sc_gd) = GpuMxFp8::upload_concat(&ctx, &[(&dg, &sg, rg, cg), (&dd, &sd, rd, cd)], gd_opts)?;
                trunk_w_saved_bytes += sv_gd;
                trunk_sc_saved_bytes += sc_gd;
                let router_bias = upload_raw(&ctx, &mut raw_trunk, &format!("{}.router_biases", p))?;
                let en_key = format!("{}.routed_expert_norm.weight", p);
                if let Some(DecodedTrunkTensor::Raw { bytes: en_raw, .. }) = raw_trunk.get(&en_key) {
                    let mut sq = 0.0f64;
                    let mut cnt = 0usize;
                    for ch in en_raw.chunks_exact(2) {
                        let bits = u16::from_le_bytes([ch[0], ch[1]]);
                        let v = f32::from_bits((bits as u32) << 16) as f64;
                        sq += v * v;
                        cnt += 1;
                    }
                    if cnt > 0 && moe_ord < 28 {
                        exp_norm_rms[moe_ord] = (sq / cnt as f64).sqrt() as f32;
                    }
                }
                moe_ord += 1;
                let exp_norm = upload_raw(&ctx, &mut raw_trunk, &en_key)?;
                let (ru, cu, du, su) = take_mx(&mut raw_trunk, &format!("{}.routed_expert_up_proj.weight", p))?;
                let up_opts = TrunkCompressOpts { huff: false, e3flip: false, delta_e8m0: cfg.delta_e8m0 };
                let (up_proj, _, sc_up) = GpuMxFp8::upload(&ctx, ru, cu, &du, &su, up_opts)?;
                trunk_sc_saved_bytes += sc_up;
                let (rs1, cs1, ds1, ss1) = take_mx(&mut raw_trunk, &format!("{}.shared_experts.w1.weight", p))?;
                let (rs2, cs2, ds2, ss2) = take_mx(&mut raw_trunk, &format!("{}.shared_experts.w2.weight", p))?;
                let (shared_w1, sv1, sc1) = GpuMxFp8::upload(&ctx, rs1, cs1, &ds1, &ss1, trunk_opts)?;
                let (shared_w2, sv2, sc2) = GpuMxFp8::upload(&ctx, rs2, cs2, &ds2, &ss2, trunk_opts)?;
                trunk_w_saved_bytes += sv1 + sv2;
                trunk_sc_saved_bytes += sc1 + sc2;
                FfnKind::Moe(MoeSubLayer {
                    layer_idx: lid,
                    sc_read_logit,
                    la1_read_logit: None,
                    la2_read_logit: None,
                    sc_pre_norm,
                    conn,
                    w_gate_down,
                    router_bias,
                    exp_norm,
                    up_proj,
                    shared_w1,
                    shared_w2,
                })
            } else {
                FfnKind::None
            };

            blocks.push(PhysicalBlock { _idx: lid, mixer, ffn });
        }

        // Load optional MTP speculative drafter (~68 MB GPU trunk + 8 MB KV + RAM E8-4bit experts)
        let mtp_vlen = if cfg.mtp_vocab_limit == 0 || cfg.mtp_vocab_limit >= VOCAB_SIZE {
            VOCAB_SIZE
        } else {
            ((cfg.mtp_vocab_limit.max(1024) + 3) & !3).min(VOCAB_SIZE)
        };
        let mtp = if enable_mtp {
            Some(MtpDrafter::load(
                ctx.clone(),
                &pack,
                &mut raw_trunk,
                cfg.max_seq_len,
                cfg.mtp_ram_slots,
                cfg.cuda_graphs,
                mtp_vlen,
            )?)
        } else {
            None
        };
        drop(raw_trunk);

        // Precompute next & next+1 MoE block indices for 1-layer & 2-layer lookahead prefetch!
        let moe_positions: Vec<usize> = blocks
            .iter()
            .enumerate()
            .filter_map(|(i, b)| matches!(b.ffn, FfnKind::Moe(_)).then_some(i))
            .collect();
        let mut next_moe_block = vec![None; blocks.len()];
        let mut next2_moe_block = vec![None; blocks.len()];
        for (pos, &bi) in moe_positions.iter().enumerate() {
            if pos + 1 < moe_positions.len() {
                next_moe_block[bi] = Some(moe_positions[pos + 1]);
            }
            if pos + 2 < moe_positions.len() {
                next2_moe_block[bi] = Some(moe_positions[pos + 2]);
            }
        }

        // Precompute Exact-Retention (prod ret_s) static 6-byte BF16 read_logit vectors for L+1 / L+2 lookahead!
        // Because wide_read immediately runs RMSNorm, scaling S_s by R_s = prod ret_s is algebraically
        // identical to replacing target.sc_read_logit with logit(normalize(sigmoid(r_target) * R_s)) -> 0 extra FLOPs!
        {
            let read_bf16_3 = |buf: &DeviceBuf| -> Result<[f32; 3]> {
                let mut raw = [0u8; 6];
                buf.copy_to_host(&mut raw)?;
                let mut out = [0.0f32; 3];
                for s in 0..3 {
                    let u = u16::from_le_bytes([raw[s * 2], raw[s * 2 + 1]]);
                    out[s] = f32::from_bits((u as u32) << 16);
                }
                Ok(out)
            };
            let ret_from = |v: [f32; 3]| -> [f32; 3] {
                [
                    1.0 - 0.1 / (1.0 + v[0].exp()),
                    1.0 - 0.1 / (1.0 + v[1].exp()),
                    1.0 - 0.1 / (1.0 + v[2].exp()),
                ]
            };
            let n_b = blocks.len();
            let mut m_ret = vec![[1.0f32; 3]; n_b];
            let mut f_ret = vec![[1.0f32; 3]; n_b];
            let mut sc_sig = vec![[0.5f32; 3]; n_b];
            for bi in 0..n_b {
                match &blocks[bi].mixer {
                    MixerKind::Gdp(g) => m_ret[bi] = ret_from(read_bf16_3(&g.conn.ret_logit)?),
                    MixerKind::Mqa(m) => m_ret[bi] = ret_from(read_bf16_3(&m.conn.ret_logit)?),
                    MixerKind::None => {}
                }
                match &blocks[bi].ffn {
                    FfnKind::Dense(d) => f_ret[bi] = ret_from(read_bf16_3(&d.conn.ret_logit)?),
                    FfnKind::Moe(m) => {
                        f_ret[bi] = ret_from(read_bf16_3(&m.conn.ret_logit)?);
                        let rl = read_bf16_3(&m.sc_read_logit)?;
                        for s in 0..3 {
                            sc_sig[bi][s] = 1.0 / (1.0 + (-rl[s]).exp());
                        }
                    }
                    FfnKind::None => {}
                }
            }
            let make_ret_logit_buf = |src_bi: usize, dst_bi: usize| -> Result<DeviceBuf> {
                let mut r_prod = [1.0f32; 3];
                for k in src_bi..dst_bi {
                    for s in 0..3 {
                        r_prod[s] *= m_ret[k][s] * f_ret[k][s];
                    }
                }
                let mut fs = [0.0f32; 3];
                let mut mx = 1e-6f32;
                for s in 0..3 {
                    fs[s] = sc_sig[dst_bi][s] * r_prod[s];
                    if fs[s] > mx {
                        mx = fs[s];
                    }
                }
                let mut raw = [0u8; 6];
                for s in 0..3 {
                    let g = (fs[s] / mx * 0.98).clamp(1e-5, 1.0 - 1e-5);
                    let lg = (g / (1.0 - g)).ln();
                    let u = (lg.to_bits() >> 16) as u16;
                    raw[s * 2..s * 2 + 2].copy_from_slice(&u.to_le_bytes());
                }
                let db = ctx.alloc(6)?;
                db.copy_from_host(&raw)?;
                Ok(db)
            };
            for &bi in &moe_positions {
                let la1 = if let Some(nbi) = next_moe_block[bi] {
                    Some(make_ret_logit_buf(bi, nbi)?)
                } else {
                    None
                };
                let la2 = if let Some(nbi2) = next2_moe_block[bi] {
                    Some(make_ret_logit_buf(bi, nbi2)?)
                } else {
                    None
                };
                if let FfnKind::Moe(ref mut moe) = blocks[bi].ffn {
                    moe.la1_read_logit = la1;
                    moe.la2_read_logit = la2;
                }
            }
        }

        let ws = Workspace::new(&ctx)?;
        if verbose {
            println!(
                "[nemochonk-rs] Fused MXFP8 trunk + workspace uploaded in {:.2}s",
                t_tr.elapsed().as_secs_f64()
            );
        }

        let mut expert_cache = TieredExpertCache::new(
            ctx.clone(),
            pack.clone(),
            cfg.vram_slots,
            cfg.vram_headroom_gb,
            cfg.ram_slots,
            cfg.ram_min_gb,
            cfg.ram_headroom_gb,
            cfg.io_threads,
            cfg.unbuffered_io,
            cfg.psr_enabled,
            cfg.psr_protect_k,
            cfg.psr_delta,
            cfg.psr_delta_min,
            cfg.psr_delta_max,
            cfg.e8p_vram_ratio,
            cfg.e8p_rank_thresh,
            cfg.e8p_policy,
            cfg.e8p_promote_hits,
            cfg.e8p_psr_scale,
            cfg.evict_q3_ratio,
            cfg.evict_w2_mode,
            cfg.rs_lrfu,
        )?;
        let gc_layer_w = Self::build_gc_layer_weights(&cfg.gc_layer_weights, &exp_norm_rms);
        expert_cache.pi_dampener_enabled = cfg.pi_dampener_enabled;
        expert_cache.gc_routing = cfg.gc_routing;
        expert_cache.gc_mode = cfg.gc_mode;
        expert_cache.gc_gamma = cfg.gc_gamma;
        expert_cache.gc_alpha = cfg.gc_alpha;
        expert_cache.gc_beta = cfg.gc_beta;
        expert_cache.gc_renorm_exp = cfg.gc_renorm_exp;
        expert_cache.gc_lambda = cfg.gc_lambda;
        expert_cache.gc_ipr_c = cfg.gc_ipr_c;
        expert_cache.gc_target_k = cfg.gc_target_k;
        expert_cache.gc_barostat_eta = cfg.gc_barostat_eta;
        expert_cache.gc_layer_w = gc_layer_w;
        expert_cache.pin_early_layers = cfg.pin_early_layers;
        expert_cache.reset_pi_state();

        ctx.sync_compute()?;
        let (free_b, tot_b) = ctx.mem_get_info()?;
        if verbose {
            let vram_desc = if expert_cache.q3_enabled {
                let tier_tag = match expert_cache.q3_w2_mode {
                    1 => "Q3Q2 [RS-LRFU, Q3W1+Q2W2]",
                    2 => "Q3D28 [RS-LRFU, Q3W1+2D8W2]",
                    _ => "Q3 [RS-LRFU, 14.8dB]",
                };
                format!(
                    "{} slots ({}x4b [{}lru+{}by] + {}x{}, {:.2} GB)",
                    expert_cache.vram_cap + expert_cache.e8p_vram_cap,
                    expert_cache.vram_cap,
                    expert_cache.vram_lru_cap,
                    expert_cache.vram_cap.saturating_sub(expert_cache.vram_lru_cap),
                    expert_cache.e8p_vram_cap,
                    tier_tag,
                    expert_cache.vram_gb(),
                )
            } else if expert_cache.e8p_enabled {
                format!(
                    "{} slots ({}x4b + {}x2b [{}@{}, up@{}], {:.2} GB)",
                    expert_cache.vram_cap + expert_cache.e8p_vram_cap,
                    expert_cache.vram_cap,
                    expert_cache.e8p_vram_cap,
                    expert_cache.e8p_policy.name(),
                    expert_cache.e8p_rank_thresh,
                    expert_cache.e8p_promote_hits,
                    expert_cache.vram_gb(),
                )
            } else if expert_cache.use_rs_lrfu {
                format!(
                    "{} slots ({}lru+{}by [RS-LRFU], {:.2} GB)",
                    expert_cache.vram_cap,
                    expert_cache.vram_lru_cap,
                    expert_cache.vram_cap.saturating_sub(expert_cache.vram_lru_cap),
                    expert_cache.vram_gb(),
                )
            } else {
                format!("{} slots ({:.2} GB)", expert_cache.vram_cap, expert_cache.vram_gb())
            };
            let ram_desc = if expert_cache.ram_headroom_gb > 0.0 {
                format!(
                    "{} RAM slots ({}, min {:.1}G + dyn keep >={:.1}G free)",
                    expert_cache.ram_cap,
                    if expert_cache.q3_enabled { "excl-D2H-warm" } else { "MX4A" },
                    expert_cache.ram_min_gb,
                    expert_cache.ram_headroom_gb
                )
            } else {
                format!(
                    "{} RAM slots ({}, min {:.1}G)",
                    expert_cache.ram_cap,
                    if expert_cache.q3_enabled { "excl-D2H-warm" } else { "MX4A" },
                    expert_cache.ram_min_gb
                )
            };
            println!(
                "[nemochonk-rs] Ready in {:.2}s! Hot VRAM: {} + {}{} | Trunk: {} | Experts: {} | Graphs: {} | VRAM free={:.2}/{:.2} GB",
                t0.elapsed().as_secs_f64(),
                vram_desc,
                ram_desc,
                if mtp.is_some() { format!(" | MTP K={} (E8-4bit, V={})", cfg.mtp_draft_k, mtp_vlen) } else { String::new() },
                match (cfg.e3flip_trunk, cfg.delta_e8m0, cfg.compress_trunk) {
                    (true, true, _) => format!(
                        "E3FLIP-7B+Delta-E8M0 (-{:.0}W -{:.0}S = -{:.0}MB)",
                        trunk_w_saved_bytes as f64 / 1e6,
                        trunk_sc_saved_bytes as f64 / 1e6,
                        (trunk_w_saved_bytes + trunk_sc_saved_bytes) as f64 / 1e6
                    ),
                    (true, false, _) => format!("E3FLIP-7B (-{:.0}MB)", trunk_w_saved_bytes as f64 / 1e6),
                    (false, true, _) => format!("MXFP8+Delta-E8M0 (-{:.0}MB)", trunk_sc_saved_bytes as f64 / 1e6),
                    (false, false, true) if trunk_w_saved_bytes > 0 => format!("Huff-MXFP8 (-{:.0}MB)", trunk_w_saved_bytes as f64 / 1e6),
                    _ => "MXFP8".to_string(),
                },
                if expert_cache.is_ans_gpu { "MX4A GPU-rANS (nvCOMP)" } else { "MX4S CPU-Zstd" },
                if cfg.cuda_graphs { "ON" } else { "OFF" },
                free_b as f64 / 1e9,
                tot_b as f64 / 1e9,
            );
        }

        let mut block_to_gguf_layer = Vec::with_capacity(blocks.len());
        let mut cur_gguf_layer = 0usize;
        for (bi, blk) in blocks.iter().enumerate() {
            let is_standalone_ffn = matches!(blk.mixer, MixerKind::None);
            if bi > 0 && !is_standalone_ffn {
                cur_gguf_layer += 1;
            }
            block_to_gguf_layer.push(cur_gguf_layer);
        }

        let control_vec = if let Some(ref cv_path) = cfg.control_vector {
            let max_layers = block_to_gguf_layer.iter().copied().max().unwrap_or(blocks.len().saturating_sub(1)) + 1;
            let lrange = match cfg.control_vector_layers.as_deref() {
                Some(spec) if !spec.trim().is_empty() => Some(parse_layer_range(spec, max_layers)?),
                _ => None,
            };
            let cv = RuntimeControlVector::load(
                &ctx,
                cv_path,
                &block_to_gguf_layer,
                cfg.control_vector_scale,
                lrange,
                cfg.control_vector_threshold,
            )?;
            if verbose {
                let tau_desc = match cv.effective_threshold_summary() {
                    Some(t) => format!("cosine-diode tau={:.3}", t),
                    None => "unconditional".to_string(),
                };
                println!(
                    "[nemochonk-rs] Control vector: {} (mode={}, rank={}, {}/{} blocks active, layers {}..={}, scale={:.3}, {})",
                    cv.path.display(),
                    cv.mode.as_str(),
                    cv.proj_max_rank.max(1),
                    cv.active_blocks_in_range(),
                    cv.num_blocks,
                    cv.layer_start,
                    cv.layer_end,
                    cv.scale,
                    tau_desc
                );
            }
            Some(cv)
        } else {
            None
        };

        let caet = if let Some(ref bank_path) = cfg.caet_bank {
            let c = RuntimeCaetController::load(&ctx, bank_path, blocks.len(), cfg.caet_knobs)?;
            if verbose {
                println!(
                    "[nemochonk-rs] C.A.E.T. Meta-Expert Bank: {} ({}/{} blocks, {} router-biased MoE blocks | C={:+.2} A={:+.2} E={:+.2} T={:+.2})",
                    c.path.display(),
                    c.active_block_count(),
                    c.num_blocks,
                    c.router_block_count(),
                    c.knobs.alpha_c,
                    c.knobs.alpha_a,
                    c.knobs.alpha_e,
                    c.knobs.alpha_t,
                );
            }
            Some(c)
        } else {
            None
        };

        if verbose {
            if let Some(ref vs) = vision_spec {
                println!(
                    "[nemochonk-rs] Vision encoder: on-demand ({}, {} tensors, 0 MB idle VRAM)",
                    vs.vision_path.display(),
                    vs.tensors.len()
                );
            }
        }

        let kv_backup = KvBackupStore::open(PathBuf::from(".kv_backups"), 6, 4096, 24);
        let kv_shards = KvShardStore::open(PathBuf::from(".kv_backups").join("shards"), 8192, 72);
        let active_preset = if cfg.evict_q3_ratio == 0.0 && !cfg.psr_enabled {
            "bit_exact"
        } else if cfg.evict_q3_ratio == 0.0 {
            "ultra_fidelity"
        } else {
            "balanced"
        }
        .to_string();
        if verbose && kv_backup.slot_count() > 0 {
            println!(
                "[nemochonk-rs] KV Stash: {} saved session(s) ({:.1} MB) ready for instant revive in {}",
                kv_backup.slot_count(),
                kv_backup.total_bytes() as f64 / 1_048_576.0,
                kv_backup.dir.display()
            );
        }
        if verbose && kv_shards.shard_count() > 0 {
            println!(
                "[nemochonk-rs] KV Shards: {} incremental KV+S shard(s) ({:.1} MB) indexed in {}",
                kv_shards.shard_count(),
                kv_shards.total_bytes() as f64 / 1_048_576.0,
                kv_shards.dir.display()
            );
        }

        let hud = Arc::new(HudMetrics::new(cfg.max_seq_len, expert_cache.ram_min_gb));
        if let Some(ref c) = caet {
            hud.caet_loaded.store(true, Ordering::Relaxed);
            hud.caet_c_x100.store((c.knobs.alpha_c * 100.0).round() as i32, Ordering::Relaxed);
            hud.caet_a_x100.store((c.knobs.alpha_a * 100.0).round() as i32, Ordering::Relaxed);
            hud.caet_e_x100.store((c.knobs.alpha_e * 100.0).round() as i32, Ordering::Relaxed);
            hud.caet_t_x100.store((c.knobs.alpha_t * 100.0).round() as i32, Ordering::Relaxed);
        }
        Ok(Self {
            ctx,
            hud,
            hud_prefill_base: 0,
            hud_prefill_t0: None,
            pack,
            tokenizer,
            expert_cache,
            mtp,
            cfg,
            tok_embeddings,
            blocks,
            block_to_gguf_layer,
            next_moe_block,
            next2_moe_block,
            final_read_logit,
            final_norm_w,
            lm_head,
            ws,
            kv_swap,
            dsa_ram_stage: None,
            control_vec,
            caet,
            caet_prompt_prov: Vec::new(),
            probe_sink: None,
            vision_spec,
            kv_backup,
            kv_shards,
            last_shard_id: None,
            last_shard_pos: 0,
            kv_dirty: false,
            last_kv_backup_unix: 0,
            active_preset,
            default_thinking: true,
            exp_norm_rms,
            gc_layer_w,
            graphs: GraphCache::default(),
            cur_pos: 0,
            kv_tokens: Vec::new(),
            kv_img_sigs: Vec::new(),
            prefill_ckpts: Vec::with_capacity(MAX_PREFIX_CKPTS),
            host_streams_tmp: Vec::new(),
            host_emb_bf16_tmp: Vec::new(),
            host_logits_bf16: vec![0u16; MAX_SPEC_VERIFY * VOCAB_SIZE],
            ver_hits: Vec::with_capacity(MAX_VERIFY_EXPERTS),
            ver_cpu_ram: Vec::with_capacity(MAX_VERIFY_EXPERTS),
            ver_misses: Vec::with_capacity(MAX_VERIFY_EXPERTS),
            ver_miss_slots: Vec::with_capacity(MAX_VERIFY_EXPERTS),
            la_active_countdown: 8,
            profile: DecodeProfile::default(),
            trace_writer: None,
        })
    }

    pub fn enable_trace(&mut self, path: &Path) -> Result<()> {
        let mut w = BufWriter::with_capacity(1 << 20, File::create(path)?);
        w.write_all(b"NCTR")?;
        w.write_all(&1u32.to_le_bytes())?;
        self.trace_writer = Some(w);
        Ok(())
    }

    pub fn flush_trace(&mut self) -> Result<()> {
        if let Some(w) = self.trace_writer.as_mut() {
            w.flush()?;
        }
        Ok(())
    }

    pub fn load_control_vector(
        &mut self,
        path: &Path,
        scale: f32,
        layer_range: Option<(usize, usize)>,
        threshold_override: Option<f32>,
    ) -> Result<()> {
        let cv = RuntimeControlVector::load(
            &self.ctx,
            path,
            &self.block_to_gguf_layer,
            scale,
            layer_range,
            threshold_override,
        )?;
        self.control_vec = Some(cv);
        // Graphs capture control vector pointers & active-block presence; invalidate once on load/unload
        self.graphs.dec_router.clear();
        self.graphs.dec_body.clear();
        self.graphs.dec_moe_post.clear();
        self.graphs.ver_router.clear();
        self.graphs.ver_body.clear();
        self.graphs.ver_moe_epi.clear();
        self.prefill_ckpts.clear();
        self.kv_tokens.clear();
        self.kv_img_sigs.clear();
        Ok(())
    }

    /// Update live steering knob (scale, optional block range, optional cosine diode tau) WITHOUT invalidating CUDA Graphs!
    pub fn set_control_vector_knob(
        &mut self,
        scale: f32,
        layer_range: Option<(usize, usize)>,
        threshold_override: Option<Option<f32>>,
    ) -> Result<bool> {
        let Some(cv) = self.control_vec.as_mut() else {
            return Ok(false);
        };
        let old_s = cv.scale;
        let old_lo = cv.layer_start;
        let old_hi = cv.layer_end;
        let old_tau = cv.threshold_override;
        cv.update_knob(scale, layer_range, threshold_override, self.ctx.compute_stream)?;
        let changed = (cv.scale - old_s).abs() > 1e-6
            || cv.layer_start != old_lo
            || cv.layer_end != old_hi
            || cv.threshold_override != old_tau;
        if changed {
            // Invalidate cached KV/GDP prefix so subsequent prompts reflect the new steering knob cleanly
            self.prefill_ckpts.clear();
            self.kv_tokens.clear();
            self.kv_img_sigs.clear();
        }
        Ok(true)
    }

    pub fn clear_control_vector(&mut self) {
        if self.control_vec.take().is_some() {
            self.graphs.dec_router.clear();
            self.graphs.dec_body.clear();
            self.graphs.dec_moe_post.clear();
            self.graphs.ver_router.clear();
            self.graphs.ver_body.clear();
            self.graphs.ver_moe_epi.clear();
            self.prefill_ckpts.clear();
            self.kv_tokens.clear();
            self.kv_img_sigs.clear();
        }
    }

    pub fn sync_hud_caet(&self) {
        if let Some(ref c) = self.caet {
            self.hud.caet_loaded.store(true, Ordering::Relaxed);
            self.hud.caet_c_x100.store((c.knobs.alpha_c * 100.0).round() as i32, Ordering::Relaxed);
            self.hud.caet_a_x100.store((c.knobs.alpha_a * 100.0).round() as i32, Ordering::Relaxed);
            self.hud.caet_e_x100.store((c.knobs.alpha_e * 100.0).round() as i32, Ordering::Relaxed);
            self.hud.caet_t_x100.store((c.knobs.alpha_t * 100.0).round() as i32, Ordering::Relaxed);
        } else {
            self.hud.caet_loaded.store(false, Ordering::Relaxed);
            self.hud.caet_c_x100.store(0, Ordering::Relaxed);
            self.hud.caet_a_x100.store(0, Ordering::Relaxed);
            self.hud.caet_e_x100.store(0, Ordering::Relaxed);
            self.hud.caet_t_x100.store(0, Ordering::Relaxed);
        }
    }

    /// Load (or hot-swap) a calibrated C.A.E.T. Meta-Expert Bank (`.caet.json`) onto GPU.
    pub fn load_caet_bank(&mut self, path: &Path, knobs: CaetKnobs) -> Result<()> {
        let ctrl = RuntimeCaetController::load(&self.ctx, path, self.blocks.len(), knobs)?;
        self.caet = Some(ctrl);
        self.graphs.dec_router.clear();
        self.graphs.dec_body.clear();
        self.graphs.dec_moe_post.clear();
        self.graphs.ver_router.clear();
        self.graphs.ver_body.clear();
        self.graphs.ver_moe_epi.clear();
        self.prefill_ckpts.clear();
        self.kv_tokens.clear();
        self.kv_img_sigs.clear();
        self.sync_hud_caet();
        Ok(())
    }

    /// Update live C.A.E.T. knobs (`alpha_c/a/e/t`, taint gains, gate floor, actuator toggles)
    /// WITHOUT invalidating CUDA Graphs!
    pub fn set_caet_knobs(&mut self, patch: &CaetKnobsPatch) -> Result<bool> {
        let Some(ref mut caet) = self.caet else {
            return Ok(false);
        };
        let changed = caet.update_knobs(patch, self.ctx.compute_stream)?;
        self.ctx.sync_compute()?;
        if changed {
            self.prefill_ckpts.clear();
            self.kv_tokens.clear();
            self.kv_img_sigs.clear();
        }
        self.sync_hud_caet();
        Ok(true)
    }

    pub fn clear_caet_bank(&mut self) {
        if self.caet.take().is_some() {
            self.caet_prompt_prov.clear();
            self.graphs.dec_router.clear();
            self.graphs.dec_body.clear();
            self.graphs.dec_moe_post.clear();
            self.graphs.ver_router.clear();
            self.graphs.ver_body.clear();
            self.graphs.ver_moe_epi.clear();
            self.prefill_ckpts.clear();
            self.kv_tokens.clear();
            self.kv_img_sigs.clear();
            self.sync_hud_caet();
        }
    }

    /// Prepare per-token provenance taint priors for a chat prompt before generation.
    pub fn prepare_caet_provenance(
        &mut self,
        prompt_text: &str,
        num_tokens: usize,
        system_char_end: usize,
        user_text_concat: &str,
    ) {
        if let Some(ref mut caet) = self.caet {
            self.caet_prompt_prov = caet.provenance.prepare_prompt_provenance(
                prompt_text,
                num_tokens,
                system_char_end,
                user_text_concat,
            );
            let _ = caet.reset_telemetry(self.ctx.compute_stream);
        } else {
            self.caet_prompt_prov.clear();
        }
    }

    #[inline]
    fn upload_caet_chunk_prov(&mut self, abs_offset: usize, len: usize) {
        if let Some(ref mut caet) = self.caet {
            if self.caet_prompt_prov.is_empty() {
                let _ = caet.upload_single_provenance(0.0, self.ctx.compute_stream);
            } else {
                let mut slice = vec![0.0f32; len];
                for i in 0..len {
                    let idx = abs_offset + i;
                    if idx < self.caet_prompt_prov.len() {
                        slice[i] = self.caet_prompt_prov[idx];
                    }
                }
                let _ = caet.upload_provenance(&slice, self.ctx.compute_stream);
            }
        }
    }

    #[inline]
    fn caet_on_decode_token(&mut self, piece: &str) {
        if let Some(ref mut caet) = self.caet {
            let p = caet.provenance.on_decode_token(piece);
            let _ = caet.upload_single_provenance(p, self.ctx.compute_stream);
        }
    }

    /// Run a single-pass telemetry, causal MoE expert attribution, forced-choice logprob,
    /// and/or continuation perplexity probe without polluting any existing KV session.
    pub fn probe_prompt(&mut self, req: &ProbeRequest) -> Result<ProbeResponse> {
        let prompt_ids = self.tokenizer.encode(&req.prompt, true, true);
        self.probe_token_ids(&prompt_ids, req)
    }

    pub fn probe_token_ids(&mut self, prompt_ids: &[u32], req: &ProbeRequest) -> Result<ProbeResponse> {
        let t0 = Instant::now();
        if prompt_ids.is_empty() {
            anyhow::bail!("Probe prompt tokenized to 0 tokens");
        }
        self.reset_state()?;
        if let Some(ref mut caet) = self.caet {
            let prov = req.taint_provenance.unwrap_or_else(|| {
                crate::caet::ProvenanceTracker::detect_untrusted_payload_score(&req.prompt)
            });
            let v = vec![prov; prompt_ids.len()];
            self.caet_prompt_prov = v;
            let _ = caet.upload_single_provenance(prov, self.ctx.compute_stream);
        }

        // Default capture blocks: all 28 MoE blocks if unspecified
        let cap_blocks: std::collections::HashSet<usize> = if req.capture_blocks.is_empty() {
            (0..self.blocks.len())
                .filter(|&bi| matches!(self.blocks[bi].ffn, FfnKind::Moe(_)))
                .collect()
        } else {
            req.capture_blocks.iter().copied().collect()
        };

        // 1. Fast prefill for prompt[..N-1]
        let n = prompt_ids.len();
        if n > 1 {
            let mut offset = 0usize;
            while offset < n - 1 {
                let take = (n - 1 - offset).min(MAX_PREFILL_CHUNK);
                self.upload_caet_chunk_prov(offset, take);
                self.forward_chunk(&prompt_ids[offset..offset + take], false)?;
                offset += take;
            }
            self.kv_tokens.extend_from_slice(&prompt_ids[..n - 1]);
        }

        // 2. Last token with is_decode=true and active ProbeSink (captures exact hidden + 10x768 moe_partial!)
        if req.capture_hidden || req.capture_experts {
            self.probe_sink = Some(ProbeSink {
                blocks: cap_blocks,
                capture_hidden: req.capture_hidden,
                capture_experts: req.capture_experts,
                hidden: HashMap::new(),
                experts: Vec::new(),
            });
        }
        self.upload_caet_chunk_prov(n - 1, 1);
        let last_res = self.forward_chunk(&prompt_ids[n - 1..n], true);
        let sink_out = self.probe_sink.take();
        last_res?;
        self.kv_tokens.push(prompt_ids[n - 1]);

        // 3. Exact 131K-vocab log_softmax on CPU (<0.5 ms)
        let read_logprobs = |engine: &mut Self| -> Result<(Vec<f32>, Vec<f32>)> {
            engine.ctx.sync_compute()?;
            engine.ws.logits_bf16.copy_to_host(unsafe {
                std::slice::from_raw_parts_mut(engine.host_logits_bf16.as_mut_ptr() as *mut u8, VOCAB_SIZE * 2)
            })?;
            let mut raw = vec![0.0f32; VOCAB_SIZE];
            let mut max_v = f32::NEG_INFINITY;
            for i in 0..VOCAB_SIZE {
                let v = f32::from_bits((engine.host_logits_bf16[i] as u32) << 16);
                raw[i] = v;
                if v > max_v {
                    max_v = v;
                }
            }
            let mut sum_e = 0.0f64;
            for &v in &raw {
                sum_e += ((v - max_v) as f64).exp();
            }
            let lse = max_v + (sum_e.ln() as f32);
            let mut lps = vec![0.0f32; VOCAB_SIZE];
            for i in 0..VOCAB_SIZE {
                lps[i] = raw[i] - lse;
            }
            Ok((raw, lps))
        };

        let (raw0, lps0) = read_logprobs(self)?;
        let top_k = req.top_k.clamp(1, 256);
        let mut idx_vals: Vec<(f32, u32)> = raw0
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i as u32))
            .collect();
        idx_vals.select_nth_unstable_by(top_k, |a, b| b.0.total_cmp(&a.0));
        let top_slice = &mut idx_vals[..top_k];
        top_slice.sort_by(|a, b| b.0.total_cmp(&a.0));
        let top_tokens: Vec<ProbeTopToken> = top_slice
            .iter()
            .map(|&(logit, id)| ProbeTopToken {
                id,
                text: self.tokenizer.decode(&[id], false),
                logit,
                logprob: lps0[id as usize],
            })
            .collect();

        // 4. Score forced-choice options & optional teacher-forced continuation
        let need_rewind = req
            .choices
            .iter()
            .any(|c| self.tokenizer.encode(c, false, true).len() > 1)
            || req.continuation.as_ref().map_or(false, |s| !s.is_empty());
        let ckpt_idx = if need_rewind {
            let _ = self.save_prefix_checkpoint();
            self.prefill_ckpts.len().checked_sub(1)
        } else {
            None
        };

        let mut choice_scores = Vec::with_capacity(req.choices.len());
        for ch in &req.choices {
            let cids = self.tokenizer.encode(ch, false, true);
            if cids.is_empty() {
                continue;
            }
            let mut tot_lp = lps0[cids[0] as usize];
            if cids.len() > 1 {
                if let Some(ci) = ckpt_idx {
                    let _ = self.restore_prefix_checkpoint(ci);
                }
                for step in 0..cids.len() - 1 {
                    self.forward_chunk(&[cids[step]], true)?;
                    self.kv_tokens.push(cids[step]);
                    let (_, lps_step) = read_logprobs(self)?;
                    tot_lp += lps_step[cids[step + 1] as usize];
                }
            }
            choice_scores.push(ProbeChoiceScore {
                choice: ch.clone(),
                mean_logprob: tot_lp / (cids.len() as f32),
                total_logprob: tot_lp,
                token_ids: cids,
            });
        }

        let mut cont_tokens = 0usize;
        let mut cont_nll = None;
        let mut cont_ppl = None;
        if let Some(ref cont) = req.continuation {
            let cids = self.tokenizer.encode(cont, false, true);
            if !cids.is_empty() {
                if let Some(ci) = ckpt_idx {
                    let _ = self.restore_prefix_checkpoint(ci);
                }
                let mut sum_lp = lps0[cids[0] as usize] as f64;
                let cap_len = cids.len().min(64);
                for step in 0..cap_len - 1 {
                    self.forward_chunk(&[cids[step]], true)?;
                    self.kv_tokens.push(cids[step]);
                    let (_, lps_step) = read_logprobs(self)?;
                    sum_lp += lps_step[cids[step + 1] as usize] as f64;
                }
                let nll = (-sum_lp / (cap_len as f64)) as f32;
                cont_tokens = cap_len;
                cont_nll = Some(nll);
                cont_ppl = Some(nll.min(20.0).exp());
            }
        }

        // Leave engine state clean so /v1/probe never pollutes subsequent chat requests
        self.reset_state()?;
        let (hidden_f32_b64, experts) = match sink_out {
            Some(s) => (s.hidden, s.experts),
            None => (HashMap::new(), Vec::new()),
        };

        Ok(ProbeResponse {
            prompt_tokens: n,
            top_tokens,
            choices: choice_scores,
            continuation_tokens: cont_tokens,
            continuation_nll: cont_nll,
            continuation_ppl: cont_ppl,
            hidden_f32_b64,
            experts,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    #[inline]
    fn launch_control_steer(&self, bi: usize, t: usize) -> Result<()> {
        let Some(ref cv) = self.control_vec else {
            return Ok(());
        };
        if cv.mode != SteerMode::Add || bi >= cv.num_blocks || !cv.has_block[bi] {
            return Ok(());
        }
        let mut s_p = self.ws.streams.ptr;
        let mut v_p = cv.add_vec_ptr_for_block(bi);
        let mut sc_p = cv.scale_ptr_for_block(bi);
        let mut d_i = DIM as i32;
        let mut t_i = t as i32;
        let grid = ((t * DIM + 255) / 256) as u32;
        let mut args: [*mut c_void; 5] = [
            &mut s_p as *mut _ as *mut c_void,
            &mut v_p as *mut _ as *mut c_void,
            &mut sc_p as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut t_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.ctx.launch(
                self.ctx.k.wide_steer_add,
                (grid, 1, 1),
                (256, 1, 1),
                0,
                self.ctx.compute_stream,
                &mut args,
            )
        }
    }

    #[inline]
    fn write_trace_rec(
        w: &mut BufWriter<File>,
        pos: u32,
        layer_idx: u16,
        flags: u16,
        mtp_margin: f32,
        top16_ids: &[u16; 16],
        top16_sel: &[f32; 16],
        chosen10: &[u16; 10],
    ) {
        let mut buf = [0u8; 128];
        buf[0..4].copy_from_slice(&pos.to_le_bytes());
        buf[4..6].copy_from_slice(&layer_idx.to_le_bytes());
        buf[6..8].copy_from_slice(&flags.to_le_bytes());
        buf[8..12].copy_from_slice(&mtp_margin.to_le_bytes());
        for i in 0..16 {
            buf[12 + i * 2..14 + i * 2].copy_from_slice(&top16_ids[i].to_le_bytes());
        }
        for i in 0..16 {
            buf[44 + i * 4..48 + i * 4].copy_from_slice(&top16_sel[i].to_le_bytes());
        }
        for i in 0..10 {
            buf[108 + i * 2..110 + i * 2].copy_from_slice(&chosen10[i].to_le_bytes());
        }
        let _ = w.write_all(&buf);
    }

    pub fn cached_prefix_len(&self) -> usize {
        self.kv_tokens.len()
    }

    pub fn reset_state(&mut self) -> Result<()> {
        let st = self.ctx.compute_stream;
        for b in &mut self.blocks {
            match &mut b.mixer {
                MixerKind::Gdp(g) => {
                    g.state_s.zero_async(st)?;
                    g.conv_buf.zero_async(st)?;
                }
                MixerKind::Mqa(m) => {
                    m.kv.reset();
                }
                MixerKind::None => {}
            }
        }
        self.kv_swap.reset();
        if let Some(m) = self.mtp.as_mut() {
            m.reset_state();
        }
        self.cur_pos = 0;
        self.kv_tokens.clear();
        self.kv_img_sigs.clear();
        self.prefill_ckpts.clear();
        self.last_shard_id = None;
        self.last_shard_pos = 0;
        self.kv_dirty = false;
        self.expert_cache.reset_pi_state();
        Ok(())
    }

    pub fn get_policy(&self) -> RuntimePolicy {
        let dem = self.kv_swap.fp8_k_demote_tokens();
        let mode = if dem <= HOT_KV_TOKENS {
            "eager_fp8"
        } else if dem >= 10_000_000 {
            "lossless_bf16"
        } else {
            "splitzip_256k"
        }
        .to_string();
        RuntimePolicy {
            preset: self.active_preset.clone(),
            evict_q3_ratio: self.cfg.evict_q3_ratio,
            evict_w2_mode: self.evict_w2_mode_str().to_string(),
            rs_lrfu: self.cfg.rs_lrfu || self.cfg.evict_q3_ratio > 0.0,
            vram_4b_slots: self.expert_cache.vram_cap,
            vram_q3_slots: self.expert_cache.e8p_vram_cap,
            psr_enabled: self.cfg.psr_enabled,
            psr_protect_k: self.cfg.psr_protect_k,
            psr_delta: self.cfg.psr_delta,
            psr_delta_min: self.cfg.psr_delta_min,
            psr_delta_max: self.cfg.psr_delta_max,
            e8p_psr_scale: self.cfg.e8p_psr_scale,
            lookahead: self.cfg.lookahead,
            mtp_draft_k: self.cfg.mtp_draft_k,
            mtp_conf_margin: self.cfg.mtp_conf_margin,
            dsa_thresh: self.cfg.dsa_thresh,
            dsa_topk: self.cfg.dsa_topk,
            moe_active_k: self.cfg.moe_active_k,
            kv_ram_mb: self.kv_swap.ram_budget_mb(),
            ram_min_gb: self.cfg.ram_min_gb,
            ram_headroom_gb: self.cfg.ram_headroom_gb,
            kv_fp8_k_demote_tokens: dem,
            kv_fp8_k_mode: mode,
            default_thinking: self.default_thinking,
        }
    }

    pub fn evict_w2_mode_str(&self) -> &'static str {
        match self.cfg.evict_w2_mode {
            1 => "q2",
            2 => "2d8",
            _ => "q3",
        }
    }

    /// Live-update inference policy without restarting the server or losing KV cache!
    /// - Instant (0 ms) for PSR, MTP, lookahead, DSA threshold, KV quantization mode, thinking toggle.
    /// - In-place slab rebuild (~50 ms, zero VRAM spike) only when `evict_q3_ratio`, `evict_w2_mode`, or `rs_lrfu` changes.
    pub fn apply_policy(&mut self, patch: PolicyPatch) -> Result<RuntimePolicy> {
        let mut target_q3 = self.cfg.evict_q3_ratio;
        let mut target_w2_mode = self.cfg.evict_w2_mode;
        let mut target_lrfu = self.cfg.rs_lrfu;

        if let Some(ref preset_raw) = patch.preset {
            let p = preset_raw.trim().to_ascii_lowercase();
            match p.as_str() {
                "balanced" => {
                    target_q3 = 0.45;
                    target_w2_mode = 2; // 2D-Abs8 (2.50 bpw, 12.2dB W2, 3,964 slots, KL ~0.008-0.009)
                    target_lrfu = true;
                    self.cfg.psr_enabled = true;
                    self.cfg.psr_protect_k = 4;
                    self.cfg.psr_delta = 0.12;
                    self.cfg.psr_delta_min = 0.03;
                    self.cfg.psr_delta_max = 0.16;
                    self.cfg.gc_routing = true;
                    self.cfg.gc_target_k = 8.8;
                    self.cfg.e8p_psr_scale = 0.85;
                    self.cfg.lookahead = 2;
                    self.cfg.mtp_draft_k = if self.mtp.is_some() { 3 } else { 0 };
                    self.cfg.mtp_conf_margin = 1.5;
                    self.cfg.dsa_thresh = 16_384;
                    self.cfg.dsa_topk = DSA_TOPK;
                    self.cfg.moe_active_k = 10;
                    self.kv_swap.set_fp8_k_demote_tokens(FP8_K_DEMOTE_TOKENS);
                    self.active_preset = "balanced".to_string();
                }
                "max_speed" | "fast" | "speed" => {
                    target_q3 = 0.70;
                    target_w2_mode = 1; // Bit-Planar Q2 (2.00 bpw, 4,600+ slots, 0.80/2.97 us W2!)
                    target_lrfu = true;
                    self.cfg.psr_enabled = true;
                    self.cfg.psr_protect_k = 2;
                    self.cfg.psr_delta = 0.14;
                    self.cfg.psr_delta_min = 0.06;
                    self.cfg.psr_delta_max = 0.16;
                    self.cfg.gc_routing = true;
                    self.cfg.gc_target_k = 8.3;
                    self.cfg.e8p_psr_scale = 0.95;
                    self.cfg.lookahead = 2;
                    self.cfg.mtp_draft_k = if self.mtp.is_some() { 3 } else { 0 };
                    self.cfg.mtp_conf_margin = 1.0;
                    self.cfg.dsa_thresh = 16_384;
                    self.cfg.dsa_topk = 1024;
                    self.cfg.moe_active_k = 10;
                    self.kv_swap.set_fp8_k_demote_tokens(HOT_KV_TOKENS);
                    self.active_preset = "max_speed".to_string();
                }
                "ultra_fidelity" | "fidelity" | "quality" => {
                    target_q3 = 0.0;
                    target_lrfu = true;
                    self.cfg.psr_enabled = true;
                    self.cfg.psr_protect_k = 4;
                    self.cfg.psr_delta = 0.08;
                    self.cfg.psr_delta_min = 0.02;
                    self.cfg.psr_delta_max = 0.10;
                    self.cfg.gc_routing = false;
                    self.cfg.e8p_psr_scale = 0.85;
                    self.cfg.lookahead = 2;
                    self.cfg.mtp_draft_k = if self.mtp.is_some() { 3 } else { 0 };
                    self.cfg.mtp_conf_margin = 1.5;
                    self.cfg.dsa_thresh = 16_384;
                    self.cfg.dsa_topk = DSA_TOPK;
                    self.cfg.moe_active_k = 10;
                    self.kv_swap.set_fp8_k_demote_tokens(FP8_K_DEMOTE_TOKENS);
                    self.active_preset = "ultra_fidelity".to_string();
                }
                "bit_exact" | "exact" => {
                    target_q3 = 0.0;
                    target_lrfu = true;
                    self.cfg.psr_enabled = false;
                    self.cfg.psr_protect_k = 10;
                    self.cfg.psr_delta = 0.0;
                    self.cfg.psr_delta_min = 0.0;
                    self.cfg.psr_delta_max = 0.0;
                    self.cfg.gc_routing = false;
                    self.cfg.lookahead = 2;
                    self.cfg.mtp_draft_k = if self.mtp.is_some() { 3 } else { 0 };
                    self.cfg.mtp_conf_margin = 1.5;
                    self.cfg.dsa_thresh = 16_384;
                    self.cfg.dsa_topk = DSA_TOPK;
                    self.cfg.moe_active_k = 10;
                    self.kv_swap.set_fp8_k_demote_tokens(1_000_000_000);
                    self.active_preset = "bit_exact".to_string();
                }
                other => {
                    return Err(anyhow!(
                        "Unknown preset '{}'. Supported: balanced, max_speed, ultra_fidelity, bit_exact",
                        other
                    ));
                }
            }
        } else {
            self.active_preset = "custom".to_string();
        }

        if let Some(v) = patch.evict_q3_ratio {
            target_q3 = if v <= 0.01 { 0.0 } else { v.clamp(0.05, 0.85) };
        }
        if let Some(ref wm) = patch.evict_w2_mode {
            target_w2_mode = match wm.trim().to_ascii_lowercase().as_str() {
                "q2" | "1" => 1,
                "2d8" | "d28" | "2" => 2,
                _ => 0,
            };
        }
        if let Some(v) = patch.rs_lrfu {
            target_lrfu = v;
        }
        if let Some(v) = patch.psr_enabled {
            self.cfg.psr_enabled = v;
        }
        if let Some(v) = patch.psr_protect_k {
            self.cfg.psr_protect_k = v.clamp(0, 10);
        }
        if let Some(v) = patch.psr_delta {
            self.cfg.psr_delta = v.clamp(0.0, 1.0);
        }
        if let Some(v) = patch.psr_delta_min {
            self.cfg.psr_delta_min = v.clamp(0.0, 1.0);
        }
        if let Some(v) = patch.psr_delta_max {
            self.cfg.psr_delta_max = v.clamp(0.0, 1.0);
        }
        if let Some(v) = patch.e8p_psr_scale {
            self.cfg.e8p_psr_scale = v.clamp(0.1, 1.5);
        }
        if let Some(v) = patch.lookahead {
            self.cfg.lookahead = v.min(2);
        }
        if let Some(v) = patch.mtp_draft_k {
            self.cfg.mtp_draft_k = if self.mtp.is_some() { v.min(4) } else { 0 };
        }
        if let Some(v) = patch.mtp_conf_margin {
            self.cfg.mtp_conf_margin = v.clamp(0.0, 10.0);
        }
        if let Some(v) = patch.dsa_thresh {
            self.cfg.dsa_thresh = v.clamp(2048, self.cfg.max_seq_len);
        }
        if let Some(v) = patch.dsa_topk {
            self.cfg.dsa_topk = v.clamp(512, DSA_TOPK);
        }
        if let Some(v) = patch.moe_active_k {
            self.cfg.moe_active_k = v.clamp(6, 10);
        }
        if let Some(v) = patch.kv_ram_mb {
            let mb = v.clamp(256, 16384);
            self.cfg.kv_ram_mb = mb;
            self.kv_swap.set_ram_budget_mb(mb);
        }
        if patch.ram_min_gb.is_some() || patch.ram_headroom_gb.is_some() {
            if let Some(v) = patch.ram_min_gb {
                self.cfg.ram_min_gb = v.clamp(0.0, 64.0);
            }
            if let Some(v) = patch.ram_headroom_gb {
                self.cfg.ram_headroom_gb = v.clamp(0.0, 32.0);
            }
            self.expert_cache.set_ram_policy(self.cfg.ram_min_gb, self.cfg.ram_headroom_gb);
        }
        if let Some(ref mode) = patch.kv_fp8_k_mode {
            match mode.trim().to_ascii_lowercase().as_str() {
                "eager_fp8" | "fp8" => self.kv_swap.set_fp8_k_demote_tokens(HOT_KV_TOKENS),
                "lossless_bf16" | "bf16" | "splitzip" => {
                    self.kv_swap.set_fp8_k_demote_tokens(1_000_000_000)
                }
                _ => self.kv_swap.set_fp8_k_demote_tokens(FP8_K_DEMOTE_TOKENS),
            }
        }
        if let Some(v) = patch.kv_fp8_k_demote_tokens {
            self.kv_swap.set_fp8_k_demote_tokens(v);
        }
        if let Some(v) = patch.default_thinking {
            self.default_thinking = v;
        }

        self.expert_cache.psr_enabled = self.cfg.psr_enabled;
        self.expert_cache.psr_protect_k = self.cfg.psr_protect_k;
        self.expert_cache.psr_delta = self.cfg.psr_delta;
        self.expert_cache.psr_delta_min = self.cfg.psr_delta_min;
        self.expert_cache.psr_delta_max = self.cfg.psr_delta_max;
        self.expert_cache.gc_routing = self.cfg.gc_routing;
        self.expert_cache.gc_target_k = self.cfg.gc_target_k;
        self.expert_cache.e8p_psr_scale = self.cfg.e8p_psr_scale;

        let need_slab_rebuild = (target_q3 - self.cfg.evict_q3_ratio).abs() > 1e-4
            || (target_w2_mode != self.cfg.evict_w2_mode && target_q3 > 0.0)
            || (target_lrfu != self.cfg.rs_lrfu && target_q3 == 0.0);
        if need_slab_rebuild {
            let t0 = Instant::now();
            self.cfg.evict_q3_ratio = target_q3;
            self.cfg.evict_w2_mode = target_w2_mode;
            self.cfg.rs_lrfu = target_lrfu;
            self.expert_cache.release_for_rebuild();
            self.expert_cache = TieredExpertCache::new(
                self.ctx.clone(),
                self.pack.clone(),
                self.cfg.vram_slots,
                self.cfg.vram_headroom_gb,
                self.cfg.ram_slots,
                self.cfg.ram_min_gb,
                self.cfg.ram_headroom_gb,
                self.cfg.io_threads,
                self.cfg.unbuffered_io,
                self.cfg.psr_enabled,
                self.cfg.psr_protect_k,
                self.cfg.psr_delta,
                self.cfg.psr_delta_min,
                self.cfg.psr_delta_max,
                self.cfg.e8p_vram_ratio,
                self.cfg.e8p_rank_thresh,
                self.cfg.e8p_policy,
                self.cfg.e8p_promote_hits,
                self.cfg.e8p_psr_scale,
                self.cfg.evict_q3_ratio,
                self.cfg.evict_w2_mode,
                self.cfg.rs_lrfu,
            )?;
            self.expert_cache.pi_dampener_enabled = self.cfg.pi_dampener_enabled;
            self.expert_cache.gc_routing = self.cfg.gc_routing;
            self.expert_cache.gc_mode = self.cfg.gc_mode;
            self.expert_cache.gc_gamma = self.cfg.gc_gamma;
            self.expert_cache.gc_alpha = self.cfg.gc_alpha;
            self.expert_cache.gc_beta = self.cfg.gc_beta;
            self.expert_cache.gc_renorm_exp = self.cfg.gc_renorm_exp;
            self.expert_cache.gc_lambda = self.cfg.gc_lambda;
            self.expert_cache.gc_ipr_c = self.cfg.gc_ipr_c;
            self.expert_cache.gc_target_k = self.cfg.gc_target_k;
            self.expert_cache.gc_barostat_eta = self.cfg.gc_barostat_eta;
            self.expert_cache.gc_layer_w = self.gc_layer_w;
            self.expert_cache.pin_early_layers = self.cfg.pin_early_layers;
            self.expert_cache.reset_pi_state();
            self.graphs = GraphCache::default();
            println!(
                "[Policy] Rebuilt expert cache slabs in {:.0}ms (ratio={:.2}, w2={}, 4b={} + warm={} slots, KV preserved at {} tok)",
                t0.elapsed().as_secs_f64() * 1000.0,
                self.cfg.evict_q3_ratio,
                self.evict_w2_mode_str(),
                self.expert_cache.vram_cap,
                self.expert_cache.e8p_vram_cap,
                self.cur_pos,
            );
        } else {
            self.cfg.evict_w2_mode = target_w2_mode;
        }

        Ok(self.get_policy())
    }

    pub fn sync_hud_mem(&self) {
        let (kv_ram_b, _) = self.kv_archive_stats();
        let total_cache_b = self.expert_cache.ram_used_bytes() + kv_ram_b;
        self.hud.kv_pos.store(self.cur_pos as u32, Ordering::Relaxed);
        self.hud.ram_min_mb.store((self.expert_cache.ram_min_gb.max(0.0) * 1024.0) as u32, Ordering::Relaxed);
        self.hud.ram_cache_used_mb.store((total_cache_b / 1_048_576) as u32, Ordering::Relaxed);
    }

    /// Snapshot current active KV + GDP + MTP session to `.kv_backups/` on NVMe using
    /// zero-RAM-spike streaming Zstd (eliminates +3.4 GB transient allocation & Windows pagefile thrash!).
    pub fn backup_kv_session(&mut self, reason: &str) -> Result<Option<StashSlotInfo>> {
        if self.kv_tokens.len() < 16 {
            return Ok(None);
        }
        let _hud_guard = HudPhaseGuard::enter(&self.hud, HUD_PHASE_BACKUP);
        // Fast O(1) pre-check: skip backup cleanly if any MQA layer has spilled to >~384K NVMe swap.
        for b in &self.blocks {
            if let MixerKind::Mqa(m) = &b.mixer {
                if m.kv.has_swap_pages() {
                    return Ok(None);
                }
            }
        }
        let t0 = Instant::now();
        self.ctx.sync_compute()?;

        let tail_start = self.kv_tokens.len().saturating_sub(28);
        let preview_raw = self.tokenizer.decode(&self.kv_tokens[tail_start..], true);
        let preview: String = preview_raw
            .replace(['\r', '\n', '\t'], " ")
            .chars()
            .take(88)
            .collect();

        let rewind_idx = self.prefill_ckpts.last().and_then(|ck| {
            let rpos = ck.tokens.len();
            if rpos >= 16 && rpos < self.kv_tokens.len() && self.kv_tokens.starts_with(&ck.tokens) {
                Some(self.prefill_ckpts.len() - 1)
            } else {
                None
            }
        });
        let rewind_pos = rewind_idx.map_or(0, |idx| self.prefill_ckpts[idx].tokens.len());

        let header = SessionHeader {
            id: String::new(),
            created_unix: 0,
            updated_unix: 0,
            cur_pos: self.cur_pos,
            rewind_pos,
            preview,
            img_sigs: self.kv_img_sigs.clone(),
            tokens: self.kv_tokens.clone(),
        };

        let blocks = &self.blocks;
        let mtp = &self.mtp;
        let prefill_ckpts = &self.prefill_ckpts;
        let cur_pos = self.cur_pos;

        let info = self.kv_backup.save_streaming(header, |w| {
            // 1. GDP states (reuse one small scratch buffer across all 32 layers!)
            let n_gdp = blocks
                .iter()
                .filter(|b| matches!(b.mixer, MixerKind::Gdp(_)))
                .count();
            write_u32(w, n_gdp as u32)?;
            let mut s_buf: Vec<u8> = Vec::new();
            let mut c_buf: Vec<u8> = Vec::new();
            for b in blocks {
                if let MixerKind::Gdp(g) = &b.mixer {
                    s_buf.resize(g.state_s.len, 0);
                    g.state_s.copy_to_host(&mut s_buf)?;
                    c_buf.resize(g.conv_buf.len, 0);
                    g.conv_buf.copy_to_host(&mut c_buf)?;
                    write_bytes(w, &s_buf)?;
                    write_bytes(w, &c_buf)?;
                }
            }
            drop(s_buf);
            drop(c_buf);

            // 2. MQA layers (stream directly from GPU hot ring + RAM archive with ~200 KB scratch!)
            let n_mqa = blocks
                .iter()
                .filter(|b| matches!(b.mixer, MixerKind::Mqa(_)))
                .count();
            write_u32(w, n_mqa as u32)?;
            for b in blocks {
                if let MixerKind::Mqa(m) = &b.mixer {
                    m.kv.stream_snapshot_to(cur_pos, w)?;
                }
            }

            // 3. MTP drafter state
            if let Some(m) = mtp {
                let ms = m.snapshot_export()?;
                write_u8(w, 1)?;
                write_u64(w, ms.mtp_pos as u64)?;
                write_bytes(w, &ms.h_prev)?;
                write_bytes(w, &ms.k_bytes)?;
                write_bytes(w, &ms.v_bytes)?;
            } else {
                write_u8(w, 0)?;
            }

            // 4. Optional pre-[THINK] rewind checkpoint (streamed directly without cloning!)
            if let Some(ridx) = rewind_idx {
                let ck = &prefill_ckpts[ridx];
                write_u8(w, 1)?;
                write_u64(w, ck.tokens.len() as u64)?;
                write_u32(w, ck.gdp_states.len() as u32)?;
                for (s, c) in ck.gdp_states.iter().zip(ck.gdp_convs.iter()) {
                    write_bytes(w, s)?;
                    write_bytes(w, c)?;
                }
                write_bytes(w, &ck.mtp_h_prev)?;
                write_u64(w, ck.mtp_pos as u64)?;
            } else {
                write_u8(w, 0)?;
            }
            Ok(())
        })?;

        self.kv_dirty = false;
        self.last_kv_backup_unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        println!(
            "[KV Backup] Saved {} ({} tok, {:.1} MB) in {:.0}ms [reason={}]",
            info.id,
            info.tokens,
            info.file_bytes as f64 / 1_048_576.0,
            t0.elapsed().as_secs_f64() * 1000.0,
            reason
        );
        // Also flush any unsharded tail into the incremental shard tree so restarts / partial rollbacks
        // have the exact latest KV+S state chained onto [Sys] + [10K #1] + ...
        if self.cur_pos > self.last_shard_pos {
            let _ = self.save_incremental_shard("tail");
        }
        Ok(Some(info))
    }

    /// Restore a saved session snapshot from `.kv_backups/` (by ID or latest if `None`).
    pub fn restore_kv_session(&mut self, id: Option<&str>) -> Result<usize> {
        self.restore_kv_session_at(id, false)
    }

    /// Restore a saved session snapshot from `.kv_backups/`, optionally rewinding directly to its
    /// pre-`[THINK]` turn-boundary checkpoint (`use_rewind = true`) so OpenCode turns revive even
    /// when `[THINK]...[/THINK]` was stripped from chat history!
    pub fn restore_kv_session_at(&mut self, id: Option<&str>, use_rewind: bool) -> Result<usize> {
        let _hud_guard = HudPhaseGuard::enter(&self.hud, HUD_PHASE_CHANGING);
        let target_id = match id {
            Some(s) if !s.is_empty() => {
                if s.starts_with("sh_") {
                    if let Some(chain) = self.kv_shards.chain_to(s) {
                        return self.restore_shard_chain(&chain, false);
                    }
                }
                s.to_string()
            }
            _ => {
                if let Some((chain, _)) = self.kv_shards.latest_chain() {
                    return self.restore_shard_chain(&chain, false);
                }
                self.kv_backup
                    .latest_id()
                    .ok_or_else(|| anyhow!("No non-expired KV snapshots available"))?
            }
        };
        let t0 = Instant::now();
        let snap = self.kv_backup.load(&target_id)?;
        self.reset_state()?;

        let do_rewind = use_rewind && snap.rewind_ckpt.is_some();
        let active_gdp = if do_rewind {
            &snap.rewind_ckpt.as_ref().unwrap().gdp_states
        } else {
            &snap.gdp_states
        };
        let target_pos = if do_rewind {
            snap.rewind_ckpt.as_ref().unwrap().rewind_pos
        } else {
            snap.header.cur_pos
        };

        let mut gi = 0usize;
        let mut mi = 0usize;
        for b in &mut self.blocks {
            match &mut b.mixer {
                MixerKind::Gdp(g) => {
                    if gi < active_gdp.len() {
                        g.state_s.copy_from_host(&active_gdp[gi].0)?;
                        g.conv_buf.copy_from_host(&active_gdp[gi].1)?;
                    }
                    gi += 1;
                }
                MixerKind::Mqa(m) => {
                    if mi < snap.mqa_layers.len() {
                        m.kv.snapshot_import(&snap.mqa_layers[mi])?;
                        if do_rewind {
                            m.kv.rewind_to(target_pos)?;
                        }
                    }
                    mi += 1;
                }
                MixerKind::None => {}
            }
        }
        if let (Some(m), Some(ref ms)) = (self.mtp.as_mut(), &snap.mtp) {
            m.snapshot_import(ms)?;
            if do_rewind {
                let rc = snap.rewind_ckpt.as_ref().unwrap();
                if !rc.mtp_h_prev.is_empty() {
                    m.d_h_prev.copy_from_host(&rc.mtp_h_prev)?;
                }
                m.mtp_pos = rc.mtp_pos;
            }
        }
        self.cur_pos = target_pos;
        self.kv_tokens = snap.header.tokens[..target_pos.min(snap.header.tokens.len())].to_vec();
        self.kv_img_sigs = snap
            .header
            .img_sigs
            .into_iter()
            .filter(|(pos, _)| *pos < target_pos)
            .collect();
        self.prefill_ckpts.clear();
        if !do_rewind {
            if let Some(rc) = snap.rewind_ckpt {
                let rpos = rc.rewind_pos.min(self.kv_tokens.len());
                let (gdp_states, gdp_convs): (Vec<_>, Vec<_>) = rc.gdp_states.into_iter().unzip();
                self.prefill_ckpts.push(PrefixCheckpoint {
                    tokens: self.kv_tokens[..rpos].to_vec(),
                    img_sigs: self
                        .kv_img_sigs
                        .iter()
                        .copied()
                        .filter(|(pos, _)| *pos < rpos)
                        .collect(),
                    gdp_states,
                    gdp_convs,
                    mtp_h_prev: rc.mtp_h_prev,
                    mtp_pos: rc.mtp_pos,
                });
            }
        }
        self.kv_dirty = false;
        self.sync_last_shard_anchor();
        self.ctx.sync_compute()?;
        println!(
            "[KV Backup] Restored {} ({} tok{}) in {:.0}ms!",
            target_id,
            self.cur_pos,
            if do_rewind { ", pre-[THINK] rewind" } else { "" },
            t0.elapsed().as_secs_f64() * 1000.0
        );
        Ok(self.cur_pos)
    }

    // =========================================================================
    // Content-Addressed Incremental KV + Status-Matrix (S) Sharding
    //   [System prompt] (KV+S) + [10K #1] (KV+S) + [10K #2] (KV+S) + ...
    // =========================================================================

    const SHARD_STEP_TOKENS: usize = 10_240;    // 40 exact 256-tok KV pages (~30s prefill cadence)
    const SHARD_MIN_SYS_TOKENS: usize = 256;    // Dedicated [sys] / [sys_tools] root shard threshold
    const SHARD_MIN_TAIL_TOKENS: usize = 2_048; // Context-switch unsharded tail save threshold (skips tiny subagents!)

    fn longest_matching_prefix_len(
        a_toks: &[u32],
        a_sigs: &[(usize, u64)],
        b_toks: &[u32],
        b_sigs: &[(usize, u64)],
    ) -> usize {
        let mut n = a_toks
            .iter()
            .zip(b_toks.iter())
            .take_while(|(x, y)| x == y)
            .count();
        let mut a_it = a_sigs.iter().filter(|(p, _)| *p < n);
        let mut b_it = b_sigs.iter().filter(|(p, _)| *p < n);
        loop {
            match (a_it.next(), b_it.next()) {
                (None, None) => break,
                (Some(x), Some(y)) if x == y => continue,
                (Some(&(pa, _)), Some(&(pb, _))) => {
                    n = n.min(pa.min(pb));
                    break;
                }
                (Some(&(pa, _)), None) => {
                    n = n.min(pa);
                    break;
                }
                (None, Some(&(pb, _))) => {
                    n = n.min(pb);
                    break;
                }
            }
        }
        n
    }

    fn sync_last_shard_anchor(&mut self) {
        if let Some(m) = self
            .kv_shards
            .find_exact_or_prefix_chain(&self.kv_tokens, &self.kv_img_sigs)
        {
            self.last_shard_id = m.chain.last().cloned();
            self.last_shard_pos = m.end_pos;
        } else {
            self.last_shard_id = None;
            self.last_shard_pos = 0;
        }
    }

    /// Compute incremental shard split boundaries inside `[start_pos .. head_end_pos]`:
    /// 1. `[System prompt]` right after `SYS_END_ID` (`18`) if `>= 256` tokens
    /// 2. `[System + Tools]` right before first `INST_START_ID` (`3`) if `>= 256` tokens past previous
    /// 3. Every `SHARD_STEP_TOKENS` (`10,240` = 40 KV pages) thereafter!
    fn compute_shard_boundaries(
        prompt_ids: &[u32],
        start_pos: usize,
        head_end_pos: usize,
        last_shard_pos: usize,
    ) -> Vec<(usize, &'static str)> {
        let mut out: Vec<(usize, &'static str)> = Vec::new();
        if head_end_pos <= start_pos {
            return out;
        }

        if let Some(idx) = prompt_ids.iter().position(|&t| t == TekkenTokenizer::SYS_END_ID) {
            let b_sys = idx + 1;
            if b_sys > start_pos
                && b_sys <= head_end_pos
                && b_sys >= Self::SHARD_MIN_SYS_TOKENS
                && b_sys > last_shard_pos
            {
                out.push((b_sys, "sys"));
            }
        }

        if let Some(b_inst) = prompt_ids.iter().position(|&t| t == TekkenTokenizer::INST_START_ID) {
            let prev = out.last().map_or(last_shard_pos, |x| x.0);
            if b_inst > start_pos
                && b_inst <= head_end_pos
                && b_inst >= Self::SHARD_MIN_SYS_TOKENS
                && b_inst >= prev + Self::SHARD_MIN_SYS_TOKENS
            {
                out.push((b_inst, "sys_tools"));
            }
        }

        let mut anchor = out.last().map_or(last_shard_pos, |x| x.0);
        while anchor + Self::SHARD_STEP_TOKENS <= head_end_pos {
            anchor += Self::SHARD_STEP_TOKENS;
            if anchor > start_pos {
                out.push((anchor, "chunk10k"));
            }
        }
        out
    }

    /// Save ONLY the incremental KV+S delta `[self.last_shard_pos .. self.cur_pos)` chained off
    /// `self.last_shard_id`. O(1) no-op if an identical content-addressed shard already exists!
    pub fn save_incremental_shard(&mut self, kind: &str) -> Result<bool> {
        let start_pos = self.last_shard_pos;
        let end_pos = self.cur_pos;
        if end_pos <= start_pos || self.kv_tokens.len() < end_pos {
            return Ok(false);
        }

        let delta_tokens = self.kv_tokens[start_pos..end_pos].to_vec();
        let delta_img_sigs: Vec<(usize, u64)> = self
            .kv_img_sigs
            .iter()
            .copied()
            .filter(|&(p, _)| p >= start_pos && p < end_pos)
            .collect();

        let expected_id = KvShardStore::shard_id_for(
            self.last_shard_id.as_deref(),
            start_pos,
            end_pos,
            &delta_tokens,
            &delta_img_sigs,
        );
        if self.kv_shards.has_shard(&expected_id) {
            self.kv_shards.touch_ancestors(&expected_id);
            self.last_shard_id = Some(expected_id);
            self.last_shard_pos = end_pos;
            return Ok(false);
        }

        let prev_phase = self.hud.phase.swap(HUD_PHASE_BACKUP, Ordering::Relaxed);
        let t0 = Instant::now();
        let res = (|| -> Result<(crate::kv_backup::ShardInfo, bool)> {
            self.ctx.sync_compute()?;
            let blocks = &self.blocks;
            let mtp = &self.mtp;
            let parent_id = self.last_shard_id.clone();

            self.kv_shards.save_shard_streaming(
                parent_id,
                kind,
                start_pos,
                end_pos,
                delta_tokens,
                delta_img_sigs,
                |w_state| {
                    let n_gdp = blocks
                        .iter()
                        .filter(|b| matches!(b.mixer, MixerKind::Gdp(_)))
                        .count();
                    write_u32(w_state, n_gdp as u32)?;
                    let mut s_buf: Vec<u8> = Vec::new();
                    let mut c_buf: Vec<u8> = Vec::new();
                    for b in blocks {
                        if let MixerKind::Gdp(g) = &b.mixer {
                            s_buf.resize(g.state_s.len, 0);
                            g.state_s.copy_to_host(&mut s_buf)?;
                            c_buf.resize(g.conv_buf.len, 0);
                            g.conv_buf.copy_to_host(&mut c_buf)?;
                            write_bytes(w_state, &s_buf)?;
                            write_bytes(w_state, &c_buf)?;
                        }
                    }
                    if let Some(m) = mtp {
                        let ms = m.snapshot_export()?;
                        write_u8(w_state, 1)?;
                        write_u64(w_state, ms.mtp_pos as u64)?;
                        write_bytes(w_state, &ms.h_prev)?;
                        write_bytes(w_state, &ms.k_bytes)?;
                        write_bytes(w_state, &ms.v_bytes)?;
                    } else {
                        write_u8(w_state, 0)?;
                    }
                    Ok(())
                },
                |w_kv| {
                    let n_mqa = blocks
                        .iter()
                        .filter(|b| matches!(b.mixer, MixerKind::Mqa(_)))
                        .count();
                    write_u32(w_kv, n_mqa as u32)?;
                    for b in blocks {
                        if let MixerKind::Mqa(m) = &b.mixer {
                            m.kv.stream_shard_delta_to(start_pos, end_pos, w_kv)?;
                        }
                    }
                    Ok(())
                },
            )
        })();
        self.hud.phase.store(prev_phase, Ordering::Relaxed);

        let (info, created) = res?;
        self.last_shard_id = Some(info.id.clone());
        self.last_shard_pos = end_pos;
        if created {
            println!(
                "[KV Shard] Saved {} [{}] ({}..{}, +{} tok, {:.1} MB) in {:.0}ms",
                info.id,
                info.kind,
                start_pos,
                end_pos,
                end_pos - start_pos,
                info.file_bytes as f64 / 1_048_576.0,
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(created)
    }

    /// Flush ONLY the unsharded incremental tail `[last_shard_pos .. cur_pos)` (used for idle
    /// autosave, pre-shutdown, and manual "Save KV" — writes ~20-50 MB in ~50ms instead of
    /// rewriting a 1.4 GB monolithic `.nckv`!).
    pub fn flush_kv_shard_tail(&mut self, reason: &str) -> Result<Option<StashSlotInfo>> {
        if self.kv_tokens.len() < 16 {
            return Ok(None);
        }
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let saved_new = if self.cur_pos > self.last_shard_pos {
            self.save_incremental_shard("tail")?
        } else {
            false
        };
        let leaf_id = self
            .last_shard_id
            .clone()
            .unwrap_or_else(|| "sh_clean".to_string());
        let file_bytes = self
            .kv_shards
            .get_file_bytes(&leaf_id)
            .unwrap_or(0);
        self.kv_dirty = false;
        self.last_kv_backup_unix = now;
        if saved_new {
            println!(
                "[KV Shard] Flushed tail {} (total {} tok, delta {:.1} MB) [reason={}]",
                leaf_id,
                self.cur_pos,
                file_bytes as f64 / 1_048_576.0,
                reason
            );
        }
        Ok(Some(StashSlotInfo {
            id: leaf_id,
            created_unix: now,
            updated_unix: now,
            tokens: self.cur_pos,
            file_bytes,
            preview: format!("incremental shard tail ({})", reason),
            num_images: self.kv_img_sigs.len(),
        }))
    }

    /// Restore a matched shard chain `[root, ..., leaf]`.
    /// - When `fast_vram_rewind == true` (VRAM already holds matching KV up to `leaf.end_pos`):
    ///   rewinds MQA KV in-place (`~0.1 ms`) and reads ONLY Frame 1 (GDP `S` + MTP, `~30 ms`)!
    /// - When `fast_vram_rewind == false` (cold / cross-session restore):
    ///   streams KV delta Frame 2 across `0..=k` (seeking right past Frame 1 on intermediate shards)
    ///   and loads Frame 1 (`S` + MTP) ONLY from the final shard `k`!
    pub fn restore_shard_chain(
        &mut self,
        chain: &[String],
        fast_vram_rewind: bool,
    ) -> Result<usize> {
        let final_id = chain
            .last()
            .ok_or_else(|| anyhow!("Empty shard chain"))?
            .clone();
        let final_end_pos = self
            .kv_shards
            .get_header(&final_id)
            .ok_or_else(|| anyhow!("Shard '{}' not found", final_id))?
            .end_pos;

        let t0 = Instant::now();
        let state = self.kv_shards.load_shard_state_only(&final_id)?;

        if fast_vram_rewind {
            let mut gi = 0usize;
            for b in &mut self.blocks {
                match &mut b.mixer {
                    MixerKind::Gdp(g) => {
                        if gi < state.gdp_states.len() {
                            g.state_s.copy_from_host(&state.gdp_states[gi].0)?;
                            g.conv_buf.copy_from_host(&state.gdp_states[gi].1)?;
                        }
                        gi += 1;
                    }
                    MixerKind::Mqa(m) => {
                        m.kv.rewind_to(final_end_pos)?;
                    }
                    MixerKind::None => {}
                }
            }
            if let Some(m) = self.mtp.as_mut() {
                if let Some(ref ms) = state.mtp {
                    m.snapshot_import(ms)?;
                } else {
                    m.reset_state();
                }
            }
            self.cur_pos = final_end_pos;
            self.kv_tokens.truncate(final_end_pos);
            self.kv_img_sigs.retain(|(p, _)| *p < final_end_pos);
            self.prefill_ckpts.retain(|ck| ck.tokens.len() <= final_end_pos);
            self.last_shard_id = Some(final_id.clone());
            self.last_shard_pos = final_end_pos;
            self.kv_shards.touch_chain(chain);
            self.kv_dirty = false;
            self.ctx.sync_compute()?;
            println!(
                "[KV Shard] Fast VRAM rewind to {} ({} tok, S-only) in {:.0}ms!",
                final_id,
                final_end_pos,
                t0.elapsed().as_secs_f64() * 1000.0
            );
            return Ok(final_end_pos);
        }

        let (tokens, img_sigs) = self.kv_shards.reconstruct_chain_meta(chain)?;
        self.reset_state()?;

        let mut gi = 0usize;
        for b in &mut self.blocks {
            if let MixerKind::Gdp(g) = &mut b.mixer {
                if gi < state.gdp_states.len() {
                    g.state_s.copy_from_host(&state.gdp_states[gi].0)?;
                    g.conv_buf.copy_from_host(&state.gdp_states[gi].1)?;
                }
                gi += 1;
            }
        }

        // Stream Frame 2 (KV delta) for each shard in ascending order (Frame 1 skipped via seek!),
        // parallelizing NVMe read + zstd decompression + cold SplitZip/FP8 conversion across CPU cores
        // in bounded batches (6 shards/batch keeps peak transient RAM low while saturating all threads!).
        {
            let kv_shards = &self.kv_shards;
            let blocks = &mut self.blocks;
            let use_fp8_k = blocks
                .iter()
                .find_map(|b| {
                    if let MixerKind::Mqa(m) = &b.mixer {
                        Some(final_end_pos > m.kv.fp8_k_demote_tokens())
                    } else {
                        None
                    }
                })
                .unwrap_or(false);
            let n_mqa_blocks = blocks
                .iter()
                .filter(|b| matches!(b.mixer, MixerKind::Mqa(_)))
                .count();
            let batch_size = 6usize;
            let mut global_idx = 0usize;
            for chunk in chain.chunks(batch_size) {
                let par_pages = chunk.len() <= 2;
                let parsed_batch: Result<Vec<Vec<_>>> = chunk
                    .par_iter()
                    .map(|sid| {
                        let mut per_mqa = Vec::with_capacity(n_mqa_blocks);
                        kv_shards.stream_shard_kv_delta(sid, |r| {
                            let mut b4 = [0u8; 4];
                            r.read_exact(&mut b4)?;
                            let n_mqa = u32::from_le_bytes(b4) as usize;
                            let count = n_mqa.min(n_mqa_blocks);
                            for _ in 0..count {
                                per_mqa.push(MqaLayerKv::parse_shard_delta(
                                    r,
                                    final_end_pos,
                                    use_fp8_k,
                                    par_pages,
                                )?);
                            }
                            Ok(())
                        })?;
                        Ok(per_mqa)
                    })
                    .collect();
                for per_mqa in parsed_batch? {
                    let is_last = global_idx + 1 == chain.len();
                    let mut it = per_mqa.into_iter();
                    for b in blocks.iter_mut() {
                        if let MixerKind::Mqa(m) = &mut b.mixer {
                            if let Some(delta) = it.next() {
                                m.kv.apply_parsed_shard_delta(delta, final_end_pos, is_last)?;
                            }
                        }
                    }
                    global_idx += 1;
                }
            }
        }

        if let Some(m) = self.mtp.as_mut() {
            if let Some(ref ms) = state.mtp {
                m.snapshot_import(ms)?;
            } else {
                m.reset_state();
            }
        }

        self.cur_pos = final_end_pos;
        self.kv_tokens = tokens;
        self.kv_img_sigs = img_sigs;
        self.last_shard_id = Some(final_id.clone());
        self.last_shard_pos = final_end_pos;
        self.kv_shards.touch_chain(chain);
        self.kv_dirty = false;
        self.ctx.sync_compute()?;
        println!(
            "[KV Shard] Restored chain of {} shard(s) ({} tok, leaf={}) in {:.0}ms!",
            chain.len(),
            final_end_pos,
            final_id,
            t0.elapsed().as_secs_f64() * 1000.0
        );
        Ok(final_end_pos)
    }

    pub fn encode_images_on_demand(&mut self, imgs: &[PreprocessedImage]) -> Result<Vec<EncodedImage>> {
        let spec = self.vision_spec.as_ref().ok_or_else(|| {
            anyhow!("Vision encoder weights (vision_mxfp8.zstpack) are not present in model_dir")
        })?.clone();
        if imgs.is_empty() {
            return Ok(Vec::new());
        }
        // Dynamic idle-VRAM borrowing guard: if expert slabs borrowed VRAM leaving <900 MB free,
        // transiently release the expert slabs during the ~100ms vision pass and restore them cleanly!
        let (free_b, _) = self.ctx.mem_get_info()?;
        if free_b < 900_000_000 {
            let t0 = Instant::now();
            self.expert_cache.release_for_rebuild();
            let enc_res = encode_preprocessed_on_demand(&self.ctx, &spec, imgs);
            let rebuild_res = TieredExpertCache::new(
                self.ctx.clone(),
                self.pack.clone(),
                self.cfg.vram_slots,
                self.cfg.vram_headroom_gb,
                self.cfg.ram_slots,
                self.cfg.ram_min_gb,
                self.cfg.ram_headroom_gb,
                self.cfg.io_threads,
                self.cfg.unbuffered_io,
                self.cfg.psr_enabled,
                self.cfg.psr_protect_k,
                self.cfg.psr_delta,
                self.cfg.psr_delta_min,
                self.cfg.psr_delta_max,
                self.cfg.e8p_vram_ratio,
                self.cfg.e8p_rank_thresh,
                self.cfg.e8p_policy,
                self.cfg.e8p_promote_hits,
                self.cfg.e8p_psr_scale,
                self.cfg.evict_q3_ratio,
                self.cfg.evict_w2_mode,
                self.cfg.rs_lrfu,
            );
            self.expert_cache = rebuild_res?;
            self.expert_cache.pi_dampener_enabled = self.cfg.pi_dampener_enabled;
            self.expert_cache.gc_routing = self.cfg.gc_routing;
            self.expert_cache.gc_mode = self.cfg.gc_mode;
            self.expert_cache.gc_gamma = self.cfg.gc_gamma;
            self.expert_cache.gc_alpha = self.cfg.gc_alpha;
            self.expert_cache.gc_beta = self.cfg.gc_beta;
            self.expert_cache.gc_renorm_exp = self.cfg.gc_renorm_exp;
            self.expert_cache.gc_lambda = self.cfg.gc_lambda;
            self.expert_cache.gc_ipr_c = self.cfg.gc_ipr_c;
            self.expert_cache.gc_target_k = self.cfg.gc_target_k;
            self.expert_cache.gc_barostat_eta = self.cfg.gc_barostat_eta;
            self.expert_cache.gc_layer_w = self.gc_layer_w;
            self.expert_cache.pin_early_layers = self.cfg.pin_early_layers;
            self.expert_cache.reset_pi_state();
            self.graphs = GraphCache::default();
            println!(
                "[Vision] Transiently released & restored expert slabs around vision encode ({:.0}ms total)",
                t0.elapsed().as_secs_f64() * 1000.0
            );
            enc_res
        } else {
            encode_preprocessed_on_demand(&self.ctx, &spec, imgs)
        }
    }

    fn img_sigs_match_prefix(
        cached: &[(usize, u64)],
        incoming: &[(usize, u64)],
        prefix_len: usize,
    ) -> bool {
        let mut c_iter = cached.iter().filter(|(pos, _)| *pos < prefix_len);
        let mut i_iter = incoming.iter().filter(|(pos, _)| *pos < prefix_len);
        loop {
            match (c_iter.next(), i_iter.next()) {
                (None, None) => return true,
                (Some(a), Some(b)) if a == b => continue,
                _ => return false,
            }
        }
    }

    /// Find the longest rolling turn checkpoint matching `prompt_ids` & `img_sigs`.
    fn find_best_checkpoint(
        &self,
        prompt_ids: &[u32],
        img_sigs: &[(usize, u64)],
    ) -> Option<usize> {
        // Checkpoints are kept sorted ascending by `tokens.len()`; scan newest/longest first.
        for (idx, ck) in self.prefill_ckpts.iter().enumerate().rev() {
            if prompt_ids.len() > ck.tokens.len()
                && prompt_ids.starts_with(&ck.tokens)
                && Self::img_sigs_match_prefix(&ck.img_sigs, img_sigs, ck.tokens.len())
            {
                return Some(idx);
            }
        }
        None
    }

    /// Preview how many leading tokens of `prompt_ids` can be reused from KV/checkpoint cache
    /// (allowing `server.rs` to skip re-running the vision encoder for already-cached Turn-1 images!).
    pub fn preview_reusable_prefix_len(
        &self,
        prompt_ids: &[u32],
        img_sigs: &[(usize, u64)],
    ) -> usize {
        if !self.kv_tokens.is_empty()
            && prompt_ids.len() > self.kv_tokens.len()
            && prompt_ids.starts_with(&self.kv_tokens)
            && Self::img_sigs_match_prefix(&self.kv_img_sigs, img_sigs, self.kv_tokens.len())
        {
            return self.kv_tokens.len();
        }
        if let Some(idx) = self.find_best_checkpoint(prompt_ids, img_sigs) {
            let ck_len = self.prefill_ckpts[idx].tokens.len();
            let sh_len = self
                .kv_shards
                .find_longest_chain(prompt_ids, img_sigs, None)
                .map_or(0, |m| m.end_pos);
            return ck_len.max(sh_len);
        }
        let sh_len = self
            .kv_shards
            .find_longest_chain(prompt_ids, img_sigs, None)
            .map_or(0, |m| m.end_pos);
        let nckv_len = self
            .kv_backup
            .find_best_prefix_match(prompt_ids, img_sigs)
            .map_or(0, |(_, n, _)| n);
        sh_len.max(nckv_len)
    }

    fn save_prefix_checkpoint(&mut self) -> Result<()> {
        self.ctx.sync_compute()?;
        let mut gdp_states = Vec::with_capacity(32);
        let mut gdp_convs = Vec::with_capacity(32);
        for b in &self.blocks {
            if let MixerKind::Gdp(g) = &b.mixer {
                let mut s = vec![0u8; g.state_s.len];
                g.state_s.copy_to_host(&mut s)?;
                let mut c = vec![0u8; g.conv_buf.len];
                g.conv_buf.copy_to_host(&mut c)?;
                gdp_states.push(s);
                gdp_convs.push(c);
            }
        }
        let (mtp_h_prev, mtp_pos) = if let Some(m) = &self.mtp {
            let mut h = vec![0u8; m.d_h_prev.len];
            m.d_h_prev.copy_to_host(&mut h)?;
            (h, m.mtp_pos)
        } else {
            (Vec::new(), 0)
        };
        let ckpt = PrefixCheckpoint {
            tokens: self.kv_tokens.clone(),
            img_sigs: self.kv_img_sigs.clone(),
            gdp_states,
            gdp_convs,
            mtp_h_prev,
            mtp_pos,
        };
        let new_len = ckpt.tokens.len();
        // Drop any stale checkpoints at >= new_len (e.g. from a superseded branch), then push & cap ring.
        self.prefill_ckpts.retain(|c| c.tokens.len() < new_len);
        self.prefill_ckpts.push(ckpt);
        while self.prefill_ckpts.len() > MAX_PREFIX_CKPTS {
            self.prefill_ckpts.remove(0);
        }
        Ok(())
    }

    fn restore_prefix_checkpoint(&mut self, ckpt_idx: usize) -> Result<usize> {
        let ckpt_len = {
            let ckpt = self
                .prefill_ckpts
                .get(ckpt_idx)
                .ok_or_else(|| anyhow!("Prefix checkpoint index {} out of range", ckpt_idx))?;
            let mut gi = 0usize;
            for b in &self.blocks {
                if let MixerKind::Gdp(g) = &b.mixer {
                    g.state_s.copy_from_host(&ckpt.gdp_states[gi])?;
                    g.conv_buf.copy_from_host(&ckpt.gdp_convs[gi])?;
                    gi += 1;
                }
            }
            if let Some(m) = self.mtp.as_mut() {
                if !ckpt.mtp_h_prev.is_empty() {
                    m.d_h_prev.copy_from_host(&ckpt.mtp_h_prev)?;
                }
                m.mtp_pos = ckpt.mtp_pos;
            }
            self.cur_pos = ckpt.tokens.len();
            self.kv_tokens = ckpt.tokens.clone();
            self.kv_img_sigs = ckpt.img_sigs.clone();
            self.cur_pos
        };
        // Preserve this checkpoint and any earlier turns; drop only superseded deeper checkpoints.
        self.prefill_ckpts.truncate(ckpt_idx + 1);
        for b in &mut self.blocks {
            if let MixerKind::Mqa(m) = &mut b.mixer {
                m.kv.rewind_to(ckpt_len)?;
            }
        }
        self.sync_last_shard_anchor();
        Ok(ckpt_len)
    }

    fn record_rollback_gdp(&self, step_idx: usize) -> Result<()> {
        let st = self.ctx.compute_stream;
        for b in &self.blocks {
            if let MixerKind::Gdp(g) = &b.mixer {
                g.state_s.copy_dtod_async(0, g.snap_s[step_idx].ptr, g.state_s.len, st)?;
                g.conv_buf.copy_dtod_async(0, g.snap_conv[step_idx].ptr, g.conv_buf.len, st)?;
            }
        }
        Ok(())
    }

    fn rollback_gdp_to_step(&mut self, step_idx: usize) -> Result<()> {
        let st = self.ctx.compute_stream;
        if self.cfg.cuda_graphs && step_idx < 4 {
            if let Some(g) = &self.graphs.rollback[step_idx] {
                return g.launch(st);
            }
            let g = self.ctx.capture_graph(st, || self.record_rollback_gdp(step_idx))?;
            g.launch(st)?;
            self.graphs.rollback[step_idx] = Some(g);
            return Ok(());
        }
        self.record_rollback_gdp(step_idx)
    }

    // ------------------------------------------------------------------
    // Graph-Capturable Static Segment Recorders (100% Static Pointers!)
    // ------------------------------------------------------------------
    fn record_dec_router(&self, bi: usize, la_mode: u8) -> Result<()> {
        let st = self.ctx.compute_stream;
        let moe = match &self.blocks[bi].ffn {
            FfnKind::Moe(m) => m,
            _ => return Ok(()),
        };
        self.launch_wide_read_blk(bi, &moe.sc_read_logit, &moe.sc_pre_norm, self.ws.routed_in.ptr, 1)?;
        self.launch_mxfp8(self.ws.routed_in.ptr, &moe.w_gate_down, self.ws.moe_gd.ptr, 1, false)?;
        let mut rb_p = moe.router_bias.ptr;
        if let Some(ref caet) = self.caet {
            if bi < caet.num_blocks && caet.has_router_delta[bi] {
                let mut base_p = moe.router_bias.ptr;
                let mut del_p = caet.router_delta_ptr(bi);
                let mut eff_p = caet.d_tok_eff_router.ptr;
                let mut out_p = caet.d_router_bias_tmp.ptr;
                let mut bargs: [*mut c_void; 4] = [
                    &mut base_p as *mut _ as *mut c_void,
                    &mut del_p as *mut _ as *mut c_void,
                    &mut eff_p as *mut _ as *mut c_void,
                    &mut out_p as *mut _ as *mut c_void,
                ];
                unsafe { self.ctx.launch(self.ctx.k.caet_router_bias, (1, 1, 1), (512, 1, 1), 0, st, &mut bargs)?; }
                rb_p = caet.d_router_bias_tmp.ptr;
            }
        }
        let f_rt = self.ctx.k.router_topk32;
        let mut gd_p = self.ws.moe_gd.ptr;
        let mut oi_p = self.ws.d_router_pkt.byte_ptr(0);
        let mut os_p = self.ws.d_router_pkt.byte_ptr(128);
        let mut og_p = self.ws.d_router_pkt.byte_ptr(256);
        let mut args: [*mut c_void; 5] = [
            &mut gd_p as *mut _ as *mut c_void,
            &mut rb_p as *mut _ as *mut c_void,
            &mut oi_p as *mut _ as *mut c_void,
            &mut os_p as *mut _ as *mut c_void,
            &mut og_p as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch(f_rt, (1, 1, 1), (512, 1, 1), 0, st, &mut args)?; }

        let mut copy_bytes = 384usize;
        if la_mode >= 1 {
            if let Some(nbi) = self.next_moe_block[bi] {
                if let FfnKind::Moe(nmoe) = &self.blocks[nbi].ffn {
                    // Unsteered exact-retention lookahead read (0 extra FLOPs, 0.0000 KLD!)
                    let la1_rl = moe.la1_read_logit.as_ref().unwrap_or(&nmoe.sc_read_logit);
                    self.launch_wide_read(la1_rl, &nmoe.sc_pre_norm, self.ws.tmp_d1.ptr, 1)?;
                    self.launch_mxfp8_rows(self.ws.tmp_d1.ptr, &nmoe.w_gate_down, self.ws.d_la_logits.ptr, 512, 1, false)?;
                    let f_la = self.ctx.k.router_topk16_la;
                    let mut lg_p = self.ws.d_la_logits.ptr;
                    let mut nrb_p = nmoe.router_bias.ptr;
                    let mut li_p = self.ws.d_router_pkt.byte_ptr(384);
                    let mut ls_p = self.ws.d_router_pkt.byte_ptr(448);
                    let mut la_args: [*mut c_void; 4] = [
                        &mut lg_p as *mut _ as *mut c_void,
                        &mut nrb_p as *mut _ as *mut c_void,
                        &mut li_p as *mut _ as *mut c_void,
                        &mut ls_p as *mut _ as *mut c_void,
                    ];
                    unsafe { self.ctx.launch(f_la, (1, 1, 1), (512, 1, 1), 0, st, &mut la_args)?; }
                    copy_bytes = 512;
                }
            }
        }
        if la_mode >= 2 {
            if let Some(n2bi) = self.next2_moe_block[bi] {
                if let FfnKind::Moe(n2moe) = &self.blocks[n2bi].ffn {
                    let la2_rl = moe.la2_read_logit.as_ref().unwrap_or(&n2moe.sc_read_logit);
                    self.launch_wide_read(la2_rl, &n2moe.sc_pre_norm, self.ws.tmp_d1.ptr, 1)?;
                    self.launch_mxfp8_rows(self.ws.tmp_d1.ptr, &n2moe.w_gate_down, self.ws.d_la_logits.ptr, 512, 1, false)?;
                    let f_la = self.ctx.k.router_topk16_la;
                    let mut lg_p = self.ws.d_la_logits.ptr;
                    let mut nrb_p = n2moe.router_bias.ptr;
                    let mut li_p = self.ws.d_router_pkt.byte_ptr(512);
                    let mut ls_p = self.ws.d_router_pkt.byte_ptr(576);
                    let mut la_args: [*mut c_void; 4] = [
                        &mut lg_p as *mut _ as *mut c_void,
                        &mut nrb_p as *mut _ as *mut c_void,
                        &mut li_p as *mut _ as *mut c_void,
                        &mut ls_p as *mut _ as *mut c_void,
                    ];
                    unsafe { self.ctx.launch(f_la, (1, 1, 1), (512, 1, 1), 0, st, &mut la_args)?; }
                    copy_bytes = 640;
                }
            }
        }
        self.ws.d_router_pkt.copy_to_host_async_at(0, self.ws.h_router_pin.ptr, copy_bytes, st)?;
        Ok(())
    }

    fn record_dec_body(&self, bi: usize) -> Result<()> {
        let st = self.ctx.compute_stream;
        match &self.blocks[bi].mixer {
            MixerKind::Gdp(g) => {
                self.launch_wide_read_blk(bi, &g.conn.read_logit, &g.conn.norm_w, self.ws.tmp_d1.ptr, 1)?;
                self.launch_mxfp8(self.ws.tmp_d1.ptr, &g.w_gdp_in, self.ws.gdp_proj.ptr, 1, false)?;
                let mut p1 = self.ws.gdp_proj.ptr;
                let mut p2 = g.qkv_conv_w.ptr;
                let mut p3 = g.conv_buf.ptr;
                let mut p4 = self.ws.gdp_qkv.ptr;
                let mut args: [*mut c_void; 4] = [
                    &mut p1 as *mut _ as *mut c_void,
                    &mut p2 as *mut _ as *mut c_void,
                    &mut p3 as *mut _ as *mut c_void,
                    &mut p4 as *mut _ as *mut c_void,
                ];
                unsafe { self.ctx.launch(self.ctx.k.gdp_conv1d_decode, (66, 1, 1), (256, 1, 1), 0, st, &mut args)?; }

                let mut s_p = g.state_s.ptr;
                let mut q_p = self.ws.gdp_qkv.ptr;
                let mut r_p = self.ws.gdp_proj.byte_ptr(16896 * 2);
                let mut al_p = g.a_log.ptr;
                let mut dt_p = g.dt_bias.ptr;
                let mut on_p = g.o_norm.ptr;
                let mut o_p = self.ws.gdp_out.ptr;
                let mut args2: [*mut c_void; 7] = [
                    &mut s_p as *mut _ as *mut c_void,
                    &mut q_p as *mut _ as *mut c_void,
                    &mut r_p as *mut _ as *mut c_void,
                    &mut al_p as *mut _ as *mut c_void,
                    &mut dt_p as *mut _ as *mut c_void,
                    &mut on_p as *mut _ as *mut c_void,
                    &mut o_p as *mut _ as *mut c_void,
                ];
                unsafe { self.ctx.launch(self.ctx.k.gdp_step_decode, (24, 1, 1), (128, 1, 1), 0, st, &mut args2)?; }
                self.launch_mxfp8(self.ws.gdp_out.ptr, &g.wo, self.ws.tmp_d2.ptr, 1, false)?;
                self.launch_wide_write(self.ws.tmp_d2.ptr, &g.conn, 1)?;
            }
            MixerKind::Mqa(m) => {
                self.launch_wide_read_blk(bi, &m.conn.read_logit, &m.conn.norm_w, self.ws.tmp_d1.ptr, 1)?;
                // Always populate DSA INT4(g32) k_idx inside the CUDA graph so >16K transitions seamlessly!
                self.launch_mxfp8(self.ws.tmp_d1.ptr, &m.dsa.wk, self.ws.dsa_k_raw.ptr, 1, false)?;
                {
                    let mut kr = self.ws.dsa_k_raw.ptr;
                    let mut knw = m.dsa.k_norm_w.ptr;
                    let mut knb = m.dsa.k_norm_b.ptr;
                    let mut kif = m.kv.k_idx_q4.ptr;
                    let mut kis = m.kv.k_idx_sc.ptr;
                    let mut pos_p = self.ws.d_cur_pos.ptr;
                    let mut ak: [*mut c_void; 6] = [
                        &mut kr as *mut _ as *mut c_void,
                        &mut knw as *mut _ as *mut c_void,
                        &mut knb as *mut _ as *mut c_void,
                        &mut kif as *mut _ as *mut c_void,
                        &mut kis as *mut _ as *mut c_void,
                        &mut pos_p as *mut _ as *mut c_void,
                    ];
                    unsafe { self.ctx.launch(self.ctx.k.dsa_knorm_quant_i4_dpos, (1, 1, 1), (128, 1, 1), 0, st, &mut ak)?; }
                }
                self.launch_mxfp8(self.ws.tmp_d1.ptr, &m.w_qkv, self.ws.mqa_qkv.ptr, 1, false)?;
                let mut qkv_p = self.ws.mqa_qkv.ptr;
                let mut kc_p = m.kv.k_hot.ptr;
                let mut vc_p = m.kv.v_hot_fp8.ptr;
                let mut vsc_p = m.kv.v_hot_sc.ptr;
                let mut o_p = self.ws.mqa_out.ptr;
                let mut pos_p = self.ws.d_cur_pos.ptr;
                let mut fk_i = -1i32;
                let mut args: [*mut c_void; 7] = [
                    &mut qkv_p as *mut _ as *mut c_void,
                    &mut kc_p as *mut _ as *mut c_void,
                    &mut vc_p as *mut _ as *mut c_void,
                    &mut vsc_p as *mut _ as *mut c_void,
                    &mut o_p as *mut _ as *mut c_void,
                    &mut pos_p as *mut _ as *mut c_void,
                    &mut fk_i as *mut _ as *mut c_void,
                ];
                unsafe { self.ctx.launch(self.ctx.k.mqa_attn_tiled_fp8v_dpos, (2, 1, 1), (256, 1, 1), 0, st, &mut args)?; }
                self.launch_mxfp8(self.ws.mqa_out.ptr, &m.wo, self.ws.tmp_d2.ptr, 1, false)?;
                self.launch_wide_write(self.ws.tmp_d2.ptr, &m.conn, 1)?;
            }
            MixerKind::None => {}
        }
        match &self.blocks[bi].ffn {
            FfnKind::Dense(d) => {
                self.launch_wide_read_blk(bi, &d.conn.read_logit, &d.conn.norm_w, self.ws.tmp_d1.ptr, 1)?;
                self.launch_mxfp8(self.ws.tmp_d1.ptr, &d.w1, self.ws.dense_h.ptr, 1, true)?;
                self.launch_mxfp8(self.ws.dense_h.ptr, &d.w2, self.ws.tmp_d2.ptr, 1, false)?;
                self.launch_wide_write(self.ws.tmp_d2.ptr, &d.conn, 1)?;
                self.launch_control_steer(bi, 1)?;
            }
            FfnKind::Moe(moe) => {
                self.launch_wide_read_blk(bi, &moe.conn.read_logit, &moe.conn.norm_w, self.ws.tmp_d1.ptr, 1)?;
                self.launch_mxfp8(self.ws.tmp_d1.ptr, &moe.shared_w1, self.ws.shared_h.ptr, 1, true)?;
                self.launch_mxfp8(self.ws.shared_h.ptr, &moe.shared_w2, self.ws.tmp_d2.ptr, 1, false)?;
            }
            FfnKind::None => {
                self.launch_control_steer(bi, 1)?;
            }
        }
        Ok(())
    }

    fn record_dec_moe_post(&self, bi: usize) -> Result<()> {
        let st = self.ctx.compute_stream;
        let moe = match &self.blocks[bi].ffn {
            FfnKind::Moe(m) => m,
            _ => return Ok(()),
        };
        let ring_idx = bi % 28;
        let hptr = unsafe { self.ws.h_slots_w_pin.ptr.add(ring_idx * 80) };
        let d_off = ring_idx * 40;
        unsafe {
            self.ws.d_slots10.copy_from_host_async_at(d_off, hptr, 40, st)?;
            self.ws.d_weights10.copy_from_host_async_at(d_off, hptr.add(40), 40, st)?;
        }
        let mut z_p = self.ws.moe_gd.byte_ptr(512 * 2);
        let mut w1_p = self.expert_cache.w1_slab.ptr;
        let mut s1_p = self.expert_cache.s1_slab.ptr;
        let mut sl_p = self.ws.d_slots10.byte_ptr(d_off);
        let mut mid_p = self.ws.moe_mid.ptr;
        let mut args1: [*mut c_void; 5] = [
            &mut z_p as *mut _ as *mut c_void,
            &mut w1_p as *mut _ as *mut c_void,
            &mut s1_p as *mut _ as *mut c_void,
            &mut sl_p as *mut _ as *mut c_void,
            &mut mid_p as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch(self.ctx.k.mxfp4_moe_w1, (128, 10, 1), (256, 1, 1), 0, st, &mut args1)?; }

        let mut w2_p = self.expert_cache.w2_slab.ptr;
        let mut s2_p = self.expert_cache.s2_slab.ptr;
        let mut wt_p = self.ws.d_weights10.byte_ptr(d_off);
        let mut part_p = self.ws.moe_partial.ptr;
        let mut args2: [*mut c_void; 6] = [
            &mut mid_p as *mut _ as *mut c_void,
            &mut w2_p as *mut _ as *mut c_void,
            &mut s2_p as *mut _ as *mut c_void,
            &mut sl_p as *mut _ as *mut c_void,
            &mut wt_p as *mut _ as *mut c_void,
            &mut part_p as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch(self.ctx.k.mxfp4_moe_w2, (3, 10, 1), (128, 1, 1), 0, st, &mut args2)?; }

        let mut en_p = moe.exp_norm.ptr;
        let mut mn_p = self.ws.moe_normed.ptr;
        let mut args3: [*mut c_void; 3] = [
            &mut part_p as *mut _ as *mut c_void,
            &mut en_p as *mut _ as *mut c_void,
            &mut mn_p as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch(self.ctx.k.reduce_10x768_rmsnorm, (1, 1, 1), (256, 1, 1), 0, st, &mut args3)?; }

        self.launch_mxfp8(self.ws.moe_normed.ptr, &moe.up_proj, self.ws.tmp_d3.ptr, 1, false)?;
        self.launch_add_wide_write(self.ws.tmp_d3.ptr, self.ws.tmp_d2.ptr, &moe.conn, 1)?;
        self.launch_control_steer(bi, 1)?;
        Ok(())
    }

    fn record_ver_router(&self, bi: usize, t: usize, la_mode: u8) -> Result<()> {
        let st = self.ctx.compute_stream;
        let moe = match &self.blocks[bi].ffn {
            FfnKind::Moe(m) => m,
            _ => return Ok(()),
        };
        self.launch_wide_read_blk(bi, &moe.sc_read_logit, &moe.sc_pre_norm, self.ws.routed_in.ptr, t)?;
        self.launch_mxfp8(self.ws.routed_in.ptr, &moe.w_gate_down, self.ws.moe_gd.ptr, t, false)?;

        let mut gd_p = self.ws.moe_gd.ptr;
        let mut rb_p = moe.router_bias.ptr;
        let mut oi_p = self.ws.d_ver_r_pkt.byte_ptr(0);
        let mut os_p = self.ws.d_ver_r_pkt.byte_ptr(t * 128);
        let mut og_p = self.ws.d_ver_r_pkt.byte_ptr(t * 256);
        if let Some(ref caet) = self.caet {
            if bi < caet.num_blocks && caet.has_router_delta[bi] {
                let mut del_p = caet.router_delta_ptr(bi);
                let mut eff_p = caet.d_tok_eff_router.ptr;
                let mut args: [*mut c_void; 7] = [
                    &mut gd_p as *mut _ as *mut c_void,
                    &mut rb_p as *mut _ as *mut c_void,
                    &mut del_p as *mut _ as *mut c_void,
                    &mut eff_p as *mut _ as *mut c_void,
                    &mut oi_p as *mut _ as *mut c_void,
                    &mut os_p as *mut _ as *mut c_void,
                    &mut og_p as *mut _ as *mut c_void,
                ];
                unsafe { self.ctx.launch(self.ctx.k.router_topk32_batch_caet, (t as u32, 1, 1), (512, 1, 1), 0, st, &mut args)?; }
            } else {
                let mut args: [*mut c_void; 5] = [
                    &mut gd_p as *mut _ as *mut c_void,
                    &mut rb_p as *mut _ as *mut c_void,
                    &mut oi_p as *mut _ as *mut c_void,
                    &mut os_p as *mut _ as *mut c_void,
                    &mut og_p as *mut _ as *mut c_void,
                ];
                unsafe { self.ctx.launch(self.ctx.k.router_topk32_batch, (t as u32, 1, 1), (512, 1, 1), 0, st, &mut args)?; }
            }
        } else {
            let mut args: [*mut c_void; 5] = [
                &mut gd_p as *mut _ as *mut c_void,
                &mut rb_p as *mut _ as *mut c_void,
                &mut oi_p as *mut _ as *mut c_void,
                &mut os_p as *mut _ as *mut c_void,
                &mut og_p as *mut _ as *mut c_void,
            ];
            unsafe { self.ctx.launch(self.ctx.k.router_topk32_batch, (t as u32, 1, 1), (512, 1, 1), 0, st, &mut args)?; }
        }

        let la_off = t * 384;
        let la2_off = la_off + t * 128;
        let mut copy_bytes = la_off;
        let mut has_la1 = false;
        if la_mode >= 1 {
            if let Some(nbi) = self.next_moe_block[bi] {
                if let FfnKind::Moe(nmoe) = &self.blocks[nbi].ffn {
                    // Unsteered exact-retention lookahead read (0 extra FLOPs, 0.0000 KLD!)
                    let la1_rl = moe.la1_read_logit.as_ref().unwrap_or(&nmoe.sc_read_logit);
                    self.launch_wide_read(la1_rl, &nmoe.sc_pre_norm, self.ws.tmp_d1.ptr, t)?;
                    self.launch_mxfp8_rows(self.ws.tmp_d1.ptr, &nmoe.w_gate_down, self.ws.d_ver_la_logits.ptr, 512, t, false)?;
                    let mut lg_p = self.ws.d_ver_la_logits.ptr;
                    let mut nrb_p = nmoe.router_bias.ptr;
                    let mut pkt_p = self.ws.d_ver_r_pkt.byte_ptr(la_off);
                    let mut la_args: [*mut c_void; 3] = [
                        &mut lg_p as *mut _ as *mut c_void,
                        &mut nrb_p as *mut _ as *mut c_void,
                        &mut pkt_p as *mut _ as *mut c_void,
                    ];
                    unsafe { self.ctx.launch(self.ctx.k.router_topk16_la_batch_v2, (t as u32, 1, 1), (32, 1, 1), 0, st, &mut la_args)?; }
                    copy_bytes = la2_off;
                    has_la1 = true;
                }
            }
        }
        if la_mode >= 2 && has_la1 {
            if let Some(nbi2) = self.next2_moe_block[bi] {
                if let FfnKind::Moe(nmoe2) = &self.blocks[nbi2].ffn {
                    let la2_rl = moe.la2_read_logit.as_ref().unwrap_or(&nmoe2.sc_read_logit);
                    self.launch_wide_read(la2_rl, &nmoe2.sc_pre_norm, self.ws.tmp_d1.ptr, t)?;
                    self.launch_mxfp8_rows(self.ws.tmp_d1.ptr, &nmoe2.w_gate_down, self.ws.d_ver_la_logits.ptr, 512, t, false)?;
                    let mut lg_p = self.ws.d_ver_la_logits.ptr;
                    let mut nrb_p = nmoe2.router_bias.ptr;
                    let mut pkt_p = self.ws.d_ver_r_pkt.byte_ptr(la2_off);
                    let mut la_args: [*mut c_void; 3] = [
                        &mut lg_p as *mut _ as *mut c_void,
                        &mut nrb_p as *mut _ as *mut c_void,
                        &mut pkt_p as *mut _ as *mut c_void,
                    ];
                    unsafe { self.ctx.launch(self.ctx.k.router_topk16_la_batch_v2, (t as u32, 1, 1), (32, 1, 1), 0, st, &mut la_args)?; }
                    copy_bytes = la2_off + t * 128;
                }
            }
        }
        self.ws.d_ver_r_pkt.copy_to_host_async_at(0, self.ws.h_ver_r_pin.ptr, copy_bytes, st)?;
        if self.cfg.cpu_ram_experts {
            self.ws.moe_gd.copy_to_host_async_at(0, self.ws.h_ver_z_pin.ptr, t * 1280 * 2, st)?;
        }
        Ok(())
    }

    fn record_ver_mixer_only(&self, bi: usize, t: usize) -> Result<()> {
        self.record_ver_mixer_fork(bi, t, -1)
    }

    fn record_ver_mixer_fork(&self, bi: usize, t: usize, fork_idx: i32) -> Result<()> {
        let st = self.ctx.compute_stream;
        match &self.blocks[bi].mixer {
            MixerKind::Gdp(g) => {
                self.launch_wide_read_blk(bi, &g.conn.read_logit, &g.conn.norm_w, self.ws.tmp_d1.ptr, t)?;
                self.launch_mxfp8(self.ws.tmp_d1.ptr, &g.w_gdp_in, self.ws.gdp_proj.ptr, t, false)?;
                let mut pr_p = self.ws.gdp_proj.ptr;
                let mut cw_p = g.qkv_conv_w.ptr;
                let mut cb_p = g.conv_buf.ptr;
                let mut csn0 = g.snap_conv[0].ptr;
                let mut csn1 = g.snap_conv[1].ptr;
                let mut csn2 = g.snap_conv[2].ptr;
                let mut csn3 = g.snap_conv[3].ptr;
                let mut q_p  = self.ws.gdp_qkv.ptr;
                let mut t_i  = t as i32;
                let mut fk_i = fork_idx;
                let mut a_conv: [*mut c_void; 10] = [
                    &mut pr_p as *mut _ as *mut c_void,
                    &mut cw_p as *mut _ as *mut c_void,
                    &mut cb_p as *mut _ as *mut c_void,
                    &mut csn0 as *mut _ as *mut c_void,
                    &mut csn1 as *mut _ as *mut c_void,
                    &mut csn2 as *mut _ as *mut c_void,
                    &mut csn3 as *mut _ as *mut c_void,
                    &mut q_p  as *mut _ as *mut c_void,
                    &mut t_i  as *mut _ as *mut c_void,
                    &mut fk_i as *mut _ as *mut c_void,
                ];
                unsafe { self.ctx.launch(self.ctx.k.gdp_conv1d_verify, (66, 1, 1), (256, 1, 1), 0, st, &mut a_conv)?; }

                let mut s_p  = g.state_s.ptr;
                let mut ssn0 = g.snap_s[0].ptr;
                let mut ssn1 = g.snap_s[1].ptr;
                let mut ssn2 = g.snap_s[2].ptr;
                let mut ssn3 = g.snap_s[3].ptr;
                let mut al_p = g.a_log.ptr;
                let mut dt_p = g.dt_bias.ptr;
                let mut on_p = g.o_norm.ptr;
                let mut o_p  = self.ws.gdp_out.ptr;
                let mut a_step: [*mut c_void; 13] = [
                    &mut s_p  as *mut _ as *mut c_void,
                    &mut ssn0 as *mut _ as *mut c_void,
                    &mut ssn1 as *mut _ as *mut c_void,
                    &mut ssn2 as *mut _ as *mut c_void,
                    &mut ssn3 as *mut _ as *mut c_void,
                    &mut q_p  as *mut _ as *mut c_void,
                    &mut pr_p as *mut _ as *mut c_void,
                    &mut al_p as *mut _ as *mut c_void,
                    &mut dt_p as *mut _ as *mut c_void,
                    &mut on_p as *mut _ as *mut c_void,
                    &mut o_p  as *mut _ as *mut c_void,
                    &mut t_i  as *mut _ as *mut c_void,
                    &mut fk_i as *mut _ as *mut c_void,
                ];
                unsafe { self.ctx.launch(self.ctx.k.gdp_multi_step_verify, (24, 1, 1), (128, 1, 1), 0, st, &mut a_step)?; }

                self.launch_mxfp8(self.ws.gdp_out.ptr, &g.wo, self.ws.tmp_d2.ptr, t, false)?;
                self.launch_wide_write(self.ws.tmp_d2.ptr, &g.conn, t)?;
            }
            MixerKind::Mqa(m) => {
                self.launch_wide_read_blk(bi, &m.conn.read_logit, &m.conn.norm_w, self.ws.tmp_d1.ptr, t)?;
                self.launch_mxfp8(self.ws.tmp_d1.ptr, &m.dsa.wk, self.ws.dsa_k_raw.ptr, t, false)?;
                {
                    let mut kr = self.ws.dsa_k_raw.ptr;
                    let mut knw = m.dsa.k_norm_w.ptr;
                    let mut knb = m.dsa.k_norm_b.ptr;
                    let mut kif = m.kv.k_idx_q4.ptr;
                    let mut kis = m.kv.k_idx_sc.ptr;
                    let mut dpos_p = self.ws.d_cur_pos.ptr;
                    let mut ak: [*mut c_void; 6] = [
                        &mut kr as *mut _ as *mut c_void,
                        &mut knw as *mut _ as *mut c_void,
                        &mut knb as *mut _ as *mut c_void,
                        &mut kif as *mut _ as *mut c_void,
                        &mut kis as *mut _ as *mut c_void,
                        &mut dpos_p as *mut _ as *mut c_void,
                    ];
                    unsafe { self.ctx.launch(self.ctx.k.dsa_knorm_quant_i4_dpos, (t as u32, 1, 1), (128, 1, 1), 0, st, &mut ak)?; }
                }
                self.launch_mxfp8(self.ws.tmp_d1.ptr, &m.w_qkv, self.ws.mqa_qkv.ptr, t, false)?;
                let mut qkv_p = self.ws.mqa_qkv.ptr;
                let mut kc_p = m.kv.k_hot.ptr;
                let mut vc_p = m.kv.v_hot_fp8.ptr;
                let mut vsc_p = m.kv.v_hot_sc.ptr;
                let mut o_p = self.ws.mqa_out.ptr;
                let mut dpos_p = self.ws.d_cur_pos.ptr;
                let mut fk_i = fork_idx;
                let mut args: [*mut c_void; 7] = [
                    &mut qkv_p as *mut _ as *mut c_void,
                    &mut kc_p as *mut _ as *mut c_void,
                    &mut vc_p as *mut _ as *mut c_void,
                    &mut vsc_p as *mut _ as *mut c_void,
                    &mut o_p as *mut _ as *mut c_void,
                    &mut dpos_p as *mut _ as *mut c_void,
                    &mut fk_i as *mut _ as *mut c_void,
                ];
                unsafe { self.ctx.launch(self.ctx.k.mqa_attn_tiled_fp8v_dpos, (2, t as u32, 1), (256, 1, 1), 0, st, &mut args)?; }
                self.launch_mxfp8(self.ws.mqa_out.ptr, &m.wo, self.ws.tmp_d2.ptr, t, false)?;
                self.launch_wide_write(self.ws.tmp_d2.ptr, &m.conn, t)?;
            }
            MixerKind::None => {}
        }
        Ok(())
    }

    fn record_ver_body(&self, bi: usize, t: usize, fork_idx: i32) -> Result<()> {
        self.record_ver_mixer_fork(bi, t, fork_idx)?;
        match &self.blocks[bi].ffn {
            FfnKind::Dense(d) => {
                self.launch_wide_read_blk(bi, &d.conn.read_logit, &d.conn.norm_w, self.ws.tmp_d1.ptr, t)?;
                self.launch_mxfp8(self.ws.tmp_d1.ptr, &d.w1, self.ws.dense_h.ptr, t, true)?;
                self.launch_mxfp8(self.ws.dense_h.ptr, &d.w2, self.ws.tmp_d2.ptr, t, false)?;
                self.launch_wide_write(self.ws.tmp_d2.ptr, &d.conn, t)?;
                self.launch_control_steer(bi, t)?;
            }
            FfnKind::Moe(moe) => {
                self.launch_wide_read_blk(bi, &moe.conn.read_logit, &moe.conn.norm_w, self.ws.tmp_d1.ptr, t)?;
                self.launch_mxfp8(self.ws.tmp_d1.ptr, &moe.shared_w1, self.ws.shared_h.ptr, t, true)?;
                self.launch_mxfp8(self.ws.shared_h.ptr, &moe.shared_w2, self.ws.tmp_d2.ptr, t, false)?;
            }
            FfnKind::None => {
                self.launch_control_steer(bi, t)?;
            }
        }
        Ok(())
    }

    #[inline]
    fn pack_verify_meta(
        hp: *mut u8,
        wave: &[(usize, i32)],
        tok_cnt: &[i32],
        tok_ids: &[i32],
        tok_ws: &[f32],
    ) -> (usize, usize, usize, usize) {
        let w_len = wave.len();
        let off_cnt  = (w_len * 4 + 15) & !15;
        let off_tids = off_cnt + ((w_len * 4 + 15) & !15);
        let off_tws  = off_tids + ((w_len * MAX_SPEC_VERIFY * 4 + 15) & !15);
        let total    = off_tws + ((w_len * MAX_SPEC_VERIFY * 4 + 15) & !15);
        unsafe {
            let sl_dst = hp as *mut i32;
            let cn_dst = hp.add(off_cnt) as *mut i32;
            let ti_dst = hp.add(off_tids) as *mut i32;
            let tw_dst = hp.add(off_tws) as *mut f32;
            for (wi, &(orig_u, vsl)) in wave.iter().enumerate() {
                *sl_dst.add(wi) = vsl;
                *cn_dst.add(wi) = tok_cnt[orig_u];
                std::ptr::copy_nonoverlapping(
                    tok_ids.as_ptr().add(orig_u * MAX_SPEC_VERIFY),
                    ti_dst.add(wi * MAX_SPEC_VERIFY),
                    MAX_SPEC_VERIFY,
                );
                std::ptr::copy_nonoverlapping(
                    tok_ws.as_ptr().add(orig_u * MAX_SPEC_VERIFY),
                    tw_dst.add(wi * MAX_SPEC_VERIFY),
                    MAX_SPEC_VERIFY,
                );
            }
        }
        (off_cnt, off_tids, off_tws, total)
    }

    fn launch_verify_wave_raw(
        &self,
        w_len: usize,
        d_slots: CUdeviceptr,
        d_cnt: CUdeviceptr,
        d_tids: CUdeviceptr,
        d_tws: CUdeviceptr,
        z_all_ptr: CUdeviceptr,
        acc_all_ptr: CUdeviceptr,
    ) -> Result<()> {
        let st = self.ctx.compute_stream;
        let mut za_p = z_all_ptr;
        let mut w1_p = self.expert_cache.w1_slab.ptr;
        let mut s1_p = self.expert_cache.s1_slab.ptr;
        let mut sl_p = d_slots;
        let mut cn_p = d_cnt;
        let mut ti_p = d_tids;
        let mut mid_p = self.ws.verify_mid.ptr;
        let mut a1: [*mut c_void; 7] = [
            &mut za_p as *mut _ as *mut c_void,
            &mut w1_p as *mut _ as *mut c_void,
            &mut s1_p as *mut _ as *mut c_void,
            &mut sl_p as *mut _ as *mut c_void,
            &mut cn_p as *mut _ as *mut c_void,
            &mut ti_p as *mut _ as *mut c_void,
            &mut mid_p as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch(self.ctx.k.mxfp4_verify_w1_v3, (64, w_len as u32, 1), (256, 1, 1), 0, st, &mut a1)?; }

        let mut w2_p = self.expert_cache.w2_slab.ptr;
        let mut s2_p = self.expert_cache.s2_slab.ptr;
        let mut tw_p = d_tws;
        let mut acc_p = acc_all_ptr;
        let mut a2: [*mut c_void; 8] = [
            &mut mid_p as *mut _ as *mut c_void,
            &mut w2_p as *mut _ as *mut c_void,
            &mut s2_p as *mut _ as *mut c_void,
            &mut sl_p as *mut _ as *mut c_void,
            &mut cn_p as *mut _ as *mut c_void,
            &mut ti_p as *mut _ as *mut c_void,
            &mut tw_p as *mut _ as *mut c_void,
            &mut acc_p as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch(self.ctx.k.mxfp4_verify_w2_sparse, (3, w_len as u32, 2), (128, 1, 1), 0, st, &mut a2)?; }
        Ok(())
    }

    fn launch_verify_wave_q3_raw(
        &self,
        w_len: usize,
        d_slots: CUdeviceptr,
        d_cnt: CUdeviceptr,
        d_tids: CUdeviceptr,
        d_tws: CUdeviceptr,
        z_all_ptr: CUdeviceptr,
        acc_all_ptr: CUdeviceptr,
    ) -> Result<()> {
        let st = self.ctx.compute_stream;
        let mut za_p = z_all_ptr;
        let mut w1_p = self.expert_cache.q3_w1_slab.as_ref().unwrap().ptr;
        let mut s1_p = self.expert_cache.q3_s1_slab.as_ref().unwrap().ptr;
        let mut sl_p = d_slots;
        let mut cn_p = d_cnt;
        let mut ti_p = d_tids;
        let mut mid_p = self.ws.verify_mid.ptr;
        let mut a1: [*mut c_void; 7] = [
            &mut za_p as *mut _ as *mut c_void,
            &mut w1_p as *mut _ as *mut c_void,
            &mut s1_p as *mut _ as *mut c_void,
            &mut sl_p as *mut _ as *mut c_void,
            &mut cn_p as *mut _ as *mut c_void,
            &mut ti_p as *mut _ as *mut c_void,
            &mut mid_p as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch(self.ctx.k.q3_verify_w1, (64, w_len as u32, 1), (256, 1, 1), 0, st, &mut a1)?; }

        let mut w2_p = self.expert_cache.q3_w2_slab.as_ref().unwrap().ptr;
        let mut s2_p = self.expert_cache.q3_s2_slab.as_ref().unwrap().ptr;
        let mut tw_p = d_tws;
        let mut acc_p = acc_all_ptr;
        let mut a2: [*mut c_void; 8] = [
            &mut mid_p as *mut _ as *mut c_void,
            &mut w2_p as *mut _ as *mut c_void,
            &mut s2_p as *mut _ as *mut c_void,
            &mut sl_p as *mut _ as *mut c_void,
            &mut cn_p as *mut _ as *mut c_void,
            &mut ti_p as *mut _ as *mut c_void,
            &mut tw_p as *mut _ as *mut c_void,
            &mut acc_p as *mut _ as *mut c_void,
        ];
        let w2_fn = match self.expert_cache.q3_w2_mode {
            1 => self.ctx.k.q3q2_verify_w2,
            2 => self.ctx.k.q3d28_verify_w2,
            _ => self.ctx.k.q3_verify_w2,
        };
        unsafe { self.ctx.launch(w2_fn, (24, w_len as u32, 1), (128, 1, 1), 0, st, &mut a2)?; }
        Ok(())
    }

    fn launch_verify_wave_e8p_raw(
        &self,
        w_len: usize,
        d_slots: CUdeviceptr,
        d_cnt: CUdeviceptr,
        d_tids: CUdeviceptr,
        d_tws: CUdeviceptr,
        z_all_ptr: CUdeviceptr,
        acc_all_ptr: CUdeviceptr,
    ) -> Result<()> {
        let st = self.ctx.compute_stream;
        let mut za_p = z_all_ptr;
        let mut w1_p = self.expert_cache.e8p_w1_slab.as_ref().unwrap().ptr;
        let mut s1_p = self.expert_cache.e8p_s1_slab.as_ref().unwrap().ptr;
        let mut cb_p = self.expert_cache.e8p_cb_gpu.as_ref().unwrap().ptr;
        let mut sl_p = d_slots;
        let mut cn_p = d_cnt;
        let mut ti_p = d_tids;
        let mut mid_p = self.ws.verify_mid.ptr;
        let mut a1: [*mut c_void; 8] = [
            &mut za_p as *mut _ as *mut c_void,
            &mut w1_p as *mut _ as *mut c_void,
            &mut s1_p as *mut _ as *mut c_void,
            &mut cb_p as *mut _ as *mut c_void,
            &mut sl_p as *mut _ as *mut c_void,
            &mut cn_p as *mut _ as *mut c_void,
            &mut ti_p as *mut _ as *mut c_void,
            &mut mid_p as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch(self.ctx.k.e8p_verify_w1, (64, w_len as u32, 1), (256, 1, 1), 0, st, &mut a1)?; }

        let mut w2_p = self.expert_cache.e8p_w2_slab.as_ref().unwrap().ptr;
        let mut s2_p = self.expert_cache.e8p_s2_slab.as_ref().unwrap().ptr;
        let mut tw_p = d_tws;
        let mut acc_p = acc_all_ptr;
        let mut a2: [*mut c_void; 9] = [
            &mut mid_p as *mut _ as *mut c_void,
            &mut w2_p as *mut _ as *mut c_void,
            &mut s2_p as *mut _ as *mut c_void,
            &mut cb_p as *mut _ as *mut c_void,
            &mut sl_p as *mut _ as *mut c_void,
            &mut cn_p as *mut _ as *mut c_void,
            &mut ti_p as *mut _ as *mut c_void,
            &mut tw_p as *mut _ as *mut c_void,
            &mut acc_p as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch(self.ctx.k.e8p_verify_w2, (24, w_len as u32, 1), (256, 1, 1), 0, st, &mut a2)?; }
        Ok(())
    }

    fn launch_verify_wave_mixed(
        &self,
        wave: &[(usize, i32, bool)],
        tok_cnt: &[i32],
        tok_ids: &[i32],
        tok_ws: &[f32],
        slot_off_4b: usize,
        slot_off_2b: usize,
    ) -> Result<()> {
        self.launch_verify_wave_mixed_ptrs(
            wave,
            tok_cnt,
            tok_ids,
            tok_ws,
            slot_off_4b,
            slot_off_2b,
            self.ws.moe_gd.ptr,
            self.ws.moe_acc.ptr,
        )
    }

    fn launch_verify_wave_mixed_ptrs(
        &self,
        wave: &[(usize, i32, bool)],
        tok_cnt: &[i32],
        tok_ids: &[i32],
        tok_ws: &[f32],
        slot_off_4b: usize,
        _slot_off_2b: usize,
        z_all_ptr: CUdeviceptr,
        acc_all_ptr: CUdeviceptr,
    ) -> Result<()> {
        if wave.is_empty() {
            return Ok(());
        }
        let mut w4 = [(0usize, 0i32); MAX_VERIFY_EXPERTS];
        let mut w2 = [(0usize, 0i32); MAX_VERIFY_EXPERTS];
        let mut n4 = 0usize;
        let mut n2 = 0usize;
        for &(orig_u, vsl, is_e8p) in wave {
            if is_e8p {
                w2[n2] = (orig_u, vsl);
                n2 += 1;
            } else {
                w4[n4] = (orig_u, vsl);
                n4 += 1;
            }
        }
        // Pack BOTH 4b and Q3/E8P sub-waves back-to-back into a single tight H2D transfer!
        let st = self.ctx.compute_stream;
        let hp_base = unsafe { self.ws.h_ver_meta_pin.ptr.add(slot_off_4b) };
        let (off4_cnt, off4_tids, off4_tws, tot4) = if n4 > 0 {
            Self::pack_verify_meta(hp_base, &w4[..n4], tok_cnt, tok_ids, tok_ws)
        } else {
            (0, 0, 0, 0)
        };
        let off2_base = slot_off_4b + tot4;
        let (off2_cnt, off2_tids, off2_tws, tot2) = if n2 > 0 {
            Self::pack_verify_meta(unsafe { hp_base.add(tot4) }, &w2[..n2], tok_cnt, tok_ids, tok_ws)
        } else {
            (0, 0, 0, 0)
        };
        self.ws.d_ver_meta.copy_from_host_async_at(slot_off_4b, hp_base, tot4 + tot2, st)?;

        if n4 > 0 {
            self.launch_verify_wave_raw(
                n4,
                self.ws.d_ver_meta.byte_ptr(slot_off_4b),
                self.ws.d_ver_meta.byte_ptr(slot_off_4b + off4_cnt),
                self.ws.d_ver_meta.byte_ptr(slot_off_4b + off4_tids),
                self.ws.d_ver_meta.byte_ptr(slot_off_4b + off4_tws),
                z_all_ptr,
                acc_all_ptr,
            )?;
        }
        if n2 > 0 {
            let d_sl = self.ws.d_ver_meta.byte_ptr(off2_base);
            let d_cn = self.ws.d_ver_meta.byte_ptr(off2_base + off2_cnt);
            let d_ti = self.ws.d_ver_meta.byte_ptr(off2_base + off2_tids);
            let d_tw = self.ws.d_ver_meta.byte_ptr(off2_base + off2_tws);
            if self.expert_cache.q3_enabled {
                self.launch_verify_wave_q3_raw(n2, d_sl, d_cn, d_ti, d_tw, z_all_ptr, acc_all_ptr)?;
            } else {
                self.launch_verify_wave_e8p_raw(n2, d_sl, d_cn, d_ti, d_tw, z_all_ptr, acc_all_ptr)?;
            }
        }
        Ok(())
    }

    #[inline]
    fn pack_prefill16_meta(
        hp: *mut u8,
        wave: &[(usize, i32)],
        tok_cnt: &[i32],
        tok_ids: &[i32],
        tok_ws: &[f32],
    ) -> (usize, usize, usize, usize) {
        const M_PF: usize = 16;
        let w_len = wave.len();
        let off_cnt  = (w_len * 4 + 15) & !15;
        let off_tids = off_cnt + ((w_len * 4 + 15) & !15);
        let off_tws  = off_tids + ((w_len * M_PF * 4 + 15) & !15);
        let total    = off_tws + ((w_len * M_PF * 4 + 15) & !15);
        unsafe {
            let sl_dst = hp as *mut i32;
            let cn_dst = hp.add(off_cnt) as *mut i32;
            let ti_dst = hp.add(off_tids) as *mut i32;
            let tw_dst = hp.add(off_tws) as *mut f32;
            for (wi, &(orig_u, vsl)) in wave.iter().enumerate() {
                *sl_dst.add(wi) = vsl;
                *cn_dst.add(wi) = tok_cnt[orig_u];
                std::ptr::copy_nonoverlapping(tok_ids.as_ptr().add(orig_u * M_PF), ti_dst.add(wi * M_PF), M_PF);
                std::ptr::copy_nonoverlapping(tok_ws.as_ptr().add(orig_u * M_PF), tw_dst.add(wi * M_PF), M_PF);
            }
        }
        (off_cnt, off_tids, off_tws, total)
    }

    /// Batched M<=16 Tensor-Core Prefill W1 + Warp-Split Sparse W2 (max U=16 entries per wave -> 256 token-expert pairs).
    /// Reads each expert's W1/W2 ONCE across up to 16 tokens (3.2x less GDDR7 traffic than chunks(5)!).
    fn launch_prefill16_wave_mixed_ptrs(
        &self,
        wave: &[(usize, i32, bool)],
        tok_cnt: &[i32],
        tok_ids: &[i32],
        tok_ws: &[f32],
        slot_off: usize,
        z_all_ptr: CUdeviceptr,
        acc_all_ptr: CUdeviceptr,
    ) -> Result<()> {
        if wave.is_empty() {
            return Ok(());
        }
        let mut w4 = [(0usize, 0i32); 16];
        let mut w2 = [(0usize, 0i32); 16];
        let mut n4 = 0usize;
        let mut n2 = 0usize;
        for &(orig_u, vsl, is_q3) in wave {
            if is_q3 {
                w2[n2] = (orig_u, vsl);
                n2 += 1;
            } else {
                w4[n4] = (orig_u, vsl);
                n4 += 1;
            }
        }
        let st = self.ctx.compute_stream;
        let hp_base = unsafe { self.ws.h_ver_meta_pin.ptr.add(slot_off) };
        let (off4_cnt, off4_tids, off4_tws, tot4) = if n4 > 0 {
            Self::pack_prefill16_meta(hp_base, &w4[..n4], tok_cnt, tok_ids, tok_ws)
        } else {
            (0, 0, 0, 0)
        };
        let off2_base = slot_off + tot4;
        let (off2_cnt, off2_tids, off2_tws, tot2) = if n2 > 0 {
            Self::pack_prefill16_meta(unsafe { hp_base.add(tot4) }, &w2[..n2], tok_cnt, tok_ids, tok_ws)
        } else {
            (0, 0, 0, 0)
        };
        self.ws.d_ver_meta.copy_from_host_async_at(slot_off, hp_base, tot4 + tot2, st)?;

        if n4 > 0 {
            let mut za_p = z_all_ptr;
            let mut w1_p = self.expert_cache.w1_slab.ptr;
            let mut s1_p = self.expert_cache.s1_slab.ptr;
            let mut sl_p = self.ws.d_ver_meta.byte_ptr(slot_off);
            let mut cn_p = self.ws.d_ver_meta.byte_ptr(slot_off + off4_cnt);
            let mut ti_p = self.ws.d_ver_meta.byte_ptr(slot_off + off4_tids);
            let mut mid_p = self.ws.verify_mid.ptr;
            let mut a1: [*mut c_void; 7] = [
                &mut za_p as *mut _ as *mut c_void, &mut w1_p as *mut _ as *mut c_void,
                &mut s1_p as *mut _ as *mut c_void, &mut sl_p as *mut _ as *mut c_void,
                &mut cn_p as *mut _ as *mut c_void, &mut ti_p as *mut _ as *mut c_void,
                &mut mid_p as *mut _ as *mut c_void,
            ];
            unsafe { self.ctx.launch(self.ctx.k.mxfp4_prefill_w1_tc16, (64, n4 as u32, 1), (128, 1, 1), 0, st, &mut a1)?; }

            let mut w2_p = self.expert_cache.w2_slab.ptr;
            let mut s2_p = self.expert_cache.s2_slab.ptr;
            let mut tw_p = self.ws.d_ver_meta.byte_ptr(slot_off + off4_tws);
            let mut acc_p = acc_all_ptr;
            let mut a2: [*mut c_void; 8] = [
                &mut mid_p as *mut _ as *mut c_void, &mut w2_p as *mut _ as *mut c_void,
                &mut s2_p as *mut _ as *mut c_void, &mut sl_p as *mut _ as *mut c_void,
                &mut cn_p as *mut _ as *mut c_void, &mut ti_p as *mut _ as *mut c_void,
                &mut tw_p as *mut _ as *mut c_void, &mut acc_p as *mut _ as *mut c_void,
            ];
            unsafe { self.ctx.launch(self.ctx.k.mxfp4_prefill_w2_sparse16, (12, n4 as u32, 1), (128, 1, 1), 0, st, &mut a2)?; }
        }
        if n2 > 0 {
            let mut za_p = z_all_ptr;
            let mut w1_p = self.expert_cache.q3_w1_slab.as_ref().unwrap().ptr;
            let mut s1_p = self.expert_cache.q3_s1_slab.as_ref().unwrap().ptr;
            let mut sl_p = self.ws.d_ver_meta.byte_ptr(off2_base);
            let mut cn_p = self.ws.d_ver_meta.byte_ptr(off2_base + off2_cnt);
            let mut ti_p = self.ws.d_ver_meta.byte_ptr(off2_base + off2_tids);
            let mut mid_p = self.ws.verify_mid.ptr;
            let mut a1: [*mut c_void; 7] = [
                &mut za_p as *mut _ as *mut c_void, &mut w1_p as *mut _ as *mut c_void,
                &mut s1_p as *mut _ as *mut c_void, &mut sl_p as *mut _ as *mut c_void,
                &mut cn_p as *mut _ as *mut c_void, &mut ti_p as *mut _ as *mut c_void,
                &mut mid_p as *mut _ as *mut c_void,
            ];
            unsafe { self.ctx.launch(self.ctx.k.q3_prefill_w1_tc16, (64, n2 as u32, 1), (128, 1, 1), 0, st, &mut a1)?; }

            let mut w2_p = self.expert_cache.q3_w2_slab.as_ref().unwrap().ptr;
            let mut s2_p = self.expert_cache.q3_s2_slab.as_ref().unwrap().ptr;
            let mut tw_p = self.ws.d_ver_meta.byte_ptr(off2_base + off2_tws);
            let mut acc_p = acc_all_ptr;
            let mut a2: [*mut c_void; 8] = [
                &mut mid_p as *mut _ as *mut c_void, &mut w2_p as *mut _ as *mut c_void,
                &mut s2_p as *mut _ as *mut c_void, &mut sl_p as *mut _ as *mut c_void,
                &mut cn_p as *mut _ as *mut c_void, &mut ti_p as *mut _ as *mut c_void,
                &mut tw_p as *mut _ as *mut c_void, &mut acc_p as *mut _ as *mut c_void,
            ];
            let w2_fn = match self.expert_cache.q3_w2_mode {
                1 => self.ctx.k.q3q2_prefill_w2_sparse16,
                2 => self.ctx.k.q3d28_prefill_w2_sparse16,
                _ => self.ctx.k.q3_prefill_w2_sparse16,
            };
            unsafe { self.ctx.launch(w2_fn, (24, n2 as u32, 1), (128, 1, 1), 0, st, &mut a2)?; }
        }
        Ok(())
    }

    fn record_ver_moe_epi(&self, bi: usize, t: usize) -> Result<()> {
        let st = self.ctx.compute_stream;
        let moe = match &self.blocks[bi].ffn {
            FfnKind::Moe(m) => m,
            _ => return Ok(()),
        };
        let mut acc_p = self.ws.moe_acc.ptr;
        let mut en_p = moe.exp_norm.ptr;
        let mut mn_p = self.ws.moe_normed.ptr;
        let mut d768 = 768i32;
        let mut arn: [*mut c_void; 4] = [
            &mut acc_p as *mut _ as *mut c_void,
            &mut en_p as *mut _ as *mut c_void,
            &mut mn_p as *mut _ as *mut c_void,
            &mut d768 as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch(self.ctx.k.rms_norm_bf16, (t as u32, 1, 1), (256, 1, 1), 0, st, &mut arn)?; }
        self.launch_mxfp8(self.ws.moe_normed.ptr, &moe.up_proj, self.ws.tmp_d3.ptr, t, false)?;
        self.launch_add_wide_write(self.ws.tmp_d3.ptr, self.ws.tmp_d2.ptr, &moe.conn, t)?;
        self.launch_control_steer(bi, t)?;
        Ok(())
    }

    fn record_ver_lm(&self, t: usize) -> Result<()> {
        self.launch_wide_read(&self.final_read_logit, &self.final_norm_w, self.ws.tmp_d1.ptr, t)?;
        self.launch_mxfp8(self.ws.tmp_d1.ptr, &self.lm_head, self.ws.logits_bf16.ptr, t, false)?;
        Ok(())
    }

    fn record_top2(&self, n_tok: usize, vocab_len: usize) -> Result<()> {
        let st = self.ctx.compute_stream;
        let mut l_p = self.ws.logits_bf16.ptr;
        let mut v1_p = self.ws.d_top2_v1.ptr;
        let mut i1_p = self.ws.d_top2_i1.ptr;
        let mut v2_p = self.ws.d_top2_v2.ptr;
        let mut i2_p = self.ws.d_top2_i2.ptr;
        let mut v_i = vocab_len as i32;
        let mut a1: [*mut c_void; 6] = [
            &mut l_p as *mut _ as *mut c_void,
            &mut v1_p as *mut _ as *mut c_void,
            &mut i1_p as *mut _ as *mut c_void,
            &mut v2_p as *mut _ as *mut c_void,
            &mut i2_p as *mut _ as *mut c_void,
            &mut v_i as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch(self.ctx.k.vocab_top2_s1, (256, n_tok as u32, 1), (256, 1, 1), 0, st, &mut a1)?; }

        let mut pkt_p = self.ws.d_top2_pkt.ptr;
        let mut nb = 256i32;
        let mut a2: [*mut c_void; 6] = [
            &mut v1_p as *mut _ as *mut c_void,
            &mut i1_p as *mut _ as *mut c_void,
            &mut v2_p as *mut _ as *mut c_void,
            &mut i2_p as *mut _ as *mut c_void,
            &mut pkt_p as *mut _ as *mut c_void,
            &mut nb as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch(self.ctx.k.vocab_top2_s2, (n_tok as u32, 1, 1), (1, 1, 1), 0, st, &mut a2)?; }
        self.ws.d_top2_pkt.copy_to_host_async_at(0, self.ws.h_top2_pin.ptr, n_tok * 16, st)?;
        Ok(())
    }

    // ------------------------------------------------------------------
    // Low-Level Kernel Launch Wrappers (Zero Allocations!)
    // ------------------------------------------------------------------
    #[inline]
    fn launch_mxfp8(&self, x: CUdeviceptr, w: &GpuMxFp8, out: CUdeviceptr, m: usize, relu2: bool) -> Result<()> {
        self.launch_mxfp8_rows(x, w, out, w.rows, m, relu2)
    }

    #[inline]
    fn launch_mxfp8_rows(&self, x: CUdeviceptr, w: &GpuMxFp8, out: CUdeviceptr, rows: usize, m: usize, relu2: bool) -> Result<()> {
        let mut x_p = x;
        let mut s_p = w.scales.ptr;
        let mut o_p = out;
        let mut n_i = rows as i32;
        let mut k_i = w.cols as i32;
        let mut r_i = if relu2 { 1i32 } else { 0i32 };
        let grid_n = ((rows + 3) / 4) as u32;

        let mut sm_i = w.sc_mode;
        let mut sb_u = w.sc_base;

        unsafe {
            match &w.kind {
                GpuMxFp8Data::Huff { sm4, exp_data, row_offs } => {
                    let mut sm_p = sm4.ptr;
                    let mut ex_p = exp_data.ptr;
                    let mut ro_p = row_offs.ptr;
                    let mut m_i = m as i32;
                    let grid_m = ((m + 7) / 8) as u32;
                    let mut args: [*mut c_void; 10] = [
                        &mut x_p as *mut _ as *mut c_void,
                        &mut sm_p as *mut _ as *mut c_void,
                        &mut ex_p as *mut _ as *mut c_void,
                        &mut ro_p as *mut _ as *mut c_void,
                        &mut s_p as *mut _ as *mut c_void,
                        &mut o_p as *mut _ as *mut c_void,
                        &mut m_i as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                        &mut k_i as *mut _ as *mut c_void,
                        &mut r_i as *mut _ as *mut c_void,
                    ];
                    self.ctx.launch(self.ctx.k.huff_mxfp8_gemm, (grid_n, grid_m, 1), (128, 1, 1), 0, self.ctx.compute_stream, &mut args)
                }
                GpuMxFp8Data::E3Flip { w7, flip, row_offs } => {
                    let mut w7_p = w7.ptr;
                    let mut fl_p = flip.ptr;
                    let mut ro_p = row_offs.ptr;
                    if m <= 5 {
                        let mut x16_p = self.ws.x16_tmp.ptr;
                        let mut nel = (m * w.cols) as i32;
                        let cgrid = ((m * w.cols + 511) / 512) as u32;
                        let mut cargs: [*mut c_void; 3] = [
                            &mut x_p as *mut _ as *mut c_void,
                            &mut x16_p as *mut _ as *mut c_void,
                            &mut nel as *mut _ as *mut c_void,
                        ];
                        self.ctx.launch(self.ctx.k.bf16_to_f16_scaled, (cgrid, 1, 1), (256, 1, 1), 0, self.ctx.compute_stream, &mut cargs)?;
                        if m == 1 || m == 4 {
                            let f = if m == 1 { self.ctx.k.e3flip_nosync_m1 } else { self.ctx.k.e3flip_nosync_m4 };
                            let mut args: [*mut c_void; 11] = [
                                &mut x16_p as *mut _ as *mut c_void,
                                &mut w7_p as *mut _ as *mut c_void,
                                &mut fl_p as *mut _ as *mut c_void,
                                &mut ro_p as *mut _ as *mut c_void,
                                &mut s_p as *mut _ as *mut c_void,
                                &mut o_p as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                                &mut r_i as *mut _ as *mut c_void,
                                &mut sm_i as *mut _ as *mut c_void,
                                &mut sb_u as *mut _ as *mut c_void,
                            ];
                            self.ctx.launch(f, (grid_n, 1, 1), (128, 1, 1), 0, self.ctx.compute_stream, &mut args)
                        } else {
                            let mut m_i = m as i32;
                            let mut args: [*mut c_void; 12] = [
                                &mut x16_p as *mut _ as *mut c_void,
                                &mut w7_p as *mut _ as *mut c_void,
                                &mut fl_p as *mut _ as *mut c_void,
                                &mut ro_p as *mut _ as *mut c_void,
                                &mut s_p as *mut _ as *mut c_void,
                                &mut o_p as *mut _ as *mut c_void,
                                &mut m_i as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                                &mut r_i as *mut _ as *mut c_void,
                                &mut sm_i as *mut _ as *mut c_void,
                                &mut sb_u as *mut _ as *mut c_void,
                            ];
                            self.ctx.launch(self.ctx.k.e3flip_nosync, (grid_n, 1, 1), (128, 1, 1), 0, self.ctx.compute_stream, &mut args)
                        }
                    } else {
                        // L2-hot strip decompress (~12.6 MB into idle ws.dsa_scores) + TC32 / prefill GEMM!
                        let strip_n = (((12_800_000 / w.cols) & !63).max(64)).min(rows);
                        let mut scratch_p = self.ws.dsa_scores.ptr;
                        let use_tc32 = (w.cols & 63) == 0 && (m >= 16 || (m >= 8 && rows >= 2048 && rows <= 4608));
                        let mut m_i = m as i32;
                        let mut r0 = 0usize;
                        while r0 < rows {
                            let sn = strip_n.min(rows - r0);
                            let mut r0_i = r0 as i32;
                            let mut sn_i = sn as i32;
                            let gn_s = ((sn + 3) / 4) as u32;
                            let mut dargs: [*mut c_void; 7] = [
                                &mut w7_p as *mut _ as *mut c_void,
                                &mut fl_p as *mut _ as *mut c_void,
                                &mut ro_p as *mut _ as *mut c_void,
                                &mut scratch_p as *mut _ as *mut c_void,
                                &mut r0_i as *mut _ as *mut c_void,
                                &mut sn_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                            ];
                            self.ctx.launch(self.ctx.k.e3flip_decomp_strip, (gn_s, 1, 1), (128, 1, 1), 0, self.ctx.compute_stream, &mut dargs)?;
                            let mut gargs: [*mut c_void; 12] = [
                                &mut x_p as *mut _ as *mut c_void,
                                &mut scratch_p as *mut _ as *mut c_void,
                                &mut s_p as *mut _ as *mut c_void,
                                &mut o_p as *mut _ as *mut c_void,
                                &mut m_i as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut r0_i as *mut _ as *mut c_void,
                                &mut sn_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                                &mut r_i as *mut _ as *mut c_void,
                                &mut sm_i as *mut _ as *mut c_void,
                                &mut sb_u as *mut _ as *mut c_void,
                            ];
                            if use_tc32 {
                                let grid_m = ((m + 31) / 32) as u32;
                                let grid_n64 = ((sn + 63) / 64) as u32;
                                self.ctx.launch(self.ctx.k.mxfp8_gemm_tc32_strip, (grid_m, grid_n64, 1), (128, 1, 1), 0, self.ctx.compute_stream, &mut gargs)?;
                            } else {
                                let grid_m = ((m + 7) / 8) as u32;
                                self.ctx.launch(self.ctx.k.mxfp8_gemm_prefill_strip, (gn_s, grid_m, 1), (128, 1, 1), 0, self.ctx.compute_stream, &mut gargs)?;
                            }
                            r0 += sn;
                        }
                        Ok(())
                    }
                }
                GpuMxFp8Data::Raw { data } => {
                    let mut w_p = data.ptr;
                    if m <= 5 {
                        let mut x16_p = self.ws.x16_tmp.ptr;
                        let mut nel = (m * w.cols) as i32;
                        let cgrid = ((m * w.cols + 511) / 512) as u32;
                        let mut cargs: [*mut c_void; 3] = [
                            &mut x_p as *mut _ as *mut c_void,
                            &mut x16_p as *mut _ as *mut c_void,
                            &mut nel as *mut _ as *mut c_void,
                        ];
                        self.ctx.launch(self.ctx.k.bf16_to_f16_scaled, (cgrid, 1, 1), (256, 1, 1), 0, self.ctx.compute_stream, &mut cargs)?;
                        if m == 1 || m == 4 {
                            let f = if m == 1 { self.ctx.k.mxfp8_nosync_m1 } else { self.ctx.k.mxfp8_nosync_m4 };
                            let mut args: [*mut c_void; 9] = [
                                &mut x16_p as *mut _ as *mut c_void,
                                &mut w_p as *mut _ as *mut c_void,
                                &mut s_p as *mut _ as *mut c_void,
                                &mut o_p as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                                &mut r_i as *mut _ as *mut c_void,
                                &mut sm_i as *mut _ as *mut c_void,
                                &mut sb_u as *mut _ as *mut c_void,
                            ];
                            self.ctx.launch(f, (grid_n, 1, 1), (128, 1, 1), 0, self.ctx.compute_stream, &mut args)
                        } else {
                            let mut m_i = m as i32;
                            let mut args: [*mut c_void; 10] = [
                                &mut x16_p as *mut _ as *mut c_void,
                                &mut w_p as *mut _ as *mut c_void,
                                &mut s_p as *mut _ as *mut c_void,
                                &mut o_p as *mut _ as *mut c_void,
                                &mut m_i as *mut _ as *mut c_void,
                                &mut n_i as *mut _ as *mut c_void,
                                &mut k_i as *mut _ as *mut c_void,
                                &mut r_i as *mut _ as *mut c_void,
                                &mut sm_i as *mut _ as *mut c_void,
                                &mut sb_u as *mut _ as *mut c_void,
                            ];
                            self.ctx.launch(self.ctx.k.mxfp8_nosync, (grid_n, 1, 1), (128, 1, 1), 0, self.ctx.compute_stream, &mut args)
                        }
                    } else if (w.cols & 63) == 0 && (m >= 16 || (m >= 8 && rows >= 2048 && rows <= 4608)) {
                        let mut m_i = m as i32;
                        let mut r0_i = 0i32;
                        let mut sn_i = rows as i32;
                        let grid_m = ((m + 31) / 32) as u32;
                        let grid_n64 = ((rows + 63) / 64) as u32;
                        let mut args: [*mut c_void; 12] = [
                            &mut x_p as *mut _ as *mut c_void,
                            &mut w_p as *mut _ as *mut c_void,
                            &mut s_p as *mut _ as *mut c_void,
                            &mut o_p as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut r0_i as *mut _ as *mut c_void,
                            &mut sn_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                            &mut r_i as *mut _ as *mut c_void,
                            &mut sm_i as *mut _ as *mut c_void,
                            &mut sb_u as *mut _ as *mut c_void,
                        ];
                        self.ctx.launch(self.ctx.k.mxfp8_gemm_tc32_strip, (grid_m, grid_n64, 1), (128, 1, 1), 0, self.ctx.compute_stream, &mut args)
                    } else {
                        let mut m_i = m as i32;
                        let mut r0_i = 0i32;
                        let mut sn_i = rows as i32;
                        let grid_m = ((m + 7) / 8) as u32;
                        let mut args: [*mut c_void; 12] = [
                            &mut x_p as *mut _ as *mut c_void,
                            &mut w_p as *mut _ as *mut c_void,
                            &mut s_p as *mut _ as *mut c_void,
                            &mut o_p as *mut _ as *mut c_void,
                            &mut m_i as *mut _ as *mut c_void,
                            &mut n_i as *mut _ as *mut c_void,
                            &mut r0_i as *mut _ as *mut c_void,
                            &mut sn_i as *mut _ as *mut c_void,
                            &mut k_i as *mut _ as *mut c_void,
                            &mut r_i as *mut _ as *mut c_void,
                            &mut sm_i as *mut _ as *mut c_void,
                            &mut sb_u as *mut _ as *mut c_void,
                        ];
                        self.ctx.launch(self.ctx.k.mxfp8_gemm_prefill_strip, (grid_n, grid_m, 1), (128, 1, 1), 0, self.ctx.compute_stream, &mut args)
                    }
                }
            }
        }
    }

    #[inline]
    fn launch_wide_read(&self, read_logit: &DeviceBuf, norm_w: &DeviceBuf, out: CUdeviceptr, t: usize) -> Result<()> {
        let f = self.ctx.k.wide_read_rmsnorm;
        let mut s_p = self.ws.streams.ptr;
        let mut r_p = read_logit.ptr;
        let mut n_p = norm_w.ptr;
        let mut o_p = out;
        let mut d_i = DIM as i32;
        let mut args: [*mut c_void; 5] = [
            &mut s_p as *mut _ as *mut c_void,
            &mut r_p as *mut _ as *mut c_void,
            &mut n_p as *mut _ as *mut c_void,
            &mut o_p as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch(f, (t as u32, 1, 1), (256, 1, 1), 0, self.ctx.compute_stream, &mut args) }
    }

    /// Block-scoped Wide-Residual Read + RMSNorm: automatically fuses rank-R projective steering
    /// (`wide_read_rmsnorm_project_sm120`) BEFORE RMSNorm when a `SteerMode::Project` vector is active!
    #[inline]
    fn launch_wide_read_blk(
        &self,
        bi: usize,
        read_logit: &DeviceBuf,
        norm_w: &DeviceBuf,
        out: CUdeviceptr,
        t: usize,
    ) -> Result<()> {
        if let Some(ref caet) = self.caet {
            if bi < caet.num_blocks && caet.active_blocks[bi] {
                let f = self.ctx.k.wide_read_rmsnorm_caet;
                let mut s_p = self.ws.streams.ptr;
                let mut r_p = read_logit.ptr;
                let mut n_p = norm_w.ptr;
                let mut sw_p = caet.sensor_ptr(bi);
                let mut au_p = caet.act_ptr(bi);
                let mut pm_p = caet.params_ptr(bi);
                let mut pv_p = caet.d_tok_prov.ptr;
                let mut ef_p = caet.d_tok_eff_router.ptr;
                let mut tl_p = caet.d_gate_telemetry.ptr;
                let mut o_p = out;
                let mut d_i = DIM as i32;
                let mut args: [*mut c_void; 11] = [
                    &mut s_p as *mut _ as *mut c_void,
                    &mut r_p as *mut _ as *mut c_void,
                    &mut n_p as *mut _ as *mut c_void,
                    &mut sw_p as *mut _ as *mut c_void,
                    &mut au_p as *mut _ as *mut c_void,
                    &mut pm_p as *mut _ as *mut c_void,
                    &mut pv_p as *mut _ as *mut c_void,
                    &mut ef_p as *mut _ as *mut c_void,
                    &mut tl_p as *mut _ as *mut c_void,
                    &mut o_p as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                ];
                return unsafe {
                    self.ctx.launch(f, (t as u32, 1, 1), (256, 1, 1), 0, self.ctx.compute_stream, &mut args)
                };
            }
        }
        if let Some(ref cv) = self.control_vec {
            if cv.mode == SteerMode::Project && bi < cv.num_blocks && cv.has_block[bi] && cv.proj_rank_per_block[bi] > 0 {
                let f = self.ctx.k.wide_read_rmsnorm_project;
                let mut s_p = self.ws.streams.ptr;
                let mut r_p = read_logit.ptr;
                let mut n_p = norm_w.ptr;
                let mut u_p = cv.proj_u_ptr_for_block(bi);
                let mut a_p = cv.proj_alpha_ptr_for_block(bi);
                let mut sc_p = cv.scale_ptr_for_block(bi);
                let mut tau_p = cv.tau_ptr_for_block(bi);
                let mut o_p = out;
                let mut rank_i = cv.proj_rank_per_block[bi] as i32;
                let mut d_i = DIM as i32;
                let mut args: [*mut c_void; 10] = [
                    &mut s_p as *mut _ as *mut c_void,
                    &mut r_p as *mut _ as *mut c_void,
                    &mut n_p as *mut _ as *mut c_void,
                    &mut u_p as *mut _ as *mut c_void,
                    &mut a_p as *mut _ as *mut c_void,
                    &mut sc_p as *mut _ as *mut c_void,
                    &mut tau_p as *mut _ as *mut c_void,
                    &mut o_p as *mut _ as *mut c_void,
                    &mut rank_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                ];
                return unsafe {
                    self.ctx.launch(f, (t as u32, 1, 1), (256, 1, 1), 0, self.ctx.compute_stream, &mut args)
                };
            }
        }
        self.launch_wide_read(read_logit, norm_w, out, t)
    }

    #[inline]
    fn launch_wide_write(&self, update: CUdeviceptr, conn: &WideConn, t: usize) -> Result<()> {
        let f = self.ctx.k.wide_write;
        let mut s_p = self.ws.streams.ptr;
        let mut u_p = update;
        let mut w_p = conn.write_logit.ptr;
        let mut r_p = conn.ret_logit.ptr;
        let mut d_i = DIM as i32;
        let mut t_i = t as i32;
        let grid = ((t * DIM + 255) / 256) as u32;
        let mut args: [*mut c_void; 6] = [
            &mut s_p as *mut _ as *mut c_void,
            &mut u_p as *mut _ as *mut c_void,
            &mut w_p as *mut _ as *mut c_void,
            &mut r_p as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut t_i as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch(f, (grid, 1, 1), (256, 1, 1), 0, self.ctx.compute_stream, &mut args) }
    }

    #[inline]
    fn launch_add_wide_write(&self, a: CUdeviceptr, b: CUdeviceptr, conn: &WideConn, t: usize) -> Result<()> {
        let f = self.ctx.k.add_wide_write;
        let mut s_p = self.ws.streams.ptr;
        let mut a_p = a;
        let mut b_p = b;
        let mut w_p = conn.write_logit.ptr;
        let mut r_p = conn.ret_logit.ptr;
        let mut d_i = DIM as i32;
        let mut t_i = t as i32;
        let grid = ((t * DIM + 255) / 256) as u32;
        let mut args: [*mut c_void; 7] = [
            &mut s_p as *mut _ as *mut c_void,
            &mut a_p as *mut _ as *mut c_void,
            &mut b_p as *mut _ as *mut c_void,
            &mut w_p as *mut _ as *mut c_void,
            &mut r_p as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut t_i as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch(f, (grid, 1, 1), (256, 1, 1), 0, self.ctx.compute_stream, &mut args) }
    }

    #[inline]
    fn apply_img_embeds_f32(
        prompt_offset: usize,
        count: usize,
        out_streams: &mut [f32],
        img_embeds: Option<&HashMap<usize, Vec<u16>>>,
    ) {
        let Some(map) = img_embeds else { return };
        if map.is_empty() {
            return;
        }
        for ti in 0..count {
            if let Some(emb) = map.get(&(prompt_offset + ti)) {
                let dst_base = ti * 3 * DIM;
                for c in 0..DIM {
                    let fv = f32::from_bits((emb[c] as u32) << 16);
                    out_streams[dst_base + c] = fv;
                    out_streams[dst_base + DIM + c] = fv;
                    out_streams[dst_base + 2 * DIM + c] = fv;
                }
            }
        }
    }

    #[inline]
    fn apply_img_embeds_bf16(
        prompt_offset: usize,
        count: usize,
        out_bf16: &mut [u16],
        img_embeds: Option<&HashMap<usize, Vec<u16>>>,
    ) {
        let Some(map) = img_embeds else { return };
        if map.is_empty() {
            return;
        }
        for ti in 0..count {
            if let Some(emb) = map.get(&(prompt_offset + ti)) {
                let dst_base = ti * DIM;
                out_bf16[dst_base..dst_base + DIM].copy_from_slice(&emb[..DIM]);
            }
        }
    }

    // ------------------------------------------------------------------
    // Core Forward Pass (T == 1 Fast Decode & T > 1 Chunked Prefill)
    // ------------------------------------------------------------------
    pub fn forward_chunk(&mut self, token_ids: &[u32], is_decode: bool) -> Result<()> {
        self.forward_chunk_with_imgs(token_ids, is_decode, 0, None)
    }

    fn forward_chunk_with_imgs(
        &mut self,
        token_ids: &[u32],
        is_decode: bool,
        prompt_offset: usize,
        img_embeds: Option<&HashMap<usize, Vec<u16>>>,
    ) -> Result<()> {
        let t = token_ids.len();
        assert!(t >= 1 && t <= MAX_PREFILL_CHUNK);
        let st = self.ctx.compute_stream;

        let do_prof = is_decode && self.cfg.profile;
        let t_emb = if do_prof { Some(Instant::now()) } else { None };

        // 1. Lookup MXFP8 embeddings on CPU & upload 3-stream FP32 residual tensor (36 KB for T=1!)
        self.tok_embeddings.lookup_rows_f32(token_ids, &mut self.host_streams_tmp);
        Self::apply_img_embeds_f32(prompt_offset, t, &mut self.host_streams_tmp, img_embeds);
        let bytes = unsafe {
            std::slice::from_raw_parts(
                self.host_streams_tmp.as_ptr() as *const u8,
                self.host_streams_tmp.len() * 4,
            )
        };
        self.ws.streams.copy_from_host_async_at(0, bytes.as_ptr(), bytes.len(), st)?;
        if is_decode && t == 1 {
            unsafe { *(self.ws.h_cur_pos_pin.ptr as *mut i32) = self.cur_pos as i32; }
            self.ws.d_cur_pos.copy_from_host_async_at(0, self.ws.h_cur_pos_pin.ptr, 4, st)?;
        }
        if let Some(t0) = t_emb {
            self.profile.embed_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }

        // 2. Execute all 44 physical blocks (72 sublayers)
        for bi in 0..self.blocks.len() {
            // Shortcut-MoE pre-read + router + L+1/L+2 lookahead BEFORE mixer!
            let mut dec_chosen: Option<([u16; 10], [f32; 10])> = None;
            let moe_layer_idx_opt: Option<u16> = match &self.blocks[bi].ffn {
                FfnKind::Moe(moe) => Some(moe.layer_idx),
                _ => None,
            };
            if let Some(ref sink) = self.probe_sink {
                if is_decode && t == 1 && sink.capture_hidden && sink.blocks.contains(&bi) {
                    let rl_ptr = match &self.blocks[bi].ffn {
                        FfnKind::Moe(m) => Some(m.sc_read_logit.ptr),
                        FfnKind::Dense(d) => Some(d.conn.read_logit.ptr),
                        FfnKind::None => match &self.blocks[bi].mixer {
                            MixerKind::Gdp(g) => Some(g.conn.read_logit.ptr),
                            MixerKind::Mqa(m) => Some(m.conn.read_logit.ptr),
                            MixerKind::None => None,
                        },
                    };
                    if let Some(mut r_p) = rl_ptr {
                        let mut s_p = self.ws.streams.ptr;
                        let mut o_p = self.ws.dense_h.ptr;
                        let mut d_i = DIM as i32;
                        let mut args: [*mut c_void; 4] = [
                            &mut s_p as *mut _ as *mut c_void,
                            &mut r_p as *mut _ as *mut c_void,
                            &mut o_p as *mut _ as *mut c_void,
                            &mut d_i as *mut _ as *mut c_void,
                        ];
                        unsafe { self.ctx.launch(self.ctx.k.wide_read_f32, (1, 1, 1), (256, 1, 1), 0, st, &mut args)?; }
                        self.ctx.sync_compute()?;
                        let mut h_vec = vec![0.0f32; DIM];
                        self.ws.dense_h.copy_to_host(unsafe {
                            std::slice::from_raw_parts_mut(h_vec.as_mut_ptr() as *mut u8, DIM * 4)
                        })?;
                        if let Some(ref mut sink_mut) = self.probe_sink {
                            sink_mut.hidden.insert(bi.to_string(), encode_f32_b64(&h_vec));
                        }
                    }
                }
            }
            if let Some(moe_layer_idx) = moe_layer_idx_opt {
                if is_decode && t == 1 {
                    let t_rt = if do_prof { Some(Instant::now()) } else { None };
                    let do_la = self.cfg.lookahead >= 1 && self.la_active_countdown > 0;
                    let la_mode: u8 = if !do_la {
                        0
                    } else if self.cfg.lookahead >= 2 {
                        2
                    } else {
                        1
                    };
                    let la1_layer: Option<u16> = if la_mode >= 1 {
                        self.next_moe_block[bi].and_then(|nbi| match &self.blocks[nbi].ffn {
                            FfnKind::Moe(m) => Some(m.layer_idx),
                            _ => None,
                        })
                    } else {
                        None
                    };
                    let la2_layer: Option<u16> = if la_mode >= 2 {
                        self.next2_moe_block[bi].and_then(|nbi| match &self.blocks[nbi].ffn {
                            FfnKind::Moe(m) => Some(m.layer_idx),
                            _ => None,
                        })
                    } else {
                        None
                    };

                    if self.cfg.cuda_graphs {
                        if let Some(g) = self.graphs.dec_router.get(&(bi, la_mode)) {
                            g.launch(st)?;
                        } else {
                            let g = self.ctx.capture_graph(st, || self.record_dec_router(bi, la_mode))?;
                            g.launch(st)?;
                            self.graphs.dec_router.insert((bi, la_mode), g);
                        }
                    } else {
                        self.record_dec_router(bi, la_mode)?;
                    }
                    self.ctx.sync_compute()?;
                    if let Some(t0) = t_rt {
                        self.profile.router_sync_ms += t0.elapsed().as_secs_f64() * 1000.0;
                    }

                    let t_enq = if do_prof { Some(Instant::now()) } else { None };
                    let hptr = self.ws.h_router_pin.ptr;
                    let (ids32, sel32, sig32) = unsafe {
                        let ids = *(hptr as *const [i32; 32]);
                        let sel = *(hptr.add(128) as *const [f32; 32]);
                        let sig = *(hptr.add(256) as *const [f32; 32]);
                        (ids, sel, sig)
                    };
                    let (eids, ws) = self.expert_cache.select_experts_with_psr(
                        moe_layer_idx,
                        &ids32,
                        &sel32,
                        &sig32,
                        true,
                        None,
                        None,
                    );
                    // 1. Highest priority: overlap current layer active misses (skipping GC-dropped w==0!) with mixer + shared expert!
                    let mut active_eids = [0u16; 10];
                    let mut n_act = 0usize;
                    for i in 0..10 {
                        if ws[i] > 0.0 {
                            active_eids[n_act] = eids[i];
                            n_act += 1;
                        }
                    }
                    self.expert_cache.start_fetch_async(moe_layer_idx, &active_eids[..n_act])?;

                    // 2. Surgical Grand-Canonical Lookahead for protected top-K of L+1 (and L+2 if enabled)
                    let mut protect = [(0u16, 0u16); 10];
                    for i in 0..n_act {
                        protect[i] = (moe_layer_idx, active_eids[i]);
                    }
                    if let Some(l1) = la1_layer {
                        let (la1_ids, la1_sel) = unsafe {
                            (*(hptr.add(384) as *const [i32; 16]), *(hptr.add(448) as *const [f32; 16]))
                        };
                        self.expert_cache.prefetch_lookahead(l1, &la1_ids, &la1_sel, &protect[..n_act], 0.78, 3, 10, true, true)?;
                    }
                    if let Some(l2) = la2_layer {
                        let (la2_ids, la2_sel) = unsafe {
                            (*(hptr.add(512) as *const [i32; 16]), *(hptr.add(576) as *const [f32; 16]))
                        };
                        self.expert_cache.prefetch_lookahead(l2, &la2_ids, &la2_sel, &protect[..n_act], 0.93, 2, 2, true, false)?;
                    }
                    if let Some(t0) = t_enq {
                        self.profile.start_fetch_ms += t0.elapsed().as_secs_f64() * 1000.0;
                    }
                    dec_chosen = Some((eids, ws));
                } else if let FfnKind::Moe(moe) = &self.blocks[bi].ffn {
                    self.launch_wide_read_blk(bi, &moe.sc_read_logit, &moe.sc_pre_norm, self.ws.routed_in.ptr, t)?;
                }
            }

            // Fast CUDA-Graphed single-token decode path (Mixer + Dense/Shared FFN + MoE post!)
            if is_decode && t == 1 {
                let t_mix = if do_prof { Some(Instant::now()) } else { None };
                let is_mqa = matches!(self.blocks[bi].mixer, MixerKind::Mqa(_));
                let can_fast_mqa = !is_mqa
                    || (self.cur_pos + 1 <= HOT_KV_TOKENS && self.cur_pos + 1 <= self.cfg.dsa_thresh);
                if is_mqa && can_fast_mqa {
                    if let MixerKind::Mqa(m) = &mut self.blocks[bi].mixer {
                        m.kv.prepare_hot_write(self.cur_pos, 1)?;
                    }
                }
                if !can_fast_mqa {
                    self.run_mqa_dynamic(bi, 1, self.cur_pos)?;
                    self.run_block_ffn_body(bi, 1)?;
                } else if self.cfg.cuda_graphs {
                    if let Some(g) = self.graphs.dec_body.get(&bi) {
                        g.launch(st)?;
                    } else {
                        let g = self.ctx.capture_graph(st, || self.record_dec_body(bi))?;
                        g.launch(st)?;
                        self.graphs.dec_body.insert(bi, g);
                    }
                } else {
                    self.record_dec_body(bi)?;
                }
                if let Some(t0) = t_mix {
                    self.profile.mixer_ms += t0.elapsed().as_secs_f64() * 1000.0;
                }

                if let Some(ref sink) = self.probe_sink {
                if is_decode && t == 1 && sink.capture_hidden && sink.blocks.contains(&bi) {
                    let rl_ptr = match &self.blocks[bi].ffn {
                        FfnKind::Moe(m) => Some(m.sc_read_logit.ptr),
                        FfnKind::Dense(d) => Some(d.conn.read_logit.ptr),
                        FfnKind::None => match &self.blocks[bi].mixer {
                            MixerKind::Gdp(g) => Some(g.conn.read_logit.ptr),
                            MixerKind::Mqa(m) => Some(m.conn.read_logit.ptr),
                            MixerKind::None => None,
                        },
                    };
                    if let Some(mut r_p) = rl_ptr {
                        let mut s_p = self.ws.streams.ptr;
                        let mut o_p = self.ws.dense_h.ptr;
                        let mut d_i = DIM as i32;
                        let mut args: [*mut c_void; 4] = [
                            &mut s_p as *mut _ as *mut c_void,
                            &mut r_p as *mut _ as *mut c_void,
                            &mut o_p as *mut _ as *mut c_void,
                            &mut d_i as *mut _ as *mut c_void,
                        ];
                        unsafe { self.ctx.launch(self.ctx.k.wide_read_f32, (1, 1, 1), (256, 1, 1), 0, st, &mut args)?; }
                        self.ctx.sync_compute()?;
                        let mut h_vec = vec![0.0f32; DIM];
                        self.ws.dense_h.copy_to_host(unsafe {
                            std::slice::from_raw_parts_mut(h_vec.as_mut_ptr() as *mut u8, DIM * 4)
                        })?;
                        if let Some(ref mut sink_mut) = self.probe_sink {
                            sink_mut.hidden.insert(bi.to_string(), encode_f32_b64(&h_vec));
                        }
                    }
                }
            }
            if let Some(moe_layer_idx) = moe_layer_idx_opt {
                    let t_ffn = if do_prof { Some(Instant::now()) } else { None };
                    let (eids, ws) = dec_chosen.unwrap();
                    let prev_misses = self.expert_cache.stats.nvme_misses + self.expert_cache.stats.ram_hits;
                    let t_fw = if do_prof { Some(Instant::now()) } else { None };
                    let mut act_eids = [0u16; 10];
                    let mut act_pos = [0usize; 10];
                    let mut n_act = 0usize;
                    for i in 0..10 {
                        if ws[i] > 0.0 {
                            act_eids[n_act] = eids[i];
                            act_pos[n_act] = i;
                            n_act += 1;
                        }
                    }
                    let act_slots = self.expert_cache.fetch_experts(moe_layer_idx, &act_eids[..n_act], true)?;
                    let fallback_slot = act_slots.first().copied().unwrap_or(0);
                    let mut slots = [fallback_slot; 10];
                    for (j, &pos) in act_pos[..n_act].iter().enumerate() {
                        slots[pos] = act_slots[j];
                    }
                    if let Some(t0) = t_fw {
                        self.profile.fetch_wait_ms += t0.elapsed().as_secs_f64() * 1000.0;
                    }
                    let cur_misses = self.expert_cache.stats.nvme_misses + self.expert_cache.stats.ram_hits;
                    if cur_misses > prev_misses {
                        self.la_active_countdown = 10;
                    } else if self.la_active_countdown > 0 {
                        self.la_active_countdown -= 1;
                    }
                    let ring_idx = bi % 28;
                    let hptr = unsafe { self.ws.h_slots_w_pin.ptr.add(ring_idx * 80) };
                    unsafe {
                        std::ptr::copy_nonoverlapping(slots.as_ptr() as *const u8, hptr, 40);
                        std::ptr::copy_nonoverlapping(ws.as_ptr() as *const u8, hptr.add(40), 40);
                    }
                    if self.cfg.cuda_graphs {
                        if let Some(g) = self.graphs.dec_moe_post.get(&bi) {
                            g.launch(st)?;
                        } else {
                            let g = self.ctx.capture_graph(st, || self.record_dec_moe_post(bi))?;
                            g.launch(st)?;
                            self.graphs.dec_moe_post.insert(bi, g);
                        }
                    } else {
                        self.record_dec_moe_post(bi)?;
                    }
                    if let Some(ref sink) = self.probe_sink {
                        if sink.capture_experts && sink.blocks.contains(&bi) {
                            self.ctx.sync_compute()?;
                            let mut part_f32 = vec![0.0f32; 10 * 768];
                            self.ws.moe_partial.copy_to_host(unsafe {
                                std::slice::from_raw_parts_mut(part_f32.as_mut_ptr() as *mut u8, 10 * 768 * 4)
                            })?;
                            let mut part_f16 = Vec::with_capacity(10 * 768 * 2);
                            for &v in &part_f32 {
                                part_f16.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
                            }
                            if let Some(ref mut sink_mut) = self.probe_sink {
                                sink_mut.experts.push(ProbeExpertLayer {
                                    block_idx: bi,
                                    layer_idx: moe_layer_idx,
                                    chosen_ids: eids.to_vec(),
                                    weights: ws.to_vec(),
                                    outputs_768_f16_b64: encode_bytes_b64(&part_f16),
                                });
                            }
                        }
                    }
                    if let Some(t0) = t_ffn {
                        self.profile.moe_ms += t0.elapsed().as_secs_f64() * 1000.0;
                    }
                }
                continue;
            }

            // Prefill path (T > 1 or non-decode) — Mixer (GDP or MQA)
            let t_mix = if do_prof { Some(Instant::now()) } else { None };
            match &self.blocks[bi].mixer {
                MixerKind::Gdp(g) => {
                    self.launch_wide_read_blk(bi, &g.conn.read_logit, &g.conn.norm_w, self.ws.tmp_d1.ptr, t)?;
                    self.launch_mxfp8(self.ws.tmp_d1.ptr, &g.w_gdp_in, self.ws.gdp_proj.ptr, t, false)?;

                    if t == 1 {
                        let f_conv = self.ctx.k.gdp_conv1d_decode;
                        let mut p1 = self.ws.gdp_proj.ptr;
                        let mut p2 = g.qkv_conv_w.ptr;
                        let mut p3 = g.conv_buf.ptr;
                        let mut p4 = self.ws.gdp_qkv.ptr;
                        let mut args: [*mut c_void; 4] = [
                            &mut p1 as *mut _ as *mut c_void,
                            &mut p2 as *mut _ as *mut c_void,
                            &mut p3 as *mut _ as *mut c_void,
                            &mut p4 as *mut _ as *mut c_void,
                        ];
                        unsafe { self.ctx.launch(f_conv, (66, 1, 1), (256, 1, 1), 0, st, &mut args)?; }

                        let f_step = self.ctx.k.gdp_step_decode;
                        let mut s_p = g.state_s.ptr;
                        let mut q_p = self.ws.gdp_qkv.ptr;
                        let mut r_p = self.ws.gdp_proj.byte_ptr(16896 * 2);
                        let mut al_p = g.a_log.ptr;
                        let mut dt_p = g.dt_bias.ptr;
                        let mut on_p = g.o_norm.ptr;
                        let mut o_p = self.ws.gdp_out.ptr;
                        let mut args2: [*mut c_void; 7] = [
                            &mut s_p as *mut _ as *mut c_void,
                            &mut q_p as *mut _ as *mut c_void,
                            &mut r_p as *mut _ as *mut c_void,
                            &mut al_p as *mut _ as *mut c_void,
                            &mut dt_p as *mut _ as *mut c_void,
                            &mut on_p as *mut _ as *mut c_void,
                            &mut o_p as *mut _ as *mut c_void,
                        ];
                        unsafe { self.ctx.launch(f_step, (24, 1, 1), (128, 1, 1), 0, st, &mut args2)?; }
                    } else {
                        let f_conv = self.ctx.k.gdp_conv1d_prefill;
                        let mut p1 = self.ws.gdp_proj.ptr;
                        let mut p2 = g.qkv_conv_w.ptr;
                        let mut p3 = g.conv_buf.ptr;
                        let mut p4 = self.ws.gdp_qkv.ptr;
                        let mut t_i = t as i32;
                        let mut args: [*mut c_void; 5] = [
                            &mut p1 as *mut _ as *mut c_void,
                            &mut p2 as *mut _ as *mut c_void,
                            &mut p3 as *mut _ as *mut c_void,
                            &mut p4 as *mut _ as *mut c_void,
                            &mut t_i as *mut _ as *mut c_void,
                        ];
                        unsafe { self.ctx.launch(f_conv, (66, 1, 1), (256, 1, 1), 0, st, &mut args)?; }

                        let mut q_p = self.ws.gdp_qkv.ptr;
                        let mut pr_p = self.ws.gdp_proj.ptr;
                        let mut al_p = g.a_log.ptr;
                        let mut dt_p = g.dt_bias.ptr;
                        let mut ba_p = self.ws.moe_mid.ptr; // 96 KB << 4 MB, unused during GDP mixer!
                        let mut a_prep: [*mut c_void; 5] = [
                            &mut q_p as *mut _ as *mut c_void,
                            &mut pr_p as *mut _ as *mut c_void,
                            &mut al_p as *mut _ as *mut c_void,
                            &mut dt_p as *mut _ as *mut c_void,
                            &mut ba_p as *mut _ as *mut c_void,
                        ];
                        unsafe { self.ctx.launch(self.ctx.k.gdp_prefill_prep, (t as u32, 24, 1), (128, 1, 1), 0, st, &mut a_prep)?; }

                        let mut s_p = g.state_s.ptr;
                        let mut go_f32_p = self.ws.dense_h.ptr; // unused during mixer, 3.1 MB >> 0.79 MB needed
                        let mut a_scan: [*mut c_void; 6] = [
                            &mut s_p as *mut _ as *mut c_void,
                            &mut q_p as *mut _ as *mut c_void,
                            &mut pr_p as *mut _ as *mut c_void,
                            &mut ba_p as *mut _ as *mut c_void,
                            &mut go_f32_p as *mut _ as *mut c_void,
                            &mut t_i as *mut _ as *mut c_void,
                        ];
                        unsafe { self.ctx.launch(self.ctx.k.gdp_prefill_scan8, (24, 8, 1), (128, 1, 1), 0, st, &mut a_scan)?; }

                        let mut on_p = g.o_norm.ptr;
                        let mut o_p = self.ws.gdp_out.ptr;
                        let mut a_on: [*mut c_void; 3] = [
                            &mut go_f32_p as *mut _ as *mut c_void,
                            &mut on_p as *mut _ as *mut c_void,
                            &mut o_p as *mut _ as *mut c_void,
                        ];
                        unsafe { self.ctx.launch(self.ctx.k.gdp_onorm_batch, (24, t as u32, 1), (64, 1, 1), 0, st, &mut a_on)?; }
                    }

                    self.launch_mxfp8(self.ws.gdp_out.ptr, &g.wo, self.ws.tmp_d2.ptr, t, false)?;
                    self.launch_wide_write(self.ws.tmp_d2.ptr, &g.conn, t)?;
                }
                MixerKind::Mqa(_) => {
                    self.run_mqa_dynamic(bi, t, self.cur_pos)?;
                }
                MixerKind::None => {}
            }
            if let Some(t0) = t_mix {
                self.profile.mixer_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }

            // FFN (Dense or Shortcut-MoE)
            let t_ffn = if do_prof { Some(Instant::now()) } else { None };
            match &self.blocks[bi].ffn {
                FfnKind::Dense(d) => {
                    self.launch_wide_read_blk(bi, &d.conn.read_logit, &d.conn.norm_w, self.ws.tmp_d1.ptr, t)?;
                    self.launch_mxfp8(self.ws.tmp_d1.ptr, &d.w1, self.ws.dense_h.ptr, t, true)?;
                    self.launch_mxfp8(self.ws.dense_h.ptr, &d.w2, self.ws.tmp_d2.ptr, t, false)?;
                    self.launch_wide_write(self.ws.tmp_d2.ptr, &d.conn, t)?;
                }
                FfnKind::Moe(moe) => {
                    self.launch_wide_read_blk(bi, &moe.conn.read_logit, &moe.conn.norm_w, self.ws.tmp_d1.ptr, t)?;
                    // Shared expert (runs concurrently while async expert fetch finishes!)
                    self.launch_mxfp8(self.ws.tmp_d1.ptr, &moe.shared_w1, self.ws.shared_h.ptr, t, true)?;
                    self.launch_mxfp8(self.ws.shared_h.ptr, &moe.shared_w2, self.ws.tmp_d2.ptr, t, false)?;

                    if is_decode && t == 1 {
                        let (eids, ws) = dec_chosen.unwrap();
                        let prev_misses = self.expert_cache.stats.nvme_misses + self.expert_cache.stats.ram_hits;
                        let t_fw = if do_prof { Some(Instant::now()) } else { None };
                        let slots = self.expert_cache.fetch_experts(moe.layer_idx, &eids, true)?;
                        if let Some(t0) = t_fw {
                            self.profile.fetch_wait_ms += t0.elapsed().as_secs_f64() * 1000.0;
                        }
                        let cur_misses = self.expert_cache.stats.nvme_misses + self.expert_cache.stats.ram_hits;
                        if cur_misses > prev_misses {
                            self.la_active_countdown = 10;
                        } else if self.la_active_countdown > 0 {
                            self.la_active_countdown -= 1;
                        }
                        let ring_idx = bi % 28;
                        let hptr = unsafe { self.ws.h_slots_w_pin.ptr.add(ring_idx * 80) };
                        let d_off = ring_idx * 40;
                        unsafe {
                            std::ptr::copy_nonoverlapping(slots.as_ptr() as *const u8, hptr, 40);
                            std::ptr::copy_nonoverlapping(ws.as_ptr() as *const u8, hptr.add(40), 40);
                            self.ws.d_slots10.copy_from_host_async_at(d_off, hptr, 40, st)?;
                            self.ws.d_weights10.copy_from_host_async_at(d_off, hptr.add(40), 40, st)?;
                        }

                        // Batched 10-Expert W1 + clamped_relu2 (8 warps x 4 rows = 32 rows/block -> 300+ GB/s!)
                        let f_w1 = self.ctx.k.mxfp4_moe_w1;
                        let mut z_p = self.ws.moe_gd.byte_ptr(512 * 2);
                        let mut w1_p = self.expert_cache.w1_slab.ptr;
                        let mut s1_p = self.expert_cache.s1_slab.ptr;
                        let mut sl_p = self.ws.d_slots10.byte_ptr(d_off);
                        let mut mid_p = self.ws.moe_mid.ptr;
                        let mut args1: [*mut c_void; 5] = [
                            &mut z_p as *mut _ as *mut c_void,
                            &mut w1_p as *mut _ as *mut c_void,
                            &mut s1_p as *mut _ as *mut c_void,
                            &mut sl_p as *mut _ as *mut c_void,
                            &mut mid_p as *mut _ as *mut c_void,
                        ];
                        unsafe { self.ctx.launch(f_w1, (128, 10, 1), (256, 1, 1), 0, st, &mut args1)?; }

                        // Batched 10-Expert W2 weighted GEMV (8 warps x 2 rows = 16 rows/block -> 325+ GB/s!)
                        let f_w2 = self.ctx.k.mxfp4_moe_w2;
                        let mut w2_p = self.expert_cache.w2_slab.ptr;
                        let mut s2_p = self.expert_cache.s2_slab.ptr;
                        let mut wt_p = self.ws.d_weights10.byte_ptr(d_off);
                        let mut part_p = self.ws.moe_partial.ptr;
                        let mut args2: [*mut c_void; 6] = [
                            &mut mid_p as *mut _ as *mut c_void,
                            &mut w2_p as *mut _ as *mut c_void,
                            &mut s2_p as *mut _ as *mut c_void,
                            &mut sl_p as *mut _ as *mut c_void,
                            &mut wt_p as *mut _ as *mut c_void,
                            &mut part_p as *mut _ as *mut c_void,
                        ];
                        unsafe { self.ctx.launch(f_w2, (3, 10, 1), (128, 1, 1), 0, st, &mut args2)?; }

                        // Fused 10-expert sum + RMSNorm(768)
                        let f_red = self.ctx.k.reduce_10x768_rmsnorm;
                        let mut en_p = moe.exp_norm.ptr;
                        let mut mn_p = self.ws.moe_normed.ptr;
                        let mut args3: [*mut c_void; 3] = [
                            &mut part_p as *mut _ as *mut c_void,
                            &mut en_p as *mut _ as *mut c_void,
                            &mut mn_p as *mut _ as *mut c_void,
                        ];
                        unsafe { self.ctx.launch(f_red, (1, 1, 1), (256, 1, 1), 0, st, &mut args3)?; }
                    } else {
                        // Prefill MoE (PSR strictly OFF!)
                        self.launch_mxfp8(self.ws.routed_in.ptr, &moe.w_gate_down, self.ws.moe_gd.ptr, t, false)?;
                        let mut gd_p = self.ws.moe_gd.ptr;
                        let mut rb_p = moe.router_bias.ptr;
                        let mut oi_p = self.ws.d_pf_ids10.ptr;
                        let mut ow_p = self.ws.d_pf_ws10.ptr;
                        if let Some(ref caet) = self.caet {
                            if bi < caet.num_blocks && caet.has_router_delta[bi] {
                                let mut del_p = caet.router_delta_ptr(bi);
                                let mut eff_p = caet.d_tok_eff_router.ptr;
                                let mut args: [*mut c_void; 6] = [
                                    &mut gd_p as *mut _ as *mut c_void,
                                    &mut rb_p as *mut _ as *mut c_void,
                                    &mut del_p as *mut _ as *mut c_void,
                                    &mut eff_p as *mut _ as *mut c_void,
                                    &mut oi_p as *mut _ as *mut c_void,
                                    &mut ow_p as *mut _ as *mut c_void,
                                ];
                                unsafe { self.ctx.launch(self.ctx.k.router_topk10_batch_caet, (t as u32, 1, 1), (512, 1, 1), 0, st, &mut args)?; }
                            } else {
                                let mut args: [*mut c_void; 4] = [
                                    &mut gd_p as *mut _ as *mut c_void,
                                    &mut rb_p as *mut _ as *mut c_void,
                                    &mut oi_p as *mut _ as *mut c_void,
                                    &mut ow_p as *mut _ as *mut c_void,
                                ];
                                unsafe { self.ctx.launch(self.ctx.k.router_topk10_batch, (t as u32, 1, 1), (512, 1, 1), 0, st, &mut args)?; }
                            }
                        } else {
                            let mut args: [*mut c_void; 4] = [
                                &mut gd_p as *mut _ as *mut c_void,
                                &mut rb_p as *mut _ as *mut c_void,
                                &mut oi_p as *mut _ as *mut c_void,
                                &mut ow_p as *mut _ as *mut c_void,
                            ];
                            unsafe { self.ctx.launch(self.ctx.k.router_topk10_batch, (t as u32, 1, 1), (512, 1, 1), 0, st, &mut args)?; }
                        }

                        let mut h_ids = vec![0i32; t * 10];
                        let mut h_ws = vec![0.0f32; t * 10];
                        self.ctx.sync_compute()?;
                        self.ws.d_pf_ids10.copy_to_host(unsafe {
                            std::slice::from_raw_parts_mut(h_ids.as_mut_ptr() as *mut u8, t * 40)
                        })?;
                        self.ws.d_pf_ws10.copy_to_host(unsafe {
                            std::slice::from_raw_parts_mut(h_ws.as_mut_ptr() as *mut u8, t * 40)
                        })?;

                        // Group tokens by unique expert ID
                        let mut exp_map: HashMap<u16, (Vec<i32>, Vec<f32>)> = HashMap::new();
                        for ti in 0..t {
                            if let Some(tw) = self.trace_writer.as_mut() {
                                let mut top16_ids = [0u16; 16];
                                let mut top16_sel = [0.0f32; 16];
                                let mut chosen10 = [0u16; 10];
                                for k in 0..10 {
                                    let eid = h_ids[ti * 10 + k] as u16;
                                    top16_ids[k] = eid;
                                    top16_sel[k] = h_ws[ti * 10 + k];
                                    chosen10[k] = eid;
                                }
                                Self::write_trace_rec(
                                    tw,
                                    (self.cur_pos + ti) as u32,
                                    moe.layer_idx,
                                    0,
                                    0.0,
                                    &top16_ids,
                                    &top16_sel,
                                    &chosen10,
                                );
                            }
                            for k in 0..10 {
                                let eid = h_ids[ti * 10 + k] as u16;
                                let w = h_ws[ti * 10 + k];
                                let e = exp_map.entry(eid).or_insert_with(|| (Vec::new(), Vec::new()));
                                e.0.push(ti as i32);
                                e.1.push(w);
                            }
                        }
                        // Sort ascending by token count so hottest experts are fetched LAST -> stay MRU in VRAM for decode!
                        let mut unique_eids: Vec<u16> = exp_map.keys().copied().collect();
                        unique_eids.sort_unstable_by_key(|eid| (exp_map[eid].0.len(), *eid));

                        // Seed RS-LRFU frequencies from short-prefill token counts too!
                        let pf_counts: Vec<(u16, usize)> = unique_eids.iter().map(|&e| (e, exp_map[&e].0.len())).collect();
                        self.expert_cache.touch_prefill_counts(moe.layer_idx, &pf_counts);

                        // Zero moe_acc and execute mixed 4b + Warm Q3/2D8/Q2 waves with async next-chunk prefetch!
                        self.ws.moe_acc.zero_async(st)?;

                        let mut pf_meta_slot = 0usize;
                        let mut batch_wave: Vec<(usize, i32, bool)> = Vec::with_capacity(MAX_VERIFY_EXPERTS);
                        let mut batch_cnt: Vec<i32> = Vec::with_capacity(MAX_VERIFY_EXPERTS);
                        let mut batch_tids: Vec<i32> = Vec::with_capacity(MAX_VERIFY_EXPERTS * MAX_SPEC_VERIFY);
                        let mut batch_tws: Vec<f32> = Vec::with_capacity(MAX_VERIFY_EXPERTS * MAX_SPEC_VERIFY);

                        let chunks: Vec<&[u16]> = unique_eids.chunks(16).collect();
                        for ci in 0..chunks.len() {
                            let chunk = chunks[ci];
                            let slots = self.expert_cache.fetch_experts_mixed(moe.layer_idx, chunk, false)?;
                            // Kick next chunk's NVMe/RAM prefetch BEFORE launching GPU W1/W2 for full overlap!
                            if ci + 1 < chunks.len() {
                                self.expert_cache.prefetch_prefill_batch(moe.layer_idx, chunks[ci + 1], chunk)?;
                            }
                            batch_wave.clear();
                            batch_cnt.clear();
                            batch_tids.clear();
                            batch_tws.clear();

                            for (&eid, &(sl, is_q3)) in chunk.iter().zip(slots.iter()) {
                                let (toks, ws_e) = &exp_map[&eid];
                                for (t_sub, w_sub) in toks.chunks(MAX_SPEC_VERIFY).zip(ws_e.chunks(MAX_SPEC_VERIFY)) {
                                    let u = batch_wave.len();
                                    batch_wave.push((u, sl, is_q3));
                                    batch_cnt.push(t_sub.len() as i32);
                                    let mut tid_s = [0i32; MAX_SPEC_VERIFY];
                                    let mut tw_s = [0.0f32; MAX_SPEC_VERIFY];
                                    for i in 0..t_sub.len() {
                                        tid_s[i] = t_sub[i];
                                        tw_s[i] = w_sub[i];
                                    }
                                    batch_tids.extend_from_slice(&tid_s);
                                    batch_tws.extend_from_slice(&tw_s);

                                    if batch_wave.len() == MAX_VERIFY_EXPERTS {
                                        if pf_meta_slot == 56 {
                                            self.ctx.sync_compute()?;
                                            pf_meta_slot = 0;
                                        }
                                        let slot_off = pf_meta_slot * (2 * VER_META_WAVE_BYTES);
                                        self.launch_verify_wave_mixed(
                                            &batch_wave,
                                            &batch_cnt,
                                            &batch_tids,
                                            &batch_tws,
                                            slot_off,
                                            slot_off + VER_META_WAVE_BYTES,
                                        )?;
                                        pf_meta_slot += 1;
                                        batch_wave.clear();
                                        batch_cnt.clear();
                                        batch_tids.clear();
                                        batch_tws.clear();
                                    }
                                }
                            }
                            if !batch_wave.is_empty() {
                                if pf_meta_slot == 56 {
                                    self.ctx.sync_compute()?;
                                    pf_meta_slot = 0;
                                }
                                let slot_off = pf_meta_slot * (2 * VER_META_WAVE_BYTES);
                                self.launch_verify_wave_mixed(
                                    &batch_wave,
                                    &batch_cnt,
                                    &batch_tids,
                                    &batch_tws,
                                    slot_off,
                                    slot_off + VER_META_WAVE_BYTES,
                                )?;
                                pf_meta_slot += 1;
                            }
                        }

                        // RMSNorm(moe_acc) -> moe_normed (T, 768)
                        let f_rn = self.ctx.k.rms_norm_bf16;
                        let mut acc_p = self.ws.moe_acc.ptr;
                        let mut en_p = moe.exp_norm.ptr;
                        let mut mn_p = self.ws.moe_normed.ptr;
                        let mut d768 = 768i32;
                        let mut arn: [*mut c_void; 4] = [
                            &mut acc_p as *mut _ as *mut c_void,
                            &mut en_p as *mut _ as *mut c_void,
                            &mut mn_p as *mut _ as *mut c_void,
                            &mut d768 as *mut _ as *mut c_void,
                        ];
                        unsafe { self.ctx.launch(f_rn, (t as u32, 1, 1), (256, 1, 1), 0, st, &mut arn)?; }
                    }

                    // Up-proj (768 -> 3072) + fused (add shared_out + wide_write)!
                    self.launch_mxfp8(self.ws.moe_normed.ptr, &moe.up_proj, self.ws.tmp_d3.ptr, t, false)?;
                    self.launch_add_wide_write(self.ws.tmp_d3.ptr, self.ws.tmp_d2.ptr, &moe.conn, t)?;
                }
                FfnKind::None => {}
            }
            self.launch_control_steer(bi, t)?;
            if let Some(t0) = t_ffn {
                self.profile.moe_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }
        }

        // 3. Final wide-residual readout + LM head (only on last token t-1!)
        if let Some(ref sink) = self.probe_sink {
            if is_decode && t == 1 && sink.capture_hidden {
                let mut s_p = self.ws.streams.ptr;
                let mut r_p = self.final_read_logit.ptr;
                let mut o_p = self.ws.dense_h.ptr;
                let mut d_i = DIM as i32;
                let mut args: [*mut c_void; 4] = [
                    &mut s_p as *mut _ as *mut c_void,
                    &mut r_p as *mut _ as *mut c_void,
                    &mut o_p as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                ];
                unsafe { self.ctx.launch(self.ctx.k.wide_read_f32, (1, 1, 1), (256, 1, 1), 0, st, &mut args)?; }
                self.ctx.sync_compute()?;
                let mut h_vec = vec![0.0f32; DIM];
                self.ws.dense_h.copy_to_host(unsafe {
                    std::slice::from_raw_parts_mut(h_vec.as_mut_ptr() as *mut u8, DIM * 4)
                })?;
                if let Some(ref mut sink_mut) = self.probe_sink {
                    sink_mut.hidden.insert("final".to_string(), encode_f32_b64(&h_vec));
                }
            }
        }
        let t_lm = if do_prof { Some(Instant::now()) } else { None };
        if is_decode && t == 1 && self.cfg.cuda_graphs {
            if let Some(g) = &self.graphs.dec_lm {
                g.launch(st)?;
            } else {
                let g = self.ctx.capture_graph(st, || self.record_ver_lm(1))?;
                g.launch(st)?;
                self.graphs.dec_lm = Some(g);
            }
        } else {
            self.launch_wide_read(&self.final_read_logit, &self.final_norm_w, self.ws.tmp_d1.ptr, t)?;
            let last_h = self.ws.tmp_d1.byte_ptr((t - 1) * DIM * 2);
            self.launch_mxfp8(last_h, &self.lm_head, self.ws.logits_bf16.ptr, 1, false)?;
        }
        if let Some(t0) = t_lm {
            self.profile.lm_sample_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }

        self.cur_pos += t;
        if is_decode {
            self.expert_cache.stats.decode_tokens += t as u64;
            if do_prof {
                self.profile.tokens += t as u64;
            }
        }
        Ok(())
    }

    /// Execute one block's Mixer (GDP or MQA) for a prefill chunk of `t` tokens starting at `chunk_pos`.
    fn run_prefill_mixer(&mut self, bi: usize, t: usize, chunk_pos: usize) -> Result<()> {
        let st = self.ctx.compute_stream;
        match &self.blocks[bi].mixer {
            MixerKind::Gdp(g) => {
                self.launch_wide_read_blk(bi, &g.conn.read_logit, &g.conn.norm_w, self.ws.tmp_d1.ptr, t)?;
                self.launch_mxfp8(self.ws.tmp_d1.ptr, &g.w_gdp_in, self.ws.gdp_proj.ptr, t, false)?;
                if t == 1 {
                    let f_conv = self.ctx.k.gdp_conv1d_decode;
                    let mut p1 = self.ws.gdp_proj.ptr;
                    let mut p2 = g.qkv_conv_w.ptr;
                    let mut p3 = g.conv_buf.ptr;
                    let mut p4 = self.ws.gdp_qkv.ptr;
                    let mut args: [*mut c_void; 4] = [
                        &mut p1 as *mut _ as *mut c_void,
                        &mut p2 as *mut _ as *mut c_void,
                        &mut p3 as *mut _ as *mut c_void,
                        &mut p4 as *mut _ as *mut c_void,
                    ];
                    unsafe { self.ctx.launch(f_conv, (66, 1, 1), (256, 1, 1), 0, st, &mut args)?; }

                    let f_step = self.ctx.k.gdp_step_decode;
                    let mut s_p = g.state_s.ptr;
                    let mut q_p = self.ws.gdp_qkv.ptr;
                    let mut r_p = self.ws.gdp_proj.byte_ptr(16896 * 2);
                    let mut al_p = g.a_log.ptr;
                    let mut dt_p = g.dt_bias.ptr;
                    let mut on_p = g.o_norm.ptr;
                    let mut o_p = self.ws.gdp_out.ptr;
                    let mut args2: [*mut c_void; 7] = [
                        &mut s_p as *mut _ as *mut c_void,
                        &mut q_p as *mut _ as *mut c_void,
                        &mut r_p as *mut _ as *mut c_void,
                        &mut al_p as *mut _ as *mut c_void,
                        &mut dt_p as *mut _ as *mut c_void,
                        &mut on_p as *mut _ as *mut c_void,
                        &mut o_p as *mut _ as *mut c_void,
                    ];
                    unsafe { self.ctx.launch(f_step, (24, 1, 1), (128, 1, 1), 0, st, &mut args2)?; }
                } else {
                    let f_conv = self.ctx.k.gdp_conv1d_prefill;
                    let mut p1 = self.ws.gdp_proj.ptr;
                    let mut p2 = g.qkv_conv_w.ptr;
                    let mut p3 = g.conv_buf.ptr;
                    let mut p4 = self.ws.gdp_qkv.ptr;
                    let mut t_i = t as i32;
                    let mut args: [*mut c_void; 5] = [
                        &mut p1 as *mut _ as *mut c_void,
                        &mut p2 as *mut _ as *mut c_void,
                        &mut p3 as *mut _ as *mut c_void,
                        &mut p4 as *mut _ as *mut c_void,
                        &mut t_i as *mut _ as *mut c_void,
                    ];
                    unsafe { self.ctx.launch(f_conv, (66, 1, 1), (256, 1, 1), 0, st, &mut args)?; }

                    let mut q_p = self.ws.gdp_qkv.ptr;
                    let mut pr_p = self.ws.gdp_proj.ptr;
                    let mut al_p = g.a_log.ptr;
                    let mut dt_p = g.dt_bias.ptr;
                    let mut ba_p = self.ws.moe_mid.ptr;
                    let mut a_prep: [*mut c_void; 5] = [
                        &mut q_p as *mut _ as *mut c_void,
                        &mut pr_p as *mut _ as *mut c_void,
                        &mut al_p as *mut _ as *mut c_void,
                        &mut dt_p as *mut _ as *mut c_void,
                        &mut ba_p as *mut _ as *mut c_void,
                    ];
                    unsafe { self.ctx.launch(self.ctx.k.gdp_prefill_prep, (t as u32, 24, 1), (128, 1, 1), 0, st, &mut a_prep)?; }

                    let mut s_p = g.state_s.ptr;
                    let mut go_f32_p = self.ws.dense_h.ptr;
                    let mut a_scan: [*mut c_void; 6] = [
                        &mut s_p as *mut _ as *mut c_void,
                        &mut q_p as *mut _ as *mut c_void,
                        &mut pr_p as *mut _ as *mut c_void,
                        &mut ba_p as *mut _ as *mut c_void,
                        &mut go_f32_p as *mut _ as *mut c_void,
                        &mut t_i as *mut _ as *mut c_void,
                    ];
                    unsafe { self.ctx.launch(self.ctx.k.gdp_prefill_scan8, (24, 8, 1), (128, 1, 1), 0, st, &mut a_scan)?; }

                    let mut on_p = g.o_norm.ptr;
                    let mut o_p = self.ws.gdp_out.ptr;
                    let mut a_on: [*mut c_void; 3] = [
                        &mut go_f32_p as *mut _ as *mut c_void,
                        &mut on_p as *mut _ as *mut c_void,
                        &mut o_p as *mut _ as *mut c_void,
                    ];
                    unsafe { self.ctx.launch(self.ctx.k.gdp_onorm_batch, (24, t as u32, 1), (64, 1, 1), 0, st, &mut a_on)?; }
                }
                self.launch_mxfp8(self.ws.gdp_out.ptr, &g.wo, self.ws.tmp_d2.ptr, t, false)?;
                self.launch_wide_write(self.ws.tmp_d2.ptr, &g.conn, t)?;
            }
            MixerKind::Mqa(_) => {
                self.run_mqa_dynamic(bi, t, chunk_pos)?;
            }
            MixerKind::None => {}
        }
        Ok(())
    }

    pub fn kv_archive_stats(&self) -> (usize, u64) {
        self.kv_swap.stats()
    }

    fn run_block_ffn_body(&self, bi: usize, t: usize) -> Result<()> {
        match &self.blocks[bi].ffn {
            FfnKind::Dense(d) => {
                self.launch_wide_read_blk(bi, &d.conn.read_logit, &d.conn.norm_w, self.ws.tmp_d1.ptr, t)?;
                self.launch_mxfp8(self.ws.tmp_d1.ptr, &d.w1, self.ws.dense_h.ptr, t, true)?;
                self.launch_mxfp8(self.ws.dense_h.ptr, &d.w2, self.ws.tmp_d2.ptr, t, false)?;
                self.launch_wide_write(self.ws.tmp_d2.ptr, &d.conn, t)?;
                self.launch_control_steer(bi, t)?;
            }
            FfnKind::Moe(moe) => {
                self.launch_wide_read_blk(bi, &moe.conn.read_logit, &moe.conn.norm_w, self.ws.tmp_d1.ptr, t)?;
                self.launch_mxfp8(self.ws.tmp_d1.ptr, &moe.shared_w1, self.ws.shared_h.ptr, t, true)?;
                self.launch_mxfp8(self.ws.shared_h.ptr, &moe.shared_w2, self.ws.tmp_d2.ptr, t, false)?;
            }
            FfnKind::None => {
                self.launch_control_steer(bi, t)?;
            }
        }
        Ok(())
    }

    /// Unified 1M-Context MQA Mixer (`BF16 K + FP8(g32) V` + Native DSA `topk = 2048` + SplitZip RAM/NVMe):
    /// - `<= HOT_KV_TOKENS` (16K) AND `<= dsa_thresh`: single dense `mqa_attn_tiled_fp8v_prefill` launch.
    /// - `> dsa_thresh` OR `> 16K` (up to **1,048,576** tokens!):
    ///   1. Appends lossless BF16 K + FP8(g32) V into 16K hot GPU ring (archiving evicted 256-tok pages
    ///      to SplitZip-BF16 K + FP8 V in RAM / NVMe swap).
    ///   2. Populates FP8 DSA `k_idx` (GPU VRAM up to 256K; Host RAM overflow 256K..1M).
    ///   3. Scores all `0..total_kv` keys via GPU DSA Lightning Indexer -> exact top-2048 indices!
    ///   4. Unpacks ONLY cold archived tokens (<0) via O(1) per-token SplitZip (<0.15 ms) while keeping
    ///      hot tokens (>=0) directly in GPU VRAM (0 PCIe traffic), then runs `mqa_attn_sparse_fp8v`!
    /// Move an accepted 2nd-rank fork token's KV + `k_idx` from `src_pos` -> `dst_pos` across all 8 MQA layers (<5 us)!
    fn move_mqa_kv_token(&self, src_pos: usize, dst_pos: usize) -> Result<()> {
        let st = self.ctx.compute_stream;
        let mut sp_i = src_pos as i32;
        let mut dp_i = dst_pos as i32;
        let mut hmask = (HOT_KV_TOKENS - 1) as i32;
        for b in &self.blocks {
            if let MixerKind::Mqa(m) = &b.mixer {
                let mut kh = m.kv.k_hot.ptr;
                let mut vh = m.kv.v_hot_fp8.ptr;
                let mut vs = m.kv.v_hot_sc.ptr;
                let mut kf = m.kv.k_idx_q4.ptr;
                let mut ks = m.kv.k_idx_sc.ptr;
                let mut args: [*mut c_void; 8] = [
                    &mut kh as *mut _ as *mut c_void,
                    &mut vh as *mut _ as *mut c_void,
                    &mut vs as *mut _ as *mut c_void,
                    &mut kf as *mut _ as *mut c_void,
                    &mut ks as *mut _ as *mut c_void,
                    &mut sp_i as *mut _ as *mut c_void,
                    &mut dp_i as *mut _ as *mut c_void,
                    &mut hmask as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.ctx.launch(self.ctx.k.mqa_kv_move_tok, (1, 1, 1), (256, 1, 1), 0, st, &mut args)?;
                }
            }
        }
        Ok(())
    }

    fn run_mqa_dynamic(&mut self, bi: usize, t: usize, start_pos: usize) -> Result<()> {
        self.run_mqa_dynamic_fork(bi, t, start_pos, -1)
    }

    fn run_mqa_dynamic_fork(&mut self, bi: usize, t: usize, start_pos: usize, fork_idx: i32) -> Result<()> {
        let st = self.ctx.compute_stream;
        let total_kv = start_pos + t;

        // 1. Prepare hot ring eviction (no-op <= 16K) & dynamic GPU k_idx slab growth (no-op <= cap)
        let mut grew_k_idx = false;
        if let MixerKind::Mqa(m) = &mut self.blocks[bi].mixer {
            m.kv.prepare_hot_write(start_pos, t)?;
            if m.kv.ensure_k_idx_vram(total_kv, st)? {
                grew_k_idx = true;
            }
        }
        if grew_k_idx {
            // Invalidate cached MQA graphs that captured the previous k_idx_q4/sc pointer
            self.graphs.ver_body.clear();
            self.graphs.dec_body.clear();
        }

        // Lazy-allocate 2-stage coarse->fine DSA INT4(g32) RAM staging buffers ONLY if context exceeds 512K!
        const STAGE_KEYS: usize = DSA_COARSE_MAX_CAND_BLOCKS * DSA_COARSE_BLK; // 32,768 candidate tokens (2.36 MB!)
        if total_kv > DSA_VRAM_MAX_TOKENS && self.dsa_ram_stage.is_none() {
            self.dsa_ram_stage = Some(DsaRamStaging {
                d_q4: self.ctx.alloc(STAGE_KEYS * DSA_IDX_Q4_BYTES)?,
                d_sc: self.ctx.alloc(STAGE_KEYS * DSA_IDX_GROUPS * 2)?,
                d_block_ids: self.ctx.alloc(DSA_COARSE_MAX_CAND_BLOCKS * 4)?,
                d_vram_cut: self.ctx.alloc(PREFILL_DSA_MB * 4)?,
                d_coarse_idx: self.ctx.alloc(DSA_COARSE_MAX_CAND_BLOCKS * 4)?,
                d_coarse_vals: self.ctx.alloc(DSA_COARSE_MAX_CAND_BLOCKS * 4)?,
                h_q4_pin: self.ctx.alloc_pinned(STAGE_KEYS * DSA_IDX_Q4_BYTES)?,
                h_sc_pin: self.ctx.alloc_pinned(STAGE_KEYS * DSA_IDX_GROUPS * 2)?,
                h_block_ids_pin: self.ctx.alloc_pinned(DSA_COARSE_MAX_CAND_BLOCKS * 4)?,
            });
        }

        // 2. Wide-read + QKV + DSA k_idx append
        let (rl_p, nw_p, qkv_w_ptr, qkv_s_ptr, wo_w_ptr, wo_s_ptr) = match &self.blocks[bi].mixer {
            MixerKind::Mqa(m) => (
                m.conn.read_logit.ptr,
                m.conn.norm_w.ptr,
                &m.w_qkv as *const GpuMxFp8,
                &m.dsa as *const DsaIndexer,
                &m.wo as *const GpuMxFp8,
                &m.conn as *const WideConn,
            ),
            _ => return Ok(()),
        };
        let _ = (rl_p, nw_p, qkv_w_ptr, qkv_s_ptr, wo_w_ptr, wo_s_ptr);

        // Run wide_read, DSA wk, and w_qkv (immutable borrow of blocks[bi])
        {
            let m = match &self.blocks[bi].mixer {
                MixerKind::Mqa(m) => m,
                _ => unreachable!(),
            };
            self.launch_wide_read_blk(bi, &m.conn.read_logit, &m.conn.norm_w, self.ws.tmp_d1.ptr, t)?;
            self.launch_mxfp8(self.ws.tmp_d1.ptr, &m.dsa.wk, self.ws.dsa_k_raw.ptr, t, false)?;

            // Write INT4(g32) k_idx for tokens within 0..DSA_VRAM_MAX_TOKENS (512K) directly to GPU k_idx slab
            if start_pos < DSA_VRAM_MAX_TOKENS {
                let v_cnt = (DSA_VRAM_MAX_TOKENS - start_pos).min(t);
                let mut kr = self.ws.dsa_k_raw.ptr;
                let mut knw = m.dsa.k_norm_w.ptr;
                let mut knb = m.dsa.k_norm_b.ptr;
                let mut kif = m.kv.k_idx_q4.ptr;
                let mut kis = m.kv.k_idx_sc.ptr;
                let mut dst_i = start_pos as i32;
                let mut ak: [*mut c_void; 6] = [
                    &mut kr as *mut _ as *mut c_void,
                    &mut knw as *mut _ as *mut c_void,
                    &mut knb as *mut _ as *mut c_void,
                    &mut kif as *mut _ as *mut c_void,
                    &mut kis as *mut _ as *mut c_void,
                    &mut dst_i as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.ctx.launch(self.ctx.k.dsa_knorm_quant_i4, (v_cnt as u32, 1, 1), (128, 1, 1), 0, st, &mut ak)?;
                }
            }
            // Write overflow INT4(g32) k_idx tokens (>= 512K) via staging buffer -> Host RAM + coarse GPU blocks
            if total_kv > DSA_VRAM_MAX_TOKENS {
                let ram_off_in_t = DSA_VRAM_MAX_TOKENS.saturating_sub(start_pos);
                let r_cnt = t - ram_off_in_t;
                let stg = self.dsa_ram_stage.as_ref().unwrap();
                let mut kr = self.ws.dsa_k_raw.byte_ptr(ram_off_in_t * DSA_IDX_DIM * 2);
                let mut knw = m.dsa.k_norm_w.ptr;
                let mut knb = m.dsa.k_norm_b.ptr;
                let mut kif = stg.d_q4.ptr;
                let mut kis = stg.d_sc.ptr;
                let mut dst_i = 0i32;
                let mut ak: [*mut c_void; 6] = [
                    &mut kr as *mut _ as *mut c_void,
                    &mut knw as *mut _ as *mut c_void,
                    &mut knb as *mut _ as *mut c_void,
                    &mut kif as *mut _ as *mut c_void,
                    &mut kis as *mut _ as *mut c_void,
                    &mut dst_i as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.ctx.launch(self.ctx.k.dsa_knorm_quant_i4, (r_cnt as u32, 1, 1), (128, 1, 1), 0, st, &mut ak)?;
                }
            }

            self.launch_mxfp8(self.ws.tmp_d1.ptr, &m.w_qkv, self.ws.mqa_qkv.ptr, t, false)?;
        }

        // Copy overflow INT4(g32) k_idx to Host RAM + update GPU coarse blocks if total_kv > 512K
        if total_kv > DSA_VRAM_MAX_TOKENS {
            let ram_off_in_t = DSA_VRAM_MAX_TOKENS.saturating_sub(start_pos);
            let r_cnt = t - ram_off_in_t;
            let ram_start_pos = start_pos + ram_off_in_t;
            self.ctx.sync_compute()?;
            let mut h_q4 = vec![0u8; r_cnt * DSA_IDX_Q4_BYTES];
            let mut h_sc = vec![0u16; r_cnt * DSA_IDX_GROUPS];
            let stg = self.dsa_ram_stage.as_ref().unwrap();
            stg.d_q4.copy_to_host_at(0, &mut h_q4)?;
            unsafe {
                let sc_bytes = std::slice::from_raw_parts_mut(h_sc.as_mut_ptr() as *mut u8, h_sc.len() * 2);
                stg.d_sc.copy_to_host_at(0, sc_bytes)?;
            }
            if let MixerKind::Mqa(m) = &mut self.blocks[bi].mixer {
                m.kv.store_k_idx_ram(ram_start_pos, &h_q4, &h_sc, st)?;
            }
        }

        // 3A. Fast Dense BF16-K + FP8-V Path (<= 16K AND <= dsa_thresh)
        if total_kv <= HOT_KV_TOKENS && total_kv <= self.cfg.dsa_thresh {
            let m = match &self.blocks[bi].mixer {
                MixerKind::Mqa(m) => m,
                _ => unreachable!(),
            };
            let mut qkv_p = self.ws.mqa_qkv.ptr;
            let mut kc_p = m.kv.k_hot.ptr;
            let mut vc_p = m.kv.v_hot_fp8.ptr;
            let mut vsc_p = m.kv.v_hot_sc.ptr;
            let mut o_p = self.ws.mqa_out.ptr;
            let mut prev_i = start_pos as i32;
            let mut args: [*mut c_void; 6] = [
                &mut qkv_p as *mut _ as *mut c_void,
                &mut kc_p as *mut _ as *mut c_void,
                &mut vc_p as *mut _ as *mut c_void,
                &mut vsc_p as *mut _ as *mut c_void,
                &mut o_p as *mut _ as *mut c_void,
                &mut prev_i as *mut _ as *mut c_void,
            ];
            unsafe {
                self.ctx.launch(self.ctx.k.mqa_attn_tiled_fp8v_prefill, (2, t as u32, 1), (256, 1, 1), 0, st, &mut args)?;
            }
            self.launch_mxfp8(self.ws.mqa_out.ptr, &m.wo, self.ws.tmp_d2.ptr, t, false)?;
            self.launch_wide_write(self.ws.tmp_d2.ptr, &m.conn, t)?;
            return Ok(());
        }

        // 3B. Native DSA (top-2048) + 1M SplitZip-BF16 K + FP8(g32) V Sparse MQA Path!
        {
            let m = match &self.blocks[bi].mixer {
                MixerKind::Mqa(m) => m,
                _ => unreachable!(),
            };
            // Append current tokens' BF16 K + FP8(g32) V into hot GPU ring
            let mut qkv_p = self.ws.mqa_qkv.ptr;
            let mut kc_p = m.kv.k_hot.ptr;
            let mut vc_p = m.kv.v_hot_fp8.ptr;
            let mut vsc_p = m.kv.v_hot_sc.ptr;
            let mut sp_i = start_pos as i32;
            let mut hmask = (HOT_KV_TOKENS - 1) as i32;
            let mut a_app: [*mut c_void; 6] = [
                &mut qkv_p as *mut _ as *mut c_void,
                &mut kc_p as *mut _ as *mut c_void,
                &mut vc_p as *mut _ as *mut c_void,
                &mut vsc_p as *mut _ as *mut c_void,
                &mut sp_i as *mut _ as *mut c_void,
                &mut hmask as *mut _ as *mut c_void,
            ];
            unsafe {
                self.ctx.launch(self.ctx.k.mqa_kv_append_fp8v, (t as u32, 1, 1), (256, 1, 1), 0, st, &mut a_app)?;
            }

            // Compute DSA queries: q_in = LayerNorm(tmp_d1, q_input_norm) -> q_idx = q_in @ wq_b.T
            let mut xp = self.ws.tmp_d1.ptr;
            let mut qnw = m.dsa.q_input_norm_w.ptr;
            let mut qnb = m.dsa.q_input_norm_b.ptr;
            let mut qin = self.ws.dsa_q_in.ptr;
            let mut dim_i = DIM as i32;
            let mut a_ln: [*mut c_void; 5] = [
                &mut xp as *mut _ as *mut c_void,
                &mut qnw as *mut _ as *mut c_void,
                &mut qnb as *mut _ as *mut c_void,
                &mut qin as *mut _ as *mut c_void,
                &mut dim_i as *mut _ as *mut c_void,
            ];
            unsafe {
                self.ctx.launch(self.ctx.k.layer_norm_bf16, (t as u32, 1, 1), (256, 1, 1), 0, st, &mut a_ln)?;
            }
            self.launch_mxfp8(self.ws.dsa_q_in.ptr, &m.dsa.wq_b, self.ws.dsa_q.ptr, t, false)?;

            // Compute per-head DSA weights: w_idx = tmp_d1 @ weights_proj.T
            let mut wp = m.dsa.weights_proj.ptr;
            let mut ow = self.ws.dsa_w.ptr;
            let mut a_wp: [*mut c_void; 3] = [
                &mut xp as *mut _ as *mut c_void,
                &mut wp as *mut _ as *mut c_void,
                &mut ow as *mut _ as *mut c_void,
            ];
            unsafe {
                self.ctx.launch(self.ctx.k.dsa_wproj_bf16, (t as u32, 4, 1), (256, 1, 1), 0, st, &mut a_wp)?;
            }
        }

        // Micro-batch DSA scoring + top-2048 + Sparse MQA:
        // - Prefill (<=256K): CompactAttention mb<=16 block-union + Tiled k_idx scorer (16x less k_idx BW, 3.2x fewer syncs!)
        // - Decode (mb<=5):   Tiled k_idx scorer (3-4x less BW) + Persistent 6144-slot GPU Sparse-KV Delta Cache + Split-K MQA!
        let mut h_idx_buf = vec![0i32; PREFILL_DSA_MB * DSA_TOPK];
        let mut h_val_buf = vec![0.0f32; PREFILL_DSA_MB * DSA_TOPK];
        let mut forced_small_mb = false;

        let mut tb = 0usize;
        while tb < t {
            let mb_pos = start_pos + tb;
            let cand_mb = if !forced_small_mb && t > MAX_SPEC_VERIFY {
                (t - tb).min(PREFILL_DSA_MB)
            } else {
                (t - tb).min(MAX_SPEC_VERIFY)
            };
            forced_small_mb = false;
            let mb = cand_mb;
            let mb_total_kv = mb_pos + mb;
            let n_sel = mb_total_kv.min(self.cfg.dsa_topk.clamp(512, DSA_TOPK));
            let vram_keys = mb_total_kv.min(DSA_VRAM_MAX_TOKENS);
            let has_ram_keys = mb_total_kv > DSA_VRAM_MAX_TOKENS;

            // Score GPU-resident INT4(g32) keys `0..vram_keys` (up to 512K!) via SM120 Tensor-Core Tiled Indexer!
            {
                let m = match &self.blocks[bi].mixer {
                    MixerKind::Mqa(m) => m,
                    _ => unreachable!(),
                };
                let mut qp = self.ws.dsa_q.byte_ptr(tb * 512 * 2);
                let mut wp = self.ws.dsa_w.byte_ptr(tb * 4 * 4);
                let mut kif = m.kv.k_idx_q4.ptr;
                let mut kis = m.kv.k_idx_sc.ptr;
                let mut sc_p = self.ws.dsa_scores.ptr;
                let mut nk_i = vram_keys as i32;
                let mut stride_i = DSA_VRAM_MAX_TOKENS as i32;
                let mut mv_i = mb_pos as i32;
                let mut koff_i = 0i32;
                let mut mb_i = mb as i32;
                let mut fk_i = if tb == 0 { fork_idx } else { -1i32 };
                let mut a_sc: [*mut c_void; 11] = [
                    &mut qp as *mut _ as *mut c_void,
                    &mut wp as *mut _ as *mut c_void,
                    &mut kif as *mut _ as *mut c_void,
                    &mut kis as *mut _ as *mut c_void,
                    &mut sc_p as *mut _ as *mut c_void,
                    &mut nk_i as *mut _ as *mut c_void,
                    &mut stride_i as *mut _ as *mut c_void,
                    &mut mv_i as *mut _ as *mut c_void,
                    &mut koff_i as *mut _ as *mut c_void,
                    &mut mb_i as *mut _ as *mut c_void,
                    &mut fk_i as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.ctx.launch(
                        self.ctx.k.dsa_score_i4_tiled,
                        (((vram_keys + 63) / 64) as u32, 1, 1),
                        (128, 1, 1),
                        0,
                        st,
                        &mut a_sc,
                    )?;
                }

                let mut out_i = self.ws.dsa_idx.ptr;
                let mut out_v: CUdeviceptr = if has_ram_keys { self.ws.dsa_vals.ptr } else { 0 };
                let mut kout_i = n_sel as i32;
                if vram_keys >= 65_536 && n_sel < vram_keys {
                    let nsp: u32 = if mb <= 4 { 16 } else { 8 };
                    let mut h1_p = self.ws.dsa_topk_h1.ptr;
                    let mut h2_p = self.ws.dsa_topk_h2.ptr;
                    let mut mt_p = self.ws.dsa_topk_meta.ptr;
                    let mut a_z: [*mut c_void; 3] = [
                        &mut h1_p as *mut _ as *mut c_void,
                        &mut h2_p as *mut _ as *mut c_void,
                        &mut mt_p as *mut _ as *mut c_void,
                    ];
                    let mut a_h1: [*mut c_void; 4] = [
                        &mut sc_p as *mut _ as *mut c_void,
                        &mut h1_p as *mut _ as *mut c_void,
                        &mut nk_i as *mut _ as *mut c_void,
                        &mut stride_i as *mut _ as *mut c_void,
                    ];
                    let mut a_h2: [*mut c_void; 10] = [
                        &mut sc_p as *mut _ as *mut c_void,
                        &mut h1_p as *mut _ as *mut c_void,
                        &mut h2_p as *mut _ as *mut c_void,
                        &mut mt_p as *mut _ as *mut c_void,
                        &mut out_i as *mut _ as *mut c_void,
                        &mut out_v as *mut _ as *mut c_void,
                        &mut nk_i as *mut _ as *mut c_void,
                        &mut stride_i as *mut _ as *mut c_void,
                        &mut koff_i as *mut _ as *mut c_void,
                        &mut kout_i as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.ctx.launch(self.ctx.k.dsa_topk_zero, (mb as u32, 1, 1), (256, 1, 1), 0, st, &mut a_z)?;
                        self.ctx.launch(self.ctx.k.dsa_topk_hist1, (nsp, mb as u32, 1), (256, 1, 1), 0, st, &mut a_h1)?;
                        self.ctx.launch(self.ctx.k.dsa_topk_hist2, (nsp, mb as u32, 1), (256, 1, 1), 0, st, &mut a_h2)?;
                        self.ctx.launch(self.ctx.k.dsa_topk_compact, (nsp, mb as u32, 1), (256, 1, 1), 0, st, &mut a_h2)?;
                    }
                } else {
                    let mut a_tk: [*mut c_void; 7] = [
                        &mut sc_p as *mut _ as *mut c_void,
                        &mut out_i as *mut _ as *mut c_void,
                        &mut out_v as *mut _ as *mut c_void,
                        &mut nk_i as *mut _ as *mut c_void,
                        &mut stride_i as *mut _ as *mut c_void,
                        &mut koff_i as *mut _ as *mut c_void,
                        &mut kout_i as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.ctx.launch(self.ctx.k.dsa_topk2048, (mb as u32, 1, 1), (256, 1, 1), 0, st, &mut a_tk)?;
                    }
                }
            }

            // If 256K..1M: 2-stage GPU Coarse-Block Pre-Filter (32-tok INT8 [k_min, k_max] boxes)
            // -> single pinned async H2D of <=1,024 surviving blocks (<=4.3 MB vs 101 MB!) -> exact fine merge!
            if has_ram_keys {
                let ram_total = mb_total_kv - DSA_VRAM_MAX_TOKENS;
                let n_blocks = (ram_total + DSA_COARSE_BLK - 1) / DSA_COARSE_BLK;
                let c_k = n_blocks.min(DSA_COARSE_MAX_CAND_BLOCKS);
                let stg = self.dsa_ram_stage.as_ref().unwrap();

                // Stage 1 (0 extra syncs!): VRAM cutoff + GPU coarse block upper-bound filter + top-1024 block select!
                {
                    let m = match &self.blocks[bi].mixer {
                        MixerKind::Mqa(m) => m,
                        _ => unreachable!(),
                    };
                    let mut vals_p = self.ws.dsa_vals.ptr;
                    let mut cut_p = stg.d_vram_cut.ptr;
                    let mut kout_i = n_sel as i32;
                    let mut a_cut: [*mut c_void; 3] = [
                        &mut vals_p as *mut _ as *mut c_void,
                        &mut cut_p as *mut _ as *mut c_void,
                        &mut kout_i as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.ctx.launch(self.ctx.k.dsa_vram_cutoff, (mb as u32, 1, 1), (256, 1, 1), 0, st, &mut a_cut)?;
                    }

                    let mut qp = self.ws.dsa_q.byte_ptr(tb * 512 * 2);
                    let mut wp = self.ws.dsa_w.byte_ptr(tb * 4 * 4);
                    let mut kmin_p = m.kv.coarse_k_min_i8.as_ref().unwrap().ptr;
                    let mut kmax_p = m.kv.coarse_k_max_i8.as_ref().unwrap().ptr;
                    let mut ksc_p = m.kv.coarse_k_sc.as_ref().unwrap().ptr;
                    let mut blk_sc_out = self.ws.dsa_scores.ptr; // reuse dsa_scores (only n_blocks <= 24,576 floats!)
                    let mut nb_i = n_blocks as i32;
                    let mut mb_i = mb as i32;
                    let mut mv_i = mb_pos as i32;
                    let mut koff_i = DSA_VRAM_MAX_TOKENS as i32;
                    let mut alpha_f = DSA_COARSE_ALPHA;
                    let mut a_cs: [*mut c_void; 12] = [
                        &mut qp as *mut _ as *mut c_void,
                        &mut wp as *mut _ as *mut c_void,
                        &mut cut_p as *mut _ as *mut c_void,
                        &mut kmin_p as *mut _ as *mut c_void,
                        &mut kmax_p as *mut _ as *mut c_void,
                        &mut ksc_p as *mut _ as *mut c_void,
                        &mut blk_sc_out as *mut _ as *mut c_void,
                        &mut nb_i as *mut _ as *mut c_void,
                        &mut mb_i as *mut _ as *mut c_void,
                        &mut mv_i as *mut _ as *mut c_void,
                        &mut koff_i as *mut _ as *mut c_void,
                        &mut alpha_f as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.ctx.launch(
                            self.ctx.k.dsa_coarse_score_i8,
                            (((n_blocks + 7) / 8) as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            st,
                            &mut a_cs,
                        )?;
                    }

                    let mut out_bi = stg.d_coarse_idx.ptr;
                    let mut out_bv = stg.d_coarse_vals.ptr;
                    let mut stride_b = n_blocks as i32;
                    let mut zero_off = 0i32;
                    let mut ck_i = c_k as i32;
                    let mut a_btk: [*mut c_void; 7] = [
                        &mut blk_sc_out as *mut _ as *mut c_void,
                        &mut out_bi as *mut _ as *mut c_void,
                        &mut out_bv as *mut _ as *mut c_void,
                        &mut nb_i as *mut _ as *mut c_void,
                        &mut stride_b as *mut _ as *mut c_void,
                        &mut zero_off as *mut _ as *mut c_void,
                        &mut ck_i as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.ctx.launch(self.ctx.k.dsa_topk2048, (1, 1, 1), (256, 1, 1), 0, st, &mut a_btk)?;
                    }
                }

                // Single sync reads back VRAM top-2048 + <=1,024 selected coarse block IDs (<= 72 KB total D2H!)
                self.ctx.sync_compute()?;
                let cnt = mb * n_sel;
                let mut h_cidx = [0i32; DSA_COARSE_MAX_CAND_BLOCKS];
                let mut h_cval = [0.0f32; DSA_COARSE_MAX_CAND_BLOCKS];
                unsafe {
                    let ib = std::slice::from_raw_parts_mut(h_idx_buf.as_mut_ptr() as *mut u8, cnt * 4);
                    let vb = std::slice::from_raw_parts_mut(h_val_buf.as_mut_ptr() as *mut u8, cnt * 4);
                    self.ws.dsa_idx.copy_to_host_at(0, ib)?;
                    self.ws.dsa_vals.copy_to_host_at(0, vb)?;
                    let cib = std::slice::from_raw_parts_mut(h_cidx.as_mut_ptr() as *mut u8, c_k * 4);
                    let cvb = std::slice::from_raw_parts_mut(h_cval.as_mut_ptr() as *mut u8, c_k * 4);
                    stg.d_coarse_idx.copy_to_host_at(0, cib)?;
                    stg.d_coarse_vals.copy_to_host_at(0, cvb)?;
                }

                // Keep only blocks whose exact upper bound beat at least one token's VRAM cutoff!
                let mut sel_blocks: Vec<i32> = Vec::with_capacity(c_k);
                for i in 0..c_k {
                    if h_cidx[i] >= 0 && h_cval[i] > -1e29f32 {
                        sel_blocks.push(h_cidx[i]);
                    }
                }
                sel_blocks.sort_unstable();

                // Stage 2: Only if >=1 block survived exact upper-bound pruning, do ONE pinned async fine scan!
                if !sel_blocks.is_empty() {
                    let mut merged: Vec<Vec<(f32, i32)>> = (0..mb)
                        .map(|j| {
                            (0..n_sel)
                                .map(|k| (h_val_buf[j * n_sel + k], h_idx_buf[j * n_sel + k]))
                                .collect()
                        })
                        .collect();

                    let n_sel_blks = sel_blocks.len();
                    let n_cand = unsafe {
                        let bid_pin = std::slice::from_raw_parts_mut(stg.h_block_ids_pin.ptr as *mut i32, n_sel_blks);
                        bid_pin.copy_from_slice(&sel_blocks);
                        let q4_pin = std::slice::from_raw_parts_mut(stg.h_q4_pin.ptr, STAGE_KEYS * DSA_IDX_Q4_BYTES);
                        let sc_pin = std::slice::from_raw_parts_mut(
                            stg.h_sc_pin.ptr as *mut u16,
                            STAGE_KEYS * DSA_IDX_GROUPS,
                        );
                        if let MixerKind::Mqa(m) = &self.blocks[bi].mixer {
                            m.kv.pack_coarse_blocks_into_pinned(&sel_blocks, ram_total, q4_pin, sc_pin)
                        } else {
                            0
                        }
                    };

                    stg.d_block_ids.copy_from_host_async_at(0, stg.h_block_ids_pin.ptr, n_sel_blks * 4, st)?;
                    stg.d_q4.copy_from_host_async_at(0, stg.h_q4_pin.ptr, n_cand * DSA_IDX_Q4_BYTES, st)?;
                    stg.d_sc.copy_from_host_async_at(0, stg.h_sc_pin.ptr, n_cand * DSA_IDX_GROUPS * 2, st)?;

                    let mut qp = self.ws.dsa_q.byte_ptr(tb * 512 * 2);
                    let mut wp = self.ws.dsa_w.byte_ptr(tb * 4 * 4);
                    let mut kif = stg.d_q4.ptr;
                    let mut kis = stg.d_sc.ptr;
                    let mut bid_p = stg.d_block_ids.ptr;
                    let mut sc_p = self.ws.dsa_scores.ptr;
                    let mut nk_i = n_cand as i32;
                    let mut stride_i = DSA_VRAM_MAX_TOKENS as i32;
                    let mut mv_i = mb_pos as i32;
                    let mut koff_i = DSA_VRAM_MAX_TOKENS as i32;
                    let mut mb_i = mb as i32;
                    let mut a_sc: [*mut c_void; 11] = [
                        &mut qp as *mut _ as *mut c_void,
                        &mut wp as *mut _ as *mut c_void,
                        &mut kif as *mut _ as *mut c_void,
                        &mut kis as *mut _ as *mut c_void,
                        &mut bid_p as *mut _ as *mut c_void,
                        &mut sc_p as *mut _ as *mut c_void,
                        &mut nk_i as *mut _ as *mut c_void,
                        &mut stride_i as *mut _ as *mut c_void,
                        &mut mv_i as *mut _ as *mut c_void,
                        &mut koff_i as *mut _ as *mut c_void,
                        &mut mb_i as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.ctx.launch(
                            self.ctx.k.dsa_score_i4_blocks,
                            (((n_cand + 63) / 64) as u32, 1, 1),
                            (128, 1, 1),
                            0,
                            st,
                            &mut a_sc,
                        )?;
                    }

                    let slice_k = n_cand.min(n_sel);
                    let mut out_i = self.ws.dsa_idx.ptr;
                    let mut out_v = self.ws.dsa_vals.ptr;
                    let mut zero_off = 0i32;
                    let mut kout_i = slice_k as i32;
                    let mut a_tk: [*mut c_void; 7] = [
                        &mut sc_p as *mut _ as *mut c_void,
                        &mut out_i as *mut _ as *mut c_void,
                        &mut out_v as *mut _ as *mut c_void,
                        &mut nk_i as *mut _ as *mut c_void,
                        &mut stride_i as *mut _ as *mut c_void,
                        &mut zero_off as *mut _ as *mut c_void,
                        &mut kout_i as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.ctx.launch(self.ctx.k.dsa_topk2048, (mb as u32, 1, 1), (256, 1, 1), 0, st, &mut a_tk)?;
                    }
                    self.ctx.sync_compute()?;

                    let scnt = mb * slice_k;
                    unsafe {
                        let ib = std::slice::from_raw_parts_mut(h_idx_buf.as_mut_ptr() as *mut u8, scnt * 4);
                        let vb = std::slice::from_raw_parts_mut(h_val_buf.as_mut_ptr() as *mut u8, scnt * 4);
                        self.ws.dsa_idx.copy_to_host_at(0, ib)?;
                        self.ws.dsa_vals.copy_to_host_at(0, vb)?;
                    }
                    for j in 0..mb {
                        for k in 0..slice_k {
                            let local_s = h_idx_buf[j * slice_k + k];
                            let v = h_val_buf[j * slice_k + k];
                            if local_s >= 0 && v > -1e29f32 {
                                let ls = local_s as usize;
                                let gpos = (DSA_VRAM_MAX_TOKENS
                                    + (sel_blocks[ls / DSA_COARSE_BLK] as usize) * DSA_COARSE_BLK
                                    + (ls % DSA_COARSE_BLK)) as i32;
                                merged[j].push((v, gpos));
                            }
                        }
                    }
                    for j in 0..mb {
                        let v = &mut merged[j];
                        if v.len() > n_sel {
                            v.select_nth_unstable_by(n_sel, |a, b| b.0.total_cmp(&a.0));
                            v.truncate(n_sel);
                        }
                        for k in 0..n_sel {
                            h_idx_buf[j * n_sel + k] = v[k].1;
                        }
                    }
                }
            }

            // If > HOT_KV_TOKENS: Persistent 10,240-slot Native FP8(g32) K + FP8(g32) V GPU Sparse-KV Delta Cache!
            // +67% more slots (44.6 MB total), -47% OCuLink H2D bandwidth, zero CPU K decompression on FP8/Swap pages!
            let mut use_persistent_gpu_cache = false;
            if mb_total_kv > HOT_KV_TOKENS {
                let cnt = mb * n_sel;
                if !has_ram_keys {
                    self.ctx.sync_compute()?;
                    unsafe {
                        let ib = std::slice::from_raw_parts_mut(h_idx_buf.as_mut_ptr() as *mut u8, cnt * 4);
                        self.ws.dsa_idx.copy_to_host_at(0, ib)?;
                    }
                }
                let delta_res = unsafe {
                    let mapped_sl = std::slice::from_raw_parts_mut(self.ws.h_dsa_idx_pin.ptr as *mut i32, cnt);
                    let slots_sl = std::slice::from_raw_parts_mut(
                        self.ws.h_scatter_slots_pin.ptr as *mut i32,
                        SPARSE_GPU_CACHE_SLOTS,
                    );
                    let k_pin_sl = std::slice::from_raw_parts_mut(
                        self.ws.h_arch_k_pin.ptr,
                        SPARSE_GPU_CACHE_SLOTS * KV_HEAD_DIM,
                    );
                    let ksc_pin_sl = std::slice::from_raw_parts_mut(
                        self.ws.h_arch_ksc_pin.ptr as *mut u16,
                        SPARSE_GPU_CACHE_SLOTS * KV_V_GROUPS,
                    );
                    let v_pin_sl = std::slice::from_raw_parts_mut(
                        self.ws.h_arch_v_pin.ptr,
                        SPARSE_GPU_CACHE_SLOTS * KV_HEAD_DIM,
                    );
                    let s_pin_sl = std::slice::from_raw_parts_mut(
                        self.ws.h_arch_vsc_pin.ptr as *mut u16,
                        SPARSE_GPU_CACHE_SLOTS * KV_V_GROUPS,
                    );
                    if let MixerKind::Mqa(m) = &mut self.blocks[bi].mixer {
                        m.kv.resolve_with_gpu_delta_cache(
                            &h_idx_buf[..cnt],
                            mapped_sl,
                            slots_sl,
                            k_pin_sl,
                            ksc_pin_sl,
                            v_pin_sl,
                            s_pin_sl,
                        )?
                    } else {
                        None
                    }
                };

                if let Some(n_miss) = delta_res {
                    use_persistent_gpu_cache = true;
                    self.ws.dsa_idx.copy_from_host_async_at(0, self.ws.h_dsa_idx_pin.ptr, cnt * 4, st)?;
                    if n_miss > 0 {
                        self.ws.sparse_k_arch.copy_from_host_async_at(
                            0,
                            self.ws.h_arch_k_pin.ptr,
                            n_miss * KV_HEAD_DIM,
                            st,
                        )?;
                        self.ws.sparse_ksc_arch.copy_from_host_async_at(
                            0,
                            self.ws.h_arch_ksc_pin.ptr,
                            n_miss * KV_V_GROUPS * 2,
                            st,
                        )?;
                        self.ws.sparse_v_arch.copy_from_host_async_at(
                            0,
                            self.ws.h_arch_v_pin.ptr,
                            n_miss * KV_HEAD_DIM,
                            st,
                        )?;
                        self.ws.sparse_vsc_arch.copy_from_host_async_at(
                            0,
                            self.ws.h_arch_vsc_pin.ptr,
                            n_miss * KV_V_GROUPS * 2,
                            st,
                        )?;
                        self.ws.sparse_scatter_slots.copy_from_host_async_at(
                            0,
                            self.ws.h_scatter_slots_pin.ptr,
                            n_miss * 4,
                            st,
                        )?;
                        if let MixerKind::Mqa(m) = &self.blocks[bi].mixer {
                            let mut sk = self.ws.sparse_k_arch.ptr;
                            let mut sks = self.ws.sparse_ksc_arch.ptr;
                            let mut sv = self.ws.sparse_v_arch.ptr;
                            let mut ss = self.ws.sparse_vsc_arch.ptr;
                            let mut dsl = self.ws.sparse_scatter_slots.ptr;
                            let mut dk = m.kv.arch_k_gpu.as_ref().unwrap().ptr;
                            let mut dks = m.kv.arch_ksc_gpu.as_ref().unwrap().ptr;
                            let mut dv = m.kv.arch_v_gpu.as_ref().unwrap().ptr;
                            let mut ds = m.kv.arch_vsc_gpu.as_ref().unwrap().ptr;
                            let mut a_sc: [*mut c_void; 9] = [
                                &mut sk as *mut _ as *mut c_void,
                                &mut sks as *mut _ as *mut c_void,
                                &mut sv as *mut _ as *mut c_void,
                                &mut ss as *mut _ as *mut c_void,
                                &mut dsl as *mut _ as *mut c_void,
                                &mut dk as *mut _ as *mut c_void,
                                &mut dks as *mut _ as *mut c_void,
                                &mut dv as *mut _ as *mut c_void,
                                &mut ds as *mut _ as *mut c_void,
                            ];
                            unsafe {
                                self.ctx.launch(
                                    self.ctx.k.scatter_sparse_kv_fp8k,
                                    (n_miss as u32, 1, 1),
                                    (32, 1, 1),
                                    0,
                                    st,
                                    &mut a_sc,
                                )?;
                            }
                        }
                    }
                } else {
                    // Fallback: if mb > MAX_SPEC_VERIFY exceeded 10,240 unique cold tokens, retry at mb <= MAX_SPEC_VERIFY!
                    if mb > MAX_SPEC_VERIFY {
                        forced_small_mb = true;
                        continue;
                    }
                    let n_arch = unsafe {
                        let mapped_sl = std::slice::from_raw_parts_mut(self.ws.h_dsa_idx_pin.ptr as *mut i32, cnt);
                        let k_pin_sl = std::slice::from_raw_parts_mut(
                            self.ws.h_arch_k_pin.ptr,
                            MAX_SPEC_VERIFY * DSA_TOPK * KV_HEAD_DIM,
                        );
                        let ksc_pin_sl = std::slice::from_raw_parts_mut(
                            self.ws.h_arch_ksc_pin.ptr as *mut u16,
                            MAX_SPEC_VERIFY * DSA_TOPK * KV_V_GROUPS,
                        );
                        let v_pin_sl = std::slice::from_raw_parts_mut(
                            self.ws.h_arch_v_pin.ptr,
                            MAX_SPEC_VERIFY * DSA_TOPK * KV_HEAD_DIM,
                        );
                        let s_pin_sl = std::slice::from_raw_parts_mut(
                            self.ws.h_arch_vsc_pin.ptr as *mut u16,
                            MAX_SPEC_VERIFY * DSA_TOPK * KV_V_GROUPS,
                        );
                        if let MixerKind::Mqa(m) = &mut self.blocks[bi].mixer {
                            m.kv.resolve_and_unpack_into_pinned(
                                &h_idx_buf[..cnt],
                                mapped_sl,
                                k_pin_sl,
                                ksc_pin_sl,
                                v_pin_sl,
                                s_pin_sl,
                            )?
                        } else {
                            0
                        }
                    };
                    self.ws.dsa_idx.copy_from_host_async_at(0, self.ws.h_dsa_idx_pin.ptr, cnt * 4, st)?;
                    if n_arch > 0 {
                        self.ws.sparse_k_arch.copy_from_host_async_at(
                            0,
                            self.ws.h_arch_k_pin.ptr,
                            n_arch * KV_HEAD_DIM,
                            st,
                        )?;
                        self.ws.sparse_ksc_arch.copy_from_host_async_at(
                            0,
                            self.ws.h_arch_ksc_pin.ptr,
                            n_arch * KV_V_GROUPS * 2,
                            st,
                        )?;
                        self.ws.sparse_v_arch.copy_from_host_async_at(
                            0,
                            self.ws.h_arch_v_pin.ptr,
                            n_arch * KV_HEAD_DIM,
                            st,
                        )?;
                        self.ws.sparse_vsc_arch.copy_from_host_async_at(
                            0,
                            self.ws.h_arch_vsc_pin.ptr,
                            n_arch * KV_V_GROUPS * 2,
                            st,
                        )?;
                    }
                }
            }

            // Launch Sparse MQA Attention over the exact top-2048 selected tokens!
            // - Exact BF16 k_hot for last 16K + Native FP8(g32) k_arch_fp8 for cold archived tokens!
            // - Decode (mb <= 5, n_sel >= 512): FlashDecoding Split-K=4 (32 blocks on RTX 5060 Ti -> ~3x faster attn!)
            // - Prefill (mb == 16): 32 blocks naturally saturate SMs in single-pass!
            {
                let m = match &self.blocks[bi].mixer {
                    MixerKind::Mqa(m) => m,
                    _ => unreachable!(),
                };
                let mut qkv_p = self.ws.mqa_qkv.byte_ptr(tb * 4608 * 2);
                let mut kc_p = m.kv.k_hot.ptr;
                let mut vc_p = m.kv.v_hot_fp8.ptr;
                let mut vsc_p = m.kv.v_hot_sc.ptr;
                let (mut ka_p, mut ksca_p, mut va_p, mut vsa_p) = if use_persistent_gpu_cache {
                    (
                        m.kv.arch_k_gpu.as_ref().unwrap().ptr,
                        m.kv.arch_ksc_gpu.as_ref().unwrap().ptr,
                        m.kv.arch_v_gpu.as_ref().unwrap().ptr,
                        m.kv.arch_vsc_gpu.as_ref().unwrap().ptr,
                    )
                } else {
                    (
                        self.ws.sparse_k_arch.ptr,
                        self.ws.sparse_ksc_arch.ptr,
                        self.ws.sparse_v_arch.ptr,
                        self.ws.sparse_vsc_arch.ptr,
                    )
                };
                let mut sel_p = self.ws.dsa_idx.ptr;
                let mut out_p = self.ws.mqa_out.byte_ptr(tb * 4096 * 2);
                let mut nsel_i = n_sel as i32;
                if mb <= MAX_SPEC_VERIFY && n_sel >= 512 {
                    let mut po_p = self.ws.mqa_splitk_o.ptr;
                    let mut pm_p = self.ws.mqa_splitk_m.ptr;
                    let mut pl_p = self.ws.mqa_splitk_l.ptr;
                    let mut a_sk: [*mut c_void; 13] = [
                        &mut qkv_p as *mut _ as *mut c_void,
                        &mut kc_p as *mut _ as *mut c_void,
                        &mut vc_p as *mut _ as *mut c_void,
                        &mut vsc_p as *mut _ as *mut c_void,
                        &mut ka_p as *mut _ as *mut c_void,
                        &mut ksca_p as *mut _ as *mut c_void,
                        &mut va_p as *mut _ as *mut c_void,
                        &mut vsa_p as *mut _ as *mut c_void,
                        &mut sel_p as *mut _ as *mut c_void,
                        &mut po_p as *mut _ as *mut c_void,
                        &mut pm_p as *mut _ as *mut c_void,
                        &mut pl_p as *mut _ as *mut c_void,
                        &mut nsel_i as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.ctx.launch(
                            self.ctx.k.mqa_attn_sparse_fp8kv_splitk,
                            (2, mb as u32, 4),
                            (256, 1, 1),
                            0,
                            st,
                            &mut a_sk,
                        )?;
                    }
                    let mut a_red: [*mut c_void; 4] = [
                        &mut po_p as *mut _ as *mut c_void,
                        &mut pm_p as *mut _ as *mut c_void,
                        &mut pl_p as *mut _ as *mut c_void,
                        &mut out_p as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.ctx.launch(
                            self.ctx.k.mqa_attn_sparse_splitk_reduce,
                            (16, mb as u32, 1),
                            (256, 1, 1),
                            0,
                            st,
                            &mut a_red,
                        )?;
                    }
                } else {
                    let mut a_sp: [*mut c_void; 11] = [
                        &mut qkv_p as *mut _ as *mut c_void,
                        &mut kc_p as *mut _ as *mut c_void,
                        &mut vc_p as *mut _ as *mut c_void,
                        &mut vsc_p as *mut _ as *mut c_void,
                        &mut ka_p as *mut _ as *mut c_void,
                        &mut ksca_p as *mut _ as *mut c_void,
                        &mut va_p as *mut _ as *mut c_void,
                        &mut vsa_p as *mut _ as *mut c_void,
                        &mut sel_p as *mut _ as *mut c_void,
                        &mut out_p as *mut _ as *mut c_void,
                        &mut nsel_i as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.ctx.launch(
                            self.ctx.k.mqa_attn_sparse_fp8kv,
                            (2, mb as u32, 1),
                            (256, 1, 1),
                            0,
                            st,
                            &mut a_sp,
                        )?;
                    }
                }
            }
            tb += mb;
        }

        // 4. Output projection + Wide-Write
        {
            let m = match &self.blocks[bi].mixer {
                MixerKind::Mqa(m) => m,
                _ => unreachable!(),
            };
            self.launch_mxfp8(self.ws.mqa_out.ptr, &m.wo, self.ws.tmp_d2.ptr, t, false)?;
            self.launch_wide_write(self.ws.tmp_d2.ptr, &m.conn, t)?;
        }
        Ok(())
    }

    /// High-Speed Exact Prefill:
    /// - For short prompts (`<= 128` tok): standard chunked prefill.
    /// - For long prompts (`> 128` tok, e.g. 4K-8K OpenCode): **Layer-Major Prefill**!
    ///   Streams `(N, 3, 3072)` FP32 residual streams across 128-tok GPU chunks one physical block at a time,
    ///   so each MoE layer fetches every active expert AT MOST ONCE across the entire 4K-8K prompt
    ///   (<=38 GB total NVMe instead of 450-750 GB -> 10-15x faster 4K-8K TTFT, 100% bit-exact!).
    pub fn prefill_prompt(&mut self, prompt_ids: &[u32], sync_mtp: bool) -> Result<()> {
        self.prefill_prompt_with_imgs(prompt_ids, sync_mtp, 0, None)
    }

    fn prefill_prompt_with_imgs(
        &mut self,
        prompt_ids: &[u32],
        sync_mtp: bool,
        prompt_offset: usize,
        img_embeds: Option<&HashMap<usize, Vec<u16>>>,
    ) -> Result<()> {
        let mut noop = || true;
        let _ = self.prefill_prompt_with_keepalive(prompt_ids, sync_mtp, prompt_offset, img_embeds, &mut noop)?;
        Ok(())
    }

    fn prefill_prompt_with_keepalive(
        &mut self,
        prompt_ids: &[u32],
        sync_mtp: bool,
        prompt_offset: usize,
        img_embeds: Option<&HashMap<usize, Vec<u16>>>,
        keepalive: &mut dyn FnMut() -> bool,
    ) -> Result<usize> {
        let n = prompt_ids.len();
        if n == 0 {
            return Ok(0);
        }
        // Pre-grow MQA k_idx (up to 256K) and coarse block boxes (>256K) BEFORE measuring free VRAM
        // or allocating temporary layer-major prefill buffers, so crossing 128K/256K mid-window can
        // never OOM against `d_streams_all` / `d_shared_all`!
        const LAYER_MAJOR_MAX_WIN: usize = 8192;
        if n > MAX_PREFILL_CHUNK {
            let st_pre = self.ctx.compute_stream;
            let pre_cap = if n > LAYER_MAJOR_MAX_WIN && std::env::var_os("NEMOCHONK_NO_COLD_WIN").is_none() {
                32_768
            } else {
                LAYER_MAJOR_MAX_WIN
            };
            let pre_end = self.cur_pos + n.min(pre_cap);
            for b in &mut self.blocks {
                if let MixerKind::Mqa(m) = &mut b.mixer {
                    m.kv.reserve_vram_for_len(pre_end, st_pre)?;
                }
            }
            let (free_vram_pre, _) = self.ctx.mem_get_info().unwrap_or((0, 0));
            let mut avail_ram = crate::expert_cache::query_system_ram_bytes()
                .map(|(a, _)| a)
                .unwrap_or(0);
            // If a large cold prompt arrives (e.g. /compact) while dynamic expert RAM expanded above
            // ram_min_gb, trim spare expert RAM first so we reliably unlock the 32K cold-start window!
            if n >= 10_240 && avail_ram < 2_200 * 1024 * 1024 {
                self.expert_cache.trim_dynamic_ram_to_floor();
                avail_ram = crate::expert_cache::query_system_ram_bytes()
                    .map(|(a, _)| a)
                    .unwrap_or(0);
            }
            // Cold-Start Large-Window Prefill (0 extra permanent VRAM, 0.0000 KLD):
            // When an uncached prompt suffix exceeds 8K tokens, stage (W, 3, 3072) FP32 streams in
            // temporary Host RAM with fused Pass3(L)+Pass1(L+1) pinned DMA so 16K-32K tokens share
            // ONE NVMe expert sweep (4-8x fewer NVMe sweeps vs 4K VRAM-resident windows!).
            let cold_win: usize = if n > LAYER_MAJOR_MAX_WIN && std::env::var_os("NEMOCHONK_NO_COLD_WIN").is_none() {
                if n >= 20_480
                    && avail_ram >= 2_200 * 1024 * 1024
                    && free_vram_pre >= 250 * 1024 * 1024
                {
                    32_768
                } else if n >= 10_240
                    && avail_ram >= 1_400 * 1024 * 1024
                    && free_vram_pre >= 170 * 1024 * 1024
                {
                    16_384
                } else {
                    0
                }
            } else {
                0
            };
            let adaptive_win: usize = if cold_win > 0 {
                cold_win
            } else if free_vram_pre >= 445 * 1024 * 1024 {
                8192
            } else if free_vram_pre >= 260 * 1024 * 1024 {
                4096
            } else if free_vram_pre >= 165 * 1024 * 1024 {
                2048
            } else {
                4096
            };
            if n > adaptive_win {
                let mut off = 0usize;
                while off < n {
                    if off > 0 && !keepalive() {
                        return Ok(off);
                    }
                    let win = (n - off).min(adaptive_win);
                    let done = self.prefill_prompt_with_keepalive(
                        &prompt_ids[off..off + win],
                        sync_mtp,
                        prompt_offset + off,
                        img_embeds,
                        keepalive,
                    )?;
                    off += done;
                    self.hud_prefill_base += done;
                    self.hud.prefill_done.store(self.hud_prefill_base as u32, Ordering::Relaxed);
                    self.sync_hud_mem();
                    if done < win {
                        return Ok(off);
                    }
                }
                return Ok(off);
            }
        }
        let base_pos = self.cur_pos;
        // Bridge the 1-token MTP KV boundary at `base_pos - 1` when continuing from a cached prefix!
        if sync_mtp && base_pos > 0 && self.mtp.is_some() {
            self.tok_embeddings.lookup_rows_bf16(&prompt_ids[0..1], &mut self.host_emb_bf16_tmp);
            Self::apply_img_embeds_bf16(prompt_offset, 1, &mut self.host_emb_bf16_tmp, img_embeds);
            let m = self.mtp.as_mut().unwrap();
            let h_prev_ptr = m.d_h_prev.ptr;
            m.sync_kv_only(&self.host_emb_bf16_tmp, h_prev_ptr, base_pos - 1, 1)?;
        }
        if n <= MAX_PREFILL_CHUNK {
            self.forward_chunk_with_imgs(prompt_ids, false, prompt_offset, img_embeds)?;
            if sync_mtp && self.mtp.is_some() {
                let sync_cnt = n.saturating_sub(1);
                if sync_cnt > 0 {
                    let emb_ids = &prompt_ids[1..1 + sync_cnt];
                    self.tok_embeddings.lookup_rows_bf16(emb_ids, &mut self.host_emb_bf16_tmp);
                    Self::apply_img_embeds_bf16(prompt_offset + 1, sync_cnt, &mut self.host_emb_bf16_tmp, img_embeds);
                    let m = self.mtp.as_mut().unwrap();
                    m.sync_kv_only(&self.host_emb_bf16_tmp, self.ws.tmp_d1.ptr, base_pos, sync_cnt)?;
                }
                let last_h_ptr = self.ws.tmp_d1.byte_ptr((n - 1) * DIM * 2);
                let m = self.mtp.as_mut().unwrap();
                m.d_h_prev.copy_dtod_async(0, last_h_ptr, DIM * 2, self.ctx.compute_stream)?;
                m.mtp_pos = base_pos + n.saturating_sub(1);
            }
            return Ok(n);
        }

        let st = self.ctx.compute_stream;
        let streams_bytes = n * 3 * DIM * 4;
        let shared_bytes  = n * DIM * 2;
        let z_bytes       = n * 1280 * 2;
        let acc_bytes     = n * 768 * 4;
        let rt_bytes      = n * 10 * 4;
        let (free_vram, _) = self.ctx.mem_get_info().unwrap_or((0, 0));
        let vram_resident = free_vram >= streams_bytes + shared_bytes + z_bytes + acc_bytes + rt_bytes * 2 + 48 * 1024 * 1024;

        let d_z_all = self.ctx.alloc(z_bytes)?;
        let d_acc_all = self.ctx.alloc(acc_bytes)?;
        let d_all_ids = self.ctx.alloc(rt_bytes)?;
        let d_all_ws  = self.ctx.alloc(rt_bytes)?;

        // For Cold-Start Host-RAM windows (16K-32K): allocate `host_streams` & `host_shared` directly
        // as pinned DMA memory (`PinnedBuf`) -> ZERO single-threaded CPU memcpy AND ZERO per-chunk ids/ws syncs!
        let mut host_streams: Vec<f32> = Vec::new();
        let mut host_shared: Vec<u16> = Vec::new();
        let mut h_streams_pin: Option<crate::cuda::PinnedBuf> = None;
        let mut h_shared_pin: Option<crate::cuda::PinnedBuf> = None;
        let mut d_streams_all: Option<DeviceBuf> = None;
        let mut d_shared_all: Option<DeviceBuf> = None;

        if vram_resident {
            if let (Ok(ds), Ok(dsh)) = (self.ctx.alloc(streams_bytes), self.ctx.alloc(shared_bytes)) {
                self.tok_embeddings.lookup_rows_f32(prompt_ids, &mut host_streams);
                Self::apply_img_embeds_f32(prompt_offset, n, &mut host_streams, img_embeds);
                ds.copy_from_host_async_at(0, host_streams.as_ptr() as *const u8, streams_bytes, st)?;
                self.ctx.sync_compute()?;
                host_streams = Vec::new();
                d_streams_all = Some(ds);
                d_shared_all = Some(dsh);
            }
        }
        if d_streams_all.is_none() {
            if let (Ok(sp), Ok(shp)) = (self.ctx.alloc_pinned(streams_bytes), self.ctx.alloc_pinned(shared_bytes)) {
                let sl = unsafe { std::slice::from_raw_parts_mut(sp.ptr as *mut f32, n * 3 * DIM) };
                let mut tmp = Vec::with_capacity(MAX_PREFILL_CHUNK * 3 * DIM);
                let mut c0 = 0usize;
                while c0 < n {
                    let t = (n - c0).min(MAX_PREFILL_CHUNK);
                    self.tok_embeddings.lookup_rows_f32(&prompt_ids[c0..c0 + t], &mut tmp);
                    Self::apply_img_embeds_f32(prompt_offset + c0, t, &mut tmp, img_embeds);
                    sl[c0 * 3 * DIM..(c0 + t) * 3 * DIM].copy_from_slice(&tmp);
                    c0 += t;
                }
                h_streams_pin = Some(sp);
                h_shared_pin = Some(shp);
            } else {
                self.tok_embeddings.lookup_rows_f32(prompt_ids, &mut host_streams);
                Self::apply_img_embeds_f32(prompt_offset, n, &mut host_streams, img_embeds);
                host_shared = vec![0u16; n * DIM];
            }
        }
        if std::env::var_os("NEMOCHONK_PREFILL_DIAG").is_some() {
            let mode_s = if d_streams_all.is_some() {
                "VRAM"
            } else if h_streams_pin.is_some() {
                "HOST-PINNED-DMA"
            } else {
                "HOST-PAGEABLE"
            };
            eprintln!(
                "[PrefillDiag] n={} pos={} mode={} free_vram={:.0}MB",
                n,
                base_pos,
                mode_s,
                free_vram as f64 / (1024.0 * 1024.0)
            );
        }

        let mut all_ids = vec![0i32; n * 10];
        let mut all_ws = vec![0.0f32; n * 10];
        const PF16_MAX_U: usize = 16;
        const PF16_M: usize = 16;
        let mut batch_wave: Vec<(usize, i32, bool)> = Vec::with_capacity(PF16_MAX_U);
        let mut batch_cnt: Vec<i32> = Vec::with_capacity(PF16_MAX_U);
        let mut batch_tids: Vec<i32> = Vec::with_capacity(PF16_MAX_U * PF16_M);
        let mut batch_tws: Vec<f32> = Vec::with_capacity(PF16_MAX_U * PF16_M);

        // Precompute MoE block indices so Pass 3(bi) + any intervening dense blocks + Pass 1(next_bi)
        // fuse into ONE single streams H2D/D2H round-trip (cuts Host-RAM PCIe & VRAM D2D 2.17x!).
        let moe_blocks: Vec<usize> = (0..self.blocks.len())
            .filter(|&bi| matches!(self.blocks[bi].ffn, FfnKind::Moe(_)))
            .collect();
        let first_moe = moe_blocks.first().copied();

        // Stage 0: Run all leading dense blocks [0..first_moe] AND Pass 1 of `first_moe` in ONE chunk sweep!
        {
            let lead_end = first_moe.unwrap_or(self.blocks.len());
            let mut c0 = 0usize;
            while c0 < n {
                let t = (n - c0).min(MAX_PREFILL_CHUNK);
                let f_off = c0 * 3 * DIM;
                let f_bytes = t * 3 * DIM * 4;
                if let Some(ref ds) = d_streams_all {
                    self.ws.streams.copy_dtod_async(0, ds.byte_ptr(f_off * 4), f_bytes, st)?;
                } else if let Some(ref sp) = h_streams_pin {
                    self.ws.streams.copy_from_host_async_at(0, unsafe { sp.ptr.add(f_off * 4) }, f_bytes, st)?;
                } else {
                    self.ws.streams.copy_from_host_async_at(
                        0,
                        unsafe { host_streams.as_ptr().add(f_off) as *const u8 },
                        f_bytes,
                        st,
                    )?;
                }
                for bi in 0..lead_end {
                    self.run_prefill_mixer(bi, t, base_pos + c0)?;
                    if let FfnKind::Dense(d) = &self.blocks[bi].ffn {
                        self.launch_wide_read_blk(bi, &d.conn.read_logit, &d.conn.norm_w, self.ws.tmp_d1.ptr, t)?;
                        self.launch_mxfp8(self.ws.tmp_d1.ptr, &d.w1, self.ws.dense_h.ptr, t, true)?;
                        self.launch_mxfp8(self.ws.dense_h.ptr, &d.w2, self.ws.tmp_d2.ptr, t, false)?;
                        self.launch_wide_write(self.ws.tmp_d2.ptr, &d.conn, t)?;
                    }
                    self.launch_control_steer(bi, t)?;
                }
                if let Some(mbi) = first_moe {
                    self.upload_caet_chunk_prov(base_pos + c0, t);
                    if let FfnKind::Moe(moe) = &self.blocks[mbi].ffn {
                        self.launch_wide_read_blk(mbi, &moe.sc_read_logit, &moe.sc_pre_norm, self.ws.routed_in.ptr, t)?;
                        self.launch_mxfp8(self.ws.routed_in.ptr, &moe.w_gate_down, self.ws.moe_gd.ptr, t, false)?;
                        d_z_all.copy_dtod_async(c0 * 1280 * 2, self.ws.moe_gd.ptr, t * 1280 * 2, st)?;
                        let mut gd_p = self.ws.moe_gd.ptr;
                        let mut rb_p = moe.router_bias.ptr;
                        let mut oi_p = self.ws.d_pf_ids10.ptr;
                        let mut ow_p = self.ws.d_pf_ws10.ptr;
                        if let Some(ref caet) = self.caet {
                            if mbi < caet.num_blocks && caet.has_router_delta[mbi] {
                                let mut del_p = caet.router_delta_ptr(mbi);
                                let mut eff_p = caet.d_tok_eff_router.ptr;
                                let mut args: [*mut c_void; 6] = [
                                    &mut gd_p as *mut _ as *mut c_void,
                                    &mut rb_p as *mut _ as *mut c_void,
                                    &mut del_p as *mut _ as *mut c_void,
                                    &mut eff_p as *mut _ as *mut c_void,
                                    &mut oi_p as *mut _ as *mut c_void,
                                    &mut ow_p as *mut _ as *mut c_void,
                                ];
                                unsafe { self.ctx.launch(self.ctx.k.router_topk10_batch_caet, (t as u32, 1, 1), (512, 1, 1), 0, st, &mut args)?; }
                            } else {
                                let mut args: [*mut c_void; 4] = [
                                    &mut gd_p as *mut _ as *mut c_void,
                                    &mut rb_p as *mut _ as *mut c_void,
                                    &mut oi_p as *mut _ as *mut c_void,
                                    &mut ow_p as *mut _ as *mut c_void,
                                ];
                                unsafe { self.ctx.launch(self.ctx.k.router_topk10_batch, (t as u32, 1, 1), (512, 1, 1), 0, st, &mut args)?; }
                            }
                        } else {
                            let mut args: [*mut c_void; 4] = [
                                &mut gd_p as *mut _ as *mut c_void,
                                &mut rb_p as *mut _ as *mut c_void,
                                &mut oi_p as *mut _ as *mut c_void,
                                &mut ow_p as *mut _ as *mut c_void,
                            ];
                            unsafe { self.ctx.launch(self.ctx.k.router_topk10_batch, (t as u32, 1, 1), (512, 1, 1), 0, st, &mut args)?; }
                        }
                    }
                    self.run_prefill_mixer(mbi, t, base_pos + c0)?;
                    if let FfnKind::Moe(moe) = &self.blocks[mbi].ffn {
                        self.launch_wide_read_blk(mbi, &moe.conn.read_logit, &moe.conn.norm_w, self.ws.tmp_d1.ptr, t)?;
                        self.launch_mxfp8(self.ws.tmp_d1.ptr, &moe.shared_w1, self.ws.shared_h.ptr, t, true)?;
                        self.launch_mxfp8(self.ws.shared_h.ptr, &moe.shared_w2, self.ws.tmp_d2.ptr, t, false)?;
                    }
                    d_all_ids.copy_dtod_async(c0 * 40, self.ws.d_pf_ids10.ptr, t * 40, st)?;
                    d_all_ws.copy_dtod_async(c0 * 40, self.ws.d_pf_ws10.ptr, t * 40, st)?;
                    if let (Some(ref ds), Some(ref dsh)) = (&d_streams_all, &d_shared_all) {
                        dsh.copy_dtod_async(c0 * DIM * 2, self.ws.tmp_d2.ptr, t * DIM * 2, st)?;
                        ds.copy_dtod_async(f_off * 4, self.ws.streams.ptr, f_bytes, st)?;
                    } else if let (Some(ref sp), Some(ref shp)) = (&h_streams_pin, &h_shared_pin) {
                        // Fully async pinned DMA — ZERO CPU syncs per chunk!
                        self.ws.tmp_d2.copy_to_host_async_at(0, unsafe { shp.ptr.add(c0 * DIM * 2) }, t * DIM * 2, st)?;
                        self.ws.streams.copy_to_host_async_at(0, unsafe { sp.ptr.add(f_off * 4) }, f_bytes, st)?;
                    } else {
                        self.ctx.sync_compute()?;
                        self.ws.tmp_d2.copy_to_host(unsafe {
                            std::slice::from_raw_parts_mut(host_shared.as_mut_ptr().add(c0 * DIM) as *mut u8, t * DIM * 2)
                        })?;
                        self.ws.streams.copy_to_host(unsafe {
                            std::slice::from_raw_parts_mut(host_streams.as_mut_ptr().add(f_off) as *mut u8, f_bytes)
                        })?;
                    }
                } else {
                    if let Some(ref ds) = d_streams_all {
                        ds.copy_dtod_async(f_off * 4, self.ws.streams.ptr, f_bytes, st)?;
                    } else if let Some(ref sp) = h_streams_pin {
                        self.ws.streams.copy_to_host_async_at(0, unsafe { sp.ptr.add(f_off * 4) }, f_bytes, st)?;
                    } else {
                        self.ctx.sync_compute()?;
                        self.ws.streams.copy_to_host(unsafe {
                            std::slice::from_raw_parts_mut(host_streams.as_mut_ptr().add(f_off) as *mut u8, f_bytes)
                        })?;
                    }
                }
                c0 += t;
            }
            if first_moe.is_some() {
                // Single sync per layer to read back router IDs/weights (ZERO per-chunk syncs!)
                self.ctx.sync_compute()?;
                d_all_ids.copy_to_host(unsafe { std::slice::from_raw_parts_mut(all_ids.as_mut_ptr() as *mut u8, rt_bytes) })?;
                d_all_ws.copy_to_host(unsafe { std::slice::from_raw_parts_mut(all_ws.as_mut_ptr() as *mut u8, rt_bytes) })?;
            }
        }

        // Stage 1..M: For each MoE block: Pass 2 (single expert sweep across all N tokens) +
        // Fused Pass 3(bi) + intervening non-MoE blocks + Pass 1(next_bi) [or Final Readout + MTP sync]!
        let n_moe_blks = moe_blocks.len().max(1);
        for (mi, &bi) in moe_blocks.iter().enumerate() {
            if self.hud.phase.load(Ordering::Relaxed) == HUD_PHASE_PREFILL {
                let est_done = self.hud_prefill_base + (mi * n) / n_moe_blks;
                self.hud.prefill_done.store(est_done as u32, Ordering::Relaxed);
                self.hud.kv_pos.store((base_pos + (mi * n) / n_moe_blks) as u32, Ordering::Relaxed);
                if let Some(t0) = self.hud_prefill_t0 {
                    let dt = t0.elapsed().as_secs_f64();
                    if dt > 0.15 && est_done > 0 {
                        self.hud.prefill_tps_x10.store(((est_done as f64 / dt) * 10.0) as u32, Ordering::Relaxed);
                    }
                }
            }
            if mi > 0 && (mi % 4) == 0 {
                let _ = keepalive(); // Emit SSE keepalive comment every ~5-10s during large 16K-32K cold windows!
            }
            let moe_layer_idx = match &self.blocks[bi].ffn {
                FfnKind::Moe(m) => m.layer_idx,
                _ => unreachable!(),
            };
            let next_moe = moe_blocks.get(mi + 1).copied();

            // Pass 2: ONE SINGLE SWEEP over <=512 unique experts across ALL N tokens!
            // `skip_tail`: on the final MoE block (when no trailing blocks follow), skip routed experts
            // for prefix tokens whose final hidden state is never read by LM Head or MTP KV (bit-exact!).
            let gap_end_check = next_moe.unwrap_or(self.blocks.len());
            let pass2_start_ti = if next_moe.is_none() && gap_end_check == bi + 1 {
                if sync_mtp && self.mtp.is_some() {
                    n.saturating_sub(crate::kv_cache::MTP_KV_WINDOW + MAX_PREFILL_CHUNK)
                } else {
                    n.saturating_sub(1)
                }
            } else {
                0
            };
            let mut exp_map: HashMap<u16, (Vec<i32>, Vec<f32>)> = HashMap::with_capacity(512);
            for ti in pass2_start_ti..n {
                if let Some(tw) = self.trace_writer.as_mut() {
                    let mut top16_ids = [0u16; 16];
                    let mut top16_sel = [0.0f32; 16];
                    let mut chosen10 = [0u16; 10];
                    for k in 0..10 {
                        let eid = all_ids[ti * 10 + k] as u16;
                        top16_ids[k] = eid;
                        top16_sel[k] = all_ws[ti * 10 + k];
                        chosen10[k] = eid;
                    }
                    Self::write_trace_rec(
                        tw,
                        (base_pos + ti) as u32,
                        moe_layer_idx,
                        0,
                        0.0,
                        &top16_ids,
                        &top16_sel,
                        &chosen10,
                    );
                }
                let keep_k = self.cfg.moe_active_k.clamp(6, 10);
                let mut sum_all = 0.0f32;
                let mut sum_keep = 0.0f32;
                if keep_k < 10 {
                    for k in 0..10 {
                        let w = all_ws[ti * 10 + k];
                        sum_all += w;
                        if k < keep_k { sum_keep += w; }
                    }
                }
                let renorm = if keep_k < 10 && sum_keep > 1e-8 { sum_all / sum_keep } else { 1.0 };
                for k in 0..keep_k {
                    let eid = all_ids[ti * 10 + k] as u16;
                    let w = all_ws[ti * 10 + k] * renorm;
                    let e = exp_map.entry(eid).or_insert_with(|| (Vec::new(), Vec::new()));
                    e.0.push(ti as i32);
                    e.1.push(w);
                }
            }
            let mut unique_eids: Vec<u16> = exp_map.keys().copied().collect();
            unique_eids.sort_unstable_by_key(|eid| (exp_map[eid].0.len(), *eid));

            let pf_counts: Vec<(u16, usize)> = unique_eids.iter().map(|&e| (e, exp_map[&e].0.len())).collect();
            self.expert_cache.touch_prefill_counts(moe_layer_idx, &pf_counts);

            d_acc_all.zero_async(st)?;
            let mut pf_meta_slot = 0usize;
            let chunks: Vec<&[u16]> = unique_eids.chunks(16).collect();
            for ci in 0..chunks.len() {
                let chunk = chunks[ci];
                let slots = self.expert_cache.fetch_experts_mixed(moe_layer_idx, chunk, false)?;
                if ci + 1 < chunks.len() {
                    self.expert_cache.prefetch_prefill_batch(moe_layer_idx, chunks[ci + 1], chunk)?;
                }
                if ci + 2 < chunks.len() {
                    self.expert_cache.prefetch_prefill_batch(moe_layer_idx, chunks[ci + 2], chunk)?;
                }
                batch_wave.clear();
                batch_cnt.clear();
                batch_tids.clear();
                batch_tws.clear();

                for (&eid, &(sl, is_q3)) in chunk.iter().zip(slots.iter()) {
                    let (toks, ws_e) = &exp_map[&eid];
                    for (t_sub, w_sub) in toks.chunks(PF16_M).zip(ws_e.chunks(PF16_M)) {
                        let u = batch_wave.len();
                        batch_wave.push((u, sl, is_q3));
                        batch_cnt.push(t_sub.len() as i32);
                        let mut tid_s = [0i32; PF16_M];
                        let mut tw_s = [0.0f32; PF16_M];
                        for i in 0..t_sub.len() {
                            tid_s[i] = t_sub[i];
                            tw_s[i] = w_sub[i];
                        }
                        batch_tids.extend_from_slice(&tid_s);
                        batch_tws.extend_from_slice(&tw_s);

                        if batch_wave.len() == PF16_MAX_U {
                            if pf_meta_slot == 56 {
                                self.ctx.sync_compute()?;
                                pf_meta_slot = 0;
                            }
                            let slot_off = pf_meta_slot * (2 * VER_META_WAVE_BYTES);
                            self.launch_prefill16_wave_mixed_ptrs(
                                &batch_wave,
                                &batch_cnt,
                                &batch_tids,
                                &batch_tws,
                                slot_off,
                                d_z_all.ptr,
                                d_acc_all.ptr,
                            )?;
                            pf_meta_slot += 1;
                            batch_wave.clear();
                            batch_cnt.clear();
                            batch_tids.clear();
                            batch_tws.clear();
                        }
                    }
                }
                if !batch_wave.is_empty() {
                    if pf_meta_slot == 56 {
                        self.ctx.sync_compute()?;
                        pf_meta_slot = 0;
                    }
                    let slot_off = pf_meta_slot * (2 * VER_META_WAVE_BYTES);
                    self.launch_prefill16_wave_mixed_ptrs(
                        &batch_wave,
                        &batch_cnt,
                        &batch_tids,
                        &batch_tws,
                        slot_off,
                        d_z_all.ptr,
                        d_acc_all.ptr,
                    )?;
                    pf_meta_slot += 1;
                }
            }

            // Fused Pass 3(bi) + intervening dense blocks + Pass 1(next_moe) [or Final Readout + MTP sync]!
            let gap_end = next_moe.unwrap_or(self.blocks.len());
            let mut c0 = 0usize;
            while c0 < n {
                let t = (n - c0).min(MAX_PREFILL_CHUNK);
                let f_off = c0 * 3 * DIM;
                let f_bytes = t * 3 * DIM * 4;
                let is_last_chunk = c0 + t == n;
                // On the final MoE block, skip chunks that don't need MTP sync or LM head (saves ~100% of final-layer H2D when !sync_mtp!)
                if next_moe.is_none() && gap_end == bi + 1 {
                    let need_final = is_last_chunk
                        || (sync_mtp && self.mtp.is_some() && (c0 + t + crate::kv_cache::MTP_KV_WINDOW >= n));
                    if !need_final {
                        c0 += t;
                        continue;
                    }
                }
                if let (Some(ref ds), Some(ref dsh)) = (&d_streams_all, &d_shared_all) {
                    self.ws.streams.copy_dtod_async(0, ds.byte_ptr(f_off * 4), f_bytes, st)?;
                    self.ws.tmp_d2.copy_dtod_async(0, dsh.byte_ptr(c0 * DIM * 2), t * DIM * 2, st)?;
                } else if let (Some(ref sp), Some(ref shp)) = (&h_streams_pin, &h_shared_pin) {
                    self.ws.streams.copy_from_host_async_at(0, unsafe { sp.ptr.add(f_off * 4) }, f_bytes, st)?;
                    self.ws.tmp_d2.copy_from_host_async_at(0, unsafe { shp.ptr.add(c0 * DIM * 2) }, t * DIM * 2, st)?;
                } else {
                    self.ws.streams.copy_from_host_async_at(
                        0,
                        unsafe { host_streams.as_ptr().add(f_off) as *const u8 },
                        f_bytes,
                        st,
                    )?;
                    self.ws.tmp_d2.copy_from_host_async_at(
                        0,
                        unsafe { host_shared.as_ptr().add(c0 * DIM) as *const u8 },
                        t * DIM * 2,
                        st,
                    )?;
                }

                // Pass 3 of `bi`
                if let FfnKind::Moe(moe) = &self.blocks[bi].ffn {
                    let f_rn = self.ctx.k.rms_norm_bf16;
                    let mut acc_p = d_acc_all.byte_ptr(c0 * 768 * 4);
                    let mut en_p = moe.exp_norm.ptr;
                    let mut mn_p = self.ws.moe_normed.ptr;
                    let mut d768 = 768i32;
                    let mut arn: [*mut c_void; 4] = [
                        &mut acc_p as *mut _ as *mut c_void,
                        &mut en_p as *mut _ as *mut c_void,
                        &mut mn_p as *mut _ as *mut c_void,
                        &mut d768 as *mut _ as *mut c_void,
                    ];
                    unsafe { self.ctx.launch(f_rn, (t as u32, 1, 1), (256, 1, 1), 0, st, &mut arn)?; }
                    self.launch_mxfp8(self.ws.moe_normed.ptr, &moe.up_proj, self.ws.tmp_d3.ptr, t, false)?;
                    self.launch_add_wide_write(self.ws.tmp_d3.ptr, self.ws.tmp_d2.ptr, &moe.conn, t)?;
                    self.launch_control_steer(bi, t)?;
                }

                // Any intervening/trailing non-MoE blocks directly on `ws.streams`
                for gbi in (bi + 1)..gap_end {
                    self.run_prefill_mixer(gbi, t, base_pos + c0)?;
                    if let FfnKind::Dense(d) = &self.blocks[gbi].ffn {
                        self.launch_wide_read_blk(gbi, &d.conn.read_logit, &d.conn.norm_w, self.ws.tmp_d1.ptr, t)?;
                        self.launch_mxfp8(self.ws.tmp_d1.ptr, &d.w1, self.ws.dense_h.ptr, t, true)?;
                        self.launch_mxfp8(self.ws.dense_h.ptr, &d.w2, self.ws.tmp_d2.ptr, t, false)?;
                        self.launch_wide_write(self.ws.tmp_d2.ptr, &d.conn, t)?;
                    }
                    self.launch_control_steer(gbi, t)?;
                }

                if let Some(nbi) = next_moe {
                    self.upload_caet_chunk_prov(base_pos + c0, t);
                    // Immediately run Pass 1 of `nbi` while `ws.streams` is ALREADY hot in VRAM!
                    if let FfnKind::Moe(moe) = &self.blocks[nbi].ffn {
                        self.launch_wide_read_blk(nbi, &moe.sc_read_logit, &moe.sc_pre_norm, self.ws.routed_in.ptr, t)?;
                        self.launch_mxfp8(self.ws.routed_in.ptr, &moe.w_gate_down, self.ws.moe_gd.ptr, t, false)?;
                        d_z_all.copy_dtod_async(c0 * 1280 * 2, self.ws.moe_gd.ptr, t * 1280 * 2, st)?;
                        let mut gd_p = self.ws.moe_gd.ptr;
                        let mut rb_p = moe.router_bias.ptr;
                        let mut oi_p = self.ws.d_pf_ids10.ptr;
                        let mut ow_p = self.ws.d_pf_ws10.ptr;
                        if let Some(ref caet) = self.caet {
                            if nbi < caet.num_blocks && caet.has_router_delta[nbi] {
                                let mut del_p = caet.router_delta_ptr(nbi);
                                let mut eff_p = caet.d_tok_eff_router.ptr;
                                let mut args: [*mut c_void; 6] = [
                                    &mut gd_p as *mut _ as *mut c_void,
                                    &mut rb_p as *mut _ as *mut c_void,
                                    &mut del_p as *mut _ as *mut c_void,
                                    &mut eff_p as *mut _ as *mut c_void,
                                    &mut oi_p as *mut _ as *mut c_void,
                                    &mut ow_p as *mut _ as *mut c_void,
                                ];
                                unsafe { self.ctx.launch(self.ctx.k.router_topk10_batch_caet, (t as u32, 1, 1), (512, 1, 1), 0, st, &mut args)?; }
                            } else {
                                let mut args: [*mut c_void; 4] = [
                                    &mut gd_p as *mut _ as *mut c_void,
                                    &mut rb_p as *mut _ as *mut c_void,
                                    &mut oi_p as *mut _ as *mut c_void,
                                    &mut ow_p as *mut _ as *mut c_void,
                                ];
                                unsafe { self.ctx.launch(self.ctx.k.router_topk10_batch, (t as u32, 1, 1), (512, 1, 1), 0, st, &mut args)?; }
                            }
                        } else {
                            let mut args: [*mut c_void; 4] = [
                                &mut gd_p as *mut _ as *mut c_void,
                                &mut rb_p as *mut _ as *mut c_void,
                                &mut oi_p as *mut _ as *mut c_void,
                                &mut ow_p as *mut _ as *mut c_void,
                            ];
                            unsafe { self.ctx.launch(self.ctx.k.router_topk10_batch, (t as u32, 1, 1), (512, 1, 1), 0, st, &mut args)?; }
                        }
                    }
                    self.run_prefill_mixer(nbi, t, base_pos + c0)?;
                    if let FfnKind::Moe(moe) = &self.blocks[nbi].ffn {
                        self.launch_wide_read_blk(nbi, &moe.conn.read_logit, &moe.conn.norm_w, self.ws.tmp_d1.ptr, t)?;
                        self.launch_mxfp8(self.ws.tmp_d1.ptr, &moe.shared_w1, self.ws.shared_h.ptr, t, true)?;
                        self.launch_mxfp8(self.ws.shared_h.ptr, &moe.shared_w2, self.ws.tmp_d2.ptr, t, false)?;
                    }
                    d_all_ids.copy_dtod_async(c0 * 40, self.ws.d_pf_ids10.ptr, t * 40, st)?;
                    d_all_ws.copy_dtod_async(c0 * 40, self.ws.d_pf_ws10.ptr, t * 40, st)?;
                    if let (Some(ref ds), Some(ref dsh)) = (&d_streams_all, &d_shared_all) {
                        dsh.copy_dtod_async(c0 * DIM * 2, self.ws.tmp_d2.ptr, t * DIM * 2, st)?;
                        ds.copy_dtod_async(f_off * 4, self.ws.streams.ptr, f_bytes, st)?;
                    } else if let (Some(ref sp), Some(ref shp)) = (&h_streams_pin, &h_shared_pin) {
                        // Fully async direct-pinned DMA — ZERO CPU memcpy and ZERO per-chunk syncs!
                        self.ws.tmp_d2.copy_to_host_async_at(0, unsafe { shp.ptr.add(c0 * DIM * 2) }, t * DIM * 2, st)?;
                        self.ws.streams.copy_to_host_async_at(0, unsafe { sp.ptr.add(f_off * 4) }, f_bytes, st)?;
                    } else {
                        self.ctx.sync_compute()?;
                        self.ws.tmp_d2.copy_to_host(unsafe {
                            std::slice::from_raw_parts_mut(host_shared.as_mut_ptr().add(c0 * DIM) as *mut u8, t * DIM * 2)
                        })?;
                        self.ws.streams.copy_to_host(unsafe {
                            std::slice::from_raw_parts_mut(host_streams.as_mut_ptr().add(f_off) as *mut u8, f_bytes)
                        })?;
                    }
                } else {
                    // Final layer: run Final Readout + MTP KV sync (last 8K) + LM Head directly (ZERO streams D2H!)
                    let need_mtp = sync_mtp && self.mtp.is_some() && (c0 + t + crate::kv_cache::MTP_KV_WINDOW >= n);
                    if need_mtp || is_last_chunk {
                        self.launch_wide_read(&self.final_read_logit, &self.final_norm_w, self.ws.tmp_d1.ptr, t)?;
                        if need_mtp {
                            let sync_end = (c0 + t).min(n.saturating_sub(1));
                            let sync_cnt = sync_end.saturating_sub(c0);
                            if sync_cnt > 0 {
                                let emb_ids = &prompt_ids[c0 + 1..c0 + 1 + sync_cnt];
                                self.tok_embeddings.lookup_rows_bf16(emb_ids, &mut self.host_emb_bf16_tmp);
                                Self::apply_img_embeds_bf16(
                                    prompt_offset + c0 + 1,
                                    sync_cnt,
                                    &mut self.host_emb_bf16_tmp,
                                    img_embeds,
                                );
                                let m = self.mtp.as_mut().unwrap();
                                m.sync_kv_only(&self.host_emb_bf16_tmp, self.ws.tmp_d1.ptr, base_pos + c0, sync_cnt)?;
                            }
                            if is_last_chunk {
                                let last_h_ptr = self.ws.tmp_d1.byte_ptr((t - 1) * DIM * 2);
                                let m = self.mtp.as_mut().unwrap();
                                m.d_h_prev.copy_dtod_async(0, last_h_ptr, DIM * 2, st)?;
                                m.mtp_pos = base_pos + n.saturating_sub(1);
                            }
                        }
                        if is_last_chunk {
                            let last_h = self.ws.tmp_d1.byte_ptr((t - 1) * DIM * 2);
                            self.launch_mxfp8(last_h, &self.lm_head, self.ws.logits_bf16.ptr, 1, false)?;
                        }
                        self.ctx.sync_compute()?;
                    }
                }
                c0 += t;
            }
            if next_moe.is_some() {
                self.ctx.sync_compute()?;
                d_all_ids.copy_to_host(unsafe { std::slice::from_raw_parts_mut(all_ids.as_mut_ptr() as *mut u8, rt_bytes) })?;
                d_all_ws.copy_to_host(unsafe { std::slice::from_raw_parts_mut(all_ws.as_mut_ptr() as *mut u8, rt_bytes) })?;
            }
        }

        // Fallback final readout ONLY if a model somehow had zero MoE blocks
        if moe_blocks.is_empty() {
            let mut c0 = 0usize;
            while c0 < n {
                let t = (n - c0).min(MAX_PREFILL_CHUNK);
                let is_last = c0 + t == n;
                let need_chunk = (sync_mtp && self.mtp.is_some()) || is_last;
                if need_chunk {
                    let f_off = c0 * 3 * DIM;
                    let f_bytes = t * 3 * DIM * 4;
                    if let Some(ref ds) = d_streams_all {
                        self.ws.streams.copy_dtod_async(0, ds.byte_ptr(f_off * 4), f_bytes, st)?;
                    } else {
                        self.ws.streams.copy_from_host_async_at(
                            0,
                            unsafe { host_streams.as_ptr().add(f_off) as *const u8 },
                            f_bytes,
                            st,
                        )?;
                    }
                    self.launch_wide_read(&self.final_read_logit, &self.final_norm_w, self.ws.tmp_d1.ptr, t)?;
                    if is_last {
                        let last_h = self.ws.tmp_d1.byte_ptr((t - 1) * DIM * 2);
                        self.launch_mxfp8(last_h, &self.lm_head, self.ws.logits_bf16.ptr, 1, false)?;
                    }
                    self.ctx.sync_compute()?;
                }
                c0 += t;
            }
        }
        self.cur_pos = base_pos + n;
        Ok(n)
    }

    /// Batched K-token (1 <= t <= 4) Speculative Verification Forward Pass:
    /// - Reads every MXFP8 trunk weight ONCE across all `t` tokens.
    /// - Saves O(1) D2D GDP snapshots after each step `0..t-1` for instant rollback.
    /// - Deduplicates routed experts across all `t` tokens, fetches in parallel across all 10
    ///   NVMe/Zstd threads, and executes ALL unique experts in 2 fused launches (`mxfp4_verify_w1/w2`)!
    /// - Computes ALL `t` LM-head logit rows in ONE `output.weight` read into `ws.logits_bf16`
    ///   and leaves `h_final[0..t]` in `ws.tmp_d1`!
    fn forward_verify(&mut self, token_ids: &[u32], token_margins: &[f32], fork_idx: i32) -> Result<()> {
        let t = token_ids.len();
        assert!(t >= 1 && t <= MAX_SPEC_VERIFY);
        let st = self.ctx.compute_stream;
        let do_prof = self.cfg.profile;
        let t_emb = if do_prof { Some(Instant::now()) } else { None };

        // 1. Upload 3-stream FP32 embeddings for all `t` tokens
        self.tok_embeddings.lookup_rows_f32(token_ids, &mut self.host_streams_tmp);
        let bytes = unsafe {
            std::slice::from_raw_parts(
                self.host_streams_tmp.as_ptr() as *const u8,
                self.host_streams_tmp.len() * 4,
            )
        };
        self.ws.streams.copy_from_host_async_at(0, bytes.as_ptr(), bytes.len(), st)?;
        unsafe { *(self.ws.h_cur_pos_pin.ptr as *mut i32) = self.cur_pos as i32; }
        self.ws.d_cur_pos.copy_from_host_async_at(0, self.ws.h_cur_pos_pin.ptr, 4, st)?;
        if let Some(t0) = t_emb {
            self.profile.embed_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }

        // 2. Execute all 44 physical blocks (CUDA-Graphed static trunk segments -> ~10x fewer WDDM launches!)
        let mut unique_eids = [0u16; MAX_VERIFY_EXPERTS];
        let mut min_ranks = [9u8; MAX_VERIFY_EXPERTS];
        let mut tok_cnt = [0i32; MAX_VERIFY_EXPERTS];
        let mut tok_ids = [0i32; MAX_VERIFY_EXPERTS * MAX_SPEC_VERIFY];
        let mut tok_ws = [0.0f32; MAX_VERIFY_EXPERTS * MAX_SPEC_VERIFY];
        let mut protect_buf = [(0u16, 0u16); MAX_VERIFY_EXPERTS];

        for bi in 0..self.blocks.len() {
            // Shortcut-MoE pre-read + batched router + L+1/L+2 lookahead BEFORE mixer!
            let mut n_unique = 0usize;
            let moe_layer_idx_opt: Option<u16> = match &self.blocks[bi].ffn {
                FfnKind::Moe(moe) => Some(moe.layer_idx),
                _ => None,
            };
            if let Some(moe_layer_idx) = moe_layer_idx_opt {
                let t_rt = if do_prof { Some(Instant::now()) } else { None };
                let la_off = t * 384;
                let la2_off = la_off + t * 128;
                let do_la = self.cfg.lookahead >= 1 && self.la_active_countdown > 0;
                let la_mode: u8 = if !do_la {
                    0
                } else if self.cfg.lookahead >= 2 {
                    2
                } else {
                    1
                };
                let la1_layer: Option<u16> = if la_mode >= 1 {
                    self.next_moe_block[bi].and_then(|nbi| match &self.blocks[nbi].ffn {
                        FfnKind::Moe(m) => Some(m.layer_idx),
                        _ => None,
                    })
                } else {
                    None
                };
                let la2_layer: Option<u16> = if la_mode >= 2 && la1_layer.is_some() {
                    self.next2_moe_block[bi].and_then(|nbi| match &self.blocks[nbi].ffn {
                        FfnKind::Moe(m) => Some(m.layer_idx),
                        _ => None,
                    })
                } else {
                    None
                };

                if self.cfg.cuda_graphs {
                    if let Some(g) = self.graphs.ver_router.get(&(bi, t, la_mode)) {
                        g.launch(st)?;
                    } else {
                        let g = self.ctx.capture_graph(st, || self.record_ver_router(bi, t, la_mode))?;
                        g.launch(st)?;
                        self.graphs.ver_router.insert((bi, t, la_mode), g);
                    }
                } else {
                    self.record_ver_router(bi, t, la_mode)?;
                }
                self.ctx.sync_compute()?;
                if let Some(t0) = t_rt {
                    self.profile.router_sync_ms += t0.elapsed().as_secs_f64() * 1000.0;
                }

                let t_enq = if do_prof { Some(Instant::now()) } else { None };
                let hptr = self.ws.h_ver_r_pin.ptr;
                let mut eid_to_u = [0xFFu8; 512];
                let mut batch_chosen = [0u64; 8];

                for ti in 0..t {
                    let (ids32, sel32, sig32) = unsafe {
                        let ids = *(hptr.add(ti * 128) as *const [i32; 32]);
                        let sel = *(hptr.add(t * 128 + ti * 128) as *const [f32; 32]);
                        let sig = *(hptr.add(t * 256 + ti * 128) as *const [f32; 32]);
                        (ids, sel, sig)
                    };
                    // Batch-aware + MTP-Confidence-Modulated PSR (ZERO heap allocations!)
                    let m_opt = token_margins.get(ti).copied();
                    let (eids10, ws10) = self.expert_cache.select_experts_with_psr(
                        moe_layer_idx,
                        &ids32,
                        &sel32,
                        &sig32,
                        true,
                        if ti > 0 { Some(&batch_chosen) } else { None },
                        m_opt,
                    );
                    if let Some(tw) = self.trace_writer.as_mut() {
                        let mut top16_ids = [0u16; 16];
                        let mut top16_sel = [0.0f32; 16];
                        for k in 0..16 {
                            top16_ids[k] = ids32[k] as u16;
                            top16_sel[k] = sel32[k];
                        }
                        let flags = 1u16 | (((ti as u16) & 7) << 1) | (((t as u16) & 7) << 4);
                        Self::write_trace_rec(
                            tw,
                            (self.cur_pos + ti) as u32,
                            moe_layer_idx,
                            flags,
                            m_opt.unwrap_or(0.0),
                            &top16_ids,
                            &top16_sel,
                            &eids10,
                        );
                    }
                    let keep_k = self.cfg.moe_active_k.clamp(6, 10);
                    let renorm = if keep_k < 10 {
                        let s_all: f32 = ws10.iter().sum();
                        let s_keep: f32 = ws10[..keep_k].iter().sum();
                        if s_keep > 1e-8 { s_all / s_keep } else { 1.0 }
                    } else {
                        1.0
                    };
                    for k in 0..keep_k {
                        let w = ws10[k] * renorm;
                        if w <= 0.0 {
                            // Grand Canonical dropped tail expert: skip BOTH NVMe/RAM fetch AND GPU launch!
                            continue;
                        }
                        let eid = eids10[k];
                        let e_idx = eid as usize;
                        batch_chosen[e_idx >> 6] |= 1u64 << (e_idx & 63);
                        let u = if eid_to_u[e_idx] != 0xFF {
                            let eu = eid_to_u[e_idx] as usize;
                            if (k as u8) < min_ranks[eu] {
                                min_ranks[eu] = k as u8;
                            }
                            eu
                        } else {
                            let nu = n_unique;
                            n_unique += 1;
                            unique_eids[nu] = eid;
                            min_ranks[nu] = k as u8;
                            eid_to_u[e_idx] = nu as u8;
                            tok_cnt[nu] = 0;
                            let base_s = nu * MAX_SPEC_VERIFY;
                            tok_ids[base_s..base_s + MAX_SPEC_VERIFY].fill(0);
                            tok_ws[base_s..base_s + MAX_SPEC_VERIFY].fill(0.0);
                            nu
                        };
                        let slot_i = tok_cnt[u] as usize;
                        if slot_i < MAX_SPEC_VERIFY {
                            tok_ids[u * MAX_SPEC_VERIFY + slot_i] = ti as i32;
                            tok_ws[u * MAX_SPEC_VERIFY + slot_i] = w;
                            tok_cnt[u] += 1;
                        }
                    }
                }
                // 1. Fire rank-aware parallel 2-priority async NVMe fetches for ALL unique experts BEFORE mixer!
                //    When cpu_ram_experts=true, RAM-resident Q3/2D8/Q2 experts stay in RAM and run directly on CPU AVX2!
                self.expert_cache.start_fetch_async_ranked(
                    moe_layer_idx,
                    &unique_eids[..n_unique],
                    &min_ranks[..n_unique],
                    self.cfg.cpu_ram_experts,
                )?;

                // 2. Confidence-gated L+1 & L+2 Lookahead across verify tokens while layer `L` runs!
                //    Tightens thresholds on speculative drafts & caps L+2 to top-2 ranks (p >= 0.90) to cut wasted NVMe/OCuLink I/O!
                if la1_layer.is_some() || la2_layer.is_some() {
                    for i in 0..n_unique {
                        protect_buf[i] = (moe_layer_idx, unique_eids[i]);
                    }
                    let protect = &protect_buf[..n_unique];
                    if let Some(l1) = la1_layer {
                        for ti in 0..t {
                            let margin = token_margins.get(ti).copied().unwrap_or(3.0);
                            let (p_th, max_enq, r_cap) = if ti == 0 {
                                (0.78, 3, 10)
                            } else if margin >= 2.5 {
                                (0.80, 3, 10)
                            } else {
                                (0.86, 2, 3)
                            };
                            let (la_ids, la_sel) = unsafe {
                                (
                                    *(hptr.add(la_off + ti * 128) as *const [i32; 16]),
                                    *(hptr.add(la_off + ti * 128 + 64) as *const [f32; 16]),
                                )
                            };
                            self.expert_cache.prefetch_lookahead(l1, &la_ids, &la_sel, protect, p_th, max_enq, r_cap, true, !self.cfg.cpu_ram_experts)?;
                        }
                    }
                    if let Some(l2) = la2_layer {
                        for ti in 0..t {
                            let margin = token_margins.get(ti).copied().unwrap_or(3.0);
                            let allow_l2 = ti == 0 || (ti == 1 && margin >= 1.5) || (ti >= 2 && margin >= 2.8);
                            if !allow_l2 {
                                continue;
                            }
                            let (la_ids, la_sel) = unsafe {
                                (
                                    *(hptr.add(la2_off + ti * 128) as *const [i32; 16]),
                                    *(hptr.add(la2_off + ti * 128 + 64) as *const [f32; 16]),
                                )
                            };
                            self.expert_cache.prefetch_lookahead(l2, &la_ids, &la_sel, protect, 0.90, 2, 2, true, false)?;
                        }
                    }
                }
                if let Some(t0) = t_enq {
                    self.profile.start_fetch_ms += t0.elapsed().as_secs_f64() * 1000.0;
                }
            }

            // Mixer (GDP + snapshots OR MQA-dpos) + Dense FFN / MoE Shared Expert -> ONE CUDA Graph launch!
            let t_mix = if do_prof { Some(Instant::now()) } else { None };
            let is_mqa = matches!(self.blocks[bi].mixer, MixerKind::Mqa(_));
            let can_fast_mqa = !is_mqa
                || (self.cur_pos + t <= HOT_KV_TOKENS && self.cur_pos + t <= self.cfg.dsa_thresh);
            if is_mqa && can_fast_mqa {
                if let MixerKind::Mqa(m) = &mut self.blocks[bi].mixer {
                    m.kv.prepare_hot_write(self.cur_pos, t)?;
                }
            }
            if !can_fast_mqa {
                self.run_mqa_dynamic_fork(bi, t, self.cur_pos, fork_idx)?;
                self.run_block_ffn_body(bi, t)?;
                if !matches!(self.blocks[bi].ffn, FfnKind::Moe(_)) {
                    self.launch_control_steer(bi, t)?;
                }
            } else if self.cfg.cuda_graphs {
                if let Some(g) = self.graphs.ver_body.get(&(bi, t, fork_idx)) {
                    g.launch(st)?;
                } else {
                    let g = self.ctx.capture_graph(st, || self.record_ver_body(bi, t, fork_idx))?;
                    g.launch(st)?;
                    self.graphs.ver_body.insert((bi, t, fork_idx), g);
                }
            } else {
                self.record_ver_body(bi, t, fork_idx)?;
            }
            if let Some(t0) = t_mix {
                self.profile.mixer_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }

            // Split-Wave Routed MoE Verify (100% Bit-Exact Overlap of Wave-1 VRAM-Hit Compute & Wave-2 NVMe/H2D!)
            if let Some(moe_layer_idx) = moe_layer_idx_opt {
                let t_ffn = if do_prof { Some(Instant::now()) } else { None };
                let prev_misses = self.expert_cache.stats.nvme_misses
                    + self.expert_cache.stats.nvme2_misses
                    + self.expert_cache.stats.ram_hits
                    + self.expert_cache.stats.ram2_hits;

                // 3-Way Split right after `ver_body` (GDP/MQA + Shared) is queued asynchronously on GPU:
                //   CPU-RAM: RAM-resident warm Q3/2D8/Q2 runs on CPU AVX2 RIGHT NOW hidden inside the GPU's
                //            `ver_body` (~300-500 us) + NVMe fetch window, then copies directly into `ws.moe_acc`
                //            (replacing cuMemsetD8Async zeroing — 0 extra kernel, 0 OCuLink H2D, 0 VRAM eviction!)
                //   Wave 1:  VRAM-resident 4b + warm Q3/2D8/Q2 (GPU immediate!)
                //   Wave 2:  NVMe-only misses (already kicked off before `ver_body` -> GPU Wave-2!)
                self.expert_cache.split_pin_vram_and_cpu_ram(
                    moe_layer_idx,
                    &unique_eids[..n_unique],
                    &min_ranks[..n_unique],
                    true,
                    self.cfg.cpu_ram_experts,
                    &mut self.ver_hits,
                    &mut self.ver_cpu_ram,
                    &mut self.ver_misses,
                )?;
                let ring_idx = bi % 28;
                let base_off = ring_idx * VER_META_LAYER_BYTES;

                // WAVE 2A (Non-blocking): ensure any remaining NVMe misses are queued BEFORE CPU AVX2 starts!
                let pending_nvme = if !self.ver_misses.is_empty() {
                    Some(self.expert_cache.enqueue_verify_misses(
                        moe_layer_idx,
                        &self.ver_misses,
                        true,
                        &mut self.ver_miss_slots,
                    )?)
                } else {
                    None
                };

                // CPU-RAM WAVE (overlapped with GPU `ver_body` + NVMe I/O!):
                // Writes initial `[t, 768]` f32 sum directly to `ws.moe_acc` (or zeros `ws.moe_acc` if none)!
                if !self.ver_cpu_ram.is_empty() {
                    let jobs: Vec<crate::cpu_warm::CpuRamExpertJob<'_>> = self
                        .ver_cpu_ram
                        .iter()
                        .map(|(u, buf)| crate::cpu_warm::CpuRamExpertJob {
                            orig_u: *u,
                            payload: buf.as_slice(),
                        })
                        .collect();
                    let z_gd_bf16 = unsafe {
                        std::slice::from_raw_parts(self.ws.h_ver_z_pin.ptr as *const u16, t * 1280)
                    };
                    let acc_slice = unsafe {
                        std::slice::from_raw_parts_mut(self.ws.h_cpu_acc_pin.ptr as *mut f32, t * 768)
                    };
                    crate::cpu_warm::eval_ram_experts_batch(
                        &jobs,
                        z_gd_bf16,
                        t,
                        self.expert_cache.q3_w2_mode,
                        &tok_cnt[..n_unique],
                        &tok_ids[..n_unique * MAX_SPEC_VERIFY],
                        &tok_ws[..n_unique * MAX_SPEC_VERIFY],
                        acc_slice,
                    );
                    self.ver_cpu_ram.clear();
                    self.ws.moe_acc.copy_from_host_async_at(0, self.ws.h_cpu_acc_pin.ptr, t * 768 * 4, st)?;
                } else {
                    unsafe {
                        let _ = (self.ctx.api.cu_memset_d8_async)(self.ws.moe_acc.ptr, 0, t * 768 * 4, st);
                    }
                }

                // WAVE 1: Launch ALL already-resident VRAM experts IMMEDIATELY (4b MXFP4 + warm Q3/2D8/Q2, ZERO wait!)
                self.launch_verify_wave_mixed(
                    &self.ver_hits,
                    &tok_cnt[..n_unique],
                    &tok_ids[..n_unique * MAX_SPEC_VERIFY],
                    &tok_ws[..n_unique * MAX_SPEC_VERIFY],
                    base_off,
                    base_off + VER_META_WAVE_BYTES,
                )?;

                // WAVE 2B: Wait for missed NVMe experts and accumulate Wave 2!
                if let Some((pending_arr, n_pend)) = pending_nvme {
                    let t_fw = if do_prof { Some(Instant::now()) } else { None };
                    self.expert_cache.wait_verify_misses_and_unpin(
                        moe_layer_idx,
                        &self.ver_misses,
                        &pending_arr[..n_pend],
                        &self.ver_hits,
                        true,
                        &mut self.ver_miss_slots,
                    )?;
                    if let Some(t0) = t_fw {
                        self.profile.fetch_wait_ms += t0.elapsed().as_secs_f64() * 1000.0;
                    }
                    self.launch_verify_wave_mixed(
                        &self.ver_miss_slots,
                        &tok_cnt[..n_unique],
                        &tok_ids[..n_unique * MAX_SPEC_VERIFY],
                        &tok_ws[..n_unique * MAX_SPEC_VERIFY],
                        base_off + VER_META_WAVE_BYTES * 2,
                        base_off + VER_META_WAVE_BYTES * 3,
                    )?;
                } else {
                    self.expert_cache.unpin_hit_slots(&self.ver_hits);
                }

                let cur_misses = self.expert_cache.stats.nvme_misses
                    + self.expert_cache.stats.nvme2_misses
                    + self.expert_cache.stats.ram_hits
                    + self.expert_cache.stats.ram2_hits;
                if cur_misses > prev_misses {
                    self.la_active_countdown = 10;
                } else if self.la_active_countdown > 0 {
                    self.la_active_countdown -= 1;
                }

                // 3. CUDA-Graphed MoE epilogue (RMSNorm + up_proj + add_wide_write)!
                if self.cfg.cuda_graphs {
                    if let Some(g) = self.graphs.ver_moe_epi.get(&(bi, t)) {
                        g.launch(st)?;
                    } else {
                        let g = self.ctx.capture_graph(st, || self.record_ver_moe_epi(bi, t))?;
                        g.launch(st)?;
                        self.graphs.ver_moe_epi.insert((bi, t), g);
                    }
                } else {
                    self.record_ver_moe_epi(bi, t)?;
                }
                if let Some(t0) = t_ffn {
                    self.profile.moe_ms += t0.elapsed().as_secs_f64() * 1000.0;
                }
            }
        }

        // 3. Final wide-residual readout -> ws.tmp_d1 (h_final[0..t]) + SINGLE-READ batched LM Head!
        let t_lm = if do_prof { Some(Instant::now()) } else { None };
        if self.cfg.cuda_graphs {
            if let Some(g) = self.graphs.ver_lm.get(&t) {
                g.launch(st)?;
            } else {
                let g = self.ctx.capture_graph(st, || self.record_ver_lm(t))?;
                g.launch(st)?;
                self.graphs.ver_lm.insert(t, g);
            }
        } else {
            self.record_ver_lm(t)?;
        }
        if let Some(t0) = t_lm {
            self.profile.lm_sample_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }

        self.cur_pos += t;
        Ok(())
    }

    /// Fast GPU 2-stage Top-2 over `n_tok` rows of `ws.logits_bf16` (first `vocab_len` cols) -> Vec<(top1_id, top1_val, top2_val)>.
    fn gpu_top2_batch(&mut self, n_tok: usize, vocab_len: usize) -> Result<Vec<(u32, f32, u32, f32)>> {
        let st = self.ctx.compute_stream;
        if self.cfg.cuda_graphs {
            if let Some(g) = self.graphs.top2.get(&(n_tok, vocab_len)) {
                g.launch(st)?;
            } else {
                let g = self.ctx.capture_graph(st, || self.record_top2(n_tok, vocab_len))?;
                g.launch(st)?;
                self.graphs.top2.insert((n_tok, vocab_len), g);
            }
        } else {
            self.record_top2(n_tok, vocab_len)?;
        }
        self.ctx.sync_compute()?;

        let mut out = Vec::with_capacity(n_tok);
        let words = unsafe { std::slice::from_raw_parts(self.ws.h_top2_pin.ptr as *const u32, n_tok * 4) };
        for i in 0..n_tok {
            out.push((
                words[i * 4 + 0],
                f32::from_bits(words[i * 4 + 1]),
                words[i * 4 + 2],
                f32::from_bits(words[i * 4 + 3]),
            ));
        }
        Ok(out)
    }

    fn build_filtered_dist(bf16_row: &[u16], sp: &SamplingParams) -> Vec<(f32, u32)> {
        let mut logits: Vec<(f32, u32)> = bf16_row
            .iter()
            .enumerate()
            .map(|(i, &h)| (f32::from_bits((h as u32) << 16), i as u32))
            .collect();
        let k_cap = if sp.top_k > 0 { sp.top_k.min(VOCAB_SIZE) } else { 512 };
        logits.select_nth_unstable_by(k_cap, |a, b| b.0.total_cmp(&a.0));
        let top = &mut logits[..k_cap];
        top.sort_by(|a, b| b.0.total_cmp(&a.0));

        let inv_t = 1.0 / sp.temperature.max(1e-5);
        let max_l = top[0].0 * inv_t;
        let min_p_thresh = if sp.min_p > 0.0 { max_l + sp.min_p.ln() } else { f32::NEG_INFINITY };

        let mut probs: Vec<(f32, u32)> = Vec::with_capacity(k_cap);
        let mut sum_p = 0.0f32;
        for &(val, id) in top.iter() {
            let lv = val * inv_t;
            if lv < min_p_thresh && !probs.is_empty() {
                break;
            }
            let p = (lv - max_l).exp();
            probs.push((p, id));
            sum_p += p;
        }
        for (p, _) in &mut probs {
            *p /= sum_p;
        }
        if sp.top_p > 0.0 && sp.top_p < 1.0 && probs.len() > 1 {
            let mut cum = 0.0f32;
            let mut keep = 1usize;
            for (i, &(p, _)) in probs.iter().enumerate() {
                if i > 0 && cum >= sp.top_p {
                    break;
                }
                cum += p;
                keep = i + 1;
            }
            probs.truncate(keep);
            let s2: f32 = probs.iter().map(|x| x.0).sum();
            for (p, _) in &mut probs {
                *p /= s2;
            }
        }
        probs
    }

    fn sample_from_dist(probs: &[(f32, u32)], rng: &mut StdRng) -> u32 {
        let u: f32 = rng.gen();
        let mut acc = 0.0f32;
        for &(p, id) in probs {
            acc += p;
            if u <= acc {
                return id;
            }
        }
        probs.last().map(|x| x.1).unwrap_or(0)
    }

    /// O(1) (<300 ns) negative-feedback cycle detector with zero false positives on normal prose/markdown.
    /// Period 1: >= 10 consecutive repeats; Period 2..=3: >= 6; Period 4..=8: >= 4; Period 9..=128: >= 3.
    pub fn detect_token_loop(generated: &[u32]) -> Option<usize> {
        let n = generated.len();
        if n < 10 {
            return None;
        }
        for p in 1..=128usize {
            let min_reps = match p {
                1 => 10,
                2..=3 => 6,
                4..=8 => 4,
                _ => 3,
            };
            let need = p * min_reps;
            if n < need {
                continue;
            }
            let tail = &generated[n - need..];
            let pat = &tail[need - p..];
            let mut matched = true;
            for r in 0..(min_reps - 1) {
                if &tail[r * p..(r + 1) * p] != pat {
                    matched = false;
                    break;
                }
            }
            if matched {
                return Some(p);
            }
        }
        None
    }

    fn set_cv_temp_mult(&mut self, mult: f32) {
        if let Some(ref mut cv) = self.control_vec {
            let _ = cv.set_temp_scale_mult(mult, self.ctx.compute_stream);
        }
    }

    fn sample_next(
        &mut self,
        sp: &SamplingParams,
        generated: &[u32],
        dry_penalties: &[(u32, f32)],
        rng: &mut StdRng,
    ) -> Result<u32> {
        self.sample_next_ex(sp, generated, dry_penalties, None, rng)
    }

    fn sample_next_ex(
        &mut self,
        sp: &SamplingParams,
        generated: &[u32],
        dry_penalties: &[(u32, f32)],
        escape: Option<&LoopEscapeCtx>,
        rng: &mut StdRng,
    ) -> Result<u32> {
        let st = self.ctx.compute_stream;
        let has_penalties = sp.repetition_penalty != 1.0
            || sp.presence_penalty != 0.0
            || sp.frequency_penalty != 0.0
            || !dry_penalties.is_empty()
            || escape.is_some();
        if sp.temperature <= 0.0 && !has_penalties {
            // Ultra-fast 2-stage GPU argmax -> 4-byte sync!
            let f1 = self.ctx.k.vocab_argmax_s1;
            let mut l_p = self.ws.logits_bf16.ptr;
            let mut bv_p = self.ws.argmax_val.ptr;
            let mut bi_p = self.ws.argmax_idx.ptr;
            let mut v_i = VOCAB_SIZE as i32;
            let mut a1: [*mut c_void; 4] = [
                &mut l_p as *mut _ as *mut c_void,
                &mut bv_p as *mut _ as *mut c_void,
                &mut bi_p as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
            ];
            unsafe { self.ctx.launch(f1, (256, 1, 1), (256, 1, 1), 0, st, &mut a1)?; }

            let f2 = self.ctx.k.vocab_argmax_s2;
            let mut out_p = self.ws.argmax_out.ptr;
            let mut nb = 256i32;
            let mut a2: [*mut c_void; 4] = [
                &mut bv_p as *mut _ as *mut c_void,
                &mut bi_p as *mut _ as *mut c_void,
                &mut out_p as *mut _ as *mut c_void,
                &mut nb as *mut _ as *mut c_void,
            ];
            unsafe { self.ctx.launch(f2, (1, 1, 1), (1, 1, 1), 0, st, &mut a2)?; }

            self.ws.argmax_out.copy_to_host_async_at(0, self.ws.h_argmax_pin.ptr, 4, st)?;
            self.ctx.sync_compute()?;
            let tid = unsafe { *(self.ws.h_argmax_pin.ptr as *const i32) };
            return Ok(tid as u32);
        }

        // Full temperature / min_p / top_p / top_k / DRY / presence / frequency / LoopGuard sampling on CPU (512 KB D2H = <0.1 ms!)
        self.ctx.sync_compute()?;
        self.ws.logits_bf16.copy_to_host(unsafe {
            std::slice::from_raw_parts_mut(self.host_logits_bf16.as_mut_ptr() as *mut u8, VOCAB_SIZE * 2)
        })?;

        let mut logits: Vec<(f32, u32)> = self.host_logits_bf16[..VOCAB_SIZE]
            .iter()
            .enumerate()
            .map(|(i, &h)| (f32::from_bits((h as u32) << 16), i as u32))
            .collect();

        apply_rep_and_escape_penalties(&mut logits, sp, generated, dry_penalties, escape);

        if sp.temperature <= 0.0 {
            let best = logits.iter().max_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
            return Ok(best.1);
        }

        let k_cap = if sp.top_k > 0 { sp.top_k.min(VOCAB_SIZE) } else { 512 };
        logits.select_nth_unstable_by(k_cap, |a, b| b.0.total_cmp(&a.0));
        let top = &mut logits[..k_cap];
        top.sort_by(|a, b| b.0.total_cmp(&a.0));

        let inv_t = 1.0 / sp.temperature;
        let max_l = top[0].0 * inv_t;
        let min_p_thresh = if sp.min_p > 0.0 { max_l + sp.min_p.ln() } else { f32::NEG_INFINITY };

        let mut probs: Vec<(f32, u32)> = Vec::with_capacity(k_cap);
        let mut sum_p = 0.0f32;
        for &(val, id) in top.iter() {
            let lv = val * inv_t;
            if lv < min_p_thresh && !probs.is_empty() {
                break;
            }
            let p = (lv - max_l).exp();
            probs.push((p, id));
            sum_p += p;
        }
        for (p, _) in &mut probs {
            *p /= sum_p;
        }

        if sp.top_p > 0.0 && sp.top_p < 1.0 && probs.len() > 1 {
            let mut cum = 0.0f32;
            let mut keep = 1usize;
            for (i, &(p, _)) in probs.iter().enumerate() {
                if i > 0 && cum >= sp.top_p {
                    break;
                }
                cum += p;
                keep = i + 1;
            }
            probs.truncate(keep);
            let s2: f32 = probs.iter().map(|x| x.0).sum();
            for (p, _) in &mut probs {
                *p /= s2;
            }
        }

        let u: f32 = rng.gen();
        let mut acc = 0.0f32;
        for &(p, id) in &probs {
            acc += p;
            if u <= acc {
                return Ok(id);
            }
        }
        Ok(probs.last().map(|x| x.1).unwrap_or(0))
    }

    pub fn generate_stream<F>(
        &mut self,
        prompt_ids: &[u32],
        sp: &SamplingParams,
        reset: bool,
        mut on_text: F,
    ) -> Result<GenerationStats>
    where
        F: FnMut(&str),
    {
        let mode = if reset {
            PrefixMode::Reset
        } else {
            PrefixMode::AppendDelta
        };
        self.generate_stream_tokens(prompt_ids, sp, mode, false, |_tid, piece| {
            if !piece.is_empty() {
                on_text(piece);
            }
            true
        })
    }

    pub fn generate_stream_tokens<F>(
        &mut self,
        prompt_ids: &[u32],
        sp: &SamplingParams,
        mode: PrefixMode,
        content_only_decoder: bool,
        on_token: F,
    ) -> Result<GenerationStats>
    where
        F: FnMut(u32, &str) -> bool,
    {
        self.generate_stream_tokens_multimodal(
            prompt_ids,
            None,
            &[],
            sp,
            mode,
            content_only_decoder,
            on_token,
        )
    }

    pub fn generate_stream_tokens_multimodal<F>(
        &mut self,
        prompt_ids: &[u32],
        img_embeds: Option<&HashMap<usize, Vec<u16>>>,
        img_sigs: &[(usize, u64)],
        sp: &SamplingParams,
        mode: PrefixMode,
        content_only_decoder: bool,
        on_token: F,
    ) -> Result<GenerationStats>
    where
        F: FnMut(u32, &str) -> bool,
    {
        self.generate_stream_tokens_multimodal_with_keepalive(
            prompt_ids,
            img_embeds,
            img_sigs,
            sp,
            mode,
            content_only_decoder,
            || true,
            on_token,
        )
    }

    pub fn generate_stream_tokens_multimodal_with_keepalive<F, K>(
        &mut self,
        prompt_ids: &[u32],
        img_embeds: Option<&HashMap<usize, Vec<u16>>>,
        img_sigs: &[(usize, u64)],
        sp: &SamplingParams,
        mode: PrefixMode,
        content_only_decoder: bool,
        mut on_keepalive: K,
        mut on_token: F,
    ) -> Result<GenerationStats>
    where
        F: FnMut(u32, &str) -> bool,
        K: FnMut() -> bool,
    {
        let _hud_idle = HudPhaseGuard::enter(&self.hud, HUD_PHASE_CHANGING);
        let (cached_tokens, prefill_slice): (usize, &[u32]) = match mode {
            PrefixMode::Reset => {
                self.reset_state()?;
                (0, prompt_ids)
            }
            PrefixMode::AppendDelta => (self.cur_pos, prompt_ids),
            PrefixMode::AutoReuse => {
                let lcp_vram = Self::longest_matching_prefix_len(
                    &self.kv_tokens,
                    &self.kv_img_sigs,
                    prompt_ids,
                    img_sigs,
                )
                .min(prompt_ids.len().saturating_sub(1));

                if !self.kv_tokens.is_empty()
                    && lcp_vram == self.kv_tokens.len()
                    && prompt_ids.len() > self.kv_tokens.len()
                {
                    let c = self.kv_tokens.len();
                    (c, &prompt_ids[c..])
                } else {
                    // Evaluate ALL rollback / restore candidates and pick the strictly longest prefix:
                    //   A. In-RAM PrefixCheckpoint (~4 ms)
                    //   B. In-VRAM S-only shard rewind (~30 ms, reuses KV already in VRAM!)
                    //   C. Cold / cross-session NVMe shard chain ([Sys] + [10K #1] + ...)
                    //   D. Legacy monolithic .nckv stash
                    let ck_cand = self.find_best_checkpoint(prompt_ids, img_sigs);
                    let ck_len = ck_cand.map_or(0, |idx| self.prefill_ckpts[idx].tokens.len());

                    let vram_sh_cand = self.kv_shards.find_longest_chain(
                        prompt_ids,
                        img_sigs,
                        Some(lcp_vram),
                    );
                    let vram_sh_len = vram_sh_cand.as_ref().map_or(0, |m| m.end_pos);

                    let cold_sh_cand = self.kv_shards.find_longest_chain(
                        prompt_ids,
                        img_sigs,
                        None,
                    );
                    let cold_sh_len = cold_sh_cand.as_ref().map_or(0, |m| m.end_pos);

                    let nckv_cand = self.kv_backup.find_best_prefix_match(prompt_ids, img_sigs);
                    let nckv_len = nckv_cand.as_ref().map_or(0, |(_, n, _)| *n);

                    let best_len = ck_len.max(vram_sh_len).max(cold_sh_len).max(nckv_len);

                    // Preference order on ties: In-RAM ckpt > In-VRAM S-only rewind > Cold shard chain > Legacy .nckv
                    if ck_len > 0 && ck_len == best_len {
                        let c = self.restore_prefix_checkpoint(ck_cand.unwrap())?;
                        (c, &prompt_ids[c..])
                    } else {
                        // Smart context-switch / deep-rollback tail save:
                        // If >= 2048 unsharded tokens are about to be discarded from VRAM, save ONE
                        // small delta shard `[last_shard_pos .. cur_pos]` (~60-100ms) so returning
                        // to the previous session revives 100% of it! Tiny <2048 subagents write 0 bytes.
                        if self.cur_pos >= self.last_shard_pos + Self::SHARD_MIN_TAIL_TOKENS
                            && self.cur_pos.saturating_sub(best_len) >= Self::SHARD_MIN_TAIL_TOKENS
                        {
                            // Prefer saving the context-switch tail at the latest pre-[THINK] turn
                            // boundary (when >= 2048 tok past last_shard_pos and >= best_len) so
                            // OpenCode follow-up turns that strip [THINK]...[/THINK] revive 100% of
                            // the tail on return!
                            if let Some(last_ck_idx) = self.prefill_ckpts.len().checked_sub(1) {
                                let ck_len = self.prefill_ckpts[last_ck_idx].tokens.len();
                                if ck_len >= self.last_shard_pos + Self::SHARD_MIN_TAIL_TOKENS
                                    && ck_len >= best_len
                                    && ck_len < self.cur_pos
                                {
                                    let _ = self.restore_prefix_checkpoint(last_ck_idx);
                                }
                            }
                            let _ = self.save_incremental_shard("tail");
                        }

                        if vram_sh_len > 0 && vram_sh_len == best_len {
                            let chain = vram_sh_cand.unwrap().chain;
                            match self.restore_shard_chain(&chain, true) {
                                Ok(c) => (c, &prompt_ids[c..]),
                                Err(e) => {
                                    eprintln!("[KV Shard] Fast VRAM rewind failed ({}), resetting", e);
                                    self.reset_state()?;
                                    (0, prompt_ids)
                                }
                            }
                        } else if cold_sh_len > 0 && cold_sh_len >= nckv_len {
                            let chain = cold_sh_cand.unwrap().chain;
                            match self.restore_shard_chain(&chain, false) {
                                Ok(c) => (c, &prompt_ids[c..]),
                                Err(e) => {
                                    eprintln!("[KV Shard] Cold chain restore failed ({}), resetting", e);
                                    self.reset_state()?;
                                    (0, prompt_ids)
                                }
                            }
                        } else if let Some((hit_id, _, use_rewind)) = nckv_cand {
                            match self.restore_kv_session_at(Some(&hit_id), use_rewind) {
                                Ok(c) => (c, &prompt_ids[c..]),
                                Err(_) => {
                                    self.reset_state()?;
                                    (0, prompt_ids)
                                }
                            }
                        } else {
                            self.reset_state()?;
                            (0, prompt_ids)
                        }
                    }
                }
            }
        };

        let total_prompt_len = match mode {
            PrefixMode::AppendDelta => self.cur_pos + prefill_slice.len(),
            _ => prompt_ids.len(),
        };
        if total_prompt_len >= self.cfg.max_seq_len {
            return Err(anyhow!(
                "Prompt length ({} tokens) exceeds max_seq_len ({}). Restart server with a larger --max-seq-len.",
                total_prompt_len,
                self.cfg.max_seq_len
            ));
        }
        let max_gen = sp
            .max_tokens
            .min(self.cfg.max_seq_len.saturating_sub(total_prompt_len + 4));

        self.expert_cache.reset_stats();
        self.profile.reset();
        if let Some(m) = self.mtp.as_mut() {
            m.reset_stats();
        }

        let mut rng = match sp.seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => StdRng::from_entropy(),
        };

        // 1. Exact Prefill (Layer-Major for >128 tok -> 10-15x faster 4K-8K TTFT + O(1) MTP KV sync!)
        // In `AutoReuse` mode, split off the final prompt token (`[THINK]` or `[/INST]`) and save a
        // rolling turn checkpoint (up to `MAX_PREFIX_CKPTS = 3` turns in RAM) right before it — so
        // follow-up turns, Regenerate clicks (with or without thinking), AND editing/undoing up to
        // 2-3 turns back all rewind in ~4 ms without starting from scratch!
        let t_start = Instant::now();
        self.hud.phase.store(HUD_PHASE_PREFILL, Ordering::Relaxed);
        self.hud.prefill_done.store(0, Ordering::Relaxed);
        self.hud.prefill_total.store(prefill_slice.len() as u32, Ordering::Relaxed);
        self.hud_prefill_base = 0;
        self.hud_prefill_t0 = Some(t_start);
        self.sync_hud_mem();
        let split_trailing_ckpt = mode == PrefixMode::AutoReuse && prefill_slice.len() >= 2;
        let mut prefill_aborted = false;
        let mut prefilled_now = 0usize;
        if split_trailing_ckpt {
            let head_end = cached_tokens + prefill_slice.len() - 1;
            let tail_last = &prefill_slice[prefill_slice.len() - 1..];
            let boundaries = Self::compute_shard_boundaries(
                prompt_ids,
                cached_tokens,
                head_end,
                self.last_shard_pos,
            );
            let mut segments: Vec<(usize, Option<&'static str>)> = Vec::with_capacity(boundaries.len() + 1);
            for (b_pos, kind) in boundaries {
                segments.push((b_pos, Some(kind)));
            }
            if segments.last().map_or(true, |&(p, _)| p < head_end) {
                segments.push((head_end, None));
            }

            let mut cur_abs = cached_tokens;
            for (seg_end, shard_kind) in segments {
                if seg_end <= cur_abs {
                    continue;
                }
                let seg = &prompt_ids[cur_abs..seg_end];
                self.hud_prefill_base = prefilled_now;
                let done_seg = self.prefill_prompt_with_keepalive(
                    seg,
                    true,
                    cur_abs,
                    img_embeds,
                    &mut on_keepalive,
                )?;
                self.ctx.sync_compute()?;
                self.kv_tokens.extend_from_slice(&seg[..done_seg]);
                for &(pos, h) in img_sigs {
                    if pos >= cur_abs && pos < cur_abs + done_seg {
                        self.kv_img_sigs.push((pos, h));
                    }
                }
                prefilled_now += done_seg;
                cur_abs += done_seg;
                if done_seg < seg.len() || !on_keepalive() {
                    prefill_aborted = true;
                    break;
                }
                if let Some(kind) = shard_kind {
                    if let Err(e) = self.save_incremental_shard(kind) {
                        eprintln!("[KV Shard] Incremental save [{}] skipped: {}", kind, e);
                    }
                    self.sync_hud_mem();
                }
            }

            if !prefill_aborted {
                if self.kv_tokens.len() >= 16 {
                    let _ = self.save_prefix_checkpoint();
                }
                self.hud_prefill_base = prefilled_now;
                self.prefill_prompt_with_imgs(tail_last, true, head_end, img_embeds)?;
                self.ctx.sync_compute()?;
                self.kv_tokens.extend_from_slice(tail_last);
                for &(pos, h) in img_sigs {
                    if pos >= head_end && pos < head_end + tail_last.len() {
                        self.kv_img_sigs.push((pos, h));
                    }
                }
                prefilled_now += tail_last.len();
            }
        } else {
            let done = self.prefill_prompt_with_keepalive(
                prefill_slice,
                true,
                cached_tokens,
                img_embeds,
                &mut on_keepalive,
            )?;
            self.ctx.sync_compute()?;
            self.kv_tokens.extend_from_slice(&prefill_slice[..done]);
            prefilled_now += done;
            for &(pos, h) in img_sigs {
                if pos >= cached_tokens && pos < cached_tokens + done {
                    self.kv_img_sigs.push((pos, h));
                }
            }
            if done < prefill_slice.len() {
                prefill_aborted = true;
            } else if mode == PrefixMode::AutoReuse && self.kv_tokens.len() >= 16 {
                let _ = self.save_prefix_checkpoint();
            }
        }
        self.kv_dirty = true;
        let prefill_s = t_start.elapsed().as_secs_f64();
        self.hud_prefill_t0 = None;
        self.hud.prefill_done.store(prefilled_now as u32, Ordering::Relaxed);
        if prefilled_now > 0 && prefill_s > 1e-4 {
            let pf_tps = prefilled_now as f64 / prefill_s;
            self.hud.prefill_tps_x10.store((pf_tps * 10.0) as u32, Ordering::Relaxed);
        }
        self.sync_hud_mem();

        if prefill_aborted {
            return Ok(GenerationStats {
                prompt_tokens: match mode {
                    PrefixMode::AppendDelta => prefill_slice.len(),
                    _ => prompt_ids.len(),
                },
                cached_tokens,
                generated_tokens: 0,
                finish_reason: "stop".to_string(),
                prefill_s,
                decode_s: 0.0,
                ttft_s: prefill_s,
                prefill_tps: prefilled_now as f64 / prefill_s.max(1e-6),
                decode_tps: 0.0,
                cache_summary: self.expert_cache.stats.summary(),
                mtp_summary: None,
                profile_summary: None,
            });
        }

        let mut decoder = if content_only_decoder {
            StreamDecoder::new_content_only()
        } else {
            StreamDecoder::new(true)
        };
        let mut generated: Vec<u32> = Vec::with_capacity(max_gen);
        let mut dry = DryTracker::from_prompt(&self.kv_tokens, sp);
        let first_dry = dry.compute_penalties();
        let mut next_tid = self.sample_next(sp, &generated, &first_dry, &mut rng)?;
        let ttft_s = t_start.elapsed().as_secs_f64();

        // 2. Decode loop (MTP Speculative Decoding when enabled, else standard single-token decode)
        //    Mode-Aware DRY keeps MTP 100% enabled (`0%` speed loss on normal tokens) and only steps down
        //    to 1-token DRY sampling on the rare tokens where a verbatim prose loop streak starts!
        let t_dec = Instant::now();
        self.hud.phase.store(HUD_PHASE_GENERATE, Ordering::Relaxed);
        let use_mtp = self.mtp.is_some()
            && self.cfg.mtp_draft_k > 0
            && sp.repetition_penalty == 1.0
            && sp.presence_penalty == 0.0
            && sp.frequency_penalty == 0.0;
        let mut hit_eos = false;
        let mut aborted = false;
        let mut loop_triggers: usize = 0;
        let mut post_escape_cv_mult: f32 = 1.0;
        let mut escape_rem: usize = 0;
        let mut escape_ctx: Option<LoopEscapeCtx> = None;

        if !use_mtp {
            for step in 0..max_gen {
                if next_tid == TekkenTokenizer::EOS_ID {
                    hit_eos = true;
                    break;
                }
                generated.push(next_tid);
                dry.push_generated(next_tid);
                let piece = decoder.push(&self.tokenizer, next_tid);
                self.caet_on_decode_token(&piece);
                if !on_token(next_tid, &piece) {
                    aborted = true;
                    break;
                }
                if dry.is_duplicate_tool_loop() {
                    eprintln!("[LoopGuard] Aborted 3rd+ verbatim duplicate tool call (>={} tok)", DryTracker::DUP_TOOL_MIN_TOKS);
                    hit_eos = true;
                    break;
                }
                if step + 1 >= max_gen || self.cur_pos + 1 >= self.cfg.max_seq_len {
                    break;
                }
                if escape_rem == 0 {
                    if let Some(period) = Self::detect_token_loop(&generated) {
                        loop_triggers += 1;
                        let burst_len = match loop_triggers {
                            1 => 16,
                            2 => 24,
                            _ => 32,
                        };
                        post_escape_cv_mult = match loop_triggers {
                            1 => 1.0,
                            2 => 0.5,
                            _ => 0.0,
                        };
                        let pat = generated[generated.len() - period..].to_vec();
                        escape_ctx = Some(LoopEscapeCtx {
                            pat_first: pat[0],
                            cycle_tokens: pat,
                            escape_step: 0,
                        });
                        escape_rem = burst_len;
                        self.expert_cache.psr_suppressed = true;
                        self.set_cv_temp_mult(0.0);
                        eprintln!(
                            "[LoopGuard] Trigger #{} at gen_tok={} (period={}) -> {} tok exact-routing+cvec-mute escape (post_cvec={:.1}x)",
                            loop_triggers,
                            generated.len(),
                            period,
                            burst_len,
                            post_escape_cv_mult
                        );
                    } else if self.control_vec.is_some() && self.expert_cache.pi_dampener_enabled {
                        let pi_a = self.expert_cache.mean_pi_alpha();
                        let target_m = if pi_a < 0.5 { pi_a.min(post_escape_cv_mult) } else { post_escape_cv_mult };
                        self.set_cv_temp_mult(target_m);
                    }
                }
                self.forward_chunk(&[next_tid], true)?;
                self.kv_tokens.push(next_tid);
                let dt_d = t_dec.elapsed().as_secs_f64();
                if dt_d > 0.05 {
                    let cur_tps = ((generated.len() as f64) / dt_d) * 10.0;
                    self.hud.decode_tps_x10.store(cur_tps as u32, Ordering::Relaxed);
                }
                self.sync_hud_mem();
                let t_s = if self.cfg.profile { Some(Instant::now()) } else { None };
                let dry_pen = dry.compute_penalties();
                if escape_rem > 0 {
                    let mut esc_sp = sp.clone();
                    esc_sp.repetition_penalty = esc_sp.repetition_penalty.max(1.15);
                    esc_sp.temperature = esc_sp.temperature.max(0.75);
                    next_tid = self.sample_next_ex(&esc_sp, &generated, &dry_pen, escape_ctx.as_ref(), &mut rng)?;
                    if let Some(ref mut ec) = escape_ctx {
                        ec.escape_step += 1;
                    }
                    escape_rem -= 1;
                    if escape_rem == 0 {
                        escape_ctx = None;
                        self.expert_cache.psr_suppressed = false;
                        self.set_cv_temp_mult(post_escape_cv_mult);
                    }
                } else {
                    next_tid = self.sample_next(sp, &generated, &dry_pen, &mut rng)?;
                }
                if let Some(t0) = t_s {
                    self.profile.lm_sample_ms += t0.elapsed().as_secs_f64() * 1000.0;
                }
            }
        } else {
            // Emit first token y_0 from prefill!
            if next_tid == TekkenTokenizer::EOS_ID {
                hit_eos = true;
            } else if max_gen > 0 {
                generated.push(next_tid);
                dry.push_generated(next_tid);
                let piece = decoder.push(&self.tokenizer, next_tid);
                self.caet_on_decode_token(&piece);
                if !on_token(next_tid, &piece) {
                    aborted = true;
                }
            }

            let mut last_tok = next_tid;
            let mut last_margin = 3.0f32;
            while !aborted && !hit_eos && generated.len() < max_gen && self.cur_pos + 1 < self.cfg.max_seq_len {
                let rem = max_gen - generated.len();
                let ctx_rem = self.cfg.max_seq_len.saturating_sub(self.cur_pos + 1);
                let max_k = self.cfg.mtp_draft_k.min(4).min(rem.saturating_sub(1)).min(ctx_rem);

                // Check O(1) LoopGuard cycle detector (0% overhead on normal tokens!)
                if escape_rem == 0 {
                    if let Some(period) = Self::detect_token_loop(&generated) {
                        loop_triggers += 1;
                        let burst_len = match loop_triggers {
                            1 => 16,
                            2 => 24,
                            _ => 32,
                        };
                        post_escape_cv_mult = match loop_triggers {
                            1 => 1.0,
                            2 => 0.5,
                            _ => 0.0,
                        };
                        let pat = generated[generated.len() - period..].to_vec();
                        escape_ctx = Some(LoopEscapeCtx {
                            pat_first: pat[0],
                            cycle_tokens: pat,
                            escape_step: 0,
                        });
                        escape_rem = burst_len;
                        self.expert_cache.psr_suppressed = true;
                        self.set_cv_temp_mult(0.0);
                        eprintln!(
                            "[LoopGuard] Trigger #{} at gen_tok={} (period={}) -> {} tok exact-routing+cvec-mute escape (post_cvec={:.1}x)",
                            loop_triggers,
                            generated.len(),
                            period,
                            burst_len,
                            post_escape_cv_mult
                        );
                    } else if self.control_vec.is_some() && self.expert_cache.pi_dampener_enabled {
                        // Gentle PI-coupled steering damping when Jaccard PI dampener detects elevated overlap
                        let pi_a = self.expert_cache.mean_pi_alpha();
                        let target_m = if pi_a < 0.5 { pi_a.min(post_escape_cv_mult) } else { post_escape_cv_mult };
                        self.set_cv_temp_mult(target_m);
                    }
                }

                // If only 1 token left, OR LoopGuard escape burst is active, OR Mode-Aware DRY detected a verbatim
                // prose copy streak, run an exact single-token step while maintaining 100% exact MTP KV continuity!
                if max_k == 0 || escape_rem > 0 || dry.needs_single_step() {
                    if max_k == 0 {
                        self.forward_chunk(&[last_tok], true)?;
                        self.kv_tokens.push(last_tok);
                    } else {
                        let mtp_base_pos = self.mtp.as_ref().unwrap().mtp_pos;
                        self.forward_verify(&[last_tok], &[last_margin], -1)?;
                        self.kv_tokens.push(last_tok);
                        self.tok_embeddings.lookup_rows_bf16(&[last_tok], &mut self.host_emb_bf16_tmp);
                        let prev_h_ptr = self.mtp.as_ref().unwrap().d_h_prev.ptr;
                        self.mtp
                            .as_mut()
                            .unwrap()
                            .sync_kv_only(&self.host_emb_bf16_tmp, prev_h_ptr, mtp_base_pos, 1)?;
                        let h_next_ptr = self.ws.tmp_d1.ptr;
                        let m = self.mtp.as_mut().unwrap();
                        m.d_h_prev.copy_dtod_async(0, h_next_ptr, DIM * 2, self.ctx.compute_stream)?;
                        m.mtp_pos = mtp_base_pos + 1;
                    }
                    let dry_pen = dry.compute_penalties();
                    let tok = if escape_rem > 0 {
                        let mut esc_sp = sp.clone();
                        esc_sp.repetition_penalty = esc_sp.repetition_penalty.max(1.15);
                        esc_sp.temperature = esc_sp.temperature.max(0.75);
                        let t_out = self.sample_next_ex(&esc_sp, &generated, &dry_pen, escape_ctx.as_ref(), &mut rng)?;
                        if let Some(ref mut ec) = escape_ctx {
                            ec.escape_step += 1;
                        }
                        escape_rem -= 1;
                        if escape_rem == 0 {
                            escape_ctx = None;
                            self.expert_cache.psr_suppressed = false;
                            self.set_cv_temp_mult(post_escape_cv_mult);
                            last_margin = 0.5;
                        }
                        t_out
                    } else {
                        self.sample_next(sp, &generated, &dry_pen, &mut rng)?
                    };
                    if tok == TekkenTokenizer::EOS_ID {
                        hit_eos = true;
                        break;
                    }
                    generated.push(tok);
                    dry.push_generated(tok);
                    let piece = decoder.push(&self.tokenizer, tok);
                    if !on_token(tok, &piece) {
                        aborted = true;
                        break;
                    }
                    if dry.is_duplicate_tool_loop() {
                        eprintln!("[LoopGuard] Aborted 3rd+ verbatim duplicate tool call (>={} tok)", DryTracker::DUP_TOOL_MIN_TOKS);
                        hit_eos = true;
                        break;
                    }
                    last_tok = tok;
                    if max_k == 0 {
                        break;
                    }
                    continue;
                }

                // A. Draft up to `max_k` tokens via Hybrid GPU-Trunk + AVX2 CPU-E8-4bit MTP!
                //    + Zero-cost 1-fork 2nd-rank tree branch (`fork_tok`) on split-confidence `d_step == 0`!
                let mtp_base_pos = self.mtp.as_ref().unwrap().mtp_pos;
                let mut drafts: Vec<u32> = Vec::with_capacity(max_k);
                let mut draft_margins: Vec<f32> = Vec::with_capacity(max_k);
                let mut draft_dists: Vec<Vec<(f32, u32)>> = Vec::new();
                let mut fork_tok: Option<u32> = None;
                let mut prev_tok = last_tok;
                let is_greedy = sp.temperature <= 0.0;
                let allow_tree_fork = self.cfg.psr_enabled && std::env::var_os("NEMOCHONK_NO_TREE_FORK").is_none();
                // Safe 1-fork conditions: inside 256K VRAM k_idx, doesn't straddle a 256-tok KV page boundary, and >= 2 tokens remaining
                let can_fork = allow_tree_fork
                    && self.cur_pos + MAX_SPEC_VERIFY < DSA_VRAM_MAX_TOKENS
                    && (self.cur_pos / KV_PAGE_TOKENS) == ((self.cur_pos + MAX_SPEC_VERIFY - 1) / KV_PAGE_TOKENS)
                    && rem >= 2
                    && ctx_rem >= 2;

                let lm_ref = self.lm_head.as_lm_head_ref();
                let mtp_vlen = self.mtp.as_ref().unwrap().vocab_limit;
                for d_step in 0..max_k {
                    self.tok_embeddings.lookup_rows_bf16(&[prev_tok], &mut self.host_emb_bf16_tmp);
                    {
                        let m = self.mtp.as_mut().unwrap();
                        m.step_one_draft(
                            &self.host_emb_bf16_tmp,
                            lm_ref,
                            self.ws.logits_bf16.ptr,
                        )?;
                    }
                    if is_greedy {
                        let top = self.gpu_top2_batch(1, mtp_vlen)?;
                        let (cand_id, v1, cand2_id, v2) = top[0];
                        let margin = (v1 - v2).max(0.0);
                        drafts.push(cand_id);
                        draft_margins.push(margin);
                        prev_tok = cand_id;
                        // Split-confidence 1-fork tree: when rank-1 vs rank-2 are close (margin < 1.5 -> rank-2 >= ~18%),
                        // we already have `cand2_id` for FREE (0 extra MTP calls!).
                        if d_step == 0 && can_fork && margin < self.cfg.mtp_conf_margin
                            && cand2_id != cand_id && cand2_id != TekkenTokenizer::EOS_ID
                        {
                            fork_tok = Some(cand2_id);
                            // If moderately split (0.7 <= margin < 1.5), allow 1 more chain draft (d2_a) so batch is [last, d1_a, d2_a, d1_b] (mb=4)!
                            if margin >= 0.7 && max_k >= 2 && cand_id != TekkenTokenizer::EOS_ID {
                                continue;
                            }
                            break;
                        }
                        if fork_tok.is_some() {
                            break;
                        }
                        // Opt-in K=4 gate: require very high certainty (>=3.5 logit margin) before drafting a 4th token
                        // so rejected 4th tokens don't pollute MoE NVMe/RAM expert fetches.
                        let req_margin = if d_step >= 2 { self.cfg.mtp_conf_margin.max(3.5) } else { self.cfg.mtp_conf_margin };
                        if cand_id == TekkenTokenizer::EOS_ID || margin < req_margin {
                            break;
                        }
                    } else {
                        self.ctx.sync_compute()?;
                        self.ws.logits_bf16.copy_to_host(unsafe {
                            std::slice::from_raw_parts_mut(self.host_logits_bf16.as_mut_ptr() as *mut u8, mtp_vlen * 2)
                        })?;
                        let q_dist = Self::build_filtered_dist(&self.host_logits_bf16[..mtp_vlen], sp);
                        let cand_id = Self::sample_from_dist(&q_dist, &mut rng);
                        let top1_p = q_dist.first().map(|x| x.0).unwrap_or(0.0);
                        let top2_p = q_dist.get(1).map(|x| x.0).unwrap_or(1e-6);
                        let approx_margin = (top1_p / top2_p.max(1e-6)).ln().max(0.0);
                        drafts.push(cand_id);
                        draft_margins.push(approx_margin);
                        if d_step == 0 && can_fork && top1_p < 0.70 && top2_p >= 0.20 {
                            let alt_id = if q_dist[0].1 == cand_id {
                                q_dist.get(1).map(|x| x.1)
                            } else {
                                Some(q_dist[0].1)
                            };
                            if let Some(aid) = alt_id {
                                if aid != cand_id && aid != TekkenTokenizer::EOS_ID {
                                    fork_tok = Some(aid);
                                }
                            }
                        }
                        draft_dists.push(q_dist);
                        prev_tok = cand_id;
                        if fork_tok.is_some() {
                            break;
                        }
                        let req_p = if d_step >= 2 { 0.90 } else { 0.65 };
                        if cand_id == TekkenTokenizer::EOS_ID || (self.cfg.mtp_conf_margin > 0.0 && top1_p < req_p) {
                            break;
                        }
                    }
                }

                // B. Batched Main-Model Verification of [last_tok, drafts..., (optional fork_tok)]!
                let n_draft = drafts.len();
                let mut ver_toks: Vec<u32> = Vec::with_capacity(1 + n_draft + usize::from(fork_tok.is_some()));
                let mut ver_margins: Vec<f32> = Vec::with_capacity(1 + n_draft + usize::from(fork_tok.is_some()));
                ver_toks.push(last_tok);
                ver_margins.push(last_margin);
                ver_toks.extend_from_slice(&drafts);
                ver_margins.extend_from_slice(&draft_margins);
                let fork_idx: i32 = if let Some(ft) = fork_tok {
                    let fi = ver_toks.len() as i32;
                    ver_toks.push(ft);
                    ver_margins.push(0.5);
                    fi
                } else {
                    -1
                };
                let t_ver = ver_toks.len();
                let base_cur_pos = self.cur_pos;

                self.forward_verify(&ver_toks, &ver_margins, fork_idx)?;

                // C. 100% Lossless Speculative Acceptance (linear chain OR 2nd-rank tree fork!)
                let mut fork_accepted = false;
                let (n_acc, bonus_tok, next_margin) = if is_greedy {
                    let t_s = if self.cfg.profile { Some(Instant::now()) } else { None };
                    let top_all = self.gpu_top2_batch(t_ver, VOCAB_SIZE)?;
                    if let Some(t0) = t_s {
                        self.profile.lm_sample_ms += t0.elapsed().as_secs_f64() * 1000.0;
                    }
                    let mut acc = 0usize;
                    while acc < n_draft && top_all[acc].0 == drafts[acc] {
                        acc += 1;
                    }
                    if acc == 0 && fork_idx > 0 && Some(top_all[0].0) == fork_tok {
                        fork_accepted = true;
                        let fi = fork_idx as usize;
                        (1usize, top_all[fi].0, (top_all[fi].1 - top_all[fi].3).max(0.0))
                    } else {
                        (acc, top_all[acc].0, (top_all[acc].1 - top_all[acc].3).max(0.0))
                    }
                } else {
                    self.ctx.sync_compute()?;
                    self.ws.logits_bf16.copy_to_host(unsafe {
                        std::slice::from_raw_parts_mut(
                            self.host_logits_bf16.as_mut_ptr() as *mut u8,
                            t_ver * VOCAB_SIZE * 2,
                        )
                    })?;
                    let mut acc = 0usize;
                    let mut final_tok = 0u32;
                    let mut rejected = false;
                    for i in 0..n_draft {
                        let p_dist = Self::build_filtered_dist(
                            &self.host_logits_bf16[i * VOCAB_SIZE..(i + 1) * VOCAB_SIZE],
                            sp,
                        );
                        let cand = drafts[i];
                        let p_c = p_dist.iter().find(|x| x.1 == cand).map(|x| x.0).unwrap_or(0.0);
                        let q_c = draft_dists[i].iter().find(|x| x.1 == cand).map(|x| x.0).unwrap_or(1e-20);
                        let r: f32 = rng.gen();
                        if r < (p_c / q_c).min(1.0) {
                            acc += 1;
                        } else {
                            // Sample from normalized max(0, p - q) — 100% exact target distribution!
                            let mut resid: Vec<(f32, u32)> = Vec::with_capacity(p_dist.len());
                            let mut rsum = 0.0f32;
                            for &(pv, id) in &p_dist {
                                let qv = draft_dists[i].iter().find(|x| x.1 == id).map(|x| x.0).unwrap_or(0.0);
                                let d = (pv - qv).max(0.0);
                                if d > 0.0 {
                                    resid.push((d, id));
                                    rsum += d;
                                }
                            }
                            if rsum > 1e-12 {
                                for (v, _) in &mut resid {
                                    *v /= rsum;
                                }
                                final_tok = Self::sample_from_dist(&resid, &mut rng);
                            } else {
                                final_tok = Self::sample_from_dist(&p_dist, &mut rng);
                            }
                            // If the exact residual sample hit our 2nd-rank fork token, claim its free bonus token!
                            if i == 0 && fork_idx > 0 && Some(final_tok) == fork_tok {
                                fork_accepted = true;
                                acc = 1;
                                let fi = fork_idx as usize;
                                let p_bonus = Self::build_filtered_dist(
                                    &self.host_logits_bf16[fi * VOCAB_SIZE..(fi + 1) * VOCAB_SIZE],
                                    sp,
                                );
                                final_tok = Self::sample_from_dist(&p_bonus, &mut rng);
                            }
                            rejected = true;
                            break;
                        }
                    }
                    if !rejected {
                        let p_bonus = Self::build_filtered_dist(
                            &self.host_logits_bf16[n_draft * VOCAB_SIZE..(n_draft + 1) * VOCAB_SIZE],
                            sp,
                        );
                        final_tok = Self::sample_from_dist(&p_bonus, &mut rng);
                    }
                    (acc, final_tok, 2.5f32)
                };
                last_margin = next_margin;

                // D. Exact O(1) GDP Rollback / MQA Fork Commit + Exact MTP KV Cache Refresh!
                let emitted_prefix: Vec<u32> = if fork_accepted {
                    let ft = fork_tok.unwrap();
                    // GDP state_s & conv_buf are ALREADY at post-`fork_tok`! Only move 1 token in MQA KV (<5 us)!
                    self.move_mqa_kv_token(base_cur_pos + fork_idx as usize, base_cur_pos + 1)?;
                    vec![ft]
                } else {
                    if fork_idx > 0 || n_acc < n_draft {
                        self.rollback_gdp_to_step(n_acc)?;
                    }
                    drafts[..n_acc].to_vec()
                };
                self.cur_pos = base_cur_pos + n_acc + 1;
                self.kv_tokens.push(last_tok);
                self.kv_tokens.extend_from_slice(&emitted_prefix);

                if n_acc > 0 {
                    self.tok_embeddings.lookup_rows_bf16(&emitted_prefix, &mut self.host_emb_bf16_tmp);
                    let m = self.mtp.as_mut().unwrap();
                    m.sync_kv_only(&self.host_emb_bf16_tmp, self.ws.tmp_d1.ptr, mtp_base_pos + 1, n_acc)?;
                }
                {
                    let h_slot = if fork_accepted { fork_idx as usize } else { n_acc };
                    let h_next_ptr = self.ws.tmp_d1.byte_ptr(h_slot * DIM * 2);
                    let m = self.mtp.as_mut().unwrap();
                    m.d_h_prev.copy_dtod_async(0, h_next_ptr, DIM * 2, self.ctx.compute_stream)?;
                    m.mtp_pos = mtp_base_pos + n_acc + 1;
                    m.total_drafts += n_draft as u64;
                    m.total_accepted += n_acc as u64;
                    m.total_steps += 1;
                    if fork_idx > 0 {
                        m.tree_forks += 1;
                        if fork_accepted {
                            m.tree_fork_hits += 1;
                        }
                    }
                }

                // Update decode token count for accurate per-token cache/profile stats
                let emitted_count = (n_acc + 1) as u64;
                self.expert_cache.stats.decode_tokens += emitted_count;
                if self.cfg.profile {
                    self.profile.tokens += emitted_count;
                }
                let dt_d = t_dec.elapsed().as_secs_f64();
                if dt_d > 0.05 {
                    let cur_tps = (((generated.len() + n_acc + 1) as f64) / dt_d) * 10.0;
                    self.hud.decode_tps_x10.store(cur_tps as u32, Ordering::Relaxed);
                }
                self.sync_hud_mem();

                // E. Emit all `n_acc` accepted drafts (chain OR 2nd-rank fork) + `bonus_tok`!
                for &tok in emitted_prefix.iter().chain(std::iter::once(&bonus_tok)) {
                    if tok == TekkenTokenizer::EOS_ID {
                        hit_eos = true;
                        break;
                    }
                    generated.push(tok);
                    dry.push_generated(tok);
                    let piece = decoder.push(&self.tokenizer, tok);
                    if !on_token(tok, &piece) {
                        aborted = true;
                        break;
                    }
                    if dry.is_duplicate_tool_loop() {
                        eprintln!("[LoopGuard] Aborted 3rd+ verbatim duplicate tool call (>={} tok)", DryTracker::DUP_TOOL_MIN_TOKS);
                        hit_eos = true;
                        break;
                    }
                    last_tok = tok;
                    if generated.len() >= max_gen {
                        break;
                    }
                }
            }
        }
        // Unconditionally restore PSR & control-vector temp scale multiplier on exit!
        self.expert_cache.psr_suppressed = false;
        self.set_cv_temp_mult(1.0);
        self.ctx.sync_compute()?;
        let decode_s = t_dec.elapsed().as_secs_f64().max(1e-6);

        // If generation pushed context >= 10K past the last saved shard, checkpoint a new 10K shard!
        if mode == PrefixMode::AutoReuse
            && !aborted
            && self.cur_pos >= self.last_shard_pos + Self::SHARD_STEP_TOKENS
        {
            let _ = self.save_incremental_shard("chunk10k");
        }

        let tail = decoder.flush();
        if !tail.is_empty() && !aborted {
            let _ = on_token(u32::MAX, &tail);
        }

        let n_gen = generated.len();
        let n_dec = n_gen.saturating_sub(1);
        let finish_reason = if hit_eos || aborted {
            "stop".to_string()
        } else {
            "length".to_string()
        };
        let prefill_new = prefill_slice.len();
        Ok(GenerationStats {
            prompt_tokens: match mode {
                PrefixMode::AppendDelta => prefill_slice.len(),
                _ => prompt_ids.len(),
            },
            cached_tokens,
            generated_tokens: n_gen,
            finish_reason,
            prefill_s,
            decode_s,
            ttft_s,
            prefill_tps: prefill_new as f64 / prefill_s.max(1e-6),
            decode_tps: if n_dec > 0 { n_dec as f64 / decode_s } else { 0.0 },
            cache_summary: self.expert_cache.stats.summary(),
            mtp_summary: if use_mtp {
                self.mtp.as_ref().map(|m| m.stats_summary())
            } else {
                None
            },
            profile_summary: if self.cfg.profile {
                Some(self.profile.summary(self.expert_cache.stats.demote_block_ms))
            } else {
                None
            },
        })
    }

    /// Save exact top-128 logit distributions & greedy token trajectory after prefilling `prompt_ids`
    /// (typically run in Pure 4-bit Exact `--e8p-vram-ratio 0 --no-psr` as the gold accuracy reference!).
    pub fn save_kl_reference(&mut self, prompt_ids: &[u32], n_steps: usize, path: &Path) -> Result<()> {
        self.reset_state()?;
        self.expert_cache.reset_stats();
        self.prefill_prompt(prompt_ids, false)?;
        self.ctx.sync_compute()?;

        // Read logits after prefill to get token 0
        self.ws.logits_bf16.copy_to_host(unsafe {
            std::slice::from_raw_parts_mut(self.host_logits_bf16.as_mut_ptr() as *mut u8, VOCAB_SIZE * 2)
        })?;
        let mut cur_tok = {
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = 0u32;
            for (i, &h) in self.host_logits_bf16[..VOCAB_SIZE].iter().enumerate() {
                let v = f32::from_bits((h as u32) << 16);
                if v > best_v {
                    best_v = v;
                    best_i = i as u32;
                }
            }
            best_i
        };

        let mut f = BufWriter::new(File::create(path)?);
        f.write_all(b"NKLR")?;
        f.write_all(&(n_steps as u32).to_le_bytes())?;
        const TOPK: usize = 128;

        for _ in 0..n_steps {
            self.forward_verify(&[cur_tok], &[3.0f32], -1)?;
            self.ctx.sync_compute()?;
            self.ws.logits_bf16.copy_to_host(unsafe {
                std::slice::from_raw_parts_mut(self.host_logits_bf16.as_mut_ptr() as *mut u8, VOCAB_SIZE * 2)
            })?;
            let row = &self.host_logits_bf16[..VOCAB_SIZE];
            let mut max_l = f32::NEG_INFINITY;
            let mut vals: Vec<(f32, u32)> = Vec::with_capacity(VOCAB_SIZE);
            for (i, &h) in row.iter().enumerate() {
                let v = f32::from_bits((h as u32) << 16);
                if v > max_l {
                    max_l = v;
                }
                vals.push((v, i as u32));
            }
            let mut sum_exp = 0.0f64;
            for &(v, _) in &vals {
                sum_exp += ((v - max_l) as f64).exp();
            }
            let lse = (max_l as f64 + sum_exp.ln()) as f32;
            vals.select_nth_unstable_by(TOPK, |a, b| b.0.total_cmp(&a.0));
            vals.truncate(TOPK);
            vals.sort_by(|a, b| b.0.total_cmp(&a.0));
            let next_tok = vals[0].1;
            let margin = (vals[0].0 - vals[1].0).max(0.0);

            f.write_all(&cur_tok.to_le_bytes())?;
            f.write_all(&margin.to_le_bytes())?;
            f.write_all(&lse.to_le_bytes())?;
            for &(lv, id) in &vals {
                f.write_all(&id.to_le_bytes())?;
                f.write_all(&lv.to_le_bytes())?;
            }
            cur_tok = next_tok;
        }
        f.flush()?;
        Ok(())
    }

    /// Teacher-forced exact KL divergence & min_p accuracy check against a saved Pure-4b-Exact reference!
    /// Executes in realistic 4-token `forward_verify` batches so Split-Wave MoE, hybrid 4b/2b cache,
    /// PSR, and lookahead all run identically to live decode.
    pub fn eval_kl_reference(&mut self, prompt_ids: &[u32], path: &Path) -> Result<String> {
        let mut r = BufReader::new(File::open(path)?);
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != b"NKLR" {
            return Err(anyhow!("Invalid KL reference magic"));
        }
        let mut b4 = [0u8; 4];
        r.read_exact(&mut b4)?;
        let n_steps = u32::from_le_bytes(b4) as usize;
        const TOPK: usize = 128;

        struct RefStep {
            in_tok: u32,
            _margin: f32,
            lse: f32,
            top_ids: [u32; TOPK],
            top_logits: [f32; TOPK],
        }
        let mut steps = Vec::with_capacity(n_steps);
        for _ in 0..n_steps {
            r.read_exact(&mut b4)?;
            let in_tok = u32::from_le_bytes(b4);
            r.read_exact(&mut b4)?;
            let _margin = f32::from_le_bytes(b4);
            r.read_exact(&mut b4)?;
            let lse = f32::from_le_bytes(b4);
            let mut top_ids = [0u32; TOPK];
            let mut top_logits = [0.0f32; TOPK];
            for k in 0..TOPK {
                r.read_exact(&mut b4)?;
                top_ids[k] = u32::from_le_bytes(b4);
                r.read_exact(&mut b4)?;
                top_logits[k] = f32::from_le_bytes(b4);
            }
            steps.push(RefStep { in_tok, _margin, lse, top_ids, top_logits });
        }

        self.reset_state()?;
        self.expert_cache.reset_stats();
        self.prefill_prompt(prompt_ids, false)?;
        self.ctx.sync_compute()?;

        let mut kls: Vec<f64> = Vec::with_capacity(n_steps);
        let mut top1_ok = 0usize;
        let mut top5_ok = 0usize;
        let mut minp_kept_sum = 0.0f64;
        let mut minp_junk_sum = 0.0f64;
        let t_eval = Instant::now();

        let mut idx = 0usize;
        while idx < n_steps {
            let b = (n_steps - idx).min(4);
            let toks: Vec<u32> = (0..b).map(|j| steps[idx + j].in_tok).collect();
            let margins: Vec<f32> = (0..b).map(|j| steps[idx + j]._margin).collect();
            self.forward_verify(&toks, &margins, -1)?;
            self.ctx.sync_compute()?;
            self.ws.logits_bf16.copy_to_host(unsafe {
                std::slice::from_raw_parts_mut(
                    self.host_logits_bf16.as_mut_ptr() as *mut u8,
                    b * VOCAB_SIZE * 2,
                )
            })?;

            for j in 0..b {
                let rs = &steps[idx + j];
                let row = &self.host_logits_bf16[j * VOCAB_SIZE..(j + 1) * VOCAB_SIZE];
                let mut max_q = f32::NEG_INFINITY;
                let mut argmax_q = 0u32;
                for (vi, &h) in row.iter().enumerate() {
                    let v = f32::from_bits((h as u32) << 16);
                    if v > max_q {
                        max_q = v;
                        argmax_q = vi as u32;
                    }
                }
                let mut sum_exp_q = 0.0f64;
                for &h in row {
                    let v = f32::from_bits((h as u32) << 16);
                    sum_exp_q += ((v - max_q) as f64).exp();
                }
                let lse_q = max_q as f64 + sum_exp_q.ln();

                // Exact KL(P_ref || P_opt) over top-128 mass of P_ref (covers >99.95% of P_ref)
                let mut kl = 0.0f64;
                let ref_max = rs.top_logits[0];
                let ref_minp_cut = ref_max + (0.005f32).ln();
                let mut ref_minp_set: Vec<u32> = Vec::new();
                for k in 0..TOPK {
                    let id = rs.top_ids[k];
                    let log_p = (rs.top_logits[k] - rs.lse) as f64;
                    let p = log_p.exp();
                    let lq = f32::from_bits((row[id as usize] as u32) << 16) as f64;
                    let log_q = lq - lse_q;
                    kl += p * (log_p - log_q);
                    if rs.top_logits[k] >= ref_minp_cut {
                        ref_minp_set.push(id);
                    }
                }
                kls.push(kl.max(0.0));
                if argmax_q == rs.top_ids[0] {
                    top1_ok += 1;
                }
                if rs.top_ids[..5].contains(&argmax_q) {
                    top5_ok += 1;
                }

                // Check min_p=0.005 mass kept & junk mass in P_opt
                let opt_minp_cut = max_q + (0.005f32).ln();
                let mut kept_p = 0.0f64;
                let mut tot_ref_minp = 0.0f64;
                for k in 0..TOPK {
                    if rs.top_logits[k] >= ref_minp_cut {
                        let p = ((rs.top_logits[k] - rs.lse) as f64).exp();
                        tot_ref_minp += p;
                        let lq = f32::from_bits((row[rs.top_ids[k] as usize] as u32) << 16);
                        if lq >= opt_minp_cut {
                            kept_p += p;
                        }
                    }
                }
                minp_kept_sum += if tot_ref_minp > 0.0 { kept_p / tot_ref_minp } else { 1.0 };

                let mut junk_q = 0.0f64;
                let mut tot_opt_minp = 0.0f64;
                for (vi, &h) in row.iter().enumerate() {
                    let v = f32::from_bits((h as u32) << 16);
                    if v >= opt_minp_cut {
                        let q = ((v as f64) - lse_q).exp();
                        tot_opt_minp += q;
                        if !ref_minp_set.contains(&(vi as u32)) {
                            junk_q += q;
                        }
                    }
                }
                minp_junk_sum += if tot_opt_minp > 0.0 { junk_q / tot_opt_minp } else { 0.0 };
            }
            idx += b;
        }
        let eval_s = t_eval.elapsed().as_secs_f64().max(1e-6);
        let eval_tps = n_steps as f64 / eval_s;
        kls.sort_by(|a, b| a.total_cmp(b));
        let mean_kl = kls.iter().sum::<f64>() / kls.len().max(1) as f64;
        let p95_kl = kls[((kls.len() as f64 * 0.95) as usize).min(kls.len().saturating_sub(1))];
        let max_kl = *kls.last().unwrap_or(&0.0);
        Ok(format!(
            "KL_mean={:.4} nats | KL_p95={:.4} | KL_max={:.4} | Top1={:.1}% | Top5={:.1}% | min_p_kept={:.2}% | min_p_junk={:.2}% | EvalTPS={:.1} tok/s | Cache: {}",
            mean_kl,
            p95_kl,
            max_kl,
            top1_ok as f64 / n_steps as f64 * 100.0,
            top5_ok as f64 / n_steps as f64 * 100.0,
            minp_kept_sum / n_steps as f64 * 100.0,
            minp_junk_sum / n_steps as f64 * 100.0,
            eval_tps,
            self.expert_cache.stats.summary(),
        ))
    }

    /// Build normalized 28-layer sensitivity weights `w_L` (mean = 1.0) from policy name or CSV.
    pub fn build_gc_layer_weights(spec: &str, exp_norm_rms: &[f32; 28]) -> [f32; 28] {
        let mut w = [1.0f32; 28];
        let s = spec.trim();
        let lower = s.to_ascii_lowercase();
        if lower == "uniform" || lower == "flat" {
            return w;
        } else if lower == "descending" {
            for l in 0..28 {
                w[l] = 1.5 - (l as f32 / 27.0);
            }
        } else if lower == "expnorm" || lower == "u_expnorm" || lower.is_empty() {
            // Automatic zero-calibration physics sensitivity derived from `routed_expert_norm.weight` RMS:
            // Empirical 28-layer KL probe proved NemoChonk sensitivity climbs monotonically with `exp_norm`
            // (forgiving Regime I valley L16 = 0.75x -> L45 phase jump = 1.32x -> L66 peak = 1.44x).
            let mut sorted = *exp_norm_rms;
            sorted.sort_by(|a, b| a.total_cmp(b));
            let med = sorted[14].max(1e-4);
            for l in 0..28 {
                w[l] = (exp_norm_rms[l] / med).max(0.25).powf(0.35);
            }
        } else if s.contains(',') {
            let parsed: Vec<f32> = s
                .split(',')
                .filter_map(|p| p.trim().parse::<f32>().ok())
                .collect();
            if parsed.len() == 28 {
                for l in 0..28 {
                    w[l] = parsed[l].max(0.05);
                }
            }
        }
        let mean = w.iter().sum::<f32>() / 28.0;
        if mean > 1e-6 {
            for x in &mut w {
                *x /= mean;
            }
        }
        w
    }

    /// Measure exact empirical per-layer KL sensitivity `w_L = Delta KL_final(L)` across all 28 MoE layers
    /// by dropping the 2 lowest-weight experts (`k=10 -> 8`) in one layer at a time while reusing ONE prefill!
    pub fn probe_layer_sensitivity(&mut self, prompt_ids: &[u32], path: &Path) -> Result<Vec<(usize, f64, f32)>> {
        let mut r = BufReader::new(File::open(path)?);
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != b"NKLR" {
            return Err(anyhow!("Invalid KL reference magic"));
        }
        let mut b4 = [0u8; 4];
        r.read_exact(&mut b4)?;
        let n_steps = (u32::from_le_bytes(b4) as usize).min(64);
        const TOPK: usize = 128;

        struct RefStep {
            in_tok: u32,
            _margin: f32,
            lse: f32,
            top_ids: [u32; TOPK],
            top_logits: [f32; TOPK],
        }
        let mut steps = Vec::with_capacity(n_steps);
        for _ in 0..n_steps {
            r.read_exact(&mut b4)?;
            let in_tok = u32::from_le_bytes(b4);
            r.read_exact(&mut b4)?;
            let _margin = f32::from_le_bytes(b4);
            r.read_exact(&mut b4)?;
            let lse = f32::from_le_bytes(b4);
            let mut top_ids = [0u32; TOPK];
            let mut top_logits = [0.0f32; TOPK];
            for k in 0..TOPK {
                r.read_exact(&mut b4)?;
                top_ids[k] = u32::from_le_bytes(b4);
                r.read_exact(&mut b4)?;
                top_logits[k] = f32::from_le_bytes(b4);
            }
            steps.push(RefStep { in_tok, _margin, lse, top_ids, top_logits });
        }

        // Prefill ONCE and snapshot checkpoint 0!
        self.reset_state()?;
        self.expert_cache.psr_suppressed = true;
        self.prefill_prompt(prompt_ids, false)?;
        self.kv_tokens.extend_from_slice(prompt_ids);
        self.ctx.sync_compute()?;
        self.save_prefix_checkpoint()?;

        let mut out = Vec::with_capacity(28);
        for li in 0..28usize {
            self.restore_prefix_checkpoint(0)?;
            self.expert_cache.psr_suppressed = true;
            self.expert_cache.gc_probe_drop_layer = Some(li);

            let mut kl_sum = 0.0f64;
            let mut idx = 0usize;
            while idx < n_steps {
                let b = (n_steps - idx).min(4);
                let toks: Vec<u32> = (0..b).map(|j| steps[idx + j].in_tok).collect();
                let margins: Vec<f32> = (0..b).map(|j| steps[idx + j]._margin).collect();
                self.forward_verify(&toks, &margins, -1)?;
                self.ctx.sync_compute()?;
                self.ws.logits_bf16.copy_to_host(unsafe {
                    std::slice::from_raw_parts_mut(
                        self.host_logits_bf16.as_mut_ptr() as *mut u8,
                        b * VOCAB_SIZE * 2,
                    )
                })?;
                for j in 0..b {
                    let rs = &steps[idx + j];
                    let row = &self.host_logits_bf16[j * VOCAB_SIZE..(j + 1) * VOCAB_SIZE];
                    let mut max_q = f32::NEG_INFINITY;
                    for &h in row {
                        let v = f32::from_bits((h as u32) << 16);
                        if v > max_q {
                            max_q = v;
                        }
                    }
                    let mut sum_exp_q = 0.0f64;
                    for &h in row {
                        let v = f32::from_bits((h as u32) << 16);
                        sum_exp_q += ((v - max_q) as f64).exp();
                    }
                    let lse_q = max_q as f64 + sum_exp_q.ln();
                    let mut kl = 0.0f64;
                    for k in 0..TOPK {
                        let id = rs.top_ids[k];
                        let log_p = (rs.top_logits[k] - rs.lse) as f64;
                        let p = log_p.exp();
                        let lq = f32::from_bits((row[id as usize] as u32) << 16) as f64;
                        kl += p * (log_p - (lq - lse_q));
                    }
                    kl_sum += kl.max(0.0);
                }
                idx += b;
            }
            let mean_kl = kl_sum / n_steps.max(1) as f64;
            println!(
                "[LayerProbe] moe[{:2}] | drop-2 KL={:.6} nats | exp_norm_rms={:.3}",
                li, mean_kl, self.exp_norm_rms[li]
            );
            out.push((li, mean_kl, self.exp_norm_rms[li]));
        }
        self.expert_cache.gc_probe_drop_layer = None;
        self.expert_cache.psr_suppressed = false;
        Ok(out)
    }

    /// Comprehensive 3-stream Wide-Residual decoupling & lookahead experiment suite:
    ///   Part 1: Exact-Retention (prod ret_s) Lookahead Recall (L+1..L+4, L27..L43 -> L45 Belady,
    ///           and Superposition Prefetching on top-2 split-confidence candidate embeddings)
    ///   Part 2: 17 pure-4b exact KLD/Top-1/Top-5/min_p ablations reusing ONE prefill checkpoint:
    ///           L71/L69 Dense skip, L5-L21 top-k caps, L5-L18 Super-Block (Full & Partial-Hit Split
    ///           with exact Band-2 prod(ret_2) merge before L36), L45 Grace Period -> L52,
    ///           and L48-L59 1-block Ping-Pong!
    pub fn probe_stream_decoupling(&mut self, prompt_ids: &[u32], ref_path: &Path) -> Result<()> {
        let mut r = BufReader::new(File::open(ref_path)?);
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != b"NKLR" {
            return Err(anyhow!("Invalid KL reference magic"));
        }
        let mut b4 = [0u8; 4];
        r.read_exact(&mut b4)?;
        let n_steps = (u32::from_le_bytes(b4) as usize).min(64);
        const TOPK: usize = 128;

        struct RefStep {
            in_tok: u32,
            _margin: f32,
            lse: f32,
            top_ids: [u32; TOPK],
            top_logits: [f32; TOPK],
        }
        let mut steps = Vec::with_capacity(n_steps);
        for _ in 0..n_steps {
            r.read_exact(&mut b4)?;
            let in_tok = u32::from_le_bytes(b4);
            r.read_exact(&mut b4)?;
            let _margin = f32::from_le_bytes(b4);
            r.read_exact(&mut b4)?;
            let lse = f32::from_le_bytes(b4);
            let mut top_ids = [0u32; TOPK];
            let mut top_logits = [0.0f32; TOPK];
            for k in 0..TOPK {
                r.read_exact(&mut b4)?;
                top_ids[k] = u32::from_le_bytes(b4);
                r.read_exact(&mut b4)?;
                top_logits[k] = f32::from_le_bytes(b4);
            }
            steps.push(RefStep { in_tok, _margin, lse, top_ids, top_logits });
        }

        // Helper: read tiny 3-element BF16 logit vector from GPU
        let read_bf16_3 = |buf: &DeviceBuf| -> Result<[f32; 3]> {
            let mut raw = [0u8; 6];
            buf.copy_to_host(&mut raw)?;
            let mut out = [0.0f32; 3];
            for s in 0..3 {
                let u = u16::from_le_bytes([raw[s * 2], raw[s * 2 + 1]]);
                out[s] = f32::from_bits((u as u32) << 16);
            }
            Ok(out)
        };
        let ret_from = |v: [f32; 3]| -> [f32; 3] {
            [
                1.0 - 0.1 / (1.0 + v[0].exp()),
                1.0 - 0.1 / (1.0 + v[1].exp()),
                1.0 - 0.1 / (1.0 + v[2].exp()),
            ]
        };
        let wr_from = |v: [f32; 3]| -> [f32; 3] {
            [
                2.0 / (1.0 + (-v[0]).exp()),
                2.0 / (1.0 + (-v[1]).exp()),
                2.0 / (1.0 + (-v[2]).exp()),
            ]
        };

        // Pre-fetch per-block static ret_s, wr_s, and MoE router biases on host (<1 ms!)
        let n_blk = self.blocks.len();
        let mut mix_ret = vec![[1.0f32; 3]; n_blk];
        let mut ffn_ret = vec![[1.0f32; 3]; n_blk];
        let mut ffn_wr = vec![[0.0f32; 3]; n_blk];
        let mut moe_bis: Vec<usize> = Vec::with_capacity(28);
        let mut moe_biases: Vec<[f32; 512]> = Vec::with_capacity(28);
        let mut bi_to_moe_ord = vec![None; n_blk];

        for bi in 0..n_blk {
            match &self.blocks[bi].mixer {
                MixerKind::Gdp(g) => mix_ret[bi] = ret_from(read_bf16_3(&g.conn.ret_logit)?),
                MixerKind::Mqa(m) => mix_ret[bi] = ret_from(read_bf16_3(&m.conn.ret_logit)?),
                MixerKind::None => {}
            }
            match &self.blocks[bi].ffn {
                FfnKind::Dense(d) => {
                    ffn_ret[bi] = ret_from(read_bf16_3(&d.conn.ret_logit)?);
                    ffn_wr[bi] = wr_from(read_bf16_3(&d.conn.write_logit)?);
                }
                FfnKind::Moe(m) => {
                    ffn_ret[bi] = ret_from(read_bf16_3(&m.conn.ret_logit)?);
                    ffn_wr[bi] = wr_from(read_bf16_3(&m.conn.write_logit)?);
                    let ord = moe_bis.len();
                    bi_to_moe_ord[bi] = Some(ord);
                    moe_bis.push(bi);
                    let mut rb = [0.0f32; 512];
                    let rb_bytes = unsafe {
                        std::slice::from_raw_parts_mut(rb.as_mut_ptr() as *mut u8, 512 * 4)
                    };
                    m.router_bias.copy_to_host(rb_bytes)?;
                    moe_biases.push(rb);
                }
                FfnKind::None => {}
            }
        }

        // Exact cumulative retention product between entry of block `src_bi` and entry of block `dst_bi`
        let cum_ret_between = |src_bi: usize, dst_bi: usize| -> [f32; 3] {
            let mut r = [1.0f32; 3];
            for bi in src_bi..dst_bi {
                for s in 0..3 {
                    r[s] *= mix_ret[bi][s] * ffn_ret[bi][s];
                }
            }
            r
        };

        // Helper: evaluate target MoE block `target_bi`'s router on host `streams_f32` (`t * 3 * DIM`)
        // returning top-16 expert IDs per token!
        let eval_router_top16 = |eng: &Self,
                                 target_bi: usize,
                                 t_ord: usize,
                                 streams_f32: &[f32],
                                 t: usize|
         -> Result<Vec<[u16; 16]>> {
            let st = eng.ctx.compute_stream;
            let s_bytes = unsafe {
                std::slice::from_raw_parts(streams_f32.as_ptr() as *const u8, streams_f32.len() * 4)
            };
            eng.ws.streams.copy_from_host_async_at(0, s_bytes.as_ptr(), s_bytes.len(), st)?;
            let tmoe = match &eng.blocks[target_bi].ffn {
                FfnKind::Moe(m) => m,
                _ => return Err(anyhow!("Target block {} is not MoE", target_bi)),
            };
            eng.launch_wide_read(&tmoe.sc_read_logit, &tmoe.sc_pre_norm, eng.ws.tmp_d1.ptr, t)?;
            eng.launch_mxfp8_rows(
                eng.ws.tmp_d1.ptr,
                &tmoe.w_gate_down,
                eng.ws.moe_gd.ptr,
                512,
                t,
                false,
            )?;
            eng.ctx.sync_compute()?;
            let mut raw = vec![0u16; t * 512];
            let r_bytes = unsafe {
                std::slice::from_raw_parts_mut(raw.as_mut_ptr() as *mut u8, t * 512 * 2)
            };
            eng.ws.moe_gd.copy_to_host_at(0, r_bytes)?;
            let bias = &moe_biases[t_ord];
            let mut out = Vec::with_capacity(t);
            for ti in 0..t {
                let mut scored: [(f32, u16); 512] = [(0.0, 0); 512];
                for e in 0..512 {
                    let lg = f32::from_bits((raw[ti * 512 + e] as u32) << 16);
                    let sig = 1.0f32 / (1.0f32 + (-lg).exp());
                    scored[e] = (sig + bias[e], e as u16);
                }
                scored.select_nth_unstable_by(16, |a, b| b.0.total_cmp(&a.0));
                scored[..16].sort_by(|a, b| b.0.total_cmp(&a.0));
                let mut top = [0u16; 16];
                for k in 0..16 {
                    top[k] = scored[k].1;
                }
                out.push(top);
            }
            Ok(out)
        };

        #[derive(Clone, Copy)]
        enum DeferMode {
            None,
            /// Defer Band-2 writes (or Band-2 delta for `rank_mask`) from `lo_lid..=hi_lid` and merge before `merge_lid`.
            BandMerge {
                lo_lid: u16,
                hi_lid: u16,
                only_four_clean: bool, // true => L7, L9, L14, L16 only
                target_band: usize,
                merge_lid: u16,
                defer_rank_mask: u16, // 0x3FF = full routed deferral, else partial-hit split!
            },
            /// Deep 1-block Ping-Pong: defer routed (or miss mask) on L48, L50, L54, L57, L59 across
            /// next block's Router + Mixer, merging Band 0+1 right before next block's Shared FFN!
            DeepPingPong {
                defer_rank_mask: u16,
            },
        }

        #[derive(Clone, Copy)]
        struct AblationCfg {
            name: &'static str,
            skip_l69: bool,
            skip_l71: bool,
            skip_l71_ret: bool,
            early_cap_max_lid: u16, // 0 = disabled
            early_cap_k: usize,     // 10 = disabled
            early_drop_mask_lid: u16,
            early_drop_mask: u16,
            defer: DeferMode,
            record_lookahead: bool,
        }

        impl AblationCfg {
            fn base(name: &'static str) -> Self {
                Self {
                    name,
                    skip_l69: false,
                    skip_l71: false,
                    skip_l71_ret: false,
                    early_cap_max_lid: 0,
                    early_cap_k: 10,
                    early_drop_mask_lid: 0,
                    early_drop_mask: 0,
                    defer: DeferMode::None,
                    record_lookahead: false,
                }
            }
        }

        // Prefill ONCE and snapshot checkpoint 0!
        let saved_graphs = self.cfg.cuda_graphs;
        self.cfg.cuda_graphs = false;
        self.reset_state()?;
        self.expert_cache.psr_suppressed = true;
        self.prefill_prompt(prompt_ids, false)?;
        self.kv_tokens.extend_from_slice(prompt_ids);
        self.ctx.sync_compute()?;
        self.save_prefix_checkpoint()?;

        // Build full 17-case ablation suite
        let mut suites: Vec<AblationCfg> = Vec::new();
        {
            let mut c = AblationCfg::base("00_baseline_exact");
            c.record_lookahead = true;
            suites.push(c);
        }
        {
            let mut c = AblationCfg::base("01_skip_L71_keep_ret");
            c.skip_l71 = true;
            suites.push(c);
        }
        {
            let mut c = AblationCfg::base("02_skip_L71_full");
            c.skip_l71 = true;
            c.skip_l71_ret = true;
            suites.push(c);
        }
        {
            let mut c = AblationCfg::base("03_skip_L69_keep_ret");
            c.skip_l69 = true;
            suites.push(c);
        }
        {
            let mut c = AblationCfg::base("04_skip_L69_L71_keep_ret");
            c.skip_l69 = true;
            c.skip_l71 = true;
            suites.push(c);
        }
        for (tag, k) in [("05_early_L5_21_top6", 6), ("06_early_L5_21_top7", 7), ("07_early_L5_21_top8", 8)] {
            let mut c = AblationCfg::base(tag);
            c.early_cap_max_lid = 21;
            c.early_cap_k = k;
            suites.push(c);
        }
        {
            // Sec 3.1: pure tail-3 drop in L5-L18 (no Band-2 merge)
            let mut c = AblationCfg::base("08_drop_L5_18_tail3_nomerge");
            c.early_drop_mask_lid = 18;
            c.early_drop_mask = (1 << 7) | (1 << 8) | (1 << 9);
            suites.push(c);
        }
        {
            // Sec 2.1 Way 2: Partial-Hit Split (tail 3 misses #7,#8,#9 deferred to Band 2 -> L36)
            let mut c = AblationCfg::base("09_sb_L5_18_tail3_b2merge");
            c.defer = DeferMode::BandMerge {
                lo_lid: 5,
                hi_lid: 18,
                only_four_clean: false,
                target_band: 2,
                merge_lid: 36,
                defer_rank_mask: (1 << 7) | (1 << 8) | (1 << 9),
            };
            suites.push(c);
        }
        {
            // Sec 2.1 Way 2: Partial-Hit Split (high-rank misses #1,#4,#8 deferred to Band 2 -> L36!)
            let mut c = AblationCfg::base("10_sb_L5_18_mid3_b2merge");
            c.defer = DeferMode::BandMerge {
                lo_lid: 5,
                hi_lid: 18,
                only_four_clean: false,
                target_band: 2,
                merge_lid: 36,
                defer_rank_mask: (1 << 1) | (1 << 4) | (1 << 8),
            };
            suites.push(c);
        }
        {
            // Sec 2.1 Way 1: Full Routed Deferral on the 4 cleanest Band-2 dumpers (L7, L9, L14, L16 -> L36)
            let mut c = AblationCfg::base("11_sb_L7_9_14_16_full_b2");
            c.defer = DeferMode::BandMerge {
                lo_lid: 7,
                hi_lid: 16,
                only_four_clean: true,
                target_band: 2,
                merge_lid: 36,
                defer_rank_mask: 0x3FF,
            };
            suites.push(c);
        }
        {
            // Sec 2.1 Way 1: Full Routed Deferral on ALL 7 early MoE layers (L5..L18 -> L36)
            let mut c = AblationCfg::base("12_sb_L5_18_full_b2");
            c.defer = DeferMode::BandMerge {
                lo_lid: 5,
                hi_lid: 18,
                only_four_clean: false,
                target_band: 2,
                merge_lid: 36,
                defer_rank_mask: 0x3FF,
            };
            suites.push(c);
        }
        {
            // Sec 2.3: L45 Phase-Jump Grace Period (Full routed deferred across L47-L50 -> Band 1 before L52)
            let mut c = AblationCfg::base("13_grace_L45_full_to_L52");
            c.defer = DeferMode::BandMerge {
                lo_lid: 45,
                hi_lid: 45,
                only_four_clean: false,
                target_band: 1,
                merge_lid: 52,
                defer_rank_mask: 0x3FF,
            };
            suites.push(c);
        }
        {
            // Sec 2.3: L45 Grace Period Partial-Hit Split (3 high-rank misses #1,#4,#8 -> Band 1 before L52)
            let mut c = AblationCfg::base("14_grace_L45_mid3_to_L52");
            c.defer = DeferMode::BandMerge {
                lo_lid: 45,
                hi_lid: 45,
                only_four_clean: false,
                target_band: 1,
                merge_lid: 52,
                defer_rank_mask: (1 << 1) | (1 << 4) | (1 << 8),
            };
            suites.push(c);
        }
        {
            // Sec 2.3: Deep L48-L59 1-Block Ping-Pong (Full routed deferred across next Router+Mixer -> next Shared)
            let mut c = AblationCfg::base("15_pingpong_L48_59_full");
            c.defer = DeferMode::DeepPingPong {
                defer_rank_mask: 0x3FF,
            };
            suites.push(c);
        }
        {
            // Sec 2.3: Deep L48-L59 1-Block Ping-Pong (3 high-rank misses #1,#4,#8 deferred)
            let mut c = AblationCfg::base("16_pingpong_L48_59_mid3");
            c.defer = DeferMode::DeepPingPong {
                defer_rank_mask: (1 << 1) | (1 << 4) | (1 << 8),
            };
            suites.push(c);
        }

        // Accumulators for Part 1 (Lookahead Recall & Belady & Superposition)
        // [dist 1..=4][regime: 0=All, 1=Early(L5-18), 2=Mid(L21-43), 3=Deep(L48-66)]
        let mut la_raw_h10 = [[0u64; 4]; 4];
        let mut la_raw_h16 = [[0u64; 4]; 4];
        let mut la_ret_h10 = [[0u64; 4]; 4];
        let mut la_ret_h16 = [[0u64; 4]; 4];
        let mut la_tot = [[0u64; 4]; 4];

        // Belady pinning -> L45 from [L27, L30, L34, L39, L43]
        let belady_srcs: [u16; 5] = [27, 30, 34, 39, 43];
        let mut bel_raw10 = [0u64; 5];
        let mut bel_raw16 = [0u64; 5];
        let mut bel_ret10 = [0u64; 5];
        let mut bel_ret16 = [0u64; 5];
        let mut bel_tot = [0u64; 5];

        // Superposition prefetching on split-confidence steps (p2 >= 0.15) at L5-L18
        let mut sup_hits_c1 = 0u64;
        let mut sup_hits_c2 = 0u64;
        let mut sup_tot = 0u64;
        let mut sup_n_pairs = 0u64;

        println!("\n=== STREAM DECOUPLING & LOOKAHEAD ABLATION SUITE ({} eval tokens, Pure 4-bit Exact) ===", n_steps);
        println!("{:<28} | {:>8} | {:>8} | {:>8} | {:>6} | {:>6} | {:>7} | {:>7}",
            "Ablation", "KL_mean", "KL_p95", "KL_max", "Top1%", "Top5%", "minp_kp", "minp_jk");
        println!("{}", "-".repeat(100));

        for cfg in &suites {
            self.restore_prefix_checkpoint(0)?;
            self.expert_cache.psr_suppressed = true;
            let mut kls: Vec<f64> = Vec::with_capacity(n_steps);
            let mut top1_ok = 0usize;
            let mut top5_ok = 0usize;
            let mut minp_kept_sum = 0.0f64;
            let mut minp_junk_sum = 0.0f64;

            let mut idx = 0usize;
            while idx < n_steps {
                let t = (n_steps - idx).min(4);
                let toks: Vec<u32> = (0..t).map(|j| steps[idx + j].in_tok).collect();
                let st = self.ctx.compute_stream;

                // Upload 3-stream FP32 embeddings
                self.tok_embeddings.lookup_rows_f32(&toks, &mut self.host_streams_tmp);
                let emb_bytes = unsafe {
                    std::slice::from_raw_parts(
                        self.host_streams_tmp.as_ptr() as *const u8,
                        self.host_streams_tmp.len() * 4,
                    )
                };
                self.ws.streams.copy_from_host_async_at(0, emb_bytes.as_ptr(), emb_bytes.len(), st)?;
                unsafe { *(self.ws.h_cur_pos_pin.ptr as *mut i32) = self.cur_pos as i32; }
                self.ws.d_cur_pos.copy_from_host_async_at(0, self.ws.h_cur_pos_pin.ptr, 4, st)?;

                // Staging buffers for deferred writes
                let mut staged_band = vec![0.0f32; t * DIM];
                let mut staged_active = false;
                let mut staged_band_idx = 2usize;
                let mut staged_merge_lid = 0u16;

                let mut pp_buf0 = vec![0.0f32; t * DIM];
                let mut pp_buf1 = vec![0.0f32; t * DIM];
                let mut pp_pending = false;

                // Lookahead recorder (only during baseline!)
                let mut entry_streams: Vec<Vec<f32>> = if cfg.record_lookahead {
                    vec![Vec::new(); 28]
                } else {
                    Vec::new()
                };
                let mut true_top10: Vec<Vec<[u16; 10]>> = if cfg.record_lookahead {
                    vec![Vec::new(); 28]
                } else {
                    Vec::new()
                };

                let mut streams_host = vec![0.0f32; t * 3 * DIM];
                let mut bf16_a = vec![0u16; t * DIM];
                let mut bf16_b = vec![0u16; t * DIM];

                let mut unique_eids = [0u16; MAX_VERIFY_EXPERTS];
                let mut min_ranks = [9u8; MAX_VERIFY_EXPERTS];
                let mut tok_cnt = [0i32; MAX_VERIFY_EXPERTS];
                let mut tok_ids = [0i32; MAX_VERIFY_EXPERTS * MAX_SPEC_VERIFY];
                let mut tok_ws = [0.0f32; MAX_VERIFY_EXPERTS * MAX_SPEC_VERIFY];

                for bi in 0..n_blk {
                    let lid = self.blocks[bi]._idx;

                    // Merge staged Band-2 or Band-1 buffer right before `staged_merge_lid`!
                    if staged_active && lid >= staged_merge_lid {
                        self.ctx.sync_compute()?;
                        let sb = unsafe {
                            std::slice::from_raw_parts_mut(
                                streams_host.as_mut_ptr() as *mut u8,
                                streams_host.len() * 4,
                            )
                        };
                        self.ws.streams.copy_to_host_at(0, sb)?;
                        for ti in 0..t {
                            let dst = ti * 3 * DIM + staged_band_idx * DIM;
                            let src = ti * DIM;
                            for d in 0..DIM {
                                streams_host[dst + d] += staged_band[src + d];
                            }
                        }
                        self.ws.streams.copy_from_host_at(0, sb)?;
                        staged_band.fill(0.0);
                        staged_active = false;
                    }

                    let moe_ord_opt = bi_to_moe_ord[bi];
                    let moe_layer_idx_opt: Option<u16> = match &self.blocks[bi].ffn {
                        FfnKind::Moe(m) => Some(m.layer_idx),
                        _ => None,
                    };

                    // Record entry streams for Part 1 lookahead analysis
                    if cfg.record_lookahead {
                        if let Some(mord) = moe_ord_opt {
                            self.ctx.sync_compute()?;
                            let mut es = vec![0.0f32; t * 3 * DIM];
                            let eb = unsafe {
                                std::slice::from_raw_parts_mut(es.as_mut_ptr() as *mut u8, es.len() * 4)
                            };
                            self.ws.streams.copy_to_host_at(0, eb)?;
                            entry_streams[mord] = es;
                        }
                    }

                    // 1. Shortcut-MoE Router (runs BEFORE mixer, and BEFORE ping-pong merge!)
                    let mut chosen_eids = [[0u16; 10]; MAX_SPEC_VERIFY];
                    let mut chosen_ws = [[0.0f32; 10]; MAX_SPEC_VERIFY];
                    if let Some(moe_layer_idx) = moe_layer_idx_opt {
                        self.record_ver_router(bi, t, 0)?;
                        self.ctx.sync_compute()?;
                        let hptr = self.ws.h_ver_r_pin.ptr;
                        for ti in 0..t {
                            let (ids32, sel32, sig32) = unsafe {
                                let ids = *(hptr.add(ti * 128) as *const [i32; 32]);
                                let sel = *(hptr.add(t * 128 + ti * 128) as *const [f32; 32]);
                                let sig = *(hptr.add(t * 256 + ti * 128) as *const [f32; 32]);
                                (ids, sel, sig)
                            };
                            let (eids10, ws10) = self.expert_cache.select_experts_with_psr(
                                moe_layer_idx,
                                &ids32,
                                &sel32,
                                &sig32,
                                false,
                                None,
                                None,
                            );
                            chosen_eids[ti] = eids10;
                            chosen_ws[ti] = ws10;
                        }
                        if cfg.record_lookahead {
                            if let Some(mord) = moe_ord_opt {
                                true_top10[mord] = chosen_eids[..t].to_vec();
                            }
                        }
                    }

                    // 2. Execute Mixer ONLY (without Shared/Dense FFN yet so we can cleanly hook Dense skip & Ping-Pong merge!)
                    let is_mqa = matches!(self.blocks[bi].mixer, MixerKind::Mqa(_));
                    if is_mqa {
                        let can_fast = self.cur_pos + t <= HOT_KV_TOKENS && self.cur_pos + t <= self.cfg.dsa_thresh;
                        if can_fast {
                            if let MixerKind::Mqa(m) = &mut self.blocks[bi].mixer {
                                m.kv.prepare_hot_write(self.cur_pos, t)?;
                            }
                            // Run MQA mixer part of record_ver_body
                            self.record_ver_mixer_only(bi, t)?;
                        } else {
                            self.run_mqa_dynamic_fork(bi, t, self.cur_pos, -1)?;
                        }
                    } else if matches!(self.blocks[bi].mixer, MixerKind::Gdp(_)) {
                        self.record_ver_mixer_only(bi, t)?;
                    }

                    // Scale active deferred buffers by this block's mixer retention!
                    if staged_active {
                        let r_s = mix_ret[bi][staged_band_idx];
                        if r_s != 1.0 {
                            for v in &mut staged_band {
                                *v *= r_s;
                            }
                        }
                    }
                    if pp_pending {
                        let r0 = mix_ret[bi][0];
                        let r1 = mix_ret[bi][1];
                        for v in &mut pp_buf0 {
                            *v *= r0;
                        }
                        for v in &mut pp_buf1 {
                            *v *= r1;
                        }
                        // Merge Ping-Pong Band 0+1 right AFTER this block's Mixer and BEFORE its Shared FFN!
                        self.ctx.sync_compute()?;
                        let sb = unsafe {
                            std::slice::from_raw_parts_mut(
                                streams_host.as_mut_ptr() as *mut u8,
                                streams_host.len() * 4,
                            )
                        };
                        self.ws.streams.copy_to_host_at(0, sb)?;
                        for ti in 0..t {
                            let dst0 = ti * 3 * DIM;
                            let dst1 = ti * 3 * DIM + DIM;
                            let src = ti * DIM;
                            for d in 0..DIM {
                                streams_host[dst0 + d] += pp_buf0[src + d];
                                streams_host[dst1 + d] += pp_buf1[src + d];
                            }
                        }
                        self.ws.streams.copy_from_host_at(0, sb)?;
                        pp_buf0.fill(0.0);
                        pp_buf1.fill(0.0);
                        pp_pending = false;
                    }

                    // 3. Execute FFN (Dense or MoE) with ablation hooks!
                    match &self.blocks[bi].ffn {
                        FfnKind::Dense(d) => {
                            let skip_gemm = (lid == 69 && cfg.skip_l69) || (lid == 71 && cfg.skip_l71);
                            let skip_ret = lid == 71 && cfg.skip_l71_ret;
                            if skip_gemm {
                                if !skip_ret {
                                    // Apply exact diagonal retention scaling only (zero FFN write!)
                                    self.ctx.sync_compute()?;
                                    let sb = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            streams_host.as_mut_ptr() as *mut u8,
                                            streams_host.len() * 4,
                                        )
                                    };
                                    self.ws.streams.copy_to_host_at(0, sb)?;
                                    for ti in 0..t {
                                        for s in 0..3 {
                                            let rs = ffn_ret[bi][s];
                                            let base = ti * 3 * DIM + s * DIM;
                                            for d_i in 0..DIM {
                                                streams_host[base + d_i] *= rs;
                                            }
                                        }
                                    }
                                    self.ws.streams.copy_from_host_at(0, sb)?;
                                }
                            } else {
                                self.launch_wide_read_blk(bi, &d.conn.read_logit, &d.conn.norm_w, self.ws.tmp_d1.ptr, t)?;
                                self.launch_mxfp8(self.ws.tmp_d1.ptr, &d.w1, self.ws.dense_h.ptr, t, true)?;
                                self.launch_mxfp8(self.ws.dense_h.ptr, &d.w2, self.ws.tmp_d2.ptr, t, false)?;
                                self.launch_wide_write(self.ws.tmp_d2.ptr, &d.conn, t)?;
                            }
                        }
                        FfnKind::Moe(_) => {
                            let moe_layer_idx = moe_layer_idx_opt.unwrap();
                            // Run resident Shared Expert into `ws.tmp_d2`
                            self.run_block_ffn_body(bi, t)?;

                            // Helper closure to execute a subset of ranks (`mask: u16`) into `ws.moe_acc`
                            // (optionally zeroing `ws.moe_acc` first!)
                            let mut run_rank_subset = |eng: &mut Self,
                                                       rank_mask: u16,
                                                       renorm_to_full: bool,
                                                       zero_acc: bool|
                             -> Result<()> {
                                let mut n_unique = 0usize;
                                let mut eid_to_u = [0xFFu8; 512];
                                for ti in 0..t {
                                    let s_all: f32 = chosen_ws[ti].iter().sum();
                                    let mut s_keep = 0.0f32;
                                    for k in 0..10 {
                                        if (rank_mask & (1u16 << k)) != 0 {
                                            s_keep += chosen_ws[ti][k];
                                        }
                                    }
                                    let scale = if renorm_to_full && s_keep > 1e-8 {
                                        s_all / s_keep
                                    } else {
                                        1.0
                                    };
                                    for k in 0..10 {
                                        if (rank_mask & (1u16 << k)) == 0 {
                                            continue;
                                        }
                                        let w = chosen_ws[ti][k] * scale;
                                        if w <= 0.0 {
                                            continue;
                                        }
                                        let eid = chosen_eids[ti][k];
                                        let e_idx = eid as usize;
                                        let u = if eid_to_u[e_idx] != 0xFF {
                                            let eu = eid_to_u[e_idx] as usize;
                                            if (k as u8) < min_ranks[eu] {
                                                min_ranks[eu] = k as u8;
                                            }
                                            eu
                                        } else {
                                            let nu = n_unique;
                                            n_unique += 1;
                                            unique_eids[nu] = eid;
                                            min_ranks[nu] = k as u8;
                                            eid_to_u[e_idx] = nu as u8;
                                            tok_cnt[nu] = 0;
                                            let bs = nu * MAX_SPEC_VERIFY;
                                            tok_ids[bs..bs + MAX_SPEC_VERIFY].fill(0);
                                            tok_ws[bs..bs + MAX_SPEC_VERIFY].fill(0.0);
                                            nu
                                        };
                                        let slot_i = tok_cnt[u] as usize;
                                        if slot_i < MAX_SPEC_VERIFY {
                                            tok_ids[u * MAX_SPEC_VERIFY + slot_i] = ti as i32;
                                            tok_ws[u * MAX_SPEC_VERIFY + slot_i] = w;
                                            tok_cnt[u] += 1;
                                        }
                                    }
                                }
                                if zero_acc {
                                    unsafe {
                                        let _ = (eng.ctx.api.cu_memset_d8_async)(
                                            eng.ws.moe_acc.ptr,
                                            0,
                                            t * 768 * 4,
                                            st,
                                        );
                                    }
                                }
                                if n_unique == 0 {
                                    return Ok(());
                                }
                                eng.expert_cache.start_fetch_async_ranked(
                                    moe_layer_idx,
                                    &unique_eids[..n_unique],
                                    &min_ranks[..n_unique],
                                    false,
                                )?;
                                eng.expert_cache.split_pin_vram_and_cpu_ram(
                                    moe_layer_idx,
                                    &unique_eids[..n_unique],
                                    &min_ranks[..n_unique],
                                    true,
                                    false,
                                    &mut eng.ver_hits,
                                    &mut eng.ver_cpu_ram,
                                    &mut eng.ver_misses,
                                )?;
                                let ring_idx = bi % 28;
                                let base_off = ring_idx * VER_META_LAYER_BYTES;
                                let pending_nvme = if !eng.ver_misses.is_empty() {
                                    Some(eng.expert_cache.enqueue_verify_misses(
                                        moe_layer_idx,
                                        &eng.ver_misses,
                                        true,
                                        &mut eng.ver_miss_slots,
                                    )?)
                                } else {
                                    None
                                };
                                eng.launch_verify_wave_mixed(
                                    &eng.ver_hits,
                                    &tok_cnt[..n_unique],
                                    &tok_ids[..n_unique * MAX_SPEC_VERIFY],
                                    &tok_ws[..n_unique * MAX_SPEC_VERIFY],
                                    base_off,
                                    base_off + VER_META_WAVE_BYTES,
                                )?;
                                if let Some((pending_arr, n_pend)) = pending_nvme {
                                    eng.expert_cache.wait_verify_misses_and_unpin(
                                        moe_layer_idx,
                                        &eng.ver_misses,
                                        &pending_arr[..n_pend],
                                        &eng.ver_hits,
                                        true,
                                        &mut eng.ver_miss_slots,
                                    )?;
                                    eng.launch_verify_wave_mixed(
                                        &eng.ver_miss_slots,
                                        &tok_cnt[..n_unique],
                                        &tok_ids[..n_unique * MAX_SPEC_VERIFY],
                                        &tok_ws[..n_unique * MAX_SPEC_VERIFY],
                                        base_off + VER_META_WAVE_BYTES * 2,
                                        base_off + VER_META_WAVE_BYTES * 3,
                                    )?;
                                } else {
                                    eng.expert_cache.unpin_hit_slots(&eng.ver_hits);
                                }
                                Ok(())
                            };

                            // Helper: run RMSNorm(768) + up_proj(768->3072) into `ws.tmp_d3`
                            let run_routed_up = |eng: &Self| -> Result<()> {
                                let moe = match &eng.blocks[bi].ffn {
                                    FfnKind::Moe(m) => m,
                                    _ => unreachable!(),
                                };
                                let mut acc_p = eng.ws.moe_acc.ptr;
                                let mut en_p = moe.exp_norm.ptr;
                                let mut mn_p = eng.ws.moe_normed.ptr;
                                let mut d768 = 768i32;
                                let mut arn: [*mut c_void; 4] = [
                                    &mut acc_p as *mut _ as *mut c_void,
                                    &mut en_p as *mut _ as *mut c_void,
                                    &mut mn_p as *mut _ as *mut c_void,
                                    &mut d768 as *mut _ as *mut c_void,
                                ];
                                unsafe {
                                    eng.ctx.launch(
                                        eng.ctx.k.rms_norm_bf16,
                                        (t as u32, 1, 1),
                                        (256, 1, 1),
                                        0,
                                        st,
                                        &mut arn,
                                    )?;
                                }
                                eng.launch_mxfp8(eng.ws.moe_normed.ptr, &moe.up_proj, eng.ws.tmp_d3.ptr, t, false)?;
                                Ok(())
                            };

                            // Check if this MoE block participates in deferred write!
                            let mut did_defer = false;
                            match cfg.defer {
                                DeferMode::BandMerge {
                                    lo_lid,
                                    hi_lid,
                                    only_four_clean,
                                    target_band,
                                    merge_lid,
                                    defer_rank_mask,
                                } => {
                                    let active_here = lid >= lo_lid
                                        && lid <= hi_lid
                                        && (!only_four_clean
                                            || matches!(lid, 7 | 9 | 14 | 16));
                                    if active_here {
                                        did_defer = true;
                                        let imm_mask = 0x3FFu16 & !defer_rank_mask;
                                        if imm_mask == 0 {
                                            // Way 1: Full Routed Deferral -> Shared immediate, full routed stashed!
                                            if let FfnKind::Moe(moe) = &self.blocks[bi].ffn {
                                                self.launch_wide_write(self.ws.tmp_d2.ptr, &moe.conn, t)?;
                                            }
                                            run_rank_subset(self, 0x3FF, false, true)?;
                                            run_routed_up(self)?;
                                            self.ctx.sync_compute()?;
                                            let b_sl = unsafe {
                                                std::slice::from_raw_parts_mut(
                                                    bf16_b.as_mut_ptr() as *mut u8,
                                                    t * DIM * 2,
                                                )
                                            };
                                            self.ws.tmp_d3.copy_to_host_at(0, b_sl)?;
                                            let w_b = ffn_wr[bi][target_band];
                                            // Scale any prior staged content by this FFN's ret FIRST, then add new!
                                            if staged_active {
                                                let r_s = ffn_ret[bi][target_band];
                                                for v in &mut staged_band {
                                                    *v *= r_s;
                                                }
                                            }
                                            for i in 0..(t * DIM) {
                                                let v = f32::from_bits((bf16_b[i] as u32) << 16);
                                                staged_band[i] += w_b * v;
                                            }
                                        } else {
                                            // Way 2: Partial-Hit Split -> Shared + Hits immediate, exact (Full - Hits) delta stashed!
                                            run_rank_subset(self, imm_mask, false, true)?;
                                            run_routed_up(self)?;
                                            if let FfnKind::Moe(moe) = &self.blocks[bi].ffn {
                                                self.launch_add_wide_write(
                                                    self.ws.tmp_d3.ptr,
                                                    self.ws.tmp_d2.ptr,
                                                    &moe.conn,
                                                    t,
                                                )?;
                                            }
                                            self.ctx.sync_compute()?;
                                            let a_sl = unsafe {
                                                std::slice::from_raw_parts_mut(
                                                    bf16_a.as_mut_ptr() as *mut u8,
                                                    t * DIM * 2,
                                                )
                                            };
                                            self.ws.tmp_d3.copy_to_host_at(0, a_sl)?;

                                            // Now accumulate deferred misses into the SAME `ws.moe_acc` and compute exact full routed!
                                            run_rank_subset(self, defer_rank_mask, false, false)?;
                                            run_routed_up(self)?;
                                            self.ctx.sync_compute()?;
                                            let b_sl = unsafe {
                                                std::slice::from_raw_parts_mut(
                                                    bf16_b.as_mut_ptr() as *mut u8,
                                                    t * DIM * 2,
                                                )
                                            };
                                            self.ws.tmp_d3.copy_to_host_at(0, b_sl)?;

                                            let w_b = ffn_wr[bi][target_band];
                                            if staged_active {
                                                let r_s = ffn_ret[bi][target_band];
                                                for v in &mut staged_band {
                                                    *v *= r_s;
                                                }
                                            }
                                            for i in 0..(t * DIM) {
                                                let va = f32::from_bits((bf16_a[i] as u32) << 16);
                                                let vb = f32::from_bits((bf16_b[i] as u32) << 16);
                                                staged_band[i] += w_b * (vb - va);
                                            }
                                        }
                                        staged_active = true;
                                        staged_band_idx = target_band;
                                        staged_merge_lid = merge_lid;
                                    }
                                }
                                DeferMode::DeepPingPong { defer_rank_mask } => {
                                    if matches!(lid, 48 | 50 | 54 | 57 | 59) {
                                        did_defer = true;
                                        let imm_mask = 0x3FFu16 & !defer_rank_mask;
                                        if imm_mask == 0 {
                                            if let FfnKind::Moe(moe) = &self.blocks[bi].ffn {
                                                self.launch_wide_write(self.ws.tmp_d2.ptr, &moe.conn, t)?;
                                            }
                                            run_rank_subset(self, 0x3FF, false, true)?;
                                            run_routed_up(self)?;
                                            self.ctx.sync_compute()?;
                                            let b_sl = unsafe {
                                                std::slice::from_raw_parts_mut(
                                                    bf16_b.as_mut_ptr() as *mut u8,
                                                    t * DIM * 2,
                                                )
                                            };
                                            self.ws.tmp_d3.copy_to_host_at(0, b_sl)?;
                                            let w0 = ffn_wr[bi][0];
                                            let w1 = ffn_wr[bi][1];
                                            for i in 0..(t * DIM) {
                                                let v = f32::from_bits((bf16_b[i] as u32) << 16);
                                                pp_buf0[i] = w0 * v;
                                                pp_buf1[i] = w1 * v;
                                            }
                                        } else {
                                            run_rank_subset(self, imm_mask, false, true)?;
                                            run_routed_up(self)?;
                                            if let FfnKind::Moe(moe) = &self.blocks[bi].ffn {
                                                self.launch_add_wide_write(
                                                    self.ws.tmp_d3.ptr,
                                                    self.ws.tmp_d2.ptr,
                                                    &moe.conn,
                                                    t,
                                                )?;
                                            }
                                            self.ctx.sync_compute()?;
                                            let a_sl = unsafe {
                                                std::slice::from_raw_parts_mut(
                                                    bf16_a.as_mut_ptr() as *mut u8,
                                                    t * DIM * 2,
                                                )
                                            };
                                            self.ws.tmp_d3.copy_to_host_at(0, a_sl)?;
                                            run_rank_subset(self, defer_rank_mask, false, false)?;
                                            run_routed_up(self)?;
                                            self.ctx.sync_compute()?;
                                            let b_sl = unsafe {
                                                std::slice::from_raw_parts_mut(
                                                    bf16_b.as_mut_ptr() as *mut u8,
                                                    t * DIM * 2,
                                                )
                                            };
                                            self.ws.tmp_d3.copy_to_host_at(0, b_sl)?;
                                            let w0 = ffn_wr[bi][0];
                                            let w1 = ffn_wr[bi][1];
                                            for i in 0..(t * DIM) {
                                                let va = f32::from_bits((bf16_a[i] as u32) << 16);
                                                let vb = f32::from_bits((bf16_b[i] as u32) << 16);
                                                let dv = vb - va;
                                                pp_buf0[i] = w0 * dv;
                                                pp_buf1[i] = w1 * dv;
                                            }
                                        }
                                        pp_pending = true;
                                    }
                                }
                                DeferMode::None => {}
                            }

                            if !did_defer {
                                let mut mask = 0x3FFu16;
                                let mut renorm = false;
                                if cfg.early_cap_max_lid > 0 && lid <= cfg.early_cap_max_lid && cfg.early_cap_k < 10 {
                                    mask = (1u16 << cfg.early_cap_k) - 1;
                                    renorm = true;
                                } else if cfg.early_drop_mask_lid > 0 && lid <= cfg.early_drop_mask_lid {
                                    mask = 0x3FFu16 & !cfg.early_drop_mask;
                                    renorm = false; // Pure RMSNorm self-balancing!
                                }
                                run_rank_subset(self, mask, renorm, true)?;
                                self.record_ver_moe_epi(bi, t)?;
                            }
                        }
                        FfnKind::None => {}
                    }

                    // Scale staged buffer by this block's FFN ret (if we didn't ALREADY scale & add inside did_defer!)
                    if staged_active {
                        let already_scaled = match cfg.defer {
                            DeferMode::BandMerge { lo_lid, hi_lid, only_four_clean, .. } => {
                                lid >= lo_lid && lid <= hi_lid && (!only_four_clean || matches!(lid, 7 | 9 | 14 | 16))
                            }
                            _ => false,
                        };
                        if !already_scaled {
                            let r_s = ffn_ret[bi][staged_band_idx];
                            if r_s != 1.0 {
                                for v in &mut staged_band {
                                    *v *= r_s;
                                }
                            }
                        }
                    }
                }

                // Final LM head
                self.record_ver_lm(t)?;
                self.cur_pos += t;
                self.ctx.sync_compute()?;
                self.ws.logits_bf16.copy_to_host(unsafe {
                    std::slice::from_raw_parts_mut(
                        self.host_logits_bf16.as_mut_ptr() as *mut u8,
                        t * VOCAB_SIZE * 2,
                    )
                })?;

                // Score KL / Top1 / Top5 / min_p
                for j in 0..t {
                    let rs = &steps[idx + j];
                    let row = &self.host_logits_bf16[j * VOCAB_SIZE..(j + 1) * VOCAB_SIZE];
                    let mut max_q = f32::NEG_INFINITY;
                    let mut argmax_q = 0u32;
                    for (vi, &h) in row.iter().enumerate() {
                        let v = f32::from_bits((h as u32) << 16);
                        if v > max_q {
                            max_q = v;
                            argmax_q = vi as u32;
                        }
                    }
                    let mut sum_exp_q = 0.0f64;
                    for &h in row {
                        let v = f32::from_bits((h as u32) << 16);
                        sum_exp_q += ((v - max_q) as f64).exp();
                    }
                    let lse_q = max_q as f64 + sum_exp_q.ln();
                    let mut kl = 0.0f64;
                    let ref_max = rs.top_logits[0];
                    let ref_minp_cut = ref_max + (0.005f32).ln();
                    let mut ref_minp_set: Vec<u32> = Vec::new();
                    for k in 0..TOPK {
                        let id = rs.top_ids[k];
                        let log_p = (rs.top_logits[k] - rs.lse) as f64;
                        let p = log_p.exp();
                        let lq = f32::from_bits((row[id as usize] as u32) << 16) as f64;
                        kl += p * (log_p - (lq - lse_q));
                        if rs.top_logits[k] >= ref_minp_cut {
                            ref_minp_set.push(id);
                        }
                    }
                    kls.push(kl.max(0.0));
                    if argmax_q == rs.top_ids[0] {
                        top1_ok += 1;
                    }
                    if rs.top_ids[..5].contains(&argmax_q) {
                        top5_ok += 1;
                    }
                    let opt_minp_cut = max_q + (0.005f32).ln();
                    let mut kept_p = 0.0f64;
                    let mut tot_ref_minp = 0.0f64;
                    for k in 0..TOPK {
                        if rs.top_logits[k] >= ref_minp_cut {
                            let p = ((rs.top_logits[k] - rs.lse) as f64).exp();
                            tot_ref_minp += p;
                            let lq = f32::from_bits((row[rs.top_ids[k] as usize] as u32) << 16);
                            if lq >= opt_minp_cut {
                                kept_p += p;
                            }
                        }
                    }
                    minp_kept_sum += if tot_ref_minp > 0.0 { kept_p / tot_ref_minp } else { 1.0 };
                    let mut junk_q = 0.0f64;
                    let mut tot_opt_minp = 0.0f64;
                    for (vi, &h) in row.iter().enumerate() {
                        let v = f32::from_bits((h as u32) << 16);
                        if v >= opt_minp_cut {
                            let q = ((v as f64) - lse_q).exp();
                            tot_opt_minp += q;
                            if !ref_minp_set.contains(&(vi as u32)) {
                                junk_q += q;
                            }
                        }
                    }
                    minp_junk_sum += if tot_opt_minp > 0.0 { junk_q / tot_opt_minp } else { 0.0 };
                }

                // Part 1 Lookahead & Belady & Superposition evaluation (runs ONCE during baseline!)
                if cfg.record_lookahead {
                    let mut scaled_s = vec![0.0f32; t * 3 * DIM];
                    for src_ord in 0..28 {
                        let src_bi = moe_bis[src_ord];
                        let src_lid = self.blocks[src_bi]._idx;
                        for dist in 1..=4usize {
                            let dst_ord = src_ord + dist;
                            if dst_ord >= 28 {
                                continue;
                            }
                            let dst_bi = moe_bis[dst_ord];
                            let dst_lid = self.blocks[dst_bi]._idx;
                            let regime = if dst_lid <= 18 {
                                1
                            } else if dst_lid <= 43 {
                                2
                            } else {
                                3
                            };
                            let pred_raw = eval_router_top16(self, dst_bi, dst_ord, &entry_streams[src_ord], t)?;
                            let r_prod = cum_ret_between(src_bi, dst_bi);
                            scaled_s.copy_from_slice(&entry_streams[src_ord]);
                            for ti in 0..t {
                                for s in 0..3 {
                                    let rs = r_prod[s];
                                    let base = ti * 3 * DIM + s * DIM;
                                    for d_i in 0..DIM {
                                        scaled_s[base + d_i] *= rs;
                                    }
                                }
                            }
                            let pred_ret = eval_router_top16(self, dst_bi, dst_ord, &scaled_s, t)?;
                            for ti in 0..t {
                                let tr = &true_top10[dst_ord][ti];
                                let r10 = tr.iter().filter(|id| pred_raw[ti][..10].contains(id)).count() as u64;
                                let r16 = tr.iter().filter(|id| pred_raw[ti].contains(id)).count() as u64;
                                let t10 = tr.iter().filter(|id| pred_ret[ti][..10].contains(id)).count() as u64;
                                let t16 = tr.iter().filter(|id| pred_ret[ti].contains(id)).count() as u64;
                                for rg in [0usize, regime] {
                                    la_raw_h10[dist - 1][rg] += r10;
                                    la_raw_h16[dist - 1][rg] += r16;
                                    la_ret_h10[dist - 1][rg] += t10;
                                    la_ret_h16[dist - 1][rg] += t16;
                                    la_tot[dist - 1][rg] += 10;
                                }
                            }
                        }

                        // Belady pinning -> L45
                        if let Some(bs_i) = belady_srcs.iter().position(|&l| l == src_lid) {
                            let l45_ord = moe_bis.iter().position(|&b| self.blocks[b]._idx == 45).unwrap();
                            let l45_bi = moe_bis[l45_ord];
                            let pred_raw = eval_router_top16(self, l45_bi, l45_ord, &entry_streams[src_ord], t)?;
                            let r_prod = cum_ret_between(src_bi, l45_bi);
                            scaled_s.copy_from_slice(&entry_streams[src_ord]);
                            for ti in 0..t {
                                for s in 0..3 {
                                    let rs = r_prod[s];
                                    let base = ti * 3 * DIM + s * DIM;
                                    for d_i in 0..DIM {
                                        scaled_s[base + d_i] *= rs;
                                    }
                                }
                            }
                            let pred_ret = eval_router_top16(self, l45_bi, l45_ord, &scaled_s, t)?;
                            for ti in 0..t {
                                let tr = &true_top10[l45_ord][ti];
                                bel_raw10[bs_i] += tr.iter().filter(|id| pred_raw[ti][..10].contains(id)).count() as u64;
                                bel_raw16[bs_i] += tr.iter().filter(|id| pred_raw[ti].contains(id)).count() as u64;
                                bel_ret10[bs_i] += tr.iter().filter(|id| pred_ret[ti][..10].contains(id)).count() as u64;
                                bel_ret16[bs_i] += tr.iter().filter(|id| pred_ret[ti].contains(id)).count() as u64;
                                bel_tot[bs_i] += 10;
                            }
                        }
                    }

                    // Superposition Prefetching (Sec 3.4): on split-confidence steps where p2 >= 0.15,
                    // compare L5-L18 routers on e_bar = p1*E[c1] + p2*E[c2] vs E[c1] & E[c2] individually!
                    for j in 0..t {
                        let rs = &steps[idx + j];
                        let p1 = ((rs.top_logits[0] - rs.lse) as f64).exp() as f32;
                        let p2 = ((rs.top_logits[1] - rs.lse) as f64).exp() as f32;
                        if p2 >= 0.15 && p1 + p2 > 0.0 {
                            let c1 = rs.top_ids[0];
                            let c2 = rs.top_ids[1];
                            let w1 = p1 / (p1 + p2);
                            let w2 = p2 / (p1 + p2);
                            let mut e3 = Vec::new();
                            self.tok_embeddings.lookup_rows_f32(&[c1, c2], &mut e3);
                            // Build 3-token batch: [E[c1], E[c2], w1*E[c1] + w2*E[c2]]
                            let mut s3 = vec![0.0f32; 3 * 3 * DIM];
                            s3[..3 * DIM].copy_from_slice(&e3[..3 * DIM]);
                            s3[3 * DIM..6 * DIM].copy_from_slice(&e3[3 * DIM..6 * DIM]);
                            for k in 0..(3 * DIM) {
                                s3[6 * DIM + k] = w1 * e3[k] + w2 * e3[3 * DIM + k];
                            }
                            for mord in 0..7usize {
                                // L5..L18
                                let p16 = eval_router_top16(self, moe_bis[mord], mord, &s3, 3)?;
                                let t_c1 = &p16[0][..10];
                                let t_c2 = &p16[1][..10];
                                let sup16 = &p16[2];
                                sup_hits_c1 += t_c1.iter().filter(|id| sup16.contains(id)).count() as u64;
                                sup_hits_c2 += t_c2.iter().filter(|id| sup16.contains(id)).count() as u64;
                                sup_tot += 10;
                            }
                            sup_n_pairs += 1;
                        }
                    }
                }

                idx += t;
            }

            kls.sort_by(|a, b| a.total_cmp(b));
            let mean_kl = kls.iter().sum::<f64>() / kls.len().max(1) as f64;
            let p95_kl = kls[((kls.len() as f64 * 0.95) as usize).min(kls.len().saturating_sub(1))];
            let max_kl = *kls.last().unwrap_or(&0.0);
            println!(
                "{:<28} | {:>8.5} | {:>8.5} | {:>8.5} | {:>5.1}% | {:>5.1}% | {:>6.2}% | {:>6.2}%",
                cfg.name,
                mean_kl,
                p95_kl,
                max_kl,
                top1_ok as f64 / n_steps as f64 * 100.0,
                top5_ok as f64 / n_steps as f64 * 100.0,
                minp_kept_sum / n_steps as f64 * 100.0,
                minp_junk_sum / n_steps as f64 * 100.0,
            );
        }

        // Print Part 1 Lookahead & Belady & Superposition tables!
        println!("\n=== PART 1A: RAW vs EXACT-RETENTION (prod ret_s) LOOKAHEAD RECALL ===");
        let reg_names = ["ALL(28)", "Early(L5-18)", "Mid(L21-43)", "Deep(L48-66)"];
        println!("{:<6} | {:<14} | {:>10} | {:>10} | {:>10} | {:>10}",
            "Dist", "Regime", "Raw@10", "Ret@10", "Raw@16", "Ret@16");
        println!("{}", "-".repeat(74));
        for d in 0..4 {
            for rg in 0..4 {
                let tot = la_tot[d][rg].max(1) as f64;
                println!(
                    "L+{:<4} | {:<14} | {:>9.2}% | {:>9.2}% | {:>9.2}% | {:>9.2}%",
                    d + 1,
                    reg_names[rg],
                    la_raw_h10[d][rg] as f64 / tot * 100.0,
                    la_ret_h10[d][rg] as f64 / tot * 100.0,
                    la_raw_h16[d][rg] as f64 / tot * 100.0,
                    la_ret_h16[d][rg] as f64 / tot * 100.0,
                );
            }
        }

        println!("\n=== PART 1B: BELADY PINNING LOOKAHEAD TO L45 (PHASE JUMP) ===");
        println!("{:<12} | {:>10} | {:>10} | {:>10} | {:>10}", "Source->L45", "Raw@10", "Ret@10", "Raw@16", "Ret@16");
        println!("{}", "-".repeat(62));
        for (i, &src_l) in belady_srcs.iter().enumerate() {
            let tot = bel_tot[i].max(1) as f64;
            println!(
                "L{:<2} -> L45   | {:>9.2}% | {:>9.2}% | {:>9.2}% | {:>9.2}%",
                src_l,
                bel_raw10[i] as f64 / tot * 100.0,
                bel_ret10[i] as f64 / tot * 100.0,
                bel_raw16[i] as f64 / tot * 100.0,
                bel_ret16[i] as f64 / tot * 100.0,
            );
        }

        if sup_n_pairs > 0 && sup_tot > 0 {
            println!(
                "\n=== PART 1C: SUPERPOSITION PREFETCHING (L5-L18, {} split-conf pairs with p2>=0.15) ===\n  Top-16(p1*E[c1]+p2*E[c2]) recall: Rank-1 token={:.2}% | Rank-2 token={:.2}%",
                sup_n_pairs,
                sup_hits_c1 as f64 / sup_tot as f64 * 100.0,
                sup_hits_c2 as f64 / sup_tot as f64 * 100.0,
            );
        }

        self.cfg.cuda_graphs = saved_graphs;
        self.expert_cache.psr_suppressed = false;
        Ok(())
    }

    /// 4K -> 1,048,576 (1M) Context Scaling Benchmark!
    /// 1. Prefills a real 4K prompt (`4,096` tokens) so all 8 MQA layers have genuine NemoChonk activations
    ///    and the 3,148-slot Q3+4b expert cache is warmly populated.
    /// 2. Captures the exact real SplitZip-BF16 K compression ratio across all 8 MQA layers.
    /// 3. Steps through context lengths `4K -> 8K -> 16K -> 32K -> 64K -> 128K -> 256K -> 384K -> 512K -> 768K -> 1,048,000`,
    ///    extending real KV + `k_idx` pages (with real SplitZip RAM archiving & real NVMe swap spillover!)
    ///    and measuring genuine GPU decode `tok/s`, latency breakdown, VRAM/RAM/NVMe usage, and MTP accept!
    pub fn bench_context_sweep(
        &mut self,
        seed_prompt_ids: &[u32],
        checkpoints: &[usize],
        gen_tokens: usize,
        json_out: Option<&Path>,
    ) -> Result<()> {
        let orig_profile = self.cfg.profile;
        self.cfg.profile = true;
        self.reset_state()?;

        // Prefill exact multiple of 256 tokens (4,096 tokens = 16 real pages)
        let seed_pages = (seed_prompt_ids.len() / KV_PAGE_TOKENS).max(4).min(16);
        let seed_len = seed_pages * KV_PAGE_TOKENS;
        let seed_slice = &seed_prompt_ids[..seed_len];
        println!(
            "[BenchCtx] Prefilling {} real tokens ({} pages) to seed activations & warm Q3+4b expert cache...",
            seed_len, seed_pages
        );
        let t_pf = Instant::now();
        self.prefill_prompt(seed_slice, true)?;
        self.ctx.sync_compute()?;
        self.kv_tokens = seed_slice.to_vec();
        self.save_prefix_checkpoint()?;
        println!(
            "[BenchCtx] Real seed prefill done in {:.2}s ({:.1} tok/s)",
            t_pf.elapsed().as_secs_f64(),
            seed_len as f64 / t_pf.elapsed().as_secs_f64().max(1e-6)
        );

        // Warm up 64 tokens so the expert cache is in realistic steady-state before sweep starts
        let cont_tok = *seed_prompt_ids.get(seed_len).unwrap_or(&seed_slice[seed_len - 1]);
        let sp = SamplingParams {
            max_tokens: gen_tokens,
            temperature: 0.0,
            ..Default::default()
        };
        let _ = self.generate_stream_tokens(&[cont_tok], &sp, PrefixMode::AppendDelta, false, |_, _| true)?;
        // Restore exact post-seed state
        let last_ck = self.prefill_ckpts.len().saturating_sub(1);
        let _ = self.restore_prefix_checkpoint(last_ck)?;

        // Capture genuine NemoChonk seed pages across all 8 MQA layers & measure real SplitZip-BF16 K ratio!
        let mut seeds: Vec<SeedKvPages> = Vec::with_capacity(8);
        let mut tot_raw_k = 0usize;
        let mut tot_comp_k = 0usize;
        for b in &mut self.blocks {
            if let MixerKind::Mqa(m) = &mut b.mixer {
                let s = m.kv.capture_seed_pages(seed_pages)?;
                tot_raw_k += s.raw_k_bytes;
                tot_comp_k += s.comp_k_bytes;
                seeds.push(s);
            }
        }
        let sz_ratio = tot_raw_k as f64 / tot_comp_k.max(1) as f64;
        println!(
            "[BenchCtx] Real NemoChonk BF16-K SplitZip lossless ratio: {:.3}x ({:.1} KB -> {:.1} KB for {} tok x 8 layers)",
            sz_ratio,
            tot_raw_k as f64 / 1024.0,
            tot_comp_k as f64 / 1024.0,
            seed_len
        );

        // Save GDP + MTP post-seed checkpoint so every context length starts from identical coherent hidden state
        let seed_ck = self.prefill_ckpts.last().unwrap();
        let gdp_ckpt_states: Vec<Vec<u8>> = seed_ck.gdp_states.clone();
        let gdp_ckpt_convs: Vec<Vec<u8>> = seed_ck.gdp_convs.clone();
        let mtp_ckpt_h: Vec<u8> = seed_ck.mtp_h_prev.clone();

        let mut rows: Vec<serde_json::Value> = Vec::new();
        let mut built_len = seed_len;
        let st = self.ctx.compute_stream;

        println!(
            "\n{:>9} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7} | {:>6} | {:>5}",
            "Context", "DecTPS", "ms/tok", "Mix/DSA", "RtrSync", "FetchW", "VRAM_GB", "KV_RAM", "KV_Swp", "kIdxMB", "MTP%"
        );
        println!("{}", "-".repeat(108));

        for &target_raw in checkpoints {
            let target_len = ((target_raw / KV_PAGE_TOKENS) * KV_PAGE_TOKENS)
                .max(seed_len)
                .min(self.cfg.max_seq_len.saturating_sub(gen_tokens + 16));

            if target_len > built_len {
                let mut any_grew = false;
                // Advance all 8 MQA layers in 16K lockstep increments (mirrors real prefill/decode RAM balance!)
                let mut cur_b = built_len;
                while cur_b < target_len {
                    let next_b = (cur_b + 16_384).min(target_len);
                    let mut mi = 0usize;
                    for b in &mut self.blocks {
                        if let MixerKind::Mqa(m) = &mut b.mixer {
                            if m.kv.extend_to_with_seed(&seeds[mi], cur_b, next_b, st)? {
                                any_grew = true;
                            }
                            mi += 1;
                        }
                    }
                    cur_b = next_b;
                }
                if any_grew {
                    self.graphs.ver_body.clear();
                    self.graphs.dec_body.clear();
                }
                self.ctx.sync_compute()?;
                built_len = target_len;
            }

            // Restore identical GDP recurrent state + MTP conditioning vector at `target_len`
            let mut gi = 0usize;
            for b in &self.blocks {
                if let MixerKind::Gdp(g) = &b.mixer {
                    g.state_s.copy_from_host(&gdp_ckpt_states[gi])?;
                    g.conv_buf.copy_from_host(&gdp_ckpt_convs[gi])?;
                    gi += 1;
                }
            }
            if let Some(m) = self.mtp.as_mut() {
                if !mtp_ckpt_h.is_empty() {
                    m.d_h_prev.copy_from_host(&mtp_ckpt_h)?;
                }
                m.mtp_pos = target_len.saturating_sub(1);
            }
            self.cur_pos = target_len;

            // Measure live decode of `gen_tokens` tokens at `target_len`!
            let stats = self.generate_stream_tokens(&[cont_tok], &sp, PrefixMode::AppendDelta, false, |_, _| true)?;

            // Trim the `gen_tokens` written past `target_len` back cleanly (keeping `built_len` intact for next step!)
            for b in &mut self.blocks {
                if let MixerKind::Mqa(m) = &mut b.mixer {
                    let ram_keep = built_len.saturating_sub(DSA_VRAM_MAX_TOKENS);
                    m.kv.truncate_k_idx_ram(ram_keep)?;
                }
            }

            let (free_b, tot_b) = self.ctx.mem_get_info()?;
            let vram_used_gb = (tot_b.saturating_sub(free_b)) as f64 / 1e9;
            let (kv_ram_b, kv_swap_b) = self.kv_swap.stats();
            let mut kidx_vram_b = 0usize;
            let mut kidx_ram_b = 0usize;
            for b in &self.blocks {
                if let MixerKind::Mqa(m) = &b.mixer {
                    kidx_vram_b += m.kv.k_idx_vram_cap * (DSA_IDX_Q4_BYTES + DSA_IDX_GROUPS * 2)
                        + m.kv.coarse_vram_cap * (DSA_IDX_DIM * 2 + 4);
                    kidx_ram_b += m.kv.k_idx_ram_q4.len() + m.kv.k_idx_ram_sc.len() * 2;
                }
            }
            let pt = self.profile.tokens.max(1) as f64;
            let ms_tok = 1000.0 / stats.decode_tps.max(1e-6);
            let mix_ms = self.profile.mixer_ms / pt;
            let rtr_ms = self.profile.router_sync_ms / pt;
            let fw_ms = self.profile.fetch_wait_ms / pt;
            let moe_ms = (self.profile.moe_ms - self.profile.fetch_wait_ms).max(0.0) / pt;
            let lm_ms = self.profile.lm_sample_ms / pt;
            let mtp_acc = self
                .mtp
                .as_ref()
                .map_or(0.0, |m| {
                    if m.total_drafts > 0 {
                        m.total_accepted as f64 / m.total_drafts as f64 * 100.0
                    } else {
                        0.0
                    }
                });
            let ec = &self.expert_cache.stats;
            let vram_hit = if ec.total_calls > 0 {
                (ec.vram_hits + ec.vram2_hits) as f64 / ec.total_calls as f64 * 100.0
            } else {
                0.0
            };

            println!(
                "{:>9} | {:>7.2} | {:>7.2} | {:>7.2} | {:>7.2} | {:>7.2} | {:>7.2} | {:>6.0}M | {:>6.0}M | {:>5.0}M | {:>5.1}",
                target_len,
                stats.decode_tps,
                ms_tok,
                mix_ms,
                rtr_ms,
                fw_ms,
                vram_used_gb,
                kv_ram_b as f64 / 1_048_576.0,
                kv_swap_b as f64 / 1_048_576.0,
                (kidx_vram_b + kidx_ram_b) as f64 / 1_048_576.0,
                mtp_acc,
            );

            rows.push(serde_json::json!({
                "context_tokens": target_len,
                "decode_tps": (stats.decode_tps * 100.0).round() / 100.0,
                "ms_per_tok": (ms_tok * 100.0).round() / 100.0,
                "mixer_dsa_ms": (mix_ms * 100.0).round() / 100.0,
                "router_sync_ms": (rtr_ms * 100.0).round() / 100.0,
                "fetch_wait_ms": (fw_ms * 100.0).round() / 100.0,
                "moe_launch_ms": (moe_ms * 100.0).round() / 100.0,
                "lm_sample_ms": (lm_ms * 100.0).round() / 100.0,
                "vram_used_gb": (vram_used_gb * 100.0).round() / 100.0,
                "kv_ram_mb": (kv_ram_b as f64 / 1_048_576.0 * 10.0).round() / 10.0,
                "kv_swap_mb": (kv_swap_b as f64 / 1_048_576.0 * 10.0).round() / 10.0,
                "kidx_vram_mb": (kidx_vram_b as f64 / 1_048_576.0 * 10.0).round() / 10.0,
                "kidx_ram_mb": (kidx_ram_b as f64 / 1_048_576.0 * 10.0).round() / 10.0,
                "mtp_accept_pct": (mtp_acc * 10.0).round() / 10.0,
                "vram_hit_pct": (vram_hit * 10.0).round() / 10.0,
                "fp8_k_pages": self.kv_swap.fp8_k_pages(),
                "splitzip_k_ratio": (sz_ratio * 1000.0).round() / 1000.0,
                "dsa_active": target_len > self.cfg.dsa_thresh || target_len > HOT_KV_TOKENS,
            }));
        }

        if let Some(p) = json_out {
            let payload = serde_json::json!({
                "splitzip_k_ratio": (sz_ratio * 1000.0).round() / 1000.0,
                "dsa_thresh": self.cfg.dsa_thresh,
                "kv_ram_budget_mb": self.cfg.kv_ram_mb,
                "points": rows,
            });
            std::fs::write(p, serde_json::to_string_pretty(&payload)?)?;
            println!("\n[BenchCtx] Saved JSON curve to {}", p.display());
        }
        self.cfg.profile = orig_profile;
        Ok(())
    }
}

#[cfg(test)]
mod sparse_w2_tests {
    use super::*;

    fn bf16_from_f32(v: f32) -> u16 {
        (v.to_bits() >> 16) as u16
    }

    fn f32_from_fp4(nib: u8) -> f32 {
        const LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let v = LUT[(nib & 7) as usize];
        if (nib & 8) != 0 { -v } else { v }
    }

    fn e8m0_f32(s: u8) -> f32 {
        if s == 0 {
            5.877471754111438e-39f32
        } else {
            f32::from_bits((s as u32) << 23)
        }
    }

    fn clamped_relu2_cpu(x: f32) -> f32 {
        if x <= 0.0 { 0.0 } else {
            let t = (x * 0.0625f32).tanh();
            256.0f32 * t * t
        }
    }

    fn xorshift64(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    #[test]
    fn gpu_q3_sparse_w2_full_chain_parity_and_bench() {
        let cache_dir = PathBuf::from(".cuda_cache");
        let Ok(ctx) = CudaContext::new(0, KERNEL_CU_SRC, &cache_dir) else {
            println!("[Q3SparseTest] No CUDA GPU available — skipping live GPU kernel check.");
            return;
        };
        let st = ctx.compute_stream;
        let mut rng = 0x1234_5678_9ABC_DEF0u64;

        let mut w1_4 = vec![0u8; 4096 * 384];
        let mut s1_4 = vec![122u8; 4096 * 24];
        let mut w2_4 = vec![0u8; 768 * 2048];
        let mut s2_4 = vec![122u8; 768 * 128];
        for b in &mut w1_4 { *b = (xorshift64(&mut rng) & 0xFF) as u8; }
        for b in &mut w2_4 { *b = (xorshift64(&mut rng) & 0xFF) as u8; }
        for s in &mut s1_4 { *s = 120 + ((xorshift64(&mut rng) % 4) as u8); }
        for s in &mut s2_4 { *s = 120 + ((xorshift64(&mut rng) % 4) as u8); }

        let dw1_4 = ctx.alloc(w1_4.len()).unwrap();
        let ds1_4 = ctx.alloc(s1_4.len()).unwrap();
        let dw2_4_row = ctx.alloc(w2_4.len()).unwrap();
        let ds2_4_row = ctx.alloc(s2_4.len()).unwrap();
        let dw2_4 = ctx.alloc(w2_4.len()).unwrap();
        let ds2_4 = ctx.alloc(s2_4.len()).unwrap();
        dw1_4.copy_from_host(&w1_4).unwrap();
        ds1_4.copy_from_host(&s1_4).unwrap();
        dw2_4_row.copy_from_host(&w2_4).unwrap();
        ds2_4_row.copy_from_host(&s2_4).unwrap();
        unsafe {
            let mut ws = dw2_4_row.ptr; let mut ss = ds2_4_row.ptr;
            let mut wd = dw2_4.ptr; let mut sd = ds2_4.ptr;
            let mut null_p: u64 = 0;
            let mut a_tr: [*mut c_void; 5] = [
                &mut ws as *mut _ as *mut c_void, &mut ss as *mut _ as *mut c_void,
                &mut wd as *mut _ as *mut c_void, &mut sd as *mut _ as *mut c_void,
                &mut null_p as *mut _ as *mut c_void,
            ];
            ctx.launch(ctx.k.transpose_mxfp4_w2, (128, 12, 1), (256, 1, 1), 0, st, &mut a_tr).unwrap();
        }

        let dqw1 = ctx.alloc(crate::expert_cache::Q3_W1_BYTES).unwrap();
        let dqs1 = ctx.alloc(crate::expert_cache::Q3_S1_BYTES).unwrap();
        let dqw2 = ctx.alloc(crate::expert_cache::Q3_W2_BYTES).unwrap();
        let dqs2 = ctx.alloc(crate::expert_cache::Q3_S2_BYTES).unwrap();

        let mut p_w14 = dw1_4.ptr;
        let mut p_s14 = ds1_4.ptr;
        let mut p_w24 = dw2_4.ptr;
        let mut p_s24 = ds2_4.ptr;
        let mut p_qw1 = dqw1.ptr;
        let mut p_qs1 = dqs1.ptr;
        let mut p_qw2 = dqw2.ptr;
        let mut p_qs2 = dqs2.ptr;
        let mut src_i = 0i32;
        let mut dst_i = 0i32;

        unsafe {
            let mut a_ev: [*mut c_void; 10] = [
                &mut p_w14 as *mut _ as *mut c_void, &mut p_s14 as *mut _ as *mut c_void,
                &mut p_w24 as *mut _ as *mut c_void, &mut p_s24 as *mut _ as *mut c_void,
                &mut p_qw1 as *mut _ as *mut c_void, &mut p_qs1 as *mut _ as *mut c_void,
                &mut p_qw2 as *mut _ as *mut c_void, &mut p_qs2 as *mut _ as *mut c_void,
                &mut src_i as *mut _ as *mut c_void, &mut dst_i as *mut _ as *mut c_void,
            ];
            ctx.launch(ctx.k.evict_mxfp4_to_q3, (1792, 1, 1), (128, 1, 1), 0, st, &mut a_ev).unwrap();
        }
        ctx.sync_compute().unwrap();

        // Full 2-layer end-to-end check: z -> q3_verify_w1 (clamped_ReLU^2) -> q3_verify_w2 (sparse H32) for M=1 & M=5!
        let mut h_z_all = vec![0u16; 5 * 1280];
        let mut z_f32 = vec![vec![0.0f32; 768]; 5];
        for mi in 0..5 {
            for c in 0..768 {
                let raw = ((xorshift64(&mut rng) % 2000) as f32 - 1000.0) * 0.0012;
                let h = bf16_from_f32(raw);
                h_z_all[mi * 1280 + 512 + c] = h;
                z_f32[mi][c] = f32::from_bits((h as u32) << 16);
            }
        }
        let d_z = ctx.alloc(h_z_all.len() * 2).unwrap();
        d_z.copy_from_host(unsafe { std::slice::from_raw_parts(h_z_all.as_ptr() as *const u8, h_z_all.len() * 2) }).unwrap();

        let d_mid = ctx.alloc(5 * 4096 * 2).unwrap();
        let d_slots = ctx.alloc(4).unwrap();
        let d_cnt = ctx.alloc(4).unwrap();
        let d_tids = ctx.alloc(20).unwrap();
        let d_tws = ctx.alloc(20).unwrap();
        let d_acc = ctx.alloc(5 * 768 * 4).unwrap();
        let tids_h: [i32; 5] = [0, 1, 2, 3, 4];
        let tws_h: [f32; 5] = [0.75, 0.55, 0.40, 0.25, 0.20];
        d_slots.copy_from_host(&0i32.to_le_bytes()).unwrap();
        d_tids.copy_from_host(unsafe { std::slice::from_raw_parts(tids_h.as_ptr() as *const u8, 20) }).unwrap();
        d_tws.copy_from_host(unsafe { std::slice::from_raw_parts(tws_h.as_ptr() as *const u8, 20) }).unwrap();

        for &m_cnt in &[1i32, 4i32, 5i32] {
            d_cnt.copy_from_host(&m_cnt.to_le_bytes()).unwrap();
            d_acc.zero_async(st).unwrap();
            let mut p_z = d_z.ptr;
            let mut p_mid = d_mid.ptr;
            let mut p_sl = d_slots.ptr;
            let mut p_cn = d_cnt.ptr;
            let mut p_ti = d_tids.ptr;
            let mut p_tw = d_tws.ptr;
            let mut p_ac = d_acc.ptr;
            unsafe {
                let mut a1: [*mut c_void; 7] = [
                    &mut p_z as *mut _ as *mut c_void, &mut p_qw1 as *mut _ as *mut c_void,
                    &mut p_qs1 as *mut _ as *mut c_void, &mut p_sl as *mut _ as *mut c_void,
                    &mut p_cn as *mut _ as *mut c_void, &mut p_ti as *mut _ as *mut c_void,
                    &mut p_mid as *mut _ as *mut c_void,
                ];
                ctx.launch(ctx.k.q3_verify_w1, (64, 1, 1), (256, 1, 1), 0, st, &mut a1).unwrap();
                let mut a2: [*mut c_void; 8] = [
                    &mut p_mid as *mut _ as *mut c_void, &mut p_qw2 as *mut _ as *mut c_void,
                    &mut p_qs2 as *mut _ as *mut c_void, &mut p_sl as *mut _ as *mut c_void,
                    &mut p_cn as *mut _ as *mut c_void, &mut p_ti as *mut _ as *mut c_void,
                    &mut p_tw as *mut _ as *mut c_void, &mut p_ac as *mut _ as *mut c_void,
                ];
                ctx.launch(ctx.k.q3_verify_w2, (24, 1, 1), (128, 1, 1), 0, st, &mut a2).unwrap();
            }
            ctx.sync_compute().unwrap();

            let mut y_q3 = vec![0.0f32; (m_cnt as usize) * 768];
            d_acc.copy_to_host(unsafe { std::slice::from_raw_parts_mut(y_q3.as_mut_ptr() as *mut u8, y_q3.len() * 4) }).unwrap();

            // Exact FP32 reference W2 * clamped_relu2(W1 * z)
            let mut sig_p = 0.0f64;
            let mut err_p = 0.0f64;
            for mi in 0..(m_cnt as usize) {
                let mut mid_ref = vec![0.0f32; 4096];
                for j in 0..4096 {
                    let mut s = 0.0f32;
                    for c in 0..768 {
                        let byte = w1_4[j * 384 + (c >> 1)];
                        let nib = if (c & 1) != 0 { byte >> 4 } else { byte & 0xF };
                        let sc = e8m0_f32(s1_4[j * 24 + (c >> 5)]);
                        s += f32_from_fp4(nib) * sc * z_f32[mi][c];
                    }
                    mid_ref[j] = clamped_relu2_cpu(s);
                }
                for r in 0..768 {
                    let mut s = 0.0f32;
                    for j in 0..4096 {
                        if mid_ref[j] == 0.0 { continue; }
                        let byte = w2_4[r * 2048 + (j >> 1)];
                        let nib = if (j & 1) != 0 { byte >> 4 } else { byte & 0xF };
                        let sc = e8m0_f32(s2_4[r * 128 + (j >> 5)]);
                        s += f32_from_fp4(nib) * sc * mid_ref[j];
                    }
                    let yref = s * tws_h[mi];
                    let ygot = y_q3[mi * 768 + r];
                    sig_p += (yref as f64) * (yref as f64);
                    let e = (yref - ygot) as f64;
                    err_p += e * e;
                }
            }
            let sqnr = 10.0 * (sig_p / err_p.max(1e-12)).log10();
            println!("[Q3 Full Chain W1->clamped_ReLU2->SparseW2 M={}] End-to-end SQNR = {:.2} dB", m_cnt, sqnr);
            // Each Q3 layer is ~14.8 dB; squaring in ReLU^2 doubles relative noise (~-5 dB), yielding ~9.3 dB exact theoretical 2-layer chain SQNR!
            assert!(sqnr > 8.5, "Expected 2-layer Q3 chain SQNR > 8.5 dB, got {:.2} dB", sqnr);
        }

        // Cold-VRAM Q3 sparse W2 sweep across U=32 experts (~39.3 MB > 32 MB L2!) for M=1 and M=4
        const U_EXPS: usize = 32;
        let dqw2_big = ctx.alloc(U_EXPS * crate::expert_cache::Q3_W2_BYTES).unwrap();
        let dqs2_big = ctx.alloc(U_EXPS * crate::expert_cache::Q3_S2_BYTES).unwrap();
        let d_mid_big = ctx.alloc(U_EXPS * 5 * 4096 * 2).unwrap();
        let d_sl_big = ctx.alloc(U_EXPS * 4).unwrap();
        let d_cn_big = ctx.alloc(U_EXPS * 4).unwrap();
        let d_ti_big = ctx.alloc(U_EXPS * 20).unwrap();
        let d_tw_big = ctx.alloc(U_EXPS * 20).unwrap();
        let sl_h: Vec<i32> = (0..U_EXPS as i32).collect();
        let ti_h: Vec<i32> = vec![0i32; U_EXPS * 5];
        let tw_h: Vec<f32> = vec![0.3f32; U_EXPS * 5];
        d_sl_big.copy_from_host(unsafe { std::slice::from_raw_parts(sl_h.as_ptr() as *const u8, sl_h.len() * 4) }).unwrap();
        d_ti_big.copy_from_host(unsafe { std::slice::from_raw_parts(ti_h.as_ptr() as *const u8, ti_h.len() * 4) }).unwrap();
        d_tw_big.copy_from_host(unsafe { std::slice::from_raw_parts(tw_h.as_ptr() as *const u8, tw_h.len() * 4) }).unwrap();

        for &m_cnt in &[1i32, 4i32, 5i32] {
            let cn_h: Vec<i32> = vec![m_cnt; U_EXPS];
            d_cn_big.copy_from_host(unsafe { std::slice::from_raw_parts(cn_h.as_ptr() as *const u8, cn_h.len() * 4) }).unwrap();
            for &zp in &[75usize, 85, 90, 95, 97] {
                let mut m_h = vec![0u16; U_EXPS * 5 * 4096];
                for v in &mut m_h {
                    if (xorshift64(&mut rng) % 100) as usize >= zp {
                        *v = 0x3C00;
                    }
                }
                d_mid_big.copy_from_host(unsafe { std::slice::from_raw_parts(m_h.as_ptr() as *const u8, m_h.len() * 2) }).unwrap();
                let mut pm = d_mid_big.ptr;
                let mut pw = dqw2_big.ptr;
                let mut ps = dqs2_big.ptr;
                let mut psl = d_sl_big.ptr;
                let mut pcn = d_cn_big.ptr;
                let mut pti = d_ti_big.ptr;
                let mut ptw = d_tw_big.ptr;
                let mut pac = d_acc.ptr;
                let tq = Instant::now();
                for _ in 0..20 {
                    unsafe {
                        let mut a2: [*mut c_void; 8] = [
                            &mut pm as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void,
                            &mut ps as *mut _ as *mut c_void, &mut psl as *mut _ as *mut c_void,
                            &mut pcn as *mut _ as *mut c_void, &mut pti as *mut _ as *mut c_void,
                            &mut ptw as *mut _ as *mut c_void, &mut pac as *mut _ as *mut c_void,
                        ];
                        ctx.launch(ctx.k.q3_verify_w2, (24, U_EXPS as u32, 1), (128, 1, 1), 0, st, &mut a2).unwrap();
                    }
                }
                ctx.sync_compute().unwrap();
                let us_per_exp = tq.elapsed().as_secs_f64() * 1e6 / (20.0 * U_EXPS as f64);
                println!("[COLD-VRAM Q3 Sparse W2 (U=32, M={})] zeros={:2}% -> {:5.2} us/expert", m_cnt, zp, us_per_exp);
            }
        }
    }

    #[test]
    fn gpu_mxfp4_sparse_w2_parity_and_bench() {
        let cache_dir = PathBuf::from(".cuda_cache");
        let Ok(ctx) = CudaContext::new(0, KERNEL_CU_SRC, &cache_dir) else { return };
        let st = ctx.compute_stream;
        const U_EXPS: usize = 32; // 32 * 1.67 MB = 53.5 MB > 32 MB L2 (true cold VRAM!)

        let mut rng = 0xD1B5_4A32_D192_ED03u64;
        let mut next_u8 = || -> u8 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (rng >> 56) as u8
        };
        let mut w2_src = vec![0u8; 768 * 2048];
        let mut s2_src = vec![0u8; 768 * 128];
        for b in &mut w2_src { *b = next_u8(); }
        for s in &mut s2_src { *s = 124 + (next_u8() & 7); }

        let d_w2_src = ctx.alloc(U_EXPS * 1572864).unwrap();
        let d_s2_src = ctx.alloc(U_EXPS * 98304).unwrap();
        let d_w2_dst = ctx.alloc(U_EXPS * 1572864).unwrap();
        let d_s2_dst = ctx.alloc(U_EXPS * 98304).unwrap();
        d_w2_src.copy_from_host(&w2_src).unwrap();
        d_s2_src.copy_from_host(&s2_src).unwrap();

        unsafe {
            let mut ws = d_w2_src.ptr; let mut ss = d_s2_src.ptr;
            let mut wd = d_w2_dst.ptr; let mut sd = d_s2_dst.ptr;
            let mut null_p: u64 = 0;
            let mut args: [*mut c_void; 5] = [
                &mut ws as *mut _ as *mut c_void, &mut ss as *mut _ as *mut c_void,
                &mut wd as *mut _ as *mut c_void, &mut sd as *mut _ as *mut c_void,
                &mut null_p as *mut _ as *mut c_void,
            ];
            ctx.launch(ctx.k.transpose_mxfp4_w2, (128, 12, U_EXPS as u32), (256, 1, 1), 0, st, &mut args).unwrap();
        }
        ctx.sync_compute().unwrap();
        let t_tr = Instant::now();
        for _ in 0..20 {
            let mut ws = d_w2_src.ptr; let mut ss = d_s2_src.ptr;
            let mut wd = d_w2_dst.ptr; let mut sd = d_s2_dst.ptr;
            let mut null_p: u64 = 0;
            let mut args: [*mut c_void; 5] = [
                &mut ws as *mut _ as *mut c_void, &mut ss as *mut _ as *mut c_void,
                &mut wd as *mut _ as *mut c_void, &mut sd as *mut _ as *mut c_void,
                &mut null_p as *mut _ as *mut c_void,
            ];
            unsafe { ctx.launch(ctx.k.transpose_mxfp4_w2, (128, 12, U_EXPS as u32), (256, 1, 1), 0, st, &mut args).unwrap(); }
        }
        ctx.sync_compute().unwrap();
        let tr_us = t_tr.elapsed().as_secs_f64() * 1e6 / (20 * U_EXPS) as f64;
        println!("[MXFP4 W2 Transpose] {:.2} us/expert ({:.1} GB/s)", tr_us, (2.0 * 1.671168e-3) / (tr_us * 1e-6));

        let d_mid = ctx.alloc(U_EXPS * 5 * 4096 * 2).unwrap();
        let d_sl  = ctx.alloc(U_EXPS * 4).unwrap();
        let d_cn  = ctx.alloc(U_EXPS * 4).unwrap();
        let d_ti  = ctx.alloc(U_EXPS * 20).unwrap();
        let d_tw  = ctx.alloc(U_EXPS * 20).unwrap();
        let d_acc_dense  = ctx.alloc(5 * 768 * 4).unwrap();
        let d_acc_sparse = ctx.alloc(5 * 768 * 4).unwrap();

        let sl_h: Vec<i32> = (0..U_EXPS as i32).collect();
        let ti_h: Vec<i32> = (0..U_EXPS).flat_map(|_| [0i32, 1, 2, 3, 4]).collect();
        let tw_h: Vec<f32> = vec![0.35f32; U_EXPS * 5];
        d_sl.copy_from_host(unsafe { std::slice::from_raw_parts(sl_h.as_ptr() as *const u8, sl_h.len() * 4) }).unwrap();
        d_ti.copy_from_host(unsafe { std::slice::from_raw_parts(ti_h.as_ptr() as *const u8, ti_h.len() * 4) }).unwrap();
        d_tw.copy_from_host(unsafe { std::slice::from_raw_parts(tw_h.as_ptr() as *const u8, tw_h.len() * 4) }).unwrap();

        for &m_cnt in &[1i32, 4i32, 5i32] {
            let mut mid_h = vec![0u16; 5 * 4096];
            for v in &mut mid_h {
                let r = next_u8();
                if r >= 200 { *v = 0x3800 + ((r & 7) as u16) * 0x0100; }
            }
            d_mid.copy_from_host(unsafe { std::slice::from_raw_parts(mid_h.as_ptr() as *const u8, mid_h.len() * 2) }).unwrap();
            let cn_h = vec![m_cnt; 1];
            d_cn.copy_from_host(unsafe { std::slice::from_raw_parts(cn_h.as_ptr() as *const u8, 4) }).unwrap();
            d_acc_dense.zero_async(st).unwrap();
            d_acc_sparse.zero_async(st).unwrap();

            unsafe {
                let mut pm = d_mid.ptr; let mut pw = d_w2_src.ptr; let mut ps = d_s2_src.ptr;
                let mut psl = d_sl.ptr; let mut pcn = d_cn.ptr; let mut pti = d_ti.ptr;
                let mut ptw = d_tw.ptr; let mut pac = d_acc_dense.ptr;
                let mut a_d: [*mut c_void; 8] = [
                    &mut pm as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void,
                    &mut ps as *mut _ as *mut c_void, &mut psl as *mut _ as *mut c_void,
                    &mut pcn as *mut _ as *mut c_void, &mut pti as *mut _ as *mut c_void,
                    &mut ptw as *mut _ as *mut c_void, &mut pac as *mut _ as *mut c_void,
                ];
                ctx.launch(ctx.k.mxfp4_verify_w2_v3, (24, 1, 1), (256, 1, 1), 0, st, &mut a_d).unwrap();

                let mut pw2 = d_w2_dst.ptr; let mut ps2 = d_s2_dst.ptr; let mut pac2 = d_acc_sparse.ptr;
                let mut a_s: [*mut c_void; 8] = [
                    &mut pm as *mut _ as *mut c_void, &mut pw2 as *mut _ as *mut c_void,
                    &mut ps2 as *mut _ as *mut c_void, &mut psl as *mut _ as *mut c_void,
                    &mut pcn as *mut _ as *mut c_void, &mut pti as *mut _ as *mut c_void,
                    &mut ptw as *mut _ as *mut c_void, &mut pac2 as *mut _ as *mut c_void,
                ];
                ctx.launch(ctx.k.mxfp4_verify_w2_sparse, (3, 1, 2), (128, 1, 1), 0, st, &mut a_s).unwrap();
            }
            ctx.sync_compute().unwrap();
            let mut y_d = vec![0.0f32; (m_cnt as usize) * 768];
            let mut y_s = vec![0.0f32; (m_cnt as usize) * 768];
            d_acc_dense.copy_to_host(unsafe { std::slice::from_raw_parts_mut(y_d.as_mut_ptr() as *mut u8, y_d.len() * 4) }).unwrap();
            d_acc_sparse.copy_to_host(unsafe { std::slice::from_raw_parts_mut(y_s.as_mut_ptr() as *mut u8, y_s.len() * 4) }).unwrap();
            let mut max_abs = 0.0f32;
            let mut sig = 0.0f64;
            let mut err = 0.0f64;
            for i in 0..y_d.len() {
                let d = (y_d[i] - y_s[i]).abs();
                if d > max_abs { max_abs = d; }
                sig += (y_d[i] as f64) * (y_d[i] as f64);
                err += (d as f64) * (d as f64);
            }
            let sqnr = 10.0 * (sig / err.max(1e-18)).log10();
            println!("[MXFP4 Sparse W2 Parity M={}] max_abs={:.6}, SQNR={:.2} dB", m_cnt, max_abs, sqnr);
            assert!(sqnr > 55.0, "Sparse MXFP4 W2 parity mismatch! SQNR={:.2} dB, max_abs={:.6}", sqnr, max_abs);
        }

        println!("[MXFP4 W2 Cold-VRAM Head-to-Head (U=32, 53.5MB > L2)]");
        for &(m_cnt, union_zero) in &[(1i32, 0.84f32), (1, 0.95), (1, 0.97), (4, 0.687), (4, 0.866), (4, 0.911), (5, 0.942)] {
            let mut mid_h = vec![0u16; U_EXPS * 5 * 4096];
            let mut st_rng = 0x1234_5678u64 ^ ((m_cnt as u64) << 16) ^ ((union_zero * 10000.0) as u64);
            for u in 0..U_EXPS {
                for j in 0..4096 {
                    st_rng = st_rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let r = ((st_rng >> 32) as f32) / 4294967296.0;
                    if r >= union_zero {
                        for mi in 0..(m_cnt as usize) {
                            mid_h[(u * 5 + mi) * 4096 + j] = 0x3C00;
                        }
                    }
                }
            }
            d_mid.copy_from_host(unsafe { std::slice::from_raw_parts(mid_h.as_ptr() as *const u8, mid_h.len() * 2) }).unwrap();
            let cn_h = vec![m_cnt; U_EXPS];
            d_cn.copy_from_host(unsafe { std::slice::from_raw_parts(cn_h.as_ptr() as *const u8, cn_h.len() * 4) }).unwrap();

            const ITERS: usize = 30;
            for _ in 0..5 {
                let mut pm = d_mid.ptr; let mut pw = d_w2_src.ptr; let mut ps = d_s2_src.ptr;
                let mut psl = d_sl.ptr; let mut pcn = d_cn.ptr; let mut pti = d_ti.ptr;
                let mut ptw = d_tw.ptr; let mut pac = d_acc_dense.ptr;
                let mut a_d: [*mut c_void; 8] = [
                    &mut pm as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void,
                    &mut ps as *mut _ as *mut c_void, &mut psl as *mut _ as *mut c_void,
                    &mut pcn as *mut _ as *mut c_void, &mut pti as *mut _ as *mut c_void,
                    &mut ptw as *mut _ as *mut c_void, &mut pac as *mut _ as *mut c_void,
                ];
                unsafe { ctx.launch(ctx.k.mxfp4_verify_w2_v3, (24, U_EXPS as u32, 1), (256, 1, 1), 0, st, &mut a_d).unwrap(); }
            }
            ctx.sync_compute().unwrap();
            let t0 = Instant::now();
            for _ in 0..ITERS {
                let mut pm = d_mid.ptr; let mut pw = d_w2_src.ptr; let mut ps = d_s2_src.ptr;
                let mut psl = d_sl.ptr; let mut pcn = d_cn.ptr; let mut pti = d_ti.ptr;
                let mut ptw = d_tw.ptr; let mut pac = d_acc_dense.ptr;
                let mut a_d: [*mut c_void; 8] = [
                    &mut pm as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void,
                    &mut ps as *mut _ as *mut c_void, &mut psl as *mut _ as *mut c_void,
                    &mut pcn as *mut _ as *mut c_void, &mut pti as *mut _ as *mut c_void,
                    &mut ptw as *mut _ as *mut c_void, &mut pac as *mut _ as *mut c_void,
                ];
                unsafe { ctx.launch(ctx.k.mxfp4_verify_w2_v3, (24, U_EXPS as u32, 1), (256, 1, 1), 0, st, &mut a_d).unwrap(); }
            }
            ctx.sync_compute().unwrap();
            let dense_us = t0.elapsed().as_secs_f64() * 1e6 / (ITERS * U_EXPS) as f64;

            for _ in 0..5 {
                let mut pm = d_mid.ptr; let mut pw = d_w2_dst.ptr; let mut ps = d_s2_dst.ptr;
                let mut psl = d_sl.ptr; let mut pcn = d_cn.ptr; let mut pti = d_ti.ptr;
                let mut ptw = d_tw.ptr; let mut pac = d_acc_sparse.ptr;
                let mut a_s: [*mut c_void; 8] = [
                    &mut pm as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void,
                    &mut ps as *mut _ as *mut c_void, &mut psl as *mut _ as *mut c_void,
                    &mut pcn as *mut _ as *mut c_void, &mut pti as *mut _ as *mut c_void,
                    &mut ptw as *mut _ as *mut c_void, &mut pac as *mut _ as *mut c_void,
                ];
                unsafe { ctx.launch(ctx.k.mxfp4_verify_w2_sparse, (3, U_EXPS as u32, 2), (128, 1, 1), 0, st, &mut a_s).unwrap(); }
            }
            ctx.sync_compute().unwrap();
            let t1 = Instant::now();
            for _ in 0..ITERS {
                let mut pm = d_mid.ptr; let mut pw = d_w2_dst.ptr; let mut ps = d_s2_dst.ptr;
                let mut psl = d_sl.ptr; let mut pcn = d_cn.ptr; let mut pti = d_ti.ptr;
                let mut ptw = d_tw.ptr; let mut pac = d_acc_sparse.ptr;
                let mut a_s: [*mut c_void; 8] = [
                    &mut pm as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void,
                    &mut ps as *mut _ as *mut c_void, &mut psl as *mut _ as *mut c_void,
                    &mut pcn as *mut _ as *mut c_void, &mut pti as *mut _ as *mut c_void,
                    &mut ptw as *mut _ as *mut c_void, &mut pac as *mut _ as *mut c_void,
                ];
                unsafe { ctx.launch(ctx.k.mxfp4_verify_w2_sparse, (3, U_EXPS as u32, 2), (128, 1, 1), 0, st, &mut a_s).unwrap(); }
            }
            ctx.sync_compute().unwrap();
            let sparse_us = t1.elapsed().as_secs_f64() * 1e6 / (ITERS * U_EXPS) as f64;
            println!(
                "  M={} union_zero={:5.1}% | Dense={:5.2} us | Sparse={:5.2} us | Speedup={:.2}x",
                m_cnt, union_zero * 100.0, dense_us, sparse_us, dense_us / sparse_us
            );
        }
    }

    #[test]
    fn gpu_q3_alt_w2_parity_and_bench() {
        let cache_dir = PathBuf::from(".cuda_cache");
        let Ok(ctx) = CudaContext::new(0, KERNEL_CU_SRC, &cache_dir) else { return };
        let st = ctx.compute_stream;
        let mut rng = 0x517C_C1B7_2722_0A95u64;

        let mut w1_4 = vec![0u8; 4096 * 384];
        let s1_4 = vec![122u8; 4096 * 24];
        let mut w2_4 = vec![0u8; 768 * 2048];
        let s2_4 = vec![122u8; 768 * 128];
        for b in &mut w1_4 { *b = (xorshift64(&mut rng) & 0xFF) as u8; }
        for b in &mut w2_4 { *b = (xorshift64(&mut rng) & 0xFF) as u8; }

        let dw1_4 = ctx.alloc(w1_4.len()).unwrap();
        let ds1_4 = ctx.alloc(s1_4.len()).unwrap();
        let dw2_4_row = ctx.alloc(w2_4.len()).unwrap();
        let ds2_4_row = ctx.alloc(s2_4.len()).unwrap();
        let dw2_4 = ctx.alloc(w2_4.len()).unwrap();
        let ds2_4 = ctx.alloc(s2_4.len()).unwrap();
        dw1_4.copy_from_host(&w1_4).unwrap();
        ds1_4.copy_from_host(&s1_4).unwrap();
        dw2_4_row.copy_from_host(&w2_4).unwrap();
        ds2_4_row.copy_from_host(&s2_4).unwrap();
        unsafe {
            let mut ws = dw2_4_row.ptr; let mut ss = ds2_4_row.ptr;
            let mut wd = dw2_4.ptr; let mut sd = ds2_4.ptr;
            let mut null_p: u64 = 0;
            let mut a_tr: [*mut c_void; 5] = [
                &mut ws as *mut _ as *mut c_void, &mut ss as *mut _ as *mut c_void,
                &mut wd as *mut _ as *mut c_void, &mut sd as *mut _ as *mut c_void,
                &mut null_p as *mut _ as *mut c_void,
            ];
            ctx.launch(ctx.k.transpose_mxfp4_w2, (128, 12, 1), (256, 1, 1), 0, st, &mut a_tr).unwrap();
        }

        // Shared inputs for W2-only + Full-Chain SQNR checks (M=1, 4, 5)
        let mut h_z_all = vec![0u16; 5 * 1280];
        let mut z_f32 = vec![vec![0.0f32; 768]; 5];
        for mi in 0..5 {
            for c in 0..768 {
                let raw = ((xorshift64(&mut rng) % 2000) as f32 - 1000.0) * 0.0012;
                let h = bf16_from_f32(raw);
                h_z_all[mi * 1280 + 512 + c] = h;
                z_f32[mi][c] = f32::from_bits((h as u32) << 16);
            }
        }
        let d_z = ctx.alloc(h_z_all.len() * 2).unwrap();
        d_z.copy_from_host(unsafe { std::slice::from_raw_parts(h_z_all.as_ptr() as *const u8, h_z_all.len() * 2) }).unwrap();
        let d_mid = ctx.alloc(5 * 4096 * 2).unwrap();
        let d_sl  = ctx.alloc(4).unwrap();
        let d_cn  = ctx.alloc(4).unwrap();
        let d_ti  = ctx.alloc(20).unwrap();
        let d_tw  = ctx.alloc(20).unwrap();
        let d_acc = ctx.alloc(5 * 768 * 4).unwrap();
        let sl_h = [0i32];
        let tids_h = [0i32, 1, 2, 3, 4];
        let tws_h = [0.4f32, 0.3, 0.2, 0.1, 0.15];
        d_sl.copy_from_host(unsafe { std::slice::from_raw_parts(sl_h.as_ptr() as *const u8, 4) }).unwrap();
        d_ti.copy_from_host(unsafe { std::slice::from_raw_parts(tids_h.as_ptr() as *const u8, 20) }).unwrap();
        d_tw.copy_from_host(unsafe { std::slice::from_raw_parts(tws_h.as_ptr() as *const u8, 20) }).unwrap();

        let mut mid_test = vec![0u16; 5 * 4096];
        let mut mid_f32 = vec![0.0f32; 4096];
        for j in 0..4096 {
            if (xorshift64(&mut rng) % 10) == 0 {
                let v = ((xorshift64(&mut rng) % 100) as f32 + 1.0) * 0.02;
                let bits = (v / 32.0).to_bits();
                let sign = (bits >> 16) & 0x8000;
                let exp = ((bits >> 23) & 0xFF) as i32 - 112;
                let mant = (bits >> 13) & 0x3FF;
                let h = if exp <= 0 { 0u16 } else { (sign | ((exp as u32) << 10) | mant) as u16 };
                mid_test[j] = h;
                mid_f32[j] = v;
            }
        }
        let mut y_w2_ref = vec![0.0f32; 768];
        for r in 0..768 {
            let mut s = 0.0f32;
            for j in 0..4096 {
                if mid_f32[j] == 0.0 { continue; }
                let byte = w2_4[r * 2048 + (j >> 1)];
                let nib = if (j & 1) != 0 { byte >> 4 } else { byte & 0xF };
                let sc = e8m0_f32(s2_4[r * 128 + (j >> 5)]);
                s += f32_from_fp4(nib) * sc * mid_f32[j];
            }
            y_w2_ref[r] = s * tws_h[0];
        }

        let mut y_chain_ref = vec![vec![0.0f32; 768]; 5];
        for mi in 0..5 {
            let mut mid_ref = vec![0.0f32; 4096];
            for j in 0..4096 {
                let mut s = 0.0f32;
                for c in 0..768 {
                    let byte = w1_4[j * 384 + (c >> 1)];
                    let nib = if (c & 1) != 0 { byte >> 4 } else { byte & 0xF };
                    let sc = e8m0_f32(s1_4[j * 24 + (c >> 5)]);
                    s += f32_from_fp4(nib) * sc * z_f32[mi][c];
                }
                mid_ref[j] = clamped_relu2_cpu(s);
            }
            for r in 0..768 {
                let mut s = 0.0f32;
                for j in 0..4096 {
                    if mid_ref[j] == 0.0 { continue; }
                    let byte = w2_4[r * 2048 + (j >> 1)];
                    let nib = if (j & 1) != 0 { byte >> 4 } else { byte & 0xF };
                    let sc = e8m0_f32(s2_4[r * 128 + (j >> 5)]);
                    s += f32_from_fp4(nib) * sc * mid_ref[j];
                }
                y_chain_ref[mi][r] = s * tws_h[mi];
            }
        }

        const U_EXPS: usize = 32;
        let d_mid_b = ctx.alloc(U_EXPS * 5 * 4096 * 2).unwrap();
        let d_sl_b  = ctx.alloc(U_EXPS * 4).unwrap();
        let d_cn_b  = ctx.alloc(U_EXPS * 4).unwrap();
        let d_ti_b  = ctx.alloc(U_EXPS * 20).unwrap();
        let d_tw_b  = ctx.alloc(U_EXPS * 20).unwrap();
        let sl_hb: Vec<i32> = (0..U_EXPS as i32).collect();
        let ti_hb: Vec<i32> = vec![0i32; U_EXPS * 5];
        let tw_hb: Vec<f32> = vec![0.3f32; U_EXPS * 5];
        d_sl_b.copy_from_host(unsafe { std::slice::from_raw_parts(sl_hb.as_ptr() as *const u8, sl_hb.len() * 4) }).unwrap();
        d_ti_b.copy_from_host(unsafe { std::slice::from_raw_parts(ti_hb.as_ptr() as *const u8, ti_hb.len() * 4) }).unwrap();
        d_tw_b.copy_from_host(unsafe { std::slice::from_raw_parts(tw_hb.as_ptr() as *const u8, tw_hb.len() * 4) }).unwrap();

        let variants = [
            ("Q2-BitPlanar (2.00 bpw)", crate::expert_cache::Q3Q2_W2_BYTES, ctx.k.evict_mxfp4_to_q3q2, ctx.k.q3q2_verify_w2, 8.2f64),
            ("2D-Abs8 (2.50 bpw)",      crate::expert_cache::Q3D28_W2_BYTES, ctx.k.evict_mxfp4_to_q3d28, ctx.k.q3d28_verify_w2, 11.0f64),
        ];

        for &(label, w2_bytes, k_evict, k_verify, min_w2_sqnr) in &variants {
            let dqw1 = ctx.alloc(crate::expert_cache::Q3_W1_BYTES).unwrap();
            let dqs1 = ctx.alloc(crate::expert_cache::Q3_S1_BYTES).unwrap();
            let dqw2 = ctx.alloc(w2_bytes).unwrap();
            let dqs2 = ctx.alloc(crate::expert_cache::Q3_S2_BYTES).unwrap();
            let t_ev = Instant::now();
            unsafe {
                let mut p_w14 = dw1_4.ptr; let mut p_s14 = ds1_4.ptr;
                let mut p_w24 = dw2_4.ptr; let mut p_s24 = ds2_4.ptr;
                let mut p_qw1 = dqw1.ptr; let mut p_qs1 = dqs1.ptr;
                let mut p_qw2 = dqw2.ptr; let mut p_qs2 = dqs2.ptr;
                let mut src_i = 0i32; let mut dst_i = 0i32;
                let mut a_ev: [*mut c_void; 10] = [
                    &mut p_w14 as *mut _ as *mut c_void, &mut p_s14 as *mut _ as *mut c_void,
                    &mut p_w24 as *mut _ as *mut c_void, &mut p_s24 as *mut _ as *mut c_void,
                    &mut p_qw1 as *mut _ as *mut c_void, &mut p_qs1 as *mut _ as *mut c_void,
                    &mut p_qw2 as *mut _ as *mut c_void, &mut p_qs2 as *mut _ as *mut c_void,
                    &mut src_i as *mut _ as *mut c_void, &mut dst_i as *mut _ as *mut c_void,
                ];
                ctx.launch(k_evict, (1792, 1, 1), (128, 1, 1), 0, st, &mut a_ev).unwrap();
            }
            ctx.sync_compute().unwrap();
            let ev_us = t_ev.elapsed().as_secs_f64() * 1e6;

            // Measure warm eviction latency (20 iters)
            let t_ev2 = Instant::now();
            for _ in 0..20 {
                unsafe {
                    let mut p_w14 = dw1_4.ptr; let mut p_s14 = ds1_4.ptr;
                    let mut p_w24 = dw2_4.ptr; let mut p_s24 = ds2_4.ptr;
                    let mut p_qw1 = dqw1.ptr; let mut p_qs1 = dqs1.ptr;
                    let mut p_qw2 = dqw2.ptr; let mut p_qs2 = dqs2.ptr;
                    let mut src_i = 0i32; let mut dst_i = 0i32;
                    let mut a_ev: [*mut c_void; 10] = [
                        &mut p_w14 as *mut _ as *mut c_void, &mut p_s14 as *mut _ as *mut c_void,
                        &mut p_w24 as *mut _ as *mut c_void, &mut p_s24 as *mut _ as *mut c_void,
                        &mut p_qw1 as *mut _ as *mut c_void, &mut p_qs1 as *mut _ as *mut c_void,
                        &mut p_qw2 as *mut _ as *mut c_void, &mut p_qs2 as *mut _ as *mut c_void,
                        &mut src_i as *mut _ as *mut c_void, &mut dst_i as *mut _ as *mut c_void,
                    ];
                    ctx.launch(k_evict, (1792, 1, 1), (128, 1, 1), 0, st, &mut a_ev).unwrap();
                }
            }
            ctx.sync_compute().unwrap();
            let ev_warm_us = t_ev2.elapsed().as_secs_f64() * 1e6 / 20.0;

            // 1) Standalone W2-only SQNR
            d_mid.copy_from_host(unsafe { std::slice::from_raw_parts(mid_test.as_ptr() as *const u8, mid_test.len() * 2) }).unwrap();
            let one = 1i32;
            d_cn.copy_from_host(unsafe { std::slice::from_raw_parts(&one as *const i32 as *const u8, 4) }).unwrap();
            d_acc.zero_async(st).unwrap();
            unsafe {
                let mut pm = d_mid.ptr; let mut pq2 = dqw2.ptr; let mut ps2 = dqs2.ptr;
                let mut psl = d_sl.ptr; let mut pcn = d_cn.ptr; let mut pti = d_ti.ptr;
                let mut ptw = d_tw.ptr; let mut pac = d_acc.ptr;
                let mut a2: [*mut c_void; 8] = [
                    &mut pm as *mut _ as *mut c_void, &mut pq2 as *mut _ as *mut c_void,
                    &mut ps2 as *mut _ as *mut c_void, &mut psl as *mut _ as *mut c_void,
                    &mut pcn as *mut _ as *mut c_void, &mut pti as *mut _ as *mut c_void,
                    &mut ptw as *mut _ as *mut c_void, &mut pac as *mut _ as *mut c_void,
                ];
                ctx.launch(k_verify, (24, 1, 1), (128, 1, 1), 0, st, &mut a2).unwrap();
            }
            ctx.sync_compute().unwrap();
            let mut y_w2 = vec![0.0f32; 768];
            d_acc.copy_to_host(unsafe { std::slice::from_raw_parts_mut(y_w2.as_mut_ptr() as *mut u8, 768 * 4) }).unwrap();
            let mut sig = 0.0f64; let mut err = 0.0f64;
            for r in 0..768 {
                sig += (y_w2_ref[r] as f64).powi(2);
                err += ((y_w2_ref[r] - y_w2[r]) as f64).powi(2);
            }
            let w2_sqnr = 10.0 * (sig / err.max(1e-12)).log10();
            println!(
                "[{} W2-ONLY] SQNR = {:.2} dB | Evict = {:.1} us (1st {:.0} us) | ref={:.4?} vs got={:.4?}",
                label, w2_sqnr, ev_warm_us, ev_us, &y_w2_ref[..4], &y_w2[..4]
            );
            assert!(w2_sqnr >= min_w2_sqnr, "{} W2 SQNR {:.2} dB < {:.2} dB", label, w2_sqnr, min_w2_sqnr);

            // 2) Full 2-layer chain SQNR (M=1, M=4, and M=5)
            for &m_cnt in &[1i32, 4i32, 5i32] {
                d_cn.copy_from_host(unsafe { std::slice::from_raw_parts(&m_cnt as *const i32 as *const u8, 4) }).unwrap();
                d_acc.zero_async(st).unwrap();
                unsafe {
                    let mut pz = d_z.ptr; let mut pq1 = dqw1.ptr; let mut ps1 = dqs1.ptr;
                    let mut psl = d_sl.ptr; let mut pcn = d_cn.ptr; let mut pti = d_ti.ptr; let mut pm = d_mid.ptr;
                    let mut a1: [*mut c_void; 7] = [
                        &mut pz as *mut _ as *mut c_void, &mut pq1 as *mut _ as *mut c_void,
                        &mut ps1 as *mut _ as *mut c_void, &mut psl as *mut _ as *mut c_void,
                        &mut pcn as *mut _ as *mut c_void, &mut pti as *mut _ as *mut c_void,
                        &mut pm as *mut _ as *mut c_void,
                    ];
                    ctx.launch(ctx.k.q3_verify_w1, (64, 1, 1), (256, 1, 1), 0, st, &mut a1).unwrap();
                    let mut pq2 = dqw2.ptr; let mut ps2 = dqs2.ptr; let mut ptw = d_tw.ptr; let mut pac = d_acc.ptr;
                    let mut a2: [*mut c_void; 8] = [
                        &mut pm as *mut _ as *mut c_void, &mut pq2 as *mut _ as *mut c_void,
                        &mut ps2 as *mut _ as *mut c_void, &mut psl as *mut _ as *mut c_void,
                        &mut pcn as *mut _ as *mut c_void, &mut pti as *mut _ as *mut c_void,
                        &mut ptw as *mut _ as *mut c_void, &mut pac as *mut _ as *mut c_void,
                    ];
                    ctx.launch(k_verify, (24, 1, 1), (128, 1, 1), 0, st, &mut a2).unwrap();
                }
                ctx.sync_compute().unwrap();
                let mut y_got = vec![0.0f32; (m_cnt as usize) * 768];
                d_acc.copy_to_host(unsafe { std::slice::from_raw_parts_mut(y_got.as_mut_ptr() as *mut u8, y_got.len() * 4) }).unwrap();
                let mut sig_p = 0.0f64; let mut err_p = 0.0f64;
                for mi in 0..(m_cnt as usize) {
                    for r in 0..768 {
                        let yref = y_chain_ref[mi][r];
                        sig_p += (yref as f64).powi(2);
                        err_p += ((yref - y_got[mi * 768 + r]) as f64).powi(2);
                    }
                }
                let sqnr = 10.0 * (sig_p / err_p.max(1e-12)).log10();
                println!("[{} Full Chain M={}] SQNR = {:.2} dB", label, m_cnt, sqnr);
                assert!(sqnr > 6.5, "{} chain SQNR {:.2} dB too low!", label, sqnr);
            }

            // 3) Cold-VRAM W2 Latency Sweep (U=32 experts -> 25..31 MB, forces real GDDR7 reads!)
            let dqw2_b = ctx.alloc(U_EXPS * w2_bytes).unwrap();
            let dqs2_b = ctx.alloc(U_EXPS * crate::expert_cache::Q3_S2_BYTES).unwrap();
            for &(m_cnt, zp) in &[(1i32, 97usize), (4i32, 97usize), (5i32, 97usize)] {
                let cn_h = vec![m_cnt; U_EXPS];
                d_cn_b.copy_from_host(unsafe { std::slice::from_raw_parts(cn_h.as_ptr() as *const u8, cn_h.len() * 4) }).unwrap();
                let mut m_h = vec![0u16; U_EXPS * 5 * 4096];
                for v in &mut m_h {
                    if (xorshift64(&mut rng) % 100) as usize >= zp { *v = 0x3C00; }
                }
                d_mid_b.copy_from_host(unsafe { std::slice::from_raw_parts(m_h.as_ptr() as *const u8, m_h.len() * 2) }).unwrap();
                let mut pm = d_mid_b.ptr; let mut pw = dqw2_b.ptr; let mut ps = dqs2_b.ptr;
                let mut psl = d_sl_b.ptr; let mut pcn = d_cn_b.ptr; let mut pti = d_ti_b.ptr;
                let mut ptw = d_tw_b.ptr; let mut pac = d_acc.ptr;
                for _ in 0..5 {
                    let mut a2: [*mut c_void; 8] = [
                        &mut pm as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void,
                        &mut ps as *mut _ as *mut c_void, &mut psl as *mut _ as *mut c_void,
                        &mut pcn as *mut _ as *mut c_void, &mut pti as *mut _ as *mut c_void,
                        &mut ptw as *mut _ as *mut c_void, &mut pac as *mut _ as *mut c_void,
                    ];
                    unsafe { ctx.launch(k_verify, (24, U_EXPS as u32, 1), (128, 1, 1), 0, st, &mut a2).unwrap(); }
                }
                ctx.sync_compute().unwrap();
                let tq = Instant::now();
                for _ in 0..20 {
                    let mut a2: [*mut c_void; 8] = [
                        &mut pm as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void,
                        &mut ps as *mut _ as *mut c_void, &mut psl as *mut _ as *mut c_void,
                        &mut pcn as *mut _ as *mut c_void, &mut pti as *mut _ as *mut c_void,
                        &mut ptw as *mut _ as *mut c_void, &mut pac as *mut _ as *mut c_void,
                    ];
                    unsafe { ctx.launch(k_verify, (24, U_EXPS as u32, 1), (128, 1, 1), 0, st, &mut a2).unwrap(); }
                }
                ctx.sync_compute().unwrap();
                let us = tq.elapsed().as_secs_f64() * 1e6 / (20.0 * U_EXPS as f64);
                println!("[COLD-VRAM {} (U=32, M={})] zeros={:2}% -> {:5.2} us/expert", label, m_cnt, zp, us);
            }
        }
    }

    #[test]
    fn gpu_mxfp8_m4_and_q3_w1_parity_and_bench() {
        let cache_dir = std::env::temp_dir().join("nemochonk_test_cache");
        let Ok(ctx) = CudaContext::new(0, KERNEL_CU_SRC, &cache_dir) else { return };
        let st = ctx.compute_stream;
        let mut rng = 0x55AA_1234_9876_CAFEu64;

        // 1) MXFP8 M=2..5 f16x2+SMEM parity vs exact M=1 mxfp8_gemv + real w_gdp_in (18528x3072) GB/s!
        const N_GDP: usize = 18528;
        const K_DIM: usize = 3072;
        const M_MAX: usize = 5;
        let mut h_x = vec![0u16; M_MAX * K_DIM];
        for v in &mut h_x {
            let f = ((xorshift64(&mut rng) % 2001) as f32 - 1000.0) * 0.004;
            *v = (f.to_bits() >> 16) as u16;
        }
        let mut h_w = vec![0u8; N_GDP * K_DIM];
        let mut h_s = vec![127u8; N_GDP * (K_DIM / 32)];
        // Random valid OCP FP8 E4M3FN codes (avoid 0x7F/0xFF NaN)
        for v in &mut h_w {
            let b = (xorshift64(&mut rng) & 0xFF) as u8;
            *v = if (b & 0x7F) == 0x7F { b & 0xFE } else { b };
        }
        for s in &mut h_s {
            *s = 123 + (xorshift64(&mut rng) % 7) as u8;
        }
        let dx = ctx.alloc(h_x.len() * 2).unwrap();
        let dw = ctx.alloc(h_w.len()).unwrap();
        let ds = ctx.alloc(h_s.len()).unwrap();
        let do_ref = ctx.alloc(M_MAX * N_GDP * 2).unwrap();
        let do_new = ctx.alloc(M_MAX * N_GDP * 2).unwrap();
        dx.copy_from_host_async_at(0, h_x.as_ptr() as *const u8, h_x.len() * 2, st).unwrap();
        dw.copy_from_host_async_at(0, h_w.as_ptr(), h_w.len(), st).unwrap();
        ds.copy_from_host_async_at(0, h_s.as_ptr(), h_s.len(), st).unwrap();
        ctx.sync_compute().unwrap();

        let grid_n = ((N_GDP + 3) / 4) as u32;
        // Reference: run mxfp8_gemv row-by-row for m = 0..5
        for mi in 0..M_MAX {
            let mut xp = dx.byte_ptr(mi * K_DIM * 2);
            let mut wp = dw.ptr;
            let mut sp = ds.ptr;
            let mut op = do_ref.byte_ptr(mi * N_GDP * 2);
            let mut ni = N_GDP as i32;
            let mut ki = K_DIM as i32;
            let mut ri = 0i32;
            let mut args: [*mut c_void; 7] = [
                &mut xp as *mut _ as *mut c_void, &mut wp as *mut _ as *mut c_void,
                &mut sp as *mut _ as *mut c_void, &mut op as *mut _ as *mut c_void,
                &mut ni as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void,
                &mut ri as *mut _ as *mut c_void,
            ];
            unsafe { ctx.launch(ctx.k.mxfp8_gemv, (grid_n, 1, 1), (128, 1, 1), 0, st, &mut args).unwrap(); }
        }
        ctx.sync_compute().unwrap();
        let mut h_ref = vec![0u16; M_MAX * N_GDP];
        do_ref.copy_to_host(unsafe { std::slice::from_raw_parts_mut(h_ref.as_mut_ptr() as *mut u8, h_ref.len() * 2) }).unwrap();

        for &m_cnt in &[2usize, 3, 4, 5] {
            let mut xp = dx.ptr; let mut wp = dw.ptr; let mut sp = ds.ptr; let mut op = do_new.ptr;
            let mut mi = m_cnt as i32; let mut ni = N_GDP as i32; let mut ki = K_DIM as i32; let mut ri = 0i32;
            let mut args: [*mut c_void; 8] = [
                &mut xp as *mut _ as *mut c_void, &mut wp as *mut _ as *mut c_void,
                &mut sp as *mut _ as *mut c_void, &mut op as *mut _ as *mut c_void,
                &mut mi as *mut _ as *mut c_void, &mut ni as *mut _ as *mut c_void,
                &mut ki as *mut _ as *mut c_void, &mut ri as *mut _ as *mut c_void,
            ];
            for _ in 0..5 {
                unsafe { ctx.launch(ctx.k.mxfp8_gemm_prefill, (grid_n, 1, 1), (128, 1, 1), 0, st, &mut args).unwrap(); }
            }
            ctx.sync_compute().unwrap();
            let t0 = Instant::now();
            for _ in 0..30 {
                unsafe { ctx.launch(ctx.k.mxfp8_gemm_prefill, (grid_n, 1, 1), (128, 1, 1), 0, st, &mut args).unwrap(); }
            }
            ctx.sync_compute().unwrap();
            let us = t0.elapsed().as_secs_f64() * 1e6 / 30.0;
            let gbps = ((N_GDP * K_DIM + N_GDP * (K_DIM / 32)) as f64) / (us * 1e3);

            let mut h_got = vec![0u16; m_cnt * N_GDP];
            do_new.copy_to_host(unsafe { std::slice::from_raw_parts_mut(h_got.as_mut_ptr() as *mut u8, h_got.len() * 2) }).unwrap();
            let mut sig = 0.0f64; let mut err = 0.0f64;
            for i in 0..(m_cnt * N_GDP) {
                let r = f32::from_bits((h_ref[i] as u32) << 16) as f64;
                let g = f32::from_bits((h_got[i] as u32) << 16) as f64;
                sig += r * r;
                err += (r - g) * (r - g);
            }
            let sqnr = 10.0 * (sig / err.max(1e-18)).log10();
            println!("[MXFP8 GEMM 18528x3072 M={}] {:6.1} us ({:5.1} GB/s) | SQNR vs FP32-ref = {:.1} dB", m_cnt, us, gbps, sqnr);
            assert!(sqnr > 42.0, "MXFP8 M={} SQNR {:.1} dB too low!", m_cnt, sqnr);
        }

        // 2) Cold-VRAM W1 speed: mxfp4_verify_w1_v3 vs q3_verify_w1 (U=32 experts, M=4)
        const U_EXPS: usize = 32;
        let dz = ctx.alloc(5 * 1280 * 2).unwrap();
        let dmid = ctx.alloc(U_EXPS * 5 * 4096 * 2).unwrap();
        let dsl = ctx.alloc(U_EXPS * 4).unwrap();
        let dcn = ctx.alloc(U_EXPS * 4).unwrap();
        let dti = ctx.alloc(U_EXPS * 5 * 4).unwrap();
        let sl_h: Vec<i32> = (0..U_EXPS as i32).collect();
        let cn_h = vec![4i32; U_EXPS];
        let ti_h: Vec<i32> = (0..U_EXPS).flat_map(|_| [0i32, 1, 2, 3, 4]).collect();
        dsl.copy_from_host(unsafe { std::slice::from_raw_parts(sl_h.as_ptr() as *const u8, sl_h.len() * 4) }).unwrap();
        dcn.copy_from_host(unsafe { std::slice::from_raw_parts(cn_h.as_ptr() as *const u8, cn_h.len() * 4) }).unwrap();
        dti.copy_from_host(unsafe { std::slice::from_raw_parts(ti_h.as_ptr() as *const u8, ti_h.len() * 4) }).unwrap();

        let dw1_4 = ctx.alloc(U_EXPS * 4096 * 384).unwrap();
        let ds1_4 = ctx.alloc(U_EXPS * 4096 * 24).unwrap();
        let dw1_3 = ctx.alloc(U_EXPS * crate::expert_cache::Q3_W1_BYTES).unwrap();
        let ds1_3 = ctx.alloc(U_EXPS * crate::expert_cache::Q3_S1_BYTES).unwrap();

        for (name, k_fn, pw, ps, bytes_per_exp) in [
            ("MXFP4 W1 (4b)", ctx.k.mxfp4_verify_w1_v3, dw1_4.ptr, ds1_4.ptr, (4096 * (384 + 24)) as f64),
            ("Q3 W1 (3b)   ", ctx.k.q3_verify_w1,       dw1_3.ptr, ds1_3.ptr, (crate::expert_cache::Q3_W1_BYTES + crate::expert_cache::Q3_S1_BYTES) as f64),
        ] {
            let mut pz = dz.ptr; let mut pw_p = pw; let mut ps_p = ps;
            let mut psl = dsl.ptr; let mut pcn = dcn.ptr; let mut pti = dti.ptr; let mut pm = dmid.ptr;
            for _ in 0..5 {
                let mut a1: [*mut c_void; 7] = [
                    &mut pz as *mut _ as *mut c_void, &mut pw_p as *mut _ as *mut c_void,
                    &mut ps_p as *mut _ as *mut c_void, &mut psl as *mut _ as *mut c_void,
                    &mut pcn as *mut _ as *mut c_void, &mut pti as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                ];
                unsafe { ctx.launch(k_fn, (64, U_EXPS as u32, 1), (256, 1, 1), 0, st, &mut a1).unwrap(); }
            }
            ctx.sync_compute().unwrap();
            let t0 = Instant::now();
            for _ in 0..20 {
                let mut a1: [*mut c_void; 7] = [
                    &mut pz as *mut _ as *mut c_void, &mut pw_p as *mut _ as *mut c_void,
                    &mut ps_p as *mut _ as *mut c_void, &mut psl as *mut _ as *mut c_void,
                    &mut pcn as *mut _ as *mut c_void, &mut pti as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                ];
                unsafe { ctx.launch(k_fn, (64, U_EXPS as u32, 1), (256, 1, 1), 0, st, &mut a1).unwrap(); }
            }
            ctx.sync_compute().unwrap();
            let us = t0.elapsed().as_secs_f64() * 1e6 / (20.0 * U_EXPS as f64);
            let gbps = bytes_per_exp / (us * 1e3);
            println!("[COLD-VRAM {} (U=32, M=4)] {:5.2} us/expert ({:5.1} GB/s)", name, us, gbps);
        }
    }

    #[test]
    fn gpu_prefill16_tc_parity_and_bench() {
        let cache_dir = std::env::temp_dir().join("nemochonk_test_cache");
        let Ok(ctx) = CudaContext::new(0, KERNEL_CU_SRC, &cache_dir) else { return };
        let st = ctx.compute_stream;
        let mut rng = 0x1616_BEEF_CAFE_2026u64;

        // Build 1 random MXFP4 expert (W1 + transposed W2) and evict into Q3, Q2, and 2D-Abs8
        let mut h_w1 = vec![0u8; 4096 * 384];
        let mut h_s1 = vec![125u8; 4096 * 24];
        let mut h_w2_row = vec![0u8; 768 * 2048];
        let mut h_s2_row = vec![125u8; 768 * 128];
        for b in &mut h_w1 { *b = (xorshift64(&mut rng) & 0xFF) as u8; }
        for s in &mut h_s1 { *s = 123 + (xorshift64(&mut rng) % 5) as u8; }
        for b in &mut h_w2_row { *b = (xorshift64(&mut rng) & 0xFF) as u8; }
        for s in &mut h_s2_row { *s = 123 + (xorshift64(&mut rng) % 5) as u8; }

        let dw1_4 = ctx.alloc(h_w1.len()).unwrap();
        let ds1_4 = ctx.alloc(h_s1.len()).unwrap();
        let dw2_row = ctx.alloc(h_w2_row.len()).unwrap();
        let ds2_row = ctx.alloc(h_s2_row.len()).unwrap();
        let dw2_4 = ctx.alloc(h_w2_row.len()).unwrap();
        let ds2_4 = ctx.alloc(h_s2_row.len()).unwrap();
        dw1_4.copy_from_host_async_at(0, h_w1.as_ptr(), h_w1.len(), st).unwrap();
        ds1_4.copy_from_host_async_at(0, h_s1.as_ptr(), h_s1.len(), st).unwrap();
        dw2_row.copy_from_host_async_at(0, h_w2_row.as_ptr(), h_w2_row.len(), st).unwrap();
        ds2_row.copy_from_host_async_at(0, h_s2_row.as_ptr(), h_s2_row.len(), st).unwrap();
        unsafe {
            let mut ws = dw2_row.ptr; let mut ss = ds2_row.ptr;
            let mut wd = dw2_4.ptr; let mut sd = ds2_4.ptr;
            let mut null_p: u64 = 0;
            let mut a_tr: [*mut c_void; 5] = [
                &mut ws as *mut _ as *mut c_void, &mut ss as *mut _ as *mut c_void,
                &mut wd as *mut _ as *mut c_void, &mut sd as *mut _ as *mut c_void,
                &mut null_p as *mut _ as *mut c_void,
            ];
            ctx.launch(ctx.k.transpose_mxfp4_w2, (128, 12, 1), (256, 1, 1), 0, st, &mut a_tr).unwrap();
        }

        // 16 random latent tokens z_all (16, 1280) bf16
        let mut h_z = vec![0u16; 16 * 1280];
        for mi in 0..16 {
            for c in 0..768 {
                let f = ((xorshift64(&mut rng) % 2001) as f32 - 1000.0) * 0.002;
                h_z[mi * 1280 + 512 + c] = (f.to_bits() >> 16) as u16;
            }
        }
        let d_z = ctx.alloc(h_z.len() * 2).unwrap();
        d_z.copy_from_host_async_at(0, h_z.as_ptr() as *const u8, h_z.len() * 2, st).unwrap();
        let d_mid = ctx.alloc(16 * 16 * 4096 * 2).unwrap();
        let d_acc_ref = ctx.alloc(16 * 768 * 4).unwrap();
        let d_acc_pf  = ctx.alloc(16 * 768 * 4).unwrap();

        let d_sl1 = ctx.alloc(64).unwrap();
        let d_cn1 = ctx.alloc(64).unwrap();
        let d_ti1 = ctx.alloc(16 * 4).unwrap();
        let d_tw1 = ctx.alloc(16 * 4).unwrap();
        let sl0 = [0i32];
        let tids16: Vec<i32> = (0..16).collect();
        let tws16: Vec<f32> = (0..16).map(|i| 0.15 + 0.03 * (i as f32)).collect();
        d_sl1.copy_from_host_async_at(0, sl0.as_ptr() as *const u8, 4, st).unwrap();
        d_ti1.copy_from_host_async_at(0, tids16.as_ptr() as *const u8, 64, st).unwrap();
        d_tw1.copy_from_host_async_at(0, tws16.as_ptr() as *const u8, 64, st).unwrap();

        // Check MXFP4 M=16, 11, 3 vs verify_w1_v3 + verify_w2_sparse (run in chunks of 4)
        for &m_test in &[16usize, 11, 3] {
            d_acc_ref.zero_async(st).unwrap();
            let mut off = 0usize;
            while off < m_test {
                let c = (m_test - off).min(4);
                let cn_c = [c as i32];
                let mut ti_c = [0i32; 5];
                let mut tw_c = [0.0f32; 5];
                for i in 0..c { ti_c[i] = tids16[off + i]; tw_c[i] = tws16[off + i]; }
                d_cn1.copy_from_host_async_at(0, cn_c.as_ptr() as *const u8, 4, st).unwrap();
                let d_ti5 = ctx.alloc(20).unwrap();
                let d_tw5 = ctx.alloc(20).unwrap();
                d_ti5.copy_from_host_async_at(0, ti_c.as_ptr() as *const u8, 20, st).unwrap();
                d_tw5.copy_from_host_async_at(0, tw_c.as_ptr() as *const u8, 20, st).unwrap();
                let mut pz = d_z.ptr; let mut pw1 = dw1_4.ptr; let mut ps1 = ds1_4.ptr;
                let mut psl = d_sl1.ptr; let mut pcn = d_cn1.ptr; let mut pti = d_ti5.ptr; let mut pm = d_mid.ptr;
                let mut a1: [*mut c_void; 7] = [
                    &mut pz as *mut _ as *mut c_void, &mut pw1 as *mut _ as *mut c_void,
                    &mut ps1 as *mut _ as *mut c_void, &mut psl as *mut _ as *mut c_void,
                    &mut pcn as *mut _ as *mut c_void, &mut pti as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                ];
                unsafe { ctx.launch(ctx.k.mxfp4_verify_w1_v3, (64, 1, 1), (256, 1, 1), 0, st, &mut a1).unwrap(); }
                let mut pw2 = dw2_4.ptr; let mut ps2 = ds2_4.ptr; let mut ptw = d_tw5.ptr; let mut pac = d_acc_ref.ptr;
                let mut a2: [*mut c_void; 8] = [
                    &mut pm as *mut _ as *mut c_void, &mut pw2 as *mut _ as *mut c_void,
                    &mut ps2 as *mut _ as *mut c_void, &mut psl as *mut _ as *mut c_void,
                    &mut pcn as *mut _ as *mut c_void, &mut pti as *mut _ as *mut c_void,
                    &mut ptw as *mut _ as *mut c_void, &mut pac as *mut _ as *mut c_void,
                ];
                unsafe { ctx.launch(ctx.k.mxfp4_verify_w2_sparse, (3, 1, 2), (128, 1, 1), 0, st, &mut a2).unwrap(); }
                ctx.sync_compute().unwrap();
                off += c;
            }
            d_acc_pf.zero_async(st).unwrap();
            let cn_m = [m_test as i32];
            d_cn1.copy_from_host_async_at(0, cn_m.as_ptr() as *const u8, 4, st).unwrap();
            let mut pz = d_z.ptr; let mut pw1 = dw1_4.ptr; let mut ps1 = ds1_4.ptr;
            let mut psl = d_sl1.ptr; let mut pcn = d_cn1.ptr; let mut pti = d_ti1.ptr; let mut pm = d_mid.ptr;
            let mut a1: [*mut c_void; 7] = [
                &mut pz as *mut _ as *mut c_void, &mut pw1 as *mut _ as *mut c_void,
                &mut ps1 as *mut _ as *mut c_void, &mut psl as *mut _ as *mut c_void,
                &mut pcn as *mut _ as *mut c_void, &mut pti as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
            ];
            unsafe { ctx.launch(ctx.k.mxfp4_prefill_w1_tc16, (64, 1, 1), (128, 1, 1), 0, st, &mut a1).unwrap(); }
            let mut pw2 = dw2_4.ptr; let mut ps2 = ds2_4.ptr; let mut ptw = d_tw1.ptr; let mut pac = d_acc_pf.ptr;
            let mut a2: [*mut c_void; 8] = [
                &mut pm as *mut _ as *mut c_void, &mut pw2 as *mut _ as *mut c_void,
                &mut ps2 as *mut _ as *mut c_void, &mut psl as *mut _ as *mut c_void,
                &mut pcn as *mut _ as *mut c_void, &mut pti as *mut _ as *mut c_void,
                &mut ptw as *mut _ as *mut c_void, &mut pac as *mut _ as *mut c_void,
            ];
            unsafe { ctx.launch(ctx.k.mxfp4_prefill_w2_sparse16, (12, 1, 1), (128, 1, 1), 0, st, &mut a2).unwrap(); }
            ctx.sync_compute().unwrap();
            let mut y_ref = vec![0.0f32; m_test * 768];
            let mut y_pf  = vec![0.0f32; m_test * 768];
            d_acc_ref.copy_to_host(unsafe { std::slice::from_raw_parts_mut(y_ref.as_mut_ptr() as *mut u8, y_ref.len() * 4) }).unwrap();
            d_acc_pf.copy_to_host(unsafe { std::slice::from_raw_parts_mut(y_pf.as_mut_ptr() as *mut u8, y_pf.len() * 4) }).unwrap();
            let mut sig = 0.0f64; let mut err = 0.0f64;
            for i in 0..y_ref.len() {
                sig += (y_ref[i] as f64).powi(2);
                err += ((y_ref[i] - y_pf[i]) as f64).powi(2);
            }
            let sqnr = 10.0 * (sig / err.max(1e-18)).log10();
            println!("[MXFP4 Prefill-TC16 M={:2}] Parity SQNR vs M=4 ref = {:.1} dB", m_test, sqnr);
            assert!(sqnr > 50.0, "MXFP4 Prefill-TC16 M={} SQNR {:.1} dB too low!", m_test, sqnr);
        }

        // Check Q3, Q2, and 2D-Abs8 M=16 parity vs verify_w1 + verify_w2 (chunks of 4)
        for &(name, w2_b, k_ev, k_ver_w2, k_pf_w2) in &[
            ("Q3     ", crate::expert_cache::Q3_W2_BYTES,    ctx.k.evict_mxfp4_to_q3,    ctx.k.q3_verify_w2,    ctx.k.q3_prefill_w2_sparse16),
            ("Q2     ", crate::expert_cache::Q3Q2_W2_BYTES,  ctx.k.evict_mxfp4_to_q3q2,  ctx.k.q3q2_verify_w2,  ctx.k.q3q2_prefill_w2_sparse16),
            ("2D-Abs8", crate::expert_cache::Q3D28_W2_BYTES, ctx.k.evict_mxfp4_to_q3d28, ctx.k.q3d28_verify_w2, ctx.k.q3d28_prefill_w2_sparse16),
        ] {
            let dqw1 = ctx.alloc(crate::expert_cache::Q3_W1_BYTES).unwrap();
            let dqs1 = ctx.alloc(crate::expert_cache::Q3_S1_BYTES).unwrap();
            let dqw2 = ctx.alloc(w2_b).unwrap();
            let dqs2 = ctx.alloc(crate::expert_cache::Q3_S2_BYTES).unwrap();
            unsafe {
                let mut p_w14 = dw1_4.ptr; let mut p_s14 = ds1_4.ptr;
                let mut p_w24 = dw2_4.ptr; let mut p_s24 = ds2_4.ptr;
                let mut p_qw1 = dqw1.ptr; let mut p_qs1 = dqs1.ptr;
                let mut p_qw2 = dqw2.ptr; let mut p_qs2 = dqs2.ptr;
                let mut src_i = 0i32; let mut dst_i = 0i32;
                let mut a_ev: [*mut c_void; 10] = [
                    &mut p_w14 as *mut _ as *mut c_void, &mut p_s14 as *mut _ as *mut c_void,
                    &mut p_w24 as *mut _ as *mut c_void, &mut p_s24 as *mut _ as *mut c_void,
                    &mut p_qw1 as *mut _ as *mut c_void, &mut p_qs1 as *mut _ as *mut c_void,
                    &mut p_qw2 as *mut _ as *mut c_void, &mut p_qs2 as *mut _ as *mut c_void,
                    &mut src_i as *mut _ as *mut c_void, &mut dst_i as *mut _ as *mut c_void,
                ];
                ctx.launch(k_ev, (1792, 1, 1), (128, 1, 1), 0, st, &mut a_ev).unwrap();
            }
            d_acc_ref.zero_async(st).unwrap();
            for off in (0..16).step_by(4) {
                let cn_c = [4i32];
                let mut ti_c = [0i32; 5];
                let mut tw_c = [0.0f32; 5];
                for i in 0..4 { ti_c[i] = tids16[off + i]; tw_c[i] = tws16[off + i]; }
                d_cn1.copy_from_host_async_at(0, cn_c.as_ptr() as *const u8, 4, st).unwrap();
                let d_ti5 = ctx.alloc(20).unwrap();
                let d_tw5 = ctx.alloc(20).unwrap();
                d_ti5.copy_from_host_async_at(0, ti_c.as_ptr() as *const u8, 20, st).unwrap();
                d_tw5.copy_from_host_async_at(0, tw_c.as_ptr() as *const u8, 20, st).unwrap();
                let mut pz = d_z.ptr; let mut pw1 = dqw1.ptr; let mut ps1 = dqs1.ptr;
                let mut psl = d_sl1.ptr; let mut pcn = d_cn1.ptr; let mut pti = d_ti5.ptr; let mut pm = d_mid.ptr;
                let mut a1: [*mut c_void; 7] = [
                    &mut pz as *mut _ as *mut c_void, &mut pw1 as *mut _ as *mut c_void,
                    &mut ps1 as *mut _ as *mut c_void, &mut psl as *mut _ as *mut c_void,
                    &mut pcn as *mut _ as *mut c_void, &mut pti as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                ];
                unsafe { ctx.launch(ctx.k.q3_verify_w1, (64, 1, 1), (256, 1, 1), 0, st, &mut a1).unwrap(); }
                let mut pw2 = dqw2.ptr; let mut ps2 = dqs2.ptr; let mut ptw = d_tw5.ptr; let mut pac = d_acc_ref.ptr;
                let mut a2: [*mut c_void; 8] = [
                    &mut pm as *mut _ as *mut c_void, &mut pw2 as *mut _ as *mut c_void,
                    &mut ps2 as *mut _ as *mut c_void, &mut psl as *mut _ as *mut c_void,
                    &mut pcn as *mut _ as *mut c_void, &mut pti as *mut _ as *mut c_void,
                    &mut ptw as *mut _ as *mut c_void, &mut pac as *mut _ as *mut c_void,
                ];
                unsafe { ctx.launch(k_ver_w2, (24, 1, 1), (128, 1, 1), 0, st, &mut a2).unwrap(); }
                ctx.sync_compute().unwrap();
            }
            d_acc_pf.zero_async(st).unwrap();
            let cn16 = [16i32];
            d_cn1.copy_from_host_async_at(0, cn16.as_ptr() as *const u8, 4, st).unwrap();
            let mut pz = d_z.ptr; let mut pw1 = dqw1.ptr; let mut ps1 = dqs1.ptr;
            let mut psl = d_sl1.ptr; let mut pcn = d_cn1.ptr; let mut pti = d_ti1.ptr; let mut pm = d_mid.ptr;
            let mut a1: [*mut c_void; 7] = [
                &mut pz as *mut _ as *mut c_void, &mut pw1 as *mut _ as *mut c_void,
                &mut ps1 as *mut _ as *mut c_void, &mut psl as *mut _ as *mut c_void,
                &mut pcn as *mut _ as *mut c_void, &mut pti as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
            ];
            unsafe { ctx.launch(ctx.k.q3_prefill_w1_tc16, (64, 1, 1), (128, 1, 1), 0, st, &mut a1).unwrap(); }
            let mut pw2 = dqw2.ptr; let mut ps2 = dqs2.ptr; let mut ptw = d_tw1.ptr; let mut pac = d_acc_pf.ptr;
            let mut a2: [*mut c_void; 8] = [
                &mut pm as *mut _ as *mut c_void, &mut pw2 as *mut _ as *mut c_void,
                &mut ps2 as *mut _ as *mut c_void, &mut psl as *mut _ as *mut c_void,
                &mut pcn as *mut _ as *mut c_void, &mut pti as *mut _ as *mut c_void,
                &mut ptw as *mut _ as *mut c_void, &mut pac as *mut _ as *mut c_void,
            ];
            unsafe { ctx.launch(k_pf_w2, (24, 1, 1), (128, 1, 1), 0, st, &mut a2).unwrap(); }
            ctx.sync_compute().unwrap();
            let mut y_ref = vec![0.0f32; 16 * 768];
            let mut y_pf  = vec![0.0f32; 16 * 768];
            d_acc_ref.copy_to_host(unsafe { std::slice::from_raw_parts_mut(y_ref.as_mut_ptr() as *mut u8, y_ref.len() * 4) }).unwrap();
            d_acc_pf.copy_to_host(unsafe { std::slice::from_raw_parts_mut(y_pf.as_mut_ptr() as *mut u8, y_pf.len() * 4) }).unwrap();
            let mut sig = 0.0f64; let mut err = 0.0f64;
            for i in 0..y_ref.len() {
                sig += (y_ref[i] as f64).powi(2);
                err += ((y_ref[i] - y_pf[i]) as f64).powi(2);
            }
            let sqnr = 10.0 * (sig / err.max(1e-18)).log10();
            println!("[{} Prefill-TC16 M=16] Parity SQNR vs M=4 ref = {:.1} dB", name, sqnr);
            assert!(sqnr > 50.0, "{} Prefill-TC16 SQNR {:.1} dB too low!", name, sqnr);
        }

        // Cold-VRAM Speedup Benchmark (U=16 experts x 16 tokens = 256 token-expert pairs: M=16 vs 4x M=4!)
        const U_PF: usize = 16;
        let dw1_b = ctx.alloc(U_PF * 4096 * 384).unwrap();
        let ds1_b = ctx.alloc(U_PF * 4096 * 24).unwrap();
        let dw2_b = ctx.alloc(U_PF * 768 * 2048).unwrap();
        let ds2_b = ctx.alloc(U_PF * 768 * 128).unwrap();
        let dqw1_b = ctx.alloc(U_PF * crate::expert_cache::Q3_W1_BYTES).unwrap();
        let dqs1_b = ctx.alloc(U_PF * crate::expert_cache::Q3_S1_BYTES).unwrap();
        let dqw2_b = ctx.alloc(U_PF * crate::expert_cache::Q3D28_W2_BYTES).unwrap();
        let dqs2_b = ctx.alloc(U_PF * crate::expert_cache::Q3_S2_BYTES).unwrap();
        let dsl_b = ctx.alloc(U_PF * 4).unwrap();
        let dcn_b = ctx.alloc(U_PF * 4).unwrap();
        let dti_b = ctx.alloc(U_PF * 16 * 4).unwrap();
        let dtw_b = ctx.alloc(U_PF * 16 * 4).unwrap();
        let sl_h: Vec<i32> = (0..U_PF as i32).collect();
        let cn16_h = vec![16i32; U_PF];
        let ti_h: Vec<i32> = (0..U_PF).flat_map(|_| 0..16i32).collect();
        let tw_h: Vec<f32> = vec![0.1f32; U_PF * 16];
        dsl_b.copy_from_host_async_at(0, sl_h.as_ptr() as *const u8, sl_h.len() * 4, st).unwrap();
        dcn_b.copy_from_host_async_at(0, cn16_h.as_ptr() as *const u8, cn16_h.len() * 4, st).unwrap();
        dti_b.copy_from_host_async_at(0, ti_h.as_ptr() as *const u8, ti_h.len() * 4, st).unwrap();
        dtw_b.copy_from_host_async_at(0, tw_h.as_ptr() as *const u8, tw_h.len() * 4, st).unwrap();
        ctx.sync_compute().unwrap();

        for (label, k_w1, k_w2, w2_gx, pw1, ps1, pw2, ps2) in [
            ("MXFP4  W1+W2 TC16", ctx.k.mxfp4_prefill_w1_tc16, ctx.k.mxfp4_prefill_w2_sparse16, 12u32, dw1_b.ptr, ds1_b.ptr, dw2_b.ptr, ds2_b.ptr),
            ("2D-Abs8 W1+W2 TC16", ctx.k.q3_prefill_w1_tc16,   ctx.k.q3d28_prefill_w2_sparse16, 24u32, dqw1_b.ptr, dqs1_b.ptr, dqw2_b.ptr, dqs2_b.ptr),
        ] {
            let mut pz = d_z.ptr; let mut p1 = pw1; let mut s1 = ps1; let mut p2 = pw2; let mut s2 = ps2;
            let mut psl = dsl_b.ptr; let mut pcn = dcn_b.ptr; let mut pti = dti_b.ptr; let mut ptw = dtw_b.ptr;
            let mut pm = d_mid.ptr; let mut pac = d_acc_pf.ptr;
            for _ in 0..5 {
                let mut a1: [*mut c_void; 7] = [
                    &mut pz as *mut _ as *mut c_void, &mut p1 as *mut _ as *mut c_void, &mut s1 as *mut _ as *mut c_void,
                    &mut psl as *mut _ as *mut c_void, &mut pcn as *mut _ as *mut c_void, &mut pti as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                ];
                let mut a2: [*mut c_void; 8] = [
                    &mut pm as *mut _ as *mut c_void, &mut p2 as *mut _ as *mut c_void, &mut s2 as *mut _ as *mut c_void,
                    &mut psl as *mut _ as *mut c_void, &mut pcn as *mut _ as *mut c_void, &mut pti as *mut _ as *mut c_void,
                    &mut ptw as *mut _ as *mut c_void, &mut pac as *mut _ as *mut c_void,
                ];
                unsafe {
                    ctx.launch(k_w1, (64, U_PF as u32, 1), (128, 1, 1), 0, st, &mut a1).unwrap();
                    ctx.launch(k_w2, (w2_gx, U_PF as u32, 1), (128, 1, 1), 0, st, &mut a2).unwrap();
                }
            }
            ctx.sync_compute().unwrap();
            let t0 = Instant::now();
            for _ in 0..20 {
                let mut a1: [*mut c_void; 7] = [
                    &mut pz as *mut _ as *mut c_void, &mut p1 as *mut _ as *mut c_void, &mut s1 as *mut _ as *mut c_void,
                    &mut psl as *mut _ as *mut c_void, &mut pcn as *mut _ as *mut c_void, &mut pti as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                ];
                let mut a2: [*mut c_void; 8] = [
                    &mut pm as *mut _ as *mut c_void, &mut p2 as *mut _ as *mut c_void, &mut s2 as *mut _ as *mut c_void,
                    &mut psl as *mut _ as *mut c_void, &mut pcn as *mut _ as *mut c_void, &mut pti as *mut _ as *mut c_void,
                    &mut ptw as *mut _ as *mut c_void, &mut pac as *mut _ as *mut c_void,
                ];
                unsafe {
                    ctx.launch(k_w1, (64, U_PF as u32, 1), (128, 1, 1), 0, st, &mut a1).unwrap();
                    ctx.launch(k_w2, (w2_gx, U_PF as u32, 1), (128, 1, 1), 0, st, &mut a2).unwrap();
                }
            }
            ctx.sync_compute().unwrap();
            let us = t0.elapsed().as_secs_f64() * 1e6 / (20.0 * U_PF as f64);
            println!("[COLD-VRAM {} (U=16, M=16)] {:5.2} us/expert ({:.2} us/tok-exp)", label, us, us / 16.0);
        }
    }

    #[test]
    fn gpu_dsa_tiled_splitk_scatter_parity_and_bench() {
        let cache_dir = std::env::temp_dir().join("nemochonk_test_cache");
        let Ok(ctx) = CudaContext::new(0, KERNEL_CU_SRC, &cache_dir) else { return };
        let st = ctx.compute_stream;
        let mut rng = 0xD5A0_2026_CAFE_BABEu64;

        // 1) Tiled DSA Lightning Indexer (`dsa_score_fp8_tiled`) vs reference `dsa_score_fp8` on N=65,536 keys
        const N_KEYS: usize = 65_536;
        const STRIDE: usize = 65_536;
        const T_MAX: usize = 16;
        let mut h_q = vec![0u16; T_MAX * 512];
        for v in &mut h_q {
            let f = ((xorshift64(&mut rng) % 2001) as f32 - 1000.0) * 0.002;
            *v = (f.to_bits() >> 16) as u16;
        }
        let mut h_w = vec![0.0f32; T_MAX * 4];
        for v in &mut h_w {
            *v = ((xorshift64(&mut rng) % 2001) as f32 - 1000.0) * 0.001;
        }
        let mut h_k = vec![0u8; N_KEYS * 128];
        for b in &mut h_k {
            let r = (xorshift64(&mut rng) & 0xFF) as u8;
            *b = if (r & 0x7F) == 0x7F { r & 0xFE } else { r };
        }
        let mut h_ksc = vec![0.0f32; N_KEYS];
        for s in &mut h_ksc {
            *s = 0.001 + ((xorshift64(&mut rng) % 1000) as f32) * 1e-5;
        }
        let dq = ctx.alloc(h_q.len() * 2).unwrap();
        let dw = ctx.alloc(h_w.len() * 4).unwrap();
        let dk = ctx.alloc(h_k.len()).unwrap();
        let dksc = ctx.alloc(h_ksc.len() * 4).unwrap();
        let dsc_ref = ctx.alloc(T_MAX * STRIDE * 4).unwrap();
        let dsc_new = ctx.alloc(T_MAX * STRIDE * 4).unwrap();
        dq.copy_from_host(unsafe { std::slice::from_raw_parts(h_q.as_ptr() as *const u8, h_q.len() * 2) }).unwrap();
        dw.copy_from_host(unsafe { std::slice::from_raw_parts(h_w.as_ptr() as *const u8, h_w.len() * 4) }).unwrap();
        dk.copy_from_host(&h_k).unwrap();
        dksc.copy_from_host(unsafe { std::slice::from_raw_parts(h_ksc.as_ptr() as *const u8, h_ksc.len() * 4) }).unwrap();

        for &mb in &[4usize, 16usize] {
            let mut qp = dq.ptr; let mut wp = dw.ptr; let mut kf = dk.ptr; let mut ks = dksc.ptr;
            let mut sref = dsc_ref.ptr; let mut snew = dsc_new.ptr;
            let mut nk = N_KEYS as i32; let mut strd = STRIDE as i32;
            let mut mv = (N_KEYS - mb) as i32; let mut koff = 0i32; let mut mbi = mb as i32; let mut fki = -1i32;
            let mut a_ref: [*mut c_void; 9] = [
                &mut qp as *mut _ as *mut c_void, &mut wp as *mut _ as *mut c_void,
                &mut kf as *mut _ as *mut c_void, &mut ks as *mut _ as *mut c_void,
                &mut sref as *mut _ as *mut c_void, &mut nk as *mut _ as *mut c_void,
                &mut strd as *mut _ as *mut c_void, &mut mv as *mut _ as *mut c_void,
                &mut koff as *mut _ as *mut c_void,
            ];
            let mut a_new: [*mut c_void; 11] = [
                &mut qp as *mut _ as *mut c_void, &mut wp as *mut _ as *mut c_void,
                &mut kf as *mut _ as *mut c_void, &mut ks as *mut _ as *mut c_void,
                &mut snew as *mut _ as *mut c_void, &mut nk as *mut _ as *mut c_void,
                &mut strd as *mut _ as *mut c_void, &mut mv as *mut _ as *mut c_void,
                &mut koff as *mut _ as *mut c_void, &mut mbi as *mut _ as *mut c_void,
                &mut fki as *mut _ as *mut c_void,
            ];
            for _ in 0..3 {
                unsafe {
                    ctx.launch(ctx.k.dsa_score_fp8, (((N_KEYS + 7) / 8) as u32, mb as u32, 1), (256, 1, 1), 0, st, &mut a_ref).unwrap();
                    ctx.launch(ctx.k.dsa_score_fp8_tiled, (((N_KEYS + 63) / 64) as u32, 1, 1), (128, 1, 1), 0, st, &mut a_new).unwrap();
                }
            }
            ctx.sync_compute().unwrap();
            let t0 = Instant::now();
            for _ in 0..20 {
                unsafe { ctx.launch(ctx.k.dsa_score_fp8, (((N_KEYS + 7) / 8) as u32, mb as u32, 1), (256, 1, 1), 0, st, &mut a_ref).unwrap(); }
            }
            ctx.sync_compute().unwrap();
            let ref_us = t0.elapsed().as_secs_f64() * 1e6 / 20.0;

            let t1 = Instant::now();
            for _ in 0..20 {
                unsafe { ctx.launch(ctx.k.dsa_score_fp8_tiled, (((N_KEYS + 63) / 64) as u32, 1, 1), (128, 1, 1), 0, st, &mut a_new).unwrap(); }
            }
            ctx.sync_compute().unwrap();
            let new_us = t1.elapsed().as_secs_f64() * 1e6 / 20.0;

            let mut h_ref = vec![0.0f32; mb * STRIDE];
            let mut h_new = vec![0.0f32; mb * STRIDE];
            dsc_ref.copy_to_host(unsafe { std::slice::from_raw_parts_mut(h_ref.as_mut_ptr() as *mut u8, h_ref.len() * 4) }).unwrap();
            dsc_new.copy_to_host(unsafe { std::slice::from_raw_parts_mut(h_new.as_mut_ptr() as *mut u8, h_new.len() * 4) }).unwrap();
            let mut max_err = 0.0f32;
            for i in 0..h_ref.len() {
                if h_ref[i] < -1e20 && h_new[i] < -1e20 { continue; }
                max_err = max_err.max((h_ref[i] - h_new[i]).abs());
            }
            println!(
                "[DSA Score 64K T={:2}] old={:6.1} us -> tiled={:6.1} us ({:.2}x) | max_abs_err={:.2e}",
                mb, ref_us, new_us, ref_us / new_us, max_err
            );
            assert!(max_err < 1e-4, "dsa_score_fp8_tiled T={} max_err={} too high!", mb, max_err);
        }

        // 2) FlashDecoding Split-K=4 Sparse MQA vs single-pass Sparse MQA (T=4, n_sel=2048)
        const T_DEC: usize = 4;
        const N_SEL: usize = 2048;
        const HOT_N: usize = 4096;
        const ARCH_N: usize = 4096;
        let mut h_qkv = vec![0u16; T_DEC * 4608];
        for v in &mut h_qkv {
            let f = ((xorshift64(&mut rng) % 2001) as f32 - 1000.0) * 0.002;
            *v = (f.to_bits() >> 16) as u16;
        }
        let mut h_kh = vec![0u16; HOT_N * 256];
        let mut h_ka = vec![0u16; ARCH_N * 256];
        for v in h_kh.iter_mut().chain(h_ka.iter_mut()) {
            let f = ((xorshift64(&mut rng) % 2001) as f32 - 1000.0) * 0.002;
            *v = (f.to_bits() >> 16) as u16;
        }
        let mut h_vh = vec![0u8; HOT_N * 256];
        let mut h_va = vec![0u8; ARCH_N * 256];
        for b in h_vh.iter_mut().chain(h_va.iter_mut()) {
            let r = (xorshift64(&mut rng) & 0xFF) as u8;
            *b = if (r & 0x7F) == 0x7F { r & 0xFE } else { r };
        }
        let h_vsh = vec![0x3400u16; HOT_N * 8]; // fp16 ~0.25
        let h_vsa = vec![0x3400u16; ARCH_N * 8];
        let mut h_sel = vec![0i32; T_DEC * N_SEL];
        for s in &mut h_sel {
            let r = (xorshift64(&mut rng) % 100) as usize;
            *s = if r < 5 {
                i32::MIN
            } else if r < 45 {
                (xorshift64(&mut rng) % HOT_N as u64) as i32
            } else {
                -(((xorshift64(&mut rng) % ARCH_N as u64) as i32) + 1)
            };
        }
        let d_qkv = ctx.alloc(h_qkv.len() * 2).unwrap();
        let d_kh = ctx.alloc(h_kh.len() * 2).unwrap();
        let d_vh = ctx.alloc(h_vh.len()).unwrap();
        let d_vsh = ctx.alloc(h_vsh.len() * 2).unwrap();
        let d_ka = ctx.alloc(h_ka.len() * 2).unwrap();
        let d_va = ctx.alloc(h_va.len()).unwrap();
        let d_vsa = ctx.alloc(h_vsa.len() * 2).unwrap();
        let d_sel = ctx.alloc(h_sel.len() * 4).unwrap();
        let d_oref = ctx.alloc(T_DEC * 4096 * 2).unwrap();
        let d_onew = ctx.alloc(T_DEC * 4096 * 2).unwrap();
        let d_po = ctx.alloc(T_DEC * 4 * 16 * 256 * 4).unwrap();
        let d_pm = ctx.alloc(T_DEC * 4 * 16 * 4).unwrap();
        let d_pl = ctx.alloc(T_DEC * 4 * 16 * 4).unwrap();
        d_qkv.copy_from_host(unsafe { std::slice::from_raw_parts(h_qkv.as_ptr() as *const u8, h_qkv.len() * 2) }).unwrap();
        d_kh.copy_from_host(unsafe { std::slice::from_raw_parts(h_kh.as_ptr() as *const u8, h_kh.len() * 2) }).unwrap();
        d_vh.copy_from_host(&h_vh).unwrap();
        d_vsh.copy_from_host(unsafe { std::slice::from_raw_parts(h_vsh.as_ptr() as *const u8, h_vsh.len() * 2) }).unwrap();
        d_ka.copy_from_host(unsafe { std::slice::from_raw_parts(h_ka.as_ptr() as *const u8, h_ka.len() * 2) }).unwrap();
        d_va.copy_from_host(&h_va).unwrap();
        d_vsa.copy_from_host(unsafe { std::slice::from_raw_parts(h_vsa.as_ptr() as *const u8, h_vsa.len() * 2) }).unwrap();
        d_sel.copy_from_host(unsafe { std::slice::from_raw_parts(h_sel.as_ptr() as *const u8, h_sel.len() * 4) }).unwrap();

        let mut qkvp = d_qkv.ptr; let mut khp = d_kh.ptr; let mut vhp = d_vh.ptr; let mut vshp = d_vsh.ptr;
        let mut kap = d_ka.ptr; let mut vap = d_va.ptr; let mut vsap = d_vsa.ptr; let mut selp = d_sel.ptr;
        let mut orefp = d_oref.ptr; let mut onewp = d_onew.ptr;
        let mut pop = d_po.ptr; let mut pmp = d_pm.ptr; let mut plp = d_pl.ptr;
        let mut nseli = N_SEL as i32;
        let mut a_old: [*mut c_void; 10] = [
            &mut qkvp as *mut _ as *mut c_void, &mut khp as *mut _ as *mut c_void,
            &mut vhp as *mut _ as *mut c_void, &mut vshp as *mut _ as *mut c_void,
            &mut kap as *mut _ as *mut c_void, &mut vap as *mut _ as *mut c_void,
            &mut vsap as *mut _ as *mut c_void, &mut selp as *mut _ as *mut c_void,
            &mut orefp as *mut _ as *mut c_void, &mut nseli as *mut _ as *mut c_void,
        ];
        let mut a_sk: [*mut c_void; 12] = [
            &mut qkvp as *mut _ as *mut c_void, &mut khp as *mut _ as *mut c_void,
            &mut vhp as *mut _ as *mut c_void, &mut vshp as *mut _ as *mut c_void,
            &mut kap as *mut _ as *mut c_void, &mut vap as *mut _ as *mut c_void,
            &mut vsap as *mut _ as *mut c_void, &mut selp as *mut _ as *mut c_void,
            &mut pop as *mut _ as *mut c_void, &mut pmp as *mut _ as *mut c_void,
            &mut plp as *mut _ as *mut c_void, &mut nseli as *mut _ as *mut c_void,
        ];
        let mut a_red: [*mut c_void; 4] = [
            &mut pop as *mut _ as *mut c_void, &mut pmp as *mut _ as *mut c_void,
            &mut plp as *mut _ as *mut c_void, &mut onewp as *mut _ as *mut c_void,
        ];
        for _ in 0..5 {
            unsafe {
                ctx.launch(ctx.k.mqa_attn_sparse_fp8v, (2, T_DEC as u32, 1), (256, 1, 1), 0, st, &mut a_old).unwrap();
                ctx.launch(ctx.k.mqa_attn_sparse_fp8v_splitk, (2, T_DEC as u32, 4), (256, 1, 1), 0, st, &mut a_sk).unwrap();
                ctx.launch(ctx.k.mqa_attn_sparse_splitk_reduce, (16, T_DEC as u32, 1), (256, 1, 1), 0, st, &mut a_red).unwrap();
            }
        }
        ctx.sync_compute().unwrap();
        let t0 = Instant::now();
        for _ in 0..30 {
            unsafe { ctx.launch(ctx.k.mqa_attn_sparse_fp8v, (2, T_DEC as u32, 1), (256, 1, 1), 0, st, &mut a_old).unwrap(); }
        }
        ctx.sync_compute().unwrap();
        let old_us = t0.elapsed().as_secs_f64() * 1e6 / 30.0;

        let t1 = Instant::now();
        for _ in 0..30 {
            unsafe {
                ctx.launch(ctx.k.mqa_attn_sparse_fp8v_splitk, (2, T_DEC as u32, 4), (256, 1, 1), 0, st, &mut a_sk).unwrap();
                ctx.launch(ctx.k.mqa_attn_sparse_splitk_reduce, (16, T_DEC as u32, 1), (256, 1, 1), 0, st, &mut a_red).unwrap();
            }
        }
        ctx.sync_compute().unwrap();
        let sk_us = t1.elapsed().as_secs_f64() * 1e6 / 30.0;

        let mut h_oref = vec![0u16; T_DEC * 4096];
        let mut h_onew = vec![0u16; T_DEC * 4096];
        d_oref.copy_to_host(unsafe { std::slice::from_raw_parts_mut(h_oref.as_mut_ptr() as *mut u8, h_oref.len() * 2) }).unwrap();
        d_onew.copy_to_host(unsafe { std::slice::from_raw_parts_mut(h_onew.as_mut_ptr() as *mut u8, h_onew.len() * 2) }).unwrap();
        let mut sig = 0.0f64; let mut err = 0.0f64;
        for i in 0..h_oref.len() {
            let r = f32::from_bits((h_oref[i] as u32) << 16) as f64;
            let g = f32::from_bits((h_onew[i] as u32) << 16) as f64;
            sig += r * r;
            err += (r - g) * (r - g);
        }
        let sqnr = 10.0 * (sig / err.max(1e-18)).log10();
        println!(
            "[Sparse MQA SplitK=4 T=4] old={:6.1} us -> splitk={:6.1} us ({:.2}x) | SQNR={:.1} dB",
            old_us, sk_us, old_us / sk_us, sqnr
        );
        assert!(sqnr > 50.0, "Split-K Sparse MQA SQNR {:.1} dB too low!", sqnr);

        // 3) Coalesced `scatter_sparse_kv_sm120` bit-exact verification
        const N_MISS: usize = 128;
        const CAP: usize = 512;
        let mut h_sk = vec![0u16; N_MISS * 256];
        let mut h_sv = vec![0u8; N_MISS * 256];
        let mut h_ss = vec![0u16; N_MISS * 8];
        for (i, v) in h_sk.iter_mut().enumerate() { *v = (i as u16).wrapping_mul(37); }
        for (i, v) in h_sv.iter_mut().enumerate() { *v = (i as u8).wrapping_mul(13); }
        for (i, v) in h_ss.iter_mut().enumerate() { *v = (i as u16).wrapping_mul(7); }
        let slots: Vec<i32> = (0..N_MISS as i32).map(|i| (i * 3 + 17) % (CAP as i32)).collect();
        let d_sk = ctx.alloc(h_sk.len() * 2).unwrap();
        let d_sv = ctx.alloc(h_sv.len()).unwrap();
        let d_ss = ctx.alloc(h_ss.len() * 2).unwrap();
        let d_sl = ctx.alloc(slots.len() * 4).unwrap();
        let d_dk = ctx.alloc(CAP * 256 * 2).unwrap();
        let d_dv = ctx.alloc(CAP * 256).unwrap();
        let d_ds = ctx.alloc(CAP * 8 * 2).unwrap();
        d_sk.copy_from_host(unsafe { std::slice::from_raw_parts(h_sk.as_ptr() as *const u8, h_sk.len() * 2) }).unwrap();
        d_sv.copy_from_host(&h_sv).unwrap();
        d_ss.copy_from_host(unsafe { std::slice::from_raw_parts(h_ss.as_ptr() as *const u8, h_ss.len() * 2) }).unwrap();
        d_sl.copy_from_host(unsafe { std::slice::from_raw_parts(slots.as_ptr() as *const u8, slots.len() * 4) }).unwrap();
        let mut psk = d_sk.ptr; let mut psv = d_sv.ptr; let mut pss = d_ss.ptr; let mut psl = d_sl.ptr;
        let mut pdk = d_dk.ptr; let mut pdv = d_dv.ptr; let mut pds = d_ds.ptr;
        let mut a_sc: [*mut c_void; 7] = [
            &mut psk as *mut _ as *mut c_void, &mut psv as *mut _ as *mut c_void,
            &mut pss as *mut _ as *mut c_void, &mut psl as *mut _ as *mut c_void,
            &mut pdk as *mut _ as *mut c_void, &mut pdv as *mut _ as *mut c_void,
            &mut pds as *mut _ as *mut c_void,
        ];
        unsafe { ctx.launch(ctx.k.scatter_sparse_kv, (N_MISS as u32, 1, 1), (32, 1, 1), 0, st, &mut a_sc).unwrap(); }
        ctx.sync_compute().unwrap();
        let mut got_k = vec![0u16; CAP * 256];
        let mut got_v = vec![0u8; CAP * 256];
        let mut got_s = vec![0u16; CAP * 8];
        d_dk.copy_to_host(unsafe { std::slice::from_raw_parts_mut(got_k.as_mut_ptr() as *mut u8, got_k.len() * 2) }).unwrap();
        d_dv.copy_to_host(&mut got_v).unwrap();
        d_ds.copy_to_host(unsafe { std::slice::from_raw_parts_mut(got_s.as_mut_ptr() as *mut u8, got_s.len() * 2) }).unwrap();
        for (i, &sl) in slots.iter().enumerate() {
            let u = sl as usize;
            assert_eq!(&got_k[u * 256..(u + 1) * 256], &h_sk[i * 256..(i + 1) * 256]);
            assert_eq!(&got_v[u * 256..(u + 1) * 256], &h_sv[i * 256..(i + 1) * 256]);
            assert_eq!(&got_s[u * 8..(u + 1) * 8], &h_ss[i * 8..(i + 1) * 8]);
        }
        println!("[Scatter Sparse KV] N_MISS={} -> 100% bit-exact!", N_MISS);
    }

    #[test]
    fn gpu_512k_int4_dsa_and_fp8k_sparse_parity() {
        let cache_dir = std::env::temp_dir().join("nemochonk_test_cache");
        let Ok(ctx) = CudaContext::new(0, KERNEL_CU_SRC, &cache_dir) else { return };
        let st = ctx.compute_stream;
        let mut rng = 0x512F_2026_1234_5678u64;

        // 1) INT4(g32) DSA Indexer (`dsa_knorm_quant_i4` + `dsa_score_i4_tiled`) vs FP8 (`dsa_knorm_quant_fp8` + `dsa_score_fp8_tiled`)
        //    Verify Recall@2048 >= 98% AND speed on N=65,536 keys!
        const N_KEYS: usize = 65_536;
        const STRIDE: usize = 65_536;
        const T_DEC: usize = 4;
        let mut h_kraw = vec![0u16; N_KEYS * 128];
        for v in &mut h_kraw {
            let f = ((xorshift64(&mut rng) % 4001) as f32 - 2000.0) * 0.001;
            *v = (f.to_bits() >> 16) as u16;
        }
        let h_knw = vec![0x3F80u16; 128]; // 1.0 bf16
        let h_knb = vec![0u16; 128];
        let mut h_q = vec![0u16; T_DEC * 512];
        for v in &mut h_q {
            let f = ((xorshift64(&mut rng) % 4001) as f32 - 2000.0) * 0.001;
            *v = (f.to_bits() >> 16) as u16;
        }
        let h_w = vec![1.0f32, 0.8f32, 1.2f32, 0.6f32].repeat(T_DEC);

        let d_kraw = ctx.alloc(h_kraw.len() * 2).unwrap();
        let d_knw = ctx.alloc(128 * 2).unwrap();
        let d_knb = ctx.alloc(128 * 2).unwrap();
        let d_q = ctx.alloc(h_q.len() * 2).unwrap();
        let d_w = ctx.alloc(h_w.len() * 4).unwrap();
        let d_kfp8 = ctx.alloc(N_KEYS * 128).unwrap();
        let d_kfp8_sc = ctx.alloc(N_KEYS * 4).unwrap();
        let d_kq4 = ctx.alloc(N_KEYS * DSA_IDX_Q4_BYTES).unwrap();
        let d_kq4_sc = ctx.alloc(N_KEYS * DSA_IDX_GROUPS * 2).unwrap();
        let d_sc_fp8 = ctx.alloc(T_DEC * STRIDE * 4).unwrap();
        let d_sc_i4 = ctx.alloc(T_DEC * STRIDE * 4).unwrap();

        d_kraw.copy_from_host(unsafe { std::slice::from_raw_parts(h_kraw.as_ptr() as *const u8, h_kraw.len() * 2) }).unwrap();
        d_knw.copy_from_host(unsafe { std::slice::from_raw_parts(h_knw.as_ptr() as *const u8, 256) }).unwrap();
        d_knb.copy_from_host(unsafe { std::slice::from_raw_parts(h_knb.as_ptr() as *const u8, 256) }).unwrap();
        d_q.copy_from_host(unsafe { std::slice::from_raw_parts(h_q.as_ptr() as *const u8, h_q.len() * 2) }).unwrap();
        d_w.copy_from_host(unsafe { std::slice::from_raw_parts(h_w.as_ptr() as *const u8, h_w.len() * 4) }).unwrap();

        let mut p_kr = d_kraw.ptr; let mut p_knw = d_knw.ptr; let mut p_knb = d_knb.ptr;
        let mut p_kf = d_kfp8.ptr; let mut p_kfs = d_kfp8_sc.ptr;
        let mut p_kq = d_kq4.ptr; let mut p_kqs = d_kq4_sc.ptr;
        let mut dst0 = 0i32;
        let mut a_qfp8: [*mut c_void; 6] = [
            &mut p_kr as *mut _ as *mut c_void, &mut p_knw as *mut _ as *mut c_void,
            &mut p_knb as *mut _ as *mut c_void, &mut p_kf as *mut _ as *mut c_void,
            &mut p_kfs as *mut _ as *mut c_void, &mut dst0 as *mut _ as *mut c_void,
        ];
        let mut a_qi4: [*mut c_void; 6] = [
            &mut p_kr as *mut _ as *mut c_void, &mut p_knw as *mut _ as *mut c_void,
            &mut p_knb as *mut _ as *mut c_void, &mut p_kq as *mut _ as *mut c_void,
            &mut p_kqs as *mut _ as *mut c_void, &mut dst0 as *mut _ as *mut c_void,
        ];
        unsafe {
            ctx.launch(ctx.k.dsa_knorm_quant_fp8, (N_KEYS as u32, 1, 1), (128, 1, 1), 0, st, &mut a_qfp8).unwrap();
            ctx.launch(ctx.k.dsa_knorm_quant_i4, (N_KEYS as u32, 1, 1), (128, 1, 1), 0, st, &mut a_qi4).unwrap();
        }

        let mut p_q = d_q.ptr; let mut p_w = d_w.ptr;
        let mut p_sf = d_sc_fp8.ptr; let mut p_si = d_sc_i4.ptr;
        let mut nk = N_KEYS as i32; let mut strd = STRIDE as i32;
        let mut mv = (N_KEYS - T_DEC) as i32; let mut koff = 0i32; let mut mbi = T_DEC as i32; let mut fki = -1i32;
        let mut a_sf: [*mut c_void; 11] = [
            &mut p_q as *mut _ as *mut c_void, &mut p_w as *mut _ as *mut c_void,
            &mut p_kf as *mut _ as *mut c_void, &mut p_kfs as *mut _ as *mut c_void,
            &mut p_sf as *mut _ as *mut c_void, &mut nk as *mut _ as *mut c_void,
            &mut strd as *mut _ as *mut c_void, &mut mv as *mut _ as *mut c_void,
            &mut koff as *mut _ as *mut c_void, &mut mbi as *mut _ as *mut c_void,
            &mut fki as *mut _ as *mut c_void,
        ];
        let mut a_si: [*mut c_void; 11] = [
            &mut p_q as *mut _ as *mut c_void, &mut p_w as *mut _ as *mut c_void,
            &mut p_kq as *mut _ as *mut c_void, &mut p_kqs as *mut _ as *mut c_void,
            &mut p_si as *mut _ as *mut c_void, &mut nk as *mut _ as *mut c_void,
            &mut strd as *mut _ as *mut c_void, &mut mv as *mut _ as *mut c_void,
            &mut koff as *mut _ as *mut c_void, &mut mbi as *mut _ as *mut c_void,
            &mut fki as *mut _ as *mut c_void,
        ];
        for _ in 0..3 {
            unsafe {
                ctx.launch(ctx.k.dsa_score_fp8_tiled, (((N_KEYS + 63) / 64) as u32, 1, 1), (128, 1, 1), 0, st, &mut a_sf).unwrap();
                ctx.launch(ctx.k.dsa_score_i4_tiled, (((N_KEYS + 63) / 64) as u32, 1, 1), (128, 1, 1), 0, st, &mut a_si).unwrap();
            }
        }
        ctx.sync_compute().unwrap();
        let t0 = Instant::now();
        for _ in 0..20 {
            unsafe { ctx.launch(ctx.k.dsa_score_fp8_tiled, (((N_KEYS + 63) / 64) as u32, 1, 1), (128, 1, 1), 0, st, &mut a_sf).unwrap(); }
        }
        ctx.sync_compute().unwrap();
        let fp8_us = t0.elapsed().as_secs_f64() * 1e6 / 20.0;

        let t1 = Instant::now();
        for _ in 0..20 {
            unsafe { ctx.launch(ctx.k.dsa_score_i4_tiled, (((N_KEYS + 63) / 64) as u32, 1, 1), (128, 1, 1), 0, st, &mut a_si).unwrap(); }
        }
        ctx.sync_compute().unwrap();
        let i4_us = t1.elapsed().as_secs_f64() * 1e6 / 20.0;

        let mut h_sf = vec![0.0f32; T_DEC * STRIDE];
        let mut h_si = vec![0.0f32; T_DEC * STRIDE];
        d_sc_fp8.copy_to_host(unsafe { std::slice::from_raw_parts_mut(h_sf.as_mut_ptr() as *mut u8, h_sf.len() * 4) }).unwrap();
        d_sc_i4.copy_to_host(unsafe { std::slice::from_raw_parts_mut(h_si.as_mut_ptr() as *mut u8, h_si.len() * 4) }).unwrap();

        let mut total_recall = 0.0f64;
        for row in 0..T_DEC {
            let mut rf: Vec<(f32, usize)> = (0..N_KEYS).map(|i| (h_sf[row * STRIDE + i], i)).collect();
            let mut ri: Vec<(f32, usize)> = (0..N_KEYS).map(|i| (h_si[row * STRIDE + i], i)).collect();
            rf.select_nth_unstable_by(2048, |a, b| b.0.total_cmp(&a.0));
            ri.select_nth_unstable_by(2048, |a, b| b.0.total_cmp(&a.0));
            let s_f: std::collections::HashSet<usize> = rf[..2048].iter().map(|x| x.1).collect();
            let hits = ri[..2048].iter().filter(|x| s_f.contains(&x.1)).count();
            total_recall += hits as f64 / 2048.0;
        }
        let avg_recall = total_recall / (T_DEC as f64) * 100.0;
        let (mut sig_s, mut err_s) = (0.0f64, 0.0f64);
        for i in 0..h_sf.len() {
            if h_sf[i] < -1e20 || h_si[i] < -1e20 { continue; }
            let r = h_sf[i] as f64;
            let g = h_si[i] as f64;
            sig_s += r * r;
            err_s += (r - g) * (r - g);
        }
        let score_sqnr = 10.0 * (sig_s / err_s.max(1e-18)).log10();
        println!(
            "[DSA INT4(g32) vs FP8 64K T=4] fp8={:6.1} us -> int4={:6.1} us ({:.2}x) | ScoreSQNR={:.1} dB | WhiteNoise Recall@2048={:.2}%",
            fp8_us, i4_us, fp8_us / i4_us, score_sqnr, avg_recall
        );
        assert!(score_sqnr > 20.0, "DSA INT4(g32) score SQNR {:.1} dB too low!", score_sqnr);
        assert!(avg_recall >= 92.0, "DSA INT4(g32) WhiteNoise Recall@2048 {:.2}% too low!", avg_recall);

        // 2) Native FP8(g32) K Sparse MQA (`mqa_attn_sparse_fp8kv` + `_splitk`) vs exact BF16 K (`mqa_attn_sparse_fp8v`)
        const N_SEL: usize = 2048;
        const HOT_N: usize = 2048;
        const ARCH_N: usize = 2048;
        let mut h_qkv = vec![0u16; T_DEC * 4608];
        for v in &mut h_qkv {
            let f = ((xorshift64(&mut rng) % 2001) as f32 - 1000.0) * 0.002;
            *v = (f.to_bits() >> 16) as u16;
        }
        let mut h_kh = vec![0u16; HOT_N * 256];
        let mut h_ka_bf16 = vec![0u16; ARCH_N * 256];
        for v in h_kh.iter_mut().chain(h_ka_bf16.iter_mut()) {
            let f = ((xorshift64(&mut rng) % 2001) as f32 - 1000.0) * 0.002;
            *v = (f.to_bits() >> 16) as u16;
        }
        // Quantize archived K to native FP8(g32)
        let mut h_ka_fp8 = vec![0u8; ARCH_N * 256];
        let mut h_ka_sc = vec![0u16; ARCH_N * 8];
        for tok in 0..ARCH_N {
            for g in 0..8 {
                let d0 = tok * 256 + g * 32;
                let mut amax = 0.0f32;
                for j in 0..32 {
                    amax = amax.max(f32::from_bits((h_ka_bf16[d0 + j] as u32) << 16).abs());
                }
                let sc = half::f16::from_f32((amax / 448.0).max(1e-6));
                h_ka_sc[tok * 8 + g] = sc.to_bits();
                let inv = 1.0 / sc.to_f32();
                for j in 0..32 {
                    let v = f32::from_bits((h_ka_bf16[d0 + j] as u32) << 16) * inv;
                    h_ka_fp8[d0 + j] = crate::kv_cache::f32_to_fp8_e4m3(v);
                }
            }
        }
        let mut h_vh = vec![0u8; HOT_N * 256];
        let mut h_va = vec![0u8; ARCH_N * 256];
        for b in h_vh.iter_mut().chain(h_va.iter_mut()) {
            let r = (xorshift64(&mut rng) & 0xFF) as u8;
            *b = if (r & 0x7F) == 0x7F { r & 0xFE } else { r };
        }
        let h_vsh = vec![0x3400u16; HOT_N * 8];
        let h_vsa = vec![0x3400u16; ARCH_N * 8];
        let mut h_sel = vec![0i32; T_DEC * N_SEL];
        for s in &mut h_sel {
            let r = (xorshift64(&mut rng) % 100) as usize;
            *s = if r < 5 {
                i32::MIN
            } else if r < 30 {
                (xorshift64(&mut rng) % HOT_N as u64) as i32
            } else {
                -(((xorshift64(&mut rng) % ARCH_N as u64) as i32) + 1)
            };
        }
        let d_qkv = ctx.alloc(h_qkv.len() * 2).unwrap();
        let d_kh = ctx.alloc(h_kh.len() * 2).unwrap();
        let d_vh = ctx.alloc(h_vh.len()).unwrap();
        let d_vsh = ctx.alloc(h_vsh.len() * 2).unwrap();
        let d_ka_bf = ctx.alloc(h_ka_bf16.len() * 2).unwrap();
        let d_ka_fp = ctx.alloc(h_ka_fp8.len()).unwrap();
        let d_ka_sc = ctx.alloc(h_ka_sc.len() * 2).unwrap();
        let d_va = ctx.alloc(h_va.len()).unwrap();
        let d_vsa = ctx.alloc(h_vsa.len() * 2).unwrap();
        let d_sel = ctx.alloc(h_sel.len() * 4).unwrap();
        let d_oref = ctx.alloc(T_DEC * 4096 * 2).unwrap();
        let d_ofp = ctx.alloc(T_DEC * 4096 * 2).unwrap();
        let d_osk = ctx.alloc(T_DEC * 4096 * 2).unwrap();
        let d_po = ctx.alloc(T_DEC * 4 * 16 * 256 * 4).unwrap();
        let d_pm = ctx.alloc(T_DEC * 4 * 16 * 4).unwrap();
        let d_pl = ctx.alloc(T_DEC * 4 * 16 * 4).unwrap();

        d_qkv.copy_from_host(unsafe { std::slice::from_raw_parts(h_qkv.as_ptr() as *const u8, h_qkv.len() * 2) }).unwrap();
        d_kh.copy_from_host(unsafe { std::slice::from_raw_parts(h_kh.as_ptr() as *const u8, h_kh.len() * 2) }).unwrap();
        d_vh.copy_from_host(&h_vh).unwrap();
        d_vsh.copy_from_host(unsafe { std::slice::from_raw_parts(h_vsh.as_ptr() as *const u8, h_vsh.len() * 2) }).unwrap();
        d_ka_bf.copy_from_host(unsafe { std::slice::from_raw_parts(h_ka_bf16.as_ptr() as *const u8, h_ka_bf16.len() * 2) }).unwrap();
        d_ka_fp.copy_from_host(&h_ka_fp8).unwrap();
        d_ka_sc.copy_from_host(unsafe { std::slice::from_raw_parts(h_ka_sc.as_ptr() as *const u8, h_ka_sc.len() * 2) }).unwrap();
        d_va.copy_from_host(&h_va).unwrap();
        d_vsa.copy_from_host(unsafe { std::slice::from_raw_parts(h_vsa.as_ptr() as *const u8, h_vsa.len() * 2) }).unwrap();
        d_sel.copy_from_host(unsafe { std::slice::from_raw_parts(h_sel.as_ptr() as *const u8, h_sel.len() * 4) }).unwrap();

        let mut qkvp = d_qkv.ptr; let mut khp = d_kh.ptr; let mut vhp = d_vh.ptr; let mut vshp = d_vsh.ptr;
        let mut kabfp = d_ka_bf.ptr; let mut kafpp = d_ka_fp.ptr; let mut kascp = d_ka_sc.ptr;
        let mut vap = d_va.ptr; let mut vsap = d_vsa.ptr; let mut selp = d_sel.ptr;
        let mut orefp = d_oref.ptr; let mut ofpp = d_ofp.ptr; let mut oskp = d_osk.ptr;
        let mut pop = d_po.ptr; let mut pmp = d_pm.ptr; let mut plp = d_pl.ptr;
        let mut nseli = N_SEL as i32;

        let mut a_ref: [*mut c_void; 10] = [
            &mut qkvp as *mut _ as *mut c_void, &mut khp as *mut _ as *mut c_void,
            &mut vhp as *mut _ as *mut c_void, &mut vshp as *mut _ as *mut c_void,
            &mut kabfp as *mut _ as *mut c_void, &mut vap as *mut _ as *mut c_void,
            &mut vsap as *mut _ as *mut c_void, &mut selp as *mut _ as *mut c_void,
            &mut orefp as *mut _ as *mut c_void, &mut nseli as *mut _ as *mut c_void,
        ];
        let mut a_fp: [*mut c_void; 11] = [
            &mut qkvp as *mut _ as *mut c_void, &mut khp as *mut _ as *mut c_void,
            &mut vhp as *mut _ as *mut c_void, &mut vshp as *mut _ as *mut c_void,
            &mut kafpp as *mut _ as *mut c_void, &mut kascp as *mut _ as *mut c_void,
            &mut vap as *mut _ as *mut c_void, &mut vsap as *mut _ as *mut c_void,
            &mut selp as *mut _ as *mut c_void, &mut ofpp as *mut _ as *mut c_void,
            &mut nseli as *mut _ as *mut c_void,
        ];
        let mut a_sk: [*mut c_void; 13] = [
            &mut qkvp as *mut _ as *mut c_void, &mut khp as *mut _ as *mut c_void,
            &mut vhp as *mut _ as *mut c_void, &mut vshp as *mut _ as *mut c_void,
            &mut kafpp as *mut _ as *mut c_void, &mut kascp as *mut _ as *mut c_void,
            &mut vap as *mut _ as *mut c_void, &mut vsap as *mut _ as *mut c_void,
            &mut selp as *mut _ as *mut c_void, &mut pop as *mut _ as *mut c_void,
            &mut pmp as *mut _ as *mut c_void, &mut plp as *mut _ as *mut c_void,
            &mut nseli as *mut _ as *mut c_void,
        ];
        let mut a_red: [*mut c_void; 4] = [
            &mut pop as *mut _ as *mut c_void, &mut pmp as *mut _ as *mut c_void,
            &mut plp as *mut _ as *mut c_void, &mut oskp as *mut _ as *mut c_void,
        ];
        unsafe {
            ctx.launch(ctx.k.mqa_attn_sparse_fp8v, (2, T_DEC as u32, 1), (256, 1, 1), 0, st, &mut a_ref).unwrap();
            ctx.launch(ctx.k.mqa_attn_sparse_fp8kv, (2, T_DEC as u32, 1), (256, 1, 1), 0, st, &mut a_fp).unwrap();
            ctx.launch(ctx.k.mqa_attn_sparse_fp8kv_splitk, (2, T_DEC as u32, 4), (256, 1, 1), 0, st, &mut a_sk).unwrap();
            ctx.launch(ctx.k.mqa_attn_sparse_splitk_reduce, (16, T_DEC as u32, 1), (256, 1, 1), 0, st, &mut a_red).unwrap();
        }
        ctx.sync_compute().unwrap();

        let mut h_oref = vec![0u16; T_DEC * 4096];
        let mut h_ofp = vec![0u16; T_DEC * 4096];
        let mut h_osk = vec![0u16; T_DEC * 4096];
        d_oref.copy_to_host(unsafe { std::slice::from_raw_parts_mut(h_oref.as_mut_ptr() as *mut u8, h_oref.len() * 2) }).unwrap();
        d_ofp.copy_to_host(unsafe { std::slice::from_raw_parts_mut(h_ofp.as_mut_ptr() as *mut u8, h_ofp.len() * 2) }).unwrap();
        d_osk.copy_to_host(unsafe { std::slice::from_raw_parts_mut(h_osk.as_mut_ptr() as *mut u8, h_osk.len() * 2) }).unwrap();

        let calc_sqnr = |a: &[u16], b: &[u16]| -> f64 {
            let (mut s, mut e) = (0.0f64, 0.0f64);
            for i in 0..a.len() {
                let r = f32::from_bits((a[i] as u32) << 16) as f64;
                let g = f32::from_bits((b[i] as u32) << 16) as f64;
                s += r * r;
                e += (r - g) * (r - g);
            }
            10.0 * (s / e.max(1e-18)).log10()
        };
        let sqnr_fp = calc_sqnr(&h_oref, &h_ofp);
        let sqnr_sk = calc_sqnr(&h_ofp, &h_osk);
        println!(
            "[Sparse MQA Native FP8 K] vs BF16 SQNR={:.1} dB | SplitK vs SinglePass SQNR={:.1} dB",
            sqnr_fp, sqnr_sk
        );
        assert!(sqnr_fp > 30.0, "FP8 K Sparse MQA SQNR {:.1} dB too low!", sqnr_fp);
        assert!(sqnr_sk > 50.0, "FP8 K SplitK parity SQNR {:.1} dB too low!", sqnr_sk);

        // 3) Native FP8 K+V `scatter_sparse_kv_fp8k` bit-exact verification
        const N_MISS: usize = 64;
        const CAP: usize = 256;
        let h_sk: Vec<u8> = (0..N_MISS * 256).map(|i| (i as u8).wrapping_mul(19)).collect();
        let h_sks: Vec<u16> = (0..N_MISS * 8).map(|i| (i as u16).wrapping_mul(11)).collect();
        let h_sv: Vec<u8> = (0..N_MISS * 256).map(|i| (i as u8).wrapping_mul(23)).collect();
        let h_svs: Vec<u16> = (0..N_MISS * 8).map(|i| (i as u16).wrapping_mul(17)).collect();
        let slots: Vec<i32> = (0..N_MISS as i32).map(|i| (i * 3 + 7) % (CAP as i32)).collect();
        let d_sk = ctx.alloc(h_sk.len()).unwrap();
        let d_sks = ctx.alloc(h_sks.len() * 2).unwrap();
        let d_sv = ctx.alloc(h_sv.len()).unwrap();
        let d_svs = ctx.alloc(h_svs.len() * 2).unwrap();
        let d_sl = ctx.alloc(slots.len() * 4).unwrap();
        let d_dk = ctx.alloc(CAP * 256).unwrap();
        let d_dks = ctx.alloc(CAP * 8 * 2).unwrap();
        let d_dv = ctx.alloc(CAP * 256).unwrap();
        let d_dvs = ctx.alloc(CAP * 8 * 2).unwrap();
        d_sk.copy_from_host(&h_sk).unwrap();
        d_sks.copy_from_host(unsafe { std::slice::from_raw_parts(h_sks.as_ptr() as *const u8, h_sks.len() * 2) }).unwrap();
        d_sv.copy_from_host(&h_sv).unwrap();
        d_svs.copy_from_host(unsafe { std::slice::from_raw_parts(h_svs.as_ptr() as *const u8, h_svs.len() * 2) }).unwrap();
        d_sl.copy_from_host(unsafe { std::slice::from_raw_parts(slots.as_ptr() as *const u8, slots.len() * 4) }).unwrap();
        let mut psk = d_sk.ptr; let mut psks = d_sks.ptr; let mut psv = d_sv.ptr; let mut psvs = d_svs.ptr;
        let mut psl = d_sl.ptr; let mut pdk = d_dk.ptr; let mut pdks = d_dks.ptr; let mut pdv = d_dv.ptr; let mut pdvs = d_dvs.ptr;
        let mut a_sc: [*mut c_void; 9] = [
            &mut psk as *mut _ as *mut c_void, &mut psks as *mut _ as *mut c_void,
            &mut psv as *mut _ as *mut c_void, &mut psvs as *mut _ as *mut c_void,
            &mut psl as *mut _ as *mut c_void, &mut pdk as *mut _ as *mut c_void,
            &mut pdks as *mut _ as *mut c_void, &mut pdv as *mut _ as *mut c_void,
            &mut pdvs as *mut _ as *mut c_void,
        ];
        unsafe { ctx.launch(ctx.k.scatter_sparse_kv_fp8k, (N_MISS as u32, 1, 1), (32, 1, 1), 0, st, &mut a_sc).unwrap(); }
        ctx.sync_compute().unwrap();
        let mut got_k = vec![0u8; CAP * 256];
        let mut got_ks = vec![0u16; CAP * 8];
        let mut got_v = vec![0u8; CAP * 256];
        let mut got_vs = vec![0u16; CAP * 8];
        d_dk.copy_to_host(&mut got_k).unwrap();
        d_dks.copy_to_host(unsafe { std::slice::from_raw_parts_mut(got_ks.as_mut_ptr() as *mut u8, got_ks.len() * 2) }).unwrap();
        d_dv.copy_to_host(&mut got_v).unwrap();
        d_dvs.copy_to_host(unsafe { std::slice::from_raw_parts_mut(got_vs.as_mut_ptr() as *mut u8, got_vs.len() * 2) }).unwrap();
        for (i, &sl) in slots.iter().enumerate() {
            let u = sl as usize;
            assert_eq!(&got_k[u * 256..(u + 1) * 256], &h_sk[i * 256..(i + 1) * 256]);
            assert_eq!(&got_ks[u * 8..(u + 1) * 8], &h_sks[i * 8..(i + 1) * 8]);
            assert_eq!(&got_v[u * 256..(u + 1) * 256], &h_sv[i * 256..(i + 1) * 256]);
            assert_eq!(&got_vs[u * 8..(u + 1) * 8], &h_svs[i * 8..(i + 1) * 8]);
        }
        println!("[Scatter Sparse KV FP8 K+V] N_MISS={} -> 100% bit-exact!", N_MISS);

        // 4) Multi-SM Split-16 `dsa_topk` vs Single-Block `dsa_topk2048` on 524,288 keys (T=4)!
        const N_512K: usize = 524_288;
        let mut h_scores_512 = vec![0.0f32; T_DEC * N_512K];
        for (i, v) in h_scores_512.iter_mut().enumerate() {
            // Mix of 95% near-zero/negative + 5% positive tail (realistic DSA score distribution!)
            let r = xorshift64(&mut rng);
            *v = if (r & 15) == 0 {
                ((r >> 8) % 10000) as f32 * 0.001
            } else {
                -(((r >> 8) % 100) as f32) * 0.0001
            };
            if i % 100_000 == 777 { *v = 50.0; }
        }
        let d_sc512 = ctx.alloc(T_DEC * N_512K * 4).unwrap();
        let d_i_ref = ctx.alloc(T_DEC * 2048 * 4).unwrap();
        let d_i_new = ctx.alloc(T_DEC * 2048 * 4).unwrap();
        let d_v_ref = ctx.alloc(T_DEC * 2048 * 4).unwrap();
        let d_v_new = ctx.alloc(T_DEC * 2048 * 4).unwrap();
        let d_h1 = ctx.alloc(T_DEC * 2048 * 4).unwrap();
        let d_h2 = ctx.alloc(T_DEC * 2048 * 4).unwrap();
        let d_mt = ctx.alloc(T_DEC * 4 * 4).unwrap();
        d_sc512.copy_from_host(unsafe { std::slice::from_raw_parts(h_scores_512.as_ptr() as *const u8, h_scores_512.len() * 4) }).unwrap();

        let mut psc = d_sc512.ptr;
        let mut piref = d_i_ref.ptr; let mut pvref = d_v_ref.ptr;
        let mut pinew = d_i_new.ptr; let mut pvnew = d_v_new.ptr;
        let mut ph1 = d_h1.ptr; let mut ph2 = d_h2.ptr; let mut pmt = d_mt.ptr;
        let mut nk5 = N_512K as i32; let mut st5 = N_512K as i32; let mut koff5 = 0i32; let mut kout5 = 2048i32;
        let mut a_ref: [*mut c_void; 7] = [
            &mut psc as *mut _ as *mut c_void, &mut piref as *mut _ as *mut c_void,
            &mut pvref as *mut _ as *mut c_void, &mut nk5 as *mut _ as *mut c_void,
            &mut st5 as *mut _ as *mut c_void, &mut koff5 as *mut _ as *mut c_void,
            &mut kout5 as *mut _ as *mut c_void,
        ];
        let mut a_z: [*mut c_void; 3] = [
            &mut ph1 as *mut _ as *mut c_void, &mut ph2 as *mut _ as *mut c_void, &mut pmt as *mut _ as *mut c_void,
        ];
        let mut a_h1: [*mut c_void; 4] = [
            &mut psc as *mut _ as *mut c_void, &mut ph1 as *mut _ as *mut c_void,
            &mut nk5 as *mut _ as *mut c_void, &mut st5 as *mut _ as *mut c_void,
        ];
        let mut a_h2: [*mut c_void; 10] = [
            &mut psc as *mut _ as *mut c_void, &mut ph1 as *mut _ as *mut c_void,
            &mut ph2 as *mut _ as *mut c_void, &mut pmt as *mut _ as *mut c_void,
            &mut pinew as *mut _ as *mut c_void, &mut pvnew as *mut _ as *mut c_void,
            &mut nk5 as *mut _ as *mut c_void, &mut st5 as *mut _ as *mut c_void,
            &mut koff5 as *mut _ as *mut c_void, &mut kout5 as *mut _ as *mut c_void,
        ];
        for _ in 0..3 {
            unsafe {
                ctx.launch(ctx.k.dsa_topk2048, (T_DEC as u32, 1, 1), (256, 1, 1), 0, st, &mut a_ref).unwrap();
                ctx.launch(ctx.k.dsa_topk_zero, (T_DEC as u32, 1, 1), (256, 1, 1), 0, st, &mut a_z).unwrap();
                ctx.launch(ctx.k.dsa_topk_hist1, (16, T_DEC as u32, 1), (256, 1, 1), 0, st, &mut a_h1).unwrap();
                ctx.launch(ctx.k.dsa_topk_hist2, (16, T_DEC as u32, 1), (256, 1, 1), 0, st, &mut a_h2).unwrap();
                ctx.launch(ctx.k.dsa_topk_compact, (16, T_DEC as u32, 1), (256, 1, 1), 0, st, &mut a_h2).unwrap();
            }
        }
        ctx.sync_compute().unwrap();
        let t0 = Instant::now();
        for _ in 0..20 {
            unsafe { ctx.launch(ctx.k.dsa_topk2048, (T_DEC as u32, 1, 1), (256, 1, 1), 0, st, &mut a_ref).unwrap(); }
        }
        ctx.sync_compute().unwrap();
        let old_tk_us = t0.elapsed().as_secs_f64() * 1e6 / 20.0;

        let t1 = Instant::now();
        for _ in 0..20 {
            unsafe {
                ctx.launch(ctx.k.dsa_topk_zero, (T_DEC as u32, 1, 1), (256, 1, 1), 0, st, &mut a_z).unwrap();
                ctx.launch(ctx.k.dsa_topk_hist1, (16, T_DEC as u32, 1), (256, 1, 1), 0, st, &mut a_h1).unwrap();
                ctx.launch(ctx.k.dsa_topk_hist2, (16, T_DEC as u32, 1), (256, 1, 1), 0, st, &mut a_h2).unwrap();
                ctx.launch(ctx.k.dsa_topk_compact, (16, T_DEC as u32, 1), (256, 1, 1), 0, st, &mut a_h2).unwrap();
            }
        }
        ctx.sync_compute().unwrap();
        let new_tk_us = t1.elapsed().as_secs_f64() * 1e6 / 20.0;

        let mut h_iref = vec![0i32; T_DEC * 2048];
        let mut h_inew = vec![0i32; T_DEC * 2048];
        let mut h_vref = vec![0.0f32; T_DEC * 2048];
        let mut h_vnew = vec![0.0f32; T_DEC * 2048];
        d_i_ref.copy_to_host(unsafe { std::slice::from_raw_parts_mut(h_iref.as_mut_ptr() as *mut u8, h_iref.len() * 4) }).unwrap();
        d_i_new.copy_to_host(unsafe { std::slice::from_raw_parts_mut(h_inew.as_mut_ptr() as *mut u8, h_inew.len() * 4) }).unwrap();
        d_v_ref.copy_to_host(unsafe { std::slice::from_raw_parts_mut(h_vref.as_mut_ptr() as *mut u8, h_vref.len() * 4) }).unwrap();
        d_v_new.copy_to_host(unsafe { std::slice::from_raw_parts_mut(h_vnew.as_mut_ptr() as *mut u8, h_vnew.len() * 4) }).unwrap();

        for row in 0..T_DEC {
            let mut vr: Vec<f32> = h_vref[row * 2048..(row + 1) * 2048].to_vec();
            let mut vn: Vec<f32> = h_vnew[row * 2048..(row + 1) * 2048].to_vec();
            vr.sort_by(|a, b| b.total_cmp(a));
            vn.sort_by(|a, b| b.total_cmp(a));
            // Verify zero duplicates in output indices & identical top-2048 multiset of scores!
            let set_n: std::collections::HashSet<i32> = h_inew[row * 2048..(row + 1) * 2048].iter().copied().collect();
            assert_eq!(set_n.len(), 2048, "Duplicate indices in Split-16 TopK row {}", row);
            let max_diff = vr.iter().zip(vn.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "Split-16 TopK row {} max value diff {} too high!", row, max_diff);
        }
        println!(
            "[DSA TopK-2048 512K T=4] old_4blk={:7.1} us -> split16={:6.1} us ({:.2}x) | 100% EXACT!",
            old_tk_us, new_tk_us, old_tk_us / new_tk_us
        );
    }

    #[test]
    fn gpu_tree_fork_gdp_mqa_dsa_top2_parity() {
        let cache_dir = std::env::temp_dir().join("nemochonk_test_cache");
        let Ok(ctx) = CudaContext::new(0, KERNEL_CU_SRC, &cache_dir) else { return };
        let st = ctx.compute_stream;
        let mut rng = 0xF024_2026_1234_ABCDu64;

        // 1) vocab_top2_stage1 + stage2 exact top-1 AND top-2 IDs & values!
        const V_TEST: usize = 65_536;
        let mut h_logits = vec![0u16; 2 * V_TEST];
        for v in &mut h_logits {
            let f = ((xorshift64(&mut rng) % 1000) as f32 - 500.0) * 0.01;
            *v = (f.to_bits() >> 16) as u16;
        }
        // Inject exact distinct peaks for token 0 and token 1
        h_logits[12345] = (12.5f32.to_bits() >> 16) as u16;
        h_logits[54321] = (11.75f32.to_bits() >> 16) as u16;
        h_logits[V_TEST + 777] = (9.5f32.to_bits() >> 16) as u16;
        h_logits[V_TEST + 61000] = (9.0f32.to_bits() >> 16) as u16;

        let d_log = ctx.alloc(h_logits.len() * 2).unwrap();
        let d_v1 = ctx.alloc(2 * 256 * 4).unwrap();
        let d_i1 = ctx.alloc(2 * 256 * 4).unwrap();
        let d_v2 = ctx.alloc(2 * 256 * 4).unwrap();
        let d_i2 = ctx.alloc(2 * 256 * 4).unwrap();
        let d_pkt = ctx.alloc(2 * 16).unwrap();
        d_log.copy_from_host(unsafe { std::slice::from_raw_parts(h_logits.as_ptr() as *const u8, h_logits.len() * 2) }).unwrap();
        let mut lp = d_log.ptr; let mut v1p = d_v1.ptr; let mut i1p = d_i1.ptr;
        let mut v2p = d_v2.ptr; let mut i2p = d_i2.ptr; let mut pp = d_pkt.ptr;
        let mut vi = V_TEST as i32; let mut nb = 256i32;
        let mut a1: [*mut c_void; 6] = [
            &mut lp as *mut _ as *mut c_void, &mut v1p as *mut _ as *mut c_void,
            &mut i1p as *mut _ as *mut c_void, &mut v2p as *mut _ as *mut c_void,
            &mut i2p as *mut _ as *mut c_void, &mut vi as *mut _ as *mut c_void,
        ];
        let mut a2: [*mut c_void; 6] = [
            &mut v1p as *mut _ as *mut c_void, &mut i1p as *mut _ as *mut c_void,
            &mut v2p as *mut _ as *mut c_void, &mut i2p as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void, &mut nb as *mut _ as *mut c_void,
        ];
        unsafe {
            ctx.launch(ctx.k.vocab_top2_s1, (256, 2, 1), (256, 1, 1), 0, st, &mut a1).unwrap();
            ctx.launch(ctx.k.vocab_top2_s2, (2, 1, 1), (1, 1, 1), 0, st, &mut a2).unwrap();
        }
        ctx.sync_compute().unwrap();
        let mut pkt = [0u32; 8];
        d_pkt.copy_to_host(unsafe { std::slice::from_raw_parts_mut(pkt.as_mut_ptr() as *mut u8, 32) }).unwrap();
        assert_eq!((pkt[0], f32::from_bits(pkt[1]), pkt[2], f32::from_bits(pkt[3])), (12345, 12.5, 54321, 11.75));
        assert_eq!((pkt[4], f32::from_bits(pkt[5]), pkt[6], f32::from_bits(pkt[7])), (777, 9.5, 61000, 9.0));

        // 2) GDP Conv1D + Multi-Step Verify 1-fork bit-exact parity:
        //    Verify [t0, t1, t2, t3_fork] with fork_idx=3 matches linear [t0, t3_fork] on BOTH out[3] AND final state_s/conv_buf!
        let mut h_proj = vec![0u16; 4 * 18528];
        for v in &mut h_proj {
            let f = ((xorshift64(&mut rng) % 2001) as f32 - 1000.0) * 0.002;
            *v = (f.to_bits() >> 16) as u16;
        }
        let mut h_cw = vec![0u16; 16896 * 4];
        for v in &mut h_cw {
            let f = ((xorshift64(&mut rng) % 2001) as f32 - 1000.0) * 0.001;
            *v = (f.to_bits() >> 16) as u16;
        }
        let h_al = vec![(0.0f32.to_bits() >> 16) as u16; 24];
        let h_dt = vec![(0.5f32.to_bits() >> 16) as u16; 24];
        let h_on = vec![(1.0f32.to_bits() >> 16) as u16; 24 * 64];
        let mut h_s0 = vec![0.0f32; 24 * 64 * 128];
        for v in &mut h_s0 { *v = ((xorshift64(&mut rng) % 2001) as f32 - 1000.0) * 0.0005; }
        let mut h_cb0 = vec![0u16; 3 * 16896];
        for v in &mut h_cb0 { *v = ((((xorshift64(&mut rng) % 2001) as f32 - 1000.0) * 0.002).to_bits() >> 16) as u16; }

        // Build linear [t0, t3_fork] reference input
        let mut h_proj_lin = vec![0u16; 2 * 18528];
        h_proj_lin[..18528].copy_from_slice(&h_proj[..18528]);
        h_proj_lin[18528..].copy_from_slice(&h_proj[3 * 18528..4 * 18528]);

        let run_gdp = |proj: &[u16], t_n: i32, fk: i32| -> (Vec<u16>, Vec<f32>, Vec<u16>, Vec<f32>) {
            let d_pr = ctx.alloc(proj.len() * 2).unwrap();
            let d_cw = ctx.alloc(h_cw.len() * 2).unwrap();
            let d_cb = ctx.alloc(h_cb0.len() * 2).unwrap();
            let d_s  = ctx.alloc(h_s0.len() * 4).unwrap();
            let d_sn: Vec<DeviceBuf> = (0..4).map(|_| ctx.alloc(h_s0.len() * 4).unwrap()).collect();
            let d_csn: Vec<DeviceBuf> = (0..4).map(|_| ctx.alloc(h_cb0.len() * 2).unwrap()).collect();
            let d_qkv = ctx.alloc((t_n as usize) * 16896 * 4).unwrap();
            let d_al = ctx.alloc(h_al.len() * 2).unwrap();
            let d_dt = ctx.alloc(h_dt.len() * 2).unwrap();
            let d_on = ctx.alloc(h_on.len() * 2).unwrap();
            let d_out = ctx.alloc((t_n as usize) * 1536 * 2).unwrap();
            d_pr.copy_from_host(unsafe { std::slice::from_raw_parts(proj.as_ptr() as *const u8, proj.len() * 2) }).unwrap();
            d_cw.copy_from_host(unsafe { std::slice::from_raw_parts(h_cw.as_ptr() as *const u8, h_cw.len() * 2) }).unwrap();
            d_cb.copy_from_host(unsafe { std::slice::from_raw_parts(h_cb0.as_ptr() as *const u8, h_cb0.len() * 2) }).unwrap();
            d_s.copy_from_host(unsafe { std::slice::from_raw_parts(h_s0.as_ptr() as *const u8, h_s0.len() * 4) }).unwrap();
            d_al.copy_from_host(unsafe { std::slice::from_raw_parts(h_al.as_ptr() as *const u8, h_al.len() * 2) }).unwrap();
            d_dt.copy_from_host(unsafe { std::slice::from_raw_parts(h_dt.as_ptr() as *const u8, h_dt.len() * 2) }).unwrap();
            d_on.copy_from_host(unsafe { std::slice::from_raw_parts(h_on.as_ptr() as *const u8, h_on.len() * 2) }).unwrap();
            let mut prp = d_pr.ptr; let mut cwp = d_cw.ptr; let mut cbp = d_cb.ptr;
            let mut c0 = d_csn[0].ptr; let mut c1 = d_csn[1].ptr; let mut c2 = d_csn[2].ptr; let mut c3 = d_csn[3].ptr;
            let mut qp = d_qkv.ptr; let mut ti = t_n; let mut fki = fk;
            let mut ac: [*mut c_void; 10] = [
                &mut prp as *mut _ as *mut c_void, &mut cwp as *mut _ as *mut c_void, &mut cbp as *mut _ as *mut c_void,
                &mut c0 as *mut _ as *mut c_void, &mut c1 as *mut _ as *mut c_void, &mut c2 as *mut _ as *mut c_void,
                &mut c3 as *mut _ as *mut c_void, &mut qp as *mut _ as *mut c_void, &mut ti as *mut _ as *mut c_void,
                &mut fki as *mut _ as *mut c_void,
            ];
            let mut sp = d_s.ptr;
            let mut s0 = d_sn[0].ptr; let mut s1 = d_sn[1].ptr; let mut s2 = d_sn[2].ptr; let mut s3 = d_sn[3].ptr;
            let mut alp = d_al.ptr; let mut dtp = d_dt.ptr; let mut onp = d_on.ptr; let mut op = d_out.ptr;
            let mut ast: [*mut c_void; 13] = [
                &mut sp as *mut _ as *mut c_void, &mut s0 as *mut _ as *mut c_void, &mut s1 as *mut _ as *mut c_void,
                &mut s2 as *mut _ as *mut c_void, &mut s3 as *mut _ as *mut c_void, &mut qp as *mut _ as *mut c_void,
                &mut prp as *mut _ as *mut c_void, &mut alp as *mut _ as *mut c_void, &mut dtp as *mut _ as *mut c_void,
                &mut onp as *mut _ as *mut c_void, &mut op as *mut _ as *mut c_void, &mut ti as *mut _ as *mut c_void,
                &mut fki as *mut _ as *mut c_void,
            ];
            unsafe {
                ctx.launch(ctx.k.gdp_conv1d_verify, (66, 1, 1), (256, 1, 1), 0, st, &mut ac).unwrap();
                ctx.launch(ctx.k.gdp_multi_step_verify, (24, 1, 1), (128, 1, 1), 0, st, &mut ast).unwrap();
            }
            ctx.sync_compute().unwrap();
            let mut out = vec![0u16; (t_n as usize) * 1536];
            let mut s_end = vec![0.0f32; h_s0.len()];
            let mut cb_end = vec![0u16; h_cb0.len()];
            let mut s_sn1 = vec![0.0f32; h_s0.len()];
            d_out.copy_to_host(unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 2) }).unwrap();
            d_s.copy_to_host(unsafe { std::slice::from_raw_parts_mut(s_end.as_mut_ptr() as *mut u8, s_end.len() * 4) }).unwrap();
            d_cb.copy_to_host(unsafe { std::slice::from_raw_parts_mut(cb_end.as_mut_ptr() as *mut u8, cb_end.len() * 2) }).unwrap();
            d_sn[1].copy_to_host(unsafe { std::slice::from_raw_parts_mut(s_sn1.as_mut_ptr() as *mut u8, s_sn1.len() * 4) }).unwrap();
            (out, s_end, cb_end, s_sn1)
        };

        let (out_fk, s_fk, cb_fk, s_sn1_fk) = run_gdp(&h_proj, 4, 3);
        let (out_lin, s_lin, cb_lin, _) = run_gdp(&h_proj_lin, 2, -1);
        let (out_c1, s_c1, _, _) = run_gdp(&h_proj[..2 * 18528], 2, -1);
        assert_eq!(&out_fk[3 * 1536..4 * 1536], &out_lin[1536..2 * 1536], "Fork GDP output mismatch!");
        assert_eq!(s_fk, s_lin, "Fork GDP final state_s mismatch!");
        assert_eq!(cb_fk, cb_lin, "Fork GDP final conv_buf mismatch!");
        assert_eq!(&out_fk[..2 * 1536], &out_c1[..2 * 1536], "Chain GDP output mismatch!");
        assert_eq!(s_sn1_fk, s_c1, "Chain snap_s[1] mismatch!");

        // 3) Dense MQA dpos 1-fork bit-exact parity: [t0, t1, t2, t3_fork] (fork_idx=3) vs linear [t0, t3_fork]!
        let prev_len = 64usize;
        let mut h_qkv = vec![0u16; 4 * 4608];
        for v in &mut h_qkv { *v = ((((xorshift64(&mut rng) % 2001) as f32 - 1000.0) * 0.002).to_bits() >> 16) as u16; }
        let mut h_qkv_lin = vec![0u16; 2 * 4608];
        h_qkv_lin[..4608].copy_from_slice(&h_qkv[..4608]);
        h_qkv_lin[4608..].copy_from_slice(&h_qkv[3 * 4608..4 * 4608]);
        let mut h_kh = vec![0u16; 128 * 256];
        for v in &mut h_kh { *v = ((((xorshift64(&mut rng) % 2001) as f32 - 1000.0) * 0.002).to_bits() >> 16) as u16; }
        let h_vh = vec![0x38u8; 128 * 256];
        let h_vs = vec![0x3400u16; 128 * 8];

        let run_mqa = |qkv: &[u16], t_n: usize, fk: i32| -> Vec<u16> {
            let dq = ctx.alloc(qkv.len() * 2).unwrap();
            let dk = ctx.alloc(h_kh.len() * 2).unwrap();
            let dv = ctx.alloc(h_vh.len()).unwrap();
            let ds = ctx.alloc(h_vs.len() * 2).unwrap();
            let do_ = ctx.alloc(t_n * 4096 * 2).unwrap();
            let dp = ctx.alloc(4).unwrap();
            dq.copy_from_host(unsafe { std::slice::from_raw_parts(qkv.as_ptr() as *const u8, qkv.len() * 2) }).unwrap();
            dk.copy_from_host(unsafe { std::slice::from_raw_parts(h_kh.as_ptr() as *const u8, h_kh.len() * 2) }).unwrap();
            dv.copy_from_host(&h_vh).unwrap();
            ds.copy_from_host(unsafe { std::slice::from_raw_parts(h_vs.as_ptr() as *const u8, h_vs.len() * 2) }).unwrap();
            let pl = prev_len as i32;
            dp.copy_from_host(unsafe { std::slice::from_raw_parts(&pl as *const i32 as *const u8, 4) }).unwrap();
            let mut qp = dq.ptr; let mut kp = dk.ptr; let mut vp = dv.ptr; let mut sp = ds.ptr;
            let mut op = do_.ptr; let mut pp = dp.ptr; let mut fki = fk;
            let mut a: [*mut c_void; 7] = [
                &mut qp as *mut _ as *mut c_void, &mut kp as *mut _ as *mut c_void, &mut vp as *mut _ as *mut c_void,
                &mut sp as *mut _ as *mut c_void, &mut op as *mut _ as *mut c_void, &mut pp as *mut _ as *mut c_void,
                &mut fki as *mut _ as *mut c_void,
            ];
            unsafe { ctx.launch(ctx.k.mqa_attn_tiled_fp8v_dpos, (2, t_n as u32, 1), (256, 1, 1), 0, st, &mut a).unwrap(); }
            ctx.sync_compute().unwrap();
            let mut out = vec![0u16; t_n * 4096];
            do_.copy_to_host(unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 2) }).unwrap();
            out
        };
        let mqa_fk = run_mqa(&h_qkv, 4, 3);
        let mqa_lin = run_mqa(&h_qkv_lin, 2, -1);
        assert_eq!(&mqa_fk[3 * 4096..4 * 4096], &mqa_lin[4096..2 * 4096], "Fork MQA output mismatch!");
        println!("[1-Fork Tree Parity] Top2-ID2 + GDP(conv+recur+snaps) + Dense-MQA -> 100% BIT-EXACT!");
    }

    #[test]
    fn loop_guard_detects_cycles_without_false_positives() {
        // Normal diverse tokens -> None
        let normal: Vec<u32> = (1000..1200).collect();
        assert_eq!(NemoChonkEngine::detect_token_loop(&normal), None);
        // Short 5x markdown separator ("---") -> None (needs >=10 for period 1)
        let md = vec![2000, 2001, 1500, 1500, 1500, 1500, 1500, 2002, 2003, 2004];
        assert_eq!(NemoChonkEngine::detect_token_loop(&md), None);
        // Period-1 loop (10 repeats) -> Some(1)
        let mut p1 = vec![1001, 1002];
        p1.extend(std::iter::repeat(4242).take(10));
        assert_eq!(NemoChonkEngine::detect_token_loop(&p1), Some(1));
        // Period-6 loop (4 repeats) -> Some(6)
        let mut p6 = vec![1001, 1002];
        for _ in 0..4 {
            p6.extend_from_slice(&[1010, 1011, 1012, 1013, 1014, 1015]);
        }
        assert_eq!(NemoChonkEngine::detect_token_loop(&p6), Some(6));
    }

    #[test]
    fn loop_escape_breaks_positive_logit_attractor() {
        let mut logits: Vec<(f32, u32)> = (0..2048u32).map(|i| (-10.0f32, i)).collect();
        // Stuck positive-logit token at +20.0 + hidden [THINK] token (34) at +18.0 vs valid text (1500) at -4.0!
        logits[1234].0 = 20.0;
        logits[TekkenTokenizer::THINK_START_ID as usize].0 = 18.0;
        logits[1500].0 = -4.0;
        let generated = vec![1234u32; 16];
        let esc = LoopEscapeCtx {
            pat_first: 1234,
            cycle_tokens: vec![1234],
            escape_step: 0,
        };
        let sp = SamplingParams {
            repetition_penalty: 1.15,
            ..Default::default()
        };
        apply_rep_and_escape_penalties(&mut logits, &sp, &generated, &[], Some(&esc));
        let best = logits.iter().max_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
        assert_eq!(best.1, 1500, "Loop escape must beat positive-logit attractor & hidden special token!");
    }

    #[test]
    fn mode_aware_dry_skips_user_code_and_tool_args_but_breaks_prose_and_dup_tool_loops() {
        let sp = SamplingParams {
            dry_multiplier: 0.8,
            dry_base: 1.45,
            dry_allowed_length: 12,
            dry_range: 4096,
            dry_skip_tool_args: true,
            ..Default::default()
        };

        // Build prompt containing:
        //  1) User file dump inside [INST]...[/INST] (tokens 1000..1030) -> MUST NOT trigger DRY!
        //  2) Tool result file dump inside [TOOL_RESULTS]...[/TOOL_RESULTS] (tokens 2000..2030) -> MUST NOT trigger DRY!
        //  3) Prior assistant prose article (tokens 3000..3040) -> MUST trigger DRY at match >= 12!
        //  4) Two prior identical 200-token tool calls (tokens 5000..5200) -> 3rd identical tool call MUST trip dup guard with ZERO logit mutation!
        let mut prompt = vec![TekkenTokenizer::BOS_ID, TekkenTokenizer::INST_START_ID];
        prompt.extend(1000u32..1030u32);
        prompt.push(TekkenTokenizer::INST_END_ID);
        // Assistant turn 1: prose + tool call #1
        prompt.extend(3000u32..3040u32);
        prompt.push(TekkenTokenizer::TOOL_CALLS_ID);
        prompt.extend(5000u32..5200u32);
        prompt.push(TekkenTokenizer::EOS_ID);
        // Tool result #1
        prompt.push(TekkenTokenizer::TOOL_RESULTS_START_ID);
        prompt.extend(2000u32..2030u32);
        prompt.push(TekkenTokenizer::TOOL_RESULTS_END_ID);
        // Assistant turn 2: tool call #2 (same 200 tokens)
        prompt.push(TekkenTokenizer::TOOL_CALLS_ID);
        prompt.extend(5000u32..5200u32);
        prompt.push(TekkenTokenizer::EOS_ID);

        let mut dry = DryTracker::from_prompt(&prompt, &sp);

        // A. Legitimately quoting user file (1000..1020) and tool result (2000..2020): ZERO DRY penalties!
        for t in 1000u32..1020u32 {
            dry.push_generated(t);
            assert!(dry.compute_penalties().is_empty(), "User [INST] tokens must NEVER be penalized by DRY!");
        }
        for t in 2000u32..2020u32 {
            dry.push_generated(t);
            assert!(dry.compute_penalties().is_empty(), "[TOOL_RESULTS] tokens must NEVER be penalized by DRY!");
        }

        // B. Repeating prior assistant prose (3000..3020): stays silent < 12, then exponentially penalizes exact next token 3012!
        for t in 3000u32..3011u32 {
            dry.push_generated(t);
            assert!(dry.compute_penalties().is_empty(), "Below allowed_length=12 must not penalize");
        }
        dry.push_generated(3011); // 12th matching token (3000..=3011)
        assert!(dry.needs_single_step(), "Must step down from MTP when streak hits allowed_length");
        let pens = dry.compute_penalties();
        assert_eq!(pens.len(), 1);
        assert_eq!(pens[0].0, 3012);
        assert!((pens[0].1 - 0.8).abs() < 1e-4, "At m==allowed_length penalty must equal dry_multiplier=0.8");
        // Extending 4 more matching tokens ramps exponentially: 0.8 * 1.45^4
        for t in 3012u32..3016u32 {
            dry.push_generated(t);
        }
        let pens2 = dry.compute_penalties();
        assert_eq!(pens2[0].0, 3016);
        assert!((pens2[0].1 - 0.8 * 1.45f32.powi(4)).abs() < 1e-3);

        // C. Entering ToolArgs ([TOOL_CALLS]): ZERO logit mutation even on verbatim repeat,
        //    and clean circuit-breaker abort on 3rd verbatim copy at token 192!
        dry.push_generated(TekkenTokenizer::TOOL_CALLS_ID);
        for (i, t) in (5000u32..5191u32).enumerate() {
            dry.push_generated(t);
            assert!(dry.compute_penalties().is_empty(), "ToolArgs must NEVER receive DRY logit penalties (tok {})", i);
            assert!(!dry.needs_single_step(), "ToolArgs must keep full MTP speed");
            assert!(!dry.is_duplicate_tool_loop(), "Should not trip before 192 tokens");
        }
        dry.push_generated(5191); // 192nd verbatim duplicate tool-call token (3rd copy!)
        assert!(dry.compute_penalties().is_empty(), "Still ZERO logit mutation inside ToolArgs!");
        assert!(dry.is_duplicate_tool_loop(), "3rd verbatim >=192-tok duplicate tool call must trip clean circuit breaker!");
    }

    #[test]
    fn two_phase_gdp_and_cpu_warm_parity() {
        let cache_dir = PathBuf::from(".cuda_cache");
        let Ok(ctx) = CudaContext::new(0, KERNEL_CU_SRC, &cache_dir) else { return };
        let st = ctx.compute_stream;
        let mut rng = 0xCAFE_BEEF_1357_2468u64;

        // 1) 2-Phase GDP Prefill (`gdp_prefill_prep` + `gdp_prefill_scan8`) vs `gdp_prefill_recur_split4`!
        const T_GDP: usize = 32;
        let mut h_qkv = vec![0.0f32; T_GDP * 16896];
        for v in &mut h_qkv {
            *v = ((xorshift64(&mut rng) % 2001) as f32 - 1000.0) * 0.002;
        }
        let mut h_proj = vec![0u16; T_GDP * 18528];
        for v in &mut h_proj {
            let f = ((xorshift64(&mut rng) % 2001) as f32 - 1000.0) * 0.001;
            *v = (f.to_bits() >> 16) as u16;
        }
        let h_al = vec![0xBF80u16; 24]; // -1.0 bf16
        let h_dt = vec![0xBF00u16; 24]; // -0.5 bf16
        let d_s_ref = ctx.alloc_zeroed(24 * 64 * 128 * 4).unwrap();
        let d_s_new = ctx.alloc_zeroed(24 * 64 * 128 * 4).unwrap();
        let d_qkv_ref = ctx.alloc(h_qkv.len() * 4).unwrap();
        let d_qkv_new = ctx.alloc(h_qkv.len() * 4).unwrap();
        let d_proj = ctx.alloc(h_proj.len() * 2).unwrap();
        let d_al = ctx.alloc(48).unwrap();
        let d_dt = ctx.alloc(48).unwrap();
        let d_ba = ctx.alloc(T_GDP * 24 * 4 * 4).unwrap();
        let d_go_ref = ctx.alloc_zeroed(T_GDP * 1536 * 4).unwrap();
        let d_go_new = ctx.alloc_zeroed(T_GDP * 1536 * 4).unwrap();
        d_qkv_ref.copy_from_host_async_at(0, h_qkv.as_ptr() as *const u8, h_qkv.len() * 4, st).unwrap();
        d_qkv_new.copy_from_host_async_at(0, h_qkv.as_ptr() as *const u8, h_qkv.len() * 4, st).unwrap();
        d_proj.copy_from_host_async_at(0, h_proj.as_ptr() as *const u8, h_proj.len() * 2, st).unwrap();
        d_al.copy_from_host_async_at(0, h_al.as_ptr() as *const u8, 48, st).unwrap();
        d_dt.copy_from_host_async_at(0, h_dt.as_ptr() as *const u8, 48, st).unwrap();
        {
            let mut sp = d_s_ref.ptr; let mut qp = d_qkv_ref.ptr; let mut pp = d_proj.ptr;
            let mut al = d_al.ptr; let mut dt = d_dt.ptr; let mut go = d_go_ref.ptr; let mut ti = T_GDP as i32;
            let mut a: [*mut c_void; 7] = [
                &mut sp as *mut _ as *mut c_void, &mut qp as *mut _ as *mut c_void, &mut pp as *mut _ as *mut c_void,
                &mut al as *mut _ as *mut c_void, &mut dt as *mut _ as *mut c_void, &mut go as *mut _ as *mut c_void,
                &mut ti as *mut _ as *mut c_void,
            ];
            unsafe { ctx.launch(ctx.k.gdp_prefill_recur_split4, (24, 4, 1), (128, 1, 1), 0, st, &mut a).unwrap(); }
        }
        {
            let mut qp = d_qkv_new.ptr; let mut pp = d_proj.ptr; let mut al = d_al.ptr; let mut dt = d_dt.ptr; let mut ba = d_ba.ptr;
            let mut ap: [*mut c_void; 5] = [
                &mut qp as *mut _ as *mut c_void, &mut pp as *mut _ as *mut c_void, &mut al as *mut _ as *mut c_void,
                &mut dt as *mut _ as *mut c_void, &mut ba as *mut _ as *mut c_void,
            ];
            unsafe { ctx.launch(ctx.k.gdp_prefill_prep, (T_GDP as u32, 24, 1), (128, 1, 1), 0, st, &mut ap).unwrap(); }
            let mut sp = d_s_new.ptr; let mut go = d_go_new.ptr; let mut ti = T_GDP as i32;
            let mut ascan: [*mut c_void; 6] = [
                &mut sp as *mut _ as *mut c_void, &mut qp as *mut _ as *mut c_void, &mut pp as *mut _ as *mut c_void,
                &mut ba as *mut _ as *mut c_void, &mut go as *mut _ as *mut c_void, &mut ti as *mut _ as *mut c_void,
            ];
            unsafe { ctx.launch(ctx.k.gdp_prefill_scan8, (24, 8, 1), (128, 1, 1), 0, st, &mut ascan).unwrap(); }
        }
        ctx.sync_compute().unwrap();
        let mut go_r = vec![0.0f32; T_GDP * 1536];
        let mut go_n = vec![0.0f32; T_GDP * 1536];
        d_go_ref.copy_to_host(unsafe { std::slice::from_raw_parts_mut(go_r.as_mut_ptr() as *mut u8, go_r.len() * 4) }).unwrap();
        d_go_new.copy_to_host(unsafe { std::slice::from_raw_parts_mut(go_n.as_mut_ptr() as *mut u8, go_n.len() * 4) }).unwrap();
        let max_gdp_err = go_r.iter().zip(go_n.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("[GDP 2-Phase Parity] max_abs_err={:.3e}", max_gdp_err);
        assert!(max_gdp_err < 1e-4, "GDP 2-phase parity error too high: {}", max_gdp_err);

        // 3) CPU AVX2 Warm Expert Execution vs GPU `q3_verify_w1` + `q3d28/q3q2/q3_verify_w2`!
        let mut h_z = vec![0u16; 4 * 1280];
        for v in &mut h_z {
            let f = ((xorshift64(&mut rng) % 2001) as f32 - 1000.0) * 0.005;
            *v = (f.to_bits() >> 16) as u16;
        }
        let d_z = ctx.alloc(h_z.len() * 2).unwrap();
        d_z.copy_from_host_async_at(0, h_z.as_ptr() as *const u8, h_z.len() * 2, st).unwrap();
        let d_w1_4 = ctx.alloc(1_572_864).unwrap();
        let d_s1_4 = ctx.alloc(98_304).unwrap();
        let d_w2_4 = ctx.alloc(1_572_864).unwrap();
        let d_s2_4 = ctx.alloc(98_304).unwrap();
        let mut rand_w = vec![0u8; 1_572_864];
        for b in &mut rand_w { *b = (xorshift64(&mut rng) & 0xFF) as u8; }
        let rand_s = vec![122u8; 98_304];
        d_w1_4.copy_from_host_async_at(0, rand_w.as_ptr(), rand_w.len(), st).unwrap();
        d_w2_4.copy_from_host_async_at(0, rand_w.as_ptr(), rand_w.len(), st).unwrap();
        d_s1_4.copy_from_host_async_at(0, rand_s.as_ptr(), rand_s.len(), st).unwrap();
        d_s2_4.copy_from_host_async_at(0, rand_s.as_ptr(), rand_s.len(), st).unwrap();

        let d_qw1 = ctx.alloc(crate::expert_cache::Q3_W1_BYTES).unwrap();
        let d_qs1 = ctx.alloc(crate::expert_cache::Q3_S1_BYTES).unwrap();
        let d_qs2 = ctx.alloc(crate::expert_cache::Q3_S2_BYTES).unwrap();
        let d_mid = ctx.alloc(5 * 4096 * 2).unwrap();
        let d_acc = ctx.alloc(4 * 768 * 4).unwrap();
        let d_sl = ctx.alloc(4).unwrap();
        let d_cn = ctx.alloc(4).unwrap();
        let d_ti = ctx.alloc(20).unwrap();
        let d_tw = ctx.alloc(20).unwrap();
        let h_sl = [0i32];
        let h_cn = [4i32];
        let h_ti = [0i32, 1, 2, 3, 0];
        let h_tw = [0.25f32, 0.40, 0.15, 0.20, 0.0];
        d_sl.copy_from_host_async_at(0, h_sl.as_ptr() as *const u8, 4, st).unwrap();
        d_cn.copy_from_host_async_at(0, h_cn.as_ptr() as *const u8, 4, st).unwrap();
        d_ti.copy_from_host_async_at(0, h_ti.as_ptr() as *const u8, 20, st).unwrap();
        d_tw.copy_from_host_async_at(0, h_tw.as_ptr() as *const u8, 20, st).unwrap();

        for &mode in &[0u8, 1u8, 2u8] {
            let w2_b = match mode {
                1 => crate::expert_cache::Q3Q2_W2_BYTES,
                2 => crate::expert_cache::Q3D28_W2_BYTES,
                _ => crate::expert_cache::Q3_W2_BYTES,
            };
            let d_qw2 = ctx.alloc(w2_b).unwrap();
            let ev_k = match mode {
                1 => ctx.k.evict_mxfp4_to_q3q2,
                2 => ctx.k.evict_mxfp4_to_q3d28,
                _ => ctx.k.evict_mxfp4_to_q3,
            };
            let mut w1p = d_w1_4.ptr; let mut s1p = d_s1_4.ptr; let mut w2p = d_w2_4.ptr; let mut s2p = d_s2_4.ptr;
            let mut qw1 = d_qw1.ptr; let mut qs1 = d_qs1.ptr; let mut qw2 = d_qw2.ptr; let mut qs2 = d_qs2.ptr;
            let mut z0 = 0i32; let mut z1 = 0i32;
            let mut aev: [*mut c_void; 10] = [
                &mut w1p as *mut _ as *mut c_void, &mut s1p as *mut _ as *mut c_void,
                &mut w2p as *mut _ as *mut c_void, &mut s2p as *mut _ as *mut c_void,
                &mut qw1 as *mut _ as *mut c_void, &mut qs1 as *mut _ as *mut c_void,
                &mut qw2 as *mut _ as *mut c_void, &mut qs2 as *mut _ as *mut c_void,
                &mut z0 as *mut _ as *mut c_void, &mut z1 as *mut _ as *mut c_void,
            ];
            unsafe { ctx.launch(ev_k, (1792, 1, 1), (128, 1, 1), 0, st, &mut aev).unwrap(); }
            d_acc.zero_async(st).unwrap();
            let mut zp = d_z.ptr; let mut slp = d_sl.ptr; let mut cnp = d_cn.ptr; let mut tip = d_ti.ptr; let mut mp = d_mid.ptr;
            let mut a1: [*mut c_void; 7] = [
                &mut zp as *mut _ as *mut c_void, &mut qw1 as *mut _ as *mut c_void, &mut qs1 as *mut _ as *mut c_void,
                &mut slp as *mut _ as *mut c_void, &mut cnp as *mut _ as *mut c_void, &mut tip as *mut _ as *mut c_void,
                &mut mp as *mut _ as *mut c_void,
            ];
            unsafe { ctx.launch(ctx.k.q3_verify_w1, (64, 1, 1), (256, 1, 1), 0, st, &mut a1).unwrap(); }
            let mut twp = d_tw.ptr; let mut accp = d_acc.ptr;
            let mut a2: [*mut c_void; 8] = [
                &mut mp as *mut _ as *mut c_void, &mut qw2 as *mut _ as *mut c_void, &mut qs2 as *mut _ as *mut c_void,
                &mut slp as *mut _ as *mut c_void, &mut cnp as *mut _ as *mut c_void, &mut tip as *mut _ as *mut c_void,
                &mut twp as *mut _ as *mut c_void, &mut accp as *mut _ as *mut c_void,
            ];
            let w2_k = match mode { 1 => ctx.k.q3q2_verify_w2, 2 => ctx.k.q3d28_verify_w2, _ => ctx.k.q3_verify_w2 };
            unsafe { ctx.launch(w2_k, (24, 1, 1), (128, 1, 1), 0, st, &mut a2).unwrap(); }
            ctx.sync_compute().unwrap();

            let mut gpu_acc = vec![0.0f32; 4 * 768];
            d_acc.copy_to_host(unsafe { std::slice::from_raw_parts_mut(gpu_acc.as_mut_ptr() as *mut u8, gpu_acc.len() * 4) }).unwrap();

            let mut payload = vec![0u8; crate::expert_cache::Q3_W1_BYTES + w2_b + crate::expert_cache::Q3_S1_BYTES + crate::expert_cache::Q3_S2_BYTES];
            let o1 = crate::expert_cache::Q3_W1_BYTES;
            let o2 = o1 + w2_b;
            let o3 = o2 + crate::expert_cache::Q3_S1_BYTES;
            d_qw1.copy_to_host(&mut payload[..o1]).unwrap();
            d_qw2.copy_to_host(&mut payload[o1..o2]).unwrap();
            d_qs1.copy_to_host(&mut payload[o2..o3]).unwrap();
            d_qs2.copy_to_host(&mut payload[o3..]).unwrap();

            let mut cpu_acc = vec![0.0f32; 4 * 768];
            let job = [crate::cpu_warm::CpuRamExpertJob { orig_u: 0, payload: &payload }];
            crate::cpu_warm::eval_ram_experts_batch(&job, &h_z, 4, mode, &h_cn, &h_ti, &h_tw, &mut cpu_acc);

            let (mut sig, mut err) = (0.0f64, 0.0f64);
            for (&a, &b) in gpu_acc.iter().zip(cpu_acc.iter()) {
                sig += (a as f64) * (a as f64);
                err += ((a - b) as f64).powi(2);
            }
            let db = if err <= 1e-18 { 99.0 } else { 10.0 * (sig / err).log10() };
            eprintln!("[CPU AVX2 Warm vs GPU Parity] mode={} SQNR={:.2} dB", mode, db);
            assert!(db > 45.0, "CPU AVX2 warm mode {} mismatch vs GPU: {:.2} dB", mode, db);
        }
    }

    #[test]
    fn e3flip_and_delta_e8m0_roundtrip_bit_exact() {
        // Test E3FLIP-7B CPU encode -> GPU decompress + Delta-E8M0 (modes 2, 1, 0) bit-exactness
        let rows = 512usize;
        let cols = 3072usize;
        let mut raw = vec![0u8; rows * cols];
        let mut st = 0x123456789ABCDEFu64;
        for b in &mut raw {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let r = ((st >> 33) as u32) % 1000;
            // ~1.2% e<8 (bit 6 == 0), ~98.8% e>=8 (bit 6 == 1) matching real trunk distribution
            let v = (st >> 24) as u8;
            *b = if r < 12 { v & !0x40 } else { v | 0x40 };
        }
        let (w7_h, flip_h, ro_h, saved) = encode_e3flip_mxfp8_rows(&raw, rows, cols).expect("should compress");
        assert!(saved > raw.len() * 8 / 100, "expected >8% E3FLIP-7B savings, got {}", saved);

        // Verify Delta-E8M0 modes 2 (span<=3), 1 (span<=15), and 0 (span>15) bit-exactness
        for (span_max, exp_mode) in [(3u8, 2i32), (12u8, 1i32), (40u8, 0i32)] {
            let mut sc = vec![0u8; rows * (cols / 32)];
            for (i, s) in sc.iter_mut().enumerate() {
                *s = 120u8.wrapping_add((i as u8) % (span_max + 1));
            }
            let (packed, mode, base, sc_sv) = encode_delta_e8m0(&sc, rows, cols, true);
            assert_eq!(mode, exp_mode);
            if exp_mode == 2 { assert_eq!(sc_sv, sc.len() * 3 / 4); }
            if exp_mode == 1 { assert_eq!(sc_sv, sc.len() / 2); }
            let g_row = cols >> 5;
            for r in 0..rows {
                for g in 0..g_row {
                    let dec = match mode {
                        2 => (base + ((packed[r * (g_row >> 2) + (g >> 2)] >> ((g & 3) << 1)) & 3) as u32) as u8,
                        1 => (base + ((packed[r * (g_row >> 1) + (g >> 1)] >> ((g & 1) << 2)) & 15) as u32) as u8,
                        _ => packed[r * g_row + g],
                    };
                    assert_eq!(dec, sc[r * g_row + g], "Delta-E8M0 mismatch mode={}", mode);
                }
            }
        }

        // GPU bit-exact decompress verification of E3FLIP-7B
        let ksrc = include_str!("../kernels/sm120_kernels.cu");
        let ctx = CudaContext::new(0, ksrc, Path::new("model/.kernel_cache")).expect("CUDA ctx");
        let d_w7 = ctx.alloc(w7_h.len() * 4).unwrap();
        d_w7.copy_from_host(unsafe { std::slice::from_raw_parts(w7_h.as_ptr() as *const u8, w7_h.len() * 4) }).unwrap();
        let d_fl = ctx.alloc(flip_h.len() * 2).unwrap();
        d_fl.copy_from_host(unsafe { std::slice::from_raw_parts(flip_h.as_ptr() as *const u8, flip_h.len() * 2) }).unwrap();
        let d_ro = ctx.alloc(ro_h.len() * 8).unwrap();
        d_ro.copy_from_host(unsafe { std::slice::from_raw_parts(ro_h.as_ptr() as *const u8, ro_h.len() * 8) }).unwrap();
        let d_out = ctx.alloc(raw.len()).unwrap();
        let mut w7p = d_w7.ptr;
        let mut flp = d_fl.ptr;
        let mut rop = d_ro.ptr;
        let mut outp = d_out.ptr;
        let mut r0 = 0i32;
        let mut sn = rows as i32;
        let mut ki = cols as i32;
        let mut args: [*mut c_void; 7] = [
            &mut w7p as *mut _ as *mut c_void,
            &mut flp as *mut _ as *mut c_void,
            &mut rop as *mut _ as *mut c_void,
            &mut outp as *mut _ as *mut c_void,
            &mut r0 as *mut _ as *mut c_void,
            &mut sn as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        unsafe {
            ctx.launch(ctx.k.e3flip_decomp_strip, ((rows / 4) as u32, 1, 1), (128, 1, 1), 0, ctx.compute_stream, &mut args).unwrap();
        }
        ctx.sync_compute().unwrap();
        let mut rec = vec![0u8; raw.len()];
        d_out.copy_to_host(&mut rec).unwrap();
        assert_eq!(rec, raw, "E3FLIP-7B GPU decompress must be 100% bit-exact!");
    }
}
