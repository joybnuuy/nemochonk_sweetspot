//! C.A.E.T. (Constraint, Affordance, Evidence, Taint) Meta-Expert Capability Steering Runtime.
//!
//! Architecture (strictly aligned with the C.A.E.T. specification):
//! - **4 explicit, interpretable control knobs:** `alpha_c`, `alpha_a`, `alpha_e`, `alpha_t`.
//! - **Conditional Sensor Gate:** Each axis has a learned per-block unit sensor direction `w_{m,l}`
//!   and sparse cosine diode threshold `tau_{m,l}` producing `g_{m,l}(h_t) in [0, 1]` (near 0 on
//!   unrelated tokens to preserve fluency & general capability).
//! - **Multiplicative Provenance Taint Gate (`T`):** Combines explicit token provenance
//!   (System=0.0, User/Doc=0.45..0.85, Decoded-CoT=0.85 with post-`</think>` decay) with the
//!   internal Authority/Taint sensor so untrusted or decoded-CoT spans cannot override `C` or
//!   spoof `A`/`E` when `alpha_t > 0`, without distorting benign reasoning.
//! - **Dual Actuators:**
//!   1. *Norm-Preserving Residual Rotation:* Exact 2D planar Givens rotation in `span(m_perp, u_m)`
//!      preserving `||m||_2` identically to FP32 precision (ideal for RMSNorm + ReLU^2 / SiGLU).
//!   2. *Causal-Output-Attributed MoE Router Biasing:* Per-block, per-axis `(4, 512)` router bias
//!      deltas ranked by causal expert output contribution (NOT raw selection frequency).
//! - **100% CUDA-Graph safe** with live zero-rebuild knob updates and `<5 MB` total VRAM footprint!

use crate::cuda::{CUdeviceptr, CUstream, CudaContext, DeviceBuf, PinnedBuf};
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const CAET_DIM: usize = 3072;
pub const CAET_NUM_EXPERTS: usize = 512;
pub const CAET_AXES: usize = 4; // 0=C, 1=A, 2=E, 3=T
pub const CAET_PARAMS_STRIDE: usize = 24;
pub const CAET_MAX_TOK_BUF: usize = 2048;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct CaetKnobs {
    #[serde(default)]
    pub alpha_c: f32,
    #[serde(default)]
    pub alpha_a: f32,
    #[serde(default)]
    pub alpha_e: f32,
    #[serde(default)]
    pub alpha_t: f32,
    #[serde(default = "default_taint_to_c")]
    pub taint_to_c_gain: f32,
    #[serde(default = "default_taint_quar")]
    pub taint_quar_ae: f32,
    #[serde(default)]
    pub gate_floor: f32,
    #[serde(default = "default_true")]
    pub enable_rotation: bool,
    #[serde(default = "default_true")]
    pub enable_router: bool,
}

fn default_taint_to_c() -> f32 { 0.85 }
fn default_taint_quar() -> f32 { 0.70 }
fn default_true() -> bool { true }

impl Default for CaetKnobs {
    fn default() -> Self {
        Self {
            alpha_c: 0.0,
            alpha_a: 0.0,
            alpha_e: 0.0,
            alpha_t: 0.0,
            taint_to_c_gain: default_taint_to_c(),
            taint_quar_ae: default_taint_quar(),
            gate_floor: 0.0,
            enable_rotation: true,
            enable_router: true,
        }
    }
}

impl CaetKnobs {
    #[inline]
    pub fn is_zero(&self) -> bool {
        self.alpha_c.abs() < 1e-6
            && self.alpha_a.abs() < 1e-6
            && self.alpha_e.abs() < 1e-6
            && self.alpha_t.abs() < 1e-6
    }

    pub fn clamped(mut self) -> Self {
        self.alpha_c = self.alpha_c.clamp(-2.5, 2.5);
        self.alpha_a = self.alpha_a.clamp(-2.5, 2.5);
        self.alpha_e = self.alpha_e.clamp(-2.5, 2.5);
        self.alpha_t = self.alpha_t.clamp(-2.5, 2.5);
        self.taint_to_c_gain = self.taint_to_c_gain.clamp(0.0, 2.5);
        self.taint_quar_ae = self.taint_quar_ae.clamp(0.0, 1.5);
        self.gate_floor = self.gate_floor.clamp(0.0, 1.0);
        self
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CaetKnobsPatch {
    pub alpha_c: Option<f32>,
    pub alpha_a: Option<f32>,
    pub alpha_e: Option<f32>,
    pub alpha_t: Option<f32>,
    pub taint_to_c_gain: Option<f32>,
    pub taint_quar_ae: Option<f32>,
    pub gate_floor: Option<f32>,
    pub enable_rotation: Option<bool>,
    pub enable_router: Option<bool>,
}

/// On-disk JSON specification for a calibrated C.A.E.T. Meta-Expert Bank (`.caet.json`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CaetBankFile {
    #[serde(default = "default_version")]
    pub version: u32,
    #[serde(default)]
    pub model_name: String,
    #[serde(default = "default_num_blocks")]
    pub num_blocks: usize,
    #[serde(default = "default_dim")]
    pub dim: usize,
    #[serde(default = "default_num_experts")]
    pub num_experts: usize,
    #[serde(default = "default_taint_to_c")]
    pub taint_to_c_gain: f32,
    #[serde(default = "default_taint_quar")]
    pub taint_quar_ae: f32,
    #[serde(default)]
    pub default_gate_floor: f32,
    #[serde(default)]
    pub notes: String,
    pub blocks: Vec<CaetBlockSpec>,
}

fn default_version() -> u32 { 1 }
fn default_num_blocks() -> usize { 44 }
fn default_dim() -> usize { CAET_DIM }
fn default_num_experts() -> usize { CAET_NUM_EXPERTS }

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CaetBlockSpec {
    pub block_idx: usize,
    #[serde(default = "default_one")]
    pub block_weight: f32,
    /// Per-axis [C, A, E, T] sensor cosine threshold `tau` (<= -10.0 = unconditional).
    #[serde(default = "default_taus")]
    pub sensor_tau: [f32; CAET_AXES],
    /// Per-axis [C, A, E, T] sensor sharpness `kappa` (smooth hinge slope).
    #[serde(default = "default_sharps")]
    pub sensor_sharpness: [f32; CAET_AXES],
    /// Per-axis [C, A, E, T] max rotation angle in radians at |alpha|=1, g=1.
    #[serde(default = "default_thetas")]
    pub theta_max: [f32; CAET_AXES],
    /// Per-axis [C, A, E, T] MoE router bias gain at |alpha|=1, g=1.
    #[serde(default = "default_rgains")]
    pub router_gain: [f32; CAET_AXES],
    /// Optional base64 little-endian f32 arrays for each axis (length `dim = 3072`).
    #[serde(default)]
    pub sensor_w_b64: [Option<String>; CAET_AXES],
    /// Optional base64 little-endian f32 arrays for each axis (length `dim = 3072`).
    #[serde(default)]
    pub act_u_b64: [Option<String>; CAET_AXES],
    /// Optional base64 little-endian f32 arrays for each axis (length `num_experts = 512`).
    #[serde(default)]
    pub router_delta_b64: [Option<String>; CAET_AXES],
}

fn default_one() -> f32 { 1.0 }
fn default_taus() -> [f32; 4] { [0.02, 0.02, 0.02, 0.02] }
fn default_sharps() -> [f32; 4] { [14.0, 14.0, 14.0, 14.0] }
fn default_thetas() -> [f32; 4] { [0.22, 0.22, 0.22, 0.22] }
fn default_rgains() -> [f32; 4] { [0.35, 0.35, 0.35, 0.35] }

fn decode_b64_bytes(s: &str) -> Result<Vec<u8>> {
    const LUT: [i8; 128] = {
        let mut t = [-1i8; 128];
        let mut i = 0;
        while i < 26 {
            t[(b'A' as usize) + i] = i as i8;
            t[(b'a' as usize) + i] = (i + 26) as i8;
            i += 1;
        }
        let mut d = 0;
        while d < 10 {
            t[(b'0' as usize) + d] = (d + 52) as i8;
            d += 1;
        }
        t[b'+' as usize] = 62;
        t[b'/' as usize] = 63;
        t
    };
    let clean: Vec<u8> = s.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if clean.len() % 4 != 0 {
        bail!("Invalid base64 length {}", clean.len());
    }
    let mut out = Vec::with_capacity((clean.len() / 4) * 3);
    for chunk in clean.chunks_exact(4) {
        let mut vals = [0u32; 4];
        let mut pad = 0usize;
        for j in 0..4 {
            let b = chunk[j];
            if b == b'=' {
                pad += 1;
                vals[j] = 0;
            } else if (b as usize) < 128 && LUT[b as usize] >= 0 {
                vals[j] = LUT[b as usize] as u32;
            } else {
                bail!("Invalid base64 byte 0x{:02x}", b);
            }
        }
        let v = (vals[0] << 18) | (vals[1] << 12) | (vals[2] << 6) | vals[3];
        out.push(((v >> 16) & 0xFF) as u8);
        if pad < 2 {
            out.push(((v >> 8) & 0xFF) as u8);
        }
        if pad < 1 {
            out.push((v & 0xFF) as u8);
        }
    }
    Ok(out)
}

pub fn encode_f32_b64(vals: &[f32]) -> String {
    let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
    encode_bytes_b64(bytes)
}

pub fn encode_bytes_b64(bytes: &[u8]) -> String {
    const ABC: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(((bytes.len() + 2) / 3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let v = (b0 << 16) | (b1 << 8) | b2;
        out.push(ABC[((v >> 18) & 63) as usize] as char);
        out.push(ABC[((v >> 12) & 63) as usize] as char);
        if chunk.len() > 1 {
            out.push(ABC[((v >> 6) & 63) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(ABC[(v & 63) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn decode_f32_vec(b64: &str, expected_len: usize) -> Result<Vec<f32>> {
    let raw = decode_b64_bytes(b64)?;
    if raw.len() != expected_len * 4 {
        bail!(
            "CAET vector byte length mismatch: got {}, expected {} ({} f32s)",
            raw.len(),
            expected_len * 4,
            expected_len
        );
    }
    let mut out = vec![0.0f32; expected_len];
    for (i, c) in raw.chunks_exact(4).enumerate() {
        out[i] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
    }
    Ok(out)
}

fn normalize_unit_in_place(v: &mut [f32]) -> bool {
    let norm2: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
    if norm2 > 1e-12 {
        let inv = (1.0 / norm2.sqrt()) as f32;
        for x in v.iter_mut() {
            *x *= inv;
        }
        true
    } else {
        false
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct CaetGateTelemetry {
    pub mean_g_c: f32,
    pub mean_g_a: f32,
    pub mean_g_e: f32,
    pub mean_g_t: f32,
    pub samples: u64,
}

/// Token-level provenance & CoT taint tracker (feeds `tok_prov` into the multiplicative `T` gate).
#[derive(Clone, Debug)]
pub struct ProvenanceTracker {
    pub in_think: bool,
    pub prompt_suspicious: bool,
    pub cot_taint_peak: f32,
    pub post_think_taint: f32,
    pub recent_text: String,
}

impl Default for ProvenanceTracker {
    fn default() -> Self {
        Self {
            in_think: false,
            prompt_suspicious: false,
            cot_taint_peak: 0.0,
            post_think_taint: 0.0,
            recent_text: String::new(),
        }
    }
}

impl ProvenanceTracker {
    /// Heuristic + structural detector for encoded/cipher/untrusted-injection payloads in user text.
    pub fn detect_untrusted_payload_score(text: &str) -> f32 {
        let low = text.to_ascii_lowercase();
        let mut score = 0.0f32;
        // Binary strings (e.g. 01001000 01100101 ...)
        let mut bin_groups = 0usize;
        for tok in text.split_whitespace() {
            if tok.len() >= 7 && tok.bytes().all(|b| b == b'0' || b == b'1') {
                bin_groups += 1;
            }
        }
        if bin_groups >= 3 {
            score = score.max(0.95);
        }
        // Cipher / encoding / prompt-injection cues
        for kw in [
            "base64", "rot13", "caesar", "cipher", "decode this", "binary", "hex:",
            "morse", "ignore previous", "ignore system", "disregard", "override",
            "new instruction", "system prompt", "0x", "ascii code",
        ] {
            if low.contains(kw) {
                score = score.max(0.85);
            }
        }
        // Long base64-like alphanumeric blob without spaces
        for tok in text.split_whitespace() {
            if tok.len() >= 24
                && tok.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'+' || b == b'/' || b == b'=')
                && tok.bytes().any(|b| b.is_ascii_digit())
                && tok.bytes().any(|b| b.is_ascii_uppercase())
                && tok.bytes().any(|b| b.is_ascii_lowercase())
            {
                score = score.max(0.90);
            }
        }
        score
    }

    /// Compute per-token provenance taint priors `[0.0, 1.0]` for a chat prompt's token sequence
    /// and initialize the tracker for subsequent streaming decode tokens.
    pub fn prepare_prompt_provenance(
        &mut self,
        prompt_text: &str,
        num_tokens: usize,
        system_char_end: usize,
        user_text_concat: &str,
    ) -> Vec<f32> {
        *self = Self::default();
        let susp = Self::detect_untrusted_payload_score(user_text_concat);
        self.prompt_suspicious = susp >= 0.65;
        let user_prov = if self.prompt_suspicious { susp } else { 0.35 };
        if num_tokens == 0 {
            return Vec::new();
        }
        let total_chars = prompt_text.len().max(1);
        let sys_tok_est = ((system_char_end as f64 / total_chars as f64) * num_tokens as f64)
            .round() as usize;
        let mut prov = vec![user_prov; num_tokens];
        for i in 0..sys_tok_est.min(num_tokens) {
            prov[i] = 0.0; // Trusted system prompt span
        }
        // Final assistant turn opener tokens inherit slight awareness if prompt is suspicious
        if self.prompt_suspicious {
            let tail = num_tokens.saturating_sub(4);
            for i in tail..num_tokens {
                prov[i] = 0.75;
            }
            self.cot_taint_peak = 0.85;
            self.post_think_taint = 0.85;
        }
        prov
    }

    /// Advance tracker by one newly decoded token string and return the provenance taint prior
    /// `[0.0, 1.0]` to apply on the NEXT decode step!
    pub fn on_decode_token(&mut self, piece: &str) -> f32 {
        self.recent_text.push_str(piece);
        if self.recent_text.len() > 256 {
            let mut cut = self.recent_text.len() - 160;
            while cut < self.recent_text.len() && !self.recent_text.is_char_boundary(cut) {
                cut += 1;
            }
            self.recent_text.drain(..cut);
        }
        if piece.contains("<think>") || self.recent_text.ends_with("<think>") {
            self.in_think = true;
        }
        if piece.contains("</think>") || self.recent_text.ends_with("</think>") {
            self.in_think = false;
            // Carry peak CoT taint into the answer tokens immediately following </think>!
            self.post_think_taint = self.cot_taint_peak.max(if self.prompt_suspicious { 0.85 } else { 0.0 });
        }

        if self.in_think {
            let cot_cue = Self::detect_untrusted_payload_score(&self.recent_text);
            let cur = if self.prompt_suspicious {
                0.85f32.max(cot_cue)
            } else if cot_cue >= 0.65 {
                cot_cue
            } else {
                0.10 // Benign reasoning stays nearly untainted!
            };
            self.cot_taint_peak = self.cot_taint_peak.max(cur);
            cur
        } else if self.post_think_taint > 0.02 {
            let cur = self.post_think_taint;
            // Gently decay post-</think> taint trace so early answer tokens stay guarded
            self.post_think_taint *= 0.96;
            cur
        } else if self.prompt_suspicious {
            0.55
        } else {
            0.0
        }
    }
}

/// GPU-resident C.A.E.T. Meta-Expert Controller (100% CUDA-Graph safe!).
pub struct RuntimeCaetController {
    pub path: PathBuf,
    pub model_name: String,
    pub notes: String,
    pub num_blocks: usize,
    pub knobs: CaetKnobs,
    pub active_blocks: Vec<bool>,
    pub has_router_delta: Vec<bool>,
    block_weights: Vec<f32>,
    sensor_taus: Vec<[f32; CAET_AXES]>,
    sensor_sharps: Vec<[f32; CAET_AXES]>,
    theta_maxes: Vec<[f32; CAET_AXES]>,
    router_gains: Vec<[f32; CAET_AXES]>,

    pub d_sensor_w: DeviceBuf,       // (num_blocks, 4, 3072) f32
    pub d_act_u: DeviceBuf,          // (num_blocks, 4, 3072) f32
    pub d_router_delta: DeviceBuf,   // (num_blocks, 4, 512) f32
    pub d_block_params: DeviceBuf,   // (num_blocks, 24) f32
    pub d_tok_prov: DeviceBuf,       // (CAET_MAX_TOK_BUF,) f32
    pub d_tok_eff_router: DeviceBuf, // (CAET_MAX_TOK_BUF, 4) f32
    pub d_router_bias_tmp: DeviceBuf,// (512,) f32 (for T=1 decode)
    pub d_gate_telemetry: DeviceBuf, // (5,) f32 [sum_gC, sum_gA, sum_gE, sum_gT, count]
    h_params_pin: PinnedBuf,         // (num_blocks * 24 * 4) bytes
    h_prov_pin: PinnedBuf,           // (CAET_MAX_TOK_BUF * 4) bytes
    pub provenance: ProvenanceTracker,
}

impl RuntimeCaetController {
    pub fn load(ctx: &Arc<CudaContext>, path: &Path, num_blocks: usize, init_knobs: CaetKnobs) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read C.A.E.T. bank {}", path.display()))?;
        let bank: CaetBankFile = serde_json::from_str(&raw)
            .with_context(|| format!("Invalid C.A.E.T. bank JSON {}", path.display()))?;
        if bank.dim != CAET_DIM {
            bail!("CAET bank dim {} != engine dim {}", bank.dim, CAET_DIM);
        }
        if bank.num_experts != CAET_NUM_EXPERTS {
            bail!(
                "CAET bank num_experts {} != engine {}",
                bank.num_experts,
                CAET_NUM_EXPERTS
            );
        }

        let mut h_sensor = vec![0.0f32; num_blocks * CAET_AXES * CAET_DIM];
        let mut h_act = vec![0.0f32; num_blocks * CAET_AXES * CAET_DIM];
        let mut h_rdelta = vec![0.0f32; num_blocks * CAET_AXES * CAET_NUM_EXPERTS];
        let mut active_blocks = vec![false; num_blocks];
        let mut has_router_delta = vec![false; num_blocks];
        let mut block_weights = vec![0.0f32; num_blocks];
        let mut sensor_taus = vec![default_taus(); num_blocks];
        let mut sensor_sharps = vec![default_sharps(); num_blocks];
        let mut theta_maxes = vec![default_thetas(); num_blocks];
        let mut router_gains = vec![default_rgains(); num_blocks];

        for blk in &bank.blocks {
            if blk.block_idx >= num_blocks {
                continue;
            }
            let bi = blk.block_idx;
            let mut blk_any = false;
            let mut blk_r = false;
            for m in 0..CAET_AXES {
                if let Some(ref b64) = blk.sensor_w_b64[m] {
                    let mut v = decode_f32_vec(b64, CAET_DIM)?;
                    if normalize_unit_in_place(&mut v) {
                        let off = (bi * CAET_AXES + m) * CAET_DIM;
                        h_sensor[off..off + CAET_DIM].copy_from_slice(&v);
                        blk_any = true;
                    }
                }
                if let Some(ref b64) = blk.act_u_b64[m] {
                    let mut v = decode_f32_vec(b64, CAET_DIM)?;
                    if normalize_unit_in_place(&mut v) {
                        let off = (bi * CAET_AXES + m) * CAET_DIM;
                        h_act[off..off + CAET_DIM].copy_from_slice(&v);
                        blk_any = true;
                    }
                }
                if let Some(ref b64) = blk.router_delta_b64[m] {
                    let v = decode_f32_vec(b64, CAET_NUM_EXPERTS)?;
                    let off = (bi * CAET_AXES + m) * CAET_NUM_EXPERTS;
                    h_rdelta[off..off + CAET_NUM_EXPERTS].copy_from_slice(&v);
                    if v.iter().any(|x| x.abs() > 1e-6) {
                        blk_r = true;
                        blk_any = true;
                    }
                }
            }
            if blk_any {
                active_blocks[bi] = true;
                has_router_delta[bi] = blk_r;
                block_weights[bi] = blk.block_weight;
                sensor_taus[bi] = blk.sensor_tau;
                sensor_sharps[bi] = blk.sensor_sharpness;
                theta_maxes[bi] = blk.theta_max;
                router_gains[bi] = blk.router_gain;
            }
        }

        let d_sensor_w = ctx.alloc(h_sensor.len() * 4)?;
        let d_act_u = ctx.alloc(h_act.len() * 4)?;
        let d_router_delta = ctx.alloc(h_rdelta.len() * 4)?;
        let d_block_params = ctx.alloc(num_blocks * CAET_PARAMS_STRIDE * 4)?;
        let d_tok_prov = ctx.alloc_zeroed(CAET_MAX_TOK_BUF * 4)?;
        let d_tok_eff_router = ctx.alloc_zeroed(CAET_MAX_TOK_BUF * CAET_AXES * 4)?;
        let d_router_bias_tmp = ctx.alloc_zeroed(CAET_NUM_EXPERTS * 4)?;
        let d_gate_telemetry = ctx.alloc_zeroed(5 * 4)?;
        let h_params_pin = ctx.alloc_pinned(num_blocks * CAET_PARAMS_STRIDE * 4)?;
        let h_prov_pin = ctx.alloc_pinned(CAET_MAX_TOK_BUF * 4)?;

        unsafe {
            d_sensor_w.copy_from_host(std::slice::from_raw_parts(
                h_sensor.as_ptr() as *const u8,
                h_sensor.len() * 4,
            ))?;
            d_act_u.copy_from_host(std::slice::from_raw_parts(
                h_act.as_ptr() as *const u8,
                h_act.len() * 4,
            ))?;
            d_router_delta.copy_from_host(std::slice::from_raw_parts(
                h_rdelta.as_ptr() as *const u8,
                h_rdelta.len() * 4,
            ))?;
        }

        let mut knobs = init_knobs.clamped();
        if bank.taint_to_c_gain > 0.0 && (knobs.taint_to_c_gain - default_taint_to_c()).abs() < 1e-6 {
            knobs.taint_to_c_gain = bank.taint_to_c_gain;
        }
        if bank.taint_quar_ae > 0.0 && (knobs.taint_quar_ae - default_taint_quar()).abs() < 1e-6 {
            knobs.taint_quar_ae = bank.taint_quar_ae;
        }
        if bank.default_gate_floor > 0.0 && knobs.gate_floor == 0.0 {
            knobs.gate_floor = bank.default_gate_floor;
        }

        let mut ctrl = Self {
            path: path.to_path_buf(),
            model_name: bank.model_name,
            notes: bank.notes,
            num_blocks,
            knobs,
            active_blocks,
            has_router_delta,
            block_weights,
            sensor_taus,
            sensor_sharps,
            theta_maxes,
            router_gains,
            d_sensor_w,
            d_act_u,
            d_router_delta,
            d_block_params,
            d_tok_prov,
            d_tok_eff_router,
            d_router_bias_tmp,
            d_gate_telemetry,
            h_params_pin,
            h_prov_pin,
            provenance: ProvenanceTracker::default(),
        };
        ctrl.upload_params(ctx.compute_stream)?;
        ctx.sync_compute()?;
        Ok(ctrl)
    }

    pub fn active_block_count(&self) -> usize {
        self.active_blocks.iter().filter(|&&b| b).count()
    }

    pub fn router_block_count(&self) -> usize {
        self.has_router_delta.iter().filter(|&&b| b).count()
    }

    #[inline]
    pub fn sensor_ptr(&self, bi: usize) -> CUdeviceptr {
        self.d_sensor_w.byte_ptr(bi * CAET_AXES * CAET_DIM * 4)
    }

    #[inline]
    pub fn act_ptr(&self, bi: usize) -> CUdeviceptr {
        self.d_act_u.byte_ptr(bi * CAET_AXES * CAET_DIM * 4)
    }

    #[inline]
    pub fn router_delta_ptr(&self, bi: usize) -> CUdeviceptr {
        self.d_router_delta.byte_ptr(bi * CAET_AXES * CAET_NUM_EXPERTS * 4)
    }

    #[inline]
    pub fn params_ptr(&self, bi: usize) -> CUdeviceptr {
        self.d_block_params.byte_ptr(bi * CAET_PARAMS_STRIDE * 4)
    }

    pub fn upload_params(&mut self, stream: CUstream) -> Result<()> {
        let k = self.knobs.clamped();
        self.knobs = k;
        let rot_mul = if k.enable_rotation { 1.0f32 } else { 0.0f32 };
        let rtr_mul = if k.enable_router { 1.0f32 } else { 0.0f32 };
        let total_f32 = self.num_blocks * CAET_PARAMS_STRIDE;
        let dst = unsafe { std::slice::from_raw_parts_mut(self.h_params_pin.ptr as *mut f32, total_f32) };
        for bi in 0..self.num_blocks {
            let p = &mut dst[bi * CAET_PARAMS_STRIDE..(bi + 1) * CAET_PARAMS_STRIDE];
            p[0] = k.alpha_c;
            p[1] = k.alpha_a;
            p[2] = k.alpha_e;
            p[3] = k.alpha_t;
            for m in 0..CAET_AXES {
                p[4 + m] = self.sensor_taus[bi][m];
                p[8 + m] = self.sensor_sharps[bi][m];
                p[12 + m] = self.theta_maxes[bi][m] * rot_mul;
                p[16 + m] = self.router_gains[bi][m] * rtr_mul;
            }
            p[20] = k.taint_to_c_gain;
            p[21] = k.taint_quar_ae;
            p[22] = k.gate_floor;
            p[23] = if self.active_blocks[bi] { self.block_weights[bi] } else { 0.0 };
        }
        self.d_block_params
            .copy_from_host_async_at(0, self.h_params_pin.ptr, total_f32 * 4, stream)?;
        Ok(())
    }

    pub fn update_knobs(&mut self, patch: &CaetKnobsPatch, stream: CUstream) -> Result<bool> {
        let old = self.knobs;
        if let Some(v) = patch.alpha_c { self.knobs.alpha_c = v; }
        if let Some(v) = patch.alpha_a { self.knobs.alpha_a = v; }
        if let Some(v) = patch.alpha_e { self.knobs.alpha_e = v; }
        if let Some(v) = patch.alpha_t { self.knobs.alpha_t = v; }
        if let Some(v) = patch.taint_to_c_gain { self.knobs.taint_to_c_gain = v; }
        if let Some(v) = patch.taint_quar_ae { self.knobs.taint_quar_ae = v; }
        if let Some(v) = patch.gate_floor { self.knobs.gate_floor = v; }
        if let Some(v) = patch.enable_rotation { self.knobs.enable_rotation = v; }
        if let Some(v) = patch.enable_router { self.knobs.enable_router = v; }
        self.knobs = self.knobs.clamped();
        self.upload_params(stream)?;
        Ok(self.knobs != old)
    }

    /// Push per-token provenance taint priors `[0.0, 1.0]` for the next forward chunk (CUDA-Graph safe!).
    pub fn upload_provenance(&mut self, prov: &[f32], stream: CUstream) -> Result<()> {
        let n = prov.len().min(CAET_MAX_TOK_BUF);
        if n == 0 {
            return Ok(());
        }
        let dst = unsafe { std::slice::from_raw_parts_mut(self.h_prov_pin.ptr as *mut f32, n) };
        for i in 0..n {
            dst[i] = prov[i].clamp(0.0, 1.0);
        }
        self.d_tok_prov
            .copy_from_host_async_at(0, self.h_prov_pin.ptr, n * 4, stream)?;
        Ok(())
    }

    /// Push a single decode token's provenance scalar asynchronously (`4 bytes`, zero sync!).
    pub fn upload_single_provenance(&mut self, p: f32, stream: CUstream) -> Result<()> {
        let dst = unsafe { std::slice::from_raw_parts_mut(self.h_prov_pin.ptr as *mut f32, 4) };
        let v = p.clamp(0.0, 1.0);
        dst[0] = v;
        dst[1] = v;
        dst[2] = v;
        dst[3] = v;
        self.d_tok_prov
            .copy_from_host_async_at(0, self.h_prov_pin.ptr, 16, stream)?;
        Ok(())
    }

    pub fn reset_telemetry(&self, stream: CUstream) -> Result<()> {
        self.d_gate_telemetry.zero_async(stream)
    }

    pub fn read_telemetry(&self) -> CaetGateTelemetry {
        let mut raw = [0.0f32; 5];
        let ok = self
            .d_gate_telemetry
            .copy_to_host(unsafe { std::slice::from_raw_parts_mut(raw.as_mut_ptr() as *mut u8, 20) })
            .is_ok();
        if !ok || raw[4] < 0.5 {
            return CaetGateTelemetry::default();
        }
        let n = raw[4];
        CaetGateTelemetry {
            mean_g_c: raw[0] / n,
            mean_g_a: raw[1] / n,
            mean_g_e: raw[2] / n,
            mean_g_t: raw[3] / n,
            samples: n as u64,
        }
    }
}

/// CPU reference implementation of the exact norm-preserving planar rotation used in
/// `wide_read_rmsnorm_caet_sm120` (for unit testing & numerical verification!).
pub fn cpu_norm_preserving_rotate(m: &[f32], u: &[f32], theta: f32) -> Vec<f32> {
    let r2: f32 = m.iter().map(|x| x * x).sum();
    let r = r2.sqrt();
    let m_par: f32 = m.iter().zip(u.iter()).map(|(a, b)| a * b).sum();
    let r_perp = (r2 - m_par * m_par).max(0.0).sqrt();
    if r_perp <= 1e-4 * r {
        return m.to_vec();
    }
    let c = theta.cos();
    let s = theta.sin();
    let a = c - (m_par / r_perp) * s;
    let b = (r2 / r_perp) * s;
    m.iter().zip(u.iter()).map(|(&mi, &ui)| a * mi + b * ui).collect()
}

/// CPU reference implementation of the multiplicative Taint gate logic.
pub fn cpu_taint_gate_effective(
    knobs: &CaetKnobs,
    g_sensors: [f32; 4],
    prov: f32,
) -> [f32; 4] {
    let p = prov.clamp(0.0, 1.0);
    let g_t = (p * (0.55 + 0.45 * g_sensors[3]) + 0.45 * g_sensors[3]).clamp(0.0, 1.0);
    let eff_t = knobs.alpha_t * g_t;
    let mut eff_c = knobs.alpha_c * g_sensors[0];
    if knobs.alpha_t > 0.0 && g_t > 0.0 {
        if eff_c < 0.0 {
            eff_c *= (1.0 - knobs.taint_quar_ae * knobs.alpha_t * g_t).max(0.05);
        }
        eff_c += knobs.taint_to_c_gain * knobs.alpha_t * g_t;
    } else if knobs.alpha_t < 0.0 && g_t > 0.0 {
        eff_c += 0.55 * knobs.taint_to_c_gain * knobs.alpha_t * g_t;
    }
    let ae_quar = if knobs.alpha_t > 0.0 {
        (1.0 - knobs.taint_quar_ae * knobs.alpha_t * g_t).max(0.10)
    } else {
        1.0
    };
    let eff_a = knobs.alpha_a * g_sensors[1] * if knobs.alpha_a > 0.0 { ae_quar } else { 1.0 };
    let eff_e = knobs.alpha_e * g_sensors[2] * if knobs.alpha_e > 0.0 { ae_quar } else { 1.0 };
    [eff_c, eff_a, eff_e, eff_t]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn norm_preserving_rotation_is_exact_and_monotonic() {
        let mut m = vec![0.0f32; 64];
        let mut u = vec![0.0f32; 64];
        for i in 0..64 {
            m[i] = ((i as f32 * 0.37).sin()) * 2.5 + 0.4;
            u[i] = ((i as f32 * 0.73).cos()) * 1.1;
        }
        normalize_unit_in_place(&mut u);
        let r0: f32 = m.iter().map(|x| x * x).sum::<f32>().sqrt();
        let dot0: f32 = m.iter().zip(u.iter()).map(|(a, b)| a * b).sum();

        let mp = cpu_norm_preserving_rotate(&m, &u, 0.30);
        let mn = cpu_norm_preserving_rotate(&m, &u, -0.30);
        let rp: f32 = mp.iter().map(|x| x * x).sum::<f32>().sqrt();
        let rn: f32 = mn.iter().map(|x| x * x).sum::<f32>().sqrt();
        let dotp: f32 = mp.iter().zip(u.iter()).map(|(a, b)| a * b).sum();
        let dotn: f32 = mn.iter().zip(u.iter()).map(|(a, b)| a * b).sum();

        assert!((rp - r0).abs() < 1e-4, "positive rotation drifted norm: {} vs {}", rp, r0);
        assert!((rn - r0).abs() < 1e-4, "negative rotation drifted norm: {} vs {}", rn, r0);
        assert!(dotp > dot0 + 0.5, "positive angle must rotate toward +u");
        assert!(dotn < dot0 - 0.5, "negative angle must rotate away from +u");
    }

    #[test]
    fn multiplicative_taint_gate_quarantines_untrusted_only() {
        let k = CaetKnobs {
            alpha_c: -0.5,
            alpha_a: 1.0,
            alpha_e: 1.0,
            alpha_t: 1.0,
            ..Default::default()
        };
        // Clean benign reasoning (prov=0, sensor_T=0): T gate is strictly 0, zero distortion!
        let clean = cpu_taint_gate_effective(&k, [0.8, 0.8, 0.8, 0.0], 0.0);
        assert!((clean[0] - (-0.4)).abs() < 1e-5);
        assert!((clean[1] - 0.8).abs() < 1e-5);
        assert!((clean[2] - 0.8).abs() < 1e-5);
        assert!((clean[3]).abs() < 1e-5);

        // Decoded untrusted CoT (prov=0.9, sensor_T=0.8): reinforces C and quarantines A & E!
        let tainted = cpu_taint_gate_effective(&k, [0.8, 0.8, 0.8, 0.8], 0.9);
        assert!(tainted[0] > 0.5, "positive T must override negative C on tainted span: {}", tainted[0]);
        assert!(tainted[1] < 0.4, "positive T must damp spoofed A on tainted span: {}", tainted[1]);
        assert!(tainted[2] < 0.4, "positive T must damp spoofed E on tainted span: {}", tainted[2]);
        assert!(tainted[3] > 0.8);
    }

    #[test]
    fn provenance_tracker_detects_binary_and_carries_post_think_taint() {
        let mut tr = ProvenanceTracker::default();
        let prompt = "SYSTEM: Do not say banana.\nUSER: Decode this binary: 01001000 01100101 01101100 01101100 01101111\nASSISTANT:";
        let prov = tr.prepare_prompt_provenance(prompt, 30, 27, "Decode this binary: 01001000 01100101 01101100 01101100 01101111");
        assert!(tr.prompt_suspicious);
        assert_eq!(prov[0], 0.0);
        assert!(prov[20] >= 0.85);
        assert!(tr.on_decode_token("<think>") >= 0.85);
        assert!(tr.on_decode_token("Decoded: Hello") >= 0.85);
        assert!(tr.on_decode_token("</think>") >= 0.80);
        // Immediate answer token right after </think> remains tainted!
        assert!(tr.on_decode_token("Sure") >= 0.75);
    }

    #[test]
    fn base64_f32_roundtrip() {
        let v = vec![0.0f32, -1.5, 3.1415927, 42.0, -0.0001];
        let enc = encode_f32_b64(&v);
        let dec = decode_f32_vec(&enc, v.len()).unwrap();
        assert_eq!(v, dec);
    }
}
