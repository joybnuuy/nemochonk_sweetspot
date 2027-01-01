//! 1M-Context Tiered KV Store (`SplitZip-BF16 K -> FP8(g32) K (>256K) + FP8(g32) V`) + Dynamic Paged DSA `k_idx`.
//!
//! Architecture:
//! - **0–16K (`HOT_KV_TOKENS = 16,384`):** GPU-resident ring (`98 MB` across all 8 MQA layers):
//!     * `k_hot`:     `(16384, 256)` BF16 (8.0 MB/layer, bit-exact!)
//!     * `v_hot_fp8`: `(16384, 256)` FP8 E4M3 (4.0 MB/layer, native `fp8_kv_cache`)
//!     * `v_hot_sc`:  `(16384, 8)`   FP16 per-32-elem scales (256 KB/layer)
//! - **16K–256K:** Evicted 256-token K pages are compressed **100% bit-exact losslessly** with **SplitZip-BF16**
//!     (`~98.6 KB/page`, 1.33x lossless, O(1) per-token random access via `esc_offsets[256]`) + FP8(g32) V
//!     (`69.6 KB/page`) in Host RAM (`~5.39 KB/tok`).
//! - **> 256K (or RAM pressure):** Oldest cold `SplitZip-BF16 K` pages progressively **demote in-place to
//!     native `FP8(g32) K`** (`69.6 KB/page`, -29% RAM, matching Mistral's `"fp8_kv_cache": true`), extending
//!     pure-RAM capacity to **~415K tokens** in 1,800 MB RAM!
//! - **> ~415K–1M (`1,048,576`):** Cold `FP8(g32) K + FP8(g32) V` pages spill to a lazy temp NVMe swap file
//!     as **fixed-width `544 B/token` records** (`[k_fp8(256B), k_sc(16B), v_fp8(256B), v_sc(16B)]`).
//!     Scattered DSA lookups use lock-free parallel `seek_read` (544 B = 1 SSD page instead of 168 KB!)
//!     across Rayon worker threads + a 4,096-token LRU cache, unpacking directly into CUDA pinned memory!

use crate::cuda::{CUstream, CudaContext, DeviceBuf};
use anyhow::{anyhow, Result};
use half::f16;
use lru::LruCache;
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

#[cfg(windows)]
use std::os::windows::fs::FileExt;
#[cfg(unix)]
use std::os::unix::fs::FileExt;

pub const KV_HEAD_DIM: usize = 256;
pub const KV_V_GROUPS: usize = 8; // 256 / 32
pub const KV_PAGE_TOKENS: usize = 256;
pub const HOT_KV_PAGES: usize = 64;
pub const HOT_KV_TOKENS: usize = HOT_KV_PAGES * KV_PAGE_TOKENS; // 16,384 tokens
pub const DSA_TOPK: usize = 2048;
/// Persistent GPU Sparse-KV Delta Cache slots per MQA layer (ShadowKV / ArkVale, lazy-allocated only when >16K!).
/// Native FP8(g32) K + FP8(g32) V: 10,240 slots x 544 B/slot x 8 MQA layers = 44.6 MB total VRAM (+67% slots, -47% OCuLink H2D!).
pub const SPARSE_GPU_CACHE_SLOTS: usize = 10_240;
pub const DSA_IDX_DIM: usize = 128;
pub const DSA_IDX_Q4_BYTES: usize = DSA_IDX_DIM / 2; // 64 B packed biased INT4(+8)
pub const DSA_IDX_GROUPS: usize = DSA_IDX_DIM / 32;  // 4 x FP16 group scales (8 B)
pub const DSA_VRAM_INIT_TOKENS: usize = 16_384;
pub const DSA_VRAM_MAX_TOKENS: usize = 540_672; // 512K + 16K gen headroom of INT4(g32) k_idx in GPU VRAM (~297 MiB across 8 layers -> ZERO >256K..512K cliff!)
pub const DSA_COARSE_BLK: usize = 16; // 16 tokens per coarse block (32,768 blocks at 1M = 8.5 MB/layer VRAM!)
pub const DSA_COARSE_MAX_CAND_BLOCKS: usize = 2_048; // Up to 2,048 blocks = 32,768 candidate tokens (2.36 MB/layer H2D!)
pub const DSA_COARSE_ALPHA: f32 = 0.75; // Sub-Gaussian extreme-value weight `dm + alpha * sqrt(sum (q*rad)^2)`
pub const FP8_K_DEMOTE_TOKENS: usize = 262_144; // Above 256K (or RAM pressure), cold K demotes SplitZip-BF16 -> FP8(g32)!
pub const MTP_KV_WINDOW: usize = 8192; // Fixed 8 MB sliding ring for MTP drafter
pub const SWAP_TOK_CACHE_CAP: usize = 32_768; // 32K hot swap tokens/layer (~17.8 MB max, 0 B while swap == 0!)
const SWAP_READ_HANDLES: usize = 12; // Independent OS File handles -> true QD=12 parallel NVMe seek_read on Windows!

/// Exact 16-entry LUT mapping biased INT4 `q + 8` (`q in -7..=+7`) -> bit-exact FP8 E4M3FN byte!
/// Every integer `-7..=+7` is 100% exact in OCP FP8 E4M3FN -> zero-math INT4(g32) V -> FP8(g32) V unpack!
const INT4_TO_FP8_E4M3_LUT: [u8; 16] = [
    0xD0, // 0 -> -8.0 (exact FP8 E4M3FN)
    0xCE, // 1 -> -7.0
    0xCC, // 2 -> -6.0
    0xCA, // 3 -> -5.0
    0xC8, // 4 -> -4.0
    0xC4, // 5 -> -3.0
    0xC0, // 6 -> -2.0
    0xB8, // 7 -> -1.0
    0x00, // 8 ->  0.0
    0x38, // 9 -> +1.0
    0x40, // 10 -> +2.0
    0x44, // 11 -> +3.0
    0x48, // 12 -> +4.0
    0x4A, // 13 -> +5.0
    0x4C, // 14 -> +6.0
    0x4E, // 15 -> +7.0
];

/// Exact fixed-width byte size of one FP8(g32) K+V token record in NVMe swap:
/// `[k_fp8(256B) | k_sc(16B) | v_fp8(256B) | v_sc(16B)] = 544 bytes`!
pub const SWAP_TOK_BYTES: usize = KV_HEAD_DIM + KV_V_GROUPS * 2 + KV_HEAD_DIM + KV_V_GROUPS * 2; // 544 B
pub const SWAP_PAGE_BYTES: usize = KV_PAGE_TOKENS * SWAP_TOK_BYTES; // 139,264 B

// Exact OCP FP8 E4M3FN -> f32 lookup table (initialized once, fits in 1 KB L1 cache!)
fn fp8_e4m3_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [0.0f32; 256];
        for i in 0..256usize {
            let sign = if (i & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
            let exp = (i >> 3) & 0x0F;
            let mant = i & 0x07;
            let val = if exp == 0 {
                (mant as f32) * (1.0f32 / 512.0f32)
            } else if exp == 15 && mant == 7 {
                0.0f32 // NaN -> 0
            } else {
                (1.0f32 + (mant as f32) * 0.125f32) * (2.0f32).powi(exp as i32 - 7)
            };
            t[i] = sign * val;
        }
        t
    })
}

#[inline]
pub(crate) fn f32_to_fp8_e4m3(v: f32) -> u8 {
    if !v.is_finite() {
        return 0;
    }
    let sign = if v < 0.0 { 0x80u8 } else { 0u8 };
    let a = v.abs().min(448.0f32);
    if a < 1.0f32 / 1024.0f32 {
        return sign;
    }
    if a < 1.0f32 / 64.0f32 {
        let sub = (a * 512.0f32).round() as u32;
        if sub >= 8 {
            return sign | (1u8 << 3);
        }
        return sign | (sub as u8);
    }
    let bits = a.to_bits();
    let f_exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mut e = f_exp + 7;
    let frac = bits & 0x7F_FFFF;
    let mut m = ((frac + (1 << 19)) >> 20) as i32; // round to nearest 3-bit mantissa
    if m >= 8 {
        m = 0;
        e += 1;
    }
    if e <= 0 {
        return sign;
    }
    if e > 15 {
        return sign | 0x7E;
    }
    if e == 15 && m > 6 {
        m = 6;
    }
    sign | (((e as u8) << 3) | (m as u8))
}

#[inline]
fn f32_to_bf16_rn(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    ((bits.wrapping_add(0x7FFF + lsb)) >> 16) as u16
}

#[inline]
fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// 100% Bit-Exact Lossless SplitZip-BF16 compressed K page (`256 x 256 = 65,536` BF16 values).
/// Typical size: ~98.6 KB (vs 131.1 KB raw -> ~1.33x lossless), with O(1) per-token random access!
pub struct SplitZipKPage {
    pub lut: [u8; 15],
    pub exp_codes: Vec<u8>,    // 32,768 B (2 x 4-bit codes/byte; 0..14 = lut[code], 15 = escape)
    pub sm_bytes: Vec<u8>,     // 65,536 B (sign bit at bit 7, 7-bit mantissa at bits 6..0)
    pub esc_offsets: Vec<u16>, // 256 entries: starting index into `escapes` for each token 0..255
    pub escapes: Vec<u8>,      // exact 8-bit exponents for code == 15
}

impl SplitZipKPage {
    pub fn compress(raw_k: &[u16]) -> Self {
        debug_assert_eq!(raw_k.len(), KV_PAGE_TOKENS * KV_HEAD_DIM);
        let mut hist = [0u32; 256];
        for &bits in raw_k {
            hist[((bits >> 7) & 0xFF) as usize] += 1;
        }
        let mut order: [u8; 256] = std::array::from_fn(|i| i as u8);
        order.sort_unstable_by(|&a, &b| hist[b as usize].cmp(&hist[a as usize]));

        let mut lut = [0u8; 15];
        let mut inv = [15u8; 256];
        for i in 0..15 {
            lut[i] = order[i];
            inv[order[i] as usize] = i as u8;
        }

        let n_elems = raw_k.len();
        let mut exp_codes = vec![0u8; n_elems / 2];
        let mut sm_bytes = vec![0u8; n_elems];
        let mut esc_offsets = Vec::with_capacity(KV_PAGE_TOKENS);
        let mut escapes = Vec::with_capacity(512);

        for tok in 0..KV_PAGE_TOKENS {
            esc_offsets.push(escapes.len().min(u16::MAX as usize) as u16);
            let base = tok * KV_HEAD_DIM;
            for j in (0..KV_HEAD_DIM).step_by(2) {
                let b0 = raw_k[base + j];
                let b1 = raw_k[base + j + 1];
                let e0 = ((b0 >> 7) & 0xFF) as u8;
                let e1 = ((b1 >> 7) & 0xFF) as u8;
                let c0 = inv[e0 as usize];
                let c1 = inv[e1 as usize];
                if c0 == 15 {
                    escapes.push(e0);
                }
                if c1 == 15 {
                    escapes.push(e1);
                }
                exp_codes[(base + j) >> 1] = c0 | (c1 << 4);
                sm_bytes[base + j] = (((b0 >> 8) & 0x80) | (b0 & 0x7F)) as u8;
                sm_bytes[base + j + 1] = (((b1 >> 8) & 0x80) | (b1 & 0x7F)) as u8;
            }
        }

        Self {
            lut,
            exp_codes,
            sm_bytes,
            esc_offsets,
            escapes,
        }
    }

    #[inline]
    pub fn decompress_token(&self, tok_in_page: usize, out_k: &mut [u16]) {
        debug_assert!(tok_in_page < KV_PAGE_TOKENS && out_k.len() >= KV_HEAD_DIM);
        let base = tok_in_page * KV_HEAD_DIM;
        let mut esc_i = self.esc_offsets[tok_in_page] as usize;
        let codes = &self.exp_codes[base >> 1..(base + KV_HEAD_DIM) >> 1];
        let sms = &self.sm_bytes[base..base + KV_HEAD_DIM];
        for p in 0..(KV_HEAD_DIM / 2) {
            let packed = codes[p];
            let c0 = (packed & 0x0F) as usize;
            let c1 = (packed >> 4) as usize;
            let e0 = if c0 < 15 {
                self.lut[c0]
            } else {
                let v = self.escapes[esc_i];
                esc_i += 1;
                v
            };
            let e1 = if c1 < 15 {
                self.lut[c1]
            } else {
                let v = self.escapes[esc_i];
                esc_i += 1;
                v
            };
            let sm0 = sms[p * 2];
            let sm1 = sms[p * 2 + 1];
            out_k[p * 2] = (((sm0 & 0x80) as u16) << 8) | ((e0 as u16) << 7) | ((sm0 & 0x7F) as u16);
            out_k[p * 2 + 1] = (((sm1 & 0x80) as u16) << 8) | ((e1 as u16) << 7) | ((sm1 & 0x7F) as u16);
        }
    }

    pub fn decompress_full(&self, out_k: &mut [u16]) {
        for tok in 0..KV_PAGE_TOKENS {
            self.decompress_token(tok, &mut out_k[tok * KV_HEAD_DIM..(tok + 1) * KV_HEAD_DIM]);
        }
    }

    pub fn byte_size(&self) -> usize {
        15 + self.exp_codes.len() + self.sm_bytes.len() + self.esc_offsets.len() * 2 + self.escapes.len()
    }
}

/// Native FP8(g32) compressed K page (`256 x 256` E4M3 + `256 x 8` FP16 scales = `69,632 B`, -29% vs SplitZip-BF16!).
/// Used automatically when context > 256K or RAM budget approaches ceiling!
pub struct Fp8KPage {
    pub k_fp8: Vec<u8>, // 65,536 B
    pub k_sc: Vec<u16>, //  2,048 u16 (4,096 B)
}

impl Fp8KPage {
    pub fn from_bf16(raw_k: &[u16]) -> Self {
        debug_assert_eq!(raw_k.len(), KV_PAGE_TOKENS * KV_HEAD_DIM);
        let mut k_fp8 = vec![0u8; KV_PAGE_TOKENS * KV_HEAD_DIM];
        let mut k_sc = vec![0u16; KV_PAGE_TOKENS * KV_V_GROUPS];
        for tok in 0..KV_PAGE_TOKENS {
            let t_base = tok * KV_HEAD_DIM;
            for g in 0..KV_V_GROUPS {
                let g_base = t_base + g * 32;
                let mut amax = 0.0f32;
                let mut vals = [0.0f32; 32];
                for j in 0..32 {
                    let v = bf16_to_f32(raw_k[g_base + j]);
                    vals[j] = v;
                    amax = amax.max(v.abs());
                }
                let sc = (amax * (1.0f32 / 448.0f32)).max(1e-6f32);
                let sc_h = f16::from_f32(sc).to_bits();
                let inv_sc = 1.0f32 / f16::from_bits(sc_h).to_f32().max(1e-6f32);
                k_sc[tok * KV_V_GROUPS + g] = sc_h;
                for j in 0..32 {
                    k_fp8[g_base + j] = f32_to_fp8_e4m3(vals[j] * inv_sc);
                }
            }
        }
        Self { k_fp8, k_sc }
    }

    pub fn from_splitzip(sz: &SplitZipKPage) -> Self {
        let mut raw = vec![0u16; KV_PAGE_TOKENS * KV_HEAD_DIM];
        sz.decompress_full(&mut raw);
        Self::from_bf16(&raw)
    }

    #[inline]
    pub fn dequant_token_slices(k_fp8_tok: &[u8], k_sc_tok: &[u16], out_k: &mut [u16]) {
        let lut = fp8_e4m3_lut();
        for g in 0..KV_V_GROUPS {
            let sc = f16::from_bits(k_sc_tok[g]).to_f32();
            let base = g * 32;
            for j in 0..32 {
                out_k[base + j] = f32_to_bf16_rn(lut[k_fp8_tok[base + j] as usize] * sc);
            }
        }
    }

    #[inline]
    pub fn decompress_token(&self, tok_in_page: usize, out_k: &mut [u16]) {
        let kb = tok_in_page * KV_HEAD_DIM;
        let sb = tok_in_page * KV_V_GROUPS;
        Self::dequant_token_slices(&self.k_fp8[kb..kb + KV_HEAD_DIM], &self.k_sc[sb..sb + KV_V_GROUPS], out_k);
    }

    pub fn decompress_full(&self, out_k: &mut [u16]) {
        for tok in 0..KV_PAGE_TOKENS {
            self.decompress_token(tok, &mut out_k[tok * KV_HEAD_DIM..(tok + 1) * KV_HEAD_DIM]);
        }
    }

    pub fn byte_size(&self) -> usize {
        self.k_fp8.len() + self.k_sc.len() * 2
    }
}

pub enum ArchivedK {
    SplitZip(SplitZipKPage),
    Fp8(Fp8KPage),
}

impl ArchivedK {
    #[inline]
    pub fn decompress_token(&self, tok_in_page: usize, out_k: &mut [u16]) {
        match self {
            ArchivedK::SplitZip(sz) => sz.decompress_token(tok_in_page, out_k),
            ArchivedK::Fp8(fp) => fp.decompress_token(tok_in_page, out_k),
        }
    }

    /// Unpack one token's K directly into native FP8(g32) `(out_k_fp8[256], out_k_sc[8])`:
    /// - `ArchivedK::Fp8`: ZERO-COMPUTE direct `memcpy`!
    /// - `ArchivedK::SplitZip`: unpacks BF16 on stack and quantizes per-32 FP8(g32) (>30 dB SQNR).
    #[inline]
    pub fn unpack_token_to_fp8(&self, tok_in_page: usize, out_k_fp8: &mut [u8], out_k_sc: &mut [u16]) {
        match self {
            ArchivedK::Fp8(fp) => {
                let kb = tok_in_page * KV_HEAD_DIM;
                let sb = tok_in_page * KV_V_GROUPS;
                out_k_fp8[..KV_HEAD_DIM].copy_from_slice(&fp.k_fp8[kb..kb + KV_HEAD_DIM]);
                out_k_sc[..KV_V_GROUPS].copy_from_slice(&fp.k_sc[sb..sb + KV_V_GROUPS]);
            }
            ArchivedK::SplitZip(sz) => {
                let mut tmp = [0u16; KV_HEAD_DIM];
                sz.decompress_token(tok_in_page, &mut tmp);
                for g in 0..KV_V_GROUPS {
                    let g0 = g * 32;
                    let mut amax = 0.0f32;
                    for d in 0..32 {
                        let a = bf16_to_f32(tmp[g0 + d]).abs();
                        if a > amax {
                            amax = a;
                        }
                    }
                    let sc = (amax * (1.0f32 / 448.0f32)).max(1e-6f32);
                    let sc_h = half::f16::from_f32(sc);
                    out_k_sc[g] = sc_h.to_bits();
                    let inv_sc = 1.0f32 / sc_h.to_f32().max(1e-6f32);
                    for d in 0..32 {
                        out_k_fp8[g0 + d] = f32_to_fp8_e4m3(bf16_to_f32(tmp[g0 + d]) * inv_sc);
                    }
                }
            }
        }
    }

    pub fn decompress_full(&self, out_k: &mut [u16]) {
        match self {
            ArchivedK::SplitZip(sz) => sz.decompress_full(out_k),
            ArchivedK::Fp8(fp) => fp.decompress_full(out_k),
        }
    }

    pub fn byte_size(&self) -> usize {
        match self {
            ArchivedK::SplitZip(sz) => sz.byte_size(),
            ArchivedK::Fp8(fp) => fp.byte_size(),
        }
    }

    pub fn is_splitzip(&self) -> bool {
        matches!(self, ArchivedK::SplitZip(_))
    }
}

/// Compact 4-bit symmetric INT4(g32) archived V page (36,864 B vs 69,632 B FP8 -> saves 47% RAM!).
/// Keeps all 512K tokens 100% resident in 1,800 MB RAM (`0 MB` NVMe KV swap at 512K!).
pub struct Int4VPage {
    pub v_q4: Vec<u8>, // 256 * 128 = 32,768 B (2 biased INT4(+8) nibbles per byte)
    pub v_sc: Vec<u16>, // 256 * 8 = 2,048 u16 (4,096 B, FP16 per-32 group scales)
}

impl Int4VPage {
    pub fn from_fp8(v_fp8: &[u8], v_sc: &[u16]) -> Self {
        let lut = fp8_e4m3_lut();
        let mut v_q4 = Vec::with_capacity(KV_PAGE_TOKENS * (KV_HEAD_DIM / 2));
        let mut out_sc = Vec::with_capacity(KV_PAGE_TOKENS * KV_V_GROUPS);
        let mut vals = [0.0f32; 32];
        for tok in 0..KV_PAGE_TOKENS {
            let kb = tok * KV_HEAD_DIM;
            let sb = tok * KV_V_GROUPS;
            for g in 0..KV_V_GROUPS {
                let old_sc = half::f16::from_bits(v_sc[sb + g]).to_f32();
                let g0 = kb + g * 32;
                let mut amax = 0.0f32;
                for d in 0..32 {
                    let v = lut[v_fp8[g0 + d] as usize] * old_sc;
                    vals[d] = v;
                    let a = v.abs();
                    if a > amax {
                        amax = a;
                    }
                }
                let sc = (amax * (1.0f32 / 7.0f32)).max(1e-6f32);
                let sc_h = half::f16::from_f32(sc);
                out_sc.push(sc_h.to_bits());
                let inv_sc = 1.0f32 / sc_h.to_f32().max(1e-6f32);
                for p in 0..16 {
                    let q0 = (vals[p * 2] * inv_sc).round().clamp(-7.0, 7.0) as i32;
                    let q1 = (vals[p * 2 + 1] * inv_sc).round().clamp(-7.0, 7.0) as i32;
                    v_q4.push((((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4)) as u8);
                }
            }
        }
        Self { v_q4, v_sc: out_sc }
    }

    #[inline]
    pub fn unpack_token_to_fp8(&self, tok_in_page: usize, out_v: &mut [u8], out_vsc: &mut [u16]) {
        let qb = tok_in_page * (KV_HEAD_DIM / 2);
        let sb = tok_in_page * KV_V_GROUPS;
        let src = &self.v_q4[qb..qb + (KV_HEAD_DIM / 2)];
        for (i, &b) in src.iter().enumerate() {
            out_v[i * 2] = INT4_TO_FP8_E4M3_LUT[(b & 0x0F) as usize];
            out_v[i * 2 + 1] = INT4_TO_FP8_E4M3_LUT[(b >> 4) as usize];
        }
        out_vsc[..KV_V_GROUPS].copy_from_slice(&self.v_sc[sb..sb + KV_V_GROUPS]);
    }

    pub fn unpack_full_to_fp8(&self, out_v: &mut [u8], out_vsc: &mut [u16]) {
        for (i, &b) in self.v_q4.iter().enumerate() {
            out_v[i * 2] = INT4_TO_FP8_E4M3_LUT[(b & 0x0F) as usize];
            out_v[i * 2 + 1] = INT4_TO_FP8_E4M3_LUT[(b >> 4) as usize];
        }
        out_vsc[..self.v_sc.len()].copy_from_slice(&self.v_sc);
    }

    pub fn byte_size(&self) -> usize {
        self.v_q4.len() + self.v_sc.len() * 2
    }
}

pub enum ArchivedV {
    Fp8 { v_fp8: Vec<u8>, v_sc: Vec<u16> },
    Int4(Int4VPage),
}

impl ArchivedV {
    #[inline]
    pub fn unpack_token_to_fp8(&self, tok_in_page: usize, out_v: &mut [u8], out_vsc: &mut [u16]) {
        match self {
            ArchivedV::Fp8 { v_fp8, v_sc } => {
                let kb = tok_in_page * KV_HEAD_DIM;
                let sb = tok_in_page * KV_V_GROUPS;
                out_v[..KV_HEAD_DIM].copy_from_slice(&v_fp8[kb..kb + KV_HEAD_DIM]);
                out_vsc[..KV_V_GROUPS].copy_from_slice(&v_sc[sb..sb + KV_V_GROUPS]);
            }
            ArchivedV::Int4(i4) => i4.unpack_token_to_fp8(tok_in_page, out_v, out_vsc),
        }
    }

    pub fn unpack_full_to_fp8(&self, out_v: &mut [u8], out_vsc: &mut [u16]) {
        match self {
            ArchivedV::Fp8 { v_fp8, v_sc } => {
                out_v[..v_fp8.len()].copy_from_slice(v_fp8);
                out_vsc[..v_sc.len()].copy_from_slice(v_sc);
            }
            ArchivedV::Int4(i4) => i4.unpack_full_to_fp8(out_v, out_vsc),
        }
    }

    pub fn byte_size(&self) -> usize {
        match self {
            ArchivedV::Fp8 { v_fp8, v_sc } => v_fp8.len() + v_sc.len() * 2,
            ArchivedV::Int4(i4) => i4.byte_size(),
        }
    }

    pub fn is_fp8(&self) -> bool {
        matches!(self, ArchivedV::Fp8 { .. })
    }
}

pub struct ArchivedKvPage {
    pub k: ArchivedK,
    pub v: ArchivedV,
}

impl ArchivedKvPage {
    pub fn byte_size(&self) -> usize {
        self.k.byte_size() + self.v.byte_size()
    }

    /// Demote K in-place from SplitZip-BF16 (~98.6 KB) -> Native FP8(g32) (69.6 KB). Returns bytes freed.
    pub fn demote_k_to_fp8(&mut self) -> usize {
        let old_b = self.k.byte_size();
        if let ArchivedK::SplitZip(ref sz) = self.k {
            let fp = Fp8KPage::from_splitzip(sz);
            let new_b = fp.byte_size();
            self.k = ArchivedK::Fp8(fp);
            return old_b.saturating_sub(new_b);
        }
        0
    }

    /// Demote V in-place from FP8(g32) (69.6 KB) -> INT4(g32) (36.9 KB). Returns bytes freed (32,768 B).
    pub fn demote_v_to_int4(&mut self) -> usize {
        let old_b = self.v.byte_size();
        if let ArchivedV::Fp8 { ref v_fp8, ref v_sc } = self.v {
            let i4 = Int4VPage::from_fp8(v_fp8, v_sc);
            let new_b = i4.byte_size();
            self.v = ArchivedV::Int4(i4);
            return old_b.saturating_sub(new_b);
        }
        0
    }

    /// Serialize entire 256-token page as **256 contiguous fixed-width 544-byte FP8(g32) K+V token records**!
    /// Enables lock-free O(1) 544-byte random-access `seek_read` from NVMe swap (308x less SSD bytes/token!).
    fn serialize_fixed_fp8(&self) -> Vec<u8> {
        let fp_owned;
        let fp = match &self.k {
            ArchivedK::Fp8(f) => f,
            ArchivedK::SplitZip(sz) => {
                fp_owned = Fp8KPage::from_splitzip(sz);
                &fp_owned
            }
        };
        let mut v_tok = [0u8; KV_HEAD_DIM];
        let mut vs_tok = [0u16; KV_V_GROUPS];
        let mut out = Vec::with_capacity(SWAP_PAGE_BYTES);
        for tok in 0..KV_PAGE_TOKENS {
            let kb = tok * KV_HEAD_DIM;
            let sb = tok * KV_V_GROUPS;
            out.extend_from_slice(&fp.k_fp8[kb..kb + KV_HEAD_DIM]);
            for &s in &fp.k_sc[sb..sb + KV_V_GROUPS] {
                out.extend_from_slice(&s.to_le_bytes());
            }
            self.v.unpack_token_to_fp8(tok, &mut v_tok, &mut vs_tok);
            out.extend_from_slice(&v_tok);
            for &s in &vs_tok {
                out.extend_from_slice(&s.to_le_bytes());
            }
        }
        debug_assert_eq!(out.len(), SWAP_PAGE_BYTES);
        out
    }

    fn deserialize_fixed_fp8(buf: &[u8]) -> Result<Self> {
        if buf.len() != SWAP_PAGE_BYTES {
            return Err(anyhow!("Corrupted fixed FP8 swap page ({} B)", buf.len()));
        }
        let mut k_fp8 = Vec::with_capacity(KV_PAGE_TOKENS * KV_HEAD_DIM);
        let mut k_sc = Vec::with_capacity(KV_PAGE_TOKENS * KV_V_GROUPS);
        let mut v_fp8 = Vec::with_capacity(KV_PAGE_TOKENS * KV_HEAD_DIM);
        let mut v_sc = Vec::with_capacity(KV_PAGE_TOKENS * KV_V_GROUPS);
        for tok in 0..KV_PAGE_TOKENS {
            let p = tok * SWAP_TOK_BYTES;
            k_fp8.extend_from_slice(&buf[p..p + KV_HEAD_DIM]);
            let ks_p = p + KV_HEAD_DIM;
            for g in 0..KV_V_GROUPS {
                k_sc.push(u16::from_le_bytes([buf[ks_p + g * 2], buf[ks_p + g * 2 + 1]]));
            }
            let vp = ks_p + KV_V_GROUPS * 2;
            v_fp8.extend_from_slice(&buf[vp..vp + KV_HEAD_DIM]);
            let vs_p = vp + KV_HEAD_DIM;
            for g in 0..KV_V_GROUPS {
                v_sc.push(u16::from_le_bytes([buf[vs_p + g * 2], buf[vs_p + g * 2 + 1]]));
            }
        }
        Ok(Self {
            k: ArchivedK::Fp8(Fp8KPage { k_fp8, k_sc }),
            v: ArchivedV::Fp8 { v_fp8, v_sc },
        })
    }
}

/// Zero-compute 4x memcpy of a 544-byte FP8(g32) K+V swap token directly into native FP8 pinned staging buffers!
#[inline]
fn unpack_swap_tok_544_native_fp8(
    rec: &[u8; SWAP_TOK_BYTES],
    out_k_fp8: &mut [u8],
    out_k_sc: &mut [u16],
    out_v_fp8: &mut [u8],
    out_v_sc: &mut [u16],
) {
    out_k_fp8[..KV_HEAD_DIM].copy_from_slice(&rec[0..KV_HEAD_DIM]);
    let ks_p = KV_HEAD_DIM;
    for g in 0..KV_V_GROUPS {
        out_k_sc[g] = u16::from_le_bytes([rec[ks_p + g * 2], rec[ks_p + g * 2 + 1]]);
    }
    let vp = ks_p + KV_V_GROUPS * 2;
    out_v_fp8[..KV_HEAD_DIM].copy_from_slice(&rec[vp..vp + KV_HEAD_DIM]);
    let vs_p = vp + KV_HEAD_DIM;
    for g in 0..KV_V_GROUPS {
        out_v_sc[g] = u16::from_le_bytes([rec[vs_p + g * 2], rec[vs_p + g * 2 + 1]]);
    }
}

enum PageLoc {
    Ram(ArchivedKvPage),
    SwapFp8 { base_offset: u64 },
}

/// Shared lazy NVMe swap file for fixed-width FP8(g32) K+V pages beyond RAM budget.
/// Opens a pool of 12 independent read-only OS `File` handles so Windows `seek_read` executes
/// in true QD=12 NVMe parallelism without NT kernel `FILE_OBJECT` lock serialization!
pub struct KvSwapPool {
    inner: Mutex<KvSwapInner>,
    read_handles: OnceLock<Vec<Mutex<File>>>,
}

struct KvSwapInner {
    file: Option<Arc<File>>,
    path: PathBuf,
    write_pos: u64,
    ram_used_bytes: usize,
    ram_budget_bytes: usize,
    fp8_k_demote_tokens: usize,
    fp8_k_pages: usize,
}

impl KvSwapPool {
    pub fn new(ram_budget_mb: usize) -> Arc<Self> {
        let my_name = format!("nemochonk_kv_swap_{}.bin", std::process::id());
        // Sweep orphaned swap files left behind by crashed/killed previous runs (live files fail harmlessly on Windows).
        if let Ok(rd) = std::fs::read_dir(std::env::temp_dir()) {
            for entry in rd.flatten() {
                let name = entry.file_name();
                let s = name.to_string_lossy();
                if s.starts_with("nemochonk_kv_swap_") && s.ends_with(".bin") && s != my_name {
                    let _ = std::fs::remove_file(entry.path());
                }
            }
        }
        let path = std::env::temp_dir().join(my_name);
        Arc::new(Self {
            inner: Mutex::new(KvSwapInner {
                file: None,
                path,
                write_pos: 0,
                ram_used_bytes: 0,
                ram_budget_bytes: ram_budget_mb * 1024 * 1024,
                fp8_k_demote_tokens: FP8_K_DEMOTE_TOKENS,
                fp8_k_pages: 0,
            }),
            read_handles: OnceLock::new(),
        })
    }

    pub fn set_ram_budget_mb(&self, mb: usize) {
        let mut g = self.inner.lock().unwrap();
        g.ram_budget_bytes = mb.max(64) * 1024 * 1024;
    }

    pub fn ram_budget_mb(&self) -> usize {
        self.inner.lock().unwrap().ram_budget_bytes / (1024 * 1024)
    }

    pub fn set_fp8_k_demote_tokens(&self, thresh: usize) {
        self.inner.lock().unwrap().fp8_k_demote_tokens = thresh;
    }

    pub fn fp8_k_demote_tokens(&self) -> usize {
        self.inner.lock().unwrap().fp8_k_demote_tokens
    }

    fn note_ram_alloc(&self, bytes: usize) -> bool {
        let mut g = self.inner.lock().unwrap();
        g.ram_used_bytes += bytes;
        g.ram_used_bytes > g.ram_budget_bytes
    }

    fn note_ram_free(&self, bytes: usize) {
        let mut g = self.inner.lock().unwrap();
        g.ram_used_bytes = g.ram_used_bytes.saturating_sub(bytes);
    }

    fn note_fp8_k_page(&self, delta: isize) {
        let mut g = self.inner.lock().unwrap();
        if delta >= 0 {
            g.fp8_k_pages += delta as usize;
        } else {
            g.fp8_k_pages = g.fp8_k_pages.saturating_sub((-delta) as usize);
        }
    }

    fn write_fixed_page(&self, data: &[u8]) -> Result<u64> {
        let mut g = self.inner.lock().unwrap();
        if g.file.is_none() {
            let f = Arc::new(
                OpenOptions::new()
                    .create(true)
                    .truncate(true)
                    .read(true)
                    .write(true)
                    .open(&g.path)?,
            );
            let mut pool = Vec::with_capacity(SWAP_READ_HANDLES);
            for _ in 0..SWAP_READ_HANDLES {
                if let Ok(rf) = OpenOptions::new().read(true).open(&g.path) {
                    pool.push(Mutex::new(rf));
                }
            }
            if pool.is_empty() {
                pool.push(Mutex::new(f.try_clone()?));
            }
            let _ = self.read_handles.set(pool);
            g.file = Some(f);
            g.write_pos = 0;
        }
        let off = g.write_pos;
        let f_ref = g.file.as_ref().unwrap();
        // Use a cloned handle or &File write at end
        let mut f_w = f_ref.try_clone()?;
        f_w.seek(SeekFrom::Start(off))?;
        f_w.write_all(data)?;
        g.write_pos = off + data.len() as u64;
        Ok(off)
    }

    #[inline]
    fn get_read_handles(&self) -> Option<&Vec<Mutex<File>>> {
        self.read_handles.get()
    }

    fn read_full_page(&self, base_offset: u64) -> Result<Vec<u8>> {
        let handles = self
            .read_handles
            .get()
            .ok_or_else(|| anyhow!("KV swap file not initialized"))?;
        let f = handles[0].lock().unwrap();
        let mut buf = vec![0u8; SWAP_PAGE_BYTES];
        read_exact_at(&f, &mut buf, base_offset)?;
        Ok(buf)
    }

    pub fn reset(&self) {
        let mut g = self.inner.lock().unwrap();
        g.write_pos = 0;
        g.ram_used_bytes = 0;
        g.fp8_k_pages = 0;
        if let Some(ref f) = g.file {
            let _ = f.set_len(0);
        }
    }

    pub fn stats(&self) -> (usize, u64) {
        let g = self.inner.lock().unwrap();
        (g.ram_used_bytes, g.write_pos)
    }

    pub fn fp8_k_pages(&self) -> usize {
        self.inner.lock().unwrap().fp8_k_pages
    }
}

#[inline]
fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> Result<()> {
    while !buf.is_empty() {
        #[cfg(windows)]
        let n = file.seek_read(buf, offset)?;
        #[cfg(unix)]
        let n = file.read_at(buf, offset)?;
        if n == 0 {
            return Err(anyhow!("Unexpected EOF reading KV swap at offset {}", offset));
        }
        buf = &mut buf[n..];
        offset += n as u64;
    }
    Ok(())
}

impl Drop for KvSwapInner {
    fn drop(&mut self) {
        self.file.take();
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Per-MQA-layer 1M-capable KV & DSA Indexer Key store.
pub struct MqaLayerKv {
    ctx: Arc<CudaContext>,
    swap: Arc<KvSwapPool>,
    // Hot GPU Ring (16,384 tokens = 12.25 MB/layer, static pointers for CUDA Graphs while seq_len <= 16,384!)
    pub k_hot: DeviceBuf,     // (HOT_KV_TOKENS, 256) bf16
    pub v_hot_fp8: DeviceBuf, // (HOT_KV_TOKENS, 256) u8 (FP8 E4M3)
    pub v_hot_sc: DeviceBuf,  // (HOT_KV_TOKENS, 8)   u16 (FP16 per-32 scales)
    hot_slot_page: [i32; HOT_KV_PAGES],
    // Dynamic GPU DSA `k_idx` slab (INT4(g32), grows 16K -> 32K -> 64K -> 128K -> 256K -> 512K on demand!)
    pub k_idx_q4: DeviceBuf, // (k_idx_vram_cap, 64) u8 packed biased INT4(+8)
    pub k_idx_sc: DeviceBuf, // (k_idx_vram_cap, 4)  u16 FP16 per-32 group scales
    pub k_idx_vram_cap: usize,
    // Overflow `k_idx` in Host RAM for tokens >= 524,288 (512K..1M)
    pub k_idx_ram_q4: Vec<u8>,
    pub k_idx_ram_sc: Vec<u16>,
    // Lazy GPU-resident 16-token Coarse Block [k_min, k_max] Pre-Filter (allocated ONLY when >512K!)
    pub coarse_k_min_i8: Option<DeviceBuf>, // (coarse_vram_cap, 128) i8 (conservative floor)
    pub coarse_k_max_i8: Option<DeviceBuf>, // (coarse_vram_cap, 128) i8 (conservative ceil)
    pub coarse_k_sc: Option<DeviceBuf>,     // (coarse_vram_cap,) f32
    pub coarse_vram_cap: usize,
    pub coarse_num_blocks: usize,
    // Cold pages: SplitZip-BF16 K (<=256K) -> FP8(g32) K (>256K) -> INT4(g32) V (>384K RAM pressure) -> 544B/tok Swap (>550K)!
    archived: HashMap<usize, PageLoc>,
    ram_splitzip_order: Vec<usize>, // FIFO of RAM pages still in SplitZip-BF16 K
    ram_v_fp8_order: Vec<usize>,    // FIFO of RAM pages whose V is still FP8(g32) (demote to INT4 V before swapping!)
    ram_v_i4_order: Vec<usize>,     // FIFO of RAM pages already in FP8 K + INT4 V (spill to NVMe swap if RAM still full!)
    swap_tok_cache: LruCache<usize, [u8; SWAP_TOK_BYTES]>, // 32K-token (~17.8 MB max, lazy) hot swap token cache!
    // Reusable D2H page bounce buffers
    tmp_k_page: Vec<u16>,
    tmp_v_page: Vec<u8>,
    tmp_vsc_page: Vec<u16>,
    // Lazy Persistent Native FP8(g32) GPU Sparse-KV Delta Cache (10,240 slots = 5.57 MB/layer, 0 MB at <=16K!)
    pub arch_k_gpu: Option<DeviceBuf>,   // (SPARSE_GPU_CACHE_SLOTS, 256) fp8
    pub arch_ksc_gpu: Option<DeviceBuf>, // (SPARSE_GPU_CACHE_SLOTS, 8)   fp16
    pub arch_v_gpu: Option<DeviceBuf>,   // (SPARSE_GPU_CACHE_SLOTS, 256) fp8
    pub arch_vsc_gpu: Option<DeviceBuf>, // (SPARSE_GPU_CACHE_SLOTS, 8)   fp16
    arch_gpu_disabled: bool,
    arch_pos_to_slot: HashMap<usize, u16>,
    arch_slot_pos: Vec<i32>,
    arch_slot_gen: Vec<u64>,
    arch_slot_ref: Vec<u8>,
    arch_clock: usize,
    arch_cur_gen: u64,
}

impl MqaLayerKv {
    pub fn new(ctx: Arc<CudaContext>, swap: Arc<KvSwapPool>) -> Result<Self> {
        let k_hot = ctx.alloc(HOT_KV_TOKENS * KV_HEAD_DIM * 2)?;
        let v_hot_fp8 = ctx.alloc(HOT_KV_TOKENS * KV_HEAD_DIM)?;
        let v_hot_sc = ctx.alloc(HOT_KV_TOKENS * KV_V_GROUPS * 2)?;
        let k_idx_q4 = ctx.alloc(DSA_VRAM_INIT_TOKENS * DSA_IDX_Q4_BYTES)?;
        let k_idx_sc = ctx.alloc(DSA_VRAM_INIT_TOKENS * DSA_IDX_GROUPS * 2)?;
        Ok(Self {
            ctx,
            swap,
            k_hot,
            v_hot_fp8,
            v_hot_sc,
            hot_slot_page: [-1; HOT_KV_PAGES],
            k_idx_q4,
            k_idx_sc,
            k_idx_vram_cap: DSA_VRAM_INIT_TOKENS,
            k_idx_ram_q4: Vec::new(),
            k_idx_ram_sc: Vec::new(),
            coarse_k_min_i8: None,
            coarse_k_max_i8: None,
            coarse_k_sc: None,
            coarse_vram_cap: 0,
            coarse_num_blocks: 0,
            archived: HashMap::new(),
            ram_splitzip_order: Vec::new(),
            ram_v_fp8_order: Vec::new(),
            ram_v_i4_order: Vec::new(),
            swap_tok_cache: LruCache::new(NonZeroUsize::new(SWAP_TOK_CACHE_CAP).unwrap()),
            tmp_k_page: Vec::new(),
            tmp_v_page: Vec::new(),
            tmp_vsc_page: Vec::new(),
            arch_k_gpu: None,
            arch_ksc_gpu: None,
            arch_v_gpu: None,
            arch_vsc_gpu: None,
            arch_gpu_disabled: false,
            arch_pos_to_slot: HashMap::new(),
            arch_slot_pos: Vec::new(),
            arch_slot_gen: Vec::new(),
            arch_slot_ref: Vec::new(),
            arch_clock: 0,
            arch_cur_gen: 0,
        })
    }

    pub fn invalidate_sparse_gpu_cache(&mut self) {
        self.arch_pos_to_slot.clear();
        self.arch_slot_pos.fill(-1);
        self.arch_slot_gen.fill(0);
        self.arch_slot_ref.fill(0);
        self.arch_clock = 0;
    }

    fn ensure_sparse_gpu_cache(&mut self) -> bool {
        if self.arch_k_gpu.is_some() {
            return true;
        }
        if self.arch_gpu_disabled {
            return false;
        }
        let k_res = self.ctx.alloc(SPARSE_GPU_CACHE_SLOTS * KV_HEAD_DIM);
        let ks_res = self.ctx.alloc(SPARSE_GPU_CACHE_SLOTS * KV_V_GROUPS * 2);
        let v_res = self.ctx.alloc(SPARSE_GPU_CACHE_SLOTS * KV_HEAD_DIM);
        let s_res = self.ctx.alloc(SPARSE_GPU_CACHE_SLOTS * KV_V_GROUPS * 2);
        match (k_res, ks_res, v_res, s_res) {
            (Ok(kb), Ok(ksb), Ok(vb), Ok(sb)) => {
                self.arch_k_gpu = Some(kb);
                self.arch_ksc_gpu = Some(ksb);
                self.arch_v_gpu = Some(vb);
                self.arch_vsc_gpu = Some(sb);
                self.arch_pos_to_slot = HashMap::with_capacity(SPARSE_GPU_CACHE_SLOTS);
                self.arch_slot_pos = vec![-1i32; SPARSE_GPU_CACHE_SLOTS];
                self.arch_slot_gen = vec![0u64; SPARSE_GPU_CACHE_SLOTS];
                self.arch_slot_ref = vec![0u8; SPARSE_GPU_CACHE_SLOTS];
                self.arch_clock = 0;
                self.arch_cur_gen = 0;
                true
            }
            _ => {
                self.arch_gpu_disabled = true;
                false
            }
        }
    }

    pub fn reset(&mut self) {
        self.hot_slot_page = [-1; HOT_KV_PAGES];
        for (_, loc) in self.archived.drain() {
            if let PageLoc::Ram(p) = loc {
                self.swap.note_ram_free(p.byte_size());
            }
        }
        self.ram_splitzip_order.clear();
        self.ram_v_fp8_order.clear();
        self.ram_v_i4_order.clear();
        self.swap_tok_cache.clear();
        self.k_idx_ram_q4.clear();
        self.k_idx_ram_sc.clear();
        self.coarse_num_blocks = 0;
        self.invalidate_sparse_gpu_cache();
    }

    /// Rewind logical KV state to `target_len` (for prefix checkpoint restore!).
    pub fn rewind_to(&mut self, target_len: usize) -> Result<()> {
        let full_pages = target_len / KV_PAGE_TOKENS;
        let keep_pages = (target_len + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS;
        let to_drop: Vec<usize> = self
            .archived
            .keys()
            .copied()
            .filter(|&pid| pid >= keep_pages)
            .collect();
        for pid in to_drop {
            if let Some(PageLoc::Ram(p)) = self.archived.remove(&pid) {
                self.swap.note_ram_free(p.byte_size());
            }
        }
        self.ram_splitzip_order.retain(|&pid| pid < keep_pages);
        self.ram_v_fp8_order.retain(|&pid| pid < keep_pages);
        self.ram_v_i4_order.retain(|&pid| pid < keep_pages);
        self.swap_tok_cache.clear();
        self.invalidate_sparse_gpu_cache();
        let ram_keep = target_len.saturating_sub(DSA_VRAM_MAX_TOKENS);
        self.truncate_k_idx_ram(ram_keep)?;

        let hot_first_page = keep_pages.saturating_sub(HOT_KV_PAGES);
        for slot in 0..HOT_KV_PAGES {
            if self.hot_slot_page[slot] >= keep_pages as i32 {
                self.hot_slot_page[slot] = -1;
            }
        }
        for pid in hot_first_page..keep_pages {
            let slot = pid % HOT_KV_PAGES;
            if self.hot_slot_page[slot] != pid as i32 {
                let page_opt: Option<ArchivedKvPage> = match self.archived.get(&pid) {
                    Some(PageLoc::Ram(p)) => {
                        if self.tmp_k_page.len() < KV_PAGE_TOKENS * KV_HEAD_DIM {
                            self.tmp_k_page.resize(KV_PAGE_TOKENS * KV_HEAD_DIM, 0);
                            self.tmp_v_page.resize(KV_PAGE_TOKENS * KV_HEAD_DIM, 0);
                            self.tmp_vsc_page.resize(KV_PAGE_TOKENS * KV_V_GROUPS, 0);
                        }
                        p.k.decompress_full(&mut self.tmp_k_page);
                        p.v.unpack_full_to_fp8(&mut self.tmp_v_page, &mut self.tmp_vsc_page);
                        let k_off = slot * KV_PAGE_TOKENS * KV_HEAD_DIM * 2;
                        let v_off = slot * KV_PAGE_TOKENS * KV_HEAD_DIM;
                        let s_off = slot * KV_PAGE_TOKENS * KV_V_GROUPS * 2;
                        let k_bytes = unsafe {
                            std::slice::from_raw_parts(
                                self.tmp_k_page.as_ptr() as *const u8,
                                KV_PAGE_TOKENS * KV_HEAD_DIM * 2,
                            )
                        };
                        let s_bytes = unsafe {
                            std::slice::from_raw_parts(
                                self.tmp_vsc_page.as_ptr() as *const u8,
                                KV_PAGE_TOKENS * KV_V_GROUPS * 2,
                            )
                        };
                        self.k_hot.copy_from_host_at(k_off, k_bytes)?;
                        self.v_hot_fp8.copy_from_host_at(v_off, &self.tmp_v_page)?;
                        self.v_hot_sc.copy_from_host_at(s_off, s_bytes)?;
                        self.hot_slot_page[slot] = pid as i32;
                        None
                    }
                    Some(PageLoc::SwapFp8 { base_offset }) => {
                        let blob = self.swap.read_full_page(*base_offset)?;
                        Some(ArchivedKvPage::deserialize_fixed_fp8(&blob)?)
                    }
                    None => None,
                };
                if let Some(p) = page_opt {
                    if self.tmp_k_page.len() < KV_PAGE_TOKENS * KV_HEAD_DIM {
                        self.tmp_k_page.resize(KV_PAGE_TOKENS * KV_HEAD_DIM, 0);
                        self.tmp_v_page.resize(KV_PAGE_TOKENS * KV_HEAD_DIM, 0);
                        self.tmp_vsc_page.resize(KV_PAGE_TOKENS * KV_V_GROUPS, 0);
                    }
                    p.k.decompress_full(&mut self.tmp_k_page);
                    p.v.unpack_full_to_fp8(&mut self.tmp_v_page, &mut self.tmp_vsc_page);
                    let k_off = slot * KV_PAGE_TOKENS * KV_HEAD_DIM * 2;
                    let v_off = slot * KV_PAGE_TOKENS * KV_HEAD_DIM;
                    let s_off = slot * KV_PAGE_TOKENS * KV_V_GROUPS * 2;
                    let k_bytes = unsafe {
                        std::slice::from_raw_parts(
                            self.tmp_k_page.as_ptr() as *const u8,
                            KV_PAGE_TOKENS * KV_HEAD_DIM * 2,
                        )
                    };
                    let s_bytes = unsafe {
                        std::slice::from_raw_parts(
                            self.tmp_vsc_page.as_ptr() as *const u8,
                            KV_PAGE_TOKENS * KV_V_GROUPS * 2,
                        )
                    };
                    self.k_hot.copy_from_host_at(k_off, k_bytes)?;
                    self.v_hot_fp8.copy_from_host_at(v_off, &self.tmp_v_page)?;
                    self.v_hot_sc.copy_from_host_at(s_off, s_bytes)?;
                    self.hot_slot_page[slot] = pid as i32;
                }
            }
        }

        // Critical: if `target_len` lands mid-page (`full_pages < keep_pages`), its prefix is now safely
        // restored in `k_hot`, while its tail (`target_len % 256 .. 256`) will be overwritten on the next
        // prefill/decode! Drop any stale archived copy of `full_pages` so future hot-ring eviction archives
        // the freshly written page instead of keeping the stale pre-rewind archive entry.
        if full_pages < keep_pages {
            if let Some(PageLoc::Ram(p)) = self.archived.remove(&full_pages) {
                self.swap.note_ram_free(p.byte_size());
            }
            self.ram_splitzip_order.retain(|&pid| pid != full_pages);
            self.ram_v_fp8_order.retain(|&pid| pid != full_pages);
            self.ram_v_i4_order.retain(|&pid| pid != full_pages);
        }
        Ok(())
    }

    pub fn ensure_k_idx_vram(&mut self, needed_tokens: usize, st: CUstream) -> Result<bool> {
        let target = needed_tokens.min(DSA_VRAM_MAX_TOKENS);
        if target <= self.k_idx_vram_cap {
            return Ok(false);
        }
        let mut new_cap = self.k_idx_vram_cap;
        while new_cap < target && new_cap < DSA_VRAM_MAX_TOKENS {
            new_cap = (new_cap * 2).min(DSA_VRAM_MAX_TOKENS);
            if new_cap >= 524_288 {
                new_cap = DSA_VRAM_MAX_TOKENS;
            }
        }
        let new_q4 = self.ctx.alloc(new_cap * DSA_IDX_Q4_BYTES)?;
        let new_sc = self.ctx.alloc(new_cap * DSA_IDX_GROUPS * 2)?;
        new_q4.copy_dtod_async(0, self.k_idx_q4.ptr, self.k_idx_vram_cap * DSA_IDX_Q4_BYTES, st)?;
        new_sc.copy_dtod_async(0, self.k_idx_sc.ptr, self.k_idx_vram_cap * DSA_IDX_GROUPS * 2, st)?;
        self.ctx.sync_compute()?;
        self.k_idx_q4 = new_q4;
        self.k_idx_sc = new_sc;
        self.k_idx_vram_cap = new_cap;
        Ok(true)
    }

    /// Pre-grow GPU-resident `k_idx` (up to 512K) and coarse block boxes (`>512K`)
    /// BEFORE allocating temporary layer-major prefill buffers so mid-window KV growth
    /// can never collide with `d_streams_all` / `d_shared_all` and trigger `cuMemAlloc` OOM.
    pub fn reserve_vram_for_len(&mut self, needed_tokens: usize, st: CUstream) -> Result<()> {
        self.ensure_k_idx_vram(needed_tokens, st)?;
        if needed_tokens > DSA_VRAM_MAX_TOKENS {
            let needed_blocks =
                (needed_tokens - DSA_VRAM_MAX_TOKENS + DSA_COARSE_BLK - 1) / DSA_COARSE_BLK;
            self.ensure_coarse_vram(needed_blocks, st)?;
        }
        Ok(())
    }

    /// Progressive cold KV RAM demotion ladder:
    ///   1. SplitZip-BF16 K (~98.6 KB) -> FP8(g32) K (69.6 KB) above 256K or RAM pressure.
    ///   2. FP8(g32) V (69.6 KB) -> INT4(g32) V (36.9 KB) under RAM pressure -> 512K fits 100% in 1,800 MB RAM (0 MB swap!).
    ///   3. Only above ~550K spill oldest cold page to fixed-width 544 B/tok NVMe swap!
    fn insert_archived_page(&mut self, pid: usize, page: ArchivedKvPage, use_fp8_k_mode: bool) -> Result<()> {
        let bytes = page.byte_size();
        let is_sz = page.k.is_splitzip();
        let v_is_fp8 = page.v.is_fp8();
        self.archived.insert(pid, PageLoc::Ram(page));
        if is_sz {
            self.ram_splitzip_order.push(pid);
        } else {
            self.swap.note_fp8_k_page(1);
        }
        if v_is_fp8 {
            self.ram_v_fp8_order.push(pid);
        } else {
            self.ram_v_i4_order.push(pid);
        }

        // If >256K mode is active, progressively demote older SplitZip-BF16 K pages into compact FP8(g32) K!
        if use_fp8_k_mode {
            let mut demoted = 0usize;
            while demoted < 4 {
                let Some(&old_pid) = self.ram_splitzip_order.first() else { break; };
                self.ram_splitzip_order.remove(0);
                if let Some(PageLoc::Ram(p)) = self.archived.get_mut(&old_pid) {
                    let saved = p.demote_k_to_fp8();
                    if saved > 0 {
                        self.swap.note_ram_free(saved);
                        self.swap.note_fp8_k_page(1);
                    }
                    demoted += 1;
                }
            }
        }

        // Enforce RAM budget:
        //   Tier 1: Demote SplitZip-BF16 K -> FP8(g32) K (~29 KB/page saved)
        //   Tier 2: Demote FP8(g32) V -> INT4(g32) V (32 KB/page saved -> 512K fits 100% in RAM with 0 MB swap!)
        //   Tier 3: Spill oldest FP8-K + INT4-V page to fixed-width 544 B/tok NVMe swap!
        let over_budget = self.swap.note_ram_alloc(bytes);
        let budget = self.swap.inner.lock().unwrap().ram_budget_bytes;
        let (cur_used, _) = self.swap.stats();
        // Proactive watermark at 85% budget (~384K): smoothly demote oldest FP8 V -> INT4 V across all 8 layers
        // before any single layer hits 100% and spills to NVMe swap!
        if !over_budget && cur_used > (budget * 85) / 100 {
            for _ in 0..2 {
                let Some(&old_pid) = self.ram_v_fp8_order.first() else { break; };
                self.ram_v_fp8_order.remove(0);
                if let Some(PageLoc::Ram(p)) = self.archived.get_mut(&old_pid) {
                    let saved = p.demote_v_to_int4();
                    if saved > 0 {
                        self.swap.note_ram_free(saved);
                    }
                    self.ram_v_i4_order.push(old_pid);
                }
            }
        }
        if over_budget {
            let mut freed_enough = false;
            for _ in 0..6 {
                let Some(&old_pid) = self.ram_splitzip_order.first() else { break; };
                self.ram_splitzip_order.remove(0);
                if let Some(PageLoc::Ram(p)) = self.archived.get_mut(&old_pid) {
                    let saved = p.demote_k_to_fp8();
                    if saved > 0 {
                        self.swap.note_ram_free(saved);
                        self.swap.note_fp8_k_page(1);
                    }
                    let (used, _) = self.swap.stats();
                    if used <= budget {
                        freed_enough = true;
                        break;
                    }
                }
            }
            if !freed_enough {
                for _ in 0..6 {
                    let Some(&old_pid) = self.ram_v_fp8_order.first() else { break; };
                    self.ram_v_fp8_order.remove(0);
                    if let Some(PageLoc::Ram(p)) = self.archived.get_mut(&old_pid) {
                        let saved = p.demote_v_to_int4();
                        if saved > 0 {
                            self.swap.note_ram_free(saved);
                        }
                        self.ram_v_i4_order.push(old_pid);
                        let (used, _) = self.swap.stats();
                        if used <= budget {
                            freed_enough = true;
                            break;
                        }
                    }
                }
            }
            if !freed_enough {
                let ev_pid_opt = if !self.ram_v_i4_order.is_empty() {
                    Some(self.ram_v_i4_order.remove(0))
                } else if !self.ram_v_fp8_order.is_empty() {
                    Some(self.ram_v_fp8_order.remove(0))
                } else {
                    None
                };
                if let Some(ev_pid) = ev_pid_opt {
                    self.ram_splitzip_order.retain(|&p| p != ev_pid);
                    if let Some(PageLoc::Ram(ev_page)) = self.archived.remove(&ev_pid) {
                        let ev_bytes = ev_page.byte_size();
                        let blob = ev_page.serialize_fixed_fp8();
                        let off = self.swap.write_fixed_page(&blob)?;
                        self.archived.insert(ev_pid, PageLoc::SwapFp8 { base_offset: off });
                        self.swap.note_ram_free(ev_bytes);
                    }
                }
            }
        }
        Ok(())
    }

    pub fn prepare_hot_write(&mut self, start_pos: usize, count: usize) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let use_fp8_k = start_pos + count > self.swap.fp8_k_demote_tokens();
        let first_pid = start_pos / KV_PAGE_TOKENS;
        let last_pid = (start_pos + count - 1) / KV_PAGE_TOKENS;
        for pid in first_pid..=last_pid {
            let slot = pid % HOT_KV_PAGES;
            let cur_pid = self.hot_slot_page[slot];
            if cur_pid == pid as i32 {
                continue;
            }
            if cur_pid >= 0 && (cur_pid as usize) < pid && !self.archived.contains_key(&(cur_pid as usize)) {
                self.evict_hot_slot_to_archive(slot, cur_pid as usize, use_fp8_k)?;
            }
            self.hot_slot_page[slot] = pid as i32;
        }
        Ok(())
    }

    fn evict_hot_slot_to_archive(&mut self, slot: usize, old_pid: usize, use_fp8_k: bool) -> Result<()> {
        self.ctx.sync_compute()?;
        let k_len = KV_PAGE_TOKENS * KV_HEAD_DIM;
        let v_len = KV_PAGE_TOKENS * KV_HEAD_DIM;
        let s_len = KV_PAGE_TOKENS * KV_V_GROUPS;
        if self.tmp_k_page.len() < k_len {
            self.tmp_k_page.resize(k_len, 0);
            self.tmp_v_page.resize(v_len, 0);
            self.tmp_vsc_page.resize(s_len, 0);
        }

        let k_off = slot * k_len * 2;
        let v_off = slot * v_len;
        let s_off = slot * s_len * 2;
        unsafe {
            let k_slice = std::slice::from_raw_parts_mut(self.tmp_k_page.as_mut_ptr() as *mut u8, k_len * 2);
            let s_slice = std::slice::from_raw_parts_mut(self.tmp_vsc_page.as_mut_ptr() as *mut u8, s_len * 2);
            self.k_hot.copy_to_host_at(k_off, k_slice)?;
            self.v_hot_fp8.copy_to_host_at(v_off, &mut self.tmp_v_page)?;
            self.v_hot_sc.copy_to_host_at(s_off, s_slice)?;
        }

        let arch_k = if use_fp8_k {
            ArchivedK::Fp8(Fp8KPage::from_bf16(&self.tmp_k_page[..k_len]))
        } else {
            ArchivedK::SplitZip(SplitZipKPage::compress(&self.tmp_k_page[..k_len]))
        };
        let page = ArchivedKvPage {
            k: arch_k,
            v: ArchivedV::Fp8 {
                v_fp8: self.tmp_v_page[..v_len].to_vec(),
                v_sc: self.tmp_vsc_page[..s_len].to_vec(),
            },
        };
        self.insert_archived_page(old_pid, page, use_fp8_k)
    }

    #[inline]
    pub fn hot_slot_for_pos(&self, pos: usize) -> Option<usize> {
        let pid = pos / KV_PAGE_TOKENS;
        let slot = pid % HOT_KV_PAGES;
        if self.hot_slot_page[slot] == pid as i32 {
            Some(slot * KV_PAGE_TOKENS + (pos % KV_PAGE_TOKENS))
        } else {
            None
        }
    }

    /// Persistent Native FP8(g32) GPU Sparse-KV Delta Cache resolver (10,240 slots = 5.57 MB/layer):
    /// - Hot tokens (`>= 0`) stay in `k_hot / v_hot_fp8`.
    /// - Cold tokens ALREADY resident in `arch_*_gpu` map directly to `-(slot + 1)` with ZERO unpack & ZERO PCIe!
    /// - Only the `n_miss` newly entering unique cold tokens are copied/unpacked into native FP8 pinned staging buffers
    ///   (`out_k_pin[u8]`, `out_ksc_pin[u16]`, `out_v_pin[u8]`, `out_vsc_pin[u16]` -> 47% less OCuLink H2D!).
    pub fn resolve_with_gpu_delta_cache(
        &mut self,
        logical_indices: &[i32],
        mapped_out: &mut [i32],
        miss_slots_out: &mut [i32],
        out_k_pin: &mut [u8],
        out_ksc_pin: &mut [u16],
        out_v_pin: &mut [u8],
        out_vsc_pin: &mut [u16],
    ) -> Result<Option<usize>> {
        if !self.ensure_sparse_gpu_cache() {
            return Ok(None);
        }
        self.arch_cur_gen = self.arch_cur_gen.wrapping_add(1).max(1);
        let gen = self.arch_cur_gen;

        let mut miss_dedup: HashMap<usize, usize> = HashMap::with_capacity(2048);
        let mut miss_positions: Vec<usize> = Vec::with_capacity(2048);
        let mut miss_occ: Vec<(usize, usize)> = Vec::with_capacity(4096); // (out_i, m_idx)
        let mut n_pinned_hits = 0usize;

        // Phase 1: Classify hot, GPU-delta-cache hit, or unique miss
        for (i, &raw_pos) in logical_indices.iter().enumerate() {
            if raw_pos < 0 {
                mapped_out[i] = i32::MIN;
                continue;
            }
            let pos = raw_pos as usize;
            if let Some(hot_idx) = self.hot_slot_for_pos(pos) {
                mapped_out[i] = hot_idx as i32;
                continue;
            }
            if let Some(&sl_u16) = self.arch_pos_to_slot.get(&pos) {
                let sl = sl_u16 as usize;
                if self.arch_slot_gen[sl] != gen {
                    self.arch_slot_gen[sl] = gen;
                    n_pinned_hits += 1;
                }
                self.arch_slot_ref[sl] = 1;
                mapped_out[i] = -((sl as i32) + 1);
                continue;
            }
            let m_idx = if let Some(&existing) = miss_dedup.get(&pos) {
                existing
            } else {
                let idx = miss_positions.len();
                miss_positions.push(pos);
                miss_dedup.insert(pos, idx);
                idx
            };
            miss_occ.push((i, m_idx));
        }

        let n_miss = miss_positions.len();
        if n_pinned_hits + n_miss > SPARSE_GPU_CACHE_SLOTS || n_miss > miss_slots_out.len() {
            return Ok(None);
        }
        if n_miss == 0 {
            return Ok(Some(0));
        }

        // Phase 2: Assign CLOCK-LRU slots (never evicting any slot with `arch_slot_gen == gen`!)
        let mut ram_jobs: Vec<(usize, usize, usize)> = Vec::with_capacity(n_miss);
        let mut swap_miss_jobs: Vec<(usize, usize, u64)> = Vec::new();
        for (m_idx, &pos) in miss_positions.iter().enumerate() {
            let sl = loop {
                let cand = self.arch_clock;
                self.arch_clock = (cand + 1) % SPARSE_GPU_CACHE_SLOTS;
                if self.arch_slot_pos[cand] < 0 {
                    break cand;
                }
                if self.arch_slot_gen[cand] == gen {
                    continue;
                }
                if self.arch_slot_ref[cand] != 0 {
                    self.arch_slot_ref[cand] = 0;
                    continue;
                }
                let old_pos = self.arch_slot_pos[cand] as usize;
                self.arch_pos_to_slot.remove(&old_pos);
                break cand;
            };
            self.arch_slot_pos[sl] = pos as i32;
            self.arch_slot_gen[sl] = gen;
            self.arch_slot_ref[sl] = 1;
            self.arch_pos_to_slot.insert(pos, sl as u16);
            miss_slots_out[m_idx] = sl as i32;

            let pid = pos / KV_PAGE_TOKENS;
            let tok_in_p = pos % KV_PAGE_TOKENS;
            match self.archived.get(&pid) {
                Some(PageLoc::Ram(_)) => {
                    ram_jobs.push((m_idx, pid, tok_in_p));
                }
                Some(PageLoc::SwapFp8 { base_offset }) => {
                    if let Some(rec) = self.swap_tok_cache.get(&pos) {
                        unpack_swap_tok_544_native_fp8(
                            rec,
                            &mut out_k_pin[m_idx * KV_HEAD_DIM..(m_idx + 1) * KV_HEAD_DIM],
                            &mut out_ksc_pin[m_idx * KV_V_GROUPS..(m_idx + 1) * KV_V_GROUPS],
                            &mut out_v_pin[m_idx * KV_HEAD_DIM..(m_idx + 1) * KV_HEAD_DIM],
                            &mut out_vsc_pin[m_idx * KV_V_GROUPS..(m_idx + 1) * KV_V_GROUPS],
                        );
                    } else {
                        let off = *base_offset + (tok_in_p as u64) * (SWAP_TOK_BYTES as u64);
                        swap_miss_jobs.push((m_idx, pos, off));
                    }
                }
                None => {
                    return Err(anyhow!("KV page {} (pos {}) missing from hot & archive", pid, pos));
                }
            }
        }

        for &(out_i, m_idx) in &miss_occ {
            mapped_out[out_i] = -(miss_slots_out[m_idx] + 1);
        }

        // Phase 3: Parallel RAM copy/unpack for ONLY the `n_miss` newly entering tokens!
        let k_ptr_raw = out_k_pin.as_mut_ptr() as usize;
        let ksc_ptr_raw = out_ksc_pin.as_mut_ptr() as usize;
        let v_ptr_raw = out_v_pin.as_mut_ptr() as usize;
        let s_ptr_raw = out_vsc_pin.as_mut_ptr() as usize;
        let archived_ref = &self.archived;
        if ram_jobs.len() >= 128 {
            ram_jobs.par_iter().for_each(|&(m_idx, pid, tok_in_p)| {
                if let Some(PageLoc::Ram(page)) = archived_ref.get(&pid) {
                    unsafe {
                        let k_dst = std::slice::from_raw_parts_mut(
                            (k_ptr_raw as *mut u8).add(m_idx * KV_HEAD_DIM),
                            KV_HEAD_DIM,
                        );
                        let ks_dst = std::slice::from_raw_parts_mut(
                            (ksc_ptr_raw as *mut u16).add(m_idx * KV_V_GROUPS),
                            KV_V_GROUPS,
                        );
                        let v_dst = std::slice::from_raw_parts_mut(
                            (v_ptr_raw as *mut u8).add(m_idx * KV_HEAD_DIM),
                            KV_HEAD_DIM,
                        );
                        let s_dst = std::slice::from_raw_parts_mut(
                            (s_ptr_raw as *mut u16).add(m_idx * KV_V_GROUPS),
                            KV_V_GROUPS,
                        );
                        page.k.unpack_token_to_fp8(tok_in_p, k_dst, ks_dst);
                        page.v.unpack_token_to_fp8(tok_in_p, v_dst, s_dst);
                    }
                }
            });
        } else {
            for &(m_idx, pid, tok_in_p) in &ram_jobs {
                if let Some(PageLoc::Ram(page)) = archived_ref.get(&pid) {
                    page.k.unpack_token_to_fp8(
                        tok_in_p,
                        &mut out_k_pin[m_idx * KV_HEAD_DIM..(m_idx + 1) * KV_HEAD_DIM],
                        &mut out_ksc_pin[m_idx * KV_V_GROUPS..(m_idx + 1) * KV_V_GROUPS],
                    );
                    page.v.unpack_token_to_fp8(
                        tok_in_p,
                        &mut out_v_pin[m_idx * KV_HEAD_DIM..(m_idx + 1) * KV_HEAD_DIM],
                        &mut out_vsc_pin[m_idx * KV_V_GROUPS..(m_idx + 1) * KV_V_GROUPS],
                    );
                }
            }
        }

        // Phase 4: True QD=12 parallel 544-byte `seek_read` for ONLY the swap misses!
        if !swap_miss_jobs.is_empty() {
            let handles = self
                .swap
                .get_read_handles()
                .ok_or_else(|| anyhow!("NVMe swap file missing for cold KV fetch"))?;
            swap_miss_jobs.sort_unstable_by_key(|j| j.2);
            let mut spans: Vec<(u64, usize, Vec<(usize, usize, usize)>)> = Vec::with_capacity(swap_miss_jobs.len());
            for (m_idx, pos, off) in swap_miss_jobs {
                let can_merge = if let Some((s_off, s_len, _)) = spans.last() {
                    let end = off + SWAP_TOK_BYTES as u64;
                    end >= *s_off && (end - *s_off) <= 4096 && (*s_len <= 4096)
                } else {
                    false
                };
                if can_merge {
                    let last = spans.last_mut().unwrap();
                    let rel = (off - last.0) as usize;
                    let new_len = rel + SWAP_TOK_BYTES;
                    if new_len > last.1 {
                        last.1 = new_len;
                    }
                    last.2.push((m_idx, pos, rel));
                } else {
                    spans.push((off, SWAP_TOK_BYTES, vec![(m_idx, pos, 0)]));
                }
            }
            let fetched: Result<Vec<Vec<(usize, [u8; SWAP_TOK_BYTES])>>> = spans
                .par_iter()
                .map(|(base_off, span_len, items)| {
                    let hi = rayon::current_thread_index().unwrap_or(0) % handles.len();
                    let mut buf = [0u8; 4096];
                    {
                        let f = handles[hi].lock().unwrap();
                        read_exact_at(&f, &mut buf[..*span_len], *base_off)?;
                    }
                    let mut out = Vec::with_capacity(items.len());
                    for &(m_idx, pos, rel) in items {
                        let mut rec = [0u8; SWAP_TOK_BYTES];
                        rec.copy_from_slice(&buf[rel..rel + SWAP_TOK_BYTES]);
                        unsafe {
                            let k_dst = std::slice::from_raw_parts_mut(
                                (k_ptr_raw as *mut u8).add(m_idx * KV_HEAD_DIM),
                                KV_HEAD_DIM,
                            );
                            let ks_dst = std::slice::from_raw_parts_mut(
                                (ksc_ptr_raw as *mut u16).add(m_idx * KV_V_GROUPS),
                                KV_V_GROUPS,
                            );
                            let v_dst = std::slice::from_raw_parts_mut(
                                (v_ptr_raw as *mut u8).add(m_idx * KV_HEAD_DIM),
                                KV_HEAD_DIM,
                            );
                            let s_dst = std::slice::from_raw_parts_mut(
                                (s_ptr_raw as *mut u16).add(m_idx * KV_V_GROUPS),
                                KV_V_GROUPS,
                            );
                            unpack_swap_tok_544_native_fp8(&rec, k_dst, ks_dst, v_dst, s_dst);
                        }
                        out.push((pos, rec));
                    }
                    Ok(out)
                })
                .collect();
            for chunk in fetched? {
                for (pos, rec) in chunk {
                    self.swap_tok_cache.put(pos, rec);
                }
            }
        }

        Ok(Some(n_miss))
    }

    /// Parallel O(1) resolution + unpack directly into pre-allocated native FP8(g32) CUDA pinned buffers!
    pub fn resolve_and_unpack_into_pinned(
        &mut self,
        logical_indices: &[i32],
        mapped_out: &mut [i32],
        out_k_pin: &mut [u8],
        out_ksc_pin: &mut [u16],
        out_v_pin: &mut [u8],
        out_vsc_pin: &mut [u16],
    ) -> Result<usize> {
        let mut arch_dedup: HashMap<usize, usize> = HashMap::with_capacity(2560);
        let mut ram_jobs: Vec<(usize, usize, usize)> = Vec::with_capacity(2048);
        let mut swap_miss_jobs: Vec<(usize, usize, u64)> = Vec::new();
        let mut n_arch = 0usize;

        for (i, &raw_pos) in logical_indices.iter().enumerate() {
            if raw_pos < 0 {
                mapped_out[i] = i32::MIN;
                continue;
            }
            let pos = raw_pos as usize;
            if let Some(hot_idx) = self.hot_slot_for_pos(pos) {
                mapped_out[i] = hot_idx as i32;
                continue;
            }
            if let Some(&a_idx) = arch_dedup.get(&pos) {
                mapped_out[i] = -((a_idx as i32) + 1);
                continue;
            }
            let a_idx = n_arch;
            n_arch += 1;
            arch_dedup.insert(pos, a_idx);
            mapped_out[i] = -((a_idx as i32) + 1);

            let pid = pos / KV_PAGE_TOKENS;
            let tok_in_p = pos % KV_PAGE_TOKENS;
            match self.archived.get(&pid) {
                Some(PageLoc::Ram(_)) => {
                    ram_jobs.push((a_idx, pid, tok_in_p));
                }
                Some(PageLoc::SwapFp8 { base_offset }) => {
                    if let Some(rec) = self.swap_tok_cache.get(&pos) {
                        unpack_swap_tok_544_native_fp8(
                            rec,
                            &mut out_k_pin[a_idx * KV_HEAD_DIM..(a_idx + 1) * KV_HEAD_DIM],
                            &mut out_ksc_pin[a_idx * KV_V_GROUPS..(a_idx + 1) * KV_V_GROUPS],
                            &mut out_v_pin[a_idx * KV_HEAD_DIM..(a_idx + 1) * KV_HEAD_DIM],
                            &mut out_vsc_pin[a_idx * KV_V_GROUPS..(a_idx + 1) * KV_V_GROUPS],
                        );
                    } else {
                        let off = *base_offset + (tok_in_p as u64) * (SWAP_TOK_BYTES as u64);
                        swap_miss_jobs.push((a_idx, pos, off));
                    }
                }
                None => {
                    return Err(anyhow!("KV page {} (pos {}) missing from hot & archive", pid, pos));
                }
            }
        }

        let k_ptr_raw = out_k_pin.as_mut_ptr() as usize;
        let ksc_ptr_raw = out_ksc_pin.as_mut_ptr() as usize;
        let v_ptr_raw = out_v_pin.as_mut_ptr() as usize;
        let s_ptr_raw = out_vsc_pin.as_mut_ptr() as usize;
        let archived_ref = &self.archived;
        if ram_jobs.len() >= 128 {
            ram_jobs.par_iter().for_each(|&(a_idx, pid, tok_in_p)| {
                if let Some(PageLoc::Ram(page)) = archived_ref.get(&pid) {
                    unsafe {
                        let k_dst = std::slice::from_raw_parts_mut(
                            (k_ptr_raw as *mut u8).add(a_idx * KV_HEAD_DIM),
                            KV_HEAD_DIM,
                        );
                        let ks_dst = std::slice::from_raw_parts_mut(
                            (ksc_ptr_raw as *mut u16).add(a_idx * KV_V_GROUPS),
                            KV_V_GROUPS,
                        );
                        let v_dst = std::slice::from_raw_parts_mut(
                            (v_ptr_raw as *mut u8).add(a_idx * KV_HEAD_DIM),
                            KV_HEAD_DIM,
                        );
                        let s_dst = std::slice::from_raw_parts_mut(
                            (s_ptr_raw as *mut u16).add(a_idx * KV_V_GROUPS),
                            KV_V_GROUPS,
                        );
                        page.k.unpack_token_to_fp8(tok_in_p, k_dst, ks_dst);
                        page.v.unpack_token_to_fp8(tok_in_p, v_dst, s_dst);
                    }
                }
            });
        } else {
            for &(a_idx, pid, tok_in_p) in &ram_jobs {
                if let Some(PageLoc::Ram(page)) = archived_ref.get(&pid) {
                    page.k.unpack_token_to_fp8(
                        tok_in_p,
                        &mut out_k_pin[a_idx * KV_HEAD_DIM..(a_idx + 1) * KV_HEAD_DIM],
                        &mut out_ksc_pin[a_idx * KV_V_GROUPS..(a_idx + 1) * KV_V_GROUPS],
                    );
                    page.v.unpack_token_to_fp8(
                        tok_in_p,
                        &mut out_v_pin[a_idx * KV_HEAD_DIM..(a_idx + 1) * KV_HEAD_DIM],
                        &mut out_vsc_pin[a_idx * KV_V_GROUPS..(a_idx + 1) * KV_V_GROUPS],
                    );
                }
            }
        }

        if !swap_miss_jobs.is_empty() {
            let handles = self
                .swap
                .get_read_handles()
                .ok_or_else(|| anyhow!("KV swap file missing during parallel read"))?;
            swap_miss_jobs.sort_unstable_by_key(|x| x.2);
            let mut spans: Vec<(u64, usize, Vec<(usize, usize, usize)>)> = Vec::with_capacity(swap_miss_jobs.len());
            for (a_idx, pos, off) in swap_miss_jobs {
                let can_merge = if let Some((s_off, s_len, _)) = spans.last() {
                    let end = off + SWAP_TOK_BYTES as u64;
                    end >= *s_off && (end - *s_off) <= 4096 && (*s_len <= 4096)
                } else {
                    false
                };
                if can_merge {
                    let last = spans.last_mut().unwrap();
                    let rel = (off - last.0) as usize;
                    let new_len = rel + SWAP_TOK_BYTES;
                    if new_len > last.1 {
                        last.1 = new_len;
                    }
                    last.2.push((a_idx, pos, rel));
                } else {
                    spans.push((off, SWAP_TOK_BYTES, vec![(a_idx, pos, 0)]));
                }
            }

            let fetched: Result<Vec<Vec<(usize, [u8; SWAP_TOK_BYTES])>>> = spans
                .par_iter()
                .map(|(base_off, span_len, items)| {
                    let hi = rayon::current_thread_index().unwrap_or(0) % handles.len();
                    let mut buf = [0u8; 4096];
                    {
                        let f = handles[hi].lock().unwrap();
                        read_exact_at(&f, &mut buf[..*span_len], *base_off)?;
                    }
                    let mut out = Vec::with_capacity(items.len());
                    for &(a_idx, pos, rel) in items {
                        let mut rec = [0u8; SWAP_TOK_BYTES];
                        rec.copy_from_slice(&buf[rel..rel + SWAP_TOK_BYTES]);
                        unsafe {
                            let k_dst = std::slice::from_raw_parts_mut(
                                (k_ptr_raw as *mut u8).add(a_idx * KV_HEAD_DIM),
                                KV_HEAD_DIM,
                            );
                            let ks_dst = std::slice::from_raw_parts_mut(
                                (ksc_ptr_raw as *mut u16).add(a_idx * KV_V_GROUPS),
                                KV_V_GROUPS,
                            );
                            let v_dst = std::slice::from_raw_parts_mut(
                                (v_ptr_raw as *mut u8).add(a_idx * KV_HEAD_DIM),
                                KV_HEAD_DIM,
                            );
                            let s_dst = std::slice::from_raw_parts_mut(
                                (s_ptr_raw as *mut u16).add(a_idx * KV_V_GROUPS),
                                KV_V_GROUPS,
                            );
                            unpack_swap_tok_544_native_fp8(&rec, k_dst, ks_dst, v_dst, s_dst);
                        }
                        out.push((pos, rec));
                    }
                    Ok(out)
                })
                .collect();
            for chunk in fetched? {
                for (pos, rec) in chunk {
                    self.swap_tok_cache.put(pos, rec);
                }
            }
        }

        Ok(n_arch)
    }

    fn ensure_coarse_vram(&mut self, needed_blocks: usize, st: CUstream) -> Result<()> {
        if needed_blocks <= self.coarse_vram_cap {
            return Ok(());
        }
        let max_blks = (1_048_576usize.saturating_sub(DSA_VRAM_MAX_TOKENS) + DSA_COARSE_BLK - 1) / DSA_COARSE_BLK;
        let mut new_cap = if self.coarse_vram_cap == 0 { 4096 } else { self.coarse_vram_cap };
        while new_cap < needed_blocks && new_cap < max_blks {
            new_cap = (new_cap * 2).min(max_blks);
        }
        new_cap = new_cap.max(needed_blocks);
        let new_min = self.ctx.alloc(new_cap * DSA_IDX_DIM)?;
        let new_max = self.ctx.alloc(new_cap * DSA_IDX_DIM)?;
        let new_sc = self.ctx.alloc(new_cap * 4)?;
        if self.coarse_vram_cap > 0 {
            if let (Some(old_min), Some(old_max), Some(old_sc)) = (
                self.coarse_k_min_i8.as_ref(),
                self.coarse_k_max_i8.as_ref(),
                self.coarse_k_sc.as_ref(),
            ) {
                new_min.copy_dtod_async(0, old_min.ptr, self.coarse_vram_cap * DSA_IDX_DIM, st)?;
                new_max.copy_dtod_async(0, old_max.ptr, self.coarse_vram_cap * DSA_IDX_DIM, st)?;
                new_sc.copy_dtod_async(0, old_sc.ptr, self.coarse_vram_cap * 4, st)?;
                self.ctx.sync_compute()?;
            }
        }
        self.coarse_k_min_i8 = Some(new_min);
        self.coarse_k_max_i8 = Some(new_max);
        self.coarse_k_sc = Some(new_sc);
        self.coarse_vram_cap = new_cap;
        Ok(())
    }

    /// Compute conservative INT8 `[k_min, k_max]` box (`floor` for min, `ceil` for max -> guaranteed exact upper bound!)
    /// for a single 16-token coarse block `b` from `k_idx_ram_q4/sc` (INT4(g32)).
    fn compute_coarse_block_box(
        ram_q4: &[u8],
        ram_sc: &[u16],
        b: usize,
        out_min: &mut [i8],
        out_max: &mut [i8],
    ) -> f32 {
        let total_toks = ram_sc.len() / DSA_IDX_GROUPS;
        let t0 = b * DSA_COARSE_BLK;
        let t1 = ((b + 1) * DSA_COARSE_BLK).min(total_toks);
        if t0 >= t1 {
            out_min.fill(0);
            out_max.fill(0);
            return 1e-6f32;
        }
        let mut mn = [f32::INFINITY; DSA_IDX_DIM];
        let mut mx = [f32::NEG_INFINITY; DSA_IDX_DIM];
        for t in t0..t1 {
            let row = &ram_q4[t * DSA_IDX_Q4_BYTES..(t + 1) * DSA_IDX_Q4_BYTES];
            let scs = &ram_sc[t * DSA_IDX_GROUPS..(t + 1) * DSA_IDX_GROUPS];
            for g in 0..DSA_IDX_GROUPS {
                let sc = half::f16::from_bits(scs[g]).to_f32();
                let b0 = g * 16;
                let d0 = g * 32;
                for p in 0..16 {
                    let byte = row[b0 + p];
                    let v0 = ((byte & 0x0F) as i32 - 8) as f32 * sc;
                    let v1 = ((byte >> 4) as i32 - 8) as f32 * sc;
                    let i0 = d0 + p * 2;
                    let i1 = i0 + 1;
                    if v0 < mn[i0] { mn[i0] = v0; }
                    if v0 > mx[i0] { mx[i0] = v0; }
                    if v1 < mn[i1] { mn[i1] = v1; }
                    if v1 > mx[i1] { mx[i1] = v1; }
                }
            }
        }
        let mut amax = 0.0f32;
        for d in 0..DSA_IDX_DIM {
            amax = amax.max(mn[d].abs()).max(mx[d].abs());
        }
        let blk_sc = (amax * (1.0f32 / 127.0f32)).max(1e-6f32);
        let inv_sc = 1.0f32 / blk_sc;
        for d in 0..DSA_IDX_DIM {
            out_min[d] = (mn[d] * inv_sc).floor().clamp(-127.0, 127.0) as i8;
            out_max[d] = (mx[d] * inv_sc).ceil().clamp(-127.0, 127.0) as i8;
        }
        blk_sc
    }

    fn upload_coarse_blocks(&mut self, b0: usize, b1_excl: usize, st: CUstream) -> Result<()> {
        if b0 >= b1_excl {
            return Ok(());
        }
        self.ensure_coarse_vram(b1_excl, st)?;
        let n_b = b1_excl - b0;
        let mut h_min = vec![0i8; n_b * DSA_IDX_DIM];
        let mut h_max = vec![0i8; n_b * DSA_IDX_DIM];
        let mut h_sc = vec![0.0f32; n_b];

        let ram_q4 = &self.k_idx_ram_q4;
        let ram_sc = &self.k_idx_ram_sc;
        if n_b >= 16 {
            let min_ptr = h_min.as_mut_ptr() as usize;
            let max_ptr = h_max.as_mut_ptr() as usize;
            h_sc.par_iter_mut().enumerate().for_each(|(i, sc_out)| {
                let b = b0 + i;
                unsafe {
                    let mn_sl = std::slice::from_raw_parts_mut((min_ptr as *mut i8).add(i * DSA_IDX_DIM), DSA_IDX_DIM);
                    let mx_sl = std::slice::from_raw_parts_mut((max_ptr as *mut i8).add(i * DSA_IDX_DIM), DSA_IDX_DIM);
                    *sc_out = Self::compute_coarse_block_box(ram_q4, ram_sc, b, mn_sl, mx_sl);
                }
            });
        } else {
            for i in 0..n_b {
                let b = b0 + i;
                h_sc[i] = Self::compute_coarse_block_box(
                    ram_q4,
                    ram_sc,
                    b,
                    &mut h_min[i * DSA_IDX_DIM..(i + 1) * DSA_IDX_DIM],
                    &mut h_max[i * DSA_IDX_DIM..(i + 1) * DSA_IDX_DIM],
                );
            }
        }

        let d_min = self.coarse_k_min_i8.as_ref().unwrap();
        let d_max = self.coarse_k_max_i8.as_ref().unwrap();
        let d_sc = self.coarse_k_sc.as_ref().unwrap();
        unsafe {
            let mn_b = std::slice::from_raw_parts(h_min.as_ptr() as *const u8, h_min.len());
            let mx_b = std::slice::from_raw_parts(h_max.as_ptr() as *const u8, h_max.len());
            let sc_b = std::slice::from_raw_parts(h_sc.as_ptr() as *const u8, h_sc.len() * 4);
            d_min.copy_from_host_at(b0 * DSA_IDX_DIM, mn_b)?;
            d_max.copy_from_host_at(b0 * DSA_IDX_DIM, mx_b)?;
            d_sc.copy_from_host_at(b0 * 4, sc_b)?;
        }
        let total_toks = self.k_idx_ram_sc.len() / DSA_IDX_GROUPS;
        self.coarse_num_blocks = (total_toks + DSA_COARSE_BLK - 1) / DSA_COARSE_BLK;
        Ok(())
    }

    pub fn store_k_idx_ram(&mut self, start_pos: usize, q4: &[u8], sc: &[u16], st: CUstream) -> Result<()> {
        if start_pos < DSA_VRAM_MAX_TOKENS {
            return Ok(());
        }
        let ram_start = start_pos - DSA_VRAM_MAX_TOKENS;
        let cnt = sc.len() / DSA_IDX_GROUPS;
        if cnt == 0 {
            return Ok(());
        }
        let need = ram_start + cnt;
        if self.k_idx_ram_sc.len() < need * DSA_IDX_GROUPS {
            self.k_idx_ram_q4.resize(need * DSA_IDX_Q4_BYTES, 0);
            self.k_idx_ram_sc.resize(need * DSA_IDX_GROUPS, 0);
        }
        self.k_idx_ram_q4[ram_start * DSA_IDX_Q4_BYTES..(ram_start + cnt) * DSA_IDX_Q4_BYTES].copy_from_slice(q4);
        self.k_idx_ram_sc[ram_start * DSA_IDX_GROUPS..(ram_start + cnt) * DSA_IDX_GROUPS].copy_from_slice(sc);

        let b0 = ram_start / DSA_COARSE_BLK;
        let b1_excl = (ram_start + cnt + DSA_COARSE_BLK - 1) / DSA_COARSE_BLK;
        self.upload_coarse_blocks(b0, b1_excl, st)
    }

    pub fn truncate_k_idx_ram(&mut self, ram_keep: usize) -> Result<()> {
        self.k_idx_ram_q4.truncate(ram_keep * DSA_IDX_Q4_BYTES);
        self.k_idx_ram_sc.truncate(ram_keep * DSA_IDX_GROUPS);
        self.coarse_num_blocks = (ram_keep + DSA_COARSE_BLK - 1) / DSA_COARSE_BLK;
        if ram_keep > 0 && (ram_keep % DSA_COARSE_BLK) != 0 && self.coarse_k_min_i8.is_some() {
            let last_b = self.coarse_num_blocks - 1;
            let st = self.ctx.compute_stream;
            self.upload_coarse_blocks(last_b, last_b + 1, st)?;
        }
        Ok(())
    }

    /// Gather selected 16-token INT4(g32) coarse blocks in parallel across Rayon directly into CUDA pinned staging memory!
    pub fn pack_coarse_blocks_into_pinned(
        &self,
        sel_blocks: &[i32],
        ram_total: usize,
        out_q4_pin: &mut [u8],
        out_sc_pin: &mut [u16],
    ) -> usize {
        let n_sel = sel_blocks.len();
        let n_cand = n_sel * DSA_COARSE_BLK;
        let ram_q4 = &self.k_idx_ram_q4;
        let ram_sc = &self.k_idx_ram_sc;
        let q4_ptr = out_q4_pin.as_mut_ptr() as usize;
        let sc_ptr = out_sc_pin.as_mut_ptr() as usize;
        let blk_q4_bytes = DSA_COARSE_BLK * DSA_IDX_Q4_BYTES;
        let blk_sc_elems = DSA_COARSE_BLK * DSA_IDX_GROUPS;

        let copy_one = |bi: usize, blk_id: i32| {
            let b = blk_id as usize;
            let src_t0 = b * DSA_COARSE_BLK;
            let valid = ram_total.saturating_sub(src_t0).min(DSA_COARSE_BLK);
            unsafe {
                let dst_f = std::slice::from_raw_parts_mut((q4_ptr as *mut u8).add(bi * blk_q4_bytes), blk_q4_bytes);
                let dst_s = std::slice::from_raw_parts_mut((sc_ptr as *mut u16).add(bi * blk_sc_elems), blk_sc_elems);
                if valid == DSA_COARSE_BLK {
                    dst_f.copy_from_slice(&ram_q4[src_t0 * DSA_IDX_Q4_BYTES..(src_t0 + DSA_COARSE_BLK) * DSA_IDX_Q4_BYTES]);
                    dst_s.copy_from_slice(&ram_sc[src_t0 * DSA_IDX_GROUPS..(src_t0 + DSA_COARSE_BLK) * DSA_IDX_GROUPS]);
                } else {
                    if valid > 0 {
                        dst_f[..valid * DSA_IDX_Q4_BYTES]
                            .copy_from_slice(&ram_q4[src_t0 * DSA_IDX_Q4_BYTES..(src_t0 + valid) * DSA_IDX_Q4_BYTES]);
                        dst_s[..valid * DSA_IDX_GROUPS]
                            .copy_from_slice(&ram_sc[src_t0 * DSA_IDX_GROUPS..(src_t0 + valid) * DSA_IDX_GROUPS]);
                    }
                    dst_f[valid * DSA_IDX_Q4_BYTES..].fill(0x88); // neutral 0 in biased INT4(+8)
                    dst_s[valid * DSA_IDX_GROUPS..].fill(0);
                }
            }
        };

        if n_sel >= 64 {
            sel_blocks.par_iter().enumerate().for_each(|(bi, &blk_id)| copy_one(bi, blk_id));
        } else {
            for (bi, &blk_id) in sel_blocks.iter().enumerate() {
                copy_one(bi, blk_id);
            }
        }
        n_cand
    }

    pub fn capture_seed_pages(&mut self, seed_pages: usize) -> Result<SeedKvPages> {
        self.ctx.sync_compute()?;
        let n_tok = seed_pages * KV_PAGE_TOKENS;
        let mut raw_k = vec![0u16; n_tok * KV_HEAD_DIM];
        let mut raw_v = vec![0u8; n_tok * KV_HEAD_DIM];
        let mut raw_vsc = vec![0u16; n_tok * KV_V_GROUPS];
        let mut raw_kidx = vec![0u8; n_tok * DSA_IDX_Q4_BYTES];
        let mut raw_kidx_sc = vec![0u16; n_tok * DSA_IDX_GROUPS];

        unsafe {
            let kb = std::slice::from_raw_parts_mut(raw_k.as_mut_ptr() as *mut u8, raw_k.len() * 2);
            let sb = std::slice::from_raw_parts_mut(raw_vsc.as_mut_ptr() as *mut u8, raw_vsc.len() * 2);
            let ksb = std::slice::from_raw_parts_mut(raw_kidx_sc.as_mut_ptr() as *mut u8, raw_kidx_sc.len() * 2);
            self.k_hot.copy_to_host_at(0, kb)?;
            self.v_hot_fp8.copy_to_host_at(0, &mut raw_v)?;
            self.v_hot_sc.copy_to_host_at(0, sb)?;
            self.k_idx_q4.copy_to_host_at(0, &mut raw_kidx)?;
            self.k_idx_sc.copy_to_host_at(0, ksb)?;
        }

        let mut sz_pages = Vec::with_capacity(seed_pages);
        let mut fp8_pages = Vec::with_capacity(seed_pages);
        let mut comp_k_bytes = 0usize;
        for p in 0..seed_pages {
            let k_sl = &raw_k[p * KV_PAGE_TOKENS * KV_HEAD_DIM..(p + 1) * KV_PAGE_TOKENS * KV_HEAD_DIM];
            let v_sl = &raw_v[p * KV_PAGE_TOKENS * KV_HEAD_DIM..(p + 1) * KV_PAGE_TOKENS * KV_HEAD_DIM];
            let s_sl = &raw_vsc[p * KV_PAGE_TOKENS * KV_V_GROUPS..(p + 1) * KV_PAGE_TOKENS * KV_V_GROUPS];
            let k_sz = SplitZipKPage::compress(k_sl);
            let k_fp = Fp8KPage::from_bf16(k_sl);
            comp_k_bytes += k_sz.byte_size();
            sz_pages.push(ArchivedKvPage {
                k: ArchivedK::SplitZip(k_sz),
                v: ArchivedV::Fp8 {
                    v_fp8: v_sl.to_vec(),
                    v_sc: s_sl.to_vec(),
                },
            });
            fp8_pages.push(ArchivedKvPage {
                k: ArchivedK::Fp8(k_fp),
                v: ArchivedV::Fp8 {
                    v_fp8: v_sl.to_vec(),
                    v_sc: s_sl.to_vec(),
                },
            });
        }
        let raw_k_bytes = n_tok * KV_HEAD_DIM * 2;
        Ok(SeedKvPages {
            sz_pages,
            fp8_pages,
            raw_k,
            raw_v,
            raw_vsc,
            raw_kidx,
            raw_kidx_sc,
            raw_k_bytes,
            comp_k_bytes,
        })
    }

    pub fn extend_to_with_seed(
        &mut self,
        seed: &SeedKvPages,
        cur_len: usize,
        target_len: usize,
        st: CUstream,
    ) -> Result<bool> {
        let seed_pages = seed.sz_pages.len();
        let target_pages = target_len / KV_PAGE_TOKENS;
        let cur_pages = cur_len / KV_PAGE_TOKENS;
        if target_pages <= cur_pages {
            return Ok(false);
        }
        self.invalidate_sparse_gpu_cache();

        let grew = self.ensure_k_idx_vram(target_len, st)?;
        let use_fp8_k = target_len > self.swap.fp8_k_demote_tokens();

        // 1. Populate INT4(g32) `k_idx` for [cur_len .. target_len)
        let mut h_kidx_chunk: Vec<u8> = Vec::new();
        let mut h_sc_chunk: Vec<u16> = Vec::new();
        let mut pid = cur_pages;
        while pid < target_pages {
            let chunk_end_pid = if pid * KV_PAGE_TOKENS < DSA_VRAM_MAX_TOKENS {
                target_pages.min(DSA_VRAM_MAX_TOKENS / KV_PAGE_TOKENS).min(pid + 64)
            } else {
                target_pages.min(pid + 256)
            };
            let n_p = chunk_end_pid - pid;
            let n_t = n_p * KV_PAGE_TOKENS;
            h_kidx_chunk.clear();
            h_sc_chunk.clear();
            h_kidx_chunk.reserve(n_t * DSA_IDX_Q4_BYTES);
            h_sc_chunk.reserve(n_t * DSA_IDX_GROUPS);
            for pp in pid..chunk_end_pid {
                let sp = pp % seed_pages;
                let k0 = sp * KV_PAGE_TOKENS * DSA_IDX_Q4_BYTES;
                let s0 = sp * KV_PAGE_TOKENS * DSA_IDX_GROUPS;
                h_kidx_chunk.extend_from_slice(&seed.raw_kidx[k0..k0 + KV_PAGE_TOKENS * DSA_IDX_Q4_BYTES]);
                let h = ((pp as u32).wrapping_mul(2654435761) >> 24) as f32 / 255.0;
                let jitter = 0.92 + 0.16 * h;
                for j in 0..(KV_PAGE_TOKENS * DSA_IDX_GROUPS) {
                    let v = half::f16::from_bits(seed.raw_kidx_sc[s0 + j]).to_f32() * jitter;
                    h_sc_chunk.push(half::f16::from_f32(v).to_bits());
                }
            }
            let pos0 = pid * KV_PAGE_TOKENS;
            if pos0 < DSA_VRAM_MAX_TOKENS {
                self.k_idx_q4.copy_from_host_at(pos0 * DSA_IDX_Q4_BYTES, &h_kidx_chunk)?;
                let sc_b = unsafe { std::slice::from_raw_parts(h_sc_chunk.as_ptr() as *const u8, h_sc_chunk.len() * 2) };
                self.k_idx_sc.copy_from_host_at(pos0 * DSA_IDX_GROUPS * 2, sc_b)?;
            } else {
                self.store_k_idx_ram(pos0, &h_kidx_chunk, &h_sc_chunk, st)?;
            }
            pid = chunk_end_pid;
        }

        // 2. Archive cold pages using progressive SplitZip-BF16 K (<=256K) -> FP8(g32) K (>256K) -> INT4(g32) V -> Swap!
        let cold_end = target_pages.saturating_sub(HOT_KV_PAGES);
        for pp in 0..cold_end {
            if self.archived.contains_key(&pp) {
                continue;
            }
            let sp = pp % seed_pages;
            let clone_v = |v: &ArchivedV| match v {
                ArchivedV::Fp8 { v_fp8, v_sc } => ArchivedV::Fp8 {
                    v_fp8: v_fp8.clone(),
                    v_sc: v_sc.clone(),
                },
                ArchivedV::Int4(i4) => ArchivedV::Int4(Int4VPage {
                    v_q4: i4.v_q4.clone(),
                    v_sc: i4.v_sc.clone(),
                }),
            };
            let page = if use_fp8_k {
                let src = &seed.fp8_pages[sp];
                let fp = match &src.k {
                    ArchivedK::Fp8(f) => Fp8KPage {
                        k_fp8: f.k_fp8.clone(),
                        k_sc: f.k_sc.clone(),
                    },
                    _ => unreachable!(),
                };
                ArchivedKvPage {
                    k: ArchivedK::Fp8(fp),
                    v: clone_v(&src.v),
                }
            } else {
                let src = &seed.sz_pages[sp];
                let sz = match &src.k {
                    ArchivedK::SplitZip(s) => SplitZipKPage {
                        lut: s.lut,
                        exp_codes: s.exp_codes.clone(),
                        sm_bytes: s.sm_bytes.clone(),
                        esc_offsets: s.esc_offsets.clone(),
                        escapes: s.escapes.clone(),
                    },
                    _ => unreachable!(),
                };
                ArchivedKvPage {
                    k: ArchivedK::SplitZip(sz),
                    v: clone_v(&src.v),
                }
            };
            self.insert_archived_page(pp, page, use_fp8_k)?;
        }

        // 3. Fill hot GPU ring slots for `cold_end .. target_pages`
        for pp in cold_end..target_pages {
            let slot = pp % HOT_KV_PAGES;
            if self.hot_slot_page[slot] == pp as i32 {
                continue;
            }
            let sp = pp % seed_pages;
            let k_sl = &seed.raw_k[sp * KV_PAGE_TOKENS * KV_HEAD_DIM..(sp + 1) * KV_PAGE_TOKENS * KV_HEAD_DIM];
            let v_sl = &seed.raw_v[sp * KV_PAGE_TOKENS * KV_HEAD_DIM..(sp + 1) * KV_PAGE_TOKENS * KV_HEAD_DIM];
            let s_sl = &seed.raw_vsc[sp * KV_PAGE_TOKENS * KV_V_GROUPS..(sp + 1) * KV_PAGE_TOKENS * KV_V_GROUPS];
            let k_b = unsafe { std::slice::from_raw_parts(k_sl.as_ptr() as *const u8, k_sl.len() * 2) };
            let s_b = unsafe { std::slice::from_raw_parts(s_sl.as_ptr() as *const u8, s_sl.len() * 2) };
            self.k_hot.copy_from_host_at(slot * KV_PAGE_TOKENS * KV_HEAD_DIM * 2, k_b)?;
            self.v_hot_fp8.copy_from_host_at(slot * KV_PAGE_TOKENS * KV_HEAD_DIM, v_sl)?;
            self.v_hot_sc.copy_from_host_at(slot * KV_PAGE_TOKENS * KV_V_GROUPS * 2, s_b)?;
            self.hot_slot_page[slot] = pp as i32;
        }
        Ok(grew)
    }
}

pub struct SeedKvPages {
    pub sz_pages: Vec<ArchivedKvPage>,
    pub fp8_pages: Vec<ArchivedKvPage>,
    pub raw_k: Vec<u16>,
    pub raw_v: Vec<u8>,
    pub raw_vsc: Vec<u16>,
    pub raw_kidx: Vec<u8>,
    pub raw_kidx_sc: Vec<u16>,
    pub raw_k_bytes: usize,
    pub comp_k_bytes: usize,
}

impl MqaLayerKv {
    /// Returns true if any cold page has spilled to NVMe swap (>~384K tokens).
    pub fn has_swap_pages(&self) -> bool {
        self.archived
            .values()
            .any(|loc| matches!(loc, PageLoc::SwapFp8 { .. }))
    }

    /// Stream an exact binary `NCKV` v3 layer snapshot directly into `w` with ~200 KB scratch RAM
    /// (zero 1.7 GB heap clone, preventing Windows pagefile thrashing during idle/shutdown backups!).
    pub fn stream_snapshot_to(&self, cur_pos: usize, w: &mut dyn Write) -> Result<()> {
        fn w_u8(w: &mut dyn Write, v: u8) -> Result<()> {
            w.write_all(&[v])?;
            Ok(())
        }
        fn w_u16(w: &mut dyn Write, v: u16) -> Result<()> {
            w.write_all(&v.to_le_bytes())?;
            Ok(())
        }
        fn w_i32(w: &mut dyn Write, v: i32) -> Result<()> {
            w.write_all(&v.to_le_bytes())?;
            Ok(())
        }
        fn w_u32(w: &mut dyn Write, v: u32) -> Result<()> {
            w.write_all(&v.to_le_bytes())?;
            Ok(())
        }
        fn w_bytes(w: &mut dyn Write, b: &[u8]) -> Result<()> {
            w_u32(w, b.len() as u32)?;
            w.write_all(b)?;
            Ok(())
        }

        self.ctx.sync_compute()?;
        let k_len = KV_PAGE_TOKENS * KV_HEAD_DIM;
        let v_len = KV_PAGE_TOKENS * KV_HEAD_DIM;
        let s_len = KV_PAGE_TOKENS * KV_V_GROUPS;

        // 1. Hot GPU slots (reuse ONE 196 KB scratch buffer across all slots!)
        let n_hot = self.hot_slot_page.iter().filter(|&&pid| pid >= 0).count();
        w_u32(w, n_hot as u32)?;
        if n_hot > 0 {
            let mut k_bf16 = vec![0u8; k_len * 2];
            let mut v_fp8 = vec![0u8; v_len];
            let mut v_sc = vec![0u8; s_len * 2];
            for slot in 0..HOT_KV_PAGES {
                let pid = self.hot_slot_page[slot];
                if pid >= 0 {
                    self.k_hot.copy_to_host_at(slot * k_len * 2, &mut k_bf16)?;
                    self.v_hot_fp8.copy_to_host_at(slot * v_len, &mut v_fp8)?;
                    self.v_hot_sc.copy_to_host_at(slot * s_len * 2, &mut v_sc)?;
                    w_u16(w, slot as u16)?;
                    w_i32(w, pid)?;
                    w_bytes(w, &k_bf16)?;
                    w_bytes(w, &v_fp8)?;
                    w_bytes(w, &v_sc)?;
                }
            }
        }

        // 2. Cold RAM archive pages (stream directly without cloning page buffers!)
        let mut pids: Vec<usize> = self
            .archived
            .iter()
            .filter_map(|(&pid, loc)| matches!(loc, PageLoc::Ram(_)).then_some(pid))
            .collect();
        pids.sort_unstable();
        w_u32(w, pids.len() as u32)?;
        let mut k_scratch = Vec::with_capacity(140 * 1024);
        let mut vsc_scratch = Vec::with_capacity(s_len * 2);
        for pid in pids {
            if let Some(PageLoc::Ram(page)) = self.archived.get(&pid) {
                k_scratch.clear();
                let is_fp8 = match &page.k {
                    ArchivedK::SplitZip(sz) => {
                        k_scratch.extend_from_slice(&sz.lut);
                        k_scratch.extend_from_slice(&(sz.escapes.len() as u32).to_le_bytes());
                        k_scratch.extend_from_slice(&sz.exp_codes);
                        k_scratch.extend_from_slice(&sz.sm_bytes);
                        for &eo in &sz.esc_offsets {
                            k_scratch.extend_from_slice(&eo.to_le_bytes());
                        }
                        k_scratch.extend_from_slice(&sz.escapes);
                        false
                    }
                    ArchivedK::Fp8(fp) => {
                        k_scratch.extend_from_slice(&fp.k_fp8);
                        for &sc in &fp.k_sc {
                            k_scratch.extend_from_slice(&sc.to_le_bytes());
                        }
                        true
                    }
                };
                vsc_scratch.clear();
                let (v_is_i4, v_data): (bool, &[u8]) = match &page.v {
                    ArchivedV::Fp8 { v_fp8, v_sc } => {
                        for &sc in v_sc {
                            vsc_scratch.extend_from_slice(&sc.to_le_bytes());
                        }
                        (false, v_fp8.as_slice())
                    }
                    ArchivedV::Int4(i4) => {
                        for &sc in &i4.v_sc {
                            vsc_scratch.extend_from_slice(&sc.to_le_bytes());
                        }
                        (true, i4.v_q4.as_slice())
                    }
                };
                let flags = (if is_fp8 { 1u8 } else { 0u8 }) | (if v_is_i4 { 2u8 } else { 0u8 });
                w_u32(w, pid as u32)?;
                w_u8(w, flags)?;
                w_bytes(w, &k_scratch)?;
                w_bytes(w, v_data)?;
                w_bytes(w, &vsc_scratch)?;
            }
        }

        // 3. DSA INT4(g32) k_idx (VRAM up to 512K + RAM overflow 512K..1M)
        let vram_kidx_len = cur_pos.min(DSA_VRAM_MAX_TOKENS).min(self.k_idx_vram_cap);
        w_u32(w, vram_kidx_len as u32)?;
        if vram_kidx_len > 0 {
            let mut k_idx_vram_q4 = vec![0u8; vram_kidx_len * DSA_IDX_Q4_BYTES];
            let mut k_idx_vram_sc = vec![0u8; vram_kidx_len * DSA_IDX_GROUPS * 2];
            self.k_idx_q4.copy_to_host_at(0, &mut k_idx_vram_q4)?;
            self.k_idx_sc.copy_to_host_at(0, &mut k_idx_vram_sc)?;
            w_bytes(w, &k_idx_vram_q4)?;
            w_bytes(w, &k_idx_vram_sc)?;
        } else {
            w_u32(w, 0)?;
            w_u32(w, 0)?;
        }
        w_bytes(w, &self.k_idx_ram_q4)?;
        let ram_sc_bytes = self.k_idx_ram_sc.len() * 2;
        w_u32(w, ram_sc_bytes as u32)?;
        if !self.k_idx_ram_sc.is_empty() {
            let sl = unsafe {
                std::slice::from_raw_parts(self.k_idx_ram_sc.as_ptr() as *const u8, ram_sc_bytes)
            };
            w.write_all(sl)?;
        }
        Ok(())
    }

    /// Export an exact snapshot of this MQA layer's GPU hot ring + RAM cold pages + DSA INT4(g32) `k_idx`.
    /// Returns `Ok(None)` if any page has spilled to NVMe swap (>~512K tokens).
    pub fn snapshot_export(&self, cur_pos: usize) -> Result<Option<MqaLayerSnapshot>> {
        for loc in self.archived.values() {
            if matches!(loc, PageLoc::SwapFp8 { .. }) {
                return Ok(None);
            }
        }
        self.ctx.sync_compute()?;
        let k_len = KV_PAGE_TOKENS * KV_HEAD_DIM;
        let v_len = KV_PAGE_TOKENS * KV_HEAD_DIM;
        let s_len = KV_PAGE_TOKENS * KV_V_GROUPS;

        let mut hot_slots = Vec::new();
        for slot in 0..HOT_KV_PAGES {
            let pid = self.hot_slot_page[slot];
            if pid >= 0 {
                let mut k_bf16 = vec![0u8; k_len * 2];
                let mut v_fp8 = vec![0u8; v_len];
                let mut v_sc = vec![0u8; s_len * 2];
                self.k_hot.copy_to_host_at(slot * k_len * 2, &mut k_bf16)?;
                self.v_hot_fp8.copy_to_host_at(slot * v_len, &mut v_fp8)?;
                self.v_hot_sc.copy_to_host_at(slot * s_len * 2, &mut v_sc)?;
                hot_slots.push(HotSlotSnap {
                    slot: slot as u16,
                    pid,
                    k_bf16,
                    v_fp8,
                    v_sc,
                });
            }
        }

        let mut ram_pages = Vec::with_capacity(self.archived.len());
        let mut pids: Vec<usize> = self.archived.keys().copied().collect();
        pids.sort_unstable();
        for pid in pids {
            if let Some(PageLoc::Ram(page)) = self.archived.get(&pid) {
                let (is_fp8, k_bytes) = match &page.k {
                    ArchivedK::SplitZip(sz) => {
                        let mut buf = Vec::with_capacity(sz.byte_size() + 8);
                        buf.extend_from_slice(&sz.lut);
                        buf.extend_from_slice(&(sz.escapes.len() as u32).to_le_bytes());
                        buf.extend_from_slice(&sz.exp_codes);
                        buf.extend_from_slice(&sz.sm_bytes);
                        for &eo in &sz.esc_offsets {
                            buf.extend_from_slice(&eo.to_le_bytes());
                        }
                        buf.extend_from_slice(&sz.escapes);
                        (false, buf)
                    }
                    ArchivedK::Fp8(fp) => {
                        let mut buf = Vec::with_capacity(fp.byte_size());
                        buf.extend_from_slice(&fp.k_fp8);
                        for &sc in &fp.k_sc {
                            buf.extend_from_slice(&sc.to_le_bytes());
                        }
                        (true, buf)
                    }
                };
                let (v_is_i4, v_fp8, v_sc_slice): (bool, Vec<u8>, &[u16]) = match &page.v {
                    ArchivedV::Fp8 { v_fp8, v_sc } => (false, v_fp8.clone(), v_sc.as_slice()),
                    ArchivedV::Int4(i4) => (true, i4.v_q4.clone(), i4.v_sc.as_slice()),
                };
                let mut v_sc_bytes = Vec::with_capacity(v_sc_slice.len() * 2);
                for &sc in v_sc_slice {
                    v_sc_bytes.extend_from_slice(&sc.to_le_bytes());
                }
                ram_pages.push(RamPageSnap {
                    pid: pid as u32,
                    is_fp8,
                    v_is_i4,
                    k_bytes,
                    v_fp8,
                    v_sc: v_sc_bytes,
                });
            }
        }

        let vram_kidx_len = cur_pos.min(DSA_VRAM_MAX_TOKENS).min(self.k_idx_vram_cap);
        let mut k_idx_vram_fp8 = vec![0u8; vram_kidx_len * DSA_IDX_Q4_BYTES];
        let mut k_idx_vram_sc = vec![0u8; vram_kidx_len * DSA_IDX_GROUPS * 2];
        if vram_kidx_len > 0 {
            self.k_idx_q4.copy_to_host_at(0, &mut k_idx_vram_fp8)?;
            self.k_idx_sc.copy_to_host_at(0, &mut k_idx_vram_sc)?;
        }

        let mut k_idx_ram_sc_bytes = Vec::with_capacity(self.k_idx_ram_sc.len() * 2);
        for &v in &self.k_idx_ram_sc {
            k_idx_ram_sc_bytes.extend_from_slice(&v.to_le_bytes());
        }

        Ok(Some(MqaLayerSnapshot {
            hot_slots,
            ram_pages,
            k_idx_vram_len: vram_kidx_len as u32,
            k_idx_vram_fp8,
            k_idx_vram_sc,
            k_idx_ram_fp8: self.k_idx_ram_q4.clone(),
            k_idx_ram_sc: k_idx_ram_sc_bytes,
        }))
    }

    /// Restore this MQA layer bit-exactly from a snapshot (re-uploading GPU hot slots, RAM archive, and DSA INT4 `k_idx`).
    pub fn snapshot_import(&mut self, snap: &MqaLayerSnapshot) -> Result<()> {
        self.reset();
        let k_len = KV_PAGE_TOKENS * KV_HEAD_DIM;
        let v_len = KV_PAGE_TOKENS * KV_HEAD_DIM;
        let s_len = KV_PAGE_TOKENS * KV_V_GROUPS;

        for hs in &snap.hot_slots {
            let slot = hs.slot as usize;
            if slot < HOT_KV_PAGES {
                self.k_hot.copy_from_host_at(slot * k_len * 2, &hs.k_bf16)?;
                self.v_hot_fp8.copy_from_host_at(slot * v_len, &hs.v_fp8)?;
                self.v_hot_sc.copy_from_host_at(slot * s_len * 2, &hs.v_sc)?;
                self.hot_slot_page[slot] = hs.pid;
            }
        }

        for rp in &snap.ram_pages {
            let pid = rp.pid as usize;
            let arch_k = if rp.is_fp8 {
                let k_fp8 = rp.k_bytes[..KV_PAGE_TOKENS * KV_HEAD_DIM].to_vec();
                let sc_raw = &rp.k_bytes[KV_PAGE_TOKENS * KV_HEAD_DIM..];
                let mut k_sc = Vec::with_capacity(KV_PAGE_TOKENS * KV_V_GROUPS);
                for ch in sc_raw.chunks_exact(2) {
                    k_sc.push(u16::from_le_bytes([ch[0], ch[1]]));
                }
                ArchivedK::Fp8(Fp8KPage { k_fp8, k_sc })
            } else {
                let b = &rp.k_bytes;
                let mut lut = [0u8; 15];
                lut.copy_from_slice(&b[0..15]);
                let esc_len = u32::from_le_bytes([b[15], b[16], b[17], b[18]]) as usize;
                let mut off = 19usize;
                let ec_len = (KV_PAGE_TOKENS * KV_HEAD_DIM) / 2;
                let exp_codes = b[off..off + ec_len].to_vec();
                off += ec_len;
                let sm_len = KV_PAGE_TOKENS * KV_HEAD_DIM;
                let sm_bytes = b[off..off + sm_len].to_vec();
                off += sm_len;
                let mut esc_offsets = Vec::with_capacity(KV_PAGE_TOKENS);
                for i in 0..KV_PAGE_TOKENS {
                    esc_offsets.push(u16::from_le_bytes([b[off + i * 2], b[off + i * 2 + 1]]));
                }
                off += KV_PAGE_TOKENS * 2;
                let escapes = b[off..off + esc_len].to_vec();
                ArchivedK::SplitZip(SplitZipKPage {
                    lut,
                    exp_codes,
                    sm_bytes,
                    esc_offsets,
                    escapes,
                })
            };
            let mut v_sc = Vec::with_capacity(KV_PAGE_TOKENS * KV_V_GROUPS);
            for ch in rp.v_sc.chunks_exact(2) {
                v_sc.push(u16::from_le_bytes([ch[0], ch[1]]));
            }
            let arch_v = if rp.v_is_i4 {
                ArchivedV::Int4(Int4VPage {
                    v_q4: rp.v_fp8.clone(),
                    v_sc,
                })
            } else {
                ArchivedV::Fp8 {
                    v_fp8: rp.v_fp8.clone(),
                    v_sc,
                }
            };
            let page = ArchivedKvPage { k: arch_k, v: arch_v };
            let sz = page.byte_size();
            self.archived.insert(pid, PageLoc::Ram(page));
            if rp.is_fp8 {
                self.swap.note_fp8_k_page(1);
            } else {
                self.ram_splitzip_order.push(pid);
            }
            if rp.v_is_i4 {
                self.ram_v_i4_order.push(pid);
            } else {
                self.ram_v_fp8_order.push(pid);
            }
            let _ = self.swap.note_ram_alloc(sz);
        }

        let vram_len = snap.k_idx_vram_len as usize;
        if vram_len > 0 {
            let st = self.ctx.compute_stream;
            self.ensure_k_idx_vram(vram_len, st)?;
            self.ctx.sync_compute()?;
            self.k_idx_q4.copy_from_host_at(0, &snap.k_idx_vram_fp8)?;
            self.k_idx_sc.copy_from_host_at(0, &snap.k_idx_vram_sc)?;
        }

        if !snap.k_idx_ram_fp8.is_empty() {
            let mut ram_sc = Vec::with_capacity(snap.k_idx_ram_sc.len() / 2);
            for ch in snap.k_idx_ram_sc.chunks_exact(2) {
                ram_sc.push(u16::from_le_bytes([ch[0], ch[1]]));
            }
            self.k_idx_ram_q4 = snap.k_idx_ram_fp8.clone();
            self.k_idx_ram_sc = ram_sc;
            // Rebuild coarse blocks for overflow RAM k_idx (>512K)!
            let total_ram_toks = self.k_idx_ram_sc.len() / DSA_IDX_GROUPS;
            let total_blks = (total_ram_toks + DSA_COARSE_BLK - 1) / DSA_COARSE_BLK;
            self.coarse_num_blocks = 0;
            if total_blks > 0 {
                let st = self.ctx.compute_stream;
                self.upload_coarse_blocks(0, total_blks, st)?;
                self.ctx.sync_compute()?;
            }
        }
        Ok(())
    }

    /// Stream ONLY the incremental KV delta covering token range `[start_pos .. end_pos)`
    /// (pages `start_pos/256 ..= (end_pos-1)/256` + DSA `k_idx[start_pos..end_pos]`) directly to `w`.
    /// Works identically whether pages are currently in the GPU hot ring or the host RAM archive!
    pub fn stream_shard_delta_to(
        &self,
        start_pos: usize,
        end_pos: usize,
        w: &mut dyn Write,
    ) -> Result<()> {
        fn w_u8(w: &mut dyn Write, v: u8) -> Result<()> {
            w.write_all(&[v])?;
            Ok(())
        }
        fn w_u32(w: &mut dyn Write, v: u32) -> Result<()> {
            w.write_all(&v.to_le_bytes())?;
            Ok(())
        }
        fn w_bytes(w: &mut dyn Write, b: &[u8]) -> Result<()> {
            w_u32(w, b.len() as u32)?;
            w.write_all(b)?;
            Ok(())
        }

        if end_pos <= start_pos {
            w_u32(w, 0)?;
            w_u32(w, 0)?;
            w_u32(w, 0)?;
            w_u32(w, 0)?;
            w_u32(w, 0)?;
            w_u32(w, 0)?;
            w_u32(w, 0)?;
            w_u32(w, 0)?;
            return Ok(());
        }

        self.ctx.sync_compute()?;
        let k_len = KV_PAGE_TOKENS * KV_HEAD_DIM;
        let v_len = KV_PAGE_TOKENS * KV_HEAD_DIM;
        let s_len = KV_PAGE_TOKENS * KV_V_GROUPS;

        let first_pid = start_pos / KV_PAGE_TOKENS;
        let last_pid = (end_pos - 1) / KV_PAGE_TOKENS;
        let n_pages = last_pid - first_pid + 1;
        w_u32(w, first_pid as u32)?;
        w_u32(w, n_pages as u32)?;

        let mut k_bf16 = vec![0u8; k_len * 2];
        let mut v_fp8 = vec![0u8; v_len];
        let mut v_sc = vec![0u8; s_len * 2];
        let mut k_scratch = Vec::with_capacity(140 * 1024);
        let mut vsc_scratch = Vec::with_capacity(s_len * 2);

        let write_archived_page = |pid: usize,
                                   page: &ArchivedKvPage,
                                   k_scratch: &mut Vec<u8>,
                                   vsc_scratch: &mut Vec<u8>,
                                   w: &mut dyn Write|
         -> Result<()> {
            k_scratch.clear();
            let is_fp8 = match &page.k {
                ArchivedK::SplitZip(sz) => {
                    k_scratch.extend_from_slice(&sz.lut);
                    k_scratch.extend_from_slice(&(sz.escapes.len() as u32).to_le_bytes());
                    k_scratch.extend_from_slice(&sz.exp_codes);
                    k_scratch.extend_from_slice(&sz.sm_bytes);
                    for &eo in &sz.esc_offsets {
                        k_scratch.extend_from_slice(&eo.to_le_bytes());
                    }
                    k_scratch.extend_from_slice(&sz.escapes);
                    false
                }
                ArchivedK::Fp8(fp) => {
                    k_scratch.extend_from_slice(&fp.k_fp8);
                    for &sc in &fp.k_sc {
                        k_scratch.extend_from_slice(&sc.to_le_bytes());
                    }
                    true
                }
            };
            vsc_scratch.clear();
            let (v_is_i4, v_data): (bool, &[u8]) = match &page.v {
                ArchivedV::Fp8 { v_fp8, v_sc } => {
                    for &sc in v_sc {
                        vsc_scratch.extend_from_slice(&sc.to_le_bytes());
                    }
                    (false, v_fp8.as_slice())
                }
                ArchivedV::Int4(i4) => {
                    for &sc in &i4.v_sc {
                        vsc_scratch.extend_from_slice(&sc.to_le_bytes());
                    }
                    (true, i4.v_q4.as_slice())
                }
            };
            let flags = (if is_fp8 { 1u8 } else { 0u8 }) | (if v_is_i4 { 2u8 } else { 0u8 });
            w_u8(w, 1)?; // kind=1: RamPage (SplitZip/FP8 K + FP8/INT4 V)
            w_u32(w, pid as u32)?;
            w_u8(w, flags)?;
            w_bytes(w, k_scratch)?;
            w_bytes(w, v_data)?;
            w_bytes(w, vsc_scratch)?;
            Ok(())
        };

        for pid in first_pid..=last_pid {
            let slot = pid % HOT_KV_PAGES;
            if self.hot_slot_page[slot] == pid as i32 {
                self.k_hot.copy_to_host_at(slot * k_len * 2, &mut k_bf16)?;
                self.v_hot_fp8.copy_to_host_at(slot * v_len, &mut v_fp8)?;
                self.v_hot_sc.copy_to_host_at(slot * s_len * 2, &mut v_sc)?;
                w_u8(w, 0)?; // kind=0: HotPage (raw BF16 K + FP8 V + scales)
                w_u32(w, pid as u32)?;
                w_bytes(w, &k_bf16)?;
                w_bytes(w, &v_fp8)?;
                w_bytes(w, &v_sc)?;
            } else if let Some(PageLoc::Ram(page)) = self.archived.get(&pid) {
                write_archived_page(pid, page, &mut k_scratch, &mut vsc_scratch, w)?;
            } else if let Some(PageLoc::SwapFp8 { base_offset }) = self.archived.get(&pid) {
                // Tier 4 (>~550K) NVMe swap fallback: read fixed-width FP8 page and stream cleanly!
                let blob = self.swap.read_full_page(*base_offset)?;
                let page = ArchivedKvPage::deserialize_fixed_fp8(&blob)?;
                write_archived_page(pid, &page, &mut k_scratch, &mut vsc_scratch, w)?;
            } else {
                anyhow::bail!(
                    "KV shard export failed: page {} (range {}..{}) not in GPU hot ring, RAM archive, or swap",
                    pid,
                    start_pos,
                    end_pos
                );
            }
        }

        // Delta DSA INT4(g32) k_idx[start_pos..end_pos]
        let vram_start = start_pos.min(DSA_VRAM_MAX_TOKENS);
        let vram_end = end_pos.min(DSA_VRAM_MAX_TOKENS).min(self.k_idx_vram_cap);
        let vram_cnt = vram_end.saturating_sub(vram_start);
        w_u32(w, vram_start as u32)?;
        w_u32(w, vram_cnt as u32)?;
        if vram_cnt > 0 {
            let mut q4 = vec![0u8; vram_cnt * DSA_IDX_Q4_BYTES];
            let mut sc = vec![0u8; vram_cnt * DSA_IDX_GROUPS * 2];
            self.k_idx_q4
                .copy_to_host_at(vram_start * DSA_IDX_Q4_BYTES, &mut q4)?;
            self.k_idx_sc
                .copy_to_host_at(vram_start * DSA_IDX_GROUPS * 2, &mut sc)?;
            w_bytes(w, &q4)?;
            w_bytes(w, &sc)?;
        } else {
            w_u32(w, 0)?;
            w_u32(w, 0)?;
        }

        let ram_avail = self.k_idx_ram_sc.len() / DSA_IDX_GROUPS;
        let ram_start = start_pos.saturating_sub(DSA_VRAM_MAX_TOKENS);
        let ram_end = end_pos.saturating_sub(DSA_VRAM_MAX_TOKENS).min(ram_avail);
        let ram_cnt = ram_end.saturating_sub(ram_start);
        w_u32(w, ram_start as u32)?;
        w_u32(w, ram_cnt as u32)?;
        if ram_cnt > 0 {
            let q4_s = ram_start * DSA_IDX_Q4_BYTES;
            let q4_e = (ram_start + ram_cnt) * DSA_IDX_Q4_BYTES;
            w_bytes(w, &self.k_idx_ram_q4[q4_s..q4_e])?;
            let sc_s = ram_start * DSA_IDX_GROUPS;
            let sc_cnt_u16 = ram_cnt * DSA_IDX_GROUPS;
            let sc_bytes = unsafe {
                std::slice::from_raw_parts(
                    self.k_idx_ram_sc.as_ptr().add(sc_s) as *const u8,
                    sc_cnt_u16 * 2,
                )
            };
            w_bytes(w, sc_bytes)?;
        } else {
            w_u32(w, 0)?;
            w_u32(w, 0)?;
        }
        Ok(())
    }

    pub fn fp8_k_demote_tokens(&self) -> usize {
        self.swap.fp8_k_demote_tokens()
    }

    /// Parse & CPU-compress/decompress one incremental KV delta shard from `r` without touching
    /// GPU/CUDA or `&mut MqaLayerKv` state — safe to run in parallel across shards via Rayon!
    pub fn parse_shard_delta(
        r: &mut dyn std::io::Read,
        final_end_pos: usize,
        use_fp8_k: bool,
        parallel_pages: bool,
    ) -> Result<ParsedMqaShardDelta> {
        fn r_u8(r: &mut dyn std::io::Read) -> Result<u8> {
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
            Ok(b[0])
        }
        fn r_u32(r: &mut dyn std::io::Read) -> Result<u32> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            Ok(u32::from_le_bytes(b))
        }
        fn r_bytes(r: &mut dyn std::io::Read) -> Result<Vec<u8>> {
            let len = r_u32(r)? as usize;
            let mut buf = vec![0u8; len];
            if len > 0 {
                r.read_exact(&mut buf)?;
            }
            Ok(buf)
        }

        let _first_pid = r_u32(r)? as usize;
        let n_pages = r_u32(r)? as usize;
        let k_len = KV_PAGE_TOKENS * KV_HEAD_DIM;
        let v_len = KV_PAGE_TOKENS * KV_HEAD_DIM;
        let s_len = KV_PAGE_TOKENS * KV_V_GROUPS;

        let final_keep_pages = (final_end_pos + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS;
        let final_hot_first_page = final_keep_pages.saturating_sub(HOT_KV_PAGES);

        enum RawShardPage {
            Kind0 {
                pid: usize,
                go_hot: bool,
                k_bf16: Vec<u8>,
                v_fp8: Vec<u8>,
                v_sc_bytes: Vec<u8>,
            },
            Kind1 {
                pid: usize,
                go_hot: bool,
                flags: u8,
                k_bytes: Vec<u8>,
                v_data: Vec<u8>,
                v_sc_bytes: Vec<u8>,
            },
        }

        let mut raw_pages = Vec::with_capacity(n_pages);
        for _ in 0..n_pages {
            let kind = r_u8(r)?;
            let pid = r_u32(r)? as usize;
            let go_hot = pid >= final_hot_first_page && pid < final_keep_pages;
            if kind == 0 {
                let k_bf16 = r_bytes(r)?;
                let v_fp8 = r_bytes(r)?;
                let v_sc_bytes = r_bytes(r)?;
                raw_pages.push(RawShardPage::Kind0 {
                    pid,
                    go_hot,
                    k_bf16,
                    v_fp8,
                    v_sc_bytes,
                });
            } else if kind == 1 {
                let flags = r_u8(r)?;
                let k_bytes = r_bytes(r)?;
                let v_data = r_bytes(r)?;
                let v_sc_bytes = r_bytes(r)?;
                raw_pages.push(RawShardPage::Kind1 {
                    pid,
                    go_hot,
                    flags,
                    k_bytes,
                    v_data,
                    v_sc_bytes,
                });
            } else {
                anyhow::bail!("Unknown KV shard page kind {}", kind);
            }
        }

        let vram_start = r_u32(r)? as usize;
        let vram_cnt = r_u32(r)? as usize;
        let vram_q4 = r_bytes(r)?;
        let vram_sc = r_bytes(r)?;

        let ram_start = r_u32(r)? as usize;
        let ram_cnt = r_u32(r)? as usize;
        let ram_q4 = r_bytes(r)?;
        let ram_sc = r_bytes(r)?;

        let convert = |raw: RawShardPage| -> (usize, ParsedShardPageData) {
            match raw {
                RawShardPage::Kind0 {
                    pid,
                    go_hot,
                    k_bf16,
                    v_fp8,
                    v_sc_bytes,
                } => {
                    if go_hot {
                        (
                            pid,
                            ParsedShardPageData::Hot {
                                k_bf16,
                                v_fp8,
                                v_sc: v_sc_bytes,
                            },
                        )
                    } else {
                        let mut k_u16 = Vec::with_capacity(k_len);
                        for ch in k_bf16.chunks_exact(2) {
                            k_u16.push(u16::from_le_bytes([ch[0], ch[1]]));
                        }
                        let mut v_sc = Vec::with_capacity(s_len);
                        for ch in v_sc_bytes.chunks_exact(2) {
                            v_sc.push(u16::from_le_bytes([ch[0], ch[1]]));
                        }
                        let arch_k = if use_fp8_k {
                            ArchivedK::Fp8(Fp8KPage::from_bf16(&k_u16))
                        } else {
                            ArchivedK::SplitZip(SplitZipKPage::compress(&k_u16))
                        };
                        let page = ArchivedKvPage {
                            k: arch_k,
                            v: ArchivedV::Fp8 { v_fp8, v_sc },
                        };
                        (pid, ParsedShardPageData::Archived(page))
                    }
                }
                RawShardPage::Kind1 {
                    pid,
                    go_hot,
                    flags,
                    k_bytes,
                    v_data,
                    v_sc_bytes,
                } => {
                    let is_fp8 = (flags & 1) != 0;
                    let v_is_i4 = (flags & 2) != 0;
                    let arch_k = if is_fp8 {
                        let k_fp8 = k_bytes[..k_len].to_vec();
                        let sc_raw = &k_bytes[k_len..];
                        let mut k_sc = Vec::with_capacity(s_len);
                        for ch in sc_raw.chunks_exact(2) {
                            k_sc.push(u16::from_le_bytes([ch[0], ch[1]]));
                        }
                        ArchivedK::Fp8(Fp8KPage { k_fp8, k_sc })
                    } else {
                        let b = &k_bytes;
                        let mut lut = [0u8; 15];
                        lut.copy_from_slice(&b[0..15]);
                        let esc_len = u32::from_le_bytes([b[15], b[16], b[17], b[18]]) as usize;
                        let mut off = 19usize;
                        let ec_len = k_len / 2;
                        let exp_codes = b[off..off + ec_len].to_vec();
                        off += ec_len;
                        let sm_bytes = b[off..off + k_len].to_vec();
                        off += k_len;
                        let mut esc_offsets = Vec::with_capacity(KV_PAGE_TOKENS);
                        for i in 0..KV_PAGE_TOKENS {
                            esc_offsets.push(u16::from_le_bytes([
                                b[off + i * 2],
                                b[off + i * 2 + 1],
                            ]));
                        }
                        off += KV_PAGE_TOKENS * 2;
                        let escapes = b[off..off + esc_len].to_vec();
                        ArchivedK::SplitZip(SplitZipKPage {
                            lut,
                            exp_codes,
                            sm_bytes,
                            esc_offsets,
                            escapes,
                        })
                    };
                    let mut v_sc = Vec::with_capacity(s_len);
                    for ch in v_sc_bytes.chunks_exact(2) {
                        v_sc.push(u16::from_le_bytes([ch[0], ch[1]]));
                    }
                    let arch_v = if v_is_i4 {
                        ArchivedV::Int4(Int4VPage {
                            v_q4: v_data,
                            v_sc,
                        })
                    } else {
                        ArchivedV::Fp8 {
                            v_fp8: v_data,
                            v_sc,
                        }
                    };
                    let mut page = ArchivedKvPage {
                        k: arch_k,
                        v: arch_v,
                    };
                    if go_hot {
                        let mut tmp_k = vec![0u16; k_len];
                        let mut tmp_v = vec![0u8; v_len];
                        let mut tmp_vsc = vec![0u16; s_len];
                        page.k.decompress_full(&mut tmp_k);
                        page.v.unpack_full_to_fp8(&mut tmp_v, &mut tmp_vsc);
                        let mut k_bf16 = Vec::with_capacity(k_len * 2);
                        for &u in &tmp_k {
                            k_bf16.extend_from_slice(&u.to_le_bytes());
                        }
                        let mut v_sc_out = Vec::with_capacity(s_len * 2);
                        for &u in &tmp_vsc {
                            v_sc_out.extend_from_slice(&u.to_le_bytes());
                        }
                        (
                            pid,
                            ParsedShardPageData::Hot {
                                k_bf16,
                                v_fp8: tmp_v,
                                v_sc: v_sc_out,
                            },
                        )
                    } else {
                        // In >256K FP8-K mode, demote SplitZip->FP8 immediately inside worker thread!
                        if use_fp8_k {
                            page.demote_k_to_fp8();
                        }
                        (pid, ParsedShardPageData::Archived(page))
                    }
                }
            }
        };

        let pages = if parallel_pages && raw_pages.len() >= 4 {
            raw_pages.into_par_iter().map(convert).collect()
        } else {
            raw_pages.into_iter().map(convert).collect()
        };

        Ok(ParsedMqaShardDelta {
            pages,
            vram_start,
            vram_cnt,
            vram_q4,
            vram_sc,
            ram_start,
            ram_cnt,
            ram_q4,
            ram_sc,
        })
    }

    /// Apply a pre-parsed/pre-compressed shard delta into this MQA layer in ascending chain order.
    pub fn apply_parsed_shard_delta(
        &mut self,
        delta: ParsedMqaShardDelta,
        final_end_pos: usize,
        is_last_shard: bool,
    ) -> Result<()> {
        let k_len = KV_PAGE_TOKENS * KV_HEAD_DIM;
        let v_len = KV_PAGE_TOKENS * KV_HEAD_DIM;
        let s_len = KV_PAGE_TOKENS * KV_V_GROUPS;
        let use_fp8_k = final_end_pos > self.swap.fp8_k_demote_tokens();

        for (pid, pdata) in delta.pages {
            // Cleanly evict any partial boundary page written by an earlier shard in this chain!
            if let Some(PageLoc::Ram(old_p)) = self.archived.remove(&pid) {
                self.swap.note_ram_free(old_p.byte_size());
                self.ram_splitzip_order.retain(|&p| p != pid);
                self.ram_v_fp8_order.retain(|&p| p != pid);
                self.ram_v_i4_order.retain(|&p| p != pid);
            }
            match pdata {
                ParsedShardPageData::Hot { k_bf16, v_fp8, v_sc } => {
                    let slot = pid % HOT_KV_PAGES;
                    self.k_hot.copy_from_host_at(slot * k_len * 2, &k_bf16)?;
                    self.v_hot_fp8.copy_from_host_at(slot * v_len, &v_fp8)?;
                    self.v_hot_sc.copy_from_host_at(slot * s_len * 2, &v_sc)?;
                    self.hot_slot_page[slot] = pid as i32;
                }
                ParsedShardPageData::Archived(page) => {
                    self.insert_archived_page(pid, page, use_fp8_k)?;
                }
            }
        }

        if delta.vram_cnt > 0 {
            let st = self.ctx.compute_stream;
            self.ensure_k_idx_vram(final_end_pos.min(DSA_VRAM_MAX_TOKENS), st)?;
            self.ctx.sync_compute()?;
            self.k_idx_q4
                .copy_from_host_at(delta.vram_start * DSA_IDX_Q4_BYTES, &delta.vram_q4)?;
            self.k_idx_sc
                .copy_from_host_at(delta.vram_start * DSA_IDX_GROUPS * 2, &delta.vram_sc)?;
        }

        if delta.ram_cnt > 0 {
            let need_q4 = (delta.ram_start + delta.ram_cnt) * DSA_IDX_Q4_BYTES;
            if self.k_idx_ram_q4.len() < need_q4 {
                self.k_idx_ram_q4.resize(need_q4, 0);
            }
            self.k_idx_ram_q4[delta.ram_start * DSA_IDX_Q4_BYTES..need_q4]
                .copy_from_slice(&delta.ram_q4);

            let need_sc = (delta.ram_start + delta.ram_cnt) * DSA_IDX_GROUPS;
            if self.k_idx_ram_sc.len() < need_sc {
                self.k_idx_ram_sc.resize(need_sc, 0);
            }
            for (i, ch) in delta.ram_sc.chunks_exact(2).enumerate() {
                self.k_idx_ram_sc[delta.ram_start * DSA_IDX_GROUPS + i] =
                    u16::from_le_bytes([ch[0], ch[1]]);
            }
        }

        if is_last_shard && !self.k_idx_ram_sc.is_empty() {
            let total_ram_toks = self.k_idx_ram_sc.len() / DSA_IDX_GROUPS;
            let total_blks = (total_ram_toks + DSA_COARSE_BLK - 1) / DSA_COARSE_BLK;
            self.coarse_num_blocks = 0;
            if total_blks > 0 {
                let st = self.ctx.compute_stream;
                self.upload_coarse_blocks(0, total_blks, st)?;
                self.ctx.sync_compute()?;
            }
        }
        Ok(())
    }

    /// Import one incremental KV delta shard into this MQA layer (called in ascending chain order
    /// after a single `self.reset()`). Routes each page directly to the GPU hot ring if
    /// `pid >= final_hot_first_page` or to the host RAM archive (SplitZip/FP8) otherwise, cleanly
    /// replacing any partial boundary page written by the parent shard!
    pub fn import_shard_delta(
        &mut self,
        r: &mut dyn std::io::Read,
        final_end_pos: usize,
        is_last_shard: bool,
    ) -> Result<()> {
        let use_fp8_k = final_end_pos > self.swap.fp8_k_demote_tokens();
        let delta = Self::parse_shard_delta(r, final_end_pos, use_fp8_k, true)?;
        self.apply_parsed_shard_delta(delta, final_end_pos, is_last_shard)
    }
}

enum ParsedShardPageData {
    Hot {
        k_bf16: Vec<u8>,
        v_fp8: Vec<u8>,
        v_sc: Vec<u8>,
    },
    Archived(ArchivedKvPage),
}

pub struct ParsedMqaShardDelta {
    pages: Vec<(usize, ParsedShardPageData)>,
    vram_start: usize,
    vram_cnt: usize,
    vram_q4: Vec<u8>,
    vram_sc: Vec<u8>,
    ram_start: usize,
    ram_cnt: usize,
    ram_q4: Vec<u8>,
    ram_sc: Vec<u8>,
}

pub struct HotSlotSnap {
    pub slot: u16,
    pub pid: i32,
    pub k_bf16: Vec<u8>,
    pub v_fp8: Vec<u8>,
    pub v_sc: Vec<u8>,
}

pub struct RamPageSnap {
    pub pid: u32,
    pub is_fp8: bool,
    pub v_is_i4: bool,
    pub k_bytes: Vec<u8>,
    pub v_fp8: Vec<u8>,
    pub v_sc: Vec<u8>,
}

pub struct MqaLayerSnapshot {
    pub hot_slots: Vec<HotSlotSnap>,
    pub ram_pages: Vec<RamPageSnap>,
    pub k_idx_vram_len: u32,
    pub k_idx_vram_fp8: Vec<u8>,
    pub k_idx_vram_sc: Vec<u8>,
    pub k_idx_ram_fp8: Vec<u8>,
    pub k_idx_ram_sc: Vec<u8>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitzip_and_fp8_k_roundtrip() {
        let n = KV_PAGE_TOKENS * KV_HEAD_DIM;
        let mut raw = Vec::with_capacity(n);
        let mut x: u32 = 0x1234_5678;
        for i in 0..n {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let exp: u16 = if (x & 255) == 0 {
                (120 + (i % 16)) as u16
            } else {
                (121 + (x % 10)) as u16
            };
            let sign: u16 = ((x >> 8) & 1) as u16;
            let mant: u16 = ((x >> 9) & 0x7F) as u16;
            raw.push((sign << 15) | (exp << 7) | mant);
        }

        // 1. Bit-exact SplitZip-BF16 K check
        let sz = SplitZipKPage::compress(&raw);
        assert!(sz.byte_size() < (n * 2 * 78) / 100);
        let mut dec_full = vec![0u16; n];
        sz.decompress_full(&mut dec_full);
        assert_eq!(raw, dec_full);

        let mut tok_buf = [0u16; KV_HEAD_DIM];
        for tok in [0usize, 1, 73, 128, 255] {
            sz.decompress_token(tok, &mut tok_buf);
            assert_eq!(&raw[tok * KV_HEAD_DIM..(tok + 1) * KV_HEAD_DIM], &tok_buf[..]);
        }

        // 2. Native FP8(g32) K demotion SQNR check (>30 dB!) + fixed-width 544B/tok swap round-trip
        let fp = Fp8KPage::from_splitzip(&sz);
        assert_eq!(fp.byte_size(), 69_632);
        let mut dec_fp = vec![0u16; n];
        fp.decompress_full(&mut dec_fp);
        let mut sig_p = 0.0f64;
        let mut err_p = 0.0f64;
        for i in 0..n {
            let r = bf16_to_f32(raw[i]) as f64;
            let q = bf16_to_f32(dec_fp[i]) as f64;
            sig_p += r * r;
            err_p += (r - q) * (r - q);
        }
        let sqnr_db = 10.0 * (sig_p / err_p.max(1e-30)).log10();
        assert!(sqnr_db > 30.0, "Expected FP8(g32) K SQNR > 30 dB, got {:.2} dB", sqnr_db);

        let page = ArchivedKvPage {
            k: ArchivedK::Fp8(fp),
            v: ArchivedV::Fp8 {
                v_fp8: vec![0x3Cu8; n],
                v_sc: vec![0x3C00u16; KV_PAGE_TOKENS * KV_V_GROUPS],
            },
        };
        let blob = page.serialize_fixed_fp8();
        assert_eq!(blob.len(), SWAP_PAGE_BYTES);
        // Check direct 544B single-token native FP8 slice unpack matches full deserialize!
        let mut k_tok = [0u8; KV_HEAD_DIM];
        let mut ks_tok = [0u16; KV_V_GROUPS];
        let mut v_tok = [0u8; KV_HEAD_DIM];
        let mut s_tok = [0u16; KV_V_GROUPS];
        let tok = 173usize;
        let mut rec = [0u8; SWAP_TOK_BYTES];
        rec.copy_from_slice(&blob[tok * SWAP_TOK_BYTES..(tok + 1) * SWAP_TOK_BYTES]);
        unpack_swap_tok_544_native_fp8(&rec, &mut k_tok, &mut ks_tok, &mut v_tok, &mut s_tok);
        let lut = fp8_e4m3_lut();
        for g in 0..KV_V_GROUPS {
            let sc = half::f16::from_bits(ks_tok[g]).to_f32();
            for j in 0..32 {
                let d = g * 32 + j;
                let got = f32_to_bf16_rn(lut[k_tok[d] as usize] * sc);
                assert_eq!(dec_fp[tok * KV_HEAD_DIM + d], got);
            }
        }
        assert_eq!(&v_tok[..], &vec![0x3Cu8; KV_HEAD_DIM][..]);
        assert_eq!(&s_tok[..], &vec![0x3C00u16; KV_V_GROUPS][..]);

        // 3. Exact INT4_TO_FP8_E4M3_LUT bit-identity + Int4VPage SQNR check (>21 dB!)
        for q in 0..16usize {
            let val = (q as i32 - 8) as f32;
            let got = lut[INT4_TO_FP8_E4M3_LUT[q] as usize];
            assert_eq!(got, val, "INT4_TO_FP8_E4M3_LUT[{}] mismatch: got {}, expected {}", q, got, val);
        }
        let mut v_fp8_src = vec![0u8; n];
        let mut v_sc_src = vec![0u16; KV_PAGE_TOKENS * KV_V_GROUPS];
        for t_i in 0..KV_PAGE_TOKENS {
            for g in 0..KV_V_GROUPS {
                let sc = 0.05f32;
                v_sc_src[t_i * KV_V_GROUPS + g] = half::f16::from_f32(sc).to_bits();
                for j in 0..32 {
                    x ^= x << 13;
                    x ^= x >> 17;
                    x ^= x << 5;
                    let r = ((x as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
                    v_fp8_src[t_i * KV_HEAD_DIM + g * 32 + j] = f32_to_fp8_e4m3(r * 20.0);
                }
            }
        }
        let i4v = Int4VPage::from_fp8(&v_fp8_src, &v_sc_src);
        assert_eq!(i4v.byte_size(), 36_864);
        let mut v_sig = 0.0f64;
        let mut v_err = 0.0f64;
        for t_i in 0..KV_PAGE_TOKENS {
            let mut u_v = [0u8; KV_HEAD_DIM];
            let mut u_s = [0u16; KV_V_GROUPS];
            i4v.unpack_token_to_fp8(t_i, &mut u_v, &mut u_s);
            for g in 0..KV_V_GROUPS {
                let s0 = half::f16::from_bits(v_sc_src[t_i * KV_V_GROUPS + g]).to_f32();
                let s1 = half::f16::from_bits(u_s[g]).to_f32();
                for j in 0..32 {
                    let d = g * 32 + j;
                    let r = (lut[v_fp8_src[t_i * KV_HEAD_DIM + d] as usize] * s0) as f64;
                    let q = (lut[u_v[d] as usize] * s1) as f64;
                    v_sig += r * r;
                    v_err += (r - q) * (r - q);
                }
            }
        }
        let v_sqnr_db = 10.0 * (v_sig / v_err.max(1e-30)).log10();
        assert!(v_sqnr_db > 21.0, "Expected INT4(g32) V SQNR > 21 dB, got {:.2} dB", v_sqnr_db);
    }

    #[test]
    fn coarse_block_dsa_exact_upper_bound_and_needle_recall() {
        // Test 16,384 INT4(g32) keys (1,024 blocks of 16 tokens) including 1 buried single-token needle!
        let n_blocks = 1024usize;
        let n_keys = n_blocks * DSA_COARSE_BLK;
        let mut ram_q4 = vec![0u8; n_keys * DSA_IDX_Q4_BYTES];
        let mut ram_sc = vec![0u16; n_keys * DSA_IDX_GROUPS];
        let mut x: u32 = 0x9E37_79B9;
        let mut next_f = || -> f32 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            ((x as f32) / (u32::MAX as f32)) * 2.0 - 1.0
        };
        let pack_i4_row = |row: &[f32; DSA_IDX_DIM], dst_q4: &mut [u8], dst_sc: &mut [u16]| {
            for g in 0..DSA_IDX_GROUPS {
                let d0 = g * 32;
                let mut amax = 0.0f32;
                for j in 0..32 {
                    amax = amax.max(row[d0 + j].abs());
                }
                let sc = half::f16::from_f32((amax * (1.0 / 7.0)).max(1e-6));
                dst_sc[g] = sc.to_bits();
                let inv = 1.0 / sc.to_f32();
                let b0 = g * 16;
                for p in 0..16 {
                    let q0 = (row[d0 + p * 2] * inv).round().clamp(-7.0, 7.0) as i32 + 8;
                    let q1 = (row[d0 + p * 2 + 1] * inv).round().clamp(-7.0, 7.0) as i32 + 8;
                    dst_q4[b0 + p] = ((q0 as u8) & 0x0F) | (((q1 as u8) & 0x0F) << 4);
                }
            }
        };

        // Generate smoothly-varying clustered keys (realistic adjacent token correlation!)
        let mut base_vec = [0.0f32; DSA_IDX_DIM];
        for t in 0..n_keys {
            if t % 16 == 0 {
                for d in 0..DSA_IDX_DIM {
                    base_vec[d] = next_f();
                }
            }
            let mut row = [0.0f32; DSA_IDX_DIM];
            for d in 0..DSA_IDX_DIM {
                row[d] = base_vec[d] * 0.7 + next_f() * 0.5;
            }
            pack_i4_row(
                &row,
                &mut ram_q4[t * DSA_IDX_Q4_BYTES..(t + 1) * DSA_IDX_Q4_BYTES],
                &mut ram_sc[t * DSA_IDX_GROUPS..(t + 1) * DSA_IDX_GROUPS],
            );
        }

        // Construct a 4-head DSA query + weights (both positive and negative weights!)
        let mut q = [[0.0f32; DSA_IDX_DIM]; 4];
        for h in 0..4 {
            for d in 0..DSA_IDX_DIM {
                q[h][d] = next_f();
            }
        }
        let w = [1.2f32, 0.8f32, -0.3f32, 1.5f32];

        // Bury a single-token NEEDLE at block 583, offset 9 strongly aligned with head 0 & 3!
        let needle_blk = 583usize;
        let needle_pos = needle_blk * DSA_COARSE_BLK + 9;
        let mut needle = [0.0f32; DSA_IDX_DIM];
        for d in 0..DSA_IDX_DIM {
            needle[d] = q[0][d] * 2.5 + q[3][d] * 2.5;
        }
        pack_i4_row(
            &needle,
            &mut ram_q4[needle_pos * DSA_IDX_Q4_BYTES..(needle_pos + 1) * DSA_IDX_Q4_BYTES],
            &mut ram_sc[needle_pos * DSA_IDX_GROUPS..(needle_pos + 1) * DSA_IDX_GROUPS],
        );

        // Build coarse blocks & verify 100% MATHEMATICAL UPPER BOUND on every single token!
        let mut blk_est = Vec::with_capacity(n_blocks);
        let mut exact_scores = Vec::with_capacity(n_keys);
        for b in 0..n_blocks {
            let mut kmin = [0i8; DSA_IDX_DIM];
            let mut kmax = [0i8; DSA_IDX_DIM];
            let bsc = MqaLayerKv::compute_coarse_block_box(&ram_q4, &ram_sc, b, &mut kmin, &mut kmax);

            let mut up = 0.0f32;
            let mut est = 0.0f32;
            for h in 0..4 {
                let mut dm = 0.0f32;
                let mut dr = 0.0f32;
                let mut dv = 0.0f32;
                for d in 0..DSA_IDX_DIM {
                    let mid = 0.5 * ((kmax[d] as f32) + (kmin[d] as f32)) * bsc;
                    let rad = 0.5 * ((kmax[d] as f32) - (kmin[d] as f32)) * bsc;
                    let qr = q[h][d] * rad;
                    dm += q[h][d] * mid;
                    dr += qr.abs();
                    dv += qr * qr;
                }
                let sig = dv.sqrt();
                up += if w[h] >= 0.0 { w[h] * (dm + dr).max(0.0) } else { w[h] * (dm - dr).max(0.0) };
                est += if w[h] >= 0.0 {
                    w[h] * (dm + DSA_COARSE_ALPHA * sig).max(0.0)
                } else {
                    w[h] * (dm - DSA_COARSE_ALPHA * sig).max(0.0)
                };
            }
            blk_est.push((est, up, b));

            for off in 0..DSA_COARSE_BLK {
                let t = b * DSA_COARSE_BLK + off;
                let row = &ram_q4[t * DSA_IDX_Q4_BYTES..(t + 1) * DSA_IDX_Q4_BYTES];
                let scs = &ram_sc[t * DSA_IDX_GROUPS..(t + 1) * DSA_IDX_GROUPS];
                let mut tot = 0.0f32;
                for h in 0..4 {
                    let mut dot = 0.0f32;
                    for g in 0..DSA_IDX_GROUPS {
                        let sc = half::f16::from_bits(scs[g]).to_f32();
                        let b0 = g * 16;
                        let d0 = g * 32;
                        for p in 0..16 {
                            let byte = row[b0 + p];
                            let v0 = ((byte & 0x0F) as i32 - 8) as f32 * sc;
                            let v1 = ((byte >> 4) as i32 - 8) as f32 * sc;
                            dot += q[h][d0 + p * 2] * v0 + q[h][d0 + p * 2 + 1] * v1;
                        }
                    }
                    tot += w[h] * dot.max(0.0);
                }
                // Strict mathematical guarantee: exact score MUST be <= upper bound (+1e-3 f32 rounding)!
                assert!(
                    tot <= up + 1e-3,
                    "Upper bound violated at tok {} (blk {}): exact={} > upper={}",
                    t,
                    b,
                    tot,
                    up
                );
                exact_scores.push((tot, t));
            }
        }

        // Verify needle block is ranked #1 and top-12.5% coarse blocks (128/1024) capture >= 90% of top-64 exact tokens!
        blk_est.sort_by(|a, b| b.0.total_cmp(&a.0));
        let top_blocks: std::collections::HashSet<usize> = blk_est[..128].iter().map(|x| x.2).collect();
        let needle_rank = blk_est.iter().position(|x| x.2 == needle_blk).unwrap();
        assert!(top_blocks.contains(&needle_blk), "Single-token needle block MUST be captured!");

        exact_scores.sort_by(|a, b| b.0.total_cmp(&a.0));
        assert_eq!(exact_scores[0].1, needle_pos);
        let top64_hits = exact_scores[..64]
            .iter()
            .filter(|&&(_, t)| top_blocks.contains(&(t / DSA_COARSE_BLK)))
            .count();
        println!(
            "[CoarseTest] BLK=16: Needle rank = #{}, top-64 recall in top-12.5% blocks = {}/64 ({:.1}%)",
            needle_rank + 1,
            top64_hits,
            top64_hits as f64 / 64.0 * 100.0
        );
        assert!(
            top64_hits >= 58,
            "Expected >= 90% top-64 recall in top-12.5% blocks, got {}/64",
            top64_hits
        );
    }

    #[test]
    fn rewind_to_drops_stale_partial_boundary_page() {
        let cache_dir = std::path::PathBuf::from(".cuda_cache");
        let ctx = match crate::cuda::CudaContext::new(0, include_str!("../kernels/sm120_kernels.cu"), &cache_dir) {
            Ok(c) => c,
            Err(_) => return,
        };
        let swap = KvSwapPool::new(256);
        let mut kv = MqaLayerKv::new(ctx, swap).unwrap();

        // Populate 65 pages (0..=64) so page 0 is evicted & archived into RAM with sentinel 0x3F80 (1.0 bf16).
        let old_k_page = vec![0x3F80u16; KV_PAGE_TOKENS * KV_HEAD_DIM];
        let old_v_page = vec![0x38u8; KV_PAGE_TOKENS * KV_HEAD_DIM];
        let old_s_page = vec![0x3C00u16; KV_PAGE_TOKENS * KV_V_GROUPS];
        kv.prepare_hot_write(0, KV_PAGE_TOKENS).unwrap();
        let old_k_bytes = unsafe {
            std::slice::from_raw_parts(old_k_page.as_ptr() as *const u8, old_k_page.len() * 2)
        };
        let old_s_bytes = unsafe {
            std::slice::from_raw_parts(old_s_page.as_ptr() as *const u8, old_s_page.len() * 2)
        };
        kv.k_hot.copy_from_host_at(0, old_k_bytes).unwrap();
        kv.v_hot_fp8.copy_from_host_at(0, &old_v_page).unwrap();
        kv.v_hot_sc.copy_from_host_at(0, old_s_bytes).unwrap();
        // Force page 0 eviction by writing page 64 (same hot slot 0)
        kv.prepare_hot_write(HOT_KV_PAGES * KV_PAGE_TOKENS, KV_PAGE_TOKENS).unwrap();
        assert!(kv.archived.contains_key(&0), "Page 0 must be archived after hot ring wrap");

        // Rewind mid-page into page 0 (target_len = 100): prefix 0..100 must restore into k_hot,
        // AND stale archived page 0 must be dropped so overwriting 100..256 re-archives fresh data!
        kv.rewind_to(100).unwrap();
        assert_eq!(kv.hot_slot_page[0], 0, "Page 0 must be resident in hot slot 0 after rewind");
        assert!(!kv.archived.contains_key(&0), "Stale archived partial boundary page 0 must be dropped");

        // Overwrite tail [100..256) in hot slot 0 with sentinel 0x4000 (2.0 bf16), then evict page 0 again
        let new_tail = vec![0x4000u16; (KV_PAGE_TOKENS - 100) * KV_HEAD_DIM];
        let new_tail_bytes = unsafe {
            std::slice::from_raw_parts(new_tail.as_ptr() as *const u8, new_tail.len() * 2)
        };
        kv.k_hot.copy_from_host_at(100 * KV_HEAD_DIM * 2, new_tail_bytes).unwrap();
        kv.prepare_hot_write(HOT_KV_PAGES * KV_PAGE_TOKENS, KV_PAGE_TOKENS).unwrap();
        assert!(kv.archived.contains_key(&0), "Updated page 0 must re-archive on next eviction");

        // Verify prefix [0..100) stayed 0x3F80 and overwritten tail [100..256) became 0x4000!
        let mut unpacked = vec![0u16; KV_PAGE_TOKENS * KV_HEAD_DIM];
        match kv.archived.get(&0).unwrap() {
            PageLoc::Ram(p) => p.k.decompress_full(&mut unpacked),
            _ => panic!("Expected page 0 in RAM archive"),
        }
        assert_eq!(unpacked[99 * KV_HEAD_DIM], 0x3F80, "Prefix token 99 must preserve pre-rewind K");
        assert_eq!(unpacked[100 * KV_HEAD_DIM], 0x4000, "Tail token 100 must reflect post-rewind K");
        assert_eq!(unpacked[255 * KV_HEAD_DIM], 0x4000, "Tail token 255 must reflect post-rewind K");
    }
}
