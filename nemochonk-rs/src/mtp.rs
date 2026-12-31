//! Native Hybrid GPU-Trunk + CPU-E8-4bit MTP Speculative Drafter (`mtp_layers.0`).
//!
//! - Keeps `mtp_layers.0` trunk (~68 MB MXFP8) + KV cache (~8 MB) resident on GPU.
//! - Keeps `mtp_experts_e8_2bpw.bin` on disk/OS-cache and caches up to 256 unpacked
//!   4-bit signed E8 experts (3.26 MB each) in Host RAM, executing all 10 active MTP
//!   experts in parallel across Rayon (~1.0-1.5 ms/draft, ZERO VRAM used for MTP experts!).
//! - Reuses the already-resident GPU `output.weight` LM head -> ~3.5 ms total per draft!

use crate::cuda::{CUdeviceptr, CudaContext, CudaEvent, CudaGraphExec, DeviceBuf, PinnedBuf};
use crate::loader::{DecodedTrunkTensor, SweetSpotPack};
use anyhow::{anyhow, bail, Result};
use lru::LruCache;
use rayon::prelude::*;
use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::File;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Instant;

const DIM: usize = 3072;
const LATENT: usize = 768;
const HIDDEN: usize = 4096;

static I4_LUT: [f32; 16] = [
    -8.0, -7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0,
     0.0,  1.0,  2.0,  3.0,  4.0,  5.0,  6.0,  7.0,
];

#[inline]
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x3FF) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            // Subnormal
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            let f_exp = ((e + 127) as u32) << 23;
            f32::from_bits(sign | f_exp | (m << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        let f_exp = (exp + 112) << 23;
        f32::from_bits(sign | f_exp | (mant << 13))
    }
}

#[inline]
fn clamped_relu2(x: f32) -> f32 {
    if x <= 0.0 {
        0.0
    } else {
        let r = 16.0 * (x * 0.0625).tanh();
        r * r
    }
}

/// Unpacked Row-RMS E8 Lattice matrix stored as packed 4-bit signed nibbles (-8..+7)
/// + 1-bit MSB-first coset per 8 weights + FP32 row_scale (rms / alpha).
/// Size: 1.64 MB for w1 (4096x768), 1.63 MB for w2 (768x4096) -> 3.26 MB/expert!
struct E8I4Matrix {
    out_d: usize,
    in_d: usize,
    nibbles: Vec<u8>,   // out_d * (in_d / 2)
    coset: Vec<u8>,     // (out_d * in_d) / 64 (np.packbits MSB-first)
    row_scale: Vec<f32>,// out_d
}

impl E8I4Matrix {
    fn decode_blob(blob: &[u8]) -> Result<Self> {
        if blob.len() < 20 {
            bail!("Truncated E8 blob");
        }
        let out_d = u32::from_le_bytes(blob[0..4].try_into()?) as usize;
        let in_d = u32::from_le_bytes(blob[4..8].try_into()?) as usize;
        let alpha = f32::from_le_bytes(blob[8..12].try_into()?);
        let len_coords = u32::from_le_bytes(blob[12..16].try_into()?) as usize;
        let len_coset = u32::from_le_bytes(blob[16..20].try_into()?) as usize;

        let mut pos = 20usize;
        let rms_bytes = out_d * 2;
        let inv_alpha = 1.0 / alpha;
        let mut row_scale = Vec::with_capacity(out_d);
        for r in 0..out_d {
            let h = u16::from_le_bytes([blob[pos + r * 2], blob[pos + r * 2 + 1]]);
            row_scale.push(f16_to_f32(h) * inv_alpha);
        }
        pos += rms_bytes;

        let n_el = out_d * in_d;
        let q_raw = zstd::bulk::decompress(&blob[pos..pos + len_coords], n_el)?;
        pos += len_coords;
        let coset_bytes = ((n_el / 8) + 7) / 8;
        let coset = zstd::bulk::decompress(&blob[pos..pos + len_coset], coset_bytes + 8)?;

        // Pack pairs of signed int8 coordinates into 4-bit biased nibbles (v + 8 in 0..15)
        let mut nibbles = vec![0u8; n_el / 2];
        for i in 0..(n_el / 2) {
            let a = (q_raw[i * 2] as i8).clamp(-8, 7);
            let b = (q_raw[i * 2 + 1] as i8).clamp(-8, 7);
            nibbles[i] = ((a + 8) as u8) | (((b + 8) as u8) << 4);
        }

        Ok(Self {
            out_d,
            in_d,
            nibbles,
            coset,
            row_scale,
        })
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn gemv_avx2(&self, x: &[f32], x_half_blk: &[f32], out: &mut [f32], apply_relu2: bool) {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;

        let blocks_per_row = self.in_d / 8;
        let nib_stride = self.in_d / 2;
        let shifts = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
        let mask_0f = _mm256_set1_epi32(0x0F);
        let eight = _mm256_set1_epi32(8);
        let x_ptr = x.as_ptr();
        let xh_ptr = x_half_blk.as_ptr();
        let coset_ptr = self.coset.as_ptr();

        for r in 0..self.out_d {
            let nrow_ptr = self.nibbles.as_ptr().add(r * nib_stride);
            let g_base = r * blocks_per_row;
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut coset_acc = 0.0f32;

            // Process 2 blocks (16 weights) per iteration to saturate dual Zen3+ 256-bit FMA pipes!
            let mut b = 0usize;
            while b + 1 < blocks_per_row {
                let w0 = std::ptr::read_unaligned(nrow_ptr.add(b * 4) as *const i32);
                let w1 = std::ptr::read_unaligned(nrow_ptr.add((b + 1) * 4) as *const i32);

                let q0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(w0), shifts), mask_0f),
                    eight,
                ));
                let q1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(w1), shifts), mask_0f),
                    eight,
                ));

                let xv0 = _mm256_loadu_ps(x_ptr.add(b * 8));
                let xv1 = _mm256_loadu_ps(x_ptr.add((b + 1) * 8));
                acc0 = _mm256_fmadd_ps(q0, xv0, acc0);
                acc1 = _mm256_fmadd_ps(q1, xv1, acc1);

                let g0 = g_base + b;
                let g1 = g0 + 1;
                let bit0 = ((*coset_ptr.add(g0 >> 3) >> (7 - (g0 & 7))) & 1) as f32;
                let bit1 = ((*coset_ptr.add(g1 >> 3) >> (7 - (g1 & 7))) & 1) as f32;
                coset_acc += bit0 * *xh_ptr.add(b) + bit1 * *xh_ptr.add(b + 1);
                b += 2;
            }
            if b < blocks_per_row {
                let w0 = std::ptr::read_unaligned(nrow_ptr.add(b * 4) as *const i32);
                let q0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(w0), shifts), mask_0f),
                    eight,
                ));
                let xv0 = _mm256_loadu_ps(x_ptr.add(b * 8));
                acc0 = _mm256_fmadd_ps(q0, xv0, acc0);
                let g0 = g_base + b;
                let bit0 = ((*coset_ptr.add(g0 >> 3) >> (7 - (g0 & 7))) & 1) as f32;
                coset_acc += bit0 * *xh_ptr.add(b);
            }

            // Horizontal sum of 8 floats in (acc0 + acc1)
            let sum256 = _mm256_add_ps(acc0, acc1);
            let hi128 = _mm256_extractf128_ps(sum256, 1);
            let lo128 = _mm256_castps256_ps128(sum256);
            let s128 = _mm_add_ps(lo128, hi128);
            let shuf = _mm_movehdup_ps(s128);
            let sums = _mm_add_ps(s128, shuf);
            let shuf2 = _mm_movehl_ps(sums, sums);
            let dot = _mm_cvtss_f32(_mm_add_ss(sums, shuf2)) + coset_acc;

            let v = dot * *self.row_scale.get_unchecked(r);
            *out.get_unchecked_mut(r) = if apply_relu2 { clamped_relu2(v) } else { v };
        }
    }

    /// Bit-exact sparse AVX2 GEMV skipping all-zero 8-weight blocks (huge speedup on ReLU^2 W2!).
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn gemv_avx2_sparse(&self, x: &[f32], x_half_blk: &[f32], nz_blocks: &[u16], out: &mut [f32]) {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;

        let blocks_per_row = self.in_d / 8;
        let nib_stride = self.in_d / 2;
        let shifts = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
        let mask_0f = _mm256_set1_epi32(0x0F);
        let eight = _mm256_set1_epi32(8);
        let x_ptr = x.as_ptr();
        let xh_ptr = x_half_blk.as_ptr();
        let coset_ptr = self.coset.as_ptr();
        let n_nz = nz_blocks.len();

        for r in 0..self.out_d {
            let nrow_ptr = self.nibbles.as_ptr().add(r * nib_stride);
            let g_base = r * blocks_per_row;
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut coset_acc = 0.0f32;

            let mut idx = 0usize;
            while idx + 1 < n_nz {
                let b0 = *nz_blocks.get_unchecked(idx) as usize;
                let b1 = *nz_blocks.get_unchecked(idx + 1) as usize;
                let w0 = std::ptr::read_unaligned(nrow_ptr.add(b0 * 4) as *const i32);
                let w1 = std::ptr::read_unaligned(nrow_ptr.add(b1 * 4) as *const i32);

                let q0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(w0), shifts), mask_0f),
                    eight,
                ));
                let q1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(w1), shifts), mask_0f),
                    eight,
                ));

                let xv0 = _mm256_loadu_ps(x_ptr.add(b0 * 8));
                let xv1 = _mm256_loadu_ps(x_ptr.add(b1 * 8));
                acc0 = _mm256_fmadd_ps(q0, xv0, acc0);
                acc1 = _mm256_fmadd_ps(q1, xv1, acc1);

                let g0 = g_base + b0;
                let g1 = g_base + b1;
                let bit0 = ((*coset_ptr.add(g0 >> 3) >> (7 - (g0 & 7))) & 1) as f32;
                let bit1 = ((*coset_ptr.add(g1 >> 3) >> (7 - (g1 & 7))) & 1) as f32;
                coset_acc += bit0 * *xh_ptr.add(b0) + bit1 * *xh_ptr.add(b1);
                idx += 2;
            }
            if idx < n_nz {
                let b0 = *nz_blocks.get_unchecked(idx) as usize;
                let w0 = std::ptr::read_unaligned(nrow_ptr.add(b0 * 4) as *const i32);
                let q0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                    _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(w0), shifts), mask_0f),
                    eight,
                ));
                let xv0 = _mm256_loadu_ps(x_ptr.add(b0 * 8));
                acc0 = _mm256_fmadd_ps(q0, xv0, acc0);
                let g0 = g_base + b0;
                let bit0 = ((*coset_ptr.add(g0 >> 3) >> (7 - (g0 & 7))) & 1) as f32;
                coset_acc += bit0 * *xh_ptr.add(b0);
            }

            let sum256 = _mm256_add_ps(acc0, acc1);
            let hi128 = _mm256_extractf128_ps(sum256, 1);
            let lo128 = _mm256_castps256_ps128(sum256);
            let s128 = _mm_add_ps(lo128, hi128);
            let shuf = _mm_movehdup_ps(s128);
            let sums = _mm_add_ps(s128, shuf);
            let shuf2 = _mm_movehl_ps(sums, sums);
            let dot = _mm_cvtss_f32(_mm_add_ss(sums, shuf2)) + coset_acc;
            *out.get_unchecked_mut(r) = dot * *self.row_scale.get_unchecked(r);
        }
    }

    #[inline]
    fn gemv_sparse(&self, x: &[f32], x_half_blk: &[f32], nz_blocks: &[u16], out: &mut [f32]) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            unsafe {
                self.gemv_avx2_sparse(x, x_half_blk, nz_blocks, out);
            }
            return;
        }
        self.gemv(x, x_half_blk, out, false);
    }

    #[inline]
    fn gemv(&self, x: &[f32], x_half_blk: &[f32], out: &mut [f32], apply_relu2: bool) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            unsafe {
                self.gemv_avx2(x, x_half_blk, out, apply_relu2);
            }
            return;
        }
        let blocks_per_row = self.in_d / 8;
        let nib_stride = self.in_d / 2;
        for r in 0..self.out_d {
            let nrow = &self.nibbles[r * nib_stride..(r + 1) * nib_stride];
            let g_base = r * blocks_per_row;
            let mut dot0 = 0.0f32;
            let mut dot1 = 0.0f32;
            let mut dot2 = 0.0f32;
            let mut dot3 = 0.0f32;
            for b in 0..blocks_per_row {
                let nb = unsafe { nrow.get_unchecked(b * 4..b * 4 + 4) };
                let xb = unsafe { x.get_unchecked(b * 8..b * 8 + 8) };
                let b0 = nb[0] as usize;
                let b1 = nb[1] as usize;
                let b2 = nb[2] as usize;
                let b3 = nb[3] as usize;

                dot0 += I4_LUT[b0 & 0xF] * xb[0] + I4_LUT[b0 >> 4] * xb[1];
                dot1 += I4_LUT[b1 & 0xF] * xb[2] + I4_LUT[b1 >> 4] * xb[3];
                dot2 += I4_LUT[b2 & 0xF] * xb[4] + I4_LUT[b2 >> 4] * xb[5];
                dot3 += I4_LUT[b3 & 0xF] * xb[6] + I4_LUT[b3 >> 4] * xb[7];

                let g = g_base + b;
                let bit = unsafe { (*self.coset.get_unchecked(g >> 3) >> (7 - (g & 7))) & 1 };
                dot0 += (bit as f32) * unsafe { *x_half_blk.get_unchecked(b) };
            }
            let v = (dot0 + dot1 + dot2 + dot3) * self.row_scale[r];
            out[r] = if apply_relu2 { clamped_relu2(v) } else { v };
        }
    }
}

struct E8Expert {
    w1: E8I4Matrix, // (4096, 768)
    w2: E8I4Matrix, // (768, 4096)
}

impl E8Expert {
    fn run(&self, z: &[f32; LATENT], z_half_blk: &[f32; LATENT / 8], weight: f32) -> [f32; LATENT] {
        let mut mid = [0.0f32; HIDDEN];
        self.w1.gemv(z, z_half_blk, &mut mid, true);

        let mut mid_half_blk = [0.0f32; HIDDEN / 8];
        let mut nz_blocks = [0u16; HIDDEN / 8];
        let mut n_nz = 0usize;
        for b in 0..(HIDDEN / 8) {
            let s = mid[b * 8] + mid[b * 8 + 1] + mid[b * 8 + 2] + mid[b * 8 + 3]
                  + mid[b * 8 + 4] + mid[b * 8 + 5] + mid[b * 8 + 6] + mid[b * 8 + 7];
            mid_half_blk[b] = 0.5 * s;
            if s > 0.0 {
                nz_blocks[n_nz] = b as u16;
                n_nz += 1;
            }
        }

        let mut out = [0.0f32; LATENT];
        self.w2.gemv_sparse(&mid, &mid_half_blk, &nz_blocks[..n_nz], &mut out);
        for v in &mut out {
            *v *= weight;
        }
        out
    }
}

#[cfg(windows)]
fn pread_exact(file: &File, offset: u64, buf: &mut [u8]) -> Result<()> {
    use std::os::windows::fs::FileExt;
    let mut read_tot = 0usize;
    while read_tot < buf.len() {
        let n = file.seek_read(&mut buf[read_tot..], offset + read_tot as u64)?;
        if n == 0 {
            bail!("Unexpected EOF reading MTP expert at offset {}", offset);
        }
        read_tot += n;
    }
    Ok(())
}

#[cfg(not(windows))]
fn pread_exact(file: &File, offset: u64, buf: &mut [u8]) -> Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, offset)?;
    Ok(())
}

pub struct MtpExpertStore {
    file: File,
    index: Vec<(u64, usize, usize)>,
    preloaded: Option<Vec<E8Expert>>, // When ram_slots >= 512: ALL 512 pre-decoded in RAM (100% hit, 0 ms disk!)
    cache: LruCache<u16, Arc<E8Expert>>,
    pub cache_hits: u64,
    pub cache_misses: u64,
}

impl MtpExpertStore {
    pub fn open(pack: &SweetSpotPack, ram_slots: usize) -> Result<Self> {
        let file = File::open(&pack.mtp_experts_path)?;
        let preloaded = if ram_slots >= 512 {
            // Read entire 1.08 GB file sequentially once (~0.25s) and decode all 512 experts in parallel (~0.9s)!
            let raw_all = std::fs::read(&pack.mtp_experts_path)?;
            let idx_ref = &pack.mtp_expert_index;
            let exps: Result<Vec<E8Expert>> = (0..512usize)
                .into_par_iter()
                .map(|eid| {
                    let (off, l1, l2) = idx_ref[eid];
                    let o = off as usize;
                    let w1 = E8I4Matrix::decode_blob(&raw_all[o..o + l1])?;
                    let w2 = E8I4Matrix::decode_blob(&raw_all[o + l1..o + l1 + l2])?;
                    Ok(E8Expert { w1, w2 })
                })
                .collect();
            Some(exps?)
        } else {
            None
        };
        let cap = NonZeroUsize::new(ram_slots.clamp(32, 512)).unwrap();
        Ok(Self {
            file,
            index: pack.mtp_expert_index.clone(),
            preloaded,
            cache: LruCache::new(cap),
            cache_hits: 0,
            cache_misses: 0,
        })
    }

    pub fn run_10_experts(&mut self, ids10: &[i32; 10], ws10: &[f32; 10], z: &[f32; LATENT]) -> Result<[f32; LATENT]> {
        let mut z_half_blk = [0.0f32; LATENT / 8];
        for b in 0..(LATENT / 8) {
            let s = z[b * 8] + z[b * 8 + 1] + z[b * 8 + 2] + z[b * 8 + 3]
                  + z[b * 8 + 4] + z[b * 8 + 5] + z[b * 8 + 6] + z[b * 8 + 7];
            z_half_blk[b] = 0.5 * s;
        }

        // Fast path: all 512 E8-4bit experts pre-warmed in RAM (100.0% hit, ZERO disk I/O!)
        if let Some(all) = &self.preloaded {
            self.cache_hits += 10;
            let partials: Vec<[f32; LATENT]> = (0..10usize)
                .into_par_iter()
                .map(|i| all[ids10[i] as usize].run(z, &z_half_blk, ws10[i]))
                .collect();
            let mut acc = [0.0f32; LATENT];
            for p in &partials {
                for i in 0..LATENT {
                    acc[i] += p[i];
                }
            }
            return Ok(acc);
        }

        // Fallback LRU path when mtp_ram_slots < 512
        let mut missing: Vec<u16> = Vec::new();
        for &id in ids10 {
            let eid = id as u16;
            if !self.cache.contains(&eid) && !missing.contains(&eid) {
                missing.push(eid);
            }
        }
        if !missing.is_empty() {
            let file_ref = &self.file;
            let idx_ref = &self.index;
            let decoded: Result<Vec<(u16, Arc<E8Expert>)>> = missing
                .par_iter()
                .map(|&eid| {
                    let (off, l1, l2) = idx_ref[eid as usize];
                    let mut raw = vec![0u8; l1 + l2];
                    pread_exact(file_ref, off, &mut raw)?;
                    let w1 = E8I4Matrix::decode_blob(&raw[..l1])?;
                    let w2 = E8I4Matrix::decode_blob(&raw[l1..l1 + l2])?;
                    Ok((eid, Arc::new(E8Expert { w1, w2 })))
                })
                .collect();
            for (eid, exp) in decoded? {
                self.cache.put(eid, exp);
            }
        }

        let mut exps: Vec<(Arc<E8Expert>, f32)> = Vec::with_capacity(10);
        for i in 0..10 {
            let eid = ids10[i] as u16;
            if missing.contains(&eid) {
                self.cache_misses += 1;
            } else {
                self.cache_hits += 1;
            }
            let e = self.cache.get(&eid).unwrap().clone();
            exps.push((e, ws10[i]));
        }

        let partials: Vec<[f32; LATENT]> = exps
            .par_iter()
            .map(|(exp, w)| exp.run(z, &z_half_blk, *w))
            .collect();

        let mut acc = [0.0f32; LATENT];
        for p in &partials {
            for i in 0..LATENT {
                acc[i] += p[i];
            }
        }
        Ok(acc)
    }
}

pub struct GpuMtpMxFp8 {
    pub _rows: usize,
    pub _cols: usize,
    pub data: DeviceBuf,
    pub scales: DeviceBuf,
}

impl GpuMtpMxFp8 {
    fn upload(ctx: &CudaContext, rows: usize, cols: usize, data: &[u8], scales: &[u8]) -> Result<Self> {
        let d = ctx.alloc(data.len())?;
        d.copy_from_host(data)?;
        let s = ctx.alloc(scales.len())?;
        s.copy_from_host(scales)?;
        Ok(Self { _rows: rows, _cols: cols, data: d, scales: s })
    }

    fn upload_concat(ctx: &CudaContext, parts: &[(&[u8], &[u8], usize, usize)]) -> Result<Self> {
        let cols = parts[0].3;
        let rows: usize = parts.iter().map(|p| p.2).sum();
        let d_tot: usize = parts.iter().map(|p| p.0.len()).sum();
        let s_tot: usize = parts.iter().map(|p| p.1.len()).sum();
        let d = ctx.alloc(d_tot)?;
        let s = ctx.alloc(s_tot)?;
        let mut d_off = 0usize;
        let mut s_off = 0usize;
        for (db, sb, _, _) in parts {
            d.copy_from_host_at(d_off, db)?;
            s.copy_from_host_at(s_off, sb)?;
            d_off += db.len();
            s_off += sb.len();
        }
        Ok(Self { _rows: rows, _cols: cols, data: d, scales: s })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum LmHeadRef {
    Raw {
        data: CUdeviceptr,
        scales: CUdeviceptr,
        sc_mode: i32,
        sc_base: u32,
    },
    Huff {
        sm4: CUdeviceptr,
        exp_data: CUdeviceptr,
        row_offs: CUdeviceptr,
        scales: CUdeviceptr,
    },
    E3Flip {
        w7: CUdeviceptr,
        flip: CUdeviceptr,
        row_offs: CUdeviceptr,
        scales: CUdeviceptr,
        sc_mode: i32,
        sc_base: u32,
    },
}

pub struct MtpDrafter {
    ctx: Arc<CudaContext>,
    pub experts: MtpExpertStore,

    // Resident GPU weights (~68 MB MXFP8 + 8 MB KV cache)
    norm_e: DeviceBuf,
    norm_h: DeviceBuf,
    mtp_norm: DeviceBuf,
    mtp_linear: GpuMtpMxFp8,   // (3072, 6144)
    sc_pre_norm: DeviceBuf,
    attn_norm: DeviceBuf,
    ffn_norm: DeviceBuf,
    w_qkv: GpuMtpMxFp8,        // (4608, 3072) = [wq(4096), wk(256), wv(256)]
    wo: GpuMtpMxFp8,           // (3072, 4096)
    w_gate_down: GpuMtpMxFp8,  // (1280, 3072) = [gate(512), down_proj(768)]
    router_bias: DeviceBuf,    // (512,) f32
    exp_norm: DeviceBuf,       // (768,) bf16
    up_proj: GpuMtpMxFp8,      // (3072, 768)
    shared_w1: GpuMtpMxFp8,    // (4096, 3072)
    shared_w2: GpuMtpMxFp8,    // (3072, 4096)
    pub k_cache: DeviceBuf,    // (max_seq_len, 256) bf16
    pub v_cache: DeviceBuf,    // (max_seq_len, 256) bf16

    // Dedicated MTP scratch buffers (supports batched KV sync up to 128 tokens!)
    pub d_h_prev: DeviceBuf,   // (3072,) bf16 — current conditioning hidden state
    d_x16_tmp: DeviceBuf,      // (3072,) f16 scaled by 0.125 for zero-sync L1-X16 lm_head!
    d_emb_batch: DeviceBuf,    // (128, 3072) bf16
    d_fused: DeviceBuf,        // (128, 6144) bf16
    d_h_mtp: DeviceBuf,        // (128, 3072) bf16
    d_h_post: DeviceBuf,       // (3072,) bf16
    d_tmp1: DeviceBuf,         // (128, 3072) bf16
    d_tmp2: DeviceBuf,         // (3072,) bf16
    d_tmp3: DeviceBuf,         // (3072,) bf16
    d_qkv: DeviceBuf,          // (4608,) bf16
    d_kv_only: DeviceBuf,      // (128, 512) bf16
    d_mqa_out: DeviceBuf,      // (4096,) bf16
    d_gd: DeviceBuf,           // (1280,) bf16
    d_sh_h: DeviceBuf,         // (4096,) bf16
    d_ids10: DeviceBuf,        // 10 * 4B
    d_ws10: DeviceBuf,         // 10 * 4B
    d_acc: DeviceBuf,          // 768 * 4B
    d_normed: DeviceBuf,       // 768 * 2B
    h_rt_pin: PinnedBuf,       // 40 + 40 + 1536 = 1616 B pinned
    h_acc_pin: PinnedBuf,      // 3072 B pinned
    h_emb_pin: PinnedBuf,      // 128 * 3072 * 2 B pinned
    d_mtp_pos: DeviceBuf,      // 4 B (i32) for static CUDA-Graph MQA!
    h_mtp_pos_pin: PinnedBuf,  // 4 B pinned (i32)
    ev_router_ready: CudaEvent,// wakes CPU for E8 while GPU runs Stage 1B (MQA+Shared) in parallel!
    cuda_graphs: bool,
    pub vocab_limit: usize,
    g_stage1a: Option<CudaGraphExec>,
    g_stage1b: Option<CudaGraphExec>,
    g_stage2: Option<(CUdeviceptr, CudaGraphExec)>,

    pub mtp_pos: usize,
    pub total_drafts: u64,
    pub total_accepted: u64,
    pub total_steps: u64,
    pub tree_forks: u64,
    pub tree_fork_hits: u64,
    pub draft_ms: f64,
}

impl MtpDrafter {
    pub fn load(
        ctx: Arc<CudaContext>,
        pack: &SweetSpotPack,
        raw_trunk: &mut HashMap<String, DecodedTrunkTensor>,
        max_seq_len: usize,
        mtp_ram_slots: usize,
        cuda_graphs: bool,
        vocab_limit: usize,
    ) -> Result<Self> {
        let take_raw = |map: &mut HashMap<String, DecodedTrunkTensor>, k: &str| -> Result<Vec<u8>> {
            match map.remove(k).ok_or_else(|| anyhow!("Missing MTP trunk key {}", k))? {
                DecodedTrunkTensor::Raw { bytes, .. } => Ok(bytes),
                _ => Err(anyhow!("Expected raw tensor for {}", k)),
            }
        };
        let take_mx = |map: &mut HashMap<String, DecodedTrunkTensor>, k: &str| -> Result<(usize, usize, Vec<u8>, Vec<u8>)> {
            match map.remove(k).ok_or_else(|| anyhow!("Missing MTP trunk key {}", k))? {
                DecodedTrunkTensor::MxFp8 { rows, cols, data, scales } => Ok((rows, cols, data, scales)),
                _ => Err(anyhow!("Expected mxfp8 tensor for {}", k)),
            }
        };
        let upload_raw = |map: &mut HashMap<String, DecodedTrunkTensor>, k: &str| -> Result<DeviceBuf> {
            let b = take_raw(map, k)?;
            let d = ctx.alloc(b.len())?;
            d.copy_from_host(&b)?;
            Ok(d)
        };

        let norm_e = upload_raw(raw_trunk, "mtp_norm_e.weight")?;
        let norm_h = upload_raw(raw_trunk, "mtp_norm_h.weight")?;
        let mtp_norm = upload_raw(raw_trunk, "mtp_norm.weight")?;
        let (ml_r, ml_c, ml_d, ml_s) = take_mx(raw_trunk, "mtp_linear.weight")?;
        let mtp_linear = GpuMtpMxFp8::upload(&ctx, ml_r, ml_c, &ml_d, &ml_s)?;

        let p = "mtp_layers.0";
        let sc_pre_norm = upload_raw(raw_trunk, &format!("{}.shortcut_moe_pre_norm.weight", p))?;
        let attn_norm = upload_raw(raw_trunk, &format!("{}.attention_norm.weight", p))?;
        let ffn_norm = upload_raw(raw_trunk, &format!("{}.ffn_norm.weight", p))?;

        let (r1, c1, d1, s1) = take_mx(raw_trunk, &format!("{}.attention.wq.weight", p))?;
        let (r2, c2, d2, s2) = take_mx(raw_trunk, &format!("{}.attention.wk.weight", p))?;
        let (r3, c3, d3, s3) = take_mx(raw_trunk, &format!("{}.attention.wv.weight", p))?;
        let w_qkv = GpuMtpMxFp8::upload_concat(&ctx, &[(&d1, &s1, r1, c1), (&d2, &s2, r2, c2), (&d3, &s3, r3, c3)])?;
        let (ro, co, do_, so) = take_mx(raw_trunk, &format!("{}.attention.wo.weight", p))?;
        let wo = GpuMtpMxFp8::upload(&ctx, ro, co, &do_, &so)?;

        let (rg, cg, dg, sg) = take_mx(raw_trunk, &format!("{}.gate.weight", p))?;
        let (rd, cd, dd, sd) = take_mx(raw_trunk, &format!("{}.routed_expert_down_proj.weight", p))?;
        let w_gate_down = GpuMtpMxFp8::upload_concat(&ctx, &[(&dg, &sg, rg, cg), (&dd, &sd, rd, cd)])?;
        let router_bias = upload_raw(raw_trunk, &format!("{}.router_biases", p))?;
        let exp_norm = upload_raw(raw_trunk, &format!("{}.routed_expert_norm.weight", p))?;
        let (ru, cu, du, su) = take_mx(raw_trunk, &format!("{}.routed_expert_up_proj.weight", p))?;
        let up_proj = GpuMtpMxFp8::upload(&ctx, ru, cu, &du, &su)?;
        let (rs1, cs1, ds1, ss1) = take_mx(raw_trunk, &format!("{}.shared_experts.w1.weight", p))?;
        let (rs2, cs2, ds2, ss2) = take_mx(raw_trunk, &format!("{}.shared_experts.w2.weight", p))?;
        let shared_w1 = GpuMtpMxFp8::upload(&ctx, rs1, cs1, &ds1, &ss1)?;
        let shared_w2 = GpuMtpMxFp8::upload(&ctx, rs2, cs2, &ds2, &ss2)?;

        // Fixed 8,192-token sliding ring KV cache (8 MB constant VRAM whether context is 8K or 1,048,576!)
        let _ = max_seq_len;
        let k_cache = ctx.alloc(crate::kv_cache::MTP_KV_WINDOW * 256 * 2)?;
        let v_cache = ctx.alloc(crate::kv_cache::MTP_KV_WINDOW * 256 * 2)?;
        let experts = MtpExpertStore::open(pack, mtp_ram_slots)?;

        Ok(Self {
            d_h_prev: ctx.alloc(DIM * 2)?,
            d_x16_tmp: ctx.alloc(DIM * 2)?,
            d_emb_batch: ctx.alloc(128 * DIM * 2)?,
            d_fused: ctx.alloc(128 * 6144 * 2)?,
            d_h_mtp: ctx.alloc(128 * DIM * 2)?,
            d_h_post: ctx.alloc(DIM * 2)?,
            d_tmp1: ctx.alloc(128 * DIM * 2)?,
            d_tmp2: ctx.alloc(DIM * 2)?,
            d_tmp3: ctx.alloc(DIM * 2)?,
            d_qkv: ctx.alloc(4608 * 2)?,
            d_kv_only: ctx.alloc(128 * 512 * 2)?,
            d_mqa_out: ctx.alloc(4096 * 2)?,
            d_gd: ctx.alloc(1280 * 2)?,
            d_sh_h: ctx.alloc(4096 * 2)?,
            d_ids10: ctx.alloc(10 * 4)?,
            d_ws10: ctx.alloc(10 * 4)?,
            d_acc: ctx.alloc(LATENT * 4)?,
            d_normed: ctx.alloc(LATENT * 2)?,
            h_rt_pin: ctx.alloc_pinned(40 + 40 + LATENT * 2)?,
            h_acc_pin: ctx.alloc_pinned(LATENT * 4)?,
            h_emb_pin: ctx.alloc_pinned(128 * DIM * 2)?,
            d_mtp_pos: ctx.alloc(4)?,
            h_mtp_pos_pin: ctx.alloc_pinned(4)?,
            ev_router_ready: ctx.create_event()?,
            cuda_graphs,
            vocab_limit,
            g_stage1a: None,
            g_stage1b: None,
            g_stage2: None,
            ctx,
            experts,
            norm_e,
            norm_h,
            mtp_norm,
            mtp_linear,
            sc_pre_norm,
            attn_norm,
            ffn_norm,
            w_qkv,
            wo,
            w_gate_down,
            router_bias,
            exp_norm,
            up_proj,
            shared_w1,
            shared_w2,
            k_cache,
            v_cache,
            mtp_pos: 0,
            total_drafts: 0,
            total_accepted: 0,
            total_steps: 0,
            tree_forks: 0,
            tree_fork_hits: 0,
            draft_ms: 0.0,
        })
    }

    pub fn reset_state(&mut self) {
        self.mtp_pos = 0;
    }

    pub fn reset_stats(&mut self) {
        self.total_drafts = 0;
        self.total_accepted = 0;
        self.total_steps = 0;
        self.tree_forks = 0;
        self.tree_fork_hits = 0;
        self.draft_ms = 0.0;
    }

    pub fn stats_summary(&self) -> String {
        let acc_rate = if self.total_drafts > 0 {
            self.total_accepted as f64 / self.total_drafts as f64 * 100.0
        } else {
            0.0
        };
        let avg_tok = if self.total_steps > 0 {
            (self.total_accepted + self.total_steps) as f64 / self.total_steps as f64
        } else {
            1.0
        };
        let fork_str = if self.tree_forks > 0 {
            format!(
                " | TreeFork={}/{} ({:.0}%)",
                self.tree_fork_hits,
                self.tree_forks,
                self.tree_fork_hits as f64 / self.tree_forks as f64 * 100.0
            )
        } else {
            String::new()
        };
        format!(
            "MTP: accept={}/{} ({:.1}%) | {:.2} tok/step | draft={:.2} ms/step | E8-RAM-hit={:.1}%{}",
            self.total_accepted,
            self.total_drafts,
            acc_rate,
            avg_tok,
            self.draft_ms / self.total_steps.max(1) as f64,
            self.experts.cache_hits as f64 / (self.experts.cache_hits + self.experts.cache_misses).max(1) as f64 * 100.0,
            fork_str,
        )
    }

    #[inline]
    fn launch_mxfp8_ptr(
        &self,
        x: CUdeviceptr,
        w_data: CUdeviceptr,
        w_scales: CUdeviceptr,
        rows: usize,
        cols: usize,
        out: CUdeviceptr,
        m: usize,
        relu2: bool,
    ) -> Result<()> {
        let mut x_p = x;
        let mut w_p = w_data;
        let mut s_p = w_scales;
        let mut o_p = out;
        let mut n_i = rows as i32;
        let mut k_i = cols as i32;
        let mut r_i = if relu2 { 1i32 } else { 0i32 };
        let grid_n = ((rows + 3) / 4) as u32;
        unsafe {
            if m == 1 {
                let mut args: [*mut c_void; 7] = [
                    &mut x_p as *mut _ as *mut c_void,
                    &mut w_p as *mut _ as *mut c_void,
                    &mut s_p as *mut _ as *mut c_void,
                    &mut o_p as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut r_i as *mut _ as *mut c_void,
                ];
                self.ctx.launch(self.ctx.k.mxfp8_gemv, (grid_n, 1, 1), (128, 1, 1), 0, self.ctx.compute_stream, &mut args)
            } else if (cols & 63) == 0 && (m >= 16 || (m >= 8 && rows >= 2048 && rows <= 4608)) {
                let mut m_i = m as i32;
                let grid_m = ((m + 31) / 32) as u32;
                let grid_n64 = ((rows + 63) / 64) as u32;
                let mut args: [*mut c_void; 8] = [
                    &mut x_p as *mut _ as *mut c_void,
                    &mut w_p as *mut _ as *mut c_void,
                    &mut s_p as *mut _ as *mut c_void,
                    &mut o_p as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut r_i as *mut _ as *mut c_void,
                ];
                self.ctx.launch(self.ctx.k.mxfp8_gemm_tc32_l2, (grid_m, grid_n64, 1), (128, 1, 1), 0, self.ctx.compute_stream, &mut args)
            } else {
                let mut m_i = m as i32;
                let grid_m = ((m + 7) / 8) as u32;
                let mut args: [*mut c_void; 8] = [
                    &mut x_p as *mut _ as *mut c_void,
                    &mut w_p as *mut _ as *mut c_void,
                    &mut s_p as *mut _ as *mut c_void,
                    &mut o_p as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut r_i as *mut _ as *mut c_void,
                ];
                self.ctx.launch(self.ctx.k.mxfp8_gemm_prefill, (grid_n, grid_m, 1), (128, 1, 1), 0, self.ctx.compute_stream, &mut args)
            }
        }
    }

    /// Fast KV-only cache sync for `count` pairs `(emb[i], h_final[i])` at `start_pos..start_pos+count`!
    /// Touches ZERO MTP experts and runs in <0.1 ms for 1-3 tokens, <0.5 ms for 71 prompt tokens!
    pub fn sync_kv_only(
        &mut self,
        emb_bf16_host: &[u16], // count * 3072
        h_final_gpu: CUdeviceptr, // (count, 3072) bf16
        start_pos: usize,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        assert!(count <= 128 && emb_bf16_host.len() == count * DIM);
        let st = self.ctx.compute_stream;

        let nbytes = count * DIM * 2;
        unsafe {
            std::ptr::copy_nonoverlapping(emb_bf16_host.as_ptr() as *const u8, self.h_emb_pin.ptr, nbytes);
        }
        self.d_emb_batch.copy_from_host_async_at(0, self.h_emb_pin.ptr, nbytes, st)?;

        // 1. Fuse norm_e(emb) + norm_h(h_final) -> d_fused (count, 6144)
        let mut ep = self.d_emb_batch.ptr;
        let mut hp = h_final_gpu;
        let mut ne = self.norm_e.ptr;
        let mut nh = self.norm_h.ptr;
        let mut fp = self.d_fused.ptr;
        let mut a_fuse: [*mut c_void; 5] = [
            &mut ep as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut fp as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch(self.ctx.k.mtp_fuse_norm, (count as u32, 1, 1), (256, 1, 1), 0, st, &mut a_fuse)?; }

        // 2. mtp_linear -> d_h_mtp (count, 3072)
        self.launch_mxfp8_ptr(
            self.d_fused.ptr,
            self.mtp_linear.data.ptr,
            self.mtp_linear.scales.ptr,
            3072,
            6144,
            self.d_h_mtp.ptr,
            count,
            false,
        )?;

        // 3. attention_norm -> d_tmp1 (count, 3072)
        let mut hm = self.d_h_mtp.ptr;
        let mut an = self.attn_norm.ptr;
        let mut t1 = self.d_tmp1.ptr;
        let mut d_i = DIM as i32;
        let mut a_rn: [*mut c_void; 4] = [
            &mut hm as *mut _ as *mut c_void,
            &mut an as *mut _ as *mut c_void,
            &mut t1 as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch(self.ctx.k.rms_norm_bf16_in, (count as u32, 1, 1), (256, 1, 1), 0, st, &mut a_rn)?; }

        // 4. Project ONLY wk+wv (512 rows at row offset 4096 of w_qkv!) -> d_kv_only (count, 512)
        let kv_data_ptr = self.w_qkv.data.byte_ptr(4096 * DIM);
        let kv_scale_ptr = self.w_qkv.scales.byte_ptr(4096 * (DIM / 32));
        self.launch_mxfp8_ptr(self.d_tmp1.ptr, kv_data_ptr, kv_scale_ptr, 512, DIM, self.d_kv_only.ptr, count, false)?;

        // 5. Write directly to 8192-token ring k_cache & v_cache at (start_pos..start_pos+count) & 8191!
        let mut kvp = self.d_kv_only.ptr;
        let mut kc = self.k_cache.ptr;
        let mut vc = self.v_cache.ptr;
        let mut sp = start_pos as i32;
        let mut wmask = (crate::kv_cache::MTP_KV_WINDOW - 1) as i32;
        let mut a_wr: [*mut c_void; 5] = [
            &mut kvp as *mut _ as *mut c_void,
            &mut kc as *mut _ as *mut c_void,
            &mut vc as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut wmask as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch(self.ctx.k.mqa_kv_write_ring, (count as u32, 1, 1), (256, 1, 1), 0, st, &mut a_wr)?; }
        Ok(())
    }

    fn record_stage1a(&self) -> Result<()> {
        let st = self.ctx.compute_stream;
        self.d_emb_batch.copy_from_host_async_at(0, self.h_emb_pin.ptr, DIM * 2, st)?;
        self.d_mtp_pos.copy_from_host_async_at(0, self.h_mtp_pos_pin.ptr, 4, st)?;

        // 1. Fuse norm_e(emb) + norm_h(d_h_prev) -> d_fused (6144) -> mtp_linear -> d_h_mtp (3072)
        let mut ep = self.d_emb_batch.ptr;
        let mut hp = self.d_h_prev.ptr;
        let mut ne = self.norm_e.ptr;
        let mut nh = self.norm_h.ptr;
        let mut fp = self.d_fused.ptr;
        let mut a_fuse: [*mut c_void; 5] = [
            &mut ep as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut fp as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch(self.ctx.k.mtp_fuse_norm, (1, 1, 1), (256, 1, 1), 0, st, &mut a_fuse)?; }

        self.launch_mxfp8_ptr(
            self.d_fused.ptr,
            self.mtp_linear.data.ptr,
            self.mtp_linear.scales.ptr,
            3072,
            6144,
            self.d_h_mtp.ptr,
            1,
            false,
        )?;

        // 2. Shortcut-MoE pre-norm + gate_down + router top-10 (runs BEFORE MQA!)
        let mut hm = self.d_h_mtp.ptr;
        let mut sn = self.sc_pre_norm.ptr;
        let mut t1 = self.d_tmp1.ptr;
        let mut d_i = DIM as i32;
        let mut a_sc: [*mut c_void; 4] = [
            &mut hm as *mut _ as *mut c_void,
            &mut sn as *mut _ as *mut c_void,
            &mut t1 as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch(self.ctx.k.rms_norm_bf16_in, (1, 1, 1), (256, 1, 1), 0, st, &mut a_sc)?; }

        self.launch_mxfp8_ptr(
            self.d_tmp1.ptr,
            self.w_gate_down.data.ptr,
            self.w_gate_down.scales.ptr,
            1280,
            DIM,
            self.d_gd.ptr,
            1,
            false,
        )?;

        let mut gdp = self.d_gd.ptr;
        let mut rbp = self.router_bias.ptr;
        let mut oip = self.d_ids10.ptr;
        let mut owp = self.d_ws10.ptr;
        let mut a_rt: [*mut c_void; 4] = [
            &mut gdp as *mut _ as *mut c_void,
            &mut rbp as *mut _ as *mut c_void,
            &mut oip as *mut _ as *mut c_void,
            &mut owp as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch(self.ctx.k.router_topk10_batch, (1, 1, 1), (512, 1, 1), 0, st, &mut a_rt)?; }

        // Copy ids10(40B) + ws10(40B) + latent z(1536B) to pinned host
        let rpin = self.h_rt_pin.ptr;
        unsafe {
            self.d_ids10.copy_to_host_async_at(0, rpin, 40, st)?;
            self.d_ws10.copy_to_host_async_at(0, rpin.add(40), 40, st)?;
            self.d_gd.copy_to_host_async_at(512 * 2, rpin.add(80), LATENT * 2, st)?;
        }
        Ok(())
    }

    fn record_stage1b(&self) -> Result<()> {
        let st = self.ctx.compute_stream;
        let mut hm = self.d_h_mtp.ptr;
        let mut an = self.attn_norm.ptr;
        let mut t1 = self.d_tmp1.ptr;
        let mut d_i = DIM as i32;
        let mut a_an: [*mut c_void; 4] = [
            &mut hm as *mut _ as *mut c_void,
            &mut an as *mut _ as *mut c_void,
            &mut t1 as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch(self.ctx.k.rms_norm_bf16_in, (1, 1, 1), (256, 1, 1), 0, st, &mut a_an)?; }
        self.launch_mxfp8_ptr(self.d_tmp1.ptr, self.w_qkv.data.ptr, self.w_qkv.scales.ptr, 4608, DIM, self.d_qkv.ptr, 1, false)?;

        let mut qkvp = self.d_qkv.ptr;
        let mut kc = self.k_cache.ptr;
        let mut vc = self.v_cache.ptr;
        let mut mo = self.d_mqa_out.ptr;
        let mut dpos_p = self.d_mtp_pos.ptr;
        let mut win_sz = crate::kv_cache::MTP_KV_WINDOW as i32;
        let mut a_mqa: [*mut c_void; 6] = [
            &mut qkvp as *mut _ as *mut c_void,
            &mut kc as *mut _ as *mut c_void,
            &mut vc as *mut _ as *mut c_void,
            &mut mo as *mut _ as *mut c_void,
            &mut dpos_p as *mut _ as *mut c_void,
            &mut win_sz as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch(self.ctx.k.mqa_attn_tiled_ring_dpos, (2, 1, 1), (256, 1, 1), 0, st, &mut a_mqa)?; }

        self.launch_mxfp8_ptr(self.d_mqa_out.ptr, self.wo.data.ptr, self.wo.scales.ptr, DIM, 4096, self.d_tmp2.ptr, 1, false)?;

        // h_post = h_mtp + attn_out
        let mut t2 = self.d_tmp2.ptr;
        let mut hpost = self.d_h_post.ptr;
        let mut a_add: [*mut c_void; 4] = [
            &mut hm as *mut _ as *mut c_void,
            &mut t2 as *mut _ as *mut c_void,
            &mut hpost as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch(self.ctx.k.add_bf16, (((DIM + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, st, &mut a_add)?; }

        // shared_in = RMSNorm(h_post, ffn_norm) -> shared_w1(relu2) -> shared_w2 -> d_tmp2
        let mut fn_p = self.ffn_norm.ptr;
        let mut a_fn: [*mut c_void; 4] = [
            &mut hpost as *mut _ as *mut c_void,
            &mut fn_p as *mut _ as *mut c_void,
            &mut t1 as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch(self.ctx.k.rms_norm_bf16_in, (1, 1, 1), (256, 1, 1), 0, st, &mut a_fn)?; }
        self.launch_mxfp8_ptr(self.d_tmp1.ptr, self.shared_w1.data.ptr, self.shared_w1.scales.ptr, 4096, DIM, self.d_sh_h.ptr, 1, true)?;
        self.launch_mxfp8_ptr(self.d_sh_h.ptr, self.shared_w2.data.ptr, self.shared_w2.scales.ptr, DIM, 4096, self.d_tmp2.ptr, 1, false)?;
        Ok(())
    }

    fn record_stage2(
        &self,
        lm_head: LmHeadRef,
        logits_out_gpu: CUdeviceptr,
    ) -> Result<()> {
        let st = self.ctx.compute_stream;
        self.d_acc.copy_from_host_async_at(0, self.h_acc_pin.ptr, LATENT * 4, st)?;

        let mut accp = self.d_acc.ptr;
        let mut enp = self.exp_norm.ptr;
        let mut mnp = self.d_normed.ptr;
        let mut d768 = LATENT as i32;
        let mut a_en: [*mut c_void; 4] = [
            &mut accp as *mut _ as *mut c_void,
            &mut enp as *mut _ as *mut c_void,
            &mut mnp as *mut _ as *mut c_void,
            &mut d768 as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch(self.ctx.k.rms_norm_bf16, (1, 1, 1), (256, 1, 1), 0, st, &mut a_en)?; }

        self.launch_mxfp8_ptr(self.d_normed.ptr, self.up_proj.data.ptr, self.up_proj.scales.ptr, DIM, LATENT, self.d_tmp3.ptr, 1, false)?;

        let mut hpost = self.d_h_post.ptr;
        let mut r_out = self.d_tmp3.ptr;
        let mut s_out = self.d_tmp2.ptr;
        let mut mn = self.mtp_norm.ptr;
        let mut hout = self.d_h_prev.ptr;
        let mut a_res: [*mut c_void; 5] = [
            &mut hpost as *mut _ as *mut c_void,
            &mut r_out as *mut _ as *mut c_void,
            &mut s_out as *mut _ as *mut c_void,
            &mut mn as *mut _ as *mut c_void,
            &mut hout as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx.launch(self.ctx.k.mtp_residual_norm, (1, 1, 1), (256, 1, 1), 0, st, &mut a_res)?; }

        let vlen = self.vocab_limit;
        match lm_head {
            LmHeadRef::Raw { data, scales, sc_mode, sc_base } => {
                let mut x_in = self.d_h_prev.ptr;
                let mut x16 = self.d_x16_tmp.ptr;
                let mut nel = DIM as i32;
                let mut cargs: [*mut c_void; 3] = [
                    &mut x_in as *mut _ as *mut c_void,
                    &mut x16 as *mut _ as *mut c_void,
                    &mut nel as *mut _ as *mut c_void,
                ];
                let cgrid = ((DIM + 511) / 512) as u32;
                unsafe {
                    self.ctx.launch(self.ctx.k.bf16_to_f16_scaled, (cgrid, 1, 1), (256, 1, 1), 0, st, &mut cargs)?;
                }
                let mut w_p = data;
                let mut sc_p = scales;
                let mut o_p = logits_out_gpu;
                let mut n_i = vlen as i32;
                let mut k_i = DIM as i32;
                let mut r_i = 0i32;
                let mut sm_i = sc_mode;
                let mut sb_u = sc_base;
                let grid_n = ((vlen + 3) / 4) as u32;
                let mut args: [*mut c_void; 9] = [
                    &mut x16 as *mut _ as *mut c_void,
                    &mut w_p as *mut _ as *mut c_void,
                    &mut sc_p as *mut _ as *mut c_void,
                    &mut o_p as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut r_i as *mut _ as *mut c_void,
                    &mut sm_i as *mut _ as *mut c_void,
                    &mut sb_u as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.ctx.launch(self.ctx.k.mxfp8_nosync_m1, (grid_n, 1, 1), (128, 1, 1), 0, st, &mut args)?;
                }
            }
            LmHeadRef::E3Flip { w7, flip, row_offs, scales, sc_mode, sc_base } => {
                let mut x_in = self.d_h_prev.ptr;
                let mut x16 = self.d_x16_tmp.ptr;
                let mut nel = DIM as i32;
                let mut cargs: [*mut c_void; 3] = [
                    &mut x_in as *mut _ as *mut c_void,
                    &mut x16 as *mut _ as *mut c_void,
                    &mut nel as *mut _ as *mut c_void,
                ];
                let cgrid = ((DIM + 511) / 512) as u32;
                unsafe {
                    self.ctx.launch(self.ctx.k.bf16_to_f16_scaled, (cgrid, 1, 1), (256, 1, 1), 0, st, &mut cargs)?;
                }
                let mut w7_p = w7;
                let mut fl_p = flip;
                let mut ro_p = row_offs;
                let mut sc_p = scales;
                let mut o_p = logits_out_gpu;
                let mut n_i = vlen as i32;
                let mut k_i = DIM as i32;
                let mut r_i = 0i32;
                let mut sm_i = sc_mode;
                let mut sb_u = sc_base;
                let grid_n = ((vlen + 3) / 4) as u32;
                let mut args: [*mut c_void; 11] = [
                    &mut x16 as *mut _ as *mut c_void,
                    &mut w7_p as *mut _ as *mut c_void,
                    &mut fl_p as *mut _ as *mut c_void,
                    &mut ro_p as *mut _ as *mut c_void,
                    &mut sc_p as *mut _ as *mut c_void,
                    &mut o_p as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut r_i as *mut _ as *mut c_void,
                    &mut sm_i as *mut _ as *mut c_void,
                    &mut sb_u as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.ctx.launch(self.ctx.k.e3flip_nosync_m1, (grid_n, 1, 1), (128, 1, 1), 0, st, &mut args)?;
                }
            }
            LmHeadRef::Huff { sm4, exp_data, row_offs, scales } => {
                let mut x_p = self.d_h_prev.ptr;
                let mut sm_p = sm4;
                let mut ex_p = exp_data;
                let mut ro_p = row_offs;
                let mut sc_p = scales;
                let mut o_p = logits_out_gpu;
                let mut m_i = 1i32;
                let mut n_i = vlen as i32;
                let mut k_i = DIM as i32;
                let mut r_i = 0i32;
                let grid_n = ((vlen + 3) / 4) as u32;
                let mut args: [*mut c_void; 10] = [
                    &mut x_p as *mut _ as *mut c_void,
                    &mut sm_p as *mut _ as *mut c_void,
                    &mut ex_p as *mut _ as *mut c_void,
                    &mut ro_p as *mut _ as *mut c_void,
                    &mut sc_p as *mut _ as *mut c_void,
                    &mut o_p as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                    &mut k_i as *mut _ as *mut c_void,
                    &mut r_i as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.ctx.launch(self.ctx.k.huff_mxfp8_gemm, (grid_n, 1, 1), (128, 1, 1), 0, st, &mut args)?;
                }
            }
        }
        Ok(())
    }

    /// Run ONE MTP draft step using `emb_bf16` (for last token) and `self.d_h_prev` (on GPU),
    /// producing `logits_out_gpu` (`vocab_limit` bf16 via shared GPU `lm_head`) and advancing `self.d_h_prev` & `self.mtp_pos`!
    pub fn step_one_draft(
        &mut self,
        emb_bf16_host: &[u16], // 3072
        lm_head: LmHeadRef,
        logits_out_gpu: CUdeviceptr,
    ) -> Result<()> {
        let t0 = Instant::now();
        let st = self.ctx.compute_stream;
        unsafe {
            std::ptr::copy_nonoverlapping(emb_bf16_host.as_ptr() as *const u8, self.h_emb_pin.ptr, DIM * 2);
            *(self.h_mtp_pos_pin.ptr as *mut i32) = self.mtp_pos as i32;
        }

        // 1A. Launch CUDA-Graphed Router + D2H, record ev_router_ready!
        if self.cuda_graphs {
            if let Some(g) = &self.g_stage1a {
                g.launch(st)?;
            } else {
                let g = self.ctx.capture_graph(st, || self.record_stage1a())?;
                g.launch(st)?;
                self.g_stage1a = Some(g);
            }
        } else {
            self.record_stage1a()?;
        }
        self.ev_router_ready.record(st)?;

        // 1B. Launch CUDA-Graphed MQA + Shared Expert IMMEDIATELY (runs on GPU in parallel with CPU E8!)
        if self.cuda_graphs {
            if let Some(g) = &self.g_stage1b {
                g.launch(st)?;
            } else {
                let g = self.ctx.capture_graph(st, || self.record_stage1b())?;
                g.launch(st)?;
                self.g_stage1b = Some(g);
            }
        } else {
            self.record_stage1b()?;
        }

        // Wake CPU as soon as router D2H lands (BEFORE GPU finishes MQA+Shared!)
        self.ev_router_ready.synchronize()?;

        let rpin = self.h_rt_pin.ptr;
        let (ids10, ws10, z_bf16) = unsafe {
            let ids = *(rpin as *const [i32; 10]);
            let ws = *(rpin.add(40) as *const [f32; 10]);
            let zb = *(rpin.add(80) as *const [u16; LATENT]);
            (ids, ws, zb)
        };
        let mut z_f32 = [0.0f32; LATENT];
        for i in 0..LATENT {
            z_f32[i] = f32::from_bits((z_bf16[i] as u32) << 16);
        }

        // 2. Run 10 E8-4bit MTP experts in parallel on CPU (overlapped with GPU Stage 1B + ReLU^2 sparse W2!)
        let acc = self.experts.run_10_experts(&ids10, &ws10, &z_f32)?;
        unsafe {
            std::ptr::copy_nonoverlapping(acc.as_ptr() as *const u8, self.h_acc_pin.ptr, LATENT * 4);
        }

        // 3. Launch CUDA-Graphed Stage 2 (H2D acc -> RMSNorm -> up_proj -> residual_norm -> LM Head)
        if self.cuda_graphs {
            let need_capture = match &self.g_stage2 {
                Some((ptr, _)) => *ptr != logits_out_gpu,
                None => true,
            };
            if need_capture {
                let g = self.ctx.capture_graph(st, || {
                    self.record_stage2(lm_head, logits_out_gpu)
                })?;
                g.launch(st)?;
                self.g_stage2 = Some((logits_out_gpu, g));
            } else {
                self.g_stage2.as_ref().unwrap().1.launch(st)?;
            }
        } else {
            self.record_stage2(lm_head, logits_out_gpu)?;
        }

        self.mtp_pos += 1;
        self.draft_ms += t0.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }

    /// Export exact MTP drafter state (`d_h_prev`, `mtp_pos`, and occupied `k_cache`/`v_cache` window).
    pub fn snapshot_export(&self) -> Result<MtpSnapshot> {
        self.ctx.sync_compute()?;
        let mut h_prev = vec![0u8; self.d_h_prev.len];
        self.d_h_prev.copy_to_host(&mut h_prev)?;
        let cap_toks = self.k_cache.len / (256 * 2);
        let save_toks = self.mtp_pos.min(cap_toks);
        let bytes = save_toks * 256 * 2;
        let mut k_bytes = vec![0u8; bytes];
        let mut v_bytes = vec![0u8; bytes];
        if bytes > 0 {
            self.k_cache.copy_to_host_at(0, &mut k_bytes)?;
            self.v_cache.copy_to_host_at(0, &mut v_bytes)?;
        }
        Ok(MtpSnapshot {
            mtp_pos: self.mtp_pos,
            h_prev,
            k_bytes,
            v_bytes,
        })
    }

    /// Restore exact MTP drafter state from snapshot.
    pub fn snapshot_import(&mut self, snap: &MtpSnapshot) -> Result<()> {
        self.reset_state();
        if !snap.h_prev.is_empty() && snap.h_prev.len() == self.d_h_prev.len {
            self.d_h_prev.copy_from_host(&snap.h_prev)?;
        }
        if !snap.k_bytes.is_empty() && snap.k_bytes.len() <= self.k_cache.len {
            self.k_cache.copy_from_host_at(0, &snap.k_bytes)?;
            self.v_cache.copy_from_host_at(0, &snap.v_bytes)?;
        }
        self.mtp_pos = snap.mtp_pos;
        Ok(())
    }
}

pub struct MtpSnapshot {
    pub mtp_pos: usize,
    pub h_prev: Vec<u8>,
    pub k_bytes: Vec<u8>,
    pub v_bytes: Vec<u8>,
}
