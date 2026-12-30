//! Direct CPU AVX2+FMA Execution of RAM-Resident Warm Experts (`Q3 W1` + `2D-Abs8 / Q2 / Q3 W2`).
//!
//! Bypasses OCuLink PCIe 4.0 x4 H2D (~370 us/expert + warm VRAM eviction) by computing RAM hits
//! directly on host CPU cores (~45-80 us/expert, overlapped with GPU Wave-1 & NVMe Wave-2) and
//! sending back only the accumulated `[t, 768]` FP32 delta (~12 KB = ~2 us H2D, 184x less PCIe!).

use crate::expert_cache::{
    Q3D28_W2_BYTES, Q3Q2_W2_BYTES, Q3_S1_BYTES, Q3_S2_BYTES, Q3_W1_BYTES, Q3_W2_BYTES,
};
use rayon::prelude::*;

const MAX_SPEC_VERIFY: usize = 5;

/// Sign-magnitude Q3 Lloyd-Max centroids matching `q3_sm_pair_to_f16x2` in `sm120_kernels.cu`:
/// bits 0..1 = mag (0..3), bit 2 = sign (1 if negative).
const Q3_SM_LUT: [f32; 8] = [
    0.2450942, 0.7560053, 1.3439093, 2.1519457,
    -0.2450942, -0.7560053, -1.3439093, -2.1519457,
];

/// Monotonic 8-level Q3 Lloyd-Max centroids matching `q3_lm_val` in `sm120_kernels.cu` (W2 mode 0).
const Q3_LM_LUT: [f32; 8] = [
    -2.1519457, -1.3439093, -0.7560053, -0.2450942,
    0.2450942, 0.7560053, 1.3439093, 2.1519457,
];

/// 4-level Q2 Lloyd-Max centroids matching `q2_lm_val` in `sm120_kernels.cu` (W2 mode 1).
const Q2_LM_LUT: [f32; 4] = [-1.5104176, -0.4527800, 0.4527800, 1.5104176];

/// 8-centroid 2D-Abs8 codebook matching `d28_mag_val` in `sm120_kernels.cu` (W2 mode 2).
/// Indexed as `[idx][side]` where side 0 = even row, side 1 = odd row.
const D28_MAG_LUT: [[f32; 2]; 8] = [
    [1.79159, 1.62014],
    [0.37352, 1.45546],
    [1.06175, 0.32402],
    [0.65577, 2.25104],
    [1.09029, 1.05576],
    [0.33505, 0.25483],
    [0.35388, 0.79948],
    [1.98981, 0.48513],
];

#[inline(always)]
fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

#[inline(always)]
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x3FF) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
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

#[inline(always)]
fn clamped_relu2(x: f32) -> f32 {
    // Matches `q3_w1_body` superconductor noise-gap cutoff (tau = 0.30)!
    if x < 0.30 {
        return 0.0;
    }
    let t = (x * 0.0625).tanh();
    256.0 * (t * t)
}

/// Exact orthonormal 32-point Walsh-Hadamard transform (in-place) matching `fwht32_warp`.
#[inline]
pub fn fwht32_inplace(v: &mut [f32; 32]) {
    let mut step = 1usize;
    while step < 32 {
        let mut i = 0usize;
        while i < 32 {
            for j in 0..step {
                let a = v[i + j];
                let b = v[i + j + step];
                v[i + j] = a + b;
                v[i + j + step] = a - b;
            }
            i += step * 2;
        }
        step <<= 1;
    }
    const INV_SQRT32: f32 = 0.17677669529663687;
    for x in v.iter_mut() {
        *x *= INV_SQRT32;
    }
}

/// Apply FWHT-32 across all 24 blocks of a 768-element vector.
pub fn fwht32_768(src_bf16: &[u16], dst_f32: &mut [f32; 768]) {
    for b in 0..24 {
        let mut blk = [0.0f32; 32];
        let base = b * 32;
        for i in 0..32 {
            blk[i] = bf16_to_f32(src_bf16[base + i]);
        }
        fwht32_inplace(&mut blk);
        dst_f32[base..base + 32].copy_from_slice(&blk);
    }
}

/// Apply inverse FWHT-32 across all 24 blocks of a 768-element FP32 vector in-place.
#[inline]
fn fwht32_768_inplace(v: &mut [f32; 768]) {
    for b in 0..24 {
        let base = b * 32;
        let blk: &mut [f32; 32] = (&mut v[base..base + 32]).try_into().unwrap();
        fwht32_inplace(blk);
    }
}

/// Decode one row of Q3 W1 (72 u32 + 6 f16 scales) against `m_cnt` (1..=5) FWHT-32 input vectors
/// using AVX2 `_mm256_permutevar8x32_ps` + FMA!
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn eval_q3_w1_rows_avx2(
    w1_u32: &[u32],
    s1_u16: &[u16],
    z_h32: &[[f32; 768]; MAX_SPEC_VERIFY],
    m_cnt: usize,
    row_start: usize,
    row_end: usize,
    active_out: &mut Vec<(usize, [f32; MAX_SPEC_VERIFY])>,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let lut = _mm256_loadu_ps(Q3_SM_LUT.as_ptr());
    let shifts = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
    let mask7 = _mm256_set1_epi32(7);

    let mut zp: [*const f32; MAX_SPEC_VERIFY] = [std::ptr::null(); MAX_SPEC_VERIFY];
    for mi in 0..m_cnt {
        zp[mi] = z_h32[mi].as_ptr();
    }

    for r in row_start..row_end {
        let w_row = w1_u32.as_ptr().add(r * 72);
        let s_row = s1_u16.as_ptr().add(r * 6);

        let mut acc = [0.0f32; MAX_SPEC_VERIFY];

        for seg in 0..3usize {
            let seg_ptr = w_row.add(seg * 24);
            // Each seg holds 2 groups of 128 weights (g_half = 0 -> sub 0..4, g_half = 1 -> sub 4..8)
            for half in 0..2usize {
                let g128 = seg * 2 + half;
                let sc = f16_to_f32(*s_row.add(g128));
                let mut v_sum = [_mm256_setzero_ps(); MAX_SPEC_VERIFY];

                for s_off in 0..4usize {
                    let sub = half * 4 + s_off;
                    let g = seg * 8 + sub;
                    let p0 = *seg_ptr.add(sub);
                    let p1 = *seg_ptr.add(sub + 8);
                    let p2 = *seg_ptr.add(sub + 16);
                    let p3 = (p0 >> 24) | ((p1 >> 16) & 0xFF00) | ((p2 >> 8) & 0xFF0000);
                    let cs = [p0, p1, p2, p3];
                    let base_k = g * 32;

                    for i in 0..4usize {
                        let idx = _mm256_and_si256(
                            _mm256_srlv_epi32(_mm256_set1_epi32(cs[i] as i32), shifts),
                            mask7,
                        );
                        let w8 = _mm256_permutevar8x32_ps(lut, idx);
                        let k_off = base_k + i * 8;
                        for mi in 0..m_cnt {
                            let zv = _mm256_loadu_ps(zp[mi].add(k_off));
                            v_sum[mi] = _mm256_fmadd_ps(w8, zv, v_sum[mi]);
                        }
                    }
                }

                for mi in 0..m_cnt {
                    // Horizontal sum of 8 floats in v_sum[mi]
                    let hi128 = _mm256_extractf128_ps(v_sum[mi], 1);
                    let lo128 = _mm256_castps256_ps128(v_sum[mi]);
                    let s4 = _mm_add_ps(lo128, hi128);
                    let shuf = _mm_movehdup_ps(s4);
                    let s2 = _mm_add_ps(s4, shuf);
                    let s1 = _mm_add_ss(s2, _mm_movehl_ps(s2, s2));
                    acc[mi] += _mm_cvtss_f32(s1) * sc;
                }
            }
        }

        let mut any_nz = false;
        let mut acts = [0.0f32; MAX_SPEC_VERIFY];
        for mi in 0..m_cnt {
            let a = clamped_relu2(acc[mi]);
            acts[mi] = a;
            if a != 0.0 {
                any_nz = true;
            }
        }
        if any_nz {
            active_out.push((r, acts));
        }
    }
}

/// Scalar fallback for Q3 W1 (also used by parity unit tests).
fn eval_q3_w1_rows_scalar(
    w1_u32: &[u32],
    s1_u16: &[u16],
    z_h32: &[[f32; 768]; MAX_SPEC_VERIFY],
    m_cnt: usize,
    row_start: usize,
    row_end: usize,
    active_out: &mut Vec<(usize, [f32; MAX_SPEC_VERIFY])>,
) {
    for r in row_start..row_end {
        let w_row = &w1_u32[r * 72..(r + 1) * 72];
        let s_row = &s1_u16[r * 6..(r + 1) * 6];
        let mut acc = [0.0f32; MAX_SPEC_VERIFY];

        for seg in 0..3usize {
            let seg_s = &w_row[seg * 24..(seg + 1) * 24];
            for sub in 0..8usize {
                let g = seg * 8 + sub;
                let sc = f16_to_f32(s_row[g >> 2]);
                let p0 = seg_s[sub];
                let p1 = seg_s[sub + 8];
                let p2 = seg_s[sub + 16];
                let p3 = (p0 >> 24) | ((p1 >> 16) & 0xFF00) | ((p2 >> 8) & 0xFF0000);
                let cs = [p0, p1, p2, p3];
                let mut dot = [0.0f32; MAX_SPEC_VERIFY];
                for i in 0..4usize {
                    let c = cs[i];
                    let base = g * 32 + i * 8;
                    for k in 0..8usize {
                        let w = Q3_SM_LUT[((c >> (k * 3)) & 7) as usize];
                        for mi in 0..m_cnt {
                            dot[mi] += w * z_h32[mi][base + k];
                        }
                    }
                }
                for mi in 0..m_cnt {
                    acc[mi] += dot[mi] * sc;
                }
            }
        }

        let mut any_nz = false;
        let mut acts = [0.0f32; MAX_SPEC_VERIFY];
        for mi in 0..m_cnt {
            let a = clamped_relu2(acc[mi]);
            acts[mi] = a;
            if a != 0.0 {
                any_nz = true;
            }
        }
        if any_nz {
            active_out.push((r, acts));
        }
    }
}

/// Accumulate sparse active neurons through W2 (mode 0=Q3, 1=Q2, 2=2D-Abs8) into `y_h32[0..m_cnt][768]`.
fn eval_warm_w2_sparse(
    w2_u32: &[u32],
    s2_u16: &[u16],
    w2_mode: u8,
    active: &[(usize, [f32; MAX_SPEC_VERIFY])],
    m_cnt: usize,
    y_h32: &mut [[f32; 768]; MAX_SPEC_VERIFY],
) {
    if active.is_empty() {
        return;
    }
    let mut w_tmp = [0.0f32; 32];

    for g_i in 0..6usize {
        let s_gi = &s2_u16[g_i * 4096..(g_i + 1) * 4096];
        let g_out_base = g_i * 128;

        for &(j, ref acts) in active {
            let sc = f16_to_f32(s_gi[j]);
            if sc == 0.0 {
                continue;
            }
            let mut scaled = [0.0f32; MAX_SPEC_VERIFY];
            for mi in 0..m_cnt {
                scaled[mi] = acts[mi] * sc;
            }

            match w2_mode {
                1 => {
                    // Q2 bit-planar: 6 * 4096 * 8 u32s
                    let wj = &w2_u32[g_i * 32768 + j * 8..g_i * 32768 + (j + 1) * 8];
                    for h_sub in 0..4usize {
                        let b0 = wj[h_sub * 2];
                        let b1 = wj[h_sub * 2 + 1];
                        for lane in 0..32usize {
                            let q = (((b0 >> lane) & 1) | (((b1 >> lane) & 1) << 1)) as usize;
                            w_tmp[lane] = Q2_LM_LUT[q];
                        }
                        let ob = g_out_base + h_sub * 32;
                        fma_32_multi(y_h32, ob, &w_tmp, &scaled, m_cnt);
                    }
                }
                2 => {
                    // 2D-Abs8 contiguous 3-bit: 6 * 4096 * 10 u32s
                    let wj = &w2_u32[g_i * 40960 + j * 10..g_i * 40960 + (j + 1) * 10];
                    for h_sub in 0..4usize {
                        let half_off = if h_sub < 2 { 0 } else { 5 };
                        let sgn_w = if (h_sub & 1) != 0 { wj[half_off + 4] } else { wj[half_off] };
                        let wa = wj[half_off + 1 + (h_sub & 1)];
                        let wb = wj[half_off + 2 + (h_sub & 1)];
                        let packed64 = ((wb as u64) << 32) | (wa as u64);
                        let base_shift = (h_sub & 1) << 4;
                        for pair in 0..16usize {
                            let idx = ((packed64 >> (base_shift + pair * 3)) & 7) as usize;
                            let mag0 = D28_MAG_LUT[idx][0];
                            let mag1 = D28_MAG_LUT[idx][1];
                            let l0 = pair * 2;
                            let l1 = l0 + 1;
                            w_tmp[l0] = if ((sgn_w >> l0) & 1) != 0 { -mag0 } else { mag0 };
                            w_tmp[l1] = if ((sgn_w >> l1) & 1) != 0 { -mag1 } else { mag1 };
                        }
                        let ob = g_out_base + h_sub * 32;
                        fma_32_multi(y_h32, ob, &w_tmp, &scaled, m_cnt);
                    }
                }
                _ => {
                    // Q3 Lloyd-Max: 6 * 4096 * 12 u32s
                    let wj = &w2_u32[g_i * 49152 + j * 12..g_i * 49152 + (j + 1) * 12];
                    for h_sub in 0..4usize {
                        let p0 = wj[h_sub * 3];
                        let p1 = wj[h_sub * 3 + 1];
                        let p2 = wj[h_sub * 3 + 2];
                        let p3 = (p0 >> 24) | ((p1 >> 16) & 0xFF00) | ((p2 >> 8) & 0xFF0000);
                        let cs = [p0, p1, p2, p3];
                        for i in 0..4usize {
                            let c = cs[i];
                            for k in 0..8usize {
                                w_tmp[i * 8 + k] = Q3_LM_LUT[((c >> (k * 3)) & 7) as usize];
                            }
                        }
                        let ob = g_out_base + h_sub * 32;
                        fma_32_multi(y_h32, ob, &w_tmp, &scaled, m_cnt);
                    }
                }
            }
        }
    }
}

#[inline(always)]
fn fma_32_multi(
    y_h32: &mut [[f32; 768]; MAX_SPEC_VERIFY],
    ob: usize,
    w: &[f32; 32],
    scaled: &[f32; MAX_SPEC_VERIFY],
    m_cnt: usize,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                fma_32_multi_avx2(y_h32, ob, w, scaled, m_cnt);
                return;
            }
        }
    }
    for mi in 0..m_cnt {
        let s = scaled[mi];
        if s == 0.0 {
            continue;
        }
        let dst = &mut y_h32[mi][ob..ob + 32];
        for i in 0..32 {
            dst[i] += w[i] * s;
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn fma_32_multi_avx2(
    y_h32: &mut [[f32; 768]; MAX_SPEC_VERIFY],
    ob: usize,
    w: &[f32; 32],
    scaled: &[f32; MAX_SPEC_VERIFY],
    m_cnt: usize,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let w0 = _mm256_loadu_ps(w.as_ptr());
    let w1 = _mm256_loadu_ps(w.as_ptr().add(8));
    let w2 = _mm256_loadu_ps(w.as_ptr().add(16));
    let w3 = _mm256_loadu_ps(w.as_ptr().add(24));

    for mi in 0..m_cnt {
        let s = scaled[mi];
        if s == 0.0 {
            continue;
        }
        let sv = _mm256_set1_ps(s);
        let dp = y_h32[mi].as_mut_ptr().add(ob);
        _mm256_storeu_ps(dp, _mm256_fmadd_ps(w0, sv, _mm256_loadu_ps(dp)));
        _mm256_storeu_ps(dp.add(8), _mm256_fmadd_ps(w1, sv, _mm256_loadu_ps(dp.add(8))));
        _mm256_storeu_ps(dp.add(16), _mm256_fmadd_ps(w2, sv, _mm256_loadu_ps(dp.add(16))));
        _mm256_storeu_ps(dp.add(24), _mm256_fmadd_ps(w3, sv, _mm256_loadu_ps(dp.add(24))));
    }
}

/// Job descriptor for one RAM-resident warm expert in a verify batch.
pub struct CpuRamExpertJob<'a> {
    pub orig_u: usize,
    pub payload: &'a [u8],
}

/// Evaluate a batch of RAM-resident warm experts directly on CPU AVX2+FMA+Rayon,
/// accumulating weighted outputs directly into `acc_out[0..t * 768]`.
///
/// - `z_gd_bf16`: raw `ws.moe_gd` D2H slice of length `t * 1280` BF16 (cols `512..1280` are `z[768]`).
/// - `w2_mode`: `0` = Q3, `1` = Q2 bit-planar, `2` = 2D-Abs8 contiguous 3-bit.
pub fn eval_ram_experts_batch(
    jobs: &[CpuRamExpertJob<'_>],
    z_gd_bf16: &[u16],
    t: usize,
    w2_mode: u8,
    tok_cnt: &[i32],
    tok_ids: &[i32],
    tok_ws: &[f32],
    acc_out: &mut [f32],
) {
    if jobs.is_empty() || t == 0 {
        return;
    }
    let w2_bytes = match w2_mode {
        1 => Q3Q2_W2_BYTES,
        2 => Q3D28_W2_BYTES,
        _ => Q3_W2_BYTES,
    };
    let expected_bytes = Q3_W1_BYTES + w2_bytes + Q3_S1_BYTES + Q3_S2_BYTES;

    // Pre-transform all `t` input `z` vectors ONCE via FWHT-32 (<1 us total!)
    let mut z_all_h32 = [[0.0f32; 768]; MAX_SPEC_VERIFY];
    for ti in 0..t.min(MAX_SPEC_VERIFY) {
        let z_slice = &z_gd_bf16[ti * 1280 + 512..ti * 1280 + 1280];
        fwht32_768(z_slice, &mut z_all_h32[ti]);
    }

    let use_avx2 = {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            false
        }
    };

    // Split each expert's 4096 W1 rows into 8 chunks of 512 rows when batch is small (<= 2 experts)
    // so even a SINGLE RAM expert saturates all 6 physical cores of Ryzen 6650H!
    let row_chunks_per_exp: usize = if jobs.len() <= 2 { 8 } else if jobs.len() <= 4 { 4 } else { 1 };
    let rows_per_chunk = 4096 / row_chunks_per_exp;
    let total_tasks = jobs.len() * row_chunks_per_exp;

    // Each task computes its W1 row slice + sparse W2 into a local `[t, 768]` partial buffer
    // (in H32 domain), then reduces & applies inverse FWHT-32 ONCE per token!
    let partials: Vec<[[f32; 768]; MAX_SPEC_VERIFY]> = (0..total_tasks)
        .into_par_iter()
        .map(|task_idx| {
            let ji = task_idx / row_chunks_per_exp;
            let ci = task_idx % row_chunks_per_exp;
            let job = &jobs[ji];
            let mut y_tok_h32 = [[0.0f32; 768]; MAX_SPEC_VERIFY];
            if job.payload.len() < expected_bytes {
                return y_tok_h32;
            }
            let u = job.orig_u;
            let m_cnt = (tok_cnt[u] as usize).clamp(0, MAX_SPEC_VERIFY);
            if m_cnt == 0 {
                return y_tok_h32;
            }

            let mut z_loc = [[0.0f32; 768]; MAX_SPEC_VERIFY];
            for mi in 0..m_cnt {
                let tid_tok = tok_ids[u * MAX_SPEC_VERIFY + mi] as usize;
                z_loc[mi] = z_all_h32[tid_tok];
            }

            let w1_u32: &[u32] = unsafe {
                std::slice::from_raw_parts(job.payload.as_ptr() as *const u32, Q3_W1_BYTES / 4)
            };
            let w2_u32: &[u32] = unsafe {
                std::slice::from_raw_parts(job.payload.as_ptr().add(Q3_W1_BYTES) as *const u32, w2_bytes / 4)
            };
            let s1_u16: &[u16] = unsafe {
                std::slice::from_raw_parts(
                    job.payload.as_ptr().add(Q3_W1_BYTES + w2_bytes) as *const u16,
                    Q3_S1_BYTES / 2,
                )
            };
            let s2_u16: &[u16] = unsafe {
                std::slice::from_raw_parts(
                    job.payload.as_ptr().add(Q3_W1_BYTES + w2_bytes + Q3_S1_BYTES) as *const u16,
                    Q3_S2_BYTES / 2,
                )
            };

            let r0 = ci * rows_per_chunk;
            let r1 = r0 + rows_per_chunk;
            let mut active = Vec::with_capacity(64);
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if use_avx2 {
                unsafe {
                    eval_q3_w1_rows_avx2(w1_u32, s1_u16, &z_loc, m_cnt, r0, r1, &mut active);
                }
            } else {
                eval_q3_w1_rows_scalar(w1_u32, s1_u16, &z_loc, m_cnt, r0, r1, &mut active);
            }
            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
            {
                let _ = use_avx2;
                eval_q3_w1_rows_scalar(w1_u32, s1_u16, &z_loc, m_cnt, r0, r1, &mut active);
            }

            if !active.is_empty() {
                let mut y_exp_h32 = [[0.0f32; 768]; MAX_SPEC_VERIFY];
                eval_warm_w2_sparse(w2_u32, s2_u16, w2_mode, &active, m_cnt, &mut y_exp_h32);
                for mi in 0..m_cnt {
                    let dst_tok = tok_ids[u * MAX_SPEC_VERIFY + mi] as usize;
                    let tw = tok_ws[u * MAX_SPEC_VERIFY + mi];
                    let dst = &mut y_tok_h32[dst_tok];
                    let src = &y_exp_h32[mi];
                    for d in 0..768 {
                        dst[d] += src[d] * tw;
                    }
                }
            }
            y_tok_h32
        })
        .collect();

    // Reduce partials in H32 domain -> ONE inverse FWHT-32 per token!
    let mut sum_h32 = [[0.0f32; 768]; MAX_SPEC_VERIFY];
    for p in &partials {
        for ti in 0..t.min(MAX_SPEC_VERIFY) {
            let dst = &mut sum_h32[ti];
            let src = &p[ti];
            for d in 0..768 {
                dst[d] += src[d];
            }
        }
    }
    for ti in 0..t.min(MAX_SPEC_VERIFY) {
        fwht32_768_inplace(&mut sum_h32[ti]);
        acc_out[ti * 768..(ti + 1) * 768].copy_from_slice(&sum_h32[ti]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fwht32_is_exact_involution() {
        let mut orig = [0.0f32; 32];
        for i in 0..32 {
            orig[i] = ((i as f32) * 0.37 - 5.1).sin();
        }
        let mut v = orig;
        fwht32_inplace(&mut v);
        fwht32_inplace(&mut v);
        for i in 0..32 {
            assert!((v[i] - orig[i]).abs() < 1e-5, "idx {}: {} vs {}", i, v[i], orig[i]);
        }
    }

    #[test]
    fn avx2_matches_scalar_q3_w1_bitclose() {
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut next = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut w1 = vec![0u32; 64 * 72];
        for w in &mut w1 {
            *w = next() as u32;
        }
        let mut s1 = vec![0x3400u16; 64 * 6]; // 0.25 in FP16
        for s in &mut s1 {
            *s = if (next() & 1) == 0 { 0x3400 } else { 0x3000 };
        }
        let mut z = [[0.0f32; 768]; MAX_SPEC_VERIFY];
        for mi in 0..4 {
            for k in 0..768 {
                z[mi][k] = ((next() % 2001) as f32 - 1000.0) * 0.002;
            }
        }
        let mut act_s = Vec::new();
        eval_q3_w1_rows_scalar(&w1, &s1, &z, 4, 0, 64, &mut act_s);
        let mut act_a = Vec::new();
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                eval_q3_w1_rows_avx2(&w1, &s1, &z, 4, 0, 64, &mut act_a);
            }
            assert_eq!(act_s.len(), act_a.len());
            for (s, a) in act_s.iter().zip(act_a.iter()) {
                assert_eq!(s.0, a.0);
                for mi in 0..4 {
                    assert!((s.1[mi] - a.1[mi]).abs() < 1e-3, "row {} mi {}: {} vs {}", s.0, mi, s.1[mi], a.1[mi]);
                }
            }
        }
    }
}
