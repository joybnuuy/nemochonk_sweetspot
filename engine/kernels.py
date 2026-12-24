"""Custom Blackwell SM120 Triton kernels & PyTorch MXFP8/MXFP4/GDP primitives."""

from __future__ import annotations

import os
import shutil
import subprocess
from typing import Optional

import torch
import torch.nn.functional as F

from .loader import MXFP8Tensor, swizzle_mxfp8_scales_32_4_4

# ---------------------------------------------------------------------------
# Automatic MSVC + Triton environment bootstrap (Windows, zero manual setup)
# ---------------------------------------------------------------------------
_TRITON_READY = False
_TRITON_IMPORTED = False


def bootstrap_triton_env(workspace_root: Optional[str] = None) -> bool:
    """Configure workspace-local Triton cache & MSVC cl.exe env so Triton JIT works automatically."""
    global _TRITON_READY
    if _TRITON_READY:
        return True

    if workspace_root is None:
        workspace_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    cache_dir = os.path.join(workspace_root, ".triton_cache")
    home_dir = os.path.join(workspace_root, ".triton_home")
    tmp_dir = os.path.join(workspace_root, ".triton_tmp")
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(home_dir, exist_ok=True)
    os.makedirs(tmp_dir, exist_ok=True)

    os.environ.setdefault("TRITON_CACHE_DIR", cache_dir)
    os.environ.setdefault("TRITON_HOME", home_dir)
    os.environ["TEMP"] = tmp_dir
    os.environ["TMP"] = tmp_dir

    if os.name == "nt" and shutil.which("cl.exe") is None:
        candidates = [
            r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
            r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
            r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
            r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat",
        ]
        vcvars = next((p for p in candidates if os.path.exists(p)), None)
        if vcvars is not None:
            try:
                out = subprocess.check_output(
                    f'cmd /c ""{vcvars}" >nul && set"',
                    shell=True,
                    text=True,
                    encoding="utf-8",
                    errors="ignore",
                )
                for line in out.splitlines():
                    if "=" in line:
                        k, v = line.split("=", 1)
                        ku = k.upper()
                        if ku in ("PATH", "INCLUDE", "LIB", "LIBPATH", "VCTOOLSINSTALLDIR", "WINDOWSSDKDIR"):
                            os.environ[k] = v
            except Exception:
                pass

    _TRITON_READY = True
    return True


bootstrap_triton_env()

try:
    import triton
    import triton.language as tl

    _TRITON_IMPORTED = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None      # type: ignore[assignment]
    _TRITON_IMPORTED = False


# ---------------------------------------------------------------------------
# Triton Kernels for Blackwell SM120
# ---------------------------------------------------------------------------
if _TRITON_IMPORTED:

    @triton.jit
    def _mxfp8_gemv_kernel(
        x_ptr,          # (M, K) bf16 or f32
        w_ptr,          # (N, K) float8_e4m3fn
        s_ptr,          # (N, K // 32) uint8 (E8M0)
        out_ptr,        # (M, N) bf16
        M,
        N,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        APPLY_CLAMPED_RELU2: tl.constexpr,
    ):
        """High-bandwidth MXFP8 W8A16 GEMV for decode (M=1..4) saturating RTX 5060 Ti GDDR7 (~410-425 GB/s)."""
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        n_groups: tl.constexpr = BLOCK_K // 32
        k_sub = tl.arange(0, 32)
        g_idx = tl.arange(0, n_groups)

        x_row_ptr = x_ptr + pid_m * K
        w_row_base = offs_n[:, None, None] * K
        s_row_base = offs_n[:, None] * (K // 32)

        for k0 in range(0, K, BLOCK_K):
            x_offs = k0 + g_idx[:, None] * 32 + k_sub[None, :]
            x_val = tl.load(x_row_ptr + x_offs).to(tl.float32)

            s_offs = s_row_base + (k0 // 32) + g_idx[None, :]
            s_u8 = tl.load(s_ptr + s_offs, mask=mask_n[:, None], other=127)
            s_f32 = (s_u8.to(tl.int32) << 23).to(tl.float32, bitcast=True)

            w_offs = w_row_base + x_offs[None, :, :]
            w_fp8 = tl.load(w_ptr + w_offs, mask=mask_n[:, None, None], other=0.0)
            w_f32 = w_fp8.to(tl.float32)

            dot_g = tl.sum(w_f32 * x_val[None, :, :], axis=2)
            acc += tl.sum(dot_g * s_f32, axis=1)

        if APPLY_CLAMPED_RELU2:
            x_pos = tl.maximum(acc * 0.0625, 0.0)  # acc / 16.0
            e_neg2x = tl.exp(-2.0 * x_pos)
            r = 16.0 * ((1.0 - e_neg2x) / (1.0 + e_neg2x))
            acc = r * r

        tl.store(out_ptr + pid_m * N + offs_n, acc.to(tl.bfloat16), mask=mask_n)

    @triton.jit
    def _mxfp4_w1_clamped_relu2_kernel(
        z_ptr,          # (768,) bf16 or f32
        w1_slab_ptr,    # (V, 4096, 384) uint8 (packed 2x FP4 E2M1)
        s1_slab_ptr,    # (V, 4096, 24) uint8 (E8M0)
        slots_ptr,      # (K_EXP,) int32 VRAM slot indices
        mid_ptr,        # (K_EXP, 4096) float32
        N: tl.constexpr,
        K_HALF: tl.constexpr,
        S_STRIDE: tl.constexpr,
        CLAMP_VAL: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GROUPS_PER_STEP: tl.constexpr,
    ):
        """Fused batched-10-expert MXFP4 W1 GEMV + clamped_relu2(16.0) epilogue."""
        pid_n = tl.program_id(0)
        pid_e = tl.program_id(1)

        slot = tl.load(slots_ptr + pid_e).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        w_base = slot * (N * K_HALF) + offs_n[:, None, None] * K_HALF
        s_base = slot * (N * S_STRIDE) + offs_n[:, None] * S_STRIDE

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        g_idx = tl.arange(0, GROUPS_PER_STEP)
        b_idx = tl.arange(0, 16)

        for g0 in range(0, S_STRIDE, GROUPS_PER_STEP):
            k_even = (g0 + g_idx[:, None]) * 32 + b_idx[None, :] * 2
            z_lo = tl.load(z_ptr + k_even).to(tl.float32)
            z_hi = tl.load(z_ptr + k_even + 1).to(tl.float32)

            s_u8 = tl.load(s1_slab_ptr + s_base + (g0 + g_idx[None, :]), mask=mask_n[:, None], other=127)
            s_f32 = tl.where(
                s_u8 == 0,
                5.877471754111438e-39,
                (s_u8.to(tl.int32) << 23).to(tl.float32, bitcast=True),
            )

            byte_offs = (g0 + g_idx[:, None]) * 16 + b_idx[None, :]
            packed = tl.load(w1_slab_ptr + w_base + byte_offs[None, :, :], mask=mask_n[:, None, None], other=0)

            lo_nib = packed & 0x0F
            lo_exp = (lo_nib >> 1) & 0x03
            lo_mant = (lo_nib & 0x01).to(tl.float32)
            lo_pow = ((lo_exp.to(tl.int32) + 126) << 23).to(tl.float32, bitcast=True)
            w_lo = tl.where(lo_exp == 0, lo_mant * 0.5, (1.0 + 0.5 * lo_mant) * lo_pow)
            w_lo = tl.where((lo_nib & 0x08) != 0, -w_lo, w_lo)

            hi_nib = (packed >> 4) & 0x0F
            hi_exp = (hi_nib >> 1) & 0x03
            hi_mant = (hi_nib & 0x01).to(tl.float32)
            hi_pow = ((hi_exp.to(tl.int32) + 126) << 23).to(tl.float32, bitcast=True)
            w_hi = tl.where(hi_exp == 0, hi_mant * 0.5, (1.0 + 0.5 * hi_mant) * hi_pow)
            w_hi = tl.where((hi_nib & 0x08) != 0, -w_hi, w_hi)

            dot_g = tl.sum(w_lo * z_lo[None, :, :] + w_hi * z_hi[None, :, :], axis=2)
            acc += tl.sum(dot_g * s_f32, axis=1)

        x_pos = tl.maximum(acc / CLAMP_VAL, 0.0)
        e_neg2x = tl.exp(-2.0 * x_pos)
        r = CLAMP_VAL * ((1.0 - e_neg2x) / (1.0 + e_neg2x))
        tl.store(mid_ptr + pid_e * N + offs_n, r * r, mask=mask_n)

    @triton.jit
    def _mxfp4_w2_weighted_kernel(
        mid_ptr,        # (K_EXP, 4096) float32
        w2_slab_ptr,    # (V, 768, 2048) uint8
        s2_slab_ptr,    # (V, 768, 128) uint8
        slots_ptr,      # (K_EXP,) int32
        weights_ptr,    # (K_EXP,) float32
        partial_ptr,    # (K_EXP, 768) float32
        N: tl.constexpr,
        K_HALF: tl.constexpr,
        S_STRIDE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        GROUPS_PER_STEP: tl.constexpr,
    ):
        """Fused batched-10-expert MXFP4 W2 GEMV with routing weight scaling."""
        pid_n = tl.program_id(0)
        pid_e = tl.program_id(1)

        slot = tl.load(slots_ptr + pid_e).to(tl.int64)
        route_w = tl.load(weights_ptr + pid_e).to(tl.float32)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        w_base = slot * (N * K_HALF) + offs_n[:, None, None] * K_HALF
        s_base = slot * (N * S_STRIDE) + offs_n[:, None] * S_STRIDE
        mid_row = mid_ptr + pid_e * (K_HALF * 2)

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        g_idx = tl.arange(0, GROUPS_PER_STEP)
        b_idx = tl.arange(0, 16)

        for g0 in range(0, S_STRIDE, GROUPS_PER_STEP):
            k_even = (g0 + g_idx[:, None]) * 32 + b_idx[None, :] * 2
            m_lo = tl.load(mid_row + k_even)
            m_hi = tl.load(mid_row + k_even + 1)

            s_u8 = tl.load(s2_slab_ptr + s_base + (g0 + g_idx[None, :]), mask=mask_n[:, None], other=127)
            s_f32 = tl.where(
                s_u8 == 0,
                5.877471754111438e-39,
                (s_u8.to(tl.int32) << 23).to(tl.float32, bitcast=True),
            )

            byte_offs = (g0 + g_idx[:, None]) * 16 + b_idx[None, :]
            packed = tl.load(w2_slab_ptr + w_base + byte_offs[None, :, :], mask=mask_n[:, None, None], other=0)

            lo_nib = packed & 0x0F
            lo_exp = (lo_nib >> 1) & 0x03
            lo_mant = (lo_nib & 0x01).to(tl.float32)
            lo_pow = ((lo_exp.to(tl.int32) + 126) << 23).to(tl.float32, bitcast=True)
            w_lo = tl.where(lo_exp == 0, lo_mant * 0.5, (1.0 + 0.5 * lo_mant) * lo_pow)
            w_lo = tl.where((lo_nib & 0x08) != 0, -w_lo, w_lo)

            hi_nib = (packed >> 4) & 0x0F
            hi_exp = (hi_nib >> 1) & 0x03
            hi_mant = (hi_nib & 0x01).to(tl.float32)
            hi_pow = ((hi_exp.to(tl.int32) + 126) << 23).to(tl.float32, bitcast=True)
            w_hi = tl.where(hi_exp == 0, hi_mant * 0.5, (1.0 + 0.5 * hi_mant) * hi_pow)
            w_hi = tl.where((hi_nib & 0x08) != 0, -w_hi, w_hi)

            dot_g = tl.sum(w_lo * m_lo[None, :, :] + w_hi * m_hi[None, :, :], axis=2)
            acc += tl.sum(dot_g * s_f32, axis=1)

        tl.store(partial_ptr + pid_e * N + offs_n, acc * route_w, mask=mask_n)

    @triton.jit
    def _dequant_mxfp4_bf16_kernel(
        w_ptr,          # (N, K // 2) uint8
        s_ptr,          # (N, K // 32) uint8
        out_ptr,        # (N, K) bfloat16
        N,
        K_HALF: tl.constexpr,
        S_STRIDE: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Fast GPU dequantization of one MXFP4 matrix into BF16 workspace for prefill cuBLAS GEMM."""
        pid_n = tl.program_id(0)
        pid_g = tl.program_id(1)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        b_idx = tl.arange(0, 16)

        s_u8 = tl.load(s_ptr + offs_n * S_STRIDE + pid_g, mask=mask_n, other=127)
        s_f32 = tl.where(
            s_u8 == 0,
            5.877471754111438e-39,
            (s_u8.to(tl.int32) << 23).to(tl.float32, bitcast=True),
        )

        packed = tl.load(
            w_ptr + offs_n[:, None] * K_HALF + pid_g * 16 + b_idx[None, :],
            mask=mask_n[:, None],
            other=0,
        )

        lo_nib = packed & 0x0F
        lo_exp = (lo_nib >> 1) & 0x03
        lo_mant = (lo_nib & 0x01).to(tl.float32)
        lo_pow = ((lo_exp.to(tl.int32) + 126) << 23).to(tl.float32, bitcast=True)
        w_lo = tl.where(lo_exp == 0, lo_mant * 0.5, (1.0 + 0.5 * lo_mant) * lo_pow)
        w_lo = tl.where((lo_nib & 0x08) != 0, -w_lo, w_lo) * s_f32[:, None]

        hi_nib = (packed >> 4) & 0x0F
        hi_exp = (hi_nib >> 1) & 0x03
        hi_mant = (hi_nib & 0x01).to(tl.float32)
        hi_pow = ((hi_exp.to(tl.int32) + 126) << 23).to(tl.float32, bitcast=True)
        w_hi = tl.where(hi_exp == 0, hi_mant * 0.5, (1.0 + 0.5 * hi_mant) * hi_pow)
        w_hi = tl.where((hi_nib & 0x08) != 0, -w_hi, w_hi) * s_f32[:, None]

        out_base = offs_n[:, None] * (K_HALF * 2) + pid_g * 32 + b_idx[None, :] * 2
        tl.store(out_ptr + out_base, w_lo.to(tl.bfloat16), mask=mask_n[:, None])
        tl.store(out_ptr + out_base + 1, w_hi.to(tl.bfloat16), mask=mask_n[:, None])

    @triton.jit
    def _gdp_conv1d_silu_decode_kernel(
        x_ptr,          # (16896,) bf16 = concat(q_lin[3072], k_lin[9216], v_lin[4608])
        w_ptr,          # (16896, 4) bf16
        state_ptr,      # (3, 16896) bf16 (mutated in-place!)
        out_ptr,        # (16896,) float32
        C: tl.constexpr,       # 16896
        BLOCK_C: tl.constexpr, # 256
    ):
        """Fused 4-tap causal conv1d + rolling state shift + SiLU for ALL of q, k, v in 1 launch."""
        pid = tl.program_id(0)
        offs = pid * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = offs < C

        s0 = tl.load(state_ptr + 0 * C + offs, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(state_ptr + 1 * C + offs, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(state_ptr + 2 * C + offs, mask=mask, other=0.0).to(tl.float32)
        x0 = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        w0 = tl.load(w_ptr + offs * 4 + 0, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + offs * 4 + 1, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + offs * 4 + 2, mask=mask, other=0.0).to(tl.float32)
        w3 = tl.load(w_ptr + offs * 4 + 3, mask=mask, other=0.0).to(tl.float32)

        acc = s0 * w0 + s1 * w1 + s2 * w2 + x0 * w3
        # SiLU(acc) = acc * sigmoid(acc)
        out = acc * tl.sigmoid(acc)
        tl.store(out_ptr + offs, out, mask=mask)

        # Shift rolling conv state in-place
        tl.store(state_ptr + 0 * C + offs, s1.to(tl.bfloat16), mask=mask)
        tl.store(state_ptr + 1 * C + offs, s2.to(tl.bfloat16), mask=mask)
        tl.store(state_ptr + 2 * C + offs, x0.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _gdp_full_step_decode_kernel(
        S_ptr,          # (24, 64, 128) float32 (in-place updated!)
        qkv_ptr,        # (16896,) float32 = [q(3072), k(9216), v(4608)]
        rest_ptr,       # (1632,) bf16 = [gate(1536), b_lin(72), a_lin(24)]
        a_log_ptr,      # (24,) bf16/f32
        dt_bias_ptr,    # (24,) bf16/f32
        o_norm_ptr,     # (1536,) bf16/f32
        out_ptr,        # (1536,) bf16
        K_DIM: tl.constexpr,    # 128
        V_DIM: tl.constexpr,    # 64
    ):
        """Fused single-launch GDP step: L2-norm q/k + alpha/beta + 3x Householder + RMSNormGated!

        One program per head (24 blocks), holding the entire head's state or looping over 4 V-tiles,
        so group-64 RMSNormGated completes in registers with ZERO extra global memory traffic!
        """
        h = tl.program_id(0)  # 0..23
        k_offs = tl.arange(0, K_DIM)
        v_offs = tl.arange(0, V_DIM)

        # Compute decay alpha[h] = exp(-exp(A_log[h]) * softplus(a_lin[h] + dt_bias[h]))
        a_lin = tl.load(rest_ptr + 1536 + 72 + h).to(tl.float32)
        a_log = tl.load(a_log_ptr + h).to(tl.float32)
        dt_b = tl.load(dt_bias_ptr + h).to(tl.float32)
        ad = a_lin + dt_b
        sp = tl.where(ad > 20.0, ad, tl.log(1.0 + tl.exp(ad)))
        alpha = tl.exp(-tl.exp(a_log) * sp)

        # Load & L2-normalize q[h] (128,) * 128^-0.5
        qh = tl.load(qkv_ptr + h * K_DIM + k_offs)
        q_inv = tl.rsqrt(tl.sum(qh * qh) + 1e-6) * 0.08838834764831845  # 128^-0.5
        qh = qh * q_inv

        # Load & L2-normalize k[h, 0..2] (3, 128) and beta[h, 0..2]
        k_base = 3072 + h * (3 * K_DIM)
        v_base = 3072 + 9216 + h * (3 * V_DIM)
        b_base = 1536 + h * 3

        k0 = tl.load(qkv_ptr + k_base + 0 * K_DIM + k_offs)
        k0 = k0 * tl.rsqrt(tl.sum(k0 * k0) + 1e-6)
        k1 = tl.load(qkv_ptr + k_base + 1 * K_DIM + k_offs)
        k1 = k1 * tl.rsqrt(tl.sum(k1 * k1) + 1e-6)
        k2 = tl.load(qkv_ptr + k_base + 2 * K_DIM + k_offs)
        k2 = k2 * tl.rsqrt(tl.sum(k2 * k2) + 1e-6)

        b0 = tl.sigmoid(tl.load(rest_ptr + b_base + 0).to(tl.float32))
        b1 = tl.sigmoid(tl.load(rest_ptr + b_base + 1).to(tl.float32))
        b2 = tl.sigmoid(tl.load(rest_ptr + b_base + 2).to(tl.float32))

        # Process full (64, 128) state tile in 4x (16, 128) tiles in registers!
        s_h_base = h * (V_DIM * K_DIM)
        r16 = tl.arange(0, 16)
        sq_sum = 0.0
        for tb in range(4):
            vr = tb * 16 + r16
            s_offs = s_h_base + vr[:, None] * K_DIM + k_offs[None, :]
            st = tl.load(S_ptr + s_offs) * alpha

            v0_t = tl.load(qkv_ptr + v_base + 0 * V_DIM + vr)
            u0 = tl.sum(st * k0[None, :], axis=1)
            st = st + ((v0_t - u0) * b0)[:, None] * k0[None, :]

            v1_t = tl.load(qkv_ptr + v_base + 1 * V_DIM + vr)
            u1 = tl.sum(st * k1[None, :], axis=1)
            st = st + ((v1_t - u1) * b1)[:, None] * k1[None, :]

            v2_t = tl.load(qkv_ptr + v_base + 2 * V_DIM + vr)
            u2 = tl.sum(st * k2[None, :], axis=1)
            st = st + ((v2_t - u2) * b2)[:, None] * k2[None, :]

            tl.store(S_ptr + s_offs, st)
            o_t = tl.sum(st * qh[None, :], axis=1)
            g_t = tl.load(rest_ptr + h * V_DIM + vr).to(tl.float32)
            go_t = o_t * (g_t * tl.sigmoid(g_t))
            sq_sum += tl.sum(go_t * go_t)
            tl.store(out_ptr + h * V_DIM + vr, go_t.to(tl.bfloat16))

        tl.debug_barrier()
        # Apply exact group-64 RMSNorm * o_norm (using exact FP32 sq_sum!)
        inv_rms = tl.rsqrt(sq_sum * (1.0 / 64.0) + 1e-5)
        go_all = tl.load(out_ptr + h * V_DIM + v_offs).to(tl.float32)
        on = tl.load(o_norm_ptr + h * V_DIM + v_offs).to(tl.float32)
        tl.store(out_ptr + h * V_DIM + v_offs, (go_all * inv_rms * on).to(tl.bfloat16))

    @triton.jit
    def _gdp_decode_step_kernel(
        S_ptr,          # (24, 64, 128) float32 (in-place updated!)
        q_ptr,          # (24, 128) float32
        k_ptr,          # (24, 3, 128) float32
        v_ptr,          # (24, 3, 64) float32
        b_ptr,          # (24, 3) float32
        alpha_ptr,      # (24,) float32
        out_ptr,        # (24, 64) float32
        V_BLOCK: tl.constexpr,
        K_DIM: tl.constexpr,
    ):
        """Fused single-launch Gated DeltaProduct (used for prefill step loop)."""
        pid_h = tl.program_id(0)
        pid_vb = tl.program_id(1)
        v_offs = pid_vb * V_BLOCK + tl.arange(0, V_BLOCK)
        k_offs = tl.arange(0, K_DIM)
        s_offs = pid_h * (64 * K_DIM) + v_offs[:, None] * K_DIM + k_offs[None, :]
        s_tile = tl.load(S_ptr + s_offs) * tl.load(alpha_ptr + pid_h)
        for j in range(3):
            kj = tl.load(k_ptr + pid_h * (3 * K_DIM) + j * K_DIM + k_offs)
            vj = tl.load(v_ptr + pid_h * (3 * 64) + j * 64 + v_offs)
            bj = tl.load(b_ptr + pid_h * 3 + j)
            u = tl.sum(s_tile * kj[None, :], axis=1)
            s_tile = s_tile + ((vj - u) * bj)[:, None] * kj[None, :]
        tl.store(S_ptr + s_offs, s_tile)
        qh = tl.load(q_ptr + pid_h * K_DIM + k_offs)
        tl.store(out_ptr + pid_h * 64 + v_offs, tl.sum(s_tile * qh[None, :], axis=1))

    @triton.jit
    def _wide_read_rmsnorm_decode_kernel(
        streams_ptr,    # (3, D) float32
        read_logit_ptr, # (3,) bf16/f32
        norm_w_ptr,     # (D,) bf16/f32
        out_ptr,        # (D,) bf16
        D: tl.constexpr, # 3072
        BLOCK_D: tl.constexpr, # 4096 (power of 2 >= 3072)
    ):
        """Single-launch wide-residual 3-stream mix + RMSNorm for T=1 decode."""
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        f0 = tl.sigmoid(tl.load(read_logit_ptr + 0).to(tl.float32))
        f1 = tl.sigmoid(tl.load(read_logit_ptr + 1).to(tl.float32))
        f2 = tl.sigmoid(tl.load(read_logit_ptr + 2).to(tl.float32))
        s0 = tl.load(streams_ptr + 0 * D + offs, mask=mask, other=0.0)
        s1 = tl.load(streams_ptr + 1 * D + offs, mask=mask, other=0.0)
        s2 = tl.load(streams_ptr + 2 * D + offs, mask=mask, other=0.0)
        mixed = s0 * f0 + s1 * f1 + s2 * f2
        inv_rms = tl.rsqrt(tl.sum(mixed * mixed) * (1.0 / D) + 1e-5)
        nw = tl.load(norm_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + offs, (mixed * inv_rms * nw).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _wide_write_decode_kernel(
        streams_ptr,    # (3, D) float32 (mutated in-place!)
        update_ptr,     # (D,) bf16
        write_logit_ptr,# (3,) bf16/f32
        ret_logit_ptr,  # (3,) bf16/f32
        D: tl.constexpr,
        MAX_FORGET: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Single-launch in-place wide-residual 3-stream update for T=1 decode."""
        pid = tl.program_id(0)
        offs = pid * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs < D
        u = tl.load(update_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        for s in range(3):
            ret = 1.0 - MAX_FORGET * tl.sigmoid(-tl.load(ret_logit_ptr + s).to(tl.float32))
            wr = 2.0 * tl.sigmoid(tl.load(write_logit_ptr + s).to(tl.float32))
            old = tl.load(streams_ptr + s * D + offs, mask=mask, other=0.0)
            tl.store(streams_ptr + s * D + offs, old * ret + u * wr, mask=mask)


# ---------------------------------------------------------------------------
# Public Kernel Dispatch API (Triton SM120 + Native scaled_mm + Fallbacks)
# ---------------------------------------------------------------------------
_FP4_LUT_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_fp4_lut(device: torch.device) -> torch.Tensor:
    lut = _FP4_LUT_CACHE.get(device)
    if lut is None:
        lut = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
             -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
            dtype=torch.float32,
            device=device,
        )
        _FP4_LUT_CACHE[device] = lut
    return lut


def quantize_act_mxfp8_swizzled(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D activation (M, K) to MXFP8 E4M3FN + SWIZZLE_32_4_4 E8M0 scales for scaled_mm."""
    M, K = x.shape
    blks = x.float().view(M, K // 32, 32)
    amax = blks.abs().amax(dim=-1)
    exp = torch.ceil(torch.log2(amax.clamp_min(1e-30) / 448.0)).to(torch.int32)
    e8m0_u8 = (exp + 127).clamp(1, 254).to(torch.uint8)
    sc = (e8m0_u8.to(torch.int32) << 23).view(torch.float32)
    x_fp8 = (blks / sc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(M, K)
    return x_fp8, swizzle_mxfp8_scales_32_4_4(e8m0_u8)


def dequant_mxfp8_torch(w: MXFP8Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    N, K = w.data.shape
    sc = (w.scales.to(torch.int32) << 23).view(torch.float32)
    out = w.data.float().view(N, K // 32, 32) * sc.unsqueeze(-1)
    return out.view(N, K).to(dtype)


def mxfp8_embedding_lookup(emb: MXFP8Tensor, token_ids: torch.Tensor, device: torch.device) -> torch.Tensor:
    ids_src = token_ids.to(emb.data.device, dtype=torch.long)
    rows_fp8 = emb.data.index_select(0, ids_src).float()
    rows_sc = (emb.scales.index_select(0, ids_src).to(torch.int32) << 23).view(torch.float32)
    T, D = rows_fp8.shape
    out = (rows_fp8.view(T, D // 32, 32) * rows_sc.unsqueeze(-1)).view(T, D)
    return out.to(device=device, dtype=torch.bfloat16)


def mxfp8_linear(
    x: torch.Tensor,
    w: MXFP8Tensor,
    use_triton: bool = True,
    apply_clamped_relu2: bool = False,
) -> torch.Tensor:
    """Compute x @ w.T where w is native MXFP8 (E4M3FN + E8M0/32), with optional fused clamped_relu2."""
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1])
    M, K = x2d.shape
    N = w.data.shape[0]

    if x2d.is_cuda:
        if M <= 4 and use_triton and _TRITON_IMPORTED:
            out = torch.empty((M, N), dtype=torch.bfloat16, device=x2d.device)
            block_k = 512 if (K % 512 == 0) else (256 if (K % 256 == 0) else 128)
            block_n = 4 if N >= 512 else 2
            grid = (triton.cdiv(N, block_n), M)
            _mxfp8_gemv_kernel[grid](
                x2d.contiguous(),
                w.data,
                w.scales,
                out,
                M,
                N,
                K=K,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                APPLY_CLAMPED_RELU2=apply_clamped_relu2,
                num_warps=4,
            )
            return out.view(*orig_shape[:-1], N)

        if w.scales_swizzled is not None and M >= 1 and N % 16 == 0:
            x_fp8, x_sc_sw = quantize_act_mxfp8_swizzled(x2d)
            out = F.scaled_mm(
                x_fp8,
                w.data.T,
                scale_a=x_sc_sw,
                scale_recipe_a=F.ScalingType.BlockWise1x32,
                scale_b=w.scales_swizzled,
                scale_recipe_b=F.ScalingType.BlockWise1x32,
                swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
                swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                output_dtype=torch.bfloat16,
            )
            if apply_clamped_relu2:
                out = clamped_relu2(out, 16.0)
            return out.view(*orig_shape[:-1], N)

    w_bf16 = dequant_mxfp8_torch(w, dtype=torch.bfloat16)
    out = F.linear(x2d.to(torch.bfloat16), w_bf16)
    if apply_clamped_relu2:
        out = clamped_relu2(out, 16.0)
    return out.view(*orig_shape[:-1], N)


def clamped_relu2(x: torch.Tensor, clamp_val: float = 16.0) -> torch.Tensor:
    c = clamp_val * torch.tanh(x.float() / clamp_val)
    r = torch.clamp_min(c, 0.0)
    return (r * r).to(x.dtype)


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms).to(x.dtype) * w.to(x.dtype)


def wide_read_rmsnorm_decode(
    streams: torch.Tensor,    # (1, 3, 3072) float32
    read_logit: torch.Tensor, # (3,)
    norm_w: torch.Tensor,     # (3072,)
    use_triton: bool = True,
) -> torch.Tensor:
    if streams.is_cuda and use_triton and _TRITON_IMPORTED and streams.shape[-1] == 3072:
        out = torch.empty((1, 3072), dtype=torch.bfloat16, device=streams.device)
        _wide_read_rmsnorm_decode_kernel[(1,)](
            streams, read_logit, norm_w, out, D=3072, BLOCK_D=4096, num_warps=8
        )
        return out
    f = torch.sigmoid(read_logit.float())
    mixed = torch.einsum("tsd,s->td", streams, f)
    return rms_norm(mixed, norm_w.float(), 1e-5).to(torch.bfloat16)


def wide_write_decode_inplace(
    streams: torch.Tensor,     # (1, 3, 3072) float32 (mutated in-place!)
    update: torch.Tensor,      # (1, 3072) bf16
    write_logit: torch.Tensor, # (3,)
    ret_logit: torch.Tensor,   # (3,)
    max_forget: float = 0.1,
    use_triton: bool = True,
) -> torch.Tensor:
    if streams.is_cuda and use_triton and _TRITON_IMPORTED and streams.shape[-1] == 3072:
        _wide_write_decode_kernel[(triton.cdiv(3072, 256),)](
            streams, update, write_logit, ret_logit, D=3072, MAX_FORGET=max_forget, BLOCK_D=256, num_warps=4
        )
        return streams
    ret = 1.0 - max_forget * torch.sigmoid(-ret_logit.float())
    wr = 2.0 * torch.sigmoid(write_logit.float())
    streams.mul_(ret[None, :, None]).add_(update.float()[:, None, :] * wr[None, :, None])
    return streams


def gdp_fused_decode_step(
    S: torch.Tensor,          # (24, 64, 128) float32 (mutated in-place!)
    qkv_conv_buf: torch.Tensor, # (3, 16896) bf16 (mutated in-place!)
    qkv_conv_w: torch.Tensor,   # (16896, 4) bf16
    gdp_in_out: torch.Tensor,   # (18528,) bf16 = [q(3072), k(9216), v(4608), gate(1536), b(72), a(24)]
    a_log: torch.Tensor,        # (24,)
    dt_bias: torch.Tensor,      # (24,)
    o_norm: torch.Tensor,       # (1536,)
    qkv_scratch: torch.Tensor,  # (16896,) float32 reusable
    out_buf: torch.Tensor,      # (1, 1536) bf16 reusable
) -> torch.Tensor:
    """Run fused conv1d+SiLU + L2-norm + 3x Householder GDP + RMSNormGated in ONLY 2 Triton launches!"""
    _gdp_conv1d_silu_decode_kernel[(triton.cdiv(16896, 256),)](
        gdp_in_out, qkv_conv_w, qkv_conv_buf, qkv_scratch, C=16896, BLOCK_C=256, num_warps=4
    )
    _gdp_full_step_decode_kernel[(24,)](
        S, qkv_scratch, gdp_in_out[16896:], a_log, dt_bias, o_norm, out_buf, K_DIM=128, V_DIM=64, num_warps=4
    )
    return out_buf


def mxfp4_moe_decode(
    z: torch.Tensor,
    w1_slab: torch.Tensor,
    s1_slab: torch.Tensor,
    w2_slab: torch.Tensor,
    s2_slab: torch.Tensor,
    slots: torch.Tensor,
    weights: torch.Tensor,
    mid_buf: torch.Tensor,
    partial_buf: torch.Tensor,
    use_triton: bool = True,
) -> torch.Tensor:
    k_exp = int(slots.shape[0])
    if z.is_cuda and use_triton and _TRITON_IMPORTED:
        z_c = z.contiguous().view(-1)
        _mxfp4_w1_clamped_relu2_kernel[(triton.cdiv(4096, 8), k_exp)](
            z_c,
            w1_slab,
            s1_slab,
            slots,
            mid_buf,
            N=4096,
            K_HALF=384,
            S_STRIDE=24,
            CLAMP_VAL=16.0,
            BLOCK_N=8,
            GROUPS_PER_STEP=8,
            num_warps=4,
        )
        _mxfp4_w2_weighted_kernel[(triton.cdiv(768, 4), k_exp)](
            mid_buf,
            w2_slab,
            s2_slab,
            slots,
            weights,
            partial_buf,
            N=768,
            K_HALF=2048,
            S_STRIDE=128,
            BLOCK_N=4,
            GROUPS_PER_STEP=16,
            num_warps=4,
        )
        return partial_buf[:k_exp].sum(dim=0)

    acc = torch.zeros(768, dtype=torch.float32, device=z.device)
    zf = z.float().view(1, 768)
    for i in range(k_exp):
        sl = int(slots[i].item())
        w1 = dequant_mxfp4_to_bf16(w1_slab[sl], s1_slab[sl], use_triton=False).float()
        w2 = dequant_mxfp4_to_bf16(w2_slab[sl], s2_slab[sl], use_triton=False).float()
        h = clamped_relu2(zf @ w1.T, 16.0) @ w2.T
        acc += h.squeeze(0) * weights[i]
    return acc


def dequant_mxfp4_to_bf16(
    w_u8: torch.Tensor,
    s_u8: torch.Tensor,
    out_buf: Optional[torch.Tensor] = None,
    use_triton: bool = True,
) -> torch.Tensor:
    N, k_half = w_u8.shape
    K = k_half * 2
    if out_buf is None:
        out_buf = torch.empty((N, K), dtype=torch.bfloat16, device=w_u8.device)

    if w_u8.is_cuda and use_triton and _TRITON_IMPORTED:
        _dequant_mxfp4_bf16_kernel[(triton.cdiv(N, 16), K // 32)](
            w_u8,
            s_u8,
            out_buf,
            N,
            K_HALF=k_half,
            S_STRIDE=K // 32,
            BLOCK_N=16,
            num_warps=4,
        )
        return out_buf

    lut = _get_fp4_lut(w_u8.device)
    lo = lut[(w_u8 & 0x0F).to(torch.long)]
    hi = lut[((w_u8 >> 4) & 0x0F).to(torch.long)]
    vals = torch.stack((lo, hi), dim=-1).view(N, K // 32, 32)
    sc = torch.where(
        s_u8 == 0,
        torch.tensor(2.0 ** -127, dtype=torch.float32, device=w_u8.device),
        (s_u8.to(torch.int32) << 23).view(torch.float32),
    )
    out_buf.copy_((vals * sc.unsqueeze(-1)).view(N, K).to(torch.bfloat16))
    return out_buf


def gdp_decode_step(
    S: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    b: torch.Tensor,
    alpha: torch.Tensor,
    use_triton: bool = True,
) -> torch.Tensor:
    if S.is_cuda and use_triton and _TRITON_IMPORTED:
        out = torch.empty((24, 64), dtype=torch.float32, device=S.device)
        _gdp_decode_step_kernel[(24, 4)](
            S, q.contiguous(), k.contiguous(), v.contiguous(), b.contiguous(), alpha.contiguous(), out,
            V_BLOCK=16, K_DIM=128, num_warps=4,
        )
        return out

    S.mul_(alpha[:, None, None])
    for j in range(3):
        kj = k[:, j, :]
        vj = v[:, j, :]
        u = torch.einsum("hvk,hk->hv", S, kj)
        diff = (vj - u) * b[:, j, None]
        S.add_(diff[:, :, None] * kj[:, None, :])
    return torch.einsum("hvk,hk->hv", S, q)
