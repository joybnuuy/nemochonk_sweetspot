"""Full stateful NemoChonk-Nano-95B-A7B-Preview inference runtime for RTX 5060 Ti 16 GB (SM120)."""

from __future__ import annotations

import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Generator, Optional

import numpy as np
import torch
import torch.nn.functional as F
import zstandard as zstd

from .config import EngineConfig, ModelConfig, SamplingParams
from .expert_cache import TieredExpertCache
from .kernels import (
    clamped_relu2,
    dequant_mxfp4_to_bf16,
    dequant_mxfp8_torch,
    gdp_decode_step,
    gdp_fused_decode_step,
    mxfp4_moe_decode,
    mxfp8_embedding_lookup,
    mxfp8_linear,
    rms_norm,
    wide_read_rmsnorm_decode,
    wide_write_decode_inplace,
)
from .loader import MXFP8Tensor, SweetSpotPack, decode_e8_2bpw_blob, swizzle_mxfp8_scales_32_4_4
from .sampler import sample_token
from .tokenizer import StreamDecoder, TekkenTokenizer


@dataclass
class GenerationStats:
    prompt_tokens: int
    generated_tokens: int
    prefill_s: float
    decode_s: float
    ttft_s: float
    prefill_tps: float
    decode_tps: float
    cache_summary: str


def _concat_mxfp8(tensors: list[MXFP8Tensor], pre_swizzle: bool) -> MXFP8Tensor:
    """Concatenate MXFP8Tensors with identical K along output dim 0 (zero precision loss)."""
    data = torch.cat([t.data for t in tensors], dim=0).contiguous()
    scales = torch.cat([t.scales for t in tensors], dim=0).contiguous()
    sw = swizzle_mxfp8_scales_32_4_4(scales) if (pre_swizzle and data.is_cuda) else None
    return MXFP8Tensor(data=data, scales=scales, scales_swizzled=sw)


class GDPState:
    """Constant-size recurrent state + fused 3-tap causal conv buffer for one GDP layer."""

    def __init__(self, device: torch.device):
        self.S = torch.zeros((24, 64, 128), dtype=torch.float32, device=device)
        # Single contiguous buffer for [q(3072), k(9216), v(4608)] = 16,896 channels
        self.qkv_conv_buf = torch.zeros((3, 16896), dtype=torch.bfloat16, device=device)

    def reset(self) -> None:
        self.S.zero_()
        self.qkv_conv_buf.zero_()


class MQAKVCache:
    """KV + DSA indexer key cache for one Sparse MQA layer (1 KV head, head_dim=256)."""

    def __init__(self, max_seq_len: int, device: torch.device, use_fp8: bool = False):
        self.max_seq_len = max_seq_len
        self.use_fp8 = use_fp8
        dtype = torch.float8_e4m3fn if use_fp8 else torch.bfloat16
        self.k = torch.empty((max_seq_len, 256), dtype=dtype, device=device)
        self.v = torch.empty((max_seq_len, 256), dtype=dtype, device=device)
        if use_fp8:
            self.k_scale = torch.ones((max_seq_len, 1), dtype=torch.float32, device=device)
            self.v_scale = torch.ones((max_seq_len, 1), dtype=torch.float32, device=device)
        else:
            self.k_scale = None
            self.v_scale = None
        self.idx_k = torch.empty((max_seq_len, 128), dtype=torch.bfloat16, device=device)
        self.seq_len = 0

    def reset(self) -> None:
        self.seq_len = 0

    def append(self, k_new: torch.Tensor, v_new: torch.Tensor, idx_k_new: Optional[torch.Tensor] = None) -> int:
        T = int(k_new.shape[0])
        end = self.seq_len + T
        if end > self.max_seq_len:
            raise ValueError(f"Sequence length {end} exceeds configured max_seq_len={self.max_seq_len}")
        if self.use_fp8:
            ks = (k_new.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 448.0)
            vs = (v_new.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 448.0)
            self.k[self.seq_len : end] = (k_new.float() / ks).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            self.v[self.seq_len : end] = (v_new.float() / vs).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            self.k_scale[self.seq_len : end] = ks  # type: ignore[index]
            self.v_scale[self.seq_len : end] = vs  # type: ignore[index]
        else:
            self.k[self.seq_len : end] = k_new.to(torch.bfloat16)
            self.v[self.seq_len : end] = v_new.to(torch.bfloat16)
        if idx_k_new is not None:
            self.idx_k[self.seq_len : end] = idx_k_new.to(torch.bfloat16)
        self.seq_len = end
        return end

    def get_kv(self, end: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.use_fp8:
            k_out = (self.k[:end].float() * self.k_scale[:end]).to(torch.bfloat16)  # type: ignore[index]
            v_out = (self.v[:end].float() * self.v_scale[:end]).to(torch.bfloat16)  # type: ignore[index]
            return k_out, v_out
        return self.k[:end], self.v[:end]


class CPUMTPHead:
    """Optional CPU-resident MTP head (mtp_layers.0 + 512 E8-2bpw experts in RAM) + GPU LM head."""

    def __init__(self, weights: dict[str, torch.Tensor | MXFP8Tensor], pack: SweetSpotPack, max_seq_len: int):
        self.dctx = zstd.ZstdDecompressor()
        self.blobs = pack.load_mtp_experts_raw()
        self.decoded_cache: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self.decoded_cap = 48

        def _f32(name: str) -> np.ndarray:
            w = weights[name]
            if isinstance(w, MXFP8Tensor):
                return dequant_mxfp8_torch(w, torch.float32).numpy()
            return w.float().numpy()

        self.norm_e = _f32("mtp_norm_e.weight")
        self.norm_h = _f32("mtp_norm_h.weight")
        self.linear = _f32("mtp_linear.weight")
        self.norm_out = _f32("mtp_norm.weight")
        p = "mtp_layers.0"
        self.sc_norm = _f32(f"{p}.shortcut_moe_pre_norm.weight")
        self.anorm = _f32(f"{p}.attention_norm.weight")
        self.fnorm = _f32(f"{p}.ffn_norm.weight")
        self.wq = _f32(f"{p}.attention.wq.weight")
        self.wk = _f32(f"{p}.attention.wk.weight")
        self.wv = _f32(f"{p}.attention.wv.weight")
        self.wo = _f32(f"{p}.attention.wo.weight")
        self.gate = _f32(f"{p}.gate.weight")
        self.bias = _f32(f"{p}.router_biases")
        self.down = _f32(f"{p}.routed_expert_down_proj.weight")
        self.up = _f32(f"{p}.routed_expert_up_proj.weight")
        self.exp_norm = _f32(f"{p}.routed_expert_norm.weight")
        self.sw1 = _f32(f"{p}.shared_experts.w1.weight")
        self.sw2 = _f32(f"{p}.shared_experts.w2.weight")

        self.max_seq_len = max_seq_len
        self.kv_k = np.empty((max_seq_len, 256), dtype=np.float32)
        self.kv_v = np.empty((max_seq_len, 256), dtype=np.float32)
        self.seq_len = 0

    def reset(self) -> None:
        self.seq_len = 0

    def _get_expert(self, eid: int) -> tuple[np.ndarray, np.ndarray]:
        pair = self.decoded_cache.get(eid)
        if pair is not None:
            self.decoded_cache.move_to_end(eid)
            return pair
        b1, b2 = self.blobs[eid]
        w1 = decode_e8_2bpw_blob(b1, self.dctx)
        w2 = decode_e8_2bpw_blob(b2, self.dctx)
        self.decoded_cache[eid] = (w1, w2)
        if len(self.decoded_cache) > self.decoded_cap:
            self.decoded_cache.popitem(last=False)
        return w1, w2

    @staticmethod
    def _rms(x: np.ndarray, w: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        return (x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps))) * w

    @staticmethod
    def _clamped_relu2(x: np.ndarray) -> np.ndarray:
        r = np.maximum(16.0 * np.tanh(x / 16.0), 0.0)
        return r * r

    def step(self, next_embed_np: np.ndarray, prev_h_final_np: np.ndarray) -> np.ndarray:
        fused = np.concatenate(
            [self._rms(next_embed_np, self.norm_e), self._rms(prev_h_final_np, self.norm_h)],
            axis=-1,
        )
        h_mtp = fused @ self.linear.T
        routed_in = self._rms(h_mtp, self.sc_norm)
        attn_in = self._rms(h_mtp, self.anorm)

        q = (attn_in @ self.wq.T).reshape(16, 256)
        k = attn_in @ self.wk.T
        v = attn_in @ self.wv.T
        pos = self.seq_len
        if pos < self.max_seq_len:
            self.kv_k[pos] = k
            self.kv_v[pos] = v
            self.seq_len = pos + 1
        S = self.seq_len
        scores = (q @ self.kv_k[:S].T) * (256.0 ** -0.5)
        scores -= np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        attn_out = (probs @ self.kv_v[:S]).reshape(4096) @ self.wo.T
        h_post = h_mtp + attn_out

        logits = routed_in @ self.gate.T
        sig = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))
        sel = sig + self.bias
        tk = np.argpartition(-sel, 10)[:10]
        tw = sig[tk]
        tw = (tw / (np.sum(tw) + 1e-20)) * 3.16
        z = routed_in @ self.down.T
        acc = np.zeros(768, dtype=np.float32)
        for i in range(10):
            w1, w2 = self._get_expert(int(tk[i]))
            acc += (self._clamped_relu2(z @ w1.T) @ w2.T) * tw[i]
        routed_out = self._rms(acc, self.exp_norm) @ self.up.T

        shared_in = self._rms(h_post, self.fnorm)
        shared_out = self._clamped_relu2(shared_in @ self.sw1.T) @ self.sw2.T
        return self._rms(h_post + routed_out + shared_out, self.norm_out).astype(np.float32)


class NemoChonkEngine:
    """Complete NemoChonk-Nano-95B-A7B-Preview Blackwell SM120 Inference Engine."""

    def __init__(self, cfg: EngineConfig, verbose: bool = True):
        t0 = time.perf_counter()
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.pack = SweetSpotPack(cfg.model_dir)
        self.mcfg: ModelConfig = self.pack.config

        if verbose:
            print(f"[NemoChonkEngine] Loading tokenizer from {cfg.resolve_path('tekken.json')}...", flush=True)
        self.tokenizer = TekkenTokenizer(cfg.resolve_path("tekken.json"))

        if verbose:
            print(
                f"[NemoChonkEngine] Loading MXFP8 trunk ({'CPU' if cfg.embeddings_on_cpu else 'GPU'} embeddings)...",
                flush=True,
            )
        t_trunk = time.perf_counter()
        self.weights = self.pack.load_trunk(
            device=cfg.device,
            embeddings_on_cpu=cfg.embeddings_on_cpu,
            include_mtp=cfg.enable_mtp,
            pre_swizzle_scales=False,  # Swizzle AFTER fusing projections to save VRAM!
        )

        # Discover physical layer topology (44 blocks covering 72 sublayers)
        self.layer_indices = sorted({
            int(m.group(1))
            for k in self.weights
            for m in [re.match(r"^layers\.(\d+)\.", k)]
            if m
        })
        self.layer_meta: dict[int, dict[str, bool]] = {}
        self.moe_layer_indices: list[int] = []
        for idx in self.layer_indices:
            p = f"layers.{idx}"
            meta = {
                "has_attn": f"{p}.attention.wq.weight" in self.weights,
                "has_gdp": f"{p}.attention.wo_gate.weight" in self.weights,
                "has_moe": f"{p}.gate.weight" in self.weights,
                "has_dense": f"{p}.ffn.ffn.w1.weight" in self.weights,
            }
            self.layer_meta[idx] = meta
            if meta["has_moe"]:
                self.moe_layer_indices.append(idx)

        # Fuse co-input MXFP8 projections & conv weights (eliminates ~215 launches/tok, zero extra VRAM!)
        self._fuse_trunk_weights()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        if verbose:
            gpu_trunk_gb = sum(
                w.nbytes for w in self.weights.values()
                if (w.data.is_cuda if isinstance(w, MXFP8Tensor) else w.is_cuda)
            ) / 1e9
            print(f"  -> Trunk loaded & fused in {time.perf_counter() - t_trunk:.2f}s ({gpu_trunk_gb:.2f} GB VRAM)", flush=True)

        self.next_moe_map: dict[int, int] = {
            self.moe_layer_indices[i]: self.moe_layer_indices[i + 1]
            for i in range(len(self.moe_layer_indices) - 1)
        }

        # Pre-allocate stateful caches (32 GDP states + 8 MQA KV caches) and reusable GDP decode scratch
        self.gdp_states: dict[int, GDPState] = {}
        self.mqa_caches: dict[int, MQAKVCache] = {}
        for idx, meta in self.layer_meta.items():
            if meta["has_gdp"]:
                self.gdp_states[idx] = GDPState(self.device)
            elif meta["has_attn"]:
                self.mqa_caches[idx] = MQAKVCache(cfg.max_seq_len, self.device, use_fp8=cfg.kv_cache_fp8)
        self._gdp_qkv_scratch = torch.empty((16896,), dtype=torch.float32, device=self.device)
        self._gdp_out_scratch = torch.empty((1, 1536), dtype=torch.bfloat16, device=self.device)

        # Allocate tiered VRAM hot slab + RAM warm cache + async NVMe reader (auto-fits VRAM if slots==0!)
        self.expert_cache = TieredExpertCache(self.pack, cfg)
        if verbose:
            print(
                f"[NemoChonkEngine] Expert cache: {self.expert_cache.vram_cap} VRAM slots "
                f"({self.expert_cache.vram_gb:.2f} GB) + {self.expert_cache.ram_cap} RAM slots",
                flush=True,
            )

        # Optional CPU MTP head
        self.mtp_head: Optional[CPUMTPHead] = None
        if cfg.enable_mtp:
            if verbose:
                print("[NemoChonkEngine] Loading 512 MTP E8-2bpw experts into host RAM (~1.08 GB)...", flush=True)
            self.mtp_head = CPUMTPHead(self.weights, self.pack, cfg.max_seq_len)

        self.cur_pos = 0
        self._last_h_final_cpu: Optional[np.ndarray] = None
        self._last_mtp_margin: Optional[float] = None
        self._last_mtp_conf: float = 0.0
        self._last_mtp_pred: Optional[int] = None

        if verbose:
            if self.device.type == "cuda":
                alloc_gb = torch.cuda.memory_allocated(self.device) / 1e9
                free_gb, tot_gb = [b / 1e9 for b in torch.cuda.mem_get_info(self.device)]
                print(
                    f"[NemoChonkEngine] Ready in {time.perf_counter() - t0:.2f}s! "
                    f"VRAM allocated={alloc_gb:.2f} GB | free={free_gb:.2f}/{tot_gb:.2f} GB",
                    flush=True,
                )
            else:
                print(f"[NemoChonkEngine] Ready in {time.perf_counter() - t0:.2f}s (CPU mode)", flush=True)

    def _fuse_trunk_weights(self) -> None:
        """Fuse co-input linear projections & conv1d weights along dim 0 (no extra memory)."""
        pre_sw = self.device.type == "cuda"

        for idx, meta in self.layer_meta.items():
            p = f"layers.{idx}"
            if meta["has_gdp"]:
                keys = [
                    f"{p}.attention.wq.weight",
                    f"{p}.attention.wk.weight",
                    f"{p}.attention.wv.weight",
                    f"{p}.attention.wo_gate.weight",
                    f"{p}.attention.w_beta.weight",
                    f"{p}.attention.w_decay.weight",
                ]
                self.weights[f"{p}.attention.w_gdp_in"] = _concat_mxfp8(
                    [self.weights.pop(k) for k in keys],  # type: ignore[misc]
                    pre_swizzle=pre_sw,
                )
                ckeys = [
                    f"{p}.attention.q_conv1d.weight",
                    f"{p}.attention.k_conv1d.weight",
                    f"{p}.attention.v_conv1d.weight",
                ]
                self.weights[f"{p}.attention.qkv_conv_w"] = torch.cat(
                    [self.weights.pop(k) for k in ckeys], dim=0  # type: ignore[arg-type]
                ).contiguous()
            elif meta["has_attn"]:
                keys = [
                    f"{p}.attention.wq.weight",
                    f"{p}.attention.wk.weight",
                    f"{p}.attention.wv.weight",
                ]
                self.weights[f"{p}.attention.w_mqa_qkv"] = _concat_mxfp8(
                    [self.weights.pop(k) for k in keys],  # type: ignore[misc]
                    pre_swizzle=pre_sw,
                )

            if meta["has_moe"]:
                # Keep gate.weight accessible for lookahead prefetch AND fuse [gate, down_proj] for main forward!
                g_w: MXFP8Tensor = self.weights[f"{p}.gate.weight"]  # type: ignore[assignment]
                d_w: MXFP8Tensor = self.weights.pop(f"{p}.routed_expert_down_proj.weight")  # type: ignore[assignment]
                fused_gd = _concat_mxfp8([g_w, d_w], pre_swizzle=pre_sw)
                self.weights[f"{p}.w_moe_gate_down"] = fused_gd
                # Replace gate.weight with zero-copy slice view of fused_gd (0 extra VRAM!)
                self.weights[f"{p}.gate.weight"] = MXFP8Tensor(
                    data=fused_gd.data[:512],
                    scales=fused_gd.scales[:512],
                    scales_swizzled=None,
                )

        # Pre-swizzle remaining standalone MXFP8 GPU tensors (wo, shared_experts, dense ffn, up_proj) for fast prefill
        if pre_sw:
            for k, w in self.weights.items():
                if isinstance(w, MXFP8Tensor) and w.data.is_cuda and w.scales_swizzled is None:
                    if k not in ("tok_embeddings.weight", "output.weight") and not k.endswith(".gate.weight"):
                        w.scales_swizzled = swizzle_mxfp8_scales_32_4_4(w.scales)

    def close(self) -> None:
        self.expert_cache.close()

    def reset_state(self) -> None:
        for st in self.gdp_states.values():
            st.reset()
        for kv in self.mqa_caches.values():
            kv.reset()
        if self.mtp_head is not None:
            self.mtp_head.reset()
        self.cur_pos = 0
        self._last_h_final_cpu = None
        self._last_mtp_margin = None
        self._last_mtp_conf = 0.0
        self._last_mtp_pred = None

    # ------------------------------------------------------------------
    # Building Blocks
    # ------------------------------------------------------------------
    def _wide_read(self, streams: torch.Tensor, read_logit: torch.Tensor, norm_w: torch.Tensor) -> torch.Tensor:
        if streams.shape[0] == 1:
            return wide_read_rmsnorm_decode(streams, read_logit, norm_w, self.cfg.use_triton_kernels)
        f = torch.sigmoid(read_logit.float())
        mixed = torch.einsum("tsd,s->td", streams, f)
        return rms_norm(mixed, norm_w.float(), self.mcfg.norm_eps).to(torch.bfloat16)

    def _wide_write(
        self,
        streams: torch.Tensor,
        update: torch.Tensor,
        write_logit: torch.Tensor,
        retention_logit: torch.Tensor,
    ) -> torch.Tensor:
        if streams.shape[0] == 1:
            return wide_write_decode_inplace(
                streams, update, write_logit, retention_logit, self.mcfg.max_forget, self.cfg.use_triton_kernels
            )
        ret = 1.0 - self.mcfg.max_forget * torch.sigmoid(-retention_logit.float())
        wr = 2.0 * torch.sigmoid(write_logit.float())
        return streams * ret[None, :, None] + update.float()[:, None, :] * wr[None, :, None]

    def _run_gdp(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        p = f"layers.{idx}.attention"
        st = self.gdp_states[idx]
        T = int(x.shape[0])
        ut = self.cfg.use_triton_kernels

        # 1 fused MXFP8 launch for ALL 6 input projections [q(3072), k(9216), v(4608), gate(1536), b(72), a(24)]!
        proj = mxfp8_linear(x, self.weights[f"{p}.w_gdp_in"], ut)  # (T, 18528) bf16  # type: ignore[arg-type]

        if T == 1 and x.is_cuda and ut:
            # 2 fused Triton launches for ALL of conv1d + SiLU + L2-norm + 3x Householder + RMSNormGated!
            normed = gdp_fused_decode_step(
                st.S,
                st.qkv_conv_buf,
                self.weights[f"{p}.qkv_conv_w"],        # type: ignore[arg-type]
                proj[0],
                self.weights[f"{p}.decay.A_log"],       # type: ignore[arg-type]
                self.weights[f"{p}.decay.dt_bias"],     # type: ignore[arg-type]
                self.weights[f"{p}.o_norm.weight"],     # type: ignore[arg-type]
                self._gdp_qkv_scratch,
                self._gdp_out_scratch,
            )
            return mxfp8_linear(normed, self.weights[f"{p}.wo.weight"], ut)  # type: ignore[arg-type]

        # Multi-token prefill path (exact!)
        qkv_lin = proj[:, :16896]
        gate = proj[:, 16896 : 16896 + 1536]
        b_lin = proj[:, 16896 + 1536 : 16896 + 1536 + 72]
        a_lin = proj[:, 16896 + 1536 + 72 :]

        padded = torch.cat([st.qkv_conv_buf, qkv_lin], dim=0)
        st.qkv_conv_buf.copy_(padded[-3:])
        wf = self.weights[f"{p}.qkv_conv_w"].float()  # type: ignore[union-attr]
        conv_out = F.silu(
            padded[0:T].float() * wf[:, 0]
            + padded[1 : T + 1].float() * wf[:, 1]
            + padded[2 : T + 2].float() * wf[:, 2]
            + padded[3 : T + 3].float() * wf[:, 3]
        )
        q = conv_out[:, :3072].view(T, 24, 128)
        k = conv_out[:, 3072 : 3072 + 9216].view(T, 24, 3, 128)
        v = conv_out[:, 3072 + 9216 :].view(T, 24, 3, 64)

        b = torch.sigmoid(b_lin.float()).view(T, 24, 3)
        a_log = self.weights[f"{p}.decay.A_log"].float()      # type: ignore[union-attr]
        dt_bias = self.weights[f"{p}.decay.dt_bias"].float()  # type: ignore[union-attr]
        alpha = torch.exp(-torch.exp(a_log)[None, :] * F.softplus(a_lin.float() + dt_bias[None, :]))

        q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) * (128.0 ** -0.5)
        k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)

        out = torch.empty((T, 24, 64), dtype=torch.float32, device=x.device)
        for t in range(T):
            out[t] = gdp_decode_step(st.S, q[t], k[t], v[t], b[t], alpha[t], ut)

        g_out = (out.view(T, 1536) * F.silu(gate.float())).view(T, 24, 64)
        inv_rms = torch.rsqrt(g_out.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        o_norm = self.weights[f"{p}.o_norm.weight"].float()   # type: ignore[union-attr]
        normed = (g_out * inv_rms).view(T, 1536) * o_norm[None, :]
        return mxfp8_linear(normed.to(torch.bfloat16), self.weights[f"{p}.wo.weight"], ut)  # type: ignore[arg-type]

    def _run_mqa(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        p = f"layers.{idx}.attention"
        kv = self.mqa_caches[idx]
        T = int(x.shape[0])
        ut = self.cfg.use_triton_kernels

        # 1 fused MXFP8 launch for [q(4096), k(256), v(256)]!
        qkv = mxfp8_linear(x, self.weights[f"{p}.w_mqa_qkv"], ut)  # (T, 4608)  # type: ignore[arg-type]
        q = qkv[:, :4096].view(T, 16, 256)
        k = qkv[:, 4096 : 4352]
        v = qkv[:, 4352:]

        # Only compute DSA indexer keys if sequence can exceed 2048 tokens
        idx_k_new = None
        if self.cfg.max_seq_len > self.mcfg.dsa_topk:
            ik_raw = mxfp8_linear(x, self.weights[f"{p}.indexer.wk.weight"], ut)  # type: ignore[arg-type]
            ik_w = self.weights[f"{p}.indexer.k_norm.weight"]                     # type: ignore[assignment]
            ik_b = self.weights[f"{p}.indexer.k_norm.bias"]                       # type: ignore[assignment]
            idx_k_new = F.layer_norm(ik_raw.float(), (128,), ik_w.float(), ik_b.float(), self.mcfg.dsa_norm_eps).to(torch.bfloat16)  # type: ignore[union-attr]

        prev_len = kv.seq_len
        total_len = kv.append(k, v, idx_k_new)
        k_all, v_all = kv.get_kv(total_len)

        if total_len <= self.mcfg.dsa_topk:
            q_sdpa = q.transpose(0, 1).unsqueeze(0)
            k_sdpa = k_all.unsqueeze(0).unsqueeze(0).expand(1, 16, total_len, 256)
            v_sdpa = v_all.unsqueeze(0).unsqueeze(0).expand(1, 16, total_len, 256)
            if T == 1:
                attn = F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, scale=256.0 ** -0.5)
            elif prev_len == 0:
                attn = F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, is_causal=True, scale=256.0 ** -0.5)
            else:
                q_pos = torch.arange(prev_len, total_len, device=x.device)[:, None]
                k_pos = torch.arange(total_len, device=x.device)[None, :]
                attn = F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, attn_mask=(k_pos <= q_pos), scale=256.0 ** -0.5)
            attn_out = attn.squeeze(0).transpose(0, 1).contiguous().view(T, 4096)
        else:
            q_in_w = self.weights[f"{p}.indexer.q_input_norm.weight"].float()  # type: ignore[union-attr]
            q_in_b = self.weights[f"{p}.indexer.q_input_norm.bias"].float()    # type: ignore[union-attr]
            x_in = F.layer_norm(x.float(), (3072,), q_in_w, q_in_b, self.mcfg.dsa_norm_eps).to(torch.bfloat16)
            q_idx = mxfp8_linear(x_in, self.weights[f"{p}.indexer.wq_b.weight"], ut).view(T, 4, 128).float()  # type: ignore[arg-type]
            w_idx = F.linear(x.float(), self.weights[f"{p}.indexer.weights_proj.weight"].float())  # type: ignore[union-attr]
            k_idx = kv.idx_k[:total_len].float()
            idx_scores = torch.einsum("th,ths->ts", w_idx, torch.relu(torch.einsum("thd,sd->ths", q_idx, k_idx)))
            if T > 1:
                q_pos = torch.arange(prev_len, total_len, device=x.device)[:, None]
                k_pos = torch.arange(total_len, device=x.device)[None, :]
                idx_scores = idx_scores.masked_fill(k_pos > q_pos, -1e9)
            _, top_pos = torch.topk(idx_scores, self.mcfg.dsa_topk, dim=-1, sorted=False)

            attn_out = torch.empty((T, 16, 256), dtype=torch.bfloat16, device=x.device)
            for t in range(T):
                sel = top_pos[t]
                kt = k_all.index_select(0, sel).unsqueeze(0).unsqueeze(0).expand(1, 16, self.mcfg.dsa_topk, 256)
                vt = v_all.index_select(0, sel).unsqueeze(0).unsqueeze(0).expand(1, 16, self.mcfg.dsa_topk, 256)
                qt = q[t : t + 1].transpose(0, 1).unsqueeze(0)
                attn_out[t] = F.scaled_dot_product_attention(qt, kt, vt, scale=256.0 ** -0.5).squeeze(0).squeeze(1)
            attn_out = attn_out.view(T, 4096)

        return mxfp8_linear(attn_out, self.weights[f"{p}.wo.weight"], ut)  # type: ignore[arg-type]

    def _run_dense_ffn(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        p = f"layers.{idx}.ffn.ffn"
        ut = self.cfg.use_triton_kernels
        h = mxfp8_linear(x, self.weights[f"{p}.w1.weight"], ut, apply_clamped_relu2=True)  # type: ignore[arg-type]
        return mxfp8_linear(h, self.weights[f"{p}.w2.weight"], ut)  # type: ignore[arg-type]

    def _run_moe_decode(
        self,
        idx: int,
        z: torch.Tensor,           # (1, 768) bf16 (already computed in fused gate+down!)
        shared_in: torch.Tensor,   # (1, 3072) bf16
        chosen_eids: list[int],
        topk_w: torch.Tensor,      # (10,) float32 on CUDA
    ) -> torch.Tensor:
        p = f"layers.{idx}"
        ut = self.cfg.use_triton_kernels
        cache = self.expert_cache

        # Shared expert with fused clamped_relu2 (2 Triton launches instead of 7 PyTorch ops!)
        sw = mxfp8_linear(shared_in, self.weights[f"{p}.shared_experts.w1.weight"], ut, apply_clamped_relu2=True)  # type: ignore[arg-type]
        shared_out = mxfp8_linear(sw, self.weights[f"{p}.shared_experts.w2.weight"], ut)  # type: ignore[arg-type]

        # Finish fetching the 10 experts (already started async BEFORE mixer!) & execute fused SM120 MoE!
        vram_slots = cache.fetch_experts(idx, chosen_eids, record_stats=True)
        slots_t = torch.tensor(vram_slots, dtype=torch.int32, device=self.device)
        routed_acc = mxfp4_moe_decode(
            z[0],
            cache.w1_slab,
            cache.s1_slab,
            cache.w2_slab,
            cache.s2_slab,
            slots_t,
            topk_w,
            cache.mid_buf,
            cache.partial_buf,
            use_triton=ut,
        ).unsqueeze(0)

        exp_norm = self.weights[f"{p}.routed_expert_norm.weight"]  # type: ignore[assignment]
        routed_normed = rms_norm(routed_acc, exp_norm.float(), self.mcfg.norm_eps).to(torch.bfloat16)  # type: ignore[union-attr]
        routed_out = mxfp8_linear(routed_normed, self.weights[f"{p}.routed_expert_up_proj.weight"], ut)  # type: ignore[arg-type]
        return routed_out + shared_out

    def _run_moe_prefill(
        self,
        idx: int,
        routed_in: torch.Tensor,
        shared_in: torch.Tensor,
    ) -> torch.Tensor:
        """Exact prefill MoE (PSR strictly OFF!) batching tokens per unique active expert."""
        p = f"layers.{idx}"
        T = int(routed_in.shape[0])
        ut = self.cfg.use_triton_kernels
        cache = self.expert_cache

        gd = mxfp8_linear(routed_in, self.weights[f"{p}.w_moe_gate_down"], ut)  # (T, 1280)  # type: ignore[arg-type]
        logits = gd[:, :512].float()
        z = gd[:, 512:]

        sig_s = torch.sigmoid(logits)
        sel_s = sig_s + self.weights[f"{p}.router_biases"].float()[None, :]  # type: ignore[union-attr]
        _, topk_ids = torch.topk(sel_s, self.mcfg.num_experts_per_tok, dim=-1, sorted=True)
        topk_w = torch.gather(sig_s, 1, topk_ids)
        topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)) * self.mcfg.routed_scale

        tk_cpu = topk_ids.cpu().numpy()
        tw_cpu = topk_w.cpu().numpy()
        expert_tokens: dict[int, tuple[list[int], list[float]]] = {}
        for t in range(T):
            for k in range(self.mcfg.num_experts_per_tok):
                eid = int(tk_cpu[t, k])
                entry = expert_tokens.get(eid)
                if entry is None:
                    expert_tokens[eid] = ([t], [float(tw_cpu[t, k])])
                else:
                    entry[0].append(t)
                    entry[1].append(float(tw_cpu[t, k]))

        unique_eids = sorted(expert_tokens.keys())
        routed_acc = torch.zeros((T, 768), dtype=torch.float32, device=self.device)

        batch_sz = 16
        for i0 in range(0, len(unique_eids), batch_sz):
            sub_eids = unique_eids[i0 : i0 + batch_sz]
            vslots = cache.fetch_experts(idx, sub_eids, record_stats=False)
            for eid, sl in zip(sub_eids, vslots):
                tok_list, w_list = expert_tokens[eid]
                tok_t = torch.tensor(tok_list, dtype=torch.long, device=self.device)
                w_t = torch.tensor(w_list, dtype=torch.float32, device=self.device).unsqueeze(-1)
                z_sub = z.index_select(0, tok_t)
                if len(tok_list) == 1 and ut:
                    sl_t = torch.tensor([sl], dtype=torch.int32, device=self.device)
                    wt_t = torch.tensor([w_list[0]], dtype=torch.float32, device=self.device)
                    routed_acc[tok_list[0]] += mxfp4_moe_decode(
                        z_sub[0],
                        cache.w1_slab, cache.s1_slab, cache.w2_slab, cache.s2_slab,
                        sl_t, wt_t, cache.mid_buf, cache.partial_buf, use_triton=True,
                    )
                else:
                    w1_bf16 = dequant_mxfp4_to_bf16(cache.w1_slab[sl], cache.s1_slab[sl], cache.prefill_w1_bf16, ut)
                    w2_bf16 = dequant_mxfp4_to_bf16(cache.w2_slab[sl], cache.s2_slab[sl], cache.prefill_w2_bf16, ut)
                    h1 = clamped_relu2(F.linear(z_sub, w1_bf16), self.mcfg.squared_relu_tanh_clamp_scale)
                    h2 = F.linear(h1, w2_bf16).float()
                    routed_acc.index_add_(0, tok_t, h2 * w_t)

        exp_norm = self.weights[f"{p}.routed_expert_norm.weight"]  # type: ignore[assignment]
        routed_normed = rms_norm(routed_acc, exp_norm.float(), self.mcfg.norm_eps).to(torch.bfloat16)  # type: ignore[union-attr]
        routed_out = mxfp8_linear(routed_normed, self.weights[f"{p}.routed_expert_up_proj.weight"], ut)  # type: ignore[arg-type]

        sw = mxfp8_linear(shared_in, self.weights[f"{p}.shared_experts.w1.weight"], ut, apply_clamped_relu2=True)  # type: ignore[arg-type]
        shared_out = mxfp8_linear(sw, self.weights[f"{p}.shared_experts.w2.weight"], ut)  # type: ignore[arg-type]
        return routed_out + shared_out

    # ------------------------------------------------------------------
    # Forward Passes (Prefill & Decode)
    # ------------------------------------------------------------------
    @torch.inference_mode()
    def forward_tokens(self, token_ids: list[int], is_decode: bool = False) -> torch.Tensor:
        """Run exact NemoChonk forward pass on token_ids; returns FP32 logits (V,) for last token."""
        ids_t = torch.tensor(token_ids, dtype=torch.long)
        embeds = mxfp8_embedding_lookup(self.weights["tok_embeddings.weight"], ids_t, self.device)  # type: ignore[arg-type]
        T = len(token_ids)
        streams = embeds.float().unsqueeze(1).expand(T, self.mcfg.num_residuals, self.mcfg.dim).clone()
        ut = self.cfg.use_triton_kernels

        for idx in self.layer_indices:
            p = f"layers.{idx}"
            meta = self.layer_meta[idx]
            routed_in = None
            z_dec = None
            chosen_eids: Optional[list[int]] = None
            topk_w: Optional[torch.Tensor] = None

            # Shortcut-MoE reads BEFORE mixer writes!
            if meta["has_moe"]:
                routed_in = self._wide_read(
                    streams,
                    self.weights[f"{p}.shortcut_moe_reader.read_logit"],  # type: ignore[arg-type]
                    self.weights[f"{p}.shortcut_moe_pre_norm.weight"],    # type: ignore[arg-type]
                )
                if is_decode and T == 1:
                    # 1 fused MXFP8 launch computes BOTH router logits (512) AND latent z (768)!
                    gd = mxfp8_linear(routed_in, self.weights[f"{p}.w_moe_gate_down"], ut)  # (1, 1280)  # type: ignore[arg-type]
                    r_logits = gd[0, :512].float()
                    z_dec = gd[:, 512:]
                    sig_s = torch.sigmoid(r_logits)
                    sel_s = sig_s + self.weights[f"{p}.router_biases"].float()  # type: ignore[union-attr]

                    # Compute lookahead scores on GPU BEFORE the single CPU sync if prefetch is active
                    next_idx = self.next_moe_map.get(idx) if self.cfg.prefetch_enabled else None
                    next_scores_gpu = None
                    if next_idx is not None and len(self.expert_cache._inflight) < max(self.cfg.prefetch_max_per_layer * 2, 4):
                        np_p = f"layers.{next_idx}"
                        next_norm = self.weights[f"{np_p}.shortcut_moe_pre_norm.weight"]  # type: ignore[assignment]
                        approx_in = rms_norm(routed_in, next_norm, self.mcfg.norm_eps)    # type: ignore[arg-type]
                        nl = mxfp8_linear(approx_in, self.weights[f"{np_p}.gate.weight"], ut).float().squeeze(0)  # type: ignore[arg-type]
                        next_scores_gpu = torch.sigmoid(nl) + self.weights[f"{np_p}.router_biases"].float()  # type: ignore[union-attr]

                    chosen_eids, topk_w = self.expert_cache.select_experts_with_psr(
                        idx, sig_s, sel_s, is_decode=True, mtp_margin=self._last_mtp_margin
                    )
                    # Kick off current-layer misses + next-layer lookahead BEFORE mixer runs!
                    self.expert_cache.start_fetch_async(idx, chosen_eids)
                    if next_scores_gpu is not None and next_idx is not None:
                        self.expert_cache.submit_prefetch(next_idx, next_scores_gpu.cpu().numpy())

            if meta["has_attn"]:
                mix_in = self._wide_read(
                    streams,
                    self.weights[f"{p}.attention_connection.reader.read_logit"],  # type: ignore[arg-type]
                    self.weights[f"{p}.attention_norm.weight"],                   # type: ignore[arg-type]
                )
                mix_out = self._run_gdp(idx, mix_in) if meta["has_gdp"] else self._run_mqa(idx, mix_in)
                streams = self._wide_write(
                    streams,
                    mix_out,
                    self.weights[f"{p}.attention_connection.writer.write_logit"],               # type: ignore[arg-type]
                    self.weights[f"{p}.attention_connection.writer.discount.retention_logit"],  # type: ignore[arg-type]
                )

            if meta["has_dense"]:
                ffn_in = self._wide_read(
                    streams,
                    self.weights[f"{p}.ffn_connection.reader.read_logit"],  # type: ignore[arg-type]
                    self.weights[f"{p}.ffn_norm.weight"],                   # type: ignore[arg-type]
                )
                ffn_out = self._run_dense_ffn(idx, ffn_in)
                streams = self._wide_write(
                    streams,
                    ffn_out,
                    self.weights[f"{p}.ffn_connection.writer.write_logit"],               # type: ignore[arg-type]
                    self.weights[f"{p}.ffn_connection.writer.discount.retention_logit"],  # type: ignore[arg-type]
                )

            if meta["has_moe"]:
                shared_in = self._wide_read(
                    streams,
                    self.weights[f"{p}.ffn_connection.reader.read_logit"],  # type: ignore[arg-type]
                    self.weights[f"{p}.ffn_norm.weight"],                   # type: ignore[arg-type]
                )
                if is_decode and T == 1 and chosen_eids is not None and topk_w is not None and z_dec is not None:
                    moe_out = self._run_moe_decode(idx, z_dec, shared_in, chosen_eids, topk_w)
                else:
                    moe_out = self._run_moe_prefill(idx, routed_in, shared_in)  # type: ignore[arg-type]
                streams = self._wide_write(
                    streams,
                    moe_out,
                    self.weights[f"{p}.ffn_connection.writer.write_logit"],               # type: ignore[arg-type]
                    self.weights[f"{p}.ffn_connection.writer.discount.retention_logit"],  # type: ignore[arg-type]
                )

        h_final = self._wide_read(
            streams,
            self.weights["wide_residual_readout.read_logit"],  # type: ignore[arg-type]
            self.weights["norm.weight"],                       # type: ignore[arg-type]
        )
        self.cur_pos += T
        if is_decode:
            self.expert_cache.stats.decode_tokens += T

        if self.mtp_head is not None:
            self._last_h_final_cpu = h_final[-1].float().cpu().numpy()

        return mxfp8_linear(h_final[-1:], self.weights["output.weight"], ut).float().squeeze(0)  # type: ignore[arg-type]

    @torch.inference_mode()
    def _update_mtp_confidence(self, sampled_token_id: int) -> None:
        if self.mtp_head is None or self._last_h_final_cpu is None:
            self._last_mtp_margin = None
            return
        emb = mxfp8_embedding_lookup(
            self.weights["tok_embeddings.weight"],  # type: ignore[arg-type]
            torch.tensor([sampled_token_id], dtype=torch.long),
            torch.device("cpu"),
        ).float().squeeze(0).numpy()
        h_mtp_out = self.mtp_head.step(emb, self._last_h_final_cpu)
        h_gpu = torch.from_numpy(h_mtp_out).to(device=self.device, dtype=torch.bfloat16).unsqueeze(0)
        mtp_logits = mxfp8_linear(h_gpu, self.weights["output.weight"], self.cfg.use_triton_kernels).float().squeeze(0)  # type: ignore[arg-type]
        top2_vals, top2_idx = torch.topk(mtp_logits, 2)
        self._last_mtp_margin = float((top2_vals[0] - top2_vals[1]).item())
        self._last_mtp_pred = int(top2_idx[0].item())
        top64 = torch.topk(mtp_logits, 64).values
        self._last_mtp_conf = float(torch.softmax(top64, dim=-1)[0].item())

    # ------------------------------------------------------------------
    # High-Level Streaming Generation API
    # ------------------------------------------------------------------
    def generate_stream(
        self,
        prompt_ids: list[int],
        sampling: Optional[SamplingParams] = None,
        reset: bool = True,
        prefill_chunk_size: int = 128,
    ) -> Generator[tuple[str, Optional[GenerationStats]], None, None]:
        if sampling is None:
            sampling = SamplingParams()
        if reset:
            self.reset_state()
        self.expert_cache.stats.reset()

        gen = None
        if sampling.seed is not None:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(sampling.seed)

        t_start = time.perf_counter()
        logits = None
        for i0 in range(0, len(prompt_ids), prefill_chunk_size):
            chunk = prompt_ids[i0 : i0 + prefill_chunk_size]
            logits = self.forward_tokens(chunk, is_decode=False)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t_prefill_end = time.perf_counter()
        prefill_s = t_prefill_end - t_start

        assert logits is not None
        decoder = StreamDecoder(self.tokenizer, skip_special_tokens=True)
        generated_ids: list[int] = []
        stop_set = set(sampling.stop_token_ids)

        next_tid = sample_token(logits, sampling, generated_ids, gen)
        ttft_s = time.perf_counter() - t_start

        t_decode_start = time.perf_counter()
        for step in range(sampling.max_tokens):
            if next_tid in stop_set:
                break
            generated_ids.append(next_tid)
            piece = decoder.push(next_tid)
            if piece:
                yield piece, None

            if step + 1 >= sampling.max_tokens:
                break

            if self.mtp_head is not None:
                self._update_mtp_confidence(next_tid)

            logits = self.forward_tokens([next_tid], is_decode=True)
            next_tid = sample_token(logits, sampling, generated_ids, gen)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        decode_s = max(time.perf_counter() - t_decode_start, 1e-6)
        tail = decoder.flush()

        n_gen = len(generated_ids)
        n_dec = max(n_gen - 1, 1)
        stats = GenerationStats(
            prompt_tokens=len(prompt_ids),
            generated_tokens=n_gen,
            prefill_s=prefill_s,
            decode_s=decode_s,
            ttft_s=ttft_s,
            prefill_tps=len(prompt_ids) / max(prefill_s, 1e-6),
            decode_tps=n_dec / decode_s if n_gen > 1 else 0.0,
            cache_summary=self.expert_cache.stats.summary(),
        )
        yield tail, stats
