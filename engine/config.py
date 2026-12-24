"""Configuration dataclasses for NemoChonk-Nano-95B-A7B-Preview and engine runtime."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelConfig:
    dim: int = 3072
    n_layers: int = 72
    head_dim: int = 256
    hidden_dim: int = 12288
    n_heads: int = 16
    n_kv_heads: int = 1
    norm_eps: float = 1e-5
    vocab_size: int = 262144
    max_position_embeddings: int = 1048576
    hybrid_layer_pattern: str = ""
    squared_relu_tanh_clamp_scale: float = 16.0

    # MoE
    num_experts: int = 512
    num_experts_per_tok: int = 10
    routed_scale: float = 3.16
    expert_hidden_dim: int = 4096
    expert_latent_dim: int = 768
    num_shared_experts: int = 1

    # GDP (Gated DeltaProduct)
    gdp_n_qk_heads: int = 24
    gdp_n_v_heads: int = 24
    gdp_qk_head_dim: int = 128
    gdp_v_head_dim: int = 64
    gdp_conv_kernel_size: int = 4
    gdp_num_householder: int = 3

    # Wide residual
    num_residuals: int = 3
    max_forget: float = 0.1

    # DSA (Dynamic Sparse Attention)
    dsa_topk: int = 2048
    dsa_n_heads: int = 4
    dsa_head_dim: int = 128
    dsa_norm_eps: float = 1e-6

    # MTP
    mtp_n_layers: int = 1
    mtp_depth: int = 3

    @classmethod
    def from_json(cls, path: str) -> "ModelConfig":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        moe = d.get("moe", {})
        gdp = d.get("gdp", {})
        dsa = d.get("dsa", {})
        mtp = d.get("mtp", {})
        wr = d.get("residual", {}).get("wide_residual", {})
        return cls(
            dim=d["dim"],
            n_layers=d["n_layers"],
            head_dim=d["head_dim"],
            hidden_dim=d["hidden_dim"],
            n_heads=d["n_heads"],
            n_kv_heads=d["n_kv_heads"],
            norm_eps=d["norm_eps"],
            vocab_size=d["vocab_size"],
            max_position_embeddings=d.get("max_position_embeddings", 1048576),
            hybrid_layer_pattern=d["hybrid_layer_pattern"],
            squared_relu_tanh_clamp_scale=d.get("squared_relu_tanh_clamp_scale", 16.0),
            num_experts=moe.get("num_experts", 512),
            num_experts_per_tok=moe.get("num_experts_per_tok", 10),
            routed_scale=moe.get("routed_scale", 3.16),
            expert_hidden_dim=moe.get("expert_hidden_dim", 4096),
            expert_latent_dim=moe.get("expert_latent_dim", 768),
            num_shared_experts=moe.get("num_shared_experts", 1),
            gdp_n_qk_heads=gdp.get("n_qk_heads", 24),
            gdp_n_v_heads=gdp.get("n_v_heads", 24),
            gdp_qk_head_dim=gdp.get("qk_head_dim", 128),
            gdp_v_head_dim=gdp.get("v_head_dim", 64),
            gdp_conv_kernel_size=gdp.get("conv_kernel_size", 4),
            gdp_num_householder=gdp.get("num_householder", 3),
            num_residuals=wr.get("num_residuals", 3),
            max_forget=wr.get("retention", {}).get("max_forget", 0.1),
            dsa_topk=dsa.get("topk", 2048),
            dsa_n_heads=dsa.get("n_heads", 4),
            dsa_head_dim=dsa.get("head_dim", 128),
            dsa_norm_eps=dsa.get("norm_eps", 1e-6),
            mtp_n_layers=mtp.get("n_layers", 1),
            mtp_depth=mtp.get("depth", 3),
        )


@dataclass
class EngineConfig:
    model_dir: str = "model"
    device: str = "cuda"

    # Memory budgets
    # Target RTX 5060 Ti 16 GB (WDDM) + 16 GB system RAM
    # vram_expert_slots=0 auto-sizes from torch.cuda.mem_get_info() with WDDM safety headroom!
    vram_expert_slots: int = 0             # 0 = auto-fit leaving vram_headroom_gb free (avoids WDDM paging!)
    vram_headroom_gb: float = 3.8          # WDDM headroom to keep 100% of weights in 448 GB/s GDDR7
    ram_expert_slots: int = 1200           # ~4.0 GB exclusive unpacked warm cache in host RAM (0.53ms H2D, 0 Zstd!)
    embeddings_on_cpu: bool = True         # Saves 0.83 GB VRAM (+248 hot VRAM expert slots!) for <10us lookup
    max_seq_len: int = 16384               # Pre-allocated KV cache length (8 MQA layers = ~134 MB @ 16K BF16)
    kv_cache_fp8: bool = False             # Store MQA KV cache in FP8 (halves KV VRAM for 64K-128K contexts)

    # NVMe I/O & Async Prefetching
    use_unbuffered_io: bool = True         # Windows FILE_FLAG_NO_BUFFERING on 4KB-aligned main_experts_pack.bin
    io_threads: int = 8                    # Background NVMe read + Zstd decode worker threads
    prefetch_enabled: bool = False         # Optional 1-layer FD lookahead (demand-overlap is ALWAYS active!)
    prefetch_fd_beta: float = 25.0         # Inverse temperature for Fermi-Dirac calibration
    prefetch_threshold: float = 0.65       # Minimum FD marginal probability to issue prefetch
    prefetch_max_per_layer: int = 2        # Queue cap to prevent NVMe head-of-line blocking

    # Cache-aware Routing (PSR) — decode only! Always disabled during prefill.
    psr_enabled: bool = True
    psr_delta_min: float = 0.02
    psr_delta_max: float = 0.15
    psr_gamma: float = 1.5
    psr_protect_k: int = 5                 # Always keep top-k exact experts untouched

    # MTP (Multi-Token Prediction) — optional CPU-pinned 2.0 bpw E8 experts + GPU LM head
    enable_mtp: bool = False               # Loads 1.08 GB mtp_experts_e8_2bpw.bin into RAM for MTP-PSR & speculation
    mtp_speculate: bool = False            # Confidence-gated 1-3 token speculative decoding (requires enable_mtp)
    mtp_conf_high: float = 0.95            # Draft 3 tokens above this confidence
    mtp_conf_med: float = 0.80             # Draft 1 token above this confidence

    # Kernel selection
    use_triton_kernels: bool = True        # Use custom SM120 Triton W4A16/W8A16 fused kernels

    def resolve_path(self, filename: str) -> str:
        return os.path.join(self.model_dir, filename)


@dataclass
class SamplingParams:
    max_tokens: int = 256
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 0
    min_p: float = 0.005
    repetition_penalty: float = 1.0
    stop_token_ids: list[int] = field(default_factory=lambda: [2])  # </s>
    seed: Optional[int] = None
