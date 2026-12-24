"""Token sampler supporting greedy, temperature, top-k, top-p, min-p, and repetition penalty."""

from __future__ import annotations

import math
from typing import Optional

import torch

from .config import SamplingParams


def sample_token(
    logits: torch.Tensor,  # (V,) float32 on CUDA or CPU
    params: SamplingParams,
    generated_ids: Optional[list[int]] = None,
    generator: Optional[torch.Generator] = None,
) -> int:
    """Sample next token ID from (vocab_size,) float32 logits."""
    l = logits.float().clone()

    # Repetition penalty
    if params.repetition_penalty != 1.0 and generated_ids:
        seen = torch.tensor(list(set(generated_ids[-256:])), dtype=torch.long, device=l.device)
        vals = l.index_select(0, seen)
        vals = torch.where(vals > 0, vals / params.repetition_penalty, vals * params.repetition_penalty)
        l.index_copy_(0, seen, vals)

    # Greedy decoding
    if params.temperature <= 0.0:
        return int(torch.argmax(l).item())

    l.div_(params.temperature)

    # Top-k filter (fast pre-filter on 262k vocab)
    top_k = params.top_k if params.top_k > 0 else 0
    if top_k > 0 and top_k < l.numel():
        top_vals, top_idx = torch.topk(l, top_k)
    else:
        # Restrict softmax/sorting to top-1024 for speed (tail beyond top-1024 has negligible mass)
        cap = min(1024, l.numel())
        top_vals, top_idx = torch.topk(l, cap)

    # min_p filter (exact in log-space: logit >= max_logit + log(min_p))
    if params.min_p > 0.0:
        thresh = top_vals[0] + math.log(params.min_p)
        mask = top_vals >= thresh
        if mask.any():
            top_vals = top_vals[mask]
            top_idx = top_idx[mask]

    probs = torch.softmax(top_vals, dim=-1)

    # top_p (nucleus) filter
    if 0.0 < params.top_p < 1.0 and probs.numel() > 1:
        cum = torch.cumsum(probs, dim=-1)
        keep = (cum - probs) < params.top_p
        keep[0] = True
        probs = probs[keep]
        top_idx = top_idx[keep]
        probs = probs / probs.sum()

    pick = torch.multinomial(probs, num_samples=1, generator=generator)
    return int(top_idx[pick].item())
