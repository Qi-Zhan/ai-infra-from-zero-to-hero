"""Handwritten training primitives for Chapter 01."""

from __future__ import annotations

import math
from collections.abc import Iterable
import torch


# @region: cross_entropy
def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    logits_fp32 = logits.float().reshape(-1, logits.shape[-1])
    targets_flat = targets.reshape(-1)

    max_logits = logits_fp32.max(dim=-1, keepdim=True).values
    shifted = logits_fp32 - max_logits
    log_sum_exp = shifted.exp().sum(dim=-1).log()
    target_logits = shifted.gather(dim=-1, index=targets_flat.unsqueeze(-1)).squeeze(-1)
    return (log_sum_exp - target_logits).mean()


# @endregion: cross_entropy


# @region: clip_grad_norm
def clip_grad_norm(
    parameters: Iterable[torch.nn.Parameter],
    max_norm: float,
    eps: float = 1e-6,
) -> float:
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return 0.0

    total_norm_sq = sum(g.detach().float().pow(2).sum() for g in grads)
    total_norm = float(total_norm_sq.sqrt().item())
    if total_norm > max_norm:
        scale = max_norm / (total_norm + eps)
        for g in grads:
            g.mul_(scale)
    return total_norm


# @endregion: clip_grad_norm


# @region: cosine_lr
def cosine_lr_schedule(
    step: int,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
    cosine_steps: int,
) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * (step / warmup_steps)
    if step >= cosine_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, cosine_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


# @endregion: cosine_lr
