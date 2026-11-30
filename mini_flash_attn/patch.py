"""Non-invasive Triton kernel integration for Chapter 01's `Qwen3Model` (Chapter 03)."""

from __future__ import annotations

import types

import torch

from qwen3.model import GQAAttention, Qwen3Model, RMSNorm, RotaryEmbedding

from .flash_attn import flash_attention
from .triton_ops import chunked_linear_cross_entropy, fused_rms_norm, fused_rope


def _triton_rmsnorm_forward(self: RMSNorm, x: torch.Tensor) -> torch.Tensor:
    return fused_rms_norm(x, self.weight, self.eps)


def _triton_rope_forward(
    self: RotaryEmbedding,
    x: torch.Tensor,
    positions: torch.Tensor | None = None,
) -> torch.Tensor:
    seq_len = x.shape[-2]
    if positions is not None and positions.ndim > 1:
        return RotaryEmbedding.forward(self, x, positions)
    cos, sin = self.lookup(seq_len, positions)
    return fused_rope(x, cos, sin)


def _triton_gqa_forward(self: GQAAttention, x: torch.Tensor) -> torch.Tensor:
    bsz, seq_len, _ = x.shape
    q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim)
    k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
    v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim)

    q = self.rotary(self.q_norm(q).transpose(1, 2))
    k = self.rotary(self.k_norm(k).transpose(1, 2))
    v = v.transpose(1, 2)

    out = flash_attention(q, k, v, is_causal=True)
    out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.num_heads * self.head_dim)
    return self.o_proj(out)


def patch_qwen3_triton(model: Qwen3Model) -> Qwen3Model:
    """Replace RMSNorm, RoPE, and GQA Attention forward methods with Triton kernels in-place."""
    for module in model.modules():
        if isinstance(module, RMSNorm):
            module.forward = types.MethodType(_triton_rmsnorm_forward, module)
        elif isinstance(module, RotaryEmbedding):
            module.forward = types.MethodType(_triton_rope_forward, module)
        elif isinstance(module, GQAAttention):
            module.forward = types.MethodType(_triton_gqa_forward, module)
    return model


def qwen3_chunked_loss(
    model: Qwen3Model,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Run Qwen3 backbone + chunked linear cross-entropy without materializing [B*S, V] logits."""
    x = model.embed_tokens(input_ids)
    for layer in model.layers:
        x = layer(x)
    hidden = model.norm(x)
    return chunked_linear_cross_entropy(hidden, model.lm_head.weight, targets, chunk_size=chunk_size)
