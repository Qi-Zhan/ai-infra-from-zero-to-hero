"""Chapter 03: FlashAttention-2 and Triton fused operators."""

from .flash_attn import FlashAttention2, flash_attention, flash_attention_forward
from .patch import patch_qwen3_triton, qwen3_chunked_loss
from .triton_ops import (
    chunked_linear_cross_entropy,
    fused_cross_entropy,
    fused_rms_norm,
    fused_rope,
)

__all__ = [
    "FlashAttention2",
    "flash_attention",
    "flash_attention_forward",
    "fused_rms_norm",
    "fused_rope",
    "fused_cross_entropy",
    "chunked_linear_cross_entropy",
    "patch_qwen3_triton",
    "qwen3_chunked_loss",
]
