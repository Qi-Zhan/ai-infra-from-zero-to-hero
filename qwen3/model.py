"""
Handwritten Qwen3 Dense architecture
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Qwen3Config


# @region: rmsnorm
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        rms_inv = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * rms_inv * self.weight.float()).to(x.dtype)


# @endregion: rmsnorm


# @region: rope
# @region: core
class RotaryEmbedding(nn.Module):
    def __init__(
        self, head_dim: int, *, max_position_embeddings: int, theta: float = 1_000_000.0
    ) -> None:
        super().__init__()
        if head_dim % 2:
            raise ValueError("RoPE requires an even head_dim")
        dims = torch.arange(0, head_dim, 2, dtype=torch.float32)
        inv_freq = 1.0 / (theta ** (dims / head_dim))
        positions = torch.arange(max_position_embeddings, dtype=torch.float32)
        angles = torch.outer(positions, inv_freq)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    # @endregion: core

    def _apply(self, fn, recurse=True):
        # Module.to() also casts floating buffers. Move the original FP32 tables
        # directly to the destination device when a lower precision is requested.
        def preserve_precision(table):
            target = fn(table.new_empty(0))
            if target.dtype != table.dtype:
                return table.to(device=target.device)
            return fn(table)

        return super()._apply(preserve_precision, recurse=recurse)

    def lookup(self, seq_len: int, positions: torch.Tensor | None = None):
        if positions is None:
            if seq_len > self.cos.size(0):
                raise ValueError("sequence exceeds max_position_embeddings")
            return self.cos[:seq_len], self.sin[:seq_len]
        if positions.shape[-1] != seq_len:
            raise ValueError("expected one position per token")
        return self.cos[positions], self.sin[positions]

    # @region: core
    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cos, sin = self.lookup(x.shape[-2], positions)
        if cos.ndim == 3 and x.ndim == 4:
            cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)  # shared across heads

        first, second = x.float().chunk(2, dim=-1)
        rotated = torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)
        return rotated.to(x.dtype)


# @endregion: core
# @endregion: rope


# @region: gqa_attention
class GQAAttention(nn.Module):
    def __init__(self, cfg: Qwen3Config, rotary: RotaryEmbedding | None = None) -> None:
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.group_size = cfg.gqa_group_size

        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)

        self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.rotary = (
            rotary
            if rotary is not None
            else RotaryEmbedding(
                self.head_dim,
                max_position_embeddings=cfg.max_position_embeddings,
                theta=cfg.rope_theta,
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, S, H]
        bsz, seq_len, _ = x.shape

        # q: [B, S, N_q, D], k/v: [B, S, N_kv, D]
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim)

        # q: [B, N_q, S, D], k/v: [B, N_kv, S, D]
        q = self.rotary(self.q_norm(q).transpose(1, 2))
        k = self.rotary(self.k_norm(k).transpose(1, 2))
        v = v.transpose(1, 2)

        if self.group_size > 1:
            # Expand KV heads to match Q: [B, N_q, S, D]
            k = k.repeat_interleave(self.group_size, dim=1)
            v = v.repeat_interleave(self.group_size, dim=1)

        # scores: [B, N_q, S, S]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
            diagonal=1,
        )
        scores = scores.masked_fill(causal_mask, float("-inf"))

        probs = F.softmax(scores.float(), dim=-1).to(v.dtype)  # [B, N_q, S, S]
        out = torch.matmul(probs, v)  # [B, N_q, S, D]
        # [B, N_q, S, D] -> [B, S, N_q*D] -> [B, S, H]
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.num_heads * self.head_dim)
        return self.o_proj(out)


# @endregion: gqa_attention


# @region: swiglu
class SwiGLU(nn.Module):
    def __init__(self, cfg: Qwen3Config) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


# @endregion: swiglu


# @region: transformer_block
class TransformerBlock(nn.Module):
    def __init__(self, cfg: Qwen3Config, rotary: RotaryEmbedding | None = None) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = GQAAttention(cfg, rotary=rotary)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = SwiGLU(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


# @endregion: transformer_block


# @region: qwen3_model
# @region: core
class Qwen3Model(nn.Module):
    def __init__(self, cfg: Qwen3Config) -> None:
        super().__init__()
        self.cfg = cfg
        rotary = RotaryEmbedding(
            cfg.head_dim, max_position_embeddings=cfg.max_position_embeddings, theta=cfg.rope_theta
        )

        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(
            [TransformerBlock(cfg, rotary=rotary) for _ in range(cfg.num_hidden_layers)]
        )
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

        self.apply(self._init_weights)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.cfg.initializer_range)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.norm(x))

    # @endregion: core

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.0,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        """Generate from a single prompt of shape [S] or [1, S].

        Return the new tokens as [1, T], excluding the terminating EOS.
        """
        out = input_ids.unsqueeze(0) if input_ids.ndim == 1 else input_ids
        if out.ndim != 2 or out.size(0) != 1:
            raise ValueError("generate requires a single prompt with shape [S] or [1, S]")
        prompt_length = out.size(1)
        for _ in range(max_new_tokens):
            logits = self(out)[:, -1, :]
            if temperature <= 0.0:
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits.float() / temperature, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            if eos_token_id is not None and next_token.item() == eos_token_id:
                break
            out = torch.cat([out, next_token], dim=-1)
        return out[:, prompt_length:]


# @endregion: qwen3_model
