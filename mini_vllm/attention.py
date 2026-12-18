import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from qwen3.model import Qwen3Config, RMSNorm, RotaryEmbedding

try:
    from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
except ImportError:
    flash_attn_varlen_func = None
    flash_attn_with_kvcache = None


# @region: attention_metadata
@dataclass
class AttentionMetadata:
    cu_seqlens_q: torch.Tensor
    max_seqlen_q: int
    seqused_k: torch.Tensor
    max_seqlen_k: int
    slot_mapping: torch.Tensor
    block_table: torch.Tensor
    last_token_indices: torch.Tensor


# @endregion: attention_metadata


def paged_varlen_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    meta: AttentionMetadata,
) -> torch.Tensor:
    if q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
        if flash_attn_with_kvcache is not None and meta.max_seqlen_q == 1:
            return flash_attn_with_kvcache(
                q.unsqueeze(1),
                k_cache,
                v_cache,
                cache_seqlens=meta.seqused_k,
                block_table=meta.block_table,
                causal=True,
            ).squeeze(1)
        if flash_attn_varlen_func is not None:
            cu_seqlens_k = F.pad(meta.seqused_k.cumsum(0, dtype=torch.int32), (1, 0))
            return flash_attn_varlen_func(
                q,
                k_cache,
                v_cache,
                cu_seqlens_q=meta.cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=meta.max_seqlen_q,
                max_seqlen_k=meta.max_seqlen_k,
                block_table=meta.block_table,
                causal=True,
            )

    _, block_size, num_kv_heads, head_dim = k_cache.shape
    num_heads = q.size(1)
    group_size = num_heads // num_kv_heads
    out = torch.empty_like(q)

    cu_q = meta.cu_seqlens_q.tolist()
    seq_k = meta.seqused_k.tolist()
    for i, k_len in enumerate(seq_k):
        q_start, q_end = cu_q[i], cu_q[i + 1]
        q_len = q_end - q_start
        if q_len == 0:
            continue

        n_blks = (k_len + block_size - 1) // block_size
        blk_ids = meta.block_table[i, :n_blks].long()
        k_i = k_cache[blk_ids].reshape(n_blks * block_size, num_kv_heads, head_dim)[:k_len]
        v_i = v_cache[blk_ids].reshape(n_blks * block_size, num_kv_heads, head_dim)[:k_len]

        q_h = q[q_start:q_end].transpose(0, 1)  # [N_q, q_len, D]
        k_h = k_i.transpose(0, 1)  # [N_kv, k_len, D]
        v_h = v_i.transpose(0, 1)  # [N_kv, k_len, D]
        if group_size > 1:
            k_h = k_h.repeat_interleave(group_size, dim=0)
            v_h = v_h.repeat_interleave(group_size, dim=0)

        scores = torch.matmul(q_h, k_h.transpose(-2, -1)) / math.sqrt(head_dim)
        if q_len > 1:
            start_pos = k_len - q_len
            mask = torch.triu(
                torch.ones(q_len, k_len, device=q.device, dtype=torch.bool),
                diagonal=start_pos + 1,
            )
            scores = scores.masked_fill(mask, float("-inf"))

        probs = F.softmax(scores.float(), dim=-1).to(v_h.dtype)
        out[q_start:q_end] = torch.matmul(probs, v_h).transpose(0, 1)

    return out


class PagedGQAAttention(nn.Module):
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

        self.k_cache: torch.Tensor | None = None
        self.v_cache: torch.Tensor | None = None

    def forward(
        self, x: torch.Tensor, positions: torch.Tensor, meta: AttentionMetadata
    ) -> torch.Tensor:
        # x: [S, H]
        seq_len, _ = x.shape
        # q: [S, N_q, D], k/v: [S, N_kv, D]
        q = self.q_proj(x).view(seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(seq_len, self.num_kv_heads, self.head_dim)
        # q: [N_q, S, D], k/v: [N_kv, S, D]
        q = self.rotary(self.q_norm(q).transpose(0, 1), positions).transpose(0, 1)
        k = self.rotary(self.k_norm(k).transpose(0, 1), positions).transpose(0, 1)

        self.k_cache.view(-1, self.num_kv_heads, self.head_dim)[meta.slot_mapping] = k
        self.v_cache.view(-1, self.num_kv_heads, self.head_dim)[meta.slot_mapping] = v
        # [S, N_q, D]
        out = paged_varlen_attention(q, self.k_cache, self.v_cache, meta)
        return self.o_proj(out.reshape(seq_len, self.num_heads * self.head_dim))
