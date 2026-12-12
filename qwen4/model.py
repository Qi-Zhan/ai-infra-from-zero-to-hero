"""Qwen4
uv run pytest tests/test_qwen4.py -k ple
uv run pytest tests/test_qwen4.py -k moe
uv run pytest tests/test_qwen4.py -k mtp
uv run pytest tests/test_qwen4.py -k model
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from qwen3.model import RotaryEmbedding

from .config import Qwen4Config

# ---------------------------------------------------------------------------
# Shared Normalization & Hash Utilities
# ---------------------------------------------------------------------------


class ZeroCenteredRMSNorm(nn.Module):
    """`Qwen4MoeTextRMSNorm`: zero-initialized `(1 + weight)` with optional group_size."""

    def __init__(
        self, hidden_size: int, group_size: int | None = None, eps: float = 1e-6
    ) -> None:
        super().__init__()
        if group_size is not None and hidden_size % group_size != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by {group_size}"
            )
        self.eps = eps
        self.group_size = group_size
        self.weight = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        if self.group_size is not None:
            x_f32 = x_f32.reshape(*x_f32.shape[:-1], -1, self.group_size)
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        if self.group_size is not None:
            normed = normed.flatten(-2)
        return (normed * (1.0 + self.weight.float())).to(x.dtype)


class RMSNormGated(nn.Module):
    """`Qwen4MoeTextRMSNormGated`: RMSNorm followed by `sigmoid(gate)`."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = self.weight * normed.to(x.dtype)
        return (out * torch.sigmoid(gate.float())).to(x.dtype)


_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _build_layer_multipliers(
    unigram_vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int
) -> torch.Tensor:
    max_long = (1 << 63) - 1
    half_bound = max(1, (max_long // max(unigram_vocab_size, 1)) // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = []
    for idx in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (idx + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return torch.tensor(multipliers, dtype=torch.long)


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    return all(n % d != 0 for d in range(3, math.isqrt(n) + 1, 2))


def _find_nth_prime_after(start: int, count: int) -> int:
    p = start
    for _ in range(count):
        p += 1
        while not _is_prime(p):
            p += 1
    return p


class GatedResidual(nn.Module):
    """`Qwen4MoeTextGatedResidual` over K parallel residual streams.

    Input:
        hyper_input: [B, S, K * H]  (K parallel residual streams concatenated on last dim)

    Returns:
        If `use_combine=False` (final GR Read before Prediction Head):
            mixed_input: [B, S, H]
        If `use_combine=True` (before each GDN / QSA / MoE sublayer):
            (mixed_input [B, S, H], hyper_input [B, S, K * H], injection_weights [B, S, K])
    """

    def __init__(self, cfg: Qwen4Config, use_combine: bool = True) -> None:
        super().__init__()
        self.hc_count = cfg.hc_count
        self.hidden_size = cfg.hidden_size
        hc_hidden = self.hc_count * self.hidden_size

        self.hc_norm = ZeroCenteredRMSNorm(
            hc_hidden, group_size=self.hidden_size, eps=cfg.rms_norm_eps
        )
        self.input_mix_weight_down = nn.Linear(hc_hidden, cfg.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(cfg.hc_lowrank, hc_hidden, bias=False)
        self.block_inject_weight = (
            nn.Linear(hc_hidden, self.hc_count, bias=False) if use_combine else None
        )

    # @region: gated_residual
    def forward(
        self, hyper_input: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # @region: read
        normed = self.hc_norm(hyper_input)
        w = F.silu(self.input_mix_weight_down(normed) / self.hc_count)
        g = torch.sigmoid(self.input_mix_weight_up(w))
        x = g.unflatten(-1, (self.hc_count, self.hidden_size))
        normed_flat = normed.unflatten(-1, (self.hc_count, self.hidden_size))
        mixed_input = (x * normed_flat).mean(-2)
        # @endregion: read
        # @region: inject
        if self.block_inject_weight is None:
            return mixed_input
        injection_weights = 2.0 * torch.sigmoid(
            self.block_inject_weight(normed) / self.hc_count
        )
        return (mixed_input, hyper_input, injection_weights)
        # @endregion: inject

    # @region: combine
    @staticmethod
    def combine(
        hyper_input: torch.Tensor,
        sublayer_out: torch.Tensor,
        injection_weights: torch.Tensor,
    ) -> torch.Tensor:
        out = injection_weights.unsqueeze(-1) * sublayer_out.unsqueeze(-2)
        return out.flatten(-2) + hyper_input

    # @endregion: combine
    # @endregion: gated_residual


def gated_delta_rule_recurrent(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`torch_recurrent_gated_delta_rule` (with GVA, L2-norm, and 1/sqrt(D_k)).

    Inputs:
        query:         [B, S, num_k_heads, D_k]
        key:           [B, S, num_k_heads, D_k]
        value:         [B, S, num_v_heads, D_v]
        g:             [B, S, num_v_heads]        log-decay <= 0 (so decay_t = exp(g_t) in (0, 1])
        beta:          [B, S, num_v_heads]        delta write step size in (0, 1)
        initial_state: optional [B, num_v_heads, D_k, D_v] recurrent state (zeros if None)

    Returns:
        out:         [B, S, num_v_heads, D_v]  (same dtype as query)
        final_state: [B, num_v_heads, D_k, D_v] (float32)

    Spec:

    """
    input_dtype = query.dtype
    num_k_heads = query.shape[2]
    num_v_heads = value.shape[2]
    if num_v_heads != num_k_heads:
        repeat = num_v_heads // num_k_heads
        query = query.repeat_interleave(repeat, dim=2)
        key = key.repeat_interleave(repeat, dim=2)
    query, key, value, g, beta = (
        query.transpose(1, 2).float(),
        key.transpose(1, 2).float(),
        value.transpose(1, 2).float(),
        g.transpose(1, 2).float(),
        beta.transpose(1, 2).float(),
    )
    B, H_v, S, D_k = query.shape
    D_v = value.shape[-1]
    query = F.normalize(query, p=2, dim=-1, eps=1e-6) / math.sqrt(D_k)
    key = F.normalize(key, p=2, dim=-1, eps=1e-6)
    state = (
        initial_state.float().clone()
        if initial_state is not None
        else torch.zeros((B, H_v, D_k, D_v), device=query.device, dtype=torch.float32)
    )
    outputs = []
    for t in range(S):
        q_t, k_t, v_t, beta_t = (
            query[:, :, t],
            key[:, :, t],
            value[:, :, t],
            beta[:, :, t],
        )
        decay_t = g[:, :, t].exp()[..., None, None]
        state = state * decay_t
        kv_mem = (state * k_t.unsqueeze(-1)).sum(dim=-2)  # [B, H_v, D_v]
        delta = (v_t - kv_mem) * beta_t.unsqueeze(-1)  # [B, H_v, D_v]
        state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)  # [B, H_v, D_k, D_v]
        out_t = (state * q_t.unsqueeze(-1)).sum(dim=-2)  # [B, H_v, D_v]
        outputs.append(out_t)
    out = torch.stack(outputs, dim=2).transpose(1, 2).to(input_dtype)
    return out, state


class GatedDeltaNet(nn.Module):
    """`Qwen4MoeTextGatedDeltaNet`: depthwise causal conv1d + log-decay + Delta Rule.

    Inputs:
        x:               [B, S, H]
        conv_state:      optional [B, conv_dim, kernel_size - 1] pre-conv buffer for streaming
        recurrent_state: optional [B, num_v_heads, D_k, D_v] recurrent memory state
    Returns:
        out:                 [B, S, H]
        new_conv_state:      [B, conv_dim, kernel_size - 1]
        new_recurrent_state: [B, num_v_heads, D_k, D_v]

    """

    def __init__(self, cfg: Qwen4Config) -> None:
        super().__init__()
        self.num_k_heads = cfg.linear_num_key_heads
        self.num_v_heads = cfg.linear_num_value_heads
        self.head_k_dim = cfg.linear_key_head_dim
        self.head_v_dim = cfg.linear_value_head_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_kernel_size = cfg.linear_conv_kernel_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim

        self.in_proj_qkv = nn.Linear(cfg.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(cfg.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(cfg.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(cfg.hidden_size, self.num_v_heads, bias=False)

        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            bias=False,
        )
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        a_init = torch.empty(self.num_v_heads).uniform_(0.01, 16.0)
        self.A_log = nn.Parameter(torch.log(a_init))

        self.norm = RMSNormGated(self.head_v_dim, eps=cfg.rms_norm_eps)
        self.out_proj = nn.Linear(self.value_dim, cfg.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        conv_state: torch.Tensor | None = None,
        recurrent_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = x.shape

        mixed_qkv = self.in_proj_qkv(x).transpose(1, 2)  # [B, conv_dim, S]
        z = self.in_proj_z(x).view(bsz, seq_len, self.num_v_heads, self.head_v_dim)
        b = self.in_proj_b(x)  # [B, S, num_v_heads]
        a = self.in_proj_a(x)  # [B, S, num_v_heads]

        pad_len = self.conv_kernel_size - 1
        if conv_state is None:
            prefix = torch.zeros(
                (bsz, self.conv_dim, pad_len), device=x.device, dtype=mixed_qkv.dtype
            )
        else:
            prefix = conv_state.to(device=x.device, dtype=mixed_qkv.dtype)
        padded = torch.cat([prefix, mixed_qkv], dim=-1)
        new_conv_state = padded[:, :, -pad_len:]
        conv_out = F.silu(
            F.conv1d(padded, self.conv1d.weight, groups=self.conv_dim)
        ).transpose(1, 2)

        q_flat, k_flat, v_flat = torch.split(
            conv_out, [self.key_dim, self.key_dim, self.value_dim], dim=-1
        )
        query = q_flat.view(bsz, seq_len, self.num_k_heads, self.head_k_dim)
        key = k_flat.view(bsz, seq_len, self.num_k_heads, self.head_k_dim)
        value = v_flat.view(bsz, seq_len, self.num_v_heads, self.head_v_dim)

        beta = torch.sigmoid(b)
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)

        core_out, new_recurrent_state = gated_delta_rule_recurrent(
            query, key, value, g, beta, initial_state=recurrent_state
        )
        out = self.norm(core_out, z).reshape(bsz, seq_len, self.value_dim)
        return self.out_proj(out), new_conv_state, new_recurrent_state


class QSAIndexer(nn.Module):
    """`Qwen4MoeTextQSAIndexer`: lightweight shared micro-block sparse selector.

    Input:
        hidden_states: [B, S, H]
    Output:
        token_mask: [B, S, S] (bool) — shared across all attention heads!

    """

    def __init__(self, cfg: Qwen4Config) -> None:
        super().__init__()
        self.index_n_heads = cfg.indexer_n_heads
        self.index_kv_heads = cfg.indexer_kv_heads
        assert self.index_kv_heads == 1, "QSAIndexer requires indexer_kv_heads == 1"
        self.index_head_dim = cfg.indexer_head_dim
        self.token_budget = cfg.indexer_budget
        self.compress_ratio = cfg.indexer_compress_ratio

        self.index_qk_proj = nn.Linear(
            cfg.hidden_size,
            (self.index_n_heads + self.index_kv_heads) * self.index_head_dim,
            bias=False,
        )
        self.q_layernorm = ZeroCenteredRMSNorm(
            self.index_head_dim, eps=cfg.rms_norm_eps
        )
        self.k_layernorm = ZeroCenteredRMSNorm(
            self.index_head_dim, eps=cfg.rms_norm_eps
        )
        self.rotary = RotaryEmbedding(
            self.index_head_dim,
            max_position_embeddings=cfg.max_position_embeddings,
            theta=cfg.rope_theta,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        qk = self.index_qk_proj(hidden_states)
        q_dim = self.index_n_heads * self.index_head_dim
        # [B, S, index_n_heads, index_head_dim]
        q = qk[:, :, :q_dim].unflatten(-1, (self.index_n_heads, self.index_head_dim))
        # [B, S, index_head_dim]    (single shared KV head!)
        k = qk[:, :, q_dim:]
        q = self.rotary(self.q_layernorm(q).transpose(1, 2)).transpose(1, 2)
        B, S, _ = hidden_states.shape
        G = self.compress_ratio
        D_idx = self.index_head_dim
        num_complete = S // G
        device = hidden_states.device
        token_mask = torch.zeros((B, S, S), dtype=torch.bool, device=device)
        q_pos = torch.arange(S, device=device)

        if num_complete > 0:
            keys_complete = k[:, : num_complete * G, :].view(B, num_complete, G, D_idx)
            k_blk = self.k_layernorm(keys_complete.float().mean(dim=2).to(k.dtype))
            block_starts = torch.arange(0, num_complete * G, G, device=device)
            k_blk = self.rotary(
                k_blk, positions=block_starts
            )  # [B, num_complete, D_idx]

            scores = torch.matmul(
                q.float(), k_blk.float().transpose(-1, -2).unsqueeze(1)
            )
            scores = scores.relu().sum(dim=-2) / math.sqrt(
                D_idx
            )  # [B, S, num_complete]

            b_pos = torch.arange(num_complete, device=device)
            block_valid = b_pos[None, :] < ((q_pos + 1) // G)[:, None]
            scores = scores.masked_fill(~block_valid[None, :, :], float("-inf"))

            group_budget = min(self.token_budget // G, num_complete)
            if group_budget > 0:
                top_vals, top_idx = torch.topk(scores, group_budget, dim=-1)
                block_mask = torch.zeros(
                    (B, S, num_complete), dtype=torch.bool, device=device
                )
                block_mask.scatter_(-1, top_idx, torch.isfinite(top_vals))
                token_mask[:, :, : num_complete * G] = block_mask.repeat_interleave(
                    G, dim=-1
                )

        k_pos = torch.arange(S, device=device)
        tail_start = ((q_pos + 1) // G) * G
        tail_mask = (k_pos[None, :] >= tail_start[:, None]) & (
            k_pos[None, :] <= q_pos[:, None]
        )
        causal_mask = k_pos[None, :] <= q_pos[:, None]
        return (token_mask | tail_mask[None, :, :]) & causal_mask[None, :, :]


class QwenSparseAttention(nn.Module):
    """`Qwen4MoeTextAttention`: GQA + QK-Norm + QSAIndexer + Sigmoid Output Gate.

    Input:
        x: [B, S, H]
    Output:
        out: [B, S, H]
    """

    def __init__(self, cfg: Qwen4Config, rotary: RotaryEmbedding | None = None) -> None:
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.group_size = cfg.gqa_group_size

        self.q_proj = nn.Linear(
            cfg.hidden_size, self.num_heads * self.head_dim * 2, bias=False
        )
        self.k_proj = nn.Linear(
            cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, cfg.hidden_size, bias=False
        )

        self.q_norm = ZeroCenteredRMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = ZeroCenteredRMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.rotary = (
            rotary
            if rotary is not None
            else RotaryEmbedding(
                self.head_dim,
                max_position_embeddings=cfg.max_position_embeddings,
                theta=cfg.rope_theta,
            )
        )
        self.indexer = QSAIndexer(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, num_heads, head_dim = (
            x.shape[0],
            x.shape[1],
            self.num_heads,
            self.head_dim,
        )
        q_and_gate = self.q_proj(x).view(B, S, self.num_heads, self.head_dim * 2)
        q, gate = torch.chunk(q_and_gate, 2, dim=-1)
        gate = gate.reshape(B, S, num_heads * head_dim)

        k = self.k_proj(x).view(B, S, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(B, S, self.num_kv_heads, self.head_dim)

        q = self.rotary(self.q_norm(q).transpose(1, 2))
        k = self.rotary(self.k_norm(k).transpose(1, 2))
        v = v.transpose(1, 2)

        if self.group_size > 1:
            k = k.repeat_interleave(self.group_size, dim=1)
            v = v.repeat_interleave(self.group_size, dim=1)

        mask = self.indexer(x)  # [B, S, S]
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~mask.unsqueeze(1), float("-inf"))
        attn_weights = F.softmax(scores.float(), dim=-1).to(q.dtype)
        attn_out = torch.matmul(attn_weights, v)
        attn_out = attn_out.transpose(1, 2).reshape(B, S, num_heads * head_dim)
        attn_out = attn_out * torch.sigmoid(gate)
        return self.o_proj(attn_out)


class NGramEmbedding(nn.Module):
    """`Qwen4MoeTextNGramEmbedding`: multi-head multiplicative-XOR n-gram lookup.

    Input:
        input_ids: [B, S] (int64)
    Output:
        embeddings: [B, S, ple_embed_dim]
    """

    def __init__(self, cfg: Qwen4Config, ple_layer_index: int = 0) -> None:
        super().__init__()
        self.ngram_size = cfg.ngram_size
        self.context_len = cfg.ngram_size - 1
        self.heads_per_ngram = cfg.heads_per_ngram
        self.ngram_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram
        self.eos_token_id = cfg.eos_token_id
        assert cfg.ple_embed_dim % self.ngram_heads == 0
        head_dim = cfg.ple_embed_dim // self.ngram_heads

        head_vocab_sizes: list[int] = []
        head_offsets: list[int] = []
        total_vocab = 0
        for head_idx in range(self.ngram_heads):
            global_idx = ple_layer_index * self.ngram_heads + head_idx
            size = _find_nth_prime_after(cfg.ngram_vocab_size_base - 1, global_idx + 1)
            head_vocab_sizes.append(size)
            head_offsets.append(total_vocab)
            total_vocab += size

        self.register_buffer(
            "layer_multipliers",
            _build_layer_multipliers(
                cfg.vocab_size, cfg.ngram_size, ple_layer_index, cfg.seed
            ),
            persistent=False,
        )
        self.register_buffer(
            "ngram_heads_vocab_sizes",
            torch.tensor(head_vocab_sizes, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "ngram_heads_offsets",
            torch.tensor(head_offsets, dtype=torch.long),
            persistent=False,
        )
        self.ngram_embedding = nn.Embedding(total_vocab, head_dim)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        ids_long = input_ids.long()
        hist = F.pad(ids_long, (self.context_len, 0), value=self.eos_token_id)

        shifted: list[torch.Tensor] = [ids_long]
        stopped = torch.zeros_like(ids_long, dtype=torch.bool)
        for s in range(1, self.ngram_size):
            tok_s = hist[:, self.context_len - s : self.context_len - s + seq_len]
            stopped = stopped | (tok_s == self.eos_token_id)
            shifted.append(torch.where(stopped, self.eos_token_id, tok_s))

        head_ids: list[torch.Tensor] = []
        for n in range(2, self.ngram_size + 1):
            mixed = shifted[0] * self.layer_multipliers[0]
            for pos in range(1, n):
                mixed = torch.bitwise_xor(
                    mixed, shifted[pos] * self.layer_multipliers[pos]
                )
            start = (n - 2) * self.heads_per_ngram
            end = start + self.heads_per_ngram
            vocab_sizes = self.ngram_heads_vocab_sizes[start:end]
            offsets = self.ngram_heads_offsets[start:end]
            ids_n = torch.remainder(mixed.unsqueeze(-1), vocab_sizes) + offsets
            head_ids.append(ids_n)

        ngram_ids = torch.cat(head_ids, dim=-1)  # [B, S, ngram_heads]
        return self.ngram_embedding(ngram_ids).reshape(bsz, seq_len, -1)


class PLELayer(nn.Module):
    """`Qwen4MoeTextPLELayer`: context-aware gated n-gram injection + dilated conv1d.

    Inputs:
        hidden_states: [B, S, K * H]  (current K parallel residual streams before Layer 2)
        input_ids:     [B, S]
    Output:
        delta_streams: [B, S, K * H]  (added to `hidden_states` in DecoderLayer)
    """

    def __init__(self, cfg: Qwen4Config, ple_layer_index: int = 0) -> None:
        super().__init__()
        self.hidden_size = cfg.hidden_size
        self.hc_count = cfg.hc_count
        hc_hidden = self.hc_count * self.hidden_size

        self.ple_embedding = NGramEmbedding(cfg, ple_layer_index=ple_layer_index)
        self.key_proj = nn.Linear(cfg.ple_embed_dim, hc_hidden, bias=False)
        self.value_proj = nn.Linear(cfg.ple_embed_dim, self.hidden_size, bias=False)
        self.norm_key = ZeroCenteredRMSNorm(
            hc_hidden, group_size=self.hidden_size, eps=cfg.rms_norm_eps
        )
        self.norm_query = ZeroCenteredRMSNorm(
            hc_hidden, group_size=self.hidden_size, eps=cfg.rms_norm_eps
        )
        self.norm_conv = ZeroCenteredRMSNorm(
            hc_hidden, group_size=self.hidden_size, eps=cfg.rms_norm_eps
        )
        self.conv1d = nn.Conv1d(
            hc_hidden,
            hc_hidden,
            kernel_size=cfg.ple_conv_kernel_size,
            groups=hc_hidden,
            dilation=cfg.ngram_size,
            bias=False,
        )

    def forward(
        self, hidden_states: torch.Tensor, input_ids: torch.Tensor
    ) -> torch.Tensor:
        emb = self.ple_embedding(input_ids)
        key_normed = self.norm_key(self.key_proj(emb)).unflatten(
            -1, (self.hc_count, self.hidden_size)
        )
        value = self.value_proj(emb)
        query_normed = self.norm_query(hidden_states).unflatten(
            -1, (self.hc_count, self.hidden_size)
        )

        gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(
            self.hidden_size
        )
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_value = (torch.sigmoid(gate) * value.unsqueeze(-2)).flatten(-2)

        normed_gv = self.norm_conv(gated_value)
        pad_len = (self.conv1d.kernel_size[0] - 1) * self.conv1d.dilation[0]
        conv_in = F.pad(normed_gv.transpose(1, 2), (pad_len, 0))
        conv_out = F.silu(self.conv1d(conv_in)).transpose(1, 2)
        return gated_value + conv_out


class SwiGLUExpert(nn.Module):
    """Single SwiGLU MLP expert (matches `Qwen4MoeTextMLP`)."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class SparseMoE(nn.Module):
    """`Qwen4MoeTextSparseMoeBlock`: Top-K routed SwiGLU experts + gated shared expert.

    Input:
        x: [B, S, H]
    Output:
        out: [B, S, H]
    """

    def __init__(self, cfg: Qwen4Config) -> None:
        super().__init__()
        self.num_experts = cfg.num_experts
        self.top_k = cfg.num_experts_per_tok
        self.router = nn.Linear(cfg.hidden_size, cfg.num_experts, bias=False)
        self.experts = nn.ModuleList(
            [
                SwiGLUExpert(cfg.hidden_size, cfg.moe_intermediate_size)
                for _ in range(cfg.num_experts)
            ]
        )
        self.shared_expert = SwiGLUExpert(
            cfg.hidden_size, cfg.shared_expert_intermediate_size
        )
        self.shared_expert_gate = nn.Linear(cfg.hidden_size, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, hidden = x.shape
        x_flat = x.reshape(-1, hidden)

        probs = F.softmax(self.router(x_flat).float(), dim=-1)
        top_w, top_idx = torch.topk(probs, self.top_k, dim=-1)
        top_w = (top_w / top_w.sum(dim=-1, keepdim=True)).to(x.dtype)

        routed_out = torch.zeros_like(x_flat)
        for expert_idx, expert in enumerate(self.experts):
            tok_pos, slot_pos = torch.where(top_idx == expert_idx)
            if tok_pos.numel() == 0:
                continue
            expert_out = expert(x_flat[tok_pos])
            weights = top_w[tok_pos, slot_pos].unsqueeze(-1)
            routed_out.index_add_(0, tok_pos, expert_out * weights)

        shared = torch.sigmoid(self.shared_expert_gate(x_flat)) * self.shared_expert(
            x_flat
        )
        return (routed_out + shared).view(bsz, seq_len, hidden)


class MTPModule(nn.Module):
    """Multi-Token Prediction head predicting token t+2 from (h_t, emb_{t+1}).

    Inputs:
        hidden_states: [B, S, H]  (collapsed trunk output after final GatedResidual mixer)
        next_embeds:   [B, S, H]  (token embeddings for next-position tokens t+1)
        lm_head:       nn.Linear  (shared Prediction Head from Qwen4Model)
    Output:
        mtp_logits:    [B, S, V]
    """

    def __init__(self, cfg: Qwen4Config, rotary: RotaryEmbedding | None = None) -> None:
        super().__init__()
        self.h_norm = ZeroCenteredRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.emb_norm = ZeroCenteredRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.proj = nn.Linear(2 * cfg.hidden_size, cfg.hidden_size, bias=False)
        self.attn_norm = ZeroCenteredRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.attn = QwenSparseAttention(cfg, rotary=rotary)
        self.mlp_norm = ZeroCenteredRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = SwiGLUExpert(cfg.hidden_size, cfg.shared_expert_intermediate_size)
        self.final_norm = ZeroCenteredRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        next_embeds: torch.Tensor,
        lm_head: nn.Linear,
    ) -> torch.Tensor:
        fused = self.proj(
            torch.cat([self.h_norm(hidden_states), self.emb_norm(next_embeds)], dim=-1)
        )
        fused = fused + self.attn(self.attn_norm(fused))
        fused = fused + self.mlp(self.mlp_norm(fused))
        return lm_head(self.final_norm(fused))


class Qwen4DecoderLayer(nn.Module):

    def __init__(
        self,
        cfg: Qwen4Config,
        layer_idx: int,
        rotary: RotaryEmbedding | None = None,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = cfg.layer_type(layer_idx)

        if self.layer_type == "linear_attention":
            self.linear_attn: GatedDeltaNet | None = GatedDeltaNet(cfg)
            self.self_attn: QwenSparseAttention | None = None
        else:
            self.linear_attn = None
            self.self_attn = QwenSparseAttention(cfg, rotary=rotary)

        self.mlp = SparseMoE(cfg)

        one_based = layer_idx + 1
        if one_based in cfg.ple_layer_ids:
            ple_idx = cfg.ple_layer_ids.index(one_based)
            self.ple: PLELayer | None = PLELayer(cfg, ple_layer_index=ple_idx)
        else:
            self.ple = None

        self.attn_hyper_connection = GatedResidual(cfg, use_combine=True)
        self.mlp_hyper_connection = GatedResidual(cfg, use_combine=True)

    def forward(
        self, hidden_states: torch.Tensor, input_ids: torch.Tensor
    ) -> torch.Tensor:
        if self.ple is not None:
            hidden_states = hidden_states + self.ple(hidden_states, input_ids)

        x_attn, hyper_in, inject_w = self.attn_hyper_connection(hidden_states)
        if self.linear_attn is not None:
            h_attn = self.linear_attn(x_attn)[0]
        else:
            assert self.self_attn is not None
            h_attn = self.self_attn(x_attn)
        hidden_states = GatedResidual.combine(hyper_in, h_attn, inject_w)

        x_moe, hyper_in, inject_w = self.mlp_hyper_connection(hidden_states)
        h_moe = self.mlp(x_moe)
        return GatedResidual.combine(hyper_in, h_moe, inject_w)


class Qwen4Model(nn.Module):

    def __init__(self, cfg: Qwen4Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        rotary = RotaryEmbedding(
            cfg.head_dim,
            max_position_embeddings=cfg.max_position_embeddings,
            theta=cfg.rope_theta,
        )
        self.layers = nn.ModuleList(
            [
                Qwen4DecoderLayer(cfg, i, rotary=rotary)
                for i in range(cfg.num_hidden_layers)
            ]
        )
        self.hyper_connection_mixer = GatedResidual(cfg, use_combine=False)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self.mtp = MTPModule(cfg, rotary=rotary)

    def forward(
        self,
        input_ids: torch.Tensor,
        next_input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        tok_emb = self.embed_tokens(input_ids)
        hidden_states = tok_emb.repeat(1, 1, self.cfg.hc_count)
        for layer in self.layers:
            hidden_states = layer(hidden_states, input_ids)

        hidden = self.hyper_connection_mixer(hidden_states)
        logits = self.lm_head(hidden)
        if next_input_ids is not None:
            mtp_logits = self.mtp(
                hidden, self.embed_tokens(next_input_ids), self.lm_head
            )
            return logits, mtp_logits
        return logits
