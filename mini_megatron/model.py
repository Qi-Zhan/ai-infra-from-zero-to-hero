import torch
import torch.nn as nn
import torch.nn.functional as F

from qwen3 import Qwen3Config
from qwen3.model import RMSNorm, RotaryEmbedding

from .parallel_state import get_parallel_state
from .tensor_parallel import (
    ColumnParallelLinear,
    RowParallelLinear,
    VocabParallelEmbedding,
    mark_tp_grad_sync,
)


# @region: layer_range
def layer_range(num_layers: int, pp_size: int, pp_rank: int) -> range:
    """Contiguous layers owned by PP stage `pp_rank`; the first `rem` stages get one extra."""
    if not 0 <= pp_rank < pp_size:
        raise ValueError(f"pp_rank {pp_rank} out of range for pp_size {pp_size}")
    if pp_size > num_layers:
        raise ValueError(f"pp_size ({pp_size}) must not exceed num_layers ({num_layers})")
    base, rem = divmod(num_layers, pp_size)
    start = pp_rank * base + min(pp_rank, rem)
    return range(start, start + base + (1 if pp_rank < rem else 0))


# @endregion: layer_range


# @region: parallel_swiglu
class ParallelSwiGLU(nn.Module):
    def __init__(self, cfg: Qwen3Config, sequence_parallel: bool = False) -> None:
        super().__init__()
        # @region: gate_up
        self.gate_up_proj = ColumnParallelLinear(
            cfg.hidden_size,
            2 * cfg.intermediate_size,
            bias=False,
            sequence_parallel=sequence_parallel,
        )
        # @endregion: gate_up
        # @region: down
        self.down_proj = RowParallelLinear(
            cfg.intermediate_size,
            cfg.hidden_size,
            bias=False,
            sequence_parallel=sequence_parallel,
        )
        # @endregion: down

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # @region: swiglu_split
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        # @endregion: swiglu_split
        return self.down_proj(F.silu(gate) * up)


# @endregion: parallel_swiglu


class ParallelGQAAttention(nn.Module):
    def __init__(
        self,
        cfg: Qwen3Config,
        rotary: RotaryEmbedding | None = None,
        sequence_parallel: bool = False,
    ) -> None:
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.group_size = cfg.gqa_group_size
        if self.num_kv_heads % get_parallel_state().tp.size:
            raise ValueError("TP must divide the number of KV heads for whole-head sharding")

        self.qkv_proj = ColumnParallelLinear(
            cfg.hidden_size,
            (self.num_heads + 2 * self.num_kv_heads) * self.head_dim,
            bias=False,
            sequence_parallel=sequence_parallel,
        )
        self.o_proj = RowParallelLinear(
            self.num_heads * self.head_dim,
            cfg.hidden_size,
            bias=False,
            sequence_parallel=sequence_parallel,
        )

        self.q_norm = mark_tp_grad_sync(RMSNorm(self.head_dim, eps=cfg.rms_norm_eps))
        self.k_norm = mark_tp_grad_sync(RMSNorm(self.head_dim, eps=cfg.rms_norm_eps))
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
        qkv = self.qkv_proj(x)
        bsz, seq_len, _ = qkv.shape
        qkv = qkv.view(bsz, seq_len, -1, self.head_dim)
        n_kv = qkv.size(2) // (self.group_size + 2)
        q, k, v = qkv.split((self.group_size * n_kv, n_kv, n_kv), dim=2)
        q = self.rotary(self.q_norm(q).transpose(1, 2))
        k = self.rotary(self.k_norm(k).transpose(1, 2))
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        out = out.transpose(1, 2).reshape(bsz, seq_len, -1)
        return self.o_proj(out)


class ParallelTransformerBlock(nn.Module):
    def __init__(
        self,
        cfg: Qwen3Config,
        rotary: RotaryEmbedding | None = None,
        sequence_parallel: bool = False,
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = ParallelGQAAttention(
            cfg, rotary=rotary, sequence_parallel=sequence_parallel
        )
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = ParallelSwiGLU(cfg, sequence_parallel=sequence_parallel)

        if sequence_parallel:
            mark_tp_grad_sync(self.input_layernorm)
            mark_tp_grad_sync(self.post_attention_layernorm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class ParallelQwen3Stage(nn.Module):
    def __init__(self, cfg: Qwen3Config, *, sequence_parallel: bool = False):
        assert cfg.tie_word_embeddings is False
        super().__init__()
        self.ps = get_parallel_state()
        pp = self.ps.pp
        self.layer_range = layer_range(cfg.num_hidden_layers, pp.size, pp.rank)
        rotary = RotaryEmbedding(
            cfg.head_dim,
            max_position_embeddings=cfg.max_position_embeddings,
            theta=cfg.rope_theta,
        )
        self.layers = nn.ModuleList(
            [
                ParallelTransformerBlock(cfg, rotary, sequence_parallel=sequence_parallel)
                for _ in self.layer_range
            ]
        )
        if self.ps.is_pp_first_stage:
            self.embed_tokens = VocabParallelEmbedding(
                cfg.vocab_size, cfg.hidden_size, sequence_parallel=sequence_parallel
            )
        if self.ps.is_pp_last_stage:
            self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
            if sequence_parallel:
                mark_tp_grad_sync(self.norm)
            self.lm_head = ColumnParallelLinear(
                cfg.hidden_size,
                cfg.vocab_size,
                bias=False,
                sequence_parallel=sequence_parallel,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.ps.is_pp_first_stage:
            x = self.embed_tokens(x)
            if torch.is_autocast_enabled(x.device.type):
                x = x.to(torch.get_autocast_dtype(x.device.type))
        for layer in self.layers:
            x = layer(x)
        if self.ps.is_pp_last_stage:
            x = self.lm_head(self.norm(x))
        return x

    @torch.no_grad()
    def load_from_single(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Load this PP stage's TP shards from a full Qwen3Model state dict."""
        tp = self.ps.tp

        def shard(key: str, dim: int = 0) -> torch.Tensor:
            weight = state_dict[key]
            if weight.size(dim) % tp.size:
                raise ValueError(f"{key}: dimension {dim} must be divisible by TP size {tp.size}")
            return weight.chunk(tp.size, dim=dim)[tp.rank]

        if self.ps.is_pp_first_stage:
            self.embed_tokens.weight.copy_(shard("embed_tokens.weight"))

        for i, layer in zip(self.layer_range, self.layers, strict=True):
            prefix = f"layers.{i}."
            attn = prefix + "self_attn."
            mlp = prefix + "mlp."

            # Shard each projection before packing [Q_r, K_r, V_r] and [gate_r, up_r].
            qkv = torch.cat([shard(attn + p + "_proj.weight") for p in ("q", "k", "v")])
            gate_up = torch.cat([shard(mlp + p + "_proj.weight") for p in ("gate", "up")])
            layer.self_attn.qkv_proj.weight.copy_(qkv)
            layer.self_attn.o_proj.weight.copy_(shard(attn + "o_proj.weight", dim=1))
            layer.mlp.gate_up_proj.weight.copy_(gate_up)
            layer.mlp.down_proj.weight.copy_(shard(mlp + "down_proj.weight", dim=1))

            # Norm weights span the full hidden or head dimension, even under SP.
            layer.input_layernorm.weight.copy_(state_dict[prefix + "input_layernorm.weight"])
            layer.post_attention_layernorm.weight.copy_(
                state_dict[prefix + "post_attention_layernorm.weight"]
            )
            layer.self_attn.q_norm.weight.copy_(state_dict[attn + "q_norm.weight"])
            layer.self_attn.k_norm.weight.copy_(state_dict[attn + "k_norm.weight"])

        if self.ps.is_pp_last_stage:
            self.norm.weight.copy_(state_dict["norm.weight"])
            self.lm_head.weight.copy_(shard("lm_head.weight"))
