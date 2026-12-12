from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Qwen4Config:
    """Official-aligned Qwen4 (`qwen4_moe` / Qwen4-35B-A3B) architecture config (Chapter 09).

    Matches HuggingFace `transformers/models/qwen4_moe/configuration_qwen4_moe.py`
    and `Qwen/Qwen4-35B-A3B/config.json`, while keeping a tiny CPU preset for unit tests.
    """

    vocab_size: int = 248_320
    eos_token_id: int = 0
    hidden_size: int = 2048
    num_hidden_layers: int = 40  # 10 Hybrid Blocks x (3 GDN + 1 QSA)
    hybrid_block_size: int = 4

    # Expanded Residual / Gated Residual (`Qwen4MoeTextGatedResidual`)
    hc_count: int = 4  # Number of parallel residual streams (K)
    hc_lowrank: int = 256  # Bottleneck rank of input mixer

    # Gated DeltaNet (`Qwen4MoeTextGatedDeltaNet`) — 75% of layers
    linear_conv_kernel_dim: int = 4
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32  # GVA: num_v_heads >= num_k_heads
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128

    # Qwen Sparse Attention (`Qwen4MoeTextAttention` + `Qwen4MoeTextQSAIndexer`) — 25% of layers
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1  # QSA uses 1 shared indexer KV head
    indexer_head_dim: int = 128
    indexer_compress_ratio: int = 4  # 4 tokens averaged into 1 micro-block
    indexer_budget: int = 2048  # Max tokens selected from complete blocks (512 blocks x 4)

    # Sparse MoE (`Qwen4MoeTextSparseMoeBlock`)
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512

    # N-gram Embedding / PLE Layer (`Qwen4MoeTextPLELayer`, Layer 2 only -> 1-based id 2)
    ple_layer_ids: tuple[int, ...] = (2,)
    ple_embed_dim: int = 2048
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3  # 2-gram and 3-gram
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 10_000_000
    seed: int = 1234

    # General / RoPE / Norm
    max_position_embeddings: int = 32_768
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    tie_word_embeddings: bool = False

    @property
    def gqa_group_size(self) -> int:
        assert self.num_attention_heads % self.num_key_value_heads == 0
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def gdn_value_group_size(self) -> int:
        assert self.linear_num_value_heads % self.linear_num_key_heads == 0
        return self.linear_num_value_heads // self.linear_num_key_heads

    def layer_type(self, layer_idx: int) -> str:
        """Returns 'full_attention' (QSA) for every 4th layer, else 'linear_attention' (GDN)."""
        return (
            "full_attention"
            if (layer_idx + 1) % self.hybrid_block_size == 0
            else "linear_attention"
        )

    @classmethod
    def tiny(cls) -> Qwen4Config:
        """Tiny CPU-friendly config preserving every Qwen4 structural invariant."""
        return cls(
            vocab_size=128,
            eos_token_id=0,
            hidden_size=32,
            num_hidden_layers=4,  # 1 Hybrid Block: 3x GDN + 1x QSA
            hybrid_block_size=4,
            hc_count=4,
            hc_lowrank=16,
            linear_conv_kernel_dim=4,
            linear_num_key_heads=2,
            linear_num_value_heads=4,  # Exercises GVA (2x value heads)
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            indexer_n_heads=4,
            indexer_kv_heads=1,
            indexer_head_dim=8,
            indexer_compress_ratio=4,
            indexer_budget=8,  # 2 complete blocks x 4 tokens (+ up to 3 tail tokens)
            num_experts=6,
            num_experts_per_tok=2,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
            ple_layer_ids=(2,),  # Layer 2 only (0-based idx 1)
            ple_embed_dim=32,  # 2 orders x 2 heads x 8 dim = 32
            ple_conv_kernel_size=4,
            ngram_size=3,
            heads_per_ngram=2,
            ngram_vocab_size_base=64,
            seed=1234,
            max_position_embeddings=64,
            tie_word_embeddings=True,
        )

    @classmethod
    def qwen4_35b_a3b(cls) -> Qwen4Config:
        """Reference Qwen4-35B-A3B macro architecture config."""
        return cls()
