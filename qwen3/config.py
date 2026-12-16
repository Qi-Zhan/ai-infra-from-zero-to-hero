from dataclasses import dataclass


@dataclass
class Qwen3Config:
    """Qwen3 Dense architecture configuration.

    Notation matches Chapter 01 (model.md):
        H   = hidden_size
        D   = head_dim
        Nq  = num_attention_heads
        Nkv = num_key_value_heads
        G   = Nq // Nkv  (GQA group size)
        I   = intermediate_size
        V   = vocab_size
        L   = num_hidden_layers
    """

    vocab_size: int = 151936
    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    max_position_embeddings: int = 40960
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    initializer_range: float = 0.02
    tie_word_embeddings: bool = True

    @property
    def gqa_group_size(self) -> int:
        assert self.num_attention_heads % self.num_key_value_heads == 0
        return self.num_attention_heads // self.num_key_value_heads

    @classmethod
    def qwen3_0_6b(cls) -> "Qwen3Config":
        """Official Qwen3-0.6B config (596M)."""
        return cls(
            vocab_size=151936,
            hidden_size=1024,
            intermediate_size=3072,
            num_hidden_layers=28,
            num_attention_heads=16,
            num_key_value_heads=8,
            head_dim=128,
            tie_word_embeddings=True,
        )

    @classmethod
    def qwen3_8b(cls) -> "Qwen3Config":
        """Official Qwen3-8B config (8.19B)."""
        return cls(
            vocab_size=151936,
            hidden_size=4096,
            intermediate_size=12288,
            num_hidden_layers=36,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
            tie_word_embeddings=False,
        )

    @classmethod
    def qwen3_32b(cls) -> "Qwen3Config":
        """Official Qwen3-32B config (32.76B)."""
        return cls(
            vocab_size=151936,
            hidden_size=5120,
            intermediate_size=25600,
            num_hidden_layers=64,
            num_attention_heads=64,
            num_key_value_heads=8,
            head_dim=128,
            tie_word_embeddings=False,
        )
