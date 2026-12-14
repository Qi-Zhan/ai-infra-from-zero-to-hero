"""Parameter, FLOPs, training memory, and KV cache accounting for Qwen3."""

from dataclasses import dataclass

from .config import Qwen3Config


@dataclass
class ModelAccounting:
    total_params: int
    embedding_params: int
    non_embedding_params: int
    kv_cache_bytes_per_token: int


@dataclass
class StepFlopsAccounting:
    linear_fwd_flops: int
    attention_fwd_flops: int
    total_fwd_flops: int
    total_step_flops: int  # forward + backward (~3x forward)


@dataclass
class TrainingMemoryAccounting:
    weights_bytes: int
    gradients_bytes: int
    optimizer_bytes: int
    activations_bytes: int
    logits_peak_bytes: int

    @property
    def static_bytes(self) -> int:
        return self.weights_bytes + self.gradients_bytes + self.optimizer_bytes

    @property
    def total_bytes(self) -> int:
        return self.static_bytes + self.activations_bytes + self.logits_peak_bytes


# @region: count_params
def count_parameters(cfg: Qwen3Config) -> ModelAccounting:
    h = cfg.hidden_size
    d = cfg.head_dim
    nq = cfg.num_attention_heads
    nkv = cfg.num_key_value_heads
    inter = cfg.intermediate_size
    v = cfg.vocab_size
    layers = cfg.num_hidden_layers

    # Per-layer weights:
    # - 2x layer RMSNorm (H) + per-head Q/K RMSNorm (2 * D)
    norm_params = 2 * h + 2 * d
    # - GQA projections: Wq [Nq*D, H], Wk [Nkv*D, H], Wv [Nkv*D, H], Wo [H, Nq*D]
    attn_params = (nq * d * h) + 2 * (nkv * d * h) + (h * nq * d)
    # - SwiGLU MLP: Wgate [I, H], Wup [I, H], Wdown [H, I]
    mlp_params = 3 * inter * h

    per_layer = norm_params + attn_params + mlp_params
    embed_params = v * h
    lm_head_params = 0 if cfg.tie_word_embeddings else v * h
    final_norm = h

    non_embed = layers * per_layer + final_norm + lm_head_params
    total = embed_params + non_embed

    # KV cache per token in BF16/FP16 (2 bytes): 2 (K & V) * L * Nkv * D * 2
    kv_bytes_per_token = 2 * layers * nkv * d * 2

    return ModelAccounting(
        total_params=total,
        embedding_params=embed_params,
        non_embedding_params=non_embed,
        kv_cache_bytes_per_token=kv_bytes_per_token,
    )


# @endregion: count_params


# @region: estimate_flops
def estimate_step_flops(cfg: Qwen3Config, batch_size: int, seq_len: int) -> StepFlopsAccounting:
    tokens = batch_size * seq_len
    h = cfg.hidden_size
    d = cfg.head_dim
    nq = cfg.num_attention_heads
    nkv = cfg.num_key_value_heads
    inter = cfg.intermediate_size
    v = cfg.vocab_size
    layers = cfg.num_hidden_layers

    # Linear projections (each matmul [T, in] @ [in, out] = 2 * T * in * out FLOPs)
    per_layer_linear_params = (nq * d * h) + 2 * (nkv * d * h) + (h * nq * d) + 3 * inter * h
    # LM head always runs a [T, H] @ [H, V] matmul even when tied with embedding
    lm_head_params = v * h
    linear_fwd = 2 * tokens * (layers * per_layer_linear_params + lm_head_params)

    # Attention Q@K^T and P@V: 2 * B * Nq * S^2 * D each -> 4 * B * Nq * S^2 * D per layer
    # (Causal masking halves active entries in fused kernels; dense eager computes full S^2.)
    attn_fwd = layers * 4 * batch_size * nq * seq_len * seq_len * d

    total_fwd = linear_fwd + attn_fwd
    return StepFlopsAccounting(
        linear_fwd_flops=linear_fwd,
        attention_fwd_flops=attn_fwd,
        total_fwd_flops=total_fwd,
        total_step_flops=3 * total_fwd,  # bwd ~= 2x fwd
    )


# @endregion: estimate_flops


# @region: estimate_memory
def estimate_training_memory(
    cfg: Qwen3Config,
    batch_size: int,
    seq_len: int,
    mixed_precision: bool = True,
    flash_attention: bool = False,
) -> TrainingMemoryAccounting:
    acc = count_parameters(cfg)
    n = acc.total_params
    t = batch_size * seq_len
    act_bytes = 2 if mixed_precision else 4

    # Standard mixed-precision AdamW:
    #   - FP32 master weights (4B) + BF16 compute weights (2B)  [or 4B pure FP32]
    #   - Gradients (2B BF16 or 4B FP32)
    #   - AdamW m & v in FP32 (8B)
    weights_bytes = n * (6 if mixed_precision else 4)
    gradients_bytes = n * (2 if mixed_precision else 4)
    optimizer_bytes = n * 8

    # Per-layer saved activations:
    # - Linear / norm / SwiGLU inputs: ~act_bytes * T * (4*H + 2*Nq*D + 2*I)
    # - Eager attention (`softmax(scores.float()).to(v.dtype)`): autograd saves BOTH the
    #   FP32 softmax output (4B) for SoftmaxBackward and the BF16 probs (2B) for matmul backward
    #   (= 6B per [B, Nq, S, S] entry in BF16; 4B in pure FP32 where both share one tensor).
    # - FlashAttention eliminates O(S^2) storage, saving only FP32 logsumexp L [B, Nq, S].
    linear_act = (
        act_bytes
        * t
        * (
            4 * cfg.hidden_size
            + 2 * cfg.num_attention_heads * cfg.head_dim
            + 2 * cfg.intermediate_size
        )
    )
    if flash_attention:
        attn_act = 4 * batch_size * cfg.num_attention_heads * seq_len
    else:
        attn_bytes_per_elem = 6 if mixed_precision else 4
        attn_act = attn_bytes_per_elem * batch_size * cfg.num_attention_heads * seq_len * seq_len
    activations_bytes = cfg.num_hidden_layers * (linear_act + attn_act)

    # Materialized FP32 logits [B, S, V] + backward grad_logits [B, S, V]
    logits_peak_bytes = 2 * t * cfg.vocab_size * 4

    return TrainingMemoryAccounting(
        weights_bytes=weights_bytes,
        gradients_bytes=gradients_bytes,
        optimizer_bytes=optimizer_bytes,
        activations_bytes=activations_bytes,
        logits_peak_bytes=logits_peak_bytes,
    )


# @endregion: estimate_memory


def _gib(num_bytes: int) -> str:
    return f"{num_bytes / (1024**3):.2f} GiB"


if __name__ == "__main__":
    for name, cfg in [
        ("Qwen3-0.6B", Qwen3Config.qwen3_0_6b()),
        ("Qwen3-32B", Qwen3Config.qwen3_32b()),
    ]:
        p = count_parameters(cfg)
        f = estimate_step_flops(cfg, batch_size=4, seq_len=1024)
        m = estimate_training_memory(cfg, batch_size=4, seq_len=1024)
        print(f"=== {name} ===")
        print(
            f"  Params       : {p.total_params / 1e6:,.1f}M (embed {p.embedding_params / 1e6:,.1f}M)"
        )
        print(f"  KV / token   : {p.kv_cache_bytes_per_token / 1024:.1f} KiB (BF16)")
        print(
            f"  Step FLOPs   : {f.total_step_flops / 1e12:.2f} TFLOP (B=4, S=1024; "
            f"attn={100 * f.attention_fwd_flops / f.total_fwd_flops:.1f}%)"
        )
        print(
            f"  Train Memory : static {_gib(m.static_bytes)} + act {_gib(m.activations_bytes)} "
            f"+ logits {_gib(m.logits_peak_bytes)} = {_gib(m.total_bytes)}"
        )
