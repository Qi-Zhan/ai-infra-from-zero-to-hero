"""Acceptance & numerical parity tests for Chapter 03 (`mini_flash_attn`).

Covers:
  - Pure-PyTorch tiled `flash_attention_forward` vs naive attention (CPU & CUDA)
  - Triton FlashAttention-2 forward & backward (MHA + GQA, causal + non-causal,
    power-of-2 & non-power-of-2 sequence lengths, fp32 / bf16 / fp16)
  - Triton fused RMSNorm, RoPE, Fused Cross-Entropy, Chunked Linear Cross-Entropy
  - End-to-end `Qwen3Model` forward loss & gradient parity after `patch_qwen3_triton`
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F

from mini_flash_attn import (
    chunked_linear_cross_entropy,
    flash_attention,
    flash_attention_forward,
    fused_cross_entropy,
    fused_rms_norm,
    fused_rope,
    patch_qwen3_triton,
    qwen3_chunked_loss,
)
from qwen3.config import Qwen3Config
from qwen3.model import Qwen3Model, RMSNorm, RotaryEmbedding
from qwen3.ops import cross_entropy


def _naive_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, H_q, N_q, D = q.shape
    H_kv = k.shape[1]
    if H_q != H_kv:
        k = k.repeat_interleave(H_q // H_kv, dim=1)
        v = v.repeat_interleave(H_q // H_kv, dim=1)

    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(D)
    if is_causal:
        q_pos = torch.arange(N_q, device=q.device)[:, None]
        k_pos = torch.arange(k.shape[2], device=q.device)[None, :]
        scores = scores.masked_fill(q_pos < k_pos, float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v.float()).to(q.dtype)
    return out, lse


@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("h_q,h_kv", [(4, 4), (4, 2)])
def test_pytorch_tiled_flash_attention_forward(is_causal: bool, h_q: int, h_kv: int) -> None:
    torch.manual_seed(0)
    q = torch.randn(2, h_q, 97, 32)
    k = torch.randn(2, h_kv, 97, 32)
    v = torch.randn(2, h_kv, 97, 32)

    out, lse = flash_attention_forward(q, k, v, Br=32, Bc=32, is_causal=is_causal)
    ref_out, ref_lse = _naive_attention(q, k, v, is_causal=is_causal)

    torch.testing.assert_close(out, ref_out, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(lse, ref_lse, rtol=1e-4, atol=1e-4)


def test_pytorch_tiled_flash_attention_unequal_qk() -> None:
    q = torch.zeros(1, 1, 1, 16)
    k = torch.zeros(1, 1, 3, 16)
    v = torch.tensor([0.0, 1.0, 2.0]).view(1, 1, 3, 1).expand(1, 1, 3, 16).clone()
    out, _ = flash_attention_forward(q, k, v, Br=1, Bc=2, is_causal=False)
    torch.testing.assert_close(out, torch.ones_like(out), rtol=1e-5, atol=1e-5)

    torch.manual_seed(11)
    q2 = torch.randn(2, 4, 33, 32)
    k2 = torch.randn(2, 2, 97, 32)
    v2 = torch.randn(2, 2, 97, 32)
    out2, lse2 = flash_attention_forward(q2, k2, v2, Br=16, Bc=32, is_causal=False)
    ref_out2, ref_lse2 = _naive_attention(q2, k2, v2, is_causal=False)
    torch.testing.assert_close(out2, ref_out2, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(lse2, ref_lse2, rtol=1e-4, atol=1e-4)


def test_cross_entropy_ignore_index_cpu() -> None:
    torch.manual_seed(12)
    B, S, H, V = 2, 16, 32, 64
    hidden = torch.randn(B, S, H, requires_grad=True)
    weight = torch.randn(V, H, requires_grad=True)
    targets = torch.randint(0, V, (B, S))
    targets[:, :5] = -100

    h_ref = hidden.detach().clone().requires_grad_(True)
    w_ref = weight.detach().clone().requires_grad_(True)

    loss = chunked_linear_cross_entropy(hidden, weight, targets, chunk_size=8, ignore_index=-100)
    loss.backward()

    loss_ref = F.cross_entropy(
        (h_ref @ w_ref.t()).reshape(-1, V), targets.reshape(-1), ignore_index=-100
    )
    loss_ref.backward()

    torch.testing.assert_close(loss, loss_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(hidden.grad, h_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(weight.grad, w_ref.grad, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernels")
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("h_q,h_kv", [(4, 4), (8, 2)])
@pytest.mark.parametrize("seq_len,head_dim", [(128, 64), (137, 128), (512, 128)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_triton_flash_attention_fwd_and_bwd(
    is_causal: bool,
    h_q: int,
    h_kv: int,
    seq_len: int,
    head_dim: int,
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(42)
    B = 2
    q = torch.randn(B, h_q, seq_len, head_dim, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn(B, h_kv, seq_len, head_dim, device="cuda", dtype=dtype, requires_grad=True)
    v = torch.randn(B, h_kv, seq_len, head_dim, device="cuda", dtype=dtype, requires_grad=True)
    do = torch.randn_like(q)

    q_ref = q.detach().clone().requires_grad_(True)
    k_ref = k.detach().clone().requires_grad_(True)
    v_ref = v.detach().clone().requires_grad_(True)

    out = flash_attention(q, k, v, is_causal=is_causal)
    out.backward(do)

    ref_out, _ = _naive_attention(q_ref, k_ref, v_ref, is_causal=is_causal)
    ref_out.backward(do)

    tol = 1e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(out, ref_out, rtol=tol, atol=tol)
    torch.testing.assert_close(q.grad, q_ref.grad, rtol=tol, atol=tol)
    torch.testing.assert_close(k.grad, k_ref.grad, rtol=tol, atol=tol)
    torch.testing.assert_close(v.grad, v_ref.grad, rtol=tol, atol=tol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernels")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_triton_rmsnorm_fwd_and_bwd(dtype: torch.dtype) -> None:
    torch.manual_seed(1)
    x = torch.randn(4, 128, 1024, device="cuda", dtype=dtype, requires_grad=True)
    w = torch.randn(1024, device="cuda", dtype=dtype, requires_grad=True)
    dy = torch.randn_like(x)

    norm = RMSNorm(1024, eps=1e-6).to(device="cuda", dtype=dtype)
    norm.weight.data.copy_(w.detach())
    x_ref = x.detach().clone().requires_grad_(True)

    y = fused_rms_norm(x, w, eps=1e-6)
    y.backward(dy)

    y_ref = norm(x_ref)
    y_ref.backward(dy)

    tol = 1e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(y, y_ref, rtol=tol, atol=tol)
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=tol, atol=tol)
    torch.testing.assert_close(w.grad, norm.weight.grad, rtol=tol, atol=tol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernels")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_triton_rope_fwd_and_bwd(dtype: torch.dtype) -> None:
    torch.manual_seed(2)
    B, H, S, D = 2, 16, 137, 128
    rotary = RotaryEmbedding(D, max_position_embeddings=S, theta=1_000_000.0).to("cuda")
    cos, sin = rotary.cos, rotary.sin

    x = torch.randn(B, H, S, D, device="cuda", dtype=dtype, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    dy = torch.randn_like(x)

    y = fused_rope(x, cos, sin)
    y.backward(dy)

    y_ref = rotary(x_ref)
    y_ref.backward(dy)

    tol = 1e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(y, y_ref, rtol=tol, atol=tol)
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=tol, atol=tol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernels")
@pytest.mark.parametrize("vocab_size", [257, 16384])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_triton_cross_entropy_and_chunked_linear_ce(vocab_size: int, dtype: torch.dtype) -> None:
    torch.manual_seed(3)
    B, S, H = 2, 64, 128
    hidden = torch.randn(B, S, H, device="cuda", dtype=dtype, requires_grad=True)
    weight = torch.randn(vocab_size, H, device="cuda", dtype=dtype, requires_grad=True)
    targets = torch.randint(0, vocab_size, (B, S), device="cuda")

    # 1. Direct fused_cross_entropy
    logits = (hidden.detach() @ weight.detach().t()).requires_grad_(True)
    logits_ref = logits.detach().clone().requires_grad_(True)

    loss_ce = fused_cross_entropy(logits, targets)
    loss_ce.backward()
    loss_ce_ref = F.cross_entropy(logits_ref.float().reshape(-1, vocab_size), targets.reshape(-1))
    loss_ce_ref.backward()

    tol = 1e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(loss_ce, loss_ce_ref, rtol=tol, atol=tol)
    torch.testing.assert_close(logits.grad, logits_ref.grad, rtol=tol, atol=tol)

    # 2. Chunked linear + cross-entropy
    h_ref = hidden.detach().clone().requires_grad_(True)
    w_ref = weight.detach().clone().requires_grad_(True)

    loss_chunk = chunked_linear_cross_entropy(hidden, weight, targets, chunk_size=32)
    loss_chunk.backward()

    loss_ref = cross_entropy(h_ref @ w_ref.t(), targets)
    loss_ref.backward()

    torch.testing.assert_close(loss_chunk, loss_ref, rtol=tol, atol=tol)
    torch.testing.assert_close(hidden.grad, h_ref.grad, rtol=tol, atol=tol)
    torch.testing.assert_close(weight.grad, w_ref.grad, rtol=tol, atol=tol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernels")
def test_qwen3_end_to_end_triton_parity() -> None:
    torch.manual_seed(7)
    cfg = Qwen3Config(
        vocab_size=512,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=64,
        tie_word_embeddings=True,
    )
    eager_model = Qwen3Model(cfg).to(device="cuda", dtype=torch.float32)
    triton_model = Qwen3Model(cfg).to(device="cuda", dtype=torch.float32)
    triton_model.load_state_dict(eager_model.state_dict())
    patch_qwen3_triton(triton_model)

    seq = torch.randint(0, cfg.vocab_size, (2, 137), device="cuda")
    x, y = seq[:, :-1], seq[:, 1:]

    loss_eager = cross_entropy(eager_model(x), y)
    loss_eager.backward()

    loss_triton = qwen3_chunked_loss(triton_model, x, y, chunk_size=64)
    loss_triton.backward()

    torch.testing.assert_close(loss_triton, loss_eager, rtol=1e-4, atol=1e-4)
    for (name, p_e), (_, p_t) in zip(
        eager_model.named_parameters(), triton_model.named_parameters()
    ):
        torch.testing.assert_close(
            p_t.grad, p_e.grad, rtol=1e-3, atol=1e-3, msg=f"grad mismatch on {name}"
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernels")
def test_triton_cross_entropy_ignore_index_cuda() -> None:
    torch.manual_seed(13)
    B, S, H, V = 2, 32, 64, 513
    hidden = torch.randn(B, S, H, device="cuda", dtype=torch.float32, requires_grad=True)
    weight = torch.randn(V, H, device="cuda", dtype=torch.float32, requires_grad=True)
    targets = torch.randint(0, V, (B, S), device="cuda")
    targets[:, :10] = -100

    # 1. Direct fused_cross_entropy
    logits = (hidden.detach() @ weight.detach().t()).requires_grad_(True)
    logits_ref = logits.detach().clone().requires_grad_(True)
    l1 = fused_cross_entropy(logits, targets, ignore_index=-100)
    l1.backward()
    l1_ref = F.cross_entropy(logits_ref.reshape(-1, V), targets.reshape(-1), ignore_index=-100)
    l1_ref.backward()
    torch.testing.assert_close(l1, l1_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(logits.grad, logits_ref.grad, rtol=1e-4, atol=1e-4)

    # 2. Chunked linear cross-entropy
    h_ref = hidden.detach().clone().requires_grad_(True)
    w_ref = weight.detach().clone().requires_grad_(True)
    l2 = chunked_linear_cross_entropy(hidden, weight, targets, chunk_size=16, ignore_index=-100)
    l2.backward()
    l2_ref = F.cross_entropy(
        (h_ref @ w_ref.t()).reshape(-1, V), targets.reshape(-1), ignore_index=-100
    )
    l2_ref.backward()
    torch.testing.assert_close(l2, l2_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(hidden.grad, h_ref.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(weight.grad, w_ref.grad, rtol=1e-4, atol=1e-4)
