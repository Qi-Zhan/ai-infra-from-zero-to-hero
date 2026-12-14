"""A800 micro-benchmarks & end-to-end Qwen3-0.6B training benchmark for Chapter 03.

Usage:
    python benchmarks/flash_attn_bench.py
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
import triton

from mini_flash_attn import (
    chunked_linear_cross_entropy,
    flash_attention,
    fused_rms_norm,
    fused_rope,
    patch_qwen3_triton,
    qwen3_chunked_loss,
)
from qwen3.config import Qwen3Config
from qwen3.model import Qwen3Model, RMSNorm, RotaryEmbedding
from qwen3.ops import cross_entropy


def _eager_gqa_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    B, H_q, S, D = q.shape
    H_kv = k.shape[1]
    if H_q != H_kv:
        k = k.repeat_interleave(H_q // H_kv, dim=1)
        v = v.repeat_interleave(H_q // H_kv, dim=1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(D)
    mask = torch.triu(torch.ones(S, S, device=q.device, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))
    probs = F.softmax(scores.float(), dim=-1).to(v.dtype)
    return torch.matmul(probs, v)


def _sdpa_gqa_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return F.scaled_dot_product_attention(
        q, k, v, is_causal=True, enable_gqa=(q.shape[1] != k.shape[1])
    )


def _measure_fwd_bwd_mem(fn, inputs: tuple[torch.Tensor, ...]) -> tuple[float, float, float]:
    """Return (fwd_ms, fwd_bwd_ms, peak_mib)."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    def _fwd():
        with torch.no_grad():
            return fn(*inputs)

    sample_out = _fwd()
    grad_out = torch.ones_like(sample_out)
    del sample_out
    fwd_ms = triton.testing.do_bench(_fwd, warmup=10, rep=40)

    def _fwd_bwd():
        for t in inputs:
            t.grad = None
        out = fn(*inputs)
        out.backward(grad_out)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    _fwd_bwd()
    torch.cuda.synchronize()
    peak_mib = torch.cuda.max_memory_allocated() / (1024**2)

    fwd_bwd_ms = triton.testing.do_bench(_fwd_bwd, warmup=10, rep=40)
    del grad_out
    return fwd_ms, fwd_bwd_ms, peak_mib


def bench_attention() -> None:
    print(
        f"=== Attention Benchmark on {torch.cuda.get_device_name(0)} (BF16, Causal, GQA Hq=16, Hkv=8, D=128) ==="
    )
    B, H_q, H_kv, D = 2, 16, 8, 128
    print(
        f"{'SeqLen':>8} | {'Backend':>16} | {'Fwd (ms)':>9} | {'Bwd (ms)':>9} | {'Total (ms)':>10} | {'Fwd TFLOP/s':>11} | {'Peak MiB':>9}"
    )
    print("-" * 88)

    for S in [512, 2048, 8192, 16384]:
        # Causal attention forward FLOPs = 2 * (2 * B * H_q * S^2 * D) * 0.5 = 2 * B * H_q * S^2 * D
        fwd_flops = 2.0 * B * H_q * S * S * D
        for name, fn in [
            ("Eager PyTorch", _eager_gqa_attention),
            ("mini_flash_attn", lambda q, k, v: flash_attention(q, k, v, is_causal=True)),
            ("PyTorch SDPA", _sdpa_gqa_attention),
        ]:
            q = torch.randn(B, H_q, S, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            k = torch.randn(B, H_kv, S, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            v = torch.randn(B, H_kv, S, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            try:
                fwd_ms, tot_ms, peak_mib = _measure_fwd_bwd_mem(fn, (q, k, v))
                bwd_ms = max(0.0, tot_ms - fwd_ms)
                tflops = (fwd_flops / (fwd_ms * 1e-3)) / 1e12
                print(
                    f"{S:8d} | {name:>16} | {fwd_ms:9.3f} | {bwd_ms:9.3f} | {tot_ms:10.3f} | {tflops:11.1f} | {peak_mib:9.1f}"
                )
            except torch.cuda.OutOfMemoryError:
                print(
                    f"{S:8d} | {name:>16} | {'OOM':>9} | {'OOM':>9} | {'OOM':>10} | {'-':>11} | {'OOM':>9}"
                )
            del q, k, v
            torch.cuda.empty_cache()
        print("-" * 88)


def bench_fused_ops() -> None:
    print("\n=== Fused Qwen3 Ops Benchmark (BF16, B=2, S=2048, H=1024, V=151936) ===")
    B, S, H, H_q, D, V = 2, 2048, 1024, 16, 128, 151936
    dtype = torch.bfloat16

    # 1. RMSNorm
    x = torch.randn(B, S, H, device="cuda", dtype=dtype, requires_grad=True)
    norm = RMSNorm(H, eps=1e-6).to(device="cuda", dtype=dtype)
    w = norm.weight
    e_f, e_t, e_m = _measure_fwd_bwd_mem(lambda t: norm(t), (x,))
    t_f, t_t, t_m = _measure_fwd_bwd_mem(lambda t: fused_rms_norm(t, w, 1e-6), (x,))
    print(
        f"RMSNorm        | Eager: fwd {e_f:.3f} ms, tot {e_t:.3f} ms, {e_m:.1f} MiB | Triton: fwd {t_f:.3f} ms, tot {t_t:.3f} ms, {t_m:.1f} MiB | speedup {e_t / t_t:.2f}x"
    )
    del x, norm, w

    # 2. RoPE
    rotary = RotaryEmbedding(D, max_position_embeddings=S, theta=1_000_000.0).to("cuda")
    cos, sin = rotary.cos, rotary.sin
    q = torch.randn(B, H_q, S, D, device="cuda", dtype=dtype, requires_grad=True)
    e_f, e_t, e_m = _measure_fwd_bwd_mem(lambda t: rotary(t), (q,))
    t_f, t_t, t_m = _measure_fwd_bwd_mem(lambda t: fused_rope(t, cos, sin), (q,))
    print(
        f"RoPE           | Eager: fwd {e_f:.3f} ms, tot {e_t:.3f} ms, {e_m:.1f} MiB | Triton: fwd {t_f:.3f} ms, tot {t_t:.3f} ms, {t_m:.1f} MiB | speedup {e_t / t_t:.2f}x"
    )
    del q, rotary

    # 3. Linear + Cross-Entropy (V = 151936)
    h = torch.randn(B, S, H, device="cuda", dtype=dtype, requires_grad=True)
    lm_w = torch.randn(V, H, device="cuda", dtype=dtype, requires_grad=True)
    targets = torch.randint(0, V, (B, S), device="cuda")

    def _eager_lm_ce(h_in, w_in):
        return cross_entropy(h_in @ w_in.t(), targets)

    def _chunked_lm_ce(h_in, w_in):
        return chunked_linear_cross_entropy(h_in, w_in, targets, chunk_size=1024)

    e_f, e_t, e_m = _measure_fwd_bwd_mem(_eager_lm_ce, (h, lm_w))
    t_f, t_t, t_m = _measure_fwd_bwd_mem(_chunked_lm_ce, (h, lm_w))
    print(
        f"Linear+CE(152K)| Eager: fwd {e_f:.3f} ms, tot {e_t:.3f} ms, {e_m:.1f} MiB | Triton: fwd {t_f:.3f} ms, tot {t_t:.3f} ms, {t_m:.1f} MiB | speedup {e_t / t_t:.2f}x, mem {e_m / t_m:.2f}x lower"
    )
    del h, lm_w, targets
    torch.cuda.empty_cache()


def bench_qwen3_e2e() -> None:
    print(
        "\n=== End-to-End Qwen3-0.6B BF16 Forward + Backward (no optimizer state, B=2, S=2048) ==="
    )
    cfg = Qwen3Config.qwen3_0_6b()
    B, S = 2, 2048
    seq = torch.randint(0, cfg.vocab_size, (B, S + 1), device="cuda")
    x, y = seq[:, :-1], seq[:, 1:]

    for mode in ["Eager qwen3", "Triton mini_flash_attn"]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model = Qwen3Model(cfg).to(device="cuda", dtype=torch.bfloat16)
        if mode.startswith("Triton"):
            patch_qwen3_triton(model)

        def _step():
            model.zero_grad(set_to_none=True)
            if mode.startswith("Triton"):
                loss = qwen3_chunked_loss(model, x, y, chunk_size=1024)
            else:
                loss = cross_entropy(model(x), y)
            loss.backward()

        _step()
        torch.cuda.synchronize()
        peak_gib = torch.cuda.max_memory_allocated() / (1024**3)
        step_ms = triton.testing.do_bench(_step, warmup=5, rep=20)
        tok_s = (B * S) / (step_ms * 1e-3)
        print(
            f"{mode:24s} | step: {step_ms:7.2f} ms | {tok_s:8.0f} tok/s | peak mem: {peak_gib:6.2f} GiB"
        )
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    assert torch.cuda.is_available(), "CUDA GPU required."
    bench_attention()
    bench_fused_ops()
    bench_qwen3_e2e()
