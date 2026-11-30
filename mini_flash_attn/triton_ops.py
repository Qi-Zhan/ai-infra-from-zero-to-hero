"""Triton fused operators for Qwen3: RMSNorm, RoPE, and Chunked Cross-Entropy (Chapter 03)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


class _FusedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        from triton import next_power_of_2
        from .kernels import _rms_norm_fwd_kernel

        orig_shape = x.shape
        D = orig_shape[-1]
        x_2d = x.reshape(-1, D).contiguous()
        n_rows = x_2d.shape[0]
        y = torch.empty_like(x_2d)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)

        block_d = next_power_of_2(D)
        num_warps = 4 if block_d <= 2048 else 8
        _rms_norm_fwd_kernel[(n_rows,)](
            x_2d, weight.contiguous(), y, rstd,
            x_2d.stride(0), y.stride(0),
            D, eps,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        ctx.save_for_backward(x_2d, weight, rstd)
        ctx.orig_shape = orig_shape
        ctx.block_d = block_d
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        from triton import cdiv
        from .kernels import _rms_norm_bwd_kernel

        x_2d, weight, rstd = ctx.saved_tensors
        n_rows, D = x_2d.shape
        dy_2d = dy.reshape(n_rows, D).contiguous()
        dx = torch.empty_like(x_2d)

        rows_per_prog = max(1, min(64, cdiv(n_rows, 128)))
        n_progs = cdiv(n_rows, rows_per_prog)
        partial_dw = torch.empty((n_progs, D), device=x_2d.device, dtype=torch.float32)

        num_warps = 4 if ctx.block_d <= 2048 else 8
        _rms_norm_bwd_kernel[(n_progs,)](
            x_2d, weight.contiguous(), dy_2d, rstd,
            dx, partial_dw,
            x_2d.stride(0), dy_2d.stride(0), dx.stride(0), partial_dw.stride(0),
            n_rows, D,
            ROWS_PER_PROG=rows_per_prog,
            BLOCK_D=ctx.block_d,
            num_warps=num_warps,
        )
        dw = partial_dw.sum(dim=0).to(weight.dtype)
        return dx.view(ctx.orig_shape), dw, None


def fused_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Fused RMSNorm in Triton (CUDA) with pure-PyTorch fallback on CPU."""
    if x.is_cuda:
        return _FusedRMSNorm.apply(x, weight, eps)
    x_fp32 = x.float()
    rstd = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_fp32 * rstd * weight.float()).to(x.dtype)


class _FusedRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        from triton import next_power_of_2
        from .kernels import _rope_kernel

        assert x.ndim == 4, f"Expected [B, H, S, D], got {tuple(x.shape)}"
        B, H, S, D = x.shape
        assert D % 2 == 0
        x = x.contiguous()
        cos = cos.contiguous()
        sin = sin.contiguous()
        y = torch.empty_like(x)

        half_d = D // 2
        block_half = next_power_of_2(half_d)
        _rope_kernel[(S, B * H)](
            x, cos, sin, y,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            cos.stride(0), cos.stride(1),
            y.stride(0), y.stride(1), y.stride(2), y.stride(3),
            H, S,
            HALF_D=half_d,
            BLOCK_HALF=block_half,
            SIGN=1,
            num_warps=2 if block_half <= 64 else 4,
        )
        ctx.save_for_backward(cos, sin)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        from triton import next_power_of_2
        from .kernels import _rope_kernel

        cos, sin = ctx.saved_tensors
        B, H, S, D = dy.shape
        dy = dy.contiguous()
        dx = torch.empty_like(dy)

        half_d = D // 2
        block_half = next_power_of_2(half_d)
        _rope_kernel[(S, B * H)](
            dy, cos, sin, dx,
            dy.stride(0), dy.stride(1), dy.stride(2), dy.stride(3),
            cos.stride(0), cos.stride(1),
            dx.stride(0), dx.stride(1), dx.stride(2), dx.stride(3),
            H, S,
            HALF_D=half_d,
            BLOCK_HALF=block_half,
            SIGN=-1,
            num_warps=2 if block_half <= 64 else 4,
        )
        return dx, None, None


def fused_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Fused half-split Rotary Position Embedding in Triton (CUDA) with CPU fallback."""
    if x.is_cuda:
        return _FusedRoPE.apply(x, cos, sin)
    half = x.shape[-1] // 2
    first, second = x.float().chunk(2, dim=-1)
    cos, sin = cos[..., :half], sin[..., :half]
    return torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1).to(x.dtype)


class _FusedCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = -100) -> torch.Tensor:
        from triton import next_power_of_2
        from .kernels import _cross_entropy_fwd_kernel

        V = logits.shape[-1]
        logits_2d = logits.reshape(-1, V).contiguous()
        targets_1d = targets.reshape(-1).contiguous()
        N = logits_2d.shape[0]
        valid_count = int((targets_1d != ignore_index).sum().item())

        losses = torch.empty((N,), device=logits.device, dtype=torch.float32)
        lse = torch.empty((N,), device=logits.device, dtype=torch.float32)
        block_v = min(4096, next_power_of_2(V))

        _cross_entropy_fwd_kernel[(N,)](
            logits_2d, targets_1d, losses, lse,
            logits_2d.stride(0), logits_2d.stride(1),
            V, ignore_index,
            BLOCK_V=block_v,
            num_warps=8 if block_v >= 2048 else 4,
        )
        ctx.save_for_backward(logits_2d, targets_1d, lse)
        ctx.orig_shape = logits.shape
        ctx.block_v = block_v
        ctx.ignore_index = ignore_index
        ctx.valid_count = valid_count
        if valid_count == 0:
            return torch.zeros((), device=logits.device, dtype=torch.float32)
        return losses.sum() / valid_count

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        from .kernels import _cross_entropy_bwd_kernel

        logits_2d, targets_1d, lse = ctx.saved_tensors
        N, V = logits_2d.shape
        if ctx.valid_count == 0:
            return torch.zeros(ctx.orig_shape, device=logits_2d.device, dtype=logits_2d.dtype), None, None
        dlogits = torch.empty_like(logits_2d)
        grad_scale = float(grad_out.item()) / ctx.valid_count

        _cross_entropy_bwd_kernel[(N,)](
            logits_2d, targets_1d, lse, dlogits,
            logits_2d.stride(0), logits_2d.stride(1),
            dlogits.stride(0), dlogits.stride(1),
            V, ctx.ignore_index, grad_scale,
            BLOCK_V=ctx.block_v,
            num_warps=8 if ctx.block_v >= 2048 else 4,
        )
        return dlogits.view(ctx.orig_shape), None, None


def fused_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Online-LSE fused cross-entropy without materializing FP32 softmax probabilities."""
    if logits.is_cuda:
        return _FusedCrossEntropy.apply(logits, targets, ignore_index)
    t_flat = targets.reshape(-1)
    if (t_flat == ignore_index).all():
        return logits.float().sum() * 0.0
    return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), t_flat, ignore_index=ignore_index)


# @region: triton_chunked_ce
class _ChunkedLinearCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,    # [..., H]
        weight: torch.Tensor,    # [V, H]
        targets: torch.Tensor,   # [...]
        chunk_size: int = 1024,
        ignore_index: int = -100,
    ) -> torch.Tensor:
        H = hidden.shape[-1]
        V = weight.shape[0]
        h_2d = hidden.reshape(-1, H).contiguous()
        t_1d = targets.reshape(-1).contiguous()
        N = h_2d.shape[0]
        valid_count = int((t_1d != ignore_index).sum().item())

        need_dh, need_dw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        need_grad = need_dh or need_dw
        dh = torch.zeros_like(h_2d) if need_dh else None
        dw = torch.zeros_like(weight, dtype=torch.float32) if need_dw else None

        if valid_count == 0:
            ctx.orig_shape = hidden.shape
            ctx.weight_dtype = weight.dtype
            ctx.save_for_backward(
                dh if dh is not None else torch.empty(0, device=hidden.device),
                dw if dw is not None else torch.empty(0, device=hidden.device),
            )
            ctx.has_dh = dh is not None
            ctx.has_dw = dw is not None
            return torch.zeros((), device=hidden.device, dtype=torch.float32)

        total_loss = torch.zeros((), device=hidden.device, dtype=torch.float32)
        if hidden.is_cuda:
            from triton import next_power_of_2
            from .kernels import _cross_entropy_bwd_kernel, _cross_entropy_fwd_kernel

            block_v = min(4096, next_power_of_2(V))

        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            n_chunk = end - start
            h_chunk = h_2d[start:end]
            t_chunk = t_1d[start:end]
            logits = h_chunk @ weight.t()

            if hidden.is_cuda:
                losses = torch.empty((n_chunk,), device=hidden.device, dtype=torch.float32)
                lse = torch.empty((n_chunk,), device=hidden.device, dtype=torch.float32)
                _cross_entropy_fwd_kernel[(n_chunk,)](
                    logits, t_chunk, losses, lse,
                    logits.stride(0), logits.stride(1),
                    V, ignore_index,
                    BLOCK_V=block_v,
                    num_warps=8 if block_v >= 2048 else 4,
                )
                total_loss += losses.sum()
                if need_grad:
                    _cross_entropy_bwd_kernel[(n_chunk,)](
                        logits, t_chunk, lse, logits,
                        logits.stride(0), logits.stride(1),
                        logits.stride(0), logits.stride(1),
                        V, ignore_index, 1.0 / valid_count,
                        BLOCK_V=block_v,
                        num_warps=8 if block_v >= 2048 else 4,
                    )
                    if dh is not None:
                        dh[start:end] = logits @ weight
                    if dw is not None:
                        dw.add_(torch.matmul(logits.t(), h_chunk))
            else:
                logits_f32 = logits.float()
                valid_mask = t_chunk != ignore_index
                if valid_mask.any():
                    total_loss += F.cross_entropy(
                        logits_f32[valid_mask], t_chunk[valid_mask], reduction="sum"
                    )
                    if need_grad:
                        probs = F.softmax(logits_f32, dim=-1)
                        valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
                        probs[valid_idx, t_chunk[valid_idx]] -= 1.0
                        probs[~valid_mask] = 0.0
                        dlogits = (probs / valid_count).to(hidden.dtype)
                        if dh is not None:
                            dh[start:end] = dlogits @ weight
                        if dw is not None:
                            dw.add_(torch.matmul(dlogits.t(), h_chunk))

        ctx.orig_shape = hidden.shape
        ctx.weight_dtype = weight.dtype
        ctx.save_for_backward(
            dh if dh is not None else torch.empty(0, device=hidden.device),
            dw if dw is not None else torch.empty(0, device=hidden.device),
        )
        ctx.has_dh = dh is not None
        ctx.has_dw = dw is not None
        return total_loss / valid_count

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        dh, dw = ctx.saved_tensors
        scale = grad_out.to(torch.float32)
        grad_h = (dh.float() * scale).to(dh.dtype).view(ctx.orig_shape) if ctx.has_dh else None
        grad_w = (dw * scale).to(ctx.weight_dtype) if ctx.has_dw else None
        return grad_h, grad_w, None, None, None
# @endregion: triton_chunked_ce


def chunked_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 1024,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute Linear(hidden, weight) + CrossEntropy in token chunks to avoid [B*S, V] peak memory."""
    return _ChunkedLinearCrossEntropy.apply(hidden, weight, targets, chunk_size, ignore_index)
