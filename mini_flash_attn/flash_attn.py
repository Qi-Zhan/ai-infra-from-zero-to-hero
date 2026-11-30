"""FlashAttention-2 forward & backward in pure PyTorch and Triton (Chapter 03).

The Triton implementation uses `tl.make_block_ptr` + `tl.advance` so the kernel
mirrors Algorithm 2 (Online Softmax + Tiling + Recomputed Backward) line-for-line,
with native GQA head grouping and zero-atomic split backward passes.
"""

from __future__ import annotations

import math

import torch


# @region: fa2_forward
def flash_attention_forward(
    Q: torch.Tensor,  # [B, H, N_q, D]
    K: torch.Tensor,  # [B, H_kv, N_k, D]
    V: torch.Tensor,  # [B, H_kv, N_k, D]
    Br: int = 64,
    Bc: int = 64,
    is_causal: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, H, N_q, D = Q.shape
    _, H_kv, N_k, _ = K.shape
    assert H % H_kv == 0
    group_size = H // H_kv
    if group_size > 1:
        K = K.repeat_interleave(group_size, dim=1)
        V = V.repeat_interleave(group_size, dim=1)

    scale = 1.0 / math.sqrt(D)
    O = torch.zeros_like(Q)
    L = torch.empty((B, H, N_q), device=Q.device, dtype=torch.float32)

    for i0 in range(0, N_q, Br):
        i1 = min(i0 + Br, N_q)
        Q_i = Q[:, :, i0:i1, :].float()
        m_i = torch.full((B, H, i1 - i0, 1), -torch.inf, device=Q.device, dtype=torch.float32)
        l_i = torch.zeros((B, H, i1 - i0, 1), device=Q.device, dtype=torch.float32)
        O_i = torch.zeros((B, H, i1 - i0, D), device=Q.device, dtype=torch.float32)

        j_limit = min(i1, N_k) if is_causal else N_k
        for j0 in range(0, j_limit, Bc):
            j1 = min(j0 + Bc, N_k)
            K_j = K[:, :, j0:j1, :].float()
            V_j = V[:, :, j0:j1, :].float()

            S_ij = (Q_i @ K_j.transpose(-2, -1)) * scale
            if is_causal and j1 > i0:
                q_pos = torch.arange(i0, i1, device=Q.device)[:, None]
                k_pos = torch.arange(j0, j1, device=Q.device)[None, :]
                S_ij = S_ij.masked_fill(q_pos < k_pos, -torch.inf)

            m_new = torch.maximum(m_i, S_ij.amax(dim=-1, keepdim=True))
            P_tilde = torch.exp(S_ij - m_new)
            alpha = torch.exp(m_i - m_new)

            l_i = alpha * l_i + P_tilde.sum(dim=-1, keepdim=True)
            O_i = alpha * O_i + (P_tilde @ V_j)
            m_i = m_new

        O[:, :, i0:i1, :] = (O_i / l_i).to(Q.dtype)
        L[:, :, i0:i1] = (m_i + torch.log(l_i)).squeeze(-1)

    return O, L
# @endregion: fa2_forward


def _select_block_sizes(head_dim: int, dtype: torch.dtype, is_bwd: bool = False) -> tuple[int, int, int, int]:
    """Select (BLOCK_M, BLOCK_N, num_warps, num_stages) tuned for Ampere/Hopper SRAM."""
    if dtype == torch.float32:
        return (32, 32, 4, 2) if head_dim >= 128 else (64, 32, 4, 2)
    if is_bwd:
        return (64, 64, 4, 2)
    if head_dim >= 128:
        return (128, 64, 4, 2)
    return (128, 64, 4, 3)


class FlashAttention2(torch.autograd.Function):
    """Autograd wrapper for Triton FlashAttention-2 with native GQA support."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        is_causal: bool = False,
    ) -> torch.Tensor:
        from triton import cdiv
        from .kernels import _flash_attn_fwd_kernel

        assert q.is_cuda, "FlashAttention2 Triton kernel requires CUDA + Triton."
        assert q.ndim == 4 and k.ndim == 4 and v.ndim == 4, "Expected [B, H, S, D] tensors."
        B, H_Q, N_Q, D = q.shape
        _, H_KV, N_K, D_k = k.shape
        assert D == D_k == v.shape[-1] and k.shape[:3] == v.shape[:3]
        assert H_Q % H_KV == 0, f"H_Q ({H_Q}) must be divisible by H_KV ({H_KV})."
        assert (D & (D - 1)) == 0 and D >= 16, f"head_dim must be a power of 2 >= 16, got {D}."

        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()

        o = torch.empty_like(q)
        lse = torch.empty((B, H_Q, N_Q), device=q.device, dtype=torch.float32)

        scale = 1.0 / math.sqrt(D)
        group_size = H_Q // H_KV
        block_m, block_n, num_warps, num_stages = _select_block_sizes(D, q.dtype, is_bwd=False)
        dot_precision = "ieee" if q.dtype == torch.float32 else "tf32"

        grid = (cdiv(N_Q, block_m), B * H_Q)
        _flash_attn_fwd_kernel[grid](
            q, k, v, o, lse,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            o.stride(0), o.stride(1), o.stride(2), o.stride(3),
            lse.stride(0), lse.stride(1), lse.stride(2),
            N_Q, N_K,
            scale,
            H_Q=H_Q,
            GROUP_SIZE=group_size,
            D=D,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            IS_CAUSAL=is_causal,
            DOT_PRECISION=dot_precision,
            num_warps=num_warps,
            num_stages=num_stages,
        )

        ctx.save_for_backward(q, k, v, o, lse)
        ctx.is_causal = is_causal
        ctx.scale = scale
        return o

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        from triton import cdiv
        from .kernels import _flash_attn_bwd_dkv_kernel, _flash_attn_bwd_dq_kernel

        q, k, v, o, lse = ctx.saved_tensors
        do = do.contiguous()

        B, H_Q, N_Q, D = q.shape
        _, H_KV, N_K, _ = k.shape
        group_size = H_Q // H_KV
        dot_precision = "ieee" if q.dtype == torch.float32 else "tf32"
        block_m, block_n, num_warps, num_stages = _select_block_sizes(D, q.dtype, is_bwd=True)

        delta = (do.float() * o.float()).sum(dim=-1).contiguous()
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)

        grid_dkv = (cdiv(N_K, block_n), B * H_KV)
        _flash_attn_bwd_dkv_kernel[grid_dkv](
            q, k, v, do, lse, delta,
            dk, dv,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            do.stride(0), do.stride(1), do.stride(2), do.stride(3),
            lse.stride(0), lse.stride(1), lse.stride(2),
            dk.stride(0), dk.stride(1), dk.stride(2), dk.stride(3),
            dv.stride(0), dv.stride(1), dv.stride(2), dv.stride(3),
            N_Q, N_K,
            ctx.scale,
            H_KV=H_KV,
            GROUP_SIZE=group_size,
            D=D,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            IS_CAUSAL=ctx.is_causal,
            DOT_PRECISION=dot_precision,
            num_warps=num_warps,
            num_stages=num_stages,
        )

        grid_dq = (cdiv(N_Q, block_m), B * H_Q)
        _flash_attn_bwd_dq_kernel[grid_dq](
            q, k, v, do, lse, delta,
            dq,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            do.stride(0), do.stride(1), do.stride(2), do.stride(3),
            lse.stride(0), lse.stride(1), lse.stride(2),
            dq.stride(0), dq.stride(1), dq.stride(2), dq.stride(3),
            N_Q, N_K,
            ctx.scale,
            H_Q=H_Q,
            GROUP_SIZE=group_size,
            D=D,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            IS_CAUSAL=ctx.is_causal,
            DOT_PRECISION=dot_precision,
            num_warps=num_warps,
            num_stages=num_stages,
        )

        return dq, dk, dv, None


def flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool = False,
) -> torch.Tensor:
    """Compute scaled dot-product attention via Triton FlashAttention-2 on CUDA.

    Falls back to the tiled PyTorch reference when running on CPU.
    """
    if q.is_cuda:
        return FlashAttention2.apply(q, k, v, is_causal)
    out, _ = flash_attention_forward(q, k, v, is_causal=is_causal)
    return out
