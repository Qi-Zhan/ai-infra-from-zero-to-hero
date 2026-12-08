"""Triton JIT kernels for Chapter 03."""

import triton
import triton.language as tl


# @region: triton_fa2_fwd
@triton.jit
def _flash_attn_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, O_ptr, L_ptr,
    stride_qb, stride_qh, stride_qq, stride_qd,
    stride_kb, stride_kh, stride_kk, stride_kd,
    stride_vb, stride_vh, stride_vk, stride_vd,
    stride_ob, stride_oh, stride_oq, stride_od,
    stride_lb, stride_lh, stride_lq,
    N_Q, N_K,
    scale,
    H_Q: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
):
    q_tile_idx = tl.program_id(0)
    bh_idx = tl.program_id(1)
    batch_idx = bh_idx // H_Q
    head_idx = bh_idx % H_Q
    kv_head_idx = head_idx // GROUP_SIZE

    q_start = q_tile_idx * BLOCK_M
    # @region: triton_fa2_fwd_ptr
    q_block_ptr = tl.make_block_ptr(
        base=Q_ptr + batch_idx * stride_qb + head_idx * stride_qh,
        shape=(N_Q, D),
        strides=(stride_qq, stride_qd),
        offsets=(q_start, 0),
        block_shape=(BLOCK_M, D),
        order=(1, 0),
    )
    # @endregion: triton_fa2_fwd_ptr
    k_block_ptr = tl.make_block_ptr(
        base=K_ptr + batch_idx * stride_kb + kv_head_idx * stride_kh,
        shape=(N_K, D),
        strides=(stride_kk, stride_kd),
        offsets=(0, 0),
        block_shape=(BLOCK_N, D),
        order=(1, 0),
    )
    v_block_ptr = tl.make_block_ptr(
        base=V_ptr + batch_idx * stride_vb + kv_head_idx * stride_vh,
        shape=(N_K, D),
        strides=(stride_vk, stride_vd),
        offsets=(0, 0),
        block_shape=(BLOCK_N, D),
        order=(1, 0),
    )
    o_block_ptr = tl.make_block_ptr(
        base=O_ptr + batch_idx * stride_ob + head_idx * stride_oh,
        shape=(N_Q, D),
        strides=(stride_oq, stride_od),
        offsets=(q_start, 0),
        block_shape=(BLOCK_M, D),
        order=(1, 0),
    )
    l_block_ptr = tl.make_block_ptr(
        base=L_ptr + batch_idx * stride_lb + head_idx * stride_lh,
        shape=(N_Q,),
        strides=(stride_lq,),
        offsets=(q_start,),
        block_shape=(BLOCK_M,),
        order=(0,),
    )

    # @region: triton_fa2_fwd_core
    q = tl.load(q_block_ptr, boundary_check=(0, 1), padding_option="zero")
    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)

    qk_scale = scale * 1.4426950408889634  # scale * log2(e) for 1-cycle exp2
    q_offs = q_start + tl.arange(0, BLOCK_M)
    k_end = tl.minimum(q_start + BLOCK_M, N_K) if IS_CAUSAL else N_K
    full_end = tl.minimum(q_start, N_K) if IS_CAUSAL else N_K
    n_full_tiles = full_end // BLOCK_N
    n_total_tiles = tl.cdiv(k_end, BLOCK_N)

    # Unmasked interior tiles (no branch or mask inside the pipelined loop)
    for _ in range(0, n_full_tiles):
        k = tl.load(k_block_ptr)
        v = tl.load(v_block_ptr)

        s = tl.dot(q, tl.trans(k), input_precision=DOT_PRECISION) * qk_scale
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        p_tilde = tl.math.exp2(s - m_new[:, None])
        alpha = tl.math.exp2(m_i - m_new)

        l_i = alpha * l_i + tl.sum(p_tilde, axis=1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p_tilde.to(v.dtype), v, acc=acc, input_precision=DOT_PRECISION)
        m_i = m_new

        # @region: triton_fa2_fwd_advance
        k_block_ptr = tl.advance(k_block_ptr, (BLOCK_N, 0))
        v_block_ptr = tl.advance(v_block_ptr, (BLOCK_N, 0))
        # @endregion: triton_fa2_fwd_advance
    # @endregion: triton_fa2_fwd_core

    # @region: triton_fa2_fwd_diag
    # Diagonal (causal) and tail (non-divisible N_K) tiles
    for k_tile in range(n_full_tiles, n_total_tiles):
        k_start = k_tile * BLOCK_N
        k = tl.load(k_block_ptr, boundary_check=(0, 1), padding_option="zero")
        v = tl.load(v_block_ptr, boundary_check=(0, 1), padding_option="zero")

        s = tl.dot(q, tl.trans(k), input_precision=DOT_PRECISION) * qk_scale
        k_offs = k_start + tl.arange(0, BLOCK_N)
        if IS_CAUSAL:
            valid = (k_offs[None, :] < N_K) & (q_offs[:, None] >= k_offs[None, :])
        else:
            valid = k_offs[None, :] < N_K
        s = tl.where(valid, s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        p_tilde = tl.math.exp2(s - m_new[:, None])
        alpha = tl.math.exp2(m_i - m_new)

        l_i = alpha * l_i + tl.sum(p_tilde, axis=1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p_tilde.to(v.dtype), v, acc=acc, input_precision=DOT_PRECISION)
        m_i = m_new

        k_block_ptr = tl.advance(k_block_ptr, (BLOCK_N, 0))
        v_block_ptr = tl.advance(v_block_ptr, (BLOCK_N, 0))
    # @endregion: triton_fa2_fwd_diag

    # @region: triton_fa2_fwd_epilogue
    out = acc / l_i[:, None]
    lse = m_i * 0.6931471805599453 + tl.log(l_i)
    tl.store(o_block_ptr, out.to(O_ptr.dtype.element_ty), boundary_check=(0, 1))
    tl.store(l_block_ptr, lse, boundary_check=(0,))
    # @endregion: triton_fa2_fwd_epilogue
# @endregion: triton_fa2_fwd


# @region: triton_fa2_bwd
@triton.jit
def _flash_attn_bwd_dkv_kernel(
    Q_ptr, K_ptr, V_ptr, dO_ptr, L_ptr, D_ptr,
    dK_ptr, dV_ptr,
    stride_qb, stride_qh, stride_qq, stride_qd,
    stride_kb, stride_kh, stride_kk, stride_kd,
    stride_vb, stride_vh, stride_vk, stride_vd,
    stride_dob, stride_doh, stride_doq, stride_dod,
    stride_lb, stride_lh, stride_lq,
    stride_dkb, stride_dkh, stride_dkk, stride_dkd,
    stride_dvb, stride_dvh, stride_dvk, stride_dvd,
    N_Q, N_K,
    scale,
    H_KV: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
):
    k_tile_idx = tl.program_id(0)
    b_kv_idx = tl.program_id(1)
    batch_idx = b_kv_idx // H_KV
    kv_head_idx = b_kv_idx % H_KV

    k_start = k_tile_idx * BLOCK_N
    k_offs = k_start + tl.arange(0, BLOCK_N)

    k_block_ptr = tl.make_block_ptr(
        base=K_ptr + batch_idx * stride_kb + kv_head_idx * stride_kh,
        shape=(N_K, D),
        strides=(stride_kk, stride_kd),
        offsets=(k_start, 0),
        block_shape=(BLOCK_N, D),
        order=(1, 0),
    )
    v_block_ptr = tl.make_block_ptr(
        base=V_ptr + batch_idx * stride_vb + kv_head_idx * stride_vh,
        shape=(N_K, D),
        strides=(stride_vk, stride_vd),
        offsets=(k_start, 0),
        block_shape=(BLOCK_N, D),
        order=(1, 0),
    )
    dk_block_ptr = tl.make_block_ptr(
        base=dK_ptr + batch_idx * stride_dkb + kv_head_idx * stride_dkh,
        shape=(N_K, D),
        strides=(stride_dkk, stride_dkd),
        offsets=(k_start, 0),
        block_shape=(BLOCK_N, D),
        order=(1, 0),
    )
    dv_block_ptr = tl.make_block_ptr(
        base=dV_ptr + batch_idx * stride_dvb + kv_head_idx * stride_dvh,
        shape=(N_K, D),
        strides=(stride_dvk, stride_dvd),
        offsets=(k_start, 0),
        block_shape=(BLOCK_N, D),
        order=(1, 0),
    )

    k = tl.load(k_block_ptr, boundary_check=(0, 1), padding_option="zero")
    v = tl.load(v_block_ptr, boundary_check=(0, 1), padding_option="zero")
    dk = tl.zeros((BLOCK_N, D), dtype=tl.float32)
    dv = tl.zeros((BLOCK_N, D), dtype=tl.float32)

    q_start_tile = (k_start // BLOCK_M) if IS_CAUSAL else 0
    n_q_tiles = tl.cdiv(N_Q, BLOCK_M)

    for g in range(0, GROUP_SIZE):
        head_idx = kv_head_idx * GROUP_SIZE + g
        q_offset = q_start_tile * BLOCK_M
        q_block_ptr = tl.make_block_ptr(
            base=Q_ptr + batch_idx * stride_qb + head_idx * stride_qh,
            shape=(N_Q, D),
            strides=(stride_qq, stride_qd),
            offsets=(q_offset, 0),
            block_shape=(BLOCK_M, D),
            order=(1, 0),
        )
        do_block_ptr = tl.make_block_ptr(
            base=dO_ptr + batch_idx * stride_dob + head_idx * stride_doh,
            shape=(N_Q, D),
            strides=(stride_doq, stride_dod),
            offsets=(q_offset, 0),
            block_shape=(BLOCK_M, D),
            order=(1, 0),
        )
        l_block_ptr = tl.make_block_ptr(
            base=L_ptr + batch_idx * stride_lb + head_idx * stride_lh,
            shape=(N_Q,),
            strides=(stride_lq,),
            offsets=(q_offset,),
            block_shape=(BLOCK_M,),
            order=(0,),
        )
        d_block_ptr = tl.make_block_ptr(
            base=D_ptr + batch_idx * stride_lb + head_idx * stride_lh,
            shape=(N_Q,),
            strides=(stride_lq,),
            offsets=(q_offset,),
            block_shape=(BLOCK_M,),
            order=(0,),
        )

        for q_tile in range(q_start_tile, n_q_tiles):
            q_start = q_tile * BLOCK_M
            q = tl.load(q_block_ptr, boundary_check=(0, 1), padding_option="zero")
            do = tl.load(do_block_ptr, boundary_check=(0, 1), padding_option="zero")
            l_i = tl.load(l_block_ptr, boundary_check=(0,), padding_option="zero")
            d_i = tl.load(d_block_ptr, boundary_check=(0,), padding_option="zero")

            s = tl.dot(q, tl.trans(k), input_precision=DOT_PRECISION) * scale
            q_offs = q_start + tl.arange(0, BLOCK_M)
            valid = (q_offs[:, None] < N_Q) & (k_offs[None, :] < N_K)
            if IS_CAUSAL and (q_start < k_start + BLOCK_N):
                valid = valid & (q_offs[:, None] >= k_offs[None, :])
            p = tl.where(valid, tl.exp(s - l_i[:, None]), 0.0)

            dv = tl.dot(tl.trans(p.to(do.dtype)), do, acc=dv, input_precision=DOT_PRECISION)
            dp = tl.dot(do, tl.trans(v), input_precision=DOT_PRECISION)
            ds = p * (dp - d_i[:, None]) * scale
            dk = tl.dot(tl.trans(ds.to(q.dtype)), q, acc=dk, input_precision=DOT_PRECISION)

            q_block_ptr = tl.advance(q_block_ptr, (BLOCK_M, 0))
            do_block_ptr = tl.advance(do_block_ptr, (BLOCK_M, 0))
            l_block_ptr = tl.advance(l_block_ptr, (BLOCK_M,))
            d_block_ptr = tl.advance(d_block_ptr, (BLOCK_M,))

    tl.store(dk_block_ptr, dk.to(dK_ptr.dtype.element_ty), boundary_check=(0, 1))
    tl.store(dv_block_ptr, dv.to(dV_ptr.dtype.element_ty), boundary_check=(0, 1))


@triton.jit
def _flash_attn_bwd_dq_kernel(
    Q_ptr, K_ptr, V_ptr, dO_ptr, L_ptr, D_ptr,
    dQ_ptr,
    stride_qb, stride_qh, stride_qq, stride_qd,
    stride_kb, stride_kh, stride_kk, stride_kd,
    stride_vb, stride_vh, stride_vk, stride_vd,
    stride_dob, stride_doh, stride_doq, stride_dod,
    stride_lb, stride_lh, stride_lq,
    stride_dqb, stride_dqh, stride_dqq, stride_dqd,
    N_Q, N_K,
    scale,
    H_Q: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
):
    q_tile_idx = tl.program_id(0)
    bh_idx = tl.program_id(1)
    batch_idx = bh_idx // H_Q
    head_idx = bh_idx % H_Q
    kv_head_idx = head_idx // GROUP_SIZE

    q_start = q_tile_idx * BLOCK_M
    q_offs = q_start + tl.arange(0, BLOCK_M)

    q_block_ptr = tl.make_block_ptr(
        base=Q_ptr + batch_idx * stride_qb + head_idx * stride_qh,
        shape=(N_Q, D),
        strides=(stride_qq, stride_qd),
        offsets=(q_start, 0),
        block_shape=(BLOCK_M, D),
        order=(1, 0),
    )
    do_block_ptr = tl.make_block_ptr(
        base=dO_ptr + batch_idx * stride_dob + head_idx * stride_doh,
        shape=(N_Q, D),
        strides=(stride_doq, stride_dod),
        offsets=(q_start, 0),
        block_shape=(BLOCK_M, D),
        order=(1, 0),
    )
    dq_block_ptr = tl.make_block_ptr(
        base=dQ_ptr + batch_idx * stride_dqb + head_idx * stride_dqh,
        shape=(N_Q, D),
        strides=(stride_dqq, stride_dqd),
        offsets=(q_start, 0),
        block_shape=(BLOCK_M, D),
        order=(1, 0),
    )
    l_block_ptr = tl.make_block_ptr(
        base=L_ptr + batch_idx * stride_lb + head_idx * stride_lh,
        shape=(N_Q,),
        strides=(stride_lq,),
        offsets=(q_start,),
        block_shape=(BLOCK_M,),
        order=(0,),
    )
    d_block_ptr = tl.make_block_ptr(
        base=D_ptr + batch_idx * stride_lb + head_idx * stride_lh,
        shape=(N_Q,),
        strides=(stride_lq,),
        offsets=(q_start,),
        block_shape=(BLOCK_M,),
        order=(0,),
    )
    k_block_ptr = tl.make_block_ptr(
        base=K_ptr + batch_idx * stride_kb + kv_head_idx * stride_kh,
        shape=(N_K, D),
        strides=(stride_kk, stride_kd),
        offsets=(0, 0),
        block_shape=(BLOCK_N, D),
        order=(1, 0),
    )
    v_block_ptr = tl.make_block_ptr(
        base=V_ptr + batch_idx * stride_vb + kv_head_idx * stride_vh,
        shape=(N_K, D),
        strides=(stride_vk, stride_vd),
        offsets=(0, 0),
        block_shape=(BLOCK_N, D),
        order=(1, 0),
    )

    q = tl.load(q_block_ptr, boundary_check=(0, 1), padding_option="zero")
    do = tl.load(do_block_ptr, boundary_check=(0, 1), padding_option="zero")
    l_i = tl.load(l_block_ptr, boundary_check=(0,), padding_option="zero")
    d_i = tl.load(d_block_ptr, boundary_check=(0,), padding_option="zero")
    dq = tl.zeros((BLOCK_M, D), dtype=tl.float32)

    k_end = tl.minimum(q_start + BLOCK_M, N_K) if IS_CAUSAL else N_K
    n_k_tiles = tl.cdiv(k_end, BLOCK_N)

    for k_tile in range(0, n_k_tiles):
        k_start = k_tile * BLOCK_N
        k = tl.load(k_block_ptr, boundary_check=(0, 1), padding_option="zero")
        v = tl.load(v_block_ptr, boundary_check=(0, 1), padding_option="zero")

        s = tl.dot(q, tl.trans(k), input_precision=DOT_PRECISION) * scale
        k_offs = k_start + tl.arange(0, BLOCK_N)
        valid = (q_offs[:, None] < N_Q) & (k_offs[None, :] < N_K)
        if IS_CAUSAL and (k_start + BLOCK_N > q_start):
            valid = valid & (q_offs[:, None] >= k_offs[None, :])
        p = tl.where(valid, tl.exp(s - l_i[:, None]), 0.0)

        dp = tl.dot(do, tl.trans(v), input_precision=DOT_PRECISION)
        ds = p * (dp - d_i[:, None]) * scale
        dq = tl.dot(ds.to(k.dtype), k, acc=dq, input_precision=DOT_PRECISION)

        k_block_ptr = tl.advance(k_block_ptr, (BLOCK_N, 0))
        v_block_ptr = tl.advance(v_block_ptr, (BLOCK_N, 0))

    tl.store(dq_block_ptr, dq.to(dQ_ptr.dtype.element_ty), boundary_check=(0, 1))
# @endregion: triton_fa2_bwd


# @region: triton_rmsnorm
# @region: rmsnorm_fwd
@triton.jit
def _rms_norm_fwd_kernel(
    X_ptr, W_ptr, Y_ptr, Rstd_ptr,
    stride_x, stride_y,
    D, eps,
    BLOCK_D: tl.constexpr,
):
    # @region: locate
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    # @endregion: locate

    # @region: norm
    x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    mean_sq = tl.sum(x * x, axis=0) / D
    rstd = tl.rsqrt(mean_sq + eps)
    y = x * rstd * w
    # @endregion: norm

    # @region: store
    tl.store(Y_ptr + row * stride_y + cols, y.to(Y_ptr.dtype.element_ty), mask=mask)
    tl.store(Rstd_ptr + row, rstd)
    # @endregion: store
# @endregion: rmsnorm_fwd

@triton.jit
def _rms_norm_bwd_kernel(
    X_ptr, W_ptr, dY_ptr, Rstd_ptr,
    dX_ptr, Partial_dW_ptr,
    stride_x, stride_dy, stride_dx, stride_pdw,
    N_ROWS, D,
    ROWS_PER_PROG: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    prog_id = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    row_start = prog_id * ROWS_PER_PROG
    row_end = tl.minimum(row_start + ROWS_PER_PROG, N_ROWS)

    for row in range(row_start, row_end):
        x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dY_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(Rstd_ptr + row)

        x_hat = x * rstd
        dw_acc += dy * x_hat

        m = dy * w
        c = tl.sum(m * x_hat, axis=0) / D
        dx = (m - x_hat * c) * rstd
        tl.store(dX_ptr + row * stride_dx + cols, dx.to(dX_ptr.dtype.element_ty), mask=mask)

    tl.store(Partial_dW_ptr + prog_id * stride_pdw + cols, dw_acc, mask=mask)
# @endregion: triton_rmsnorm


# @region: triton_rope
@triton.jit
def _rope_kernel(
    X_ptr, Cos_ptr, Sin_ptr, Y_ptr,
    stride_xb, stride_xh, stride_xs, stride_xd,
    stride_cs, stride_cd,
    stride_yb, stride_yh, stride_ys, stride_yd,
    H, S,
    HALF_D: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    SIGN: tl.constexpr,  # +1 for forward, -1 for backward (transpose of rotation)
):
    s_idx = tl.program_id(0)
    bh_idx = tl.program_id(1)
    b_idx = bh_idx // H
    h_idx = bh_idx % H

    offs = tl.arange(0, BLOCK_HALF)
    mask = offs < HALF_D

    x_base = X_ptr + b_idx * stride_xb + h_idx * stride_xh + s_idx * stride_xs
    y_base = Y_ptr + b_idx * stride_yb + h_idx * stride_yh + s_idx * stride_ys
    c_base = Cos_ptr + s_idx * stride_cs
    s_base = Sin_ptr + s_idx * stride_cs

    x1 = tl.load(x_base + offs * stride_xd, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(x_base + (offs + HALF_D) * stride_xd, mask=mask, other=0.0).to(tl.float32)
    cos = tl.load(c_base + offs * stride_cd, mask=mask, other=0.0).to(tl.float32)
    sin = tl.load(s_base + offs * stride_cd, mask=mask, other=0.0).to(tl.float32) * SIGN

    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin

    tl.store(y_base + offs * stride_yd, y1.to(Y_ptr.dtype.element_ty), mask=mask)
    tl.store(y_base + (offs + HALF_D) * stride_yd, y2.to(Y_ptr.dtype.element_ty), mask=mask)
# @endregion: triton_rope


# @region: triton_ce
@triton.jit
def _cross_entropy_fwd_kernel(
    Logits_ptr, Targets_ptr, Loss_ptr, Lse_ptr,
    stride_lr, stride_lv,
    V, ignore_index,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    target = tl.load(Targets_ptr + row)
    if target == ignore_index:
        tl.store(Lse_ptr + row, 0.0)
        tl.store(Loss_ptr + row, 0.0)
        return

    m = float("-inf")
    s = 0.0
    row_ptr = Logits_ptr + row * stride_lr

    for v0 in range(0, V, BLOCK_V):
        offs = v0 + tl.arange(0, BLOCK_V)
        mask = offs < V
        x = tl.load(row_ptr + offs * stride_lv, mask=mask, other=float("-inf")).to(tl.float32)
        m_new = tl.maximum(m, tl.max(x, axis=0))
        s = s * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
        m = m_new

    lse = m + tl.log(s)
    target_logit = tl.load(row_ptr + target * stride_lv).to(tl.float32)
    tl.store(Lse_ptr + row, lse)
    tl.store(Loss_ptr + row, lse - target_logit)

@triton.jit
def _cross_entropy_bwd_kernel(
    Logits_ptr, Targets_ptr, Lse_ptr, dLogits_ptr,
    stride_lr, stride_lv,
    stride_dr, stride_dv,
    V, ignore_index, grad_scale,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    target = tl.load(Targets_ptr + row)
    in_ptr = Logits_ptr + row * stride_lr
    out_ptr = dLogits_ptr + row * stride_dr

    if target == ignore_index:
        zeros = tl.zeros((BLOCK_V,), dtype=dLogits_ptr.dtype.element_ty)
        for v0 in range(0, V, BLOCK_V):
            offs = v0 + tl.arange(0, BLOCK_V)
            tl.store(out_ptr + offs * stride_dv, zeros, mask=offs < V)
        return

    lse = tl.load(Lse_ptr + row)
    for v0 in range(0, V, BLOCK_V):
        offs = v0 + tl.arange(0, BLOCK_V)
        mask = offs < V
        x = tl.load(in_ptr + offs * stride_lv, mask=mask, other=float("-inf")).to(tl.float32)
        prob = tl.exp(x - lse)
        grad = (prob - tl.where(offs == target, 1.0, 0.0)) * grad_scale
        tl.store(out_ptr + offs * stride_dv, grad.to(dLogits_ptr.dtype.element_ty), mask=mask)
# @endregion: triton_ce
