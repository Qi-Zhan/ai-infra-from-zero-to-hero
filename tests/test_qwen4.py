"""CS336-style incremental acceptance tests aligned with official Qwen4 (`qwen4_moe`).

Implement each module in `qwen4/model.py` in plain PyTorch and unlock tests step by step:
    uv run pytest tests/test_qwen4.py -k gated_residual
    uv run pytest tests/test_qwen4.py -k gdn
    uv run pytest tests/test_qwen4.py -k qsa
    uv run pytest tests/test_qwen4.py -k ple
    uv run pytest tests/test_qwen4.py -k moe
    uv run pytest tests/test_qwen4.py -k mtp
    uv run pytest tests/test_qwen4.py -k model
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from qwen3.ops import clip_grad_norm, cross_entropy  # noqa: E402
from qwen4.config import Qwen4Config  # noqa: E402
from qwen4.model import (  # noqa: E402
    GatedDeltaNet,
    GatedResidual,
    MTPModule,
    NGramEmbedding,
    PLELayer,
    QSAIndexer,
    Qwen4Model,
    QwenSparseAttention,
    SparseMoE,
    gated_delta_rule_recurrent,
)

# ---------------------------------------------------------------------------
# Step 1: Expanded Residual — Official `GatedResidual` (GR Read & GR Write)
# ---------------------------------------------------------------------------


def test_gated_residual_read_and_write_formula_and_bf16() -> None:
    torch.manual_seed(0)
    cfg = Qwen4Config.tiny()
    B, S, K, H = 2, 6, cfg.hc_count, cfg.hidden_size
    gr = GatedResidual(cfg, use_combine=True)

    hyper_in = torch.randn(B, S, K * H)
    mixed, passthrough, inject_w = gr(hyper_in)
    assert mixed.shape == (B, S, H)
    assert passthrough is hyper_in
    assert inject_w.shape == (B, S, K)

    # Exact official formula check
    normed = gr.hc_norm(hyper_in)
    w = F.silu(gr.input_mix_weight_down(normed) / K)
    read_w = torch.sigmoid(gr.input_mix_weight_up(w)).unflatten(-1, (K, H))
    ref_mixed = (read_w * normed.unflatten(-1, (K, H))).mean(dim=-2)
    ref_inject = 2.0 * torch.sigmoid(gr.block_inject_weight(normed) / K)
    torch.testing.assert_close(mixed, ref_mixed, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(inject_w, ref_inject, atol=1e-5, rtol=1e-5)

    # GR Write (`combine`) check + zero-sublayer identity highway
    sub_out = torch.randn(B, S, H)
    combined = GatedResidual.combine(passthrough, sub_out, inject_w)
    ref_combined = hyper_in + (sub_out.unsqueeze(-2) * inject_w.unsqueeze(-1)).flatten(-2)
    torch.testing.assert_close(combined, ref_combined, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        GatedResidual.combine(passthrough, torch.zeros_like(sub_out), inject_w),
        hyper_in,
        atol=0.0,
        rtol=0.0,
    )

    # Zero-initialized block_inject_weight must give 2 * sigmoid(0) == 1.0 (standard residual!)
    with torch.no_grad():
        gr.block_inject_weight.weight.zero_()
    _, _, unit_w = gr(hyper_in)
    torch.testing.assert_close(unit_w, torch.ones(B, S, K), atol=1e-6, rtol=1e-6)

    # Final mixer (`use_combine=False`) returns single [B, S, H] tensor & preserves bf16
    final_gr = GatedResidual(cfg, use_combine=False).to(dtype=torch.bfloat16)
    out_bf16 = final_gr(hyper_in.to(dtype=torch.bfloat16))
    assert isinstance(out_bf16, torch.Tensor)
    assert out_bf16.shape == (B, S, H)
    assert out_bf16.dtype == torch.bfloat16


# ---------------------------------------------------------------------------
# Step 2: Gated DeltaNet (GDN) — Conv1d + Log-Decay + GVA + Delta Rule
# ---------------------------------------------------------------------------


def test_gdn_delta_rule_exact_overwrite_and_forgetting() -> None:
    """Delta Rule must erase-and-replace an existing key's value, unlike naive Linear Attn."""
    D = 4
    scale = math.sqrt(D)  # official rule scales query by 1 / sqrt(D_k)
    k1 = torch.tensor([1.0, 0.0, 0.0, 0.0])
    k2 = torch.tensor([0.0, 1.0, 0.0, 0.0])
    v1 = torch.tensor([3.0, -1.0, 2.0, 5.0])
    v2 = torch.tensor([-4.0, 7.0, 0.5, 1.0])
    v1_new = torch.tensor([9.0, 8.0, -2.0, 0.0])

    # Seq-first layout: [B=1, S=4, H=1, D=4]
    #   t=0: write (k1, v1)              -> query k1 returns v1 / sqrt(D)
    #   t=1: write (k2, v2)              -> query k2 returns v2 / sqrt(D)
    #   t=2: overwrite (k1, v1_new)      -> query k1 returns v1_new / sqrt(D) (NOT v1 + v1_new!)
    #   t=3: flush with g = -1e4, beta=0 -> query k1 returns 0
    k = torch.stack([k1, k2, k1, k1])[None, :, None, :]
    q = torch.stack([k1, k2, k1, k1])[None, :, None, :]
    v = torch.stack([v1, v2, v1_new, torch.zeros(D)])[None, :, None, :]
    g = torch.tensor([[[0.0], [0.0], [0.0], [-1e4]]])  # exp(0)=1, exp(-1e4)=0
    beta = torch.tensor([[[1.0], [1.0], [1.0], [0.0]]])

    out, final_state = gated_delta_rule_recurrent(q, k, v, g, beta)
    torch.testing.assert_close(out[0, 0, 0] * scale, v1, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out[0, 1, 0] * scale, v2, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out[0, 2, 0] * scale, v1_new, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out[0, 3, 0], torch.zeros(D), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(final_state, torch.zeros(1, 1, D, D), atol=1e-6, rtol=1e-6)


def test_gdn_recurrent_matches_explicit_matrix_equation_with_gva() -> None:
    """Verify S_t = exp(g_t) (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T with GVA."""
    torch.manual_seed(3)
    B, S, Hk, Hv, Dk, Dv = 2, 8, 2, 4, 6, 8  # Hv = 2 * Hk (Grouped Value Attention)
    q = torch.randn(B, S, Hk, Dk)
    k = torch.randn(B, S, Hk, Dk)
    v = torch.randn(B, S, Hv, Dv)
    g = -F.softplus(torch.randn(B, S, Hv))
    beta = torch.sigmoid(torch.randn(B, S, Hv))

    out, final_state = gated_delta_rule_recurrent(q, k, v, g, beta)
    assert out.shape == (B, S, Hv, Dv)
    assert final_state.shape == (B, Hv, Dk, Dv)

    # Explicit matrix equation reference (state shape [B, Hv, Dk, Dv])
    q_rep = F.normalize(q.repeat_interleave(Hv // Hk, dim=2).float(), p=2, dim=-1, eps=1e-6)
    q_rep = q_rep / math.sqrt(Dk)
    k_rep = F.normalize(k.repeat_interleave(Hv // Hk, dim=2).float(), p=2, dim=-1, eps=1e-6)
    vf = v.float()
    eye = torch.eye(Dk).view(1, 1, Dk, Dk)
    state = torch.zeros(B, Hv, Dk, Dv)
    ref_outs = []
    for t in range(S):
        kt = k_rep[:, t]  # [B, Hv, Dk]
        vt = vf[:, t]  # [B, Hv, Dv]
        qt = q_rep[:, t]  # [B, Hv, Dk]
        dt = g[:, t].exp()[..., None, None]
        bt = beta[:, t][..., None, None]
        kkT = kt.unsqueeze(-1) * kt.unsqueeze(-2)  # [B, Hv, Dk, Dk]
        kvT = kt.unsqueeze(-1) * vt.unsqueeze(-2)  # [B, Hv, Dk, Dv]
        state = dt * torch.matmul(eye - bt * kkT, state) + bt * kvT
        ref_outs.append(torch.matmul(qt.unsqueeze(-2), state).squeeze(-2))
    ref_out = torch.stack(ref_outs, dim=1)

    torch.testing.assert_close(out, ref_out, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(final_state, state, atol=1e-5, rtol=1e-5)


def test_gdn_layer_streaming_decode_matches_prefill_and_is_causal() -> None:
    """Full prefill must match prefill + 1-token streaming decode (conv_state + recurrent_state)."""
    torch.manual_seed(4)
    cfg = Qwen4Config.tiny()
    gdn = GatedDeltaNet(cfg)

    B, S = 2, 12
    x = torch.randn(B, S, cfg.hidden_size)
    y_full, conv_full, rec_full = gdn(x)
    assert y_full.shape == x.shape
    assert conv_full.shape == (B, gdn.conv_dim, cfg.linear_conv_kernel_dim - 1)
    assert rec_full.shape == (
        B,
        cfg.linear_num_value_heads,
        cfg.linear_key_head_dim,
        cfg.linear_value_head_dim,
    )

    # Split into prefill [0..6] + 1-token-at-a-time streaming decode [7..11]
    y_pre, conv_st, rec_st = gdn(x[:, :7, :])
    step_outs = [y_pre]
    for t in range(7, S):
        y_t, conv_st, rec_st = gdn(x[:, t : t + 1, :], conv_state=conv_st, recurrent_state=rec_st)
        step_outs.append(y_t)
    y_stream = torch.cat(step_outs, dim=1)

    torch.testing.assert_close(y_stream, y_full, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(conv_st, conv_full, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(rec_st, rec_full, atol=1e-5, rtol=1e-5)

    # Strict causality: perturbing future tokens [7..11] leaves [0..6] identical
    x_pert = x.clone()
    x_pert[:, 7:, :] += 10.0
    y_pert, _, _ = gdn(x_pert)
    torch.testing.assert_close(y_pert[:, :7, :], y_full[:, :7, :], atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# Step 3: Qwen Sparse Attention — Official `QSAIndexer` + Gated Attention
# ---------------------------------------------------------------------------


def test_qsa_indexer_budget_tail_and_causality() -> None:
    torch.manual_seed(5)
    cfg = Qwen4Config.tiny()
    cfg.indexer_compress_ratio = 4
    cfg.indexer_budget = 8  # 2 complete blocks (8 tokens) + up to 3 tail tokens = max 11 tokens
    indexer = QSAIndexer(cfg)

    B, S = 2, 19  # 4 complete blocks (0..15) + 3 tail tokens (16..18)
    x = torch.randn(B, S, cfg.hidden_size)
    mask = indexer(x)

    assert mask.shape == (B, S, S)
    assert mask.dtype == torch.bool

    # 1. Strict causality: never attend to future positions
    future = torch.triu(torch.ones(S, S, dtype=torch.bool), diagonal=1)
    assert not mask[:, future].any()

    # 2. Unfinished tail tokens for every query i must ALWAYS be included
    G = cfg.indexer_compress_ratio
    for i in range(S):
        tail_start = ((i + 1) // G) * G
        if tail_start <= i:
            assert mask[:, i, tail_start : i + 1].all()
        # Complete-block count + tail count <= budget + (G - 1)
        assert (mask[:, i].sum(dim=-1) <= cfg.indexer_budget + (G - 1)).all()
        # Queries with >= 1 token must always attend to at least 1 position (no all-False softmax!)
        assert (mask[:, i].sum(dim=-1) >= 1).all()

    # 3. Causality of indexer itself: mutating tokens [10..] does not change mask for queries [:10]
    x2 = x.clone()
    x2[:, 10:, :] += 8.0
    torch.testing.assert_close(indexer(x2)[:, :10, :10], mask[:, :10, :10])


def test_qsa_indexer_retrieves_distant_needle_block() -> None:
    """ReLU micro-block indexer must select a distant high-alignment complete block."""
    torch.manual_seed(6)
    cfg = Qwen4Config.tiny()
    cfg.indexer_n_heads = 2
    cfg.indexer_kv_heads = 1
    cfg.indexer_head_dim = 8
    cfg.indexer_compress_ratio = 4
    cfg.indexer_budget = 4  # Only 1 complete block (+ current tail)
    cfg.rope_theta = 1e12  # Near-identity RoPE so crafted directional needle is exact
    indexer = QSAIndexer(cfg)

    # Set index_qk_proj so q heads read dims [0:8] and k reads dims [8:16] directly
    with torch.no_grad():
        indexer.index_qk_proj.weight.zero_()
        # head 0 & 1 of q read x[..., 0:8]
        indexer.index_qk_proj.weight[0:8, 0:8] = torch.eye(8)
        indexer.index_qk_proj.weight[8:16, 0:8] = torch.eye(8)
        # single k head reads x[..., 8:16]
        indexer.index_qk_proj.weight[16:24, 8:16] = torch.eye(8)

    # 4 complete blocks (0..15) + 2 tail tokens (16, 17)
    x = torch.zeros(1, 18, cfg.hidden_size)
    # All blocks have distractor key along dim 9; block 1 (tokens 4..7) has needle along dim 8
    x[:, :, 9] = 1.0
    x[:, 4:8, 9] = 0.0
    x[:, 4:8, 8] = 5.0
    # Final query (pos 17, tail of block 4) queries along dim 0 (matches dim 8 via proj)
    x[:, 17, 0] = 5.0

    mask = indexer(x)[0, 17]
    assert mask[4:8].all(), "Expected distant needle block (tokens 4..7) to be selected"
    assert mask[16:18].all(), "Expected unfinished tail (tokens 16..17) to be selected"
    assert not mask[0:4].any() and not mask[8:16].any()


def test_qsa_matches_dense_gated_gqa_when_budget_covers_sequence() -> None:
    """When indexer_budget >= S, QSA must equal exact dense causal Gated GQA."""
    torch.manual_seed(7)
    cfg = Qwen4Config.tiny()
    cfg.indexer_budget = 16  # covers entire S=11 sequence
    qsa = QwenSparseAttention(cfg)

    x = torch.randn(2, 11, cfg.hidden_size)
    out = qsa(x)
    assert out.shape == x.shape

    # Exact dense causal Gated GQA reference
    B, S, _ = x.shape
    q_and_gate = qsa.q_proj(x).view(B, S, qsa.num_heads, qsa.head_dim * 2)
    q, gate = torch.chunk(q_and_gate, 2, dim=-1)
    gate = gate.reshape(B, S, qsa.num_heads * qsa.head_dim)
    k = qsa.k_proj(x).view(B, S, qsa.num_kv_heads, qsa.head_dim)
    v = qsa.v_proj(x).view(B, S, qsa.num_kv_heads, qsa.head_dim)

    q = qsa.rotary(qsa.q_norm(q).transpose(1, 2))
    k = qsa.rotary(qsa.k_norm(k).transpose(1, 2))
    v = v.transpose(1, 2)
    if qsa.group_size > 1:
        k = k.repeat_interleave(qsa.group_size, dim=1)
        v = v.repeat_interleave(qsa.group_size, dim=1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(qsa.head_dim)
    causal = torch.triu(torch.ones(S, S, dtype=torch.bool), diagonal=1)
    probs = F.softmax(scores.masked_fill(causal, float("-inf")).float(), dim=-1).to(v.dtype)
    attn_out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(B, S, -1)
    ref = qsa.o_proj(attn_out * torch.sigmoid(gate))

    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)

    # Strict causality
    x2 = x.clone()
    x2[:, 6:, :] += 5.0
    torch.testing.assert_close(qsa(x2)[:, :6, :], out[:, :6, :], atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# Step 4: N-gram Embedding & PLE Layer (Layer 2 only)
# ---------------------------------------------------------------------------


def test_ple_ngram_embedding_xor_hash_shift_invariance_and_eos_reset() -> None:
    torch.manual_seed(8)
    cfg = Qwen4Config.tiny()
    ng = NGramEmbedding(cfg)

    # Identical 3-token phrase (7, 8, 9) at different positions must yield identical vectors
    s1 = torch.tensor([[1, 2, 7, 8, 9, 3, 4]])  # ends at pos 4
    s2 = torch.tensor([[5, 6, 11, 12, 7, 8, 9]])  # ends at pos 6
    out1 = ng(s1)
    out2 = ng(s2)
    assert out1.shape == (1, 7, cfg.ple_embed_dim)
    torch.testing.assert_close(out1[0, 4], out2[0, 6], atol=1e-6, rtol=1e-6)

    # EOS token resets n-gram history: token 9 right after EOS matches token 9 at start of seq
    eos = cfg.eos_token_id
    s_start = torch.tensor([[9, 10, 11]])
    s_after_eos = torch.tensor([[5, 6, eos, 9, 10, 11]])
    torch.testing.assert_close(ng(s_start)[0, 0], ng(s_after_eos)[0, 3], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(ng(s_start)[0, 1], ng(s_after_eos)[0, 4], atol=1e-6, rtol=1e-6)

    # Strict causality
    s1_pert = s1.clone()
    s1_pert[:, 5:] = 99
    torch.testing.assert_close(ng(s1_pert)[:, :5, :], out1[:, :5, :], atol=1e-6, rtol=1e-6)


def test_ple_layer_context_aware_gating_and_causality() -> None:
    """PLELayer must gate static n-gram values by current residual streams + dilated causal conv."""
    torch.manual_seed(9)
    cfg = Qwen4Config.tiny()
    ple = PLELayer(cfg)

    B, S = 2, 10
    K, H = cfg.hc_count, cfg.hidden_size
    hidden = torch.randn(B, S, K * H)
    ids = torch.randint(1, cfg.vocab_size, (B, S))

    out = ple(hidden, ids)
    assert out.shape == (B, S, K * H)

    # Exact formula check
    emb = ple.ple_embedding(ids)
    key_normed = ple.norm_key(ple.key_proj(emb)).unflatten(-1, (K, H))
    value = ple.value_proj(emb)
    query_normed = ple.norm_query(hidden).unflatten(-1, (K, H))
    gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(H)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gv = (torch.sigmoid(gate) * value.unsqueeze(-2)).flatten(-2)
    pad_len = (ple.conv1d.kernel_size[0] - 1) * ple.conv1d.dilation[0]
    conv_in = F.pad(ple.norm_conv(gv).transpose(1, 2), (pad_len, 0))
    ref = gv + F.silu(ple.conv1d(conv_in)).transpose(1, 2)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)

    # Context-awareness: SAME input_ids with DIFFERENT hidden_states produces DIFFERENT output
    out_diff_ctx = ple(hidden * -1.0 + 3.0, ids)
    assert not torch.allclose(out, out_diff_ctx, atol=1e-3)

    # Strict causality (for both hidden_states and input_ids)
    hidden2, ids2 = hidden.clone(), ids.clone()
    hidden2[:, 6:, :] += 5.0
    ids2[:, 6:] = 1
    torch.testing.assert_close(ple(hidden2, ids2)[:, :6, :], out[:, :6, :], atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# Step 5: Sparse MoE (Top-K Routed + Gated Shared Expert)
# ---------------------------------------------------------------------------


def test_moe_matches_bruteforce_and_is_truly_sparse() -> None:
    torch.manual_seed(10)
    cfg = Qwen4Config.tiny()
    moe = SparseMoE(cfg)

    x = torch.randn(2, 5, cfg.hidden_size)
    out = moe(x)
    assert out.shape == x.shape

    B, S, H = x.shape
    x_flat = x.view(-1, H)
    probs = F.softmax(moe.router(x_flat).float(), dim=-1)
    top_w, top_idx = torch.topk(probs, moe.top_k, dim=-1)
    top_w = top_w / top_w.sum(dim=-1, keepdim=True)

    ref_flat = torch.zeros_like(x_flat)
    for t in range(x_flat.size(0)):
        for k_i in range(moe.top_k):
            e = top_idx[t, k_i].item()
            ref_flat[t] += top_w[t, k_i] * moe.experts[e](x_flat[t : t + 1]).squeeze(0)
        ref_flat[t] += (
            torch.sigmoid(moe.shared_expert_gate(x_flat[t : t + 1]))
            * moe.shared_expert(x_flat[t : t + 1])
        ).squeeze(0)
    torch.testing.assert_close(out, ref_flat.view(B, S, H), atol=1e-5, rtol=1e-5)

    # Zeroing all unselected experts for token (0, 0) must not change its output
    selected_0 = set(top_idx[0].tolist())
    with torch.no_grad():
        for e in range(moe.num_experts):
            if e not in selected_0:
                for p in moe.experts[e].parameters():
                    p.zero_()
    torch.testing.assert_close(moe(x)[0, 0], out[0, 0], atol=1e-5, rtol=1e-5)


def test_moe_gradients_flow_to_router_routed_and_shared() -> None:
    torch.manual_seed(11)
    cfg = Qwen4Config.tiny()
    moe = SparseMoE(cfg)

    x = torch.randn(2, 6, cfg.hidden_size, requires_grad=True)
    loss = moe(x).square().mean()
    loss.backward()

    assert x.grad is not None and x.grad.abs().sum() > 0
    assert moe.router.weight.grad is not None and moe.router.weight.grad.abs().sum() > 0
    assert moe.shared_expert_gate.weight.grad is not None
    assert moe.shared_expert.down_proj.weight.grad is not None
    assert any(e.down_proj.weight.grad is not None for e in moe.experts)


# ---------------------------------------------------------------------------
# Step 6: Multi-Token Prediction (MTP) Module
# ---------------------------------------------------------------------------


def test_mtp_module_causality_and_shared_head() -> None:
    torch.manual_seed(12)
    cfg = Qwen4Config.tiny()
    mtp = MTPModule(cfg)
    lm_head = torch.nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    h = torch.randn(2, 10, cfg.hidden_size)
    next_emb = torch.randn(2, 10, cfg.hidden_size)
    logits = mtp(h, next_emb, lm_head)
    assert logits.shape == (2, 10, cfg.vocab_size)

    h2, emb2 = h.clone(), next_emb.clone()
    h2[:, 6:, :] += 5.0
    emb2[:, 6:, :] -= 5.0
    torch.testing.assert_close(
        mtp(h2, emb2, lm_head)[:, :6, :], logits[:, :6, :], atol=1e-5, rtol=1e-5
    )


# ---------------------------------------------------------------------------
# Step 7: Full Qwen4Model (3:1 Hybrid + Layer-2 PLE + Final GR Read + MTP)
# ---------------------------------------------------------------------------


def test_qwen4_model_layer_schedule_and_layer2_ple_injection() -> None:
    torch.manual_seed(13)
    cfg = Qwen4Config.tiny()
    model = Qwen4Model(cfg)

    # Official 3:1 Hybrid Block schedule: 3x linear_attention (GDN) + 1x full_attention (QSA)
    assert [layer.layer_type for layer in model.layers] == [
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    ]
    assert [layer.ple is not None for layer in model.layers] == [False, True, False, False]
    assert model.lm_head.weight is model.embed_tokens.weight

    ids = torch.randint(1, cfg.vocab_size, (2, 10))
    captured: dict[str, torch.Tensor] = {}

    def capture(name: str):
        def _hook(_mod, _inp, out):
            captured[name] = out.detach().clone()

        return _hook

    h0 = model.layers[0].register_forward_hook(capture("l0"))
    h1 = model.layers[1].register_forward_hook(capture("l1"))
    try:
        out_a = model(ids)
        l0_a, l1_a = captured["l0"], captured["l1"]

        with torch.no_grad():
            assert model.layers[1].ple is not None
            model.layers[1].ple.ple_embedding.ngram_embedding.weight.add_(10.0)
        out_b = model(ids)
        l0_b, l1_b = captured["l0"], captured["l1"]
    finally:
        h0.remove()
        h1.remove()

    # Layer 1 (idx 0) must be completely unaffected by Layer 2 PLE weights
    torch.testing.assert_close(l0_a, l0_b, atol=0.0, rtol=0.0)
    assert not torch.allclose(l1_a, l1_b, atol=1e-3)
    assert not torch.allclose(out_a, out_b, atol=1e-3)


def test_qwen4_model_forward_causality_and_mtp_output() -> None:
    torch.manual_seed(14)
    cfg = Qwen4Config.tiny()
    model = Qwen4Model(cfg)

    seq = torch.randint(1, cfg.vocab_size, (2, 12))
    x, next_x = seq[:, :-1], seq[:, 1:]

    logits = model(x)
    assert isinstance(logits, torch.Tensor)
    assert logits.shape == (2, 11, cfg.vocab_size)

    logits2, mtp_logits = model(x, next_input_ids=next_x)
    torch.testing.assert_close(logits2, logits, atol=1e-6, rtol=1e-6)
    assert mtp_logits.shape == (2, 11, cfg.vocab_size)

    # Full-model strict causality
    x_pert = x.clone()
    x_pert[:, 6:] = (x_pert[:, 6:] % (cfg.vocab_size - 1)) + 1
    x_pert[:, 6:] = torch.where(x_pert[:, 6:] == x[:, 6:], 1, x_pert[:, 6:])
    torch.testing.assert_close(model(x_pert)[:, :6, :], logits[:, :6, :], atol=1e-5, rtol=1e-5)


def test_qwen4_model_tiny_overfit_single_batch() -> None:
    """End-to-end training sanity check (main next-token loss + MTP loss)."""
    torch.manual_seed(15)
    cfg = Qwen4Config.tiny()
    model = Qwen4Model(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=0.0)

    seq = torch.randint(1, cfg.vocab_size, (3, 14))
    x = seq[:, :-2]
    y_next = seq[:, 1:-1]
    y_mtp = seq[:, 2:]

    def step_loss() -> torch.Tensor:
        logits, mtp_logits = model(x, next_input_ids=y_next)
        return cross_entropy(logits, y_next) + 0.3 * cross_entropy(mtp_logits, y_mtp)

    init_loss = step_loss().item()
    for _ in range(30):
        opt.zero_grad()
        loss = step_loss()
        loss.backward()
        clip_grad_norm(model.parameters(), max_norm=1.0)
        opt.step()

    final_loss = step_loss().item()
    assert final_loss < init_loss * 0.5, (
        f"Expected loss drop >50%, got {init_loss:.3f} -> {final_loss:.3f}"
    )
