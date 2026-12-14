"""CS336-style acceptance test suite for Chapter 01 (`qwen3`).

Run incrementally as you implement each component:
    pytest tests/test_qwen3.py -k rmsnorm
    pytest tests/test_qwen3.py -k rope
    pytest tests/test_qwen3.py -k attention
    pytest tests/test_qwen3.py -k ops
    pytest tests/test_qwen3.py -k adamw
    pytest tests/test_qwen3.py
"""

from __future__ import annotations

import math
import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F

from qwen3.config import Qwen3Config
from qwen3.data import MemmapDataset
from qwen3.model import (
    GQAAttention,
    Qwen3Model,
    RMSNorm,
    RotaryEmbedding,
    SwiGLU,
)
from qwen3.ops import clip_grad_norm, cosine_lr_schedule, cross_entropy
from qwen3.optim import AdamW


def _tiny_cfg() -> Qwen3Config:
    return Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        tie_word_embeddings=True,
    )


def test_rmsnorm_numerical_parity_and_bf16() -> None:
    torch.manual_seed(0)
    norm = RMSNorm(dim=32, eps=1e-6)
    norm.weight.data.uniform_(0.5, 1.5)

    x = torch.randn(2, 5, 32, dtype=torch.bfloat16) * 10.0
    out = norm(x)

    assert out.shape == x.shape
    assert out.dtype == x.dtype

    x_f32 = x.float()
    ref = (
        x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    ) * norm.weight.float()
    assert torch.allclose(out.float(), ref.to(x.dtype).float(), atol=1e-2, rtol=1e-2)


def test_rope_norm_preservation_and_relative_dot_product() -> None:
    torch.manual_seed(1)
    B, H, S, D = 2, 4, 16, 32
    rotary = RotaryEmbedding(D, max_position_embeddings=S, theta=10_000.0)
    q = torch.randn(B, H, S, D)

    q_rot = rotary(q)

    # Rotation preserves vector L2 norm
    assert torch.allclose(q_rot.norm(dim=-1), q.norm(dim=-1), atol=1e-5)

    # Relative position invariance: <R(p+d)q, R(p)k> depends only on offset d
    q_single = torch.randn(1, 1, 1, D).expand(1, 1, S, D)
    k_single = torch.randn(1, 1, 1, D).expand(1, 1, S, D)
    qr = rotary(q_single)[0, 0]
    kr = rotary(k_single)[0, 0]
    dot_2_5 = (qr[5] * kr[2]).sum()
    dot_7_10 = (qr[10] * kr[7]).sum()
    assert torch.allclose(dot_2_5, dot_7_10, atol=1e-4)


def test_rope_pairs_qwen3_halves_at_per_sample_positions() -> None:
    rotary = RotaryEmbedding(4, max_position_embeddings=8, theta=100.0)
    positions = torch.tensor([[0, 7], [3, 1]])
    x = torch.tensor([1.0, 2.0, 3.0, 4.0]).expand(2, 3, 2, 4)
    p = positions.float()
    # Dimensions (0, 2) rotate by p and dimensions (1, 3) by p / 10.
    expected = torch.stack(
        (
            p.cos() - 3 * p.sin(),
            2 * (p / 10).cos() - 4 * (p / 10).sin(),
            3 * p.cos() + p.sin(),
            4 * (p / 10).cos() + 2 * (p / 10).sin(),
        ),
        dim=-1,
    )
    torch.testing.assert_close(rotary(x, positions), expected[:, None].expand_as(x))
    assert not rotary.state_dict()
    with pytest.raises(ValueError, match="max_position_embeddings"):
        rotary(torch.empty(1, 1, 9, 4))


def test_gqa_attention_is_strictly_causal() -> None:
    torch.manual_seed(2)
    cfg = _tiny_cfg()
    attn = GQAAttention(cfg)

    x1 = torch.randn(2, 12, cfg.hidden_size)
    x2 = x1.clone()
    x2[:, 7:, :] += 5.0  # Perturb future tokens [7..11]

    y1 = attn(x1)
    y2 = attn(x2)

    assert y1.shape == x1.shape
    # Past outputs [0..6] must be completely unaffected by future tokens [7..11]
    assert torch.allclose(y1[:, :7, :], y2[:, :7, :], atol=1e-5)
    assert not torch.allclose(y1[:, 7:, :], y2[:, 7:, :], atol=1e-3)


def test_swiglu_matches_formula() -> None:
    torch.manual_seed(3)
    cfg = _tiny_cfg()
    mlp = SwiGLU(cfg)
    x = torch.randn(2, 8, cfg.hidden_size)
    out = mlp(x)
    ref = mlp.down_proj(F.silu(mlp.gate_proj(x)) * mlp.up_proj(x))
    assert torch.allclose(out, ref, atol=1e-5)


def test_qwen3_model_forward_and_generate() -> None:
    torch.manual_seed(4)
    cfg = _tiny_cfg()
    model = Qwen3Model(cfg)
    assert model.lm_head.weight is model.embed_tokens.weight

    idx = torch.randint(0, cfg.vocab_size, (2, 10))
    logits = model(idx)
    assert logits.shape == (2, 10, cfg.vocab_size)

    gen = model.generate(idx[0, :4], max_new_tokens=5, temperature=0.0)
    assert gen.shape == (1, 5)
    assert gen[0, 0] == logits[0, 3].argmax()


def test_generate_stops_before_eos_for_single_prompt() -> None:
    model = Qwen3Model(_tiny_cfg())
    prompt = torch.tensor([[1, 2, 3]])
    eos = model(prompt)[0, -1].argmax().item()
    for ids in (prompt, prompt[0]):
        assert model.generate(ids, 3, eos_token_id=eos).shape == (1, 0)
    for stop_id in (None, eos):
        with pytest.raises(ValueError, match="single prompt"):
            model.generate(prompt.expand(2, -1), 3, eos_token_id=stop_id)


def test_dataset_single_valid_start(tmp_path) -> None:
    path = tmp_path / "tokens.bin"
    np.arange(5, dtype=np.uint32).tofile(path)
    dataset = MemmapDataset(path)
    x, y = dataset.get_batch(batch_size=1, seq_len=4)
    assert x.tolist() == [[0, 1, 2, 3]]
    assert y.tolist() == [[1, 2, 3, 4]]
    with pytest.raises(ValueError, match="too short"):
        dataset.get_batch(batch_size=1, seq_len=5)


def test_trainer_validation_interval_and_training_reproducibility(tmp_path, monkeypatch, capsys):
    import sys
    from qwen3.train import main

    train_path, valid_path = tmp_path / "train.bin", tmp_path / "valid.bin"
    ids = np.arange(128, dtype=np.uint32)
    ids.tofile(train_path)
    ids[::-1].tofile(valid_path)
    monkeypatch.setattr(Qwen3Config, "qwen3_0_6b", staticmethod(_tiny_cfg))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    args = [
        "train",
        "--data",
        str(train_path),
        "--steps",
        "3",
        "--seq-len",
        "8",
        "--batch-size",
        "2",
        "--grad-accum",
        "1",
        "--warmup-steps",
        "0",
    ]
    states = []
    for label, extra in (
        ("baseline", []),
        (
            "validated",
            [
                "--val-data",
                str(valid_path),
                "--eval-interval",
                "2",
                "--eval-batches",
                "2",
            ],
        ),
    ):
        checkpoint = tmp_path / f"{label}.pt"
        monkeypatch.setattr(sys, "argv", args + ["--save-path", str(checkpoint)] + extra)
        np.random.seed(123)
        torch.manual_seed(123)
        main()
        states.append(torch.load(checkpoint, weights_only=True)["model"])
    val_lines = [line for line in capsys.readouterr().out.splitlines() if "val_loss=" in line]
    assert [int(line.split("|")[0].split("=")[1]) for line in val_lines] == [0, 2, 3]
    assert all(math.isfinite(float(line.split("val_loss=")[1])) for line in val_lines)
    for key in states[0]:
        torch.testing.assert_close(states[0][key], states[1][key], rtol=0, atol=0)


def test_adamw_closure_computes_gradients() -> None:
    weight = torch.nn.Parameter(torch.tensor(2.0))
    optimizer = AdamW([weight], weight_decay=0.0)

    def closure():
        optimizer.zero_grad()
        loss = weight.square()
        loss.backward()
        return loss

    loss = optimizer.step(closure)
    assert loss.item() == 4.0
    assert weight.grad.item() == 4.0
    assert weight.item() < 2.0


def test_ops_cross_entropy_overflow_safe() -> None:
    torch.manual_seed(5)
    logits = torch.randn(3, 7, 128) * 10.0 + 1e4  # Extreme shift to test max-subtraction
    targets = torch.randint(0, 128, (3, 7))

    got = cross_entropy(logits, targets)
    ref = F.cross_entropy(logits.view(-1, 128), targets.view(-1))
    assert torch.isfinite(got)
    assert torch.allclose(got, ref, atol=1e-5)


def test_ops_clip_grad_norm_matches_pytorch() -> None:
    torch.manual_seed(6)
    p1 = torch.nn.Parameter(torch.randn(10, 10))
    p2 = torch.nn.Parameter(torch.randn(5))
    p1.grad = torch.randn_like(p1) * 3.0
    p2.grad = torch.randn_like(p2) * 3.0

    q1 = torch.nn.Parameter(p1.detach().clone())
    q2 = torch.nn.Parameter(p2.detach().clone())
    q1.grad = p1.grad.clone()
    q2.grad = p2.grad.clone()

    got_norm = clip_grad_norm([p1, p2], max_norm=1.0)
    ref_norm = torch.nn.utils.clip_grad_norm_([q1, q2], max_norm=1.0).item()

    assert math.isclose(got_norm, ref_norm, rel_tol=1e-4)
    assert torch.allclose(p1.grad, q1.grad, atol=1e-5)
    assert torch.allclose(p2.grad, q2.grad, atol=1e-5)


def test_ops_cosine_lr_schedule() -> None:
    assert math.isclose(cosine_lr_schedule(0, 1e-3, 1e-4, 10, 100), 0.0, abs_tol=1e-9)
    assert math.isclose(cosine_lr_schedule(5, 1e-3, 1e-4, 10, 100), 5e-4, rel_tol=1e-6)
    assert math.isclose(cosine_lr_schedule(10, 1e-3, 1e-4, 10, 100), 1e-3, rel_tol=1e-6)
    assert math.isclose(cosine_lr_schedule(55, 1e-3, 1e-4, 10, 100), 5.5e-4, rel_tol=1e-6)
    assert math.isclose(cosine_lr_schedule(100, 1e-3, 1e-4, 10, 100), 1e-4, rel_tol=1e-6)
    assert math.isclose(cosine_lr_schedule(150, 1e-3, 1e-4, 10, 100), 1e-4, rel_tol=1e-6)


def test_adamw_matches_torch_adamw_over_5_steps() -> None:
    torch.manual_seed(7)
    w_got = torch.nn.Parameter(torch.randn(16, 16))
    w_ref = torch.nn.Parameter(w_got.detach().clone())

    opt_got = AdamW([w_got], lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    opt_ref = torch.optim.AdamW([w_ref], lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)

    for _ in range(5):
        g = torch.randn_like(w_got)
        w_got.grad = g.clone()
        w_ref.grad = g.clone()
        opt_got.step()
        opt_ref.step()

    assert torch.allclose(w_got, w_ref, atol=1e-5, rtol=1e-5)


def test_end_to_end_tiny_overfit_single_batch() -> None:
    torch.manual_seed(8)
    cfg = _tiny_cfg()
    model = Qwen3Model(cfg)
    opt = AdamW(model.parameters(), lr=5e-3, weight_decay=0.0)

    seq = torch.randint(0, cfg.vocab_size, (4, 17))
    x, y = seq[:, :-1], seq[:, 1:]

    init_loss = cross_entropy(model(x), y).item()
    for _ in range(25):
        opt.zero_grad()
        loss = cross_entropy(model(x), y)
        loss.backward()
        clip_grad_norm(model.parameters(), max_norm=1.0)
        opt.step()

    final_loss = cross_entropy(model(x), y).item()
    assert final_loss < init_loss * 0.5, (
        f"Expected loss drop, got {init_loss:.3f} -> {final_loss:.3f}"
    )


def test_rope_survives_bf16_cast() -> None:
    S, D = 2048, 128
    rot_fp32 = RotaryEmbedding(D, max_position_embeddings=S, theta=1_000_000.0)
    rot_bf16 = RotaryEmbedding(D, max_position_embeddings=S, theta=1_000_000.0).to(
        dtype=torch.bfloat16
    )

    x = torch.randn(1, 1, S, D, dtype=torch.bfloat16)
    y_ref = rot_fp32(x)
    y_bf16 = rot_bf16(x)
    torch.testing.assert_close(y_bf16, y_ref, rtol=0.0, atol=0.0)

    # Repeated dtype conversions preserve the precomputed FP32 tables.
    rot_bf16.to(dtype=torch.bfloat16)
    y_bf16_after = rot_bf16(x)
    torch.testing.assert_close(y_bf16_after, y_ref, rtol=0.0, atol=0.0)


def test_qwen3_init_loss_near_log_vocab() -> None:
    torch.manual_seed(9)
    cfg = Qwen3Config(
        vocab_size=1024,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        tie_word_embeddings=True,
    )
    model = Qwen3Model(cfg)
    seq = torch.randint(0, cfg.vocab_size, (2, 33))
    loss = cross_entropy(model(seq[:, :-1]), seq[:, 1:]).item()
    expected = math.log(cfg.vocab_size)
    assert abs(loss - expected) < 0.5, f"Expected init loss ~{expected:.2f}, got {loss:.2f}"


def test_adamw_small_grad_eps_matches_torch() -> None:
    w_got = torch.nn.Parameter(torch.zeros(4))
    w_ref = torch.nn.Parameter(torch.zeros(4))
    opt_got = AdamW([w_got], lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
    opt_ref = torch.optim.AdamW([w_ref], lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)

    w_got.grad = torch.full((4,), 1e-8)
    w_ref.grad = torch.full((4,), 1e-8)
    opt_got.step()
    opt_ref.step()
    torch.testing.assert_close(w_got, w_ref, rtol=1e-6, atol=1e-7)
