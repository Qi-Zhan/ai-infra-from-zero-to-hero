"""Multi-process CPU (gloo) tests for mini_megatron.tensor_parallel."""

from __future__ import annotations

import math
import os
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

from mini_megatron.parallel_state import destroy_parallel, init_parallel
from mini_megatron.tensor_parallel import (
    ColumnParallelLinear,
    RowParallelLinear,
    mark_tp_grad_sync,
    sync_replicated_tp_grads,
)
from qwen3.config import Qwen3Config
from qwen3.model import GQAAttention, RMSNorm, RotaryEmbedding, SwiGLU


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _worker_tp_linear_pair(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        ps = init_parallel(dp_size=1, pp_size=1, cp_size=1, tp_size=world_size)
        tp_rank, tp_size = ps.tp.rank, ps.tp.size

        torch.manual_seed(11)
        in_dim, hidden_dim, out_dim = 16, 32, 12
        ref_fc1 = nn.Linear(in_dim, hidden_dim, bias=True)
        ref_fc2 = nn.Linear(hidden_dim, out_dim, bias=True)

        tp_fc1 = ColumnParallelLinear(in_dim, hidden_dim, bias=True)
        tp_fc2 = RowParallelLinear(hidden_dim, out_dim, bias=True)
        with torch.no_grad():
            tp_fc1.weight.copy_(ref_fc1.weight.chunk(tp_size, dim=0)[tp_rank])
            tp_fc1.bias.copy_(ref_fc1.bias.chunk(tp_size, dim=0)[tp_rank])
            tp_fc2.weight.copy_(ref_fc2.weight.chunk(tp_size, dim=1)[tp_rank])
            tp_fc2.bias.copy_(ref_fc2.bias)

        x_ref = torch.randn(2, 5, in_dim, requires_grad=True)
        x_tp = x_ref.detach().clone().requires_grad_(True)
        dy = torch.randn(2, 5, out_dim)

        y_ref = ref_fc2(F.gelu(ref_fc1(x_ref)))
        y_tp = tp_fc2(F.gelu(tp_fc1(x_tp)))
        torch.testing.assert_close(y_tp, y_ref, atol=1e-5, rtol=1e-5)

        (y_ref * dy).sum().backward()
        (y_tp * dy).sum().backward()

        torch.testing.assert_close(x_tp.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            tp_fc1.weight.grad,
            ref_fc1.weight.grad.chunk(tp_size, dim=0)[tp_rank],
            atol=1e-5,
            rtol=1e-5,
        )
        torch.testing.assert_close(
            tp_fc1.bias.grad, ref_fc1.bias.grad.chunk(tp_size, dim=0)[tp_rank], atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(
            tp_fc2.weight.grad,
            ref_fc2.weight.grad.chunk(tp_size, dim=1)[tp_rank],
            atol=1e-5,
            rtol=1e-5,
        )
        torch.testing.assert_close(tp_fc2.bias.grad, ref_fc2.bias.grad, atol=1e-5, rtol=1e-5)
    finally:
        destroy_parallel()
        dist.destroy_process_group()


def test_tp_column_row_linear_parity() -> None:
    port = _find_free_port()
    mp.spawn(_worker_tp_linear_pair, args=(2, port), nprocs=2, join=True)


def _worker_tp_qwen3_blocks(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        ps = init_parallel(dp_size=1, pp_size=1, cp_size=1, tp_size=world_size)
        tp_rank, tp_size = ps.tp.rank, ps.tp.size

        cfg = Qwen3Config(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=64,
            tie_word_embeddings=True,
        )

        # 1. SwiGLU parity
        torch.manual_seed(22)
        ref_mlp = SwiGLU(cfg)
        tp_gate = ColumnParallelLinear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        tp_up = ColumnParallelLinear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        tp_down = RowParallelLinear(cfg.intermediate_size, cfg.hidden_size, bias=False)
        with torch.no_grad():
            tp_gate.weight.copy_(ref_mlp.gate_proj.weight.chunk(tp_size, dim=0)[tp_rank])
            tp_up.weight.copy_(ref_mlp.up_proj.weight.chunk(tp_size, dim=0)[tp_rank])
            tp_down.weight.copy_(ref_mlp.down_proj.weight.chunk(tp_size, dim=1)[tp_rank])

        x_ref = torch.randn(2, 8, cfg.hidden_size, requires_grad=True)
        x_tp = x_ref.detach().clone().requires_grad_(True)
        dy = torch.randn(2, 8, cfg.hidden_size)

        y_ref = ref_mlp(x_ref)
        y_tp = tp_down(F.silu(tp_gate(x_tp)) * tp_up(x_tp))
        torch.testing.assert_close(y_tp, y_ref, atol=1e-5, rtol=1e-5)

        (y_ref * dy).sum().backward()
        (y_tp * dy).sum().backward()
        torch.testing.assert_close(x_tp.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            tp_gate.weight.grad,
            ref_mlp.gate_proj.weight.grad.chunk(tp_size, dim=0)[tp_rank],
            atol=1e-5,
            rtol=1e-5,
        )
        torch.testing.assert_close(
            tp_down.weight.grad,
            ref_mlp.down_proj.weight.grad.chunk(tp_size, dim=1)[tp_rank],
            atol=1e-5,
            rtol=1e-5,
        )

        # 2. GQAAttention parity (heads split across TP ranks)
        torch.manual_seed(33)
        rotary = RotaryEmbedding(cfg.head_dim, max_position_embeddings=cfg.max_position_embeddings)
        ref_attn = GQAAttention(cfg, rotary=rotary)

        q_proj = ColumnParallelLinear(cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim)
        k_proj = ColumnParallelLinear(cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim)
        v_proj = ColumnParallelLinear(cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim)
        o_proj = RowParallelLinear(cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size)
        q_norm = RMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)
        k_norm = RMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)
        mark_tp_grad_sync(q_norm.weight)
        mark_tp_grad_sync(k_norm.weight)
        with torch.no_grad():
            q_proj.weight.copy_(ref_attn.q_proj.weight.chunk(tp_size, dim=0)[tp_rank])
            k_proj.weight.copy_(ref_attn.k_proj.weight.chunk(tp_size, dim=0)[tp_rank])
            v_proj.weight.copy_(ref_attn.v_proj.weight.chunk(tp_size, dim=0)[tp_rank])
            o_proj.weight.copy_(ref_attn.o_proj.weight.chunk(tp_size, dim=1)[tp_rank])
            q_norm.weight.copy_(ref_attn.q_norm.weight)
            k_norm.weight.copy_(ref_attn.k_norm.weight)

        ax_ref = torch.randn(2, 8, cfg.hidden_size, requires_grad=True)
        ax_tp = ax_ref.detach().clone().requires_grad_(True)
        ady = torch.randn(2, 8, cfg.hidden_size)

        ay_ref = ref_attn(ax_ref)

        bsz, seq_len, _ = ax_tp.shape
        n_q_local = cfg.num_attention_heads // tp_size
        n_kv_local = cfg.num_key_value_heads // tp_size
        q = rotary(
            q_norm(q_proj(ax_tp).view(bsz, seq_len, n_q_local, cfg.head_dim)).transpose(1, 2)
        )
        k = rotary(
            k_norm(k_proj(ax_tp).view(bsz, seq_len, n_kv_local, cfg.head_dim)).transpose(1, 2)
        )
        v = v_proj(ax_tp).view(bsz, seq_len, n_kv_local, cfg.head_dim).transpose(1, 2)
        if cfg.gqa_group_size > 1:
            k = k.repeat_interleave(cfg.gqa_group_size, dim=1)
            v = v.repeat_interleave(cfg.gqa_group_size, dim=1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(cfg.head_dim)
        mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)
        probs = F.softmax(scores.masked_fill(mask, float("-inf")).float(), dim=-1).to(v.dtype)
        ay_tp = o_proj(
            torch.matmul(probs, v)
            .transpose(1, 2)
            .contiguous()
            .view(bsz, seq_len, n_q_local * cfg.head_dim)
        )

        torch.testing.assert_close(ay_tp, ay_ref, atol=1e-5, rtol=1e-5)

        (ay_ref * ady).sum().backward()
        (ay_tp * ady).sum().backward()
        sync_replicated_tp_grads(
            [
                *q_proj.parameters(),
                *k_proj.parameters(),
                *v_proj.parameters(),
                *o_proj.parameters(),
                *q_norm.parameters(),
                *k_norm.parameters(),
            ]
        )
        torch.testing.assert_close(ax_tp.grad, ax_ref.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            o_proj.weight.grad,
            ref_attn.o_proj.weight.grad.chunk(tp_size, dim=1)[tp_rank],
            atol=1e-5,
            rtol=1e-5,
        )
        torch.testing.assert_close(
            q_norm.weight.grad, ref_attn.q_norm.weight.grad, atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(
            k_norm.weight.grad, ref_attn.k_norm.weight.grad, atol=1e-5, rtol=1e-5
        )
    finally:
        destroy_parallel()
        dist.destroy_process_group()


def test_tp_qwen3_swiglu_and_gqa_parity() -> None:
    port = _find_free_port()
    mp.spawn(_worker_tp_qwen3_blocks, args=(2, port), nprocs=2, join=True)


def _worker_tp_sp_residual_block(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        ps = init_parallel(dp_size=1, pp_size=1, cp_size=1, tp_size=world_size)
        tp_rank, tp_size = ps.tp.rank, ps.tp.size

        cfg = Qwen3Config(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=64,
            tie_word_embeddings=True,
        )

        torch.manual_seed(44)
        ref_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        ref_mlp = SwiGLU(cfg)
        ref_down_bias = nn.Parameter(torch.randn(cfg.hidden_size))

        sp_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        mark_tp_grad_sync(sp_norm.weight)
        sp_gate = ColumnParallelLinear(
            cfg.hidden_size, cfg.intermediate_size, bias=False, sequence_parallel=True
        )
        sp_up = ColumnParallelLinear(
            cfg.hidden_size, cfg.intermediate_size, bias=False, sequence_parallel=True
        )
        # bias=True tests RowParallelLinear auto-marking self.bias for SP grad sync
        sp_down = RowParallelLinear(
            cfg.intermediate_size, cfg.hidden_size, bias=True, sequence_parallel=True
        )
        with torch.no_grad():
            sp_norm.weight.copy_(ref_norm.weight)
            sp_gate.weight.copy_(ref_mlp.gate_proj.weight.chunk(tp_size, dim=0)[tp_rank])
            sp_up.weight.copy_(ref_mlp.up_proj.weight.chunk(tp_size, dim=0)[tp_rank])
            sp_down.weight.copy_(ref_mlp.down_proj.weight.chunk(tp_size, dim=1)[tp_rank])
            sp_down.bias.copy_(ref_down_bias)

        x_ref = torch.randn(2, 8, cfg.hidden_size, requires_grad=True)
        dy_full = torch.randn(2, 8, cfg.hidden_size)

        # SP rank only holds [B, S // tp, H] for RMSNorm & residual!
        x_sp = x_ref.detach().chunk(tp_size, dim=1)[tp_rank].clone().requires_grad_(True)
        dy_sp = dy_full.chunk(tp_size, dim=1)[tp_rank]

        y_ref = x_ref + ref_mlp(ref_norm(x_ref)) + ref_down_bias
        h_sp = sp_norm(x_sp)
        assert h_sp.shape == (2, 8 // tp_size, cfg.hidden_size)
        y_sp = x_sp + sp_down(F.silu(sp_gate(h_sp)) * sp_up(h_sp))
        assert y_sp.shape == (2, 8 // tp_size, cfg.hidden_size)

        torch.testing.assert_close(y_sp, y_ref.chunk(tp_size, dim=1)[tp_rank], atol=1e-5, rtol=1e-5)

        (y_ref * dy_full).sum().backward()
        (y_sp * dy_sp).sum().backward()
        sync_replicated_tp_grads(
            [
                *sp_norm.parameters(),
                *sp_gate.parameters(),
                *sp_up.parameters(),
                *sp_down.parameters(),
            ]
        )

        torch.testing.assert_close(
            x_sp.grad, x_ref.grad.chunk(tp_size, dim=1)[tp_rank], atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(
            sp_gate.weight.grad,
            ref_mlp.gate_proj.weight.grad.chunk(tp_size, dim=0)[tp_rank],
            atol=1e-5,
            rtol=1e-5,
        )
        torch.testing.assert_close(
            sp_down.weight.grad,
            ref_mlp.down_proj.weight.grad.chunk(tp_size, dim=1)[tp_rank],
            atol=1e-5,
            rtol=1e-5,
        )
        torch.testing.assert_close(sp_norm.weight.grad, ref_norm.weight.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(sp_down.bias.grad, ref_down_bias.grad, atol=1e-5, rtol=1e-5)
    finally:
        destroy_parallel()
        dist.destroy_process_group()


def test_tp_sp_rmsnorm_mlp_residual_parity() -> None:
    port = _find_free_port()
    mp.spawn(_worker_tp_sp_residual_block, args=(2, port), nprocs=2, join=True)


def _worker_tp_weight_init(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        ps = init_parallel(dp_size=1, pp_size=1, cp_size=1, tp_size=world_size)

        torch.manual_seed(123)
        ref_col = torch.empty(32, 16)
        nn.init.kaiming_uniform_(ref_col)
        ref_row = torch.empty(16, 32)
        nn.init.kaiming_uniform_(ref_row)

        # Same seed across TP ranks must slice distinct shards with full-matrix fan_in variance
        torch.manual_seed(123)
        col = ColumnParallelLinear(16, 32)
        row = RowParallelLinear(32, 16)

        torch.testing.assert_close(col.weight, ref_col.chunk(world_size, dim=0)[ps.tp.rank])
        torch.testing.assert_close(row.weight, ref_row.chunk(world_size, dim=1)[ps.tp.rank])

        gathered_col = [torch.empty_like(col.weight) for _ in range(world_size)]
        dist.all_gather(gathered_col, col.weight, group=ps.tp.group)
        assert not torch.equal(gathered_col[0], gathered_col[1])
    finally:
        destroy_parallel()
        dist.destroy_process_group()


def test_tp_weight_init_matches_full_linear() -> None:
    port = _find_free_port()
    mp.spawn(_worker_tp_weight_init, args=(2, port), nprocs=2, join=True)
