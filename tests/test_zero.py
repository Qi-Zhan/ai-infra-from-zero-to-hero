"""Multi-process CPU (gloo) tests for mini_megatron.zero."""

from __future__ import annotations

import copy
import math
import os
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from mini_megatron.parallel_state import destroy_parallel, init_parallel
from mini_megatron.zero import Zero2Optimizer, ZeroOptimizer
from qwen3.config import Qwen3Config
from qwen3.model import Qwen3Model


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _tiny_cfg() -> Qwen3Config:
    return Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )


def _ce_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))


def _adam_state_numel(opt: torch.optim.Optimizer) -> int:
    total = 0
    for state in opt.state.values():
        for v in state.values():
            if isinstance(v, torch.Tensor) and v.ndim > 0:
                total += v.numel()
    return total


def _worker_zero_matches_single(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        ps = init_parallel(dp_size=world_size, pp_size=1, cp_size=1, tp_size=1)
        cfg = _tiny_cfg()

        torch.manual_seed(303)
        ref_model = Qwen3Model(cfg)
        ref_state = copy.deepcopy(ref_model.state_dict())

        # Deliberately diverge rank != 0 weights to verify init broadcast
        torch.manual_seed(303 + rank * 777)
        local_model = Qwen3Model(cfg)
        if rank == 0:
            local_model.load_state_dict(ref_state)

        # Split into 2 param groups (2D decay vs 1D no-decay) to verify multi-group step()
        def make_groups(model: Qwen3Model):
            decay = [p for p in model.parameters() if p.ndim >= 2]
            no_decay = [p for p in model.parameters() if p.ndim < 2]
            return [
                {"params": decay, "weight_decay": 0.1},
                {"params": no_decay, "weight_decay": 0.0},
            ]

        ref_opt = torch.optim.AdamW(make_groups(ref_model), lr=1e-3)
        zero_opt = ZeroOptimizer(make_groups(local_model), torch.optim.AdamW, lr=1e-3)

        # After __init__, every rank must match rank 0's initial weights
        for name, param in local_model.named_parameters():
            torch.testing.assert_close(param, ref_state[name])

        data_gen = torch.Generator().manual_seed(77)
        grad_accum = 2
        local_bs = 2
        global_mb_bs = local_bs * world_size
        seq_len = 16

        for _ in range(5):
            ref_opt.zero_grad()
            zero_opt.zero_grad()

            for _ in range(grad_accum):
                x_mb = torch.randint(0, cfg.vocab_size, (global_mb_bs, seq_len), generator=data_gen)
                y_mb = torch.randint(0, cfg.vocab_size, (global_mb_bs, seq_len), generator=data_gen)

                (_ce_loss(ref_model(x_mb), y_mb) / grad_accum).backward()

                start = ps.dp.rank * local_bs
                x_local = x_mb[start : start + local_bs]
                y_local = y_mb[start : start + local_bs]
                (_ce_loss(local_model(x_local), y_local) / grad_accum).backward()

            torch.nn.utils.clip_grad_norm_(ref_model.parameters(), 0.5)
            ref_opt.step()
            zero_opt.step(max_grad_norm=0.5)

        # Verify parameter parity across all ranks after 5 multi-group AdamW steps
        for ref_p, zero_p in zip(ref_model.parameters(), local_model.parameters(), strict=True):
            torch.testing.assert_close(zero_p, ref_p, atol=1e-5, rtol=1e-4)

        # Verify per-rank optimizer state memory is sharded to ~1 / dp_size
        ref_state_elems = _adam_state_numel(ref_opt)
        zero_state_elems = _adam_state_numel(zero_opt.inner_optimizer)
        expected_max = sum(
            2 * math.ceil(sum(p.numel() for p in g["params"]) / world_size)
            for g in ref_opt.param_groups
        )
        assert zero_state_elems == expected_max
        assert zero_state_elems < ref_state_elems * 0.55
    finally:
        destroy_parallel()
        dist.destroy_process_group()


def test_zero_matches_single_rank_qwen3() -> None:
    port = _find_free_port()
    mp.spawn(_worker_zero_matches_single, args=(2, port), nprocs=2, join=True)


def _worker_zero2_matches_single(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        ps = init_parallel(dp_size=world_size, pp_size=1, cp_size=1, tp_size=1)
        cfg = _tiny_cfg()

        torch.manual_seed(404)
        ref_model = Qwen3Model(cfg)
        ref_state = copy.deepcopy(ref_model.state_dict())

        torch.manual_seed(404 + rank * 777)
        local_model = Qwen3Model(cfg)
        if rank == 0:
            local_model.load_state_dict(ref_state)

        def make_groups(model: Qwen3Model):
            decay = [p for p in model.parameters() if p.ndim >= 2]
            no_decay = [p for p in model.parameters() if p.ndim < 2]
            return [
                {"params": decay, "weight_decay": 0.1},
                {"params": no_decay, "weight_decay": 0.0},
            ]

        ref_opt = torch.optim.AdamW(make_groups(ref_model), lr=1e-3)
        # Tiny bucket cap (~20 KiB) forces multiple buckets across layers & tied embedding
        zero2_opt = Zero2Optimizer(
            make_groups(local_model), torch.optim.AdamW, bucket_size_mb=0.02, lr=1e-3
        )
        assert len(zero2_opt._groups) > 2

        data_gen = torch.Generator().manual_seed(88)
        grad_accum = 2
        local_bs = 2
        global_mb_bs = local_bs * world_size
        seq_len = 16

        for _ in range(5):
            ref_opt.zero_grad()
            zero2_opt.zero_grad()

            for _ in range(grad_accum):
                x_mb = torch.randint(0, cfg.vocab_size, (global_mb_bs, seq_len), generator=data_gen)
                y_mb = torch.randint(0, cfg.vocab_size, (global_mb_bs, seq_len), generator=data_gen)

                (_ce_loss(ref_model(x_mb), y_mb) / grad_accum).backward()

                start = ps.dp.rank * local_bs
                x_local = x_mb[start : start + local_bs]
                y_local = y_mb[start : start + local_bs]
                (_ce_loss(local_model(x_local), y_local) / grad_accum).backward()

                # ZeRO-2 guarantee: full parameter grads are already freed right after backward!
                assert all(p.grad is None for p in local_model.parameters())

            torch.nn.utils.clip_grad_norm_(ref_model.parameters(), 0.5)
            ref_opt.step()
            zero2_opt.step(max_grad_norm=0.5)

        for ref_p, zero_p in zip(ref_model.parameters(), local_model.parameters(), strict=True):
            torch.testing.assert_close(zero_p, ref_p, atol=1e-5, rtol=1e-4)

        ref_state_elems = _adam_state_numel(ref_opt)
        zero_state_elems = _adam_state_numel(zero2_opt.inner_optimizer)
        assert zero_state_elems < ref_state_elems * 0.55
    finally:
        destroy_parallel()
        dist.destroy_process_group()


def test_zero2_matches_single_rank_qwen3() -> None:
    port = _find_free_port()
    mp.spawn(_worker_zero2_matches_single, args=(2, port), nprocs=2, join=True)


def _worker_zero2_ordering_and_unused(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        init_parallel(dp_size=world_size, pp_size=1, cp_size=1, tp_size=1)
        a = torch.nn.Parameter(torch.tensor([2.0]))
        b = torch.nn.Parameter(torch.tensor([3.0]))
        opt = Zero2Optimizer([a, b], torch.optim.SGD, bucket_size_mb=0.0, lr=1.0)
        assert len(opt._groups) == 2

        # Different backward hook order across ranks, same math: da=3, db=2
        x = torch.tensor([1.0])
        y = (x * a) * b if rank == 0 else (x * b) * a
        y.sum().backward()
        opt.step()
        torch.testing.assert_close(a.data, torch.tensor([-1.0]))
        torch.testing.assert_close(b.data, torch.tensor([1.0]))

        # Unused parameter must raise loudly rather than silently dropping the bucket
        opt.zero_grad()
        a.sum().backward()
        try:
            opt.step()
        except RuntimeError as exc:
            assert "incomplete buckets" in str(exc)
        else:
            raise AssertionError("Expected RuntimeError when a parameter is unused")
    finally:
        destroy_parallel()
        dist.destroy_process_group()


def test_zero2_ordering_and_unused_param() -> None:
    port = _find_free_port()
    mp.spawn(_worker_zero2_ordering_and_unused, args=(2, port), nprocs=2, join=True)
