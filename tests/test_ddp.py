"""Multi-process CPU (gloo) tests for mini_megatron.ddp."""

from __future__ import annotations

import copy
import os
import socket
from contextlib import nullcontext

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from mini_megatron.ddp import BucketedDDP, DistributedDataParallel
from mini_megatron.parallel_state import destroy_parallel, init_parallel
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


def _worker_ddp_matches_single(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        ps = init_parallel(dp_size=world_size, pp_size=1, cp_size=1, tp_size=1)
        cfg = _tiny_cfg()

        # Build the single-rank reference from rank 0's initial weights
        torch.manual_seed(100)
        ref_model = Qwen3Model(cfg)
        ref_state = copy.deepcopy(ref_model.state_dict())

        # Deliberately initialize rank != 0 with a different seed so broadcast is tested
        torch.manual_seed(100 + rank * 777)
        local_model = Qwen3Model(cfg)
        if rank == 0:
            local_model.load_state_dict(ref_state)

        ddp_model = DistributedDataParallel(local_model)

        # After __init__, every rank must match rank 0's initial weights
        for name, param in ddp_model.module.named_parameters():
            torch.testing.assert_close(param, ref_state[name])

        ref_opt = torch.optim.AdamW(ref_model.parameters(), lr=1e-3, weight_decay=0.01)
        ddp_opt = torch.optim.AdamW(ddp_model.parameters(), lr=1e-3, weight_decay=0.01)

        data_gen = torch.Generator().manual_seed(42)
        local_bs = 2
        global_bs = local_bs * world_size
        seq_len = 16

        for step in range(5):
            x_full = torch.randint(0, cfg.vocab_size, (global_bs, seq_len), generator=data_gen)
            y_full = torch.randint(0, cfg.vocab_size, (global_bs, seq_len), generator=data_gen)

            # Single-process reference step on full global batch
            ref_opt.zero_grad()
            ref_loss = _ce_loss(ref_model(x_full), y_full)
            ref_loss.backward()

            # Distributed step on this DP rank's slice
            start = ps.dp.rank * local_bs
            x_local = x_full[start : start + local_bs]
            y_local = y_full[start : start + local_bs]

            ddp_opt.zero_grad()
            local_loss = _ce_loss(ddp_model(x_local), y_local)
            local_loss.backward()
            ddp_model.finish_grad_sync()

            if step == 0:
                for ref_p, ddp_p in zip(
                    ref_model.parameters(), ddp_model.module.parameters(), strict=True
                ):
                    torch.testing.assert_close(ddp_p.grad, ref_p.grad, atol=1e-6, rtol=1e-5)

            ref_opt.step()
            ddp_opt.step()

            # Global average loss matches reference loss
            avg_loss = local_loss.detach().clone()
            dist.all_reduce(avg_loss, op=dist.ReduceOp.SUM, group=ps.dp.group)
            avg_loss.div_(ps.dp.size)
            torch.testing.assert_close(avg_loss, ref_loss.detach(), atol=1e-5, rtol=1e-4)

        # After 5 AdamW steps, every parameter on every rank matches single-rank reference
        for ref_p, ddp_p in zip(ref_model.parameters(), ddp_model.module.parameters(), strict=True):
            torch.testing.assert_close(ddp_p, ref_p, atol=1e-5, rtol=1e-4)
    finally:
        destroy_parallel()
        dist.destroy_process_group()


def test_ddp_matches_single_rank_qwen3() -> None:
    port = _find_free_port()
    mp.spawn(_worker_ddp_matches_single, args=(2, port), nprocs=2, join=True)


def _worker_bucketed_ddp_grad_accum(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        ps = init_parallel(dp_size=world_size, pp_size=1, cp_size=1, tp_size=1)
        cfg = _tiny_cfg()

        torch.manual_seed(202)
        ref_model = Qwen3Model(cfg)
        ref_state = copy.deepcopy(ref_model.state_dict())

        torch.manual_seed(202 + rank * 999)
        local_model = Qwen3Model(cfg)
        if rank == 0:
            local_model.load_state_dict(ref_state)

        # Tiny bucket cap (~20 KiB) forces multiple buckets across layers & tied embedding
        ddp_model = BucketedDDP(local_model, bucket_size_mb=0.02)
        assert len(ddp_model.buckets) > 2

        ref_opt = torch.optim.AdamW(ref_model.parameters(), lr=1e-3, weight_decay=0.01)
        ddp_opt = torch.optim.AdamW(ddp_model.parameters(), lr=1e-3, weight_decay=0.01)

        data_gen = torch.Generator().manual_seed(99)
        grad_accum = 2
        local_bs = 2
        global_mb_bs = local_bs * world_size
        seq_len = 16

        for step in range(5):
            ref_opt.zero_grad()
            ddp_opt.zero_grad()

            ref_step_loss = torch.tensor(0.0)
            ddp_step_loss = torch.tensor(0.0)
            for mb in range(grad_accum):
                x_mb = torch.randint(0, cfg.vocab_size, (global_mb_bs, seq_len), generator=data_gen)
                y_mb = torch.randint(0, cfg.vocab_size, (global_mb_bs, seq_len), generator=data_gen)

                ref_loss = _ce_loss(ref_model(x_mb), y_mb) / grad_accum
                ref_loss.backward()
                ref_step_loss += ref_loss.detach()

                start = ps.dp.rank * local_bs
                x_local = x_mb[start : start + local_bs]
                y_local = y_mb[start : start + local_bs]
                ctx = ddp_model.no_sync() if mb < grad_accum - 1 else nullcontext()
                with ctx:
                    local_loss = _ce_loss(ddp_model(x_local), y_local) / grad_accum
                    local_loss.backward()
                ddp_step_loss += local_loss.detach()

                # During no_sync() microbatches, no bucket should have launched communication
                if mb < grad_accum - 1:
                    assert all(b.work is None and b.ready_count == 0 for b in ddp_model.buckets)

            ddp_model.finish_grad_sync()

            if step == 0:
                for ref_p, ddp_p in zip(
                    ref_model.parameters(), ddp_model.module.parameters(), strict=True
                ):
                    torch.testing.assert_close(ddp_p.grad, ref_p.grad, atol=1e-6, rtol=1e-5)

            ref_opt.step()
            ddp_opt.step()

            dist.all_reduce(ddp_step_loss, op=dist.ReduceOp.SUM, group=ps.dp.group)
            ddp_step_loss.div_(ps.dp.size)
            torch.testing.assert_close(ddp_step_loss, ref_step_loss, atol=1e-5, rtol=1e-4)

        for ref_p, ddp_p in zip(ref_model.parameters(), ddp_model.module.parameters(), strict=True):
            torch.testing.assert_close(ddp_p, ref_p, atol=1e-5, rtol=1e-4)
    finally:
        destroy_parallel()
        dist.destroy_process_group()


def test_bucketed_ddp_grad_accum_matches_single_rank_qwen3() -> None:
    port = _find_free_port()
    mp.spawn(_worker_bucketed_ddp_grad_accum, args=(2, port), nprocs=2, join=True)


class _TwoParamModule(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = torch.nn.Parameter(torch.tensor([2.0]))
        self.b = torch.nn.Parameter(torch.tensor([3.0]))


def _worker_bucketed_ddp_ordering_and_unused(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        init_parallel(dp_size=world_size, pp_size=1, cp_size=1, tp_size=1)
        mod = _TwoParamModule()
        # bucket_size_mb=0 puts each parameter in its own bucket: [b], [a]
        ddp = BucketedDDP(mod, bucket_size_mb=0.0)
        assert len(ddp.buckets) == 2

        # Different backward hook order across ranks, same math: y = x * a * b
        x = torch.tensor([1.0])
        y = (x * mod.a) * mod.b if rank == 0 else (x * mod.b) * mod.a
        y.sum().backward()
        ddp.finish_grad_sync()
        torch.testing.assert_close(mod.a.grad, torch.tensor([3.0]))
        torch.testing.assert_close(mod.b.grad, torch.tensor([2.0]))

        # Unused parameter must raise loudly rather than silently skipping sync
        mod.a.grad = None
        mod.b.grad = None
        mod.a.sum().backward()
        try:
            ddp.finish_grad_sync()
        except RuntimeError as exc:
            assert "incomplete buckets" in str(exc)
        else:
            raise AssertionError("Expected RuntimeError when a parameter is unused")
    finally:
        destroy_parallel()
        dist.destroy_process_group()


def test_bucketed_ddp_ordering_and_unused_param() -> None:
    port = _find_free_port()
    mp.spawn(_worker_bucketed_ddp_ordering_and_unused, args=(2, port), nprocs=2, join=True)
