"""Multi-process CPU (gloo) tests for mini_megatron.pipeline."""

from __future__ import annotations

import copy
import os
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

from mini_megatron.parallel_state import destroy_parallel, init_parallel
from mini_megatron.pipeline import run_1f1b, run_gpipe
from qwen3.config import Qwen3Config
from qwen3.model import Qwen3Model


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _tiny_pp_cfg() -> Qwen3Config:
    return Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )


def _ce_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))


class _Qwen3Stage(nn.Module):
    """Slice of a Qwen3Model owning [start_layer, end_layer) plus embed/head on ends."""

    def __init__(self, full_model: Qwen3Model, pp_rank: int, pp_size: int) -> None:
        super().__init__()
        num_layers = len(full_model.layers)
        assert num_layers % pp_size == 0
        per_stage = num_layers // pp_size
        start = pp_rank * per_stage
        end = start + per_stage

        self.is_first = pp_rank == 0
        self.is_last = pp_rank == pp_size - 1
        self.embed_tokens = copy.deepcopy(full_model.embed_tokens) if self.is_first else None
        self.layers = nn.ModuleList(
            [copy.deepcopy(full_model.layers[i]) for i in range(start, end)]
        )
        self.norm = copy.deepcopy(full_model.norm) if self.is_last else None
        self.lm_head = copy.deepcopy(full_model.lm_head) if self.is_last else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_first:
            x = self.embed_tokens(x)
        for layer in self.layers:
            x = layer(x)
        if self.is_last:
            x = self.lm_head(self.norm(x))
        return x


def _stage_ref_pairs(
    ref_model: Qwen3Model, stage: _Qwen3Stage, pp_rank: int, pp_size: int
) -> list[tuple[nn.Parameter, nn.Parameter]]:
    per_stage = len(ref_model.layers) // pp_size
    start = pp_rank * per_stage
    pairs: list[tuple[nn.Parameter, nn.Parameter]] = []
    if stage.is_first:
        pairs.append((ref_model.embed_tokens.weight, stage.embed_tokens.weight))
    for offset, layer in enumerate(stage.layers):
        for ref_p, st_p in zip(
            ref_model.layers[start + offset].parameters(), layer.parameters(), strict=True
        ):
            pairs.append((ref_p, st_p))
    if stage.is_last:
        pairs.append((ref_model.norm.weight, stage.norm.weight))
        pairs.append((ref_model.lm_head.weight, stage.lm_head.weight))
    return pairs


def _worker_gpipe_matches_single(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        ps = init_parallel(dp_size=1, pp_size=world_size, cp_size=1, tp_size=1)
        cfg = _tiny_pp_cfg()

        torch.manual_seed(505)
        ref_model = Qwen3Model(cfg)
        stage = _Qwen3Stage(ref_model, ps.pp.rank, ps.pp.size)

        num_mbs = 8
        mb_bs = 2
        seq_len = 16
        gen = torch.Generator().manual_seed(77)
        microbatches = [
            (
                torch.randint(0, cfg.vocab_size, (mb_bs, seq_len), generator=gen),
                torch.randint(0, cfg.vocab_size, (mb_bs, seq_len), generator=gen),
            )
            for _ in range(num_mbs)
        ]

        # Single-rank reference over all microbatches
        ref_loss = torch.tensor(0.0)
        for x_mb, y_mb in microbatches:
            loss = _ce_loss(ref_model(x_mb), y_mb) / num_mbs
            loss.backward()
            ref_loss += loss.detach()

        # 4-stage GPipe
        pp_loss = run_gpipe(
            stage,
            microbatches,
            _ce_loss,
            tensor_shape=(mb_bs, seq_len, cfg.hidden_size),
        )

        if ps.is_pp_last_stage:
            assert pp_loss is not None
            torch.testing.assert_close(pp_loss, ref_loss, atol=1e-5, rtol=1e-5)
        else:
            assert pp_loss is None

        for ref_p, st_p in _stage_ref_pairs(ref_model, stage, ps.pp.rank, ps.pp.size):
            torch.testing.assert_close(st_p.grad, ref_p.grad, atol=1e-5, rtol=1e-4)
    finally:
        destroy_parallel()
        dist.destroy_process_group()


def test_gpipe_matches_single_rank_qwen3() -> None:
    port = _find_free_port()
    mp.spawn(_worker_gpipe_matches_single, args=(4, port), nprocs=4, join=True)


def _worker_1f1b_matches_single(rank: int, world_size: int, port: int, num_mbs: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        ps = init_parallel(dp_size=1, pp_size=world_size, cp_size=1, tp_size=1)
        cfg = _tiny_pp_cfg()

        torch.manual_seed(606 + num_mbs)
        ref_model = Qwen3Model(cfg)
        stage = _Qwen3Stage(ref_model, ps.pp.rank, ps.pp.size)

        mb_bs = 2
        seq_len = 16
        gen = torch.Generator().manual_seed(88 + num_mbs)
        microbatches = [
            (
                torch.randint(0, cfg.vocab_size, (mb_bs, seq_len), generator=gen),
                torch.randint(0, cfg.vocab_size, (mb_bs, seq_len), generator=gen),
            )
            for _ in range(num_mbs)
        ]

        ref_loss = torch.tensor(0.0)
        for x_mb, y_mb in microbatches:
            loss = _ce_loss(ref_model(x_mb), y_mb) / num_mbs
            loss.backward()
            ref_loss += loss.detach()

        pp_loss = run_1f1b(
            stage,
            microbatches,
            _ce_loss,
            tensor_shape=(mb_bs, seq_len, cfg.hidden_size),
        )

        if ps.is_pp_last_stage:
            assert pp_loss is not None
            torch.testing.assert_close(pp_loss, ref_loss, atol=1e-5, rtol=1e-5)
        else:
            assert pp_loss is None

        for ref_p, st_p in _stage_ref_pairs(ref_model, stage, ps.pp.rank, ps.pp.size):
            torch.testing.assert_close(st_p.grad, ref_p.grad, atol=1e-5, rtol=1e-4)
    finally:
        destroy_parallel()
        dist.destroy_process_group()


def test_1f1b_matches_single_rank_qwen3() -> None:
    port = _find_free_port()
    mp.spawn(_worker_1f1b_matches_single, args=(4, port, 8), nprocs=4, join=True)


def test_1f1b_fewer_microbatches_than_stages() -> None:
    # Edge case M < P (M=2, P=4) must still complete cleanly without deadlock
    port = _find_free_port()
    mp.spawn(_worker_1f1b_matches_single, args=(4, port, 2), nprocs=4, join=True)
