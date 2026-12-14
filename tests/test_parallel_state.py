"""Multi-process CPU (gloo) tests for mini_megatron.parallel_state."""

from __future__ import annotations

import os
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from mini_megatron.parallel_state import (
    destroy_parallel,
    get_parallel_state,
    init_parallel,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _worker_3d_topology(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        # Default order: ("pp", "dp", "cp", "tp") with shape (2, 2, 1, 2)
        # Rank layout:
        #   pp=0: dp=0 -> [0, 1], dp=1 -> [2, 3]
        #   pp=1: dp=0 -> [4, 5], dp=1 -> [6, 7]
        ps = init_parallel(dp_size=2, pp_size=2, cp_size=1, tp_size=2)
        assert get_parallel_state() is ps
        assert ps.global_rank == rank
        assert ps.world_size == 8

        expected_tp = (rank // 2 * 2, rank // 2 * 2 + 1)
        expected_dp = (rank % 2 + (rank // 4) * 4, rank % 2 + (rank // 4) * 4 + 2)
        expected_pp = (rank % 4, rank % 4 + 4)

        assert ps.tp.ranks == expected_tp
        assert ps.tp.rank == rank % 2
        assert ps.dp.ranks == expected_dp
        assert ps.dp.rank == (rank // 2) % 2
        assert ps.pp.ranks == expected_pp
        assert ps.pp.rank == rank // 4
        assert ps.cp.ranks == (rank,)
        assert ps.cp.size == 1

        assert ps.is_pp_first_stage == (rank < 4)
        assert ps.is_pp_last_stage == (rank >= 4)
        assert ps.pp_prev_rank == (None if rank < 4 else rank - 4)
        assert ps.pp_next_rank == (rank + 4 if rank < 4 else None)

        # Verify actual collective isolation along each axis
        for axis in (ps.tp, ps.dp, ps.pp, ps.cp):
            buf = torch.tensor([float(rank)])
            dist.all_reduce(buf, group=axis.group)
            assert buf.item() == float(sum(axis.ranks))

        # Re-initialize with a different axis order after destroy_parallel()
        destroy_parallel()
        ps2 = init_parallel(
            dp_size=2,
            pp_size=2,
            cp_size=1,
            tp_size=2,
            order=("dp", "pp", "cp", "tp"),
        )
        # Shape (2, 2, 1, 2): dp=0 -> pp0:[0,1], pp1:[2,3]; dp=1 -> pp0:[4,5], pp1:[6,7]
        assert ps2.pp.ranks == (rank % 2 + (rank // 4) * 4, rank % 2 + (rank // 4) * 4 + 2)
        assert ps2.dp.ranks == (rank % 4, rank % 4 + 4)
    finally:
        destroy_parallel()
        destroy_parallel()  # idempotent
        dist.destroy_process_group()


def test_parallel_state_3d_gloo() -> None:
    port = _find_free_port()
    mp.spawn(_worker_3d_topology, args=(8, port), nprocs=8, join=True)
