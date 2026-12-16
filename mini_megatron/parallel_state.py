"""Process group topology for DP / TP / PP / CP."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist

_VALID_AXES = ("pp", "dp", "cp", "tp")


# @region: parallel_state
# @region: axis_group
@dataclass(frozen=True)
class AxisGroup:
    group: dist.ProcessGroup
    rank: int
    size: int
    ranks: tuple[int, ...]


# @endregion: axis_group


# @region: ps_fields
@dataclass(frozen=True)
class ParallelState:
    global_rank: int
    world_size: int
    order: tuple[str, ...]
    dp: AxisGroup
    pp: AxisGroup
    cp: AxisGroup
    tp: AxisGroup
    # @endregion: ps_fields
    # @endregion: parallel_state

    @property
    def is_pp_first_stage(self) -> bool:
        return self.pp.rank == 0

    @property
    def is_pp_last_stage(self) -> bool:
        return self.pp.rank == self.pp.size - 1

    @property
    def pp_prev_rank(self) -> int | None:
        return None if self.is_pp_first_stage else self.pp.ranks[self.pp.rank - 1]

    @property
    def pp_next_rank(self) -> int | None:
        return None if self.is_pp_last_stage else self.pp.ranks[self.pp.rank + 1]


_PARALLEL_STATE: ParallelState | None = None


def init_parallel(
    dp_size: int = 1,
    pp_size: int = 1,
    tp_size: int = 1,
    cp_size: int = 1,
    order: tuple[str, ...] = ("pp", "dp", "cp", "tp"),
) -> ParallelState:
    global _PARALLEL_STATE
    if _PARALLEL_STATE is not None:
        raise RuntimeError("parallel state already initialized; call destroy_parallel() first")

    axis_sizes = {"dp": dp_size, "pp": pp_size, "cp": cp_size, "tp": tp_size}
    if any(size < 1 for size in axis_sizes.values()):
        raise ValueError(f"all parallel sizes must be >= 1, got {axis_sizes}")
    if len(order) != len(_VALID_AXES) or set(order) != set(_VALID_AXES):
        raise ValueError(f"order must be a permutation of {_VALID_AXES}, got {order}")

    world_size = dist.get_world_size()
    global_rank = dist.get_rank()
    expected_world_size = dp_size * pp_size * tp_size * cp_size
    if expected_world_size != world_size:
        raise ValueError(
            f"dp*pp*cp*tp ({expected_world_size}) must equal world_size ({world_size})"
        )

    shape = tuple(axis_sizes[name] for name in order)
    grid = torch.arange(world_size).reshape(shape)
    axes: dict[str, AxisGroup] = {}
    for axis_idx, name in enumerate(order):
        for group_ranks in grid.movedim(axis_idx, -1).reshape(-1, axis_sizes[name]).tolist():
            pg = dist.new_group(ranks=group_ranks)
            if global_rank in group_ranks:
                axes[name] = AxisGroup(
                    group=pg,
                    rank=group_ranks.index(global_rank),
                    size=len(group_ranks),
                    ranks=tuple(group_ranks),
                )

    _PARALLEL_STATE = ParallelState(
        global_rank=global_rank,
        world_size=world_size,
        order=tuple(order),
        dp=axes["dp"],
        pp=axes["pp"],
        cp=axes["cp"],
        tp=axes["tp"],
    )
    return _PARALLEL_STATE


def get_parallel_state() -> ParallelState:
    if _PARALLEL_STATE is None:
        raise RuntimeError("parallel state not initialized; call init_parallel() first")
    return _PARALLEL_STATE


def destroy_parallel() -> None:
    global _PARALLEL_STATE
    if _PARALLEL_STATE is None:
        return
    if dist.is_initialized():
        for axis_group in (
            _PARALLEL_STATE.cp,
            _PARALLEL_STATE.dp,
            _PARALLEL_STATE.pp,
            _PARALLEL_STATE.tp,
        ):
            dist.destroy_process_group(axis_group.group)
    _PARALLEL_STATE = None
