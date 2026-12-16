import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn

from .parallel_state import get_parallel_state


@dataclass
class _FlatGroup:
    params: list[nn.Parameter]
    flat_param: torch.Tensor
    shard_param: nn.Parameter
    shard_size: int
    tp_replicated: bool = False


class ZeroOptimizer:
    """ZeRO-1."""

    def __init__(self, params, optimizer_cls: type[torch.optim.Optimizer], **kwargs: Any):
        self.ps = get_parallel_state()
        self._groups: list[_FlatGroup] = []

        raw_groups = list(params)
        if raw_groups and not isinstance(raw_groups[0], dict):
            raw_groups = [{"params": raw_groups}]

        shard_opt_groups: list[dict[str, Any]] = []
        for g in raw_groups:
            p_list = [p for p in g["params"] if p.requires_grad]
            if not p_list:
                continue
            tp_replicated = bool(g.get("tp_replicated", False))
            fg = self._build_flat_group(p_list, tp_replicated=tp_replicated)
            self._groups.append(fg)
            opt_group = {k: v for k, v in g.items() if k != "tp_replicated"}
            shard_opt_groups.append({**opt_group, "params": [fg.shard_param]})

        self.inner_optimizer = optimizer_cls(shard_opt_groups, **kwargs)

    def _build_flat_group(
        self, params: list[nn.Parameter], *, tp_replicated: bool = False
    ) -> _FlatGroup:
        dp = self.ps.dp
        dtype, device = params[0].dtype, params[0].device
        if any(p.dtype != dtype or p.device != device for p in params):
            raise ValueError("All parameters in a flat group must share dtype and device.")

        total_numel = sum(p.numel() for p in params)
        shard_size = math.ceil(total_numel / dp.size)
        flat_param = torch.zeros(shard_size * dp.size, dtype=dtype, device=device)

        with torch.no_grad():
            offset = 0
            for p in params:
                n = p.numel()
                flat_param[offset : offset + n].copy_(p.data.reshape(-1))
                p.data = flat_param[offset : offset + n].view_as(p)
                offset += n
            if dp.size > 1:
                dist.broadcast(flat_param, src=dp.ranks[0], group=dp.group)

        start = dp.rank * shard_size
        shard_param = nn.Parameter(flat_param[start : start + shard_size].detach().clone())
        return _FlatGroup(
            params=params,
            flat_param=flat_param,
            shard_param=shard_param,
            shard_size=shard_size,
            tp_replicated=tp_replicated,
        )

    def zero_grad(self, set_to_none: bool = True) -> None:
        for fg in self._groups:
            for p in fg.params:
                if p.grad is not None:
                    if set_to_none:
                        p.grad = None
                    else:
                        p.grad.zero_()

    # @region: zero_clip
    def clip_grad_norm(self, max_grad_norm: float) -> torch.Tensor:
        """Compute global L2 grad norm across DP x TP x PP and clip local grad shards in-place."""
        if not self._groups:
            return torch.tensor(0.0)
        device = self._groups[0].shard_param.device
        total_norm_sq = torch.zeros((), dtype=torch.float32, device=device)
        for fg in self._groups:
            if fg.shard_param.grad is None:
                continue
            if fg.tp_replicated and self.ps.tp.rank != 0:
                continue
            total_norm_sq.add_(fg.shard_param.grad.detach().float().pow(2).sum())
        # @region: zero_clip_reduce
        for axis in (self.ps.dp, self.ps.tp, self.ps.pp):
            if axis.size > 1:
                dist.all_reduce(total_norm_sq, op=dist.ReduceOp.SUM, group=axis.group)
        # @endregion: zero_clip_reduce
        total_norm = total_norm_sq.sqrt()
        clip_coef = max_grad_norm / (total_norm + 1e-6)
        if clip_coef < 1.0:
            for fg in self._groups:
                if fg.shard_param.grad is not None:
                    fg.shard_param.grad.mul_(clip_coef.to(fg.shard_param.grad.dtype))
        return total_norm

    # @endregion: zero_clip

    # @region: zero_step
    @torch.no_grad()
    def step(self, max_grad_norm: float | None = None) -> None:
        dp = self.ps.dp
        for fg in self._groups:
            flat_grad = torch.zeros_like(fg.flat_param)
            offset = 0
            for p in fg.params:
                n = p.numel()
                if p.grad is not None:
                    flat_grad[offset : offset + n].copy_(p.grad.reshape(-1))
                offset += n
            # @region: reduce_scatter
            grad_shard = torch.empty_like(fg.shard_param)
            dist.reduce_scatter_tensor(grad_shard, flat_grad, op=dist.ReduceOp.SUM, group=dp.group)
            grad_shard.div_(dp.size)
            fg.shard_param.grad = grad_shard
            # @endregion: reduce_scatter
        if max_grad_norm is not None:
            self.clip_grad_norm(max_grad_norm)
        # @region: local_step
        self.inner_optimizer.step()
        # @endregion: local_step
        # @region: all_gather
        for fg in self._groups:
            fg.shard_param.grad = None
            dist.all_gather_into_tensor(fg.flat_param, fg.shard_param.data, group=dp.group)
        # @endregion: all_gather

    # @endregion: zero_step


def _split_buckets(params: list[nn.Parameter], limit_bytes: int) -> list[list[nn.Parameter]]:
    buckets, cur, cur_bytes = [], [], 0
    for p in reversed(params):
        if cur and (
            cur_bytes + p.nbytes > limit_bytes
            or p.dtype != cur[0].dtype
            or p.device != cur[0].device
        ):
            buckets.append(cur)
            cur, cur_bytes = [], 0
        cur.append(p)
        cur_bytes += p.nbytes
    if cur:
        buckets.append(cur)
    return buckets


class Zero2Optimizer(ZeroOptimizer):
    """ZeRO-2"""

    def __init__(
        self,
        params,
        optimizer_cls: type[torch.optim.Optimizer],
        bucket_size_mb: float = 25.0,
        **kwargs: Any,
    ):
        self.ps = get_parallel_state()
        self._groups: list[_FlatGroup] = []
        self._ready: list[int] = []
        self._next_bucket = 0

        raw_groups = list(params)
        if raw_groups and not isinstance(raw_groups[0], dict):
            raw_groups = [{"params": raw_groups}]

        limit = int(bucket_size_mb * 1024 * 1024)
        shard_opt_groups: list[dict[str, Any]] = []
        for g in raw_groups:
            p_list = [p for p in g["params"] if p.requires_grad]
            if not p_list:
                continue
            tp_replicated = bool(g.get("tp_replicated", False))
            group_shards: list[nn.Parameter] = []
            for bucket_params in _split_buckets(p_list, limit):
                idx = len(self._groups)
                fg = self._build_flat_group(bucket_params, tp_replicated=tp_replicated)
                self._groups.append(fg)
                self._ready.append(0)
                group_shards.append(fg.shard_param)
                for p in fg.params:
                    p.register_post_accumulate_grad_hook(self._make_hook(idx))
            opt_group = {k: v for k, v in g.items() if k != "tp_replicated"}
            shard_opt_groups.append({**opt_group, "params": group_shards})

        self.inner_optimizer = optimizer_cls(shard_opt_groups, **kwargs)

    def _reduce_scatter_bucket(self, fg: _FlatGroup) -> None:
        with torch.no_grad():
            flat_grad = torch.zeros_like(fg.flat_param)
            offset = 0
            for p in fg.params:
                n = p.numel()
                if p.grad is not None:
                    flat_grad[offset : offset + n].copy_(p.grad.reshape(-1))
                    p.grad = None  # ZeRO-2: immediately free full-bucket gradients
                offset += n

            dp = self.ps.dp
            grad_shard = torch.empty_like(fg.shard_param)
            dist.reduce_scatter_tensor(grad_shard, flat_grad, op=dist.ReduceOp.SUM, group=dp.group)
            grad_shard.div_(dp.size)
            if fg.shard_param.grad is None:
                fg.shard_param.grad = grad_shard
            else:
                fg.shard_param.grad.add_(grad_shard)

    def _make_hook(self, idx: int):
        def _hook(_p: nn.Parameter) -> None:
            self._ready[idx] += 1
            # Strictly launch ReduceScatter in bucket-index order across all ranks.
            while self._next_bucket < len(self._groups) and self._ready[self._next_bucket] == len(
                self._groups[self._next_bucket].params
            ):
                b_idx = self._next_bucket
                self._ready[b_idx] = 0
                self._next_bucket += 1
                self._reduce_scatter_bucket(self._groups[b_idx])
            if self._next_bucket == len(self._groups):
                self._next_bucket = 0

        return _hook

    def zero_grad(self, set_to_none: bool = True) -> None:
        super().zero_grad(set_to_none=set_to_none)
        for fg in self._groups:
            fg.shard_param.grad = None

    @torch.no_grad()
    def step(self, max_grad_norm: float | None = None) -> None:
        if self._next_bucket != 0 or any(r > 0 for r in self._ready):
            incomplete = [
                i
                for i, r in enumerate(self._ready)
                if i >= self._next_bucket and r < len(self._groups[i].params)
            ]
            self._next_bucket = 0
            self._ready = [0] * len(self._groups)
            raise RuntimeError(
                "Zero2Optimizer requires all trainable parameters to participate in backward "
                f"(incomplete buckets: {incomplete})."
            )
        if max_grad_norm is not None:
            self.clip_grad_norm(max_grad_norm)
        self.inner_optimizer.step()
        dp = self.ps.dp
        for fg in self._groups:
            fg.shard_param.grad = None
            dist.all_gather_into_tensor(fg.flat_param, fg.shard_param.data, group=dp.group)
