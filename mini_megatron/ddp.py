from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
import torch.distributed as dist
import torch.nn as nn

from .parallel_state import get_parallel_state


# @region: naive_ddp
class DistributedDataParallel(nn.Module):
    def __init__(self, module: nn.Module):
        super().__init__()
        self.ps = get_parallel_state()
        self.src = self.ps.dp.ranks[0]
        self.module = module
        # @region: init_broadcast
        with torch.no_grad():
            for p in self.module.parameters():
                dist.broadcast(p.data, self.src, group=self.ps.dp.group)
        # @endregion: init_broadcast

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    # @region: grad_sync
    def finish_grad_sync(self) -> None:
        with torch.no_grad():
            for p in self.module.parameters():
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, group=self.ps.dp.group)
                    p.grad.div_(self.ps.dp.size)

    # @endregion: grad_sync


# @endregion: naive_ddp


@dataclass
class _Bucket:
    params: list[nn.Parameter] = field(default_factory=list)
    ready_count: int = 0
    flat_buf: torch.Tensor | None = None
    work: dist.Work | None = None


# @region: bucketed_ddp
class BucketedDDP(nn.Module):
    def __init__(self, module: nn.Module, bucket_size_mb: float = 25.0):
        super().__init__()
        self.ps = get_parallel_state()
        self.src = self.ps.dp.ranks[0]
        self.module = module
        self._sync_enabled = True
        self.buckets: list[_Bucket] = []
        self._next_bucket = 0

        if self.ps.dp.size == 1:
            return

        with torch.no_grad():
            for p in self.module.parameters():
                dist.broadcast(p, src=self.src, group=self.ps.dp.group)
            for b in self.module.buffers():
                dist.broadcast(b, src=self.src, group=self.ps.dp.group)

        # @region: build_buckets
        limit = int(bucket_size_mb * 1024 * 1024)
        cur, cur_bytes = _Bucket(), 0
        for p in reversed([p for p in self.module.parameters() if p.requires_grad]):
            if cur.params and (cur_bytes + p.nbytes > limit or p.dtype != cur.params[0].dtype):
                self.buckets.append(cur)
                cur, cur_bytes = _Bucket(), 0
            cur.params.append(p)
            cur_bytes += p.nbytes
            p.register_post_accumulate_grad_hook(self._make_hook(cur))
        if cur.params:
            self.buckets.append(cur)
        # @endregion: build_buckets

    # @region: overlap_hook
    def _make_hook(self, bucket: _Bucket):
        def hook(_param: torch.Tensor) -> None:
            # @region: hook_gate
            if not self._sync_enabled:
                return
            # @endregion: hook_gate
            bucket.ready_count += 1
            # Strictly launch collectives in bucket-index order across all ranks.
            while self._next_bucket < len(self.buckets) and self.buckets[
                self._next_bucket
            ].ready_count == len(self.buckets[self._next_bucket].params):
                b = self.buckets[self._next_bucket]
                self._next_bucket += 1
                grads = [p.grad for p in b.params]
                # @region: hook_launch
                b.flat_buf = torch._utils._flatten_dense_tensors(grads)
                b.work = dist.all_reduce(
                    b.flat_buf, op=dist.ReduceOp.SUM, group=self.ps.dp.group, async_op=True
                )
                # @endregion: hook_launch

        return hook

    # @endregion: overlap_hook

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    @contextmanager
    def no_sync(self):
        prev = self._sync_enabled
        self._sync_enabled = False
        try:
            yield
        finally:
            self._sync_enabled = prev

    # @region: finish_sync
    def finish_grad_sync(self) -> None:
        if self.ps.dp.size == 1:
            return
        if self._next_bucket != len(self.buckets):
            missing = [i for i, b in enumerate(self.buckets) if b.ready_count < len(b.params)]
            for b in self.buckets:
                if b.work is not None:
                    b.work.wait()
                b.work, b.ready_count, b.flat_buf = None, 0, None
            self._next_bucket = 0
            raise RuntimeError(
                "BucketedDDP requires all trainable parameters to participate in backward "
                f"(incomplete buckets: {missing})."
            )
        with torch.no_grad():
            for bucket in self.buckets:
                bucket.work.wait()
                bucket.flat_buf.div_(self.ps.dp.size)
                grads = [p.grad for p in bucket.params]
                synced = torch._utils._unflatten_dense_tensors(bucket.flat_buf, grads)
                for p, g in zip(bucket.params, synced, strict=True):
                    p.grad.copy_(g)
                bucket.work, bucket.ready_count, bucket.flat_buf = None, 0, None
        self._next_bucket = 0

    # @endregion: finish_sync


# @endregion: bucketed_ddp
