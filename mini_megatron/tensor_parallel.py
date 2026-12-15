from collections.abc import Iterable

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from .parallel_state import get_parallel_state


# @region: tp_ops
# @region: tp_f
class _CopyToTP(torch.autograd.Function):
    """Megatron operator f: identity in forward, AllReduce(SUM) in backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return x

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        tp = get_parallel_state().tp
        if tp.size == 1:
            return grad_output
        out = grad_output.clone(memory_format=torch.contiguous_format)
        dist.all_reduce(out, op=dist.ReduceOp.SUM, group=tp.group)
        return out


# @endregion: tp_f


# @region: tp_g
class _ReduceFromTP(torch.autograd.Function):
    """Megatron operator g: AllReduce(SUM) in forward, identity in backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        tp = get_parallel_state().tp
        if tp.size == 1:
            return x
        out = x.clone(memory_format=torch.contiguous_format)
        dist.all_reduce(out, op=dist.ReduceOp.SUM, group=tp.group)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output


# @endregion: tp_g
# @endregion: tp_ops


def _all_gather_seq(x: torch.Tensor) -> torch.Tensor:
    """Gather [B, S // tp, H] -> [B, S, H] along sequence dim (dim=1)."""
    tp = get_parallel_state().tp
    if tp.size == 1:
        return x
    bsz, seq_local, hidden = x.shape
    out = x.new_empty(seq_local * tp.size, bsz, hidden)
    dist.all_gather_into_tensor(out, x.transpose(0, 1).contiguous(), group=tp.group)
    return out.transpose(0, 1).contiguous()


def _reduce_scatter_seq(x: torch.Tensor) -> torch.Tensor:
    """Reduce-scatter(SUM) [B, S, H] -> [B, S // tp, H] along sequence dim (dim=1)."""
    tp = get_parallel_state().tp
    if tp.size == 1:
        return x
    bsz, seq_full, hidden = x.shape
    assert seq_full % tp.size == 0
    out = x.new_empty(seq_full // tp.size, bsz, hidden)
    dist.reduce_scatter_tensor(
        out, x.transpose(0, 1).contiguous(), op=dist.ReduceOp.SUM, group=tp.group
    )
    return out.transpose(0, 1).contiguous()


# @region: sp_ops
# @region: sp_gather
class _GatherFromSP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return _all_gather_seq(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return _reduce_scatter_seq(grad_output)


# @endregion: sp_gather


# @region: sp_scatter
class _ReduceScatterToSP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return _reduce_scatter_seq(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return _all_gather_seq(grad_output)


# @endregion: sp_scatter
# @endregion: sp_ops


def mark_tp_grad_sync(param: nn.Parameter) -> nn.Parameter:
    """Mark a replicated parameter whose grad is partial across TP ranks."""
    param._tp_grad_sync = True
    return param


@torch.no_grad()
def sync_replicated_tp_grads(params: Iterable[nn.Parameter]) -> None:
    """AllReduce(SUM) grads of replicated params that consumed TP/SP-sharded activations."""
    tp = get_parallel_state().tp
    if tp.size == 1:
        return
    for p in params:
        if getattr(p, "_tp_grad_sync", False) and p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, group=tp.group)


# @region: tp_layers
# @region: col_linear
class ColumnParallelLinear(nn.Module):
    """Y = X A, with A split along output features: A = [A_0, ..., A_{tp-1}]."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        sequence_parallel: bool = False,
    ) -> None:
        super().__init__()
        ps = get_parallel_state()
        assert out_features % ps.tp.size == 0
        self.out_features_per_rank = out_features // ps.tp.size
        full = torch.empty(out_features, in_features)
        nn.init.kaiming_uniform_(full)
        self.weight = nn.Parameter(full.chunk(ps.tp.size, dim=0)[ps.tp.rank].clone())
        self.bias = nn.Parameter(torch.zeros(self.out_features_per_rank)) if bias else None
        self.sequence_parallel = sequence_parallel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.sequence_parallel:
            x = _GatherFromSP.apply(x)
        else:
            x = _CopyToTP.apply(x)
        return F.linear(x, self.weight, self.bias)


# @endregion: col_linear


# @region: row_linear
class RowParallelLinear(nn.Module):
    """Z = Y B, with B split along input features: B = [B_0; ...; B_{tp-1}]."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        sequence_parallel: bool = False,
    ) -> None:
        super().__init__()
        ps = get_parallel_state()
        assert in_features % ps.tp.size == 0
        self.in_features_per_rank = in_features // ps.tp.size
        full = torch.empty(out_features, in_features)
        nn.init.kaiming_uniform_(full)
        self.weight = nn.Parameter(full.chunk(ps.tp.size, dim=1)[ps.tp.rank].clone())
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self.sequence_parallel = sequence_parallel
        if self.sequence_parallel and self.bias is not None:
            mark_tp_grad_sync(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.sequence_parallel:
            out = _ReduceScatterToSP.apply(F.linear(x, self.weight))
        else:
            out = _ReduceFromTP.apply(F.linear(x, self.weight))
        return out + self.bias if self.bias is not None else out


# @endregion: row_linear
# @endregion: tp_layers
