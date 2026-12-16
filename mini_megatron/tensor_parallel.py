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


# @region: tp_grad_sync
def mark_tp_grad_sync(module):
    """Mark a replicated parameter whose grad is partial across TP ranks."""
    if isinstance(module, nn.Parameter):
        module._tp_grad_sync = True
    else:
        for p in module.parameters():
            p._tp_grad_sync = True
    return module


@torch.no_grad()
def sync_replicated_tp_grads(params: Iterable[nn.Parameter]) -> None:
    """AllReduce(SUM) grads of replicated params that consumed TP/SP-sharded activations."""
    tp = get_parallel_state().tp
    if tp.size == 1:
        return
    for p in params:
        if getattr(p, "_tp_grad_sync", False) and p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, group=tp.group)


# @endregion: tp_grad_sync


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
        # @region: col_shard
        full = torch.empty(out_features, in_features)
        nn.init.kaiming_uniform_(full)
        self.weight = nn.Parameter(full.chunk(ps.tp.size, dim=0)[ps.tp.rank].clone())
        # @endregion: col_shard
        self.bias = nn.Parameter(torch.zeros(self.out_features_per_rank)) if bias else None
        self.sequence_parallel = sequence_parallel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.sequence_parallel:
            x = _GatherFromSP.apply(x)
        else:
            x = _CopyToTP.apply(x)
        # @region: col_matmul
        return F.linear(x, self.weight, self.bias)
        # @endregion: col_matmul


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
        # @region: row_shard
        full = torch.empty(out_features, in_features)
        nn.init.kaiming_uniform_(full)
        self.weight = nn.Parameter(full.chunk(ps.tp.size, dim=1)[ps.tp.rank].clone())
        # @endregion: row_shard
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


class VocabParallelEmbedding(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        sequence_parallel: bool = False,
    ):
        super().__init__()
        tp = get_parallel_state().tp
        assert vocab_size % tp.size == 0

        self.sequence_parallel = sequence_parallel

        self.vocab_size_per_rank = vocab_size // tp.size
        self.vocab_start = self.vocab_size_per_rank * tp.rank
        self.vocab_end = self.vocab_size_per_rank * (tp.rank + 1)

        full = torch.empty(vocab_size, hidden_size)
        nn.init.normal_(full, mean=0.0, std=0.02)
        self.weight = nn.Parameter(full.chunk(tp.size, dim=0)[tp.rank].clone())

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # input_ids: [B, S]

        mask = (input_ids < self.vocab_start) | (input_ids >= self.vocab_end)
        local_ids = input_ids - self.vocab_start
        local_ids = local_ids.masked_fill(mask, 0)
        out = F.embedding(local_ids, self.weight)
        out = out.masked_fill(mask.unsqueeze(-1), 0.0)
        if self.sequence_parallel:
            return _ReduceScatterToSP.apply(out)
        else:
            return _ReduceFromTP.apply(out)


class _VocabParallelCrossEntropy(torch.autograd.Function):
    """Cross-entropy over vocab-sharded logits [B, S, V/tp]; assumes targets in [0, V)."""

    @staticmethod
    def forward(ctx, logits: torch.Tensor, targets: torch.Tensor):
        # logits: [B, S, V/tp], targets: [B, S]
        tp = get_parallel_state().tp
        vocab_size = logits.size(-1)
        start = tp.rank * vocab_size
        end = start + vocab_size

        # 1. Global maximum for numerical stability
        x = logits.float()
        max_logits = x.amax(dim=-1)
        if tp.size > 1:
            dist.all_reduce(max_logits, op=dist.ReduceOp.MAX, group=tp.group)
        shifted = x - max_logits.unsqueeze(-1)

        # 2. Extract target logits from the owning rank
        mask = (targets < start) | (targets >= end)
        local_ids = (targets - start).masked_fill(mask, 0).unsqueeze(-1)
        target = shifted.gather(-1, local_ids).squeeze(-1)
        target.masked_fill_(mask, 0.0)

        # 3. Global softmax denominator and target logits
        exp_logits = shifted.exp_()
        stats = torch.stack((exp_logits.sum(dim=-1), target))

        if tp.size > 1:
            dist.all_reduce(stats, op=dist.ReduceOp.SUM, group=tp.group)

        sum_exp, target = stats.unbind(0)

        # 4. Save local softmax probabilities for backward
        probs = exp_logits.div_(sum_exp.unsqueeze(-1))
        ctx.save_for_backward(probs, local_ids, mask)
        ctx.dtype = logits.dtype

        return sum_exp.log() - target

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        probs, local_ids, mask = ctx.saved_tensors

        # dlogits = softmax(logits) - one_hot(target)
        grad = probs.clone()
        correction = (~mask).float().unsqueeze(-1)
        grad.scatter_add_(-1, local_ids, -correction)
        grad.mul_(grad_output.unsqueeze(-1))

        return grad.to(ctx.dtype), None


class VocabParallelCrossEntropy(nn.Module):
    def forward(self, logits: torch.Tensor, targets: torch.Tensor):
        return _VocabParallelCrossEntropy.apply(logits, targets).mean()
