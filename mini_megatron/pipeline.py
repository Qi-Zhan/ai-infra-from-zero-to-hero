from collections import deque
from collections.abc import Callable

import torch
import torch.distributed as dist
import torch.nn as nn

from .parallel_state import get_parallel_state


def _send_forward(tensor: torch.Tensor) -> None:
    dist.send(tensor.contiguous(), dst=get_parallel_state().pp_next_rank)


def _recv_forward(shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    buf = torch.empty(shape, dtype=dtype, device=device)
    dist.recv(buf, src=get_parallel_state().pp_prev_rank)
    return buf


def _send_backward(grad: torch.Tensor) -> None:
    dist.send(grad.contiguous(), dst=get_parallel_state().pp_prev_rank)


def _recv_backward(
    shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    buf = torch.empty(shape, dtype=dtype, device=device)
    dist.recv(buf, src=get_parallel_state().pp_next_rank)
    return buf


def _send_forward_recv_backward(
    tensor: torch.Tensor,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device | str,
) -> torch.Tensor:
    ps = get_parallel_state()
    grad_buf = torch.empty(shape, dtype=dtype, device=device)
    reqs = dist.batch_isend_irecv(
        [
            dist.P2POp(dist.isend, tensor.contiguous(), ps.pp_next_rank),
            dist.P2POp(dist.irecv, grad_buf, ps.pp_next_rank),
        ]
    )
    for req in reqs:
        req.wait()
    return grad_buf


def _send_backward_recv_forward(
    grad: torch.Tensor,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device | str,
) -> torch.Tensor:
    ps = get_parallel_state()
    act_buf = torch.empty(shape, dtype=dtype, device=device)
    reqs = dist.batch_isend_irecv(
        [
            dist.P2POp(dist.isend, grad.contiguous(), ps.pp_prev_rank),
            dist.P2POp(dist.irecv, act_buf, ps.pp_prev_rank),
        ]
    )
    for req in reqs:
        req.wait()
    return act_buf


# @region: gpipe
def run_gpipe(
    stage_module: nn.Module,
    microbatches: list[tuple[torch.Tensor, torch.Tensor]],
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    *,
    tensor_shape: tuple[int, ...],
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> torch.Tensor | None:
    ps = get_parallel_state()
    num_mbs = len(microbatches)

    # @region: gpipe_fwd
    def _forward_step(m):
        inp = (
            microbatches[m][0]
            if ps.is_pp_first_stage
            else _recv_forward(tensor_shape, dtype, device).requires_grad_(True)
        )
        out = stage_module(inp)
        if ps.is_pp_last_stage:
            loss = loss_fn(out, microbatches[m][1]) / num_mbs
            return (inp, loss)
        _send_forward(out.detach())
        return (inp, out)

    # @endregion: gpipe_fwd

    # @region: gpipe_bwd
    def _backward_step(inp, out_or_loss):
        if ps.is_pp_last_stage:
            out_or_loss.backward()
        else:
            grad_out = _recv_backward(tensor_shape, dtype, device)
            out_or_loss.backward(grad_out)
        if not ps.is_pp_first_stage:
            _send_backward(inp.grad)

    # @endregion: gpipe_bwd

    # @region: gpipe_loop
    saved = [_forward_step(m) for m in range(num_mbs)]
    for inp, out_or_loss in saved:
        _backward_step(inp, out_or_loss)
    return (
        torch.stack([s[1].detach().float() for s in saved]).sum() if ps.is_pp_last_stage else None
    )
    # @endregion: gpipe_loop


# @endregion: gpipe


def run_1f1b(
    stage_module: nn.Module,
    microbatches: list[tuple[torch.Tensor, torch.Tensor]],
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    *,
    tensor_shape: tuple[int, ...],
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> torch.Tensor | None:
    """Synchronous 1F1B schedule: warmup (P - 1 - rank) F -> steady 1F1B -> cooldown B."""
    ps = get_parallel_state()
    num_mbs = len(microbatches)
    num_warmup = min(ps.pp.size - 1 - ps.pp.rank, num_mbs)
    num_steady = num_mbs - num_warmup

    queue: deque[tuple[torch.Tensor, torch.Tensor]] = deque()
    total_loss = (
        torch.zeros((), dtype=torch.float32, device=device) if ps.is_pp_last_stage else None
    )

    def _run_fwd(inp: torch.Tensor, m: int) -> torch.Tensor:
        out = stage_module(inp)
        if ps.is_pp_last_stage:
            loss = loss_fn(out, microbatches[m][1]) / num_mbs
            total_loss.add_(loss.detach().float())
            queue.append((inp, loss))
            return loss
        queue.append((inp, out))
        return out

    # 1. Warmup: pure forward pass to fill the pipeline
    for m in range(num_warmup):
        inp = (
            microbatches[m][0]
            if ps.is_pp_first_stage
            else _recv_forward(tensor_shape, dtype, device).requires_grad_(True)
        )
        out = _run_fwd(inp, m)
        if not ps.is_pp_last_stage:
            _send_forward(out.detach())

    # 2. Steady state: 1F followed by 1B using paired batch_isend_irecv to prevent deadlocks
    if num_steady > 0:
        inp = (
            microbatches[num_warmup][0]
            if ps.is_pp_first_stage
            else _recv_forward(tensor_shape, dtype, device).requires_grad_(True)
        )
        for i in range(num_steady):
            m = num_warmup + i
            out = _run_fwd(inp, m)

            grad_out = (
                None
                if ps.is_pp_last_stage
                else _send_forward_recv_backward(out.detach(), tensor_shape, dtype, device)
            )

            old_inp, old_out = queue.popleft()
            if ps.is_pp_last_stage:
                old_out.backward()
            else:
                old_out.backward(grad_out)

            is_last_steady = i == num_steady - 1
            if is_last_steady:
                if not ps.is_pp_first_stage:
                    _send_backward(old_inp.grad)
            else:
                if ps.is_pp_first_stage:
                    inp = microbatches[m + 1][0]
                else:
                    inp = _send_backward_recv_forward(
                        old_inp.grad, tensor_shape, dtype, device
                    ).requires_grad_(True)

    # 3. Cooldown: drain remaining backwards in FIFO order
    for _ in range(num_warmup):
        old_inp, old_out = queue.popleft()
        if ps.is_pp_last_stage:
            old_out.backward()
        else:
            grad_out = _recv_backward(tensor_shape, dtype, device)
            old_out.backward(grad_out)
        if not ps.is_pp_first_stage:
            _send_backward(old_inp.grad)

    assert not queue
    return total_loss
