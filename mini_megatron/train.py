"""Mini-Megatron 3D (DP x PP x TP) pretraining 
    uv run torchrun --nproc_per_node=8 -m mini_megatron.train \
        --data data/train.bin --model tiny --dp 2 --pp 2 --tp 2
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn

from qwen3 import Qwen3Config
from qwen3.data import MemmapDataset
from qwen3.ops import cosine_lr_schedule
from qwen3.optim import AdamW

from .model import ParallelQwen3Stage
from .parallel_state import destroy_parallel, get_parallel_state, init_parallel
from .pipeline import run_1f1b
from .tensor_parallel import VocabParallelCrossEntropy, sync_replicated_tp_grads
from .zero import ZeroOptimizer


def build(cfg: Qwen3Config, args, device: torch.device | str) -> tuple[nn.Module, ZeroOptimizer]:
    # DP replicas and TP shards share a full-weight initialization within each PP stage.
    torch.manual_seed(args.seed + get_parallel_state().pp.rank)
    model = ParallelQwen3Stage(cfg, sequence_parallel=args.sequence_parallel).to(device)
    sharded = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    replicated = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    param_groups = [
        {"params": sharded, "weight_decay": args.weight_decay, "tp_replicated": False},
        {"params": replicated, "weight_decay": 0.0, "tp_replicated": True},
    ]
    optimizer = ZeroOptimizer(param_groups, AdamW, lr=args.max_lr)
    return model, optimizer


def get_microbatches(
    dataset: MemmapDataset, step, args, device
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    ps = get_parallel_state()
    rng = np.random.RandomState((args.seed, step, ps.dp.rank))
    return [
        dataset.get_batch(args.micro_batch_size, args.seq_len, device, rng=rng)
        for _ in range(args.num_microbatches)
    ]


def finalize_grads(
    stage: nn.Module,
) -> None:
    sync_replicated_tp_grads(stage.parameters())


# @region: train_step
def train_step(
    stage: nn.Module,
    optimizer: ZeroOptimizer,
    microbatches: list[tuple[torch.Tensor, torch.Tensor]],
    cfg: Qwen3Config,
    args: argparse.Namespace,
    device: torch.device | str,
    *,
    use_bf16: bool = False,
) -> torch.Tensor | None:
    ps = get_parallel_state()
    optimizer.zero_grad()
    # @region: step_shape
    comm_dtype = torch.bfloat16 if use_bf16 else torch.float32
    tensor_shape = (
        args.micro_batch_size,
        args.seq_len // (ps.tp.size if args.sequence_parallel else 1),
        cfg.hidden_size,
    )
    # @endregion: step_shape
    # @region: step_1f1b
    device_type = torch.device(device).type
    with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=use_bf16):
        loss = run_1f1b(
            stage,
            microbatches,
            loss_fn=VocabParallelCrossEntropy(),
            tensor_shape=tensor_shape,
            dtype=comm_dtype,
            device=device,
        )
    # @endregion: step_1f1b
    # @region: step_opt
    finalize_grads(stage)
    optimizer.step(max_grad_norm=args.max_grad_norm)
    # @endregion: step_opt
    if loss is not None and ps.dp.size > 1:
        dist.all_reduce(loss, op=dist.ReduceOp.SUM, group=ps.dp.group)
        loss.div_(ps.dp.size)
    return loss


# @endregion: train_step


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Mini-Megatron 3D-parallel trainer")
    p.add_argument("--data", required=True, help="Path to uint32 .bin token file")
    p.add_argument("--model", choices=["tiny", "0.6b", "8b"], default="tiny")

    g = p.add_argument_group("parallelism")
    g.add_argument("--dp", type=int, default=1)
    g.add_argument("--pp", type=int, default=1)
    g.add_argument("--tp", type=int, default=1)
    g.add_argument("--sequence-parallel", action="store_true")

    g = p.add_argument_group("batch")
    g.add_argument("--micro-batch-size", type=int, default=2, help="Samples per micro-batch")
    g.add_argument("--num-microbatches", type=int, default=8, help="Micro-batches per step (M)")
    g.add_argument("--seq-len", type=int, default=256)

    g = p.add_argument_group("optimization")
    g.add_argument("--steps", type=int, default=100)
    g.add_argument("--max-lr", type=float, default=3e-4)
    g.add_argument("--min-lr", type=float, default=3e-5)
    g.add_argument("--warmup-steps", type=int, default=10)
    g.add_argument("--max-grad-norm", type=float, default=1.0)
    g.add_argument("--weight-decay", type=float, default=0.1)
    g.add_argument("--no-bf16", action="store_true", help="Disable BF16 autocast on CUDA")

    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--log-interval", type=int, default=10)
    args = p.parse_args()

    if args.sequence_parallel and args.tp == 1:
        p.error("--sequence-parallel requires --tp > 1")
    if args.seq_len % args.tp != 0 and args.sequence_parallel:
        p.error("--seq-len must be divisible by --tp under sequence parallelism")
    return args


def tiny_config() -> Qwen3Config:
    """A few-M-parameter Qwen3 for CPU debugging (real vocab, so real token data still works)."""
    return Qwen3Config(
        hidden_size=128,
        intermediate_size=384,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        tie_word_embeddings=False,
    )


def setup_distributed() -> torch.device:
    """Init the default process group from torchrun's env vars and pick this rank's device."""
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        backend = "nccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"
    dist.init_process_group(backend=backend)
    return device


def is_logging_rank() -> bool:
    """Only the last PP stage owns the loss; pick one representative among its DP x TP peers."""
    ps = get_parallel_state()
    return ps.is_pp_last_stage and ps.dp.rank == 0 and ps.tp.rank == 0


def log(msg: str) -> None:
    if is_logging_rank():
        print(msg, flush=True)


def set_lr(optimizer: ZeroOptimizer, lr: float) -> None:
    for group in optimizer.inner_optimizer.param_groups:
        group["lr"] = lr


def main() -> None:
    args = parse_args()
    device = setup_distributed()
    try:
        init_parallel(dp_size=args.dp, pp_size=args.pp, tp_size=args.tp)
        ps = get_parallel_state()

        model_configs = {
            "tiny": tiny_config,
            "0.6b": Qwen3Config.qwen3_0_6b,
            "8b": Qwen3Config.qwen3_8b,
        }
        cfg = model_configs[args.model]()
        cfg.tie_word_embeddings = False
        dataset = MemmapDataset(args.data)
        stage, optimizer = build(cfg, args, device)
        use_bf16 = device.type == "cuda" and not args.no_bf16

        log(
            f"world={ps.world_size} | dp={args.dp} pp={args.pp} tp={args.tp} "
            f"sp={args.sequence_parallel} | M={args.num_microbatches} "
            f"mbs={args.micro_batch_size} seq={args.seq_len} | "
            f"bf16={use_bf16} | device={device}"
        )

        t0 = time.perf_counter()
        for step in range(1, args.steps + 1):
            lr = cosine_lr_schedule(
                step - 1, args.max_lr, args.min_lr, args.warmup_steps, args.steps
            )
            set_lr(optimizer, lr)

            microbatches = get_microbatches(dataset, step, args, device)
            loss = train_step(stage, optimizer, microbatches, cfg, args, device, use_bf16=use_bf16)

            if loss is not None and (step == 1 or step % args.log_interval == 0):
                dt = time.perf_counter() - t0
                log(f"step={step:4d} | loss={loss.item():.4f} | lr={lr:.2e} | {dt:.1f}s")
    finally:
        destroy_parallel()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
