"""Single-GPU baseline training loop for Chapter 01."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from .config import Qwen3Config
from .data import MemmapDataset
from .model import Qwen3Model
from .ops import clip_grad_norm, cosine_lr_schedule, cross_entropy
from .optim import AdamW


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        },
        out,
    )


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
) -> int:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return int(ckpt["step"])


# @region: train_step
def train_step(
    model: Qwen3Model,
    optimizer: AdamW,
    dataset: MemmapDataset,
    batch_size: int,
    seq_len: int,
    grad_accum_steps: int,
    max_grad_norm: float,
    lr: float,
    device: str,
    use_bf16: bool = True,
) -> tuple[float, float]:
    for group in optimizer.param_groups:
        group["lr"] = lr

    optimizer.zero_grad(set_to_none=True)
    device_type = "cuda" if device.startswith("cuda") else "cpu"
    accum_loss = 0.0

    for _ in range(grad_accum_steps):
        x, y = dataset.get_batch(batch_size, seq_len, device)
        with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(x)
            loss = cross_entropy(logits, y) / grad_accum_steps
        loss.backward()
        accum_loss += float(loss.item())

    grad_norm = clip_grad_norm(model.parameters(), max_grad_norm)
    optimizer.step()
    return accum_loss, grad_norm


# @endregion: train_step


@torch.inference_mode()
def validation_loss(
    model: Qwen3Model,
    batches: list[tuple[torch.Tensor, torch.Tensor]],
    device: str,
    use_bf16: bool,
) -> float:
    was_training = model.training
    model.eval()
    try:
        with torch.amp.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=use_bf16):
            losses = [cross_entropy(model(x.to(device)), y.to(device)) for x, y in batches]
        return torch.stack(losses).mean().item()
    finally:
        model.train(was_training)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ch01 Single-GPU Trainer")
    parser.add_argument("--data", required=True, help="Path to uint32 .bin token file")
    parser.add_argument("--val-data", help="Path to a held-out uint32 token file")
    parser.add_argument(
        "--eval-interval", type=int, default=100, help="Optimizer steps between validations"
    )
    parser.add_argument(
        "--eval-batches", type=int, default=8, help="Number of fixed validation batches"
    )
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--max-lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--save-path", default="checkpoints/qwen3_0_6b.pt")
    args = parser.parse_args()
    if args.val_data and (args.eval_interval < 1 or args.eval_batches < 1):
        parser.error("--eval-interval and --eval-batches must both be positive")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda"
    cfg = Qwen3Config.qwen3_0_6b()

    dataset = MemmapDataset(args.data)
    model = Qwen3Model(cfg).to(device)
    optimizer = AdamW(model.parameters(), lr=args.max_lr)

    valid_batches = []
    if args.val_data:
        valid_dataset = MemmapDataset(args.val_data)
        rng = np.random.RandomState(42)
        valid_batches = [
            valid_dataset.get_batch(args.batch_size, args.seq_len, rng=rng)
            for _ in range(args.eval_batches)
        ]
        initial_loss = validation_loss(model, valid_batches, device, use_bf16)
        print(f"step={0:4d} | val_loss={initial_loss:.4f}")

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        lr = cosine_lr_schedule(step - 1, args.max_lr, args.min_lr, args.warmup_steps, args.steps)
        loss, grad_norm = train_step(
            model=model,
            optimizer=optimizer,
            dataset=dataset,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            grad_accum_steps=args.grad_accum,
            max_grad_norm=args.max_grad_norm,
            lr=lr,
            device=device,
            use_bf16=use_bf16,
        )
        if step == 1 or step % 10 == 0 or step == args.steps:
            dt = time.perf_counter() - t0
            mem_str = (
                f" | peak_mem={torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB"
                if device == "cuda"
                else ""
            )
            print(
                f"step={step:4d} | loss={loss:.4f} | lr={lr:.2e} | grad_norm={grad_norm:.2f} | {dt:.1f}s{mem_str}"
            )

        if valid_batches and (step % args.eval_interval == 0 or step == args.steps):
            val_loss = validation_loss(model, valid_batches, device, use_bf16)
            print(f"step={step:4d} | val_loss={val_loss:.4f}")

    save_checkpoint(args.save_path, model, optimizer, args.steps)


if __name__ == "__main__":
    main()
