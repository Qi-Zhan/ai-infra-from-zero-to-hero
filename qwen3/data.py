"""Memory-mapped binary dataset and offline Qwen3 tokenization helper."""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Iterator
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np
import torch


# @region: memmap_dataset
class MemmapDataset:
    def __init__(self, bin_path: str | Path, dtype: np.dtype = np.uint32) -> None:
        self.path = Path(bin_path)
        self.data = np.memmap(self.path, dtype=dtype, mode="r")

    def __len__(self) -> int:
        return len(self.data)

    def get_batch(
        self,
        batch_size: int,
        seq_len: int,
        device: str | torch.device = "cpu",
        *,
        rng: np.random.RandomState | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_starts = len(self.data) - seq_len
        if num_starts <= 0:
            raise ValueError(
                f"Dataset too short ({len(self.data)} tokens) for seq_len={seq_len}"
            )
        sampler = np.random if rng is None else rng
        starts = sampler.randint(0, num_starts, size=batch_size)
        x = np.stack([self.data[s : s + seq_len] for s in starts]).astype(np.int64)
        y = np.stack([self.data[s + 1 : s + seq_len + 1] for s in starts]).astype(np.int64)
        return (
            torch.from_numpy(x).to(device, non_blocking=True),
            torch.from_numpy(y).to(device, non_blocking=True),
        )
# @endregion: memmap_dataset


def tokenize_texts_to_bin(
    texts: Iterable[str],
    output_bin: str | Path,
    tokenizer_name: str = "Qwen/Qwen3-0.6B",
) -> int:
    """Offline tokenizer prep: writes uint32 token IDs separated by EOS into a `.bin` file."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    eos_id = tokenizer.eos_token_id
    out_path = Path(output_bin)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    documents = iter(texts)
    count = 0
    output = NamedTemporaryFile(dir=out_path.parent, delete=False)
    temporary = Path(output.name)
    try:
        with output:
            while batch := list(islice(documents, 128)):
                encoded = tokenizer(batch, add_special_tokens=False, return_attention_mask=False)
                for ids in encoded.input_ids:
                    if eos_id is not None:
                        ids.append(eos_id)
                    output.write(np.asarray(ids, dtype=np.uint32).tobytes())
                    count += len(ids)
            if count == 0:
                raise ValueError("The corpus produced no tokens")
        temporary.replace(out_path)
    finally:
        temporary.unlink(missing_ok=True)
    return count


def read_documents(lines: Iterable[str]) -> Iterator[str]:
    """Read TinyStories documents separated by a line containing <|endoftext|>."""
    document: list[str] = []
    for line in lines:
        if line.strip() == "<|endoftext|>":
            if document:
                yield "".join(document)
                document.clear()
        else:
            document.append(line)
    if document:
        yield "".join(document)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Encode a TinyStories text split as uint32 tokens")
    parser.add_argument("input", type=Path, help="UTF-8 source text")
    parser.add_argument("output", type=Path, help="Destination .bin file")
    parser.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B", help="Model ID or local tokenizer directory")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("input and output must be different files")
    with args.input.open(encoding="utf-8") as source:
        count = tokenize_texts_to_bin(read_documents(source), args.output, args.tokenizer)
    print(f"{args.output}: {count:,} tokens ({count * 4:,} bytes)")
