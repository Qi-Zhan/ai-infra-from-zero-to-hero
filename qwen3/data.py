"""Memory-mapped binary dataset and offline Qwen3 tokenization helper."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_starts = len(self.data) - seq_len
        if num_starts <= 0:
            raise ValueError(
                f"Dataset too short ({len(self.data)} tokens) for seq_len={seq_len}"
            )
        starts = np.random.randint(0, num_starts, size=(batch_size,))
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
    all_ids: list[int] = []

    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        all_ids.extend(ids)
        if eos_id is not None:
            all_ids.append(eos_id)

    arr = np.asarray(all_ids, dtype=np.uint32)
    out_path = Path(output_bin)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr.tofile(out_path)
    return len(arr)
