from collections import deque

from .sequence import Sequence


class Block:
    def __init__(self, block_id: int) -> None:
        self.block_id = block_id
        self.ref_count = 0
        self.hash: int = -1
        self.token_ids: list[int] = []


# @region: block_manager
class BlockManager:
    def __init__(self, num_blocks: int, block_size: int) -> None:
        self.block_size = block_size
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = {}
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix_hash: int = -1) -> int:
        return hash((prefix_hash, tuple(token_ids)))

    # @region: match_prefix
    def match_prefix(self, seq: Sequence) -> int:
        max_block = (len(seq) - 1) // self.block_size
        h = -1
        for i in range(max_block):
            tokens_id = seq.block(i)
            h = self.compute_hash(tokens_id, h)
            block_id = self.hash_to_block_id.get(h)
            if block_id is None or self.blocks[block_id].token_ids != tokens_id:
                break
            seq.block_table.append(block_id)
            seq.num_cached_tokens += self.block_size
            block = self.blocks[block_id]
            if block.ref_count == 0:
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)
            block.ref_count += 1
        return seq.num_cached_tokens

    # @endregion: match_prefix

    def _needed_blocks(self, seq: Sequence, num_new_tokens: int) -> int:
        total_tokens = seq.num_cached_tokens + num_new_tokens
        total_blocks = (total_tokens + self.block_size - 1) // self.block_size
        return max(0, total_blocks - len(seq.block_table))

    def can_allocate(self, seq: Sequence, num_new_tokens: int) -> bool:
        return len(self.free_block_ids) >= self._needed_blocks(seq, num_new_tokens)

    def allocate_slots(self, seq: Sequence, num_new_tokens: int) -> list[int]:
        for _ in range(self._needed_blocks(seq, num_new_tokens)):
            block_id = self.free_block_ids.popleft()
            block = self.blocks[block_id]
            if block.hash != -1:
                if self.hash_to_block_id.get(block.hash) == block_id:
                    del self.hash_to_block_id[block.hash]
                block.hash = -1
                block.token_ids = []
            block.ref_count = 1
            self.used_block_ids.add(block_id)
            seq.block_table.append(block_id)

        return [
            seq.block_table[pos // self.block_size] * self.block_size + (pos % self.block_size)
            for pos in range(seq.num_cached_tokens, seq.num_cached_tokens + num_new_tokens)
        ]

    def commit_blocks(self, seq: Sequence, num_computed_tokens: int) -> None:
        seq.num_cached_tokens += num_computed_tokens
        num_full_blocks = seq.num_cached_tokens // self.block_size
        h = -1
        for i in range(num_full_blocks):
            block_id = seq.block_table[i]
            block = self.blocks[block_id]
            if block.hash != -1:
                h = block.hash
                continue
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block.hash = h
            block.token_ids = list(token_ids)
            self.hash_to_block_id[h] = block_id

    def free(self, seq: Sequence) -> None:
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self.used_block_ids.remove(block_id)
                self.free_block_ids.append(block_id)
        seq.block_table.clear()
        seq.num_cached_tokens = 0


# @endregion: block_manager
