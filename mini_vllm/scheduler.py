from collections import deque

from .block_manager import BlockManager
from .sequence import Sequence, SequenceStatus


class Scheduler:
    def __init__(
        self,
        num_blocks: int,
        block_size: int = 256,
        max_num_seqs: int = 64,
        max_num_batched_tokens: int = 2048,
        eos_token_id: int | None = None,
    ) -> None:
        self.block_manager = BlockManager(num_blocks, block_size)
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.eos_token_id = eos_token_id
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    def add(self, seq: Sequence) -> None:
        if seq.max_tokens <= 0:
            seq.status = SequenceStatus.FINISHED
            return
        self.waiting.append(seq)

    def is_finished(self) -> bool:
        return not self.running and not self.waiting

    def _preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        self.block_manager.free(seq)
        self.waiting.appendleft(seq)

    # @region: scheduler_schedule
    def schedule(self) -> list[tuple[Sequence, int, list[int]]]:
        """Return [(seq, num_scheduled_tokens, slot_mapping), ...]。"""
        scheduled = []
        token_budget = self.max_num_batched_tokens
        preempted = False
        # handle running first
        while self.running and token_budget > 0:
            seq = self.running.popleft()
            n = min(seq.num_uncomputed_tokens, token_budget)
            while not self.block_manager.can_allocate(seq, n):
                preempted = True
                if self.running:
                    self._preempt(self.running.pop())
                else:
                    self._preempt(seq)
                    break
            else:
                slots = self.block_manager.allocate_slots(seq, n)
                scheduled.append((seq, n, slots))
                token_budget -= n
        self.running.extendleft(reversed([seq for seq, _, _ in scheduled]))
        # handle waiting
        while (
            (not preempted or not scheduled)
            and self.waiting
            and token_budget > 0
            and len(self.running) < self.max_num_seqs
        ):
            seq = self.waiting.popleft()
            self.block_manager.match_prefix(seq)
            n = min(seq.num_uncomputed_tokens, token_budget)
            if self.block_manager.can_allocate(seq, n):
                seq.status = SequenceStatus.RUNNING
                slots = self.block_manager.allocate_slots(seq, n)
                self.running.append(seq)
                scheduled.append((seq, n, slots))
                token_budget -= n
            else:
                self.block_manager.free(seq)
                self.waiting.appendleft(seq)
                break
        if not scheduled and (self.running or self.waiting):
            capacity = len(self.block_manager.blocks) * self.block_manager.block_size
            raise RuntimeError(
                f"KV cache capacity ({capacity} tokens) is too small to schedule a single request."
            )
        return scheduled

    # @endregion: scheduler_schedule

    def postprocess(
        self,
        scheduled: list[tuple[Sequence, int, list[int]]],
        sampled_token_ids: list[int],
    ) -> list[Sequence]:
        finished = []
        for (seq, n, _), token_id in zip(scheduled, sampled_token_ids):
            self.block_manager.commit_blocks(seq, n)
            if seq.num_uncomputed_tokens == 0:  # decode
                hit_eos = not seq.ignore_eos and token_id == self.eos_token_id
                if not hit_eos:
                    seq.append_token(token_id)
                if hit_eos or seq.num_completion_tokens >= seq.max_tokens:
                    seq.status = SequenceStatus.FINISHED
                    self.running.remove(seq)
                    self.block_manager.free(seq)
                    finished.append(seq)
        return finished
