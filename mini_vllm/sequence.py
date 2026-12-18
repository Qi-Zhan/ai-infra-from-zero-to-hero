from enum import Enum, auto


class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class Sequence:
    def __init__(
        self,
        seq_id: int,
        token_ids: list[int],
        block_size: int = 256,
        max_tokens: int = 128,
        temperature: float = 0.0,
        ignore_eos: bool = False,
    ):
        self.seq_id = seq_id
        self.status = SequenceStatus.WAITING
        self.token_ids = list(token_ids)
        self.num_prompt_tokens = len(token_ids)
        self.num_cached_tokens = 0
        self.block_size = block_size
        self.block_table: list[int] = []
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.ignore_eos = ignore_eos

    def __len__(self):
        return len(self.token_ids)

    @property
    def num_completion_tokens(self):
        return len(self.token_ids) - self.num_prompt_tokens

    @property
    def num_uncomputed_tokens(self):
        return len(self.token_ids) - self.num_cached_tokens

    def block(self, i):
        return self.token_ids[i * self.block_size : (i + 1) * self.block_size]

    def append_token(self, token_id):
        self.token_ids.append(token_id)
