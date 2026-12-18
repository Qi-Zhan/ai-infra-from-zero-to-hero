import torch
import torch.nn.functional as F

from qwen3.model import RMSNorm, RotaryEmbedding, SwiGLU

from .attention import AttentionMetadata
from .cuda_graph import DEFAULT_GRAPH_BS, DecodeCUDAGraphRunner
from .model import Qwen3ForCausalLM
from .scheduler import Scheduler
from .sequence import Sequence


def _sample_with_temp(logits: torch.Tensor, temps: torch.Tensor) -> torch.Tensor:
    probs = F.softmax(logits.float() / temps.clamp_min(1e-6).unsqueeze(-1), dim=-1)
    sampled = probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(dim=-1)
    return torch.where(temps <= 0.0, logits.argmax(dim=-1), sampled)


class LLMEngine:
    def __init__(
        self,
        model: Qwen3ForCausalLM,
        num_blocks: int,
        block_size: int = 256,
        max_num_seqs: int = 64,
        max_num_batched_tokens: int = 2048,
        eos_token_id: int | None = None,
        use_cuda_graph: bool = False,
        use_torch_compile: bool | None = None,
        graph_bs: tuple[int, ...] = DEFAULT_GRAPH_BS,
    ) -> None:
        self.model = model
        param = next(model.parameters())
        self.device = param.device
        cfg = model.cfg
        valid_bs = tuple(b for b in graph_bs if b <= max_num_seqs) or (max_num_seqs,)
        # Reserve trailing dummy blocks so every CUDA Graph padding slot gets a unique offset.
        num_dummy_blocks = (valid_bs[-1] + block_size - 1) // block_size if use_cuda_graph else 0
        total_blocks = num_blocks + num_dummy_blocks
        kv_shape = (
            cfg.num_hidden_layers,
            total_blocks,
            block_size,
            cfg.num_key_value_heads,
            cfg.head_dim,
        )
        self.k_cache = torch.empty(kv_shape, device=param.device, dtype=param.dtype)
        self.v_cache = torch.empty(kv_shape, device=param.device, dtype=param.dtype)
        model.bind_kv_cache(self.k_cache, self.v_cache)
        self.scheduler = Scheduler(
            num_blocks, block_size, max_num_seqs, max_num_batched_tokens, eos_token_id
        )
        self._next_seq_id = 0
        self.block_size = block_size
        enable_compile = use_cuda_graph if use_torch_compile is None else use_torch_compile
        self._sample_fn = _sample_with_temp
        if enable_compile:
            for mod in model.modules():
                if isinstance(mod, (RMSNorm, RotaryEmbedding, SwiGLU)):
                    mod.compile(dynamic=True)
            self._sample_fn = torch.compile(_sample_with_temp, dynamic=True)
        self.graph_runner: DecodeCUDAGraphRunner | None = None
        if use_cuda_graph:
            max_num_blocks = min(
                num_blocks,
                (cfg.max_position_embeddings + block_size - 1) // block_size,
            )
            self.graph_runner = DecodeCUDAGraphRunner(
                model,
                max_num_blocks=max_num_blocks,
                dummy_block_id=num_blocks,
                block_size=block_size,
                graph_bs=valid_bs,
            )

    def add_request(
        self,
        token_ids: list[int],
        max_tokens: int = 128,
        temperature: float = 0.0,
        ignore_eos: bool = False,
    ) -> Sequence:
        if not token_ids:
            raise ValueError("prompt token_ids must not be empty")
        self._next_seq_id += 1
        seq = Sequence(
            self._next_seq_id,
            token_ids,
            self.block_size,
            max_tokens,
            temperature,
            ignore_eos,
        )
        self.scheduler.add(seq)
        return seq

    def _prepare_inputs(
        self, scheduled: list[tuple[Sequence, int, list[int]]]
    ) -> tuple[torch.Tensor, torch.Tensor, AttentionMetadata]:
        input_ids: list[int] = []
        positions: list[int] = []
        slot_mapping: list[int] = []
        cu_seqlens_q = [0]
        seqused_k: list[int] = []
        last_token_indices: list[int] = []
        max_seqlen_q = 0
        max_seqlen_k = 0
        max_blocks = max(len(seq.block_table) for seq, _, _ in scheduled)
        block_table: list[list[int]] = []

        for seq, n, slots in scheduled:
            start = seq.num_cached_tokens
            input_ids.extend(seq.token_ids[start : start + n])
            positions.extend(range(start, start + n))
            slot_mapping.extend(slots)
            cu_seqlens_q.append(cu_seqlens_q[-1] + n)
            seqused_k.append(start + n)
            last_token_indices.append(cu_seqlens_q[-1] - 1)
            max_seqlen_q = max(max_seqlen_q, n)
            max_seqlen_k = max(max_seqlen_k, start + n)
            block_table.append(seq.block_table + [0] * (max_blocks - len(seq.block_table)))

        meta = AttentionMetadata(
            cu_seqlens_q=torch.tensor(cu_seqlens_q, dtype=torch.int32, device=self.device),
            max_seqlen_q=max_seqlen_q,
            seqused_k=torch.tensor(seqused_k, dtype=torch.int32, device=self.device),
            max_seqlen_k=max_seqlen_k,
            slot_mapping=torch.tensor(slot_mapping, dtype=torch.long, device=self.device),
            block_table=torch.tensor(block_table, dtype=torch.int32, device=self.device),
            last_token_indices=torch.tensor(
                last_token_indices, dtype=torch.long, device=self.device
            ),
        )
        return (
            torch.tensor(input_ids, dtype=torch.long, device=self.device),
            torch.tensor(positions, dtype=torch.long, device=self.device),
            meta,
        )

    def _sample(
        self, logits: torch.Tensor, scheduled: list[tuple[Sequence, int, list[int]]]
    ) -> list[int]:
        if all(seq.temperature <= 0.0 for seq, _, _ in scheduled):
            return logits.argmax(dim=-1).tolist()
        temps = torch.tensor(
            [seq.temperature for seq, _, _ in scheduled],
            dtype=torch.float32,
            device=logits.device,
        )
        return self._sample_fn(logits, temps).tolist()

    # @region: engine_step
    @torch.no_grad()
    def step(self) -> list[Sequence]:
        scheduled = self.scheduler.schedule()
        input_ids, positions, meta = self._prepare_inputs(scheduled)
        if self.graph_runner is not None and self.graph_runner.can_run(len(scheduled), meta):
            logits = self.graph_runner.run(input_ids, positions, meta)
        else:
            logits = self.model(input_ids, positions, meta)
        sampled = self._sample(logits, scheduled)
        return self.scheduler.postprocess(scheduled, sampled)

    # @endregion: engine_step

    def generate(
        self,
        prompts: list[list[int]],
        max_tokens: int = 128,
        temperature: float = 0.0,
        ignore_eos: bool = False,
    ) -> list[list[int]]:
        seqs = [self.add_request(p, max_tokens, temperature, ignore_eos) for p in prompts]
        while not self.scheduler.is_finished():
            self.step()
        return [s.token_ids[s.num_prompt_tokens :] for s in seqs]
