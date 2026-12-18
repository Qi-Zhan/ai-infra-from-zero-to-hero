from bisect import bisect_left

import torch

from .attention import AttentionMetadata, flash_attn_with_kvcache
from .model import Qwen3ForCausalLM

DEFAULT_GRAPH_BS = (1, 2, 4, 8, 16, 32, 64, 128, 256)


# @region: cuda_graph
class DecodeCUDAGraphRunner:
    """Capture and replay static CUDA Graphs for pure-Decode steps (max_seqlen_q == 1)."""

    def __init__(
        self,
        model: Qwen3ForCausalLM,
        *,
        max_num_blocks: int,
        dummy_block_id: int,
        block_size: int,
        graph_bs: tuple[int, ...] = DEFAULT_GRAPH_BS,
    ) -> None:
        param = next(model.parameters())
        device = param.device
        if device.type != "cuda":
            raise RuntimeError("DecodeCUDAGraphRunner requires a CUDA device")
        if flash_attn_with_kvcache is None:
            raise RuntimeError(
                "DecodeCUDAGraphRunner requires flash-attn (flash_attn_with_kvcache)"
            )

        self.model = model
        self.device = device
        self.block_size = block_size
        self.graph_bs = tuple(sorted(graph_bs))
        self.max_bs = self.graph_bs[-1]
        self.dummy_block_id = dummy_block_id
        # Give each padding slot a distinct offset inside the trailing dummy block(s)
        # so index_put_ never hits undefined duplicate-index writes.
        self.dummy_slots = torch.arange(
            dummy_block_id * block_size,
            dummy_block_id * block_size + self.max_bs,
            dtype=torch.long,
            device=device,
        )

        # Pre-allocate fixed-address static I/O buffers shared by all captured graphs.
        self.input_ids = torch.zeros(self.max_bs, dtype=torch.long, device=device)
        self.positions = torch.zeros(self.max_bs, dtype=torch.long, device=device)
        self.slot_mapping = self.dummy_slots.clone()
        self.seqused_k = torch.ones(self.max_bs, dtype=torch.int32, device=device)
        self.block_table = torch.full(
            (self.max_bs, max_num_blocks), dummy_block_id, dtype=torch.int32, device=device
        )
        self.cu_seqlens_q = torch.arange(self.max_bs + 1, dtype=torch.int32, device=device)
        self.last_token_indices = torch.arange(self.max_bs, dtype=torch.long, device=device)
        self.logits = torch.empty(
            (self.max_bs, model.cfg.vocab_size), dtype=param.dtype, device=device
        )

        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.graph_pool = None
        self._capture_all()

    def _make_meta(self, bs: int) -> AttentionMetadata:
        return AttentionMetadata(
            cu_seqlens_q=self.cu_seqlens_q[: bs + 1],
            max_seqlen_q=1,
            seqused_k=self.seqused_k[:bs],
            max_seqlen_k=self.block_table.size(1) * self.block_size,
            slot_mapping=self.slot_mapping[:bs],
            block_table=self.block_table[:bs],
            last_token_indices=self.last_token_indices[:bs],
        )

    # @region: cuda_graph_core
    @torch.inference_mode()
    def _capture_all(self) -> None:
        # Warmup eager execution to initialize cuBLAS / FlashAttention workspaces.
        max_meta = self._make_meta(self.max_bs)
        for _ in range(2):
            self.model(self.input_ids, self.positions, max_meta)
        torch.cuda.synchronize(self.device)

        # Capture descending so every smaller bucket reuses the largest graph's memory pool.
        for bs in reversed(self.graph_bs):
            meta = self._make_meta(bs)
            # Warm up each bucket so torch.compile finishes specialization outside capture.
            self.model(self.input_ids[:bs], self.positions[:bs], meta)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.graph_pool):
                out = self.model(self.input_ids[:bs], self.positions[:bs], meta)
                self.logits[:bs].copy_(out)
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
        torch.cuda.synchronize(self.device)

    def can_run(self, bsz: int, meta: AttentionMetadata) -> bool:
        return meta.max_seqlen_q == 1 and bsz <= self.max_bs

    @torch.inference_mode()
    def run(
        self, input_ids: torch.Tensor, positions: torch.Tensor, meta: AttentionMetadata
    ) -> torch.Tensor:
        bsz = input_ids.size(0)
        bs = self.graph_bs[bisect_left(self.graph_bs, bsz)]
        cols = meta.block_table.size(1)

        # Copy live requests into [:bsz]; pad [bsz:bs] onto the dedicated dummy block.
        self.input_ids[:bsz].copy_(input_ids)
        self.positions[:bsz].copy_(positions)
        self.slot_mapping[:bsz].copy_(meta.slot_mapping)
        self.seqused_k[:bsz].copy_(meta.seqused_k)
        self.block_table[:bsz, :cols].copy_(meta.block_table)
        if bsz < bs:
            self.positions[bsz:bs].zero_()
            self.slot_mapping[bsz:bs].copy_(self.dummy_slots[bsz:bs])
            self.seqused_k[bsz:bs].fill_(1)
            self.block_table[bsz:bs, 0].fill_(self.dummy_block_id)

        self.graphs[bs].replay()
        return self.logits[:bsz]

    # @endregion: cuda_graph_core


# @endregion: cuda_graph
