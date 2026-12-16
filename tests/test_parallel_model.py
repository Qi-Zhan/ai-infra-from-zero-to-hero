"""Compare a full Qwen3 checkpoint with its pipeline and tensor parallel shards."""

from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from mini_megatron.model import ParallelQwen3Stage
from mini_megatron.parallel_state import destroy_parallel, init_parallel
from mini_megatron.pipeline import run_1f1b
from mini_megatron.tensor_parallel import VocabParallelCrossEntropy, sync_replicated_tp_grads
from qwen3.config import Qwen3Config
from qwen3.model import Qwen3Model


def _check_stage(rank, pp, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2 * pp, timeout=timedelta(seconds=30)
    )
    try:
        ps = init_parallel(pp_size=pp, tp_size=2)
        torch.manual_seed(123)
        cfg = Qwen3Config(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=96,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=16,
            tie_word_embeddings=False,
        )
        ref = Qwen3Model(cfg)
        # Default norm scales are all ones, which would hide missing or swapped copies.
        with torch.no_grad():
            for p in ref.parameters():
                if p.ndim == 1:
                    p.uniform_(0.8, 1.2)
        state = ref.state_dict()
        ids = torch.randint(cfg.vocab_size, (4, 9))
        batches = [(x[:, :-1], x[:, 1:]) for x in ids.chunk(2)]
        logits = ref(ids[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten())
        loss.backward()

        for sp in (False, True):
            stage = ParallelQwen3Stage(cfg, sequence_parallel=sp)
            stage.load_from_single(state)
            outputs = []

            def loss_fn(local_logits, targets):
                outputs.append(local_logits.detach())
                return VocabParallelCrossEntropy()(local_logits, targets)

            actual = run_1f1b(stage, batches, loss_fn, tensor_shape=(2, 4 if sp else 8, 32))
            sync_replicated_tp_grads(stage.parameters())

            if ps.is_pp_first_stage:
                torch.testing.assert_close(
                    stage.embed_tokens.weight.grad,
                    ref.embed_tokens.weight.grad.chunk(2, dim=0)[ps.tp.rank],
                    atol=1e-5,
                    rtol=1e-4,
                )

            if ps.is_pp_last_stage:
                torch.testing.assert_close(actual, loss)
                local_ref = logits.chunk(2, dim=-1)[ps.tp.rank]
                torch.testing.assert_close(torch.cat(outputs), local_ref, atol=1e-5, rtol=1e-4)
                torch.testing.assert_close(
                    stage.norm.weight.grad, ref.norm.weight.grad, atol=1e-5, rtol=1e-4
                )
                torch.testing.assert_close(
                    stage.lm_head.weight.grad,
                    ref.lm_head.weight.grad.chunk(2, dim=0)[ps.tp.rank],
                    atol=1e-5,
                    rtol=1e-4,
                )

            for i, block in zip(stage.layer_range, stage.layers, strict=True):
                src = ref.layers[i]
                for local, projections in (
                    (
                        block.self_attn.qkv_proj,
                        [src.self_attn.q_proj, src.self_attn.k_proj, src.self_attn.v_proj],
                    ),
                    (block.mlp.gate_up_proj, [src.mlp.gate_proj, src.mlp.up_proj]),
                ):
                    for p, chunk in zip(
                        projections,
                        local.weight.split([p.out_features // 2 for p in projections]),
                        strict=True,
                    ):
                        torch.testing.assert_close(chunk, p.weight.chunk(2)[ps.tp.rank])
                    expected = torch.cat([p.weight.grad.chunk(2)[ps.tp.rank] for p in projections])
                    torch.testing.assert_close(local.weight.grad, expected, atol=1e-5, rtol=1e-4)

                torch.testing.assert_close(
                    block.self_attn.o_proj.weight.grad,
                    src.self_attn.o_proj.weight.grad.chunk(2, dim=1)[ps.tp.rank],
                    atol=1e-5,
                    rtol=1e-4,
                )
                torch.testing.assert_close(
                    block.mlp.down_proj.weight.grad,
                    src.mlp.down_proj.weight.grad.chunk(2, dim=1)[ps.tp.rank],
                    atol=1e-5,
                    rtol=1e-4,
                )
                for local_norm, src_norm in (
                    (block.input_layernorm, src.input_layernorm),
                    (block.post_attention_layernorm, src.post_attention_layernorm),
                    (block.self_attn.q_norm, src.self_attn.q_norm),
                    (block.self_attn.k_norm, src.self_attn.k_norm),
                ):
                    torch.testing.assert_close(
                        local_norm.weight.grad, src_norm.weight.grad, atol=1e-5, rtol=1e-4
                    )
    finally:
        destroy_parallel()
        dist.destroy_process_group()


def test_load_from_single(tmp_path):
    for pp in (1, 2):
        mp.spawn(_check_stage, args=(pp, (tmp_path / f"pp-{pp}").as_uri()), nprocs=2 * pp)
