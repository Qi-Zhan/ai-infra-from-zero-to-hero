"""End-to-end 3D (DP=2 x PP=2 x TP=2) multi-step parity test against single-rank Qwen3."""

from datetime import timedelta
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from mini_megatron.model import ParallelQwen3Stage
from mini_megatron.parallel_state import destroy_parallel, init_parallel
from mini_megatron.train import build, train_step
from mini_megatron.zero import ZeroOptimizer
from qwen3.config import Qwen3Config
from qwen3.model import Qwen3Model
from qwen3.ops import clip_grad_norm
from qwen3.optim import AdamW


def _worker_3d_parity(rank: int, rendezvous: str, sp: bool) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=8, timeout=timedelta(seconds=60)
    )
    try:
        ps = init_parallel(dp_size=2, pp_size=2, tp_size=2)
        torch.manual_seed(42)
        cfg = Qwen3Config(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=96,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=16,
            tie_word_embeddings=False,
        )

        # Single-rank reference model & optimizer with identical param-group weight decay.
        ref = Qwen3Model(cfg)
        with torch.no_grad():
            for p in ref.parameters():
                if p.ndim == 1:
                    p.uniform_(0.8, 1.2)
        init_state = {k: v.clone() for k, v in ref.state_dict().items()}

        lr = 1e-2
        weight_decay = 0.1
        max_grad_norm = 0.2  # small enough to actively trigger global clipping every step

        ref_opt = AdamW(
            [
                {
                    "params": [p for p in ref.parameters() if p.ndim >= 2],
                    "weight_decay": weight_decay,
                },
                {"params": [p for p in ref.parameters() if p.ndim < 2], "weight_decay": 0.0},
            ],
            lr=lr,
        )

        # 3D-parallel stage + ZeroOptimizer (must be constructed AFTER load_from_single,
        # or load before flattening so DP broadcast sees identical initial shards).
        stage = ParallelQwen3Stage(cfg, sequence_parallel=sp)
        stage.load_from_single(init_state)
        opt = ZeroOptimizer(
            [
                {
                    "params": [p for p in stage.parameters() if p.ndim >= 2],
                    "weight_decay": weight_decay,
                    "tp_replicated": False,
                },
                {
                    "params": [p for p in stage.parameters() if p.ndim < 2],
                    "weight_decay": 0.0,
                    "tp_replicated": True,
                },
            ],
            AdamW,
            lr=lr,
        )

        args = SimpleNamespace(
            micro_batch_size=2,
            seq_len=8,
            sequence_parallel=sp,
            max_grad_norm=max_grad_norm,
        )

        # 3 consecutive steps with M=4 micro-batches per DP replica (global B = 16)
        for step in range(3):
            torch.manual_seed(1000 + step)
            all_ids = torch.randint(cfg.vocab_size, (16, 9))
            all_x, all_y = all_ids[:, :-1], all_ids[:, 1:]

            # Reference single-rank step
            ref_opt.zero_grad(set_to_none=True)
            ref_logits = ref(all_x)
            ref_loss = F.cross_entropy(ref_logits.flatten(0, 1), all_y.flatten())
            ref_loss.backward()
            ref_norm = clip_grad_norm(ref.parameters(), max_grad_norm)
            assert ref_norm > max_grad_norm, "Test should actively exercise gradient clipping"
            ref_opt.step()

            # 3D parallel step: split global batch across DP=2, then into M=4 micro-batches
            dp_x = all_x.chunk(2, dim=0)[ps.dp.rank]
            dp_y = all_y.chunk(2, dim=0)[ps.dp.rank]
            microbatches = list(zip(dp_x.chunk(4, dim=0), dp_y.chunk(4, dim=0), strict=True))

            par_loss = train_step(stage, opt, microbatches, cfg, args, device="cpu")
            if ps.is_pp_last_stage:
                torch.testing.assert_close(par_loss, ref_loss.detach(), atol=1e-5, rtol=1e-4)

        # Verify updated weights match single-rank reference across every stage and TP shard.
        # (AdamW's m / (sqrt(v) + 1e-8) with lr=1e-2 amplifies 1e-7 FP32 reduction-order noise.)
        wt_tol = dict(atol=1e-4, rtol=1e-3)
        if ps.is_pp_first_stage:
            torch.testing.assert_close(
                stage.embed_tokens.weight,
                ref.embed_tokens.weight.chunk(2, dim=0)[ps.tp.rank],
                **wt_tol,
            )
        if ps.is_pp_last_stage:
            torch.testing.assert_close(stage.norm.weight, ref.norm.weight, **wt_tol)
            torch.testing.assert_close(
                stage.lm_head.weight,
                ref.lm_head.weight.chunk(2, dim=0)[ps.tp.rank],
                **wt_tol,
            )
        for i, block in zip(stage.layer_range, stage.layers, strict=True):
            src = ref.layers[i]
            expected_qkv = torch.cat(
                [
                    p.weight.chunk(2, dim=0)[ps.tp.rank]
                    for p in (src.self_attn.q_proj, src.self_attn.k_proj, src.self_attn.v_proj)
                ]
            )
            expected_gu = torch.cat(
                [p.weight.chunk(2, dim=0)[ps.tp.rank] for p in (src.mlp.gate_proj, src.mlp.up_proj)]
            )
            torch.testing.assert_close(block.self_attn.qkv_proj.weight, expected_qkv, **wt_tol)
            torch.testing.assert_close(
                block.self_attn.o_proj.weight,
                src.self_attn.o_proj.weight.chunk(2, dim=1)[ps.tp.rank],
                **wt_tol,
            )
            torch.testing.assert_close(block.mlp.gate_up_proj.weight, expected_gu, **wt_tol)
            torch.testing.assert_close(
                block.mlp.down_proj.weight,
                src.mlp.down_proj.weight.chunk(2, dim=1)[ps.tp.rank],
                **wt_tol,
            )
            for local_norm, src_norm in (
                (block.input_layernorm, src.input_layernorm),
                (block.post_attention_layernorm, src.post_attention_layernorm),
                (block.self_attn.q_norm, src.self_attn.q_norm),
                (block.self_attn.k_norm, src.self_attn.k_norm),
            ):
                torch.testing.assert_close(local_norm.weight, src_norm.weight, **wt_tol)
    finally:
        destroy_parallel()
        dist.destroy_process_group()


def test_train_step_3d_matches_single_rank(tmp_path) -> None:
    for sp in (False, True):
        mp.spawn(
            _worker_3d_parity,
            args=((tmp_path / f"3d-sp-{sp}").as_uri(), sp),
            nprocs=8,
            join=True,
        )


def _worker_stage_init(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=8, timeout=timedelta(seconds=60)
    )
    try:
        cfg = Qwen3Config(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=96,
            num_hidden_layers=8,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=16,
            tie_word_embeddings=False,
        )
        args = SimpleNamespace(seed=1234, sequence_parallel=True, weight_decay=0.1, max_lr=3e-4)
        for pp in (2, 4):
            ps = init_parallel(dp_size=4 // pp, pp_size=pp, tp_size=2)
            torch.manual_seed(args.seed)
            stage, _ = build(cfg, args, "cpu")
            weight = stage.layers[0].self_attn.qkv_proj.weight.detach()

            # Compare the same local layer and TP shard across pipeline stages.
            peers = [torch.empty_like(weight) for _ in range(pp)]
            dist.all_gather(peers, weight, group=ps.pp.group)
            for i, w in enumerate(peers):
                assert not any(torch.equal(w, prev) for prev in peers[:i])

            # Every DP replica and TP shard must use the same stage seed.
            torch.manual_seed(args.seed + ps.pp.rank)
            expected = ParallelQwen3Stage(cfg, sequence_parallel=True)
            for actual, ref in zip(stage.parameters(), expected.parameters(), strict=True):
                torch.testing.assert_close(actual, ref, atol=0, rtol=0)
            destroy_parallel()
    finally:
        destroy_parallel()
        dist.destroy_process_group()


def test_stage_initialization(tmp_path) -> None:
    mp.spawn(_worker_stage_init, args=((tmp_path / "pp-init").as_uri(),), nprocs=8, join=True)
