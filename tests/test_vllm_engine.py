import json

import pytest
import torch
from safetensors.torch import save_file

from mini_vllm.engine import LLMEngine
from mini_vllm.model import Qwen3ForCausalLM
from qwen3 import Qwen3Config
from qwen3.model import Qwen3Model


def _make_paired_models(seed: int = 42) -> tuple[Qwen3Model, Qwen3ForCausalLM]:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    ref = Qwen3Model(cfg).eval()
    vllm_model = Qwen3ForCausalLM(cfg).eval()
    vllm_model.load_state_dict(ref.state_dict())
    return ref, vllm_model


def _ref_generate(
    ref: Qwen3Model, prompt: list[int], max_tokens: int, eos_token_id: int | None = None
) -> list[int]:
    out = ref.generate(
        torch.tensor(prompt, dtype=torch.long),
        max_new_tokens=max_tokens,
        temperature=0.0,
        eos_token_id=eos_token_id,
    )
    return out[0].tolist()


def test_single_and_continuous_batching_parity():
    ref, model = _make_paired_models()
    prompts = [
        [1, 5, 9, 13, 17],
        [2, 6, 10, 14, 18, 22, 26, 30, 34],
        [3, 7],
        [4, 8, 12, 16, 20, 24, 28],
    ]
    engine = LLMEngine(
        model,
        num_blocks=32,
        block_size=4,
        max_num_seqs=8,
        max_num_batched_tokens=64,
    )
    outputs = engine.generate(prompts, max_tokens=11, temperature=0.0)
    for prompt, got in zip(prompts, outputs):
        expected = _ref_generate(ref, prompt, max_tokens=11)
        assert got == expected

    bm = engine.scheduler.block_manager
    assert bm.used_block_ids == set()
    assert len(bm.free_block_ids) == 32


def test_chunked_prefill_mixed_with_decode_parity():
    ref, model = _make_paired_models(seed=7)
    prompts = [
        [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110],  # 11 tokens -> 3 chunks
        [5, 6, 7],
        [11, 22, 33, 44, 55, 66, 77, 88],  # 8 tokens -> 2 chunks
    ]
    engine = LLMEngine(
        model,
        num_blocks=32,
        block_size=4,
        max_num_seqs=4,
        max_num_batched_tokens=5,  # forces chunked prefill + mixed prefill/decode steps
    )
    outputs = engine.generate(prompts, max_tokens=9, temperature=0.0)
    for prompt, got in zip(prompts, outputs):
        assert got == _ref_generate(ref, prompt, max_tokens=9)


def test_prefix_caching_and_lazy_revival_parity():
    ref, model = _make_paired_models(seed=13)
    prefix = [1, 2, 3, 4, 5, 6, 7, 8]  # 2 full blocks (block_size=4)
    p1 = prefix + [20, 21, 22]
    p2 = prefix + [30, 31]
    p3 = list(prefix)  # exact multiple of block_size -> 100% prefix match edge case

    engine = LLMEngine(
        model,
        num_blocks=24,
        block_size=4,
        max_num_seqs=4,
        max_num_batched_tokens=32,
    )
    # First run populates KV blocks and then frees them into lazy LRU free queue
    out1 = engine.generate([p1], max_tokens=7)[0]
    assert out1 == _ref_generate(ref, p1, max_tokens=7)

    # Second run revives cached prefix blocks from free_block_ids and shares them across p2, p3
    s2 = engine.add_request(p2, max_tokens=7)
    s3 = engine.add_request(p3, max_tokens=7)
    scheduled = engine.scheduler.schedule()
    assert s2.num_cached_tokens == 8  # hit both full blocks!
    assert s3.num_cached_tokens == 4  # 8-token prompt leaves last block uncached for logits!
    input_ids, positions, meta = engine._prepare_inputs(scheduled)
    logits = engine.model(input_ids, positions, meta)
    sampled = engine._sample(logits, scheduled)
    engine.scheduler.postprocess(scheduled, sampled)
    while not engine.scheduler.is_finished():
        engine.step()

    assert s2.token_ids[s2.num_prompt_tokens :] == _ref_generate(ref, p2, max_tokens=7)
    assert s3.token_ids[s3.num_prompt_tokens :] == _ref_generate(ref, p3, max_tokens=7)


def test_preemption_under_tight_memory_parity():
    ref, model = _make_paired_models(seed=99)
    prompts = [
        [1, 2, 3, 4, 5, 6],
        [7, 8, 9, 10, 11, 12],
        [13, 14, 15, 16, 17, 18],
    ]
    # Only 6 blocks total (24 slots): 3 seqs * 14 tokens = 42 tokens -> forces preemption!
    engine = LLMEngine(
        model,
        num_blocks=6,
        block_size=4,
        max_num_seqs=3,
        max_num_batched_tokens=32,
    )
    outputs = engine.generate(prompts, max_tokens=8, temperature=0.0)
    for prompt, got in zip(prompts, outputs):
        assert got == _ref_generate(ref, prompt, max_tokens=8)

    bm = engine.scheduler.block_manager
    assert bm.used_block_ids == set()
    assert len(bm.free_block_ids) == 6


def test_eos_stopping_matches_reference():
    ref, model = _make_paired_models(seed=21)
    prompt = [3, 6, 9, 12, 15]
    full_out = _ref_generate(ref, prompt, max_tokens=10)
    eos_id = full_out[4]  # pick the 5th generated token as synthetic EOS

    engine = LLMEngine(model, num_blocks=16, block_size=4, eos_token_id=eos_id)
    got = engine.generate([prompt], max_tokens=10)[0]
    expected = _ref_generate(ref, prompt, max_tokens=10, eos_token_id=eos_id)
    assert got == expected == full_out[:4]


@pytest.mark.parametrize("tie_word_embeddings", [True, False])
def test_from_pretrained_hf_safetensors(tmp_path, tie_word_embeddings: bool):
    torch.manual_seed(5)
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        tie_word_embeddings=tie_word_embeddings,
    )
    ref = Qwen3Model(cfg).eval()
    (tmp_path / "config.json").write_text(json.dumps(cfg.__dict__))

    hf_tensors = {}
    for name, param in ref.named_parameters():
        hf_name = name if name == "lm_head.weight" else f"model.{name}"
        hf_tensors[hf_name] = param.detach().clone()
    save_file(hf_tensors, str(tmp_path / "model.safetensors"))

    loaded = Qwen3ForCausalLM.from_pretrained(tmp_path, device="cpu", dtype=torch.float32)
    engine = LLMEngine(loaded, num_blocks=16, block_size=4)
    prompt = [1, 4, 7, 10, 13]
    assert engine.generate([prompt], max_tokens=6)[0] == _ref_generate(ref, prompt, max_tokens=6)


def test_engine_capacity_and_boundary_guards():
    _, model = _make_paired_models(seed=6)
    engine = LLMEngine(model, num_blocks=1, block_size=4)

    with pytest.raises(ValueError, match="empty"):
        engine.add_request([])

    assert engine.generate([[1, 2, 3, 4]], max_tokens=0) == [[]]

    # 4 prompt tokens fill the sole 4-token block; requesting 2 new tokens exceeds pool capacity.
    with pytest.raises(RuntimeError, match="KV cache capacity"):
        engine.generate([[1, 2, 3, 4]], max_tokens=2)
