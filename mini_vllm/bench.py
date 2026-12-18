"""Parity verification & benchmark suite for mini-vLLM (vs HuggingFace / nano-vllm).

Examples:
    python -m mini_vllm.bench parity --model /path/to/Qwen3-8B
    python -m mini_vllm.bench offline --model /path/to/Qwen3-8B --engine mini --num-seqs 128
    python -m mini_vllm.bench prefix --model /path/to/Qwen3-8B --engine mini_cache
    python -m mini_vllm.bench mixed_itl --model /path/to/Qwen3-8B --engine mini --budget 512
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from random import randint, seed

import torch

from .engine import LLMEngine
from .model import Qwen3ForCausalLM


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def _build_mini_engine(
    model_path: str,
    *,
    num_blocks: int = 512,
    block_size: int = 256,
    max_num_seqs: int = 256,
    max_num_batched_tokens: int = 16384,
    use_cuda_graph: bool = True,
    use_torch_compile: bool | None = None,
    eos_token_id: int | None = None,
    disable_prefix_cache: bool = False,
) -> LLMEngine:
    model = Qwen3ForCausalLM.from_pretrained(model_path, device="cuda", dtype=torch.bfloat16)
    engine = LLMEngine(
        model,
        num_blocks=num_blocks,
        block_size=block_size,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        eos_token_id=eos_token_id,
        use_cuda_graph=use_cuda_graph,
        use_torch_compile=use_torch_compile,
    )
    if disable_prefix_cache:
        engine.scheduler.block_manager.match_prefix = lambda seq: 0  # type: ignore[method-assign]
    return engine


def run_parity(model_path: str) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    prompts_text = [
        "Explain PagedAttention in one short paragraph:",
        "Once upon a time in a quiet village,",
        "def fibonacci(n):\n",
        "The capital of France is",
    ]
    prompt_ids = [tok.encode(p) for p in prompts_text]
    max_new = 32

    hf_model = (
        AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16).to("cuda").eval()
    )
    hf_outs: list[list[int]] = []
    with torch.no_grad():
        for ids in prompt_ids:
            inp = torch.tensor([ids], device="cuda")
            out = hf_model.generate(
                inp,
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
            hf_outs.append(out[0, len(ids) :].tolist())
    del hf_model
    torch.cuda.empty_cache()

    model = Qwen3ForCausalLM.from_pretrained(model_path, device="cuda", dtype=torch.bfloat16)
    eng_eager = LLMEngine(
        model,
        num_blocks=32,
        block_size=256,
        max_num_seqs=8,
        max_num_batched_tokens=2048,
        eos_token_id=tok.eos_token_id,
        use_cuda_graph=False,
    )
    eager_outs = eng_eager.generate(prompt_ids, max_tokens=max_new, temperature=0.0)

    eng_graph = LLMEngine(
        model,
        num_blocks=32,
        block_size=256,
        max_num_seqs=8,
        max_num_batched_tokens=2048,
        eos_token_id=tok.eos_token_id,
        use_cuda_graph=True,
        graph_bs=(1, 2, 4, 8),
    )
    graph_outs = eng_graph.generate(prompt_ids, max_tokens=max_new, temperature=0.0)

    eng_chunk = LLMEngine(
        model,
        num_blocks=32,
        block_size=256,
        max_num_seqs=8,
        max_num_batched_tokens=16,
        eos_token_id=tok.eos_token_id,
        use_cuda_graph=True,
        graph_bs=(1, 2, 4, 8),
    )
    chunk_outs = eng_chunk.generate(prompt_ids, max_tokens=max_new, temperature=0.0)

    print(f"=== Parity Check: {os.path.basename(model_path)} ===")
    for i in range(len(prompt_ids)):
        e_hf = eager_outs[i] == hf_outs[i]
        g_hf = graph_outs[i] == hf_outs[i]
        c_hf = chunk_outs[i] == hf_outs[i]
        print(f"Prompt {i}: eager==hf={e_hf}, graph==hf={g_hf}, chunk+graph==hf={c_hf}")
        if not (e_hf and g_hf and c_hf):
            print("  HF   :", repr(tok.decode(hf_outs[i])))
            print("  EAGER:", repr(tok.decode(eager_outs[i])))
            print("  GRAPH:", repr(tok.decode(graph_outs[i])))
            print("  CHUNK:", repr(tok.decode(chunk_outs[i])))
        else:
            print("  TEXT :", repr(tok.decode(eager_outs[i])))


def run_decode_latency(model_path: str, engine_name: str) -> None:
    batch_sizes = [1, 4, 16, 32, 64]
    prompt_len = 256
    gen_len = 128

    if engine_name in ("mini", "mini_eager"):
        eng = _build_mini_engine(
            model_path,
            num_blocks=512,
            block_size=256,
            max_num_seqs=64,
            max_num_batched_tokens=16384,
            use_cuda_graph=(engine_name == "mini"),
        )
        eng.generate([[42] * 32], max_tokens=8, temperature=0.6, ignore_eos=True)
        torch.cuda.synchronize()

        print(f"=== Decode Latency ({os.path.basename(model_path)}, {engine_name}) ===")
        for b in batch_sizes:
            seed(100 + b)
            prompts = [[randint(10, 10000) for _ in range(prompt_len)] for _ in range(b)]
            for p in prompts:
                eng.add_request(p, max_tokens=gen_len, temperature=0.6, ignore_eos=True)
            eng.step()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            steps = 0
            while not eng.scheduler.is_finished():
                eng.step()
                steps += 1
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            print(
                f"B={b:2d} | steps={steps:3d} | "
                f"{dt / steps * 1000:6.2f} ms/step | {b * steps / dt:8.1f} tok/s"
            )

    elif engine_name == "nano":
        from nanovllm import LLM, SamplingParams

        llm = LLM(model_path, enforce_eager=False, max_model_len=4096, max_num_seqs=64)
        llm.generate(
            [[42] * 32],
            SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=8),
            use_tqdm=False,
        )
        torch.cuda.synchronize()

        print(f"=== Decode Latency ({os.path.basename(model_path)}, nano-vllm) ===")
        for b in batch_sizes:
            seed(100 + b)
            prompts = [[randint(10, 10000) for _ in range(prompt_len)] for _ in range(b)]
            sp = SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=gen_len)
            for p in prompts:
                llm.add_request(p, sp)
            _, num_tok = llm.step()
            while num_tok > 0 and not llm.is_finished():
                _, num_tok = llm.step()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            steps = 0
            while not llm.is_finished():
                llm.step()
                steps += 1
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            print(
                f"B={b:2d} | steps={steps:3d} | "
                f"{dt / steps * 1000:6.2f} ms/step | {b * steps / dt:8.1f} tok/s"
            )


def run_offline(model_path: str, engine_name: str, num_seqs: int, hf_bs: int) -> None:
    seed(0)
    prompts = [[randint(10, 10000) for _ in range(randint(100, 1024))] for _ in range(num_seqs)]
    out_lens = [randint(100, 1024) for _ in range(num_seqs)]
    total_out = sum(out_lens)
    total_in = sum(len(p) for p in prompts)

    if engine_name in ("mini", "mini_eager"):
        num_blocks = 1200 if "0.6B" in model_path else 900
        eng = _build_mini_engine(
            model_path,
            num_blocks=num_blocks,
            block_size=256,
            max_num_seqs=256,
            max_num_batched_tokens=16384,
            use_cuda_graph=(engine_name == "mini"),
        )
        eng.generate([[42] * 32], max_tokens=8, temperature=0.6, ignore_eos=True)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for p, m in zip(prompts, out_lens):
            eng.add_request(p, max_tokens=m, temperature=0.6, ignore_eos=True)
        while not eng.scheduler.is_finished():
            eng.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        label = engine_name

    elif engine_name == "nano":
        from nanovllm import LLM, SamplingParams

        llm = LLM(model_path, enforce_eager=False, max_model_len=4096)
        llm.generate(
            [[42] * 32],
            SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=8),
            use_tqdm=False,
        )
        torch.cuda.synchronize()

        sps = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=m) for m in out_lens]
        t0 = time.perf_counter()
        llm.generate(prompts, sps, use_tqdm=False)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        label = "nano-vllm"

    elif engine_name == "hf":
        from transformers import AutoModelForCausalLM

        hf_model = (
            AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16).to("cuda").eval()
        )
        with torch.no_grad():
            hf_model.generate(
                torch.full((1, 32), 42, device="cuda"),
                max_new_tokens=8,
                do_sample=True,
                temperature=0.6,
                pad_token_id=0,
            )
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        with torch.no_grad():
            for i in range(0, num_seqs, hf_bs):
                batch_p = prompts[i : i + hf_bs]
                batch_m = max(out_lens[i : i + hf_bs])
                max_p = max(len(p) for p in batch_p)
                input_ids = torch.zeros((len(batch_p), max_p), dtype=torch.long, device="cuda")
                attn_mask = torch.zeros((len(batch_p), max_p), dtype=torch.long, device="cuda")
                for j, p in enumerate(batch_p):
                    input_ids[j, max_p - len(p) :] = torch.tensor(p, device="cuda")
                    attn_mask[j, max_p - len(p) :] = 1
                hf_model.generate(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    max_new_tokens=batch_m,
                    min_new_tokens=batch_m,
                    do_sample=True,
                    temperature=0.6,
                    pad_token_id=0,
                )
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        label = f"hf_bs{hf_bs}"
    else:
        raise ValueError(f"Unsupported engine for offline: {engine_name}")

    print(
        f"OFFLINE {os.path.basename(model_path)} | {label:10s} | seqs={num_seqs} | "
        f"in={total_in} out={total_out} | time={dt:.2f}s | out_thr={total_out / dt:.1f} tok/s"
    )


def run_prefix(model_path: str, engine_name: str) -> None:
    seed(42)
    num_seqs = 64
    prefix_len, suffix_len, out_len = 2048, 64, 64
    shared_prefix = [randint(10, 10000) for _ in range(prefix_len)]
    prompts = [
        shared_prefix + [randint(10, 10000) for _ in range(suffix_len)] for _ in range(num_seqs)
    ]

    if engine_name in ("mini_nocache", "mini_cache"):
        eng = _build_mini_engine(
            model_path,
            num_blocks=600,
            block_size=256,
            max_num_seqs=64,
            max_num_batched_tokens=16384,
            use_cuda_graph=True,
            disable_prefix_cache=(engine_name == "mini_nocache"),
        )
        eng.generate([[42] * 32], max_tokens=4, temperature=0.6, ignore_eos=True)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for w in range(0, num_seqs, 8):
            eng.generate(prompts[w : w + 8], max_tokens=out_len, temperature=0.6, ignore_eos=True)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        label = engine_name

    elif engine_name == "nano":
        from nanovllm import LLM, SamplingParams

        llm = LLM(model_path, enforce_eager=False, max_model_len=4096)
        llm.generate(
            [[42] * 32],
            SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=4),
            use_tqdm=False,
        )
        torch.cuda.synchronize()

        sp = SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=out_len)
        t0 = time.perf_counter()
        for w in range(0, num_seqs, 8):
            llm.generate(prompts[w : w + 8], sp, use_tqdm=False)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        label = "nano-vllm"
    else:
        raise ValueError(f"Unsupported engine for prefix: {engine_name}")

    print(
        f"PREFIX {os.path.basename(model_path)} | {label:12s} | "
        f"64x({prefix_len}+{suffix_len})->{out_len} | time={dt:.2f}s | req/s={num_seqs / dt:.2f}"
    )


def run_mixed_itl(model_path: str, engine_name: str, budget: int) -> None:
    """Measure Decode ITL P50/P95/P99/Max when 4K-token long prompts arrive mid-Decode."""
    seed(7)
    n_decode = 16
    decode_prompt_len, decode_gen_len = 256, 120
    inject_steps = {15, 35, 55, 75}
    long_prompt_len, long_gen_len = 4096, 16

    decode_prompts = [
        [randint(10, 10000) for _ in range(decode_prompt_len)] for _ in range(n_decode)
    ]
    long_prompts = [
        [randint(10, 10000) for _ in range(long_prompt_len)] for _ in range(len(inject_steps))
    ]

    if engine_name == "mini":
        eng = _build_mini_engine(
            model_path,
            num_blocks=600,
            block_size=256,
            max_num_seqs=64,
            max_num_batched_tokens=budget,
            use_cuda_graph=True,
        )
        eng.generate([[42] * 32], max_tokens=4, temperature=0.6, ignore_eos=True)
        torch.cuda.synchronize()

        decode_seqs = [
            eng.add_request(p, max_tokens=decode_gen_len, temperature=0.6, ignore_eos=True)
            for p in decode_prompts
        ]
        while any(s.num_completion_tokens < 1 for s in decode_seqs):
            eng.step()
        torch.cuda.synchronize()

        last_tok_time = {s.seq_id: time.perf_counter() for s in decode_seqs}
        last_tok_cnt = {s.seq_id: s.num_completion_tokens for s in decode_seqs}
        itl_ms: list[float] = []
        long_idx = 0
        step_idx = 0
        t_start = time.perf_counter()
        while any(s.num_completion_tokens < decode_gen_len for s in decode_seqs):
            if step_idx in inject_steps and long_idx < len(long_prompts):
                eng.add_request(
                    long_prompts[long_idx],
                    max_tokens=long_gen_len,
                    temperature=0.6,
                    ignore_eos=True,
                )
                long_idx += 1
            eng.step()
            torch.cuda.synchronize()
            now = time.perf_counter()
            for s in decode_seqs:
                if s.num_completion_tokens > last_tok_cnt[s.seq_id]:
                    itl_ms.append((now - last_tok_time[s.seq_id]) * 1000.0)
                    last_tok_time[s.seq_id] = now
                    last_tok_cnt[s.seq_id] = s.num_completion_tokens
            step_idx += 1
        total_dt = time.perf_counter() - t_start
        label = f"mini_chunk{budget}"

    elif engine_name == "nano":
        from nanovllm import LLM, SamplingParams

        llm = LLM(model_path, enforce_eager=False, max_model_len=4608, max_num_seqs=64)
        llm.generate(
            [[42] * 32],
            SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=4),
            use_tqdm=False,
        )
        torch.cuda.synchronize()

        sp_dec = SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=decode_gen_len)
        sp_long = SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=long_gen_len)
        for p in decode_prompts:
            llm.add_request(p, sp_dec)
        decode_seqs = list(llm.scheduler.waiting)
        while any(s.num_completion_tokens < 1 for s in decode_seqs):
            llm.step()
        torch.cuda.synchronize()

        last_tok_time = {s.seq_id: time.perf_counter() for s in decode_seqs}
        last_tok_cnt = {s.seq_id: s.num_completion_tokens for s in decode_seqs}
        itl_ms = []
        long_idx = 0
        step_idx = 0
        t_start = time.perf_counter()
        while any(s.num_completion_tokens < decode_gen_len for s in decode_seqs):
            if step_idx in inject_steps and long_idx < len(long_prompts):
                llm.add_request(long_prompts[long_idx], sp_long)
                long_idx += 1
            llm.step()
            torch.cuda.synchronize()
            now = time.perf_counter()
            for s in decode_seqs:
                if s.num_completion_tokens > last_tok_cnt[s.seq_id]:
                    itl_ms.append((now - last_tok_time[s.seq_id]) * 1000.0)
                    last_tok_time[s.seq_id] = now
                    last_tok_cnt[s.seq_id] = s.num_completion_tokens
            step_idx += 1
        total_dt = time.perf_counter() - t_start
        label = "nano-vllm"
    else:
        raise ValueError(f"Unsupported engine for mixed_itl: {engine_name}")

    print(
        f"MIXED_ITL {os.path.basename(model_path)} | {label:14s} | "
        f"P50={_percentile(itl_ms, 50):6.1f}ms | P95={_percentile(itl_ms, 95):6.1f}ms | "
        f"P99={_percentile(itl_ms, 99):6.1f}ms | MAX={max(itl_ms):6.1f}ms | total={total_dt:.2f}s"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="mini-vLLM parity & benchmark suite")
    parser.add_argument("cmd", choices=["parity", "decode", "offline", "prefix", "mixed_itl"])
    parser.add_argument("--model", required=True, help="Local HF Qwen3 model directory")
    parser.add_argument("--engine", default="mini")
    parser.add_argument("--num-seqs", type=int, default=128)
    parser.add_argument("--hf-bs", type=int, default=32)
    parser.add_argument("--budget", type=int, default=512)
    parser.add_argument("--nano-vllm-path", default=None, help="Optional path to nano-vllm repo")
    args = parser.parse_args()

    if args.nano_vllm_path:
        sys.path.insert(0, args.nano_vllm_path)

    if args.cmd == "parity":
        run_parity(args.model)
    elif args.cmd == "decode":
        run_decode_latency(args.model, args.engine)
    elif args.cmd == "offline":
        run_offline(args.model, args.engine, args.num_seqs, args.hf_bs)
    elif args.cmd == "prefix":
        run_prefix(args.model, args.engine)
    elif args.cmd == "mixed_itl":
        run_mixed_itl(args.model, args.engine, args.budget)


if __name__ == "__main__":
    main()
