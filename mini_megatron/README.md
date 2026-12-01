# mini_megatron（第 04 章：分布式与并行训练）

面向 1–2 节点（8–16 卡）的最小清晰分布式训练引擎，复用 `qwen3` 与 `mini_flash_attn`。

## 模块职责

- `parallel_state.py`：3D/ND 进程组初始化与坐标管理（DP / TP / PP / CP / EP）。
- `tensor_parallel.py`：`ColumnParallelLinear`、`RowParallelLinear`、`VocabParallelCrossEntropy` 与 Sequence Parallelism。
- `zero.py`：Bucketed DDP 与 ZeRO-1/2/3（FSDP）最小实现。
- `pipeline.py`：GPipe 与 1F1B 流水线调度器。
- `train.py`：`torchrun --nproc_per_node=8` 预训练入口（标准 LLM Next-Token Prediction）。
