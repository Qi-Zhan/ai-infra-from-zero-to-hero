# mini_moe（第 07 章：MoE 时代）

在 Dense 全栈闭环上做的跨栈二周目增量改造，直面稀疏动态路由对算子、通信、推理和 RL 的冲击。

## 模块职责

- `router.py`：Top-K 路由、重归一化、Aux Load-Balancing Loss 与 Aux-loss-free 动态偏置。
- `grouped_gemm.py`：Token Permute/Unpermute 与 Triton Grouped GEMM（对比 `for` 循环和 Padding BMM）。
- `ep.py`：Expert Parallelism（EP）与 All-to-All Dispatch/Combine，支持通信计算重叠与推理拐点实测。
