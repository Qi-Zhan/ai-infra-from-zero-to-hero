# mini_verl（第 06 章：强化学习后训练系统）

全栈大合流：把 `mini_megatron`（Actor/Ref 训练引擎）+ `mini_vllm`（高并发 Rollout 推理引擎）+ 确定性 Verifier 拼成完整的 RLVR（GRPO）训练系统。

## 模块职责

- `verifiers.py`：确定性规则/沙盒判题器（数学答案校验、Python 单测执行）。
- `weight_sync.py`：训练态（FSDP/TP）到推理态（`mini_vllm`）的内存直传权重同步与 Resharding。
- `hybrid_engine.py`：Colocate（Offload Optimizer ↔ Wake up KV Cache）与分离部署资源调度。
- `grpo.py`：GRPO 完整闭环（Rollout → Verify → Ref Logprobs → Policy Update → Weight Sync）及 Train/Infer 数值对齐监控。
