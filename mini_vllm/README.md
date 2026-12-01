# mini_vllm（第 05 章：高性能推理引擎）

结构干净、可直接作为库被 `mini_verl` 导入的高性能推理引擎，支持自训 Mini-Qwen3 与官方 Qwen3 权重。

## 模块职责

- `kv_cache.py`：物理 KV Cache Block Pool、页表管理（BlockManager）与 PagedAttention 接口。
- `scheduler.py`：Continuous Batching、Chunked Prefill 与 Prefix Caching 调度。
- `engine.py`：`LLMEngine` 推理主循环（支持 CUDA Graph、批量生成、Test-Time Scaling 与 `mini_verl` 权重热更新）。
