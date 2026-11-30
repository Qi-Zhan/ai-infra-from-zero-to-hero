# AI Infra From Zero to Hero

## 安装与测试

在仓库根目录运行。uv 会创建 Python 3.11 环境并安装锁定版本的依赖。

```bash
uv sync --locked
uv run python -m pytest
```

## Qwen3

查看 0.6B 和 32B 配置的参数量、计算量和显存估算：

```bash
uv run python -m qwen3.accounting
```

从头训练 Qwen3-0.6B 时，将语料用 Qwen3 tokenizer 编码为连续的 `uint32` token ID，保存到 `data/train.bin`。默认序列长度为 512，输入至少需要 513 个 token。

```bash
uv run python -m qwen3.train --data data/train.bin
```

训练结束后，checkpoint 写入 `checkpoints/qwen3_0_6b.pt`。用 `uv run python -m qwen3.train --help` 查看其他参数。

## CUDA GEMM

在 A800 上编译和运行各步 CUDA 示例，见 [mini_gemm 运行说明](mini_gemm/README.md)。
