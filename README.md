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

### 准备 TinyStories

在仓库根目录下载 TinyStories V2 (GPT-4) 和 Qwen3 tokenizer。两个地址都使用 ModelScope。

```bash
mkdir -p data/tokenizer
corpus_url=https://www.modelscope.cn/datasets/AI-ModelScope/TinyStories/resolve/master
tokenizer_url=https://www.modelscope.cn/models/Qwen/Qwen3-0.6B/resolve/master

(cd data/tokenizer && curl -fL --retry 3 -O "$tokenizer_url/{config.json,tokenizer.json,tokenizer_config.json}")
curl -fL --retry 3 "$corpus_url/TinyStoriesV2-GPT4-train.txt" -o data/train.txt
curl -fL --retry 3 "$corpus_url/TinyStoriesV2-GPT4-valid.txt" -o data/valid.txt

uv run python -m qwen3.data data/train.txt data/train.bin --tokenizer data/tokenizer
uv run python -m qwen3.data data/valid.txt data/valid.bin --tokenizer data/tokenizer
```

每篇故事末尾写入一个 Qwen EOS。按以上命令处理完整语料，`data/train.bin` 应有 531,199,794 个 token，`data/valid.bin` 应有 5,365,255 个，均以 `uint32` 连续存储。

### 单卡训练

用训练集从随机权重开始跑 50 个优化步：

```bash
uv run python -m qwen3.train --data data/train.bin --val-data data/valid.bin \
  --steps 50 --batch-size 2 --seq-len 256 --grad-accum 1 --warmup-steps 5 \
  --eval-interval 10 --eval-batches 8 --save-path checkpoints/tinystories-50.pt
```

每步处理 512 个 token，日志输出训练 loss、学习率和梯度范数。最后一个优化步结束后，模型和 AdamW 状态写入 `checkpoints/tinystories-50.pt`。传入 `--val-data` 后，脚本在训练前、每 `--eval-interval` 个优化步以及训练结束时输出 `val_loss`。上例每 10 步在同一组 4,096 个验证 token 上评估一次。

## CUDA GEMM

在 A800 上编译和运行各步 CUDA 示例，见 [mini_gemm 运行说明](mini_gemm/README.md)。
