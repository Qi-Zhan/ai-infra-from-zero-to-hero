import json
from pathlib import Path

import torch
import torch.nn as nn
from safetensors import safe_open

from qwen3.model import Qwen3Config, RMSNorm, RotaryEmbedding, SwiGLU

from .attention import AttentionMetadata, PagedGQAAttention


class TransformerBlock(nn.Module):
    def __init__(self, cfg: Qwen3Config, rotary: RotaryEmbedding | None = None) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = PagedGQAAttention(cfg, rotary=rotary)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = SwiGLU(cfg)

    def forward(
        self, x: torch.Tensor, positions: torch.Tensor, meta: AttentionMetadata
    ) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), positions, meta)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Qwen3ForCausalLM(nn.Module):
    def __init__(self, cfg: Qwen3Config) -> None:
        super().__init__()
        self.cfg = cfg
        rotary = RotaryEmbedding(
            cfg.head_dim,
            max_position_embeddings=cfg.max_position_embeddings,
            theta=cfg.rope_theta,
        )

        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(
            [TransformerBlock(cfg, rotary=rotary) for _ in range(cfg.num_hidden_layers)]
        )
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

        self.apply(self._init_weights)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.cfg.initializer_range)

    def bind_kv_cache(self, k_cache: torch.Tensor, v_cache: torch.Tensor) -> None:
        for i, layer in enumerate(self.layers):
            layer.self_attn.k_cache = k_cache[i]
            layer.self_attn.v_cache = v_cache[i]

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, meta: AttentionMetadata
    ) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x, positions, meta)
        return self.lm_head(self.norm(x[meta.last_token_indices]))

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> "Qwen3ForCausalLM":
        """Load official HuggingFace Qwen3 safetensors weights from a local directory."""
        root = Path(model_dir)
        raw = json.loads((root / "config.json").read_text())
        cfg = Qwen3Config(
            vocab_size=raw["vocab_size"],
            hidden_size=raw["hidden_size"],
            intermediate_size=raw["intermediate_size"],
            num_hidden_layers=raw["num_hidden_layers"],
            num_attention_heads=raw["num_attention_heads"],
            num_key_value_heads=raw["num_key_value_heads"],
            head_dim=raw.get("head_dim", raw["hidden_size"] // raw["num_attention_heads"]),
            max_position_embeddings=raw.get("max_position_embeddings", 40960),
            rms_norm_eps=raw.get("rms_norm_eps", 1e-6),
            rope_theta=raw.get("rope_theta", 1_000_000.0),
            tie_word_embeddings=raw.get("tie_word_embeddings", True),
        )
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(dtype)
        try:
            with torch.device(device):
                model = cls(cfg).eval()
        finally:
            torch.set_default_dtype(prev_dtype)
        params = dict(model.named_parameters())
        loaded: set[str] = set()
        for path in sorted(root.glob("*.safetensors")):
            with safe_open(str(path), framework="pt", device=str(device)) as f:
                for name in f.keys():
                    key = name.removeprefix("model.")
                    if key in params:
                        params[key].data.copy_(f.get_tensor(name))
                        loaded.add(key)
        missing = set(params) - loaded
        if missing:
            raise ValueError(f"Missing weights in {model_dir}: {sorted(missing)}")
        return model
