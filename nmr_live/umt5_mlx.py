"""Native Apple Silicon MLX 4-bit UMT5-XXL text encoder for fast uncached prompts & steers."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from nmr_live.paths import UMT5_MLX_DIR


@dataclass(frozen=True)
class UMT5Config:
    """Architectural and quantization config for 4-bit MLX UMT5-XXL."""

    d_model: int = 4096
    d_ff: int = 10240
    d_kv: int = 64
    num_heads: int = 64
    num_layers: int = 24
    vocab_size: int = 256384
    relative_attention_num_buckets: int = 32
    relative_attention_max_distance: int = 128
    layer_norm_epsilon: float = 1e-6
    quant_bits: int = 4
    quant_group_size: int = 64

    @classmethod
    def from_json(cls, path: Path) -> UMT5Config:
        data = json.loads(Path(path).read_text())
        q = data.get("quantization") or {}
        return cls(
            d_model=int(data.get("d_model", 4096)),
            d_ff=int(data.get("d_ff", 10240)),
            d_kv=int(data.get("d_kv", 64)),
            num_heads=int(data.get("num_heads", 64)),
            num_layers=int(data.get("num_layers", 24)),
            vocab_size=int(data.get("vocab_size", 256384)),
            relative_attention_num_buckets=int(data.get("relative_attention_num_buckets", 32)),
            relative_attention_max_distance=int(data.get("relative_attention_max_distance", 128)),
            layer_norm_epsilon=float(data.get("layer_norm_epsilon", 1e-6)),
            quant_bits=int(q.get("bits", 4)),
            quant_group_size=int(q.get("group_size", 64)),
        )


def _relative_position_bucket_np(
    seq_len: int,
    *,
    num_buckets: int = 32,
    max_distance: int = 128,
) -> np.ndarray:
    """Compute bidirectional T5/UMT5 relative position buckets ``[L, L]``."""
    ctx = np.arange(seq_len, dtype=np.int32)[:, None]
    mem = np.arange(seq_len, dtype=np.int32)[None, :]
    rel_pos = mem - ctx
    half_buckets = num_buckets // 2
    buckets = (rel_pos > 0).astype(np.int32) * half_buckets
    rel_abs = np.abs(rel_pos)

    max_exact = half_buckets // 2
    is_small = rel_abs < max_exact
    safe_abs = np.maximum(rel_abs.astype(np.float64), 1.0)
    log_ratio = np.log(safe_abs / float(max_exact)) / math.log(float(max_distance) / float(max_exact))
    large = max_exact + (log_ratio * float(half_buckets - max_exact)).astype(np.int32)
    large = np.minimum(large, half_buckets - 1)
    return buckets + np.where(is_small, rel_abs, large)


class UMT5MlxEncoder:
    """Native MLX UMT5-XXL encoder running unpadded sequences in 4-bit quantized weights."""

    def __init__(
        self,
        weights: dict[str, mx.array],
        config: UMT5Config | None = None,
    ) -> None:
        self.weights = weights
        self.cfg = config or UMT5Config()

    @classmethod
    def from_pretrained(cls, model_dir: Path | None = None) -> UMT5MlxEncoder:
        mdir = Path(model_dir) if model_dir is not None else UMT5_MLX_DIR
        w_path = mdir / "umt5_xxl_mlx_4bit.safetensors"
        c_path = mdir / "config.json"
        if not w_path.is_file():
            raise FileNotFoundError(
                f"Missing 4-bit MLX UMT5 weights at {w_path}. "
                "Run `PYTHONPATH=. .venv/bin/python bench/convert_umt5_mlx.py` first."
            )
        cfg = UMT5Config.from_json(c_path) if c_path.is_file() else UMT5Config()
        weights = mx.load(str(w_path))
        assert isinstance(weights, dict)
        return cls(weights=weights, config=cfg)

    def _embed(self, input_ids: mx.array) -> mx.array:
        w = self.weights["shared.weight"]
        if "shared.weight.scales" in self.weights:
            scales = self.weights["shared.weight.scales"]
            biases = self.weights["shared.weight.biases"]
            emb = mx.dequantize(
                w[input_ids],
                scales[input_ids],
                biases[input_ids],
                group_size=self.cfg.quant_group_size,
                bits=self.cfg.quant_bits,
                mode="affine",
            )
            return emb.astype(mx.float32)
        return w[input_ids].astype(mx.float32)

    def _linear(self, x: mx.array, prefix: str) -> mx.array:
        w = self.weights[f"{prefix}.weight"]
        s_key = f"{prefix}.weight.scales"
        if s_key in self.weights:
            scales = self.weights[s_key]
            biases = self.weights[f"{prefix}.weight.biases"]
            return mx.quantized_matmul(
                x.astype(scales.dtype),
                w,
                scales,
                biases,
                transpose=True,
                group_size=self.cfg.quant_group_size,
                bits=self.cfg.quant_bits,
                mode="affine",
            )
        return mx.matmul(x.astype(w.dtype), w.T)

    def forward_unpadded(self, input_ids: mx.array) -> mx.array:
        """Encode unpadded token IDs ``[B, L]`` -> ``[B, L, d_model]`` float32."""
        bsz, seq_len = input_ids.shape
        n_heads, d_kv = self.cfg.num_heads, self.cfg.d_kv
        inner_dim = n_heads * d_kv
        eps = self.cfg.layer_norm_epsilon

        hidden = self._embed(input_ids)
        buckets = mx.array(
            _relative_position_bucket_np(
                int(seq_len),
                num_buckets=self.cfg.relative_attention_num_buckets,
                max_distance=self.cfg.relative_attention_max_distance,
            ),
            dtype=mx.int32,
        )

        for idx in range(self.cfg.num_layers):
            bpfx = f"encoder.block.{idx}"
            sa_pfx = f"{bpfx}.layer.0.SelfAttention"
            ln0_w = self.weights[f"{bpfx}.layer.0.layer_norm.weight"].astype(mx.float32)
            h_norm = mx.fast.rms_norm(hidden, ln0_w, eps)

            q = self._linear(h_norm, f"{sa_pfx}.q").astype(mx.float32).reshape(bsz, seq_len, n_heads, d_kv)
            k = self._linear(h_norm, f"{sa_pfx}.k").astype(mx.float32).reshape(bsz, seq_len, n_heads, d_kv)
            v = self._linear(h_norm, f"{sa_pfx}.v").astype(mx.float32).reshape(bsz, seq_len, n_heads, d_kv)
            qh = q.transpose(0, 2, 1, 3)
            kh = k.transpose(0, 2, 1, 3)
            vh = v.transpose(0, 2, 1, 3)

            # UMT5 does NOT scale QK^T by 1/sqrt(d_kv) (scaling=1.0)
            rel_table = self.weights[f"{sa_pfx}.relative_attention_bias.weight"].astype(mx.float32)
            pos_bias = rel_table[buckets].transpose(2, 0, 1)[None, :, :, :]
            scores = mx.matmul(qh, kh.transpose(0, 1, 3, 2)) + pos_bias
            attn = mx.matmul(mx.softmax(scores, axis=-1), vh)
            attn = attn.transpose(0, 2, 1, 3).reshape(bsz, seq_len, inner_dim)
            hidden = hidden + self._linear(attn, f"{sa_pfx}.o").astype(mx.float32)

            ff_pfx = f"{bpfx}.layer.1.DenseReluDense"
            ln1_w = self.weights[f"{bpfx}.layer.1.layer_norm.weight"].astype(mx.float32)
            h_norm2 = mx.fast.rms_norm(hidden, ln1_w, eps)
            gate = nn.gelu_approx(self._linear(h_norm2, f"{ff_pfx}.wi_0").astype(mx.float32))
            up = self._linear(h_norm2, f"{ff_pfx}.wi_1").astype(mx.float32)
            hidden = hidden + self._linear((gate * up).astype(mx.bfloat16), f"{ff_pfx}.wo").astype(mx.float32)

        final_w = self.weights["encoder.final_layer_norm.weight"].astype(mx.float32)
        hidden = mx.fast.rms_norm(hidden, final_w, eps)
        mx.eval(hidden)
        return hidden

    def encode_prompt(
        self,
        prompt: str,
        *,
        tokenizer_dir: Path,
        max_sequence_length: int = 512,
    ) -> np.ndarray:
        """Tokenize ``prompt``, run unpadded M4 MLX forward, and zero-pad to ``[1, max_seq, d_model]``."""
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
        tokens = tokenizer(
            [prompt],
            truncation=True,
            max_length=max_sequence_length,
            add_special_tokens=True,
            return_tensors="np",
        )
        input_ids = mx.array(tokens["input_ids"], dtype=mx.int32)
        emb = self.forward_unpadded(input_ids)
        emb_np = np.array(emb, dtype=np.float32)
        seq_len = emb_np.shape[1]
        out = np.zeros((1, max_sequence_length, self.cfg.d_model), dtype=np.float32)
        out[:, :seq_len, :] = emb_np
        return out
