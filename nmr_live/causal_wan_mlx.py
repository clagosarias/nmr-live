"""Native Apple Silicon MLX Self-Forcing Causal Wan 2.1 1.3B INT8 streamer.

Generates continuous 3-latent-frame causal blocks with a bounded Rolling KV-Cache
plus Frame Sink, supports mid-stream LongLive cross-attention KV recaching without
resetting visual context, and streams chunks through `Nmr2LivePacker`.
"""

from __future__ import annotations

import gc
import json
import math
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from nmr_live.paths import FASTMETAL_MODEL_DIR, SELF_FORCING_DIR
from nmr_live.codec import Nmr2LivePacker
from nmr_live.batch_gen import _encode_prompt_umt5
from nmr_live.decoders_mlx import create_mlx_decoder


@dataclass(frozen=True)
class CausalWanConfig:
    """Architecture and DMD sampling configuration for Causal Wan 2.1."""

    dim: int = 1536
    ffn_dim: int = 8960
    freq_dim: int = 256
    in_dim: int = 16
    out_dim: int = 16
    num_heads: int = 12
    head_dim: int = 128
    num_layers: int = 30
    text_dim: int = 4096
    text_len: int = 512
    patch_size: tuple[int, int, int] = (1, 2, 2)
    eps: float = 1e-6
    num_frame_per_block: int = 3
    timestep_shift: float = 5.0
    denoising_step_list: tuple[int, ...] = (1000, 750, 500, 250)
    quant_bits: int = 8
    quant_group_size: int = 64

    @classmethod
    def from_json(cls, path: Path) -> CausalWanConfig:
        data = json.loads(Path(path).read_text())
        q = data.get("quantization") or {}
        return cls(
            dim=int(data.get("dim", 1536)),
            ffn_dim=int(data.get("ffn_dim", 8960)),
            freq_dim=int(data.get("freq_dim", 256)),
            in_dim=int(data.get("in_dim", 16)),
            out_dim=int(data.get("out_dim", 16)),
            num_heads=int(data.get("num_heads", 12)),
            head_dim=int(data.get("head_dim", 128)),
            num_layers=int(data.get("num_layers", 30)),
            text_dim=int(data.get("text_dim", 4096)),
            text_len=int(data.get("text_len", 512)),
            patch_size=tuple(int(x) for x in data.get("patch_size", [1, 2, 2])),  # type: ignore[arg-type]
            eps=float(data.get("eps", 1e-6)),
            num_frame_per_block=int(data.get("num_frame_per_block", 3)),
            timestep_shift=float(data.get("timestep_shift", 5.0)),
            denoising_step_list=tuple(int(x) for x in data.get("denoising_step_list", [1000, 750, 500, 250])),
            quant_bits=int(q.get("bits", 8)),
            quant_group_size=int(q.get("group_size", 64)),
        )


SPARSE_ATTN_MODES: tuple[str, ...] = ("none", "window", "radial")


@dataclass(frozen=True)
class SparseAttnConfig:
    """Training-free causal spatiotemporal sparse self-attention configuration.

    Modes:
      - ``"none"``:   Dense causal rolling KV-cache attention (baseline).
      - ``"window"``: Block-0 frame sinks + most recent ``window_frames`` past frames + current block.
      - ``"radial"``: Block-0 frame sinks (1x1) + current block (1x1) + near ``radial_local_frames``
                      (1x1) + mid ``radial_mid_frames`` (2x2 phase-staggered spatial stride) +
                      far remaining history (4x4 phase-staggered spatial stride).
    """

    mode: str = "none"
    window_frames: int = 6
    radial_local_frames: int = 3
    radial_mid_frames: int = 6
    keep_dense_first_last: bool = True

    def is_layer_sparse(self, layer_idx: int, num_layers: int) -> bool:
        if self.mode == "none":
            return False
        if self.keep_dense_first_last and num_layers > 2 and (layer_idx == 0 or layer_idx == num_layers - 1):
            return False
        return True


def normalize_sparse_attn(spec: SparseAttnConfig | str | bool | None) -> SparseAttnConfig:
    """Normalize a bool, mode string, or `SparseAttnConfig` into a validated `SparseAttnConfig`."""
    if spec is None or spec is False:
        return SparseAttnConfig(mode="none")
    if spec is True:
        return SparseAttnConfig(mode="radial")
    if isinstance(spec, SparseAttnConfig):
        if spec.mode not in SPARSE_ATTN_MODES:
            raise ValueError(f"Unsupported sparse_attn mode: {spec.mode!r}; expected one of {SPARSE_ATTN_MODES}")
        return spec
    if isinstance(spec, str):
        key = spec.strip().lower()
        if key in ("", "none", "off", "false", "0", "dense"):
            return SparseAttnConfig(mode="none")
        if key in ("1", "true", "on", "radial"):
            return SparseAttnConfig(mode="radial")
        if key in ("window", "windowed", "sliding"):
            return SparseAttnConfig(mode="window")
        raise ValueError(f"Unsupported sparse_attn mode: {spec!r}; expected one of {SPARSE_ATTN_MODES}")
    raise TypeError(f"Unsupported sparse_attn spec type: {type(spec).__name__}")


def _stride_spatial_frames(
    x: mx.array,
    *,
    num_frames: int,
    grid_h: int,
    grid_w: int,
    stride: int,
) -> mx.array:
    """Phase-staggered spatial striding over `[B, H, F * gh * gw, D]` preserving exact post-RoPE keys."""
    if num_frames <= 0 or stride <= 1 or grid_h < stride or grid_w < stride:
        return x
    bsz, n_heads, _, h_dim = (int(d) for d in x.shape)
    xf = x.reshape(bsz, n_heads, num_frames, grid_h, grid_w, h_dim)
    # Uniform spatial stride keeps exact RoPE phase/norms and runs as a single Metal copy/slice;
    # stagger start offset per frame group only when frames >= 2 and dimensions allow equal sub-grid sizes.
    sub_h = (grid_h + stride - 1) // stride
    sub_w = (grid_w + stride - 1) // stride
    if grid_h % stride == 0 and grid_w % stride == 0 and num_frames > 1:
        # Stagger (oy, ox) across frames modulo stride^2 so multi-frame history covers all spatial phases
        parts: list[mx.array] = []
        n_phases = stride * stride
        for f_idx in range(num_frames):
            ph = f_idx % n_phases
            oy = ph // stride
            ox = ph % stride
            parts.append(xf[:, :, f_idx : f_idx + 1, oy::stride, ox::stride, :])
        sub = mx.concatenate(parts, axis=2)
    else:
        sub = xf[:, :, :, 0::stride, 0::stride, :]
    return sub.reshape(bsz, n_heads, num_frames * sub_h * sub_w, h_dim)


def _select_sparse_kv_from_cache(
    buf_k: mx.array,
    buf_v: mx.array,
    cur_k: mx.array,
    cur_v: mx.array,
    *,
    valid_len: int,
    sink_tokens: int,
    max_tokens: int,
    ring_cursor: int,
    grid_h: int,
    grid_w: int,
    sparse_cfg: SparseAttnConfig,
) -> tuple[mx.array, mx.array]:
    """Build compact `(k_sparse, v_sparse)` from a ring KV cache without dense mask overhead.

    Preserves Block-0 frame sinks at 1x1 resolution, handles wrapped ring-buffer chronology
    exactly, and applies either Windowed or Radial spatiotemporal token selection on past frames.
    """
    l_frame = grid_h * grid_w
    if valid_len <= 0 or l_frame <= 0 or (valid_len % l_frame) != 0:
        if valid_len <= 0:
            return cur_k, cur_v
        return (
            mx.concatenate([buf_k[:, :, :valid_len, :], cur_k], axis=2),
            mx.concatenate([buf_v[:, :, :valid_len, :], cur_v], axis=2),
        )

    eff_sink = min(valid_len, sink_tokens) if (0 < sink_tokens < max_tokens) else 0
    past_non_sink_len = valid_len - eff_sink
    past_frames = past_non_sink_len // l_frame

    if past_frames <= 0:
        if eff_sink > 0:
            return (
                mx.concatenate([buf_k[:, :, :eff_sink, :], cur_k], axis=2),
                mx.concatenate([buf_v[:, :, :eff_sink, :], cur_v], axis=2),
            )
        return cur_k, cur_v

    # Extract non-sink past in exact chronological order (oldest -> newest)
    if ring_cursor == 0 or valid_len < max_tokens:
        past_k = buf_k[:, :, eff_sink:valid_len, :]
        past_v = buf_v[:, :, eff_sink:valid_len, :]
    else:
        split = eff_sink + ring_cursor
        past_k = mx.concatenate([buf_k[:, :, split:valid_len, :], buf_k[:, :, eff_sink:split, :]], axis=2)
        past_v = mx.concatenate([buf_v[:, :, split:valid_len, :], buf_v[:, :, eff_sink:split, :]], axis=2)

    parts_k: list[mx.array] = []
    parts_v: list[mx.array] = []
    if eff_sink > 0:
        parts_k.append(buf_k[:, :, :eff_sink, :])
        parts_v.append(buf_v[:, :, :eff_sink, :])

    if sparse_cfg.mode == "window":
        keep_f = min(past_frames, max(0, int(sparse_cfg.window_frames)))
        if keep_f > 0:
            keep_toks = keep_f * l_frame
            parts_k.append(past_k[:, :, past_non_sink_len - keep_toks :, :])
            parts_v.append(past_v[:, :, past_non_sink_len - keep_toks :, :])
    elif sparse_cfg.mode == "radial":
        local_f = min(past_frames, max(0, int(sparse_cfg.radial_local_frames)))
        rem_after_local = past_frames - local_f
        mid_f = min(rem_after_local, max(0, int(sparse_cfg.radial_mid_frames)))
        far_f = rem_after_local - mid_f

        pos = 0
        if far_f > 0:
            far_toks = far_f * l_frame
            parts_k.append(
                _stride_spatial_frames(
                    past_k[:, :, pos : pos + far_toks, :],
                    num_frames=far_f,
                    grid_h=grid_h,
                    grid_w=grid_w,
                    stride=4,
                )
            )
            parts_v.append(
                _stride_spatial_frames(
                    past_v[:, :, pos : pos + far_toks, :],
                    num_frames=far_f,
                    grid_h=grid_h,
                    grid_w=grid_w,
                    stride=4,
                )
            )
            pos += far_toks
        if mid_f > 0:
            mid_toks = mid_f * l_frame
            parts_k.append(
                _stride_spatial_frames(
                    past_k[:, :, pos : pos + mid_toks, :],
                    num_frames=mid_f,
                    grid_h=grid_h,
                    grid_w=grid_w,
                    stride=2,
                )
            )
            parts_v.append(
                _stride_spatial_frames(
                    past_v[:, :, pos : pos + mid_toks, :],
                    num_frames=mid_f,
                    grid_h=grid_h,
                    grid_w=grid_w,
                    stride=2,
                )
            )
            pos += mid_toks
        if local_f > 0:
            parts_k.append(past_k[:, :, pos:, :])
            parts_v.append(past_v[:, :, pos:, :])
    else:
        parts_k.append(past_k)
        parts_v.append(past_v)

    parts_k.append(cur_k)
    parts_v.append(cur_v)
    return mx.concatenate(parts_k, axis=2), mx.concatenate(parts_v, axis=2)


def _silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


def sinusoidal_embedding_1d(dim: int, positions: mx.array, max_period: int = 10000) -> mx.array:
    """Compute Wan-compatible `[cos, sin]` 1D sinusoidal embeddings in float32."""
    half = dim // 2
    freqs = mx.exp(-math.log(max_period) * mx.arange(0, half, dtype=mx.float32) / half)
    args = positions.astype(mx.float32)[:, None] * freqs[None, :]
    emb = mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1)
    if dim % 2:
        emb = mx.concatenate([emb, mx.zeros_like(emb[:, :1])], axis=-1)
    return emb


@dataclass
class LayerKVCache:
    """Mutable per-layer preallocated ring buffer with a trailing scratch slot."""

    buf_k: mx.array
    buf_v: mx.array
    valid_len: int
    sink_tokens: int
    max_tokens: int
    ring_cursor: int = 0

    def __len__(self) -> int:
        return 2

    def __getitem__(self, idx: int) -> mx.array:
        if idx == 0 or idx == -2:
            return self.buf_k[:, :, : self.valid_len, :]
        if idx == 1 or idx == -1:
            return self.buf_v[:, :, : self.valid_len, :]
        raise IndexError(idx)

    def __iter__(self) -> Iterator[mx.array]:
        yield self.buf_k[:, :, : self.valid_len, :]
        yield self.buf_v[:, :, : self.valid_len, :]

    def ring_bounds(self) -> tuple[int, int]:
        if 0 < self.sink_tokens < self.max_tokens:
            return self.sink_tokens, self.max_tokens - self.sink_tokens
        return 0, self.max_tokens

    @classmethod
    def allocate(
        cls,
        *,
        bsz: int,
        num_heads: int,
        head_dim: int,
        max_tokens: int,
        scratch_tokens: int,
        sink_tokens: int,
        dtype: mx.Dtype,
    ) -> LayerKVCache:
        cap = max_tokens + scratch_tokens
        buf_k = mx.zeros((bsz, num_heads, cap, head_dim), dtype=dtype)
        buf_v = mx.zeros((bsz, num_heads, cap, head_dim), dtype=dtype)
        return cls(
            buf_k=buf_k,
            buf_v=buf_v,
            valid_len=0,
            sink_tokens=sink_tokens,
            max_tokens=max_tokens,
            ring_cursor=0,
        )

    @classmethod
    def from_pair(
        cls,
        past_k: mx.array,
        past_v: mx.array,
        *,
        max_tokens: int,
        scratch_tokens: int,
        sink_tokens: int,
        dtype: mx.Dtype,
    ) -> LayerKVCache:
        bsz, num_heads, valid_len, head_dim = (int(d) for d in past_k.shape)
        cap = max(max_tokens, valid_len) + scratch_tokens
        buf_k = mx.zeros((bsz, num_heads, cap, head_dim), dtype=dtype)
        buf_v = mx.zeros((bsz, num_heads, cap, head_dim), dtype=dtype)
        if valid_len > 0:
            buf_k[:, :, :valid_len, :] = past_k.astype(dtype)
            buf_v[:, :, :valid_len, :] = past_v.astype(dtype)
        return cls(
            buf_k=buf_k,
            buf_v=buf_v,
            valid_len=valid_len,
            sink_tokens=sink_tokens,
            max_tokens=max_tokens,
            ring_cursor=0,
        )

    def linearize_valid(self) -> tuple[mx.array, mx.array]:
        if self.ring_cursor == 0 or self.valid_len < self.max_tokens:
            return (
                self.buf_k[:, :, : self.valid_len, :],
                self.buf_v[:, :, : self.valid_len, :],
            )
        ring_start, _ = self.ring_bounds()
        parts_k: list[mx.array] = []
        parts_v: list[mx.array] = []
        if ring_start > 0:
            parts_k.append(self.buf_k[:, :, :ring_start, :])
            parts_v.append(self.buf_v[:, :, :ring_start, :])
        split = ring_start + self.ring_cursor
        parts_k.append(self.buf_k[:, :, split : self.valid_len, :])
        parts_v.append(self.buf_v[:, :, split : self.valid_len, :])
        parts_k.append(self.buf_k[:, :, ring_start:split, :])
        parts_v.append(self.buf_v[:, :, ring_start:split, :])
        return mx.concatenate(parts_k, axis=2), mx.concatenate(parts_v, axis=2)

    def ensure_capacity(
        self,
        *,
        bsz: int,
        num_heads: int,
        head_dim: int,
        max_tokens: int,
        scratch_tokens: int,
        sink_tokens: int,
        seq_len: int,
        dtype: mx.Dtype,
    ) -> LayerKVCache:
        if (
            self.buf_k.shape[0] != bsz
            or self.buf_k.shape[1] != num_heads
            or self.buf_k.shape[3] != head_dim
        ):
            raise ValueError(
                f"Incompatible KV cache shape {self.buf_k.shape} for (B={bsz}, H={num_heads}, D={head_dim})"
            )
        needed_cap = max(self.valid_len + seq_len, max_tokens + scratch_tokens)
        if (
            self.buf_k.dtype == dtype
            and self.max_tokens == max_tokens
            and self.sink_tokens == sink_tokens
            and int(self.buf_k.shape[2]) >= needed_cap
        ):
            return self
        lin_k, lin_v = self.linearize_valid()
        return LayerKVCache.from_pair(
            lin_k,
            lin_v,
            max_tokens=max_tokens,
            scratch_tokens=max(scratch_tokens, seq_len),
            sink_tokens=sink_tokens,
            dtype=dtype,
        )

    def commit(self, seq_len: int) -> None:
        total_toks = self.valid_len + seq_len
        if total_toks <= self.max_tokens:
            self.valid_len = total_toks
            return
        ring_start, ring_len = self.ring_bounds()
        overflow = total_toks - self.max_tokens
        if overflow >= ring_len:
            src_start = total_toks - ring_len
            self.buf_k[:, :, ring_start : self.max_tokens, :] = self.buf_k[:, :, src_start:total_toks, :]
            self.buf_v[:, :, ring_start : self.max_tokens, :] = self.buf_v[:, :, src_start:total_toks, :]
            self.ring_cursor = 0
            self.valid_len = self.max_tokens
            return
        src_k = self.buf_k[:, :, self.max_tokens : total_toks, :]
        src_v = self.buf_v[:, :, self.max_tokens : total_toks, :]
        first = min(overflow, ring_len - self.ring_cursor)
        dst0 = ring_start + self.ring_cursor
        self.buf_k[:, :, dst0 : dst0 + first, :] = src_k[:, :, :first, :]
        self.buf_v[:, :, dst0 : dst0 + first, :] = src_v[:, :, :first, :]
        rem = overflow - first
        if rem > 0:
            self.buf_k[:, :, ring_start : ring_start + rem, :] = src_k[:, :, first:, :]
            self.buf_v[:, :, ring_start : ring_start + rem, :] = src_v[:, :, first:, :]
        self.ring_cursor = (self.ring_cursor + overflow) % ring_len
        self.valid_len = self.max_tokens


KVCacheEntry = LayerKVCache | tuple[mx.array, mx.array] | None


class CausalWanMlxModel:
    """Native Apple Silicon MLX implementation of Causal Wan 2.1 DiT with KV caching."""

    def __init__(
        self,
        weights: dict[str, mx.array],
        config: CausalWanConfig | None = None,
        *,
        compile_model: bool = False,
    ) -> None:
        self.weights = weights
        self.cfg = config or CausalWanConfig()
        self.compute_dtype = mx.float16
        self.compile_model = bool(compile_model)
        self._freqs_t, self._freqs_h, self._freqs_w = self._build_rope_tables(max_pos=1024)
        self._compiled_blocks: dict[tuple[Any, ...], Any] = {}
        self._precast_layer_params()

    def _precast_layer_params(self) -> None:
        """Pre-cast small biases/norms/modulations once to avoid repeated per-step graph casts."""
        self._bias_f16: dict[str, mx.array] = {}
        self._bias_f32: dict[str, mx.array] = {}
        self._norm_f32: dict[str, mx.array] = {}
        self._mod_f32: dict[str, mx.array] = {}
        for k, v in self.weights.items():
            if k.endswith(".bias"):
                self._bias_f32[k] = v.astype(mx.float32)
                self._bias_f16[k] = v.astype(self.compute_dtype)
            elif "norm" in k and k.endswith(".weight"):
                self._norm_f32[k] = v.astype(mx.float32)
            elif k.endswith(".modulation"):
                self._mod_f32[k] = v.astype(mx.float32)

    @classmethod
    def from_pretrained(
        cls,
        model_dir: Path | None = None,
        *,
        precision: str = "auto",
        compile_model: bool = False,
    ) -> CausalWanMlxModel:
        mdir = Path(model_dir) if model_dir is not None else SELF_FORCING_DIR
        pref = precision.strip().lower()
        w4, c4 = mdir / "mlx_causal_dit_int4.safetensors", mdir / "config_int4.json"
        w8, c8 = mdir / "mlx_causal_dit_int8.safetensors", mdir / "config.json"

        if pref == "int4":
            w_path, c_path = w4, c4
        elif pref == "int8":
            w_path, c_path = w8, c8
        elif pref == "auto":
            w_path, c_path = (w8, c8) if w8.is_file() else (w4, c4)
        else:
            raise ValueError(f"Unsupported CausalWan precision: {precision!r} (expected 'auto', 'int4', or 'int8')")

        if not w_path.is_file():
            raise FileNotFoundError(
                f"Missing Self-Forcing MLX {pref} weights at {w_path}. Run `nmr-live setup` first."
            )
        cfg = CausalWanConfig.from_json(c_path) if c_path.is_file() else CausalWanConfig()
        weights = mx.load(str(w_path))
        assert isinstance(weights, dict)
        return cls(weights=weights, config=cfg, compile_model=compile_model)

    def _build_rope_tables(self, max_pos: int = 1024) -> tuple[mx.array, mx.array, mx.array]:
        hd = self.cfg.head_dim
        rope_dims = (hd - 4 * (hd // 6), 2 * (hd // 6), 2 * (hd // 6))
        pos = np.arange(max_pos, dtype=np.float64)
        tables = []
        for axis_dim in rope_dims:
            idx = np.arange(0, axis_dim, 2, dtype=np.float64)[: (axis_dim // 2)]
            inv_freq = 1.0 / (10000.0 ** (idx / float(axis_dim)))
            angles = np.outer(pos, inv_freq).astype(np.float32)
            tables.append(mx.array(angles))
        return tables[0], tables[1], tables[2]

    def build_block_rope(
        self,
        *,
        start_frame: int,
        num_frames: int,
        grid_h: int,
        grid_w: int,
    ) -> tuple[mx.array, mx.array]:
        """Return `(cos_half, sin_half)` of shape `[1, F*gh*gw, 1, head_dim//2]` in float32."""
        ft = self._freqs_t[start_frame : start_frame + num_frames][:, None, None, :]
        fh = self._freqs_h[:grid_h][None, :, None, :]
        fw = self._freqs_w[:grid_w][None, None, :, :]
        shape_bcast = (num_frames, grid_h, grid_w)
        angles = mx.concatenate(
            [
                mx.broadcast_to(ft, (*shape_bcast, ft.shape[-1])),
                mx.broadcast_to(fh, (*shape_bcast, fh.shape[-1])),
                mx.broadcast_to(fw, (*shape_bcast, fw.shape[-1])),
            ],
            axis=-1,
        ).reshape(1, num_frames * grid_h * grid_w, 1, -1)
        return mx.cos(angles), mx.sin(angles)

    @staticmethod
    def _apply_rope(x: mx.array, cos_half: mx.array, sin_half: mx.array) -> mx.array:
        """Apply complex-pair causal 3D RoPE to `[B, L, H, D]`."""
        x_f = x.astype(mx.float32)
        xr = x_f[..., 0::2]
        xi = x_f[..., 1::2]
        out_r = xr * cos_half - xi * sin_half
        out_i = xr * sin_half + xi * cos_half
        out = mx.stack([out_r, out_i], axis=-1).reshape(x_f.shape)
        return out.astype(x.dtype)

    def _linear(self, x: mx.array, prefix: str, *, out_dtype: mx.Dtype | None = None) -> mx.array:
        w = self.weights[f"{prefix}.weight"]
        s_key = f"{prefix}.weight.scales"
        if s_key in self.weights:
            scales = self.weights[s_key]
            biases = self.weights[f"{prefix}.weight.biases"]
            y = mx.quantized_matmul(
                x.astype(scales.dtype),
                w,
                scales,
                biases,
                transpose=True,
                group_size=self.cfg.quant_group_size,
                bits=self.cfg.quant_bits,
                mode="affine",
            )
        else:
            y = mx.matmul(x.astype(w.dtype), w.T)
        b_key = f"{prefix}.bias"
        if b_key in self.weights:
            if out_dtype == self.compute_dtype and y.dtype == self.compute_dtype and b_key in self._bias_f16:
                y = y + self._bias_f16[b_key]
            else:
                bias_f32 = self._bias_f32.get(b_key, self.weights[b_key].astype(mx.float32))
                y = y.astype(mx.float32) + bias_f32
        return y.astype(out_dtype) if (out_dtype is not None and y.dtype != out_dtype) else y

    def _run_layer_core(
        self,
        idx: int,
        hidden: mx.array,
        e_proj: mx.array,
        cos_half: mx.array,
        sin_half: mx.array,
        k_ch: mx.array,
        v_ch: mx.array,
        buf_k: mx.array | None,
        buf_v: mx.array | None,
        *,
        valid_len: int = 0,
        sink_tokens: int = 0,
        max_tokens: int = 0,
        ring_cursor: int = 0,
        grid_h: int = 0,
        grid_w: int = 0,
        sparse_cfg: SparseAttnConfig | None = None,
        cross_mask: mx.array | None = None,
        bsz: int,
        num_frames: int,
        l_frame: int,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Run one Causal Wan transformer layer and return `(hidden, out_k, out_v)`."""
        seq_len = num_frames * l_frame
        n_heads, h_dim = self.cfg.num_heads, self.cfg.head_dim
        scale = float(h_dim) ** -0.5
        pfx = f"blocks.{idx}"
        blk_mod = self._mod_f32[f"{pfx}.modulation"]
        mod = blk_mod[:, None, :, :] + e_proj
        e0 = mod[:, :, 0:1, :]
        e1 = mod[:, :, 1:2, :]
        e2 = mod[:, :, 2:3, :]
        e3 = mod[:, :, 3:4, :]
        e4 = mod[:, :, 4:5, :]
        e5 = mod[:, :, 5:6, :]

        # Self-attention
        h_norm1 = mx.fast.layer_norm(hidden, None, None, self.cfg.eps).reshape(
            bsz, num_frames, l_frame, self.cfg.dim
        )
        h_sa_in = (h_norm1 * (1.0 + e1) + e0).reshape(bsz, seq_len, self.cfg.dim).astype(self.compute_dtype)

        sa = f"{pfx}.self_attn"
        q = self._linear(h_sa_in, f"{sa}.q", out_dtype=mx.float32)
        k = self._linear(h_sa_in, f"{sa}.k", out_dtype=mx.float32)
        v = self._linear(h_sa_in, f"{sa}.v", out_dtype=self.compute_dtype)
        q = mx.fast.rms_norm(q, self._norm_f32.get(f"{sa}.norm_q.weight"), self.cfg.eps)
        k = mx.fast.rms_norm(k, self._norm_f32.get(f"{sa}.norm_k.weight"), self.cfg.eps)

        q = self._apply_rope(q.reshape(bsz, seq_len, n_heads, h_dim), cos_half, sin_half)
        k = self._apply_rope(k.reshape(bsz, seq_len, n_heads, h_dim), cos_half, sin_half)
        q_h = q.astype(self.compute_dtype).transpose(0, 2, 1, 3)
        k_h = k.astype(self.compute_dtype).transpose(0, 2, 1, 3)
        v_h = v.reshape(bsz, seq_len, n_heads, h_dim).transpose(0, 2, 1, 3)

        use_sparse = (
            sparse_cfg is not None
            and sparse_cfg.is_layer_sparse(idx, self.cfg.num_layers)
            and buf_k is not None
            and buf_v is not None
            and valid_len > 0
            and grid_h > 0
            and grid_w > 0
        )
        if buf_k is not None and buf_v is not None:
            end_len = valid_len + seq_len
            buf_k[:, :, valid_len:end_len, :] = k_h
            buf_v[:, :, valid_len:end_len, :] = v_h
            if use_sparse:
                assert sparse_cfg is not None
                k_all, v_all = _select_sparse_kv_from_cache(
                    buf_k,
                    buf_v,
                    k_h,
                    v_h,
                    valid_len=valid_len,
                    sink_tokens=sink_tokens,
                    max_tokens=max_tokens,
                    ring_cursor=ring_cursor,
                    grid_h=grid_h,
                    grid_w=grid_w,
                    sparse_cfg=sparse_cfg,
                )
            else:
                k_all = buf_k[:, :, :end_len, :]
                v_all = buf_v[:, :, :end_len, :]
            out_k, out_v = buf_k, buf_v
        else:
            k_all, v_all = k_h, v_h
            out_k, out_v = k_h, v_h

        sa_out = mx.fast.scaled_dot_product_attention(q_h, k_all, v_all, scale=scale, mask=None)
        sa_out = sa_out.transpose(0, 2, 1, 3).reshape(bsz, seq_len, self.cfg.dim)
        sa_out = self._linear(sa_out, f"{sa}.o", out_dtype=mx.float32)
        hidden = (
            hidden.reshape(bsz, num_frames, l_frame, self.cfg.dim)
            + sa_out.reshape(bsz, num_frames, l_frame, self.cfg.dim) * e2
        ).reshape(bsz, seq_len, self.cfg.dim)

        # Cross-attention (cached prompt K/V)
        ca = f"{pfx}.cross_attn"
        h_norm3 = mx.fast.layer_norm(
            hidden,
            self._norm_f32.get(f"{pfx}.norm3.weight"),
            self._bias_f32.get(f"{pfx}.norm3.bias"),
            self.cfg.eps,
        ).astype(self.compute_dtype)
        q_c = self._linear(h_norm3, f"{ca}.q", out_dtype=mx.float32)
        q_c = mx.fast.rms_norm(q_c, self._norm_f32.get(f"{ca}.norm_q.weight"), self.cfg.eps)
        q_ch = q_c.astype(self.compute_dtype).reshape(bsz, seq_len, n_heads, h_dim).transpose(0, 2, 1, 3)
        ca_out = mx.fast.scaled_dot_product_attention(q_ch, k_ch, v_ch, scale=scale, mask=cross_mask)
        ca_out = ca_out.transpose(0, 2, 1, 3).reshape(bsz, seq_len, self.cfg.dim)
        hidden = hidden + self._linear(ca_out, f"{ca}.o", out_dtype=mx.float32)

        # FFN
        h_norm2 = mx.fast.layer_norm(hidden, None, None, self.cfg.eps).reshape(
            bsz, num_frames, l_frame, self.cfg.dim
        )
        h_ffn_in = (h_norm2 * (1.0 + e4) + e3).reshape(bsz, seq_len, self.cfg.dim).astype(self.compute_dtype)
        ffn_h = self._linear(h_ffn_in, f"{pfx}.ffn.0", out_dtype=self.compute_dtype)
        ffn_h = nn.gelu_approx(ffn_h)
        ffn_out = self._linear(ffn_h, f"{pfx}.ffn.2", out_dtype=mx.float32)
        hidden = (
            hidden.reshape(bsz, num_frames, l_frame, self.cfg.dim)
            + ffn_out.reshape(bsz, num_frames, l_frame, self.cfg.dim) * e5
        ).reshape(bsz, seq_len, self.cfg.dim)
        return hidden, out_k, out_v

    def _get_compiled_layer(
        self,
        idx: int,
        *,
        has_buf: bool,
        valid_len: int,
        sink_tokens: int = 0,
        max_tokens: int = 0,
        ring_cursor: int = 0,
        grid_h: int = 0,
        grid_w: int = 0,
        sparse_cfg: SparseAttnConfig | None = None,
        need_kv: bool,
        has_cross_mask: bool = False,
        bsz: int,
        num_frames: int,
        l_frame: int,
    ):
        sparse_active = sparse_cfg is not None and sparse_cfg.is_layer_sparse(idx, self.cfg.num_layers) and valid_len > 0
        key = (
            idx,
            has_buf,
            valid_len,
            need_kv,
            has_cross_mask,
            bsz,
            num_frames,
            l_frame,
            sparse_cfg if sparse_active else None,
            sink_tokens if sparse_active else 0,
            max_tokens if sparse_active else 0,
            ring_cursor if sparse_active else 0,
            grid_h if sparse_active else 0,
            grid_w if sparse_active else 0,
        )
        fn = self._compiled_blocks.get(key)
        if fn is not None:
            return fn

        def _step(hidden, e_proj, cos_h, sin_h, k_ch, v_ch, *extra):
            pos = 0
            buf_k = extra[pos] if has_buf else None
            buf_v = extra[pos + 1] if has_buf else None
            if has_buf:
                pos += 2
            c_mask = extra[pos] if has_cross_mask else None
            h, out_k, out_v = self._run_layer_core(
                idx,
                hidden,
                e_proj,
                cos_h,
                sin_h,
                k_ch,
                v_ch,
                buf_k,
                buf_v,
                valid_len=valid_len,
                sink_tokens=sink_tokens,
                max_tokens=max_tokens,
                ring_cursor=ring_cursor,
                grid_h=grid_h,
                grid_w=grid_w,
                sparse_cfg=sparse_cfg,
                cross_mask=c_mask,
                bsz=bsz,
                num_frames=num_frames,
                l_frame=l_frame,
            )
            return (h, out_k, out_v) if need_kv else h

        compiled = mx.compile(_step)
        self._compiled_blocks[key] = compiled
        return compiled

    def encode_cross_kv(self, context: np.ndarray | mx.array) -> list[tuple[mx.array, mx.array]]:
        """Project prompt embeddings `[B, L_ctx, 4096]` into cached cross-attention K/V for all layers."""
        ctx_mx = context if isinstance(context, mx.array) else mx.array(np.asarray(context, dtype=np.float32))
        if ctx_mx.ndim == 2:
            ctx_mx = ctx_mx[None, :, :]
        h = self._linear(ctx_mx.astype(mx.float32), "text_embedding.0", out_dtype=mx.float32)
        h = nn.gelu_approx(h)
        ctx = self._linear(h, "text_embedding.2", out_dtype=self.compute_dtype)

        bsz, l_ctx, _ = ctx.shape
        n_heads, h_dim = self.cfg.num_heads, self.cfg.head_dim
        cross_kv: list[tuple[mx.array, mx.array]] = []
        for idx in range(self.cfg.num_layers):
            pfx = f"blocks.{idx}.cross_attn"
            k = self._linear(ctx, f"{pfx}.k", out_dtype=mx.float32)
            nk_w = self.weights.get(f"{pfx}.norm_k.weight")
            k = mx.fast.rms_norm(k, nk_w.astype(mx.float32) if nk_w is not None else None, self.cfg.eps)
            v = self._linear(ctx, f"{pfx}.v", out_dtype=self.compute_dtype)
            k_h = k.astype(self.compute_dtype).reshape(bsz, l_ctx, n_heads, h_dim).transpose(0, 2, 1, 3)
            v_h = v.reshape(bsz, l_ctx, n_heads, h_dim).transpose(0, 2, 1, 3)
            mx.eval(k_h, v_h)
            cross_kv.append((k_h, v_h))
        return cross_kv

    def forward_block(
        self,
        x: mx.array,
        timestep: float | mx.array,
        *,
        cross_kv_cache: list[tuple[mx.array, mx.array]],
        cross_mask: mx.array | None = None,
        kv_cache: list[KVCacheEntry] | None = None,
        start_frame: int = 0,
        is_cache_update: bool = False,
        sink_frames: int = 3,
        max_kv_frames: int = 21,
        sparse_attn: SparseAttnConfig | str | bool | None = None,
    ) -> tuple[mx.array, list[KVCacheEntry]]:
        """Run Causal Wan DiT forward over `[B, 16, F, H, W]` with causal rolling KV cache."""
        sparse_cfg = normalize_sparse_attn(sparse_attn)
        bsz, channels, num_frames, lat_h, lat_w = x.shape
        pt, ph, pw = self.cfg.patch_size
        if pt != 1 or lat_h % ph != 0 or lat_w % pw != 0:
            raise ValueError(f"Latent shape {x.shape} incompatible with patch_size={self.cfg.patch_size}")
        grid_h, grid_w = lat_h // ph, lat_w // pw
        l_frame = grid_h * grid_w
        seq_len = num_frames * l_frame
        n_heads, h_dim = self.cfg.num_heads, self.cfg.head_dim

        if kv_cache is None:
            new_kv_cache: list[KVCacheEntry] = [None] * self.cfg.num_layers
        else:
            new_kv_cache = list(kv_cache)

        # Patchify matching Conv3d [O, C, 1, 2, 2] flatten order (c, kh, kw)
        xp = x.reshape(bsz, channels, num_frames, grid_h, ph, grid_w, pw)
        xp = xp.transpose(0, 2, 3, 5, 1, 4, 6).reshape(bsz, seq_len, channels * ph * pw)
        hidden = self._linear(xp, "patch_embedding", out_dtype=mx.float32)

        # Time embedding [B, F, dim] and time projection [B, F, 6, dim]
        if isinstance(timestep, (int, float)):
            t_arr = mx.full((bsz * num_frames,), float(timestep), dtype=mx.float32)
        else:
            t_arr = timestep.astype(mx.float32)
            if t_arr.ndim == 0 or t_arr.size == 1:
                t_arr = mx.broadcast_to(t_arr.reshape(1), (bsz * num_frames,))
            elif t_arr.ndim == 2:
                t_arr = t_arr.reshape(bsz * num_frames)
        t_sin = sinusoidal_embedding_1d(self.cfg.freq_dim, t_arr)
        e_raw = self._linear(t_sin, "time_embedding.0", out_dtype=mx.float32)
        e_raw = _silu(e_raw)
        e_raw = self._linear(e_raw, "time_embedding.2", out_dtype=mx.float32).reshape(bsz, num_frames, self.cfg.dim)
        e_proj = self._linear(_silu(e_raw), "time_projection.1", out_dtype=mx.float32).reshape(
            bsz, num_frames, 6, self.cfg.dim
        )

        cos_half, sin_half = self.build_block_rope(
            start_frame=start_frame,
            num_frames=num_frames,
            grid_h=grid_h,
            grid_w=grid_w,
        )

        sink_tokens = max(0, int(sink_frames)) * l_frame
        max_tokens = max(num_frames, int(max_kv_frames)) * l_frame
        scratch_tokens = max(num_frames, self.cfg.num_frame_per_block) * l_frame

        for idx in range(self.cfg.num_layers):
            past = new_kv_cache[idx]
            k_ch, v_ch = cross_kv_cache[idx]

            cache: LayerKVCache | None
            if past is None:
                cache = (
                    LayerKVCache.allocate(
                        bsz=bsz,
                        num_heads=n_heads,
                        head_dim=h_dim,
                        max_tokens=max_tokens,
                        scratch_tokens=scratch_tokens,
                        sink_tokens=sink_tokens,
                        dtype=self.compute_dtype,
                    )
                    if is_cache_update
                    else None
                )
            elif isinstance(past, LayerKVCache):
                cache = past.ensure_capacity(
                    bsz=bsz,
                    num_heads=n_heads,
                    head_dim=h_dim,
                    max_tokens=max_tokens,
                    scratch_tokens=scratch_tokens,
                    sink_tokens=sink_tokens,
                    seq_len=seq_len,
                    dtype=self.compute_dtype,
                )
            else:
                cache = LayerKVCache.from_pair(
                    past[0],
                    past[1],
                    max_tokens=max_tokens,
                    scratch_tokens=scratch_tokens,
                    sink_tokens=sink_tokens,
                    dtype=self.compute_dtype,
                )

            has_buf = cache is not None
            valid_len = cache.valid_len if cache is not None else 0
            ring_cursor = cache.ring_cursor if cache is not None else 0

            if self.compile_model:
                step_fn = self._get_compiled_layer(
                    idx,
                    has_buf=has_buf,
                    valid_len=valid_len,
                    sink_tokens=sink_tokens,
                    max_tokens=max_tokens,
                    ring_cursor=ring_cursor,
                    grid_h=grid_h,
                    grid_w=grid_w,
                    sparse_cfg=sparse_cfg,
                    need_kv=is_cache_update,
                    has_cross_mask=cross_mask is not None,
                    bsz=bsz,
                    num_frames=num_frames,
                    l_frame=l_frame,
                )
                extra: list[mx.array] = []
                if cache is not None:
                    extra.extend((cache.buf_k, cache.buf_v))
                if cross_mask is not None:
                    extra.append(cross_mask)
                res = step_fn(hidden, e_proj, cos_half, sin_half, k_ch, v_ch, *extra)
                if is_cache_update:
                    hidden, out_k, out_v = res
                else:
                    hidden = res
                    out_k = out_v = None
            else:
                hidden, out_k, out_v = self._run_layer_core(
                    idx,
                    hidden,
                    e_proj,
                    cos_half,
                    sin_half,
                    k_ch,
                    v_ch,
                    cache.buf_k if cache is not None else None,
                    cache.buf_v if cache is not None else None,
                    valid_len=valid_len,
                    sink_tokens=sink_tokens,
                    max_tokens=max_tokens,
                    ring_cursor=ring_cursor,
                    grid_h=grid_h,
                    grid_w=grid_w,
                    sparse_cfg=sparse_cfg,
                    cross_mask=cross_mask,
                    bsz=bsz,
                    num_frames=num_frames,
                    l_frame=l_frame,
                )

            if is_cache_update:
                assert cache is not None and out_k is not None and out_v is not None
                cache.buf_k = out_k
                cache.buf_v = out_v
                cache.commit(seq_len)
                new_kv_cache[idx] = cache

        # Causal head + unpatchify
        head_mod = self._mod_f32["head.modulation"]
        e_head = head_mod[:, None, :, :] + e_raw[:, :, None, :]
        h_shift = e_head[:, :, 0:1, :]
        h_scale = e_head[:, :, 1:2, :]
        h_out = mx.fast.layer_norm(hidden, None, None, self.cfg.eps).reshape(
            bsz, num_frames, l_frame, self.cfg.dim
        )
        h_out = (h_out * (1.0 + h_scale) + h_shift).reshape(bsz, seq_len, self.cfg.dim)
        patches = self._linear(h_out, "head.head", out_dtype=mx.float32)
        patches = patches.reshape(bsz, num_frames, grid_h, grid_w, ph, pw, self.cfg.out_dim)
        lat = patches.transpose(0, 6, 1, 2, 4, 3, 5).reshape(bsz, self.cfg.out_dim, num_frames, lat_h, lat_w)
        return lat, new_kv_cache


def compute_dmd_schedule(
    *,
    shift: float = 5.0,
    steps: tuple[int, ...] = (1000, 750, 500, 250),
) -> list[tuple[float, float]]:
    """Return `[(timestep, sigma), ...]` matching Self-Forcing FlowMatchScheduler(shift=5.0)."""
    s = np.linspace(1.0, 0.0, 1001, dtype=np.float64)[:-1]
    sigmas = shift * s / (1.0 + (shift - 1.0) * s)
    ts = sigmas * 1000.0
    ts_ext = np.concatenate([ts, [0.0]])
    sigmas_ext = np.concatenate([sigmas, [0.0]])
    out: list[tuple[float, float]] = []
    for step in steps:
        idx = max(0, min(1000, 1000 - int(step)))
        out.append((float(ts_ext[idx]), float(sigmas_ext[idx])))
    return out


class CausalWanMlxStreamer:
    """Interactive causal block streamer with rolling KV cache and mid-stream prompt steering."""

    def __init__(
        self,
        *,
        prompt: str,
        height: int = 288,
        width: int = 512,
        seed: int = 42,
        sink_frames: int = 3,
        max_kv_frames: int = 21,
        precision: str = "auto",
        compile_model: bool = False,
        num_steps: int = 3,
        skip_clean_kv_pass: bool = True,
        sparse_attn: SparseAttnConfig | str | bool | None = None,
        model: CausalWanMlxModel | None = None,
        model_dir: Path | None = None,
        umt5_dir: Path | None = None,
    ) -> None:
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(f"Height/width must be divisible by 16 (patch=2 * vae=8), got {width}x{height}")
        mx.clear_cache()
        mx.reset_peak_memory()
        self.umt5_dir = Path(umt5_dir) if umt5_dir is not None else FASTMETAL_MODEL_DIR
        mdir = Path(model_dir) if model_dir is not None else SELF_FORCING_DIR
        cfg_ref = model.cfg if model is not None else (
            CausalWanConfig.from_json(mdir / "config.json") if (mdir / "config.json").is_file() else CausalWanConfig()
        )
        init_embeds, _ = _encode_prompt_umt5(
            model_root=self.umt5_dir,
            prompt=prompt,
            max_sequence_length=cfg_ref.text_len,
            use_cache=True,
        )
        self.model = model or CausalWanMlxModel.from_pretrained(
            model_dir,
            precision=precision,
            compile_model=compile_model,
        )
        self.cfg = self.model.cfg
        self.height = int(height)
        self.width = int(width)
        self.lat_h = self.height // 8
        self.lat_w = self.width // 8
        self.block_frames = self.cfg.num_frame_per_block
        self.sink_frames = int(sink_frames)
        self.max_kv_frames = int(max_kv_frames)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.skip_clean_kv_pass = bool(skip_clean_kv_pass)
        self.sparse_attn = normalize_sparse_attn(sparse_attn)

        base_steps = tuple(self.cfg.denoising_step_list)
        n_s = max(1, min(len(base_steps), int(num_steps)))
        step_slice = (1000, 500) if n_s == 2 else base_steps[:n_s]
        self.schedule = compute_dmd_schedule(
            shift=self.cfg.timestep_shift,
            steps=step_slice,
        )
        self.kv_cache: list[KVCacheEntry] = [None] * self.cfg.num_layers
        self.last_clean_block: mx.array | None = None
        self.frame_offset = 0
        self.block_idx = 0
        self.active_prompt = prompt
        self.cross_kv: list[tuple[mx.array, mx.array]] = self.model.encode_cross_kv(init_embeds)
        self._cross_kv_dst: list[tuple[mx.array, mx.array]] | None = None
        self._cross_kv_concat: list[tuple[mx.array, mx.array]] | None = None
        self._transition_alphas: list[float] = []
        self._transition_total: int = 0
        self._transition_step: int = 0
        self._transition_kv_recache: bool = True
        self._transition_recache_frames: int = 1
        self._transition_recache_sigma: float = 0.0

    @staticmethod
    def _progressive_alphas(n_trans: int) -> list[float]:
        if n_trans <= 1:
            return []
        if n_trans == 2:
            return [0.65, 1.0]
        if n_trans == 3:
            return [0.60, 0.85, 1.0]
        return [round(0.55 + 0.45 * (i / (n_trans - 1)), 3) for i in range(n_trans)]

    def _recache_from_last_block(
        self,
        *,
        cross_kv_cache: list[tuple[mx.array, mx.array]],
        cross_mask: mx.array | None,
        recache_frames: int,
        recache_noise_sigma: float,
    ) -> float:
        assert self.last_clean_block is not None
        t0 = time.perf_counter()
        k = min(max(1, int(recache_frames)), int(self.last_clean_block.shape[2]))
        seed_lat = self.last_clean_block[:, :, -k:, :, :]
        if recache_noise_sigma > 0.0:
            sigma = float(recache_noise_sigma)
            noise = mx.array(self.rng.standard_normal(seed_lat.shape).astype(np.float32), dtype=mx.float32)
            seed_lat = (1.0 - sigma) * seed_lat + sigma * noise
            recache_t = sigma * 1000.0
        else:
            recache_t = 0.0
        self.kv_cache = [None] * self.cfg.num_layers
        self.frame_offset = 0
        _, fresh_kv = self.model.forward_block(
            seed_lat,
            recache_t,
            cross_kv_cache=cross_kv_cache,
            cross_mask=cross_mask,
            kv_cache=None,
            start_frame=0,
            is_cache_update=True,
            sink_frames=self.sink_frames,
            max_kv_frames=self.max_kv_frames,
        )
        kv_arrays = [arr for kv in fresh_kv if kv is not None for arr in kv]
        if kv_arrays:
            mx.eval(*kv_arrays)
        self.kv_cache = fresh_kv
        self.frame_offset = k
        return time.perf_counter() - t0

    def _make_cross_mask(self, alpha: float) -> mx.array:
        l_ctx = int(self.cross_kv[0][0].shape[2])
        a = max(1e-6, min(1.0 - 1e-6, float(alpha)))
        return mx.concatenate(
            [
                mx.full((1, 1, 1, l_ctx), math.log(1.0 - a), dtype=self.model.compute_dtype),
                mx.full((1, 1, 1, l_ctx), math.log(a), dtype=self.model.compute_dtype),
            ],
            axis=-1,
        )

    def steer_prompt(
        self,
        new_prompt: str,
        *,
        kv_recache: bool = True,
        recache_frames: int | None = None,
        recache_noise_sigma: float | None = None,
        transition_blocks: int = 1,
    ) -> float:
        """Encode ``new_prompt``, refresh cross-attention K/V, and optionally run progressive KV-Recache."""
        t0 = time.perf_counter()
        prompt_embeds, _ = _encode_prompt_umt5(
            model_root=self.umt5_dir,
            prompt=new_prompt,
            max_sequence_length=self.cfg.text_len,
            use_cache=True,
        )
        dst_kv = self.model.encode_cross_kv(prompt_embeds)
        n_trans = max(1, int(transition_blocks))
        eff_recache_frames = int(recache_frames) if recache_frames is not None else 1
        eff_sigma = float(recache_noise_sigma) if recache_noise_sigma is not None else (0.08 if n_trans > 1 else 0.0)

        if n_trans == 1:
            self._cross_kv_concat = None
            self._cross_kv_dst = None
            self._transition_alphas = []
            self._transition_total = 0
            self._transition_step = 0
            self._transition_kv_recache = bool(kv_recache)
            self._transition_recache_frames = eff_recache_frames
            self._transition_recache_sigma = eff_sigma
            self.cross_kv = dst_kv
            recache_cross_kv = self.cross_kv
            recache_cross_mask: mx.array | None = None
        else:
            src_kv = self._cross_kv_dst if self._cross_kv_dst is not None else self.cross_kv
            concat_kv = [
                (mx.concatenate([ka, kb], axis=2), mx.concatenate([va, vb], axis=2))
                for (ka, va), (kb, vb) in zip(src_kv, dst_kv)
            ]
            mx.eval(*[arr for kv in concat_kv for arr in kv])
            self._cross_kv_concat = concat_kv
            self._cross_kv_dst = dst_kv
            self._transition_alphas = self._progressive_alphas(n_trans)
            self._transition_total = n_trans
            self._transition_step = 0
            self._transition_kv_recache = bool(kv_recache)
            self._transition_recache_frames = eff_recache_frames
            self._transition_recache_sigma = eff_sigma
            recache_cross_kv = concat_kv
            recache_cross_mask = self._make_cross_mask(self._transition_alphas[0])

        if kv_recache and self.last_clean_block is not None:
            self._recache_from_last_block(
                cross_kv_cache=recache_cross_kv,
                cross_mask=recache_cross_mask,
                recache_frames=eff_recache_frames,
                recache_noise_sigma=eff_sigma,
            )
        self.active_prompt = new_prompt
        return time.perf_counter() - t0

    def step_block(
        self,
        prompt: str | None = None,
        *,
        kv_recache: bool = True,
        recache_frames: int | None = None,
        recache_noise_sigma: float | None = None,
        transition_blocks: int = 1,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Denoise one causal 3-frame latent block `[1, 16, 3, lat_h, lat_w]` and commit KV cache."""
        steer_s = 0.0
        just_steered = prompt is not None and prompt != self.active_prompt
        if just_steered:
            assert prompt is not None
            steer_s = self.steer_prompt(
                prompt,
                kv_recache=kv_recache,
                recache_frames=recache_frames,
                recache_noise_sigma=recache_noise_sigma,
                transition_blocks=transition_blocks,
            )

        if self._transition_alphas:
            alpha = self._transition_alphas.pop(0)
            self._transition_step += 1
            steer_progress = f"{self._transition_step}/{self._transition_total}"
            if alpha >= 0.999 or not self._transition_alphas:
                if self._cross_kv_dst is not None:
                    self.cross_kv = self._cross_kv_dst
                self._cross_kv_concat = None
                self._cross_kv_dst = None
                self._transition_alphas = []
                step_cross_kv = self.cross_kv
                step_cross_mask: mx.array | None = None
                steer_alpha = 1.0
            else:
                assert self._cross_kv_concat is not None
                step_cross_kv = self._cross_kv_concat
                step_cross_mask = self._make_cross_mask(alpha)
                steer_alpha = alpha
        else:
            step_cross_kv = self.cross_kv
            step_cross_mask = None
            steer_alpha = 1.0
            steer_progress = ""

        t0 = time.perf_counter()
        noise = self.rng.standard_normal((1, self.cfg.in_dim, self.block_frames, self.lat_h, self.lat_w)).astype(
            np.float32
        )
        xt = mx.array(noise, dtype=mx.float32)

        x0_pred = xt
        inline_kv: list[KVCacheEntry] | None = None
        last_step_idx = len(self.schedule) - 1
        for step_idx, (t_val, sigma_t) in enumerate(self.schedule):
            capture_here = self.skip_clean_kv_pass and (step_idx == last_step_idx)
            flow_pred, cand_kv = self.model.forward_block(
                xt,
                t_val,
                cross_kv_cache=step_cross_kv,
                cross_mask=step_cross_mask,
                kv_cache=self.kv_cache,
                start_frame=self.frame_offset,
                is_cache_update=capture_here,
                sink_frames=self.sink_frames,
                max_kv_frames=self.max_kv_frames,
                sparse_attn=self.sparse_attn,
            )
            if capture_here:
                inline_kv = cand_kv
            x0_pred = xt - sigma_t * flow_pred
            if step_idx < last_step_idx:
                next_sigma = self.schedule[step_idx + 1][1]
                renoise = mx.array(
                    self.rng.standard_normal(x0_pred.shape).astype(np.float32),
                    dtype=mx.float32,
                )
                xt = (1.0 - next_sigma) * x0_pred + next_sigma * renoise
            else:
                xt = x0_pred
            mx.eval(x0_pred, xt)
        denoise_s = time.perf_counter() - t0

        t_kv0 = time.perf_counter()
        if self.skip_clean_kv_pass and inline_kv is not None:
            updated_kv = inline_kv
        else:
            _, updated_kv = self.model.forward_block(
                x0_pred,
                0.0,
                cross_kv_cache=step_cross_kv,
                cross_mask=step_cross_mask,
                kv_cache=self.kv_cache,
                start_frame=self.frame_offset,
                is_cache_update=True,
                sink_frames=self.sink_frames,
                max_kv_frames=self.max_kv_frames,
                sparse_attn=self.sparse_attn,
            )
        kv_arrays = [arr for kv in updated_kv if kv is not None for arr in kv]
        if kv_arrays:
            mx.eval(*kv_arrays)
        self.kv_cache = updated_kv
        self.last_clean_block = x0_pred
        kv_update_s = time.perf_counter() - t_kv0

        lat_np = np.array(x0_pred.astype(mx.float32))
        block_info = {
            "block_idx": self.block_idx,
            "start_frame": self.frame_offset,
            "latent_frames": self.block_frames,
            "prompt": self.active_prompt,
            "steer_s": round(steer_s, 3),
            "steer_alpha": round(float(steer_alpha), 3),
            "steer_progress": steer_progress,
            "denoise_s": round(denoise_s, 3),
            "kv_update_s": round(kv_update_s, 3),
            "block_total_s": round(denoise_s + kv_update_s, 3),
            "peak_mem_gb": round(float(mx.get_peak_memory()) / 1e9, 2),
            "sparse_attn": self.sparse_attn.mode,
        }
        self.frame_offset += self.block_frames
        self.block_idx += 1
        return lat_np, block_info

    def close(self) -> None:
        self.kv_cache = []
        self.cross_kv = []
        self._cross_kv_dst = None
        self._cross_kv_concat = None
        self._transition_alphas = []
        self.last_clean_block = None
        gc.collect()
        mx.clear_cache()


def stream_generate_to_nmrl(
    *,
    prompt: str,
    num_blocks: int = 6,
    steers: dict[int, str] | None = None,
    width: int = 512,
    height: int = 288,
    quality: int = 3,
    fps: int = 16,
    seed: int = 42,
    precision: str = "auto",
    compile_model: bool = False,
    num_steps: int = 3,
    skip_clean_kv_pass: bool = True,
    sparse_attn: SparseAttnConfig | str | bool | None = None,
    steer_transition_blocks: int = 2,
    recache_frames: int | None = None,
    recache_noise_sigma: float | None = None,
    out_nmrl: Path | None = None,
    decoder_name: str | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[np.ndarray, bytes, dict[str, Any]]:
    """Generate a continuous steered stream and pack incrementally into seekable `.nmrl` v2."""
    steer_map = dict(steers or {})
    # Pre-warm any scheduled steer prompt embeddings on MPS before loading DiT weights
    for sp in dict.fromkeys(steer_map.values()):
        if sp != prompt:
            _encode_prompt_umt5(model_root=FASTMETAL_MODEL_DIR, prompt=sp, max_sequence_length=512, use_cache=True)
    sparse_cfg = normalize_sparse_attn(sparse_attn)
    streamer = CausalWanMlxStreamer(
        prompt=prompt,
        height=height,
        width=width,
        seed=seed,
        precision=precision,
        compile_model=compile_model,
        num_steps=num_steps,
        skip_clean_kv_pass=skip_clean_kv_pass,
        sparse_attn=sparse_cfg,
    )
    packer = Nmr2LivePacker(
        rgb_size=(width, height),
        fps_num=fps,
        fps_den=1,
        quality=quality,
        prompt=prompt,
        metadata={
            "source": "self_forcing_mlx_int8",
            "steers": {str(k): v for k, v in sorted(steer_map.items())},
            "blocks": int(num_blocks),
            "steer_transition_blocks": int(steer_transition_blocks),
            "sparse_attn": sparse_cfg.mode,
        },
    )
    dec = create_mlx_decoder(decoder_name, dtype="float16") if (decoder_name and progress_cb is not None) else None
    if dec is not None:
        dec.reset_state()

    lat_blocks: list[np.ndarray] = []
    block_logs: list[dict[str, Any]] = []

    try:
        for b_idx in range(int(num_blocks)):
            steer_p = steer_map.get(b_idx)
            z_blk, b_info = streamer.step_block(
                prompt=steer_p,
                kv_recache=True,
                recache_frames=recache_frames,
                recache_noise_sigma=recache_noise_sigma,
                transition_blocks=steer_transition_blocks,
            )
            lat_blocks.append(z_blk)
            t_pack0 = time.perf_counter()
            blobs = packer.push_block(z_blk, force_klt_refresh=bool(steer_p))
            pack_s = time.perf_counter() - t_pack0
            wire_bytes = sum(len(b) for b in blobs)

            rgb_frames_b: list[np.ndarray] = []
            decode_s = 0.0
            if dec is not None:
                td0 = time.perf_counter()
                for ch_idx in range(z_blk.shape[2]):
                    rgb_ch = dec.decode_chunk(z_blk[0, :, ch_idx])
                    if rgb_ch.shape[0] > 0:
                        rgb_frames_b.append(rgb_ch)
                decode_s = time.perf_counter() - td0

            evt = {
                **b_info,
                "wire_bytes": wire_bytes,
                "pack_s": round(pack_s, 3),
                "decode_s": round(decode_s, 3),
                "rgb_frames_emitted": sum(r.shape[0] for r in rgb_frames_b),
                "total_rgb_frames": packer.n_rgb_frames,
            }
            block_logs.append(evt)
            if progress_cb is not None:
                progress_cb({**evt, "rgb_block": np.concatenate(rgb_frames_b, axis=0) if rgb_frames_b else None})
    finally:
        streamer.close()

    pkt = packer.finalize_nmrl()
    if out_nmrl is not None:
        out_p = Path(out_nmrl)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(pkt)

    full_latents = np.concatenate(lat_blocks, axis=2)
    raw_rgb = packer.n_rgb_frames * width * height * 3
    kbps = 8 * len(pkt) * fps / (1000.0 * max(1, packer.n_rgb_frames))
    summary = {
        "nmrl_path": str(out_nmrl) if out_nmrl is not None else "",
        "bytes": len(pkt),
        "kbps": kbps,
        "compression_ratio": raw_rgb / len(pkt),
        "n_rgb_frames": packer.n_rgb_frames,
        "lat_shape": list(full_latents.shape),
        "blocks": block_logs,
        "peak_mem_gb": max((b["peak_mem_gb"] for b in block_logs), default=0.0),
    }
    return full_latents, pkt, summary
