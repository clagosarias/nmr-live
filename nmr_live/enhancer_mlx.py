"""Client-side 2x HD detail enhancers (`fast` CAS & `neural` SRVGGNetCompact) for Apple Silicon MLX."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from safetensors.numpy import load_file as load_safetensors_np

from nmr_live.paths import ENHANCER_CACHE_DIR

ENHANCER_MODES = ("off", "fast", "neural")
DEFAULT_ENHANCER = "off"
NOMOS_COMPACT_REPO = "Phips/2xNomosUni_compact_multijpg"
NOMOS_COMPACT_FILE = "2xNomosUni_compact_multijpg.safetensors"


def normalize_enhancer_mode(mode: str | None) -> str:
    """Normalize enhancer mode aliases (`None`/`none`/`off` -> `off`)."""
    if mode is None:
        return "off"
    key = str(mode).strip().lower()
    if key in ("", "none", "off"):
        return "off"
    if key not in ENHANCER_MODES:
        raise ValueError(f"Unknown enhancer mode {mode!r}; expected one of {ENHANCER_MODES}")
    return key


def ensure_enhancer_weights(cache_dir: Path | None = None) -> Path:
    """Return local path to `2xNomosUni_compact_multijpg.safetensors` (~1.2 MB), fetching if needed."""
    cdir = Path(cache_dir) if cache_dir is not None else ENHANCER_CACHE_DIR
    out_path = cdir / NOMOS_COMPACT_FILE
    if out_path.is_file():
        return out_path
    from huggingface_hub import hf_hub_download

    cdir.mkdir(parents=True, exist_ok=True)
    hf_hub_download(repo_id=NOMOS_COMPACT_REPO, filename=NOMOS_COMPACT_FILE, local_dir=str(cdir))
    if not out_path.is_file():
        raise FileNotFoundError(f"Downloaded enhancer weights not found at {out_path}")
    return out_path


class FastCas2xMlxEnhancer:
    """Zero-download Bicubic 2x + MLX GPU FidelityFX Contrast Adaptive Sharpening."""

    mode = "fast"
    scale = 2

    def __init__(self, *, sharpness: float = 0.65) -> None:
        self.sharpness = float(max(0.0, min(1.0, sharpness)))

    def enhance_frames(self, rgb_u8: np.ndarray) -> np.ndarray:
        """Enhance `[T, H, W, 3]` or `[H, W, 3]` uint8 frames 2x on Apple Silicon MLX."""
        import mlx.core as mx

        arr = np.asarray(rgb_u8, dtype=np.uint8)
        single = arr.ndim == 3
        if single:
            arr = arr[None]
        if arr.ndim != 4 or arr.shape[-1] != 3:
            raise ValueError(f"Expected [T, H, W, 3] or [H, W, 3] uint8 frames, got {arr.shape}")

        t, h, w, c = arr.shape
        if t == 0:
            out_empty = np.empty((0, h * 2, w * 2, 3), dtype=np.uint8)
            return out_empty[0] if single else out_empty

        up = np.empty((t, h * 2, w * 2, c), dtype=np.uint8)
        for i in range(t):
            up[i] = cv2.resize(arr[i], (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)

        x = mx.array(up, dtype=mx.float16) * (1.0 / 255.0)
        xp = mx.pad(x, [(0, 0), (1, 1), (1, 1), (0, 0)], mode="edge")
        e = x
        b = xp[:, :-2, 1:-1, :]
        h_ = xp[:, 2:, 1:-1, :]
        d = xp[:, 1:-1, :-2, :]
        f = xp[:, 1:-1, 2:, :]
        a = xp[:, :-2, :-2, :]
        c_ = xp[:, :-2, 2:, :]
        g = xp[:, 2:, :-2, :]
        i_ = xp[:, 2:, 2:, :]

        mn1 = mx.minimum(mx.minimum(mx.minimum(d, e), mx.minimum(f, b)), h_)
        mx1 = mx.maximum(mx.maximum(mx.maximum(d, e), mx.maximum(f, b)), h_)
        mn2 = mx.minimum(mn1, mx.minimum(mx.minimum(a, c_), mx.minimum(g, i_)))
        mx2 = mx.maximum(mx1, mx.maximum(mx.maximum(a, c_), mx.maximum(g, i_)))
        mn = 0.5 * (mn1 + mn2)
        mx_ = 0.5 * (mx1 + mx2)

        amp = mx.sqrt(mx.clip(mx.minimum(mn, 1.0 - mx_) / mx.maximum(mx_, 1e-4), 0.0, 1.0))
        peak = -(1.0 / (8.0 - 3.0 * self.sharpness))
        w_cas = amp * peak
        out = (e + w_cas * (b + d + f + h_)) / (1.0 + 4.0 * w_cas)
        out_u8 = (mx.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(mx.uint8)
        mx.eval(out_u8)
        res = np.array(out_u8, copy=False)
        return res[0] if single else res


@dataclass(frozen=True)
class PreparedNeuralSrWeights:
    """CPU-prepared NumPy tensors for `NeuralSr2xMlxEnhancer` ready for MLX upload."""

    checkpoint_path: Path | None
    layers: tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...]
    last_w: np.ndarray
    last_b: np.ndarray
    scale: int


@dataclass(frozen=True)
class PreparedMlxEnhancer:
    """CPU-prepared enhancer payload ready for locked MLX materialization."""

    mode: str
    payload: Any
    kwargs: dict[str, Any]


class NeuralSr2xMlxEnhancer:
    """Native Apple Silicon MLX FP16 port of `SRVGGNetCompact` (`2xNomosUni_compact_multijpg`)."""

    mode = "neural"

    @classmethod
    def prepare_weights(
        cls,
        checkpoint_path: Path | None = None,
        *,
        weights: dict[str, np.ndarray] | None = None,
    ) -> PreparedNeuralSrWeights:
        """Download (if needed), load, and transpose SRVGGNetCompact weights on CPU."""
        if weights is not None:
            raw_sd = weights
            ckpt: Path | None = None
        else:
            ckpt = Path(checkpoint_path) if checkpoint_path is not None else ensure_enhancer_weights()
            raw_sd = load_safetensors_np(str(ckpt))

        conv_indices = sorted(
            int(m.group(1))
            for k in raw_sd
            if (m := re.fullmatch(r"body\.(\d+)\.weight", k)) is not None and raw_sd[k].ndim == 4
        )
        if len(conv_indices) < 2:
            raise ValueError(f"Expected SRVGGNetCompact body.<idx>.weight convs, got indices {conv_indices}")

        last_idx = conv_indices[-1]
        layers: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for idx in range(0, last_idx, 2):
            w_np = np.ascontiguousarray(raw_sd[f"body.{idx}.weight"].transpose(0, 2, 3, 1))
            b_np = np.ascontiguousarray(raw_sd[f"body.{idx}.bias"].reshape(1, 1, 1, -1))
            p_np = np.ascontiguousarray(raw_sd[f"body.{idx + 1}.weight"].reshape(1, 1, 1, -1))
            layers.append((w_np, b_np, p_np))

        last_w_np = np.ascontiguousarray(raw_sd[f"body.{last_idx}.weight"].transpose(0, 2, 3, 1))
        last_b_np = np.ascontiguousarray(raw_sd[f"body.{last_idx}.bias"].reshape(1, 1, 1, -1))
        scale = int(round((last_w_np.shape[0] // 3) ** 0.5))
        if last_w_np.shape[0] != 3 * scale * scale:
            raise ValueError(f"Expected final conv output channels = 3*scale^2, got {last_w_np.shape[0]}")

        return PreparedNeuralSrWeights(
            checkpoint_path=ckpt,
            layers=tuple(layers),
            last_w=last_w_np,
            last_b=last_b_np,
            scale=scale,
        )

    def __init__(
        self,
        checkpoint_path: Path | None = None,
        *,
        weights: dict[str, np.ndarray] | None = None,
        dtype: str = "float16",
        compile_model: bool = True,
        prepared_weights: PreparedNeuralSrWeights | None = None,
    ) -> None:
        import mlx.core as mx

        self.mx_dtype = mx.float16 if dtype == "float16" else mx.float32
        prepared = (
            prepared_weights
            if prepared_weights is not None
            else self.prepare_weights(checkpoint_path, weights=weights)
        )
        self.checkpoint_path = prepared.checkpoint_path
        self.scale = prepared.scale

        self._layers: list[tuple[Any, Any, Any]] = []
        eval_list: list[Any] = []
        for w_np, b_np, p_np in prepared.layers:
            w_mx = mx.array(w_np).astype(self.mx_dtype)
            b_mx = mx.array(b_np).astype(self.mx_dtype)
            p_mx = mx.array(p_np).astype(self.mx_dtype)
            self._layers.append((w_mx, b_mx, p_mx))
            eval_list.extend((w_mx, b_mx, p_mx))

        self._w_out = mx.array(prepared.last_w).astype(self.mx_dtype)
        self._b_out = mx.array(prepared.last_b).astype(self.mx_dtype)
        eval_list.extend((self._w_out, self._b_out))
        mx.eval(*eval_list)

        self._forward_fn = mx.compile(self._forward_core) if compile_model else self._forward_core

    def _forward_core(self, x: Any) -> Any:
        import mlx.core as mx

        h = x
        for w, b, p in self._layers:
            h = mx.conv2d(h, w, stride=1, padding=1) + b
            h = mx.maximum(h, 0.0) + p * mx.minimum(h, 0.0)
        h = mx.conv2d(h, self._w_out, stride=1, padding=1) + self._b_out

        b_sz, hh, ww, _ = h.shape
        s = self.scale
        h = h.reshape(b_sz, hh, ww, 3, s, s).transpose(0, 1, 4, 2, 5, 3).reshape(b_sz, hh * s, ww * s, 3)
        base = mx.broadcast_to(x.reshape(b_sz, hh, 1, ww, 1, 3), (b_sz, hh, s, ww, s, 3)).reshape(
            b_sz, hh * s, ww * s, 3
        )
        return mx.clip(h + base, 0.0, 1.0)

    def enhance_frames(self, rgb_u8: np.ndarray, *, max_batch: int = 4) -> np.ndarray:
        """Super-resolve `[T, H, W, 3]` or `[H, W, 3]` uint8 frames in small MLX batches."""
        import mlx.core as mx

        arr = np.asarray(rgb_u8, dtype=np.uint8)
        single = arr.ndim == 3
        if single:
            arr = arr[None]
        if arr.ndim != 4 or arr.shape[-1] != 3:
            raise ValueError(f"Expected [T, H, W, 3] or [H, W, 3] uint8 frames, got {arr.shape}")

        t, h, w, _ = arr.shape
        s = self.scale
        if t == 0:
            out_empty = np.empty((0, h * s, w * s, 3), dtype=np.uint8)
            return out_empty[0] if single else out_empty

        chunks: list[np.ndarray] = []
        bs = max(1, int(max_batch))
        for start in range(0, t, bs):
            x = mx.array(arr[start : start + bs], dtype=self.mx_dtype) * (1.0 / 255.0)
            y = self._forward_fn(x)
            y_u8 = (y * 255.0 + 0.5).astype(mx.uint8)
            mx.eval(y_u8)
            chunks.append(np.array(y_u8, copy=True))
        res = np.concatenate(chunks, axis=0)
        return res[0] if single else res


def prepare_mlx_enhancer(mode: str | None = None, **kwargs: Any) -> PreparedMlxEnhancer | None:
    """Download and preprocess enhancer weights on CPU without invoking MLX."""
    key = normalize_enhancer_mode(mode)
    if key == "off":
        return None
    if key == "fast":
        return PreparedMlxEnhancer(mode=key, payload=None, kwargs=dict(kwargs))
    prep_kwargs = dict(kwargs)
    checkpoint_path = prep_kwargs.pop("checkpoint_path", None)
    weights = prep_kwargs.pop("weights", None)
    prepared_weights = prep_kwargs.pop("prepared_weights", None)
    if prepared_weights is None:
        prepared_weights = NeuralSr2xMlxEnhancer.prepare_weights(checkpoint_path, weights=weights)
    return PreparedMlxEnhancer(mode=key, payload=prepared_weights, kwargs=prep_kwargs)


def finalize_mlx_enhancer(prepared: PreparedMlxEnhancer | None) -> Any | None:
    """Upload CPU-prepared enhancer weights to MLX and compile the forward graph."""
    if prepared is None:
        return None
    if prepared.mode == "fast":
        return FastCas2xMlxEnhancer(**prepared.kwargs)
    return NeuralSr2xMlxEnhancer(prepared_weights=prepared.payload, **prepared.kwargs)


def create_mlx_enhancer(mode: str | None = None, **kwargs: Any) -> Any | None:
    """Instantiate an Apple Silicon MLX detail enhancer for `mode`, or `None` when `'off'`."""
    return finalize_mlx_enhancer(prepare_mlx_enhancer(mode, **kwargs))
