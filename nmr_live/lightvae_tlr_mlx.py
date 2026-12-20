"""Wan 2.1 LightVAE-Pro, with the original 384/192/96 widths and TLR history.

See https://github.com/ModelTC/LightVAE/tree/4359cdfac1a27c22e21f57bb92802b18f8d98f70/lightvae
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from nmr_live.decoders_mlx import (
    WAN21_LATENTS_MEAN,
    WAN21_LATENTS_STD,
    _load_state_numpy,
    ensure_lightvae_pro_file,
)

if TYPE_CHECKING:
    import mlx.core as mx

_History = tuple[Any, ...]


@dataclass(frozen=True)
class PreparedLightVaeProWeights:
    """CPU-prepared folded NumPy weights for `LightVaeProMlxDecoder` ready for MLX upload."""

    checkpoint_path: Path
    dtype: str
    weights: dict[str, np.ndarray]


def _phase_filters(weight: np.ndarray) -> np.ndarray:
    """Fold nearest 2× and 3×3 into four 2×2 filters on the smaller grid."""
    # Even output samples see (previous, current, current), odd samples
    # (current, current, next). Combine coefficients for repeated pixels.
    masks = np.array([[[1, 0, 0], [0, 1, 1]], [[1, 1, 0], [0, 0, 1]]], np.float32)
    packed = np.einsum("ayi,bxj,ocij->aboyxc", masks, masks, weight, optimize=True)
    return packed.reshape(-1, 2, 2, weight.shape[1])


class LightVaeProMlxDecoder:
    """Full-depth Pro student with folded temporal low-rank projections."""

    decoder_name = "lightvae_pro"
    latent_channels = 16
    t_upscale = 4
    # Stem, 8 early blocks × 2, two time convolutions and the output head.
    # Both high-resolution stages have zero history rank.
    _slots = 20

    @classmethod
    def _load_folded_weights(cls, checkpoint_path: Path) -> dict[str, np.ndarray]:
        sd = _load_state_numpy(checkpoint_path)
        if not (np.allclose(sd.pop("latents_mean"), WAN21_LATENTS_MEAN)
                and np.allclose(sd.pop("latents_std"), WAN21_LATENTS_STD)):
            raise ValueError("Expected Wan 2.1 latent statistics")
        for key in list(sd):
            if not key.endswith(".down.weight"):
                continue
            name = key.removesuffix(".down.weight")
            down = sd[key]
            bias = sd.pop(name + ".bias")
            channels = len(bias)
            # Convert temporal differences into a current-frame kernel plus
            # two projected histories. Fold in fp32 before the inference cast.
            if len(down) != channels:
                up = sd[name + ".up.weight"][:, :, 0, 0]
                a, b = np.split(down[channels:], 2)
                down[:channels] -= np.einsum("or,rihw->oihw", up, a + b)
            # Align output channels for Metal's implicit GEMM path, especially
            # the full-resolution 7-channel (RGB + two rank-2 factors) head.
            extra = -len(down) % 32
            if extra:
                sd[key] = np.pad(down, ((0, extra), (0, 0), (0, 0), (0, 0)))
            sd[name + ".down.bias"] = np.pad(bias, (0, len(sd[key]) - channels))
        return sd

    @classmethod
    def prepare_weights(
        cls,
        checkpoint_path: Path | None = None,
        dtype: str = "float16",
    ) -> PreparedLightVaeProWeights:
        """Download (if needed), load, fold TLR weights, and compute phase filters on CPU."""
        if dtype not in ("float16", "float32"):
            raise ValueError(f"Unsupported decoder dtype {dtype!r}")
        ckpt = Path(checkpoint_path) if checkpoint_path is not None else ensure_lightvae_pro_file()
        prepared: dict[str, np.ndarray] = {}
        for key, value in cls._load_folded_weights(ckpt).items():
            if key.startswith("conv1."):  # unused encoder projection
                continue
            if key.endswith(".weight"):
                if key.endswith(".resample.1.weight"):
                    value = _phase_filters(value)
                elif value.shape[2:] in ((1, 1, 1), (1, 1)):
                    value = value.reshape(value.shape[:2]).T
                else:
                    value = value.transpose(0, 2, 3, 1)
            else:
                value = value.reshape(-1)
            prepared[key] = np.ascontiguousarray(value)
        return PreparedLightVaeProWeights(checkpoint_path=ckpt, dtype=dtype, weights=prepared)

    def __init__(
        self,
        checkpoint_path: Path | None = None,
        dtype: str = "float16",
        *,
        compile_model: bool = True,
        prepared_weights: PreparedLightVaeProWeights | None = None,
    ) -> None:
        import mlx.core as mx

        if dtype not in ("float16", "float32"):
            raise ValueError(f"Unsupported decoder dtype {dtype!r}")
        prepared = prepared_weights if prepared_weights is not None else self.prepare_weights(checkpoint_path, dtype=dtype)
        self.checkpoint_path = prepared.checkpoint_path
        self.dtype_name = dtype
        self.mx_dtype = mx.float16 if dtype == "float16" else mx.float32
        self._mean = mx.array(WAN21_LATENTS_MEAN)
        self._std = mx.array(WAN21_LATENTS_STD)
        self._weights: dict[str, mx.array] = {
            key: mx.array(value, dtype=self.mx_dtype)
            for key, value in prepared.weights.items()
        }
        mx.eval(self._weights)
        self._init_stages(compile_model)
        self.reset_state()

    def _load_weights(self) -> dict[str, np.ndarray]:
        return self._load_folded_weights(self.checkpoint_path)

    def _init_stages(self, compile_model: bool) -> None:
        import mlx.core as mx

        # Split the graph at scale changes. Shorter command buffers let MLX
        # recycle intermediate activation storage before the next stage.
        def first(x, *state):
            return self._early(x, 0, state)

        def second(x, *state):
            return self._early(x, 4, state)

        def third(x):
            return self._spatial(x, 8)

        def fourth(x):
            y = self._spatial(x, 12)
            y = self._conv(self._activate(y, "decoder.head.0"), "decoder.head.2.down")
            return mx.contiguous(y[..., :7])

        stages = (first, second, third, fourth)
        self._stages = tuple(mx.compile(f) if compile_model else f for f in stages)

    def _conv(self, x: mx.array, layer: str) -> mx.array:
        import mlx.core as mx

        w = self._weights[layer + ".weight"]
        b = self._weights[layer + ".bias"]
        if w.ndim == 2:
            return mx.addmm(b, x, w)
        return mx.conv2d(x, w, padding=w.shape[1] // 2) + b

    def _activate(self, x: mx.array, layer: str) -> mx.array:
        import mlx.core as mx

        y = mx.fast.rms_norm(x, self._weights[layer + ".gamma"], 1e-24)
        return y * mx.sigmoid(y)

    def _attention(self, x: mx.array) -> mx.array:
        import mlx.core as mx

        name = "decoder.middle.1"
        y = mx.fast.rms_norm(x, self._weights[name + ".norm.gamma"], 1e-24)
        qkv = self._conv(y, name + ".to_qkv").reshape(1, 1, -1, 3 * x.shape[-1])
        q, k, v = mx.split(qkv, 3, axis=-1)
        a = mx.fast.scaled_dot_product_attention(q, k, v, scale=x.shape[-1] ** -0.5)
        return x + self._conv(a.reshape(x.shape), name + ".proj")

    def _spatial_upsample(self, x: mx.array, name: str) -> mx.array:
        import mlx.core as mx

        t, h, w, _ = x.shape
        layer = name + ".resample.1"
        y = mx.conv2d(x, self._weights[layer + ".weight"], padding=1)
        y = y.reshape(t, h+1, w+1, 2, 2, -1)
        phases = [y[:, a:a+h, b:b+w, a, b] for a in range(2) for b in range(2)]
        y = mx.stack(phases, axis=3).reshape(t, h, w, 2, 2, -1)
        y = y.transpose(0, 1, 3, 2, 4, 5).reshape(t, 2*h, 2*w, -1)
        return y + self._weights[layer + ".bias"]

    def _spatial(self, x: mx.array, start: int) -> mx.array:
        x = self._spatial_upsample(x, f"decoder.upsamples.{start-1}")
        for i in range(start, start + 3):
            r = f"decoder.upsamples.{i}.residual."
            skip = x
            x = self._conv(self._activate(x, r + "0"), r + "2.down")
            x = self._conv(self._activate(x, r + "3"), r + "6.down") + skip
        return x

    @staticmethod
    def _apply_history(
        projected: mx.array, up: mx.array, past: mx.array | None,
    ) -> tuple[mx.array, mx.array]:
        import mlx.core as mx

        rank, channels = up.shape
        t, h, w, _ = projected.shape
        # Keep just the next correction and the remaining two-step tap.
        # The second tap of frame i joins the first tap of frame i+1.
        if past is None:
            past = mx.zeros((2, h, w, rank), dtype=projected.dtype)
        a = projected[..., channels:channels+rank]
        b = projected[..., channels+rank:channels+2*rank]
        corrections = mx.concatenate([past[:1], a + mx.concatenate([past[1:], b[:-1]])])
        state = mx.concatenate([corrections[-1:], b[-1:]])
        return mx.addmm(projected[..., :channels], corrections[:t], up), state

    def _early(self, x: mx.array, index: int, history: tuple[mx.array, ...]) -> tuple[mx.array, ...]:
        import mlx.core as mx

        updated = []

        def tlr(x: mx.array, name: str) -> mx.array:
            projected = self._conv(x, name + ".down")
            up = self._weights[name + ".up.weight"]
            past = history[len(updated)] if history else None
            y, state = self._apply_history(projected, up, past)
            updated.append(state)
            return y

        def residual(x: mx.array, name: str) -> mx.array:
            skip = self._conv(x, name + ".shortcut") if name == "decoder.upsamples.4" else x
            r = name + ".residual."
            x = tlr(self._activate(x, r + "0"), r + "2")
            x = tlr(self._activate(x, r + "3"), r + "6")
            return x + skip

        if index == 0:
            x = self._conv((x * self._std + self._mean).astype(self.mx_dtype), "conv2")
            x = tlr(x, "decoder.conv1")
            x = self._attention(residual(x, "decoder.middle.0"))
            x = residual(x, "decoder.middle.2")
        for i in range(index, index + 3):
            x = residual(x, f"decoder.upsamples.{i}")
        name = f"decoder.upsamples.{index + 3}"
        t, h, w, c = x.shape
        time_layer = name + ".time_conv"
        if history:
            x = tlr(x, time_layer)
            x = x.reshape(t, h, w, 2, c).transpose(0, 3, 1, 2, 4).reshape(2*t, h, w, c)
        else:
            rank = self._weights[time_layer + ".up.weight"].shape[0]
            updated.append(mx.zeros((2, h, w, rank), dtype=x.dtype))
        if index == 0:
            x = self._spatial_upsample(x, name)
        return (x, *updated)

    def _forward(self, z: mx.array, *history: mx.array) -> tuple[mx.array, ...]:
        import mlx.core as mx

        first, second, third, fourth = self._stages
        split = 12  # stem, 5 residual pairs and the first temporal upsampler
        x, *a = first(z, *history[:split])
        mx.eval(x, *a)
        x, *b = second(x, *history[split:-1])
        mx.eval(x, *b)
        # High-resolution blocks have no temporal taps. Project one frame
        # at a time and join the seven output channels before the causal head.
        outputs = []
        for frame in mx.split(x, x.shape[0]):
            y = third(frame)
            mx.eval(y)
            y = fourth(y)
            mx.eval(y)
            outputs.append(y)
        up = self._weights["decoder.head.2.up.weight"]
        x, head = self._apply_history(mx.concatenate(outputs), up, history[-1] if history else None)
        assert len(a) + len(b) + 1 == self._slots
        return (mx.clip(x, -1, 1) * 0.5 + 0.5, *a, *b, head)

    def reset_state(self) -> None:
        self._history: _History = ()

    def save_state(self) -> _History:
        return self._history

    def load_state(self, state: _History | None) -> None:
        if state is not None and (not isinstance(state, tuple) or len(state) not in (0, self._slots)):
            raise ValueError("Invalid decoder history")
        self._history = state or ()

    restore_state = load_state

    def _decode(self, chunk: np.ndarray, history: _History, as_uint8: bool) -> tuple[np.ndarray, _History]:
        import mlx.core as mx

        z = mx.array(np.ascontiguousarray(chunk.transpose(0, 2, 3, 1)), dtype=mx.float32)
        if history and z.shape[1:3] != history[0].shape[1:3]:
            raise ValueError("Reset decoder state before changing stream resolution")
        rgb, *updated = self._forward(z, *history)
        rgb = (rgb * 255 + 0.5).astype(mx.uint8) if as_uint8 else rgb.astype(mx.float32)
        mx.eval(rgb, *updated)
        return np.array(rgb), tuple(updated)

    def decode_chunk(self, z_chunk: np.ndarray) -> np.ndarray:
        """Return one startup RGB frame, then four frames per latent."""
        z = np.asarray(z_chunk)
        if z.ndim == 3:
            z = z[None]
        if z.ndim != 4 or z.shape[:2] != (1, 16) or min(z.shape) < 1:
            raise ValueError(f"Expected [1, 16, H, W] chunk, got {z.shape}")
        rgb, self._history = self._decode(z, self._history, True)
        return rgb

    def decode_video(self, latents: np.ndarray, as_uint8: bool = True) -> np.ndarray:
        """Decode [1,16,T,H,W] or [16,T,H,W] without disturbing an active stream."""
        z = np.asarray(latents)
        if z.ndim == 4:
            z = z[None]
        if z.ndim != 5 or z.shape[:2] != (1, 16) or min(z.shape) < 1:
            raise ValueError(f"Expected [1, 16, T, H, W] latents, got {z.shape}")
        history: _History = ()
        chunks = []
        for i in range(z.shape[2]):
            rgb, history = self._decode(z[:, :, i], history, as_uint8)
            chunks.append(rgb)
        return np.concatenate(chunks)
