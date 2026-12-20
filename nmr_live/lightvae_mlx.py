"""Native Apple Silicon MLX Causal 3D LightVAE (`lightvaew2_1`) decoder and PyTorch codec."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load_file as load_safetensors_np

from nmr_live.decoders_mlx import (
    WAN21_LATENTS_MEAN,
    WAN21_LATENTS_STD,
    ensure_lightvae_files,
)

CACHE_T = 2


@dataclass(frozen=True)
class PreparedLightVaeWeights:
    """CPU-prepared NumPy tensors for `LightVaeMlxDecoder` ready for MLX upload."""

    checkpoint_path: Path
    w3d: dict[str, np.ndarray]
    w2d: dict[str, np.ndarray]
    b: dict[str, np.ndarray]
    gamma: dict[str, np.ndarray]


class LightVaeMlxDecoder:
    """Native Apple Silicon MLX port of pruned Wan 2.1 LightVAE (`lightvaew2_1.safetensors`).

    Implements the 75%-pruned Wan 2.1 Causal 3D Decoder (`dim=96 -> [96, 96, 48, 24]`,
    `temperal_upsample=(True, True, False)`) in native ``NDHWC`` / ``NHWC`` layout with
    ``CACHE_T=2`` per-layer temporal feature caches for exact chunk-by-chunk streaming.
    """

    @classmethod
    def prepare_weights(cls, checkpoint_path: Path | None = None) -> PreparedLightVaeWeights:
        """Read safetensors and transpose 4D/5D weights to MLX layouts on CPU."""
        if checkpoint_path is None:
            _, checkpoint_path = ensure_lightvae_files()
        ckpt = Path(checkpoint_path)
        raw = load_safetensors_np(str(ckpt))
        w3d: dict[str, np.ndarray] = {}
        w2d: dict[str, np.ndarray] = {}
        b: dict[str, np.ndarray] = {}
        gamma: dict[str, np.ndarray] = {}

        for k, arr in raw.items():
            if not (k.startswith("decoder.") or k.startswith("conv2.")):
                continue
            arr = arr.astype(np.float32)
            if k.endswith(".gamma"):
                g = arr.reshape(1, 1, 1, -1) if arr.ndim == 3 else arr.reshape(1, 1, 1, 1, -1)
                gamma[k] = np.ascontiguousarray(g)
            elif k.endswith(".bias"):
                b[k] = np.ascontiguousarray(arr)
            elif arr.ndim == 5:
                # PyTorch [O, I, kT, kH, kW] -> MLX [O, kT, kH, kW, I]
                w3d[k] = np.ascontiguousarray(arr.transpose(0, 2, 3, 4, 1))
            elif arr.ndim == 4:
                # PyTorch [O, I, kH, kW] -> MLX [O, kH, kW, I]
                w2d[k] = np.ascontiguousarray(arr.transpose(0, 2, 3, 1))
        return PreparedLightVaeWeights(checkpoint_path=ckpt, w3d=w3d, w2d=w2d, b=b, gamma=gamma)

    def __init__(
        self,
        checkpoint_path: Path | None = None,
        dtype: str = "float16",
        *,
        conv3d_mode: str = "native",
        prepared_weights: PreparedLightVaeWeights | None = None,
    ) -> None:
        import mlx.core as mx

        prepared = prepared_weights if prepared_weights is not None else self.prepare_weights(checkpoint_path)
        self.checkpoint_path = prepared.checkpoint_path
        self.dtype_name = dtype
        self.mx_dtype = mx.float16 if dtype == "float16" else mx.float32
        self.conv3d_mode = conv3d_mode  # "native" (mx.conv3d) or "unroll2d" (kT x mx.conv2d)
        self.latent_channels = 16
        self.t_upscale = 4
        self._lat_mean = mx.array(WAN21_LATENTS_MEAN.reshape(1, 1, 1, 1, 16), dtype=mx.float32)
        self._lat_std = mx.array(WAN21_LATENTS_STD.reshape(1, 1, 1, 1, 16), dtype=mx.float32)

        self.w3d: dict[str, Any] = {k: mx.array(w).astype(self.mx_dtype) for k, w in prepared.w3d.items()}
        self.w2d: dict[str, Any] = {k: mx.array(w).astype(self.mx_dtype) for k, w in prepared.w2d.items()}
        self.b: dict[str, Any] = {k: mx.array(v, dtype=self.mx_dtype) for k, v in prepared.b.items()}
        self.gamma: dict[str, Any] = {k: mx.array(g, dtype=mx.float32) for k, g in prepared.gamma.items()}

        mx.eval(*self.w3d.values(), *self.w2d.values(), *self.b.values(), *self.gamma.values())

        # Count causal conv3d cache slots in Decoder3d (matches count_conv3d(self.decoder)):
        # conv1 (1) + middle (4) + upsamples resblocks (12*2=24) + upsample3d time_conv (2) + head (1) = 32
        self._n_cache_slots = 32
        self._feat_cache: list[Any] = [None] * self._n_cache_slots
        self.reset_state()

    def reset_state(self) -> None:
        """Reset all causal Conv3D temporal caches before starting a new stream."""
        self._feat_cache = [None] * self._n_cache_slots

    def save_state(self) -> list[Any]:
        """Capture the current causal Conv3D feature cache state in O(1) time without copying tensors."""
        return list(self._feat_cache)

    def load_state(self, state: list[Any] | None) -> None:
        """Restore a previously saved causal Conv3D feature cache state (or reset if None) in O(1) time."""
        if state is None:
            self.reset_state()
            return
        if len(state) != self._n_cache_slots:
            raise ValueError(f"Expected {self._n_cache_slots} cache slots, got {len(state)}")
        self._feat_cache = list(state)

    def restore_state(self, state: list[Any] | None) -> None:
        """Alias for ``load_state`` to restore a previously saved causal Conv3D feature cache state."""
        self.load_state(state)

    def _rms_norm(self, x: Any, gamma_key: str) -> Any:
        import mlx.core as mx

        xf = x.astype(mx.float32)
        c = xf.shape[-1]
        inv_norm = mx.rsqrt(mx.maximum(mx.sum(xf * xf, axis=-1, keepdims=True), 1e-24))
        y = xf * inv_norm * math.sqrt(c) * self.gamma[gamma_key]
        return y.astype(self.mx_dtype)

    @staticmethod
    def _silu(x: Any) -> Any:
        import mlx.core as mx

        return x * mx.sigmoid(x)

    def _conv2d(self, x_nhwc: Any, w_key: str, b_key: str | None = None, *, pad: int = 0) -> Any:
        import mlx.core as mx

        y = mx.conv2d(x_nhwc, self.w2d[w_key], stride=1, padding=pad)
        if b_key is not None and b_key in self.b:
            c = self.b[b_key].shape[0]
            y = y + self.b[b_key].reshape(1, 1, 1, c)
        return y

    def _pointwise_3d(self, x_ndhwc: Any, w_key: str, b_key: str | None = None) -> Any:
        """Apply a 1x1x1 Conv3d weight as a batched 1x1 Conv2d without causal state."""
        import mlx.core as mx

        b, t, h, w, c = x_ndhwc.shape
        w_ohwi = self.w3d[w_key][:, 0, :, :, :]  # [O, 1, 1, I]
        y = mx.conv2d(x_ndhwc.reshape(b * t, h, w, c), w_ohwi, stride=1, padding=0)
        if b_key is not None and b_key in self.b:
            y = y + self.b[b_key].reshape(1, 1, 1, -1)
        return y.reshape(b, t, h, w, -1)

    def _causal_conv3d_op(
        self,
        x_ndhwc: Any,
        w_key: str,
        b_key: str | None,
        *,
        pad_t: int,
        pad_hw: int,
        cache_prev: Any | None = None,
    ) -> Any:
        """Execute CausalConv3d on `[B, T, H, W, C]` with explicit `pad_t` and optional cache."""
        import mlx.core as mx

        left_pad = 2 * pad_t
        if cache_prev is not None and left_pad > 0:
            x_in = mx.concatenate([cache_prev, x_ndhwc], axis=1)
            left_pad = max(0, left_pad - cache_prev.shape[1])
        else:
            x_in = x_ndhwc

        if left_pad > 0:
            zeros = mx.zeros(
                (x_in.shape[0], left_pad, x_in.shape[2], x_in.shape[3], x_in.shape[4]),
                dtype=x_in.dtype,
            )
            x_in = mx.concatenate([zeros, x_in], axis=1)

        w_5d = self.w3d[w_key]
        k_t = w_5d.shape[1]
        t_out = x_ndhwc.shape[1]

        if self.conv3d_mode == "unroll2d" and k_t > 1:
            # Exact temporal unroll into k_t conv2d sums over valid temporal windows
            t_offset = x_in.shape[1] - t_out - (k_t - 1)
            b, _, h, w, c = x_in.shape
            acc = None
            for dt in range(k_t):
                sl = x_in[:, t_offset + dt : t_offset + dt + t_out].reshape(b * t_out, h, w, c)
                part = mx.conv2d(sl, w_5d[:, dt, :, :, :], stride=1, padding=pad_hw)
                acc = part if acc is None else (acc + part)
            if b_key is not None and b_key in self.b:
                acc = acc + self.b[b_key].reshape(1, 1, 1, -1)
            return acc.reshape(b, t_out, acc.shape[1], acc.shape[2], acc.shape[3])

        y = mx.conv3d(x_in, w_5d, stride=(1, 1, 1), padding=(0, pad_hw, pad_hw))
        if y.shape[1] > t_out:
            y = y[:, -t_out:, :, :, :]
        if b_key is not None and b_key in self.b:
            y = y + self.b[b_key].reshape(1, 1, 1, 1, -1)
        return y

    def _run_cached_causal_conv3d(
        self,
        x: Any,
        w_key: str,
        b_key: str | None,
        *,
        slot: int,
        pad_t: int = 1,
        pad_hw: int = 1,
    ) -> Any:
        import mlx.core as mx

        prev = self._feat_cache[slot]
        cache_x = x[:, -CACHE_T:]
        if cache_x.shape[1] < 2 and prev is not None:
            cache_x = mx.concatenate([prev[:, -1:], cache_x], axis=1)
        y = self._causal_conv3d_op(x, w_key, b_key, pad_t=pad_t, pad_hw=pad_hw, cache_prev=prev)
        self._feat_cache[slot] = cache_x
        return y

    def _residual_block(self, prefix: str, x: Any, slot_ref: list[int], *, has_shortcut: bool = False) -> Any:
        h = (
            self._pointwise_3d(x, f"{prefix}.shortcut.weight", f"{prefix}.shortcut.bias")
            if has_shortcut
            else x
        )
        out = self._silu(self._rms_norm(x, f"{prefix}.residual.0.gamma"))
        out = self._run_cached_causal_conv3d(
            out, f"{prefix}.residual.2.weight", f"{prefix}.residual.2.bias", slot=slot_ref[0]
        )
        slot_ref[0] += 1
        out = self._silu(self._rms_norm(out, f"{prefix}.residual.3.gamma"))
        out = self._run_cached_causal_conv3d(
            out, f"{prefix}.residual.6.weight", f"{prefix}.residual.6.bias", slot=slot_ref[0]
        )
        slot_ref[0] += 1
        return out + h

    def _attention_block(self, prefix: str, x: Any) -> Any:
        import mlx.core as mx

        b, t, h, w, c = x.shape
        xf = x.reshape(b * t, h, w, c)
        xf = self._rms_norm(xf, f"{prefix}.norm.gamma")
        qkv = self._conv2d(xf, f"{prefix}.to_qkv.weight", f"{prefix}.to_qkv.bias", pad=0)
        q, k, v = mx.split(qkv, 3, axis=-1)
        # Single-head SDPA over HW spatial tokens per frame
        q = q.reshape(b * t, 1, h * w, c).astype(mx.float32)
        k = k.reshape(b * t, 1, h * w, c).astype(mx.float32)
        v = v.reshape(b * t, 1, h * w, c).astype(mx.float32)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(c))
        attn = attn.astype(self.mx_dtype).reshape(b * t, h, w, c)
        out = self._conv2d(attn, f"{prefix}.proj.weight", f"{prefix}.proj.bias", pad=0)
        return out.reshape(b, t, h, w, c) + x

    def _resample(self, prefix: str, x: Any, slot_ref: list[int], *, is_3d: bool) -> Any:
        import mlx.core as mx

        b, t, h, w, c = x.shape
        if is_3d:
            idx = slot_ref[0]
            prev = self._feat_cache[idx]
            if prev is None:
                self._feat_cache[idx] = "Rep"
                slot_ref[0] += 1
            else:
                cache_x = x[:, -CACHE_T:]
                if cache_x.shape[1] < 2 and not isinstance(prev, str):
                    cache_x = mx.concatenate([prev[:, -1:], cache_x], axis=1)
                elif cache_x.shape[1] < 2 and isinstance(prev, str):
                    cache_x = mx.concatenate([mx.zeros_like(cache_x), cache_x], axis=1)

                prev_tensor = None if isinstance(prev, str) else prev
                tx = self._causal_conv3d_op(
                    x,
                    f"{prefix}.time_conv.weight",
                    f"{prefix}.time_conv.bias",
                    pad_t=1,
                    pad_hw=0,
                    cache_prev=prev_tensor,
                )
                self._feat_cache[idx] = cache_x
                slot_ref[0] += 1
                # Interleave 2*C channels into 2x temporal frames: (b, t, h, w, 2, c) -> (b, t*2, h, w, c)
                x = tx.reshape(b, t, h, w, 2, c).transpose(0, 1, 4, 2, 3, 5).reshape(b, t * 2, h, w, c)
                t = t * 2

        # 2x nearest spatial upsample + 3x3 Conv2d
        xf = x.reshape(b * t, h, 1, w, 1, c)
        xf = mx.broadcast_to(xf, (b * t, h, 2, w, 2, c)).reshape(b * t, h * 2, w * 2, c)
        xf = self._conv2d(xf, f"{prefix}.resample.1.weight", f"{prefix}.resample.1.bias", pad=1)
        return xf.reshape(b, t, h * 2, w * 2, xf.shape[-1])

    def _decode_one_latent(self, z_ndhwc: Any) -> Any:
        x = self._pointwise_3d(z_ndhwc, "conv2.weight", "conv2.bias")
        slot_ref = [0]

        # conv1
        x = self._run_cached_causal_conv3d(x, "decoder.conv1.weight", "decoder.conv1.bias", slot=slot_ref[0])
        slot_ref[0] += 1

        # middle
        x = self._residual_block("decoder.middle.0", x, slot_ref)
        x = self._attention_block("decoder.middle.1", x)
        x = self._residual_block("decoder.middle.2", x, slot_ref)

        # upsamples (stage 0: 96->96, stage 1: 48->96, stage 2: 48->48, stage 3: 24->24)
        for idx in (0, 1, 2):
            x = self._residual_block(f"decoder.upsamples.{idx}", x, slot_ref)
        x = self._resample("decoder.upsamples.3", x, slot_ref, is_3d=True)

        x = self._residual_block("decoder.upsamples.4", x, slot_ref, has_shortcut=True)
        for idx in (5, 6):
            x = self._residual_block(f"decoder.upsamples.{idx}", x, slot_ref)
        x = self._resample("decoder.upsamples.7", x, slot_ref, is_3d=True)

        for idx in (8, 9, 10):
            x = self._residual_block(f"decoder.upsamples.{idx}", x, slot_ref)
        x = self._resample("decoder.upsamples.11", x, slot_ref, is_3d=False)

        for idx in (12, 13, 14):
            x = self._residual_block(f"decoder.upsamples.{idx}", x, slot_ref)

        # head
        x = self._silu(self._rms_norm(x, "decoder.head.0.gamma"))
        x = self._run_cached_causal_conv3d(x, "decoder.head.2.weight", "decoder.head.2.bias", slot=slot_ref[0])
        slot_ref[0] += 1
        assert slot_ref[0] == self._n_cache_slots
        return x

    def decode_chunk(self, z_chunk: np.ndarray) -> np.ndarray:
        """Decode one normalized latent chunk ``[16, H, W]`` or ``[1, 16, H, W]`` causally.

        Returns uint8 RGB frames ``(K, H*8, W*8, 3)`` (`K=1` on chunk 0, `K=4` afterwards).
        """
        import mlx.core as mx

        arr = np.asarray(z_chunk, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[None]
        if arr.ndim != 4 or arr.shape[0] != 1 or arr.shape[1] != self.latent_channels:
            raise ValueError(f"Expected [1, 16, H, W] chunk, got {arr.shape}")

        # [1, 16, H, W] -> [1, 1, H, W, 16] and denormalize
        z = mx.array(np.ascontiguousarray(arr[:, None, :, :, :].transpose(0, 1, 3, 4, 2)), dtype=mx.float32)
        z = (z * self._lat_std + self._lat_mean).astype(self.mx_dtype)
        out = self._decode_one_latent(z)
        out = mx.clip(out, -1.0, 1.0) * 0.5 + 0.5
        rgb_u8 = (mx.clip(out[0], 0.0, 1.0) * 255.0 + 0.5).astype(mx.uint8)
        caches = [c for c in self._feat_cache if c is not None and not isinstance(c, str)]
        mx.eval(rgb_u8, *caches)
        return np.array(rgb_u8)

    def decode_video(self, latents: np.ndarray, *, as_uint8: bool = True) -> np.ndarray:
        """Decode ``[1, 16, T, H, W]`` or ``[16, T, H, W]`` causally to RGB ``[T_out, H*8, W*8, 3]``."""
        import mlx.core as mx

        arr = np.asarray(latents, dtype=np.float32)
        if arr.ndim == 4:
            arr = arr[None]
        if arr.ndim != 5 or arr.shape[1] != self.latent_channels:
            raise ValueError(f"Expected [B, 16, T, H, W], got {arr.shape}")
        if arr.shape[0] != 1:
            raise ValueError("decode_video expects batch size 1")

        self.reset_state()
        z_all = mx.array(np.ascontiguousarray(arr.transpose(0, 2, 3, 4, 1)), dtype=mx.float32)
        z_all = (z_all * self._lat_std + self._lat_mean).astype(self.mx_dtype)

        chunks = []
        for t in range(z_all.shape[1]):
            out_t = self._decode_one_latent(z_all[:, t : t + 1])
            out_t = mx.clip(out_t, -1.0, 1.0) * 0.5 + 0.5
            caches = [c for c in self._feat_cache if c is not None and not isinstance(c, str)]
            mx.eval(out_t, *caches)
            chunks.append(out_t[0])
        full = mx.concatenate(chunks, axis=0)
        if as_uint8:
            u8 = (mx.clip(full, 0.0, 1.0) * 255.0 + 0.5).astype(mx.uint8)
            mx.eval(u8)
            return np.array(u8)
        f32 = mx.clip(full, 0.0, 1.0).astype(mx.float32)
        mx.eval(f32)
        return np.array(f32)


# ---------------------------------------------------------------------------
# Self-contained PyTorch LightVAE (`lightvaew2_1`) reference + high-FI encoder
# ---------------------------------------------------------------------------


def _build_torch_lightvae(checkpoint_path: Path, device: Any, dtype: Any):
    """Build exact LightX2V `WanVAE_` (`dim=96, pruning_rate=0.75`) in PyTorch."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class CausalConv3d(nn.Conv3d):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._padding = (
                self.padding[2], self.padding[2],
                self.padding[1], self.padding[1],
                2 * self.padding[0], 0,
            )
            self.padding = (0, 0, 0)

        def forward(self, x, cache_x=None):
            pad = list(self._padding)
            if cache_x is not None and self._padding[4] > 0:
                x = torch.cat([cache_x.to(x.device), x], dim=2)
                pad[4] -= cache_x.shape[2]
            return super().forward(F.pad(x, pad))

    class RMS_norm(nn.Module):
        def __init__(self, dim, channel_first=True, images=True):
            super().__init__()
            shape = (dim, *((1, 1) if images else (1, 1, 1))) if channel_first else (dim,)
            self.scale = dim**0.5
            self.gamma = nn.Parameter(torch.ones(shape))

        def forward(self, x):
            return F.normalize(x, dim=1) * self.scale * self.gamma

    class Resample(nn.Module):
        def __init__(self, dim, mode):
            super().__init__()
            self.mode = mode
            if mode in ("upsample2d", "upsample3d"):
                self.resample = nn.Sequential(
                    nn.Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                    nn.Conv2d(dim, dim // 2, 3, padding=1),
                )
                if mode == "upsample3d":
                    self.time_conv = CausalConv3d(dim, dim * 2, (3, 1, 1), padding=(1, 0, 0))
            elif mode in ("downsample2d", "downsample3d"):
                self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2)))
                if mode == "downsample3d":
                    self.time_conv = CausalConv3d(dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0))

        def forward(self, x, feat_cache=None, feat_idx=None):
            b, c, t, h, w = x.size()
            if self.mode == "upsample3d" and feat_cache is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    feat_cache[idx] = "Rep"
                    feat_idx[0] += 1
                else:
                    cache_x = x[:, :, -CACHE_T:, :, :].clone()
                    if cache_x.shape[2] < 2 and torch.is_tensor(feat_cache[idx]):
                        cache_x = torch.cat([feat_cache[idx][:, :, -1:].to(x.device), cache_x], dim=2)
                    if cache_x.shape[2] < 2 and isinstance(feat_cache[idx], str):
                        cache_x = torch.cat([torch.zeros_like(cache_x), cache_x], dim=2)
                    x = self.time_conv(x) if isinstance(feat_cache[idx], str) else self.time_conv(x, feat_cache[idx])
                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1
                    x = x.reshape(b, 2, c, t, h, w)
                    x = torch.stack((x[:, 0], x[:, 1]), 3).reshape(b, c, t * 2, h, w)
            t_cur = x.shape[2]
            xr = x.permute(0, 2, 1, 3, 4).reshape(b * t_cur, c, h, w)
            xr = self.resample(xr)
            x = xr.reshape(b, t_cur, xr.shape[1], xr.shape[2], xr.shape[3]).permute(0, 2, 1, 3, 4)
            if self.mode == "downsample3d" and feat_cache is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    feat_cache[idx] = x.clone()
                    feat_idx[0] += 1
                else:
                    cache_x = x[:, :, -1:, :, :].clone()
                    x = self.time_conv(torch.cat([feat_cache[idx][:, :, -1:, :, :], x], 2))
                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1
            return x

    def _cached_causal_conv3d(conv, inp, feat_cache, feat_idx):
        idx = feat_idx[0]
        cache_x = inp[:, :, -CACHE_T:, :, :].clone()
        if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
            cache_x = torch.cat([feat_cache[idx][:, :, -1:].to(inp.device), cache_x], dim=2)
        out = conv(inp, feat_cache[idx])
        feat_cache[idx] = cache_x
        feat_idx[0] += 1
        return out

    class ResidualBlock(nn.Module):
        def __init__(self, in_dim, out_dim):
            super().__init__()
            self.residual = nn.Sequential(
                RMS_norm(in_dim, images=False), nn.SiLU(),
                CausalConv3d(in_dim, out_dim, 3, padding=1),
                RMS_norm(out_dim, images=False), nn.SiLU(), nn.Identity(),
                CausalConv3d(out_dim, out_dim, 3, padding=1),
            )
            self.shortcut = CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

        def forward(self, x, feat_cache=None, feat_idx=None):
            h = self.shortcut(x)
            for layer in self.residual:
                if isinstance(layer, CausalConv3d) and feat_cache is not None:
                    x = _cached_causal_conv3d(layer, x, feat_cache, feat_idx)
                else:
                    x = layer(x)
            return x + h

    class AttentionBlock(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.norm = RMS_norm(dim, images=True)
            self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
            self.proj = nn.Conv2d(dim, dim, 1)

        def forward(self, x):
            b, c, t, h, w = x.size()
            xf = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
            xf = self.norm(xf)
            q, k, v = self.to_qkv(xf).reshape(b * t, 1, c * 3, -1).permute(0, 1, 3, 2).contiguous().chunk(3, dim=-1)
            attn = F.scaled_dot_product_attention(q, k, v).squeeze(1).permute(0, 2, 1).reshape(b * t, c, h, w)
            out = self.proj(attn).reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)
            return out + x

    class Encoder3d(nn.Module):
        def __init__(self):
            super().__init__()
            dims = [int(96 * u * 0.25) for u in (1, 1, 2, 4, 4)]  # [24, 24, 48, 96, 96]
            self.conv1 = CausalConv3d(3, dims[0], 3, padding=1)
            downsamples = []
            temperal_downsample = (False, True, True)
            for i, (in_d, out_d) in enumerate(zip(dims[:-1], dims[1:])):
                for _ in range(2):
                    downsamples.append(ResidualBlock(in_d, out_d))
                    in_d = out_d
                if i != 3:
                    downsamples.append(Resample(out_d, "downsample3d" if temperal_downsample[i] else "downsample2d"))
            self.downsamples = nn.Sequential(*downsamples)
            self.middle = nn.Sequential(ResidualBlock(dims[-1], dims[-1]), AttentionBlock(dims[-1]), ResidualBlock(dims[-1], dims[-1]))
            self.head = nn.Sequential(RMS_norm(dims[-1], images=False), nn.SiLU(), CausalConv3d(dims[-1], 32, 3, padding=1))

        def forward(self, x, feat_cache=None, feat_idx=None):
            x = _cached_causal_conv3d(self.conv1, x, feat_cache, feat_idx)
            for layer in self.downsamples:
                x = layer(x, feat_cache, feat_idx)
            for layer in self.middle:
                x = layer(x, feat_cache, feat_idx) if isinstance(layer, ResidualBlock) else layer(x)
            for layer in self.head:
                x = _cached_causal_conv3d(layer, x, feat_cache, feat_idx) if isinstance(layer, CausalConv3d) else layer(x)
            return x

    class Decoder3d(nn.Module):
        def __init__(self):
            super().__init__()
            dims = [int(96 * u * 0.25) for u in (4, 4, 4, 2, 1)]  # [96, 96, 96, 48, 24]
            self.conv1 = CausalConv3d(16, dims[0], 3, padding=1)
            self.middle = nn.Sequential(ResidualBlock(dims[0], dims[0]), AttentionBlock(dims[0]), ResidualBlock(dims[0], dims[0]))
            upsamples = []
            temperal_upsample = (True, True, False)
            for i, (in_d, out_d) in enumerate(zip(dims[:-1], dims[1:])):
                if i in (1, 2, 3):
                    in_d = in_d // 2
                for _ in range(3):
                    upsamples.append(ResidualBlock(in_d, out_d))
                    in_d = out_d
                if i != 3:
                    upsamples.append(Resample(out_d, "upsample3d" if temperal_upsample[i] else "upsample2d"))
            self.upsamples = nn.Sequential(*upsamples)
            self.head = nn.Sequential(RMS_norm(dims[-1], images=False), nn.SiLU(), CausalConv3d(dims[-1], 3, 3, padding=1))

        def forward(self, x, feat_cache=None, feat_idx=None):
            x = _cached_causal_conv3d(self.conv1, x, feat_cache, feat_idx)
            for layer in self.middle:
                x = layer(x, feat_cache, feat_idx) if isinstance(layer, ResidualBlock) else layer(x)
            for layer in self.upsamples:
                x = layer(x, feat_cache, feat_idx)
            for layer in self.head:
                x = _cached_causal_conv3d(layer, x, feat_cache, feat_idx) if isinstance(layer, CausalConv3d) else layer(x)
            return x

    class TorchWanLightVAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = Encoder3d()
            self.conv1 = CausalConv3d(32, 32, 1)
            self.conv2 = CausalConv3d(16, 16, 1)
            self.decoder = Decoder3d()
            self.n_dec = sum(1 for m in self.decoder.modules() if isinstance(m, CausalConv3d))
            self.n_enc = sum(1 for m in self.encoder.modules() if isinstance(m, CausalConv3d))

        def encode_norm(self, vid_bcthw: torch.Tensor, mean: torch.Tensor, inv_std: torch.Tensor) -> torch.Tensor:
            t = vid_bcthw.shape[2]
            iters = 1 + (t - 1) // 4
            enc_cache = [None] * self.n_enc
            outs = []
            for i in range(iters):
                sl = vid_bcthw[:, :, :1] if i == 0 else vid_bcthw[:, :, 1 + 4 * (i - 1) : 1 + 4 * i]
                outs.append(self.encoder(sl, feat_cache=enc_cache, feat_idx=[0]).cpu())
                if vid_bcthw.device.type == "mps":
                    torch.mps.empty_cache()
            out = torch.cat(outs, dim=2).to(vid_bcthw.device)
            mu, _ = self.conv1(out).chunk(2, dim=1)
            return (mu - mean) * inv_std

        def decode_norm(self, z_norm: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
            z = z_norm * std + mean
            x = self.conv2(z)
            dec_cache = [None] * self.n_dec
            outs = []
            for i in range(x.shape[2]):
                outs.append(self.decoder(x[:, :, i : i + 1], feat_cache=dec_cache, feat_idx=[0]))
            return torch.cat(outs, dim=2)

    raw_np = load_safetensors_np(str(checkpoint_path))
    state = {k: torch.from_numpy(v) for k, v in raw_np.items()}
    model = TorchWanLightVAE()
    model.load_state_dict(state, strict=True)
    return model.to(device=device, dtype=dtype).eval()


class LightVaeTorchCodec:
    """Reference PyTorch LightVAE (`lightvaew2_1`) encoder/decoder wrapper."""

    def __init__(self, device: str = "auto", dtype: str = "float32", checkpoint_path: Path | None = None) -> None:
        import torch

        if checkpoint_path is None:
            _, checkpoint_path = ensure_lightvae_files()
        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = torch.device(device)
        self.dtype = torch.float16 if (dtype == "float16" and self.device.type != "cpu") else torch.float32
        self.model = _build_torch_lightvae(Path(checkpoint_path), self.device, self.dtype)
        self._mean = torch.tensor(WAN21_LATENTS_MEAN, device=self.device, dtype=self.dtype).view(1, 16, 1, 1, 1)
        self._std = torch.tensor(WAN21_LATENTS_STD, device=self.device, dtype=self.dtype).view(1, 16, 1, 1, 1)
        self._inv_std = 1.0 / self._std

    def encode_video(self, frames_thwc_u8: np.ndarray, *, parallel: bool = True) -> np.ndarray:
        """Encode ``[T, H, W, 3]`` uint8 RGB frames into normalized Wan2.1 latents ``[1, 16, T_lat, H/8, W/8]``."""
        import torch

        del parallel
        arr = np.asarray(frames_thwc_u8)
        if arr.ndim != 4 or arr.shape[-1] != 3:
            raise ValueError(f"Expected [T, H, W, 3], got {arr.shape}")
        x = (
            torch.from_numpy(arr.transpose(3, 0, 1, 2).copy())
            .unsqueeze(0)
            .to(device=self.device, dtype=self.dtype)
            / 127.5
            - 1.0
        )
        with torch.no_grad():
            z = self.model.encode_norm(x, self._mean, self._inv_std)
        return z.float().cpu().numpy()

    def decode_video(self, latents_bcthw: np.ndarray, *, parallel: bool = True) -> np.ndarray:
        """Decode ``[1, 16, T_lat, H, W]`` normalized latents to float32 ``[T_out, H*8, W*8, 3]`` in [0, 1]."""
        import torch

        del parallel
        z = torch.from_numpy(np.asarray(latents_bcthw, dtype=np.float32)).to(device=self.device, dtype=self.dtype)
        with torch.no_grad():
            out = self.model.decode_norm(z, self._mean, self._std)
            rgb = (out.clamp(-1.0, 1.0) * 0.5 + 0.5).clamp(0.0, 1.0)
        return rgb[0].permute(1, 2, 3, 0).float().cpu().numpy()
