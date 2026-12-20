"""Native Apple Silicon MLX causal latent decoders (`taehv`, `lighttae`, `lightvae`)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load_file as load_safetensors_np

from nmr_live.paths import LIGHTVAE_CACHE_DIR, LIGHTVAE_PRO_CACHE_DIR, TAEV_CACHE_DIR

# Path imported from nmr_live.paths
TAEW2_1_SHA256 = "d26151e76cdc2c9424bef988de874b33d9a53f30ef3060cd556c429c469c797e"

# Path imported from nmr_live.paths
LIGHTTAEW2_1_V2_SHA256 = "ec8ad469a40609953f1a31b15fd3ef716f66caf19332efb2befa03435a2c81e9"
LIGHTVAEW2_1_SHA256 = "1821a86dacb322e33da0995e920818f11bac1655d38177586f3ebc35bc7a4ba8"
LIGHTVAE_PRO_FILE = "lightvae-pro-wan21-decoder.safetensors"
LIGHTVAE_PRO_SHA256 = "15597278a84b3b416f5f41552ed38a6145a403e5792760979f7bb74f7fb5c0eb"

# Wan 2.1 AutoencoderKLWan channel-wise normalization statistics (z_dim=16).
WAN21_LATENTS_MEAN = np.array(
    [
        -0.7571, -0.7089, -0.9113, 0.1075,
        -0.1745, 0.9653, -0.1517, 1.5508,
        0.4134, -0.0715, 0.5517, -0.3632,
        -0.1922, -0.9497, 0.2503, -0.2921,
    ],
    dtype=np.float32,
)
WAN21_LATENTS_STD = np.array(
    [
        2.8184, 1.4541, 2.3275, 2.6558,
        1.2196, 1.7708, 2.6052, 2.0743,
        3.2687, 2.1526, 2.8652, 1.5579,
        1.6382, 1.1253, 2.8251, 1.9160,
    ],
    dtype=np.float32,
)

ENCODER_BACKENDS = ("taehv", "lighttae", "lightvae")
DECODER_BACKENDS = (*ENCODER_BACKENDS, "lightvae_pro")
DEFAULT_DECODER = "lighttae"


def _verify_sha256(path: Path, expected: str, label: str) -> None:
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != expected:
        raise RuntimeError(f"{label} SHA-256 mismatch: {digest} != {expected}")


def _ensure_hf_weight(path: Path, sha256: str, *, repo: str, revision: str, filename: str) -> Path:
    """Verify a pinned weight before publishing it atomically, including on first use."""
    if path.is_file():
        _verify_sha256(path, sha256, path.name)
        return path

    from tempfile import TemporaryDirectory

    from huggingface_hub import hf_hub_download

    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        downloaded = Path(
            hf_hub_download(
                repo_id=repo,
                revision=revision,
                filename=filename,
                local_dir=tmp,
            )
        )
        _verify_sha256(downloaded, sha256, path.name)
        downloaded.replace(path)
    return path


def ensure_lightvae_pro_file(cache_dir: Path | None = None) -> Path:
    """Download only the Wan 2.1 temporal low-rank student."""
    directory = Path(cache_dir) if cache_dir is not None else LIGHTVAE_PRO_CACHE_DIR
    return _ensure_hf_weight(
        directory / LIGHTVAE_PRO_FILE,
        LIGHTVAE_PRO_SHA256,
        repo="lightx2v/LightVAE",
        revision="33cd518b3308cda8850f6e97b24acc5f8c5e8040",
        filename=LIGHTVAE_PRO_FILE,
    )


def ensure_taev_files(cache_dir: Path | None = None) -> tuple[Path, Path]:
    """Return paths to cached `(taehv.py, taew2_1.pth)` verifying weight SHA-256."""
    cdir = Path(cache_dir) if cache_dir is not None else TAEV_CACHE_DIR
    py_path = cdir / "taehv.py"
    ckpt_path = cdir / "taew2_1.pth"
    if not py_path.is_file() or not ckpt_path.is_file():
        raise FileNotFoundError(
            f"TAEHV files not found in {cdir}. Run Step 1 setup to fetch taehv.py and taew2_1.pth."
        )
    _verify_sha256(ckpt_path, TAEW2_1_SHA256, "taew2_1.pth")
    return py_path, ckpt_path


def ensure_lightvae_files(cache_dir: Path | None = None) -> tuple[Path, Path]:
    """Return paths to cached `(lighttaew2_1_v2.safetensors, lightvaew2_1.safetensors)`."""
    cdir = Path(cache_dir) if cache_dir is not None else LIGHTVAE_CACHE_DIR
    lt_path = cdir / "lighttaew2_1_v2.safetensors"
    lv_path = cdir / "lightvaew2_1.safetensors"
    if not lt_path.is_file() or not lv_path.is_file():
        raise FileNotFoundError(
            f"LightVAE files not found in {cdir}. Fetch lighttaew2_1_v2.safetensors and lightvaew2_1.safetensors."
        )
    _verify_sha256(lt_path, LIGHTTAEW2_1_V2_SHA256, "lighttaew2_1_v2.safetensors")
    _verify_sha256(lv_path, LIGHTVAEW2_1_SHA256, "lightvaew2_1.safetensors")
    return lt_path, lv_path


def _load_taehv_state_numpy(path: Path) -> dict[str, np.ndarray]:
    if path.suffix == ".safetensors":
        return {k: v.astype(np.float32) for k, v in load_safetensors_np(str(path)).items()}
    import torch

    raw_sd = torch.load(path, map_location="cpu", weights_only=True)
    return {k: v.detach().float().cpu().numpy() for k, v in raw_sd.items()}


_load_state_numpy = _load_taehv_state_numpy


def _save_decoder_state(dec: Any) -> Any:
    if hasattr(dec, "save_state"):
        return dec.save_state()
    return None


def _load_decoder_state(dec: Any, saved: Any) -> None:
    if saved is None:
        dec.reset_state()
    elif hasattr(dec, "restore_state"):
        dec.restore_state(saved)
    elif hasattr(dec, "load_state"):
        dec.load_state(saved)


_LIGHTTAE_TGROW_STRIDES: dict[str, int] = {
    "decoder.7.conv.weight": 256,
    "decoder.13.conv.weight": 256,
    "decoder.19.conv.weight": 128,
}


def _slice_lighttae_tgrow_weight(key: str, arr: np.ndarray) -> np.ndarray:
    stride = _LIGHTTAE_TGROW_STRIDES.get(key)
    if stride is not None and arr.shape[0] > stride:
        return arr[-stride:]
    return arr


def serialize_lighttae_weights_fp16(checkpoint_path: Path, *, layout: str = "OHWI") -> bytes:
    """Serialize decoder-only LightTAE v2 weights as FP16 with a compact JSON manifest header.

    Wire framing matches player binary packets:
    `[4-byte big-endian uint32 header_len][UTF-8 JSON manifest][concatenated little-endian float16 tensor bytes]`.
    Runs purely on CPU using NumPy/safetensors without importing MLX.
    """
    norm_layout = layout.strip().upper()
    if norm_layout not in ("OHWI", "OIHW"):
        raise ValueError(f"Unsupported weight layout: {layout!r} (expected 'OHWI' or 'OIHW')")

    raw_sd = _load_taehv_state_numpy(Path(checkpoint_path))
    tensors_meta: list[dict[str, Any]] = []
    chunks: list[bytes] = []
    offset = 0

    for k in sorted(raw_sd.keys()):
        if not k.startswith("decoder."):
            continue
        arr = _slice_lighttae_tgrow_weight(k, raw_sd[k])
        if arr.ndim == 4 and norm_layout == "OHWI":
            arr = np.ascontiguousarray(arr.transpose(0, 2, 3, 1))
        arr_f16 = np.ascontiguousarray(arr, dtype="<f2")
        raw_bytes = arr_f16.tobytes()
        tensors_meta.append(
            {
                "name": k,
                "shape": [int(d) for d in arr_f16.shape],
                "dtype": "float16",
                "offset": offset,
                "nbytes": len(raw_bytes),
            }
        )
        chunks.append(raw_bytes)
        offset += len(raw_bytes)

    manifest = {
        "format": "nmr-lighttae-v2-fp16",
        "layout": norm_layout,
        "dtype": "float16",
        "sha256": LIGHTTAEW2_1_V2_SHA256,
        "latent_channels": 16,
        "t_upscale": 4,
        "frames_to_trim": 3,
        "total_tensor_bytes": offset,
        "tensors": tensors_meta,
    }
    hdr_bytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    return struct.pack(">I", len(hdr_bytes)) + hdr_bytes + b"".join(chunks)


def _load_taehv_module(py_path: Path):
    spec = importlib.util.spec_from_file_location("nmr_cached_taehv", str(py_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load {py_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@dataclass(frozen=True)
class PreparedTaehvWeights:
    """CPU-prepared NumPy tensors for `TaehvMlxDecoder` ready for MLX upload."""

    checkpoint_path: Path
    w_ohwi: dict[str, np.ndarray]
    bias_nhwc: dict[str, np.ndarray]


@dataclass(frozen=True)
class PreparedMlxDecoder:
    """CPU-prepared decoder payload ready for locked MLX materialization."""

    name: str
    dtype: str
    payload: Any
    denormalize: bool = False


class TaehvMlxDecoder:
    """Native Apple Silicon MLX port of Wan 2.1 TAEHV (`taew2_1.pth` / `lighttaew2_1_v2.safetensors`).

    Weights are converted once from PyTorch ``OIHW`` to MLX ``OHWI`` layout so all
    convolutions execute natively in ``NHWC`` without per-layer transposes. Supports both
    fast batch ``decode_video`` and causal chunk-by-chunk ``decode_chunk`` streaming.
    """

    @classmethod
    def prepare_weights(cls, checkpoint_path: Path | None = None) -> PreparedTaehvWeights:
        """Load and transpose checkpoint weights into OHWI/NHWC NumPy arrays on CPU."""
        if checkpoint_path is None:
            _, checkpoint_path = ensure_taev_files()
        ckpt = Path(checkpoint_path)
        raw_sd = _load_taehv_state_numpy(ckpt)
        # Patch TGrow(7) stride=1 if checkpoint stored 2x stride channels
        # decoder.7.conv.weight has shape (256 * stride, 256, 1, 1); we need 256*1 = 256
        w_ohwi: dict[str, np.ndarray] = {}
        bias_nhwc: dict[str, np.ndarray] = {}
        for k, arr in raw_sd.items():
            if not k.startswith("decoder."):
                continue
            arr = _slice_lighttae_tgrow_weight(k, arr)
            if arr.ndim == 4:
                # OIHW -> OHWI
                w_ohwi[k] = np.ascontiguousarray(arr.transpose(0, 2, 3, 1))
            elif arr.ndim == 1:
                bias_nhwc[k] = np.ascontiguousarray(arr.reshape(1, 1, 1, -1))
        return PreparedTaehvWeights(checkpoint_path=ckpt, w_ohwi=w_ohwi, bias_nhwc=bias_nhwc)

    def __init__(
        self,
        checkpoint_path: Path | None = None,
        dtype: str = "float16",
        *,
        denormalize: bool = False,
        prepared_weights: PreparedTaehvWeights | None = None,
    ) -> None:
        import mlx.core as mx

        prepared = prepared_weights if prepared_weights is not None else self.prepare_weights(checkpoint_path)
        self.checkpoint_path = prepared.checkpoint_path
        self.dtype_name = dtype
        self.mx_dtype = mx.float16 if dtype == "float16" else mx.float32
        self.denormalize = bool(denormalize)
        self.latent_channels = 16
        self.t_upscale = 4
        self.frames_to_trim = 3
        self._lat_mean = mx.array(WAN21_LATENTS_MEAN.reshape(1, 1, 1, 16), dtype=mx.float32)
        self._lat_std = mx.array(WAN21_LATENTS_STD.reshape(1, 1, 1, 16), dtype=mx.float32)

        w_ohwi = {k: mx.array(arr).astype(self.mx_dtype) for k, arr in prepared.w_ohwi.items()}
        bias_nhwc = {k: mx.array(arr).astype(self.mx_dtype) for k, arr in prepared.bias_nhwc.items()}
        mx.eval(*w_ohwi.values(), *bias_nhwc.values())
        self.w = w_ohwi
        self.b = bias_nhwc
        self.reset_state()

    def reset_state(self) -> None:
        """Reset causal MemBlock temporal caches before starting a new stream."""
        self._mem: dict[int, Any] = {}
        self._emitted_raw_frames = 0

    def save_state(self) -> tuple[dict[int, Any], int]:
        """Capture the current causal MemBlock state in O(1) time without copying tensors."""
        return (dict(self._mem), int(self._emitted_raw_frames))

    def load_state(self, state: tuple[dict[int, Any], int] | None) -> None:
        """Restore a previously saved causal MemBlock state (or reset if None) in O(1) time."""
        if state is None:
            self.reset_state()
            return
        mem, emitted = state
        self._mem = dict(mem)
        self._emitted_raw_frames = int(emitted)

    def restore_state(self, state: tuple[dict[int, Any], int] | None) -> None:
        """Alias for ``load_state`` to restore a previously saved causal MemBlock state."""
        self.load_state(state)

    def _conv2d(self, x: Any, w_key: str, b_key: str | None = None, pad: int = 1) -> Any:
        import mlx.core as mx

        y = mx.conv2d(x, self.w[w_key], stride=1, padding=pad)
        if b_key is not None and b_key in self.b:
            y = y + self.b[b_key]
        return y

    def _memblock_step(self, idx: int, x: Any) -> Any:
        import mlx.core as mx

        past = self._mem.get(idx)
        if past is None:
            past = mx.zeros_like(x)
        self._mem[idx] = x
        cat = mx.concatenate([x, past], axis=3)
        h = mx.maximum(self._conv2d(cat, f"decoder.{idx}.conv.0.weight", f"decoder.{idx}.conv.0.bias", pad=1), 0.0)
        h = mx.maximum(self._conv2d(h, f"decoder.{idx}.conv.2.weight", f"decoder.{idx}.conv.2.bias", pad=1), 0.0)
        h = self._conv2d(h, f"decoder.{idx}.conv.4.weight", f"decoder.{idx}.conv.4.bias", pad=1)
        skip_key = f"decoder.{idx}.skip.weight"
        skip = self._conv2d(x, skip_key, pad=0) if skip_key in self.w else x
        return mx.maximum(h + skip, 0.0)

    def _memblock_parallel(self, idx: int, x_bt_hwc: Any, n: int) -> Any:
        import mlx.core as mx

        nt, h, ww, c = x_bt_hwc.shape
        t = nt // n
        x_seq = x_bt_hwc.reshape(n, t, h, ww, c)
        past = mx.concatenate([mx.zeros((n, 1, h, ww, c), dtype=x_bt_hwc.dtype), x_seq[:, :-1]], axis=1)
        past = past.reshape(nt, h, ww, c)
        cat = mx.concatenate([x_bt_hwc, past], axis=3)
        hh = mx.maximum(self._conv2d(cat, f"decoder.{idx}.conv.0.weight", f"decoder.{idx}.conv.0.bias", pad=1), 0.0)
        hh = mx.maximum(self._conv2d(hh, f"decoder.{idx}.conv.2.weight", f"decoder.{idx}.conv.2.bias", pad=1), 0.0)
        hh = self._conv2d(hh, f"decoder.{idx}.conv.4.weight", f"decoder.{idx}.conv.4.bias", pad=1)
        skip_key = f"decoder.{idx}.skip.weight"
        skip = self._conv2d(x_bt_hwc, skip_key, pad=0) if skip_key in self.w else x_bt_hwc
        return mx.maximum(hh + skip, 0.0)

    @staticmethod
    def _upsample2(x: Any) -> Any:
        import mlx.core as mx

        b, h, ww, c = x.shape
        x = x.reshape(b, h, 1, ww, 1, c)
        x = mx.broadcast_to(x, (b, h, 2, ww, 2, c))
        return x.reshape(b, h * 2, ww * 2, c)

    def _tgrow_step(self, idx: int, x: Any, stride: int) -> list[Any]:
        y = self._conv2d(x, f"decoder.{idx}.conv.weight", pad=0)
        if stride == 1:
            return [y]
        b, h, ww, c_all = y.shape
        c = c_all // stride
        # TGrow.forward splits channel chunks into sequential frames in time
        return [y[:, :, :, s * c : (s + 1) * c] for s in range(stride)]

    def _tgrow_parallel(self, idx: int, x: Any, stride: int) -> Any:
        y = self._conv2d(x, f"decoder.{idx}.conv.weight", pad=0)
        if stride == 1:
            return y
        nt, h, ww, c_all = y.shape
        c = c_all // stride
        return y.reshape(nt, h, ww, stride, c).transpose(0, 3, 1, 2, 4).reshape(nt * stride, h, ww, c)

    def decode_chunk(self, z_chunk: np.ndarray) -> np.ndarray:
        """Decode one latent chunk ``[16, H, W]`` or ``[1, 16, H, W]`` causally.

        Returns uint8 RGB frames of shape ``(K, H*8, W*8, 3)``, where chunk 0 emits
        ``K=1`` frame (after trimming 3 startup frames) and each subsequent chunk emits ``K=4``.
        """
        import mlx.core as mx

        arr = np.asarray(z_chunk, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[None]
        if arr.ndim != 4 or arr.shape[0] != 1 or arr.shape[1] != self.latent_channels:
            raise ValueError(f"Expected [1, 16, H, W] chunk, got {arr.shape}")

        # NCHW -> NHWC
        x = mx.array(np.ascontiguousarray(arr.transpose(0, 2, 3, 1)), dtype=mx.float32)
        if self.denormalize:
            x = x * self._lat_std + self._lat_mean
        x = x.astype(self.mx_dtype)
        x = mx.tanh(x / 3.0) * 3.0
        x = mx.maximum(self._conv2d(x, "decoder.1.weight", "decoder.1.bias", pad=1), 0.0)
        for m in (3, 4, 5):
            x = self._memblock_step(m, x)
        x = self._upsample2(x)
        x = self._tgrow_step(7, x, stride=1)[0]
        x = self._conv2d(x, "decoder.8.weight", None, pad=1)
        for m in (9, 10, 11):
            x = self._memblock_step(m, x)
        x = self._upsample2(x)

        out_stage2: list[Any] = []
        for f1 in self._tgrow_step(13, x, stride=2):
            h2 = self._conv2d(f1, "decoder.14.weight", None, pad=1)
            for m in (15, 16, 17):
                h2 = self._memblock_step(m, h2)
            h2 = self._upsample2(h2)
            out_stage2.extend(self._tgrow_step(19, h2, stride=2))

        # Batch tail convolutions (layers 20..22 have no temporal state)
        x_tail = mx.concatenate(out_stage2, axis=0)
        x_tail = mx.maximum(self._conv2d(x_tail, "decoder.20.weight", None, pad=1), 0.0)
        x_tail = self._conv2d(x_tail, "decoder.22.weight", "decoder.22.bias", pad=1)
        x_tail = mx.clip(x_tail, 0.0, 1.0)
        rgb_u8 = (x_tail * 255.0 + 0.5).astype(mx.uint8)
        mx.eval(rgb_u8)
        out_np = np.array(rgb_u8)

        keep_start = max(0, self.frames_to_trim - self._emitted_raw_frames)
        self._emitted_raw_frames += out_np.shape[0]
        if keep_start >= out_np.shape[0]:
            return out_np[:0]
        return out_np[keep_start:]

    def decode_video(self, latents: np.ndarray, *, as_uint8: bool = True) -> np.ndarray:
        """Fast parallel-over-time decode for latent tensor ``[B, 16, T, H, W]`` or ``[16, T, H, W]``.

        Returns RGB ``[T_out, H*8, W*8, 3]`` (uint8 if ``as_uint8``, else float32 in [0, 1]).
        """
        import mlx.core as mx

        arr = np.asarray(latents, dtype=np.float32)
        if arr.ndim == 4:
            arr = arr[None]
        if arr.ndim != 5 or arr.shape[1] != self.latent_channels:
            raise ValueError(f"Expected [B, 16, T, H, W], got {arr.shape}")
        n, c, t, h, ww = arr.shape
        if n != 1:
            raise ValueError("decode_video expects batch size 1")
        # BTCHW -> (B*T, H, W, C)
        x = mx.array(np.ascontiguousarray(arr.transpose(0, 2, 3, 4, 1).reshape(n * t, h, ww, c)), dtype=mx.float32)
        if self.denormalize:
            x = x * self._lat_std + self._lat_mean
        x = x.astype(self.mx_dtype)
        x = mx.tanh(x / 3.0) * 3.0
        x = mx.maximum(self._conv2d(x, "decoder.1.weight", "decoder.1.bias", pad=1), 0.0)
        for m in (3, 4, 5):
            x = self._memblock_parallel(m, x, n=n)
        x = self._upsample2(x)
        x = self._tgrow_parallel(7, x, stride=1)
        x = self._conv2d(x, "decoder.8.weight", None, pad=1)
        for m in (9, 10, 11):
            x = self._memblock_parallel(m, x, n=n)
        x = self._upsample2(x)
        x = self._tgrow_parallel(13, x, stride=2)
        x = self._conv2d(x, "decoder.14.weight", None, pad=1)
        for m in (15, 16, 17):
            x = self._memblock_parallel(m, x, n=n)
        x = self._upsample2(x)
        x = self._tgrow_parallel(19, x, stride=2)
        x = mx.maximum(self._conv2d(x, "decoder.20.weight", None, pad=1), 0.0)
        x = self._conv2d(x, "decoder.22.weight", "decoder.22.bias", pad=1)
        x = mx.clip(x, 0.0, 1.0)
        if x.shape[0] > self.frames_to_trim:
            x = x[self.frames_to_trim:]
        if as_uint8:
            out_mx = (x * 255.0 + 0.5).astype(mx.uint8)
            mx.eval(out_mx)
            return np.array(out_mx)
        out_mx = x.astype(mx.float32)
        mx.eval(out_mx)
        return np.array(out_mx)


class TaehvTorchCodec:
    """Reference PyTorch TAEHV / LightTAE encoder/decoder wrapper (MPS or CPU)."""

    def __init__(
        self,
        device: str = "auto",
        dtype: str = "float32",
        *,
        checkpoint_path: Path | None = None,
        denormalize: bool = False,
    ) -> None:
        import torch

        py_path, default_ckpt = ensure_taev_files()
        ckpt = Path(checkpoint_path) if checkpoint_path is not None else default_ckpt
        mod = _load_taehv_module(py_path)
        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = torch.device(device)
        self.dtype = torch.float16 if (dtype == "float16" and self.device.type != "cpu") else torch.float32
        self.denormalize = bool(denormalize)
        self.model = mod.TAEHV(str(ckpt), arch_name="taew2_1").to(device=self.device, dtype=self.dtype).eval()

    def encode_video(self, frames_thwc_u8: np.ndarray, *, parallel: bool = True) -> np.ndarray:
        """Encode ``[T, H, W, 3]`` uint8 RGB frames into Wan2.1 latents ``[1, 16, T_lat, H/8, W/8]`` float32."""
        import torch

        arr = np.asarray(frames_thwc_u8)
        if arr.ndim != 4 or arr.shape[-1] != 3:
            raise ValueError(f"Expected [T, H, W, 3], got {arr.shape}")
        x = torch.from_numpy(arr.transpose(0, 3, 1, 2).copy()).unsqueeze(0).to(device=self.device, dtype=self.dtype) / 255.0
        with torch.no_grad():
            z_ntchw = self.model.encode_video(x, parallel=parallel, show_progress_bar=False)
        out = z_ntchw.transpose(1, 2).float().cpu().numpy()
        if self.denormalize:
            mean = WAN21_LATENTS_MEAN.reshape(1, 16, 1, 1, 1)
            std = WAN21_LATENTS_STD.reshape(1, 16, 1, 1, 1)
            out = (out - mean) / std
        return out

    def decode_video(self, latents_bcthw: np.ndarray, *, parallel: bool = True) -> np.ndarray:
        """Decode ``[1, 16, T_lat, H, W]`` latents to float32 ``[T_out, H*8, W*8, 3]`` in [0, 1]."""
        import torch

        arr = np.asarray(latents_bcthw, dtype=np.float32)
        if self.denormalize:
            mean = WAN21_LATENTS_MEAN.reshape(1, 16, 1, 1, 1)
            std = WAN21_LATENTS_STD.reshape(1, 16, 1, 1, 1)
            arr = arr * std + mean
        z = torch.from_numpy(arr).to(device=self.device, dtype=self.dtype)
        with torch.no_grad():
            vid_ntchw = self.model.decode_video(z.transpose(1, 2), parallel=parallel, show_progress_bar=False)
        return vid_ntchw[0].permute(0, 2, 3, 1).float().cpu().numpy()


def prepare_mlx_decoder(name: str = DEFAULT_DECODER, dtype: str = "float16") -> PreparedMlxDecoder:
    """Download, verify, and fold/transpose decoder weights on CPU without invoking MLX."""
    key = name.strip().lower()
    if key == "taehv":
        _, ckpt = ensure_taev_files()
        return PreparedMlxDecoder(
            name=key,
            dtype=dtype,
            payload=TaehvMlxDecoder.prepare_weights(ckpt),
            denormalize=False,
        )
    if key == "lighttae":
        lt_path, _ = ensure_lightvae_files()
        return PreparedMlxDecoder(
            name=key,
            dtype=dtype,
            payload=TaehvMlxDecoder.prepare_weights(lt_path),
            denormalize=True,
        )
    if key == "lightvae":
        from nmr_live.lightvae_mlx import LightVaeMlxDecoder

        _, lv_path = ensure_lightvae_files()
        return PreparedMlxDecoder(
            name=key,
            dtype=dtype,
            payload=LightVaeMlxDecoder.prepare_weights(lv_path),
        )
    if key == "lightvae_pro":
        from nmr_live.lightvae_tlr_mlx import LightVaeProMlxDecoder

        return PreparedMlxDecoder(
            name=key,
            dtype=dtype,
            payload=LightVaeProMlxDecoder.prepare_weights(ensure_lightvae_pro_file(), dtype=dtype),
        )
    raise ValueError(f"Unknown decoder backend {name!r}; expected one of {DECODER_BACKENDS}")


def finalize_mlx_decoder(prepared: PreparedMlxDecoder) -> Any:
    """Upload CPU-prepared decoder weights to MLX and compile any execution stages."""
    key = prepared.name
    if key in ("taehv", "lighttae"):
        return TaehvMlxDecoder(
            dtype=prepared.dtype,
            denormalize=prepared.denormalize,
            prepared_weights=prepared.payload,
        )
    if key == "lightvae":
        from nmr_live.lightvae_mlx import LightVaeMlxDecoder

        return LightVaeMlxDecoder(dtype=prepared.dtype, prepared_weights=prepared.payload)
    if key == "lightvae_pro":
        from nmr_live.lightvae_tlr_mlx import LightVaeProMlxDecoder

        return LightVaeProMlxDecoder(dtype=prepared.dtype, prepared_weights=prepared.payload)
    raise ValueError(f"Unknown decoder backend {key!r}; expected one of {DECODER_BACKENDS}")


def create_mlx_decoder(name: str = DEFAULT_DECODER, dtype: str = "float16") -> Any:
    """Instantiate an MLX latent decoder by backend name (``taehv``, ``lighttae``, ``lightvae``, ``lightvae_pro``)."""
    return finalize_mlx_decoder(prepare_mlx_decoder(name, dtype=dtype))
