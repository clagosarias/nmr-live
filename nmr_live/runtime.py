"""End-to-end NMR-L1 latent streaming runtime: pack, decode, transform, and audit."""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from nmr_live.codec import (
    ChunkMotionField,
    NmrlHeader,
    audit_nmrl,
    iter_nmrl_chunks,
    iter_nmrl_chunks_with_motion,
    pack_nmrl,
    unpack_nmrl,
    unpack_nmrl_header,
    unpack_nmrl_with_motion,
)
from nmr_live.rans import mc_slerp_f32_c

_ORIG_ITER_NMRL_CHUNKS = iter_nmrl_chunks
_ORIG_UNPACK_NMRL = unpack_nmrl
from nmr_live.batch_gen import generate_latents_local_mlx, generate_video_replicate
from nmr_live.lightvae_mlx import LightVaeTorchCodec
from nmr_live.decoders_mlx import (
    DEFAULT_DECODER,
    TaehvTorchCodec,
    create_mlx_decoder,
    ensure_lightvae_files,
)
from nmr_live.enhancer_mlx import DEFAULT_ENHANCER, create_mlx_enhancer, normalize_enhancer_mode


def slerp_latent_pair(
    a: np.ndarray,
    b: np.ndarray,
    alpha: float | np.ndarray,
    *,
    channel_axis: int = 1,
) -> np.ndarray:
    """Spherical linear interpolation along ``channel_axis`` preserving latent norms."""
    a_f = np.asarray(a, dtype=np.float32)
    b_f = np.asarray(b, dtype=np.float32)
    norm_a = np.linalg.norm(a_f, axis=channel_axis, keepdims=True)
    norm_b = np.linalg.norm(b_f, axis=channel_axis, keepdims=True)
    u_a = a_f / np.maximum(norm_a, 1e-8)
    u_b = b_f / np.maximum(norm_b, 1e-8)
    dot = np.clip(np.sum(u_a * u_b, axis=channel_axis, keepdims=True), -1.0, 1.0)
    omega = np.arccos(dot)
    sin_omega = np.sin(omega)
    lin = (1.0 - alpha) * a_f + alpha * b_f
    valid = (sin_omega > 1e-4) & (norm_a > 1e-6) & (norm_b > 1e-6)
    safe_sin = np.where(valid, sin_omega, 1.0)
    w_a = np.sin((1.0 - alpha) * omega) / safe_sin
    w_b = np.sin(alpha * omega) / safe_sin
    target_norm = (1.0 - alpha) * norm_a + alpha * norm_b
    slerped = target_norm * (w_a * u_a + w_b * u_b)
    return np.where(valid, slerped, lin).astype(np.float32)


def mc_slerp_latent_pair(
    a: np.ndarray,
    b: np.ndarray,
    alpha: float,
    motion: ChunkMotionField | None = None,
    *,
    obmc: bool = True,
) -> np.ndarray:
    """Bidirectional MV-warped spherical interpolation with occlusion & intra SLERP fallback."""
    return mc_slerp_f32_c(a, b, float(alpha), motion, obmc=obmc)


def _normalize_interp_mode(mode: str) -> str:
    key = mode.strip().lower().replace("_", "-")
    if key in ("lerp", "linear"):
        return "lerp"
    if key == "slerp":
        return "slerp"
    if key in ("mc-slerp", "mcslerp"):
        return "mc-slerp"
    raise ValueError(f"Unsupported interpolation mode: {mode!r}")


def interpolate_latents(
    latents: np.ndarray,
    *,
    factor: int = 2,
    mode: str = "mc-slerp",
    motions: Sequence[ChunkMotionField | None] | None = None,
    obmc: bool = True,
) -> np.ndarray:
    """Temporally interpolate latent chunks by ``factor`` (e.g. ``2`` or ``4``) at 0 wire bytes.

    Supports ``mode="lerp"`` (alias ``"linear"``), ``mode="slerp"``, and ``mode="mc-slerp"``.
    When ``mode="mc-slerp"`` is used without per-chunk ``motions`` (or on intra / cut chunks
    where ``motions[i] is None``), it automatically falls back to unwarped ``slerp``.
    """
    fac = int(factor)
    if fac < 1:
        raise ValueError(f"Interpolation factor must be >= 1, got {factor}")
    norm_mode = _normalize_interp_mode(mode)
    arr = np.asarray(latents, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[None]
    if arr.ndim != 5:
        raise ValueError(f"Expected [1, C, T, H, W] or [C, T, H, W] latents, got {arr.shape}")
    n, c, t, h, w = arr.shape
    if t <= 1 or fac == 1:
        return arr.copy()
    if motions is not None and len(motions) != t:
        raise ValueError(f"Expected {t} motion entries matching T={t}, got {len(motions)}")

    out_t = (t - 1) * fac + 1
    out = np.empty((n, c, out_t, h, w), dtype=np.float32)
    out[:, :, 0::fac] = arr

    if norm_mode == "lerp":
        for k in range(1, fac):
            alpha = float(k) / float(fac)
            out[:, :, k::fac] = (1.0 - alpha) * arr[:, :, :-1] + alpha * arr[:, :, 1:]
        return out

    if norm_mode == "slerp" or motions is None or not any(m is not None for m in motions):
        for k in range(1, fac):
            alpha = float(k) / float(fac)
            out[:, :, k::fac] = slerp_latent_pair(arr[:, :, :-1], arr[:, :, 1:], alpha, channel_axis=1)
        return out

    for i in range(1, t):
        mv = motions[i]
        a_i = arr[:, :, i - 1]
        b_i = arr[:, :, i]
        for k in range(1, fac):
            alpha = float(k) / float(fac)
            out[:, :, (i - 1) * fac + k] = mc_slerp_latent_pair(a_i, b_i, alpha, mv, obmc=obmc)
    return out


def interpolate_latents_2x(
    latents: np.ndarray,
    *,
    mode: str = "slerp",
    motions: Sequence[ChunkMotionField | None] | None = None,
    obmc: bool = True,
) -> np.ndarray:
    """Insert 2x mid-latents between consecutive chunks (`0` wire bytes).

    Defaults to hyperspherical ``slerp`` when called without motion metadata; pass
    ``mode="mc-slerp"`` with decoded ``motions`` for motion-compensated spherical
    interpolation, or ``mode="lerp"`` / ``"linear"`` for Euclidean midpoint averaging.
    """
    return interpolate_latents(latents, factor=2, mode=mode, motions=motions, obmc=obmc)


def apply_latent_grade(
    latents: np.ndarray,
    *,
    contrast: float = 1.0,
    warmth: float = 0.0,
) -> np.ndarray:
    """Apply smooth live grading directly in latent space prior to MLX synthesis."""
    arr = np.asarray(latents, dtype=np.float32)
    if abs(contrast - 1.0) < 1e-4 and abs(warmth) < 1e-4:
        return arr
    # Contrast modulates spatial-temporal deviation around per-channel mean
    mean = arr.mean(axis=(2, 3, 4), keepdims=True)
    out = mean + contrast * (arr - mean)
    if abs(warmth) >= 1e-4:
        # Gently tilt low-index semantic/color channels in proportion to channel std
        std = np.maximum(arr.std(axis=(2, 3, 4), keepdims=True), 1e-3)
        out = out.copy()
        out[:, 0:4] += warmth * 0.20 * std[:, 0:4]
        out[:, 4:8] -= warmth * 0.12 * std[:, 4:8]
    return out


def iter_transformed_latent_chunks(
    data: bytes | np.ndarray,
    *,
    slowmo_2x: bool = False,
    slowmo_factor: int | None = None,
    interp_mode: str = "mc-slerp",
    contrast: float = 1.0,
    warmth: float = 0.0,
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield `(chunk_idx, z_chunk)` with streaming pairwise interpolation for ungraded slow-mo.

    Accepts either raw NMR1/NMR2 ``bytes`` or a 4D ``[C, T, H, W]`` / 5D ``[1, C, T, H, W]``
    latent array. Supports ``slowmo_factor`` (e.g. ``1``, ``2``, ``4``; defaults to ``2`` when
    ``slowmo_2x=True``) and ``interp_mode`` in ``("mc-slerp", "slerp", "lerp")``.
    When grading is inactive (`abs(contrast - 1.0) < 1e-4` and `abs(warmth) < 1e-4`), chunks
    stream directly with zero upfront full-clip unpacking: chunk 0 emits immediately and each
    subsequent chunk emits its interpolated midpoints (using decoded P-chunk MVs when
    ``interp_mode="mc-slerp"``, automatically falling back to SLERP on intra/array chunks)
    followed by the chunk itself.
    """
    factor = int(slowmo_factor) if slowmo_factor is not None else (2 if slowmo_2x else 1)
    if factor < 1:
        raise ValueError(f"slowmo_factor must be >= 1, got {factor}")
    norm_mode = _normalize_interp_mode(interp_mode)
    is_raw_bytes = isinstance(data, (bytes, bytearray, memoryview))

    if abs(contrast - 1.0) < 1e-4 and abs(warmth) < 1e-4:
        use_motion_stream = (
            is_raw_bytes
            and factor > 1
            and norm_mode == "mc-slerp"
            and iter_nmrl_chunks is _ORIG_ITER_NMRL_CHUNKS
        )
        if use_motion_stream:
            raw_mv_iter: Iterator[tuple[int, np.ndarray, ChunkMotionField | None]] = iter_nmrl_chunks_with_motion(
                bytes(data)
            )
        elif is_raw_bytes:
            raw_mv_iter = ((t, z_c, None) for t, z_c in iter_nmrl_chunks(data))
        else:
            arr = np.asarray(data)
            if arr.ndim == 4:
                arr = arr[None]
            if arr.ndim != 5 or arr.shape[0] != 1:
                raise ValueError(f"Expected [1, C, T, H, W] or [C, T, H, W] latents, got {arr.shape}")
            raw_mv_iter = ((t, np.asarray(arr[:, :, t], dtype=np.float32), None) for t in range(arr.shape[2]))

        if factor == 1:
            for t, cur, _ in raw_mv_iter:
                yield t, cur
            return

        prev: np.ndarray | None = None
        out_idx = 0
        for _, cur, motion in raw_mv_iter:
            if prev is None:
                yield out_idx, cur
                out_idx += 1
            else:
                for k in range(1, factor):
                    alpha = float(k) / float(factor)
                    if norm_mode == "lerp":
                        mid = ((1.0 - alpha) * prev + alpha * cur).astype(np.float32)
                    elif norm_mode == "mc-slerp" and motion is not None:
                        mid = mc_slerp_latent_pair(prev, cur, alpha, motion)
                    else:
                        mid = slerp_latent_pair(prev, cur, alpha, channel_axis=1)
                    yield out_idx, mid
                    out_idx += 1
                yield out_idx, cur
                out_idx += 1
            prev = cur
        return

    motions: list[ChunkMotionField | None] | None = None
    if is_raw_bytes:
        if factor > 1 and norm_mode == "mc-slerp" and unpack_nmrl is _ORIG_UNPACK_NMRL:
            latents, _, _, motions = unpack_nmrl_with_motion(bytes(data))
        else:
            latents, _, _ = unpack_nmrl(data)
    else:
        latents = np.asarray(data, dtype=np.float32)
        if latents.ndim == 4:
            latents = latents[None]
        if latents.ndim != 5 or latents.shape[0] != 1:
            raise ValueError(f"Expected [1, C, T, H, W] or [C, T, H, W] latents, got {latents.shape}")
    if latents.shape[2] == 0:
        return
    if factor > 1:
        latents = interpolate_latents(latents, factor=factor, mode=norm_mode, motions=motions)
    latents = apply_latent_grade(latents, contrast=contrast, warmth=warmth)
    for t in range(latents.shape[2]):
        yield t, latents[:, :, t]


def load_video_rgb_u8(video_path: Path, *, max_frames: int | None = None, fps_override: int | None = None) -> tuple[np.ndarray, int]:
    """Load an MP4/Y4M/MOV video file into ``[T, H, W, 3]`` uint8 RGB (multiple-of-16 padded/cropped)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    fps = int(round(cap.get(cv2.CAP_PROP_FPS) or 24))
    if fps_override is not None:
        fps = fps_override
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if max_frames is not None and len(frames) >= max_frames:
            break
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames read from {video_path}")
    arr = np.stack(frames, axis=0)
    t, h, w, _ = arr.shape
    # Align spatial dimensions to multiples of 8 (TAEHV requires 8x spatial stride)
    h8 = (h // 8) * 8
    w8 = (w // 8) * 8
    arr = arr[:, :h8, :w8, :]
    # Align temporal count to 1 mod 4 cleanly so TAEHV encode->decode matches T in == T out
    rem = (t - 1) % 4
    if rem != 0:
        need = 4 - rem
        pad = np.repeat(arr[-1:], need, axis=0)
        arr = np.concatenate([arr, pad], axis=0)
    return arr, fps


def save_video_mp4(frames_u8: np.ndarray, out_mp4: Path, fps: float) -> None:
    import imageio.v3 as iio

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(out_mp4, frames_u8, fps=float(fps), codec="libx264")


def _build_torch_encoder(encoder_backend: str):
    key = encoder_backend.strip().lower()
    if key == "taehv":
        return TaehvTorchCodec(device="auto", dtype="float32")
    lt_path, lv_path = ensure_lightvae_files()
    if key == "lighttae":
        return TaehvTorchCodec(device="auto", dtype="float32", checkpoint_path=lt_path, denormalize=True)
    if key == "lightvae":
        return LightVaeTorchCodec(device="auto", dtype="float16", checkpoint_path=lv_path)
    raise ValueError(f"Unknown encoder backend {encoder_backend!r}")


def encode_video_to_nmrl(
    video_path: Path,
    out_nmrl: Path,
    *,
    quality: int = 3,
    max_frames: int | None = None,
    fps_override: int | None = None,
    prompt: str = "",
    encoder_backend: str = "lightvae",
    codec_version: int = 2,
    save_ref_latents: bool = True,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Single-pass neural encode of any local video into seekable ``.nmrl`` stream."""
    t0 = time.perf_counter()
    rgb, fps = load_video_rgb_u8(video_path, max_frames=max_frames, fps_override=fps_override)
    t_rgb = rgb.shape[0]
    h, w = rgb.shape[1], rgb.shape[2]

    encoder = _build_torch_encoder(encoder_backend)
    t_enc0 = time.perf_counter()
    latents = encoder.encode_video(rgb, parallel=True)
    taehv_enc_s = time.perf_counter() - t_enc0

    meta = {"source": video_path.name, "backend": f"{encoder_backend}-encode", "encoder_backend": encoder_backend}
    if extra_metadata:
        meta.update(extra_metadata)

    t_pack0 = time.perf_counter()
    pkt = pack_nmrl(
        latents,
        rgb_size=(w, h),
        n_rgb_frames=t_rgb,
        fps_num=fps,
        fps_den=1,
        quality=quality,
        prompt=prompt or video_path.stem,
        metadata=meta,
        version=codec_version,
    )
    pack_s = time.perf_counter() - t_pack0

    out_nmrl.parent.mkdir(parents=True, exist_ok=True)
    out_nmrl.write_bytes(pkt)
    if save_ref_latents:
        np.savez_compressed(out_nmrl.with_suffix(".ref.npz"), latents=latents.astype(np.float16))

    audit = audit_nmrl(pkt)
    kbps = 8 * len(pkt) * fps / (1000.0 * t_rgb)
    return {
        "nmrl_path": str(out_nmrl),
        "bytes": len(pkt),
        "kbps": kbps,
        "compression_ratio": rgb.nbytes / len(pkt),
        "rgb_shape": [t_rgb, h, w],
        "lat_shape": list(latents.shape),
        "fps": fps,
        "quality": quality,
        "taehv_encode_s": taehv_enc_s,
        "pack_s": pack_s,
        "total_s": time.perf_counter() - t0,
        "audit": audit,
    }


def generate_to_nmrl(
    prompt: str,
    out_nmrl: Path,
    *,
    quality: int = 3,
    height: int = 448,
    width: int = 832,
    num_frames: int = 33,
    seed: int = 42,
    steps: int = 3,
    backend: str = "local-mlx",
    codec_version: int = 2,
    save_ref_latents: bool = True,
    progress_cb=None,
    mlx_lock: Any | None = None,
) -> dict[str, Any]:
    """Generate video latents directly to ``.nmrl`` (local MLX raw latents by default)."""
    if backend == "replicate":
        tmp_mp4 = out_nmrl.with_suffix(".replicate.mp4")
        generate_video_replicate(prompt, tmp_mp4, num_frames=max(81, min(121, num_frames)))
        try:
            info = encode_video_to_nmrl(
                tmp_mp4,
                out_nmrl,
                quality=quality,
                max_frames=num_frames,
                prompt=prompt,
                codec_version=codec_version,
                save_ref_latents=save_ref_latents,
                extra_metadata={"source": "wan2.2_cloud_lightvae"},
            )
        finally:
            tmp_mp4.unlink(missing_ok=True)
        info["backend"] = "replicate"
        return info

    import contextlib

    lock = mlx_lock if mlx_lock is not None else contextlib.nullcontext()
    with lock:
        gen_res = generate_latents_local_mlx(
            prompt,
            height=height,
            width=width,
            num_frames=num_frames,
            seed=seed,
            steps=steps,
            progress_cb=progress_cb,
        )
    latents = gen_res["latents"]
    t_pack0 = time.perf_counter()
    pkt = pack_nmrl(
        latents,
        rgb_size=gen_res["rgb_size"],
        n_rgb_frames=gen_res["n_rgb_frames"],
        fps_num=gen_res["fps_num"],
        fps_den=1,
        quality=quality,
        prompt=prompt,
        metadata={
            "backend": gen_res["backend"],
            "seed": seed,
            "steps": gen_res["steps"],
            "text_enc_s": round(gen_res["text_enc_s"], 3),
            "dit_load_s": round(gen_res["dit_load_s"], 3),
            "denoise_s": round(gen_res["denoise_s"], 3),
            "peak_mem_gb": round(gen_res["peak_mem_gb"], 2),
        },
        version=codec_version,
    )
    pack_s = time.perf_counter() - t_pack0
    out_nmrl.parent.mkdir(parents=True, exist_ok=True)
    out_nmrl.write_bytes(pkt)
    if save_ref_latents:
        np.savez_compressed(out_nmrl.with_suffix(".ref.npz"), latents=latents.astype(np.float16))

    audit = audit_nmrl(pkt)
    raw_rgb_bytes = gen_res["n_rgb_frames"] * height * width * 3
    kbps = 8 * len(pkt) * gen_res["fps_num"] / (1000.0 * gen_res["n_rgb_frames"])
    return {
        "nmrl_path": str(out_nmrl),
        "bytes": len(pkt),
        "kbps": kbps,
        "compression_ratio": raw_rgb_bytes / len(pkt),
        "rgb_shape": [gen_res["n_rgb_frames"], height, width],
        "lat_shape": list(latents.shape),
        "fps": gen_res["fps_num"],
        "quality": quality,
        "pack_s": pack_s,
        "text_enc_s": gen_res["text_enc_s"],
        "dit_load_s": gen_res["dit_load_s"],
        "denoise_s": gen_res["denoise_s"],
        "total_gen_s": gen_res["total_gen_s"],
        "peak_mem_gb": gen_res["peak_mem_gb"],
        "prompt_cached": gen_res["prompt_cached"],
        "backend": gen_res["backend"],
        "audit": audit,
    }


def decode_nmrl(
    nmrl_path: Path,
    *,
    out_mp4: Path | None = None,
    slowmo_2x: bool = False,
    slowmo_factor: int | None = None,
    interp_mode: str = "mc-slerp",
    contrast: float = 1.0,
    warmth: float = 0.0,
    streaming: bool = True,
    decoder_name: str = DEFAULT_DECODER,
    decoder: Any | None = None,
    enhance: str = DEFAULT_ENHANCER,
    enhancer: Any | None = None,
) -> tuple[np.ndarray, NmrlHeader, dict[str, Any]]:
    """Decode ``.nmrl`` through native Apple Silicon MLX latent decoder (plus optional 2x HD enhance)."""
    factor = int(slowmo_factor) if slowmo_factor is not None else (2 if slowmo_2x else 1)
    norm_mode = _normalize_interp_mode(interp_mode)
    data = Path(nmrl_path).read_bytes()
    dec = decoder or create_mlx_decoder(decoder_name, dtype="float16")
    dec.reset_state()
    enh_key = normalize_enhancer_mode(getattr(enhancer, "mode", None) if enhancer is not None else enhance)
    enh = enhancer if enhancer is not None else create_mlx_enhancer(enh_key)

    t0 = time.perf_counter()
    if streaming and abs(contrast - 1.0) < 1e-4 and abs(warmth) < 1e-4:
        hdr = unpack_nmrl_header(data)
        frame_batches = []
        ttff_ms = None
        for _, z_chunk in iter_transformed_latent_chunks(
            data,
            slowmo_2x=(factor == 2),
            slowmo_factor=factor,
            interp_mode=norm_mode,
            contrast=contrast,
            warmth=warmth,
        ):
            rgb_chunk = dec.decode_chunk(z_chunk)
            if rgb_chunk.shape[0] > 0:
                if enh is not None:
                    rgb_chunk = enh.enhance_frames(rgb_chunk)
                if ttff_ms is None:
                    ttff_ms = (time.perf_counter() - t0) * 1000.0
                frame_batches.append(rgb_chunk)
        rgb = (
            np.concatenate(frame_batches, axis=0)
            if frame_batches
            else np.empty((0, hdr.rgb_height, hdr.rgb_width, 3), dtype=np.uint8)
        )
        elapsed_s = time.perf_counter() - t0
    else:
        motions: list[ChunkMotionField | None] | None = None
        if factor > 1 and norm_mode == "mc-slerp" and unpack_nmrl is _ORIG_UNPACK_NMRL:
            latents, hdr, _, motions = unpack_nmrl_with_motion(data)
        else:
            latents, hdr, _ = unpack_nmrl(data)
        if factor > 1:
            latents = interpolate_latents(latents, factor=factor, mode=norm_mode, motions=motions)
        latents = apply_latent_grade(latents, contrast=contrast, warmth=warmth)
        rgb = dec.decode_video(latents, as_uint8=True)
        if enh is not None and rgb.shape[0] > 0:
            rgb = enh.enhance_frames(rgb)
        elapsed_s = time.perf_counter() - t0
        ttff_ms = (elapsed_s / max(1, hdr.n_chunks)) * 1000.0

    # Trim any extra padded frames when uninterpolated
    if factor == 1 and rgb.shape[0] > hdr.n_rgb_frames:
        rgb = rgb[: hdr.n_rgb_frames]

    if out_mp4 is not None:
        save_video_mp4(rgb, out_mp4, fps=hdr.fps)

    metrics = {
        "decoder": getattr(dec, "decoder_name", decoder_name),
        "enhance": enh_key,
        "out_resolution": [int(rgb.shape[2]), int(rgb.shape[1])] if rgb.ndim == 4 else [0, 0],
        "frames_out": int(rgb.shape[0]),
        "decode_s": elapsed_s,
        "decode_fps": float(rgb.shape[0] / max(elapsed_s, 1e-6)),
        "ms_per_frame": float(elapsed_s * 1000.0 / max(1, rgb.shape[0])),
        "ttff_ms": float(ttff_ms or elapsed_s * 1000.0),
    }
    return rgb, hdr, metrics


def iter_decoded_rgb_chunks(
    nmrl_bytes: bytes,
    *,
    decoder: Any | None = None,
    decoder_name: str = DEFAULT_DECODER,
    slowmo_2x: bool = False,
    slowmo_factor: int | None = None,
    interp_mode: str = "mc-slerp",
    contrast: float = 1.0,
    warmth: float = 0.0,
    enhance: str = DEFAULT_ENHANCER,
    enhancer: Any | None = None,
) -> Iterator[tuple[int, np.ndarray, float]]:
    """Yield `(chunk_idx, rgb_u8_frames, chunk_decode_ms)` live for SSE/streaming player."""
    dec = decoder or create_mlx_decoder(decoder_name, dtype="float16")
    dec.reset_state()
    enh_key = normalize_enhancer_mode(getattr(enhancer, "mode", None) if enhancer is not None else enhance)
    enh = enhancer if enhancer is not None else create_mlx_enhancer(enh_key)
    for t, z_chunk in iter_transformed_latent_chunks(
        nmrl_bytes,
        slowmo_2x=slowmo_2x,
        slowmo_factor=slowmo_factor,
        interp_mode=interp_mode,
        contrast=contrast,
        warmth=warmth,
    ):
        tc0 = time.perf_counter()
        rgb_chunk = dec.decode_chunk(z_chunk)
        if enh is not None and rgb_chunk.shape[0] > 0:
            rgb_chunk = enh.enhance_frames(rgb_chunk)
        dt_ms = (time.perf_counter() - tc0) * 1000.0
        if rgb_chunk.shape[0] > 0:
            yield t, rgb_chunk, dt_ms


def sanity_check(
    nmrl_path: Path,
    *,
    decoder_name: str = DEFAULT_DECODER,
    out_mp4: Path | None = None,
    enhance: str = DEFAULT_ENHANCER,
) -> dict[str, Any]:
    """Measure wire audit, bitrate, TTFF, and M4 MLX playback FPS on a `.nmrl` stream."""
    data = Path(nmrl_path).read_bytes()
    hdr = unpack_nmrl_header(data)
    audit = audit_nmrl(data)
    dec = create_mlx_decoder(decoder_name, dtype="float16")
    # Warmup once so timing reflects steady-state Metal shader execution
    dec.decode_chunk(np.zeros((1, hdr.channels, hdr.lat_h, hdr.lat_w), dtype=np.float32))
    dec.reset_state()
    rgb, _, m = decode_nmrl(nmrl_path, streaming=True, decoder_name=decoder_name, decoder=dec)
    if out_mp4 is not None:
        mp4_rgb = rgb
        enh = create_mlx_enhancer(normalize_enhancer_mode(enhance))
        if enh is not None and mp4_rgb.shape[0] > 0:
            mp4_rgb = enh.enhance_frames(mp4_rgb)
        save_video_mp4(mp4_rgb, out_mp4, fps=hdr.fps)
    raw_rgb_b = hdr.n_rgb_frames * hdr.rgb_width * hdr.rgb_height * 3
    kbps = 8 * len(data) * hdr.fps / (1000.0 * max(1, hdr.n_rgb_frames))
    return {
        "file": str(nmrl_path),
        "codec_version": hdr.version,
        "prompt": hdr.prompt,
        "quality": hdr.quality,
        "bytes": len(data),
        "kbps": kbps,
        "compression_ratio": raw_rgb_b / len(data),
        "rgb_shape": [hdr.n_rgb_frames, hdr.rgb_height, hdr.rgb_width],
        "chunks": hdr.n_chunks,
        "fps": hdr.fps,
        "audit": audit,
        **m,
    }


def morph_nmrl_streams(
    nmrl_paths: list[str | Path],
    *,
    out_path: str | Path | None = None,
    transition_chunks: int = 3,
    quality: int | None = None,
    fps: int | None = None,
    codec_version: int = 2,
) -> tuple[np.ndarray, bytes, dict[str, Any]]:
    """Morph two or more ``.nmrl`` streams sequentially in latent space via SLERP."""
    if len(nmrl_paths) < 2:
        raise ValueError("morph_nmrl_streams requires at least two .nmrl inputs")

    unpacked: list[tuple[np.ndarray, NmrlHeader]] = []
    for p in nmrl_paths:
        lat, hdr, _ = unpack_nmrl(Path(p).read_bytes())
        unpacked.append((lat, hdr))

    base_hdr = unpacked[0][1]
    _, c, _, h, w = unpacked[0][0].shape
    acc = unpacked[0][0]
    prompts = [base_hdr.prompt or Path(nmrl_paths[0]).stem]

    for idx in range(1, len(unpacked)):
        lat_b, hdr_b = unpacked[idx]
        if lat_b.shape[1] != c or lat_b.shape[3] != h or lat_b.shape[4] != w:
            raise ValueError(
                f"Stream {nmrl_paths[idx]} shape [C={lat_b.shape[1]}, H={lat_b.shape[3]}, W={lat_b.shape[4]}] "
                f"does not match base [C={c}, H={h}, W={w}]"
            )
        k = min(max(0, int(transition_chunks)), acc.shape[2], lat_b.shape[2])
        if k > 0:
            blend = np.empty((1, c, k, h, w), dtype=np.float32)
            tail_a = acc[:, :, -k:]
            head_b = lat_b[:, :, :k]
            for i in range(k):
                alpha = float(i + 1) / float(k + 1)
                blend[:, :, i] = slerp_latent_pair(tail_a[:, :, i], head_b[:, :, i], alpha, channel_axis=1)
            acc = np.concatenate([acc[:, :, :-k], blend, lat_b[:, :, k:]], axis=2)
        else:
            acc = np.concatenate([acc, lat_b], axis=2)
        prompts.append(hdr_b.prompt or Path(nmrl_paths[idx]).stem)

    n_chunks = int(acc.shape[2])
    n_rgb_frames = 1 + 4 * max(0, n_chunks - 1)
    out_q = int(quality if quality is not None else base_hdr.quality)
    out_fps = int(fps if fps is not None else max(1, round(base_hdr.fps)))
    pkt = pack_nmrl(
        acc,
        rgb_size=(base_hdr.rgb_width, base_hdr.rgb_height),
        n_rgb_frames=n_rgb_frames,
        fps_num=out_fps,
        fps_den=1,
        quality=out_q,
        prompt=" -> ".join(prompts),
        metadata={
            "source": "nmrl_slerp_morph",
            "transition_chunks": int(transition_chunks),
            "inputs": [Path(p).name for p in nmrl_paths],
        },
        version=codec_version,
    )
    if out_path is not None:
        p_out = Path(out_path)
        p_out.parent.mkdir(parents=True, exist_ok=True)
        p_out.write_bytes(pkt)

    raw_rgb = n_rgb_frames * base_hdr.rgb_width * base_hdr.rgb_height * 3
    info = {
        "nmrl_path": str(out_path) if out_path is not None else "",
        "bytes": len(pkt),
        "kbps": 8 * len(pkt) * out_fps / (1000.0 * max(1, n_rgb_frames)),
        "compression_ratio": raw_rgb / len(pkt),
        "chunks": n_chunks,
        "n_rgb_frames": n_rgb_frames,
        "fps": out_fps,
        "quality": out_q,
        "inputs": [str(p) for p in nmrl_paths],
        "transition_chunks": int(transition_chunks),
    }
    return acc, pkt, info
