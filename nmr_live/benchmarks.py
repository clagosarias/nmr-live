"""Reproducible NMR2 vs. pixel-codec (`H.264`, `HEVC`, `SVT-AV1`) benchmarking for Studio UI & CLI."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from nmr_live.codec import pack_nmrl, unpack_nmrl, unpack_nmrl_header
from nmr_live.decoders_mlx import (
    DEFAULT_DECODER,
    _load_decoder_state,
    _save_decoder_state,
    create_mlx_decoder,
)
from nmr_live.enhancer_mlx import create_mlx_enhancer
from nmr_live.metrics import compute_latent_metrics, rgb_ssim, round_metrics
from nmr_live.runtime import sanity_check


def _atomic_write_text(path: Path, text: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(text)
            fh.flush()
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _decode_chunks_locked(
    chunks: Iterable[np.ndarray],
    *,
    dec: Any,
    enh: Any | None = None,
    mlx_lock: Any | None = None,
    n_rgb_frames: int | None = None,
    rgb_height: int = 0,
    rgb_width: int = 0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode latent chunks one at a time under `mlx_lock`, isolating causal decoder state."""
    lock = mlx_lock if mlx_lock is not None else contextlib.nullcontext()
    dec_state: Any = None
    frame_batches: list[np.ndarray] = []
    active_s = 0.0
    ttff_ms: float | None = None

    for z_chunk in chunks:
        with lock:
            _load_decoder_state(dec, dec_state)
            tc0 = time.perf_counter()
            rgb_chunk = dec.decode_chunk(z_chunk)
            dec_state = _save_decoder_state(dec)
            if enh is not None and rgb_chunk.shape[0] > 0:
                rgb_chunk = enh.enhance_frames(rgb_chunk)
            chunk_s = time.perf_counter() - tc0
        active_s += chunk_s
        if rgb_chunk.shape[0] > 0:
            if ttff_ms is None:
                ttff_ms = active_s * 1000.0
            frame_batches.append(rgb_chunk)

    rgb = (
        np.concatenate(frame_batches, axis=0)
        if frame_batches
        else np.empty((0, rgb_height, rgb_width, 3), dtype=np.uint8)
    )
    if n_rgb_frames is not None and rgb.shape[0] > n_rgb_frames:
        rgb = rgb[:n_rgb_frames]

    metrics = {
        "out_resolution": [int(rgb.shape[2]), int(rgb.shape[1])] if rgb.ndim == 4 else [0, 0],
        "frames_out": int(rgb.shape[0]),
        "decode_s": active_s,
        "decode_fps": float(rgb.shape[0] / max(active_s, 1e-6)),
        "ms_per_frame": float(active_s * 1000.0 / max(1, rgb.shape[0])),
        "ttff_ms": float(ttff_ms if ttff_ms is not None else active_s * 1000.0),
    }
    return rgb, metrics

_DEFAULT_SCHEMA_VERSION = 1
_DEFAULT_HARDWARE = "Apple Silicon M4 (MLX float16)"
_DEFAULT_NOTES: dict[str, str] = {
    "pixel_pipeline": "Standard AI video servers must run a full 3D VAE pixel decode (~124s CPU / ~1–4s GPU) + H.264/HEVC/AV1 pixel encode before sending bytes.",
    "nmr2_pipeline": "NMR2 skips server-side pixel decode completely, packs 16-channel latents directly (~26–60 ms/block), and keeps the stream natively editable/steerable on-device.",
}


def _evaluate_nmr2_tiers(
    latents: np.ndarray,
    hdr: Any,
    *,
    tiers: tuple[int, ...],
    pack_version: int,
    n_frames: int,
    raw_rgb_bytes: int,
    psnr_resolver: Callable[[str, np.ndarray, dict[str, Any]], Any],
) -> dict[str, dict[str, Any]]:
    """Evaluate NMR2 wire sizes, bitrates, compression ratios, and metrics across quality tiers."""
    fps = float(hdr.fps)
    results: dict[str, dict[str, Any]] = {}
    for q in tiers:
        if q > hdr.quality:
            continue
        t0 = time.perf_counter()
        pkt_q = pack_nmrl(
            latents,
            rgb_size=(hdr.rgb_width, hdr.rgb_height),
            n_rgb_frames=hdr.n_rgb_frames,
            fps_num=hdr.fps_num,
            fps_den=hdr.fps_den,
            quality=q,
            prompt=hdr.prompt,
            metadata=hdr.metadata,
            version=pack_version,
        )
        pack_ms = (time.perf_counter() - t0) * 1000.0
        q_bytes = len(pkt_q)
        lat_q, _, _ = unpack_nmrl(pkt_q)
        lat_metrics = round_metrics(compute_latent_metrics(latents, lat_q))
        q_kbps = 8.0 * q_bytes * fps / (1000.0 * max(1, n_frames))
        tk = f"Q{q}"
        results[tk] = {
            "quality": q,
            "bytes": q_bytes,
            "kbps": round(q_kbps, 1),
            "compression_ratio": round(raw_rgb_bytes / max(1, q_bytes), 1),
            "pack_ms": round(pack_ms, 1),
            "psnr_vs_native_db": psnr_resolver(tk, lat_q, lat_metrics),
            **lat_metrics,
        }
    return results


def _build_clip_metadata(
    path: Path,
    hdr: Any,
    *,
    n_frames: int,
    raw_rgb_bytes: int,
    nmr2_tiers: dict[str, dict[str, Any]],
    title: str | None = None,
) -> dict[str, Any]:
    """Build the shared 12-field clip metadata dictionary for `benchmarks.json`."""
    fps = float(hdr.fps)
    return {
        "name": path.name,
        "title": title if title is not None else path.stem.replace("_", " ").title(),
        "resolution": f"{hdr.rgb_width}x{hdr.rgb_height}",
        "width": int(hdr.rgb_width),
        "height": int(hdr.rgb_height),
        "frames": n_frames,
        "fps": round(fps, 2),
        "duration_s": round(n_frames / max(1e-6, fps), 2),
        "chunks": int(hdr.n_chunks),
        "native_quality": int(hdr.quality),
        "raw_rgb_bytes": raw_rgb_bytes,
        "nmr2_tiers": nmr2_tiers,
    }


def _build_benchmark_payload(
    clips: list[dict[str, Any]],
    *,
    existing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the top-level `benchmarks.json` payload, preserving overrides and copying default notes."""
    src = existing or {}
    if "notes" in src:
        notes = dict(src["notes"]) if isinstance(src["notes"], dict) else src["notes"]
    else:
        notes = dict(_DEFAULT_NOTES)
    return {
        "schema_version": src.get("schema_version", _DEFAULT_SCHEMA_VERSION),
        "hardware": src.get("hardware", _DEFAULT_HARDWARE),
        "decoder": src.get("decoder", DEFAULT_DECODER),
        "notes": notes,
        "clips": clips,
    }


def _psnr_u8(ref: np.ndarray, test: np.ndarray) -> float:
    n = min(ref.shape[0], test.shape[0])
    diff = ref[:n].astype(np.float64) - test[:n].astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10((255.0 * 255.0) / mse))


def _encode_decode_ffmpeg(
    rgb_u8: np.ndarray,
    *,
    fps: float,
    codec: str,
    crf: int,
    extra_args: list[str] | None = None,
    include_ssim: bool = False,
) -> dict[str, Any] | None:
    """Encode `[T, H, W, 3]` uint8 RGB via ffmpeg and measure wire bytes, speed, and PSNR (plus optional SSIM)."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    t, h, w, _ = rgb_u8.shape
    with tempfile.TemporaryDirectory(prefix="nmr_bench_") as tmpdir:
        out_path = Path(tmpdir) / ("out.mp4" if codec != "libsvtav1" else "out.ivf")
        cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            f"{fps:.4f}",
            "-i",
            "-",
            "-c:v",
            codec,
            "-crf",
            str(int(crf)),
            "-pix_fmt",
            "yuv420p",
            *(extra_args or []),
            str(out_path),
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, input=np.ascontiguousarray(rgb_u8).tobytes(), capture_output=True)
        enc_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0 or not out_path.is_file():
            return None
        wire_bytes = int(out_path.stat().st_size)
        kbps = 8.0 * wire_bytes * fps / (1000.0 * max(1, t))

        # Decode back to measure honest pixel decode latency + PSNR vs decoded source
        td0 = time.perf_counter()
        cap = cv2.VideoCapture(str(out_path))
        dec_frames: list[np.ndarray] = []
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            dec_frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        cap.release()
        dec_ms = (time.perf_counter() - td0) * 1000.0
        dec_u8 = np.stack(dec_frames, axis=0) if dec_frames else None
        psnr = _psnr_u8(rgb_u8, dec_u8) if dec_u8 is not None else 0.0
        result: dict[str, Any] = {
            "codec": codec,
            "crf": int(crf),
            "bytes": wire_bytes,
            "kbps": round(kbps, 1),
            "encode_ms": round(enc_ms, 1),
            "decode_ms": round(dec_ms, 1),
            "psnr_db": round(psnr, 2),
        }
        if include_ssim:
            ssim = rgb_ssim(rgb_u8, dec_u8) if dec_u8 is not None else 0.0
            result["ssim"] = round(ssim, 4)
        return result


def benchmark_stream_vs_pixel_codecs(
    nmrl_path: Path,
    *,
    decoder: Any | None = None,
    enhancer_fast: Any | None = None,
    decoder_name: str = DEFAULT_DECODER,
    include_pixel_codecs: bool = True,
    mlx_lock: Any | None = None,
) -> dict[str, Any]:
    """Measure real NMR2 tiers (`Q1`, `Q3`, `Q5`), MLX decode/enhance speeds, and H.264/HEVC/AV1 baselines."""
    lock = mlx_lock if mlx_lock is not None else contextlib.nullcontext()
    p = Path(nmrl_path)
    raw_bytes = p.read_bytes()
    hdr = unpack_nmrl_header(raw_bytes)
    latents, _, _ = unpack_nmrl(raw_bytes)

    if decoder is None:
        with lock:
            dec = create_mlx_decoder(decoder_name, dtype="float16")
    else:
        dec = decoder
    if enhancer_fast is None:
        with lock:
            enh = create_mlx_enhancer("fast")
    else:
        enh = enhancer_fast

    # Warmup once if needed, then measure steady-state 1x decode and 2x Fast CAS decode
    chk = sanity_check(p, decoder_name=decoder_name) if decoder is None else None
    rgb_1x, m1 = _decode_chunks_locked(
        (latents[0, :, ti] for ti in range(latents.shape[2])),
        dec=dec,
        enh=None,
        mlx_lock=lock,
        n_rgb_frames=hdr.n_rgb_frames,
        rgb_height=hdr.rgb_height,
        rgb_width=hdr.rgb_width,
    )
    if chk is not None:
        m1["ttff_ms"] = chk["ttff_ms"]
    _, m2 = _decode_chunks_locked(
        (latents[0, :, ti] for ti in range(latents.shape[2])),
        dec=dec,
        enh=enh,
        mlx_lock=lock,
        n_rgb_frames=hdr.n_rgb_frames,
        rgb_height=hdr.rgb_height,
        rgb_width=hdr.rgb_width,
    )

    n_frames = int(rgb_1x.shape[0])
    fps = float(hdr.fps)
    raw_rgb_bytes = int(n_frames * hdr.rgb_width * hdr.rgb_height * 3)

    # Measure NMR2 wire sizes, pack times, real decoded PSNR, and shared latent metrics across Q1, Q3, Q5
    def _mlx_psnr_resolver(_tier_key: str, lat_q: np.ndarray, _lat_metrics: dict[str, Any]) -> float:
        rgb_q, _ = _decode_chunks_locked(
            (lat_q[0, :, ti] for ti in range(lat_q.shape[2])),
            dec=dec,
            enh=None,
            mlx_lock=lock,
            n_rgb_frames=n_frames,
            rgb_height=hdr.rgb_height,
            rgb_width=hdr.rgb_width,
        )
        return round(_psnr_u8(rgb_1x, rgb_q), 2)

    tiers = _evaluate_nmr2_tiers(
        latents,
        hdr,
        tiers=(1, 3, 5),
        pack_version=hdr.version,
        n_frames=n_frames,
        raw_rgb_bytes=raw_rgb_bytes,
        psnr_resolver=_mlx_psnr_resolver,
    )

    pixel_baselines: dict[str, Any] = {}
    if include_pixel_codecs and rgb_1x.shape[0] > 0:
        for key, codec, crf, extra in (
            ("h264", "libx264", 28, ["-preset", "medium"]),
            ("hevc", "libx265", 28, ["-preset", "medium", "-x265-params", "log-level=error"]),
            ("av1", "libsvtav1", 36, ["-preset", "6"]),
        ):
            res = _encode_decode_ffmpeg(rgb_1x, fps=fps, codec=codec, crf=crf, extra_args=extra)
            if res is not None:
                pixel_baselines[key] = res

    return {
        **_build_clip_metadata(
            p,
            hdr,
            n_frames=n_frames,
            raw_rgb_bytes=raw_rgb_bytes,
            nmr2_tiers=tiers,
        ),
        "mlx_1x_fps": round(float(m1["decode_fps"]), 2),
        "mlx_1x_ttff_ms": round(float(m1["ttff_ms"]), 1),
        "mlx_2x_cas_fps": round(float(m2["decode_fps"]), 2),
        "mlx_2x_resolution": f"{m2['out_resolution'][0]}x{m2['out_resolution'][1]}",
        "pixel_baselines": pixel_baselines,
    }


def benchmark_directory(
    stream_dir: Path,
    *,
    out_json: Path | None = None,
    decoder: Any | None = None,
    enhancer_fast: Any | None = None,
    include_pixel_codecs: bool = True,
    mlx_lock: Any | None = None,
) -> dict[str, Any]:
    """Benchmark all `.nmrl` streams in `stream_dir` and optionally persist `benchmarks.json`."""
    lock = mlx_lock if mlx_lock is not None else contextlib.nullcontext()
    sdir = Path(stream_dir)
    if decoder is None:
        with lock:
            dec = create_mlx_decoder(DEFAULT_DECODER, dtype="float16")
    else:
        dec = decoder
    if enhancer_fast is None:
        with lock:
            enh = create_mlx_enhancer("fast")
    else:
        enh = enhancer_fast

    files = sorted(sdir.glob("*.nmrl"))
    # Warm up MLX Metal kernels once on first clip, releasing mlx_lock between chunks
    if files:
        warm_latents, warm_hdr, _ = unpack_nmrl(files[0].read_bytes())
        _decode_chunks_locked(
            (warm_latents[0, :, ti] for ti in range(warm_latents.shape[2])),
            dec=dec,
            enh=enh,
            mlx_lock=lock,
            n_rgb_frames=warm_hdr.n_rgb_frames,
            rgb_height=warm_hdr.rgb_height,
            rgb_width=warm_hdr.rgb_width,
        )

    clips: list[dict[str, Any]] = []
    for p in files:
        clips.append(
            benchmark_stream_vs_pixel_codecs(
                p,
                decoder=dec,
                enhancer_fast=enh,
                include_pixel_codecs=include_pixel_codecs,
                mlx_lock=lock,
            )
        )

    payload = _build_benchmark_payload(clips)
    if out_json is not None:
        _atomic_write_text(Path(out_json), json.dumps(payload, indent=2) + "\n")
    return payload


def refresh_benchmarks_cpu(
    stream_dir: Path,
    bench_json: Path | None = None,
    *,
    tiers: tuple[int, ...] = (1, 3, 5),
    write: bool = True,
) -> dict[str, Any]:
    """Refresh NMR2 tier wire sizes, bitrates, compression ratios, and shared latent metrics on CPU.

    Requires zero MLX or model weights and preserves existing ``schema_version``,
    ``hardware``, ``decoder``, ``notes``, ``mlx_*``, ``pixel_baselines``, and
    previously measured pixel-space ``psnr_vs_native_db`` values for Studio UI
    backward compatibility.
    """
    sdir = Path(stream_dir)
    target_json = Path(bench_json) if bench_json is not None else (sdir / "benchmarks.json")
    existing: dict[str, Any] = {}
    if target_json.is_file():
        existing = json.loads(target_json.read_text(encoding="utf-8"))

    existing_by_name = {c["name"]: dict(c) for c in existing.get("clips", []) if "name" in c}
    files = sorted(sdir.glob("*.nmrl"))
    if not files:
        raise FileNotFoundError(f"No .nmrl files found in {sdir}")

    refreshed_clips: list[dict[str, Any]] = []
    for p in files:
        raw_bytes = p.read_bytes()
        latents, hdr, _ = unpack_nmrl(raw_bytes)
        n_frames = int(hdr.n_rgb_frames)
        raw_rgb_bytes = int(n_frames * hdr.rgb_width * hdr.rgb_height * 3)

        prev_clip = existing_by_name.get(p.name, {})
        prev_tiers = prev_clip.get("nmr2_tiers", {})

        def _cpu_psnr_resolver(
            tier_key: str,
            _lat_q: np.ndarray,
            lat_metrics: dict[str, Any],
            _prev_tiers: dict[str, Any] = prev_tiers,
        ) -> Any:
            prev_t = _prev_tiers.get(tier_key, {})
            if "psnr_vs_native_db" in prev_t:
                return prev_t["psnr_vs_native_db"]
            return round(float(lat_metrics["weighted_latent_psnr_db"]), 2)

        new_tiers = _evaluate_nmr2_tiers(
            latents,
            hdr,
            tiers=tiers,
            pack_version=2,
            n_frames=n_frames,
            raw_rgb_bytes=raw_rgb_bytes,
            psnr_resolver=_cpu_psnr_resolver,
        )

        clip_entry = _build_clip_metadata(
            p,
            hdr,
            n_frames=n_frames,
            raw_rgb_bytes=raw_rgb_bytes,
            nmr2_tiers=new_tiers,
            title=prev_clip.get("title"),
        )
        for preserved_key in (
            "mlx_1x_fps",
            "mlx_1x_ttff_ms",
            "mlx_2x_cas_fps",
            "mlx_2x_resolution",
            "pixel_baselines",
        ):
            if preserved_key in prev_clip:
                clip_entry[preserved_key] = prev_clip[preserved_key]
        refreshed_clips.append(clip_entry)

    payload = _build_benchmark_payload(refreshed_clips, existing=existing)
    if write:
        target_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
