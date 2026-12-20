"""Benchmark NMR2 latent compression against standard video codecs (H.264, HEVC, SVT-AV1)."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from nmr_live.benchmarks import _encode_decode_ffmpeg, _psnr_u8
from nmr_live.codec import audit_nmrl, pack_nmrl, unpack_nmrl
from nmr_live.decoders_mlx import create_mlx_decoder
from nmr_live.metrics import rgb_ssim
from nmr_live.paths import DEFAULT_DEMOS_DIR


def _benchmark_ffmpeg_baselines(
    ref_u8: np.ndarray,
    *,
    fps: float,
    codec_name: str,
    codec: str,
    crfs: Sequence[int],
    extra_args: list[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for crf in crfs:
        res = _encode_decode_ffmpeg(
            ref_u8,
            fps=fps,
            codec=codec,
            crf=crf,
            extra_args=extra_args,
            include_ssim=True,
        )
        if res is None:
            continue
        rows.append(
            {
                "codec": codec_name,
                "crf": res["crf"],
                "bytes": res["bytes"],
                "kbps": res["kbps"],
                "enc_ms": res["encode_ms"],
                "dec_ms": res["decode_ms"],
                "psnr": res["psnr_db"],
                "ssim": res["ssim"],
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark NMR2 Q1-Q5 against H.264, HEVC, and SVT-AV1.")
    ap.add_argument("nmrl", type=Path, nargs="?", default=DEFAULT_DEMOS_DIR / "bioluminescent_waves.nmrl")
    ap.add_argument("--decoder", default="lighttae")
    args = ap.parse_args()

    raw_bytes = args.nmrl.read_bytes()
    latents, hdr, _ = unpack_nmrl(raw_bytes)
    dec = create_mlx_decoder(args.decoder, dtype="float16")
    dec.decode_chunk(np.zeros((1, hdr.channels, hdr.lat_h, hdr.lat_w), dtype=np.float32))
    dec.reset_state()

    ref_u8 = dec.decode_video(latents, as_uint8=True)[: hdr.n_rgb_frames]

    nmr2_rows = []
    for q in (1, 2, 3, 4, 5):
        t0 = time.perf_counter()
        pkt = pack_nmrl(
            latents,
            rgb_size=(hdr.rgb_width, hdr.rgb_height),
            n_rgb_frames=hdr.n_rgb_frames,
            fps_num=hdr.fps_num,
            fps_den=hdr.fps_den,
            quality=q,
            prompt=hdr.prompt,
            version=2,
        )
        pack_ms = (time.perf_counter() - t0) * 1000.0
        audit_nmrl(pkt)
        t1 = time.perf_counter()
        z_rec, _, _ = unpack_nmrl(pkt)
        unpack_ms = (time.perf_counter() - t1) * 1000.0
        t2 = time.perf_counter()
        rec_u8 = dec.decode_video(z_rec, as_uint8=True)[: hdr.n_rgb_frames]
        mlx_dec_ms = (time.perf_counter() - t2) * 1000.0
        kbps = 8 * len(pkt) * hdr.fps / (1000.0 * hdr.n_rgb_frames)
        nmr2_rows.append(
            {
                "codec": f"NMR2-Q{q}",
                "bytes": len(pkt),
                "kbps": round(kbps, 2),
                "pack_ms": round(pack_ms, 1),
                "unpack_ms": round(unpack_ms, 1),
                "mlx_dec_ms": round(mlx_dec_ms, 1),
                "psnr_vs_ref": round(_psnr_u8(ref_u8, rec_u8), 2),
                "ssim_vs_ref": round(rgb_ssim(ref_u8, rec_u8), 4),
            }
        )

    baselines = {
        "h264": _benchmark_ffmpeg_baselines(
            ref_u8,
            fps=hdr.fps,
            codec_name="H.264",
            codec="libx264",
            crfs=(28, 33, 38, 42),
            extra_args=["-preset", "medium"],
        ),
        "hevc": _benchmark_ffmpeg_baselines(
            ref_u8,
            fps=hdr.fps,
            codec_name="HEVC",
            codec="libx265",
            crfs=(28, 33, 38, 42),
            extra_args=["-preset", "medium", "-x265-params", "log-level=error"],
        ),
        "av1": _benchmark_ffmpeg_baselines(
            ref_u8,
            fps=hdr.fps,
            codec_name="SVT-AV1",
            codec="libsvtav1",
            crfs=(38, 44, 50, 56),
            extra_args=["-preset", "6"],
        ),
    }
    print(json.dumps({"stream": args.nmrl.name, "nmr2": nmr2_rows, **baselines}, indent=2))


if __name__ == "__main__":
    main()
