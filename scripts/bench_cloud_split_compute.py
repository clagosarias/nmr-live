#!/usr/bin/env python3
"""Cloud Split-Compute Benchmark: Server VAE+H.264/NVENC vs. NMR2.5 Progressive Latent Streaming.

Measures the exact server-side post-DiT compute, VRAM overhead, and wire bitrate
saved by bypassing the server-side Wan 3D-VAE and pixel video encoder and instead
streaming NMR2.5 progressive KLT latent chunks (`Nmr2LivePacker(progressive=True)`).

Modes:
  - ``--mode dry-run`` (default when CUDA is unavailable; runs locally on M4/CPU):
      Replays real Wan 2.1 `.nmrl` latents, benchmarks real C99 NMR2.5 progressive
      packing vs. LightTAE v2 MLX decode (or synthetic RGB fallback) + `ffmpeg libx264`
      (`-preset ultrafast -tune zerolatency`) to verify every code path, ffmpeg call,
      JSON schema, and Markdown table formatter prior to running on a rented GPU.
  - ``--mode cuda`` (H100 / L40S / A100 cloud GPU):
      Loads real ``diffusers.AutoencoderKLWan`` (bf16 on CUDA) and measures true
      `torch.cuda.max_memory_allocated()` + CUDA Event latency per 3-latent block
      (`12` RGB frames), plus `h264_nvenc`/`av1_nvenc` (or `libx264` fallback) vs.
      zero-VRAM CPU `Nmr2LivePacker(progressive=True)`.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from nmr_live.codec import (
    Nmr2LivePacker,
    audit_nmrl_tiers,
    unpack_nmrl,
)

DEFAULT_CLIPS = [
    Path("assets/demos/alpine_lake.nmrl"),
    Path("assets/demos/cafe_conversation.nmrl"),
    Path("assets/demos/golden_retriever_meadow.nmrl"),
]


def _ffmpeg_encoders() -> set[str]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return set()
    try:
        proc = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        out = proc.stdout or ""
    except Exception:
        return set()
    found: set[str] = set()
    for name in ("h264_nvenc", "av1_nvenc", "libx264", "libx265", "libvpx-vp9"):
        if name in out:
            found.add(name)
    return found


def _benchmark_ffmpeg_encode(
    rgb_frames: np.ndarray,
    *,
    fps: float,
    codec: str,
    target_kbps: int,
) -> dict[str, Any]:
    """Encode RGB uint8 frames `[N, H, W, 3]` with ffmpeg and report ms/frame, total bytes, and kbps."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return {"available": False, "codec": codec, "error": "ffmpeg not found"}
    n_frames, h, w, _ = rgb_frames.shape
    raw_bytes = np.ascontiguousarray(rgb_frames, dtype=np.uint8).tobytes()
    with tempfile.TemporaryDirectory(prefix="nmr_cloud_bench_") as tmp:
        out_path = Path(tmp) / ("out.ivf" if "av1" in codec else "out.h264")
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
            f"{fps:.3f}",
            "-i",
            "pipe:0",
            "-c:v",
            codec,
            "-b:v",
            f"{target_kbps}k",
            "-maxrate",
            f"{int(target_kbps * 1.25)}k",
            "-bufsize",
            f"{target_kbps}k",
            "-g",
            str(max(1, int(round(fps * 2)))),
        ]
        if codec == "libx264":
            cmd += ["-preset", "ultrafast", "-tune", "zerolatency", "-pix_fmt", "yuv420p", "-f", "h264"]
        elif codec == "h264_nvenc":
            cmd += ["-preset", "p1", "-tune", "ull", "-pix_fmt", "yuv420p", "-f", "h264"]
        elif codec == "av1_nvenc":
            cmd += ["-preset", "p1", "-tune", "ull", "-pix_fmt", "yuv420p", "-f", "ivf"]
        else:
            cmd += ["-pix_fmt", "yuv420p"]
        cmd.append(str(out_path))

        t0 = time.perf_counter()
        proc = subprocess.run(cmd, input=raw_bytes, capture_output=True, timeout=60, check=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0 or not out_path.is_file():
            err = (proc.stderr or b"").decode("utf-8", errors="replace").strip().splitlines()
            return {
                "available": False,
                "codec": codec,
                "error": err[-1] if err else f"ffmpeg exited {proc.returncode}",
            }
        wire_bytes = out_path.stat().st_size
        kbps = 8.0 * wire_bytes * fps / (1000.0 * max(1, n_frames))
        return {
            "available": True,
            "codec": codec,
            "target_kbps": target_kbps,
            "wire_bytes": wire_bytes,
            "kbps": round(kbps, 2),
            "total_encode_ms": round(elapsed_ms, 2),
            "ms_per_frame": round(elapsed_ms / max(1, n_frames), 3),
            "ms_per_block_12f": round((elapsed_ms / max(1, n_frames)) * 12.0, 2),
        }


def _benchmark_nmr_pack_blocks(
    latents: np.ndarray,
    *,
    rgb_size: tuple[int, int],
    fps: int,
    quality: int,
    block_chunks: int = 3,
    progressive: bool = True,
) -> dict[str, Any]:
    """Benchmark incremental `Nmr2LivePacker` across 3-chunk blocks on CPU."""
    packer = Nmr2LivePacker(
        rgb_size=rgb_size,
        fps_num=fps,
        fps_den=1,
        quality=quality,
        progressive=progressive,
    )
    n_chunks = int(latents.shape[2])
    block_ms: list[float] = []
    for start in range(0, n_chunks, block_chunks):
        end = min(n_chunks, start + block_chunks)
        z_blk = latents[:, :, start:end, :, :]
        t0 = time.perf_counter()
        packer.push_block(z_blk)
        block_ms.append((time.perf_counter() - t0) * 1000.0)

    nmrl_bytes = packer.finalize_nmrl()
    tier_audit = audit_nmrl_tiers(nmrl_bytes)
    n_rgb = packer.n_rgb_frames
    t0_cum = len(nmrl_bytes) - tier_audit["tier1_mid"] - tier_audit["tier2_detail"]
    t1_cum = len(nmrl_bytes) - tier_audit["tier2_detail"]
    full_kbps = 8.0 * len(nmrl_bytes) * fps / (1000.0 * max(1, n_rgb))
    t0_kbps = 8.0 * t0_cum * fps / (1000.0 * max(1, n_rgb))
    t1_kbps = 8.0 * t1_cum * fps / (1000.0 * max(1, n_rgb))
    return {
        "quality": quality,
        "progressive": progressive,
        "n_chunks": n_chunks,
        "n_blocks": len(block_ms),
        "n_rgb_frames": n_rgb,
        "wire_bytes": len(nmrl_bytes),
        "kbps_full": round(full_kbps, 2),
        "kbps_tier0_base": round(t0_kbps, 2),
        "kbps_tier1_mid": round(t1_kbps, 2),
        "tier_bytes": {
            "tier0_base": tier_audit["tier0_base"],
            "tier1_mid": tier_audit["tier1_mid"],
            "tier2_detail": tier_audit["tier2_detail"],
            "motion_and_headers": tier_audit["motion_and_headers"],
        },
        "pack_ms_mean_block": round(statistics.mean(block_ms), 2),
        "pack_ms_p95_block": round(sorted(block_ms)[int(0.95 * (len(block_ms) - 1))], 2),
        "pack_ms_total": round(sum(block_ms), 2),
        "server_gpu_vram_mb": 0.0,
    }


def _decode_rgb_dry_run(latents: np.ndarray, *, use_mlx: bool = True) -> tuple[np.ndarray, float, str]:
    """Decode latents to RGB uint8 locally (LightTAE v2 MLX if available, else deterministic RGB projection)."""
    if use_mlx:
        try:
            from nmr_live.decoders_mlx import create_mlx_decoder

            dec = create_mlx_decoder("lighttae")
            # Warmup 1 chunk
            _ = dec.decode_video(latents[:, :, :1, :, :], as_uint8=True)
            t0 = time.perf_counter()
            rgb = dec.decode_video(latents, as_uint8=True)
            ms = (time.perf_counter() - t0) * 1000.0
            return rgb, ms, "mlx_lighttae_v2_local"
        except Exception:
            pass
    # Fallback deterministic CPU projection (for headless CI without MLX weights)
    t0 = time.perf_counter()
    _, c, t, lh, lw = latents.shape
    h, w = lh * 8, lw * 8
    n_rgb = 1 + max(0, (t - 1) * 4)
    z0 = latents[0]  # [C, T, lh, lw]
    frames = np.empty((n_rgb, h, w, 3), dtype=np.uint8)
    for fi in range(n_rgb):
        ci = min(t - 1, (fi + 3) // 4)
        rgb_small = np.stack([z0[0, ci], z0[1, ci], z0[2, ci]], axis=-1)
        rgb_u8 = np.clip((rgb_small * 45.0 + 128.0), 0, 255).astype(np.uint8)
        frames[fi] = np.repeat(np.repeat(rgb_u8, 8, axis=0), 8, axis=1)
    ms = (time.perf_counter() - t0) * 1000.0
    return frames, ms, "cpu_synthetic_rgb_fallback"


def _run_dry_run(
    clips: list[Path],
    *,
    quality: int,
    block_chunks: int,
    use_mlx: bool,
    webrtc_kbps: int,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    avail_enc = _ffmpeg_encoders()
    px_codec = "libx264" if "libx264" in avail_enc else next(iter(sorted(avail_enc)), "libx264")

    for clip in clips:
        if not clip.is_file():
            continue
        latents, hdr, *_ = unpack_nmrl(clip.read_bytes())
        fps = max(1, int(round(hdr.fps)))
        nmr = _benchmark_nmr_pack_blocks(
            latents,
            rgb_size=(hdr.rgb_width, hdr.rgb_height),
            fps=fps,
            quality=quality,
            block_chunks=block_chunks,
            progressive=True,
        )
        rgb, dec_ms, dec_backend = _decode_rgb_dry_run(latents, use_mlx=use_mlx)
        n_blocks = max(1, nmr["n_blocks"])
        dec_ms_per_block = dec_ms / n_blocks

        h264_webrtc = _benchmark_ffmpeg_encode(rgb, fps=float(fps), codec=px_codec, target_kbps=webrtc_kbps)
        h264_matched = _benchmark_ffmpeg_encode(
            rgb,
            fps=float(fps),
            codec=px_codec,
            target_kbps=max(100, int(round(nmr["kbps_full"]))),
        )
        pixel_post_dit_ms_block = dec_ms_per_block + float(h264_webrtc.get("ms_per_block_12f", 0.0))
        speedup = pixel_post_dit_ms_block / max(1e-3, nmr["pack_ms_mean_block"])
        results.append(
            {
                "clip": clip.name,
                "resolution": f"{hdr.rgb_width}x{hdr.rgb_height}",
                "fps": fps,
                "nmr25": nmr,
                "pixel_baseline": {
                    "decoder_backend": dec_backend,
                    "vae_decode_ms_total": round(dec_ms, 2),
                    "vae_decode_ms_per_block": round(dec_ms_per_block, 2),
                    "h264_webrtc": h264_webrtc,
                    "h264_matched_bitrate": h264_matched,
                    "post_dit_ms_per_block": round(pixel_post_dit_ms_block, 2),
                },
                "post_dit_latency_speedup": round(speedup, 2),
                "bitrate_reduction_vs_webrtc_x": round(
                    float(h264_webrtc.get("kbps", webrtc_kbps)) / max(1e-3, nmr["kbps_full"]), 2
                ),
            }
        )

    return {
        "mode": "dry-run",
        "note": (
            "Local verification run (non-CUDA). For paper Table 5 H100/L40S VRAM & Wan 3D-VAE numbers, "
            "run this exact script with --mode cuda on an NVIDIA GPU host."
        ),
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "ffmpeg_encoders": sorted(avail_enc),
        },
        "clips": results,
    }


def _run_cuda_benchmark(
    *,
    width: int,
    height: int,
    fps: int,
    blocks: int,
    block_chunks: int,
    quality: int,
    webrtc_kbps: int,
    vae_repo: str,
) -> dict[str, Any]:
    """Run true CUDA AutoencoderKLWan + NVENC/libx264 vs. NMR2.5 CPU pack benchmark."""
    import torch
    from diffusers import AutoencoderKLWan

    if not torch.cuda.is_available():
        raise RuntimeError("--mode cuda requested but torch.cuda.is_available() is False")

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)

    lat_h, lat_w = height // 8, width // 8
    total_chunks = blocks * block_chunks
    rng = np.random.default_rng(42)
    z_np = rng.standard_normal((1, 16, total_chunks, lat_h, lat_w)).astype(np.float32) * 0.85

    # 1. NMR2.5 Split-Compute: zero server GPU VRAM, CPU pack only
    nmr_stats = _benchmark_nmr_pack_blocks(
        z_np,
        rgb_size=(width, height),
        fps=fps,
        quality=quality,
        block_chunks=block_chunks,
        progressive=True,
    )

    # Also measure D2H tensor transfer + pack time when latents start on CUDA bf16
    z_cuda_full = torch.from_numpy(z_np).to(device=device, dtype=torch.bfloat16)
    d2h_pack_ms: list[float] = []
    packer_live = Nmr2LivePacker(rgb_size=(width, height), fps_num=fps, fps_den=1, quality=quality, progressive=True)
    for b in range(blocks):
        blk_gpu = z_cuda_full[:, :, b * block_chunks : (b + 1) * block_chunks, :, :]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        blk_cpu = blk_gpu.detach().cpu().float().numpy()
        packer_live.push_block(blk_cpu)
        d2h_pack_ms.append((time.perf_counter() - t0) * 1000.0)
    nmr_stats["d2h_plus_pack_ms_mean_block"] = round(statistics.mean(d2h_pack_ms), 2)
    del z_cuda_full
    torch.cuda.empty_cache()

    # 2. Server-side Wan 3D-VAE CUDA decode benchmark
    torch.cuda.reset_peak_memory_stats(device)
    base_mem_mb = torch.cuda.memory_allocated(device) / (1024**2)
    vae = AutoencoderKLWan.from_pretrained(vae_repo, subfolder="vae", torch_dtype=torch.bfloat16).to(device)
    vae.eval()
    vae_weights_mb = torch.cuda.memory_allocated(device) / (1024**2) - base_mem_mb

    vae_block_ms: list[float] = []
    decoded_blocks: list[np.ndarray] = []
    with torch.no_grad():
        # Warmup
        warm = torch.from_numpy(z_np[:, :, :block_chunks]).to(device=device, dtype=torch.bfloat16)
        _ = vae.decode(warm).sample
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

        for b in range(blocks):
            blk = torch.from_numpy(z_np[:, :, b * block_chunks : (b + 1) * block_chunks]).to(
                device=device, dtype=torch.bfloat16
            )
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            rgb_t = vae.decode(blk).sample
            ev1.record()
            torch.cuda.synchronize()
            vae_block_ms.append(float(ev0.elapsed_time(ev1)))
            rgb_u8 = ((rgb_t[0].float().clamp(-1, 1) + 1.0) * 127.5).permute(1, 2, 3, 0).cpu().numpy().astype(np.uint8)
            decoded_blocks.append(rgb_u8)

    peak_vae_vram_mb = torch.cuda.max_memory_allocated(device) / (1024**2) - base_mem_mb
    rgb_all = np.concatenate(decoded_blocks, axis=0)

    avail_enc = _ffmpeg_encoders()
    px_codec = "h264_nvenc" if "h264_nvenc" in avail_enc else "libx264"
    enc_webrtc = _benchmark_ffmpeg_encode(rgb_all, fps=float(fps), codec=px_codec, target_kbps=webrtc_kbps)
    enc_matched = _benchmark_ffmpeg_encode(
        rgb_all, fps=float(fps), codec=px_codec, target_kbps=max(100, int(round(nmr_stats["kbps_full"])))
    )

    vae_mean_ms = statistics.mean(vae_block_ms)
    total_pixel_post_dit_ms = vae_mean_ms + float(enc_webrtc.get("ms_per_block_12f", 0.0))

    return {
        "mode": "cuda",
        "host": {
            "platform": platform.platform(),
            "gpu_name": gpu_name,
            "gpu_vram_gb": gpu_vram_gb,
            "torch": torch.__version__,
            "vae_repo": vae_repo,
            "ffmpeg_encoders": sorted(avail_enc),
        },
        "config": {
            "resolution": f"{width}x{height}",
            "fps": fps,
            "blocks": blocks,
            "block_chunks": block_chunks,
            "quality": quality,
        },
        "nmr25": nmr_stats,
        "pixel_baseline": {
            "vae_weights_vram_mb": round(vae_weights_mb, 1),
            "vae_peak_vram_mb": round(peak_vae_vram_mb, 1),
            "vae_decode_ms_mean_block": round(vae_mean_ms, 2),
            "pixel_webrtc": enc_webrtc,
            "pixel_matched_bitrate": enc_matched,
            "post_dit_ms_per_block": round(total_pixel_post_dit_ms, 2),
        },
        "vram_saved_mb": round(peak_vae_vram_mb, 1),
        "post_dit_latency_speedup": round(total_pixel_post_dit_ms / max(1e-3, nmr_stats["d2h_plus_pack_ms_mean_block"]), 2),
        "bitrate_reduction_vs_webrtc_x": round(
            float(enc_webrtc.get("kbps", webrtc_kbps)) / max(1e-3, nmr_stats["kbps_full"]), 2
        ),
    }


def _print_markdown_summary(report: dict[str, Any]) -> None:
    if report["mode"] == "dry-run":
        print("\n### Cloud Split-Compute Dry-Run Summary (Local Verification)\n")
        print(
            "| Clip | Res | NMR2.5 Pack (ms/blk) | Local VAE+H.264 (ms/blk) | Speedup | "
            "NMR2.5 Full / T0 (kbps) | H.264 Live (kbps) | Bitrate Saving |"
        )
        print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for c in report["clips"]:
            nmr = c["nmr25"]
            px = c["pixel_baseline"]
            h264_kbps = px["h264_webrtc"].get("kbps", "-")
            print(
                f"| `{c['clip']}` | {c['resolution']} | {nmr['pack_ms_mean_block']:.1f} ms | "
                f"{px['post_dit_ms_per_block']:.1f} ms | **{c['post_dit_latency_speedup']:.1f}×** | "
                f"{nmr['kbps_full']:.0f} / {nmr['kbps_tier0_base']:.0f} | {h264_kbps} | "
                f"**{c['bitrate_reduction_vs_webrtc_x']:.1f}×** |"
            )
    else:
        nmr = report["nmr25"]
        px = report["pixel_baseline"]
        print(f"\n### Cloud Split-Compute CUDA Summary ({report['host']['gpu_name']})\n")
        print(
            f"- **Server VAE Peak VRAM Saved:** {report['vram_saved_mb']:.1f} MB "
            f"(weights={px['vae_weights_vram_mb']:.1f} MB)\n"
            f"- **Post-DiT Latency / Block (12 frames):** "
            f"NMR2.5 D2H+Pack `{nmr['d2h_plus_pack_ms_mean_block']:.1f} ms` vs. "
            f"VAE+Pixel `{px['post_dit_ms_per_block']:.1f} ms` "
            f"(**{report['post_dit_latency_speedup']:.1f}× faster**)\n"
            f"- **Wire Bitrate:** NMR2.5 Full `{nmr['kbps_full']:.0f} kbps` "
            f"(Base T0 `{nmr['kbps_tier0_base']:.0f} kbps`) vs. "
            f"Pixel `{px['pixel_webrtc'].get('kbps')} kbps` "
            f"(**{report['bitrate_reduction_vs_webrtc_x']:.1f}× lower**)"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Benchmark Cloud Split-Compute (NMR2.5 vs Server VAE + H.264/NVENC)")
    parser.add_argument("--mode", choices=["auto", "dry-run", "cuda"], default="auto")
    parser.add_argument("--clips", type=Path, nargs="*", default=None, help="Input .nmrl clips for dry-run mode")
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--block-chunks", type=int, default=3)
    parser.add_argument("--quality", type=int, default=3, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--webrtc-kbps", type=int, default=2000, help="Target live WebRTC/H.264 bitrate (kbps)")
    parser.add_argument("--vae-repo", default="Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
    parser.add_argument("--no-mlx", action="store_true", help="Skip MLX LightTAE decode in dry-run mode")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)

    mode = args.mode
    if mode == "auto":
        try:
            import torch

            mode = "cuda" if torch.cuda.is_available() else "dry-run"
        except ImportError:
            mode = "dry-run"

    if mode == "cuda":
        report = _run_cuda_benchmark(
            width=args.width,
            height=args.height,
            fps=args.fps,
            blocks=args.blocks,
            block_chunks=args.block_chunks,
            quality=args.quality,
            webrtc_kbps=args.webrtc_kbps,
            vae_repo=args.vae_repo,
        )
    else:
        clips = args.clips if args.clips else [p for p in DEFAULT_CLIPS if p.is_file()]
        if not clips:
            raise SystemExit("No .nmrl clips found for dry-run; pass --clips <path.nmrl>")
        report = _run_dry_run(
            clips,
            quality=args.quality,
            block_chunks=args.block_chunks,
            use_mlx=not args.no_mlx,
            webrtc_kbps=args.webrtc_kbps,
        )

    _print_markdown_summary(report)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON report to {args.out_json}")


if __name__ == "__main__":
    main()
