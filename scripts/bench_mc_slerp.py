"""Paper-grade M4 evaluation benchmark: LERP vs. SLERP vs. MC-SLERP across all 6 flagship demos.

Evaluates two complementary protocols at 0 extra wire bytes:
1. Held-out odd-chunk reconstruction:
   - Packs even chunks (0, 2, 4, ...) with NMR2 so real decoded quarter-pel 8x8/4x4 MVs exist.
   - Reconstructs held-out odd chunks (1, 3, 5, ...) via LERP, SLERP, and MC-SLERP.
   - Measures sensitivity-weighted Latent PSNR/SSIM/edge-grad PSNR, plus Apple Silicon MLX
     RGB PSNR / 11x11 Gaussian SSIM / Sobel Edge PSNR & retention (and optional LPIPS)
     on both LightTAE v2 (`lighttae`) and LightVAE-Pro (`lightvae_pro`).
2. Full 2x (and 4x) interpolation on the shipped flagship `.nmrl` files:
   - Uses each clip's embedded wire MVs directly (0 B wire overhead).
   - Measures compact client MV RAM footprint, C99 native ms/mid, WASM SIMD128 ms/mid,
     and full-2x LightTAE v2 temporal smoothness & Sobel sharpness retention.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from nmr_live.codec import pack_nmrl, unpack_nmrl, unpack_nmrl_with_motion
from nmr_live.decoders_mlx import create_mlx_decoder
from nmr_live.metrics import (
    edge_grad_psnr_db,
    rgb_ssim,
    weighted_latent_mse_psnr,
    weighted_latent_ssim,
)
from nmr_live.paths import DEFAULT_DEMOS_DIR, PKG_ROOT
from nmr_live.runtime import interpolate_latents

MODES: tuple[str, ...] = ("lerp", "slerp", "mc-slerp")
MODE_LABELS: dict[str, str] = {
    "lerp": "LERP",
    "slerp": "SLERP",
    "mc-slerp": "MC-SLERP",
}


def _try_create_lpips() -> Any | None:
    try:
        import lpips  # type: ignore[import-not-found]
        import torch

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        net = lpips.LPIPS(net="alex").to(device).eval()
        return (net, device, torch)
    except Exception:
        return None


def _compute_lpips(lpips_ctx: Any | None, ref_u8: np.ndarray, test_u8: np.ndarray) -> float | None:
    if lpips_ctx is None or ref_u8.shape[0] == 0:
        return None
    net, device, torch = lpips_ctx
    n = min(ref_u8.shape[0], test_u8.shape[0])
    vals: list[float] = []
    with torch.no_grad():
        for i in range(0, n, 8):
            r = torch.from_numpy(ref_u8[i : i + 8]).to(device=device, dtype=torch.float32)
            t = torch.from_numpy(test_u8[i : i + 8]).to(device=device, dtype=torch.float32)
            r = r.permute(0, 3, 1, 2) / 127.5 - 1.0
            t = t.permute(0, 3, 1, 2) / 127.5 - 1.0
            d = net(r, t).reshape(-1).detach().cpu().numpy()
            vals.extend(float(x) for x in d)
    return float(np.mean(vals)) if vals else None


def _rgb_psnr_u8(ref_u8: np.ndarray, test_u8: np.ndarray) -> float:
    mse = float(np.mean((ref_u8.astype(np.float64) - test_u8.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * math.log10((255.0 * 255.0) / mse))


def _sobel_metrics(ref_u8: np.ndarray, test_u8: np.ndarray) -> tuple[float, float]:
    """Return `(sobel_edge_psnr_db, sobel_energy_retention)` across `[T, H, W, 3]` RGB frames."""
    n = min(ref_u8.shape[0], test_u8.shape[0])
    if n == 0:
        return 99.0, 1.0
    sq_errs: list[float] = []
    e_ref = 0.0
    e_test = 0.0
    for i in range(n):
        gr = cv2.cvtColor(ref_u8[i], cv2.COLOR_RGB2GRAY).astype(np.float32)
        gt = cv2.cvtColor(test_u8[i], cv2.COLOR_RGB2GRAY).astype(np.float32)
        rx = cv2.Sobel(gr, cv2.CV_32F, 1, 0, ksize=3)
        ry = cv2.Sobel(gr, cv2.CV_32F, 0, 1, ksize=3)
        tx = cv2.Sobel(gt, cv2.CV_32F, 1, 0, ksize=3)
        ty = cv2.Sobel(gt, cv2.CV_32F, 0, 1, ksize=3)
        rmag = np.hypot(rx, ry)
        tmag = np.hypot(tx, ty)
        sq_errs.append(float(np.mean((rmag - tmag) ** 2)))
        e_ref += float(np.mean(rmag))
        e_test += float(np.mean(tmag))
    mse = float(np.mean(sq_errs))
    psnr = 99.0 if mse <= 1e-12 else float(10.0 * math.log10((255.0 * 255.0) / mse))
    return psnr, float(e_test / max(e_ref, 1e-6))


def _sobel_mean_energy(frames_u8: np.ndarray) -> float:
    if frames_u8.shape[0] == 0:
        return 0.0
    total = 0.0
    for i in range(frames_u8.shape[0]):
        g = cv2.cvtColor(frames_u8[i], cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        total += float(np.mean(np.hypot(gx, gy)))
    return total / float(frames_u8.shape[0])


def _temporal_step_stats(frames_u8: np.ndarray) -> dict[str, float]:
    """Measure frame-to-frame temporal smoothness (mean L1 step and step std across frames)."""
    if frames_u8.shape[0] < 2:
        return {"mean_l1": 0.0, "std_l1": 0.0}
    f = frames_u8.astype(np.float32)
    diffs = np.mean(np.abs(f[1:] - f[:-1]), axis=(1, 2, 3))
    return {"mean_l1": float(np.mean(diffs)), "std_l1": float(np.std(diffs))}


def _odd_chunk_frame_indices(n_chunks: int, total_rgb_frames: int) -> list[int]:
    idx: list[int] = []
    for t in range(1, n_chunks, 2):
        start = 4 * t - 3
        end = min(4 * t + 1, total_rgb_frames)
        idx.extend(range(start, end))
    return idx


def _measure_wasm_timings(demo_paths: list[Path], rounds: int = 5) -> dict[str, dict[str, float]]:
    """Measure warmed WASM SIMD128 LERP / SLERP / MC-SLERP latency (ms/mid) via Node."""
    node = shutil.which("node")
    wasm_js = PKG_ROOT / "web" / "build" / "nmr_wasm.js"
    if not node or not wasm_js.is_file():
        return {}
    js = r"""
import {readFileSync} from 'node:fs';
import init from './web/build/nmr_wasm.js';
import {decodeChunks, parseNmrl, mcSlerpInterpolate} from './web/src/nmr2_unpacker.js';

const wasm = await init();
const paths = JSON.parse(process.argv[1]);
const rounds = Number(process.argv[2]);
const out = {};
for (const p of paths) {
  const bytes = readFileSync(p);
  const header = parseNmrl(bytes);
  const motions = [];
  const chunks = [...decodeChunks(bytes, wasm, header, {onMotion: mv => motions.push(mv)})];
  const nMids = Math.max(1, chunks.length - 1);
  // Warmup
  for (const mode of ['lerp', 'slerp', 'mc-slerp']) {
    mcSlerpInterpolate(chunks, {factor: 2, mode, motions, latH: header.lat_h, latW: header.lat_w, wasm});
  }
  const timings = {};
  for (const mode of ['lerp', 'slerp', 'mc-slerp']) {
    const t0 = performance.now();
    for (let r = 0; r < rounds; r++) {
      mcSlerpInterpolate(chunks, {factor: 2, mode, motions, latH: header.lat_h, latW: header.lat_w, wasm});
    }
    timings[mode] = (performance.now() - t0) / (rounds * nMids);
  }
  const t4 = performance.now();
  for (let r = 0; r < rounds; r++) {
    mcSlerpInterpolate(chunks, {factor: 4, mode: 'mc-slerp', motions, latH: header.lat_h, latW: header.lat_w, wasm});
  }
  timings['mc-slerp-4x'] = (performance.now() - t4) / (rounds * nMids * 3);
  out[p.split('/').pop()] = timings;
}
console.log(JSON.stringify(out));
"""
    proc = subprocess.run(
        [node, "--input-type=module", "-e", js, json.dumps([str(p) for p in demo_paths]), str(rounds)],
        cwd=str(PKG_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def _decode_rgb_safe(dec: Any, latents: np.ndarray) -> np.ndarray:
    import mlx.core as mx

    dec.reset_state()
    batches: list[np.ndarray] = []
    t_len = int(latents.shape[2])
    for t in range(t_len):
        chunk_rgb = dec.decode_chunk(latents[:, :, t])
        if chunk_rgb.shape[0] > 0:
            batches.append(chunk_rgb)
    dec.reset_state()
    mx.clear_cache()
    if not batches:
        return np.empty((0, int(latents.shape[3]) * 8, int(latents.shape[4]) * 8, 3), dtype=np.uint8)
    return np.concatenate(batches, axis=0)


def run_benchmark(
    demos_dir: Path,
    *,
    decoder_names: list[str],
    timing_rounds: int = 5,
) -> dict[str, Any]:
    demo_paths = sorted(demos_dir.glob("*.nmrl"))
    if not demo_paths:
        raise FileNotFoundError(f"No .nmrl files found in {demos_dir}")

    lpips_ctx = _try_create_lpips()
    decoders: dict[str, Any] = {}
    for name in decoder_names:
        dec = create_mlx_decoder(name, dtype="float16")
        # Warmup Metal shaders once
        dec.decode_chunk(np.zeros((1, 16, 16, 16), dtype=np.float32))
        dec.reset_state()
        decoders[name] = dec

    wasm_timings = _measure_wasm_timings(demo_paths, rounds=timing_rounds)
    clips_out: list[dict[str, Any]] = []

    for idx_clip, path in enumerate(demo_paths, start=1):
        print(f"[bench_mc_slerp] ({idx_clip}/{len(demo_paths)}) {path.name}...", file=sys.stderr, flush=True)
        raw = path.read_bytes()
        z_full, hdr, _, motions_full = unpack_nmrl_with_motion(raw)
        n_chunks = int(z_full.shape[2])
        n_mids_full = max(1, n_chunks - 1)
        mv_bytes_full = sum(m.nbytes for m in motions_full if m is not None)
        latent_bytes_full = int(z_full.nbytes)

        # ---- Part A: Held-out odd-chunk reconstruction ----
        z_even = z_full[:, :, 0::2]
        z_odd_gt = z_full[:, :, 1::2]
        n_odd = int(z_odd_gt.shape[2])
        even_pkt = pack_nmrl(
            z_even,
            rgb_size=(hdr.rgb_width, hdr.rgb_height),
            n_rgb_frames=1 + 4 * max(0, int(z_even.shape[2]) - 1),
            fps_num=hdr.fps_num,
            fps_den=hdr.fps_den,
            quality=hdr.quality,
            prompt=hdr.prompt,
            version=2,
        )
        z_even_rec, _, _, motions_even = unpack_nmrl_with_motion(even_pkt)
        mv_bytes_even = sum(m.nbytes for m in motions_even if m is not None)

        heldout_streams: dict[str, np.ndarray] = {}
        heldout_latent: dict[str, dict[str, float]] = {}
        for mode in MODES:
            interp = interpolate_latents(z_even_rec, factor=2, mode=mode, motions=motions_even)
            # Align to original chunk count T (handles both odd and even T)
            aligned = interp[:, :, :n_chunks]
            heldout_streams[mode] = aligned
            pred_odd = aligned[:, :, 1::2]
            assert pred_odd.shape == z_odd_gt.shape
            _, lat_psnr = weighted_latent_mse_psnr(z_odd_gt, pred_odd)
            lat_ssim = weighted_latent_ssim(z_odd_gt, pred_odd)
            lat_edge = edge_grad_psnr_db(z_odd_gt, pred_odd)
            heldout_latent[mode] = {
                "psnr_db": round(lat_psnr, 3),
                "ssim": round(lat_ssim, 4),
                "edge_grad_psnr_db": round(lat_edge, 3),
            }

        heldout_rgb: dict[str, dict[str, dict[str, float | None]]] = {}
        odd_idx = _odd_chunk_frame_indices(n_chunks, 1 + 4 * max(0, n_chunks - 1))
        for dec_name, dec in decoders.items():
            rgb_gt = _decode_rgb_safe(dec, z_full)
            valid_idx = [i for i in odd_idx if i < rgb_gt.shape[0]]
            ref_odd = rgb_gt[valid_idx]
            per_mode: dict[str, dict[str, float | None]] = {}
            for mode in MODES:
                rgb_pred = _decode_rgb_safe(dec, heldout_streams[mode])
                test_odd = rgb_pred[valid_idx]
                rpsnr = _rgb_psnr_u8(ref_odd, test_odd)
                rssim = rgb_ssim(ref_odd, test_odd)
                sobel_psnr, sobel_ret = _sobel_metrics(ref_odd, test_odd)
                lpips_val = _compute_lpips(lpips_ctx, ref_odd, test_odd)
                per_mode[mode] = {
                    "psnr_db": round(rpsnr, 3),
                    "ssim": round(rssim, 4),
                    "sobel_psnr_db": round(sobel_psnr, 3),
                    "sobel_retention": round(sobel_ret, 4),
                    "lpips": round(lpips_val, 4) if lpips_val is not None else None,
                }
            heldout_rgb[dec_name] = per_mode

        # ---- Part B: Full 2x interpolation on original shipped .nmrl ----
        # Warmup C99 + measure C99 ms/mid
        c99_ms_per_mid: dict[str, float] = {}
        full_2x_latents: dict[str, np.ndarray] = {}
        for mode in MODES:
            full_2x_latents[mode] = interpolate_latents(z_full, factor=2, mode=mode, motions=motions_full)
            t0 = time.perf_counter()
            for _ in range(timing_rounds):
                interpolate_latents(z_full, factor=2, mode=mode, motions=motions_full)
            c99_ms_per_mid[mode] = round(((time.perf_counter() - t0) * 1000.0) / (timing_rounds * n_mids_full), 3)

        interpolate_latents(z_full, factor=4, mode="mc-slerp", motions=motions_full)
        t4 = time.perf_counter()
        for _ in range(timing_rounds):
            interpolate_latents(z_full, factor=4, mode="mc-slerp", motions=motions_full)
        c99_ms_per_mid["mc-slerp-4x"] = round(
            ((time.perf_counter() - t4) * 1000.0) / (timing_rounds * n_mids_full * 3), 3
        )

        full_2x_rgb: dict[str, dict[str, float]] = {}
        if "lighttae" in decoders:
            dec_lt = decoders["lighttae"]
            rgb_1x = _decode_rgb_safe(dec_lt, z_full)
            base_sobel = _sobel_mean_energy(rgb_1x)
            for mode in MODES:
                rgb_2x = _decode_rgb_safe(dec_lt, full_2x_latents[mode])
                t_stats = _temporal_step_stats(rgb_2x)
                s_energy = _sobel_mean_energy(rgb_2x)
                full_2x_rgb[mode] = {
                    "frames_2x": int(rgb_2x.shape[0]),
                    "sobel_vs_1x": round(s_energy / max(base_sobel, 1e-6), 4),
                    "temporal_l1_mean": round(t_stats["mean_l1"], 3),
                    "temporal_l1_std": round(t_stats["std_l1"], 3),
                }

        clip_wasm = wasm_timings.get(path.name, {})
        clips_out.append(
            {
                "name": path.name,
                "resolution": f"{hdr.rgb_width}x{hdr.rgb_height}",
                "lat_shape": [hdr.channels, n_chunks, hdr.lat_h, hdr.lat_w],
                "quality": hdr.quality,
                "flags": hdr.flags,
                "wire_overhead_bytes": 0,
                "mv_ram_bytes_full": mv_bytes_full,
                "mv_ram_bytes_per_p_chunk": round(mv_bytes_full / max(1, sum(m is not None for m in motions_full)), 1),
                "mv_ram_pct_of_latent": round(100.0 * mv_bytes_full / max(1, latent_bytes_full), 3),
                "mv_ram_bytes_even": mv_bytes_even,
                "heldout_odd_chunks": n_odd,
                "heldout_latent": heldout_latent,
                "heldout_rgb": heldout_rgb,
                "full_2x_lighttae": full_2x_rgb,
                "c99_ms_per_mid": c99_ms_per_mid,
                "wasm_ms_per_mid": {k: round(v, 3) for k, v in clip_wasm.items()},
            }
        )

    # Aggregate means across all 6 flagship clips
    def _mean(vals: list[float]) -> float:
        return float(np.mean(vals)) if vals else 0.0

    summary: dict[str, Any] = {
        "n_clips": len(clips_out),
        "decoders": decoder_names,
        "lpips_available": lpips_ctx is not None,
        "heldout_latent_mean": {},
        "heldout_rgb_mean": {},
        "c99_ms_per_mid_mean": {},
        "wasm_ms_per_mid_mean": {},
        "mv_ram_bytes_per_p_chunk_mean": round(_mean([c["mv_ram_bytes_per_p_chunk"] for c in clips_out]), 1),
        "mv_ram_pct_of_latent_mean": round(_mean([c["mv_ram_pct_of_latent"] for c in clips_out]), 3),
    }
    for mode in MODES:
        summary["heldout_latent_mean"][mode] = {
            "psnr_db": round(_mean([c["heldout_latent"][mode]["psnr_db"] for c in clips_out]), 3),
            "ssim": round(_mean([c["heldout_latent"][mode]["ssim"] for c in clips_out]), 4),
            "edge_grad_psnr_db": round(_mean([c["heldout_latent"][mode]["edge_grad_psnr_db"] for c in clips_out]), 3),
        }
        summary["c99_ms_per_mid_mean"][mode] = round(_mean([c["c99_ms_per_mid"][mode] for c in clips_out]), 3)
        if all(mode in c["wasm_ms_per_mid"] for c in clips_out):
            summary["wasm_ms_per_mid_mean"][mode] = round(_mean([c["wasm_ms_per_mid"][mode] for c in clips_out]), 3)

    summary["c99_ms_per_mid_mean"]["mc-slerp-4x"] = round(
        _mean([c["c99_ms_per_mid"]["mc-slerp-4x"] for c in clips_out]), 3
    )
    if all("mc-slerp-4x" in c["wasm_ms_per_mid"] for c in clips_out):
        summary["wasm_ms_per_mid_mean"]["mc-slerp-4x"] = round(
            _mean([c["wasm_ms_per_mid"]["mc-slerp-4x"] for c in clips_out]), 3
        )

    for dec_name in decoder_names:
        summary["heldout_rgb_mean"][dec_name] = {}
        for mode in MODES:
            lp_vals = [
                c["heldout_rgb"][dec_name][mode]["lpips"]
                for c in clips_out
                if c["heldout_rgb"][dec_name][mode]["lpips"] is not None
            ]
            summary["heldout_rgb_mean"][dec_name][mode] = {
                "psnr_db": round(_mean([c["heldout_rgb"][dec_name][mode]["psnr_db"] for c in clips_out]), 3),
                "ssim": round(_mean([c["heldout_rgb"][dec_name][mode]["ssim"] for c in clips_out]), 4),
                "sobel_psnr_db": round(_mean([c["heldout_rgb"][dec_name][mode]["sobel_psnr_db"] for c in clips_out]), 3),
                "sobel_retention": round(
                    _mean([c["heldout_rgb"][dec_name][mode]["sobel_retention"] for c in clips_out]), 4
                ),
                "lpips": round(_mean(lp_vals), 4) if lp_vals else None,
            }

    return {"summary": summary, "clips": clips_out}


def format_markdown_report(result: dict[str, Any]) -> str:
    s = result["summary"]
    clips = result["clips"]
    lines: list[str] = []
    lines.append("### MC-SLERP Ablation — Held-Out Odd-Chunk Reconstruction (6 Flagship Demos, 0 B Wire Overhead)")
    lines.append("")
    lines.append(
        "| Clip | Latent PSNR (LERP / SLERP / **MC-SLERP**) | Latent SSIM (L / S / **MC**) "
        "| LightTAE v2 RGB PSNR (L / S / **MC**) | LightVAE-Pro RGB PSNR (L / S / **MC**) | C99 / WASM ms/mid |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|")
    for c in clips:
        hl = c["heldout_latent"]
        lt = c["heldout_rgb"].get("lighttae")
        lv = c["heldout_rgb"].get("lightvae_pro")
        lt_str = (
            f"{lt['lerp']['psnr_db']:.2f} / {lt['slerp']['psnr_db']:.2f} / **{lt['mc-slerp']['psnr_db']:.2f}**"
            if lt
            else "—"
        )
        lv_str = (
            f"{lv['lerp']['psnr_db']:.2f} / {lv['slerp']['psnr_db']:.2f} / **{lv['mc-slerp']['psnr_db']:.2f}**"
            if lv
            else "—"
        )
        c99_ms = c["c99_ms_per_mid"]["mc-slerp"]
        wasm_ms = c["wasm_ms_per_mid"].get("mc-slerp")
        ms_str = f"{c99_ms:.2f} / {wasm_ms:.2f}" if wasm_ms is not None else f"{c99_ms:.2f} / —"
        lines.append(
            f"| `{c['name']}` "
            f"| {hl['lerp']['psnr_db']:.2f} / {hl['slerp']['psnr_db']:.2f} / **{hl['mc-slerp']['psnr_db']:.2f}** dB "
            f"| {hl['lerp']['ssim']:.4f} / {hl['slerp']['ssim']:.4f} / **{hl['mc-slerp']['ssim']:.4f}** "
            f"| {lt_str} | {lv_str} | {ms_str} |"
        )

    ml = s["heldout_latent_mean"]
    mlt = s["heldout_rgb_mean"].get("lighttae")
    mlv = s["heldout_rgb_mean"].get("lightvae_pro")
    mlt_str = (
        f"{mlt['lerp']['psnr_db']:.2f} / {mlt['slerp']['psnr_db']:.2f} / **{mlt['mc-slerp']['psnr_db']:.2f}**"
        if mlt
        else "—"
    )
    mlv_str = (
        f"{mlv['lerp']['psnr_db']:.2f} / {mlv['slerp']['psnr_db']:.2f} / **{mlv['mc-slerp']['psnr_db']:.2f}**"
        if mlv
        else "—"
    )
    mc99 = s["c99_ms_per_mid_mean"]["mc-slerp"]
    mwasm = s["wasm_ms_per_mid_mean"].get("mc-slerp")
    mms = f"{mc99:.2f} / {mwasm:.2f}" if mwasm is not None else f"{mc99:.2f} / —"
    lines.append(
        f"| **Mean (6 clips)** "
        f"| {ml['lerp']['psnr_db']:.2f} / {ml['slerp']['psnr_db']:.2f} / **{ml['mc-slerp']['psnr_db']:.2f}** dB "
        f"| {ml['lerp']['ssim']:.4f} / {ml['slerp']['ssim']:.4f} / **{ml['mc-slerp']['ssim']:.4f}** "
        f"| {mlt_str} | {mlv_str} | {mms} |"
    )
    lines.append("")
    lines.append("### Aggregate Metrics (Mean Across 6 Flagship Demos)")
    lines.append("")
    lines.append("| Method | Latent PSNR | Latent SSIM | LightTAE v2 PSNR / SSIM / Sobel | LightVAE-Pro PSNR / SSIM / Sobel | C99 ms/mid | WASM ms/mid |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for mode in MODES:
        lt_m = s["heldout_rgb_mean"].get("lighttae", {}).get(mode)
        lv_m = s["heldout_rgb_mean"].get("lightvae_pro", {}).get(mode)
        lt_cell = f"{lt_m['psnr_db']:.2f} dB / {lt_m['ssim']:.4f} / {lt_m['sobel_psnr_db']:.2f} dB" if lt_m else "—"
        lv_cell = f"{lv_m['psnr_db']:.2f} dB / {lv_m['ssim']:.4f} / {lv_m['sobel_psnr_db']:.2f} dB" if lv_m else "—"
        w_ms = s["wasm_ms_per_mid_mean"].get(mode)
        w_cell = f"{w_ms:.3f}" if w_ms is not None else "—"
        lines.append(
            f"| **{MODE_LABELS[mode]}** "
            f"| {ml[mode]['psnr_db']:.2f} dB | {ml[mode]['ssim']:.4f} "
            f"| {lt_cell} | {lv_cell} "
            f"| {s['c99_ms_per_mid_mean'][mode]:.3f} | {w_cell} |"
        )
    lines.append("")
    lines.append(
        f"- **Wire overhead:** `0 B` (reuses decoded P-chunk 8×8/4×4 MVs already in `.nmrl` v2).  "
    )
    lines.append(
        f"- **Client MV RAM footprint:** mean `{s['mv_ram_bytes_per_p_chunk_mean']:.1f} B/P-chunk` "
        f"(`{s['mv_ram_pct_of_latent_mean']:.3f}%` of cached latent float32 bytes)."
    )
    lines.append(
        f"- **4× MC-SLERP speed:** C99 `{s['c99_ms_per_mid_mean']['mc-slerp-4x']:.3f} ms/mid`, "
        + (
            f"WASM SIMD128 `{s['wasm_ms_per_mid_mean']['mc-slerp-4x']:.3f} ms/mid`."
            if "mc-slerp-4x" in s["wasm_ms_per_mid_mean"]
            else "WASM N/A."
        )
    )
    if not s["lpips_available"]:
        lines.append("- *Note:* `lpips` package not installed in local venv; LPIPS reported as `null` in JSON.")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark LERP vs SLERP vs MC-SLERP across flagship .nmrl demos.")
    ap.add_argument("--demos-dir", type=Path, default=DEFAULT_DEMOS_DIR)
    ap.add_argument("--decoders", default="lighttae,lightvae_pro", help="Comma-separated MLX decoders (or empty for latent-only)")
    ap.add_argument("--rounds", type=int, default=5, help="Timing iterations for C99/WASM latency")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional JSON output path")
    ap.add_argument("--json", action="store_true", help="Print JSON instead of Markdown report")
    args = ap.parse_args()

    dec_names = [d.strip() for d in args.decoders.split(",") if d.strip()]
    result = run_benchmark(args.demos_dir, decoder_names=dec_names, timing_rounds=args.rounds)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(format_markdown_report(result))


if __name__ == "__main__":
    main()
