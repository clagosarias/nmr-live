#!/usr/bin/env python3
"""Reproducible Channel-Block Skip (NMR2_FLAG_CHANNEL_SKIP = 0x40) ablation benchmark (Phase 2.1).

Compares `channel_skip=False` (NMR2 baseline) vs `channel_skip=True` (RDOQ Channel-AC /
Whole-Channel Skip + rANS v3 cross-channel CBF context + upper-KLT block skip mask)
across all 6 flagship demos at Q1, Q3, and Q5, plus a semi-static 75%-background scene.

Usage:
    .venv/bin/python scripts/bench_channel_skip.py [--tiers 1,3,5] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from nmr_live._codec_wire import NMR2_FLAG_CHANNEL_SKIP, _chunk_uses_v3_channel_skip
from nmr_live.codec import _V2_KEY_P_INTERVAL, _V2_REFRESH_TAGS, audit_nmrl, pack_nmrl, unpack_nmrl
from nmr_live.metrics import compute_bd_metrics, compute_latent_metrics
from nmr_live.paths import DEFAULT_DEMOS_DIR


def _eval_clip(
    name: str,
    lat_ref: np.ndarray,
    *,
    rgb_size: tuple[int, int],
    n_rgb_frames: int,
    fps_num: int,
    fps_den: int,
    prompt: str,
    tiers: tuple[int, ...],
) -> dict[str, Any]:
    fps = fps_num / max(1, fps_den)
    row_tiers: dict[str, Any] = {}
    r_base, p_base, r_skip, p_skip = [], [], [], []

    for q in tiers:
        per_mode: dict[str, Any] = {}
        for mode_name, use_skip in (("base", False), ("skip", True)):
            t0 = time.perf_counter()
            pkt = pack_nmrl(
                lat_ref,
                rgb_size=rgb_size,
                n_rgb_frames=n_rgb_frames,
                fps_num=fps_num,
                fps_den=fps_den,
                quality=q,
                prompt=prompt,
                version=2,
                channel_skip=use_skip,
            )
            pack_ms = (time.perf_counter() - t0) * 1000.0
            audit = audit_nmrl(pkt)
            assert sum(audit.values()) == len(pkt)

            t1 = time.perf_counter()
            lat_rec, hdr_rec, _ = unpack_nmrl(pkt)
            unpack_ms = (time.perf_counter() - t1) * 1000.0

            refresh_indices = [
                ti
                for ti, off in enumerate(hdr_rec.chunk_offsets)
                if off < len(pkt) and pkt[off] in _V2_REFRESH_TAGS
            ]
            metrics = compute_latent_metrics(
                lat_ref,
                lat_rec,
                key_p_interval=_V2_KEY_P_INTERVAL,
                refresh_indices=refresh_indices,
            )
            p_total = sum(1 for off in hdr_rec.chunk_offsets if pkt[off] & 1)
            p_v3_skip = sum(
                1
                for off, ln in zip(hdr_rec.chunk_offsets, hdr_rec.chunk_lengths)
                if (pkt[off] & 1) and _chunk_uses_v3_channel_skip(pkt[off : off + ln], hdr_rec.channels)
            )
            kbps = 8.0 * len(pkt) * fps / (1000.0 * max(1, n_rgb_frames))
            per_mode[mode_name] = {
                "bytes": len(pkt),
                "kbps": round(kbps, 3),
                "psnr_db": round(float(metrics["weighted_latent_psnr_db"]), 4),
                "ssim": round(float(metrics["weighted_latent_ssim"]), 5),
                "pack_ms": round(pack_ms, 2),
                "unpack_ms": round(unpack_ms, 2),
                "flag_0x40": bool(hdr_rec.flags & NMR2_FLAG_CHANNEL_SKIP),
                "p_v3_skip": p_v3_skip,
                "p_total": p_total,
            }

        b = per_mode["base"]
        s = per_mode["skip"]
        r_base.append(b["kbps"])
        p_base.append(b["psnr_db"])
        r_skip.append(s["kbps"])
        p_skip.append(s["psnr_db"])
        delta_kbps_pct = 100.0 * (s["kbps"] - b["kbps"]) / max(1e-9, b["kbps"])
        delta_psnr_db = s["psnr_db"] - b["psnr_db"]
        row_tiers[f"Q{q}"] = {
            "base": b,
            "skip": s,
            "delta_kbps_pct": round(delta_kbps_pct, 3),
            "delta_psnr_db": round(delta_psnr_db, 4),
        }

    bd = compute_bd_metrics(r_base, p_base, r_skip, p_skip)
    bd_rate = float(bd["bd_rate_pct"]) if bd.get("bd_rate_pct") is not None else 0.0
    bd_psnr = float(bd["bd_psnr_db"]) if bd.get("bd_psnr_db") is not None else 0.0
    return {
        "name": name,
        "chunks": int(lat_ref.shape[2]),
        "bd_rate_pct": round(bd_rate, 4),
        "bd_psnr_db": round(bd_psnr, 4),
        "tiers": row_tiers,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark NMR2 Channel-Block Skip ablation.")
    parser.add_argument("--demos-dir", type=Path, default=DEFAULT_DEMOS_DIR)
    parser.add_argument("--tiers", type=str, default="1,3,5")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    tiers = tuple(int(x.strip()) for x in args.tiers.split(",") if x.strip())
    files = sorted(args.demos_dir.glob("*.nmrl"))
    if not files:
        raise FileNotFoundError(f"No .nmrl demos found in {args.demos_dir}")

    clips: list[dict[str, Any]] = []
    semi_clip: dict[str, Any] | None = None
    for path in files:
        z, hdr, _ = unpack_nmrl(path.read_bytes())
        clips.append(
            _eval_clip(
                path.name,
                z,
                rgb_size=(hdr.rgb_width, hdr.rgb_height),
                n_rgb_frames=hdr.n_rgb_frames,
                fps_num=hdr.fps_num,
                fps_den=hdr.fps_den,
                prompt=hdr.prompt,
                tiers=tiers,
            )
        )
        if path.stem == "cafe_conversation":
            z_semi = z.copy()
            h, w = z_semi.shape[3], z_semi.shape[4]
            mask = np.zeros((h, w), dtype=bool)
            mask[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = True
            for t in range(1, z_semi.shape[2]):
                z_semi[:, :, t, ~mask] = z_semi[:, :, 0, ~mask]
            semi_clip = _eval_clip(
                "cafe_semi_static_75bg",
                z_semi,
                rgb_size=(hdr.rgb_width, hdr.rgb_height),
                n_rgb_frames=hdr.n_rgb_frames,
                fps_num=hdr.fps_num,
                fps_den=hdr.fps_den,
                prompt="semi-static",
                tiers=tiers,
            )

    summary_tiers: dict[str, Any] = {}
    for q in tiers:
        tk = f"Q{q}"
        b_kbps = [c["tiers"][tk]["base"]["kbps"] for c in clips]
        s_kbps = [c["tiers"][tk]["skip"]["kbps"] for c in clips]
        b_psnr = [c["tiers"][tk]["base"]["psnr_db"] for c in clips]
        s_psnr = [c["tiers"][tk]["skip"]["psnr_db"] for c in clips]
        b_pack = [c["tiers"][tk]["base"]["pack_ms"] for c in clips]
        s_pack = [c["tiers"][tk]["skip"]["pack_ms"] for c in clips]
        b_unp = [c["tiers"][tk]["base"]["unpack_ms"] for c in clips]
        s_unp = [c["tiers"][tk]["skip"]["unpack_ms"] for c in clips]
        n_0x40 = sum(1 for c in clips if c["tiers"][tk]["skip"]["flag_0x40"])
        p_sk = sum(c["tiers"][tk]["skip"]["p_v3_skip"] for c in clips)
        p_tot = sum(c["tiers"][tk]["skip"]["p_total"] for c in clips)
        summary_tiers[tk] = {
            "base_kbps": round(float(np.mean(b_kbps)), 2),
            "skip_kbps": round(float(np.mean(s_kbps)), 2),
            "delta_kbps_pct": round(100.0 * (float(np.mean(s_kbps)) - float(np.mean(b_kbps))) / float(np.mean(b_kbps)), 3),
            "base_psnr_db": round(float(np.mean(b_psnr)), 3),
            "skip_psnr_db": round(float(np.mean(s_psnr)), 3),
            "base_pack_ms": round(float(np.mean(b_pack)), 2),
            "skip_pack_ms": round(float(np.mean(s_pack)), 2),
            "base_unpack_ms": round(float(np.mean(b_unp)), 2),
            "skip_unpack_ms": round(float(np.mean(s_unp)), 2),
            "clips_with_0x40": n_0x40,
            "p_v3_skip": p_sk,
            "p_total": p_tot,
        }

    mean_bd_rate = round(float(np.mean([c["bd_rate_pct"] for c in clips])), 4)
    mean_bd_psnr = round(float(np.mean([c["bd_psnr_db"] for c in clips])), 4)

    print("# NMR2.5 Channel-Block Skip (`NMR2_FLAG_CHANNEL_SKIP = 0x40`) Ablation\n")
    print("## 1. 6-Demo Summary by Quality Tier (`channel_skip=False` vs `channel_skip=True`)\n")
    print("| Tier | Base kbps | Skip kbps | Δ kbps | Base PSNR | Skip PSNR | Pack (ms) | Unpack (ms) | `0x40` Clips | `v3` Skip P-Chunks |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for q in tiers:
        t = summary_tiers[f"Q{q}"]
        print(
            f"| Q{q} | {t['base_kbps']:.2f} | {t['skip_kbps']:.2f} | {t['delta_kbps_pct']:+.3f}% "
            f"| {t['base_psnr_db']:.3f} | {t['skip_psnr_db']:.3f} "
            f"| {t['base_pack_ms']:.1f} → {t['skip_pack_ms']:.1f} "
            f"| {t['base_unpack_ms']:.2f} → {t['skip_unpack_ms']:.2f} "
            f"| {t['clips_with_0x40']}/{len(clips)} | {t['p_v3_skip']}/{t['p_total']} |"
        )
    print(f"\n- **6-demo mean BD-Rate:** `{mean_bd_rate:+.4f}%` | **mean BD-PSNR:** `{mean_bd_psnr:+.4f} dB`\n")

    print("## 2. Per-Clip Breakdown\n")
    print("| Clip | BD-Rate | BD-PSNR | Q1 Δ kbps | Q3 Δ kbps | Q5 Δ kbps |")
    print("|---|---:|---:|---:|---:|---:|")
    for c in clips:
        q1 = c["tiers"].get("Q1", {}).get("delta_kbps_pct", 0.0)
        q3 = c["tiers"].get("Q3", {}).get("delta_kbps_pct", 0.0)
        q5 = c["tiers"].get("Q5", {}).get("delta_kbps_pct", 0.0)
        print(f"| `{c['name']}` | {c['bd_rate_pct']:+.3f}% | {c['bd_psnr_db']:+.4f} dB | {q1:+.3f}% | {q3:+.3f}% | {q5:+.3f}% |")
    if semi_clip:
        q1 = semi_clip["tiers"].get("Q1", {}).get("delta_kbps_pct", 0.0)
        q3 = semi_clip["tiers"].get("Q3", {}).get("delta_kbps_pct", 0.0)
        q5 = semi_clip["tiers"].get("Q5", {}).get("delta_kbps_pct", 0.0)
        print(f"| `{semi_clip['name']}` *(75% static BG)* | {semi_clip['bd_rate_pct']:+.3f}% | {semi_clip['bd_psnr_db']:+.4f} dB | {q1:+.3f}% | {q3:+.3f}% | {q5:+.3f}% |")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "mean_bd_rate_pct": mean_bd_rate,
            "mean_bd_psnr_db": mean_bd_psnr,
            "summary_tiers": summary_tiers,
            "clips": clips,
            "semi_static": semi_clip,
        }
        args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON report to {args.json}")


if __name__ == "__main__":
    main()
