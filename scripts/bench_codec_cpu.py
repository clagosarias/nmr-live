"""Deterministic CPU-only NMR2 codec benchmark harness (zero GPU/MLX/model weights required).

Designed for automated optimization loops (e.g., CI / Google Stitch Loop) to measure
exact NMR2 wire bitrate (kbps), sensitivity-weighted latent reconstruction PSNR (dB),
7x7 Gaussian SSIM, spatial edge retention, inter-chunk temporal-difference PSNR,
I-vs-P and 8x8 motion-vs-static block stratification, Bjontegaard BD-Rate / BD-PSNR
deltas against a reference baseline, pack/unpack latency (ms), and 100% container
byte accounting across `assets/demos/*.nmrl`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from nmr_live.codec import _V2_KEY_P_INTERVAL, _V2_REFRESH_TAGS, audit_nmrl, pack_nmrl, unpack_nmrl
from nmr_live.metrics import compute_bd_metrics, compute_latent_metrics, round_metrics
from nmr_live.paths import DEFAULT_DEMOS_DIR

PACK_BLOCK_LATENCY_BOUND_MS = 150.0
UNPACK_BLOCK_LATENCY_BOUND_MS = 75.0
CHUNKS_PER_BLOCK = 3


def _mean_non_null(rows: list[dict[str, Any]], key: str, ndigits: int) -> float | None:
    vals = [float(r[key]) for r in rows if r.get(key) is not None]
    if not vals:
        return None
    return round(float(np.mean(vals)), ndigits)


def benchmark_demos_cpu(
    demos_dir: Path = DEFAULT_DEMOS_DIR,
    *,
    tiers: tuple[int, ...] = (1, 3, 5),
) -> dict[str, Any]:
    files = sorted(Path(demos_dir).glob("*.nmrl"))
    if not files:
        raise FileNotFoundError(f"No .nmrl files found in {demos_dir}")

    clips: list[dict[str, Any]] = []
    agg: dict[str, list[dict[str, Any]]] = {f"Q{q}": [] for q in tiers}
    all_audits_ok = True
    max_pack_block_ms = 0.0
    max_unpack_block_ms = 0.0

    for p in files:
        raw_bytes = p.read_bytes()
        lat_ref, hdr, _ = unpack_nmrl(raw_bytes)
        n_blocks = max(1.0, float(hdr.n_chunks) / float(CHUNKS_PER_BLOCK))
        clip_tiers: dict[str, Any] = {}
        for q in tiers:
            t0 = time.perf_counter()
            pkt = pack_nmrl(
                lat_ref,
                rgb_size=(hdr.rgb_width, hdr.rgb_height),
                n_rgb_frames=hdr.n_rgb_frames,
                fps_num=hdr.fps_num,
                fps_den=hdr.fps_den,
                quality=q,
                prompt=hdr.prompt,
                metadata=hdr.metadata,
                version=2,
            )
            pack_ms = (time.perf_counter() - t0) * 1000.0

            audit = audit_nmrl(pkt)
            audit_ok = sum(audit.values()) == len(pkt)
            all_audits_ok = all_audits_ok and audit_ok

            t1 = time.perf_counter()
            lat_rec, hdr_rec, _ = unpack_nmrl(pkt)
            unpack_ms = (time.perf_counter() - t1) * 1000.0

            pack_ms_per_block = pack_ms / n_blocks
            unpack_ms_per_block = unpack_ms / n_blocks
            max_pack_block_ms = max(max_pack_block_ms, pack_ms_per_block)
            max_unpack_block_ms = max(max_unpack_block_ms, unpack_ms_per_block)

            refresh_indices = [
                ti
                for ti, off in enumerate(hdr_rec.chunk_offsets)
                if off < len(pkt) and pkt[off] in _V2_REFRESH_TAGS
            ]
            metrics = round_metrics(
                compute_latent_metrics(
                    lat_ref,
                    lat_rec,
                    key_p_interval=_V2_KEY_P_INTERVAL,
                    refresh_indices=refresh_indices,
                )
            )
            kbps = 8.0 * len(pkt) * hdr.fps / (1000.0 * max(1, hdr.n_rgb_frames))
            row = {
                "bytes": len(pkt),
                "kbps": round(kbps, 2),
                "pack_ms": round(pack_ms, 2),
                "unpack_ms": round(unpack_ms, 2),
                "pack_ms_per_block": round(pack_ms_per_block, 2),
                "unpack_ms_per_block": round(unpack_ms_per_block, 2),
                **metrics,
                "audit_ok": audit_ok,
            }
            clip_tiers[f"Q{q}"] = row
            agg[f"Q{q}"].append(row)

        clips.append(
            {
                "name": p.name,
                "resolution": f"{hdr.rgb_width}x{hdr.rgb_height}",
                "frames": hdr.n_rgb_frames,
                "chunks": hdr.n_chunks,
                "fps": round(hdr.fps, 2),
                "tiers": clip_tiers,
            }
        )

    summary: dict[str, Any] = {
        "n_clips": len(clips),
        "all_audits_ok": all_audits_ok,
        "max_pack_ms_per_block": round(max_pack_block_ms, 2),
        "max_unpack_ms_per_block": round(max_unpack_block_ms, 2),
        "latency_bounds_ms": {
            "pack_per_block_max": PACK_BLOCK_LATENCY_BOUND_MS,
            "unpack_per_block_max": UNPACK_BLOCK_LATENCY_BOUND_MS,
        },
        "latency_bounds_ok": (
            max_pack_block_ms <= PACK_BLOCK_LATENCY_BOUND_MS
            and max_unpack_block_ms <= UNPACK_BLOCK_LATENCY_BOUND_MS
        ),
    }
    for k, rows in agg.items():
        if rows:
            kl = k.lower()
            summary[f"mean_{kl}_kbps"] = _mean_non_null(rows, "kbps", 2)
            summary[f"mean_{kl}_weighted_psnr_db"] = _mean_non_null(rows, "weighted_latent_psnr_db", 3)
            summary[f"mean_{kl}_weighted_ssim"] = _mean_non_null(rows, "weighted_latent_ssim", 4)
            summary[f"mean_{kl}_edge_retention"] = _mean_non_null(rows, "edge_retention", 4)
            summary[f"mean_{kl}_edge_fidelity"] = _mean_non_null(rows, "edge_fidelity", 4)
            summary[f"mean_{kl}_edge_grad_psnr_db"] = _mean_non_null(rows, "edge_grad_psnr_db", 3)
            summary[f"mean_{kl}_temporal_diff_psnr_db"] = _mean_non_null(rows, "temporal_diff_psnr_db", 3)
            summary[f"mean_{kl}_i_chunk_psnr_db"] = _mean_non_null(rows, "i_chunk_psnr_db", 3)
            summary[f"mean_{kl}_p_chunk_psnr_db"] = _mean_non_null(rows, "p_chunk_psnr_db", 3)
            summary[f"mean_{kl}_i_to_p_drop_db"] = _mean_non_null(rows, "i_to_p_drop_db", 3)
            summary[f"mean_{kl}_p_drift_db"] = _mean_non_null(rows, "p_drift_db", 3)
            summary[f"mean_{kl}_regular_p_drift_db"] = _mean_non_null(rows, "regular_p_drift_db", 3)
            summary[f"mean_{kl}_worst_regular_p_drift_db"] = _mean_non_null(rows, "worst_regular_p_drift_db", 3)
            summary[f"mean_{kl}_static_block_psnr_db"] = _mean_non_null(rows, "static_block_psnr_db", 3)
            summary[f"mean_{kl}_high_motion_block_psnr_db"] = _mean_non_null(rows, "high_motion_block_psnr_db", 3)
            summary[f"mean_{kl}_high_motion_temporal_psnr_db"] = _mean_non_null(
                rows, "high_motion_temporal_psnr_db", 3
            )
            summary[f"mean_{kl}_pack_ms"] = _mean_non_null(rows, "pack_ms", 2)
            summary[f"mean_{kl}_unpack_ms"] = _mean_non_null(rows, "unpack_ms", 2)

    return {"summary": summary, "clips": clips}


def compare_against_baseline(
    current: dict[str, Any],
    baseline: dict[str, Any],
    *,
    max_bd_rate_pct: float = 1.0,
    min_bd_psnr_db: float = -0.05,
    max_ssim_drop: float = 0.005,
    max_edge_drop: float = 0.01,
    max_edge_grad_psnr_drop: float = 0.1,
    max_temporal_psnr_drop: float = 0.1,
    max_high_motion_psnr_drop: float = 0.1,
    max_high_motion_temporal_psnr_drop: float = 0.1,
    max_regular_p_drift_increase: float = 0.1,
) -> dict[str, Any]:
    """Compare current CPU benchmark output against a baseline JSON and flag regressions."""
    base_by_name = {c["name"]: c for c in baseline.get("clips", [])}
    per_clip: list[dict[str, Any]] = []
    bd_rates: list[float] = []
    bd_psnrs: list[float] = []
    regressions: list[str] = []

    if not current.get("summary", {}).get("all_audits_ok", False):
        regressions.append("audit_nmrl byte accounting failed (all_audits_ok=False)")

    for clip in current.get("clips", []):
        name = clip["name"]
        base_clip = base_by_name.get(name)
        if base_clip is None:
            continue

        cur_tiers = clip.get("tiers", {})
        base_tiers = base_clip.get("tiers", {})
        common_tiers = sorted(
            set(cur_tiers.keys()) & set(base_tiers.keys()),
            key=lambda t: int(t[1:]) if t.startswith("Q") and t[1:].isdigit() else 0,
        )

        tier_deltas: dict[str, dict[str, float | None]] = {}
        r_ref: list[float] = []
        p_ref: list[float] = []
        r_cur: list[float] = []
        p_cur: list[float] = []

        for tk in common_tiers:
            ct = cur_tiers[tk]
            bt = base_tiers[tk]
            r_ref.append(float(bt["kbps"]))
            p_ref.append(float(bt["weighted_latent_psnr_db"]))
            r_cur.append(float(ct["kbps"]))
            p_cur.append(float(ct["weighted_latent_psnr_db"]))

            def _delta(key: str, ndigits: int = 4) -> float | None:
                if ct.get(key) is None or bt.get(key) is None:
                    return None
                return round(float(ct[key]) - float(bt[key]), ndigits)

            kbps_pct = (
                round(((float(ct["kbps"]) - float(bt["kbps"])) / max(1e-9, float(bt["kbps"]))) * 100.0, 3)
                if bt.get("kbps")
                else None
            )
            deltas = {
                "delta_kbps_pct": kbps_pct,
                "delta_weighted_psnr_db": _delta("weighted_latent_psnr_db", 3),
                "delta_weighted_ssim": _delta("weighted_latent_ssim", 4),
                "delta_edge_retention": _delta("edge_retention", 4),
                "delta_edge_fidelity": _delta("edge_fidelity", 4),
                "delta_edge_grad_psnr_db": _delta("edge_grad_psnr_db", 3),
                "delta_temporal_diff_psnr_db": _delta("temporal_diff_psnr_db", 3),
                "delta_p_chunk_psnr_db": _delta("p_chunk_psnr_db", 3),
                "delta_regular_p_drift_db": _delta("regular_p_drift_db", 3),
                "delta_high_motion_block_psnr_db": _delta("high_motion_block_psnr_db", 3),
                "delta_high_motion_temporal_psnr_db": _delta("high_motion_temporal_psnr_db", 3),
            }
            tier_deltas[tk] = deltas

            if deltas["delta_weighted_ssim"] is not None and deltas["delta_weighted_ssim"] < -max_ssim_drop:
                regressions.append(
                    f"{name} {tk}: weighted_latent_ssim regressed by {deltas['delta_weighted_ssim']:+.4f}"
                )
            if deltas["delta_edge_retention"] is not None and deltas["delta_edge_retention"] < -max_edge_drop:
                regressions.append(
                    f"{name} {tk}: edge_retention regressed by {deltas['delta_edge_retention']:+.4f}"
                )
            if ct.get("edge_retention") is not None and bt.get("edge_retention") is not None:
                cur_edge = float(ct["edge_retention"])
                base_edge = float(bt["edge_retention"])
                edge_err_increase = abs(cur_edge - 1.0) - abs(base_edge - 1.0)
                if cur_edge > 1.0 and edge_err_increase > max_edge_drop:
                    regressions.append(
                        f"{name} {tk}: edge_retention overshot to {cur_edge:.4f} "
                        f"(baseline {base_edge:.4f}, |err| +{edge_err_increase:.4f})"
                    )
            if deltas["delta_edge_fidelity"] is not None and deltas["delta_edge_fidelity"] < -max_edge_drop:
                regressions.append(
                    f"{name} {tk}: edge_fidelity regressed by {deltas['delta_edge_fidelity']:+.4f}"
                )
            if (
                deltas["delta_edge_grad_psnr_db"] is not None
                and deltas["delta_edge_grad_psnr_db"] < -max_edge_grad_psnr_drop
            ):
                regressions.append(
                    f"{name} {tk}: edge_grad_psnr_db regressed by {deltas['delta_edge_grad_psnr_db']:+.3f} dB"
                )
            if (
                deltas["delta_temporal_diff_psnr_db"] is not None
                and deltas["delta_temporal_diff_psnr_db"] < -max_temporal_psnr_drop
            ):
                regressions.append(
                    f"{name} {tk}: temporal_diff_psnr_db regressed by {deltas['delta_temporal_diff_psnr_db']:+.3f} dB"
                )
            if (
                deltas["delta_high_motion_block_psnr_db"] is not None
                and deltas["delta_high_motion_block_psnr_db"] < -max_high_motion_psnr_drop
            ):
                regressions.append(
                    f"{name} {tk}: high_motion_block_psnr_db regressed by {deltas['delta_high_motion_block_psnr_db']:+.3f} dB"
                )
            if (
                deltas["delta_high_motion_temporal_psnr_db"] is not None
                and deltas["delta_high_motion_temporal_psnr_db"] < -max_high_motion_temporal_psnr_drop
            ):
                regressions.append(
                    f"{name} {tk}: high_motion_temporal_psnr_db regressed by {deltas['delta_high_motion_temporal_psnr_db']:+.3f} dB"
                )
            if (
                deltas["delta_regular_p_drift_db"] is not None
                and deltas["delta_regular_p_drift_db"] > max_regular_p_drift_increase
            ):
                regressions.append(
                    f"{name} {tk}: regular_p_drift_db regressed by {deltas['delta_regular_p_drift_db']:+.3f} dB"
                )

        bd = compute_bd_metrics(r_ref, p_ref, r_cur, p_cur) if len(common_tiers) >= 2 else {
            "bd_rate_pct": None,
            "bd_psnr_db": None,
        }
        bd_r = round(bd["bd_rate_pct"], 3) if bd["bd_rate_pct"] is not None else None
        bd_p = round(bd["bd_psnr_db"], 3) if bd["bd_psnr_db"] is not None else None

        if bd_r is not None:
            bd_rates.append(bd_r)
            if bd_r > max_bd_rate_pct:
                regressions.append(f"{name}: BD-Rate {bd_r:+.3f}% exceeds threshold +{max_bd_rate_pct:.2f}%")
        if bd_p is not None:
            bd_psnrs.append(bd_p)
            if bd_p < min_bd_psnr_db:
                regressions.append(f"{name}: BD-PSNR {bd_p:+.3f} dB below threshold {min_bd_psnr_db:+.2f} dB")

        per_clip.append(
            {
                "name": name,
                "bd_rate_pct": bd_r,
                "bd_psnr_db": bd_p,
                "tiers": tier_deltas,
            }
        )

    mean_bd_rate = round(float(np.mean(bd_rates)), 3) if bd_rates else None
    mean_bd_psnr = round(float(np.mean(bd_psnrs)), 3) if bd_psnrs else None
    if mean_bd_rate is not None and mean_bd_rate > max_bd_rate_pct:
        regressions.append(f"mean BD-Rate {mean_bd_rate:+.3f}% exceeds threshold +{max_bd_rate_pct:.2f}%")
    if mean_bd_psnr is not None and mean_bd_psnr < min_bd_psnr_db:
        regressions.append(f"mean BD-PSNR {mean_bd_psnr:+.3f} dB below threshold {min_bd_psnr_db:+.2f} dB")

    return {
        "n_compared": len(per_clip),
        "mean_bd_rate_pct": mean_bd_rate,
        "mean_bd_psnr_db": mean_bd_psnr,
        "thresholds": {
            "max_bd_rate_pct": max_bd_rate_pct,
            "min_bd_psnr_db": min_bd_psnr_db,
            "max_ssim_drop": max_ssim_drop,
            "max_edge_drop": max_edge_drop,
            "max_edge_grad_psnr_drop": max_edge_grad_psnr_drop,
            "max_temporal_psnr_drop": max_temporal_psnr_drop,
            "max_high_motion_psnr_drop": max_high_motion_psnr_drop,
            "max_high_motion_temporal_psnr_drop": max_high_motion_temporal_psnr_drop,
            "max_regular_p_drift_increase": max_regular_p_drift_increase,
        },
        "passed": len(regressions) == 0,
        "regressions": regressions,
        "clips": per_clip,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Deterministic CPU-only NMR2 codec benchmark harness.")
    ap.add_argument("--demos-dir", type=Path, default=DEFAULT_DEMOS_DIR)
    ap.add_argument("--tiers", type=str, default="1,3,5", help="Comma-separated quality tiers (default: 1,3,5)")
    ap.add_argument("--baseline", type=Path, default=None, help="Baseline JSON path for BD-Rate / metric delta comparison")
    ap.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit non-zero if audit fails or any BD-Rate / perceptual / temporal regression exceeds threshold",
    )
    ap.add_argument("--max-bd-rate-pct", type=float, default=1.0)
    ap.add_argument("--min-bd-psnr-db", type=float, default=-0.05)
    ap.add_argument("--out", type=Path, default=None, help="Optional path to write JSON benchmark output")
    args = ap.parse_args(argv)

    tiers = tuple(int(x.strip()) for x in args.tiers.split(",") if x.strip())
    result = benchmark_demos_cpu(args.demos_dir, tiers=tiers)

    if args.baseline is not None:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        result["comparison"] = compare_against_baseline(
            result,
            baseline,
            max_bd_rate_pct=args.max_bd_rate_pct,
            min_bd_psnr_db=args.min_bd_psnr_db,
        )

    payload_text = json.dumps(result, indent=2) + "\n"
    if args.out is not None:
        args.out.write_text(payload_text, encoding="utf-8")
    print(payload_text, end="")

    if args.fail_on_regression:
        if not result["summary"]["all_audits_ok"]:
            return 1
        comp = result.get("comparison")
        if comp is not None and not comp.get("passed", False):
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
