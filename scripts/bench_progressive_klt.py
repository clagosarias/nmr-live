"""Paper-grade evaluation benchmark for NMR2.5 Progressive KLT Eigenchannel Tiers (0x20).

Evaluates across all 6 flagship demos in `assets/demos/`:
1. Single-bitstream Progressive KLT (`Q5` and `Q3`, `progressive=True`) truncated with
   zero server re-encoding (`truncate_nmrl_tier`) to:
     - Tier 0 (Base):   `ch 0..5`  (6 eigenchannels)
     - Tier 0+1 (Mid):  `ch 0..10` (11 eigenchannels)
     - Tier 0+1+2 (Full): `ch 0..15` (16 eigenchannels)
2. Comparison against independently encoded non-progressive NMR2 (`Q1..Q5`), measuring:
     - Exact wire bitrate (kbps), tier byte breakdown (`audit_nmrl_tiers`), and progressive overhead
     - Weighted latent PSNR (dB), 7x7 Gaussian SSIM, edge retention, temporal-diff PSNR
     - Pack/unpack CPU latency (ms) and Tier 0 / Tier 1 unpack speedup
     - Exact zero-drift verification in KLT space across every chunk (`max_drift == 0.0`)
     - Optional Apple Silicon MLX `LightTAE v2` decoded RGB PSNR / SSIM (`--rgb`)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from nmr_live.codec import (
    NMR2_FLAG_PROGRESSIVE_KLT,
    audit_nmrl,
    audit_nmrl_tiers,
    pack_nmrl,
    truncate_nmrl_tier,
    unpack_nmrl,
    unpack_nmrl_header,
)
from nmr_live.metrics import compute_latent_metrics, rgb_ssim
from nmr_live.paths import DEFAULT_DEMOS_DIR
from nmr_live.rans import NmrV2Decoder


def _rgb_psnr_u8(ref_u8: np.ndarray, test_u8: np.ndarray) -> float:
    mse = float(np.mean((ref_u8.astype(np.float64) - test_u8.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * math.log10((255.0 * 255.0) / mse))


def _verify_zero_drift(pkt: bytes) -> tuple[float, float]:
    """Verify KLT-space closed-loop zero drift for Tier 0 (ch 0..5) and Tier 1 (ch 0..10)."""
    hdr = unpack_nmrl_header(pkt)
    max_drift_t0 = 0.0
    max_drift_t1 = 0.0
    with (
        NmrV2Decoder.from_nmrl(pkt) as dec_f,
        NmrV2Decoder.from_nmrl(pkt) as dec_1,
        NmrV2Decoder.from_nmrl(pkt) as dec_0,
    ):
        for off, ln in zip(hdr.chunk_offsets, hdr.chunk_lengths):
            cblob = pkt[off : off + ln]
            dec_f.decode_chunk(cblob, unproject=False, max_tier=2)
            dec_1.decode_chunk(cblob, unproject=False, max_tier=1)
            dec_0.decode_chunk(cblob, unproject=False, max_tier=0)
            zf = dec_f.z_hat_prev
            z1 = dec_1.z_hat_prev
            z0 = dec_0.z_hat_prev
            assert zf is not None and z1 is not None and z0 is not None
            max_drift_t0 = max(max_drift_t0, float(np.max(np.abs(z0[:6] - zf[:6]))))
            max_drift_t1 = max(max_drift_t1, float(np.max(np.abs(z1[:11] - zf[:11]))))
    return max_drift_t0, max_drift_t1


def _timed_unpack(pkt: bytes, *, repeats: int = 3) -> tuple[np.ndarray, float]:
    lat_rec: np.ndarray | None = None
    best_ms = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        lat_rec, _, _ = unpack_nmrl(pkt)
        best_ms = min(best_ms, (time.perf_counter() - t0) * 1000.0)
    assert lat_rec is not None
    return lat_rec, best_ms


def _decode_rgb_metrics(
    dec: Any | None,
    ref_rgb: np.ndarray | None,
    lat_rec: np.ndarray,
    rgb_h: int,
    rgb_w: int,
) -> dict[str, float]:
    if dec is None or ref_rgb is None:
        return {}
    rec_rgb = dec.decode_video(lat_rec, as_uint8=True)[:, :rgb_h, :rgb_w, :]
    n = min(ref_rgb.shape[0], rec_rgb.shape[0])
    psnr = _rgb_psnr_u8(ref_rgb[:n], rec_rgb[:n])
    ssim = float(np.mean([rgb_ssim(ref_rgb[i], rec_rgb[i]) for i in range(n)]))
    return {"rgb_psnr_db": round(psnr, 3), "rgb_ssim": round(ssim, 4)}


def run_benchmark(
    demos_dir: Path = DEFAULT_DEMOS_DIR,
    *,
    with_rgb: bool = False,
) -> dict[str, Any]:
    files = sorted(Path(demos_dir).glob("*.nmrl"))
    if not files:
        raise FileNotFoundError(f"No .nmrl files found in {demos_dir}")

    mlx_dec: Any | None = None
    if with_rgb:
        from nmr_live.decoders_mlx import create_mlx_decoder

        mlx_dec = create_mlx_decoder("lighttae")

    indep_tiers = (1, 2, 3, 4, 5)
    prog_masters = (3, 5)

    clip_rows: list[dict[str, Any]] = []
    agg_indep: dict[str, list[dict[str, Any]]] = {f"Q{q}": [] for q in indep_tiers}
    agg_prog: dict[str, list[dict[str, Any]]] = {
        f"Q{q}_T{t}": [] for q in prog_masters for t in (0, 1, 2)
    }
    agg_overhead: dict[str, list[float]] = {f"Q{q}": [] for q in prog_masters}
    max_drift_all_t0 = 0.0
    max_drift_all_t1 = 0.0

    for p in files:
        lat_ref, hdr, _ = unpack_nmrl(p.read_bytes())
        ref_rgb: np.ndarray | None = None
        if mlx_dec is not None:
            ref_rgb = mlx_dec.decode_video(lat_ref, as_uint8=True)[:, : hdr.rgb_height, : hdr.rgb_width, :]

        kbps_scale = 8.0 * hdr.fps / (1000.0 * max(1, hdr.n_rgb_frames))
        indep_map: dict[str, dict[str, Any]] = {}
        for q in indep_tiers:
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
                progressive=False,
            )
            pack_ms = (time.perf_counter() - t0) * 1000.0
            assert sum(audit_nmrl(pkt).values()) == len(pkt)
            lat_rec, unpack_ms = _timed_unpack(pkt)
            m = compute_latent_metrics(lat_ref, lat_rec)
            rgb_m = _decode_rgb_metrics(mlx_dec, ref_rgb, lat_rec, hdr.rgb_height, hdr.rgb_width) if q in (1, 3, 5) else {}
            row = {
                "bytes": len(pkt),
                "kbps": round(len(pkt) * kbps_scale, 2),
                "psnr_db": round(float(m["weighted_latent_psnr_db"]), 3),
                "ssim": round(float(m["weighted_latent_ssim"]), 4),
                "edge_retention": round(float(m["edge_retention"]), 4),
                "temporal_diff_psnr_db": round(float(m["temporal_diff_psnr_db"]), 3),
                "pack_ms": round(pack_ms, 2),
                "unpack_ms": round(unpack_ms, 2),
                **rgb_m,
            }
            indep_map[f"Q{q}"] = row
            agg_indep[f"Q{q}"].append(row)

        prog_map: dict[str, dict[str, Any]] = {}
        for q in prog_masters:
            t0 = time.perf_counter()
            pkt_p = pack_nmrl(
                lat_ref,
                rgb_size=(hdr.rgb_width, hdr.rgb_height),
                n_rgb_frames=hdr.n_rgb_frames,
                fps_num=hdr.fps_num,
                fps_den=hdr.fps_den,
                quality=q,
                prompt=hdr.prompt,
                metadata=hdr.metadata,
                version=2,
                progressive=True,
            )
            pack_ms = (time.perf_counter() - t0) * 1000.0
            hdr_p = unpack_nmrl_header(pkt_p)
            assert (hdr_p.flags & NMR2_FLAG_PROGRESSIVE_KLT) != 0
            t_audit = audit_nmrl_tiers(pkt_p)
            assert sum(t_audit.values()) == len(pkt_p)

            d0, d1 = _verify_zero_drift(pkt_p)
            max_drift_all_t0 = max(max_drift_all_t0, d0)
            max_drift_all_t1 = max(max_drift_all_t1, d1)

            overhead_pct = 100.0 * (len(pkt_p) - indep_map[f"Q{q}"]["bytes"]) / indep_map[f"Q{q}"]["bytes"]
            agg_overhead[f"Q{q}"].append(overhead_pct)

            for mt in (0, 1, 2):
                pkt_t = pkt_p if mt == 2 else truncate_nmrl_tier(pkt_p, mt)
                assert sum(audit_nmrl(pkt_t).values()) == len(pkt_t)
                assert sum(audit_nmrl_tiers(pkt_t).values()) == len(pkt_t)
                lat_rec, unpack_ms = _timed_unpack(pkt_t)
                m = compute_latent_metrics(lat_ref, lat_rec)
                rgb_m = (
                    _decode_rgb_metrics(mlx_dec, ref_rgb, lat_rec, hdr.rgb_height, hdr.rgb_width)
                    if q == 5
                    else {}
                )
                row = {
                    "bytes": len(pkt_t),
                    "kbps": round(len(pkt_t) * kbps_scale, 2),
                    "pct_of_full": round(100.0 * len(pkt_t) / len(pkt_p), 1),
                    "psnr_db": round(float(m["weighted_latent_psnr_db"]), 3),
                    "ssim": round(float(m["weighted_latent_ssim"]), 4),
                    "edge_retention": round(float(m["edge_retention"]), 4),
                    "temporal_diff_psnr_db": round(float(m["temporal_diff_psnr_db"]), 3),
                    "pack_ms": round(pack_ms, 2),
                    "unpack_ms": round(unpack_ms, 2),
                    **rgb_m,
                }
                prog_map[f"Q{q}_T{mt}"] = row
                agg_prog[f"Q{q}_T{mt}"].append(row)

        clip_rows.append(
            {
                "name": p.name,
                "chunks": hdr.n_chunks,
                "resolution": f"{hdr.rgb_width}x{hdr.rgb_height}",
                "independent": indep_map,
                "progressive": prog_map,
            }
        )

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kbps": round(float(np.mean([r["kbps"] for r in rows])), 2),
            "psnr_db": round(float(np.mean([r["psnr_db"] for r in rows])), 3),
            "ssim": round(float(np.mean([r["ssim"] for r in rows])), 4),
            "edge_retention": round(float(np.mean([r["edge_retention"] for r in rows])), 4),
            "temporal_diff_psnr_db": round(float(np.mean([r["temporal_diff_psnr_db"] for r in rows])), 3),
            "pack_ms": round(float(np.mean([r["pack_ms"] for r in rows])), 2),
            "unpack_ms": round(float(np.mean([r["unpack_ms"] for r in rows])), 2),
        }
        if "pct_of_full" in rows[0]:
            out["pct_of_full"] = round(float(np.mean([r["pct_of_full"] for r in rows])), 1)
        if "rgb_psnr_db" in rows[0]:
            out["rgb_psnr_db"] = round(float(np.mean([r["rgb_psnr_db"] for r in rows])), 3)
            out["rgb_ssim"] = round(float(np.mean([r["rgb_ssim"] for r in rows])), 4)
        return out

    return {
        "n_clips": len(clip_rows),
        "with_rgb": with_rgb,
        "max_klt_drift_tier0": max_drift_all_t0,
        "max_klt_drift_tier1": max_drift_all_t1,
        "progressive_overhead_pct": {k: round(float(np.mean(v)), 2) for k, v in agg_overhead.items()},
        "summary_independent": {k: _agg(v) for k, v in agg_indep.items()},
        "summary_progressive": {k: _agg(v) for k, v in agg_prog.items()},
        "clips": clip_rows,
    }


def _print_summary(res: dict[str, Any]) -> None:
    has_rgb = bool(res["with_rgb"])
    print("=== NMR2.5 Progressive KLT Eigenchannel Tiers (6-Demo Mean) ===")
    print(
        f"Closed-loop KLT drift: Tier 0 max={res['max_klt_drift_tier0']:.1e}, "
        f"Tier 1 max={res['max_klt_drift_tier1']:.1e}"
    )
    print(
        f"Progressive 3-tier framing overhead: Q3 {res['progressive_overhead_pct']['Q3']:+.2f}%, "
        f"Q5 {res['progressive_overhead_pct']['Q5']:+.2f}%"
    )
    hdr = f"{'Mode':<16} {'kbps':>8} {'%Full':>6} {'LatPSNR':>8} {'LatSSIM':>8} {'UnpackMs':>9}"
    if has_rgb:
        hdr += f" {'RgbPSNR':>8} {'RgbSSIM':>8}"
    print("\n" + hdr)
    print("-" * len(hdr))
    for k in ("Q1", "Q2", "Q3", "Q4", "Q5"):
        r = res["summary_independent"][k]
        line = f"{'Indep ' + k:<16} {r['kbps']:>8.2f} {'100.0':>6} {r['psnr_db']:>8.3f} {r['ssim']:>8.4f} {r['unpack_ms']:>9.2f}"
        if has_rgb:
            rp = f"{r['rgb_psnr_db']:.3f}" if "rgb_psnr_db" in r else "-"
            rs = f"{r['rgb_ssim']:.4f}" if "rgb_ssim" in r else "-"
            line += f" {rp:>8} {rs:>8}"
        print(line)
    print("-" * len(hdr))
    for k in ("Q3_T0", "Q3_T1", "Q3_T2", "Q5_T0", "Q5_T1", "Q5_T2"):
        r = res["summary_progressive"][k]
        line = f"{'Prog ' + k:<16} {r['kbps']:>8.2f} {r['pct_of_full']:>6.1f} {r['psnr_db']:>8.3f} {r['ssim']:>8.4f} {r['unpack_ms']:>9.2f}"
        if has_rgb:
            rp = f"{r['rgb_psnr_db']:.3f}" if "rgb_psnr_db" in r else "-"
            rs = f"{r['rgb_ssim']:.4f}" if "rgb_ssim" in r else "-"
            line += f" {rp:>8} {rs:>8}"
        print(line)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark NMR2.5 Progressive KLT Eigenchannel Tiers.")
    parser.add_argument("--demos-dir", type=Path, default=DEFAULT_DEMOS_DIR)
    parser.add_argument("--rgb", action="store_true", help="Also evaluate MLX LightTAE v2 RGB PSNR/SSIM.")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    res = run_benchmark(args.demos_dir, with_rgb=args.rgb)
    _print_summary(res)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON to {args.out}")


if __name__ == "__main__":
    main()
