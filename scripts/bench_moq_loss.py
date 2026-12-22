"""Paper-grade emulated cellular/WAN packet-loss benchmark: HTTP/TCP Chunked vs. NMR2.5 MoQ.

Feeds real NMR2.5 progressive chunks (packed via `Nmr2LivePacker(progressive=True)`)
across all 6 flagship demos through a deterministic Gilbert-Elliott bursty packet-loss
network simulator and decodes every arriving chunk with the real C99 `Nmr2LiveUnpacker`.

Compares:
  1. HTTP/TCP Chunked (single reliable stream, full Q5 or Q3 stream, HoL-blocked)
  2. NMR2.5 over WebTransport/MoQ (Tier 0 Base reliable high-priority, Tiers 1-2
     droppable under congestion/loss/deadline, steering over unreliable QUIC datagrams)
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from nmr_live._transport_moq import (
    MOQ_TRACK_TIER0_BASE,
    MOQ_TRACK_TIER1_MID,
    MOQ_TRACK_TIER2_DETAIL,
    MoqChunkReassembler,
    MoqObject,
    split_chunk_progressive_tracks,
)
from nmr_live.codec import Nmr2LivePacker, Nmr2LiveUnpacker, unpack_nmrl
from nmr_live.metrics import compute_latent_metrics
from nmr_live.paths import DEFAULT_DEMOS_DIR

MTU_PAYLOAD_BYTES = 1200


@dataclass(frozen=True)
class NetworkProfile:
    name: str
    bw_kbps: float
    rtt_ms: float
    jitter_ms: float
    loss_rate: float
    mean_burst_pkts: float
    playout_budget_ms: float = 250.0


PROFILES: tuple[NetworkProfile, ...] = (
    NetworkProfile("wifi_good", bw_kbps=2000.0, rtt_ms=20.0, jitter_ms=3.0, loss_rate=0.002, mean_burst_pkts=1.2),
    NetworkProfile("lte_urban", bw_kbps=700.0, rtt_ms=45.0, jitter_ms=10.0, loss_rate=0.02, mean_burst_pkts=1.5),
    NetworkProfile("lte_congested", bw_kbps=480.0, rtt_ms=80.0, jitter_ms=20.0, loss_rate=0.05, mean_burst_pkts=2.0),
    NetworkProfile("cellular_poor", bw_kbps=320.0, rtt_ms=120.0, jitter_ms=35.0, loss_rate=0.10, mean_burst_pkts=2.5),
)


class _GilbertElliottLoss:
    """Two-state Markov bursty packet loss model calibrated to exact `(loss_rate, mean_burst_pkts)`."""

    def __init__(self, loss_rate: float, mean_burst_pkts: float, rng: np.random.Generator) -> None:
        self.rng = rng
        self.in_bad = False
        if loss_rate <= 0.0:
            self.p_g2b = 0.0
            self.p_b2g = 1.0
        else:
            b = max(1.0, float(mean_burst_pkts))
            self.p_b2g = min(1.0, 1.0 / b)
            # Stationary P(bad) = p_g2b / (p_g2b + p_b2g) = loss_rate
            self.p_g2b = min(1.0, (loss_rate * self.p_b2g) / max(1e-9, 1.0 - loss_rate))

    def is_lost(self) -> bool:
        if self.in_bad:
            if self.rng.random() < self.p_b2g:
                self.in_bad = False
        else:
            if self.rng.random() < self.p_g2b:
                self.in_bad = True
        return self.in_bad


def _sample_one_way_ms(prof: NetworkProfile, rng: np.random.Generator) -> float:
    return max(2.0, 0.5 * prof.rtt_ms + float(rng.normal(0.0, 0.5 * prof.jitter_ms)))


def _simulate_http_tcp(
    chunks: list[bytes],
    chunk_interval_ms: float,
    prof: NetworkProfile,
    rng: np.random.Generator,
    *,
    steer_rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Simulate single-stream HTTP/TCP chunked delivery with TCP retransmission + HoL blocking."""
    loss = _GilbertElliottLoss(prof.loss_rate, prof.mean_burst_pkts, rng)
    bytes_per_ms = (prof.bw_kbps * 1000.0) / (8.0 * 1000.0)
    link_free_ms = 0.0
    tcp_hol_ms = 0.0

    latencies_ms: list[float] = []
    stalls = 0
    max_stall_ms = 0.0
    total_retrans_pkts = 0

    for idx, blob in enumerate(chunks):
        emit_ms = idx * chunk_interval_ms
        n_pkts = max(1, math.ceil(len(blob) / MTU_PAYLOAD_BYTES))
        chunk_done_ms = max(emit_ms, tcp_hol_ms)

        for p_i in range(n_pkts):
            pkt_bytes = min(MTU_PAYLOAD_BYTES, len(blob) - p_i * MTU_PAYLOAD_BYTES)
            tx_start = max(emit_ms, link_free_ms)
            tx_ms = pkt_bytes / bytes_per_ms
            link_free_ms = tx_start + tx_ms
            arr_ms = link_free_ms + _sample_one_way_ms(prof, rng)

            # TCP reliable retransmission (exponential backoff on consecutive burst loss)
            retrans = 0
            while loss.is_lost() and retrans < 5:
                retrans += 1
                total_retrans_pkts += 1
                rto_ms = prof.rtt_ms * (1.25 if retrans == 1 else (1.5 * (2 ** (retrans - 2))))
                tx_start = max(link_free_ms, arr_ms + rto_ms)
                link_free_ms = tx_start + tx_ms
                arr_ms = link_free_ms + _sample_one_way_ms(prof, rng)

            # Strict in-order delivery: HoL blocks every byte behind this segment
            chunk_done_ms = max(chunk_done_ms, arr_ms)

        tcp_hol_ms = chunk_done_ms
        lat_ms = chunk_done_ms - emit_ms
        latencies_ms.append(lat_ms)
        if lat_ms > prof.playout_budget_ms:
            stalls += 1
            max_stall_ms = max(max_stall_ms, lat_ms - prof.playout_budget_ms)

    # HTTP POST steering (apples-to-apples 1-way client->server arrival on persistent TCP;
    # TCP reliable retransmission with exponential RTO backoff under burst loss)
    s_rng = steer_rng if steer_rng is not None else rng
    steer_loss = _GilbertElliottLoss(prof.loss_rate, prof.mean_burst_pkts, s_rng)
    steer_lats: list[float] = []
    for _ in range(200):
        lat = _sample_one_way_ms(prof, s_rng)
        retrans = 0
        while steer_loss.is_lost() and retrans < 4:
            retrans += 1
            lat += prof.rtt_ms * (1.25 if retrans == 1 else (1.5 * (2 ** (retrans - 2))))
        steer_lats.append(lat)

    return {
        "stall_rate_pct": round(100.0 * stalls / max(1, len(chunks)), 2),
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 1),
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 1),
        "max_stall_ms": round(max_stall_ms, 1),
        "retrans_pkts": total_retrans_pkts,
        "steer_p50_ms": round(float(np.percentile(steer_lats, 50)), 1),
        "steer_p95_ms": round(float(np.percentile(steer_lats, 95)), 1),
    }


def _simulate_moq_progressive(
    chunks: list[bytes],
    init_bytes: bytes,
    lat_ref: np.ndarray,
    chunk_interval_ms: float,
    prof: NetworkProfile,
    rng: np.random.Generator,
    *,
    steer_rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Simulate NMR2.5 progressive MoQ tracks + real C99 `Nmr2LiveUnpacker` reconstruction."""
    loss = _GilbertElliottLoss(prof.loss_rate, prof.mean_burst_pkts, rng)
    bytes_per_ms = (prof.bw_kbps * 1000.0) / (8.0 * 1000.0)
    # Allow upper tiers to use the chunk's remaining playout budget up to deadline_ms;
    # if Base already exceeded the deadline, drop upper tiers immediately to catch up.
    tier_wait_ms = prof.playout_budget_ms
    reasm = MoqChunkReassembler(tier_wait_ms=tier_wait_ms, target_max_tier=2)
    unp = Nmr2LiveUnpacker(init_bytes)

    link_free_ms = 0.0
    latencies_ms: list[float] = []
    stalls = 0
    max_stall_ms = 0.0
    decoded_chunks: list[np.ndarray] = []

    for idx, blob in enumerate(chunks):
        emit_ms = idx * chunk_interval_ms
        deadline_ms = emit_ms + prof.playout_budget_ms
        tracks = split_chunk_progressive_tracks(blob, channels=16)

        # 1. Tier 0 Base (reliable high-priority QUIC stream; preempts droppable tiers)
        base_bytes = tracks.tier0_base
        n_pkts_0 = max(1, math.ceil(len(base_bytes) / MTU_PAYLOAD_BYTES))
        base_done_ms = emit_ms
        for p_i in range(n_pkts_0):
            pkt_b = min(MTU_PAYLOAD_BYTES, len(base_bytes) - p_i * MTU_PAYLOAD_BYTES)
            tx_start = max(emit_ms, link_free_ms)
            tx_ms = pkt_b / bytes_per_ms
            link_free_ms = tx_start + tx_ms
            arr_ms = link_free_ms + _sample_one_way_ms(prof, rng)
            retrans = 0
            while loss.is_lost() and retrans < 5:
                retrans += 1
                # QUIC per-stream fast recovery (1.1x RTT, no cross-stream HoL blocking)
                tx_start = max(link_free_ms, arr_ms + prof.rtt_ms * (1.1 if retrans == 1 else 1.5))
                link_free_ms = tx_start + tx_ms
                arr_ms = link_free_ms + _sample_one_way_ms(prof, rng)
            base_done_ms = max(base_done_ms, arr_ms)

        obj0 = MoqObject(
            track_id=MOQ_TRACK_TIER0_BASE,
            subtype=1 if tracks.is_progressive else 0,
            group_id=idx // 3,
            object_id=idx,
            payload=base_bytes,
        )
        emitted = reasm.ingest(obj0, now_ms=base_done_ms)

        # 2. Tier 1 Mid & Tier 2 Detail (droppable QUIC streams: sent only if fitting playout deadline & zero loss)
        if emitted is None and tracks.is_progressive and base_done_ms < deadline_ms:
            tier_deadline = deadline_ms
            for track_id, t_bytes in (
                (MOQ_TRACK_TIER1_MID, tracks.tier1_mid),
                (MOQ_TRACK_TIER2_DETAIL, tracks.tier2_detail),
            ):
                if not t_bytes or emitted is not None:
                    continue
                est_tx_ms = len(t_bytes) / bytes_per_ms
                # Congestion-aware proactive drop at sender if tier cannot beat playout deadline
                if max(emit_ms, link_free_ms) + est_tx_ms + 0.5 * prof.rtt_ms > tier_deadline:
                    continue
                n_pkts = max(1, math.ceil(len(t_bytes) / MTU_PAYLOAD_BYTES))
                tier_lost = False
                tier_done_ms = emit_ms
                for p_i in range(n_pkts):
                    pkt_b = min(MTU_PAYLOAD_BYTES, len(t_bytes) - p_i * MTU_PAYLOAD_BYTES)
                    tx_start = max(emit_ms, link_free_ms)
                    tx_ms = pkt_b / bytes_per_ms
                    link_free_ms = tx_start + tx_ms
                    arr_ms = link_free_ms + _sample_one_way_ms(prof, rng)
                    if loss.is_lost():
                        tier_lost = True
                        break
                    tier_done_ms = max(tier_done_ms, arr_ms)
                if not tier_lost and tier_done_ms <= tier_deadline:
                    emitted = reasm.ingest(
                        MoqObject(
                            track_id=track_id,
                            subtype=1,
                            group_id=idx // 3,
                            object_id=idx,
                            payload=t_bytes,
                        ),
                        now_ms=tier_done_ms,
                    )

        if emitted is None:
            flush_t = max(base_done_ms, min(deadline_ms, base_done_ms + 15.0))
            flushed = reasm.flush_ready(now_ms=flush_t, force=True)
            assert len(flushed) == 1
            emitted = flushed[0]

        lat_ms = emitted.emit_ms - emit_ms
        latencies_ms.append(lat_ms)
        if lat_ms > prof.playout_budget_ms:
            stalls += 1
            max_stall_ms = max(max_stall_ms, lat_ms - prof.playout_budget_ms)

        # Decode actual reassembled chunk through real C99 Nmr2LiveUnpacker
        z_chunk = unp.decode_chunk(emitted.chunk_bytes)
        decoded_chunks.append(z_chunk)

    lat_rec = np.concatenate(decoded_chunks, axis=2)
    metrics = compute_latent_metrics(lat_ref, lat_rec)

    # Unreliable QUIC datagram steering (matched 1-way client->server arrival;
    # fixed-interval client resend without TCP exponential RTO backoff)
    s_rng = steer_rng if steer_rng is not None else rng
    steer_loss = _GilbertElliottLoss(prof.loss_rate, prof.mean_burst_pkts, s_rng)
    steer_lats: list[float] = []
    for _ in range(200):
        lat = _sample_one_way_ms(prof, s_rng)
        tries = 0
        while steer_loss.is_lost() and tries < 4:
            tries += 1
            lat += 1.1 * prof.rtt_ms
        steer_lats.append(lat)

    n_tot = max(1, len(chunks))
    return {
        "stall_rate_pct": round(100.0 * stalls / n_tot, 2),
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 1),
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 1),
        "max_stall_ms": round(max_stall_ms, 1),
        "tier0_pct": round(100.0 * reasm.tier_counts[0] / n_tot, 1),
        "tier1_pct": round(100.0 * reasm.tier_counts[1] / n_tot, 1),
        "tier2_pct": round(100.0 * reasm.tier_counts[2] / n_tot, 1),
        "psnr_db": round(float(metrics["weighted_latent_psnr_db"]), 3),
        "ssim": round(float(metrics["weighted_latent_ssim"]), 4),
        "steer_p50_ms": round(float(np.percentile(steer_lats, 50)), 1),
        "steer_p95_ms": round(float(np.percentile(steer_lats, 95)), 1),
    }


def run_benchmark(
    demos_dir: Path = DEFAULT_DEMOS_DIR,
    *,
    quality: int = 5,
    seeds: int = 3,
) -> dict[str, Any]:
    files = sorted(Path(demos_dir).glob("*.nmrl"))
    if not files:
        raise FileNotFoundError(f"No .nmrl files found in {demos_dir}")

    # Pre-pack each demo once with Nmr2LivePacker(progressive=True)
    prepared: list[tuple[str, np.ndarray, bytes, list[bytes], float, float]] = []
    for p in files:
        lat_ref, hdr, _ = unpack_nmrl(p.read_bytes())
        packer = Nmr2LivePacker(
            rgb_size=(hdr.rgb_width, hdr.rgb_height),
            fps_num=hdr.fps_num,
            fps_den=hdr.fps_den,
            quality=quality,
            prompt=hdr.prompt,
            progressive=True,
        )
        chunks = packer.push_block(lat_ref)
        init_bytes = packer.stream_init_bytes()
        # 4 RGB frames per latent chunk => chunk cadence = 4000 / fps ms (250 ms at 16 fps)
        chunk_interval_ms = 4000.0 / max(1.0, hdr.fps)
        full_rec, _, _ = unpack_nmrl(packer.finalize_nmrl())
        full_psnr = float(compute_latent_metrics(lat_ref, full_rec)["weighted_latent_psnr_db"])
        prepared.append((p.name, lat_ref, init_bytes, chunks, chunk_interval_ms, full_psnr))

    profile_summaries: dict[str, Any] = {}
    for p_idx, prof in enumerate(PROFILES):
        http_runs: list[dict[str, Any]] = []
        moq_runs: list[dict[str, Any]] = []
        for s in range(seeds):
            for c_idx, (_, lat_ref, init_bytes, chunks, chunk_interval_ms, _) in enumerate(prepared):
                seed = 20263200 + p_idx * 1000 + s * 100 + c_idx
                steer_seed = seed + 500000
                http_runs.append(
                    _simulate_http_tcp(
                        chunks,
                        chunk_interval_ms,
                        prof,
                        np.random.default_rng(seed),
                        steer_rng=np.random.default_rng(steer_seed),
                    )
                )
                moq_runs.append(
                    _simulate_moq_progressive(
                        chunks,
                        init_bytes,
                        lat_ref,
                        chunk_interval_ms,
                        prof,
                        np.random.default_rng(seed),
                        steer_rng=np.random.default_rng(steer_seed),
                    )
                )

        def _mean(rows: list[dict[str, Any]], k: str, nd: int = 2) -> float:
            return round(float(np.mean([r[k] for r in rows])), nd)

        profile_summaries[prof.name] = {
            "profile": {
                "bw_kbps": prof.bw_kbps,
                "rtt_ms": prof.rtt_ms,
                "loss_pct": round(prof.loss_rate * 100.0, 2),
                "mean_burst_pkts": prof.mean_burst_pkts,
            },
            "http_tcp": {
                "stall_rate_pct": _mean(http_runs, "stall_rate_pct", 2),
                "mean_latency_ms": _mean(http_runs, "mean_latency_ms", 1),
                "p95_latency_ms": _mean(http_runs, "p95_latency_ms", 1),
                "max_stall_ms": _mean(http_runs, "max_stall_ms", 1),
                "steer_p50_ms": _mean(http_runs, "steer_p50_ms", 1),
                "steer_p95_ms": _mean(http_runs, "steer_p95_ms", 1),
            },
            "moq_progressive": {
                "stall_rate_pct": _mean(moq_runs, "stall_rate_pct", 2),
                "mean_latency_ms": _mean(moq_runs, "mean_latency_ms", 1),
                "p95_latency_ms": _mean(moq_runs, "p95_latency_ms", 1),
                "max_stall_ms": _mean(moq_runs, "max_stall_ms", 1),
                "tier0_pct": _mean(moq_runs, "tier0_pct", 1),
                "tier1_pct": _mean(moq_runs, "tier1_pct", 1),
                "tier2_pct": _mean(moq_runs, "tier2_pct", 1),
                "psnr_db": _mean(moq_runs, "psnr_db", 3),
                "ssim": _mean(moq_runs, "ssim", 4),
                "steer_p50_ms": _mean(moq_runs, "steer_p50_ms", 1),
                "steer_p95_ms": _mean(moq_runs, "steer_p95_ms", 1),
            },
        }

    return {
        "n_clips": len(prepared),
        "quality": quality,
        "seeds": seeds,
        "full_lossless_psnr_db": round(float(np.mean([x[5] for x in prepared])), 3),
        "profiles": profile_summaries,
    }


def _print_report(res: dict[str, Any]) -> None:
    print(
        f"=== NMR2.5 MoQ Progressive vs. HTTP/TCP Chunked (Q{res['quality']}, "
        f"{res['n_clips']} clips x {res['seeds']} seeds; Lossless Q{res['quality']} PSNR={res['full_lossless_psnr_db']:.2f} dB) ==="
    )
    hdr = (
        f"{'Profile':<15} {'BW/Loss':<12} | "
        f"{'HTTP Stall%':>11} {'HTTP P95ms':>10} {'HTTP Steer':>10} | "
        f"{'MoQ Stall%':>10} {'MoQ P95ms':>9} {'T0/T1/T2%':>13} {'MoQ PSNR':>9} {'MoQ Steer':>9}"
    )
    print("\n" + hdr)
    print("-" * len(hdr))
    for name, row in res["profiles"].items():
        p = row["profile"]
        h = row["http_tcp"]
        m = row["moq_progressive"]
        tiers = f"{m['tier0_pct']:.0f}/{m['tier1_pct']:.0f}/{m['tier2_pct']:.0f}"
        print(
            f"{name:<15} {int(p['bw_kbps'])}k/{p['loss_pct']:.1f}%".ljust(28)
            + f" | {h['stall_rate_pct']:>10.1f}% {h['p95_latency_ms']:>9.1f} {h['steer_p50_ms']:>9.1f}ms"
            + f" | {m['stall_rate_pct']:>9.1f}% {m['p95_latency_ms']:>8.1f} {tiers:>13} {m['psnr_db']:>8.2f} {m['steer_p50_ms']:>8.1f}ms"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark NMR2.5 MoQ progressive tier-dropping vs. HTTP/TCP stalling.")
    parser.add_argument("--demos-dir", type=Path, default=DEFAULT_DEMOS_DIR)
    parser.add_argument("--quality", type=int, default=5, choices=(1, 2, 3, 4, 5))
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    res = run_benchmark(args.demos_dir, quality=args.quality, seeds=args.seeds)
    _print_report(res)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON to {args.out}")


if __name__ == "__main__":
    main()
