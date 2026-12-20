"""Benchmark scripts, PSNR/BD-rate metrics, and baseline guardrail tests."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from conftest import _FakeEnhancer
from nmr_live.codec import pack_nmrl, unpack_nmrl
from nmr_live.paths import LIGHTVAE_CACHE_DIR


def test_benchmarks_module_and_runtime_state_cache(tmp_path):
    if not (LIGHTVAE_CACHE_DIR / "lighttaew2_1_v2.safetensors").is_file():
        pytest.skip("lighttaew2_1_v2.safetensors not cached")
    import json
    from nmr_live.benchmarks import benchmark_stream_vs_pixel_codecs
    from nmr_live.player import _RuntimeState

    rng = np.random.default_rng(77)
    z = rng.normal(0.0, 0.7, size=(1, 16, 4, 16, 16)).astype(np.float32)
    clip = tmp_path / "bench_demo.nmrl"
    clip.write_bytes(pack_nmrl(z, rgb_size=(128, 128), n_rgb_frames=13, fps_num=16, quality=5, prompt="bench"))

    entry = benchmark_stream_vs_pixel_codecs(clip, include_pixel_codecs=False)
    assert entry["name"] == "bench_demo.nmrl"
    assert set(entry["nmr2_tiers"].keys()) == {"Q1", "Q3", "Q5"}
    assert entry["nmr2_tiers"]["Q1"]["bytes"] < entry["nmr2_tiers"]["Q3"]["bytes"] < entry["nmr2_tiers"]["Q5"]["bytes"]
    assert entry["mlx_1x_fps"] > 0 and entry["mlx_2x_cas_fps"] > 0
    assert entry["mlx_2x_resolution"] == "256x256"

    # Pre-seed benchmarks.json and verify _RuntimeState.get_benchmarks loads fast without recomputing
    bench_json = tmp_path / "benchmarks.json"
    bench_json.write_text(json.dumps({"schema_version": 1, "hardware": "test", "decoder": "lighttae", "clips": [entry]}))
    rt = _RuntimeState(tmp_path)
    out = rt.get_benchmarks(refresh=False)
    assert len(out["clips"]) == 1
    assert out["clips"][0]["name"] == "bench_demo.nmrl"
    assert out["clips"][0]["title"] == "Bench Demo"


def _load_bench_codec_cpu_module():
    import importlib.util

    script_path = Path(__file__).resolve().parent.parent / "scripts" / "bench_codec_cpu.py"
    spec = importlib.util.spec_from_file_location("bench_codec_cpu", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_metrics_math_identical_degraded_edges_motion_and_drift():
    import cv2
    from nmr_live.metrics import (
        compute_latent_metrics,
        spatial_edge_retention,
        stratify_motion_and_chunks,
        temporal_diff_psnr,
        weighted_latent_mse_psnr,
        weighted_latent_ssim,
    )

    rng = np.random.default_rng(2026)
    # Textured latent with static top half (rows 0..15) and moving bottom half (rows 16..31)
    c, t, h, w = 16, 5, 32, 32
    ref = np.zeros((1, c, t, h, w), dtype=np.float32)
    ys, xs = np.meshgrid(np.linspace(0.0, 4.0 * math.pi, h), np.linspace(0.0, 4.0 * math.pi, w), indexing="ij")
    for ci in range(c):
        base = (np.sin(xs + 0.3 * ci) * np.cos(ys) + 0.5 * np.sin(3.0 * xs)).astype(np.float32)
        for ti in range(t):
            frame = base.copy()
            # Strong motion in bottom half only
            frame[16:, :] = np.roll(base[16:, :], shift=3 * ti, axis=1) + 0.6 * ti * ((ci % 2) * 2 - 1)
            ref[0, ci, ti] = frame

    # 1. Identical tensors -> exact perfection
    m_id = compute_latent_metrics(ref, ref)
    assert m_id["weighted_latent_mse"] == 0.0
    assert m_id["weighted_latent_psnr_db"] == 99.0
    assert m_id["weighted_latent_ssim"] == pytest.approx(1.0, abs=1e-9)
    assert m_id["edge_retention"] == pytest.approx(1.0, abs=1e-9)
    assert m_id["edge_fidelity"] == pytest.approx(1.0, abs=1e-9)
    assert m_id["edge_grad_psnr_db"] == 99.0
    assert m_id["temporal_diff_psnr_db"] == 99.0
    assert m_id["i_to_p_drop_db"] == 0.0
    assert m_id["p_drift_db"] == 0.0
    assert m_id["regular_p_drift_db"] == 0.0
    assert m_id["worst_regular_p_drift_db"] == 0.0
    assert m_id["motion_vs_static_drop_db"] == 0.0

    # 2. Spatially blurred reconstruction -> edge retention & SSIM drop clearly
    blurred = ref.copy()
    for ci in range(c):
        for ti in range(t):
            blurred[0, ci, ti] = cv2.GaussianBlur(ref[0, ci, ti], (7, 7), sigmaX=2.0)
    assert spatial_edge_retention(ref, blurred) < 0.75
    assert weighted_latent_ssim(ref, blurred) < 0.95
    _, psnr_blur = weighted_latent_mse_psnr(ref, blurred)
    assert psnr_blur < 40.0

    # 3. Motion-vs-static stratification & I-vs-P / P-drift
    degraded = ref.copy()
    # Chunk 0 (I-chunk): tiny noise; P-chunks: larger noise growing over time and concentrated in high-motion bottom half
    degraded[:, :, 0] += rng.normal(0.0, 0.01, size=(1, c, h, w)).astype(np.float32)
    for ti in range(1, t):
        scale = 0.03 * ti
        degraded[:, :, ti, :16, :] += rng.normal(0.0, 0.02, size=(1, c, 16, w)).astype(np.float32)
        degraded[:, :, ti, 16:, :] += rng.normal(0.0, scale * 3.0, size=(1, c, 16, w)).astype(np.float32)

    strat = stratify_motion_and_chunks(ref, degraded)
    assert strat["i_chunk_psnr_db"] > strat["p_chunk_psnr_db"]
    assert strat["i_to_p_drop_db"] > 5.0
    assert strat["first_p_psnr_db"] > strat["last_p_psnr_db"]
    assert strat["p_drift_db"] > 1.0
    assert strat["static_block_psnr_db"] > strat["high_motion_block_psnr_db"]
    assert strat["motion_vs_static_drop_db"] > 3.0
    assert strat["static_block_temporal_psnr_db"] > strat["high_motion_temporal_psnr_db"]
    assert temporal_diff_psnr(ref, degraded) < 40.0

    # 4. Single-chunk (T == 1) returns None for temporal/P-chunk fields without crashing
    m_one = compute_latent_metrics(ref[:, :, :1], degraded[:, :, :1])
    assert m_one["i_chunk_psnr_db"] is not None
    assert m_one["temporal_diff_psnr_db"] is None
    assert m_one["p_chunk_psnr_db"] is None
    assert m_one["regular_p_drift_db"] is None
    assert m_one["worst_regular_p_drift_db"] is None
    assert m_one["high_motion_block_psnr_db"] is None


def test_metrics_edge_overshoot_key_p_drift_and_rounding():
    from nmr_live.metrics import (
        compute_latent_metrics,
        edge_grad_psnr_db,
        round_metrics,
        spatial_edge_retention,
        stratify_motion_and_chunks,
    )

    # 1. Noise (sigma=0.15), 8x8 blocking (+-0.15), and broken 1-chunk live stream vs healthy Q1 encode
    demos_dir = Path(__file__).resolve().parent.parent / "assets" / "demos"
    lat_ref, hdr, _ = unpack_nmrl((demos_dir / "alpine_lake.nmrl").read_bytes())
    pkt_q1 = pack_nmrl(
        lat_ref,
        rgb_size=(hdr.rgb_width, hdr.rgb_height),
        n_rgb_frames=hdr.n_rgb_frames,
        fps_num=hdr.fps_num,
        fps_den=hdr.fps_den,
        quality=1,
        prompt=hdr.prompt,
        metadata=hdr.metadata,
        version=2,
    )
    lat_q1, _, _ = unpack_nmrl(pkt_q1)
    m_q1 = compute_latent_metrics(lat_ref, lat_q1)

    rng = np.random.default_rng(42)
    noisy = lat_ref + rng.normal(0.0, 0.15, size=lat_ref.shape).astype(np.float32)
    m_noisy = compute_latent_metrics(lat_ref, noisy)
    assert m_noisy["edge_retention"] > 1.0
    assert m_noisy["edge_grad_psnr_db"] < m_q1["edge_grad_psnr_db"]
    assert edge_grad_psnr_db(lat_ref, noisy) == pytest.approx(m_noisy["edge_grad_psnr_db"], abs=1e-9)

    # 8x8 checkerboard blocking (+-0.15) inflates unsigned edge_retention > 1.0 on ref
    # and raises edge_retention on Q1 while strictly degrading edge_grad_psnr_db below healthy Q1
    _, _, _, h, w = lat_ref.shape
    by = (np.arange(h) // 8)[:, None]
    bx = (np.arange(w) // 8)[None, :]
    block_pattern = np.where(((by + bx) % 2) == 0, 0.15, -0.15).astype(np.float32)
    blocked_ref = lat_ref + block_pattern[None, None, None, :, :]
    m_blocked_ref = compute_latent_metrics(lat_ref, blocked_ref)
    assert m_blocked_ref["edge_retention"] > 1.0
    assert m_blocked_ref["edge_fidelity"] < 1.0
    assert m_blocked_ref["edge_grad_psnr_db"] < 40.0

    blocked_q1 = lat_q1 + block_pattern[None, None, None, :, :]
    m_blocked_q1 = compute_latent_metrics(lat_ref, blocked_q1)
    assert m_blocked_q1["edge_retention"] > m_q1["edge_retention"]
    assert m_blocked_q1["edge_grad_psnr_db"] < m_q1["edge_grad_psnr_db"]

    # Overshoot edge_fidelity clamping: edge_retention=1.15 -> 0.85, extreme overshoot -> clamped to 0.0
    extreme = lat_ref + rng.normal(0.0, 2.5, size=lat_ref.shape).astype(np.float32)
    m_extreme = compute_latent_metrics(lat_ref, extreme)
    assert m_extreme["edge_retention"] > 2.0
    assert m_extreme["edge_fidelity"] == 0.0

    # Broken 1-chunk live stream (wrong chunk decoded / corrupted residual) scores strictly worse on edge_grad_psnr_db
    broken_1chunk = np.roll(lat_q1[:, :, :1], shift=4, axis=4)
    m_q1_1chunk = compute_latent_metrics(lat_ref[:, :, :1], lat_q1[:, :, :1])
    m_broken = compute_latent_metrics(lat_ref[:, :, :1], broken_1chunk)
    assert m_broken["edge_grad_psnr_db"] < m_q1_1chunk["edge_grad_psnr_db"]
    assert spatial_edge_retention(lat_ref[:, :, :1], lat_q1[:, :, :1]) == pytest.approx(
        m_q1_1chunk["edge_retention"], abs=1e-9
    )

    # 2. Key-P-excluded regular_p_drift_db and worst_regular_p_drift_db on synthetic T=13 stream
    t_len = 13
    ref_seq = rng.normal(0.0, 1.0, size=(1, 16, t_len, 16, 16)).astype(np.float32)
    rec_seq = ref_seq.copy()
    # Chunk 0 (I) and periodic Key-P chunks (6, 12) have low error; regular P-chunks drift worse over time
    rec_seq[:, :, 0] += rng.normal(0.0, 0.02, size=(1, 16, 16, 16)).astype(np.float32)
    for ti in range(1, t_len):
        if ti in (6, 12):
            sigma = 0.015
        elif ti == 5:
            sigma = 0.14  # worst intra-GOP regular P before Key-P refresh at t=6
        else:
            sigma = 0.04 + 0.006 * ti
        rec_seq[:, :, ti] += rng.normal(0.0, sigma, size=(1, 16, 16, 16)).astype(np.float32)

    strat_raw = stratify_motion_and_chunks(ref_seq, rec_seq)
    assert strat_raw["p_drift_db"] < -1.0  # skewed negative by Key-P at t=12

    strat_kp = stratify_motion_and_chunks(ref_seq, rec_seq, key_p_interval=6)
    assert strat_kp["p_drift_db"] == pytest.approx(strat_raw["p_drift_db"], abs=1e-9)
    assert strat_kp["regular_p_drift_db"] > 1.0
    assert strat_kp["worst_regular_p_drift_db"] > strat_kp["regular_p_drift_db"]

    strat_ref = stratify_motion_and_chunks(ref_seq, rec_seq, refresh_indices=[0, 6, 12])
    assert strat_ref["regular_p_drift_db"] == pytest.approx(strat_kp["regular_p_drift_db"], abs=1e-9)
    assert strat_ref["worst_regular_p_drift_db"] == pytest.approx(strat_kp["worst_regular_p_drift_db"], abs=1e-9)

    # 3. round_metrics precision: edge_fidelity -> 4 decimals; edge_grad_psnr_db & regular-P drifts -> 3 decimals
    rounded = round_metrics(
        {
            "weighted_latent_mse": 0.12345678,
            "weighted_latent_ssim": 0.987654,
            "edge_retention": 0.912345,
            "edge_fidelity": 0.912345,
            "edge_grad_psnr_db": 35.12345,
            "regular_p_drift_db": 0.65432,
            "worst_regular_p_drift_db": 0.87654,
        }
    )
    assert rounded["weighted_latent_mse"] == 0.123457
    assert rounded["weighted_latent_ssim"] == 0.9877
    assert rounded["edge_retention"] == 0.9123
    assert rounded["edge_fidelity"] == 0.9123
    assert rounded["edge_grad_psnr_db"] == 35.123
    assert rounded["regular_p_drift_db"] == 0.654
    assert rounded["worst_regular_p_drift_db"] == 0.877


def test_metrics_bd_rate_and_bd_psnr_signs_and_accuracy():
    from nmr_live.metrics import bd_psnr, bd_rate, compute_bd_metrics

    rates_ref = [100.0, 350.0, 900.0]
    psnrs_ref = [33.0, 39.5, 48.0]

    # Identical curves -> 0% BD-Rate and 0 dB BD-PSNR
    same = compute_bd_metrics(rates_ref, psnrs_ref, rates_ref, psnrs_ref)
    assert same["bd_rate_pct"] == pytest.approx(0.0, abs=1e-6)
    assert same["bd_psnr_db"] == pytest.approx(0.0, abs=1e-6)

    # 20% bitrate savings at identical PSNR -> BD-Rate == -20%, BD-PSNR > 0
    rates_better = [r * 0.80 for r in rates_ref]
    better = compute_bd_metrics(rates_ref, psnrs_ref, rates_better, psnrs_ref)
    assert better["bd_rate_pct"] == pytest.approx(-20.0, abs=1e-3)
    assert better["bd_psnr_db"] > 0.5

    # 25% bitrate regression at identical PSNR -> BD-Rate == +25%, BD-PSNR < 0
    rates_worse = [r * 1.25 for r in rates_ref]
    worse = compute_bd_metrics(rates_ref, psnrs_ref, rates_worse, psnrs_ref)
    assert worse["bd_rate_pct"] == pytest.approx(25.0, abs=1e-3)
    assert worse["bd_psnr_db"] < -0.5

    # +1.5 dB quality gain at identical bitrates -> BD-PSNR == +1.5 dB, BD-Rate < 0
    psnrs_higher = [p + 1.5 for p in psnrs_ref]
    assert bd_psnr(rates_ref, psnrs_ref, rates_ref, psnrs_higher) == pytest.approx(1.5, abs=1e-3)
    assert bd_rate(rates_ref, psnrs_ref, rates_ref, psnrs_higher) < -5.0

    # Non-overlapping PSNR curves -> BD-Rate returns None cleanly
    assert bd_rate(rates_ref, psnrs_ref, rates_ref, [10.0, 15.0, 20.0]) is None


def test_bench_codec_cpu_schema_determinism_and_baseline_guardrails(tmp_path):
    import json

    bench_mod = _load_bench_codec_cpu_module()
    demos_dir = Path(__file__).resolve().parent.parent / "assets" / "demos"
    baseline_path = demos_dir / "cpu_baseline.json"
    assert baseline_path.is_file(), "assets/demos/cpu_baseline.json must be committed"

    # 1. Determinism & CLI gating on a tiny synthetic clip dir (fast)
    rng = np.random.default_rng(314)
    z = rng.normal(0.0, 0.7, size=(1, 16, 4, 16, 24)).astype(np.float32)
    synth_dir = tmp_path / "synth"
    synth_dir.mkdir()
    (synth_dir / "tiny.nmrl").write_bytes(
        pack_nmrl(z, rgb_size=(192, 128), n_rgb_frames=13, fps_num=16, quality=5, prompt="tiny", version=2)
    )
    r1 = bench_mod.benchmark_demos_cpu(synth_dir, tiers=(1, 3, 5))
    r2 = bench_mod.benchmark_demos_cpu(synth_dir, tiers=(1, 3, 5))
    assert r1["summary"]["all_audits_ok"] is True
    for tk in ("Q1", "Q3", "Q5"):
        for det_key in (
            "bytes",
            "kbps",
            "weighted_latent_mse",
            "weighted_latent_psnr_db",
            "weighted_latent_ssim",
            "edge_retention",
            "edge_fidelity",
            "edge_grad_psnr_db",
            "temporal_diff_psnr_db",
            "i_chunk_psnr_db",
            "p_chunk_psnr_db",
            "regular_p_drift_db",
            "worst_regular_p_drift_db",
            "static_block_psnr_db",
            "high_motion_block_psnr_db",
            "high_motion_temporal_psnr_db",
            "audit_ok",
        ):
            assert r1["clips"][0]["tiers"][tk][det_key] == r2["clips"][0]["tiers"][tk][det_key]

    # Matching baseline -> exit 0; synthetic regressed baseline -> exit 1
    synth_base = tmp_path / "synth_base.json"
    synth_base.write_text(json.dumps(r1), encoding="utf-8")
    assert bench_mod.main(["--demos-dir", str(synth_dir), "--baseline", str(synth_base), "--fail-on-regression"]) == 0

    regressed = json.loads(synth_base.read_text(encoding="utf-8"))
    for tk in ("Q1", "Q3", "Q5"):
        regressed["clips"][0]["tiers"][tk]["kbps"] *= 0.8
    reg_path = tmp_path / "synth_regressed.json"
    reg_path.write_text(json.dumps(regressed), encoding="utf-8")
    assert bench_mod.main(["--demos-dir", str(synth_dir), "--baseline", str(reg_path), "--fail-on-regression"]) == 1

    # 2. Full 6-demo CPU guardrail check against committed assets/demos/cpu_baseline.json
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    current = bench_mod.benchmark_demos_cpu(demos_dir, tiers=(1, 3, 5))
    assert current["summary"]["n_clips"] == 6
    assert current["summary"]["all_audits_ok"] is True
    assert current["summary"]["latency_bounds_ok"] is True

    comp = bench_mod.compare_against_baseline(current, baseline)
    assert comp["n_compared"] == 6
    assert comp["passed"] is True, f"CPU baseline regressions: {comp['regressions']}"
    assert abs(comp["mean_bd_rate_pct"]) < 0.1
    assert abs(comp["mean_bd_psnr_db"]) < 0.01

    # Perceptual & temporal ordering guardrails across tiers
    s = current["summary"]
    assert s["mean_q1_weighted_psnr_db"] < s["mean_q3_weighted_psnr_db"] < s["mean_q5_weighted_psnr_db"]
    assert s["mean_q1_weighted_ssim"] < s["mean_q3_weighted_ssim"] < s["mean_q5_weighted_ssim"]
    assert s["mean_q1_edge_retention"] < s["mean_q3_edge_retention"] < s["mean_q5_edge_retention"]
    assert s["mean_q1_edge_fidelity"] < s["mean_q3_edge_fidelity"] < s["mean_q5_edge_fidelity"]
    assert s["mean_q1_edge_grad_psnr_db"] < s["mean_q3_edge_grad_psnr_db"] < s["mean_q5_edge_grad_psnr_db"]
    assert s["mean_q1_weighted_ssim"] > 0.80
    assert s["mean_q1_edge_retention"] > 0.70
    assert s["mean_q1_temporal_diff_psnr_db"] > 30.0

    # Key-P-excluded regular-P drift on bioluminescent_waves.nmrl (T=13, Key-P at chunks 3, 6, 9, 12)
    bio_clip = next(c for c in current["clips"] if c["name"] == "bioluminescent_waves.nmrl")
    assert bio_clip["tiers"]["Q3"]["p_drift_db"] < -1.0
    assert bio_clip["tiers"]["Q3"]["regular_p_drift_db"] > 0.0
    assert bio_clip["tiers"]["Q3"]["worst_regular_p_drift_db"] > 0.2
    assert bio_clip["tiers"]["Q3"]["worst_regular_p_drift_db"] >= bio_clip["tiers"]["Q3"]["regular_p_drift_db"]
    assert s["mean_q3_regular_p_drift_db"] > 0.3
    assert s["mean_q5_regular_p_drift_db"] > 0.1


def test_compare_against_baseline_hardened_guardrails_and_legacy_compat():
    import copy
    import json

    bench_mod = _load_bench_codec_cpu_module()
    demos_dir = Path(__file__).resolve().parent.parent / "assets" / "demos"
    baseline = json.loads((demos_dir / "cpu_baseline.json").read_text(encoding="utf-8"))

    # Identical baseline passes
    assert bench_mod.compare_against_baseline(baseline, baseline)["passed"] is True

    # 1. Edge overshoot above 1.0 fails guardrail
    cand_overshoot = copy.deepcopy(baseline)
    cand_overshoot["clips"][0]["tiers"]["Q5"]["edge_retention"] = 1.03
    comp_os = bench_mod.compare_against_baseline(cand_overshoot, baseline)
    assert comp_os["passed"] is False
    assert any("edge_retention overshot" in msg for msg in comp_os["regressions"])

    # 2. edge_fidelity drop fails guardrail
    cand_fid = copy.deepcopy(baseline)
    cand_fid["clips"][0]["tiers"]["Q3"]["edge_fidelity"] -= 0.02
    comp_fid = bench_mod.compare_against_baseline(cand_fid, baseline)
    assert comp_fid["passed"] is False
    assert any("edge_fidelity" in msg for msg in comp_fid["regressions"])

    # 3. edge_grad_psnr_db drop > 0.1 dB fails guardrail
    cand_grad = copy.deepcopy(baseline)
    cand_grad["clips"][0]["tiers"]["Q3"]["edge_grad_psnr_db"] -= 0.25
    comp_grad = bench_mod.compare_against_baseline(cand_grad, baseline)
    assert comp_grad["passed"] is False
    assert any("edge_grad_psnr_db" in msg for msg in comp_grad["regressions"])

    # 4. high_motion_temporal_psnr_db drop > 0.1 dB fails guardrail
    cand_hm_td = copy.deepcopy(baseline)
    cand_hm_td["clips"][0]["tiers"]["Q1"]["high_motion_temporal_psnr_db"] -= 0.15
    comp_hm_td = bench_mod.compare_against_baseline(cand_hm_td, baseline)
    assert comp_hm_td["passed"] is False
    assert any("high_motion_temporal_psnr_db" in msg for msg in comp_hm_td["regressions"])

    # 5. regular_p_drift_db increase > 0.1 dB fails guardrail
    cand_drift = copy.deepcopy(baseline)
    cand_drift["clips"][0]["tiers"]["Q3"]["regular_p_drift_db"] += 0.2
    comp_drift = bench_mod.compare_against_baseline(cand_drift, baseline)
    assert comp_drift["passed"] is False
    assert any("regular_p_drift_db" in msg for msg in comp_drift["regressions"])

    # 6. Older baseline lacking new metric keys degrades cleanly while still gating overshoot and high_motion_temporal_psnr_db
    legacy_base = copy.deepcopy(baseline)
    for clip in legacy_base["clips"]:
        for tier in clip["tiers"].values():
            for new_key in ("edge_fidelity", "edge_grad_psnr_db", "regular_p_drift_db", "worst_regular_p_drift_db"):
                tier.pop(new_key, None)

    comp_legacy_ok = bench_mod.compare_against_baseline(baseline, legacy_base)
    assert comp_legacy_ok["passed"] is True

    comp_legacy_os = bench_mod.compare_against_baseline(cand_overshoot, legacy_base)
    assert comp_legacy_os["passed"] is False
    assert any("edge_retention overshot" in msg for msg in comp_legacy_os["regressions"])

    comp_legacy_hm = bench_mod.compare_against_baseline(cand_hm_td, legacy_base)
    assert comp_legacy_hm["passed"] is False
    assert any("high_motion_temporal_psnr_db" in msg for msg in comp_legacy_hm["regressions"])


def test_benchmarks_q5_repack_real_psnr_and_demos_json_parity(tmp_path, monkeypatch):
    import json
    from nmr_live import player as player_mod
    from nmr_live.benchmarks import benchmark_stream_vs_pixel_codecs, refresh_benchmarks_cpu
    from nmr_live.player import _RuntimeState

    # 1. Verify benchmark_stream_vs_pixel_codecs measures repacked Q5 size & real decoded PSNR (not hardcoded 99.0)
    class _LinearFakeDecoder:
        def reset_state(self) -> None:
            pass

        def decode_chunk(self, chunk: np.ndarray) -> np.ndarray:
            # Deterministic mapping from latent chunk (C, H, W) or (1, C, H, W) -> 4 RGB frames (4, H*8, W*8, 3)
            # Sensitive to quantization noise so repacked Q5 yields finite real PSNR != 99.0.
            arr = chunk[0] if chunk.ndim == 4 else chunk
            c_mean = np.mean(arr[:3], axis=0)
            rgb = np.clip((c_mean + 2.0) * 60.0, 0.0, 255.0).astype(np.uint8)
            frame = np.stack([rgb, np.roll(rgb, 1, axis=0), np.roll(rgb, 1, axis=1)], axis=-1)
            frame = np.repeat(np.repeat(frame, 8, axis=0), 8, axis=1)
            return np.repeat(frame[None, ...], 4, axis=0)

    rng = np.random.default_rng(707)
    z = rng.normal(0.0, 0.7, size=(1, 16, 4, 16, 16)).astype(np.float32)
    clip = tmp_path / "q5_check.nmrl"
    raw_pkt = pack_nmrl(z, rgb_size=(128, 128), n_rgb_frames=13, fps_num=16, quality=5, prompt="q5-check", version=2)
    clip.write_bytes(raw_pkt)

    entry = benchmark_stream_vs_pixel_codecs(
        clip,
        decoder=_LinearFakeDecoder(),
        enhancer_fast=_FakeEnhancer(),
        include_pixel_codecs=False,
    )
    assert set(entry["nmr2_tiers"].keys()) == {"Q1", "Q3", "Q5"}
    # Re-verify Q5 bytes match live pack_nmrl on unpacked latents and PSNR is real (not hardcoded 99.0)
    lat_ref, hdr, _ = unpack_nmrl(raw_pkt)
    repacked_q5 = pack_nmrl(
        lat_ref,
        rgb_size=(hdr.rgb_width, hdr.rgb_height),
        n_rgb_frames=hdr.n_rgb_frames,
        fps_num=hdr.fps_num,
        fps_den=hdr.fps_den,
        quality=5,
        prompt=hdr.prompt,
        metadata=hdr.metadata,
        version=hdr.version,
    )
    q5 = entry["nmr2_tiers"]["Q5"]
    assert q5["bytes"] == len(repacked_q5)
    assert q5["psnr_vs_native_db"] < 90.0
    assert "weighted_latent_psnr_db" in q5 and q5["weighted_latent_psnr_db"] < 90.0
    assert "weighted_latent_ssim" in q5 and "edge_retention" in q5 and "temporal_diff_psnr_db" in q5

    # 2. Verify assets/demos/benchmarks.json matches HEAD cpu_baseline.json and preserves Studio UI fields
    demos_dir = Path(__file__).resolve().parent.parent / "assets" / "demos"
    bench_json = json.loads((demos_dir / "benchmarks.json").read_text(encoding="utf-8"))
    cpu_base = json.loads((demos_dir / "cpu_baseline.json").read_text(encoding="utf-8"))

    assert bench_json["schema_version"] == 1
    assert len(bench_json["clips"]) == 6
    base_by_name = {c["name"]: c for c in cpu_base["clips"]}

    for clip_entry in bench_json["clips"]:
        name = clip_entry["name"]
        assert name in base_by_name
        # Studio UI preserved MLX & pixel baseline keys
        assert clip_entry["mlx_1x_fps"] > 0
        assert clip_entry["mlx_2x_cas_fps"] > 0
        assert "h264" in clip_entry["pixel_baselines"]
        assert "hevc" in clip_entry["pixel_baselines"]
        assert "av1" in clip_entry["pixel_baselines"]

        for tk in ("Q1", "Q3", "Q5"):
            bt = clip_entry["nmr2_tiers"][tk]
            ct = base_by_name[name]["tiers"][tk]
            assert bt["bytes"] == ct["bytes"], f"{name} {tk} bytes mismatch: {bt['bytes']} != {ct['bytes']}"
            assert abs(bt["kbps"] - ct["kbps"]) <= max(0.2, 0.01 * ct["kbps"])
            assert "weighted_latent_psnr_db" in bt
            assert "weighted_latent_ssim" in bt
            assert "edge_retention" in bt

    # 3. Verify refresh_benchmarks_cpu preserves existing keys on a temp dir & _RuntimeState loads without MLX
    tmp_bench = tmp_path / "benchmarks.json"
    seeded_tiers = {
        "Q1": {**entry["nmr2_tiers"]["Q1"], "psnr_vs_native_db": 31.25},
        "Q3": {**entry["nmr2_tiers"]["Q3"], "psnr_vs_native_db": 37.5},
        "Q5": {k: v for k, v in entry["nmr2_tiers"]["Q5"].items() if k != "psnr_vs_native_db"},
    }
    seed_payload = {
        "schema_version": 2,
        "hardware": "Custom Test Hardware",
        "decoder": "custom_decoder",
        "notes": {"pixel_pipeline": "custom pixel note", "nmr2_pipeline": "custom nmr2 note"},
        "clips": [
            {
                **entry,
                "title": "Custom Clip Title",
                "nmr2_tiers": seeded_tiers,
                "mlx_1x_fps": 21.5,
                "mlx_1x_ttff_ms": 190.0,
                "mlx_2x_cas_fps": 16.2,
                "mlx_2x_resolution": "256x256",
                "pixel_baselines": {"h264": {"kbps": 300.0, "psnr_db": 35.0}},
            }
        ],
    }
    tmp_bench.write_text(json.dumps(seed_payload), encoding="utf-8")
    refreshed = refresh_benchmarks_cpu(tmp_path, bench_json=tmp_bench, write=True)
    assert refreshed["schema_version"] == 2
    assert refreshed["hardware"] == "Custom Test Hardware"
    assert refreshed["decoder"] == "custom_decoder"
    assert refreshed["notes"] == {"pixel_pipeline": "custom pixel note", "nmr2_pipeline": "custom nmr2 note"}
    assert len(refreshed["clips"]) == 1
    assert refreshed["clips"][0]["title"] == "Custom Clip Title"
    assert refreshed["clips"][0]["mlx_1x_fps"] == 21.5
    assert refreshed["clips"][0]["pixel_baselines"]["h264"]["kbps"] == 300.0
    assert refreshed["clips"][0]["nmr2_tiers"]["Q1"]["psnr_vs_native_db"] == 31.25
    assert refreshed["clips"][0]["nmr2_tiers"]["Q3"]["psnr_vs_native_db"] == 37.5
    assert refreshed["clips"][0]["nmr2_tiers"]["Q5"]["bytes"] == len(repacked_q5)
    assert refreshed["clips"][0]["nmr2_tiers"]["Q5"]["psnr_vs_native_db"] == round(
        float(refreshed["clips"][0]["nmr2_tiers"]["Q5"]["weighted_latent_psnr_db"]), 2
    )

    # Verify default notes are freshly copied when no existing benchmarks.json is present
    fresh_bench = tmp_path / "fresh_benchmarks.json"
    fresh_payload_1 = refresh_benchmarks_cpu(tmp_path, bench_json=fresh_bench, write=False)
    fresh_payload_1["notes"]["pixel_pipeline"] = "mutated"
    fresh_payload_2 = refresh_benchmarks_cpu(tmp_path, bench_json=fresh_bench, write=False)
    assert fresh_payload_2["notes"]["pixel_pipeline"] != "mutated"

    monkeypatch.setattr(player_mod, "create_mlx_decoder", lambda name, dtype="float16": _LinearFakeDecoder())
    rt = _RuntimeState(demos_dir)
    loaded = rt.get_benchmarks(refresh=False)
    assert loaded["schema_version"] == 1
    assert len(loaded["clips"]) == 6


def test_benchmarks_ttff_empty_batches_and_directory_payload_defaults(tmp_path, monkeypatch):
    from nmr_live import benchmarks as bench_mod

    class _FakeDecoder:
        def __init__(self, *, empty_after_reset: bool = False) -> None:
            self._empty_after_reset = empty_after_reset
            self._resets = 0

        def reset_state(self) -> None:
            self._resets += 1

        def decode_chunk(self, chunk: np.ndarray) -> np.ndarray:
            arr = chunk[0] if chunk.ndim == 4 else chunk
            h, w = arr.shape[-2] * 8, arr.shape[-1] * 8
            if self._empty_after_reset and self._resets > 2:
                return np.empty((0, h, w, 3), dtype=np.uint8)
            return np.full((4, h, w, 3), 120, dtype=np.uint8)

    rng = np.random.default_rng(123)
    z = rng.normal(0.0, 0.5, size=(1, 16, 2, 8, 8)).astype(np.float32)
    clip = tmp_path / "edge_clip.nmrl"
    clip.write_bytes(pack_nmrl(z, rgb_size=(64, 64), n_rgb_frames=5, fps_num=16, quality=3, prompt="edge", version=2))

    # 1. Verify decoder=None uses sanity_check ttff_ms and runs 1x, 2x, and tier decode passes via _decode_chunks_locked
    enh_none_calls = 0
    enh_fast_calls = 0
    real_decode_chunks = bench_mod._decode_chunks_locked

    def _counting_decode_chunks(*args, **kwargs):
        nonlocal enh_none_calls, enh_fast_calls
        if kwargs.get("enh") is None:
            enh_none_calls += 1
        else:
            enh_fast_calls += 1
        return real_decode_chunks(*args, **kwargs)

    monkeypatch.setattr(bench_mod, "create_mlx_decoder", lambda name, dtype="float16": _FakeDecoder())
    monkeypatch.setattr(bench_mod, "create_mlx_enhancer", lambda mode="fast": _FakeEnhancer())
    monkeypatch.setattr(bench_mod, "sanity_check", lambda path, decoder_name="lighttae": {"ttff_ms": 42.6})
    monkeypatch.setattr(bench_mod, "_decode_chunks_locked", _counting_decode_chunks)

    entry = bench_mod.benchmark_stream_vs_pixel_codecs(clip, include_pixel_codecs=False)
    # 1x pass + Q1 tier + Q3 tier (enh=None), plus 1x 2x-CAS pass (enh!=None)
    assert enh_none_calls == 3
    assert enh_fast_calls == 1
    assert entry["mlx_1x_ttff_ms"] == 42.6
    assert set(entry["nmr2_tiers"].keys()) == {"Q1", "Q3"}

    # 2. Verify empty frame_batches in MLX PSNR resolver does not raise
    monkeypatch.setattr(bench_mod, "_decode_chunks_locked", real_decode_chunks)
    empty_entry = bench_mod.benchmark_stream_vs_pixel_codecs(
        clip,
        decoder=_FakeDecoder(empty_after_reset=True),
        enhancer_fast=_FakeEnhancer(),
        include_pixel_codecs=False,
    )
    assert set(empty_entry["nmr2_tiers"].keys()) == {"Q1", "Q3"}

    # 3. Verify benchmark_directory returns default payload with an isolated copy of notes
    p1 = bench_mod.benchmark_directory(
        tmp_path,
        decoder=_FakeDecoder(),
        enhancer_fast=_FakeEnhancer(),
        include_pixel_codecs=False,
    )
    p1["notes"]["nmr2_pipeline"] = "mutated"
    p2 = bench_mod.benchmark_directory(
        tmp_path,
        decoder=_FakeDecoder(),
        enhancer_fast=_FakeEnhancer(),
        include_pixel_codecs=False,
    )
    assert p2["schema_version"] == 1
    assert p2["notes"]["nmr2_pipeline"] != "mutated"


def test_metrics_bd_rate_and_bd_psnr_2pt_3pt_and_non_overlapping():
    from nmr_live.metrics import bd_psnr, bd_rate

    def _ref_bd_rate(r1, p1, r2, p2):
        r1a, p1a = np.asarray(r1, dtype=np.float64), np.asarray(p1, dtype=np.float64)
        r2a, p2a = np.asarray(r2, dtype=np.float64), np.asarray(p2, dtype=np.float64)
        o1, o2 = np.argsort(r1a), np.argsort(r2a)
        lr1, p1s = np.log10(r1a[o1]), p1a[o1]
        lr2, p2s = np.log10(r2a[o2]), p2a[o2]
        lo, hi = max(float(p1s.min()), float(p2s.min())), min(float(p1s.max()), float(p2s.max()))
        if hi <= lo + 1e-12:
            return None
        poly1 = np.polyfit(p1s, lr1, min(3, r1a.size - 1))
        poly2 = np.polyfit(p2s, lr2, min(3, r2a.size - 1))
        int1 = float(np.polyval(np.polyint(poly1), hi) - np.polyval(np.polyint(poly1), lo))
        int2 = float(np.polyval(np.polyint(poly2), hi) - np.polyval(np.polyint(poly2), lo))
        return float((10.0 ** ((int2 - int1) / (hi - lo)) - 1.0) * 100.0)

    def _ref_bd_psnr(r1, p1, r2, p2):
        r1a, p1a = np.asarray(r1, dtype=np.float64), np.asarray(p1, dtype=np.float64)
        r2a, p2a = np.asarray(r2, dtype=np.float64), np.asarray(p2, dtype=np.float64)
        o1, o2 = np.argsort(r1a), np.argsort(r2a)
        lr1, p1s = np.log10(r1a[o1]), p1a[o1]
        lr2, p2s = np.log10(r2a[o2]), p2a[o2]
        lo, hi = max(float(lr1.min()), float(lr2.min())), min(float(lr1.max()), float(lr2.max()))
        if hi <= lo + 1e-12:
            return None
        poly1 = np.polyfit(lr1, p1s, min(3, r1a.size - 1))
        poly2 = np.polyfit(lr2, p2s, min(3, r2a.size - 1))
        int1 = float(np.polyval(np.polyint(poly1), hi) - np.polyval(np.polyint(poly1), lo))
        int2 = float(np.polyval(np.polyint(poly2), hi) - np.polyval(np.polyint(poly2), lo))
        return float((int2 - int1) / (hi - lo))

    # 1. 2-point curves (linear fit)
    r2_ref, p2_ref = [100.0, 400.0], [30.0, 38.0]
    r2_test, p2_test = [50.0, 200.0], [30.0, 38.0]
    assert bd_rate(r2_ref, p2_ref, r2_test, p2_test) == pytest.approx(-50.0, abs=1e-9)
    assert bd_psnr(r2_ref, p2_ref, r2_ref, [32.0, 40.0]) == pytest.approx(2.0, abs=1e-9)
    assert bd_rate(r2_ref, p2_ref, r2_test, [31.0, 39.5]) == pytest.approx(
        _ref_bd_rate(r2_ref, p2_ref, r2_test, [31.0, 39.5]), abs=1e-12
    )
    assert bd_psnr(r2_ref, p2_ref, r2_test, [31.0, 39.5]) == pytest.approx(
        _ref_bd_psnr(r2_ref, p2_ref, r2_test, [31.0, 39.5]), abs=1e-12
    )

    # 2. 3-point curves (quadratic fit)
    r3_ref, p3_ref = [120.0, 380.0, 950.0], [32.5, 39.1, 46.8]
    r3_test, p3_test = [100.0, 310.0, 820.0], [33.2, 40.0, 47.4]
    assert bd_rate(r3_ref, p3_ref, r3_test, p3_test) == pytest.approx(
        _ref_bd_rate(r3_ref, p3_ref, r3_test, p3_test), abs=1e-12
    )
    assert bd_psnr(r3_ref, p3_ref, r3_test, p3_test) == pytest.approx(
        _ref_bd_psnr(r3_ref, p3_ref, r3_test, p3_test), abs=1e-12
    )

    # 3. Non-overlapping PSNR and non-overlapping rate curves
    assert bd_rate(r3_ref, p3_ref, r3_ref, [15.0, 20.0, 25.0]) is None
    assert bd_psnr(r3_ref, p3_ref, r3_ref, [15.0, 20.0, 25.0]) is not None
    assert bd_psnr(r3_ref, p3_ref, [10.0, 30.0, 60.0], p3_ref) is None
    assert bd_rate(r3_ref, p3_ref, [10.0, 30.0, 60.0], p3_ref) is not None


def test_metrics_rgb_ssim_and_ffmpeg_include_ssim(monkeypatch):
    import importlib.util
    import shutil
    import subprocess
    import cv2
    from nmr_live import benchmarks as bench_mod
    from nmr_live.metrics import rgb_ssim

    rng = np.random.default_rng(909)
    frames_u8 = rng.integers(0, 256, size=(3, 32, 32, 3), dtype=np.uint8)

    # 1. rgb_ssim exactness, degradation, 3D single frame, scale-invariance, truncation, and empty input
    assert rgb_ssim(frames_u8, frames_u8) == pytest.approx(1.0, abs=1e-9)
    assert rgb_ssim(frames_u8[0], frames_u8[0]) == pytest.approx(1.0, abs=1e-9)

    blurred_u8 = np.stack([cv2.GaussianBlur(f, (7, 7), 2.0) for f in frames_u8], axis=0)
    ssim_blur = rgb_ssim(frames_u8, blurred_u8)
    assert 0.0 < ssim_blur < 0.95
    assert ssim_blur == pytest.approx(
        rgb_ssim(frames_u8.astype(np.float64) / 255.0, blurred_u8.astype(np.float64) / 255.0, peak=1.0),
        abs=1e-12,
    )
    assert rgb_ssim(frames_u8, blurred_u8[:2]) == pytest.approx(rgb_ssim(frames_u8[:2], blurred_u8[:2]), abs=1e-12)
    assert rgb_ssim(frames_u8[:0], blurred_u8[:0]) == 0.0

    # 2. _encode_decode_ffmpeg include_ssim=False vs include_ssim=True (and empty decode frames)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None)

    def _fake_run(cmd, *, input=None, capture_output=False):
        Path(cmd[-1]).write_bytes(b"\x00" * 512)
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    decoded_bgr_seq: list[np.ndarray] = [cv2.cvtColor(f, cv2.COLOR_RGB2BGR) for f in blurred_u8]

    class _FakeCap:
        def __init__(self, _path: str) -> None:
            self._idx = 0

        def read(self):
            if self._idx >= len(decoded_bgr_seq):
                return False, None
            frame = decoded_bgr_seq[self._idx]
            self._idx += 1
            return True, frame

        def release(self) -> None:
            pass

    monkeypatch.setattr(subprocess, "run", _fake_run)
    monkeypatch.setattr(cv2, "VideoCapture", _FakeCap)

    res_no_ssim = bench_mod._encode_decode_ffmpeg(frames_u8, fps=16.0, codec="libx264", crf=28)
    assert res_no_ssim is not None
    assert "ssim" not in res_no_ssim
    assert res_no_ssim["codec"] == "libx264"
    assert res_no_ssim["bytes"] == 512

    res_with_ssim = bench_mod._encode_decode_ffmpeg(
        frames_u8, fps=16.0, codec="libx264", crf=28, include_ssim=True
    )
    assert res_with_ssim is not None
    assert res_with_ssim["ssim"] == round(ssim_blur, 4)
    assert res_with_ssim["psnr_db"] == res_no_ssim["psnr_db"]

    decoded_bgr_seq.clear()
    res_empty = bench_mod._encode_decode_ffmpeg(
        frames_u8, fps=16.0, codec="libx264", crf=28, include_ssim=True
    )
    assert res_empty is not None
    assert res_empty["psnr_db"] == 0.0
    assert res_empty["ssim"] == 0.0

    # 3. scripts/bench_codec.py baseline mapping and None handling
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "bench_codec.py"
    spec = importlib.util.spec_from_file_location("bench_codec_script", script_path)
    assert spec is not None and spec.loader is not None
    script_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script_mod)

    seen_calls: list[dict[str, object]] = []

    def _stub_encode_decode(rgb_u8, *, fps, codec, crf, extra_args=None, include_ssim=False):
        seen_calls.append({"codec": codec, "crf": crf, "include_ssim": include_ssim})
        if crf == 33:
            return None
        return {
            "codec": codec,
            "crf": int(crf),
            "bytes": 1000,
            "kbps": 42.5,
            "encode_ms": 12.3,
            "decode_ms": 4.5,
            "psnr_db": 36.78,
            "ssim": 0.9456,
        }

    monkeypatch.setattr(script_mod, "_encode_decode_ffmpeg", _stub_encode_decode)
    rows = script_mod._benchmark_ffmpeg_baselines(
        frames_u8,
        fps=16.0,
        codec_name="H.264",
        codec="libx264",
        crfs=(28, 33),
        extra_args=["-preset", "medium"],
    )
    assert len(seen_calls) == 2
    assert all(call["include_ssim"] is True for call in seen_calls)
    assert rows == [
        {
            "codec": "H.264",
            "crf": 28,
            "bytes": 1000,
            "kbps": 42.5,
            "enc_ms": 12.3,
            "dec_ms": 4.5,
            "psnr": 36.78,
            "ssim": 0.9456,
        }
    ]

