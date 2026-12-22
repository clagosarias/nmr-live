"""Tests verifying reproducible paper artifact generation (`scripts/build_paper_artifacts.py`)."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

from scripts.build_paper_artifacts import build_all

REPO_ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = REPO_ROOT / "paper"


def test_build_paper_artifacts_reproducible_and_valid_svg(tmp_path: Path) -> None:
    fig_dir = tmp_path / "figures"
    tab_dir = tmp_path / "tables"
    res = build_all(data_dir=PAPER_DIR / "data", fig_dir=fig_dir, tab_dir=tab_dir)

    assert len(res["figures"]) == 5
    assert len(res["tables"]) == 7  # 6 .tex + ALL_TABLES.md

    for fpath_s in res["figures"]:
        fpath = Path(fpath_s)
        assert fpath.is_file() and fpath.stat().st_size > 1500
        root = ET.fromstring(fpath.read_text(encoding="utf-8"))
        assert root.tag.endswith("svg")

    for tpath_s in res["tables"]:
        tpath = Path(tpath_s)
        assert tpath.is_file() and tpath.stat().st_size > 200
        if tpath.suffix == ".tex":
            txt = tpath.read_text(encoding="utf-8")
            assert "\\begin{table" in txt and "\\end{table" in txt
            assert "\\toprule" in txt and "\\bottomrule" in txt


def test_build_paper_artifacts_auto_upgrades_table6_with_cuda_json(tmp_path: Path) -> None:
    data_copy = tmp_path / "data"
    data_copy.mkdir()
    for src in (PAPER_DIR / "data").glob("*.json"):
        (data_copy / src.name).write_bytes(src.read_bytes())

    # Drop in a synthetic H100 CUDA report matching --mode cuda schema
    cuda_mock = {
        "mode": "cuda",
        "host": {"gpu_name": "NVIDIA H100 80GB HBM3"},
        "config": {"resolution": "832x480"},
        "nmr25": {"d2h_plus_pack_ms_mean_block": 19.4, "kbps_full": 380.0, "kbps_tier0_base": 182.0},
        "pixel_baseline": {
            "vae_weights_vram_mb": 254.0,
            "vae_peak_vram_mb": 3420.0,
            "post_dit_ms_per_block": 148.0,
            "pixel_webrtc": {"kbps": 2100.0},
        },
        "vram_saved_mb": 3420.0,
        "post_dit_latency_speedup": 7.6,
        "bitrate_reduction_vs_webrtc_x": 5.5,
    }
    (data_copy / "cloud_split_compute_cuda.json").write_text(json.dumps(cuda_mock), encoding="utf-8")

    tab_dir = tmp_path / "tables"
    build_all(data_dir=data_copy, fig_dir=tmp_path / "figures", tab_dir=tab_dir)
    t6 = (tab_dir / "table6_split_compute.tex").read_text(encoding="utf-8")
    assert "NVIDIA H100 80GB HBM3" in t6
    assert "3420" in t6
    assert "0\\,MB" in t6


def test_paper_manuscript_references_all_generated_tables() -> None:
    tex = (PAPER_DIR / "nmr_live_tech_report.tex").read_text(encoding="utf-8")
    for idx, name in enumerate(
        [
            "table1_progressive_klt.tex",
            "table2_mc_slerp.tex",
            "table3_webgpu_m4.tex",
            "table4_moq_wan.tex",
            "table5_sparse_attn.tex",
            "table6_split_compute.tex",
        ],
        start=1,
    ):
        assert f"\\input{{tables/{name}}}" in tex, f"Missing Table {idx} input in manuscript"
        assert (PAPER_DIR / "tables" / name).is_file()


def test_moq_wan_dataset_uses_matched_one_way_steering_latency() -> None:
    """Guard against asymmetric RTT vs 1-way steering latency comparisons."""
    for fname in ("moq_loss_bench_q3.json", "moq_loss_bench_q5.json"):
        data = json.loads((PAPER_DIR / "data" / fname).read_text(encoding="utf-8"))
        for pname, row in data["profiles"].items():
            rtt = float(row["profile"]["rtt_ms"])
            ht = row["http_tcp"]
            mq = row["moq_progressive"]
            # Both transports use matched 1-way propagation (~0.5 * RTT) on persistent connections
            assert abs(ht["steer_p50_ms"] - 0.5 * rtt) <= 0.15 * rtt, f"{fname} {pname} HTTP steer p50 out of 1-way range"
            assert abs(mq["steer_p50_ms"] - 0.5 * rtt) <= 0.15 * rtt, f"{fname} {pname} MoQ steer p50 out of 1-way range"
            assert abs(ht["steer_p50_ms"] - mq["steer_p50_ms"]) <= 1.0, f"{fname} {pname} steer p50 mismatch"
            assert mq["steer_p95_ms"] <= ht["steer_p95_ms"] + 0.5, f"{fname} {pname} MoQ steer p95 regressed"
