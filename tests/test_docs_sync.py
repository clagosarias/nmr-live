"""Automated drift checks verifying README.md and docs/BENCHMARKS.md stay in sync
with assets/demos/benchmarks.json and assets/demos/cpu_baseline.json.

Deterministic, CPU-only, and fast (<1s) with no MLX or model weights required.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS_DIR = ROOT / "tests"
README_PATH = ROOT / "README.md"
WEB_README_PATH = ROOT / "web" / "README.md"
BUILD_WASM_SH_PATH = ROOT / "web" / "build_wasm.sh"
BENCHMARKS_DOC_PATH = ROOT / "docs" / "BENCHMARKS.md"
BENCHMARKS_JSON_PATH = ROOT / "assets" / "demos" / "benchmarks.json"
CPU_BASELINE_JSON_PATH = ROOT / "assets" / "demos" / "cpu_baseline.json"

_DASH = r"[\-\u2013]"
_WORD_NUMBERS: dict[str, int] = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _strip_md(cell: str) -> str:
    return cell.replace("`", "").replace("**", "").replace("*", "").strip()


def _parse_markdown_table_rows(text: str) -> list[list[str]]:
    rows: list[list[str]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not (stripped.startswith("|") and stripped.endswith("|")):
            continue
        cells = [_strip_md(c) for c in stripped.strip("|").split("|")]
        if all(re.fullmatch(r":?-{3,}:?", c) for c in cells if c):
            continue
        rows.append(cells)
    return rows


def test_benchmarks_doc_flagship_table_matches_json() -> None:
    benchmarks = _load_json(BENCHMARKS_JSON_PATH)
    doc_text = BENCHMARKS_DOC_PATH.read_text(encoding="utf-8")
    table_rows = _parse_markdown_table_rows(doc_text)

    by_clip: dict[str, list[str]] = {}
    for row in table_rows:
        if len(row) >= 9 and ".nmrl" in row[0]:
            m = re.search(r"([a-z0-9_]+\.nmrl)", row[0])
            if m:
                by_clip[m.group(1)] = row

    clips = benchmarks["clips"]
    assert len(clips) == 6, f"Expected 6 clips in {BENCHMARKS_JSON_PATH.name}, got {len(clips)}"

    for clip in clips:
        name = clip["name"]
        assert name in by_clip, (
            f"docs/BENCHMARKS.md flagship table is missing row for {name}"
        )
        row = by_clip[name]
        q3_cell = row[3]
        q5_cell = row[4]

        q3 = clip["nmr2_tiers"]["Q3"]
        q5 = clip["nmr2_tiers"]["Q5"]

        m_q3 = re.search(r"([\d.]+)\s*kbps\s*\(([\d.]+)\s*KB", q3_cell)
        assert m_q3, f"Could not parse NMR2 Q3 cell for {name} in docs/BENCHMARKS.md: {q3_cell!r}"
        doc_q3_kbps = float(m_q3.group(1))
        doc_q3_kb = float(m_q3.group(2))
        exp_q3_kbps = round(float(q3["kbps"]), 1)
        exp_q3_kb = round(float(q3["bytes"]) / 1024.0, 1)
        assert doc_q3_kbps == exp_q3_kbps, (
            f"docs/BENCHMARKS.md {name} Q3 bitrate drift: "
            f"documented {doc_q3_kbps:.1f} kbps != benchmarks.json {exp_q3_kbps:.1f} kbps"
        )
        assert doc_q3_kb == exp_q3_kb, (
            f"docs/BENCHMARKS.md {name} Q3 size drift: "
            f"documented {doc_q3_kb:.1f} KB != benchmarks.json {exp_q3_kb:.1f} KB"
        )

        m_q5 = re.search(r"([\d.]+)\s*kbps\s*\(([\d.]+)\s*KB,\s*([\d.]+)[x\u00d7]\)", q5_cell)
        assert m_q5, f"Could not parse NMR2 Q5 cell for {name} in docs/BENCHMARKS.md: {q5_cell!r}"
        doc_q5_kbps = float(m_q5.group(1))
        doc_q5_kb = float(m_q5.group(2))
        doc_q5_ratio = float(m_q5.group(3))
        exp_q5_kbps = round(float(q5["kbps"]), 1)
        exp_q5_kb = round(float(q5["bytes"]) / 1024.0, 1)
        exp_q5_ratio = round(float(q5["compression_ratio"]), 1)
        assert doc_q5_kbps == exp_q5_kbps, (
            f"docs/BENCHMARKS.md {name} Q5 bitrate drift: "
            f"documented {doc_q5_kbps:.1f} kbps != benchmarks.json {exp_q5_kbps:.1f} kbps"
        )
        assert doc_q5_kb == exp_q5_kb, (
            f"docs/BENCHMARKS.md {name} Q5 size drift: "
            f"documented {doc_q5_kb:.1f} KB != benchmarks.json {exp_q5_kb:.1f} KB"
        )
        assert doc_q5_ratio == exp_q5_ratio, (
            f"docs/BENCHMARKS.md {name} Q5 compression ratio drift: "
            f"documented {doc_q5_ratio:.1f}x != benchmarks.json {exp_q5_ratio:.1f}x"
        )

    pack_vals = [
        float(tier["pack_ms"])
        for clip in clips
        for tier in clip["nmr2_tiers"].values()
    ]
    exp_pack_min = round(min(pack_vals), 1)
    exp_pack_max = round(max(pack_vals), 1)
    pack_pattern = re.compile(
        rf"({exp_pack_min:.1f})\s*{_DASH}\s*({exp_pack_max:.1f})\s*ms"
    )
    assert pack_pattern.search(doc_text), (
        f"docs/BENCHMARKS.md wire latency note does not match benchmarks.json "
        f"pack_ms range ({exp_pack_min:.1f}-{exp_pack_max:.1f} ms)"
    )


def test_readme_headline_ranges_match_json() -> None:
    benchmarks = _load_json(BENCHMARKS_JSON_PATH)
    cpu_baseline = _load_json(CPU_BASELINE_JSON_PATH)
    readme_text = README_PATH.read_text(encoding="utf-8")

    clips = benchmarks["clips"]
    q1_min = round(min(float(c["nmr2_tiers"]["Q1"]["kbps"]) for c in clips), 1)
    q3_max = round(max(float(c["nmr2_tiers"]["Q3"]["kbps"]) for c in clips), 1)
    q5_min = round(min(float(c["nmr2_tiers"]["Q5"]["kbps"]) for c in clips), 1)
    q5_max = round(max(float(c["nmr2_tiers"]["Q5"]["kbps"]) for c in clips), 1)

    q13_contexts = re.findall(
        rf"([\d.]+)\s*{_DASH}\s*([\d.]+)\s*kbps`?\*{{0,2}}[^\n]{{0,30}}Q1{_DASH}Q3",
        readme_text,
    )
    assert len(q13_contexts) >= 1, (
        f"Expected at least 1 Q1-Q3 bitrate range in README.md, found {q13_contexts}"
    )
    for lo_s, hi_s in q13_contexts:
        lo, hi = float(lo_s), float(hi_s)
        assert (lo, hi) == (q1_min, q3_max), (
            f"README.md Q1-Q3 bitrate range drift: "
            f"documented {lo_s}-{hi_s} kbps != benchmarks.json {q1_min:.1f}-{q3_max:.1f} kbps"
        )

    q5_contexts = re.findall(
        rf"([\d.]+)\s*{_DASH}\s*([\d.]+)\s*kbps`?\*{{0,2}}[^\n]{{0,30}}`?Q5",
        readme_text,
    )
    assert len(q5_contexts) >= 1, (
        f"Expected at least 1 Q5 bitrate range in README.md, found {q5_contexts}"
    )
    for lo_s, hi_s in q5_contexts:
        lo, hi = float(lo_s), float(hi_s)
        assert (lo, hi) == (q5_min, q5_max), (
            f"README.md Q5 bitrate range drift: "
            f"documented {lo_s}-{hi_s} kbps != benchmarks.json {q5_min:.1f}-{q5_max:.1f} kbps"
        )

    pack_block_vals = [
        float(tier["pack_ms_per_block"])
        for clip in cpu_baseline["clips"]
        for tier in clip["tiers"].values()
    ]
    pack_blk_min = round(min(pack_block_vals), 2)
    pack_blk_max = round(max(pack_block_vals), 2)
    pack_blk_contexts = re.findall(
        rf"([\d.]+)\s*{_DASH}\s*([\d.]+)\s*ms`?\s*pack/block",
        readme_text,
    )
    assert pack_blk_contexts, (
        f"README.md missing per-block pack latency range "
        f"(expected {pack_blk_min:.2f}-{pack_blk_max:.2f} ms)"
    )
    for lo_s, hi_s in pack_blk_contexts:
        lo, hi = float(lo_s), float(hi_s)
        assert (lo, hi) == (pack_blk_min, pack_blk_max), (
            f"README.md per-block pack latency drift: "
            f"documented {lo_s}-{hi_s} ms != cpu_baseline.json {pack_blk_min:.2f}-{pack_blk_max:.2f} ms"
        )

    live = next(c for c in clips if c["name"] == "live_steered_demo.nmrl")
    live_q5_kbps = round(float(live["nmr2_tiers"]["Q5"]["kbps"]), 1)
    live_1x_fps = round(float(live["mlx_1x_fps"]), 1)
    live_2x_fps = round(float(live["mlx_2x_cas_fps"]), 1)
    assert re.search(rf"\b{live_q5_kbps:.1f}\s*kbps\b", readme_text), (
        f"README.md missing live_steered_demo Q5 bitrate {live_q5_kbps:.1f} kbps"
    )
    assert re.search(rf"\b{live_1x_fps:.1f}\s*fps\b", readme_text), (
        f"README.md missing live_steered_demo 1x playback {live_1x_fps:.1f} fps"
    )
    assert re.search(rf"\b{live_2x_fps:.1f}\s*fps\b", readme_text), (
        f"README.md missing live_steered_demo 2x Fast CAS playback {live_2x_fps:.1f} fps"
    )


def test_benchmarks_doc_cpu_baseline_matches_json() -> None:
    cpu_baseline = _load_json(CPU_BASELINE_JSON_PATH)
    summary = cpu_baseline["summary"]
    doc_text = BENCHMARKS_DOC_PATH.read_text(encoding="utf-8")
    table_rows = _parse_markdown_table_rows(doc_text)

    cpu_rows: dict[str, list[str]] = {}
    for row in table_rows:
        if len(row) == 6 and row[0] in {"Q1", "Q3", "Q5"}:
            cpu_rows[row[0]] = row

    for tier in ("Q1", "Q3", "Q5"):
        assert tier in cpu_rows, (
            f"docs/BENCHMARKS.md CPU baseline table is missing row for {tier}"
        )
        row = cpu_rows[tier]
        tl = tier.lower()

        checks = [
            ("kbps", row[1], float(summary[f"mean_{tl}_kbps"]), 2),
            ("weighted_psnr_db", row[2], float(summary[f"mean_{tl}_weighted_psnr_db"]), 3),
            ("weighted_ssim", row[3], float(summary[f"mean_{tl}_weighted_ssim"]), 4),
            ("pack_ms", row[4], float(summary[f"mean_{tl}_pack_ms"]), 2),
            ("unpack_ms", row[5], float(summary[f"mean_{tl}_unpack_ms"]), 2),
        ]
        for metric_name, cell, expected, ndigits in checks:
            m = re.search(r"([\d.]+)", cell)
            assert m, f"Could not parse {tier} {metric_name} cell in docs/BENCHMARKS.md: {cell!r}"
            actual = float(m.group(1))
            exp_rounded = round(expected, ndigits)
            assert actual == exp_rounded, (
                f"docs/BENCHMARKS.md CPU baseline {tier} {metric_name} drift: "
                f"documented {actual:.{ndigits}f} != cpu_baseline.json {exp_rounded:.{ndigits}f}"
            )

    pack_max = round(float(summary["max_pack_ms_per_block"]), 2)
    unpack_max = round(float(summary["max_unpack_ms_per_block"]), 2)
    pack_bound = round(float(summary["latency_bounds_ms"]["pack_per_block_max"]), 1)
    unpack_bound = round(float(summary["latency_bounds_ms"]["unpack_per_block_max"]), 1)

    for label, val, fmt in [
        ("max_pack_ms_per_block", pack_max, f"{pack_max:.2f} ms"),
        ("max_unpack_ms_per_block", unpack_max, f"{unpack_max:.2f} ms"),
        ("pack_per_block_max bound", pack_bound, f"{pack_bound:.1f} ms"),
        ("unpack_per_block_max bound", unpack_bound, f"{unpack_bound:.1f} ms"),
    ]:
        assert re.search(re.escape(fmt), doc_text), (
            f"docs/BENCHMARKS.md CPU guardrails missing {label}: expected {fmt!r}"
        )

    assert summary["all_audits_ok"] is True
    assert summary["latency_bounds_ok"] is True
    assert "all_audits_ok" in doc_text and "latency_bounds_ok" in doc_text, (
        "docs/BENCHMARKS.md must document all_audits_ok and latency_bounds_ok flags"
    )


def _count_ast_test_functions(tests_dir: Path = TESTS_DIR) -> int:
    total = 0
    for path in sorted(tests_dir.glob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        total += sum(
            1
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name.startswith("test_")
        )
    return total


def _assert_readme_test_count_matches(readme_text: str, actual_count: int) -> None:
    matches = [int(m) for m in re.findall(r"\b(\d+)-test\b", readme_text)]
    assert matches, (
        f"README.md is missing a '<N>-test' suite count (expected {actual_count}-test)"
    )
    mismatched = [n for n in matches if n != actual_count]
    assert not mismatched, (
        f"README.md test count drift: documented {mismatched[0]}-test != "
        f"actual {actual_count} test_* functions across tests/test_*.py"
    )


def test_readme_test_count_matches_ast_test_functions() -> None:
    readme_text = README_PATH.read_text(encoding="utf-8")
    actual_count = _count_ast_test_functions(TESTS_DIR)
    assert actual_count > 0, f"No test_* functions found under {TESTS_DIR}"
    _assert_readme_test_count_matches(readme_text, actual_count)


def test_readme_test_count_guard_detects_mismatch() -> None:
    _assert_readme_test_count_matches("Run the 117-test suite.", 117)
    try:
        _assert_readme_test_count_matches("Run the 97-test suite.", 117)
    except AssertionError as exc:
        assert "97-test" in str(exc) and "117" in str(exc)
    else:
        raise AssertionError("Expected test count guard to fail on mismatched count")


def _extract_wasm_c_translation_units(script_text: str) -> list[str]:
    units: list[str] = []
    seen: set[str] = set()
    for line in script_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        for match in re.findall(r"(?<![A-Za-z0-9_%])([A-Za-z0-9_]+\.c)\b", stripped):
            if match not in seen:
                seen.add(match)
                units.append(match)
    return units


def _assert_web_readme_wasm_unit_count_matches(web_readme_text: str, actual_count: int) -> None:
    num_tokens = "|".join(sorted(_WORD_NUMBERS, key=len, reverse=True))
    pattern = re.compile(
        rf"\b(\d+|{num_tokens})\s+C\s+translation\s+units?\b",
        flags=re.IGNORECASE,
    )
    matches = pattern.findall(web_readme_text)
    assert matches, (
        f"web/README.md is missing a '<N> C translation unit(s)' count "
        f"(expected {actual_count})"
    )
    parsed = [
        int(tok) if tok.isdigit() else _WORD_NUMBERS[tok.lower()]
        for tok in matches
    ]
    mismatched = [(raw, val) for raw, val in zip(matches, parsed) if val != actual_count]
    assert not mismatched, (
        f"web/README.md WASM C translation unit count drift: documented "
        f"{mismatched[0][0]!r} ({mismatched[0][1]}) != web/build_wasm.sh ({actual_count})"
    )


def test_web_readme_wasm_translation_unit_count_matches_build_script() -> None:
    script_text = BUILD_WASM_SH_PATH.read_text(encoding="utf-8")
    web_readme_text = WEB_README_PATH.read_text(encoding="utf-8")
    units = _extract_wasm_c_translation_units(script_text)
    assert units, f"No .c translation units found in {BUILD_WASM_SH_PATH}"
    _assert_web_readme_wasm_unit_count_matches(web_readme_text, len(units))


def test_web_readme_wasm_unit_count_guard_detects_mismatch() -> None:
    _assert_web_readme_wasm_unit_count_matches("NMR2 compiles eight C translation units.", 8)
    _assert_web_readme_wasm_unit_count_matches("NMR2 compiles 8 C translation units.", 8)
    try:
        _assert_web_readme_wasm_unit_count_matches("NMR2 uses five C translation units.", 8)
    except AssertionError as exc:
        assert "five" in str(exc) and "8" in str(exc)
    else:
        raise AssertionError("Expected WASM translation unit guard to fail on mismatched count")


