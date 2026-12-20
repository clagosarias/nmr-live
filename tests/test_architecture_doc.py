"""Drift guard ensuring docs/ARCHITECTURE.md matches shipped NMR2 constants in nmr_live/_codec_wire.py
and accurately attributes C99 symbols to their defining files under nmr_live/csrc/.

Stdlib-only (no numpy or nmr_live runtime import required).
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
ARCH_DOC = REPO_ROOT / "docs" / "ARCHITECTURE.md"
CODEC_WIRE_PY = REPO_ROOT / "nmr_live" / "_codec_wire.py"

_FENCED_CODE_RE = re.compile(r"```.*?```", flags=re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_REPO_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])(?:nmr_live|docs|assets|scripts|tests)/[^\s`'\"(),;:]+"
)
_GLOB_OR_PLACEHOLDER_CHARS = frozenset("*?[]<>{}")
_C_SYMBOL_IN_FILE_RE = re.compile(
    r"`([A-Za-z_][A-Za-z0-9_]*)`\s+in\s+`(nmr_live/csrc/[A-Za-z0-9_]+\.c)`"
)
_C_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", flags=re.DOTALL)
_C_LINE_COMMENT_RE = re.compile(r"//[^\n]*")


def _arch_text() -> str:
    assert ARCH_DOC.is_file(), f"Missing architecture doc: {ARCH_DOC}"
    return ARCH_DOC.read_text(encoding="utf-8")


def _load_codec_wire_constants(path: Path = CODEC_WIRE_PY) -> dict[str, Any]:
    assert path.is_file(), f"Missing codec wire module: {path}"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    constants: dict[str, Any] = {}
    for node in tree.body:
        name: str | None = None
        value_node: ast.expr | None = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            value_node = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            name = node.target.id
            value_node = node.value
        if name is None or value_node is None:
            continue
        try:
            constants[name] = ast.literal_eval(value_node)
        except (ValueError, TypeError):
            continue
    return constants


def _extract_backticked_repo_paths(text: str) -> list[str]:
    stripped = _FENCED_CODE_RE.sub("", text)
    paths: list[str] = []
    seen: set[str] = set()
    for span in _INLINE_CODE_RE.findall(stripped):
        for match in _REPO_PATH_RE.findall(span):
            candidate = match.rstrip(".")
            if any(ch in _GLOB_OR_PLACEHOLDER_CHARS for ch in candidate):
                continue
            if candidate not in seen:
                seen.add(candidate)
                paths.append(candidate)
    return paths


def _find_missing_repo_paths(text: str, repo_root: Path = REPO_ROOT) -> list[str]:
    return [rel for rel in _extract_backticked_repo_paths(text) if not (repo_root / rel).exists()]


def _extract_c_symbol_attributions(text: str) -> list[tuple[str, str]]:
    stripped = _FENCED_CODE_RE.sub("", text)
    attributions: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for symbol, rel_path in _C_SYMBOL_IN_FILE_RE.findall(stripped):
        pair = (symbol, rel_path)
        if pair not in seen:
            seen.add(pair)
            attributions.append(pair)
    return attributions


def _c_file_defines_symbol(c_source: str, symbol: str) -> bool:
    no_comments = _C_LINE_COMMENT_RE.sub("", _C_BLOCK_COMMENT_RE.sub("", c_source))
    escaped = re.escape(symbol)
    macro_def = re.compile(rf"(?:^|\n)[ \t]*#[ \t]*define[ \t]+{escaped}\b")
    if macro_def.search(no_comments):
        return True
    func_def = re.compile(
        rf"(?:^|\n)[ \t]*(?:[A-Za-z_][A-Za-z0-9_*\s]*\s+)?\*?\b{escaped}\s*\([^;{{}}]*\)\s*\{{"
    )
    return bool(func_def.search(no_comments))


def _find_misattributed_c_symbols(text: str, repo_root: Path = REPO_ROOT) -> list[tuple[str, str]]:
    misattributed: list[tuple[str, str]] = []
    for symbol, rel_path in _extract_c_symbol_attributions(text):
        c_path = repo_root / rel_path
        if not c_path.is_file():
            misattributed.append((symbol, rel_path))
            continue
        c_source = c_path.read_text(encoding="utf-8")
        if not _c_file_defines_symbol(c_source, symbol):
            misattributed.append((symbol, rel_path))
    return misattributed


def test_architecture_doc_documents_all_nmr2_header_flags() -> None:
    text = _arch_text()
    wire = _load_codec_wire_constants()
    flags = {
        name: val
        for name, val in wire.items()
        if name.startswith("NMR2_FLAG_") and isinstance(val, int)
    }
    assert flags, "No NMR2_FLAG_* constants found in nmr_live/_codec_wire.py"

    missing: list[str] = []
    for name, val in sorted(flags.items(), key=lambda kv: kv[1]):
        hex_lit = f"0x{val:02x}"
        if name not in text or hex_lit not in text.lower():
            missing.append(f"{name}={hex_lit}")
    assert not missing, (
        "docs/ARCHITECTURE.md is missing NMR2 header flag(s) from nmr_live/_codec_wire.py: "
        + ", ".join(missing)
    )


def test_architecture_doc_documents_all_nmr2_chunk_tags() -> None:
    text = _arch_text()
    wire = _load_codec_wire_constants()
    tags = {
        name: val
        for name, val in wire.items()
        if name.startswith("_V2_TAG_") and isinstance(val, int)
    }
    assert tags, "No _V2_TAG_* constants found in nmr_live/_codec_wire.py"

    missing: list[str] = []
    for name, val in sorted(tags.items(), key=lambda kv: kv[1]):
        hex_lit = f"0x{val:02x}"
        if name not in text or hex_lit not in text.lower():
            missing.append(f"{name}={hex_lit}")
    assert not missing, (
        "docs/ARCHITECTURE.md is missing NMR2 chunk tag(s) from nmr_live/_codec_wire.py: "
        + ", ".join(missing)
    )


def test_architecture_doc_documents_ldp_qp_schedule_and_rdo_lambdas() -> None:
    text = _arch_text()
    wire = _load_codec_wire_constants()

    ldp_schedule = wire["_V2_LDP_QP_SCHEDULE"]
    assert "_V2_LDP_QP_SCHEDULE" in text, "docs/ARCHITECTURE.md is missing _V2_LDP_QP_SCHEDULE"
    for mult in ldp_schedule:
        s = f"{mult:.2f}"
        assert s in text, (
            f"docs/ARCHITECTURE.md is missing LDP QP schedule multiplier {s} "
            f"from _V2_LDP_QP_SCHEDULE={ldp_schedule}"
        )

    mc_lambdas = {
        name: val
        for name, val in wire.items()
        if name.startswith("_V2_MC_LAM_") and isinstance(val, (int, float))
    }
    assert mc_lambdas, "No _V2_MC_LAM_* constants found in nmr_live/_codec_wire.py"
    for name, val in sorted(mc_lambdas.items()):
        val_str = f"{val:.1f}"
        assert name in text and val_str in text, (
            f"docs/ARCHITECTURE.md is missing or out of sync for {name}={val_str}"
        )

    rdoq_lam = wire["_V2_RDOQ_LAM"]
    rdoq_str = f"{rdoq_lam:.3f}"
    assert "_V2_RDOQ_LAM" in text and rdoq_str in text, (
        f"docs/ARCHITECTURE.md is missing or out of sync for _V2_RDOQ_LAM={rdoq_str}"
    )


def test_architecture_doc_documents_quality_tiers_v2() -> None:
    text = _arch_text()
    wire = _load_codec_wire_constants()
    quality_tiers_v2 = wire["QUALITY_TIERS_V2"]
    assert "QUALITY_TIERS_V2" in text, "docs/ARCHITECTURE.md is missing QUALITY_TIERS_V2"
    for tier, step in sorted(quality_tiers_v2.items()):
        tier_label = f"Q{tier}"
        step_str = f"{step:.2f}"
        assert tier_label in text and step_str in text, (
            f"docs/ARCHITECTURE.md is missing QUALITY_TIERS_V2 entry {tier_label}={step_str}"
        )


def test_architecture_doc_referenced_paths_exist() -> None:
    text = _arch_text()
    referenced = _extract_backticked_repo_paths(text)
    assert referenced, "No backticked repository-relative paths found in docs/ARCHITECTURE.md"

    missing = _find_missing_repo_paths(text, REPO_ROOT)
    assert not missing, (
        "docs/ARCHITECTURE.md references non-existent repository path(s): "
        + ", ".join(missing)
    )


def test_architecture_doc_path_guard_flags_missing_and_ignores_globs() -> None:
    sample = (
        "Valid: `nmr_live/codec.py`, `nmr_live/csrc/`, `docs/ARCHITECTURE.md`. "
        "Globs/placeholders ignored: `nmr_live/csrc/*.c`, `nmr_live/_codec_*.py`, "
        "`nmr_live/<module>.py`, `scripts/{name}.py`. "
        "Broken: `nmr_live/rans.c` and `tests/does_not_exist.py`."
    )
    missing = _find_missing_repo_paths(sample, REPO_ROOT)
    assert missing == ["nmr_live/rans.c", "tests/does_not_exist.py"]


def test_architecture_doc_c_symbol_attributions_exist_in_named_files() -> None:
    text = _arch_text()
    attributions = _extract_c_symbol_attributions(text)
    assert attributions, "No backticked `symbol` in `nmr_live/csrc/<file>.c` references found"
    assert ("rans_encode_blocks_v3", "nmr_live/csrc/rans_v3.c") in attributions, (
        "Expected docs/ARCHITECTURE.md to attribute `rans_encode_blocks_v3` to `nmr_live/csrc/rans_v3.c`"
    )

    misattributed = _find_misattributed_c_symbols(text, REPO_ROOT)
    assert not misattributed, (
        "docs/ARCHITECTURE.md attributes C symbol(s) to file(s) that do not define them: "
        + ", ".join(f"{sym} in {path}" for sym, path in misattributed)
    )


def test_architecture_doc_c_symbol_guard_detects_misattribution() -> None:
    sample = (
        "Valid: `rans_encode_blocks_v3` in `nmr_live/csrc/rans_v3.c`. "
        "Misattributed: `rans_encode_blocks_v3` in `nmr_live/csrc/rans_entropy.c` "
        "and `nonexistent_c_fn` in `nmr_live/csrc/dct_rdoq.c`."
    )
    misattributed = _find_misattributed_c_symbols(sample, REPO_ROOT)
    assert misattributed == [
        ("rans_encode_blocks_v3", "nmr_live/csrc/rans_entropy.c"),
        ("nonexistent_c_fn", "nmr_live/csrc/dct_rdoq.c"),
    ]


