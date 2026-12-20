"""Build and packaging guard tests for C99 sources, package data, and wheel caches."""

from __future__ import annotations

import ctypes
import re
import shlex
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

from nmr_live import paths as nmr_paths
from nmr_live import rans as nmr_rans

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = REPO_ROOT / "nmr_live"
CSRC_DIR = PKG_DIR / "csrc"
STATIC_DIR = PKG_DIR / "static"


def _available_c_compilers() -> list[str]:
    compilers: list[str] = []
    for name in ("clang", "gcc"):
        resolved = shutil.which(name)
        if resolved and resolved not in compilers:
            compilers.append(resolved)
    if not compilers:
        cc, _ = nmr_rans._select_c_compiler()
        compilers.append(cc)
    return compilers


@pytest.mark.parametrize("compiler", _available_c_compilers())
def test_csrc_strict_c99_zero_warnings(tmp_path: Path, compiler: str) -> None:
    c_files = sorted(CSRC_DIR.glob("*.c"))
    assert c_files, f"Expected C source files in {CSRC_DIR}"

    _, arch_flags = nmr_rans._select_c_compiler()
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    out_lib = tmp_path / f"libnmr_strict_{Path(compiler).name}{ext}"

    cmd = [
        compiler,
        "-std=c99",
        "-O3",
        *arch_flags,
        "-Wall",
        "-Wextra",
        "-Wshadow",
        "-Wpedantic",
        "-Wconversion",
        "-Werror",
        "-fvisibility=hidden",
        f"-I{CSRC_DIR}",
        "-pthread",
        "-shared",
        "-fPIC",
        *(str(p) for p in c_files),
        "-lm",
        "-o",
        str(out_lib),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, (
        f"Strict C99 build failed with {compiler} (exit {proc.returncode}):\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert proc.stderr.strip() == "", f"Unexpected compiler warnings from {compiler}:\n{proc.stderr}"
    assert out_lib.is_file()


def test_pyproject_package_data_covers_csrc_and_static() -> None:
    pyproject_path = REPO_ROOT / "pyproject.toml"
    with pyproject_path.open("rb") as f:
        config = tomllib.load(f)

    patterns = config["tool"]["setuptools"]["package-data"]["nmr_live"]
    assert patterns, "Expected non-empty [tool.setuptools.package-data] patterns for nmr_live"

    matched_files: set[Path] = set()
    for pattern in patterns:
        matched_files.update(p.resolve() for p in PKG_DIR.glob(pattern) if p.is_file())

    csrc_files = sorted(p.resolve() for p in CSRC_DIR.rglob("*") if p.is_file())
    static_files = sorted(p.resolve() for p in STATIC_DIR.rglob("*") if p.is_file())
    assert csrc_files, f"Expected files in {CSRC_DIR}"
    assert static_files, f"Expected files in {STATIC_DIR}"

    missing = [
        p.relative_to(PKG_DIR).as_posix()
        for p in (*csrc_files, *static_files)
        if p not in matched_files
    ]
    assert not missing, f"Files missing from [tool.setuptools.package-data]: {missing}"


def test_resolve_cache_root_checkout_and_env_override(tmp_path: Path) -> None:
    checkout_root = tmp_path / "checkout"
    checkout_root.mkdir()
    (checkout_root / "pyproject.toml").write_text("[project]\nname = 'nmr-live'\n", encoding="utf-8")

    home = tmp_path / "home"
    assert nmr_paths._resolve_cache_root(checkout_root, env={}, platform="linux", home=home) == (
        checkout_root / ".cache"
    )
    assert nmr_paths._resolve_cache_root(checkout_root, env={"NMR_CACHE_DIR": ""}, platform="linux", home=home) == (
        checkout_root / ".cache"
    )
    assert nmr_paths._resolve_cache_root(checkout_root, env={"NMR_CACHE_DIR": "   "}, platform="linux", home=home) == (
        checkout_root / ".cache"
    )

    override = tmp_path / "custom-cache"
    assert (
        nmr_paths._resolve_cache_root(
            checkout_root,
            env={"NMR_CACHE_DIR": str(override)},
            platform="linux",
            home=home,
        )
        == override
    )


def test_resolve_cache_root_non_checkout_wheel_fallbacks(tmp_path: Path) -> None:
    site_packages = tmp_path / "site-packages"
    site_packages.mkdir()
    home = tmp_path / "home"
    xdg = tmp_path / "xdg-cache"

    # macOS wheel fallback: ~/Library/Caches/nmr-live
    assert nmr_paths._resolve_cache_root(site_packages, env={}, platform="darwin", home=home) == (
        home / "Library" / "Caches" / "nmr-live"
    )
    assert nmr_paths._resolve_cache_root(
        site_packages,
        env={"NMR_CACHE_DIR": "", "XDG_CACHE_HOME": str(xdg)},
        platform="darwin",
        home=home,
    ) == (home / "Library" / "Caches" / "nmr-live")

    # Linux wheel fallback with XDG_CACHE_HOME set
    assert nmr_paths._resolve_cache_root(
        site_packages,
        env={"XDG_CACHE_HOME": str(xdg)},
        platform="linux",
        home=home,
    ) == (xdg / "nmr-live")

    # Linux wheel fallback with XDG_CACHE_HOME unset or empty (must not resolve to CWD)
    assert nmr_paths._resolve_cache_root(site_packages, env={}, platform="linux", home=home) == (
        home / ".cache" / "nmr-live"
    )
    assert nmr_paths._resolve_cache_root(
        site_packages,
        env={"NMR_CACHE_DIR": "", "XDG_CACHE_HOME": ""},
        platform="linux",
        home=home,
    ) == (home / ".cache" / "nmr-live")
    assert nmr_paths._resolve_cache_root(
        site_packages,
        env={"NMR_CACHE_DIR": " ", "XDG_CACHE_HOME": "  "},
        platform="linux",
        home=home,
    ) == (home / ".cache" / "nmr-live")


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda cmd: subprocess.CalledProcessError(returncode=1, cmd=cmd),
        lambda _cmd: KeyboardInterrupt("simulated interrupt"),
    ],
    ids=["called_process_error", "keyboard_interrupt"],
)
def test_load_rans_lib_cleans_temp_on_compile_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exc_factory,
) -> None:
    monkeypatch.setattr(nmr_rans, "_BUILD_DIR", tmp_path)

    def _failing_run(cmd: list[str], check: bool = False) -> None:
        out_path = Path(cmd[-1])
        out_path.write_bytes(b"partial-shared-object")
        raise exc_factory(cmd)

    monkeypatch.setattr(nmr_rans.subprocess, "run", _failing_run)

    with pytest.raises((subprocess.CalledProcessError, KeyboardInterrupt)):
        nmr_rans._load_rans_lib()

    assert list(tmp_path.iterdir()) == []


def test_load_rans_lib_cleans_temp_on_replace_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(nmr_rans, "_BUILD_DIR", tmp_path)

    def _fake_run(cmd: list[str], check: bool = False) -> None:
        out_path = Path(cmd[-1])
        out_path.write_bytes(b"compiled-shared-object")

    def _failing_replace(self: Path, target: Path) -> Path:
        raise OSError("simulated rename failure")

    monkeypatch.setattr(nmr_rans.subprocess, "run", _fake_run)
    monkeypatch.setattr(Path, "replace", _failing_replace)

    with pytest.raises(OSError, match="simulated rename failure"):
        nmr_rans._load_rans_lib()

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("compiler", _available_c_compilers())
def test_csrc_decoder_only_strict_c99_zero_warnings_and_dispatch(
    tmp_path: Path,
    compiler: str,
) -> None:
    dec_files = nmr_rans.wasm32_decoder_sources()
    assert len(dec_files) == 8

    _, arch_flags = nmr_rans._select_c_compiler()
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    out_lib = tmp_path / f"libnmr_decoder_only_{Path(compiler).name}{ext}"

    cmd = [
        compiler,
        "-std=c99",
        "-O3",
        *arch_flags,
        "-Wall",
        "-Wextra",
        "-Wshadow",
        "-Wpedantic",
        "-Wconversion",
        "-Werror",
        "-DNMR_DECODER_ONLY=1",
        "-DNMR_DISABLE_LEGACY_V12=1",
        "-fvisibility=hidden",
        f"-I{CSRC_DIR}",
        "-pthread",
        "-shared",
        "-fPIC",
        *(str(p) for p in dec_files),
        "-lm",
        "-o",
        str(out_lib),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, (
        f"Decoder-only C99 build failed with {compiler} (exit {proc.returncode}):\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert proc.stderr.strip() == "", f"Unexpected warnings from {compiler}:\n{proc.stderr}"
    assert out_lib.is_file()

    lib = ctypes.CDLL(str(out_lib))
    for sym in (
        "rans_decode_blocks_2d",
        "rans_decode_int8_stream",
        "rans_decode_split_flags",
        "nmr_decode_mv8_1d",
        "nmr_decode_mv8_2d_median",
        "nmr_derive_rans_band_alphas",
        "nmr_dequantize_v2_blocks",
        "nmr_idct8_2d_cpu",
        "nmr_klt_unproject_f32",
        "mc_reconstruct_f32",
        "mc_reconstruct_f32_scratch",
        "mc_reconstruct_scratch_free",
        "nmr_decoder_init",
        "nmr_decoder_init_live",
        "nmr_decoder_decode_chunk",
        "nmr_decoder_reset",
        "nmr_decoder_destroy",
        "nmr_decoder_get_header_info",
    ):
        assert hasattr(lib, sym), f"Missing expected decoder symbol {sym}"
    for enc_sym in (
        "rans_encode_blocks_v3",
        "rans_encode_blocks",
        "rans_decode_blocks",
        "nmr_dct8_2d_cpu",
        "nmr_klt_project_f32",
    ):
        assert not hasattr(lib, enc_sym), f"Unexpected gated symbol {enc_sym} exported"

    lib.rans_decode_blocks_2d.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.rans_decode_blocks_2d.restype = ctypes.c_int32

    # 1. Tag 0x00 all-zero payload must decode cleanly even with legacy v1/v2 disabled
    out = np.full((2, 2, 2, 64), 7, dtype=np.int16)
    zero_payload = (ctypes.c_uint8 * 1)(0)
    rc = lib.rans_decode_blocks_2d(ctypes.byref(zero_payload), 1, 2, 2, 2, out.ctypes.data)
    assert rc == 0
    assert np.all(out == 0)

    # 2. V3 payload encoded by native full library must decode bit-exactly
    rng = np.random.default_rng(12345)
    src = rng.integers(-12, 13, size=(2, 2, 2, 8, 8), dtype=np.int16)
    v3_bytes = nmr_rans.encode_dct_blocks_rans(src, version=3, dc_dpcm=True)
    v3_buf = np.frombuffer(v3_bytes, dtype=np.uint8)
    out_v3 = np.empty((2, 2, 2, 8, 8), dtype=np.int16)
    rc = lib.rans_decode_blocks_2d(v3_buf.ctypes.data, int(v3_buf.size), 2, 2, 2, out_v3.ctypes.data)
    assert rc == 0
    assert np.array_equal(out_v3, src)

    # 3. Legacy v2 payload must be rejected (-1) when NMR_DISABLE_LEGACY_V12=1
    v2_bytes = nmr_rans.encode_dct_blocks_rans(src, version=2)
    assert v2_bytes[0] & 0x80
    v2_buf = np.frombuffer(v2_bytes, dtype=np.uint8)
    rc = lib.rans_decode_blocks_2d(v2_buf.ctypes.data, int(v2_buf.size), 2, 2, 2, out_v3.ctypes.data)
    assert rc == -1


def test_const_s_d8_matches_runtime_ieee754_float32_bits(tmp_path: Path) -> None:
    cc, _ = nmr_rans._select_c_compiler()
    harness = tmp_path / "check_s_d8.c"
    exe = tmp_path / "check_s_d8"
    harness.write_text(
        '#include "nmr_common.h"\n'
        "#include <stdio.h>\n"
        "int main(void) {\n"
        "    for (int k = 0; k < 8; ++k) {\n"
        "        double scale = (k == 0) ? sqrt(1.0 / 8.0) : sqrt(2.0 / 8.0);\n"
        "        for (int n = 0; n < 8; ++n) {\n"
        "            float expected = (float)(cos(NMR_PI * (double)(2 * n + 1) * (double)k / 16.0) * scale);\n"
        "            uint32_t a = 0, b = 0;\n"
        "            memcpy(&a, &s_d8[k][n], sizeof(a));\n"
        "            memcpy(&b, &expected, sizeof(b));\n"
        "            if (a != b) {\n"
        '                fprintf(stderr, "mismatch at [%d][%d]: 0x%08x != 0x%08x\\n", k, n, a, b);\n'
        "                return 1;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    cmd = [
        cc,
        "-std=c99",
        "-O3",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-DNMR_DECODER_ONLY=1",
        "-DNMR_DISABLE_LEGACY_V12=1",
        f"-I{CSRC_DIR}",
        str(harness),
        str(CSRC_DIR / "nmr_pool_tables.c"),
        "-pthread",
        "-lm",
        "-o",
        str(exe),
    ]
    subprocess.run(cmd, check=True)
    proc = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_wasm32_decoder_only_compile_and_size_budget(tmp_path: Path) -> None:
    if not nmr_rans.wasm32_clang_available():
        pytest.skip("clang with wasm32 target support is not installed")

    result = nmr_rans.build_wasm32_decoder(
        tmp_path / "wasm_out",
        toolchain="clang",
        strict=True,
    )
    objects = result["objects"]
    assert isinstance(objects, list) and len(objects) == 8
    assert all(isinstance(p, Path) and p.is_file() for p in objects)
    raw_bytes = int(result["raw_bytes"])
    gzip_bytes = int(result["gzip_bytes"])
    assert raw_bytes > 0
    assert gzip_bytes < 60 * 1024, (
        f"Expected gzipped wasm32 decoder under 60 KB (61440 B), got {gzip_bytes} B "
        f"(raw {raw_bytes} B)"
    )


def test_build_wasm_sh_matches_wasm32_decoder_sources_and_strict_flags() -> None:
    script_path = REPO_ROOT / "web" / "build_wasm.sh"
    script_text = script_path.read_text(encoding="utf-8")

    compiled_c_files = re.findall(r'"\$src"/([A-Za-z0-9_]+\.c)', script_text)
    expected_c_files = [p.name for p in nmr_rans.wasm32_decoder_sources()]

    assert len(compiled_c_files) == len(set(compiled_c_files)), (
        f"Duplicate C sources in {script_path}: {compiled_c_files}"
    )
    assert set(compiled_c_files) == set(expected_c_files), (
        f"web/build_wasm.sh sources {sorted(compiled_c_files)} do not match "
        f"wasm32_decoder_sources() {sorted(expected_c_files)}"
    )
    assert len(compiled_c_files) == 8

    cflags_match = re.search(r"cflags=\(([^)]+)\)", script_text)
    assert cflags_match is not None, f"Could not find cflags=(...) in {script_path}"
    cflags = shlex.split(cflags_match.group(1))
    required_flags = (
        "-std=c99",
        "-Wall",
        "-Wextra",
        "-Wshadow",
        "-Wpedantic",
        "-Werror",
        "-fvisibility=hidden",
        "-DNMR_DECODER_ONLY=1",
    )
    missing_flags = [flag for flag in required_flags if flag not in cflags]
    assert not missing_flags, f"web/build_wasm.sh missing required cflags: {missing_flags}"


def test_csrc_sources_and_digest_depends_on_compiler_and_platform(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CC", "/usr/bin/clang")
    monkeypatch.setattr(nmr_rans.sys, "platform", "linux")
    monkeypatch.setattr(nmr_rans.platform, "machine", lambda: "x86_64")
    c_files_base, digest_base = nmr_rans._csrc_sources_and_digest()
    assert c_files_base

    monkeypatch.setenv("CC", "/usr/bin/gcc")
    _, digest_gcc = nmr_rans._csrc_sources_and_digest()
    assert digest_gcc != digest_base

    monkeypatch.setenv("CC", "/usr/bin/clang")
    monkeypatch.setattr(nmr_rans.sys, "platform", "darwin")
    _, digest_darwin = nmr_rans._csrc_sources_and_digest()
    assert digest_darwin != digest_base

    monkeypatch.setattr(nmr_rans.sys, "platform", "linux")
    monkeypatch.setattr(nmr_rans.platform, "machine", lambda: "arm64")
    _, digest_arm64 = nmr_rans._csrc_sources_and_digest()
    assert digest_arm64 != digest_base

    monkeypatch.setattr(nmr_rans.platform, "machine", lambda: "x86_64")
    _, digest_repeat = nmr_rans._csrc_sources_and_digest()
    assert digest_repeat == digest_base

