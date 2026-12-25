"""Compiled Apple Silicon C99 rANS entropy coder wrapper for NMR2."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import gzip
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from nmr_live.paths import BUILD_DIR

_CSRC_DIR = Path(__file__).with_name("csrc")
_BUILD_DIR = BUILD_DIR

_WASM_DECODER_CSRC_NAMES: tuple[str, ...] = (
    "nmr_pool_tables.c",
    "rans_v3.c",
    "rans_streams.c",
    "rans_entropy.c",
    "dct_rdoq.c",
    "klt_c99.c",
    "mc_reconstruct.c",
    "nmr_decoder.c",
)

_WASM_FREESTANDING_HEADERS: dict[str, str] = {
    "math.h": (
        "#ifndef _NMR_WASM_MATH_H\n"
        "#define _NMR_WASM_MATH_H\n"
        "#define isfinite(x) __builtin_isfinite(x)\n"
        "double floor(double);\n"
        "double log(double);\n"
        "double expm1(double);\n"
        "long long llround(double);\n"
        "float sqrtf(float);\n"
        "float fabsf(float);\n"
        "float acosf(float);\n"
        "float sinf(float);\n"
        "#endif\n"
    ),
    "stdlib.h": (
        "#ifndef _NMR_WASM_STDLIB_H\n"
        "#define _NMR_WASM_STDLIB_H\n"
        "#include <stddef.h>\n"
        "void *malloc(size_t);\n"
        "void free(void *);\n"
        "#endif\n"
    ),
    "string.h": (
        "#ifndef _NMR_WASM_STRING_H\n"
        "#define _NMR_WASM_STRING_H\n"
        "#include <stddef.h>\n"
        "void *memset(void *, int, size_t);\n"
        "void *memcpy(void *, const void *, size_t);\n"
        "#endif\n"
    ),
}


def wasm32_decoder_sources() -> list[Path]:
    """Return the eight C99 decoder translation units in deterministic order."""
    paths = [_CSRC_DIR / name for name in _WASM_DECODER_CSRC_NAMES]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing decoder C source files in {_CSRC_DIR}: {missing}")
    return paths


def wasm32_clang_available(compiler: str | None = None) -> bool:
    """Return True if clang is installed and supports --target=wasm32."""
    cc = compiler or shutil.which("clang")
    if not cc:
        return False
    proc = subprocess.run(
        [cc, "--print-targets"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and "wasm32" in proc.stdout


def _detect_wasi_sysroot(explicit: Path | str | None = None) -> Path | None:
    if explicit is not None:
        p = Path(explicit)
        return p if p.is_dir() else None
    candidates: list[Path] = []
    if os.environ.get("WASI_SYSROOT"):
        candidates.append(Path(os.environ["WASI_SYSROOT"]))
    if os.environ.get("WASI_SDK_PATH"):
        candidates.append(Path(os.environ["WASI_SDK_PATH"]) / "share" / "wasi-sysroot")
    candidates.extend(
        [
            Path("/opt/wasi-sdk/share/wasi-sysroot"),
            Path("/usr/share/wasi-sysroot"),
            Path("/usr/local/share/wasi-sysroot"),
        ]
    )
    for cand in candidates:
        if (cand / "include" / "math.h").is_file():
            return cand
    return None


def build_wasm32_decoder(
    output_dir: Path | str | None = None,
    *,
    toolchain: str = "auto",
    compiler: str | None = None,
    sysroot: Path | str | None = None,
    strict: bool = False,
) -> dict[str, object]:
    """Compile the 8-file C99 decoder-only bundle for wasm32 with SIMD128.

    Supports Emscripten (`emcc`), WASI-SDK (`clang --target=wasm32-wasi`), or
    standalone `clang --target=wasm32` object compilation. Uses
    `-DNMR_DECODER_ONLY=1 -DNMR_DISABLE_LEGACY_V12=1 -O3 -msimd128` to drop
    POSIX thread pools, encoder code, and legacy v1/v2 lookup tables.
    """
    sources = wasm32_decoder_sources()
    out_dir = Path(output_dir) if output_dir is not None else (_BUILD_DIR / "wasm32")
    out_dir.mkdir(parents=True, exist_ok=True)

    resolved_sysroot = _detect_wasi_sysroot(sysroot)
    if toolchain == "auto":
        if compiler is None and shutil.which("emcc"):
            selected_toolchain = "emcc"
        elif resolved_sysroot is not None:
            selected_toolchain = "wasi"
        else:
            selected_toolchain = "clang"
    elif toolchain in ("emcc", "wasi", "clang"):
        selected_toolchain = toolchain
    else:
        raise ValueError(f"Unsupported wasm32 toolchain: {toolchain!r}")

    base_flags = [
        "-std=c99",
        "-O3",
        "-msimd128",
        "-DNMR_DECODER_ONLY=1",
        "-DNMR_DISABLE_LEGACY_V12=1",
        "-fvisibility=hidden",
        f"-I{_CSRC_DIR}",
    ]
    if strict:
        base_flags.extend(["-Wall", "-Wextra", "-Wshadow", "-Wpedantic", "-Werror"])

    if selected_toolchain == "emcc":
        cc = compiler or shutil.which("emcc")
        if not cc:
            raise RuntimeError("Emscripten (emcc) not found in PATH")
        wasm_path = out_dir / "nmr_decoder.wasm"
        cmd = [
            cc,
            *base_flags,
            "-s",
            "STANDALONE_WASM=1",
            "--no-entry",
            *(str(p) for p in sources),
            "-o",
            str(wasm_path),
        ]
        subprocess.run(cmd, check=True)
        raw = wasm_path.read_bytes()
        return {
            "toolchain": "emcc",
            "compiler": cc,
            "objects": [],
            "wasm": wasm_path,
            "raw_bytes": len(raw),
            "gzip_bytes": len(gzip.compress(raw, compresslevel=9)),
        }

    cc = compiler or shutil.which("clang")
    if not cc or not wasm32_clang_available(cc):
        raise RuntimeError("clang with wasm32 target support not found")

    target_flags = ["--target=wasm32-wasi"] if selected_toolchain == "wasi" else ["--target=wasm32"]
    extra_inc_flags: list[str] = []
    shim_ctx: tempfile.TemporaryDirectory[str] | None = None
    try:
        if resolved_sysroot is not None:
            extra_inc_flags = [f"--sysroot={resolved_sysroot}"]
        else:
            shim_ctx = tempfile.TemporaryDirectory(prefix="nmr_wasm_inc_")
            shim_dir = Path(shim_ctx.name)
            for hdr_name, hdr_body in _WASM_FREESTANDING_HEADERS.items():
                (shim_dir / hdr_name).write_text(hdr_body, encoding="utf-8")
            extra_inc_flags = ["-isystem", str(shim_dir)]

        objects: list[Path] = []
        concat = bytearray()
        for src in sources:
            obj = out_dir / f"{src.stem}.o"
            cmd = [
                cc,
                *target_flags,
                *base_flags,
                *extra_inc_flags,
                "-c",
                str(src),
                "-o",
                str(obj),
            ]
            subprocess.run(cmd, check=True)
            objects.append(obj)
            concat.extend(obj.read_bytes())

        wasm_path: Path | None = None
        if selected_toolchain == "wasi" and resolved_sysroot is not None and shutil.which("wasm-ld"):
            wasm_path = out_dir / "nmr_decoder.wasm"
            link_cmd = [
                cc,
                *target_flags,
                f"--sysroot={resolved_sysroot}",
                "-mexec-model=reactor",
                "-Wl,--no-entry",
                "-Wl,--export-dynamic",
                *(str(o) for o in objects),
                "-lm",
                "-o",
                str(wasm_path),
            ]
            subprocess.run(link_cmd, check=True)
            payload = wasm_path.read_bytes()
        else:
            payload = bytes(concat)

        return {
            "toolchain": selected_toolchain,
            "compiler": cc,
            "objects": objects,
            "wasm": wasm_path,
            "raw_bytes": len(payload),
            "gzip_bytes": len(gzip.compress(payload, compresslevel=9)),
        }
    finally:
        if shim_ctx is not None:
            shim_ctx.cleanup()


def _select_c_compiler() -> tuple[str, list[str]]:
    cc = os.environ.get("CC") or shutil.which("clang") or shutil.which("gcc") or shutil.which("cc")
    if not cc:
        raise RuntimeError("No C compiler (clang/gcc/cc) found to compile nmr_live/csrc")
    arch_flags: list[str] = []
    if sys.platform == "darwin" and platform.machine() == "arm64":
        arch_flags = ["-mcpu=native"]
    elif platform.machine().lower() in ("x86_64", "amd64"):
        arch_flags = ["-march=native"]
    return cc, arch_flags


def _csrc_sources_and_digest() -> tuple[list[Path], str]:
    c_files = sorted(_CSRC_DIR.glob("*.c"))
    h_files = sorted(_CSRC_DIR.glob("*.h"))
    if not c_files:
        raise FileNotFoundError(f"No C source files found in {_CSRC_DIR}")
    cc, arch_flags = _select_c_compiler()
    hasher = hashlib.sha256()
    hasher.update(f"cc={cc}\0".encode("utf-8"))
    hasher.update(f"arch_flags={' '.join(arch_flags)}\0".encode("utf-8"))
    hasher.update(f"platform={sys.platform}\0".encode("utf-8"))
    hasher.update(f"machine={platform.machine()}\0".encode("utf-8"))
    for path in sorted((*c_files, *h_files), key=lambda p: p.relative_to(_CSRC_DIR).as_posix()):
        rel = path.relative_to(_CSRC_DIR).as_posix().encode("utf-8")
        hasher.update(rel)
        hasher.update(b"\0")
        hasher.update(path.read_bytes())
        hasher.update(b"\0")
    return c_files, hasher.hexdigest()[:12]


def _load_rans_lib() -> ctypes.CDLL:
    c_files, digest = _csrc_sources_and_digest()
    _BUILD_DIR.mkdir(parents=True, exist_ok=True)
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    dylib = _BUILD_DIR / f"libnmr_rans_{digest}{ext}"
    if not dylib.is_file():
        tmp = _BUILD_DIR / f".tmp_{digest}_{os.getpid()}{ext}"
        cc, arch_flags = _select_c_compiler()
        cmd = [
            cc,
            "-std=c99",
            "-O3",
            *arch_flags,
            "-fvisibility=hidden",
            f"-I{_CSRC_DIR}",
            "-pthread",
            "-shared",
            "-fPIC",
            *(str(p) for p in c_files),
            "-lm",
            "-o",
            str(tmp),
        ]
        try:
            subprocess.run(cmd, check=True)
            tmp.replace(dylib)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    lib = ctypes.CDLL(str(dylib))
    lib.rans_encode_blocks.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.rans_encode_blocks.restype = ctypes.c_int32
    lib.rans_encode_blocks_v3.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.rans_encode_blocks_v3.restype = ctypes.c_int32
    lib.rans_encode_blocks_v3_progressive.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.rans_encode_blocks_v3_progressive.restype = ctypes.c_int32
    lib.rans_decode_blocks_2d.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.rans_decode_blocks_2d.restype = ctypes.c_int32
    lib.rans_decode_blocks_2d_with_alphas_tier.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.rans_decode_blocks_2d_with_alphas_tier.restype = ctypes.c_int32
    lib.rans_encode_int8_stream.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.rans_encode_int8_stream.restype = ctypes.c_int32
    lib.rans_decode_int8_stream.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.rans_decode_int8_stream.restype = ctypes.c_int32
    lib.rans_encode_split_flags.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.rans_encode_split_flags.restype = ctypes.c_int32
    lib.rans_decode_split_flags.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.rans_decode_split_flags.restype = ctypes.c_int32
    lib.mc_reconstruct_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.mc_reconstruct_f32.restype = ctypes.c_int32
    lib.mc_estimate_adaptive_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.mc_estimate_adaptive_f32.restype = ctypes.c_int32
    lib.mc_refine_dct8_rd_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.mc_refine_dct8_rd_f32.restype = ctypes.c_int32
    lib.rans_laplace_ac_offset.argtypes = [
        ctypes.c_double,
        ctypes.c_uint8,
    ]
    lib.rans_laplace_ac_offset.restype = ctypes.c_double
    lib.rans_rdoq_prune_blocks.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int32,
    ]
    lib.rans_rdoq_prune_blocks.restype = ctypes.c_int32
    lib.rans_rdoq_prune_blocks_ex.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.rans_rdoq_prune_blocks_ex.restype = ctypes.c_int32
    lib.nmr_quantize_v2_blocks.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.nmr_quantize_v2_blocks.restype = ctypes.c_int32
    lib.nmr_dequantize_v2_blocks.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.nmr_dequantize_v2_blocks.restype = ctypes.c_int32
    lib.nmr_dct8_2d_cpu.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.nmr_dct8_2d_cpu.restype = ctypes.c_int32
    lib.nmr_idct8_2d_cpu.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.nmr_idct8_2d_cpu.restype = ctypes.c_int32
    lib.nmr_encode_mv8_2d_median.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.nmr_encode_mv8_2d_median.restype = ctypes.c_int32
    lib.nmr_decode_mv8_1d.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.nmr_decode_mv8_1d.restype = ctypes.c_int32
    lib.nmr_decode_mv8_2d_median.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.nmr_decode_mv8_2d_median.restype = ctypes.c_int32
    lib.nmr_extract_rans_band_alphas.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.nmr_extract_rans_band_alphas.restype = ctypes.c_int32
    lib.nmr_derive_rans_band_alphas.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.nmr_derive_rans_band_alphas.restype = ctypes.c_int32
    lib.nmr_klt_project_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    lib.nmr_klt_project_f32.restype = ctypes.c_int32
    lib.nmr_klt_unproject_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    lib.nmr_klt_unproject_f32.restype = ctypes.c_int32
    lib.nmr_klt_cov_f64.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    lib.nmr_klt_cov_f64.restype = ctypes.c_int32
    lib.nmr_sum_sq_f32_f64.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
    ]
    lib.nmr_sum_sq_f32_f64.restype = ctypes.c_double
    lib.nmr_decoder_init.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.nmr_decoder_init.restype = ctypes.c_void_p
    lib.nmr_decoder_init_live.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.nmr_decoder_init_live.restype = ctypes.c_void_p
    lib.nmr_decoder_decode_chunk.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.nmr_decoder_decode_chunk.restype = ctypes.c_int32
    lib.nmr_decoder_decode_chunk_tier.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.nmr_decoder_decode_chunk_tier.restype = ctypes.c_int32
    lib.nmr_decoder_reset.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.nmr_decoder_reset.restype = ctypes.c_int32
    lib.nmr_decoder_destroy.argtypes = [
        ctypes.c_void_p,
    ]
    lib.nmr_decoder_destroy.restype = None
    lib.nmr_decoder_get_header_info.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.nmr_decoder_get_header_info.restype = ctypes.c_int32
    lib.nmr_decoder_get_chunk_offset.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.nmr_decoder_get_chunk_offset.restype = ctypes.c_int32
    lib.nmr_decoder_get_chunk_length.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.nmr_decoder_get_chunk_length.restype = ctypes.c_int32
    lib.nmr_decoder_get_means.argtypes = [ctypes.c_void_p]
    lib.nmr_decoder_get_means.restype = ctypes.c_void_p
    lib.nmr_decoder_get_scales.argtypes = [ctypes.c_void_p]
    lib.nmr_decoder_get_scales.restype = ctypes.c_void_p
    lib.nmr_decoder_get_klt_u.argtypes = [ctypes.c_void_p]
    lib.nmr_decoder_get_klt_u.restype = ctypes.c_void_p
    lib.nmr_decoder_get_klt_inv_w.argtypes = [ctypes.c_void_p]
    lib.nmr_decoder_get_klt_inv_w.restype = ctypes.c_void_p
    lib.nmr_decoder_get_z_hat_prev.argtypes = [ctypes.c_void_p]
    lib.nmr_decoder_get_z_hat_prev.restype = ctypes.c_void_p
    lib.nmr_decoder_get_mv_info.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.nmr_decoder_get_mv_info.restype = ctypes.c_int32
    lib.nmr_decoder_get_last_has_mv.argtypes = [ctypes.c_void_p]
    lib.nmr_decoder_get_last_has_mv.restype = ctypes.c_int32
    lib.nmr_decoder_get_last_n_sub.argtypes = [ctypes.c_void_p]
    lib.nmr_decoder_get_last_n_sub.restype = ctypes.c_int32
    lib.nmr_decoder_get_subpel_scale.argtypes = [ctypes.c_void_p]
    lib.nmr_decoder_get_subpel_scale.restype = ctypes.c_int32
    lib.nmr_decoder_get_obmc.argtypes = [ctypes.c_void_p]
    lib.nmr_decoder_get_obmc.restype = ctypes.c_int32
    lib.nmr_decoder_get_mvs_8.argtypes = [ctypes.c_void_p]
    lib.nmr_decoder_get_mvs_8.restype = ctypes.c_void_p
    lib.nmr_decoder_get_split_flags.argtypes = [ctypes.c_void_p]
    lib.nmr_decoder_get_split_flags.restype = ctypes.c_void_p
    lib.nmr_decoder_get_sub_deltas.argtypes = [ctypes.c_void_p]
    lib.nmr_decoder_get_sub_deltas.restype = ctypes.c_void_p
    lib.nmr_slerp_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    lib.nmr_slerp_f32.restype = ctypes.c_int32
    lib.nmr_mc_slerp_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    lib.nmr_mc_slerp_f32.restype = ctypes.c_int32
    return lib


_LIB = _load_rans_lib()


RANS_V3_TAG = 0x03
RANS_V3_PROG_TAG = 0x04
RANS_V3_PROG_NUM_TIERS = 3
RANS_V3_FLAG_DC_DPCM = 0x01
RANS_V3_FLAG_CHANNEL_SKIP = 0x02
RANS_V3_FLAG_FORCE_CHANNEL_SKIP = 0x04


def encode_dct_blocks_rans(
    q_blocks: np.ndarray,
    dc_dpcm_2d: bool = False,
    *,
    version: int = 2,
    dc_dpcm: bool = False,
    channel_skip: bool = False,
    force_channel_skip: bool = False,
    progressive: bool = False,
) -> bytes:
    """Encode ``[C, bh, bw, 8, 8]`` or ``[C, n_blocks, 64]`` int16 DCT blocks with C99 rANS.

    ``version=2`` emits adaptive static-CDF v2 (``0x80|flags``), with optional 2D DC DPCM
    (flag ``0x08``) when ``dc_dpcm_2d=True`` or ``dc_dpcm=True``.
    ``version=3`` emits chunk-reset online adaptive binary rANS v3 (``0x03``),
    optionally coding DC on a separate 2D DPCM plane when ``dc_dpcm=True`` or ``dc_dpcm_2d=True``,
    optionally enabling P-chunk Channel-Block Skip (flag ``0x02``) when ``channel_skip=True``,
    and optionally emitting 3-tier Progressive KLT framing (tag ``0x04``) when ``progressive=True``.
    """
    use_dc_dpcm = bool(dc_dpcm or dc_dpcm_2d)
    arr = np.ascontiguousarray(q_blocks, dtype=np.int16)
    if arr.ndim == 5:
        channels, bh, bw = int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])
        if arr.shape[3] != 8 or arr.shape[4] != 8:
            raise ValueError(f"Expected 8x8 trailing block dims, got {arr.shape}")
    elif arr.ndim == 3 and not use_dc_dpcm:
        channels, bh, bw = int(arr.shape[0]), 1, int(arr.shape[1])
        if arr.shape[2] != 64:
            raise ValueError(f"Expected trailing 64 coeffs, got {arr.shape}")
    else:
        if dc_dpcm_2d:
            raise ValueError(
                f"dc_dpcm_2d=True requires 5D [C, bh, bw, 8, 8] input, got shape {arr.shape}"
            )
        if dc_dpcm:
            raise ValueError(
                f"dc_dpcm=True requires 5D [C, bh, bw, 8, 8] input, got shape {arr.shape}"
            )
        raise ValueError(
            f"Expected [C, bh, bw, 8, 8] or [C, n_blocks, 64] input, got shape {arr.shape}"
        )
    cap = max(4096, arr.nbytes * 2 + 2048)
    out = np.empty(cap, dtype=np.uint8)
    if version == 3:
        v3_mode = RANS_V3_FLAG_DC_DPCM if use_dc_dpcm else 0
        if use_dc_dpcm and (channel_skip or force_channel_skip):
            v3_mode |= RANS_V3_FLAG_CHANNEL_SKIP
            if force_channel_skip:
                v3_mode |= RANS_V3_FLAG_FORCE_CHANNEL_SKIP
        encode_fn = (
            _LIB.rans_encode_blocks_v3_progressive if progressive else _LIB.rans_encode_blocks_v3
        )
        nbytes = int(
            encode_fn(
                arr.ctypes.data,
                channels,
                bh,
                bw,
                v3_mode,
                out.ctypes.data,
                cap,
            )
        )
    elif version == 2:
        if progressive:
            raise ValueError("progressive=True requires version=3")
        nbytes = int(
            _LIB.rans_encode_blocks(
                arr.ctypes.data,
                channels,
                bh,
                bw,
                1 if use_dc_dpcm else 0,
                None,
                out.ctypes.data,
                cap,
            )
        )
    else:
        raise ValueError(f"Unsupported rANS block version: {version}")
    if nbytes < 0:
        raise RuntimeError(f"rANS block encode failed (version={version}, cap={cap})")
    return out[:nbytes].tobytes()


def decode_dct_blocks_rans(
    payload: bytes,
    channels: int,
    bh: int,
    bw: int,
    *,
    max_tier: int = 2,
) -> np.ndarray:
    """Decode NMR2 rANS chunk bytes (v1, v2, v3, or progressive v3) into ``[C, bh, bw, 8, 8]`` int16 blocks."""
    buf = np.frombuffer(payload, dtype=np.uint8)
    out = np.empty((channels, bh, bw, 8, 8), dtype=np.int16)
    rc = int(
        _LIB.rans_decode_blocks_2d_with_alphas_tier(
            buf.ctypes.data if len(buf) > 0 else None,
            int(len(buf)),
            int(channels),
            int(bh),
            int(bw),
            int(max_tier),
            out.ctypes.data,
            0,
            0,
        )
    )
    if rc != 0:
        raise ValueError("Corrupt NMR2 rANS DCT payload")
    return out


def derive_rans_band_alphas(q_blocks: np.ndarray) -> np.ndarray:
    """Deterministically derive quantized Laplace decay ``alpha_q / 255.0`` ``[C, 6]`` from int16 DCT blocks."""
    arr = np.ascontiguousarray(q_blocks, dtype=np.int16)
    ch = int(arr.shape[0]) if arr.ndim >= 1 else 0
    out = np.empty((ch, 6), dtype=np.float32)
    if ch == 0:
        return out
    if arr.size % (ch * 64) != 0:
        raise ValueError(f"Expected [C, ..., 8, 8] or [C, n_blocks, 64] blocks, got {arr.shape}")
    n_blocks = int(arr.size // (ch * 64))
    rc = int(
        _LIB.nmr_derive_rans_band_alphas(
            arr.ctypes.data if n_blocks > 0 else None,
            ch,
            n_blocks,
            out.ctypes.data,
        )
    )
    if rc != 0:
        raise RuntimeError(f"nmr_derive_rans_band_alphas failed (channels={ch}, n_blocks={n_blocks})")
    return out


def extract_rans_band_alphas(payload: bytes, channels: int) -> np.ndarray:
    """Read quantized Laplace decay ``alpha_q / 255.0`` `[channels, 6]` from v1 or v2 rANS payload."""
    ch = int(channels)
    if ch < 0:
        raise ValueError(f"Expected non-negative channels, got {channels}")
    out = np.empty((ch, 6), dtype=np.float32)
    if ch == 0:
        return out
    buf = np.frombuffer(payload, dtype=np.uint8)
    rc = int(
        _LIB.nmr_extract_rans_band_alphas(
            buf.ctypes.data if len(buf) > 0 else None,
            int(len(buf)),
            ch,
            out.ctypes.data,
        )
    )
    if rc != 0:
        raise RuntimeError(f"nmr_extract_rans_band_alphas failed (channels={ch}, len={len(buf)})")
    return out


def encode_int8_rans(vals: np.ndarray) -> bytes:
    """Encode a 1D/ND ``int8`` array (e.g. MVs or split flags) with C99 rANS."""
    arr = np.ascontiguousarray(vals, dtype=np.int8).ravel()
    if arr.size == 0:
        return b"\x00"
    cap = max(256, arr.size * 2 + 128)
    out = np.empty(cap, dtype=np.uint8)
    nbytes = int(_LIB.rans_encode_int8_stream(arr.ctypes.data, int(arr.size), out.ctypes.data, cap))
    if nbytes < 0:
        raise RuntimeError("rANS int8 encode failed")
    return out[:nbytes].tobytes()


def decode_int8_rans(payload: bytes, shape: tuple[int, ...]) -> np.ndarray:
    """Decode rANS ``int8`` stream into `shape`."""
    n_vals = int(np.prod(shape))
    if n_vals == 0:
        return np.zeros(shape, dtype=np.int8)
    buf = np.frombuffer(payload, dtype=np.uint8)
    out = np.empty(n_vals, dtype=np.int8)
    rc = int(_LIB.rans_decode_int8_stream(buf.ctypes.data, int(len(buf)), n_vals, out.ctypes.data))
    if rc != 0:
        raise ValueError("Corrupt NMR2 rANS int8 payload")
    return out.reshape(shape)


def encode_split_flags_compact(vals: np.ndarray) -> bytes:
    """Encode binary ``{0, 1}`` ``int8`` split flags using the smallest of 3 modes (zero / raw / Bernoulli rANS)."""
    arr = np.ascontiguousarray(vals, dtype=np.int8).ravel()
    if arr.size == 0:
        return b"\x00"
    cap = max(256, arr.size * 2 + 128)
    out = np.empty(cap, dtype=np.uint8)
    nbytes = int(_LIB.rans_encode_split_flags(arr.ctypes.data, int(arr.size), out.ctypes.data, cap))
    if nbytes < 0:
        raise ValueError("Compact split_flags encode failed (expected values in {0, 1})")
    return out[:nbytes].tobytes()


def decode_split_flags_compact(payload: bytes, shape: tuple[int, ...]) -> np.ndarray:
    """Decode 3-mode compact binary ``split_flags`` payload into ``int8`` array of `shape`."""
    n_vals = int(np.prod(shape))
    buf = np.frombuffer(payload, dtype=np.uint8)
    if n_vals == 0:
        if len(buf) != 1 or int(buf[0]) != 0:
            raise ValueError("Corrupt empty compact split_flags payload")
        return np.zeros(shape, dtype=np.int8)
    out = np.empty(n_vals, dtype=np.int8)
    rc = int(_LIB.rans_decode_split_flags(buf.ctypes.data, int(len(buf)), n_vals, out.ctypes.data))
    if rc != 0:
        raise ValueError("Corrupt NMR2 compact split_flags payload")
    return out.reshape(shape)


def estimate_adaptive_mc_c(
    prev_chw: np.ndarray,
    cur_chw: np.ndarray,
    *,
    search_radius: int = 6,
    lam_split: float = 1.5,
    lam_mv: float = 0.04,
    subpel_scale: int = 2,
    obmc: bool = False,
    return_pred: bool = True,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray, np.ndarray]:
    """Run exact C99 adaptive 8x8 -> 4x4 half-pel or quarter-pel motion estimation on CPU."""
    scale = int(subpel_scale)
    if scale not in (2, 4):
        raise ValueError(f"subpel_scale must be 2 or 4, got {subpel_scale}")
    sr = int(search_radius)
    if sr < 0 or (scale == 4 and sr > 15):
        raise ValueError(f"Invalid search_radius={search_radius} for subpel_scale={scale} (must be in [0, 15] for scale=4)")
    prev_f = np.ascontiguousarray(prev_chw, dtype=np.float32)
    cur_f = np.ascontiguousarray(cur_chw, dtype=np.float32)
    if prev_f.ndim != 3 or cur_f.shape != prev_f.shape:
        raise ValueError(f"Expected matching 3D [C, H, W] arrays, got {prev_f.shape} and {cur_f.shape}")
    c, h, w = (int(prev_f.shape[0]), int(prev_f.shape[1]), int(prev_f.shape[2]))
    gh8, gw8 = (h + 7) // 8, (w + 7) // 8

    pred: np.ndarray | None = np.empty((c, h, w), dtype=np.float32) if return_pred else None
    mvs_8 = np.empty((gh8, gw8, 2), dtype=np.int8)
    split_flags = np.empty((gh8, gw8), dtype=np.int8)
    sub_buf = np.empty((gh8 * gw8 * 4, 2), dtype=np.int8)

    n_sub = int(
        _LIB.mc_estimate_adaptive_f32(
            prev_f.ctypes.data,
            cur_f.ctypes.data,
            c,
            h,
            w,
            sr,
            float(lam_split),
            float(lam_mv),
            scale,
            1 if obmc else 0,
            pred.ctypes.data if pred is not None else None,
            mvs_8.ctypes.data,
            split_flags.ctypes.data,
            sub_buf.ctypes.data,
        )
    )
    if n_sub < 0:
        raise RuntimeError(f"mc_estimate_adaptive_f32 failed for shape={(c, h, w)}, sr={sr}, subpel_scale={scale}")
    sub_arr = np.ascontiguousarray(sub_buf[:n_sub], dtype=np.int8) if n_sub > 0 else np.zeros((0, 2), dtype=np.int8)
    return pred, mvs_8, split_flags, sub_arr


def mc_refine_dct8_rd_c(
    prev_chw: np.ndarray,
    cur_chw: np.ndarray,
    mvs_8: np.ndarray,
    split_flags: np.ndarray,
    sub_deltas: np.ndarray,
    *,
    step_t: float,
    lam_rdoq: float,
    subpel_scale: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Refine 8x8/4x4 MVs and OBMC-aware split flags in the quantized 8x8 DCT R-D domain."""
    scale = int(subpel_scale)
    if scale not in (2, 4):
        raise ValueError(f"subpel_scale must be 2 or 4, got {subpel_scale}")
    step_f = float(step_t)
    lam_f = float(lam_rdoq)
    if step_f <= 0.0:
        raise ValueError(f"step_t must be positive, got {step_t}")
    if lam_f < 0.0:
        raise ValueError(f"lam_rdoq must be non-negative, got {lam_rdoq}")

    prev_f = np.ascontiguousarray(prev_chw, dtype=np.float32)
    cur_f = np.ascontiguousarray(cur_chw, dtype=np.float32)
    if prev_f.ndim != 3 or cur_f.shape != prev_f.shape:
        raise ValueError(f"Expected matching 3D [C, H, W] arrays, got {prev_f.shape} and {cur_f.shape}")
    c, h, w = (int(prev_f.shape[0]), int(prev_f.shape[1]), int(prev_f.shape[2]))
    gh8, gw8 = (h + 7) // 8, (w + 7) // 8

    mvs_8_io = np.array(mvs_8, dtype=np.int8, order="C", copy=True)
    split_io = np.array(split_flags, dtype=np.int8, order="C", copy=True)
    init_sub = np.ascontiguousarray(sub_deltas, dtype=np.int8)
    if mvs_8_io.shape != (gh8, gw8, 2):
        raise ValueError(f"Expected mvs_8 shape {(gh8, gw8, 2)}, got {mvs_8_io.shape}")
    if split_io.shape != (gh8, gw8):
        raise ValueError(f"Expected split_flags shape {(gh8, gw8)}, got {split_io.shape}")
    if init_sub.ndim != 2 or init_sub.shape[1] != 2:
        raise ValueError(f"Expected sub_deltas shape (n_sub, 2), got {init_sub.shape}")

    init_n_sub = int(init_sub.shape[0])
    sub_out = np.empty((gh8 * gw8 * 4, 2), dtype=np.int8)
    pred_out = np.empty((c, h, w), dtype=np.float32)

    n_sub = int(
        _LIB.mc_refine_dct8_rd_f32(
            prev_f.ctypes.data,
            cur_f.ctypes.data,
            c,
            h,
            w,
            step_f,
            lam_f,
            scale,
            mvs_8_io.ctypes.data,
            split_io.ctypes.data,
            init_sub.ctypes.data if init_n_sub > 0 else 0,
            init_n_sub,
            sub_out.ctypes.data,
            pred_out.ctypes.data,
        )
    )
    if n_sub < 0:
        raise RuntimeError(
            f"mc_refine_dct8_rd_f32 failed for shape={(c, h, w)}, init_n_sub={init_n_sub}, subpel_scale={scale}"
        )
    kept_sub = np.ascontiguousarray(sub_out[:n_sub], dtype=np.int8) if n_sub > 0 else np.zeros((0, 2), dtype=np.int8)
    return pred_out, mvs_8_io, split_io, kept_sub


def mc_reconstruct_c(
    prev_chw: np.ndarray,
    mvs_8: np.ndarray,
    split_flags: np.ndarray,
    sub_mv_deltas: np.ndarray,
    *,
    subpel_scale: int = 2,
    obmc: bool = False,
) -> np.ndarray:
    """Reconstruct exact half-pel or quarter-pel motion-compensated prediction on CPU using C99."""
    scale = int(subpel_scale)
    if scale not in (2, 4):
        raise ValueError(f"subpel_scale must be 2 or 4, got {subpel_scale}")
    prev_f = np.ascontiguousarray(prev_chw, dtype=np.float32)
    if prev_f.ndim != 3:
        raise ValueError(f"Expected 3D [C, H, W] prev_chw, got {prev_f.shape}")
    c, h, w = (int(prev_f.shape[0]), int(prev_f.shape[1]), int(prev_f.shape[2]))
    gh8, gw8 = (h + 7) // 8, (w + 7) // 8

    mvs_8_c = np.ascontiguousarray(mvs_8, dtype=np.int8)
    split_c = np.ascontiguousarray(split_flags, dtype=np.int8)
    sub_c = np.ascontiguousarray(sub_mv_deltas, dtype=np.int8)
    if mvs_8_c.shape != (gh8, gw8, 2):
        raise ValueError(f"Expected mvs_8 shape {(gh8, gw8, 2)}, got {mvs_8_c.shape}")
    if split_c.shape != (gh8, gw8):
        raise ValueError(f"Expected split_flags shape {(gh8, gw8)}, got {split_c.shape}")
    if sub_c.ndim != 2 or sub_c.shape[1] != 2:
        raise ValueError(f"Expected sub_mv_deltas shape (n_sub, 2), got {sub_c.shape}")

    n_sub = int(sub_c.shape[0])
    out = np.empty((c, h, w), dtype=np.float32)
    rc = int(
        _LIB.mc_reconstruct_f32(
            prev_f.ctypes.data,
            c,
            h,
            w,
            mvs_8_c.ctypes.data,
            split_c.ctypes.data,
            sub_c.ctypes.data if n_sub > 0 else None,
            n_sub,
            scale,
            1 if obmc else 0,
            out.ctypes.data,
        )
    )
    if rc != 0:
        raise ValueError(f"mc_reconstruct_f32 failed for shape={(c, h, w)}, n_sub={n_sub}, subpel_scale={scale}")
    return out


def laplace_ac_offset_c(step: float, alpha_q: int) -> float:
    """Compute exact C99 Laplace MMSE AC centroid offset for ``step`` and quantized ``alpha_q``."""
    aq = max(0, min(255, int(alpha_q)))
    return float(_LIB.rans_laplace_ac_offset(float(step), aq))


def rdoq_prune_blocks_c(
    blks: np.ndarray,
    q_blocks: np.ndarray,
    step: float,
    *,
    is_i_chunk: bool,
    lam: float | None = None,
    channel_skip: bool = False,
) -> np.ndarray:
    """Run C99 RDOQ level pruning and optimal EOB/CBF/channel-skip pruning on ``[C, bh, bw, 8, 8]`` blocks."""
    blks_f = np.ascontiguousarray(blks, dtype=np.float32)
    q_out = np.array(q_blocks, dtype=np.int16, copy=True, order="C")
    if blks_f.shape != q_out.shape:
        raise ValueError(f"blks shape {blks_f.shape} != q_blocks shape {q_out.shape}")
    if blks_f.ndim < 2 or blks_f.size % (int(blks_f.shape[0]) * 64) != 0:
        raise ValueError(f"Expected [C, ..., 8, 8] or [C, n_blocks, 64] blocks, got {blks_f.shape}")
    channels = int(blks_f.shape[0])
    if blks_f.ndim == 5 and blks_f.shape[3:] == (8, 8):
        bh = int(blks_f.shape[1])
        bw = int(blks_f.shape[2])
    else:
        bh = 1
        bw = int(blks_f.size // (channels * 64))
    lam_val = float(0.100 * float(step) * float(step) if lam is None else lam)
    rc = int(
        _LIB.rans_rdoq_prune_blocks_ex(
            blks_f.ctypes.data,
            q_out.ctypes.data,
            channels,
            bh,
            bw,
            float(step),
            lam_val,
            1 if is_i_chunk else 0,
            1 if channel_skip else 0,
        )
    )
    if rc != 0:
        raise RuntimeError(f"rans_rdoq_prune_blocks failed (channels={channels}, bh={bh}, bw={bw}, step={step})")
    return q_out


def quantize_v2_blocks_c(blks: np.ndarray, step: float, *, is_i_chunk: bool) -> np.ndarray:
    """Quantize ``[C, bh, bw, 8, 8]`` float32 DCT blocks into int16 in C99."""
    blks_f = np.ascontiguousarray(blks, dtype=np.float32)
    if blks_f.ndim != 5 or blks_f.shape[3:] != (8, 8):
        raise ValueError(f"Expected [C, bh, bw, 8, 8] blocks, got {blks_f.shape}")
    c, bh, bw = int(blks_f.shape[0]), int(blks_f.shape[1]), int(blks_f.shape[2])
    out_q = np.empty((c, bh, bw, 8, 8), dtype=np.int16)
    rc = int(
        _LIB.nmr_quantize_v2_blocks(
            blks_f.ctypes.data,
            c,
            bh,
            bw,
            float(step),
            1 if is_i_chunk else 0,
            out_q.ctypes.data,
        )
    )
    if rc != 0:
        raise RuntimeError(f"nmr_quantize_v2_blocks failed for shape={blks_f.shape}, step={step}")
    return out_q


def dequantize_v2_blocks_c(
    q: np.ndarray,
    step: float,
    alphas: np.ndarray,
    *,
    is_i_chunk: bool,
) -> np.ndarray:
    """Dequantize ``[C, bh, bw, 8, 8]`` int16 DCT blocks using Laplace MMSE centroids in C99."""
    q_c = np.ascontiguousarray(q, dtype=np.int16)
    if q_c.ndim != 5 or q_c.shape[3:] != (8, 8):
        raise ValueError(f"Expected [C, bh, bw, 8, 8] blocks, got {q_c.shape}")
    c, bh, bw = int(q_c.shape[0]), int(q_c.shape[1]), int(q_c.shape[2])
    alphas_c = np.ascontiguousarray(alphas, dtype=np.float32)
    if alphas_c.shape != (c, 6):
        raise ValueError(f"Expected alphas shape {(c, 6)}, got {alphas_c.shape}")
    out_rec = np.empty((c, bh, bw, 8, 8), dtype=np.float32)
    rc = int(
        _LIB.nmr_dequantize_v2_blocks(
            q_c.ctypes.data,
            c,
            bh,
            bw,
            float(step),
            alphas_c.ctypes.data,
            1 if is_i_chunk else 0,
            out_rec.ctypes.data,
        )
    )
    if rc != 0:
        raise RuntimeError(f"nmr_dequantize_v2_blocks failed for shape={q_c.shape}, step={step}")
    return out_rec


def dct8_2d_c(x_chw: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    """Forward orthonormal 8x8 2D DCT on CPU in C99 with fused edge padding."""
    x_f = np.ascontiguousarray(x_chw, dtype=np.float32)
    if x_f.ndim != 3:
        raise ValueError(f"Expected 3D [C, H, W] input, got {x_f.shape}")
    c, h, w = int(x_f.shape[0]), int(x_f.shape[1]), int(x_f.shape[2])
    bh, bw = (h + 7) // 8, (w + 7) // 8
    out_blks = np.empty((c, bh, bw, 8, 8), dtype=np.float32)
    rc = int(_LIB.nmr_dct8_2d_cpu(x_f.ctypes.data, c, h, w, out_blks.ctypes.data))
    if rc != 0:
        raise RuntimeError(f"nmr_dct8_2d_cpu failed for shape={(c, h, w)}")
    return out_blks, (h, w)


def idct8_2d_c(blks: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    """Inverse orthonormal 8x8 2D DCT on CPU in C99 with fused cropping."""
    blks_f = np.ascontiguousarray(blks, dtype=np.float32)
    if blks_f.ndim != 5 or blks_f.shape[3:] != (8, 8):
        raise ValueError(f"Expected [C, bh, bw, 8, 8] blocks, got {blks_f.shape}")
    c, bh, bw = int(blks_f.shape[0]), int(blks_f.shape[1]), int(blks_f.shape[2])
    h, w = int(hw[0]), int(hw[1])
    out_chw = np.empty((c, h, w), dtype=np.float32)
    rc = int(_LIB.nmr_idct8_2d_cpu(blks_f.ctypes.data, c, bh, bw, h, w, out_chw.ctypes.data))
    if rc != 0:
        raise RuntimeError(f"nmr_idct8_2d_cpu failed for shape={blks_f.shape}, hw={(h, w)}")
    return out_chw


def encode_mv8_2d_median_c(mvs_8: np.ndarray) -> np.ndarray:
    """Causal 2D median ``(left, top, top-right)`` prediction with vertical column-0 prediction in C99."""
    m = np.ascontiguousarray(mvs_8, dtype=np.int8)
    if m.ndim != 3 or m.shape[2] != 2:
        raise ValueError(f"Expected [gh, gw, 2] mvs_8 array, got {m.shape}")
    gh, gw = int(m.shape[0]), int(m.shape[1])
    out = np.empty((gh, gw, 2), dtype=np.int8)
    if gh == 0 or gw == 0:
        return out
    rc = int(_LIB.nmr_encode_mv8_2d_median(m.ctypes.data, gh, gw, out.ctypes.data))
    if rc != 0:
        raise RuntimeError(f"nmr_encode_mv8_2d_median failed for shape={(gh, gw, 2)}")
    return out


def decode_mv8_1d_c(dmv8: np.ndarray) -> np.ndarray:
    """Inverse 1D horizontal differential prediction in C99 matching ``_decode_mv8_1d``."""
    d = np.ascontiguousarray(dmv8, dtype=np.int8)
    if d.ndim != 3 or d.shape[2] != 2:
        raise ValueError(f"Expected [gh, gw, 2] dmv8 array, got {d.shape}")
    gh, gw = int(d.shape[0]), int(d.shape[1])
    out = np.empty((gh, gw, 2), dtype=np.int8)
    if gh == 0 or gw == 0:
        return out
    rc = int(_LIB.nmr_decode_mv8_1d(d.ctypes.data, gh, gw, out.ctypes.data))
    if rc != 0:
        raise RuntimeError(f"nmr_decode_mv8_1d failed for shape={(gh, gw, 2)}")
    return out


def decode_mv8_2d_median_c(dmv8: np.ndarray) -> np.ndarray:
    """Inverse causal 2D median ``(left, top, top-right)`` prediction with vertical column-0 prediction in C99."""
    d = np.ascontiguousarray(dmv8, dtype=np.int8)
    if d.ndim != 3 or d.shape[2] != 2:
        raise ValueError(f"Expected [gh, gw, 2] dmv8 array, got {d.shape}")
    gh, gw = int(d.shape[0]), int(d.shape[1])
    out = np.empty((gh, gw, 2), dtype=np.int8)
    if gh == 0 or gw == 0:
        return out
    rc = int(_LIB.nmr_decode_mv8_2d_median(d.ctypes.data, gh, gw, out.ctypes.data))
    if rc != 0:
        raise RuntimeError(f"nmr_decode_mv8_2d_median failed for shape={(gh, gw, 2)}")
    return out


def _prepare_channel_major_f32(x: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Return ``(arr_f32, n_spatial, ch_stride)`` with zero-copy support for strided channel views."""
    if x.ndim < 2:
        raise ValueError(f"Expected array with ndim >= 2 (channel-first), got shape {x.shape}")
    c = int(x.shape[0])
    n_spatial = 1
    for dim in x.shape[1:]:
        n_spatial *= int(dim)
    if x.dtype == np.float32:
        if x.flags.c_contiguous:
            return x, n_spatial, n_spatial
        if c == 0 or n_spatial == 0:
            return x, n_spatial, n_spatial
        if x[0].flags.c_contiguous:
            if c == 1:
                return x, n_spatial, n_spatial
            s0 = int(x.strides[0])
            if s0 >= n_spatial * 4 and s0 % 4 == 0:
                return x, n_spatial, s0 // 4
    arr = np.ascontiguousarray(x, dtype=np.float32)
    return arr, n_spatial, n_spatial


def _optional_vec_f32(vec: np.ndarray | None, channels: int, name: str) -> np.ndarray | None:
    if vec is None:
        return None
    arr = np.ascontiguousarray(vec, dtype=np.float32).reshape(-1)
    if arr.shape != (channels,):
        raise ValueError(f"Expected {name} shape ({channels},), got {vec.shape}")
    return arr


def klt_project_f32_c(
    klt_u: np.ndarray,
    x_chw: np.ndarray,
    *,
    means: np.ndarray | None = None,
    ch_w: np.ndarray | None = None,
) -> np.ndarray:
    """Single-threaded fused C99 KLT projection ``klt_u @ ((x - means) * ch_w)``."""
    x_arr, n_spatial, ch_stride = _prepare_channel_major_f32(x_chw)
    c = int(x_arr.shape[0])
    u = np.ascontiguousarray(klt_u, dtype=np.float32)
    if u.shape != (c, c):
        raise ValueError(f"Expected klt_u shape {(c, c)}, got {u.shape}")
    m_arr = _optional_vec_f32(means, c, "means")
    w_arr = _optional_vec_f32(ch_w, c, "ch_w")
    out = np.empty(x_arr.shape, dtype=np.float32)
    if c == 0 or n_spatial == 0:
        return out
    rc = int(
        _LIB.nmr_klt_project_f32(
            u.ctypes.data,
            x_arr.ctypes.data,
            m_arr.ctypes.data if m_arr is not None else 0,
            w_arr.ctypes.data if w_arr is not None else 0,
            c,
            n_spatial,
            ch_stride,
            out.ctypes.data,
        )
    )
    if rc != 0:
        raise RuntimeError(f"nmr_klt_project_f32 failed for shape={x_arr.shape}")
    return out


def klt_unproject_f32_c(
    mat: np.ndarray,
    z_chw: np.ndarray,
    *,
    means: np.ndarray | None = None,
) -> np.ndarray:
    """Single-threaded fused C99 KLT unprojection ``mat @ z + means``."""
    z_arr, n_spatial, ch_stride = _prepare_channel_major_f32(z_chw)
    c = int(z_arr.shape[0])
    m = np.ascontiguousarray(mat, dtype=np.float32)
    if m.shape != (c, c):
        raise ValueError(f"Expected mat shape {(c, c)}, got {m.shape}")
    b_arr = _optional_vec_f32(means, c, "means")
    out = np.empty(z_arr.shape, dtype=np.float32)
    if c == 0 or n_spatial == 0:
        return out
    rc = int(
        _LIB.nmr_klt_unproject_f32(
            m.ctypes.data,
            z_arr.ctypes.data,
            b_arr.ctypes.data if b_arr is not None else 0,
            c,
            n_spatial,
            ch_stride,
            out.ctypes.data,
        )
    )
    if rc != 0:
        raise RuntimeError(f"nmr_klt_unproject_f32 failed for shape={z_arr.shape}")
    return out


def klt_cov_f64_c(
    x: np.ndarray,
    *,
    means: np.ndarray | None = None,
    ch_w: np.ndarray | None = None,
) -> np.ndarray:
    """Streaming float64 covariance ``(z_w @ z_w.T) / max(1, N)`` without allocating a float64 copy."""
    x_arr, n_spatial, ch_stride = _prepare_channel_major_f32(x)
    c = int(x_arr.shape[0])
    m_arr = _optional_vec_f32(means, c, "means")
    w_arr = _optional_vec_f32(ch_w, c, "ch_w")
    out_cov = np.empty((c, c), dtype=np.float64)
    if c == 0:
        return out_cov
    rc = int(
        _LIB.nmr_klt_cov_f64(
            x_arr.ctypes.data,
            m_arr.ctypes.data if m_arr is not None else 0,
            w_arr.ctypes.data if w_arr is not None else 0,
            c,
            n_spatial,
            ch_stride,
            out_cov.ctypes.data,
        )
    )
    if rc != 0:
        raise RuntimeError(f"nmr_klt_cov_f64 failed for shape={x_arr.shape}")
    return out_cov


def sum_sq_f32_c(x: np.ndarray) -> float:
    """Float64-accumulated squared L2 norm of a float32 array without squared temporaries."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    if arr.size == 0:
        return 0.0
    return float(_LIB.nmr_sum_sq_f32_f64(arr.ctypes.data, int(arr.size)))


class _NmrHeaderInfoC(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_int32),
        ("quality", ctypes.c_int32),
        ("flags", ctypes.c_int32),
        ("channels", ctypes.c_int32),
        ("fps_num", ctypes.c_int32),
        ("fps_den", ctypes.c_int32),
        ("rgb_width", ctypes.c_int32),
        ("rgb_height", ctypes.c_int32),
        ("n_rgb_frames", ctypes.c_int32),
        ("n_chunks", ctypes.c_int32),
        ("lat_h", ctypes.c_int32),
        ("lat_w", ctypes.c_int32),
        ("prompt_offset", ctypes.c_int32),
        ("prompt_len", ctypes.c_int32),
        ("meta_offset", ctypes.c_int32),
        ("meta_len", ctypes.c_int32),
        ("payload_offset", ctypes.c_int32),
        ("total_bytes", ctypes.c_int32),
    ]


class _NmrMvInfoC(ctypes.Structure):
    _fields_ = [
        ("has_mv", ctypes.c_int32),
        ("bh", ctypes.c_int32),
        ("bw", ctypes.c_int32),
        ("n_sub", ctypes.c_int32),
        ("subpel_scale", ctypes.c_int32),
        ("obmc", ctypes.c_int32),
    ]


@dataclass(frozen=True)
class ChunkMotionField:
    """Compact decoded per-chunk 8x8/4x4 motion metadata (~0.5-2 KB/chunk as int8)."""

    mvs_8: np.ndarray
    split_flags: np.ndarray
    sub_deltas: np.ndarray
    subpel_scale: int = 4
    obmc: bool = True

    @property
    def nbytes(self) -> int:
        return int(self.mvs_8.nbytes + self.split_flags.nbytes + self.sub_deltas.nbytes)


def _copy_i8_ptr(ptr: int | None, shape: tuple[int, ...]) -> np.ndarray:
    n_elems = int(np.prod(shape))
    if n_elems == 0:
        return np.zeros(shape, dtype=np.int8)
    if not ptr:
        raise RuntimeError("Unexpected NULL int8 pointer from nmr_decoder_t accessor")
    out = np.empty(shape, dtype=np.int8)
    ctypes.memmove(out.ctypes.data, ptr, out.nbytes)
    return out


def slerp_f32_c(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    """Run C99 spherical linear interpolation on `[C, H, W]` or `[1, C, H, W]` float32 tensors."""
    a_f = np.ascontiguousarray(a, dtype=np.float32)
    b_f = np.ascontiguousarray(b, dtype=np.float32)
    if a_f.shape != b_f.shape:
        raise ValueError(f"Shape mismatch for slerp_f32_c: {a_f.shape} vs {b_f.shape}")
    squeezed = False
    if a_f.ndim == 4:
        if a_f.shape[0] != 1:
            raise ValueError(f"Expected batch=1 for 4D input, got {a_f.shape}")
        a_3 = a_f[0]
        b_3 = b_f[0]
        squeezed = True
    elif a_f.ndim == 3:
        a_3 = a_f
        b_3 = b_f
    else:
        raise ValueError(f"Expected [C, H, W] or [1, C, H, W] input, got {a_f.shape}")
    c, h, w = int(a_3.shape[0]), int(a_3.shape[1]), int(a_3.shape[2])
    out_3 = np.empty((c, h, w), dtype=np.float32)
    rc = int(_LIB.nmr_slerp_f32(a_3.ctypes.data, b_3.ctypes.data, c, h * w, ctypes.c_float(float(alpha)), out_3.ctypes.data))
    if rc != 0:
        raise RuntimeError(f"nmr_slerp_f32 failed for shape={(c, h, w)}, alpha={alpha}")
    return out_3[None] if squeezed else out_3


def mc_slerp_f32_c(
    a: np.ndarray,
    b: np.ndarray,
    alpha: float,
    motion: ChunkMotionField | None = None,
    *,
    obmc: bool = True,
) -> np.ndarray:
    """Run C99 bidirectional MV-warped SLERP with occlusion fallback on `[C, H, W]` or `[1, C, H, W]`."""
    a_f = np.ascontiguousarray(a, dtype=np.float32)
    b_f = np.ascontiguousarray(b, dtype=np.float32)
    if a_f.shape != b_f.shape:
        raise ValueError(f"Shape mismatch for mc_slerp_f32_c: {a_f.shape} vs {b_f.shape}")
    squeezed = False
    if a_f.ndim == 4:
        if a_f.shape[0] != 1:
            raise ValueError(f"Expected batch=1 for 4D input, got {a_f.shape}")
        a_3 = a_f[0]
        b_3 = b_f[0]
        squeezed = True
    elif a_f.ndim == 3:
        a_3 = a_f
        b_3 = b_f
    else:
        raise ValueError(f"Expected [C, H, W] or [1, C, H, W] input, got {a_f.shape}")

    c, h, w = int(a_3.shape[0]), int(a_3.shape[1]), int(a_3.shape[2])
    out_3 = np.empty((c, h, w), dtype=np.float32)
    if motion is None:
        rc = int(
            _LIB.nmr_mc_slerp_f32(
                a_3.ctypes.data,
                b_3.ctypes.data,
                c,
                h,
                w,
                0,
                0,
                0,
                0,
                4,
                1 if obmc else 0,
                ctypes.c_float(float(alpha)),
                out_3.ctypes.data,
            )
        )
    else:
        gh8, gw8 = (h + 7) // 8, (w + 7) // 8
        mvs_8_c = np.ascontiguousarray(motion.mvs_8, dtype=np.int8)
        split_c = np.ascontiguousarray(motion.split_flags, dtype=np.int8)
        sub_c = np.ascontiguousarray(motion.sub_deltas, dtype=np.int8)
        if mvs_8_c.shape != (gh8, gw8, 2):
            raise ValueError(f"Expected mvs_8 shape {(gh8, gw8, 2)}, got {mvs_8_c.shape}")
        if split_c.shape != (gh8, gw8):
            raise ValueError(f"Expected split_flags shape {(gh8, gw8)}, got {split_c.shape}")
        if sub_c.ndim != 2 or sub_c.shape[1] != 2:
            raise ValueError(f"Expected sub_deltas shape (n_sub, 2), got {sub_c.shape}")
        n_sub = int(sub_c.shape[0])
        rc = int(
            _LIB.nmr_mc_slerp_f32(
                a_3.ctypes.data,
                b_3.ctypes.data,
                c,
                h,
                w,
                mvs_8_c.ctypes.data,
                split_c.ctypes.data,
                sub_c.ctypes.data if n_sub > 0 else 0,
                n_sub,
                int(motion.subpel_scale),
                1 if obmc else 0,
                ctypes.c_float(float(alpha)),
                out_3.ctypes.data,
            )
        )
    if rc != 0:
        raise ValueError(f"nmr_mc_slerp_f32 failed for shape={(c, h, w)}, alpha={alpha}")
    return out_3[None] if squeezed else out_3


def _copy_f32_ptr(ptr: int | None, shape: tuple[int, ...]) -> np.ndarray:
    if not ptr:
        raise RuntimeError("Unexpected NULL pointer from nmr_decoder_t accessor")
    out = np.empty(shape, dtype=np.float32)
    ctypes.memmove(out.ctypes.data, ptr, out.nbytes)
    return out


class NmrV2Decoder:
    """Stateful single-call C99 `.nmrl` v2 container and live-stream chunk decoder."""

    def __init__(self, handle: int) -> None:
        if not handle:
            raise ValueError("Failed to initialize C99 nmr_decoder_t")
        self._handle: int = int(handle)
        info = _NmrHeaderInfoC()
        rc = int(_LIB.nmr_decoder_get_header_info(self._handle, ctypes.byref(info)))
        if rc != 0:
            self.close()
            raise RuntimeError("nmr_decoder_get_header_info failed")
        self.version: int = int(info.version)
        self.quality: int = int(info.quality)
        self.flags: int = int(info.flags)
        self.channels: int = int(info.channels)
        self.fps_num: int = int(info.fps_num)
        self.fps_den: int = int(info.fps_den)
        self.rgb_width: int = int(info.rgb_width)
        self.rgb_height: int = int(info.rgb_height)
        self.n_rgb_frames: int = int(info.n_rgb_frames)
        self.n_chunks: int = int(info.n_chunks)
        self.lat_h: int = int(info.lat_h)
        self.lat_w: int = int(info.lat_w)
        self.prompt_offset: int = int(info.prompt_offset)
        self.prompt_len: int = int(info.prompt_len)
        self.meta_offset: int = int(info.meta_offset)
        self.meta_len: int = int(info.meta_len)
        self.payload_offset: int = int(info.payload_offset)
        self.total_bytes: int = int(info.total_bytes)

    @classmethod
    def from_nmrl(cls, data: bytes | bytearray | memoryview) -> NmrV2Decoder:
        """Initialize a C99 decoder from `.nmrl` v2 header bytes or a full `.nmrl` v2 container."""
        buf = np.frombuffer(data, dtype=np.uint8)
        handle = _LIB.nmr_decoder_init(buf.ctypes.data if buf.size > 0 else 0, int(buf.size))
        if not handle:
            raise ValueError("Invalid or truncated NMR2 container header")
        return cls(handle)

    @classmethod
    def from_live_init(cls, init_bytes: bytes | bytearray | memoryview) -> NmrV2Decoder:
        """Initialize a C99 decoder from `_LIVE_INIT_STRUCT` + transform tables."""
        buf = np.frombuffer(init_bytes, dtype=np.uint8)
        handle = _LIB.nmr_decoder_init_live(buf.ctypes.data if buf.size > 0 else 0, int(buf.size))
        if not handle:
            raise ValueError("Invalid or truncated NMR2 live init buffer")
        return cls(handle)

    def _require_open(self) -> int:
        if not self._handle:
            raise RuntimeError("NmrV2Decoder has already been closed")
        return self._handle

    def close(self) -> None:
        handle = getattr(self, "_handle", 0)
        if handle:
            self._handle = 0
            _LIB.nmr_decoder_destroy(handle)

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> NmrV2Decoder:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def chunk_offset(self, chunk_idx: int) -> int:
        off = int(_LIB.nmr_decoder_get_chunk_offset(self._require_open(), int(chunk_idx)))
        if off < 0:
            raise IndexError(f"Chunk index out of range: {chunk_idx}")
        return off

    def chunk_length(self, chunk_idx: int) -> int:
        ln = int(_LIB.nmr_decoder_get_chunk_length(self._require_open(), int(chunk_idx)))
        if ln < 0:
            raise IndexError(f"Chunk index out of range: {chunk_idx}")
        return ln

    def reset(
        self,
        means: np.ndarray | None = None,
        klt_u: np.ndarray | None = None,
    ) -> None:
        handle = self._require_open()
        if (means is None) != (klt_u is None):
            raise ValueError("means and klt_u must either both be provided or both be None")
        if means is not None and klt_u is not None:
            m_arr = np.ascontiguousarray(means, dtype=np.float32).reshape(-1)
            u_arr = np.ascontiguousarray(klt_u, dtype=np.float32)
            if m_arr.shape != (self.channels,):
                raise ValueError(f"Expected means shape ({self.channels},), got {means.shape}")
            if u_arr.shape != (self.channels, self.channels):
                raise ValueError(f"Expected klt_u shape {(self.channels, self.channels)}, got {klt_u.shape}")
            rc = int(_LIB.nmr_decoder_reset(handle, m_arr.ctypes.data, u_arr.ctypes.data))
        else:
            rc = int(_LIB.nmr_decoder_reset(handle, 0, 0))
        if rc != 0:
            raise RuntimeError("nmr_decoder_reset failed")

    def decode_chunk(
        self,
        chunk_bytes: bytes | bytearray | memoryview,
        *,
        unproject: bool = True,
        out: np.ndarray | None = None,
        max_tier: int = 2,
    ) -> np.ndarray | None:
        """Decode one NMR2 chunk in a single C99 call, optionally capping progressive tier ``0..2``."""
        handle = self._require_open()
        buf = np.frombuffer(chunk_bytes, dtype=np.uint8)
        if buf.size == 0:
            raise ValueError("Empty NMR2 chunk payload")
        if unproject:
            if out is None:
                out_arr = np.empty((self.channels, self.lat_h, self.lat_w), dtype=np.float32)
            else:
                if (
                    out.dtype != np.float32
                    or not out.flags.c_contiguous
                    or out.shape != (self.channels, self.lat_h, self.lat_w)
                ):
                    raise ValueError(
                        f"Expected contiguous float32 out shape {(self.channels, self.lat_h, self.lat_w)}, "
                        f"got dtype={out.dtype}, shape={out.shape}"
                    )
                out_arr = out
            out_ptr = out_arr.ctypes.data
        else:
            out_arr = None
            out_ptr = 0
        rc = int(
            _LIB.nmr_decoder_decode_chunk_tier(
                handle,
                buf.ctypes.data,
                int(buf.size),
                1 if unproject else 0,
                int(max_tier),
                out_ptr,
            )
        )
        if rc != 0:
            raise ValueError(f"Corrupt or invalid NMR2 chunk payload (tag=0x{int(buf[0]):02x})")
        return out_arr

    @property
    def means(self) -> np.ndarray:
        return _copy_f32_ptr(_LIB.nmr_decoder_get_means(self._require_open()), (self.channels,))

    @property
    def scales(self) -> np.ndarray:
        return _copy_f32_ptr(_LIB.nmr_decoder_get_scales(self._require_open()), (self.channels,))

    @property
    def klt_u(self) -> np.ndarray:
        return _copy_f32_ptr(
            _LIB.nmr_decoder_get_klt_u(self._require_open()), (self.channels, self.channels)
        )

    @property
    def klt_inv_w(self) -> np.ndarray:
        return _copy_f32_ptr(
            _LIB.nmr_decoder_get_klt_inv_w(self._require_open()), (self.channels, self.channels)
        )

    @property
    def z_hat_prev(self) -> np.ndarray | None:
        ptr = _LIB.nmr_decoder_get_z_hat_prev(self._require_open())
        if not ptr:
            return None
        return _copy_f32_ptr(ptr, (self.channels, self.lat_h, self.lat_w))

    def last_motion_field(self) -> ChunkMotionField | None:
        """Return compact decoded MV metadata for the last chunk, or ``None`` for intra chunks."""
        handle = self._require_open()
        mv_info = _NmrMvInfoC()
        rc = int(_LIB.nmr_decoder_get_mv_info(handle, ctypes.byref(mv_info)))
        if rc != 0:
            raise RuntimeError("nmr_decoder_get_mv_info failed")
        if mv_info.has_mv == 0:
            return None
        bh, bw, n_sub = int(mv_info.bh), int(mv_info.bw), int(mv_info.n_sub)
        mvs_8 = _copy_i8_ptr(_LIB.nmr_decoder_get_mvs_8(handle), (bh, bw, 2))
        split_flags = _copy_i8_ptr(_LIB.nmr_decoder_get_split_flags(handle), (bh, bw))
        sub_deltas = (
            _copy_i8_ptr(_LIB.nmr_decoder_get_sub_deltas(handle), (n_sub, 2))
            if n_sub > 0
            else np.zeros((0, 2), dtype=np.int8)
        )
        return ChunkMotionField(
            mvs_8=mvs_8,
            split_flags=split_flags,
            sub_deltas=sub_deltas,
            subpel_scale=int(mv_info.subpel_scale),
            obmc=bool(mv_info.obmc),
        )

