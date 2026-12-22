"""Declarative static site staging, asset discovery, and gallery builder."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory
import time
import urllib.request

import cv2

ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / 'web'
sys.path.insert(0, str(ROOT / 'scripts'))
from export_lighttae_onnx import MODEL, WEIGHTS, session, decode_step, initial_state
from nmr_live import iter_nmrl_chunks, unpack_nmrl_header

INT8_MODEL = WEB_DIR / 'build' / 'lighttae_v2_int8.bin'

_DOWNLOAD_TIMEOUT_S = 60

# Declarative asset manifest (P5): single source of truth replacing imperative shell copy lists.
SITE_ROOT_FILES = ('index.html', 'embed.html', 'styles.css', 'NOTICE.txt')
SITE_BUILD_FILES = ('nmr_wasm.js', 'nmr_wasm.wasm', 'lighttae_v2_fp16.onnx', 'lighttae_v2_int8.bin')
ORT_DIST_FILES = (
    'ort.webgpu.min.mjs',
    'ort.jspi.min.mjs',
    'ort.wasm.min.mjs',
    'ort-wasm-simd-threaded.mjs',
    'ort-wasm-simd-threaded.wasm',
    'ort-wasm-simd-threaded.jspi.mjs',
    'ort-wasm-simd-threaded.jspi.wasm',
    'ort-wasm-simd-threaded.asyncify.mjs',
    'ort-wasm-simd-threaded.asyncify.wasm',
)
REMOTE_LICENSES = (
    ('https://www.apache.org/licenses/LICENSE-2.0.txt', 'LICENSE.txt'),
    ('https://raw.githubusercontent.com/microsoft/onnxruntime/v1.31.1/LICENSE', 'ort/LICENSE'),
    ('https://raw.githubusercontent.com/microsoft/onnxruntime/v1.31.1/ThirdPartyNotices.txt', 'ort/ThirdPartyNotices.txt'),
)


def _sha256_file(path: Path) -> str:
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def _download_weights(weights_path: Path = WEIGHTS, *, timeout: float = _DOWNLOAD_TIMEOUT_S) -> None:
    if weights_path.exists():
        return
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    rev = '043793f3b3a2ea8db7d0ed8b5a0e8134436d529b'
    url = f'https://huggingface.co/lightx2v/Autoencoders/resolve/{rev}/{weights_path.name}'
    from nmr_live.decoders_mlx import _verify_sha256, LIGHTTAEW2_1_V2_SHA256

    with TemporaryDirectory(dir=weights_path.parent) as tmp_dir:
        tmp = Path(tmp_dir) / weights_path.name
        with urllib.request.urlopen(url, timeout=timeout) as resp, tmp.open('wb') as out:
            shutil.copyfileobj(resp, out)
        _verify_sha256(tmp, LIGHTTAEW2_1_V2_SHA256, tmp.name)
        tmp.replace(weights_path)


def discover_icons(web_dir: Path = WEB_DIR) -> list[str]:
    """Auto-discover every Lucide icon referenced by web/index.html or web/src/**/*.js."""
    icons: set[str] = set()
    index_html = (web_dir / 'index.html').read_text(encoding='utf-8')
    icons.update(re.findall(r'data-icon="([a-z0-9-]+)"', index_html))

    styles_css = web_dir / 'styles.css'
    if styles_css.is_file():
        icons.update(re.findall(r'\./icons/([a-z0-9-]+)\.svg', styles_css.read_text(encoding='utf-8')))

    src_dir = web_dir / 'src'
    if src_dir.is_dir():
        for js_path in src_dir.rglob('*.js'):
            text = js_path.read_text(encoding='utf-8')
            for m in re.finditer(r"icon\([^,]+,\s*([^)]+)\)", text):
                icons.update(re.findall(r"'([a-z0-9-]+)'", m.group(1)))
                icons.update(re.findall(r'"([a-z0-9-]+)"', m.group(1)))
    return sorted(icons)


def _download_file(url: str, dest: Path, *, timeout: float = _DOWNLOAD_TIMEOUT_S, retries: int = 3) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            with TemporaryDirectory(dir=dest.parent) as tmp_dir:
                tmp = Path(tmp_dir) / dest.name
                with urllib.request.urlopen(url, timeout=timeout) as resp, tmp.open('wb') as out:
                    shutil.copyfileobj(resp, out)
                tmp.replace(dest)
                return
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(0.5 * (attempt + 1))
    assert last_err is not None
    raise last_err


def _stage_licenses(out_dir: Path) -> None:
    existing_site = ROOT / 'site'
    for url, rel in REMOTE_LICENSES:
        dest = out_dir / rel
        cached = existing_site / rel
        if cached.is_file():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cached, dest)
            continue
        _download_file(url, dest)


def _generate_gallery_and_config(out_dir: Path) -> None:
    demos = out_dir / 'demos'
    clips = json.loads((demos / 'benchmarks.json').read_text(encoding='utf-8'))['clips']
    runtime = session(MODEL)
    gallery = []
    for c in clips:
        path = demos / c['name']
        data = path.read_bytes()
        header = unpack_nmrl_header(data)
        _, z = next(iter_nmrl_chunks(data))
        frames, _ = decode_step(runtime, z[0], initial_state(header.lat_h, header.lat_w), True)
        thumb = path.with_suffix('.jpg')
        if not cv2.imwrite(str(thumb), frames[0, :, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90]):
            raise RuntimeError(f'Cannot write {thumb}')
        gallery.append(dict(
            name=path.name,
            title=c['title'],
            thumbnail=thumb.name,
            bytes=len(data),
            width=header.lat_w * 8,
            height=header.lat_h * 8,
            frames=header.n_rgb_frames,
            fps=header.fps,
        ))
    (demos / 'manifest.json').write_text(json.dumps(gallery, indent=2) + '\n', encoding='utf-8')
    digest = _sha256_file(MODEL)
    url = os.environ.get('MODEL_URL') or f'./{MODEL.name}?v={digest[:16]}'
    native_digest = _sha256_file(INT8_MODEL)
    native_url = os.environ.get('NATIVE_MODEL_URL') or f'./{INT8_MODEL.name}?v={native_digest[:16]}'
    (out_dir / 'config.js').write_text(
        f'export const MODEL_URL = {json.dumps(url)};\n'
        f'export const NATIVE_MODEL_URL = {json.dumps(native_url)};\n',
        encoding='utf-8',
    )
    index_path = out_dir / 'index.html'
    if index_path.exists():
        html = index_path.read_text(encoding='utf-8')
        html = html.replace('./lighttae_v2_int8.bin', native_url)
        index_path.write_text(html, encoding='utf-8')


def stage_site(out_dir: Path) -> None:
    """Stage the complete Static Studio site from declarative asset manifests."""
    (out_dir / 'demos').mkdir(parents=True, exist_ok=True)
    (out_dir / 'ort').mkdir(parents=True, exist_ok=True)
    (out_dir / 'icons').mkdir(parents=True, exist_ok=True)

    for name in SITE_ROOT_FILES:
        shutil.copy2(WEB_DIR / name, out_dir / name)
    for name in SITE_BUILD_FILES:
        shutil.copy2(WEB_DIR / 'build' / name, out_dir / name)

    # Copy web/src recursively so nested modules (e.g. backends/*) always stage cleanly.
    shutil.copytree(WEB_DIR / 'src', out_dir / 'src', dirs_exist_ok=True)
    shutil.copy2(ROOT / 'nmr_live' / 'static' / 'benchmarks_core.js', out_dir / 'src' / 'benchmarks_core.js')

    # Auto-discovered Lucide icons + license.
    icons_src = WEB_DIR / 'node_modules' / 'lucide-static' / 'icons'
    for icon_name in discover_icons(WEB_DIR):
        icon_file = icons_src / f'{icon_name}.svg'
        if not icon_file.is_file():
            raise FileNotFoundError(f'Missing lucide icon referenced by UI: {icon_file}')
        shutil.copy2(icon_file, out_dir / 'icons' / f'{icon_name}.svg')
    shutil.copy2(WEB_DIR / 'node_modules' / 'lucide-static' / 'LICENSE', out_dir / 'icons' / 'LICENSE.txt')

    # Demos + benchmarks.json.
    demos_src = ROOT / 'assets' / 'demos'
    for nmrl in sorted(demos_src.glob('*.nmrl')):
        shutil.copy2(nmrl, out_dir / 'demos' / nmrl.name)
    shutil.copy2(demos_src / 'benchmarks.json', out_dir / 'demos' / 'benchmarks.json')

    # ONNX Runtime Web dist files.
    ort_src = WEB_DIR / 'node_modules' / 'onnxruntime-web' / 'dist'
    for name in ORT_DIST_FILES:
        shutil.copy2(ort_src / name, out_dir / 'ort' / name)

    _stage_licenses(out_dir)
    _generate_gallery_and_config(out_dir)


if __name__ == '__main__':
    if len(sys.argv) >= 2 and sys.argv[1] == 'weights':
        _download_weights(WEIGHTS)
        sys.exit()
    if len(sys.argv) >= 3 and sys.argv[1] == 'stage':
        stage_site(Path(sys.argv[2]))
        sys.exit()
    _generate_gallery_and_config(Path(sys.argv[1]))
