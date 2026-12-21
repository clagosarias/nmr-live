"""Generate the static gallery from the actual first causal frame of each clip."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import urllib.request

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from export_lighttae_onnx import MODEL, WEIGHTS, session, decode_step, initial_state
from export_lighttae_int8 import OUTPUT as INT8_MODEL
from nmr_live import iter_nmrl_chunks, unpack_nmrl_header

_DOWNLOAD_TIMEOUT_S = 60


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


if __name__ == '__main__':
    if sys.argv[1] == 'weights':
        _download_weights(WEIGHTS)
        sys.exit()
    demos = Path(sys.argv[1]) / 'demos'
    clips = json.loads((demos/'benchmarks.json').read_text())['clips']
    runtime = session(MODEL)
    gallery = []
    for c in clips:
        path = demos/c['name']
        data = path.read_bytes()
        header = unpack_nmrl_header(data)
        _, z = next(iter_nmrl_chunks(data))
        frames, _ = decode_step(runtime, z[0], initial_state(header.lat_h, header.lat_w), True)
        thumb = path.with_suffix('.jpg')
        if not cv2.imwrite(str(thumb), frames[0, :, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90]):
            raise RuntimeError(f'Cannot write {thumb}')
        gallery.append(dict(name=path.name, title=c['title'], thumbnail=thumb.name, bytes=len(data),
                            width=header.lat_w*8, height=header.lat_h*8, frames=header.n_rgb_frames, fps=header.fps))
    (demos/'manifest.json').write_text(json.dumps(gallery, indent=2)+'\n')
    digest = _sha256_file(MODEL)
    url = os.environ.get('MODEL_URL') or f"./{MODEL.name}?v={digest[:16]}"
    native_digest = _sha256_file(INT8_MODEL)
    native_url = os.environ.get('NATIVE_MODEL_URL') or f"./{INT8_MODEL.name}?v={native_digest[:16]}"
    (demos.parent/'config.js').write_text(
        f'export const MODEL_URL = {json.dumps(url)};\n'
        f'export const NATIVE_MODEL_URL = {json.dumps(native_url)};\n'
    )
    index_path = demos.parent/'index.html'
    if index_path.exists():
        html = index_path.read_text(encoding='utf-8')
        html = html.replace('./lighttae_v2_int8.bin', native_url)
        index_path.write_text(html, encoding='utf-8')
