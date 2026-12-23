"""Verify every staged file over plain HTTP, including MIME types used by modules."""
import hashlib
import os
from pathlib import Path
from urllib.request import urlopen

site = Path(__file__).resolve().parents[1] / "site"
base_url = os.environ.get("STUDIO_URL", "http://127.0.0.1:8790/")
files = [p for p in site.rglob("*") if p.is_file()]
expected = {
    "index.html",
    "embed.html",
    "src/index.js",
    "src/nmr_player.js",
    "src/nmr_video_element.js",
    "nmr_wasm.wasm",
    "lighttae_v2_fp16.onnx",
    "lighttae_v2_int8.bin",
    "demos/benchmarks.json",
    "demos/manifest.json",
    "config.js",
    "src/benchmarks_core.js",
    "src/studio.js",
    "src/profiles.js",
    "src/playback_fsm.js",
    "src/latent_store.js",
    "src/decoder.js",
    "src/lighttae_webgpu.js",
    "src/webgpu_present.js",
    "src/backends/common.js",
    "src/backends/native_webgpu.js",
    "src/backends/ort_loader.js",
    "src/backends/ort_webgpu.js",
    "src/backends/ort_wasm.js",
    "src/backends/supervisor.js",
}
for path in (site.parent / "assets/demos").glob("*.nmrl"):
    expected.update(["demos/" + path.name, "demos/" + path.stem + ".jpg"])
missing = expected.difference(p.relative_to(site).as_posix() for p in files)
assert not missing, f"Missing expected staged files: {sorted(missing)}"
for path in files:
    name = path.relative_to(site).as_posix()
    with urlopen(base_url + name, timeout=10) as r:
        assert r.status == 200, name
        assert hashlib.sha256(r.read()).digest() == hashlib.sha256(path.read_bytes()).digest(), name
        if path.suffix in (".mjs", ".js"):
            assert "javascript" in r.headers.get_content_type(), name
        if path.suffix == ".wasm":
            assert r.headers.get_content_type() == "application/wasm", name
        if path.suffix in (".wasm", ".onnx", ".bin"):
            print(f"{name}: {path.stat().st_size:,} bytes")
print(f"{len(files)} files match HTTP 200 responses. Total {sum(p.stat().st_size for p in files):,} bytes")
