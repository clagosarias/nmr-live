"""Unit tests for streaming SHA-256 digests and urlopen downloads in setup_models and site_assets."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import sys
import types
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from nmr_live import decoders_mlx, setup_models

REPO_ROOT = Path(__file__).resolve().parents[1]


class _FailingStream:
    """File-like response that yields one chunk and then fails mid-stream."""

    def __init__(self, chunk: bytes, exc: BaseException) -> None:
        self._chunk = chunk
        self._exc = exc
        self._sent = False

    def read(self, size: int = -1) -> bytes:
        if not self._sent:
            self._sent = True
            return self._chunk
        raise self._exc

    def __enter__(self) -> _FailingStream:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


def _load_site_assets_module(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> types.ModuleType:
    """Import web/site_assets.py with lightweight stubs for optional ONNX/OpenCV deps."""
    fake_export = types.ModuleType("export_lighttae_onnx")
    fake_export.MODEL = tmp_path / "lighttae_v2_fp16.onnx"
    fake_export.WEIGHTS = tmp_path / "weights" / "lighttaew2_1_v2.safetensors"
    fake_export.session = lambda *a, **kw: None
    fake_export.decode_step = lambda *a, **kw: (None, None)
    fake_export.initial_state = lambda *a, **kw: {}

    monkeypatch.setitem(sys.modules, "export_lighttae_onnx", fake_export)
    if "cv2" not in sys.modules:
        monkeypatch.setitem(sys.modules, "cv2", types.ModuleType("cv2"))

    spec = importlib.util.spec_from_file_location("site_assets_under_test", REPO_ROOT / "web" / "site_assets.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b"small checkpoint payload",
        bytes(range(256)) * 1200,  # > 256 KiB to span multiple file_digest chunks
    ],
)
def test_sha256_file_matches_hashlib_sha256(tmp_path: Path, payload: bytes) -> None:
    target = tmp_path / "artifact.bin"
    target.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()
    assert setup_models._sha256_file(target) == expected


def test_site_assets_sha256_file_matches_hashlib_sha256(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    site_assets = _load_site_assets_module(monkeypatch, tmp_path)
    payload = bytes(range(256)) * 1200
    model_path = tmp_path / "lighttae_v2_fp16.onnx"
    model_path.write_bytes(payload)
    assert site_assets._sha256_file(model_path) == hashlib.sha256(payload).hexdigest()


def test_setup_playback_decoders_streams_with_timeout_and_atomic_replace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    taev_dir = tmp_path / "taev"
    monkeypatch.setattr(setup_models, "TAEV_CACHE_DIR", taev_dir)
    monkeypatch.setattr(setup_models, "_ensure_hf_weight", lambda *a, **kw: tmp_path / "noop")

    payloads = {
        "taehv.py": b"# taehv source\n" * 100,
        "taew2_1.pth": bytes(range(256)) * 512,
    }
    urlopen_calls: list[tuple[str, float | None]] = []
    verified_paths: list[tuple[Path, str]] = []

    def fake_urlopen(url: str, timeout: float | None = None) -> io.BytesIO:
        urlopen_calls.append((url, timeout))
        filename = url.rsplit("/", 1)[-1]
        return io.BytesIO(payloads[filename])

    def fake_verify(path: Path, expected: str, label: str) -> None:
        # Must verify inside a TemporaryDirectory under TAEV_CACHE_DIR before atomic replace.
        assert path.parent != taev_dir
        assert path.parent.parent == taev_dir
        assert not (taev_dir / label).exists()
        assert path.read_bytes() == payloads[label]
        verified_paths.append((path, label))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(setup_models, "_verify_sha256", fake_verify)

    setup_models.setup_playback_decoders()

    assert len(urlopen_calls) == 2
    for url, timeout in urlopen_calls:
        assert url.startswith("https://raw.githubusercontent.com/madebyollin/taehv/")
        assert timeout is not None and timeout > 0

    assert [label for _, label in verified_paths] == ["taehv.py", "taew2_1.pth"]
    assert (taev_dir / "taehv.py").read_bytes() == payloads["taehv.py"]
    assert (taev_dir / "taew2_1.pth").read_bytes() == payloads["taew2_1.pth"]
    # Temporary directories must be cleaned up, leaving only the two published artifacts.
    assert sorted(p.name for p in taev_dir.iterdir()) == ["taehv.py", "taew2_1.pth"]


@pytest.mark.parametrize(
    "exc",
    [
        TimeoutError("socket timed out"),
        urllib.error.URLError("connection refused"),
    ],
)
def test_setup_playback_decoders_cleans_temp_on_download_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, exc: BaseException
) -> None:
    taev_dir = tmp_path / "taev"
    monkeypatch.setattr(setup_models, "TAEV_CACHE_DIR", taev_dir)
    monkeypatch.setattr(setup_models, "_ensure_hf_weight", lambda *a, **kw: tmp_path / "noop")

    def failing_urlopen(url: str, timeout: float | None = None):
        raise exc

    monkeypatch.setattr(urllib.request, "urlopen", failing_urlopen)

    with pytest.raises(type(exc)):
        setup_models.setup_playback_decoders()

    assert taev_dir.is_dir()
    assert list(taev_dir.iterdir()) == []


def test_setup_playback_decoders_cleans_temp_on_midstream_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    taev_dir = tmp_path / "taev"
    monkeypatch.setattr(setup_models, "TAEV_CACHE_DIR", taev_dir)
    monkeypatch.setattr(setup_models, "_ensure_hf_weight", lambda *a, **kw: tmp_path / "noop")

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda url, timeout=None: _FailingStream(b"partial-bytes", OSError("connection reset")),
    )

    with pytest.raises(OSError, match="connection reset"):
        setup_models.setup_playback_decoders()

    assert list(taev_dir.iterdir()) == []


def test_setup_playback_decoders_cleans_temp_on_digest_mismatch_and_preserves_existing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    taev_dir = tmp_path / "taev"
    taev_dir.mkdir(parents=True)
    # Pre-populate taehv.py so it takes the cached-file verification branch.
    existing = taev_dir / "taehv.py"
    existing_bytes = b"cached-taehv"
    existing.write_bytes(existing_bytes)

    monkeypatch.setattr(setup_models, "TAEV_CACHE_DIR", taev_dir)
    monkeypatch.setattr(setup_models, "_ensure_hf_weight", lambda *a, **kw: tmp_path / "noop")

    real_verify = decoders_mlx._verify_sha256

    def verify_cached_or_real(path: Path, expected: str, label: str) -> None:
        if path == existing:
            return
        real_verify(path, expected, label)

    monkeypatch.setattr(setup_models, "_verify_sha256", verify_cached_or_real)
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout=None: io.BytesIO(b"corrupted weights"))

    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        setup_models.setup_playback_decoders()

    # Existing cached artifact is intact; corrupted weight was not published; temp dir cleaned up.
    assert existing.read_bytes() == existing_bytes
    assert not (taev_dir / "taew2_1.pth").exists()
    assert [p.name for p in taev_dir.iterdir()] == ["taehv.py"]


def test_site_assets_download_weights_streams_with_timeout_and_atomic_replace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    site_assets = _load_site_assets_module(monkeypatch, tmp_path)
    weights_path = tmp_path / "cache" / "lighttaew2_1_v2.safetensors"
    payload = b"lighttae-weights-payload" * 100
    payload_sha = hashlib.sha256(payload).hexdigest()

    urlopen_calls: list[tuple[str, float | None]] = []

    def fake_urlopen(url: str, timeout: float | None = None) -> io.BytesIO:
        urlopen_calls.append((url, timeout))
        return io.BytesIO(payload)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(decoders_mlx, "LIGHTTAEW2_1_V2_SHA256", payload_sha)

    site_assets._download_weights(weights_path)

    assert len(urlopen_calls) == 1
    url, timeout = urlopen_calls[0]
    assert url.endswith("/lighttaew2_1_v2.safetensors")
    assert timeout is not None and timeout > 0
    assert weights_path.read_bytes() == payload
    assert [p.name for p in weights_path.parent.iterdir()] == ["lighttaew2_1_v2.safetensors"]

    # Calling again when already present should not hit the network.
    site_assets._download_weights(weights_path)
    assert len(urlopen_calls) == 1


def test_site_assets_download_weights_cleans_temp_on_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    site_assets = _load_site_assets_module(monkeypatch, tmp_path)
    weights_path = tmp_path / "cache" / "lighttaew2_1_v2.safetensors"

    # 1. Mid-stream network error cleans up temp dir.
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda url, timeout=None: _FailingStream(b"partial", TimeoutError("read timed out")),
    )
    with pytest.raises(TimeoutError, match="read timed out"):
        site_assets._download_weights(weights_path)
    assert not weights_path.exists()
    assert list(weights_path.parent.iterdir()) == []

    # 2. Digest mismatch cleans up temp dir.
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout=None: io.BytesIO(b"wrong digest bytes"))
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        site_assets._download_weights(weights_path)
    assert not weights_path.exists()
    assert list(weights_path.parent.iterdir()) == []


def test_no_legacy_urlretrieve_in_setup_or_site_assets() -> None:
    assert "urlretrieve" not in (REPO_ROOT / "nmr_live" / "setup_models.py").read_text()
    assert "urlretrieve" not in (REPO_ROOT / "web" / "site_assets.py").read_text()
