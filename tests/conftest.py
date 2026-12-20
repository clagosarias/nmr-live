"""Shared constants, demo hash reference table, and helpers for NMR Live tests."""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import http.client
import math
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nmr_live.codec import (
    NMR2_FLAG_OBMC,
    QUALITY_TIERS_V2,
    _decode_v2_chunk,
    unpack_nmrl,
)

DEMOS_DIR = Path(__file__).resolve().parents[1] / "assets" / "demos"

# Exact bit-identical hashes verified on both Linux x86_64 and Apple Silicon ARM64 (FMA 1-ULP difference)
EXPECTED_DEMO_HASHES: dict[str, set[str]] = {
    "alpine_lake.nmrl": {
        "1190cbd2505153e33b35954c816797cb8fb5c4dd060497a7c073573d2897bd8a",
        "214dad97aff3de12e502c7845d046bde89ecf2740a45520f81b5a00572221caf",
    },
    "bioluminescent_waves.nmrl": {
        "f43efd62e3bf67322c993bb3081f46aa0c6b9d9a8ee3f3c4afb36c50561b3039",
        "69eb18a850cffb6c5c437ad385a0cd50f0f503b43769ac2383380e9a236e361d",
    },
    "cafe_conversation.nmrl": {
        "87f95b32c2eb2cf728d7e5d0ef9e2007609ea8811d7249c3b62c6581f70b2616",
        "f3d34d4087d0a421c3dbd237736e01e7394898bac3905c94e5e0676e907b77f8",
    },
    "golden_retriever_meadow.nmrl": {
        "82d91c2c129f63f1129cd0dd61606c333fca6a3b01d2a2e832a7bb665f7ffc21",
        "07ce69b28b20a06ee747e40bd54d35602f924b8386f4a7435775d5ef0d1807b6",
    },
    "live_steered_demo.nmrl": {
        "06f18313c30ceea51c6bdcc37e6c668e05cf7de7cf284d1b67a02717d4db99f1",
        "219903c65d703da6fa63f2290dc85975d032c8d62e7e7050be696414502f1770",
    },
    "morph_alpine_waves.nmrl": {
        "611210b3d301c4c2e868abad1d15a27b4139262101841d40d75ed8c4c17a29b2",
        "af811fdbbac948fc86d43d4560e5353d400fbb75f59fcc6051b13df3d7229f28",
    },
}


def verify_demo_decode_hashes(
    demos_dir: Path = DEMOS_DIR,
    expected_hashes: dict[str, set[str]] = EXPECTED_DEMO_HASHES,
    *,
    require_all: bool = True,
    check_obmc_cleared: bool = False,
) -> None:
    """Verify bit-identical C99 reference decode hashes and fused BLAS parity for demo clips."""
    for name, expected_shas in expected_hashes.items():
        p = demos_dir / name
        if require_all:
            assert p.is_file(), f"Missing demo asset: {p}"
        elif not p.is_file():
            continue
        raw = p.read_bytes()
        z, hdr, audit = unpack_nmrl(raw)
        if check_obmc_cleared:
            assert (hdr.flags & NMR2_FLAG_OBMC) == 0
        assert sum(audit.values()) == len(raw)
        assert z.dtype == np.float32
        # Verify exact reference einsum decode hash + fused BLAS parity
        base_step = QUALITY_TIERS_V2[hdr.quality]
        inv_w = 1.0 / np.maximum(hdr.scales, 1e-6)
        klt_t = hdr.klt_u.T
        z_ref = np.empty_like(z)
        z_hat_prev = None
        for t in range(hdr.n_chunks):
            off, ln = hdr.chunk_offsets[t], hdr.chunk_lengths[t]
            z_hat_cur = _decode_v2_chunk(
                raw[off : off + ln],
                z_hat_prev,
                hdr.channels,
                hdr.lat_h,
                hdr.lat_w,
                base_step,
                subpel_scale=2,
                obmc=False,
            )
            z_hat_prev = z_hat_cur
            z_ref[0, :, t, :, :] = (
                np.einsum("ck,khw->chw", klt_t, z_hat_cur) * inv_w[:, None, None] + hdr.means[:, None, None]
            ).astype(np.float32)
        actual_sha = hashlib.sha256(np.ascontiguousarray(z_ref, dtype=np.float32).tobytes()).hexdigest()
        assert actual_sha in expected_shas, f"Decoded latent hash mismatch for {name}: {actual_sha}"
        assert np.allclose(z, z_ref, atol=5e-6, rtol=0.0), f"Fused KLT BLAS drift on {name}"


class _CausalFakeDecoder:
    """Deterministic causal decoder whose output depends on accumulated temporal state."""

    def __init__(self, tag: int = 0) -> None:
        self.tag = int(tag)
        self.decode_calls = 0
        self.reset_state()

    def reset_state(self) -> None:
        self._mem: dict[int, np.ndarray] = {}
        self._emitted = 0

    def save_state(self) -> tuple[dict[int, np.ndarray], int]:
        return (dict(self._mem), int(self._emitted))

    def load_state(self, state: tuple[dict[int, np.ndarray], int] | None) -> None:
        if state is None:
            self.reset_state()
            return
        mem, emitted = state
        self._mem = dict(mem)
        self._emitted = int(emitted)

    def decode_chunk(self, z_chunk: np.ndarray) -> np.ndarray:
        self.decode_calls += 1
        arr = np.asarray(z_chunk, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[None]
        prev = self._mem.get(0)
        acc = arr if prev is None else (0.5 * prev + 0.5 * arr)
        self._mem[0] = acc
        self._emitted += 1
        val = int(np.clip(round(float(np.mean(acc)) * 40.0 + 100.0 + self.tag * 17 + self._emitted * 9), 0, 255))
        frame = np.full((1, 16, 16, 3), val, dtype=np.uint8)
        frame[0, :, :, 1] = (val + self._emitted * 13) % 256
        frame[0, :, :, 2] = (val + self.tag * 29) % 256
        return frame


class _MemWriter:
    """In-memory writable buffer test double for streaming responses."""

    def __init__(self) -> None:
        self.buf = bytearray()

    def write(self, b: bytes) -> int:
        self.buf.extend(b)
        return len(b)

    def flush(self) -> None:
        return


class _FakeEnhancer:
    """2x nearest-neighbor upscaling enhancer test double."""

    def enhance_frames(self, frames: np.ndarray) -> np.ndarray:
        return np.repeat(np.repeat(frames, 2, axis=1), 2, axis=2)


class _CountingReader:
    """Binary file wrapper that appends byte counts from each read() call to read_log."""

    def __init__(self, f, read_log: list[int]) -> None:
        self._f = f
        self._read_log = read_log

    def read(self, n: int = -1):
        buf = self._f.read(n)
        self._read_log.append(len(buf))
        return buf

    def seek(self, offset: int, whence: int = 0):
        return self._f.seek(offset, whence)

    def tell(self):
        return self._f.tell()

    def fileno(self):
        return self._f.fileno()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return self._f.__exit__(*exc)


class _TrackingLock:
    """Lock wrapper tracking the owning thread ID for contention checks."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.owner_tid: int | None = None

    def __enter__(self) -> _TrackingLock:
        self._lock.acquire()
        self.owner_tid = threading.get_ident()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.owner_tid = None
        self._lock.release()
        return False

    def is_held_by_current_thread(self) -> bool:
        return self.owner_tid == threading.get_ident()

    def locked(self) -> bool:
        return self._lock.locked()


def _make_scene_cut_latents(seed: int = 1234, n_before: int = 4, n_after: int = 4) -> np.ndarray:
    """Build a deterministic two-scene latent sequence with an abrupt cut at chunk `n_before`."""
    rng = np.random.default_rng(seed)
    h, w = 32, 48
    ys = np.linspace(0.0, math.pi, h, dtype=np.float32)[:, None]
    xs = np.linspace(0.0, math.pi, w, dtype=np.float32)[None, :]

    scene_a = np.zeros((1, 16, 1, h, w), dtype=np.float32)
    scene_b = np.zeros((1, 16, 1, h, w), dtype=np.float32)
    for c in range(16):
        amp = 1.6 / (1.0 + 0.08 * c)
        scene_a[0, c, 0] = np.sin(1.3 * xs + 0.25 * c) * np.cos(1.1 * ys) * amp
        scene_b[0, c, 0] = -np.cos(2.7 * xs - 0.4 * c) * np.sin(2.1 * ys + 0.3 * c) * amp

    chunks_a = [np.roll(scene_a, shift=t, axis=4) for t in range(n_before)]
    chunks_b = [np.roll(scene_b, shift=-t, axis=3) for t in range(n_after)]
    z = np.concatenate(chunks_a + chunks_b, axis=2)
    z += rng.normal(0.0, 0.03, size=z.shape).astype(np.float32)
    return z


def _parse_binary_packets(raw: bytes) -> list[tuple[dict, list[bytes], list[bytes]]]:
    import json
    import struct

    out: list[tuple[dict, list[bytes], list[bytes]]] = []
    pos = 0
    while pos < len(raw):
        assert pos + 4 <= len(raw), "Truncated binary packet header length"
        (hdr_len,) = struct.unpack(">I", raw[pos : pos + 4])
        pos += 4
        assert pos + hdr_len <= len(raw), "Truncated binary packet header"
        header = json.loads(raw[pos : pos + hdr_len].decode("utf-8"))
        pos += hdr_len
        frames: list[bytes] = []
        for sz in header.get("frame_sizes", []):
            assert pos + sz <= len(raw), "Truncated binary frame payload"
            frames.append(raw[pos : pos + sz])
            pos += sz
        ref_frames: list[bytes] = []
        for sz in header.get("ref_frame_sizes", []):
            assert pos + sz <= len(raw), "Truncated binary ref frame payload"
            ref_frames.append(raw[pos : pos + sz])
            pos += sz
        out.append((header, frames, ref_frames))
    assert pos == len(raw)
    return out


def _make_fake_causal_streamer_module(
    *,
    block_latents: list[np.ndarray],
    step_delay_s: float = 0.0,
    on_before_block=None,
    on_after_block=None,
):
    import time
    import types

    mod = types.ModuleType("nmr_live.causal_wan_mlx")

    class _FakeCausalWanMlxStreamer:
        def __init__(self, *, prompt: str, height: int, width: int, seed: int = 42, **kwargs) -> None:
            self.prompt = prompt
            self.height = height
            self.width = width
            self.seed = seed
            self._idx = 0
            self.closed = False

        def step_block(self, *, prompt: str | None = None, transition_blocks: int = 2):
            idx = self._idx
            if on_before_block is not None:
                on_before_block(idx)
            if prompt:
                self.prompt = prompt
            if step_delay_s > 0.0:
                time.sleep(step_delay_s)
            z_blk = block_latents[idx % len(block_latents)]
            self._idx += 1
            info = {
                "block_idx": idx,
                "prompt": self.prompt,
                "steer_s": 0.0,
                "steer_alpha": 1.0,
                "steer_progress": "",
                "block_total_s": round(step_delay_s, 3),
                "peak_mem_gb": 1.0,
            }
            if on_after_block is not None:
                on_after_block(idx)
            return z_blk, info

        def close(self) -> None:
            self.closed = True

    mod.CausalWanMlxStreamer = _FakeCausalWanMlxStreamer
    return mod


def _build_klt_refresh_p_chunk(
    cur_klt: np.ndarray,
    z_hat_prev_rot: np.ndarray,
    means: np.ndarray,
    klt_u: np.ndarray,
    base_step: float,
    *,
    step_mult: float | None = None,
) -> tuple[bytes, np.ndarray]:
    """Test helper that encodes a 0x07 KLT-refresh Key-P chunk via _encode_v2_p_chunk."""
    from nmr_live.codec import (
        _V2_KEY_P_QP_MULT,
        _V2_TAG_KEY_P,
        _V2_TAG_KLT_REFRESH_P,
        _encode_v2_p_chunk,
    )

    p_blob, z_hat_cur, _ = _encode_v2_p_chunk(
        cur_klt,
        z_hat_prev_rot,
        base_step,
        step_mult=_V2_KEY_P_QP_MULT if step_mult is None else step_mult,
        chunk_tag=_V2_TAG_KEY_P,
    )
    header = bytes([_V2_TAG_KLT_REFRESH_P]) + means.astype("<f4").tobytes() + klt_u.astype("<f4").tobytes()
    return header + p_blob[1:], z_hat_cur


@dataclasses.dataclass
class PlayerTestServer:
    """Running ``serve_player`` test server bound to an ephemeral 127.0.0.1 port."""

    server: Any
    host: str
    port: int
    thread: threading.Thread

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def request(
        self,
        method: str,
        path: str,
        *,
        headers: dict[str, str] | None = None,
        body: bytes | None = None,
        timeout: float = 5.0,
    ) -> tuple[int, dict[str, str], bytes]:
        """Issue a synchronous HTTP request against this server and return ``(status, lower_headers, body)``."""
        conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            data = resp.read()
            hdrs = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, hdrs, data
        finally:
            conn.close()


@pytest.fixture
def player_http_server(monkeypatch):
    """Context-manager factory starting ``serve_player`` on an ephemeral 127.0.0.1 port."""

    @contextlib.contextmanager
    def _start(
        demos_dir: Path,
        *,
        default_decoder: str = "lighttae",
        host: str = "127.0.0.1",
        port: int = 0,
        wait_for: Callable[[], bool] | None = None,
        timeout: float = 5.0,
        **serve_kwargs: Any,
    ) -> Iterator[PlayerTestServer]:
        import nmr_live.player as player_mod

        orig_srv_cls = player_mod.ThreadingHTTPServer
        captured: list[Any] = []
        ready = threading.Event()

        class _PlayerTestHTTPServer(orig_srv_cls):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                captured.append(self)
                ready.set()

        monkeypatch.setattr(player_mod, "ThreadingHTTPServer", _PlayerTestHTTPServer)
        srv_thread = threading.Thread(
            target=player_mod.serve_player,
            args=(demos_dir,),
            kwargs={"host": host, "port": port, "default_decoder": default_decoder, **serve_kwargs},
            daemon=True,
        )
        srv_thread.start()
        try:
            assert ready.wait(timeout=timeout), "serve_player did not bind HTTP server within timeout"
            if wait_for is not None:
                deadline = time.monotonic() + timeout
                while not wait_for():
                    assert time.monotonic() < deadline, "wait_for condition timed out"
                    threading.Event().wait(0.01)
            srv = captured[0]
            bound_port = int(srv.server_address[1])
            yield PlayerTestServer(server=srv, host=host, port=bound_port, thread=srv_thread)
        finally:
            if captured:
                captured[0].shutdown()
                captured[0].server_close()
            srv_thread.join(timeout=3.0)
            monkeypatch.setattr(player_mod, "ThreadingHTTPServer", orig_srv_cls)

    return _start


