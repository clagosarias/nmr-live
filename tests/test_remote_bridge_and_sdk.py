"""Tests for slim core SDK packaging, cloud remote bridge (`serve-remote`), Daydream Scope sink, and cloud bench dry-run."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import threading
import tomllib
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from integrations.scope.nmr_scope_sink import NmrScopeSink
from nmr_live._transport_moq import (
    MOQ_DGRAM_CAMERA_ACTION,
    MOQ_DGRAM_PING,
    MOQ_DGRAM_PROMPT_STEER,
    MOQ_DGRAM_TIER_CAP,
    MoqSteeringDatagram,
)
from nmr_live.codec import (
    NMR2_FLAG_PROGRESSIVE_KLT,
    Nmr2LiveUnpacker,
    audit_nmrl_tiers,
    unpack_nmrl_header,
)
from nmr_live.remote_bridge import (
    NmrRemoteStreamer,
    RemoteBridgeServer,
    ReplayNmrlGenerator,
    SyntheticLatentGenerator,
    to_numpy_latents,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO_CLIP = REPO_ROOT / "assets" / "demos" / "alpine_lake.nmrl"


class _MockCudaTensor:
    """Duck-typed PyTorch CUDA Tensor without importing `torch`."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr
        self.detached = False
        self.moved_cpu = False
        self.cast_float = False

    def detach(self) -> _MockCudaTensor:
        self.detached = True
        return self

    def cpu(self) -> _MockCudaTensor:
        self.moved_cpu = True
        return self

    def float(self) -> _MockCudaTensor:
        self.cast_float = True
        return self

    def numpy(self) -> np.ndarray:
        return self._arr.astype(np.float32)


def _read_framed_packets(raw: bytes) -> list[tuple[dict[str, Any], bytes]]:
    pos = 0
    out: list[tuple[dict[str, Any], bytes]] = []
    while pos < len(raw):
        assert pos + 4 <= len(raw)
        (hdr_len,) = struct.unpack_from(">I", raw, pos)
        pos += 4
        hdr = json.loads(raw[pos : pos + hdr_len].decode("utf-8"))
        pos += hdr_len
        if hdr["type"] == "init":
            body_len = int(hdr["init_size"])
        elif hdr["type"] == "block":
            body_len = sum(int(x) for x in hdr.get("chunk_sizes", []))
        else:
            body_len = 0
        body = raw[pos : pos + body_len]
        assert len(body) == body_len
        pos += body_len
        out.append((hdr, body))
    return out


def test_pyproject_core_dependencies_are_slim() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = pyproject["project"]["dependencies"]
    assert deps == ["numpy>=1.26.0"]
    extras = pyproject["project"]["optional-dependencies"]
    for key in ("v1", "mlx", "gen", "remote", "bench", "dev", "all"):
        assert key in extras, f"Missing optional extra '{key}'"


def test_slim_core_import_without_heavy_dependencies() -> None:
    """Verify core SDK, CLI parser, remote bridge, and Scope sink work when heavy deps are absent."""
    script = """
import importlib.abc, sys
BLOCKED = {"torch", "cv2", "mlx", "transformers", "safetensors", "huggingface_hub", "zstandard", "aioquic", "cryptography"}

class _Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in BLOCKED:
            raise ImportError(f"Blocked optional dep: {fullname}")
        return None

sys.meta_path.insert(0, _Blocker())

import numpy as np
import nmr_live
from nmr_live.cli import build_parser
from nmr_live.remote_bridge import NmrRemoteStreamer, RemoteBridgeServer, to_numpy_latents
from integrations.scope.nmr_scope_sink import NmrScopeSink

args = build_parser().parse_args(["serve-remote", "--source", "synthetic", "--port", "8766"])
assert args.cmd == "serve-remote" and args.progressive is True

z = np.random.default_rng(7).standard_normal((1, 16, 2, 16, 16)).astype(np.float32) * 0.5
blob = nmr_live.pack_nmrl(z, rgb_size=(128, 128), n_rgb_frames=5, quality=3, progressive=True)
dec, hdr, _ = nmr_live.unpack_nmrl(blob)
assert dec.shape == z.shape
assert hdr.flags & nmr_live.NMR2_FLAG_PROGRESSIVE_KLT
print("SLIM_CORE_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "SLIM_CORE_OK" in proc.stdout


def test_to_numpy_latents_duck_types_torch_like_and_shapes() -> None:
    rng = np.random.default_rng(11)
    raw3 = rng.standard_normal((16, 16, 16)).astype(np.float16)
    assert to_numpy_latents(raw3).shape == (1, 16, 1, 16, 16)

    raw4_single = rng.standard_normal((1, 16, 16, 16)).astype(np.float32)
    assert to_numpy_latents(raw4_single).shape == (1, 16, 1, 16, 16)

    raw4_cthw = rng.standard_normal((16, 3, 16, 16)).astype(np.float32)
    assert to_numpy_latents(raw4_cthw).shape == (1, 16, 3, 16, 16)

    mock_t = _MockCudaTensor(rng.standard_normal((1, 16, 3, 16, 16)).astype(np.float16))
    arr = to_numpy_latents(mock_t)
    assert arr.shape == (1, 16, 3, 16, 16)
    assert arr.dtype == np.float32
    assert mock_t.detached and mock_t.moved_cpu and mock_t.cast_float


def test_remote_bridge_http_stream_cors_and_steer_roundtrip() -> None:
    streamer = NmrRemoteStreamer(
        rgb_size=(128, 128),
        fps_num=16,
        quality=3,
        prompt="initial sunrise",
        progressive=True,
    )
    server = RemoteBridgeServer(streamer, host="127.0.0.1", port=0)
    url = server.start()
    try:
        # 1. CORS preflight OPTIONS
        req_opt = urllib.request.Request(f"{url}/api/live/steer", method="OPTIONS")
        with urllib.request.urlopen(req_opt, timeout=5) as resp:
            assert resp.status == 204
            assert resp.headers.get("Access-Control-Allow-Origin") == "*"

        # 2. Health & Transport discovery
        with urllib.request.urlopen(f"{url}/api/health", timeout=5) as resp:
            health = json.loads(resp.read().decode("utf-8"))
            assert health["status"] == "ok"
            assert health["progressive"] is True
        with urllib.request.urlopen(f"{url}/api/live/transport", timeout=5) as resp:
            tinfo = json.loads(resp.read().decode("utf-8"))
            assert tinfo["http_nmrl_url"] == "/api/live/stream/nmrl"
            assert tinfo["progressive_klt"] is True

        # 3. Producer pushes 3 blocks in background (one steered via POST /api/live/steer)
        rng = np.random.default_rng(123)
        steer_applied = threading.Event()

        def _producer() -> None:
            for b in range(2):
                blk = _MockCudaTensor(rng.standard_normal((1, 16, 2, 16, 16)).astype(np.float16) * 0.6)
                streamer.push_latent_block(blk, prompt="initial sunrise")
            steer_applied.wait(timeout=5.0)
            ev = streamer.pop_steer()
            assert ev is not None and ev.prompt == "midnight aurora"
            assert ev.action == {"dx": 0.25, "dy": -0.1}
            blk_s = rng.standard_normal((1, 16, 2, 16, 16)).astype(np.float32) * 0.7
            streamer.push_latent_block(blk_s, prompt=ev.prompt, steered=True, force_klt_refresh=True)
            streamer.finish()

        prod = threading.Thread(target=_producer, daemon=True)
        prod.start()

        # Queue steer over HTTP POST
        steer_body = json.dumps(
            {"prompt": "midnight aurora", "transition_blocks": 2, "action": {"dx": 0.25, "dy": -0.1}}
        ).encode("utf-8")
        req_steer = urllib.request.Request(
            f"{url}/api/live/steer",
            data=steer_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_steer, timeout=5) as resp:
            sres = json.loads(resp.read().decode("utf-8"))
            assert sres["status"] == "queued"
            assert sres["prompt"] == "midnight aurora"
        steer_applied.set()

        # Consume live binary stream over HTTP
        with urllib.request.urlopen(f"{url}/api/live/stream/nmrl", timeout=10) as resp:
            assert resp.headers.get("Access-Control-Allow-Origin") == "*"
            raw_stream = resp.read()
        prod.join(timeout=5.0)

        packets = _read_framed_packets(raw_stream)
        assert packets[0][0]["type"] == "init"
        assert packets[-1][0]["type"] == "done"
        block_pkts = [p for p in packets if p[0]["type"] == "block"]
        assert len(block_pkts) == 3
        assert block_pkts[2][0]["steered"] is True
        assert block_pkts[2][0]["prompt"] == "midnight aurora"

        # Decode every received chunk with Nmr2LiveUnpacker at Full (tier 2) and Base (tier 0)
        init_bytes = packets[0][1]
        unp_full = Nmr2LiveUnpacker(init_bytes)
        unp_base = Nmr2LiveUnpacker(init_bytes)
        assert unp_full.flags & NMR2_FLAG_PROGRESSIVE_KLT
        n_decoded = 0
        for hdr, body in block_pkts:
            off = 0
            for sz in hdr["chunk_sizes"]:
                chunk_blob = body[off : off + sz]
                off += sz
                z_full = unp_full.decode_chunk(chunk_blob, max_tier=2)
                z_base = unp_base.decode_chunk(chunk_blob, max_tier=0)
                assert z_full.shape == (1, 16, 1, 16, 16)
                assert z_base.shape == (1, 16, 1, 16, 16)
                assert np.isfinite(z_full).all() and np.isfinite(z_base).all()
                n_decoded += 1
        assert n_decoded == 6
    finally:
        server.shutdown()


def test_remote_bridge_moq_datagram_handler() -> None:
    streamer = NmrRemoteStreamer(rgb_size=(128, 128))
    pong = streamer.handle_moq_steer_datagram(MoqSteeringDatagram(MOQ_DGRAM_PING, 1, 100, {}))
    assert pong == {"pong": True}

    p_res = streamer.handle_moq_steer_datagram(
        MoqSteeringDatagram(MOQ_DGRAM_PROMPT_STEER, 2, 200, {"prompt": "neon city", "transition_blocks": 3})
    )
    assert p_res["status"] == "queued"

    a_res = streamer.handle_moq_steer_datagram(
        MoqSteeringDatagram(MOQ_DGRAM_CAMERA_ACTION, 3, 300, {"dx": 0.5})
    )
    assert a_res["status"] == "queued"

    t_res = streamer.handle_moq_steer_datagram(
        MoqSteeringDatagram(MOQ_DGRAM_TIER_CAP, 4, 400, {"max_tier": 1})
    )
    assert t_res == {"status": "ok", "max_tier": 1}
    assert streamer.status()["client_max_tier"] == 1

    steers = streamer.drain_steers()
    assert len(steers) == 2
    assert steers[0].prompt == "neon city"
    assert steers[1].action == {"dx": 0.5}


def test_synthetic_and_replay_generators() -> None:
    streamer = NmrRemoteStreamer(rgb_size=(128, 128), fps_num=16)
    synth = SyntheticLatentGenerator(width=128, height=128, block_chunks=2, fps=0.0)
    it = synth.iter_blocks(streamer, max_blocks=2)
    blk0, p0, s0 = next(it)
    assert blk0.shape == (1, 16, 2, 16, 16)
    assert s0 is False
    streamer.queue_steer("volcanic coast", action={"dx": 0.5})
    blk1, p1, s1 = next(it)
    assert p1 == "volcanic coast"
    assert s1 is True
    assert not np.allclose(blk0, blk1)

    if DEMO_CLIP.is_file():
        rep = ReplayNmrlGenerator(DEMO_CLIP, block_chunks=3, fps=0.0)
        streamer2 = NmrRemoteStreamer(rgb_size=rep.rgb_size, fps_num=16)
        blocks = list(rep.iter_blocks(streamer2, max_blocks=2))
        assert len(blocks) == 2
        assert blocks[0][0].shape[1] == 16


def test_scope_sink_lifecycle_and_recording(tmp_path: Path) -> None:
    out_nmrl = tmp_path / "scope_recorded.nmrl"
    seen_steers: list[str] = []
    rng = np.random.default_rng(99)

    with NmrScopeSink(
        rgb_size=(128, 128),
        fps=16,
        quality=3,
        progressive=True,
        host="127.0.0.1",
        port=0,
        save_path=out_nmrl,
        on_steer=lambda ev: seen_steers.append(ev.prompt or "action"),
    ) as sink:
        assert sink.url is not None and sink.port is not None
        with urllib.request.urlopen(f"{sink.url}/api/health", timeout=5) as resp:
            assert json.loads(resp.read().decode("utf-8"))["status"] == "ok"

        ev0 = sink.push(
            {"latents": _MockCudaTensor(rng.standard_normal((1, 16, 2, 16, 16)).astype(np.float16) * 0.5), "prompt": "forest"}
        )
        assert ev0["block_idx"] == 0 and ev0["progressive"] is True

        # Trigger steer callback via streamer
        sink.streamer.queue_steer("snowy forest")
        st = sink.poll_steer()
        assert st is not None and st.prompt == "snowy forest"
        assert seen_steers == ["snowy forest"]

        ev1 = sink(rng.standard_normal((1, 16, 2, 16, 16)).astype(np.float32) * 0.5, prompt=st.prompt, steered=True)
        assert ev1["block_idx"] == 1 and ev1["steered"] is True

    assert out_nmrl.is_file()
    raw = out_nmrl.read_bytes()
    hdr = unpack_nmrl_header(raw)
    assert hdr.flags & NMR2_FLAG_PROGRESSIVE_KLT
    assert hdr.n_chunks == 4
    tiers = audit_nmrl_tiers(raw)
    assert sum(tiers.values()) == len(raw)
    assert tiers["tier0_base"] > 0 and tiers["tier1_mid"] >= 0


@pytest.mark.skipif(not DEMO_CLIP.is_file(), reason="Demo clip not present")
def test_bench_cloud_split_compute_dry_run_smoke(tmp_path: Path) -> None:
    out_json = tmp_path / "split_compute.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "bench_cloud_split_compute.py"),
            "--mode",
            "dry-run",
            "--no-mlx",
            "--clips",
            str(DEMO_CLIP),
            "--out-json",
            str(out_json),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["mode"] == "dry-run"
    assert len(data["clips"]) == 1
    clip_res = data["clips"][0]
    assert clip_res["nmr25"]["server_gpu_vram_mb"] == 0.0
    assert clip_res["nmr25"]["kbps_tier0_base"] < clip_res["nmr25"]["kbps_full"]
    assert clip_res["post_dit_latency_speedup"] > 0
