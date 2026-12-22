"""Lightweight cloud/GPU latent streaming bridge (`nmr-live serve-remote`).

Streams raw Wan-compatible 16-channel latent blocks directly from a cloud GPU
generator (e.g. Krea Realtime 14B, LongLive, Self-Forcing CUDA, Daydream Scope)
over NMR2.5 progressive KLT tiers without running any server-side VAE decode or
pixel video encoding (`x264`/`NVENC`).

Dependencies: Python stdlib + ``numpy`` + C99 NMR2 codec (zero ``torch``,
``mlx``, ``cv2``, or ``zstandard`` imports). Optional WebTransport/MoQ activates
automatically when ``aioquic`` is installed; otherwise clients use CORS-enabled
HTTP chunked ``/api/live/stream/nmrl``.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import struct
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np

from nmr_live._transport_moq import (
    MOQ_CTRL_BLOCK_META,
    MOQ_CTRL_DONE,
    MOQ_CTRL_ERROR,
    MOQ_DGRAM_CAMERA_ACTION,
    MOQ_DGRAM_PING,
    MOQ_DGRAM_PROMPT_STEER,
    MOQ_DGRAM_TIER_CAP,
    MoqWebTransportServer,
    moq_quic_available,
)
from nmr_live.codec import Nmr2LivePacker, unpack_nmrl

_CORS_HEADERS: dict[str, str] = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, Accept",
}


def to_numpy_latents(z: Any) -> np.ndarray:
    """Duck-type a NumPy array, PyTorch ``Tensor``, or MLX array to contiguous float32 ``[1, C, T, H, W]``.

    Never imports ``torch`` or ``mlx`` so cloud hosts with any ML stack work cleanly.
    """
    arr_obj = z
    detach = getattr(arr_obj, "detach", None)
    if callable(detach):
        arr_obj = detach()
    cpu = getattr(arr_obj, "cpu", None)
    if callable(cpu):
        arr_obj = cpu()
    to_float = getattr(arr_obj, "float", None)
    if callable(to_float) and not isinstance(arr_obj, np.ndarray):
        try:
            arr_obj = to_float()
        except TypeError:
            pass
    to_numpy = getattr(arr_obj, "numpy", None)
    if callable(to_numpy):
        arr_obj = to_numpy()

    arr = np.ascontiguousarray(np.asarray(arr_obj, dtype=np.float32))
    if arr.ndim == 3:  # [C, H, W] -> [1, C, 1, H, W]
        return arr[None, :, None, :, :]
    if arr.ndim == 4:
        if arr.shape[0] == 1 and arr.shape[1] >= 4:  # [1, C, H, W] -> [1, C, 1, H, W]
            return arr[:, :, None, :, :]
        return arr[None, :, :, :, :]  # [C, T, H, W] -> [1, C, T, H, W]
    if arr.ndim == 5:
        if arr.shape[0] != 1:
            raise ValueError(f"Expected batch=1 latents, got shape {arr.shape}")
        return arr
    raise ValueError(f"Expected 3D/4D/5D latent tensor, got shape {arr.shape}")


def pack_binary_packet(header: dict[str, Any], payloads: list[bytes] | None = None) -> bytes:
    """Frame `[>I header_len][UTF-8 JSON header][concatenated payload bytes]`."""
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    prefix = struct.pack(">I", len(hdr_bytes))
    if not payloads:
        return prefix + hdr_bytes
    return prefix + hdr_bytes + b"".join(payloads)


@dataclass(frozen=True)
class SteerEvent:
    """Client prompt or camera/action steering event queued for the generator loop."""

    prompt: str | None = None
    transition_blocks: int = 2
    action: dict[str, Any] | None = None
    seq: int = 0
    received_at: float = field(default_factory=time.monotonic)


class NmrRemoteStreamer:
    """Zero-VAE live NMR2.5 latent packer + multi-subscriber broadcaster with steering support."""

    def __init__(
        self,
        *,
        rgb_size: tuple[int, int] = (512, 288),
        fps_num: int = 16,
        fps_den: int = 1,
        quality: int = 3,
        prompt: str = "",
        progressive: bool = True,
        channel_skip: bool = True,
        max_events: int = 256,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.packer = Nmr2LivePacker(
            rgb_size=rgb_size,
            fps_num=fps_num,
            fps_den=fps_den,
            quality=quality,
            prompt=prompt,
            metadata=metadata,
            channel_skip=channel_skip,
            progressive=progressive,
        )
        self.rgb_w, self.rgb_h = int(rgb_size[0]), int(rgb_size[1])
        self.fps = float(fps_num) / max(1, int(fps_den))
        self.quality = int(quality)
        self.progressive = bool(progressive)
        self.max_events = max(16, int(max_events))

        self._cond = threading.Condition()
        self._active: bool = True
        self._stop_requested: bool = False
        self._current_prompt: str = prompt
        self._message: str = "Ready for latent blocks"
        self._init_bytes: bytes | None = None
        self._events: list[dict[str, Any]] = []
        self._event_base_idx: int = 0
        self._block_idx: int = 0
        self._chunk_cursor: int = 0
        self._total_wire_bytes: int = 0
        self._last_encode_ms: float = 0.0
        self._steer_seq: int = 0
        self._pending_steers: list[SteerEvent] = []
        self._client_max_tier: int = 2
        self._moq_server: MoqWebTransportServer | None = None
        self._on_steer_cb: Callable[[SteerEvent], None] | None = None

    @property
    def active(self) -> bool:
        with self._cond:
            return self._active

    @property
    def stop_requested(self) -> bool:
        with self._cond:
            return self._stop_requested

    def set_steer_callback(self, callback: Callable[[SteerEvent], None] | None) -> None:
        """Register an optional callback invoked immediately whenever a steer arrives."""
        with self._cond:
            self._on_steer_cb = callback

    def attach_moq_server(self, server: MoqWebTransportServer | None) -> None:
        """Attach an optional running `MoqWebTransportServer` for progressive QUIC fan-out."""
        with self._cond:
            self._moq_server = server
            init_b = self._init_bytes
        if server is not None and init_b is not None:
            server.publish_init(init_b)

    def _append_event_locked(self, ev: dict[str, Any]) -> None:
        self._events.append(ev)
        if len(self._events) > self.max_events:
            drop = len(self._events) - self.max_events
            del self._events[:drop]
            self._event_base_idx += drop
        self._cond.notify_all()

    def push_latent_block(
        self,
        z_block: Any,
        *,
        prompt: str | None = None,
        steered: bool = False,
        force_klt_refresh: bool = False,
        rgb_frames: int | None = None,
        extra_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Pack one latent block (`[1, C, T_b, H, W]` NumPy/PyTorch/MLX) and broadcast NMR2 chunks."""
        z_np = to_numpy_latents(z_block)
        t0 = time.perf_counter()
        blobs = self.packer.push_block(
            z_np,
            rgb_frames=rgb_frames,
            force_klt_refresh=force_klt_refresh,
        )
        encode_ms = (time.perf_counter() - t0) * 1000.0
        wire_bytes = sum(len(b) for b in blobs)

        with self._cond:
            first_init = False
            if self._init_bytes is None:
                self._init_bytes = self.packer.stream_init_bytes()
                first_init = True
            block_idx = self._block_idx
            self._block_idx += 1
            chunk_start = self._chunk_cursor
            self._chunk_cursor += len(blobs)
            self._total_wire_bytes += wire_bytes
            self._last_encode_ms = encode_ms
            if prompt is not None:
                self._current_prompt = prompt
            total_rgb = self.packer.n_rgb_frames
            kbps = (
                8.0 * self._total_wire_bytes * self.fps / (1000.0 * max(1, total_rgb))
                if total_rgb > 0
                else 0.0
            )
            ev: dict[str, Any] = {
                "type": "block",
                "block_idx": block_idx,
                "chunk_start": chunk_start,
                "n_chunks": len(blobs),
                "prompt": self._current_prompt,
                "steered": bool(steered),
                "progressive": self.progressive,
                "wire_bytes": wire_bytes,
                "total_wire_bytes": self._total_wire_bytes,
                "total_rgb_frames": total_rgb,
                "kbps_so_far": round(kbps, 2),
                "encode_ms": round(encode_ms, 2),
                "fps": self.fps,
                "rgb_width": self.rgb_w,
                "rgb_height": self.rgb_h,
                "nmrl_chunks": blobs,
            }
            if extra_meta:
                for k, v in extra_meta.items():
                    if k not in ("type", "nmrl_chunks", "chunk_sizes"):
                        ev[k] = v
            self._message = f"Block {block_idx + 1} · {kbps:.0f} kbps · {encode_ms:.1f} ms pack"
            self._append_event_locked(ev)
            moq = self._moq_server
            init_blob = self._init_bytes
            channels = self.packer.channels or 16

        if moq is not None and moq.running:
            if first_init and init_blob is not None:
                moq.publish_init(init_blob)
            for local_i, blob in enumerate(blobs):
                moq.publish_chunk(
                    blob,
                    group_id=block_idx,
                    object_id=chunk_start + local_i,
                    channels=channels,
                )
            meta = {k: v for k, v in ev.items() if k != "nmrl_chunks"}
            moq.publish_control(MOQ_CTRL_BLOCK_META, meta, group_id=block_idx, object_id=len(blobs))

        return {k: v for k, v in ev.items() if k != "nmrl_chunks"}

    def queue_steer(
        self,
        prompt: str | None = None,
        *,
        transition_blocks: int = 2,
        action: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Queue a live prompt and/or camera/action steering event."""
        tb = max(1, min(4, int(transition_blocks)))
        with self._cond:
            if not self._active:
                return {"error": "Remote stream is not active"}
            self._steer_seq += 1
            ev = SteerEvent(
                prompt=prompt,
                transition_blocks=tb,
                action=dict(action) if action is not None else None,
                seq=self._steer_seq,
            )
            self._pending_steers.append(ev)
            if prompt is not None:
                self._message = f"Steer queued ({tb} blk): {prompt[:48]}"
            else:
                self._message = "Camera/action steer queued"
            cb = self._on_steer_cb
        if cb is not None:
            try:
                cb(ev)
            except Exception:
                pass
        res: dict[str, Any] = {"status": "queued", "seq": ev.seq, "transition_blocks": tb}
        if prompt is not None:
            res["prompt"] = prompt
        if action is not None:
            res["action"] = dict(action)
        return res

    def pop_steer(self) -> SteerEvent | None:
        """Pop the oldest queued steer event (non-blocking), or return ``None``."""
        with self._cond:
            if not self._pending_steers:
                return None
            return self._pending_steers.pop(0)

    def drain_steers(self) -> list[SteerEvent]:
        """Pop all queued steer events atomically."""
        with self._cond:
            out = list(self._pending_steers)
            self._pending_steers.clear()
            return out

    def handle_moq_steer_datagram(self, dgram: Any) -> dict[str, Any]:
        """Handle a WebTransport/MoQ client steering datagram."""
        if dgram.msg_type == MOQ_DGRAM_PING:
            return {"pong": True}
        if dgram.msg_type == MOQ_DGRAM_PROMPT_STEER:
            prompt = str(dgram.body.get("prompt", "")).strip()
            if not prompt:
                return {"error": "Empty prompt"}
            tb = int(dgram.body.get("transition_blocks", 2))
            return self.queue_steer(prompt, transition_blocks=tb)
        if dgram.msg_type == MOQ_DGRAM_CAMERA_ACTION:
            return self.queue_steer(action=dict(dgram.body))
        if dgram.msg_type == MOQ_DGRAM_TIER_CAP:
            clamped = max(0, min(2, int(dgram.body.get("max_tier", 2))))
            with self._cond:
                self._client_max_tier = clamped
            return {"status": "ok", "max_tier": clamped}
        return {"error": f"Unknown datagram type {dgram.msg_type}"}

    def request_stop(self) -> dict[str, Any]:
        """Signal the generator loop to stop cleanly after the current block."""
        with self._cond:
            self._stop_requested = True
            self._cond.notify_all()
        return {"status": "stopping"}

    def finish(self, message: str | None = None) -> dict[str, Any]:
        """Mark the stream finished and emit a terminal `done` packet to all subscribers."""
        with self._cond:
            if not self._active:
                return self.status()
            self._active = False
            self._message = message or f"Stream complete ({self._block_idx} blocks)"
            done_ev = {
                "type": "done",
                "blocks": self._block_idx,
                "total_chunks": self._chunk_cursor,
                "total_wire_bytes": self._total_wire_bytes,
                "total_rgb_frames": self.packer.n_rgb_frames,
                "message": self._message,
            }
            self._append_event_locked(done_ev)
            moq = self._moq_server
        if moq is not None and moq.running:
            moq.publish_control(MOQ_CTRL_DONE, done_ev, group_id=self._block_idx, object_id=0)
        return done_ev

    def fail(self, error: str) -> dict[str, Any]:
        """Mark the stream failed and broadcast an `error` packet."""
        with self._cond:
            self._active = False
            self._message = f"Error: {error}"
            err_ev = {"type": "error", "error": error}
            self._append_event_locked(err_ev)
            moq = self._moq_server
        if moq is not None and moq.running:
            moq.publish_control(MOQ_CTRL_ERROR, err_ev, group_id=self._block_idx, object_id=0)
        return err_ev

    def finalize_nmrl(self, *, prompt: str | None = None, metadata: dict[str, Any] | None = None) -> bytes:
        """Assemble all streamed blocks into a standard seekable `.nmrl` container."""
        return self.packer.finalize_nmrl(prompt=prompt or self._current_prompt, metadata=metadata)

    def save_nmrl(self, path: str | Path, *, prompt: str | None = None, metadata: dict[str, Any] | None = None) -> Path:
        """Write the finalized `.nmrl` clip to disk."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(self.finalize_nmrl(prompt=prompt, metadata=metadata))
        return out

    def status(self) -> dict[str, Any]:
        with self._cond:
            total_rgb = self.packer.n_rgb_frames
            kbps = (
                8.0 * self._total_wire_bytes * self.fps / (1000.0 * max(1, total_rgb))
                if total_rgb > 0
                else 0.0
            )
            return {
                "active": self._active,
                "stop_requested": self._stop_requested,
                "blocks": self._block_idx,
                "chunks": self._chunk_cursor,
                "total_wire_bytes": self._total_wire_bytes,
                "total_rgb_frames": total_rgb,
                "kbps_so_far": round(kbps, 2),
                "last_encode_ms": round(self._last_encode_ms, 2),
                "quality": self.quality,
                "progressive": self.progressive,
                "fps": self.fps,
                "rgb_width": self.rgb_w,
                "rgb_height": self.rgb_h,
                "prompt": self._current_prompt,
                "client_max_tier": self._client_max_tier,
                "message": self._message,
            }

    def transport_info(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "moq_available": False,
            "moq_url": None,
            "cert_hash_b64": None,
            "http_nmrl_url": "/api/live/stream/nmrl",
            "http_steer_url": "/api/live/steer",
            "http_status_url": "/api/live/status",
            "progressive_klt": self.progressive,
            "mode": "remote_bridge",
        }
        with self._cond:
            moq = self._moq_server
        if moq is not None:
            info.update(moq.transport_info())
        return info

    def iter_http_nmrl_packets(self, *, since: int = 0, poll_timeout_s: float = 0.5) -> Iterator[bytes]:
        """Yield framed `[>I][JSON][payload]` packets matching `/api/live/stream/nmrl`."""
        cursor = max(0, int(since))
        sent_init = False
        while True:
            with self._cond:
                if cursor < self._event_base_idx:
                    cursor = self._event_base_idx
                rel = cursor - self._event_base_idx
                while rel >= len(self._events) and self._active:
                    self._cond.wait(timeout=poll_timeout_s)
                    if cursor < self._event_base_idx:
                        cursor = self._event_base_idx
                    rel = cursor - self._event_base_idx
                evs = list(self._events[rel:])
                cursor += len(evs)
                active = self._active
                init_blob = self._init_bytes

            for ev in evs:
                ev_type = ev.get("type", "block")
                if ev_type == "block":
                    if not sent_init and init_blob is not None:
                        yield pack_binary_packet({"type": "init", "init_size": len(init_blob)}, [init_blob])
                        sent_init = True
                    blobs = list(ev.get("nmrl_chunks") or [])
                    hdr = {k: v for k, v in ev.items() if k != "nmrl_chunks"}
                    hdr["chunk_sizes"] = [len(b) for b in blobs]
                    yield pack_binary_packet(hdr, blobs)
                else:
                    hdr = {k: v for k, v in ev.items() if k != "nmrl_chunks"}
                    yield pack_binary_packet(hdr)
                    if ev_type in ("done", "error"):
                        return

            if not active and not evs:
                yield pack_binary_packet({"type": "done"})
                return


class ReplayNmrlGenerator:
    """Replay any `.nmrl` clip as a live latent block source (zero GPU / zero VAE required)."""

    def __init__(
        self,
        clip_path: str | Path,
        *,
        block_chunks: int = 3,
        loop: bool = False,
        fps: float | None = None,
    ) -> None:
        self.clip_path = Path(clip_path)
        self.latents, self.header, *_ = unpack_nmrl(self.clip_path.read_bytes())
        self.block_chunks = max(1, int(block_chunks))
        self.loop = bool(loop)
        self.fps = float(self.header.fps if fps is None else fps)

    @property
    def rgb_size(self) -> tuple[int, int]:
        return (self.header.rgb_width, self.header.rgb_height)

    @property
    def prompt(self) -> str:
        return self.header.prompt

    def iter_blocks(
        self,
        streamer: NmrRemoteStreamer,
        *,
        max_blocks: int | None = None,
    ) -> Iterator[tuple[np.ndarray, str, bool]]:
        n_chunks = int(self.latents.shape[2])
        emitted = 0
        active_prompt = self.header.prompt
        while not streamer.stop_requested:
            for start in range(0, n_chunks, self.block_chunks):
                if streamer.stop_requested:
                    return
                if max_blocks is not None and emitted >= max_blocks:
                    return
                end = min(n_chunks, start + self.block_chunks)
                block = self.latents[:, :, start:end, :, :]
                steered = False
                for st in streamer.drain_steers():
                    if st.prompt:
                        active_prompt = st.prompt
                        steered = True
                yield block, active_prompt, steered
                emitted += 1
                if self.fps > 0.0:
                    rgb_f = 1 if (start == 0 and emitted == 1) else 4 * (end - start)
                    time.sleep(rgb_f / self.fps)
            if not self.loop:
                break


class SyntheticLatentGenerator:
    """Pure-NumPy steer-reactive 16-channel latent stream for zero-GPU testing & demos."""

    def __init__(
        self,
        *,
        width: int = 512,
        height: int = 288,
        channels: int = 16,
        block_chunks: int = 3,
        seed: int = 42,
        prompt: str = "synthetic generative world",
        fps: float = 16.0,
    ) -> None:
        self.rgb_size = (int(width), int(height))
        self.channels = int(channels)
        self.lat_h = max(8, int(height) // 8)
        self.lat_w = max(8, int(width) // 8)
        self.block_chunks = max(1, int(block_chunks))
        self.seed = int(seed)
        self.prompt = prompt
        self.fps = float(fps)

    @staticmethod
    def _prompt_phase(prompt: str, channels: int) -> np.ndarray:
        digest = hashlib.sha256(prompt.encode("utf-8")).digest()
        vals = np.frombuffer(digest, dtype=np.uint8).astype(np.float32) / 255.0
        reps = (channels + len(vals) - 1) // len(vals)
        return np.tile(vals, reps)[:channels] * (2.0 * math.pi)

    def iter_blocks(
        self,
        streamer: NmrRemoteStreamer,
        *,
        max_blocks: int = 12,
    ) -> Iterator[tuple[np.ndarray, str, bool]]:
        rng = np.random.default_rng(self.seed)
        yy, xx = np.meshgrid(
            np.linspace(-1.0, 1.0, self.lat_h, dtype=np.float32),
            np.linspace(-1.0, 1.0, self.lat_w, dtype=np.float32),
            indexing="ij",
        )
        ch_freq = rng.uniform(1.2, 3.5, size=(self.channels, 1, 1)).astype(np.float32)
        ch_amp = np.linspace(1.6, 0.35, self.channels, dtype=np.float32)[:, None, None]
        active_prompt = self.prompt
        phase = self._prompt_phase(active_prompt, self.channels)[:, None, None]
        pan_x = 0.0
        pan_y = 0.0
        vx = 0.06
        vy = 0.02
        t_idx = 0

        for _ in range(max(1, int(max_blocks))):
            if streamer.stop_requested:
                return
            steered = False
            for st in streamer.drain_steers():
                if st.prompt:
                    active_prompt = st.prompt
                    phase = self._prompt_phase(active_prompt, self.channels)[:, None, None]
                    steered = True
                if st.action:
                    vx += float(st.action.get("dx", 0.0)) * 0.15
                    vy += float(st.action.get("dy", 0.0)) * 0.15
                    steered = True

            frames: list[np.ndarray] = []
            for _k in range(self.block_chunks):
                pan_x += vx
                pan_y += vy
                arg_x = ch_freq * (xx[None, :, :] + pan_x) + phase
                arg_y = ch_freq * (yy[None, :, :] + pan_y) + 0.35 * t_idx
                z_t = ch_amp * (np.sin(arg_x) * np.cos(arg_y) + 0.25 * np.cos(2.0 * arg_x - arg_y))
                frames.append(z_t.astype(np.float32))
                t_idx += 1

            block = np.stack(frames, axis=1)[None, :, :, :, :]  # [1, C, T_b, H, W]
            yield block, active_prompt, steered
            if self.fps > 0.0:
                time.sleep((4 * self.block_chunks) / self.fps)


def load_generator_factory(spec: str) -> Callable[..., Iterator[Any]]:
    """Dynamically import a generator callable from ``module.path:callable_name``."""
    mod_name, sep, attr_name = spec.partition(":")
    if not sep or not mod_name or not attr_name:
        raise ValueError(f"Invalid generator spec {spec!r}: expected 'module.path:callable_name'")
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, attr_name, None)
    if not callable(fn):
        raise TypeError(f"Generator target {spec!r} is not callable")
    return fn


class RemoteBridgeServer:
    """CORS-enabled HTTP (+ optional WebTransport/MoQ) bridge server for `NmrRemoteStreamer`."""

    def __init__(
        self,
        streamer: NmrRemoteStreamer,
        *,
        host: str = "0.0.0.0",
        port: int = 8766,
        moq_port: int | None = None,
    ) -> None:
        self.streamer = streamer
        self.host = host
        self._requested_port = int(port)
        self._moq_port = moq_port
        self._moq_server: MoqWebTransportServer | None = None
        self._httpd = self._build_httpd()
        self._thread: threading.Thread | None = None

    def _build_httpd(self) -> ThreadingHTTPServer:
        streamer = self.streamer

        class BridgeHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _write_cors_headers(self) -> None:
                for k, v in _CORS_HEADERS.items():
                    self.send_header(k, v)

            def _send_json(self, obj: Any, status: int = 200) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(status)
                self._write_cors_headers()
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(raw)

            def _read_json_body(self) -> tuple[dict[str, Any] | None, bool]:
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except (TypeError, ValueError):
                    self._send_json({"error": "Invalid Content-Length"}, status=400)
                    return None, False
                if length <= 0:
                    return {}, True
                try:
                    parsed = json.loads(self.rfile.read(length).decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    self._send_json({"error": "Malformed JSON body"}, status=400)
                    return None, False
                if not isinstance(parsed, dict):
                    self._send_json({"error": "JSON body must be an object"}, status=400)
                    return None, False
                return parsed, True

            def do_OPTIONS(self) -> None:
                self.send_response(HTTPStatus.NO_CONTENT)
                self._write_cors_headers()
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_HEAD(self) -> None:
                self.do_GET()

            def do_GET(self) -> None:
                parsed = urlparse(self.path)
                qs = parse_qs(parsed.query)
                if parsed.path == "/api/health":
                    self._send_json(
                        {
                            "status": "ok",
                            "service": "nmr-remote-bridge",
                            "progressive": streamer.progressive,
                            "active": streamer.active,
                        }
                    )
                    return
                if parsed.path == "/api/live/status":
                    self._send_json(streamer.status())
                    return
                if parsed.path == "/api/live/transport":
                    self._send_json(streamer.transport_info())
                    return
                if parsed.path == "/api/live/stream/nmrl":
                    try:
                        since = max(0, int(qs.get("since", ["0"])[0]))
                    except ValueError:
                        self._send_json({"error": "Invalid 'since' parameter"}, status=400)
                        return
                    self.close_connection = True
                    self.send_response(HTTPStatus.OK)
                    self._write_cors_headers()
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    if self.command == "HEAD":
                        return
                    for pkt in streamer.iter_http_nmrl_packets(since=since):
                        try:
                            self.wfile.write(pkt)
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            return
                    return
                self._send_json({"error": "Not found"}, status=404)

            def do_POST(self) -> None:
                parsed = urlparse(self.path)
                body, ok = self._read_json_body()
                if not ok or body is None:
                    return
                if parsed.path == "/api/live/steer":
                    action = body.get("action")
                    if action is not None and not isinstance(action, dict):
                        self._send_json({"error": "Field 'action' must be an object"}, status=400)
                        return
                    prompt_raw = body.get("prompt")
                    prompt: str | None = None
                    if prompt_raw is not None:
                        if not isinstance(prompt_raw, str) or not prompt_raw.strip():
                            self._send_json({"error": "Invalid 'prompt' field"}, status=400)
                            return
                        prompt = prompt_raw.strip()
                    elif action is None:
                        self._send_json({"error": "Provide 'prompt' or 'action'"}, status=400)
                        return
                    try:
                        tb = int(body.get("transition_blocks", 2))
                    except (TypeError, ValueError):
                        self._send_json({"error": "Invalid 'transition_blocks'"}, status=400)
                        return
                    res = streamer.queue_steer(prompt, transition_blocks=tb, action=action)
                    self._send_json(res, status=200 if "error" not in res else 409)
                    return
                if parsed.path == "/api/live/stop":
                    self._send_json(streamer.request_stop())
                    return
                self._send_json({"error": "Not found"}, status=404)

        ThreadingHTTPServer.allow_reuse_address = True
        return ThreadingHTTPServer((self.host, self._requested_port), BridgeHandler)

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def url(self) -> str:
        display_host = "127.0.0.1" if self.host in ("0.0.0.0", "") else self.host
        return f"http://{display_host}:{self.port}"

    def _start_moq_if_requested(self) -> None:
        if self._moq_port is None or self._moq_server is not None:
            return
        if moq_quic_available():
            moq_srv = MoqWebTransportServer(
                host=self.host,
                port=int(self._moq_port),
                on_steer=self.streamer.handle_moq_steer_datagram,
            )
            moq_srv.start()
            self._moq_server = moq_srv
            self.streamer.attach_moq_server(moq_srv)

    def start(self) -> str:
        """Start the HTTP (and optional MoQ) server in a background daemon thread."""
        self._start_moq_if_requested()
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="nmr-remote-http", daemon=True)
        self._thread.start()
        return self.url

    def serve_forever(self) -> None:
        """Run the HTTP (and optional MoQ) server in the foreground until interrupted."""
        self._start_moq_if_requested()
        try:
            self._httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        """Stop HTTP and MoQ servers cleanly."""
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._moq_server is not None:
            self._moq_server.stop()
            self._moq_server = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None


def serve_remote(
    *,
    host: str = "0.0.0.0",
    port: int = 8766,
    moq_port: int | None = None,
    source: str = "synthetic",
    clip: Path | None = None,
    width: int = 512,
    height: int = 288,
    fps: int = 16,
    quality: int = 3,
    progressive: bool = True,
    max_blocks: int = 32,
    loop: bool = False,
    prompt: str = "generative latent stream",
    save_nmrl: Path | None = None,
) -> None:
    """Launch a zero-VAE NMR2.5 remote streaming bridge (`nmr-live serve-remote`)."""
    replay_gen: ReplayNmrlGenerator | None = None
    synth_gen: SyntheticLatentGenerator | None = None
    custom_factory: Callable[..., Iterator[Any]] | None = None

    if source == "replay":
        if clip is None:
            raise ValueError("--clip is required when --source=replay")
        replay_gen = ReplayNmrlGenerator(clip, loop=loop, fps=float(fps) if fps > 0 else None)
        rgb_size = replay_gen.rgb_size
        init_prompt = replay_gen.prompt or prompt
        eff_fps = max(1, int(round(replay_gen.fps)))
    elif source == "synthetic":
        synth_gen = SyntheticLatentGenerator(width=width, height=height, prompt=prompt, fps=float(fps))
        rgb_size = synth_gen.rgb_size
        init_prompt = prompt
        eff_fps = max(1, int(fps))
    else:
        custom_factory = load_generator_factory(source)
        rgb_size = (int(width), int(height))
        init_prompt = prompt
        eff_fps = max(1, int(fps))

    streamer = NmrRemoteStreamer(
        rgb_size=rgb_size,
        fps_num=eff_fps,
        fps_den=1,
        quality=quality,
        prompt=init_prompt,
        progressive=progressive,
    )
    server = RemoteBridgeServer(streamer, host=host, port=port, moq_port=moq_port)

    def _producer() -> None:
        try:
            if replay_gen is not None:
                for block, cur_prompt, steered in replay_gen.iter_blocks(
                    streamer, max_blocks=(None if loop else max_blocks)
                ):
                    streamer.push_latent_block(block, prompt=cur_prompt, steered=steered, force_klt_refresh=steered)
            elif synth_gen is not None:
                for block, cur_prompt, steered in synth_gen.iter_blocks(streamer, max_blocks=max_blocks):
                    streamer.push_latent_block(block, prompt=cur_prompt, steered=steered, force_klt_refresh=steered)
            elif custom_factory is not None:
                for item in custom_factory(streamer=streamer, prompt=init_prompt, width=width, height=height):
                    if streamer.stop_requested:
                        break
                    if isinstance(item, tuple) and len(item) >= 2:
                        z_blk, blk_prompt = item[0], item[1]
                        blk_steered = bool(item[2]) if len(item) > 2 else False
                        streamer.push_latent_block(
                            z_blk,
                            prompt=str(blk_prompt),
                            steered=blk_steered,
                            force_klt_refresh=blk_steered,
                        )
                    else:
                        streamer.push_latent_block(item)
            if save_nmrl is not None and streamer.packer.chunk_blobs:
                streamer.save_nmrl(save_nmrl)
            streamer.finish()
        except Exception as exc:
            streamer.fail(str(exc))

    prod_thread = threading.Thread(target=_producer, name="nmr-remote-producer", daemon=True)
    server.start()
    print(
        f"NMR Remote Bridge listening at {server.url} "
        f"(source={source}, q={quality}, progressive={progressive}, moq={server.streamer.transport_info()['moq_available']})",
        flush=True,
    )
    prod_thread.start()
    try:
        while prod_thread.is_alive():
            prod_thread.join(timeout=0.5)
    except KeyboardInterrupt:
        streamer.request_stop()
        prod_thread.join(timeout=3.0)
    finally:
        server.shutdown()
