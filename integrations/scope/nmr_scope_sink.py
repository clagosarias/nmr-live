"""Daydream Scope / Krea Realtime 14B / LongLive drop-in NMR2.5 latent output sink.

Bypasses server-side Wan 3D-VAE decoding and WebRTC/NVENC pixel encoding by
streaming raw 16-channel Wan latent blocks directly over NMR2.5 progressive
KLT tiers (HTTP chunked + optional WebTransport/MoQ) to browser WebGPU or
native MLX clients.

Example (3 lines inside any CUDA DiT generation loop)::

    from integrations.scope.nmr_scope_sink import NmrScopeSink

    with NmrScopeSink(rgb_size=(832, 480), quality=3, port=8766) as sink:
        for z_block in dit_generator():
            sink.push(z_block)
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from nmr_live.remote_bridge import NmrRemoteStreamer, RemoteBridgeServer, SteerEvent


class NmrScopeSink:
    """Drop-in latent output sink for Daydream Scope pipelines and causal DiT loops."""

    name = "nmr2-latent-sink"

    def __init__(
        self,
        *,
        rgb_size: tuple[int, int] = (832, 480),
        fps: int = 16,
        quality: int = 3,
        progressive: bool = True,
        channel_skip: bool = True,
        prompt: str = "",
        host: str = "0.0.0.0",
        port: int = 8766,
        moq_port: int | None = None,
        auto_serve: bool = True,
        save_path: str | Path | None = None,
        on_steer: Callable[[SteerEvent], None] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        meta = {"source": "nmr_scope_sink", **(metadata or {})}
        self.streamer = NmrRemoteStreamer(
            rgb_size=rgb_size,
            fps_num=int(fps),
            fps_den=1,
            quality=int(quality),
            prompt=prompt,
            progressive=progressive,
            channel_skip=channel_skip,
            metadata=meta,
        )
        if on_steer is not None:
            self.streamer.set_steer_callback(on_steer)
        self._auto_serve = bool(auto_serve)
        self._save_path = Path(save_path) if save_path is not None else None
        self._server: RemoteBridgeServer | None = None
        if self._auto_serve:
            self._server = RemoteBridgeServer(
                self.streamer,
                host=host,
                port=int(port),
                moq_port=moq_port,
            )
        self._started = False

    def start(self) -> str | None:
        """Start the embedded HTTP/MoQ bridge server if `auto_serve=True`."""
        if self._started:
            return self.url
        self._started = True
        if self._server is not None:
            return self._server.start()
        return None

    @property
    def url(self) -> str | None:
        return self._server.url if self._server is not None else None

    @property
    def port(self) -> int | None:
        return self._server.port if self._server is not None else None

    def push(
        self,
        payload: Any,
        *,
        prompt: str | None = None,
        steered: bool = False,
        force_klt_refresh: bool = False,
        rgb_frames: int | None = None,
        extra_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Accept a latent tensor (`[1, 16, T, H, W]` Torch/NumPy/MLX) or Scope pipeline dict."""
        if not self._started and self._auto_serve:
            self.start()
        if isinstance(payload, dict):
            z_block = payload.get("latents")
            if z_block is None:
                z_block = payload.get("z")
            if z_block is None:
                raise KeyError("Scope payload dict must contain 'latents' or 'z'")
            prompt = prompt if prompt is not None else payload.get("prompt")
            steered = bool(steered or payload.get("steered", False))
        else:
            z_block = payload

        return self.streamer.push_latent_block(
            z_block,
            prompt=prompt,
            steered=steered,
            force_klt_refresh=(force_klt_refresh or steered),
            rgb_frames=rgb_frames,
            extra_meta=extra_meta,
        )

    # Alias for Scope/PyTorch hook ergonomics
    __call__ = push

    def poll_steer(self) -> SteerEvent | None:
        """Non-blocking pop of the oldest client prompt/camera steer event."""
        return self.streamer.pop_steer()

    def drain_steers(self) -> list[SteerEvent]:
        """Atomically pop all queued client steer events."""
        return self.streamer.drain_steers()

    def status(self) -> dict[str, Any]:
        return self.streamer.status()

    def transport_info(self) -> dict[str, Any]:
        return self.streamer.transport_info()

    def finalize_nmrl(self) -> bytes:
        return self.streamer.finalize_nmrl()

    def close(self, *, save_path: str | Path | None = None) -> bytes | None:
        """Finalize stream, optionally write `.nmrl` recording, and shut down the server."""
        nmrl_bytes: bytes | None = None
        target = Path(save_path) if save_path is not None else self._save_path
        if self.streamer.packer.chunk_blobs:
            nmrl_bytes = self.streamer.finalize_nmrl()
            if target is not None:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(nmrl_bytes)
        self.streamer.finish()
        if self._server is not None:
            self._server.shutdown()
        return nmrl_bytes

    def __enter__(self) -> NmrScopeSink:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc is not None:
            self.streamer.fail(str(exc))
            if self._server is not None:
                self._server.shutdown()
            return
        self.close()
