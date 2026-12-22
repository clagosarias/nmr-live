"""Streaming generators, frame encoding, packet framing, and stream summary helpers for the studio web player."""

from __future__ import annotations

import base64
import json
import os
import struct
import sys
import time
from collections import deque
from collections.abc import Iterator
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from nmr_live.codec import NmrlHeader, read_nmrl_header_from_file, unpack_nmrl_header
from nmr_live.decoders_mlx import DECODER_BACKENDS, _load_decoder_state, _save_decoder_state
from nmr_live.runtime import iter_transformed_latent_chunks

if TYPE_CHECKING:
    from nmr_live._player_state import _RuntimeState


def _player_attr(name: str, fallback: Any) -> Any:
    """Resolve an attribute through ``nmr_live.player`` lazily so monkeypatches on the facade take effect."""
    mod = sys.modules.get("nmr_live.player")
    if mod is not None:
        return getattr(mod, name, fallback)
    return fallback


def _live_event_payload_bytes(ev: dict[str, Any]) -> int:
    total = 0
    raw_list = ev.get("frame_bytes")
    if raw_list:
        total += sum(len(b) for b in raw_list)
    nmrl_list = ev.get("nmrl_chunks")
    if nmrl_list:
        total += sum(len(b) for b in nmrl_list)
    return total


def _encode_jpeg_b64(rgb_u8: np.ndarray, quality: int = 92) -> str:
    encode_frame_bytes = _player_attr("_encode_frame_bytes", _encode_frame_bytes)
    raw, _ = encode_frame_bytes(rgb_u8, fmt="jpeg", quality=quality)
    return base64.b64encode(raw).decode("ascii")


def _encode_frame_bytes(
    rgb_u8: np.ndarray,
    fmt: str = "jpeg",
    quality: int | None = None,
) -> tuple[bytes, str]:
    """Encode an RGB uint8 frame as fast JPEG (default q=88) or WebP (q=82, with JPEG fallback)."""
    cv2_mod = _player_attr("cv2", cv2)
    bgr = cv2_mod.cvtColor(rgb_u8, cv2_mod.COLOR_RGB2BGR)
    if fmt == "webp":
        webp_q = 82 if quality is None else int(quality)
        try:
            ok, buf = cv2_mod.imencode(".webp", bgr, [int(cv2_mod.IMWRITE_WEBP_QUALITY), webp_q])
            if ok:
                return buf.tobytes(), "image/webp"
        except Exception:
            pass
        jpeg_q = 92
    else:
        jpeg_q = 88 if quality is None else int(quality)
    ok, buf = cv2_mod.imencode(".jpg", bgr, [int(cv2_mod.IMWRITE_JPEG_QUALITY), jpeg_q])
    if not ok:
        raise RuntimeError("Frame encode failed")
    return buf.tobytes(), "image/jpeg"


def _encode_frame_batch(
    frames: np.ndarray,
    *,
    fmt: str = "jpeg",
    quality: int | None = None,
) -> tuple[list[bytes], str, str]:
    """Encode a batch of RGB uint8 frames, tracking WebP fallback to JPEG."""
    encode_frame_bytes = _player_attr("_encode_frame_bytes", _encode_frame_bytes)
    frame_blobs: list[bytes] = []
    enc_fmt = fmt
    mime = "image/webp" if enc_fmt == "webp" else "image/jpeg"
    for i in range(frames.shape[0]):
        raw, used_mime = encode_frame_bytes(frames[i], fmt=enc_fmt, quality=quality)
        frame_blobs.append(raw)
        mime = used_mime
        if enc_fmt == "webp" and used_mime == "image/jpeg":
            enc_fmt = "jpeg"
    return frame_blobs, mime, enc_fmt


def _pack_binary_packet(header: dict[str, Any], payloads: list[bytes] | None = None) -> bytes:
    """Frame `[4-byte big-endian uint32 header_len][UTF-8 JSON header][concatenated image bytes]`."""
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode()
    prefix = struct.pack(">I", len(hdr_bytes))
    if not payloads:
        return prefix + hdr_bytes
    return prefix + hdr_bytes + b"".join(payloads)


def _format_sse_event(event: str, payload: dict[str, Any] | None = None) -> bytes:
    """Format an SSE event frame as UTF-8 bytes."""
    data = "{}" if payload is None else json.dumps(payload)
    return f"event: {event}\ndata: {data}\n\n".encode()


def _write_stream_bytes(wfile: Any, payload: bytes) -> bool:
    """Write and flush stream bytes, returning False if the client disconnected."""
    try:
        wfile.write(payload)
        wfile.flush()
    except (BrokenPipeError, ConnectionResetError):
        return False
    return True


def _live_event_to_sse(ev: dict[str, Any]) -> dict[str, Any]:
    """Convert an internal live event (storing binary WebP bytes) to legacy JSON SSE schema."""
    cv2_mod = _player_attr("cv2", cv2)
    np_mod = _player_attr("np", np)
    out = {k: v for k, v in ev.items() if k not in ("frame_bytes", "mime", "nmrl_chunks", "nmrl_init_bytes")}
    if ev.get("type", "block") == "block" and "frames" not in out:
        raw_list = ev.get("frame_bytes") or []
        mime = ev.get("mime", "image/webp")
        frames_b64: list[str] = []
        for raw in raw_list:
            if mime == "image/jpeg":
                frames_b64.append(base64.b64encode(raw).decode("ascii"))
            else:
                bgr = cv2_mod.imdecode(np_mod.frombuffer(raw, dtype=np_mod.uint8), cv2_mod.IMREAD_COLOR)
                if bgr is None:
                    raise RuntimeError("Failed to decode cached WebP frame for SSE fallback")
                ok, buf = cv2_mod.imencode(".jpg", bgr, [int(cv2_mod.IMWRITE_JPEG_QUALITY), 92])
                if not ok:
                    raise RuntimeError("JPEG encode failed")
                frames_b64.append(base64.b64encode(buf.tobytes()).decode("ascii"))
        out["frames"] = frames_b64
    return out


_LIVE_BIN_EXCLUDED_KEYS = frozenset({"frame_bytes", "frames", "nmrl_chunks", "nmrl_init_bytes"})
_LIVE_NMRL_EXCLUDED_KEYS = _LIVE_BIN_EXCLUDED_KEYS | {"mime"}


def _pack_live_event_packet(
    ev: dict[str, Any],
    *,
    payload_key: str,
    size_key: str,
    excluded_keys: frozenset[str],
    default_mime: str | None = None,
) -> bytes:
    """Serialize an internal live event into a length-prefixed binary packet."""
    ev_type = ev.get("type", "block")
    header = {k: v for k, v in ev.items() if k not in excluded_keys}
    header["type"] = ev_type
    if ev_type == "block":
        blobs = list(ev.get(payload_key) or [])
        if default_mime is not None:
            header["mime"] = ev.get("mime", default_mime)
        header[size_key] = [len(b) for b in blobs]
        return _pack_binary_packet(header, blobs)
    return _pack_binary_packet(header)


def _live_event_to_bin_packet(ev: dict[str, Any]) -> bytes:
    """Serialize an internal live event into a length-prefixed binary packet."""
    return _pack_live_event_packet(
        ev,
        payload_key="frame_bytes",
        size_key="frame_sizes",
        excluded_keys=_LIVE_BIN_EXCLUDED_KEYS,
        default_mime="image/webp",
    )


def _live_event_to_nmrl_packet(ev: dict[str, Any]) -> bytes:
    """Serialize an internal live event into a length-prefixed raw `.nmrl` chunk binary packet."""
    return _pack_live_event_packet(
        ev,
        payload_key="nmrl_chunks",
        size_key="chunk_sizes",
        excluded_keys=_LIVE_NMRL_EXCLUDED_KEYS,
    )


def _clamp_quality(val: Any, default: int = 3) -> int:
    try:
        q = int(val)
    except (TypeError, ValueError):
        return default
    return max(1, min(5, q))


def _safe_error_message(exc: Exception, default: str = "Internal server error") -> str:
    """Return a concise, single-line error message safe for JSON/SSE display."""
    raw = str(exc).strip()
    if not raw:
        return default
    first_line = next((line.strip() for line in raw.splitlines() if line.strip()), "")
    if not first_line or first_line.startswith("Traceback "):
        return default
    if len(first_line) > 240:
        return first_line[:237] + "..."
    return first_line


def _iter_latent_chunks(
    data: bytes,
    *,
    slowmo: bool | int = False,
    interp_mode: str = "mc-slerp",
    contrast: float = 1.0,
    warmth: float = 0.0,
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield `(chunk_idx, z_chunk)` without holding MLX locks."""
    factor = 2 if slowmo is True else (1 if slowmo is False else max(1, int(slowmo)))
    yield from iter_transformed_latent_chunks(
        data,
        slowmo_2x=(factor == 2),
        slowmo_factor=factor,
        interp_mode=interp_mode,
        contrast=contrast,
        warmth=warmth,
    )


def _iter_decoded_stream_chunks(
    state: _RuntimeState,
    *,
    name: str,
    data: bytes,
    has_ref: bool,
    dec_req: str | None,
    compare_mode: str,
    enhance_req: str | None,
    slowmo: bool | int,
    contrast: float,
    warmth: float,
    split: bool,
    interp_mode: str = "mc-slerp",
) -> Iterator[tuple[int, str, str, float, np.ndarray, np.ndarray | None]]:
    """Decode primary and optional split-compare reference chunks in lockstep, locking per chunk."""
    np_mod = _player_attr("np", np)
    dec_key, active_dec = state.get_decoder(dec_req)
    enh_key, active_enh = state.get_enhancer(enhance_req)
    native_split = split and compare_mode == "native" and active_enh is not None
    ref_split = split and not native_split and compare_mode == "ref" and has_ref
    alt_split = split and not native_split and not ref_split
    alt_dec: Any | None = None
    if alt_split:
        if compare_mode in DECODER_BACKENDS and compare_mode != dec_key:
            alt_key = compare_mode
        else:
            alt_key = "taehv" if dec_key != "taehv" else "lightvae"
        _, alt_dec = state.get_decoder(alt_key)

    factor = 2 if slowmo is True else (1 if slowmo is False else max(1, int(slowmo)))
    ref_npz: Any = None
    ref_iter: Iterator[tuple[int, np.ndarray]] | None = None
    main_state: Any = None
    ref_state: Any = None
    try:
        if ref_split:
            ref_npz = np_mod.load((state.stream_dir / Path(name).name).with_suffix(".ref.npz"))
            ref_iter = iter_transformed_latent_chunks(
                ref_npz["latents"],
                slowmo_2x=(factor == 2),
                slowmo_factor=factor,
                interp_mode=interp_mode,
                contrast=contrast,
                warmth=warmth,
            )

        for t, z_chunk in _iter_latent_chunks(
            data,
            slowmo=slowmo,
            interp_mode=interp_mode,
            contrast=contrast,
            warmth=warmth,
        ):
            ref_z_chunk: np.ndarray | None = None
            if ref_iter is not None:
                ref_item = next(ref_iter, None)
                if ref_item is None:
                    ref_iter = None
                else:
                    _, ref_z_chunk = ref_item

            ref_chunk: np.ndarray | None = None
            with state.mlx_lock:
                _load_decoder_state(active_dec, main_state)
                tc0 = time.perf_counter()
                raw_chunk = active_dec.decode_chunk(z_chunk)
                main_state = _save_decoder_state(active_dec)
                if active_enh is not None and raw_chunk.shape[0] > 0:
                    rgb_chunk = active_enh.enhance_frames(raw_chunk)
                else:
                    rgb_chunk = raw_chunk
                dt_ms = (time.perf_counter() - tc0) * 1000.0

            if native_split and raw_chunk.shape[0] > 0:
                ref_chunk = raw_chunk
            elif ref_split and ref_z_chunk is not None:
                with state.mlx_lock:
                    _load_decoder_state(active_dec, ref_state)
                    rc = active_dec.decode_chunk(ref_z_chunk)
                    ref_state = _save_decoder_state(active_dec)
                    if rc.shape[0] > 0:
                        ref_chunk = rc
            elif alt_split and alt_dec is not None:
                with state.mlx_lock:
                    _load_decoder_state(alt_dec, ref_state)
                    rc = alt_dec.decode_chunk(z_chunk)
                    ref_state = _save_decoder_state(alt_dec)
                    if rc.shape[0] > 0:
                        ref_chunk = active_enh.enhance_frames(rc) if active_enh is not None else rc

            if rgb_chunk.shape[0] == 0:
                continue
            yield t, dec_key, enh_key, dt_ms, rgb_chunk, ref_chunk
    finally:
        if ref_iter is not None and hasattr(ref_iter, "close"):
            ref_iter.close()
        if ref_npz is not None and hasattr(ref_npz, "close"):
            ref_npz.close()
        main_state = None
        ref_state = None


def _stream_frames_sse(
    state: _RuntimeState,
    wfile: Any,
    *,
    name: str,
    data: bytes,
    has_ref: bool,
    dec_req: str | None,
    compare_mode: str,
    enhance_req: str | None,
    slowmo: bool | int,
    contrast: float,
    warmth: float,
    split: bool,
    interp_mode: str = "mc-slerp",
) -> None:
    """Stream decoded frames as legacy SSE events, acquiring `state.mlx_lock` only per chunk."""
    try:
        for t, dec_key, enh_key, dt_ms, rgb_chunk, ref_chunk in _iter_decoded_stream_chunks(
            state,
            name=name,
            data=data,
            has_ref=has_ref,
            dec_req=dec_req,
            compare_mode=compare_mode,
            enhance_req=enhance_req,
            slowmo=slowmo,
            contrast=contrast,
            warmth=warmth,
            split=split,
            interp_mode=interp_mode,
        ):
            payload: dict[str, Any] = {
                "chunk": t,
                "decoder": dec_key,
                "enhance": enh_key,
                "decode_ms": dt_ms,
                "frames": [_encode_jpeg_b64(rgb_chunk[i]) for i in range(rgb_chunk.shape[0])],
            }
            if ref_chunk is not None:
                payload["ref_frames"] = [_encode_jpeg_b64(ref_chunk[i]) for i in range(ref_chunk.shape[0])]
            if not _write_stream_bytes(wfile, _format_sse_event("chunk", payload)):
                return
    except Exception as exc:
        err_payload = {"error": _safe_error_message(exc, "Stream decoding failed")}
        _write_stream_bytes(wfile, _format_sse_event("error", err_payload))
        return

    _write_stream_bytes(wfile, _format_sse_event("done"))


def _stream_frames_bin(
    state: _RuntimeState,
    wfile: Any,
    *,
    name: str,
    data: bytes,
    has_ref: bool,
    dec_req: str | None,
    compare_mode: str,
    enhance_req: str | None,
    slowmo: bool | int,
    contrast: float,
    warmth: float,
    split: bool,
    fmt: str = "jpeg",
    quality: int | None = None,
    interp_mode: str = "mc-slerp",
) -> None:
    """Stream decoded frames as length-prefixed binary JPEG (default, real-time) or WebP packets."""
    try:
        for t, dec_key, enh_key, dt_ms, rgb_chunk, ref_chunk in _iter_decoded_stream_chunks(
            state,
            name=name,
            data=data,
            has_ref=has_ref,
            dec_req=dec_req,
            compare_mode=compare_mode,
            enhance_req=enhance_req,
            slowmo=slowmo,
            contrast=contrast,
            warmth=warmth,
            split=split,
            interp_mode=interp_mode,
        ):
            frame_blobs, mime, enc_fmt = _encode_frame_batch(rgb_chunk, fmt=fmt, quality=quality)

            payloads = list(frame_blobs)
            header: dict[str, Any] = {
                "type": "chunk",
                "mime": mime,
                "chunk": t,
                "decoder": dec_key,
                "enhance": enh_key,
                "decode_ms": dt_ms,
                "frame_sizes": [len(b) for b in frame_blobs],
            }
            if ref_chunk is not None:
                ref_blobs, _, _ = _encode_frame_batch(ref_chunk, fmt=enc_fmt, quality=quality)
                header["ref_frame_sizes"] = [len(b) for b in ref_blobs]
                payloads.extend(ref_blobs)

            if not _write_stream_bytes(wfile, _pack_binary_packet(header, payloads)):
                return
    except Exception as exc:
        err_pkt = _pack_binary_packet({"type": "error", "error": _safe_error_message(exc, "Stream decoding failed")})
        _write_stream_bytes(wfile, err_pkt)
        return

    _write_stream_bytes(wfile, _pack_binary_packet({"type": "done"}))


def _stream_live_events(
    state: _RuntimeState,
    wfile: Any,
    *,
    cursor: int = 0,
    binary: bool = False,
    nmrl: bool = False,
) -> None:
    """Stream live session events as length-prefixed binary frame/nmrl packets or legacy SSE."""
    cursor = max(0, int(cursor))
    use_binary = bool(binary or nmrl)
    sent_init = False
    sub_id: int | None = None
    session_id: int | None = None
    with state.live_cond:
        events_obj = state.live_state["events"]
        if isinstance(events_obj, deque):
            session_id = state._live_session_id
            if cursor < state._live_base_cursor:
                cursor = state._live_base_cursor
            sub_id = state._register_live_subscriber_locked(cursor)
    try:
        while True:
            state_init_bytes: bytes | None = None
            with state.live_cond:
                events_obj = state.live_state["events"]
                if isinstance(events_obj, deque):
                    if session_id is not None and state._live_session_id != session_id:
                        evs: list[dict[str, Any]] = []
                        active = False
                    else:
                        while (
                            cursor >= state._live_base_cursor + len(events_obj)
                            and state.live_state["active"]
                        ):
                            state.live_cond.wait(timeout=1.0)
                            events_obj = state.live_state["events"]
                            if not isinstance(events_obj, deque) or (
                                session_id is not None and state._live_session_id != session_id
                            ):
                                break
                        if not isinstance(events_obj, deque):
                            evs = list(events_obj[cursor:])
                            active = state.live_state["active"]
                            cursor += len(evs)
                        elif session_id is not None and state._live_session_id != session_id:
                            evs = []
                            active = False
                        else:
                            if cursor < state._live_base_cursor:
                                cursor = state._live_base_cursor
                            start_idx = cursor - state._live_base_cursor
                            evs = list(islice(events_obj, start_idx, None))
                            active = state.live_state["active"]
                            if evs:
                                cursor += len(evs)
                                if sub_id is not None:
                                    state._advance_live_subscriber_locked(sub_id, cursor)
                else:
                    while cursor >= len(events_obj) and state.live_state["active"]:
                        state.live_cond.wait(timeout=1.0)
                        events_obj = state.live_state["events"]
                    evs = list(events_obj[cursor:])
                    active = state.live_state["active"]
                    cursor += len(evs)
                if nmrl and not sent_init:
                    raw_init = state.live_state.get("nmrl_init_bytes")
                    if isinstance(raw_init, (bytes, bytearray)) and raw_init:
                        state_init_bytes = bytes(raw_init)
            for ev in evs:
                ev_type = ev.get("type", "block")
                if nmrl:
                    if ev_type == "block" and not sent_init:
                        ev_init = ev.get("nmrl_init_bytes")
                        init_blob = (
                            bytes(ev_init)
                            if isinstance(ev_init, (bytes, bytearray)) and ev_init
                            else state_init_bytes
                        )
                        if init_blob:
                            init_pkt = _pack_binary_packet(
                                {"type": "init", "init_size": len(init_blob)},
                                [init_blob],
                            )
                            if not _write_stream_bytes(wfile, init_pkt):
                                return
                            sent_init = True
                    packet = _live_event_to_nmrl_packet(ev)
                elif use_binary:
                    packet = _live_event_to_bin_packet(ev)
                else:
                    packet = _format_sse_event(ev_type, _live_event_to_sse(ev))
                if not _write_stream_bytes(wfile, packet):
                    return
                if ev_type in ("done", "error"):
                    return
            if not active and not evs:
                done_pkt = _pack_binary_packet({"type": "done"}) if use_binary else _format_sse_event("done")
                _write_stream_bytes(wfile, done_pkt)
                return
    except Exception as exc:
        err_msg = _safe_error_message(exc, "Live stream failed")
        err_pkt = (
            _pack_binary_packet({"type": "error", "error": err_msg})
            if use_binary
            else _format_sse_event("error", {"error": err_msg})
        )
        _write_stream_bytes(wfile, err_pkt)
        return
    finally:
        if sub_id is not None:
            with state.live_cond:
                if state._live_session_id == session_id:
                    state._unregister_live_subscriber_locked(sub_id)


def _stream_summary(
    p: Path,
    data: bytes | None = None,
    *,
    hdr: NmrlHeader | None = None,
    stat_res: os.stat_result | None = None,
    default_file: str | None = None,
) -> dict[str, Any]:
    if hdr is None:
        read_hdr = _player_attr("read_nmrl_header_from_file", read_nmrl_header_from_file)
        hdr = unpack_nmrl_header(data) if data is not None else read_hdr(p)
    total_bytes = len(data) if data is not None else hdr.total_bytes
    raw_rgb_b = hdr.n_rgb_frames * hdr.rgb_width * hdr.rgb_height * 3
    kbps = 8 * total_bytes * hdr.fps / (1000.0 * max(1, hdr.n_rgb_frames))
    has_ref = p.with_suffix(".ref.npz").is_file()
    steers = hdr.metadata.get("steers", {}) or {}
    source = hdr.metadata.get("source", hdr.metadata.get("backend", "nmr2"))
    if steers:
        category = "Live Steered"
    elif source == "wan3_cloud_lightvae":
        category = "Cinema · Wan 3"
    elif source == "wan2.2_cloud_lightvae":
        category = "Cinema 14B"
    elif source == "nmrl_slerp_morph":
        category = "Scene Morph"
    else:
        category = "Generated"
    inputs = hdr.metadata.get("inputs") or []
    if source == "nmrl_slerp_morph" and len(inputs) >= 2:
        a_lbl = Path(str(inputs[0])).stem.replace("_nmr2", "").replace("_", " ").title()
        b_lbl = Path(str(inputs[1])).stem.replace("_nmr2", "").replace("_", " ").title()
        title = f"{a_lbl} \u2192 {b_lbl}"
    else:
        title = p.stem.replace("_", " ").title()
    st = stat_res if stat_res is not None else p.stat()
    return {
        "name": p.name,
        "title": title,
        "category": category,
        "prompt": hdr.prompt,
        "bytes": total_bytes,
        "thumb_v": f"{total_bytes}_{int(st.st_mtime_ns)}",
        "kbps": kbps,
        "compression_ratio": raw_rgb_b / max(1, total_bytes),
        "rgb_shape": [hdr.n_rgb_frames, hdr.rgb_height, hdr.rgb_width],
        "n_rgb_frames": hdr.n_rgb_frames,
        "duration_s": round(hdr.n_rgb_frames / max(1e-6, hdr.fps), 1),
        "n_chunks": hdr.n_chunks,
        "fps": hdr.fps,
        "quality": hdr.quality,
        "native_quality": hdr.quality,
        "max_quality": 5 if has_ref else hdr.quality,
        "source": source,
        "steers": steers,
        "has_ref": has_ref,
        "is_default": p.name == default_file,
    }
