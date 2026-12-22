"""Studio web player server streaming .nmrl latent chunks via Apple Silicon MLX.

HTTP facade over the private player submodules:
- ``nmr_live._player_streaming``: frame encoding, packet framing, stream generators, summaries
- ``nmr_live._player_state``: ``_RuntimeState`` caches, thumbnails, live worker, benchmarks
"""

from __future__ import annotations

import gzip
import json
import math
import mimetypes
import threading
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlparse

import cv2 as cv2
import numpy as np

from nmr_live._player_state import (
    DEFAULT_LIVE_BLOCK_YIELD_S as DEFAULT_LIVE_BLOCK_YIELD_S,
    DEFAULT_LIVE_EVENT_MAX_BLOCKS as DEFAULT_LIVE_EVENT_MAX_BLOCKS,
    DEFAULT_LIVE_EVENT_MAX_BYTES as DEFAULT_LIVE_EVENT_MAX_BYTES,
    DEFAULT_REPACK_CACHE_MAX_BYTES as DEFAULT_REPACK_CACHE_MAX_BYTES,
    DEFAULT_REPACK_CACHE_MAX_ENTRIES as DEFAULT_REPACK_CACHE_MAX_ENTRIES,
    DEFAULT_THUMB_CACHE_MAX_BYTES as DEFAULT_THUMB_CACHE_MAX_BYTES,
    DEFAULT_THUMB_CACHE_MAX_ENTRIES as DEFAULT_THUMB_CACHE_MAX_ENTRIES,
    PREFERRED_DEFAULT_STREAM as PREFERRED_DEFAULT_STREAM,
    _RuntimeState as _RuntimeState,
    _compute_etag as _compute_etag,
    _slugify_prompt as _slugify_prompt,
)
from nmr_live._player_streaming import (
    _clamp_quality,
    _encode_frame_bytes as _encode_frame_bytes,
    _encode_jpeg_b64 as _encode_jpeg_b64,
    _iter_decoded_stream_chunks as _iter_decoded_stream_chunks,
    _iter_latent_chunks as _iter_latent_chunks,
    _live_event_payload_bytes as _live_event_payload_bytes,
    _live_event_to_bin_packet as _live_event_to_bin_packet,
    _live_event_to_nmrl_packet as _live_event_to_nmrl_packet,
    _load_decoder_state as _load_decoder_state,
    _safe_error_message,
    _save_decoder_state as _save_decoder_state,
    _stream_frames_bin as _stream_frames_bin,
    _stream_frames_sse as _stream_frames_sse,
    _stream_live_events as _stream_live_events,
    _stream_summary,
)
from nmr_live.codec import (
    audit_nmrl,
    read_nmrl_header_from_file as read_nmrl_header_from_file,
    unpack_nmrl_header,
)
from nmr_live.decoders_mlx import (
    DECODER_BACKENDS,
    DEFAULT_DECODER,
    LIGHTTAEW2_1_V2_SHA256 as LIGHTTAEW2_1_V2_SHA256,
    create_mlx_decoder as create_mlx_decoder,
    ensure_lightvae_files as ensure_lightvae_files,
)
from nmr_live.enhancer_mlx import (
    DEFAULT_ENHANCER,
    create_mlx_enhancer as create_mlx_enhancer,
)
from nmr_live.paths import PKG_ROOT
from nmr_live.runtime import generate_to_nmrl, morph_nmrl_streams

STATIC_DIR = Path(__file__).with_name("static")


def _resolve_static_asset(rel: str) -> Path | None:
    """Safely resolve a `/static/<rel>` path under `STATIC_DIR` or allowlisted client-decoder build dirs."""
    if not rel or rel.startswith("/") or "\\" in rel or "\x00" in rel:
        return None
    parts = Path(rel).parts
    if any(p in ("", ".", "..") for p in parts):
        return None

    static_root = STATIC_DIR.resolve()
    candidate = (static_root / rel).resolve()
    if candidate.is_relative_to(static_root) and candidate.is_file():
        return candidate

    fallbacks: list[tuple[Path, str]] = []
    if rel in ("nmr_wasm.js", "nmr_wasm.wasm"):
        fallbacks.append((PKG_ROOT / "web" / "build", rel))
        fallbacks.append((PKG_ROOT / "site", rel))
    elif rel == "nmr2_unpacker.js":
        fallbacks.append((PKG_ROOT / "web" / "src", rel))
    elif rel.startswith("client-core/"):
        sub = rel[len("client-core/") :]
        fallbacks.append((PKG_ROOT / "web" / "src", sub))
        fallbacks.append((PKG_ROOT / "site" / "src", sub))
    elif rel.startswith("ort/"):
        sub = rel[len("ort/") :]
        fallbacks.append((PKG_ROOT / "web" / "node_modules" / "onnxruntime-web" / "dist", sub))
        fallbacks.append((PKG_ROOT / "site" / "ort", sub))

    for base_dir, sub_rel in fallbacks:
        root = base_dir.resolve()
        if not root.is_dir():
            continue
        fb = (root / sub_rel).resolve()
        if fb.is_relative_to(root) and fb.is_file():
            return fb
    return None
COMPRESSIBLE_CONTENT_TYPES = frozenset(
    {
        "text/html",
        "text/css",
        "application/javascript",
        "text/javascript",
        "application/json",
    }
)


def _is_compressible_content_type(content_type: str) -> bool:
    base = content_type.split(";", 1)[0].strip().lower()
    return base in COMPRESSIBLE_CONTENT_TYPES


def _client_accepts_gzip(accept_encoding: str | None) -> bool:
    if not accept_encoding:
        return False
    for part in accept_encoding.split(","):
        tokens = [t.strip().lower() for t in part.split(";") if t.strip()]
        if not tokens:
            continue
        if tokens[0] in ("gzip", "x-gzip"):
            q = 1.0
            for param in tokens[1:]:
                if param.startswith("q="):
                    try:
                        q = float(param[2:])
                    except ValueError:
                        q = 0.0
            if q > 0.0:
                return True
    return False


def _etag_matches(if_none_match: str | None, etag: str | None) -> bool:
    if not if_none_match or not etag:
        return False
    target = etag[2:] if etag.startswith("W/") else etag
    for raw_tag in if_none_match.split(","):
        tag = raw_tag.strip()
        if tag == "*":
            return True
        if tag.startswith("W/"):
            tag = tag[2:]
        if tag == target:
            return True
    return False


def _parse_single_byte_range(range_header: str, total: int) -> tuple[int, int] | None:
    """Parse a single HTTP byte range (`bytes=start-end`, `bytes=start-`, `bytes=-suffix`)."""
    if total <= 0:
        return None
    raw = range_header.strip()
    if not raw.lower().startswith("bytes="):
        return None
    spec = raw[6:].strip()
    if not spec or "," in spec or "-" not in spec:
        return None
    start_s, end_s = spec.split("-", 1)
    start_s = start_s.strip()
    end_s = end_s.strip()
    if not start_s and not end_s:
        return None
    if not start_s:
        try:
            suffix = int(end_s)
        except ValueError:
            return None
        if suffix <= 0:
            return None
        start = max(0, total - suffix)
        return start, total - 1
    try:
        start = int(start_s)
    except ValueError:
        return None
    if start < 0 or start >= total:
        return None
    if not end_s:
        return start, total - 1
    try:
        end = int(end_s)
    except ValueError:
        return None
    if end < start:
        return None
    return start, min(end, total - 1)


def serve_player(
    target: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    default_decoder: str = DEFAULT_DECODER,
    moq_port: int | None = None,
) -> None:
    """Serve the NMR Live studio web player (with optional WebTransport/MoQ live transport)."""
    state = _RuntimeState(Path(target).resolve(), default_decoder=default_decoder)
    if moq_port is not None:
        from nmr_live._transport_moq import MoqWebTransportServer, moq_quic_available

        if moq_quic_available():
            moq_srv = MoqWebTransportServer(
                host=host,
                port=int(moq_port),
                on_steer=state.handle_moq_steer_datagram,
            )
            moq_srv.start()
            state.moq_server = moq_srv

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_not_modified(
            self,
            *,
            etag: str | None = None,
            cache_control: str | None = None,
            vary_accept_encoding: bool = False,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(HTTPStatus.NOT_MODIFIED)
            if etag:
                self.send_header("ETag", etag)
            if cache_control:
                self.send_header("Cache-Control", cache_control)
            if vary_accept_encoding:
                self.send_header("Vary", "Accept-Encoding")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()

        def _send_bytes(
            self,
            body: bytes,
            content_type: str,
            status: int = 200,
            *,
            cache_control: str | None = None,
            etag: str | None = None,
            gzip_body: bytes | None = None,
            compress: bool = True,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            compressible = compress and _is_compressible_content_type(content_type)
            if (
                status == 200
                and self.command in ("GET", "HEAD")
                and etag
                and _etag_matches(self.headers.get("If-None-Match"), etag)
            ):
                self._send_not_modified(
                    etag=etag,
                    cache_control=cache_control,
                    vary_accept_encoding=compressible,
                    extra_headers=extra_headers,
                )
                return

            payload = body
            use_gzip = compressible and _client_accepts_gzip(self.headers.get("Accept-Encoding"))
            if use_gzip:
                payload = gzip_body if gzip_body is not None else gzip.compress(body, compresslevel=6)

            self.send_response(status)
            self.send_header("Content-Type", content_type)
            if use_gzip:
                self.send_header("Content-Encoding", "gzip")
            if compressible:
                self.send_header("Vary", "Accept-Encoding")
            self.send_header("Content-Length", str(len(payload)))
            if etag:
                self.send_header("ETag", etag)
            if cache_control:
                self.send_header("Cache-Control", cache_control)
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(payload)

        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj).encode()
            etag = _compute_etag(raw) if status == 200 and self.command in ("GET", "HEAD") else None
            self._send_bytes(raw, "application/json", status=status, etag=etag)

        def _send_json_error(self, message: str, status: int = 400) -> None:
            self._send_json({"error": message}, status=status)

        def _begin_stream_response(self, *, binary: bool) -> None:
            if binary:
                self.close_connection = True
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/octet-stream" if binary else "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            if binary:
                self.send_header("Connection", "close")
            self.end_headers()

        def _require_query_str(self, qs: dict[str, list[str]], key: str) -> str | None:
            vals = qs.get(key)
            if not vals or not vals[0].strip():
                self._send_json_error(f"Missing required query parameter: {key}", status=400)
                return None
            return vals[0].strip()

        def _validate_int_value(
            self,
            raw: Any,
            key: str,
            *,
            label: str,
            title_label: str,
            min_value: int | None = None,
            max_value: int | None = None,
        ) -> tuple[int | None, bool]:
            if isinstance(raw, bool):
                self._send_json_error(f"Invalid integer {label}: {key}", status=400)
                return None, False
            try:
                val = int(raw.strip() if isinstance(raw, str) else raw)
            except (TypeError, ValueError):
                self._send_json_error(f"Invalid integer {label}: {key}", status=400)
                return None, False
            if min_value is not None and val < min_value:
                self._send_json_error(f"{title_label} '{key}' must be >= {min_value}", status=400)
                return None, False
            if max_value is not None and val > max_value:
                self._send_json_error(f"{title_label} '{key}' must be <= {max_value}", status=400)
                return None, False
            return val, True

        def _validate_finite_float(
            self,
            raw: Any,
            key: str,
            *,
            label: str,
            positive: bool = False,
        ) -> tuple[float | None, bool]:
            if isinstance(raw, bool):
                self._send_json_error(f"Invalid numeric {label}: {key}", status=400)
                return None, False
            try:
                val = float(raw.strip() if isinstance(raw, str) else raw)
            except (TypeError, ValueError):
                self._send_json_error(f"Invalid numeric {label}: {key}", status=400)
                return None, False
            if not math.isfinite(val) or (positive and val <= 0):
                self._send_json_error(f"Invalid numeric {label}: {key}", status=400)
                return None, False
            return val, True

        def _parse_query_int(
            self,
            qs: dict[str, list[str]],
            key: str,
            default: int | None = None,
            *,
            min_value: int | None = None,
            max_value: int | None = None,
        ) -> tuple[int | None, bool]:
            vals = qs.get(key)
            if not vals:
                return default, True
            return self._validate_int_value(
                vals[0],
                key,
                label="query parameter",
                title_label="Query parameter",
                min_value=min_value,
                max_value=max_value,
            )

        def _parse_query_float(
            self,
            qs: dict[str, list[str]],
            key: str,
            default: float,
        ) -> tuple[float | None, bool]:
            vals = qs.get(key)
            if not vals:
                return default, True
            return self._validate_finite_float(vals[0], key, label="query parameter")

        def _read_json_body(self) -> tuple[dict[str, Any] | None, bool]:
            raw_len = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_len)
            except (TypeError, ValueError):
                self._send_json_error("Invalid Content-Length header", status=400)
                return None, False
            if length < 0:
                self._send_json_error("Invalid Content-Length header", status=400)
                return None, False
            if length == 0:
                return {}, True
            try:
                raw_bytes = self.rfile.read(length)
                parsed_body = json.loads(raw_bytes.decode())
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json_error("Malformed JSON request body", status=400)
                return None, False
            if not isinstance(parsed_body, dict):
                self._send_json_error("JSON request body must be an object", status=400)
                return None, False
            return parsed_body, True

        def _require_body_str(self, body: dict[str, Any], key: str) -> str | None:
            val = body.get(key)
            if not isinstance(val, str) or not val.strip():
                self._send_json_error(f"Missing or invalid '{key}' field", status=400)
                return None
            return val.strip()

        def _parse_body_int(
            self,
            body: dict[str, Any],
            key: str,
            default: int,
            *,
            min_value: int | None = None,
            max_value: int | None = None,
        ) -> tuple[int | None, bool]:
            raw = body.get(key, default)
            if raw is None:
                raw = default
            return self._validate_int_value(
                raw,
                key,
                label="field",
                title_label="Field",
                min_value=min_value,
                max_value=max_value,
            )

        def _parse_body_float(
            self,
            body: dict[str, Any],
            key: str,
            default: float | None = None,
            *,
            positive: bool = False,
        ) -> tuple[float | None, bool]:
            raw = body.get(key, default)
            if raw is None:
                return default, True
            return self._validate_finite_float(raw, key, label="field", positive=positive)

        def do_HEAD(self) -> None:
            self.do_GET()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path == "/":
                raw, gz, etag = state.get_static_asset(STATIC_DIR / "index.html", compressible=True)
                if state.default_decoder in DECODER_BACKENDS and state.default_decoder != "lighttae":
                    raw = raw.replace(
                        b'data-default-decoder="lighttae"',
                        f'data-default-decoder="{state.default_decoder}"'.encode("utf-8"),
                        1,
                    )
                    gz = None
                    etag = _compute_etag(raw)
                self._send_bytes(
                    raw,
                    "text/html; charset=utf-8",
                    cache_control="no-cache",
                    etag=etag,
                    gzip_body=gz,
                )
                return

            if parsed.path == "/favicon.ico":
                self.send_response(HTTPStatus.NO_CONTENT)
                self.end_headers()
                return

            if parsed.path.startswith("/static/"):
                rel = parsed.path[len("/static/") :]
                asset = _resolve_static_asset(rel)
                if asset is None:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                ctype, _ = mimetypes.guess_type(str(asset))
                suffix = asset.suffix.lower()
                if suffix in (".js", ".mjs"):
                    content_type = "application/javascript; charset=utf-8"
                elif suffix == ".wasm":
                    content_type = "application/wasm"
                elif suffix == ".css":
                    content_type = "text/css; charset=utf-8"
                elif suffix == ".html":
                    content_type = "text/html; charset=utf-8"
                else:
                    content_type = ctype or "application/octet-stream"
                raw, gz, etag = state.get_static_asset(
                    asset, compressible=_is_compressible_content_type(content_type)
                )
                self._send_bytes(
                    raw,
                    content_type,
                    cache_control="no-cache",
                    etag=etag,
                    gzip_body=gz,
                )
                return

            if parsed.path == "/api/streams":
                try:
                    self._send_json(state.list_streams())
                except Exception as exc:
                    self._send_json_error(_safe_error_message(exc, "Failed to list clips"), status=500)
                return

            if parsed.path == "/api/benchmarks":
                try:
                    self._send_json(state.get_benchmarks(refresh=False))
                except Exception as exc:
                    self._send_json_error(_safe_error_message(exc, "Failed to load benchmarks"), status=500)
                return

            if parsed.path == "/api/stream/thumb":
                name = self._require_query_str(qs, "name")
                if name is None:
                    return
                safe_name = Path(name).name
                p = state.stream_dir / safe_name
                if not p.is_file():
                    self._send_json_error(f"Clip not found: {safe_name}", status=404)
                    return
                try:
                    st = p.stat()
                    current_v = f"{int(st.st_size)}_{int(st.st_mtime_ns)}"
                    req_v = (qs.get("v", [""])[0] or "").strip()
                    cache_control = (
                        "public, max-age=31536000, immutable"
                        if req_v and req_v == current_v
                        else "no-cache"
                    )
                    etag = _compute_etag(f"{safe_name}:{current_v}".encode())
                    if _etag_matches(self.headers.get("If-None-Match"), etag):
                        self._send_not_modified(etag=etag, cache_control=cache_control)
                        return
                    jpg = state.get_thumbnail_jpeg(name)
                except FileNotFoundError:
                    self._send_json_error(f"Clip not found: {safe_name}", status=404)
                    return
                except Exception as exc:
                    self._send_json_error(_safe_error_message(exc, "Failed to render thumbnail"), status=500)
                    return
                self._send_bytes(jpg, "image/jpeg", cache_control=cache_control, etag=etag, compress=False)
                return

            if parsed.path == "/api/stream/raw":
                name = self._require_query_str(qs, "name")
                if name is None:
                    return
                safe_name = Path(name).name
                if safe_name != name or "/" in name or "\\" in name or safe_name in ("", ".", ".."):
                    self._send_json_error(f"Clip not found: {safe_name}", status=404)
                    return
                p = state.stream_dir / safe_name
                if not p.is_file():
                    self._send_json_error(f"Clip not found: {safe_name}", status=404)
                    return
                q_raw, ok = self._parse_query_int(qs, "q", default=None)
                if not ok:
                    return
                q = _clamp_quality(q_raw) if q_raw is not None else None
                try:
                    data, has_ref, native_q = state.get_stream_bytes(safe_name, q)
                    actual_q = unpack_nmrl_header(data).quality
                except FileNotFoundError:
                    self._send_json_error(f"Clip not found: {safe_name}", status=404)
                    return
                except Exception as exc:
                    self._send_json_error(_safe_error_message(exc, "Failed to load clip"), status=500)
                    return

                etag = _compute_etag(data)
                extra_headers = {
                    "Accept-Ranges": "bytes",
                    "X-NMRL-Quality": str(actual_q),
                    "X-NMRL-Native-Quality": str(native_q),
                    "X-NMRL-Has-Ref": "1" if has_ref else "0",
                }
                if _etag_matches(self.headers.get("If-None-Match"), etag):
                    self._send_not_modified(
                        etag=etag,
                        cache_control="no-cache",
                        extra_headers=extra_headers,
                    )
                    return

                range_hdr = self.headers.get("Range")
                if range_hdr is not None:
                    total = len(data)
                    parsed_range = _parse_single_byte_range(range_hdr, total)
                    if parsed_range is None:
                        self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                        self.send_header("Content-Range", f"bytes */{total}")
                        self.send_header("Accept-Ranges", "bytes")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    start, end = parsed_range
                    slice_bytes = data[start : end + 1]
                    range_headers = {
                        **extra_headers,
                        "Content-Range": f"bytes {start}-{end}/{total}",
                    }
                    self._send_bytes(
                        slice_bytes,
                        "application/octet-stream",
                        status=HTTPStatus.PARTIAL_CONTENT,
                        cache_control="no-cache",
                        etag=etag,
                        compress=False,
                        extra_headers=range_headers,
                    )
                    return

                self._send_bytes(
                    data,
                    "application/octet-stream",
                    cache_control="no-cache",
                    etag=etag,
                    compress=False,
                    extra_headers=extra_headers,
                )
                return

            if parsed.path == "/api/models/lighttae":
                fmt_req = (qs.get("format", ["ohwi"])[0] or "ohwi").strip().lower()
                if fmt_req not in ("ohwi", "onnx", "int8"):
                    self._send_json_error(
                        "Unsupported model format; expected 'ohwi', 'onnx', or 'int8'",
                        status=400,
                    )
                    return
                try:
                    if fmt_req == "onnx":
                        payload, etag = state.get_lighttae_onnx_payload()
                    elif fmt_req == "int8":
                        payload, etag = state.get_lighttae_int8_payload()
                    else:
                        payload, etag = state.get_lighttae_weights_payload()
                except FileNotFoundError as exc:
                    self._send_json_error(_safe_error_message(exc, "LightTAE weights not found"), status=404)
                    return
                except Exception as exc:
                    self._send_json_error(_safe_error_message(exc, "Failed to load LightTAE weights"), status=500)
                    return
                self._send_bytes(
                    payload,
                    "application/octet-stream",
                    cache_control="public, max-age=31536000, immutable",
                    etag=etag,
                    compress=False,
                )
                return

            if parsed.path == "/api/stream/info":
                name = self._require_query_str(qs, "name")
                if name is None:
                    return
                q_raw, ok = self._parse_query_int(qs, "q", default=None)
                if not ok:
                    return
                q = _clamp_quality(q_raw) if q_raw is not None else None
                try:
                    data, has_ref, native_q = state.get_stream_bytes(name, q)
                    safe_name = Path(name).name
                    p = state.stream_dir / safe_name
                    info = _stream_summary(p, data, default_file=state.default_file)
                    info["native_quality"] = native_q
                    info["has_ref"] = has_ref
                    info["max_quality"] = 5 if has_ref else native_q
                    info["audit"] = audit_nmrl(data)
                    raw_url = f"/api/stream/raw?name={quote(safe_name, safe='')}"
                    if q is not None:
                        raw_url += f"&q={q}"
                    info["raw_url"] = raw_url
                    info["model_url"] = "/api/models/lighttae"
                except FileNotFoundError:
                    self._send_json_error(f"Clip not found: {Path(name).name}", status=404)
                    return
                except Exception as exc:
                    self._send_json_error(_safe_error_message(exc, "Failed to inspect clip"), status=500)
                    return
                self._send_json(info)
                return

            if parsed.path in ("/api/stream/frames", "/api/stream/frames/bin"):
                name = self._require_query_str(qs, "name")
                if name is None:
                    return
                q_raw, ok = self._parse_query_int(qs, "q", default=None)
                if not ok:
                    return
                q = _clamp_quality(q_raw) if q_raw is not None else None
                dec_req = qs.get("decoder", [state.default_decoder])[0]
                compare_mode = qs.get("compare", ["taehv"])[0]
                enhance_req = qs.get("enhance", [DEFAULT_ENHANCER])[0]
                slowmo_raw = qs.get("slowmo", ["0"])[0].strip()
                if slowmo_raw == "4":
                    slowmo: bool | int = 4
                elif slowmo_raw in ("1", "2"):
                    slowmo = True
                else:
                    slowmo = False
                interp_req = qs.get("interp", ["mc-slerp"])[0].strip().lower()
                if interp_req not in ("mc-slerp", "slerp", "lerp", "linear"):
                    interp_req = "mc-slerp"
                contrast, ok = self._parse_query_float(qs, "contrast", 1.0)
                if not ok or contrast is None:
                    return
                warmth, ok = self._parse_query_float(qs, "warmth", 0.0)
                if not ok or warmth is None:
                    return
                split = qs.get("split", ["0"])[0] == "1"
                try:
                    data, has_ref, _ = state.get_stream_bytes(name, q)
                except FileNotFoundError:
                    self._send_json_error(f"Clip not found: {Path(name).name}", status=404)
                    return
                except Exception as exc:
                    self._send_json_error(_safe_error_message(exc, "Failed to load clip"), status=500)
                    return

                if parsed.path == "/api/stream/frames/bin":
                    fmt_req = qs.get("fmt", ["jpeg"])[0].strip().lower()
                    if fmt_req not in ("jpeg", "webp"):
                        fmt_req = "jpeg"
                    self._begin_stream_response(binary=True)
                    if self.command != "HEAD":
                        _stream_frames_bin(
                            state,
                            self.wfile,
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
                            fmt=fmt_req,
                            interp_mode=interp_req,
                        )
                    return

                self._begin_stream_response(binary=False)

                if self.command != "HEAD":
                    _stream_frames_sse(
                        state,
                        self.wfile,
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
                        interp_mode=interp_req,
                    )
                return

            if parsed.path == "/api/generate/status":
                job_id = self._require_query_str(qs, "job")
                if job_id is None:
                    return
                job = state.jobs.get(job_id)
                if job is None:
                    self._send_json({"status": "error", "error": "Unknown job", "message": "Unknown job"}, status=404)
                    return
                self._send_json(job)
                return

            if parsed.path == "/api/live/status":
                try:
                    self._send_json(state.live_status())
                except Exception as exc:
                    self._send_json_error(_safe_error_message(exc, "Failed to read live status"), status=500)
                return

            if parsed.path == "/api/live/transport":
                try:
                    self._send_json(state.live_transport_info())
                except Exception as exc:
                    self._send_json_error(_safe_error_message(exc, "Failed to read live transport info"), status=500)
                return

            if parsed.path in ("/api/live/stream", "/api/live/stream/bin", "/api/live/stream/nmrl"):
                cursor, ok = self._parse_query_int(qs, "since", default=0, min_value=0)
                if not ok or cursor is None:
                    return
                is_nmrl = parsed.path == "/api/live/stream/nmrl"
                is_binary = is_nmrl or parsed.path == "/api/live/stream/bin"
                self._begin_stream_response(binary=is_binary)
                if self.command != "HEAD":
                    _stream_live_events(state, self.wfile, cursor=cursor, binary=is_binary, nmrl=is_nmrl)
                return

            if parsed.path.startswith("/api/"):
                self._send_json_error("Not found", status=404)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            body, ok = self._read_json_body()
            if not ok or body is None:
                return

            if parsed.path == "/api/live/start":
                prompt = self._require_body_str(body, "prompt")
                if prompt is None:
                    return
                width, ok = self._parse_body_int(body, "width", 512, min_value=16)
                if not ok or width is None:
                    return
                height, ok = self._parse_body_int(body, "height", 288, min_value=16)
                if not ok or height is None:
                    return
                quality_raw, ok = self._parse_body_int(body, "quality", 3)
                if not ok or quality_raw is None:
                    return
                max_blocks, ok = self._parse_body_int(body, "max_blocks", 16, min_value=1)
                if not ok or max_blocks is None:
                    return
                seed, ok = self._parse_body_int(body, "seed", 42)
                if not ok or seed is None:
                    return
                num_steps, ok = self._parse_body_int(body, "num_steps", 3, min_value=1)
                if not ok or num_steps is None:
                    return
                try:
                    res = state.start_live(
                        prompt=prompt,
                        width=width,
                        height=height,
                        quality=_clamp_quality(quality_raw, 3),
                        max_blocks=max_blocks,
                        seed=seed,
                        precision=str(body.get("precision", "auto")),
                        num_steps=num_steps,
                        skip_clean_kv_pass=bool(body.get("skip_clean_kv_pass", True)),
                        decoder_name=body.get("decoder"),
                        enhance=str(body.get("enhance", DEFAULT_ENHANCER)),
                        progressive=bool(body.get("progressive", False)),
                        sparse_attn=body.get("sparse_attn"),
                    )
                except Exception as exc:
                    self._send_json_error(_safe_error_message(exc, "Failed to start live stream"), status=500)
                    return
                self._send_json(res, status=200 if "error" not in res else 409)
                return

            if parsed.path == "/api/live/steer":
                action = body.get("action")
                if action is not None and not isinstance(action, dict):
                    self._send_json_error("Field 'action' must be a JSON object", status=400)
                    return
                prompt: str | None = None
                if body.get("prompt") is not None or action is None:
                    prompt = self._require_body_str(body, "prompt")
                    if prompt is None:
                        return
                transition_blocks, ok = self._parse_body_int(body, "transition_blocks", 2, min_value=1)
                if not ok or transition_blocks is None:
                    return
                try:
                    res = state.steer_live(prompt, transition_blocks=transition_blocks, action=action)
                except Exception as exc:
                    self._send_json_error(_safe_error_message(exc, "Failed to steer live stream"), status=500)
                    return
                self._send_json(res, status=200 if "error" not in res else 409)
                return

            if parsed.path == "/api/live/stop":
                try:
                    self._send_json(state.stop_live())
                except Exception as exc:
                    self._send_json_error(_safe_error_message(exc, "Failed to stop live stream"), status=500)
                return

            if parsed.path == "/api/benchmarks/run":
                try:
                    self._send_json(state.get_benchmarks(refresh=True))
                except Exception as exc:
                    self._send_json_error(_safe_error_message(exc, "Failed to run benchmarks"), status=500)
                return

            if parsed.path == "/api/stream/morph":
                names = body.get("inputs")
                if not isinstance(names, list) or len(names) < 2 or not all(isinstance(n, str) and n.strip() for n in names):
                    self._send_json_error("Select two scenes to morph", status=400)
                    return
                paths = [state.stream_dir / Path(n).name for n in names]
                for p in paths:
                    if not p.is_file():
                        self._send_json_error(f"Clip not found: {p.name}", status=404)
                        return
                transition_chunks, ok = self._parse_body_int(body, "transition_chunks", 3, min_value=1)
                if not ok or transition_chunks is None:
                    return
                q_val: int | None = None
                if body.get("quality") is not None:
                    q_raw, ok = self._parse_body_int(body, "quality", 3)
                    if not ok or q_raw is None:
                        return
                    q_val = _clamp_quality(q_raw, 3)
                fps_val, ok = self._parse_body_float(body, "fps", default=None, positive=True)
                if not ok:
                    return
                out_name = (
                    body.get("out_name")
                    or f"morph_{'_'.join(p.stem[:10] for p in paths[:2])}_{uuid.uuid4().hex[:4]}.nmrl"
                )
                if not isinstance(out_name, str) or not out_name.strip():
                    self._send_json_error("Invalid 'out_name' field", status=400)
                    return
                out_path = state.stream_dir / Path(out_name).name
                try:
                    morphed_lat, _, info = morph_nmrl_streams(
                        paths,
                        out_path=out_path,
                        transition_chunks=transition_chunks,
                        quality=q_val,
                        fps=fps_val,
                    )
                    np.savez_compressed(out_path.with_suffix(".ref.npz"), latents=morphed_lat.astype(np.float16))
                    state._invalidate_clip(out_path.name)
                    self._send_json({"name": out_path.name, **info})
                except Exception as exc:
                    self._send_json_error(_safe_error_message(exc, "Failed to morph scenes"), status=400)
                return

            if parsed.path != "/api/generate":
                if parsed.path.startswith("/api/"):
                    self._send_json_error("Not found", status=404)
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
                return

            prompt = self._require_body_str(body, "prompt")
            if prompt is None:
                return
            frames, ok = self._parse_body_int(body, "frames", 33, min_value=1)
            if not ok or frames is None:
                return
            quality_raw, ok = self._parse_body_int(body, "quality", 3)
            if not ok or quality_raw is None:
                return
            quality = _clamp_quality(quality_raw, 3)
            job_id = uuid.uuid4().hex[:10]
            slug = _slugify_prompt(prompt, max_len=28, default="clip")
            out_path = state.stream_dir / f"{slug}_{job_id[:4]}.nmrl"
            state.jobs[job_id] = {"status": "running", "message": "Queued on Apple Silicon...", "name": out_path.name}

            def worker() -> None:
                try:
                    res = generate_to_nmrl(
                        prompt,
                        out_path,
                        quality=quality,
                        height=448,
                        width=832,
                        num_frames=frames,
                        progress_cb=lambda _st, msg: state.jobs[job_id].update({"message": msg}),
                        mlx_lock=state.mlx_lock,
                    )
                    state._invalidate_clip(out_path.name)
                    state.jobs[job_id] = {
                        "status": "done",
                        "name": out_path.name,
                        "message": f"Created {out_path.name} ({res['bytes'] / 1024.0:.1f} KB in {res['total_gen_s']:.1f}s)",
                    }
                except Exception as exc:
                    err_msg = _safe_error_message(exc, "Generation failed")
                    state.jobs[job_id] = {"status": "error", "error": err_msg, "message": f"Error: {err_msg}"}

            threading.Thread(target=worker, daemon=True).start()
            self._send_json({"job": job_id})

    server = ThreadingHTTPServer((host, port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if state.moq_server is not None:
            state.moq_server.stop()
        server.server_close()
