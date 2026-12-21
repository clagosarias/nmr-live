"""Player HTTP endpoint tests: binary/SSE/NMRL streams, JSON guards, gzip/ETag/Range, and WASM/MJS MIME types."""

from __future__ import annotations

import numpy as np

from conftest import _CausalFakeDecoder, _MemWriter, _parse_binary_packets
from nmr_live.codec import pack_nmrl


def test_live_stream_binary_and_legacy_sse_http_endpoints(tmp_path, monkeypatch, player_http_server):
    import base64
    import json
    import urllib.request
    from nmr_live import player as player_mod
    from nmr_live.player import _RuntimeState, _encode_frame_bytes, _stream_live_events

    rng = np.random.default_rng(4242)
    z = rng.normal(0.0, 0.4, size=(1, 16, 3, 16, 16)).astype(np.float32)
    pkt = pack_nmrl(z, rgb_size=(128, 128), n_rgb_frames=9, fps_num=16, quality=3, prompt="http-test")
    (tmp_path / "demo.nmrl").write_bytes(pkt)

    dec_map = {
        "lighttae": _CausalFakeDecoder(tag=1),
        "taehv": _CausalFakeDecoder(tag=2),
        "lightvae": _CausalFakeDecoder(tag=3),
    }
    monkeypatch.setattr(player_mod, "create_mlx_decoder", lambda name, dtype="float16": dec_map[name])

    # Verify live event binary storage -> binary stream + legacy SSE on-demand JPEG conversion
    st = _RuntimeState(tmp_path, default_decoder="lighttae")
    frame_rgb = np.full((64, 64, 3), 140, dtype=np.uint8)
    webp_raw, mime = _encode_frame_bytes(frame_rgb, fmt="webp", quality=82)
    st.live_state["active"] = False
    st.live_state["events"] = [
        {
            "type": "block",
            "block_idx": 0,
            "prompt": "neon waves",
            "steered": False,
            "steer_s": 0.0,
            "steer_alpha": 1.0,
            "steer_progress": "",
            "block_total_s": 0.5,
            "peak_mem_gb": 1.2,
            "wire_bytes": 1024,
            "total_wire_bytes": 1024,
            "total_rgb_frames": 4,
            "kbps_so_far": 32.0,
            "enhance": "off",
            "mime": mime,
            "frame_bytes": [webp_raw],
        },
        {"type": "done", "name": "live_test.nmrl", "bytes": 1024, "message": "Saved"},
    ]

    w_bin = _MemWriter()
    _stream_live_events(st, w_bin, cursor=0, binary=True)
    live_pkts = _parse_binary_packets(bytes(w_bin.buf))
    assert [h["type"] for h, _, _ in live_pkts] == ["block", "done"]
    blk_hdr, blk_frames, _ = live_pkts[0]
    assert blk_hdr["mime"] == "image/webp"
    assert blk_hdr["block_idx"] == 0
    assert blk_frames == [webp_raw]
    assert live_pkts[1][0]["name"] == "live_test.nmrl"

    w_sse = _MemWriter()
    _stream_live_events(st, w_sse, cursor=0, binary=False)
    sse_text = bytes(w_sse.buf).decode("utf-8")
    sse_blocks = [b for b in sse_text.strip().split("\n\n") if b.strip()]
    assert len(sse_blocks) == 2
    assert sse_blocks[0].startswith("event: block\ndata: ")
    blk_sse = json.loads(sse_blocks[0].splitlines()[1][len("data: ") :])
    assert "frame_bytes" not in blk_sse
    assert len(blk_sse["frames"]) == 1
    jpg_bytes = base64.b64decode(blk_sse["frames"][0])
    assert jpg_bytes[:2] == b"\xff\xd8"
    assert sse_blocks[1].startswith("event: done\ndata: ")

    # End-to-end HTTP check against serve_player on an ephemeral port
    with player_http_server(tmp_path, default_decoder="lighttae") as srv:
        port = srv.port
        # Binary frames endpoint (default fast JPEG for real-time localhost streaming)
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/api/stream/frames/bin?name=demo.nmrl&enhance=off&split=1&compare=taehv"
        ) as resp:
            assert resp.headers.get("Content-Type") == "application/octet-stream"
            assert resp.headers.get("Cache-Control") == "no-cache"
            assert resp.headers.get("Connection") == "close"
            body = resp.read()
        pkts = _parse_binary_packets(body)
        assert [h["type"] for h, _, _ in pkts] == ["chunk", "chunk", "chunk", "done"]
        assert all(h["mime"] == "image/jpeg" and len(f) == 1 and len(r) == 1 for h, f, r in pkts[:-1])

        # Binary frames endpoint with opt-in WebP for bandwidth-constrained/WAN transport
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/api/stream/frames/bin?name=demo.nmrl&enhance=off&fmt=webp"
        ) as resp:
            body_webp = resp.read()
        pkts_webp = _parse_binary_packets(body_webp)
        assert [h["type"] for h, _, _ in pkts_webp] == ["chunk", "chunk", "chunk", "done"]
        assert all(h["mime"] == "image/webp" and len(f) == 1 for h, f, _ in pkts_webp[:-1])

        # Legacy SSE frames endpoint
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/api/stream/frames?name=demo.nmrl&enhance=off"
        ) as resp:
            assert resp.headers.get("Content-Type") == "text/event-stream"
            sse_body = resp.read().decode("utf-8")
        assert "event: chunk\n" in sse_body and "event: done\n" in sse_body

        # Binary live endpoint (idle -> immediate done packet)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/live/stream/bin") as resp:
            assert resp.headers.get("Content-Type") == "application/octet-stream"
            assert resp.headers.get("Connection") == "close"
            live_body = resp.read()
        idle_pkts = _parse_binary_packets(live_body)
        assert len(idle_pkts) == 1 and idle_pkts[0][0]["type"] == "done"

        # Legacy SSE live endpoint (idle -> immediate done event)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/live/stream") as resp:
            assert resp.headers.get("Content-Type") == "text/event-stream"
            idle_sse = resp.read().decode("utf-8")
        assert "event: done\n" in idle_sse


def test_player_api_json_guards_and_stream_error_frames(tmp_path, monkeypatch, player_http_server):
    import json
    import struct
    import urllib.error
    import urllib.request
    import nmr_live.player as player_mod
    from nmr_live.codec import pack_nmrl
    from nmr_live.player import _RuntimeState, _stream_frames_bin, _stream_frames_sse, _stream_live_events

    rng = np.random.default_rng(7)
    lat = rng.standard_normal((1, 16, 2, 8, 8)).astype(np.float32)
    clip_bytes = pack_nmrl(lat, rgb_size=(64, 64), n_rgb_frames=5, quality=3, prompt="test clip")
    (tmp_path / "sample.nmrl").write_bytes(clip_bytes)

    class _DummyDecoder:
        def __init__(self, fail_on_chunk: int | None = None):
            self.fail_on_chunk = fail_on_chunk
            self.calls = 0

        def reset_state(self):
            pass

        def decode_chunk(self, z_chunk):
            idx = self.calls
            self.calls += 1
            if self.fail_on_chunk is not None and idx >= self.fail_on_chunk:
                raise RuntimeError("Decoder exploded mid-stream\nTraceback (most recent call last):\n  secret")
            return np.full((1, 64, 64, 3), 120, dtype=np.uint8)

    def _parse_bin_pkts(raw: bytes):
        out = []
        off = 0
        while off + 4 <= len(raw):
            hdr_len = struct.unpack(">I", raw[off : off + 4])[0]
            hdr = json.loads(raw[off + 4 : off + 4 + hdr_len].decode("utf-8"))
            off += 4 + hdr_len
            body_len = sum(hdr.get("frame_sizes") or []) + sum(hdr.get("ref_frame_sizes") or [])
            off += body_len
            out.append(hdr)
        return out

    # 1. Mid-stream SSE & binary error frames on /api/stream/frames
    monkeypatch.setattr(player_mod, "create_mlx_decoder", lambda *a, **kw: _DummyDecoder(fail_on_chunk=1))
    monkeypatch.setattr(player_mod, "create_mlx_enhancer", lambda *a, **kw: None)
    st_err = _RuntimeState(tmp_path, default_decoder="lighttae")

    w_sse = _MemWriter()
    _stream_frames_sse(
        st_err,
        w_sse,
        name="sample.nmrl",
        data=clip_bytes,
        has_ref=False,
        dec_req="lighttae",
        compare_mode="taehv",
        enhance_req="off",
        slowmo=False,
        contrast=1.0,
        warmth=0.0,
        split=False,
    )
    sse_out = bytes(w_sse.buf).decode("utf-8")
    assert "event: chunk\n" in sse_out
    assert "event: error\n" in sse_out
    assert "event: done\n" not in sse_out
    assert "Traceback" not in sse_out
    err_lines = [b for b in sse_out.strip().split("\n\n") if b.startswith("event: error\n")]
    assert len(err_lines) == 1
    err_json = json.loads(err_lines[0].splitlines()[1][len("data: ") :])
    assert err_json["error"] == "Decoder exploded mid-stream"

    st_err.decoders["lighttae"].calls = 0
    w_bin = _MemWriter()
    _stream_frames_bin(
        st_err,
        w_bin,
        name="sample.nmrl",
        data=clip_bytes,
        has_ref=False,
        dec_req="lighttae",
        compare_mode="taehv",
        enhance_req="off",
        slowmo=False,
        contrast=1.0,
        warmth=0.0,
        split=False,
    )
    bin_pkts = _parse_bin_pkts(bytes(w_bin.buf))
    assert [p["type"] for p in bin_pkts] == ["chunk", "error"]
    assert bin_pkts[-1]["error"] == "Decoder exploded mid-stream"

    # 2. Mid-stream SSE & binary error frames on /api/live/stream
    st_err.live_state["active"] = False
    st_err.live_state["events"] = [{"type": "error", "error": "GPU OOM during live block"}]
    w_live_sse = _MemWriter()
    _stream_live_events(st_err, w_live_sse, cursor=0, binary=False)
    live_sse_txt = bytes(w_live_sse.buf).decode("utf-8")
    assert live_sse_txt.startswith("event: error\ndata: ")
    live_sse_payload = json.loads(live_sse_txt.splitlines()[1][len("data: ") :])
    assert live_sse_payload["error"] == "GPU OOM during live block"

    w_live_bin = _MemWriter()
    _stream_live_events(st_err, w_live_bin, cursor=0, binary=True)
    live_bin_pkts = _parse_bin_pkts(bytes(w_live_bin.buf))
    assert live_bin_pkts == [{"type": "error", "error": "GPU OOM during live block"}]

    # Also verify serialization exception inside _stream_live_events emits event: error
    st_err.live_state["events"] = [{"type": "block", "mime": "image/webp", "frame_bytes": [b"not-valid-webp"]}]
    w_live_bad = _MemWriter()
    _stream_live_events(st_err, w_live_bad, cursor=0, binary=False)
    bad_txt = bytes(w_live_bad.buf).decode("utf-8")
    assert bad_txt.startswith("event: error\ndata: ")
    assert "error" in json.loads(bad_txt.splitlines()[1][len("data: ") :])

    # 3. End-to-end HTTP checks for malformed GET/POST requests
    monkeypatch.setattr(player_mod, "create_mlx_decoder", lambda *a, **kw: _DummyDecoder(fail_on_chunk=None))
    with player_http_server(tmp_path, default_decoder="lighttae") as srv:
        port = srv.port

        def _req(method: str, path: str, body: bytes | None = None):
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}{path}",
                data=body,
                method=method,
                headers={"Content-Type": "application/json"} if body is not None else {},
            )
            try:
                with urllib.request.urlopen(req) as resp:
                    return resp.status, resp.headers.get("Content-Type", ""), json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                return e.code, e.headers.get("Content-Type", ""), json.loads(e.read().decode("utf-8"))

        # Missing/invalid GET query params -> 400 JSON
        for bad_get in (
            "/api/stream/info",
            "/api/stream/info?name=sample.nmrl&q=abc",
            "/api/stream/frames",
            "/api/stream/frames?name=sample.nmrl&contrast=nan",
            "/api/stream/frames?name=sample.nmrl&warmth=notanumber",
            "/api/stream/frames/bin?name=sample.nmrl&q=bad",
            "/api/stream/thumb",
            "/api/generate/status",
            "/api/live/stream?since=abc",
            "/api/live/stream?since=-5",
            "/api/live/stream/bin?since=nope",
        ):
            status, ctype, payload = _req("GET", bad_get)
            assert status == 400, f"Expected 400 for {bad_get}, got {status}: {payload}"
            assert "application/json" in ctype
            assert isinstance(payload.get("error"), str) and payload["error"]

        # Missing clip / unknown job / unknown API path -> 404 JSON
        for not_found_get in (
            "/api/stream/info?name=does_not_exist.nmrl",
            "/api/stream/frames?name=does_not_exist.nmrl",
            "/api/stream/thumb?name=does_not_exist.nmrl",
            "/api/generate/status?job=unknown123",
            "/api/does/not/exist",
        ):
            status, ctype, payload = _req("GET", not_found_get)
            assert status == 404, f"Expected 404 for {not_found_get}, got {status}: {payload}"
            assert "application/json" in ctype
            assert isinstance(payload.get("error"), str) and payload["error"]

        # Malformed POST bodies / missing prompt / invalid numeric fields -> 400 JSON
        for bad_post_path, raw_body in (
            ("/api/live/start", b"{bad json"),
            ("/api/live/start", b"[]"),
            ("/api/live/start", b"{}"),
            ("/api/live/start", json.dumps({"prompt": "   "}).encode()),
            ("/api/live/start", json.dumps({"prompt": "ok", "width": "wide"}).encode()),
            ("/api/live/steer", b"{not json"),
            ("/api/live/steer", b"{}"),
            ("/api/live/steer", json.dumps({"prompt": "ok", "transition_blocks": "two"}).encode()),
            ("/api/generate", b"{broken"),
            ("/api/generate", b"{}"),
            ("/api/generate", json.dumps({"prompt": "ok", "frames": "many"}).encode()),
            ("/api/stream/morph", json.dumps({"inputs": ["sample.nmrl"]}).encode()),
        ):
            status, ctype, payload = _req("POST", bad_post_path, raw_body)
            assert status == 400, f"Expected 400 for POST {bad_post_path}, got {status}: {payload}"
            assert "application/json" in ctype
            assert isinstance(payload.get("error"), str) and payload["error"]

        # Preserved 409 JSON on /api/live/steer when no live stream is active
        status, ctype, payload = _req("POST", "/api/live/steer", json.dumps({"prompt": "aurora"}).encode())
        assert status == 409
        assert "application/json" in ctype
        assert "error" in payload

        # Preserved 404 JSON on /api/stream/morph when clip is missing
        status, ctype, payload = _req(
            "POST",
            "/api/stream/morph",
            json.dumps({"inputs": ["sample.nmrl", "missing.nmrl"]}).encode(),
        )
        assert status == 404
        assert "application/json" in ctype
        assert "error" in payload

        # Unknown POST API path -> 404 JSON
        status, ctype, payload = _req("POST", "/api/unknown", b"{}")
        assert status == 404
        assert "application/json" in ctype
        assert "error" in payload


def test_http_gzip_etag_304_and_immutable_thumbnails(tmp_path, monkeypatch, player_http_server):
    import gzip
    import json
    import nmr_live.player as player_mod

    rng = np.random.default_rng(42)
    lat = rng.standard_normal((1, 16, 2, 8, 8)).astype(np.float32)
    clip_bytes = pack_nmrl(lat, rgb_size=(64, 64), n_rgb_frames=5, quality=3, prompt="cache test")
    (tmp_path / "sample.nmrl").write_bytes(clip_bytes)
    (tmp_path / "benchmarks.json").write_text(
        json.dumps(
            {
                "hardware": "Test Silicon",
                "decoder": "lighttae",
                "clips": [
                    {
                        "name": "sample.nmrl",
                        "title": "Sample",
                        "category": "Generated",
                        "resolution": "64x64",
                        "frames": 5,
                        "fps": 16,
                        "duration_s": 0.3,
                        "mlx_1x_fps": 100.0,
                        "mlx_2x_cas_fps": 80.0,
                        "mlx_1x_ttff_ms": 10.0,
                        "nmr2_tiers": {"Q3": {"quality": 3, "kbps": 50.0, "bytes": len(clip_bytes), "psnr_vs_native_db": 40.0, "compression_ratio": 100.0, "pack_ms": 1.0}},
                        "pixel_baselines": {},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    class _CountingDecoder:
        def __init__(self) -> None:
            self.decode_calls = 0

        def reset_state(self) -> None:
            pass

        def decode_chunk(self, z_chunk):
            self.decode_calls += 1
            return np.full((1, 64, 64, 3), 110, dtype=np.uint8)

    dec = _CountingDecoder()
    monkeypatch.setattr(player_mod, "create_mlx_decoder", lambda *a, **kw: dec)
    monkeypatch.setattr(player_mod, "create_mlx_enhancer", lambda *a, **kw: None)

    with player_http_server(tmp_path, default_decoder="lighttae") as srv:
        _raw_get = lambda path, headers=None: srv.request("GET", path, headers=headers)

        # 1. Static assets and API endpoints: gzip + Vary + ETag + 304 Not Modified
        for route in (
            "/",
            "/static/benchmarks_core.js",
            "/static/benchmarks.js",
            "/static/webgpu_renderer.js",
            "/static/frame_pool.js",
            "/static/stream_transport.js",
            "/static/live_studio.js",
            "/static/app.js",
            "/static/styles.css",
            "/api/streams",
            "/api/benchmarks",
        ):
            st_gz, hdrs_gz, body_gz = _raw_get(route, {"Accept-Encoding": "gzip, deflate"})
            assert st_gz == 200, f"Expected 200 for {route}, got {st_gz}"
            if route.endswith(".js"):
                assert hdrs_gz.get("content-type") == "application/javascript; charset=utf-8", (
                    f"Unexpected Content-Type for {route}: {hdrs_gz.get('content-type')}"
                )
            assert hdrs_gz.get("content-encoding") == "gzip", f"Expected gzip for {route}, got {hdrs_gz}"
            assert "accept-encoding" in hdrs_gz.get("vary", "").lower()
            etag = hdrs_gz.get("etag")
            assert etag, f"Missing ETag on {route}"
            decompressed = gzip.decompress(body_gz)
            assert len(body_gz) < len(decompressed), f"Expected gzip to shrink {route}"

            # Conditional reload with matching If-None-Match -> 304 Not Modified
            st_304, hdrs_304, body_304 = _raw_get(
                route, {"Accept-Encoding": "gzip", "If-None-Match": etag}
            )
            assert st_304 == 304, f"Expected 304 for {route}, got {st_304}"
            assert body_304 == b""
            assert hdrs_304.get("etag") == etag

            # Identity request -> uncompressed body matching decompressed gzip payload
            st_raw, hdrs_raw, body_raw = _raw_get(route, {"Accept-Encoding": "identity"})
            assert st_raw == 200
            assert "content-encoding" not in hdrs_raw
            assert body_raw == decompressed

        # 2. Versioned thumbnail immutable caching vs unversioned/stale no-cache
        _, _, streams_raw = _raw_get("/api/streams", {"Accept-Encoding": "identity"})
        streams = json.loads(streams_raw.decode("utf-8"))
        assert len(streams) == 1
        thumb_v = streams[0]["thumb_v"]

        st_v, hdrs_v, jpg_v = _raw_get(
            f"/api/stream/thumb?name=sample.nmrl&v={thumb_v}",
            {"Accept-Encoding": "gzip"},
        )
        assert st_v == 200
        assert hdrs_v.get("cache-control") == "public, max-age=31536000, immutable"
        assert "content-encoding" not in hdrs_v
        thumb_etag = hdrs_v.get("etag")
        assert thumb_etag
        assert jpg_v[:2] == b"\xff\xd8"
        assert dec.decode_calls == 1

        # Matching If-None-Match on thumbnail returns 304 without decoding again
        st_t304, hdrs_t304, body_t304 = _raw_get(
            f"/api/stream/thumb?name=sample.nmrl&v={thumb_v}",
            {"If-None-Match": thumb_etag},
        )
        assert st_t304 == 304
        assert body_t304 == b""
        assert dec.decode_calls == 1

        # Missing v -> Cache-Control: no-cache + ETag
        st_nov, hdrs_nov, jpg_nov = _raw_get("/api/stream/thumb?name=sample.nmrl")
        assert st_nov == 200
        assert hdrs_nov.get("cache-control") == "no-cache"
        assert hdrs_nov.get("etag") == thumb_etag
        assert jpg_nov == jpg_v

        # Stale v -> Cache-Control: no-cache + ETag
        st_stale, hdrs_stale, _ = _raw_get("/api/stream/thumb?name=sample.nmrl&v=stale_0")
        assert st_stale == 200
        assert hdrs_stale.get("cache-control") == "no-cache"
        assert hdrs_stale.get("etag") == thumb_etag

        # 3. Binary frame streaming route remains uncompressed with Connection: close
        st_bin, hdrs_bin, _ = _raw_get(
            "/api/stream/frames/bin?name=sample.nmrl&enhance=off",
            {"Accept-Encoding": "gzip"},
        )
        assert st_bin == 200
        assert "content-encoding" not in hdrs_bin
        assert hdrs_bin.get("content-type") == "application/octet-stream"
        assert hdrs_bin.get("connection", "").lower() == "close"


def test_http_stream_raw_range_etag_headers_and_info_discovery(tmp_path, monkeypatch, player_http_server):
    import json
    import nmr_live.player as player_mod
    from nmr_live.codec import audit_nmrl

    rng = np.random.default_rng(202612)
    z = rng.normal(0.0, 0.5, size=(1, 16, 4, 16, 16)).astype(np.float32)
    clip_bytes = pack_nmrl(z, rgb_size=(128, 128), n_rgb_frames=13, fps_num=16, quality=3, prompt="raw-http")
    clip_path = tmp_path / "sample.nmrl"
    clip_path.write_bytes(clip_bytes)

    monkeypatch.setattr(player_mod, "create_mlx_decoder", lambda *a, **kw: _CausalFakeDecoder(tag=1))
    monkeypatch.setattr(player_mod, "create_mlx_enhancer", lambda *a, **kw: None)

    captured_state: list[player_mod._RuntimeState] = []
    orig_state_cls = player_mod._RuntimeState

    class _CapturingState(orig_state_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            captured_state.append(self)

    monkeypatch.setattr(player_mod, "_RuntimeState", _CapturingState)

    with player_http_server(
        tmp_path,
        default_decoder="lighttae",
        wait_for=lambda: bool(captured_state),
    ) as srv:
        state = captured_state[0]
        _req = lambda method, path, headers=None: srv.request(method, path, headers=headers)

        # 1. GET /api/stream/raw returns bit-exact bytes, headers, no gzip, and never acquires mlx_lock
        expected_q3, _, _ = state.get_stream_bytes("sample.nmrl", 3)
        with state.mlx_lock:
            st, hdrs, body = _req("GET", "/api/stream/raw?name=sample.nmrl&q=3", {"Accept-Encoding": "gzip"})
        assert st == 200
        assert body == expected_q3
        assert sum(audit_nmrl(body).values()) == len(body)
        assert hdrs.get("content-type") == "application/octet-stream"
        assert hdrs.get("accept-ranges") == "bytes"
        assert "content-encoding" not in hdrs
        assert hdrs.get("x-nmrl-quality") == "3"
        assert hdrs.get("x-nmrl-native-quality") == "3"
        assert hdrs.get("x-nmrl-has-ref") == "0"
        etag = hdrs.get("etag")
        assert etag and etag.startswith('"') and etag.endswith('"')

        # 2. HEAD /api/stream/raw returns matching headers and empty body
        st_h, hdrs_h, body_h = _req("HEAD", "/api/stream/raw?name=sample.nmrl&q=3")
        assert st_h == 200
        assert body_h == b""
        assert hdrs_h.get("content-length") == str(len(expected_q3))
        assert hdrs_h.get("etag") == etag
        assert hdrs_h.get("accept-ranges") == "bytes"
        assert hdrs_h.get("x-nmrl-quality") == "3"

        # 3. If-None-Match -> 304 Not Modified
        st_304, hdrs_304, body_304 = _req("GET", "/api/stream/raw?name=sample.nmrl&q=3", {"If-None-Match": etag})
        assert st_304 == 304
        assert body_304 == b""
        assert hdrs_304.get("etag") == etag

        # 4. Single-range requests -> 206 Partial Content
        total = len(expected_q3)
        st_206, hdrs_206, body_206 = _req(
            "GET",
            "/api/stream/raw?name=sample.nmrl&q=3",
            {"Range": "bytes=0-63", "Accept-Encoding": "gzip"},
        )
        assert st_206 == 206
        assert body_206 == expected_q3[:64]
        assert hdrs_206.get("content-range") == f"bytes 0-63/{total}"
        assert hdrs_206.get("content-length") == "64"
        assert "content-encoding" not in hdrs_206

        # HEAD with Range -> 206 with empty body
        st_206h, hdrs_206h, body_206h = _req(
            "HEAD", "/api/stream/raw?name=sample.nmrl&q=3", {"Range": "bytes=0-63"}
        )
        assert st_206h == 206
        assert body_206h == b""
        assert hdrs_206h.get("content-range") == f"bytes 0-63/{total}"
        assert hdrs_206h.get("content-length") == "64"

        # Open-ended and suffix ranges
        st_open, hdrs_open, body_open = _req(
            "GET", "/api/stream/raw?name=sample.nmrl&q=3", {"Range": f"bytes={total - 16}-"}
        )
        assert st_open == 206
        assert body_open == expected_q3[-16:]
        assert hdrs_open.get("content-range") == f"bytes {total - 16}-{total - 1}/{total}"

        st_suf, hdrs_suf, body_suf = _req("GET", "/api/stream/raw?name=sample.nmrl&q=3", {"Range": "bytes=-16"})
        assert st_suf == 206
        assert body_suf == expected_q3[-16:]
        assert hdrs_suf.get("content-range") == f"bytes {total - 16}-{total - 1}/{total}"

        # 5. Invalid / out-of-bounds ranges -> 416 Range Not Satisfiable
        for bad_range in (
            f"bytes={total}-{total + 10}",
            "bytes=100-50",
            "bytes=0-10, 20-30",
            "items=0-10",
            "bytes=-0",
            "bytes=abc-def",
        ):
            st_416, hdrs_416, body_416 = _req(
                "GET", "/api/stream/raw?name=sample.nmrl&q=3", {"Range": bad_range}
            )
            assert st_416 == 416, f"Expected 416 for Range={bad_range!r}, got {st_416}"
            assert hdrs_416.get("content-range") == f"bytes */{total}"
            assert body_416 == b""

        # 6. Repack with .ref.npz updates X-NMRL-Quality and X-NMRL-Has-Ref
        np.savez_compressed(clip_path.with_suffix(".ref.npz"), latents=z.astype(np.float16))
        expected_q5, _, _ = state.get_stream_bytes("sample.nmrl", 5)
        st_q5, hdrs_q5, body_q5 = _req("GET", "/api/stream/raw?name=sample.nmrl&q=5")
        assert st_q5 == 200
        assert body_q5 == expected_q5
        assert hdrs_q5.get("x-nmrl-quality") == "5"
        assert hdrs_q5.get("x-nmrl-native-quality") == "3"
        assert hdrs_q5.get("x-nmrl-has-ref") == "1"

        # 7. Path traversal & missing clip -> 404; bad query -> 400
        for bad_path in (
            "/api/stream/raw?name=missing.nmrl",
            "/api/stream/raw?name=../sample.nmrl",
            "/api/stream/raw?name=sub/sample.nmrl",
        ):
            st_404, _, _ = _req("GET", bad_path)
            assert st_404 == 404, f"Expected 404 for {bad_path}, got {st_404}"

        for bad_q in ("/api/stream/raw", "/api/stream/raw?name=sample.nmrl&q=nope"):
            st_400, _, _ = _req("GET", bad_q)
            assert st_400 == 400, f"Expected 400 for {bad_q}, got {st_400}"

        # 8. /api/stream/info exposes raw_url and model_url while preserving existing fields
        st_info, _, body_info = _req("GET", "/api/stream/info?name=sample.nmrl&q=3")
        assert st_info == 200
        info = json.loads(body_info.decode("utf-8"))
        assert info["raw_url"] == "/api/stream/raw?name=sample.nmrl&q=3"
        assert info["model_url"] == "/api/models/lighttae"
        for existing_key in (
            "name",
            "title",
            "category",
            "prompt",
            "bytes",
            "kbps",
            "quality",
            "native_quality",
            "max_quality",
            "has_ref",
            "audit",
        ):
            assert existing_key in info


def test_http_live_stream_nmrl_init_chunks_unpack_and_concurrent_bin(tmp_path, monkeypatch, player_http_server):
    import json
    import struct
    import sys
    import threading
    import nmr_live.player as player_mod
    from conftest import _make_fake_causal_streamer_module
    from nmr_live.codec import Nmr2LiveUnpacker

    rng = np.random.default_rng(202613)
    block_latents = [
        rng.normal(0.1 * i, 0.35, size=(1, 16, 2, 16, 16)).astype(np.float32) for i in range(4)
    ]
    fake_mod = _make_fake_causal_streamer_module(block_latents=block_latents, step_delay_s=0.02)
    monkeypatch.setitem(sys.modules, "nmr_live.causal_wan_mlx", fake_mod)
    monkeypatch.setattr(player_mod, "create_mlx_decoder", lambda *a, **kw: _CausalFakeDecoder(tag=2))
    monkeypatch.setattr(player_mod, "create_mlx_enhancer", lambda *a, **kw: None)

    captured_state: list[player_mod._RuntimeState] = []
    orig_state_cls = player_mod._RuntimeState

    class _CapturingState(orig_state_cls):
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("live_block_yield_s", 0.005)
            super().__init__(*args, **kwargs)
            captured_state.append(self)

    monkeypatch.setattr(player_mod, "_RuntimeState", _CapturingState)

    def _parse_nmrl_packets(raw: bytes):
        out = []
        off = 0
        while off + 4 <= len(raw):
            hdr_len = struct.unpack(">I", raw[off : off + 4])[0]
            hdr = json.loads(raw[off + 4 : off + 4 + hdr_len].decode("utf-8"))
            off += 4 + hdr_len
            if hdr.get("type") == "init":
                sz = int(hdr["init_size"])
                payload = [raw[off : off + sz]]
                off += sz
            elif hdr.get("type") == "block":
                payload = []
                for sz in hdr.get("chunk_sizes") or []:
                    payload.append(raw[off : off + sz])
                    off += sz
            else:
                payload = []
            out.append((hdr, payload))
        assert off == len(raw)
        return out

    with player_http_server(
        tmp_path,
        default_decoder="lighttae",
        wait_for=lambda: bool(captured_state),
    ) as srv:
        state = captured_state[0]
        _fetch = lambda path, headers=None: srv.request(
            "GET",
            path,
            headers=headers if headers is not None else {"Accept-Encoding": "gzip"},
            timeout=15.0,
        )

        # 1. Idle /api/live/stream/nmrl -> done packet; invalid since -> 400
        st_idle, hdrs_idle, body_idle = _fetch("/api/live/stream/nmrl?since=0")
        assert st_idle == 200
        assert hdrs_idle.get("content-type") == "application/octet-stream"
        assert hdrs_idle.get("connection", "").lower() == "close"
        assert "content-encoding" not in hdrs_idle
        idle_pkts = _parse_nmrl_packets(body_idle)
        assert len(idle_pkts) == 1 and idle_pkts[0][0]["type"] == "done"

        st_bad, _, _ = _fetch("/api/live/stream/nmrl?since=-1")
        assert st_bad == 400

        # 2. Active live session with concurrent /api/live/stream/nmrl and /api/live/stream/bin subscribers
        res = state.start_live(
            prompt="live nmrl test",
            width=128,
            height=128,
            quality=3,
            max_blocks=4,
            enhance="off",
        )
        assert res["status"] == "running"

        nmrl_res: dict[str, object] = {}
        bin_res: dict[str, object] = {}

        def _read_nmrl():
            nmrl_res["val"] = _fetch("/api/live/stream/nmrl?since=0")

        def _read_bin():
            bin_res["val"] = _fetch("/api/live/stream/bin?since=0")

        t_nmrl = threading.Thread(target=_read_nmrl)
        t_bin = threading.Thread(target=_read_bin)
        t_nmrl.start()
        t_bin.start()
        t_nmrl.join(timeout=15.0)
        t_bin.join(timeout=15.0)

        # Verify /api/live/status stays clean JSON without binary fields
        st_status, _, body_status = _fetch("/api/live/status", headers={"Accept-Encoding": "identity"})
        assert st_status == 200
        status_json = json.loads(body_status.decode("utf-8"))
        assert "nmrl_init_bytes" not in status_json and "events" not in status_json

        # Verify /api/live/stream/nmrl packets unpack cleanly with Nmr2LiveUnpacker
        st_n, hdrs_n, body_n = nmrl_res["val"]  # type: ignore[misc]
        assert st_n == 200
        assert "content-encoding" not in hdrs_n
        nmrl_pkts = _parse_nmrl_packets(body_n)
        assert nmrl_pkts[0][0]["type"] == "init"
        assert nmrl_pkts[-1][0]["type"] == "done"
        blk_pkts = [(h, blobs) for h, blobs in nmrl_pkts if h["type"] == "block"]
        assert len(blk_pkts) == 4

        unpacker = Nmr2LiveUnpacker(nmrl_pkts[0][1][0])
        decoded_chunks = []
        for idx, (hdr, blobs) in enumerate(blk_pkts):
            assert hdr["block_idx"] == idx
            assert "frame_bytes" not in hdr and "nmrl_chunks" not in hdr
            assert len(blobs) == 2
            for blob in blobs:
                z_dec = unpacker.decode_chunk(blob)
                assert z_dec.shape == (1, 16, 1, 16, 16)
                assert np.isfinite(z_dec).all()
                decoded_chunks.append(z_dec)
        assert len(decoded_chunks) == 8

        # Verify concurrent /api/live/stream/bin subscriber received all blocks without interference
        st_b, _, body_b = bin_res["val"]  # type: ignore[misc]
        assert st_b == 200
        bin_pkts = _parse_binary_packets(body_b)
        assert [h["type"] for h, _, _ in bin_pkts] == ["block", "block", "block", "block", "done"]


def test_static_wasm_mjs_mime_types_and_lighttae_onnx_format(tmp_path, monkeypatch, player_http_server):
    import hashlib
    import json
    from nmr_live import player as player_mod

    rng = np.random.default_rng(707)
    z = rng.normal(0.0, 0.5, size=(1, 16, 2, 16, 16)).astype(np.float32)
    (tmp_path / "demo.nmrl").write_bytes(
        pack_nmrl(z, rgb_size=(128, 128), n_rgb_frames=5, fps_num=16, quality=3, prompt="demo")
    )

    fake_static = tmp_path / "static_root"
    (fake_static / "ort").mkdir(parents=True)
    (fake_static / "nmr_wasm.wasm").write_bytes(b"\x00asm\x01\x00\x00\x00")
    (fake_static / "ort" / "ort.webgpu.min.mjs").write_text("export const ort = 1;\n", encoding="utf-8")
    (fake_static / "ort" / "ort-wasm-simd-threaded.asyncify.wasm").write_bytes(b"\x00asm\x01\x00\x00\x00test")
    (fake_static / "nmrl-worker.js").write_text("// worker\n", encoding="utf-8")
    (tmp_path / "outside.wasm").write_bytes(b"secret")

    fake_onnx_bytes = b"ONNX-FAKE-LIGHTTAE-FP16-PAYLOAD"
    fake_onnx_path = tmp_path / "lighttae_v2_fp16.onnx"
    fake_onnx_path.write_bytes(fake_onnx_bytes)
    expected_onnx_etag = f'"{hashlib.sha256(fake_onnx_bytes).hexdigest()[:32]}"'

    fake_int8_bytes = b"INT8-FAKE-LIGHTTAE-BUNDLE-PAYLOAD"
    fake_int8_path = tmp_path / "lighttae_v2_int8.bin"
    fake_int8_path.write_bytes(fake_int8_bytes)
    expected_int8_etag = f'"{hashlib.sha256(fake_int8_bytes).hexdigest()[:32]}"'

    fake_ohwi_bytes = b"OHWI-FAKE-LIGHTTAE-WEIGHTS"
    expected_ohwi_etag = f'"{player_mod.LIGHTTAEW2_1_V2_SHA256[:32]}"'

    monkeypatch.setattr(player_mod, "STATIC_DIR", fake_static)
    monkeypatch.setattr(player_mod, "create_mlx_decoder", lambda name, dtype="float16": _CausalFakeDecoder(tag=1))

    captured_states: list[object] = []
    orig_state_cls = player_mod._RuntimeState

    class _CapturingState(orig_state_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.lighttae_onnx_path = fake_onnx_path
            self.lighttae_int8_path = fake_int8_path
            self.lighttae_weights_cache = (fake_ohwi_bytes, expected_ohwi_etag)
            captured_states.append(self)

    monkeypatch.setattr(player_mod, "_RuntimeState", _CapturingState)

    with player_http_server(
        tmp_path,
        default_decoder="lighttae",
        wait_for=lambda: bool(captured_states),
    ) as srv:
        _req = lambda method, path, headers=None: srv.request(method, path, headers=headers)

        # 1. .wasm and nested .mjs / .wasm under /static/ return valid MIME types
        st, hdrs, body = _req("GET", "/static/nmr_wasm.wasm")
        assert st == 200
        assert hdrs["content-type"] == "application/wasm"
        assert body == b"\x00asm\x01\x00\x00\x00"

        st, hdrs, body = _req("GET", "/static/ort/ort.webgpu.min.mjs")
        assert st == 200
        assert hdrs["content-type"] == "application/javascript; charset=utf-8"
        assert b"export const ort = 1;" in body

        st, hdrs, body = _req("HEAD", "/static/ort/ort-wasm-simd-threaded.asyncify.wasm")
        assert st == 200
        assert hdrs["content-type"] == "application/wasm"
        assert body == b""

        st, hdrs, body = _req("GET", "/static/client-core/profiles.js")
        assert st == 200
        assert hdrs["content-type"] == "application/javascript; charset=utf-8"
        assert b"PROFILES" in body

        # Path traversal is rejected
        st, _, _ = _req("GET", "/static/../outside.wasm")
        assert st == 404

        # 2. Default /api/models/lighttae returns unchanged OHWI payload + ETag
        st, hdrs, body = _req("GET", "/api/models/lighttae")
        assert st == 200
        assert body == fake_ohwi_bytes
        assert hdrs["etag"] == expected_ohwi_etag
        assert "immutable" in hdrs["cache-control"]

        # 3. /api/models/lighttae?format=onnx returns ONNX payload + ETag + 304 support
        st, hdrs, body = _req("GET", "/api/models/lighttae?format=onnx")
        assert st == 200
        assert body == fake_onnx_bytes
        assert hdrs["etag"] == expected_onnx_etag
        assert "immutable" in hdrs["cache-control"]

        st_head, hdrs_head, body_head = _req("HEAD", "/api/models/lighttae?format=onnx")
        assert st_head == 200
        assert hdrs_head["etag"] == expected_onnx_etag
        assert body_head == b""

        st_304, _, body_304 = _req(
            "GET", "/api/models/lighttae?format=onnx", {"If-None-Match": expected_onnx_etag}
        )
        assert st_304 == 304
        assert body_304 == b""

        # 3b. /api/models/lighttae?format=int8 returns INT8 bundle + ETag + 304 support
        st_i8, hdrs_i8, body_i8 = _req("GET", "/api/models/lighttae?format=int8")
        assert st_i8 == 200
        assert body_i8 == fake_int8_bytes
        assert hdrs_i8["etag"] == expected_int8_etag
        assert "immutable" in hdrs_i8["cache-control"]

        st_i8_304, _, body_i8_304 = _req(
            "GET", "/api/models/lighttae?format=int8", {"If-None-Match": expected_int8_etag}
        )
        assert st_i8_304 == 304
        assert body_i8_304 == b""

        # 4. Invalid format returns 400
        st_bad, _, body_bad = _req("GET", "/api/models/lighttae?format=invalid")
        assert st_bad == 400
        assert "format" in json.loads(body_bad.decode("utf-8"))["error"].lower()

        # 5. Missing ONNX returns 404 cleanly
        captured_states[0].lighttae_onnx_cache = None
        captured_states[0].lighttae_onnx_path = tmp_path / "does_not_exist.onnx"
        fake_onnx_path.unlink()
        monkeypatch.setattr(
            player_mod,
            "ensure_lightvae_files",
            lambda: (_ for _ in ()).throw(FileNotFoundError("no weights")),
        )
        st_404, _, _ = _req("GET", "/api/models/lighttae?format=onnx")
        assert st_404 == 404
