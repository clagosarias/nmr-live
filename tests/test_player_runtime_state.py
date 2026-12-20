"""Player runtime state tests: caches, thumbnail budgets, singleflight deduplication, and sanity checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from conftest import _CausalFakeDecoder, _CountingReader
from nmr_live.codec import pack_nmrl, unpack_nmrl_header
from nmr_live.paths import LIGHTVAE_CACHE_DIR


def test_player_runtime_state_thumbnails_and_quality_repack(tmp_path):
    if not (LIGHTVAE_CACHE_DIR / "lighttaew2_1_v2.safetensors").is_file():
        pytest.skip("lighttaew2_1_v2.safetensors not cached")
    from nmr_live.player import _RuntimeState

    rng = np.random.default_rng(55)
    z = rng.normal(0.0, 0.7, size=(1, 16, 4, 16, 16)).astype(np.float32)
    clip = tmp_path / "demo.nmrl"
    clip.write_bytes(pack_nmrl(z, rgb_size=(128, 128), n_rgb_frames=13, fps_num=16, quality=3, prompt="clip"))

    st = _RuntimeState(tmp_path)
    # Without .ref.npz, downward repack Q3 -> Q1 succeeds while upward Q3 -> Q5 clamps to native Q3
    b_q1, has_ref, nat = st.get_stream_bytes("demo.nmrl", 1)
    assert not has_ref and nat == 3
    assert unpack_nmrl_header(b_q1).quality == 1
    b_q5_clamped, _, _ = st.get_stream_bytes("demo.nmrl", 5)
    assert unpack_nmrl_header(b_q5_clamped).quality == 3

    # With .ref.npz, full Q5 repack unlocks
    np.savez_compressed(clip.with_suffix(".ref.npz"), latents=z.astype(np.float16))
    st.repack_cache.clear()
    b_q5, has_ref2, _ = st.get_stream_bytes("demo.nmrl", 5)
    assert has_ref2 and unpack_nmrl_header(b_q5).quality == 5

    jpg = st.get_thumbnail_jpeg("demo.nmrl")
    assert jpg[:2] == b"\xff\xd8" and len(jpg) > 200
    assert "thumb_v" in st.list_streams()[0]

    bio = tmp_path / "bioluminescent_waves.nmrl"
    bio.write_bytes(pack_nmrl(z, rgb_size=(128, 128), n_rgb_frames=13, fps_num=16, quality=5, prompt="bio"))
    streams = st.list_streams()
    assert streams[0]["name"] == "bioluminescent_waves.nmrl" and streams[0]["is_default"] is True


def test_runtime_state_cache_lru_eviction_and_mtime_invalidation(tmp_path, monkeypatch):
    import os
    from nmr_live import player as player_mod
    from nmr_live.player import _RuntimeState

    rng = np.random.default_rng(999)
    z1 = rng.normal(0.0, 0.7, size=(1, 16, 3, 16, 16)).astype(np.float32)
    z2 = rng.normal(0.3, 0.7, size=(1, 16, 3, 16, 16)).astype(np.float32)
    z3 = rng.normal(-0.3, 0.7, size=(1, 16, 3, 16, 16)).astype(np.float32)

    p1 = tmp_path / "c1.nmrl"
    p2 = tmp_path / "c2.nmrl"
    p3 = tmp_path / "c3.nmrl"
    p1.write_bytes(pack_nmrl(z1, rgb_size=(128, 128), n_rgb_frames=9, fps_num=16, quality=3, prompt="c1"))
    p2.write_bytes(pack_nmrl(z2, rgb_size=(128, 128), n_rgb_frames=9, fps_num=16, quality=3, prompt="c2"))
    p3.write_bytes(pack_nmrl(z3, rgb_size=(128, 128), n_rgb_frames=9, fps_num=16, quality=3, prompt="c3"))

    fake_dec = _CausalFakeDecoder(tag=1)
    monkeypatch.setattr(player_mod, "create_mlx_decoder", lambda name, dtype="float16": fake_dec)

    st = _RuntimeState(tmp_path, repack_cache_max_entries=2, thumb_cache_max_entries=2)

    # Repack LRU eviction by entry count with MRU promotion on hit
    b1, _, _ = st.get_stream_bytes("c1.nmrl", 1)
    st.get_stream_bytes("c2.nmrl", 1)
    assert len(st.repack_cache) == 2
    # Touch c1 to promote it to MRU so c2 is evicted when c3 is added
    b1_again, _, _ = st.get_stream_bytes("c1.nmrl", 1)
    assert b1_again == b1
    st.get_stream_bytes("c3.nmrl", 1)
    cached_names = [k[0] for k in st.repack_cache.keys()]
    assert cached_names == ["c1.nmrl", "c3.nmrl"]

    # Clip mtime invalidation in repack_cache
    old_c1_key = next(k for k in st.repack_cache if k[0] == "c1.nmrl")
    p1.write_bytes(pack_nmrl(z2, rgb_size=(128, 128), n_rgb_frames=9, fps_num=16, quality=3, prompt="c1-updated"))
    os.utime(p1, ns=(old_c1_key[3] + 10_000_000, old_c1_key[3] + 10_000_000))
    b1_new, _, _ = st.get_stream_bytes("c1.nmrl", 1)
    assert unpack_nmrl_header(b1_new).prompt == "c1-updated"
    assert old_c1_key not in st.repack_cache

    # .ref.npz creation and mtime invalidation in repack_cache
    ref1 = p1.with_suffix(".ref.npz")
    np.savez_compressed(ref1, latents=z1.astype(np.float16))
    b1_q5_a, has_ref, _ = st.get_stream_bytes("c1.nmrl", 5)
    assert has_ref and unpack_nmrl_header(b1_q5_a).quality == 5
    ref_key_a = next(k for k in st.repack_cache if k[0] == "c1.nmrl" and k[1] == 5)
    assert ref_key_a[4] is not None

    np.savez_compressed(ref1, latents=z3.astype(np.float16))
    os.utime(ref1, ns=(ref_key_a[4] + 20_000_000, ref_key_a[4] + 20_000_000))
    b1_q5_b, _, _ = st.get_stream_bytes("c1.nmrl", 5)
    assert b1_q5_b != b1_q5_a
    assert ref_key_a not in st.repack_cache

    # Single repacked clip larger than byte budget is returned without being cached
    st_tiny = _RuntimeState(tmp_path, repack_cache_max_bytes=64, repack_cache_max_entries=4)
    b_oversized, _, _ = st_tiny.get_stream_bytes("c1.nmrl", 1)
    assert len(b_oversized) > 64
    assert len(st_tiny.repack_cache) == 0

    # Byte-budget LRU eviction evicts oldest entries when cumulative bytes exceed limit
    st_bytes = _RuntimeState(tmp_path, repack_cache_max_bytes=int(len(b_oversized) * 1.5), repack_cache_max_entries=10)
    st_bytes.get_stream_bytes("c1.nmrl", 1)
    st_bytes.get_stream_bytes("c2.nmrl", 1)
    assert len(st_bytes.repack_cache) == 1
    assert next(iter(st_bytes.repack_cache.keys()))[0] == "c2.nmrl"

    # .clear() compatibility
    st.repack_cache.clear()
    assert len(st.repack_cache) == 0

    # thumb_cache LRU eviction by entry count with MRU promotion
    t1 = st.get_thumbnail_jpeg("c1.nmrl")
    st.get_thumbnail_jpeg("c2.nmrl")
    assert len(st.thumb_cache) == 2
    assert st.get_thumbnail_jpeg("c1.nmrl") == t1  # promote c1
    st.get_thumbnail_jpeg("c3.nmrl")
    assert [k[0] for k in st.thumb_cache.keys()] == ["c1.nmrl", "c3.nmrl"]
    st.thumb_cache.clear()
    assert len(st.thumb_cache) == 0


def test_runtime_state_thumb_byte_budget_invalidation_summary_and_static_caches(tmp_path, monkeypatch):
    import os
    from nmr_live import player as player_mod
    from nmr_live.player import _RuntimeState

    rng = np.random.default_rng(1234)
    z1 = rng.normal(0.0, 0.7, size=(1, 16, 3, 16, 16)).astype(np.float32)
    z2 = rng.normal(0.4, 0.7, size=(1, 16, 3, 16, 16)).astype(np.float32)

    p1 = tmp_path / "c1.nmrl"
    p2 = tmp_path / "c2.nmrl"
    p1.write_bytes(pack_nmrl(z1, rgb_size=(128, 128), n_rgb_frames=9, fps_num=16, quality=3, prompt="c1"))
    p2.write_bytes(pack_nmrl(z2, rgb_size=(128, 128), n_rgb_frames=9, fps_num=16, quality=3, prompt="c2"))

    fake_dec = _CausalFakeDecoder(tag=2)
    monkeypatch.setattr(player_mod, "create_mlx_decoder", lambda name, dtype="float16": fake_dec)

    # 1. thumb_cache byte-budget eviction and oversized-entry bypass without evicting existing entries
    st_probe = _RuntimeState(tmp_path, thumb_cache_max_entries=10)
    t1 = st_probe.get_thumbnail_jpeg("c1.nmrl")
    t2 = st_probe.get_thumbnail_jpeg("c2.nmrl")
    assert len(t1) > 0 and len(t2) > 0

    budget = max(len(t1), len(t2)) + min(len(t1), len(t2)) // 2
    st_thumb_bytes = _RuntimeState(tmp_path, thumb_cache_max_entries=10, thumb_cache_max_bytes=budget)
    st_thumb_bytes.get_thumbnail_jpeg("c1.nmrl")
    assert [k[0] for k in st_thumb_bytes.thumb_cache.keys()] == ["c1.nmrl"]
    st_thumb_bytes.get_thumbnail_jpeg("c2.nmrl")
    assert [k[0] for k in st_thumb_bytes.thumb_cache.keys()] == ["c2.nmrl"]

    # Oversized entry bypasses insertion without evicting existing entries
    st_thumb_bytes.thumb_cache_max_bytes = len(t1) - 1
    t1_bypass = st_thumb_bytes.get_thumbnail_jpeg("c1.nmrl")
    assert t1_bypass == t1
    assert [k[0] for k in st_thumb_bytes.thumb_cache.keys()] == ["c2.nmrl"]

    # Zero-entry limit also bypasses insertion
    st_thumb_zero = _RuntimeState(tmp_path, thumb_cache_max_entries=0, thumb_cache_max_bytes=1024 * 1024)
    assert st_thumb_zero.get_thumbnail_jpeg("c1.nmrl") == t1
    assert len(st_thumb_zero.thumb_cache) == 0

    # 2. _invalidate_clip clears entries for the target clip across thumb, repack, and summary caches
    st = _RuntimeState(tmp_path, repack_cache_max_entries=10, thumb_cache_max_entries=10)
    st.list_streams()
    st.get_stream_bytes("c1.nmrl", 1)
    st.get_stream_bytes("c2.nmrl", 1)
    st.get_thumbnail_jpeg("c1.nmrl")
    st.get_thumbnail_jpeg("c2.nmrl")
    assert {k[0] for k in st.summary_cache} == {"c1.nmrl", "c2.nmrl"}
    assert {k[0] for k in st.repack_cache} == {"c1.nmrl", "c2.nmrl"}
    assert {k[0] for k in st.thumb_cache} == {"c1.nmrl", "c2.nmrl"}

    st._invalidate_clip("c1.nmrl")
    assert [k[0] for k in st.summary_cache] == ["c2.nmrl"]
    assert [k[0] for k in st.repack_cache] == ["c2.nmrl"]
    assert [k[0] for k in st.thumb_cache] == ["c2.nmrl"]

    # 3. summary_cache stale-key pruning on mtime update and clip removal
    items_a = st.list_streams()
    assert {it["name"] for it in items_a} == {"c1.nmrl", "c2.nmrl"}
    old_c1_skey = next(k for k in st.summary_cache if k[0] == "c1.nmrl")
    p1.write_bytes(pack_nmrl(z2, rgb_size=(128, 128), n_rgb_frames=9, fps_num=16, quality=3, prompt="c1-v2"))
    os.utime(p1, ns=(old_c1_skey[2] + 10_000_000, old_c1_skey[2] + 10_000_000))
    items_b = st.list_streams()
    c1_item = next(it for it in items_b if it["name"] == "c1.nmrl")
    assert c1_item["prompt"] == "c1-v2"
    assert old_c1_skey not in st.summary_cache
    assert len([k for k in st.summary_cache if k[0] == "c1.nmrl"]) == 1

    # Removing c2.nmrl prunes its stale summary_cache entry
    p2.unlink()
    items_c = st.list_streams()
    assert [it["name"] for it in items_c] == ["c1.nmrl"]
    assert [k[0] for k in st.summary_cache] == ["c1.nmrl"]

    # 4. static_cache remains a plain dict and prunes stale keys on mtime change
    asset = tmp_path / "app.js"
    asset.write_text("console.log('v1');", encoding="utf-8")
    raw1, gz1, etag1 = st.get_static_asset(asset, compressible=True)
    assert type(st.static_cache) is dict
    assert raw1 == b"console.log('v1');"
    assert gz1 is not None
    assert len(st.static_cache) == 1
    old_asset_key = next(iter(st.static_cache.keys()))

    # Repeated read hits cache
    assert st.get_static_asset(asset, compressible=True) == (raw1, gz1, etag1)

    # Updating file mtime/content replaces stale static_cache entry
    asset.write_text("console.log('v2-updated');", encoding="utf-8")
    os.utime(asset, ns=(old_asset_key[2] + 15_000_000, old_asset_key[2] + 15_000_000))
    raw2, gz2, etag2 = st.get_static_asset(asset, compressible=True)
    assert raw2 == b"console.log('v2-updated');"
    assert gz2 is not None and etag2 != etag1
    assert old_asset_key not in st.static_cache
    assert len(st.static_cache) == 1


def test_sanity_check_optional_mp4_and_enhance(tmp_path, monkeypatch):
    import nmr_live.runtime as rt

    rng = np.random.default_rng(19)
    z = rng.normal(0.0, 0.7, size=(1, 16, 4, 6, 8)).astype(np.float32)
    nmrl_path = tmp_path / "clip.nmrl"
    nmrl_path.write_bytes(
        pack_nmrl(z, rgb_size=(64, 48), n_rgb_frames=13, fps_num=16, quality=3, prompt="check-mp4", version=2)
    )

    decoder_creations = 0
    decode_calls = 0
    saved_mp4s: list[tuple[np.ndarray, Path, float]] = []

    class _StubDecoder:
        decoder_name = "lighttae"

        def reset_state(self) -> None:
            pass

        def decode_chunk(self, z_chunk: np.ndarray) -> np.ndarray:
            nonlocal decode_calls
            decode_calls += 1
            # Return 4 frames per chunk (16 total) so decode_nmrl trims to hdr.n_rgb_frames=13
            return np.full((4, 48, 64, 3), 120, dtype=np.uint8)

    def _fake_create_decoder(name: str = "lighttae", dtype: str = "float16"):
        nonlocal decoder_creations
        decoder_creations += 1
        return _StubDecoder()

    monkeypatch.setattr(rt, "create_mlx_decoder", _fake_create_decoder)
    monkeypatch.setattr(rt, "save_video_mp4", lambda frames, path, fps: saved_mp4s.append((frames.copy(), Path(path), float(fps))))

    # 1. Without out_mp4: 1 decoder, 1 warmup + 4 chunks, no MP4 saved
    chk0 = rt.sanity_check(nmrl_path, decoder_name="lighttae")
    assert decoder_creations == 1 and decode_calls == 5
    assert saved_mp4s == []
    assert chk0["frames_out"] == 13 and chk0["out_resolution"] == [64, 48] and chk0["enhance"] == "off"

    # 2. With out_mp4 and enhance="off": 1 decoder, saves trimmed 1x frames
    decoder_creations = 0
    decode_calls = 0
    mp4_plain = tmp_path / "plain.mp4"
    chk1 = rt.sanity_check(nmrl_path, decoder_name="lighttae", out_mp4=mp4_plain, enhance="off")
    assert decoder_creations == 1 and decode_calls == 5
    assert len(saved_mp4s) == 1
    assert saved_mp4s[0][0].shape == (13, 48, 64, 3)
    assert saved_mp4s[0][1] == mp4_plain and saved_mp4s[0][2] == 16.0
    assert chk1["out_resolution"] == [64, 48] and chk1["enhance"] == "off"

    # 3. With out_mp4 and enhance="fast": 1 decoder, metrics stay unenhanced 1x, MP4 gets 2x enhanced frames
    decoder_creations = 0
    decode_calls = 0
    saved_mp4s.clear()
    mp4_enh = tmp_path / "enh.mp4"
    pytest.importorskip("mlx.core")
    chk2 = rt.sanity_check(nmrl_path, decoder_name="lighttae", out_mp4=mp4_enh, enhance="fast")
    assert decoder_creations == 1 and decode_calls == 5
    assert len(saved_mp4s) == 1
    assert saved_mp4s[0][0].shape == (13, 96, 128, 3) and saved_mp4s[0][0].dtype == np.uint8
    assert saved_mp4s[0][1] == mp4_enh and saved_mp4s[0][2] == 16.0
    assert chk2["out_resolution"] == [64, 48] and chk2["enhance"] == "off" and chk2["decode_fps"] > 0


def test_get_thumbnail_jpeg_chunk0_streaming_lock_release_and_edge_cases(tmp_path, monkeypatch):
    import cv2
    from nmr_live import codec as codec_mod
    from nmr_live import player as player_mod
    from nmr_live.player import _RuntimeState

    rng = np.random.default_rng(202661)
    z = rng.normal(0.0, 0.8, size=(1, 16, 6, 16, 16)).astype(np.float32)
    pkt = pack_nmrl(z, rgb_size=(256, 128), n_rgb_frames=21, fps_num=16, quality=3, prompt="thumb-chunk0", version=2)
    clip = tmp_path / "thumb_demo.nmrl"
    clip.write_bytes(pkt)
    hdr = unpack_nmrl_header(pkt)

    # 1. Normal case: only chunk 0 is read and decoded, lock is free during CPU unpack and cv2.imencode
    fake_dec = _CausalFakeDecoder(tag=4)
    monkeypatch.setattr(player_mod, "create_mlx_decoder", lambda name, dtype="float16": fake_dec)
    st = _RuntimeState(tmp_path)

    orig_open = Path.open
    orig_read_bytes = Path.read_bytes
    orig_imencode = cv2.imencode
    orig_decode_v2 = codec_mod._decode_v2_chunk
    bytes_read: list[int] = []
    lock_free_during_unpack: list[bool] = []
    lock_free_during_imencode: list[bool] = []

    def _forbid_read_bytes(self):
        if self == clip:
            raise AssertionError("get_thumbnail_jpeg must not call read_bytes() on the full .nmrl file")
        return orig_read_bytes(self)

    def _spy_decode_v2(*args, **kwargs):
        acquired = st.mlx_lock.acquire(blocking=False)
        if acquired:
            st.mlx_lock.release()
        lock_free_during_unpack.append(acquired)
        return orig_decode_v2(*args, **kwargs)

    def _spy_imencode(*args, **kwargs):
        acquired = st.mlx_lock.acquire(blocking=False)
        if acquired:
            st.mlx_lock.release()
        lock_free_during_imencode.append(acquired)
        return orig_imencode(*args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", _forbid_read_bytes)
    monkeypatch.setattr(
        Path,
        "open",
        lambda self, mode="r", *a, **kw: _CountingReader(orig_open(self, mode, *a, **kw), bytes_read)
        if self == clip and "b" in mode
        else orig_open(self, mode, *a, **kw),
    )
    monkeypatch.setattr(codec_mod, "_decode_v2_chunk", _spy_decode_v2)
    monkeypatch.setattr(cv2, "imencode", _spy_imencode)

    jpg = st.get_thumbnail_jpeg("thumb_demo.nmrl")
    assert jpg[:2] == b"\xff\xd8"
    img = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img is not None and img.shape[1] == 384
    assert fake_dec.decode_calls == 1
    assert sum(bytes_read) == hdr.payload_offset + hdr.chunk_lengths[0]
    assert lock_free_during_unpack == [True]
    assert lock_free_during_imencode == [True]

    # 2. Edge case: decoder returns 0 frames for chunk 0 -> falls back to chunk 1 without reading chunk 2+
    class _EmptyChunk0Decoder(_CausalFakeDecoder):
        def decode_chunk(self, z_chunk: np.ndarray) -> np.ndarray:
            if self.decode_calls == 0:
                self.decode_calls += 1
                return np.empty((0, 16, 16, 3), dtype=np.uint8)
            return super().decode_chunk(z_chunk)

    fallback_dec = _EmptyChunk0Decoder(tag=5)
    monkeypatch.setattr(player_mod, "create_mlx_decoder", lambda name, dtype="float16": fallback_dec)
    st2 = _RuntimeState(tmp_path)
    bytes_read.clear()
    jpg2 = st2.get_thumbnail_jpeg("thumb_demo.nmrl")
    assert jpg2[:2] == b"\xff\xd8"
    assert fallback_dec.decode_calls == 2
    assert sum(bytes_read) == hdr.payload_offset + hdr.chunk_lengths[0] + hdr.chunk_lengths[1]

    # 3. Edge case: decoder returns 0 frames for all chunks -> falls back to black RGB placeholder
    class _AlwaysEmptyDecoder(_CausalFakeDecoder):
        def decode_chunk(self, z_chunk: np.ndarray) -> np.ndarray:
            self.decode_calls += 1
            return np.empty((0, 16, 16, 3), dtype=np.uint8)

    empty_dec = _AlwaysEmptyDecoder(tag=6)
    monkeypatch.setattr(player_mod, "create_mlx_decoder", lambda name, dtype="float16": empty_dec)
    st3 = _RuntimeState(tmp_path)
    jpg_black = st3.get_thumbnail_jpeg("thumb_demo.nmrl")
    img_black = cv2.imdecode(np.frombuffer(jpg_black, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img_black is not None and img_black.shape == (192, 384, 3)
    assert int(img_black.max()) == 0


def test_thumbnail_singleflight_deduplication_and_error_cleanup(tmp_path, monkeypatch):
    import threading
    import time
    from nmr_live import player as player_mod
    from nmr_live.player import _RuntimeState

    rng = np.random.default_rng(123)
    lat = rng.standard_normal((1, 16, 2, 8, 8)).astype(np.float32)
    clip_bytes = pack_nmrl(lat, rgb_size=(64, 64), n_rgb_frames=5, quality=3, prompt="singleflight")
    (tmp_path / "hero.nmrl").write_bytes(clip_bytes)

    entered_decode = threading.Event()
    release_decode = threading.Event()

    class _SlowCountingDecoder:
        def __init__(self, should_fail: bool = False) -> None:
            self.decode_calls = 0
            self.should_fail = should_fail

        def reset_state(self) -> None:
            pass

        def decode_chunk(self, z_chunk):
            self.decode_calls += 1
            entered_decode.set()
            release_decode.wait(timeout=5.0)
            if self.should_fail:
                raise RuntimeError("transient thumbnail decode failure")
            return np.full((1, 64, 64, 3), 140, dtype=np.uint8)

    dec = _SlowCountingDecoder()
    monkeypatch.setattr(player_mod, "create_mlx_decoder", lambda *a, **kw: dec)
    st = _RuntimeState(tmp_path, default_decoder="lighttae")

    # 1. Six concurrent requests for the same clip execute only 1 chunk-0 decode
    n_threads = 6
    results: list[bytes] = []
    errors: list[BaseException] = []
    res_lock = threading.Lock()
    start_barrier = threading.Barrier(n_threads)

    def _worker() -> None:
        try:
            start_barrier.wait(timeout=5.0)
            jpg = st.get_thumbnail_jpeg("hero.nmrl")
            with res_lock:
                results.append(jpg)
        except BaseException as exc:
            with res_lock:
                errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(n_threads)]
    for t in threads:
        t.start()

    assert entered_decode.wait(timeout=5.0), "Leader thread did not enter decode_chunk"
    # Give sibling threads a moment to park on the singleflight Event
    time.sleep(0.05)
    release_decode.set()

    for t in threads:
        t.join(timeout=5.0)

    assert not errors
    assert len(results) == n_threads
    assert dec.decode_calls == 1, f"Expected 1 chunk-0 decode, got {dec.decode_calls}"
    assert all(r[:2] == b"\xff\xd8" and r == results[0] for r in results)
    assert len(st._thumb_inflight) == 0

    # 2. Failure clears _thumb_inflight in finally so a subsequent request succeeds cleanly
    st.thumb_cache.clear()
    dec.decode_calls = 0
    dec.should_fail = True
    release_decode.set()
    with pytest.raises(RuntimeError, match="transient thumbnail decode failure"):
        st.get_thumbnail_jpeg("hero.nmrl")
    assert len(st._thumb_inflight) == 0

    dec.should_fail = False
    jpg_ok = st.get_thumbnail_jpeg("hero.nmrl")
    assert jpg_ok[:2] == b"\xff\xd8"
    assert dec.decode_calls == 2
    assert len(st._thumb_inflight) == 0


def test_compute_etag_monkeypatch_and_slugify_prompt(tmp_path, monkeypatch):
    import hashlib
    import nmr_live._player_state as state_mod
    import nmr_live.player as player_mod

    # 1. Unified _compute_etag identity and default SHA-256 format
    assert player_mod._compute_etag is state_mod._compute_etag
    sample = b"nmr-live-etag-sample"
    assert player_mod._compute_etag(sample) == f'"{hashlib.sha256(sample).hexdigest()[:32]}"'

    # 2. Monkeypatching nmr_live.player._compute_etag applies to both get_static_asset and get_lighttae_onnx_payload
    monkeypatch.setattr(player_mod, "create_mlx_decoder", lambda name, dtype="float16": _CausalFakeDecoder(tag=1))
    seen_payloads: list[bytes] = []

    def _custom_etag(raw: bytes) -> str:
        seen_payloads.append(raw)
        return f'"custom-{len(raw)}"'

    monkeypatch.setattr(player_mod, "_compute_etag", _custom_etag)

    st = player_mod._RuntimeState(tmp_path, default_decoder="lighttae")
    asset = tmp_path / "demo.js"
    asset_bytes = b"console.log('etag-test');"
    asset.write_bytes(asset_bytes)
    raw_asset, gz_asset, asset_etag = st.get_static_asset(asset, compressible=True)
    assert raw_asset == asset_bytes
    assert gz_asset is not None
    assert asset_etag == f'"custom-{len(asset_bytes)}"'

    onnx_bytes = b"ONNX-MONKEYPATCH-ETAG-PAYLOAD"
    onnx_path = tmp_path / "lighttae_v2_fp16.onnx"
    onnx_path.write_bytes(onnx_bytes)
    st.lighttae_onnx_path = onnx_path
    raw_onnx, onnx_etag = st.get_lighttae_onnx_payload()
    assert raw_onnx == onnx_bytes
    assert onnx_etag == f'"custom-{len(onnx_bytes)}"'
    assert seen_payloads == [asset_bytes, onnx_bytes]

    # 3. Unified _slugify_prompt handles normalization, truncation before strip, and fallbacks
    assert player_mod._slugify_prompt is state_mod._slugify_prompt
    assert player_mod._slugify_prompt("Neon Rain: Tokyo!", max_len=28, default="clip") == "neon_rain__tokyo"
    assert player_mod._slugify_prompt("a" * 21 + "!trailing", max_len=22, default="live") == "a" * 21
    assert player_mod._slugify_prompt("a" * 27 + " more", max_len=28, default="clip") == "a" * 27
    assert player_mod._slugify_prompt("   ---   abc", max_len=6, default="clip") == "clip"
    assert player_mod._slugify_prompt("!!! ???", max_len=22, default="live") == "live"
    assert player_mod._slugify_prompt("", max_len=28, default="clip") == "clip"
