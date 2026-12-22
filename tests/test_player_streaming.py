"""Player streaming tests: latent transforms, chunk streaming, binary packet framing, lazy iteration, and live worker."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from conftest import (
    _CausalFakeDecoder,
    _CountingReader,
    _MemWriter,
    _TrackingLock,
    _make_fake_causal_streamer_module,
    _parse_binary_packets,
)
from nmr_live.codec import (
    audit_nmrl,
    iter_nmrl_chunks,
    pack_nmrl,
    unpack_nmrl,
    unpack_nmrl_header,
)
from nmr_live.paths import LIGHTVAE_CACHE_DIR
from nmr_live.runtime import (
    apply_latent_grade,
    decode_nmrl,
    interpolate_latents_2x,
    iter_decoded_rgb_chunks,
    iter_transformed_latent_chunks,
    morph_nmrl_streams,
)



def test_latent_transforms_2x_slerp_and_grade():
    rng = np.random.default_rng(7)
    z = rng.normal(0.0, 1.0, size=(1, 16, 5, 16, 16)).astype(np.float32)
    z2_lin = interpolate_latents_2x(z, mode="linear")
    assert z2_lin.shape == (1, 16, 9, 16, 16)
    assert np.allclose(z2_lin[:, :, 0::2], z)
    assert np.allclose(z2_lin[:, :, 1], 0.5 * (z[:, :, 0] + z[:, :, 1]))

    z2_slerp = interpolate_latents_2x(z)
    assert z2_slerp.shape == (1, 16, 9, 16, 16)
    assert np.allclose(z2_slerp[:, :, 0::2], z)
    n0 = np.linalg.norm(z[:, :, 0], axis=1)
    n1 = np.linalg.norm(z[:, :, 1], axis=1)
    n_mid_slerp = np.linalg.norm(z2_slerp[:, :, 1], axis=1)
    assert np.allclose(n_mid_slerp, 0.5 * (n0 + n1), atol=1e-4)

    zg = apply_latent_grade(z, contrast=1.25, warmth=0.3)
    assert zg.shape == z.shape
    assert not np.allclose(zg, z)


def test_slerp_interpolation_norm_preservation_and_stream_morph(tmp_path):
    rng = np.random.default_rng(2026)
    z_a = rng.normal(0.0, 1.0, size=(1, 16, 5, 16, 16)).astype(np.float32)
    z_b = rng.normal(0.0, 1.0, size=(1, 16, 5, 16, 16)).astype(np.float32)

    lin_2x = interpolate_latents_2x(z_a, mode="linear")
    slerp_2x = interpolate_latents_2x(z_a, mode="slerp")
    mean_norm_lin = float(np.mean(np.linalg.norm(lin_2x[:, :, 1::2], axis=1)))
    mean_norm_slerp = float(np.mean(np.linalg.norm(slerp_2x[:, :, 1::2], axis=1)))
    assert mean_norm_slerp > mean_norm_lin

    p_a = tmp_path / "a.nmrl"
    p_b = tmp_path / "b.nmrl"
    p_out = tmp_path / "morphed.nmrl"
    p_a.write_bytes(pack_nmrl(z_a, rgb_size=(128, 128), n_rgb_frames=17, quality=3, prompt="sunrise", version=2))
    p_b.write_bytes(pack_nmrl(z_b, rgb_size=(128, 128), n_rgb_frames=17, quality=3, prompt="aurora", version=2))

    morphed, pkt, info = morph_nmrl_streams([p_a, p_b], out_path=p_out, transition_chunks=3)
    assert p_out.is_file()
    assert morphed.shape == (1, 16, 7, 16, 16)
    assert info["chunks"] == 7 and info["n_rgb_frames"] == 25
    assert sum(audit_nmrl(pkt).values()) == len(pkt)
    _, hdr, _ = unpack_nmrl(pkt)
    assert hdr.prompt == "sunrise -> aurora"


def test_decode_nmrl_streaming_vs_slowmo_and_grade(tmp_path):
    if not (LIGHTVAE_CACHE_DIR / "lighttaew2_1_v2.safetensors").is_file():
        pytest.skip("lighttaew2_1_v2.safetensors not cached")
    z = np.zeros((1, 16, 4, 16, 16), dtype=np.float32)
    pkt = pack_nmrl(z, rgb_size=(128, 128), n_rgb_frames=13, fps_num=16, quality=3, prompt="smoke")
    p = tmp_path / "smoke.nmrl"
    p.write_bytes(pkt)

    rgb, _, m = decode_nmrl(p, streaming=True)
    assert rgb.shape == (13, 128, 128, 3)
    assert m["frames_out"] == 13 and m["decode_fps"] > 0

    rgb_2x, _, _ = decode_nmrl(p, slowmo_2x=True, contrast=1.2, warmth=0.2, streaming=False)
    assert rgb_2x.shape[0] > rgb.shape[0]


def test_stream_frames_per_chunk_lock_interleaving_and_split_modes(tmp_path, monkeypatch):
    import json
    import threading
    from nmr_live import player as player_mod
    from nmr_live.player import _RuntimeState, _stream_frames_sse

    rng = np.random.default_rng(777)
    z_a = rng.normal(0.5, 0.3, size=(1, 16, 4, 16, 16)).astype(np.float32)
    z_b = rng.normal(-0.5, 0.3, size=(1, 16, 4, 16, 16)).astype(np.float32)
    z_ref = rng.normal(0.1, 0.2, size=(1, 16, 4, 16, 16)).astype(np.float32)

    pkt_a = pack_nmrl(z_a, rgb_size=(128, 128), n_rgb_frames=13, fps_num=16, quality=3, prompt="stream a")
    pkt_b = pack_nmrl(z_b, rgb_size=(128, 128), n_rgb_frames=13, fps_num=16, quality=3, prompt="stream b")
    (tmp_path / "a.nmrl").write_bytes(pkt_a)
    (tmp_path / "b.nmrl").write_bytes(pkt_b)
    np.savez_compressed(tmp_path / "a.ref.npz", latents=z_ref.astype(np.float16))

    dec_map = {
        "lighttae": _CausalFakeDecoder(tag=1),
        "taehv": _CausalFakeDecoder(tag=2),
        "lightvae": _CausalFakeDecoder(tag=3),
    }
    monkeypatch.setattr(player_mod, "create_mlx_decoder", lambda name, dtype="float16": dec_map[name])
    st = _RuntimeState(tmp_path, default_decoder="lighttae")

    st.mlx_lock = _TrackingLock()

    class _BufWriter:
        def __init__(self, *, lock_to_check=None, barrier=None) -> None:
            self.chunks: list[bytes] = []
            self.lock_to_check = lock_to_check
            self.barrier = barrier
            self.lock_was_free_during_write = True
            self._write_idx = 0

        def write(self, b: bytes) -> int:
            if self.lock_to_check is not None and self.lock_to_check.is_held_by_current_thread():
                self.lock_was_free_during_write = False
            self.chunks.append(b)
            self._write_idx += 1
            if self.barrier is not None and self._write_idx in (1, 2):
                self.barrier.wait(timeout=5.0)
            return len(b)

        def flush(self) -> None:
            return

        def parsed_events(self) -> list[dict]:
            raw = b"".join(self.chunks).decode("utf-8")
            out = []
            for block in raw.strip().split("\n\n"):
                lines = block.splitlines()
                if len(lines) >= 2 and lines[0] == "event: chunk":
                    out.append(json.loads(lines[1][len("data: ") :]))
            return out

    # Sequential baselines
    w_seq_a = _BufWriter()
    _stream_frames_sse(
        st, w_seq_a, name="a.nmrl", data=pkt_a, has_ref=True, dec_req="lighttae",
        compare_mode="taehv", enhance_req="off", slowmo=False, contrast=1.0, warmth=0.0, split=False,
    )
    w_seq_b = _BufWriter()
    _stream_frames_sse(
        st, w_seq_b, name="b.nmrl", data=pkt_b, has_ref=False, dec_req="lighttae",
        compare_mode="taehv", enhance_req="off", slowmo=False, contrast=1.0, warmth=0.0, split=False,
    )

    # Concurrent interleaved execution on the same shared decoder
    barrier = threading.Barrier(2)
    w_conc_a = _BufWriter(lock_to_check=st.mlx_lock, barrier=barrier)
    w_conc_b = _BufWriter(lock_to_check=st.mlx_lock, barrier=barrier)
    errors: list[BaseException] = []

    def _run(writer, name, pkt, has_ref):
        try:
            _stream_frames_sse(
                st, writer, name=name, data=pkt, has_ref=has_ref, dec_req="lighttae",
                compare_mode="taehv", enhance_req="off", slowmo=False, contrast=1.0, warmth=0.0, split=False,
            )
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_run, args=(w_conc_a, "a.nmrl", pkt_a, True))
    t2 = threading.Thread(target=_run, args=(w_conc_b, "b.nmrl", pkt_b, False))
    t1.start()
    t2.start()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)
    assert not errors
    assert w_conc_a.lock_was_free_during_write is True
    assert w_conc_b.lock_was_free_during_write is True
    assert [e["frames"] for e in w_conc_a.parsed_events()] == [e["frames"] for e in w_seq_a.parsed_events()]
    assert [e["frames"] for e in w_conc_b.parsed_events()] == [e["frames"] for e in w_seq_b.parsed_events()]

    # Split mode with compare_mode="ref" shares active_dec with isolated main/ref causal states
    w_ref_split = _BufWriter(lock_to_check=st.mlx_lock)
    _stream_frames_sse(
        st, w_ref_split, name="a.nmrl", data=pkt_a, has_ref=True, dec_req="lighttae",
        compare_mode="ref", enhance_req="off", slowmo=False, contrast=1.0, warmth=0.0, split=True,
    )
    ev_ref = w_ref_split.parsed_events()
    assert w_ref_split.lock_was_free_during_write is True
    assert len(ev_ref) == 4
    assert [e["frames"] for e in ev_ref] == [e["frames"] for e in w_seq_a.parsed_events()]
    assert all("ref_frames" in e and len(e["ref_frames"]) == 1 for e in ev_ref)

    # Split mode with alternate decoder ("taehv")
    w_alt_split = _BufWriter(lock_to_check=st.mlx_lock)
    _stream_frames_sse(
        st, w_alt_split, name="a.nmrl", data=pkt_a, has_ref=True, dec_req="lighttae",
        compare_mode="taehv", enhance_req="off", slowmo=False, contrast=1.0, warmth=0.0, split=True,
    )
    ev_alt = w_alt_split.parsed_events()
    assert w_alt_split.lock_was_free_during_write is True
    assert len(ev_alt) == 4
    assert [e["frames"] for e in ev_alt] == [e["frames"] for e in w_seq_a.parsed_events()]
    assert all("ref_frames" in e and e["ref_frames"] != e["frames"] for e in ev_alt)


def test_stream_frames_early_exit_on_client_disconnect(tmp_path, monkeypatch):
    from nmr_live import player as player_mod
    from nmr_live.player import _RuntimeState, _stream_frames_sse

    rng = np.random.default_rng(888)
    z = rng.normal(0.0, 0.5, size=(1, 16, 5, 16, 16)).astype(np.float32)
    pkt = pack_nmrl(z, rgb_size=(128, 128), n_rgb_frames=17, fps_num=16, quality=3, prompt="disconnect")
    (tmp_path / "disc.nmrl").write_bytes(pkt)

    fake_dec = _CausalFakeDecoder(tag=1)
    monkeypatch.setattr(player_mod, "create_mlx_decoder", lambda name, dtype="float16": fake_dec)
    st = _RuntimeState(tmp_path, default_decoder="lighttae")

    for exc_cls in (BrokenPipeError, ConnectionResetError):
        fake_dec.decode_calls = 0

        class _FailingWriter:
            def __init__(self) -> None:
                self.writes = 0

            def write(self, b: bytes) -> int:
                self.writes += 1
                if self.writes == 2:
                    raise exc_cls("client disconnected")
                return len(b)

            def flush(self) -> None:
                return

        _stream_frames_sse(
            st,
            _FailingWriter(),
            name="disc.nmrl",
            data=pkt,
            has_ref=False,
            dec_req="lighttae",
            compare_mode="taehv",
            enhance_req="off",
            slowmo=False,
            contrast=1.0,
            warmth=0.0,
            split=False,
        )
        assert fake_dec.decode_calls == 2
        assert st.mlx_lock.acquire(blocking=False)
        st.mlx_lock.release()


def test_encode_frame_bytes_webp_size_and_jpeg_fallback(monkeypatch):
    import cv2
    from nmr_live import player as player_mod
    from nmr_live.player import _encode_frame_bytes, _encode_jpeg_b64

    # Construct a realistic 1664x960 HD frame with smooth gradients and detail
    yy, xx = np.mgrid[0:960, 0:1664].astype(np.float32)
    r = (128.0 + 70.0 * np.sin(xx / 45.0) * np.cos(yy / 38.0) + 18.0 * np.sin((xx + yy) / 17.0)).clip(0, 255)
    g = (120.0 + 65.0 * np.cos(xx / 52.0 + 0.5) * np.sin(yy / 41.0) + 15.0 * np.cos((xx - yy) / 21.0)).clip(0, 255)
    b = (135.0 + 60.0 * np.sin((xx - 0.5 * yy) / 48.0)).clip(0, 255)
    hd_rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)

    webp_bytes, mime = _encode_frame_bytes(hd_rgb, fmt="webp", quality=82)
    assert mime == "image/webp"
    assert webp_bytes[:4] == b"RIFF" and webp_bytes[8:12] == b"WEBP"
    decoded = cv2.imdecode(np.frombuffer(webp_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None and decoded.shape == (960, 1664, 3)

    b64_jpeg_bytes = len(_encode_jpeg_b64(hd_rgb, quality=92).encode("ascii"))
    assert len(webp_bytes) <= b64_jpeg_bytes * 0.25, (
        f"Expected WebP q=82 ({len(webp_bytes)} B) to be >=75% smaller than Base64 JPEG q=92 ({b64_jpeg_bytes} B)"
    )

    # Simulate WebP encoder failure -> automatic fallback to JPEG
    orig_imencode = cv2.imencode

    def _fail_webp(ext, img, params=None):
        if ext == ".webp":
            return False, None
        return orig_imencode(ext, img, params)

    monkeypatch.setattr(player_mod.cv2, "imencode", _fail_webp)
    fb_bytes, fb_mime = _encode_frame_bytes(hd_rgb[:64, :64], fmt="webp", quality=82)
    assert fb_mime == "image/jpeg"
    assert fb_bytes[:2] == b"\xff\xd8"


def test_binary_stream_packet_framing_and_progressive_split_compare(tmp_path, monkeypatch):
    import cv2
    from nmr_live import player as player_mod
    from nmr_live.player import _RuntimeState, _stream_frames_bin

    rng = np.random.default_rng(31415)
    z = rng.normal(0.3, 0.3, size=(1, 16, 5, 16, 16)).astype(np.float32)
    z_ref = rng.normal(-0.2, 0.3, size=(1, 16, 5, 16, 16)).astype(np.float32)
    pkt = pack_nmrl(z, rgb_size=(128, 128), n_rgb_frames=17, fps_num=16, quality=3, prompt="bin-split")
    (tmp_path / "clip.nmrl").write_bytes(pkt)
    np.savez_compressed(tmp_path / "clip.ref.npz", latents=z_ref.astype(np.float16))

    dec_map = {
        "lighttae": _CausalFakeDecoder(tag=1),
        "taehv": _CausalFakeDecoder(tag=2),
        "lightvae": _CausalFakeDecoder(tag=3),
    }
    monkeypatch.setattr(player_mod, "create_mlx_decoder", lambda name, dtype="float16": dec_map[name])
    st = _RuntimeState(tmp_path, default_decoder="lighttae")

    class _ProgressiveCaptureWriter:
        def __init__(self, on_first_write=None) -> None:
            self.chunks: list[bytes] = []
            self.on_first_write = on_first_write

        def write(self, b: bytes) -> int:
            if not self.chunks and self.on_first_write is not None:
                self.on_first_write()
            self.chunks.append(b)
            return len(b)

        def flush(self) -> None:
            return

    # 1. Split ref mode: chunk 0 must emit after ONLY 2 decode calls (1 primary + 1 ref), never pre-decoding all 5 ref chunks
    dec_map["lighttae"].decode_calls = 0
    calls_at_chunk0: dict[str, int] = {}
    w_ref = _ProgressiveCaptureWriter(
        on_first_write=lambda: calls_at_chunk0.update({"lighttae": dec_map["lighttae"].decode_calls})
    )
    _stream_frames_bin(
        st, w_ref, name="clip.nmrl", data=pkt, has_ref=True, dec_req="lighttae",
        compare_mode="ref", enhance_req="off", slowmo=False, contrast=1.0, warmth=0.0, split=True,
    )
    assert calls_at_chunk0["lighttae"] == 2, f"Expected lockstep chunk 0 decode (2 calls), got {calls_at_chunk0}"
    pkts_ref = _parse_binary_packets(b"".join(w_ref.chunks))
    assert [h["type"] for h, _, _ in pkts_ref] == ["chunk", "chunk", "chunk", "chunk", "chunk", "done"]
    for idx, (hdr, f_blobs, r_blobs) in enumerate(pkts_ref[:-1]):
        assert hdr["chunk"] == idx
        assert hdr["mime"] == "image/jpeg"
        assert hdr["decoder"] == "lighttae"
        assert hdr["enhance"] == "off"
        assert "decode_ms" in hdr
        assert len(f_blobs) == 1 and len(r_blobs) == 1
        assert f_blobs[0][:2] == b"\xff\xd8" and r_blobs[0][:2] == b"\xff\xd8"
        assert cv2.imdecode(np.frombuffer(f_blobs[0], dtype=np.uint8), cv2.IMREAD_COLOR) is not None

    # 2. Split lightvae mode: selects lightvae (not taehv) and steps in lockstep
    dec_map["lighttae"].decode_calls = 0
    dec_map["lightvae"].decode_calls = 0
    dec_map["taehv"].decode_calls = 0
    lv_at_chunk0: dict[str, int] = {}
    w_lv = _ProgressiveCaptureWriter(
        on_first_write=lambda: lv_at_chunk0.update(
            {"lighttae": dec_map["lighttae"].decode_calls, "lightvae": dec_map["lightvae"].decode_calls}
        )
    )
    _stream_frames_bin(
        st, w_lv, name="clip.nmrl", data=pkt, has_ref=True, dec_req="lighttae",
        compare_mode="lightvae", enhance_req="off", slowmo=False, contrast=1.0, warmth=0.0, split=True,
    )
    assert lv_at_chunk0 == {"lighttae": 1, "lightvae": 1}
    assert dec_map["taehv"].decode_calls == 0
    pkts_lv = _parse_binary_packets(b"".join(w_lv.chunks))
    assert len(pkts_lv) == 6
    assert all(f_blobs != r_blobs for _, f_blobs, r_blobs in pkts_lv[:-1])

    # 3. Split native mode with fast 2x enhancer
    pytest.importorskip("mlx.core")
    w_nat = _ProgressiveCaptureWriter()
    _stream_frames_bin(
        st, w_nat, name="clip.nmrl", data=pkt, has_ref=True, dec_req="lighttae",
        compare_mode="native", enhance_req="fast", slowmo=False, contrast=1.0, warmth=0.0, split=True,
    )
    pkts_nat = _parse_binary_packets(b"".join(w_nat.chunks))
    assert len(pkts_nat) == 6
    hdr0, f0, r0 = pkts_nat[0]
    assert hdr0["enhance"] == "fast"
    img_enh = cv2.imdecode(np.frombuffer(f0[0], dtype=np.uint8), cv2.IMREAD_COLOR)
    img_nat = cv2.imdecode(np.frombuffer(r0[0], dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img_enh is not None and img_nat is not None
    assert img_enh.shape[0] == img_nat.shape[0] * 2 and img_enh.shape[1] == img_nat.shape[1] * 2

    # Decoder wipes must use identical enhancement and two independent histories.
    dec_map["lightvae_pro"] = _CausalFakeDecoder(tag=4)
    dec_map["lighttae"].decode_calls = 0
    wipe = _ProgressiveCaptureWriter()
    _stream_frames_bin(
        st, wipe, name="clip.nmrl", data=pkt, has_ref=True, dec_req="lightvae_pro",
        compare_mode="lighttae", enhance_req="fast", slowmo=False, contrast=1.0, warmth=0.0, split=True,
    )
    assert dec_map["lightvae_pro"].decode_calls == dec_map["lighttae"].decode_calls == 5
    for header, left, right in _parse_binary_packets(b"".join(wipe.chunks))[:-1]:
        assert header["decoder"] == "lightvae_pro"
        assert left != right
        for side in (left, right):
            image = cv2.imdecode(np.frombuffer(side[0], dtype=np.uint8), cv2.IMREAD_COLOR)
            assert image.shape == img_enh.shape

    # 4. Disconnect handling on BrokenPipeError / ConnectionResetError releases mlx_lock promptly
    for exc_cls in (BrokenPipeError, ConnectionResetError):
        dec_map["lighttae"].decode_calls = 0

        class _FailWriter:
            def __init__(self) -> None:
                self.n = 0

            def write(self, b: bytes) -> int:
                self.n += 1
                if self.n == 2:
                    raise exc_cls("aborted")
                return len(b)

            def flush(self) -> None:
                return

        _stream_frames_bin(
            st, _FailWriter(), name="clip.nmrl", data=pkt, has_ref=False, dec_req="lighttae",
            compare_mode="taehv", enhance_req="off", slowmo=False, contrast=1.0, warmth=0.0, split=False,
        )
        assert dec_map["lighttae"].decode_calls == 2
        assert st.mlx_lock.acquire(blocking=False)
        st.mlx_lock.release()


def test_iter_transformed_latent_chunks_parity_and_edge_cases(monkeypatch):
    import nmr_live.runtime as runtime_mod

    rng = np.random.default_rng(2027)
    z_multi = rng.normal(0.0, 0.9, size=(1, 16, 5, 16, 16)).astype(np.float32)

    for version in (1, 2):
        pkt = pack_nmrl(
            z_multi,
            rgb_size=(128, 128),
            n_rgb_frames=17,
            fps_num=16,
            quality=3,
            prompt=f"stream-slerp-v{version}",
            version=version,
        )
        z_rec, _, _ = unpack_nmrl(pkt)
        expected_2x = interpolate_latents_2x(z_rec)

        # Ungraded 2x slowmo must match interpolate_latents_2x with 0.0 max abs diff
        streamed = list(iter_transformed_latent_chunks(pkt, slowmo_2x=True))
        assert [t for t, _ in streamed] == list(range(expected_2x.shape[2]))
        assert all(c.shape == (1, 16, 16, 16) and c.dtype == np.float32 for _, c in streamed)
        stacked = np.stack([c for _, c in streamed], axis=2)
        assert float(np.max(np.abs(stacked - expected_2x))) == 0.0

        # Active grading (1x and 2x) must preserve clip-wide stats with 0.0 max abs diff
        for slowmo in (False, True):
            base = expected_2x if slowmo else z_rec
            expected_graded = apply_latent_grade(base, contrast=1.25, warmth=0.3)
            graded_chunks = list(
                iter_transformed_latent_chunks(pkt, slowmo_2x=slowmo, contrast=1.25, warmth=0.3)
            )
            assert [t for t, _ in graded_chunks] == list(range(expected_graded.shape[2]))
            assert all(c.shape == (1, 16, 16, 16) for _, c in graded_chunks)
            stacked_g = np.stack([c for _, c in graded_chunks], axis=2)
            assert float(np.max(np.abs(stacked_g - expected_graded))) == 0.0

    # Real demo clip parity check (0.0 max abs diff for both default MC-SLERP and SLERP ablation)
    from nmr_live.codec import unpack_nmrl_with_motion
    from nmr_live.runtime import interpolate_latents

    demo_raw = (Path(__file__).resolve().parents[1] / "assets" / "demos" / "alpine_lake.nmrl").read_bytes()
    demo_z, _, _, demo_motions = unpack_nmrl_with_motion(demo_raw)
    demo_expected_mc = interpolate_latents_2x(demo_z, mode="mc-slerp", motions=demo_motions)
    demo_streamed_mc = np.stack([c for _, c in iter_transformed_latent_chunks(demo_raw, slowmo_2x=True)], axis=2)
    assert demo_streamed_mc.shape == demo_expected_mc.shape
    assert float(np.max(np.abs(demo_streamed_mc - demo_expected_mc))) == 0.0

    demo_expected_slerp = interpolate_latents_2x(demo_z, mode="slerp")
    demo_streamed_slerp = np.stack(
        [c for _, c in iter_transformed_latent_chunks(demo_raw, slowmo_2x=True, interp_mode="slerp")], axis=2
    )
    assert demo_streamed_slerp.shape == demo_expected_slerp.shape
    assert float(np.max(np.abs(demo_streamed_slerp - demo_expected_slerp))) == 0.0

    demo_expected_4x = interpolate_latents(demo_z, factor=4, mode="mc-slerp", motions=demo_motions)
    demo_streamed_4x = np.stack(
        [c for _, c in iter_transformed_latent_chunks(demo_raw, slowmo_factor=4, interp_mode="mc-slerp")], axis=2
    )
    assert demo_streamed_4x.shape == demo_expected_4x.shape
    assert float(np.max(np.abs(demo_streamed_4x - demo_expected_4x))) == 0.0

    # Single-chunk and 0-chunk streams must never call slerp_latent_pair
    slerp_calls = 0
    orig_slerp = runtime_mod.slerp_latent_pair

    def _counting_slerp(*args, **kwargs):
        nonlocal slerp_calls
        slerp_calls += 1
        return orig_slerp(*args, **kwargs)

    monkeypatch.setattr(runtime_mod, "slerp_latent_pair", _counting_slerp)

    z_single = rng.normal(0.0, 0.9, size=(1, 16, 1, 16, 16)).astype(np.float32)
    pkt_single = pack_nmrl(
        z_single, rgb_size=(128, 128), n_rgb_frames=1, fps_num=16, quality=3, prompt="single", version=2
    )
    single_rec, _, _ = unpack_nmrl(pkt_single)
    single_out = list(iter_transformed_latent_chunks(pkt_single, slowmo_2x=True))
    assert len(single_out) == 1 and single_out[0][0] == 0
    assert float(np.max(np.abs(single_out[0][1] - single_rec[:, :, 0]))) == 0.0
    assert slerp_calls == 0

    monkeypatch.setattr(runtime_mod, "iter_nmrl_chunks", lambda _data: iter(()))
    assert list(iter_transformed_latent_chunks(pkt_single, slowmo_2x=True)) == []
    assert slerp_calls == 0


def test_iter_transformed_latent_chunks_streams_chunk_0_before_chunk_1(tmp_path, monkeypatch):
    import nmr_live.player as player_mod
    import nmr_live.runtime as runtime_mod

    rng = np.random.default_rng(808)
    z = rng.normal(0.0, 0.8, size=(1, 16, 4, 16, 16)).astype(np.float32)
    pkt = pack_nmrl(z, rgb_size=(128, 128), n_rgb_frames=13, fps_num=16, quality=3, prompt="ttff", version=2)
    z_rec, _, _ = unpack_nmrl(pkt)
    expected_2x = interpolate_latents_2x(z_rec)

    orig_iter = runtime_mod.iter_nmrl_chunks
    unpacked_indices: list[int] = []

    def _tracking_iter(data: bytes):
        for t, chunk in orig_iter(data):
            unpacked_indices.append(t)
            yield t, chunk

    def _forbid_unpack(_data: bytes):
        raise AssertionError("unpack_nmrl should not be called for ungraded streaming slowmo")

    monkeypatch.setattr(runtime_mod, "iter_nmrl_chunks", _tracking_iter)
    monkeypatch.setattr(runtime_mod, "unpack_nmrl", _forbid_unpack)

    # 1. Direct helper yields chunk 0 before chunk 1 unpacks
    unpacked_indices.clear()
    it = iter_transformed_latent_chunks(pkt, slowmo_2x=True)
    idx0, c0 = next(it)
    assert idx0 == 0 and c0.shape == (1, 16, 16, 16)
    assert unpacked_indices == [0]
    idx1, c1 = next(it)
    assert idx1 == 1 and unpacked_indices == [0, 1]
    assert float(np.max(np.abs(c0 - expected_2x[:, :, 0]))) == 0.0
    assert float(np.max(np.abs(c1 - expected_2x[:, :, 1]))) == 0.0

    # 2. player._iter_latent_chunks delegates to streaming helper without unpacking chunk 1
    unpacked_indices.clear()
    pit = player_mod._iter_latent_chunks(pkt, slowmo=True)
    p_idx0, p_c0 = next(pit)
    assert p_idx0 == 0 and unpacked_indices == [0]
    assert float(np.max(np.abs(p_c0 - expected_2x[:, :, 0]))) == 0.0

    # 3. iter_decoded_rgb_chunks yields chunk 0 before chunk 1 unpacks and matches reference
    unpacked_indices.clear()
    dec_stream = _CausalFakeDecoder(tag=3)
    rgb_it = iter_decoded_rgb_chunks(pkt, decoder=dec_stream, slowmo_2x=True, enhance="none")
    r_idx0, r_frames0, _ = next(rgb_it)
    assert r_idx0 == 0 and unpacked_indices == [0]
    rest = list(rgb_it)
    all_rgb_stream = np.concatenate([r_frames0] + [f for _, f, _ in rest], axis=0)
    assert [r_idx0] + [t for t, _, _ in rest] == list(range(expected_2x.shape[2]))

    dec_ref = _CausalFakeDecoder(tag=3)
    ref_rgb = np.concatenate(
        [dec_ref.decode_chunk(expected_2x[:, :, t]) for t in range(expected_2x.shape[2])],
        axis=0,
    )
    assert np.array_equal(all_rgb_stream, ref_rgb)

    # 4. decode_nmrl(streaming=True, slowmo_2x=True) streams without unpack_nmrl and keeps 2x length
    unpacked_indices.clear()
    clip_path = tmp_path / "slowmo_stream.nmrl"
    clip_path.write_bytes(pkt)
    dec_nmrl = _CausalFakeDecoder(tag=3)
    rgb_out, _, metrics = decode_nmrl(
        clip_path, slowmo_2x=True, streaming=True, decoder=dec_nmrl, enhance="none"
    )
    assert unpacked_indices == [0, 1, 2, 3]
    assert np.array_equal(rgb_out, ref_rgb)
    assert metrics["frames_out"] == expected_2x.shape[2]
    assert metrics["ttff_ms"] > 0.0


def test_open_nmrl_chunks_from_file_chunk0_only_and_parity(tmp_path, monkeypatch):
    from nmr_live.codec import iter_nmrl_chunks_from_file, open_nmrl_chunks_from_file

    rng = np.random.default_rng(202660)
    z = rng.normal(0.0, 0.85, size=(1, 16, 5, 16, 16)).astype(np.float32)

    orig_open = Path.open
    read_bytes_log: list[int] = []

    for version in (1, 2):
        pkt = pack_nmrl(
            z,
            rgb_size=(128, 128),
            n_rgb_frames=17,
            fps_num=16,
            quality=3,
            prompt=f"file-chunks-v{version}",
            version=version,
        )
        p = tmp_path / f"stream_v{version}.nmrl"
        p.write_bytes(pkt)
        hdr_ref = unpack_nmrl_header(pkt)
        expected_chunks = list(iter_nmrl_chunks(pkt))

        # Full parity with in-memory iter_nmrl_chunks
        disk_chunks = list(iter_nmrl_chunks_from_file(p))
        assert [t for t, _ in disk_chunks] == [t for t, _ in expected_chunks]
        for (_, d_c), (_, e_c) in zip(disk_chunks, expected_chunks):
            assert float(np.max(np.abs(d_c - e_c))) == 0.0

        # Reading only chunk 0 reads strictly header + chunk 0 bytes (never chunks 1..n_chunks-1)
        read_bytes_log.clear()
        monkeypatch.setattr(Path, "open", lambda self, mode="r", *a, **kw: _CountingReader(orig_open(self, mode, *a, **kw), read_bytes_log) if self == p and "b" in mode else orig_open(self, mode, *a, **kw))
        try:
            with open_nmrl_chunks_from_file(p, max_chunks=1) as (hdr_disk, it):
                chunk0 = list(it)
        finally:
            monkeypatch.setattr(Path, "open", orig_open)

        assert hdr_disk.n_chunks == hdr_ref.n_chunks
        assert len(chunk0) == 1 and chunk0[0][0] == 0
        assert float(np.max(np.abs(chunk0[0][1] - expected_chunks[0][1]))) == 0.0
        total_read = sum(read_bytes_log)
        assert total_read == hdr_ref.payload_offset + hdr_ref.chunk_lengths[0]
        assert total_read < len(pkt)

    # Real demo clip parity for chunk 0
    demo_path = Path(__file__).resolve().parents[1] / "assets" / "demos" / "alpine_lake.nmrl"
    if demo_path.is_file():
        demo_bytes = demo_path.read_bytes()
        demo_hdr = unpack_nmrl_header(demo_bytes)
        demo_c0_mem = next(iter_nmrl_chunks(demo_bytes))
        read_bytes_log.clear()
        monkeypatch.setattr(Path, "open", lambda self, mode="r", *a, **kw: _CountingReader(orig_open(self, mode, *a, **kw), read_bytes_log) if self == demo_path and "b" in mode else orig_open(self, mode, *a, **kw))
        try:
            with open_nmrl_chunks_from_file(demo_path) as (hdr_d, it_d):
                demo_c0_disk = next(it_d)
        finally:
            monkeypatch.setattr(Path, "open", orig_open)
        assert demo_c0_disk[0] == 0
        assert float(np.max(np.abs(demo_c0_disk[1] - demo_c0_mem[1]))) == 0.0
        assert sum(read_bytes_log) == demo_hdr.payload_offset + demo_hdr.chunk_lengths[0]


def test_iter_transformed_latent_chunks_array_lazy_and_parity(monkeypatch):
    import nmr_live.runtime as runtime_mod

    rng = np.random.default_rng(202662)
    z_f16_5d = rng.normal(0.0, 0.85, size=(1, 16, 5, 16, 16)).astype(np.float16)
    z_f16_4d = z_f16_5d[0]
    z_f32_5d = z_f16_5d.astype(np.float32)

    for arr_in in (z_f16_5d, z_f16_4d):
        # Ungraded 1x and 2x parity (0.0 max abs diff)
        out_1x = list(iter_transformed_latent_chunks(arr_in, slowmo_2x=False))
        assert [t for t, _ in out_1x] == list(range(5))
        assert all(c.shape == (1, 16, 16, 16) and c.dtype == np.float32 for _, c in out_1x)
        assert float(np.max(np.abs(np.stack([c for _, c in out_1x], axis=2) - z_f32_5d))) == 0.0

        expected_2x = interpolate_latents_2x(z_f32_5d)
        out_2x = list(iter_transformed_latent_chunks(arr_in, slowmo_2x=True))
        assert [t for t, _ in out_2x] == list(range(expected_2x.shape[2]))
        assert all(c.shape == (1, 16, 16, 16) and c.dtype == np.float32 for _, c in out_2x)
        assert float(np.max(np.abs(np.stack([c for _, c in out_2x], axis=2) - expected_2x))) == 0.0

        # Graded 1x and 2x parity (0.0 max abs diff)
        for slowmo in (False, True):
            base = expected_2x if slowmo else z_f32_5d
            expected_g = apply_latent_grade(base, contrast=1.3, warmth=-0.25)
            out_g = list(iter_transformed_latent_chunks(arr_in, slowmo_2x=slowmo, contrast=1.3, warmth=-0.25))
            assert [t for t, _ in out_g] == list(range(expected_g.shape[2]))
            assert float(np.max(np.abs(np.stack([c for _, c in out_g], axis=2) - expected_g))) == 0.0

    # Lazy check: chunk 0 yields before slerp_latent_pair is called and full-clip interpolate_latents_2x is forbidden
    slerp_calls = 0
    orig_slerp = runtime_mod.slerp_latent_pair

    def _counting_slerp(*args, **kwargs):
        nonlocal slerp_calls
        slerp_calls += 1
        return orig_slerp(*args, **kwargs)

    def _forbid_interp(*args, **kwargs):
        raise AssertionError("interpolate_latents_2x must not be called for ungraded lazy array streaming")

    monkeypatch.setattr(runtime_mod, "slerp_latent_pair", _counting_slerp)
    monkeypatch.setattr(runtime_mod, "interpolate_latents_2x", _forbid_interp)

    it = iter_transformed_latent_chunks(z_f16_5d, slowmo_2x=True)
    idx0, c0 = next(it)
    assert idx0 == 0 and slerp_calls == 0
    assert float(np.max(np.abs(c0 - z_f32_5d[:, :, 0]))) == 0.0
    idx1, c1 = next(it)
    assert idx1 == 1 and slerp_calls == 1
    assert float(np.max(np.abs(c1 - interpolate_latents_2x(z_f32_5d[:, :, :2])[:, :, 1]))) == 0.0

    # Single-chunk and 0-chunk arrays never invoke slerp_latent_pair
    slerp_calls = 0
    single_out = list(iter_transformed_latent_chunks(z_f16_5d[:, :, :1], slowmo_2x=True))
    assert len(single_out) == 1 and slerp_calls == 0
    empty_out = list(iter_transformed_latent_chunks(z_f16_5d[:, :, :0], slowmo_2x=True))
    assert empty_out == [] and slerp_calls == 0


def test_ref_split_lazy_streaming_parity_and_cleanup(tmp_path, monkeypatch):
    from nmr_live import player as player_mod
    from nmr_live import runtime as runtime_mod
    from nmr_live.player import _RuntimeState, _iter_decoded_stream_chunks

    rng = np.random.default_rng(202663)
    z_main = rng.normal(0.0, 0.8, size=(1, 16, 4, 16, 16)).astype(np.float32)
    z_ref = (z_main + rng.normal(0.0, 0.2, size=z_main.shape)).astype(np.float16)

    pkt = pack_nmrl(z_main, rgb_size=(128, 128), n_rgb_frames=13, fps_num=16, quality=3, prompt="ref-lazy", version=2)
    clip = tmp_path / "ref_lazy.nmrl"
    clip.write_bytes(pkt)
    ref_path = clip.with_suffix(".ref.npz")
    np.savez_compressed(ref_path, latents=z_ref)

    monkeypatch.setattr(player_mod, "create_mlx_decoder", lambda name, dtype="float16": _CausalFakeDecoder(tag=7))
    st = _RuntimeState(tmp_path)

    # Track NpzFile handle close, float16 retention, and lazy SLERP execution
    orig_np_load = player_mod.np.load
    orig_slerp = runtime_mod.slerp_latent_pair
    slerp_calls = 0
    lock_free_during_slerp: list[bool] = []
    loaded_handles: list[Any] = []

    class _TrackedNpz:
        def __init__(self, inner):
            self._inner = inner
            self.closed = False
            self.returned_dtypes: list[np.dtype] = []

        def __getitem__(self, key):
            val = self._inner[key]
            self.returned_dtypes.append(val.dtype)
            return val

        def close(self):
            self.closed = True
            return self._inner.close()

    def _tracked_load(*args, **kwargs):
        h = _TrackedNpz(orig_np_load(*args, **kwargs))
        loaded_handles.append(h)
        return h

    def _counting_slerp(*args, **kwargs):
        nonlocal slerp_calls
        slerp_calls += 1
        acquired = st.mlx_lock.acquire(blocking=False)
        if acquired:
            st.mlx_lock.release()
        lock_free_during_slerp.append(acquired)
        return orig_slerp(*args, **kwargs)

    monkeypatch.setattr(player_mod.np, "load", _tracked_load)
    monkeypatch.setattr(runtime_mod, "slerp_latent_pair", _counting_slerp)

    # 1. Ungraded 2x slowmo ref_split emits chunk 0 before any SLERP, keeps float16, and closes NpzFile on early close
    gen = _iter_decoded_stream_chunks(
        st,
        name="ref_lazy.nmrl",
        data=pkt,
        has_ref=True,
        dec_req="lighttae",
        compare_mode="ref",
        enhance_req="off",
        slowmo=True,
        contrast=1.0,
        warmth=0.0,
        split=True,
    )
    t0, _, _, _, rgb0, ref0 = next(gen)
    assert t0 == 0 and rgb0.shape[0] == 1 and ref0 is not None and ref0.shape[0] == 1
    assert slerp_calls == 0
    assert loaded_handles[-1].returned_dtypes == [np.dtype(np.float16)]
    assert loaded_handles[-1].closed is False

    # Advancing to chunk 1 triggers pairwise SLERP outside mlx_lock
    t1, _, _, _, _, ref1 = next(gen)
    assert t1 == 1 and ref1 is not None and slerp_calls > 0
    assert all(lock_free_during_slerp)

    # Early disconnect closes NpzFile cleanly
    gen.close()
    assert loaded_handles[-1].closed is True

    # 2. Parity for ungraded & graded, 1x & 2x modes against eager reference decoding
    for slowmo in (False, True):
        for contrast, warmth in ((1.0, 0.0), (1.25, 0.3)):
            ref_eager = z_ref.astype(np.float32)
            if slowmo:
                ref_eager = interpolate_latents_2x(ref_eager)
            ref_eager = apply_latent_grade(ref_eager, contrast=contrast, warmth=warmth)
            ref_dec_expected = _CausalFakeDecoder(tag=7)
            expected_refs = [ref_dec_expected.decode_chunk(ref_eager[0, :, i]) for i in range(ref_eager.shape[2])]

            streamed = list(
                _iter_decoded_stream_chunks(
                    st,
                    name="ref_lazy.nmrl",
                    data=pkt,
                    has_ref=True,
                    dec_req="lighttae",
                    compare_mode="ref",
                    enhance_req="off",
                    slowmo=slowmo,
                    contrast=contrast,
                    warmth=warmth,
                    split=True,
                )
            )
            assert loaded_handles[-1].closed is True
            assert len(streamed) == len(expected_refs)
            for (_, _, _, _, _, got_ref), exp_ref in zip(streamed, expected_refs):
                assert got_ref is not None
                assert np.array_equal(got_ref, exp_ref)

    # 3. Shorter .ref.npz (2 chunks vs 4 primary chunks) stops cleanly without error
    np.savez_compressed(ref_path, latents=z_ref[:, :, :2])
    short_out = list(
        _iter_decoded_stream_chunks(
            st,
            name="ref_lazy.nmrl",
            data=pkt,
            has_ref=True,
            dec_req="lighttae",
            compare_mode="ref",
            enhance_req="off",
            slowmo=False,
            contrast=1.0,
            warmth=0.0,
            split=True,
        )
    )
    assert loaded_handles[-1].closed is True
    assert len(short_out) == 4
    assert short_out[0][5] is not None and short_out[1][5] is not None
    assert short_out[2][5] is None and short_out[3][5] is None


def test_live_start_releases_mlx_lock_between_blocks_for_concurrent_playback_and_thumbnails(tmp_path, monkeypatch):
    import sys
    import threading
    from nmr_live import player as player_mod
    from nmr_live.player import _RuntimeState, _stream_frames_bin

    rng = np.random.default_rng(9001)
    z_clip = rng.normal(0.0, 0.4, size=(1, 16, 3, 16, 16)).astype(np.float32)
    clip_pkt = pack_nmrl(z_clip, rgb_size=(128, 128), n_rgb_frames=9, fps_num=16, quality=3, prompt="saved-clip")
    (tmp_path / "saved.nmrl").write_bytes(clip_pkt)

    block_latents = [
        rng.normal(0.1 * i, 0.35, size=(1, 16, 2, 16, 16)).astype(np.float32) for i in range(6)
    ]
    block0_done = threading.Event()

    def _on_after_block(idx: int) -> None:
        if idx == 0:
            block0_done.set()

    fake_mod = _make_fake_causal_streamer_module(
        block_latents=block_latents,
        step_delay_s=0.025,
        on_after_block=_on_after_block,
    )
    monkeypatch.setitem(sys.modules, "nmr_live.causal_wan_mlx", fake_mod)

    dec = _CausalFakeDecoder(tag=2)
    monkeypatch.setattr(player_mod, "create_mlx_decoder", lambda name, dtype="float16": dec)

    # Verify _encode_frame_bytes is never called while mlx_lock is held during live broadcast
    orig_encode = player_mod._encode_frame_bytes
    encode_lock_states: list[bool] = []
    st = _RuntimeState(tmp_path, default_decoder="lighttae", live_block_yield_s=0.005)

    def _checked_encode(*args, **kwargs):
        encode_lock_states.append(st.mlx_lock.locked())
        return orig_encode(*args, **kwargs)

    monkeypatch.setattr(player_mod, "_encode_frame_bytes", _checked_encode)

    res = st.start_live(
        prompt="concurrent lock test",
        width=128,
        height=128,
        quality=3,
        max_blocks=6,
        enhance="off",
    )
    assert res["status"] == "running"
    assert block0_done.wait(timeout=5.0)

    # Issue concurrent thumbnail and binary clip playback requests while live broadcast is active
    thumb_jpg = st.get_thumbnail_jpeg("saved.nmrl")
    assert thumb_jpg[:2] == b"\xff\xd8"
    thumb_completed_while_live = st.live_state["active"]

    w_bin = _MemWriter()
    _stream_frames_bin(
        st,
        w_bin,
        name="saved.nmrl",
        data=clip_pkt,
        has_ref=False,
        dec_req="lighttae",
        compare_mode="taehv",
        enhance_req="off",
        slowmo=False,
        contrast=1.0,
        warmth=0.0,
        split=False,
    )
    playback_completed_while_live = st.live_state["active"]
    pkts = _parse_binary_packets(bytes(w_bin.buf))
    assert [h["type"] for h, _, _ in pkts] == ["chunk", "chunk", "chunk", "done"]

    assert thumb_completed_while_live, "Thumbnail request blocked until live broadcast finished"
    assert playback_completed_while_live, "Clip playback blocked until live broadcast finished"

    # Wait for live broadcast to finish cleanly
    with st.live_cond:
        st.live_cond.wait_for(lambda: not st.live_state["active"], timeout=10.0)
    assert st.live_state["status"] == "done"
    assert st.live_state["blocks_done"] == 6
    assert encode_lock_states and not any(encode_lock_states), "JPEG encoding ran while mlx_lock was held"


def test_live_decoder_state_isolation_matches_single_lock_bit_for_bit(tmp_path, monkeypatch):
    import sys
    import threading
    import time
    from nmr_live import player as player_mod
    from nmr_live.player import _RuntimeState, _stream_live_events

    rng = np.random.default_rng(202604)
    block_latents = [
        rng.normal(0.15 * i - 0.3, 0.4, size=(1, 16, 2, 16, 16)).astype(np.float32) for i in range(6)
    ]

    def _run_broadcast(*, interfere: bool) -> tuple[list[list[bytes]], int]:
        fake_mod = _make_fake_causal_streamer_module(
            block_latents=block_latents,
            step_delay_s=0.01 if interfere else 0.0,
        )
        monkeypatch.setitem(sys.modules, "nmr_live.causal_wan_mlx", fake_mod)
        dec = _CausalFakeDecoder(tag=3)
        monkeypatch.setattr(player_mod, "create_mlx_decoder", lambda name, dtype="float16": dec)

        run_dir = tmp_path / ("interfere" if interfere else "baseline")
        run_dir.mkdir(exist_ok=True)
        st = _RuntimeState(run_dir, default_decoder="lighttae", live_block_yield_s=0.004 if interfere else 0.0)

        w = _MemWriter()
        res = st.start_live(
            prompt="decoder isolation",
            width=128,
            height=128,
            quality=3,
            max_blocks=6,
            enhance="off",
        )
        assert res["status"] == "running"

        sub_thread = threading.Thread(
            target=_stream_live_events,
            args=(st, w),
            kwargs={"cursor": 0, "binary": True},
            daemon=True,
        )
        sub_thread.start()

        resets = 0
        stop_interferer = threading.Event()
        if interfere:
            noise_chunk = rng.normal(3.0, 2.0, size=(16, 16, 16)).astype(np.float32)

            def _interferer() -> None:
                nonlocal resets
                while not stop_interferer.is_set():
                    with st.mlx_lock:
                        dec.reset_state()
                        dec.decode_chunk(noise_chunk)
                        resets += 1
                    time.sleep(0.002)

            it = threading.Thread(target=_interferer, daemon=True)
            it.start()

        sub_thread.join(timeout=10.0)
        stop_interferer.set()
        if interfere:
            it.join(timeout=5.0)
        with st.live_cond:
            st.live_cond.wait_for(lambda: not st.live_state["active"], timeout=10.0)

        pkts = _parse_binary_packets(bytes(w.buf))
        blk_frames = [frames for hdr, frames, _ in pkts if hdr["type"] == "block"]
        assert len(blk_frames) == 6
        return blk_frames, resets

    baseline_frames, _ = _run_broadcast(interfere=False)
    interfered_frames, reset_count = _run_broadcast(interfere=True)

    assert reset_count >= 1, "Interferer thread did not acquire mlx_lock during live broadcast"
    assert interfered_frames == baseline_frames, "Concurrent decoder reset corrupted live VAE output"


def test_live_ring_buffer_bounded_80_blocks_eviction_reconnect_and_post_done_cleanup(tmp_path, monkeypatch):
    import sys
    import threading
    from nmr_live import player as player_mod
    from nmr_live.player import _RuntimeState, _live_event_payload_bytes, _stream_live_events

    rng = np.random.default_rng(8080)
    # Reuse 4 distinct latent blocks across 80 iterations to keep test fast while producing real JPEGs
    base_blocks = [
        rng.normal(0.1 * i, 0.5, size=(1, 16, 2, 16, 16)).astype(np.float32) for i in range(4)
    ]

    # 1. 80-block simulation with strict block & byte caps and no subscribers
    fake_mod_80 = _make_fake_causal_streamer_module(block_latents=base_blocks, step_delay_s=0.0)
    monkeypatch.setitem(sys.modules, "nmr_live.causal_wan_mlx", fake_mod_80)
    monkeypatch.setattr(player_mod, "create_mlx_decoder", lambda name, dtype="float16": _CausalFakeDecoder(tag=1))

    max_blocks_cap = 4
    max_bytes_cap = 2048
    dir_80 = tmp_path / "run80"
    dir_80.mkdir()
    st80 = _RuntimeState(
        dir_80,
        default_decoder="lighttae",
        live_event_max_blocks=max_blocks_cap,
        live_event_max_bytes=max_bytes_cap,
        live_block_yield_s=0.0,
    )

    peak_bytes = 0
    peak_block_events = 0
    orig_append = st80._append_live_event_locked

    def _tracking_append(ev):
        nonlocal peak_bytes, peak_block_events
        orig_append(ev)
        cur_bytes = sum(_live_event_payload_bytes(e) for e in st80.live_state["events"])
        cur_blocks = sum(1 for e in st80.live_state["events"] if e.get("type", "block") == "block")
        peak_bytes = max(peak_bytes, cur_bytes)
        peak_block_events = max(peak_block_events, cur_blocks)

    monkeypatch.setattr(st80, "_append_live_event_locked", _tracking_append)

    res = st80.start_live(
        prompt="80 block ring test",
        width=128,
        height=128,
        quality=3,
        max_blocks=80,
        enhance="off",
    )
    assert res["status"] == "running"
    with st80.live_cond:
        assert st80.live_cond.wait_for(lambda: not st80.live_state["active"], timeout=30.0)

    assert st80.live_state["status"] == "done"
    assert st80.live_state["blocks_done"] == 80
    assert peak_bytes <= max_bytes_cap, f"Peak retained frame_bytes {peak_bytes} exceeded cap {max_bytes_cap}"
    assert peak_block_events <= max_blocks_cap, f"Peak buffered blocks {peak_block_events} exceeded cap {max_blocks_cap}"

    # Post-completion cleanup: 0 retained frame_bytes, only terminal done metadata remains
    retained_after_done = sum(_live_event_payload_bytes(e) for e in st80.live_state["events"])
    assert retained_after_done == 0
    assert len(st80.live_state["events"]) == 1
    assert st80.live_state["events"][0]["type"] == "done"
    assert st80.live_state["events"][0]["name"] == res["out_name"]

    # Late-arriving client still receives terminal done event metadata
    w_late = _MemWriter()
    _stream_live_events(st80, w_late, cursor=0, binary=True)
    late_pkts = _parse_binary_packets(bytes(w_late.buf))
    assert len(late_pkts) == 1
    assert late_pkts[0][0]["type"] == "done"
    assert late_pkts[0][0]["name"] == res["out_name"]

    # 2. Reconnect with ?since=0 into a bounded ring window and subscriber-aware eviction
    five_published = threading.Event()
    resume_after_connect = threading.Event()

    def _on_before_blk(idx: int) -> None:
        if idx == 5:
            five_published.set()
            assert resume_after_connect.wait(timeout=10.0)

    fake_mod_reconn = _make_fake_causal_streamer_module(
        block_latents=base_blocks,
        step_delay_s=0.0,
        on_before_block=_on_before_blk,
    )
    monkeypatch.setitem(sys.modules, "nmr_live.causal_wan_mlx", fake_mod_reconn)

    dir_reconn = tmp_path / "reconn"
    dir_reconn.mkdir()
    st_r = _RuntimeState(
        dir_reconn,
        default_decoder="lighttae",
        live_event_max_blocks=3,
        live_event_max_bytes=256 * 1024,
        live_block_yield_s=0.0,
    )
    res_r = st_r.start_live(
        prompt="reconnect ring test",
        width=128,
        height=128,
        quality=3,
        max_blocks=10,
        enhance="off",
    )
    assert res_r["status"] == "running"
    assert five_published.wait(timeout=10.0)

    # Wait until block 4 (5th block) is published into live_state["events"]
    with st_r.live_cond:
        assert st_r.live_cond.wait_for(lambda: st_r.live_state["blocks_done"] >= 5, timeout=5.0)
        assert st_r._live_base_cursor == 2
        assert [e["block_idx"] for e in st_r.live_state["events"]] == [2, 3, 4]

    # Connect subscriber requesting since=0; it should replay [2, 3, 4] and then stream [5..9, done]
    w_reconn = _MemWriter()
    sub_t = threading.Thread(
        target=_stream_live_events,
        args=(st_r, w_reconn),
        kwargs={"cursor": 0, "binary": True},
        daemon=True,
    )
    sub_t.start()
    # Wait for subscriber to register and consume the buffered window (evicting blocks 2, 3, 4)
    with st_r.live_cond:
        assert st_r.live_cond.wait_for(
            lambda: len(st_r._live_subscribers) == 1 and len(st_r.live_state["events"]) == 0,
            timeout=5.0,
        )
        assert st_r._live_event_bytes == 0

    resume_after_connect.set()
    sub_t.join(timeout=10.0)
    with st_r.live_cond:
        assert st_r.live_cond.wait_for(lambda: not st_r.live_state["active"], timeout=10.0)

    reconn_pkts = _parse_binary_packets(bytes(w_reconn.buf))
    got_block_indices = [hdr["block_idx"] for hdr, _, _ in reconn_pkts if hdr["type"] == "block"]
    assert got_block_indices == [2, 3, 4, 5, 6, 7, 8, 9]
    assert reconn_pkts[-1][0]["type"] == "done"

    # After active subscriber disconnects and done is emitted, 0 frame_bytes remain
    with st_r.live_cond:
        assert len(st_r._live_subscribers) == 0
        assert sum(_live_event_payload_bytes(e) for e in st_r.live_state["events"]) == 0
        assert len(st_r.live_state["events"]) == 1
        assert st_r.live_state["events"][0]["type"] == "done"


def test_morph_fps_validation_and_streaming_response_headers(tmp_path, monkeypatch, player_http_server):
    import json
    import urllib.error
    import urllib.request
    import nmr_live.player as player_mod
    from nmr_live.codec import pack_nmrl

    rng = np.random.default_rng(42)
    lat = rng.standard_normal((1, 16, 2, 8, 8)).astype(np.float32)
    clip_bytes = pack_nmrl(lat, rgb_size=(64, 64), n_rgb_frames=5, quality=3, prompt="clip")
    (tmp_path / "a.nmrl").write_bytes(clip_bytes)
    (tmp_path / "b.nmrl").write_bytes(clip_bytes)

    class _DummyDecoder:
        def reset_state(self):
            pass

        def decode_chunk(self, z_chunk):
            return np.full((1, 64, 64, 3), 90, dtype=np.uint8)

    recorded_morph_fps: list[float | None] = []

    def _fake_morph(paths, *, out_path, transition_chunks, quality, fps):
        recorded_morph_fps.append(fps)
        out_path.write_bytes(clip_bytes)
        return lat, clip_bytes, {"fps": fps, "transition_chunks": transition_chunks}

    monkeypatch.setattr(player_mod, "create_mlx_decoder", lambda *a, **kw: _DummyDecoder())
    monkeypatch.setattr(player_mod, "create_mlx_enhancer", lambda *a, **kw: None)
    monkeypatch.setattr(player_mod, "morph_nmrl_streams", _fake_morph)

    with player_http_server(tmp_path, default_decoder="lighttae") as srv:
        port = srv.port

        def _post_json(path: str, payload_obj: dict):
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}{path}",
                data=json.dumps(payload_obj).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(req) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                return e.code, json.loads(e.read().decode("utf-8"))

        def _get_raw(path: str):
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}") as resp:
                return resp.status, dict(resp.headers.items()), resp.read()

        # 1. /api/stream/morph fps validation: reject bool, <= 0, non-finite, and non-numeric values
        for bad_fps in (True, False, 0, -16, -0.5, "nan", "inf", "-inf", "fast"):
            status, payload = _post_json(
                "/api/stream/morph",
                {"inputs": ["a.nmrl", "b.nmrl"], "fps": bad_fps},
            )
            assert status == 400, f"Expected 400 for fps={bad_fps!r}, got {status}: {payload}"
            assert payload == {"error": "Invalid numeric field: fps"}

        # Reject bool in integer body fields as well
        status, payload = _post_json("/api/live/start", {"prompt": "ok", "width": True})
        assert status == 400
        assert payload == {"error": "Invalid integer field: width"}

        # Accept valid positive fps values (float and numeric string)
        status, payload = _post_json(
            "/api/stream/morph",
            {"inputs": ["a.nmrl", "b.nmrl"], "fps": 24.5, "out_name": "morph_ok.nmrl"},
        )
        assert status == 200
        assert payload["name"] == "morph_ok.nmrl"
        assert payload["fps"] == 24.5
        assert recorded_morph_fps == [24.5]

        # 2. SSE and binary streaming response header consistency across all 4 routes
        status, hdrs, body = _get_raw("/api/stream/frames?name=a.nmrl")
        assert status == 200
        assert hdrs.get("Content-Type") == "text/event-stream"
        assert hdrs.get("Cache-Control") == "no-cache"
        sse_text = body.decode("utf-8")
        assert "event: chunk\n" in sse_text
        assert sse_text.endswith("event: done\ndata: {}\n\n")

        status, hdrs, body = _get_raw("/api/stream/frames/bin?name=a.nmrl")
        assert status == 200
        assert hdrs.get("Content-Type") == "application/octet-stream"
        assert hdrs.get("Cache-Control") == "no-cache"
        assert hdrs.get("Connection") == "close"
        bin_pkts = _parse_binary_packets(body)
        assert [h["type"] for h, _, _ in bin_pkts] == ["chunk", "chunk", "done"]

        status, hdrs, body = _get_raw("/api/live/stream")
        assert status == 200
        assert hdrs.get("Content-Type") == "text/event-stream"
        assert hdrs.get("Cache-Control") == "no-cache"
        assert body == b"event: done\ndata: {}\n\n"

        status, hdrs, body = _get_raw("/api/live/stream/bin")
        assert status == 200
        assert hdrs.get("Content-Type") == "application/octet-stream"
        assert hdrs.get("Cache-Control") == "no-cache"
        assert hdrs.get("Connection") == "close"
        live_bin_pkts = _parse_binary_packets(body)
        assert [h["type"] for h, _, _ in live_bin_pkts] == ["done"]


def test_live_event_packet_header_filtering_bin_and_nmrl():
    import json
    import struct
    import nmr_live._player_streaming as streaming_mod
    import nmr_live.player as player_mod

    assert player_mod._live_event_to_bin_packet is streaming_mod._live_event_to_bin_packet
    assert player_mod._live_event_to_nmrl_packet is streaming_mod._live_event_to_nmrl_packet

    def _unpack_one(pkt: bytes) -> tuple[dict[str, Any], bytes]:
        (hdr_len,) = struct.unpack(">I", pkt[:4])
        return json.loads(pkt[4 : 4 + hdr_len].decode("utf-8")), pkt[4 + hdr_len :]

    # 1. Binary block event: excludes internal blobs, applies default image/webp mime when omitted
    bin_block_ev = {
        "block_idx": 0,
        "prompt": "ocean",
        "frame_bytes": [b"imgA", b"imgBB"],
        "frames": ["legacy_b64"],
        "nmrl_chunks": [b"chk1"],
        "nmrl_init_bytes": b"init",
    }
    hdr, payload = _unpack_one(player_mod._live_event_to_bin_packet(bin_block_ev))
    assert hdr == {
        "block_idx": 0,
        "prompt": "ocean",
        "type": "block",
        "mime": "image/webp",
        "frame_sizes": [4, 5],
    }
    assert payload == b"imgAimgBB"

    # Explicit mime is preserved on binary block events
    bin_jpeg_ev = {**bin_block_ev, "type": "block", "mime": "image/jpeg"}
    hdr_jpeg, payload_jpeg = _unpack_one(player_mod._live_event_to_bin_packet(bin_jpeg_ev))
    assert hdr_jpeg["mime"] == "image/jpeg"
    assert hdr_jpeg["frame_sizes"] == [4, 5]
    assert payload_jpeg == b"imgAimgBB"

    # Non-block binary event: excludes internal blobs, does not inject default mime or frame_sizes
    done_ev = {
        "type": "done",
        "name": "live_ocean_1234.nmrl",
        "frame_bytes": [b"ignored"],
        "frames": ["ignored"],
        "nmrl_chunks": [b"ignored"],
        "nmrl_init_bytes": b"ignored",
    }
    hdr_done, payload_done = _unpack_one(player_mod._live_event_to_bin_packet(done_ev))
    assert hdr_done == {"type": "done", "name": "live_ocean_1234.nmrl"}
    assert "mime" not in hdr_done
    assert "frame_sizes" not in hdr_done
    assert payload_done == b""

    # 2. .nmrl block event: excludes mime and internal blobs, emits chunk_sizes + nmrl_chunks payload
    nmrl_block_ev = {
        "block_idx": 1,
        "prompt": "aurora",
        "mime": "image/jpeg",
        "frame_bytes": [b"imgA"],
        "frames": ["legacy_b64"],
        "nmrl_chunks": [b"c0", b"chunk1"],
        "nmrl_init_bytes": b"init",
    }
    hdr_nmrl, payload_nmrl = _unpack_one(player_mod._live_event_to_nmrl_packet(nmrl_block_ev))
    assert hdr_nmrl == {
        "block_idx": 1,
        "prompt": "aurora",
        "type": "block",
        "chunk_sizes": [2, 6],
    }
    assert "mime" not in hdr_nmrl
    assert payload_nmrl == b"c0chunk1"

    # Non-block .nmrl event: excludes mime and internal blobs, no payload
    err_ev = {
        "type": "error",
        "error": "boom",
        "mime": "image/webp",
        "frame_bytes": [b"ignored"],
        "frames": ["ignored"],
        "nmrl_chunks": [b"ignored"],
        "nmrl_init_bytes": b"ignored",
    }
    hdr_err, payload_err = _unpack_one(player_mod._live_event_to_nmrl_packet(err_ev))
    assert hdr_err == {"type": "error", "error": "boom"}
    assert "mime" not in hdr_err
    assert "chunk_sizes" not in hdr_err
    assert payload_err == b""
