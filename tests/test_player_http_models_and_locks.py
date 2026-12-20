"""Player HTTP model serving, singleflight download, and MLX lock release tests."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from conftest import _CausalFakeDecoder, _FakeEnhancer, _MemWriter, _TrackingLock, _parse_binary_packets
from nmr_live.codec import pack_nmrl


def test_http_models_lighttae_fp16_manifest_etag_304_and_no_mlx_lock(tmp_path, monkeypatch, player_http_server):
    import json
    import struct
    from safetensors.numpy import save_file as save_safetensors_np
    import nmr_live.player as player_mod
    from nmr_live.decoders_mlx import LIGHTTAEW2_1_V2_SHA256

    rng = np.random.default_rng(202614)
    w_dec1 = rng.normal(0.0, 0.2, size=(64, 16, 3, 3)).astype(np.float32)
    b_dec1 = rng.normal(0.0, 0.1, size=(64,)).astype(np.float32)
    w_tgrow7 = rng.normal(0.0, 0.2, size=(512, 256, 1, 1)).astype(np.float32)
    w_enc0 = rng.normal(0.0, 0.2, size=(32, 3, 3, 3)).astype(np.float32)

    synth_ckpt = tmp_path / "lighttaew2_1_v2.safetensors"
    save_safetensors_np(
        {
            "encoder.0.weight": w_enc0,
            "decoder.1.weight": w_dec1,
            "decoder.1.bias": b_dec1,
            "decoder.7.conv.weight": w_tgrow7,
        },
        str(synth_ckpt),
    )

    ensure_calls = 0
    missing_mode = False

    def _fake_ensure():
        nonlocal ensure_calls
        ensure_calls += 1
        if missing_mode:
            raise FileNotFoundError("LightVAE files not found")
        return synth_ckpt, synth_ckpt

    monkeypatch.setattr(player_mod, "ensure_lightvae_files", _fake_ensure)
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

        # 1. GET /api/models/lighttae works while mlx_lock is held (no MLX GPU lock)
        with state.mlx_lock:
            st, hdrs, body = _req("GET", "/api/models/lighttae", {"Accept-Encoding": "gzip"})
        assert st == 200
        assert hdrs.get("content-type") == "application/octet-stream"
        assert hdrs.get("cache-control") == "public, max-age=31536000, immutable"
        assert "content-encoding" not in hdrs
        expected_etag = f'"{LIGHTTAEW2_1_V2_SHA256[:32]}"'
        assert hdrs.get("etag") == expected_etag
        assert ensure_calls == 1

        # Verify manifest header and FP16 OHWI decoder-only tensor payload
        hdr_len = struct.unpack(">I", body[:4])[0]
        manifest = json.loads(body[4 : 4 + hdr_len].decode("utf-8"))
        tensor_buf = body[4 + hdr_len :]
        assert manifest["format"] == "nmr-lighttae-v2-fp16"
        assert manifest["layout"] == "OHWI"
        assert manifest["dtype"] == "float16"
        assert manifest["sha256"] == LIGHTTAEW2_1_V2_SHA256
        assert len(tensor_buf) == manifest["total_tensor_bytes"]

        by_name = {t["name"]: t for t in manifest["tensors"]}
        assert "encoder.0.weight" not in by_name
        assert set(by_name.keys()) == {"decoder.1.weight", "decoder.1.bias", "decoder.7.conv.weight"}

        t_dec1 = by_name["decoder.1.weight"]
        assert t_dec1["shape"] == [64, 3, 3, 16]
        got_dec1 = np.frombuffer(
            tensor_buf[t_dec1["offset"] : t_dec1["offset"] + t_dec1["nbytes"]], dtype="<f2"
        ).reshape(64, 3, 3, 16)
        assert np.array_equal(got_dec1, np.ascontiguousarray(w_dec1.transpose(0, 2, 3, 1), dtype="<f2"))

        t_tgrow = by_name["decoder.7.conv.weight"]
        assert t_tgrow["shape"] == [256, 1, 1, 256]
        got_tgrow = np.frombuffer(
            tensor_buf[t_tgrow["offset"] : t_tgrow["offset"] + t_tgrow["nbytes"]], dtype="<f2"
        ).reshape(256, 1, 1, 256)
        assert np.array_equal(
            got_tgrow, np.ascontiguousarray(w_tgrow7[-256:].transpose(0, 2, 3, 1), dtype="<f2")
        )

        # 2. Second GET hits _RuntimeState cache without calling ensure_lightvae_files again
        st2, _, body2 = _req("GET", "/api/models/lighttae")
        assert st2 == 200 and body2 == body and ensure_calls == 1

        # 3. HEAD returns 200 with headers and empty body
        st_h, hdrs_h, body_h = _req("HEAD", "/api/models/lighttae")
        assert st_h == 200
        assert body_h == b""
        assert hdrs_h.get("content-length") == str(len(body))
        assert hdrs_h.get("etag") == expected_etag
        assert hdrs_h.get("cache-control") == "public, max-age=31536000, immutable"

        # 4. If-None-Match -> 304 Not Modified
        st_304, hdrs_304, body_304 = _req("GET", "/api/models/lighttae", {"If-None-Match": expected_etag})
        assert st_304 == 304
        assert body_304 == b""
        assert hdrs_304.get("etag") == expected_etag
        assert hdrs_304.get("cache-control") == "public, max-age=31536000, immutable"

        # 5. Missing weights on cache miss -> 404 JSON error
        state.lighttae_weights_cache = None
        missing_mode = True
        st_404, hdrs_404, body_404 = _req("GET", "/api/models/lighttae")
        assert st_404 == 404
        assert "application/json" in hdrs_404.get("content-type", "")
        assert "error" in json.loads(body_404.decode("utf-8"))


def test_benchmarks_release_mlx_lock_for_concurrent_playback_and_thumbnails(tmp_path, monkeypatch):
    import threading
    import time
    from nmr_live import benchmarks as benchmarks_mod
    from nmr_live import player as player_mod
    from nmr_live.player import _RuntimeState, _stream_frames_bin

    rng = np.random.default_rng(4242)
    z1 = rng.normal(0.0, 0.5, size=(1, 16, 4, 16, 16)).astype(np.float32)
    z2 = rng.normal(0.1, 0.5, size=(1, 16, 4, 16, 16)).astype(np.float32)
    pkt1 = pack_nmrl(z1, rgb_size=(128, 128), n_rgb_frames=13, fps_num=16, quality=5, prompt="clip1")
    pkt2 = pack_nmrl(z2, rgb_size=(128, 128), n_rgb_frames=13, fps_num=16, quality=5, prompt="clip2")
    (tmp_path / "clip1.nmrl").write_bytes(pkt1)
    (tmp_path / "clip2.nmrl").write_bytes(pkt2)

    class _SlowCausalDecoder(_CausalFakeDecoder):
        def decode_chunk(self, z_chunk: np.ndarray) -> np.ndarray:
            time.sleep(0.008)
            return super().decode_chunk(z_chunk)

    dec = _SlowCausalDecoder(tag=5)
    enh = _FakeEnhancer()
    monkeypatch.setattr(player_mod, "create_mlx_decoder", lambda name, dtype="float16": dec)
    monkeypatch.setattr(player_mod, "create_mlx_enhancer", lambda mode: enh)

    st = _RuntimeState(tmp_path, default_decoder="lighttae")
    tracking_lock = _TrackingLock()
    st.mlx_lock = tracking_lock  # type: ignore[assignment]

    pack_held_by_bench: list[bool] = []
    ffmpeg_held_by_bench: list[bool] = []
    pack_lock_states: list[bool] = []
    ffmpeg_lock_states: list[bool] = []
    bench_in_cpu_phase = threading.Event()
    orig_pack = benchmarks_mod.pack_nmrl

    def _checked_pack(*args, **kwargs):
        pack_held_by_bench.append(tracking_lock.is_held_by_current_thread())
        pack_lock_states.append(st.mlx_lock.locked())
        bench_in_cpu_phase.set()
        time.sleep(0.02)
        return orig_pack(*args, **kwargs)

    def _fake_ffmpeg(rgb_u8, *, fps, codec, crf, extra_args=None):
        ffmpeg_held_by_bench.append(tracking_lock.is_held_by_current_thread())
        ffmpeg_lock_states.append(st.mlx_lock.locked())
        bench_in_cpu_phase.set()
        time.sleep(0.02)
        return {
            "codec": codec,
            "crf": int(crf),
            "bytes": 1234,
            "kbps": 50.0,
            "encode_ms": 20.0,
            "decode_ms": 5.0,
            "psnr_db": 35.0,
        }

    monkeypatch.setattr(benchmarks_mod, "pack_nmrl", _checked_pack)
    monkeypatch.setattr(benchmarks_mod, "_encode_decode_ffmpeg", _fake_ffmpeg)

    # First verify uncontested run sees st.mlx_lock.locked() == False for every pack_nmrl & _encode_decode_ffmpeg call
    st.get_benchmarks(refresh=True)
    assert pack_lock_states and not any(pack_lock_states), "pack_nmrl ran while mlx_lock was locked"
    assert ffmpeg_lock_states and not any(ffmpeg_lock_states), "_encode_decode_ffmpeg ran while mlx_lock was locked"

    pack_held_by_bench.clear()
    ffmpeg_held_by_bench.clear()
    bench_in_cpu_phase.clear()

    bench_result: dict[str, object] = {}
    bench_err: list[BaseException] = []

    def _run_bench() -> None:
        try:
            bench_result["data"] = st.get_benchmarks(refresh=True)
        except BaseException as exc:
            bench_err.append(exc)

    t_bench = threading.Thread(target=_run_bench, daemon=True)
    t_bench.start()
    assert bench_in_cpu_phase.wait(timeout=5.0), "Benchmark did not reach CPU pack/ffmpeg phase"

    # Concurrent thumbnail & binary playback must complete while get_benchmarks is still running
    thumb_jpg = st.get_thumbnail_jpeg("clip1.nmrl")
    assert thumb_jpg[:2] == b"\xff\xd8"
    thumb_done_while_bench_active = t_bench.is_alive()

    w_bin = _MemWriter()
    _stream_frames_bin(
        st,
        w_bin,
        name="clip2.nmrl",
        data=pkt2,
        has_ref=False,
        dec_req="lighttae",
        compare_mode="taehv",
        enhance_req="off",
        slowmo=False,
        contrast=1.0,
        warmth=0.0,
        split=False,
    )
    playback_done_while_bench_active = t_bench.is_alive()
    pkts = _parse_binary_packets(bytes(w_bin.buf))
    assert [h["type"] for h, _, _ in pkts] == ["chunk", "chunk", "chunk", "chunk", "done"]

    t_bench.join(timeout=15.0)
    assert not t_bench.is_alive()
    assert not bench_err, f"Benchmark thread failed: {bench_err}"
    assert thumb_done_while_bench_active, "get_thumbnail_jpeg blocked until get_benchmarks finished"
    assert playback_done_while_bench_active, "_stream_frames_bin blocked until get_benchmarks finished"
    assert pack_held_by_bench and not any(pack_held_by_bench), "pack_nmrl held mlx_lock on benchmark thread"
    assert ffmpeg_held_by_bench and not any(ffmpeg_held_by_bench), "_encode_decode_ffmpeg held mlx_lock on benchmark thread"

    # Also verify incremental missing-clip path releases mlx_lock
    z3 = rng.normal(-0.2, 0.5, size=(1, 16, 4, 16, 16)).astype(np.float32)
    pkt3 = pack_nmrl(z3, rgb_size=(128, 128), n_rgb_frames=13, fps_num=16, quality=5, prompt="clip3")
    (tmp_path / "clip3.nmrl").write_bytes(pkt3)
    bench_in_cpu_phase.clear()
    pack_held_by_bench.clear()
    ffmpeg_held_by_bench.clear()

    inc_err: list[BaseException] = []
    inc_res: dict[str, object] = {}

    def _run_inc() -> None:
        try:
            inc_res["data"] = st.get_benchmarks(refresh=False)
        except BaseException as exc:
            inc_err.append(exc)

    t_inc = threading.Thread(target=_run_inc, daemon=True)
    t_inc.start()
    assert bench_in_cpu_phase.wait(timeout=5.0)
    thumb3 = st.get_thumbnail_jpeg("clip3.nmrl")
    assert thumb3[:2] == b"\xff\xd8"
    inc_thumb_while_active = t_inc.is_alive()
    t_inc.join(timeout=15.0)
    assert not inc_err
    assert inc_thumb_while_active, "Thumbnail blocked during incremental missing-clip benchmark"
    assert pack_held_by_bench and not any(pack_held_by_bench)
    assert ffmpeg_held_by_bench and not any(ffmpeg_held_by_bench)
    assert len(inc_res["data"]["clips"]) == 3  # type: ignore[index]


def test_benchmarks_causal_decoder_state_isolation_matches_baseline(tmp_path, monkeypatch):
    import threading
    import time
    from nmr_live import benchmarks as benchmarks_mod
    from nmr_live import player as player_mod
    from nmr_live.player import _RuntimeState

    rng = np.random.default_rng(202605)
    z = rng.normal(0.0, 0.55, size=(1, 16, 5, 16, 16)).astype(np.float32)
    pkt = pack_nmrl(z, rgb_size=(128, 128), n_rgb_frames=5, fps_num=16, quality=5, prompt="causal-bench")

    class _YieldingCausalDecoder(_CausalFakeDecoder):
        def __init__(self, tag: int = 0, delay_s: float = 0.0) -> None:
            self.delay_s = delay_s
            super().__init__(tag=tag)

        def decode_chunk(self, z_chunk: np.ndarray) -> np.ndarray:
            if self.delay_s > 0:
                time.sleep(self.delay_s)
            return super().decode_chunk(z_chunk)

    monkeypatch.setattr(benchmarks_mod, "_encode_decode_ffmpeg", lambda *a, **kw: None)

    def _run_bench(*, interfere: bool) -> tuple[dict[str, object], int]:
        run_dir = tmp_path / ("interfere" if interfere else "baseline")
        run_dir.mkdir(exist_ok=True)
        (run_dir / "causal.nmrl").write_bytes(pkt)

        dec = _YieldingCausalDecoder(tag=4, delay_s=0.004 if interfere else 0.0)
        enh = _FakeEnhancer()
        monkeypatch.setattr(player_mod, "create_mlx_decoder", lambda name, dtype="float16": dec)
        monkeypatch.setattr(player_mod, "create_mlx_enhancer", lambda mode: enh)

        st = _RuntimeState(run_dir, default_decoder="lighttae")
        resets = 0
        stop_ev = threading.Event()
        it: threading.Thread | None = None
        if interfere:
            noise = rng.normal(4.0, 2.5, size=(16, 16, 16)).astype(np.float32)

            def _interferer() -> None:
                nonlocal resets
                while not stop_ev.is_set():
                    with st.mlx_lock:
                        dec.reset_state()
                        dec.decode_chunk(noise)
                        resets += 1
                    time.sleep(0.001)

            it = threading.Thread(target=_interferer, daemon=True)
            it.start()

        try:
            payload = st.get_benchmarks(refresh=True)
        finally:
            stop_ev.set()
            if it is not None:
                it.join(timeout=5.0)
        return payload, resets

    baseline, _ = _run_bench(interfere=False)
    interfered, reset_count = _run_bench(interfere=True)

    assert reset_count >= 1, "Interferer thread did not interleave with get_benchmarks"
    b_clip = baseline["clips"][0]  # type: ignore[index]
    i_clip = interfered["clips"][0]  # type: ignore[index]
    assert b_clip["frames"] == i_clip["frames"]
    assert set(b_clip["nmr2_tiers"].keys()) == {"Q1", "Q3", "Q5"}
    for tk in ("Q1", "Q3", "Q5"):
        assert i_clip["nmr2_tiers"][tk]["psnr_vs_native_db"] == b_clip["nmr2_tiers"][tk]["psnr_vs_native_db"]
        assert i_clip["nmr2_tiers"][tk]["bytes"] == b_clip["nmr2_tiers"][tk]["bytes"]
        assert (
            i_clip["nmr2_tiers"][tk]["weighted_latent_psnr_db"]
            == b_clip["nmr2_tiers"][tk]["weighted_latent_psnr_db"]
        )


def test_post_generate_releases_mlx_lock_before_pack_and_savez(tmp_path, monkeypatch, player_http_server):
    import json
    import time
    import urllib.request
    from nmr_live import player as player_mod
    from nmr_live import runtime as runtime_mod

    class _DummyDecoder:
        def reset_state(self) -> None:
            pass

        def decode_chunk(self, z_chunk: np.ndarray) -> np.ndarray:
            return np.full((1, 16, 16, 3), 100, dtype=np.uint8)

    monkeypatch.setattr(player_mod, "create_mlx_decoder", lambda *a, **kw: _DummyDecoder())

    captured_states: list[player_mod._RuntimeState] = []
    orig_state_cls = player_mod._RuntimeState

    class _CapturingState(orig_state_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            captured_states.append(self)

    monkeypatch.setattr(player_mod, "_RuntimeState", _CapturingState)

    gen_lock_states: list[bool] = []
    pack_lock_states: list[bool] = []
    savez_lock_states: list[bool] = []

    rng = np.random.default_rng(777)
    fake_latents = rng.normal(0.0, 0.4, size=(1, 16, 2, 16, 16)).astype(np.float32)

    def _fake_generate_latents(prompt, *, height, width, num_frames, seed, steps, progress_cb=None):
        assert captured_states
        gen_lock_states.append(captured_states[0].mlx_lock.locked())
        return {
            "latents": fake_latents,
            "rgb_size": (width, height),
            "n_rgb_frames": num_frames,
            "fps_num": 16,
            "backend": "fake-mlx",
            "steps": steps,
            "text_enc_s": 0.01,
            "dit_load_s": 0.01,
            "denoise_s": 0.02,
            "total_gen_s": 0.04,
            "peak_mem_gb": 1.0,
            "prompt_cached": False,
        }

    orig_pack = runtime_mod.pack_nmrl
    orig_savez = runtime_mod.np.savez_compressed

    def _checked_pack(*args, **kwargs):
        assert captured_states
        pack_lock_states.append(captured_states[0].mlx_lock.locked())
        return orig_pack(*args, **kwargs)

    def _checked_savez(*args, **kwargs):
        assert captured_states
        savez_lock_states.append(captured_states[0].mlx_lock.locked())
        return orig_savez(*args, **kwargs)

    monkeypatch.setattr(runtime_mod, "generate_latents_local_mlx", _fake_generate_latents)
    monkeypatch.setattr(runtime_mod, "pack_nmrl", _checked_pack)
    monkeypatch.setattr(runtime_mod.np, "savez_compressed", _checked_savez)

    with player_http_server(tmp_path, default_decoder="lighttae") as srv:
        port = srv.port
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/generate",
            data=json.dumps({"prompt": "sunset ocean waves", "frames": 5, "quality": 3}).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
            start_payload = json.loads(resp.read().decode("utf-8"))
        job_id = start_payload["job"]

        deadline = time.monotonic() + 10.0
        job_status: dict[str, object] = {}
        while time.monotonic() < deadline:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/generate/status?job={job_id}") as resp:
                job_status = json.loads(resp.read().decode("utf-8"))
            if job_status.get("status") in ("done", "error"):
                break
            time.sleep(0.02)

        assert job_status.get("status") == "done", f"Generate job did not succeed: {job_status}"
        assert gen_lock_states == [True], f"generate_latents_local_mlx must hold mlx_lock, got {gen_lock_states}"
        assert pack_lock_states == [False], f"pack_nmrl must run without mlx_lock, got {pack_lock_states}"
        assert savez_lock_states == [False], f"np.savez_compressed must run without mlx_lock, got {savez_lock_states}"
        out_name = str(job_status["name"])
        assert (tmp_path / out_name).is_file()
        assert (tmp_path / out_name).with_suffix(".ref.npz").is_file()


def test_slow_lightvae_pro_download_does_not_block_lighttae_stream_or_thumb(tmp_path, monkeypatch, player_http_server):
    import threading
    import urllib.request
    from safetensors.numpy import save_file as save_safetensors_np
    from nmr_live import decoders_mlx as decoders_mod
    from nmr_live import player as player_mod
    from nmr_live.lightvae_tlr_mlx import LightVaeProMlxDecoder

    rng = np.random.default_rng(202601)
    z = rng.normal(0.0, 0.5, size=(1, 16, 3, 16, 16)).astype(np.float32)
    pkt = pack_nmrl(z, rgb_size=(128, 128), n_rgb_frames=9, fps_num=16, quality=3, prompt="slow-pro")
    (tmp_path / "a.nmrl").write_bytes(pkt)

    # Verify LightVaeProMlxDecoder.prepare_weights runs CPU folding & phase filters without MLX.
    pro_ckpt = tmp_path / "tiny_pro.safetensors"
    save_safetensors_np(
        {
            "latents_mean": decoders_mod.WAN21_LATENTS_MEAN.astype(np.float32),
            "latents_std": decoders_mod.WAN21_LATENTS_STD.astype(np.float32),
            "conv1.weight": np.zeros((4, 4, 1, 1), dtype=np.float32),
            "decoder.conv1.down.weight": np.ones((8, 4, 3, 3), dtype=np.float32),
            "decoder.conv1.up.weight": np.ones((4, 2, 1, 1), dtype=np.float32),
            "decoder.conv1.bias": np.ones((4,), dtype=np.float32),
            "decoder.upsamples.3.resample.1.weight": np.ones((4, 4, 3, 3), dtype=np.float32),
            "decoder.upsamples.3.resample.1.bias": np.zeros((4,), dtype=np.float32),
        },
        str(pro_ckpt),
    )
    prepared_pro = LightVaeProMlxDecoder.prepare_weights(pro_ckpt, dtype="float16")
    assert "conv1.weight" not in prepared_pro.weights
    assert prepared_pro.weights["decoder.conv1.down.weight"].shape == (32, 3, 3, 4)
    assert prepared_pro.weights["decoder.conv1.down.bias"].shape == (32,)
    assert prepared_pro.weights["decoder.upsamples.3.resample.1.weight"].shape == (16, 2, 2, 4)

    dec_map = {
        "lighttae": _CausalFakeDecoder(tag=1),
        "lightvae_pro": _CausalFakeDecoder(tag=4),
    }
    download_started = threading.Event()
    release_download = threading.Event()
    prep_lock_states: list[bool] = []
    finalize_lock_states: list[bool] = []
    captured_states: list[Any] = []
    orig_state_cls = player_mod._RuntimeState

    class _CapturingState(orig_state_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            captured_states.append(self)

    def _fake_prepare(name: str = decoders_mod.DEFAULT_DECODER, dtype: str = "float16"):
        if name == "lightvae_pro":
            if captured_states:
                prep_lock_states.append(captured_states[0].mlx_lock.locked())
            download_started.set()
            assert release_download.wait(timeout=10.0), "Timed out waiting to release slow lightvae_pro download"
        return decoders_mod.PreparedMlxDecoder(name=name, dtype=dtype, payload=None)

    def _fake_finalize(prepared):
        if prepared.name == "lightvae_pro" and captured_states:
            finalize_lock_states.append(captured_states[0].mlx_lock.locked())
        return dec_map[prepared.name]

    monkeypatch.setattr(player_mod, "_RuntimeState", _CapturingState)
    monkeypatch.setattr(decoders_mod, "prepare_mlx_decoder", _fake_prepare)
    monkeypatch.setattr(decoders_mod, "finalize_mlx_decoder", _fake_finalize)

    with player_http_server(tmp_path, default_decoder="lighttae") as srv:
        port = srv.port
        pro_result: dict[str, Any] = {}
        pro_errors: list[BaseException] = []

        def _fetch_pro() -> None:
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/api/stream/frames/bin?name=a.nmrl&decoder=lightvae_pro",
                    timeout=10.0,
                ) as resp:
                    pro_result["status"] = resp.status
                    pro_result["body"] = resp.read()
            except BaseException as exc:
                pro_errors.append(exc)

        try:
            t_pro = threading.Thread(target=_fetch_pro, daemon=True)
            t_pro.start()
            assert download_started.wait(timeout=5.0), "lightvae_pro download did not start"

            # While lightvae_pro is blocked downloading, lighttae stream and thumbnail must complete immediately.
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/api/stream/frames/bin?name=a.nmrl&decoder=lighttae",
                timeout=5.0,
            ) as resp:
                assert resp.status == 200
                lt_pkts = _parse_binary_packets(resp.read())
                assert [h["type"] for h, _, _ in lt_pkts] == ["chunk", "chunk", "chunk", "done"]
                assert all(h["decoder"] == "lighttae" for h, _, _ in lt_pkts[:-1])

            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/api/stream/thumb?name=a.nmrl",
                timeout=5.0,
            ) as resp:
                assert resp.status == 200
                jpg = resp.read()
                assert jpg[:2] == b"\xff\xd8"

            assert t_pro.is_alive(), "lightvae_pro request should still be blocked in download"
            release_download.set()
            t_pro.join(timeout=10.0)
            assert not pro_errors
            assert pro_result["status"] == 200
            pro_pkts = _parse_binary_packets(pro_result["body"])
            assert [h["type"] for h, _, _ in pro_pkts] == ["chunk", "chunk", "chunk", "done"]
            assert all(h["decoder"] == "lightvae_pro" for h, _, _ in pro_pkts[:-1])
            assert prep_lock_states == [False]
            assert finalize_lock_states == [True]
        finally:
            release_download.set()


def test_slow_neural_enhancer_download_keeps_mlx_lock_free(tmp_path, monkeypatch):
    import threading
    from safetensors.numpy import save_file as save_safetensors_np
    from nmr_live import enhancer_mlx as enh_mod
    from nmr_live import player as player_mod
    from nmr_live.player import _RuntimeState

    enh_ckpt = tmp_path / "2xNomosUni_compact_multijpg.safetensors"
    save_safetensors_np(
        {
            "body.0.weight": np.zeros((4, 3, 3, 3), dtype=np.float32),
            "body.0.bias": np.zeros((4,), dtype=np.float32),
            "body.1.weight": np.full((4,), 0.25, dtype=np.float32),
            "body.2.weight": np.zeros((12, 4, 3, 3), dtype=np.float32),
            "body.2.bias": np.zeros((12,), dtype=np.float32),
        },
        str(enh_ckpt),
    )

    monkeypatch.setattr(player_mod, "create_mlx_decoder", lambda name, dtype="float16": _CausalFakeDecoder(tag=1))
    st = _RuntimeState(tmp_path, default_decoder="lighttae")

    download_started = threading.Event()
    release_download = threading.Event()
    ensure_lock_states: list[tuple[bool, bool]] = []
    load_lock_states: list[bool] = []
    finalize_lock_states: list[bool] = []
    prepared_seen: list[Any] = []
    sentinel_enhancer = object()
    orig_load_sf = enh_mod.load_safetensors_np

    def _slow_ensure_weights(cache_dir=None):
        ensure_lock_states.append((st.mlx_lock.locked(), st.cache_lock.locked()))
        download_started.set()
        assert release_download.wait(timeout=10.0)
        return enh_ckpt

    def _spy_load_sf(path: str):
        load_lock_states.append(st.mlx_lock.locked())
        return orig_load_sf(path)

    def _fake_finalize_enh(prepared):
        finalize_lock_states.append(st.mlx_lock.locked())
        prepared_seen.append(prepared)
        return sentinel_enhancer

    monkeypatch.setattr(enh_mod, "ensure_enhancer_weights", _slow_ensure_weights)
    monkeypatch.setattr(enh_mod, "load_safetensors_np", _spy_load_sf)
    monkeypatch.setattr(enh_mod, "finalize_mlx_enhancer", _fake_finalize_enh)

    result: list[tuple[str, Any]] = []
    errors: list[BaseException] = []

    def _load() -> None:
        try:
            result.append(st.get_enhancer("neural"))
        except BaseException as exc:
            errors.append(exc)

    t = threading.Thread(target=_load, daemon=True)
    t.start()
    try:
        assert download_started.wait(timeout=5.0)
        # mlx_lock must be completely free while ensure_enhancer_weights is running.
        assert st.mlx_lock.acquire(blocking=False)
        st.mlx_lock.release()
        release_download.set()
        t.join(timeout=10.0)
    finally:
        release_download.set()

    assert not errors
    assert result == [("neural", sentinel_enhancer)]
    assert ensure_lock_states == [(False, False)]
    assert load_lock_states == [False]
    assert finalize_lock_states == [True]
    assert len(prepared_seen) == 1
    assert isinstance(prepared_seen[0].payload, enh_mod.PreparedNeuralSrWeights)
    assert prepared_seen[0].payload.scale == 2
    assert prepared_seen[0].payload.last_w.shape == (12, 3, 3, 4)


def test_get_decoder_singleflight_deduplicates_concurrent_loads(tmp_path, monkeypatch):
    import threading
    from nmr_live import decoders_mlx as decoders_mod
    from nmr_live.player import _RuntimeState

    dec_lighttae = _CausalFakeDecoder(tag=1)
    dec_pro = _CausalFakeDecoder(tag=4)
    prep_calls = 0
    finalize_calls = 0
    prep_started = threading.Event()
    release_prep = threading.Event()

    def _fake_prepare(name: str = decoders_mod.DEFAULT_DECODER, dtype: str = "float16"):
        nonlocal prep_calls
        if name == "lightvae_pro":
            prep_calls += 1
            prep_started.set()
            assert release_prep.wait(timeout=10.0)
        return decoders_mod.PreparedMlxDecoder(name=name, dtype=dtype, payload=None)

    def _fake_finalize(prepared):
        nonlocal finalize_calls
        if prepared.name == "lightvae_pro":
            finalize_calls += 1
            return dec_pro
        return dec_lighttae

    monkeypatch.setattr(decoders_mod, "prepare_mlx_decoder", _fake_prepare)
    monkeypatch.setattr(decoders_mod, "finalize_mlx_decoder", _fake_finalize)

    st = _RuntimeState(tmp_path, default_decoder="lighttae")
    results: list[tuple[str, Any]] = []
    errors: list[BaseException] = []
    results_lock = threading.Lock()

    def _call() -> None:
        try:
            res = st.get_decoder("lightvae_pro")
            with results_lock:
                results.append(res)
        except BaseException as exc:
            with results_lock:
                errors.append(exc)

    t1 = threading.Thread(target=_call, daemon=True)
    t2 = threading.Thread(target=_call, daemon=True)
    t1.start()
    try:
        assert prep_started.wait(timeout=5.0)
        t2.start()
        # Wait briefly so t2 registers on the inflight event without holding mlx_lock.
        assert st.mlx_lock.acquire(blocking=False)
        st.mlx_lock.release()
        release_prep.set()
        t1.join(timeout=10.0)
        t2.join(timeout=10.0)
    finally:
        release_prep.set()

    assert not errors
    assert prep_calls == 1
    assert finalize_calls == 1
    assert len(results) == 2
    assert results[0] == ("lightvae_pro", dec_pro)
    assert results[1] == ("lightvae_pro", dec_pro)
    assert results[0][1] is results[1][1]
    assert st._decoder_inflight == {}


def test_model_load_failure_propagates_to_waiters_and_allows_retry(tmp_path, monkeypatch):
    import threading
    from nmr_live import decoders_mlx as decoders_mod
    from nmr_live import enhancer_mlx as enh_mod
    from nmr_live.player import _RuntimeState

    dec_lighttae = _CausalFakeDecoder(tag=1)
    dec_pro = _CausalFakeDecoder(tag=4)
    attempt = 0
    first_started = threading.Event()
    release_fail = threading.Event()

    def _flaky_prepare(name: str = decoders_mod.DEFAULT_DECODER, dtype: str = "float16"):
        nonlocal attempt
        if name == "lightvae_pro":
            attempt += 1
            if attempt == 1:
                first_started.set()
                assert release_fail.wait(timeout=10.0)
                raise RuntimeError("transient download failure")
        return decoders_mod.PreparedMlxDecoder(name=name, dtype=dtype, payload=None)

    def _fake_finalize(prepared):
        return dec_pro if prepared.name == "lightvae_pro" else dec_lighttae

    monkeypatch.setattr(decoders_mod, "prepare_mlx_decoder", _flaky_prepare)
    monkeypatch.setattr(decoders_mod, "finalize_mlx_decoder", _fake_finalize)

    st = _RuntimeState(tmp_path, default_decoder="lighttae")
    caught: list[BaseException] = []
    caught_lock = threading.Lock()

    def _call() -> None:
        try:
            st.get_decoder("lightvae_pro")
        except BaseException as exc:
            with caught_lock:
                caught.append(exc)

    t1 = threading.Thread(target=_call, daemon=True)
    t2 = threading.Thread(target=_call, daemon=True)
    t1.start()
    try:
        assert first_started.wait(timeout=5.0)
        t2.start()
        # Give t2 a moment to attach to the inflight entry before failing attempt 1.
        import time

        time.sleep(0.05)
        release_fail.set()
        t1.join(timeout=10.0)
        t2.join(timeout=10.0)
    finally:
        release_fail.set()

    assert len(caught) == 2
    assert all(isinstance(exc, RuntimeError) and "transient download failure" in str(exc) for exc in caught)
    assert st._decoder_inflight == {}
    assert "lightvae_pro" not in st.decoders

    # Subsequent retry must succeed and cache the decoder.
    key, loaded = st.get_decoder("lightvae_pro")
    assert key == "lightvae_pro" and loaded is dec_pro
    assert attempt == 2

    # Verify enhancer failure cleanup and retry as well.
    enh_attempts = 0
    sentinel_enh = object()

    def _flaky_enh_prep(mode=None, **kwargs):
        nonlocal enh_attempts
        enh_attempts += 1
        if enh_attempts == 1:
            raise RuntimeError("enhancer download failed")
        return enh_mod.PreparedMlxEnhancer(mode="neural", payload=None, kwargs={})

    monkeypatch.setattr(enh_mod, "prepare_mlx_enhancer", _flaky_enh_prep)
    monkeypatch.setattr(enh_mod, "finalize_mlx_enhancer", lambda _p: sentinel_enh)

    with pytest.raises(RuntimeError, match="enhancer download failed"):
        st.get_enhancer("neural")
    assert st._enhancer_inflight == {}
    assert "neural" not in st.enhancers

    assert st.get_enhancer("neural") == ("neural", sentinel_enh)
    assert enh_attempts == 2


def test_split_compare_releases_mlx_lock_between_primary_and_compare_passes(tmp_path, monkeypatch):
    import threading
    from nmr_live import player as player_mod
    from nmr_live.player import _RuntimeState, _iter_decoded_stream_chunks

    rng = np.random.default_rng(202605)
    z = rng.normal(0.2, 0.3, size=(1, 16, 3, 16, 16)).astype(np.float32)
    z_ref = rng.normal(-0.2, 0.3, size=(1, 16, 3, 16, 16)).astype(np.float32)
    pkt = pack_nmrl(z, rgb_size=(128, 128), n_rgb_frames=9, fps_num=16, quality=3, prompt="split-lock")
    (tmp_path / "split.nmrl").write_bytes(pkt)
    np.savez_compressed(tmp_path / "split.ref.npz", latents=z_ref.astype(np.float16))

    class _CountingLock:
        def __init__(self) -> None:
            self._lock = threading.Lock()
            self.enter_count = 0
            self.exit_count = 0

        def __enter__(self):
            self._lock.acquire()
            self.enter_count += 1
            return self

        def __exit__(self, exc_type, exc, tb):
            self.exit_count += 1
            self._lock.release()
            return False

    class _LockRecordingDecoder(_CausalFakeDecoder):
        def __init__(self, tag: int, lock: _CountingLock, log: list[tuple[int, int]]) -> None:
            super().__init__(tag=tag)
            self._lock = lock
            self._log = log

        def decode_chunk(self, z_chunk: np.ndarray) -> np.ndarray:
            self._log.append((self.tag, self._lock.enter_count))
            return super().decode_chunk(z_chunk)

    lock = _CountingLock()
    decode_log: list[tuple[int, int]] = []
    dec_map = {
        "lighttae": _LockRecordingDecoder(tag=1, lock=lock, log=decode_log),
        "taehv": _LockRecordingDecoder(tag=2, lock=lock, log=decode_log),
    }
    monkeypatch.setattr(player_mod, "create_mlx_decoder", lambda name, dtype="float16": dec_map[name])
    st = _RuntimeState(tmp_path, default_decoder="lighttae")
    st.mlx_lock = lock  # type: ignore[assignment]

    # 1. ref split mode: each chunk must release and re-acquire mlx_lock between primary and ref decode.
    chunks_ref = list(
        _iter_decoded_stream_chunks(
            st,
            name="split.nmrl",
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
    assert len(chunks_ref) == 3
    assert len(decode_log) == 6
    for i in range(3):
        primary_tag, primary_acq = decode_log[2 * i]
        ref_tag, ref_acq = decode_log[2 * i + 1]
        assert primary_tag == 1 and ref_tag == 1
        assert ref_acq > primary_acq, f"Chunk {i} held mlx_lock across primary and ref passes"
    assert lock.enter_count == lock.exit_count

    # 2. alt split mode: each chunk must release and re-acquire mlx_lock between primary and alt decode.
    decode_log.clear()
    chunks_alt = list(
        _iter_decoded_stream_chunks(
            st,
            name="split.nmrl",
            data=pkt,
            has_ref=True,
            dec_req="lighttae",
            compare_mode="taehv",
            enhance_req="off",
            slowmo=False,
            contrast=1.0,
            warmth=0.0,
            split=True,
        )
    )
    assert len(chunks_alt) == 3
    assert len(decode_log) == 6
    for i in range(3):
        primary_tag, primary_acq = decode_log[2 * i]
        alt_tag, alt_acq = decode_log[2 * i + 1]
        assert primary_tag == 1 and alt_tag == 2
        assert alt_acq > primary_acq, f"Chunk {i} held mlx_lock across primary and alt passes"
    assert lock.enter_count == lock.exit_count
