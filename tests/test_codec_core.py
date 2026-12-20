"""Core NMR2 codec tests: container roundtrip, live packer, midstream intra, compact P-chunk, key-P, and LDP schedule."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from conftest import (
    _CausalFakeDecoder,
    _build_klt_refresh_p_chunk,
    _make_scene_cut_latents,
)
from nmr_live.codec import (
    NMR2_FLAG_COMPACT_MOTION,
    NMR2_FLAG_MIDSTREAM_INTRA,
    NMR2_FLAG_OBMC,
    NMR2_FLAG_QUARTERPEL_MV,
    QUALITY_TIERS_V2,
    WAN21_CH_WEIGHTS,
    Nmr2LivePacker,
    Nmr2LiveUnpacker,
    audit_nmrl,
    fit_klt_transform,
    iter_nmrl_chunks,
    pack_nmrl,
    read_nmrl_header_from_file,
    unpack_nmrl,
    unpack_nmrl_header,
)


def test_nmr2_roundtrip_seek_and_wire_audit():
    rng = np.random.default_rng(123)
    base = np.zeros((1, 16, 1, 32, 48), dtype=np.float32)
    ys = np.linspace(0, math.pi, 32, dtype=np.float32)[None, None, None, :, None]
    xs = np.linspace(0, math.pi, 48, dtype=np.float32)[None, None, None, None, :]
    for c in range(16):
        base[0, c, 0] = np.sin(1.2 * xs[0, 0, 0] + 0.2 * c) * np.cos(1.1 * ys[0, 0, 0]) * (1.5 / (1.0 + 0.1 * c))
    z = np.concatenate([np.roll(base, shift=t, axis=4) for t in range(5)], axis=2)
    z += rng.normal(0.0, 0.04, size=z.shape).astype(np.float32)

    prev_len = float("inf")
    for q in reversed(sorted(QUALITY_TIERS_V2)):
        pkt = pack_nmrl(z, rgb_size=(384, 256), n_rgb_frames=17, fps_num=16, quality=q, prompt="nmr2 test", version=2)
        audit = audit_nmrl(pkt)
        assert sum(audit.values()) == len(pkt)
        assert len(pkt) < prev_len
        prev_len = len(pkt)

        hdr = unpack_nmrl_header(pkt)
        assert hdr.version == 2 and hdr.klt_u is not None
        assert hdr.prompt == "nmr2 test" and hdr.n_chunks == 5 and hdr.n_rgb_frames == 17

        z_rec, _, _ = unpack_nmrl(pkt)
        assert z_rec.shape == z.shape
        tail = list(iter_nmrl_chunks(pkt, start_chunk=2))
        assert [t for t, _ in tail] == [2, 3, 4]
        for t, chunk in tail:
            assert np.allclose(chunk[0], z_rec[0, :, t], atol=1e-5)

def test_nmr2_live_packer_matches_batch_and_finalizes_valid_nmrl():
    rng = np.random.default_rng(99)
    z = rng.normal(0.0, 0.8, size=(1, 16, 6, 32, 48)).astype(np.float32)
    means = z[0].mean(axis=(1, 2, 3)).astype(np.float32)
    ch_w = WAN21_CH_WEIGHTS.copy()
    klt_u = fit_klt_transform((z[0] - means[:, None, None, None]) * ch_w[:, None, None, None])

    pkt_batch = pack_nmrl(z, rgb_size=(384, 256), n_rgb_frames=21, fps_num=16, quality=3, prompt="live", version=2)
    packer = Nmr2LivePacker(
        rgb_size=(384, 256),
        fps_num=16,
        quality=3,
        prompt="live",
        stats=(means, ch_w, klt_u),
    )
    blobs = packer.push_block(z[:, :, :3]) + packer.push_block(z[:, :, 3:])
    assert len(blobs) == 6
    assert packer.n_rgb_frames == 21
    pkt_live = packer.finalize_nmrl()
    assert pkt_live == pkt_batch

    unpacker = Nmr2LiveUnpacker(packer.stream_init_bytes())
    streamed = np.concatenate([unpacker.decode_chunk(b) for b in blobs], axis=2)
    batch_rec, hdr, audit = unpack_nmrl(pkt_live)
    assert sum(audit.values()) == len(pkt_live)
    assert hdr.n_rgb_frames == 21
    assert np.allclose(streamed, batch_rec, atol=1e-6)

def test_nmr2_cpu_fallback_parity_with_mlx(monkeypatch):
    from nmr_live.mc_mlx import _MLX_AVAILABLE

    rng = np.random.default_rng(404)
    z = rng.normal(0.0, 0.7, size=(1, 16, 4, 24, 32)).astype(np.float32)

    pkt_cpu = pack_nmrl(z, rgb_size=(256, 192), n_rgb_frames=13, fps_num=16, quality=3, prompt="parity", version=2)
    z_cpu, _, audit_cpu = unpack_nmrl(pkt_cpu)
    assert sum(audit_cpu.values()) == len(pkt_cpu)

    if not _MLX_AVAILABLE:
        pytest.skip("MLX backend not available")

    monkeypatch.setenv("NMR_MC_BACKEND", "mlx")
    pkt_mlx = pack_nmrl(z, rgb_size=(256, 192), n_rgb_frames=13, fps_num=16, quality=3, prompt="parity", version=2)
    z_mlx, _, _ = unpack_nmrl(pkt_mlx)

    assert abs(len(pkt_cpu) - len(pkt_mlx)) <= max(32, int(0.01 * len(pkt_mlx)))
    assert np.allclose(z_cpu, z_mlx, atol=2e-2)

def test_read_nmrl_header_from_file_parity_and_corrupt_handling(tmp_path, monkeypatch):
    from nmr_live import player as player_mod
    from nmr_live.codec import _HEADER_STRUCT
    from nmr_live.player import _RuntimeState

    rng = np.random.default_rng(321)
    z = rng.normal(0.0, 0.8, size=(1, 16, 4, 16, 16)).astype(np.float32)

    for version in (1, 2):
        pkt = pack_nmrl(
            z,
            rgb_size=(128, 128),
            n_rgb_frames=13,
            fps_num=16,
            quality=3,
            prompt=f"header parity v{version}",
            metadata={"source": "unit_test", "v": version},
            version=version,
        )
        p = tmp_path / f"clip_v{version}.nmrl"
        p.write_bytes(pkt)

        hdr_mem = unpack_nmrl_header(pkt)
        hdr_disk = read_nmrl_header_from_file(p)
        assert hdr_disk.version == hdr_mem.version
        assert hdr_disk.quality == hdr_mem.quality
        assert hdr_disk.flags == hdr_mem.flags
        assert hdr_disk.channels == hdr_mem.channels
        assert hdr_disk.fps_num == hdr_mem.fps_num and hdr_disk.fps_den == hdr_mem.fps_den
        assert hdr_disk.rgb_width == hdr_mem.rgb_width and hdr_disk.rgb_height == hdr_mem.rgb_height
        assert hdr_disk.n_rgb_frames == hdr_mem.n_rgb_frames and hdr_disk.n_chunks == hdr_mem.n_chunks
        assert hdr_disk.lat_h == hdr_mem.lat_h and hdr_disk.lat_w == hdr_mem.lat_w
        assert hdr_disk.prompt == hdr_mem.prompt and hdr_disk.metadata == hdr_mem.metadata
        assert np.array_equal(hdr_disk.means, hdr_mem.means)
        assert np.array_equal(hdr_disk.scales, hdr_mem.scales)
        if version == 2:
            assert hdr_disk.klt_u is not None and hdr_mem.klt_u is not None
            assert np.array_equal(hdr_disk.klt_u, hdr_mem.klt_u)
        else:
            assert hdr_disk.klt_u is None
        assert hdr_disk.chunk_lengths == hdr_mem.chunk_lengths
        assert hdr_disk.chunk_offsets == hdr_mem.chunk_offsets
        assert hdr_disk.payload_offset == hdr_mem.payload_offset
        assert hdr_disk.total_bytes == hdr_mem.total_bytes

    # Corrupt / truncated files raise ValueError without excessive reads
    short_p = tmp_path / "short.nmrl"
    short_p.write_bytes(b"NMR2short")
    with pytest.raises(ValueError):
        read_nmrl_header_from_file(short_p)

    bad_magic_p = tmp_path / "bad_magic.nmrl"
    bad_magic_p.write_bytes(b"NOPE" + b"\x00" * 40)
    with pytest.raises(ValueError):
        read_nmrl_header_from_file(bad_magic_p)

    huge_meta_p = tmp_path / "huge_meta.nmrl"
    huge_meta_hdr = _HEADER_STRUCT.pack(b"NMR2", 2, 3, 0, 16, 16, 1, 128, 128, 13, 4, 16, 16, 4, 0xFFFFFFFF)
    huge_meta_p.write_bytes(huge_meta_hdr + b"test")
    with pytest.raises(ValueError, match="truncated"):
        read_nmrl_header_from_file(huge_meta_p)

    trunc_p = tmp_path / "truncated_payload.nmrl"
    valid_pkt = (tmp_path / "clip_v2.nmrl").read_bytes()
    trunc_p.write_bytes(valid_pkt[:-5])
    with pytest.raises(ValueError, match="mismatch"):
        read_nmrl_header_from_file(trunc_p)

    # list_streams skips corrupt files safely and caches summaries by (name, size, mtime_ns)
    monkeypatch.setattr(player_mod, "create_mlx_decoder", lambda name, dtype="float16": _CausalFakeDecoder())
    hdr_reads = 0
    orig_read_hdr = player_mod.read_nmrl_header_from_file

    def _counting_read_hdr(path):
        nonlocal hdr_reads
        hdr_reads += 1
        return orig_read_hdr(path)

    monkeypatch.setattr(player_mod, "read_nmrl_header_from_file", _counting_read_hdr)
    st = _RuntimeState(tmp_path)
    first = st.list_streams()
    assert {s["name"] for s in first} == {"clip_v1.nmrl", "clip_v2.nmrl"}
    reads_after_first = hdr_reads
    assert reads_after_first >= 2

    # Second call hits summary_cache for valid clips (only corrupt files aren't cached)
    for bad in (short_p, bad_magic_p, huge_meta_p, trunc_p):
        bad.unlink()
    hdr_reads = 0
    second = st.list_streams()
    assert {s["name"] for s in second} == {"clip_v1.nmrl", "clip_v2.nmrl"}
    assert hdr_reads == 0

    # Adding .ref.npz reflects immediately without re-reading the .nmrl header
    np.savez_compressed((tmp_path / "clip_v2.nmrl").with_suffix(".ref.npz"), latents=z.astype(np.float16))
    third = st.list_streams()
    v2_info = next(s for s in third if s["name"] == "clip_v2.nmrl")
    assert v2_info["has_ref"] is True and v2_info["max_quality"] == 5
    assert hdr_reads == 0

def test_cpu_nmr2_non_multiple_of_8_and_demo_clips_regression(monkeypatch):
    monkeypatch.setenv("NMR_FORCE_CPU", "1")
    rng = np.random.default_rng(2029)

    # 1. Non-multiple-of-8 roundtrip (60x104, 56x104) + all-zero chunk
    for lat_h, lat_w in ((60, 104), (56, 104)):
        z = rng.normal(0.0, 0.5, size=(1, 16, 3, lat_h, lat_w)).astype(np.float32)
        z[:, :, 2] = z[:, :, 1]  # near-zero P-chunk residual
        pkt = pack_nmrl(
            z,
            rgb_size=(lat_w * 8, lat_h * 8),
            n_rgb_frames=9,
            fps_num=16,
            quality=3,
            prompt=f"non8-{lat_h}x{lat_w}",
            version=2,
        )
        audit = audit_nmrl(pkt)
        assert sum(audit.values()) == len(pkt)
        z_rec, hdr, _ = unpack_nmrl(pkt)
        assert hdr.flags & NMR2_FLAG_QUARTERPEL_MV
        assert z_rec.shape == z.shape and hdr.lat_h == lat_h and hdr.lat_w == lat_w
        tail = list(iter_nmrl_chunks(pkt, start_chunk=1))
        assert [t for t, _ in tail] == [1, 2]
        for t, chunk in tail:
            assert np.allclose(chunk[0], z_rec[0, :, t], atol=1e-5)

        # Live packer/unpacker flag and decode parity for quarter-pel streams
        means = z[0].mean(axis=(1, 2, 3)).astype(np.float32)
        ch_w = WAN21_CH_WEIGHTS.copy()
        klt_u = fit_klt_transform((z[0] - means[:, None, None, None]) * ch_w[:, None, None, None])
        packer = Nmr2LivePacker(
            rgb_size=(lat_w * 8, lat_h * 8),
            fps_num=16,
            quality=3,
            prompt=f"non8-{lat_h}x{lat_w}",
            stats=(means, ch_w, klt_u),
        )
        blobs = packer.push_block(z)
        assert packer.finalize_nmrl() == pkt
        unpacker = Nmr2LiveUnpacker(packer.stream_init_bytes())
        assert unpacker.flags & NMR2_FLAG_QUARTERPEL_MV
        streamed = np.concatenate([unpacker.decode_chunk(b) for b in blobs], axis=2)
        assert np.array_equal(streamed, z_rec)

    # 2. All-zero latent stream
    z_zero = np.zeros((1, 16, 3, 16, 24), dtype=np.float32)
    pkt_zero = pack_nmrl(z_zero, rgb_size=(192, 128), n_rgb_frames=9, fps_num=16, quality=3, version=2)
    assert sum(audit_nmrl(pkt_zero).values()) == len(pkt_zero)
    z_zero_rec, _, _ = unpack_nmrl(pkt_zero)
    assert np.allclose(z_zero_rec, 0.0, atol=1e-6)

    # 3. Decode all shipped assets/demos/*.nmrl clips (legacy flags=0 half-pel), check seeking and 100% wire audit
    demo_dir = Path(__file__).resolve().parents[1] / "assets" / "demos"
    demo_paths = sorted(demo_dir.glob("*.nmrl"))
    assert len(demo_paths) >= 1
    for demo_path in demo_paths:
        data = demo_path.read_bytes()
        z_rec, hdr, audit = unpack_nmrl(data)
        assert (hdr.flags & NMR2_FLAG_QUARTERPEL_MV) == 0, f"Expected legacy flags=0 on {demo_path.name}"
        assert sum(audit.values()) == len(data), f"Wire audit mismatch on {demo_path.name}"
        assert z_rec.shape == (1, hdr.channels, hdr.n_chunks, hdr.lat_h, hdr.lat_w)
        assert np.isfinite(z_rec).all()
        seek_start = max(0, hdr.n_chunks - 2)
        tail = list(iter_nmrl_chunks(data, start_chunk=seek_start))
        assert [t for t, _ in tail] == list(range(seek_start, hdr.n_chunks))
        for t, chunk in tail:
            assert np.allclose(chunk[0], z_rec[0, :, t], atol=1e-5)

def test_nmr2_midstream_intra_tag_0x02_and_live_parity():
    from nmr_live.codec import _decode_v2_chunk, _encode_v2_chunk

    # Direct tag 0x02 encode/decode roundtrip parity
    rng = np.random.default_rng(42)
    cur_klt = rng.normal(0.0, 1.0, size=(16, 24, 32)).astype(np.float32)
    base_step = QUALITY_TIERS_V2[3]
    blob_02, z_hat_enc = _encode_v2_chunk(cur_klt, None, base_step, is_i=True, same_qp_i=True)
    assert blob_02[0] == 0x02
    z_hat_dec = _decode_v2_chunk(blob_02, None, 16, 24, 32, base_step)
    assert np.array_equal(z_hat_dec, z_hat_enc)

    # Synthetic scene cut triggers tag 0x02 (_V2_TAG_MIDSTREAM_I) at non-key-P chunk 4 and sets NMR2_FLAG_MIDSTREAM_INTRA
    z = _make_scene_cut_latents(seed=1234, n_before=4, n_after=4)
    pkt_batch = pack_nmrl(z, rgb_size=(384, 256), n_rgb_frames=29, fps_num=16, quality=3, prompt="cut", version=2)
    hdr = unpack_nmrl_header(pkt_batch)
    tags = [pkt_batch[off] for off in hdr.chunk_offsets]
    assert tags[0] == 0x02
    assert tags[4] == 0x02
    assert hdr.flags & NMR2_FLAG_MIDSTREAM_INTRA

    # Live packer with batch stats produces exact byte equality and sets flag in stream_init_bytes
    means = z[0].mean(axis=(1, 2, 3)).astype(np.float32)
    ch_w = WAN21_CH_WEIGHTS.copy()
    klt_u = fit_klt_transform((z[0] - means[:, None, None, None]) * ch_w[:, None, None, None])
    packer = Nmr2LivePacker(
        rgb_size=(384, 256),
        fps_num=16,
        quality=3,
        prompt="cut",
        stats=(means, ch_w, klt_u),
    )
    blobs = packer.push_block(z[:, :, :4]) + packer.push_block(z[:, :, 4:])
    assert blobs[4][0] == 0x02
    pkt_live = packer.finalize_nmrl()
    assert pkt_live == pkt_batch

    init_bytes = packer.stream_init_bytes()
    unpacker = Nmr2LiveUnpacker(init_bytes)
    assert unpacker.flags & NMR2_FLAG_MIDSTREAM_INTRA
    streamed = np.concatenate([unpacker.decode_chunk(b) for b in blobs], axis=2)
    batch_rec, _, _ = unpack_nmrl(pkt_live)
    assert np.array_equal(streamed, batch_rec)

    # Smooth static sequence emits zero mid-stream intra chunks and clears NMR2_FLAG_MIDSTREAM_INTRA
    z_static = z[:, :, :4]
    pkt_static = pack_nmrl(z_static, rgb_size=(384, 256), n_rgb_frames=13, fps_num=16, quality=3, prompt="static", version=2)
    hdr_static = unpack_nmrl_header(pkt_static)
    assert (hdr_static.flags & NMR2_FLAG_MIDSTREAM_INTRA) == 0
    assert hdr_static.flags & NMR2_FLAG_COMPACT_MOTION
    assert [pkt_static[off] for off in hdr_static.chunk_offsets] == [0x02, 0x03, 0x03, 0x05]

def test_nmr2_multi_i_chunk_audit_and_random_access_seek(monkeypatch):
    import nmr_live.codec as codec_mod

    z = _make_scene_cut_latents(seed=5678, n_before=4, n_after=4)
    pkt = pack_nmrl(z, rgb_size=(384, 256), n_rgb_frames=29, fps_num=16, quality=3, prompt="seek-cut", version=2)
    z_full, hdr, audit = unpack_nmrl(pkt)

    # Multi-I-chunk wire-byte accounting with unchanged 6-key contract
    assert set(audit.keys()) == {"header", "metadata", "scales", "chunk_index", "i_chunk", "p_chunks"}
    assert sum(audit.values()) == len(pkt)
    tags = [pkt[off] for off in hdr.chunk_offsets]
    assert tags[0] == 0x02 and tags[4] == 0x02
    expected_i = sum(ln for off, ln in zip(hdr.chunk_offsets, hdr.chunk_lengths) if pkt[off] in (0x00, 0x02, 0x04))
    expected_p = sum(ln for off, ln in zip(hdr.chunk_offsets, hdr.chunk_lengths) if pkt[off] in (0x01, 0x03, 0x05))
    assert audit["i_chunk"] == expected_i
    assert audit["p_chunks"] == expected_p

    # Random-access seeking before, at, and after tag 0x02 matches unpack_nmrl within 1e-5
    for start_k in (0, 2, 4, 6, 7):
        got = list(iter_nmrl_chunks(pkt, start_chunk=start_k))
        assert [t for t, _ in got] == list(range(start_k, hdr.n_chunks))
        for t, chunk in got:
            assert np.allclose(chunk[0], z_full[0, :, t], atol=1e-5)
    assert list(iter_nmrl_chunks(pkt, start_chunk=hdr.n_chunks)) == []

    # Verify seek at/after chunk 4 skips decoding chunks 0..3
    orig_decode = codec_mod._decode_v2_chunk
    decoded_tags: list[int] = []

    def _spy_decode(chunk_bytes, *args, **kwargs):
        decoded_tags.append(chunk_bytes[0])
        return orig_decode(chunk_bytes, *args, **kwargs)

    monkeypatch.setattr(codec_mod, "_decode_v2_chunk", _spy_decode)

    decoded_tags.clear()
    list(iter_nmrl_chunks(pkt, start_chunk=6))
    assert len(decoded_tags) == hdr.n_chunks - 4  # decoded chunks 4, 5, 6, 7 only
    assert decoded_tags[0] == 0x02

    decoded_tags.clear()
    list(iter_nmrl_chunks(pkt, start_chunk=3))
    assert len(decoded_tags) == hdr.n_chunks  # nearest intra <= 3 is chunk 0
    assert decoded_tags[0] == 0x02

def test_nmr2_demo_clips_midstream_intra_gains_and_zero_static_regression():
    from nmr_live.codec import (
        _V2_TAG_KEY_P,
        _V2_TAG_MIDSTREAM_I_FINE,
        _V2_TAG_P_V2,
        _assemble_nmr2_container,
        _encode_v2_chunk,
        _encode_v2_p_chunk,
        _v2_ldp_schedule_step,
    )

    demos_dir = Path(__file__).resolve().parent.parent / "assets" / "demos"
    steered_path = demos_dir / "live_steered_demo.nmrl"
    if not steered_path.is_file():
        pytest.skip("Demo .nmrl assets not present")

    def _pack_forced_p(z_arr: np.ndarray, hdr_ref, q_tier: int) -> bytes:
        means = z_arr[0].mean(axis=(1, 2, 3)).astype(np.float32)
        ch_w = WAN21_CH_WEIGHTS.copy()
        z_w = (z_arr[0] - means[:, None, None, None]) * ch_w[:, None, None, None]
        klt_u = fit_klt_transform(z_w)
        z_klt = np.einsum("kc,cthw->kthw", klt_u, z_w)
        base_step = QUALITY_TIERS_V2[q_tier]
        blobs, prev = [], None
        chunks_since_refresh = 0
        for t in range(z_arr.shape[2]):
            if t == 0:
                b, prev = _encode_v2_chunk(z_klt[:, t], None, base_step, is_i=True, same_qp_i=True)
                chunks_since_refresh = 0
            else:
                is_kp, step_mult = _v2_ldp_schedule_step(chunks_since_refresh)
                b, prev, _ = _encode_v2_p_chunk(
                    z_klt[:, t],
                    prev,
                    base_step,
                    step_mult=step_mult,
                    chunk_tag=_V2_TAG_KEY_P if is_kp else _V2_TAG_P_V2,
                )
                chunks_since_refresh = 0 if is_kp else (chunks_since_refresh + 1)
            blobs.append(b)
        return _assemble_nmr2_container(
            quality=q_tier,
            channels=hdr_ref.channels,
            fps_num=hdr_ref.fps_num,
            fps_den=hdr_ref.fps_den,
            rgb_w=hdr_ref.rgb_width,
            rgb_h=hdr_ref.rgb_height,
            n_rgb_frames=hdr_ref.n_rgb_frames,
            lat_h=hdr_ref.lat_h,
            lat_w=hdr_ref.lat_w,
            prompt=hdr_ref.prompt,
            metadata=hdr_ref.metadata,
            means=means,
            ch_w=ch_w,
            klt_u=klt_u,
            chunk_blobs=blobs,
        )

    z_steered, hdr_steered, audit_orig = unpack_nmrl(steered_path.read_bytes())
    assert sum(audit_orig.values()) == steered_path.stat().st_size

    min_savings = {1: 0.02, 3: 0.008, 5: 0.0008}
    for q_tier, min_save in min_savings.items():
        pkt_p = _pack_forced_p(z_steered, hdr_steered, q_tier)
        pkt_a = pack_nmrl(
            z_steered,
            rgb_size=(hdr_steered.rgb_width, hdr_steered.rgb_height),
            n_rgb_frames=hdr_steered.n_rgb_frames,
            fps_num=hdr_steered.fps_num,
            fps_den=hdr_steered.fps_den,
            quality=q_tier,
            prompt=hdr_steered.prompt,
            metadata=hdr_steered.metadata,
            version=2,
        )
        z_rec, hdr_a, audit_a = unpack_nmrl(pkt_a)
        assert sum(audit_a.values()) == len(pkt_a)
        assert hdr_a.flags & NMR2_FLAG_MIDSTREAM_INTRA
        tags = [pkt_a[off] for off in hdr_a.chunk_offsets]
        assert tags[6] == _V2_TAG_MIDSTREAM_I_FINE
        assert tags[12] == _V2_TAG_KEY_P
        saving = (len(pkt_p) - len(pkt_a)) / len(pkt_p)
        assert saving >= min_save, f"Q{q_tier} saving {saving:.4f} < {min_save}"
        for start_k in (5, 6, 7, 12, 13):
            tail = list(iter_nmrl_chunks(pkt_a, start_chunk=start_k))
            for t, chunk in tail:
                assert np.allclose(chunk[0], z_rec[0, :, t], atol=1e-5)

    # Non-steered clips emit zero false mid-stream intra chunks at Q3 and Q5
    static_names = [
        "alpine_lake.nmrl",
        "bioluminescent_waves.nmrl",
        "cafe_conversation.nmrl",
        "golden_retriever_meadow.nmrl",
        "morph_alpine_waves.nmrl",
    ]
    for name in static_names:
        p = demos_dir / name
        if not p.is_file():
            continue
        z_s, hdr_s, _ = unpack_nmrl(p.read_bytes())
        for q_tier in (3, 5):
            pkt_s = pack_nmrl(
                z_s,
                rgb_size=(hdr_s.rgb_width, hdr_s.rgb_height),
                n_rgb_frames=hdr_s.n_rgb_frames,
                fps_num=hdr_s.fps_num,
                fps_den=hdr_s.fps_den,
                quality=q_tier,
                prompt=hdr_s.prompt,
                metadata=hdr_s.metadata,
                version=2,
            )
            hdr_out = unpack_nmrl_header(pkt_s)
            assert (hdr_out.flags & NMR2_FLAG_MIDSTREAM_INTRA) == 0
            assert hdr_out.flags & NMR2_FLAG_COMPACT_MOTION
            assert pkt_s[hdr_out.chunk_offsets[0]] == 0x02
            assert all(pkt_s[off] not in (0x02, 0x04) for off in hdr_out.chunk_offsets[1:])
            assert sum(audit_nmrl(pkt_s).values()) == len(pkt_s)

def test_nmr2_spliced_hard_cut_non_key_p_chunk_same_qp_intra(monkeypatch):
    import nmr_live.codec as codec_mod
    from nmr_live.codec import (
        _V2_KEY_P_INTERVAL,
        _V2_TAG_MIDSTREAM_I,
        _V2_TAG_MIDSTREAM_I_FINE,
        _V2_TAG_P_V2,
        _encode_v2_chunk,
        _encode_v2_p_chunk,
    )

    # Build a 6-chunk spliced hard cut at non-key-P chunk 2 (2 < _V2_KEY_P_INTERVAL=3).
    # Prefer real 832x480 demo clips when present; fall back to synthetic latents otherwise.
    demos_dir = Path(__file__).resolve().parent.parent / "assets" / "demos"
    clip_a_path = demos_dir / "alpine_lake.nmrl"
    clip_b_path = demos_dir / "cafe_conversation.nmrl"
    if clip_a_path.is_file() and clip_b_path.is_file():
        z_a, hdr_a, _ = unpack_nmrl(clip_a_path.read_bytes())
        z_b, _, _ = unpack_nmrl(clip_b_path.read_bytes())
        z_splice = np.concatenate([z_a[:, :, :2], z_b[:, :, :4]], axis=2)
        rgb_size = (hdr_a.rgb_width, hdr_a.rgb_height)
        n_rgb_frames = 1 + (z_splice.shape[2] - 1) * 4
    else:
        z_splice = _make_scene_cut_latents(seed=202650, n_before=2, n_after=4)
        rgb_size = (384, 256)
        n_rgb_frames = 21

    means = z_splice[0].mean(axis=(1, 2, 3)).astype(np.float32)
    ch_w = WAN21_CH_WEIGHTS.copy()
    z_w = (z_splice[0] - means[:, None, None, None]) * ch_w[:, None, None, None]
    klt_u = fit_klt_transform(z_w)
    z_klt = np.einsum("kc,cthw->kthw", klt_u, z_w)

    orig_decode = codec_mod._decode_v2_chunk
    decoded_tags: list[int] = []

    def _spy_decode(chunk_bytes, *args, **kwargs):
        decoded_tags.append(chunk_bytes[0])
        return orig_decode(chunk_bytes, *args, **kwargs)

    for q_tier in (1, 3, 5):
        pkt_batch = pack_nmrl(
            z_splice,
            rgb_size=rgb_size,
            n_rgb_frames=n_rgb_frames,
            fps_num=16,
            quality=q_tier,
            prompt=f"splice-q{q_tier}",
            version=2,
        )
        z_full, hdr, audit = unpack_nmrl(pkt_batch)
        tags = [pkt_batch[off] for off in hdr.chunk_offsets]

        # Non-key-P hard cut at chunk 2 emits 0x02 (_V2_TAG_MIDSTREAM_I) and sets NMR2_FLAG_MIDSTREAM_INTRA
        assert tags[0] == _V2_TAG_MIDSTREAM_I
        assert tags[2] == _V2_TAG_MIDSTREAM_I
        assert hdr.flags & NMR2_FLAG_MIDSTREAM_INTRA

        # Cut-chunk 0x02 bytes must be strictly smaller than forced 0x03 P-chunk encoding on the same reference
        base_step = QUALITY_TIERS_V2[q_tier]
        _, prev = _encode_v2_chunk(z_klt[:, 0], None, base_step, is_i=True, same_qp_i=True)
        _, prev, _ = _encode_v2_p_chunk(z_klt[:, 1], prev, base_step, step_mult=1.02, chunk_tag=_V2_TAG_P_V2)
        forced_p_blob, _, _ = _encode_v2_p_chunk(z_klt[:, 2], prev, base_step, step_mult=1.0, chunk_tag=_V2_TAG_P_V2)
        assert forced_p_blob[0] == _V2_TAG_P_V2
        assert hdr.chunk_lengths[2] < len(forced_p_blob)

        # audit_nmrl 6-key accounting includes both chunk 0 and cut chunk 2 under i_chunk
        assert set(audit.keys()) == {"header", "metadata", "scales", "chunk_index", "i_chunk", "p_chunks"}
        assert sum(audit.values()) == len(pkt_batch)
        assert audit["i_chunk"] == hdr.chunk_lengths[0] + hdr.chunk_lengths[2]
        assert audit["p_chunks"] == sum(hdr.chunk_lengths[i] for i in range(hdr.n_chunks) if i not in (0, 2))

        # O(1) random-access seek parity: seeking at/after chunk 2 jumps straight to chunk 2 (0x02)
        for start_k in (0, 1, 2, 3, 4, 5):
            got = list(iter_nmrl_chunks(pkt_batch, start_chunk=start_k))
            assert [t for t, _ in got] == list(range(start_k, hdr.n_chunks))
            for t, chunk in got:
                assert np.allclose(chunk[0], z_full[0, :, t], atol=1e-5)

        monkeypatch.setattr(codec_mod, "_decode_v2_chunk", _spy_decode)
        try:
            decoded_tags.clear()
            list(iter_nmrl_chunks(pkt_batch, start_chunk=3))
            assert decoded_tags[0] == _V2_TAG_MIDSTREAM_I
            assert len(decoded_tags) == hdr.n_chunks - 2
        finally:
            monkeypatch.setattr(codec_mod, "_decode_v2_chunk", orig_decode)

        # Exact batch-vs-live parity
        packer = Nmr2LivePacker(
            rgb_size=rgb_size,
            fps_num=16,
            quality=q_tier,
            prompt=f"splice-q{q_tier}",
            stats=(means, ch_w, klt_u),
        )
        blobs = packer.push_block(z_splice[:, :, :3]) + packer.push_block(z_splice[:, :, 3:])
        assert blobs[2][0] == _V2_TAG_MIDSTREAM_I
        pkt_live = packer.finalize_nmrl()
        assert pkt_live == pkt_batch

        unpacker = Nmr2LiveUnpacker(packer.stream_init_bytes())
        assert unpacker.flags & NMR2_FLAG_MIDSTREAM_INTRA
        streamed = np.concatenate([unpacker.decode_chunk(b) for b in blobs], axis=2)
        assert np.array_equal(streamed, z_full)

    # Hard cut landing on key-P interval chunk 6 (_V2_KEY_P_INTERVAL) still emits 0x04 (_V2_TAG_MIDSTREAM_I_FINE)
    z_kp_cut = _make_scene_cut_latents(seed=202651, n_before=_V2_KEY_P_INTERVAL, n_after=3)
    pkt_kp = pack_nmrl(z_kp_cut, rgb_size=(384, 256), n_rgb_frames=33, fps_num=16, quality=3, prompt="kp-cut", version=2)
    hdr_kp = unpack_nmrl_header(pkt_kp)
    assert pkt_kp[hdr_kp.chunk_offsets[_V2_KEY_P_INTERVAL]] == _V2_TAG_MIDSTREAM_I_FINE

def test_compact_p_chunk_v2_live_parity_legacy_compat_and_q1_nosplit(monkeypatch):
    import struct

    from nmr_live.codec import (
        _LIVE_INIT_STRUCT,
        _P_CHUNK_HDR,
        _P_V2_FLAG_LONG_LEN,
        _V2_TAG_P,
        _V2_TAG_P_V2,
        _decode_v2_chunk,
        _encode_v2_p_chunk,
    )
    from mc_numpy_ref import _estimate_adaptive_mc_numpy
    from nmr_live.mc_mlx import (
        _MLX_AVAILABLE,
        _estimate_adaptive_mc_cpu,
        estimate_adaptive_mc_mlx,
    )

    # _LIVE_INIT_STRUCT size must remain unchanged (16 bytes)
    assert _LIVE_INIT_STRUCT.size == 16

    rng = np.random.default_rng(202618)
    z = rng.normal(0.0, 0.8, size=(1, 16, 5, 24, 32)).astype(np.float32)
    # Introduce smooth global motion across chunks
    for t in range(1, 5):
        z[:, :, t] = np.roll(z[:, :, t - 1], shift=(1, 2), axis=(2, 3)) + rng.normal(
            0.0, 0.08, size=(1, 16, 24, 32)
        ).astype(np.float32)

    means = z[0].mean(axis=(1, 2, 3)).astype(np.float32)
    ch_w = WAN21_CH_WEIGHTS.copy()
    klt_u = fit_klt_transform((z[0] - means[:, None, None, None]) * ch_w[:, None, None, None])

    for q in (1, 3, 5):
        pkt_batch = pack_nmrl(z, rgb_size=(256, 192), n_rgb_frames=17, fps_num=16, quality=q, prompt=f"q{q}", version=2)
        hdr = unpack_nmrl_header(pkt_batch)
        assert hdr.flags & NMR2_FLAG_COMPACT_MOTION
        assert sum(audit_nmrl(pkt_batch).values()) == len(pkt_batch)
        assert pkt_batch[hdr.chunk_offsets[1]] == _V2_TAG_P_V2

        packer = Nmr2LivePacker(
            rgb_size=(256, 192),
            fps_num=16,
            quality=q,
            prompt=f"q{q}",
            stats=(means, ch_w, klt_u),
        )
        blobs = packer.push_block(z[:, :, :2]) + packer.push_block(z[:, :, 2:])
        pkt_live = packer.finalize_nmrl()
        assert pkt_live == pkt_batch

        unpacker = Nmr2LiveUnpacker(packer.stream_init_bytes())
        assert unpacker.flags & NMR2_FLAG_COMPACT_MOTION
        streamed = np.concatenate([unpacker.decode_chunk(b) for b in blobs], axis=2)
        batch_rec, _, _ = unpack_nmrl(pkt_live)
        assert np.array_equal(streamed, batch_rec)

    # Verify Q1 disables 4x4 splits (lam_split = inf) and matches across C99 CPU, NumPy, and MLX
    prev = z[0, :, 0]
    cur = z[0, :, 1]
    pred_c, mv8_c, sf_c, sub_c = _estimate_adaptive_mc_cpu(prev, cur, search_radius=6, lam_split=math.inf, lam_mv=0.8)
    pred_np, mv8_np, sf_np, sub_np = _estimate_adaptive_mc_numpy(prev, cur, search_radius=6, lam_split=math.inf, lam_mv=0.8)
    assert np.all(sf_c == 0) and sub_c.shape == (0, 2)
    assert np.array_equal(mv8_c, mv8_np)
    assert np.array_equal(sf_c, sf_np)
    assert np.array_equal(sub_c, sub_np)
    assert np.allclose(pred_c, pred_np, atol=1e-6)
    if _MLX_AVAILABLE:
        monkeypatch.setenv("NMR_MC_BACKEND", "mlx")
        pred_mx, mv8_mx, sf_mx, sub_mx = estimate_adaptive_mc_mlx(prev, cur, search_radius=6, lam_split=math.inf, lam_mv=0.8)
        assert np.array_equal(mv8_mx, mv8_c)
        assert np.array_equal(sf_mx, sf_c)
        assert np.array_equal(sub_mx, sub_c)
        assert np.allclose(pred_mx, pred_c, atol=1e-6)

    # Verify extended-length (LONG_LEN) tag 0x03 P-chunk header decodes identically to compact header
    blob_compact, z_hat_enc, _ = _encode_v2_p_chunk(cur, prev, QUALITY_TIERS_V2[3])
    assert blob_compact[0] == _V2_TAG_P_V2
    z_hat_dec = _decode_v2_chunk(blob_compact, prev, 16, 24, 32, QUALITY_TIERS_V2[3])
    assert np.array_equal(z_hat_dec, z_hat_enc)

    # Re-wrap same payload with LONG_LEN flag set and verify bit-identical decode
    p_flags_compact = blob_compact[1]
    assert (p_flags_compact & _P_V2_FLAG_LONG_LEN) == 0
    l_mv8, l_sf, l_sub, n_sub = struct.unpack_from(">HHHH", blob_compact, 2)
    body = blob_compact[2 + 8 :]
    blob_long = bytes([_V2_TAG_P_V2, p_flags_compact | _P_V2_FLAG_LONG_LEN]) + _P_CHUNK_HDR.pack(
        l_mv8, l_sf, l_sub, n_sub
    ) + body
    assert np.array_equal(_decode_v2_chunk(blob_long, prev, 16, 24, 32, QUALITY_TIERS_V2[3]), z_hat_enc)

    # Reject reserved (0x0C) and unknown high p_flags bits (0x10+) in tag 0x03
    for bad_flag in (0x0C, 0x10):
        bad_flags_blob = bytes([_V2_TAG_P_V2, bad_flag]) + blob_compact[2:]
        with pytest.raises(ValueError):
            _decode_v2_chunk(bad_flags_blob, prev, 16, 24, 32, QUALITY_TIERS_V2[3])

    # Verify all shipped legacy assets/demos/*.nmrl still decode cleanly and pass 100% byte audit
    demos_dir = Path(__file__).resolve().parent.parent / "assets" / "demos"
    demo_paths = sorted(demos_dir.glob("*.nmrl"))
    if demo_paths:
        for dp in demo_paths:
            raw = dp.read_bytes()
            hdr_d = unpack_nmrl_header(raw)
            assert hdr_d.flags == 0
            assert raw[hdr_d.chunk_offsets[1]] == _V2_TAG_P
            z_d, _, audit_d = unpack_nmrl(raw)
            assert sum(audit_d.values()) == len(raw)
            assert z_d.shape == (1, hdr_d.channels, hdr_d.n_chunks, hdr_d.lat_h, hdr_d.lat_w)

def test_nmr2_key_p_refresh_and_fine_midstream_intra_parity_seek_audit(monkeypatch):
    import struct

    import nmr_live.codec as codec_mod
    from nmr_live.codec import (
        _HEADER_STRUCT,
        _LIVE_INIT_STRUCT,
        _P_CHUNK_HDR,
        _P_V2_FLAG_LONG_LEN,
        _V2_KEY_P_INTERVAL,
        _V2_KEY_P_QP_MULT,
        _V2_TAG_KEY_P,
        _V2_TAG_MIDSTREAM_I,
        _V2_TAG_MIDSTREAM_I_FINE,
        _V2_TAG_P_V2,
        _decode_v2_chunk,
        _encode_v2_chunk,
        _encode_v2_p_chunk,
    )

    assert _HEADER_STRUCT.size == 30
    assert _LIVE_INIT_STRUCT.size == 16
    assert _V2_KEY_P_QP_MULT == 0.75
    assert _V2_KEY_P_INTERVAL == 3

    # 1. Direct roundtrip for key-P (0x05) and fine midstream intra (0x04), plus LONG_LEN and bad p_flags
    rng = np.random.default_rng(202619)
    prev = rng.normal(0.0, 0.8, size=(16, 24, 32)).astype(np.float32)
    cur = np.roll(prev, shift=(1, -1), axis=(1, 2)) + rng.normal(0.0, 0.12, size=(16, 24, 32)).astype(np.float32)
    base_step = QUALITY_TIERS_V2[2]

    blob_kp, z_hat_kp_enc, _ = _encode_v2_p_chunk(
        cur, prev, base_step, step_mult=_V2_KEY_P_QP_MULT, chunk_tag=_V2_TAG_KEY_P
    )
    assert blob_kp[0] == _V2_TAG_KEY_P
    z_hat_kp_dec = _decode_v2_chunk(blob_kp, prev, 16, 24, 32, base_step)
    assert np.array_equal(z_hat_kp_dec, z_hat_kp_enc)

    # Key-P should have strictly lower MSE than regular base_step P-chunk on the same input
    _, z_hat_p_enc, _ = _encode_v2_p_chunk(cur, prev, base_step)
    mse_kp = float(np.mean((cur - z_hat_kp_enc) ** 2))
    mse_p = float(np.mean((cur - z_hat_p_enc) ** 2))
    assert mse_kp < mse_p

    # Re-wrap key-P with LONG_LEN flag and verify bit-identical decode
    p_flags_kp = blob_kp[1]
    l_mv8, l_sf, l_sub, n_sub = struct.unpack_from(">HHHH", blob_kp, 2)
    blob_kp_long = bytes([_V2_TAG_KEY_P, p_flags_kp | _P_V2_FLAG_LONG_LEN]) + _P_CHUNK_HDR.pack(
        l_mv8, l_sf, l_sub, n_sub
    ) + blob_kp[10:]
    assert np.array_equal(_decode_v2_chunk(blob_kp_long, prev, 16, 24, 32, base_step), z_hat_kp_enc)

    for bad_flag in (0x0C, 0x10):
        with pytest.raises(ValueError):
            _decode_v2_chunk(bytes([_V2_TAG_KEY_P, bad_flag]) + blob_kp[2:], prev, 16, 24, 32, base_step)

    # Direct roundtrip for fine midstream intra (0x04) vs legacy 0x02
    blob_04, z_hat_04_enc = _encode_v2_chunk(cur, None, base_step, is_i=True, fine_midstream_i=True)
    assert blob_04[0] == _V2_TAG_MIDSTREAM_I_FINE
    assert np.array_equal(_decode_v2_chunk(blob_04, None, 16, 24, 32, base_step), z_hat_04_enc)
    blob_02, z_hat_02_enc = _encode_v2_chunk(cur, None, base_step, is_i=True, same_qp_i=True)
    assert blob_02[0] == _V2_TAG_MIDSTREAM_I
    assert np.array_equal(_decode_v2_chunk(blob_02, None, 16, 24, 32, base_step), z_hat_02_enc)
    assert float(np.mean((cur - z_hat_04_enc) ** 2)) < float(np.mean((cur - z_hat_02_enc) ** 2))

    # 2. Multi-interval stream with scene cut at non-key-P chunk 4 (0x02) and key-P refreshes at chunks 3, 7, 10, 13, 16
    z_cut = _make_scene_cut_latents(seed=202620, n_before=4, n_after=14)
    pkt_batch = pack_nmrl(z_cut, rgb_size=(384, 256), n_rgb_frames=69, fps_num=16, quality=2, prompt="kp-cut", version=2)
    z_full, hdr, audit = unpack_nmrl(pkt_batch)
    tags = [pkt_batch[off] for off in hdr.chunk_offsets]
    assert tags[0] == _V2_TAG_MIDSTREAM_I
    assert tags[4] == _V2_TAG_MIDSTREAM_I
    expected_kp = (3, 7, 10, 13, 16)
    for kp_idx in expected_kp:
        assert tags[kp_idx] == _V2_TAG_KEY_P
    assert all(tags[i] == _V2_TAG_P_V2 for i in range(hdr.n_chunks) if i not in (0, 4, *expected_kp))
    assert hdr.flags & NMR2_FLAG_MIDSTREAM_INTRA
    assert hdr.flags & NMR2_FLAG_COMPACT_MOTION

    # 100% 6-key audit_nmrl byte accounting (0x02 under i_chunk, 0x05 under p_chunks)
    assert set(audit.keys()) == {"header", "metadata", "scales", "chunk_index", "i_chunk", "p_chunks"}
    assert sum(audit.values()) == len(pkt_batch)
    assert audit["i_chunk"] == hdr.chunk_lengths[0] + hdr.chunk_lengths[4]
    assert audit["p_chunks"] == sum(hdr.chunk_lengths[i] for i in range(hdr.n_chunks) if i not in (0, 4))

    # 3. Exact batch-vs-live byte parity across 0x02 cuts and multiple 0x05 refresh intervals
    means = z_cut[0].mean(axis=(1, 2, 3)).astype(np.float32)
    ch_w = WAN21_CH_WEIGHTS.copy()
    klt_u = fit_klt_transform((z_cut[0] - means[:, None, None, None]) * ch_w[:, None, None, None])
    packer = Nmr2LivePacker(
        rgb_size=(384, 256),
        fps_num=16,
        quality=2,
        prompt="kp-cut",
        stats=(means, ch_w, klt_u),
    )
    blobs = []
    for s in range(0, z_cut.shape[2], 3):
        blobs.extend(packer.push_block(z_cut[:, :, s : s + 3]))
    pkt_live = packer.finalize_nmrl()
    assert pkt_live == pkt_batch

    unpacker = Nmr2LiveUnpacker(packer.stream_init_bytes())
    assert unpacker.flags & NMR2_FLAG_MIDSTREAM_INTRA
    assert unpacker.flags & NMR2_FLAG_COMPACT_MOTION
    streamed = np.concatenate([unpacker.decode_chunk(b) for b in blobs], axis=2)
    assert np.array_equal(streamed, z_full)

    # 4. O(1) seek before, at, and after 0x02 and 0x05 chunks
    for start_k in (0, 3, 4, 9, 10, 11, 15, 16, 17):
        got = list(iter_nmrl_chunks(pkt_batch, start_chunk=start_k))
        assert [t for t, _ in got] == list(range(start_k, hdr.n_chunks))
        for t, chunk in got:
            assert np.allclose(chunk[0], z_full[0, :, t], atol=1e-5)

    # Spy verify: seeking to key-P (chunk 10 or 16) scans backward to intra anchor chunk 4 (not stopping at 0x05)
    orig_decode = codec_mod._decode_v2_chunk
    decoded_tags: list[int] = []

    def _spy_decode(chunk_bytes, *args, **kwargs):
        decoded_tags.append(chunk_bytes[0])
        return orig_decode(chunk_bytes, *args, **kwargs)

    monkeypatch.setattr(codec_mod, "_decode_v2_chunk", _spy_decode)

    decoded_tags.clear()
    list(iter_nmrl_chunks(pkt_batch, start_chunk=10))
    assert decoded_tags[0] == _V2_TAG_MIDSTREAM_I
    assert len(decoded_tags) == hdr.n_chunks - 4  # starts from chunk 4, not chunk 10

    decoded_tags.clear()
    list(iter_nmrl_chunks(pkt_batch, start_chunk=16))
    assert decoded_tags[0] == _V2_TAG_MIDSTREAM_I
    assert len(decoded_tags) == hdr.n_chunks - 4  # skips chunks 0..3, scans past 0x05 at 10 & 16 to chunk 4

def test_nmr2_chunk0_same_qp_intra_single_chunk_and_legacy_0x00_compat():
    from nmr_live.codec import (
        _V2_I_QP_MULT,
        _V2_TAG_I,
        _V2_TAG_MIDSTREAM_I,
        _decode_v2_chunk,
        _encode_v2_chunk,
    )

    assert _V2_I_QP_MULT == 0.65

    # 1. Single-chunk clip: chunk 0 uses tag 0x02, flags stay 0, audit accounts under i_chunk, batch==live
    rng = np.random.default_rng(202621)
    z_one = rng.normal(0.0, 0.9, size=(1, 16, 1, 24, 32)).astype(np.float32)
    pkt_one = pack_nmrl(z_one, rgb_size=(256, 192), n_rgb_frames=1, fps_num=16, quality=3, prompt="one", version=2)
    z_one_rec, hdr_one, audit_one = unpack_nmrl(pkt_one)
    assert hdr_one.n_chunks == 1
    assert hdr_one.flags == 0
    assert pkt_one[hdr_one.chunk_offsets[0]] == _V2_TAG_MIDSTREAM_I
    assert sum(audit_one.values()) == len(pkt_one)
    assert audit_one["i_chunk"] == hdr_one.chunk_lengths[0]
    assert audit_one["p_chunks"] == 0

    packer = Nmr2LivePacker(rgb_size=(256, 192), fps_num=16, quality=3, prompt="one")
    blob0 = packer.push_chunk(z_one[:, :, 0])
    assert blob0[0] == _V2_TAG_MIDSTREAM_I
    assert packer.finalize_nmrl() == pkt_one
    unpacker = Nmr2LiveUnpacker(packer.stream_init_bytes())
    assert unpacker.flags == (NMR2_FLAG_COMPACT_MOTION | NMR2_FLAG_QUARTERPEL_MV | NMR2_FLAG_OBMC)
    assert np.array_equal(unpacker.decode_chunk(blob0), z_one_rec)

    # 2. Direct _encode_v2_chunk(..., is_i=True) preserves legacy tag 0x00 with _V2_I_QP_MULT = 0.65
    cur_klt = rng.normal(0.0, 1.0, size=(16, 24, 32)).astype(np.float32)
    base_step = QUALITY_TIERS_V2[3]
    blob_00, z_hat_00_enc = _encode_v2_chunk(cur_klt, None, base_step, is_i=True)
    blob_02, z_hat_02_enc = _encode_v2_chunk(cur_klt, None, base_step, is_i=True, same_qp_i=True)
    assert blob_00[0] == _V2_TAG_I
    assert blob_02[0] == _V2_TAG_MIDSTREAM_I
    assert np.array_equal(_decode_v2_chunk(blob_00, None, 16, 24, 32, base_step), z_hat_00_enc)
    assert np.array_equal(_decode_v2_chunk(blob_02, None, 16, 24, 32, base_step), z_hat_02_enc)
    assert len(blob_02) < len(blob_00)
    assert float(np.mean((cur_klt - z_hat_00_enc) ** 2)) < float(np.mean((cur_klt - z_hat_02_enc) ** 2))

def test_nmr2_live_stream_init_bytes_1chunk_ttff_parity():
    expected_motion_flags = NMR2_FLAG_COMPACT_MOTION | NMR2_FLAG_QUARTERPEL_MV | NMR2_FLAG_OBMC

    # Calling stream_init_bytes() before chunk 0 still raises RuntimeError
    empty_packer = Nmr2LivePacker(rgb_size=(384, 256), fps_num=16, quality=3, prompt="empty")
    with pytest.raises(RuntimeError):
        empty_packer.stream_init_bytes()

    # Build a smooth shifting latent sequence so quarter-pel MV & OBMC are actively exercised
    rng = np.random.default_rng(202612)
    base = rng.normal(0.0, 0.8, size=(1, 16, 1, 32, 48)).astype(np.float32)
    z = np.concatenate(
        [np.roll(base, shift=(t, t * 2), axis=(3, 4)) + rng.normal(0.0, 0.03, size=base.shape).astype(np.float32) for t in range(5)],
        axis=2,
    )

    # 1. 1-chunk TTFF streaming: emit stream_init_bytes() immediately after chunk 0 (intra)
    packer = Nmr2LivePacker(rgb_size=(384, 256), fps_num=16, quality=3, prompt="ttff-1chunk")
    b0 = packer.push_chunk(z[:, :, 0])
    init_bytes = packer.stream_init_bytes()
    unpacker = Nmr2LiveUnpacker(init_bytes)
    assert (unpacker.flags & expected_motion_flags) == expected_motion_flags

    streamed = [unpacker.decode_chunk(b0)]
    for t in range(1, z.shape[2]):
        bt = packer.push_chunk(z[:, :, t])
        streamed.append(unpacker.decode_chunk(bt))

    pkt = packer.finalize_nmrl()
    batch_rec, hdr, audit = unpack_nmrl(pkt)
    assert sum(audit.values()) == len(pkt)
    assert (hdr.flags & expected_motion_flags) == expected_motion_flags
    assert np.array_equal(np.concatenate(streamed, axis=2), batch_rec)

    # 2. Single-chunk intra-only stream decodes identically when init_bytes advertises motion flags
    intra_packer = Nmr2LivePacker(rgb_size=(384, 256), fps_num=16, quality=3, prompt="intra-only")
    intra_b0 = intra_packer.push_chunk(z[:, :, 0])
    intra_unpacker = Nmr2LiveUnpacker(intra_packer.stream_init_bytes())
    assert (intra_unpacker.flags & expected_motion_flags) == expected_motion_flags
    intra_streamed = intra_unpacker.decode_chunk(intra_b0)
    intra_rec, intra_hdr, intra_audit = unpack_nmrl(intra_packer.finalize_nmrl())
    assert sum(intra_audit.values()) == len(intra_packer.finalize_nmrl())
    assert intra_hdr.flags == 0
    assert np.array_equal(intra_streamed, intra_rec)

def test_nmr2_3chunk_hierarchical_ldp_schedule_p_flags_and_refresh_resets():
    from nmr_live.codec import (
        _P_V2_FLAG_QP_085,
        _P_V2_FLAG_QP_102,
        _P_V2_FLAG_QP_LEGACY,
        _P_V2_FLAG_QP_MASK,
        _P_V2_FLAG_QP_RESERVED,
        _V2_KEY_P_INTERVAL,
        _V2_KEY_P_QP_MULT,
        _V2_LDP_QP_SCHEDULE,
        _V2_TAG_KEY_P,
        _V2_TAG_KLT_REFRESH_P,
        _V2_TAG_MIDSTREAM_I,
        _V2_TAG_P_V2,
        _decode_v2_chunk,
        _encode_v2_p_chunk,
        _klt_refresh_header_nbytes,
        _rotate_klt_reference,
    )

    assert _V2_LDP_QP_SCHEDULE == (1.02, 1.00, 0.85)
    assert _V2_KEY_P_INTERVAL == 3
    assert _V2_KEY_P_QP_MULT == 0.75

    # 1. Direct p_flags & 0x0C encoding/decoding for 0x00 (legacy 1.00 / 0.75), 0x04 (1.02), 0x08 (0.85)
    rng = np.random.default_rng(202691)
    c, h, w = 16, 24, 32
    prev = rng.normal(0.0, 0.85, size=(c, h, w)).astype(np.float32)
    cur = np.roll(prev, shift=(1, -1), axis=(1, 2)) + rng.normal(0.0, 0.10, size=(c, h, w)).astype(np.float32)
    base_step = QUALITY_TIERS_V2[3]

    cases = [
        (_V2_TAG_P_V2, 1.00, _P_V2_FLAG_QP_LEGACY),
        (_V2_TAG_P_V2, 1.02, _P_V2_FLAG_QP_102),
        (_V2_TAG_KEY_P, 0.75, _P_V2_FLAG_QP_LEGACY),
        (_V2_TAG_KEY_P, 0.85, _P_V2_FLAG_QP_085),
    ]
    mses: dict[tuple[int, float], float] = {}
    sample_blobs: dict[int, bytes] = {}
    for tag, mult, expected_qp_bits in cases:
        blob, z_enc, _ = _encode_v2_p_chunk(cur, prev, base_step, step_mult=mult, chunk_tag=tag)
        assert blob[0] == tag
        assert (blob[1] & _P_V2_FLAG_QP_MASK) == expected_qp_bits
        z_dec = _decode_v2_chunk(blob, prev, c, h, w, base_step)
        assert np.array_equal(z_dec, z_enc)
        mses[(tag, mult)] = float(np.mean((cur - z_enc) ** 2))
        sample_blobs[tag] = blob

    # Monotonic distortion ordering with step multiplier: 0.75 < 0.85 < 1.00 < 1.02
    assert mses[(_V2_TAG_KEY_P, 0.75)] < mses[(_V2_TAG_KEY_P, 0.85)] < mses[(_V2_TAG_P_V2, 1.00)] < mses[(_V2_TAG_P_V2, 1.02)]

    # Reject unsupported step_mult at encode time
    with pytest.raises(ValueError):
        _encode_v2_p_chunk(cur, prev, base_step, step_mult=0.50, chunk_tag=_V2_TAG_P_V2)

    # Reject reserved 0x0C and unknown high bits (0x10..0xF0) at decode time
    for tag in (_V2_TAG_P_V2, _V2_TAG_KEY_P):
        blob = sample_blobs[tag]
        for bad_flags in (_P_V2_FLAG_QP_RESERVED, 0x10, 0x20, 0x40, 0x80, 0xF0):
            with pytest.raises(ValueError):
                _decode_v2_chunk(bytes([tag, bad_flags]) + blob[2:], prev, c, h, w, base_step)

    # 2. KLT-refresh P-chunk (0x07) roundtrip for both legacy 0x00 (0.75x) and new 0x08 (0.85x)
    old_means = rng.normal(0.0, 0.3, size=(c,)).astype(np.float32)
    new_means = old_means + rng.normal(0.0, 0.15, size=(c,)).astype(np.float32)
    ch_w = WAN21_CH_WEIGHTS.copy()
    old_klt_u = fit_klt_transform(prev[:, None, :, :] * ch_w[:, None, None, None])
    new_klt_u = fit_klt_transform(cur[:, None, :, :] * ch_w[:, None, None, None])
    prev_rot = _rotate_klt_reference(prev, old_means, old_klt_u, new_means, new_klt_u, ch_w)
    klt_hdr_end = 1 + _klt_refresh_header_nbytes(c)

    for mult, expected_qp_bits in ((0.75, _P_V2_FLAG_QP_LEGACY), (0.85, _P_V2_FLAG_QP_085)):
        blob_07, z_07 = _build_klt_refresh_p_chunk(cur, prev_rot, new_means, new_klt_u, base_step, step_mult=mult)
        assert blob_07[0] == _V2_TAG_KLT_REFRESH_P
        assert (blob_07[klt_hdr_end] & _P_V2_FLAG_QP_MASK) == expected_qp_bits
        assert np.array_equal(_decode_v2_chunk(blob_07, prev_rot, c, h, w, base_step), z_07)
    for bad_flags in (_P_V2_FLAG_QP_RESERVED, 0x10, 0x80):
        bad_07 = blob_07[:klt_hdr_end] + bytes([bad_flags]) + blob_07[klt_hdr_end + 1 :]
        with pytest.raises(ValueError):
            _decode_v2_chunk(bad_07, prev_rot, c, h, w, base_step)

    # 3. Both _pack_nmrl_v2 and Nmr2LivePacker emit [1.02, 1.00, 0.85] schedule and match byte-for-byte
    base = rng.normal(0.0, 0.8, size=(1, c, 1, h, w)).astype(np.float32)
    z_smooth = np.concatenate(
        [np.roll(base, shift=t % 2, axis=4) + rng.normal(0.0, 0.03, size=base.shape).astype(np.float32) for t in range(10)],
        axis=2,
    )
    pkt_batch = pack_nmrl(z_smooth, rgb_size=(256, 192), n_rgb_frames=37, fps_num=16, quality=3, prompt="ldp3", version=2)
    z_rec, hdr, audit = unpack_nmrl(pkt_batch)
    assert sum(audit.values()) == len(pkt_batch)

    expected_tags = [
        _V2_TAG_MIDSTREAM_I,
        _V2_TAG_P_V2, _V2_TAG_P_V2, _V2_TAG_KEY_P,
        _V2_TAG_P_V2, _V2_TAG_P_V2, _V2_TAG_KEY_P,
        _V2_TAG_P_V2, _V2_TAG_P_V2, _V2_TAG_KEY_P,
    ]
    expected_qp_flags = [
        None,
        _P_V2_FLAG_QP_102, _P_V2_FLAG_QP_LEGACY, _P_V2_FLAG_QP_085,
        _P_V2_FLAG_QP_102, _P_V2_FLAG_QP_LEGACY, _P_V2_FLAG_QP_085,
        _P_V2_FLAG_QP_102, _P_V2_FLAG_QP_LEGACY, _P_V2_FLAG_QP_085,
    ]
    for idx, off in enumerate(hdr.chunk_offsets):
        assert pkt_batch[off] == expected_tags[idx]
        if expected_qp_flags[idx] is not None:
            assert (pkt_batch[off + 1] & _P_V2_FLAG_QP_MASK) == expected_qp_flags[idx]

    means = z_smooth[0].mean(axis=(1, 2, 3)).astype(np.float32)
    klt_u = fit_klt_transform((z_smooth[0] - means[:, None, None, None]) * ch_w[:, None, None, None])
    packer = Nmr2LivePacker(rgb_size=(256, 192), fps_num=16, quality=3, prompt="ldp3", stats=(means, ch_w, klt_u))
    blobs = packer.push_block(z_smooth[:, :, :3]) + packer.push_block(z_smooth[:, :, 3:6]) + packer.push_block(z_smooth[:, :, 6:9]) + packer.push_block(z_smooth[:, :, 9:])
    assert packer.finalize_nmrl() == pkt_batch
    unpacker = Nmr2LiveUnpacker(packer.stream_init_bytes())
    assert np.array_equal(np.concatenate([unpacker.decode_chunk(b) for b in blobs], axis=2), z_rec)

    # 4. Schedule counter resets on scene-cut intra (0x02 / 0x04) and KLT-refresh (0x07)
    z_cut2 = _make_scene_cut_latents(seed=202692, n_before=2, n_after=5)
    pkt_cut2 = pack_nmrl(z_cut2, rgb_size=(384, 256), n_rgb_frames=25, fps_num=16, quality=3, prompt="cut2", version=2)
    hdr_cut2 = unpack_nmrl_header(pkt_cut2)
    assert [pkt_cut2[off] for off in hdr_cut2.chunk_offsets] == [
        _V2_TAG_MIDSTREAM_I,  # chunk 0
        _V2_TAG_P_V2,         # chunk 1 (1.02)
        _V2_TAG_MIDSTREAM_I,  # chunk 2 (cut -> resets counter to 0)
        _V2_TAG_P_V2,         # chunk 3 (1.02)
        _V2_TAG_P_V2,         # chunk 4 (1.00)
        _V2_TAG_KEY_P,        # chunk 5 (0.85 -> resets counter to 0)
        _V2_TAG_P_V2,         # chunk 6 (1.02)
    ]
    assert (pkt_cut2[hdr_cut2.chunk_offsets[3] + 1] & _P_V2_FLAG_QP_MASK) == _P_V2_FLAG_QP_102
    assert (pkt_cut2[hdr_cut2.chunk_offsets[4] + 1] & _P_V2_FLAG_QP_MASK) == _P_V2_FLAG_QP_LEGACY
    assert (pkt_cut2[hdr_cut2.chunk_offsets[5] + 1] & _P_V2_FLAG_QP_MASK) == _P_V2_FLAG_QP_085
    assert (pkt_cut2[hdr_cut2.chunk_offsets[6] + 1] & _P_V2_FLAG_QP_MASK) == _P_V2_FLAG_QP_102

    # KLT-refresh P-chunk (0x07) emitted by Nmr2LivePacker signals 0x08 (0.85x) and resets schedule counter
    pk_klt = Nmr2LivePacker(rgb_size=(256, 192), fps_num=16, quality=3, prompt="klt-reset")
    b_klt = pk_klt.push_block(z_smooth[:, :, :2]) + pk_klt.push_block(z_smooth[:, :, 2:6], force_klt_refresh=True)
    assert b_klt[2][0] == _V2_TAG_KLT_REFRESH_P
    assert (b_klt[2][klt_hdr_end] & _P_V2_FLAG_QP_MASK) == _P_V2_FLAG_QP_085
    assert b_klt[3][0] == _V2_TAG_P_V2 and (b_klt[3][1] & _P_V2_FLAG_QP_MASK) == _P_V2_FLAG_QP_102
    assert b_klt[4][0] == _V2_TAG_P_V2 and (b_klt[4][1] & _P_V2_FLAG_QP_MASK) == _P_V2_FLAG_QP_LEGACY
    assert b_klt[5][0] == _V2_TAG_KEY_P and (b_klt[5][1] & _P_V2_FLAG_QP_MASK) == _P_V2_FLAG_QP_085
    pkt_klt = pk_klt.finalize_nmrl()
    z_klt_full, _, audit_klt = unpack_nmrl(pkt_klt)
    assert sum(audit_klt.values()) == len(pkt_klt)
    up_klt = Nmr2LiveUnpacker(pk_klt.stream_init_bytes())
    assert np.array_equal(np.concatenate([up_klt.decode_chunk(b) for b in b_klt], axis=2), z_klt_full)
