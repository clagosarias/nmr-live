"""Parity, tag-coverage, reset, error-handling, and zero-malloc tests for the unified C99 nmr_decoder."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from nmr_live._codec_chunks import (
    _decode_v2_chunk,
    _encode_v2_chunk,
    _encode_v2_klt_refresh_chunk,
    _encode_v2_p_chunk,
)
from nmr_live._codec_motion_klt import (
    _decode_mv8_1d,
    _encode_mv8_1d,
    _parse_klt_refresh_header,
    _project_klt_chunk,
    _quantize_v2_blocks,
    _rotate_klt_reference,
)
from nmr_live._codec_wire import (
    NMR2_FLAG_ADAPTIVE_KLT,
    NMR2_FLAG_COMPACT_MOTION,
    NMR2_FLAG_MIDSTREAM_INTRA,
    NMR2_FLAG_OBMC,
    NMR2_FLAG_QUARTERPEL_MV,
    QUALITY_TIERS_V2,
    _P_CHUNK_HDR,
    _P_V2_FLAG_LONG_LEN,
    _P_V2_FLAG_QP_RESERVED,
    _V2_KLT_REFRESH_TAGS,
    _V2_TAG_I,
    _V2_TAG_KEY_P,
    _V2_TAG_KLT_REFRESH_I,
    _V2_TAG_KLT_REFRESH_P,
    _V2_TAG_MIDSTREAM_I,
    _V2_TAG_MIDSTREAM_I_FINE,
    _V2_TAG_P,
    _V2_TAG_P_V2,
    _assemble_nmr2_container,
    audit_nmrl,
    unpack_nmrl_header,
)
from nmr_live.codec import Nmr2LivePacker, Nmr2LiveUnpacker, iter_nmrl_chunks, pack_nmrl, unpack_nmrl
from nmr_live.mc_mlx import dct8_mlx, fit_klt_transform, mc_reconstruct_mlx
from nmr_live.rans import (
    NmrV2Decoder,
    decode_mv8_1d_c,
    encode_dct_blocks_rans,
    encode_int8_rans,
    klt_unproject_f32_c,
    wasm32_decoder_sources,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMOS_DIR = REPO_ROOT / "assets" / "demos"
CSRC_DIR = REPO_ROOT / "nmr_live" / "csrc"


def _python_reference_decode_nmrl(data: bytes) -> np.ndarray:
    """Decode an NMR2 container purely via the legacy Python `_decode_v2_chunk` path."""
    hdr = unpack_nmrl_header(data)
    assert hdr.klt_u is not None
    base_step = QUALITY_TIERS_V2[hdr.quality]
    subpel_scale = 4 if (hdr.flags & NMR2_FLAG_QUARTERPEL_MV) else 2
    obmc = bool(hdr.flags & NMR2_FLAG_OBMC)
    inv_w = (np.float32(1.0) / np.maximum(hdr.scales, np.float32(1e-6))).astype(np.float32, copy=False)
    means = hdr.means.copy()
    klt_u = hdr.klt_u.copy()
    klt_inv_w = np.ascontiguousarray(klt_u.T * inv_w[:, None], dtype=np.float32)
    z_hat_prev: np.ndarray | None = None
    out = np.empty((hdr.n_chunks, hdr.channels, hdr.lat_h, hdr.lat_w), dtype=np.float32)

    for t in range(hdr.n_chunks):
        off = hdr.chunk_offsets[t]
        ln = hdr.chunk_lengths[t]
        blob = data[off : off + ln]
        if blob and blob[0] in _V2_KLT_REFRESH_TAGS:
            new_means, new_klt_u = _parse_klt_refresh_header(blob, hdr.channels)
            if blob[0] == _V2_TAG_KLT_REFRESH_P and z_hat_prev is not None:
                z_hat_prev = _rotate_klt_reference(
                    z_hat_prev, means, klt_u, new_means, new_klt_u, hdr.scales
                )
            means = new_means
            klt_u = new_klt_u
            klt_inv_w = np.ascontiguousarray(klt_u.T * inv_w[:, None], dtype=np.float32)
        z_hat_cur = _decode_v2_chunk(
            blob,
            z_hat_prev,
            hdr.channels,
            hdr.lat_h,
            hdr.lat_w,
            base_step,
            subpel_scale=subpel_scale,
            obmc=obmc,
        )
        z_hat_prev = z_hat_cur
        out[t] = klt_unproject_f32_c(klt_inv_w, z_hat_cur, means=means)
    return out


def test_decode_mv8_1d_c_exact_parity() -> None:
    rng = np.random.default_rng(77)
    for shape in ((1, 1, 2), (1, 13, 2), (9, 1, 2), (6, 8, 2), (15, 20, 2)):
        dmv = rng.integers(-128, 128, size=shape, dtype=np.int8)
        got = decode_mv8_1d_c(dmv)
        exp = _decode_mv8_1d(dmv)
        assert got.dtype == np.int8
        assert np.array_equal(got, exp)


def test_all_shipped_demo_clips_bit_exact_parity_and_audit() -> None:
    demo_paths = sorted(DEMOS_DIR.glob("*.nmrl"))
    assert len(demo_paths) == 6, f"Expected 6 shipped demo clips in {DEMOS_DIR}, got {len(demo_paths)}"

    for path in demo_paths:
        data = path.read_bytes()
        hdr = unpack_nmrl_header(data)
        audit = audit_nmrl(data)
        assert sum(audit.values()) == len(data)

        ref_chunks = _python_reference_decode_nmrl(data)

        # Test both full-container init and header-only init
        for init_slice in (data, data[: hdr.payload_offset]):
            with NmrV2Decoder.from_nmrl(init_slice) as dec:
                assert dec.version == hdr.version
                assert dec.quality == hdr.quality
                assert dec.flags == hdr.flags
                assert dec.channels == hdr.channels
                assert dec.fps_num == hdr.fps_num
                assert dec.fps_den == hdr.fps_den
                assert dec.rgb_width == hdr.rgb_width
                assert dec.rgb_height == hdr.rgb_height
                assert dec.n_rgb_frames == hdr.n_rgb_frames
                assert dec.n_chunks == hdr.n_chunks
                assert dec.lat_h == hdr.lat_h
                assert dec.lat_w == hdr.lat_w
                assert dec.payload_offset == hdr.payload_offset
                assert dec.total_bytes == hdr.total_bytes

                prompt_raw = data[dec.prompt_offset : dec.prompt_offset + dec.prompt_len].decode("utf-8")
                meta_raw = data[dec.meta_offset : dec.meta_offset + dec.meta_len].decode("utf-8")
                assert prompt_raw == hdr.prompt
                assert (json.loads(meta_raw) if meta_raw else {}) == hdr.metadata

                out_buf = np.empty((hdr.channels, hdr.lat_h, hdr.lat_w), dtype=np.float32)
                for t in range(hdr.n_chunks):
                    off = dec.chunk_offset(t)
                    ln = dec.chunk_length(t)
                    assert off == hdr.chunk_offsets[t]
                    assert ln == hdr.chunk_lengths[t]
                    res = dec.decode_chunk(memoryview(data)[off : off + ln], unproject=True, out=out_buf)
                    assert res is out_buf
                    assert np.array_equal(out_buf, ref_chunks[t]), (
                        f"Bit-exact mismatch on {path.name} chunk {t}: "
                        f"max_abs_diff={float(np.max(np.abs(out_buf - ref_chunks[t])))}"
                    )

        # Also verify public unpack_nmrl matches ref bit-for-bit
        unpacked, _, _ = unpack_nmrl(data)
        for t in range(hdr.n_chunks):
            assert np.array_equal(unpacked[0, :, t, :, :], ref_chunks[t])


def test_synthetic_all_tags_0x00_through_0x07_mv_modes_rans_v2_v3_and_klt_rotation() -> None:
    rng = np.random.default_rng(2026)
    c, h, w = 16, 20, 28  # intentionally non-multiple of 8
    bh, bw = (h + 7) // 8, (w + 7) // 8
    quality = 3
    base_step = QUALITY_TIERS_V2[quality]

    frames = rng.normal(0.0, 0.8, size=(c, 10, h, w)).astype(np.float32)
    for t in range(1, 10):
        frames[:, t] = 0.85 * frames[:, t - 1] + 0.15 * rng.normal(0.0, 0.8, size=(c, h, w)).astype(np.float32)

    means = frames.mean(axis=(1, 2, 3)).astype(np.float32)
    ch_w = np.linspace(0.7, 1.3, c, dtype=np.float32)
    klt_u = fit_klt_transform(frames, means=means, ch_w=ch_w)

    blobs: list[bytes] = []
    # Chunk 0: Tag 0x00 (legacy I, 0.65x step) with legacy rANS v2 payload
    z0_klt = _project_klt_chunk(klt_u, frames[:, 0], means=means, ch_w=ch_w)
    blks0, hw = dct8_mlx(z0_klt)
    q0 = _quantize_v2_blocks(blks0, base_step * 0.65, is_i_chunk=True)
    rans_v2_0 = encode_dct_blocks_rans(q0, version=2, dc_dpcm=False)
    blob_00 = bytes([_V2_TAG_I]) + rans_v2_0
    blobs.append(blob_00)
    z_hat_prev = _decode_v2_chunk(blob_00, None, c, h, w, base_step, subpel_scale=4, obmc=True)

    # Chunk 1: Tag 0x01 (legacy P, 1D MV, legacy int8 split_flags, rANS v2)
    z1_klt = _project_klt_chunk(klt_u, frames[:, 1], means=means, ch_w=ch_w)
    mvs_8 = rng.integers(-6, 7, size=(bh, bw, 2), dtype=np.int8)
    split_flags = np.zeros((bh, bw), dtype=np.int8)
    split_flags[0, 0] = 1
    sub_deltas = rng.integers(-2, 3, size=(4, 2), dtype=np.int8)
    pred1 = mc_reconstruct_mlx(z_hat_prev, mvs_8, split_flags, sub_deltas, subpel_scale=4, obmc=True)
    blks1, _ = dct8_mlx(z1_klt - pred1)
    q1 = _quantize_v2_blocks(blks1, base_step, is_i_chunk=False)
    b_mv8 = encode_int8_rans(_encode_mv8_1d(mvs_8))
    b_sf = encode_int8_rans(split_flags)
    b_sub = encode_int8_rans(sub_deltas)
    rans_v2_1 = encode_dct_blocks_rans(q1, version=2, dc_dpcm=True)
    blob_01 = bytes([_V2_TAG_P]) + _P_CHUNK_HDR.pack(len(b_mv8), len(b_sf), len(b_sub), 4) + b_mv8 + b_sf + b_sub + rans_v2_1
    blobs.append(blob_01)
    z_hat_prev = _decode_v2_chunk(blob_01, z_hat_prev, c, h, w, base_step, subpel_scale=4, obmc=True)

    # Chunk 2: Tag 0x03 (compact P_V2, QP=1.02)
    z2_klt = _project_klt_chunk(klt_u, frames[:, 2], means=means, ch_w=ch_w)
    blob_03_102, z_hat_prev, _ = _encode_v2_p_chunk(z2_klt, z_hat_prev, base_step, step_mult=1.02, chunk_tag=_V2_TAG_P_V2)
    assert blob_03_102[0] == _V2_TAG_P_V2
    blobs.append(blob_03_102)

    # Chunk 3: Tag 0x03 with forced LONG_LEN header and 1D/2D MV toggle
    z3_klt = _project_klt_chunk(klt_u, frames[:, 3], means=means, ch_w=ch_w)
    blob_03_orig, z_hat_3, _ = _encode_v2_p_chunk(z3_klt, z_hat_prev, base_step, step_mult=1.0, chunk_tag=_V2_TAG_P_V2)
    # Repack compact header into LONG_LEN header to exercise both header sizes
    p_flags = blob_03_orig[1] | _P_V2_FLAG_LONG_LEN
    l_mv8, l_sf, l_sub, n_sub = (
        int.from_bytes(blob_03_orig[2:4], "big"),
        int.from_bytes(blob_03_orig[4:6], "big"),
        int.from_bytes(blob_03_orig[6:8], "big"),
        int.from_bytes(blob_03_orig[8:10], "big"),
    )
    blob_03_long = bytes([_V2_TAG_P_V2, p_flags]) + _P_CHUNK_HDR.pack(l_mv8, l_sf, l_sub, n_sub) + blob_03_orig[10:]
    blobs.append(blob_03_long)
    z_hat_prev = z_hat_3

    # Chunk 4: Tag 0x05 (KEY_P, QP=0.85)
    z4_klt = _project_klt_chunk(klt_u, frames[:, 4], means=means, ch_w=ch_w)
    blob_05, z_hat_prev, _ = _encode_v2_p_chunk(z4_klt, z_hat_prev, base_step, step_mult=0.85, chunk_tag=_V2_TAG_KEY_P)
    assert blob_05[0] == _V2_TAG_KEY_P
    blobs.append(blob_05)

    # Chunk 5: Tag 0x02 (MIDSTREAM_I)
    z5_klt = _project_klt_chunk(klt_u, frames[:, 5], means=means, ch_w=ch_w)
    blob_02, z_hat_prev = _encode_v2_chunk(z5_klt, None, base_step, is_i=True, same_qp_i=True)
    assert blob_02[0] == _V2_TAG_MIDSTREAM_I
    blobs.append(blob_02)

    # Chunk 6: Tag 0x04 (MIDSTREAM_I_FINE)
    z6_klt = _project_klt_chunk(klt_u, frames[:, 6], means=means, ch_w=ch_w)
    blob_04, z_hat_prev = _encode_v2_chunk(z6_klt, None, base_step, is_i=True, fine_midstream_i=True)
    assert blob_04[0] == _V2_TAG_MIDSTREAM_I_FINE
    blobs.append(blob_04)

    # Chunk 7: Tag 0x06 (KLT_REFRESH_I) with a rotated basis
    frames_rot = frames[:, 7:] * 1.4 + 0.5
    new_means_1 = frames_rot.mean(axis=(1, 2, 3)).astype(np.float32)
    new_klt_1 = fit_klt_transform(frames_rot, means=new_means_1, ch_w=ch_w)
    z7_klt = _project_klt_chunk(new_klt_1, frames_rot[:, 0], means=new_means_1, ch_w=ch_w)
    blob_06, z_hat_prev = _encode_v2_klt_refresh_chunk(z7_klt, new_means_1, new_klt_1, base_step)
    assert blob_06[0] == _V2_TAG_KLT_REFRESH_I
    blobs.append(blob_06)

    # Chunk 8: Tag 0x07 (KLT_REFRESH_P) rotating z_hat_prev from basis 1 to basis 2
    new_means_2 = (new_means_1 + rng.normal(0.0, 0.3, size=(c,))).astype(np.float32)
    new_klt_2 = fit_klt_transform(frames_rot[:, 1:] + 0.2, means=new_means_2, ch_w=ch_w)
    z_hat_prev_rot = _rotate_klt_reference(z_hat_prev, new_means_1, new_klt_1, new_means_2, new_klt_2, ch_w)
    z8_klt = _project_klt_chunk(new_klt_2, frames_rot[:, 1], means=new_means_2, ch_w=ch_w)
    cand_p, z_hat_prev, _ = _encode_v2_p_chunk(z8_klt, z_hat_prev_rot, base_step, step_mult=0.75, chunk_tag=_V2_TAG_KEY_P)
    blob_07 = (
        bytes([_V2_TAG_KLT_REFRESH_P])
        + new_means_2.astype("<f4").tobytes()
        + new_klt_2.astype("<f4").tobytes()
        + cand_p[1:]
    )
    blobs.append(blob_07)

    # Chunk 9: Regular P after KLT_REFRESH_P (verifies active basis persisted)
    z9_klt = _project_klt_chunk(new_klt_2, frames_rot[:, 2], means=new_means_2, ch_w=ch_w)
    blob_09, z_hat_prev, _ = _encode_v2_p_chunk(z9_klt, z_hat_prev, base_step, step_mult=1.02, chunk_tag=_V2_TAG_P_V2)
    blobs.append(blob_09)

    data = _assemble_nmr2_container(
        quality=quality,
        channels=c,
        fps_num=16,
        fps_den=1,
        rgb_w=w * 8,
        rgb_h=h * 8,
        n_rgb_frames=37,
        lat_h=h,
        lat_w=w,
        prompt="all-tags-test",
        metadata={"tags": list(range(8))},
        means=means,
        ch_w=ch_w,
        klt_u=klt_u,
        chunk_blobs=blobs,
    )
    audit = audit_nmrl(data)
    assert sum(audit.values()) == len(data)

    ref_chunks = _python_reference_decode_nmrl(data)
    with NmrV2Decoder.from_nmrl(data) as dec:
        assert dec.n_chunks == 10
        assert (dec.flags & NMR2_FLAG_MIDSTREAM_INTRA) != 0
        assert (dec.flags & NMR2_FLAG_COMPACT_MOTION) != 0
        assert (dec.flags & NMR2_FLAG_QUARTERPEL_MV) != 0
        assert (dec.flags & NMR2_FLAG_ADAPTIVE_KLT) != 0
        assert (dec.flags & NMR2_FLAG_OBMC) != 0

        for t in range(dec.n_chunks):
            off = dec.chunk_offset(t)
            ln = dec.chunk_length(t)
            got = dec.decode_chunk(data[off : off + ln], unproject=True)
            assert got is not None
            assert np.array_equal(got, ref_chunks[t]), (
                f"Mismatch at chunk {t} (tag=0x{data[off]:02x}): "
                f"max_abs_diff={float(np.max(np.abs(got - ref_chunks[t])))}"
            )

        # Test reset() back to initial header basis and replay
        dec.reset()
        assert dec.z_hat_prev is None
        assert np.array_equal(dec.means, means)
        assert np.array_equal(dec.klt_u, klt_u)
        for t in range(dec.n_chunks):
            off = dec.chunk_offset(t)
            ln = dec.chunk_length(t)
            got = dec.decode_chunk(data[off : off + ln], unproject=True)
            assert got is not None
            assert np.array_equal(got, ref_chunks[t])

        # Test reset(custom_means, custom_klt_u) + seek to midstream intra chunk 5
        dec.reset(means, klt_u)
        for t in range(5, dec.n_chunks):
            off = dec.chunk_offset(t)
            ln = dec.chunk_length(t)
            got = dec.decode_chunk(data[off : off + ln], unproject=(t >= 7))
            if t < 7:
                assert got is None
            else:
                assert got is not None
                assert np.array_equal(got, ref_chunks[t])

    # Verify iter_nmrl_chunks seek parity
    seeked = list(iter_nmrl_chunks(data, start_chunk=7))
    assert [idx for idx, _ in seeked] == [7, 8, 9]
    for idx, arr in seeked:
        assert np.array_equal(arr[0], ref_chunks[idx])


def test_nmr_decoder_error_handling() -> None:
    # Truncated / bad headers
    with pytest.raises(ValueError):
        NmrV2Decoder.from_nmrl(b"")
    with pytest.raises(ValueError):
        NmrV2Decoder.from_nmrl(b"NMR1" + b"\x00" * 40)
    with pytest.raises(ValueError):
        NmrV2Decoder.from_nmrl(b"NMR2" + bytes([2, 9, 0, 16]) + b"\x00" * 30)  # invalid quality=9
    with pytest.raises(ValueError):
        NmrV2Decoder.from_live_init(b"\x02\x03\x10\x00")  # truncated live init

    rng = np.random.default_rng(11)
    f0 = rng.normal(0.0, 0.5, size=(1, 16, 1, 16, 16)).astype(np.float32)
    f1 = f0 * 0.95 + rng.normal(0.0, 0.05, size=(1, 16, 1, 16, 16)).astype(np.float32)
    lat = np.concatenate([f0, f1], axis=2)
    blob = pack_nmrl(lat, rgb_size=(128, 128), n_rgb_frames=5, quality=3)
    # Truncated container body
    with pytest.raises(ValueError):
        NmrV2Decoder.from_nmrl(blob[:-1])

    with NmrV2Decoder.from_nmrl(blob) as dec:
        # P-chunk before any I-chunk must fail
        off1, ln1 = dec.chunk_offset(1), dec.chunk_length(1)
        assert blob[off1] in (_V2_TAG_P_V2, _V2_TAG_KEY_P)
        with pytest.raises(ValueError):
            dec.decode_chunk(blob[off1 : off1 + ln1])
        # Unknown tag must fail
        with pytest.raises(ValueError):
            dec.decode_chunk(b"\xfe\x00\x00")
        # Decode chunk 0 cleanly
        off0, ln0 = dec.chunk_offset(0), dec.chunk_length(0)
        dec.decode_chunk(blob[off0 : off0 + ln0])
        # Reserved QP bits in compact P-chunk must fail
        p_bytes = bytearray(blob[off1 : off1 + ln1])
        if p_bytes[0] in (_V2_TAG_P_V2, _V2_TAG_KEY_P):
            p_bytes[1] = (p_bytes[1] & ~0x0C) | _P_V2_FLAG_QP_RESERVED
            with pytest.raises(ValueError):
                dec.decode_chunk(bytes(p_bytes))
        # Out-of-range chunk index
        with pytest.raises(IndexError):
            dec.chunk_offset(99)
        with pytest.raises(IndexError):
            dec.chunk_length(-1)

        # Non-finite floats in KLT_REFRESH_I (0x06) and KLT_REFRESH_P (0x07) must fail
        # without corrupting the active decoder basis.
        hdr_blob = unpack_nmrl_header(blob)
        assert hdr_blob.klt_u is not None
        for bad_val in (np.float32(np.nan), np.float32(np.inf), np.float32(-np.inf)):
            bad_means = hdr_blob.means.copy()
            bad_means[0] = bad_val
            bad_klt_i = (
                bytes([_V2_TAG_KLT_REFRESH_I])
                + bad_means.astype("<f4").tobytes()
                + hdr_blob.klt_u.astype("<f4").tobytes()
                + blob[off0 + 1 : off0 + ln0]
            )
            with pytest.raises(ValueError):
                dec.decode_chunk(bad_klt_i)

            bad_klt_u = hdr_blob.klt_u.copy()
            bad_klt_u[0, 0] = bad_val
            bad_klt_p = (
                bytes([_V2_TAG_KLT_REFRESH_P])
                + hdr_blob.means.astype("<f4").tobytes()
                + bad_klt_u.astype("<f4").tobytes()
                + blob[off1 + 1 : off1 + ln1]
            )
            with pytest.raises(ValueError):
                dec.decode_chunk(bad_klt_p)

        # Decoder state remains valid after rejected KLT refresh chunks
        dec.decode_chunk(blob[off1 : off1 + ln1])

    # Unsupported header flags (> 31) must be rejected by nmr_decoder_init and nmr_decoder_init_live
    for bad_flags in (32, 0xFF):
        bad_hdr = bytearray(blob)
        bad_hdr[6] = bad_flags
        with pytest.raises(ValueError):
            NmrV2Decoder.from_nmrl(bytes(bad_hdr))

        packer_bad = Nmr2LivePacker(rgb_size=(128, 128), quality=3)
        packer_bad.push_chunk(f0)
        bad_live = bytearray(packer_bad.stream_init_bytes())
        bad_live[3] = bad_flags
        with pytest.raises(ValueError):
            NmrV2Decoder.from_live_init(bytes(bad_live))

    # Non-finite floats in header means, scales, or klt_u must be rejected
    hdr_blob = unpack_nmrl_header(blob)
    assert hdr_blob.klt_u is not None
    c_hdr = hdr_blob.channels
    means_off = 30 + len(hdr_blob.prompt.encode("utf-8")) + len(
        blob[30 + len(hdr_blob.prompt.encode("utf-8")) : hdr_blob.payload_offset - 4 * (c_hdr * (c_hdr + 2) + hdr_blob.n_chunks)]
    )
    scales_off = means_off + c_hdr * 4
    klt_off = scales_off + c_hdr * 4
    for field_off in (means_off, scales_off, klt_off):
        for bad_val in (np.float32(np.nan), np.float32(np.inf), np.float32(-np.inf)):
            bad_blob = bytearray(blob)
            bad_blob[field_off : field_off + 4] = np.asarray([bad_val], dtype="<f4").tobytes()
            with pytest.raises(ValueError):
                NmrV2Decoder.from_nmrl(bytes(bad_blob))


@pytest.mark.skipif(sys.platform != "linux", reason="--wrap=malloc linker check requires GNU/LLD ld on Linux")
def test_nmr_decoder_decode_chunk_zero_heap_allocations(tmp_path: Path) -> None:
    """Verify nmr_decoder_decode_chunk performs zero malloc/calloc/realloc calls on I, P, and KLT-refresh-P chunks."""
    rng = np.random.default_rng(42)
    c, h, w = 16, 24, 32
    packer = Nmr2LivePacker(rgb_size=(w * 8, h * 8), quality=3)
    f0 = rng.normal(0.0, 0.7, size=(1, c, 1, h, w)).astype(np.float32)
    f1 = f0 * 0.9 + rng.normal(0.0, 0.15, size=(1, c, 1, h, w)).astype(np.float32)
    f2 = f1 * 0.85 + 0.4 + rng.normal(0.0, 0.15, size=(1, c, 1, h, w)).astype(np.float32)
    b0 = packer.push_chunk(f0)
    b1 = packer.push_chunk(f1)
    b2 = packer.push_chunk(f2, force_klt_refresh=True)
    init_bytes = packer.stream_init_bytes()

    # Verify live unpacker parity first
    unpacker = Nmr2LiveUnpacker(init_bytes)
    _ = unpacker.decode_chunk(b0)
    _ = unpacker.decode_chunk(b1)
    _ = unpacker.decode_chunk(b2)

    init_file = tmp_path / "init.bin"
    c0_file = tmp_path / "c0.bin"
    c1_file = tmp_path / "c1.bin"
    c2_file = tmp_path / "c2.bin"
    init_file.write_bytes(init_bytes)
    c0_file.write_bytes(b0)
    c1_file.write_bytes(b1)
    c2_file.write_bytes(b2)

    harness = tmp_path / "zero_malloc_harness.c"
    exe = tmp_path / "zero_malloc_harness"
    harness.write_text(
        '#include "nmr_common.h"\n'
        "#include <stdio.h>\n"
        "extern void *__real_malloc(size_t n);\n"
        "extern void *__real_calloc(size_t nmemb, size_t size);\n"
        "extern void *__real_realloc(void *ptr, size_t size);\n"
        "static int g_track = 0;\n"
        "static int g_alloc_calls = 0;\n"
        "void *__wrap_malloc(size_t n) { if (g_track) g_alloc_calls++; return __real_malloc(n); }\n"
        "void *__wrap_calloc(size_t a, size_t b) { if (g_track) g_alloc_calls++; return __real_calloc(a, b); }\n"
        "void *__wrap_realloc(void *p, size_t n) { if (g_track) g_alloc_calls++; return __real_realloc(p, n); }\n"
        "static uint8_t *read_all(const char *path, int32_t *out_len) {\n"
        '    FILE *f = fopen(path, "rb");\n'
        "    if (!f) return NULL;\n"
        "    fseek(f, 0, SEEK_END);\n"
        "    long sz = ftell(f);\n"
        "    fseek(f, 0, SEEK_SET);\n"
        "    uint8_t *buf = (uint8_t *)__real_malloc((size_t)sz);\n"
        "    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); return NULL; }\n"
        "    fclose(f);\n"
        "    *out_len = (int32_t)sz;\n"
        "    return buf;\n"
        "}\n"
        "int main(int argc, char **argv) {\n"
        "    if (argc != 5) return 2;\n"
        "    int32_t l_init = 0, l0 = 0, l1 = 0, l2 = 0;\n"
        "    uint8_t *init_b = read_all(argv[1], &l_init);\n"
        "    uint8_t *c0 = read_all(argv[2], &l0);\n"
        "    uint8_t *c1 = read_all(argv[3], &l1);\n"
        "    uint8_t *c2 = read_all(argv[4], &l2);\n"
        "    nmr_decoder_t *dec = nmr_decoder_init_live(init_b, l_init);\n"
        "    if (!dec) return 3;\n"
        "    nmr_header_info_t info;\n"
        "    if (nmr_decoder_get_header_info(dec, &info) != 0) return 6;\n"
        "    int32_t ch = info.channels;\n"
        "    int32_t lh = info.lat_h;\n"
        "    int32_t lw = info.lat_w;\n"
        "    float *out = (float *)__real_malloc((size_t)ch * (size_t)lh * (size_t)lw * sizeof(float));\n"
        "    g_alloc_calls = 0;\n"
        "    g_track = 1;\n"
        "    int32_t r0 = nmr_decoder_decode_chunk(dec, c0, l0, 1, out);\n"
        "    int32_t r1 = nmr_decoder_decode_chunk(dec, c1, l1, 1, out);\n"
        "    int32_t r2 = nmr_decoder_decode_chunk(dec, c2, l2, 1, out);\n"
        "    g_track = 0;\n"
        "    if (r0 != 0 || r1 != 0 || r2 != 0) {\n"
        '        fprintf(stderr, "decode failed: %d %d %d\\n", r0, r1, r2);\n'
        "        return 4;\n"
        "    }\n"
        "    if (g_alloc_calls != 0) {\n"
        '        fprintf(stderr, "unexpected heap allocations during decode: %d\\n", g_alloc_calls);\n'
        "        return 5;\n"
        "    }\n"
        "    nmr_decoder_destroy(dec);\n"
        "    free(out); free(init_b); free(c0); free(c1); free(c2);\n"
        "    return 0;\n"
        "}\n",
        encoding="utf-8",
    )

    dec_sources = [str(p) for p in wasm32_decoder_sources()]
    cmd = [
        "gcc",
        "-std=c99",
        "-O2",
        "-DNMR_DECODER_ONLY=1",
        f"-I{CSRC_DIR}",
        str(harness),
        *dec_sources,
        "-Wl,--wrap=malloc",
        "-Wl,--wrap=calloc",
        "-Wl,--wrap=realloc",
        "-pthread",
        "-lm",
        "-o",
        str(exe),
    ]
    subprocess.run(cmd, check=True)
    proc = subprocess.run(
        [str(exe), str(init_file), str(c0_file), str(c1_file), str(c2_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Zero-malloc check failed (rc={proc.returncode}): {proc.stderr}"


def test_decoder_exposes_decoded_mvs_and_live_parity() -> None:
    from nmr_live.codec import unpack_nmrl_with_motion
    from nmr_live.rans import ChunkMotionField

    rng = np.random.default_rng(202611)
    c, h, w = 16, 32, 48
    y, x = np.mgrid[0 : 2 * np.pi : 32j, 0 : 2 * np.pi : 48j].astype(np.float32)
    phase = (np.arange(c, dtype=np.float32) * 0.35)[:, None, None]

    # Smooth horizontal translation (2 latent px per chunk) followed by a hard scene cut
    frames = []
    for t in range(4):
        shift = 0.25 * t
        frames.append(np.sin(2.0 * x - shift + phase) * np.cos(1.5 * y + phase))
    # Hard scene cut at chunk 4 -> forces midstream intra chunk (None MV)
    frames.append(rng.normal(0.0, 2.0, size=(c, h, w)).astype(np.float32))
    frames.append(frames[-1] + rng.normal(0.0, 0.02, size=(c, h, w)).astype(np.float32))

    packer = Nmr2LivePacker(rgb_size=(w * 8, h * 8), fps_num=16, quality=4, prompt="mc-slerp-mv-test")
    blobs = [packer.push_chunk(f) for f in frames]
    init_bytes = packer.stream_init_bytes()
    container = packer.finalize_nmrl()

    z_off, hdr, audit, motions = unpack_nmrl_with_motion(container)
    assert sum(audit.values()) == len(container)
    assert len(motions) == hdr.n_chunks
    assert motions[0] is None  # chunk 0 is always intra
    assert any(isinstance(m, ChunkMotionField) for m in motions[1:])

    live = Nmr2LiveUnpacker(init_bytes)
    for t, blob in enumerate(blobs):
        z_live = live.decode_chunk(blob, capture_motion=True)
        assert np.array_equal(z_live[0, :, 0], z_off[0, :, t])
        live_mv = live.last_motion_field()
        if motions[t] is None:
            assert live_mv is None
        else:
            assert live_mv is not None
            assert live_mv.subpel_scale == motions[t].subpel_scale == 4
            assert live_mv.obmc == motions[t].obmc is True
            assert np.array_equal(live_mv.mvs_8, motions[t].mvs_8)
            assert np.array_equal(live_mv.split_flags, motions[t].split_flags)
            assert np.array_equal(live_mv.sub_deltas, motions[t].sub_deltas)
            assert 0 < live_mv.nbytes < 2048


def test_mc_slerp_translation_gain_occlusion_and_fallbacks() -> None:
    from nmr_live.metrics import weighted_latent_mse_psnr
    from nmr_live.rans import ChunkMotionField, mc_slerp_f32_c, slerp_f32_c
    from nmr_live.runtime import interpolate_latents, slerp_latent_pair

    c, h, w = 16, 32, 48
    bh, bw = (h + 7) // 8, (w + 7) // 8
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    phase = (np.arange(c, dtype=np.float32) * 0.4)[:, None, None]

    def _scene(dx: float, dy: float) -> np.ndarray:
        return (
            np.sin(0.35 * (x - dx) + phase) * np.cos(0.30 * (y - dy) - phase)
            + 0.5 * np.cos(0.65 * (x - dx) - 0.45 * (y - dy) + phase)
        ).astype(np.float32)

    # Pure translation: object moves (+4, +2) latent pixels from t=0 to t=1.
    # In backward-gather convention z_1(x, y) = z_0(x - 4, y - 2), so mv = (-2, -4) px = (-8, -16) quarter-pel.
    z0 = _scene(0.0, 0.0)
    z1 = _scene(4.0, 2.0)
    mvs_8 = np.empty((bh, bw, 2), dtype=np.int8)
    mvs_8[:, :, 0] = -8
    mvs_8[:, :, 1] = -16
    split_flags = np.zeros((bh, bw), dtype=np.int8)
    sub_deltas = np.zeros((0, 2), dtype=np.int8)
    mv = ChunkMotionField(mvs_8=mvs_8, split_flags=split_flags, sub_deltas=sub_deltas, subpel_scale=4, obmc=True)

    for alpha in (0.25, 0.5, 0.75):
        gt = _scene(4.0 * alpha, 2.0 * alpha)
        pred_lerp = (1.0 - alpha) * z0 + alpha * z1
        pred_slerp = slerp_latent_pair(z0, z1, alpha, channel_axis=0)
        pred_mc = mc_slerp_f32_c(z0, z1, alpha, mv, obmc=True)
        # Crop 4px border so clamping at frame edge does not dominate translation metric
        sl = (slice(None), None, slice(4, -4), slice(4, -4))
        _, psnr_lerp = weighted_latent_mse_psnr(gt[sl], pred_lerp[sl])
        _, psnr_slerp = weighted_latent_mse_psnr(gt[sl], pred_slerp[sl])
        _, psnr_mc = weighted_latent_mse_psnr(gt[sl], pred_mc[sl])
        assert psnr_mc > psnr_slerp + 10.0, f"alpha={alpha}: MC-SLERP ({psnr_mc:.2f}) must crush SLERP ({psnr_slerp:.2f})"
        assert psnr_mc > psnr_lerp + 10.0, f"alpha={alpha}: MC-SLERP ({psnr_mc:.2f}) must crush LERP ({psnr_lerp:.2f})"

    # 1. Intra fallback (motion=None) and zero-MV fallback match C99 SLERP bit-for-bit
    zero_mv = ChunkMotionField(
        mvs_8=np.zeros((bh, bw, 2), dtype=np.int8),
        split_flags=np.zeros((bh, bw), dtype=np.int8),
        sub_deltas=np.zeros((0, 2), dtype=np.int8),
        subpel_scale=4,
        obmc=True,
    )
    ref_slerp = slerp_f32_c(z0, z1, 0.5)
    assert np.array_equal(mc_slerp_f32_c(z0, z1, 0.5, None), ref_slerp)
    assert np.array_equal(mc_slerp_f32_c(z0, z1, 0.5, zero_mv), ref_slerp)

    # 2. Occlusion fallback: if frames are identical (a == b) yet a bad MV is given,
    # err_unw == 0 < err_mc so occlusion weight w_mc == 0 and output recovers exact a == b!
    bad_mv_out = mc_slerp_f32_c(z0, z0, 0.5, mv, obmc=True)
    assert float(np.max(np.abs(bad_mv_out - z0))) < 1e-5

    # 3. interpolate_latents supports 2x and 4x across lerp, slerp, mc-slerp
    pair = np.stack([z0, z1], axis=1)[None]
    for mode in ("lerp", "slerp", "mc-slerp"):
        out2 = interpolate_latents(pair, factor=2, mode=mode, motions=[None, mv])
        out4 = interpolate_latents(pair, factor=4, mode=mode, motions=[None, mv])
        assert out2.shape == (1, c, 3, h, w)
        assert out4.shape == (1, c, 5, h, w)
        assert np.array_equal(out2[:, :, 0], pair[:, :, 0])
        assert np.array_equal(out2[:, :, 2], pair[:, :, 1])
        assert np.array_equal(out4[:, :, 0], pair[:, :, 0])
        assert np.array_equal(out4[:, :, 4], pair[:, :, 1])
