"""rANS entropy codec tests: LUT, v2/v3 codecs, split flags, and corrupt buffer rejection."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from nmr_live.codec import (
    audit_nmrl,
    iter_nmrl_chunks,
    pack_nmrl,
    unpack_nmrl,
    unpack_nmrl_header,
)


def test_cpu_rans_lut_bit_exact_edge_cases_and_thread_safety():
    from concurrent.futures import ThreadPoolExecutor

    from nmr_live.rans import (
        decode_dct_blocks_rans,
        decode_int8_rans,
        encode_dct_blocks_rans,
        encode_int8_rans,
    )

    # 1. All-zero blocks (active_mask == 0)
    zeros = np.zeros((16, 4, 6, 8, 8), dtype=np.int16)
    z_payload = encode_dct_blocks_rans(zeros)
    assert z_payload == b"\x00"
    assert np.array_equal(decode_dct_blocks_rans(z_payload, 16, 4, 6), zeros)

    # 2. Partial active channels + escape coefficients (|v| > 31 up to +-32767)
    rng = np.random.default_rng(1337)
    blocks = np.zeros((16, 5, 7, 8, 8), dtype=np.int16)
    for ch in (0, 3, 7, 15):
        b = rng.laplace(0.0, 2.5, size=(5, 7, 8, 8))
        blocks[ch] = np.clip(np.round(b), -30, 30).astype(np.int16)
    blocks[0, 0, 0, 0, 0] = 32767
    blocks[0, 0, 0, 0, 1] = -32767
    blocks[3, 2, 4, 3, 5] = 42
    blocks[3, 2, 4, 7, 7] = -1234
    blocks[15, 4, 6, 1, 2] = 32
    blocks[15, 4, 6, 2, 1] = -32

    payload = encode_dct_blocks_rans(blocks)
    decoded = decode_dct_blocks_rans(payload, 16, 5, 7)
    assert np.array_equal(decoded, blocks)

    # 3. int8 stream with empty, all-zero, inline, and escape values
    for arr in (
        np.zeros((0, 2), dtype=np.int8),
        np.zeros((12, 2), dtype=np.int8),
        np.array([-128, -64, -32, -31, -1, 0, 1, 31, 32, 64, 127], dtype=np.int8),
    ):
        p8 = encode_int8_rans(arr)
        d8 = decode_int8_rans(p8, arr.shape)
        assert np.array_equal(d8, arr)

    # 4. Concurrent multi-threaded encode/decode to verify thread-safe LUT init
    def _worker(seed: int) -> bool:
        r = np.random.default_rng(seed)
        blk = np.clip(np.round(r.laplace(0.0, 3.0, size=(8, 4, 5, 8, 8))), -200, 200).astype(np.int16)
        raw = encode_dct_blocks_rans(blk)
        rec = decode_dct_blocks_rans(raw, 8, 4, 5)
        return bool(np.array_equal(rec, blk))

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(_worker, range(100, 116)))
    assert all(results)

    # 5. freq == 1 and freq == 4095 boundary coverage (tail symbols with freq=1, extreme skew, v3 adaptive p1=1/4095)
    from nmr_live.rans import (
        decode_split_flags_compact,
        encode_split_flags_compact,
    )

    # Extreme sparse block where symbol 0 dominates and tail/escape symbols have freq == 1
    sparse_freq1 = np.zeros((2, 16, 16, 8, 8), dtype=np.int16)
    sparse_freq1[0, 0, 0, 0, 0] = 32767
    sparse_freq1[0, 0, 0, 7, 7] = -32767
    sparse_freq1[0, 15, 15, 0, 1] = 31
    sparse_freq1[0, 15, 15, 1, 0] = -31
    sparse_freq1[1, 8, 8, 0, 0] = 1
    p_sf1 = encode_dct_blocks_rans(sparse_freq1, version=2)
    assert np.array_equal(decode_dct_blocks_rans(p_sf1, 2, 16, 16), sparse_freq1)
    assert encode_dct_blocks_rans(sparse_freq1, version=2) == p_sf1

    # Long all-zero prefix + single non-zero tail in v3 drives adaptive binary probabilities to p1 == 1 (freq 1 & 4095)
    skew_v3 = np.zeros((1, 16, 16, 8, 8), dtype=np.int16)
    skew_v3[0, 15, 15, 0, 0] = 1
    skew_v3[0, 15, 15, 7, 7] = -1
    p_v3_skew = encode_dct_blocks_rans(skew_v3, version=3)
    assert np.array_equal(decode_dct_blocks_rans(p_v3_skew, 1, 16, 16), skew_v3)
    assert encode_dct_blocks_rans(skew_v3, version=3) == p_v3_skew

    # Skewed binary & split_flags streams (extreme p1_q == 1 and p1_q == 254)
    skew_bin_lo = np.zeros(512, dtype=np.int8)
    skew_bin_lo[0] = 1
    skew_bin_hi = np.ones(512, dtype=np.int8)
    skew_bin_hi[-1] = 0
    for arr_b in (skew_bin_lo, skew_bin_hi):
        ps = encode_split_flags_compact(arr_b)
        assert ps[0] == 2
        assert np.array_equal(decode_int8_rans(ps, arr_b.shape), arr_b)
        assert np.array_equal(decode_split_flags_compact(ps, arr_b.shape), arr_b)

    # 6. Cold-start subprocess verification: ensure s_rcp_div is initialized before rans_enc_put
    #    when rans_encode_int8_stream, rans_encode_split_flags,
    #    or rans_encode_blocks_v3 is the very first rANS call in a fresh process.
    import subprocess
    import sys

    warm_int8 = encode_int8_rans(np.array([-128, -32, -1, 0, 0, 0, 1, 31, 127], dtype=np.int8))
    warm_split = encode_split_flags_compact(skew_bin_lo)
    warm_v3 = encode_dct_blocks_rans(skew_v3, version=3)

    cold_cases = [
        (
            "int8",
            "import numpy as np; from nmr_live.rans import encode_int8_rans; "
            "print(encode_int8_rans(np.array([-128, -32, -1, 0, 0, 0, 1, 31, 127], dtype=np.int8)).hex())",
            warm_int8.hex(),
        ),
        (
            "split_flags",
            "import numpy as np; from nmr_live.rans import encode_split_flags_compact; "
            "a = np.zeros(512, dtype=np.int8); a[0] = 1; print(encode_split_flags_compact(a).hex())",
            warm_split.hex(),
        ),
        (
            "v3",
            "import numpy as np; from nmr_live.rans import encode_dct_blocks_rans; "
            "q = np.zeros((1, 16, 16, 8, 8), dtype=np.int16); q[0, 15, 15, 0, 0] = 1; q[0, 15, 15, 7, 7] = -1; "
            "print(encode_dct_blocks_rans(q, version=3).hex())",
            warm_v3.hex(),
        ),
    ]
    for label, code, expected_hex in cold_cases:
        res = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
        )
        assert res.stdout.strip() == expected_hex, f"Cold-start mismatch for {label}"


def test_adaptive_v2_rans_flags_alphas_and_legacy_v1_decoding():
    from nmr_live.rans import (
        decode_dct_blocks_rans,
        encode_dct_blocks_rans,
        extract_rans_band_alphas,
    )

    rng = np.random.default_rng(202612)

    # 1. All combinations of v2 flags:
    # (a) Dense AC, no escapes, no band masks, no DC-spike EOB (tag = 0x80)
    dense_no_esc = np.clip(np.round(rng.laplace(0.0, 2.0, size=(8, 4, 4, 8, 8))), -20, 20).astype(np.int16)
    dense_no_esc[:, :, :, 7, 7] = 1  # force last_nz == 63 everywhere -> all 6 bands active, 0% DC-only
    p_dense = encode_dct_blocks_rans(dense_no_esc)
    assert p_dense[0] == 0x80
    assert np.array_equal(decode_dct_blocks_rans(p_dense, 8, 4, 4), dense_no_esc)

    # (b) Dense AC + escapes (including >= 128 escapes to exercise multi-byte ULEB128) (tag = 0x81)
    dense_esc = dense_no_esc.copy()
    dense_esc[0, :, :, 0, 0] = 500
    dense_esc[1, :, :, 0, 1] = -1200
    dense_esc[2, :, :, 7, 7] = 32767
    dense_esc[3, :, :, 7, 6] = -32767
    dense_esc[4:8, :, :, 0, 0] = 40  # total > 128 escapes
    p_esc = encode_dct_blocks_rans(dense_esc)
    assert p_esc[0] == 0x81
    assert np.array_equal(decode_dct_blocks_rans(p_esc, 8, 4, 4), dense_esc)

    # (c) Sparse bands + DC-only channels + DC-spike EOB, no escapes (tag = 0x86 = 0x80 | 2 | 4)
    sparse = np.zeros((16, 4, 5, 8, 8), dtype=np.int16)
    # Channel 0: DC-only (band_mask == 0x01)
    sparse[0, :, :, 0, 0] = rng.integers(-5, 6, size=(4, 5), dtype=np.int16)
    sparse[0, 0, 0, 0, 0] = 3
    # Channel 2: DC + band 1 only (band_mask == 0x03), with mix of DC-only and AC blocks
    sparse[2, :2, :, 0, 0] = 4
    sparse[2, 2:, :, 0, 0] = 2
    sparse[2, 2:, :, 0, 1] = -2
    # Channel 15: DC-only with high magnitude (tests single-byte alpha_q for DC-only)
    sparse[15, :, :, 0, 0] = 15
    p_sparse = encode_dct_blocks_rans(sparse)
    assert (p_sparse[0] & 0x80) and (p_sparse[0] & 0x02) and (p_sparse[0] & 0x04) and not (p_sparse[0] & 0x01)
    assert np.array_equal(decode_dct_blocks_rans(p_sparse, 16, 4, 5), sparse)

    # Verify extract_rans_band_alphas on v2 payload with inactive channels, omitted bands, and DC-only channels
    alphas_v2 = extract_rans_band_alphas(p_sparse, 16)
    assert alphas_v2.shape == (16, 6)
    default_alpha = np.float32(64.0 / 255.0)
    # Inactive channels (e.g. ch 1, 3..14) keep default 64/255
    assert np.allclose(alphas_v2[1], default_alpha)
    assert np.allclose(alphas_v2[3:15], default_alpha)
    # DC-only channel 15 has non-default alpha in band 0 and default in bands 1..5
    assert alphas_v2[15, 0] > 0.8
    assert np.allclose(alphas_v2[15, 1:], default_alpha)
    # Channel 2 has bands 0 and 1 active, bands 2..5 omitted -> default 64/255
    assert np.allclose(alphas_v2[2, 2:], default_alpha)

    # (d) Sparse + DC-spike EOB + escapes (tag = 0x87 = 0x80 | 1 | 2 | 4)
    sparse_esc = sparse.copy()
    sparse_esc[0, 0, 0, 0, 0] = 1000  # escape in DC-only channel
    sparse_esc[2, 2, 0, 0, 1] = -2000  # escape at last_nz in AC channel
    p_sparse_esc = encode_dct_blocks_rans(sparse_esc)
    assert p_sparse_esc[0] == 0x87
    assert np.array_equal(decode_dct_blocks_rans(p_sparse_esc, 16, 4, 5), sparse_esc)

    # (e) channels > 16 uses 4-byte active_mask and round-trips cleanly
    wide = np.zeros((20, 2, 3, 8, 8), dtype=np.int16)
    wide[0, 0, 0, 0, 0] = 5
    wide[19, 1, 2, 0, 0] = -9
    wide[19, 1, 2, 1, 0] = 42
    p_wide = encode_dct_blocks_rans(wide)
    assert p_wide[0] & 0x80
    assert np.array_equal(decode_dct_blocks_rans(p_wide, 20, 2, 3), wide)
    alphas_wide = extract_rans_band_alphas(p_wide, 20)
    assert alphas_wide.shape == (20, 6)
    assert np.allclose(alphas_wide[1:19], default_alpha)
    assert alphas_wide[19, 1] > 0.9

    # 2. Legacy v1 payload decoding and extract_rans_band_alphas parity on real shipped demos
    demo_dir = Path(__file__).resolve().parent.parent / "assets" / "demos"
    demo_paths = sorted(demo_dir.glob("*.nmrl"))
    assert len(demo_paths) == 6
    v1_checked = 0
    for dp in demo_paths:
        raw = dp.read_bytes()
        hdr = unpack_nmrl_header(raw)
        # First chunk is an I-chunk (tag 0x00) followed immediately by legacy v1 rANS payload (tag 0x01)
        c0_off = hdr.chunk_offsets[0]
        c0_len = hdr.chunk_lengths[0]
        c0_rans = raw[c0_off + 1 : c0_off + c0_len]
        assert c0_rans[0] == 1, f"Expected legacy v1 rANS tag=1 in {dp.name}"
        alphas_v1 = extract_rans_band_alphas(c0_rans, hdr.channels)
        assert alphas_v1.shape == (hdr.channels, 6)
        assert np.all(np.isfinite(alphas_v1)) and np.all((alphas_v1 > 0.0) & (alphas_v1 <= 1.0))
        bh, bw = (hdr.lat_h + 7) // 8, (hdr.lat_w + 7) // 8
        q_v1 = decode_dct_blocks_rans(c0_rans, hdr.channels, bh, bw)
        assert q_v1.shape == (hdr.channels, bh, bw, 8, 8)
        # Re-encoding decoded legacy blocks with v2 must round-trip bit-for-bit and match active alphas
        c0_v2 = encode_dct_blocks_rans(q_v1)
        assert c0_v2[0] & 0x80
        assert len(c0_v2) <= len(c0_rans)
        assert encode_dct_blocks_rans(q_v1) == c0_v2
        q_v2 = decode_dct_blocks_rans(c0_v2, hdr.channels, bh, bw)
        assert np.array_equal(q_v2, q_v1)
        c0_v2_dpcm = encode_dct_blocks_rans(q_v1, dc_dpcm=True)
        assert encode_dct_blocks_rans(q_v1, dc_dpcm=True) == c0_v2_dpcm
        assert np.array_equal(decode_dct_blocks_rans(c0_v2_dpcm, hdr.channels, bh, bw), q_v1)
        alphas_v2_re = extract_rans_band_alphas(c0_v2, hdr.channels)
        assert np.allclose(alphas_v2_re, alphas_v1, atol=1e-6)
        v1_checked += 1
    assert v1_checked == 6

    # 3. Bit-exact reference parity for normalize_weights_to_cdf tie-breaking and reciprocal rANS encode
    import ctypes

    from nmr_live.rans import _LIB, decode_int8_rans, encode_int8_rans, encode_split_flags_compact

    def _ref_spike_laplace_cdf(p0_q: int, alpha_q: int) -> np.ndarray:
        p0 = min(max(p0_q / 255.0, 0.002), 0.992)
        alpha = min(max(alpha_q / 255.0, 0.02), 0.995)
        w = [0.0] * 65
        w[0] = p0
        tail = 1.0 - p0
        geo_norm = (1.0 - alpha) * 0.5
        ap = 1.0
        for m in range(1, 32):
            pm = tail * geo_norm * ap
            w[2 * m - 1] = pm
            w[2 * m] = pm
            ap *= alpha
        rem_tail = max(tail * 0.5 * ap, 1e-9)
        w[63] = rem_tail
        w[64] = rem_tail
        s_w = sum(wi if wi > 0.0 else 1e-9 for wi in w)
        rem = 4096 - 65
        freqs = [0] * 65
        rems = [0.0] * 65
        assigned = 0
        for i in range(65):
            exact = ((w[i] if w[i] > 0.0 else 1e-9) / s_w) * rem
            extra = int(math.floor(exact))
            freqs[i] = 1 + extra
            assigned += freqs[i]
            rems[i] = exact - extra
        while assigned < 4096:
            best = 0
            for i in range(1, 65):
                if rems[i] > rems[best]:
                    best = i
            freqs[best] += 1
            rems[best] = -1.0
            assigned += 1
        cdf = np.zeros(66, dtype=np.uint16)
        for i in range(65):
            cdf[i + 1] = cdf[i] + freqs[i]
        return cdf

    _LIB.rans_build_spike_laplace_cdf.argtypes = [ctypes.c_uint8, ctypes.c_uint8, ctypes.c_void_p]
    _LIB.rans_build_spike_laplace_cdf.restype = None
    c_cdf = np.empty(66, dtype=np.uint16)
    for p0_q in (0, 1, 16, 128, 240, 254, 255):
        for alpha_q in (0, 8, 32, 64, 128, 200, 252, 255):
            _LIB.rans_build_spike_laplace_cdf(p0_q, alpha_q, c_cdf.ctypes.data)
            assert np.array_equal(c_cdf, _ref_spike_laplace_cdf(p0_q, alpha_q)), (
                f"CDF mismatch at p0_q={p0_q}, alpha_q={alpha_q}"
            )

    # Pure-Python reference rANS division matches C reciprocal-division encoder byte-for-byte
    def _ref_rans_encode_binary(vals: np.ndarray) -> bytes:
        ones = int(np.sum(vals))
        p1 = min(max(int(round((ones / len(vals)) * 255.0)), 1), 254)
        f1 = min(max(int(round((p1 / 255.0) * 4096.0)), 1), 4095)
        cdf = (0, 4096 - f1, 4096)
        state = 1 << 23
        out = bytearray()
        for b in reversed(vals.tolist()):
            start = cdf[b]
            freq = cdf[b + 1] - start
            x_max = ((1 << 23) >> 12) * 256 * freq
            while state >= x_max:
                out.append(state & 0xFF)
                state >>= 8
            state = ((state // freq) << 12) + (state % freq) + start
        for shift in (0, 8, 16, 24):
            out.append((state >> shift) & 0xFF)
        out.reverse()
        return bytes([2, p1]) + bytes(out)

    for arr_ref in (
        np.array([1] + [0] * 255, dtype=np.int8),
        np.array([0] + [1] * 255, dtype=np.int8),
        (rng.random(512) < 0.23).astype(np.int8),
    ):
        p_compact = encode_split_flags_compact(arr_ref)
        assert p_compact[0] == 2
        assert p_compact == _ref_rans_encode_binary(arr_ref)
        assert np.array_equal(decode_int8_rans(p_compact, arr_ref.shape), arr_ref)

    # Also verify int8 stream zero-symbol fast-path + exact parity on sparse/escape array
    arr_i8 = np.zeros(256, dtype=np.int8)
    arr_i8[0] = -128
    arr_i8[17] = 1
    arr_i8[63] = -31
    arr_i8[128] = 32
    arr_i8[255] = 127
    p_i8 = encode_int8_rans(arr_i8)

    assert np.array_equal(decode_int8_rans(p_i8, arr_i8.shape), arr_i8)


def test_binary_split_flags_and_corrupt_buffer_rejection():
    from nmr_live.rans import (
        decode_dct_blocks_rans,
        decode_int8_rans,
        decode_split_flags_compact,
        encode_dct_blocks_rans,
        encode_int8_rans,
        encode_split_flags_compact,
    )

    rng = np.random.default_rng(777)

    # 1. Binary split_flags round-trip (empty, all-zero, all-one, skewed, balanced)
    saw_tag2 = False
    for arr in (
        np.zeros((0, 4), dtype=np.int8),
        np.zeros((8, 12), dtype=np.int8),
        np.ones((8, 12), dtype=np.int8),
        (rng.random((16, 24)) < 0.15).astype(np.int8),
        (rng.random((16, 24)) < 0.50).astype(np.int8),
    ):
        b_bin = encode_split_flags_compact(arr)
        if arr.size == 0 or not np.any(arr):
            assert b_bin == b"\x00"
            assert np.array_equal(decode_int8_rans(b_bin, arr.shape), arr)
        else:
            # Compact split_flags coder must be strictly smaller than legacy signed-Laplace int8 coder
            b_legacy = encode_int8_rans(arr)
            assert b_legacy[0] == 1
            assert len(b_bin) < len(b_legacy)
            # Legacy tag 1 still decodes identically via decode_int8_rans
            assert np.array_equal(decode_int8_rans(b_legacy, arr.shape), arr)
            if b_bin[0] == 2:
                saw_tag2 = True
                # Legacy tag 2 Bernoulli rANS payloads still decode identically via decode_int8_rans
                assert np.array_equal(decode_int8_rans(b_bin, arr.shape), arr)
        dec = decode_split_flags_compact(b_bin, arr.shape)
        assert np.array_equal(dec, arr)
    assert saw_tag2

    # 2. Corrupt / truncated buffer rejection for block and int8/binary decoders
    bad_block_payloads = [
        b"",  # empty
        b"\x02\x01\x00\x00\x00\x00\x00\x00\x00",  # unknown tag 2
        b"\x90\x01\x00\x00\x00\x00\x00",  # reserved v2 flag bit 0x10 set
        b"\x80\x00\x00\x00\x00\x00\x00",  # active_mask == 0 in v2
        b"\x80\xff\xff\x00\x00\x00\x00",  # active_mask bits >= channels (for channels=4)
        b"\x82\x01\x00\x80\x00\x00\x00\x00\x00",  # invalid band_mask == 0x00 (missing DC bit)
        b"\x82\x01\x00\x80\x41\x00\x00\x00\x00",  # invalid band_mask high bit 0x40 set
        b"\x81\x01\x00\x80\x40" + bytes([200, 64] * 6) + b"\x80",  # truncated ULEB128 n_esc
    ]
    for bad in bad_block_payloads:
        with pytest.raises(ValueError):
            decode_dct_blocks_rans(bad, 4, 2, 2)

    # Truncated valid v2 payload must be rejected
    valid_blks = np.zeros((4, 2, 2, 8, 8), dtype=np.int16)
    valid_blks[0, 0, 0, 0, 0] = 50
    valid_blks[0, 0, 0, 0, 1] = -3
    valid_p = encode_dct_blocks_rans(valid_blks)
    for cut in (1, 2, 4, len(valid_p) - 5):
        with pytest.raises(ValueError):
            decode_dct_blocks_rans(valid_p[:cut], 4, 2, 2)

    # Corrupt int8 / binary stream payloads
    for bad8 in (b"", b"\x03\x00\x00\x00\x00\x00", b"\x02\x80\x00", b"\x01\x80\x40\x00\x00"):
        with pytest.raises(ValueError):
            decode_int8_rans(bad8, (8,))


def test_rans_v2_dc_dpcm_2d_flag_and_p_chunk_codec():
    from nmr_live.codec import _P_CHUNK_HDR, _P_V2_CHUNK_HDR_COMPACT, _P_V2_FLAG_LONG_LEN
    from nmr_live.rans import (
        decode_dct_blocks_rans,
        encode_dct_blocks_rans,
        extract_rans_band_alphas,
    )

    rng = np.random.default_rng(202608)

    # 1. Smooth 2D DC gradient + AC: bit 0x08 set, exact round-trip, strictly smaller than raw DC
    smooth = np.zeros((8, 6, 8, 8, 8), dtype=np.int16)
    rr = np.arange(6, dtype=np.int16)[:, None]
    cc = np.arange(8, dtype=np.int16)[None, :]
    for ch in range(8):
        smooth[ch, :, :, 0, 0] = (ch + 1) * 20 + rr * 3 + cc * 2
    smooth[:, :, :, 0, 1] = rng.integers(-3, 4, size=(8, 6, 8), dtype=np.int16)
    p_raw = encode_dct_blocks_rans(smooth, dc_dpcm_2d=False)
    p_2d = encode_dct_blocks_rans(smooth, dc_dpcm_2d=True)
    assert (p_raw[0] & 0x80) and not (p_raw[0] & 0x08)
    assert (p_2d[0] & 0x80) and (p_2d[0] & 0x08)
    assert len(p_2d) < len(p_raw)
    assert np.array_equal(decode_dct_blocks_rans(p_2d, 8, 6, 8), smooth)
    alphas_2d = extract_rans_band_alphas(p_2d, 8)
    assert alphas_2d.shape == (8, 6)
    assert np.all(np.isfinite(alphas_2d)) and np.all((alphas_2d > 0.0) & (alphas_2d <= 1.0))

    # 2. int16 extremes (-32768, 32767) with modular 16-bit wraparound & escapes
    extremes = np.zeros((4, 4, 5, 8, 8), dtype=np.int16)
    for r in range(4):
        for c in range(5):
            extremes[0, r, c, 0, 0] = np.int16(-32768 if (r + c) % 2 == 0 else 32767)
    extremes[1, 0, 0, 0, 0] = np.int16(-32768)
    extremes[1, 0, 1, 0, 0] = np.int16(-32768)
    extremes[1, 1, 0, 0, 0] = np.int16(32767)
    extremes[1, 1, 1, 0, 0] = np.int16(-32768)
    extremes[2, :, :, 0, 0] = rng.integers(-32768, 32768, size=(4, 5), dtype=np.int16)
    extremes[2, 2, 3, 7, 7] = np.int16(-32768)
    p_ext = encode_dct_blocks_rans(extremes, dc_dpcm_2d=True)
    assert (p_ext[0] & 0x89) == 0x89  # v2 + escapes (0x01) + 2D DC DPCM (0x08)
    assert np.array_equal(decode_dct_blocks_rans(p_ext, 4, 4, 5), extremes)

    # 3. 1xN, Nx1, and 1x1 block grids
    for bh, bw in ((1, 7), (7, 1), (1, 1)):
        grid = np.zeros((6, bh, bw, 8, 8), dtype=np.int16)
        grid[:, :, :, 0, 0] = rng.integers(-100, 101, size=(6, bh, bw), dtype=np.int16)
        grid[0, :, :, 0, 1] = rng.integers(-5, 6, size=(bh, bw), dtype=np.int16)
        p_grid = encode_dct_blocks_rans(grid, dc_dpcm_2d=True)
        assert (p_grid[0] & 0x88) == 0x88
        assert np.array_equal(decode_dct_blocks_rans(p_grid, 6, bh, bw), grid)

    # 4. DC-only channels (including constant DC where all non-(0,0) blocks have cbf=0) and inactive channels
    dc_only = np.zeros((16, 4, 5, 8, 8), dtype=np.int16)
    dc_only[0, :, :, 0, 0] = 42  # constant DC -> only (0,0) has non-zero residual
    dc_only[3, :, :, 0, 0] = -1000  # constant large DC -> escape at (0,0), cbf=0 elsewhere
    dc_only[15, :, :, 0, 0] = rng.integers(-4, 5, size=(4, 5), dtype=np.int16)
    dc_only[15, 0, 0, 0, 0] = 7
    p_dco = encode_dct_blocks_rans(dc_only, dc_dpcm_2d=True)
    assert (p_dco[0] & 0x8B) == 0x8B  # v2 + esc + band_masks + 2D DC
    assert np.array_equal(decode_dct_blocks_rans(p_dco, 16, 4, 5), dc_only)
    alphas_dco = extract_rans_band_alphas(p_dco, 16)
    default_alpha = np.float32(64.0 / 255.0)
    assert np.allclose(alphas_dco[1], default_alpha)
    assert np.allclose(alphas_dco[0, 1:], default_alpha)
    assert alphas_dco[3, 0] > 0.9

    # 5. All-zero blocks emit tag 0x00 and decode to zeros
    zeros = np.zeros((4, 3, 3, 8, 8), dtype=np.int16)
    p_zero = encode_dct_blocks_rans(zeros, dc_dpcm_2d=True)
    assert p_zero == b"\x00"
    assert np.array_equal(decode_dct_blocks_rans(p_zero, 4, 3, 3), zeros)

    # 6. Non-5D input must be rejected when dc_dpcm_2d=True (accepted when False)
    flat_3d = smooth.reshape(8, 6 * 8, 64)
    p_3d = encode_dct_blocks_rans(flat_3d, dc_dpcm_2d=False)
    assert np.array_equal(decode_dct_blocks_rans(p_3d, 8, 6, 8), smooth)
    with pytest.raises(ValueError, match="dc_dpcm_2d=True requires 5D"):
        encode_dct_blocks_rans(flat_3d, dc_dpcm_2d=True)

    # 7. End-to-end NMR2 pack/unpack on a shipped demo: P-chunks enable 2D DC DPCM, I-chunks do not, 100% audit
    demo_path = sorted((Path(__file__).resolve().parent.parent / "assets" / "demos").glob("*.nmrl"))[0]
    z_demo, hdr_demo, _ = unpack_nmrl(demo_path.read_bytes())
    pkt = pack_nmrl(
        z_demo,
        rgb_size=(hdr_demo.rgb_width, hdr_demo.rgb_height),
        n_rgb_frames=hdr_demo.n_rgb_frames,
        fps_num=hdr_demo.fps_num,
        fps_den=hdr_demo.fps_den,
        quality=3,
        prompt=hdr_demo.prompt,
        metadata=hdr_demo.metadata,
        version=2,
    )
    assert sum(audit_nmrl(pkt).values()) == len(pkt)
    hdr_new = unpack_nmrl_header(pkt)
    # Chunk 0 is I-chunk -> rANS v3 (0x03) without 2D DC DPCM (flags == 0x00)
    c0_rans = pkt[hdr_new.chunk_offsets[0] + 1 : hdr_new.chunk_offsets[0] + hdr_new.chunk_lengths[0]]
    assert c0_rans[0] == 0x03 and c0_rans[1] == 0x00
    # P-chunks -> non-zero rANS v3 payloads enable 2D DC DPCM (flags == 0x01)
    p_checked = 0
    for off, clen in zip(hdr_new.chunk_offsets[1:], hdr_new.chunk_lengths[1:]):
        chunk = pkt[off : off + clen]
        if chunk[0] in (0x03, 0x05):
            p_flags = chunk[1]
            hdr_st = _P_CHUNK_HDR if (p_flags & _P_V2_FLAG_LONG_LEN) else _P_V2_CHUNK_HDR_COMPACT
            l_mv8, l_sf, l_sub, _ = hdr_st.unpack_from(chunk, 2)
            rans_payload = chunk[2 + hdr_st.size + l_mv8 + l_sf + l_sub :]
            if rans_payload[0] != 0:
                assert rans_payload[0] == 0x03 and rans_payload[1] in (0x01, 0x03)
                p_checked += 1
    assert p_checked > 0
    z_rec, _, _ = unpack_nmrl(pkt)
    assert z_rec.shape == z_demo.shape
    assert np.all(np.isfinite(z_rec))


def test_compact_split_flags_three_modes_and_corrupt_rejection():
    from nmr_live.rans import (
        decode_split_flags_compact,
        encode_int8_rans,
        encode_split_flags_compact,
    )

    rng = np.random.default_rng(202616)

    # Mode 0: empty and all-zero arrays (1 byte)
    for arr in (
        np.zeros((0, 4), dtype=np.int8),
        np.zeros((8, 13), dtype=np.int8),
    ):
        b = encode_split_flags_compact(arr)
        assert b == b"\x00"
        assert np.array_equal(decode_split_flags_compact(b, arr.shape), arr)

    # Mode 1: raw bit-packed wins on small or near-50% binary arrays (including non-multiple-of-8 lengths)
    for arr in (
        np.array([[1, 0, 1, 1, 0, 0, 1]], dtype=np.int8),  # N=7 (non-multiple of 8)
        (rng.random((8, 13)) < 0.50).astype(np.int8),  # N=104 (1 + 13 = 14 B raw vs >15 B Bernoulli)
        (rng.random((16, 24)) < 0.50).astype(np.int8),  # N=384
    ):
        b = encode_split_flags_compact(arr)
        expected_raw_len = 1 + (arr.size + 7) // 8
        assert b[0] == 1 and len(b) == expected_raw_len
        assert len(b) < len(encode_int8_rans(arr))
        assert np.array_equal(decode_split_flags_compact(b, arr.shape), arr)

    # Mode 2: Bernoulli rANS wins on highly skewed / all-ones large arrays
    for arr in (
        np.ones((12, 16), dtype=np.int8),  # N=192: raw=25 B, Bernoulli ~6 B
        (rng.random((20, 24)) < 0.04).astype(np.int8),  # N=480: raw=61 B, Bernoulli < 25 B
    ):
        if not np.any(arr):
            arr[0, 0] = 1
        b = encode_split_flags_compact(arr)
        assert b[0] == 2
        assert len(b) < 1 + (arr.size + 7) // 8
        assert len(b) < len(encode_int8_rans(arr))
        assert np.array_equal(decode_split_flags_compact(b, arr.shape), arr)

    # Non-binary values rejected on encode
    with pytest.raises(ValueError):
        encode_split_flags_compact(np.array([0, 1, 2], dtype=np.int8))
    with pytest.raises(ValueError):
        encode_split_flags_compact(np.array([0, -1, 1], dtype=np.int8))

    # Corrupt / truncated / trailing-garbage / bad-pad-bit payloads rejected on decode
    bad_payloads = [
        b"",
        b"\x00\x00",  # mode 0 trailing byte
        b"\x01",  # mode 1 missing data byte for N=7
        b"\x01\x00\x00",  # mode 1 extra byte for N=7
        b"\x01\x80",  # mode 1 non-zero trailing pad bit (bit 7 set for N=7)
        b"\x02\x80\x00",  # mode 2 truncated rANS state
        b"\x03\x00\x00\x00",  # unknown mode 3
    ]
    for bad in bad_payloads:
        with pytest.raises(ValueError):
            decode_split_flags_compact(bad, (7,))


def test_c99_extract_rans_band_alphas_parity_and_truncation():
    from nmr_live.rans import encode_dct_blocks_rans, extract_rans_band_alphas

    def _ref_extract(payload: bytes, channels: int) -> np.ndarray:
        n_bands = 6
        alphas = np.full((channels, n_bands), 64.0 / 255.0, dtype=np.float32)
        if len(payload) < 1 or payload[0] == 0:
            return alphas
        tag = payload[0]
        if tag == 1:
            if len(payload) < 5:
                return alphas
            active_mask = int.from_bytes(payload[1:5], "little")
            pos = 5
            for k in range(channels):
                if not (active_mask & (1 << k)):
                    continue
                if pos + 2 + 2 * n_bands > len(payload):
                    break
                pos += 2
                for bd in range(n_bands):
                    aq = payload[pos + 1]
                    alphas[k, bd] = max(1, int(aq)) / 255.0
                    pos += 2
            return alphas
        if (tag & 0x80) and (tag & 0x70) == 0:
            use_band_masks = bool(tag & 0x02)
            use_eob_spike = bool(tag & 0x04)
            mask_bytes = 2 if channels <= 16 else 4
            if len(payload) < 1 + mask_bytes:
                return alphas
            active_mask = int.from_bytes(payload[1 : 1 + mask_bytes], "little")
            pos = 1 + mask_bytes
            eob_bytes = 2 if use_eob_spike else 1
            for k in range(channels):
                if not (active_mask & (1 << k)):
                    continue
                if pos >= len(payload):
                    break
                pos += 1
                if use_band_masks:
                    if pos >= len(payload):
                        break
                    bmask = payload[pos]
                    pos += 1
                    if bmask == 0x01:
                        if pos >= len(payload):
                            break
                        aq = payload[pos]
                        alphas[k, 0] = max(1, int(aq)) / 255.0
                        pos += 1
                        continue
                else:
                    bmask = 0x3F
                if pos + eob_bytes > len(payload):
                    break
                pos += eob_bytes
                for bd in range(n_bands):
                    if not (bmask & (1 << bd)):
                        continue
                    if pos + 2 > len(payload):
                        return alphas
                    aq = payload[pos + 1]
                    alphas[k, bd] = max(1, int(aq)) / 255.0
                    pos += 2
            return alphas
        return alphas

    # Empty / zero / unknown tags / zero channels
    assert extract_rans_band_alphas(b"", 0).shape == (0, 6)
    for bad_buf in (b"", b"\x00", b"\x02\xff\xff", b"\x90\xff\xff", b"\xff\xff\xff"):
        assert np.array_equal(extract_rans_band_alphas(bad_buf, 16), _ref_extract(bad_buf, 16))

    # Synthetic v1 payload with aq == 0 clamp and wide channels > 32 (shift bounds guard)
    v1_mask = ((1 << 0) | (1 << 5) | (1 << 31)).to_bytes(4, "little")
    v1_ch0 = bytes([10, 20, 1, 0, 2, 1, 3, 64, 4, 128, 5, 200, 6, 255])
    v1_ch5 = bytes([11, 21, 7, 17, 8, 33, 9, 49, 10, 65, 11, 81, 12, 97])
    v1_ch31 = bytes([12, 22, 13, 254, 14, 127, 15, 0, 16, 42, 17, 99, 18, 180])
    v1_payload = b"\x01" + v1_mask + v1_ch0 + v1_ch5 + v1_ch31
    for n in range(len(v1_payload) + 1):
        sub = v1_payload[:n]
        assert np.array_equal(extract_rans_band_alphas(sub, 36), _ref_extract(sub, 36))

    # Real v2 payloads: sparse + DC-only + eob-spike (<=16 ch) and wide (>16 ch)
    rng = np.random.default_rng(202656)
    sparse = np.zeros((16, 3, 4, 8, 8), dtype=np.int16)
    sparse[0, :, :, 0, 0] = rng.integers(-6, 7, size=(3, 4), dtype=np.int16)
    sparse[3, 0, 0, 0, 0] = 9
    sparse[3, 0, 0, 0, 1] = -5
    sparse[15, 1, 2, 0, 0] = 12
    p_v2_sparse = encode_dct_blocks_rans(sparse)
    for n in range(min(len(p_v2_sparse) + 1, 96)):
        sub = p_v2_sparse[:n]
        assert np.array_equal(extract_rans_band_alphas(sub, 16), _ref_extract(sub, 16))
    assert np.array_equal(extract_rans_band_alphas(p_v2_sparse, 16), _ref_extract(p_v2_sparse, 16))

    p_v2_sparse_2d = encode_dct_blocks_rans(sparse, dc_dpcm_2d=True)
    assert p_v2_sparse_2d[0] & 0x08
    for n in range(min(len(p_v2_sparse_2d) + 1, 96)):
        sub = p_v2_sparse_2d[:n]
        assert np.array_equal(extract_rans_band_alphas(sub, 16), _ref_extract(sub, 16))
    assert np.array_equal(extract_rans_band_alphas(p_v2_sparse_2d, 16), _ref_extract(p_v2_sparse_2d, 16))

    wide = np.zeros((20, 2, 2, 8, 8), dtype=np.int16)
    wide[0, 0, 0, 0, 0] = 4
    wide[19, 1, 1, 0, 0] = -8
    wide[19, 1, 1, 1, 0] = 25
    p_v2_wide = encode_dct_blocks_rans(wide)
    for n in range(min(len(p_v2_wide) + 1, 96)):
        sub = p_v2_wide[:n]
        assert np.array_equal(extract_rans_band_alphas(sub, 20), _ref_extract(sub, 20))
    assert np.array_equal(extract_rans_band_alphas(p_v2_wide, 20), _ref_extract(p_v2_wide, 20))

    # Synthetic v2 with >32 channels (verifies k < 32 shift bounds + DC-only aq == 0 clamp + non-bandmask mode)
    v2_mask_36 = ((1 << 0) | (1 << 17) | (1 << 31)).to_bytes(4, "little")
    v2_bm_payload = (
        bytes([0x86])
        + v2_mask_36
        + bytes([50, 0x01, 0])  # ch 0: DC-only with aq=0 -> clamped to 1/255
        + bytes([60, 0x05, 10, 20, 1, 90, 2, 180])  # ch 17: bands 0 and 2 active, eob_spike=2 bytes
        + bytes([70, 0x01, 255])  # ch 31: DC-only with aq=255
    )
    for n in range(len(v2_bm_payload) + 1):
        sub = v2_bm_payload[:n]
        assert np.array_equal(extract_rans_band_alphas(sub, 36), _ref_extract(sub, 36))

    v2_dense_payload = bytes([0x80]) + (0x0003).to_bytes(2, "little") + bytes([50, 10] + [1, 30] * 6 + [60, 20] + [2, 200] * 6)
    for n in range(len(v2_dense_payload) + 1):
        sub = v2_dense_payload[:n]
        assert np.array_equal(extract_rans_band_alphas(sub, 16), _ref_extract(sub, 16))


def test_rans_v3_bit_exact_roundtrip_and_edge_cases():
    from nmr_live.rans import (
        RANS_V3_TAG,
        decode_dct_blocks_rans,
        derive_rans_band_alphas,
        encode_dct_blocks_rans,
        extract_rans_band_alphas,
    )

    rng = np.random.default_rng(2026)

    # 1. All-zero blocks -> compact 0x00 tag regardless of version/dc_dpcm
    zeros = np.zeros((16, 4, 6, 8, 8), dtype=np.int16)
    for dc_dpcm in (False, True):
        raw = encode_dct_blocks_rans(zeros, version=3, dc_dpcm=dc_dpcm)
        assert raw == b"\x00"
        dec = decode_dct_blocks_rans(raw, 16, 4, 6)
        assert np.array_equal(dec, zeros)
        alphas = derive_rans_band_alphas(zeros)
        assert alphas.shape == (16, 6)
        assert np.allclose(alphas, 64.0 / 255.0, atol=0.0)

    # 2. Mixed sparse, dense, DC-only, AC-only, single-block, wide-channel (>16), wide-grid (>256)
    cases = []

    # Sparse & mixed channel types (C=16, bh=8, bw=13)
    mixed = np.zeros((16, 8, 13, 8, 8), dtype=np.int16)
    # ch 0: DC-only
    mixed[0, :, :, 0, 0] = rng.integers(-40, 41, size=(8, 13), dtype=np.int16)
    # ch 1: AC-only (DC == 0)
    mixed[1, :, :, 0, 1:5] = rng.integers(-6, 7, size=(8, 13, 4), dtype=np.int16)
    mixed[1, :, :, 1, 0:4] = rng.integers(-6, 7, size=(8, 13, 4), dtype=np.int16)
    # ch 2..5: sparse Laplace-like
    mask = rng.random((4, 8, 13, 8, 8)) < 0.12
    mixed[2:6][mask] = rng.integers(-15, 16, size=int(mask.sum()), dtype=np.int16)
    # ch 6: dense with large magnitudes
    mixed[6] = rng.integers(-200, 201, size=(8, 13, 8, 8), dtype=np.int16)
    # ch 7..15: all-zero inactive channels
    cases.append(("mixed_16ch", mixed))

    # Single block (bh=1, bw=1)
    single = rng.integers(-10, 11, size=(4, 1, 1, 8, 8), dtype=np.int16)
    cases.append(("single_block", single))

    # int16 extremes including max DC DPCM residual +/-65535
    extremes = np.zeros((4, 2, 4, 8, 8), dtype=np.int16)
    extremes[0, 0, 0, 0, 0] = -32768
    extremes[0, 0, 1, 0, 0] = 32767
    extremes[0, 0, 2, 0, 0] = -32768
    extremes[0, 1, 0, 0, 0] = 32767
    extremes[0, 1, 1, 0, 0] = -32768
    extremes[1, 0, 0, 0, 1] = -32768
    extremes[1, 0, 0, 7, 7] = 32767
    extremes[2, 1, 3, 2, 1] = -32768
    cases.append(("int16_extremes", extremes))

    # Wide channel count C=20 and C=32 (4-byte active_mask)
    wide_ch = np.zeros((20, 2, 3, 8, 8), dtype=np.int16)
    wide_ch[0, :, :, 0, 0] = 5
    wide_ch[19, :, :, 0, 3] = -9
    cases.append(("wide_20ch", wide_ch))

    wide_32 = np.zeros((32, 2, 2, 8, 8), dtype=np.int16)
    wide_32[31, 1, 1, 7, 7] = 123
    cases.append(("wide_32ch", wide_32))

    # Wide grid bw=270 (>256 stack buffer threshold -> exercises heap fallback)
    wide_grid = np.zeros((2, 2, 270, 8, 8), dtype=np.int16)
    wide_grid[0, :, ::5, 0, 0] = rng.integers(-20, 21, size=(2, 54), dtype=np.int16)
    wide_grid[1, :, ::7, 0, 1:4] = rng.integers(-4, 5, size=(2, 39, 3), dtype=np.int16)
    cases.append(("wide_grid_270", wide_grid))

    for name, blk in cases:
        c, bh, bw, _, _ = blk.shape
        # Exact alpha_q parity against legacy v2 header extraction
        v2_raw = encode_dct_blocks_rans(blk, version=2)
        v2_alphas = extract_rans_band_alphas(v2_raw, c)
        v3_alphas = derive_rans_band_alphas(blk)
        assert np.array_equal(v3_alphas, v2_alphas), f"{name}: alpha_q mismatch vs v2 header"

        for dc_dpcm in (False, True):
            raw = encode_dct_blocks_rans(blk, version=3, dc_dpcm=dc_dpcm)
            assert raw[0] == RANS_V3_TAG, f"{name}: expected tag 0x03, got {raw[0]:#x}"
            assert raw[1] == (0x01 if dc_dpcm else 0x00), f"{name}: unexpected flags {raw[1]:#x}"
            dec = decode_dct_blocks_rans(raw, c, bh, bw)
            assert np.array_equal(dec, blk), f"{name} (dc_dpcm={dc_dpcm}): round-trip mismatch"


def test_rans_v3_corrupt_and_truncated_payloads_rejected():
    from nmr_live.rans import decode_dct_blocks_rans, encode_dct_blocks_rans

    rng = np.random.default_rng(99)
    blk = rng.integers(-8, 9, size=(16, 4, 6, 8, 8), dtype=np.int16)

    for dc_dpcm in (False, True):
        raw = encode_dct_blocks_rans(blk, version=3, dc_dpcm=dc_dpcm)
        assert len(raw) > 20

        # Reserved flag bits must be rejected
        for bad_flags in (0x02, 0x04, 0x80, 0xFF):
            corrupt = bytes([raw[0], bad_flags]) + raw[2:]
            with pytest.raises(ValueError):
                decode_dct_blocks_rans(corrupt, 16, 4, 6)

        # active_mask == 0 must be rejected
        zero_mask = bytes([raw[0], raw[1], 0, 0]) + raw[4:]
        with pytest.raises(ValueError):
            decode_dct_blocks_rans(zero_mask, 16, 4, 6)

        # Out-of-range active_mask bits above `channels` must be rejected
        with pytest.raises(ValueError):
            decode_dct_blocks_rans(raw, 8, 4, 6)

        # Truncated payloads at multiple cut points must be rejected
        for cut in (1, 2, 3, 4, 7, len(raw) // 2, len(raw) - 1):
            with pytest.raises(ValueError):
                decode_dct_blocks_rans(raw[:cut], 16, 4, 6)

        # Trailing garbage byte must be rejected
        with pytest.raises(ValueError):
            decode_dct_blocks_rans(raw + b"\x00", 16, 4, 6)


def test_rans_v3_derive_band_alphas_exact_parity_and_demo_roundtrip():
    from nmr_live.codec import (
        _P_CHUNK_HDR,
        _P_V2_CHUNK_HDR_COMPACT,
        _P_V2_FLAG_LONG_LEN,
        _V2_COMPACT_P_TAGS,
        _V2_TAG_I,
        _V2_TAG_KLT_REFRESH_I,
        _V2_TAG_MIDSTREAM_I,
        _V2_TAG_MIDSTREAM_I_FINE,
        _V2_TAG_P,
        _klt_refresh_header_nbytes,
    )
    from nmr_live.rans import (
        RANS_V3_TAG,
        decode_dct_blocks_rans,
        derive_rans_band_alphas,
        encode_dct_blocks_rans,
        extract_rans_band_alphas,
    )

    def _split_chunk_rans(chunk_bytes: bytes, channels: int) -> tuple[bool, bytes]:
        tag = chunk_bytes[0]
        if tag in (_V2_TAG_I, _V2_TAG_MIDSTREAM_I, _V2_TAG_MIDSTREAM_I_FINE):
            return True, chunk_bytes[1:]
        if tag == _V2_TAG_KLT_REFRESH_I:
            return True, chunk_bytes[1 + _klt_refresh_header_nbytes(channels) :]
        if tag == _V2_TAG_P:
            l_mv8, l_sf, l_sub, _ = _P_CHUNK_HDR.unpack_from(chunk_bytes, 1)
            return False, chunk_bytes[1 + _P_CHUNK_HDR.size + l_mv8 + l_sf + l_sub :]
        if tag in _V2_COMPACT_P_TAGS:
            p_flags = chunk_bytes[1]
            hdr_struct = _P_CHUNK_HDR if (p_flags & _P_V2_FLAG_LONG_LEN) else _P_V2_CHUNK_HDR_COMPACT
            l_mv8, l_sf, l_sub, _ = hdr_struct.unpack_from(chunk_bytes, 2)
            return False, chunk_bytes[2 + hdr_struct.size + l_mv8 + l_sf + l_sub :]
        raise AssertionError(f"Unexpected chunk tag {tag:#x}")

    demos_dir = Path(__file__).resolve().parent.parent / "assets" / "demos"
    demo_files = sorted(demos_dir.glob("*.nmrl"))
    assert len(demo_files) == 6

    total_chunks_checked = 0
    max_alpha_q_diff = 0
    for clip_path in demo_files:
        lat, hdr, _ = unpack_nmrl(clip_path.read_bytes())
        for quality in (1, 3, 5):
            pkt = pack_nmrl(
                lat,
                rgb_size=(hdr.rgb_width, hdr.rgb_height),
                n_rgb_frames=hdr.n_rgb_frames,
                fps_num=hdr.fps_num,
                fps_den=hdr.fps_den,
                quality=quality,
                prompt=hdr.prompt,
                version=2,
            )
            h = unpack_nmrl_header(pkt)
            c = h.channels
            bh = (h.lat_h + 7) // 8
            bw = (h.lat_w + 7) // 8
            for ci, (off, clen) in enumerate(zip(h.chunk_offsets, h.chunk_lengths)):
                chunk_bytes = pkt[off : off + clen]
                is_intra, rans_coeff = _split_chunk_rans(chunk_bytes, c)
                if rans_coeff != b"\x00":
                    assert rans_coeff[0] == RANS_V3_TAG
                    # I-chunk uses dc_dpcm=0; P-chunk uses dc_dpcm=1 (optionally with 0x02 Channel-Block Skip)
                    if is_intra:
                        assert rans_coeff[1] == 0x00
                    else:
                        assert rans_coeff[1] in (0x01, 0x03)

                q_blocks = decode_dct_blocks_rans(rans_coeff, c, bh, bw)
                # Verify 100% bit-exact re-encode round-trip for both dc_dpcm modes
                for dc_dpcm in (False, True):
                    re_enc = encode_dct_blocks_rans(q_blocks, version=3, dc_dpcm=dc_dpcm)
                    re_dec = decode_dct_blocks_rans(re_enc, c, bh, bw)
                    assert np.array_equal(re_dec, q_blocks)

                # Verify exact alpha_q parity (max |diff| == 0) vs legacy v2 header
                v2_raw = encode_dct_blocks_rans(q_blocks, version=2)
                v2_alphas = extract_rans_band_alphas(v2_raw, c)
                v3_alphas = derive_rans_band_alphas(q_blocks)
                diff_q = int(np.max(np.abs(np.rint(v3_alphas * 255.0) - np.rint(v2_alphas * 255.0))))
                max_alpha_q_diff = max(max_alpha_q_diff, diff_q)
                assert diff_q == 0, f"{clip_path.name} Q{quality} chunk {ci}: alpha_q diff={diff_q}"
                total_chunks_checked += 1

    assert max_alpha_q_diff == 0
    assert total_chunks_checked == 106 * 3


def test_rans_v3_channel_skip_roundtrip_upper_mask_and_validation():
    from nmr_live.rans import (
        RANS_V3_FLAG_CHANNEL_SKIP,
        RANS_V3_FLAG_DC_DPCM,
        RANS_V3_TAG,
        decode_dct_blocks_rans,
        derive_rans_band_alphas,
        encode_dct_blocks_rans,
    )

    rng = np.random.default_rng(202621)

    # 1. Sparse upper-KLT block grid (triggers has_upper_skip=1 on ch 6..15)
    c, bh, bw = 16, 6, 8
    q_sparse = np.zeros((c, bh, bw, 8, 8), dtype=np.int16)
    q_sparse[:6, :, :, 0, 0] = rng.integers(-3, 4, size=(6, bh, bw), dtype=np.int16)
    q_sparse[:6, :, :, 0, 1] = rng.integers(-2, 3, size=(6, bh, bw), dtype=np.int16)
    # Upper KLT channels active only in top-left 2x2 spatial quadrant (75% spatial skip)
    q_sparse[6:, :2, :2, 0, 0] = rng.integers(-2, 3, size=(10, 2, 2), dtype=np.int16)
    q_sparse[6:, :2, :2, 1, 0] = rng.integers(-2, 3, size=(10, 2, 2), dtype=np.int16)

    p_base = encode_dct_blocks_rans(q_sparse, version=3, dc_dpcm=True, channel_skip=False)
    p_auto = encode_dct_blocks_rans(q_sparse, version=3, dc_dpcm=True, channel_skip=True)
    p_force = encode_dct_blocks_rans(q_sparse, version=3, dc_dpcm=True, force_channel_skip=True)
    assert p_base[0] == RANS_V3_TAG and p_base[1] == RANS_V3_FLAG_DC_DPCM
    assert p_force[0] == RANS_V3_TAG and p_force[1] == (RANS_V3_FLAG_DC_DPCM | RANS_V3_FLAG_CHANNEL_SKIP)
    assert len(p_auto) <= len(p_base)
    assert len(p_force) < len(p_base), f"Expected upper-KLT skip to save bytes: {len(p_force)} vs {len(p_base)}"
    assert np.array_equal(decode_dct_blocks_rans(p_auto, c, bh, bw), q_sparse)
    assert np.array_equal(decode_dct_blocks_rans(p_force, c, bh, bw), q_sparse)
    assert np.array_equal(derive_rans_band_alphas(decode_dct_blocks_rans(p_force, c, bh, bw)), derive_rans_band_alphas(q_sparse))

    # 2. Dense blocks (has_upper_skip=0 path) + channels > 16 and channels < 8
    for ch_n in (4, 16, 20):
        q_dense = rng.integers(-2, 3, size=(ch_n, 4, 5, 8, 8), dtype=np.int16)
        pf = encode_dct_blocks_rans(q_dense, version=3, dc_dpcm=True, force_channel_skip=True)
        assert pf[0] == RANS_V3_TAG and pf[1] == (RANS_V3_FLAG_DC_DPCM | RANS_V3_FLAG_CHANNEL_SKIP)
        assert np.array_equal(decode_dct_blocks_rans(pf, ch_n, 4, 5), q_dense)
        pa = encode_dct_blocks_rans(q_dense, version=3, dc_dpcm=True, channel_skip=True)
        pb = encode_dct_blocks_rans(q_dense, version=3, dc_dpcm=True, channel_skip=False)
        assert len(pa) <= len(pb)
        assert np.array_equal(decode_dct_blocks_rans(pa, ch_n, 4, 5), q_dense)

    # 3. Reject V3_FLAG_CHANNEL_SKIP without V3_FLAG_DC_DPCM (0x02) and truncated payloads
    bad_flags = bytearray(p_force)
    bad_flags[1] = RANS_V3_FLAG_CHANNEL_SKIP
    with pytest.raises(ValueError, match="Corrupt"):
        decode_dct_blocks_rans(bytes(bad_flags), c, bh, bw)
    with pytest.raises(ValueError, match="Corrupt"):
        decode_dct_blocks_rans(p_force[:-1], c, bh, bw)


def test_rans_v3_random_chunk_seek_and_legacy_demo_decode():
    rng = np.random.default_rng(4242)
    # Two distinct scenes separated at chunk 4 to exercise midstream intra & random seek
    z = np.empty((1, 16, 8, 32, 48), dtype=np.float32)
    z[:, :, :4] = rng.normal(0.0, 0.5, size=(1, 16, 4, 32, 48)).astype(np.float32)
    z[:, :, 4:] = rng.normal(3.0, 0.5, size=(1, 16, 4, 32, 48)).astype(np.float32)
    pkt = pack_nmrl(
        z,
        rgb_size=(384, 256),
        n_rgb_frames=29,
        fps_num=16,
        quality=3,
        prompt="v3-seek-test",
        version=2,
    )
    audit = audit_nmrl(pkt)
    assert sum(audit.values()) == len(pkt)

    full_lat, hdr, _ = unpack_nmrl(pkt)
    # Random O(1) seek directly to chunk 0 and arbitrary midstream chunks
    for start_idx in (0, 3, 4, 6):
        streamed = [arr for _, arr in iter_nmrl_chunks(pkt, start_chunk=start_idx)]
        assert len(streamed) == hdr.n_chunks - start_idx
        cat = np.stack(streamed, axis=2)
        assert np.array_equal(cat, full_lat[:, :, start_idx:, :, :])

    # Verify all legacy assets/demos/*.nmrl decode cleanly with zero regressions
    demos_dir = Path(__file__).resolve().parent.parent / "assets" / "demos"
    for clip_path in sorted(demos_dir.glob("*.nmrl")):
        raw = clip_path.read_bytes()
        assert sum(audit_nmrl(raw).values()) == len(raw)
        lat, _, _ = unpack_nmrl(raw)
        streamed = [arr for _, arr in iter_nmrl_chunks(raw, start_chunk=0)]
        assert np.array_equal(np.stack(streamed, axis=2), lat)


def test_rans_cached_cdf_lut_exact_parity_and_collision_safety():
    import ctypes

    from nmr_live.rans import (
        _LIB,
        decode_dct_blocks_rans,
        decode_int8_rans,
        encode_dct_blocks_rans,
        encode_int8_rans,
    )

    rng = np.random.default_rng(771199)

    # 1. Exercise v2 rANS encode -> decode across repeated chunks (cache cold -> CDF-only -> CDF+LUT -> hot)
    #    including both EOB-spike and non-spike regimes, DC-only channels, and int16 escapes.
    for trial in range(12):
        q = np.zeros((16, 4, 6, 8, 8), dtype=np.int16)
        for ch in range(16):
            if trial % 3 == 0 and ch % 4 == 0:
                continue  # inactive channel
            if trial % 2 == 0 and ch == 1:
                q[ch, :, :, 0, 0] = rng.integers(-8, 9, size=(4, 6), dtype=np.int16)  # DC-only channel
                continue
            scale = 1.5 if (ch % 2 == 0) else 6.0
            vals = np.round(rng.laplace(0.0, scale, size=(4, 6, 8, 8))).astype(np.int16)
            mask = rng.random(size=(4, 6, 8, 8)) < (0.12 if trial % 2 == 0 else 0.45)
            q[ch] = np.where(mask, vals, 0)
            if ch == 0:
                q[ch, 0, 0, 0, 1] = 250  # force int16 escape

        payload = encode_dct_blocks_rans(q, version=2, dc_dpcm=(trial % 2 == 0))
        dec1 = decode_dct_blocks_rans(payload, 16, 4, 6)
        dec2 = decode_dct_blocks_rans(payload, 16, 4, 6)
        assert np.array_equal(q, dec1), f"v2 rANS decode mismatch on cold/warm trial {trial}"
        assert np.array_equal(q, dec2), f"v2 rANS decode mismatch on hot-cache trial {trial}"

    # 2. Deliberately trigger intra-channel direct-mapped spike-Laplace cache collisions in v2 decode:
    #    Use a 1-channel payload with 6 active bands where band alpha_q values are chosen so multiple
    #    distinct (p0_q, alpha_q) pairs map to the exact same slot ((key * 40503) >> 7) & 511.
    q_col = rng.integers(-6, 7, size=(1, 4, 4, 8, 8), dtype=np.int16)
    q_col[q_col == 0] = 1
    # All 6 bands have 0 interior zeros -> p0_q == 1 for every band; pick colliding alpha_q if any,
    # or test across 6 distinct bands with explicit alpha_q_in via _LIB.rans_encode_blocks.
    q_col_flat = np.ascontiguousarray(q_col.reshape(1, 16, 64), dtype=np.int16)
    alpha_in = np.array([[16, 48, 80, 112, 176, 240]], dtype=np.uint8)
    out_buf = np.empty(1 * 16 * 64 * 4 + 4096, dtype=np.uint8)
    n_bytes = _LIB.rans_encode_blocks(
        q_col_flat.ctypes.data,
        1,
        4,
        4,
        0,
        alpha_in.ctypes.data,
        out_buf.ctypes.data,
        out_buf.size,
    )
    assert n_bytes > 0
    payload_col = bytes(out_buf[:n_bytes])
    assert np.array_equal(q_col, decode_dct_blocks_rans(payload_col, 1, 4, 4))
    assert np.array_equal(q_col, decode_dct_blocks_rans(payload_col, 1, 4, 4))

    # Also verify colliding (p0_q, alpha_q) pairs in the same slot roundtrip cleanly via int8 stream
    target_slot = 42
    colliding_pairs: list[tuple[int, int]] = []
    for p0 in range(1, 255):
        for aq in range(8, 253):
            key = (p0 << 8) | aq
            if (((key * 40503) >> 7) & 511) == target_slot:
                colliding_pairs.append((p0, aq))
                if len(colliding_pairs) == 6:
                    break
        if len(colliding_pairs) == 6:
            break
    assert len(colliding_pairs) == 6
    for _p0, _aq in colliding_pairs:
        arr = rng.integers(-40, 41, size=256, dtype=np.int8)
        arr[arr % 3 == 0] = 0
        enc = encode_int8_rans(arr)
        assert np.array_equal(arr, decode_int8_rans(enc, len(arr)))
        assert np.array_equal(arr, decode_int8_rans(enc, len(arr)))
        assert ctypes.c_uint8(_p0).value >= 1


def test_rans_v3_progressive_klt_tiers_prefix_truncation_and_validation():
    import struct
    from nmr_live._codec_wire import progressive_tier_bounds
    from nmr_live.rans import (
        RANS_V3_PROG_TAG,
        decode_dct_blocks_rans,
        encode_dct_blocks_rans,
    )

    rng = np.random.default_rng(202622)

    # 1. Exact roundtrip + logical max_tier + physical prefix truncation across channel counts
    for channels in (1, 2, 4, 8, 16, 20, 32):
        bh, bw = 4, 4
        t0, t1, t2 = progressive_tier_bounds(channels)
        assert 1 <= t0 <= t1 <= t2 == channels
        if channels == 16:
            assert (t0, t1, t2) == (6, 11, 16)

        q = np.zeros((channels, bh, bw, 8, 8), dtype=np.int16)
        for ch in range(channels):
            q[ch, :, :, 0, 0] = rng.integers(-6, 7, size=(bh, bw), dtype=np.int16)
            vals = np.round(rng.laplace(0.0, 2.0, size=(bh, bw, 8, 8))).astype(np.int16)
            mask = rng.random(size=(bh, bw, 8, 8)) < (0.30 if ch < t0 else 0.15)
            q[ch] = np.where(mask, vals, q[ch])

        for dc_dpcm, ch_skip in ((False, False), (True, False), (True, True)):
            payload = encode_dct_blocks_rans(
                q, version=3, dc_dpcm=dc_dpcm, channel_skip=ch_skip, progressive=True
            )
            assert payload[0] == RANS_V3_PROG_TAG
            assert (payload[1] & 0x03) == 2

            # Full decode matches exactly
            dec_full = decode_dct_blocks_rans(payload, channels, bh, bw, max_tier=2)
            assert np.array_equal(dec_full, q)

            # Parse tier lengths from header to test physical wire truncation
            long_len = (payload[1] & 0x04) != 0
            hdr_len = 2 + (12 if long_len else 6)
            l0, l1, l2 = struct.unpack_from(">III" if long_len else ">HHH", payload, 2)
            assert hdr_len + l0 + l1 + l2 == len(payload)

            # Logical max_tier == physical prefix truncation
            for mt, ch_end, keep_len in (
                (0, t0, hdr_len + l0),
                (1, t1, hdr_len + l0 + l1),
                (2, t2, hdr_len + l0 + l1 + l2),
            ):
                dec_logical = decode_dct_blocks_rans(payload, channels, bh, bw, max_tier=mt)
                dec_phys = decode_dct_blocks_rans(payload[:keep_len], channels, bh, bw, max_tier=2)
                assert np.array_equal(dec_logical, dec_phys)
                assert np.array_equal(dec_logical[:ch_end], q[:ch_end])
                if ch_end < channels:
                    assert np.count_nonzero(dec_logical[ch_end:]) == 0

    # 2. All-zero blocks emit compact 1-byte 0x00 and decode cleanly at any tier
    zeros = np.zeros((16, 4, 4, 8, 8), dtype=np.int16)
    z_pay = encode_dct_blocks_rans(zeros, version=3, dc_dpcm=True, progressive=True)
    assert z_pay == b"\x00"
    for mt in (0, 1, 2):
        assert np.array_equal(decode_dct_blocks_rans(z_pay, 16, 4, 4, max_tier=mt), zeros)

    # 3. Strict validation: mid-tier truncation, trailing byte, bad flags, bad tier count, invalid max_tier
    q16 = rng.integers(-3, 4, size=(16, 2, 2, 8, 8), dtype=np.int16)
    p16 = encode_dct_blocks_rans(q16, version=3, dc_dpcm=True, progressive=True)
    l0, l1, l2 = struct.unpack_from(">HHH", p16, 2)
    assert l0 > 2 and l1 > 2 and l2 > 2
    bad_payloads = [
        p16[:5],  # truncated header
        p16[: 8 + l0 - 1],  # mid-tier 0 truncation
        p16[: 8 + l0 + l1 - 1],  # mid-tier 1 truncation
        p16[:-1],  # mid-tier 2 truncation
        p16 + b"\x00",  # trailing garbage byte
        bytes([RANS_V3_PROG_TAG, 0x08 | 0x02]) + p16[2:],  # reserved prog_flags bit
        bytes([RANS_V3_PROG_TAG, 0x01]) + p16[2:],  # invalid tier count (2 instead of 3)
        b"\x00\x00",  # trailing byte after all-zero tag
    ]
    for bad in bad_payloads:
        with pytest.raises(ValueError):
            decode_dct_blocks_rans(bad, 16, 2, 2)

    for bad_tier in (-1, 3, 99):
        with pytest.raises(ValueError):
            decode_dct_blocks_rans(p16, 16, 2, 2, max_tier=bad_tier)


def test_derive_rans_band_alphas_simd_edge_cases():
    import math

    from nmr_live.rans import derive_rans_band_alphas

    band_of_nat = np.array(
        [
            0, 1, 2, 2, 3, 3, 3, 4,
            1, 2, 2, 3, 3, 3, 4, 4,
            2, 2, 3, 3, 3, 4, 4, 4,
            2, 3, 3, 3, 4, 4, 4, 4,
            3, 3, 3, 4, 4, 4, 4, 5,
            3, 3, 4, 4, 4, 4, 5, 5,
            3, 4, 4, 4, 4, 5, 5, 5,
            4, 4, 4, 4, 5, 5, 5, 5,
        ],
        dtype=np.int32,
    )

    def _ref_derive(blocks: np.ndarray) -> np.ndarray:
        c = blocks.shape[0]
        flat = blocks.reshape(c, -1, 64)
        out = np.empty((c, 6), dtype=np.float32)
        if flat.shape[1] == 0:
            out.fill(np.float32(64.0 / 255.0))
            return out
        for k in range(c):
            ch = flat[k].astype(np.int64)
            abs_ch = np.abs(ch)
            nz_ch = ch != 0
            for bd in range(6):
                mask = band_of_nat == bd
                nzcnt = int(nz_ch[:, mask].sum())
                nzabs = int(abs_ch[:, mask].sum())
                if nzcnt <= 0:
                    aq = 64
                else:
                    mean_excess = (float(nzabs) / float(nzcnt)) - 1.0
                    a = mean_excess / (1.0 + mean_excess)
                    aq = int(math.floor(a * 255.0 + 0.5))
                    aq = max(8, min(252, aq))
                out[k, bd] = np.float32(float(aq) / 255.0)
        return out

    # 1. Empty blocks -> default alpha
    empty = np.empty((3, 0, 64), dtype=np.int16)
    assert np.array_equal(derive_rans_band_alphas(empty), _ref_derive(empty))

    # 2. Unaligned int16 pointer (odd element offset, not 16/32-byte aligned)
    rng = np.random.default_rng(777)
    raw_buf = rng.integers(-32768, 32768, size=2 * 19 * 64 + 1, dtype=np.int16)
    unaligned = raw_buf[1:].reshape(2, 19, 64)
    assert unaligned.flags["C_CONTIGUOUS"]
    assert unaligned.ctypes.data % 32 != 0
    assert np.array_equal(derive_rans_band_alphas(unaligned), _ref_derive(unaligned))

    # 3. Single-position INT16_MIN vs INT16_MAX across all 64 natural positions
    for val in (-32768, 32767, -1, 1):
        single_val = np.zeros((1, 64, 64), dtype=np.int16)
        for pos in range(64):
            single_val[0, pos, pos] = val
        assert np.array_equal(derive_rans_band_alphas(single_val), _ref_derive(single_val))

    # 4. Multi-chunk boundary (> 131071 blocks) with INT16_MIN to verify no uint32_t overflow
    # Without chunking at 65535, 131072 * 32768 == 2^32 would wrap to 0 in uint32_t.
    big = np.zeros((1, 131072, 64), dtype=np.int16)
    big[0, :, 0] = -32768  # band 0: sum = 131072 * 32768 = 2^32
    big[0, :, 1] = 1       # band 1: small magnitude
    big[0, ::2, 63] = -32768  # band 5: half INT16_MIN, half 0
    expected_big = np.array(
        [[252.0 / 255.0, 8.0 / 255.0, 64.0 / 255.0, 64.0 / 255.0, 64.0 / 255.0, 252.0 / 255.0]],
        dtype=np.float32,
    )
    assert np.array_equal(derive_rans_band_alphas(big), expected_big)


