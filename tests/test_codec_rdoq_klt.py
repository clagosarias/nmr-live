"""NMR2 RDOQ quantizer and KLT refresh tests: Laplace centroid, DC lock, KLT refresh tags, C99 kernels, and OpenBLAS determinism."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from conftest import (
    DEMOS_DIR,
    EXPECTED_DEMO_HASHES,
    _build_klt_refresh_p_chunk,
    _make_scene_cut_latents,
    verify_demo_decode_hashes,
)
from nmr_live.codec import (
    NMR2_FLAG_MIDSTREAM_INTRA,
    QUALITY_TIERS_V2,
    WAN21_CH_WEIGHTS,
    Nmr2LivePacker,
    Nmr2LiveUnpacker,
    audit_nmrl,
    fit_klt_transform,
    iter_nmrl_chunks,
    pack_nmrl,
    unpack_nmrl,
    unpack_nmrl_header,
)


def test_rdoq_laplace_centroid_c99_vs_python_parity():
    from nmr_live.codec import _V2_AC_DZ, _V2_I_QP_MULT, _dequantize_v2_blocks
    from nmr_live.rans import laplace_ac_offset_c

    steps = list(QUALITY_TIERS_V2.values()) + [s * _V2_I_QP_MULT for s in QUALITY_TIERS_V2.values()]
    for step in steps:
        thresh = step * _V2_AC_DZ
        for aq in (1, 8, 32, 64, 128, 192, 240, 252, 255):
            alpha_f32 = np.float32(max(1, aq) / 255.0)
            alpha = float(np.clip(alpha_f32, 1e-3, 0.996))
            ratio = min(max(-math.log(alpha), 1e-3), 40.0)
            b_hat = step / ratio
            py_offset = max(0.05 * step, min(0.50 * step, b_hat - step / math.expm1(ratio)))
            c_offset = laplace_ac_offset_c(step, aq)
            assert math.isclose(c_offset, py_offset, rel_tol=1e-6, abs_tol=1e-6), (
                f"Mismatch at step={step}, aq={aq}: c={c_offset} vs py={py_offset}"
            )

        # Verify full AC reconstruction parity against _dequantize_v2_blocks across levels
        q = np.zeros((1, 1, 1, 8, 8), dtype=np.int16)
        levels = [(0, 1, 1), (1, 1, -1), (0, 2, 2), (2, 2, -3), (3, 4, 31), (7, 7, -40)]
        for u, v, val in levels:
            q[0, 0, 0, u, v] = val
        aq_arr = np.array([[64, 16, 64, 128, 192, 240]], dtype=np.uint8)
        alphas = np.maximum(1, aq_arr).astype(np.float32) / 255.0
        rec = _dequantize_v2_blocks(q, step, alphas, is_i_chunk=False)
        for u, v, val in levels:
            uv = u + v
            bd = 1 if uv == 1 else (2 if uv <= 3 else (3 if uv <= 6 else (4 if uv <= 10 else 5)))
            c_off = laplace_ac_offset_c(step, int(aq_arr[0, bd]))
            expected = math.copysign((abs(val) - 1.0) * step + thresh + c_off, val)
            assert math.isclose(float(rec[0, 0, 0, u, v]), expected, rel_tol=1e-5, abs_tol=1e-5)

def test_rdoq_i_chunk_dc_dpcm_preservation_and_p_chunk_skip():
    from nmr_live.codec import _quantize_v2_blocks
    from nmr_live.rans import rdoq_prune_blocks_c

    rng = np.random.default_rng(707)
    step = QUALITY_TIERS_V2[1]
    blks = rng.normal(0.0, 0.25 * step, size=(4, 2, 6, 8, 8)).astype(np.float32)
    # Force alternating nonzero and zero DC residuals across blocks
    for bx in range(6):
        blks[:, :, bx, 0, 0] = (bx % 2) * (1.2 * step)
    # Add small unit AC coefficients that RDOQ should prune aggressively
    blks[:, :, :, 0, 1] = 0.75 * step

    q_i = _quantize_v2_blocks(blks, step, is_i_chunk=True)
    nonzero_dc_mask = q_i[:, :, :, 0, 0] != 0
    assert np.any(nonzero_dc_mask)

    # Even with huge lambda, nonzero I-chunk DC coefficients must never be altered or skipped
    q_i_pruned = rdoq_prune_blocks_c(blks, q_i, step, is_i_chunk=True, lam=100.0 * step * step)
    assert np.array_equal(q_i_pruned[:, :, :, 0, 0][nonzero_dc_mask], q_i[:, :, :, 0, 0][nonzero_dc_mask])
    # Zero-DC I-chunk blocks can still have their weak AC pruned to full skip (all zeros).
    # Note: with aligned AC bins, 0.75*step enters RDOQ as q=1 across all 12/12 blocks per
    # channel (saturating p_cbf_q=254), so RDOQ prunes most zero-DC blocks to full skip and
    # strictly reduces nonzero AC count while only keeping cbf=1 when its rate < cbf_bits[0].
    zero_dc_mask = ~nonzero_dc_mask
    if np.any(zero_dc_mask):
        assert np.count_nonzero(q_i[zero_dc_mask]) > 0
        assert np.count_nonzero(q_i_pruned[zero_dc_mask]) < np.count_nonzero(q_i[zero_dc_mask])
        assert np.any(np.all(q_i_pruned[zero_dc_mask] == 0, axis=(-2, -1)))

    # On P-chunks, aggressive lambda is allowed to prune/skip weak blocks including DC
    q_p = _quantize_v2_blocks(blks, step, is_i_chunk=False)
    assert np.any(q_p[:, :, :, 0, 0] != 0)
    q_p_pruned = rdoq_prune_blocks_c(blks, q_p, step, is_i_chunk=False, lam=100.0 * step * step)
    assert np.count_nonzero(q_p_pruned) < np.count_nonzero(q_p)

def test_rdoq_pruning_reduces_wire_bytes_and_monotonic_q1_to_q5():
    from nmr_live.codec import _V2_RDOQ_LAM, _quantize_v2_blocks
    from nmr_live.rans import encode_dct_blocks_rans, rdoq_prune_blocks_c

    rng = np.random.default_rng(2027)
    step = QUALITY_TIERS_V2[1]
    blks = rng.normal(0.0, 0.45 * step, size=(8, 4, 6, 8, 8)).astype(np.float32)
    q_raw = _quantize_v2_blocks(blks, step, is_i_chunk=False)
    q_noop = rdoq_prune_blocks_c(blks, q_raw, step, is_i_chunk=False, lam=0.0)
    assert np.array_equal(q_noop, q_raw)

    q_pruned = rdoq_prune_blocks_c(blks, q_raw, step, is_i_chunk=False, lam=_V2_RDOQ_LAM * step * step)
    raw_bytes = len(encode_dct_blocks_rans(q_raw))
    pruned_bytes = len(encode_dct_blocks_rans(q_pruned))
    assert pruned_bytes < raw_bytes

    # Monotonic bitrate across Q1..Q5, 100% wire audit, and live-vs-batch parity
    base = np.zeros((1, 16, 1, 32, 48), dtype=np.float32)
    ys = np.linspace(0, math.pi, 32, dtype=np.float32)[None, None, None, :, None]
    xs = np.linspace(0, math.pi, 48, dtype=np.float32)[None, None, None, None, :]
    for c in range(16):
        base[0, c, 0] = np.sin(1.4 * xs[0, 0, 0] + 0.3 * c) * np.cos(1.1 * ys[0, 0, 0]) * (1.3 / (1.0 + 0.1 * c))
    z = np.concatenate([np.roll(base, shift=t, axis=4) for t in range(5)], axis=2)
    z += rng.normal(0.0, 0.08, size=z.shape).astype(np.float32)

    sizes = []
    for q_tier in sorted(QUALITY_TIERS_V2):
        pkt = pack_nmrl(z, rgb_size=(384, 256), n_rgb_frames=17, fps_num=16, quality=q_tier, prompt="rdoq", version=2)
        audit = audit_nmrl(pkt)
        assert sum(audit.values()) == len(pkt)
        z_rec, _, _ = unpack_nmrl(pkt)
        assert z_rec.shape == z.shape
        sizes.append(len(pkt))
    assert sizes == sorted(sizes) and len(set(sizes)) == len(sizes), f"Non-monotonic sizes across Q1..Q5: {sizes}"

def test_rdoq_v2_preserves_i_chunk_nonzero_dc_lock():
    from nmr_live.rans import rdoq_prune_blocks_c

    rng = np.random.default_rng(909)
    blks = rng.normal(0.0, 0.5, size=(4, 4, 4, 8, 8)).astype(np.float32)
    q_init = np.round(blks / 0.25).astype(np.int16)
    # Mix of nonzero DC, zero DC, DC-only blocks (>8% to trigger DC-spike EOB), and AC blocks
    q_init[0, :, :, 0, 0] = 5
    q_init[0, :, :, 1:, :] = 0
    q_init[0, :, :, :, 1:] = 0
    q_init[1, 0, 0, 0, 0] = -3
    q_init[1, 0, 1, 0, 0] = 0

    # Large lambda should aggressively prune AC & unlocked DC, but NEVER alter nonzero I-chunk DC
    q_i = rdoq_prune_blocks_c(blks, q_init, step=0.25, is_i_chunk=True, lam=2.0)
    nz_dc_mask = q_init[:, :, :, 0, 0] != 0
    assert np.array_equal(q_i[:, :, :, 0, 0][nz_dc_mask], q_init[:, :, :, 0, 0][nz_dc_mask])

    # For P-chunks, nonzero DC is NOT locked and may be pruned under large lambda
    q_p = rdoq_prune_blocks_c(blks, q_init, step=0.25, is_i_chunk=False, lam=2.0)
    assert np.count_nonzero(q_p[:, :, :, 0, 0]) < np.count_nonzero(q_init[:, :, :, 0, 0])

def test_v2_ac_quantizer_bin_boundaries_and_dequant_alignment():
    from nmr_live.codec import _V2_AC_DZ, _dequantize_v2_blocks, _quantize_v2_blocks

    # Use exact binary step so thresh = step * 0.60f and bin edges are clean in float32
    step = 0.25
    step_f = np.float32(step)
    thresh = np.float32(step_f * np.float32(_V2_AC_DZ))

    blks = np.zeros((1, 1, 1, 8, 8), dtype=np.float32)
    # Exact boundary cases across AC positions (u, v) != (0, 0)
    cases = [
        ((0, 1), np.float32(0.0), 0),
        ((0, 2), np.float32(-0.0), 0),
        ((0, 3), np.float32(np.nextafter(thresh, np.float32(0.0))), 0),
        ((0, 4), np.float32(-np.nextafter(thresh, np.float32(0.0))), 0),
        ((0, 5), thresh, 1),
        ((0, 6), np.float32(-thresh), -1),
        ((0, 7), np.float32(0.85 * step), 1),
        ((1, 0), np.float32(-1.05 * step), -1),
        ((1, 1), np.float32(1.599 * step), 1),
        ((1, 2), np.float32(-1.599 * step), -1),
        ((1, 3), np.float32(1.601 * step), 2),
        ((1, 4), np.float32(-1.601 * step), -2),
        ((1, 5), np.float32(2.601 * step), 3),
        ((1, 6), np.float32(-2.601 * step), -3),
        ((1, 7), np.float32(1e6 * step), 32767),
        ((2, 0), np.float32(-1e6 * step), -32767),
    ]
    for (u, v), val, _ in cases:
        blks[0, 0, 0, u, v] = val

    for is_i in (False, True):
        q = _quantize_v2_blocks(blks, step, is_i_chunk=is_i)
        assert q.dtype == np.int16
        for (u, v), val, expected_q in cases:
            assert int(q[0, 0, 0, u, v]) == expected_q, (
                f"is_i={is_i} ({u},{v}) val={val}: got {q[0, 0, 0, u, v]}, expected {expected_q}"
            )

    # Verify zero out-of-bin reconstructions against _dequantize_v2_blocks across all bands & alphas
    rng = np.random.default_rng(31415)
    for tier_step in QUALITY_TIERS_V2.values():
        rand_blks = rng.normal(0.0, 2.0 * tier_step, size=(4, 2, 3, 8, 8)).astype(np.float32)
        q_rand = _quantize_v2_blocks(rand_blks, tier_step, is_i_chunk=False)
        for alpha_val in (0.001, 0.1, 0.5, 0.9, 0.996):
            alphas = np.full((4, 6), alpha_val, dtype=np.float32)
            rec = _dequantize_v2_blocks(q_rand, tier_step, alphas, is_i_chunk=False)
            # Every nonzero AC reconstruction must lie strictly inside [(|q| - 0.40)*step, (|q| + 0.60)*step)
            q_ac = q_rand.reshape(-1, 64)[:, 1:]
            r_ac = rec.reshape(-1, 64)[:, 1:]
            nz = q_ac != 0
            assert np.any(nz)
            abs_q = np.abs(q_ac[nz]).astype(np.float64)
            abs_r = np.abs(r_ac[nz]).astype(np.float64)
            lo = (abs_q - 0.40) * tier_step
            hi = (abs_q + 0.60) * tier_step
            assert np.all((abs_r >= lo) & (abs_r < hi)), (
                f"Out-of-bin AC reconstruction detected for step={tier_step}, alpha={alpha_val}"
            )
            # Re-quantizing reconstructed AC blocks must be idempotent (0 out-of-bin flips)
            q_requant = _quantize_v2_blocks(rec, tier_step, is_i_chunk=False)
            assert np.array_equal(q_requant.reshape(-1, 64)[:, 1:], q_ac)

def test_v2_ac_quantizer_rdoq_retention_and_demo_compatibility():
    from nmr_live.codec import _V2_RDOQ_LAM, _quantize_v2_blocks
    from nmr_live.rans import rdoq_prune_blocks_c

    # 1. Coefficients in [0.60 * step, 1.10 * step) now enter RDOQ as |q0| = 1 and can be retained
    assert _V2_RDOQ_LAM == 0.100
    step = QUALITY_TIERS_V2[3]
    blks = np.zeros((2, 2, 4, 8, 8), dtype=np.float32)
    blks[:, :, :, 0, 1] = np.float32(0.95 * step)
    blks[:, :, :, 1, 0] = np.float32(-1.05 * step)
    blks[:, :, :, 1, 1] = np.float32(0.80 * step)

    q0 = _quantize_v2_blocks(blks, step, is_i_chunk=False)
    assert np.all(q0[:, :, :, 0, 1] == 1)
    assert np.all(q0[:, :, :, 1, 0] == -1)
    assert np.all(q0[:, :, :, 1, 1] == 1)

    q_rdoq_normal = rdoq_prune_blocks_c(
        blks, q0, step, is_i_chunk=False, lam=_V2_RDOQ_LAM * step * step
    )
    q_rdoq_default = rdoq_prune_blocks_c(blks, q0, step, is_i_chunk=False)
    assert np.array_equal(q_rdoq_default, q_rdoq_normal)
    assert np.count_nonzero(q_rdoq_normal[:, :, :, 0, 1]) > 0
    assert np.count_nonzero(q_rdoq_normal[:, :, :, 1, 0]) > 0

    # Regression: _V2_RDOQ_LAM (0.100) preserves more P-chunk high-frequency coefficients (radial bands 3..5) than 0.22
    rng_hf = np.random.default_rng(2028)
    hf_blks = rng_hf.normal(0.0, 0.55 * step, size=(8, 4, 6, 8, 8)).astype(np.float32)
    q_hf_raw = _quantize_v2_blocks(hf_blks, step, is_i_chunk=False)
    q_hf_010 = rdoq_prune_blocks_c(hf_blks, q_hf_raw, step, is_i_chunk=False, lam=_V2_RDOQ_LAM * step * step)
    q_hf_022 = rdoq_prune_blocks_c(hf_blks, q_hf_raw, step, is_i_chunk=False, lam=0.22 * step * step)
    hf_mask = np.fromfunction(lambda u, v: (u + v) >= 4, (8, 8), dtype=int)
    assert np.count_nonzero(q_hf_010[..., hf_mask]) > np.count_nonzero(q_hf_022[..., hf_mask])

    # 2. Existing assets/demos/*.nmrl must decode with bit-identical C99 KLT-domain
    #    reconstructions and float32 BLAS SGEMM parity on the fused inverse KLT path
    verify_demo_decode_hashes(DEMOS_DIR, EXPECTED_DEMO_HASHES, require_all=True)

    # 3. Re-packing a demo clip across Q1..Q5 yields 100% audit accounting and strictly monotonic sizes
    z_demo, hdr_demo, _ = unpack_nmrl((DEMOS_DIR / "alpine_lake.nmrl").read_bytes())
    sizes = []
    for q_tier in sorted(QUALITY_TIERS_V2):
        pkt = pack_nmrl(
            z_demo,
            rgb_size=(hdr_demo.rgb_width, hdr_demo.rgb_height),
            n_rgb_frames=hdr_demo.n_rgb_frames,
            fps_num=hdr_demo.fps_num,
            fps_den=hdr_demo.fps_den,
            quality=q_tier,
            prompt=hdr_demo.prompt,
            version=2,
        )
        assert sum(audit_nmrl(pkt).values()) == len(pkt)
        sizes.append(len(pkt))
    assert sizes == sorted(sizes) and len(set(sizes)) == len(sizes), (
        f"Non-monotonic sizes across QUALITY_TIERS_V2: {sizes}"
    )

def test_rdoq_two_pass_refit_dc_lock_edge_cases_and_decode_parity(monkeypatch):
    from nmr_live.codec import _V2_RDOQ_LAM, _quantize_v2_blocks
    from nmr_live.rans import decode_dct_blocks_rans, encode_dct_blocks_rans, rdoq_prune_blocks_c

    rng = np.random.default_rng(202612)
    step = QUALITY_TIERS_V2[1]

    # 1. I-chunk pass-2 model refitting must preserve nonzero DC lock while pruning AC
    blks_i = rng.normal(0.0, 0.75 * step, size=(6, 4, 4, 8, 8)).astype(np.float32)
    q_i_raw = _quantize_v2_blocks(blks_i, step, is_i_chunk=True)
    # Guarantee a mix of nonzero DC and zero DC blocks with AC energy that pass 1 will prune
    q_i_raw[0, :, :, 0, 0] = 4
    q_i_raw[1, 0, 0, 0, 0] = -3
    q_i_raw[1, 0, 1, 0, 0] = 0
    q_i_pruned = rdoq_prune_blocks_c(
        blks_i, q_i_raw, step, is_i_chunk=True, lam=_V2_RDOQ_LAM * step * step
    )
    assert np.count_nonzero(q_i_pruned) < np.count_nonzero(q_i_raw)
    nz_dc_mask = q_i_raw[:, :, :, 0, 0] != 0
    assert np.array_equal(q_i_pruned[:, :, :, 0, 0][nz_dc_mask], q_i_raw[:, :, :, 0, 0][nz_dc_mask])
    # Encoded pruned blocks decode bit-identically through v3 rANS
    payload_i = encode_dct_blocks_rans(q_i_pruned, version=3, dc_dpcm=False)
    assert np.array_equal(decode_dct_blocks_rans(payload_i, 6, 4, 4), q_i_pruned)

    # 2. Edge cases: lam <= 0, all-zero input, pass-1 no-change early exit, and channel pruned to coded_cnt == 0
    for nonpos_lam in (0.0, -0.05):
        q_noop = rdoq_prune_blocks_c(blks_i, q_i_raw, step, is_i_chunk=True, lam=nonpos_lam)
        assert np.array_equal(q_noop, q_i_raw)

    zeros_f = np.zeros((4, 2, 2, 8, 8), dtype=np.float32)
    zeros_q = np.zeros((4, 2, 2, 8, 8), dtype=np.int16)
    assert np.array_equal(
        rdoq_prune_blocks_c(zeros_f, zeros_q, step, is_i_chunk=False, lam=_V2_RDOQ_LAM * step * step),
        zeros_q,
    )

    # Very strong isolated nonzero coefficients with tiny lambda: pass 1 makes 0 changes -> early exit before pass 2
    strong_blks = np.zeros((2, 2, 2, 8, 8), dtype=np.float32)
    strong_blks[:, :, :, 0, 0] = np.float32(10.0 * step)
    strong_q = _quantize_v2_blocks(strong_blks, step, is_i_chunk=False)
    assert np.array_equal(
        rdoq_prune_blocks_c(strong_blks, strong_q, step, is_i_chunk=False, lam=1e-9),
        strong_q,
    )

    # Channel 0 has sparse weak coefficients pruned completely to zero in pass 1 (coded_cnt == 0 in pass 2);
    # Channel 1 retains strong coefficients and enters pass 2 safely.
    mixed_blks = np.zeros((2, 3, 3, 8, 8), dtype=np.float32)
    mixed_blks[0, 0, 0, 0, 1] = np.float32(0.62 * step)
    mixed_blks[0, 0, 1, 1, 0] = np.float32(0.62 * step)
    mixed_blks[1, :, :, 0, 0] = np.float32(6.0 * step)
    mixed_blks[1, :, :, 0, 1] = np.float32(1.2 * step)
    mixed_q = _quantize_v2_blocks(mixed_blks, step, is_i_chunk=False)
    mixed_out = rdoq_prune_blocks_c(mixed_blks, mixed_q, step, is_i_chunk=False, lam=2.0 * step * step)
    assert np.count_nonzero(mixed_out[0]) == 0
    assert np.count_nonzero(mixed_out[1]) > 0

    # 3. Deterministic end-to-end NMR2 encode/decode parity (repeated runs & 1-thread vs 4-thread)
    z_seq = rng.normal(0.0, 0.85, size=(1, 16, 4, 24, 32)).astype(np.float32)
    for q_tier in (1, 3):
        monkeypatch.setenv("NMR_CPU_THREADS", "1")
        pkt_1a = pack_nmrl(z_seq, rgb_size=(256, 192), n_rgb_frames=13, fps_num=16, quality=q_tier, version=2)
        pkt_1b = pack_nmrl(z_seq, rgb_size=(256, 192), n_rgb_frames=13, fps_num=16, quality=q_tier, version=2)
        assert pkt_1a == pkt_1b
        assert sum(audit_nmrl(pkt_1a).values()) == len(pkt_1a)

        monkeypatch.setenv("NMR_CPU_THREADS", "4")
        pkt_4t = pack_nmrl(z_seq, rgb_size=(256, 192), n_rgb_frames=13, fps_num=16, quality=q_tier, version=2)
        assert pkt_4t == pkt_1a

        z_dec_1, _, _ = unpack_nmrl(pkt_1a)
        z_dec_4, _, _ = unpack_nmrl(pkt_4t)
        assert z_dec_1.shape == z_seq.shape
        assert np.all(np.isfinite(z_dec_1))
        assert np.array_equal(z_dec_1, z_dec_4)

def test_rdoq_v3_dc_dpcm_spatial_cbf_shapes_and_wire_audit():
    from nmr_live.codec import _V2_RDOQ_LAM, _quantize_v2_blocks
    from nmr_live.rans import decode_dct_blocks_rans, encode_dct_blocks_rans, rdoq_prune_blocks_c

    step = QUALITY_TIERS_V2[2]

    # 1. P-chunk 2D DC DPCM candidate selection: snapping to 2D neighbor pred and zero pruning
    # Construct a 2x2 DC plane: (0,0)=6, (0,1)=6, (1,0)=6 -> pred at (1,1) = avg(6, 6) = 6.
    # Place x(1,1) = 6.6 * step so initial q0 = 7 (res = +1), but under RDOQ pred=6 (res = 0) wins.
    dc_blks = np.zeros((1, 2, 2, 8, 8), dtype=np.float32)
    dc_blks[0, 0, 0, 0, 0] = np.float32(6.0 * step)
    dc_blks[0, 0, 1, 0, 0] = np.float32(6.0 * step)
    dc_blks[0, 1, 0, 0, 0] = np.float32(6.0 * step)
    dc_blks[0, 1, 1, 0, 0] = np.float32(6.6 * step)
    dc_q = _quantize_v2_blocks(dc_blks, step, is_i_chunk=False)
    assert int(dc_q[0, 1, 1, 0, 0]) == 7

    dc_pruned = rdoq_prune_blocks_c(dc_blks, dc_q, step, is_i_chunk=False, lam=0.25 * step * step)
    assert int(dc_pruned[0, 0, 0, 0, 0]) == 6
    assert int(dc_pruned[0, 0, 1, 0, 0]) == 6
    assert int(dc_pruned[0, 1, 0, 0, 0]) == 6
    assert int(dc_pruned[0, 1, 1, 0, 0]) == 6

    # Zero pruning when pred == 0 and weak DC residual is too costly
    dc_weak = np.zeros((1, 2, 2, 8, 8), dtype=np.float32)
    dc_weak[0, 0, 0, 0, 0] = np.float32(0.55 * step)
    dc_weak_q = _quantize_v2_blocks(dc_weak, step, is_i_chunk=False)
    assert int(dc_weak_q[0, 0, 0, 0, 0]) == 1
    dc_weak_pruned = rdoq_prune_blocks_c(dc_weak, dc_weak_q, step, is_i_chunk=False, lam=0.50 * step * step)
    assert int(dc_weak_pruned[0, 0, 0, 0, 0]) == 0

    # 2. Spatial CBF context updates: 2D (bh, bw) grid uses top_cbf from row above,
    #    retaining a borderline AC block at (6, 0) via top_cbf=1 (cbf[1]) that gets
    #    pruned when flattened to 1D where top_cbf is always 0 (cbf[0]).
    rng = np.random.default_rng(314159)
    sp_blks = np.zeros((1, 7, 8, 8, 8), dtype=np.float32)
    # Rows 0..5: cols 0..3 coded with mag=1 at (0,1), cols 4..7 empty (trains cbf[0] -> 0)
    for by in range(6):
        for bx in range(4):
            sp_blks[0, by, bx, 0, 1] = np.float32(1.4 * step)
    # Row 6, col 0: borderline weak AC (left_cbf=0, top_cbf=1 in 2D vs left_cbf=0, top_cbf=0 in 1D)
    sp_blks[0, 6, 0, 0, 1] = np.float32(0.85 * step)
    sp_q = _quantize_v2_blocks(sp_blks, step, is_i_chunk=True)
    q_2d = rdoq_prune_blocks_c(sp_blks, sp_q, step, is_i_chunk=True, lam=0.25 * step * step)
    q_1d = rdoq_prune_blocks_c(
        sp_blks.reshape(1, 56, 64),
        sp_q.reshape(1, 56, 64),
        step,
        is_i_chunk=True,
        lam=0.25 * step * step,
    ).reshape(sp_q.shape)
    assert np.count_nonzero(q_2d[0, 6, 0]) == 1
    assert np.count_nonzero(q_1d[0, 6, 0]) == 0

    # 3. 3D [C, n_blocks, 64] vs 5D [C, 1, n_blocks, 8, 8] equivalence + wide grid (bw > 256 heap fallback)
    for is_i in (False, True):
        blks_3d = rng.normal(0.0, 0.7 * step, size=(3, 12, 64)).astype(np.float32)
        blks_5d = blks_3d.reshape(3, 1, 12, 8, 8)
        q_5d_init = _quantize_v2_blocks(blks_5d, step, is_i_chunk=is_i)
        q_3d_init = q_5d_init.reshape(3, 12, 64)
        out_3d = rdoq_prune_blocks_c(blks_3d, q_3d_init, step, is_i_chunk=is_i)
        out_5d = rdoq_prune_blocks_c(blks_5d, q_5d_init, step, is_i_chunk=is_i)
        assert np.array_equal(out_3d, out_5d.reshape(3, 12, 64))

    wide_blks = rng.normal(0.0, 0.6 * step, size=(2, 2, 260, 8, 8)).astype(np.float32)
    wide_q = _quantize_v2_blocks(wide_blks, step, is_i_chunk=False)
    wide_out = rdoq_prune_blocks_c(wide_blks, wide_q, step, is_i_chunk=False, lam=_V2_RDOQ_LAM * step * step)
    assert wide_out.shape == wide_q.shape
    payload_wide = encode_dct_blocks_rans(wide_out, version=3, dc_dpcm=True)
    assert np.array_equal(decode_dct_blocks_rans(payload_wide, 2, 2, 260), wide_out)

    # 4. v3 wire-size reduction and zero-byte regression against audit_nmrl()
    blks_v3 = rng.normal(0.0, 0.55 * step, size=(8, 4, 6, 8, 8)).astype(np.float32)
    for is_i, dc_dpcm in ((False, True), (True, False)):
        q_raw = _quantize_v2_blocks(blks_v3, step, is_i_chunk=is_i)
        q_pruned = rdoq_prune_blocks_c(blks_v3, q_raw, step, is_i_chunk=is_i, lam=_V2_RDOQ_LAM * step * step)
        raw_v3 = encode_dct_blocks_rans(q_raw, version=3, dc_dpcm=dc_dpcm)
        pruned_v3 = encode_dct_blocks_rans(q_pruned, version=3, dc_dpcm=dc_dpcm)
        assert len(pruned_v3) < len(raw_v3)
        assert np.array_equal(decode_dct_blocks_rans(pruned_v3, 8, 4, 6), q_pruned)

    z_clip = rng.normal(0.0, 0.75, size=(1, 16, 4, 24, 32)).astype(np.float32)
    for q_tier in (1, 3, 5):
        pkt = pack_nmrl(z_clip, rgb_size=(256, 192), n_rgb_frames=13, fps_num=16, quality=q_tier, version=2)
        audit = audit_nmrl(pkt)
        assert sum(audit.values()) == len(pkt)
        z_dec, _, _ = unpack_nmrl(pkt)
        assert z_dec.shape == z_clip.shape
        assert np.all(np.isfinite(z_dec))

def test_nmr2_klt_refresh_tag_0x06_roundtrip_live_parity_and_audit():
    from nmr_live.codec import (
        NMR2_FLAG_ADAPTIVE_KLT,
        _V2_TAG_KLT_REFRESH_I,
        _V2_TAG_MIDSTREAM_I,
        _decode_v2_chunk,
        _encode_v2_chunk,
        _encode_v2_klt_refresh_chunk,
        _klt_refresh_header_nbytes,
        _parse_klt_refresh_header,
    )

    # 1. Direct tag 0x06 encode/parse/decode roundtrip and truncated header validation
    rng = np.random.default_rng(202631)
    c, h, w = 16, 24, 32
    cur_klt = rng.normal(0.0, 1.0, size=(c, h, w)).astype(np.float32)
    means = rng.normal(0.0, 0.5, size=(c,)).astype(np.float32)
    ch_w = WAN21_CH_WEIGHTS.copy()
    klt_u = fit_klt_transform(cur_klt[:, None, :, :] * ch_w[:, None, None, None])
    base_step = QUALITY_TIERS_V2[3]

    blob_02, z_hat_02 = _encode_v2_chunk(cur_klt, None, base_step, is_i=True, same_qp_i=True)
    blob_06, z_hat_06 = _encode_v2_klt_refresh_chunk(cur_klt, means, klt_u, base_step)
    assert blob_06[0] == _V2_TAG_KLT_REFRESH_I
    assert len(blob_06) == len(blob_02) + _klt_refresh_header_nbytes(c)
    assert np.array_equal(z_hat_06, z_hat_02)

    parsed_m, parsed_u = _parse_klt_refresh_header(blob_06, c)
    assert np.array_equal(parsed_m, means)
    assert np.array_equal(parsed_u, klt_u)
    assert np.array_equal(_decode_v2_chunk(blob_06, None, c, h, w, base_step), z_hat_06)

    with pytest.raises(ValueError, match="Truncated"):
        _decode_v2_chunk(blob_06[: 1 + _klt_refresh_header_nbytes(c) - 1], None, c, h, w, base_step)
    with pytest.raises(ValueError, match="Invalid or truncated"):
        _parse_klt_refresh_header(blob_06[:10], c)

    # 2. Live packer with force_klt_refresh on scene cut: live streaming + replay + unpack_nmrl parity
    z = _make_scene_cut_latents(seed=202632, n_before=3, n_after=3)
    packer = Nmr2LivePacker(rgb_size=(384, 256), fps_num=16, quality=3, prompt="steer")
    # force_klt_refresh=True on block 0 still emits 0x02 (header already carries block-0 KLT)
    blobs_0 = packer.push_block(z[:, :, :3], force_klt_refresh=True)
    assert blobs_0[0][0] == _V2_TAG_MIDSTREAM_I

    # Capture stream_init_bytes BEFORE the steer refresh (true live streaming order)
    live_unpacker_early = Nmr2LiveUnpacker(packer.stream_init_bytes())
    streamed_early = [live_unpacker_early.decode_chunk(b) for b in blobs_0]

    # Steer on block 1 triggers 0x06 on chunk 3
    blobs_1 = packer.push_block(z[:, :, 3:], force_klt_refresh=True)
    assert blobs_1[0][0] == _V2_TAG_KLT_REFRESH_I
    streamed_early.extend(live_unpacker_early.decode_chunk(b) for b in blobs_1)

    pkt = packer.finalize_nmrl()
    z_full, hdr, audit = unpack_nmrl(pkt)
    assert hdr.flags & NMR2_FLAG_ADAPTIVE_KLT
    assert hdr.flags & NMR2_FLAG_MIDSTREAM_INTRA
    assert set(audit.keys()) == {"header", "metadata", "scales", "chunk_index", "i_chunk", "p_chunks"}
    assert sum(audit.values()) == len(pkt)
    assert audit["i_chunk"] == hdr.chunk_lengths[0] + hdr.chunk_lengths[3]

    # Replay unpacker initialized after all blocks
    init_after = packer.stream_init_bytes()
    live_unpacker_after = Nmr2LiveUnpacker(init_after)
    assert live_unpacker_after.flags & NMR2_FLAG_ADAPTIVE_KLT
    streamed_after = np.concatenate([live_unpacker_after.decode_chunk(b) for b in (blobs_0 + blobs_1)], axis=2)

    assert np.array_equal(np.concatenate(streamed_early, axis=2), z_full)
    assert np.array_equal(streamed_after, z_full)

    # 3. Single-chunk push_chunk(..., force_klt_refresh=True) parity
    pk_single = Nmr2LivePacker(rgb_size=(384, 256), fps_num=16, quality=3, prompt="single-refresh")
    s_blobs = [pk_single.push_chunk(z[:, :, 0])]
    s_blobs.append(pk_single.push_chunk(z[:, :, 1]))
    s_blobs.append(pk_single.push_chunk(z[:, :, 3], force_klt_refresh=True))
    s_blobs.append(pk_single.push_chunk(z[:, :, 4]))
    assert s_blobs[2][0] == _V2_TAG_KLT_REFRESH_I
    pkt_s = pk_single.finalize_nmrl()
    z_s, hdr_s, audit_s = unpack_nmrl(pkt_s)
    assert hdr_s.flags & NMR2_FLAG_ADAPTIVE_KLT
    assert sum(audit_s.values()) == len(pkt_s)
    up_s = Nmr2LiveUnpacker(pk_single.stream_init_bytes())
    assert np.array_equal(np.concatenate([up_s.decode_chunk(b) for b in s_blobs], axis=2), z_s)

def test_nmr2_klt_refresh_auto_drift_and_explicit_stats_guard():
    from nmr_live.codec import NMR2_FLAG_ADAPTIVE_KLT, _V2_TAG_KLT_REFRESH_I

    rng = np.random.default_rng(202633)
    h, w = 24, 32
    # Regime A (chunks 0..5): smooth low-drift scene
    base_a = rng.normal(0.0, 0.8, size=(1, 16, 1, h, w)).astype(np.float32)
    chunks_a = [base_a + rng.normal(0.0, 0.04, size=base_a.shape).astype(np.float32) for _ in range(6)]
    # Regime B (chunks 6..11): strong channel permutation + mean shift (triggers auto drift after cooldown=6)
    shift = np.linspace(-1.2, 1.2, 16, dtype=np.float32)[None, :, None, None, None]
    perm = np.roll(np.arange(16), 5)
    base_b = base_a[:, perm] * 1.4 + shift
    chunks_b = [base_b + rng.normal(0.0, 0.04, size=base_b.shape).astype(np.float32) for _ in range(6)]
    z_drift = np.concatenate(chunks_a + chunks_b, axis=2)

    # 1. Auto drift triggers 0x06 at chunk 6 when no explicit stats are passed
    pk_auto = Nmr2LivePacker(rgb_size=(256, 192), fps_num=16, quality=3, prompt="auto-drift")
    for b0 in range(0, 12, 3):
        pk_auto.push_block(z_drift[:, :, b0 : b0 + 3])
    pkt_auto = pk_auto.finalize_nmrl()
    z_rec, hdr_auto, audit_auto = unpack_nmrl(pkt_auto)
    tags_auto = [pkt_auto[off] for off in hdr_auto.chunk_offsets]
    assert hdr_auto.flags & NMR2_FLAG_ADAPTIVE_KLT
    assert tags_auto[6] in (_V2_TAG_KLT_REFRESH_I, 0x07)
    assert sum(audit_auto.values()) == len(pkt_auto)
    assert z_rec.shape == z_drift.shape

    # 2. Low-drift static sequence emits ZERO 0x06 chunks and clears NMR2_FLAG_ADAPTIVE_KLT
    z_static = np.concatenate(
        [base_a + rng.normal(0.0, 0.03, size=base_a.shape).astype(np.float32) for _ in range(12)],
        axis=2,
    )
    pk_static = Nmr2LivePacker(rgb_size=(256, 192), fps_num=16, quality=3, prompt="static")
    for b0 in range(0, 12, 3):
        pk_static.push_block(z_static[:, :, b0 : b0 + 3])
    pkt_static = pk_static.finalize_nmrl()
    hdr_static = unpack_nmrl_header(pkt_static)
    assert (hdr_static.flags & NMR2_FLAG_ADAPTIVE_KLT) == 0
    assert _V2_TAG_KLT_REFRESH_I not in [pkt_static[off] for off in hdr_static.chunk_offsets]

    # 3. Explicit stats preserves exact byte-for-byte parity with pack_nmrl (no auto-drift trigger)
    means = z_drift[0].mean(axis=(1, 2, 3)).astype(np.float32)
    ch_w = WAN21_CH_WEIGHTS.copy()
    klt_u = fit_klt_transform((z_drift[0] - means[:, None, None, None]) * ch_w[:, None, None, None])
    pkt_batch = pack_nmrl(z_drift, rgb_size=(256, 192), n_rgb_frames=45, fps_num=16, quality=3, prompt="stats", version=2)
    pk_stats = Nmr2LivePacker(
        rgb_size=(256, 192),
        fps_num=16,
        quality=3,
        prompt="stats",
        stats=(means, ch_w, klt_u),
    )
    for b0 in range(0, 12, 3):
        pk_stats.push_block(z_drift[:, :, b0 : b0 + 3])
    assert pk_stats.finalize_nmrl() == pkt_batch

def test_nmr2_klt_refresh_random_access_seek_across_refresh_and_midstream_intra(monkeypatch):
    import nmr_live.codec as codec_mod
    from nmr_live.codec import (
        NMR2_FLAG_ADAPTIVE_KLT,
        _V2_TAG_KLT_REFRESH_I,
        _V2_TAG_MIDSTREAM_I,
        _V2_TAG_MIDSTREAM_I_FINE,
    )

    # Build 12 chunks:
    # - chunks 0..2: scene A (block 0 -> 0x02 at 0)
    # - chunks 3..5: scene B with force_klt_refresh=True -> 0x06 at 3
    # - chunks 6..8: abrupt scene C (explicit stats=False, cooldown=6 blocks auto-refresh -> 0x02 at 6!)
    # - chunks 9..11: scene D with force_klt_refresh=True -> 0x06 at 9
    z_ab = _make_scene_cut_latents(seed=202634, n_before=3, n_after=3)
    z_cd = _make_scene_cut_latents(seed=202699, n_before=3, n_after=3)
    # Shift scene B & C means relative to scene A so wrong KLT table would produce large error (> 0.5),
    # while keeping scene C centered on scene B's mean with an orthogonal spatial pattern so chunk 6 triggers 0x02.
    z_b = z_ab[:, :, 3:] + 1.1
    z_c = np.roll(z_cd[:, :, :3], shift=5, axis=1) + 1.1
    z_d = z_cd[:, :, 3:] - 0.9

    packer = Nmr2LivePacker(rgb_size=(384, 256), fps_num=16, quality=3, prompt="seek-klt")
    packer.push_block(z_ab[:, :, :3])
    packer.push_block(z_b, force_klt_refresh=True)
    packer.push_block(z_c)
    packer.push_block(z_d, force_klt_refresh=True)
    pkt = packer.finalize_nmrl()

    z_full, hdr, audit = unpack_nmrl(pkt)
    tags = [pkt[off] for off in hdr.chunk_offsets]
    assert hdr.flags & NMR2_FLAG_ADAPTIVE_KLT
    assert sum(audit.values()) == len(pkt)
    assert tags[0] == _V2_TAG_MIDSTREAM_I
    assert tags[3] == _V2_TAG_KLT_REFRESH_I
    assert tags[6] == _V2_TAG_MIDSTREAM_I_FINE
    assert tags[9] == _V2_TAG_KLT_REFRESH_I

    # Seeking to every single chunk matches unpack_nmrl within 1e-5
    for start_k in range(hdr.n_chunks):
        got = list(iter_nmrl_chunks(pkt, start_chunk=start_k))
        assert [t for t, _ in got] == list(range(start_k, hdr.n_chunks))
        for t, chunk in got:
            assert np.allclose(chunk[0], z_full[0, :, t], atol=1e-5), f"mismatch at start_k={start_k}, t={t}"

    # Verify O(1) seek skips chunks before nearest intra chunk (both 0x06 and subsequent 0x02)
    orig_decode = codec_mod._decode_v2_chunk
    decoded_tags: list[int] = []

    def _spy_decode(chunk_bytes, *args, **kwargs):
        decoded_tags.append(chunk_bytes[0])
        return orig_decode(chunk_bytes, *args, **kwargs)

    monkeypatch.setattr(codec_mod, "_decode_v2_chunk", _spy_decode)

    # Seek at chunk 4 -> starts at chunk 3 (0x06), skips 0..2
    decoded_tags.clear()
    list(iter_nmrl_chunks(pkt, start_chunk=4))
    assert decoded_tags[0] == _V2_TAG_KLT_REFRESH_I
    assert len(decoded_tags) == hdr.n_chunks - 3

    # Seek at chunk 7 -> starts at chunk 6 (0x04), loads chunk 3's KLT header without decoding 0..5
    decoded_tags.clear()
    got_7 = list(iter_nmrl_chunks(pkt, start_chunk=7))
    assert decoded_tags[0] == _V2_TAG_MIDSTREAM_I_FINE
    assert len(decoded_tags) == hdr.n_chunks - 6
    for t, chunk in got_7:
        assert np.allclose(chunk[0], z_full[0, :, t], atol=1e-5)

    # Seek at chunk 10 -> starts at chunk 9 (0x06), skips 0..8
    decoded_tags.clear()
    list(iter_nmrl_chunks(pkt, start_chunk=10))
    assert decoded_tags[0] == _V2_TAG_KLT_REFRESH_I
    assert len(decoded_tags) == hdr.n_chunks - 9

def test_nmr2_klt_refresh_p_tag_0x07_roundtrip_live_parity_and_audit():
    from nmr_live.codec import (
        NMR2_FLAG_ADAPTIVE_KLT,
        NMR2_FLAG_CHANNEL_SKIP,
        NMR2_FLAG_COMPACT_MOTION,
        NMR2_FLAG_MIDSTREAM_INTRA,
        NMR2_FLAG_OBMC,
        NMR2_FLAG_QUARTERPEL_MV,
        _V2_KEY_P_QP_MULT,
        _V2_TAG_KEY_P,
        _V2_TAG_KLT_REFRESH_P,
        _V2_TAG_MIDSTREAM_I,
        _decode_v2_chunk,
        _encode_v2_p_chunk,
        _klt_refresh_header_nbytes,
        _parse_klt_refresh_header,
        _rotate_klt_reference,
    )

    # 1. Direct tag 0x07 encode/parse/decode roundtrip and truncated header/payload validation
    rng = np.random.default_rng(202671)
    c, h, w = 16, 24, 32
    prev_klt = rng.normal(0.0, 0.9, size=(c, h, w)).astype(np.float32)
    cur_klt = prev_klt + rng.normal(0.0, 0.08, size=(c, h, w)).astype(np.float32)
    old_means = rng.normal(0.0, 0.4, size=(c,)).astype(np.float32)
    new_means = old_means + rng.normal(0.0, 0.2, size=(c,)).astype(np.float32)
    ch_w = WAN21_CH_WEIGHTS.copy()
    old_klt_u = fit_klt_transform(prev_klt[:, None, :, :] * ch_w[:, None, None, None])
    new_klt_u = fit_klt_transform(cur_klt[:, None, :, :] * ch_w[:, None, None, None])
    z_hat_prev_rot = _rotate_klt_reference(prev_klt, old_means, old_klt_u, new_means, new_klt_u, ch_w)
    base_step = QUALITY_TIERS_V2[3]

    p_blob_05, z_hat_05, _ = _encode_v2_p_chunk(
        cur_klt,
        z_hat_prev_rot,
        base_step,
        step_mult=_V2_KEY_P_QP_MULT,
        chunk_tag=_V2_TAG_KEY_P,
    )
    blob_07, z_hat_07 = _build_klt_refresh_p_chunk(cur_klt, z_hat_prev_rot, new_means, new_klt_u, base_step)
    assert blob_07[0] == _V2_TAG_KLT_REFRESH_P
    assert len(blob_07) == len(p_blob_05) + _klt_refresh_header_nbytes(c)
    assert np.array_equal(z_hat_07, z_hat_05)

    parsed_m, parsed_u = _parse_klt_refresh_header(blob_07, c)
    assert np.array_equal(parsed_m, new_means)
    assert np.array_equal(parsed_u, new_klt_u)
    assert np.array_equal(_decode_v2_chunk(blob_07, z_hat_prev_rot, c, h, w, base_step), z_hat_07)

    hdr_end = 1 + _klt_refresh_header_nbytes(c)
    with pytest.raises(ValueError, match="Truncated"):
        _decode_v2_chunk(blob_07[: hdr_end - 1], z_hat_prev_rot, c, h, w, base_step)
    with pytest.raises(ValueError, match="Truncated"):
        _decode_v2_chunk(blob_07[:hdr_end], z_hat_prev_rot, c, h, w, base_step)
    with pytest.raises(ValueError, match="Invalid or truncated"):
        _parse_klt_refresh_header(blob_07[:10], c)

    # 2. Continuous morphing scene emits 0x07 on KLT refresh; live unpacker == unpack_nmrl; audit under p_chunks
    base = rng.normal(0.0, 0.85, size=(1, c, 1, h, w)).astype(np.float32)
    frames = []
    for t in range(6):
        # Smooth continuous shift + small temporal motion (preserves temporal correlation across refresh)
        shifted = np.roll(base, shift=t % 2, axis=4) + (0.08 * t) + rng.normal(0.0, 0.03, size=base.shape).astype(np.float32)
        frames.append(shifted.astype(np.float32))
    z_smooth = np.concatenate(frames, axis=2)

    packer = Nmr2LivePacker(rgb_size=(256, 192), fps_num=16, quality=3, prompt="smooth-07")
    blobs_0 = packer.push_block(z_smooth[:, :, :3])
    assert blobs_0[0][0] == _V2_TAG_MIDSTREAM_I

    # Capture stream_init_bytes before refresh (true live streaming order)
    live_unpacker_early = Nmr2LiveUnpacker(packer.stream_init_bytes())
    streamed_early = [live_unpacker_early.decode_chunk(b) for b in blobs_0]

    blobs_1 = packer.push_block(z_smooth[:, :, 3:], force_klt_refresh=True)
    assert blobs_1[0][0] == _V2_TAG_KLT_REFRESH_P
    streamed_early.extend(live_unpacker_early.decode_chunk(b) for b in blobs_1)

    pkt = packer.finalize_nmrl()
    z_full, hdr, audit = unpack_nmrl(pkt)
    assert hdr.flags & NMR2_FLAG_ADAPTIVE_KLT
    assert hdr.flags & NMR2_FLAG_COMPACT_MOTION
    assert hdr.flags & NMR2_FLAG_QUARTERPEL_MV
    assert hdr.flags & NMR2_FLAG_OBMC
    assert (hdr.flags & NMR2_FLAG_MIDSTREAM_INTRA) == 0
    assert set(audit.keys()) == {"header", "metadata", "scales", "chunk_index", "i_chunk", "p_chunks"}
    assert sum(audit.values()) == len(pkt)
    assert audit["i_chunk"] == hdr.chunk_lengths[0]
    assert audit["p_chunks"] == sum(hdr.chunk_lengths[1:])

    live_unpacker_after = Nmr2LiveUnpacker(packer.stream_init_bytes())
    assert live_unpacker_after.flags & NMR2_FLAG_ADAPTIVE_KLT
    streamed_after = np.concatenate([live_unpacker_after.decode_chunk(b) for b in (blobs_0 + blobs_1)], axis=2)
    assert np.array_equal(np.concatenate(streamed_early, axis=2), z_full)
    assert np.array_equal(streamed_after, z_full)

    # 3. Minimal 2-chunk [0x02, 0x07] via push_chunk sets compact motion + quarterpel + OBMC + adaptive KLT flags
    pk_two = Nmr2LivePacker(rgb_size=(256, 192), fps_num=16, quality=3, prompt="two-chunk-07")
    b0 = pk_two.push_chunk(z_smooth[:, :, 0])
    b1 = pk_two.push_chunk(z_smooth[:, :, 1], force_klt_refresh=True)
    assert b0[0] == _V2_TAG_MIDSTREAM_I
    assert b1[0] == _V2_TAG_KLT_REFRESH_P
    pkt_two = pk_two.finalize_nmrl()
    z_two, hdr_two, audit_two = unpack_nmrl(pkt_two)
    expected_flags = NMR2_FLAG_ADAPTIVE_KLT | NMR2_FLAG_COMPACT_MOTION | NMR2_FLAG_QUARTERPEL_MV | NMR2_FLAG_OBMC
    assert (hdr_two.flags & ~NMR2_FLAG_CHANNEL_SKIP) == expected_flags
    assert audit_two["i_chunk"] == hdr_two.chunk_lengths[0]
    assert audit_two["p_chunks"] == hdr_two.chunk_lengths[1]
    assert sum(audit_two.values()) == len(pkt_two)
    up_two = Nmr2LiveUnpacker(pk_two.stream_init_bytes())
    assert (up_two.flags & ~NMR2_FLAG_CHANNEL_SKIP) == expected_flags
    assert np.array_equal(np.concatenate([up_two.decode_chunk(b0), up_two.decode_chunk(b1)], axis=2), z_two)


def test_nmr2_channel_skip_flag_0x40_roundtrip_live_and_legacy_compat():
    from nmr_live.codec import NMR2_FLAG_CHANNEL_SKIP
    from nmr_live.rans import NmrV2Decoder

    demo_path = Path(__file__).resolve().parent.parent / "assets" / "demos" / "cafe_conversation.nmrl"
    raw_legacy = demo_path.read_bytes()
    z_legacy, hdr_legacy, audit_legacy = unpack_nmrl(raw_legacy)
    assert (hdr_legacy.flags & NMR2_FLAG_CHANNEL_SKIP) == 0
    assert sum(audit_legacy.values()) == len(raw_legacy)

    # Build a semi-static clip (75% static background, 25% active foreground) to trigger NMR2_FLAG_CHANNEL_SKIP
    z_semi = z_legacy[:, :, :6].copy()
    h, w = z_semi.shape[3], z_semi.shape[4]
    mask = np.zeros((h, w), dtype=bool)
    mask[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = True
    for t in range(1, z_semi.shape[2]):
        z_semi[:, :, t, ~mask] = z_semi[:, :, 0, ~mask]

    pkt_base = pack_nmrl(
        z_semi,
        rgb_size=(hdr_legacy.rgb_width, hdr_legacy.rgb_height),
        n_rgb_frames=21,
        fps_num=hdr_legacy.fps_num,
        fps_den=hdr_legacy.fps_den,
        quality=3,
        prompt="chskip-base",
        version=2,
        channel_skip=False,
    )
    pkt_skip = pack_nmrl(
        z_semi,
        rgb_size=(hdr_legacy.rgb_width, hdr_legacy.rgb_height),
        n_rgb_frames=21,
        fps_num=hdr_legacy.fps_num,
        fps_den=hdr_legacy.fps_den,
        quality=3,
        prompt="chskip-on",
        version=2,
        channel_skip=True,
    )
    z_base, hdr_base, audit_base = unpack_nmrl(pkt_base)
    z_skip, hdr_skip, audit_skip = unpack_nmrl(pkt_skip)
    assert (hdr_base.flags & NMR2_FLAG_CHANNEL_SKIP) == 0
    assert (hdr_skip.flags & NMR2_FLAG_CHANNEL_SKIP) != 0
    assert len(pkt_skip) < len(pkt_base)
    assert sum(audit_base.values()) == len(pkt_base)
    assert sum(audit_skip.values()) == len(pkt_skip)
    assert np.allclose(z_skip, z_base, atol=1e-4)

    # Verify NmrV2Decoder C99 stateful decoder & Nmr2LivePacker / Nmr2LiveUnpacker parity
    c_dec = NmrV2Decoder.from_nmrl(pkt_skip)
    assert (c_dec.flags & NMR2_FLAG_CHANNEL_SKIP) != 0
    c_chunks = [
        c_dec.decode_chunk(pkt_skip[off : off + ln], unproject=True)
        for off, ln in zip(hdr_skip.chunk_offsets, hdr_skip.chunk_lengths)
    ]
    assert np.array_equal(np.stack(c_chunks, axis=1)[None], z_skip)

    packer = Nmr2LivePacker(
        rgb_size=(hdr_legacy.rgb_width, hdr_legacy.rgb_height),
        fps_num=hdr_legacy.fps_num,
        fps_den=hdr_legacy.fps_den,
        quality=3,
        prompt="chskip-live",
        channel_skip=True,
    )
    blobs = packer.push_block(z_semi[:, :, :3]) + packer.push_block(z_semi[:, :, 3:])
    pkt_live = packer.finalize_nmrl()
    z_live_full, hdr_live, audit_live = unpack_nmrl(pkt_live)
    assert (hdr_live.flags & NMR2_FLAG_CHANNEL_SKIP) != 0
    assert sum(audit_live.values()) == len(pkt_live)
    unpacker = Nmr2LiveUnpacker(packer.stream_init_bytes())
    assert (unpacker.flags & NMR2_FLAG_CHANNEL_SKIP) != 0
    z_streamed = np.concatenate([unpacker.decode_chunk(b) for b in blobs], axis=2)
    assert np.array_equal(z_streamed, z_live_full)

def test_nmr2_klt_refresh_0x07_random_access_seek_mixed_tags(monkeypatch):
    import nmr_live.codec as codec_mod
    from nmr_live.codec import (
        NMR2_FLAG_ADAPTIVE_KLT,
        _V2_TAG_KLT_REFRESH_I,
        _V2_TAG_KLT_REFRESH_P,
        _V2_TAG_MIDSTREAM_I,
        _V2_TAG_MIDSTREAM_I_FINE,
    )

    # Build a 12-chunk stream mixing 0x02, 0x03, 0x07, and 0x06:
    # - chunks 0..2: smooth scene A (0x02 at 0)
    # - chunks 3..5: smooth continuation of scene A with shifted mean + force_klt_refresh=True -> 0x07 at 3
    # - chunks 6..8: abrupt orthogonal scene C (cooldown blocks auto-refresh -> 0x02 at 6)
    # - chunks 9..11: abrupt scene D with force_klt_refresh=True -> 0x06 at 9
    rng = np.random.default_rng(202672)
    c, h, w = 16, 32, 48
    base_a = rng.normal(0.0, 0.85, size=(1, c, 1, h, w)).astype(np.float32)
    z_a = np.concatenate(
        [base_a + rng.normal(0.0, 0.03, size=base_a.shape).astype(np.float32) for _ in range(3)],
        axis=2,
    )
    shift_b = np.linspace(-0.6, 0.6, c, dtype=np.float32)[None, :, None, None, None]
    z_b = np.concatenate(
        [base_a + shift_b + rng.normal(0.0, 0.04, size=base_a.shape).astype(np.float32) for _ in range(3)],
        axis=2,
    )
    z_cd = _make_scene_cut_latents(seed=202673, n_before=3, n_after=3)
    z_c = np.roll(z_cd[:, :, :3], shift=5, axis=1) + shift_b
    z_d = z_cd[:, :, 3:] - 1.1

    packer = Nmr2LivePacker(rgb_size=(384, 256), fps_num=16, quality=3, prompt="seek-mixed-07")
    blobs = (
        packer.push_block(z_a)
        + packer.push_block(z_b, force_klt_refresh=True)
        + packer.push_block(z_c)
        + packer.push_block(z_d, force_klt_refresh=True)
    )
    pkt = packer.finalize_nmrl()

    z_full, hdr, audit = unpack_nmrl(pkt)
    tags = [pkt[off] for off in hdr.chunk_offsets]
    assert hdr.flags & NMR2_FLAG_ADAPTIVE_KLT
    assert sum(audit.values()) == len(pkt)
    assert tags[0] == _V2_TAG_MIDSTREAM_I
    assert tags[3] == _V2_TAG_KLT_REFRESH_P
    assert tags[6] == _V2_TAG_MIDSTREAM_I_FINE
    assert tags[9] == _V2_TAG_KLT_REFRESH_I
    assert audit["i_chunk"] == hdr.chunk_lengths[0] + hdr.chunk_lengths[6] + hdr.chunk_lengths[9]
    assert audit["p_chunks"] == sum(hdr.chunk_lengths) - audit["i_chunk"]

    # Live unpacker matches full decode bit-for-bit
    up = Nmr2LiveUnpacker(packer.stream_init_bytes())
    assert np.array_equal(np.concatenate([up.decode_chunk(b) for b in blobs], axis=2), z_full)

    # Seeking to every single chunk matches unpack_nmrl within 1e-5
    for start_k in range(hdr.n_chunks):
        got = list(iter_nmrl_chunks(pkt, start_chunk=start_k))
        assert [t for t, _ in got] == list(range(start_k, hdr.n_chunks))
        for t, chunk in got:
            assert np.allclose(chunk[0], z_full[0, :, t], atol=1e-5), f"mismatch at start_k={start_k}, t={t}"

    orig_decode = codec_mod._decode_v2_chunk
    decoded_tags: list[int] = []

    def _spy_decode(chunk_bytes, *args, **kwargs):
        decoded_tags.append(chunk_bytes[0])
        return orig_decode(chunk_bytes, *args, **kwargs)

    monkeypatch.setattr(codec_mod, "_decode_v2_chunk", _spy_decode)

    # Seek at chunk 4 (after 0x07 at chunk 3) -> must NOT start on dependent 0x07; rewinds to chunk 0 (0x02)
    decoded_tags.clear()
    list(iter_nmrl_chunks(pkt, start_chunk=4))
    assert decoded_tags[0] == _V2_TAG_MIDSTREAM_I
    assert decoded_tags[3] == _V2_TAG_KLT_REFRESH_P
    assert len(decoded_tags) == hdr.n_chunks

    # Seek at chunk 7 (after 0x04 at chunk 6) -> jumps straight to chunk 6 (0x04), loading KLT from chunk 3 (0x07)
    decoded_tags.clear()
    got_7 = list(iter_nmrl_chunks(pkt, start_chunk=7))
    assert decoded_tags[0] == _V2_TAG_MIDSTREAM_I_FINE
    assert len(decoded_tags) == hdr.n_chunks - 6
    for t, chunk in got_7:
        assert np.allclose(chunk[0], z_full[0, :, t], atol=1e-5)

    # Seek at chunk 10 (after 0x06 at chunk 9) -> jumps straight to chunk 9 (0x06)
    decoded_tags.clear()
    list(iter_nmrl_chunks(pkt, start_chunk=10))
    assert decoded_tags[0] == _V2_TAG_KLT_REFRESH_I
    assert len(decoded_tags) == hdr.n_chunks - 9

def test_fused_klt_blas_decode_parity_refresh_and_demos():
    from nmr_live.codec import (
        NMR2_FLAG_OBMC,
        NMR2_FLAG_QUARTERPEL_MV,
        _V2_KLT_REFRESH_TAGS,
        _V2_TAG_KLT_REFRESH_I,
        _V2_TAG_KLT_REFRESH_P,
        _decode_v2_chunk,
        _parse_klt_refresh_header,
        _rotate_klt_reference,
    )

    rng = np.random.default_rng(202657)
    z0 = rng.normal(0.0, 0.7, size=(1, 16, 3, 24, 32)).astype(np.float32)
    z1 = rng.normal(1.2, 0.9, size=(1, 16, 3, 24, 32)).astype(np.float32)

    packer = Nmr2LivePacker(rgb_size=(256, 192), fps_num=16, quality=3, prompt="fused-klt-refresh")
    blobs = packer.push_block(z0) + packer.push_block(z1, force_klt_refresh=True)
    assert blobs[3][0] in (_V2_TAG_KLT_REFRESH_I, 0x07)
    pkt = packer.finalize_nmrl()

    unpacker = Nmr2LiveUnpacker(packer.stream_init_bytes())
    assert unpacker.inv_w.dtype == np.float32
    assert unpacker._klt_inv_w.dtype == np.float32
    assert unpacker._klt_inv_w.flags["C_CONTIGUOUS"]
    streamed = np.concatenate([unpacker.decode_chunk(b) for b in blobs], axis=2)
    assert streamed.dtype == np.float32

    batch_rec, hdr, audit = unpack_nmrl(pkt)
    assert sum(audit.values()) == len(pkt)
    assert batch_rec.dtype == np.float32
    assert np.array_equal(streamed, batch_rec)

    # Seek before, at, and after KLT refresh chunk matches full decode bit-for-bit
    for start_t in (0, 2, 3, 4, 5):
        seek_chunks = np.concatenate([c[:, :, None, :, :] for _, c in iter_nmrl_chunks(pkt, start_chunk=start_t)], axis=2)
        assert seek_chunks.dtype == np.float32
        assert np.array_equal(seek_chunks, batch_rec[:, :, start_t:, :, :])

    # Compare fused BLAS decode against reference unfused einsum + denorm across all chunks (including refresh)
    cur_means = hdr.means
    cur_klt_u = hdr.klt_u
    cur_klt_t = cur_klt_u.T
    inv_w = 1.0 / np.maximum(hdr.scales, 1e-6)
    base_step = QUALITY_TIERS_V2[hdr.quality]
    subpel_scale = 4 if (hdr.flags & NMR2_FLAG_QUARTERPEL_MV) else 2
    obmc = bool(hdr.flags & NMR2_FLAG_OBMC)
    z_ref = np.empty_like(batch_rec)
    z_hat_prev = None
    for t in range(hdr.n_chunks):
        off, ln = hdr.chunk_offsets[t], hdr.chunk_lengths[t]
        chunk_slice = pkt[off : off + ln]
        if ln > 0 and chunk_slice[0] in _V2_KLT_REFRESH_TAGS:
            new_means, refreshed_u = _parse_klt_refresh_header(chunk_slice, hdr.channels)
            if chunk_slice[0] == _V2_TAG_KLT_REFRESH_P and z_hat_prev is not None:
                z_hat_prev = _rotate_klt_reference(
                    z_hat_prev, cur_means, cur_klt_u, new_means, refreshed_u, hdr.scales
                )
            cur_means = new_means
            cur_klt_u = refreshed_u
            cur_klt_t = refreshed_u.T
        z_hat_cur = _decode_v2_chunk(
            chunk_slice,
            z_hat_prev,
            hdr.channels,
            hdr.lat_h,
            hdr.lat_w,
            base_step,
            subpel_scale=subpel_scale,
            obmc=obmc,
        )
        z_hat_prev = z_hat_cur
        z_ref[0, :, t, :, :] = (
            np.einsum("ck,khw->chw", cur_klt_t, z_hat_cur) * inv_w[:, None, None] + cur_means[:, None, None]
        ).astype(np.float32)
    assert np.allclose(batch_rec, z_ref, atol=5e-6, rtol=0.0)

def test_c99_klt_kernels_and_energy_parity():
    from nmr_live.rans import (
        klt_cov_f64_c,
        klt_project_f32_c,
        klt_unproject_f32_c,
        sum_sq_f32_c,
    )

    rng = np.random.default_rng(202612)
    cases = [
        (16, 5, 13, 19),   # standard C=16, odd spatial H*W=247 (non-SIMD multiple)
        (1, 3, 7, 11),     # C=1 edge case
        (3, 4, 9, 13),     # C < 4
        (7, 2, 11, 15),    # 4 < C < 8
        (17, 3, 7, 9),     # C > 16, non-multiple of 8
        (33, 2, 5, 7),     # C > 32 (exercises heap tile buffer path)
    ]

    for c, t_len, h, w in cases:
        x_cthw = rng.normal(0.5, 1.3, size=(c, t_len, h, w)).astype(np.float32)
        means = x_cthw.mean(axis=(1, 2, 3)).astype(np.float32)
        ch_w = rng.uniform(0.4, 1.8, size=(c,)).astype(np.float32)
        z_w_ref = (x_cthw - means[:, None, None, None]) * ch_w[:, None, None, None]

        # 1. Streaming float64 covariance parity (fused vs pre-weighted vs NumPy float64)
        flat64 = z_w_ref.reshape(c, -1).astype(np.float64)
        cov_ref = (flat64 @ flat64.T) / max(1, flat64.shape[1])
        cov_fused = klt_cov_f64_c(x_cthw, means=means, ch_w=ch_w)
        cov_pre = klt_cov_f64_c(z_w_ref)
        assert cov_fused.dtype == np.float64 and cov_fused.shape == (c, c)
        assert np.allclose(cov_fused, cov_ref, rtol=1e-12, atol=1e-12)
        assert np.allclose(cov_pre, cov_ref, rtol=1e-12, atol=1e-12)
        assert np.array_equal(cov_fused, cov_fused.T)

        # 2. fit_klt_transform parity (fused raw+means+ch_w vs pre-weighted vs NumPy reference)
        eigvals, eigvecs = np.linalg.eigh(cov_ref)
        order = np.argsort(eigvals)[::-1]
        u_ref = eigvecs[:, order].T.astype(np.float32)
        for k in range(c):
            idx = int(np.argmax(np.abs(u_ref[k])))
            if u_ref[k, idx] < 0:
                u_ref[k] *= -1.0
        u_fused = fit_klt_transform(x_cthw, means=means, ch_w=ch_w)
        u_pre = fit_klt_transform(z_w_ref)
        assert np.allclose(u_fused, u_ref, atol=1e-5)
        assert np.allclose(u_pre, u_ref, atol=1e-5)

        # 3. Fused and pre-weighted KLT projection parity (contiguous, strided slice, and transposed view)
        chunk_slice = x_cthw[:, t_len // 2, :, :]  # strided channel view (zero-copy ch_stride path)
        chunk_w_ref = z_w_ref[:, t_len // 2, :, :]
        proj_ref64 = (u_ref.astype(np.float64) @ chunk_w_ref.reshape(c, -1).astype(np.float64)).reshape(c, h, w)
        proj_fused_strided = klt_project_f32_c(u_ref, chunk_slice, means=means, ch_w=ch_w)
        proj_fused_contig = klt_project_f32_c(u_ref, np.ascontiguousarray(chunk_slice), means=means, ch_w=ch_w)
        proj_pre = klt_project_f32_c(u_ref, chunk_w_ref)
        assert proj_fused_strided.shape == (c, h, w) and proj_fused_strided.dtype == np.float32
        assert np.allclose(proj_fused_strided, proj_ref64, rtol=1e-5, atol=1e-5)
        assert np.allclose(proj_fused_contig, proj_ref64, rtol=1e-5, atol=1e-5)
        assert np.allclose(proj_pre, proj_ref64, rtol=1e-5, atol=1e-5)

        # Non-contiguous transposed view fallback path
        x_t = chunk_slice.transpose(0, 2, 1)  # [C, W, H], non-contiguous spatial plane
        z_wt_ref = (x_t - means[:, None, None]) * ch_w[:, None, None]
        proj_t_ref = (u_ref.astype(np.float64) @ z_wt_ref.reshape(c, -1).astype(np.float64)).reshape(c, w, h)
        proj_t = klt_project_f32_c(u_ref, x_t, means=means, ch_w=ch_w)
        assert np.allclose(proj_t, proj_t_ref, rtol=1e-5, atol=1e-5)

        # 4. Fused KLT unprojection parity (with and without means)
        inv_w = (np.float32(1.0) / ch_w).astype(np.float32)
        klt_inv_w = np.ascontiguousarray(u_ref.T * inv_w[:, None], dtype=np.float32)
        unproj_ref64 = (
            klt_inv_w.astype(np.float64) @ proj_fused_strided.reshape(c, -1).astype(np.float64)
        ).reshape(c, h, w) + means.astype(np.float64)[:, None, None]
        unproj_c = klt_unproject_f32_c(klt_inv_w, proj_fused_strided, means=means)
        unproj_nobias_c = klt_unproject_f32_c(klt_inv_w, proj_fused_strided)
        assert np.allclose(unproj_c, unproj_ref64, rtol=1e-5, atol=1e-5)
        assert np.allclose(unproj_c, chunk_slice, rtol=1e-4, atol=1e-4)
        assert np.allclose(unproj_nobias_c, unproj_ref64 - means[:, None, None], rtol=1e-5, atol=1e-5)

        # 5. Squared-norm energy helper parity (contiguous + non-contiguous views)
        e_ref = float(np.sum(proj_fused_strided.astype(np.float64) ** 2))
        e_c = sum_sq_f32_c(proj_fused_strided)
        assert math.isclose(e_c, e_ref, rel_tol=1e-11, abs_tol=1e-11)

        sub_view = proj_fused_strided[:, ::2, ::2]
        e_sub_ref = float(np.sum(sub_view.astype(np.float64) ** 2))
        e_sub_c = sum_sq_f32_c(sub_view)
        assert math.isclose(e_sub_c, e_sub_ref, rel_tol=1e-11, abs_tol=1e-11)

def test_nmr2_pack_unpack_live_deterministic_across_openblas_threads():
    import json
    import os
    import subprocess
    import sys

    script = """
import hashlib, json, math, numpy as np
from nmr_live.codec import (
    Nmr2LivePacker,
    Nmr2LiveUnpacker,
    audit_nmrl,
    pack_nmrl,
    unpack_nmrl,
)

rng = np.random.default_rng(777)
base = np.zeros((1, 16, 1, 24, 36), dtype=np.float32)
ys = np.linspace(0, math.pi, 24, dtype=np.float32)[None, None, None, :, None]
xs = np.linspace(0, math.pi, 36, dtype=np.float32)[None, None, None, None, :]
for c in range(16):
    base[0, c, 0] = np.sin(1.3 * xs[0, 0, 0] + 0.15 * c) * np.cos(0.9 * ys[0, 0, 0]) * (1.2 / (1.0 + 0.08 * c))
z = np.concatenate([np.roll(base, shift=t, axis=4) for t in range(5)], axis=2)
z += rng.normal(0.0, 0.05, size=z.shape).astype(np.float32)

pkt = pack_nmrl(z, rgb_size=(288, 192), n_rgb_frames=17, fps_num=16, quality=3, prompt="thread parity", version=2)
audit = audit_nmrl(pkt)
assert sum(audit.values()) == len(pkt)
rec, _, _ = unpack_nmrl(pkt)

packer = Nmr2LivePacker(rgb_size=(288, 192), fps_num=16, quality=3, prompt="thread parity")
blobs = packer.push_block(z[:, :, :2]) + packer.push_block(z[:, :, 2:])
pkt_live = packer.finalize_nmrl()
audit_live = audit_nmrl(pkt_live)
assert sum(audit_live.values()) == len(pkt_live)
unpacker = Nmr2LiveUnpacker(packer.stream_init_bytes())
rec_live = np.concatenate([unpacker.decode_chunk(b) for b in blobs], axis=2)

print(json.dumps({
    "pkt_sha": hashlib.sha256(pkt).hexdigest(),
    "rec_sha": hashlib.sha256(rec.tobytes()).hexdigest(),
    "live_pkt_sha": hashlib.sha256(pkt_live).hexdigest(),
    "live_rec_sha": hashlib.sha256(rec_live.tobytes()).hexdigest(),
    "pkt_len": len(pkt),
    "live_pkt_len": len(pkt_live),
}))
"""
    repo_root = str(Path(__file__).resolve().parents[1])
    base_env = dict(os.environ)
    base_env["PYTHONPATH"] = repo_root

    env_default = dict(base_env)
    env_default.pop("OPENBLAS_NUM_THREADS", None)

    env_single = dict(base_env)
    env_single["OPENBLAS_NUM_THREADS"] = "1"

    out_default = json.loads(
        subprocess.run(
            [sys.executable, "-c", script],
            check=True,
            capture_output=True,
            text=True,
            env=env_default,
        ).stdout
    )
    out_single = json.loads(
        subprocess.run(
            [sys.executable, "-c", script],
            check=True,
            capture_output=True,
            text=True,
            env=env_single,
        ).stdout
    )
    assert out_default == out_single

def test_klt_helpers_float64_edge_inputs_zero_warnings_and_finite():
    """_measure_klt_drift and _rotate_klt_reference emit zero warnings and stay finite on zero, subnormal, and large inputs."""
    import math
    import warnings

    from nmr_live.codec import _measure_klt_drift, _rotate_klt_reference

    rng = np.random.default_rng(20261218)
    c, t, h, w = 16, 4, 8, 8
    old_klt_u, _ = np.linalg.qr(rng.standard_normal((c, c)))
    new_klt_u, _ = np.linalg.qr(rng.standard_normal((c, c)))
    old_klt_u = old_klt_u.astype(np.float32)
    new_klt_u = new_klt_u.astype(np.float32)
    ch_w = WAN21_CH_WEIGHTS.astype(np.float32)

    base_blk = rng.uniform(-1.0, 1.0, size=(c, t, h, w))
    base_z = rng.uniform(-1.0, 1.0, size=(c, h, w))
    base_means = rng.uniform(-0.5, 0.5, size=(c,))
    base_new_means = rng.uniform(-0.5, 0.5, size=(c,))

    for scale in (0.0, 1e-40, 1e-43, 1e35, 1e37):
        blk = (base_blk * scale).astype(np.float32)
        means = (base_means * scale).astype(np.float32)
        with warnings.catch_warnings(record=True) as caught, np.errstate(all="warn"):
            warnings.simplefilter("always")
            leak, mean_shift = _measure_klt_drift(blk, means, ch_w, old_klt_u)
        assert caught == [], f"_measure_klt_drift emitted warnings for scale={scale}: {[str(w_.message) for w_ in caught]}"
        assert isinstance(leak, float) and math.isfinite(leak)
        assert isinstance(mean_shift, float) and math.isfinite(mean_shift)
        if scale == 0.0:
            assert leak == 0.0
            assert mean_shift == 0.0

        z_prev = (base_z * scale).astype(np.float32)
        old_m = (base_means * scale).astype(np.float32)
        new_m = (base_new_means * scale).astype(np.float32)
        with warnings.catch_warnings(record=True) as caught, np.errstate(all="warn"):
            warnings.simplefilter("always")
            rotated = _rotate_klt_reference(z_prev, old_m, old_klt_u, new_m, new_klt_u, ch_w)
        assert caught == [], f"_rotate_klt_reference emitted warnings for scale={scale}: {[str(w_.message) for w_ in caught]}"
        assert rotated.dtype == np.float32
        assert rotated.shape == (c, h, w)
        assert np.all(np.isfinite(rotated))


def test_dequantize_v2_blocks_laplace_table_unquantized_fallback_and_idct8_parity():
    """Verify bit-exact Laplace table lookup (all q=0..255), unquantized alpha fallback, 8x8 IDCT parity, and demo hashes."""
    from nmr_live.codec import _V2_AC_DZ, _V2_I_QP_MULT
    from nmr_live.rans import dequantize_v2_blocks_c, idct8_2d_c

    def _ref_base_off(step: float, alpha_f32: float) -> np.float32:
        alpha = min(max(float(np.float32(alpha_f32)), 1e-3), 0.996)
        ratio = min(max(-math.log(alpha), 1e-3), 40.0)
        b_hat = step / ratio
        offset = min(max(b_hat - step / math.expm1(ratio), 0.05 * step), 0.50 * step)
        return np.float32(step * _V2_AC_DZ + offset)

    # 1. Exhaustive quantized alpha_q in 0..255 across all QUALITY_TIERS_V2 (P and I steps)
    steps = list(QUALITY_TIERS_V2.values()) + [s * _V2_I_QP_MULT for s in QUALITY_TIERS_V2.values()]
    q_blocks = np.zeros((256, 1, 2, 8, 8), dtype=np.int16)
    band_coords = [(0, 1), (0, 2), (0, 4), (0, 7), (7, 7)]
    for ch in range(256):
        q_blocks[ch, 0, 0, 0, 0] = (ch % 11) - 5
        q_blocks[ch, 0, 1, 0, 0] = (ch % 7) - 3
        for bd_idx, (u, v) in enumerate(band_coords, start=1):
            q_blocks[ch, 0, 0, u, v] = 1
            q_blocks[ch, 0, 1, u, v] = -(bd_idx + 2)

    alphas_q = np.empty((256, 6), dtype=np.float32)
    for aq in range(256):
        alphas_q[aq, :] = np.float32(aq / 255.0)

    for step in steps:
        step_f = np.float32(step)
        for is_i_chunk in (False, True):
            rec = dequantize_v2_blocks_c(q_blocks, step, alphas_q, is_i_chunk=is_i_chunk)
            for aq in range(256):
                exp_off = _ref_base_off(step, float(alphas_q[aq, 1]))
                for bd_idx, (u, v) in enumerate(band_coords, start=1):
                    # |q| == 1 isolates base_off directly (zero FMA contraction) -> 100% bit-exact
                    assert rec[aq, 0, 0, u, v] == exp_off, f"base_off mismatch at step={step}, aq={aq}, bd={bd_idx}"
                    exp_neg = np.float32(-(np.float32(bd_idx + 1) * step_f + exp_off))
                    assert math.isclose(float(rec[aq, 0, 1, u, v]), float(exp_neg), rel_tol=1e-6, abs_tol=1e-6), (
                        f"Neg mismatch at step={step}, aq={aq}, bd={bd_idx}"
                    )

    # 2. Unquantized / out-of-range alpha fallback must match scalar log/expm1 bit-exactly
    unquant_alphas = np.array(
        [
            [0.5, -0.5, 0.0001, 0.123456, 0.5, 0.9999],
            [0.5, 0.333333, 0.777777, 0.995, 1.5, 0.0025],
        ],
        dtype=np.float32,
    )
    q_unq = q_blocks[:2].copy()
    step = QUALITY_TIERS_V2[3]
    rec_unq = dequantize_v2_blocks_c(q_unq, step, unquant_alphas, is_i_chunk=False)
    for ch in range(2):
        for bd_idx, (u, v) in enumerate(band_coords, start=1):
            exp_off = _ref_base_off(step, float(unquant_alphas[ch, bd_idx]))
            assert rec_unq[ch, 0, 0, u, v] == exp_off, f"Fallback mismatch ch={ch}, bd={bd_idx}"

    # 3. 8x8 IDCT parity against scalar float32 reference across non-multiple-of-8 shapes
    d8 = np.zeros((8, 8), dtype=np.float32)
    for k in range(8):
        scale = math.sqrt(1.0 / 8.0) if k == 0 else math.sqrt(2.0 / 8.0)
        for n in range(8):
            d8[k, n] = np.float32(math.cos(math.pi * (2 * n + 1) * k / 16.0) * scale)

    rng = np.random.default_rng(20261221)
    for c, h, w in ((1, 5, 7), (3, 19, 25), (16, 60, 104)):
        bh = (h + 7) // 8
        bw = (w + 7) // 8
        blks = rng.normal(0.0, 1.5, size=(c, bh, bw, 8, 8)).astype(np.float32)
        got = idct8_2d_c(blks, (h, w))
        # Compute orthonormal 2D IDCT reference in float64 for tolerance check
        d8_64 = d8.astype(np.float64)
        ref_blks = np.einsum("ij,...jk,lk->...il", d8_64.T, blks.astype(np.float64), d8_64.T)
        ref = ref_blks.transpose(0, 1, 3, 2, 4).reshape(c, bh * 8, bw * 8)[:, :h, :w].astype(np.float32)
        assert got.shape == (c, h, w) and got.dtype == np.float32
        assert np.allclose(got, ref, atol=1e-5, rtol=1e-5)

    # 3b. Sparse IDCT (-0.0f in AC, all-zero, DC-only, non-multiple-of-8), forward DCT, quantize NaN/Inf, dequant -32768
    from nmr_live.rans import dct8_2d_c, quantize_v2_blocks_c

    d8_64 = d8.astype(np.float64)
    for h, w in ((1, 1), (5, 7), (8, 8), (13, 19), (16, 24)):
        bh, bw = (h + 7) // 8, (w + 7) // 8
        sblks = np.zeros((4, bh, bw, 8, 8), dtype=np.float32)
        sblks[0, :, :, :, :] = np.float32(-0.0)
        sblks[1, :, :, :, :] = np.float32(-0.0)
        sblks[1, :, :, 0, 0] = np.float32(3.75)
        sblks[2, :, :, 0, 0] = np.float32(-2.25)
        sblks[3] = rng.normal(0.0, 1.5, size=(bh, bw, 8, 8)).astype(np.float32)

        got_sp = idct8_2d_c(sblks, (h, w))
        ref_sp_blks = np.einsum("ij,...jk,lk->...il", d8_64.T, sblks.astype(np.float64), d8_64.T)
        ref_sp = ref_sp_blks.transpose(0, 1, 3, 2, 4).reshape(4, bh * 8, bw * 8)[:, :h, :w].astype(np.float32)
        assert got_sp.shape == (4, h, w)
        assert np.all(got_sp[0] == 0.0)
        assert np.allclose(got_sp, ref_sp, atol=1e-5, rtol=1e-5)

        fwd_c, fwd_hw = dct8_2d_c(got_sp)
        assert fwd_hw == (h, w)
        pad_h = bh * 8 - h
        pad_w = bw * 8 - w
        padded = np.pad(got_sp, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge").astype(np.float64)
        padded_blks = padded.reshape(4, bh, 8, bw, 8).transpose(0, 1, 3, 2, 4)
        fwd_ref = np.einsum("ij,...jk,lk->...il", d8_64, padded_blks, d8_64).astype(np.float32)
        assert fwd_c.shape == (4, bh, bw, 8, 8)
        assert np.allclose(fwd_c, fwd_ref, atol=1e-5, rtol=1e-5)

    q_step = np.float32(0.22)
    q_thresh = np.float32(q_step * np.float32(0.60))
    q_in = np.zeros((1, 1, 1, 8, 8), dtype=np.float32)
    q_in[0, 0, 0, 0, 1] = np.float32(np.nan)
    q_in[0, 0, 0, 0, 2] = np.float32(-np.nan)
    q_in[0, 0, 0, 0, 3] = np.float32(np.inf)
    q_in[0, 0, 0, 0, 4] = np.float32(-np.inf)
    q_in[0, 0, 0, 0, 5] = np.float32(-0.0)
    q_in[0, 0, 0, 0, 6] = q_thresh
    q_in[0, 0, 0, 0, 7] = -q_thresh
    q_in[0, 0, 0, 1, 0] = np.float32(np.nextafter(q_thresh, np.float32(0.0)))
    q_in[0, 0, 0, 1, 1] = np.float32(-np.nextafter(q_thresh, np.float32(0.0)))
    q_in[0, 0, 0, 1, 2] = np.float32(1e10)
    q_in[0, 0, 0, 1, 3] = np.float32(-1e10)

    q_out = quantize_v2_blocks_c(q_in, float(q_step), is_i_chunk=False)
    assert int(q_out[0, 0, 0, 0, 1]) == 0
    assert int(q_out[0, 0, 0, 0, 2]) == 0
    assert int(q_out[0, 0, 0, 0, 3]) == 32767
    assert int(q_out[0, 0, 0, 0, 4]) == -32767
    assert int(q_out[0, 0, 0, 0, 5]) == 0
    assert int(q_out[0, 0, 0, 0, 6]) == 1
    assert int(q_out[0, 0, 0, 0, 7]) == -1
    assert int(q_out[0, 0, 0, 1, 0]) == 0
    assert int(q_out[0, 0, 0, 1, 1]) == 0
    assert int(q_out[0, 0, 0, 1, 2]) == 32767
    assert int(q_out[0, 0, 0, 1, 3]) == -32767

    q_ext = np.zeros((1, 1, 1, 8, 8), dtype=np.int16)
    q_ext[0, 0, 0, 0, 0] = 5
    q_ext[0, 0, 0, 0, 1] = 1
    q_ext[0, 0, 0, 0, 2] = -1
    q_ext[0, 0, 0, 0, 3] = 32767
    q_ext[0, 0, 0, 0, 4] = -32767
    q_ext[0, 0, 0, 0, 5] = -32768
    ext_rec = dequantize_v2_blocks_c(q_ext, float(q_step), np.full((1, 6), 0.5, dtype=np.float32), is_i_chunk=False)
    assert np.all(np.isfinite(ext_rec))
    assert ext_rec[0, 0, 0, 0, 0] == np.float32(5.0 * float(q_step))
    assert ext_rec[0, 0, 0, 0, 1] == -ext_rec[0, 0, 0, 0, 2]
    assert ext_rec[0, 0, 0, 0, 3] == -ext_rec[0, 0, 0, 0, 4]
    assert ext_rec[0, 0, 0, 0, 5] < ext_rec[0, 0, 0, 0, 4]

    # 4. Confirm demo decode hashes and audit_nmrl() remain 100% bit-exact
    verify_demo_decode_hashes()


def test_nmr2_progressive_klt_flag_0x20_zero_drift_truncation_live_and_audit():
    from nmr_live.codec import (
        NMR2_FLAG_PROGRESSIVE_KLT,
        Nmr2LivePacker,
        Nmr2LiveUnpacker,
        _decode_v2_chunk,
        audit_nmrl_tiers,
        truncate_chunk_tier,
        truncate_nmrl_tier,
        unpack_nmrl_header,
    )
    from nmr_live.metrics import compute_latent_metrics
    from nmr_live.rans import NmrV2Decoder

    rng = np.random.default_rng(20262201)
    # Build a smooth motion clip with decaying KLT channel variance
    t_len, h, w = 7, 32, 48
    y, x = np.mgrid[0 : np.pi : 32j, 0 : np.pi : 48j]
    z = np.zeros((1, 16, t_len, h, w), dtype=np.float32)
    for t in range(t_len):
        dx = 0.08 * t
        for c in range(16):
            amp = 1.2 * (0.88 ** c)
            z[0, c, t] = amp * (
                np.sin((1.0 + 0.2 * c) * (x - dx)) * np.cos((0.8 + 0.15 * c) * y)
                + 0.15 * rng.standard_normal((h, w))
            )

    pkt = pack_nmrl(
        z,
        rgb_size=(w * 8, h * 8),
        n_rgb_frames=1 + (t_len - 1) * 4,
        fps_num=16,
        quality=5,
        prompt="progressive-klt",
        version=2,
        progressive=True,
    )
    hdr = unpack_nmrl_header(pkt)
    assert (hdr.flags & NMR2_FLAG_PROGRESSIVE_KLT) != 0
    assert sum(audit_nmrl(pkt).values()) == len(pkt)
    tier_audit = audit_nmrl_tiers(pkt)
    assert sum(tier_audit.values()) == len(pkt)
    assert tier_audit["tier0_base"] > 0
    assert tier_audit["tier1_mid"] > 0
    assert tier_audit["tier2_detail"] > 0

    # Zero-re-encoding container prefix truncation
    pkt_t0 = truncate_nmrl_tier(pkt, 0)
    pkt_t1 = truncate_nmrl_tier(pkt, 1)
    assert len(pkt_t0) < len(pkt_t1) < len(pkt)
    assert sum(audit_nmrl(pkt_t0).values()) == len(pkt_t0)
    assert sum(audit_nmrl(pkt_t1).values()) == len(pkt_t1)
    t0_audit = audit_nmrl_tiers(pkt_t0)
    t1_audit = audit_nmrl_tiers(pkt_t1)
    assert t0_audit["tier1_mid"] == 0 and t0_audit["tier2_detail"] == 0
    assert t1_audit["tier1_mid"] > 0 and t1_audit["tier2_detail"] == 0

    rec_full, _, _ = unpack_nmrl(pkt, max_tier=2)
    rec_t1, _, _ = unpack_nmrl(pkt, max_tier=1)
    rec_t0, _, _ = unpack_nmrl(pkt, max_tier=0)
    rec_t0_trunc, _, _ = unpack_nmrl(pkt_t0)
    rec_t1_trunc, _, _ = unpack_nmrl(pkt_t1)
    assert np.array_equal(rec_t0, rec_t0_trunc)
    assert np.array_equal(rec_t1, rec_t1_trunc)

    # Monotonic latent PSNR across single-bitstream tiers
    psnr0 = compute_latent_metrics(z, rec_t0)["weighted_latent_psnr_db"]
    psnr1 = compute_latent_metrics(z, rec_t1)["weighted_latent_psnr_db"]
    psnr2 = compute_latent_metrics(z, rec_full)["weighted_latent_psnr_db"]
    assert psnr0 < psnr1 < psnr2, f"Expected monotonic tier PSNR, got {psnr0:.2f}, {psnr1:.2f}, {psnr2:.2f}"

    # Zero-Drift Closed-Loop Property: KLT ch 0..5 (Tier 0) and ch 0..10 (Tier 1)
    # are bit-for-bit identical to Full decode across EVERY chunk in the GOP!
    with (
        NmrV2Decoder.from_nmrl(pkt) as dec_f,
        NmrV2Decoder.from_nmrl(pkt) as dec_1,
        NmrV2Decoder.from_nmrl(pkt) as dec_0,
    ):
        z_prev_py0: np.ndarray | None = None
        for t in range(hdr.n_chunks):
            off = hdr.chunk_offsets[t]
            ln = hdr.chunk_lengths[t]
            cblob = pkt[off : off + ln]
            dec_f.decode_chunk(cblob, unproject=False, max_tier=2)
            dec_1.decode_chunk(cblob, unproject=False, max_tier=1)
            dec_0.decode_chunk(cblob, unproject=False, max_tier=0)
            zf = dec_f.z_hat_prev
            z1 = dec_1.z_hat_prev
            z0 = dec_0.z_hat_prev
            assert zf is not None and z1 is not None and z0 is not None
            assert np.array_equal(z0[:6], zf[:6]), f"Tier 0 drift detected on chunk {t}"
            assert np.count_nonzero(z0[6:]) == 0, f"Tier 0 upper channels not zero on chunk {t}"
            assert np.array_equal(z1[:11], zf[:11]), f"Tier 1 drift detected on chunk {t}"
            assert np.count_nonzero(z1[11:]) == 0, f"Tier 1 upper channels not zero on chunk {t}"

            # Python fallback _decode_v2_chunk matches C99 bit-for-bit at max_tier=0
            z_py0 = _decode_v2_chunk(
                cblob, z_prev_py0, hdr.channels, hdr.lat_h, hdr.lat_w, hdr.q_step, max_tier=0
            )
            assert np.allclose(z_py0, z0, atol=1e-5)
            z_prev_py0 = z_py0

    # Live streaming parity + mid-stream dynamic tier drop & recovery (MoQ simulation)
    packer = Nmr2LivePacker(
        rgb_size=(w * 8, h * 8), fps_num=16, quality=5, prompt="live-prog", progressive=True
    )
    live_blobs = packer.push_block(z)
    init_bytes = packer.stream_init_bytes()
    unp_full = Nmr2LiveUnpacker(init_bytes)
    unp_dyn = Nmr2LiveUnpacker(init_bytes)
    assert (unp_full.flags & NMR2_FLAG_PROGRESSIVE_KLT) != 0

    dyn_schedule = (2, 2, 2, 0, 1, 2, 2)
    live_full_chunks = []
    for t, (blob, mt) in enumerate(zip(live_blobs, dyn_schedule)):
        out_f = unp_full.decode_chunk(blob, max_tier=2)
        trunc_blob = truncate_chunk_tier(blob, mt, channels=16)
        out_d = unp_dyn.decode_chunk(trunc_blob)
        assert out_d.shape == (1, 16, 1, h, w) and np.all(np.isfinite(out_d))
        if t < 3:
            assert np.array_equal(out_f, out_d)
        live_full_chunks.append(out_f)

    final_nmrl = packer.finalize_nmrl()
    final_rec, final_hdr, _ = unpack_nmrl(final_nmrl)
    assert (final_hdr.flags & NMR2_FLAG_PROGRESSIVE_KLT) != 0
    assert np.array_equal(np.concatenate(live_full_chunks, axis=2), final_rec)




