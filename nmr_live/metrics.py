"""Shared CPU-only latent quality, perceptual, temporal, motion-stratified, and BD-Rate metrics.

Uses only NumPy and OpenCV (zero MLX, GPU, or SciPy dependencies) so codec benchmarks,
CI guardrails, and Studio benchmark refreshes run deterministically on any CPU host.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np

from nmr_live.mc_mlx import WAN21_CH_WEIGHTS

DEFAULT_LATENT_PEAK = 6.0
MAX_PSNR_DB = 99.0


def _normalize_latents(ref: np.ndarray, rec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate and normalize latent tensors to shape ``(C, T, H, W)`` float64."""
    a = np.asarray(ref, dtype=np.float64)
    b = np.asarray(rec, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: ref {a.shape} vs rec {b.shape}")
    if a.ndim == 5:
        if a.shape[0] != 1:
            raise ValueError(f"Expected batch size 1 for 5D latents, got {a.shape[0]}")
        a = a[0]
        b = b[0]
    if a.ndim != 4:
        raise ValueError(f"Expected 4D (C, T, H, W) or 5D (1, C, T, H, W) latents, got ndim={a.ndim}")
    return a, b


def _resolve_channel_weights(channels: int, weights: np.ndarray | None = None) -> np.ndarray:
    """Return 1D float64 channel weights of length ``channels``."""
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w.shape[0] != channels:
            raise ValueError(f"Expected {channels} channel weights, got {w.shape[0]}")
        return w
    if channels == len(WAN21_CH_WEIGHTS):
        return WAN21_CH_WEIGHTS.astype(np.float64)
    return np.ones((channels,), dtype=np.float64)


def _mse_to_psnr(mse: float, peak: float = DEFAULT_LATENT_PEAK) -> float:
    if mse <= 1e-12:
        return MAX_PSNR_DB
    return float(10.0 * math.log10((peak * peak) / mse))


def weighted_latent_mse_psnr(
    ref: np.ndarray,
    rec: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    peak: float = DEFAULT_LATENT_PEAK,
) -> tuple[float, float]:
    """Compute Wan 2.1 sensitivity-weighted latent MSE and PSNR (dB, peak=6.0)."""
    a, b = _normalize_latents(ref, rec)
    w = _resolve_channel_weights(a.shape[0], weights)[:, None, None, None]
    diff = (a - b) * w
    wmse = float(np.mean(diff * diff))
    return wmse, _mse_to_psnr(wmse, peak=peak)


def _gaussian_ssim_plane(
    x: np.ndarray,
    y: np.ndarray,
    *,
    peak: float,
    ksize: int,
    sigma: float,
    border: int | None = None,
) -> float:
    """Compute Gaussian-blur SSIM on a single 2D plane or HxWxC frame in float64."""
    x64 = np.ascontiguousarray(x, dtype=np.float64)
    y64 = np.ascontiguousarray(y, dtype=np.float64)
    h, w_dim = x64.shape[:2]
    if border is None:
        border = cv2.BORDER_REFLECT if min(h, w_dim) >= 2 else cv2.BORDER_REPLICATE
    kernel = (int(ksize), int(ksize))
    c1 = (0.01 * peak) ** 2
    c2 = (0.03 * peak) ** 2

    mu_x = cv2.GaussianBlur(x64, kernel, sigmaX=sigma, sigmaY=sigma, borderType=border)
    mu_y = cv2.GaussianBlur(y64, kernel, sigmaX=sigma, sigmaY=sigma, borderType=border)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y
    sigma_x2 = np.maximum(
        cv2.GaussianBlur(x64 * x64, kernel, sigmaX=sigma, sigmaY=sigma, borderType=border) - mu_x2,
        0.0,
    )
    sigma_y2 = np.maximum(
        cv2.GaussianBlur(y64 * y64, kernel, sigmaX=sigma, sigmaY=sigma, borderType=border) - mu_y2,
        0.0,
    )
    sigma_xy = cv2.GaussianBlur(x64 * y64, kernel, sigmaX=sigma, sigmaY=sigma, borderType=border) - mu_xy
    num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    return float(np.mean(num / den))


def rgb_ssim(
    ref: np.ndarray,
    test: np.ndarray,
    *,
    peak: float = 255.0,
    ksize: int = 11,
    sigma: float = 1.5,
) -> float:
    """Compute mean Gaussian-blur SSIM across ``[T, H, W, 3]`` or ``[H, W, 3]`` RGB frames."""
    a = np.asarray(ref, dtype=np.float64)
    b = np.asarray(test, dtype=np.float64)
    if a.ndim == 3 and b.ndim == 3:
        if a.shape != b.shape:
            raise ValueError(f"Shape mismatch: ref {a.shape} vs test {b.shape}")
        return _gaussian_ssim_plane(a, b, peak=peak, ksize=ksize, sigma=sigma)
    if a.ndim != 4 or b.ndim != 4:
        raise ValueError(f"Expected 3D (H, W, C) or 4D (T, H, W, C) frames, got ndim={a.ndim} and {b.ndim}")
    if a.shape[1:] != b.shape[1:]:
        raise ValueError(f"Frame shape mismatch: ref {a.shape[1:]} vs test {b.shape[1:]}")
    n = min(a.shape[0], b.shape[0])
    if n == 0:
        return 0.0
    total = sum(_gaussian_ssim_plane(a[ti], b[ti], peak=peak, ksize=ksize, sigma=sigma) for ti in range(n))
    return float(total / n)


def weighted_latent_ssim(
    ref: np.ndarray,
    rec: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    peak: float = DEFAULT_LATENT_PEAK,
    ksize: int = 7,
    sigma: float = 1.5,
) -> float:
    """Compute sensitivity-weighted 7x7 Gaussian SSIM across ``(C, T)`` latent planes."""
    a, b = _normalize_latents(ref, rec)
    c, t, h, w_dim = a.shape
    ch_w = _resolve_channel_weights(c, weights)
    # Channel sensitivity weights squared match MSE energy weighting (WAN21_CH_SENS / mean).
    ch_w_norm = (ch_w * ch_w) / max(1e-12, float(np.sum(ch_w * ch_w)))

    border = cv2.BORDER_REFLECT if min(h, w_dim) >= 2 else cv2.BORDER_REPLICATE

    weighted_sum = 0.0
    for ci in range(c):
        plane_ssims = 0.0
        for ti in range(t):
            plane_ssims += _gaussian_ssim_plane(
                a[ci, ti],
                b[ci, ti],
                peak=peak,
                ksize=ksize,
                sigma=sigma,
                border=border,
            )
        weighted_sum += float(ch_w_norm[ci]) * (plane_ssims / max(1, t))
    return float(weighted_sum)


def spatial_edge_retention(
    ref: np.ndarray,
    rec: np.ndarray,
    *,
    weights: np.ndarray | None = None,
) -> float:
    """Compute sensitivity-weighted spatial gradient edge retention ratio ``grad_rec / grad_ref``."""
    a, b = _normalize_latents(ref, rec)
    w = _resolve_channel_weights(a.shape[0], weights)[:, None, None, None]
    aw = a * w
    bw = b * w

    e_ref = 0.0
    e_rec = 0.0
    if aw.shape[3] >= 2:
        gx_ref = aw[:, :, :, 1:] - aw[:, :, :, :-1]
        gx_rec = bw[:, :, :, 1:] - bw[:, :, :, :-1]
        e_ref += float(np.mean(gx_ref * gx_ref))
        e_rec += float(np.mean(gx_rec * gx_rec))
    if aw.shape[2] >= 2:
        gy_ref = aw[:, :, 1:, :] - aw[:, :, :-1, :]
        gy_rec = bw[:, :, 1:, :] - bw[:, :, :-1, :]
        e_ref += float(np.mean(gy_ref * gy_ref))
        e_rec += float(np.mean(gy_rec * gy_rec))

    mag_ref = math.sqrt(e_ref)
    if mag_ref <= 1e-12:
        return 1.0
    return float(math.sqrt(e_rec) / mag_ref)


def edge_grad_psnr_db(
    ref: np.ndarray,
    rec: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    peak: float = DEFAULT_LATENT_PEAK,
) -> float:
    """Compute sensitivity-weighted spatial gradient error PSNR (dB) across H and W axes."""
    a, b = _normalize_latents(ref, rec)
    w = _resolve_channel_weights(a.shape[0], weights)[:, None, None, None]
    aw = a * w
    bw = b * w

    grad_mse = 0.0
    terms = 0
    if aw.shape[3] >= 2:
        gx_err = (aw[:, :, :, 1:] - aw[:, :, :, :-1]) - (bw[:, :, :, 1:] - bw[:, :, :, :-1])
        grad_mse += float(np.mean(gx_err * gx_err))
        terms += 1
    if aw.shape[2] >= 2:
        gy_err = (aw[:, :, 1:, :] - aw[:, :, :-1, :]) - (bw[:, :, 1:, :] - bw[:, :, :-1, :])
        grad_mse += float(np.mean(gy_err * gy_err))
        terms += 1

    if terms == 0:
        return MAX_PSNR_DB
    return _mse_to_psnr(grad_mse / float(terms), peak=peak)


def temporal_diff_psnr(
    ref: np.ndarray,
    rec: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    peak: float = DEFAULT_LATENT_PEAK,
) -> float | None:
    """Compute sensitivity-weighted PSNR (dB) of inter-chunk temporal differences."""
    a, b = _normalize_latents(ref, rec)
    if a.shape[1] < 2:
        return None
    w = _resolve_channel_weights(a.shape[0], weights)[:, None, None, None]
    d_ref = a[:, 1:] - a[:, :-1]
    d_rec = b[:, 1:] - b[:, :-1]
    diff = (d_ref - d_rec) * w
    wmse = float(np.mean(diff * diff))
    return _mse_to_psnr(wmse, peak=peak)


def stratify_motion_and_chunks(
    ref: np.ndarray,
    rec: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    peak: float = DEFAULT_LATENT_PEAK,
    block_size: int = 8,
    key_p_interval: int | None = None,
    refresh_indices: Sequence[int] | None = None,
) -> dict[str, float | None]:
    """Compute I-vs-P breakdown, first-vs-last P drift, Key-P-aware regular-P drift, and 8x8 static vs high-motion block metrics."""
    a, b = _normalize_latents(ref, rec)
    _, t, h, w_dim = a.shape
    w = _resolve_channel_weights(a.shape[0], weights)[:, None, None, None]

    err_sq = ((a - b) * w) ** 2
    i_psnr = _mse_to_psnr(float(np.mean(err_sq[:, 0])), peak=peak)

    if t < 2:
        return {
            "i_chunk_psnr_db": i_psnr,
            "p_chunk_psnr_db": None,
            "i_to_p_drop_db": None,
            "first_p_psnr_db": None,
            "last_p_psnr_db": None,
            "p_drift_db": None,
            "regular_p_drift_db": None,
            "worst_regular_p_drift_db": None,
            "static_block_psnr_db": None,
            "high_motion_block_psnr_db": None,
            "motion_vs_static_drop_db": None,
            "static_block_temporal_psnr_db": None,
            "high_motion_temporal_psnr_db": None,
        }

    p_psnr = _mse_to_psnr(float(np.mean(err_sq[:, 1:])), peak=peak)
    first_p_psnr = _mse_to_psnr(float(np.mean(err_sq[:, 1])), peak=peak)
    last_p_psnr = _mse_to_psnr(float(np.mean(err_sq[:, t - 1])), peak=peak)

    excluded: set[int] = set()
    if refresh_indices is not None:
        excluded.update(int(idx) for idx in refresh_indices)
    if key_p_interval is not None and int(key_p_interval) > 0:
        interval = int(key_p_interval)
        excluded.update(ti for ti in range(1, t) if ti % interval == 0)
    regular_p_indices = [ti for ti in range(1, t) if ti not in excluded]
    if regular_p_indices:
        reg_p_psnrs = [_mse_to_psnr(float(np.mean(err_sq[:, ti])), peak=peak) for ti in regular_p_indices]
        regular_p_drift_db: float | None = float(reg_p_psnrs[0] - reg_p_psnrs[-1])
        worst_regular_p_drift_db: float | None = float(reg_p_psnrs[0] - min(reg_p_psnrs))
    else:
        regular_p_drift_db = None
        worst_regular_p_drift_db = None

    # Inter-chunk weighted delta energy and temporal-difference squared error on P-chunks (t=1..T-1)
    d_ref = a[:, 1:] - a[:, :-1]
    d_rec = b[:, 1:] - b[:, :-1]
    motion_sq = (d_ref * w) ** 2
    td_err_sq = ((d_ref - d_rec) * w) ** 2
    p_err_sq = err_sq[:, 1:]

    # Mean across channels -> shape (T-1, H, W)
    motion_map = np.mean(motion_sq, axis=0)
    err_map = np.mean(p_err_sq, axis=0)
    td_err_map = np.mean(td_err_sq, axis=0)

    bs = max(1, int(block_size))
    motion_blocks: list[float] = []
    err_blocks: list[float] = []
    td_err_blocks: list[float] = []
    for y0 in range(0, h, bs):
        y1 = min(h, y0 + bs)
        for x0 in range(0, w_dim, bs):
            x1 = min(w_dim, x0 + bs)
            m_b = np.mean(motion_map[:, y0:y1, x0:x1], axis=(1, 2))
            e_b = np.mean(err_map[:, y0:y1, x0:x1], axis=(1, 2))
            td_b = np.mean(td_err_map[:, y0:y1, x0:x1], axis=(1, 2))
            motion_blocks.extend(m_b.tolist())
            err_blocks.extend(e_b.tolist())
            td_err_blocks.extend(td_b.tolist())

    m_arr = np.asarray(motion_blocks, dtype=np.float64)
    e_arr = np.asarray(err_blocks, dtype=np.float64)
    td_arr = np.asarray(td_err_blocks, dtype=np.float64)

    q25 = float(np.percentile(m_arr, 25.0))
    q75 = float(np.percentile(m_arr, 75.0))
    if q75 > q25:
        static_mask = m_arr <= q25
        high_motion_mask = m_arr >= q75
    else:
        order = np.argsort(m_arr, kind="stable")
        k = max(1, len(order) // 4)
        static_mask = np.zeros(len(order), dtype=bool)
        high_motion_mask = np.zeros(len(order), dtype=bool)
        static_mask[order[:k]] = True
        high_motion_mask[order[-k:]] = True

    static_psnr = _mse_to_psnr(float(np.mean(e_arr[static_mask])), peak=peak)
    high_motion_psnr = _mse_to_psnr(float(np.mean(e_arr[high_motion_mask])), peak=peak)
    static_td_psnr = _mse_to_psnr(float(np.mean(td_arr[static_mask])), peak=peak)
    high_motion_td_psnr = _mse_to_psnr(float(np.mean(td_arr[high_motion_mask])), peak=peak)

    return {
        "i_chunk_psnr_db": i_psnr,
        "p_chunk_psnr_db": p_psnr,
        "i_to_p_drop_db": float(i_psnr - p_psnr),
        "first_p_psnr_db": first_p_psnr,
        "last_p_psnr_db": last_p_psnr,
        "p_drift_db": float(first_p_psnr - last_p_psnr),
        "regular_p_drift_db": regular_p_drift_db,
        "worst_regular_p_drift_db": worst_regular_p_drift_db,
        "static_block_psnr_db": static_psnr,
        "high_motion_block_psnr_db": high_motion_psnr,
        "motion_vs_static_drop_db": float(static_psnr - high_motion_psnr),
        "static_block_temporal_psnr_db": static_td_psnr,
        "high_motion_temporal_psnr_db": high_motion_td_psnr,
    }


def compute_latent_metrics(
    ref: np.ndarray,
    rec: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    peak: float = DEFAULT_LATENT_PEAK,
    block_size: int = 8,
    key_p_interval: int | None = None,
    refresh_indices: Sequence[int] | None = None,
) -> dict[str, float | None]:
    """Compute the full suite of global, perceptual, temporal, chunk, and motion-block latent metrics."""
    wmse, wpsnr = weighted_latent_mse_psnr(ref, rec, weights=weights, peak=peak)
    wssim = weighted_latent_ssim(ref, rec, weights=weights, peak=peak)
    edge_ret = spatial_edge_retention(ref, rec, weights=weights)
    edge_fid = float(max(0.0, min(1.0, 1.0 - abs(1.0 - edge_ret))))
    edge_grad_psnr = edge_grad_psnr_db(ref, rec, weights=weights, peak=peak)
    td_psnr = temporal_diff_psnr(ref, rec, weights=weights, peak=peak)
    strat = stratify_motion_and_chunks(
        ref,
        rec,
        weights=weights,
        peak=peak,
        block_size=block_size,
        key_p_interval=key_p_interval,
        refresh_indices=refresh_indices,
    )

    return {
        "weighted_latent_mse": wmse,
        "weighted_latent_psnr_db": wpsnr,
        "weighted_latent_ssim": wssim,
        "edge_retention": edge_ret,
        "edge_fidelity": edge_fid,
        "edge_grad_psnr_db": edge_grad_psnr,
        "temporal_diff_psnr_db": td_psnr,
        **strat,
    }


def _prepare_rd_curve(
    rates: Sequence[float],
    psnrs: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    r = np.asarray(rates, dtype=np.float64).reshape(-1)
    p = np.asarray(psnrs, dtype=np.float64).reshape(-1)
    if r.shape != p.shape:
        raise ValueError(f"Rate/PSNR length mismatch: {r.shape[0]} vs {p.shape[0]}")
    valid = np.isfinite(r) & np.isfinite(p) & (r > 0.0)
    r = r[valid]
    p = p[valid]
    if r.size < 2:
        raise ValueError("At least 2 valid positive-rate RD points are required")
    order = np.argsort(r)
    return r[order], p[order]


def _bjontegaard_avg_diff(
    x1: np.ndarray,
    y1: np.ndarray,
    x2: np.ndarray,
    y2: np.ndarray,
) -> float | None:
    """Compute average vertical difference between cubic-interpolated RD curves over their x-overlap."""
    min_x = max(float(np.min(x1)), float(np.min(x2)))
    max_x = min(float(np.max(x1)), float(np.max(x2)))
    if max_x <= min_x + 1e-12:
        return None

    deg1 = min(3, x1.size - 1)
    deg2 = min(3, x2.size - 1)
    poly1 = np.polyfit(x1, y1, deg1)
    poly2 = np.polyfit(x2, y2, deg2)
    int1 = float(np.polyval(np.polyint(poly1), max_x) - np.polyval(np.polyint(poly1), min_x))
    int2 = float(np.polyval(np.polyint(poly2), max_x) - np.polyval(np.polyint(poly2), min_x))
    return float((int2 - int1) / (max_x - min_x))


def bd_rate(
    rates_ref: Sequence[float],
    psnrs_ref: Sequence[float],
    rates_test: Sequence[float],
    psnrs_test: Sequence[float],
) -> float | None:
    """Compute Bjontegaard BD-Rate (%) in pure NumPy.

    Negative values indicate bitrate savings (test is better than ref);
    positive values indicate bitrate overhead/regression (test is worse than ref).
    """
    r1, p1 = _prepare_rd_curve(rates_ref, psnrs_ref)
    r2, p2 = _prepare_rd_curve(rates_test, psnrs_test)
    avg_diff = _bjontegaard_avg_diff(p1, np.log10(r1), p2, np.log10(r2))
    if avg_diff is None:
        return None
    return float((10.0 ** avg_diff - 1.0) * 100.0)


def bd_psnr(
    rates_ref: Sequence[float],
    psnrs_ref: Sequence[float],
    rates_test: Sequence[float],
    psnrs_test: Sequence[float],
) -> float | None:
    """Compute Bjontegaard BD-PSNR (dB) in pure NumPy.

    Positive values indicate quality gain (test is better than ref);
    negative values indicate quality regression (test is worse than ref).
    """
    r1, p1 = _prepare_rd_curve(rates_ref, psnrs_ref)
    r2, p2 = _prepare_rd_curve(rates_test, psnrs_test)
    return _bjontegaard_avg_diff(np.log10(r1), p1, np.log10(r2), p2)


def compute_bd_metrics(
    rates_ref: Sequence[float],
    psnrs_ref: Sequence[float],
    rates_test: Sequence[float],
    psnrs_test: Sequence[float],
) -> dict[str, float | None]:
    """Return both Bjontegaard BD-Rate (%) and BD-PSNR (dB) between reference and test curves."""
    return {
        "bd_rate_pct": bd_rate(rates_ref, psnrs_ref, rates_test, psnrs_test),
        "bd_psnr_db": bd_psnr(rates_ref, psnrs_ref, rates_test, psnrs_test),
    }


def round_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """Return a JSON-friendly rounded copy of a ``compute_latent_metrics`` dictionary."""
    out: dict[str, Any] = {}
    for k, v in metrics.items():
        if v is None:
            out[k] = None
        elif k == "weighted_latent_mse":
            out[k] = round(float(v), 6)
        elif k in ("weighted_latent_ssim", "edge_retention", "edge_fidelity"):
            out[k] = round(float(v), 4)
        else:
            out[k] = round(float(v), 3)
    return out
