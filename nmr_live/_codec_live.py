"""Incremental live streaming NMR2 packer and unpacker."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from nmr_live._codec_chunks import (
    _V2ChunkDecodeState,
    _encode_v2_chunk_adaptive,
    _encode_v2_klt_refresh_chunk,
)
from nmr_live._codec_motion_klt import (
    _estimate_klt_refresh_rd_gain,
    _fit_klt_from_weighted_cov,
    _klt_refresh_header_nbytes,
    _measure_klt_drift,
    _project_klt_chunk,
    _rotate_klt_reference,
    _v2_ldp_schedule_step,
)
from nmr_live._codec_wire import (
    NMR2_FLAG_ADAPTIVE_KLT,
    NMR2_FLAG_CHANNEL_SKIP,
    NMR2_FLAG_COMPACT_MOTION,
    NMR2_FLAG_MIDSTREAM_INTRA,
    NMR2_FLAG_OBMC,
    NMR2_FLAG_PROGRESSIVE_KLT,
    NMR2_FLAG_QUARTERPEL_MV,
    NMR_VERSION_V2,
    QUALITY_TIERS,
    QUALITY_TIERS_V2,
    _LIVE_INIT_STRUCT,
    _V2_KLT_DRIFT_LEAK_THRESH,
    _V2_KLT_DRIFT_MEAN_THRESH,
    _V2_KLT_REFRESH_COOLDOWN,
    _V2_KLT_REFRESH_TAGS,
    _V2_LDP_KEY_P_QP_MULT,
    _V2_MIDSTREAM_INTRA_TAGS,
    _V2_RDOQ_LAM,
    _V2_REFRESH_TAGS,
    _V2_TAG_KEY_P,
    _V2_TAG_KLT_REFRESH_I,
    _V2_TAG_KLT_REFRESH_P,
    _assemble_nmr2_container,
    _chunk_uses_v3_channel_skip,
    _chunk_uses_v3_progressive,
    _pack_nmr2_live_init,
)
from nmr_live.mc_mlx import WAN21_CH_WEIGHTS, fit_klt_transform
from nmr_live.rans import ChunkMotionField, NmrV2Decoder, klt_cov_f64_c, sum_sq_f32_c


class Nmr2LivePacker:
    """Incremental continuous NMR2 chunk packer with finalized seekable `.nmrl` emission."""

    def __init__(
        self,
        *,
        rgb_size: tuple[int, int],
        fps_num: int = 16,
        fps_den: int = 1,
        quality: int = 3,
        prompt: str = "",
        metadata: dict[str, Any] | None = None,
        stats: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        channel_skip: bool = True,
        progressive: bool = False,
    ) -> None:
        if quality not in QUALITY_TIERS:
            raise ValueError(f"Invalid quality tier: {quality} (expected 1..5)")
        self.rgb_w, self.rgb_h = int(rgb_size[0]), int(rgb_size[1])
        self.fps_num = int(fps_num)
        self.fps_den = int(fps_den)
        self.quality = int(quality)
        self.base_step = QUALITY_TIERS_V2[self.quality]
        self.prompt = prompt
        self.metadata: dict[str, Any] = dict(metadata or {})
        self.channel_skip: bool = bool(channel_skip)
        self.progressive: bool = bool(progressive)

        self.channels: int = 0
        self.lat_h: int = 0
        self.lat_w: int = 0
        self.means: np.ndarray | None = None
        self.ch_w: np.ndarray | None = None
        self.klt_u: np.ndarray | None = None
        self._init_means: np.ndarray | None = None
        self._init_klt_u: np.ndarray | None = None
        self._explicit_stats: bool = stats is not None
        if stats is not None:
            m, w, u = stats
            self.means = np.asarray(m, dtype=np.float32).copy()
            self.ch_w = np.asarray(w, dtype=np.float32).copy()
            self.klt_u = np.asarray(u, dtype=np.float32).copy()
            self._init_means = self.means.copy()
            self._init_klt_u = self.klt_u.copy()
            self.channels = int(self.means.shape[0])

        self.z_hat_prev: np.ndarray | None = None
        self.chunk_blobs: list[bytes] = []
        self.n_rgb_frames: int = 0
        self._chunks_since_refresh: int = 0
        self._chunks_since_klt_update: int = 0
        # Causal running mean & centered scatter sufficient statistics within the active scene
        self._cov_n: int = 0
        self._cov_mean: np.ndarray | None = None
        self._cov_m2: np.ndarray | None = None
        self._last_raw_chunk: np.ndarray | None = None
        self._basis_chunks: int = 0

    @staticmethod
    def _normalize_block(latents: np.ndarray) -> np.ndarray:
        arr = np.asarray(latents, dtype=np.float32)
        if arr.ndim == 3:  # [C, H, W] -> [C, 1, H, W]
            return arr[:, None, :, :]
        if arr.ndim == 4:  # [1, C, H, W] or [C, T, H, W]
            if arr.shape[0] == 1 and arr.shape[1] >= 4:
                return arr[0][:, None, :, :]
            return arr
        if arr.ndim == 5:
            if arr.shape[0] != 1:
                raise ValueError(f"Expected batch=1 latents, got {arr.shape}")
            return arr[0]
        raise ValueError(f"Expected 3D/4D/5D latent block, got {arr.shape}")

    def _ensure_initialized(self, first_block_cthw: np.ndarray) -> None:
        channels, _, lat_h, lat_w = first_block_cthw.shape
        if self.lat_h == 0:
            self.channels = channels
            self.lat_h = lat_h
            self.lat_w = lat_w
        if self.means is None or self.ch_w is None or self.klt_u is None:
            self.ch_w = WAN21_CH_WEIGHTS.copy() if channels == 16 else np.ones(channels, dtype=np.float32)
            self.means, self.klt_u = self._fit_transform(first_block_cthw)
            self._init_means = self.means.copy()
            self._init_klt_u = self.klt_u.copy()

    def _fit_transform(self, block_cthw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert self.ch_w is not None
        means = block_cthw.mean(axis=(1, 2, 3)).astype(np.float32)
        klt_u = fit_klt_transform(block_cthw, means=means, ch_w=self.ch_w)
        return means, klt_u

    def _update_running_stats(
        self,
        block_cthw: np.ndarray,
        *,
        reset: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Update causal running mean and covariance sufficient statistics via Chan's merge formula.

        Returns ``(running_means_f32, running_klt_u_f32, block_weighted_cov_f64)``.
        """
        assert self.ch_w is not None
        _, t_b, h, w = block_cthw.shape
        n_b = int(t_b * h * w)
        mu_b = block_cthw.mean(axis=(1, 2, 3), dtype=np.float64)
        mu_b_f32 = mu_b.astype(np.float32)
        cov_b = klt_cov_f64_c(block_cthw, means=mu_b_f32)
        m2_b = cov_b * float(n_b)

        w64 = np.asarray(self.ch_w, dtype=np.float64)
        w_outer = np.outer(w64, w64)
        blk_cov_w = cov_b * w_outer

        # Cap effective window to 12 chunks so gradual regime shifts adapt without stale history
        max_window_n = 12 * h * w
        if reset or self._cov_n == 0 or self._cov_mean is None or self._cov_m2 is None:
            self._cov_n = n_b
            self._cov_mean = mu_b.copy()
            self._cov_m2 = m2_b.copy()
        else:
            eff_na = float(self._cov_n)
            eff_m2a = self._cov_m2
            if self._cov_n > max_window_n:
                scale = float(max_window_n) / float(self._cov_n)
                eff_na = float(max_window_n)
                eff_m2a = self._cov_m2 * scale
            n_tot = eff_na + float(n_b)
            delta = mu_b - self._cov_mean
            self._cov_mean = self._cov_mean + delta * (float(n_b) / n_tot)
            self._cov_m2 = eff_m2a + m2_b + np.outer(delta, delta) * (eff_na * float(n_b) / n_tot)
            self._cov_n = int(round(n_tot))

        run_cov_w = (self._cov_m2 / max(1, self._cov_n)) * w_outer
        run_means = self._cov_mean.astype(np.float32)
        run_klt_u = _fit_klt_from_weighted_cov(run_cov_w)
        return run_means, run_klt_u, blk_cov_w

    def _should_auto_refresh(self, block_cthw: np.ndarray) -> bool:
        if self._explicit_stats or not self.chunk_blobs:
            return False
        if self._chunks_since_klt_update < _V2_KLT_REFRESH_COOLDOWN:
            return False
        assert self.means is not None and self.ch_w is not None and self.klt_u is not None
        leak, mean_shift = _measure_klt_drift(block_cthw, self.means, self.ch_w, self.klt_u)
        return leak > _V2_KLT_DRIFT_LEAK_THRESH or mean_shift > _V2_KLT_DRIFT_MEAN_THRESH

    def stream_init_bytes(self) -> bytes:
        """Serialize compact transform tables so a remote `Nmr2LiveUnpacker` can decode live packets."""
        if self._init_means is None or self.ch_w is None or self._init_klt_u is None or self.lat_h == 0:
            raise RuntimeError("Nmr2LivePacker has not received any chunks yet")
        flags = NMR2_FLAG_COMPACT_MOTION | NMR2_FLAG_QUARTERPEL_MV | NMR2_FLAG_OBMC
        if any(b and b[0] in _V2_MIDSTREAM_INTRA_TAGS for b in self.chunk_blobs[1:]):
            flags |= NMR2_FLAG_MIDSTREAM_INTRA
        if any(b and b[0] in _V2_KLT_REFRESH_TAGS for b in self.chunk_blobs):
            flags |= NMR2_FLAG_ADAPTIVE_KLT
        if self.progressive or any(_chunk_uses_v3_progressive(b, self.channels) for b in self.chunk_blobs):
            flags |= NMR2_FLAG_PROGRESSIVE_KLT
        if any(_chunk_uses_v3_channel_skip(b, self.channels) for b in self.chunk_blobs):
            flags |= NMR2_FLAG_CHANNEL_SKIP
        return _pack_nmr2_live_init(
            quality=self.quality,
            channels=self.channels,
            flags=flags,
            fps_num=self.fps_num,
            fps_den=self.fps_den,
            rgb_w=self.rgb_w,
            rgb_h=self.rgb_h,
            lat_h=self.lat_h,
            lat_w=self.lat_w,
            means=self._init_means,
            scales=self.ch_w,
            klt_u=self._init_klt_u,
        )

    def _encode_refresh_candidate(
        self,
        cur: np.ndarray,
        cand_means: np.ndarray,
        cand_klt_u: np.ndarray,
    ) -> tuple[bytes, np.ndarray, np.ndarray]:
        """Encode candidate ``0x06`` (or ``0x07`` when ``progressive=False``) KLT refresh chunk."""
        assert self.means is not None and self.ch_w is not None and self.klt_u is not None
        cand_u_c = np.ascontiguousarray(cand_klt_u, dtype=np.float32)
        z_klt_new = _project_klt_chunk(cand_u_c, cur, means=cand_means, ch_w=self.ch_w)
        # Progressive KLT (0x20) must never emit 0x07 because reference rotation mixes upper tiers into lower tiers
        if not self.progressive and self.z_hat_prev is not None:
            z_hat_prev_rot = _rotate_klt_reference(
                self.z_hat_prev, self.means, self.klt_u, cand_means, cand_klt_u, self.ch_w
            )
            cand_blob, z_hat_cand = _encode_v2_chunk_adaptive(
                z_klt_new,
                z_hat_prev_rot,
                self.base_step,
                is_first=False,
                is_key_p=True,
                step_mult=_V2_LDP_KEY_P_QP_MULT,
                channel_skip=self.channel_skip,
                progressive=False,
            )
            if cand_blob[0] == _V2_TAG_KEY_P:
                header = (
                    bytes([_V2_TAG_KLT_REFRESH_P])
                    + cand_means.astype("<f4").tobytes()
                    + cand_klt_u.astype("<f4").tobytes()
                )
                return header + cand_blob[1:], z_hat_cand, z_klt_new
        blob, z_hat_cur = _encode_v2_klt_refresh_chunk(
            z_klt_new, cand_means, cand_klt_u, self.base_step, progressive=self.progressive
        )
        return blob, z_hat_cur, z_klt_new

    def _push_single_chunk(
        self,
        block_c1hw: np.ndarray,
        *,
        rgb_frames: int | None = None,
        emit_klt_refresh: bool = False,
        cand_klt: tuple[np.ndarray, np.ndarray] | None = None,
        forced_refresh: bool = False,
        rd_ctx: tuple[np.ndarray, int, float, float] | None = None,
    ) -> bytes:
        assert self.means is not None and self.ch_w is not None and self.klt_u is not None
        cur = block_c1hw[:, 0, :, :]
        is_first = len(self.chunk_blobs) == 0
        if emit_klt_refresh and not is_first and cand_klt is not None:
            cand_means, cand_klt_u = cand_klt
            ref_blob, z_hat_ref, z_klt_new = self._encode_refresh_candidate(cur, cand_means, cand_klt_u)
            commit_refresh = forced_refresh or rd_ctx is None
            keep_blob: bytes | None = None
            z_hat_keep: np.ndarray | None = None
            if not commit_refresh:
                assert rd_ctx is not None
                blk_cov_w, horizon, temp_var_ratio, msh_cur = rd_ctx
                is_key_p, step_mult = _v2_ldp_schedule_step(self._chunks_since_refresh)
                old_u_c = np.ascontiguousarray(self.klt_u, dtype=np.float32)
                z_klt_old = _project_klt_chunk(old_u_c, cur, means=self.means, ch_w=self.ch_w)
                keep_blob, z_hat_keep = _encode_v2_chunk_adaptive(
                    z_klt_old,
                    self.z_hat_prev,
                    self.base_step,
                    is_first=False,
                    is_key_p=is_key_p,
                    step_mult=step_mult,
                    channel_skip=self.channel_skip,
                    progressive=self.progressive,
                )
                d_keep = sum_sq_f32_c(z_klt_old - z_hat_keep)
                d_ref = sum_sq_f32_c(z_klt_new - z_hat_ref)
                lam_rdoq = _V2_RDOQ_LAM * self.base_step * self.base_step
                hdr_nbytes = _klt_refresh_header_nbytes(self.channels)
                extra_bytes = (len(ref_blob) - len(keep_blob) - hdr_nbytes) + (d_ref - d_keep) / (8.0 * lam_rdoq)
                net_gain = _estimate_klt_refresh_rd_gain(
                    blk_cov_w,
                    self.means,
                    self.klt_u,
                    cand_means,
                    cand_klt_u,
                    self.ch_w,
                    self.base_step,
                    lat_h=self.lat_h,
                    lat_w=self.lat_w,
                    horizon_chunks=horizon,
                    is_intra_transition=(ref_blob[0] == _V2_TAG_KLT_REFRESH_I),
                    temporal_var_ratio=temp_var_ratio,
                    transition_extra_bytes=extra_bytes,
                )
                commit_refresh = net_gain > 0.0 or msh_cur > 2.0
            if commit_refresh:
                self.means = cand_means
                self.klt_u = cand_klt_u
                self._basis_chunks = max(1, int(round(self._cov_n / max(1, self.lat_h * self.lat_w))))
                blob = ref_blob
                z_hat_cur = z_hat_ref
                self._chunks_since_refresh = 0
                self._chunks_since_klt_update = 1
            else:
                assert keep_blob is not None and z_hat_keep is not None
                blob = keep_blob
                z_hat_cur = z_hat_keep
                if blob[0] in _V2_REFRESH_TAGS:
                    self._chunks_since_refresh = 0
                else:
                    self._chunks_since_refresh += 1
                self._chunks_since_klt_update += 1
        else:
            klt_u_c = np.ascontiguousarray(self.klt_u, dtype=np.float32)
            z_klt = _project_klt_chunk(klt_u_c, cur, means=self.means, ch_w=self.ch_w)
            if is_first:
                is_key_p, step_mult = False, 1.0
            else:
                is_key_p, step_mult = _v2_ldp_schedule_step(self._chunks_since_refresh)
            blob, z_hat_cur = _encode_v2_chunk_adaptive(
                z_klt,
                self.z_hat_prev,
                self.base_step,
                is_first=is_first,
                is_key_p=is_key_p,
                step_mult=step_mult,
                channel_skip=self.channel_skip,
                progressive=self.progressive,
            )
            if blob[0] in _V2_REFRESH_TAGS:
                self._chunks_since_refresh = 0
            else:
                self._chunks_since_refresh += 1
            self._chunks_since_klt_update += 1
        self.z_hat_prev = z_hat_cur
        self.chunk_blobs.append(blob)
        frames_this = (1 if is_first else 4) if rgb_frames is None else int(rgb_frames)
        self.n_rgb_frames += frames_this
        return blob

    def _prepare_block_klt(
        self,
        block_cthw: np.ndarray,
        *,
        force_klt_refresh: bool,
    ) -> tuple[bool, bool, tuple[np.ndarray, np.ndarray] | None, tuple[np.ndarray, int, float, float] | None]:
        self._ensure_initialized(block_cthw)
        assert self.means is not None and self.ch_w is not None and self.klt_u is not None
        if not self.chunk_blobs:
            if not self._explicit_stats:
                self._update_running_stats(block_cthw, reset=True)
                self._basis_chunks = int(block_cthw.shape[1])
            return False, False, None, None
        if force_klt_refresh:
            if not self._explicit_stats:
                self._update_running_stats(block_cthw, reset=True)
            cand_klt = self._fit_transform(block_cthw)
            return True, True, cand_klt, None
        if self._explicit_stats:
            return False, False, None, None

        t_b = block_cthw.shape[1]
        leak_cur, msh_cur = _measure_klt_drift(block_cthw, self.means, self.ch_w, self.klt_u)
        is_hard_cut = msh_cur > _V2_KLT_DRIFT_MEAN_THRESH
        temp_var_ratio = 0.20
        if self._last_raw_chunk is not None:
            blk_m = block_cthw.mean(axis=(1, 2, 3), dtype=np.float32)
            cur_w = (block_cthw[:, 0, :, :] - blk_m[:, None, None]) * self.ch_w[:, None, None]
            diff_w = (block_cthw[:, 0, :, :] - self._last_raw_chunk) * self.ch_w[:, None, None]
            cur_e = sum_sq_f32_c(cur_w)
            diff_e = sum_sq_f32_c(diff_w)
            if cur_e > 1e-12:
                rel_diff = math.sqrt(diff_e / cur_e)
                if rel_diff > 0.85:
                    is_hard_cut = True
                if t_b >= 2:
                    in_diff_e = 0.0
                    for ii in range(1, t_b):
                        in_diff_e += sum_sq_f32_c(
                            (block_cthw[:, ii, :, :] - block_cthw[:, ii - 1, :, :]) * self.ch_w[:, None, None]
                        )
                    in_diff_e /= float(t_b - 1)
                    temp_var_ratio = float(np.clip(in_diff_e / cur_e, 0.08, 0.80))
                else:
                    temp_var_ratio = float(np.clip(diff_e / cur_e, 0.08, 0.80))

        cand_means, cand_klt_u, blk_cov_w = self._update_running_stats(block_cthw, reset=is_hard_cut)
        if self._chunks_since_klt_update < _V2_KLT_REFRESH_COOLDOWN:
            return False, False, None, None
        if not (is_hard_cut or leak_cur > 0.12 or msh_cur > 0.30):
            return False, False, None, None

        horizon = 12 if (is_hard_cut or self._basis_chunks <= 3) else 8
        est_gain = _estimate_klt_refresh_rd_gain(
            blk_cov_w,
            self.means,
            self.klt_u,
            cand_means,
            cand_klt_u,
            self.ch_w,
            self.base_step,
            lat_h=self.lat_h,
            lat_w=self.lat_w,
            horizon_chunks=horizon,
            is_intra_transition=(is_hard_cut or self.progressive),
            temporal_var_ratio=temp_var_ratio,
        )
        if est_gain <= 0.0 and msh_cur <= 2.0:
            return False, False, None, None
        return True, False, (cand_means, cand_klt_u), (blk_cov_w, horizon, temp_var_ratio, msh_cur)

    def push_chunk(
        self,
        z_chunk: np.ndarray,
        *,
        rgb_frames: int | None = None,
        force_klt_refresh: bool = False,
    ) -> bytes:
        """Encode one latent frame ``[1, C, 1, H, W]`` (or ``[C, H, W]``) into an NMR2 chunk blob."""
        block = self._normalize_block(z_chunk)
        if block.shape[1] != 1:
            raise ValueError(f"push_chunk expects T=1 latent frame, got {block.shape}")
        do_refresh, forced_refresh, cand_klt, rd_ctx = self._prepare_block_klt(
            block, force_klt_refresh=force_klt_refresh
        )
        blob = self._push_single_chunk(
            block,
            rgb_frames=rgb_frames,
            emit_klt_refresh=do_refresh,
            cand_klt=cand_klt,
            forced_refresh=forced_refresh,
            rd_ctx=rd_ctx,
        )
        self._last_raw_chunk = block[:, -1, :, :].copy()
        return blob

    def push_block(
        self,
        z_block: np.ndarray,
        *,
        rgb_frames: int | None = None,
        force_klt_refresh: bool = False,
    ) -> list[bytes]:
        """Encode a causal block ``[1, C, T_b, H, W]`` incrementally; fits KLT on block 0 if uninitialized."""
        block = self._normalize_block(z_block)
        t_b = block.shape[1]
        if t_b == 0:
            return []
        do_refresh, forced_refresh, cand_klt, rd_ctx = self._prepare_block_klt(
            block, force_klt_refresh=force_klt_refresh
        )
        per_chunk_rgb = None if rgb_frames is None else int(rgb_frames) // t_b
        blobs: list[bytes] = []
        for i in range(t_b):
            blobs.append(
                self._push_single_chunk(
                    block[:, i : i + 1, :, :],
                    rgb_frames=per_chunk_rgb,
                    emit_klt_refresh=(do_refresh and i == 0),
                    cand_klt=(cand_klt if (do_refresh and i == 0) else None),
                    forced_refresh=(forced_refresh and i == 0),
                    rd_ctx=(rd_ctx if (do_refresh and i == 0) else None),
                )
            )
        self._last_raw_chunk = block[:, -1, :, :].copy()
        if rgb_frames is not None:
            assert per_chunk_rgb is not None
            self.n_rgb_frames += int(rgb_frames) - per_chunk_rgb * t_b
        return blobs

    def finalize_nmrl(
        self,
        *,
        prompt: str | None = None,
        metadata: dict[str, Any] | None = None,
        n_rgb_frames: int | None = None,
    ) -> bytes:
        """Assemble all emitted live chunks into a standard seekable `.nmrl` v2 container."""
        if not self.chunk_blobs or self._init_means is None or self.ch_w is None or self._init_klt_u is None:
            raise RuntimeError("Cannot finalize empty Nmr2LivePacker")
        final_meta = dict(self.metadata)
        if metadata:
            final_meta.update(metadata)
        return _assemble_nmr2_container(
            quality=self.quality,
            channels=self.channels,
            fps_num=self.fps_num,
            fps_den=self.fps_den,
            rgb_w=self.rgb_w,
            rgb_h=self.rgb_h,
            n_rgb_frames=int(n_rgb_frames if n_rgb_frames is not None else self.n_rgb_frames),
            lat_h=self.lat_h,
            lat_w=self.lat_w,
            prompt=self.prompt if prompt is None else prompt,
            metadata=final_meta,
            means=self._init_means,
            ch_w=self.ch_w,
            klt_u=self._init_klt_u,
            chunk_blobs=self.chunk_blobs,
            progressive=self.progressive,
        )


class Nmr2LiveUnpacker:
    """Incremental NMR2 live chunk decoder matching `Nmr2LivePacker` bit-for-bit."""

    def __init__(self, init_bytes: bytes) -> None:
        if len(init_bytes) < _LIVE_INIT_STRUCT.size:
            raise ValueError("Live init buffer too short")
        version, quality, channels, flags, fps_num, fps_den, rgb_w, rgb_h, lat_h, lat_w = _LIVE_INIT_STRUCT.unpack_from(
            init_bytes, 0
        )
        if version != NMR_VERSION_V2:
            raise ValueError(f"Unsupported live NMR version: {version}")
        pos = _LIVE_INIT_STRUCT.size
        s_bytes = channels * 4
        k_bytes = channels * channels * 4
        self.quality = quality
        self.flags = flags
        self.base_step = QUALITY_TIERS_V2[quality]
        self.channels = channels
        self.fps_num = fps_num
        self.fps_den = fps_den
        self.rgb_width = rgb_w
        self.rgb_height = rgb_h
        self.lat_h = lat_h
        self.lat_w = lat_w
        means = np.frombuffer(init_bytes[pos : pos + s_bytes], dtype="<f4").copy()
        pos += s_bytes
        self.scales = np.frombuffer(init_bytes[pos : pos + s_bytes], dtype="<f4").copy()
        pos += s_bytes
        klt_u = np.frombuffer(init_bytes[pos : pos + k_bytes], dtype="<f4").reshape(channels, channels).copy()
        c_dec = NmrV2Decoder.from_live_init(init_bytes)
        self._state = _V2ChunkDecodeState(
            channels=channels,
            lat_h=lat_h,
            lat_w=lat_w,
            base_step=self.base_step,
            flags=flags,
            means=means,
            scales=self.scales,
            klt_u=klt_u,
            quality=quality,
            c_decoder=c_dec,
        )

    @property
    def means(self) -> np.ndarray:
        return self._state.means

    @property
    def klt_u(self) -> np.ndarray:
        return self._state.klt_u

    @property
    def klt_t(self) -> np.ndarray:
        return self._state.klt_t

    @property
    def inv_w(self) -> np.ndarray:
        return self._state.inv_w

    @property
    def _klt_inv_w(self) -> np.ndarray:
        return self._state.klt_inv_w

    @property
    def z_hat_prev(self) -> np.ndarray | None:
        return self._state.z_hat_prev

    def decode_chunk(
        self,
        chunk_bytes: bytes,
        *,
        capture_motion: bool = False,
        max_tier: int = 2,
    ) -> np.ndarray:
        """Decode one arriving NMR2 chunk blob into denormalized latent ``[1, C, 1, H, W]``."""
        denorm = self._state.decode_chunk(
            chunk_bytes, unproject=True, capture_motion=capture_motion, max_tier=max_tier
        )
        assert denorm is not None
        return denorm[None, :, None, :, :]

    def last_motion_field(self) -> ChunkMotionField | None:
        """Return compact decoded MV metadata for the most recent chunk, or ``None`` for intra."""
        return self._state.last_motion_field()
