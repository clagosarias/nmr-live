"""Incremental live streaming NMR2 packer and unpacker."""

from __future__ import annotations

from typing import Any

import numpy as np

from nmr_live._codec_chunks import (
    _V2ChunkDecodeState,
    _encode_v2_chunk_adaptive,
    _encode_v2_klt_refresh_chunk,
)
from nmr_live._codec_motion_klt import (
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
    _V2_REFRESH_TAGS,
    _V2_TAG_KEY_P,
    _V2_TAG_KLT_REFRESH_P,
    _assemble_nmr2_container,
    _chunk_uses_v3_channel_skip,
    _chunk_uses_v3_progressive,
    _pack_nmr2_live_init,
)
from nmr_live.mc_mlx import WAN21_CH_WEIGHTS, fit_klt_transform
from nmr_live.rans import ChunkMotionField, NmrV2Decoder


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

    def _push_single_chunk(
        self,
        block_c1hw: np.ndarray,
        *,
        rgb_frames: int | None = None,
        emit_klt_refresh: bool = False,
        prev_klt: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> bytes:
        assert self.means is not None and self.ch_w is not None and self.klt_u is not None
        cur = block_c1hw[:, 0, :, :]
        klt_u_c = np.ascontiguousarray(self.klt_u, dtype=np.float32)
        z_klt = _project_klt_chunk(klt_u_c, cur, means=self.means, ch_w=self.ch_w)
        is_first = len(self.chunk_blobs) == 0
        if emit_klt_refresh and not is_first:
            if prev_klt is not None and self.z_hat_prev is not None:
                old_means, old_klt_u = prev_klt
                z_hat_prev_rot = _rotate_klt_reference(
                    self.z_hat_prev, old_means, old_klt_u, self.means, self.klt_u, self.ch_w
                )
                cand_blob, z_hat_cand = _encode_v2_chunk_adaptive(
                    z_klt,
                    z_hat_prev_rot,
                    self.base_step,
                    is_first=False,
                    is_key_p=True,
                    step_mult=_V2_LDP_KEY_P_QP_MULT,
                    channel_skip=self.channel_skip,
                    progressive=self.progressive,
                )
                if cand_blob[0] == _V2_TAG_KEY_P:
                    header = (
                        bytes([_V2_TAG_KLT_REFRESH_P])
                        + self.means.astype("<f4").tobytes()
                        + self.klt_u.astype("<f4").tobytes()
                    )
                    blob = header + cand_blob[1:]
                    z_hat_cur = z_hat_cand
                else:
                    blob, z_hat_cur = _encode_v2_klt_refresh_chunk(
                        z_klt, self.means, self.klt_u, self.base_step, progressive=self.progressive
                    )
            else:
                blob, z_hat_cur = _encode_v2_klt_refresh_chunk(
                    z_klt, self.means, self.klt_u, self.base_step, progressive=self.progressive
                )
            self._chunks_since_refresh = 0
            self._chunks_since_klt_update = 1
        else:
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
    ) -> tuple[bool, tuple[np.ndarray, np.ndarray] | None]:
        self._ensure_initialized(block_cthw)
        do_refresh = bool(self.chunk_blobs) and (force_klt_refresh or self._should_auto_refresh(block_cthw))
        prev_klt: tuple[np.ndarray, np.ndarray] | None = None
        if do_refresh:
            assert self.means is not None and self.klt_u is not None
            prev_klt = (self.means, self.klt_u)
            self.means, self.klt_u = self._fit_transform(block_cthw)
        return do_refresh, prev_klt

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
        do_refresh, prev_klt = self._prepare_block_klt(block, force_klt_refresh=force_klt_refresh)
        return self._push_single_chunk(block, rgb_frames=rgb_frames, emit_klt_refresh=do_refresh, prev_klt=prev_klt)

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
        do_refresh, prev_klt = self._prepare_block_klt(block, force_klt_refresh=force_klt_refresh)
        per_chunk_rgb = None if rgb_frames is None else int(rgb_frames) // t_b
        blobs: list[bytes] = []
        for i in range(t_b):
            blobs.append(
                self._push_single_chunk(
                    block[:, i : i + 1, :, :],
                    rgb_frames=per_chunk_rgb,
                    emit_klt_refresh=(do_refresh and i == 0),
                    prev_klt=(prev_klt if (do_refresh and i == 0) else None),
                )
            )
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
