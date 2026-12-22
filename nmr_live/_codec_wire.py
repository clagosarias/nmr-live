"""NMR1 / NMR2 wire-format constants, headers, container assembly, and wire-byte auditor."""

from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

NMR_MAGIC = b"NMR1"
NMR_VERSION = 1
NMR_MAGIC_V2 = b"NMR2"
NMR_VERSION_V2 = 2
NMR2_FLAG_MIDSTREAM_INTRA = 0x01
NMR2_FLAG_COMPACT_MOTION = 0x02
NMR2_FLAG_QUARTERPEL_MV = 0x04
NMR2_FLAG_ADAPTIVE_KLT = 0x08
NMR2_FLAG_OBMC = 0x10
NMR2_FLAG_PROGRESSIVE_KLT = 0x20
NMR2_FLAG_CHANNEL_SKIP = 0x40
NMR2_PROGRESSIVE_TIERS = 3
_NMR2_RANS_V3_TAG = 0x03
_NMR2_RANS_V3_PROG_TAG = 0x04
_NMR2_V3_FLAG_CHANNEL_SKIP = 0x02
_NMR2_V3_PROG_FLAG_LONG_LEN = 0x04
_NMR2_V3_PROG_WIRE_FLAGS_MASK = 0x07
_HEADER_STRUCT = struct.Struct(">4sBBBBHHHHHHHHHI")

# (q_step, deadzone_ratio) per quality tier Q1..Q5 for NMR1
QUALITY_TIERS: dict[int, tuple[float, float]] = {
    1: (0.60, 0.50),
    2: (0.40, 0.50),
    3: (0.25, 0.50),
    4: (0.14, 0.50),
    5: (0.06, 0.50),
}

# Calibrated base quantization step in sensitivity-weighted KLT space for NMR2
QUALITY_TIERS_V2: dict[int, float] = {
    1: 0.52,
    2: 0.34,
    3: 0.22,
    4: 0.14,
    5: 0.08,
}
_V2_I_QP_MULT = 0.65
_V2_AC_DZ = 0.60
_V2_RDOQ_LAM = 0.100
_V2_MC_LAM_MV_MULT = 6.0
_V2_MC_LAM_MV_Q1_MULT = 3.0
_V2_MC_LAM_SPLIT_MULT = 12.0
_V2_TAG_I = 0x00
_V2_TAG_P = 0x01
_V2_TAG_MIDSTREAM_I = 0x02
_V2_TAG_P_V2 = 0x03
_V2_TAG_MIDSTREAM_I_FINE = 0x04
_V2_TAG_KEY_P = 0x05
_V2_TAG_KLT_REFRESH_I = 0x06
_V2_TAG_KLT_REFRESH_P = 0x07
_V2_KEY_P_QP_MULT = 0.75
_V2_LDP_QP_SCHEDULE: tuple[float, ...] = (1.02, 1.00, 0.85)
_V2_KEY_P_INTERVAL = len(_V2_LDP_QP_SCHEDULE)
_V2_LDP_KEY_P_QP_MULT = _V2_LDP_QP_SCHEDULE[-1]
_V2_INTRA_TAGS = (_V2_TAG_I, _V2_TAG_MIDSTREAM_I, _V2_TAG_MIDSTREAM_I_FINE, _V2_TAG_KLT_REFRESH_I)
_V2_MIDSTREAM_INTRA_TAGS = (_V2_TAG_MIDSTREAM_I, _V2_TAG_MIDSTREAM_I_FINE, _V2_TAG_KLT_REFRESH_I)
_V2_COMPACT_P_TAGS = (_V2_TAG_P_V2, _V2_TAG_KEY_P, _V2_TAG_KLT_REFRESH_P)
_V2_KLT_REFRESH_TAGS = (_V2_TAG_KLT_REFRESH_I, _V2_TAG_KLT_REFRESH_P)
_V2_REFRESH_TAGS = (
    _V2_TAG_I,
    _V2_TAG_MIDSTREAM_I,
    _V2_TAG_MIDSTREAM_I_FINE,
    _V2_TAG_KEY_P,
    _V2_TAG_KLT_REFRESH_I,
    _V2_TAG_KLT_REFRESH_P,
)
_V2_KLT_DRIFT_LEAK_THRESH = 0.40
_V2_KLT_DRIFT_MEAN_THRESH = 1.25
_V2_KLT_REFRESH_COOLDOWN = 6
_P_V2_FLAG_MV_2D = 0x01
_P_V2_FLAG_LONG_LEN = 0x02
_P_V2_FLAG_QP_MASK = 0x0C
_P_V2_FLAG_QP_LEGACY = 0x00
_P_V2_FLAG_QP_102 = 0x04
_P_V2_FLAG_QP_085 = 0x08
_P_V2_FLAG_QP_RESERVED = 0x0C
_P_V2_FLAG_SUPPORTED_MASK = _P_V2_FLAG_MV_2D | _P_V2_FLAG_LONG_LEN | _P_V2_FLAG_QP_MASK
_V2_MIDSTREAM_INTRA_ENERGY_RATIO = 0.70

_P_CHUNK_HDR = struct.Struct(">IIIH")
_P_V2_CHUNK_HDR_COMPACT = struct.Struct(">HHHH")
_LIVE_INIT_STRUCT = struct.Struct(">BBBBHHHHHH")


@dataclass(frozen=True)
class NmrlHeader:
    """Parsed NMR1 container header, normalization parameters, and chunk index."""

    version: int
    quality: int
    flags: int
    channels: int
    fps_num: int
    fps_den: int
    rgb_width: int
    rgb_height: int
    n_rgb_frames: int
    n_chunks: int
    lat_h: int
    lat_w: int
    prompt: str
    metadata: dict[str, Any]
    means: np.ndarray  # float32 [C]
    scales: np.ndarray  # float32 [C]
    klt_u: np.ndarray | None  # float32 [C, C] for NMR2
    chunk_lengths: list[int]
    chunk_offsets: list[int]
    payload_offset: int
    total_bytes: int

    @property
    def fps(self) -> float:
        return self.fps_num / max(1, self.fps_den)

    @property
    def q_step(self) -> float:
        return QUALITY_TIERS_V2[self.quality] if self.version == NMR_VERSION_V2 else QUALITY_TIERS[self.quality][0]

    def audit_layout(
        self,
        prompt_len: int,
        meta_len: int,
        data: bytes | memoryview | None = None,
    ) -> dict[str, int]:
        header_b = _HEADER_STRUCT.size
        metadata_b = prompt_len + meta_len
        scales_b = self.channels * 8 + (self.channels * self.channels * 4 if self.version == NMR_VERSION_V2 else 0)
        index_b = self.n_chunks * 4
        if self.version == NMR_VERSION_V2 and data is not None:
            i_chunk_b = 0
            p_chunks_b = 0
            for off, ln in zip(self.chunk_offsets, self.chunk_lengths):
                if ln > 0 and data[off] in _V2_INTRA_TAGS:
                    i_chunk_b += ln
                else:
                    p_chunks_b += ln
        else:
            i_chunk_b = self.chunk_lengths[0] if self.chunk_lengths else 0
            p_chunks_b = sum(self.chunk_lengths[1:]) if len(self.chunk_lengths) > 1 else 0
        return {
            "header": header_b,
            "metadata": metadata_b,
            "scales": scales_b,
            "chunk_index": index_b,
            "i_chunk": i_chunk_b,
            "p_chunks": p_chunks_b,
        }


def progressive_tier_bounds(channels: int) -> tuple[int, int, int]:
    """Return exclusive KLT channel upper bounds ``(tier0_end, tier1_end, tier2_end)``.

    For standard Wan 2.1 ``channels=16``, returns ``(6, 11, 16)``:
      - Tier 0 (Base):   ``ch 0..5``
      - Tier 1 (Mid):    ``ch 6..10``
      - Tier 2 (Detail): ``ch 11..15``
    """
    if channels <= 0 or channels > 32:
        raise ValueError(f"Expected 1 <= channels <= 32, got {channels}")
    return ((channels * 6 + 15) // 16, (channels * 11 + 15) // 16, channels)


def _chunk_rans_offset(chunk: bytes | memoryview, channels: int) -> int | None:
    """Return byte offset of the rANS DCT payload inside an NMR2 chunk, or None if invalid."""
    n = len(chunk)
    if n < 2:
        return None
    tag = chunk[0]
    if tag in (_V2_TAG_I, _V2_TAG_MIDSTREAM_I, _V2_TAG_MIDSTREAM_I_FINE):
        return 1
    if tag == _V2_TAG_KLT_REFRESH_I:
        off = 1 + channels * 4 + channels * channels * 4
        return off if off < n else None
    if tag == _V2_TAG_P:
        if 1 + _P_CHUNK_HDR.size > n:
            return None
        l_mv8, l_sf, l_sub, _ = _P_CHUNK_HDR.unpack_from(chunk, 1)
        off = 1 + _P_CHUNK_HDR.size + l_mv8 + l_sf + l_sub
        return off if off < n else None
    if tag in _V2_COMPACT_P_TAGS:
        off = 1 + ((channels * 4 + channels * channels * 4) if tag == _V2_TAG_KLT_REFRESH_P else 0)
        if off >= n:
            return None
        p_flags = chunk[off]
        hdr_struct = _P_CHUNK_HDR if (p_flags & _P_V2_FLAG_LONG_LEN) else _P_V2_CHUNK_HDR_COMPACT
        if off + 1 + hdr_struct.size > n:
            return None
        l_mv8, l_sf, l_sub, _ = hdr_struct.unpack_from(chunk, off + 1)
        rans_off = off + 1 + hdr_struct.size + l_mv8 + l_sf + l_sub
        return rans_off if rans_off < n else None
    return None


def _parse_v3_progressive_header(
    rans_buf: bytes | memoryview,
) -> tuple[int, tuple[int, int, int], int] | None:
    """Parse a ``V3_PROG_TAG (0x04)`` header, returning ``(hdr_len, (l0, l1, l2), present_max_tier)``."""
    n = len(rans_buf)
    if n < 2 or rans_buf[0] != _NMR2_RANS_V3_PROG_TAG:
        return None
    pflags = rans_buf[1]
    if (pflags & ~_NMR2_V3_PROG_WIRE_FLAGS_MASK) != 0 or (pflags & 0x03) != (NMR2_PROGRESSIVE_TIERS - 1):
        return None
    long_len = (pflags & _NMR2_V3_PROG_FLAG_LONG_LEN) != 0
    fmt = ">III" if long_len else ">HHH"
    hdr_len = 2 + (12 if long_len else 6)
    if n < hdr_len:
        return None
    l0, l1, l2 = struct.unpack_from(fmt, rans_buf, 2)
    end0 = hdr_len + l0
    end1 = end0 + l1
    end2 = end1 + l2
    if n == end2:
        present = 2
    elif n == end1:
        present = 1
    elif n == end0:
        present = 0
    else:
        return None
    return hdr_len, (l0, l1, l2), present


def _chunk_uses_v3_progressive(chunk: bytes | memoryview, channels: int) -> bool:
    """Return True if an NMR2 chunk carries a Progressive KLT (tag 0x04) rANS payload."""
    rans_off = _chunk_rans_offset(chunk, channels)
    return rans_off is not None and chunk[rans_off] == _NMR2_RANS_V3_PROG_TAG


def _chunk_uses_v3_channel_skip(chunk: bytes | memoryview, channels: int) -> bool:
    """Return True if a compact NMR2 P-chunk carries rANS v3 Channel-Block Skip (flag 0x02)."""
    if not chunk or chunk[0] not in _V2_COMPACT_P_TAGS:
        return False
    rans_off = _chunk_rans_offset(chunk, channels)
    if rans_off is None:
        return False
    tag = chunk[rans_off]
    if tag == _NMR2_RANS_V3_TAG:
        return rans_off + 1 < len(chunk) and (chunk[rans_off + 1] & _NMR2_V3_FLAG_CHANNEL_SKIP) != 0
    if tag == _NMR2_RANS_V3_PROG_TAG:
        parsed = _parse_v3_progressive_header(memoryview(chunk)[rans_off:])
        if parsed is None:
            return False
        hdr_len, lens, present = parsed
        pos = rans_off + hdr_len
        for t in range(present + 1):
            tlen = lens[t]
            if tlen >= 2 and chunk[pos] == _NMR2_RANS_V3_TAG and (chunk[pos + 1] & _NMR2_V3_FLAG_CHANNEL_SKIP) != 0:
                return True
            pos += tlen
    return False


def truncate_chunk_tier(chunk: bytes, max_tier: int, channels: int = 16) -> bytes:
    """Zero-re-encoding prefix truncation of one progressive NMR2 chunk to ``max_tier`` (0, 1, or 2)."""
    if max_tier not in (0, 1, 2):
        raise ValueError(f"max_tier must be 0, 1, or 2, got {max_tier}")
    rans_off = _chunk_rans_offset(chunk, channels)
    if rans_off is None or chunk[rans_off] != _NMR2_RANS_V3_PROG_TAG:
        return chunk
    parsed = _parse_v3_progressive_header(memoryview(chunk)[rans_off:])
    if parsed is None:
        raise ValueError("Invalid progressive KLT rANS header in chunk")
    hdr_len, lens, present = parsed
    eff = min(max_tier, present)
    keep_len = rans_off + hdr_len + sum(lens[: eff + 1])
    return chunk[:keep_len]


def truncate_nmrl_tier(data: bytes, max_tier: int) -> bytes:
    """Strip a progressive NMR2 `.nmrl` container down to ``max_tier`` (0..2) with zero re-encoding.

    Updates only the per-chunk byte lengths in the seek table; chunk headers, motion vectors,
    transform tables, and remaining tier bitstreams are copied verbatim.
    """
    if max_tier not in (0, 1, 2):
        raise ValueError(f"max_tier must be 0, 1, or 2, got {max_tier}")
    hdr = unpack_nmrl_header(data)
    if hdr.version != NMR_VERSION_V2:
        raise ValueError("truncate_nmrl_tier requires an NMR2 container")
    mv = memoryview(data)
    trunc_chunks = [
        truncate_chunk_tier(bytes(mv[off : off + ln]), max_tier, channels=hdr.channels)
        for off, ln in zip(hdr.chunk_offsets, hdr.chunk_lengths)
    ]
    idx_nbytes = hdr.n_chunks * 4
    prefix_before_index = bytes(mv[: hdr.payload_offset - idx_nbytes])
    new_lengths = struct.pack(f">{hdr.n_chunks}I", *(len(c) for c in trunc_chunks))
    return b"".join([prefix_before_index, new_lengths, *trunc_chunks])


def _assemble_nmr2_container(
    *,
    quality: int,
    channels: int,
    fps_num: int,
    fps_den: int,
    rgb_w: int,
    rgb_h: int,
    n_rgb_frames: int,
    lat_h: int,
    lat_w: int,
    prompt: str,
    metadata: dict[str, Any] | None,
    means: np.ndarray,
    ch_w: np.ndarray,
    klt_u: np.ndarray,
    chunk_blobs: list[bytes],
    progressive: bool = False,
) -> bytes:
    """Serialize header, transform tables, seek table, and chunk payloads into NMR2 bytes."""
    n_chunks = len(chunk_blobs)
    flags = 0
    if any(b and b[0] in _V2_MIDSTREAM_INTRA_TAGS for b in chunk_blobs[1:]):
        flags |= NMR2_FLAG_MIDSTREAM_INTRA
    if any(b and b[0] in _V2_COMPACT_P_TAGS for b in chunk_blobs):
        flags |= NMR2_FLAG_COMPACT_MOTION | NMR2_FLAG_QUARTERPEL_MV | NMR2_FLAG_OBMC
    if any(b and b[0] in _V2_KLT_REFRESH_TAGS for b in chunk_blobs):
        flags |= NMR2_FLAG_ADAPTIVE_KLT
    if progressive or any(_chunk_uses_v3_progressive(b, channels) for b in chunk_blobs):
        flags |= NMR2_FLAG_PROGRESSIVE_KLT
    if any(_chunk_uses_v3_channel_skip(b, channels) for b in chunk_blobs):
        flags |= NMR2_FLAG_CHANNEL_SKIP
    prompt_bytes = prompt.encode("utf-8")
    meta_bytes = json.dumps(metadata or {}, separators=(",", ":"), sort_keys=True).encode("utf-8")
    header_bytes = _HEADER_STRUCT.pack(
        NMR_MAGIC_V2,
        NMR_VERSION_V2,
        quality,
        flags,
        channels,
        int(fps_num),
        int(fps_den),
        rgb_w,
        rgb_h,
        int(n_rgb_frames),
        n_chunks,
        lat_h,
        lat_w,
        len(prompt_bytes),
        len(meta_bytes),
    )
    scales_bytes = means.astype("<f4").tobytes() + ch_w.astype("<f4").tobytes() + klt_u.astype("<f4").tobytes()
    lengths_bytes = struct.pack(f">{n_chunks}I", *(len(b) for b in chunk_blobs))
    return b"".join([header_bytes, prompt_bytes, meta_bytes, scales_bytes, lengths_bytes, *chunk_blobs])


def _pack_nmr2_live_init(
    *,
    quality: int,
    channels: int,
    flags: int,
    fps_num: int,
    fps_den: int,
    rgb_w: int,
    rgb_h: int,
    lat_h: int,
    lat_w: int,
    means: np.ndarray,
    scales: np.ndarray,
    klt_u: np.ndarray,
) -> bytes:
    """Serialize the 16-byte NMR2 live-init header plus `<f4` transform tables."""
    hdr = _LIVE_INIT_STRUCT.pack(
        NMR_VERSION_V2,
        quality,
        channels,
        flags & 0xFF,
        fps_num,
        fps_den,
        rgb_w,
        rgb_h,
        lat_h,
        lat_w,
    )
    return (
        hdr
        + np.asarray(means, dtype="<f4").tobytes()
        + np.asarray(scales, dtype="<f4").tobytes()
        + np.asarray(klt_u, dtype="<f4").tobytes()
    )


def _unpack_fixed_header(fixed_buf: bytes | memoryview) -> tuple[int, int, int, int, int, int, int, int, int, int, int, int, int, int]:
    """Unpack and validate the 30-byte fixed NMR1/NMR2 header."""
    (
        magic,
        version,
        quality,
        flags,
        channels,
        fps_num,
        fps_den,
        rgb_w,
        rgb_h,
        n_rgb_frames,
        n_chunks,
        lat_h,
        lat_w,
        prompt_len,
        meta_len,
    ) = _HEADER_STRUCT.unpack_from(fixed_buf, 0)
    if not ((magic == NMR_MAGIC and version == NMR_VERSION) or (magic == NMR_MAGIC_V2 and version == NMR_VERSION_V2)):
        raise ValueError(f"Invalid NMR stream: magic={magic!r}, version={version}")
    if quality not in QUALITY_TIERS:
        raise ValueError(f"Invalid quality tier: {quality}")
    return (
        version,
        quality,
        flags,
        channels,
        fps_num,
        fps_den,
        rgb_w,
        rgb_h,
        n_rgb_frames,
        n_chunks,
        lat_h,
        lat_w,
        prompt_len,
        meta_len,
    )


def _var_header_nbytes(fixed: tuple[int, ...]) -> int:
    """Compute variable-length header byte count (prompt, metadata, scales, optional KLT, chunk index)."""
    version = fixed[0]
    channels = fixed[3]
    n_chunks = fixed[9]
    prompt_len = fixed[12]
    meta_len = fixed[13]
    scale_nbytes = channels * 4
    klt_nbytes = (channels * channels * 4) if version == NMR_VERSION_V2 else 0
    idx_nbytes = n_chunks * 4
    return prompt_len + meta_len + 2 * scale_nbytes + klt_nbytes + idx_nbytes


def _build_nmrl_header(
    fixed: tuple[int, ...],
    var_buf: bytes | memoryview,
    total_bytes: int,
) -> NmrlHeader:
    """Parse variable-length header body and validate chunk offsets against `total_bytes`."""
    (
        version,
        quality,
        flags,
        channels,
        fps_num,
        fps_den,
        rgb_w,
        rgb_h,
        n_rgb_frames,
        n_chunks,
        lat_h,
        lat_w,
        prompt_len,
        meta_len,
    ) = fixed

    pos = 0
    prompt = bytes(var_buf[pos : pos + prompt_len]).decode("utf-8")
    pos += prompt_len
    meta_raw = bytes(var_buf[pos : pos + meta_len]).decode("utf-8")
    metadata = json.loads(meta_raw) if meta_raw else {}
    pos += meta_len

    scale_nbytes = channels * 4
    means = np.frombuffer(var_buf[pos : pos + scale_nbytes], dtype="<f4").copy()
    pos += scale_nbytes
    scales = np.frombuffer(var_buf[pos : pos + scale_nbytes], dtype="<f4").copy()
    pos += scale_nbytes
    klt_u: np.ndarray | None = None
    if version == NMR_VERSION_V2:
        klt_nbytes = channels * channels * 4
        klt_u = np.frombuffer(var_buf[pos : pos + klt_nbytes], dtype="<f4").reshape(channels, channels).copy()
        pos += klt_nbytes

    idx_nbytes = n_chunks * 4
    chunk_lengths = list(struct.unpack_from(f">{n_chunks}I", var_buf, pos))
    pos += idx_nbytes

    payload_offset = _HEADER_STRUCT.size + pos
    chunk_offsets: list[int] = []
    cur = payload_offset
    for ln in chunk_lengths:
        chunk_offsets.append(cur)
        cur += ln
    if cur != total_bytes:
        raise ValueError(f"NMR1 byte mismatch: header+chunks={cur} != len(data)={total_bytes}")

    return NmrlHeader(
        version=version,
        quality=quality,
        flags=flags,
        channels=channels,
        fps_num=fps_num,
        fps_den=fps_den,
        rgb_width=rgb_w,
        rgb_height=rgb_h,
        n_rgb_frames=n_rgb_frames,
        n_chunks=n_chunks,
        lat_h=lat_h,
        lat_w=lat_w,
        prompt=prompt,
        metadata=metadata,
        means=means,
        scales=scales,
        klt_u=klt_u,
        chunk_lengths=chunk_lengths,
        chunk_offsets=chunk_offsets,
        payload_offset=payload_offset,
        total_bytes=total_bytes,
    )


def unpack_nmrl_header(data: bytes) -> NmrlHeader:
    """Parse NMR1/NMR2 header, normalization stats, and O(1) chunk seek table."""
    total_bytes = len(data)
    if total_bytes < _HEADER_STRUCT.size:
        raise ValueError("Data shorter than NMR1 header")
    fixed = _unpack_fixed_header(data)
    var_nbytes = _var_header_nbytes(fixed)
    payload_offset = _HEADER_STRUCT.size + var_nbytes
    if payload_offset > total_bytes:
        raise ValueError(f"NMR header truncated: need {payload_offset} bytes, have {total_bytes}")
    var_buf = memoryview(data)[_HEADER_STRUCT.size : payload_offset]
    return _build_nmrl_header(fixed, var_buf, total_bytes)


def _read_nmrl_header_from_stream(f: BinaryIO) -> NmrlHeader:
    """Parse NMR1/NMR2 header from an open binary file without reading chunk payloads."""
    total_bytes = int(os.fstat(f.fileno()).st_size)
    if total_bytes < _HEADER_STRUCT.size:
        raise ValueError("Data shorter than NMR1 header")
    fixed_buf = f.read(_HEADER_STRUCT.size)
    if len(fixed_buf) < _HEADER_STRUCT.size:
        raise ValueError("Data shorter than NMR1 header")
    fixed = _unpack_fixed_header(fixed_buf)
    var_nbytes = _var_header_nbytes(fixed)
    payload_offset = _HEADER_STRUCT.size + var_nbytes
    if payload_offset > total_bytes:
        raise ValueError(f"NMR header truncated: need {payload_offset} bytes, have {total_bytes}")
    var_buf = f.read(var_nbytes)
    if len(var_buf) != var_nbytes:
        raise ValueError(f"NMR header truncated: expected {var_nbytes} bytes, got {len(var_buf)}")
    return _build_nmrl_header(fixed, var_buf, total_bytes)


def read_nmrl_header_from_file(path: Path | str) -> NmrlHeader:
    """Parse NMR1/NMR2 header directly from disk without reading chunk payloads."""
    with Path(path).open("rb") as f:
        return _read_nmrl_header_from_stream(f)


def audit_nmrl(data: bytes) -> dict[str, int]:
    """Reconcile 100% of wire bytes inside an NMR1/NMR2 payload."""
    hdr = unpack_nmrl_header(data)
    prompt_len = len(hdr.prompt.encode("utf-8"))
    meta_len = len(json.dumps(hdr.metadata, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    audit = hdr.audit_layout(prompt_len, meta_len, data=data)
    if sum(audit.values()) != len(data):
        # Compute exact meta bytes from payload_offset when metadata JSON whitespace varies
        klt_b = hdr.channels * hdr.channels * 4 if hdr.version == NMR_VERSION_V2 else 0
        exact_meta = hdr.payload_offset - _HEADER_STRUCT.size - hdr.channels * 8 - klt_b - hdr.n_chunks * 4
        audit["metadata"] = exact_meta
    assert sum(audit.values()) == len(data), f"{sum(audit.values())} != {len(data)}"
    return audit


def audit_nmrl_tiers(data: bytes) -> dict[str, int]:
    """Reconcile 100% of wire bytes in an NMR2 container broken down by Progressive KLT tier."""
    base = audit_nmrl(data)
    hdr = unpack_nmrl_header(data)
    mv = memoryview(data)
    motion_and_headers = 0
    tier0_base = 0
    tier1_mid = 0
    tier2_detail = 0
    for off, ln in zip(hdr.chunk_offsets, hdr.chunk_lengths):
        chunk = mv[off : off + ln]
        rans_off = _chunk_rans_offset(chunk, hdr.channels) if hdr.version == NMR_VERSION_V2 else None
        if rans_off is None:
            tier0_base += ln
            continue
        rans_buf = chunk[rans_off:]
        if rans_buf and rans_buf[0] == _NMR2_RANS_V3_PROG_TAG:
            parsed = _parse_v3_progressive_header(rans_buf)
            if parsed is None:
                raise ValueError("Invalid progressive KLT rANS header during tier audit")
            hdr_len, (l0, l1, l2), present = parsed
            motion_and_headers += rans_off + hdr_len
            tier0_base += l0
            if present >= 1:
                tier1_mid += l1
            if present >= 2:
                tier2_detail += l2
        else:
            motion_and_headers += rans_off
            tier0_base += ln - rans_off
    result = {
        "header": base["header"],
        "metadata": base["metadata"],
        "scales": base["scales"],
        "chunk_index": base["chunk_index"],
        "motion_and_headers": motion_and_headers,
        "tier0_base": tier0_base,
        "tier1_mid": tier1_mid,
        "tier2_detail": tier2_detail,
    }
    assert sum(result.values()) == len(data), f"{sum(result.values())} != {len(data)}"
    return result
