"""NMR Live: Generate once, stream the latents, render on device — open latent wire codec & universal edge/browser SDK.

Core codec and live streaming symbols (`pack_nmrl`, `unpack_nmrl`, `Nmr2LivePacker`,
`Nmr2LiveUnpacker`, `truncate_nmrl_tier`, `audit_nmrl`, `audit_nmrl_tiers`) require
only `numpy` and a C99 compiler. Optional MLX/OpenCV/PyTorch runtime helpers are
resolved lazily on attribute access so cloud GPU hosts and slim servers avoid heavy
client dependencies.
"""

from __future__ import annotations

from typing import Any

from nmr_live.codec import (
    NMR2_FLAG_CHANNEL_SKIP,
    NMR2_FLAG_PROGRESSIVE_KLT,
    QUALITY_TIERS_V2,
    ChunkMotionField,
    NmrlHeader,
    Nmr2LivePacker,
    Nmr2LiveUnpacker,
    audit_nmrl,
    audit_nmrl_tiers,
    iter_nmrl_chunks,
    iter_nmrl_chunks_with_motion,
    pack_nmrl,
    progressive_tier_bounds,
    truncate_chunk_tier,
    truncate_nmrl_tier,
    unpack_nmrl,
    unpack_nmrl_header,
    unpack_nmrl_with_motion,
)

_LAZY_DECODER_ATTRS = frozenset({"DECODER_BACKENDS", "DEFAULT_DECODER", "create_mlx_decoder"})
_LAZY_REMOTE_ATTRS = frozenset({"NmrRemoteStreamer", "RemoteBridgeServer", "SteerEvent", "to_numpy_latents"})
_LAZY_RUNTIME_ATTRS = frozenset(
    {
        "apply_latent_grade",
        "decode_nmrl",
        "encode_video_to_nmrl",
        "generate_to_nmrl",
        "interpolate_latents",
        "interpolate_latents_2x",
        "iter_decoded_rgb_chunks",
        "mc_slerp_latent_pair",
        "morph_nmrl_streams",
        "sanity_check",
        "slerp_latent_pair",
    }
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_DECODER_ATTRS:
        from nmr_live import decoders_mlx

        val = getattr(decoders_mlx, name)
        globals()[name] = val
        return val
    if name in _LAZY_REMOTE_ATTRS:
        from nmr_live import remote_bridge

        val = getattr(remote_bridge, name)
        globals()[name] = val
        return val
    if name in _LAZY_RUNTIME_ATTRS:
        from nmr_live import runtime

        val = getattr(runtime, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "ChunkMotionField",
    "DECODER_BACKENDS",
    "DEFAULT_DECODER",
    "NMR2_FLAG_CHANNEL_SKIP",
    "NMR2_FLAG_PROGRESSIVE_KLT",
    "QUALITY_TIERS_V2",
    "Nmr2LivePacker",
    "Nmr2LiveUnpacker",
    "NmrRemoteStreamer",
    "NmrlHeader",
    "RemoteBridgeServer",
    "SteerEvent",
    "apply_latent_grade",
    "audit_nmrl",
    "audit_nmrl_tiers",
    "create_mlx_decoder",
    "decode_nmrl",
    "encode_video_to_nmrl",
    "generate_to_nmrl",
    "interpolate_latents",
    "interpolate_latents_2x",
    "iter_decoded_rgb_chunks",
    "iter_nmrl_chunks",
    "iter_nmrl_chunks_with_motion",
    "mc_slerp_latent_pair",
    "morph_nmrl_streams",
    "pack_nmrl",
    "progressive_tier_bounds",
    "sanity_check",
    "slerp_latent_pair",
    "truncate_chunk_tier",
    "truncate_nmrl_tier",
    "unpack_nmrl",
    "unpack_nmrl_header",
    "unpack_nmrl_with_motion",
]
