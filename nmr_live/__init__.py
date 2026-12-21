"""NMR Live: Generate once, stream the latents, render on device — latent video streaming and programmable neural playback."""

from __future__ import annotations

from nmr_live.codec import (
    QUALITY_TIERS_V2,
    NmrlHeader,
    Nmr2LivePacker,
    Nmr2LiveUnpacker,
    audit_nmrl,
    iter_nmrl_chunks,
    pack_nmrl,
    unpack_nmrl,
    unpack_nmrl_header,
)
from nmr_live.decoders_mlx import DECODER_BACKENDS, DEFAULT_DECODER, create_mlx_decoder
from nmr_live.runtime import (
    apply_latent_grade,
    decode_nmrl,
    encode_video_to_nmrl,
    generate_to_nmrl,
    interpolate_latents_2x,
    iter_decoded_rgb_chunks,
    morph_nmrl_streams,
    sanity_check,
    slerp_latent_pair,
)

__all__ = [
    "DECODER_BACKENDS",
    "DEFAULT_DECODER",
    "QUALITY_TIERS_V2",
    "Nmr2LivePacker",
    "Nmr2LiveUnpacker",
    "NmrlHeader",
    "apply_latent_grade",
    "audit_nmrl",
    "create_mlx_decoder",
    "decode_nmrl",
    "encode_video_to_nmrl",
    "generate_to_nmrl",
    "interpolate_latents_2x",
    "iter_decoded_rgb_chunks",
    "iter_nmrl_chunks",
    "morph_nmrl_streams",
    "pack_nmrl",
    "sanity_check",
    "slerp_latent_pair",
    "unpack_nmrl",
    "unpack_nmrl_header",
]
