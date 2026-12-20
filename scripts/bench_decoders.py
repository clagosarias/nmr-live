"""Benchmark native MLX causal latent decoders on Apple Silicon."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from nmr_live.codec import unpack_nmrl
from nmr_live.decoders_mlx import DECODER_BACKENDS, create_mlx_decoder
from nmr_live.paths import DEFAULT_DEMOS_DIR


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark Apple Silicon MLX latent decoders.")
    ap.add_argument("nmrl", type=Path, nargs="?", default=DEFAULT_DEMOS_DIR / "bioluminescent_waves.nmrl")
    ap.add_argument("--with-pro", action="store_true", help="Include the optional LightVAE-Pro decoder")
    args = ap.parse_args()

    latents, hdr, _ = unpack_nmrl(args.nmrl.read_bytes())
    rows = []
    for name in DECODER_BACKENDS:
        if name == "lightvae_pro" and not args.with_pro:
            continue
        gc.collect()
        mx.clear_cache()
        dec = create_mlx_decoder(name, dtype="float16")
        for i in range(min(2, latents.shape[2])):
            dec.decode_chunk(latents[0, :, i])
        dec.reset_state()
        mx.reset_peak_memory()

        t0 = time.perf_counter()
        ttff_ms = None
        chunks = []
        for t in range(latents.shape[2]):
            rgb = dec.decode_chunk(latents[0, :, t])
            if ttff_ms is None and rgb.shape[0] > 0:
                ttff_ms = (time.perf_counter() - t0) * 1000.0
            if rgb.shape[0] > 0:
                chunks.append(rgb)
        out = np.concatenate(chunks, axis=0)[: hdr.n_rgb_frames]
        elapsed = time.perf_counter() - t0
        rows.append(
            {
                "decoder": name,
                "frames": int(out.shape[0]),
                "size": f"{hdr.rgb_width}x{hdr.rgb_height}",
                "decode_s": round(elapsed, 3),
                "fps": round(out.shape[0] / max(elapsed, 1e-6), 2),
                "ms_per_frame": round(elapsed * 1000.0 / max(1, out.shape[0]), 2),
                "ttff_ms": round(float(ttff_ms or elapsed * 1000.0), 1),
                "peak_mem_gb": round(float(mx.get_peak_memory()) / 1e9, 3),
            }
        )
    print(json.dumps({"stream": args.nmrl.name, "decoders": rows}, indent=2))


if __name__ == "__main__":
    main()
