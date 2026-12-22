"""Unified CLI for NMR Live: setup, live causal streaming, cloud remote bridge, morphing, codec, and studio player.

Heavy MLX / OpenCV / PyTorch submodules are imported lazily inside each subcommand
so slim core installs (`pip install nmr-live`, requiring only `numpy` + C99) can run
`nmr-live --help` and `nmr-live serve-remote` without client/decoder dependencies.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from nmr_live.paths import DEFAULT_DEMOS_DIR

_ENCODER_BACKENDS = ("taehv", "lighttae", "lightvae")
_DECODER_BACKENDS = (*_ENCODER_BACKENDS, "lightvae_pro")
_DEFAULT_DECODER = "lighttae"
_ENHANCER_MODES = ("off", "fast", "neural")
_DEFAULT_ENHANCER = "off"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nmr-live",
        description="NMR Live: Open latent wire codec, cloud bridge, and edge/browser neural playback.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    su = sub.add_parser("setup", help="Download and quantize MLX weights (Self-Forcing INT8, 4-bit UMT5, LightTAE v2)")
    su.add_argument("--playback-only", action="store_true", help="Set up playback models without generation weights")
    su.add_argument("--with-pro", action="store_true", help="Prefetch the optional 179 MB LightVAE-Pro decoder")

    p = sub.add_parser("play", help="Launch the studio web player UI")
    p.add_argument("target", type=Path, nargs="?", default=DEFAULT_DEMOS_DIR)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--moq-port", type=int, default=None, help="Optional UDP port for WebTransport/MoQ live transport")
    p.add_argument("--decoder", default=_DEFAULT_DECODER, choices=_DECODER_BACKENDS)

    sr = sub.add_parser(
        "serve-remote",
        help="Serve a zero-VAE NMR2.5 progressive latent stream over HTTP + optional WebTransport/MoQ",
    )
    sr.add_argument("--host", default="0.0.0.0")
    sr.add_argument("--port", type=int, default=8766)
    sr.add_argument("--moq-port", type=int, default=None, help="Optional UDP port for WebTransport/MoQ (needs aioquic)")
    sr.add_argument(
        "--source",
        default="synthetic",
        help="Latent source: 'synthetic', 'replay', or 'pkg.module:callable' factory",
    )
    sr.add_argument("--clip", type=Path, default=None, help="Input .nmrl clip when --source=replay")
    sr.add_argument("--width", type=int, default=512)
    sr.add_argument("--height", type=int, default=288)
    sr.add_argument("--fps", type=int, default=16)
    sr.add_argument("--quality", type=int, default=3, choices=[1, 2, 3, 4, 5])
    sr.add_argument("--progressive", action=argparse.BooleanOptionalAction, default=True)
    sr.add_argument("--max-blocks", type=int, default=32)
    sr.add_argument("--loop", action="store_true", help="Loop replay clips indefinitely")
    sr.add_argument("--prompt", default="generative latent stream")
    sr.add_argument("--save-nmrl", type=Path, default=None, help="Optional path to save finalized .nmrl clip on stop")

    st = sub.add_parser("stream", help="Causal Self-Forcing INT8 stream with mid-stream prompt steering")
    st.add_argument("prompt", help="Initial prompt")
    st.add_argument("--out", type=Path, default=DEFAULT_DEMOS_DIR / "live_steered.nmrl")
    st.add_argument("--steer", action="append", default=[], help="Schedule mid-stream steer as BLOCK:PROMPT")
    st.add_argument("--blocks", type=int, default=6)
    st.add_argument("--width", type=int, default=512)
    st.add_argument("--height", type=int, default=288)
    st.add_argument("--quality", type=int, default=3, choices=[1, 2, 3, 4, 5])
    st.add_argument("--fps", type=int, default=16)
    st.add_argument("--seed", type=int, default=42)
    st.add_argument("--precision", default="auto", choices=["auto", "int8", "int4"])
    st.add_argument("--steps", type=int, default=3, choices=[1, 2, 3, 4])
    st.add_argument("--no-skip-kv-pass", action="store_true", help="Run extra clean t=0 KV commit pass after denoising")
    st.add_argument(
        "--sparse-attn",
        nargs="?",
        const="radial",
        default="none",
        choices=["none", "window", "radial"],
        help="Training-free causal sparse self-attention preserving Block 0 frame sinks (default: none; bare flag uses radial)",
    )
    st.add_argument("--compile", action="store_true", help="Enable experimental per-layer MLX graph compilation")
    st.add_argument(
        "--steer-blocks",
        type=int,
        default=2,
        choices=[1, 2, 3, 4],
        help="Progressive cross-attention blend blocks per steer (1=snap, 2=smooth, 3=cinematic)",
    )
    st.add_argument("--recache-frames", type=int, default=None)
    st.add_argument(
        "--recache-sigma",
        type=float,
        default=None,
        help="Optional recache noise sigma (default: 0.08 for smooth steer, 0.0 for snap)",
    )
    st.add_argument("--decoder", default=_DEFAULT_DECODER, choices=_DECODER_BACKENDS)
    st.add_argument("--enhance", default=_DEFAULT_ENHANCER, choices=_ENHANCER_MODES)
    st.add_argument("--save-mp4", type=Path, default=None)

    mp = sub.add_parser("morph", help="Morph two or more .nmrl streams in latent space via SLERP")
    mp.add_argument("inputs", nargs="+", type=Path)
    mp.add_argument("--out", type=Path, default=DEFAULT_DEMOS_DIR / "morphed.nmrl")
    mp.add_argument("--transition-chunks", type=int, default=3)
    mp.add_argument("--quality", type=int, default=None, choices=[1, 2, 3, 4, 5])
    mp.add_argument("--fps", type=int, default=None)
    mp.add_argument("--decoder", default=_DEFAULT_DECODER, choices=_DECODER_BACKENDS)
    mp.add_argument("--enhance", default=_DEFAULT_ENHANCER, choices=_ENHANCER_MODES)
    mp.add_argument("--save-mp4", type=Path, default=None)

    g = sub.add_parser("generate", help="Batch prompt -> FastMetal-1.3B MLX latents -> .nmrl stream")
    g.add_argument("prompt")
    g.add_argument("--out", type=Path, default=DEFAULT_DEMOS_DIR / "generated.nmrl")
    g.add_argument("--quality", type=int, default=3, choices=[1, 2, 3, 4, 5])
    g.add_argument("--width", type=int, default=832)
    g.add_argument("--height", type=int, default=448)
    g.add_argument("--frames", type=int, default=33)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--steps", type=int, default=3)
    g.add_argument("--backend", default="local_mlx", choices=["local_mlx", "replicate"])

    e = sub.add_parser("encode", help="Encode an existing video file into .nmrl")
    e.add_argument("video", type=Path)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--quality", type=int, default=3, choices=[1, 2, 3, 4, 5])
    e.add_argument("--max-frames", type=int, default=None)
    e.add_argument("--fps", type=int, default=None)
    e.add_argument("--prompt", default="")
    e.add_argument("--encoder", default="lighttae", choices=_ENCODER_BACKENDS)

    d = sub.add_parser("decode", help="Decode .nmrl via native MLX runtime to MP4")
    d.add_argument("nmrl", type=Path)
    d.add_argument("out_mp4", type=Path)
    d.add_argument("--decoder", default=_DEFAULT_DECODER, choices=_DECODER_BACKENDS)
    d.add_argument("--enhance", default=_DEFAULT_ENHANCER, choices=_ENHANCER_MODES)
    d.add_argument("--slowmo-2x", action="store_true")
    d.add_argument("--slowmo-4x", action="store_true")
    d.add_argument("--interp-mode", default="mc-slerp", choices=["mc-slerp", "slerp", "lerp"])
    d.add_argument("--contrast", type=float, default=1.0)
    d.add_argument("--warmth", type=float, default=0.0)

    c = sub.add_parser("check", help="Audit .nmrl wire bytes, bitrate, and live Apple Silicon decode speed")
    c.add_argument("nmrl", type=Path)
    c.add_argument("--decoder", default=_DEFAULT_DECODER, choices=_DECODER_BACKENDS)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "setup":
        from nmr_live.setup_models import run_setup

        run_setup(playback_only=args.playback_only, with_pro=args.with_pro)
    elif args.cmd == "play":
        from nmr_live.player import serve_player

        print(f"Serving NMR Live Studio at http://{args.host}:{args.port} (decoder={args.decoder})", flush=True)
        serve_player(
            args.target,
            host=args.host,
            port=args.port,
            default_decoder=args.decoder,
            moq_port=args.moq_port,
        )
    elif args.cmd == "serve-remote":
        from nmr_live.remote_bridge import serve_remote

        serve_remote(
            host=args.host,
            port=args.port,
            moq_port=args.moq_port,
            source=args.source,
            clip=args.clip,
            width=args.width,
            height=args.height,
            fps=args.fps,
            quality=args.quality,
            progressive=args.progressive,
            max_blocks=args.max_blocks,
            loop=args.loop,
            prompt=args.prompt,
            save_nmrl=args.save_nmrl,
        )
    elif args.cmd == "stream":
        from nmr_live.causal_wan_mlx import stream_generate_to_nmrl
        from nmr_live.runtime import sanity_check

        steer_map: dict[int, str] = {}
        for item in args.steer:
            blk_s, _, pr = item.partition(":")
            if not pr:
                raise SystemExit(f"Invalid --steer '{item}': expected BLOCK:PROMPT")
            steer_map[int(blk_s)] = pr
        _, _, summary = stream_generate_to_nmrl(
            prompt=args.prompt,
            num_blocks=args.blocks,
            steers=steer_map,
            width=args.width,
            height=args.height,
            quality=args.quality,
            fps=args.fps,
            seed=args.seed,
            precision=args.precision,
            compile_model=args.compile,
            num_steps=args.steps,
            skip_clean_kv_pass=not args.no_skip_kv_pass,
            sparse_attn=args.sparse_attn,
            steer_transition_blocks=args.steer_blocks,
            recache_frames=args.recache_frames,
            recache_noise_sigma=args.recache_sigma,
            out_nmrl=args.out,
            decoder_name=None,
            progress_cb=lambda ev: print(
                f"[block {ev['block_idx'] + 1}/{args.blocks}] {ev['block_total_s']}s "
                f"| wire={ev['wire_bytes']}B | frames={ev['total_rgb_frames']}"
                + (
                    f" | morph={ev['steer_progress']} ({int(round(ev['steer_alpha'] * 100))}%)"
                    if ev.get("steer_progress")
                    else ""
                )
                + f" | prompt={ev['prompt'][:42]}",
                flush=True,
            ),
        )
        chk = sanity_check(args.out, decoder_name=args.decoder, out_mp4=args.save_mp4, enhance=args.enhance)
        print(json.dumps({**summary, **chk}, indent=2))
    elif args.cmd == "morph":
        from nmr_live.runtime import decode_nmrl, morph_nmrl_streams, sanity_check

        _, _, info = morph_nmrl_streams(
            args.inputs,
            out_path=args.out,
            transition_chunks=args.transition_chunks,
            quality=args.quality,
            fps=args.fps,
        )
        if args.save_mp4 is not None:
            decode_nmrl(args.out, out_mp4=args.save_mp4, decoder_name=args.decoder, enhance=args.enhance)
        chk = sanity_check(args.out, decoder_name=args.decoder)
        print(json.dumps({**info, **chk}, indent=2))
    elif args.cmd == "generate":
        from nmr_live.runtime import generate_to_nmrl, sanity_check

        res = generate_to_nmrl(
            args.prompt,
            args.out,
            quality=args.quality,
            height=args.height,
            width=args.width,
            num_frames=args.frames,
            seed=args.seed,
            steps=args.steps,
            backend=args.backend,
            progress_cb=lambda stage, msg: print(f"[{stage}] {msg}", flush=True),
        )
        chk = sanity_check(args.out)
        print(json.dumps({**res, **chk}, indent=2))
    elif args.cmd == "encode":
        from nmr_live.runtime import encode_video_to_nmrl, sanity_check

        res = encode_video_to_nmrl(
            args.video,
            args.out,
            quality=args.quality,
            max_frames=args.max_frames,
            fps_override=args.fps,
            prompt=args.prompt,
            encoder_backend=args.encoder,
        )
        chk = sanity_check(args.out)
        print(json.dumps({**res, **chk}, indent=2))
    elif args.cmd == "decode":
        from nmr_live.runtime import decode_nmrl

        slowmo_factor = 4 if args.slowmo_4x else (2 if args.slowmo_2x else 1)
        _, hdr, m = decode_nmrl(
            args.nmrl,
            out_mp4=args.out_mp4,
            decoder_name=args.decoder,
            slowmo_2x=(slowmo_factor == 2),
            slowmo_factor=slowmo_factor,
            interp_mode=args.interp_mode,
            contrast=args.contrast,
            warmth=args.warmth,
            enhance=args.enhance,
        )
        print(json.dumps({"out": str(args.out_mp4), "prompt": hdr.prompt, **m}, indent=2))
    elif args.cmd == "check":
        from nmr_live.runtime import sanity_check

        print(json.dumps(sanity_check(args.nmrl, decoder_name=args.decoder), indent=2))


if __name__ == "__main__":
    main()
