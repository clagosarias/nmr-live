"""One-command Apple Silicon MLX model setup for NMR Live."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory

from nmr_live.decoders_mlx import (
    LIGHTTAEW2_1_V2_SHA256,
    LIGHTVAEW2_1_SHA256,
    TAEW2_1_SHA256,
    _ensure_hf_weight,
    _verify_sha256,
    ensure_lightvae_pro_file,
)
from nmr_live.enhancer_mlx import ensure_enhancer_weights
from nmr_live.paths import FASTMETAL_MODEL_DIR, LIGHTVAE_CACHE_DIR, SELF_FORCING_DIR, TAEV_CACHE_DIR, UMT5_MLX_DIR

_DOWNLOAD_TIMEOUT_S = 60


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _download_file(url: str, dest: Path, *, timeout: float = _DOWNLOAD_TIMEOUT_S) -> None:
    with urllib.request.urlopen(url, timeout=timeout) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out)


def _strip_prefix(key: str) -> str:
    for pfx in ("module.", "generator.", "model."):
        while key.startswith(pfx):
            key = key[len(pfx) :]
    return key


def setup_selfforcing_int8() -> Path:
    """Download Self-Forcing Wan 2.1 1.3B DMD checkpoint and quantize to MLX INT8 (~1.59 GB)."""
    import mlx.core as mx
    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download

    out_safetensors = SELF_FORCING_DIR / "mlx_causal_dit_int8.safetensors"
    out_config = SELF_FORCING_DIR / "config.json"
    SELF_FORCING_DIR.mkdir(parents=True, exist_ok=True)
    if out_safetensors.is_file() and out_config.is_file():
        print(f"[ok] Self-Forcing INT8 already present: {out_safetensors} ({out_safetensors.stat().st_size / 1e9:.2f} GB)")
        return out_safetensors

    print("Downloading gdhe17/Self-Forcing checkpoints/self_forcing_dmd.pt (Apache-2.0)...")
    pt_path = Path(
        hf_hub_download(
            repo_id="gdhe17/Self-Forcing",
            filename="checkpoints/self_forcing_dmd.pt",
            local_dir=str(SELF_FORCING_DIR),
        )
    )
    raw = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    if "generator_ema" in raw and isinstance(raw["generator_ema"], dict) and len(raw["generator_ema"]) > 10:
        sd, source_key = raw["generator_ema"], "generator_ema"
    elif "generator" in raw and isinstance(raw["generator"], dict) and len(raw["generator"]) > 10:
        sd, source_key = raw["generator"], "generator"
    elif "state_dict" in raw and isinstance(raw["state_dict"], dict):
        sd, source_key = raw["state_dict"], "state_dict"
    else:
        sd, source_key = raw, "root"
    del raw

    out_tensors: dict[str, mx.array] = {}
    quantized_names: list[str] = []
    for raw_k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        k = _strip_prefix(raw_k)
        if k == "patch_embedding.weight" and v.ndim == 5:
            arr_np = v.detach().float().cpu().numpy().reshape(v.shape[0], -1)
            out_tensors[k] = mx.array(np.ascontiguousarray(arr_np)).astype(mx.float16)
            continue
        arr_mx = mx.array(np.ascontiguousarray(v.detach().float().cpu().numpy()))
        if (
            k.startswith("blocks.")
            and k.endswith(".weight")
            and arr_mx.ndim == 2
            and arr_mx.shape[0] % 64 == 0
            and arr_mx.shape[1] % 64 == 0
        ):
            qw, scales, biases = mx.quantize(arr_mx.astype(mx.float16), group_size=64, bits=8, mode="affine")
            mx.eval(qw, scales, biases)
            out_tensors[k] = qw
            out_tensors[f"{k}.scales"] = scales
            out_tensors[f"{k}.biases"] = biases
            quantized_names.append(k)
        else:
            keep_f32 = (
                "modulation" in k
                or "norm" in k
                or "time_embedding" in k
                or "time_projection" in k
                or "text_embedding" in k
                or "head." in k
                or k.endswith(".bias")
            )
            out_tensors[k] = arr_mx.astype(mx.float32 if keep_f32 else mx.float16)
            mx.eval(out_tensors[k])
    del sd

    tmp_out = SELF_FORCING_DIR / ".tmp_mlx_causal_dit_int8.safetensors"
    mx.save_safetensors(str(tmp_out), out_tensors)
    tmp_out.replace(out_safetensors)
    sha = _sha256_file(out_safetensors)
    cfg = {
        "source_repo": "gdhe17/Self-Forcing",
        "source_file": "checkpoints/self_forcing_dmd.pt",
        "source_key": source_key,
        "dim": 1536,
        "ffn_dim": 8960,
        "freq_dim": 256,
        "in_dim": 16,
        "out_dim": 16,
        "num_heads": 12,
        "head_dim": 128,
        "num_layers": 30,
        "text_dim": 4096,
        "text_len": 512,
        "patch_size": [1, 2, 2],
        "eps": 1e-6,
        "num_frame_per_block": 3,
        "timestep_shift": 5.0,
        "denoising_step_list": [1000, 750, 500, 250],
        "quantization": {"mode": "affine", "bits": 8, "group_size": 64},
        "quantized_keys": quantized_names,
        "safetensors_bytes": out_safetensors.stat().st_size,
        "safetensors_sha256": sha,
    }
    out_config.write_text(json.dumps(cfg, indent=2) + "\n")
    if pt_path.is_symlink():
        real_blob = pt_path.resolve()
        pt_path.unlink(missing_ok=True)
        real_blob.unlink(missing_ok=True)
    else:
        pt_path.unlink(missing_ok=True)
    print(f"[ok] Self-Forcing MLX INT8 ready: {out_safetensors} ({out_safetensors.stat().st_size / 1e9:.2f} GB)")
    return out_safetensors


def setup_selfforcing_int4_from_int8() -> Path:
    """Re-quantize local Self-Forcing MLX INT8 block weights to INT4 (`bits=4, group_size=64`) in seconds."""
    import mlx.core as mx

    out_4 = SELF_FORCING_DIR / "mlx_causal_dit_int4.safetensors"
    cfg_4 = SELF_FORCING_DIR / "config_int4.json"
    if out_4.is_file() and cfg_4.is_file():
        print(f"[ok] Self-Forcing INT4 already present: {out_4} ({out_4.stat().st_size / 1e9:.2f} GB)")
        return out_4

    in_8 = SELF_FORCING_DIR / "mlx_causal_dit_int8.safetensors"
    cfg_8_path = SELF_FORCING_DIR / "config.json"
    if not in_8.is_file():
        in_8 = setup_selfforcing_int8()
    cfg = json.loads(cfg_8_path.read_text()) if cfg_8_path.is_file() else {}
    src = mx.load(str(in_8))
    assert isinstance(src, dict)

    out_tensors: dict[str, mx.array] = {}
    q4_keys: list[str] = []
    for k, v in src.items():
        if k.endswith(".scales") or k.endswith(".biases"):
            continue
        s_k, b_k = f"{k}.scales", f"{k}.biases"
        if s_k in src:
            w_f16 = mx.dequantize(v, src[s_k], src[b_k], group_size=64, bits=8, mode="affine").astype(mx.float16)
            qw, sc, bi = mx.quantize(w_f16, group_size=64, bits=4, mode="affine")
            mx.eval(qw, sc, bi)
            out_tensors[k] = qw
            out_tensors[s_k] = sc
            out_tensors[b_k] = bi
            q4_keys.append(k)
        else:
            out_tensors[k] = v
    del src
    gc.collect()
    mx.clear_cache()

    tmp_out = SELF_FORCING_DIR / ".tmp_mlx_causal_dit_int4.safetensors"
    mx.save_safetensors(str(tmp_out), out_tensors)
    tmp_out.replace(out_4)
    sha = _sha256_file(out_4)
    cfg["quantization"] = {"mode": "affine", "bits": 4, "group_size": 64}
    cfg["quantized_keys"] = sorted(q4_keys)
    cfg["safetensors_bytes"] = out_4.stat().st_size
    cfg["safetensors_sha256"] = sha
    cfg_4.write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"[ok] Self-Forcing MLX INT4 ready: {out_4} ({out_4.stat().st_size / 1e9:.2f} GB)")
    return out_4


def setup_umt5_4bit() -> Path:
    """Ensure UMT5 tokenizer/shards exist and quantize UMT5-XXL to 4-bit MLX (~3.20 GB)."""
    import mlx.core as mx
    from huggingface_hub import snapshot_download

    out_safetensors = UMT5_MLX_DIR / "umt5_xxl_mlx_4bit.safetensors"
    out_config = UMT5_MLX_DIR / "config.json"
    UMT5_MLX_DIR.mkdir(parents=True, exist_ok=True)

    tok_dir = FASTMETAL_MODEL_DIR / "tokenizer"
    te_dir = FASTMETAL_MODEL_DIR / "text_encoder"
    if not tok_dir.is_dir():
        print("Downloading FastMetal-1.3B-QAD tokenizer...")
        snapshot_download("FastVideo/FastMetal-1.3B-QAD", local_dir=str(FASTMETAL_MODEL_DIR), allow_patterns=["tokenizer/*"])

    if out_safetensors.is_file() and out_config.is_file():
        print(f"[ok] UMT5 4-bit MLX already present: {out_safetensors} ({out_safetensors.stat().st_size / 1e9:.2f} GB)")
        return out_safetensors

    if not (te_dir / "model.safetensors.index.json").is_file():
        print("Downloading UMT5-XXL BF16 shards for one-time 4-bit quantization...")
        snapshot_download(
            "FastVideo/FastMetal-1.3B-QAD",
            local_dir=str(FASTMETAL_MODEL_DIR),
            allow_patterns=["text_encoder/*"],
        )

    idx = json.loads((te_dir / "model.safetensors.index.json").read_text())
    shard_names = sorted(set(idx["weight_map"].values()))
    out_tensors: dict[str, mx.array] = {}
    quantized_names: list[str] = []

    for s_idx, shard_name in enumerate(shard_names, start=1):
        print(f"  Quantizing UMT5 shard {s_idx}/{len(shard_names)}: {shard_name}...", flush=True)
        shard = mx.load(str(te_dir / shard_name))
        assert isinstance(shard, dict)
        for k, v in shard.items():
            if v.ndim == 2 and "relative_attention_bias" not in k and v.shape[1] % 64 == 0:
                qw, scales, biases = mx.quantize(v.astype(mx.bfloat16), group_size=64, bits=4, mode="affine")
                mx.eval(qw, scales, biases)
                out_tensors[k] = qw
                out_tensors[f"{k}.scales"] = scales
                out_tensors[f"{k}.biases"] = biases
                quantized_names.append(k)
            else:
                vf = v.astype(mx.float32)
                mx.eval(vf)
                out_tensors[k] = vf
        del shard
        gc.collect()
        mx.clear_cache()

    tmp_out = UMT5_MLX_DIR / ".tmp_umt5_xxl_mlx_4bit.safetensors"
    mx.save_safetensors(str(tmp_out), out_tensors)
    tmp_out.replace(out_safetensors)
    sha = _sha256_file(out_safetensors)
    cfg = json.loads((te_dir / "config.json").read_text())
    cfg["quantization"] = {"mode": "affine", "bits": 4, "group_size": 64, "dtype": "bfloat16"}
    cfg["quantized_keys"] = sorted(quantized_names)
    cfg["safetensors_bytes"] = out_safetensors.stat().st_size
    cfg["safetensors_sha256"] = sha
    out_config.write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"[ok] UMT5 4-bit MLX ready: {out_safetensors} ({out_safetensors.stat().st_size / 1e9:.2f} GB)")
    return out_safetensors


def setup_enhancer() -> Path:
    """Download/verify lightweight ~1.2 MB 2x Neural SR weights (`2xNomosUni_compact_multijpg`)."""
    out = ensure_enhancer_weights()
    print(f"[ok] Neural SR 2x ready: {out} ({out.stat().st_size / 1e6:.2f} MB)")
    return out


def setup_playback_decoders() -> None:
    """Populate an empty playback cache, verifying every artifact before use."""
    for filename, digest in (
        ("lighttaew2_1_v2.safetensors", LIGHTTAEW2_1_V2_SHA256),
        ("lightvaew2_1.safetensors", LIGHTVAEW2_1_SHA256),
    ):
        _ensure_hf_weight(
            LIGHTVAE_CACHE_DIR / filename,
            digest,
            repo="lightx2v/Autoencoders",
            revision="043793f3b3a2ea8db7d0ed8b5a0e8134436d529b",
            filename=filename,
        )
    print("[ok] LightTAE v2 + LightVAE 3D decoders ready.")
    revision = "9055eee0391548d1787938d040a161cbe396bf98"
    for filename, digest in (
        ("taehv.py", "99545f093b36c16297ad182ce18a5dce2ebc98bb611f5e8dfa2dce431ba39ce2"),
        ("taew2_1.pth", TAEW2_1_SHA256),
    ):
        path = TAEV_CACHE_DIR / filename
        if path.is_file():
            _verify_sha256(path, digest, filename)
            continue
        TAEV_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=TAEV_CACHE_DIR) as tmp:
            src = Path(tmp) / filename
            _download_file(f"https://raw.githubusercontent.com/madebyollin/taehv/{revision}/{filename}", src)
            _verify_sha256(src, digest, filename)
            src.replace(path)
    print("[ok] TAEHV fallback decoder ready.")


def run_setup(*, playback_only: bool = False, with_pro: bool = False) -> None:
    """Download/verify playback decoders and optionally causal generation weights."""
    setup_playback_decoders()
    if with_pro:
        ensure_lightvae_pro_file()
        print("[ok] LightVAE-Pro Wan 2.1 decoder ready.")
    setup_enhancer()
    if playback_only:
        return
    setup_umt5_4bit()
    setup_selfforcing_int8()
    setup_selfforcing_int4_from_int8()


def main() -> None:
    ap = argparse.ArgumentParser(description="Download and quantize Apple Silicon MLX weights for NMR Live.")
    ap.add_argument("--playback-only", action="store_true", help="Set up playback models without generation weights.")
    ap.add_argument("--with-pro", action="store_true", help="Prefetch the optional 179 MB LightVAE-Pro decoder")
    args = ap.parse_args()
    run_setup(playback_only=args.playback_only, with_pro=args.with_pro)


if __name__ == "__main__":
    main()
