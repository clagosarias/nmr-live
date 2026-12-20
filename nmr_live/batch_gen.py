"""Local Apple Silicon MLX raw-latent video generator (FastMetal-1.3B-QAD) + Replicate fallback."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import types
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from nmr_live.paths import FASTMETAL_MODEL_DIR, FASTVIDEO_DIR, PKG_ROOT, PROMPT_CACHE_DIR

# Path imported from nmr_live.paths
# Path imported from nmr_live.paths
# Path imported from nmr_live.paths

_FV_READY = False


def _ensure_fastvideo_stubs() -> None:
    """Expose FastVideo's MLX runtime subpackages without executing fastvideo.__init__."""
    global _FV_READY
    if _FV_READY:
        return
    fv_root = (FASTVIDEO_DIR / "fastvideo").resolve()
    if not fv_root.is_dir():
        raise FileNotFoundError(
            f"FastVideo clone missing at {FASTVIDEO_DIR}. Run Step 1 setup first."
        )
    pkg_map = {
        "fastvideo": fv_root,
        "fastvideo.mlx_runtime": fv_root / "mlx_runtime",
        "fastvideo.models": fv_root / "models",
        "fastvideo.models.schedulers": fv_root / "models/schedulers",
    }
    for name, path in pkg_map.items():
        if name not in sys.modules:
            mod = types.ModuleType(name)
            mod.__path__ = [str(path)]
            sys.modules[name] = mod
    _FV_READY = True


def _compute_wan_rope_embeddings(
    config: dict[str, Any],
    *,
    latent_frames: int,
    latent_height: int,
    latent_width: int,
):
    """Pure PyTorch/NumPy 3D RoPE cos/sin matching FastVideo's rotary_embedding."""
    import mlx.core as mx
    import torch

    head_dim = int(config["attention_head_dim"])
    patch_size = tuple(config["patch_size"])
    t_sz = latent_frames // patch_size[0]
    h_sz = latent_height // patch_size[1]
    w_sz = latent_width // patch_size[2]
    rope_dim_list = [head_dim - 4 * (head_dim // 6), 2 * (head_dim // 6), 2 * (head_dim // 6)]

    grid = torch.stack(
        torch.meshgrid(
            torch.arange(t_sz, dtype=torch.float32),
            torch.arange(h_sz, dtype=torch.float32),
            torch.arange(w_sz, dtype=torch.float32),
            indexing="ij",
        ),
        dim=0,
    )
    cos_parts, sin_parts = [], []
    theta = 10000.0
    for axis, dim in enumerate(rope_dim_list):
        pos = grid[axis].reshape(-1)
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32)[: (dim // 2)] / dim))
        angles = torch.outer(pos, freqs)
        cos_parts.append(angles.cos().repeat_interleave(2, dim=-1))
        sin_parts.append(angles.sin().repeat_interleave(2, dim=-1))
    freqs_cos = torch.cat(cos_parts, dim=1)
    freqs_sin = torch.cat(sin_parts, dim=1)
    return (
        mx.array(freqs_cos.numpy()).astype(mx.float32),
        mx.array(freqs_sin.numpy()).astype(mx.float32),
    )


def _encode_prompt_umt5(
    *,
    model_root: Path,
    prompt: str,
    max_sequence_length: int = 512,
    use_cache: bool = True,
) -> tuple[np.ndarray, bool]:
    """Encode prompt via native 4-bit MLX UMT5-XXL and immediately free encoder."""
    import gc
    import mlx.core as mx
    from nmr_live.umt5_mlx import UMT5MlxEncoder

    key = hashlib.sha256(f"umt5_mlx_4bit:{max_sequence_length}:{prompt}".encode()).hexdigest()[:24]
    cache_path = PROMPT_CACHE_DIR / f"{key}.npy"
    if use_cache and cache_path.is_file():
        return np.load(cache_path), True

    enc = UMT5MlxEncoder.from_pretrained()
    arr = enc.encode_prompt(
        prompt,
        tokenizer_dir=model_root / "tokenizer",
        max_sequence_length=max_sequence_length,
    )
    del enc
    gc.collect()
    mx.clear_cache()

    if use_cache:
        PROMPT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, arr)
    return arr, False


def generate_latents_local_mlx(
    prompt: str,
    *,
    height: int = 448,
    width: int = 832,
    num_frames: int = 33,
    seed: int = 42,
    steps: int = 3,
    flow_shift: float = 8.0,
    model_root: Path | None = None,
    use_prompt_cache: bool = True,
    progress_cb=None,
) -> dict[str, Any]:
    """Run FastMetal-1.3B-QAD in MLX and return raw pre-decode latents ``[1, 16, T_lat, H/8, W/8]``."""
    import mlx.core as mx
    import torch

    _ensure_fastvideo_stubs()
    from fastvideo.mlx_runtime.checkpoint import load_mlx_dit_checkpoint
    from fastvideo.mlx_runtime.memory import cleanup_mlx
    from fastvideo.mlx_runtime.sampling import MLXDMDSchedule, dmd_step
    from fastvideo.models.schedulers.scheduling_flow_match_euler_discrete import (
        FlowMatchEulerDiscreteScheduler,
    )

    mroot = Path(model_root) if model_root is not None else FASTMETAL_MODEL_DIR
    if not (mroot / "mlx_dit.safetensors").is_file() or not (mroot / "text_encoder").is_dir():
        raise FileNotFoundError(
            f"FastMetal-1.3B-QAD snapshot incomplete at {mroot}. Run setup first."
        )
    if (num_frames - 1) % 4 != 0:
        raise ValueError(f"Wan 2.1 requires num_frames = 1 + 4*k, got {num_frames}")
    if height % 16 != 0 or width % 16 != 0:
        raise ValueError(f"Height and width must be multiples of 16, got {width}x{height}")

    t_total0 = time.perf_counter()
    if progress_cb:
        progress_cb("text_encode", "Encoding prompt with UMT5...")
    t0 = time.perf_counter()
    prompt_embeds_np, cached_prompt = _encode_prompt_umt5(
        model_root=mroot,
        prompt=prompt,
        use_cache=use_prompt_cache,
    )
    text_enc_s = time.perf_counter() - t0

    if progress_cb:
        progress_cb("dit_load", "Loading FastMetal-1.3B INT8 MLX DiT...")
    mx.clear_cache()
    mx.reset_peak_memory()
    mx.random.seed(seed)
    t1 = time.perf_counter()
    dit = load_mlx_dit_checkpoint(mroot, compile=True)
    config = dit.config
    dit_load_s = time.perf_counter() - t1

    latent_frames = 1 + (num_frames - 1) // 4
    latent_h = height // 8
    latent_w = width // 8

    # 3-step DMD schedule matching FastMetal-1.3B-QAD
    all_dmd = [1000.0, 757.0, 522.0]
    denoising_steps = all_dmd[:max(1, min(steps, len(all_dmd)))]
    scheduler = FlowMatchEulerDiscreteScheduler(shift=flow_shift)
    dmd_schedule = MLXDMDSchedule.from_torch_scheduler(scheduler)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    noise_init = torch.randn(
        (1, int(config["in_channels"]), latent_frames, latent_h, latent_w),
        generator=gen,
        dtype=torch.float32,
    ).numpy()
    latents = mx.array(noise_init).astype(mx.float16)
    encoder_hidden_states = mx.array(prompt_embeds_np).astype(mx.float16)
    freqs_cis = _compute_wan_rope_embeddings(
        config,
        latent_frames=latent_frames,
        latent_height=latent_h,
        latent_width=latent_w,
    )

    t2 = time.perf_counter()
    for step_idx, ts in enumerate(denoising_steps):
        if progress_cb:
            progress_cb("denoise", f"MLX INT8 DiT step {step_idx + 1}/{len(denoising_steps)}...")
        noise_in_f32 = latents.astype(mx.float32)
        ts_mx = mx.array([float(ts)]).astype(mx.float32)
        pred_noise = dit(latents.astype(mx.float16), encoder_hidden_states, ts_mx, freqs_cis)
        pred_f32 = pred_noise.astype(mx.float32)
        if step_idx < len(denoising_steps) - 1:
            next_ts: float | None = float(denoising_steps[step_idx + 1])
            renoise = mx.random.normal(noise_in_f32.shape).astype(mx.float32)
        else:
            next_ts, renoise = None, None
        latents = dmd_step(
            latents=noise_in_f32,
            noise_input_latent=noise_in_f32,
            pred_noise=pred_f32,
            schedule=dmd_schedule,
            timestep=float(ts),
            next_timestep=next_ts,
            noise=renoise,
        ).astype(mx.float16)
        mx.eval(latents)
    denoise_s = time.perf_counter() - t2
    peak_bytes = int(mx.get_peak_memory())
    latents_np = np.array(latents.astype(mx.float32))

    del dit, latents, encoder_hidden_states, freqs_cis
    cleanup_mlx()

    return {
        "latents": latents_np,
        "rgb_size": (width, height),
        "n_rgb_frames": num_frames,
        "fps_num": 16,
        "text_enc_s": text_enc_s,
        "prompt_cached": cached_prompt,
        "dit_load_s": dit_load_s,
        "denoise_s": denoise_s,
        "total_gen_s": time.perf_counter() - t_total0,
        "peak_mem_gb": peak_bytes / (1024**3),
        "backend": "fastmetal-1.3b-qad-mlx",
        "seed": seed,
        "steps": len(denoising_steps),
    }


def _read_replicate_token() -> str:
    token = os.environ.get("REPLICATE_API_TOKEN", "").strip()
    if token:
        return token
    env_file = PKG_ROOT / ".env.local"
    if env_file.is_file():
        for line in env_file.read_text().splitlines():
            if line.strip().startswith("REPLICATE_API_TOKEN="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("REPLICATE_API_TOKEN not set in env or .env.local")


def generate_video_replicate(
    prompt: str,
    out_mp4: Path,
    *,
    num_frames: int = 81,
    model: str = "wan-video/wan-2.2-t2v-fast",
) -> Path:
    """Optional cloud fallback calling Replicate HTTP API and saving the returned MP4."""
    token = _read_replicate_token()
    base_headers = {"Authorization": f"Bearer {token}", "User-Agent": "nmr-live/0.1"}
    payload = {
        "input": {
            "prompt": prompt,
            "num_frames": max(81, int(num_frames)),
            "resolution": "480p",
            "aspect_ratio": "16:9",
            "frames_per_second": 16,
            "interpolate_output": False,
            "go_fast": False,
        }
    }
    req = urllib.request.Request(
        f"https://api.replicate.com/v1/models/{model}/predictions",
        data=json.dumps(payload).encode(),
        headers={**base_headers, "Content-Type": "application/json", "Prefer": "wait=60"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        pred = json.loads(resp.read().decode())
    while pred.get("status") in ("starting", "processing"):
        time.sleep(2.0)
        poll_req = urllib.request.Request(pred["urls"]["get"], headers=base_headers)
        with urllib.request.urlopen(poll_req, timeout=60) as resp:
            pred = json.loads(resp.read().decode())
    if pred.get("status") != "succeeded":
        raise RuntimeError(f"Replicate generation failed: {pred.get('error') or pred.get('status')}")
    output = pred["output"]
    url = output[0] if isinstance(output, list) else str(output)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    dl_req = urllib.request.Request(url, headers={"User-Agent": "nmr-live/0.1"})
    with urllib.request.urlopen(dl_req, timeout=120) as resp:
        out_mp4.write_bytes(resp.read())
    return out_mp4
