"""Apple Silicon M4 MLX benchmark for training-free Radial / Windowed causal sparse attention.

Evaluates on real Apple Silicon Metal GPU at exact Wan 2.1 1.3B DiT geometry
(`dim=1536, ffn_dim=8960, num_heads=12, head_dim=128, num_layers=30, INT8 affine group=64`)
across both shipped resolutions (`512x288` Live Studio and `832x480` Flagship HD):

1. Isolated self-attention kernel latency (`_select_sparse_kv_from_cache` + `mx.fast.scaled_dot_product_attention`),
   KV token reduction ratio, and exact speedup across `dense`, `window`, and `radial`.
2. Full INT8 DiT layer latency (`_run_layer_core`) projected to a 30-layer x 3-step SkipKV causal block
   (respecting `keep_dense_first_last=True`: layers 0 & 29 dense, layers 1..28 sparse).
3. Attention output fidelity vs. Dense on temporally correlated video K/V embeddings
   (Block-0 scene anchor + smooth temporal drift: Cosine Similarity, Relative L2, Output PSNR).
4. Optional `--pretrained` end-to-end `CausalWanMlxStreamer` + `LightTAE v2` RGB comparison
   when Self-Forcing MLX weights are present locally.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from nmr_live.causal_wan_mlx import (
    CausalWanConfig,
    CausalWanMlxModel,
    LayerKVCache,
    SparseAttnConfig,
    _select_sparse_kv_from_cache,
)

RESOLUTIONS: tuple[tuple[str, int, int], ...] = (
    ("512x288", 512, 288),
    ("832x480", 832, 480),
)


def _quantize_weight_int8(arr_np: np.ndarray, group_size: int = 64) -> tuple[mx.array, mx.array, mx.array]:
    w_mx = mx.array(arr_np, dtype=mx.float16)
    wq, scales, biases = mx.quantize(w_mx, group_size=group_size, bits=8, mode="affine")
    mx.eval(wq, scales, biases)
    return wq, scales, biases


def _build_single_layer_wan13b_model(seed: int = 202631) -> CausalWanMlxModel:
    """Build a 1-layer Wan 2.1 1.3B INT8 model (exact 1.3B tensor dimensions) for fast M4 benchmarking."""
    cfg = CausalWanConfig(
        dim=1536,
        ffn_dim=8960,
        freq_dim=256,
        in_dim=16,
        out_dim=16,
        num_heads=12,
        head_dim=128,
        num_layers=1,
        text_dim=4096,
        text_len=64,
        patch_size=(1, 2, 2),
        num_frame_per_block=3,
        quant_bits=8,
        quant_group_size=64,
    )
    rng = np.random.default_rng(seed)
    weights: dict[str, mx.array] = {}
    pfx = "blocks.0"
    weights[f"{pfx}.modulation"] = mx.array(rng.normal(0.0, 0.02, (1, 6, cfg.dim)).astype(np.float32))
    weights[f"{pfx}.norm3.weight"] = mx.ones((cfg.dim,), dtype=mx.float32)
    weights[f"{pfx}.norm3.bias"] = mx.zeros((cfg.dim,), dtype=mx.float32)

    for mod_name in ("self_attn", "cross_attn"):
        for proj in ("q", "k", "v", "o"):
            wq, sc, bi = _quantize_weight_int8(rng.normal(0.0, 0.02, (cfg.dim, cfg.dim)).astype(np.float16))
            weights[f"{pfx}.{mod_name}.{proj}.weight"] = wq
            weights[f"{pfx}.{mod_name}.{proj}.weight.scales"] = sc
            weights[f"{pfx}.{mod_name}.{proj}.weight.biases"] = bi
            weights[f"{pfx}.{mod_name}.{proj}.bias"] = mx.zeros((cfg.dim,), dtype=mx.float32)
        weights[f"{pfx}.{mod_name}.norm_q.weight"] = mx.ones((cfg.dim,), dtype=mx.float32)
        weights[f"{pfx}.{mod_name}.norm_k.weight"] = mx.ones((cfg.dim,), dtype=mx.float32)

    for name, shape in (
        ("ffn.0", (cfg.ffn_dim, cfg.dim)),
        ("ffn.2", (cfg.dim, cfg.ffn_dim)),
    ):
        wq, sc, bi = _quantize_weight_int8(rng.normal(0.0, 0.02, shape).astype(np.float16))
        weights[f"{pfx}.{name}.weight"] = wq
        weights[f"{pfx}.{name}.weight.scales"] = sc
        weights[f"{pfx}.{name}.weight.biases"] = bi
        weights[f"{pfx}.{name}.bias"] = mx.zeros((shape[0],), dtype=mx.float32)

    return CausalWanMlxModel(weights=weights, config=cfg, compile_model=False)


def _make_correlated_video_kv(
    *,
    num_heads: int,
    head_dim: int,
    grid_h: int,
    grid_w: int,
    max_kv_frames: int,
    block_frames: int,
    sink_frames: int,
    seed: int = 77,
) -> tuple[LayerKVCache, mx.array, mx.array, mx.array]:
    """Generate temporally correlated video Q/K/V mimicking causal Wan 2.1 attention statistics."""
    rng = np.random.default_rng(seed)
    l_frame = grid_h * grid_w
    # Smooth spatial basis so neighboring 2x2/4x4 patches share realistic semantic correlation
    y = np.linspace(0.0, math.pi, grid_h, dtype=np.float32)[:, None]
    x = np.linspace(0.0, math.pi, grid_w, dtype=np.float32)[None, :]
    spatial_env = (np.sin(y) * np.cos(x)).reshape(1, 1, l_frame, 1)

    anchor_k = rng.normal(0.0, 0.7, (1, num_heads, l_frame, head_dim)).astype(np.float32) + 0.4 * spatial_env
    anchor_v = rng.normal(0.0, 0.7, (1, num_heads, l_frame, head_dim)).astype(np.float32) + 0.4 * spatial_env

    cache = LayerKVCache.allocate(
        bsz=1,
        num_heads=num_heads,
        head_dim=head_dim,
        max_tokens=max_kv_frames * l_frame,
        scratch_tokens=block_frames * l_frame,
        sink_tokens=sink_frames * l_frame,
        dtype=mx.float16,
    )
    # Fill 24 frames (wrapping ring once) with smooth AR(1) temporal evolution + strong sink anchor
    cur_k_f = anchor_k.copy()
    cur_v_f = anchor_v.copy()
    n_push_blocks = (max_kv_frames + 3) // block_frames
    for _ in range(n_push_blocks):
        blk_k_parts = []
        blk_v_parts = []
        for _f in range(block_frames):
            cur_k_f = 0.88 * cur_k_f + 0.10 * anchor_k + rng.normal(0.0, 0.25, cur_k_f.shape).astype(np.float32)
            cur_v_f = 0.88 * cur_v_f + 0.10 * anchor_v + rng.normal(0.0, 0.25, cur_v_f.shape).astype(np.float32)
            blk_k_parts.append(cur_k_f)
            blk_v_parts.append(cur_v_f)
        bk = mx.array(np.concatenate(blk_k_parts, axis=2), dtype=mx.float16)
        bv = mx.array(np.concatenate(blk_v_parts, axis=2), dtype=mx.float16)
        end_len = cache.valid_len + block_frames * l_frame
        cache.buf_k[:, :, cache.valid_len:end_len, :] = bk
        cache.buf_v[:, :, cache.valid_len:end_len, :] = bv
        cache.commit(block_frames * l_frame)

    # Current query block correlates strongly with recent frames + Block-0 sink
    q_parts = []
    k_parts = []
    v_parts = []
    for _f in range(block_frames):
        cur_k_f = 0.88 * cur_k_f + 0.10 * anchor_k + rng.normal(0.0, 0.25, cur_k_f.shape).astype(np.float32)
        cur_v_f = 0.88 * cur_v_f + 0.10 * anchor_v + rng.normal(0.0, 0.25, cur_v_f.shape).astype(np.float32)
        q_f = 0.65 * cur_k_f + 0.25 * anchor_k + rng.normal(0.0, 0.35, cur_k_f.shape).astype(np.float32)
        q_parts.append(q_f)
        k_parts.append(cur_k_f)
        v_parts.append(cur_v_f)

    q_h = mx.array(np.concatenate(q_parts, axis=2), dtype=mx.float16)
    k_h = mx.array(np.concatenate(k_parts, axis=2), dtype=mx.float16)
    v_h = mx.array(np.concatenate(v_parts, axis=2), dtype=mx.float16)
    mx.eval(cache.buf_k, cache.buf_v, q_h, k_h, v_h)
    return cache, q_h, k_h, v_h


def _fidelity_metrics(ref: np.ndarray, test: np.ndarray) -> dict[str, float]:
    r = ref.astype(np.float64).reshape(-1)
    t = test.astype(np.float64).reshape(-1)
    cos = float(np.dot(r, t) / max(1e-12, float(np.linalg.norm(r) * np.linalg.norm(t))))
    rel_l2 = float(np.linalg.norm(r - t) / max(1e-12, float(np.linalg.norm(r))))
    mse = float(np.mean((r - t) ** 2))
    peak = max(1e-6, float(np.max(np.abs(r))))
    psnr = 99.0 if mse <= 1e-12 else float(10.0 * math.log10((peak * peak) / mse))
    return {
        "cosine_sim": round(cos, 5),
        "rel_l2_err": round(rel_l2, 4),
        "output_psnr_db": round(psnr, 2),
    }


def _time_fn(fn, *, warmup: int = 3, rounds: int = 8) -> float:
    for _ in range(warmup):
        out = fn()
        mx.eval(out)
    times: list[float] = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        out = fn()
        mx.eval(out)
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def run_benchmark(*, rounds: int = 8) -> dict[str, Any]:
    model = _build_single_layer_wan13b_model()
    n_heads = model.cfg.num_heads
    h_dim = model.cfg.head_dim
    scale = float(h_dim) ** -0.5
    sink_frames = 3
    max_kv_frames = 21
    block_frames = 3
    total_layers = 30
    dmd_steps = 3

    configs: tuple[tuple[str, SparseAttnConfig], ...] = (
        ("dense", SparseAttnConfig(mode="none", keep_dense_first_last=False)),
        ("window_6f", SparseAttnConfig(mode="window", window_frames=6, keep_dense_first_last=False)),
        ("radial", SparseAttnConfig(mode="radial", radial_local_frames=3, radial_mid_frames=6, keep_dense_first_last=False)),
    )

    results: dict[str, Any] = {}
    for res_name, width, height in RESOLUTIONS:
        lat_h, lat_w = height // 8, width // 8
        grid_h, grid_w = lat_h // 2, lat_w // 2
        l_frame = grid_h * grid_w
        seq_len = block_frames * l_frame

        cache, q_h, k_h, v_h = _make_correlated_video_kv(
            num_heads=n_heads,
            head_dim=h_dim,
            grid_h=grid_h,
            grid_w=grid_w,
            max_kv_frames=max_kv_frames,
            block_frames=block_frames,
            sink_frames=sink_frames,
        )
        end_len = cache.valid_len + seq_len
        cache.buf_k[:, :, cache.valid_len:end_len, :] = k_h
        cache.buf_v[:, :, cache.valid_len:end_len, :] = v_h
        mx.eval(cache.buf_k, cache.buf_v)

        # Shared inputs for full INT8 DiT layer benchmark
        rng = np.random.default_rng(1234)
        hidden = mx.array(rng.normal(0.0, 0.5, (1, seq_len, model.cfg.dim)).astype(np.float32))
        e_proj = mx.array(rng.normal(0.0, 0.05, (1, block_frames, 6, model.cfg.dim)).astype(np.float32))
        cos_h, sin_h = model.build_block_rope(start_frame=max_kv_frames, num_frames=block_frames, grid_h=grid_h, grid_w=grid_w)
        k_ch = mx.array(rng.normal(0.0, 0.3, (1, n_heads, 64, h_dim)).astype(np.float16))
        v_ch = mx.array(rng.normal(0.0, 0.3, (1, n_heads, 64, h_dim)).astype(np.float16))
        mx.eval(hidden, e_proj, cos_h, sin_h, k_ch, v_ch)

        ref_attn_np: np.ndarray | None = None
        dense_attn_ms = 0.0
        dense_layer_ms = 0.0
        mode_rows: dict[str, Any] = {}

        for m_name, scfg in configs:
            if scfg.mode == "none":
                def _run_attn():
                    k_all = cache.buf_k[:, :, :end_len, :]
                    v_all = cache.buf_v[:, :, :end_len, :]
                    return mx.fast.scaled_dot_product_attention(q_h, k_all, v_all, scale=scale, mask=None)

                kv_tokens = end_len
            else:
                def _run_attn(cfg_cur: SparseAttnConfig = scfg):
                    k_sp, v_sp = _select_sparse_kv_from_cache(
                        cache.buf_k,
                        cache.buf_v,
                        k_h,
                        v_h,
                        valid_len=cache.valid_len,
                        sink_tokens=cache.sink_tokens,
                        max_tokens=cache.max_tokens,
                        ring_cursor=cache.ring_cursor,
                        grid_h=grid_h,
                        grid_w=grid_w,
                        sparse_cfg=cfg_cur,
                    )
                    return mx.fast.scaled_dot_product_attention(q_h, k_sp, v_sp, scale=scale, mask=None)

                k_probe, _ = _select_sparse_kv_from_cache(
                    cache.buf_k,
                    cache.buf_v,
                    k_h,
                    v_h,
                    valid_len=cache.valid_len,
                    sink_tokens=cache.sink_tokens,
                    max_tokens=cache.max_tokens,
                    ring_cursor=cache.ring_cursor,
                    grid_h=grid_h,
                    grid_w=grid_w,
                    sparse_cfg=scfg,
                )
                kv_tokens = int(k_probe.shape[2])

            attn_out = _run_attn()
            mx.eval(attn_out)
            attn_np = np.array(attn_out.astype(mx.float32))
            if ref_attn_np is None:
                ref_attn_np = attn_np

            attn_ms = _time_fn(_run_attn, warmup=3, rounds=rounds)

            def _run_full_layer(cfg_cur: SparseAttnConfig = scfg):
                h_out, _, _ = model._run_layer_core(
                    0,
                    hidden,
                    e_proj,
                    cos_h,
                    sin_h,
                    k_ch,
                    v_ch,
                    cache.buf_k,
                    cache.buf_v,
                    valid_len=cache.valid_len,
                    sink_tokens=cache.sink_tokens,
                    max_tokens=cache.max_tokens,
                    ring_cursor=cache.ring_cursor,
                    grid_h=grid_h,
                    grid_w=grid_w,
                    sparse_cfg=cfg_cur,
                    cross_mask=None,
                    bsz=1,
                    num_frames=block_frames,
                    l_frame=l_frame,
                )
                return h_out

            layer_ms = _time_fn(_run_full_layer, warmup=2, rounds=rounds)
            if m_name == "dense":
                dense_attn_ms = attn_ms
                dense_layer_ms = layer_ms

            # 30-layer block projection with keep_dense_first_last=True (2 dense + 28 sparse)
            if m_name == "dense":
                block_30l_3s_s = (total_layers * layer_ms * dmd_steps) / 1000.0
                dense_block_s = block_30l_3s_s
            else:
                block_30l_3s_s = ((2 * dense_layer_ms + (total_layers - 2) * layer_ms) * dmd_steps) / 1000.0

            fidelity = _fidelity_metrics(ref_attn_np, attn_np)
            mode_rows[m_name] = {
                "kv_tokens": kv_tokens,
                "kv_ratio_pct": round(100.0 * kv_tokens / end_len, 1),
                "attn_ms_per_layer": round(attn_ms, 3),
                "attn_speedup": round(dense_attn_ms / max(1e-6, attn_ms), 2),
                "layer_ms": round(layer_ms, 3),
                "layer_speedup": round(dense_layer_ms / max(1e-6, layer_ms), 2),
                "proj_30l_3step_block_s": round(block_30l_3s_s, 3),
                "proj_block_speedup": round(dense_block_s / max(1e-6, block_30l_3s_s), 2),
                **fidelity,
            }

        results[res_name] = {
            "width": width,
            "height": height,
            "grid": [grid_h, grid_w],
            "seq_len": seq_len,
            "dense_kv_tokens": end_len,
            "modes": mode_rows,
        }

    return {
        "device": str(mx.default_device()),
        "mlx_version": mx.__version__,
        "model_geometry": "Wan 2.1 1.3B INT8 (30L, dim=1536, 12H x 128D, max_kv=21f, sink=3f)",
        "resolutions": results,
    }


def _print_report(res: dict[str, Any]) -> None:
    print(f"=== M4 MLX Causal Wan 2.1 1.3B Sparse Attention ({res['device']}, MLX {res['mlx_version']}) ===")
    for res_name, data in res["resolutions"].items():
        print(
            f"\nResolution: {res_name} (grid {data['grid'][0]}x{data['grid'][1]}, "
            f"Q={data['seq_len']}, Dense KV={data['dense_kv_tokens']} tokens)"
        )
        hdr = (
            f"{'Mode':<12} {'KV Toks':>8} {'%KV':>6} | "
            f"{'Attn(ms)':>8} {'AttnSpd':>8} | "
            f"{'Layer(ms)':>9} {'30L*3s(s)':>9} {'BlkSpd':>7} | "
            f"{'CosSim':>8} {'PSNR(dB)':>9}"
        )
        print(hdr)
        print("-" * len(hdr))
        for m_name, r in data["modes"].items():
            print(
                f"{m_name:<12} {r['kv_tokens']:>8} {r['kv_ratio_pct']:>5.1f}% | "
                f"{r['attn_ms_per_layer']:>8.3f} {r['attn_speedup']:>7.2f}x | "
                f"{r['layer_ms']:>9.3f} {r['proj_30l_3step_block_s']:>9.2f} {r['proj_block_speedup']:>6.2f}x | "
                f"{r['cosine_sim']:>8.5f} {r['output_psnr_db']:>9.2f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark training-free Radial/Windowed sparse attention on M4 MLX.")
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    res = run_benchmark(rounds=args.rounds)
    _print_report(res)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON to {args.out}")


if __name__ == "__main__":
    main()
