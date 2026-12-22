"""Causal Wan KV cache, UMT5, TAEHV, LightVAE, enhancers, and MLX decoder state tests."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

try:
    from nmr_live.causal_wan_mlx import CausalWanConfig, CausalWanMlxModel, CausalWanMlxStreamer
except ImportError:
    CausalWanConfig = CausalWanMlxModel = CausalWanMlxStreamer = None  # type: ignore[assignment]
from nmr_live.codec import pack_nmrl
from nmr_live.decoders_mlx import TaehvMlxDecoder, TaehvTorchCodec, create_mlx_decoder
from nmr_live.enhancer_mlx import FastCas2xMlxEnhancer, NeuralSr2xMlxEnhancer, create_mlx_enhancer
from nmr_live.lightvae_mlx import LightVaeMlxDecoder, LightVaeTorchCodec
from nmr_live.paths import LIGHTVAE_CACHE_DIR, TAEV_CACHE_DIR
from nmr_live.runtime import decode_nmrl, iter_decoded_rgb_chunks
try:
    from nmr_live.umt5_mlx import UMT5Config, UMT5MlxEncoder
except ImportError:
    UMT5Config = UMT5MlxEncoder = None  # type: ignore[assignment]


class _StubStreamer:
    """Deterministic causal streamer stub emitting synthetic 3-frame latent blocks."""

    def __init__(self, *, prompt: str, height: int, width: int, seed: int = 42, **kw) -> None:
        self.prompt = prompt
        self.lat_h = height // 8
        self.lat_w = width // 8
        self.rng = np.random.default_rng(seed)
        self.block_idx = 0

    def step_block(self, prompt: str | None = None, **kw):
        if prompt is not None:
            self.prompt = prompt
        z = self.rng.standard_normal((1, 16, 3, self.lat_h, self.lat_w)).astype(np.float32)
        info = {
            "block_idx": self.block_idx,
            "start_frame": self.block_idx * 3,
            "latent_frames": 3,
            "prompt": self.prompt,
            "steer_s": 0.0,
            "steer_alpha": 1.0,
            "steer_progress": "",
            "denoise_s": 0.01,
            "kv_update_s": 0.0,
            "block_total_s": 0.01,
            "peak_mem_gb": 0.1,
        }
        self.block_idx += 1
        return z, info

    def close(self) -> None:
        pass


def test_causal_wan_kv_cache_and_prompt_recache_shapes():
    mx = pytest.importorskip("mlx.core")
    from nmr_live import causal_wan_mlx as cwm

    cfg = CausalWanConfig(
        dim=48,
        ffn_dim=96,
        freq_dim=16,
        in_dim=16,
        out_dim=16,
        num_heads=2,
        head_dim=24,
        num_layers=2,
        text_dim=32,
        text_len=6,
        patch_size=(1, 2, 2),
        num_frame_per_block=3,
    )
    rng = np.random.default_rng(11)

    def _w(shape):
        return mx.array(rng.normal(0.0, 0.05, size=shape).astype(np.float32))

    weights: dict[str, mx.array] = {
        "patch_embedding.weight": _w((cfg.dim, cfg.in_dim * 4)).astype(mx.float16),
        "patch_embedding.bias": _w((cfg.dim,)),
        "text_embedding.0.weight": _w((cfg.dim, cfg.text_dim)),
        "text_embedding.0.bias": _w((cfg.dim,)),
        "text_embedding.2.weight": _w((cfg.dim, cfg.dim)),
        "text_embedding.2.bias": _w((cfg.dim,)),
        "time_embedding.0.weight": _w((cfg.dim, cfg.freq_dim)),
        "time_embedding.0.bias": _w((cfg.dim,)),
        "time_embedding.2.weight": _w((cfg.dim, cfg.dim)),
        "time_embedding.2.bias": _w((cfg.dim,)),
        "time_projection.1.weight": _w((6 * cfg.dim, cfg.dim)),
        "time_projection.1.bias": _w((6 * cfg.dim,)),
        "head.modulation": _w((1, 2, cfg.dim)),
        "head.head.weight": _w((cfg.out_dim * 4, cfg.dim)),
        "head.head.bias": _w((cfg.out_dim * 4,)),
    }
    for i in range(cfg.num_layers):
        pfx = f"blocks.{i}"
        weights[f"{pfx}.modulation"] = _w((1, 6, cfg.dim))
        weights[f"{pfx}.norm3.weight"] = mx.ones((cfg.dim,), dtype=mx.float32)
        weights[f"{pfx}.norm3.bias"] = mx.zeros((cfg.dim,), dtype=mx.float32)
        for mod_name in ("self_attn", "cross_attn"):
            for proj in ("q", "k", "v", "o"):
                weights[f"{pfx}.{mod_name}.{proj}.weight"] = _w((cfg.dim, cfg.dim)).astype(mx.float16)
                weights[f"{pfx}.{mod_name}.{proj}.bias"] = _w((cfg.dim,))
            weights[f"{pfx}.{mod_name}.norm_q.weight"] = mx.ones((cfg.dim,), dtype=mx.float32)
            weights[f"{pfx}.{mod_name}.norm_k.weight"] = mx.ones((cfg.dim,), dtype=mx.float32)
        weights[f"{pfx}.ffn.0.weight"] = _w((cfg.ffn_dim, cfg.dim)).astype(mx.float16)
        weights[f"{pfx}.ffn.0.bias"] = _w((cfg.ffn_dim,))
        weights[f"{pfx}.ffn.2.weight"] = _w((cfg.dim, cfg.ffn_dim)).astype(mx.float16)
        weights[f"{pfx}.ffn.2.bias"] = _w((cfg.dim,))

    model = CausalWanMlxModel(weights=weights, config=cfg)
    ctx1 = rng.normal(0.0, 0.5, size=(1, cfg.text_len, cfg.text_dim)).astype(np.float32)
    ctx2 = rng.normal(0.0, 0.5, size=(1, cfg.text_len, cfg.text_dim)).astype(np.float32)
    ckv1 = model.encode_cross_kv(ctx1)
    ckv2 = model.encode_cross_kv(ctx2)
    assert not np.allclose(np.array(ckv1[0][0]), np.array(ckv2[0][0]))

    lat_h, lat_w = 8, 8
    l_frame = (lat_h // 2) * (lat_w // 2)
    kv_cache = None
    for blk in range(3):
        x_in = mx.array(rng.normal(0.0, 0.5, size=(1, 16, 3, lat_h, lat_w)).astype(np.float32))
        out, kv_cache = model.forward_block(
            x_in,
            0.0,
            cross_kv_cache=ckv1 if blk < 2 else ckv2,
            kv_cache=kv_cache,
            start_frame=blk * 3,
            is_cache_update=True,
            sink_frames=3,
            max_kv_frames=6,
        )
        mx.eval(out)
        assert out.shape == (1, 16, 3, lat_h, lat_w)
    assert kv_cache is not None and kv_cache[0] is not None
    assert kv_cache[0][0].shape[2] == 6 * l_frame

    compiled_model = CausalWanMlxModel(weights=weights, config=cfg, compile_model=True)
    x_cmp = mx.array(rng.normal(0.0, 0.5, size=(1, 16, 3, lat_h, lat_w)).astype(np.float32))
    out_eager, kv_eager = model.forward_block(
        x_cmp,
        500.0,
        cross_kv_cache=ckv1,
        kv_cache=None,
        start_frame=0,
        is_cache_update=True,
        sink_frames=3,
        max_kv_frames=6,
    )
    out_comp, kv_comp = compiled_model.forward_block(
        x_cmp,
        500.0,
        cross_kv_cache=ckv1,
        kv_cache=None,
        start_frame=0,
        is_cache_update=True,
        sink_frames=3,
        max_kv_frames=6,
    )
    mx.eval(out_eager, out_comp, kv_eager[0][0], kv_comp[0][0])
    assert np.allclose(np.array(out_eager), np.array(out_comp), atol=1e-3)
    assert np.allclose(np.array(kv_eager[0][0]), np.array(kv_comp[0][0]), atol=1e-3)

    orig_encode = cwm._encode_prompt_umt5
    orig_fb = model.forward_block
    fb_calls = 0

    def _counting_fb(*args, **kwargs):
        nonlocal fb_calls
        fb_calls += 1
        return orig_fb(*args, **kwargs)

    cwm._encode_prompt_umt5 = lambda **kw: (ctx1 if kw["prompt"] == "p1" else ctx2, True)
    model.forward_block = _counting_fb
    try:
        streamer = CausalWanMlxStreamer(
            prompt="p1",
            height=64,
            width=64,
            seed=3,
            sink_frames=3,
            max_kv_frames=6,
            num_steps=3,
            skip_clean_kv_pass=True,
            model=model,
        )
        b0, _ = streamer.step_block()
        b1, _ = streamer.step_block()
        assert b0.shape == (1, 16, 3, 8, 8) and b1.shape == (1, 16, 3, 8, 8)
        assert fb_calls == 6  # 3 denoising passes per block; clean KV captured on final pass
        assert streamer.frame_offset == 6
        assert streamer.kv_cache[0] is not None and streamer.kv_cache[0][0].shape[2] == 6 * l_frame
        streamer.steer_prompt("p2", kv_recache=True, recache_frames=1, recache_noise_sigma=0.25)
        assert streamer.frame_offset == 1
        assert streamer.kv_cache[0] is not None and streamer.kv_cache[0][0].shape[2] == 1 * l_frame
    finally:
        model.forward_block = orig_fb
        cwm._encode_prompt_umt5 = orig_encode


def test_umt5_mlx_4bit_quantized_encoder_shapes_and_padding():
    mx = pytest.importorskip("mlx.core")

    cfg = UMT5Config(
        d_model=64,
        d_ff=128,
        d_kv=16,
        num_heads=4,
        num_layers=2,
        vocab_size=32,
        relative_attention_num_buckets=8,
        relative_attention_max_distance=16,
        quant_bits=4,
        quant_group_size=64,
    )
    rng = np.random.default_rng(17)
    weights: dict[str, mx.array] = {}

    def _add_quant(name: str, shape: tuple[int, int]) -> None:
        w_bf16 = mx.array(rng.normal(0.0, 0.1, size=shape).astype(np.float32)).astype(mx.bfloat16)
        qw, scales, biases = mx.quantize(w_bf16, group_size=64, bits=4, mode="affine")
        weights[f"{name}.weight"] = qw
        weights[f"{name}.weight.scales"] = scales
        weights[f"{name}.weight.biases"] = biases

    _add_quant("shared", (cfg.vocab_size, cfg.d_model))
    weights["encoder.final_layer_norm.weight"] = mx.ones((cfg.d_model,), dtype=mx.float32)
    for i in range(cfg.num_layers):
        bpfx = f"encoder.block.{i}"
        weights[f"{bpfx}.layer.0.layer_norm.weight"] = mx.ones((cfg.d_model,), dtype=mx.float32)
        weights[f"{bpfx}.layer.0.SelfAttention.relative_attention_bias.weight"] = mx.array(
            rng.normal(0.0, 0.05, size=(cfg.relative_attention_num_buckets, cfg.num_heads)).astype(np.float32)
        )
        for p in ("q", "k", "v", "o"):
            _add_quant(f"{bpfx}.layer.0.SelfAttention.{p}", (cfg.d_model, cfg.d_model))
        weights[f"{bpfx}.layer.1.layer_norm.weight"] = mx.ones((cfg.d_model,), dtype=mx.float32)
        _add_quant(f"{bpfx}.layer.1.DenseReluDense.wi_0", (cfg.d_ff, cfg.d_model))
        _add_quant(f"{bpfx}.layer.1.DenseReluDense.wi_1", (cfg.d_ff, cfg.d_model))
        _add_quant(f"{bpfx}.layer.1.DenseReluDense.wo", (cfg.d_model, cfg.d_ff))

    enc = UMT5MlxEncoder(weights=weights, config=cfg)
    out_seq = enc.forward_unpadded(mx.array([[1, 5, 9, 2]], dtype=mx.int32))
    assert out_seq.shape == (1, 4, cfg.d_model)
    assert np.isfinite(np.array(out_seq)).all()


@pytest.mark.skipif(torch is None, reason="torch is not installed")
def test_taehv_mlx_vs_torch_parity_and_streaming():
    if not (TAEV_CACHE_DIR / "taew2_1.pth").is_file():
        pytest.skip("taew2_1.pth not cached")
    rng = np.random.default_rng(9)
    z = rng.normal(0.0, 0.7, size=(1, 16, 4, 16, 16)).astype(np.float32)

    torch_dec = TaehvTorchCodec(device="cpu", dtype="float32")
    ref = torch_dec.decode_video(z)
    mlx_dec = TaehvMlxDecoder(dtype="float32")
    mlx_batch = mlx_dec.decode_video(z, as_uint8=False)
    assert mlx_batch.shape == ref.shape
    max_err = float(np.max(np.abs(ref - mlx_batch)))
    assert max_err < 2e-3, f"Max PyTorch vs MLX batch diff {max_err}"

    mlx_dec.reset_state()
    streamed = np.concatenate([mlx_dec.decode_chunk(z[0, :, t]) for t in range(z.shape[2])], axis=0)
    streamed_f = streamed.astype(np.float32) / 255.0
    assert streamed_f.shape == ref.shape
    assert float(np.mean(np.abs(streamed_f - ref))) < 0.01


@pytest.mark.skipif(torch is None, reason="torch is not installed")
def test_lightvae_mlx_vs_torch_parity_and_streaming():
    ckpt = LIGHTVAE_CACHE_DIR / "lightvaew2_1.safetensors"
    if not ckpt.is_file():
        pytest.skip("lightvaew2_1.safetensors not cached")
    rng = np.random.default_rng(13)
    z = rng.normal(0.0, 0.65, size=(1, 16, 4, 16, 16)).astype(np.float32)

    torch_dec = LightVaeTorchCodec(device="cpu", dtype="float32", checkpoint_path=ckpt)
    ref = torch_dec.decode_video(z)
    mlx_dec = LightVaeMlxDecoder(ckpt, dtype="float32")
    mlx_batch = mlx_dec.decode_video(z, as_uint8=False)
    assert mlx_batch.shape == ref.shape
    max_err = float(np.max(np.abs(ref - mlx_batch)))
    assert max_err < 2e-3, f"Max LightVAE PyTorch vs MLX diff {max_err}"

    mlx_dec.reset_state()
    streamed = np.concatenate([mlx_dec.decode_chunk(z[0, :, t]) for t in range(z.shape[2])], axis=0)
    streamed_f = streamed.astype(np.float32) / 255.0
    assert streamed_f.shape == ref.shape
    assert float(np.mean(np.abs(streamed_f - ref))) < 0.01


def test_lighttae_mlx_decode_and_factory():
    ckpt = LIGHTVAE_CACHE_DIR / "lighttaew2_1_v2.safetensors"
    if not ckpt.is_file():
        pytest.skip("lighttaew2_1_v2.safetensors not cached")
    rng = np.random.default_rng(21)
    z = rng.normal(0.0, 0.65, size=(1, 16, 4, 16, 16)).astype(np.float32)
    dec = create_mlx_decoder("lighttae", dtype="float16")
    dec.reset_state()
    streamed = np.concatenate([dec.decode_chunk(z[0, :, t]) for t in range(z.shape[2])], axis=0)
    assert streamed.shape == (13, 128, 128, 3)


def test_fast_cas_2x_enhancer_shapes_and_stability():
    pytest.importorskip("mlx.core")
    enh = create_mlx_enhancer("fast")
    assert isinstance(enh, FastCas2xMlxEnhancer)
    rng = np.random.default_rng(7)
    vid = rng.integers(0, 256, size=(3, 24, 32, 3), dtype=np.uint8)
    out = enh.enhance_frames(vid)
    assert out.dtype == np.uint8 and out.shape == (3, 48, 64, 3)

    single = enh.enhance_frames(vid[0])
    assert single.dtype == np.uint8 and single.shape == (48, 64, 3)

    empty = enh.enhance_frames(np.empty((0, 24, 32, 3), dtype=np.uint8))
    assert empty.dtype == np.uint8 and empty.shape == (0, 48, 64, 3)

    flat = np.full((2, 16, 16, 3), 120, dtype=np.uint8)
    flat_out = enh.enhance_frames(flat)
    assert np.max(np.abs(flat_out.astype(np.int32) - 120)) <= 1


def test_neural_sr_2x_enhancer_synthetic_weights_and_parity():
    pytest.importorskip("mlx.core")
    def _zeros_sd(feat: int = 8, n_conv: int = 2, scale: int = 2) -> dict[str, np.ndarray]:
        sd: dict[str, np.ndarray] = {
            "body.0.weight": np.zeros((feat, 3, 3, 3), dtype=np.float16),
            "body.0.bias": np.zeros((feat,), dtype=np.float16),
            "body.1.weight": np.full((feat,), 0.25, dtype=np.float16),
        }
        idx = 2
        for _ in range(n_conv):
            sd[f"body.{idx}.weight"] = np.zeros((feat, feat, 3, 3), dtype=np.float16)
            sd[f"body.{idx}.bias"] = np.zeros((feat,), dtype=np.float16)
            sd[f"body.{idx + 1}.weight"] = np.full((feat,), 0.25, dtype=np.float16)
            idx += 2
        sd[f"body.{idx}.weight"] = np.zeros((3 * scale * scale, feat, 3, 3), dtype=np.float16)
        sd[f"body.{idx}.bias"] = np.zeros((3 * scale * scale,), dtype=np.float16)
        return sd

    rng = np.random.default_rng(99)
    frames = rng.integers(0, 256, size=(5, 16, 24, 3), dtype=np.uint8)

    # Zero residual weights -> exact nearest-neighbor 2x skip (verifies PixelShuffle alignment)
    enh_id = NeuralSr2xMlxEnhancer(weights=_zeros_sd(), compile_model=False)
    assert enh_id.scale == 2
    out_id = enh_id.enhance_frames(frames[:2], max_batch=2)
    expected_nn = np.repeat(np.repeat(frames[:2], 2, axis=1), 2, axis=2)
    assert np.max(np.abs(out_id.astype(np.int32) - expected_nn.astype(np.int32))) <= 1

    # Random weights -> compiled vs eager parity & multi-batch split
    sd_rand = _zeros_sd()
    for k, arr in sd_rand.items():
        if k.endswith(".weight") and arr.ndim == 4:
            sd_rand[k] = rng.normal(0.0, 0.04, size=arr.shape).astype(np.float16)
        elif k.endswith(".bias"):
            sd_rand[k] = rng.normal(0.0, 0.01, size=arr.shape).astype(np.float16)

    enh_eager = NeuralSr2xMlxEnhancer(weights=sd_rand, compile_model=False)
    enh_comp = NeuralSr2xMlxEnhancer(weights=sd_rand, compile_model=True)
    out_eager = enh_eager.enhance_frames(frames, max_batch=2)
    out_comp = enh_comp.enhance_frames(frames, max_batch=2)
    assert out_comp.shape == (5, 32, 48, 3) and out_comp.dtype == np.uint8
    assert np.max(np.abs(out_eager.astype(np.int32) - out_comp.astype(np.int32))) <= 1


def test_decode_nmrl_with_fast_enhancer(tmp_path):
    if not (LIGHTVAE_CACHE_DIR / "lighttaew2_1_v2.safetensors").is_file():
        pytest.skip("lighttaew2_1_v2.safetensors not cached")
    z = np.zeros((1, 16, 4, 16, 16), dtype=np.float32)
    pkt = pack_nmrl(z, rgb_size=(128, 128), n_rgb_frames=13, fps_num=16, quality=3, prompt="enh-smoke")
    p = tmp_path / "enh.nmrl"
    p.write_bytes(pkt)

    rgb, _, m = decode_nmrl(p, streaming=True, enhance="fast")
    assert rgb.shape == (13, 256, 256, 3) and rgb.dtype == np.uint8
    assert m["enhance"] == "fast" and m["out_resolution"] == [256, 256]

    chunks = [rc for _, rc, _ in iter_decoded_rgb_chunks(pkt, enhance="fast")]
    assert sum(c.shape[0] for c in chunks) == 13
    assert all(c.shape[1:] == (256, 256, 3) for c in chunks)


def test_causal_wan_cross_mask_blending_and_progressive_steer(tmp_path):
    mx = pytest.importorskip("mlx.core")
    import nmr_live.causal_wan_mlx as cwm
    from nmr_live.player import _RuntimeState

    rng = np.random.default_rng(123)
    cfg = CausalWanConfig(
        dim=64,
        ffn_dim=128,
        freq_dim=32,
        in_dim=16,
        out_dim=16,
        num_heads=4,
        head_dim=16,
        num_layers=2,
        text_dim=32,
        text_len=8,
    )

    def _w(shape):
        return mx.array(rng.normal(0.0, 0.05, size=shape).astype(np.float32))

    weights: dict[str, mx.array] = {
        "patch_embedding.weight": _w((cfg.dim, cfg.in_dim * 4)).astype(mx.float16),
        "patch_embedding.bias": _w((cfg.dim,)),
        "text_embedding.0.weight": _w((cfg.dim, cfg.text_dim)),
        "text_embedding.0.bias": _w((cfg.dim,)),
        "text_embedding.2.weight": _w((cfg.dim, cfg.dim)),
        "text_embedding.2.bias": _w((cfg.dim,)),
        "time_embedding.0.weight": _w((cfg.dim, cfg.freq_dim)),
        "time_embedding.0.bias": _w((cfg.dim,)),
        "time_embedding.2.weight": _w((cfg.dim, cfg.dim)),
        "time_embedding.2.bias": _w((cfg.dim,)),
        "time_projection.1.weight": _w((6 * cfg.dim, cfg.dim)),
        "time_projection.1.bias": _w((6 * cfg.dim,)),
        "head.modulation": _w((1, 2, cfg.dim)),
        "head.head.weight": _w((cfg.out_dim * 4, cfg.dim)),
        "head.head.bias": _w((cfg.out_dim * 4,)),
    }
    for i in range(cfg.num_layers):
        pfx = f"blocks.{i}"
        weights[f"{pfx}.modulation"] = _w((1, 6, cfg.dim))
        weights[f"{pfx}.norm3.weight"] = mx.ones((cfg.dim,), dtype=mx.float32)
        weights[f"{pfx}.norm3.bias"] = mx.zeros((cfg.dim,), dtype=mx.float32)
        for mod_name in ("self_attn", "cross_attn"):
            for proj in ("q", "k", "v", "o"):
                weights[f"{pfx}.{mod_name}.{proj}.weight"] = _w((cfg.dim, cfg.dim)).astype(mx.float16)
                weights[f"{pfx}.{mod_name}.{proj}.bias"] = _w((cfg.dim,))
            weights[f"{pfx}.{mod_name}.norm_q.weight"] = mx.ones((cfg.dim,), dtype=mx.float32)
            weights[f"{pfx}.{mod_name}.norm_k.weight"] = mx.ones((cfg.dim,), dtype=mx.float32)
        weights[f"{pfx}.ffn.0.weight"] = _w((cfg.ffn_dim, cfg.dim)).astype(mx.float16)
        weights[f"{pfx}.ffn.0.bias"] = _w((cfg.ffn_dim,))
        weights[f"{pfx}.ffn.2.weight"] = _w((cfg.dim, cfg.ffn_dim)).astype(mx.float16)
        weights[f"{pfx}.ffn.2.bias"] = _w((cfg.dim,))

    eager_m = CausalWanMlxModel(weights=weights, config=cfg, compile_model=False)
    comp_m = CausalWanMlxModel(weights=weights, config=cfg, compile_model=True)
    ctx1 = rng.normal(0.0, 0.5, size=(1, cfg.text_len, cfg.text_dim)).astype(np.float32)
    ctx2 = rng.normal(0.0, 0.5, size=(1, cfg.text_len, cfg.text_dim)).astype(np.float32)
    ctx3 = rng.normal(0.0, 0.5, size=(1, cfg.text_len, cfg.text_dim)).astype(np.float32)
    ckv1 = eager_m.encode_cross_kv(ctx1)
    ckv2 = eager_m.encode_cross_kv(ctx2)
    concat_kv = [(mx.concatenate([k1, k2], axis=2), mx.concatenate([v1, v2], axis=2)) for (k1, v1), (k2, v2) in zip(ckv1, ckv2)]

    def _mask(alpha: float) -> mx.array:
        return mx.concatenate(
            [
                mx.full((1, 1, 1, cfg.text_len), math.log(1.0 - alpha), dtype=eager_m.compute_dtype),
                mx.full((1, 1, 1, cfg.text_len), math.log(alpha), dtype=eager_m.compute_dtype),
            ],
            axis=-1,
        )

    x_in = mx.array(rng.normal(0.0, 0.5, size=(1, 16, 3, 8, 8)).astype(np.float32))
    out1, _ = eager_m.forward_block(x_in, 500.0, cross_kv_cache=ckv1, kv_cache=None, is_cache_update=False)
    out2, _ = eager_m.forward_block(x_in, 500.0, cross_kv_cache=ckv2, kv_cache=None, is_cache_update=False)
    out_m0, _ = eager_m.forward_block(x_in, 500.0, cross_kv_cache=concat_kv, cross_mask=_mask(1e-4), kv_cache=None, is_cache_update=False)
    out_m1, _ = eager_m.forward_block(x_in, 500.0, cross_kv_cache=concat_kv, cross_mask=_mask(1.0 - 1e-4), kv_cache=None, is_cache_update=False)
    out_mid_eager, _ = eager_m.forward_block(x_in, 500.0, cross_kv_cache=concat_kv, cross_mask=_mask(0.5), kv_cache=None, is_cache_update=False)
    out_mid_comp, _ = comp_m.forward_block(x_in, 500.0, cross_kv_cache=concat_kv, cross_mask=_mask(0.5), kv_cache=None, is_cache_update=False)
    mx.eval(out1, out2, out_m0, out_m1, out_mid_eager, out_mid_comp)
    assert np.allclose(np.array(out_m0), np.array(out1), atol=2e-2)
    assert np.allclose(np.array(out_m1), np.array(out2), atol=2e-2)
    assert np.allclose(np.array(out_mid_eager), np.array(out_mid_comp), atol=1e-3)

    orig_encode = cwm._encode_prompt_umt5
    ctx_map = {"p1": ctx1, "p2": ctx2, "p3": ctx3}
    cwm._encode_prompt_umt5 = lambda **kw: (ctx_map[kw["prompt"]], True)
    try:
        st = CausalWanMlxStreamer(
            prompt="p1", height=64, width=64, seed=7, sink_frames=3, max_kv_frames=12, model=eager_m
        )
        _, i0 = st.step_block()
        assert i0["steer_alpha"] == 1.0 and i0["steer_progress"] == "" and st.frame_offset == 3

        _, i1 = st.step_block(prompt="p2", transition_blocks=3)
        assert i1["steer_alpha"] == pytest.approx(0.6, abs=1e-3)
        assert i1["steer_progress"] == "1/3"
        assert st.frame_offset == 4  # 1 recache frame + 3 block frames
        assert st._cross_kv_concat is not None and st._cross_kv_concat[0][0].shape[2] == 2 * cfg.text_len

        _, i2 = st.step_block()
        assert i2["steer_alpha"] == pytest.approx(0.85, abs=1e-3)
        assert i2["steer_progress"] == "2/3"
        assert st.frame_offset == 7  # continuous rolling KV across transition

        _, i3 = st.step_block()
        assert i3["steer_alpha"] == 1.0
        assert i3["steer_progress"] == "3/3"
        assert st._cross_kv_concat is None
        assert st.frame_offset == 10

        _, i4 = st.step_block()
        assert i4["steer_alpha"] == 1.0
        assert i4["steer_progress"] == ""
        assert st.frame_offset == 13

        # Re-steer mid-transition: never concatenates onto 2*L_ctx
        _, j1 = st.step_block(prompt="p1", transition_blocks=3)
        assert j1["steer_progress"] == "1/3"
        _, j2 = st.step_block(prompt="p3", transition_blocks=2)
        assert j2["steer_progress"] == "1/2"
        assert st._cross_kv_concat is not None and st._cross_kv_concat[0][0].shape[2] == 2 * cfg.text_len
    finally:
        cwm._encode_prompt_umt5 = orig_encode

    if (LIGHTVAE_CACHE_DIR / "lighttaew2_1_v2.safetensors").is_file():
        rt = _RuntimeState(tmp_path)
        rt.live_state["active"] = True
        resp = rt.steer_live("next", transition_blocks=3)
        assert resp["transition_blocks"] == 3
        assert rt.live_state["pending_transition_blocks"] == 3


def test_mlx_decoder_save_and_load_state_isolation():
    tae = TaehvMlxDecoder.__new__(TaehvMlxDecoder)
    tae.reset_state()
    tok_a = object()
    tok_b = object()
    tae._mem[3] = tok_a
    tae._emitted_raw_frames = 4
    state_a = tae.save_state()

    tae.load_state(None)
    assert tae._mem == {} and tae._emitted_raw_frames == 0
    tae._mem[3] = tok_b
    tae._emitted_raw_frames = 8
    state_b = tae.save_state()

    tae.load_state(state_a)
    assert tae._mem[3] is tok_a and tae._emitted_raw_frames == 4
    # Mutating after load_state must not corrupt saved snapshot state_a
    tae._mem[3] = object()
    tae.load_state(state_a)
    assert tae._mem[3] is tok_a

    tae.load_state(state_b)
    assert tae._mem[3] is tok_b and tae._emitted_raw_frames == 8

    lvae = LightVaeMlxDecoder.__new__(LightVaeMlxDecoder)
    lvae._n_cache_slots = 32
    lvae.reset_state()
    lvae._feat_cache[0] = tok_a
    lvae._feat_cache[31] = "Rep"
    lv_a = lvae.save_state()

    lvae.load_state(None)
    assert all(slot is None for slot in lvae._feat_cache)
    lvae._feat_cache[0] = tok_b
    lv_b = lvae.save_state()

    lvae.load_state(lv_a)
    assert lvae._feat_cache[0] is tok_a and lvae._feat_cache[31] == "Rep"
    lvae.load_state(lv_b)
    assert lvae._feat_cache[0] is tok_b and lvae._feat_cache[31] is None
    with pytest.raises(ValueError):
        lvae.load_state([None] * 4)


def _make_tiny_causal_wan_weights(cfg: CausalWanConfig, seed: int = 31):
    import mlx.core as mx

    rng = np.random.default_rng(seed)

    def _w(shape):
        return mx.array(rng.normal(0.0, 0.05, size=shape).astype(np.float32))

    weights: dict[str, mx.array] = {
        "patch_embedding.weight": _w((cfg.dim, cfg.in_dim * 4)).astype(mx.float16),
        "patch_embedding.bias": _w((cfg.dim,)),
        "text_embedding.0.weight": _w((cfg.dim, cfg.text_dim)),
        "text_embedding.0.bias": _w((cfg.dim,)),
        "text_embedding.2.weight": _w((cfg.dim, cfg.dim)),
        "text_embedding.2.bias": _w((cfg.dim,)),
        "time_embedding.0.weight": _w((cfg.dim, cfg.freq_dim)),
        "time_embedding.0.bias": _w((cfg.dim,)),
        "time_embedding.2.weight": _w((cfg.dim, cfg.dim)),
        "time_embedding.2.bias": _w((cfg.dim,)),
        "time_projection.1.weight": _w((6 * cfg.dim, cfg.dim)),
        "time_projection.1.bias": _w((6 * cfg.dim,)),
        "head.modulation": _w((1, 2, cfg.dim)),
        "head.head.weight": _w((cfg.out_dim * 4, cfg.dim)),
        "head.head.bias": _w((cfg.out_dim * 4,)),
    }
    for i in range(cfg.num_layers):
        pfx = f"blocks.{i}"
        weights[f"{pfx}.modulation"] = _w((1, 6, cfg.dim))
        weights[f"{pfx}.norm3.weight"] = mx.ones((cfg.dim,), dtype=mx.float32)
        weights[f"{pfx}.norm3.bias"] = mx.zeros((cfg.dim,), dtype=mx.float32)
        for mod_name in ("self_attn", "cross_attn"):
            for proj in ("q", "k", "v", "o"):
                weights[f"{pfx}.{mod_name}.{proj}.weight"] = _w((cfg.dim, cfg.dim)).astype(mx.float16)
                weights[f"{pfx}.{mod_name}.{proj}.bias"] = _w((cfg.dim,))
            weights[f"{pfx}.{mod_name}.norm_q.weight"] = mx.ones((cfg.dim,), dtype=mx.float32)
            weights[f"{pfx}.{mod_name}.norm_k.weight"] = mx.ones((cfg.dim,), dtype=mx.float32)
        weights[f"{pfx}.ffn.0.weight"] = _w((cfg.ffn_dim, cfg.dim)).astype(mx.float16)
        weights[f"{pfx}.ffn.0.bias"] = _w((cfg.ffn_dim,))
        weights[f"{pfx}.ffn.2.weight"] = _w((cfg.dim, cfg.ffn_dim)).astype(mx.float16)
        weights[f"{pfx}.ffn.2.bias"] = _w((cfg.dim,))
    return weights


def _reference_concat_forward_block(
    model: CausalWanMlxModel,
    x,
    timestep: float,
    *,
    cross_kv_cache,
    kv_cache,
    start_frame: int = 0,
    is_cache_update: bool = False,
    sink_frames: int = 3,
    max_kv_frames: int = 21,
):
    """Reference concatenation-based forward_block matching the pre-ring-buffer baseline."""
    import mlx.core as mx
    import mlx.nn as nn
    from nmr_live.causal_wan_mlx import _silu, sinusoidal_embedding_1d

    bsz, channels, num_frames, lat_h, lat_w = x.shape
    _, ph, pw = model.cfg.patch_size
    grid_h, grid_w = lat_h // ph, lat_w // pw
    l_frame = grid_h * grid_w
    seq_len = num_frames * l_frame
    n_heads, h_dim = model.cfg.num_heads, model.cfg.head_dim
    scale = float(h_dim) ** -0.5

    new_kv_cache = [None] * model.cfg.num_layers if kv_cache is None else list(kv_cache)

    xp = x.reshape(bsz, channels, num_frames, grid_h, ph, grid_w, pw)
    xp = xp.transpose(0, 2, 3, 5, 1, 4, 6).reshape(bsz, seq_len, channels * ph * pw)
    hidden = model._linear(xp, "patch_embedding", out_dtype=mx.float32)

    t_arr = mx.full((bsz * num_frames,), float(timestep), dtype=mx.float32)
    t_sin = sinusoidal_embedding_1d(model.cfg.freq_dim, t_arr)
    e_raw = model._linear(_silu(model._linear(t_sin, "time_embedding.0", out_dtype=mx.float32)), "time_embedding.2", out_dtype=mx.float32)
    e_raw = e_raw.reshape(bsz, num_frames, model.cfg.dim)
    e_proj = model._linear(_silu(e_raw), "time_projection.1", out_dtype=mx.float32).reshape(bsz, num_frames, 6, model.cfg.dim)
    cos_half, sin_half = model.build_block_rope(start_frame=start_frame, num_frames=num_frames, grid_h=grid_h, grid_w=grid_w)

    sink_tokens = max(0, int(sink_frames)) * l_frame
    max_tokens = max(num_frames, int(max_kv_frames)) * l_frame

    for idx in range(model.cfg.num_layers):
        past = new_kv_cache[idx]
        k_ch, v_ch = cross_kv_cache[idx]
        pfx = f"blocks.{idx}"
        mod = model._mod_f32[f"{pfx}.modulation"][:, None, :, :] + e_proj
        e0, e1, e2, e3, e4, e5 = (mod[:, :, j : j + 1, :] for j in range(6))

        h_norm1 = mx.fast.layer_norm(hidden, None, None, model.cfg.eps).reshape(bsz, num_frames, l_frame, model.cfg.dim)
        h_sa_in = (h_norm1 * (1.0 + e1) + e0).reshape(bsz, seq_len, model.cfg.dim).astype(model.compute_dtype)
        sa = f"{pfx}.self_attn"
        q = mx.fast.rms_norm(model._linear(h_sa_in, f"{sa}.q", out_dtype=mx.float32), model._norm_f32.get(f"{sa}.norm_q.weight"), model.cfg.eps)
        k = mx.fast.rms_norm(model._linear(h_sa_in, f"{sa}.k", out_dtype=mx.float32), model._norm_f32.get(f"{sa}.norm_k.weight"), model.cfg.eps)
        v = model._linear(h_sa_in, f"{sa}.v", out_dtype=model.compute_dtype)
        q = model._apply_rope(q.reshape(bsz, seq_len, n_heads, h_dim), cos_half, sin_half)
        k = model._apply_rope(k.reshape(bsz, seq_len, n_heads, h_dim), cos_half, sin_half)
        q_h = q.astype(model.compute_dtype).transpose(0, 2, 1, 3)
        k_h = k.astype(model.compute_dtype).transpose(0, 2, 1, 3)
        v_h = v.reshape(bsz, seq_len, n_heads, h_dim).transpose(0, 2, 1, 3)

        if past is not None:
            k_all = mx.concatenate([past[0], k_h], axis=2)
            v_all = mx.concatenate([past[1], v_h], axis=2)
        else:
            k_all, v_all = k_h, v_h

        sa_out = mx.fast.scaled_dot_product_attention(q_h, k_all, v_all, scale=scale, mask=None)
        sa_out = model._linear(sa_out.transpose(0, 2, 1, 3).reshape(bsz, seq_len, model.cfg.dim), f"{sa}.o", out_dtype=mx.float32)
        hidden = (hidden.reshape(bsz, num_frames, l_frame, model.cfg.dim) + sa_out.reshape(bsz, num_frames, l_frame, model.cfg.dim) * e2).reshape(bsz, seq_len, model.cfg.dim)

        ca = f"{pfx}.cross_attn"
        h_norm3 = mx.fast.layer_norm(hidden, model._norm_f32.get(f"{pfx}.norm3.weight"), model._bias_f32.get(f"{pfx}.norm3.bias"), model.cfg.eps).astype(model.compute_dtype)
        q_c = mx.fast.rms_norm(model._linear(h_norm3, f"{ca}.q", out_dtype=mx.float32), model._norm_f32.get(f"{ca}.norm_q.weight"), model.cfg.eps)
        q_ch = q_c.astype(model.compute_dtype).reshape(bsz, seq_len, n_heads, h_dim).transpose(0, 2, 1, 3)
        ca_out = mx.fast.scaled_dot_product_attention(q_ch, k_ch, v_ch, scale=scale, mask=None)
        hidden = hidden + model._linear(ca_out.transpose(0, 2, 1, 3).reshape(bsz, seq_len, model.cfg.dim), f"{ca}.o", out_dtype=mx.float32)

        h_norm2 = mx.fast.layer_norm(hidden, None, None, model.cfg.eps).reshape(bsz, num_frames, l_frame, model.cfg.dim)
        h_ffn_in = (h_norm2 * (1.0 + e4) + e3).reshape(bsz, seq_len, model.cfg.dim).astype(model.compute_dtype)
        ffn_out = model._linear(nn.gelu_approx(model._linear(h_ffn_in, f"{pfx}.ffn.0", out_dtype=model.compute_dtype)), f"{pfx}.ffn.2", out_dtype=mx.float32)
        hidden = (hidden.reshape(bsz, num_frames, l_frame, model.cfg.dim) + ffn_out.reshape(bsz, num_frames, l_frame, model.cfg.dim) * e5).reshape(bsz, seq_len, model.cfg.dim)

        if is_cache_update:
            total_toks = k_all.shape[2]
            if total_toks > max_tokens:
                if sink_tokens > 0 and sink_tokens < max_tokens:
                    tail_len = max_tokens - sink_tokens
                    k_keep = mx.concatenate([k_all[:, :, :sink_tokens, :], k_all[:, :, total_toks - tail_len :, :]], axis=2)
                    v_keep = mx.concatenate([v_all[:, :, :sink_tokens, :], v_all[:, :, total_toks - tail_len :, :]], axis=2)
                else:
                    k_keep = k_all[:, :, total_toks - max_tokens :, :]
                    v_keep = v_all[:, :, total_toks - max_tokens :, :]
                new_kv_cache[idx] = (k_keep, v_keep)
            else:
                new_kv_cache[idx] = (k_all, v_all)

    e_head = model._mod_f32["head.modulation"][:, None, :, :] + e_raw[:, :, None, :]
    h_out = mx.fast.layer_norm(hidden, None, None, model.cfg.eps).reshape(bsz, num_frames, l_frame, model.cfg.dim)
    h_out = (h_out * (1.0 + e_head[:, :, 1:2, :]) + e_head[:, :, 0:1, :]).reshape(bsz, seq_len, model.cfg.dim)
    patches = model._linear(h_out, "head.head", out_dtype=mx.float32).reshape(bsz, num_frames, grid_h, grid_w, ph, pw, model.cfg.out_dim)
    lat = patches.transpose(0, 6, 1, 2, 4, 3, 5).reshape(bsz, model.cfg.out_dim, num_frames, lat_h, lat_w)
    return lat, new_kv_cache


def test_causal_wan_ring_buffer_parity_and_edge_cases():
    mx = pytest.importorskip("mlx.core")
    from nmr_live.causal_wan_mlx import LayerKVCache

    cfg = CausalWanConfig(
        dim=48,
        ffn_dim=96,
        freq_dim=16,
        in_dim=16,
        out_dim=16,
        num_heads=2,
        head_dim=24,
        num_layers=2,
        text_dim=32,
        text_len=6,
        patch_size=(1, 2, 2),
        num_frame_per_block=3,
    )
    weights = _make_tiny_causal_wan_weights(cfg, seed=71)
    eager_model = CausalWanMlxModel(weights=weights, config=cfg, compile_model=False)
    comp_model = CausalWanMlxModel(weights=weights, config=cfg, compile_model=True)

    rng = np.random.default_rng(72)
    ctx = rng.normal(0.0, 0.5, size=(1, cfg.text_len, cfg.text_dim)).astype(np.float32)
    ckv = eager_model.encode_cross_kv(ctx)

    lat_h, lat_w = 8, 8
    l_frame = (lat_h // 2) * (lat_w // 2)

    # 1. Warmup + multi-block eviction + wrap-around + denoising steps (eager & compiled)
    kv_ref = None
    kv_eager = None
    kv_comp = None
    for blk in range(6):
        start_f = blk * 3
        for step_t, is_upd in ((1000.0, False), (500.0, False), (0.0, True)):
            x_in = mx.array(rng.normal(0.0, 0.5, size=(1, 16, 3, lat_h, lat_w)).astype(np.float32))
            prev_state = (kv_eager[0].valid_len, kv_eager[0].ring_cursor) if (kv_eager and kv_eager[0] is not None) else None
            out_ref, kv_ref_next = _reference_concat_forward_block(
                eager_model, x_in, step_t, cross_kv_cache=ckv, kv_cache=kv_ref,
                start_frame=start_f, is_cache_update=is_upd, sink_frames=3, max_kv_frames=9,
            )
            out_e, kv_e_next = eager_model.forward_block(
                x_in, step_t, cross_kv_cache=ckv, kv_cache=kv_eager,
                start_frame=start_f, is_cache_update=is_upd, sink_frames=3, max_kv_frames=9,
            )
            out_c, kv_c_next = comp_model.forward_block(
                x_in, step_t, cross_kv_cache=ckv, kv_cache=kv_comp,
                start_frame=start_f, is_cache_update=is_upd, sink_frames=3, max_kv_frames=9,
            )
            mx.eval(out_ref, out_e, out_c)
            assert np.allclose(np.array(out_e), np.array(out_ref), atol=2e-3), f"eager mismatch blk={blk} upd={is_upd}"
            assert np.allclose(np.array(out_c), np.array(out_ref), atol=2e-3), f"compiled mismatch blk={blk} upd={is_upd}"
            if is_upd:
                kv_ref, kv_eager, kv_comp = kv_ref_next, kv_e_next, kv_c_next
                mx.eval(*[arr for kv in kv_eager if kv is not None for arr in kv])
                mx.eval(*[arr for kv in kv_comp if kv is not None for arr in kv])
            elif prev_state is not None:
                assert (kv_eager[0].valid_len, kv_eager[0].ring_cursor) == prev_state

    # Verify tuple-like container semantics on LayerKVCache
    entry0 = kv_eager[0]
    assert isinstance(entry0, LayerKVCache)
    assert len(entry0) == 2
    assert entry0[0].shape[2] == 9 * l_frame
    assert entry0[-1].shape[2] == 9 * l_frame
    k_view, v_view = entry0
    assert k_view.shape == v_view.shape == (1, cfg.num_heads, 9 * l_frame, cfg.head_dim)
    with pytest.raises(IndexError):
        _ = entry0[2]

    # 2. sink_frames=0 and sink_frames >= max_kv_frames (full-window circular ring)
    for sink_f in (0, 6, 9):
        kv_ref_s = None
        kv_ring_s = None
        for blk in range(5):
            x_in = mx.array(rng.normal(0.0, 0.5, size=(1, 16, 3, lat_h, lat_w)).astype(np.float32))
            out_ref, kv_ref_s = _reference_concat_forward_block(
                eager_model, x_in, 0.0, cross_kv_cache=ckv, kv_cache=kv_ref_s,
                start_frame=blk * 3, is_cache_update=True, sink_frames=sink_f, max_kv_frames=6,
            )
            out_ring, kv_ring_s = eager_model.forward_block(
                x_in, 0.0, cross_kv_cache=ckv, kv_cache=kv_ring_s,
                start_frame=blk * 3, is_cache_update=True, sink_frames=sink_f, max_kv_frames=6,
            )
            mx.eval(out_ref, out_ring)
            assert np.allclose(np.array(out_ring), np.array(out_ref), atol=2e-3), f"sink_f={sink_f} blk={blk}"

    # 3. recache_frames=1 boundary crossing (valid_len < max_tokens < valid_len + seq_len)
    x_rec = mx.array(rng.normal(0.0, 0.5, size=(1, 16, 1, lat_h, lat_w)).astype(np.float32))
    out_r0, kv_ref_rc = _reference_concat_forward_block(
        eager_model, x_rec, 0.0, cross_kv_cache=ckv, kv_cache=None,
        start_frame=0, is_cache_update=True, sink_frames=3, max_kv_frames=8,
    )
    out_e0, kv_e_rc = eager_model.forward_block(
        x_rec, 0.0, cross_kv_cache=ckv, kv_cache=None,
        start_frame=0, is_cache_update=True, sink_frames=3, max_kv_frames=8,
    )
    out_c0, kv_c_rc = comp_model.forward_block(
        x_rec, 0.0, cross_kv_cache=ckv, kv_cache=None,
        start_frame=0, is_cache_update=True, sink_frames=3, max_kv_frames=8,
    )
    mx.eval(out_r0, out_e0, out_c0)
    assert np.allclose(np.array(out_e0), np.array(out_r0), atol=2e-3)
    assert np.allclose(np.array(out_c0), np.array(out_r0), atol=2e-3)
    assert kv_e_rc[0].buf_k.shape[2] >= (8 + 3) * l_frame  # scratch sized for 3-frame blocks

    for blk in range(5):
        start_f = 1 + blk * 3
        x_in = mx.array(rng.normal(0.0, 0.5, size=(1, 16, 3, lat_h, lat_w)).astype(np.float32))
        out_r, kv_ref_rc = _reference_concat_forward_block(
            eager_model, x_in, 0.0, cross_kv_cache=ckv, kv_cache=kv_ref_rc,
            start_frame=start_f, is_cache_update=True, sink_frames=3, max_kv_frames=8,
        )
        out_e, kv_e_rc = eager_model.forward_block(
            x_in, 0.0, cross_kv_cache=ckv, kv_cache=kv_e_rc,
            start_frame=start_f, is_cache_update=True, sink_frames=3, max_kv_frames=8,
        )
        out_c, kv_c_rc = comp_model.forward_block(
            x_in, 0.0, cross_kv_cache=ckv, kv_cache=kv_c_rc,
            start_frame=start_f, is_cache_update=True, sink_frames=3, max_kv_frames=8,
        )
        mx.eval(out_r, out_e, out_c)
        assert np.allclose(np.array(out_e), np.array(out_r), atol=2e-3), f"recache eager blk={blk}"
        assert np.allclose(np.array(out_c), np.array(out_r), atol=2e-3), f"recache compiled blk={blk}"

    # 4. Legacy plain (k, v) tuple input wrapped into LayerKVCache on entry
    x_leg = mx.array(rng.normal(0.0, 0.5, size=(1, 16, 3, lat_h, lat_w)).astype(np.float32))
    out_r_leg, _ = _reference_concat_forward_block(
        eager_model, x_leg, 0.0, cross_kv_cache=ckv, kv_cache=kv_ref,
        start_frame=18, is_cache_update=True, sink_frames=3, max_kv_frames=9,
    )
    out_e_leg, kv_from_tuple = eager_model.forward_block(
        x_leg, 0.0, cross_kv_cache=ckv, kv_cache=kv_ref,
        start_frame=18, is_cache_update=True, sink_frames=3, max_kv_frames=9,
    )
    mx.eval(out_r_leg, out_e_leg)
    assert isinstance(kv_from_tuple[0], LayerKVCache)
    assert np.allclose(np.array(out_e_leg), np.array(out_r_leg), atol=2e-3)

    # 5. Mid-stream increase of max_kv_frames, num_frames, and spatial resolution
    x_grow = mx.array(rng.normal(0.0, 0.5, size=(1, 16, 4, lat_h, lat_w)).astype(np.float32))
    out_r_grow, kv_ref_grow = _reference_concat_forward_block(
        eager_model, x_grow, 0.0, cross_kv_cache=ckv, kv_cache=kv_ref,
        start_frame=18, is_cache_update=True, sink_frames=3, max_kv_frames=14,
    )
    out_e_grow, kv_e_grow = eager_model.forward_block(
        x_grow, 0.0, cross_kv_cache=ckv, kv_cache=kv_eager,
        start_frame=18, is_cache_update=True, sink_frames=3, max_kv_frames=14,
    )
    mx.eval(out_r_grow, out_e_grow)
    assert np.allclose(np.array(out_e_grow), np.array(out_r_grow), atol=2e-3)
    assert kv_e_grow[0][0].shape[2] == 13 * l_frame

    x_hi = mx.array(rng.normal(0.0, 0.5, size=(1, 16, 3, 10, 10)).astype(np.float32))
    out_hi, kv_hi = eager_model.forward_block(
        x_hi, 0.0, cross_kv_cache=ckv, kv_cache=kv_e_grow,
        start_frame=22, is_cache_update=True, sink_frames=3, max_kv_frames=14,
    )
    mx.eval(out_hi)
    assert out_hi.shape == (1, 16, 3, 10, 10)
    assert np.isfinite(np.array(out_hi)).all()
    assert isinstance(kv_hi[0], LayerKVCache)


def test_causal_wan_steady_state_no_kv_concatenate(monkeypatch):
    mx = pytest.importorskip("mlx.core")

    cfg = CausalWanConfig(
        dim=48,
        ffn_dim=96,
        freq_dim=16,
        in_dim=16,
        out_dim=16,
        num_heads=2,
        head_dim=24,
        num_layers=2,
        text_dim=32,
        text_len=6,
        patch_size=(1, 2, 2),
        num_frame_per_block=3,
    )
    weights = _make_tiny_causal_wan_weights(cfg, seed=83)
    rng = np.random.default_rng(84)
    ctx = rng.normal(0.0, 0.5, size=(1, cfg.text_len, cfg.text_dim)).astype(np.float32)

    for compile_flag in (False, True):
        model = CausalWanMlxModel(weights=weights, config=cfg, compile_model=compile_flag)
        ckv = model.encode_cross_kv(ctx)
        kv_cache = None

        # Warm up to steady state (valid_len == max_tokens)
        for blk in range(3):
            x_w = mx.array(rng.normal(0.0, 0.5, size=(1, 16, 3, 8, 8)).astype(np.float32))
            out_w, kv_cache = model.forward_block(
                x_w, 0.0, cross_kv_cache=ckv, kv_cache=kv_cache,
                start_frame=blk * 3, is_cache_update=True, sink_frames=3, max_kv_frames=9,
            )
            mx.eval(out_w, *[arr for kv in kv_cache if kv is not None for arr in kv])

        orig_concat = mx.concatenate
        kv_concat_calls: list[tuple[tuple[int, ...], ...]] = []

        def _spy_concatenate(arrays, axis=0, *args, **kwargs):
            if arrays and getattr(arrays[0], "ndim", 0) == 4 and axis == 2:
                kv_concat_calls.append(tuple(tuple(int(d) for d in a.shape) for a in arrays))
            return orig_concat(arrays, axis=axis, *args, **kwargs)

        monkeypatch.setattr(mx, "concatenate", _spy_concatenate)
        try:
            for blk in range(3, 6):
                for step_t, is_upd in ((1000.0, False), (500.0, False), (0.0, True)):
                    x_s = mx.array(rng.normal(0.0, 0.5, size=(1, 16, 3, 8, 8)).astype(np.float32))
                    out_s, next_kv = model.forward_block(
                        x_s, step_t, cross_kv_cache=ckv, kv_cache=kv_cache,
                        start_frame=blk * 3, is_cache_update=is_upd, sink_frames=3, max_kv_frames=9,
                    )
                    mx.eval(out_s)
                    if is_upd:
                        kv_cache = next_kv
                        mx.eval(*[arr for kv in kv_cache if kv is not None for arr in kv])
        finally:
            monkeypatch.setattr(mx, "concatenate", orig_concat)

        assert kv_concat_calls == [], f"Unexpected KV mx.concatenate calls (compile={compile_flag}): {kv_concat_calls}"


def test_stream_generate_to_nmrl_rgb_decode_opt_in(tmp_path, monkeypatch):
    pytest.importorskip("mlx.core")
    import inspect
    import nmr_live.causal_wan_mlx as cwm

    sig = inspect.signature(cwm.stream_generate_to_nmrl)
    assert sig.parameters["decoder_name"].default is None

    decoder_creations: list[str] = []
    decode_calls = 0

    class _StubDecoder:
        def __init__(self, name: str, *, empty_first_block: bool = False) -> None:
            self.decoder_name = name
            self.empty_first_block = empty_first_block
            self.reset_calls = 0
            self._chunks_seen = 0

        def reset_state(self) -> None:
            self.reset_calls += 1
            self._chunks_seen = 0

        def decode_chunk(self, z_chunk: np.ndarray) -> np.ndarray:
            nonlocal decode_calls
            decode_calls += 1
            idx = self._chunks_seen
            self._chunks_seen += 1
            if self.empty_first_block and idx < 3:
                return np.empty((0, 48, 64, 3), dtype=np.uint8)
            n = 1 if idx == 0 else 4
            return np.full((n, 48, 64, 3), (idx * 23) % 256, dtype=np.uint8)

    empty_first = False

    def _fake_create_decoder(name: str = "lighttae", dtype: str = "float16"):
        decoder_creations.append(name)
        return _StubDecoder(name, empty_first_block=empty_first)

    monkeypatch.setattr(cwm, "CausalWanMlxStreamer", _StubStreamer)
    monkeypatch.setattr(cwm, "create_mlx_decoder", _fake_create_decoder)
    monkeypatch.setattr(cwm, "_encode_prompt_umt5", lambda **kw: (np.zeros((1, 4, 8), dtype=np.float32), True))

    # 1. Default (decoder_name=None, progress_cb=None): zero decoder creation
    lat, pkt, summary = cwm.stream_generate_to_nmrl(
        prompt="p0", num_blocks=2, width=64, height=48, out_nmrl=tmp_path / "default.nmrl"
    )
    assert decoder_creations == [] and decode_calls == 0
    assert lat.shape == (1, 16, 6, 6, 8)
    assert (tmp_path / "default.nmrl").read_bytes() == pkt
    assert len(summary["blocks"]) == 2
    for ev in summary["blocks"]:
        assert ev["decode_s"] == 0.0
        assert ev["rgb_frames_emitted"] == 0
        assert ev["total_rgb_frames"] > 0

    # 2. Explicit decoder_name without progress_cb: still zero decoder creation
    cwm.stream_generate_to_nmrl(prompt="p0", num_blocks=2, width=64, height=48, decoder_name="lighttae")
    assert decoder_creations == [] and decode_calls == 0

    # 3. progress_cb without decoder_name: zero decoder creation, rgb_block is None
    cb_no_dec: list[dict] = []
    cwm.stream_generate_to_nmrl(
        prompt="p0", num_blocks=2, width=64, height=48, decoder_name=None, progress_cb=cb_no_dec.append
    )
    assert decoder_creations == [] and decode_calls == 0
    assert len(cb_no_dec) == 2
    assert all(ev["rgb_block"] is None and ev["rgb_frames_emitted"] == 0 and ev["decode_s"] == 0.0 for ev in cb_no_dec)

    # 4. Both decoder_name and progress_cb: decodes per block, handles empty block -> None
    empty_first = True
    cb_opt_in: list[dict] = []
    lat2, pkt2, summary2 = cwm.stream_generate_to_nmrl(
        prompt="p0",
        num_blocks=2,
        width=64,
        height=48,
        decoder_name="lighttae",
        progress_cb=cb_opt_in.append,
    )
    assert decoder_creations == ["lighttae"]
    assert decode_calls == 6
    assert lat2.shape == (1, 16, 6, 6, 8) and len(pkt2) > 0
    assert len(cb_opt_in) == 2 and len(summary2["blocks"]) == 2
    assert cb_opt_in[0]["rgb_block"] is None
    assert cb_opt_in[0]["rgb_frames_emitted"] == 0
    assert isinstance(cb_opt_in[1]["rgb_block"], np.ndarray)
    assert cb_opt_in[1]["rgb_block"].shape == (12, 48, 64, 3)
    assert cb_opt_in[1]["rgb_frames_emitted"] == 12


def test_cli_stream_single_decode_pass_with_and_without_mp4(tmp_path, monkeypatch, capsys):
    pytest.importorskip("mlx.core")
    import json
    import sys
    import nmr_live.causal_wan_mlx as cwm
    import nmr_live.cli as cli
    import nmr_live.runtime as rt

    counts = {"stream_dec": 0, "runtime_dec": 0, "decode_chunks": 0}
    saved_mp4s: list[tuple[tuple[int, ...], Path, float]] = []

    class _StubDecoder:
        decoder_name = "lighttae"

        def __init__(self) -> None:
            self._first = True

        def reset_state(self) -> None:
            self._first = True

        def decode_chunk(self, z_chunk: np.ndarray) -> np.ndarray:
            counts["decode_chunks"] += 1
            n = 1 if self._first else 4
            self._first = False
            return np.full((n, 48, 64, 3), 100, dtype=np.uint8)

    def _stream_dec_factory(name: str = "lighttae", dtype: str = "float16"):
        counts["stream_dec"] += 1
        return _StubDecoder()

    def _runtime_dec_factory(name: str = "lighttae", dtype: str = "float16"):
        counts["runtime_dec"] += 1
        return _StubDecoder()

    monkeypatch.setattr(cwm, "CausalWanMlxStreamer", _StubStreamer)
    monkeypatch.setattr(cwm, "create_mlx_decoder", _stream_dec_factory)
    monkeypatch.setattr(rt, "create_mlx_decoder", _runtime_dec_factory)
    monkeypatch.setattr(rt, "save_video_mp4", lambda frames, path, fps: saved_mp4s.append((frames.shape, Path(path), float(fps))))

    cases = [
        ("no_mp4", None, "off", None),
        ("mp4_off", tmp_path / "out_off.mp4", "off", (21, 48, 64, 3)),
        ("mp4_fast", tmp_path / "out_fast.mp4", "fast", (21, 96, 128, 3)),
    ]
    for label, mp4_path, enh_mode, expected_shape in cases:
        counts["stream_dec"] = 0
        counts["runtime_dec"] = 0
        counts["decode_chunks"] = 0
        saved_mp4s.clear()

        out_nmrl = tmp_path / f"{label}.nmrl"
        argv = [
            "nmr-live",
            "stream",
            "ocean waves",
            "--blocks",
            "2",
            "--width",
            "64",
            "--height",
            "48",
            "--fps",
            "16",
            "--out",
            str(out_nmrl),
            "--enhance",
            enh_mode,
        ]
        if mp4_path is not None:
            argv += ["--save-mp4", str(mp4_path)]
        monkeypatch.setattr(sys, "argv", argv)
        cli.main()

        stdout = capsys.readouterr().out
        assert "[block 1/2]" in stdout and "[block 2/2]" in stdout
        json_start = stdout.index("{")
        payload = json.loads(stdout[json_start:])
        assert payload["out_resolution"] == [64, 48]
        assert payload["enhance"] == "off"
        assert payload["n_rgb_frames"] == 21
        assert counts["stream_dec"] == 0, f"{label}: stream_generate_to_nmrl should not instantiate decoder"
        assert counts["runtime_dec"] == 1, f"{label}: expected exactly 1 decoder pass in sanity_check"
        assert counts["decode_chunks"] == 7, f"{label}: expected 1 warmup + 6 chunks"
        if expected_shape is None:
            assert saved_mp4s == []
        else:
            assert saved_mp4s == [(expected_shape, mp4_path, 16.0)]


def test_mlx_decoder_save_and_restore_state_parity():
    tae = TaehvMlxDecoder.__new__(TaehvMlxDecoder)
    tae.reset_state()
    tok_a, tok_b = object(), object()
    tae._mem[1] = tok_a
    tae._emitted_raw_frames = 4
    snap_a = tae.save_state()

    tae.restore_state(None)
    assert tae._mem == {} and tae._emitted_raw_frames == 0
    tae._mem[1] = tok_b
    tae._emitted_raw_frames = 8
    snap_b = tae.save_state()

    tae.restore_state(snap_a)
    assert tae._mem[1] is tok_a and tae._emitted_raw_frames == 4
    tae.restore_state(snap_b)
    assert tae._mem[1] is tok_b and tae._emitted_raw_frames == 8

    lvae = LightVaeMlxDecoder.__new__(LightVaeMlxDecoder)
    lvae._n_cache_slots = 32
    lvae.reset_state()
    lvae._feat_cache[0] = tok_a
    lvae._feat_cache[15] = "Rep"
    lv_a = lvae.save_state()

    lvae.restore_state(None)
    assert all(s is None for s in lvae._feat_cache)
    lvae._feat_cache[0] = tok_b
    lv_b = lvae.save_state()

    lvae.restore_state(lv_a)
    assert lvae._feat_cache[0] is tok_a and lvae._feat_cache[15] == "Rep"
    lvae.restore_state(lv_b)
    assert lvae._feat_cache[0] is tok_b and lvae._feat_cache[15] is None


def test_decoder_state_helpers_dispatch_and_shared_identity():
    from nmr_live import _player_streaming, benchmarks, decoders_mlx, player
    from nmr_live.decoders_mlx import _load_decoder_state, _save_decoder_state

    assert benchmarks._save_decoder_state is _save_decoder_state
    assert benchmarks._load_decoder_state is _load_decoder_state
    assert _player_streaming._save_decoder_state is _save_decoder_state
    assert _player_streaming._load_decoder_state is _load_decoder_state
    assert player._save_decoder_state is _save_decoder_state
    assert player._load_decoder_state is _load_decoder_state

    class _NoSaveDecoder:
        def __init__(self) -> None:
            self.events: list[tuple[str, object]] = []

        def reset_state(self) -> None:
            self.events.append(("reset", None))

    no_save = _NoSaveDecoder()
    assert _save_decoder_state(no_save) is None
    _load_decoder_state(no_save, None)
    assert no_save.events == [("reset", None)]

    class _RestoreAndLoadDecoder:
        def __init__(self) -> None:
            self.events: list[tuple[str, object]] = []

        def save_state(self) -> str:
            return "snap-restore"

        def reset_state(self) -> None:
            self.events.append(("reset", None))

        def restore_state(self, state: object) -> None:
            self.events.append(("restore", state))

        def load_state(self, state: object) -> None:
            self.events.append(("load", state))

    both = _RestoreAndLoadDecoder()
    saved = _save_decoder_state(both)
    assert saved == "snap-restore"
    _load_decoder_state(both, saved)
    _load_decoder_state(both, None)
    assert both.events == [("restore", "snap-restore"), ("reset", None)]

    class _LoadOnlyDecoder:
        def __init__(self) -> None:
            self.events: list[tuple[str, object]] = []

        def save_state(self) -> str:
            return "snap-load"

        def reset_state(self) -> None:
            self.events.append(("reset", None))

        def load_state(self, state: object) -> None:
            self.events.append(("load", state))

    load_only = _LoadOnlyDecoder()
    saved_load = _save_decoder_state(load_only)
    assert saved_load == "snap-load"
    _load_decoder_state(load_only, saved_load)
    _load_decoder_state(load_only, None)
    assert load_only.events == [("load", "snap-load"), ("reset", None)]

    assert decoders_mlx._save_decoder_state is _save_decoder_state


def test_slice_lighttae_tgrow_weight_helper():
    from nmr_live.decoders_mlx import _LIGHTTAE_TGROW_STRIDES, _slice_lighttae_tgrow_weight

    for key, stride in _LIGHTTAE_TGROW_STRIDES.items():
        oversized = np.arange(stride * 2 * 4, dtype=np.float32).reshape(stride * 2, 4, 1, 1)
        sliced = _slice_lighttae_tgrow_weight(key, oversized)
        assert sliced.shape == (stride, 4, 1, 1)
        assert np.array_equal(sliced, oversized[-stride:])

        exact = np.arange(stride * 4, dtype=np.float32).reshape(stride, 4, 1, 1)
        assert _slice_lighttae_tgrow_weight(key, exact) is exact

        smaller = np.arange((stride // 2) * 4, dtype=np.float32).reshape(stride // 2, 4, 1, 1)
        assert _slice_lighttae_tgrow_weight(key, smaller) is smaller

    other = np.arange(512 * 4, dtype=np.float32).reshape(512, 4, 1, 1)
    assert _slice_lighttae_tgrow_weight("decoder.0.weight", other) is other


def test_causal_wan_sparse_attention_window_radial_ring_wrap_and_compile():
    mx = pytest.importorskip("mlx.core")
    from nmr_live.causal_wan_mlx import (
        LayerKVCache,
        SparseAttnConfig,
        _select_sparse_kv_from_cache,
        normalize_sparse_attn,
    )

    # 1. Config normalization & layer gating
    assert normalize_sparse_attn(None).mode == "none"
    assert normalize_sparse_attn(False).mode == "none"
    assert normalize_sparse_attn(True).mode == "radial"
    assert normalize_sparse_attn("window").mode == "window"
    assert normalize_sparse_attn("radial").mode == "radial"
    with pytest.raises(ValueError):
        normalize_sparse_attn("invalid_mode")
    with pytest.raises(TypeError):
        normalize_sparse_attn(123)  # type: ignore[arg-type]

    cfg_rad = SparseAttnConfig(mode="radial", keep_dense_first_last=True)
    assert cfg_rad.is_layer_sparse(0, 30) is False
    assert cfg_rad.is_layer_sparse(1, 30) is True
    assert cfg_rad.is_layer_sparse(28, 30) is True
    assert cfg_rad.is_layer_sparse(29, 30) is False

    # 2. Exact sink preservation & chronological ring-wrap selection in _select_sparse_kv_from_cache
    grid_h, grid_w = 8, 8
    l_frame = grid_h * grid_w
    sink_f, max_f, blk_f = 3, 18, 3
    cache = LayerKVCache.allocate(
        bsz=1,
        num_heads=2,
        head_dim=8,
        max_tokens=max_f * l_frame,
        scratch_tokens=blk_f * l_frame,
        sink_tokens=sink_f * l_frame,
        dtype=mx.float32,
    )
    # Push 8 blocks (24 frames > max_f=18) so ring wraps twice; tag each frame by its global frame index
    for blk in range(8):
        frames_vals = []
        for f_off in range(blk_f):
            f_id = blk * blk_f + f_off
            frames_vals.append(mx.full((1, 2, l_frame, 8), float(f_id), dtype=mx.float32))
        blk_k = mx.concatenate(frames_vals, axis=2)
        end_len = cache.valid_len + blk_f * l_frame
        cache.buf_k[:, :, cache.valid_len:end_len, :] = blk_k
        cache.buf_v[:, :, cache.valid_len:end_len, :] = blk_k
        cache.commit(blk_f * l_frame)

    assert cache.valid_len == max_f * l_frame
    assert cache.ring_cursor > 0
    cur_k = mx.full((1, 2, blk_f * l_frame, 8), 99.0, dtype=mx.float32)

    # Windowed mode: keeps exact Block-0 sinks [0,1,2] + 6 newest frames [18..23] + cur [99]
    win_cfg = SparseAttnConfig(mode="window", window_frames=6)
    kw, vw = _select_sparse_kv_from_cache(
        cache.buf_k,
        cache.buf_v,
        cur_k,
        cur_k,
        valid_len=cache.valid_len,
        sink_tokens=cache.sink_tokens,
        max_tokens=cache.max_tokens,
        ring_cursor=cache.ring_cursor,
        grid_h=grid_h,
        grid_w=grid_w,
        sparse_cfg=win_cfg,
    )
    mx.eval(kw, vw)
    assert kw.shape == (1, 2, (sink_f + 6 + blk_f) * l_frame, 8)
    frame_ids = [int(round(float(kw[0, 0, i * l_frame, 0]))) for i in range(sink_f + 6 + blk_f)]
    assert frame_ids == [0, 1, 2, 18, 19, 20, 21, 22, 23, 99, 99, 99]

    # Radial mode: sinks(3 @ 64) + far(6 @ 4) + mid(6 @ 16) + near(3 @ 64) + cur(3 @ 64)
    rad_cfg = SparseAttnConfig(mode="radial", radial_local_frames=3, radial_mid_frames=6)
    kr, vr = _select_sparse_kv_from_cache(
        cache.buf_k,
        cache.buf_v,
        cur_k,
        cur_k,
        valid_len=cache.valid_len,
        sink_tokens=cache.sink_tokens,
        max_tokens=cache.max_tokens,
        ring_cursor=cache.ring_cursor,
        grid_h=grid_h,
        grid_w=grid_w,
        sparse_cfg=rad_cfg,
    )
    mx.eval(kr, vr)
    expected_rad_toks = sink_f * 64 + 6 * 4 + 6 * 16 + 3 * 64 + blk_f * 64
    assert kr.shape == (1, 2, expected_rad_toks, 8)
    # First 3 frames remain exact Block-0 sinks [0, 1, 2]
    assert [int(round(float(kr[0, 0, i * l_frame, 0]))) for i in range(3)] == [0, 1, 2]
    # Last 3 frames remain exact current block [99, 99, 99]
    assert int(round(float(kr[0, 0, -1, 0]))) == 99

    # 3. End-to-end 4-layer CausalWanMlxModel parity (eager vs compiled, dense vs window vs radial)
    cfg = CausalWanConfig(
        dim=48,
        ffn_dim=96,
        freq_dim=16,
        in_dim=16,
        out_dim=16,
        num_heads=2,
        head_dim=24,
        num_layers=4,
        text_dim=32,
        text_len=4,
        patch_size=(1, 2, 2),
        num_frame_per_block=3,
    )
    rng = np.random.default_rng(202631)

    def _w(shape):
        return mx.array(rng.normal(0.0, 0.05, size=shape).astype(np.float32))

    weights: dict[str, mx.array] = {
        "patch_embedding.weight": _w((cfg.dim, cfg.in_dim * 4)).astype(mx.float16),
        "patch_embedding.bias": _w((cfg.dim,)),
        "text_embedding.0.weight": _w((cfg.dim, cfg.text_dim)),
        "text_embedding.0.bias": _w((cfg.dim,)),
        "text_embedding.2.weight": _w((cfg.dim, cfg.dim)),
        "text_embedding.2.bias": _w((cfg.dim,)),
        "time_embedding.0.weight": _w((cfg.dim, cfg.freq_dim)),
        "time_embedding.0.bias": _w((cfg.dim,)),
        "time_embedding.2.weight": _w((cfg.dim, cfg.dim)),
        "time_embedding.2.bias": _w((cfg.dim,)),
        "time_projection.1.weight": _w((6 * cfg.dim, cfg.dim)),
        "time_projection.1.bias": _w((6 * cfg.dim,)),
        "head.modulation": _w((1, 2, cfg.dim)),
        "head.head.weight": _w((cfg.out_dim * 4, cfg.dim)),
        "head.head.bias": _w((cfg.out_dim * 4,)),
    }
    for i in range(cfg.num_layers):
        pfx = f"blocks.{i}"
        weights[f"{pfx}.modulation"] = _w((1, 6, cfg.dim))
        weights[f"{pfx}.norm3.weight"] = mx.ones((cfg.dim,), dtype=mx.float32)
        weights[f"{pfx}.norm3.bias"] = mx.zeros((cfg.dim,), dtype=mx.float32)
        for mod_name in ("self_attn", "cross_attn"):
            for proj in ("q", "k", "v", "o"):
                weights[f"{pfx}.{mod_name}.{proj}.weight"] = _w((cfg.dim, cfg.dim)).astype(mx.float16)
                weights[f"{pfx}.{mod_name}.{proj}.bias"] = _w((cfg.dim,))
            weights[f"{pfx}.{mod_name}.norm_q.weight"] = mx.ones((cfg.dim,), dtype=mx.float32)
            weights[f"{pfx}.{mod_name}.norm_k.weight"] = mx.ones((cfg.dim,), dtype=mx.float32)
        weights[f"{pfx}.ffn.0.weight"] = _w((cfg.ffn_dim, cfg.dim)).astype(mx.float16)
        weights[f"{pfx}.ffn.0.bias"] = _w((cfg.ffn_dim,))
        weights[f"{pfx}.ffn.2.weight"] = _w((cfg.dim, cfg.ffn_dim)).astype(mx.float16)
        weights[f"{pfx}.ffn.2.bias"] = _w((cfg.dim,))

    eager_m = CausalWanMlxModel(weights=weights, config=cfg, compile_model=False)
    comp_m = CausalWanMlxModel(weights=weights, config=cfg, compile_model=True)
    ckv = eager_m.encode_cross_kv(rng.normal(0.0, 0.4, size=(1, cfg.text_len, cfg.text_dim)).astype(np.float32))
    blocks_in = [
        mx.array(rng.normal(0.0, 0.5, size=(1, 16, 3, 16, 16)).astype(np.float32))
        for _ in range(5)
    ]

    for mode in ("window", "radial"):
        kv_e = None
        kv_c = None
        for b_idx, x_in in enumerate(blocks_in):
            out_e, kv_e = eager_m.forward_block(
                x_in,
                500.0,
                cross_kv_cache=ckv,
                kv_cache=kv_e,
                start_frame=b_idx * 3,
                is_cache_update=True,
                sink_frames=3,
                max_kv_frames=12,
                sparse_attn=mode,
            )
            out_c, kv_c = comp_m.forward_block(
                x_in,
                500.0,
                cross_kv_cache=ckv,
                kv_cache=kv_c,
                start_frame=b_idx * 3,
                is_cache_update=True,
                sink_frames=3,
                max_kv_frames=12,
                sparse_attn=mode,
            )
            mx.eval(out_e, out_c)
            assert np.all(np.isfinite(np.array(out_e)))
            assert np.allclose(np.array(out_e), np.array(out_c), atol=1e-3, rtol=1e-3), (
                f"Compiled vs eager mismatch for sparse_attn={mode} at block {b_idx}"
            )


