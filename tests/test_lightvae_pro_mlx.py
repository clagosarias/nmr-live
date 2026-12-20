"""Offline checks for the optional LightVAE-Pro decoder. No network or upstream Python sources required."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from nmr_live.decoders_mlx import (
    LIGHTVAE_PRO_FILE,
    WAN21_LATENTS_MEAN,
    WAN21_LATENTS_STD,
    create_mlx_decoder,
    ensure_lightvae_pro_file,
)
from nmr_live.paths import LIGHTVAE_PRO_CACHE_DIR


@pytest.fixture
def checkpoint() -> Path:
    pytest.importorskip("mlx.core")
    pytest.importorskip("torch")
    if not (LIGHTVAE_PRO_CACHE_DIR / LIGHTVAE_PRO_FILE).is_file():
        pytest.skip("LightVAE-Pro Wan checkpoint not cached")
    return ensure_lightvae_pro_file()


def _torch_reference(path: Path, latents: np.ndarray) -> np.ndarray:
    """Independent whole-video PyTorch graph, with no streaming or MLX packing."""
    import torch
    import torch.nn.functional as F

    from safetensors.torch import load_file

    sd = load_file(path)
    # Reconstruct conventional dense OI(T)HW kernels, independently of
    # MLX's per-frame low-rank algorithm and projected history cache.
    for key in list(sd):
        if not key.endswith(".down.weight"):
            continue
        name = key.removesuffix(".down.weight")
        packed = sd.pop(key)
        c = len(sd[name + ".bias"])
        current = packed[:c]
        if len(packed) == c:
            sd[name + ".weight"] = current
            continue
        up = sd.pop(name + ".up.weight")[:, :, 0, 0]
        prev, older = [torch.einsum("or,rihw->oihw", up, w) for w in packed[c:].chunk(2)]
        sd[name + ".weight"] = torch.stack([older, prev, current - prev - older], dim=2)

    def conv(x, layer):
        w, b = sd[layer + ".weight"], sd[layer + ".bias"]
        pad = w.shape[-1] // 2
        if w.ndim == 5:
            x = F.pad(x, (0, 0, 0, 0, w.shape[2] - 1, 0))
            return F.conv3d(x, w, b, padding=(0, pad, pad))
        # One independent spatial convolution per frame.
        y = F.conv2d(x[0].transpose(0, 1), w, b, padding=pad)
        return y.transpose(0, 1).unsqueeze(0)

    def norm(x, name):
        gamma = sd[name + ".gamma"].reshape(1, -1, 1, 1, 1)
        return F.normalize(x, dim=1) * (x.shape[1] ** 0.5) * gamma

    def block(x, name):
        shortcut = name + ".shortcut"
        skip = conv(x, shortcut) if shortcut + ".weight" in sd else x
        r = name + ".residual."
        x = conv(F.silu(norm(x, r + "0")), r + "2")
        return skip + conv(F.silu(norm(x, r + "3")), r + "6")

    z = latents * WAN21_LATENTS_STD[:, None, None, None] + WAN21_LATENTS_MEAN[:, None, None, None]
    x = conv(conv(torch.from_numpy(z), "conv2"), "decoder.conv1")
    x = block(x, "decoder.middle.0")
    prefix = "decoder.middle.1."
    qkv = conv(norm(x, prefix + "norm"), prefix + "to_qkv")
    q, k, v = qkv.flatten(3).permute(0, 2, 3, 1).chunk(3, dim=-1)
    attn = F.scaled_dot_product_attention(q, k, v).permute(0, 3, 1, 2).reshape_as(x)
    x = x + conv(attn, prefix + "proj")
    x = block(x, "decoder.middle.2")
    for i in range(15):
        name = f"decoder.upsamples.{i}"
        if i not in (3, 7, 11):
            x = block(x, name)
            continue
        if i != 11:
            y = conv(x[:, :, 1:], name + ".time_conv")
            a, b = y.chunk(2, dim=1)
            x = torch.cat([x[:, :, :1], torch.stack([a, b], 3).flatten(2, 3)], dim=2)
        x = conv(F.interpolate(x, scale_factor=(1, 2, 2), mode="nearest"), name + ".resample.1")
    y = conv(F.silu(norm(x, "decoder.head.0")), "decoder.head.2")
    return (y[0].permute(1, 2, 3, 0).clamp(-1, 1) * 0.5 + 0.5).numpy()


def test_lightvae_pro_torch_parity(checkpoint):
    # Cover the full two-frame histories at both temporal upsamplers.
    z = np.random.default_rng(42).standard_normal((1, 16, 5, 6, 9), dtype=np.float32)
    expected = _torch_reference(checkpoint, z)
    dec = create_mlx_decoder("lightvae_pro", dtype="float32")
    actual = dec.decode_video(z, as_uint8=False)
    assert actual.dtype == np.float32
    assert actual.shape == (17, 48, 72, 3)
    assert np.max(np.abs(actual - expected)) < 2e-3


def test_lightvae_pro_long_stream_no_sample_length_reset(checkpoint):
    """Check all 105 frames of the morph using a small spatial crop."""
    from nmr_live.codec import unpack_nmrl
    from nmr_live.paths import DEFAULT_DEMOS_DIR

    z, hdr, _ = unpack_nmrl((DEFAULT_DEMOS_DIR / "morph_alpine_waves.nmrl").read_bytes())
    z = z[..., 28:32, 49:55]
    reference = _torch_reference(checkpoint, z)
    dec = create_mlx_decoder("lightvae_pro", dtype="float32")
    streamed = np.concatenate([dec.decode_chunk(z[0, :, i]) for i in range(z.shape[2])])
    assert len(streamed) == hdr.n_rgb_frames == 105
    assert np.max(np.abs(streamed.astype(np.float32) - reference * 255)) < 0.51
    np.testing.assert_array_equal(streamed, dec.decode_video(z))


@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_lightvae_pro_stream_isolation(checkpoint, dtype):
    rng = np.random.default_rng(37)
    a, b = rng.standard_normal((2, 16, 6, 5, 8), dtype=np.float32)
    dec = create_mlx_decoder("lightvae_pro", dtype=dtype)
    assert dec.decoder_name == "lightvae_pro"
    streams = [a, b]
    expected = [dec.decode_video(z) for z in streams]
    snapshots = [None, None]
    output = [[], []]
    for i in range(a.shape[1]):
        for j, z in enumerate(streams):
            dec.load_state(snapshots[j])
            chunk = dec.decode_chunk(z[:, i] if j else z[None, :, i])
            assert chunk.shape == (4 if i else 1, 40, 64, 3)
            assert chunk.dtype == np.uint8
            output[j].append(chunk)
            snapshots[j] = dec.save_state()
            assert dec.save_state() is snapshots[j]
    for actual, ref in zip(output, expected):
        np.testing.assert_array_equal(np.concatenate(actual), ref)
    dec.load_state(snapshots[0])
    dec.decode_video(b[:, :1])
    assert dec.save_state() is snapshots[0]
    with pytest.raises(ValueError, match="resolution"):
        dec.decode_chunk(a[:, 0, :-1])
    dec.reset_state()
    np.testing.assert_array_equal(dec.decode_chunk(a[:, 0]), expected[0][:1])
    with pytest.raises(ValueError):
        dec.decode_chunk(a[:15, 0])
    with pytest.raises(ValueError):
        dec.decode_video(a[:, :0])


def test_pro_cache_rejects_bad_hash(tmp_path):
    (tmp_path / LIGHTVAE_PRO_FILE).write_bytes(b"partial")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        ensure_lightvae_pro_file(tmp_path)


def test_incomplete_download_never_becomes_a_cached_weight(tmp_path, monkeypatch):
    hub = pytest.importorskip("huggingface_hub")

    def incomplete(*, repo_id, revision, filename, local_dir):
        assert repo_id == "lightx2v/LightVAE" and len(revision) == 40
        assert filename == LIGHTVAE_PRO_FILE
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"truncated")
        return str(path)

    monkeypatch.setattr(hub, "hf_hub_download", incomplete)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        ensure_lightvae_pro_file(tmp_path)
    assert not list(tmp_path.iterdir())


def test_pro_is_opt_in(monkeypatch):
    from nmr_live import setup_models
    from nmr_live.decoders_mlx import DECODER_BACKENDS, DEFAULT_DECODER, ENCODER_BACKENDS

    assert DEFAULT_DECODER == "lighttae"
    assert DECODER_BACKENDS == ("taehv", "lighttae", "lightvae", "lightvae_pro")
    assert "lightvae_pro" not in ENCODER_BACKENDS
    downloads = []
    monkeypatch.setattr(setup_models, "setup_playback_decoders", lambda: None)
    monkeypatch.setattr(setup_models, "setup_enhancer", lambda: None)
    monkeypatch.setattr(setup_models, "ensure_lightvae_pro_file", lambda: downloads.append("pro"))
    setup_models.run_setup(playback_only=True)
    assert not downloads
    setup_models.run_setup(playback_only=True, with_pro=True)
    assert downloads == ["pro"]
