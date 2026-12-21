"""Export decoder-only LightTAE v2 weights as per-channel INT8 + FP16 scales for native WebGPU."""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nmr_live import unpack_nmrl
from nmr_live.decoders_mlx import (
    LIGHTTAEW2_1_V2_SHA256,
    WAN21_LATENTS_MEAN,
    WAN21_LATENTS_STD,
    TaehvMlxDecoder,
    _verify_sha256,
)
from nmr_live.paths import LIGHTVAE_CACHE_DIR
from scripts.export_lighttae_onnx import _fuse_tgrow_upsample_conv3x3

WEIGHTS = LIGHTVAE_CACHE_DIR / "lighttaew2_1_v2.safetensors"
OUTPUT = ROOT / "web/build/lighttae_v2_int8.bin"

MEMBLOCK_IDS = (3, 4, 5, 9, 10, 11, 15, 16, 17)


def _quantize_per_channel_int8(w_ohwi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-output-channel INT8 quantization matching WGSL unpack4x8snorm.

    unpack4x8snorm maps signed int8 q in [-127, 127] to q / 127.0, so storing
    scale = max(|W[co]|) in FP16 lets WGSL reconstruct w_hat = unpack4x8snorm(q) * scale
    without any division.
    """
    co = w_ohwi.shape[0]
    flat = w_ohwi.astype(np.float32).reshape(co, -1)
    max_abs = np.max(np.abs(flat), axis=1)
    scale_f16 = np.maximum(max_abs, 1e-6).astype("<f2")
    scale_f32 = scale_f16.astype(np.float32)
    q = np.rint((flat / scale_f32[:, None]) * 127.0).clip(-127.0, 127.0).astype(np.int8)
    return np.ascontiguousarray(q.reshape(w_ohwi.shape)), np.ascontiguousarray(scale_f16)


class _PackBuilder:
    def __init__(self) -> None:
        self.tensors: dict[str, dict] = {}
        self.chunks: list[bytes] = []
        self.offset = 0

    def _align16(self) -> None:
        pad = (-self.offset) & 15
        if pad:
            self.chunks.append(b"\x00" * pad)
            self.offset += pad

    def add(self, name: str, arr: np.ndarray, dtype_name: str) -> None:
        self._align16()
        raw = np.ascontiguousarray(arr).tobytes()
        self.tensors[name] = {
            "shape": [int(d) for d in arr.shape],
            "dtype": dtype_name,
            "offset": self.offset,
            "nbytes": len(raw),
        }
        self.chunks.append(raw)
        self.offset += len(raw)

    def finalize(self) -> bytes:
        manifest = {
            "format": "nmr-lighttae-v2-int8",
            "version": 1,
            "sha256": LIGHTTAEW2_1_V2_SHA256,
            "latent_mean": [float(v) for v in WAN21_LATENTS_MEAN],
            "latent_std": [float(v) for v in WAN21_LATENTS_STD],
            "total_tensor_bytes": self.offset,
            "tensors": self.tensors,
        }
        hdr = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
        # Pad header + 4-byte length prefix to 16-byte boundary so tensor offsets
        # remain 16-byte aligned relative to the start of the ArrayBuffer.
        pad = (-(4 + len(hdr))) & 15
        if pad:
            hdr = hdr + b" " * pad
        return struct.pack(">I", len(hdr)) + hdr + b"".join(self.chunks)


def export_int8(output_path: Path = OUTPUT, weights_path: Path = WEIGHTS) -> Path:
    raw: dict[str, torch.Tensor] = {}
    with safe_open(weights_path, framework="pt") as f:
        for key in f.keys():
            if key.startswith("decoder."):
                raw[key[8:]] = f.get_tensor(key).float()

    builder = _PackBuilder()

    def add_conv3_int8(name: str, w_oihw: torch.Tensor, b: torch.Tensor | None) -> None:
        # Store OHWI [Co, 3, 3, Ci] so Ci is contiguous for unpack4x8snorm.
        w_ohwi = w_oihw.permute(0, 2, 3, 1).contiguous().numpy()
        q, scale = _quantize_per_channel_int8(w_ohwi)
        builder.add(f"{name}.q", q, "int8")
        builder.add(f"{name}.scale", scale, "float16")
        if b is not None:
            builder.add(f"{name}.bias", b.numpy().astype("<f2"), "float16")

    # Input stem: decoder.1 (16 -> 256, 3x3, bias)
    add_conv3_int8("1", raw["1.weight"], raw["1.bias"])

    # 9 MemBlocks (27 x 3x3 convolutions)
    for idx in MEMBLOCK_IDS:
        for sub in ("0", "2", "4"):
            key = f"{idx}.conv.{sub}"
            add_conv3_int8(key, raw[f"{key}.weight"], raw[f"{key}.bias"])

    # 3 Folded Polyphase 2x2 Upsample Convs: [4, F*Co, 4, Ci] INT8 + [4, F*Co] FP16 scale
    poly_specs = (
        ("up_7_8", raw["7.conv.weight"][-256:], raw["8.weight"], 1),
        ("up_13_14", raw["13.conv.weight"], raw["14.weight"], 2),
        ("up_19_20", raw["19.conv.weight"], raw["20.weight"], 2),
    )
    for name, w_tgrow, w_conv3, n_frames in poly_specs:
        phases = _fuse_tgrow_upsample_conv3x3(w_tgrow, w_conv3, n_frames)
        # Each phase w has shape [F*Co, Ci, 2, 2] -> transpose to [F*Co, 2, 2, Ci] -> [F*Co, 4, Ci]
        q_list = []
        s_list = []
        for w in phases:
            w_ohwi = w.float().permute(0, 2, 3, 1).contiguous().numpy()
            co, kh, kw, ci = w_ohwi.shape
            w_flat = w_ohwi.reshape(co, kh * kw, ci)
            q, s = _quantize_per_channel_int8(w_flat)
            q_list.append(q)
            s_list.append(s)
        builder.add(f"{name}.q", np.stack(q_list, axis=0), "int8")
        builder.add(f"{name}.scale", np.stack(s_list, axis=0), "float16")

    # Final layer: decoder.22 (64 -> 4 padded RGBA, 3x3, bias) kept in FP16 (~4.6 KB)
    w22 = raw["22.weight"]
    w22_4 = torch.zeros((4, w22.shape[1], 3, 3), dtype=torch.float32)
    w22_4[:3] = w22
    w22_ohwi = w22_4.permute(0, 2, 3, 1).contiguous().numpy().astype("<f2")
    b22_4 = np.zeros((4,), dtype="<f2")
    b22_4[:3] = raw["22.bias"].numpy().astype("<f2")
    b22_4[3] = np.float16(1.0)
    builder.add("22.weight", w22_ohwi, "float16")
    builder.add("22.bias", b22_4, "float16")

    blob = builder.finalize()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(blob)
    print(f"{output_path}: {len(blob):,} bytes ({len(blob) / (1024 * 1024):.2f} MiB)")
    return output_path


def load_int8_bundle(path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    data = path.read_bytes()
    hdr_len = struct.unpack(">I", data[:4])[0]
    manifest = json.loads(data[4 : 4 + hdr_len].decode("utf-8"))
    base = 4 + hdr_len
    dtype_map = {"int8": np.int8, "float16": "<f2", "float32": "<f4"}
    tensors: dict[str, np.ndarray] = {}
    for name, meta in manifest["tensors"].items():
        off = base + meta["offset"]
        nbytes = meta["nbytes"]
        arr = np.frombuffer(data, dtype=dtype_map[meta["dtype"]], count=nbytes // np.dtype(dtype_map[meta["dtype"]]).itemsize, offset=off)
        tensors[name] = arr.reshape(meta["shape"]).copy()
    return manifest, tensors


def verify_int8(output_path: Path = OUTPUT, weights_path: Path = WEIGHTS) -> None:
    manifest, tensors = load_int8_bundle(output_path)

    def dequant_conv3(name: str) -> tuple[torch.Tensor, torch.Tensor | None]:
        q = tensors[f"{name}.q"].astype(np.float32) / 127.0
        s = tensors[f"{name}.scale"].astype(np.float32)
        w = q * s[:, None, None, None]  # [Co, 3, 3, Ci]
        w_oihw = torch.from_numpy(w).permute(0, 3, 1, 2).contiguous().half()
        b_key = f"{name}.bias"
        b = torch.from_numpy(tensors[b_key].astype(np.float32)).half() if b_key in tensors else None
        return w_oihw, b

    def dequant_poly(name: str) -> list[torch.Tensor]:
        q = tensors[f"{name}.q"].astype(np.float32) / 127.0  # [4, F*Co, 4, Ci]
        s = tensors[f"{name}.scale"].astype(np.float32)       # [4, F*Co]
        w = q * s[:, :, None, None]
        out = []
        for p in range(4):
            co, _, ci = w[p].shape
            wp = w[p].reshape(co, 2, 2, ci)
            out.append(torch.from_numpy(wp).permute(0, 3, 1, 2).contiguous().half())
        return out

    conv3s = {"1": dequant_conv3("1")}
    for idx in MEMBLOCK_IDS:
        for sub in ("0", "2", "4"):
            k = f"{idx}.conv.{sub}"
            conv3s[k] = dequant_conv3(k)
    w22 = torch.from_numpy(tensors["22.weight"].astype(np.float32)).permute(0, 3, 1, 2).contiguous().half()
    b22 = torch.from_numpy(tensors["22.bias"].astype(np.float32)).half()
    conv3s["22"] = (w22, b22)

    up78 = dequant_poly("up_7_8")
    up1314 = dequant_poly("up_13_14")
    up1920 = dequant_poly("up_19_20")

    def c3(x: torch.Tensor, name: str) -> torch.Tensor:
        w, b = conv3s[name]
        return F.conv2d(x.float(), w.float(), b.float() if b is not None else None, padding=1).half()

    def poly(x: torch.Tensor, ws: list[torch.Tensor], nf: int, co: int, relu: bool = False) -> list[torch.Tensor]:
        pads = [(1, 0, 1, 0), (0, 1, 1, 0), (1, 0, 0, 1), (0, 1, 0, 1)]
        outs = []
        for w, p in zip(ws, pads):
            y = F.conv2d(F.pad(x.float(), p), w.float()).half()
            if relu:
                y = F.relu(y)
            outs.append(y)
        h, w_sz = x.shape[2], x.shape[3]
        res = []
        for fi in range(nf):
            full = torch.empty((1, co, h * 2, w_sz * 2), dtype=torch.float16)
            full[:, :, 0::2, 0::2] = outs[0][:, fi * co : (fi + 1) * co]
            full[:, :, 0::2, 1::2] = outs[1][:, fi * co : (fi + 1) * co]
            full[:, :, 1::2, 0::2] = outs[2][:, fi * co : (fi + 1) * co]
            full[:, :, 1::2, 1::2] = outs[3][:, fi * co : (fi + 1) * co]
            res.append(full)
        return res

    mean = torch.tensor(manifest["latent_mean"], dtype=torch.float32).view(1, 16, 1, 1)
    std = torch.tensor(manifest["latent_std"], dtype=torch.float32).view(1, 16, 1, 1)
    mlx = TaehvMlxDecoder(weights_path, dtype="float16", denormalize=True)

    for stem in ("bioluminescent_waves", "alpine_lake"):
        z, header, _ = unpack_nmrl((ROOT / "assets/demos" / f"{stem}.nmrl").read_bytes())
        h, w_sz = header.lat_h, header.lat_w
        states = [torch.zeros((1, 256 // s, h * s, w_sz * s), dtype=torch.float16) for s in (1, 1, 1, 2, 2, 2, 4, 4, 4)]
        mlx.reset_state()
        abs_e = sq_e = cnt = 0
        for idx, chunk in enumerate(z[0].swapaxes(0, 1)):
            x = (torch.from_numpy(np.ascontiguousarray(chunk))[None] * std + mean).half()
            x = F.relu(c3((torch.tanh(x.float() / 3.0) * 3.0).half(), "1"))

            def run_blocks(inp: torch.Tensor, first: int, off: int) -> torch.Tensor:
                cur = inp
                for i in range(3):
                    cat = torch.cat((cur, states[off + i]), dim=1)
                    states[off + i] = cur
                    hh = F.relu(c3(cat, f"{first + i}.conv.0"))
                    hh = F.relu(c3(hh, f"{first + i}.conv.2"))
                    cur = F.relu(cur + c3(hh, f"{first + i}.conv.4"))
                return cur

            x = poly(run_blocks(x, 3, 0), up78, 1, 128)[0]
            x = run_blocks(x, 9, 3)
            frames = []
            for f1 in poly(x, up1314, 2, 64):
                hh = run_blocks(f1, 15, 6)
                for tail in poly(hh, up1920, 2, 64, relu=True):
                    frames.append(c3(tail, "22"))
            rgb = torch.cat(frames, dim=0).clamp(0, 1).permute(0, 2, 3, 1)[:, :, :, :3].float().numpy()
            rgb = rgb[3 if idx == 0 else 0 :]
            actual = (rgb * 255.0 + 0.5).astype(np.uint8)
            expected = mlx.decode_chunk(np.ascontiguousarray(chunk))
            diff = actual.astype(np.float32) - expected.astype(np.float32)
            abs_e += np.abs(diff).sum(dtype=np.float64)
            sq_e += np.square(diff).sum(dtype=np.float64)
            cnt += diff.size
        mae = abs_e / cnt
        psnr = 10 * np.log10(255**2 * cnt / max(sq_e, 1))
        print(f"INT8 {stem}: {header.n_chunks} steps, MAE {mae:.4f}/255, PSNR {psnr:.2f} dB")
        assert mae < 1.5 and psnr > 45.0, f"INT8 parity gate failed: MAE={mae}, PSNR={psnr}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    _verify_sha256(WEIGHTS, LIGHTTAEW2_1_V2_SHA256, WEIGHTS.name)
    export_int8(args.output)
    if args.verify:
        verify_int8(args.output)
