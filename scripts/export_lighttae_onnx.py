"""Export the causal, decoder-only LightTAE v2 step used by the static player."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nmr_live import unpack_nmrl
from nmr_live.decoders_mlx import (
    LIGHTTAEW2_1_V2_SHA256, WAN21_LATENTS_MEAN, WAN21_LATENTS_STD,
    TaehvMlxDecoder, _verify_sha256,
)
from nmr_live.paths import LIGHTVAE_CACHE_DIR

WEIGHTS = LIGHTVAE_CACHE_DIR / "lighttaew2_1_v2.safetensors"
MODEL = ROOT / "web/build/lighttae_v2_fp16.onnx"
STATES = [f"mem_{i}" for i in range(9)]


def initial_state(h, w):
    return {name: np.zeros((1, 256 // s, h*s, w*s), np.float16)
            for name, s in zip(STATES, (1, 1, 1, 2, 2, 2, 4, 4, 4))}


class LightTAE(nn.Module):
    def __init__(self, path):
        super().__init__()
        self.register_buffer("mean", torch.from_numpy(WAN21_LATENTS_MEAN).view(1, 16, 1, 1))
        self.register_buffer("std", torch.from_numpy(WAN21_LATENTS_STD).view(1, 16, 1, 1))
        self.layers = nn.ModuleDict()
        with safe_open(path, framework="pt") as f:
            for key in f.keys():
                if not key.startswith("decoder.") or not key.endswith(".weight"):
                    continue
                name = key[8:-7]
                weight = f.get_tensor(key).half()
                if name == "7.conv":
                    weight = weight[-256:]
                cout, cin, k, _ = weight.shape
                bias = key[:-6] + "bias"
                layer = nn.Conv2d(cin, cout, k, padding=k // 2, bias=False, device="meta")
                layer.weight = nn.Parameter(weight, requires_grad=False)
                if bias in f.keys():
                    layer.bias = nn.Parameter(f.get_tensor(bias).half(), requires_grad=False)
                self.layers[name.replace(".", "_")] = layer

    def forward(self, z, *memory):
        states = list(memory)

        def blocks(x, first, offset):
            for i in range(3):
                idx = offset + i
                prefix = f"{first+i}_conv_"
                h = torch.cat((x, states[idx]), dim=1)
                states[idx] = x
                h = F.relu(self.layers[prefix+"0"](h))
                h = F.relu(self.layers[prefix+"2"](h))
                x = F.relu(x + self.layers[prefix+"4"](h))
            return x

        # A pointwise TGrow commutes with nearest upsampling. Split before
        # resizing to avoid materializing a [4,64,480,832] feature map.
        def grow(x, layer, width):
            return [F.interpolate(frame, scale_factor=2, mode="nearest")
                    for frame in self.layers[layer](x).split(width, dim=1)]

        x = (z * self.std + self.mean).half()
        x = F.relu(self.layers["1"](torch.tanh(x / 3.) * 3.))
        x = grow(blocks(x, 3, 0), "7_conv", 256)[0]
        x = blocks(self.layers["8"](x), 9, 3)
        frames = []
        # The second substep consumes the first substep's new states 6..8.
        for f in grow(x, "13_conv", 128):
            h = blocks(self.layers["14"](f), 15, 6)
            for frame in grow(h, "19_conv", 64):
                tail = F.relu(self.layers["20"](frame))
                frames.append(self.layers["22"](tail))
        rgb = torch.cat(frames, dim=0).clamp(0, 1).half()
        return (rgb, *states)


def export(path):
    model = LightTAE(WEIGHTS).eval()
    h, w = 4, 6
    args = (torch.zeros(1, 16, h, w), *(torch.from_numpy(m) for m in initial_state(h, w).values()))
    inputs = ["z", *STATES]
    outputs = ["rgb", *("new_" + name for name in STATES)]
    axes = {}
    for names, scales in ((inputs, [1,1,1,1,2,2,2,4,4,4]), (outputs, [8,1,1,1,2,2,2,4,4,4])):
        for name, s in zip(names, scales):
            axes[name] = {2: f"h{s}", 3: f"w{s}"}
    path.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(model, args, str(path), opset_version=18, input_names=inputs,
                          output_names=outputs, dynamic_axes=axes, dynamo=False, external_data=False)
    graph = onnx.load(path, load_external_data=False)
    graph.doc_string = ("Modified by NMR Live from LightX2V lighttaew2_1_v2.safetensors "
                        "(Apache-2.0). Decoder-only FP16 conversion with explicit causal "
                        "states, Wan denormalization and dynamic ONNX export. See NOTICE.txt.")
    onnx.checker.check_model(graph)
    weights = [t for t in graph.graph.initializer if len(t.dims) == 4 and t.name.endswith("weight")]
    assert weights and all(t.data_type == onnx.TensorProto.FLOAT16 for t in weights)
    rgb_out = next(o for o in graph.graph.output if o.name == "rgb")
    assert rgb_out.type.tensor_type.elem_type == onnx.TensorProto.FLOAT16
    assert not any(t.external_data for t in graph.graph.initializer)
    onnx.save_model(graph, path, save_as_external_data=False)
    print(f"{path}: {path.stat().st_size:,} bytes, {len(weights)} FP16 conv kernels")


def session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def decode_step(runtime, chunk, mem, first):
    rgb, *updates = runtime.run(None, {"z": chunk[None], **mem})
    frames = rgb[3 if first else 0:].astype(np.float32).transpose(0, 2, 3, 1)
    return (frames * 255 + .5).astype(np.uint8), dict(zip(STATES, updates))


def verify(path):
    runtime = session(path)
    for h, w in ((36, 64), (56, 104)):
        out, _ = decode_step(runtime, np.zeros((16, h, w), np.float32), initial_state(h, w), False)
        assert out.shape == (4, h*8, w*8, 3)
    mlx = TaehvMlxDecoder(WEIGHTS, dtype="float16", denormalize=True)
    for stem in ("bioluminescent_waves", "alpine_lake"):
        z, header, _ = unpack_nmrl((ROOT / "assets/demos" / (stem + ".nmrl")).read_bytes())
        mem = initial_state(header.lat_h, header.lat_w)
        mlx.reset_state()
        absolute = squared = count = 0
        for i, chunk in enumerate(z[0].swapaxes(0, 1)):
            chunk = np.ascontiguousarray(chunk)
            actual, mem = decode_step(runtime, chunk, mem, i == 0)
            expected = mlx.decode_chunk(chunk)
            assert actual.shape == expected.shape
            diff = actual.astype(np.float32) - expected
            absolute += np.abs(diff).sum(dtype=np.float64)
            squared += np.square(diff).sum(dtype=np.float64)
            count += diff.size
        mae = absolute / count
        psnr = 10 * np.log10(255**2 * count / max(squared, 1))
        print(f"{stem}: {header.n_chunks} steps, MAE {mae:.5f}/255, PSNR {psnr:.3f} dB")
        assert mae < 1.5 and psnr > 40


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--output", type=Path, default=MODEL)
    options = parser.parse_args()
    _verify_sha256(WEIGHTS, LIGHTTAEW2_1_V2_SHA256, WEIGHTS.name)
    export(options.output)
    if options.verify:
        verify(options.output)
