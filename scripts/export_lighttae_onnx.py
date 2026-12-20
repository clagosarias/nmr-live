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
    return {name: np.zeros((1, h * s, w * s, 256 // s), np.float16)
            for name, s in zip(STATES, (1, 1, 1, 2, 2, 2, 4, 4, 4))}


def _fuse_tgrow_upsample_conv3x3(
    w_tgrow: torch.Tensor, w_conv3: torch.Tensor, n_frames: int
) -> list[torch.Tensor]:
    """Fold linear 1x1 TGrow -> 2x nearest upsample -> 3x3 Conv into 4 exact 2x2 polyphase convs.

    Because 2x nearest-neighbor upsampling duplicates each input pixel into a 2x2 block,
    applying a 3x3 conv (padding=1) on the upsampled map is mathematically identical to
    4 phase-shifted 2x2 convs on the low-res input (2.25x fewer FLOPs, zero Resize ops).
    Returns 4 FP16 weight tensors of shape [n_frames * C_out, C_in, 2, 2] for phases
    (dy, dx) in ((0, 0), (0, 1), (1, 0), (1, 1)).
    """
    w1 = w_tgrow.float().squeeze(-1).squeeze(-1)  # [n_frames * C_mid, C_in]
    w3 = w_conv3.float()  # [C_out, C_mid, 3, 3]
    c_out, c_mid, _, _ = w3.shape
    c_in = w1.shape[1]
    assert w1.shape[0] == n_frames * c_mid

    w1_frames = w1.view(n_frames, c_mid, c_in)
    w_eff = torch.einsum("omyx,fmi->foiyx", w3, w1_frames)  # [F, C_out, C_in, 3, 3]

    phases = []
    for dy in (0, 1):
        if dy == 0:
            r0 = w_eff[:, :, :, 0, :]
            r1 = w_eff[:, :, :, 1, :] + w_eff[:, :, :, 2, :]
        else:
            r0 = w_eff[:, :, :, 0, :] + w_eff[:, :, :, 1, :]
            r1 = w_eff[:, :, :, 2, :]
        w_r = torch.stack((r0, r1), dim=3)  # [F, C_out, C_in, 2, 3]
        for dx in (0, 1):
            if dx == 0:
                c0 = w_r[:, :, :, :, 0]
                c1 = w_r[:, :, :, :, 1] + w_r[:, :, :, :, 2]
            else:
                c0 = w_r[:, :, :, :, 0] + w_r[:, :, :, :, 1]
                c1 = w_r[:, :, :, :, 2]
            w_2x2 = torch.stack((c0, c1), dim=4)  # [F, C_out, C_in, 2, 2]
            phases.append(w_2x2.reshape(n_frames * c_out, c_in, 2, 2).half())
    return phases


class _PolyphaseUpsampleConv(nn.Module):
    """Exact 4-phase 2x2 Conv + NHWC spatial interleave replacing TGrow + Resize + 3x3 Conv."""

    def __init__(self, weights_4: list[torch.Tensor], n_frames: int, c_out: int, relu: bool = False):
        super().__init__()
        self.n_frames = n_frames
        self.c_out = c_out
        self.relu = relu
        self.convs = nn.ModuleList()
        for w in weights_4:
            co, ci, kh, kw = w.shape
            conv = nn.Conv2d(ci, co, (kh, kw), padding=0, bias=False, device="meta")
            conv.weight = nn.Parameter(w, requires_grad=False)
            self.convs.append(conv)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        # Asymmetric pads for phases (0,0), (0,1), (1,0), (1,1): (left, right, top, bottom)
        # Folded directly into ONNX Conv.pads post-export so zero Pad ops remain.
        pads = [(1, 0, 1, 0), (0, 1, 1, 0), (1, 0, 0, 1), (0, 1, 0, 1)]
        outs = []
        for conv, p in zip(self.convs, pads):
            y = conv(F.pad(x, p))
            if self.relu:
                y = F.relu(y)
            outs.append(y.permute(0, 2, 3, 1))  # NHWC so ORT cancels adjacent transposes

        y00, y01, y10, y11 = outs
        if self.n_frames == 1:
            row0 = torch.cat((y00.unsqueeze(3), y01.unsqueeze(3)), dim=3).flatten(2, 3)
            row1 = torch.cat((y10.unsqueeze(3), y11.unsqueeze(3)), dim=3).flatten(2, 3)
            full = torch.cat((row0.unsqueeze(2), row1.unsqueeze(2)), dim=2).flatten(1, 2)
            return [full.permute(0, 3, 1, 2)]

        s00 = y00.split(self.c_out, dim=3)
        s01 = y01.split(self.c_out, dim=3)
        s10 = y10.split(self.c_out, dim=3)
        s11 = y11.split(self.c_out, dim=3)
        frames = []
        for f in range(self.n_frames):
            row0 = torch.cat((s00[f].unsqueeze(3), s01[f].unsqueeze(3)), dim=3).flatten(2, 3)
            row1 = torch.cat((s10[f].unsqueeze(3), s11[f].unsqueeze(3)), dim=3).flatten(2, 3)
            full = torch.cat((row0.unsqueeze(2), row1.unsqueeze(2)), dim=2).flatten(1, 2)
            frames.append(full.permute(0, 3, 1, 2))
        return frames


class LightTAE(nn.Module):
    def __init__(self, path):
        super().__init__()
        self.register_buffer("mean", torch.from_numpy(WAN21_LATENTS_MEAN).view(1, 16, 1, 1))
        self.register_buffer("std", torch.from_numpy(WAN21_LATENTS_STD).view(1, 16, 1, 1))
        raw = {}
        with safe_open(path, framework="pt") as f:
            for key in f.keys():
                if key.startswith("decoder."):
                    raw[key[8:]] = f.get_tensor(key)

        self.layers = nn.ModuleDict()
        folded_layers = {"7.conv", "8", "13.conv", "14", "19.conv", "20"}
        for key, tensor in raw.items():
            if not key.endswith(".weight"):
                continue
            name = key[:-7]
            if name in folded_layers:
                continue
            weight = tensor.half()
            bias_key = name + ".bias"
            bias = raw[bias_key].half() if bias_key in raw else None

            if name == "22":
                # Pad 3 -> 4 output channels (RGBA, alpha=1.0) so WebGPU Conv2dMM
                # uses vectorized vec4<f16> kernels instead of scalar 3-channel fallback.
                w4 = torch.zeros((4, weight.shape[1], weight.shape[2], weight.shape[3]), dtype=torch.float16)
                w4[:3] = weight
                weight = w4
                b4 = torch.zeros((4,), dtype=torch.float16)
                if bias is not None:
                    b4[:3] = bias
                b4[3] = 1.0
                bias = b4

            cout, cin, k, _ = weight.shape
            layer = nn.Conv2d(cin, cout, k, padding=k // 2, bias=False, device="meta")
            layer.weight = nn.Parameter(weight, requires_grad=False)
            if bias is not None:
                layer.bias = nn.Parameter(bias, requires_grad=False)
            self.layers[name.replace(".", "_")] = layer

        w7 = raw["7.conv.weight"][-256:]
        self.up_7_8 = _PolyphaseUpsampleConv(
            _fuse_tgrow_upsample_conv3x3(w7, raw["8.weight"], 1), 1, 128, relu=False
        )
        self.up_13_14 = _PolyphaseUpsampleConv(
            _fuse_tgrow_upsample_conv3x3(raw["13.conv.weight"], raw["14.weight"], 2), 2, 64, relu=False
        )
        self.up_19_20 = _PolyphaseUpsampleConv(
            _fuse_tgrow_upsample_conv3x3(raw["19.conv.weight"], raw["20.weight"], 2), 2, 64, relu=True
        )

    def forward(self, z, *memory):
        # mem_0..8 enter and exit in NHWC so ORT WebGPU cancels all layout transposes.
        states = [m.permute(0, 3, 1, 2) for m in memory]

        def blocks(x, first, offset):
            for i in range(3):
                idx = offset + i
                prefix = f"{first+i}_conv_"
                h = torch.cat((x, states[idx]), dim=1)
                states[idx] = x
                h = F.relu(self.layers[prefix + "0"](h))
                h = F.relu(self.layers[prefix + "2"](h))
                x = F.relu(x + self.layers[prefix + "4"](h))
            return x

        x = (z * self.std + self.mean).half()
        x = F.relu(self.layers["1"](torch.tanh(x / 3.0) * 3.0))
        x = self.up_7_8(blocks(x, 3, 0))[0]
        x = blocks(x, 9, 3)

        frames = []
        # The second substep consumes the first substep's new states 6..8.
        for f in self.up_13_14(x):
            h = blocks(f, 15, 6)
            for tail in self.up_19_20(h):
                frames.append(self.layers["22"](tail))

        # Output NHWC RGBA [4, H*8, W*8, 4] FP16 for coalesced WebGPU texture unpack.
        rgb = torch.cat(frames, dim=0).clamp(0, 1).half().permute(0, 2, 3, 1)
        states = [s.permute(0, 2, 3, 1) for s in states]
        return (rgb, *states)


def _fold_polyphase_pads_into_conv(graph: onnx.ModelProto) -> onnx.ModelProto:
    """Fold polyphase F.pad -> Conv nodes directly into Conv.pads and prune dead ops."""
    g = graph.graph
    producers = {out: node for node in g.node for out in node.output}
    phase_pads = {
        "convs.0": [1, 1, 0, 0],
        "convs.1": [1, 0, 0, 1],
        "convs.2": [0, 1, 1, 0],
        "convs.3": [0, 0, 1, 1],
    }

    folded = 0
    for node in g.node:
        if node.op_type != "Conv":
            continue
        pad_node = producers.get(node.input[0])
        if pad_node is None or pad_node.op_type != "Pad":
            continue
        wname = node.input[1]
        matched = next((p for key, p in phase_pads.items() if key in wname), None)
        if matched is None:
            continue
        for attr in node.attribute:
            if attr.name == "pads":
                attr.ints[:] = matched
                break
        node.input[0] = pad_node.input[0]
        folded += 1

    assert folded == 16, f"Expected 16 polyphase Pad nodes to fold into Conv.pads, folded {folded}"

    needed = {o.name for o in g.output}
    queue = list(needed)
    while queue:
        t = queue.pop()
        prod = producers.get(t)
        if prod is None:
            continue
        for inp in prod.input:
            if inp and inp not in needed:
                needed.add(inp)
                queue.append(inp)

    kept = [n for n in g.node if any(o in needed for o in n.output)]
    del g.node[:]
    g.node.extend(kept)
    return graph


def export(path):
    model = LightTAE(WEIGHTS).eval()
    h, w = 4, 6
    args = (torch.zeros(1, 16, h, w), *(torch.from_numpy(m) for m in initial_state(h, w).values()))
    inputs = ["z", *STATES]
    outputs = ["rgb", *("new_" + name for name in STATES)]
    axes = {"z": {2: "h1", 3: "w1"}, "rgb": {1: "h8", 2: "w8"}}
    for name, s in zip(STATES, (1, 1, 1, 2, 2, 2, 4, 4, 4)):
        axes[name] = {1: f"h{s}", 2: f"w{s}"}
        axes["new_" + name] = {1: f"h{s}", 2: f"w{s}"}
    path.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(model, args, str(path), opset_version=18, input_names=inputs,
                          output_names=outputs, dynamic_axes=axes, dynamo=False, external_data=False)
    graph = onnx.load(path, load_external_data=False)
    graph = _fold_polyphase_pads_into_conv(graph)
    graph.doc_string = ("Modified by NMR Live from LightX2V lighttaew2_1_v2.safetensors "
                        "(Apache-2.0). Decoder-only FP16 conversion with explicit NHWC causal "
                        "states, polyphase 2x2 folded upsample+conv, RGBA output padding, "
                        "Wan denormalization and dynamic ONNX export. See NOTICE.txt.")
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
    frames = rgb[3 if first else 0:, :, :, :3].astype(np.float32)
    return (frames * 255 + 0.5).astype(np.uint8), dict(zip(STATES, updates))


def verify(path):
    runtime = session(path)
    for h, w in ((36, 64), (56, 104)):
        out, _ = decode_step(runtime, np.zeros((16, h, w), np.float32), initial_state(h, w), False)
        assert out.shape == (4, h * 8, w * 8, 3)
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
