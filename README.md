# NMR Live

**Generate once. Stream the latents. Render on device.**

NMR Live separates video generation from rendering. It streams *latents*, the model's compact representation of a scene and its motion, to a browser or Mac. Your device turns those latents into pixels, so you can change how a video looks and plays without downloading a new version.

**[Try NMR Live in your browser](https://clagosarias.github.io/nmr-live/)** · [Run locally on Apple Silicon](#run-locally-on-apple-silicon) · [Integrate a generator](#integrate-a-generator)

Open **Alpine Lake**, turn on **2× Slow-Mo**, then adjust the warmth under **Look**. Your browser makes both changes locally. No installation or API key required.

## Embed a video

[Try the browser embed](https://clagosarias.github.io/nmr-live/embed.html) or follow the [SDK quickstart](docs/PLAYER_SDK.md). After [building the static site](web/README.md#build--local-preview), add this to a page next to `site/embed.html`.

```html
<script type="module" src="./src/index.js"></script>
<nmr-video src="./demos/alpine_lake.nmrl" autoplay loop controls
           style="width:100%;max-width:832px;aspect-ratio:832/480"></nmr-video>
```

The player uses WebAssembly to unpack the clip and WebGPU to render it on supported devices. CPU fallback can take several seconds per chunk. The SDK ships with the static site.

## Why stream latents?

Video codecs such as H.264 and AV1 work on images. To use them for generative video, a server first runs a neural decoder to turn the model's output into frames, then compresses those frames for delivery. NMR Live takes the model's output one step earlier.

1. **Generate.** A compatible model produces blocks of video latents.
2. **Stream.** The NMR2 codec compresses each block for immediate delivery or storage in a seekable `.nmrl` file.
3. **Render.** The receiving device unpacks the latents, applies any edits and runs a neural decoder to create the first RGB frames.

The server skips both neural rendering and conventional video encoding. The viewer's device does the rendering, so it can choose a decoder that suits its hardware.

![Conventional streaming decodes latents on the server and sends encoded video. NMR Live sends compressed latents and runs the neural decoder on the client.](docs/nmr-live-vs-legacy.png)

[Compare the two pipelines stage by stage](docs/nmr-live-vs-legacy.md)

## One file, two renderers

A better decoder can improve a video you already have. Both images in the top row come from [the same file](assets/demos/cafe_conversation.nmrl). Compare the sweater texture with the reference at bottom right.

![Four decodes of the same café scene. LightTAE v2 and LightVAE-Pro are on top, with Flash-VAED and the Wan 2.1 reference below.](docs/wan-decoder-comparisons/cafe_conversation.png)

On a Mac mini M4, LightTAE v2 supports real-time playback. LightVAE-Pro trades speed for a closer match to the reference.

| MLX decoder | Throughput | Average PSNR against the Wan 2.1 reference |
|---|---:|---:|
| LightTAE v2 (default) | 22.55 fps | 32.24 dB |
| LightVAE-Pro | 2.68 fps | 38.12 dB |

Pro improved average PSNR by **5.87 dB** in the [six-clip decoder study](docs/wan-decoder-study.md). The hosted player uses LightTAE v2. Local Studio on Apple Silicon supports both decoders through MLX.

## Programmable playback

For slow motion, the player interpolates between successive latent states within a clip. **Scene Morph** uses the same technique across two compatible clips. Try blending **Alpine Lake** into **Bioluminescent Waves** to create this transition without running the generator again.

![The mountain lake gradually gives way to glowing blue waves as the player blends the two clips.](assets/slerp_morph_strip.png)

The player can also adjust warmth and contrast before decoding, then upscale and sharpen the resulting frames. Once the source clips and decoder weights are on the device, these operations need no additional video data.

## Steering a scene as it unfolds

Playback controls change how existing content appears. **Prompt steering changes what the model generates next.**

NMR Live can send each block as the model produces it. Here, a new prompt introduces the northern lights over three blocks while the camera continues across the lake.

![Five blocks from a single generation, starting at sunrise and ending under a midnight aurora.](assets/live_steer_timeline.png)

**Generation is still slower than playback on an M4.** At 512×288, the three-step INT8 generator takes about six seconds to produce 12 frames after startup. At 16 fps, those frames play in 0.75 seconds. A faster server can take over generation while the Mac handles playback.

## Run locally on Apple Silicon

Use Python 3.11 and the macOS command line tools. Start with the [six included clips](assets/demos/) and download only the playback weights.

```bash
git clone https://github.com/clagosarias/nmr-live.git
cd nmr-live
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[mlx,dev]"
nmr-live setup --playback-only
nmr-live play assets/demos
```

Open [local Studio](http://127.0.0.1:8765), choose **Cafe Conversation** and use **Split Compare** with **LightVAE-Pro**. The optional Pro decoder downloads 179 MB on first use. To prefetch it, run `nmr-live setup --playback-only --with-pro`.

### Generate and steer your own clip

Stop the player with Ctrl+C. Full setup downloads and quantizes several gigabytes of model weights and requires the `[gen]` extra (`torch`, `transformers`). This example schedules a prompt change at block index 2 and blends it over three blocks.

```bash
pip install -e ".[mlx,gen]"
nmr-live setup
nmr-live stream "aerial shot over a turquoise alpine lake at sunrise" \
  --steer "2:emerald aurora above the same lake at midnight" \
  --steer-blocks 3 --blocks 6 --precision int8 --steps 3 --out lake.nmrl
nmr-live play lake.nmrl
```

To steer interactively, open **Live Studio**, start a live stream and select **Apply Steer to Next Block** after entering a new prompt.

<details>
<summary>More command-line examples</summary>

```bash
# Audit a stream and measure local decoding speed
nmr-live check assets/demos/live_steered_demo.nmrl

# Blend two existing clips and export the result
nmr-live morph assets/demos/alpine_lake.nmrl assets/demos/bioluminescent_waves.nmrl --out morph.nmrl
nmr-live decode morph.nmrl morph.mp4 --enhance fast

# Import an existing video through the RGB encoder
nmr-live encode input.mp4 --out imported.nmrl
```

Run `nmr-live --help` for all commands or `nmr-live stream --help` for generation options. Set `NMR_CACHE_DIR` to reuse an existing model cache.

</details>

## Integrate a generator

NMR2.5 can pack a base layer and two optional detail layers. A sender can drop detail from a progressive stream without re-encoding. Use `pack_nmrl(..., progressive=True)` and `truncate_nmrl_tier()` for stored clips. See the [wire format](docs/NMR_WIRE_SPEC.md) for the layer layout.

For a local test, [replay a bundled clip](docs/PLAYER_SDK.md#replay-a-local-stream) over HTTP with `nmr-live serve-remote`. Install the core from a source checkout with `python -m pip install -e .` or `python -m pip install -e ".[remote]"` for WebTransport/MoQ. The [Scope integration](integrations/scope/README.md) shows where to pass blocks from a generator.

Connect immediately before neural decoding. The current codec expects **normalized Wan 2.1-compatible latents** with 16 channels.

- **Stored clips.** Use `pack_nmrl` and `unpack_nmrl` to write and read complete files.
- **Live streams.** Pass blocks shaped `[1, 16, T, H/8, W/8]` to `Nmr2LivePacker.push_block`. After packing the first block, send `stream_init_bytes()` once, followed by each chunk in order. Initialize `Nmr2LiveUnpacker` with those first bytes and call `decode_chunk()` as chunks arrive.

See the [NMR2 protocol and runtime architecture](docs/ARCHITECTURE.md) or [build the static WebAssembly and WebGPU player](web/README.md).

## Performance today

The [M4 and CPU benchmarks](docs/BENCHMARKS.md) measure packing, transmission size and playback separately.

| Measurement | Result |
|---|---|
| CPU packing across six clips and five quality tiers | 33.66–70.10 ms pack/block |
| Compressed latents across six clips | 80.0–565.0 kbps (Q1–Q3) |
| Highest quality tier | 768.3–1126.1 kbps (Q5) |
| [Steered lake demo](assets/demos/live_steered_demo.nmrl) at 832×448, Q5 | 897.3 kbps |
| LightTAE v2 playback of that demo on M4 | 21.2 fps native, 16.5 fps with 2× Fast CAS upscaling |

## Where this leads

Imagine watching the lake at sunrise and asking to follow the river downstream. The generator would create the next stretch of the journey while your device continued rendering the scene. You could switch to a more detailed decoder when you replay it later.

Two challenges stand in the way. Generation needs to keep pace with playback, and AV1 and HEVC still deliver higher pixel fidelity per bit in the published comparisons. The [research roadmap](docs/RESEARCH_BACKLOG.md) explores more compact latent representations and learned compression to narrow the bandwidth gap.

## Verification

Run the 211-test suite and compare CPU codec performance with the checked-in baseline.

```bash
pytest -q
python3 scripts/bench_codec_cpu.py --baseline assets/demos/cpu_baseline.json --fail-on-regression
```

With Node.js and Emscripten installed, compare the WebAssembly decoder with the native implementation.

```bash
web/build_wasm.sh
node web/test_wasm_parity.mjs
```

## Acknowledgments & License

NMR Live builds on open-source research and runtimes from the community, including [Wan 2.1](https://huggingface.co/Wan-AI), [LightX2V](https://huggingface.co/lightx2v) (`LightTAE v2` & `LightVAE-Pro`), [Self-Forcing](https://github.com/guandeh17/Self-Forcing), [Apple MLX](https://github.com/ml-explore/mlx), [ONNX Runtime Web](https://onnxruntime.ai/), and [SRVGGNetCompact / Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN). Third-party notices for the static web build are documented in [web/NOTICE.txt](web/NOTICE.txt).

Released under the [Apache-2.0 License](LICENSE).
