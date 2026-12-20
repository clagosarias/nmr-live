# Generative Video Streaming Architecture · Conventional Pixel Codecs vs. NMR Live

Conventional AI video pipelines synthesize latents on the server, run a heavy 3D VAE decoder to materialize RGB pixels, re-encode those pixels with H.264/HEVC/AV1, ship compressed RGB over the network, and decode back to RGB on the client.

**NMR Live** moves the pixel boundary all the way to the client: compressed 16-channel latents travel directly over the wire in a deterministic `.nmrl` container (`NMR2`), allowing the client — whether a **Browser WebGPU + WASM** tab or an **Apple Silicon MLX** device — to unpack, edit, morph, upscale, or hot-swap neural decoders before a single RGB pixel is ever rendered.

![Conventional streaming decodes latents on the server and sends encoded video. NMR Live sends compressed latents and runs the neural decoder on the client.](nmr-live-vs-legacy.png)

The highlighted neural decoder converts latents into RGB frames. In NMR Live, this step happens after the client unpacks the stream.

---

## Stage-by-Stage Pipeline Comparison

**Reference clip:** `live_steered_demo.nmrl` · `832×448` · `57` frames · `16 fps` (`3.56 s` of video). Compression and decompression times below cover the full clip.

```mermaid
flowchart TB
    Z["Generative Video Model (Cloud or Local)<br/>16-channel Wan latent stream"]
    Z -->|Conventional Pixel Path| V
    Z -->|NMR Live Split-Compute| P
    subgraph S["Origin / Server"]
      V["3D VAE → RGB pixels<br/>~1–4 s on GPU (estimate)"] --> H["H.264 · CRF 28<br/>~349 ms"]
      P["NMR2 Latent Packing · Q5<br/>~329 ms · zero RGB decode"]
    end
    H --> A["Network · Compressed RGB<br/>553 kbps · ~197 ms @ 10 Mbps"]
    P --> B["Network · Compressed Latents<br/>897 kbps · ~320 ms @ 10 Mbps"]
    A --> D
    B --> U
    subgraph C["Edge Client (Browser WebGPU or Apple Silicon MLX)"]
      D["H.264 Pixel Decode<br/>~25 ms"] --> X["Display"]
      U["NMR2 Unpack (C99 / WASM SIMD)<br/>~57 ms CPU · <1 ms/chunk WASM"] --> E["Zero-Byte Latent Ops<br/>2× SLERP slow-mo · morph · look"]
      E --> L["Causal Neural Decode → RGB<br/>LightTAE v2: 195 ms TTFF · 21.2 fps (MLX)<br/>or WebGPU FP16 · or LightVAE-Pro (+5.87 dB)"]
      L --> Y["Display (+ optional 2× Fast CAS)"]
    end
    classDef legacy fill:#fff4ea,stroke:#ac4426,color:#53210e
    classDef nmr fill:#e7faf4,stroke:#006956,color:#003a32
    class V,H,A,D,X legacy
    class P,B,U,E,L,Y nmr
```

---

## Why Moving the Pixel Boundary Matters

1. **Zero server-side 3D VAE pixel decode:** The generator emits latents straight into `Nmr2LivePacker`, freeing server GPU memory and avoiding seconds of VAE decoding + pixel re-encoding per clip.
2. **Client-side decoder hot-swapping:** Because the wire format stores semantic latents rather than baked RGB frames, the *same* `.nmrl` stream can be decoded in real time with `LightTAE v2` (`21.2 fps` on M4 MLX or in-browser WebGPU) or replayed with `LightVAE-Pro` (`38.12 dB` vs. the official Wan 2.1 teacher — **+5.87 dB** sharper edges without re-encoding or re-downloading a single wire byte).
3. **Zero-byte client latent operations:** Spherical `2×` slow-motion, multi-scene `SLERP` morphing (`0` diffusion steps), per-channel look/grading, and `2×` sharpening (`Fast CAS` / `Neural SR`) run directly on the client with **0 extra bytes on the wire**.
4. **Streaming mid-stream steering:** Causal block-by-block packing (`Nmr2LivePacker` → `Nmr2LiveUnpacker`) lets a cloud GPU or local runtime redirect the world prompt mid-stream while the client renders chunks progressively.

---

## How to Read the Numbers

- **Origin / Server:** The `NMR2` path skips running the 3D VAE before transmission. The `~1–4 s` GPU VAE estimate is illustrative and was not timed on a datacenter GPU for this clip; both H.264 (`349 ms`) and `NMR2 Q5` (`329 ms`) compression timings come directly from the M4 benchmark suite.
- **Network:** Simulated full-clip transfer over a `10 Mbps` link (`bytes × 8 / 10e6`). On this clip, H.264 CRF 28 is `246,072 B` (`552.6 kbps`) and `NMR2 Q5` Master is `399,565 B` (`897.3 kbps`; dialing `NMR2` to `Q3` drops wire size to `176,554 B` / `396.4 kbps`). These presets are operating points rather than matched-distortion pairs.
- **Client:** The `~57 ms` `NMR2` unpack figure comes from the deterministic CPU baseline (`0.79 ms/chunk` warmed in `61.9 KB` WASM SIMD128). The `195 ms` TTFF measures local Apple Silicon MLX `LightTAE v2` playback with weights loaded, and `21.2 fps` (`~47 ms/frame`) is steady-state throughput. Because stages pipeline chunk-by-chunk, end-to-end latency is lower than the raw sum of full-clip totals.
- **Generation:** In local M4 `512×288` tests, `Self-Forcing 1.3B INT8` (3-step + SkipKV) generates Block 0 in `5.74–5.96 s` and steady-state 12-frame blocks in `6.00–6.49 s`, with `~860 ms` uncached 4-bit `UMT5-XXL` prompt encoding for mid-stream steering. On an edge M4, synthesis remains the bottleneck — which is exactly why `NMR Live` is designed for **split-compute** (datacenter GPU synthesis → `.nmrl` wire → edge decode).

---

## Sources in This Repository

- [Full M4 Apple Silicon & CPU Benchmarks](BENCHMARKS.md)
- [NMR2 Architecture & Binary Wire Specification](ARCHITECTURE.md)
- [Wan 2.1 Decoder Study (`LightTAE v2` vs. `LightVAE-Pro`)](wan-decoder-study.md)
- [Static WASM + WebGPU Browser Studio](../web/README.md)
- Raw measurements: [benchmarks.json](../assets/demos/benchmarks.json) · [cpu_baseline.json](../assets/demos/cpu_baseline.json)
