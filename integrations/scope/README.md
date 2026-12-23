# NMR2.5 Output Sink for Daydream Scope & Causal Wan Cloud Generators

Stream live 16-channel Wan-compatible latents directly from **Daydream Scope**, **Krea Realtime 14B**, **LongLive**, or **Self-Forcing CUDA** to any WebGPU browser or Apple Silicon MLX client — with **zero server-side 3D-VAE decoding** and **zero server-side NVENC/x264 pixel encoding**.

## Install (Slim Cloud Host SDK)

Use Python 3.11 or later and a C99 compiler. Install from source in your generator environment. The core only adds NumPy. Run the example from the repository root so Python can import the `integrations` directory.

```sh
git clone https://github.com/clagosarias/nmr-live.git
cd nmr-live
python -m pip install -e .
# Optional WebTransport and Media over QUIC support
python -m pip install -e ".[remote]"
```

## Connect a generator

Tap the denoised latent block `[1, 16, T_b, H, W]` (PyTorch `Tensor` on CUDA/CPU or NumPy array) right before the server's `vae.decode(...)` call and skip the VAE entirely:

```python
from integrations.scope.nmr_scope_sink import NmrScopeSink

with NmrScopeSink(rgb_size=(832, 480), fps=16, quality=3, host="127.0.0.1", port=8766) as sink:
    for z_block in generator_loop():
        # Optional: poll live prompt / camera-action steers from browser clients
        if (steer := sink.poll_steer()) is not None:
            update_conditioning(prompt=steer.prompt, action=steer.action)
        sink.push(z_block, steered=(steer is not None))
```

## Standalone Remote Bridge CLI

Test or serve any `.nmrl` clip, synthetic steer-reactive stream, or custom Python generator factory (`pkg.module:callable`) directly from the CLI:

```bash
# Replay a clip as a live NMR2.5 progressive stream (zero GPU required)
nmr-live serve-remote --host 127.0.0.1 --source replay --clip assets/demos/alpine_lake.nmrl --port 8766 --loop

# Serve a custom Krea / LongLive generator factory
nmr-live serve-remote --host 127.0.0.1 --source my_gpu_runner:iter_wan_blocks --width 832 --height 480 --port 8766 --moq-port 8767
```

## Exposed Endpoints (CORS-Enabled)

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/api/health` | `GET` | Liveness check (`{"status": "ok", ...}`) |
| `/api/live/transport` | `GET` | Transport discovery (WebTransport/MoQ URL + cert hash + HTTP fallback) |
| `/api/live/status` | `GET` | Live bitrate (`kbps_so_far`), pack latency (`last_encode_ms`), block count |
| `/api/live/stream/nmrl` | `GET` | Binary length-prefixed NMR2.5 progressive chunk stream (`[>I][JSON][payload]`) |
| `/api/live/steer` | `POST` | Queue mid-stream `{"prompt": "...", "action": {"dx": 0.2}}` steer events |
| `/api/live/stop` | `POST` | Gracefully stop and finalize the active remote stream |
