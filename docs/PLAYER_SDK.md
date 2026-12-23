# Embed NMR Live in a web page

[Open the running example](https://clagosarias.github.io/nmr-live/embed.html) or inspect [its HTML](../web/embed.html). The web component loads a compressed `.nmrl` clip and renders frames locally. It uses WebGPU when available and can fall back to CPU inference, which may take several seconds per chunk.

## Play your first clip

1. [Build the static site](../web/README.md#build--local-preview) from the source checkout. Keep the generated `site/` directory together. It contains the JavaScript modules, worker, WASM, decoder models, runtime, example clips and license notices.
2. With the local server running, open [the embed](http://127.0.0.1:8790/embed.html). The poster disappears when the first frame renders. Try the **2x** control.
3. To embed the same clip on a blank page, save this as `site/example.html` and open [the new page](http://127.0.0.1:8790/example.html). Keep a copy of your page outside `site/` before rebuilding.

```html
<!doctype html>
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Alpine Lake</title>
<script type="module" src="./src/index.js"></script>
<nmr-video src="./demos/alpine_lake.nmrl" poster="./demos/alpine_lake.jpg"
           style="width:100%;max-width:832px;aspect-ratio:832/480"
           autoplay loop controls></nmr-video>
```

The module registers `<nmr-video>` automatically. Use the local module path shown above. The npm package in this checkout is private. Host the worker and modules on the same origin as the page. Serve the site over HTTPS or localhost. Opening HTML directly from disk will block module or worker requests.

Relative clip and custom model URLs resolve against the document base, including when hosted under a path like `/nmr-live/`. Default models are located relative to the SDK. If you host clips or models on another origin, enable CORS there.

## Replay a local stream

From another terminal at the repository root, activate the Python environment used for the build and run the bridge. The replay uses the included clip and needs no GPU on the server.

```sh
. .venv/bin/activate
nmr-live serve-remote --host 127.0.0.1 --source replay --clip assets/demos/alpine_lake.nmrl --port 8766 --loop
```

In the local embed, expand **Connect a live stream**, enter `http://127.0.0.1:8766` and select **Connect Live**. Stop the bridge with Ctrl+C. Replay tests transport and playback. To change the scene with prompts, connect a [generator that consumes steering events](../integrations/scope/README.md).

## HTML attributes

| Attribute | Values or default | Purpose |
| --- | --- | --- |
| `src` | URL | Static `.nmrl` clip |
| `live-url` | URL | Remote bridge with WebTransport/MoQ discovery and HTTP fallback |
| `model-url` / `native-model-url` | URL | Override the ONNX or native INT8 model before mounting |
| `poster` | URL | Preview until the first decoded frame |
| `autoplay`, `loop`, `controls`, `hd` | Flags | Playback, controls and 2× upscaling. Use `paused` or `no-loop` to opt out of automatic playback or looping. |
| `slowmo` | `1`, `2`, `4` | Temporal interpolation factor |
| `interp` | `mc-slerp`, `slerp`, `lerp` | Interpolation method. The default reuses decoded motion vectors. |
| `contrast` / `warmth` | 1 / 0 | Adjust the scene before rendering |
| `profile` | `auto`, `desktop`, `phone` | GPU scheduling and memory budget |
| `max-tier` | `0`, `1`, `2` | Live progressive stream cap for base, middle or full detail |

## Control a canvas with JavaScript

Use a canvas instead of the component when your application supplies its own controls. Register event handlers before calling `load()`. The promise resolves when the request is queued. Wait for the first `frame` event to confirm rendering.

```html
<canvas></canvas>
<script type="module">
  import {NmrPlayer} from './src/index.js';

  const player = new NmrPlayer({canvas: document.querySelector('canvas'), slowMo: 2});
  player.on('ready', ({backend}) => console.log(backend));
  player.on('error', ({message}) => console.error(message));
  await player.load('./demos/alpine_lake.nmrl');
</script>
```

## Component events

Listen on the element for `nmr-ready`, `nmr-loaded`, `nmr-prepared`, `nmr-frame`, `nmr-transport`, `nmr-steer`, `nmr-play`, `nmr-pause`, `nmr-ended` and `nmr-error`. The component displays playback errors and exposes the same message in `event.detail.message`. For an HTTP 404, check the deployed clip or model path. For a stalled first frame, check the engine label and model download.
