# `@nmr-live/player` & `<nmr-video>` Browser SDK

Embed static `.nmrl` generative latent clips or live `nmr-live serve-remote` progressive streams in **5 lines of HTML** — rendered on-device via WebAssembly SIMD128 + WebGPU `INT8` `LightTAE v2` with zero server-side pixels and zero COOP/COEP headers.

## 5-Line HTML Embed (`<nmr-video>`)

```html
<script type="module" src="./src/index.js"></script>
<nmr-video
  src="./demos/alpine_lake.nmrl"
  slowmo="2" interp="mc-slerp" contrast="1.05" warmth="0.08"
  autoplay loop controls>
</nmr-video>
```

## Live Cloud Steering (`nmr-live serve-remote`)

Start a zero-VAE cloud or local remote bridge:

```bash
nmr-live serve-remote --source replay --clip assets/demos/alpine_lake.nmrl --port 8766 --loop
```

Connect directly from any web page:

```html
<nmr-video id="live" live-url="http://127.0.0.1:8766" max-tier="2" autoplay controls></nmr-video>
<script type="module">
  import '@nmr-live/player';
  const el = document.getElementById('live');
  await el.steer({ prompt: 'emerald aurora over the lake', action: { dx: 0.25 } });
</script>
```

## HTML Attributes

| Attribute | Values / Default | Description |
| --- | --- | --- |
| `src` | URL | Static seekable `.nmrl` container URL |
| `live-url` | URL | Base URL of an `nmr-live serve-remote` or Studio endpoint (auto-discovers MoQ/WebTransport with HTTP chunked fallback) |
| `model-url` / `native-model-url` | URL | Optional custom CDN URLs for `lighttae_v2_fp16.onnx` / `lighttae_v2_int8.bin` |
| `poster` | URL | Optional preview image shown until first decoded frame paints |
| `autoplay`, `loop`, `controls`, `hd` | boolean | Standard playback flags (`hd` toggles WebGL2 Catmull-Rom 2× + CAS) |
| `slowmo` | `1` \| `2` \| `4` | Zero-wire-cost latent temporal interpolation factor |
| `interp` | `mc-slerp` \| `slerp` \| `lerp` | Interpolation kernel (`mc-slerp` reuses decoded quarter-pel OBMC MVs) |
| `contrast` / `warmth` | float (`1.0` / `0.0`) | Zero-wire-cost latent-space look grading |
| `profile` | `auto` \| `desktop` \| `phone` | Memory/GPU policy (`192 MiB` Desktop vs. `16 MiB` Phone LRU) |
| `max-tier` | `0` \| `1` \| `2` | Progressive KLT tier cap (`0`=Base `ch 0–5`, `1`=Mid, `2`=Full) |

## Programmatic API (`NmrPlayer`)

```js
import { NmrPlayer } from '@nmr-live/player';

const player = new NmrPlayer({
  canvas: document.querySelector('canvas'),
  slowMo: 2,
  interpMode: 'mc-slerp',
});
player.on('ready', ({ backend }) => console.log('Active backend:', backend));
await player.load('./demos/alpine_lake.nmrl');
player.setGrade({ contrast: 1.1, warmth: 0.12 });
```

## Dispatched DOM Events (`<nmr-video>`)

`nmr-ready`, `nmr-loaded`, `nmr-prepared`, `nmr-frame`, `nmr-transport`, `nmr-steer`, `nmr-play`, `nmr-pause`, `nmr-ended`, and `nmr-error`.
