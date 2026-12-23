// <nmr-video> Web Component: drop-in HTML5-style generative latent video tag.
// Works in any browser supporting ES modules & WebGPU/WASM, and exports a factory
// `createNmrVideoElementClass(BaseHTMLElement)` for headless Node.js unit testing.

import {NmrPlayer} from './nmr_player.js';

export const NMR_VIDEO_OBSERVED_ATTRIBUTES = Object.freeze([
  'src',
  'live-url',
  'model-url',
  'native-model-url',
  'poster',
  'autoplay',
  'loop',
  'controls',
  'slowmo',
  'interp',
  'contrast',
  'warmth',
  'hd',
  'profile',
  'max-tier',
]);

const SHADOW_TEMPLATE = `
<style>
  :host {
    display: inline-block;
    position: relative;
    background: #0b0e14;
    color: #e5e7eb;
    border-radius: 10px;
    overflow: hidden;
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
    line-height: 1;
  }
  .stage {
    position: relative;
    width: 100%;
    height: 100%;
    display: flex;
    align-items: center;
    justify-content: center;
    background: #0b0e14;
  }
  canvas {
    display: block;
    width: 100%;
    height: auto;
    max-height: 100%;
  }
  img.poster {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: contain;
    pointer-events: none;
  }
  img.poster[hidden] { display: none; }
  [role="alert"] {
    position: absolute;
    inset: 8px 8px auto;
    max-height: 65%;
    overflow: auto;
    overflow-wrap: anywhere;
    padding: 10px 12px;
    background: #450a0a;
    color: #fee2e2;
    border-radius: 6px;
    font-size: 14px;
    line-height: 1.4;
  }
  .controls {
    position: absolute;
    left: 8px;
    right: 8px;
    bottom: 8px;
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 6px 10px;
    border-radius: 8px;
    background: rgba(15, 23, 42, 0.78);
    backdrop-filter: blur(8px);
    font-size: 12px;
  }
  .controls[hidden] { display: none; }
  button {
    appearance: none;
    border: 1px solid rgba(255, 255, 255, 0.18);
    background: rgba(255, 255, 255, 0.08);
    color: #f8fafc;
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 11px;
    font-weight: 600;
    cursor: pointer;
  }
  button[aria-pressed="true"] {
    background: #0ea5e9;
    border-color: #38bdf8;
    color: #082f49;
  }
  input[type="range"] {
    flex: 1;
    accent-color: #38bdf8;
    min-width: 60px;
  }
  .badge {
    font-size: 10.5px;
    color: #94a3b8;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
</style>
<div class="stage">
  <canvas></canvas>
  <img class="poster" alt="" hidden />
  <div role="alert" hidden></div>
  <div class="controls" hidden>
    <button type="button" data-action="play">Pause</button>
    <input type="range" min="0" max="0" value="0" data-action="seek" aria-label="Seek frame" />
    <button type="button" data-action="slowmo" aria-pressed="false">2x</button>
    <button type="button" data-action="hd" aria-pressed="false">HD</button>
    <span class="badge" data-role="status">NMR2.5</span>
  </div>
</div>
`;

export function createNmrVideoElementClass(BaseHTMLElement, {PlayerCtor = NmrPlayer} = {}) {
  return class NmrVideoElement extends BaseHTMLElement {
    static get observedAttributes() {
      return NMR_VIDEO_OBSERVED_ATTRIBUTES;
    }

    constructor() {
      super();
      this._player = null;
      this._mounted = false;
      this._shadow = typeof this.attachShadow === 'function' ? this.attachShadow({mode: 'open'}) : null;
      if (this._shadow) {
        this._shadow.innerHTML = SHADOW_TEMPLATE;
      }
      this._canvas = this._shadow?.querySelector?.('canvas') || null;
      this._posterEl = this._shadow?.querySelector?.('img.poster') || null;
      this._errorEl = this._shadow?.querySelector?.('[role="alert"]') || null;
      this._controlsEl = this._shadow?.querySelector?.('.controls') || null;
      this._playBtn = this._shadow?.querySelector?.('[data-action="play"]') || null;
      this._seekEl = this._shadow?.querySelector?.('[data-action="seek"]') || null;
      this._slowBtn = this._shadow?.querySelector?.('[data-action="slowmo"]') || null;
      this._hdBtn = this._shadow?.querySelector?.('[data-action="hd"]') || null;
      this._statusEl = this._shadow?.querySelector?.('[data-role="status"]') || null;
      this._bindControls();
    }

    _bindControls() {
      this._playBtn?.addEventListener?.('click', () => {
        if (this.paused) this.play();
        else this.pause();
      });
      this._seekEl?.addEventListener?.('input', () => {
        this.seek(Number(this._seekEl.value));
      });
      this._slowBtn?.addEventListener?.('click', () => {
        const next = this._player?.slowMo === 2 ? 1 : 2;
        this.setAttribute('slowmo', String(next));
      });
      this._hdBtn?.addEventListener?.('click', () => {
        if (this.hasAttribute('hd')) this.removeAttribute('hd');
        else this.setAttribute('hd', '');
      });
    }

    _dispatch(name, detail) {
      if (name === 'nmr-error' && this._errorEl) {
        this._errorEl.textContent = detail?.message || 'Playback failed. Reload the player and try again.';
        this._errorEl.hidden = false;
      }
      if (typeof this.dispatchEvent !== 'function') return;
      const EventCtor = typeof CustomEvent !== 'undefined'
        ? CustomEvent
        : class { constructor(type, init) { this.type = type; this.detail = init?.detail; } };
      this.dispatchEvent(new EventCtor(name, {detail, bubbles: true, composed: true}));
    }

    _ensurePlayer(extraOptions = {}) {
      if (this._player) return this._player;
      const opts = {
        canvas: this._canvas,
        autoplay: this.hasAttribute('autoplay') || !this.hasAttribute('paused'),
        loop: this.hasAttribute('loop') || !this.hasAttribute('no-loop'),
        slowMo: Number(this.getAttribute('slowmo') || 1),
        interpMode: this.getAttribute('interp') || 'mc-slerp',
        contrast: Number(this.getAttribute('contrast') || 1.0),
        warmth: Number(this.getAttribute('warmth') || 0.0),
        hd: this.hasAttribute('hd'),
        profile: this.getAttribute('profile') || 'auto',
        maxTier: Number(this.getAttribute('max-tier') ?? 2),
        ...extraOptions,
      };
      if (this.hasAttribute('model-url')) opts.modelUrl = this.getAttribute('model-url');
      if (this.hasAttribute('native-model-url')) opts.nativeModelUrl = this.getAttribute('native-model-url');

      this._player = new PlayerCtor(opts);
      for (const evt of ['ready', 'loaded', 'prepared', 'frame', 'steer', 'transport', 'play', 'pause', 'ended', 'error']) {
        this._player.on(evt, (detail) => {
          if (evt === 'frame') {
            if (this._errorEl && !this._errorEl.hidden) this._errorEl.hidden = true;
            if (this._posterEl) this._posterEl.hidden = true;
            if (this._seekEl && detail.totalFrames) {
              this._seekEl.max = String(Math.max(0, detail.totalFrames - 1));
              this._seekEl.value = String(detail.frameIndex);
            }
          } else if (evt === 'ready' && this._statusEl) {
            this._statusEl.textContent = detail.backend || 'NMR2.5';
          } else if (evt === 'transport' && this._statusEl) {
            this._statusEl.textContent = `LIVE · ${detail.mode}`;
          } else if (evt === 'play' && this._playBtn) {
            this._playBtn.textContent = 'Pause';
          } else if (evt === 'pause' && this._playBtn) {
            this._playBtn.textContent = 'Play';
          }
          this._dispatch(`nmr-${evt}`, detail);
        });
      }
      return this._player;
    }

    _syncChrome(showPoster = false) {
      if (this._controlsEl) this._controlsEl.hidden = !this.hasAttribute('controls');
      if (showPoster && this._posterEl) {
        const poster = this.getAttribute('poster');
        if (poster) {
          this._posterEl.src = poster;
          this._posterEl.hidden = false;
        } else {
          this._posterEl.hidden = true;
        }
      }
      if (this._slowBtn) {
        const s = Number(this.getAttribute('slowmo') || 1);
        this._slowBtn.setAttribute('aria-pressed', String(s > 1));
        this._slowBtn.textContent = s === 4 ? '4x' : '2x';
      }
      if (this._hdBtn) {
        this._hdBtn.setAttribute('aria-pressed', String(this.hasAttribute('hd')));
      }
    }

    connectedCallback() {
      this._mounted = true;
      this._syncChrome(true);
      const player = this._ensurePlayer();
      const liveUrl = this.getAttribute('live-url');
      const src = this.getAttribute('src');
      if (liveUrl) {
        player.connectLive(liveUrl).catch(err => this._dispatch('nmr-error', {message: err?.message || String(err)}));
      } else if (src) {
        player.load(src).catch(err => this._dispatch('nmr-error', {message: err?.message || String(err)}));
      }
    }

    disconnectedCallback() {
      this._mounted = false;
      this.destroy();
    }

    attributeChangedCallback(name, oldVal, newVal) {
      if (oldVal === newVal) return;
      this._syncChrome(name === 'poster' || name === 'src' || name === 'live-url');
      if (!this._mounted || !this._player) return;
      if (name === 'src' && newVal) {
        this._player.load(newVal).catch(err => this._dispatch('nmr-error', {message: err?.message || String(err)}));
      } else if (name === 'live-url' && newVal) {
        this._player.connectLive(newVal).catch(err => this._dispatch('nmr-error', {message: err?.message || String(err)}));
      } else if (name === 'slowmo' || name === 'interp') {
        this._player.setSlowMo(
          Number(this.getAttribute('slowmo') || 1),
          this.getAttribute('interp') || 'mc-slerp',
        );
      } else if (name === 'contrast' || name === 'warmth') {
        this._player.setGrade({
          contrast: Number(this.getAttribute('contrast') || 1.0),
          warmth: Number(this.getAttribute('warmth') || 0.0),
        });
      } else if (name === 'hd') {
        this._player.setHd(this.hasAttribute('hd'));
      } else if (name === 'loop') {
        this._player.setLoop(this.hasAttribute('loop'));
      } else if (name === 'profile') {
        this._player.setProfile(newVal || 'auto');
      } else if (name === 'max-tier') {
        this._player.setMaxTier(Number(newVal ?? 2));
      }
    }

    get player() { return this._player; }
    get paused() { return this._player ? this._player.paused : true; }
    get currentTime() { return this._player ? this._player.currentTime : 0; }
    get duration() { return this._player ? this._player.duration : 0; }
    get stats() { return this._player ? this._player.stats : null; }

    play() { return this._ensurePlayer().play(); }
    pause() { return this._player?.pause(); }
    seek(frameIndex) { return this._player?.seek(frameIndex); }
    steer(promptOrOpts, opts) { return this._ensurePlayer().steer(promptOrOpts, opts); }
    morph(srcA, srcB, opts) { return this._ensurePlayer().morph(srcA, srcB, opts); }
    destroy() {
      if (this._player) {
        this._player.destroy();
        this._player = null;
      }
    }
  };
}

export const NmrVideoElement = typeof HTMLElement !== 'undefined'
  ? createNmrVideoElementClass(HTMLElement)
  : null;

export function registerNmrVideo(tagName = 'nmr-video') {
  if (typeof customElements === 'undefined' || !NmrVideoElement) return false;
  if (!customElements.get(tagName)) {
    customElements.define(tagName, NmrVideoElement);
  }
  return true;
}
