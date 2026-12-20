"""Shared Node.js vm and fake DOM test harness for NMR Live player frontend tests."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from nmr_live.player import STATIC_DIR

DEFAULT_FRONTEND_SCRIPTS: tuple[str, ...] = (
    "benchmarks_core.js",
    "benchmarks.js",
    "stream_framing.js",
    "frame_pool.js",
    "stream_transport.js",
    "live_studio.js",
    "app.js",
)


def require_node() -> str:
    """Return the path to ``node`` or skip the test when Node.js is absent."""
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node not installed")
    return node_bin


def run_node_json(
    script: str,
    args: Sequence[str | Path] = (),
    *,
    timeout: int = 30,
) -> dict[str, Any]:
    """Run a Node.js script with ``args`` and return its parsed JSON stdout."""
    node_bin = require_node()
    proc = subprocess.run(
        [node_bin, "-e", script, *(str(a) for a in args)],
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    assert proc.returncode == 0, f"node harness failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return json.loads(proc.stdout.strip())


FRONTEND_VM_PRELUDE_JS = r"""
const fs = require('fs');
const vm = require('vm');

function makeClassList(initial = []) {
  const set = new Set(initial);
  return {
    add: (...c) => c.forEach((x) => set.add(x)),
    remove: (...c) => c.forEach((x) => set.delete(x)),
    contains: (c) => set.has(c),
    toggle: (c, force) => {
      if (force === undefined) {
        if (set.has(c)) { set.delete(c); return false; }
        set.add(c); return true;
      }
      if (force) set.add(c); else set.delete(c);
      return !!force;
    },
    _set: set,
  };
}

function createFakeDom(opts = {}) {
  const elements = new Map();
  const docListeners = new Map();
  const createdElements = [];
  let drawCount = 0;

  function defaultGetContext() {
    return {
      drawImage(img) {
        if (img && img._closed) throw new Error('Attempted to draw closed ImageBitmap');
        drawCount++;
      },
      save() {},
      beginPath() {},
      rect() {},
      clip() {},
      restore() {},
      clearRect() {},
      fillRect() {},
      strokeRect() {},
      moveTo() {},
      lineTo() {},
      stroke() {},
      fill() {},
      fillText() {},
      measureText(t) { return { width: String(t || '').length * 7 }; },
      scale() {},
      setTransform() {},
      createLinearGradient() { return { addColorStop() {} }; },
    };
  }

  function makeEl(tag, id = '', classes = []) {
    const attrs = {};
    const listeners = new Map();
    const styleProps = {};
    const el = {
      tagName: String(tag).toUpperCase(),
      id,
      className: classes.join(' '),
      classList: makeClassList(classes),
      dataset: {},
      style: {
        _props: styleProps,
        setProperty(k, v) { styleProps[k] = String(v); },
        getPropertyValue(k) { return styleProps[k] || ''; },
      },
      children: [],
      options: [],
      value: '',
      max: 0,
      textContent: '',
      disabled: false,
      width: opts.defaultCanvasWidth || 1664,
      height: opts.defaultCanvasHeight || 960,
      clientWidth: opts.defaultClientWidth || 832,
      clientHeight: opts.defaultClientHeight || 480,
      parentNode: null,
      _innerHTML: '',
      _attrs: attrs,
      _listeners: listeners,
      get innerHTML() { return this._innerHTML; },
      set innerHTML(html) {
        this._innerHTML = html;
        if (html === '') { this.children = []; this.options = []; }
        if (opts.onSetInnerHTML) opts.onSetInnerHTML(this, html, makeEl);
      },
      getAttribute(k) { return k in attrs ? attrs[k] : null; },
      setAttribute(k, v) { attrs[k] = String(v); },
      removeAttribute(k) { delete attrs[k]; },
      appendChild(child) { child.parentNode = this; this.children.push(child); return child; },
      prepend(child) { child.parentNode = this; this.children.unshift(child); return child; },
      removeChild(child) {
        const idx = this.children.indexOf(child);
        if (idx >= 0) this.children.splice(idx, 1);
        child.parentNode = null;
        return child;
      },
      replaceChild(next, prev) {
        if (opts.onReplaceChild) opts.onReplaceChild(this, next, prev);
        const idx = this.children.indexOf(prev);
        if (idx >= 0) this.children[idx] = next;
        next.parentNode = this;
        prev.parentNode = null;
        if (next.id) elements.set(next.id, next);
        return prev;
      },
      add(opt) { this.options.push(opt); if (this.options.length === 1) this.value = opt.value; },
      addEventListener(ev, fn) {
        if (!listeners.has(ev)) listeners.set(ev, []);
        listeners.get(ev).push(fn);
      },
      removeEventListener(ev, fn) {
        const arr = listeners.get(ev);
        if (!arr) return;
        const idx = arr.indexOf(fn);
        if (idx >= 0) arr.splice(idx, 1);
      },
      dispatch(ev, payload = {}) {
        for (const fn of listeners.get(ev) || []) fn(payload);
      },
      setPointerCapture() {},
      releasePointerCapture() {},
      getContext(kind) {
        if (opts.getContext) return opts.getContext(this, kind, defaultGetContext);
        return defaultGetContext(kind);
      },
      getBoundingClientRect() {
        if (opts.getBoundingClientRect) return opts.getBoundingClientRect(this);
        return { left: 0, top: 0, width: 200, height: 100 };
      },
      querySelectorAll(sel) {
        if (opts.elQuerySelectorAll) return opts.elQuerySelectorAll(this, sel);
        return [];
      },
      querySelector(sel) {
        if (opts.elQuerySelector) return opts.elQuerySelector(this, sel);
        return null;
      },
      click() {
        if (typeof this.onclick === 'function') this.onclick();
        this.dispatch('click', {});
      },
      focus() {},
      blur() {},
    };
    if (opts.onMakeEl) opts.onMakeEl(el, tag, id, classes);
    if (id) elements.set(id, el);
    createdElements.push(el);
    return el;
  }

  const document = {
    hidden: false,
    visibilityState: 'visible',
    getElementById(id) {
      if (!elements.has(id)) makeEl('div', id);
      return elements.get(id);
    },
    createElement(tag) { return makeEl(tag); },
    querySelector(sel) {
      if (opts.querySelector) return opts.querySelector(sel, { elements, makeEl });
      if (sel.includes('option[value=')) return makeEl('option');
      return null;
    },
    querySelectorAll(sel) {
      if (opts.querySelectorAll) return opts.querySelectorAll(sel, { elements, makeEl });
      return [];
    },
    addEventListener(ev, fn) {
      if (!docListeners.has(ev)) docListeners.set(ev, []);
      docListeners.get(ev).push(fn);
    },
    removeEventListener(ev, fn) {
      const arr = docListeners.get(ev);
      if (!arr) return;
      const idx = arr.indexOf(fn);
      if (idx >= 0) arr.splice(idx, 1);
    },
    dispatch(ev, payload = {}) {
      for (const fn of docListeners.get(ev) || []) fn(payload);
    },
  };

  return {
    elements,
    docListeners,
    createdElements,
    makeEl,
    document,
    getDrawCount: () => drawCount,
    resetDrawCount: () => { drawCount = 0; },
  };
}

function makeBinPacket(headerObj, frameBytes = [], refBytes = []) {
  const hdrBuf = Buffer.from(JSON.stringify(headerObj), 'utf8');
  const lenBuf = Buffer.alloc(4);
  lenBuf.writeUInt32BE(hdrBuf.length, 0);
  return Buffer.concat([lenBuf, hdrBuf, ...frameBytes, ...refBytes]);
}

function createBitmapSpy(opts = {}) {
  const stats = {
    created: 0,
    closed: 0,
    active: 0,
    maxActive: 0,
  };
  const width = opts.width || 1664;
  const height = opts.height || 960;
  const createImageBitmap = async (src) => {
    stats.created++;
    stats.active++;
    if (stats.active > stats.maxActive) stats.maxActive = stats.active;
    const bmp = {
      id: stats.created,
      width: (src && src.width) || width,
      height: (src && src.height) || height,
      _src: src,
      _closed: false,
      close() {
        if (!this._closed) {
          this._closed = true;
          stats.closed++;
          stats.active--;
          if (opts.onClose) opts.onClose(this);
        }
      },
    };
    if (opts.onCreate) opts.onCreate(bmp, src);
    return bmp;
  };
  return { createImageBitmap, stats };
}

function createRafScheduler(initialNow = 1000) {
  let fakeNow = initialNow;
  let rafSeq = 0;
  const rafQueue = new Map();
  let cancelRafCalls = 0;
  let requestRafCalls = 0;

  return {
    performance: { now: () => fakeNow },
    rafQueue,
    requestAnimationFrame(cb) {
      requestRafCalls++;
      const id = ++rafSeq;
      rafQueue.set(id, cb);
      return id;
    },
    cancelAnimationFrame(id) {
      if (rafQueue.delete(id)) cancelRafCalls++;
    },
    stepRaf(dtMs = 0) {
      fakeNow += dtMs;
      const entries = [...rafQueue.entries()];
      rafQueue.clear();
      for (const [, cb] of entries) cb(fakeNow);
      return entries.length;
    },
    getNow: () => fakeNow,
    setNow: (v) => { fakeNow = v; },
    getCancelCalls: () => cancelRafCalls,
    getRequestCalls: () => requestRafCalls,
  };
}

async function flushMicrotasks(n = 25) {
  for (let i = 0; i < n; i++) await new Promise((r) => setImmediate(r));
}

function createMockEventSource() {
  const instances = [];
  class MockEventSource {
    constructor(url) {
      this.url = url;
      this.listeners = new Map();
      this.closed = false;
      instances.push(this);
    }
    addEventListener(type, fn) {
      if (!this.listeners.has(type)) this.listeners.set(type, []);
      this.listeners.get(type).push(fn);
    }
    emit(type, dataObj) {
      const ev = { data: JSON.stringify(dataObj) };
      for (const fn of this.listeners.get(type) || []) fn(ev);
    }
    close() { this.closed = true; }
  }
  return { MockEventSource, instances };
}

function createFrontendSandbox(opts = {}) {
  const dom = opts.dom || createFakeDom(opts.domOpts || {});
  const raf = opts.raf || createRafScheduler(opts.initialNow !== undefined ? opts.initialNow : 1000);
  const bitmaps = opts.bitmaps || createBitmapSpy(opts.bitmapOpts || {});
  let setIntervalCalls = 0;
  const windowObj = opts.window || {
    devicePixelRatio: 1,
    addEventListener() {},
    removeEventListener() {},
  };

  const sandbox = {
    document: dom.document,
    window: windowObj,
    performance: raf.performance,
    TextDecoder,
    TextEncoder,
    AbortController,
    ReadableStream,
    Blob,
    URL,
    atob,
    btoa,
    Option: function(text, value) { return { text, value }; },
    createImageBitmap: opts.createImageBitmap || bitmaps.createImageBitmap,
    setTimeout: opts.setTimeout || (() => 1),
    clearTimeout: opts.clearTimeout || (() => {}),
    setInterval: opts.setInterval || (() => { setIntervalCalls++; return 1; }),
    clearInterval: opts.clearInterval || (() => {}),
    console,
    fetch: opts.fetch || (async (url) => { throw new Error('Unexpected fetch: ' + url); }),
    ...(opts.extra || {}),
  };
  if (!opts.noRaf) {
    sandbox.requestAnimationFrame = opts.requestAnimationFrame || raf.requestAnimationFrame;
    sandbox.cancelAnimationFrame = opts.cancelAnimationFrame || raf.cancelAnimationFrame;
  }
  if (opts.linkWindow !== false) {
    windowObj.document = dom.document;
    windowObj.performance = sandbox.performance;
    if (!opts.noRaf) {
      windowObj.requestAnimationFrame = sandbox.requestAnimationFrame;
      windowObj.cancelAnimationFrame = sandbox.cancelAnimationFrame;
    }
    windowObj.setTimeout = sandbox.setTimeout;
    windowObj.clearTimeout = sandbox.clearTimeout;
  }

  return {
    dom,
    raf,
    bitmaps,
    sandbox,
    getSetIntervalCalls: () => setIntervalCalls,
  };
}

function loadFrontendScripts(sandbox, scriptPaths = FRONTEND_SCRIPTS) {
  vm.createContext(sandbox);
  for (const scriptPath of scriptPaths) {
    vm.runInContext(fs.readFileSync(scriptPath, 'utf8'), sandbox, { filename: scriptPath });
  }
  return sandbox;
}
"""


def _resolve_static_path(script: str | Path) -> str:
    p = Path(script)
    if p.is_absolute():
        return str(p)
    return str(STATIC_DIR / p)


def run_frontend_vm_test(
    test_body_js: str,
    *,
    scripts: Sequence[str | Path] = DEFAULT_FRONTEND_SCRIPTS,
    extra_args: Sequence[str | Path] = (),
    timeout: int = 30,
) -> dict[str, Any]:
    """Execute a Node.js ``vm`` frontend UI test with the shared fake DOM harness.

    ``scripts`` are resolved relative to ``nmr_live.player.STATIC_DIR`` (unless
    absolute) and exposed in JS as ``FRONTEND_SCRIPTS`` (loaded via
    ``loadFrontendScripts(sandbox)``). ``extra_args`` are passed on ``process.argv``
    and also exposed as ``EXTRA_ARGS``.
    """
    resolved_scripts = [_resolve_static_path(s) for s in scripts]
    resolved_extra = [_resolve_static_path(a) if not Path(a).is_absolute() and (STATIC_DIR / a).exists() else str(a) for a in extra_args]
    header = (
        f"const FRONTEND_SCRIPTS = {json.dumps(resolved_scripts)};\n"
        f"const EXTRA_ARGS = {json.dumps(resolved_extra)};\n"
    )
    full_script = header + FRONTEND_VM_PRELUDE_JS + "\n" + test_body_js
    return run_node_json(full_script, resolved_extra, timeout=timeout)
