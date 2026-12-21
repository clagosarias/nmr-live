// Lazy ONNX Runtime Web module loader shared by OrtWebGpuBackend and OrtWasmBackend.

let cachedOrt = null;
let cachedKind = null;
let cachedBase = null;
let loadingPromise = null;

export async function loadOrt(needWebGpu, {ortBaseUrl = null, ortModule = null, ortLoader = null} = {}) {
  if (ortModule) return ortModule;
  if (typeof ortLoader === 'function') return ortLoader(needWebGpu);
  const baseHref = ortBaseUrl || new URL('../../ort/', import.meta.url).href;
  const wantKind = !needWebGpu
    ? 'wasm'
    : (typeof WebAssembly?.Suspending === 'function' ? 'jspi' : 'webgpu');

  if (cachedOrt && cachedKind === wantKind && cachedBase === baseHref) {
    return cachedOrt;
  }
  if (!loadingPromise || cachedKind !== wantKind || cachedBase !== baseHref) {
    const file = wantKind === 'wasm'
      ? 'ort.wasm.min.mjs'
      : wantKind === 'jspi'
        ? 'ort.jspi.min.mjs'
        : 'ort.webgpu.min.mjs';
    const moduleUrl = new URL(file, baseHref).href;
    cachedKind = wantKind;
    cachedBase = baseHref;
    loadingPromise = import(moduleUrl).then(mod => {
      mod.env.wasm.numThreads = 1;
      mod.env.wasm.proxy = false;
      mod.env.wasm.wasmPaths = baseHref;
      cachedOrt = mod;
      return mod;
    }).catch(err => {
      loadingPromise = null;
      cachedKind = null;
      cachedBase = null;
      throw err;
    });
  }
  return loadingPromise;
}
