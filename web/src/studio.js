import {MODEL_URL, NATIVE_MODEL_URL} from '../config.js';
import {display} from './display.js';
import {benchmarks} from './benchmarks.js';

const $ = selector => document.querySelector(selector);
const text = (selector, value) => { $(selector).textContent = value; };
const pressed = (selector, value) => $(selector).setAttribute('aria-pressed', value);
const icon = (el, name) => el.style.setProperty('--icon', 'url("./icons/'+name+'.svg")');
document.querySelectorAll('[data-icon]').forEach(el => icon(el, el.dataset.icon));
const kb = bytes => (bytes/1024).toFixed(1)+' KB';
const clock = seconds => Math.floor(seconds/60)+':'+String(Math.floor(seconds%60)).padStart(2,'0');
const now = () => performance.now();
const demoUrl = name => new URL('./demos/'+name, document.baseURI).href;
const defaultPhoneMode = /iPhone|iPad|iPod|Android/i.test(navigator.userAgent) ||
  (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1) ||
  (typeof navigator.deviceMemory === 'number' && navigator.deviceMemory <= 4);
let phoneMode = defaultPhoneMode;
const stage = $('#stage'), poster = $('#poster');
const canvas = $('canvas');
let screen = null;
const worker = new Worker(new URL('./decoder.js', import.meta.url), {type:'module'});
const demos = new Map(), frames = new Map();
let active, ready = false, gpuActive = false, inFlight = 0, next = 0, decoded = 0, id = 0, request = 0;
let streamId = 0, preparedStreamId = 0, availableChunks = 0, totalChunks = 0;
let playing = true, slow = false, hd = false, position = 0, total = 0;
let started, shown = -1, lastDraw, fpsSince, displayed, capacity = 16, failure, prebuffered = false;
let rafId = null;
let pendingRequest = null;

function hasFrame(frame) {
  return frames.has(frame);
}
function recycleFrameBuffers(list) {
  if (!phoneMode || !list.length) return;
  const bufs = list.map(f => f.buffer).filter(b => b && b.byteLength > 0);
  if (bufs.length) worker.postMessage({type: 'recycle', buffers: bufs}, bufs);
}
function clearFrames() {
  if (phoneMode && frames.size) recycleFrameBuffers([...frames.values()]);
  frames.clear();
}
function computeCapacity(w, h) {
  const budget = (phoneMode ? 16 : 192) * 1024 * 1024;
  return Math.max(phoneMode ? 8 : 12, Math.floor(budget/(w*h*4)));
}
function ensureScreen() {
  if (!screen) {
    screen = display(canvas);
    $('#hd').disabled = !screen.hd;
    $('#hd').title = screen.hd ? '' : 'HD requires WebGL2';
    if (!screen.hd && hd) {
      hd = false;
      pressed('#hd', false);
      updateResolution();
    }
  }
}

function status(value) {
  $('#status').hidden = !value;
  text('#status', value);
}
function report(err) {
  text('#error', err.message || String(err));
  $('#error').hidden = false;
}
function shouldAnimate() {
  return playing && !!active && preparedStreamId === streamId && !failure && !document.hidden;
}
function stopAnimate() {
  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
}
function scheduleAnimate() {
  if (!shouldAnimate()) {
    stopAnimate();
    return;
  }
  if (rafId === null) {
    rafId = requestAnimationFrame(animate);
  }
}
function setPlaying(value) {
  playing = value;
  const label = playing ? 'Pause' : 'Play';
  $('#play').setAttribute('aria-label', label);
  $('#play').title = label;
  icon($('#play i'), playing ? 'pause' : 'play');
  fpsSince = lastDraw = now();
  displayed = 0;
  if (!playing) {
    stopAnimate();
    text('#fps', 'Paused');
    if (shown === position) status('');
  } else if (active) {
    text('#fps', '—');
    scheduleAnimate();
  }
  pump();
}

function timeline() {
  $('#seek').value = position;
  $('#seek').style.setProperty('--played', (100*position/Math.max(1,total-1))+'%');
  text('#clock', clock(position/active.fps)+' / '+clock(total/active.fps));
  text('#counter', (position+1)+' / '+total+' frames');
}

function draw() {
  if (!active || !hasFrame(position)) return;
  ensureScreen();
  screen.draw(frames.get(position), active.width, active.height, hd);
  canvas.hidden = false;
  poster.hidden = true;
  if (shown === -1) {
    const ms = now()-started;
    text('#ttff', ms < 1000 ? Math.round(ms)+' ms' : (ms/1000).toFixed(2)+' s');
    fpsSince = now();
    displayed = 0;
  }
  shown = position;
  lastDraw = now();
  status('');
  timeline();
}

// Requests are pull-based with 2-deep ping-pong pipelining on WebGPU so step k+1
// executes on the GPU while step k's async staging readback resolves. A stale
// completion frees its slot and can never overwrite a new clip or causal state.
function pump() {
  const maxInFlight = (gpuActive && !phoneMode) ? 2 : 1;
  while (!failure && active && preparedStreamId === streamId && ready &&
         inFlight < maxInFlight && next < availableChunks) {
    const firstFrame = next === 0 ? 0 : next*4-3;
    if (firstFrame > position + (playing ? Math.min(phoneMode ? 8 : 32, Math.max(4, capacity-4)) : 0)) break;
    const chunkIndex = next++;
    inFlight++;
    worker.postMessage({type:'step', id, streamId, index:chunkIndex, h:active.height/8, w:active.width/8});
  }
  if (inFlight > 0 && (shown < 0 || !hasFrame(position))) updateProgress();
}
worker.onerror = event => {
  status('');
  report(new Error(event.message || 'Decoder worker failed to load'));
};
worker.onmessage = ({data}) => {
  if (data.type === 'loading' || data.type === 'ready') {
    gpuActive = !!data.gpu;
    const label = data.gpu
      ? (data.native ? (phoneMode ? 'WASM · WebGPU INT8 · Phone' : 'WASM · WebGPU INT8') : 'WASM · WebGPU (ORT)')
      : 'WASM · CPU Fallback';
    text('#engine', label);
    $('#engine').title = data.detail || '';
    ready = data.type === 'ready';
    if (ready) {
      ensureScreen();
      if (active) capacity = computeCapacity(active.width, active.height);
    }
    pump();
    return;
  }
  if (data.type === 'progressive' || data.type === 'chunk' || data.type === 'loaded' ||
      data.type === 'prepared' || data.type === 'morphed' || data.type === 'load_error') {
    handleWorkerRequest(data);
    return;
  }
  if (data.type === 'reset') {
    ready = false;
    gpuActive = false;
    inFlight = 0;
    id++;
    next = 0;
    decoded = 0;
    clearFrames();
    shown = -1;
    prebuffered = false;
    ensureScreen();
    status('Restarting on CPU');
    return;
  }
  if (inFlight > 0) inFlight--;
  if (data.type === 'stale') {
    pump();
    return;
  }
  if (data.id != null && id !== data.id) return pump();
  if (data.type === 'error') {
    failure = data.message;
    status('');
    setPlaying(false);
    report(new Error(failure));
    return;
  }
  if (data.frames) {
    const idx = data.index;
    const start = idx === 0 ? 0 : idx*4-3;
    const evicted = [];
    data.frames.forEach((frame, i) => {
      if (start+i < total) frames.set(start+i, frame);
      else evicted.push(frame);
    });
    while (frames.size > capacity) {
      const oldestKey = frames.keys().next().value;
      const oldest = frames.get(oldestKey);
      frames.delete(oldestKey);
      if (oldest) evicted.push(oldest);
    }
    if (evicted.length) recycleFrameBuffers(evicted);
    if (idx + 1 > decoded) decoded = idx + 1;
  }
  $('#fps').title = 'Last synthesis step · '+data.ms.toFixed(1)+' ms';
  if (shown !== position) draw();
  pump();
};
worker.postMessage({
  type: 'init',
  url: new URL(MODEL_URL, document.baseURI).href,
  nativeUrl: NATIVE_MODEL_URL ? new URL(NATIVE_MODEL_URL, document.baseURI).href : null,
  phoneMode,
});
window.addEventListener('pagehide', () => {
  clearFrames();
  worker.postMessage({type: 'shutdown'});
});

function updateProgress() {
  const chunks = totalChunks || (slow ? 2*active.chunks-1 : active.chunks);
  const message = decoded >= availableChunks ? 'Receiving stream' : 'Synthesizing · chunk '+(decoded+1)+' / '+chunks;
  if ($('#status').hidden || $('#status').textContent !== message) status(message);
}
function animate(time) {
  rafId = null;
  if (!shouldAnimate()) return;
  const frameMs = 1000/active.fps;
  if (shown === position && time-lastDraw >= frameMs-1) {
    if (position === total-1) {
      setPlaying(false);
      return;
    } else if (hasFrame(position+1)) {
      if (!prebuffered && position === 0 && decoded < Math.min(3, totalChunks || availableChunks)) {
        pump();
      } else {
        if (!prebuffered) {
          prebuffered = true;
          fpsSince = time;
          displayed = 0;
          lastDraw = time - frameMs;
        }
        const due = lastDraw+frameMs;
        position++;
        draw();
        // Snap cadence to `time` after any buffer underrun so the next frame
        // does not fire 16 ms later in a burst.
        lastDraw = time - due > frameMs ? time : due;
        displayed++;
        if (time-fpsSince >= 500) {
          text('#fps', (displayed*1000/(time-fpsSince)).toFixed(1)+' fps');
          fpsSince = time;
          displayed = 0;
        }
        pump();
      }
    } else {
      updateProgress();
      pump();
    }
  }
  if (shouldAnimate()) {
    rafId = requestAnimationFrame(animate);
  }
}
document.addEventListener('visibilitychange', () => {
  if (document.hidden) {
    stopAnimate();
  } else {
    if (screen && shown === position && !canvas.hidden) screen.redraw(hd);
    if (shouldAnimate()) {
      fpsSince = lastDraw = now();
      displayed = 0;
      scheduleAnimate();
    }
  }
});
document.addEventListener('fullscreenchange', () => {
  if (screen && shown === position && !canvas.hidden) screen.redraw(hd);
});
if (typeof ResizeObserver !== 'undefined') {
  new ResizeObserver(() => {
    if (screen && shown === position && !canvas.hidden) screen.redraw(hd);
  }).observe(canvas);
}

function seek(n) {
  if (!active || preparedStreamId !== streamId) return;
  position = Math.min(total-1, Math.max(0, n));
  timeline();
  if (hasFrame(position)) {
    prebuffered = true;
    draw();
  } else {
    if (position < decoded*4-3) {
      // The requested frame has left the bounded cache. Rebuild from state zero.
      id++;
      next = 0;
      decoded = 0;
      clearFrames();
      shown = -1;
      prebuffered = false;
      started = now();
    }
    status('Seeking · frame '+(position+1));
  }
  pump();
}
function startPlayback(start, available, expected) {
  id++;
  next = decoded = position = 0;
  started = start;
  clearFrames();
  shown = -1;
  prebuffered = false;
  failure = null;
  preparedStreamId = streamId;
  availableChunks = available;
  totalChunks = expected;
  const contrast = +$('#contrast').value, warmth = +$('#warmth').value;
  pressed('#look', contrast !== 1 || warmth !== 0);
  total = (active.frames-1)*(slow ? 2 : 1)+1;
  capacity = computeCapacity(active.width, active.height);
  $('#seek').max = total-1;
  canvas.hidden = true;
  poster.hidden = !active.thumbnail;
  if (active.thumbnail) poster.src = './demos/'+active.thumbnail;
  stage.style.aspectRatio = active.width+'/'+active.height;
  text('#ttff', '—');
  text('#fps', '—');
  text('#title', active.title);
  text('#tier', active.quality ? 'NMR2 · Q'+active.quality : 'SLERP');
  text('#rate', Math.round(active.bytes*8*active.fps/active.frames/1000)+' kbps');
  updateResolution();
  timeline();
  status(ready ? 'Preparing decoder' : 'Loading LightTAE v2');
  setPlaying($('#bench').hidden);
}
function render(start = now()) {
  if (!active || !active.audit) return;
  const token = ++request;
  const nextStreamId = ++streamId;
  preparedStreamId = 0;
  availableChunks = 0;
  totalChunks = 0;
  stopAnimate();
  const contrast = +$('#contrast').value, warmth = +$('#warmth').value;
  pressed('#look', contrast !== 1 || warmth !== 0);
  pendingRequest = {kind:'prepare', token, streamId:nextStreamId, start};
  status(slow ? 'Interpolating 2× slow-mo' : contrast !== 1 || warmth !== 0 ? 'Applying latent grade' : 'Preparing decoder');
  worker.postMessage({type:'prepare', reqId:token, streamId:nextStreamId, slow, contrast, warmth});
}

function audit(clip) {
  const keys = {p_chunks:'P-chunks', i_chunk:'Intra chunks', scales:'Scales & KLT',
    metadata:'Metadata', chunk_index:'Chunk index', header:'Header'};
  $('#segments').replaceChildren();
  $('#audit').replaceChildren();
  for (const [key,label] of Object.entries(keys)) {
    const n = clip.audit[key], section = document.createElement('span');
    section.style.flex = n;
    section.title = label+' · '+n+' B';
    $('#segments').append(section);
    const item = document.createElement('div');
    item.innerHTML = '<i></i>'+label+'<b>'+n.toLocaleString('en-US')+' B</b>';
    $('#audit').append(item);
  }
  const sum = Object.values(clip.audit).reduce((a,b) => a+b);
  text('#accounted', (100*sum/clip.bytes).toFixed(0)+'% accounted');
  text('#wire', sum.toLocaleString('en-US')+' B · '+(clip.quality ? clip.chunks+' chunks' : 'two source files'));
  text('#timing', 'WASM · '+clip.ms.toFixed(1)+' ms');
}

function enableControls() {
  $('#slow').disabled = $('#look').disabled = false;
  $('#blend').disabled = !$('#to').value;
}

function begin(clip, start, available, expected) {
  active = clip;
  document.querySelectorAll('.clip').forEach(el => el.setAttribute('aria-pressed', el.dataset.name === clip.name));
  startPlayback(start, available, expected);
}

function handleWorkerRequest(data) {
  if (!pendingRequest || data.reqId !== request || data.reqId !== pendingRequest.token) return;
  const req = pendingRequest;
  if (data.type === 'load_error') {
    pendingRequest = null;
    if (active && !active.audit) {
      id++;
      preparedStreamId = 0;
      availableChunks = 0;
      totalChunks = 0;
      active = null;
      setPlaying(false);
      status('');
    }
    report(new Error(data.message));
    enableControls();
    return;
  }
  if (data.type === 'progressive') {
    const clip = {...req.info, ...data.clip};
    begin(clip, req.start, data.availableChunks, data.totalChunks);
    $('details').hidden = true;
    $('#slow').disabled = $('#look').disabled = $('#blend').disabled = true;
    return;
  }
  if (data.type === 'chunk') {
    if (preparedStreamId === data.streamId) {
      availableChunks = data.availableChunks;
      pump();
    }
    return;
  }
  if (data.type === 'loaded') {
    pendingRequest = null;
    const clip = {...req.info, ...data.clip};
    if (!req.info.file) {
      demos.set(req.info.name, clip);
    } else if (!demos.has(req.info.name)) {
      // Retain only the File handle for local morph choices.
      demos.set(req.info.name, {...req.info, width:clip.width, height:clip.height});
      $('#from').add(new Option(req.info.title, req.info.name));
      $('#from').value = req.info.name;
      choices();
    }
    if (data.progressive && active && preparedStreamId === data.streamId) {
      active = clip;
      availableChunks = data.availableChunks;
      totalChunks = data.totalChunks;
      pump();
    } else {
      begin(clip, req.start, data.availableChunks, data.totalChunks);
    }
    audit(clip);
    $('details').hidden = false;
    enableControls();
    return;
  }
  if (data.type === 'prepared') {
    pendingRequest = null;
    startPlayback(req.start, data.availableChunks, data.totalChunks);
    return;
  }
  if (data.type === 'morphed') {
    pendingRequest = null;
    text('#blendTime', 'SLERP · '+data.morphMs.toFixed(1)+' ms · '+data.morphChunks+' chunks');
    const clip = {...req.aInfo, ...data.clip, name:'', title:req.aInfo.title+' → '+req.bInfo.title, quality:null};
    begin(clip, req.start, data.availableChunks, data.totalChunks);
    audit(clip);
    $('details').hidden = false;
    enableControls();
  }
}

function select(info, start = now()) {
  const token = ++request;
  const nextStreamId = ++streamId;
  clearTimeout(timer);
  $('#error').hidden = true;
  const contrast = +$('#contrast').value, warmth = +$('#warmth').value;
  pendingRequest = {kind:'load', token, streamId:nextStreamId, info, start};
  worker.postMessage({
    type: 'load',
    reqId: token,
    streamId: nextStreamId,
    key: info.name,
    url: info.file ? null : demoUrl(info.name),
    file: info.file || null,
    bytes: info.file?.size ?? info.bytes,
    slow,
    contrast,
    warmth,
  });
}

function gallery() {
  for (const info of demos.values()) {
    const button = document.createElement('button');
    button.className = 'clip';
    button.dataset.name = info.name;
    button.innerHTML = '<img alt=""><span><b></b><small></small></span><i></i>';
    button.querySelector('img').src = './demos/'+info.thumbnail;
    button.querySelector('b').textContent = info.title;
    button.querySelector('small').textContent = kb(info.bytes)+'  ·  '+(info.frames/info.fps).toFixed(1)+' s';
    icon(button.querySelector('i'), 'play');
    button.onclick = () => select(demos.get(info.name));
    $('#clips').append(button);
  }
}

function choices() {
  const from = demos.get($('#from').value);
  const old = $('#to').value;
  const options = [...demos.values()].filter(c => c.name !== from.name && c.width === from.width && c.height === from.height);
  $('#to').replaceChildren(...options.map(c => new Option(c.title, c.name)));
  if (options.some(c => c.name === old)) $('#to').value = old;
  for (const [selector, clip] of [['#first',from],['#second',demos.get($('#to').value)]]) {
    $(selector).hidden = !clip?.thumbnail;
    if (clip?.thumbnail) $(selector).src = './demos/'+clip.thumbnail;
  }
  $('#blend').disabled = !options.length;
  text('#blendTime', options.length ? '' : 'No second clip at this resolution');
}
$('#from').onchange = $('#to').onchange = choices;
$('#blend').onclick = () => {
  const token = ++request, nextStreamId = ++streamId, start = now();
  clearTimeout(timer);
  $('#error').hidden = true;
  const k = +$('#length').value;
  const [aInfo, bInfo] = [$('#from').value, $('#to').value].map(name => demos.get(name));
  if (!aInfo || !bInfo) return;
  const contrast = +$('#contrast').value, warmth = +$('#warmth').value;
  pendingRequest = {kind:'morph', token, streamId:nextStreamId, aInfo, bInfo, start};
  text('#blendTime', 'Morphing in worker…');
  worker.postMessage({
    type: 'morph',
    reqId: token,
    streamId: nextStreamId,
    a: {key:aInfo.name, url:aInfo.file ? null : demoUrl(aInfo.name), file:aInfo.file || null, bytes:aInfo.file?.size ?? aInfo.bytes},
    b: {key:bInfo.name, url:bInfo.file ? null : demoUrl(bInfo.name), file:bInfo.file || null, bytes:bInfo.file?.size ?? bInfo.bytes},
    transitionChunks: k,
    slow,
    contrast,
    warmth,
  });
};

function toggle() {
  if (failure && active) return render();
  if (!playing && position === total-1) seek(0);
  setPlaying(!playing);
}
$('#play').onclick = toggle;
$('#restart').onclick = () => { seek(0); setPlaying(true); };
$('#seek').oninput = e => seek(+e.target.value);
$('#full').onclick = () => document.fullscreenElement ? document.exitFullscreen() : stage.requestFullscreen();
$('#full').hidden = !document.fullscreenEnabled;
$('#slow').onclick = () => { slow = !slow; pressed('#slow',slow); render(); };
function updateResolution() {
  if (active) text('#resolution', active.width*(hd?2:1)+' × '+active.height*(hd?2:1));
}
$('#hd').onclick = () => {
  hd = !hd;
  pressed('#hd', hd);
  updateResolution();
  draw();
};
if ($('#phone')) {
  pressed('#phone', phoneMode);
  $('#phone').onclick = () => {
    phoneMode = !phoneMode;
    pressed('#phone', phoneMode);
    if (phoneMode && hd) {
      hd = false;
      pressed('#hd', false);
      updateResolution();
    }
    ready = false;
    inFlight = 0;
    id++;
    next = 0;
    decoded = 0;
    clearFrames();
    shown = -1;
    prebuffered = false;
    if (active) capacity = computeCapacity(active.width, active.height);
    status(phoneMode ? 'Switching to Phone mode' : 'Switching to Desktop mode');
    worker.postMessage({type: 'setPhoneMode', phoneMode});
  };
}
function showLook(open) {
  $('#grade').hidden = !open;
  $('#look').setAttribute('aria-expanded', open);
}
$('#look').onclick = () => showLook($('#grade').hidden);
document.addEventListener('click', e => { if (!e.target.closest('#grade,#look')) showLook(false); });
let timer;
function grade() {
  text('#cv', (+$('#contrast').value).toFixed(2));
  text('#wv', (+$('#warmth').value).toFixed(2));
  clearTimeout(timer);
  timer = setTimeout(() => render(), 240);
}
$('#contrast').oninput = $('#warmth').oninput = grade;
$('#reset').onclick = () => { $('#contrast').value = 1; $('#warmth').value = 0; grade(); };
text('#cv','1.00');
text('#wv','0.00');
$('#help').onclick = () => $('dialog').showModal();
$('#close').onclick = () => $('dialog').close();
document.addEventListener('keydown', e => {
  if (e.key === 'Escape') showLook(false);
  if (e.code === 'Space' && e.target === document.body && !$('#workspace').hidden && !$('dialog').open) {
    e.preventDefault();
    toggle();
  }
});
function tab(name) {
  document.querySelectorAll('nav button').forEach(b => b.setAttribute('aria-pressed', b.dataset.tab === name));
  $('#workspace').hidden = name === 'bench';
  $('#bench').hidden = name !== 'bench';
  $('#library').hidden = name !== 'watch';
  $('#morph').hidden = name !== 'morph';
  if (name === 'bench') {
    setPlaying(false);
    benchmarks(active?.name).catch(report);
  }
}
document.querySelectorAll('nav button').forEach(b => b.onclick = () => tab(b.dataset.tab));
function openFile(file) {
  if (!file) return;
  if (file.size > 128*1024*1024) return report(Error('File exceeds the 128 MB player limit'));
  tab('watch');
  select({name:'local-'+(request+1), file, title:file.name});
}
$('#open').onclick = () => $('#file').click();
$('#file').onchange = e => { openFile(e.target.files[0]); e.target.value = ''; };
window.ondragover = e => { e.preventDefault(); $('#drop').hidden = false; };
window.ondragleave = e => { if (!e.relatedTarget) $('#drop').hidden = true; };
window.ondrop = e => { e.preventDefault(); $('#drop').hidden = true; openFile(e.dataTransfer.files[0]); };

try {
  const manifest = await (await fetch('./demos/manifest.json')).json();
  for (const clip of manifest) {
    demos.set(clip.name, clip);
    $('#from').add(new Option(clip.title, clip.name));
  }
  choices();
  gallery();
  select(manifest[0]);
} catch (err) { report(err); }
