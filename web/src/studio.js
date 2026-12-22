import {MODEL_URL, NATIVE_MODEL_URL} from '../config.js';
import {display} from './display.js';
import {benchmarks} from './benchmarks.js';
import {PROFILES, detectDefaultProfileName} from './profiles.js';
import {PlaybackFSM} from './playback_fsm.js';

const $ = selector => document.querySelector(selector);
const text = (selector, value) => { $(selector).textContent = value; };
const pressed = (selector, value) => $(selector).setAttribute('aria-pressed', value);
const icon = (el, name) => el.style.setProperty('--icon', 'url("./icons/'+name+'.svg")');
document.querySelectorAll('[data-icon]').forEach(el => icon(el, el.dataset.icon));
const kb = bytes => (bytes/1024).toFixed(1)+' KB';
const clock = seconds => Math.floor(seconds/60)+':'+String(Math.floor(seconds%60)).padStart(2,'0');
const now = () => performance.now();
const demoUrl = name => new URL('./demos/'+name, document.baseURI).href;

const fsm = new PlaybackFSM(detectDefaultProfileName());
const stage = $('#stage'), poster = $('#poster');
const canvas = $('canvas');
let screen = null;
const worker = new Worker(new URL('./decoder.js', import.meta.url), {type:'module'});
const demos = new Map();
let request = 0;
let slow = 1, hd = false;
let lastDraw = 0, fpsSince = 0, displayed = 0;
let rafId = null;
let pendingRequest = null;

function postRecycled(buffers) {
  if (buffers && buffers.length) {
    worker.postMessage({type: 'recycle', buffers}, buffers);
  }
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
function stopAnimate() {
  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
}
function scheduleAnimate() {
  if (!fsm.shouldAnimate(document.hidden)) {
    stopAnimate();
    return;
  }
  if (rafId === null) {
    rafId = requestAnimationFrame(animate);
  }
}
function setPlaying(value) {
  fsm.setPlaying(value);
  const label = fsm.playing ? 'Pause' : 'Play';
  $('#play').setAttribute('aria-label', label);
  $('#play').title = label;
  icon($('#play i'), fsm.playing ? 'pause' : 'play');
  fpsSince = lastDraw = now();
  displayed = 0;
  if (!fsm.playing) {
    stopAnimate();
    text('#fps', 'Paused');
    if (fsm.shown === fsm.position) status('');
  } else if (fsm.active) {
    text('#fps', '—');
    scheduleAnimate();
  }
  pump();
}

function timeline() {
  $('#seek').value = fsm.position;
  $('#seek').style.setProperty('--played', (100*fsm.position/Math.max(1, fsm.total-1))+'%');
  text('#clock', clock(fsm.position/fsm.active.fps)+' / '+clock(fsm.total/fsm.active.fps));
  text('#counter', (fsm.position+1)+' / '+fsm.total+' frames');
}

function draw() {
  if (!fsm.active || !fsm.hasFrame(fsm.position)) return;
  ensureScreen();
  screen.draw(fsm.getFrame(fsm.position), fsm.active.width, fsm.active.height, hd);
  canvas.hidden = false;
  poster.hidden = true;
  if (fsm.shown === -1) {
    const ms = now() - fsm.started;
    text('#ttff', ms < 1000 ? Math.round(ms)+' ms' : (ms/1000).toFixed(2)+' s');
    fpsSince = now();
    displayed = 0;
  }
  fsm.shown = fsm.position;
  lastDraw = now();
  status('');
  timeline();
}

// Requests are pull-based with profile-controlled concurrency (2-deep ping-pong on Desktop,
// 1-deep on Phone). A stale completion frees its slot and can never overwrite a new clip.
function pump() {
  const jobs = fsm.drainPumpRequests();
  for (const job of jobs) worker.postMessage(job);
  if (fsm.inFlight > 0 && (fsm.shown < 0 || !fsm.hasFrame(fsm.position))) updateProgress();
}

worker.onerror = event => {
  status('');
  report(new Error(event.message || 'Decoder worker failed to load'));
};
worker.onmessage = ({data}) => {
  if (data.type === 'loading' || data.type === 'ready') {
    fsm.onEngineStatus(data);
    const label = data.gpu
      ? (data.native ? (fsm.phoneMode ? 'WASM · WebGPU INT8 · Phone' : 'WASM · WebGPU INT8') : 'WASM · WebGPU (ORT)')
      : 'WASM · CPU Fallback';
    text('#engine', label);
    $('#engine').title = data.detail || '';
    if (fsm.ready) ensureScreen();
    pump();
    return;
  }
  if (data.type === 'progressive' || data.type === 'chunk' || data.type === 'loaded' ||
      data.type === 'prepared' || data.type === 'morphed' || data.type === 'load_error') {
    handleWorkerRequest(data);
    return;
  }
  if (data.type === 'reset') {
    const {recycled, statusText} = fsm.onWorkerReset(data.reason);
    postRecycled(recycled);
    ensureScreen();
    status(statusText);
    return;
  }
  const res = fsm.onStepResponse(data);
  postRecycled(res.recycled);
  if (res.action === 'pump') {
    pump();
    return;
  }
  if (res.action === 'error') {
    status('');
    setPlaying(false);
    report(new Error(res.message));
    return;
  }
  $('#fps').title = 'Last synthesis step · '+data.ms.toFixed(1)+' ms';
  if (res.needsDraw) draw();
  pump();
};
worker.postMessage({
  type: 'init',
  url: new URL(MODEL_URL, document.baseURI).href,
  nativeUrl: NATIVE_MODEL_URL ? new URL(NATIVE_MODEL_URL, document.baseURI).href : null,
  profile: fsm.profile.name,
  phoneMode: fsm.phoneMode,
});
window.addEventListener('pagehide', () => {
  postRecycled(fsm.clearFrames());
  worker.postMessage({type: 'shutdown'});
});

function updateProgress() {
  const chunks = fsm.totalChunks || ((fsm.active.chunks - 1) * slow + 1);
  const message = fsm.decoded >= fsm.availableChunks
    ? 'Receiving stream'
    : 'Synthesizing · chunk '+(fsm.decoded+1)+' / '+chunks;
  if ($('#status').hidden || $('#status').textContent !== message) status(message);
}
function animate(time) {
  rafId = null;
  if (!fsm.shouldAnimate(document.hidden)) return;
  const frameMs = 1000/fsm.active.fps;
  if (fsm.shown === fsm.position && time-lastDraw >= frameMs-1) {
    if (fsm.position === fsm.total-1) {
      setPlaying(false);
      return;
    } else if (fsm.hasFrame(fsm.position+1)) {
      if (!fsm.isPrebufferReady()) {
        pump();
      } else {
        if (!fsm.prebuffered) {
          fsm.prebuffered = true;
          fsm.phase = 'playing';
          fpsSince = time;
          displayed = 0;
          lastDraw = time - frameMs;
        }
        const due = lastDraw+frameMs;
        fsm.position++;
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
  if (fsm.shouldAnimate(document.hidden)) {
    rafId = requestAnimationFrame(animate);
  }
}
document.addEventListener('visibilitychange', () => {
  if (document.hidden) {
    stopAnimate();
  } else {
    if (screen && fsm.shown === fsm.position && !canvas.hidden) screen.redraw(hd);
    if (fsm.shouldAnimate(document.hidden)) {
      fpsSince = lastDraw = now();
      displayed = 0;
      scheduleAnimate();
    }
  }
});
document.addEventListener('fullscreenchange', () => {
  if (screen && fsm.shown === fsm.position && !canvas.hidden) screen.redraw(hd);
});
if (typeof ResizeObserver !== 'undefined') {
  new ResizeObserver(() => {
    if (screen && fsm.shown === fsm.position && !canvas.hidden) screen.redraw(hd);
  }).observe(canvas);
}

function seek(n) {
  const res = fsm.seek(n, now());
  if (!res.accepted) return;
  postRecycled(res.recycled);
  timeline();
  if (res.hit) {
    draw();
  } else {
    status('Seeking · frame '+(fsm.position+1));
  }
  pump();
}
function startPlayback(clip, start, available, expected) {
  const recycled = fsm.startPlayback(clip, {
    start,
    available,
    expected,
    slow,
    playing: $('#bench').hidden,
  });
  postRecycled(recycled);
  const contrast = +$('#contrast').value, warmth = +$('#warmth').value;
  pressed('#look', contrast !== 1 || warmth !== 0);
  $('#seek').max = fsm.total-1;
  canvas.hidden = true;
  poster.hidden = !clip.thumbnail;
  if (clip.thumbnail) poster.src = './demos/'+clip.thumbnail;
  stage.style.aspectRatio = clip.width+'/'+clip.height;
  text('#ttff', '—');
  text('#fps', '—');
  text('#title', clip.title);
  text('#tier', clip.quality ? 'NMR2 · Q'+clip.quality : 'SLERP');
  text('#rate', Math.round(clip.bytes*8*clip.fps/clip.frames/1000)+' kbps');
  updateResolution();
  timeline();
  status(fsm.ready ? 'Preparing decoder' : 'Loading LightTAE v2');
  setPlaying($('#bench').hidden);
}
function render(start = now()) {
  if (!fsm.active || !fsm.active.audit) return;
  const token = ++request;
  const nextStreamId = fsm.beginPrepare();
  stopAnimate();
  const contrast = +$('#contrast').value, warmth = +$('#warmth').value;
  pressed('#look', contrast !== 1 || warmth !== 0);
  pendingRequest = {kind:'prepare', token, streamId:nextStreamId, start};
  status(slow > 1 ? `Interpolating ${slow}× MC-SLERP` : contrast !== 1 || warmth !== 0 ? 'Applying latent grade' : 'Preparing decoder');
  worker.postMessage({type:'prepare', reqId:token, streamId:nextStreamId, slow: slow > 1, slowFactor: slow, contrast, warmth});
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
  document.querySelectorAll('.clip').forEach(el => el.setAttribute('aria-pressed', el.dataset.name === clip.name));
  startPlayback(clip, start, available, expected);
}

function handleWorkerRequest(data) {
  if (!pendingRequest || data.reqId !== request || data.reqId !== pendingRequest.token) return;
  const req = pendingRequest;
  if (data.type === 'load_error') {
    pendingRequest = null;
    const {clearedActive, recycled} = fsm.onLoadError();
    postRecycled(recycled);
    if (clearedActive) {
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
    if (fsm.preparedStreamId === data.streamId) {
      fsm.availableChunks = data.availableChunks;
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
    if (data.progressive && fsm.active && fsm.preparedStreamId === data.streamId) {
      fsm.active = clip;
      fsm.availableChunks = data.availableChunks;
      fsm.totalChunks = data.totalChunks;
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
    startPlayback(fsm.active, req.start, data.availableChunks, data.totalChunks);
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
  const nextStreamId = ++fsm.streamId;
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
    slow: slow > 1,
    slowFactor: slow,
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
  const token = ++request, nextStreamId = ++fsm.streamId, start = now();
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
    slow: slow > 1,
    slowFactor: slow,
    contrast,
    warmth,
  });
};

function toggle() {
  if (fsm.failure && fsm.active) return render();
  if (!fsm.playing && fsm.position === fsm.total-1) seek(0);
  setPlaying(!fsm.playing);
}
$('#play').onclick = toggle;
$('#restart').onclick = () => { seek(0); setPlaying(true); };
$('#seek').oninput = e => seek(+e.target.value);
$('#full').onclick = () => document.fullscreenElement ? document.exitFullscreen() : stage.requestFullscreen();
$('#full').hidden = !document.fullscreenEnabled;
$('#slow').onclick = () => {
  slow = slow === 1 ? 2 : (slow === 2 ? 4 : 1);
  pressed('#slow', slow > 1);
  const slowBtn = $('#slow');
  const slowIcon = slowBtn.querySelector('i');
  slowBtn.replaceChildren(slowIcon, document.createTextNode(slow === 1 ? '2× Slow-Mo' : `${slow}× MC-SLERP`));
  render();
};
function updateResolution() {
  if (fsm.active) text('#resolution', fsm.active.width*(hd?2:1)+' × '+fsm.active.height*(hd?2:1));
}
$('#hd').onclick = () => {
  hd = !hd;
  pressed('#hd', hd);
  updateResolution();
  draw();
};
if ($('#phone')) {
  pressed('#phone', fsm.phoneMode);
  $('#phone').onclick = () => {
    const nextProfile = fsm.phoneMode ? PROFILES.desktop : PROFILES.phone;
    pressed('#phone', nextProfile.phoneMode);
    if (nextProfile.phoneMode && hd) {
      hd = false;
      pressed('#hd', false);
      updateResolution();
    }
    postRecycled(fsm.setProfile(nextProfile));
    status(nextProfile.phoneMode ? 'Switching to Phone mode' : 'Switching to Desktop mode');
    worker.postMessage({type: 'setProfile', profile: nextProfile.name, phoneMode: nextProfile.phoneMode});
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
    benchmarks(fsm.active?.name).catch(report);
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
