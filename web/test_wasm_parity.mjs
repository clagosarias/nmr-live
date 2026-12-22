import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {mkdtempSync, readFileSync, rmSync, existsSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import init from './build/nmr_wasm.js';
import {
  auditNmrl,
  readStream,
  decodeChunks,
  parseNmrl,
  applyLatentGrade,
  morphLatentStreams,
  slerpInterpolate2x,
  mcSlerpInterpolate,
} from './src/nmr2_unpacker.js';

const root = fileURLToPath(new URL('../', import.meta.url));
const python = process.env.PYTHON || (existsSync(root+'.venv/bin/python') ? root+'.venv/bin/python' : 'python3');
const dir = mkdtempSync(join(tmpdir(), 'nmr2-'));
const wasm = await init();
function compare(name, chunks, tol = 1e-4) {
  const b = readFileSync(join(dir, name));
  const expected = new Float32Array(b.buffer, b.byteOffset, b.byteLength/4);
  let max = 0, pos = 0;
  for (const z of chunks) for (let i=0; i<z.length; i++) max = Math.max(max, Math.abs(z[i]-expected[pos++]));
  assert.equal(pos, expected.length);
  assert(max < tol, name+' max error '+max+' >= '+tol);
  return max;
}

try {
  const cases = execFileSync(python, [root+'web/parity_reference.py', dir], {encoding:'utf8'}).trim().split('\n');
  assert(cases.length >= 8);
  let total = 0, count = 0;
  for (const line of cases) {
    const [path, name, audit] = JSON.parse(line);
    const bytes = readFileSync(path);
    assert.deepEqual(auditNmrl(bytes), audit);
    assert.throws(() => auditNmrl(bytes.subarray(0,-1)));
    const header = parseNmrl(bytes);
    const motions = [];
    const chunks = [...decodeChunks(bytes, wasm, header, {onMotion: mv => motions.push(mv)})];
    assert.equal(motions.length, chunks.length);
    const max = compare(name, chunks);
    // Split both the fixed header and payloads, including across length fields.
    let cursor = 0;
    const fragmented = new ReadableStream({
      pull(controller) {
        if (cursor === bytes.length) return controller.close();
        const length = cursor < 30 ? 7 : 4093;
        const fragment = bytes.subarray(cursor, cursor+length);
        cursor += fragment.length;
        controller.enqueue(fragment);
      }
    });
    let seen = 0;
    const streamed = await readStream(fragmented, bytes.length, wasm, h => {
      assert.equal(h.n_chunks, chunks.length);
    }, chunk => {
      if (seen === 0 && chunks.length > 1) assert(cursor < bytes.length);
      assert.deepEqual(chunk, chunks[seen++]);
    });
    assert.equal(seen, chunks.length);
    assert.deepEqual(streamed.audit, audit);
    const start = performance.now();
    for (let round=0; round<5; round++) for (const _ of decodeChunks(bytes, wasm)) count++;
    const ms = performance.now()-start;
    total += ms;
    console.log(name, chunks.length, 'chunks, audit exact, max_abs_err', max.toExponential(3),
      (ms/5/chunks.length).toFixed(3), 'ms/chunk');
    if (name === 'modern') {
      compare('slow', slerpInterpolate2x(chunks));
      compare('look', applyLatentGrade(chunks, 1.2, -.5));
      compare('blend', morphLatentStreams(chunks.slice(0,8), chunks.slice(8), 3).slice(5,8));
      compare('slow', slerpInterpolate2x(chunks, wasm));
      compare('look', applyLatentGrade(chunks, 1.2, -.5, wasm));
      compare('blend', morphLatentStreams(chunks.slice(0,8), chunks.slice(8), 3, wasm).slice(5,8));
      const mc2 = mcSlerpInterpolate(chunks, {factor: 2, motions, latH: header.lat_h, latW: header.lat_w, wasm});
      const mc4 = mcSlerpInterpolate(chunks, {factor: 4, motions, latH: header.lat_h, latW: header.lat_w, wasm});
      const err2 = compare('mc_slow2x', mc2, 2e-5);
      const err4 = compare('mc_slow4x', mc4, 2e-5);
      // Verify slerpInterpolate2x options path matches mcSlerpInterpolate bit-for-bit
      const via2x = slerpInterpolate2x(chunks, wasm, {motions, latH: header.lat_h, latW: header.lat_w});
      assert.equal(via2x.length, mc2.length);
      for (let i = 0; i < mc2.length; i++) assert.deepEqual(via2x[i], mc2[i]);
      // Verify intra/cut chunks (motions[t] === null) match unwarped SLERP
      const slerp2 = slerpInterpolate2x(chunks, wasm);
      for (let t = 1; t < motions.length; t++) {
        if (motions[t] === null) assert.deepEqual(mc2[2 * t - 1], slerp2[2 * t - 1]);
      }
      console.log('modern MC-SLERP parity: 2x max_err', err2.toExponential(3), '4x max_err', err4.toExponential(3));
    } else if (name === 'alpine_lake') {
      const t0 = performance.now();
      const mc2 = mcSlerpInterpolate(chunks, {factor: 2, motions, latH: header.lat_h, latW: header.lat_w, wasm});
      const ms2 = performance.now() - t0;
      const mc4 = mcSlerpInterpolate(chunks, {factor: 4, motions, latH: header.lat_h, latW: header.lat_w, wasm});
      const err2 = compare('alpine_mc_slow2x', mc2, 1e-5);
      const err4 = compare('alpine_mc_slow4x', mc4, 1e-5);
      console.log('alpine_lake MC-SLERP parity: 2x max_err', err2.toExponential(3),
        '4x max_err', err4.toExponential(3), `(${(ms2 / (chunks.length - 1)).toFixed(3)} ms/mid)`);
    } else if (name === 'prog') {
      assert.notEqual(header.flags & 0x20, 0, 'Expected NMR2_FLAG_PROGRESSIVE_KLT (0x20)');
      const t0Chunks = [...decodeChunks(bytes, wasm, header, {maxTier: 0})];
      const t1Chunks = [...decodeChunks(bytes, wasm, header, {maxTier: 1})];
      const errT0 = compare('prog_t0', t0Chunks, 1e-5);
      const errT1 = compare('prog_t1', t1Chunks, 1e-5);
      console.log('prog logical maxTier parity: T0 max_err', errT0.toExponential(3), 'T1 max_err', errT1.toExponential(3));
    }
  }
  console.log('Mean warmed unpack', (total/count).toFixed(3), 'ms/chunk');
} finally {
  rmSync(dir, {recursive:true, force:true});
}
