import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {mkdtempSync, readFileSync, rmSync, existsSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import init from './build/nmr_wasm.js';
import {auditNmrl, readStream, decodeChunks, applyLatentGrade, morphLatentStreams, slerpInterpolate2x} from './src/nmr2_unpacker.js';

const root = fileURLToPath(new URL('../', import.meta.url));
const python = process.env.PYTHON || (existsSync(root+'.venv/bin/python') ? root+'.venv/bin/python' : 'python3');
const dir = mkdtempSync(join(tmpdir(), 'nmr2-'));
const wasm = await init();
function compare(name, chunks) {
  const b = readFileSync(join(dir, name));
  const expected = new Float32Array(b.buffer, b.byteOffset, b.byteLength/4);
  let max = 0, pos = 0;
  for (const z of chunks) for (let i=0; i<z.length; i++) max = Math.max(max, Math.abs(z[i]-expected[pos++]));
  assert.equal(pos, expected.length);
  assert(max < 1e-4, name+' max error '+max);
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
    const chunks = [...decodeChunks(bytes, wasm)];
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
    }
  }
  console.log('Mean warmed unpack', (total/count).toFixed(3), 'ms/chunk');
} finally {
  rmSync(dir, {recursive:true, force:true});
}
