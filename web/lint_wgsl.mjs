// Static WGSL cross-browser portability linter (P5 + Phase 1.2).
// Catches WebKit/Safari WGSL compiler pitfalls that Dawn silently permits:
//   1. Missing `enable f16;` when f16 types or half literals are used
//   2. Missing `enable subgroups;` when subgroup builtins are used
//   3. Chained dynamic vector indexing (e.g. `buf[i][dynLane]`)
//   4. Dynamic indexing into vector variables (`vecVar[loopVar]`)
//   5. Runtime indexing into immutable `let arr = array<...>` (WebKit requires `var`)
//   6. Missing valid stage entry point (`@compute @workgroup_size(...)`, `@vertex`, or `@fragment`) or unbalanced braces

import {realpathSync} from 'node:fs';
import {pathToFileURL} from 'node:url';
import {WGSL_SHADERS, WGSL_OPTIONAL_SHADERS} from './src/lighttae_webgpu.js';
import {WGSL_PRESENT_SHADERS} from './src/webgpu_present.js';
import {PACK_RGBA8_WGSL} from './src/backends/ort_webgpu.js';

function stripComments(src) {
  return src.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/[^\n]*/g, '');
}

function isConstIndex(expr) {
  return /^\s*\d+u?\s*$/.test(expr);
}

export function lintWgslShader(name, rawCode) {
  const errors = [];
  const code = stripComments(rawCode);

  // 1. Balanced braces
  let depth = 0;
  for (const ch of code) {
    if (ch === '{') depth++;
    else if (ch === '}') depth--;
    if (depth < 0) {
      errors.push(`${name}: unexpected closing brace`);
      break;
    }
  }
  if (depth !== 0) errors.push(`${name}: unbalanced braces (depth=${depth})`);

  // 2. Entry point check (supports @compute @workgroup_size(...), @vertex, and @fragment)
  const hasComputeTag = /@compute\b/.test(code);
  const hasComputeEntry = /@compute\s+@workgroup_size\s*\(/.test(code);
  const hasVertexEntry = /@vertex\b/.test(code);
  const hasFragmentEntry = /@fragment\b/.test(code);
  if (hasComputeTag && !hasComputeEntry) {
    errors.push(`${name}: @compute shader missing @workgroup_size(...)`);
  }
  if (!hasComputeEntry && !hasVertexEntry && !hasFragmentEntry) {
    errors.push(`${name}: missing @compute @workgroup_size(...), @vertex, or @fragment entry point`);
  }

  // 3. f16 extension check
  const usesF16 = /\bf16\b|\b\d+\.\d+h\b/.test(code);
  const hasEnableF16 = /\benable\s+f16\s*;/.test(code);
  if (usesF16 && !hasEnableF16) {
    errors.push(`${name}: uses f16 without 'enable f16;'`);
  }

  // 3b. subgroups extension check
  const usesSubgroups = /\bsubgroup(?:Add|All|And|Any|Ballot|Broadcast|BroadcastFirst|Elect|ExclusiveAdd|ExclusiveMul|InclusiveAdd|InclusiveMul|Max|Min|Mul|Or|Shuffle|ShuffleDown|ShuffleUp|ShuffleXor|Xor)\s*\(/.test(code);
  const hasEnableSubgroups = /\benable\s+subgroups\s*;/.test(code);
  if (usesSubgroups && !hasEnableSubgroups) {
    errors.push(`${name}: uses subgroup builtins without 'enable subgroups;'`);
  }

  // 4. Chained indexing `ident[...][...]` where second index is non-constant
  const chainedRe = /\b([A-Za-z_]\w*)\s*\[([^\]]+)\]\s*\[([^\]]+)\]/g;
  for (const m of code.matchAll(chainedRe)) {
    if (!isConstIndex(m[3])) {
      errors.push(`${name}: non-constant chained vector/element index '${m[0]}' (rejected by WebKit WGSL)`);
    }
  }

  // 5. Dynamic indexing into vec2/vec3/vec4 locals (e.g. `var acc = vec4<f32>(...); acc[c]`)
  const vecVars = new Set();
  const vecDeclRe = /\b(?:var|let)\s+([A-Za-z_]\w*)(?:\s*:\s*vec[234]<[^>]+>|\s*=\s*vec[234](?:<[^>]+>)?\s*\()/g;
  for (const m of code.matchAll(vecDeclRe)) {
    vecVars.add(m[1]);
  }
  for (const v of vecVars) {
    const idxRe = new RegExp(`\\b${v}\\s*\\[([^\\]]+)\\]`, 'g');
    for (const m of code.matchAll(idxRe)) {
      if (!isConstIndex(m[1])) {
        errors.push(`${name}: dynamic vector indexing '${m[0]}' (use explicit .x/.y/.z/.w or select() for WebKit)`);
      }
    }
  }

  // 6. Runtime indexing into immutable `let arr = array<...>` (WebKit requires `var`)
  const immArrays = new Set();
  const immArrRe = /\blet\s+([A-Za-z_]\w*)\s*(?::\s*array<[^>]+>)?\s*=\s*array\s*</g;
  for (const m of code.matchAll(immArrRe)) {
    immArrays.add(m[1]);
  }
  for (const arrName of immArrays) {
    const idxRe = new RegExp(`\\b${arrName}\\s*\\[([^\\]]+)\\]`, 'g');
    for (const m of code.matchAll(idxRe)) {
      if (!isConstIndex(m[1])) {
        errors.push(`${name}: dynamic index into immutable 'let ${arrName} = array<...>' ('${m[0]}'; declare as 'var' for WebKit)`);
      }
    }
  }

  return errors;
}

export function lintAllWgsl() {
  const shaders = {
    ...WGSL_SHADERS,
    ...WGSL_OPTIONAL_SHADERS,
    ...WGSL_PRESENT_SHADERS,
    PACK_RGBA8_WGSL,
  };
  const allErrors = [];
  for (const [name, code] of Object.entries(shaders)) {
    allErrors.push(...lintWgslShader(name, code));
  }
  return {count: Object.keys(shaders).length, errors: allErrors};
}

if (process.argv[1] && import.meta.url === pathToFileURL(realpathSync(process.argv[1])).href) {
  const {count, errors} = lintAllWgsl();
  if (errors.length) {
    console.error('WGSL portability lint failed:\n' + errors.map(e => '  - ' + e).join('\n'));
    process.exit(1);
  }
  console.log(`WGSL portability lint passed (${count} shaders verified for WebKit/Dawn).`);
}
