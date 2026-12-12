// The native int8 frame model (frame.lip8, cpu/lip8w.c through native/node/shim: the AVX2, SSE4.1 and NEON kernels)
// gives the bytes of the WebAssembly build (cpu/lip8w.wasm): the same integer arithmetic and the same float tail. The
// AVX-512 VNNI kernel (native/x86/lip8.c) fuses the tail's multiply-adds and is not part of this. A synthetic frame.lip8
// (seeded, in the file's layout) and seeded inputs; needs no avatar files. One native int8 model per process: the test
// loads the first such kernel of this CPU. Skips where the addon is not built.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { nativeAddonPath } from '../dist/node/index.js';
import { CpuFrameModel } from '../dist/node/cpu-frame.js';

const path = nativeAddonPath();
const addon = path ? createRequire(import.meta.url)(path) : null;
const kernel = addon?.supported?.().find((k) => k !== 'avx512');
const skip = !addon ? 'native addon not built' : !kernel ? 'no portable int8 kernel on this CPU (AVX2, SSE4.1 or NEON)' : false;

function rng(seed) { let s = seed >>> 0; return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296); }

// layers in file order: inp, body.0-5, mid, up.0.0, up.0.1, up.1.0, up.1.1, up.2.0, up.2.1 (3x3 convs), zfc0, zfc2
const LAYERS = [[64, 40], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [64, 64], [128, 64],
  [32, 32], [64, 32], [16, 16], [32, 16], [256, 640], [7040, 256]];

/** A frame.lip8 (version 2) with seeded values of the sizes and ranges real files have. */
function syntheticLip8() {
  const r = rng(13), parts = [];
  const i32 = (...v) => parts.push(Buffer.from(Int32Array.from(v).buffer));
  const f32 = (...v) => parts.push(Buffer.from(Float32Array.from(v).buffer));
  parts.push(Buffer.from('LIP8')); i32(2);
  LAYERS.forEach(([O, C], l) => {
    const K = l < 14 ? C * 9 : C;
    i32(O, C, Math.floor(r() * 140)); f32(0.05 + r() * 0.2);
    parts.push(Buffer.from(Int8Array.from({ length: O * K }, () => Math.floor(r() * 255) - 127).buffer));
    f32(...Array.from({ length: O }, () => 0.0006 + r() * 0.002));
    i32(...Array.from({ length: O }, () => Math.floor(r() * 1600) - 800));
    i32(Math.floor(r() * 160)); f32(0.12 + r() * 0.2);
  });
  for (let i = 0; i < 8; i++) parts.push(Buffer.from(Uint8Array.from({ length: 256 }, (_, v) => Math.min(255, Math.max(0, v + Math.floor(r() * 40) - 20)))));
  for (let i = 0; i < 3; i++) { f32(0.6 + r() * 0.3, 0.6 + r() * 0.3); i32(100 + Math.floor(r() * 40), 110 + Math.floor(r() * 40), 110 + Math.floor(r() * 30)); }
  f32(0.0033); i32(125); f32(19.92); f32(0.066); i32(125); f32(0.05); i32(128); f32(0.05); i32(128);
  f32(...Array.from({ length: 3 * 8 * 9 }, () => (r() - 0.5) * 0.4)); f32(r(), r(), r());
  f32(...Array.from({ length: 160 * 352 }, () => r()));
  parts.push(Buffer.from('END8'));
  return Buffer.concat(parts);
}

test('int8 frame model: the native portable kernel gives the bytes of WebAssembly (synthetic frame.lip8, seeded inputs)', { skip }, async () => {
  const file = syntheticLip8();
  const weights = file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength);
  assert.equal(addon.init(new Uint8Array(weights), kernel), kernel);
  const create = (await import('../cpu/lip8w.mjs')).default;
  const wasm = await CpuFrameModel.fromFactory(create, weights);
  const r = rng(29), out = new Float32Array(168960);
  let peak = 0;
  for (let f = 0; f < 4; f++) {
    const feat = Float32Array.from({ length: 28160 }, () => (r() - 0.5) * 12), z = Float32Array.from({ length: 640 }, () => (r() - 0.5) * 2);
    addon.run(feat, z, out);
    const w = wasm.frame(feat, z, 1);
    for (const v of out) peak = Math.max(peak, Math.abs(v));
    assert.equal(Buffer.from(out.buffer).compare(Buffer.from(w.buffer, w.byteOffset, w.byteLength)), 0, `frame ${f}: ${kernel} != wasm`);
  }
  assert.ok(peak > 1, `output too small to tell kernels apart (${peak})`);
});
