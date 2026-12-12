// ms per frame of the native float32 frame model on one thread: random weights in the frame.wgw layout (the time does
// not depend on the values), the median of N frames after a warm-up. usage: node scripts/bench-native-f32.mjs [N=200]
import { createRequire } from 'node:module';
import { nativeAddonPath } from '../dist/node/frame-model.js';
const N = Number(process.argv[2] ?? 200);
const p = nativeAddonPath();
if (!p) throw new Error('the native addon is not built');
const a = createRequire(import.meta.url)(p);
let s = 1; const r = () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296 - 0.5) * 0.1;
const blob = new Float32Array(a.blobSizeF32()); for (let i = 0; i < blob.length; i++) blob[i] = r();
const m = a.createF32(blob);
const feat = new Float32Array(28160).map(() => r() * 10), z = new Float32Array(640).map(() => r() * 10), out = new Float32Array(168960);
for (let i = 0; i < 20; i++) a.runF32(m.model, feat, z, out);
const t = [];
for (let i = 0; i < N; i++) { const t0 = performance.now(); a.runF32(m.model, feat, z, out); t.push(performance.now() - t0); }
t.sort((x, y) => x - y);
console.log(JSON.stringify({ kernel: m.kernel, frames: N, median_ms: +t[N >> 1].toFixed(2), p10_ms: +t[Math.floor(N * 0.1)].toFixed(2), p90_ms: +t[Math.floor(N * 0.9)].toFixed(2), arch: process.arch, platform: process.platform }));
