// The SDK's own colour conversion of the idle videos (node/yuv709.ts, cpu/yuv709.c) against ffmpeg's accurate scale
// (node/ffmpeg.ts decodeToRgbFilter, the reference): both builds (the native addon's, when built, and WebAssembly).
// Synthetic frames always (ffmpeg needed); a real idle video when ZEN_NODE_AVATAR is set (as node-colour.test.mjs).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { decodeToRgbFilter } from '../dist/node/ffmpeg.js';
import { nativeYuv709, wasmYuv709, yuv420Bytes } from '../dist/node/yuv709.js';

const AV = process.env.ZEN_NODE_AVATAR;
const FFMPEG = process.env.ZEN_LIPSYNC_FFMPEG ?? 'ffmpeg';
const hasFfmpeg = spawnSync(FFMPEG, ['-version'], { stdio: 'ignore' }).status === 0;

function ffmpeg(args, input) {
  const r = spawnSync(FFMPEG, ['-hide_banner', '-loglevel', 'error', ...args], { input, maxBuffer: 1 << 30 });
  if (r.status !== 0) throw new Error(`ffmpeg: ${r.error?.message ?? r.stderr}`);
  return r.stdout;
}

/** ffmpeg's accurate conversion of raw yuv420p frames (the reference). */
function reference(yuv, W, H) {
  return ffmpeg(['-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', `${W}x${H}`, '-i', 'pipe:0', '-vf', decodeToRgbFilter(), '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1'], yuv);
}

/**
 * Mean and max absolute difference of our conversion of every frame against the reference; edge > 0 leaves out that
 * many pixels at each side of the frame (swscale's own taps near the top and left edges differ from a clamped edge:
 * measured, output row / column 2 weighs chroma 0 and 1 by 75 / 271 of 320 where the clamp gives 68 / 279; on real
 * idle frames this stays within 1 level, on synthetic full-range chroma steps at the edge up to 10).
 */
function compare(conv, yuv, W, H, edge = 0, skipClamped = false, ref = reference(yuv, W, H)) {
  const n = yuv420Bytes(W, H), frames = yuv.length / n;
  assert.equal(ref.length, frames * W * H * 3);
  const out = new Uint8Array(W * H * 3);
  let sum = 0, bias = 0, max = 0, skipped = 0;
  for (let f = 0; f < frames; f++) {
    conv(yuv.subarray(f * n, (f + 1) * n), W, H, out);
    const r = ref.subarray(f * W * H * 3, (f + 1) * W * H * 3);
    for (let yy = edge; yy < H - edge; yy++) for (let i = (yy * W + edge) * 3; i < (yy * W + W - edge) * 3; i++) {
      if (skipClamped && (out[i] === 0 || out[i] === 255)) { skipped++; continue; }
      const d = out[i] - r[i]; const a = d < 0 ? -d : d; sum += a; bias += d; if (a > max) max = a;
    }
  }
  const N = frames * (W - 2 * edge) * (H - 2 * edge) * 3 - skipped;
  return { mean: sum / N, bias: bias / N, max, skipped };
}

/**
 * Random-ish yuv420p frames in the limited range (Y 16..235, C 16..240, as video is): smooth gradients with noise and
 * sharp chroma steps, the range's ends included (odd sizes too). Random Y'CbCr reaches colours outside RGB; there
 * swscale's accurate path wraps around (seen: Y 228, Cb 240 gave B 0, the true value about 480) where this conversion
 * clamps to 0 / 255, so samples it clamped are left out (real video stays inside: the idle-video test compares all).
 */
function synthetic(W, H, frames, seed) {
  const n = yuv420Bytes(W, H), cw = Math.ceil(W / 2), ch = Math.ceil(H / 2), b = new Uint8Array(n * frames);
  let s = seed;
  const rnd = () => { s = (s * 1103515245 + 12345) >>> 0; return s / 4294967296; };
  for (let f = 0; f < frames; f++) {
    const o = f * n;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) b[o + y * W + x] = Math.max(16, Math.min(235, Math.round(16 + 219 * ((x + y + f * 7) % (W + H)) / (W + H) + (rnd() - 0.5) * 20)));
    for (let p = 0; p < 2; p++) for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) {
      const block = ((x >> 3) + (y >> 3) + p + f) & 1;
      b[o + W * H + p * cw * ch + y * cw + x] = block ? Math.round(16 + 224 * rnd()) : (rnd() < 0.1 ? (rnd() < 0.5 ? 16 : 240) : 128);
    }
  }
  return b;
}

const convs = [['wasm', () => wasmYuv709()], ['native', async () => nativeYuv709()]];

for (const [name, get] of convs) {
  test(`yuv709 (${name}) matches ffmpeg's accurate scale on synthetic frames`, { skip: !hasFfmpeg && 'ffmpeg not found' }, async (t) => {
    const conv = await get();
    if (!conv) { t.skip('the native addon is not built (or has no yuv709)'); return; }
    for (const [W, H] of [[64, 48], [130, 74]]) {
      const yuv = synthetic(W, H, 3, W * H);
      const ref = reference(yuv, W, H);
      const d = compare(conv, yuv, W, H, 4, true, ref), all = compare(conv, yuv, W, H, 0, true, ref);
      t.diagnostic(`${conv.kernel} ${W}x${H}: inside mean ${d.mean.toFixed(4)}, bias ${d.bias.toFixed(4)}, max ${d.max}; whole frame mean ${all.mean.toFixed(4)}, max ${all.max} (clamped samples left out: ${all.skipped})`);
      // inside the edges: the same taps as the reference (measured: mean 0.012-0.014, max 1-3 on full-range steps,
      // swscale keeping the chroma in fewer bits between its passes)
      assert.ok(d.max <= 3, `${W}x${H}: max ${d.max}`);
      assert.ok(d.mean < 0.05 && Math.abs(d.bias) < 0.05, `${W}x${H}: mean ${d.mean.toFixed(4)}, bias ${d.bias.toFixed(4)}`);
      // the whole frame (the edges as said above, on hard synthetic steps)
      assert.ok(all.max <= 12 && all.mean < 0.2, `${W}x${H} whole: mean ${all.mean.toFixed(4)}, max ${all.max}`);
    }
  });

  test(`yuv709 (${name}) converts odd sizes (the chroma's last column / row stands alone)`, async (t) => {
    const conv = await get();
    if (!conv) { t.skip('the native addon is not built (or has no yuv709)'); return; }
    // odd sizes are converted with the same 2x taps (each chroma sample covers 2x2 pixels, the last one clamped); swscale
    // stretches the chroma by W / ceil(W / 2) instead, so it is not the reference here. A flat frame stays flat.
    for (const [W, H] of [[33, 17], [1, 1], [3, 5]]) {
      const n = yuv420Bytes(W, H), yuv = new Uint8Array(n).fill(128);
      yuv.fill(126, 0, W * H);
      const out = new Uint8Array(W * H * 3);
      conv(yuv, W, H, out);
      // Y 126 (limited) -> 128 full, chroma neutral: grey
      assert.ok(out.every((x) => x === 128), `${W}x${H}: ${[...new Set(out)].join(',')}`);
    }
  });

  test(`yuv709 (${name}) matches ffmpeg's accurate scale on a real idle video`, { skip: (!AV && 'ZEN_NODE_AVATAR not set') || (!hasFfmpeg && 'ffmpeg not found'), timeout: 120000 }, async (t) => {
    const conv = await get();
    if (!conv) { t.skip('the native addon is not built (or has no yuv709)'); return; }
    const set = JSON.parse(await readFile(AV, 'utf8'));
    const loop = set.sources[set.default];
    const m = JSON.parse(await readFile(path.join(path.dirname(AV), loop, 'manifest.json'), 'utf8'));
    const v = m.video.find((x) => x.src.endsWith('.webm')) ?? m.video[0];
    const [W, H] = m.frame_size;
    const yuv = ffmpeg(['-i', path.join(path.dirname(AV), loop, v.src), '-frames:v', '10', '-f', 'rawvideo', '-pix_fmt', 'yuv420p', 'pipe:1']);
    const d = compare(conv, yuv, W, H);
    t.diagnostic(`${conv.kernel} ${W}x${H} x10: mean ${d.mean.toFixed(4)}, bias ${d.bias.toFixed(4)}, max ${d.max}`);
    // measured (kikka 1.2.2, 1280x720, the whole frame): mean 0.0035, bias -0.002, max 1
    assert.ok(d.max <= 1, `max ${d.max}`);
    assert.ok(d.mean < 0.01 && Math.abs(d.bias) < 0.01, `mean ${d.mean.toFixed(4)}, bias ${d.bias.toFixed(4)}`);
  });
}

test('yuv709: the native addon and WebAssembly give the same bytes (odd sizes, hard chroma, a frame past the first memory)', { timeout: 60000 }, async (t) => {
  const native = nativeYuv709(), wasm = await wasmYuv709();
  // odd sizes with full-range chroma steps (the last chroma column / row alone, the clamped borders), then a frame
  // larger than WebAssembly's first memory (3840x2160: 37 MB in and out, past the first 16 MB: its memory grows, the
  // copies must use the new view)
  for (const [W, H, seed] of [[33, 17, 1], [3, 5, 2], [1, 1, 3], [131, 75, 4], [3840, 2160, 5]]) {
    const yuv = synthetic(W, H, 1, seed), a = new Uint8Array(W * H * 3), b = new Uint8Array(W * H * 3);
    wasm(yuv, W, H, b);
    // not all one grey (chroma actually used): some pixel differs from the first (a single pixel is one colour)
    if (W * H > 1) assert.ok(b.some((x, i) => x !== b[i % 3]), `${W}x${H}: flat output`);
    if (!native) continue;
    native(yuv, W, H, a);
    let diff = 0, max = 0, first = -1;
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) { diff++; max = Math.max(max, Math.abs(a[i] - b[i])); if (first < 0) first = i; }
    assert.equal(diff, 0, `${W}x${H}: ${native.kernel} and wasm differ on ${diff} bytes (max ${max}; first at pixel ${first / 3 | 0}: ${a[first]} vs ${b[first]})`);
  }
  if (!native) t.diagnostic('the native addon is not built: WebAssembly only');
});

test('yuv709: bad sizes are refused on both (no out-of-bounds reads)', async () => {
  const builds = [await wasmYuv709(), nativeYuv709()].filter(Boolean);
  for (const conv of builds) {
    const yuv = new Uint8Array(yuv420Bytes(8, 8)), rgb = new Uint8Array(8 * 8 * 3);
    for (const [W, H] of [[0, 8], [8, -1], [8.5, 8], [16385, 2], [NaN, 8], [Infinity, 8], [8, 1e300]]) assert.throws(() => conv(yuv, W, H, rgb), /yuv709/, `${conv.kernel} ${W}x${H}`);
    assert.throws(() => conv(yuv.subarray(1), 8, 8, rgb), /yuv709/, `${conv.kernel}: short input`);
    assert.throws(() => conv(yuv, 8, 8, rgb.subarray(1)), /yuv709/, `${conv.kernel}: short output`);
  }
});
