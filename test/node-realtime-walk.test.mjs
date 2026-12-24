// Node realtime output: the sentence latents of a chunk are computed for a walk position (the face's place in the idle
// loop); the chunk must be drawn from that very position, also after idle frames, a slow model or an idle switch.
// Fake models: the reference latent of source frame u is u, the sentence model returns its reference input, and the
// frame model gets the drawn frame's feature (u) next to that latent, so the two positions can be compared per frame.
import test from 'node:test';
import assert from 'node:assert/strict';
import { NodeAvatar } from '../dist/node/avatar.js';

const RATE = 16000, WALK = 500;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const half = (v) => { // whole numbers 0..2047 as fp16 bits
  if (v === 0) return 0;
  const e = Math.floor(Math.log2(v));
  return ((e + 15) << 10) | Math.round((v / 2 ** e - 1) * 1024);
};

function pack(name, base = 0) {
  const refLatent = new Float32Array(WALK * 128), feat = new Uint16Array(WALK);
  for (let u = 0; u < WALK; u++) { refLatent.fill(base + u, u * 128, u * 128 + 128); feat[u] = half(base + u); }
  const meta = { frame_size: [2, 2], box: { x0: 0, y0: 0, x1: 1, y1: 1 }, latent_window: 5, walk: Array.from({ length: WALK }, (_, i) => i) };
  return { name, meta, fromVideo: [], toVideo: [], mouthAlpha: null, mouthOpenDir: null, refLatent, feat, featSize: 1, bytes: 0,
    walk: (k) => ((k % WALK) + WALK) % WALK, source: () => ({}), video: { frame: async () => Buffer.alloc(12) }, close() {} };
}

/** An avatar on the fakes. delay(run): ms the sentence model takes in its run-th run. seen: [computed for, drawn at] per speech frame. */
function fake({ delay = () => 5, packs = ['normal'], pairs = null } = {}) {
  const seen = []; let runs = 0;
  const lips = {
    sentence: async (_mel, ref) => { const z = ref.slice(); await sleep(delay(runs++)); return z; },
    frame: async (feat, z) => { seen.push([z[2 * 128], feat[0]]); return new Float32Array(3); },
  };
  // silent mel: no patch is drawn (the compositor needs real images), the models run all the same
  const prep = { mel: async (pcm, rate) => {
    const frames = Math.round((pcm.length * 25) / rate);
    return { mel: new Float32Array(frames * 80).fill(-11.6), melFrames: frames, frames, gather: Array.from({ length: frames }, (_, i) => i) };
  } };
  const av = new NodeAvatar(new Map(packs.map((n, i) => [n, pack(n, i * 1000)])), lips, {}, prep, pairs, null, 'ffmpeg', 0, 0);
  return { av, seen, runs: () => runs };
}
const chunk = (sec, value = 0.5) => ({ pcm: new Float32Array(Math.round(sec * RATE)).fill(value), sampleRate: RATE });
const aligned = (seen) => seen.forEach(([computed, drawn], i) => assert.equal(computed, drawn, `speech frame ${i}: computed for ${computed}, drawn at ${drawn}`));
const collect = async (it, on) => { const out = []; for await (const f of it) { out.push(f); on?.(f, out.length); } return out; };

test('realtime: a chunk after idle frames is drawn from the walk position it was computed for', async () => {
  const { av, seen } = fake({ delay: () => 60 });
  const frames = await collect(av.frames((async function* () {
    yield chunk(0.4); await sleep(900); yield chunk(0.4); yield chunk(0.4); await sleep(700); yield chunk(0.4);
  })(), { realtime: true, startDelayMs: 200 }));
  assert.equal(seen.length, 40);
  aligned(seen);
  assert.deepEqual(frames.map((f) => f.index), frames.map((_, i) => i));
});

test('realtime: a chunk slower than expected is computed again, not drawn at another position', async () => {
  const { av, seen, runs } = fake({ delay: (r) => (r === 1 ? 700 : 20) });
  await collect(av.frames((async function* () { yield chunk(0.4); await sleep(700); yield chunk(0.4); })(), { realtime: true, startDelayMs: 100 }));
  // the second time it is fast: ready long before its position, so it is planned once more for an earlier one
  assert.equal(runs(), 4);
  assert.equal(seen.length, 20);
  aligned(seen);
});

test('realtime: one slow chunk does not hold back the start of the ones after it', async () => {
  const { av, seen } = fake({ delay: (r) => (r === 0 ? 1200 : 20) });
  const sent = [], started = []; let was = false;
  await collect(av.frames((async function* () {
    for (let i = 0; i < 3; i++) { sent.push(performance.now()); yield chunk(0.4); await sleep(i ? 900 : 2200); }
  })(), { realtime: true, startDelayMs: 100 }), (f) => { if (f.speaking && !was) started.push(performance.now()); was = f.speaking; });
  assert.equal(started.length, 3);
  aligned(seen);
  for (const i of [1, 2]) assert.ok(started[i] - sent[i] < 500, `chunk ${i} started ${Math.round(started[i] - sent[i])} ms after its audio`);
});

test('realtime: a reader slower than the clock does not put off the speech more and more', async () => {
  const { av, seen } = fake({ delay: () => 40 });
  const sent = [], started = []; let was = false;
  for await (const f of av.frames((async function* () {
    for (let i = 0; i < 4; i++) { sent.push(performance.now()); yield chunk(0.4); await sleep(1500); }
  })(), { realtime: true, startDelayMs: 100 })) {
    if (f.speaking && !was) started.push(performance.now());
    was = f.speaking;
    await sleep(55); // a frame is due every 40 ms
  }
  assert.equal(started.length, 4);
  aligned(seen);
  started.forEach((s, i) => assert.ok(s - sent[i] < 600, `chunk ${i} started ${Math.round(s - sent[i])} ms after its audio`));
});

test('realtime: chunks that are ready in time follow each other without idle frames, the first one without any before it', async () => {
  const { av, seen, runs } = fake();
  const frames = await collect(av.frames([chunk(0.4), chunk(0.4), chunk(0.4)], { realtime: true, startDelayMs: 600 }));
  assert.equal(frames.length, 30);
  assert.ok(frames.every((f) => f.speaking));
  assert.equal(runs(), 3);
  aligned(seen);
});

test('realtime: all the audio goes out once, in order, with the mouth frames', async () => {
  const { av } = fake({ delay: (r) => (r === 1 ? 400 : 20) });
  const frames = await collect(av.frames((async function* () { yield chunk(0.4, 0.25); await sleep(600); yield chunk(0.4, 0.5); })(), { realtime: true, startDelayMs: 100, audioSampleRate: RATE }));
  const heard = frames.flatMap((f) => [...f.audio]).filter((x) => x !== 0);
  assert.equal(heard.length, 2 * 0.4 * RATE);
  assert.ok(heard.every((x, i) => x === (i < 0.4 * RATE ? 0.25 : 0.5)));
  for (const f of frames) assert.equal(f.audio.some((x) => x !== 0), f.speaking);
});

test('realtime: an idle switch while waiting for speech: computed for the loop and position shown, no long wait', async () => {
  // the switch puts the walk far back (about 230 -> 100): a chunk planned on the old loop would wait for seconds
  const table = { to: new Array(WALK).fill(100), dist: new Array(WALK).fill(0) };
  const pairs = { pairs: { 'normal->angry': table, 'angry->normal': table } };
  const { av, seen } = fake({ delay: () => 60, packs: ['normal', 'angry'], pairs });
  av.step = 200;
  let sentAt = 0, startedAt = 0, spoke = 0;
  await collect(av.frames((async function* () { yield chunk(0.4); await sleep(900); sentAt = performance.now(); yield chunk(0.4); })(), { realtime: true, startDelayMs: 100 }), (f) => {
    if (f.speaking) { spoke++; if (spoke === 11) startedAt = performance.now(); }
    if (spoke === 10 && !f.speaking && av.idle === 'normal') void av.setIdle('angry');
  });
  assert.equal(av.idle, 'angry');
  assert.equal(seen.length, 20);
  aligned(seen);
  assert.ok(startedAt - sentAt < 1000, `the speech started ${Math.round(startedAt - sentAt)} ms after its audio`);
});

test('not realtime: computed and drawn positions are the same, one model run per chunk', async () => {
  const { av, seen, runs } = fake();
  const frames = await collect(av.frames([chunk(0.4), chunk(0.52), chunk(0.4)], { idleBeforeMs: 200 }));
  assert.equal(frames.length, 5 + 33);
  assert.equal(runs(), 3);
  aligned(seen);
});

test('realtime: switched to another loop and back while a chunk is computed: planned again, no long wait', async () => {
  const table = { to: new Array(WALK).fill(100), dist: new Array(WALK).fill(0) };
  const { av, seen, runs } = fake({ delay: (r) => (r === 1 ? 200 : 20), packs: ['normal', 'angry'], pairs: { pairs: { 'normal->angry': table, 'angry->normal': table } } });
  av.step = 200;
  let sentAt = 0, startedAt = 0, spoke = 0;
  await collect(av.frames((async function* () {
    yield chunk(0.4); await sleep(900); sentAt = performance.now();
    setTimeout(() => { void av.setIdle('angry'); void av.setIdle('normal'); }, 60);
    yield chunk(0.4);
  })(), { realtime: true, startDelayMs: 100 }), (f) => { if (f.speaking && ++spoke === 11) startedAt = performance.now(); });
  assert.equal(av.idle, 'normal');
  // planned again after the switches, and once more for an earlier position (the second time it is fast)
  assert.equal(runs(), 4);
  aligned(seen);
  assert.ok(startedAt - sentAt < 1000, `the speech started ${Math.round(startedAt - sentAt)} ms after its audio`);
});
