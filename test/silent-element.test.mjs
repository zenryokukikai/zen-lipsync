// SilentMediaElement / silentElementWanted (src/runtime/audio-keepalive.ts): on iOS a silent stream is kept playing in an
// <audio playsinline> element (issue #34: the voice stays audible after the page stops its microphone). It is fed by a
// ConstantSourceNode that runs for the element's whole life (an unfed stream clicked on the iPhone), paused with the
// player and cleaned up on destroy().
import test from 'node:test';
import assert from 'node:assert/strict';
import { SilentMediaElement, silentElementWanted } from '../dist/runtime/audio-keepalive.js';

function fakeCtx() {
  const log = { connected: 0, started: 0, stopped: 0, disconnected: 0, tracksStopped: 0, sources: [] };
  const track = { stop: () => { log.tracksStopped++; } };
  const stream = { getTracks: () => [track] };
  const dest = { stream };
  return {
    log, dest,
    createMediaStreamDestination: () => dest,
    createConstantSource: () => { const src = { offset: { value: 1 }, connect: (d) => { assert.equal(d, dest); log.connected++; }, disconnect: () => { log.disconnected++; }, start: () => { log.started++; }, stop: () => { log.stopped++; } }; log.sources.push(src); return src; },
  };
}
function fakeDoc(o = {}) {
  const els = [];
  return {
    els,
    createElement: (tag) => {
      assert.equal(tag, 'audio');
      const el = { attrs: {}, paused: true, srcObject: null, removed: false, plays: 0,
        setAttribute(k, v) { this.attrs[k] = v; }, remove() { this.removed = true; },
        play() { this.plays++; if (o.refuse) return Promise.reject(new Error('NotAllowedError')); this.paused = false; return Promise.resolve(); },
        pause() { this.paused = true; } };
      els.push(el); return el;
    },
  };
}
const flush = async () => { for (let i = 0; i < 5; i++) await Promise.resolve(); };

test('silentElementWanted: iPhone / iPad (also iPadOS with a desktop user agent), not desktop Chrome / Android', () => {
  assert.equal(silentElementWanted({ userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_7 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) CriOS/140.0 Mobile/15E148 Safari/604.1' }), true);
  assert.equal(silentElementWanted({ userAgent: 'Mozilla/5.0 (iPad; CPU OS 18_7 like Mac OS X)' }), true);
  assert.equal(silentElementWanted({ userAgent: 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.0 Safari/605.1.15', maxTouchPoints: 5 }), true);
  assert.equal(silentElementWanted({ userAgent: 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 Version/26.0 Safari/605.1.15', maxTouchPoints: 0 }), false);
  assert.equal(silentElementWanted({ userAgent: 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/147.0 Safari/537.36' }), false);
  assert.equal(silentElementWanted({ userAgent: 'Mozilla/5.0 (Linux; Android 15; Pixel 7a) AppleWebKit/537.36 Chrome/147.0 Mobile Safari/537.36', maxTouchPoints: 5 }), false);
  assert.equal(silentElementWanted(undefined), false);
});

test('the element plays a stream fed by a running zero ConstantSource (never an unfed stream), playsinline, in the parent', () => {
  const ctx = fakeCtx(), doc = fakeDoc(), parent = { kids: [], append(e) { this.kids.push(e); } };
  const s = new SilentMediaElement(ctx, parent, doc);
  assert.equal(ctx.log.connected, 1);
  assert.equal(ctx.log.started, 1, 'source started at once, before any play');
  assert.equal(ctx.log.sources[0].offset.value, 0, 'silent (no DC)');
  assert.equal(s.el.attrs.playsinline, '');
  assert.equal(s.el.srcObject, ctx.dest.stream);
  assert.equal(parent.kids[0], s.el);
  assert.equal(s.playing, false, 'not played before the gesture');
});

test('start() plays once (no second play while playing); pause() stops it; start() again plays it again', async () => {
  const ctx = fakeCtx(), doc = fakeDoc();
  const s = new SilentMediaElement(ctx, null, doc);
  s.start(); s.start();
  await flush();
  assert.equal(s.el.plays, 1);
  assert.equal(s.playing, true);
  s.pause();
  assert.equal(s.playing, false);
  s.start();
  await flush();
  assert.equal(s.el.plays, 2);
  assert.equal(s.playing, true);
});

test('a refused play() (outside a gesture) is counted, not thrown', async () => {
  const s = new SilentMediaElement(fakeCtx(), null, fakeDoc({ refuse: true }));
  s.start();
  await flush();
  assert.equal(s.stats.refused, 1);
  assert.equal(s.playing, false);
});

test('destroy(): element paused, emptied and removed; source stopped and disconnected; stream tracks stopped; start() no-op after', async () => {
  const ctx = fakeCtx(), doc = fakeDoc();
  const s = new SilentMediaElement(ctx, null, doc);
  s.start(); await flush();
  s.destroy(); s.destroy();
  assert.equal(s.el.paused, true);
  assert.equal(s.el.srcObject, null);
  assert.equal(s.el.removed, true);
  assert.equal(ctx.log.stopped, 1);
  assert.equal(ctx.log.disconnected, 1);
  assert.equal(ctx.log.tracksStopped, 1);
  s.start(); await flush();
  assert.equal(s.el.plays, 1);
  assert.equal(s.playing, false);
});

test('a play() aborted by pause() is not counted as refused', async () => {
  const doc = fakeDoc();
  const s = new SilentMediaElement(fakeCtx(), null, doc);
  s.el.play = function () { this.plays++; const e = new Error('aborted'); e.name = 'AbortError'; return Promise.reject(e); };
  s.start(); await flush();
  assert.equal(s.stats.refused, 0);
});
