// AudioKeepAlive (src/runtime/audio-keepalive.ts): the player's AudioContext is resumed after WebKit's audio
// interruptions (e.g. the page stopping its microphone), not while the page paused it (and kept suspended then), a
// refused resume is retried, and the idle video is held while the context is stopped during speech (let go when the
// audio clock moves again, when speech ends, or after MAX_HOLD_MS).
import test from 'node:test';
import assert from 'node:assert/strict';
import { AudioKeepAlive, resumable, RETRY_MS, MAX_HOLD_MS } from '../dist/runtime/audio-keepalive.js';

/** A fake AudioContext: state set by the test; resume() runs only when allowed (WebKit refuses while interrupted). */
class FakeCtx {
  constructor() { this.state = 'running'; this.currentTime = 1; this.fns = new Set(); this.resumeCalls = 0; this.suspendCalls = 0; this.allowResume = true; }
  addEventListener(t, f) { if (t === 'statechange') this.fns.add(f); }
  removeEventListener(t, f) { if (t === 'statechange') this.fns.delete(f); }
  set(s) { this.state = s; for (const f of [...this.fns]) f(); }
  resume() {
    this.resumeCalls++;
    if (!this.allowResume) return Promise.reject(new Error('InvalidStateError'));
    return Promise.resolve().then(() => { if (this.state !== 'closed' && this.state !== 'running') { this.currentTime += 0.01; this.set('running'); } });
  }
  suspend() { this.suspendCalls++; return Promise.resolve().then(() => { if (this.state === 'running') this.set('suspended'); }); }
}

/** Manual timers: run(ms) fires what is due. */
class Timers {
  constructor() { this.now = 0; this.q = []; this.id = 0; }
  setTimeout(fn, ms) { const id = ++this.id; this.q.push({ id, at: this.now + ms, fn }); return id; }
  clearTimeout(id) { this.q = this.q.filter((t) => t.id !== id); }
  async run(ms) {
    const end = this.now + ms;
    for (;;) {
      this.q.sort((a, b) => a.at - b.at);
      const t = this.q[0];
      if (!t || t.at > end) break;
      this.q.shift(); this.now = t.at; t.fn();
      await flush();
    }
    this.now = end;
  }
}
const flush = async () => { for (let i = 0; i < 5; i++) await Promise.resolve(); };

function setup(o = {}) {
  const ctx = new FakeCtx(), timers = new Timers();
  const st = { paused: false, speaking: false, holds: 0, releases: 0, runningCalls: 0, ...o };
  const ka = new AudioKeepAlive(ctx, {
    pausedByUser: () => st.paused, speaking: () => st.speaking,
    hold: () => { st.holds++; }, release: () => { st.releases++; }, running: () => { st.runningCalls++; }, holdTimedOut: () => { st.timedOut = (st.timedOut ?? 0) + 1; },
  }, timers);
  return { ctx, st, ka, timers };
}

test('resumable: every state but running and closed', () => {
  for (const s of ['suspended', 'interrupted', 'something-new']) assert.equal(resumable(s), true, s);
  for (const s of ['running', 'closed']) assert.equal(resumable(s), false, s);
});

test("WebKit 'interrupted' (the page stopped its mic) is resumed by itself", async () => {
  const { ctx, ka, st } = setup();
  ctx.set('interrupted');
  await flush();
  assert.equal(ctx.state, 'running');
  assert.equal(ka.stats.resumes, 1);
  assert.equal(st.runningCalls, 1, 'running hook (restart the silent <audio> element)');
  assert.deepEqual(ka.stats.recent, ['interrupted', 'running']);
});

test("'suspended' (not by the page) is resumed too", async () => {
  const { ctx } = setup();
  ctx.set('suspended');
  await flush();
  assert.equal(ctx.state, 'running');
});

test('refused while the interruption lasts: retried on a timer even with no further state change', async () => {
  const { ctx, ka, timers } = setup();
  ctx.allowResume = false;
  ctx.set('interrupted');
  await flush();
  assert.equal(ka.stats.refused, 1);
  await timers.run(RETRY_MS[0]);
  assert.equal(ka.stats.refused, 2);
  ctx.allowResume = true;
  await timers.run(RETRY_MS[1]);
  assert.equal(ctx.state, 'running');
  assert.equal(ka.stats.resumes, 3);
});

test('retries are bounded (no endless loop while it stays refused)', async () => {
  const { ctx, ka, timers } = setup();
  ctx.allowResume = false;
  ctx.set('interrupted');
  await flush();
  await timers.run(60000);
  assert.equal(ka.stats.resumes, 1 + RETRY_MS.length);
  assert.equal(timers.q.length, 0);
});

test('a state change during a resume in flight does not start a second one', async () => {
  const { ctx, ka } = setup();
  let resolve;
  ctx.resume = () => { ctx.resumeCalls++; return new Promise((r) => { resolve = r; }); };
  ctx.set('interrupted');
  ctx.set('suspended');
  assert.equal(ctx.resumeCalls, 1);
  resolve(); await flush();
  void ka;
});

test('not resumed while the page paused the player, and kept suspended if a resume in flight started it', async () => {
  const { ctx, st, ka } = setup({ paused: true });
  ctx.set('suspended');
  ctx.set('interrupted');
  await flush();
  assert.equal(ctx.resumeCalls, 0);
  assert.equal(ka.stats.resumes, 0);
  ctx.set('running'); // the browser started it again by itself
  await flush();
  assert.equal(ctx.suspendCalls, 1);
  assert.equal(ctx.state, 'suspended');
  void st;
});

test('closed is never resumed (destroy())', async () => {
  const { ctx } = setup();
  ctx.set('closed');
  await flush();
  assert.equal(ctx.resumeCalls, 0);
});

test('during speech the video is held while the context is stopped, and let go once the audio clock moves', async () => {
  const { ctx, st, ka, timers } = setup({ speaking: true });
  ctx.allowResume = false;
  ctx.set('interrupted');
  await flush();
  assert.equal(st.holds, 1);
  assert.equal(ka.holding, true);
  ctx.set('suspended'); // still stopped: held once only
  await flush();
  assert.equal(st.holds, 1);
  // runs, but its clock has not moved yet (a device starting late): still held
  ctx.state = 'running'; ka.check();
  await timers.run(40);
  assert.equal(st.releases, 0);
  ctx.currentTime += 0.02;
  await timers.run(40);
  assert.equal(st.releases, 1);
  assert.equal(ka.holding, false);
});

test('when idle the video is not held (it goes on; only the sound context is resumed)', async () => {
  const { ctx, st } = setup({ speaking: false });
  ctx.allowResume = false;
  ctx.set('interrupted');
  await flush();
  assert.equal(st.holds, 0);
});

test('speech stopped while held: the video is let go even if the context still does not run', async () => {
  const { ctx, st, ka } = setup({ speaking: true });
  ctx.allowResume = false;
  ctx.set('interrupted');
  await flush();
  st.speaking = false;
  ka.speechOver();
  assert.equal(st.releases, 1);
  assert.equal(ka.holding, false);
});

test('the hold is given up after MAX_HOLD_MS (the idle video never stays stopped for good)', async () => {
  const { ctx, st, ka, timers } = setup({ speaking: true });
  ctx.allowResume = false;
  ctx.set('interrupted');
  await flush();
  await timers.run(MAX_HOLD_MS);
  assert.equal(st.releases, 1);
  assert.equal(ka.stats.holdTimeouts, 1);
  assert.equal(st.timedOut, 1, 'the player drops the speech then');
  assert.equal(ka.holding, false);
});

test("resolved but still not running: retried later, not straight away (no loop)", async () => {
  const { ctx, ka, timers } = setup();
  ctx.resume = () => { ctx.resumeCalls++; return Promise.resolve(); }; // resolves, state stays interrupted
  ctx.set('interrupted');
  await flush();
  assert.equal(ctx.resumeCalls, 1);
  await timers.run(60000);
  assert.equal(ctx.resumeCalls, 1 + RETRY_MS.length);
  void ka;
});

test('resumeFromGesture(): resumes at once without holding the video the page just played; holds only if refused', async () => {
  const { ctx, st, ka } = setup({ speaking: true });
  ctx.state = 'suspended';
  ka.resumeFromGesture();
  assert.equal(ctx.resumeCalls, 1);
  assert.equal(st.holds, 0);
  await flush();
  assert.equal(ctx.state, 'running');
  assert.equal(st.holds, 0);
  ctx.state = 'interrupted'; ctx.allowResume = false;
  ka.resumeFromGesture();
  await flush();
  assert.equal(st.holds, 1);
});

test('one release poll at a time (statechange and the resume both see running)', async () => {
  const { ctx, st, ka, timers } = setup({ speaking: true });
  ctx.allowResume = false;
  ctx.set('interrupted');
  await flush();
  ctx.state = 'running'; ka.check(); ka.check(false);
  assert.equal(timers.q.filter((t) => t.at === timers.now + 20).length, 1);
  ctx.currentTime += 0.1;
  await timers.run(40);
  assert.equal(st.releases, 1);
});

test('the page pausing while held lets the video go (the page holds it now)', async () => {
  const { ctx, st, ka } = setup({ speaking: true });
  ctx.allowResume = false;
  ctx.set('interrupted');
  await flush();
  st.paused = true;
  ctx.set('suspended');
  assert.equal(st.releases, 1);
  assert.equal(ka.holding, false);
});

test('speechStarted(): a context already stopped when speech starts holds the video and resumes it', async () => {
  const { ctx, st, ka } = setup({ speaking: true });
  ctx.state = 'interrupted'; // no state change seen (it happened while the speech was prepared)
  ka.speechStarted();
  assert.equal(st.holds, 1);
  assert.equal(ctx.resumeCalls, 1);
  await flush();
  assert.equal(ctx.state, 'running');
});

test('check() from resume() (a user gesture) calls ctx.resume() synchronously and counts no state change', async () => {
  const { ctx, ka } = setup();
  ctx.state = 'interrupted';
  ka.check(false);
  assert.equal(ctx.resumeCalls, 1, 'in the gesture, not after an await');
  await flush();
  assert.equal(ctx.state, 'running');
  assert.deepEqual(ka.stats.recent, ['running']);
});

test('dispose() stops listening and retrying', async () => {
  const { ctx, ka, timers } = setup();
  ctx.allowResume = false;
  ctx.set('interrupted');
  await flush();
  ka.dispose();
  await timers.run(60000);
  ctx.set('suspended');
  await flush();
  assert.equal(ctx.resumeCalls, 1);
});

test('before the first gesture no resume is tried outside one (state change / page visible), so the gesture\'s is not blocked', async () => {
  const ctx = new FakeCtx(); ctx.state = 'suspended'; // a new context, never started
  const timers = new Timers();
  const ka = new AudioKeepAlive(ctx, { pausedByUser: () => false, speaking: () => false, hold: () => {}, release: () => {} }, timers);
  ctx.set('suspended'); ka.check(false);
  await flush();
  assert.equal(ctx.resumeCalls, 0);
  ka.resumeFromGesture();
  assert.equal(ctx.resumeCalls, 1, 'in the gesture');
  await flush();
  assert.equal(ctx.state, 'running');
});

test('a resume still in flight (never settling) does not keep the gesture\'s resume from being called; its late settlement is ignored', async () => {
  const { ctx, ka } = setup();
  const pending = [];
  ctx.resume = () => { ctx.resumeCalls++; return new Promise((res, rej) => pending.push({ res, rej })); };
  ctx.set('interrupted'); // a background resume, pending
  assert.equal(ctx.resumeCalls, 1);
  ka.resumeFromGesture();
  assert.equal(ctx.resumeCalls, 2, 'called again in the gesture');
  pending[0].rej(new Error('late')); await flush();
  assert.equal(ka.stats.refused, 0, 'the stale one is ignored');
  ctx.state = 'running'; pending[1].res(); await flush();
  assert.equal(ka.stats.refused, 0);
});

test('dispose() while a resume is in flight: its rejection holds nothing and schedules nothing', async () => {
  const { ctx, st, ka, timers } = setup({ speaking: true });
  let rej;
  ctx.state = 'interrupted';
  ctx.resume = () => { ctx.resumeCalls++; return new Promise((_, r) => { rej = r; }); };
  ka.resumeFromGesture();
  ka.dispose();
  rej(new Error('closed')); await flush();
  assert.equal(st.holds, 0);
  assert.equal(timers.q.length, 0);
});

test('paused(): pending retries are cleared and a late refusal does not schedule one while paused', async () => {
  const { ctx, st, ka, timers } = setup();
  ctx.allowResume = false;
  ctx.set('interrupted'); await flush();
  assert.equal(timers.q.length, 1, 'a retry pending');
  st.paused = true; ka.paused();
  assert.equal(timers.q.length, 0);
  await timers.run(60000);
  assert.equal(ctx.resumeCalls, 1);
});

test('a refused gesture resume while already held holds the video again (the page played it)', async () => {
  const { ctx, st, ka } = setup({ speaking: true });
  ctx.allowResume = false;
  ctx.set('interrupted'); await flush();
  assert.equal(st.holds, 1);
  ka.resumeFromGesture(); await flush();
  assert.equal(st.holds, 2, 'hold hook called again');
  assert.equal(ka.stats.holds, 1, 'still one hold');
});

test('page back in view: the running hook gets another go (iOS may have paused the silent element with no state change)', async () => {
  const listeners = {};
  globalThis.document = { visibilityState: 'visible', addEventListener: (t, f) => { listeners[t] = f; }, removeEventListener: () => {} };
  try {
    const { ctx, st, ka } = setup();
    ka.check(false);
    assert.equal(st.runningCalls, 1);
    listeners.visibilitychange();
    assert.equal(st.runningCalls, 2);
    void ctx;
  } finally { delete globalThis.document; }
});

test('a refusal that settles after pause() schedules no retry', async () => {
  const { ctx, st, ka, timers } = setup();
  let rej;
  ctx.resume = () => { ctx.resumeCalls++; return new Promise((_, r) => { rej = r; }); };
  ctx.set('interrupted');
  assert.equal(ctx.resumeCalls, 1);
  st.paused = true; ka.paused();
  rej(new Error('refused')); await flush();
  assert.equal(timers.q.length, 0);
  await timers.run(60000);
  assert.equal(ctx.resumeCalls, 1);
});

test('held video: let go after 100 polls even if the audio clock never moves (a running context whose clock is stuck)', async () => {
  const { ctx, st, ka, timers } = setup({ speaking: true });
  ctx.allowResume = false;
  ctx.set('interrupted'); await flush();
  assert.equal(ka.holding, true);
  ctx.state = 'running'; // runs, clock stays
  ka.check(false);
  await timers.run(100 * 20 + 40);
  assert.equal(ka.holding, false);
  assert.equal(st.releases, 1);
});
