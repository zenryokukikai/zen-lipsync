// Keeps the player's AudioContext running through the browser's audio interruptions.
//
// iOS WebKit moves an AudioContext to 'interrupted' (or 'suspended') when its audio session changes: e.g. when the page
// stops its last microphone track (the session leaves play-and-record), on a phone call, or another app taking the
// audio. The context does not come back by itself, so the avatar's sound stops for good. Here: on every state change
// the context is resumed again unless the page paused the player (pause()); a refused resume is retried a few times
// (WebKit refuses while the interruption lasts and does not always send another state change) and when the page becomes
// visible again. While the context is not running during speech, the idle video is held (hold / release), so the sound
// and the mouth stay together when it comes back (the mouth is drawn against the audio clock, which stops while the
// context is not running); the hold is given up after MAX_HOLD_MS so the idle video cannot stay stopped for good.

/** AudioContext states, including WebKit's 'interrupted'. */
export type AudioState = AudioContextState | 'interrupted';

/** The part of an AudioContext this uses (a fake one in tests). */
export interface KeepAliveContext {
  readonly state: AudioState | string;
  readonly currentTime: number;
  resume(): Promise<void>;
  suspend(): Promise<void>;
  addEventListener(type: 'statechange', fn: () => void): void;
  removeEventListener(type: 'statechange', fn: () => void): void;
}

/** A state the context can be resumed from: anything but running and closed ('suspended', WebKit's 'interrupted', ...). */
export function resumable(state: string): boolean {
  return state !== 'running' && state !== 'closed';
}

export interface KeepAliveHooks {
  /** The page paused the player (pause()): the context is kept suspended. */
  pausedByUser(): boolean;
  /** Speech is playing or about to: the video is held while the context does not run. */
  speaking(): boolean;
  /** Hold the idle video (the context stopped during speech). */
  hold(): void;
  /** Let the idle video go on (the context runs again and its clock moves, or speech ended / the page paused / timeout). */
  release(): void;
  /** The context runs again (not paused by the page): e.g. restart the silent element (SilentMediaElement). */
  running?(): void;
  /**
   * The context stayed stopped for MAX_HOLD_MS during speech: the speech cannot be in step with the video any more (the
   * video goes on, the sound does not), so the player drops it (the idle video goes on).
   */
  holdTimedOut?(): void;
}

/** Counts for the debug overlay / tests. */
export interface KeepAliveStats {
  /** State changes seen, and the last few (oldest first). */
  changes: number;
  recent: string[];
  /** resume() calls made here, and those that were refused (the interruption still on). */
  resumes: number;
  refused: number;
  /** Times the video was held for a stopped context during speech, and holds given up after MAX_HOLD_MS. */
  holds: number;
  holdTimeouts: number;
}

/** Retries of a refused resume (ms after the refusal); after the last one only a state change or the page coming back retries. */
export const RETRY_MS = [250, 500, 1000, 2000, 4000];
/** Longest the idle video is held for a stopped context (ms). */
export const MAX_HOLD_MS = 10000;

export interface KeepAliveTimers {
  setTimeout(fn: () => void, ms: number): unknown;
  clearTimeout(id: unknown): void;
}

export class AudioKeepAlive {
  readonly stats: KeepAliveStats = { changes: 0, recent: [], resumes: 0, refused: 0, holds: 0, holdTimeouts: 0 };
  private held = false;
  private resuming = false;
  /** Generation of the resume in flight: a later one (the page's gesture) makes an older one's settlement stale. */
  private resumeGen = 0;
  /**
   * The context was started once (the page's gesture, speech, or seen running): before that a resume outside a gesture
   * is never tried (its promise may never settle until a gesture, and would block the gesture's own resume).
   */
  private activated = false;
  private retry = 0;
  private retryTimer: unknown = null;
  private holdTimer: unknown = null;
  private releasing = 0;
  private releaseTimer: unknown = null;
  private disposed = false;
  /** The running hook was called for the current run (once per return to running). */
  private ranHook = false;
  private readonly onChange = (): void => this.check();
  // back in view: try again, and give the running hook another go (iOS may have paused the silent element meanwhile
  // without a state change)
  private readonly onVisible = (): void => { if (typeof document === 'undefined' || document.visibilityState === 'visible') { this.retry = 0; this.ranHook = false; this.check(false); } };

  constructor(private readonly ctx: KeepAliveContext, private readonly hooks: KeepAliveHooks,
    private readonly timers: KeepAliveTimers = { setTimeout: (f, ms) => setTimeout(f, ms), clearTimeout: (id) => clearTimeout(id as ReturnType<typeof setTimeout>) }) {
    this.activated = String(ctx.state) === 'running';
    ctx.addEventListener('statechange', this.onChange);
    if (typeof document !== 'undefined' && typeof document.addEventListener === 'function') document.addEventListener('visibilitychange', this.onVisible);
  }

  /** Re-checks the context now (fromChange: a statechange; false: the player's own calls, e.g. resume() in a gesture). */
  check(fromChange = true): void {
    if (this.disposed) return;
    const s = String(this.ctx.state);
    if (fromChange) {
      this.stats.changes++;
      this.stats.recent.push(s);
      if (this.stats.recent.length > 8) this.stats.recent.shift();
    }
    if (s === 'closed') { this.clearRetry(); this.letGo(); return; }
    if (this.hooks.pausedByUser()) {
      // the page paused: keep it so (a resume in flight or the browser's own may have started it again)
      this.clearRetry();
      this.letGo();
      if (s === 'running') this.ctx.suspend().catch(() => undefined);
      return;
    }
    if (s === 'running') {
      this.activated = true;
      this.clearRetry();
      this.retry = 0;
      if (!this.ranHook) { this.ranHook = true; this.hooks.running?.(); }
      this.releaseWhenClockMoves();
      return;
    }
    this.ranHook = false;
    if (!this.activated) return;
    if (this.hooks.speaking()) this.holdVideo();
    this.tryResume();
  }

  /**
   * The page's resume() (a user gesture): ctx.resume() now, synchronously (the browser lets it start in the gesture); the
   * video the page just played is not held for it, only if this resume is refused.
   */
  resumeFromGesture(): void {
    if (this.disposed) return;
    this.activated = true;
    this.retry = 0;
    this.clearRetry();
    if (!resumable(String(this.ctx.state)) || this.hooks.pausedByUser()) { this.check(false); return; }
    this.ranHook = false;
    // forced: a resume still in flight (e.g. one tried outside a gesture) must not keep this one from being called here
    this.tryResume(() => {
      if (!this.hooks.speaking() || this.hooks.pausedByUser()) return;
      // the page played the video just now: hold it again (also when it was held before this gesture)
      if (this.held) this.hooks.hold(); else this.holdVideo();
    }, true);
  }

  /**
   * The player started (or is about to start) speech on this context: if the context is stopped now, the video is held
   * from the start (an interruption while the speech was being prepared sends no state change later).
   */
  speechStarted(): void {
    if (this.disposed || this.hooks.pausedByUser()) return;
    this.activated = true;
    if (resumable(String(this.ctx.state))) { this.ranHook = false; this.holdVideo(); this.tryResume(); }
  }

  /** Speech ended or was stopped: the video is not held any more (the idle video goes on whatever the context does). */
  speechOver(): void { this.letGo(); }

  /** The page paused the player: no retries while paused (a state change may not come), and the video is not held. */
  paused(): void { this.clearRetry(); this.letGo(); }

  /** The video is held for a stopped context (the player does not restart it itself then). */
  get holding(): boolean { return this.held; }

  dispose(): void {
    this.disposed = true;
    this.ctx.removeEventListener('statechange', this.onChange);
    if (typeof document !== 'undefined' && typeof document.removeEventListener === 'function') document.removeEventListener('visibilitychange', this.onVisible);
    this.clearRetry();
    this.clearRelease();
    if (this.holdTimer !== null) this.timers.clearTimeout(this.holdTimer);
    this.holdTimer = null;
    this.held = false;
  }

  private holdVideo(): void {
    if (this.held) return;
    this.held = true;
    this.releasing++;
    this.stats.holds++;
    this.hooks.hold();
    this.holdTimer = this.timers.setTimeout(() => { this.holdTimer = null; if (this.held) { this.stats.holdTimeouts++; this.letGo(); this.hooks.holdTimedOut?.(); } }, MAX_HOLD_MS);
  }

  private letGo(): void {
    if (!this.held) return;
    this.held = false;
    this.releasing++;
    this.clearRelease();
    if (this.holdTimer !== null) this.timers.clearTimeout(this.holdTimer);
    this.holdTimer = null;
    this.hooks.release();
  }

  /**
   * The context runs again: the video is let go once the audio clock really moves (a browser may start the device a
   * moment after resume(); the video started earlier would run ahead of the sound by that much).
   */
  private releaseWhenClockMoves(): void {
    if (!this.held || this.releaseTimer !== null) return;
    const gen = this.releasing, t = this.ctx.currentTime;
    let n = 0;
    const poll = (): void => {
      this.releaseTimer = null;
      if (this.disposed || gen !== this.releasing || !this.held) return;
      if (this.ctx.currentTime !== t || ++n > 100 || String(this.ctx.state) !== 'running') { if (String(this.ctx.state) === 'running') this.letGo(); return; }
      this.releaseTimer = this.timers.setTimeout(poll, 20);
    };
    poll();
  }

  private clearRelease(): void {
    if (this.releaseTimer !== null) this.timers.clearTimeout(this.releaseTimer);
    this.releaseTimer = null;
  }

  private tryResume(onRefused?: () => void, force = false): void {
    if ((this.resuming && !force) || !resumable(String(this.ctx.state))) return;
    this.resuming = true;
    const gen = ++this.resumeGen;
    this.stats.resumes++;
    const later = (): void => {
      // WebKit refuses while the interruption lasts and may not send another state change when it ends: try again later
      if (this.retry < RETRY_MS.length && !this.disposed && !this.hooks.pausedByUser()) {
        this.clearRetry();
        this.retryTimer = this.timers.setTimeout(() => { this.retryTimer = null; this.check(false); }, RETRY_MS[this.retry++]!);
      }
    };
    this.ctx.resume().then(() => {
      if (gen !== this.resumeGen || this.disposed) return; // a newer resume took over, or destroyed
      this.resuming = false;
      // resolved but still not running: a later try (never straight away: no loop)
      if (resumable(String(this.ctx.state))) later(); else this.check(false);
    }, () => {
      if (gen !== this.resumeGen || this.disposed) return;
      this.resuming = false; this.stats.refused++; onRefused?.(); later();
    });
  }

  private clearRetry(): void {
    if (this.retryTimer !== null) this.timers.clearTimeout(this.retryTimer);
    this.retryTimer = null;
  }
}

/**
 * WebKit (iOS) moves the page's audio route away when the page stops its last microphone track (the audio session leaves
 * play-and-record): the AudioContext stays 'running' but its output is no longer heard (no state change, so the
 * keep-alive above cannot see it). Measured on an iPhone (issue #34): a silent media stream kept playing in an
 * <audio playsinline> element from the first gesture keeps the page a media player, and the voice on ctx.destination
 * stays audible after the microphone stops and with the silent switch on; output delay unchanged (77-81 ms).
 *
 * The stream is fed by a ConstantSourceNode at 0 for as long as it lives. On the iPhone, an <audio> element on a
 * MediaStreamAudioDestinationNode whose input stopped (the voice routed into it, after the speech ended) gave a fast
 * click that never stopped (likely its last buffer repeated); the always-running source keeps the stream fed.
 */
export function silentElementWanted(nav: { userAgent?: string; maxTouchPoints?: number } | undefined = typeof navigator === 'undefined' ? undefined : navigator): boolean {
  const ua = nav?.userAgent ?? '';
  if (/iPhone|iPad|iPod/.test(ua)) return true;
  // iPadOS asks for the desktop site by default: a Mac user agent with touch
  return /Macintosh/.test(ua) && (nav?.maxTouchPoints ?? 0) > 1;
}

/** The part of an AudioContext the silent element uses (a fake one in tests). */
export interface SilentContext {
  createMediaStreamDestination(): { stream: MediaStream };
  createConstantSource(): { offset: { value: number }; connect(dest: unknown): unknown; disconnect(): void; start(): void; stop(): void };
}

/** A silent stream played through an <audio playsinline> element (see silentElementWanted); one per player. */
export class SilentMediaElement {
  readonly el: HTMLAudioElement;
  private readonly source: ReturnType<SilentContext['createConstantSource']>;
  private readonly stream: MediaStream;
  private destroyed = false;
  /** play() calls and the refusals (outside a gesture before the first one, or the page hidden). */
  readonly stats = { plays: 0, refused: 0 };

  constructor(ctx: SilentContext, parent: { append(el: HTMLElement): void } | null, doc: { createElement(tag: 'audio'): HTMLAudioElement } = document) {
    const dest = ctx.createMediaStreamDestination();
    this.source = ctx.createConstantSource();
    this.source.offset.value = 0;
    this.source.connect(dest);
    this.source.start();
    this.stream = dest.stream;
    this.el = doc.createElement('audio');
    this.el.setAttribute('playsinline', '');
    this.el.srcObject = this.stream;
    parent?.append(this.el);
  }

  /** Plays it (in a user gesture the first time; the browser then lets it play again outside one). */
  start(): void {
    if (this.destroyed || !this.el.paused) return;
    this.stats.plays++;
    const p = this.el.play();
    // AbortError: a pause() / destroy() during the play() (not a refusal)
    if (p) p.catch((e: unknown) => { if (!this.destroyed && (e as { name?: string } | null)?.name !== 'AbortError') this.stats.refused++; });
  }

  /** The page paused the player: the element stops too (nothing plays while paused). */
  pause(): void { if (!this.destroyed) this.el.pause(); }

  get playing(): boolean { return !this.destroyed && !this.el.paused; }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.el.pause();
    this.el.srcObject = null;
    this.el.remove();
    try { this.source.stop(); } catch { /* already stopped */ }
    this.source.disconnect();
    this.stream.getTracks().forEach((t) => t.stop());
  }
}
