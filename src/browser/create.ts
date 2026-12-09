// create() for the browser: an AvatarHandle on the WebGPU player (no CPU fallback in the browser).
import { resolveMouthOpen, type MouthOpen } from '../core/mouth-open.js';
import { OptionsError } from '../core/errors.js';
import { Emitter } from '../core/events.js';
import { resolveOptions } from '../core/options.js';
import type { AvatarEvents, AvatarHandle, CreateOptions, PreparedSpeech, SpeechAudio } from '../core/types.js';
import { requestGpuAdapter } from '../runtime/avatar.js';
import { LipSyncPlayer, type PatchSync, type SpeechPlan, type SpeechStartTime } from '../runtime/player.js';

/** How the picture fills its box: 'contain' shows the whole frame (letterboxed when the box has another shape), 'cover' fills the box and crops. */
export type AvatarFit = 'contain' | 'cover';

export interface BrowserCreateOptions extends CreateOptions {
  /**
   * Element the avatar is put in. The SDK adds and styles its own elements inside (no CSS needed from the page): a box as
   * wide as the container with the video's aspect ratio, the idle <video> and the lip-sync <canvas> stacked in it. If the
   * container has a fixed height, the box keeps within it and the picture is fitted inside (see `fit`); the lip-sync
   * stays on the face for any size, resize, rotation and device pixel ratio.
   */
  container: HTMLElement;
  /** Default 'contain'. */
  fit?: AvatarFit;
  /**
   * How a mouth patch is paired with the video frame on screen. 'canvas' draws the video frame into the canvas too, so
   * both come from one image. Default: 'canvas' on Windows, where the browser can show the <video> with other colours
   * than the canvas (Chrome's GPU video processing: the mouth looked bluish on a GeForce RTX 4070); 'auto' elsewhere
   * (chosen on the device). A value given here always wins. With `matte`, 'canvas' is always used.
   */
  sync?: PatchSync;
  /**
   * Cut-out: the file name of a stacked matte video in every idle loop's pack directory (top half: the frame with the
   * background's colour taken out, bottom half: the person's matte, same frames and frame rate as the idle video). The
   * avatar is then drawn with a transparent background (WebGL2), on the same frame callbacks as the idle video.
   */
  matte?: string;
}

/**
 * The avatar's own elements: the box, and the style every layer (each idle <video> and the <canvas>) shares. Every layer
 * fills the box with the same object-fit / object-position over its own intrinsic size, which is the video frame size for
 * all of them (the canvas is sized to the frame), so a patch drawn at frame pixel (x, y) lands on video pixel (x, y).
 */
export function avatarLayout(fit: AvatarFit, frameW: number, frameH: number): { box: string; layer: string } {
  return {
    box: `position:relative;display:block;width:100%;max-width:100%;height:auto;max-height:100%;aspect-ratio:${frameW} / ${frameH};overflow:hidden;margin:0;padding:0;border:0;box-sizing:border-box`,
    layer: `position:absolute;left:0;top:0;width:100%;height:100%;margin:0;padding:0;border:0;display:block;object-fit:${fit};object-position:50% 50%;background:transparent`,
  };
}

/** The navigator fields platformSync reads (userAgentData is Chromium only). Internal: not exported from the package. */
export interface SyncPlatformInfo { userAgentData?: { platform?: string } | undefined; userAgent?: string | undefined }

/**
 * create()'s sync when the page gives none: 'canvas' on Windows (userAgentData.platform when it has one, else the user
 * agent string), 'auto' elsewhere and where there is no navigator. On Windows the <video> element can go through the
 * GPU's video processing, which the mouth canvas does not get, so 'auto' / 'video' / 'next' can show the mouth in other
 * colours than the face; 'canvas' draws both from the same decoded frame. Not checked on a Windows machine with an
 * NVIDIA GPU. Internal (tests import it from dist/browser/create.js); not exported from the package.
 */
export function platformSync(nav: SyncPlatformInfo | undefined): PatchSync {
  const platform = nav?.userAgentData?.platform;
  const windows = typeof platform === 'string' && platform !== '' ? /^windows$/i.test(platform) : /\bWindows\b/i.test(nav?.userAgent ?? '');
  return windows ? 'canvas' : 'auto';
}

/**
 * Loads an avatar and starts its idle loop in container. Rejects with WebGPUUnavailableError when the browser has no
 * WebGPU, OptionsError on invalid options, AvatarPackError when the avatar's files are missing or invalid.
 */
export async function create(options: BrowserCreateOptions): Promise<AvatarHandle> {
  const { container, fit = 'contain', matte, sync: syncOption, ...rest } = (options ?? {}) as Partial<BrowserCreateOptions>;
  if (matte !== undefined && (typeof matte !== 'string' || !/^[\w.-]+$/.test(matte))) throw new OptionsError('create(): "matte" must be a file name in the idle loop\'s directory');
  const o = resolveOptions(rest);
  if (!container || typeof (container as HTMLElement).appendChild !== 'function') throw new OptionsError('create(): "container" must be an HTML element');
  if (fit !== 'contain' && fit !== 'cover') throw new OptionsError('create(): "fit" must be \'contain\' or \'cover\'');
  if (syncOption !== undefined && !(['auto', 'video', 'next', 'canvas'] as const).includes(syncOption)) throw new OptionsError('create(): "sync" must be \'auto\', \'video\', \'next\' or \'canvas\'');
  // the page's sync always wins; without one, 'canvas' on Windows, 'auto' elsewhere (platformSync)
  const sync: PatchSync = syncOption ?? platformSync(typeof navigator === 'undefined' ? undefined : navigator as SyncPlatformInfo);
  await requestGpuAdapter();
  const t0 = performance.now();
  // the frame size is not known before the pack loads: a 16:9 box until then, set exactly once the player has it
  let layout = avatarLayout(fit, 16, 9);
  const box = document.createElement('div');
  box.setAttribute('data-zen-lipsync', '');
  box.style.cssText = layout.box;
  const video = document.createElement('video');
  video.style.cssText = layout.layer;
  // extra idle loops are clones of this video (same style), inserted before the canvas; the canvas stays on top
  const canvas = document.createElement('canvas');
  canvas.style.cssText = `${layout.layer};pointer-events:none`;
  // matte: the player composes on a hidden canvas; the cut-out is drawn on `out` (the visible layer)
  const out = matte ? document.createElement('canvas') : null;
  if (out) { out.style.cssText = `${layout.layer};pointer-events:none`; canvas.style.display = 'none'; }
  box.append(video, canvas, ...(out ? [out] : []));
  container.append(box);
  let loaded = 0;
  let player: LipSyncPlayer;
  try {
    player = await LipSyncPlayer.create(o.avatar, video, canvas, {
      weights: o.weights, idle: o.idle, sync, ...(matte && out ? { matte: { file: matte, output: out } } : {}),
      onBytes: (n) => { loaded += n; o.onProgress({ loadedBytes: loaded, file: '' }); },
    });
  } catch (e) {
    box.remove();
    throw e;
  }
  try { player.mouthOpen = resolveMouthOpen(o.mouthOpen, player.mouthOpenAvailable, 'create()'); } catch (e) {
    player.destroy();
    box.remove();
    throw e;
  }
  const [W, H] = player.avatar.meta.frame_size;
  layout = avatarLayout(fit, W, H);
  box.style.cssText = layout.box;
  if (out) out.style.cssText = `${layout.layer};pointer-events:none`;
  return new BrowserAvatar(player, box, performance.now() - t0, loaded);
}

/** The handle create() returns. Internal (tests import it from dist/browser/create.js); not exported from the package. */
export class BrowserAvatar implements AvatarHandle {
  readonly backend = 'webgpu' as const;
  private readonly events = new Emitter();
  private destroyed = false;
  private queue: Promise<void> = Promise.resolve();
  private streamGen = 0;

  constructor(private readonly player: LipSyncPlayer, private readonly box: HTMLElement, loadMs: number, loadedBytes: number) {
    queueMicrotask(() => this.events.emit('ready', { backend: 'webgpu', loadMs, loadedBytes }));
    // speech the player drops itself (its sound stayed stopped for 10 s) ends here, as interrupted
    player.onDropped = () => this.stop();
  }

  get idle(): string { return this.player.idle; }
  get idleLoops(): readonly string[] { return this.player.idleLoops; }
  get speaking(): boolean { return this.player.speaking; }
  get mouthOpenAvailable(): boolean { return this.player.mouthOpenAvailable; }

  setMouthOpen(mouthOpen: MouthOpen | null): void {
    this.live();
    this.player.mouthOpen = resolveMouthOpen(mouthOpen, this.player.mouthOpenAvailable, 'setMouthOpen()');
  }

  private live(): void { if (this.destroyed) throw new Error('ZEN-LipSync: the avatar was destroyed'); }

  async speak(audio: SpeechAudio): Promise<void> {
    this.live();
    checkAudio('speak()', audio);
    await this.utterance(Math.floor((audio.pcm.length / audio.sampleRate) * 25), (onStart) => this.player.speak(audio.pcm, audio.sampleRate, onStart));
  }

  async prepare(audio: SpeechAudio): Promise<PreparedSpeech> {
    this.live();
    checkAudio('prepare()', audio);
    const plan = await this.player.prepareSpeech(audio.pcm, audio.sampleRate);
    return new BrowserPreparedSpeech(this, plan, this.player.outputDelayMs());
  }

  async play(prepared: PreparedSpeech): Promise<void> {
    this.live();
    if (!(prepared instanceof BrowserPreparedSpeech) || prepared.owner !== this) throw new OptionsError('play(): pass a PreparedSpeech from this avatar\'s prepare()');
    const plan = prepared.take();
    await this.utterance(prepared.frames, (onStart) => this.player.play(plan, onStart));
  }

  /**
   * One utterance's events around run: speechstart when its sound is scheduled (with the time it is heard), speechend
   * when it ends or is stopped (speechstart without times first when it never got scheduled), error on a failure.
   */
  private async utterance(frames: number, run: (onStart: (t: SpeechStartTime) => void) => Promise<void>): Promise<void> {
    let started = false;
    const start = (e: AvatarEvents['speechstart']): void => { if (!started) { started = true; this.events.emit('speechstart', e); } };
    let interrupted = false;
    const stopped = this.events.once('_stop').then(() => { interrupted = true; });
    try { await run((t) => start({ frames, ...t })); } catch (e) {
      this.events.emit('error', { error: e instanceof Error ? e : new Error(String(e)) });
      throw e;
    } finally {
      void stopped;
      start({ frames });
      this.events.emit('speechend', { interrupted });
    }
  }

  async speakStream(chunks: AsyncIterable<SpeechAudio>): Promise<void> {
    this.live();
    // the chunks play back to back: each is prepared while the previous one plays (player.speakChunks).
    // stop() and destroy() end the stream: chunks that arrive after it are not spoken.
    const gen = ++this.streamGen;
    const self = this;
    const it = chunks[Symbol.asyncIterator]();
    const checked: AsyncIterator<{ pcm: Float32Array; sampleRate: number }> = {
      async next() {
        if (self.destroyed || gen !== self.streamGen) return { done: true, value: undefined };
        const r = await it.next();
        if (r.done || self.destroyed || gen !== self.streamGen) return { done: true, value: undefined };
        const a = r.value;
        checkAudio('speakStream(): every chunk', a);
        return { done: false, value: a };
      },
    };
    await this.utterance(0, (onStart) => {
      const run = this.queue.then(() => this.player.speakChunks(checked, onStart));
      this.queue = run.catch(() => undefined);
      return run;
    });
  }

  async setIdle(name: string): Promise<boolean> {
    this.live();
    const from = this.player.idle;
    const done = await this.player.switchIdle(name);
    if (done) this.events.emit('idlechange', { from, to: name });
    return done;
  }

  on: AvatarHandle['on'] = (event, listener) => this.events.on(event, listener);

  stop(): void { this.streamGen++; this.events.emit('_stop', {}); this.player.stop(); }
  pause(): void { this.live(); this.player.pause(); }
  resume(): void { this.live(); this.player.resume(); }
  frameTiming(): ReturnType<AvatarHandle['frameTiming']> { return this.player.frameTiming(); }

  destroy(): void {
    if (this.destroyed) return;
    // the speech in progress ends as interrupted; player.destroy() stops it after disposing the keep-alive (a stop()
    // here first would let the keep-alive play a held video again just before it is torn down)
    this.streamGen++;
    this.events.emit('_stop', {});
    this.destroyed = true;
    this.player.destroy();
    this.box.remove();
    this.events.clear();
  }
}

function checkAudio(what: string, audio: SpeechAudio): void {
  if (!(audio?.pcm instanceof Float32Array) || !(audio.sampleRate > 0)) throw new OptionsError(`${what} must be { pcm: Float32Array, sampleRate > 0 }`);
}

/** A browser avatar's prepared utterance: its SpeechPlan until played or disposed. */
class BrowserPreparedSpeech implements PreparedSpeech {
  readonly frames: number;
  readonly durationMs: number;
  private plan: SpeechPlan | null;
  private used: 'played' | 'disposed' | null = null;

  constructor(readonly owner: BrowserAvatar, plan: SpeechPlan, readonly outputDelayMs: number) {
    this.plan = plan;
    this.frames = plan.mel.frames;
    this.durationMs = (plan.pcm.length / plan.sampleRate) * 1000;
  }

  get playable(): boolean { return this.plan !== null; }

  /** The plan, once (play()). */
  take(): SpeechPlan {
    const p = this.plan;
    if (!p) throw new OptionsError(`play(): this PreparedSpeech was already ${this.used}`);
    this.plan = null;
    this.used = 'played';
    return p;
  }

  dispose(): void {
    if (!this.plan) return;
    this.plan = null;
    this.used = 'disposed';
  }
}
