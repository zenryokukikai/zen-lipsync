// An idle loop's video on Node: video frame k (k = 0 .. walk length - 1) as rgb24 (full range, as browsers show it).
// ffmpeg decodes the VP9 to its Y'CbCr 4:2:0 as it is (no scale); the SDK turns that into RGB itself (node/yuv709.ts:
// BT.709 limited range, the same as ffmpeg's accurate scale within 1 level, about a fifth of its time). 'stream'
// (default) keeps one ffmpeg decoder reading the loop in order (a few MB); 'memory' decodes the loop once and keeps
// every frame as RGB (width x height x 3 bytes per frame).
import { spawn, type ChildProcessByStdio } from 'node:child_process';
import type { Readable } from 'node:stream';
import { ffmpegOutput } from './ffmpeg.js';
import { yuv420Bytes, yuv709, type Yuv709 } from './yuv709.js';

export type IdleCache = 'stream' | 'memory';

/** ffmpeg's output for the idle video: the decoder's own 4:2:0 planes, no colour conversion. */
const RAW_YUV = ['-f', 'rawvideo', '-pix_fmt', 'yuv420p', 'pipe:1'];

export class IdleVideo {
  private all: Buffer | null = null;
  private proc: ChildProcessByStdio<null, Readable, null> | null = null;
  private chunks: Buffer[] = [];
  private have = 0;
  private next = -1;
  private waiter: (() => void) | null = null;
  private failed: Error | null = null;
  /** Bytes of one RGB frame (what frame() returns) and of one decoded 4:2:0 frame (what ffmpeg sends). */
  readonly frameBytes: number;
  private readonly yuvBytes: number;
  private conv: Yuv709 | null = null;
  private yuv: Buffer | null = null;

  constructor(private readonly file: string, readonly width: number, readonly height: number, readonly frames: number, private readonly ffmpeg: string, private readonly cache: IdleCache) {
    this.frameBytes = width * height * 3;
    this.yuvBytes = yuv420Bytes(width, height);
  }

  /** Decodes the whole loop now ('memory'), or checks that it decodes ('stream'). */
  async open(): Promise<void> {
    this.conv = await yuv709();
    if (this.cache === 'memory') {
      const b = await ffmpegOutput(this.ffmpeg, ['-i', this.file, ...RAW_YUV]);
      if (b.length < this.frames * this.yuvBytes) throw new Error(`${this.file}: ${Math.floor(b.length / this.yuvBytes)} frames decoded, the pack has ${this.frames}`);
      // exactly the loop's frames (ffmpeg may decode a few more), as RGB
      const all = Buffer.allocUnsafe(this.frames * this.frameBytes);
      for (let k = 0; k < this.frames; k++) {
        this.conv(b.subarray(k * this.yuvBytes, (k + 1) * this.yuvBytes), this.width, this.height, all.subarray(k * this.frameBytes, (k + 1) * this.frameBytes));
      }
      this.all = all;
    } else await this.frame(0);
  }

  /** rgb24 of video frame k (mod the loop). The buffer is only valid until the next call. */
  async frame(k: number): Promise<Buffer> {
    k = ((k % this.frames) + this.frames) % this.frames;
    if (this.all) return this.all.subarray(k * this.frameBytes, (k + 1) * this.frameBytes);
    this.conv ??= await yuv709();
    if (k !== this.next || !this.proc) this.start(k);
    const n = this.yuvBytes;
    while (this.have < n) {
      if (this.failed) throw this.failed;
      await new Promise<void>((r) => { this.waiter = r; });
    }
    // the frame's planes: from the first chunk when it holds them whole, else gathered into one reused buffer
    let yuv: Buffer;
    const c0 = this.chunks[0]!;
    if (c0.length >= n) {
      yuv = c0.subarray(0, n);
      if (c0.length === n) this.chunks.shift(); else this.chunks[0] = c0.subarray(n);
    } else {
      yuv = this.yuv ??= Buffer.allocUnsafe(n);
      let off = 0;
      while (off < n) {
        const c = this.chunks[0]!;
        const m = Math.min(c.length, n - off);
        c.copy(yuv, off, 0, m);
        off += m;
        if (m === c.length) this.chunks.shift(); else this.chunks[0] = c.subarray(m);
      }
    }
    this.have -= n;
    const out = Buffer.allocUnsafe(this.frameBytes);
    this.conv(yuv, this.width, this.height, out);
    if (this.have < 2 * n) this.proc?.stdout.resume();
    this.next = (k + 1) % this.frames;
    return out;
  }

  private start(k: number): void {
    this.stop();
    const args = ['-hide_banner', '-loglevel', 'error', '-stream_loop', '-1'];
    if (k > 0) args.push('-ss', ((k - 0.5) / 25).toFixed(4));
    args.push('-i', this.file, ...RAW_YUV);
    const p = spawn(this.ffmpeg, args, { stdio: ['ignore', 'pipe', 'ignore'] });
    this.proc = p;
    this.chunks = []; this.have = 0; this.next = k; this.failed = null;
    p.stdout.on('data', (d: Buffer) => {
      if (this.proc !== p) return;
      this.chunks.push(d); this.have += d.length;
      if (this.have >= 3 * this.yuvBytes) p.stdout.pause();
      this.wake();
    });
    p.on('error', (e) => { if (this.proc === p) { this.failed = e; this.wake(); } });
    p.on('close', () => { if (this.proc === p && this.have < this.yuvBytes) { this.failed = new Error(`${this.file}: the ffmpeg decoder stopped`); this.wake(); } });
  }

  private wake(): void { const w = this.waiter; this.waiter = null; w?.(); }

  private stop(): void {
    const p = this.proc;
    this.proc = null;
    if (p) { p.stdout.removeAllListeners('data'); p.kill('SIGKILL'); }
  }

  /** Bytes held (decoded frames). */
  get bytes(): number { return this.all ? this.all.length : this.have + (this.yuv?.length ?? 0); }

  close(): void { this.stop(); this.all = null; this.chunks = []; this.have = 0; this.yuv = null; }
}
