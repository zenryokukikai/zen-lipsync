// ffmpeg (an optional external program): decodes the idle videos and encodes the outputs. Found on PATH, or given by
// the ffmpegPath option / the ZEN_LIPSYNC_FFMPEG environment variable.
import { spawn, spawnSync, type ChildProcess } from 'node:child_process';

export class FfmpegMissingError extends Error {
  override readonly name = 'FfmpegMissingError';
  constructor(path: string) {
    super(`ffmpeg was not found ("${path}"). ZEN-LipSync on Node needs ffmpeg for the idle video and the video outputs: install it (e.g. apt install ffmpeg) or pass { ffmpegPath }.`);
  }
}

const checked = new Map<string, boolean>();

/** The ffmpeg command to use; throws FfmpegMissingError when it does not run. */
export function resolveFfmpeg(path?: string): string {
  const p = path ?? process.env['ZEN_LIPSYNC_FFMPEG'] ?? 'ffmpeg';
  let ok = checked.get(p);
  if (ok === undefined) {
    const r = spawnSync(p, ['-hide_banner', '-version'], { stdio: 'ignore' });
    ok = r.status === 0;
    checked.set(p, ok);
  }
  if (!ok) throw new FfmpegMissingError(p);
  return p;
}

/**
 * The colour conversions between the idle video / the outputs (Y'CbCr 4:2:0, BT.709, limited range) and the frames the
 * SDK draws on (rgb24, full range), as a browser shows the video. One place for every ffmpeg scale on Node (idle decode,
 * video outputs, JPEG frames): the matrix, both ranges and the swscale flags are always given. ffmpeg's default scale
 * rounds coarsely and interpolates the chroma loosely, so an idle frame decoded and encoded again came out darker and
 * more saturated than the pack's (kikka: luma -0.96 levels on average; another avatar's wall: saturation 2.37 -> 2.84);
 * with accurate rounding and full chroma interpolation, decode + encode gives the pack's frame back (luma 0.000, chroma
 * 0.006 levels on average). bicubic is ffmpeg's default for the scale filter, written out so the flags are complete.
 */
export const SWS_FLAGS = 'bicubic+accurate_rnd+full_chroma_int+full_chroma_inp';

/**
 * -vf for decoding a BT.709 limited-range video to full-range rgb24 with ffmpeg. The idle videos are no longer read
 * this way (node/yuv709.ts converts ffmpeg's raw 4:2:0 itself, the same result within 1 level, faster); this filter is
 * the reference that conversion is tested against.
 */
export function decodeToRgbFilter(): string {
  return `scale=in_color_matrix=bt709:in_range=tv:out_range=full:flags=${SWS_FLAGS},format=rgb24`;
}

/**
 * -vf for encoding full-range rgb24 frames, optionally resized to `width` (height keeps the aspect ratio, even): as
 * BT.709 limited-range 4:2:0 for the videos, or (jpeg) as JFIF's BT.601 full-range 4:2:0, the matrix every JPEG
 * decoder (browsers too) assumes. The matrices are what the outputs had before; only the rounding changed.
 */
export function encodeFromRgbFilter(o: { width?: number | undefined; jpeg?: boolean } = {}): string {
  const size = o.width ? `${o.width}:-2` : 'iw:ih';
  const out = o.jpeg ? 'out_color_matrix=bt601:out_range=full' : 'out_color_matrix=bt709:out_range=tv';
  return `scale=${size}:in_range=full:${out}:flags=${SWS_FLAGS},format=${o.jpeg ? 'yuvj420p' : 'yuv420p'}`;
}

/** Runs ffmpeg and collects its stdout (for decoding). */
export function ffmpegOutput(ffmpeg: string, args: string[]): Promise<Buffer> {
  return new Promise((resolve, reject) => {
    const p = spawn(ffmpeg, ['-hide_banner', '-loglevel', 'error', ...args], { stdio: ['ignore', 'pipe', 'pipe'] });
    const out: Buffer[] = []; const err: Buffer[] = [];
    p.stdout.on('data', (d: Buffer) => out.push(d));
    p.stderr.on('data', (d: Buffer) => err.push(d));
    p.on('error', reject);
    p.on('close', (code) => code === 0 ? resolve(Buffer.concat(out)) : reject(new Error(`ffmpeg exited with ${code}: ${Buffer.concat(err).toString().slice(-500)}`)));
  });
}

/** Spawns an encoder: video frames (rgb24) on stdin, audio (f32le mono) on fd 3. */
export function spawnEncoder(ffmpeg: string, args: string[]): ChildProcess {
  return spawn(ffmpeg, ['-hide_banner', '-loglevel', 'error', ...args], { stdio: ['pipe', 'pipe', 'pipe', 'pipe'] });
}
