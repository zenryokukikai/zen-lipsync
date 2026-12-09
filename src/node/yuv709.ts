// The idle video's colours on Node: Y'CbCr 4:2:0 frames (BT.709, limited range) to full-range rgb24, by the SDK itself
// (cpu/yuv709.c) instead of ffmpeg's scale: the native addon (AVX-512 / AVX2 / SSE4.1), else the same C built to
// WebAssembly SIMD128 (cpu/yuv709w.wasm). Matches ffmpeg's accurate scale (node/ffmpeg.ts decodeToRgbFilter) within 1
// level (mean 0.0035) and costs a fraction of it (1280x720, one thread on a Xeon 4316: AVX-512 1.5 ms, AVX2 1.6 ms,
// SSE4.1 2.7 ms, WebAssembly 5 ms, against about 7 ms for ffmpeg's accurate scale).
import { createRequire } from 'node:module';
import { nativeAddonPath } from './frame-model.js';

/** Converts one frame: yuv (W*H + 2*cw*ch bytes, yuv420p) -> rgb (W*H*3 bytes). */
export type Yuv709 = ((yuv: Uint8Array, W: number, H: number, rgb: Uint8Array) => void) & { readonly kernel: string };

/** Bytes of one yuv420p frame. */
export function yuv420Bytes(W: number, H: number): number { return W * H + 2 * Math.ceil(W / 2) * Math.ceil(H / 2); }

interface Yuv709Addon { yuv709?(yuv: Uint8Array, W: number, H: number, rgb: Uint8Array): void; yuv709Kernel?(): string }
interface Yuv709Module { HEAPU8: Uint8Array; _malloc(n: number): number; _free(p: number): void; _yuv709(y: number, u: number, v: number, W: number, H: number, rgb: number): number }

let shared: Promise<Yuv709> | null = null;

/**
 * The conversion for this process (one, shared): the addon's when it is built and has it (ZEN_LIPSYNC_NATIVE as the
 * frame models; backend 'cpu-wasm' does not apply here), else WebAssembly.
 */
export function yuv709(): Promise<Yuv709> {
  if (!shared) {
    const p = (async () => nativeYuv709() ?? await wasmYuv709())();
    // a failed load is not kept: the next call tries again
    p.catch(() => { if (shared === p) shared = null; });
    shared = p;
  }
  return shared;
}

/** The addon's conversion, or null when the addon is missing or older (no yuv709). */
export function nativeYuv709(): Yuv709 | null {
  try {
    const p = nativeAddonPath();
    if (!p) return null;
    const a = createRequire(import.meta.url)(p) as Yuv709Addon;
    const k = typeof a.yuv709 === 'function' && typeof a.yuv709Kernel === 'function' ? a.yuv709Kernel() : '';
    if (!k) return null;
    const f = ((yuv: Uint8Array, W: number, H: number, rgb: Uint8Array): void => a.yuv709!(yuv, W, H, rgb)) as Yuv709;
    return Object.assign(f, { kernel: k });
  } catch { return null; }
}

/**
 * The conversion on cpu/yuv709w.wasm: one block in its memory for a frame in and out (grown when a larger frame comes,
 * then kept), the frame copied in and the RGB copied out. Single-threaded per process (as Node's JS is).
 */
export async function wasmYuv709(): Promise<Yuv709> {
  const create = (await import(`${new URL('../../cpu', import.meta.url).href}/yuv709w.mjs`)).default as () => Promise<Yuv709Module>;
  const m = await create();
  let base = 0, cap = 0;
  const f = ((yuv: Uint8Array, W: number, H: number, rgb: Uint8Array): void => {
    // the addon's limits (addon.c js_yuv709), so a frame is refused the same way on both, and the sizes stay far below
    // WebAssembly's 32-bit addresses
    if (!Number.isInteger(W) || !Number.isInteger(H) || W <= 0 || H <= 0 || W > 16384 || H > 16384) throw new Error('yuv709: size');
    const nin = yuv420Bytes(W, H), nout = W * H * 3;
    if (yuv.length < nin || rgb.length < nout) throw new Error('yuv709: buffer sizes');
    if (nin + nout > cap) {
      if (base) m._free(base);
      base = 0; cap = 0;
      const p = m._malloc(nin + nout);
      if (!p) throw new Error('yuv709: out of WebAssembly memory');
      base = p >>> 0; cap = nin + nout;
    }
    const ny = W * H, nc = Math.ceil(W / 2) * Math.ceil(H / 2);
    m.HEAPU8.set(yuv.subarray(0, nin), base);
    if (m._yuv709(base, base + ny, base + ny + nc, W, H, base + nin)) throw new Error('yuv709: out of memory');
    rgb.set(m.HEAPU8.subarray(base + nin, base + nin + nout));
  }) as Yuv709;
  return Object.assign(f, { kernel: 'wasm' });
}
