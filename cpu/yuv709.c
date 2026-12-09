// The idle video's colours on Node: one Y'CbCr 4:2:0 frame (BT.709, limited range, as the packs' VP9 idle videos are
// made) to full-range rgb24, as a browser shows the video. Plain C, built for the native addon (native/node/build.sh:
// AVX-512, AVX2 and SSE4.1, auto-vectorised) and for WebAssembly SIMD128 (scripts/build-cpu-wasm.sh: cpu/yuv709w.wasm).
//
// The result matches ffmpeg's accurate conversion (scale flags bicubic+accurate_rnd+full_chroma_int+full_chroma_inp,
// node/ffmpeg.ts decodeToRgbFilter): mean 0.0035 levels, at most 1 level apart (kikka 1.2.2, 1280x720). The chroma is
// upsampled as that scale does: centre-sited 4:2:0 samples (the idle videos say "unspecified"), a 4-tap cubic per axis
// (B = 0, C = 0.6, swscale's bicubic), edges clamped. At this 2x the taps are fixed: -9, 77, 279, -27 (/320).
// Near the frame's edges swscale shifts its taps inside the frame (rows / columns 0..2 differ from the clamp by a few
// 320ths), and on odd sizes it stretches the chroma by W / ceil(W / 2): there the two differ more on hard synthetic
// chroma steps (test/node-yuv709.test.mjs); on real idle video the whole frame stays within 1 level.
// NAME: the exported function's name (yuv709_avx512, yuv709_avx2, yuv709_sse41 in the addon; yuv709 in WebAssembly).
// no fused multiply-add: every build (x86 kernels, WebAssembly) rounds each product the same way and gives the same bytes
#pragma STDC FP_CONTRACT OFF
#include <stdint.h>
#include <stdlib.h>
#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

#ifndef NAME
#define NAME yuv709
#endif

// BT.709 (Kr, Kb) and the limited range (Y 16..235, C 16..240): the only place these numbers are.
#define KR 0.2126
#define KB 0.0722
#define KG (1.0 - KR - KB)
#define YS (255.0 / 219.0)
#define CS (255.0 / 224.0)
// the chroma taps at 2x: each axis' weights sum to 320, so one sample of the 2D upsample is the sum / 102400
#define T0 (-9)
#define T1 77
#define T2 279
#define T3 (-27)
#define TT (320.0 * 320.0)

static inline int clampi(int i, int n) { return i < 0 ? 0 : i >= n ? n - 1 : i; }

/** One row: luma and the row's full-width chroma (sums of the 2D taps) to the R, G and B planes of the row. */
static void row_scalar(const uint8_t *restrict yr, const int32_t *restrict cu, const int32_t *restrict cv, int W,
                uint8_t *restrict pr, uint8_t *restrict pg, uint8_t *restrict pb) {
  const float ys = (float)YS, yo = (float)(-16.0 * YS);
  const float cs = (float)(CS / TT), co = (float)(-128.0 * CS);
  const float rv = (float)(2.0 * (1.0 - KR)), bu = (float)(2.0 * (1.0 - KB));
  const float gu = (float)(2.0 * KB * (1.0 - KB) / KG), gv = (float)(2.0 * KR * (1.0 - KR) / KG);
  for (int x = 0; x < W; x++) {
    const float l = (float)yr[x] * ys + yo, cb = (float)cu[x] * cs + co, cr = (float)cv[x] * cs + co;
    float R = l + rv * cr, G = l - gu * cb - gv * cr, B = l + bu * cb;
    // round half up, then clamp as integers (branch-free: the loop vectorises)
    int32_t ir = (int32_t)(R + 256.5f) - 256, ig = (int32_t)(G + 256.5f) - 256, ib = (int32_t)(B + 256.5f) - 256;
    ir = ir < 0 ? 0 : ir; ir = ir > 255 ? 255 : ir;
    ig = ig < 0 ? 0 : ig; ig = ig > 255 ? 255 : ig;
    ib = ib < 0 ? 0 : ib; ib = ib > 255 ? 255 : ib;
    pr[x] = (uint8_t)ir; pg[x] = (uint8_t)ig; pb[x] = (uint8_t)ib;
  }
}

#ifdef __wasm_simd128__
/** row() for WebAssembly SIMD128: 16 pixels a step (the autovectoriser's u8 <-> f32 widening and narrowing were slow). */
static void row(const uint8_t *restrict yr, const int32_t *restrict cu, const int32_t *restrict cv, int W,
                uint8_t *restrict pr, uint8_t *restrict pg, uint8_t *restrict pb) {
  const v128_t ys = wasm_f32x4_splat((float)YS), yo = wasm_f32x4_splat((float)(-16.0 * YS)), half = wasm_f32x4_splat(256.5f);
  const v128_t cs = wasm_f32x4_splat((float)(CS / TT)), co = wasm_f32x4_splat((float)(-128.0 * CS));
  const v128_t rv = wasm_f32x4_splat((float)(2.0 * (1.0 - KR))), bu = wasm_f32x4_splat((float)(2.0 * (1.0 - KB)));
  const v128_t gu = wasm_f32x4_splat((float)(2.0 * KB * (1.0 - KB) / KG)), gv = wasm_f32x4_splat((float)(2.0 * KR * (1.0 - KR) / KG));
  const v128_t off = wasm_i32x4_splat(256);
  int x = 0;
  for (; x + 16 <= W; x += 16) {
    const v128_t y8 = wasm_v128_load(yr + x);
    const v128_t y16lo = wasm_u16x8_extend_low_u8x16(y8), y16hi = wasm_u16x8_extend_high_u8x16(y8);
    v128_t yq[4] = { wasm_u32x4_extend_low_u16x8(y16lo), wasm_u32x4_extend_high_u16x8(y16lo), wasm_u32x4_extend_low_u16x8(y16hi), wasm_u32x4_extend_high_u16x8(y16hi) };
    v128_t R[4], G[4], B[4];
    for (int q = 0; q < 4; q++) {
      // the same operations in the same order as row_scalar (the native builds), so both give the same bytes
      const v128_t l = wasm_f32x4_add(wasm_f32x4_mul(wasm_f32x4_convert_i32x4(yq[q]), ys), yo);
      const v128_t cb = wasm_f32x4_add(wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_v128_load(cu + x + 4 * q)), cs), co);
      const v128_t cr = wasm_f32x4_add(wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_v128_load(cv + x + 4 * q)), cs), co);
      // round half up (+256.5, truncate a positive number, -256), clamped by the saturating narrows below
      R[q] = wasm_i32x4_sub(wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_add(wasm_f32x4_add(l, wasm_f32x4_mul(rv, cr)), half)), off);
      G[q] = wasm_i32x4_sub(wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_add(wasm_f32x4_sub(wasm_f32x4_sub(l, wasm_f32x4_mul(gu, cb)), wasm_f32x4_mul(gv, cr)), half)), off);
      B[q] = wasm_i32x4_sub(wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_add(wasm_f32x4_add(l, wasm_f32x4_mul(bu, cb)), half)), off);
    }
    // saturating narrows clamp to 0..255
    wasm_v128_store(pr + x, wasm_u8x16_narrow_i16x8(wasm_i16x8_narrow_i32x4(R[0], R[1]), wasm_i16x8_narrow_i32x4(R[2], R[3])));
    wasm_v128_store(pg + x, wasm_u8x16_narrow_i16x8(wasm_i16x8_narrow_i32x4(G[0], G[1]), wasm_i16x8_narrow_i32x4(G[2], G[3])));
    wasm_v128_store(pb + x, wasm_u8x16_narrow_i16x8(wasm_i16x8_narrow_i32x4(B[0], B[1]), wasm_i16x8_narrow_i32x4(B[2], B[3])));
  }
  if (x < W) row_scalar(yr + x, cu + x, cv + x, W - x, pr + x, pg + x, pb + x);
}
#else
#define row row_scalar
#endif

/** The row's planes into rgb24. */
static void interleave(const uint8_t *restrict pr, const uint8_t *restrict pg, const uint8_t *restrict pb, int W, uint8_t *restrict o) {
  int x = 0;
#ifdef __wasm_simd128__
  for (; x + 16 <= W; x += 16) {
    const v128_t r = wasm_v128_load(pr + x), g = wasm_v128_load(pg + x), b = wasm_v128_load(pb + x);
    // 48 bytes r g b r g b ...: three 16-byte stores, each two shuffles (r and g, then b into the third slots)
    const v128_t rg0 = wasm_i8x16_shuffle(r, g, 0, 16, 0, 1, 17, 1, 2, 18, 2, 3, 19, 3, 4, 20, 4, 5);
    const v128_t o0 = wasm_i8x16_shuffle(rg0, b, 0, 1, 16, 3, 4, 17, 6, 7, 18, 9, 10, 19, 12, 13, 20, 15);
    const v128_t rg1 = wasm_i8x16_shuffle(r, g, 21, 5, 6, 22, 6, 7, 23, 7, 8, 24, 8, 9, 25, 9, 10, 26);
    const v128_t o1 = wasm_i8x16_shuffle(rg1, b, 0, 21, 2, 3, 22, 5, 6, 23, 8, 9, 24, 11, 12, 25, 14, 15);
    const v128_t rg2 = wasm_i8x16_shuffle(r, g, 10, 11, 27, 11, 12, 28, 12, 13, 29, 13, 14, 30, 14, 15, 31, 15);
    const v128_t o2 = wasm_i8x16_shuffle(rg2, b, 26, 1, 2, 27, 4, 5, 28, 7, 8, 29, 10, 11, 30, 13, 14, 31);
    wasm_v128_store(o + 3 * x, o0); wasm_v128_store(o + 3 * x + 16, o1); wasm_v128_store(o + 3 * x + 32, o2);
  }
#endif
  for (; x < W; x++) { o[3 * x] = pr[x]; o[3 * x + 1] = pg[x]; o[3 * x + 2] = pb[x]; }
}

/**
 * y: W*H bytes, u and v: cw*ch bytes each (cw = (W+1)/2, ch = (H+1)/2), as yuv420p; rgb: W*H*3 bytes.
 * Returns 0, or -1 when out of memory.
 */
int NAME(const uint8_t *y, const uint8_t *u, const uint8_t *v, int W, int H, uint8_t *rgb) {
  if (W <= 0 || H <= 0) return -1;
  const int cw = (W + 1) / 2, ch = (H + 1) / 2, W2 = 2 * cw;
  // per row: vu, vv the chroma after the vertical pass with 2 clamped columns each side (integer sums, exact: at most
  // 255 * 392 * 392 < 2^31); cu, cv the full-width chroma; pr, pg, pb the row's planes before interleaving
  int32_t *ib = (int32_t *)malloc(sizeof(int32_t) * (size_t)(2 * (cw + 4) + 2 * W2));
  uint8_t *pl = (uint8_t *)malloc((size_t)3 * W2);
  if (!ib || !pl) { free(ib); free(pl); return -1; }
  int32_t *vu = ib, *vv = vu + cw + 4, *cu = vv + cw + 4, *cv = cu + W2;
  uint8_t *pr = pl, *pg = pr + W2, *pb = pg + W2;
  for (int r = 0; r < H; r++) {
    // vertical: output row r sits a quarter of a chroma row before (even r) or after (odd r) chroma row r/2
    const int k = r >> 1, odd = r & 1;
    const int r0 = clampi(k - 2 + odd, ch), r1 = clampi(k - 1 + odd, ch), r2 = clampi(k + odd, ch), r3 = clampi(k + 1 + odd, ch);
    const int32_t w0 = odd ? T3 : T0, w1 = odd ? T2 : T1, w2 = odd ? T1 : T2, w3 = odd ? T0 : T3;
    const uint8_t *u0 = u + (size_t)r0 * cw, *u1 = u + (size_t)r1 * cw, *u2 = u + (size_t)r2 * cw, *u3 = u + (size_t)r3 * cw;
    const uint8_t *v0 = v + (size_t)r0 * cw, *v1 = v + (size_t)r1 * cw, *v2 = v + (size_t)r2 * cw, *v3 = v + (size_t)r3 * cw;
    for (int i = 0; i < cw; i++) {
      vu[i + 2] = w0 * u0[i] + w1 * u1[i] + w2 * u2[i] + w3 * u3[i];
      vv[i + 2] = w0 * v0[i] + w1 * v1[i] + w2 * v2[i] + w3 * v3[i];
    }
    vu[0] = vu[1] = vu[2]; vu[cw + 2] = vu[cw + 3] = vu[cw + 1];
    vv[0] = vv[1] = vv[2]; vv[cw + 2] = vv[cw + 3] = vv[cw + 1];
    // horizontal: the same taps; output column 2i sits before chroma column i, 2i+1 after it (a[2] is column i)
    for (int i = 0; i < cw; i++) {
      const int32_t *a = vu + i, *b = vv + i;
      cu[2 * i] = T0 * a[0] + T1 * a[1] + T2 * a[2] + T3 * a[3];
      cu[2 * i + 1] = T3 * a[1] + T2 * a[2] + T1 * a[3] + T0 * a[4];
      cv[2 * i] = T0 * b[0] + T1 * b[1] + T2 * b[2] + T3 * b[3];
      cv[2 * i + 1] = T3 * b[1] + T2 * b[2] + T1 * b[3] + T0 * b[4];
    }
    row(y + (size_t)r * W, cu, cv, W, pr, pg, pb);
    uint8_t *o = rgb + (size_t)r * W * 3;
    interleave(pr, pg, pb, W, o);
  }
  free(ib); free(pl);
  return 0;
}
