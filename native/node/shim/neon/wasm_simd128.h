// The WebAssembly SIMD128 intrinsics used by cpu/lip8w.c, on aarch64 NEON (128-bit), as shim/wasm_simd128.h does on
// x86 SSE4.1. Each maps to instructions with the same result for the values the kernel uses (no NaN, in-range
// conversions), so the native kernel computes the same integers as cpu/lip8w.wasm. build.sh puts this directory
// before shim/ on the include path for aarch64 builds.
#pragma once
#include <arm_neon.h>
#include <stdint.h>
#include <string.h>
typedef int32x4_t v128_t;
static inline v128_t wasm_v128_load(const void *p) { return vreinterpretq_s32_u8(vld1q_u8((const uint8_t *)p)); }
static inline void wasm_v128_store(void *p, v128_t v) { vst1q_u8((uint8_t *)p, vreinterpretq_u8_s32(v)); }
static inline v128_t wasm_v128_load32_splat(const void *p) { int32_t x; memcpy(&x, p, 4); return vdupq_n_s32(x); }
static inline v128_t wasm_i32x4_splat(int32_t x) { return vdupq_n_s32(x); }
static inline v128_t wasm_i32x4_add(v128_t a, v128_t b) { return vaddq_s32(a, b); }
// i32x4.dot_i16x8_s: lane i = a[2i] * b[2i] + a[2i+1] * b[2i+1] (wrapping), as SSE's pmaddwd
static inline v128_t wasm_i32x4_dot_i16x8(v128_t a, v128_t b) {
  const int16x8_t x = vreinterpretq_s16_s32(a), y = vreinterpretq_s16_s32(b);
  return vpaddq_s32(vmull_s16(vget_low_s16(x), vget_low_s16(y)), vmull_high_s16(x, y));
}
#define F(v) vreinterpretq_f32_s32(v)
#define I(v) vreinterpretq_s32_f32(v)
static inline v128_t wasm_f32x4_splat(float x) { return I(vdupq_n_f32(x)); }
static inline v128_t wasm_f32x4_add(v128_t a, v128_t b) { return I(vaddq_f32(F(a), F(b))); }
static inline v128_t wasm_f32x4_mul(v128_t a, v128_t b) { return I(vmulq_f32(F(a), F(b))); }
static inline v128_t wasm_f32x4_max(v128_t a, v128_t b) { return I(vmaxq_f32(F(a), F(b))); }
static inline v128_t wasm_f32x4_min(v128_t a, v128_t b) { return I(vminq_f32(F(a), F(b))); }
static inline v128_t wasm_f32x4_convert_i32x4(v128_t a) { return I(vcvtq_f32_s32(a)); }
static inline v128_t wasm_f32x4_nearest(v128_t a) { return I(vrndnq_f32(F(a))); }  // ties to even, as wasm
static inline v128_t wasm_i32x4_trunc_sat_f32x4(v128_t a) { return vcvtq_s32_f32(F(a)); }  // toward zero, saturating
#undef F
#undef I
