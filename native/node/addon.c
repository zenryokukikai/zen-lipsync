// ZEN-LipSync native frame model for Node (N-API: linux-x64, darwin-x64, win32-x64, linux-arm64, darwin-arm64), two
// kinds. On aarch64 every part has one kernel, NEON (baseline on aarch64, no CPU check): float32 lipf_neon ('neon'),
// int8 cpu/lip8w.c through shim/neon/wasm_simd128.h ('neon'), sconv and yuv709 built for aarch64 ('neon');
// createF32 / init take 'auto' or 'neon'. Windows (clang-cl) uses port.h for the POSIX / GCC parts. The x86-64 kernels:
// - float32 (native/x86/lipf.c, the WebGPU frame model's arithmetic): AVX-512F > AVX2+FMA, picked at run time. Any
//   number of models; each run() may be called from several threads.
//   JS: a.createF32(Float32Array blob, kernel?: 'auto'|'avx512'|'avx2') -> { model, kernel };
//       a.runF32(model, feat, z, out); a.blobSizeF32() -> floats the blob must have.
// - int8 (frame.lip8): AVX-512 VNNI (native/x86/lip8.c) > AVX2 > SSE4.1 (cpu/lip8w.c through shim/). One model per
//   process (the weights are global to the library); init() again with the same bytes is allowed, other bytes refused.
//   JS: a.init(Uint8Array weights, kernel?: 'auto'|'avx512'|'avx2'|'sse41') -> kernel; a.run(feat, z, out).
// feat Float32Array [28160], z [640], out [168960]; run calls are synchronous (a few ms).
// - the sentence model's conv1d (native/x86/sconv.c): a.sconv(x, w, b, C, T, dil, r|null, y); AVX-512F > AVX2,
//   chosen once; a.sconvKernel() -> 'avx512' | 'avx2' | 'neon' | '' (none: the caller uses another conv).
// - the idle video's colours (cpu/yuv709.c): a.yuv709(yuv420p Uint8Array, W, H, rgb24 Uint8Array); AVX-512BW > AVX2 >
//   SSE4.1, chosen once (aarch64: NEON); a.yuv709Kernel() -> 'avx512' | 'avx2' | 'sse41' | 'neon' | ''.
#include <node_api.h>
#if defined(_WIN32)
#define ZL_PORT_WIN32_API
#include "port.h"  // clang-cl: pthread mutex / once and __builtin_cpu_supports on the Win32 API and CPUID
#else
#include <pthread.h>
#endif
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct LipF LipF;
#if defined(__x86_64__)
int lip8_avx512_init(const uint8_t *w, int n); void lip8_avx512_run(const float *feat, const float *z, float *out);
int lip8_avx2_init_impl(const uint8_t *w, int n); void lip8_avx2_run_impl(const float *feat, const float *z, float *out);
int lip8_sse41_init_impl(const uint8_t *w, int n); void lip8_sse41_run_impl(const float *feat, const float *z, float *out);

LipF *lipf_avx512_create(const float *blob, size_t n); int lipf_avx512_run(const LipF *m, const float *feat, const float *z, float *out);
void lipf_avx512_destroy(LipF *m); size_t lipf_avx512_blob_size(void);
LipF *lipf_avx2_create(const float *blob, size_t n); int lipf_avx2_run(const LipF *m, const float *feat, const float *z, float *out);
void lipf_avx2_destroy(LipF *m);
void lipf_avx512_thread_free(void); void lipf_avx2_thread_free(void);
/* an environment (the main thread or a worker) ends: free the float32 model's scratch of its thread (lipf.c) */
static void f32_thread_cleanup(void *arg) { (void)arg; lipf_avx512_thread_free(); lipf_avx2_thread_free(); }
#define NK 3                                             /* int8 kernels 1..NK */
static const char *NAMES[] = { "", "avx512", "avx2", "sse41" };
static const char *const K8_NONE = "this CPU has neither AVX-512 VNNI, AVX2 nor SSE4.1";
static const char *const K8_ASK = "kernel must be auto, avx512, avx2 or sse41";
#elif defined(__aarch64__)
int lip8_neon_init_impl(const uint8_t *w, int n); void lip8_neon_run_impl(const float *feat, const float *z, float *out);
LipF *lipf_neon_create(const float *blob, size_t n); int lipf_neon_run(const LipF *m, const float *feat, const float *z, float *out);
void lipf_neon_destroy(LipF *m); size_t lipf_neon_blob_size(void); void lipf_neon_thread_free(void);
static void f32_thread_cleanup(void *arg) { (void)arg; lipf_neon_thread_free(); }
#define NK 1
static const char *NAMES[] = { "", "neon" };
static const char *const K8_NONE = "no int8 kernel";
static const char *const K8_ASK = "kernel must be auto or neon";
#else
#error "the native addon is built for x86-64 or aarch64"
#endif

static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static int kernel = 0;  // 0 none, else 1..NK (x86-64: 1 avx512, 2 avx2, 3 sse41; aarch64: 1 neon)
static uint64_t whash;  // FNV-1a of the weights loaded

static uint64_t fnv(const uint8_t *p, size_t n) { uint64_t h = 1469598103934665603ULL; for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ULL; } return h; }
static int supports(int k) {
#if defined(__x86_64__)
  __builtin_cpu_init();
  if (k == 1) return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl")
    && __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512vbmi");
  if (k == 2) return __builtin_cpu_supports("avx2");
  if (k == 3) return __builtin_cpu_supports("sse4.1");
  return 0;
#else
  return k == 1;  /* NEON is part of every aarch64 CPU */
#endif
}
static int lip8_init_k(int k, const uint8_t *w, int n) {
#if defined(__x86_64__)
  return k == 1 ? lip8_avx512_init(w, n) : k == 2 ? lip8_avx2_init_impl(w, n) : lip8_sse41_init_impl(w, n);
#else
  (void)k; return lip8_neon_init_impl(w, n);
#endif
}

#define THROW(msg) do { napi_throw_error(env, NULL, msg); return NULL; } while (0)
#define CHECK(x) do { if ((x) != napi_ok) THROW("zen-lipsync native: N-API call failed"); } while (0)

static napi_value js_init(napi_env env, napi_callback_info info) {
  size_t argc = 2; napi_value argv[2]; CHECK(napi_get_cb_info(env, info, &argc, argv, NULL, NULL));
  void *data; size_t len; napi_typedarray_type t; napi_value ab; size_t off;
  if (argc < 1 || napi_get_typedarray_info(env, argv[0], &t, &len, &data, &ab, &off) != napi_ok || t != napi_uint8_array) THROW("init(weights: Uint8Array, kernel?)");
  char want[16] = "auto"; size_t wl;
  if (argc > 1) { napi_valuetype vt; napi_typeof(env, argv[1], &vt); if (vt == napi_string) napi_get_value_string_utf8(env, argv[1], want, sizeof want, &wl); }
  int k = 0;
  if (!strcmp(want, "auto")) { k = 1; while (k <= NK && !supports(k)) k++; if (k > NK) THROW(K8_NONE); }
  else { k = 1; while (k <= NK && strcmp(want, NAMES[k])) k++; if (k > NK) THROW(K8_ASK); if (!supports(k)) THROW("this CPU does not support the kernel asked for"); }
  uint64_t h = fnv(data, len);
  pthread_mutex_lock(&mu);
  if (kernel) {
    int same = h == whash && k == kernel; pthread_mutex_unlock(&mu);
    if (!same) THROW("one native frame model per process: already loaded with other weights or another kernel");
  } else {
    int r = lip8_init_k(k, data, (int)len);
    if (r) { pthread_mutex_unlock(&mu); THROW("frame.lip8: invalid weights file"); }
    kernel = k; whash = h; pthread_mutex_unlock(&mu);
  }
  napi_value s; CHECK(napi_create_string_utf8(env, NAMES[k], NAPI_AUTO_LENGTH, &s)); return s;
}

static int f32(napi_env env, napi_value v, float **p, size_t n) {
  void *data; size_t len; napi_typedarray_type t; napi_value ab; size_t off;
  if (napi_get_typedarray_info(env, v, &t, &len, &data, &ab, &off) != napi_ok || t != napi_float32_array || len != n) return 0;
  *p = data; return 1;
}

static napi_value js_run(napi_env env, napi_callback_info info) {
  size_t argc = 3; napi_value argv[3]; CHECK(napi_get_cb_info(env, info, &argc, argv, NULL, NULL));
  float *feat, *z, *out;
  if (argc < 3 || !f32(env, argv[0], &feat, 32 * 20 * 44) || !f32(env, argv[1], &z, 640) || !f32(env, argv[2], &out, 3 * 160 * 352)) THROW("run(feat: Float32Array(28160), z: Float32Array(640), out: Float32Array(168960))");
  if (!kernel) THROW("init() first");
#if defined(__x86_64__)
  if (kernel == 1) lip8_avx512_run(feat, z, out);  // per-thread scratch: no lock
  else { pthread_mutex_lock(&mu); if (kernel == 2) lip8_avx2_run_impl(feat, z, out); else lip8_sse41_run_impl(feat, z, out); pthread_mutex_unlock(&mu); }
#else
  pthread_mutex_lock(&mu); lip8_neon_run_impl(feat, z, out); pthread_mutex_unlock(&mu);  // cpu/lip8w.c: global scratch
#endif
  return NULL;
}

static napi_value js_supported(napi_env env, napi_callback_info info) {
  (void)info; napi_value arr; CHECK(napi_create_array(env, &arr)); uint32_t i = 0;
  for (int k = 1; k <= NK; k++) if (supports(k)) { napi_value s; CHECK(napi_create_string_utf8(env, NAMES[k], NAPI_AUTO_LENGTH, &s)); CHECK(napi_set_element(env, arr, i++, s)); }
  return arr;
}

/* float32 kernels: x86-64 1 avx512, 2 avx2; aarch64 1 neon */
#if defined(__x86_64__)
#define NKF 2
static const char *FNAMES[] = { "", "avx512", "avx2" };
static const char *const KF_NONE = "this CPU has neither AVX-512F nor AVX2 with FMA";
static const char *const KF_ASK = "float32 kernel must be auto, avx512 or avx2";
static int supports_f32(int k) {
  __builtin_cpu_init();
  // the AVX-512 float32 build uses exactly these (native/node/build.sh: F CD BW DQ VL + FMA)
  if (k == 1) return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512cd") && __builtin_cpu_supports("avx512bw")
                     && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("fma");
  if (k == 2) return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  return 0;
}
static LipF *f32_create(int k, const float *b, size_t n) { return k == 1 ? lipf_avx512_create(b, n) : lipf_avx2_create(b, n); }
static void f32_destroy(int k, LipF *m) { if (k == 1) lipf_avx512_destroy(m); else lipf_avx2_destroy(m); }
static int f32_run(int k, const LipF *m, const float *f, const float *z, float *o) { return k == 1 ? lipf_avx512_run(m, f, z, o) : lipf_avx2_run(m, f, z, o); }
static size_t f32_blob_size(void) { return lipf_avx512_blob_size(); }
#else
#define NKF 1
static const char *FNAMES[] = { "", "neon" };
static const char *const KF_NONE = "no float32 kernel";
static const char *const KF_ASK = "float32 kernel must be auto or neon";
static int supports_f32(int k) { return k == 1; }
static LipF *f32_create(int k, const float *b, size_t n) { (void)k; return lipf_neon_create(b, n); }
static void f32_destroy(int k, LipF *m) { (void)k; lipf_neon_destroy(m); }
static int f32_run(int k, const LipF *m, const float *f, const float *z, float *o) { (void)k; return lipf_neon_run(m, f, z, o); }
static size_t f32_blob_size(void) { return lipf_neon_blob_size(); }
#endif
typedef struct { LipF *m; int k; } F32Model;
static void f32_free(napi_env env, void *data, void *hint) {
  (void)env; (void)hint; F32Model *h = data;
  f32_destroy(h->k, h->m);
  free(h);
}

static napi_value js_create_f32(napi_env env, napi_callback_info info) {
  size_t argc = 2; napi_value argv[2]; CHECK(napi_get_cb_info(env, info, &argc, argv, NULL, NULL));
  float *blob; void *data; size_t len; napi_typedarray_type t; napi_value ab; size_t off;
  if (argc < 1 || napi_get_typedarray_info(env, argv[0], &t, &len, &data, &ab, &off) != napi_ok || t != napi_float32_array) THROW("createF32(blob: Float32Array, kernel?)");
  blob = data;
  char want[16] = "auto"; size_t wl;
  if (argc > 1) { napi_valuetype vt; napi_typeof(env, argv[1], &vt); if (vt == napi_string) napi_get_value_string_utf8(env, argv[1], want, sizeof want, &wl); }
  int k = 0;
  if (!strcmp(want, "auto")) { k = 1; while (k <= NKF && !supports_f32(k)) k++; if (k > NKF) THROW(KF_NONE); }
  else { k = 1; while (k <= NKF && strcmp(want, FNAMES[k])) k++; if (k > NKF) THROW(KF_ASK); if (!supports_f32(k)) THROW("this CPU does not support the kernel asked for"); }
  F32Model *h = malloc(sizeof *h); if (!h) THROW("out of memory");
  h->k = k; h->m = f32_create(k, blob, len);
  if (!h->m) { free(h); THROW("frame model weights: wrong size, or out of memory"); }
  napi_value obj, ext, ks;
  CHECK(napi_create_object(env, &obj));
  if (napi_create_external(env, h, f32_free, NULL, &ext) != napi_ok) { f32_free(env, h, NULL); THROW("zen-lipsync native: N-API call failed"); }
  CHECK(napi_create_string_utf8(env, FNAMES[k], NAPI_AUTO_LENGTH, &ks));
  CHECK(napi_set_named_property(env, obj, "model", ext)); CHECK(napi_set_named_property(env, obj, "kernel", ks));
  return obj;
}

static napi_value js_run_f32(napi_env env, napi_callback_info info) {
  size_t argc = 4; napi_value argv[4]; CHECK(napi_get_cb_info(env, info, &argc, argv, NULL, NULL));
  F32Model *h; float *feat, *z, *out;
  if (argc < 4 || napi_get_value_external(env, argv[0], (void **)&h) != napi_ok || !h
      || !f32(env, argv[1], &feat, 32 * 20 * 44) || !f32(env, argv[2], &z, 640) || !f32(env, argv[3], &out, 3 * 160 * 352)) THROW("runF32(model, feat: Float32Array(28160), z: Float32Array(640), out: Float32Array(168960))");
  int r = f32_run(h->k, h->m, feat, z, out);
  if (r) THROW("out of memory");
  return NULL;
}

typedef void (*SconvFn)(const float *x, const float *w, const float *b, int C, int T, int dil, const float *r, float *y);
#if defined(__x86_64__)
void sconv_avx512(const float *x, const float *w, const float *b, int C, int T, int dil, const float *r, float *y);
void sconv_avx2(const float *x, const float *w, const float *b, int C, int T, int dil, const float *r, float *y);
static const SconvFn SCONV[] = { NULL, sconv_avx512, sconv_avx2 };
static const char *SCONV_NAMES[] = { "", "avx512", "avx2" };
#else
void sconv_neon(const float *x, const float *w, const float *b, int C, int T, int dil, const float *r, float *y);
static const SconvFn SCONV[] = { NULL, sconv_neon };
static const char *SCONV_NAMES[] = { "", "neon" };
#endif

static int f32arr(napi_env env, napi_value v, float **p, size_t *n) {
  void *data; size_t len; napi_typedarray_type t; napi_value ab; size_t off;
  if (napi_get_typedarray_info(env, v, &t, &len, &data, &ab, &off) != napi_ok || t != napi_float32_array) return 0;
  *p = data; *n = len; return 1;
}

/* The sentence conv's kernel, chosen once: x86-64 1 AVX-512F, 2 AVX2+FMA, 0 none (then sconvKernel() is '' and JS
 * uses another conv; ZEN_LIPSYNC_KERNEL=avx2 or sse41 keeps it off AVX-512, as it does the frame models); aarch64 1. */
static int sconv_k;
static pthread_once_t sconv_once = PTHREAD_ONCE_INIT;  /* several worker threads may ask at the same time */
static void sconv_pick(void) {
#if defined(__x86_64__)
  const char *want = getenv("ZEN_LIPSYNC_KERNEL");
  const int no512 = want && (!strcmp(want, "avx2") || !strcmp(want, "sse41"));
  __builtin_cpu_init();
  sconv_k = !no512 && __builtin_cpu_supports("avx512f") ? 1 : __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") ? 2 : 0;
#else
  sconv_k = 1;
#endif
}
static int sconv_kernel(void) { pthread_once(&sconv_once, sconv_pick); return sconv_k; }

static napi_value js_sconv_kernel(napi_env env, napi_callback_info info) {
  (void)info; napi_value v; const int k = sconv_kernel();
  CHECK(napi_create_string_utf8(env, SCONV_NAMES[k], NAPI_AUTO_LENGTH, &v)); return v;
}

static napi_value js_sconv(napi_env env, napi_callback_info info) {
  size_t argc = 8; napi_value argv[8]; CHECK(napi_get_cb_info(env, info, &argc, argv, NULL, NULL));
  float *x, *w, *b, *r = NULL, *y; size_t nx, nw, nb, nr = 0, ny; int32_t C, T, dil;
  if (argc < 8 || !f32arr(env, argv[0], &x, &nx) || !f32arr(env, argv[1], &w, &nw) || !f32arr(env, argv[2], &b, &nb)
      || napi_get_value_int32(env, argv[3], &C) != napi_ok || napi_get_value_int32(env, argv[4], &T) != napi_ok || napi_get_value_int32(env, argv[5], &dil) != napi_ok
      || !f32arr(env, argv[7], &y, &ny)) THROW("sconv(x, w, b, C, T, dil, r|null, y)");
  napi_valuetype rt; napi_typeof(env, argv[6], &rt);
  if (rt != napi_null && !f32arr(env, argv[6], &r, &nr)) THROW("sconv: r must be a Float32Array or null");
  if (C <= 0 || T <= 0 || dil <= 0 || nx < (size_t)C * T || nw < (size_t)256 * C * 3 || nb < 256 || ny < (size_t)256 * T || (r && nr < (size_t)256 * T)) THROW("sconv: sizes");
  const int k = sconv_kernel();
  if (!k) THROW("sconv: no kernel for this CPU (x86-64 needs AVX-512F or AVX2 with FMA)");
  SCONV[k](x, w, b, C, T, dil, r, y);
  return NULL;
}

typedef int (*Yuv709Fn)(const uint8_t *, const uint8_t *, const uint8_t *, int, int, uint8_t *);
#if defined(__x86_64__)
int yuv709_avx512(const uint8_t *y, const uint8_t *u, const uint8_t *v, int W, int H, uint8_t *rgb);
int yuv709_avx2(const uint8_t *y, const uint8_t *u, const uint8_t *v, int W, int H, uint8_t *rgb);
int yuv709_sse41(const uint8_t *y, const uint8_t *u, const uint8_t *v, int W, int H, uint8_t *rgb);
static const Yuv709Fn YUV[] = { NULL, yuv709_avx512, yuv709_avx2, yuv709_sse41 };
static const char *YUV_NAMES[] = { "", "avx512", "avx2", "sse41" };
#else
int yuv709_neon(const uint8_t *y, const uint8_t *u, const uint8_t *v, int W, int H, uint8_t *rgb);
static const Yuv709Fn YUV[] = { NULL, yuv709_neon };
static const char *YUV_NAMES[] = { "", "neon" };
#endif
/* The colour conversion's kernel, chosen once (ZEN_LIPSYNC_KERNEL=avx2 / sse41 keeps it lower, as the frame models). */
static int yuv_k;
static pthread_once_t yuv_once = PTHREAD_ONCE_INIT;
static void yuv_pick(void) {
#if defined(__x86_64__)
  const char *want = getenv("ZEN_LIPSYNC_KERNEL");
  const int no512 = want && (!strcmp(want, "avx2") || !strcmp(want, "sse41")), no2 = want && !strcmp(want, "sse41");
  __builtin_cpu_init();
  yuv_k = !no512 && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq") ? 1
    : !no2 && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") ? 2 : __builtin_cpu_supports("sse4.1") ? 3 : 0;
#else
  yuv_k = 1;
#endif
}
static int yuv_kernel(void) { pthread_once(&yuv_once, yuv_pick); return yuv_k; }

static napi_value js_yuv709_kernel(napi_env env, napi_callback_info info) {
  (void)info; napi_value v; CHECK(napi_create_string_utf8(env, YUV_NAMES[yuv_kernel()], NAPI_AUTO_LENGTH, &v)); return v;
}

static napi_value js_yuv709(napi_env env, napi_callback_info info) {
  size_t argc = 4; napi_value argv[4]; CHECK(napi_get_cb_info(env, info, &argc, argv, NULL, NULL));
  void *src, *dst; size_t ns, nd; napi_typedarray_type ts, td; napi_value ab; size_t off; int32_t W, H;
  double dW, dH;
  if (argc < 4 || napi_get_typedarray_info(env, argv[0], &ts, &ns, &src, &ab, &off) != napi_ok || ts != napi_uint8_array
      || napi_get_value_double(env, argv[1], &dW) != napi_ok || napi_get_value_double(env, argv[2], &dH) != napi_ok
      || napi_get_typedarray_info(env, argv[3], &td, &nd, &dst, &ab, &off) != napi_ok || td != napi_uint8_array) THROW("yuv709(yuv: Uint8Array, W, H, rgb: Uint8Array)");
  /* whole numbers only (as the WebAssembly wrapper): 8.5 is refused, not truncated */
  if (!(dW >= 1 && dW <= 16384 && dH >= 1 && dH <= 16384) || dW != (double)(int32_t)dW || dH != (double)(int32_t)dH) THROW("yuv709: size");
  W = (int32_t)dW; H = (int32_t)dH;
  const size_t cw = ((size_t)W + 1) / 2, ch = ((size_t)H + 1) / 2, ny = (size_t)W * H;
  if (ns < ny + 2 * cw * ch || nd < ny * 3) THROW("yuv709: buffer sizes");
  const int k = yuv_kernel();
  if (!k) THROW("yuv709: no kernel for this CPU (x86-64 needs AVX-512, AVX2 or SSE4.1)");
  const uint8_t *y = src;
  if (YUV[k](y, y + ny, y + ny + cw * ch, W, H, dst)) THROW("out of memory");
  return NULL;
}

static napi_value js_blob_size_f32(napi_env env, napi_callback_info info) {
  (void)info; napi_value v; CHECK(napi_create_double(env, (double)f32_blob_size(), &v)); return v;
}

NAPI_MODULE_INIT() {
  napi_property_descriptor d[] = {
    { "init", NULL, js_init, NULL, NULL, NULL, napi_default, NULL },
    { "run", NULL, js_run, NULL, NULL, NULL, napi_default, NULL },
    { "supported", NULL, js_supported, NULL, NULL, NULL, napi_default, NULL },
    { "createF32", NULL, js_create_f32, NULL, NULL, NULL, napi_default, NULL },
    { "runF32", NULL, js_run_f32, NULL, NULL, NULL, napi_default, NULL },
    { "blobSizeF32", NULL, js_blob_size_f32, NULL, NULL, NULL, napi_default, NULL },
    { "sconv", NULL, js_sconv, NULL, NULL, NULL, napi_default, NULL },
    { "sconvKernel", NULL, js_sconv_kernel, NULL, NULL, NULL, napi_default, NULL },
    { "yuv709", NULL, js_yuv709, NULL, NULL, NULL, napi_default, NULL },
    { "yuv709Kernel", NULL, js_yuv709_kernel, NULL, NULL, NULL, napi_default, NULL },
  };
  napi_define_properties(env, exports, sizeof d / sizeof d[0], d);
  /* runs on this environment's thread when it is torn down (a worker thread stopped) */
  napi_add_env_cleanup_hook(env, f32_thread_cleanup, NULL);
  return exports;
}
