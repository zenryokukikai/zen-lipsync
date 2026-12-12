// Portability for the native addon and its kernels on Windows (clang-cl, _WIN32 only): the POSIX / GCC constructs
// they use, mapped to the Windows ones. The sources include this header only under _WIN32, so the Linux and macOS
// builds compile exactly what they compiled before.
// ZL_PORT_WIN32_API (addon.c): also the lock, the once and the CPU checks (these need <windows.h>, which the kernels
// do not include: it defines macros such as near, far and small).
#pragma once
#if defined(_WIN32)
#include <stdlib.h>
#include <string.h>
#include <malloc.h>
#include <time.h>

// aligned memory: the Windows C runtime has neither posix_memalign nor aligned_alloc; blocks from _aligned_malloc are
// freed with _aligned_free (ZL_AFREE), blocks from malloc / calloc with free as before
static inline int zl_posix_memalign(void **p, size_t a, size_t n) { *p = _aligned_malloc(n ? n : 1, a); return *p ? 0 : 1; }
#define posix_memalign(p, a, n) zl_posix_memalign((p), (a), (n))
#define aligned_alloc(a, n) _aligned_malloc((n) ? (n) : 1, (a))
#define ZL_AFREE _aligned_free

// thread-local storage
#define __thread __declspec(thread)

// lip8.c's timer (its profiler only, never on in the addon)
#ifndef CLOCK_MONOTONIC
#define CLOCK_MONOTONIC 1
#endif
#define clock_gettime(c, t) ((void)(c), timespec_get((t), TIME_UTC))

#ifdef ZL_PORT_WIN32_API
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <intrin.h>

// the CPU checks: CPUID plus the register state the OS saves (XCR0), as GCC's __builtin_cpu_supports does
__attribute__((target("xsave"))) static int zl_cpu_supports(const char *f) {
  int a[4], b[4];
  __cpuid(a, 0); const int max = a[0];
  __cpuid(a, 1);
  const unsigned long long xcr0 = (a[2] >> 27) & 1 ? _xgetbv(0) : 0;  // OSXSAVE
  const int ymm = (xcr0 & 0x6) == 0x6, zmm = (xcr0 & 0xe6) == 0xe6;
  if (max >= 7) __cpuidex(b, 7, 0); else memset(b, 0, sizeof b);
  if (!strcmp(f, "sse4.1")) return (a[2] >> 19) & 1;
  if (!strcmp(f, "fma")) return ((a[2] >> 12) & 1) && ymm;
  if (!strcmp(f, "avx2")) return ((b[1] >> 5) & 1) && ymm;
  if (!strcmp(f, "avx512f")) return ((b[1] >> 16) & 1) && zmm;
  if (!strcmp(f, "avx512dq")) return ((b[1] >> 17) & 1) && zmm;
  if (!strcmp(f, "avx512cd")) return ((b[1] >> 28) & 1) && zmm;
  if (!strcmp(f, "avx512bw")) return ((b[1] >> 30) & 1) && zmm;
  if (!strcmp(f, "avx512vl")) return ((b[1] >> 31) & 1) && zmm;
  if (!strcmp(f, "avx512vbmi")) return ((b[2] >> 1) & 1) && zmm;
  if (!strcmp(f, "avx512vnni")) return ((b[2] >> 11) & 1) && zmm;
  return 0;
}
#define __builtin_cpu_init() ((void)0)
#define __builtin_cpu_supports(f) zl_cpu_supports(f)

// the addon's lock and once (pthread elsewhere)
typedef SRWLOCK pthread_mutex_t;
#define PTHREAD_MUTEX_INITIALIZER SRWLOCK_INIT
#define pthread_mutex_lock(m) AcquireSRWLockExclusive(m)
#define pthread_mutex_unlock(m) ReleaseSRWLockExclusive(m)
typedef INIT_ONCE pthread_once_t;
#define PTHREAD_ONCE_INIT INIT_ONCE_STATIC_INIT
static BOOL CALLBACK zl_once_cb(PINIT_ONCE o, PVOID f, PVOID *c) { (void)o; (void)c; ((void (*)(void))f)(); return TRUE; }
#define pthread_once(o, f) InitOnceExecuteOnce((o), zl_once_cb, (PVOID)(f), NULL)
#endif
#endif
