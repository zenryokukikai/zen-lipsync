#!/bin/sh
# Builds the native frame model for Node: native/node/build/zen_lipsync.node, for this machine's architecture
# (ZL_ARCH=x86_64|aarch64 overrides it, with CC set to a cross compiler; ZL_OS=linux|darwin likewise).
# x86-64 (linux gcc, or darwin clang): kernels in one file, picked at run time.
#   float32 (native/x86/lipf.c): AVX-512F, AVX2+FMA. Sentence model conv (native/x86/sconv.c): AVX-512F, AVX2.
#   int8 (frame.lip8): AVX-512 VNNI (native/x86/lip8.c), AVX2 and SSE4.1 (cpu/lip8w.c via shim/).
#   The idle video's colour conversion (cpu/yuv709.c): AVX-512 (F BW VL DQ), AVX2+FMA, SSE4.1.
# aarch64 (linux gcc, or darwin clang): one NEON kernel of each (NEON is baseline on aarch64): lipf.c's NEON block,
#   sconv.c and yuv709.c as plain C, cpu/lip8w.c through shim/neon/.
# NODE_INCLUDE: Node's include/node directory (default: next to the node binary on PATH).
set -e
cd "$(dirname "$0")"
NODE_INCLUDE=${NODE_INCLUDE:-$(dirname "$(dirname "$(command -v node)")")/include/node}
[ -f "$NODE_INCLUDE/node_api.h" ] || { echo "node_api.h not found in $NODE_INCLUDE (set NODE_INCLUDE)" >&2; exit 1; }
ARCH=${ZL_ARCH:-$(uname -m)}
[ "$ARCH" = arm64 ] && ARCH=aarch64
OS=${ZL_OS:-$(uname -s | tr A-Z a-z)}
mkdir -p build
F="-O3 -fPIC -ffp-contract=off -fvisibility=hidden"
if [ "$ARCH" = aarch64 ]; then
  if [ "$OS" = darwin ]; then CC=${CC:-clang}; LDSHARED="-bundle -undefined dynamic_lookup"; else CC=${CC:-gcc}; LDSHARED="-shared"; fi
  A="-march=armv8-a"
  $CC $F $A -c ../x86/lipf.c -o build/fneon.o
  $CC $F $A -DNAME=sconv_neon -c ../x86/sconv.c -o build/sneon.o
  $CC $F $A -DNAME=yuv709_neon -c ../../cpu/yuv709.c -o build/yneon.o
  $CC $F $A -Ishim/neon -Ishim -DKERNEL=lip8_neon -c portable.c -o build/kneon.o
  $CC $F $A -I"$NODE_INCLUDE" -DNAPI_VERSION=8 -c addon.c -o build/addon.o
  $CC $LDSHARED -o build/zen_lipsync.node build/addon.o build/fneon.o build/sneon.o build/yneon.o build/kneon.o -lm -lpthread
  echo "built $(pwd)/build/zen_lipsync.node ($OS aarch64)"
  exit 0
fi
if [ "$OS" = darwin ]; then CC=${CC:-clang}; LDSHARED="-bundle -undefined dynamic_lookup"; else CC=${CC:-gcc}; LDSHARED="-shared"; fi
$CC $F -march=icelake-server -DLIP8_LIB -fvisibility=default -c ../x86/lip8.c -o build/k512.o
$CC $F -mavx2 -mfma -Ishim -DKERNEL=lip8_avx2 -c portable.c -o build/k2.o
$CC $F -msse4.1 -Ishim -DKERNEL=lip8_sse41 -c portable.c -o build/k1.o
# AVX-512 float32: the Skylake-SP set by name (F CD BW DQ VL + FMA, the CPU check in addon.c is the same list), scheduled for it
$CC $F -mavx512f -mavx512cd -mavx512bw -mavx512dq -mavx512vl -mfma -mtune=skylake-avx512 -mprefer-vector-width=512 -c ../x86/lipf.c -o build/f512.o
$CC $F -mavx2 -mfma -c ../x86/lipf.c -o build/f2.o
$CC $F -mavx512f -DNAME=sconv_avx512 -c ../x86/sconv.c -o build/s512.o
$CC $F -mavx2 -mfma -DNAME=sconv_avx2 -c ../x86/sconv.c -o build/s2.o
$CC $F -mavx512f -mavx512bw -mavx512vl -mavx512dq -mprefer-vector-width=512 -DNAME=yuv709_avx512 -c ../../cpu/yuv709.c -o build/y512.o
$CC $F -mavx2 -mfma -DNAME=yuv709_avx2 -c ../../cpu/yuv709.c -o build/y2.o
$CC $F -msse4.1 -DNAME=yuv709_sse41 -c ../../cpu/yuv709.c -o build/y1.o
$CC $F -I"$NODE_INCLUDE" -DNAPI_VERSION=8 -c addon.c -o build/addon.o
$CC $LDSHARED -o build/zen_lipsync.node build/addon.o build/k512.o build/k2.o build/k1.o build/f512.o build/f2.o build/s512.o build/s2.o build/y512.o build/y2.o build/y1.o -lm -lpthread
echo "built $(pwd)/build/zen_lipsync.node ($OS x86-64)"
