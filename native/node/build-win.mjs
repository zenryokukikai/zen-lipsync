// Builds the native frame model for Node on Windows x64 with clang-cl: native/node/build/zen_lipsync.node.
// The same kernels and flags as build.sh's x86-64 branch (the float32 sums are fused multiply-adds in the same order,
// -ffp-contract=off elsewhere), compiled by clang in MSVC mode; native/node/port.h maps the POSIX / GCC parts.
// Needs clang-cl and the MSVC libraries on PATH / LIB (a "Developer" environment, e.g. vcvars64), and Node's headers
// and node.lib: NODE_INCLUDE (include/node) and NODE_LIB (node.lib), else they are downloaded for this Node version
// from nodejs.org into build/node-<version>/ and checked against that release's SHASUMS256.txt (cached files too).
// The addon imports N-API from node.exe through a delay-load hook (win_delay_load_hook.c, as node-gyp builds addons),
// so it also loads in a renamed host (a single executable application, Electron).
// usage: node native/node/build-win.mjs
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

if (process.platform !== 'win32' || process.arch !== 'x64') throw new Error(`build-win.mjs builds win32-x64 only (this is ${process.platform}-${process.arch}); elsewhere use native/node/build.sh`);
const here = dirname(fileURLToPath(import.meta.url));
const build = join(here, 'build');
mkdirSync(build, { recursive: true });
const CC = process.env.CC || 'clang-cl';
const version = process.version;
const dist = `https://nodejs.org/dist/${version}`;

async function get(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return Buffer.from(await r.arrayBuffer());
}
let shasums = null;
/** The sha256 the release lists for name (a path under dist/<version>/), from SHASUMS256.txt. */
async function listedSha(name) {
  shasums ??= (await get(`${dist}/SHASUMS256.txt`)).toString('utf8');
  const line = shasums.split('\n').find((l) => l.trim().split(/\s+/)[1] === name);
  if (!line) throw new Error(`${name} is not in ${dist}/SHASUMS256.txt`);
  return line.trim().split(/\s+/)[0].toLowerCase();
}
/** file holds dist/<name>, verified against SHASUMS256.txt: downloaded when missing, checked again when cached. */
async function verified(name, file) {
  const want = await listedSha(name);
  if (!existsSync(file)) writeFileSync(file, await get(`${dist}/${name}`));
  const got = createHash('sha256').update(readFileSync(file)).digest('hex');
  if (got !== want) throw new Error(`${file}: sha256 ${got} is not the ${want} that ${dist}/SHASUMS256.txt lists for ${name} (delete it to download it again)`);
}

let include = process.env.NODE_INCLUDE, lib = process.env.NODE_LIB;
if (!include || !lib) {
  const dir = join(build, `node-${version}`);
  mkdirSync(dir, { recursive: true });
  if (!include) {
    const tgz = `node-${version}-headers.tar.gz`;
    await verified(tgz, join(dir, tgz));
    include = join(dir, `node-${version}`, 'include', 'node');
    // relative names: GNU tar (Git Bash) reads "D:\\..." as a remote host
    execFileSync('tar', ['-xzf', tgz], { cwd: dir, stdio: 'inherit' });
  }
  if (!lib) {
    lib = join(dir, 'node.lib');
    await verified('win-x64/node.lib', lib);
  }
}
if (!existsSync(join(include, 'node_api.h'))) throw new Error(`node_api.h not found in ${include} (set NODE_INCLUDE)`);

// clang flags through clang-cl: /clang: passes a clang driver flag as is
const C = (...f) => f.map((x) => `/clang:${x}`);
// _CRT_SECURE_NO_WARNINGS: getenv (the CRT's deprecation)
const F = ['/nologo', '/c', '/O2', '/MD', '/D_CRT_SECURE_NO_WARNINGS', ...C('-ffp-contract=off')];
const objs = [];
function cc(src, out, ...flags) {
  const o = join(build, out);
  execFileSync(CC, [...F, ...flags, `/Fo${o}`, join(here, src)], { stdio: 'inherit' });
  objs.push(o);
}
cc('../x86/lip8.c', 'k512.obj', ...C('-march=icelake-server'), '/DLIP8_LIB');
cc('portable.c', 'k2.obj', ...C('-mavx2', '-mfma'), `/I${join(here, 'shim')}`, '/DKERNEL=lip8_avx2');
cc('portable.c', 'k1.obj', ...C('-msse4.1'), `/I${join(here, 'shim')}`, '/DKERNEL=lip8_sse41');
cc('../x86/lipf.c', 'f512.obj', ...C('-mavx512f', '-mavx512cd', '-mavx512bw', '-mavx512dq', '-mavx512vl', '-mfma', '-mtune=skylake-avx512', '-mprefer-vector-width=512'));
cc('../x86/lipf.c', 'f2.obj', ...C('-mavx2', '-mfma'));
cc('../x86/sconv.c', 's512.obj', ...C('-mavx512f'), '/DNAME=sconv_avx512');
cc('../x86/sconv.c', 's2.obj', ...C('-mavx2', '-mfma'), '/DNAME=sconv_avx2');
cc('../../cpu/yuv709.c', 'y512.obj', ...C('-mavx512f', '-mavx512bw', '-mavx512vl', '-mavx512dq', '-mprefer-vector-width=512'), '/DNAME=yuv709_avx512');
cc('../../cpu/yuv709.c', 'y2.obj', ...C('-mavx2', '-mfma'), '/DNAME=yuv709_avx2');
cc('../../cpu/yuv709.c', 'y1.obj', ...C('-msse4.1'), '/DNAME=yuv709_sse41');
cc('addon.c', 'addon.obj', `/I${include}`, '/DNAPI_VERSION=8');
cc('win_delay_load_hook.c', 'hook.obj');
const out = join(build, 'zen_lipsync.node');
// node.lib imports N-API from node.exe; delay-loaded, the hook binds those imports to the process that loads the addon
execFileSync(CC, ['/nologo', '/LD', ...objs, lib, `/Fe${out}`, '/link', '/DELAYLOAD:node.exe', 'delayimp.lib'], { stdio: 'inherit' });
console.log(`built ${out} (win32 x86-64)`);
