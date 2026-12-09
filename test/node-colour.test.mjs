// The Node outputs keep the idle video's colours: a video rendered with a real avatar shows its idle frames as the pack's
// idle video has them (no darkening, no shift of the chroma), and the JPEG frames keep them too. Needs ffmpeg and an
// avatar directory as in zen-lipsync-avatars: ZEN_NODE_AVATAR=<path to avatar.json> (e.g. zen-lipsync-avatars v1.2.2
// avatars/kikka/avatar.json).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { create, renderAudio } from '../dist/node/index.js';
import { decodeToRgbFilter, encodeFromRgbFilter, SWS_FLAGS } from '../dist/node/ffmpeg.js';

const AV = process.env.ZEN_NODE_AVATAR;
const FFMPEG = process.env.ZEN_LIPSYNC_FFMPEG ?? 'ffmpeg';
// ffmpeg's default scale (before): a frame decoded and encoded again came out about one level darker
const OLD_DECODE = 'scale=in_color_matrix=bt709:in_range=tv:out_range=full,format=rgb24';
const OLD_ENCODE = 'scale=iw:ih:out_color_matrix=bt709:out_range=tv,format=yuv420p';

function ffmpeg(args, input) {
  const r = spawnSync(FFMPEG, ['-hide_banner', '-loglevel', 'error', ...args], { input, maxBuffer: 1 << 30 });
  if (r.status !== 0) throw new Error(`ffmpeg: ${r.error?.message ?? r.stderr}`);
  return r.stdout;
}

/** Y'CbCr 4:2:0 frames of a video (frames x (W*H*3/2) bytes). */
function yuvFrames(file, count) {
  return ffmpeg(['-i', file, '-frames:v', String(count), '-f', 'rawvideo', '-pix_fmt', 'yuv420p', 'pipe:1']);
}

/** Mean absolute and mean signed difference, luma and chroma, over every frame of two equal 4:2:0 buffers. */
function diff(a, b, W, H) {
  const ny = W * H, n = (ny * 3) / 2;
  assert.equal(a.length, b.length);
  assert.ok(a.length >= n && a.length % n === 0, `whole frames (${a.length} bytes, frame ${n})`);
  const frames = a.length / n;
  let ay = 0, sy = 0, ac = 0, sc = 0;
  for (let f = 0; f < frames; f++) {
    for (let i = f * n; i < f * n + ny; i++) { const d = a[i] - b[i]; ay += Math.abs(d); sy += d; }
    for (let i = f * n + ny; i < (f + 1) * n; i++) { const d = a[i] - b[i]; ac += Math.abs(d); sc += d; }
  }
  return { frames, y: ay / (frames * ny), yBias: sy / (frames * ny), c: ac / (frames * (n - ny)), cBias: sc / (frames * (n - ny)) };
}

/** Mean absolute and mean signed difference of two rgb24 buffers. */
function rgbDiff(a, b) {
  assert.equal(a.length, b.length);
  let s = 0, t = 0;
  for (let i = 0; i < a.length; i++) { const d = a[i] - b[i]; s += Math.abs(d); t += d; }
  return { abs: s / a.length, bias: t / a.length };
}

/**
 * The idle round trip of an output (decode the idle video to rgb24, encode it again) with the given filters, against
 * the idle video's own frames: the Node path's colour error without the model.
 */
function roundTrip(idle, W, H, frames, decode, encode) {
  const rgb = ffmpeg(['-i', idle, '-frames:v', String(frames), '-vf', decode, '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1']);
  const yuv = ffmpeg(['-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', `${W}x${H}`, '-r', '25', '-i', 'pipe:0', '-vf', encode, '-f', 'rawvideo', '-pix_fmt', 'yuv420p', 'pipe:1'], rgb);
  return diff(yuv, yuvFrames(idle, frames), W, H);
}

/** The pack's idle video file, chosen as NodePack does (the .webm, else the first). */
async function idleFile(avatarJson, loop) {
  const m = JSON.parse(await readFile(path.join(path.dirname(avatarJson), loop, 'manifest.json'), 'utf8'));
  const v = m.video.find((x) => x.src.endsWith('.webm')) ?? m.video[0];
  return { m, file: path.join(path.dirname(avatarJson), loop, v.src) };
}

test('Node output: the idle frames of a rendered video match the pack\'s idle video (colour kept)', { skip: !AV && 'ZEN_NODE_AVATAR not set', timeout: 300000 }, async () => {
  const dir = await mkdtemp(path.join(tmpdir(), 'zen-colour-'));
  let a = null;
  try {
    a = await create({ avatar: AV });
    const { m, file: idle } = await idleFile(AV, a.idle);
    const [W, H] = m.frame_size;
    // 0.2 s of silence as speech after 0.4 s of idle: the output's first 10 frames are the idle video's frames 0..9
    // (the Node avatar shows idle video frame k at step k, from step 0)
    const before = 10;
    const out = path.join(dir, 'out.mp4');
    await renderAudio(a, { pcm: new Float32Array(48000 * 0.2), sampleRate: 48000 }, { out, crf: 0, idleBeforeMs: before * 40, idleAfterMs: 400 });
    // lossless H.264 (crf 0): what is left is the colour conversion of the output path
    const d = diff(yuvFrames(out, before), yuvFrames(idle, before), W, H);
    assert.equal(d.frames, before);
    // measured: 0.000 luma / 0.006 chroma with the accurate scale (kikka 1.2.2); the default scale gave 0.95 / 0.09
    assert.ok(d.y < 0.05 && Math.abs(d.yBias) < 0.05, `luma: mean abs ${d.y.toFixed(3)}, bias ${d.yBias.toFixed(3)}`);
    assert.ok(d.c < 0.05 && Math.abs(d.cBias) < 0.05, `chroma: mean abs ${d.c.toFixed(3)}, bias ${d.cBias.toFixed(3)}`);
    // the same round trip with ffmpeg's default scale does not pass (the check would catch the old filters)
    const old = roundTrip(idle, W, H, before, OLD_DECODE, OLD_ENCODE);
    assert.ok(old.y > 0.3, `the default scale should drift (luma ${old.y.toFixed(3)})`);
    const now = roundTrip(idle, W, H, before, decodeToRgbFilter(), encodeFromRgbFilter());
    assert.ok(now.y < 0.05 && now.c < 0.05, `round trip with the SDK's filters: luma ${now.y.toFixed(3)}, chroma ${now.c.toFixed(3)}`);
  } finally {
    a?.destroy();
    await rm(dir, { recursive: true, force: true });
  }
});

test('Node JPEG frames: the encoder keeps the frames\' colours (no bias beyond JPEG\'s own loss)', { skip: !AV && 'ZEN_NODE_AVATAR not set', timeout: 120000 }, async () => {
  const a = await create({ avatar: AV });
  try {
    const { m, file: idle } = await idleFile(AV, a.idle);
    const [W, H] = m.frame_size;
    const frames = 5;
    const rgb = ffmpeg(['-i', idle, '-frames:v', String(frames), '-vf', decodeToRgbFilter(), '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1']);
    // the JPEG encoder's filter (as JpegEncoder), then each JPEG decoded the way a browser does (JFIF: BT.601 full range)
    const jpeg = ffmpeg(['-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', `${W}x${H}`, '-i', 'pipe:0', '-vf', encodeFromRgbFilter({ jpeg: true }),
      '-c:v', 'mjpeg', '-q:v', '4', '-pix_fmt', 'yuvj420p', '-f', 'image2pipe', 'pipe:1'], rgb);
    const back = ffmpeg(['-f', 'mjpeg', '-i', 'pipe:0', '-vf', `scale=in_color_matrix=bt601:in_range=full:out_range=full:flags=${SWS_FLAGS},format=rgb24`,
      '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1'], jpeg);
    const d = rgbDiff(back, rgb);
    // measured: mean abs 1.05 (JPEG quality 4), bias within 0.08 per channel on kikka; a wrong matrix shifts it by levels
    assert.ok(Math.abs(d.bias) < 0.2, `bias ${d.bias.toFixed(3)}`);
    assert.ok(d.abs < 2, `mean abs ${d.abs.toFixed(3)}`);
  } finally { a.destroy(); }
});
