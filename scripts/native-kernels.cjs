// The kernels the native addon picks on this machine (CI log): node scripts/native-kernels.cjs [addon path]
const a = require(require('path').resolve(process.argv[2] || 'native/node/build/zen_lipsync.node'));
console.log(JSON.stringify({ host: process.execPath, int8: a.supported(), f32: a.createF32(new Float32Array(a.blobSizeF32())).kernel, sconv: a.sconvKernel(), yuv709: a.yuv709Kernel() }));
