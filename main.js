// Cutaway Beach — WebGPU host: simulation scheduling, ray tracer dispatch, interaction.
(async function () {
'use strict';
// 12 m x 40 m diorama at 2.5 cm cells: deep water -> plunging shelf -> swash zone -> dry berm to play on
// sandbox (?sandbox): a flat bed of dry sand, no rocks, no sea, for testing the sand tools
const SANDBOX = new URLSearchParams(location.search).has('sandbox');
// ?inspect: draw only the kelp on white, simply lit, without TAA (judge assets with nothing in the way)
let INSPECT = new URLSearchParams(location.search).has('inspect');
// ?cleanroom: one kelp plant on its own, in still water with an even, known swell surge, drawn on white
// with nothing added (see cleanRoom())
const CLEAN = { on: false, f0: 0, f1: 0, surge: 0.25, plant: -1, black: new URLSearchParams(location.search).has('black') };
// numeric URL parameters (?bedspeed=40 ...): tunables that go to the shaders as uniforms
// sea floor debris: how many loose pieces stand up off the bed at a setting (the rest are decals)
const DRIFT_MAX = 400;
const debrisPieces = (sv) => { const t = [0, 40, 100, 220, DRIFT_MAX]; const i = Math.min(3, Math.floor(sv)); return Math.round(t[i] + (t[i + 1] - t[i]) * Math.min(1, sv - i)); };
const DBG = Object.fromEntries([...new URLSearchParams(location.search)].map(([k, v]) => [k, +v]));
// trip counts of the tracer's marches, passed in as uniforms (RU.lim): a knob for experiments (__beach.lim);
// measured the same compile and frame time as literal bounds
const LIM = { marchAir: 400, underwater: 160, softShadow: 32, marchRocks: 48, marineSnow: 28, ropeShadow: 24, shellCells: 14, shellSamples: 20 };
// phones and tablets (a touch pointer): cheaper march caps, lower resolution, frame-time-driven scaling (see frameBody)
const MOBILE = matchMedia('(pointer: coarse)').matches;
if (MOBILE) Object.assign(LIM, { marchAir: 260, underwater: 104, softShadow: 18, marchRocks: 32, marineSnow: 14, ropeShadow: 12, shellSamples: 12 });
const C = { NX: 480, NZ: 1600, W: 12, L: 40, RR: 96, RK: 4, PM: 2, MAXR: 12, NPART: 524288,
  // kelp forest: frond slots, chain nodes per frond, blade slots; voxel grid (0.2 m) and its capacity
  KNF: 320, KMAXN: 32, KNB: 8192, KGX: 65, KGY: 17, KGZ: 65, KG_CAP: 256 };
const KD_N = C.KGX * C.KGY * C.KGZ * 8;   // the far level of detail's 0.1 m cells (kelpDens)
const KG_COUNTS = C.KGX * C.KGY * C.KGZ + Math.ceil(C.KGX / 4) * Math.ceil(C.KGY / 4) * Math.ceil(C.KGZ / 4) + KD_N * 3;   // kelp grid voxel counters, block flags, area, age and stipe area sums
const DT = 1 / 900;          // fixed shallow-water substep (small enough for fast breaking bores)
const MAX_STEPS = 30;   // (33 ms of sim per frame: keeps real time at a steady 30 fps)
const $ = (id) => document.getElementById(id);

let deviceLost = false;   // set once the device is gone: frame() stops, and what fails after that is a consequence, so it only goes to the console
function fail(msg) {
  console.error(msg);
  if (deviceLost) return;
  const e = $('err');
  e.textContent = msg;
  e.style.display = 'block';
  e.onclick = () => { e.style.display = 'none'; };
}
// anything nothing else caught. (e.error is null for the browser's own notes, such as ResizeObserver's loop warning.)
window.addEventListener('error', (e) => { if (e.error) fail('Error: ' + (e.error.message || e.error)); });
window.addEventListener('unhandledrejection', (e) => fail('Unhandled failure: ' + (e.reason?.message || e.reason)));

if (!navigator.gpu) return fail('WebGPU is not available in this browser. Use a current Chrome or Edge.');
const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
if (!adapter) return fail('No WebGPU adapter found.');
if (!adapter.features.has('float32-filterable')) return fail('This GPU/browser lacks the float32-filterable feature.');
const lim = adapter.limits;
const hasTS = adapter.features.has('timestamp-query');
const device = await adapter.requestDevice({
  requiredFeatures: ['float32-filterable', ...(hasTS ? ['timestamp-query'] : [])],
  requiredLimits: {
    maxStorageBuffersPerShaderStage: Math.min(10, lim.maxStorageBuffersPerShaderStage),
    maxStorageBufferBindingSize: lim.maxStorageBufferBindingSize,
    maxBufferSize: lim.maxBufferSize,
    // the scene kernels bind 5 storage textures and 16 sampled ones (two-pass scene)
    maxStorageTexturesPerShaderStage: Math.min(8, lim.maxStorageTexturesPerShaderStage),
    maxSampledTexturesPerShaderStage: Math.min(32, lim.maxSampledTexturesPerShaderStage),
  },
});
device.addEventListener('uncapturederror', (e) => fail('GPU error: ' + e.error.message));
device.lost.then((info) => {
  // only the plain page comes back as it was: a test page (?bench, ?cleanroom, ?sandbox, any query) must start from its own setup, or its evidence is wrong
  const plain = !location.search;
  fail('GPU device lost: ' + info.message + ' Nothing more can be drawn on this device. ' + 'Reload starts the page again.');
  deviceLost = true;
  let saved = null;
  try { if (plain) saved = JSON.stringify({ params, cam }); } catch {}   // (params and cam don't exist yet if the loss came during start-up)
  const reload = document.createElement('button');
  reload.textContent = 'Reload';
  // saved only by this click, so going anywhere else in this tab can't pick it up
  reload.onclick = () => location.reload();
  const box = $('err');
  box.onclick = null;   // the box stays: Reload is the only way on
  box.append(document.createElement('br'), reload);
});


// ------------------------------------------------------------------ pipelines
// Baked animal models: none in this release, so every creature keeps its procedural shape and skin
const MODELS = [];
const MODEL_N = 12;   // atlas slots (128^3 rgba8 each)
C.MODELS = MODELS; C.MODEL_N = MODEL_N;
const SH = makeShaders(C);
async function moduleFor(name) {
  const module = device.createShaderModule({ code: SH[name], label: name });
  const ci = await module.getCompilationInfo();
  const errs = ci.messages.filter((m) => m.type === 'error');
  if (errs.length) throw new Error(`Shader "${name}":\n` + errs.map((m) => `  line ${m.lineNum}:${m.linePos} ${m.message}`).join('\n'));
  return module;
}
const compileMs = {};
// The scene kernel's bindings as an explicit layout (a layout made by 'auto' belongs to its one pipeline), so
// the inspection kernel, built from the same library, can draw with the scene kernel's bind group.
const traceBGL = (() => {
  const vis = GPUShaderStage.COMPUTE;
  const u = (b) => ({ binding: b, visibility: vis, buffer: { type: 'uniform' } });
  const sb = (b) => ({ binding: b, visibility: vis, buffer: { type: 'read-only-storage' } });
  const tex = (b, viewDimension) => ({ binding: b, visibility: vis, texture: { sampleType: 'float', viewDimension } });
  const smp = (b) => ({ binding: b, visibility: vis, sampler: { type: 'filtering' } });
  const st = (b, format) => ({ binding: b, visibility: vis, storageTexture: { access: 'write-only', format, viewDimension: '2d' } });
  return device.createBindGroupLayout({ label: 'trace', entries: [
    u(0), tex(1, '2d'), tex(2, '2d'), tex(3, '2d'), tex(4, '2d'), tex(5, '3d'), smp(6), sb(7), st(8, 'rgba16float'), st(9, 'r32float'),
    tex(10, '2d'), sb(11), tex(12, '3d'), tex(13, '2d'), tex(14, '2d-array'), smp(15), sb(16), tex(17, '3d'), sb(18), tex(19, '3d'),
    tex(20, '3d'), sb(21), tex(22, '2d'),
    st(23, 'rgba16float'), st(24, 'rgba32float'), st(25, 'rgba32float'), tex(26, '2d'), tex(27, '2d'), tex(28, '2d'),
    st(29, 'rgba16float'), tex(30, '2d'), tex(31, '3d'), tex(32, '2d'), tex(33, '3d'), sb(34), tex(35, '3d'), tex(36, '2d-array')] });
})();
const traceLayout = device.createPipelineLayout({ label: 'trace', bindGroupLayouts: [traceBGL] });
async function comp(name) {
  const t0 = performance.now();
  const module = await moduleFor(name);
  const layout = name === 'trace' || name === 'uwTrace' || name === 'inspect' ? traceLayout : 'auto';
  const p = await device.createComputePipelineAsync({ label: name, layout, compute: { module, entryPoint: 'main' } });
  compileMs[name] = Math.round(performance.now() - t0);
  return p;
}
const format = navigator.gpu.getPreferredCanvasFormat();
let P;
// the clean rooms' kernel (shaders: inspect) is compiled the first time one is opened; it shares the scene
// kernel's bind group layout, so it draws with the same bind group
let inspectPending = null;
function ensureInspect() {
  if (P.inspect || inspectPending) return inspectPending;
  inspectPending = (async () => {
    P.inspect = await comp('inspect');
  })().catch((e) => fail(String(e.message || e)));
  return inspectPending;
}
try {
  const names = ['sandInit', 'rockBake', 'rockResolve', 'bed', 'simInit', 'inject', 'advect', 'height', 'velocity',
    'cellVel', 'foam', 'pack', 'dilateX', 'dilateZ', 'brkScan', 'brkSmooth', 'audioStats', 'carve', 'erode', 'sandApply', 'taa', 'probeWater', 'propBake', 'photons', 'causticResolve', 'rippleRows', 'rippleCols', 'particlesUpdate', 'kelpUpdate', 'kelpSplat', 'kelpResolve', 'ropeImprint', 'bedFlow', 'bedRipple', 'kelpSim', 'kelpBuild', 'kelpShadow', 'rockFilmGeo', 'rockFilm', 'skyMip', 'kelpDens', 'bloomDown', 'bloomBlurH', 'bloomBlurV', 'grainUpdate', 'grainApply', 'trace', 'uwTrace', 'skyMapBake', 'atmTrans', 'atmMS', 'atmView', 'atmSix', 'cloudTileBake'];
  const blend = { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' };
  // hdr alpha for the TAA: 1 is the checkerboard's stale-water flag, below 0.95 a fresh pixel's raster coverage.
  // max keeps a flag at 1 and records the coverage on a fresh pixel (all raster alphas stay below 0.95)
  const hdrAlpha = { srcFactor: 'one', dstFactor: 'one', operation: 'max' };
  // render pipelines: module + pipeline, timed like the compute ones
  const rend = async (name, desc) => {
    const t0 = performance.now();
    const module = await moduleFor(name);
    const p = await device.createRenderPipelineAsync({ layout: 'auto', vertex: { module, entryPoint: 'vs' }, fragment: { module, entryPoint: 'fs', targets: [desc.target] }, ...(desc.extra || {}) });
    compileMs[name] = Math.round(performance.now() - t0);
    return p;
  };
  // everything compiles at once on the GPU process's worker threads; startup is the longest single one (trace)
  const [pipes, present, particlesDraw, grainsDraw, birdsDraw, skyDraw, fogDraw] = await Promise.all([
    Promise.all(names.map(comp)),
    rend('present', { target: { format } }),
    rend('particlesDraw', { target: { format: 'rgba16float', blend: { color: blend, alpha: hdrAlpha } } }),
    rend('grainsDraw', { target: { format: 'rgba16float', blend: { color: blend, alpha: hdrAlpha } } }),
    rend('birdsDraw', { target: { format: 'rgba16float' }, extra: { primitive: { cullMode: 'none' } } }),
    // (what is behind it times its transmission, plus its light; the alpha flags for the TAA are left alone)
    // (the sky replaces the colour of the pixels it draws and leaves the TAA's alpha flags alone)
    rend('skyDraw', { target: { format: 'rgba16float', blend: { color: { srcFactor: 'one', dstFactor: 'zero', operation: 'add' }, alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' } } } }),
    rend('fogDraw', { target: { format: 'rgba16float', blend: { color: { srcFactor: 'one', dstFactor: 'src-alpha', operation: 'add' }, alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' } } } }),
  ]);
  P = Object.fromEntries(names.map((n, i) => [n, pipes[i]]));
  Object.assign(P, { present, particlesDraw, grainsDraw, birdsDraw, fogDraw, skyDraw });
} catch (e) {
  return fail(String(e.message || e));
}

// ------------------------------------------------------------------ resources
const N = C.NX * C.NZ;
const SU = GPUBufferUsage;
const buf = (size, usage = SU.STORAGE | SU.COPY_SRC | SU.COPY_DST) => device.createBuffer({ size, usage });
const B = {
  h: buf(N * 4), hTmp: buf(N * 4), b: buf(N * 4), sand: buf(N * 4),
  u: buf((C.NX + 1) * C.NZ * 4), uTmp: buf((C.NX + 1) * C.NZ * 4),
  w: buf(C.NX * (C.NZ + 1) * 4), wTmp: buf(C.NX * (C.NZ + 1) * 4),
  foamA: buf(N * 4), foamB: buf(N * 4), wet: buf(N * 4),
  uvA: buf(N * 16), uvB: buf(N * 16), velC: buf(N * 8),
  acc: buf(4 * N * 4),
  landing: buf(N * 4),
  pk: buf(N * 16), dil: buf(N * 4),
  brkState: buf(C.NX * 4 * 16), brkOut: buf(C.NX * 4 * 16),
  aStats: buf(32 * 4),
  sandB: buf(N * 4), rockTop: buf(N * 4), rockNear: buf(N * 4), stamp: buf(N * 4), emAvg: buf(N * 4),
  props: buf(16 * 64), pq: buf(256 * 16), pqOut: buf(256 * 32), birds: buf(16 * 32), bodies: buf(16 * 12 * 4),
  sedA: buf((C.NX / 2) * (C.NZ / 2) * 4), sedB: buf((C.NX / 2) * (C.NZ / 2) * 4),   // dark fines on the bed (bedRipple), ping-pong
  parts: buf(C.NPART * 48),
  rockIn: buf(C.MAXR * 32), rockOut: buf(C.MAXR * 32),
  // seaweed: 1024 clumps (ping-pong), and the half-cell height / dryness grids they splat into
  kelpA: buf(1024 * 32), kelpB: buf(1024 * 32), kh: buf(N * 16), kd: buf(N * 16),
  // interactive kelp fronds (rope.js): 4 x (bound + 40 curve points + 40 rest heights)
  rope: buf(4 * 81 * 16), pressRef: buf(N * 4),
  // kelp forest: fronds (3 vec4), nodes (2 vec4 each), blade growth (2 vec4) and pose (5 vec4); voxel grid
  kfd: buf((C.KNF * 3 + C.KNF * C.KMAXN * 3 + C.KNB * 7 + 3) * 16),
  ksCov: buf(330 * 300 * 48 * 4),   // kelp shadow: blade coverage per light-space column and layer
  kfg: buf(KG_COUNTS * 4 + C.KGX * C.KGY * C.KGZ * C.KG_CAP * 4),
  // poured sand: 32768 falling grain clumps (2 vec4 each) and a per-cell deposit accumulator
  grains: buf(32768 * 32), grainDep: buf(N * 4),
  // wind ripples (FFT): initial spectra of the two tiles and the row-transformed intermediate
  rippleH0: buf(2 * 256 * 256 * 16), rippleF: buf(2 * 256 * 256 * 8),
  // near-bed flow: running moments, 3 vec4 per half-resolution cell
  bedMom: buf((C.NX / 2) * (C.NZ / 2) * 48),
  ripState: buf((C.NX / 2) * (C.NZ / 2) * 16),
  drift: buf((C.NX / 2) * (C.NZ / 2) * 8),   // sea floor debris: surge drift of loose things, per bed cell
};
// Initial wind-ripple spectra (Tessendorf): complex Gaussian amplitudes with variance Psi(k) dk^2, Psi =
// B k^-4 D(theta) between 1 m and 3 cm (saturation range; mean-square slope B ln(kmax/kmin) ~0.017, in
// the Cox-Munk range for light wind), D = cos^8(theta/2) about the wind (normalised), half the variance in
// each tile; the second tile's wind is turned -33 deg because the tile itself is sampled turned +33 deg.
{
  const N = 256, out = new Float32Array(2 * N * N * 4), rnd = (() => { let a = 4242; return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; })();
  const gauss = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(6.2832 * rnd());
  const Bsat = 0.005 / 2, klo = 2 * Math.PI / 1.0, khi = 2 * Math.PI / 0.03, dnorm = 1 / (2 * Math.PI * 105 / 384);
  for (let tile = 0; tile < 2; tile++) {
    const L = tile ? 3.2361 : 2.0, thw = tile ? -0.576 : 0, dk = 2 * Math.PI / L;
    const h = new Float32Array(N * N * 2);
    for (let m = 0; m < N; m++) for (let n = 0; n < N; n++) {
      const kx = dk * (n - 128), kz = dk * (m - 128), k = Math.hypot(kx, kz);
      if (k < 1e-6) continue;
      const D = dnorm * Math.pow(Math.cos((Math.atan2(kz, kx) - thw) / 2), 8);
      const psi = Bsat * Math.pow(k, -4) * D * Math.exp(-((klo / k) ** 2)) * Math.exp(-((k / khi) ** 2));
      const amp = Math.sqrt(psi * dk * dk / 2);
      h[(m * N + n) * 2] = gauss() * amp; h[(m * N + n) * 2 + 1] = gauss() * amp;
    }
    for (let m = 0; m < N; m++) for (let n = 0; n < N; n++) {
      const o = (tile * N * N + m * N + n) * 4, mm = (N - m) % N, nn = (N - n) % N;
      out[o] = h[(m * N + n) * 2]; out[o + 1] = h[(m * N + n) * 2 + 1];
      out[o + 2] = h[(mm * N + nn) * 2]; out[o + 3] = -h[(mm * N + nn) * 2 + 1];   // conj(h0(-k))
    }
  }
  device.queue.writeBuffer(B.rippleH0, 0, out);
}
device.queue.writeBuffer(B.pressRef, 0, new Float32Array(N).fill(1e9));   // no press memory yet
const ubuf = (size) => device.createBuffer({ size, usage: SU.UNIFORM | SU.COPY_DST });
const simU = Array.from({ length: MAX_STEPS }, () => ubuf(224));
const frameU = ubuf(224);
const RUbuf = ubuf(432);
const TAAbuf = ubuf(144);
const bakeU = ubuf(16);
const PUbuf = ubuf(48);

const TU = GPUTextureUsage;
const tex2 = (w, h, fmt) => device.createTexture({ size: [w, h], format: fmt, usage: TU.STORAGE_BINDING | TU.TEXTURE_BINDING });
// stand-ins for the two-pass scene's bindings a kernel does not use (a texture may not be bound for writing
// and for reading in the same bind group)
const d16 = [0, 1, 2].map(() => tex2(8, 8, 'rgba16float').createView()), d32 = [0, 1, 2, 3].map(() => tex2(8, 8, 'rgba32float').createView());
// the sky map (skyBake): 512 x 256 lat-long of the sky and clouds, once per frame
// the sky map with a mip chain (skyMip): rough surfaces reflect a blurred sky
const skyLUT = device.createTexture({ size: [512, 256], format: 'rgba16float', mipLevelCount: 6, usage: TU.STORAGE_BINDING | TU.TEXTURE_BINDING | TU.COPY_SRC });
const skyLUTv = skyLUT.createView();
const skyMipV = [0, 1, 2, 3, 4, 5].map((i) => skyLUT.createView({ baseMipLevel: i, mipLevelCount: 1 }));
const T = {
  sand: tex2(C.NX, C.NZ, 'r32float'),
  render: tex2(C.NX, C.NZ, 'rgba32float'),
  flow: tex2(C.NX, C.NZ, 'rgba32float'),
  vel: tex2(C.NX, C.NZ, 'rgba32float'),
  caustic: device.createTexture({ size: [C.NX * 2, C.NZ * 2], format: 'r32float', usage: TU.STORAGE_BINDING | TU.TEXTURE_BINDING | TU.COPY_SRC }),
  // last frame's caustic map, the history causticResolve blends with
  causticPrev: device.createTexture({ size: [C.NX * 2, C.NZ * 2], format: 'r32float', usage: TU.TEXTURE_BINDING | TU.COPY_DST }),
  brk: tex2(C.NX, 4, 'rgba32float'),
  kelp: tex2(C.NX * 2, C.NZ * 2, 'rgba16float'),
  // near-bed flow (sea floor), half resolution: velocity & Shields, mobility & skewness & direction, height & grain
  bedA: device.createTexture({ size: [C.NX / 2, C.NZ / 2], format: 'rgba32float', usage: TU.STORAGE_BINDING | TU.TEXTURE_BINDING | TU.COPY_SRC }),
  bedB: device.createTexture({ size: [C.NX / 2, C.NZ / 2], format: 'rgba32float', usage: TU.STORAGE_BINDING | TU.TEXTURE_BINDING | TU.COPY_SRC }),
  bedC: device.createTexture({ size: [C.NX / 2, C.NZ / 2], format: 'rgba32float', usage: TU.STORAGE_BINDING | TU.TEXTURE_BINDING | TU.COPY_SRC }),
  // wave ripples: height, crest normal, migration (half resolution)
  ripTex: device.createTexture({ size: [C.NX / 2, C.NZ / 2], format: 'rgba32float', usage: TU.STORAGE_BINDING | TU.TEXTURE_BINDING | TU.COPY_SRC }),
  drift: tex2(C.NX / 2, C.NZ / 2, 'rgba32float'),   // sea floor debris: where loose things on the bed are, relative to rest; z: dark fines
  // wind-ripple slopes for the caustics: two FFT tiles (2.00 m and 3.236 m)
  ripA: tex2(256, 256, 'rg32float'), ripB: tex2(256, 256, 'rg32float'),
  atlas: device.createTexture({ size: [C.RR, C.RR, C.RR * C.RK], dimension: '3d', format: 'r32float', usage: TU.STORAGE_BINDING | TU.TEXTURE_BINDING }),
  propAtlas: device.createTexture({ size: [128, 128, 128 * 16], dimension: '3d', format: 'r32float', usage: TU.STORAGE_BINDING | TU.TEXTURE_BINDING | TU.COPY_DST }),
  // kelp shadow volume: sunlight left under the kelp forest (light-space columns x layers x columns)
  kelpSh: device.createTexture({ size: [330, 48, 300], dimension: '3d', format: 'rgba8unorm', usage: TU.STORAGE_BINDING | TU.TEXTURE_BINDING | TU.COPY_SRC }),
  // kelp forest as a medium for the far level of detail: extinction and mean age per 0.2 m voxel (kelpDens)
  kelpDn: device.createTexture({ size: [C.KGX * 2, C.KGY * 2, C.KGZ * 2], dimension: '3d', format: 'rgba16float', usage: TU.STORAGE_BINDING | TU.TEXTURE_BINDING }),
  // runoff film on the rocks (rockFilmGeo / rockFilm): per rock a 256x128 lat-long map round its centre
  geoA: device.createTexture({ size: [256, 128, C.MAXR], format: 'rgba32float', usage: TU.STORAGE_BINDING | TU.TEXTURE_BINDING }),
  geoB: device.createTexture({ size: [256, 128, C.MAXR], format: 'rgba16float', usage: TU.STORAGE_BINDING | TU.TEXTURE_BINDING }),
  filmA: device.createTexture({ size: [256, 128, C.MAXR], format: 'rgba16float', usage: TU.TEXTURE_BINDING | TU.COPY_DST }),
  filmB: device.createTexture({ size: [256, 128, C.MAXR], format: 'rgba16float', usage: TU.STORAGE_BINDING | TU.COPY_SRC }),
};
const V = Object.fromEntries(Object.entries(T).map(([k, t]) => [k, t.createView()]));
const linSamp = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', addressModeW: 'clamp-to-edge' });
// Photoscanned sand detail (Poly Haven, CC0): dry trampled sand and damp sand, colour + normal, one
// array layer each, full mip chains. The shader hex-tiles them so no repeat shows.
// Start-up assets: a missing or cut-off file stops the start with its name on screen (the catch at the end of this file), not a page stuck on "Compiling shaders".
async function fetchOk(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r;
}
async function fetchBytes(url, size) {
  const a = await (await fetchOk(url)).arrayBuffer();
  if (a.byteLength !== size) throw new Error(`${url}: ${a.byteLength} bytes, expected ${size}`);
  return a;
}
const SAND_MAPS = ['sand_01_diff_2k', 'sand_01_nor_gl_2k', 'damp_sand_diff_2k', 'damp_sand_nor_gl_2k'];
const SD = 2048, SD_MIPS = 12;
const sandDetail = device.createTexture({ size: [SD, SD, SAND_MAPS.length], format: 'rgba8unorm', mipLevelCount: SD_MIPS,
  usage: TU.TEXTURE_BINDING | TU.COPY_DST | TU.RENDER_ATTACHMENT });
await Promise.all(SAND_MAPS.map(async (name, layer) => {
  const blob = await (await fetchOk(`textures/${name}.jpg`)).blob();
  for (let m = 0; m < SD_MIPS; m++) {
    const s = Math.max(1, SD >> m);
    const bmp = await createImageBitmap(blob, { resizeWidth: s, resizeHeight: s, resizeQuality: 'high', colorSpaceConversion: 'none' });
    device.queue.copyExternalImageToTexture({ source: bmp }, { texture: sandDetail, mipLevel: m, origin: [0, 0, layer] }, [s, s]);
    bmp.close();
  }
}));
const sandDetailV = sandDetail.createView({ dimension: '2d-array' });
// No baked model grids in this release: the duck's distance comes from its analytic shape (propBake), its
// colour grid is one vinyl yellow (bill and eyes are painted in the shader), and the shark's stays empty (no shark spawns)
const DUCK_N = 128;
const duckCol = device.createTexture({ size: [DUCK_N, DUCK_N, DUCK_N], dimension: '3d', format: 'rgba8unorm', usage: TU.TEXTURE_BINDING | TU.COPY_DST });
{ const c = new Uint8Array(DUCK_N ** 3 * 4); for (let i = 0; i < c.length; i += 4) { c[i] = 245; c[i + 1] = 190; c[i + 2] = 20; c[i + 3] = 40; }
  device.queue.writeTexture({ texture: duckCol }, c, { bytesPerRow: DUCK_N * 4, rowsPerImage: DUCK_N }, [DUCK_N, DUCK_N, DUCK_N]); }
const duckColV = duckCol.createView();
const sharkCol = device.createTexture({ size: [DUCK_N, DUCK_N, DUCK_N], dimension: '3d', format: 'rgba8unorm', usage: TU.TEXTURE_BINDING | TU.COPY_DST });
const sharkColV = sharkCol.createView();
// the model table's grids: distance per model (copy sources for the prop atlas), colours stacked in one atlas
const modelSdf = [];
const modelColAtlas = device.createTexture({ size: [DUCK_N, DUCK_N, DUCK_N * MODEL_N], dimension: '3d', format: 'rgba8unorm', usage: TU.TEXTURE_BINDING | TU.COPY_DST });
const modelSkinAtlas = device.createTexture({ size: [DUCK_N, DUCK_N, DUCK_N * MODEL_N], dimension: '3d', format: 'rgba8unorm', usage: TU.TEXTURE_BINDING | TU.COPY_DST });   // bone a, bone b, weight a, weight b
await Promise.all(MODELS.map(async (m, i) => {
  try {
    const [sdf, col] = await Promise.all(['sdf', 'col'].map(async (k) => { const r = await Promise.reject(new Error('no model files in this release')); if (!r.ok) throw new Error('HTTP ' + r.status); return r.arrayBuffer(); }));
    if (sdf.byteLength !== DUCK_N ** 3 * 4 || col.byteLength !== DUCK_N ** 3 * 4) throw new Error('wrong size');
    const t = device.createTexture({ size: [DUCK_N, DUCK_N, DUCK_N], dimension: '3d', format: 'r32float', usage: TU.TEXTURE_BINDING | TU.COPY_SRC | TU.COPY_DST });
    device.queue.writeTexture({ texture: t }, sdf, { bytesPerRow: DUCK_N * 4, rowsPerImage: DUCK_N }, [DUCK_N, DUCK_N, DUCK_N]);
    device.queue.writeTexture({ texture: modelColAtlas, origin: [0, 0, i * DUCK_N] }, col, { bytesPerRow: DUCK_N * 4, rowsPerImage: DUCK_N }, [DUCK_N, DUCK_N, DUCK_N]);
    modelSdf[i] = t; m.loaded = true;
  } catch (e) { modelSdf[i] = null; m.loaded = false; console.warn(`model ${m.dir} not loaded (${e.message}): type ${m.type} stays procedural`); }
}));
const modelColV = modelColAtlas.createView();
const modelSkinV = modelSkinAtlas.createView();
// rig tables (tools/rig_mesh.py): one storage buffer, a header of 8 floats per model slot
// [tabOff, K, F, nLimbs, x0, x1, limbOff, 0], the spine table F x K x (lat, vert) at tabOff, then per limb
// 12 floats [root xyz, reach, tip xyz, 0, axis xyz, 0] followed by F hinge angles. The 'swim' clip plays
// (the first clip when there is none by that name).
const rigData = new Float32Array(65536);
let rigTop = MODEL_N * 8;
await Promise.all(MODELS.map(async (m, i) => {
  if (!m.loaded) return;
  try {
    const r = await Promise.reject(new Error('no model files in this release'));
    if (!r.ok) return;
    const rig = await r.json();
    const clip = rig.clips.swim || rig.clips[Object.keys(rig.clips)[0]];
    if (!clip) return;
    const K = rig.stations.length, F = rig.frames, nl = rig.limbs.length;
    if (rig.skin && clip.mats) {
      // skinned: the skin grid into its atlas slot, the matrices (F x joints x 12) into the buffer
      const sk = await Promise.reject(new Error('no model files in this release'));
      if (!sk.ok) throw new Error('skin grid missing');
      const skb = await sk.arrayBuffer();
      if (skb.byteLength !== DUCK_N ** 3 * 4) throw new Error('skin grid wrong size');
      device.queue.writeTexture({ texture: modelSkinAtlas, origin: [0, 0, i * DUCK_N] }, skb, { bytesPerRow: DUCK_N * 4, rowsPerImage: DUCK_N }, [DUCK_N, DUCK_N, DUCK_N]);
      const NJ = rig.joints, needM = F * NJ * 12;
      if (rigTop + needM > rigData.length) { console.warn(`rig ${m.dir}: no room for the matrices`); return; }
      for (let f = 0; f < F; f++) for (let j = 0; j < NJ; j++) rigData.set(clip.mats[f][j], rigTop + (f * NJ + j) * 12);
      rigData.set([rigTop, NJ, F, 0, 0, 0, 0, 2], i * 8);
      rigTop += needM; m.rig = { clip: rig.clips.swim ? 'swim' : Object.keys(rig.clips)[0], joints: NJ, F, skinned: true };
      return;
    }
    const need = F * K * 2 + nl * (12 + F);
    if (rigTop + need > rigData.length) { console.warn(`rig ${m.dir}: no room`); return; }
    const tabOff = rigTop;
    for (let f = 0; f < F; f++) for (let k = 0; k < K; k++) { rigData[tabOff + (f * K + k) * 2] = clip.lat[f][k]; rigData[tabOff + (f * K + k) * 2 + 1] = clip.vert[f][k]; }
    const limbOff = tabOff + F * K * 2;
    rig.limbs.forEach((l, li) => {
      const o = limbOff + li * (12 + F);
      rigData.set([...l.root, l.reach, ...l.tip, 0, ...l.axis, 0], o);
      for (let f = 0; f < F; f++) rigData[o + 12 + f] = clip.limb[li][f];
    });
    rigData.set([tabOff, K, F, nl, rig.stations[0], rig.stations[K - 1], limbOff, 1], i * 8);
    rigTop += need; m.rig = { clip: rig.clips.swim ? 'swim' : Object.keys(rig.clips)[0], K, F, limbs: rig.limbs.map((l) => l.name) };
  } catch (e) { console.warn(`rig ${m.dir}: ${e.message}`); }
}));
const B_rig = device.createBuffer({ size: rigData.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
device.queue.writeBuffer(B_rig, 0, rigData);
const modelMask = MODELS.reduce((b, m, i) => b | (m.loaded ? 1 << i : 0), 0);
const modelSlotOf = (type) => MODELS.findIndex((m, i) => m.loaded && Math.abs(m.type - type) < 0.5);
const repSamp = device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat', maxAnisotropy: 8 });

function bg(pipe, list) {
  return device.createBindGroup({
    layout: pipe.getBindGroupLayout(0),
    entries: list.map((r, i) => ({ binding: i, resource: r instanceof GPUBuffer ? { buffer: r } : r })),
  });
}
const G = {
  sandInit: bg(P.sandInit, [B.sand, V.sand]),
  rockBake: bg(P.rockBake, [V.atlas]),
  rockResolve: bg(P.rockResolve, [B.rockIn, B.sand, B.rockOut]),
  bed: bg(P.bed, [B.sand, B.rockOut, V.atlas, linSamp, B.b, B.h, B.rockTop, B.rockNear]),
  carve: bg(P.carve, [frameU, B.sand, V.sand, linSamp, B.stamp]),
  probeWater: bg(P.probeWater, [B.pq, V.render, V.sand, linSamp, B.velC, B.pqOut]),
  propBake: bg(P.propBake, [B.props, V.propAtlas, bakeU]),
  erode: bg(P.erode, [frameU, B.h, B.velC, B.sand, B.sandB, B.wet]),
  sandApply: bg(P.sandApply, [B.sand, B.rockTop, B.b, V.sand]),
  simInit: bg(P.simInit, [B.b, B.h, B.wet, B.uvA, frameU]),
  inject: bg(P.inject, [frameU, B.h, B.u, B.w]),
  // Substeps ping-pong instead of copying three grids back: an even k reads the main buffers and leaves its result in the Tmp ones, an odd k the other way round.
  // Advect writes every u and w cell and height every h cell, so nothing older survives in the buffer written to. A chunk with an odd count copies back once at its end.
  advect: simU.map((s, k) => bg(P.advect, k & 1 ? [s, B.uTmp, B.wTmp, B.u, B.w] : [s, B.u, B.w, B.uTmp, B.wTmp])),
  height: simU.map((s, k) => bg(P.height, k & 1 ? [s, B.hTmp, B.u, B.w, B.b, B.h, B.emAvg, B.rockNear] : [s, B.h, B.uTmp, B.wTmp, B.b, B.hTmp, B.emAvg, B.rockNear])),
  velocity: simU.map((s, k) => bg(P.velocity, k & 1 ? [s, B.h, B.b, B.u, B.w, B.rockNear, B.emAvg] : [s, B.hTmp, B.b, B.uTmp, B.wTmp, B.rockNear, B.emAvg])),
  cellVel: bg(P.cellVel, [B.u, B.w, B.velC]),
  foam: bg(P.foam, [frameU, B.h, B.b, B.velC, B.foamA, B.foamB, B.landing, B.uvA, B.uvB]),
  pack: bg(P.pack, [B.h, B.b, B.sand, B.foamA, B.wet, B.velC, B.uvA, B.pk, V.flow, V.vel, frameU, B.rockNear]),
  dilateX: bg(P.dilateX, [B.pk, B.dil]),
  dilateZ: bg(P.dilateZ, [B.dil, B.pk, V.render]),
  brkScan: bg(P.brkScan, [frameU, B.h, B.b, B.w, B.brkState, B.brkOut]),
  brkSmooth: bg(P.brkSmooth, [B.brkOut, V.brk]),
  audioStats: bg(P.audioStats, [B.h, B.b, B.velC, B.foamA, B.brkOut, B.aStats]),
  photons: bg(P.photons, [RUbuf, V.render, V.sand, linSamp, B.acc, V.ripA, V.ripB, repSamp]),
  rippleRows: bg(P.rippleRows, [RUbuf, B.rippleH0, B.rippleF]),
  rippleCols: bg(P.rippleCols, [B.rippleF, V.ripA, V.ripB]),
  causticResolve: bg(P.causticResolve, [B.acc, V.caustic, V.causticPrev]),
  particlesUpdate: bg(P.particlesUpdate, [frameU, B.parts, V.render, V.vel, linSamp, B.landing, V.brk]),
  kelpUpdate: bg(P.kelpUpdate, [frameU, B.kelpA, B.kelpB, B.h, B.velC]),
  kelpSplat: bg(P.kelpSplat, [frameU, B.kelpA, B.kh, B.kd]),
  kelpResolve: bg(P.kelpResolve, [B.kh, B.kd, V.kelp]),
  ropeImprint: bg(P.ropeImprint, [B.rope, B.sand, B.pressRef]),
  bedFlow: bg(P.bedFlow, [frameU, V.render, V.sand, B.velC, B.bedMom, V.bedA, V.bedB, V.bedC]),
  bedRipple: bg(P.bedRipple, [frameU, V.bedA, V.bedB, V.bedC, B.ripState, V.ripTex, V.drift, B.drift, B.sedA, B.sedB]),
  kelpSim: bg(P.kelpSim, [RUbuf, V.sand, V.render, V.vel, linSamp, B.kfd, B.kfg, B.bodies]),
  skyMip: [1, 2, 3, 4, 5].map((i) => bg(P.skyMip, [skyMipV[i - 1], skyMipV[i]])),
  rockFilmGeo: bg(P.rockFilmGeo, [RUbuf, B.rockOut, V.atlas, linSamp, V.geoA, V.geoB]),
  rockFilm: bg(P.rockFilm, [RUbuf, B.rockOut, V.render, linSamp, V.geoA, V.geoB, V.filmA, V.filmB, V.vel]),
  kelpBuild: bg(P.kelpBuild, [RUbuf, V.sand, V.render, V.vel, linSamp, B.kfd, B.kfg, B.ksCov, B.bodies]),
  kelpShadow: bg(P.kelpShadow, [V.kelpSh, B.ksCov]),
  kelpDens: bg(P.kelpDens, [B.kfg, V.kelpDn]),
  grainUpdate: bg(P.grainUpdate, [frameU, B.grains, B.b, B.h, B.grainDep]),
  grainApply: bg(P.grainApply, [B.grainDep, B.sand, B.wet, B.rockTop]),
};

// ------------------------------------------------------------------ the atmosphere and the day's sky
// CPU side of the sky kernels. The sunlight on the scene is computed here with the same constants as the tables, so the
// scene kernels need no extra binding. atm holds what changes daily (see sunset.js), and a change rebuilds the tables.
const atm = { windX: 0.4, dirty: true, aod: 0.1, alpha: 1.0, g: 0.72, ssa: 0.97, zi: 0.6, Hf: 1.5, share: 0.5, saod: 0, smokeAod: 0, smokeZ: 3, smokeTh: 1, smokeSsa: 0.92,
  ozone: 1, albedo: 0.1, city: 1,
  low: { cover: -1, base: 1.1, top: 1.8, tau: 14 }, mid: { cover: 0, h: 4.5, tau: 3, sheet: 0 }, high: { cover: 0, h: 9.5, tau: 0.5, angle: 0.5 }, gapKm: 0, seed: [0.13, 0.47, 0.71, 0.29] };
const ATM_DEFAULT = structuredClone(atm);
const SKY_GAIN = 2.6;   // the sky against the ground: phone cameras and the eye hold the sky nearer the sand than radiometry says
const BANDS = [[0.44, 0.49, 0.53], [0.57, 0.60, 0.68]];
const BRAY = [[33.1e-3 * 0.89, 21.521e-3 * 0.89, 15.723e-3 * 0.89], [11.753e-3 * 0.89, 9.573e-3 * 0.89, 5.802e-3 * 0.89]];
const BOZ = [[0.085e-3, 0.485e-3, 1.481e-3], [2.511e-3, 2.697e-3, 0.650e-3]];
const SIX = [[0.06722, -0.17109, -0.25053, 0.25919, 0.93878, 0.15643], [-0.08333, 0.16385, 0.53579, 0.36683, 0.03029, -0.01344], [0.79843, 0.31922, -0.03829, -0.0519, -0.02556, -0.0019]];
const atmU = new Float32Array(48);
const atmBuf = ubuf(192);
const bandBuf = [ubuf(64), ubuf(64)];
BANDS.forEach((l, i) => device.queue.writeBuffer(bandBuf[i], 0, new Float32Array([...l, 0, ...BRAY[i], 0, ...BOZ[i], 0, 0, 0, 0, 0])));
const atmTex = {
  tA: tex2(256, 64, 'rgba16float'), tB: tex2(256, 64, 'rgba16float'), sun: tex2(256, 64, 'rgba16float'),
  mA: tex2(64, 64, 'rgba16float'), mB: tex2(64, 64, 'rgba16float'),
  vA: tex2(256, 128, 'rgba16float'), vB: tex2(256, 128, 'rgba16float'), sky: tex2(256, 128, 'rgba16float'),
  tile: device.createTexture({ size: [1024, 1024], format: 'rgba16float', mipLevelCount: 9, usage: TU.STORAGE_BINDING | TU.TEXTURE_BINDING }),
};
const tileMip = Array.from({ length: 9 }, (_, i) => atmTex.tile.createView({ baseMipLevel: i, mipLevelCount: 1 }));
const tileV = atmTex.tile.createView();
const atmV = Object.fromEntries(Object.entries(atmTex).filter(([k]) => k !== 'tile').map(([k, t]) => [k, t.createView()]));
const skyRepSamp = device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat', maxAnisotropy: 1 });
let GA = null, atmReady = false;
function atmBindings() {
  GA = {
    tile: bg(P.cloudTileBake, [tileMip[0]]),
    tileMips: tileMip.slice(1).map((v, i) => bg(P.skyMip, [tileMip[i], v])),
    trans: [0, 1].map((i) => bg(P.atmTrans, [atmBuf, bandBuf[i], i ? atmV.tB : atmV.tA])),
    ms: [0, 1].map((i) => bg(P.atmMS, [atmBuf, bandBuf[i], i ? atmV.tB : atmV.tA, linSamp, i ? atmV.mB : atmV.mA])),
    view: [0, 1].map((i) => bg(P.atmView, [atmBuf, bandBuf[i], i ? atmV.tB : atmV.tA, i ? atmV.mB : atmV.mA, linSamp, i ? atmV.vB : atmV.vA])),
    sun: bg(P.atmSix, [atmV.tA, atmV.tB, atmV.sun]),
    sky: bg(P.atmSix, [atmV.vA, atmV.vB, atmV.sky]),
    map: bg(P.skyMapBake, [RUbuf, atmBuf, atmV.sun, atmV.sky, tileV, linSamp, skyRepSamp, skyMipV[0]]),
  };
}
// sunlight at the sea surface, per unit above the atmosphere, for a sun at this elevation: six bands, straight ray
function sunTransmit(elDeg) {
  const R0 = 6360, RT = 6480, s = Math.sin((elDeg + 0.6) * Math.PI / 180), r = R0 + 0.005;
  const dsc = r * r * (s * s - 1) + RT * RT, d = -r * s + Math.sqrt(Math.max(dsc, 0));
  const n = 64, vis = smooth(-0.92, -0.45, elDeg);
  if (vis <= 0) return [0, 0, 0];
  const t = [];
  for (let b = 0; b < 2; b++) for (let c = 0; c < 3; c++) {
    const l = BANDS[b][c]; let tau = 0;
    for (let i = 0; i < n; i++) {
      const x = (i + 0.5) / n, tt = x * x * d, dt = (2 * x / n) * d, h = Math.max(Math.sqrt(r * r + tt * tt + 2 * r * tt * s) - R0, 0);
      const prof = atm.share * (1 - smooth(atm.zi * 0.8, atm.zi * 1.2, h)) / atm.zi + (1 - atm.share) * Math.exp(-h / atm.Hf) / atm.Hf;
      const sd = (h - 20) / 3.5, kd = (h - atm.smokeZ) / Math.max(atm.smokeTh, 0.1);
      tau += dt * (BRAY[b][c] * Math.exp(-h / 8) + atm.aod * Math.pow(l / 0.5, -atm.alpha) * prof + atm.saod * Math.pow(l / 0.55, -1.2) * Math.exp(-sd * sd) / 6.2
        + atm.smokeAod * Math.pow(l / 0.55, -1.6) * Math.exp(-kd * kd) / (Math.max(atm.smokeTh, 0.1) * 1.772) + BOZ[b][c] * atm.ozone * Math.max(1 - Math.abs(h - 25) / 15, 0));
    }
    t.push(Math.exp(-tau));
  }
  return SIX.map((row) => Math.max(0, row.reduce((a, v, i) => a + v * t[i], 0)) * vis);
}
// the measured twilight: Patat's zenith fits (V, B-V, V-R) in cd/m2 at sea level; the sky tables carry down to about 6 degrees,
// and this takes over as they run out of sunlit air
const PATAT = { V: [11.84, 1.518, -0.057], B: [11.84, 1.411, -0.041], R: [11.40, 1.567, -0.064] };
// cd/m2 to the sky's radiance units: the scale of the sky over the sun's 133775 lux at the top of the air
const twK = () => Math.PI * params.sunPower * SKY_GAIN / 133775;
function twilightRGB(dep) {
  if (dep < 5) return [0, 0, 0];
  const z = Math.min(dep + 90, 105) - 95;
  const m = (c) => c[0] + c[1] * z + c[2] * z * z;
  const L = (mag) => 1.08e5 * Math.pow(10, -0.4 * mag) * 1.36;
  const g = L(m(PATAT.V)), b = L(m(PATAT.B) - 0.3), r = L(m(PATAT.R) + 0.35);
  const k = twK() * smooth(5, 8, dep);
  return [r * k * 0.8, g * k, b * k * 1.25];
}
// how much of the sun's direct light gets through the day's cloud to the beach. The sky draws the layers themselves; the scene
// needs one number. A deck with a gap to the west lets the low sun in underneath it
function cloudVeil(el) {
  const s = Math.max(Math.sin((el + 0.6) * Math.PI / 180), 0.06), lay = (cov, tau) => 1 - cov * (1 - Math.exp(-tau / s));
  const low = atm.low.cover >= 0 ? atm.low.cover : params.clouds * 0;
  let tL = lay(low, atm.low.tau);
  if (atm.gapKm > 0) { const under = atm.low.base / Math.max(atm.gapKm, 1) * 57.3; tL = lerpN(tL, 1, smooth(under * 1.3, under * 0.7, el)); }
  return Math.max(0.03, tL * lay(atm.mid.cover, atm.mid.tau) * lay(atm.high.cover, atm.high.tau));
}
const lerpN = (a, b, t) => a + (b - a) * t;
function atmWrite(sunTrue, cloudLow, moonLit, night, dt) {
  const el = Math.asin(sunTrue[1]) + 0.6 * Math.PI / 180, hz = Math.hypot(sunTrue[0], sunTrue[2]) || 1, ce = Math.cos(el);
  const dep = -Math.asin(sunTrue[1]) * 180 / Math.PI;
  const tw = twilightRGB(dep);
  const lowC = atm.low.cover >= 0 ? atm.low.cover : cloudLow;
  atmU.set([sunTrue[0] / hz * ce, Math.sin(el), sunTrue[2] / hz * ce, Math.PI * params.sunPower * SKY_GAIN,
    atm.aod, atm.alpha, atm.g, atm.ssa, atm.zi, atm.Hf, atm.share, atm.saod,
    atm.smokeAod, atm.smokeZ, atm.smokeTh, atm.smokeSsa,
    atm.ozone, atm.albedo, atm.city * smooth(6, 12, dep), 1,
    lowC, atm.low.base, atm.low.top, atm.low.tau,
    atm.mid.cover, atm.mid.h, atm.mid.tau, atm.mid.sheet,
    atm.high.cover, atm.high.h, atm.high.tau, atm.high.angle,
    cloudOff[0] * 3.6, cloudOff[1] * 3.6, atm.gapKm, simTime,
    tw[0], tw[1], tw[2], dep,
    ...atm.seed,
    moonLit * smooth(4, 12, dep), smooth(11, 18, dep) * (1 - 0.8 * moonLit), smooth(5, 13, dep) * (1 - 0.45 * moonLit), 1]);
  device.queue.writeBuffer(atmBuf, 0, atmU);
}
// The camera's meter: a real camera exposes for what it is pointed at. Log-average of the sky map's coarsest level, weighted
// toward the view (the map holds the clouds and the open sea), read back a few times a second, easing like a phone's AE.
// Midday looking out to sea is unity, so the daytime look stays where it was.
const ae = { amb: [0.5, 0.6, 0.8], gain: 1, target: 1, busy: false, rb: null, tick: 0, Lref: 1.15, lastL: 0, maxGain: 42, fogIn: 0, fogL: 1, fogKey: 1, fogK0: 7 };
function halfF(u) { const s = u & 0x8000 ? -1 : 1, e = (u >> 10) & 31, f = u & 1023; if (e === 0) return s * f * 2 ** -24; if (e === 31) return 0; return s * (1 + f / 1024) * 2 ** (e - 15); }
function meterTick(fwd, dt, sunY) {
  ae.sunY = sunY;
  if (ae.snap > 0) { ae.tick = 99; } 
  ae.gain += (ae.target - ae.gain) * (1 - Math.exp(-dt / 0.9));
  if (ae.busy || ++ae.tick < 10) return;
  ae.tick = 0; ae.busy = true;
  if (!ae.rb) ae.rb = device.createBuffer({ size: 256 * 8, usage: SU.COPY_DST | SU.MAP_READ });
  const e = device.createCommandEncoder();
  e.copyTextureToBuffer({ texture: skyLUT, mipLevel: 5 }, { buffer: ae.rb, bytesPerRow: 256 }, [16, 8, 1]);
  device.queue.submit([e.finish()]);
  const f0 = [...fwd];
  ae.rb.mapAsync(GPUMapMode.READ).then(() => {
    const u = new Uint16Array(ae.rb.getMappedRange());
    let sum = 0, wt = 0, ar = 0, ag = 0, ab = 0, an = 0;
    for (let y = 0; y < 8; y++) for (let x = 0; x < 16; x++) {
      const th = (y + 0.5) / 8 * Math.PI, ph = ((x + 0.5) / 16 - 0.5) * 2 * Math.PI, d = [Math.cos(ph) * Math.sin(th), Math.cos(th), Math.sin(ph) * Math.sin(th)];
      const c = Math.max(d[0] * f0[0] + d[1] * f0[1] + d[2] * f0[2], 0), w = (c * c * c + 0.02) * Math.sin(th), q = (y * 128 + x * 4);
      const Y = 0.2126 * halfF(u[q]) + 0.7152 * halfF(u[q + 1]) + 0.0722 * halfF(u[q + 2]);
      sum += w * Math.log(Math.max(Y, 1e-4)); wt += w;
      if (y < 4) { const sw = Math.sin(th); ar += sw * halfF(u[q]); ag += sw * halfF(u[q + 1]); ab += sw * halfF(u[q + 2]); an += sw; }
    }
    ae.rb.unmap(); ae.busy = false;
    ae.lastL = Math.exp(sum / wt);
    ae.amb = [ar / an * 0.4, ag / an * 0.4, ab / an * 0.4];
    const Ln = ae.lastL / (params.sunPower / 3.2);
    // brightening less than the light falls: dusk should look like dusk, and the night stays night
    const snapNow = ae.snap > 0; if (snapNow) ae.snap--;
    const depA = -Math.asin(ae.sunY || 0) * 57.3;
    ae.target = Math.min(150 - 110 * smooth(6, 14, depA), Math.max(0.3, Math.pow(ae.Lref * (1 - 0.3 * smooth(14, 2, -depA >= 0 ? -depA : 0)) / Math.max(Ln, 1e-4), 0.86)));
    // inside the fog there is nothing to meter but the fog, and a photographer opens up to keep it pale: expose from its own radiance
    // (the map is no guide, the glow round the sun swings it by stops as the fog thickens)
    if (ae.fogIn > 0) ae.target = Math.exp(Math.log(ae.target) * (1 - ae.fogIn) + Math.log(Math.max(ae.fogKey / ae.fogL, 0.3)) * ae.fogIn);
    if (snapNow) ae.gain = ae.target;
  }).catch(() => { ae.busy = false; });
}
const moonLit = () => { const age = ((params.doy + 11) % 29.53) / 29.53; return 0.5 - 0.5 * Math.cos(age * 2 * Math.PI); };
// ------------------------------------------------------------------ parameters + UI
const params = {
  // La Jolla Shores, summer: long-period S/SSW groundswell (~14-16 s), 2-3 ft sets, small NW wind swell
  swellH: 0.75, swellT: 14.5, swellDir: 12, irregular: 0.6, sets: 0.85, barrel: 1.0, wind: 0.5, foam: 1.0, spray: 1.0, speed: 1.0,
  time: 10.5, doy: 227, dayRate: 0, sunPower: 3.2, exposure: 0.55, look: 1, iso: 200,
  tideRange: 0.3, clarity: 1.0, turbidity: 1.0, algae: 0.5, erosion: 0.5, digPass: 0.035, digDepth: 0.6, digWidth: 0.12,
  clouds: 0.05, cloudSpeed: 1.0, fogThick: 0.6, seaweed: 0, kelpForest: 0.55, debris: 1,
  scale: 1.0, autoScale: true, caustics: true, particles: true, backdrop: 'studio', volume: 0.7, taa: true, extras: false,
};
if (MOBILE) Object.assign(params, { scale: 0.85, caustics: false, particles: false });   // (both can be turned back on in Look)
const audio = new BeachAudio();
// audio.update only runs from frame(), which stalls in a hidden tab: without this the sound would hold its last levels for as long as the tab is hidden
document.addEventListener('visibilitychange', () => { if (audio.ctx) { if (document.hidden) audio.ctx.suspend(); else audio.ctx.resume(); } });
// [tab, key, label, min, max, step, unit] or [tab, 'Heading']
const sliders = [
  ['scene', 'Waves'],
  ['scene', 'swellH', 'Set wave height', 0, 1.2, 0.01, 'm'],
  ['scene', 'swellT', 'Swell period', 4, 20, 0.1, 's'],
  ['scene', 'swellDir', 'Swell angle', -40, 40, 1, '°'],
  ['scene', 'sets', 'Wave sets', 0, 1, 0.01, ''],
  ['scene', 'irregular', 'Wind swell', 0, 2, 0.01, ''],
  ['scene', 'barrel', 'Barrel size', 0, 2, 0.01, '×'],
  ['scene', 'Beach'],
  ['scene', 'seaweed', 'Seaweed', 0, 1, 0.01, ''],
  ['scene', 'kelpForest', 'Kelp forest', 0, 1, 0.01, ''],
  ['scene', 'debris', 'Sea floor debris', 0, 4, 0.05, ''],
  ['scene', 'Time & tide'],
  ['scene', 'time', 'Time of day', 0, 24, 0.05, 'clock'],
  ['scene', 'dayRate', 'Day cycle speed', 0, 120, 1, ' h/min'],
  ['scene', 'tideRange', 'Tide range', 0, 0.6, 0.01, 'm'],
  ['scene', 'Weather'],
  ['scene', 'wind', 'Wind', 0, 2, 0.01, ''],
  ['scene', 'clouds', 'Cloud cover', 0, 1, 0.01, ''],
  ['scene', 'cloudSpeed', 'Cloud speed', 0, 6, 0.1, '×'],
  ['scene', 'fogThick', 'Fog thickness', 0, 1, 0.01, ''],
  ['scene', 'speed', 'Time scale', 0, 2, 0.01, '×'],
  ['look', 'Light'],
  ['look', 'sunPower', 'Sun intensity', 0.5, 8, 0.1, ''],
  ['look', 'exposure', 'Exposure', 0.2, 2, 0.01, ''],
  ['look', 'look', 'Photo look (AgX, lens, sensor)', 0, 1, 1, ''],
  ['look', 'iso', 'ISO', 100, 3200, 100, ''],
  ['look', 'Water'],
  ['look', 'clarity', 'Clarity', 0.25, 3, 0.01, ''],
  ['look', 'turbidity', 'Turbidity', 0, 4, 0.01, ''],
  ['look', 'algae', 'Algae', 0, 1, 0.01, ''],
  ['look', 'foam', 'Foam', 0, 2, 0.01, ''],
  ['look', 'spray', 'Spray', 0, 3, 0.01, '×'],
  ['look', 'Quality'],
  ['look', 'scale', 'Render scale', 0.35, 2, 0.05, '×'],
  ['play', 'Digging'],
  ['play', 'digPass', 'Dig per pass', 0.01, 0.12, 0.005, 'm'],
  ['play', 'digDepth', 'Max dig depth', 0.02, 0.8, 0.01, 'm'],
  ['play', 'digWidth', 'Dig width', 0.04, 0.5, 0.01, 'm'],
  ['play', 'erosion', 'Erosion speed', 0, 5, 0.05, '×'],
  ['play', 'Sound'],
  ['play', 'volume', 'Volume', 0, 1, 0.01, ''],
];
const sliderSync = {};
for (const s of sliders) {
  const panel = $('tab-' + s[0]);
  if (s.length === 2) {
    const h = document.createElement('h3');
    h.textContent = s[1];
    panel.appendChild(h);
    continue;
  }
  const [, key, label, min, max, step, unit] = s;
  const row = document.createElement('label');
  row.className = 'row';
  row.innerHTML = `<span>${label}</span><output></output><input type="range" min="${min}" max="${max}" step="${step}">`;
  const input = row.querySelector('input');
  const out = row.querySelector('output');
  input.value = params[key];
  const show = () => {
    const v = +params[key];
    if (unit === 'clock') {
      const hh = Math.floor(v) % 24, mm = Math.floor((v % 1) * 60);
      out.textContent = `${String(hh).padStart(2, '0')}:${String(mm).padStart(2, '0')}`;
    } else out.textContent = v.toFixed(step < 0.1 ? 2 : step < 1 ? 1 : 0) + unit;
  };
  show();
  input.addEventListener('input', () => {
    params[key] = +input.value;
    show();
    if (key === 'scale') resize();
    if (key === 'volume') audio.setVolume(params.volume);
  });
  sliderSync[key] = () => { input.value = params[key]; show(); };
  panel.appendChild(row);
}
const addHTML = (tab, html) => $('tab-' + tab).insertAdjacentHTML('beforeend', html);
addHTML('look', `<div class="toggles">
  <label><input type="checkbox" id="tCaustics" checked> Caustics</label>
  <label><input type="checkbox" id="tParticles" checked> Spray</label>
  <label><input type="checkbox" id="tSky"> Sky backdrop</label>
  <label><input type="checkbox" id="tTaa" checked> Anti-aliasing</label></div>`);
addHTML('play', `<div class="toggles"><label><input type="checkbox" id="tSound" checked> Sound</label></div>
  <h3>Actions</h3>
  <div class="btnrow">
    <button id="pause">Pause</button>
    <button id="resetWater">Reset water</button>
    <button id="resetSand">Reset sand</button>
    <button id="resetCam">Reset camera</button>
    <button id="hidePanel">Hide panel (H)</button>
    <button id="tipsAgain">Show tips again</button>
  </div>`);
$('tTaa').onchange = (e) => { params.taa = e.target.checked; };/*PT*/
// the Render menu: the path tracer is its own lazily loaded module, nothing of it exists until first asked for
addHTML('look', `<h3>Render</h3>
  <div class="btnrow" id="renderMenu"><button data-mode="rt" class="on">Ray tracer</button><button data-mode="ref">Path tracer (still)</button></div>
  <p class="note" id="renderNote"></p>`);
let ptAsked = false;   // nothing of the module loads until Still is first asked for. Not PT: that is set only once Still is running, and a click on Ray tracer during the change must reach the module
let ptFailed = false;   // the last change of mode put its error on screen; the next one that works takes it off
let ptImport = null;   // one import shared by all clicks: separate ones resolve out of click order while the file is still being fetched, and Still then Ray tracer ended in Still
async function ptSetMode(mode) {
  if (mode === 'rt' && !ptAsked) return;
  ptAsked = true;
  try {
    const m = await (ptImport || (ptImport = import('./pt/pt.js')));
    await m.setMode(window.__beach.pt, mode);
    // clicks during a change share it, so the menu shows where it ended and not what this click asked for
    document.querySelectorAll('#renderMenu button').forEach((b) => b.classList.toggle('on', b.dataset.mode === window.__pt.mode));
    if (ptFailed) { ptFailed = false; $('err').textContent = ''; $('err').style.display = 'none'; }
  } catch (e) { ptImport = null; ptFailed = true; fail(String(e.message || e)); }   // (a rejected import must not be kept: the next click tries again)
}
document.querySelectorAll('#renderMenu button[data-mode]').forEach((b) => (b.onclick = () => ptSetMode(b.dataset.mode)));/*PT*/
if (MOBILE) $('renderMenu').style.display = 'none';   // phones: ray tracer only (the path tracer stalls them)
// tabs (remembered while the page is open; nothing is stored in the browser)
const store = (() => { const m = new Map(); return { get: (k, d) => (m.has(k) ? m.get(k) : d), set: (k, v) => { m.set(k, v); } }; })();
function setTab(name) {
  document.querySelectorAll('#tabs button').forEach((b) => b.classList.toggle('on', b.dataset.tab === name));
  document.querySelectorAll('.tab').forEach((t) => t.classList.toggle('on', t.id === 'tab-' + name));
  store.set('tab', name);
}
document.querySelectorAll('#tabs button').forEach((b) => (b.onclick = () => setTab(b.dataset.tab)));
setTab(store.get('tab', 'scene'));
$('tCaustics').onchange = (e) => (params.caustics = e.target.checked);
$('tParticles').onchange = (e) => (params.particles = e.target.checked);
$('tCaustics').checked = params.caustics; $('tParticles').checked = params.particles;
$('tSky').onchange = (e) => (params.backdrop = e.target.checked ? 'sky' : 'studio');
$('tSound').onchange = (e) => { audio.start(); audio.setEnabled(e.target.checked); };
// browsers only allow audio after a user gesture: start on the first interaction
const startAudio = () => { audio.start(); audio.setVolume(params.volume); $('soundHint').style.display = 'none'; };
window.addEventListener('pointerdown', startAudio, { once: true });
window.addEventListener('keydown', startAudio, { once: true });

let tool = 'orbit';
// water bucket: where it's held (x, ground height, z) and whether it's tipped
let pourAt = null, pouring = false;
// falling sand grains: ring-buffer head, grains emitted this frame, when the last grain may still fly
const NGRAIN = 32768, GRAIN_VOL = 1.6e-7;
let grainHead = 0, grainEmit = 0, grainsUntil = 0;
let underT = 0;   // 0 above water .. 1 eye under water (eased), for exposure adaptation
// brush sizes (diameter of the dig trench / sand pour, m): a finger, a hand, a scoop, a shovel
const BRUSHES = [0.05, 0.12, 0.25, 0.45];
const brushIdx = () => BRUSHES.reduce((bi, b, i) => (Math.abs(b - params.digWidth) < Math.abs(BRUSHES[bi] - params.digWidth) ? i : bi), 0);
function setBrush(w) {
  params.digWidth = w;
  sliderSync.digWidth?.();
  document.querySelectorAll('#brushes button, #sbBrush button').forEach((b) => b.classList.toggle('on', +b.dataset.w === w));
}
function setTool(t) {
  tool = t;
  document.querySelectorAll('#tools button').forEach((b) => b.classList.toggle('on', b.dataset.tool === t));
  canvas.style.cursor = t === 'orbit' ? 'grab' : 'crosshair';
}
document.querySelectorAll('#tools button[data-tool]').forEach((b) => (b.onclick = () => setTool(b.dataset.tool)));
document.querySelectorAll('#brushes button').forEach((b) => (b.onclick = () => setBrush(+b.dataset.w)));
let paused = false;
function setPaused(v) { paused = v; $('pause').textContent = paused ? 'Resume' : 'Pause'; }
$('pause').onclick = () => setPaused(!paused);

// ------------------------------------------------------------------ first-use hints
const HINTS = [
  ['orbit', 'Drag empty space to look around · scroll to zoom'],
  ['splash', 'Tap the water to make a splash'],
  ['dig', 'Drag across the sand to dig a trench'],
];
let hintsDone = new Set(store.get('hints', []));
let hintsOn = false;
function showHint() {
  const next = HINTS.find(([k]) => !hintsDone.has(k));
  if (!hintsOn || !next || photo.on || SANDBOX) { $('hint').classList.remove('show'); return; }
  $('hintText').textContent = next[1];
  $('hintStep').textContent = `${HINTS.indexOf(next) + 1} / ${HINTS.length}`;
  $('hint').classList.add('show');
}
function hintDone(k) {
  if (hintsDone.has(k)) return;
  hintsDone.add(k); store.set('hints', [...hintsDone]);
  $('hint').classList.remove('show');
  setTimeout(showHint, 700);
}
$('hintSkip').onclick = () => { HINTS.forEach(([k]) => hintsDone.add(k)); store.set('hints', [...hintsDone]); showHint(); };
$('tipsAgain').onclick = () => { hintsDone = new Set(); store.set('hints', []); hintsOn = true; showHint(); };

// ------------------------------------------------------------------ photo mode
const photo = { on: false, capture: 0, frames: 0, wasPaused: false };
let captureMul = 1;
function photoEnter() {
  photo.on = true; photo.wasPaused = paused;
  document.body.classList.add('photo');
  if ($('freeze').checked) setPaused(true);
  showHint();
}
function photoExit() {
  photo.on = false;
  document.body.classList.remove('photo');
  setPaused(photo.wasPaused);
  showHint();
}
function photoCapture() {}   // (no capture download in this release)

// ------------------------------------------------------------------ dev frame grabs
// Nothing is saved in this release: saveBlob only says so, and the dev scans report it.
async function saveBlob() { return 'saving is not part of this release'; }
// burst('name', n, [x, y, w, h]): n consecutive frames of a crop side by side, labelled with each frame's
// simulated time step, with amplified frame-to-frame differences underneath (smooth motion gives thin
// coherent edges; jitter shows as noise). Saved through the save server like compare().
let burstReq = null;
// (every: take only every k-th frame, to see slow motion such as blades turning over seconds)
function burst(name, n = 8, crop = null, every = 1) {
  return new Promise((resolve, reject) => {
    burstReq?.reject(new Error(`burst ${burstReq.name} replaced by ${name} before it finished`));
    burstReq = { name, n, crop, every, k: 0, frames: [], dts: [], resolve, reject };
  });
}
async function finishBurst(q) {
  const ims = await Promise.all(q.frames);
  const w = ims[0].width, h = ims[0].height, cols = Math.min(q.n, 4), rows = Math.ceil(q.n / cols);
  const cv = document.createElement('canvas'); cv.width = w * cols; cv.height = (h + 18) * rows * 2;
  const g = cv.getContext('2d', { willReadFrequently: true });
  g.fillStyle = '#0b0d10'; g.fillRect(0, 0, cv.width, cv.height);
  g.font = '12px system-ui, sans-serif';
  const data = ims.map((im) => { const c = document.createElement('canvas'); c.width = w; c.height = h; const x = c.getContext('2d'); x.drawImage(im, 0, 0); return x.getImageData(0, 0, w, h); });
  ims.forEach((im, i) => {
    const x = (i % cols) * w, y = Math.floor(i / cols) * (h + 18);
    g.drawImage(im, x, y + 18);
    g.fillStyle = '#dfe7ec'; g.fillText(`frame ${i}  dt ${(q.dts[i] * 1000).toFixed(1)} ms`, x + 4, y + 13);
    if (i > 0) {
      const a = data[i - 1].data, b = data[i].data, out = g.createImageData(w, h);
      for (let k = 0; k < a.length; k += 4) { const d = Math.min(255, (Math.abs(a[k] - b[k]) + Math.abs(a[k + 1] - b[k + 1]) + Math.abs(a[k + 2] - b[k + 2])) * 3); out.data[k] = out.data[k + 1] = out.data[k + 2] = d; out.data[k + 3] = 255; }
      g.putImageData(out, x, (h + 18) * rows + y + 18);
      g.fillText(`diff ${i - 1}->${i}`, x + 4, (h + 18) * rows + y + 13);
    }
  });
  // mean change between consecutive frames (0-255): smooth motion gives an even series, a skip a spike
  const change = [];
  for (let i = 1; i < data.length; i++) { const a = data[i - 1].data, b = data[i].data; let sum = 0; for (let k = 0; k < a.length; k += 4) sum += Math.abs(a[k] - b[k]) + Math.abs(a[k + 1] - b[k + 1]) + Math.abs(a[k + 2] - b[k + 2]); change.push(+(sum / (a.length / 4) / 3).toFixed(2)); }
  const blob = await new Promise((r) => cv.toBlob(r, 'image/png'));
  const why = await saveBlob(q.name, blob);
  q.resolve({ saved: why ? 'save failed: ' + why : `comparisons/${q.name}.png`, change, dt: q.dts.map((d) => +(d * 1000).toFixed(1)) });
}
$('photoBtn').onclick = photoEnter;
$('photoExit').onclick = photoExit;
$('freeze').onchange = (e) => setPaused(e.target.checked ? true : photo.wasPaused);

// ------------------------------------------------------------------ cinematic intro
// Golden hour; the camera glides in low from offshore and swings round to the beach. Any input skips.
const intro = { on: true, t: 0, dur: 9.5,
  from: { yaw: 2.75, pitch: 0.1, dist: 30, tx: 6.0, ty: 0.3, tz: 9.0 } };
function endIntro() {
  if (!intro.on) return;
  intro.on = false;
  Object.assign(cam, camDefault);
  document.body.classList.remove('intro');
  $('title').classList.remove('show');
  hintsOn = true;
  setTimeout(showHint, 1200);
}
const skipIntro = (e) => {
  if (!intro.on || intro.t < 0.3) return;
  if (e.type !== 'wheel') startAudio();
  endIntro(); e.stopPropagation(); e.preventDefault?.();
};
window.addEventListener('pointerdown', skipIntro, true);
window.addEventListener('keydown', skipIntro, true);
window.addEventListener('wheel', skipIntro, true);
$('resetWater').onclick = () => resetWater();
$('rogue').onclick = () => rogue();
$('resetSand').onclick = () => {
  const enc = device.createCommandEncoder();
  dispatch(enc, P.sandInit, G.sandInit, wgs(C.NX, 16), wgs(C.NZ, 16));
  device.queue.submit([enc.finish()]);
  rocksDirty = true;   // recomputes rock tops and the bed
};
// one-click scenes
const PRESETS = {
  'Summer': { debris: 1, swellH: 0.6, swellT: 14.5, swellDir: 12, sets: 0.85, irregular: 0.6, wind: 0.5, barrel: 1.0, tideRange: 0.3,
    time: 13.0, clarity: 1.0, turbidity: 1.0, algae: 0.5, sunPower: 3.2 },
  'Glassy morning': { debris: 0.6, swellH: 0.55, swellT: 15.5, swellDir: 8, sets: 0.8, irregular: 0.1, wind: 0.05, barrel: 1.2, tideRange: 0.3,
    time: 7.1, clarity: 1.4, turbidity: 0.6, algae: 0.4, sunPower: 3.0 },
  'Golden hour': { swellH: 0.7, swellT: 14.5, swellDir: 14, sets: 0.85, irregular: 0.4, wind: 0.3, barrel: 1.0, tideRange: 0.3,
    time: 18.0, clarity: 1.1, turbidity: 0.9, algae: 0.5, sunPower: 3.4 },
  'Winter storm': { debris: 3.5, swellH: 1.15, swellT: 16.5, swellDir: -10, sets: 0.9, irregular: 1.6, wind: 1.5, barrel: 1.2, tideRange: 0.45,
    time: 14.5, clarity: 0.55, turbidity: 2.6, algae: 0.3, sunPower: 1.6 },
  'Night glow': { debris: 1, swellH: 0.7, swellT: 13.5, swellDir: 10, sets: 0.8, irregular: 0.5, wind: 0.3, barrel: 1.0, tideRange: 0.3,
    time: 22.3, clarity: 1.0, turbidity: 1.0, algae: 0.95, sunPower: 3.2 },
  'Sea fog': { debris: 1, swellH: 0.45, swellT: 13, swellDir: 10, sets: 0.75, irregular: 0.2, wind: 0.1, barrel: 0.9, tideRange: 0.3,
    time: 8.5, clarity: 0.9, turbidity: 1.2, algae: 0.4, sunPower: 3.0, fogOn: true },
  'Tropical lagoon': { swellH: 0.35, swellT: 9, swellDir: 5, sets: 0.6, irregular: 0.3, wind: 0.4, barrel: 0.8, tideRange: 0.2,
    time: 13, clarity: 2.4, turbidity: 0.35, algae: 0.2, sunPower: 3.8 },
};
const presetBox = $('presets');
for (const name of Object.keys(PRESETS)) {
  const b = document.createElement('button');
  b.className = 'chip'; b.textContent = name;
  b.onclick = () => applyPreset(name);
  presetBox.appendChild(b);
}
// ------------------------------------------------------------------ sea fog
// A bank forms 220 m out and comes in on the sea breeze at 4 m/s (advection fog moves at the wind's speed). Inside
// the bank at first you can see about 130 m; once it has passed, it thickens around you down to the slider's
// visibility (3 / density: 300 m at 0, 27 m at 1). Clearing, it lifts into low cloud and thins, as a burn-off does.
const fog = { on: false, active: false, front: -220, rho: 0, lift: -10, travel: 0 };

function setFog(on) {
  if (on && !fog.active) { fog.front = -220; fog.rho = 0.023; fog.lift = -10; fog.travel = 0; }
  if (on) { fog.active = true; fog.lift = Math.min(fog.lift, -10); }
  fog.on = on;
  $('fogBtn').textContent = on ? 'Clear the fog' : 'Roll in sea fog';
}
function fogStep(dt) {
  if (!fog.active) return;
  fog.travel += 4 * dt;
  if (fog.on) {
    fog.front = Math.min(fog.front + 4 * dt, 400);
    const pos = camBasis(camS).pos, camD = -pos[0] * 0.3714 + pos[2] * 0.9285, inside = fog.front > Math.min(camD, 21) + 30;
    const rhoMax = 0.01 + 0.1 * params.fogThick;
    fog.rho += ((inside ? rhoMax : Math.min(0.023, rhoMax)) - fog.rho) * (1 - Math.exp(-dt / 12));
  } else {
    fog.lift += 0.8 * dt;
    fog.rho *= Math.exp(-dt / 14);
    if (fog.rho < 0.0006) fog.active = false;
  }
}
function applyPreset(name) {
  Object.assign(params, PRESETS[name]);
  for (const k in PRESETS[name]) sliderSync[k]?.();
  presetBox.querySelectorAll('.chip').forEach((c) => c.classList.toggle('on', c.textContent === name));
  setFog(!!PRESETS[name].fogOn);
  // a preset is the plain sky again, off the dated sunset's weather
  { const d = structuredClone(ATM_DEFAULT); Object.assign(atm, d); atm.dirty = true; ae.snap = 3; }
  params.doy = 227; if (PRESETS[name].clouds === undefined) { params.clouds = 0.05; sliderSync.clouds?.(); }
  sunset.playing = false; params.dayRate = 0; sliderSync.dayRate?.();
  $('sunName').textContent = 'Choose a day';
}
$('resetCam').onclick = () => Object.assign(cam, camDefault);
$('fogBtn').onclick = () => setFog(!fog.on);
// ------------------------------------------------------------------ the day's sunset
// sunset.js decides the weather from the date; here it goes into the atmosphere, the cloud layers and the sea.
const sunset = { day: 0, p: null, playing: false };
function sunElevTime(el, doy) {   // solar hour, afternoon, at which the sun stands at this elevation
  const was = params.doy; params.doy = doy;
  let lo = 12, hi = 24;
  for (let i = 0; i < 40; i++) { const m = (lo + hi) / 2; if (Math.asin(skyState(m).sunTrue[1]) * 57.2958 > el) lo = m; else hi = m; }
  params.doy = was;
  return lo;
}
function setSunsetDay(d, startEl = 7, play = true) {
  const p = window.LJSunset.dayParams(d);
  sunset.day = d; sunset.p = p;
  ae.snap = 3;
  Object.assign(atm, { aod: p.aod, alpha: p.alpha, saod: p.saod, smokeAod: p.smoke, smokeZ: p.smokeZ, smokeTh: 1.6, zi: Math.max(p.inv, 0.25), seed: p.seed, gapKm: p.gap, windX: p.windX, dirty: true });
  atm.low.cover = p.low; atm.low.base = p.base; atm.low.top = p.base + Math.max(p.inv * 0.55, 0.18); atm.low.tau = p.lowTau;
  Object.assign(atm.mid, { cover: p.mid, h: p.midH, tau: p.midTau, sheet: p.midSheet });
  Object.assign(atm.high, { cover: p.high, h: p.highH, tau: p.highTau, angle: p.highAngle });
  params.doy = p.doy;
  params.clouds = 0.02;   // the ground's own passing shade: the layers above dim the sun through sunVeil
  params.swellH = Math.min(1.3, 0.55 * p.hs); params.swellT = Math.max(8, p.tp); params.swellDir = Math.max(-14, Math.min(14, (235 - p.mwd) * 0.33));
  params.wind = Math.min(1.4, p.wind * 0.22);
  for (const k of ['clouds', 'swellH', 'swellT', 'swellDir', 'wind']) sliderSync[k]?.();
  setFog(!!p.fog);
  params.time = sunElevTime(startEl, p.doy);
  sliderSync.time?.();
  sunset.playing = play;
  params.dayRate = play ? 1.8 : 0;
  sliderSync.dayRate?.();
  const dt = window.LJSunset.dateFromDay(d);
  $('sunDate').value = dt.toISOString().slice(0, 10);
  $('sunName').textContent = `${p.name} · ${p.tier}`;
  $('sunName').title = `Aerosol optical depth ${p.aod.toFixed(3)}. Cloud cover low ${Math.round(p.low * 100)}%, middle ${Math.round(p.mid * 100)}%, high ${Math.round(p.high * 100)}%.`;
}
function sunsetTick() {   // stop the clock once it is night
  if (!sunset.playing) return;
  const dep = -Math.asin(skyState(params.time).sunTrue[1]) * 57.2958;
  if (dep > 20 || params.time < 12) { sunset.playing = false; params.dayRate = 0; sliderSync.dayRate?.(); }
}
const sunView = () => { params.backdrop = 'sky'; sitDown(); cam.ty = 3.1; };
$('sunToday').onclick = () => { sunView(); setSunsetDay(window.LJSunset.dayInLaJolla()); };
$('sunAny').onclick = () => { sunView(); setSunsetDay(window.LJSunset.dayInLaJolla() - 1 - Math.floor(Math.random() * 3650)); };
$('sunDate').onchange = (e) => { const t = Date.parse(e.target.value); if (t) setSunsetDay(Math.floor(t / 864e5)); };
$('sitBtn').onclick = sitDown;
$('hidePanel').onclick = () => { document.body.classList.toggle('nopanel'); document.body.classList.remove('mpanel'); $('settingsBtn').setAttribute('aria-expanded', 'false'); };
// phones and narrow windows: the panel starts shut; the round Settings button opens and shuts it
$('settingsBtn').onclick = () => { const open = document.body.classList.toggle('mpanel'); $('settingsBtn').setAttribute('aria-expanded', String(open)); };

// ------------------------------------------------------------------ rocks
const rocks = [
  { x: 3.5, z: 20.2, s: 0.8, yaw: 0.4, shape: 0, yOff: 0.15 },
  { x: 8.2, z: 17.5, s: 1.0, yaw: 1.9, shape: 1, yOff: 0.18 },
  { x: 1.4, z: 15.5, s: 1.2, yaw: 0.8, shape: 2, yOff: 0.22 },   // (boulders sit bedded in the sand, not perched on it; this one inside the wall, so no cut face)
  { x: 9.8, z: 21.8, s: 0.5, yaw: 2.6, shape: 3, yOff: 0.05 },
  { x: 5.0, z: 13.0, s: 1.0, yaw: 4.0, shape: 1, yOff: 0.3 },
  { x: 11.9, z: 25.5, s: 0.85, yaw: 5.1, shape: 0, yOff: 0.0 },
];
if (SANDBOX) rocks.length = 0;
let rocksDirty = true;
let filmDirty = true;   // the runoff film map's geometry follows the rocks
function uploadRocks() {
  const d = new Float32Array(C.MAXR * 8);
  rocks.slice(0, C.MAXR).forEach((r, i) => {
    d.set([r.x, r.yOff, r.z, r.s, r.yaw, r.shape, 0, 0], i * 8);
  });
  device.queue.writeBuffer(B.rockIn, 0, d);
}
const ss = (a, b, x) => { const t = Math.min(Math.max((x - a) / (b - a), 0), 1); return t * t * (3 - 2 * t); };
const sandApprox = (z) => SANDBOX ? 0.6 : -1.8 + 0.5 * ss(0, 12, z) + 1.25 * ss(9, 22, z) + 0.85 * ss(20, 34, z) + 0.45 * ss(27, 32, z) + 0.12 * ss(32, 42, z);

// ------------------------------------------------------------------ giant kelp, grown by rule
// Each Macrocystis pyrifera plant is grown from its holdfast by the rules the real alga follows
// (Graham et al. 2007; Rodriguez et al. 2013; Kain 1982; Frieder et al. 2022 MAG model):
//  - fronds start from split blades at the base all the time, so a plant carries fronds of every age;
//    standing frond ages follow the measured survival curve, exp(-(age/115 d)^3.1);
//  - a frond lengthens ~15 cm/day (real) from 1 m; its tip, the scimitar blade, splits off a new blade
//    with a gas float about once a day; the stipe between blades keeps lengthening for ~8 days
//    (crowded at the tip, evenly spaced lower down);
//  - a blade grows to full size in ~25 days, erodes from the tip later and drops off at 70-90 days,
//    leaving the lower stipe bare; the lowest 2-3 blades have no float;
//  - at ~1.5x the water depth a frond stops with a final blade; everything past the depth lies on the
//    surface, so each plant's old fronds make a floating canopy (the physics streams it down-current);
//  - forked reproductive blades (sporophylls) ring the holdfast.
// Diorama scale: lengths x0.1 (15 m of water -> 1.5 m); blades larger (~x0.5) so they stay readable.
function mulberry32(a) {
  return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
const KELP_GROW = {
  scale: 0.1,                 // diorama metres per real metre
  // layout: a Thomas cluster process (Reed et al.: spores settle mostly within metres of the parent, so
  // plants grow in patches with gaps; patches stretch alongshore with the currents)
  patches: 5, perPatch: 4, sigma: 1.0, minGap: 0.45, juveniles: 8, juvGap: 1.5,
  frondsMedian: 8, frondsMax: 13, // fronds per plant (log-normal; real median ~10, up to 100s)
  life: 115, lifeK: 3.1,      // frond survival (days, Weibull shape)
  elong: [0.15, 0.05],        // real m/day: mean, spread
  cap: 1.5,                   // fronds stop at this multiple of the depth
  blades: 30,                 // rendered blades per frond, at most
  internodeT: 8,              // days a stipe segment keeps lengthening
  bladeLen: [0.2, 0.32],      // full blade length (diorama m: real 50-80 cm scaled by ~sqrt of the length scale)
  bladeGrowT: 25, bladeShed: [70, 90],   // days
  sporophylls: [5, 9],
  // (the grower's own lengths, here so the map test can give it real ones: kelp_grow.js)
  bladeSpacing: 0.055, seg: 0.11, basal: [0.06, 0.06], hold: [0.045, 0.035], holdJuv: [0.02, 0.01], stub: [0.06, 0.004], stubJuv: [0.02, 0.003], youngFronds: 2,
  stipeR: [0.004, 0.0018], sporoAt: [0.02, 0.04], sporoLen: [0.08, 0.07], sporoW: [0.022, 0.01], apical: [0.1, 0.04], bladeMin: 0.04, bladeSkip: 0.035, bladeCap: 0.6, bladeW0: 0.004,
};
let kelpPlants = [], kelpFr = null, kelpBl = null;
function growKelpForest(seed = 20261029) {
  const r = mulberry32(seed), G = KELP_GROW, rr = (a) => a[0] + (a[1] - a[0]) * r();
  const gauss = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(6.2832 * r());
  const fr = new Float32Array(C.KNF * 12), bl = new Float32Array(C.KNB * 8);
  const poisson = (m) => { const L = Math.exp(-m); let k = 0, p = 1; do { k++; p *= r(); } while (p > L); return k - 1; };
  // where a holdfast can be: inside the forest and deep enough even at low tide
  const okSite = (x, z) => x > 0.6 && x < C.W - 0.6 && z > 0.5 && z < 10.6 && sandApprox(z) <= -0.9;
  const plants = [];
  const clear = (x, z, d) => plants.every((p) => Math.hypot(p.x - x, p.z - z) >= d);
  // patches: centres scattered over the bed, kept more where the depth suits kelp (it thins toward the
  // shallow edge) and less at the ends of the forest
  for (let tries = 0, made = 0; made < G.patches && tries < 400; tries++) {
    const cx = 0.8 + r() * (C.W - 1.6), cz = 0.7 + r() * 9.8;
    const fit = Math.min(1, Math.max(0, (-sandApprox(cz) - 0.9) / 0.5)) * (cx < 2 || cx > C.W - 2 ? 0.6 : 1);
    if (r() > fit) continue;
    made++;
    const n = Math.max(2, poisson(G.perPatch));
    for (let k = 0, t2 = 0; k < n && t2 < 80; t2++) {
      // spread round the centre, half again as far alongshore (x) as across
      const x = cx + gauss() * G.sigma * 1.5, z = cz + gauss() * G.sigma;
      if (!okSite(x, z) || !clear(x, z, G.minGap)) continue;
      plants.push({ x, z, rank: r() }); k++;
      // now and then two holdfasts grow fused together
      if (r() < 0.1) {
        const a = r() * 6.2832, d = 0.15 + 0.15 * r(), x2 = x + Math.cos(a) * d, z2 = z + Math.sin(a) * d;
        if (okSite(x2, z2)) plants.push({ x: x2, z: z2, rank: r() });
      }
    }
  }
  // juveniles wait in the gaps, away from adults (they only grow on where the canopy is thin)
  for (let tries = 0, j = 0; j < G.juveniles && tries < 600; tries++) {
    const x = 0.8 + r() * (C.W - 1.6), z = 0.7 + r() * 9.8;
    if (!okSite(x, z) || !clear(x, z, G.juvGap)) continue;
    plants.push({ x, z, rank: r(), juv: true }); j++;
  }
  const out = { fr, nf: 0, nb: 0, addFrond: (rec) => { fr.set(rec, out.nf * 12); return out.nf++; }, addBlade: (rec) => { if (out.nb < C.KNB) { bl.set(rec, out.nb * 8); out.nb++; return 1; } return 0; } };
  // one plant at a time, by the grower the map test also uses (kelp_grow.js); the same stream of r() as before
  for (const pl of plants) growPlant(r, pl, G, C, out, -sandApprox(pl.z) / G.scale);
  // sea floor debris: loose pieces of drift kelp (kind 3) in the blade slots after the fronds', moved along the
  // bed by kelpBuild (driftPiece); the Sea floor debris slider says how many are out. Sizes skew small.
  const nbForest = out.nb;
  for (let i = 0; i < DRIFT_MAX && out.nb < C.KNB; i++) {
    const len = 0.06 + 0.3 * r() * r();
    out.addBlade([i, 0, len, len * (0.09 + 0.05 * r()) + 0.004, 0.75 + 0.45 * r(), r() * 6.2832, 0.55 + 0.45 * r(), 3]);
  }
  kelpPlants = plants; kelpFr = fr; kelpBl = bl;
  device.queue.writeBuffer(B.kfd, 0, fr);
  device.queue.writeBuffer(B.kfd, (C.KNF * 3 + C.KNF * C.KMAXN * 3) * 16, bl);
  return { plants: plants.length, fronds: out.nf, blades: nbForest, driftPieces: out.nb - nbForest };
}
const kelpStats = growKelpForest();

// ------------------------------------------------------------------ a kelp leaf in the hand
// Pick a leaf, pull it: the frond comes with it until it is taut, then the leaf stretches. Tug too hard and it tears
// off and drifts as a piece of its own (kelpBuild's tornPiece). Nothing here runs unless the tool is in use: the
// blade poses are copied back at most 5 times a second while a leaf could be picked, and only the held leaf's anchor
// (16 bytes) is read back while one is held.
const LEAF_BS = (C.KNF * 3 + C.KNF * C.KMAXN * 3) * 16, LEAF_POSE = LEAF_BS + C.KNB * 2 * 16, LEAF_GR = LEAF_POSE + C.KNB * 5 * 16;
const leaf = { snap: null, snapRb: null, snapBusy: false, snapAt: -1e9, hover: -1, held: -1, free: false, target: [0, 0, 0], plane: null, f: -1, fi: 0, glen: 0.1, limit: 0.1, tension: 0, over: 0,
  poseRb: null, poseBusy: false, gr: new Float32Array(12), dirty: true, torn: 0, pickMs: 0, snapMs: 0, snaps: 0 };
function leafEyeUnder() { const p = camBasis(camS).pos; return inBox(p) && p[1] < tideNow; }
const leafWanted = () => tool === 'leaf' || (tool === 'auto' && leafEyeUnder());
function leafSnapshot(now) {
  if (leaf.snapBusy || now - leaf.snapAt < 200 || !leafWanted()) return;
  const size = C.KNB * 80;
  if (!leaf.snapRb) { leaf.snapRb = device.createBuffer({ size, usage: SU.COPY_DST | SU.MAP_READ }); leaf.snap = new Float32Array(C.KNB * 20); }
  leaf.snapBusy = true; leaf.snapAt = now;
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(B.kfd, LEAF_POSE, leaf.snapRb, 0, size);
  device.queue.submit([enc.finish()]);
  leaf.snapRb.mapAsync(GPUMapMode.READ).then(() => {
    const t0 = performance.now();
    leaf.snap.set(new Float32Array(leaf.snapRb.getMappedRange()));
    leaf.snapRb.unmap();
    leaf.snapMs = performance.now() - t0; leaf.snaps++; leaf.snapBusy = false;
  }).catch(() => { leaf.snapBusy = false; });
}
// the ray in the water: a view from above bends at the surface (flat at the tide: close enough to pick a leaf)
function leafRay(ray) {
  if (ray.ro[1] <= tideNow || ray.rd[1] >= 0) return ray;
  const t = (tideNow - ray.ro[1]) / ray.rd[1], e = 1 / 1.333, c = -ray.rd[1], k = 1 - e * e * (1 - c * c);
  return { ro: ray.ro.map((v, i) => v + ray.rd[i] * t), rd: [e * ray.rd[0], e * ray.rd[1] + (e * c - Math.sqrt(k)), e * ray.rd[2]] };
}
// nearest leaf along the ray: closest approach to each blade's axis, in the blade's own width plus a pixel margin
function pickLeaf(ray0, slack = 1) {
  const s = leaf.snap;
  if (!s || leaf.snaps === 0 || CLEAN.on || (params.kelpForest <= 0 && params.debris <= 0)) return null;
  const t0 = performance.now(), { ro: o, rd: d } = leafRay(ray0);
  let best = null, bestT = 1e9;
  for (let b = 0; b < C.KNB; b++) {
    const q = b * 20, L = s[q + 3];
    if (!(L > 0)) continue;
    if (kelpBl[b * 8 + 7] < 3 && kelpFr[kelpBl[b * 8] * 12 + 7] >= params.kelpForest) continue;
    const ax = s[q] - o[0], ay = s[q + 1] - o[1], az = s[q + 2] - o[2], ux = s[q + 4], uy = s[q + 5], uz = s[q + 6], W = s[q + 7];
    const m = L * 0.5, cx = ax + ux * m, cy = ay + uy * m, cz = az + uz * m, tc = cx * d[0] + cy * d[1] + cz * d[2];
    if (tc <= 0 || tc > bestT + 1) continue;
    const reach = m + (W + 0.05 + tc * 0.006) * slack;
    if (cx * cx + cy * cy + cz * cz - tc * tc > reach * reach) continue;
    const bu = d[0] * ux + d[1] * uy + d[2] * uz, dw = -(d[0] * ax + d[1] * ay + d[2] * az), uw = -(ux * ax + uy * ay + uz * az), den = 1 - bu * bu;
    const sv = Math.max(0, Math.min(L, den > 1e-5 ? (uw - bu * dw) / den : 0)), t = bu * sv - dw;
    if (t <= 0 || t >= bestT) continue;
    const px = t * d[0] - (ax + ux * sv), py = t * d[1] - (ay + uy * sv), pz = t * d[2] - (az + uz * sv), tol = (W * 1.3 + Math.max(0.012, t * 0.004)) * slack;
    if (px * px + py * py + pz * pz > tol * tol) continue;
    best = { b, s: sv, t, point: [o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t] }; bestT = t;
  }
  leaf.pickMs = performance.now() - t0;
  return best;
}
function leafSetHover(b) { if (leaf.hover !== b) { leaf.hover = b; leaf.dirty = true; } }
function leafSetKind4(b) {
  device.queue.writeBuffer(B.kfd, LEAF_BS + (b * 2 + 1) * 16 + 12, new Float32Array([4]));
  device.queue.writeBuffer(B.kfd, LEAF_POSE + (b * 5 + 3) * 16, new Float32Array([0, 0, 0, 3]));   // (at rest: this slot held its axis)
  kelpBl[b * 8 + 7] = 4;
}
function leafGrab(hit) {
  const b = hit.b, L = kelpBl[b * 8 + 2], kind = kelpBl[b * 8 + 7];
  leaf.readAt = 0; leaf.held = b; leaf.hover = -1; leaf.free = kind >= 3; leaf.tension = 0; leaf.over = 0;
  leaf.glen = Math.max(0.3, Math.min(1, hit.s / L)) * L;
  leaf.limit = 0.5 * leaf.glen + 0.08;
  if (kind === 3) leafSetKind4(b);   // a drift piece off the bed: on its own from now on
  if (!leaf.free) {
    const f = kelpBl[b * 8], seg = kelpFr[f * 12 + 2], n = Math.min(kelpFr[f * 12 + 3], C.KMAXN);
    leaf.f = f; leaf.fi = Math.max(0, Math.min(n - 1 - 1e-3, kelpBl[b * 8 + 1] / seg));
  } else leaf.f = -1;
  leaf.target = hit.point.slice();
  leaf.plane = { p: hit.point.slice(), n: camBasis(camS).fwd };
  leaf.dirty = true;
  canvas.style.cursor = 'grabbing';
}
function leafDrag(ray0) {
  const { ro, rd } = leafRay(ray0), { p, n } = leaf.plane;
  const den = rd[0] * n[0] + rd[1] * n[1] + rd[2] * n[2];
  if (Math.abs(den) < 0.05) return;
  const t = ((p[0] - ro[0]) * n[0] + (p[1] - ro[1]) * n[1] + (p[2] - ro[2]) * n[2]) / den;
  if (t <= 0) return;
  const x = Math.max(0.3, Math.min(C.W - 0.3, ro[0] + rd[0] * t)), z = Math.max(0.3, Math.min(11.7, ro[2] + rd[2] * t));
  leaf.target = [x, Math.max(sandApprox(z) + 0.015, Math.min(tideNow + 0.02, ro[1] + rd[1] * t)), z];
}
function leafRelease() { leaf.held = -1; leaf.f = -1; leaf.tension = 0; leaf.dirty = true; $('leafBar').style.display = 'none'; }
function leafTear() {
  leafSetKind4(leaf.held);
  leaf.free = true; leaf.f = -1; leaf.tension = 0; leaf.dirty = true; leaf.torn++;
  $('leafBar').style.display = 'none';
  const l = listen(leaf.target[0], leaf.target[1], leaf.target[2]);
  if (audio.ctx && audio.enabled) audio.burst({ pan: l.pan, dur: 0.14, lp: 1600, hp: 300, gain: 0.22 });
}
// once a frame, before the kelp kernels run: what the hand is doing goes in the kelp buffer (only when it changed)
function leafFrame(now) {
  leafSnapshot(now);
  if (leaf.hover >= 0 && (!leafWanted() || photo.on)) leafSetHover(-1);
  if (leaf.held < 0 && !leaf.dirty) return;
  const g = leaf.gr;
  g[0] = leaf.target[0]; g[1] = leaf.target[1]; g[2] = leaf.target[2]; g[3] = leaf.held + 1;
  g[4] = leaf.f; g[5] = leaf.fi; g[6] = leaf.glen; g[7] = leaf.tension;
  g[8] = leaf.hover + 1;
  device.queue.writeBuffer(B.kfd, LEAF_GR, g);
  leaf.dirty = false;
}
// after the frame is submitted: how far the held leaf's anchor is from the hand sets its tension
function leafAfterFrame(dt) {
  if (leaf.held < 0 || leaf.free || leaf.poseBusy || paused || params.speed <= 0) return;
  if (!leaf.poseRb) leaf.poseRb = device.createBuffer({ size: 16, usage: SU.COPY_DST | SU.MAP_READ });
  leaf.poseBusy = true;
  const b = leaf.held, enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(B.kfd, LEAF_POSE + b * 80, leaf.poseRb, 0, 16);
  device.queue.submit([enc.finish()]);
  leaf.poseRb.mapAsync(GPUMapMode.READ).then(() => {
    const nowMs = performance.now(), el = Math.min(0.2, (nowMs - (leaf.readAt || nowMs - dt * 1000)) / 1000) * params.speed;
    leaf.readAt = nowMs;
    const a = new Float32Array(leaf.poseRb.getMappedRange()).slice(0, 3);
    leaf.poseRb.unmap(); leaf.poseBusy = false;
    if (leaf.held !== b || leaf.free) return;
    const T = leaf.target;
    leaf.over = Math.hypot(T[0] - a[0], T[1] - a[1], T[2] - a[2]) - leaf.glen;
    leaf.tension += (Math.max(0, leaf.over) / leaf.limit - leaf.tension) * (1 - Math.exp(-el / 0.04));
    const bar = $('leafBar');
    bar.style.display = leaf.tension > 0.02 ? 'block' : 'none';
    bar.firstChild.style.width = `${Math.min(100, leaf.tension * 100)}%`;
    bar.firstChild.style.background = leaf.tension > 0.7 ? '#e34948' : '#eda100';
    if (leaf.tension >= 1) leafTear();
  }).catch((err) => { leaf.poseBusy = false; console.error('leaf tension readback', err); });
}

// ------------------------------------------------------------------ props, crab, birds
const life = makeLife(C, {
  sandApprox, tide: () => tideNow, rocks: () => rocks, audio, listen, extras: () => params.extras, time: () => params.time,
  camPos: () => camBasis(camS).pos,
});
const ropes = makeRopes(C, { sandApprox, rocks: () => rocks });
const propData = new Float32Array(16 * 16);
const bodyData = new Float32Array(16 * 12);
const bakedSig = new Array(16).fill('');
const birdData = new Float32Array(16 * 8);
const pqData = new Float32Array(256 * 4);
const pRB = device.createBuffer({ size: 256 * 32, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
let pBusy = false;
// The last probe slot belongs to the camera: its surface height drives the eye-under-water test in frame().
// life.queries() is cut to slots 0-127; ropes.queries(128) fills 128-223 at most (MAXROPE 4 x N 24 nodes).
const CAM_PQ = 255;
let camEta = null;
// Probes come back a few frames late. Keep the last two samples and carry each surface height forward to the
// simulation time of the frame being drawn. Heights only, and only where both samples are wet and the query point
// did not jump (a prop moved, or the slots shifted when one was added or removed). Clamped: at a bore front the
// rate is steep for one sample and then stops, so an unlimited forecast would overshoot the crest.
const pqS = { a: null, b: null, qa: null, qb: null, ta: 0, tb: 0, out: new Float32Array(256 * 8) };
function probeSample(pr, q, t) {
  if (pqS.b && t > pqS.tb + 1e-5) { pqS.a = pqS.b; pqS.qa = pqS.qb; pqS.ta = pqS.tb; }
  pqS.b = pr; pqS.qb = q; pqS.tb = t;
  pqS.out.set(pr);
}
function probeExtrapolate(t) {
  const { a, b, qa, qb, out } = pqS;
  if (!b) return;
  out.set(b);
  const span = pqS.tb - pqS.ta, age = Math.min(t - pqS.tb, 0.15);
  if (!a || span < 1e-4 || age <= 0) return;
  for (let i = 0; i < CAM_PQ; i++) {
    const o = i * 8;
    if (!(a[o + 1] > 0.002 && b[o + 1] > 0.002)) continue;
    const dx = qb[i * 4] - qa[i * 4], dz = qb[i * 4 + 1] - qa[i * 4 + 1];
    if (dx * dx + dz * dz > 0.25) continue;
    const de = (b[o] - a[o]) / span * age;
    if (Number.isFinite(de)) out[o] = b[o] + Math.max(-0.15, Math.min(0.15, de));
  }
}

// "+ Add" menu
const ADD_ITEMS = [['rock', 'Rock'], ['kelp', 'Giant kelp'], ...Object.entries(life.TYPES).filter(([, T]) => !T.creature).map(([k, T]) => [k, T.label])];
let placeKind = null;
function buildAddMenu() {
  const m = $('addMenu');
  m.innerHTML = '';
  for (const [k, label] of ADD_ITEMS) {
    const b = document.createElement('button');
    const max = k === 'rock' ? C.MAXR : k === 'kelp' ? ropes.MAXROPE : life.TYPES[k].max;
    const n = k === 'rock' ? rocks.length : k === 'kelp' ? ropes.count() : life.count(k);
    b.innerHTML = `${label}<kbd>${n}/${max}</kbd>`;
    b.disabled = k === 'rock' ? rocks.length >= C.MAXR : k === 'kelp' ? !ropes.canAdd() : !life.canAdd(k);
    b.onclick = () => { placeKind = k; setTool('place'); m.classList.remove('open'); };
    m.appendChild(b);
  }
}
function toggleAddMenu() { buildAddMenu(); $('addMenu').classList.toggle('open'); }
$('addBtn').onclick = toggleAddMenu;
addHTML('play', `<h3>Wildlife & toys</h3>
  <div class="toggles"><label><input type="checkbox" id="tExtras"> Extras: toys, crab, sea life, birds</label></div>
  <div class="btnrow"><button id="callPelicans">Call the pelicans</button><button id="callGull">Seagull flyover</button></div>`);
function setExtras(on) {
  params.extras = on;
  $('tExtras').checked = on;
  if (on && life.props.length === 0) {
    life.add('crab', 4.5, 27.5);
    life.add('duck', 5.2, 19.0); life.add('duck', 5.6, 18.6); life.add('duck', 4.9, 18.4);
    life.add('ring', 8.5, 20.0);
  }
  if (!on) life.props.splice(0, life.props.length);
}
$('tExtras').onchange = (e) => setExtras(e.target.checked);
$('callPelicans').onclick = () => life.spawnPelicans();
$('callGull').onclick = () => life.spawnGull();

// ------------------------------------------------------------------ camera
const camDefault = SANDBOX ? { yaw: -0.5, pitch: 0.62, dist: 7, tx: 6.0, ty: 0.6, tz: 22.0 } : { yaw: -0.55, pitch: 0.55, dist: 42, tx: 6.0, ty: -0.3, tz: 21.0 };
// sitting on the dry berm (eye ~0.85 m above the sand at z = 35), looking out over the surf
const camSit = { yaw: 0.12, pitch: 0.075, dist: 15, tx: 4.2, ty: 1.0, tz: 20.1 };
const cloudOff = [0, 0];
// eye inside the diorama at beach level (sitting, or zoomed down onto the sand): the sky and clouds
// come in and the beach and surf continue past the side walls (mirrored), so the cut edges don't show
// and it reads as a real beach. From outside, the diorama stands on the black stage.
const worldView = (p) => p[0] > 0 && p[0] < C.W && p[2] > 0 && p[2] < C.L && p[1] < 6;
function sitDown() { Object.assign(cam, camSit); }
const cam = { ...camDefault };
const camS = { ...camDefault };
const fov = 40 * Math.PI / 180;
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => { const l = Math.hypot(a[0], a[1], a[2]); return [a[0] / l, a[1] / l, a[2] / l]; };
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
function camBasis(c) {
  const pos = [c.tx + c.dist * Math.cos(c.pitch) * Math.sin(c.yaw), c.ty + c.dist * Math.sin(c.pitch), c.tz + c.dist * Math.cos(c.pitch) * Math.cos(c.yaw)];
  const fwd = norm(sub([c.tx, c.ty, c.tz], pos));
  const right = norm(cross(fwd, [0, 1, 0]));
  const up = cross(right, fwd);
  return { pos, fwd, right, up };
}
function mouseRay(ev) {
  const r = canvas.getBoundingClientRect();
  const nx = ((ev.clientX - r.left) / r.width) * 2 - 1;
  const ny = ((ev.clientY - r.top) / r.height) * 2 - 1;
  const { pos, fwd, right, up } = camBasis(camS);
  const tf = Math.tan(fov / 2), asp = r.width / r.height;
  const rd = norm([0, 1, 2].map((i) => fwd[i] + right[i] * nx * tf * asp - up[i] * ny * tf));
  return { ro: pos, rd };
}
function planeHit(ray, y) {
  if (Math.abs(ray.rd[1]) < 1e-4) return null;
  const t = (y - ray.ro[1]) / ray.rd[1];
  if (t <= 0) return null;
  return [ray.ro[0] + ray.rd[0] * t, y, ray.ro[2] + ray.rd[2] * t];
}
// ray vs the beach profile (bisection on the smooth bathymetry curve)
function sandHit(ray) {
  const f = (t) => ray.ro[1] + ray.rd[1] * t - sandApprox(ray.ro[2] + ray.rd[2] * t);
  let a = 0, b = 0.5;
  for (let i = 0; i < 400 && f(b) > 0; i++) { a = b; b += 0.25; }
  if (f(b) > 0) return null;
  for (let i = 0; i < 30; i++) { const m = 0.5 * (a + b); if (f(m) > 0) a = m; else b = m; }
  const p = [ray.ro[0] + ray.rd[0] * b, 0, ray.ro[2] + ray.rd[2] * b];
  return p[0] > 0 && p[0] < C.W && p[2] > 0 && p[2] < C.L ? p : null;
}
function pickRock(ray) {
  let best = -1, bt = 1e9;
  rocks.forEach((r, i) => {
    const c = [r.x, sandApprox(r.z) + r.yOff * r.s, r.z];
    const oc = sub(ray.ro, c);
    const b = dot(oc, ray.rd);
    const cc = dot(oc, oc) - (r.s * 0.9) ** 2;
    const disc = b * b - cc;
    if (disc < 0) return;
    const t = -b - Math.sqrt(disc);
    if (t > 0 && t < bt) { bt = t; best = i; }
  });
  return best;
}

// ------------------------------------------------------------------ input
const canvas = $('c');
const ctx = canvas.getContext('webgpu');
ctx.configure({ device, format, alphaMode: 'opaque' });
let drag = null;
let pendingSplash = null;
let pendingStir = null;
let hoverRock = -1;
let lastSplashT = 0;
const inBox = (p) => p && p[0] > 0 && p[0] < C.W && p[2] > 0 && p[2] < C.L;
// What is under the cursor? Rocks first, then water (if the still-water plane lies above the sand there), then sand.
function classify(ray, press = false) {
  const kp = ropes.pick(ray);
  if (kp) return { kind: 'kelp', ...kp };
  const pi = life.pick(ray);
  if (pi >= 0) return { kind: 'prop', i: pi };
  // a diver's hand reaches the leaves in front of it (from above, a click on the water stays a splash)
  if (leafEyeUnder()) { const h = pickLeaf(ray, press ? 2.5 : 1); if (h) return { kind: 'leaf', hit: h }; }
  const ri = pickRock(ray);
  if (ri >= 0) return { kind: 'rock', i: ri };
  const wp = planeHit(ray, tideNow);
  if (wp && inBox(wp) && sandApprox(wp[2]) < tideNow - 0.02) return { kind: 'water', p: wp };
  const sp = sandHit(ray);
  if (sp) return { kind: 'sand', p: sp };
  return { kind: 'none' };
}
let hover = { kind: 'none', x: 0, z: 0 };
const CURSOR = { leaf: 'grab', rock: 'grab', prop: 'grab', kelp: 'grab', water: 'pointer', sand: 'crosshair', none: 'grab' };
function bucketSpot(ray) {
  const wp = planeHit(ray, tideNow), sp = sandHit(ray);
  if (wp && inBox(wp) && sandApprox(wp[2]) < tideNow - 0.02) return [wp[0], tideNow, wp[2]];
  return sp ? [sp[0], sandApprox(sp[2]), sp[2]] : null;
}
function updateHover(ray) {
  if (tool === 'leaf') {
    const h = pickLeaf(ray);
    leafSetHover(h ? h.b : -1);
    hoverRock = -1; hover = { kind: 'none', x: 0, z: 0 };
    canvas.style.cursor = h ? 'grab' : 'crosshair';
    return;
  }
  if (tool === 'pour' || tool === 'sand') { pourAt = bucketSpot(ray); canvas.style.cursor = pourAt ? 'none' : 'not-allowed'; return; }
  let c = { kind: 'none' };
  if (tool === 'auto') c = classify(ray);
  else if (tool === 'place') {
    const wp = planeHit(ray, tideNow), sp = sandHit(ray);
    c = wp && inBox(wp) && sandApprox(wp[2]) < tideNow - 0.02 ? { kind: 'water', p: wp } : sp ? { kind: 'sand', p: sp } : c;
    hoverRock = -1;
    hover = { kind: c.kind, x: c.p ? c.p[0] : 0, z: c.p ? c.p[2] : 0 };
    canvas.style.cursor = c.kind === 'none' ? 'not-allowed' : 'copy';
    return;
  }
  else if (tool === 'move') { const i = pickRock(ray); c = i >= 0 ? { kind: 'rock', i } : c; }
  else if (tool === 'draw') { const p = sandHit(ray); c = p ? { kind: 'sand', p } : c; }
  else if (tool === 'splash' || tool === 'stir') { const p = planeHit(ray, tideNow); c = inBox(p) ? { kind: 'water', p } : c; }
  leafSetHover(c.kind === 'leaf' ? c.hit.b : -1);
  hoverRock = c.kind === 'rock' ? c.i : c.kind === 'prop' ? C.MAXR + c.i : -1;
  hover = { kind: c.kind, x: c.p ? c.p[0] : 0, z: c.p ? c.p[2] : 0 };
  canvas.style.cursor = tool === 'orbit' ? 'grab' : CURSOR[c.kind];
}
function beginMoveRock(ray, i) {
  drag.mode = 'move';
  drag.rock = i;
  const r = rocks[i];
  drag.planeY = sandApprox(r.z) + r.yOff * r.s;
  const p = planeHit(ray, drag.planeY);
  drag.off = p ? [r.x - p[0], r.z - p[2]] : [0, 0];
  canvas.style.cursor = 'grabbing';
}
canvas.addEventListener('contextmenu', (e) => e.preventDefault());
canvas.addEventListener('pointerleave', () => { if (!drag) { hover = { kind: 'none', x: 0, z: 0 }; leafSetHover(-1); } });
canvas.addEventListener('pointerdown', (e) => {
  if (drag && drag.mode === 'leaf') leafRelease();   // (a second finger: the first lets go)
  canvas.setPointerCapture(e.pointerId);
  let mode = e.button === 2 ? 'orbit' : e.button === 1 ? 'pan' : tool;
  drag = { mode, x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY, rock: -1, last: null, t: performance.now() };
  const ray = mouseRay(e);
  if (mode === 'pour' || mode === 'sand') {
    pourAt = bucketSpot(ray); pouring = !!pourAt; drag.mode = 'pour';
    return;
  }
  if (mode === 'leaf') {
    const h = pickLeaf(ray, 2.5);   // (the copy of the poses it picks from can be 200 ms old, and the leaves sway)
    if (h) { drag.mode = 'leaf'; leafGrab(h); }
    else { drag.mode = 'orbit'; canvas.style.cursor = 'grabbing'; }
    return;
  }
  if (mode === 'place') {
    const wp = planeHit(ray, tideNow), sp = sandHit(ray);
    const p = wp && inBox(wp) && sandApprox(wp[2]) < tideNow - 0.02 ? wp : sp;
    if (p) {
      if (placeKind === 'rock') {
        if (rocks.length < C.MAXR) { rocks.push({ x: p[0], z: p[2], s: 0.5 + Math.random() * 0.5, yaw: Math.random() * 6.28, shape: (Math.random() * 4) | 0, yOff: 0.1 }); rocksDirty = true; }
      } else if (placeKind === 'kelp') {
        // dropped from about a metre up: it falls, tangles and settles (or floats if it lands in water)
        ropes.add(p[0], p[2], Math.max(tideNow, sandApprox(p[2])) + 1.0);
      } else life.add(placeKind, p[0], p[2]);
    }
    if (!e.shiftKey) setTool('auto');   // shift-click to keep placing
    drag = null;
    return;
  }
  if (mode === 'auto') {
    let c = classify(ray, true);
    if (c.kind === 'prop' && life.props[c.i].kind === 'crab') {
      const st = life.props[c.i].state;
      if (st === 'buried' || st === 'dig') c = { kind: 'sand' };   // dig the crab out
      else { life.startle(c.i); drag = null; return; }
    }
    if (c.kind === 'prop') {
      const pr = life.props[c.i];
      drag.mode = 'moveProp'; drag.prop = pr; pr.held = true;
      drag.planeY = pr.y;
      const p = planeHit(ray, drag.planeY);
      drag.off = p ? [pr.x - p[0], pr.z - p[2]] : [0, 0];
      drag.vel = [0, 0];
      canvas.style.cursor = 'grabbing';
      return;
    }
    if (c.kind === 'leaf') { drag.mode = 'leaf'; leafGrab(c.hit); return; }
    if (c.kind === 'kelp') {
      // lift the grabbed point a little and carry it on a level plane; let go to drop or throw
      ropes.grab(c.r, c.n);
      const nd = ropes.ropes[c.r].nodes[c.n];
      drag.mode = 'kelp'; drag.rope = c.r; drag.planeY = Math.max(nd.y, tideNow) + 0.4;
      const p = planeHit(ray, drag.planeY);
      if (p) ropes.moveHeld(c.r, p[0], drag.planeY, p[2]);
      canvas.style.cursor = 'grabbing';
      return;
    }
    if (c.kind === 'rock') { beginMoveRock(ray, c.i); return; }
    if (c.kind === 'water') { drag.mode = 'water'; drag.p = c.p; drag.last = c.p; return; }
    if (c.kind === 'sand') { drag.mode = mode = 'draw'; }
    else { drag.mode = 'orbit'; canvas.style.cursor = 'grabbing'; return; }
  }
  if (mode === 'splash') {
    const p = planeHit(ray, 0);
    if (inBox(p) && !paused) { pendingSplash = [p[0], p[2]]; hintDone('splash'); life.scare(p[0], p[2], 3.0, 1); }
    lastSplashT = performance.now();
  } else if (mode === 'stir') {
    drag.last = planeHit(ray, tideNow);
  } else if (mode === 'draw') {
    const p = sandHit(ray);
    strokeId++;
    if (p) { lastCarve = [p[0], p[2]]; pendingCarve = [p[0], p[2], p[0], p[2]]; }
  } else if (mode === 'move') {
    const i = pickRock(ray);
    if (i >= 0) beginMoveRock(ray, i);
  } else if (mode === 'add' && rocks.length < C.MAXR) {
    const p = planeHit(ray, sandApprox(9));
    if (p && p[0] > -0.5 && p[0] < C.W + 0.5 && p[2] > -0.5 && p[2] < C.L + 0.5) {
      rocks.push({ x: p[0], z: p[2], s: 0.35 + Math.random() * 0.4, yaw: Math.random() * 6.28, shape: (Math.random() * 4) | 0, yOff: -0.18 });
      rocksDirty = true;
    }
  }
});
canvas.addEventListener('pointermove', (e) => {
  const ray = mouseRay(e);
  if (!drag) { updateHover(ray); return; }
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  drag.x = e.clientX; drag.y = e.clientY;
  if (drag.mode === 'leaf') {
    leafDrag(ray);
    const bar = $('leafBar');
    bar.style.left = `${e.clientX - 24}px`; bar.style.top = `${e.clientY + 18}px`;
    return;
  }
  // a press on water becomes a stir once it moves; a still tap splashes on release
  if (drag.mode === 'water' && Math.hypot(e.clientX - drag.x0, e.clientY - drag.y0) > 6) drag.mode = 'stir';
  if (drag.mode === 'draw' || drag.mode === 'stir' || drag.mode === 'splash') updateHover(ray);
  if (drag.mode === 'orbit') {
    cam.yaw -= dx * 0.005;
    cam.pitch = Math.min(1.5, Math.max(-0.4, cam.pitch + dy * 0.005));
    if (Math.hypot(e.clientX - drag.x0, e.clientY - drag.y0) > 40) hintDone('orbit');
  } else if (drag.mode === 'pan') {
    const { right, up } = camBasis(cam);
    const k = cam.dist * 0.0012;
    cam.tx -= (right[0] * dx - up[0] * dy) * k;
    cam.ty += up[1] * dy * k;
    cam.tz -= (right[2] * dx - up[2] * dy) * k;
  } else if (drag.mode === 'splash') {
    const now = performance.now();
    if (now - lastSplashT > 110) {
      const p = planeHit(ray, 0);
      if (inBox(p) && !paused) { pendingSplash = [p[0], p[2]]; life.scare(p[0], p[2], 3.0, 1); }
      lastSplashT = now;
    }
  } else if (drag.mode === 'stir') {
    const p = planeHit(ray, tideNow);
    const now = performance.now();
    if (p && drag.last && inBox(p) && !paused) {
      const dt = Math.max((now - drag.t) / 1000, 1 / 240);
      const vx = (p[0] - drag.last[0]) / dt, vz = (p[2] - drag.last[2]) / dt;
      const cl = (v) => Math.max(-3, Math.min(3, v));
      pendingStir = [p[0], p[2], cl(vx) * 0.12, cl(vz) * 0.12];
      life.scare(p[0], p[2], 1.8, 0.6);
    }
    drag.last = p; drag.t = now;
  } else if (drag.mode === 'draw') {
    const p = sandHit(ray);
    if (p) {
      const from = pendingCarve ? [pendingCarve[0], pendingCarve[1]] : (lastCarve || [p[0], p[2]]);
      pendingCarve = [from[0], from[1], p[0], p[2]];
      lastCarve = [p[0], p[2]];
      if (Math.hypot(e.clientX - drag.x0, e.clientY - drag.y0) > 40) hintDone('dig');
    }   // a missed sample keeps lastCarve, so the next hit bridges the gap instead of starting a new dot
  } else if (drag.mode === 'pour') {
    pourAt = bucketSpot(ray) || pourAt;
  } else if (drag.mode === 'kelp') {
    const p = planeHit(ray, drag.planeY);
    if (p) ropes.moveHeld(drag.rope, Math.min(C.W + 1, Math.max(-1, p[0])), drag.planeY, Math.min(C.L + 1, Math.max(-1, p[2])));
  } else if (drag.mode === 'moveProp') {
    const p = planeHit(ray, drag.planeY);
    if (p) {
      const pr = drag.prop, now = performance.now();
      const nx = Math.min(C.W - 0.2, Math.max(0.2, p[0] + drag.off[0])), nz = Math.min(C.L - 0.2, Math.max(0.2, p[2] + drag.off[1]));
      const dt = Math.max((now - drag.t) / 1000, 1 / 240);
      drag.vel = [(nx - pr.x) / dt, (nz - pr.z) / dt];
      pr.x = nx; pr.z = nz; drag.t = now;
    }
  } else if (drag.mode === 'move' && drag.rock >= 0) {
    const p = planeHit(ray, drag.planeY);
    if (p) {
      const r = rocks[drag.rock];
      r.x = Math.min(C.W + 0.4, Math.max(-0.4, p[0] + drag.off[0]));
      r.z = Math.min(C.L + 0.4, Math.max(-0.4, p[2] + drag.off[1]));
      rocksDirty = true;
    }
  }
});
const endDrag = (e) => {
  if (drag && drag.mode === 'water' && e.type === 'pointerup' && !paused) { pendingSplash = [drag.p[0], drag.p[2]]; hintDone('splash'); life.scare(drag.p[0], drag.p[2], 3.0, 1); }
  if (drag && drag.mode === 'kelp') ropes.release(drag.rope);   // drops, or flies off with the throw
  if (drag && drag.mode === 'leaf') leafRelease();   // a torn leaf keeps the throw; an attached one springs back
  pouring = false;
  if (drag && drag.mode === 'moveProp') {   // let go: it keeps the throw velocity
    const cl = (v) => Math.max(-4, Math.min(4, v));
    drag.prop.vx = cl(drag.vel[0]); drag.prop.vz = cl(drag.vel[1]); drag.prop.held = false;
    life.scare(drag.prop.x, drag.prop.z, 2.5, 1);
  }
  drag = null;
  lastCarve = null;
  if (e.type === 'pointerup') updateHover(mouseRay(e));
};
canvas.addEventListener('pointerup', endDrag);
canvas.addEventListener('pointercancel', endDrag);
// a release outside the canvas (over the panel, off the window) must still end the drag, or a held
// dig / pour would carry on forever
window.addEventListener('pointerup', (e) => { if (drag && e.target !== canvas) endDrag(e); });
window.addEventListener('blur', () => { if (drag) endDrag({ type: 'blur' }); });
canvas.addEventListener('dblclick', (e) => {
  if (tool !== 'move' && tool !== 'auto') return;
  const kp = ropes.pick(mouseRay(e));
  if (kp) { ropes.remove(kp.r); return; }
  const pi = life.pick(mouseRay(e));
  if (pi >= 0) { life.remove(pi); hoverRock = -1; return; }
  const i = pickRock(mouseRay(e));
  if (i >= 0) { rocks.splice(i, 1); rocksDirty = true; hoverRock = -1; }
});
canvas.addEventListener('wheel', (e) => {
  e.preventDefault();
  cam.dist = Math.min(60, Math.max(2.5, cam.dist * Math.exp(e.deltaY * 0.001)));
}, { passive: false });
window.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT') return;
  if (e.key === 'u') { document.body.classList.toggle('film'); return; }
  if (photo.on) {
    if (e.key === 'Enter') photoCapture();
    if (e.key === 'Escape' || e.key === 'p') photoExit();
    return;
  }
  const map = { q: 'auto', o: 'orbit', s: 'splash', d: 'stir', r: 'move', f: 'draw', g: 'pour', v: 'sand', l: 'leaf' };
  // brush size for digging and pouring sand: [ smaller, ] bigger
  if (e.key === '[' || e.key === ']') setBrush(BRUSHES[Math.max(0, Math.min(BRUSHES.length - 1, brushIdx() + (e.key === ']' ? 1 : -1)))]);
  if (map[e.key]) setTool(map[e.key]);
  if (e.key === 'a') toggleAddMenu();
  if (e.key === 'Escape') { $('addMenu').classList.remove('open'); if (tool === 'place') setTool('auto'); }
  if (e.key === ' ') { e.preventDefault(); $('pause').click(); }
  if (e.key === 'h') $('hidePanel').click();
  if (e.key === 'w') rogue();
  if (e.key === 'p') photoEnter();
  if (e.key === 'b') sitDown();
  if (e.key === 'i') document.body.classList.toggle('stats');
});

// ------------------------------------------------------------------ render targets
let traceW = 0, traceH = 0, hdr, depthT, taaT = [], G2, bloomT = [], bloomQ = [1, 1], bloomS = [1, 1];
let hdrA, uwA, uwB;   // two-pass scene: the air kernel's colour and its hand-over of the view into the water
// dynamic resolution and frame pacing (see the end of frame())
let dynScale = 1, dynT = 0, pace2 = false, paceTick = 0;
const mob = { t: 0, ft: 16.7, slow: 0, fast: 0, showUntil: 10000, taps: [], el: null };   // phones: smoothed frame time (ms), how long slow / fast, the readout
const MOB_STEPS = 6;   // phones: at most 6 shallow-water substeps a frame (~16 ms there, was 30 = ~79 ms); the step itself (DT) is unchanged, so waves run slower than real time instead of the frame stalling
const DRAW_CATS = ['trace', 'water view', 'sky view', 'fog', 'taa', 'present', 'particles'];   // passes whose cost follows the traced size
if (MOBILE) addEventListener('touchend', (e) => {   // triple tap: show the fps / render-scale readout again for 10 s
  const t = performance.now(); mob.taps = mob.taps.filter((x) => t - x < 600); mob.taps.push(t);
  if (mob.taps.length >= 3) { mob.taps = []; mob.showUntil = t + 10000; }
}, { passive: true });
let taaReset = true;/*PT*/
let PT = null, ptSkip = false, ptFrozen = false, ptNoPost = false;   // path tracer hooks (pt/pt.js); all inert on the ray tracer/*PT*/
function resize() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.round(canvas.clientWidth * dpr * captureMul));
  const h = Math.max(1, Math.round(canvas.clientHeight * dpr * captureMul));
  // (assigning either one, even the same value, replaces the drawing buffer and can lose the frame just drawn;
  // a dynamic-resolution step changes only the traced size, never this)
  if (canvas.width !== w) canvas.width = w;
  if (canvas.height !== h) canvas.height = h;
  const tw = Math.max(16, Math.round(w * params.scale * dynScale));
  const th = Math.max(16, Math.round(h * params.scale * dynScale));
  if (tw === traceW && th === traceH) return;
  traceW = tw; traceH = th;
  hdr?.destroy(); depthT?.destroy(); taaT.forEach((t) => t.destroy()); bloomT.forEach((t) => t.destroy());
  hdrA?.destroy(); uwA?.destroy(); uwB?.destroy();
  // (also a render target: spray, grains and birds are drawn into it in linear light before the TAA)
  hdr = device.createTexture({ size: [tw, th], format: 'rgba16float', usage: TU.STORAGE_BINDING | TU.TEXTURE_BINDING | TU.RENDER_ATTACHMENT });
  hdrA = tex2(tw, th, 'rgba16float'); uwA = tex2(tw, th, 'rgba32float'); uwB = tex2(tw, th, 'rgba32float');
  depthT = tex2(tw, th, 'r32float');
  taaT = [tex2(tw, th, 'rgba16float'), tex2(tw, th, 'rgba16float')];
  // bloom levels: quarter and sixteenth resolution, two each (separable blur ping-pong)
  bloomQ = [Math.ceil(tw / 4), Math.ceil(th / 4)]; bloomS = [Math.ceil(bloomQ[0] / 4), Math.ceil(bloomQ[1] / 4)];
  bloomT = [tex2(...bloomQ, 'rgba16float'), tex2(...bloomQ, 'rgba16float'), tex2(...bloomS, 'rgba16float'), tex2(...bloomS, 'rgba16float')];
  const hv = hdr.createView(), dv = depthT.createView(), tv = taaT.map((t) => t.createView()), bv = bloomT.map((t) => t.createView());
  const av = hdrA.createView(), uav = uwA.createView(), ubv = uwB.createView();
  const sceneRes = [RUbuf, V.sand, V.render, V.flow, V.caustic, V.atlas, linSamp, B.rockOut, hv, dv, V.brk, B.props, V.propAtlas, V.kelp, sandDetailV, repSamp, B.rope, duckColV, B.kfd, sharkColV, V.kelpSh, B.kfg, V.ripTex];
  G2 = {
    // air kernel (and the clean rooms): writes airOut/uwA/uwB (23-25); the underwater kernel reads them (26-28) and
    // writes hdr; the sky bake writes the sky map (29) the two read (30). Stand-ins where a kernel does not use a
    // binding (never the same texture written and read in one group)
    trace: bg(P.trace, [...sceneRes, av, uav, ubv, d16[0], d32[0], d32[1], d16[1], skyLUTv, V.kelpDn, V.drift, modelColV, B_rig, modelSkinV, V.filmA]),
    uw: bg(P.uwTrace, [...sceneRes, d16[0], d32[0], d32[1], av, uav, ubv, d16[1], skyLUTv, V.kelpDn, V.drift, modelColV, B_rig, modelSkinV, V.filmA]),
    skyDraw: bg(P.skyDraw, [RUbuf, atmBuf, atmV.sun, atmV.sky, tileV, linSamp, skyRepSamp, dv]),
    birds: bg(P.birdsDraw, [RUbuf, B.birds, dv]),
    fog: bg(P.fogDraw, [RUbuf, dv]),
    // TAA ping-pong: frame parity p writes taaT[p] reading history taaT[1-p]
    taa: [0, 1].map((p) => bg(P.taa, [TAAbuf, hv, dv, tv[1 - p], linSamp, tv[p]])),
    presentTaa: [0, 1].map((p) => bg(P.present, [tv[p], linSamp, PUbuf, bv[0], bv[2]])),
    present: bg(P.present, [hv, linSamp, PUbuf, bv[0], bv[2]]),
    bloomDownTaa: [0, 1].map((p) => bg(P.bloomDown, [tv[p], linSamp, bv[0]])),
    bloomDown: bg(P.bloomDown, [hv, linSamp, bv[0]]),
    bloomDown2: bg(P.bloomDown, [bv[0], linSamp, bv[2]]),
    bloomBlur: [bg(P.bloomBlurH, [bv[0], bv[1]]), bg(P.bloomBlurV, [bv[1], bv[0]]), bg(P.bloomBlurH, [bv[2], bv[3]]), bg(P.bloomBlurV, [bv[3], bv[2]])],
    particles: bg(P.particlesDraw, [RUbuf, B.parts, dv]),
    grains: bg(P.grainsDraw, [RUbuf, B.grains, dv]),
  };
  taaReset = true;
}
new ResizeObserver(resize).observe(canvas);
resize();

// ------------------------------------------------------------------ helpers
const wgs = (n, s) => Math.ceil(n / s);
// GPU profiler: per-category time from timestamp queries (ms, smoothed)
const TS_MAX = 192;   // (tried 512 so no pass is dropped: timestamping every sim substep stalled the GPU, sim 1.5 -> 30 ms; stay at 192)
const prof = { ms: {}, slots: [], qs: null, res: null, rb: null, busy: false, over: false };
if (hasTS) {
  prof.qs = device.createQuerySet({ type: 'timestamp', count: TS_MAX });
  prof.res = device.createBuffer({ size: TS_MAX * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
  prof.rb = device.createBuffer({ size: TS_MAX * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
}
let profOn = false;
// cat null: this pass is not timed. w: how many identical passes this timed one stands for (the sim substeps).
function tsFor(cat, w = 1) {
  if (!profOn || !cat) return undefined;
  if (prof.slots.length * 2 + 2 > TS_MAX) { prof.over = true; return undefined; }
  const i = prof.slots.length * 2;
  prof.slots.push([cat, w]);
  return { querySet: prof.qs, beginningOfPassWriteIndex: i, endOfPassWriteIndex: i + 1 };
}
function dispatch(enc, pipe, group, x, y = 1, z = 1, cat = 'other', w = 1) {
  const p = enc.beginComputePass({ timestampWrites: tsFor(cat, w) });
  p.setPipeline(pipe);
  p.setBindGroup(0, group);
  p.dispatchWorkgroups(x, y, z);
  p.end();
}
const simData = new ArrayBuffer(224);
const simF = new Float32Array(simData);
const simI = new Uint32Array(simData);
function writeSim(target, time, frameDt, frame, splash, stir) {
  simF.set([DT, time, params.swellH, params.swellT, params.swellDir * Math.PI / 180, params.foam, frameDt, params.wind]);
  simF.set(splash || [0, 0, 0, 0], 8);
  simF.set(stir || [0, 0, 0, 0], 12);
  simF[16] = 0.3;
  simI[17] = frame;
  simF[18] = params.irregular;
  simF[19] = 1.45;
  simF.set([rogueT, ROGUE_H, params.spray, params.sets], 20);
  simF.set([tideNow, params.algae, nightNow, params.barrel], 24);
  simF.set(carveSeg || [0, 0, 0, 0], 28);
  // a bigger tool takes a bigger bite: depth per pass grows with the brush (finger 3.5 cm .. shovel ~13 cm)
  simF.set([params.digWidth, Math.max(params.digPass, params.digWidth * 0.3), carveSeg ? 1 : 0, params.erosion], 32);
  simF.set([strokeId, params.digDepth, params.seaweed, pourAt ? pourAt[1] + 0.6 : 0], 36);
  // water bucket: ~2 L/s spread over a 5 cm patch
  simF.set(pourAt && pouring && tool === 'pour' ? [pourAt[0], pourAt[2], 0.25, 0.05] : [0, 0, 0, 0], 40);
  // sand bucket: grains to emit this frame (a beach pail pours ~2 L/s; a bigger scoop more), ring start
  simF.set(grainEmit ? [pourAt[0], pourAt[2], grainEmit, grainHead] : [0, 0, 0, 0], 44);
  // URL tunables (?bedspeed= ?kout= ?koutr= ?krock= ?gamb= ?kbrk=): uniforms, so they never change the shader source
  simF.set([DBG.bedspeed ?? 20, DBG.kout ?? 1.2, DBG.koutr ?? 8.0, DBG.krock ?? 18.0], 48);
  simF.set([DBG.gamb ?? 0.42, DBG.kbrk ?? 8.0, 0, 0], 52);
  device.queue.writeBuffer(target, 0, simData);
}

// ------------------------------------------------------------------ time of day, moon, tide
const smooth = (a, b, x) => { const t = Math.min(Math.max((x - a) / (b - a), 0), 1); return t * t * (3 - 2 * t); };
// La Jolla Shores faces west: the sun rises behind the beach (+z), swings along the south side (-x) at midday
// and sets over the open sea (-z).
function skyState(h) {
  // hour is local solar time; the declination comes from the date (params.doy), at La Jolla's latitude
  const lat = 32.85 * Math.PI / 180, dec = 23.44 * Math.PI / 180 * Math.sin(2 * Math.PI * (284 + params.doy) / 365);
  const Ha = (h - 12) * 15 * Math.PI / 180;
  const sy = Math.sin(lat) * Math.sin(dec) + Math.cos(lat) * Math.cos(dec) * Math.cos(Ha);
  const east = -Math.cos(dec) * Math.sin(Ha), north = Math.cos(lat) * Math.sin(dec) - Math.sin(lat) * Math.cos(dec) * Math.cos(Ha);
  const sun = [north, sy, east];   // (+x is north and +z is east: facing the sea, which is west, north is on the right)
  const a = (h - 6) / 12 * Math.PI;
  const az = ((h - 6) / 12 * 180) * Math.PI / 180;
  const my = -Math.sin(a) * Math.sin(55 * Math.PI / 180);
  const mel = Math.asin(my), maz = az + Math.PI * 0.85;
  const moon = [Math.cos(mel) * Math.sin(maz), my, Math.cos(mel) * Math.cos(maz)];
  // Neither light pops at the handover: the sun holds full power until its direct light is gone (L.y -0.03),
  // then fades to exactly zero at sy = -0.2, where the moon starts from zero. night is already 1 there, so the
  // exposure and the shaders' day mix do not step when the direction swaps.
  const sunP = params.sunPower * smooth(-0.2, -0.04, sy);
  const moonP = params.sunPower * 0.0125 * smooth(-0.2, -0.3, sy);
  const night = smooth(-0.02, -0.2, sy);
  return { ...(sunP >= moonP ? { L: sun, power: sunP } : { L: moon, power: moonP }), night, sunTrue: sun, moon, sunUp: sunP >= moonP };
}
// Semi-diurnal tide: highs near 03:00 and 15:25, lows near 09:10 and 21:35.
const tideTarget = (h) => params.tideRange * Math.cos(2 * Math.PI * (h - 3) / 12.42);
let tideNow = tideTarget(params.time);
let nightNow = 0;

let carveSeg = null;      // stroke segment being applied this frame
let pendingCarve = null;  // accumulated since last frame
let lastCarve = null;
let strokeId = 1;         // bumps on every new dig stroke (cells remember which stroke last dug them)

const ROGUE_H = 0.45;
let rogueT = -100;
let simTime = 0;
function rogue() { rogueT = simTime + 1.2; }
let frameNo = 0;
function resetWater() {
  tideNow = tideTarget(params.time);
  rogueT = -100;
  writeSim(frameU, 0, 0, 0, null, null);
  const enc = device.createCommandEncoder();
  dispatch(enc, P.simInit, G.simInit, wgs(C.NX, 16), wgs(C.NZ, 16));
  enc.clearBuffer(B.u); enc.clearBuffer(B.w); enc.clearBuffer(B.foamA); enc.clearBuffer(B.parts);
  enc.clearBuffer(B.brkState); enc.clearBuffer(B.brkOut);
  device.queue.submit([enc.finish()]);
  simTime = 0;
  rogueT = -100;
}

// one-time world build
{
  uploadRocks();
  const enc = device.createCommandEncoder();
  dispatch(enc, P.sandInit, G.sandInit, wgs(C.NX, 16), wgs(C.NZ, 16));
  dispatch(enc, P.rockBake, G.rockBake, wgs(C.RR, 4), wgs(C.RR, 4), wgs(C.RR * C.RK, 4));
  dispatch(enc, P.rockResolve, G.rockResolve, 1);
  dispatch(enc, P.bed, G.bed, wgs(C.NX, 16), wgs(C.NZ, 16));
  device.queue.submit([enc.finish()]);
  rocksDirty = false;
  resetWater();
}

// ------------------------------------------------------------------ frame loop
let last = performance.now();
let simAcc = 0;
let fpsSmooth = 60;
let statT = 0;
const ru = new Float32Array(108);
const taaData = new Float32Array(36);
let prevCam = null;
const halton = (i, b) => { let f = 1, r = 0; while (i > 0) { f /= b; r += f * (i % b); i = Math.floor(i / b); } return r; };
// live surf report: breaker heights read back about twice a second
const rRB = device.createBuffer({ size: C.NX * 4 * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
const report = { busy: false, peak: 0, active: 0, lastBarrel: -1e9 };
function updateReport(now) {
  const ft = (m) => m * 3.28;
  let surf;
  if (report.peak > 0.08) {
    const hi = Math.max(1, Math.round(ft(report.peak))), lo = Math.max(1, Math.round(hi * 0.65));
    surf = lo === hi ? `${hi} ft` : `${lo}–${hi} ft`;
  } else surf = `~${Math.max(1, Math.round(ft(params.swellH * 0.8)))} ft`;
  $('rSurf').textContent = surf;
  $('rSurfNote').textContent = report.active > 0 ? 'breaking now' : report.peak > 0.08 ? 'between sets' : 'building';
  const dir = params.swellDir > 6 ? 'SSW' : params.swellDir < -6 ? 'WNW' : 'W';
  $('rSwell').textContent = `${params.swellT.toFixed(0)} s ${dir}${params.irregular > 0.3 ? ' + wind swell' : ''}`;
  const rising = tideTarget(params.time + 0.05) > tideTarget(params.time);
  $('rTide').textContent = `${ft(tideNow) >= 0 ? '+' : ''}${ft(tideNow).toFixed(1)} ft ${rising ? '↑ rising' : '↓ falling'}`;
  const h = params.time, hh = Math.floor(h) % 24, mm = Math.floor((h % 1) * 60);
  const phase = h < 5.5 || h > 19.6 ? 'night' : h < 7 ? 'sunrise' : h < 11 ? 'morning' : h < 14 ? 'midday' : h < 16.8 ? 'afternoon' : h < 18.4 ? 'golden hour' : 'dusk';
  $('rTime').textContent = `${String(hh).padStart(2, '0')}:${String(mm).padStart(2, '0')} ${phase}`;
  const ago = (now - report.lastBarrel) / 1000;
  const rb = $('rBarrel');
  rb.textContent = report.active > 30 ? 'Firing!' : ago < 60 ? `${Math.round(ago)} s ago` : params.barrel > 0 ? 'waiting' : 'off';
  rb.classList.toggle('barrel', report.active > 30);
  // sea life log: what passed by, and how long ago (in sim time)
  const s = life.sightings[0];
  const rs = $('rSight');
  if (!s) rs.textContent = 'none yet — keep watching';
  else {
    const mins = Math.floor((life.clock() - s.t) / 60);
    const still = life.props.some((p) => p.kind === s.kind);
    rs.textContent = `${s.count > 1 ? s.count + ' × ' : ''}${s.name} (${s.tier}) · ${still ? 'in view now!' : mins < 1 ? 'just now' : mins + ' min ago'}`;
    rs.classList.toggle('barrel', still || s.rank >= 2);
  }
}
const aRB = device.createBuffer({ size: 128, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
let aBusy = false, lastAudio = performance.now(), lastStats = null;
// stereo pan and distance of a world point as heard from the camera
function listen(x, y, z) {
  const { pos, right } = camBasis(camS);
  const d = [x - pos[0], y - pos[1], z - pos[2]];
  const dist = Math.hypot(d[0], d[1], d[2]);
  return { pan: Math.max(-1, Math.min(1, dot(d, right) / Math.max(dist, 1e-3) * 1.3)), dist };
}
const pu = new Float32Array(12);

// One throw used to skip the only reschedule: a frozen picture and nothing said. Say it once and keep trying, and stop on purpose if it never recovers.
let frameFails = 0;
function frame(now) {
  if (deviceLost) return;
  try {
    frameBody(now);
    frameFails = 0;
  } catch (e) {
    console.error(e);
    frameFails++;
    if (frameFails === 1) fail('A frame failed: ' + (e?.message || e));
    if (frameFails < 120) requestAnimationFrame(frame);
    else fail('Rendering stopped, 120 frames in a row failed. Last: ' + (e?.message || e));
  }
}
function frameBody(now) {
  // even pacing: when a frame can't fit in one display refresh even at the lowest dynamic resolution,
  // draw on every other refresh (a steady 30 fps reads smoother than frames alternating 16 / 33 ms)
  if (pace2 && (paceTick++ & 1)) { requestAnimationFrame(frame); return; }
  const rawDt = Math.min((now - last) / 1000, params.catchUp ? 1 : 0.1);
  last = now;
  fpsSmooth += (1 / Math.max(rawDt, 1e-4) - fpsSmooth) * 0.05;

  if (intro.on) {
    intro.t += rawDt;
    const k = Math.min(1, intro.t / intro.dur);
    const e = 0.5 - 0.5 * Math.cos(Math.PI * k);
    for (const key of Object.keys(camDefault)) cam[key] = camS[key] = intro.from[key] + (camDefault[key] - intro.from[key]) * e;
    $('title').classList.toggle('show', intro.t > 1.0 && intro.t < intro.dur - 1.4);
    if (intro.t >= intro.dur) endIntro();
  }
  // the still tier (PHOTOREAL_TRICKS.md try 2): 2x internal resolution, the full water pass (no checkerboard),
  // dynamic resolution off, 48 accumulated TAA frames before the grab
  if (photo.capture === 1) { captureMul = 2; photo.ck = DBG.checker; photo.auto = params.autoScale; DBG.checker = 0; params.autoScale = false; dynScale = 1; resize(); photo.capture = 2; photo.frames = 0; }

  // clouds drift with the onshore sea breeze (uv units of the cloud layer; 0.0025/s ~ 9 m/s at 1.5 km)
  if (!paused) fogStep(rawDt * params.speed);
  sunsetTick();
  // the wind that moves the clouds: the sea breeze from about 292 degrees, off the ocean and onto the land
  if (!paused) { const v = 0.001 * params.cloudSpeed * params.speed * rawDt; cloudOff[0] -= v * atm.windX; cloudOff[1] += v; }   // (a cloud crosses its own width in ~100 s, as a 300 m cumulus does at 3 m/s)
  // smooth camera
  for (const k of Object.keys(cam)) camS[k] += (cam[k] - camS[k]) * Math.min(1, rawDt * 14);

  let steps = 0;
  if (!paused) {
    // catchUp (debug/capture): keep sim time real-time even when the browser throttles frames
    const cap = params.catchUp ? Math.ceil(params.catchUp / DT) : (MOBILE ? MOB_STEPS : MAX_STEPS);
    simAcc += Math.min(rawDt, params.catchUp ? params.catchUp : 1 / 20) * params.speed;
    steps = Math.floor(simAcc / DT);
    if (steps > cap) { steps = cap; simAcc = 0; } else simAcc -= steps * DT;
  }
  const frameDt = steps * DT;

  // time of day advances when the day-cycle slider is above zero; tide eases toward its target
  if (params.dayRate > 0 && !paused) {
    params.time = (params.time + rawDt / 60 * params.dayRate) % 24;
    if (frameNo % 6 === 0) sliderSync.time();
  }
  const sky = skyState(params.time);
  nightNow = sky.night;
  const tt = tideTarget(params.time);
  const maxMove = 0.05 * Math.max(frameDt, 0);
  tideNow += Math.max(-maxMove, Math.min(maxMove, tt - tideNow));

  let enc = device.createCommandEncoder();
  profOn = hasTS && !prof.busy;
  prof.slots = [];
  prof.over = false;
  // Slot 0 brackets the whole frame, so copies and clears, which no pass timestamp sees, show up as span minus the passes (prof.untimed).
  // It stays out of prof.ms: the dynamic-resolution sum and every reader of prof.ms keep their meaning.
  if (profOn) {
    prof.slots.push(['span', 1]);
    enc.beginComputePass({ timestampWrites: { querySet: prof.qs, beginningOfPassWriteIndex: 0 } }).end();
  }

  if (rocksDirty) {
    uploadRocks();
    dispatch(enc, P.rockResolve, G.rockResolve, 1);
    dispatch(enc, P.bed, G.bed, wgs(C.NX, 16), wgs(C.NZ, 16));
    rocksDirty = false; filmDirty = true;
  }

  // holding the button keeps digging: a new layer under the cursor every 0.25 s (down to Max dig depth)
  if (drag && drag.mode === 'draw' && lastCarve) {
    const now = performance.now();
    if (now - (drag.digT || now) > 250) {
      strokeId++;
      pendingCarve = pendingCarve || [lastCarve[0], lastCarve[1], lastCarve[0], lastCarve[1]];
      drag.digT = now;
    } else if (!drag.digT) drag.digT = now;
  }
  carveSeg = pendingCarve;
  pendingCarve = null;
  // sand bucket: this frame's grains (flow 2 L/s with the M brush, up to ~4 L/s with XL)
  grainEmit = 0;
  if (pourAt && pouring && tool === 'sand' && !paused) {
    const flow = 0.002 * (0.6 + 3.5 * params.digWidth);
    grainEmit = Math.min(4000, Math.round(flow * frameDt / GRAIN_VOL));
    grainHead = (grainHead + grainEmit) % NGRAIN;
    // (simulation time: paused or slowed, the falling sand waits. A pour over water stays live for the grains'
    // 30 s under-water budget, since they sink at 6 cm/s; the 0.6 m margin covers wave run-up. Never shortened,
    // so a dry pour right after a wet one does not freeze the clumps still sinking.)
    grainsUntil = Math.max(grainsUntil, simTime + (sandApprox(pourAt[2]) < tideNow + 0.6 ? 30 : 3));
  }
  const grainsLive = simTime < grainsUntil;
  if (carveSeg) { life.onDig(carveSeg, params.digWidth); life.scare(carveSeg[2], carveSeg[3], 1.5, 0.7); }
  if (pourAt && pouring && !paused) life.scare(pourAt[0], pourAt[2], 1.4, 0.4);
  // props and birds move in simulation time (they freeze with Pause / photo mode)
  if (frameDt > 0) probeExtrapolate(simTime + frameDt);
  life.update(frameDt, params.wind);
  ropes.step(frameDt);
  device.queue.writeBuffer(B.rope, 0, ropes.write());
  life.writeProps(propData);
  device.queue.writeBuffer(B.props, 0, propData);
  life.writeBodies(bodyData);
  device.queue.writeBuffer(B.bodies, 0, bodyData);
  // re-bake a prop's distance slab when its type changes, and every frame for animated ones
  let bakeMask = 0;
  for (let j = 0; j < 16; j++) {
    const type = propData[j * 16 + 7], anim = propData[j * 16 + 11], on = propData[j * 16 + 3] > 0;
    const animated = (type > 6.5 && type < 7.5) || (type > 8.5 && type < 9.5);   // crab legs, the ray's wings (the shark and the reef fish swim by bending their lookup)
    const sig = on ? `${type}/${propData[j * 16 + 15]}` : '';   // (a variant change re-bakes too)
    if (on && (animated || bakedSig[j] !== sig)) {
      // (ducks bake their analytic shape here: the scanned grid is not in this release)
      if (modelSlotOf(type) >= 0 && propData[j * 16 + 15] < 0.5) enc.copyTextureToTexture({ texture: modelSdf[modelSlotOf(type)] }, { texture: T.propAtlas, origin: [0, 0, j * 128] }, [128, 128, 128]);
      else bakeMask |= 1 << j;
    }
    bakedSig[j] = sig;
  }
  if (bakeMask) {
    device.queue.writeBuffer(bakeU, 0, new Uint32Array([bakeMask, 0, 0, 0]));
    dispatch(enc, P.propBake, G.propBake, 32, 32, 512, 'props');
  }
  const nBirds = life.writeBirds(birdData);
  device.queue.writeBuffer(B.birds, 0, birdData);
  pqData.fill(0);
  pqData.set(life.queries().slice(0, 128 * 4));
  pqData.set(ropes.queries(128).slice(0, 128 * 4), 128 * 4);
  const camQ = camBasis(camS).pos;
  pqData.set([camQ[0], camQ[2], 0, 0], CAM_PQ * 4);
  device.queue.writeBuffer(B.pq, 0, pqData);
  // frozen water takes no splash, and one must not wait to fire on resume (a low Time scale only delays it a frame or two)
  if (paused || params.speed <= 0) { pendingSplash = null; pendingStir = null; }
  const splash = steps > 0 && pendingSplash ? [pendingSplash[0], pendingSplash[1], 0.22, 0.10] : null;
  if (splash) audio.splash(listen(splash[0], 0, splash[1]).pan);
  const stir = steps > 0 && pendingStir ? pendingStir : null;
  // sim runs in chunks of MAX_STEPS; more than one chunk only in catch-up mode, where each chunk
  // gets its own submit so per-frame passes (foam, erosion) keep a small, stable time step
  const chunks = Math.max(1, Math.ceil(steps / MAX_STEPS));
  for (let c = 0; c < chunks; c++) {
    const n = Math.max(0, Math.min(MAX_STEPS, steps - c * MAX_STEPS));
    const cdt = n * DT;
    if (c > 0) { device.queue.submit([enc.finish()]); enc = device.createCommandEncoder(); }
    writeSim(frameU, simTime + cdt, cdt, frameNo, c === 0 ? splash : null, c === 0 ? stir : null);
    if (c === 0 && (splash || stir)) {
      dispatch(enc, P.inject, G.inject, wgs(C.NX + 1, 16), wgs(C.NZ + 1, 16));
      pendingSplash = null; pendingStir = null;
    }
    for (let k = 0; k < n; k++) {
      writeSim(simU[k], simTime + (k + 1) * DT, cdt, frameNo, null, null);
      // only the first substep of a chunk is timed, and counts n times: timing all of them stalled the GPU
      const simCat = k === 0 ? 'sim' : null;
      dispatch(enc, P.advect, G.advect[k], wgs(C.NX + 1, 16), wgs(C.NZ + 1, 16), 1, simCat, n);
      dispatch(enc, P.height, G.height[k], wgs(C.NX, 16), wgs(C.NZ, 16), 1, simCat, n);
      dispatch(enc, P.velocity, G.velocity[k], wgs(C.NX + 1, 16), wgs(C.NZ + 1, 16), 1, simCat, n);
    }
    if (n & 1) {   // the last substep was even, so the result is in the Tmp buffers; everything after this reads the main ones
      enc.copyBufferToBuffer(B.uTmp, 0, B.u, 0, B.u.size);
      enc.copyBufferToBuffer(B.wTmp, 0, B.w, 0, B.w.size);
      enc.copyBufferToBuffer(B.hTmp, 0, B.h, 0, B.h.size);
    }
    simTime += cdt;

    dispatch(enc, P.cellVel, G.cellVel, wgs(C.NX, 16), wgs(C.NZ, 16), 1, 'foam+pack');
    if (n > 0) {
      dispatch(enc, P.foam, G.foam, wgs(C.NX, 16), wgs(C.NZ, 16), 1, 'foam+pack');
      enc.copyBufferToBuffer(B.foamB, 0, B.foamA, 0, B.foamA.size);
      enc.copyBufferToBuffer(B.uvB, 0, B.uvA, 0, B.uvA.size);
      enc.clearBuffer(B.landing);
    }
    // dynamic sand: finger strokes, then sediment transport by the water
    const carveNow = c === 0 && carveSeg;
    // falling sand grains: move, bounce, settle; settled grains join the sand before the avalanche step
    if (c === 0 && grainsLive) {
      dispatch(enc, P.grainUpdate, G.grainUpdate, wgs(NGRAIN, 64), 1, 1, 'sand');
      dispatch(enc, P.grainApply, G.grainApply, wgs(C.NX, 16), wgs(C.NZ, 16), 1, 'sand');
    }
    const erodeNow = n > 0 && (params.erosion > 0 || grainsLive);
    if (carveNow) dispatch(enc, P.carve, G.carve, wgs(C.NX, 16), wgs(C.NZ, 16), 1, 'sand');
    if (erodeNow) {
      // a long chunk (below about 53 fps, or Speed above 1) takes two half steps: one step that long would break
      // the avalanche's stability limit. erode halves its own time step on the same test.
      const erodePasses = n > 16 ? 2 : 1;
      for (let e = 0; e < erodePasses; e++) {
        dispatch(enc, P.erode, G.erode, wgs(C.NX, 16), wgs(C.NZ, 16), 1, 'sand');
        enc.copyBufferToBuffer(B.sandB, 0, B.sand, 0, B.sand.size);
      }
    }
    // kelp lying on the sand presses grooves (and drags them along when pulled)
    const imprintNow = c === 0 && ropes.anyContact();
    if (imprintNow) dispatch(enc, P.ropeImprint, G.ropeImprint, wgs(C.NX, 16), wgs(C.NZ, 16), 1, 'sand');
    if (carveNow || erodeNow || imprintNow || (c === 0 && grainsLive)) dispatch(enc, P.sandApply, G.sandApply, wgs(C.NX, 16), wgs(C.NZ, 16), 1, 'sand');
    // seaweed drifts, strands and tangles with this chunk's flow
    dispatch(enc, P.kelpUpdate, G.kelpUpdate, wgs(1024, 64), 1, 1, 'seaweed');
    enc.copyBufferToBuffer(B.kelpB, 0, B.kelpA, 0, B.kelpA.size);
  }
  if (!MOBILE || (frameNo & 1) === 0) {   // phones: the seaweed map (twice the sim grid) is redrawn every 2nd frame
  enc.clearBuffer(B.kh); enc.clearBuffer(B.kd);
  dispatch(enc, P.kelpSplat, G.kelpSplat, 1024, 1, 1, 'seaweed');
  dispatch(enc, P.kelpResolve, G.kelpResolve, wgs(C.NX * 2, 16), wgs(C.NZ * 2, 16), 1, 'seaweed');
  }

  dispatch(enc, P.pack, G.pack, wgs(C.NX, 16), wgs(C.NZ, 16), 1, 'foam+pack');
  dispatch(enc, P.bedFlow, G.bedFlow, wgs(C.NX / 2, 16), wgs(C.NZ / 2, 16), 1, 'bed');
  /*PT*/if (!ptFrozen) /*PT*/dispatch(enc, P.bedRipple, G.bedRipple, wgs(C.NX / 2, 16), wgs(C.NZ / 2, 16), 1, 'bed');
  enc.copyBufferToBuffer(B.sedB, 0, B.sedA, 0, B.sedA.size);   // (dark fines: next frame reads this frame's)
  dispatch(enc, P.dilateX, G.dilateX, wgs(C.NX, 16), wgs(C.NZ, 16), 1, 'foam+pack');
  dispatch(enc, P.dilateZ, G.dilateZ, wgs(C.NX, 16), wgs(C.NZ, 16), 1, 'foam+pack');
  // water under each prop, read back asynchronously for buoyancy
  dispatch(enc, P.probeWater, G.probeWater, 4, 1, 1, 'props');
  const doProbe = !pBusy;
  if (doProbe) enc.copyBufferToBuffer(B.pqOut, 0, pRB, 0, pRB.size);
  if (steps > 0) dispatch(enc, P.brkScan, G.brkScan, wgs(C.NX, 64), 1, 1, 'breakers');
  dispatch(enc, P.brkSmooth, G.brkSmooth, wgs(C.NX, 64), 1, 1, 'breakers');

  // render uniforms
  const { pos, fwd, right, up } = camBasis(camS);
  const sun = sky.L;
  // eyes (and phone cameras) adapt: brighten through golden hour and dusk, more again at night
  const sunY = Math.max(sky.L[1], 0);
  // eyes and cameras adapt under water too: about 1.7 stops brighter once the eye goes below the surface
  // (the drawn surface at the camera, read back a few frames late: the same value the trace kernel tests its
  // eye against, so the optics agree with what the rays do; the flat tide only until the first read arrives)
  const eyeUnder = pos[0] > 0 && pos[0] < C.W && pos[2] > 0 && pos[2] < C.L && pos[1] < (camEta ?? tideNow) - 0.02 && pos[1] > sandApprox(pos[2]);
  /*PT*/if (!ptFrozen) /*PT*/underT += ((eyeUnder ? 1 : 0) - underT) * Math.min(1, rawDt * 3);
  // the meter reads the sky map, so it only follows the view where the sky is what's on screen
  const skyShown = !INSPECT && (params.backdrop === 'sky' || worldView(pos));
  /*PT*/if (!ptFrozen) /*PT*/meterTick(skyShown ? fwd : [0, 0.08, -0.997], rawDt, sky.sunTrue[1]);
  const expo = params.exposure * (INSPECT ? 1 : ae.gain) * (1 + 2.8 * underT);
  const cl = params.clarity, tb = params.turbidity;
  // water optics: the calibrated diorama look from above; under water it blends to measured southern
  // California coastal values for a clear summer day (~7 m visibility): absorption from pure water,
  // ~1.5 mg/m^3 chlorophyll and dissolved organics, particle scattering that is nearly grey and mostly
  // forward (Pope & Fry 1997; Petzold; visibility = 4.8 / c, Zaneveld & Pegau 2003)
  const mixW = (a, b) => a.map((v, i) => v + (b[i] - v) * underT);
  const bMeas = [0.59 * tb, 0.62 * tb, 0.67 * tb];
  // (blue absorption at the clear end of the measured range: the user's La Jolla photos measure
  // green/blue ~0.82-0.90 in open water)
  const absA = mixW([0.62 / cl, 0.115 / cl, 0.085 / cl], [0.27 / cl, 0.072 / cl, 0.058 / cl]);
  // ~92% of that scattering is through tiny angles (Petzold, g ~0.92): such light still arrives, only
  // slightly blurred (the bloom carries that), so the haze uses the reduced scattering (1 - g) b
  const scaA = mixW([0.055 * tb, 0.085 * tb, 0.095 * tb], bMeas.map((b) => 0.08 * b));
  // light reaching depth fades with Kd ~ (a + bb) / mu_d (backscatter fraction 0.0183)
  const kdA = mixW(absA.map((a, i) => a + scaA[i]), absA.map((a, i) => (a + 0.0183 * bMeas[i]) / 0.8));
  const flowA = 1 - Math.abs(2 * ((simTime / 3) % 1) - 1);
  // the water pass on a checkerboard (half the pixels a frame, alternating; the TAA fills the other half from
  // history): only with TAA history to fill from (?checker=0 turns it off)
  const checker = params.taa && !taaReset && prevCam && !INSPECT && (DBG.checker ?? 1) > 0 ? 1 + (frameNo & 1) : 0;
  const elSun = Math.asin(sky.sunTrue[1]) * 180 / Math.PI;
  const veil = cloudVeil(elSun);
  const sunNow = sky.sunUp ? sunTransmit(elSun).map((v) => v * params.sunPower * veil) : [0.75, 0.8, 0.92].map((v) => v * sky.power * (0.3 + 0.7 * moonLit()) * veil);
  atmWrite(sky.sunTrue, params.clouds, moonLit(), sky.night, rawDt);
  ru.set([...pos, simTime, ...right, Math.tan(fov / 2), ...up, canvas.width / canvas.height, ...fwd, params.backdrop === 'sky' || worldView(pos) ? 1 : 0,
    ...sun, sky.power,
    ...absA, 1.0,
    ...scaA, hoverRock,
    traceW, traceH, params.wind, flowA,
    1.45, expo, params.caustics ? 1 : 0, params.clouds,
    nightNow, params.algae * Math.min(1, 3.5 / Math.max(ae.gain, 1)), tideNow, worldView(pos) ? 1 : 0,
    hover.x, hover.z, photo.on ? 0 : hover.kind === 'water' ? 1 : hover.kind === 'sand' ? 2 : 0, hover.kind === 'water' ? 0.22 : params.digWidth,
    (DBG.jit ?? (params.taa ? 1 : 0)) ? halton(((frameNo >> 1) % 8) + 1, 2) - 0.5 : 0, (DBG.jit ?? (params.taa ? 1 : 0)) ? halton(((frameNo >> 1) % 8) + 1, 3) - 0.5 : 0, cloudOff[0], cloudOff[1],   // (jitter index off the checkerboard parity, so both halves see every offset)
    pourAt ? pourAt[0] : 0, pourAt ? pourAt[2] : 0, pourAt ? pourAt[1] : 0, (tool === 'pour' || tool === 'sand') && pourAt && !photo.on ? (pouring ? 2 : 1) + (tool === 'sand' ? 2 : 0) : 0,
    10, params.kelpForest, 3, frameDt,
    ...kdA, INSPECT ? (CLEAN.shells ? (CLEAN.black ? 5 : 4) : CLEAN.bed ? 3 : CLEAN.black ? 2 : 1) : 0,
    CLEAN.on ? 1 : 0, CLEAN.f0, CLEAN.f1, CLEAN.surge,
    LIM.marchAir, LIM.underwater, LIM.softShadow, LIM.marchRocks,
    LIM.marineSnow, LIM.ropeShadow, LIM.shellCells, LIM.shellSamples,
    DBG.shells ?? 1, DBG.kfar ?? 0.025, DBG.kdens ?? 1, DBG.kforce ?? 0,
    DBG.kstep ?? 0.12, DBG.kbright ?? 1, DBG.ktrans ?? 1, checker,
    fog.front, fog.rho, 26, fog.active && !CLEAN.on ? 1 : 0,
    ...sunNow, params.sunPower,
    ...sky.sunTrue, Math.asin(sky.sunTrue[1]),
    ...sky.moon, moonLit(),
    ...ae.amb, 0,
    1 - Math.exp(-fog.rho * Math.max(26 - Math.max(fog.lift, 0), 2) / Math.max(sky.sunTrue[1], 0.05)), fog.travel, fog.lift, 0,
    params.debris, DBG.pieces ?? debrisPieces(params.debris), DBG.drift ?? 1, modelMask]);
  device.queue.writeBuffer(RUbuf, 0, ru);
  if (fog.active) {
    // fogLightAt, without the forward lobe
    const sy = sky.sunTrue[1], camD = -pos[0] * 0.3714 + pos[2] * 0.9285;
    ae.fogL = sunNow[1] * smooth(-0.02, 0.03, sy) * 0.95 / (1 + 0.11 * fog.rho * 26) * Math.max(sy + 0.06, 0.06) + params.sunPower * 0.95 * (0.035 + 0.16 * Math.max(sy, 0)) * smooth(-0.12, 0.02, sy) + ae.amb[1] * 0.15 + 0.002;
    ae.fogKey = ae.fogK0 * (0.12 + 0.28 * smooth(-0.2, -0.03, sy) + 0.6 * smooth(-0.03, 0.2, sy));
    ae.fogIn = smooth(-30, 30, fog.front - camD) * (1 - Math.exp(-fog.rho * 80));
  } else ae.fogIn = 0;
  // runoff film on the rocks: the map's geometry when the rocks change, the film every frame
  if (filmDirty) { dispatch(enc, P.rockFilmGeo, G.rockFilmGeo, wgs(256, 8), wgs(128, 8), C.MAXR, 'props'); filmDirty = false; }
  if (!paused) {
    dispatch(enc, P.rockFilm, G.rockFilm, wgs(256, 8), wgs(128, 8), C.MAXR, 'props');
    enc.copyTextureToTexture({ texture: T.filmB }, { texture: T.filmA }, [256, 128, C.MAXR]);
  }
  leafFrame(now);
  if (/*PT*/!ptFrozen && (/*PT*/params.kelpForest > 0 || params.debris > 0/*PT*/)/*PT*/) {
    enc.clearBuffer(B.kfg, 0, KG_COUNTS * 4);
    dispatch(enc, P.kelpSim, G.kelpSim, wgs(C.KNF, 64), 1, 1, 'kelp');
    dispatch(enc, P.kelpBuild, G.kelpBuild, wgs(C.KNB, 64), 1, 1, 'kelp');
    dispatch(enc, P.kelpDens, G.kelpDens, wgs(C.KGX * 2, 4), wgs(C.KGY * 2, 4), wgs(C.KGZ * 2, 4), 'kelp');
    dispatch(enc, P.kelpShadow, G.kelpShadow, wgs(330, 8), wgs(300, 8), 1, 'kelp shadow');
  }
  // where the sun lands on the sensor
  let sunU = 0, sunV = 0, sunOn = 0;
  { const st = sky.sunTrue, zc = st[0] * fwd[0] + st[1] * fwd[1] + st[2] * fwd[2];
    if (zc > 0.05 && st[1] > -0.012 && (params.backdrop === 'sky' || worldView(pos))) {
      const tfv = Math.tan(fov / 2), asp = canvas.width / canvas.height;
      const xc = (st[0] * right[0] + st[1] * right[1] + st[2] * right[2]) / zc / (tfv * asp), yc = (st[0] * up[0] + st[1] * up[1] + st[2] * up[2]) / zc / tfv;
      sunU = 0.5 + 0.5 * xc; sunV = 0.5 - 0.5 * yc; sunOn = 1 - smooth(0.95, 1.5, Math.max(Math.abs(xc), Math.abs(yc)));
    } }
  pu.set([expo, params.scale, frameNo, /*PT*/ptNoPost ? -1 : /*PT*/INSPECT ? -1 : underT, params.look, params.iso * Math.sqrt(Math.min(Math.max(ae.gain, 1), 64)), -0.035, traceW / canvas.width, sunU, sunV, sunOn, 1.22 + 0.2 * smooth(0.35, 0.02, Math.max(sky.sunTrue[1], 0)) * (1 - 0.6 * smooth(4, 14, -elSun)) - (fog.active ? 0.3 * Math.min(fog.rho / 0.03, 1) : 0)]);   // (last: unused now, the raster passes draw at the traced buffers' own size)   // (inspection: -1 = no post effects at all)
  device.queue.writeBuffer(PUbuf, 0, pu);

  if (params.caustics/*PT*/ && !ptFrozen/*PT*/) {
    dispatch(enc, P.rippleRows, G.rippleRows, 256, 2, 1, 'caustics');
    dispatch(enc, P.rippleCols, G.rippleCols, 256, 2, 1, 'caustics');
    dispatch(enc, P.photons, G.photons, wgs(C.NX * 2 * C.PM, 16), wgs(C.NZ * 2 * C.PM, 16), 1, 'caustics');
    dispatch(enc, P.causticResolve, G.causticResolve, wgs(C.NX * 2, 16), wgs(C.NZ * 2, 16), 1, 'caustics');
    enc.copyTextureToTexture({ texture: T.caustic }, { texture: T.causticPrev }, [C.NX * 2, C.NZ * 2]);
    enc.clearBuffer(B.acc);
  }/*PT*/
  PT?.caustics(enc);/*PT*/
  if (params.particles/*PT*/ && !ptFrozen/*PT*/) dispatch(enc, P.particlesUpdate, G.particlesUpdate, wgs(C.NPART, 64), 1, 1, 'particles');

  // audio analysis ~10 Hz: tiny reduction, async readback, never stalls the frame
  const doAudio = audio.ctx && audio.enabled && !aBusy && frameNo % 6 === 0;
  if (doAudio) {
    dispatch(enc, P.audioStats, G.audioStats, wgs(C.NX / 2, 16), wgs(C.NZ / 2, 16), 1, 'audio');
    enc.copyBufferToBuffer(B.aStats, 0, aRB, 0, 128);
    enc.clearBuffer(B.aStats);
  }

  if (INSPECT && P.inspect) {
    dispatch(enc, P.inspect, G2.trace, wgs(traceW, 8), wgs(traceH, 8), 1, 'trace');
  } else {
    if (!GA) atmBindings();
    if (!atmReady) {
      dispatch(enc, P.cloudTileBake, GA.tile, wgs(1024, 8), wgs(1024, 8), 1, 'sky');
      GA.tileMips.forEach((g, i) => dispatch(enc, P.skyMip, g, wgs(512 >> i, 8), wgs(512 >> i, 8), 1, 'sky'));
      atmReady = true;
    }
    if (atm.dirty) {
      for (let i = 0; i < 2; i++) dispatch(enc, P.atmTrans, GA.trans[i], wgs(256, 8), wgs(64, 8), 1, 'sky');
      dispatch(enc, P.atmSix, GA.sun, wgs(256, 8), wgs(64, 8), 1, 'sky');
      for (let i = 0; i < 2; i++) dispatch(enc, P.atmMS, GA.ms[i], wgs(64, 8), wgs(64, 8), 1, 'sky');
      atm.dirty = false;
    }
    if (!MOBILE || frameNo % 4 === 0) {   // phones: the sky view and its map change slowly; refresh every 4th frame
    for (let i = 0; i < 2; i++) dispatch(enc, P.atmView, GA.view[i], wgs(256, 8), wgs(128, 8), 1, 'sky');
    dispatch(enc, P.atmSix, GA.sky, wgs(256, 8), wgs(128, 8), 1, 'sky');
    dispatch(enc, P.skyMapBake, GA.map, 32, 16, 1, 'sky');
    for (let i = 1; i <= 5; i++) dispatch(enc, P.skyMip, G.skyMip[i - 1], wgs(512 >> i, 8), wgs(256 >> i, 8), 1, 'sky');
    }
    /*PT*/if (!ptSkip) /*PT*/dispatch(enc, P.trace, G2.trace, wgs(traceW, 8), wgs(traceH, 8), 1, 'trace');
    /*PT*/if (!ptSkip) /*PT*/dispatch(enc, P.uwTrace, G2.uw, wgs(checker ? Math.ceil(traceW / 2) : traceW, 8), wgs(traceH, 8), 1, 'water view');/*PT*/
    PT?.scene(enc);/*PT*/
  }

  if (!INSPECT && (params.backdrop === 'sky' || worldView(pos))) {
    const rs = enc.beginRenderPass({ colorAttachments: [{ view: hdr.createView(), loadOp: 'load', storeOp: 'store' }], timestampWrites: tsFor('sky view') });
    rs.setPipeline(P.skyDraw);
    rs.setBindGroup(0, G2.skyDraw);
    rs.draw(3);
    rs.end();
  }
  // spray, grains and birds join the scene in linear light, so the TAA, the bloom and the photo look treat them
  // like everything else (loadOp load: on top of what the kernels just wrote)
  if (params.particles || grainsUntil > simTime || nBirds > 0) {
    const rh = enc.beginRenderPass({
      colorAttachments: [{ view: hdr.createView(), loadOp: 'load', storeOp: 'store' }],
      timestampWrites: tsFor('particles'),
    });
    if (params.particles) {
      rh.setPipeline(P.particlesDraw);
      rh.setBindGroup(0, G2.particles);
      rh.draw(6, C.NPART);
    }
    if (grainsUntil > simTime) {
      rh.setPipeline(P.grainsDraw);
      rh.setBindGroup(0, G2.grains);
      rh.draw(6, NGRAIN);
    }
    if (nBirds > 0) {
      rh.setPipeline(P.birdsDraw);
      rh.setBindGroup(0, G2.birds);
      rh.draw(42, nBirds);
    }
    rh.end();
  }
  if (fog.active && !CLEAN.on) {
    const rf = enc.beginRenderPass({ colorAttachments: [{ view: hdr.createView(), loadOp: 'load', storeOp: 'store' }], timestampWrites: tsFor('fog') });
    rf.setPipeline(P.fogDraw);
    rf.setBindGroup(0, G2.fog);
    rf.draw(3);
    rf.end();
  }

  // temporal anti-aliasing resolve
  const par = frameNo & 1;
  if (params.taa) {
    const pc = prevCam || { pos, right, up, fwd };
    const tf = Math.tan(fov / 2), asp = canvas.width / canvas.height;
    taaData.set([...pc.pos, tf, ...pc.right, asp, ...pc.up, checker, ...pc.fwd, 0,
      ...pos, 0, ...right, 0, ...up, 0, ...fwd, 0,
      traceW, traceH, taaReset || !prevCam ? 1 : 0, DBG.taaw ?? 0.1]);   // (?taaw: 1 no history, 2 show rejected history red, 3 show depth)
    device.queue.writeBuffer(TAAbuf, 0, taaData);
    dispatch(enc, P.taa, G2.taa[par], wgs(traceW, 8), wgs(traceH, 8), 1, 'taa');
    taaReset = false;
  } else taaReset = true;
  prevCam = { pos, right, up, fwd };
  // veiling glow: average the frame down and blur it at two scales for the present pass
  dispatch(enc, P.bloomDown, params.taa ? G2.bloomDownTaa[par] : G2.bloomDown, wgs(bloomQ[0], 8), wgs(bloomQ[1], 8), 1, 'present');
  dispatch(enc, P.bloomBlurH, G2.bloomBlur[0], wgs(bloomQ[0], 8), wgs(bloomQ[1], 8), 1, 'present');
  dispatch(enc, P.bloomBlurV, G2.bloomBlur[1], wgs(bloomQ[0], 8), wgs(bloomQ[1], 8), 1, 'present');
  dispatch(enc, P.bloomDown, G2.bloomDown2, wgs(bloomS[0], 8), wgs(bloomS[1], 8), 1, 'present');
  dispatch(enc, P.bloomBlurH, G2.bloomBlur[2], wgs(bloomS[0], 8), wgs(bloomS[1], 8), 1, 'present');
  dispatch(enc, P.bloomBlurV, G2.bloomBlur[3], wgs(bloomS[0], 8), wgs(bloomS[1], 8), 1, 'present');

  // surf report data (breaker heights), ~2 Hz, async
  const doReport = !report.busy && frameNo % 30 === 0;
  if (doReport) enc.copyBufferToBuffer(B.brkOut, 0, rRB, 0, rRB.size);

  const rp = enc.beginRenderPass({
    colorAttachments: [{ view: ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }],
    timestampWrites: tsFor('present'),
  });
  rp.setPipeline(P.present);
  rp.setBindGroup(0, params.taa ? G2.presentTaa[par] : G2.present);
  rp.draw(3);
  rp.end();
  if (profOn) enc.beginComputePass({ timestampWrites: { querySet: prof.qs, endOfPassWriteIndex: 1 } }).end();
  const slots = prof.slots, slotsOver = prof.over;
  if (profOn && slots.length) {
    enc.resolveQuerySet(prof.qs, 0, slots.length * 2, prof.res, 0);
    enc.copyBufferToBuffer(prof.res, 0, prof.rb, 0, slots.length * 16);
  }
  device.queue.submit([enc.finish()]);
  leafAfterFrame(rawDt);
  // photo capture: let TAA settle for a dozen frames at 2x, then grab the canvas in this same task
  if (photo.capture >= 2 && ++photo.frames >= 48) {
    const stamp = `${String(Math.floor(params.time)).padStart(2, '0')}${String(Math.floor((params.time % 1) * 60)).padStart(2, '0')}`;
    captureMul = 1; DBG.checker = photo.ck; params.autoScale = photo.auto; resize(); photo.capture = 0;
    $('flash').style.opacity = 0.7; setTimeout(() => ($('flash').style.opacity = 0), 90);
  }
  if (burstReq) {
    const q = burstReq, c = q.crop || [0, 0, canvas.width, canvas.height];
    if (q.k++ % q.every === 0) { q.frames.push(createImageBitmap(canvas, ...c)); q.dts.push(frameDt); }
    if (q.frames.length >= q.n) { burstReq = null; finishBurst(q).catch((e) => q.resolve({ saved: 'save failed: ' + (e?.message || e), change: [], dt: [] })); }
  }
  if (doProbe) {
    pBusy = true;
    const probeT = simTime, probeQ = pqData.slice();
    pRB.mapAsync(GPUMapMode.READ).then(() => {
      // a throw here must not leave the buffer mapped and the flag up: floaters would stop for the session. It still reaches fail() as a rejection.
      try {
        const pr = new Float32Array(pRB.getMappedRange().slice(0));
        probeSample(pr, probeQ, probeT);
        life.setProbes(pqS.out); ropes.setProbes(pqS.out);
        if (Number.isFinite(pr[CAM_PQ * 8])) camEta = pr[CAM_PQ * 8];
      } finally {
        pRB.unmap();
        pBusy = false;
      }
    });
  }
  if (doReport) {
    report.busy = true;
    rRB.mapAsync(GPUMapMode.READ).then(() => {
      const a = new Float32Array(rRB.getMappedRange());
      let active = 0, maxH = 0;
      for (let i = 0; i < C.NX * 2; i++) {
        const o = i * 8;   // slot: (zc, yc, yt, prog), (R, size, H0, age)
        if (a[o + 5] > 0.05) { active++; maxH = Math.max(maxH, Math.min(a[o + 6], 2.5)); }
      }
      rRB.unmap();
      report.active = active;
      report.peak = Math.max(maxH, report.peak * 0.985);
      if (active > 30) report.lastBarrel = performance.now();
      report.busy = false;
    });
  }
  if (now - (report.t || 0) > 500) { report.t = now; updateReport(now); }
  if (doAudio) {
    aBusy = true;
    const view = { zonePan: [], zoneDist: [], wind: params.wind, swellH: params.swellH, night: nightNow, dt: (now - lastAudio) / 1000 };
    lastAudio = now;
    for (let z = 0; z < 4; z++) {
      const l = listen((z + 0.5) * C.W / 4, 0, C.L * 0.62);
      view.zonePan.push(l.pan); view.zoneDist.push(l.dist);
    }
    aRB.mapAsync(GPUMapMode.READ).then(() => {
      const s = new Uint32Array(aRB.getMappedRange().slice(0));
      aRB.unmap();
      aBusy = false;
      lastStats = s;
      audio.update(s, view);
    });
  }
  if (profOn && slots.length) {
    prof.busy = true;
    prof.rb.mapAsync(GPUMapMode.READ).then(() => {
      const t = new BigInt64Array(prof.rb.getMappedRange());
      const acc = {};
      slots.forEach(([cat, w], i) => { acc[cat] = (acc[cat] || 0) + w * Number(t[i * 2 + 1] - t[i * 2]) / 1e6; });
      prof.rb.unmap();
      const span = acc.span;
      delete acc.span;
      // slots ran out: the passes after that point are unknown, not zero, so this frame says nothing. prof.t stays
      // old, which holds the pacing controller instead of letting it read stale times.
      if (slotsOver) { prof.busy = false; return; }
      for (const k in acc) prof.ms[k] = prof.ms[k] === undefined ? acc[k] : prof.ms[k] * 0.9 + acc[k] * 0.1;
      prof.span = prof.span === undefined ? span : prof.span * 0.9 + span * 0.1;
      const unt = span - Object.values(acc).reduce((a, b) => a + b, 0);   // the timer's ticks are coarse and sim counts n times: this reads to about a millisecond
      prof.untimed = prof.untimed === undefined ? unt : prof.untimed * 0.9 + unt * 0.1;
      // every pass was timed, so a category missing here did not run: it fades out instead of counting for ever
      for (const k in prof.ms) if (!(k in acc)) { prof.ms[k] *= 0.9; if (prof.ms[k] < 0.005) delete prof.ms[k]; }
      prof.t = performance.now();
      prof.busy = false;
    });
  }
  frameNo++;

  if (now - statT > 300) {
    statT = now;
    if (MOBILE) {   // phones: a small fps / render-scale readout for 10 s after load and after a triple tap
      if (!mob.el) { mob.el = document.createElement('div'); mob.el.setAttribute('aria-live', 'off');
        Object.assign(mob.el.style, { position: 'fixed', left: 'calc(env(safe-area-inset-left) + 8px)', top: 'calc(env(safe-area-inset-top) + 8px)', zIndex: 9,
          font: '11px/1.3 ui-monospace, monospace', color: '#fff', background: 'rgba(0,0,0,0.55)', padding: '3px 6px', borderRadius: '6px', pointerEvents: 'none' });
        document.body.appendChild(mob.el); }
      const on = performance.now() < mob.showUntil;
      mob.el.style.display = on ? 'block' : 'none';
      if (on) mob.el.textContent = `${fpsSmooth.toFixed(0)} fps · ${mob.ft.toFixed(0)} ms · scale ${(params.scale * dynScale).toFixed(2)} · ${traceW}×${traceH} · DPR ${Math.min(window.devicePixelRatio || 1, 2)} · sim ${steps}`;
    }
    const gpu = Object.entries(prof.ms);
    const tot = gpu.reduce((s, [, v]) => s + v, 0);
    const gpuTxt = gpu.length ? ` · GPU ${tot.toFixed(1)} ms (` + gpu.map(([k, v]) => `${k} ${v.toFixed(1)}`).join(', ') + ')' : '';
    $('stats').textContent = `${fpsSmooth.toFixed(0)} fps · ${traceW}×${traceH} traced · ${steps} sim steps/frame${gpuTxt}`;
  }
  // dynamic resolution: hold 60 fps by tracing fewer pixels when the GPU frame runs long (TAA smooths the
  // result) and more again when there is headroom; 10% steps, at most one a second, slower to rise
  dynT += rawDt;
  if (photo.on || INSPECT) { if (dynScale !== 1) { dynScale = 1; resize(); } pace2 = false; }   // (full resolution for photos and inspection)
  else if (MOBILE && params.autoScale) {
    // phones: with a GPU timer, the draw passes alone decide (the sim does not shrink with resolution): over 18 ms for 2 s
    // steps the traced size down to 0.6, under 11 ms for 4 s up to 1.0. Without one, the frame time decides, floor 0.7,
    // ceiling 0.9. No half-rate pacing.
    pace2 = false;
    mob.t += rawDt; mob.ft += (rawDt * 1000 - mob.ft) * 0.1;
    const timed = performance.now() - (prof.t || 0) < 500 && Object.keys(prof.ms).length > 0;
    const draw = timed ? DRAW_CATS.reduce((s, k) => s + (prof.ms[k] || 0), 0) : 0;
    const hiT = timed ? 18 : 33, loT = timed ? 11 : 22, lo = timed ? 0.6 : 0.7, hi = timed ? 1.0 : 0.9;
    const ms = timed ? draw : mob.ft;
    mob.slow = ms > hiT ? mob.slow + rawDt : 0;
    mob.fast = ms < loT ? mob.fast + rawDt : 0;
    const eff = params.scale * dynScale;
    if (mob.t > 3 && mob.slow > 2 && eff > lo + 0.005) { dynScale = Math.max(lo, Math.round((eff - 0.05) * 20) / 20) / params.scale; mob.slow = mob.fast = 0; resize(); }
    else if (mob.t > 3 && mob.fast > 4 && eff < hi - 0.005) { dynScale = Math.min(hi, Math.round((eff + 0.05) * 20) / 20) / params.scale; mob.slow = mob.fast = 0; resize(); }
  }
  else if (params.autoScale && dynT > 1 && performance.now() - (prof.t || 0) < 500) {
    const gpu = Object.values(prof.ms).reduce((a, b) => a + b, 0);
    if (gpu > 15 && dynScale > 0.65) { dynScale = Math.round((dynScale - 0.1) * 10) / 10; dynT = 0; resize(); }
    else if (gpu < 10.5 && dynScale < 1) { dynScale = Math.min(1, Math.round((dynScale + 0.1) * 10) / 10); dynT = -2; resize(); }
    pace2 = pace2 ? gpu > 14.5 : gpu > 16.5 && dynScale <= 0.65;
  }
  requestAnimationFrame(frame);
}
// Debug probe: total water volume, max depth, max surface elevation, foam coverage.
async function probe() {
  const rb = device.createBuffer({ size: N * 12, usage: SU.COPY_DST | SU.MAP_READ });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(B.h, 0, rb, 0, N * 4);
  enc.copyBufferToBuffer(B.b, 0, rb, N * 4, N * 4);
  enc.copyBufferToBuffer(B.foamA, 0, rb, N * 8, N * 4);
  device.queue.submit([enc.finish()]);
  await rb.mapAsync(GPUMapMode.READ);
  const a = new Float32Array(rb.getMappedRange());
  let vol = 0, hmax = 0, emax = -9, foamed = 0, nan = 0;
  for (let i = 0; i < N; i++) {
    const h = a[i], e = h + a[N + i];
    if (!Number.isFinite(h)) { nan++; continue; }
    vol += h; hmax = Math.max(hmax, h);
    if (h > 0.002) emax = Math.max(emax, e);
    if (a[2 * N + i] > 0.3) foamed++;
  }
  // shoreline profile along the centre column: wet extent and bed height every 2 m
  const ic = C.NX >> 1, prof = [];
  let runup = 0;
  for (let j = 0; j < C.NZ; j++) if (a[j * C.NX + ic] > 0.005) runup = j;
  for (let j = 0; j < C.NZ; j += C.NZ / 20) prof.push(+a[N + j * C.NX + ic].toFixed(2));
  // surf height: 99th-percentile crest above still water, by still-depth band (0.1-0.3, 0.3-0.6, 0.6-1.0, 1.0-2.0 m)
  const bands = [0.1, 0.3, 0.6, 1.0, 2.0], ex = [[], [], [], []];
  for (let i = 0; i < N; i += 3) {
    const d = tideNow - a[N + i];
    if (a[i] < 0.002) continue;
    for (let k = 0; k < 4; k++) if (d >= bands[k] && d < bands[k + 1]) ex[k].push(a[i] + a[N + i] - tideNow);
  }
  const crest = ex.map((v) => (v.length ? v.sort((x, y) => x - y)[Math.floor(v.length * 0.99)] : 0));
  rb.unmap(); rb.destroy();
  const dx = C.W / C.NX;
  return { t: +simTime.toFixed(2), volume: +(vol * dx * dx).toFixed(3), hmax: +hmax.toFixed(3), etaMax: +emax.toFixed(3), foamPct: +(100 * foamed / N).toFixed(2), nan,
    runupZ: +(runup * C.L / C.NZ).toFixed(2), bed: prof.join(' '), crest: crest.map((c) => +c.toFixed(2)) };
}
// Wave-reflection diagnostic ("eyes" for bounce-back). Samples the water for `sec` seconds and splits it
// into shoreward- and seaward-travelling parts with the linear shallow-water Riemann split:
//   eta+- = (eta' +- (h / c) w) / 2,  c = sqrt(g h),  w = shoreward (+z) velocity, eta' = elevation
// eta- is wave energy heading back out to sea. Returns the rms of each per 2 m band in z (sea -> shore),
// the reflection ratio rms(eta-)/rms(eta+), and saves a top-down heat map of rms(eta-) with the rocks
// outlined (comparisons/<name>.png).
async function reflScan(sec = 6, name = 'refl_scan') {
  const NXv = C.NX, NZv = C.NZ, NW = NXv * (NZv + 1);
  const rb = device.createBuffer({ size: N * 8 + NW * 4, usage: SU.COPY_DST | SU.MAP_READ });
  // per-cell moments of elevation e, velocity w and depth h, so the steady parts (wave setup, undertow)
  // are removed before splitting: only the oscillating, travelling waves are counted
  const Se = new Float64Array(N), Sw = new Float64Array(N), See = new Float64Array(N), Sww = new Float64Array(N), Sew = new Float64Array(N), Sh = new Float64Array(N), Nk = new Uint32Array(N);
  let n = 0;
  const t0 = performance.now();
  while (performance.now() - t0 < sec * 1000) {
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(B.h, 0, rb, 0, N * 4);
    enc.copyBufferToBuffer(B.b, 0, rb, N * 4, N * 4);
    enc.copyBufferToBuffer(B.w, 0, rb, N * 8, NW * 4);
    device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const a = new Float32Array(rb.getMappedRange().slice(0));
    rb.unmap();
    for (let j = 1; j < NZv - 1; j++) {
      for (let i = 0; i < NXv; i++) {
        const k = j * NXv + i, h = a[k];
        if (!(h > 0.03)) continue;
        const w = 0.5 * (a[2 * N + j * NXv + i] + a[2 * N + (j + 1) * NXv + i]);
        const e = h + a[N + k] - tideNow;
        Se[k] += e; Sw[k] += w; See[k] += e * e; Sww[k] += w * w; Sew[k] += e * w; Sh[k] += h; Nk[k]++;
      }
    }
    n++;
    await new Promise((r) => setTimeout(r, 90));
  }
  rb.destroy();
  // variances of the two travelling parts: eta+- = (e' +- s w') / 2 with s = h / c (mean depth)
  const sm = new Float64Array(N), sp = new Float64Array(N);
  for (let k = 0; k < N; k++) {
    const m = Nk[k];
    if (m < n * 0.9 || m < 3) continue;   // only cells wet the whole time
    const me = Se[k] / m, mw = Sw[k] / m, hb = Sh[k] / m;
    const ve = See[k] / m - me * me, vw = Sww[k] / m - mw * mw, cv = Sew[k] / m - me * mw;
    const sc = hb / Math.sqrt(9.81 * hb);
    sm[k] = Math.max(0, 0.25 * (ve + sc * sc * vw - 2 * sc * cv)) * n;
    sp[k] = Math.max(1e-12, 0.25 * (ve + sc * sc * vw + 2 * sc * cv)) * n;
  }
  // bands of 2 m along z
  const bands = [];
  for (let z0 = 0; z0 < C.L; z0 += 2) {
    let a2 = 0, b2 = 0, cnt = 0;
    for (let j = Math.floor(z0 / C.L * NZv); j < Math.floor((z0 + 2) / C.L * NZv); j++)
      for (let i = 0; i < NXv; i++) { const k = j * NXv + i; if (sp[k] > 0) { a2 += sm[k]; b2 += sp[k]; cnt++; } }
    // spread across the width: rocks show up as hot spots, a uniform value means the whole beach reflects
    let mx = 0;
    for (let i = 0; i < NXv; i += 8) { let s2 = 0, c2 = 0; for (let j = Math.floor(z0 / C.L * NZv); j < Math.floor((z0 + 2) / C.L * NZv); j++) { const k = j * NXv + i; if (sp[k] > 0) { s2 += sm[k]; c2++; } } if (c2) mx = Math.max(mx, Math.sqrt(s2 / c2 / n)); }
    if (cnt > NXv * 5) bands.push({ z: z0 + 1, out: +Math.sqrt(a2 / cnt / n).toFixed(4), in: +Math.sqrt(b2 / cnt / n).toFixed(4), R: +Math.sqrt(a2 / Math.max(b2, 1e-12)).toFixed(3), outMaxAcross: +mx.toFixed(4) });
  }
  // heat map: x across, z up the page (sea at the bottom), rms(eta-) in cm, rocks outlined
  const sc = 0.5, W = Math.ceil(NXv * sc), H = Math.ceil(NZv * sc * 0.5);
  const cv = document.createElement('canvas'); cv.width = W + 160; cv.height = H + 40;
  const g = cv.getContext('2d');
  g.fillStyle = '#111'; g.fillRect(0, 0, cv.width, cv.height);
  const img = g.createImageData(W, H);
  let vmax = 0.005;
  for (let k = 0; k < N; k += 7) if (sp[k] > 0) vmax = Math.max(vmax, Math.sqrt(sm[k] / n));
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const j = Math.floor((H - 1 - y) / H * NZv), i = Math.floor(x / W * NXv), k = j * NXv + i;
    const o = (y * W + x) * 4;
    if (!(sp[k] > 0)) { img.data[o] = 60; img.data[o + 1] = 52; img.data[o + 2] = 40; img.data[o + 3] = 255; continue; }
    const v = Math.min(1, Math.sqrt(sm[k] / n) / vmax);
    img.data[o] = 255 * Math.min(1, v * 2); img.data[o + 1] = 255 * Math.max(0, v * 2 - 1); img.data[o + 2] = 80 * (1 - v); img.data[o + 3] = 255;
  }
  g.putImageData(img, 0, 20);
  g.strokeStyle = '#7cf'; g.lineWidth = 1.5;
  for (const r of rocks) { g.beginPath(); g.arc(r.x / C.W * W, 20 + H - r.z / C.L * H, r.s * 0.8 / C.W * W, 0, 7); g.stroke(); }
  g.fillStyle = '#ddd'; g.font = '12px system-ui';
  g.fillText(`seaward-travelling wave rms (0 .. ${(vmax * 100).toFixed(1)} cm), ${sec}s, ${n} samples`, 4, 14);
  bands.forEach((b, i) => g.fillText(`z${String(b.z).padStart(2)}  R ${b.R.toFixed(2)}`, W + 10, 20 + H - b.z / C.L * H + 4));
  const blob = await new Promise((r) => cv.toBlob(r, 'image/png'));
  const why = await saveBlob(name, blob);
  return { samples: n, bands, saved: !why, ...(why ? { why } : {}) };
}
// seaweed: clump states and pile heights (debug)
async function probeKelp() {
  const rb = device.createBuffer({ size: 1024 * 32 + N * 16, usage: SU.COPY_DST | SU.MAP_READ });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(B.kelpA, 0, rb, 0, 1024 * 32);
  enc.copyBufferToBuffer(B.kh, 0, rb, 1024 * 32, N * 16);
  device.queue.submit([enc.finish()]);
  await rb.mapAsync(GPUMapMode.READ);
  const raw = rb.getMappedRange();
  const k = new Float32Array(raw, 0, 1024 * 8);
  const hgt = new Uint32Array(raw, 1024 * 32, N * 4);
  const act = Math.floor(1024 * params.seaweed);
  let floating = 0, stranded = 0, zs = 0, hmax = 0, covered = 0;
  for (let i = 0; i < act; i++) { if (k[i * 8 + 6] > 0) { stranded++; zs += k[i * 8 + 1]; } else floating++; }
  for (let i = 0; i < N * 4; i++) { if (hgt[i]) { covered++; hmax = Math.max(hmax, hgt[i]); } }
  rb.unmap(); rb.destroy();
  return { floating, stranded, meanStrandZ: +(zs / Math.max(stranded, 1)).toFixed(2), pileMax: hmax * 1e-4, coveredM2: +(covered * (C.W / C.NX / 2) ** 2).toFixed(2) };
}
async function probeBrk() {
  const n = C.NX * 4 * 16;
  const rb = device.createBuffer({ size: n, usage: SU.COPY_DST | SU.MAP_READ });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(B.brkOut, 0, rb, 0, n);
  device.queue.submit([enc.finish()]);
  await rb.mapAsync(GPUMapMode.READ);
  const a = new Float32Array(rb.getMappedRange());
  let cols = 0, maxH = 0, maxR = 0, zs = [];
  for (let i = 0; i < C.NX; i++) for (let s = 0; s < 2; s++) {
    const o = (i * 4 + s * 2) * 4;
    if (a[o + 5] > 0.01) { cols++; maxH = Math.max(maxH, a[o + 6]); maxR = Math.max(maxR, a[o + 4]); if (i % 64 === 0) zs.push(+a[o].toFixed(2)); }
  }
  rb.unmap(); rb.destroy();
  return { t: +simTime.toFixed(2), barrelCols: cols, maxH0: +maxH.toFixed(2), maxReach: +maxR.toFixed(2), zSample: zs };
}
// bedProbe(x, z, sec): the near-bed velocity, water depth and Shields stress at one spot over time
async function bedProbe(x = 6, z = 4, sec = 15) {
  const i = Math.floor(x / C.W * C.NX / 2), j = Math.floor(z / C.L * C.NZ / 2);
  const rb = device.createBuffer({ size: 256 * 3, usage: SU.COPY_DST | SU.MAP_READ });
  const out = [];
  const t0 = performance.now();
  while (performance.now() - t0 < sec * 1000) {
    const enc = device.createCommandEncoder();
    ['bedA', 'bedB', 'bedC'].forEach((t, k) => enc.copyTextureToBuffer({ texture: T[t], origin: [i, j] }, { buffer: rb, offset: k * 256, bytesPerRow: 256 }, [1, 1]));
    device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const a = new Float32Array(rb.getMappedRange().slice(0));
    rb.unmap();
    out.push({ t: +((performance.now() - t0) / 1000).toFixed(2), ux: +a[0].toFixed(3), uz: +a[1].toFixed(3), th: +a[2].toFixed(3), psi: +a[64].toFixed(1), skew: +a[65].toFixed(2), A: +a[67].toFixed(3), H: +a[128].toFixed(3), h: +a[131].toFixed(3) });
    await new Promise((r) => setTimeout(r, 100));
  }
  rb.destroy();
  const uz = out.map((o) => o.uz);
  return { samples: out.length, uzMax: Math.max(...uz), uzMin: Math.min(...uz), last: out[out.length - 1], series: out.filter((_, k) => k % 5 === 0).map((o) => o.uz) };
}
// eyes for the sea floor: bedScan('name') reads the near-bed flow back and saves heat maps (Shields stress,
// ripple regime, skewness, wave height, undertow) with stats per 2 m band along the beach
async function bedScan(name = 'bed_scan') {
  const BX = C.NX / 2, BZ = C.NZ / 2, bpr = BX * 16;
  const rb = device.createBuffer({ size: bpr * BZ * 3, usage: SU.COPY_DST | SU.MAP_READ });
  const enc = device.createCommandEncoder();
  ['bedA', 'bedB', 'bedC'].forEach((t, i) => enc.copyTextureToBuffer({ texture: T[t] }, { buffer: rb, offset: i * bpr * BZ, bytesPerRow: bpr }, [BX, BZ]));
  device.queue.submit([enc.finish()]);
  await rb.mapAsync(GPUMapMode.READ);
  const f = new Float32Array(rb.getMappedRange().slice(0));
  rb.unmap(); rb.destroy();
  const at = (t, k, c) => f[t * BX * BZ * 4 + k * 4 + c];
  const bands = [];
  for (let z0 = 0; z0 < C.L; z0 += 2) {
    let n = 0, mov = 0, th = 0, ps = 0, vor = 0, tra = 0, flat = 0, sk = 0, H = 0, ur = 0, A = 0, dep = 0;
    for (let j = Math.floor(z0 / C.L * BZ); j < Math.floor((z0 + 2) / C.L * BZ); j++) for (let i = 0; i < BX; i++) {
      const k = j * BX + i;
      if (!(at(2, k, 3) > 0.05) || !(at(1, k, 0) > 0)) continue;
      n++; const t = at(0, k, 3), p = at(1, k, 0);
      th += t; ps += p; if (t > 0.048) mov++;
      if (p < 40) vor++; else if (p < 240) tra++; else flat++;
      sk += at(1, k, 1); H += at(2, k, 0); ur += at(2, k, 1); A += at(1, k, 3); dep += at(2, k, 3);
    }
    if (n > BX * 2) bands.push({ z: z0 + 1, depth: +(dep / n).toFixed(2), H: +(H / n).toFixed(2), A: +(A / n).toFixed(2), theta: +(th / n).toFixed(3), moving: +(mov / n).toFixed(2), psi: Math.round(ps / n), regime: { vortex: +(vor / n).toFixed(2), transition: +(tra / n).toFixed(2), flat: +(flat / n).toFixed(2) }, skew: +(sk / n).toFixed(2), undertow: +(ur / n).toFixed(3) });
  }
  // heat maps: x across, z up the page (sea at the bottom)
  const W = BX, Hh = BZ / 2, gap = 12, panels = 5;
  const cv = document.createElement('canvas'); cv.width = (W + gap) * panels; cv.height = Hh + 36;
  const g = cv.getContext('2d');
  g.fillStyle = '#111'; g.fillRect(0, 0, cv.width, cv.height);
  const titles = ['Shields stress (log, 0.01-3)', 'ripple regime', 'skewness (-1..1)', 'wave height (0-0.8 m)', 'undertow (0-0.3 m/s)'];
  for (let pnl = 0; pnl < panels; pnl++) {
    const img = g.createImageData(W, Hh);
    for (let y = 0; y < Hh; y++) for (let x = 0; x < W; x++) {
      const j = Math.floor((Hh - 1 - y) / Hh * BZ), k = j * BX + x, o = (y * W + x) * 4;
      let rgb = [60, 52, 40];
      if (at(2, k, 3) > 0.05 && at(1, k, 0) > 0) {
        if (pnl === 0) { const v = Math.min(1, Math.max(0, (Math.log10(at(0, k, 3)) + 2) / 2.5)); rgb = [255 * Math.min(1, v * 2), 255 * Math.max(0, v * 2 - 1), 80 * (1 - v)]; if (at(0, k, 3) < 0.048) rgb = [30, 40, 90]; }
        else if (pnl === 1) { const p = at(1, k, 0); rgb = p < 40 ? [70, 130, 230] : p < 240 ? [90, 200, 110] : [240, 150, 60]; }
        else if (pnl === 2) { const v = Math.max(-1, Math.min(1, at(1, k, 1))); rgb = v > 0 ? [255 * v, 60, 60] : [60, 60, 255 * -v]; }
        else if (pnl === 3) { const v = Math.min(1, at(2, k, 0) / 0.8); rgb = [40 + 215 * v, 40 + 215 * v, 60 + 195 * v]; }
        else { const v = Math.min(1, at(2, k, 1) / 0.3); rgb = [40 + 215 * v, 80 + 100 * v, 60]; }
      }
      img.data[o] = rgb[0]; img.data[o + 1] = rgb[1]; img.data[o + 2] = rgb[2]; img.data[o + 3] = 255;
    }
    g.putImageData(img, pnl * (W + gap), 30);
    g.fillStyle = '#ddd'; g.font = '11px system-ui'; g.fillText(titles[pnl], pnl * (W + gap) + 2, 12);
  }
  g.fillText('regime: blue vortex ripples, green transition ripples, orange flat bed / sheet flow; Shields: dark blue = sand at rest', 2, 26);
  const blob = await new Promise((r) => cv.toBlob(r, 'image/png'));
  const why = await saveBlob(name, blob);
  bands.saved = !why;   // (bands stays the array its callers save)
  if (why) bands.why = why;
  return bands;
}
// eyes for the kelp shadow volume: per layer (top to bottom), the share of columns in shade and the
// mean sunlight left (red channel), read back from the GPU
async function kelpShadowScan() {
  const [nx, ny, nz] = [330, 48, 300], bpr = Math.ceil(nx * 4 / 256) * 256;
  const buf = device.createBuffer({ size: bpr * ny * nz, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer({ texture: T.kelpSh }, { buffer: buf, bytesPerRow: bpr, rowsPerImage: ny }, [nx, ny, nz]);
  device.queue.submit([enc.finish()]);
  await buf.mapAsync(GPUMapMode.READ);
  const a = new Uint8Array(buf.getMappedRange());
  const out = [];
  for (let y = 0; y < ny; y += 4) {
    let sum = 0, shaded = 0;
    for (let z = 0; z < nz; z++) for (let x = 0; x < nx; x++) { const v = a[(z * ny + y) * bpr + x * 4]; sum += v; if (v < 200) shaded++; }
    out.push(`layer ${y}: shaded ${(100 * shaded / (nx * nz)).toFixed(1)}%, mean ${(sum / (nx * nz) / 255).toFixed(3)}`);
  }
  buf.unmap(); buf.destroy();
  return out.join('\n');
}
async function kelpGridScan() {
  const nv = C.KGX * C.KGY * C.KGZ;
  const rb = device.createBuffer({ size: nv * 4, usage: SU.COPY_DST | SU.MAP_READ });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(B.kfg, 0, rb, 0, nv * 4);
  device.queue.submit([enc.finish()]);
  await rb.mapAsync(GPUMapMode.READ);
  const c = new Uint32Array(rb.getMappedRange());
  let used = 0, sum = 0, max = 0, over = 0;
  for (const v of c) { if (v) { used++; sum += v; max = Math.max(max, v); if (v > C.KG_CAP) over++; } }
  rb.unmap(); rb.destroy();
  return { ...kelpStats, voxelsUsed: used, meanPerVoxel: +(sum / Math.max(used, 1)).toFixed(1), maxPerVoxel: max, overflowing: over };
}
// Clean room: one kelp plant (the i-th, or the one with the most fronds) alone, in still, flat water with an
// even swell surge of known strength, on white with nothing added (no water, haze, caustics, particles,
// bloom, vignette, grain or TAA; full resolution), camera framed on it. Motion is then the asset's own.
function cleanRoom(i = -1, surge = 0.25) {
  if (i < 0) i = kelpPlants.reduce((b, p, k) => (p.f1 - p.f0 > kelpPlants[b].f1 - kelpPlants[b].f0 ? k : b), 0);
  const pl = kelpPlants[i];
  Object.assign(CLEAN, { on: true, f0: pl.f0, f1: pl.f1, surge, plant: i });
  INSPECT = true; params.taa = false; params.kelpForest = 1; params.extras = false; ensureInspect();
  life.props.length = 0;
  const bed = sandApprox(pl.z);
  Object.assign(cam, { yaw: Math.PI + 0.4, pitch: -0.05, dist: 2.4, tx: pl.x, ty: bed + 0.75, tz: pl.z });
  return { plant: i, fronds: pl.f1 - pl.f0, x: +pl.x.toFixed(2), z: +pl.z.toFixed(2), depth: +(-bed).toFixed(2) };
}
// clean room for the sea floor: only the sand and its ripples at (x, z), lit by a low inspection light
function cleanBed(x = 7, z = 4, dist = 0.9) {
  INSPECT = true; CLEAN.bed = true; CLEAN.shells = false; params.taa = false; ensureInspect();
  Object.assign(cam, { yaw: Math.PI + 0.3, pitch: 0.75, dist, tx: x, ty: sandApprox(z), tz: z });
}
// clean room for shells: every kind on a plain tray (white, or black with cleanBg('black')), one light, full
// detail. Rows: bean clam, purple olive, sand dollar, wavy chione, Pismo clam, pieces; columns: two whole,
// cupped / aperture up / upside down, half buried, broken, worn. cleanShells(row, col) frames one up close.
function cleanShells(row = -1, col = -1) {
  INSPECT = true; CLEAN.shells = true; CLEAN.bed = false; params.taa = false; ensureInspect();
  if (row < 0) Object.assign(cam, { yaw: Math.PI, pitch: 1.0, dist: 1.1, tx: 0.22, ty: 0, tz: 0.3 });
  else Object.assign(cam, { yaw: Math.PI + 0.3, pitch: 0.7, dist: 0.16, tx: (5 - col) * 0.1 + 0.05, ty: 0, tz: (5 - row) * 0.1 + 0.05 });
}
window.__beach = { kelpArrays: () => [kelpFr, kelpBl], ruNow: () => ru.slice(), puNow: () => pu.slice(), skyMapForTest: () => ({ device, skyLUT }), models: MODELS, strand: (kind) => life.strand(kind), scare: (x, z, r, k) => life.scare(x, z, r, k), cleanShells, cleanBed, cleanOff: () => { INSPECT = false; CLEAN.bed = false; CLEAN.shells = false; CLEAN.on = false; params.taa = true; }, bedScan, bedProbe, cleanRoom, cleanBg: (bg) => { CLEAN.black = bg === 'black'; }, cleanSurge: (u) => { CLEAN.surge = u; }, kelpPlants: () => kelpPlants.map((p, i) => ({ i, fronds: p.f1 - p.f0, x: +p.x.toFixed(1), z: +p.z.toFixed(1) })), pacing: () => ({ dynScale, pace2, traceW, traceH }), inspect: (on) => { INSPECT = on; params.taa = !on; if (on) ensureInspect(); }, lim: LIM, dbg: DBG, inspectReady: () => !!P.inspect, setBrush, reflScan, kelpShadowScan, kelpGridScan, burst, compileMs, cam, params, rocks, ropes, setTool, pour: (x, z, on, sand) => { if (sand) setTool('sand'); pourAt = [x, sandApprox(z), z]; pouring = on; }, probe, probeBrk, probeKelp, audio, life, photoEnter, photoExit, photoCapture, rogue, stats: () => lastStats, prof, resize: () => { traceW = 0; resize(); } };
setTool('auto');
applyPreset('Summer');
setExtras(false);   // photoreal test: just water, sand and rocks

// ?bench: a controlled test bench for building and judging the objects. Dead-calm sea, no wind,
// no clouds, sun fixed at 13:00, no intro, wildlife or birds; one object at a time in the same calm
// spot, a fixed three-quarter camera scaled to its size, and a freeze once it has settled, so every
// render is repeatable and nothing but the object changes between shots.
const BENCH_VIEW = { duck: 0.75, bigduck: 4.2, ring: 2.0, flamingo: 3.0, kayak: 5.0, boat: 5.4, leopard: 2.6, garibaldi: 0.85, bass: 1.0, stingray: 1.1 };
function bench(kind, variant = 0) {
  setPaused(false);
  life.props.length = 0; ropes.ropes.length = 0;
  let p;
  if (kind === 'leopard' || kind === 'garibaldi' || kind === 'bass' || kind === 'stingray') {
    // holds station (no swimming off)
    life.spawnCreature(kind);
    life.props.splice(1);
    p = life.props[0];
    if (kind === 'garibaldi') p.variant = variant;
    // cruising through the kelp, seen from under the water like the aquarium reference photo. A low
    // swell rocks the surface, which is what focuses the sun into moving dapples and shafts; a mid-morning
    // sun (the default summer day) slants them so they show from the side.
    Object.assign(params, { swellH: 0.3, wind: 0.5, time: 10.5, clarity: 1.0 });
    for (const k in params) sliderSync[k]?.();
    // side-on and swimming right, the camera looking up a little, the sun high to the upper left
    Object.assign(p, { x: 6, z: 5.5, y: tideNow - 0.6, yaw: 0.15 + Math.PI, pitch: 0.05, roll: 0, dir: 1, speed: 0, age: 0, hold: true });
    Object.assign(cam, { yaw: Math.PI + 0.25, pitch: -0.16, dist: BENCH_VIEW[kind] || 2.1, tx: 6, ty: tideNow - 0.58, tz: 5.5 });
    return p;
  }
  p = life.add(kind, 6, 8);
  p.yaw = 0.6;
  if (p.q) { p.q = [Math.cos(-0.3), 0, Math.sin(-0.3), 0]; p.w = [0, 0, 0]; p.vx = p.vy = p.vz = 0; }
  // aim at the middle of the object's height (the flamingo's head is ~0.9 m up)
  const lift = { flamingo: 0.58, duck: 0.04, bigduck: 0.35 }[kind] || 0.05;
  Object.assign(cam, { yaw: 0.9, pitch: 0.22, dist: (BENCH_VIEW[kind] || 3) * (kind === 'flamingo' ? 1.35 : 1), tx: 6, ty: tideNow + lift, tz: 8 });
  return p;
}
window.__beach.bench = bench;
window.__beach.setPaused = setPaused;
// (read-only handles for tools/recorder.js, the report's data recorder)
window.__beach.dev = { device, B, T, C, N, SU, time: () => simTime, tide: () => tideNow };/*PT*/
// what pt/pt.js needs from the host: handles and small setters, no behaviour of its own
window.__beach.pt = {
  P, V, B, T, C, SU, TU, device, params, life, cam, camS, camBasis, fov, dispatch, setPaused, setMode: ptSetMode, RUbuf, PUbuf, skyLUT, skyLUTv, linSamp, repSamp, B_rig, sandDetailV, duckColV, sharkColV, modelColV, modelSkinV, applyPreset, PRESETS, makeShaders: () => SH, compileMs,
  get G2() { return G2; }, hdr: () => hdr, depth: () => depthT, taa: () => taaT, frameNo: () => frameNo, trace: () => [traceW, traceH], isPaused: () => paused, ae,
  get PT() { return PT; }, set PT(v) { PT = v; },
  get ptSkip() { return ptSkip; }, set ptSkip(v) { ptSkip = v; },
  get ptFrozen() { return ptFrozen; }, set ptFrozen(v) { ptFrozen = v; },
  get ptNoPost() { return ptNoPost; }, set ptNoPost(v) { ptNoPost = v; },
  get dynScale() { return dynScale; }, set dynScale(v) { if (v !== dynScale) { dynScale = v; resize(); } },
  get grainsUntil() { return grainsUntil; }, set grainsUntil(v) { grainsUntil = v; },
  resetTaa: () => { taaReset = true; },
};
if (!MOBILE && new URLSearchParams(location.search).get('render') === 'ref') ptSetMode('ref');/*PT*/
window.__beach.leaf = leaf;
window.__beach.fog = fog; window.__beach.setFog = setFog; window.__beach.atm = atm; window.__beach.ae = ae; window.__beach.sunVec = () => skyState(params.time).sunTrue; window.__beach.sunTransmit = sunTransmit; window.__beach.setSunsetDay = setSunsetDay; window.__beach.sunset = sunset;
// read the sky map at directions, for tests against the measured tables
window.__beach.skyProbe = async (dirs) => {
  const rb = device.createBuffer({ size: 4096 * 256, usage: SU.COPY_DST | SU.MAP_READ });
  const e = device.createCommandEncoder();
  e.copyTextureToBuffer({ texture: skyLUT, mipLevel: 0 }, { buffer: rb, bytesPerRow: 4096 }, [512, 256, 1]);
  device.queue.submit([e.finish()]);
  await rb.mapAsync(GPUMapMode.READ);
  const u = new Uint16Array(rb.getMappedRange());
  const out = dirs.map((d) => { const n = Math.hypot(...d), y = d[1] / n, ph = Math.atan2(d[2], d[0]);
    const X = Math.min(511, Math.floor((ph / (2 * Math.PI) + 0.5) * 512)), Y = Math.min(255, Math.floor(Math.acos(y) / Math.PI * 256)), q = Y * 2048 + X * 4;
    return [halfF(u[q]), halfF(u[q + 1]), halfF(u[q + 2])]; });
  rb.unmap(); rb.destroy();
  return out;
};
window.__beach.sunAt = (el) => { const p = params; let lo = 12, hi = 24; for (let i = 0; i < 40; i++) { const m = (lo + hi) / 2, y = skyState(m).sunTrue[1]; if (Math.asin(y) * 57.2958 > el) lo = m; else hi = m; } return lo; };
// Sandbox tab: a separate test scene for the sand tools
addHTML('sandbox', `<h3>Sand sandbox</h3>
  <p class="note">A flat bed of dry sand with no sea, rocks or waves, for trying the sand tools.
  Dry sand pours into soft cones (~33 deg); damp it with the water bucket and it holds steep walls (~56 deg),
  like real beach sand.</p>
  <div class="btnrow"><button id="sbOpen">${SANDBOX ? 'Back to the beach' : 'Open the sandbox'}</button><button id="sbFlat">Flatten sand</button></div>
  <h3>Tools</h3>
  <div class="btnrow"><button id="sbDig">Dig <kbd>F</kbd></button><button id="sbSand">Pour sand <kbd>V</kbd></button><button id="sbWater">Pour water <kbd>G</kbd></button></div>
  <h3>Brush size <span class="note">[ and ]</span></h3>
  <div class="btnrow" id="sbBrush"><button data-w="0.05">S</button><button data-w="0.12">M</button><button data-w="0.25">L</button><button data-w="0.45">XL</button></div>
  <h3>Clean room</h3>
  <p class="note">One kelp plant on its own in still water with an even swell surge, drawn on plain white or black
  with nothing added (no water, haze, glow, grain or smoothing), to judge its shape and motion.</p>
  <div class="btnrow"><button id="crOpen">Open / close</button><button id="crBg">White / black</button><button id="crNext">Next plant</button><button id="crSurge">Surge on / off</button></div>
  <div class="btnrow"><button id="crShells">Shell tray</button></div>`);
$('sbOpen').onclick = () => { location.search = SANDBOX ? '' : '?sandbox'; };
$('crOpen').onclick = () => { location.search = CLEAN.on ? '' : '?cleanroom'; };
$('crBg').onclick = () => { CLEAN.black = !CLEAN.black; };
$('crNext').onclick = () => { if (CLEAN.on) cleanRoom((CLEAN.plant + 1) % kelpPlants.length, CLEAN.surge); };
$('crSurge').onclick = () => { CLEAN.surge = CLEAN.surge > 0 ? 0 : 0.25; };
$('crShells').onclick = () => { if (CLEAN.shells) { INSPECT = false; CLEAN.shells = false; params.taa = true; } else cleanShells(); };
$('sbFlat').onclick = () => $('resetSand').click();
$('sbDig').onclick = () => setTool('draw');
$('sbSand').onclick = () => setTool('sand');
$('sbWater').onclick = () => setTool('pour');
document.querySelectorAll('#sbBrush button').forEach((b) => (b.onclick = () => setBrush(+b.dataset.w)));
if (SANDBOX) {
  Object.assign(params, { swellH: 0, wind: 0, clouds: 0, sets: 0, irregular: 0, tideRange: 0, kelpForest: 0, seaweed: 0, time: 13, dayRate: 0, erosion: 0.5 });
  for (const k in params) sliderSync[k]?.();
  endIntro();
  setTab('sandbox');
  setTool('sand');
  $('report').style.display = 'none';   // no surf report in the sandbox
  setBrush(0.12);
}
if (INSPECT) { params.taa = false; ensureInspect(); }
if (new URLSearchParams(location.search).has('cleanroom')) {
  Object.assign(params, { swellH: 0, wind: 0, clouds: 0, cloudSpeed: 0, time: 13, dayRate: 0, sets: 0, irregular: 0 });
  for (const k in params) sliderSync[k]?.();
  endIntro();
  cleanRoom();
}
if (new URLSearchParams(location.search).has('bench')) {
  Object.assign(params, { swellH: 0, wind: 0, clouds: 0, cloudSpeed: 0, time: 13, dayRate: 0, sets: 0, irregular: 0, clarity: 1.8, kelpForest: 0.75 });
  for (const k in params) sliderSync[k]?.();
  endIntro();
  hintsOn = false;
}
$('loading').style.display = 'none';
requestAnimationFrame(frame);
})().catch((e) => {
  console.error(e);
  const box = document.getElementById('err'), load = document.getElementById('loading');
  if (box.querySelector('button')) return;   // a lost device's message and its Reload stay: this failure follows from that one
  box.textContent = 'The beach could not start: ' + (e?.message || e);
  box.style.display = 'block';
  load.style.display = 'none';
});
