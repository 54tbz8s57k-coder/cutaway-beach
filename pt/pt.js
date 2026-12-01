// The path tracer's module: loaded the first time the Render menu or a test asks for it, never before.
// Frozen state (P1), float readback, and the reference integrator on its bench scene with the furnace tests (P2). The beach is not in the integrator until P4.
import { pick, moduleOf, compute } from './lib.js';
import { CFG, MAT, ENV, PTU_SLOT, PATH_BYTES, PATHX_BYTES, STAT, PT_COMMON, PT_KERNELS, PT_RESOLVE, dumpWGSL } from './kernels_ref.js';
import { BENCH_WGSL } from './bench_scenes.js';
import { CPU_REF } from './cpu_ref.js';

let h = null;   // the host's handles (window.__beach.pt)
const API = window.__pt = { ready: false, compileMs: {}, mode: 'rt' };
const frames = async (n) => { for (let i = 0; i < n; i++) await new Promise((r) => requestAnimationFrame(r)); };
const hexOf = (buf) => [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, '0')).join('');
const sha = async (data) => hexOf(await crypto.subtle.digest('SHA-256', data));
// (save-server URL removed in this release)
const saveBin = async () => { throw new Error('save: dev only'); };   // (no save server in this release)

// ------------------------------------------------------------------ frozen state
let saved = null;
API.freeze = async () => {
  if (saved) return;
  const p = h.params;
  saved = { paused: h.isPaused(), particles: p.particles, autoScale: p.autoScale, dynScale: h.dynScale, grainsUntil: h.grainsUntil, writeBirds: h.life.writeBirds };
  h.setPaused(true);
  p.particles = false;
  h.grainsUntil = 0;
  h.life.writeBirds = (out) => { out.fill(0); return 0; };
  p.autoScale = false;
  h.dynScale = 1;
  // what eases on wall time carries on through a pause: the smoothed camera, and the under-water blend, which feeds the exposure and the medium's uniforms. Lock a settled state, not a point on those curves
  saved.settleFrames = await settle();
  // the smoothed camera can take a last rounding step after the uniforms have held for two windows: on bedShallow, about 6e-16 on three floats that belong at 0. Its easing has the target as a fixed point, so put it there and it cannot move again
  for (const k of Object.keys(h.cam)) h.camS[k] = h.cam[k];
  // exposure: one meter reading becomes the gain at once, then the meter (H8) and the blend (H9) stop with the rest, so no reading lands after the lock
  h.ae.snap = 1;
  for (let i = 0; i < 120 && h.ae.snap > 0; i++) await frames(1);
  saved.aeLocked = !(h.ae.snap > 0) && !h.ae.busy;
  h.ptFrozen = true;
  await frames(2);
};
// the uniforms holding still over two windows longer than the meter's period. Left out: the gain's own floats, which the snap sets next, jitter, checkerboard phase and frame number. Returns frames waited, or -1 if they never held
const FREEZE_RU_FREE = new Set([33, 37, 44, 45, 79]), FREEZE_PU_FREE = new Set([0, 2, 5]);
async function settle(window_ = 12, max = 60) {
  const B = window.__beach, now = () => [[...B.ruNow()], [...B.puNow()]];
  let last = now(), still = 0;
  for (let i = 1; i <= max; i++) {
    await frames(window_);
    const n = now();
    // the blend falls toward 0 for ever in relative terms, so PU 3 needs a margin; the rest must be equal
    const same = n[0].every((v, k) => FREEZE_RU_FREE.has(k) || Object.is(v, last[0][k])) && n[1].every((v, k) => FREEZE_PU_FREE.has(k) || (k === 3 ? Math.abs(v - last[1][k]) < 1e-6 : Object.is(v, last[1][k])));
    last = n;
    still = same ? still + 1 : 0;
    if (still >= 2) return i * window_;
  }
  return -1;
}
// what a capture was exposed with: the gain, its target, the sky fill and the floats the kernels and present read
API.exposure = () => { const a = h.ae, B = window.__beach; return { gain: a.gain, target: a.target, amb: [...a.amb], lastL: a.lastL, ru33: B.ruNow()[33], pu0: B.puNow()[0], pu5: B.puNow()[5], underT: B.puNow()[3], locked: !!saved?.aeLocked && h.ptFrozen, settleFrames: saved?.settleFrames ?? null }; };
API.thaw = async () => {
  if (!saved) return;
  const p = h.params;
  h.ptFrozen = false;
  h.setPaused(saved.paused);
  p.particles = saved.particles;
  p.autoScale = saved.autoScale;
  h.grainsUntil = saved.grainsUntil;
  h.life.writeBirds = saved.writeBirds;
  h.dynScale = saved.dynScale;
  saved = null;
  h.resetTaa();
};

// ------------------------------------------------------------------ ptDump: any float texture through textureLoad into a mappable buffer
const dumpPipes = {};
async function dumpPipe(kind) {
  if (!dumpPipes[kind]) {
    const code = dumpWGSL(kind), device = h.device;
    const layout = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: kind } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }] });
    const m = await moduleOf(device, code, 'ptDump ' + kind);
    const c = await compute(device, m, device.createPipelineLayout({ bindGroupLayouts: [layout] }), 'main');
    API.compileMs['ptDump ' + kind] = c.ms;
    dumpPipes[kind] = { pipe: c.pipe, layout };
  }
  return dumpPipes[kind];
}
// returns Float32Array of w * h * layers * ch. get: called in the same task as the encoding, so "the frame just finished" stays that frame
API.dump = async (texOrGet, { ch = 4, mip = 0 } = {}) => {
  const device = h.device;
  const peek = typeof texOrGet === 'function' ? texOrGet() : texOrGet;
  const kind = peek.dimension === '3d' ? '3d' : peek.depthOrArrayLayers > 1 ? '2d-array' : '2d';
  const dp = await dumpPipe(kind);
  const tex = typeof texOrGet === 'function' ? texOrGet() : texOrGet;
  const w = Math.max(1, tex.width >> mip), H = Math.max(1, tex.height >> mip), d = tex.depthOrArrayLayers, size = w * H * d * ch * 4;
  const out = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const rb = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const ub = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(ub, 0, new Int32Array([w, H, d, ch, mip, 0, 0, 0]));
  const grp = device.createBindGroup({ layout: dp.layout, entries: [{ binding: 0, resource: { buffer: ub } }, { binding: 1, resource: tex.createView({ dimension: kind, baseMipLevel: mip, mipLevelCount: 1 }) }, { binding: 2, resource: { buffer: out } }] });
  const enc = device.createCommandEncoder();
  const c = enc.beginComputePass();
  c.setPipeline(dp.pipe); c.setBindGroup(0, grp);
  c.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(H / 8), d);
  c.end();
  enc.copyBufferToBuffer(out, 0, rb, 0, size);
  device.queue.submit([enc.finish()]);
  await rb.mapAsync(GPUMapMode.READ);
  const f = new Float32Array(rb.getMappedRange().slice(0));
  rb.unmap(); rb.destroy(); out.destroy(); ub.destroy();
  f.info = { w, h: H, d, ch };
  return f;
};
const bufHash = async (b) => {
  const device = h.device, rb = device.createBuffer({ size: b.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = device.createCommandEncoder(); enc.copyBufferToBuffer(b, 0, rb, 0, b.size); device.queue.submit([enc.finish()]);
  await rb.mapAsync(GPUMapMode.READ);
  const s = await sha(rb.getMappedRange()); rb.unmap(); rb.destroy();
  return s;
};
// every texture and buffer the scene kernels read that a frozen state must hold still
const STATE_TEX = { render: 4, sand: 1, filmA: 4, kelpDn: 4, kelpSh: 4, caustic: 1, kelp: 4, flow: 4, vel: 4, brk: 4, drift: 4, ripTex: 4, bedA: 4, bedB: 4, bedC: 4, ripA: 2, ripB: 2 };
const STATE_BUF = ['kfd', 'kfg', 'parts', 'props', 'rope', 'kh', 'kd', 'h', 'b', 'sand', 'pk', 'foamA', 'wet', 'rockOut', 'kelpA', 'grains', 'brkOut', 'sedA', 'sedB', 'ripState', 'drift', 'bedMom', 'uvA', 'velC'];
API.stateHash = async () => {
  const out = {};
  for (const [k, ch] of Object.entries(STATE_TEX)) if (h.T[k]) { const f = await API.dump(h.T[k], { ch }); out['T.' + k] = await sha(f.buffer); }
  for (const k of STATE_BUF) if (h.B[k]) out['B.' + k] = await bufHash(h.B[k]);
  return out;
};
API.freezeTest = async (gap = 200) => {
  const B = window.__beach, ru0 = [...B.ruNow()], pu0 = [...B.puNow()];
  const a = await API.stateHash(), n0 = h.frameNo();
  await frames(gap);
  const b = await API.stateHash();
  const ru1 = [...B.ruNow()], pu1 = [...B.puNow()];
  const diff = (x, y) => x.flatMap((v, i) => (v === y[i] || (v !== v && y[i] !== y[i]) ? [] : [i]));
  // how far each moved float went, so that a small step can be told from a real one. Jitter, checkerboard phase and frame number move by design, and are left out of the sizes
  const size = (x, y, free) => diff(x, y).filter((i) => !free.has(i)).map((i) => ({ i, from: x[i], to: y[i], abs: Math.abs(y[i] - x[i]), rel: x[i] !== 0 ? Math.abs((y[i] - x[i]) / x[i]) : null }));
  const moved = Object.keys(a).filter((k) => a[k] !== b[k]);
  return { frames: h.frameNo() - n0, compared: Object.keys(a).length, moved, same: Object.keys(a).filter((k) => a[k] === b[k]), ruMoved: diff(ru0, ru1), puMoved: diff(pu0, pu1), ruChange: size(ru0, ru1, new Set([44, 45, 79])), puChange: size(pu0, pu1, new Set([2])), exposure: API.exposure() };
};

// ------------------------------------------------------------------ captures
// the ray tracer's linear output after TAA, or its raw HDR, as RGB float32
API.frameFloat = (which = 'taa') => API.dump(() => { API.lastFrame = h.frameNo(); return which === 'taa' && h.params.taa ? h.taa()[(h.frameNo() - 1) & 1] : which === 'depth' ? h.depth() : h.hdr(); }, { ch: which === 'depth' ? 1 : 3 });
API.capture = async (name, which = 'taa') => {
  const f = await API.frameFloat(which);
  await saveBin(name + '.bin', f.buffer);
  return { name: name + '.bin', ...f.info, bytes: f.byteLength, frame: API.lastFrame, exposure: API.exposure() };
};
// RT capture: shipping settings, 48 settled frames on the frozen state
API.captureRT = async (name, settle = 48) => {
  await API.freeze();
  await frames(settle);
  return API.capture(name, 'taa');
};

// ------------------------------------------------------------------ the integrator's kernels
let kern = null;
async function kernels() {
  if (kern) return kern;
  const device = h.device, SH = h.makeShaders();
  const rngText = pick(SH.trace, ['rnd', 'pcg']);   // PCG from the beach's own
  const code = PT_COMMON + rngText.text + '\n' + BENCH_WGSL + PT_KERNELS;
  const module = await moduleOf(device, code, 'pt reference');
  const vis = GPUShaderStage.COMPUTE;
  const layout = device.createBindGroupLayout({ label: 'pt ref', entries: [
    { binding: 0, visibility: vis, buffer: { type: 'uniform', hasDynamicOffset: true } },
    ...[1, 2, 3, 4, 5].map((b) => ({ binding: b, visibility: vis, buffer: { type: 'storage' } }))] });
  const pl = device.createPipelineLayout({ label: 'pt ref', bindGroupLayouts: [layout] });
  const t0 = performance.now();
  const [gen, ext, shd, spl] = await Promise.all(['ptGen', 'ptExtend', 'ptShade', 'ptSplat'].map((e) => compute(device, module, pl, e)));
  const rm = await moduleOf(device, PT_RESOLVE, 'pt resolve');
  const rl = device.createBindGroupLayout({ label: 'pt resolve', entries: [
    { binding: 0, visibility: vis, buffer: { type: 'uniform' } },
    { binding: 1, visibility: vis, buffer: { type: 'read-only-storage' } }, { binding: 2, visibility: vis, buffer: { type: 'read-only-storage' } },
    { binding: 3, visibility: vis, storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' } },
    { binding: 4, visibility: vis, storageTexture: { access: 'write-only', format: 'r32float', viewDimension: '2d' } }] });
  const res = await compute(device, rm, device.createPipelineLayout({ bindGroupLayouts: [rl] }), 'ptResolve');
  Object.assign(API.compileMs, { ptGen: gen.ms, ptExtend: ext.ms, ptShade: shd.ms, ptSplat: spl.ms, ptResolve: res.ms, refWallMs: Math.round(performance.now() - t0), refChars: code.length });
  kern = { layout, gen: gen.pipe, ext: ext.pipe, shd: shd.pipe, spl: spl.pipe, res: res.pipe, rl };
  return kern;
}

// one accumulating run: its paths, accumulation A and B, uniforms and counters
function makeRun(w, H, capacity) {
  const device = h.device, SU = GPUBufferUsage;
  const big = (n) => device.createBuffer({ size: n, usage: SU.STORAGE | SU.COPY_SRC | SU.COPY_DST });
  const r = { w, H, capacity, paths: big(capacity * PATH_BYTES), pathsX: big(capacity * PATHX_BYTES), accA: big(w * H * 16), accB: big(w * H * 16), stat: big(STAT.length * 4),
    ub: device.createBuffer({ size: PTU_SLOT * 128, usage: SU.UNIFORM | SU.COPY_DST }), sample: 0, frame: 1 };
  r.group = device.createBindGroup({ layout: kern.layout, entries: [
    { binding: 0, resource: { buffer: r.ub, size: PTU_SLOT } }, { binding: 1, resource: { buffer: r.paths } }, { binding: 2, resource: { buffer: r.pathsX } },
    { binding: 3, resource: { buffer: r.accA } }, { binding: 4, resource: { buffer: r.accB } }, { binding: 5, resource: { buffer: r.stat } }] });
  r.destroy = () => [r.paths, r.pathsX, r.accA, r.accB, r.stat, r.ub].forEach((b) => b.destroy());
  return r;
}
const FU = new ArrayBuffer(PTU_SLOT), FUu = new Uint32Array(FU), FUf = new Float32Array(FU);
// the uniform: words 0-19 are integers and control, words from 20 the bench's camera, light and material
function writeU(r, slot, t, ctl) {
  FUu.fill(0);
  FUu.set([r.frame, ctl.sampleBase, ctl.spp, ctl.pathCount, ctl.x0, ctl.y0, ctl.tw, ctl.th, r.w, r.H, t.bounces, t.config || 0, ctl.splatFirst || 0, ctl.splatCount || 0]);
  FUf[14] = t.skyGain || 2.6;
  FUu[15] = t.scene || 0;
  FUu[16] = t.mat || 0;
  FUu[17] = ctl.sampleOfSplat || 0;
  FUu[18] = t.envMode || 0;
  const cam = camOf(t, r);
  FUf.set(cam.pos, 20); FUf[23] = cam.tf;
  FUf.set(cam.fwd, 24); FUf[27] = r.w / r.H;
  FUf.set(cam.right, 28); FUf.set(cam.up, 32);
  FUf.set(t.env || [0, 0, 0], 36);
  const sd = t.sunDir || [0, 1, 0], th = t.sunRad || 0;
  FUf.set(sd, 40); FUf[43] = Math.cos(th);
  const E = t.sunE || [0, 0, 0];
  FUf.set(E, 44); FUf[47] = th > 0 ? Math.PI * Math.sin(th) ** 2 : 0;
  FUf[48] = Math.tan(th); FUf[49] = 4 * Math.PI * Math.sin(th / 2) ** 2;
  FUf.set(t.albedo || [1, 1, 1], 52); FUf[55] = t.alpha || 0;
  FUf.set(t.sigma || [0, 0, 0], 56); FUf[59] = t.ior || 1.33;
  h.device.queue.writeBuffer(r.ub, slot * PTU_SLOT, FU);
}
const nrm = (a) => { const l = Math.hypot(...a); return a.map((v) => v / l); };
const crs = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
function camOf(t) {
  const pos = t.cam || [0, 0, 4], at = t.at || [0, 0, 0], fwd = nrm([at[0] - pos[0], at[1] - pos[1], at[2] - pos[2]]);
  const right = nrm(crs(fwd, [0, 1, 0])), up = crs(right, fwd);
  return { pos, fwd, right, up, tf: Math.tan((t.fovDeg || 40) * Math.PI / 360) };
}
// encode one batch: a tile of tw x th pixels at (x0, y0), spp samples of each. Gen, then extend and shade per bounce, a final extend for the last shadow rays, then one splat per sample
function encodeBatch(enc, r, t, x0, y0, tw, th, spp) {
  const count = tw * th * spp;
  writeU(r, 0, t, { sampleBase: r.sample, spp, pathCount: count, x0, y0, tw, th });
  for (let s = 0; s < spp; s++) writeU(r, 1 + s, t, { sampleBase: r.sample, spp, pathCount: count, x0, y0, tw, th, splatFirst: s * tw * th, splatCount: tw * th, sampleOfSplat: r.sample + s });
  const c = enc.beginComputePass({ label: 'pt ref' });
  c.setBindGroup(0, r.group, [0]);
  const go = (pipe) => { c.setPipeline(pipe); c.dispatchWorkgroups(Math.ceil(count / 64)); };
  go(kern.gen);
  for (let b = 0; b < t.bounces; b++) { go(kern.ext); go(kern.shd); }
  go(kern.ext);
  c.setPipeline(kern.spl);
  for (let s = 0; s < spp; s++) { c.setBindGroup(0, r.group, [(1 + s) * PTU_SLOT]); c.dispatchWorkgroups(Math.ceil(tw * th / 64)); }
  c.end();
  r.sample += spp;
}
// accumulate to spp over the whole image. Each submit holds at most capacity paths and a ray cap, so none runs long; the cap follows the measured submit time, aiming under 100 ms
async function accumulate(r, t, spp, opts = {}) {
  const device = h.device, T = { maxMs: 0, submits: 0, ms: 0 };
  r.rayCap = r.rayCap || opts.rayCap || 4e6;
  while (r.sample < spp) {
    const perPixel = Math.max(1, Math.min(spp - r.sample, 64, Math.floor(Math.min(r.capacity, r.rayCap / Math.max(t.bounces, 1)) / (r.w * r.H))));
    const enc = device.createCommandEncoder();
    if (r.w * r.H * perPixel <= r.capacity && r.w * r.H * perPixel * t.bounces <= r.rayCap * 1.01) {
      encodeBatch(enc, r, t, 0, 0, r.w, r.H, perPixel);
    } else {
      // scan-order tiles of rows at one sample per pixel
      const rows = Math.max(1, Math.min(r.H, Math.floor(Math.min(r.capacity, r.rayCap / Math.max(t.bounces, 1)) / r.w)));
      for (let y = 0; y < r.H; y += rows) { const e2 = device.createCommandEncoder(); const s0 = r.sample; encodeBatch(e2, r, t, 0, y, r.w, Math.min(rows, r.H - y), 1); r.sample = s0; const t0 = performance.now(); device.queue.submit([e2.finish()]); await device.queue.onSubmittedWorkDone(); const ms = performance.now() - t0; r.lastMs = ms; T.maxMs = Math.max(T.maxMs, ms); T.ms += ms; T.submits++; }
      r.sample += 1;
      adapt(r, T);
      continue;
    }
    const t0 = performance.now();
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    const ms = performance.now() - t0;
    T.maxMs = Math.max(T.maxMs, ms); T.ms += ms; T.submits++;
    r.lastMs = ms;
    adapt(r, T);
  }
  return T;
}
function adapt(r, T) { if (r.lastMs > 80) r.rayCap = Math.max(1e5, r.rayCap * 0.7); else if (r.lastMs < 30) r.rayCap = Math.min(4e7, r.rayCap * 1.25); }

async function readBuf(b, bytes) {
  const device = h.device, rb = device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const e = device.createCommandEncoder(); e.copyBufferToBuffer(b, 0, rb, 0, bytes); device.queue.submit([e.finish()]);
  await rb.mapAsync(GPUMapMode.READ);
  const out = rb.getMappedRange().slice(0); rb.unmap(); rb.destroy();
  return out;
}
async function readRun(r) {
  const [a, b, s] = await Promise.all([readBuf(r.accA, r.w * r.H * 16), readBuf(r.accB, r.w * r.H * 16), readBuf(r.stat, STAT.length * 4)]);
  const st = {}; new Uint32Array(s).forEach((v, i) => { st[STAT[i]] = v; });
  return { a: new Float32Array(a), b: new Float32Array(b), stat: st };
}
// camera ray through a point of a pixel (its centre by default), for masks and expected images in JS
function pixDir(t, r, x, y, sx = 0.5, sy = 0.5) {
  const c = camOf(t), nx = ((x + sx) / r.w) * 2 - 1, ny = ((y + sy) / r.H) * 2 - 1;
  return nrm([0, 1, 2].map((i) => c.fwd[i] + c.right[i] * nx * c.tf * (r.w / r.H) - c.up[i] * ny * c.tf));
}
const SPHERE = (o, d) => { const b = o[0] * d[0] + o[1] * d[1] + o[2] * d[2], cc = o[0] * o[0] + o[1] * o[1] + o[2] * o[2] - 1; return b * b - cc > 0; };
const BOX08 = (o, d) => { let a = -1e9, b = 1e9; for (let i = 0; i < 3; i++) { const t0 = (-0.8 - o[i]) / d[i], t1 = (0.8 - o[i]) / d[i]; a = Math.max(a, Math.min(t0, t1)); b = Math.min(b, Math.max(t0, t1)); } return a < b && b > 0; };
function maskOf(t, r) {
  if (t.maskArr) return t.maskArr;
  const m = new Uint8Array(r.w * r.H);
  const o = camOf(t).pos;
  if (t.mask === 'sphere') { for (let y = 0; y < r.H; y++) for (let x = 0; x < r.w; x++) m[y * r.w + x] = SPHERE(o, pixDir(t, r, x, y)) ? 1 : 0; }
  else if (t.mask === 'box') { for (let y = 0; y < r.H; y++) for (let x = 0; x < r.w; x++) m[y * r.w + x] = BOX08(o, pixDir(t, r, x, y)) ? 1 : 0; }
  else if (t.mask === 'escaping') { const cc = Math.sqrt(1 - 1 / (t.ior * t.ior)) + 0.012; for (let y = 0; y < r.H; y++) for (let x = 0; x < r.w; x++) { const d = pixDir(t, r, x, y); m[y * r.w + x] = Math.max(Math.abs(d[0]), Math.abs(d[1]), Math.abs(d[2])) >= cc ? 1 : 0; } }
  else m.fill(1);
  return m;
}
// the image's mean per channel over a mask, and A against B
function measure(t, r, d) {
  const m = maskOf(t, r), s = [0, 0, 0], so = [0, 0, 0]; let n = 0, no = 0, cnt = 0, mse = 0, maxDev = 0;
  for (let i = 0; i < r.w * r.H; i++) {
    const na = d.a[i * 4 + 3], nb = d.b[i * 4 + 3], tot = na + nb;
    cnt += tot;
    const px = [0, 1, 2].map((c) => (d.a[i * 4 + c] + d.b[i * 4 + c]) / Math.max(tot, 1));
    for (let c = 0; c < 3; c++) { if (na > 0 && nb > 0) { const dd = d.a[i * 4 + c] / na - d.b[i * 4 + c] / nb; mse += dd * dd; } }
    if (m[i]) { for (let c = 0; c < 3; c++) { s[c] += px[c]; maxDev = Math.max(maxDev, Math.abs(px[c] - (t.expect ? t.expect[c] : 1))); } n++; } else { for (let c = 0; c < 3; c++) so[c] += px[c]; no++; }
  }
  return { mean: s.map((v) => v / Math.max(n, 1)), meanOutside: no ? so.map((v) => v / no) : null, pixels: n, pixelsOutside: no, sppMean: cnt / (r.w * r.H), abMse: mse / (3 * r.w * r.H), maxPixelDev: maxDev };
}

// ------------------------------------------------------------------ rows that do not cancel: an expected image in JS, or another estimator of the same integral, compared region by region
// Fresnel from the s and p amplitudes, a different form from the kernel's, so a slip in either shows
const fresnelSP = (cosI, ni, nt) => {
  const s2 = (ni / nt) ** 2 * (1 - cosI * cosI);
  if (s2 >= 1) return 1;
  const cosT = Math.sqrt(1 - s2), rs = (ni * cosI - nt * cosT) / (ni * cosI + nt * cosT), rp = (nt * cosI - ni * cosT) / (nt * cosI + ni * cosT);
  return 0.5 * (rs * rs + rp * rp);
};
const schlickSP = (cosI, ni, nt) => {
  const s2 = (ni / nt) ** 2 * (1 - cosI * cosI);
  if (s2 >= 1) return 1;
  return 0.02 + 0.98 * (1 - (ni < nt ? cosI : Math.sqrt(1 - s2))) ** 5;
};
const envOf = (t, d) => { const c = t.env, m = t.envMode || 0; return m === ENV.UPPER ? (d[1] > 0 ? c : [0, 0, 0]) : m === ENV.LOWER ? (d[1] < 0 ? c : [0, 0, 0]) : m === ENV.LINEAR ? c.map((v, i) => v * (0.5 + 0.5 * d[i])) : c; };
const THETA_MAX = 80 * Math.PI / 180;   // past this the march creeps along the half-space, and that is not what these rows test. A ray that runs out of steps is counted in stat.marchCap
// the half-space y < 0: a camera ray's expected radiance, F env(R) + (1 - F) (ni / nt)^2 env(T). 1 at total internal reflection. null outside the tested range
function halfSpaceAt(t) {
  const above = t.cam[1] > 0, ni = above ? 1 : t.ior, nt = above ? t.ior : 1, eta = ni / nt, fr = t.config & CFG.SCHLICK ? schlickSP : fresnelSP;
  return (d) => {
    const cosI = Math.abs(d[1]);
    if (Math.acos(Math.min(cosI, 1)) > THETA_MAX) return null;
    const F = fr(cosI, ni, nt), R = envOf(t, [d[0], -d[1], d[2]]), s2 = eta * eta * (1 - cosI * cosI);
    if (s2 >= 1) return R;
    const Tv = envOf(t, nrm([eta * d[0], Math.sign(d[1]) * Math.sqrt(1 - s2), eta * d[2]]));
    return R.map((v, c) => F * v + (1 - F) * eta * eta * Tv[c]);
  };
}
const sphereSpan = (o, d, c, rad) => { const f = [o[0] - c[0], o[1] - c[1], o[2] - c[2]], b = f[0] * d[0] + f[1] * d[1] + f[2] * d[2], q = b * b - (f[0] * f[0] + f[1] * f[1] + f[2] * f[2] - rad * rad); if (q <= 0) return null; const s = Math.sqrt(q), t0 = -b - s, t1 = -b + s; return t1 > 0 ? [Math.max(t0, 0), t1] : null; };
const boxHit = (o, d, c, he) => { let a = -1e9, b = 1e9; for (let i = 0; i < 3; i++) { const t0 = (c[i] - he - o[i]) / d[i], t1 = (c[i] + he - o[i]) / d[i]; a = Math.max(a, Math.min(t0, t1)); b = Math.min(b, Math.max(t0, t1)); } return a < b && b > 0; };
// scene 3, first hit on the plane, direct sun only: albedo (E / pi) N.L exp(-sigma chord), on the part of the plane inside the sphere's shadow, where the shadow ray crosses the medium
function shadowTrAt(t) {
  const S = [-0.75, 0.6, 0], B = [0.8, 0.45, -0.3], o = t.cam, L = t.sunDir;
  return (d) => {
    if (d[1] >= 0 || sphereSpan(o, d, S, 0.6) || boxHit(o, d, B, 0.45)) return null;
    const a = -o[1] / d[1], p = [o[0] + d[0] * a, 0, o[2] + d[2] * a];
    const q = sphereSpan(p, L, S, 0.6);
    if (!q || boxHit(p, L, B, 0.45) || q[1] - q[0] < 0.1) return null;
    return t.albedo.map((v, c) => v * (t.sunE[c] / Math.PI) * L[1] * Math.exp(-t.sigma[c] * (q[1] - q[0])));
  };
}
// a very smooth GGX sphere at the origin: the mirror direction's environment, world axes, away from the silhouette. Samplers agreeing cannot show a wrong frame, since both read the sky through it
function sphereMirrorAt(t) {
  const o = t.cam;
  return (d) => {
    const q = sphereSpan(o, d, [0, 0, 0], 1);
    if (!q || q[0] <= 0) return null;
    const n = o.map((v, i) => v + d[i] * q[0]), c = -(d[0] * n[0] + d[1] * n[1] + d[2] * n[2]);
    if (Math.acos(Math.min(c, 1)) > 60 * Math.PI / 180) return null;
    return envOf(t, nrm(d.map((v, i) => v + 2 * c * n[i])));
  };
}
// the expected image, box filtered as ptGen's jitter is. A pixel counts only if all its subsamples are in the tested range
function fieldOf(t, r) {
  const at = { halfSpace: halfSpaceAt, shadowTr: shadowTrAt, sphereMirror: sphereMirrorAt }[t.field](t), N = 6, e = new Float32Array(r.w * r.H * 3), mask = new Uint8Array(r.w * r.H);
  for (let y = 0; y < r.H; y++) for (let x = 0; x < r.w; x++) {
    const s = [0, 0, 0]; let ok = true;
    for (let j = 0; j < N && ok; j++) for (let i = 0; i < N && ok; i++) { const v = at(pixDir(t, r, x, y, (i + 0.5) / N, (j + 0.5) / N)); if (!v) ok = false; else for (let c = 0; c < 3; c++) s[c] += v[c]; }
    if (ok) { const k = y * r.w + x; mask[k] = 1; for (let c = 0; c < 3; c++) e[k * 3 + c] = s[c] / (N * N); }
  }
  return { e, mask };
}
// per region: mean, its standard error from A against B, and the expected mean. Regions are 5 degree bands of incidence, or a grid over the image
function regions(t, r, d, mask, e) {
  const bins = new Map(), all ={ n: 0, s: [0, 0, 0], v: [0, 0, 0], e: [0, 0, 0] };
  for (let y = 0; y < r.H; y++) for (let x = 0; x < r.w; x++) {
    const i = y * r.w + x;
    if (!mask[i]) continue;
    let key = 'g' + Math.floor(x * 8 / r.w) + '_' + Math.floor(y * 8 / r.H);
    if (t.bins === 'theta') { const dir = pixDir(t, r, x, y), th = Math.acos(Math.min(Math.abs(dir[1]), 1)) * 180 / Math.PI; key = 't' + Math.floor(th / 5) * 5; }
    let b = bins.get(key);
    if (!b) bins.set(key, (b = { n: 0, s: [0, 0, 0], v: [0, 0, 0], e: [0, 0, 0] }));
    const na = d.a[i * 4 + 3], nb = d.b[i * 4 + 3], tot = Math.max(na + nb, 1);
    for (const g of [b, all]) g.n++;
    for (let c = 0; c < 3; c++) {
      const px = (d.a[i * 4 + c] + d.b[i * 4 + c]) / tot, dd = na > 0 && nb > 0 ? d.a[i * 4 + c] / na - d.b[i * 4 + c] / nb : 0, w = na * nb / (tot * tot);
      for (const g of [b, all]) { g.s[c] += px; g.v[c] += dd * dd * w; if (e) g.e[c] += e[i * 3 + c]; }
    }
  }
  const fin = (g) => ({ n: g.n, mean: g.s.map((v) => v / Math.max(g.n, 1)), se: g.v.map((v) => Math.sqrt(v) / Math.max(g.n, 1)), want: g.e.map((v) => v / Math.max(g.n, 1)) });
  return { all: fin(all), bins: new Map([...bins].map(([k, g]) => [k, fin(g)])) };
}
// a row against the independent CPU tracer (tools/pt_cpu_ref.py), which shares no code with pt/: its stored regions take the place of a reference row's
function cpuRef(t) {
  if (!t.ref?.startsWith('cpu:')) return null;
  const c = CPU_REF[t.ref.slice(4)];
  if (!c) throw new Error('no CPU reference ' + t.ref);
  return { all: c.all, bins: new Map(Object.entries(c.bins)) };
}
// a difference is accepted within the row's tolerance or within Z_MAX standard errors. A row whose noise, not its tolerance, sets that limit says so, as underpowered
const Z_MAX = 5;
function judged(t, regs, ref, spp, stat, T, w, H) {
  const cmp = (g, want, seW, tol) => g.mean.map((v, c) => { const diff = v - want[c], se = Math.hypot(g.se[c], seW ? seW[c] : 0), lim = Math.max(tol * Math.abs(want[c]), Z_MAX * se, t.absTol || 0); return { diff, se, rel: Math.abs(want[c]) > 1e-9 ? diff / want[c] : (diff === 0 ? 0 : Infinity), z: se > 0 ? Math.abs(diff) / se : (diff === 0 ? 0 : Infinity), ok: Math.abs(diff) <= lim, under: Z_MAX * se > tol * Math.abs(want[c]) && Math.abs(want[c]) > 1e-9 }; });
  const out = { name: t.name, group: t.group, res: [w, H], spp, mean: regs.all.mean, seMean: regs.all.se, pixels: regs.all.n, stat, submits: T.submits, maxSubmitMs: +T.maxMs.toFixed(1), totalMs: +T.ms.toFixed(0), tolPct: t.tol * 100 };
  if (t.reference || (t.ref && !ref)) { out.role = 'reference'; out.pass = stat.nan === 0 && regs.all.n > 0; return { out, keep: regs }; }
  const want = t.ref ? ref.all.mean : regs.all.want, wantSe = t.ref ? ref.all.se : null;
  out.against = t.ref || 'analytic';
  out.expect = want;
  const m = cmp(regs.all, want, wantSe, t.tol);
  out.errPct = m.map((x) => +(x.rel * 100).toFixed(4));
  out.z = m.map((x) => +x.z.toFixed(2));
  let worst = null, fails = 0;
  const binRows = [];
  for (const [k, g] of regs.bins) {
    const rb = t.ref ? ref.bins.get(k) : null, wb = t.ref ? rb.mean : g.want, sb = t.ref ? rb.se : null, cb = cmp(g, wb, sb, t.binTol ?? 0.01);
    cb.forEach((x, c) => { if (!x.ok) fails++; if (!worst || x.z > worst.z) worst = { bin: k, ch: c, mean: +g.mean[c].toFixed(5), want: +wb[c].toFixed(5), z: +x.z.toFixed(2), relPct: +(x.rel * 100).toFixed(3) }; });
    binRows.push({ bin: k, n: g.n, mean: g.mean.map((v) => +v.toFixed(5)), want: wb.map((v) => +v.toFixed(5)), se: g.se.map((v) => +v.toFixed(6)) });
  }
  out.worstBin = worst; out.binsFailed = fails; out.binCount = regs.bins.size;
  if (t.bins === 'theta') out.bins = binRows;
  out.underpowered = m.some((x) => x.under);
  out.pass = m.every((x) => x.ok) && fails === 0 && stat.nan === 0 && regs.all.n > 0;
  if (t.needTir) { out.tirEvents = stat.tir; if (!stat.tir) out.pass = false; }
  return { out, keep: regs };
}

// ------------------------------------------------------------------ the furnace tests
const E_SUN = [2.827, 2.513, 2.199];   // an irradiance of pi * (0.9, 0.8, 0.7)
const ALB = [0.42, 0.37, 0.29];
const sunDir30 = nrm([0.5, Math.tan(30 * Math.PI / 180) * Math.hypot(0.5, 0.6), 0.6]);
const NL30 = sunDir30[1];
const expectSun = ALB.map((a, i) => a * (E_SUN[i] / Math.PI) * NL30);
const CAM_S = { cam: [0, 0, 4], at: [0, 0, 0] };
export const TESTS = () => {
  const whiteEnv = { env: [1, 1, 1], albedo: [1, 1, 1] };
  const list = [
    // the plan's table
    { name: 'diffuse', group: 'Diffuse, albedo 1, uniform environment', ...CAM_S, ...whiteEnv, scene: 0, mat: MAT.DIFFUSE, bounces: 8, mask: 'sphere', tol: 0.002 },
    ...[0.05, 0.2, 0.5].map((alpha) => ({ name: 'ggxWeak_' + alpha, group: 'GGX weak furnace, VNDF sampling', ...CAM_S, ...whiteEnv, scene: 0, mat: MAT.GGX_WEAK, alpha, bounces: 2, mask: 'sphere', tol: 0.005 })),
    ...[0.05, 0.2, 0.5].map((alpha) => ({ name: 'ggxWeakUniform_' + alpha, group: 'GGX weak furnace, uniform sphere of wi', ...CAM_S, ...whiteEnv, scene: 0, mat: MAT.GGX_WEAK, alpha, config: CFG.GGX_UNIFORM, bounces: 2, mask: 'sphere', tol: 0.005 })),
    { name: 'glassSphereFresnel', group: 'Dielectric sphere, real Fresnel', ...CAM_S, ...whiteEnv, scene: 0, mat: MAT.DIELECTRIC, ior: 1.33, bounces: 48, mask: 'sphere', tol: 0.005 },
    { name: 'glassSphereSchlick', group: 'Dielectric sphere, F0 0.02', ...CAM_S, ...whiteEnv, scene: 0, mat: MAT.DIELECTRIC, ior: 1.33, config: CFG.SCHLICK, bounces: 48, mask: 'sphere', tol: 0.005 },
    // total internal reflection, which a ray entering a sphere can never meet: a box from outside, and a camera inside the sphere (it sees n^2)
    { name: 'glassBoxFresnel', group: 'Dielectric box, real Fresnel, total internal reflection', cam: [2.2, 1.6, 3.2], at: [0, 0, 0], ...whiteEnv, scene: 2, mat: MAT.DIELECTRIC, ior: 1.33, bounces: 48, mask: 'box', tol: 0.005, needTir: true },
    { name: 'glassBoxSchlick', group: 'Dielectric box, F0 0.02, total internal reflection', cam: [2.2, 1.6, 3.2], at: [0, 0, 0], ...whiteEnv, scene: 2, mat: MAT.DIELECTRIC, ior: 1.33, config: CFG.SCHLICK, bounces: 48, mask: 'box', tol: 0.005, needTir: true },
    // inside a sphere every crossing has the same angle, so a ray either leaves or is trapped for ever: below the critical angle here, no total reflection, and it must see n^2
    { name: 'glassInsideSphere', group: 'Camera inside the dielectric sphere: sees n^2', cam: [0.5, 0.1, 0.2], at: [0.9, -0.6, -0.5], fovDeg: 60, ...whiteEnv, scene: 4, mat: MAT.DIELECTRIC, ior: 1.33, bounces: 48, mask: 'all', tol: 0.005, expect: [1.33 ** 2, 1.33 ** 2, 1.33 ** 2] },
    // inside a cube at n = 1.33 a ray with no direction cosine above the critical one is trapped; the rest leave, many after total reflections. Those pixels must see n^2
    { name: 'glassInsideBox', group: 'Camera inside the dielectric box: escaping rays see n^2, total internal reflection', cam: [0.2, 0.1, 0.3], at: [0.9, 0.9, 0.8], fovDeg: 70, ...whiteEnv, scene: 2, mat: MAT.DIELECTRIC, ior: 1.33, bounces: 48, mask: 'escaping', tol: 0.005, expect: [1.33 ** 2, 1.33 ** 2, 1.33 ** 2], needTir: true },
    { name: 'medium', group: 'Non-absorbing medium, albedo 1', ...CAM_S, ...whiteEnv, scene: 0, mat: MAT.MEDIUM, sigma: [0.5, 0.9, 1.4], bounces: 64, mask: 'sphere', tol: 0.005 },
    { name: 'sunDisc', group: 'Sun disc alone on a diffuse plane, 0.27 deg, shadow rays with MIS', cam: [0, 3, 4], at: [0, 0, 0], env: [0, 0, 0], albedo: ALB, scene: 1, mat: MAT.DIFFUSE, sunDir: sunDir30, sunRad: 0.27 * Math.PI / 180, sunE: E_SUN, bounces: 2, mask: 'all', tol: 0.002, expect: expectSun },
    // the two estimators of the sun against each other, on a disc big enough for a bounce to find it. Exact: a disc wholly above the horizon gives L pi sin^2(r) N.L
    // sun10Nee's noise allows 0.05%, and it needs it: samples bunched toward the disc's centre shift it by only about 0.25%, so this row is what holds the sampler uniform in solid angle
    { name: 'sun10Nee', group: 'Sun 10 deg, shadow rays only', cam: [0, 3, 4], at: [0, 0, 0], env: [0, 0, 0], albedo: ALB, scene: 1, mat: MAT.DIFFUSE, sunDir: sunDir30, sunRad: 10 * Math.PI / 180, sunE: E_SUN, config: CFG.NO_BSDF_SUN, bounces: 2, mask: 'all', tol: 0.0005, expect: expectSun },
    { name: 'sun10Bsdf', group: 'Sun 10 deg, bounces only', cam: [0, 3, 4], at: [0, 0, 0], env: [0, 0, 0], albedo: ALB, scene: 1, mat: MAT.DIFFUSE, sunDir: sunDir30, sunRad: 10 * Math.PI / 180, sunE: E_SUN, config: CFG.NO_NEE, bounces: 2, mask: 'all', tol: 0.005, expect: expectSun },
    { name: 'sun10Mis', group: 'Sun 10 deg, both with MIS', cam: [0, 3, 4], at: [0, 0, 0], env: [0, 0, 0], albedo: ALB, scene: 1, mat: MAT.DIFFUSE, sunDir: sunDir30, sunRad: 10 * Math.PI / 180, sunE: E_SUN, bounces: 2, mask: 'all', tol: 0.005, expect: expectSun },
    // the bounce loop and the roulette: all white under a white sky, concave, so it takes many bounces and still sums to 1
    { name: 'concave', group: 'Plane, sphere and box, albedo 1, concave', cam: [0.6, 2.2, 3.8], at: [0, 0.3, 0], ...whiteEnv, scene: 3, mat: MAT.DIFFUSE, bounces: 64, mask: 'all', tol: 0.005 },
    { name: 'concaveRR', group: 'Same, with roulette at a fixed one half', cam: [0.6, 2.2, 3.8], at: [0, 0.3, 0], ...whiteEnv, scene: 3, mat: MAT.DIFFUSE, config: CFG.RR_HALF, bounces: 64, mask: 'all', tol: 0.005 },
    ...NON_CANCELLING(),
  ];
  return list;
};
// A white furnace passes whatever Fresnel, direction, phase or visibility do, because every branch ends in the same environment with weight 1. These rows do not have that way out.
function NON_CANCELLING() {
  const rad10 = 10 * Math.PI / 180, rad27 = 0.27 * Math.PI / 180, sigma = [0.5, 0.9, 1.4];
  const ABOVE = { cam: [0, 1, 0], at: [1, 0, 0] }, BELOW = { cam: [0, -1, 0], at: [1, 0, 0] };
  const FR = { scene: 5, mat: MAT.DIELECTRIC, ior: 1.33, albedo: [1, 1, 1], env: [1, 1, 1], bounces: 2, fovDeg: 80, field: 'halfSpace', bins: 'theta', tol: 0.005 };
  const fr = (name, group, side, envMode, extra = {}) => ({ name, group: 'Half-space n = 1.33 against F(theta): ' + group, ...FR, ...side, envMode, ...extra });
  const sun = (sunRad) => ({ sunDir: sunDir30, sunRad, sunE: E_SUN });
  const three = (name, group, base) => [
    { ...base, name: name + 'Bsdf', group: group + ', bounces only', reference: true, config: CFG.NO_NEE },
    { ...base, name: name + 'Nee', group: group + ', shadow rays only', ref: name + 'Bsdf', config: CFG.NO_BSDF_SUN },
    { ...base, name: name + 'Mis', group: group + ', both with MIS', ref: name + 'Bsdf' },
  ];
  const MED = { ...CAM_S, env: [0, 0, 0], albedo: [1, 1, 1], scene: 0, mat: MAT.MEDIUM, sigma, bounces: 64, mask: 'sphere', tol: 0.005 };
  const OCC = { cam: [0.6, 2.2, 3.8], at: [0, 0.3, 0], env: [0, 0, 0], albedo: ALB, scene: 3, bounces: 32, mask: 'all', tol: 0.005 };
  const sunT = nrm([-0.3, 1, -0.6]);
  return [
    // Fresnel, both directions; total internal reflection as a value; the radiance scale; reflection and refraction directions, through the linear environment
    fr('fresnelAboveUp', 'from air, upper sky: sees F', ABOVE, ENV.UPPER),
    fr('fresnelAboveDown', 'from air, lower sky: sees (1 - F) / n^2', ABOVE, ENV.LOWER),
    fr('fresnelBelowDown', 'from water, lower sky: sees F, 1 past the critical angle', BELOW, ENV.LOWER, { needTir: true }),
    fr('fresnelBelowUp', 'from water, upper sky: sees (1 - F) n^2, 0 past the critical angle', BELOW, ENV.UPPER),
    fr('fresnelAboveLinear', 'from air, direction-coded sky', ABOVE, ENV.LINEAR),
    fr('fresnelBelowLinear', 'from water, direction-coded sky', BELOW, ENV.LINEAR, { needTir: true }),
    fr('schlickAboveUp', 'F0 0.02 from air, upper sky', ABOVE, ENV.UPPER, { config: CFG.SCHLICK }),
    fr('schlickBelowDown', 'F0 0.02 from water, lower sky', BELOW, ENV.LOWER, { config: CFG.SCHLICK, needTir: true }),
    // GGX under a non-uniform sky: the VNDF sampler and its reflected direction against wi uniform on the sphere, which shares neither
    ...[0.05, 0.2, 0.5].flatMap((alpha) => {
      const G = { ...CAM_S, env: [1, 1, 1], albedo: [1, 1, 1], envMode: ENV.LINEAR, scene: 0, mat: MAT.GGX_WEAK, alpha, bounces: 2, mask: 'sphere', tol: 0.005 };
      return [{ ...G, name: 'ggxEnvUniform_' + alpha, group: 'GGX, direction-coded sky, wi uniform', reference: true, config: CFG.GGX_UNIFORM }, { ...G, name: 'ggxEnvVndf_' + alpha, group: 'GGX, direction-coded sky, VNDF', ref: 'ggxEnvUniform_' + alpha }];
    }),
    // absTol: the lobe has a width, so the mean direction falls short of the mirror's by the order of 4 alpha^2 = 4e-4, and this form of the row is not meant to read that
    { name: 'ggxMirror', group: 'GGX alpha 0.01, direction-coded sky, against the mirror direction in world axes', ...CAM_S, env: [1, 1, 1], albedo: [1, 1, 1], envMode: ENV.LINEAR, scene: 0, mat: MAT.GGX_WEAK, alpha: 0.01, bounces: 2, field: 'sphereMirror', tol: 0.005, absTol: 0.001 },
    // the sun's estimators on one integral: over a solid occluder, over a medium occluder, and inside a medium. MIS needs a shadow ray at every vertex that can find the disc by bounce
    ...three('occSun10', 'Sun 10 deg over a solid occluder', { ...OCC, mat: MAT.DIFFUSE, ...sun(rad10) }),
    ...three('medOccSun10', 'Sun 10 deg over a medium occluder', { ...OCC, mat: MAT.MEDIUM, sigma, ...sun(rad10) }),
    ...three('medSun10', 'Sun 10 deg, medium sphere', { ...MED, ...sun(rad10) }),
    // a disc this wide gives the bounce a real share of the weight, about 6% at a scatter, and a low enough noise to see a wrong one
    ...three('medSun30', 'Sun 30 deg, medium sphere', { ...MED, ...sun(30 * Math.PI / 180) }),
    // the real sun cannot be found by a bounce, so MIS must lean wholly on the shadow ray at a scatter
    { ...MED, ...sun(rad27), name: 'medSun27Nee', group: 'Sun 0.27 deg, medium sphere, shadow rays only', reference: true, config: CFG.NO_BSDF_SUN },
    { ...MED, ...sun(rad27), name: 'medSun27Mis', group: 'Sun 0.27 deg, medium sphere, both with MIS', ref: 'medSun27Nee' },
    // the shadow ray's chromatic transmittance in closed form: plane inside the medium sphere's shadow, first hit, direct sun only
    { name: 'shadowTrClosed', group: 'Sun 0.27 deg through a medium sphere onto a plane, against exp(-sigma chord)', cam: [0.6, 2.2, 3.8], at: [0, 0.3, 0], env: [0, 0, 0], albedo: ALB, scene: 3, mat: MAT.MEDIUM, sigma, sunDir: sunT, sunRad: rad27, sunE: E_SUN, config: CFG.NO_BSDF_SUN, bounces: 1, field: 'shadowTr', tol: 0.005 },
    // against an independent CPU tracer that shares no code here: analytic intersections, so no step limit. On a white sky a ray wrongly read as sky reads 1 and nothing shows; on these it does. Two estimators sharing ptIntersect cannot show it either. Tighter marks than the rest, since neither side's noise needs more
    ...[
      { ...OCC, env: [1, 1, 1], envMode: ENV.LINEAR, albedo: [0.8, 0.6, 0.4], mat: MAT.DIFFUSE, bounces: 64, name: 'concaveLinearCpu', group: 'Plane, sphere and box, albedo (0.8, 0.6, 0.4), direction-coded sky, against the CPU tracer', ref: 'cpu:concaveLinear' },
      { ...OCC, env: [1, 1, 1], envMode: ENV.LINEAR, mat: MAT.MEDIUM, sigma, name: 'medOccLinearCpu', group: 'Medium occluder, direction-coded sky, against the CPU tracer', ref: 'cpu:medOccLinear' },
      { ...OCC, mat: MAT.DIFFUSE, ...sun(rad10), name: 'occSun10Cpu', group: 'Sun 10 deg over a solid occluder, MIS, against the CPU tracer', ref: 'cpu:occSun10' },
      { ...OCC, mat: MAT.MEDIUM, sigma, ...sun(rad10), name: 'medOccSun10Cpu', group: 'Sun 10 deg over a medium occluder, MIS, against the CPU tracer', ref: 'cpu:medOccSun10' },
    ].map((t) => ({ ...t, tol: 0.001, binTol: 0.002 })),
    // GGX by the CPU tracer's D cos sampling, which shares neither the VNDF sampler nor this kernel's reflected direction, and has far less noise than wi uniform at alpha 0.05
    ...[0.05, 0.2, 0.5].map((alpha) => ({ ...CAM_S, env: [1, 1, 1], albedo: [1, 1, 1], envMode: ENV.LINEAR, scene: 0, mat: MAT.GGX_WEAK, alpha, bounces: 2, mask: 'sphere', tol: 0.001, binTol: 0.002, name: 'ggxEnvCpu_' + alpha, group: 'GGX, direction-coded sky, VNDF, against the CPU tracer', ref: 'cpu:ggxEnv_' + alpha })),
    // the sun with a dielectric in the scene. A dielectric vertex is delta, so a path through it must find the disc with weight 1 in all three forms, and shadow rays must stop at it. No other row has both a sun and a dielectric. All three against the CPU tracer, since the bounces-only form shares the shadow-ray bug's blind spot and not the delta one
    ...[['Bsdf', CFG.NO_NEE, 'bounces only'], ['Nee', CFG.NO_BSDF_SUN, 'shadow rays only'], ['Mis', 0, 'both with MIS']].map(([form, config, g]) => ({ ...OCC, mat: MAT.DIELECTRIC, ior: 1.33, ...sun(rad10), config, name: 's3GlassSun10' + form, group: 'Sun 10 deg, dielectric sphere over a plane and box, ' + g + ', against the CPU tracer', ref: 'cpu:s3GlassSun10', tol: 0.001, binTol: 0.002 })),
    // a dielectric under the direction-coded sky, where every crossing and total reflection changes what the path reads, against a tracer with its own Fresnel form and no roulette
    { ...CAM_S, env: [1, 1, 1], albedo: [1, 1, 1], envMode: ENV.LINEAR, scene: 0, mat: MAT.DIELECTRIC, ior: 1.33, bounces: 48, mask: 'sphere', tol: 0.001, binTol: 0.002, name: 'glassSphereLinearCpu', group: 'Dielectric sphere, direction-coded sky, against the CPU tracer', ref: 'cpu:glassSphereLinear' },
    { cam: [2.2, 1.6, 3.2], at: [0, 0, 0], env: [1, 1, 1], albedo: [1, 1, 1], envMode: ENV.LINEAR, scene: 2, mat: MAT.DIELECTRIC, ior: 1.33, bounces: 48, mask: 'box', tol: 0.001, binTol: 0.002, needTir: true, name: 'glassBoxLinearCpu', group: 'Dielectric box, direction-coded sky, total internal reflection, against the CPU tracer', ref: 'cpu:glassBoxLinear' },
  ];
}
async function runTest(t, { w = 128, H = 128, spp = 4096, capacity = 0, ref = null } = {}) {
  await kernels();
  ref = ref || cpuRef(t);
  const r = makeRun(w, H, capacity || Math.max(w * H * 8, 1 << 18));
  const T = await accumulate(r, t, spp, { rayCap: 8e6 });
  const d = await readRun(r);
  if (t.field || t.ref || t.reference) {
    const f = t.field ? fieldOf(t, r) : null;
    const regs = regions(t, r, d, f ? f.mask : maskOf(t, r), f ? f.e : null);
    r.destroy();
    const { out, keep } = judged(t, regs, ref, spp, d.stat, T, w, H);
    Object.defineProperty(out, 'keep', { value: keep, enumerable: false });
    return out;
  }
  const m = measure(t, r, d);
  r.destroy();
  const want = t.expect || [1, 1, 1];
  const err = m.mean.map((v, c) => v / want[c] - 1);
  const worst = Math.max(...err.map(Math.abs));
  const out = { name: t.name, group: t.group, res: [w, H], spp, mean: m.mean, expect: want, errPct: err.map((e) => +(e * 100).toFixed(4)), tolPct: t.tol * 100, pass: worst <= t.tol, stat: d.stat, submits: T.submits, maxSubmitMs: +T.maxMs.toFixed(1), totalMs: +T.ms.toFixed(0), outside: m.meanOutside, sppMean: m.sppMean, maxPixelDev: +m.maxPixelDev.toFixed(4) };
  if (t.needTir) { out.tirEvents = d.stat.tir; if (!d.stat.tir) out.pass = false; }
  return out;
}
API.TESTS = TESTS;
API.CFG = CFG;
API.runTest = runTest;
// the whole table. progress: called with each row as it finishes
API.furnace = async ({ spp = 4096, w = 128, H = 128, only = null, progress = null } = {}) => {
  const out = [], list = TESTS(), kept = {};
  // a row compared with another estimator brings that row with it; the reference always comes first in the table
  const want = only ? new Set(only) : null;
  if (want) for (const t of list) if (want.has(t.name) && t.ref) want.add(t.ref);
  for (const t of list) {
    if (want && !want.has(t.name)) continue;
    const row = await runTest(t, { w, H, spp, ref: t.ref ? kept[t.ref] : null });
    if (row.keep && t.reference) kept[t.name] = row.keep;
    out.push(row);
    if (progress) progress(row);
    await new Promise((r) => setTimeout(r));
  }
  return out;
};
// the furnace must be able to fail: the same diffuse test with the seeded PDF bug
API.furnaceBugTest = async ({ spp = 256 } = {}) => {
  const t = { ...TESTS().find((x) => x.name === 'diffuse'), config: CFG.BUG_PDF };
  return runTest(t, { spp });
};
// the plan's memory shape: full 1080p, paths in a quarter screen, scan-order tiles under a ray cap. How long does any one submit run?
API.tileTest = async ({ spp = 4, name = 'concave' } = {}) => {
  const t = TESTS().find((x) => x.name === name);
  return runTest({ ...t, bounces: 16 }, { w: 1920, H: 1080, spp, capacity: Math.ceil(1920 * 1080 / 4) });
};
// the noise slope: A against B at growing spp, on a scene with real variance. Mean squared difference should fall as 1 / N
API.noiseSlope = async ({ steps = [64, 256, 1024, 4096], w = 128, H = 128 } = {}) => {
  await kernels();
  const t = { name: 'noise', cam: [0.6, 2.2, 3.8], at: [0, 0.3, 0], env: [0.6, 0.7, 0.9], albedo: [0.6, 0.55, 0.5], scene: 3, mat: MAT.DIFFUSE, sunDir: sunDir30, sunRad: 0.27 * Math.PI / 180, sunE: E_SUN, bounces: 12, mask: 'all' };
  const r = makeRun(w, H, Math.max(w * H * 8, 1 << 18));
  const rows = [];
  for (const spp of steps) { await accumulate(r, t, spp, { rayCap: 8e6 }); const d = await readRun(r); const m = measure(t, r, d); rows.push({ spp, abMse: m.abMse, mean: m.mean }); }
  r.destroy();
  const xs = rows.map((x) => Math.log(x.spp)), ys = rows.map((x) => Math.log(x.abMse));
  const mx = xs.reduce((a, b) => a + b) / xs.length, my = ys.reduce((a, b) => a + b) / ys.length;
  const slope = xs.reduce((s, x, i) => s + (x - mx) * (ys[i] - my), 0) / xs.reduce((s, x) => s + (x - mx) ** 2, 0);
  return { rows, slope, withinTenPct: Math.abs(slope + 1) <= 0.1, res: [w, H] };
};

// ------------------------------------------------------------------ the still mode
// Until the beach's intersection is ported (P4) the still view draws the bench scene, and says so.
const STILL_T = { name: 'still', cam: [0.6, 2.2, 3.8], at: [0, 0.3, 0], env: [0.11, 0.15, 0.22], albedo: [0.6, 0.55, 0.5], scene: 3, mat: MAT.DIFFUSE, sunDir: sunDir30, sunRad: 0.27 * Math.PI / 180, sunE: E_SUN.map((v) => v * 0.25), bounces: 8 };
let still = null;
function stillStart() {
  const [w, H] = h.trace();
  still = makeRun(w, H, Math.ceil(w * H / 4));
  still.row = 0; still.rayCap = 2e6; still.rowsPerFrame = 40;
  const device = h.device;
  still.vu = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(still.vu, 0, new Uint32Array([w, H, 0, 0]));
}
function stillStop() { if (still) { still.destroy(); still.vu.destroy(); still = null; } }
const PT_HOOKS = {
  scene(enc) {
    if (!still || !kern) return;
    const [w, H] = h.trace();
    if (w !== still.w || H !== still.H) { stillStop(); stillStart(); }
    // one tile a frame, in scan order: the cap keeps the frame's submit short
    const rows = Math.min(still.rowsPerFrame, H - still.row, Math.floor(still.capacity / w));
    const s0 = still.sample;
    encodeBatch(enc, still, STILL_T, 0, still.row, w, rows, 1);
    still.sample = s0;
    still.row += rows;
    if (still.row >= H) { still.row = 0; still.sample++; }
    API.stillSpp = still.sample;
    const grp = h.device.createBindGroup({ layout: kern.rl, entries: [{ binding: 0, resource: { buffer: still.vu } }, { binding: 1, resource: { buffer: still.accA } }, { binding: 2, resource: { buffer: still.accB } }, { binding: 3, resource: h.hdr().createView() }, { binding: 4, resource: h.depth().createView() }] });
    const c = enc.beginComputePass({ label: 'pt resolve' });
    c.setPipeline(kern.res); c.setBindGroup(0, grp); c.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(H / 8)); c.end();
  },
  caustics() {},
};
let savedStill = null;
const note = (t) => { const n = document.getElementById('renderNote'); if (n) n.textContent = t; };
// One change of mode at a time. A change takes many frames (freeze waits for the state to settle), and two running together both enter, so the second saves TAA already off and the first run's buffers are lost. A click during a change only moves the target: a repeat of it does nothing, and the page ends in the mode last asked for
let modeWant = null, modeRun = null;
export function setMode(hook, mode) {
  h = hook;
  if (mode !== 'ref' && mode !== 'rt') return Promise.reject(new Error('no such render mode: ' + mode));
  modeWant = mode;
  // Only start a run when the mode differs: with nothing to await the body would finish, clear modeRun, and then the assignment would store a dead promise that blocks every later change
  if (!modeRun && API.mode !== modeWant) modeRun = (async () => { try { while (API.mode !== modeWant) await applyMode(modeWant); } finally { modeRun = null; } })();
  return modeRun || Promise.resolve();
}
API.modeSettled = () => modeRun || Promise.resolve();
async function applyMode(mode) {
  if (mode === 'ref') {
    await kernels();
    await API.freeze();
    savedStill = { taa: h.params.taa };
    h.params.taa = false;
    h.ptNoPost = true;
    stillStart();
    h.PT = PT_HOOKS;
    h.ptSkip = true;
    API.mode = 'ref';
    note('Still path tracer: test scene only for now. The beach itself is not ported yet (build step P4), and the live view is not built.');
  } else if (mode === 'rt') {
    h.ptSkip = false;
    h.PT = null;
    h.ptNoPost = false;
    stillStop();
    if (savedStill) { h.params.taa = savedStill.taa; savedStill = null; }
    await API.thaw();
    API.mode = 'rt';
    note('');
  }
}
API.setMode = (m) => setMode(h, m);
export function init(hook) { h = hook; API.ready = true; return API; }
// a test can load the module without entering a mode
if (window.__beach?.pt) init(window.__beach.pt);
