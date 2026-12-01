// Path tracer string assembly: everything is pick and patch over the strings makeShaders returns, so shaders.js never changes.
// Also the explicit bind group layouts for picked text, and the PTU uniform all reference kernels share.
import { pick, patch, indexWGSL } from '../world/wgsl_pick.js';
export { pick, patch, indexWGSL };

// every group(0) binding declared in a kernel string, by name
export function bindingDecls(src) {
  const out = new Map();
  for (const m of src.matchAll(/@group\(0\)\s*@binding\((\d+)\)\s*var(<[^>]*>)?\s+([A-Za-z_]\w*)\s*:\s*([^;]+);/g)) out.set(m[3], { binding: +m[1], addr: m[2] || '', name: m[3], type: m[4].trim(), text: m[0] });
  return out;
}

// one layout entry from a declaration
function entryOf(d, vis) {
  const e = { binding: d.binding, visibility: vis };
  if (d.addr.startsWith('<uniform')) e.buffer = { type: 'uniform' };
  else if (d.addr.startsWith('<storage')) e.buffer = { type: /read_write/.test(d.addr) ? 'storage' : 'read-only-storage' };
  else if (d.type === 'sampler') e.sampler = { type: 'filtering' };
  else if (/^texture_storage/.test(d.type)) throw new Error('lib: no storage textures in a picked scene group: ' + d.name);
  else {
    const vd = /texture_2d_array/.test(d.type) ? '2d-array' : /texture_3d/.test(d.type) ? '3d' : '2d';
    e.texture = { sampleType: 'float', viewDimension: vd };
  }
  return e;
}

// picks roots from a scene kernel's string. Returns the WGSL (bindings it needs, then the declarations in source order),
// and the layout for group 0, with the binding numbers the scene kernel uses, so a scene's own resources bind by number.
export function pickScene(device, src, roots, { provides = [], label = 'pt scene' } = {}) {
  const decls = bindingDecls(src), P = pick(src, roots, provides);
  const used = P.bindings.map((n) => { const d = decls.get(n); if (!d) throw new Error('lib: no binding declared for ' + n); return d; }).sort((a, b) => a.binding - b.binding);
  const layout = device.createBindGroupLayout({ label, entries: used.map((d) => entryOf(d, GPUShaderStage.COMPUTE)) });
  return { text: used.map((d) => d.text).join('\n') + '\n' + P.text, names: P.names, used, layout };
}

// the bind group for a pickScene layout, from a map binding number -> resource (a GPUBuffer or a view or a sampler)
export function sceneGroup(device, scene, resources) {
  return device.createBindGroup({ label: 'pt scene', layout: scene.layout, entries: scene.used.map((d) => {
    const r = resources.get ? resources.get(d.binding) : resources[d.binding];
    if (!r) throw new Error('lib: no resource for binding ' + d.binding + ' ' + d.name);
    return { binding: d.binding, resource: r };
  }) });
}

export async function compute(device, module, layout, entryPoint) {
  const t0 = performance.now();
  const p = await device.createComputePipelineAsync({ label: entryPoint, layout, compute: { module, entryPoint } });
  return { pipe: p, ms: Math.round(performance.now() - t0) };
}

export async function moduleOf(device, code, label) {
  const module = device.createShaderModule({ code, label });
  const ci = await module.getCompilationInfo();
  const errs = ci.messages.filter((m) => m.type === 'error');
  if (errs.length) {
    const lines = code.split('\n');
    throw new Error(`WGSL ${label}:\n` + errs.slice(0, 6).map((m) => `  line ${m.lineNum}:${m.linePos} ${m.message}\n    ${lines[m.lineNum - 1]}`).join('\n'));
  }
  return module;
}
