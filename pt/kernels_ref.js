// The reference path tracer's kernels: ptGen, ptExtend, ptShade, ptSplat (accumulates finished paths) and ptResolve (accumulation to the frame).
// Wavefront: one dispatch per stage, so each compile holds one stage. No reservoirs, cache, filter or history, by design.
// Units: Lambert is albedo / pi and sun irradiance E = pi * gSun, so a sunlit diffuse value equals the beach's albedo * gSun * N.L. Disc radiance is E / solid angle.
// Medium: closed-form free flight with a per-channel mixture PDF. Dielectric: stochastic Fresnel with the (ni / nt)^2 radiance scale at each crossing.
// Sun: every vertex with a non-delta lobe (diffuse, medium scatter) casts a shadow ray, so the MIS weight on a bounce finding the disc always has its other share. Shadow rays pass index-matched medium boundaries as bounce paths do, with the chromatic transmittance of the segments inside.

export const CFG = { BUG_PDF: 1, NO_NEE: 2, NO_BSDF_SUN: 4, SCHLICK: 8, GGX_UNIFORM: 16, RR_HALF: 32 };
export const MAT = { DIFFUSE: 0, GGX_WEAK: 1, DIELECTRIC: 2, MEDIUM: 3 };
export const ENV = { UNIFORM: 0, UPPER: 1, LOWER: 2, LINEAR: 3 };   // bench environments; the last three are what Fresnel, direction and visibility cannot cancel against
export const PTU_SLOT = 256;   // dynamic uniform slot, bytes
export const PATH_BYTES = 64;
export const PATHX_BYTES = 48;
export const STAT = ['tir', 'sunBsdfHits', 'neeRays', 'rrKills', 'limitCut', 'nan', 'mediumEvents', 'paths', 'shadowCap', 'marchCap'];

export const PT_COMMON = /* wgsl */`
// PTU: independent of the beach's RU. Frame index, spp, tile rect, bounce limit, config bits, SKY_GAIN; for the bench also its camera, light and material.
struct PTU {
  frame: u32, sampleBase: u32, spp: u32, pathCount: u32,
  rect: vec4u,                 // x0, y0, w, h
  res: vec2u, bounceLimit: u32, config: u32,
  splatFirst: u32, splatCount: u32, skyGain: f32, scene: u32,
  mat: u32, sampleOfSplat: u32, envMode: u32, p1: u32,
  camPos: vec4f,               // w: tan(fov / 2)
  camFwd: vec4f,               // w: aspect
  camRight: vec4f,
  camUp: vec4f,
  env: vec4f,
  sunDir: vec4f,               // w: cos of the disc's angular radius
  sunE: vec4f,                 // irradiance on a surface facing the sun; w: pi sin^2(r), so that radiance E / w gives L pi sin^2(r) N.L, exact for a disc
  sunTan: vec4f,               // x: tan of the angular radius; y: the cone's solid angle, what the samples are spread over
  albedo: vec4f,               // w: GGX alpha
  medium: vec4f,               // sigma_t per channel with albedo 1; w: eta of the dielectric
};
struct Path { o: vec3f, pix: u32, d: vec3f, rng: u32, T: vec3f, state: u32, L: vec3f, pdfPrev: f32 };
struct PathX { sd: vec3f, sOn: f32, sL: vec3f, id: f32, t: f32, p0: f32, p1: f32, p2: f32 };
@group(0) @binding(0) var<uniform> U: PTU;
@group(0) @binding(1) var<storage, read_write> paths: array<Path>;
@group(0) @binding(2) var<storage, read_write> pathsX: array<PathX>;
@group(0) @binding(3) var<storage, read_write> accA: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> accB: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> stat: array<atomic<u32>>;
const PI: f32 = 3.14159265358979;
// a ray leaves a surface this far along the normal. It must clear the march's hit tolerance on both sides, or a refracted ray starts on the wrong side (at 4e-5 with the tolerance growing with t, the dielectric rows fail). Too large and it lands inside whatever touches the surface: at 4e-4 the sphere and plane's contact read 0.3% wrong over a 16 x 16 pixel region against the CPU tracer
const PT_OFFSET: f32 = 8e-5;
const MAT_DIFFUSE = 0u; const MAT_GGX_WEAK = 1u; const MAT_DIELECTRIC = 2u; const MAT_MEDIUM = 3u;
const CFG_BUG_PDF = 1u; const CFG_NO_NEE = 2u; const CFG_NO_BSDF_SUN = 4u; const CFG_SCHLICK = 8u; const CFG_GGX_UNIFORM = 16u; const CFG_RR_HALF = 32u;
// state bits: 1 active, 2 in the medium, 4 in the dielectric, 8 the last vertex was a delta or the camera; bounce count above bit 8
const ST_ACTIVE = 1u; const ST_MEDIUM = 2u; const ST_GLASS = 4u; const ST_DELTA = 8u;
const STAT_TIR = 0u; const STAT_SUN_BSDF = 1u; const STAT_NEE = 2u; const STAT_RR = 3u; const STAT_LIMIT = 4u; const STAT_NAN = 5u; const STAT_MED = 6u; const STAT_PATHS = 7u; const STAT_SHADOW_CAP = 8u; const STAT_MARCH_CAP = 9u;
fn cfg(b: u32) -> bool { return (U.config & b) != 0u; }
fn onb(n: vec3f) -> mat3x3f {
  let s = select(-1.0, 1.0, n.z >= 0.0);
  let a = -1.0 / (s + n.z); let b = n.x * n.y * a;
  return mat3x3f(vec3f(1.0 + s * n.x * n.x * a, s * b, -s * n.x), vec3f(b, s + n.y * n.y * a, -n.y), n);
}
`;

export const PT_KERNELS = /* wgsl */`
// ---- BSDFs. Each returns its value and its PDF apart, so a wrong PDF cannot cancel itself out of sight.
fn cosHemi(u: vec2f) -> vec3f {
  let r = sqrt(u.x); let ph = 2.0 * PI * u.y;
  return vec3f(r * cos(ph), r * sin(ph), sqrt(max(1.0 - u.x, 0.0)));
}
fn lambertPdf(c: f32) -> f32 {
  // the seeded bug of the furnace's own test: the uniform hemisphere's PDF for cosine-distributed samples
  if (cfg(CFG_BUG_PDF)) { return 0.5 / PI; }
  return c / PI;
}
fn ggxD(h: vec3f, a: f32) -> f32 {
  let a2 = a * a; let c2 = h.z * h.z;
  let k = c2 * (a2 - 1.0) + 1.0;
  return a2 / (PI * k * k);
}
fn ggxLambda(w: vec3f, a: f32) -> f32 {
  let t2 = dot(w.xy, w.xy) / max(w.z * w.z, 1e-12);
  return 0.5 * (sqrt(1.0 + a * a * t2) - 1.0);
}
fn ggxG1(w: vec3f, a: f32) -> f32 { return 1.0 / (1.0 + ggxLambda(w, a)); }
// the visible normal, Heitz 2018 with Dupuy and Benyoub's spherical cap
fn ggxVndf(wo: vec3f, a: f32, u: vec2f) -> vec3f {
  let v = normalize(vec3f(a * wo.x, a * wo.y, wo.z));
  let ph = 2.0 * PI * u.x;
  let z = (1.0 - u.y) * (1.0 + v.z) - v.z;
  let s = sqrt(clamp(1.0 - z * z, 0.0, 1.0));
  let c = vec3f(s * cos(ph), s * sin(ph), z);
  let h = c + v;
  return normalize(vec3f(a * h.x, a * h.y, max(h.z, 0.0)));
}
fn ggxReflPdf(wo: vec3f, m: vec3f, a: f32) -> f32 {
  // D_v(m) / (4 wo.m), with D_v = G1 max(wo.m, 0) D / wo.z
  return ggxG1(wo, a) * ggxD(m, a) / (4.0 * wo.z);
}
fn fresnelDielectric(cosI: f32, eta: f32) -> f32 {
  // eta = n_t / n_i. 1 at total internal reflection
  let g2 = eta * eta - 1.0 + cosI * cosI;
  if (g2 <= 0.0) { return 1.0; }
  let g = sqrt(g2);
  let a = (g - cosI) / (g + cosI);
  let b = (cosI * (g + cosI) - 1.0) / (cosI * (g - cosI) + 1.0);
  return 0.5 * a * a * (1.0 + b * b);
}
// ---- the sun disc: uniform in solid angle over the cone, so the PDF is exactly 1 / solid angle at any disc size. s = 1 - cos(theta), kept apart from cos so that it survives f32 at 0.27 deg
fn sunSample(u: vec2f) -> vec3f {
  let L = U.sunDir.xyz;
  let F = onb(L);
  let s = u.x * U.sunTan.y / (2.0 * PI);
  let st = sqrt(s * (2.0 - s)); let ph = 2.0 * PI * u.y;
  return normalize(L * (1.0 - s) + F[0] * st * cos(ph) + F[1] * st * sin(ph));
}
fn envAndSun(p: Path) -> vec3f {
  var c = ptEnv(p.d);
  if (U.sunE.w > 0.0 && dot(p.d, U.sunDir.xyz) > U.sunDir.w) {
    let delta = (p.state & ST_DELTA) != 0u;
    var w = 1.0;
    if (!delta) {
      if (cfg(CFG_NO_BSDF_SUN)) { w = 0.0; }
      else if (!cfg(CFG_NO_NEE)) { let pl = 1.0 / U.sunTan.y; w = p.pdfPrev / (p.pdfPrev + pl); }
      if (w > 0.0) { atomicAdd(&stat[STAT_SUN_BSDF], 1u); }
    }
    c += w * U.sunE.rgb / U.sunE.w;
  }
  return c;
}
// the shadow ray's transmittance: 0 at a solid or a dielectric. A medium boundary is index-matched, so the ray carries straight on with the same offset and side rule as ptShade's MAT_MEDIUM branch: two estimators of one integral must see one geometry
const PT_SHADOW_CROSSINGS = 16;
fn ptShadowTr(ro: vec3f, rd: vec3f, startInMedium: bool) -> vec3f {
  var o = ro; var inM = startInMedium; var inside = 0.0;
  for (var i = 0; i < PT_SHADOW_CROSSINGS; i++) {
    let h = ptIntersect(o, rd, PT_FAR);
    if (inM) { inside += h.t; }
    if (h.id == ID_NONE) { return exp(-U.medium.xyz * inside); }
    if (ptMatOf(h.id) != MAT_MEDIUM) { return vec3f(0.0); }
    let pos = o + rd * h.t;
    let ng = ptNormal(pos, h.id);
    let front = dot(rd, ng) < 0.0;
    inM = front;
    o = pos - select(-ng, ng, front) * PT_OFFSET;
  }
  atomicAdd(&stat[STAT_SHADOW_CAP], 1u);
  return vec3f(0.0);
}

// ---- generate: one path per pixel per sample of the tile
@compute @workgroup_size(64)
fn ptGen(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= U.pathCount) { return; }
  let wh = U.rect.z * U.rect.w;
  let inTile = idx % wh;
  let sample = U.sampleBase + idx / wh;
  let px = vec2u(U.rect.x + inTile % U.rect.z, U.rect.y + inTile / U.rect.z);
  var rng = pcg(px.x * 1973u + px.y * 9277u + 1u) ^ pcg(sample * 26699u + U.frame * 7919u + 17u);
  let jx = rnd(&rng); let jy = rnd(&rng);
  let ndc = (vec2f(px) + vec2f(jx, jy)) / vec2f(U.res) * 2.0 - 1.0;
  let tf = U.camPos.w;
  let rd = normalize(U.camFwd.xyz + U.camRight.xyz * ndc.x * tf * U.camFwd.w - U.camUp.xyz * ndc.y * tf);
  var st = ST_ACTIVE | ST_DELTA;
  // the camera may start inside the object (scene 4)
  if (U.scene == 4u) { st |= select(0u, ST_GLASS, U.mat == MAT_DIELECTRIC); }
  paths[idx] = Path(U.camPos.xyz, px.y * U.res.x + px.x, rd, rng, vec3f(1.0), st, vec3f(0.0), 0.0);
  pathsX[idx].sOn = 0.0;
  atomicAdd(&stat[STAT_PATHS], 1u);
}

// ---- extend: first the shadow ray left by the last shade, then the path's next segment
@compute @workgroup_size(64)
fn ptExtend(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= U.pathCount) { return; }
  let st = paths[idx].state;
  let x = pathsX[idx];
  if (x.sOn > 0.5) {
    paths[idx].L += x.sL * ptShadowTr(paths[idx].o, x.sd, (st & ST_MEDIUM) != 0u);
    pathsX[idx].sOn = 0.0;
  }
  if ((st & ST_ACTIVE) == 0u) { return; }
  let h = ptIntersect(paths[idx].o, paths[idx].d, PT_FAR);
  pathsX[idx].t = h.t;
  pathsX[idx].id = f32(h.id);
}

// ---- shade: the medium's free flight, the miss, the material, Russian roulette. Leaves a shadow ray and the next segment
fn endPath(idx: u32, p: Path) {
  var q = p;
  q.state = p.state & ~ST_ACTIVE;
  paths[idx] = q;
}
@compute @workgroup_size(64)
fn ptShade(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= U.pathCount) { return; }
  var p = paths[idx];
  if ((p.state & ST_ACTIVE) == 0u) { return; }
  let x = pathsX[idx];
  var rng = p.rng;
  var state = p.state;
  var bounce = state >> 8u;
  var scattered = false;
  var o = p.o; var d = p.d; var T = p.T; var pdfPrev = p.pdfPrev;
  var id = u32(x.id);
  // free flight, closed form: a channel chosen evenly, distances from the mixture of the three exponentials
  if ((state & ST_MEDIUM) != 0u) {
    let sg = U.medium.xyz;
    let c = min(u32(rnd(&rng) * 3.0), 2u);
    let ts = -log(max(1.0 - rnd(&rng), 1e-7)) / sg[c];
    if (ts < x.t) {
      let Tr = exp(-sg * ts);
      let pdf = dot(sg * Tr, vec3f(1.0 / 3.0));
      T *= Tr * sg / pdf;   // albedo 1: scattering is all of extinction
      o += d * ts;
      // the sun at a scatter: a shadow ray, the other share of the weight envAndSun gives a bounce from here. Phase is isotropic, 1 / (4 pi), and is also the bounce's PDF
      if (U.sunE.w > 0.0 && !cfg(CFG_NO_NEE)) {
        let l = sunSample(vec2f(rnd(&rng), rnd(&rng)));
        let ph = 0.25 / PI;
        let pl = 1.0 / U.sunTan.y;
        var w = 1.0;
        if (!cfg(CFG_NO_BSDF_SUN)) { w = pl / (pl + ph); }
        pathsX[idx].sd = l;
        pathsX[idx].sL = T * ph * U.sunE.rgb * (U.sunTan.y / U.sunE.w) * w;
        pathsX[idx].sOn = 1.0;
        atomicAdd(&stat[STAT_NEE], 1u);
      }
      let u1 = rnd(&rng); let u2 = rnd(&rng);
      let cz = 1.0 - 2.0 * u1; let sz = sqrt(max(1.0 - cz * cz, 0.0));
      d = vec3f(sz * cos(2.0 * PI * u2), sz * sin(2.0 * PI * u2), cz);
      pdfPrev = 0.25 / PI;
      state &= ~ST_DELTA;
      scattered = true;
      atomicAdd(&stat[STAT_MED], 1u);
    } else {
      let Tr = exp(-sg * x.t);
      T *= Tr / dot(Tr, vec3f(1.0 / 3.0));
    }
  }
  if (!scattered) {
    p.T = T; p.state = state;
    if (id == ID_NONE) {
      p.L += T * envAndSun(p);
      p.rng = rng;
      endPath(idx, p);
      return;
    }
    let pos = o + d * x.t;
    let ng = ptNormal(pos, id);
    let front = dot(d, ng) < 0.0;
    let n = select(-ng, ng, front);
    let mat = ptMatOf(id);
    if (mat == MAT_MEDIUM) {
      // an index-matched boundary: the ray carries straight on, in or out of the medium
      state = (state & ~ST_MEDIUM) | select(0u, ST_MEDIUM, front);
      o = pos - n * PT_OFFSET;
    } else if (mat == MAT_DIFFUSE) {
      let alb = ptAlbedo(pos, id);
      o = pos + n * PT_OFFSET;
      // the sun: a shadow ray with its multiple importance weight against the bounce finding the disc
      if (U.sunE.w > 0.0 && !cfg(CFG_NO_NEE)) {
        let l = sunSample(vec2f(rnd(&rng), rnd(&rng)));
        let nl = dot(n, l);
        if (nl > 0.0) {
          let pl = 1.0 / U.sunTan.y;
          var w = 1.0;
          if (!cfg(CFG_NO_BSDF_SUN)) { let pb = lambertPdf(nl); w = pl / (pl + pb); }
          // f * Le * nl / pl with f = albedo / pi and Le = E / w: at 0.27 deg the two solid angles agree to 6 parts in a million, leaving albedo * (E / pi) * nl, the beach's own form
          pathsX[idx].sd = l;
          pathsX[idx].sL = T * alb / PI * U.sunE.rgb * (U.sunTan.y / U.sunE.w) * nl * w;
          pathsX[idx].sOn = 1.0;
          atomicAdd(&stat[STAT_NEE], 1u);
        }
      }
      let F = onb(n);
      let ls = cosHemi(vec2f(rnd(&rng), rnd(&rng)));
      d = normalize(F * ls);
      let c = max(ls.z, 1e-6);
      let pdf = lambertPdf(c);
      T *= alb / PI * c / pdf;
      pdfPrev = pdf;
      state &= ~ST_DELTA;
    } else if (mat == MAT_GGX_WEAK) {
      // the weak furnace: the integrand is D G1(wo) / (4 |wo.n|) over the whole sphere of wi, the path ending in the environment
      let a = U.albedo.w;
      let F = onb(n);
      let wo = vec3f(dot(-d, F[0]), dot(-d, F[1]), dot(-d, F[2]));
      var wi: vec3f; var pdf: f32;
      if (cfg(CFG_GGX_UNIFORM)) {
        let u1 = rnd(&rng); let u2 = rnd(&rng);
        let cz = 1.0 - 2.0 * u1; let sz = sqrt(max(1.0 - cz * cz, 0.0));
        wi = vec3f(sz * cos(2.0 * PI * u2), sz * sin(2.0 * PI * u2), cz);
        pdf = 0.25 / PI;
      } else {
        let m = ggxVndf(wo, a, vec2f(rnd(&rng), rnd(&rng)));
        wi = reflect(-wo, m);
        pdf = ggxReflPdf(wo, m, a);
      }
      let m = normalize(wo + wi);
      let f = ggxD(m, a) * ggxG1(wo, a) / (4.0 * wo.z);
      if (pdf > 0.0 && m.z > 0.0) { p.L += T * (f / pdf) * ptEnv(normalize(F * wi)); }
      p.rng = rng;
      endPath(idx, p);
      return;
    } else {
      // smooth dielectric. eta = n_t / n_i as the ray meets the surface
      let ior = U.medium.w;
      let eta = select(1.0 / ior, ior, front);
      let cosI = clamp(-dot(d, n), 0.0, 1.0);
      var Fr: f32;
      let sin2T = (1.0 - cosI * cosI) / (eta * eta);
      let tir = sin2T >= 1.0;
      if (tir) { Fr = 1.0; atomicAdd(&stat[STAT_TIR], 1u); }
      else if (cfg(CFG_SCHLICK)) {
        // F0 0.02, with the angle on the rarer side, so the two directions of a crossing agree
        let cb = select(sqrt(1.0 - sin2T), cosI, front);
        Fr = 0.02 + 0.98 * pow(1.0 - cb, 5.0);
      } else { Fr = fresnelDielectric(cosI, eta); }
      if (rnd(&rng) < Fr) {
        d = reflect(d, n);
        o = pos + n * PT_OFFSET;
      } else {
        let cosT = sqrt(max(1.0 - sin2T, 0.0));
        let ie = 1.0 / eta;
        d = normalize(ie * d + (ie * cosI - cosT) * n);
        o = pos - n * PT_OFFSET;
        // radiance scales with the square of the index across the boundary: L_i = (n_i / n_t)^2 L_t
        T *= ie * ie;
        state ^= ST_GLASS;
      }
      pdfPrev = 0.0;
      state |= ST_DELTA;
    }
  }
  bounce += 1u;
  if (bounce >= U.bounceLimit) {
    atomicAdd(&stat[STAT_LIMIT], 1u);
    p.rng = rng; p.T = T; p.o = o; p.d = d; p.pdfPrev = pdfPrev; p.state = state;
    endPath(idx, p);
    return;
  }
  // Russian roulette from the fourth vertex, on the path's own throughput
  if (bounce >= 3u) {
    var q = min(max(T.x, max(T.y, T.z)), 1.0);
    if (cfg(CFG_RR_HALF)) { q = 0.5; }
    if (rnd(&rng) >= q) {
      atomicAdd(&stat[STAT_RR], 1u);
      p.rng = rng; p.T = T; p.o = o; p.d = d; p.pdfPrev = pdfPrev; p.state = state;
      endPath(idx, p);
      return;
    }
    T /= q;
  }
  p.o = o; p.d = d; p.T = T; p.rng = rng; p.pdfPrev = pdfPrev;
  p.state = (state & 0xffu) | (bounce << 8u);
  paths[idx] = p;
}

// ---- splat one sample of the batch into A or B, by the sample's parity. One dispatch per sample, so no two invocations meet at a pixel.
@compute @workgroup_size(64)
fn ptSplat(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= U.splatCount) { return; }
  let p = paths[U.splatFirst + gid.x];
  var L = p.L;
  if (any(L != L) || any(abs(L) > vec3f(1e20))) { atomicAdd(&stat[STAT_NAN], 1u); L = vec3f(0.0); }
  if ((U.sampleOfSplat & 1u) == 0u) { accA[p.pix] += vec4f(L, 1.0); } else { accB[p.pix] += vec4f(L, 1.0); }
}
`;

// accumulation to the frame: linear radiance into the host's hdr, and a near depth so its sky pass leaves these pixels alone
export const PT_RESOLVE = /* wgsl */`
struct RU2 { w: u32, h: u32, p0: u32, p1: u32 };
@group(0) @binding(0) var<uniform> V: RU2;
@group(0) @binding(1) var<storage, read> a: array<vec4f>;
@group(0) @binding(2) var<storage, read> b: array<vec4f>;
@group(0) @binding(3) var hdrOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var depthOut: texture_storage_2d<r32float, write>;
@compute @workgroup_size(8, 8)
fn ptResolve(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= V.w || gid.y >= V.h) { return; }
  let i = gid.y * V.w + gid.x;
  let s = a[i] + b[i];
  textureStore(hdrOut, vec2i(gid.xy), vec4f(s.rgb / max(s.a, 1.0), 0.0));
  textureStore(depthOut, vec2i(gid.xy), vec4f(0.0));
}
`;

// ptDump: any texture to a mappable buffer through textureLoad, since hdr and the tex2 targets have no COPY_SRC and adding it would change the default path
export const dumpWGSL = (kind) => {
  const type = { '2d': 'texture_2d<f32>', '2d-array': 'texture_2d_array<f32>', '3d': 'texture_3d<f32>' }[kind];
  const load = { '2d': 'textureLoad(src, vec2i(id.xy), D.mip)', '2d-array': 'textureLoad(src, vec2i(id.xy), i32(id.z), D.mip)', '3d': 'textureLoad(src, vec3i(id), D.mip)' }[kind];
  return /* wgsl */`
struct DU { w: u32, h: u32, d: u32, ch: u32, mip: i32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<uniform> D: DU;
@group(0) @binding(1) var src: ${type};
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= D.w || id.y >= D.h || id.z >= D.d) { return; }
  let c = ${load};
  let i = (id.z * D.h * D.w + id.y * D.w + id.x) * D.ch;
  for (var k = 0u; k < D.ch; k++) { out[i + k] = c[k]; }
}
`;
};
