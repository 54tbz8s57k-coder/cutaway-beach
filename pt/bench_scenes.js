// Bench scene for the reference path tracer: analytic SDF sphere, box and plane in place of the beach's intersection functions, chosen at assembly time.
// The integrator sees one function, ptIntersect, one normal function and one material lookup, so the beach replaces these three in P4 and nothing else changes.
// Scenes: 0 sphere in open space; 1 plane y = 0; 2 box in open space; 3 plane, sphere and box (concave); 4 camera inside the sphere (same geometry as 0); 5 half-space y < 0 in the test's material.
// Environments (U.envMode): 0 uniform; 1 upper half only; 2 lower half only; 3 linear per axis, so red, green and blue each read one axis of the direction.
export const BENCH_WGSL = /* wgsl */`
const SPHERE_C = vec3f(0.0, 0.0, 0.0);
const SPHERE_R = 1.0;
const BOX_C = vec3f(0.0, 0.0, 0.0);
const BOX_H = vec3f(0.8, 0.8, 0.8);
const S3_SPHERE = vec3f(-0.75, 0.6, 0.0);
const S3_BOX = vec3f(0.8, 0.45, -0.3);
const ID_NONE = 0u; const ID_OBJ = 1u; const ID_PLANE = 2u; const ID_BOX = 3u;
fn sdBox(p: vec3f, c: vec3f, h: vec3f) -> f32 {
  let q = abs(p - c) - h;
  return length(max(q, vec3f(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}
// signed distance and the object nearest, per scene
fn ptMap(p: vec3f) -> vec2f {
  let sc = U.scene;
  if (sc == 0u || sc == 4u) { return vec2f(length(p - SPHERE_C) - SPHERE_R, f32(ID_OBJ)); }
  if (sc == 1u) { return vec2f(p.y, f32(ID_PLANE)); }
  if (sc == 5u) { return vec2f(p.y, f32(ID_OBJ)); }
  if (sc == 2u) { return vec2f(sdBox(p, BOX_C, BOX_H), f32(ID_OBJ)); }
  var d = vec2f(p.y, f32(ID_PLANE));
  let a = length(p - S3_SPHERE) - 0.6;
  if (a < d.x) { d = vec2f(a, f32(ID_OBJ)); }
  let b = sdBox(p, S3_BOX, vec3f(0.45));
  if (b < d.x) { d = vec2f(b, f32(ID_BOX)); }
  return d;
}
struct PtHit { t: f32, id: u32 };
const PT_FAR = 1e4;
// sphere tracing, on the outside or the inside of whatever holds the origin. Same form as the beach's marches: a distance bound, a hit tolerance, a trip count. The tolerance stays well under PT_OFFSET out to t = 50, and only then grows, where f32 needs it
// Running out of steps is not a miss, and not always a hit. Rays run out both ways: creeping into a crack or down onto a surface, and leaving a surface almost along it, on their way to the sky. Calling all of them sky added light (+0.73% on a whole image, 256 steps); calling all of them hits took more away (-0.86%). The last two distances tell the two apart: falling is a hit at the last t, rising is a miss. Every one is counted
const PT_MARCH_CAP = 4096;
fn ptIntersect(ro: vec3f, rd: vec3f, tmax: f32) -> PtHit {
  let sgn = select(1.0, -1.0, ptMap(ro).x < 0.0);
  var t = 0.0;
  var m = vec2f(0.0);
  var dLast = 1e30; var dPrev = 1e30;
  for (var i = 0; i < PT_MARCH_CAP; i++) {
    m = ptMap(ro + rd * t);
    let d = m.x * sgn;
    dPrev = dLast; dLast = d;
    if (d < max(2e-5, 4e-7 * t)) { return PtHit(t, u32(m.y)); }
    t += d;
    if (t > tmax) { return PtHit(tmax, ID_NONE); }
  }
  atomicAdd(&stat[STAT_MARCH_CAP], 1u);
  if (dLast > dPrev) { return PtHit(tmax, ID_NONE); }
  return PtHit(t, u32(m.y));
}
fn ptNormal(p: vec3f, id: u32) -> vec3f {
  let sc = U.scene;
  if (id == ID_PLANE || sc == 5u) { return vec3f(0.0, 1.0, 0.0); }
  if (id == ID_OBJ && (sc == 0u || sc == 4u)) { return normalize(p - SPHERE_C); }
  if (id == ID_OBJ && sc == 3u) { return normalize(p - S3_SPHERE); }
  let c = select(BOX_C, S3_BOX, sc == 3u);
  let h = select(BOX_H, vec3f(0.45), sc == 3u);
  let q = (p - c) / h;
  let a = abs(q);
  if (a.x >= a.y && a.x >= a.z) { return vec3f(sign(q.x), 0.0, 0.0); }
  if (a.y >= a.z) { return vec3f(0.0, sign(q.y), 0.0); }
  return vec3f(0.0, 0.0, sign(q.z));
}
// the object takes the test's material; the plane and the second box in a compound scene are diffuse
fn ptMatOf(id: u32) -> u32 { return select(MAT_DIFFUSE, U.mat, id == ID_OBJ); }
fn ptAlbedo(p: vec3f, id: u32) -> vec3f { return U.albedo.rgb; }
fn ptEnv(d: vec3f) -> vec3f {
  let m = U.envMode;
  if (m == 1u) { return select(vec3f(0.0), U.env.rgb, d.y > 0.0); }
  if (m == 2u) { return select(vec3f(0.0), U.env.rgb, d.y < 0.0); }
  if (m == 3u) { return U.env.rgb * (0.5 + 0.5 * d); }
  return U.env.rgb;
}
`;
