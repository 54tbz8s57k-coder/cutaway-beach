// WGSL sources for the cutaway beach engine.
// Built as classic-script globals so index.html also works from file://.
window.makeShaders = function (C) {
const f = (x) => (Number.isInteger(x) ? x.toFixed(1) : String(x));
// tuning overrides from the page URL, e.g. ?kbrk=4&gamb=0.5
const DBG = Object.fromEntries([...new URLSearchParams(location.search)].map(([k, v]) => [k, +v]));

// Khronos PBR Neutral tone mapping + exact sRGB encode: keeps material colours faithful
// (ACES desaturated the sand and pushed it toward white).
const toneLib = /* wgsl */`
const EXPO_K: f32 = 0.4;
fn neutralTM(c0: vec3f) -> vec3f {
  let startC = 0.76; let desat = 0.15;
  let x = min(c0.r, min(c0.g, c0.b));
  let off = select(0.04, x - 6.25 * x * x, x < 0.08);
  var col = c0 - off;
  let peak = max(col.r, max(col.g, col.b));
  if (peak < startC) { return col; }
  let d = 1.0 - startC;
  let np = 1.0 - d * d / (peak + d - startC);
  col *= np / peak;
  let g = 1.0 - 1.0 / (desat * (peak - np) + 1.0);
  return mix(col, vec3f(np), g);
}
fn srgbEnc(c: vec3f) -> vec3f {
  let lo = c * 12.92;
  let hi = 1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055;
  return select(hi, lo, c <= vec3f(0.0031308));
}
// daylight white balance with a slight warm bias, as a camera set for a sunny beach would render it
const WB = vec3f(1.03, 1.0, 0.93);
// a camera under water re-balances its white point: warmer, less blue (u: 0 above .. 1 under water)
fn camWB(u: f32) -> vec3f { return mix(vec3f(1.0), vec3f(1.15, 1.0, 0.95), max(u, 0.0)); }
fn tonemap(c: vec3f) -> vec3f {
  return srgbEnc(clamp(neutralTM(max(c * EXPO_K * WB, vec3f(0.0))), vec3f(0.0), vec3f(1.0)));
}
// AgX (Blender 4 "AgX Base sRGB", the three.js port's matrices and 6th-order sigmoid): a photographic view
// transform with a filmic shoulder and a gentle desaturation toward white (PHOTOREAL_TRICKS.md try 4).
// Input: exposed linear sRGB. Output: display-encoded.
var<private> gSat: f32 = 1.22;
fn agxTM(c0: vec3f) -> vec3f {
  let M = mat3x3f(vec3f(0.856627153315983, 0.137318972929847, 0.11189821299995),
                  vec3f(0.0951212405381588, 0.761241990602591, 0.0767994186031903),
                  vec3f(0.0482516061458583, 0.101439036467562, 0.811302368396859));
  let Mi = mat3x3f(vec3f(1.1271005818144368, -0.1413297634984383, -0.14132976349843826),
                   vec3f(-0.11060664309660323, 1.157823702216272, -0.11060664309660294),
                   vec3f(-0.016493938717834573, -0.016493938717834257, 1.2519364065950405));
  var c = M * max(c0, vec3f(0.0));
  c = clamp((log2(max(c, vec3f(1e-10))) + 12.47393) / 16.5, vec3f(0.0), vec3f(1.0));
  let x2 = c * c; let x4 = x2 * x2;
  c = 15.5 * x4 * x2 - 40.14 * x4 * c + 31.96 * x4 - 6.868 * x2 * c + 0.4298 * x2 + 0.1191 * c - 0.00232;
  c = pow(max(c, vec3f(0.0)), vec3f(1.16));
  let lu = dot(c, vec3f(0.2126, 0.7152, 0.0722));
  // the extra saturation is for the light, not the dark foreground
  c = lu + mix(min(gSat, 1.15), gSat, smoothstep(0.03, 0.22, lu)) * (c - lu);
  return clamp(Mi * c, vec3f(0.0), vec3f(1.0));
}
// (AgX lifts the mid-tones compared with PBR Neutral: two-thirds of a stop off so the sand sits where it did)
fn tonemapPhoto(c: vec3f) -> vec3f { return agxTM(max(c * EXPO_K * 0.63 * WB, vec3f(0.0))); }
`;

// ---------------------------------------------------------------- common
const common = /* wgsl */`
const NX: u32 = ${C.NX}u;
const NZ: u32 = ${C.NZ}u;
const CNX: u32 = ${C.NX * 2}u;
const CNZ: u32 = ${C.NZ * 2}u;
const PM: u32 = ${C.PM}u;
const WX: f32 = ${f(C.W)};
const LZ: f32 = ${f(C.L)};
const DX: f32 = ${C.W / C.NX};
const G: f32 = 9.81;
const PI: f32 = 3.14159265;
const DEPTH0: f32 = 1.8;
const YB: f32 = -2.3;
const YT: f32 = 2.4;
const MAXR: u32 = ${C.MAXR}u;
const RR: f32 = ${f(C.RR)};
const RK: f32 = ${f(C.RK)};
const NPART: u32 = ${C.NPART}u;
const RBOX: f32 = 1.5;   // atlas box half-size relative to rock scale (gives the SDF a margin)
// the sand moisture channel (wet buffer, render texture w) holds two stages of one drying curve: from 1 down to
// WET_D the fast surface film, from WET_D down to 0 the slow damp memory of the pores
const WET_D: f32 = 0.25;
const SUN_K: f32 = 150.0;   // soft-shadow penumbra: 1/tan(half-angle); 150 ~ 0.38 deg, near the sun's 0.27 (was 10-14, 5.7 deg)
// runoff film on the rocks (rockFilmGeo / rockFilm / shadeRock): a lat-long map round each rock's centre
const RF_W: f32 = 256.0; const RF_H: f32 = 128.0;
fn rfDir(u: f32, v: f32) -> vec3f { let lat = (v - 0.5) * PI; let lon = u * 2.0 * PI; return vec3f(cos(lat) * cos(lon), sin(lat), cos(lat) * sin(lon)); }
fn rfUV(d: vec3f) -> vec2f { let lat = asin(clamp(d.y, -1.0, 1.0)); var lon = atan2(d.z, d.x); if (lon < 0.0) { lon += 2.0 * PI; } return vec2f(lon / (2.0 * PI), lat / PI + 0.5); }
const MAXP: u32 = 16u;   // props: toys, boats, crabs
const NROPE: u32 = 4u;   // interactive kelp fronds
// giant-kelp forest (grown in main.js growKelpForest, moved by kelpSim / kelpBuild): one data buffer
const KNF: u32 = ${C.KNF}u;        // frond slots
const KMAXN: u32 = ${C.KMAXN}u;    // chain nodes per frond
const KNB: u32 = ${C.KNB}u;        // blade slots
const KFR_OFF: u32 = 0u;                            // fronds, 3 vec4: (base x, z, segment length, nodes) (first blade, blades, stipe radius, density rank) (holdfast x, z, holdfast size, seed)
const KNS: u32 = 3u;
const KND_OFF: u32 = KNF * 3u;                      // nodes, KNS vec4: (position, simulated) (velocity) (water velocity last substep, surface height last frame, surface rate of rise smoothed)
const KBS_OFF: u32 = KND_OFF + KNF * KMAXN * KNS;   // blade growth, 2 vec4: (frond, arc position, length, half width) (age, twist, phase, kind)
const KGR_OFF: u32 = KBS_OFF + KNB * 7u;            // the hand, 3 vec4: (target, held blade + 1) (frond being pulled or -1, node coordinate, grip length, tension) (hovered blade + 1, 0, 0, 0)
const KBD_OFF: u32 = KBS_OFF + KNB * 2u;            // blade pose this frame, 5 vec4: (bladder, length) (axis, half width) (side, age) (smoothed axis, kind + canopy) (flutter phase, flow speed)
// and a voxel grid listing what lies near each 0.2 m voxel, with a 4x4x4-voxel block level for skipping
// empty water: [voxel counts][block flags][entries]; entry = type << 30 | id (0 stipe piece, 1 blade, 2 holdfast)
const KGX: u32 = ${C.KGX}u; const KGY: u32 = ${C.KGY}u; const KGZ: u32 = ${C.KGZ}u;
const KBX: u32 = (KGX + 3u) / 4u; const KBY: u32 = (KGY + 3u) / 4u; const KBZ: u32 = (KGZ + 3u) / 4u;
const KG_NV: u32 = KGX * KGY * KGZ; const KG_NB: u32 = KBX * KBY * KBZ;
const KG_CAP: u32 = ${C.KG_CAP}u;
const KG_O = vec3f(-0.5, -2.3, -0.5); const KG_VS: f32 = 0.2;
const KG_M: f32 = 0.05;   // every piece within this distance of a voxel is listed in it
// after the block flags: the far level of detail's sums on its own, finer grid (0.1 m cells over the same box:
// blade and stipe area, 1e-5 m^2; age x area; stipe area alone), then the entry lists
const KM_VS: f32 = 0.1; const KMX: u32 = KGX * 2u; const KMY: u32 = KGY * 2u; const KMZ: u32 = KGZ * 2u;
const KM_N: u32 = KMX * KMY * KMZ;
const KG_DN: u32 = KG_NV + KG_NB; const KG_AG: u32 = KG_DN + KM_N; const KG_ST: u32 = KG_AG + KM_N; const KG_E0: u32 = KG_ST + KM_N;
// kelp shadow volume: a light-space grid over the kelp forest. Its columns hang from a plane just above
// the water along the refracted sun ray, 4 cm apart, with KSY layers down to below the deepest sea bed.
const KSX: u32 = 330u; const KSZ: u32 = 300u; const KSY: u32 = 48u;
const KS_X0: f32 = -0.6; const KS_Z0: f32 = -0.6; const KS_DX: f32 = 0.04;
const KS_UP: f32 = 0.45; const KS_YBOT: f32 = -2.15; const KS_BLUR: f32 = 0.02;
const ROPEN: u32 = 40u;  // points per frond (smooth curve through the physics nodes)
const RSTRIDE: u32 = 81u; // vec4 per frond: bound, ROPEN points (pos, contact), ROPEN (rest height, seed, links)

struct Sim {
  dt: f32, time: f32, swellH: f32, swellT: f32,
  swellDir: f32, foamAmt: f32, frameDt: f32, wind: f32,
  splash: vec4f,
  stir: vec4f,
  stirR: f32, frame: u32, irregular: f32, windDir: f32,
  rogueT: f32, rogueH: f32, sprayAmt: f32, setAmt: f32,
  tide: f32, algae: f32, night: f32, barrel: f32,
  carveA: vec4f,   // stroke segment x0, z0, x1, z1
  carveB: vec4f,   // radius, depth per pass, active, erosion speed
  carveC: vec4f,   // stroke id, max depth, seaweed amount, sand-bucket lip height
  pour: vec4f,     // water bucket: x, z, inflow (m/s of depth at the centre), radius
  sandPour: vec4f, // sand bucket: x, z, grains to emit this frame, ring-buffer start index
  dbg: vec4f,      // URL tunables (not baked into the source): bed time speed, KOUT, KOUT_ROCK, KROCK
  dbg2: vec4f,     // GAMB, KBRK, -, -
};

struct RU {
  camPos: vec4f,   // w: time
  camRight: vec4f, // w: tan(fov/2)
  camUp: vec4f,    // w: aspect
  camFwd: vec4f,   // w: backdrop (0 studio, 1 sky)
  sunDir: vec4f,   // w: sun power
  absorb: vec4f,   // w: foam visibility
  scatter: vec4f,  // w: rock highlight id
  misc: vec4f,     // res.x, res.y, wind, flow weight A
  misc2: vec4f,    // windDir, exposure, caustics on, cloud cover
  misc3: vec4f,    // night (0..1), algae amount, tide level (m), seated view (beach mirrored sideways)
  misc4: vec4f,    // hover x, hover z, hover kind (0 none, 1 water, 2 sand), hover radius
  misc5: vec4f,    // TAA sub-pixel jitter (pixels x, y), cloud drift offset
  misc6: vec4f,    // bucket: x, z, ground height, state (0 hidden, 1 water held, 2 water pouring, 3 sand held, 4 sand pouring)
  misc7: vec4f,    // cloud march steps (runtime loop bounds: constant bounds get unrolled), kelp forest density, scene passes (2), sim dt
  misc8: vec4f,    // diffuse attenuation Kd (1/m, rgb): how fast light reaching depth fades (the view's haze uses
                   // the beam attenuation, absorb + scatter: most scattering is forward and keeps light going down);
                   // w: asset inspection (kelp alone: 1 on white, 2 on black)
  misc9: vec4f,    // clean room: on, solo frond range [y, z), surge amplitude (m/s)
  lim: vec4f,      // march trip counts, read at run time: marchAir, underwater, softShadow, marchRocks (measured:
                   // neither the compile time nor the frame time differ from literal bounds, so these are a knob
                   // for experiments, __beach.lim, not a compile-time saving)
  lim2: vec4f,     // marineSnow cells, ropeShadow steps, shellRay cells, shellRay samples
  dbgA: vec4f,     // URL tunables (kept out of the source so changing one never recompiles): shells multiplier,
                   // kelp far-LOD footprint (m), kelp medium density scale, kelp far-LOD force (1 everywhere, -1 nowhere)
  dbgB: vec4f,     // kelp medium step cap (m), its brightness, its transmission; water-pass checkerboard phase
  fog: vec4f,      // sea fog: front position along the wind (m), density (1/m), bank top (m), on
  sunCol: vec4f,   // the sunlight on the scene, computed from today's air (or the moon's); w: sun power
  sunTrue: vec4f,  // where the sun really is, day or night; w: its elevation in radians
  moonDir: vec4f,  // where the moon is; w: fraction lit
  ambCol: vec4f,   // the sky's mean light, from the camera's meter, for the raster overlays
  fog2: vec4f,     // sea fog: fraction of the sun it takes under the bank, distance the air has moved (m), base height (m), -
  debris: vec4f,   // sea floor debris: the setting (0 clear .. 4 very heavy), loose pieces out, surge-drift scale, -
};
const GLOW = vec3f(0.06, 0.45, 1.0);   // bioluminescent blue

fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn hash2i(p: vec2i) -> f32 {
  return f32(pcg((bitcast<u32>(p.x) * 1597334677u) ^ pcg(bitcast<u32>(p.y) + 12345u)) >> 8u) * (1.0 / 16777216.0);
}
fn hash3i(p: vec3i) -> f32 {
  return f32(pcg(bitcast<u32>(p.x) ^ pcg(bitcast<u32>(p.y) ^ pcg(bitcast<u32>(p.z) + 7u))) >> 8u) * (1.0 / 16777216.0);
}
fn rnd(s: ptr<function, u32>) -> f32 {
  *s = pcg(*s);
  return f32(*s >> 8u) * (1.0 / 16777216.0);
}
fn vnoise2(p: vec2f) -> f32 {
  let i = vec2i(floor(p));
  let fr = fract(p);
  let u = fr * fr * (3.0 - 2.0 * fr);
  let a = hash2i(i);
  let b = hash2i(i + vec2i(1, 0));
  let c = hash2i(i + vec2i(0, 1));
  let d = hash2i(i + vec2i(1, 1));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}
fn vnoise3(p: vec3f) -> f32 {
  let i = vec3i(floor(p));
  let fr = fract(p);
  let u = fr * fr * (3.0 - 2.0 * fr);
  let a = mix(hash3i(i), hash3i(i + vec3i(1, 0, 0)), u.x);
  let b = mix(hash3i(i + vec3i(0, 1, 0)), hash3i(i + vec3i(1, 1, 0)), u.x);
  let c = mix(hash3i(i + vec3i(0, 0, 1)), hash3i(i + vec3i(1, 0, 1)), u.x);
  let d = mix(hash3i(i + vec3i(0, 1, 1)), hash3i(i + vec3i(1, 1, 1)), u.x);
  return mix(mix(a, b, u.y), mix(c, d, u.y), u.z);
}
fn fbm2(p: vec2f, oct: i32) -> f32 {
  var a = 0.5; var s = 0.0; var q = p;
  for (var i = 0; i < oct; i++) { s += a * vnoise2(q); q = q * 2.03 + vec2f(17.1, 9.3); a *= 0.5; }
  return s;
}
fn fbm3(p: vec3f, oct: i32) -> f32 {
  var a = 0.5; var s = 0.0; var q = p;
  for (var i = 0; i < oct; i++) { s += a * vnoise3(q); q = q * 2.03 + vec3f(17.1, 9.3, 4.7); a *= 0.5; }
  return s;
}
fn smax(a: f32, b: f32, k: f32) -> f32 {
  let h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
  return mix(a, b, h) + k * h * (1.0 - h);
}

// Wind chop as a slope field: a randomised spectrum (log-spread wavelengths 5 cm - 1.6 m, broad
// directional spread, random phases) with capillary-gravity dispersion, plus advected noise so no two
// components lock into a visible grid. 'foot' (pixel footprint) fades waves too small to resolve.
fn ripplesGrad(xz: vec2f, t: f32, wind: f32, windDir: f32, foot: f32, w: f32) -> vec2f {
  return ripplesGradN(xz, t, wind, windDir, foot, 20, w);
}
// nW = how many components (shortest first); caustics only need the short, high-curvature ones.
// w (0 thin swash .. 1 surf) only reweights amplitudes: deeper water loses the short components and
// softens the rest. The domain and time are the same everywhere, so the pattern stays phase-coherent
// across depths and across frames however long the session has run.
fn ripplesGradN(xz: vec2f, t: f32, wind: f32, windDir: f32, foot: f32, nW: i32, w: f32) -> vec2f {
  var g = vec2f(0.0);
  for (var i = 0; i < nW; i++) {
    let h1 = hash2i(vec2i(i, 77)); let h2 = hash2i(vec2i(i, 91)); let h3 = hash2i(vec2i(i, 13));
    let lam = 0.05 * pow(32.0, (f32(i) + h1) / 20.0);
    let spread = (h2 - 0.5) + (h3 - 0.5);   // triangular: most energy near the wind direction
    let ang = windDir + spread * mix(2.4, 1.1, smoothstep(0.12, 0.6, lam));
    let d = vec2f(cos(ang), sin(ang));
    let k = 2.0 * PI / lam;
    let om = sqrt(G * k + 0.0000728 * k * k * k);
    let amp = wind * 0.0072 * lam * smoothstep(foot * 2.5, foot * 6.0, lam) * mix(1.0, smoothstep(0.08, 0.5, lam), w) * mix(1.0, 0.75, w);
    let ph = k * dot(d, xz) - om * t + h3 * 40.0 + h1 * 17.0;
    g += d * (amp * k * cos(ph));
  }
  // cat's paws: the wind comes in gusts, so the chop has patches of calm
  g *= 0.5 + 1.1 * vnoise2(xz * 0.07 + vec2f(t * 0.02, -t * 0.013));
  // short irregular wavelets riding on the chop
  let fade = smoothstep(foot * 3.0, foot * 8.0, 0.08);
  let q = xz * 9.0 + vec2f(cos(windDir), sin(windDir)) * t * 0.6;
  let e = 0.05;
  let n0 = vnoise2(q); let nx = vnoise2(q + vec2f(e, 0.0)); let nz = vnoise2(q + vec2f(0.0, e));
  g += vec2f(nx - n0, nz - n0) / e * 9.0 * 0.0016 * wind * fade * mix(1.0, 0.25, w);
  return g;
}

// Incoming sea state at the offshore (z = 0) boundary.
// Long-period groundswell in shallow water is cnoidal-like: peaked crests, long flat troughs.
// Crest-to-trough of this profile is 1 with zero mean (mean of c^4 over a period is 35/128).
fn swellShape(ph: f32) -> f32 {
  let c = 0.5 + 0.5 * cos(ph);
  let c2 = c * c;
  return c2 * c2 - 0.2734;
}
// Height factor for wave number n: sets of ~6 waves, then a lull of ~6 small ones; set strength varies.
fn waveAmp(n: f32, setAmt: f32) -> f32 {
  let g = floor(n / 12.0);
  let pos = n - g * 12.0;
  let inSet = pos < 6.0;
  // normalised so the biggest wave of the biggest set equals the "set wave height" slider
  let env = select(0.25 + 0.1 * hash2i(vec2i(i32(n), 5)), pow(sin(PI * (pos + 0.5) / 6.0), 0.7) * (0.75 + 0.25 * hash2i(vec2i(i32(g), 9))), inSet);
  return mix(0.8, env, setAmt) * (0.88 + 0.12 * hash2i(vec2i(i32(n), 3)));
}
fn etaIn(x: f32, t: f32, s: Sim) -> f32 {
  let c = sqrt(G * DEPTH0);
  // groundswell (summer south swell): each crest's height blends to the next across the trough
  let w = 2.0 * PI / s.swellT;
  let k = w / c;
  let wn = (w * t - k * sin(s.swellDir) * x) / (2.0 * PI);
  let wi = floor(wn);
  let amp = mix(waveAmp(wi, s.setAmt), waveAmp(wi + 1.0, s.setAmt), smoothstep(0.3, 0.7, wn - wi));
  // Two groundswell trains instead of one, so the crests are not perfectly coherent along the beach:
  // a second train at a slightly shorter period (T * 0.92) and approach angle (+0.2 rad). The pair
  // beats in time (about 165 s at 14.5 s) and shares the set envelope, so lulls stay lulls. At diorama
  // scale the angle alone bends a crest by only ~0.3 rad across the 12 m width, so the second train
  // also carries a slow along-shore phase warp (the canyon refracting the swell): one end of the beach
  // sees its crest ~1.5 s before the other, and the summed crest line curves and peels instead of
  // standing up all at once. Weights 0.85 / 0.45 keep the mean energy near the single train's (0.92x)
  // with the in-phase peak at 1.3x the slider height.
  let wg2 = w / 0.92;
  let kg2 = wg2 / c;
  let warp = 0.8 * sin(x * 0.5 + 0.7 + 0.04 * t);
  let phg2 = wg2 * t - kg2 * sin(s.swellDir + 0.2) * x + warp + 2.4;
  var e = s.swellH * amp * (0.85 * swellShape(2.0 * PI * wn) + 0.45 * swellShape(phg2));
  // short-period wind swell from the northwest
  let w2 = 2.0 * PI / 7.2;
  let ph2 = w2 / c * sin(-0.42) * x - w2 * t + 1.7;
  e += s.irregular * 0.09 * (sin(ph2) + 0.25 * sin(2.0 * ph2 + 0.8));
  e *= clamp(t / 6.0, 0.0, 1.0);
  // rogue / solitary wave pulse triggered from the UI
  let dtr = (t - s.rogueT) / 0.75;
  let ch = cosh(clamp(dtr, -20.0, 20.0));
  e += s.rogueH / (ch * ch) * (1.0 + 0.15 * sin(x * 0.9));
  return e + s.tide;
}
`;

// Shared rock SDF lookup; module must declare rocks, atlas, linSamp.
const rockLib = /* wgsl */`
fn sdBox(p: vec3f, b: vec3f) -> f32 {
  let q = abs(p) - b;
  return length(max(q, vec3f(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}
fn rockDistI(p: vec3f, i: u32) -> f32 {
  let a = rocks[i * 2u];
  let bb = rocks[i * 2u + 1u];
  if (a.w <= 0.0) { return 1e3; }
  let s = a.w * RBOX;
  let d0 = p - a.xyz;
  let r = length(d0);
  if (r > a.w * 1.5) { return r - a.w * 1.1; }
  let cy = cos(bb.x); let sy = sin(bb.x);
  let q = vec3f(cy * d0.x - sy * d0.z, d0.y, sy * d0.x + cy * d0.z) / s;
  let qb = sdBox(q, vec3f(0.97));
  if (qb > 0.0) { return (qb + 0.2) * s; }
  let zv = clamp((bb.y + q.z * 0.5 + 0.5) * RR, bb.y * RR + 0.5, (bb.y + 1.0) * RR - 0.5);
  let uvw = vec3f(q.x * 0.5 + 0.5, q.y * 0.5 + 0.5, zv / (RR * RK));
  return textureSampleLevel(atlas, linSamp, uvw, 0.0).r * s;
}
var<private> gMask: u32 = 0xFFFFFFFFu;
fn rockDist(p: vec3f) -> vec2f {
  var best = vec2f(1e3, -1.0);
  var m = gMask;
  loop {
    if (m == 0u) { break; }
    let i = firstTrailingBit(m);
    m &= m - 1u;
    if (i >= MAXR + MAXP) { break; }
    var d: f32;
    if (i < MAXR) { d = rockDistI(p, i); } else { d = extraDistI(p, i - MAXR); }
    if (d < best.x) { best = vec2f(d, f32(i)); }
  }
  return best;
}
// Rocks whose bounding sphere the segment ro + rd*[0,tmax] passes within 'pad' of.
fn rayMask(ro: vec3f, rd: vec3f, tmax: f32, pad: f32) -> u32 {
  var m = 0u;
  for (var i = 0u; i < MAXR; i++) {
    let a = rocks[i * 2u];
    if (a.w <= 0.0) { continue; }
    let r = a.w * 1.15 + pad;
    let oc = ro - a.xyz;
    let t = clamp(-dot(oc, rd), 0.0, tmax);
    let q = oc + rd * t;
    if (dot(q, q) < r * r) { m |= 1u << i; }
  }
  // props (floating toys, boats, crabs) occupy mask bits above the rocks
  for (var j = 0u; j < MAXP; j++) {
    let bnd = extraBound(j);
    if (bnd.w <= 0.0) { continue; }
    let r = bnd.w + pad;
    let oc = ro - bnd.xyz;
    let t = clamp(-dot(oc, rd), 0.0, tmax);
    let q = oc + rd * t;
    if (dot(q, q) < r * r) { m |= 1u << (MAXR + j); }
  }
  return m;
}
fn pointMask(p: vec3f, pad: f32) -> u32 { return rayMask(p, vec3f(0.0, 1.0, 0.0), 0.0, pad); }
`;

// ---------------------------------------------------------------- props
// Toys, boats and crabs as signed-distance shapes in their own local frame (unit ~ 1, scaled by s).
// Per prop, 4 x vec4: (pos, s) (rot row0, type) (rot row1, anim) (rot row2, variant)
// type: 1 rubber duck, 2 giant duck, 3 pool ring, 4 flamingo floaty, 5 kayak, 6 row boat, 7 crab
// Shapes are evaluated only in the propBake pass, which bakes each prop into a 64^3 distance texture;
// the ray tracer just samples that texture (keeps the tracer small: fast to compile, cheap to march).
const PB = 128;  // prop atlas resolution per prop (2.5 cm on a 3 m boat, under 2 mm on the duck)
const propCommon = /* wgsl */`
const PBR: f32 = ${PB}.0;
fn sdEll(p: vec3f, r: vec3f) -> f32 { let k0 = length(p / r); let k1 = length(p / (r * r)); return k0 * (k0 - 1.0) / max(k1, 1e-5); }
fn propBoundLocal(t: f32) -> f32 {
  if (t < 2.5) { return 1.2; }   // ducks (scanned mesh baked with B = 1.2)
  if (t < 3.5) { return 0.62; }  // ring
  if (t < 4.5) { return 1.12; }  // flamingo
  if (t < 5.5) { return 1.64; }  // kayak
  if (t < 6.5) { return 1.6; }   // row boat
  if (t < 7.5) { return 1.15; }  // crab
  if (t < 8.5) { return 1.15; }  // leopard shark
  if (t < 9.5) { return 1.3; }   // round stingray (disc + tail)
  return 1.3;                    // garibaldi, kelp bass (snout +1, caudal tip -1.25)
}
`;
const propShapeLib = /* wgsl */`
fn sdCap(p: vec3f, a: vec3f, b: vec3f, r: f32) -> f32 {
  let pa = p - a; let ba = b - a;
  let hh = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
  return length(pa - ba * hh) - r;
}
fn sdTor(p: vec3f, R: f32, r: f32) -> f32 { return length(vec2f(length(p.xz) - R, p.y)) - r; }
fn sdBx(p: vec3f, b: vec3f) -> f32 { let q = abs(p) - b; return length(max(q, vec3f(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0); }
fn smn(a: f32, b: f32, k: f32) -> f32 { let hh = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0); return mix(b, a, hh) - k * hh * (1.0 - hh); }
// 2D triangle distance (signed), used for fins
fn sdTri2(p: vec2f, a: vec2f, b: vec2f, c: vec2f) -> f32 {
  let e0 = b - a; let e1 = c - b; let e2 = a - c;
  let v0 = p - a; let v1 = p - b; let v2 = p - c;
  let pq0 = v0 - e0 * clamp(dot(v0, e0) / dot(e0, e0), 0.0, 1.0);
  let pq1 = v1 - e1 * clamp(dot(v1, e1) / dot(e1, e1), 0.0, 1.0);
  let pq2 = v2 - e2 * clamp(dot(v2, e2) / dot(e2, e2), 0.0, 1.0);
  let sg = sign(e0.x * e2.y - e0.y * e2.x);
  let d = min(min(vec2f(dot(pq0, pq0), sg * (v0.x * e0.y - v0.y * e0.x)),
                  vec2f(dot(pq1, pq1), sg * (v1.x * e1.y - v1.y * e1.x))),
                  vec2f(dot(pq2, pq2), sg * (v2.x * e2.y - v2.y * e2.x)));
  return -sqrt(d.x) * sign(d.y);
}
// a thin fin: 2D outline extruded to a thickness that tapers toward its edge, with rounded edges
fn finD(d2: f32, w: f32, th: f32) -> f32 {
  let t = th * clamp(0.35 - d2 * 18.0, 0.35, 1.0);
  return length(max(vec2f(d2, abs(w) - t), vec2f(0.0))) + min(max(d2, abs(w) - t), 0.0) - 0.002;
}

// Leopard shark (Triakis semifasciata), as seen at La Jolla Shores: slim, short broad flattened snout,
// two triangular dorsals (the second nearly as big as the first), long heterocercal tail with a small
// lower lobe. Body along local x: snout +1, tail tip -1.1 (local units x s = 0.7 -> ~1.5 m).
// anim = tail-beat phase: a travelling wave, amplitude growing toward the tail.
fn leopardLat(x: f32, anim: f32) -> f32 {
  let a = 0.075 * pow(clamp((0.55 - x) / 1.65, 0.0, 1.0), 1.5) + 0.006;
  return a * sin(x * 4.2 + anim);
}
fn leopardR(x: f32) -> vec2f {
  // half height, half width of the body section at x
  var r: f32;
  if (x > 0.35) { r = 0.1 * pow(clamp((1.0 - x) / 0.65, 0.0, 1.0), 0.42); }
  else { r = 0.026 + 0.074 * pow(0.5 + 0.5 * cos(PI * clamp((0.35 - x) / 1.05, 0.0, 1.0)), 0.9); }
  let flat = smoothstep(0.45, 0.9, x);   // head and snout flattened top-to-bottom
  return vec2f(r * mix(1.0, 0.78, flat), r * mix(0.92, 1.18, flat));
}
fn leopardSDF(q0: vec3f, anim: f32) -> f32 {
  var q = q0;
  q.z -= leopardLat(q.x, anim);
  let rr = leopardR(q.x);
  let yc = 0.012 * smoothstep(0.2, -0.6, q.x);   // tail stock rides a touch higher
  let e = length(vec2f((q.y - yc) / rr.x, q.z / rr.y));
  var d = (e - 1.0) * min(rr.x, rr.y);
  d = max(d, max(q.x - 1.0, -0.8 - q.x));
  let p2 = q.xy;
  // dorsal fins (vertical, swept back)
  d = smn(d, finD(sdTri2(p2, vec2f(0.24, 0.06), vec2f(0.02, 0.06), vec2f(0.05, 0.205)), q.z, 0.009), 0.02);
  d = smn(d, finD(sdTri2(p2, vec2f(-0.3, 0.035), vec2f(-0.5, 0.03), vec2f(-0.47, 0.155)), q.z, 0.007), 0.015);
  // anal fin
  d = smn(d, finD(sdTri2(p2, vec2f(-0.48, -0.02), vec2f(-0.62, -0.015), vec2f(-0.6, -0.085)), q.z, 0.006), 0.012);
  // caudal fin: long upper lobe with a notch near the tip, short lower lobe
  var cd = sdTri2(p2, vec2f(-0.7, 0.03), vec2f(-0.86, -0.02), vec2f(-1.12, 0.13));
  cd = min(cd, sdTri2(p2, vec2f(-0.74, -0.01), vec2f(-0.86, -0.02), vec2f(-0.87, -0.1)));
  cd = max(cd, -sdTri2(p2, vec2f(-1.0, 0.05), vec2f(-1.06, 0.06), vec2f(-1.03, 0.0)));
  d = smn(d, finD(cd, q.z, 0.008), 0.02);
  // paired fins: pectorals (big, angled down and back), pelvics (small)
  let az = abs(q.z);
  let pec = sdTri2(vec2f(q.x, az), vec2f(0.58, 0.07), vec2f(0.42, 0.07), vec2f(0.38, 0.27));
  d = smn(d, finD(pec, q.y + 0.055 + (az - 0.07) * 0.32, 0.008), 0.02);
  let pel = sdTri2(vec2f(q.x, az), vec2f(-0.06, 0.04), vec2f(-0.17, 0.04), vec2f(-0.19, 0.12));
  d = smn(d, finD(pel, q.y + 0.06 + (az - 0.04) * 0.25, 0.006), 0.012);
  return d;
}

// ---- rowing dinghy: a 10 ft (3.05 m) wooden boat, beam 1.28 m, transom stern, plumb stem, round bilge,
// two rowing thwarts and a stern seat, varnished rubrail, bronze rowlocks, oars stowed inside.
// Local units are metres (s = 1). Bow +x, transom -x.
// BTH: skin thickness, kept at ~2 bake cells (2.5 cm each) so the shell never breaks into holes
const BXB: f32 = 1.52; const BXT: f32 = -1.42; const BXM: f32 = -0.15; const BBM: f32 = 0.64; const BTH: f32 = 0.045;
fn boatHB(x: f32) -> f32 {
  if (x >= BXM) { return BBM * pow(max(1.0 - pow((x - BXM) / (BXB - BXM), 2.0), 0.0), 0.75); }
  return mix(BBM, 0.47, pow((BXM - x) / (BXM - BXT), 2.0));
}
fn boatSheer(x: f32) -> f32 {
  if (x >= BXM) { return 0.1 + 0.14 * pow((x - BXM) / (BXB - BXM), 2.0); }
  return 0.1 + 0.05 * pow((BXM - x) / (BXM - BXT), 2.0);
}
fn boatKeel(x: f32) -> f32 {
  if (x >= BXM) { return -0.4 + 0.52 * pow(smoothstep(0.55, BXB, x), 1.6); }
  return -0.4 + 0.15 * pow((BXM - x) / (BXM - BXT), 2.0);
}
// hull solid for an inset t (0 = outer skin): round-bilge sections from keel to sheer
fn boatHullD(q: vec3f, t: f32) -> f32 {
  let x = clamp(q.x, BXT, BXB);
  let hb = max(boatHB(x) - t, 0.002);
  let ys = boatSheer(x) + select(0.0, 0.5, t > 0.0);   // the inner solid is open at the top
  let yk = boatKeel(x) + t;
  let depth = max(boatSheer(x) - yk, 0.01);
  let u = abs(q.z) / hb;
  let v = clamp((boatSheer(x) - q.y) / depth, 0.0, 1.5);
  var d = (pow(pow(u, 2.6) + pow(v, 2.0), 0.5) - 1.0) * min(hb, depth) * 0.75;
  d = max(d, q.y - ys);
  d = max(d, max(BXT + t - q.x, q.x - BXB + select(0.0, 0.2, t > 0.0)));
  return d;
}
// x: distance, y: part (0 painted hull, 1 interior planking, 2 thwarts/seats, 3 oars, 4 rubrail, 5 rowlocks, 6 keel)
fn boatParts(q: vec3f) -> vec2f {
  let o = boatHullD(q, 0.0);
  let inn = boatHullD(q, BTH);
  var best = vec2f(max(o, -inn), select(1.0, 0.0, abs(o) < abs(inn)));
  // thwarts and stern seat, fitted between the planking
  for (var k = 0; k < 3; k++) {
    let xs = select(select(0.48, -0.28, k == 1), -1.12, k == 2);
    let dep = select(0.1, 0.2, k == 2);
    let ys = boatSheer(xs) - 0.19;
    let hw = boatHB(xs) * 0.93 - BTH;
    let dt = sdBx(q - vec3f(xs, ys, 0.0), vec3f(dep, 0.013, hw)) - 0.004;
    if (dt < best.x) { best = vec2f(dt, 2.0); }
  }
  // rubrail along the sheer, outside
  if (q.x > BXT - 0.02 && q.x < BXB - 0.03) {
    let x = clamp(q.x, BXT, BXB);
    let dr = length(vec2f(abs(q.z) - boatHB(x) - 0.006, q.y - boatSheer(x) + 0.025)) - 0.02;
    if (dr < best.x) { best = vec2f(dr, 4.0); }
  }
  // keel strip
  if (q.x > BXT && q.x < BXB) {
    let dk = length(vec2f(q.z, q.y - boatKeel(q.x) + 0.012)) - 0.022;
    if (dk < best.x) { best = vec2f(dk, 6.0); }
  }
  // bronze rowlocks on the gunwale at the rowing thwart
  let xr = -0.08;
  let rl = length(vec2f(length(vec2f(q.x - xr, q.y - boatSheer(xr) - 0.06)) - 0.04, abs(q.z) - boatHB(xr) + 0.01)) - 0.009;
  if (rl < best.x) { best = vec2f(rl, 5.0); }
  // a pair of oars stowed along the boat on the thwarts
  for (var sdi = -1; sdi <= 1; sdi += 2) {
    let zs = f32(sdi) * 0.2;
    let ya = boatSheer(-0.28) - 0.155;
    let a = vec3f(-1.0, ya, zs * 0.85); let b = vec3f(0.55, ya + 0.01, zs);
    var dd = sdCap(q, a, b, 0.019);
    dd = min(dd, sdEll(q - vec3f(0.8, ya + 0.012, zs * 1.05), vec3f(0.27, 0.011, 0.075)));
    if (dd < best.x) { best = vec2f(dd, 3.0); }
  }
  return best;
}

// ---- sit-on-top kayak in the style of the La Jolla rental fleet (Ocean Kayak Malibu class): 3.2 m,
// 0.76 m beam, rotomoulded polyethylene; a moulded seat well, foot-well channels, rear tank well,
// bow and stern rocker. Local units are metres.
fn kayakHB(x: f32) -> f32 { return 0.33 * pow(max(1.0 - pow(abs(x) / 1.6, 2.0), 0.0), 0.6); }
fn kayakSDF(q: vec3f) -> f32 {
  let ax = abs(q.x);
  let hb = max(kayakHB(q.x), 0.004);
  let yd = 0.1 + 0.08 * smoothstep(0.7, 1.6, ax);
  let yb = -0.17 + 0.12 * pow(smoothstep(0.8, 1.6, ax), 1.5);
  let yc = 0.5 * (yd + yb); let hh = 0.5 * (yd - yb);
  let u = abs(q.z) / hb; let v = abs(q.y - yc) / hh;
  var d = (pow(pow(u, 2.6) + pow(v, 2.6), 1.0 / 2.6) - 1.0) * min(hb, hh) * 0.8;
  d = max(d, ax - 1.6);
  // seat well, foot-well channels, rear tank well
  d = max(d, -(sdEll(q - vec3f(-0.15, yd + 0.015, 0.0), vec3f(0.36, 0.075, 0.21))));
  for (var sdi = -1; sdi <= 1; sdi += 2) {
    d = max(d, -(sdBx(q - vec3f(0.62, yd + 0.02, f32(sdi) * 0.13), vec3f(0.32, 0.045, 0.045)) - 0.018));
  }
  d = max(d, -(sdBx(q - vec3f(-1.0, yd + 0.025, 0.0), vec3f(0.27, 0.045, 0.17)) - 0.03));
  // moulded carry handles at the ends
  let hx = 1.48;
  let hd = length(vec2f(length(vec2f(ax - hx, q.y - 0.2)) - 0.045, q.z)) - 0.011;
  return min(d, hd);
}

// ---- classic rubber duck (vinyl, ~12 cm): egg body with a flat base and upturned tail, round head,
// broad flattened bill with a slight smile
fn duckParts(q: vec3f) -> vec2f {
  var d = sdEll(q - vec3f(-0.05, 0.02, 0.0), vec3f(0.62, 0.4, 0.46));
  d = smn(d, sdCap(q, vec3f(-0.35, 0.08, 0.0), vec3f(-0.7, 0.36, 0.0), 0.1), 0.18);
  d = max(d, -q.y - 0.31);
  d = smn(d, sdEll(q - vec3f(0.32, 0.56, 0.0), vec3f(0.31, 0.29, 0.3)), 0.16);
  let bq = q - vec3f(0.66, 0.5 - 0.35 * pow(max(q.x - 0.6, 0.0), 2.0), 0.0);
  let db = sdEll(bq, vec3f(0.17, 0.055, 0.15));
  if (db < d) { return vec2f(db, 1.0); }
  return vec2f(d, 0.0);
}

// ---- inflatables: vinyl tubes with welded seams
fn ringSDF(q: vec3f, R: f32, r: f32) -> f32 {
  var d = sdTor(q, R, r);
  // the welded equator seam stands proud by a couple of millimetres
  d -= 0.006 * exp(-pow(q.y / 0.012, 2.0));
  // inflation valve
  let vq = q - vec3f(cos(0.8) * R, r, sin(0.8) * R);
  return min(d, length(vec2f(length(vq.xz) - 0.025, vq.y - 0.01)) - 0.01);
}
fn flamingoParts(q: vec3f) -> vec2f {
  var d = ringSDF(q, 0.42, 0.17);
  // neck rising from the front of the ring in an S, tapering, then the head
  d = smn(d, sdCap(q, vec3f(0.4, 0.1, 0.0), vec3f(0.56, 0.48, 0.0), 0.095), 0.07);
  d = smn(d, sdCap(q, vec3f(0.56, 0.48, 0.0), vec3f(0.47, 0.82, 0.0), 0.075), 0.05);
  d = smn(d, sdCap(q, vec3f(0.47, 0.82, 0.0), vec3f(0.56, 1.0, 0.0), 0.062), 0.04);
  d = smn(d, sdEll(q - vec3f(0.6, 1.02, 0.0), vec3f(0.12, 0.085, 0.08)), 0.03);
  // tail feathers and folded wings
  d = smn(d, sdEll(q - vec3f(-0.52, 0.16, 0.0), vec3f(0.16, 0.12, 0.06)), 0.05);
  let wz = abs(q.z);
  d = smn(d, sdEll(vec3f(q.x + 0.05, q.y - 0.14, wz - 0.4), vec3f(0.27, 0.07, 0.1)), 0.05);
  // bill: bent down, black tip
  let bd = sdCap(q, vec3f(0.68, 1.01, 0.0), vec3f(0.8, 0.9, 0.0), 0.034);
  if (bd < d) { return vec2f(bd, 1.0); }
  return vec2f(d, 0.0);
}
// Round stingray (Urobatis halleri), the common ray of the La Jolla Shores sand flats: a near-circular disc
// about 25 cm across, thickest over the body, thinning to the wing margin, with the eyes on top and a short
// tail ending in a leaf-shaped fin. Body along local x (snout +0.5, tail tip -1.15; local units x s = 0.25).
// anim: the ripple that runs round the wing margin as it swims, and the tail's sway.
fn stingraySDF(q0: vec3f, anim: f32) -> f32 {
  var q = q0;
  let rxz = length(q.xz);
  let ang = atan2(q.z, q.x);
  let edge = smoothstep(0.12, 0.42, rxz);
  q.y -= 0.045 * sin(ang * 3.0 - anim) * edge;
  var d = sdEll(q, vec3f(0.5, 0.055, 0.46));
  d = smn(d, sdEll(q - vec3f(0.05, 0.03, 0.0), vec3f(0.3, 0.085, 0.17)), 0.08);
  d = smn(d, length(q - vec3f(0.24, 0.085, 0.085)) - 0.035, 0.02);
  d = smn(d, length(q - vec3f(0.24, 0.085, -0.085)) - 0.035, 0.02);
  let tf = clamp((-0.4 - q0.x) / 0.75, 0.0, 1.0);
  var qt = q0;
  qt.z -= 0.07 * sin(anim * 0.6 + tf * 2.5) * tf * tf;
  let dt = sdCap(qt, vec3f(-0.4, 0.01, 0.0), vec3f(-1.12, -0.01, 0.0), mix(0.045, 0.012, tf));
  let fin = sdEll(qt - vec3f(-1.0, 0.0, 0.0), vec3f(0.16, 0.055, 0.012));
  return min(smn(d, dt, 0.04), fin);
}
// its skin: grey-brown with the pale spots and short bars of the back, pale below (shadePropI)
fn stingrayMat(q: vec3f) -> vec4f {
  let n1 = vnoise3(q * 9.0); let n2 = vnoise3(q * 32.0 + 3.0);
  var c = mix(vec3f(0.25, 0.2, 0.14), vec3f(0.14, 0.12, 0.09), smoothstep(0.35, 0.7, n1));
  let spot = smoothstep(0.62, 0.72, n2) * smoothstep(0.0, 0.03, q.y);
  c = mix(c, vec3f(0.5, 0.43, 0.28), spot * 0.6);
  return vec4f(c, 0.45);
}

// ---- the reef fish of the Shores, procedural (CREATURES.md). Both are baked straight once per slot and swim
// by bending the lookup with a travelling wave (fishLat), as the leopard shark does. Local x along the body:
// snout +1, caudal fin tip about -1.25; y up; z the width.
// Garibaldi (Hypsypops rubicundus): the deep oval damselfish of the rocks, 30 cm (local units x s = 0.14).
// Blunt head, small mouth, a long dorsal fin whose spiny front is low and whose soft rear rises in a rounded
// lobe, a matching rounded anal fin, a broad caudal fin with rounded lobes and a shallow notch, big rounded
// pectorals, long pelvics with trailing tips.
fn gariLat(x: f32, anim: f32) -> f32 {
  let a = 0.012 + 0.09 * pow(clamp((0.2 - x) / 1.45, 0.0, 1.0), 1.6);
  return a * sin(x * 3.0 + anim);
}
fn pecFin(q: vec3f, bx: f32, by: f32, bz: f32, ln: f32, th: f32) -> f32 {
  let az = abs(q.z);
  let pq = vec3f(q.x - bx, q.y - by, az - bz);
  let fu = normalize(vec3f(-0.74, -0.2, 0.64));   // along the fin: back, a touch down, outward
  let fw = normalize(cross(fu, vec3f(0.0, 1.0, 0.0)));
  let fv = cross(fw, fu);
  let u = dot(pq, fu); let v = dot(pq, fv); let w = dot(pq, fw);
  var d2 = length(vec2f(u - ln * 0.5, v * 1.35)) - ln * 0.55;
  d2 = max(d2, -u - 0.02);
  return finD(d2, w, th);
}
fn gariSDF(q: vec3f) -> f32 {
  let p2 = q.xy;
  // body: deep oval, compressed; blunt rounded forehead; narrow caudal peduncle
  var d = sdEll(q - vec3f(0.0, 0.0, 0.0), vec3f(0.8, 0.44, 0.145));
  d = smn(d, sdEll(q - vec3f(0.5, 0.02, 0.0), vec3f(0.44, 0.32, 0.125)), 0.1);
  d = smn(d, sdEll(q - vec3f(-0.82, 0.0, 0.0), vec3f(0.26, 0.13, 0.07)), 0.08);
  // eyes: a little proud of the head, high and forward
  d = smn(d, length(q - vec3f(0.6, 0.14, 0.115)) - 0.06, 0.02);
  d = smn(d, length(q - vec3f(0.6, 0.14, -0.115)) - 0.06, 0.02);
  // dorsal: low spiny run from the nape, then the tall rounded soft lobe over the rear body
  var fd = sdTri2(p2, vec2f(0.5, 0.3), vec2f(-0.35, 0.3), vec2f(-0.15, 0.6));
  fd = min(fd, length(p2 - vec2f(-0.5, 0.4)) - 0.32);
  fd = max(fd, -0.86 - q.x);
  d = smn(d, finD(fd, q.z, 0.012), 0.03);
  // anal: the rounded lobe below, mirroring the soft dorsal
  var fa = length(p2 - vec2f(-0.5, -0.38)) - 0.28;
  fa = min(fa, sdTri2(p2, vec2f(-0.1, -0.3), vec2f(-0.5, -0.3), vec2f(-0.45, -0.5)));
  fa = max(fa, -0.86 - q.x);
  d = smn(d, finD(fa, q.z, 0.011), 0.03);
  // caudal: one broad fan from the peduncle, rounded lobes, a shallow notch scooped from the trailing edge
  var cd = sdTri2(p2, vec2f(-0.86, 0.0), vec2f(-1.24, 0.42), vec2f(-1.24, -0.42));
  cd = min(cd, length(p2 - vec2f(-1.14, 0.3)) - 0.11);
  cd = min(cd, length(p2 - vec2f(-1.14, -0.3)) - 0.11);
  cd = max(cd, -(length(p2 - vec2f(-1.34, 0.0)) - 0.16));
  d = smn(d, finD(cd, q.z, 0.012), 0.03);
  // pectorals: big and rounded, held back along the flank behind the gill
  d = smn(d, pecFin(q, 0.28, -0.02, 0.12, 0.42, 0.008), 0.02);
  // pelvics: long and pointed, under the pectorals, trailing back
  let az = abs(q.z);
  let pel = sdTri2(p2, vec2f(0.3, -0.3), vec2f(0.12, -0.3), vec2f(-0.12, -0.68));
  d = smn(d, finD(pel, az - 0.045, 0.006), 0.012);
  return d;
}
// Kelp bass (Paralabrax clathratus): the olive sea bass of the kelp, 35-45 cm (x s = 0.17). Elongate body,
// big mouth with the lower jaw forward, a spiny dorsal continuous with the soft dorsal, a square-cut caudal fin
// with the faintest notch, rounded pectorals, thoracic pelvics.
fn bassLat(x: f32, anim: f32) -> f32 {
  let a = 0.01 + 0.085 * pow(clamp((0.4 - x) / 1.6, 0.0, 1.0), 1.6);
  return a * sin(x * 3.6 + anim);
}
fn bassSDF(q: vec3f) -> f32 {
  let p2 = q.xy;
  var d = sdEll(q, vec3f(0.95, 0.29, 0.13));
  d = smn(d, sdEll(q - vec3f(0.5, 0.0, 0.0), vec3f(0.5, 0.25, 0.125)), 0.08);
  d = smn(d, sdEll(q - vec3f(-0.84, 0.0, 0.0), vec3f(0.24, 0.1, 0.06)), 0.08);
  // the mouth: a slit cut back from the snout, lower jaw a touch forward
  let mo = sdTri2(p2, vec2f(1.0, -0.02), vec2f(0.68, -0.07), vec2f(1.0, -0.06));
  // cut only 0.045 in from the skin (about two atlas voxels): a lip groove round the snout over a solid core,
  // so no daylight passes through the head; it opens right through only at the lips, where the head is thinner
  d = max(d, -max(mo - 0.008, -(d + 0.045)));
  // eyes
  d = smn(d, length(q - vec3f(0.66, 0.1, 0.105)) - 0.05, 0.015);
  d = smn(d, length(q - vec3f(0.66, 0.1, -0.105)) - 0.05, 0.015);
  // dorsal: one fin from the nape to the peduncle: the spiny part rises to the third spine and slopes back
  // into a shallow notch, the soft part runs level and rounds off at the rear
  var fd = sdTri2(p2, vec2f(0.45, 0.18), vec2f(-0.35, 0.18), vec2f(0.25, 0.5));
  fd = min(fd, sdTri2(p2, vec2f(-0.2, 0.18), vec2f(-0.8, 0.18), vec2f(-0.25, 0.42)));
  fd = min(fd, sdTri2(p2, vec2f(-0.25, 0.42), vec2f(-0.8, 0.18), vec2f(-0.72, 0.4)));
  fd = min(fd, sdTri2(p2, vec2f(0.1, 0.18), vec2f(-0.45, 0.18), vec2f(-0.15, 0.37)));   // the membrane across the notch
  // the spines show as a serrated edge on the front part
  fd += 0.01 * (0.5 - abs(fract(q.x * 12.0) - 0.5)) * smoothstep(-0.3, -0.1, q.x) * smoothstep(0.28, 0.36, q.y);
  d = smn(d, finD(fd, q.z, 0.01), 0.025);
  // anal fin
  let fa = sdTri2(p2, vec2f(-0.3, -0.2), vec2f(-0.72, -0.2), vec2f(-0.6, -0.42));
  d = smn(d, finD(fa, q.z, 0.009), 0.02);
  // caudal: square-cut, the trailing edge barely notched
  var cd = sdTri2(p2, vec2f(-0.92, 0.0), vec2f(-1.24, 0.32), vec2f(-1.24, -0.32));
  cd = max(cd, -(length(p2 - vec2f(-1.32, 0.0)) - 0.1));
  d = smn(d, finD(cd, q.z, 0.01), 0.025);
  // pectorals held back along the flank; pelvics below them
  d = smn(d, pecFin(q, 0.3, -0.03, 0.11, 0.34, 0.007), 0.02);
  let az = abs(q.z);
  let pel = sdTri2(p2, vec2f(0.3, -0.18), vec2f(0.16, -0.18), vec2f(0.0, -0.42));
  d = smn(d, finD(pel, az - 0.04, 0.006), 0.012);
  return d;
}
fn fishLat(x: f32, t: f32, anim: f32) -> f32 {
  if (t > 10.5) { return bassLat(x, anim); }
  return gariLat(x, anim);
}
// the swimming bend of a prop baked straight, by type (the leopard shark has its own path)
fn propBend(x: f32, t: f32, anim: f32) -> f32 {
  if (t < 11.5) { return fishLat(x, t, anim); }
  return (0.01 + 0.06 * pow(clamp((0.3 - x) / 1.5, 0.0, 1.0), 1.5)) * sin(x * 3.0 - anim);
}
fn crabLeg(q: vec3f, k: f32, side: f32, anim: f32) -> f32 {
  let ph = anim + k * 1.7 + select(0.0, PI, side > 0.0);
  let sw = sin(ph) * 0.12;
  let lift = max(sin(ph + 1.5), 0.0) * 0.1;
  let x0 = 0.2 - k * 0.14;
  let a = vec3f(x0, 0.22, side * 0.38);
  let kn = vec3f(x0 * 1.15 + sw, 0.38 + lift, side * 0.72);
  let ft = vec3f(x0 * 1.3 + sw * 1.4, 0.02 + lift, side * 0.95);
  return min(sdCap(q, a, kn, 0.045), sdCap(q, kn, ft, 0.035));
}
fn propSDF(q: vec3f, t: f32, anim: f32) -> f32 {
  if (t < 2.5) { return duckParts(q).x; }
  if (t < 3.5) { return ringSDF(q, 0.42, 0.15); }
  if (t < 4.5) { return flamingoParts(q).x; }
  if (t < 5.5) { return kayakSDF(q); }
  if (t < 6.5) { return boatParts(q).x; }
  if (t > 10.5) { return bassSDF(q); }
  if (t > 9.5) { return gariSDF(q); }
  if (t > 8.5) { return stingraySDF(q, anim); }
  if (t > 7.5) { return leopardSDF(q, anim); }
  // crab: wide shell, 4 legs a side, claws and eye stalks; anim drives the gait
  var d = sdEll(q - vec3f(0.0, 0.25, 0.0), vec3f(0.32, 0.17, 0.46));
  if (length(q) > 1.3) { return d; }
  for (var k = 0; k < 4; k++) {
    d = min(d, crabLeg(q, f32(k), 1.0, anim));
    d = min(d, crabLeg(q, f32(k), -1.0, anim));
  }
  let pinch = 0.03 * sin(anim * 0.7);
  for (var sdi = -1; sdi <= 1; sdi += 2) {
    let sd = f32(sdi);
    d = min(d, sdCap(q, vec3f(0.22, 0.25, sd * 0.25), vec3f(0.55, 0.3, sd * 0.36), 0.06));
    d = smn(d, sdEll(q - vec3f(0.68, 0.3 + pinch, sd * 0.36), vec3f(0.17, 0.08, 0.1)), 0.03);
    d = min(d, sdCap(q, vec3f(0.22, 0.36, sd * 0.1), vec3f(0.27, 0.56, sd * 0.12), 0.025));
    d = min(d, length(q - vec3f(0.27, 0.58, sd * 0.12)) - 0.05);
  }
  return d;
}
`;
// trace side: transforms, bounds, the baked-distance lookup, and surface colours
const propTraceLib = /* wgsl */`
var<private> gPropVar: f32 = 0.0;   // the shaded prop's variant (props row 3 .w)
fn propLocal(p: vec3f, j: u32) -> vec3f {
  let a = props[j * 4u];
  let d = p - a.xyz;
  return vec3f(dot(props[j * 4u + 1u].xyz, d), dot(props[j * 4u + 2u].xyz, d), dot(props[j * 4u + 3u].xyz, d)) / a.w;
}
fn extraBound(j: u32) -> vec4f {
  let a = props[j * 4u];
  if (a.w <= 0.0) { return vec4f(0.0); }
  return vec4f(a.xyz, a.w * propBoundLocal(props[j * 4u + 1u].w));
}
fn extraDistI(p: vec3f, j: u32) -> f32 {
  let a = props[j * 4u];
  if (a.w <= 0.0) { return 1e3; }
  let t = props[j * 4u + 1u].w;
  let rb = a.w * propBoundLocal(t);
  let r = length(p - a.xyz);
  // the bounding-sphere shortcut only well clear of the toy: near it, a jump from this lower bound to
  // the real distance reads as a near miss to soft shadows (dark outlines around the toy)
  if (r > rb + 0.3) { return r - rb; }
  // baked distance: local box [-B, B]^3 per prop, stacked along z in the atlas. Outside the box, the
  // distance at the nearest point inside minus the gap: a continuous lower bound (no box-shaped seams)
  let B = propBoundLocal(t);
  var ql = propLocal(p, j);
  // the leopard shark model is baked straight; it swims by bending the lookup with the tail-beat wave
  if (t > 7.5) { ql = propUnpose(ql, t, props[j * 4u + 2u].w, props[j * 4u + 3u].w); }   // the animals baked straight swim by their rig, or their species' wave
  let q = ql / B;
  let qc = clamp(q, vec3f(-0.97), vec3f(0.97));
  let gap = length(q - qc);
  let zv = clamp((f32(j) + qc.z * 0.5 + 0.5) * PBR, f32(j) * PBR + 0.5, (f32(j) + 1.0) * PBR - 0.5);
  let uvw = vec3f(qc.x * 0.5 + 0.5, qc.y * 0.5 + 0.5, zv / (PBR * f32(MAXP)));
  let din = textureSampleLevel(propAtlas, linSamp, uvw, 0.0).r;
  // inside the box the baked value is signed (negative within the toy): the normal stencil and the
  // thickness and exit marches need the real interior distance, not zero
  if (gap <= 0.0) { return din * B * a.w * 0.9; }
  return max(din - gap, gap) * B * a.w * 0.9;
}
// wood: warm base with grain running along x
fn woodCol(q: vec3f, base: vec3f) -> vec3f {
  let g = fbm3(vec3f(q.x * 2.5, q.y * 70.0, q.z * 70.0), 3);
  let ring = 0.5 + 0.5 * sin((q.y + q.z) * 260.0 + g * 9.0);
  return base * (0.75 + 0.3 * g + 0.12 * ring);
}
// Garibaldi skin: the adult's even brilliant orange, a little deeper along the back and at the fin bases,
// a faint scale lattice; the juvenile (variant 1) is redder with iridescent blue spots and blue-edged fins.
fn gariMat(q: vec3f) -> vec4f {
  let sc = vnoise3(q * vec3f(26.0, 40.0, 60.0));
  var c = vec3f(0.92, 0.23, 0.015) * (0.92 + 0.12 * sc);
  c = mix(c, vec3f(0.68, 0.14, 0.01), smoothstep(0.2, 0.42, q.y) * 0.6);
  // the eye: a black pupil in a dark ring on a thin gold rim
  let ey = length(vec2f(q.x - 0.6, q.y - 0.14));
  if (abs(q.z) > 0.1 && ey < 0.062) { return vec4f(select(vec3f(0.5, 0.25, 0.02), vec3f(0.01, 0.01, 0.01), ey < 0.045), 0.1); }
  // the mouth line
  if (q.x > 0.9 && abs(q.y + 0.02 - (q.x - 0.9) * 0.3) < 0.012) { c *= 0.45; }
  if (gPropVar > 0.5) {
    c = mix(c, vec3f(0.85, 0.2, 0.03), 0.5);
    let sp = smoothstep(0.68, 0.74, vnoise3(q * vec3f(9.0, 13.0, 30.0) + 11.0));
    c = mix(c, vec3f(0.12, 0.42, 0.95), sp * 0.85);
    let fin = smoothstep(0.26, 0.4, abs(q.y)) + smoothstep(-0.85, -1.05, q.x);
    c = mix(c, vec3f(0.2, 0.45, 0.9), clamp(fin, 0.0, 1.0) * 0.5);
  }
  return vec4f(c, 0.5);
}
// Kelp bass skin: olive-brown back, grey-brown flanks with the pale chequered blotches along the upper sides,
// faint dark bars, yellowish below (the countershade is in shadePropI); dusky fins.
fn bassMat(q: vec3f) -> vec4f {
  let n1 = vnoise3(q * vec3f(7.0, 11.0, 20.0));
  let n2 = vnoise3(q * vec3f(30.0, 44.0, 70.0) + 5.0);
  let wq = vnoise3(q * vec3f(5.0, 8.0, 20.0) + 3.0) - 0.5;
  // olive-brown back grading to grey-brown flanks (the yellowish belly is the countershade in shadePropI)
  var c = mix(vec3f(0.3, 0.27, 0.16), vec3f(0.13, 0.13, 0.06), smoothstep(-0.05, 0.26, q.y));
  c *= 0.9 + 0.2 * n2;
  // the pale blotches: a loose chequer along the upper flank, the cells warped and their edges soft, each
  // one there or not by a second noise
  let cx = q.x * 3.4 + 0.45 * wq; let cy = q.y * 7.5 + 0.35 * wq;
  let chq = smoothstep(-0.3, 0.3, -sin(cx * 6.2832) * sin(cy * 6.2832));
  let there = smoothstep(0.35, 0.55, n1 + 0.15 * wq);
  let band = smoothstep(-0.1, 0.02, q.y) * smoothstep(0.3, 0.2, q.y);
  let blotch = chq * there * band;
  c = mix(c, vec3f(0.52, 0.52, 0.42), blotch * 0.7);
  // faint dark bars
  c *= 1.0 - 0.08 * (0.5 + 0.5 * sin(q.x * 10.0 + 1.0)) * smoothstep(-0.2, 0.1, q.y);
  let ey = length(vec2f(q.x - 0.66, q.y - 0.1));
  if (abs(q.z) > 0.09 && ey < 0.052) { return vec4f(select(vec3f(0.5, 0.42, 0.18), vec3f(0.01, 0.01, 0.01), ey < 0.036), 0.1); }
  if (abs(q.z) < 0.05 && abs(q.y) > 0.2) { c *= 0.75; }   // dusky fins
  // the mouth line: the groove is now lit like the skin and props do not shadow themselves, so it is drawn dark
  let moM = sdTri2(q.xy, vec2f(1.0, -0.02), vec2f(0.68, -0.07), vec2f(1.0, -0.06)) - 0.008;
  c *= mix(0.3, 1.0, smoothstep(-0.004, 0.006, moM));
  return vec4f(c, 0.5);
}
// ---- baked animal models (main.js MODELS): which slot of the colour atlas a type uses, whether its files
// loaded (R.debris.w carries the mask), and its colour
const MODEL_N: f32 = ${C.MODEL_N}.0;
fn modelSlot(t: f32) -> i32 {
  ${C.MODELS.map((m, i) => `if (abs(t - ${m.type}.0) < 0.5) { return ${i}; }`).join('\n  ')}
  return -1;
}
fn modelOn(slot: i32) -> bool { return slot >= 0 && ((u32(R.debris.w + 0.5) >> u32(slot)) & 1u) == 1u; }
// a prop draws its model when one is loaded for its type and it is the plain variant (variant 1, the juvenile
// garibaldi, keeps the procedural shape and skin until it has a model of its own)
fn useModel(t: f32, variant: f32) -> bool { return modelOn(modelSlot(t)) && variant < 0.5; }
fn modelGain(slot: i32) -> vec3f {
  ${C.MODELS.map((m, i) => `if (slot == ${i}) { return vec3f(${m.gain.map((v) => v.toFixed(3)).join(', ')}); }`).join('\n  ')}
  return vec3f(1.0);
}
fn modelCol(q: vec3f, t: f32, slot: i32) -> vec4f {
  let B = propBoundLocal(t);
  let uv = clamp(q / B * 0.5 + 0.5, vec3f(0.0), vec3f(1.0));
  let z = (f32(slot) + clamp(uv.z, 0.5 / PBR, 1.0 - 0.5 / PBR)) / MODEL_N;
  let c = textureSampleLevel(modelColTex, linSamp, vec3f(uv.x, uv.y, z), 0.0);
  // the gain keeps the hue: clamping each channel on its own let a clipped red fall behind green, turning a
  // bright orange flank yellow
  let cg = pow(c.rgb, vec3f(2.2)) * modelGain(slot);
  return vec4f(cg * min(1.0, 0.95 / max(max(cg.r, max(cg.g, cg.b)), 1e-4)), clamp(c.a, 0.25, 0.9));
}
// ---- a rigged model: the lookup un-posed by the rig's tables (the spine's lateral and vertical offset at the
// point's station along the body for the clip frame the swim phase picks, then each limb's hinge rotation
// undone about its root for points out along that limb). Without a rig: the procedural swim wave.
fn rotAxis(v: vec3f, ax: vec3f, ang: f32) -> vec3f {
  let c = cos(ang); let s = sin(ang);
  return v * c + cross(ax, v) * s + ax * dot(ax, v) * (1.0 - c);
}
// the skinned model's bone transform at bind-space point q (two influences, blended), as a 3x3 and a shift
fn skinMat(q: vec3f, t: f32, slot: i32, matOff: i32, NJ: i32, f0: i32, f1: i32, fw: f32, m3: ptr<function, mat3x3f>, sh: ptr<function, vec3f>) {
  let B = propBoundLocal(t);
  let vc = vec3i(clamp(vec3f(floor((q / B * 0.5 + 0.5) * PBR)), vec3f(0.0), vec3f(PBR - 1.0)));
  let w = textureLoad(modelSkinTex, vec3i(vc.x, vc.y, vc.z + slot * i32(PBR)), 0);
  let ja = i32(w.x * 255.0 + 0.5); let jb = i32(w.y * 255.0 + 0.5);
  let wa = w.z; let wb = w.w;
  var m = mat3x3f(vec3f(0.0), vec3f(0.0), vec3f(0.0)); var s = vec3f(0.0);
  for (var k = 0; k < 2; k++) {
    let j = select(jb, ja, k == 0); let wk = select(wb, wa, k == 0);
    if (wk <= 0.0) { continue; }
    for (var fi = 0; fi < 2; fi++) {
      let o = matOff + (select(f1, f0, fi == 0) * NJ + j) * 12;
      let ww = wk * select(fw, 1.0 - fw, fi == 0);
      // rows of the 3x4: m = rows' first three columns, shift = fourth
      m += mat3x3f(vec3f(rigBuf[o], rigBuf[o + 4], rigBuf[o + 8]), vec3f(rigBuf[o + 1], rigBuf[o + 5], rigBuf[o + 9]), vec3f(rigBuf[o + 2], rigBuf[o + 6], rigBuf[o + 10])) * ww;
      s += vec3f(rigBuf[o + 3], rigBuf[o + 7], rigBuf[o + 11]) * ww;
    }
  }
  *m3 = m; *sh = s;
}
fn inv3(m: mat3x3f) -> mat3x3f {
  let a = m[0]; let b = m[1]; let c = m[2];   // columns
  let r0 = cross(b, c); let r1 = cross(c, a); let r2 = cross(a, b);
  let det = dot(a, r0);
  let id = 1.0 / select(det, 1e-6, abs(det) < 1e-9);
  return transpose(mat3x3f(r0 * id, r1 * id, r2 * id));
}
fn propUnpose(q0: vec3f, t: f32, anim: f32, variant: f32) -> vec3f {
  var q = q0;
  let slot = modelSlot(t);
  var K = 0.0; var mode = 0.0;
  // the model's rig only poses the prop that draws the model (the juvenile garibaldi keeps the procedural
  // shape, so it keeps the procedural wave)
  if (useModel(t, variant)) { K = rigBuf[slot * 8 + 1]; mode = rigBuf[slot * 8 + 7]; }
  if (K < 1.0) {
    if (t > 7.5 && t < 8.5) { q.z -= leopardLat(q.x, anim); } else { q.z -= propBend(q.x, t, anim); }
    return q;
  }
  if (mode > 1.5) {
    // skinned: find the bind-space point whose posed image is q (fixed point of q_b = M(q_b)^-1 (q - s))
    let matOff = i32(rigBuf[slot * 8]); let NJ = i32(K); let F = rigBuf[slot * 8 + 2]; let Fi = i32(F);
    let fp = fract(anim / 6.2831853) * F;
    let f0 = i32(floor(fp)) % Fi; let f1 = (f0 + 1) % Fi; let fw = fract(fp);
    var qb = q;
    for (var it = 0; it < 3; it++) {
      var m: mat3x3f; var s: vec3f;
      skinMat(qb, t, slot, matOff, NJ, f0, f1, fw, &m, &s);
      qb = inv3(m) * (q - s);
    }
    return qb;
  }
  let hdr = slot * 8;
  let tab = i32(rigBuf[hdr]); let F = rigBuf[hdr + 2]; let nl = i32(rigBuf[hdr + 3]);
  let x0 = rigBuf[hdr + 4]; let x1 = rigBuf[hdr + 5]; let lo = i32(rigBuf[hdr + 6]);
  let Ki = i32(K); let Fi = i32(F);
  // frame (wrapping) and station (clamped), bilinear
  let fp = fract(anim / 6.2831853) * F;
  let f0 = i32(floor(fp)) % Fi; let f1 = (f0 + 1) % Fi; let fw = fract(fp);
  let sp = clamp((q.x - x0) / max(x1 - x0, 1e-3) * K - 0.5, 0.0, K - 1.0);
  let s0 = i32(floor(sp)); let s1 = min(s0 + 1, Ki - 1); let sw = fract(sp);
  let a = tab + (f0 * Ki + s0) * 2; let b = tab + (f0 * Ki + s1) * 2; let c = tab + (f1 * Ki + s0) * 2; let d = tab + (f1 * Ki + s1) * 2;
  let lat = mix(mix(rigBuf[a], rigBuf[b], sw), mix(rigBuf[c], rigBuf[d], sw), fw);
  let vert = mix(mix(rigBuf[a + 1], rigBuf[b + 1], sw), mix(rigBuf[c + 1], rigBuf[d + 1], sw), fw);
  q.z -= lat; q.y -= vert;
  for (var li = 0; li < nl; li++) {
    let o = lo + li * (12 + Fi);
    let root = vec3f(rigBuf[o], rigBuf[o + 1], rigBuf[o + 2]); let reach = rigBuf[o + 3];
    let tip = vec3f(rigBuf[o + 4], rigBuf[o + 5], rigBuf[o + 6]);
    let ax = vec3f(rigBuf[o + 8], rigBuf[o + 9], rigBuf[o + 10]);
    let ang = mix(rigBuf[o + 12 + f0], rigBuf[o + 12 + f1], fw);
    // how much of the limb this point is: out along it, and near its line (the same for both sides of a
    // mirrored pair: the limb's own side only)
    let dirL = (tip - root) / max(reach, 1e-3);
    let rel = q - root;
    let along = dot(rel, dirL);
    let perp = length(rel - dirL * along);
    let m = smoothstep(0.0, 0.3 * reach, along) * smoothstep(0.7 * reach, 0.25 * reach, perp);
    if (m > 0.001) { q = root + rotAxis(rel, ax, -ang * m); }
  }
  return q;
}
// albedo (rgb) and roughness (w) of the surface point q of prop type t
fn propMat(q0: vec3f, t: f32, anim: f32) -> vec4f {
  var q = q0;
  let ms = modelSlot(t);
  if (t > 7.5 && !(t > 8.5 && t < 9.5)) { q = propUnpose(q, t, anim, gPropVar); }   // markings ride the swimming body
  if (useModel(t, gPropVar)) { return modelCol(q, t, ms); }   // a baked model: its own texture
  if (t > 9.5) {
    if (t > 10.5) { return bassMat(q); }
    return gariMat(q);
  }
  if (t > 8.5) { return stingrayMat(q); }
  if (t < 2.5) {
    // rubber duck: its analytic shape in this release; bill and eyes painted here, the body from duckCol (one vinyl yellow)
    if (duckParts(q).y > 0.5) { return vec4f(0.9, 0.3, 0.02, 0.18); }
    if (length(vec3f(q.x - 0.46, q.y - 0.68, abs(q.z) - 0.24)) < 0.045) { return vec4f(0.01, 0.01, 0.01, 0.1); }
    let dc = textureSampleLevel(duckCol, linSamp, clamp(q / 1.2 * 0.5 + 0.5, vec3f(0.0), vec3f(1.0)), 0.0);
    return vec4f(pow(dc.rgb, vec3f(2.2)), clamp(dc.a, 0.08, 0.9));
  }
  if (t < 3.5) {
    // swim ring: alternating red and white vinyl panels, slightly translucent; darker weld lines
    let ang = atan2(q.z, q.x) / (2.0 * PI) * 8.0;
    // panels change colour every 0.5 of ang, so a seam at every multiple of 0.5 (0.06 here is the old width)
    let seam = smoothstep(0.06, 0.0, abs(fract(ang * 2.0 + 0.5) - 0.5)) + smoothstep(0.012, 0.0, abs(q.y));
    var c = select(vec3f(0.92, 0.91, 0.88), vec3f(0.8, 0.05, 0.05), fract(ang) < 0.5);
    c *= 1.0 - 0.18 * min(seam, 1.0);
    return vec4f(c, 0.12);
  }
  if (t < 4.5) {
    // flamingo floaty: hot-pink vinyl, white eye patch, black-tipped bill
    if (flamingoParts(q).y > 0.5) { return select(vec4f(0.9, 0.85, 0.8, 0.3), vec4f(0.02, 0.02, 0.02, 0.3), q.x > 0.74); }
    if (q.y > 0.98 && q.x > 0.6 && abs(abs(q.z) - 0.06) < 0.025 && abs(q.y - 1.05) < 0.025) { return vec4f(0.02, 0.02, 0.02, 0.15); }
    let seam = smoothstep(0.012, 0.0, abs(q.z)) * step(0.3, q.y) + smoothstep(0.012, 0.0, abs(q.y)) * step(q.y, 0.3);
    return vec4f(vec3f(0.98, 0.2, 0.42) * (1.0 - 0.15 * min(seam, 1.0)), 0.12);
  }
  if (t < 5.5) {
    // kayak: sunrise-yellow polyethylene, faint moulding texture and scuffs underneath
    let scuff = smoothstep(0.6, 0.85, vnoise3(q * vec3f(4.0, 40.0, 40.0))) * smoothstep(-0.05, -0.15, q.y);
    let tex = vnoise3(q * 90.0);
    var c = vec3f(0.93, 0.56, 0.03) * (0.93 + 0.1 * tex);
    c = mix(c, vec3f(0.8, 0.62, 0.38), scuff * 0.5);
    return vec4f(c, 0.3);
  }
  if (t < 6.5) {
    let part = boatParts(q).y;
    if (part > 5.5) { return vec4f(woodCol(q, vec3f(0.3, 0.16, 0.07)), 0.5); }            // keel
    if (part > 4.5) { return vec4f(0.5, 0.33, 0.13, 0.32); }                              // bronze rowlocks
    if (part > 3.5) { return vec4f(woodCol(q, vec3f(0.42, 0.2, 0.08)), 0.22); }            // varnished rubrail
    if (part > 2.5) { return vec4f(woodCol(q, vec3f(0.62, 0.44, 0.24)), 0.35); }           // spruce oars
    if (part > 1.5) { return vec4f(woodCol(q, vec3f(0.42, 0.26, 0.12)), 0.3); }            // teak thwarts
    if (part > 0.5) {                                                                     // varnished mahogany planking
      let plank = smoothstep(0.004, 0.0, abs(fract((boatSheer(q.x) - q.y) / 0.085) - 0.02));
      return vec4f(woodCol(q, vec3f(0.36, 0.15, 0.06)) * (1.0 - 0.35 * plank), 0.25);
    }
    // painted outside: white topsides with faint plank seams, navy boot stripe, red antifouling bottom
    if (q.x < BXT + 0.025) { return vec4f(woodCol(q, vec3f(0.36, 0.15, 0.06)), 0.25); }   // varnished transom
    let seamL = smoothstep(0.003, 0.0, abs(fract((boatSheer(q.x) - q.y) / 0.085) - 0.02));
    if (q.y < -0.31) { return vec4f(0.32, 0.06, 0.04, 0.7); }
    if (q.y < -0.27) { return vec4f(0.03, 0.07, 0.17, 0.3); }
    return vec4f(vec3f(0.86, 0.86, 0.83) * (1.0 - 0.12 * seamL), 0.22);
  }
  if (t > 7.5) {
    // leopard shark model (a generated mesh baked by tools/bake_mesh.py; not in this release): colour and roughness from
    // its 4K texture
    let sc = textureSampleLevel(sharkCol, linSamp, clamp(q / 1.15 * 0.5 + 0.5, vec3f(0.0), vec3f(1.0)), 0.0);
    // (the generated texture is darker and cooler than the real animal's bronzy grey: lifted and warmed)
    return vec4f(min(pow(sc.rgb, vec3f(2.2)) * vec3f(2.5, 2.3, 2.0), vec3f(0.8)), clamp(sc.a, 0.25, 0.9));
  }
  if (q.y > 0.5 && abs(q.x - 0.27) < 0.08) { return vec4f(0.02, 0.02, 0.02, 0.2); }
  if (q.y < 0.2) { return vec4f(0.85, 0.5, 0.3, 0.5); }
  return vec4f(0.78, 0.26, 0.09, 0.45);
}
`;
// Bakes the props flagged in mask.x (bit j = prop j) into their 128^3 slab of the distance atlas.
// Static toys are baked once; animated ones (crab legs, shark tail) every frame.
const propBake = common + propCommon + propShapeLib + /* wgsl */`
@group(0) @binding(0) var<storage, read> props: array<vec4f>;
@group(0) @binding(1) var atlasOut: texture_storage_3d<r32float, write>;
@group(0) @binding(2) var<uniform> mask: vec4u;
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let P = u32(PBR);
  if (id.x >= P || id.y >= P || id.z >= P * MAXP) { return; }
  let j = id.z / P;
  if (((mask.x >> j) & 1u) == 0u) { return; }
  let a = props[j * 4u];
  if (a.w <= 0.0) { return; }
  let t = props[j * 4u + 1u].w;
  let B = propBoundLocal(t);
  let q = ((vec3f(f32(id.x), f32(id.y), f32(id.z % P)) + 0.5) / PBR * 2.0 - 1.0) * B;
  let d = propSDF(q, t, props[j * 4u + 2u].w) / B;
  textureStore(atlasOut, vec3i(id), vec4f(clamp(d, -1.0, 1.0), 0.0, 0.0, 0.0));
}
`;


// ---- runoff film on the rocks. The map's geometry: for every texel the rock surface along the ray from the
// centre, its normal and slope, and the texel one step down the slope (bent a little per texel so the flow
// threads instead of sheeting). Runs when the rocks change.
const rockFilmGeo = common + rockLib + /* wgsl */`
@group(0) @binding(0) var<uniform> R: RU;
@group(0) @binding(1) var<storage, read> rocks: array<vec4f>;
@group(0) @binding(2) var atlas: texture_3d<f32>;
@group(0) @binding(3) var linSamp: sampler;
@group(0) @binding(4) var geoAOut: texture_storage_2d_array<rgba32float, write>;
@group(0) @binding(5) var geoBOut: texture_storage_2d_array<rgba16float, write>;
fn extraDistI(p: vec3f, j: u32) -> f32 { return 1e3; }   // (no props in this module)
fn extraBound(j: u32) -> vec4f { return vec4f(0.0); }
fn surfR(c: vec3f, d: vec3f, i: u32, s: f32) -> f32 {
  var r = 0.0; var dd = rockDistI(c, i);
  for (var k = 0; k < 28; k++) { if (dd >= 0.0 || r > s * 2.0) { break; } r += max(-dd, 0.01); dd = rockDistI(c + d * r, i); }
  var lo = max(r - 0.05, 0.0); var hi = r;
  for (var k = 0; k < 6; k++) { let m = 0.5 * (lo + hi); if (rockDistI(c + d * m, i) < 0.0) { lo = m; } else { hi = m; } }
  return 0.5 * (lo + hi);
}
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= u32(RF_W) || id.y >= u32(RF_H) || id.z >= MAXR || R.misc7.w < -1e9) { return; }   // (R referenced: keeps binding 0 in the layout the bind group lists)
  let i = id.z; let a = rocks[i * 2u];
  if (a.w <= 0.0) { textureStore(geoAOut, vec2i(id.xy), i32(i), vec4f(0.0)); textureStore(geoBOut, vec2i(id.xy), i32(i), vec4f(0.0, 1.0, 0.0, 0.0)); return; }
  let c = a.xyz; let s = a.w;
  let d = rfDir((f32(id.x) + 0.5) / RF_W, (f32(id.y) + 0.5) / RF_H);
  let r = surfR(c, d, i, s);
  let p = c + d * r;
  let e = 0.01; let k = vec2f(1.0, -1.0);
  let n = normalize(k.xyy * rockDistI(p + k.xyy * e, i) + k.yyx * rockDistI(p + k.yyx * e, i) + k.yxy * rockDistI(p + k.yxy * e, i) + k.xxx * rockDistI(p + k.xxx * e, i));
  let dn = vec3f(0.0, -1.0, 0.0);
  var t = dn - n * dot(dn, n);
  let sl = length(t);
  var tgt = f32(id.y * u32(RF_W) + id.x);
  if (sl > 0.05) {
    t /= sl;
    let bend = (hash3i(vec3i(i32(id.x), i32(id.y), i32(i) + 7)) - 0.5) * 1.1;
    let side = normalize(cross(n, t));
    t = normalize(t * cos(bend) + side * sin(bend));
    let step = max(r * 2.0 * PI / RF_W, 0.004);
    let uv2 = rfUV(normalize(p + t * step * 1.5 - c));
    let tx = i32(floor(uv2.x * RF_W)) % i32(RF_W); let ty = clamp(i32(floor(uv2.y * RF_H)), 0, i32(RF_H) - 1);
    if (tx != i32(id.x) || ty != i32(id.y)) { tgt = f32(ty * i32(RF_W) + tx); }
  }
  textureStore(geoAOut, vec2i(id.xy), i32(i), vec4f(p - c, tgt));
  textureStore(geoBOut, vec2i(id.xy), i32(i), vec4f(n, sl));
}
`;
// The film itself, every frame: texels the water covers fill; the film drains downslope (lubrication flow:
// thick film runs, thin film clings; a wetted path carries the next water; each texel's own wettability
// breaks the sheet into threads), drips off undersides, and dries. Gather form: each texel takes what its
// uphill neighbours send it, so no atomics.
const rockFilm = common + /* wgsl */`
@group(0) @binding(0) var<uniform> R: RU;
@group(0) @binding(1) var<storage, read> rocks: array<vec4f>;
@group(0) @binding(2) var renderTex: texture_2d<f32>;
@group(0) @binding(3) var linSamp: sampler;
@group(0) @binding(4) var geoA: texture_2d_array<f32>;
@group(0) @binding(5) var geoB: texture_2d_array<f32>;
@group(0) @binding(6) var filmIn: texture_2d_array<f32>;
@group(0) @binding(7) var filmOut: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(8) var velTex: texture_2d<f32>;   // pack's flow velocity, xy, for run-up against the rock face
fn sendOf(h: f32, sl: f32, m: f32, wet: f32, dt: f32) -> f32 {
  let q = 14.0 * sl * h * h * (1.0 + 2.5 * m) * wet * dt;
  return min(h * 0.6, q);
}
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= u32(RF_W) || id.y >= u32(RF_H) || id.z >= MAXR) { return; }
  let i = i32(id.z); let a = rocks[id.z * 2u];
  let me = vec2i(id.xy);
  if (a.w <= 0.0) { textureStore(filmOut, me, i, vec4f(0.0)); return; }
  let dt = clamp(R.misc7.w, 0.0, 0.05);
  let gA = textureLoad(geoA, me, i, 0); let gB = textureLoad(geoB, me, i, 0);
  let p = a.xyz + gA.xyz; let n = gB.xyz; let sl = gB.w;
  let f = textureLoad(filmIn, me, i, 0);
  var h = f.x; var m = f.y; var dmp = f.z;
  let myIdx = f32(id.y * u32(RF_W) + id.x);
  let wet0 = 0.6 + 0.8 * hash3i(vec3i(me.x, me.y, i + 3));
  let eta = textureSampleLevel(renderTex, linSamp, clamp(p.xz / vec2f(WX, LZ), vec2f(0.0), vec2f(1.0)), 0.0).x;
  if (p.y < eta + 0.015) {
    h = max(h, 1.0);
  } else if (p.y < eta + 1.2) {
    // Run-up: water striking the face climbs to its total head, surface + u^2/(2g), with u the speed into the
    // face. Inside the footprint the cells are dry and still, so read the flow just outside it, along the ray
    // from the rock's centre (0.2 m clears the drag collar and most bulges; 0.5 m serves texels further in).
    // Near-flat tops take no stagnation head. The film sets in over a third of a second rather than at once,
    // so a one-frame velocity spike does not paint a patch, and it thins towards the top of the climb.
    let rl = length(gA.xz);
    let rad = gA.xz / max(rl, 1e-4);
    let nl = length(n.xz);
    let steep = smoothstep(0.15, 0.5, nl);
    let fm = n.xz / max(nl, 1e-4) + rad;
    let fd = fm / max(length(fm), 1e-4);
    var reach = 0.0;
    for (var k = 0; k < 2; k++) {
      let suv = clamp((p.xz + rad * (0.2 + 0.3 * f32(k))) / vec2f(WX, LZ), vec2f(0.0), vec2f(1.0));
      let rS = textureSampleLevel(renderTex, linSamp, suv, 0.0);
      if (rS.y < 0.01) { continue; }
      let un = max(-dot(textureSampleLevel(velTex, linSamp, suv, 0.0).xy, fd), 0.0);
      reach = max(reach, rS.x + min(un * un / (2.0 * G), 0.7) * steep * wet0 - p.y);
    }
    if (reach > 0.0) { h = max(h, min(mix(0.4, 1.0, smoothstep(0.0, 0.15, reach)), h + dt * 3.0)); }
  }
  var loss = 0.0;
  if (gA.w != myIdx) { loss = sendOf(h, sl, m, wet0, dt); }
  var gain = 0.0;
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      if (dx == 0 && dy == 0) { continue; }
      let nx = (me.x + dx + i32(RF_W)) % i32(RF_W); let ny = me.y + dy;
      if (ny < 0 || ny >= i32(RF_H)) { continue; }
      let gj = textureLoad(geoA, vec2i(nx, ny), i, 0);
      if (gj.w != myIdx) { continue; }
      let fj = textureLoad(filmIn, vec2i(nx, ny), i, 0);
      let bj = textureLoad(geoB, vec2i(nx, ny), i, 0);
      gain += sendOf(fj.x, bj.w, fj.y, 0.6 + 0.8 * hash3i(vec3i(nx, ny, i + 3)), dt);
    }
  }
  h = h - loss + gain;
  m = m * exp(-dt / 25.0) + (loss + gain) * 0.8;
  if (n.y < -0.2) { h *= exp(-dt * 1.5); }
  h = h * exp(-dt * 0.04) - dt * 0.012;
  // damp memory: the running film drains in seconds, but the rock's surface stays dark-wet for minutes after
  // the water leaves it (saturated pores), drying with a 200 s time constant
  // (fp16 texture: a per-frame exponential decay is below an ulp and never lands, so the memory steps down by
  // 1/64 with a probability that makes the expected drying time 200 s)
  let tick = hash3i(vec3i(me.x, me.y, i32(R.camPos.w * 60.0) + i * 7)) < dt * 64.0 / 200.0;
  dmp = max(select(dmp, dmp - 1.0 / 64.0, tick), select(0.0, 1.0, p.y < eta + 0.015 || h > 0.05));
  textureStore(filmOut, me, i, vec4f(clamp(h, 0.0, 1.5), clamp(m, 0.0, 1.0), dmp, 0.0));
}
`;
// ---------------------------------------------------------------- init / bake
const sandInit = common + /* wgsl */`
@group(0) @binding(0) var<storage, read_write> sand: array<f32>;
@group(0) @binding(1) var sandTex: texture_storage_2d<r32float, write>;

fn sandHeight(x: f32, z: f32) -> f32 {
  // sandbox (?sandbox): a flat, dry bed of sand well above the water
  ${DBG.sandbox !== undefined ? 'return 0.6 + (fbm2(vec2f(x, z) * 0.7, 3) - 0.5) * 0.01;' : ''}
  let n0 = fbm2(vec2f(x, z) * 0.18, 4);
  let zs = z + (n0 - 0.5) * 2.4;
  // 1.8 m offshore so set waves arrive unbroken, a shelf (slope ~1:10, Iribarren ~2) where they plunge,
  // shoreline near z = 22 m, then a 1:13 beach face for long run-up
  var y = -1.8 + 0.5 * smoothstep(0.0, 12.0, zs) + 1.25 * smoothstep(9.0, 22.0, zs) + 0.85 * smoothstep(20.0, 34.0, zs);
  // berm: the raised, nearly flat dry upper beach above the normal reach of the swash
  y += 0.45 * smoothstep(27.0, 32.0, zs) + 0.12 * smoothstep(32.0, 42.0, zs);
  y += (fbm2(vec2f(x, z) * 0.7 + vec2f(3.0, 1.0), 4) - 0.5) * 0.08;
  // (wave ripples are no longer baked in here: they live in the ripple field, sea floor phase 2)
  let dry = smoothstep(0.05, 0.25, y);
  y += (vnoise2(vec2f(x * 3.0 + z * 0.5, z * 9.0)) - 0.5) * 0.008 * dry;
  return y;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= NX || id.y >= NZ) { return; }
  let y = sandHeight((f32(id.x) + 0.5) * DX, (f32(id.y) + 0.5) * DX);
  sand[id.y * NX + id.x] = y;
  textureStore(sandTex, vec2i(id.xy), vec4f(y, 0.0, 0.0, 0.0));
}
`;

const rockBake = common + /* wgsl */`
@group(0) @binding(0) var atlasOut: texture_storage_3d<r32float, write>;

fn rockShape(p: vec3f, sh: u32) -> f32 {
  let seed = f32(sh) * 13.7 + 1.0;
  var rad = vec3f(0.85, 0.55, 0.72);
  if (sh == 1u) { rad = vec3f(0.80, 0.64, 0.80); }
  if (sh == 2u) { rad = vec3f(0.88, 0.46, 0.62); }
  if (sh == 3u) { rad = vec3f(0.74, 0.68, 0.70); }
  rad *= 0.92;
  let k0 = length(p / rad);
  let k1 = length(p / (rad * rad));
  var d = k0 * (k0 - 1.0) / k1;
  for (var i = 0; i < 8; i++) {
    let h1 = hash3i(vec3i(i, i32(sh), 3));
    let h2 = hash3i(vec3i(i, i32(sh), 5));
    let h3 = hash3i(vec3i(i, i32(sh), 9));
    let h4 = hash3i(vec3i(i, i32(sh), 11));
    let n = normalize(vec3f(h1 - 0.5, (h2 - 0.5) * 0.9 + 0.2, h3 - 0.5));
    let o = mix(0.55, 0.82, h4);
    d = smax(d, dot(p, n) - o * length(rad * n), 0.14);
  }
  d += (fbm3(p * 2.4 + seed, 4) - 0.5) * 0.20;
  d += (fbm3(p * 7.0 + seed * 2.0, 3) - 0.5) * 0.05;
  return d;
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let R = u32(RR);
  if (id.x >= R || id.y >= R || id.z >= R * u32(RK)) { return; }
  let sh = id.z / R;
  let lz = id.z % R;
  let q = (vec3f(f32(id.x), f32(id.y), f32(lz)) + 0.5) / RR * 2.0 - 1.0;
  let d = rockShape(q * RBOX, sh) / RBOX;
  textureStore(atlasOut, vec3i(id), vec4f(clamp(d, -1.0, 1.0), 0.0, 0.0, 0.0));
}
`;

const rockResolve = common + /* wgsl */`
@group(0) @binding(0) var<storage, read> rockIn: array<vec4f>;
@group(0) @binding(1) var<storage, read> sand: array<f32>;
@group(0) @binding(2) var<storage, read_write> rockOut: array<vec4f>;

fn sandAt(xz: vec2f) -> f32 {
  let fp = clamp(xz / DX - 0.5, vec2f(0.0), vec2f(f32(NX) - 1.001, f32(NZ) - 1.001));
  let i = vec2u(floor(fp));
  let t = fp - floor(fp);
  let a = sand[i.y * NX + i.x]; let b = sand[i.y * NX + i.x + 1u];
  let c = sand[(i.y + 1u) * NX + i.x]; let d = sand[(i.y + 1u) * NX + i.x + 1u];
  return mix(mix(a, b, t.x), mix(c, d, t.x), t.y);
}

@compute @workgroup_size(16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= MAXR) { return; }
  let a = rockIn[i * 2u];
  let b = rockIn[i * 2u + 1u];
  let y = sandAt(vec2f(a.x, a.z)) + a.y * a.w;
  rockOut[i * 2u] = vec4f(a.x, y, a.z, a.w);
  rockOut[i * 2u + 1u] = b;
}
`;

// Bathymetry = max(sand, rock tops). Water displaced by a rock is removed.
const bed = common + /* wgsl */`
@group(0) @binding(0) var<storage, read> sand: array<f32>;
@group(0) @binding(1) var<storage, read> rocks: array<vec4f>;
@group(0) @binding(2) var atlas: texture_3d<f32>;
@group(0) @binding(3) var linSamp: sampler;
@group(0) @binding(4) var<storage, read_write> b: array<f32>;
@group(0) @binding(5) var<storage, read_write> h: array<f32>;
@group(0) @binding(6) var<storage, read_write> rockTop: array<f32>;
@group(0) @binding(7) var<storage, read_write> rockNear: array<f32>;
// props don't shape the sea bed
fn extraDistI(p: vec3f, j: u32) -> f32 { return 1e3; }
fn extraBound(j: u32) -> vec4f { return vec4f(0.0); }
${rockLib}
fn rockTopAt(x: f32, z: f32) -> f32 {
  var top = -1e3;
  for (var i = 0u; i < MAXR; i++) {
    let a = rocks[i * 2u];
    let s = a.w;
    if (s <= 0.0) { continue; }
    let dxz = vec2f(x, z) - a.xz;
    if (dot(dxz, dxz) > s * s * 1.96) { continue; }
    var y = a.y + s * 1.1;
    let stp = 2.2 * s / 48.0;
    var found = false;
    for (var k = 0; k < 48; k++) {
      if (rockDistI(vec3f(x, y, z), i) < 0.0) { found = true; break; }
      y -= stp;
    }
    if (found) {
      var lo = y; var hi = y + stp;
      for (var k = 0; k < 6; k++) {
        let m = 0.5 * (lo + hi);
        if (rockDistI(vec3f(x, m, z), i) < 0.0) { lo = m; } else { hi = m; }
      }
      top = max(top, lo);
    }
  }
  return top;
}
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= NX || id.y >= NZ) { return; }
  let idx = id.y * NX + id.x;
  let x = (f32(id.x) + 0.5) * DX;
  let z = (f32(id.y) + 0.5) * DX;
  let bo = b[idx];
  let rt = rockTopAt(x, z);
  // closeness to the nearest rock across its widest part: drives the turbulent drag band around rocks
  var dn = 1e3;
  for (var i = 0u; i < MAXR; i++) {
    let a = rocks[i * 2u];
    if (a.w <= 0.0) { continue; }
    if (length(vec2f(x, z) - a.xz) > a.w * 1.6 + 0.65) { continue; }
    dn = min(dn, rockDistI(vec3f(x, a.y, z), i));
  }
  rockNear[idx] = 1.0 - smoothstep(0.0, 0.6, dn);
  rockTop[idx] = rt;
  let bn = max(sand[idx], rt);
  if (bn > bo) { h[idx] = max(0.0, h[idx] + bo - bn); }
  b[idx] = bn;
}
`;

// ---------------------------------------------------------------- dynamic sand
// Finger-drawn groove with a small berm on each side (roughly mass conserving). The groove floor is set
// relative to the undisturbed sand beside the stroke, so going over the same line doesn't keep digging.
const carve = common + /* wgsl */`
@group(0) @binding(0) var<uniform> S: Sim;
@group(0) @binding(1) var<storage, read_write> sand: array<f32>;
@group(0) @binding(2) var sandTex: texture_2d<f32>;
@group(0) @binding(3) var linSamp: sampler;
@group(0) @binding(4) var<storage, read_write> stamp: array<u32>;
fn Sd(xz: vec2f) -> f32 { return textureSampleLevel(sandTex, linSamp, xz / vec2f(WX, LZ), 0.0).r; }
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= NX || id.y >= NZ || S.carveB.z < 0.5) { return; }
  // each cell is dug at most once per stroke, so overlapping segments of one stroke don't stack,
  // while every new stroke over the same spot digs another layer (like building up shading)
  let strokeId = u32(S.carveC.x);
  let sidx = id.y * NX + id.x;
  if (stamp[sidx] == strokeId) { return; }
  let p = (vec2f(id.xy) + 0.5) * DX;
  let a = S.carveA.xy; let bq = S.carveA.zw;
  let ab = bq - a;
  let len2 = dot(ab, ab);
  let tRaw = dot(p - a, ab) / max(len2, 1e-8);
  let t = clamp(tRaw, 0.0, 1.0);
  let c = a + ab * t;
  let d = length(p - c);
  let r = S.carveB.x;
  let depth = S.carveB.y;
  if (d > r * 2.2) { return; }
  let perp = select(vec2f(0.0, 1.0), normalize(vec2f(-ab.y, ab.x)), len2 > 1e-8);
  var base = 0.5 * (Sd(c + perp * r * 2.6) + Sd(c - perp * r * 2.6));
  if (len2 <= 1e-8) {   // a tap: reference level from all around, so the hole is round
    base = 0.25 * (Sd(c + vec2f(r * 2.6, 0.0)) + Sd(c - vec2f(r * 2.6, 0.0)) + Sd(c + vec2f(0.0, r * 2.6)) + Sd(c - vec2f(0.0, r * 2.6)));
  }
  let idx = id.y * NX + id.x;
  let maxDepth = S.carveC.y;
  if (d < r) {
    // remove one layer, never below the max-depth floor (relative to undisturbed sand beside the stroke)
    let prof = sqrt(max(1.0 - (d / r) * (d / r), 0.0));
    let floorY = base - maxDepth * prof;
    let cur = sand[idx];
    sand[idx] = max(cur - depth * prof, min(cur, floorY));
    stamp[sidx] = strokeId;
  } else if (len2 <= 1e-8) {
    // a tap or held dig throws its spoil into a round rim. 0.27 returns the volume of the pit's profile.
    // Rim cells are not stamped: a drag that starts here shares this stroke id and must still dig through them.
    // The tight level check keeps the rim out of a trench that ends at this point.
    if (sand[idx] > base - 0.5 * depth) {
      let u = (d - r) / (r * 1.2);
      let bump = sin(PI * clamp(u, 0.0, 1.0));
      let cap = base + min(maxDepth * 0.5, 0.15) * bump;
      sand[idx] = max(sand[idx], min(sand[idx] + depth * 0.27 * bump, cap));
    }
  } else if (len2 > 1e-8 && tRaw > 0.0 && tRaw < 1.0 && sand[idx] > base - 0.25 * maxDepth) {
    // spoil heaps grow a little each pass, only along the sides of the stroke (never around segment
    // ends, which would refill the previous segment's trench and leave dots), never on dug sand
    let u = (d - r) / (r * 1.2);
    let bump = sin(PI * clamp(u, 0.0, 1.0));
    let cap = base + min(maxDepth * 0.5, 0.15) * bump;
    sand[idx] = max(sand[idx], min(sand[idx] + depth * 0.45 * bump, cap));
    stamp[sidx] = strokeId;
  }
}
`;
// Exner sediment transport: dS/dt = -div(q). Bedload q = K (|u| - u_c)^3 in the flow direction,
// plus downslope diffusion that grows with flow, plus angle-of-repose slumping on dry and wet sand.
// Fluxes are computed per face antisymmetrically, so sand is exactly conserved.
const erode = common + /* wgsl */`
@group(0) @binding(0) var<uniform> S: Sim;
@group(0) @binding(1) var<storage, read> h: array<f32>;
@group(0) @binding(2) var<storage, read> velC: array<vec2f>;
@group(0) @binding(3) var<storage, read> sand: array<f32>;
@group(0) @binding(4) var<storage, read_write> sandOut: array<f32>;
@group(0) @binding(5) var<storage, read> wet: array<f32>;
const UC: f32 = 0.25;     // critical velocity for fine sand (m/s)
const KQ: f32 = 0.0013;   // bedload coefficient
// Granular surface layer, after the real-time height-field sand models (e.g. Su et al., SIGGRAPH Asia
// 2023; Desertscapes): any slope steeper than the angle of repose avalanches downhill. The angle depends
// on moisture, the way real beach sand behaves:
//   dry, loose sand (upper berm, freshly poured): ~33 deg (tan 0.65) - pours into soft cones
//   damp sand (capillary bridges between grains):  ~56 deg (tan 1.5)  - holds trench walls, sculptable
//   submerged sand (no capillary cohesion):         ~35 deg (tan 0.7)
const REPOSE_DRY: f32 = 0.65;
const REPOSE_DAMP: f32 = 1.5;
const REPOSE_WET: f32 = 0.7;
// time step of this dispatch and the per-step values of the per-second rates, all set at the top of main
var<private> erDt: f32;
var<private> erRateDry: f32;
var<private> erRateDamp: f32;
var<private> erCapF: f32;
// sand height moved from cell a to cell b during this step (m); dir = unit axis vector a -> b
fn transfer(ka: u32, kb: u32, dir: vec2f) -> f32 {
  let sa = sand[ka]; let sb = sand[kb];
  var T = 0.0;
  let hf = min(h[ka], h[kb]);
  if (hf > 0.002) {
    let u = dot(0.5 * (velC[ka] + velC[kb]), dir);
    let ex = max(abs(u) - UC, 0.0);
    var q = KQ * ex * ex * ex * sign(u);
    q -= (0.00005 + 0.0005 * min(abs(u), 2.0)) * (sb - sa) / DX;
    T = q * erDt / DX * S.carveB.w;
  }
  T += slump(ka, kb, DX);
  // never move more than a fraction of the height difference in one step (stability)
  let lim = erCapF * abs(sa - sb) + 0.12 * erDt;
  return clamp(T, -lim, lim);
}
// slumping toward the angle of repose; applied to all 8 neighbours (diagonals at sqrt 2 spacing)
// so pits and trench walls collapse into round shapes rather than grid-aligned crosses
fn slump(ka: u32, kb: u32, dist: f32) -> f32 {
  let sa = sand[ka]; let sb = sand[kb];
  // (the film stage of the moisture channel only: the slow damp memory leaves the avalanche as it was)
  let damp = smoothstep(0.08, 0.35, max(min(wet[ka], wet[kb]) - WET_D, 0.0) / (1.0 - WET_D));
  var rep = mix(REPOSE_DRY, REPOSE_DAMP, damp);
  if (max(h[ka], h[kb]) > 0.01) { rep = REPOSE_WET; }
  // loose dry grains flow faster than damp clods
  let rate = mix(erRateDry, erRateDamp, damp);
  return rate * (max(sa - sb - rep * dist, 0.0) - max(sb - sa - rep * dist, 0.0));
}
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= NX || id.y >= NZ) { return; }
  let i = id.x; let j = id.y;
  let k = j * NX + i;
  // rates per second, applied with an exact exponential: at 1/60 s they give today's 0.16 (dry), 0.11 (damp)
  // and 0.24 (flux cap). A chunk over 16 substeps runs this kernel twice (main.js), so it takes half the time
  // in each pass. The dry rate stays at or below 0.16 because the 8-neighbour stencil needs 12 * rate < 2.
  erDt = S.frameDt * select(1.0, 0.5, S.frameDt > 16.5 * S.dt);
  erRateDry = min(1.0 - exp(-10.4612 * erDt), 0.16);
  erRateDamp = 1.0 - exp(-6.9920 * erDt);
  erCapF = min(1.0 - exp(-16.4662 * erDt), 0.24);
  var dS = 0.0;
  if (i + 1u < NX) { dS -= transfer(k, k + 1u, vec2f(1.0, 0.0)); }
  if (i > 0u) { dS -= transfer(k, k - 1u, vec2f(-1.0, 0.0)); }
  if (j + 1u < NZ) { dS -= transfer(k, k + NX, vec2f(0.0, 1.0)); }
  if (j > 0u) { dS -= transfer(k, k - NX, vec2f(0.0, -1.0)); }
  let dg = DX * 1.41421;
  if (i + 1u < NX && j + 1u < NZ) { dS -= slump(k, k + NX + 1u, dg); }
  if (i > 0u && j + 1u < NZ) { dS -= slump(k, k + NX - 1u, dg); }
  if (i + 1u < NX && j > 0u) { dS -= slump(k, k - NX + 1u, dg); }
  if (i > 0u && j > 0u) { dS -= slump(k, k - NX - 1u, dg); }
  sandOut[k] = max(sand[k] + dS, YB + 0.1);
}
`;
const sandApply = common + /* wgsl */`
@group(0) @binding(0) var<storage, read> sand: array<f32>;
@group(0) @binding(1) var<storage, read> rockTop: array<f32>;
@group(0) @binding(2) var<storage, read_write> b: array<f32>;
@group(0) @binding(3) var sandTex: texture_storage_2d<r32float, write>;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= NX || id.y >= NZ) { return; }
  let k = id.y * NX + id.x;
  let s = sand[k];
  b[k] = max(s, rockTop[k]);
  textureStore(sandTex, vec2i(id.xy), vec4f(s, 0.0, 0.0, 0.0));
}
`;

// Kelp fronds resting on the sand press a shallow groove under each stipe link that touches it. Each
// cell remembers its height when first pressed and never goes more than 12 mm below it, so lying still,
// tangling or sliding back over a groove can't dig a pit. The memory resets once the water or a dig
// has changed the sand there by more than 3 cm.
const ropeImprint = common + /* wgsl */`
@group(0) @binding(0) var<storage, read> ropeBuf: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> sand: array<f32>;
@group(0) @binding(2) var<storage, read_write> pressRef: array<f32>;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= NX || id.y >= NZ) { return; }
  let p = (vec2f(id.xy) + 0.5) * DX;
  let k = id.y * NX + id.x;
  var s = sand[k];
  var r0 = pressRef[k];
  if (abs(r0 - s) > 0.03) { r0 = s; }
  var pressed = false;
  for (var j = 0u; j < NROPE; j++) {
    let bnd = ropeBuf[j * RSTRIDE];
    if (bnd.w <= 0.0 || length(p - bnd.xz) > bnd.w) { continue; }
    let base = j * RSTRIDE + 1u;
    for (var i = 0u; i < ROPEN - 1u; i++) {
      let na = ropeBuf[base + i]; let nb = ropeBuf[base + i + 1u];
      if (na.w < 0.5 || nb.w < 0.5) { continue; }
      let ab = nb.xz - na.xz;
      let t = clamp(dot(p - na.xz, ab) / max(dot(ab, ab), 1e-8), 0.0, 1.0);
      let d = length(p - na.xz - ab * t);
      let wid = 0.04;
      if (d >= wid) { continue; }
      let prof = 1.0 - (d / wid) * (d / wid);
      s = min(s, r0 - 0.012 * prof);
      pressed = true;
    }
  }
  if (pressed) { sand[k] = s; pressRef[k] = r0; }
}
`;

// ---- giant-kelp forest, per frame. kelpSim moves every frond, a chain anchored at its holdfast: carried
// by the water (the simulation's wave surge plus a slow alongshore current), lifted by its gas bladders,
// kept at its length by follow-the-leader constraints (Muller et al. 2012, with the DFTL velocity
// correction), floating at the surface once it reaches it and staying off the bottom. kelpBuild
// then poses every blade on its frond. Both list what they place in the voxel grid for the tracer.
const kelpSimLib = /* wgsl */`
@group(0) @binding(0) var<uniform> R: RU;
@group(0) @binding(1) var sandTex: texture_2d<f32>;
@group(0) @binding(2) var renderTex: texture_2d<f32>;
@group(0) @binding(3) var velTex: texture_2d<f32>;
@group(0) @binding(4) var linSamp: sampler;
@group(0) @binding(5) var<storage, read_write> kd: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> kg: array<atomic<u32>>;
fn kUV(xz: vec2f) -> vec2f { return clamp(xz / vec2f(WX, LZ), vec2f(0.0), vec2f(1.0)); }
fn kSd(xz: vec2f) -> f32 { return textureSampleLevel(sandTex, linSamp, kUV(xz), 0.0).r; }
// (clean room: still, flat water with an even swell surge of known strength, 10 s period, so motion
// can be judged with nothing but the asset changing)
fn kEta(xz: vec2f) -> f32 {
  if (R.misc9.x > 0.5) { return R.misc3.z; }
  return textureSampleLevel(renderTex, linSamp, kUV(xz), 0.0).x;
}
fn kVel(xz: vec2f) -> vec2f {
  if (R.misc9.x > 0.5) { return vec2f(0.0, R.misc9.w * sin(R.camPos.w * 0.6283)); }
  return textureSampleLevel(velTex, linSamp, kUV(xz), 0.0).xy;
}
// the bed under a loose piece: the sand, or a rock top where water stands on one
fn kBed(xz: vec2f) -> f32 {
  let sd = kSd(xz);
  if (R.misc9.x > 0.5) { return sd; }
  let e = textureSampleLevel(renderTex, linSamp, kUV(xz), 0.0);
  return select(sd, max(sd, e.x - e.y), e.y > 0.01);
}
fn kSolo(f: u32) -> bool { return R.misc9.x < 0.5 || (f32(f) >= R.misc9.y && f32(f) < R.misc9.z); }
// the slow current the canopy streams in (along the coast, drifting in strength). Only the kelp and the
// loose blades feel it (the solver, foam and marine snow do not carry it), so it is kept faint: 3 to 6 cm/s
fn kCurrent() -> vec2f { let t = R.camPos.w; return vec2f(0.045 + 0.015 * sin(t * 0.021), 0.0075 * sin(t * 0.017 + 1.3)); }
// list piece 'id' in every voxel its oriented box (centre c, unit axes, half extents he) comes within KG_M of
fn kgInsert(c: vec3f, a0: vec3f, a1: vec3f, a2: vec3f, he: vec3f, id: u32) {
  let ext = abs(a0) * he.x + abs(a1) * he.y + abs(a2) * he.z + KG_M;
  let l = max(vec3i(floor((c - ext - KG_O) / KG_VS)), vec3i(0));
  let h = min(vec3i(floor((c + ext - KG_O) / KG_VS)), vec3i(i32(KGX) - 1, i32(KGY) - 1, i32(KGZ) - 1));
  for (var z = l.z; z <= h.z; z++) {
    for (var y = l.y; y <= h.y; y++) {
      for (var x = l.x; x <= h.x; x++) {
        // skip voxels the box doesn't come near (0.1732 = voxel half-diagonal)
        let vc = KG_O + (vec3f(f32(x), f32(y), f32(z)) + 0.5) * KG_VS - c;
        let e = max(abs(vec3f(dot(vc, a0), dot(vc, a1), dot(vc, a2))) - he, vec3f(0.0));
        if (length(e) > KG_M + 0.1733) { continue; }
        let v = (u32(z) * KGY + u32(y)) * KGX + u32(x);
        let k = atomicAdd(&kg[v], 1u);
        if (k < KG_CAP) { atomicStore(&kg[KG_E0 + v * KG_CAP + k], id); }
        atomicMax(&kg[KG_NV + ((u32(z) / 4u) * KBY + u32(y) / 4u) * KBX + u32(x) / 4u], 1u);
      }
    }
  }
}
// the far level of detail's medium: add one-sided area 'area' (m^2) of blade or stipe, of age 'age', to the
// voxel holding p (kelpDens turns the sums into a density and a mean age per voxel)
fn kgArea(p: vec3f, area: f32, age: f32) {
  let g = vec3i(floor((p - KG_O) / KM_VS));
  if (any(g < vec3i(0)) || g.x >= i32(KMX) || g.y >= i32(KMY) || g.z >= i32(KMZ)) { return; }
  let v = (u32(g.z) * KMY + u32(g.y)) * KMX + u32(g.x);
  atomicAdd(&kg[KG_DN + v], u32(area * 1e5 + 0.5));
  atomicAdd(&kg[KG_AG + v], u32(area * age * 1e5 + 0.5));
}
// a piece of stipe: counted like a blade, and on its own too, so the medium knows the share of its area that
// is stipe (bare lower forest) rather than blade
fn kgStipe(p: vec3f, area: f32) {
  kgArea(p, area, 0.25);
  let g = vec3i(floor((p - KG_O) / KM_VS));
  if (any(g < vec3i(0)) || g.x >= i32(KMX) || g.y >= i32(KMY) || g.z >= i32(KMZ)) { return; }
  atomicAdd(&kg[KG_ST + (u32(g.z) * KMY + u32(g.y)) * KMX + u32(g.x)], u32(area * 1e5 + 0.5));
}
`;
// Frond physics after the kelp biomechanics literature: a frond is a tether held up by its gas bladders
// (no bending stiffness to speak of), moved by the Morison forces of the water around it: the water's
// own acceleration with added mass (Ca = 3, Utter & Denny 1996; tissue is about neutrally buoyant, so a
// frond takes up the surge's acceleration whole) and quadratic drag, split across and along the frond
// and integrated implicitly so it never overshoots. Lengths are then made exact with a Newton step of
// all the links at once (a tridiagonal solve per frond, after Deul et al. 2018): tension runs both ways,
// so the floating canopy pulls its stipe taut (follow-the-leader only pushes from the root out).
const kelpSim = common + kelpSimLib + /* wgsl */`
@group(0) @binding(7) var<storage, read> bodies: array<vec4f>;   // swimming animals (life.writeBodies): (pos, r) (axis, half length) (velocity, 0)
const KSUB: i32 = 8;
const KN: f32 = 8.0;      // drag across the frond: 1/2 rho Cd A / m_eff (1/m)
const KT: f32 = 0.6;      // ... and along it
const KLIN: f32 = 0.6;    // light linear damping (1/s), as kelp models use for stability
const KLIFT: f32 = 2.5;   // net bladder lift (m/s^2): leans ~45 deg in a 0.55 m/s surge
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let f = id.x;
  if (f >= KNF) { return; }
  let fr0 = kd[KFR_OFF + f * 3u]; let fr1 = kd[KFR_OFF + f * 3u + 1u]; let fr2 = kd[KFR_OFF + f * 3u + 2u];
  let n = min(u32(fr0.w), KMAXN);
  if (n < 2u) { return; }
  let nb = KND_OFF + f * KMAXN * KNS;
  // plants beyond the density setting are not in the forest (and start over if they come back)
  if (fr1.w >= R.misc7.y || !kSolo(f)) { kd[nb] = vec4f(kd[nb].xyz, 0.0); return; }
  let seg = fr0.z;
  // a leaf of this frond in the hand: its two nearest nodes are pulled toward the grip once the leaf is taut
  let gr0 = kd[KGR_OFF]; let gr1 = kd[KGR_OFF + 1u];
  let grabbed = gr0.w > 0.5 && gr1.x == f32(f);
  let base = vec3f(fr0.x, kSd(fr0.xy) + 0.012, fr0.y);
  let cur = kCurrent();
  var P: array<vec3f, KMAXN>; var Q: array<vec3f, KMAXN>; var U: array<vec2f, KMAXN>; var X: array<vec3f, KMAXN>;
  var N: array<vec3f, KMAXN>; var CP: array<f32, KMAXN>; var DP: array<f32, KMAXN>;
  // EP: surface height above the node last frame. WS: smoothed surface rate of rise, the water's vertical
  // speed at this node, and that speed's change per substep
  var EP: array<f32, KMAXN>; var WS: array<vec3f, KMAXN>;
  if (kd[nb].w < 0.5) {
    // first frame: straight up from the holdfast, then along the surface down-current
    var c = base;
    let hd = normalize(cur);
    for (var i = 0u; i < n; i++) {
      P[i] = c; Q[i] = vec3f(0.0); U[i] = kVel(c.xz) + cur;
      let surf = kEta(c.xz) - 0.012;
      EP[i] = surf + 0.012;
      if (c.y + seg <= surf) { c.y += seg; } else { c = vec3f(c.x + hd.x * seg, surf, c.z + hd.y * seg); }
    }
  } else {
    for (var i = 0u; i < n; i++) {
      P[i] = kd[nb + i * KNS].xyz; Q[i] = kd[nb + i * KNS + 1u].xyz;
      let rec = kd[nb + i * KNS + 2u];
      U[i] = rec.xy; EP[i] = rec.z; WS[i].x = rec.w;
    }
  }
  let h = min(R.misc7.w, 0.05) / f32(KSUB);
  // no two fronds float or drag alike, and they leave the holdfast splayed outward (a plant is a loose
  // vase of fronds, not one bundle)
  let lm = 0.7 + 0.6 * fract(fr2.w * 7.31);
  let dm = 0.75 + 0.5 * fract(fr2.w * 3.17);
  var splay = fr0.xy - fr2.xy;
  splay = select(vec2f(cos(fr2.w * 6.28), sin(fr2.w * 6.28)), splay / max(length(splay), 1e-5), dot(splay, splay) > 1e-8);
  if (h > 0.0) {
    // The water's vertical speed: in long waves it grows linearly from zero on the bed to the surface's own
    // rate of rise at the top. The surface only changes once a frame, so the rate is taken here and not per
    // substep, from the height kept per node, smoothed over 0.2 s so frame-to-frame ripple does not shake
    // the frond, and bounded (a roller or a fast-moving node can jump the height under it). Its change is
    // taken up whole, shared over the substeps, as the surge's acceleration is below.
    let kWs = 1.0 - exp(-R.misc7.w / 0.2);
    for (var i = 1u; i < n; i++) {
      let eN = kEta(P[i].xz);
      let bedN = kSd(P[i].xz);
      let ws = WS[i].x + (clamp((eN - EP[i]) / R.misc7.w, -0.6, 0.6) - WS[i].x) * kWs;
      let fy = clamp((P[i].y - bedN) / max(eN - bedN, 0.05), 0.0, 1.0);
      WS[i] = vec3f(ws, ws * fy, (ws - WS[i].x) * fy / f32(KSUB));
      EP[i] = eN;
    }
    for (var ss = 0; ss < KSUB; ss++) {
      for (var i = 1u; i < n; i++) {
        let p = P[i];
        X[i] = p;
        var v = Q[i];
        let surf = kEta(p.xz);
        let sub = smoothstep(surf + 0.02, surf - 0.02, p.y);   // submerged fraction
        let uw2 = kVel(p.xz) + cur;
        var uw = vec3f(uw2.x, WS[i].y, uw2.y);
        // the water's acceleration, taken up whole (pressure gradient + added mass)
        v += vec3f(uw2.x - U[i].x, WS[i].z, uw2.y - U[i].y) * sub;
        U[i] = uw2;
        // a swimming body passing through: the frond is pushed out of the body and dragged along in its wake
        var push = vec3f(0.0);
        for (var b = 0u; b < 16u; b++) {
          let b0 = bodies[b * 3u];
          if (b0.w <= 0.0) { continue; }
          let b1 = bodies[b * 3u + 1u];
          let dq = p - b0.xyz;
          let s = clamp(dot(dq, b1.xyz), -b1.w, b1.w);
          let dv = dq - b1.xyz * s;
          let dl = max(length(dv), 1e-4);
          let reach = b0.w + 0.3;
          if (dl < reach) {
            let w = 1.0 - dl / reach;
            uw += bodies[b * 3u + 2u].xyz * w * w * 0.9;
            if (dl < b0.w) { push += dv / dl * (b0.w - dl); }
          }
        }
        // bladder lift in the water, weight out of it
        v.y += (sub * KLIFT * lm * select(1.0, 0.4, i == 1u) - (1.0 - sub) * 4.0) * h;
        // heave damping in the film band only: lift against weight is a ~2.5 Hz spring here, and the
        // quadratic drag is too weak at low speed to settle it (a floating body sheds this motion as waves)
        v.y = WS[i].y + (v.y - WS[i].y) * exp(-h * 10.0 * sub * (1.0 - sub) * 4.0);
        let sf = 0.9 * max(1.0 - f32(i) / 8.0, 0.0);
        v += vec3f(splay.x, 0.0, splay.y) * sf * h;
        // implicit quadratic drag on the flow past the frond, across and along it
        let t = normalize(p - P[i - 1u] + vec3f(0.0, 1e-6, 0.0));
        let ur = v - uw;
        let ut = t * dot(ur, t);
        let un = ur - ut;
        v = uw + (un / (1.0 + h * KN * dm * sub * length(un)) + ut / (1.0 + h * KT * sub * length(ut))) * exp(-KLIN * h);
        if (grabbed) {
          let wg = 1.0 - abs(f32(i) - gr1.y);
          if (wg > 0.0) {
            let toG = gr0.xyz - p;
            let dG = length(toG);
            if (dG > gr1.z) { v += toG / dG * min(400.0 * (dG - gr1.z), 60.0) * wg * h; }
          }
        }
        var dp = v * h;
        let dpl = length(dp);
        if (dpl > 0.3 * seg) { dp *= 0.3 * seg / dpl; }
        P[i] = p + dp + push;
      }
      P[0] = base;
      // exact link lengths: Newton steps of all constraints C_i = |p_i+1 - p_i| - seg together,
      // (J W J^T) dl = -C, tridiagonal (holdfast fixed: w_0 = 0)
      for (var it = 0; it < 2; it++) {
        let m = n - 1u;
        for (var i = 0u; i < m; i++) {
          let d = P[i + 1u] - P[i];
          let l = max(length(d), 1e-6);
          N[i] = d / l;
          DP[i] = -(l - seg);
        }
        // forward sweep (Thomas): diagonal w_i + w_i+1 (row 0: the holdfast doesn't move, so 1),
        // off-diagonal -w_i+1 (n_i . n_i+1)
        var diag = 1.0;
        CP[0] = select(-dot(N[0], N[1u]), 0.0, m < 2u) / diag;
        DP[0] = DP[0] / diag;
        for (var i = 1u; i < m; i++) {
          let off = -dot(N[i - 1u], N[i]);   // A(i, i-1)
          diag = 2.0 - off * CP[i - 1u];
          CP[i] = select(-dot(N[i], N[min(i + 1u, m - 1u)]), 0.0, i + 1u >= m) / diag;
          DP[i] = (DP[i] - off * DP[i - 1u]) / diag;
        }
        for (var i = m - 1u; i > 0u; i--) { DP[i - 1u] -= CP[i - 1u] * DP[i]; }
        // dp_j = w_j (n_j-1 dl_j-1 - n_j dl_j)
        for (var j = 1u; j < n; j++) {
          var dpj = N[j - 1u] * DP[j - 1u];
          if (j < m) { dpj -= N[j] * DP[j]; }
          P[j] += dpj;
        }
      }
      // floats ride at the surface, where lift balances weight a few mm under it, and may stand up to 8 mm
      // proud of it as it drops away (a frond that reaches it lies along it); off the bottom
      for (var i = 1u; i < n; i++) {
        var c = P[i];
        c.y = min(c.y, kEta(c.xz) + 0.008);
        c.y = max(c.y, kSd(c.xz) + 0.01);
        c.x = clamp(c.x, 0.3, WX - 0.3); c.z = clamp(c.z, 0.3, 11.7);
        P[i] = c;
        // velocity from where the node actually went (position-based dynamics)
        Q[i] = (c - X[i]) / h;
      }
    }
  }
  for (var i = 0u; i < n; i++) {
    kd[nb + i * KNS] = vec4f(P[i], 1.0);
    kd[nb + i * KNS + 1u] = vec4f(Q[i], 0.0);
    kd[nb + i * KNS + 2u] = vec4f(U[i], EP[i], WS[i].x);
  }
  for (var i = 0u; i + 1u < n; i++) {
    let a = P[i]; let b = P[i + 1u];
    let ax = normalize(b - a + vec3f(0.0, 1e-6, 0.0));
    var a1 = cross(ax, vec3f(0.0, 1.0, 0.0));
    if (dot(a1, a1) < 1e-4) { a1 = vec3f(1.0, 0.0, 0.0); }
    a1 = normalize(a1);
    let r = fr1.z + 0.002;
    kgInsert((a + b) * 0.5, ax, a1, cross(ax, a1), vec3f(length(b - a) * 0.5 + r, r, r), f * KMAXN + i);
    kgStipe((a + b) * 0.5, 2.0 * r * length(b - a));   // (a stipe seen from the side: 2 r L)
  }
  if (fr2.z > 0.0) {
    kgInsert(vec3f(fr2.x, base.y, fr2.y), vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0),
             vec3f(fr2.z, fr2.z * 0.6, fr2.z) + 0.01, (2u << 30u) | f);
  }
}
`;
// Blades are posed analytically on their frond (a blade answers the flow in hundredths of a second, far
// faster than the swell, so it is always nearly in balance): it streams down the flow past it, lifted
// by its float, and the blades of a frond bundle together as the flow picks up and spread when it
// slackens. It flutters like a flag at a Strouhal frequency (St ~0.17) that rises with the flow; at the
// surface it lies flat. Each blade also stamps its footprint into the kelp shadow grid.
const kelpBuild = common + kelpSimLib + /* wgsl */`
@group(0) @binding(7) var<storage, read_write> ksc: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read> bodies: array<vec4f>;   // swimming animals, which shove loose leaves
fn ksSplat(ps: vec3f, w: f32, sd: vec2f, yt: f32, dl: f32) {
  let dd = yt - ps.y;
  if (dd <= 0.0) { return; }
  let top = ps.xz - sd * dd;
  let g = (top - vec2f(KS_X0, KS_Z0)) / KS_DX - 0.5;
  let g0 = vec2i(floor(g)); let fg = g - floor(g);
  let k = min(u32(ceil(dd / dl)), KSY - 1u);
  for (var c = 0; c < 4; c++) {
    let o = vec2i(c & 1, c >> 1);
    let q = g0 + o;
    if (q.x < 0 || q.y < 0 || q.x >= i32(KSX) || q.y >= i32(KSZ)) { continue; }
    let bw = select(1.0 - fg.x, fg.x, o.x == 1) * select(1.0 - fg.y, fg.y, o.y == 1);
    atomicAdd(&ksc[(k * KSZ + u32(q.y)) * KSX + u32(q.x)], u32(w * bw * 1000.0 + 0.5));
  }
}
// A leaf in its own right, torn off its frond by the hand or lifted off the bed (kind 4). Its pose stays in the
// blade's record, with its velocity in the slot a frond blade keeps its smoothed axis in. A sheet this thin is all
// drag: about twenty times more across its face than along it. Apparent weight 0.04 m/s^2 (tissue ~4% denser than
// water, over a large added mass) balanced against that gives 3.6 cm/s sinking face down, 16 cm/s along its length.
// On the bed it behaves as driftPiece's grounded pieces do.
fn tornPiece(b: u32, bs0: vec4f, bs1: vec4f) {
  let rec = KBD_OFF + b * 5u;
  if (R.misc9.x > 0.5) { kd[rec].w = 0.0; return; }   // (the clean room shows one plant and nothing else)
  let L = bs0.z; let W = bs0.w; let ii = i32(b); let bf = f32(b);
  var p = kd[rec].xyz; var u = kd[rec + 1u].xyz; var side = kd[rec + 2u].xyz; var v = kd[rec + 3u].xyz;
  let r4o = kd[rec + 4u];
  let dt = min(R.misc7.w, 0.05);
  let gr0 = kd[KGR_OFF]; let gr1 = kd[KGR_OFF + 1u];
  let held = gr0.w == bf + 1.0;
  let hl = held || kd[KGR_OFF + 2u].x == bf + 1.0;
  let t = R.camPos.w;
  let h1 = hash2i(vec2i(ii, 5)); let h2 = hash2i(vec2i(ii, 71));
  var fl = 0.0;
  if (dt > 0.0) {
    if (held) {
      // carried by the hand: the grip goes where the hand goes, the rest of the leaf trails behind it
      let np = p + (gr0.xyz - u * gr1.z - p) * (1.0 - exp(-dt * 30.0));
      v = (np - p) / dt;
      fl = length(v);
      if (fl > 3.0) { v *= 3.0 / fl; }
      p = np;
      if (fl > 0.05) {
        let along = v / fl * select(-1.0, 1.0, dot(v, u) >= 0.0);
        u = mix(u, along, 1.0 - exp(-dt * min(fl * 6.0, 8.0)));
      }
    } else {
      let c = p + u * (L * 0.5);
      let w2 = kVel(c.xz) + kCurrent();
      let sp = length(w2);
      // slower in the wave boundary layer next to the bed; the big waves of a set kick it up off the bed
      let hb = c.y - kBed(c.xz);
      let bl = mix(0.45, 1.0, smoothstep(0.0, 0.25, hb));
      var uw = vec3f(w2.x * bl, 0.25 * max(sp - 0.24, 0.0) * max(sin(t * 1.3 + bf * 0.7), 0.0) * (1.0 - smoothstep(0.1, 0.4, hb)), w2.y * bl);
      // an animal swimming past drags it along in its wake and shoves it out of the way
      var push = vec3f(0.0);
      for (var k = 0u; k < 16u; k++) {
        let b0 = bodies[k * 3u];
        if (b0.w <= 0.0) { continue; }
        let b1 = bodies[k * 3u + 1u];
        let dq = c - b0.xyz;
        let dv = dq - b1.xyz * clamp(dot(dq, b1.xyz), -b1.w, b1.w);
        let dl = max(length(dv), 1e-4);
        let reach = b0.w + 0.3;
        if (dl < reach) {
          let wk = 1.0 - dl / reach;
          uw += bodies[k * 3u + 2u].xyz * wk * wk * 0.9;
          if (dl < b0.w) { push += dv / dl * (b0.w - dl); }
        }
      }
      // it goes with the water, and through the water under its own small weight: straight down when flat, sliding
      // down its own slope when tilted (the glide). A sheet in a surge would otherwise fly like a kite on the drag across its face.
      let n = cross(side, u);
      let ur = v - uw;
      fl = length(ur);
      let vt = uw - n * n.y * 0.036 + vec3f(n.x * n.y, n.y * n.y - 1.0, n.z * n.y) * 0.16;
      v = vt + (v - vt) * exp(-dt * (3.0 + 20.0 * length(v - vt)));
      if (fl > 1e-3) {
        // it settles face down, the way a falling sheet does: the surge past it only tilts it, and it rocks about its length
        let urf = vec3f(ur.x * 0.25, ur.y - 0.03, ur.z * 0.25);
        let flf = length(urf);
        let nr = urf / max(flf, 1e-5) * select(-1.0, 1.0, dot(urf, n) >= 0.0);
        let om = cross(n, nr) * min(18.0 * flf, 6.0) + u * sin(t * (1.6 + 1.2 * h1) + h2 * 6.2832) * min(fl * 12.0, 1.2);
        u += cross(om, u) * dt;
        side += cross(om, side) * dt;
      }
      // grounded, as driftPiece: it slides with the larger surges and rests through the rest
      let bed0 = kBed(p.xz) + W * 0.5 + 0.004;
      let kB = smoothstep(0.04, 0.0, p.y - bed0) * (1.0 - exp(-dt * 8.0));
      let vg = w2 * 0.35 * smoothstep(0.1, 0.22, sp);
      v = vec3f(mix(v.x, vg.x, kB), v.y, mix(v.z, vg.y, kB));
      p += v * dt + push;
      let rest = (1.0 - smoothstep(0.08, 0.2, sp)) * smoothstep(0.03, 0.0, p.y - bed0);
      let kRest = 1.0 - exp(-rest * 2.5 * dt);
      let bed = bed0 - W * 0.5 * (0.1 + 0.3 * h2) * smoothstep(0.5, 1.0, rest);
      if (p.y < bed) { p.y = bed; v.y = max(v.y, 0.0); }
      // lies down flat as it comes to rest, its tip out of the sand
      u = mix(u, normalize(vec3f(u.x, 0.0, u.z) + vec3f(1e-4, 0.0, 0.0)), kRest);
      let tipY = kBed((p + u * L).xz) + 0.006;
      if (p.y + u.y * L < tipY) { u.y = (tipY - p.y) / max(L, 0.02); }
      let flatS = normalize(cross(vec3f(0.0, 1.0, 0.0), normalize(u)) + vec3f(1e-4, 0.0, 0.0));
      side = mix(side, flatS * select(-1.0, 1.0, dot(flatS, side) >= 0.0), kRest);
    }
    p.y = min(p.y, kEta(p.xz) - 0.03);
    let pc = vec3f(clamp(p.x, 0.3, WX - 0.3), p.y, clamp(p.z, 0.3, 11.7));
    if (pc.x != p.x) { v.x = 0.0; }
    if (pc.z != p.z) { v.z = 0.0; }
    p = pc;
    u = normalize(u);
    side -= u * dot(side, u);
    if (dot(side, side) < 0.01) { side = cross(u, vec3f(0.0, 1.0, 0.0)); }
    if (dot(side, side) < 0.01) { side = cross(u, vec3f(1.0, 0.0, 0.0)); }
    side = normalize(side);
  }
  let ph = r4o.x + dt * 6.2832 * (0.8 + 3.0 * min(fl, 1.0));
  let atip = mix(r4o.y, 0.03 * L * clamp(fl / 0.25, 0.0, 1.0), 1.0 - exp(-dt / 0.3));
  let kC = 1.0 - exp(-dt * 0.8);
  let bw = mix(r4o.z, 0.35 * (hash2i(vec2i(ii, 53)) - 0.3), kC);
  let bv = mix(r4o.w, 0.25 * (hash2i(vec2i(ii, 61)) - 0.5), kC);
  kd[rec] = vec4f(p, L);
  kd[rec + 1u] = vec4f(u, W);
  kd[rec + 2u] = vec4f(side, select(bs1.x, -max(bs1.x, 0.001), hl));
  kd[rec + 3u] = vec4f(v, 3.0);
  kd[rec + 4u] = vec4f(ph - floor(ph / 12.5664) * 12.5664, atip, bw, bv);
  let wv = cross(side, u);
  let curl = 0.35 * L * L + atip;
  kgInsert(p + u * (L * 0.5 + 0.01), u, side, wv, vec3f(L * 0.5 + 0.03, W + 0.012 + curl, curl + 0.03), (1u << 30u) | b);
  for (var ia = 0; ia < 4; ia++) {
    let qc = (f32(ia) + 0.5) / 4.0 * L;
    kgArea(p + u * (0.012 + qc) + side * (bv * qc * qc) + wv * (bw * qc * qc), L / 4.0 * W * 1.2, bs1.x);
  }
}
// Sea floor debris, the pieces that stand up off the bed: loose blades of drift kelp (blade slots of kind 3,
// grown in main.js), moved here instead of posed on a frond. A loose blade is a shade heavier than water: it
// goes with the flow past it, sinks slowly when the water rests, lifts and tumbles when the surge runs, and
// lies flat when it stops. R.debris.y says how many are out (the rest wait, unlisted).
fn driftPiece(b: u32, bs0: vec4f, bs1: vec4f) {
  let i = u32(bs0.x);
  let L = bs0.z; let W = bs0.w;
  if (R.misc9.x > 0.5 || f32(i) >= R.debris.y) { kd[KBD_OFF + b * 5u] = vec4f(0.0); return; }
  let r0 = kd[KBD_OFF + b * 5u]; let r1 = kd[KBD_OFF + b * 5u + 1u]; let r2 = kd[KBD_OFF + b * 5u + 2u];
  let dt = min(R.misc7.w, 0.05);
  let ii = i32(i);
  var p = r0.xyz; var u = r1.xyz; var side = r2.xyz;
  if (r0.w <= 0.0) {
    // new: somewhere on the bed, more of them in the deeper water
    let hx = hash2i(vec2i(ii, 17)); let hz = hash2i(vec2i(ii, 29)); let ha = hash2i(vec2i(ii, 41)) * 6.2832;
    p = vec3f(0.5 + hx * (WX - 1.0), 0.0, 0.8 + hz * hz * 10.0);
    p.y = kSd(p.xz) + W;
    u = vec3f(cos(ha), 0.0, sin(ha));
    side = vec3f(0.0, 1.0, 0.0);
  }
  let w2 = kVel(p.xz) + kCurrent();
  let sp = length(w2);
  // A grounded piece (SEAFLOOR_REFERENCE.md P2): a blade is only ~4% denser than the water and lies as a thin
  // sheet in the wave boundary layer, so it rests through moderate surge with its free edge lifting, slides a
  // metre or so back and forth with the largest waves, and only the big set waves lift it off the bed; it is
  // never a rolling ball. Resting it settles half into the sand.
  let bed0 = kSd(p.xz) + W * 0.5 + 0.004;
  let onBed = smoothstep(0.04, 0.0, p.y - bed0);
  let slide = smoothstep(0.1, 0.22, sp);
  var v = vec3f(w2.x, 0.0, w2.y) * mix(0.75, 0.35 * slide, onBed);
  // sinks at ~3 cm/s in still water; the big waves of a set lift it
  v.y = -0.03 + 0.5 * max(sp - 0.24, 0.0) * max(sin(R.camPos.w * 1.3 + f32(i) * 0.7), 0.0);
  p += v * dt;
  let rest = (1.0 - smoothstep(0.08, 0.2, sp)) * smoothstep(0.03, 0.0, p.y - bed0);
  let kRest = 1.0 - exp(-rest * 2.5 * dt);
  let bury = W * 0.5 * (0.3 + 0.5 * hash2i(vec2i(ii, 71)));
  let bed = bed0 - bury * smoothstep(0.5, 1.0, rest);
  p.y = max(p.y, bed);
  p.y = min(p.y, kEta(p.xz) - 0.05);
  p.x = clamp(p.x, 0.3, WX - 0.3); p.z = clamp(p.z, 0.3, 11.7);
  // tumbling only while it is up off the bed; lying down it turns to lie along the surge axis (one in three
  // across it, along the ripple crests)
  let fd = select(vec3f(1.0, 0.0, 0.0), vec3f(w2.x, 0.0, w2.y) / max(sp, 1e-4), sp > 1e-4);
  let axis = cross(vec3f(0.0, 1.0, 0.0), fd);
  let lifted = smoothstep(0.0, 0.04, p.y - bed0);
  let ang = (1.2 * smoothstep(0.18, 0.35, sp) * lifted + 0.03) * (0.6 + 0.8 * hash2i(vec2i(ii, 5))) * dt;
  u = normalize(u * cos(ang) + cross(axis, u) * sin(ang) + axis * dot(axis, u) * (1.0 - cos(ang)));
  let flatU = normalize(vec3f(u.x, 0.0, u.z) + vec3f(1e-4, 0.0, 0.0));
  let alongF = select(fd, vec3f(-fd.z, 0.0, fd.x), hash2i(vec2i(ii, 83)) < 0.33);
  let aim = normalize(mix(flatU, alongF * sign(dot(alongF, flatU) + 1e-3), smoothstep(0.1, 0.25, sp) * onBed * 0.5 * dt));
  u = normalize(mix(u, aim, kRest));
  side -= u * dot(side, u);
  if (dot(side, side) < 0.01) { side = cross(u, vec3f(0.0, 1.0, 0.0)); }
  side = normalize(side);
  let flatS = normalize(cross(vec3f(0.0, 1.0, 0.0), u) + vec3f(1e-4, 0.0, 0.0));
  side = normalize(mix(side, flatS * sign(dot(flatS, side) + 1e-3), kRest));
  kd[KBD_OFF + b * 5u] = vec4f(p, L);
  kd[KBD_OFF + b * 5u + 1u] = vec4f(u, W);
  kd[KBD_OFF + b * 5u + 2u] = vec4f(side, select(bs1.x, -max(bs1.x, 0.001), kd[KGR_OFF + 2u].x == f32(b + 1u)));
  kd[KBD_OFF + b * 5u + 3u] = vec4f(u, 3.0);
  let wv = cross(side, u);
  let bw = 0.35 * (hash2i(vec2i(ii, 53)) - 0.3); let bv = 0.25 * (hash2i(vec2i(ii, 61)) - 0.5);
  let curl = 0.35 * L * L;
  kd[KBD_OFF + b * 5u + 4u] = vec4f(bs1.z * 6.2832, 0.004, bw, bv);
  kgInsert(p + u * (L * 0.5 + 0.01), u, side, wv, vec3f(L * 0.5 + 0.03, W + 0.012 + curl, curl + 0.03), (1u << 30u) | b);
  for (var ia = 0; ia < 4; ia++) {
    let x = (f32(ia) + 0.5) / 4.0;
    let qc = x * L;
    kgArea(p + u * (0.012 + qc) + side * (bv * qc * qc) + wv * (bw * qc * qc), L / 4.0 * W * 1.2, bs1.x);
  }
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let b = id.x;
  if (b >= KNB) { return; }
  let bs0 = kd[KBS_OFF + b * 2u];
  if (bs0.z <= 0.0) { return; }
  let bs1 = kd[KBS_OFF + b * 2u + 1u];
  if (bs1.w > 3.5) { tornPiece(b, bs0, bs1); return; }   // (a leaf on its own)
  if (bs1.w > 2.5) { driftPiece(b, bs0, bs1); return; }   // (sea floor debris: a loose piece, not on a frond)
  let f = u32(bs0.x);
  let fr0 = kd[KFR_OFF + f * 3u];
  if (kd[KFR_OFF + f * 3u + 1u].w >= R.misc7.y || !kSolo(f)) { return; }
  let nb = KND_OFF + f * KMAXN * KNS;
  if (kd[nb].w < 0.5) { return; }
  let n = min(u32(fr0.w), KMAXN);
  let fi = clamp(bs0.y / fr0.z, 0.0, f32(n - 1u) - 1e-3);
  let i = u32(fi); let fr = fi - f32(i);
  let p0 = kd[nb + i * KNS].xyz; let p1 = kd[nb + (i + 1u) * KNS].xyz;
  let at = mix(p0, p1, fr);
  let va = mix(kd[nb + i * KNS + 1u].xyz, kd[nb + (i + 1u) * KNS + 1u].xyz, fr);
  let tng = normalize(p1 - p0 + vec3f(0.0, 1e-6, 0.0));
  // the water flowing past the frond, which the blade streams in
  let w2 = kVel(at.xz) + kCurrent();
  let rel = vec3f(w2.x - va.x, 0.0, w2.y - va.z);
  let fl = length(rel);
  let canopy = smoothstep(-0.07, -0.02, at.y - kEta(at.xz));
  // blades leave the stipe to its sides (the stipe's slow twist turns them in a loose spiral). Their
  // places round it are measured in a frame carried up the stipe from the holdfast (parallel transport:
  // a fixed horizontal reference re-fitted to each segment in turn), so it only turns where the stipe
  // bends. (A frame rebuilt from 'up' each frame swung right round a near-vertical stipe at the
  // slightest sway, and the blades orbited it.)
  let fseed = kd[KFR_OFF + f * 3u + 2u].w * 6.2832;
  var n1 = vec3f(cos(fseed), 0.0, sin(fseed));
  for (var j = 0u; j <= i; j++) {
    let tj = normalize(kd[nb + (j + 1u) * KNS].xyz - kd[nb + j * KNS].xyz + vec3f(0.0, 1e-6, 0.0));
    let nn = n1 - tj * dot(n1, tj);
    n1 = select(normalize(cross(tj, vec3f(0.0, 0.0, 1.0)) + vec3f(1e-6, 0.0, 0.0)), normalize(nn), dot(nn, nn) > 1e-6);
  }
  let outv = cos(bs1.y) * n1 + sin(bs1.y) * cross(tng, n1);
  // balance of drag (quadratic in the flow past) and weight: the float rides up, but the blade tissue is a
  // little denser than water (~1040 kg/m^3), so in slack water a blade hangs down and out from its float;
  // the spread round the stipe closes up as the flow picks up (blades bundle). At the surface the blades
  // lie flat and trail along their frond.
  let spread = (0.55 - 0.3 * canopy) * (1.0 - 0.6 * smoothstep(0.05, 0.3, fl));
  // (a blade leaves its float pointing up the frond, like a feather; its weight curls the tip over)
  var tgt = tng * (0.6 + 0.4 * canopy) + outv * spread + vec3f(0.0, -0.12 * (1.0 - canopy), 0.0) + rel * fl * 6.0;
  tgt.y *= 1.0 - canopy;
  // low on the plant, blades lift clear of the sand rather than lying in it
  tgt.y += smoothstep(0.12, 0.0, at.y - kSd(at.xz)) * 0.8;
  tgt = select(tng, normalize(tgt), dot(tgt, tgt) > 1e-6);
  var us = kd[KBD_OFF + b * 5u + 3u].xyz;
  if (dot(us, us) < 0.5) { us = tgt; }
  // relaxation time ~ (1 + Ca) thickness / (1/2 Cn |u|): hundredths of a second in a surge
  // (the physical value is hundredths of a second; a floor keeps the frond's step-to-step jitter out)
  let tau = clamp(0.004 / max(fl, 0.008), 0.12, 0.6);
  us = normalize(mix(us, tgt, 1.0 - exp(-R.misc7.w / tau)) + vec3f(0.0, 1e-6, 0.0));
  var u = us;
  // floating blades lie on the film: a blade near the surface tilts to keep its tip within 4 mm above it
  let etaA = kEta(at.xz);
  let upMax = (etaA + 0.004 - at.y) / max(bs0.z, 0.05);
  if (u.y > upMax) { let hz = normalize(vec3f(u.x, 0.0, u.z) + vec3f(1e-5, 0.0, 0.0)); let yy = clamp(upMax, -0.95, 0.95); u = hz * sqrt(1.0 - yy * yy) + vec3f(0.0, yy, 0.0); }
  // in the hand: the blade points at the grip and stretches a little as the tension comes on
  let gr0 = kd[KGR_OFF]; let gr1 = kd[KGR_OFF + 1u];
  let held = gr0.w == f32(b + 1u);
  let hl = held || kd[KGR_OFF + 2u].x == f32(b + 1u);
  var Lb = bs0.z;
  if (held) {
    let toT = gr0.xyz - at;
    let dT = length(toT);
    if (dT > 1e-3) { us = toT / dT; u = us; }
    Lb = bs0.z * clamp(dT / max(gr1.z, 0.01), 1.0, 1.3);
  }
  // the blade's face: carried over from the last frame and re-fitted to the new axis (parallel transport),
  // so a hanging blade never spins (rebuilding it from 'up' each frame flipped it whenever a nearly
  // vertical blade swayed); at the surface it eases to lie flat
  var side = kd[KBD_OFF + b * 5u + 2u].xyz;
  side -= u * dot(side, u);
  if (dot(side, side) < 0.01) {
    var s0 = cross(u, vec3f(0.0, 1.0, 0.0));
    if (dot(s0, s0) < 0.01) { s0 = cross(u, vec3f(1.0, 0.0, 0.0)); }
    s0 = normalize(s0);
    let rot = (bs1.z - 0.5) * 2.4;
    side = cos(rot) * s0 + sin(rot) * cross(u, s0);
  }
  side = normalize(side);
  let flatS = cross(u, vec3f(0.0, 1.0, 0.0));
  if (dot(flatS, flatS) > 0.04 && canopy > 0.0) {
    let fs = normalize(flatS) * select(-1.0, 1.0, dot(flatS, side) >= 0.0);
    side = normalize(mix(side, fs, (1.0 - exp(-R.misc7.w * 3.0)) * canopy));
  }
  let a = at + u * 0.01;   // the float sits just off the stipe on its short stalk
  kd[KBD_OFF + b * 5u] = vec4f(a, Lb);
  kd[KBD_OFF + b * 5u + 1u] = vec4f(u, bs0.w);
  kd[KBD_OFF + b * 5u + 2u] = vec4f(side, select(bs1.x, -max(bs1.x, 0.001), hl));
  kd[KBD_OFF + b * 5u + 3u] = vec4f(us, bs1.w + canopy * 0.9);
  // flag flutter: tip amplitude grows with the flow, frequency St |u| / A (integrated: no jumps);
  // none at the surface or in slack water. A flag only flaps past a critical speed: the gate opens just above
  // the steady alongshore current (kCurrent peaks at ~0.06 m/s, the gate starts at twice that), so a blade flutters in a surge and rests
  // between surges. The rate comes from the ungated amplitude, so the gate does not speed up the wave.
  let r4o = kd[KBD_OFF + b * 5u + 4u];
  let aFlag = 0.08 * bs0.z * clamp(fl / 0.2, 0.0, 1.0);
  let atip = mix(r4o.y, aFlag * smoothstep(0.12, 0.18, fl) * (1.0 - canopy), 1.0 - exp(-R.misc7.w / 0.5));
  let ph = r4o.x + R.misc7.w * 6.2832 * 0.17 * max(fl, 0.05) / max(aFlag, 0.01);
  let wv = cross(side, u);
  let kap = 0.9 * (1.0 - canopy) * (1.0 - 0.5 * smoothstep(0.1, 0.4, fl)) * select(1.0, 0.3, held);
  let dn = vec3f(0.0, -1.0, 0.0) - u * (-u.y);
  let bw = kap * dot(dn, wv); let bv = kap * dot(dn, side);
  // (wrapped over whole cycles, so the integrated phase never jumps; only sin and cos of it are read)
  kd[KBD_OFF + b * 5u + 4u] = vec4f(ph - floor(ph / 12.5664) * 12.5664, atip, bw, bv);
  let curl = kap * bs0.z * bs0.z;
  kgInsert(a + u * (Lb * 0.5 + 0.01), u, side, wv,
           vec3f(Lb * 0.5 + 0.03, bs0.w + 0.012 + curl + select(0.0, 0.4 * bs0.z, bs1.w > 0.5 && bs1.w < 1.5), atip + curl + 0.02), (1u << 30u) | b);
  // shadow: the blade's area, sampled 10 x 3, stamped into the light-space grid just below it
  let rs = refract(-R.sunDir.xyz, vec3f(0.0, 1.0, 0.0), 1.0 / 1.333);
  let sd = rs.xz / max(-rs.y, 0.1);
  let yt = R.misc3.z + KS_UP;
  let dl = (yt - KS_YBOT) / f32(KSY - 1u);
  for (var ia = 0; ia < 10; ia++) {
    let x = (f32(ia) + 0.5) / 10.0;
    let wd = bs0.w * pow(sin(PI * pow(x, 0.6)), 0.8);
    // this station's area goes to the far level of detail's medium, at its posed place (the blade droops)
    let qc = x * bs0.z;
    kgArea(a + u * (0.012 + qc) + side * (bv * qc * qc) + wv * (bw * qc * qc), bs0.z / 10.0 * wd * 2.0, bs1.x);
    let w = bs0.z / 10.0 * wd * 2.0 / 3.0 / (KS_DX * KS_DX);   // coverage of one 4 cm texel
    for (var ic = 0; ic < 3; ic++) {
      let v = (f32(ic) - 1.0) * 0.66 * wd;
      ksSplat(a + u * (0.012 + x * bs0.z) + side * v, w, sd, yt, dl);
    }
  }
}
`;

const simInit = common + /* wgsl */`
@group(0) @binding(0) var<storage, read> b: array<f32>;
@group(0) @binding(1) var<storage, read_write> h: array<f32>;
@group(0) @binding(2) var<storage, read_write> wet: array<f32>;
@group(0) @binding(3) var<storage, read_write> uv: array<vec4f>;
@group(0) @binding(4) var<uniform> S: Sim;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= NX || id.y >= NZ) { return; }
  let idx = id.y * NX + id.x;
  let hh = max(0.0, S.tide - b[idx]);
  h[idx] = hh;
  // a fresh beach starts with half a damp memory below the old swash contour, so the lower beach does not
  // begin bone dry; real wave marks replace it within minutes
  wet[idx] = select(0.5 * WET_D * (1.0 - smoothstep(S.tide + 0.35, S.tide + 0.6, b[idx])), 1.0, hh > 0.0);
  let c = (vec2f(id.xy) + 0.5) * DX;
  uv[idx] = vec4f(c, c);
}
`;

// ---------------------------------------------------------------- shallow water
const simHeader = common + /* wgsl */`
@group(0) @binding(0) var<uniform> S: Sim;
`;

// ---------------------------------------------------------------- near-bed flow (sea floor, phase 1)
// What the water does at the bottom, per 5 cm cell, for the sea-floor work (ripples, sand clouds, objects
// on the bed): running averages over ~2 wave periods give the wave direction, the near-bed excursion, the
// onshore skewness and the wave height; from them
//  - the near-bed velocity: the simulated (depth-averaged) flow minus the undertow g H^2 / (8 c h) that a
//    depth-averaged model has no room for (doubled under breaking), plus the shoreward boundary-layer
//    streaming 0.75 u^2 / c (Bosboom & Stive);
//  - the grain size by depth (0.2 mm near shore to 0.1 mm deep, Torrey Pines / La Jolla sieve data);
//  - the Shields stress theta = f_w u^2 / (2 (s - 1) g D), f_w = 1.39 (A / z0)^-0.52, z0 = D / 12: sand moves
//    above ~0.048;
//  - the mobility psi = u^2 / ((s - 1) g D): vortex ripples below 40, transition ripples to 240, flat bed
//    with sheet flow above (Dingler & Inman, measured at La Jolla).
const bedFlow = simHeader + /* wgsl */`
@group(0) @binding(1) var renderTex: texture_2d<f32>;
@group(0) @binding(2) var sandTex: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> velC: array<vec2f>;   // the water's own cell velocity, not pack's spray jet
@group(0) @binding(4) var<storage, read_write> mom: array<vec4f>;
@group(0) @binding(5) var bedA: texture_storage_2d<rgba32float, write>;   // u_bed x, z, theta now, theta wave
@group(0) @binding(6) var bedB: texture_storage_2d<rgba32float, write>;   // psi, skewness, wave direction (rad), excursion A
@group(0) @binding(7) var bedC: texture_storage_2d<rgba32float, write>;   // wave height H, undertow, grain size D, depth
const BNX: u32 = NX / 2u; const BNZ: u32 = NZ / 2u;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= BNX || id.y >= BNZ) { return; }
  let p = vec2i(id.xy) * 2;
  // the four simulation cells under this one
  var eta = 0.0; var bedY = 0.0; var foam = 0.0; var u = vec2f(0.0);
  for (var k = 0; k < 4; k++) {
    let q = p + vec2i(k & 1, k >> 1);
    let rt = textureLoad(renderTex, q, 0);
    eta += rt.x; foam += rt.z;
    bedY += textureLoad(sandTex, q, 0).r;
    u += velC[u32(q.y) * NX + u32(q.x)];
  }
  eta *= 0.25; bedY *= 0.25; foam *= 0.25; u *= 0.25;
  let h = eta - bedY;
  let mi = (id.y * BNX + id.x) * 3u;
  var m0 = mom[mi]; var m1 = mom[mi + 1u]; var m2 = mom[mi + 2u];
  if (h < 0.02) {
    // Dry: the statistics are kept through the gap between waves and fade slowly, as if the running average
    // were fed still water at a 60 s time constant. m1.w counts the seconds dry; after 3 minutes the cell is
    // forgotten and starts fresh when it next gets wet.
    if (m0.y > 0.0) {
      let age = m1.w + S.frameDt;
      if (age > 180.0) {
        m0 = vec4f(0.0); m1 = vec4f(0.0); m2 = vec4f(0.0);
      } else {
        let fade = exp(-S.frameDt / 60.0);
        let etaVar = max(m0.y - m0.x * m0.x, 0.0) * fade;
        m0 = vec4f(m0.x, max(m0.x * m0.x + etaVar, 1e-9), m0.zw * fade);
        m1 = vec4f(m1.xyz * fade, age);
        m2 *= fade;
      }
      mom[mi] = m0; mom[mi + 1u] = m1; mom[mi + 2u] = m2;
    }
    textureStore(bedA, vec2i(id.xy), vec4f(0.0)); textureStore(bedB, vec2i(id.xy), vec4f(0.0, 0.0, 0.0, 0.0));
    textureStore(bedC, vec2i(id.xy), vec4f(0.0, 0.0, 0.0, max(h, 0.0)));
    return;
  }
  // running raw moments (time constant 20 s; a cell never wet, or forgotten after a long dry spell, starts from now)
  var a = 1.0 - exp(-S.frameDt / 20.0);
  if (m0.y <= 0.0) { a = 1.0; }
  m0 = mix(m0, vec4f(eta, eta * eta, u.x, u.y), a);
  m1 = mix(m1, vec4f(u.x * u.x, u.x * u.y, u.y * u.y, 0.0), a);
  m2 = mix(m2, vec4f(u.x * u.x * u.x, u.x * u.x * u.y, u.x * u.y * u.y, u.y * u.y * u.y), a);
  m0.y = max(m0.y, 1e-9);
  m1.w = 0.0;
  mom[mi] = m0; mom[mi + 1u] = m1; mom[mi + 2u] = m2;
  // the wave motion: principal axis of the velocity covariance, pointed shoreward (+z)
  let um = m0.zw;
  let cxx = max(m1.x - um.x * um.x, 0.0); let cxz = m1.y - um.x * um.y; let czz = max(m1.z - um.y * um.y, 0.0);
  let ph = 0.5 * atan2(2.0 * cxz, cxx - czz);
  var d = vec2f(cos(ph), sin(ph));
  if (d.y < 0.0) { d = -d; }
  let s1 = sqrt(max(0.5 * (cxx + czz) + sqrt(0.25 * (cxx - czz) * (cxx - czz) + cxz * cxz), 1e-10));
  // skewness of the velocity along it (positive: short strong surges toward shore, long weak returns)
  let e2 = d.x * d.x * m1.x + 2.0 * d.x * d.y * m1.y + d.y * d.y * m1.z;
  let e3 = d.x * d.x * d.x * m2.x + 3.0 * d.x * d.x * d.y * m2.y + 3.0 * d.x * d.y * d.y * m2.z + d.y * d.y * d.y * m2.w;
  let ud = dot(um, d);
  // (no meaning while the water has hardly moved: there the division only amplifies rounding error)
  let skew = select(0.0, clamp((e3 - 3.0 * ud * e2 + 2.0 * ud * ud * ud) / (s1 * s1 * s1), -3.0, 3.0), s1 > 0.003);
  let uPk = 1.4142 * s1;
  let Hrms = 2.8284 * sqrt(max(m0.y - m0.x * m0.x, 0.0));
  let c = sqrt(9.81 * max(h, 0.02));
  // undertow (offshore) and streaming (shoreward)
  let brk = smoothstep(0.2, 1.0, foam);
  // (no undertow in a thin swash sheet, which has no water column to return the flux through)
  let ur = min(9.81 * Hrms * Hrms / (8.0 * c * h) * (1.0 + brk), 0.4) * smoothstep(0.02, 0.12, h);
  let us = min(0.75 * uPk * uPk / c, 0.1);
  let ub = u - d * ur + d * us;
  // sand and how hard the water works it
  let D = mix(0.0001, 0.0002, smoothstep(-1.6, -0.4, bedY));
  let T = max(S.swellT, 4.0);
  let A = uPk * T / 6.2832;
  let fw = min(1.39 * pow(max(A / (D / 12.0), 1.0), -0.52), 0.3);
  let sg = 1.65 * 9.81 * D;
  let thNow = 0.5 * fw * dot(ub, ub) / sg;
  let thWave = 0.5 * fw * uPk * uPk / sg;
  let psi = uPk * uPk / sg;
  textureStore(bedA, vec2i(id.xy), vec4f(ub, thNow, thWave));
  textureStore(bedB, vec2i(id.xy), vec4f(psi, skew, atan2(d.y, d.x), A));
  textureStore(bedC, vec2i(id.xy), vec4f(Hrms, ur, D, h));
}
`;

// ---------------------------------------------------------------- living ripple field (sea floor, phase 2)
// Per 5 cm cell, the wave ripples' height, crest direction and migration, driven by the near-bed flow:
//  - spacing set by the grain size (anorbital ripples, lambda ~ 530 D: ~10 cm near shore, ~5 cm deep);
//  - they grow toward the regime's steepness (vortex 0.15, falling to ~0.03 for transition ripples) over
//    ~120 wave periods, and sheet flow (psi > 240) washes them flat within a few periods (Dingler & Inman;
//    Davis et al.); none in the thinnest swash, which the backwash planes;
//  - crests turn toward the waves (~1 h) and creep shoreward at 3-40 cm/h with the onshore skewness,
//    stopping against an undertow over 0.15 m/s (Maier & Hay; Crawford & Hay; Becker et al.);
//  - where the sand is at rest nothing changes: ripple marks stay, also on the low-tide beach.
// Real ripples take minutes to hours, so time on the bed runs BED_SPEED times faster.
const bedRipple = simHeader + /* wgsl */`
@group(0) @binding(1) var bedA: texture_2d<f32>;
@group(0) @binding(2) var bedB: texture_2d<f32>;
@group(0) @binding(3) var bedC: texture_2d<f32>;
@group(0) @binding(4) var<storage, read_write> rs: array<vec4f>;
@group(0) @binding(5) var ripOut: texture_storage_2d<rgba32float, write>;
@group(0) @binding(6) var driftOut: texture_storage_2d<rgba32float, write>;   // xy: where loose things on the bed are, relative to rest (m); z: dark fines
@group(0) @binding(7) var<storage, read_write> ds: array<vec2f>;
@group(0) @binding(8) var<storage, read> sbIn: array<f32>;          // dark fines, last frame
@group(0) @binding(9) var<storage, read_write> sbOut: array<f32>;
const BNX: u32 = NX / 2u; const BNZ: u32 = NZ / 2u;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= BNX || id.y >= BNZ) { return; }
  let q = vec2i(id.xy);
  let a = textureLoad(bedA, q, 0); let b = textureLoad(bedB, q, 0); let c = textureLoad(bedC, q, 0);
  let k = id.y * BNX + id.x;
  var st = rs[k];
  let wet = c.w > 0.03 && b.x > 0.0;
  let dw = vec2f(cos(b.z), sin(b.z));
  let lam = 530.0 * max(c.z, 0.0001);
  let psi = b.x;
  var steep = (0.15 - 0.12 * smoothstep(40.0, 240.0, psi)) * (1.0 - smoothstep(220.0, 300.0, psi));
  steep *= smoothstep(0.1, 0.25, c.w);
  let ampEq = steep * lam;
  let moving = select(0.0, smoothstep(0.03, 0.06, a.w), wet);
  // a cell seen for the first time starts at its equilibrium (dry ones flat), crests all facing shore: its own
  // wave axis has no meaning yet on the first sample, and cells that start out different tear the pattern
  if (dot(st.yz, st.yz) < 0.25) { st = vec4f(select(0.0, ampEq, wet), 0.0, 1.0, 0.0); }
  let dt = S.frameDt * S.dbg.x;   // (bed time speed, ?bedspeed=)
  let T = max(S.swellT, 4.0);
  let kr = select(1.0 / (120.0 * T), 1.0 / (8.0 * T), psi > 240.0) * moving;
  let amp = mix(st.x, ampEq, 1.0 - exp(-kr * dt));
  var dir = st.yz;
  if (wet) { dir = normalize(mix(st.yz, dw, (1.0 - exp(-moving * dt / 3600.0))) + vec2f(0.0, 1e-6)); }
  let vm = (0.03 + 0.37 * clamp(b.y - 0.2, 0.0, 1.0)) / 3600.0 * moving * (1.0 - smoothstep(0.1, 0.15, c.y));
  // Crest direction and migration offset are one continuous pattern, drawn across cells: each cell is pulled
  // toward its four neighbours (about 2 m of smoothing against the turn rate), and the offset may differ by at
  // most 4 mm per 5 cm cell, which holds the drawn spacing within about 8 percent however long the session runs.
  // The pull is added as a difference from this cell's value before this frame's update, so a uniform field
  // keeps its full turn and migration rate at any frame rate.
  // Other cells write this buffer in the same dispatch; a neighbour value one frame old is harmless at these rates.
  let kW = select(k - 1u, k, id.x == 0u); let kE = select(k + 1u, k, id.x + 1u == BNX);
  let kS = select(k - BNX, k, id.y == 0u); let kN = select(k + BNX, k, id.y + 1u == BNZ);
  let nW = rs[kW]; let nE = rs[kE]; let nS = rs[kS]; let nN = rs[kN];
  let nbrMix = 1.0 - exp(-S.frameDt * 40.0);
  dir = normalize(dir + nbrMix * (0.25 * (nW.yz + nE.yz + nS.yz + nN.yz) - st.yz) + vec2f(0.0, 1e-6));
  let wLo = min(min(nW.w, nE.w), min(nS.w, nN.w));
  let wHi = max(max(nW.w, nE.w), max(nS.w, nN.w));
  let wMid = 0.5 * (wLo + wHi);
  let wRoom = max(0.004 - 0.5 * (wHi - wLo), 0.0);
  let wNew = st.w + vm * dt + nbrMix * (0.25 * (nW.w + nE.w + nS.w + nN.w) - st.w);
  st = vec4f(amp, dir, clamp(wNew, wMid - wRoom, wMid + wRoom));
  rs[k] = st;
  textureStore(ripOut, q, st);
  // sea floor debris: loose things slide back and forth with the near-bed flow. A leaky integral of it (real
  // time, not bed time; 12 s memory) is their place relative to rest: the surge's excursion, nothing in still water
  var dr = ds[k];
  dr = dr * exp(-S.frameDt / 12.0) + a.xy * S.frameDt * select(0.0, 1.0, wet);
  ds[k] = dr;
  // Dark fines (SEAFLOOR_REFERENCE.md P1): the lightest fraction of the bed, fine heavy minerals, mica and
  // organic flock. It settles out of the water in calms, is carried by the near-bed flow (what lay upstream
  // a moment ago, displacement capped at two cells), is scoured off by the surge above ~10 cm/s and cleaned
  // off the whole flat by a swell above 0.3 m. Carried in real time, since the flow is real-time water;
  // settling and scour run in bed time, like the ripples.
  let dtb = min(dt, 2.0);
  var disp = a.xy * S.frameDt * 0.8 / (2.0 * DX);
  let dl = length(disp);
  if (dl > 2.0) { disp *= 2.0 / dl; }
  let fp = clamp(vec2f(q) - disp, vec2f(0.0), vec2f(f32(BNX) - 1.001, f32(BNZ) - 1.001));
  let i0 = vec2u(floor(fp)); let fr = fp - floor(fp);
  let ix1 = min(i0.x + 1u, BNX - 1u); let iy1 = min(i0.y + 1u, BNZ - 1u);
  var sed = mix(mix(sbIn[i0.y * BNX + i0.x], sbIn[i0.y * BNX + ix1], fr.x), mix(sbIn[iy1 * BNX + i0.x], sbIn[iy1 * BNX + ix1], fr.x), fr.y);
  let sp = length(a.xy);
  if (wet) {
    // (the kernel's near-bed flow carries a steady undertow of ~0.14 m/s even in a calm, so the surge test
    // is set above it; the swell height is the main switch, as the reference has it: dirty in calms, cleaned
    // by a swell above ~0.3 m)
    let calm = smoothstep(0.38, 0.1, S.swellH);
    // ripple troughs trap what settles: a fully rippled bed keeps the full rate, a planed one half of it
    // (the troughs themselves are finer than this 5 cm grid; the shading lays the fines into them)
    let trap = 0.5 + 0.5 * smoothstep(0.02, 0.1, amp / lam);
    sed += dtb * (0.0012 + 0.005 * calm) * (0.4 + 0.6 * smoothstep(0.5, 1.5, c.w)) * trap;
    sed *= exp(-dtb * (0.3 * smoothstep(0.2, 0.36, sp) + 0.25 * smoothstep(0.28, 0.5, S.swellH)));
  } else {
    sed *= exp(-dtb * 0.02);
  }
  sed = clamp(sed, 0.0, 1.0);
  sbOut[k] = sed;
  textureStore(driftOut, q, vec4f(dr, sed, 0.0));
}
`;

// ---------------------------------------------------------------- poured sand: falling grains
// The sand bucket pours real grains: clumps of ~6 mm of sand leave the tipped pail's lip, fall under
// gravity with a little air drag, hit the sand (or a rock), bounce once or twice with low restitution,
// and settle, adding their volume to the sand surface where they land. The height-field avalanche
// (angle of repose) then shapes the pile, so the cone builds from where grains actually land.
// Per grain 2 x vec4: (pos, life s) (vel, bounces). Emission: a ring buffer, S.sandPour.zw.
// GRAIN_VOL: m^3 of sand per clump (must match main.js)
const grainLib = /* wgsl */`
const NG: u32 = 32768u;
const GRAIN_VOL: f32 = 1.6e-7;
fn gh(i: u32, k: u32, t: f32) -> f32 { return f32(pcg(i * 9781u + k * 6271u + u32(t * 977.0) * 13u) >> 8u) / 16777216.0; }
`;
const grainUpdate = simHeader + grainLib + /* wgsl */`
@group(0) @binding(1) var<storage, read_write> gr: array<vec4f>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read> h: array<f32>;
@group(0) @binding(4) var<storage, read_write> dep: array<atomic<u32>>;
fn cellOf(xz: vec2f) -> u32 {
  let c = clamp(vec2i(xz / DX), vec2i(0), vec2i(i32(NX) - 1, i32(NZ) - 1));
  return u32(c.y) * NX + u32(c.x);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= NG) { return; }
  var p = gr[i * 2u]; var v = gr[i * 2u + 1u];
  let dt = S.frameDt;
  // emission: this frame's slice of the ring buffer is (re)spawned at the pail's lip
  let cnt = u32(S.sandPour.z); let st = u32(S.sandPour.w);
  if (cnt > 0u && ((i + NG - st) % NG) < cnt) {
    // a clump still sinking when the ring buffer comes back around: its sand still counts, in the column it was over
    if (p.w > 0.0) { atomicAdd(&dep[cellOf(p.xz)], u32(GRAIN_VOL / (DX * DX) * 1e6)); }
    let r1 = gh(i, 1u, S.time); let r2 = gh(i, 2u, S.time); let r3 = gh(i, 3u, S.time);
    let r4 = gh(i, 4u, S.time); let r5 = gh(i, 5u, S.time); let r6 = gh(i, 6u, S.time);
    // a stream ~2-5 cm across (wider for a bigger scoop), leaving the lip moving out of the tipped pail
    let rad = clamp(S.carveB.x * 0.18, 0.012, 0.05) * sqrt(r1);
    let ang = r2 * 6.2832;
    p = vec4f(S.sandPour.x + cos(ang) * rad, S.carveC.w - r3 * 0.03, S.sandPour.y + sin(ang) * rad, 3.0);
    v = vec4f(0.25 + 0.2 * r4, -0.15 * r5, (r6 - 0.5) * 0.12, 0.0);
    // spread spawns across the frame so the stream has no gaps
    let sub = gh(i, 7u, S.time) * dt;
    v.y -= G * sub; p = vec4f(p.xyz + v.xyz * sub, p.w);
  }
  if (p.w <= 0.0 || dt <= 0.0) { gr[i * 2u] = p; gr[i * 2u + 1u] = v; return; }
  let hs = dt / 3.0;
  for (var k = 0; k < 3; k++) {
    var vel = v.xyz;
    let c0 = cellOf(p.xz);
    let inWater = h[c0] > 0.005 && p.y < b[c0] + h[c0];
    if (inWater) {
      // settling law: exponential relaxation toward the water's velocity plus the clump's terminal settling
      // speed (6 cm/s), with a turbulent wander (a stationary 3 cm/s, Ornstein-Uhlenbeck, so it does not depend
      // on the step). The 12 /s rate is much slower than a lone clump's G / ws, because a pour enters as a
      // plume that carries its momentum about 13 cm down before it breaks into a cloud.
      // The water's own velocity is taken as zero: this kernel does not bind velC.
      // Each clump keeps its own settling speed (3-12 cm/s, a pour sorts by size) and sideways drift (up to
      // 9 cm/s, entrainment into the plume), so the stream opens into a cloud instead of stacking in a column
      // the width of the pail's lip.
      let rel = exp(-12.0 * hs);
      let dAng = gh(i, 31u, 0.0) * 6.2832;
      let dSp = 0.09 * sqrt(gh(i, 32u, 0.0));
      let tgt = vec3f(cos(dAng) * dSp, -mix(0.03, 0.12, gh(i, 33u, 0.0)), sin(dAng) * dSp);
      let wander = vec3f(gh(i, 21u + u32(k) * 3u, S.time), gh(i, 22u + u32(k) * 3u, S.time), gh(i, 23u + u32(k) * 3u, S.time)) - 0.5;
      vel = tgt + (vel - tgt) * rel + wander * 0.104 * sqrt(1.0 - rel * rel);
    } else {
      vel.y -= G * hs;
      // air drag on a clump of grains
      vel *= 1.0 - 0.2 * hs;
    }
    var q = p.xyz + vel * hs;
    if (q.x < 0.0 || q.x > WX || q.z < 0.0 || q.z > LZ) { p.w = 0.0; break; }
    let c = cellOf(q.xz);
    let ground = b[c];
    let wat = h[c];
    if (q.y <= ground) {
      let sp = length(vel);
      // (under water a clump just lands: no bounce, no spatter)
      if (sp > 0.7 && v.w < 1.5 && wat <= 0.005) {
        // a hard landing: low-restitution bounce, scattered sideways (grains splash out of the impact)
        let r1 = gh(i, 11u + u32(v.w), S.time); let r2 = gh(i, 12u + u32(v.w), S.time);
        vel = vec3f(vel.x * 0.3 + (r1 - 0.5) * sp * 0.35, abs(vel.y) * 0.18, vel.z * 0.3 + (r2 - 0.5) * sp * 0.35);
        q.y = ground + 0.002;
        v.w += 1.0;
      } else {
        // settled: add this clump's volume to the sand here (in micrometres of height)
        atomicAdd(&dep[c], u32(GRAIN_VOL / (DX * DX) * 1e6));
        p.w = 0.0;
        break;
      }
    }
    // the 3 s budget is for the fall through air; under water it lasts 30 s, since a clump needs that long to
    // sink 1.8 m. A clump that runs out still leaves its sand in the column below it.
    p = vec4f(q, p.w - hs * select(1.0, 0.1, inWater));
    v = vec4f(vel, v.w);
    if (p.w <= 0.0) {
      atomicAdd(&dep[c], u32(GRAIN_VOL / (DX * DX) * 1e6));
      break;
    }
  }
  gr[i * 2u] = p; gr[i * 2u + 1u] = v;
}
`;
// adds the settled grains to the sand surface (they are dry: the sand they cover reads dry)
const grainApply = common + /* wgsl */`
@group(0) @binding(0) var<storage, read_write> dep: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read_write> sand: array<f32>;
@group(0) @binding(2) var<storage, read_write> wet: array<f32>;
@group(0) @binding(3) var<storage, read> rockTop: array<f32>;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= NX || id.y >= NZ) { return; }
  let k = id.y * NX + id.x;
  let d = atomicExchange(&dep[k], 0u);
  if (d == 0u) { return; }
  // a clump that lands on bare rock leaves no sand: added here it would be hidden inside the rock, then come
  // up through the top once the column passes rockTop. The deposit counter above is already cleared.
  if (rockTop[k] > sand[k] + 0.005) { return; }
  let add = f32(d) * 1e-6;
  sand[k] += add;
  wet[k] *= exp(-add / 0.005);
}
`;
// falling grains, drawn as tiny sunlit streaks (motion blur along their velocity), depth-tested
const grainsDraw = common + /* wgsl */`
@group(0) @binding(0) var<uniform> R: RU;
@group(0) @binding(1) var<storage, read> gr: array<vec4f>;
@group(0) @binding(2) var depthTex: texture_2d<f32>;
struct VO { @builtin(position) pos: vec4f, @location(0) q: vec2f, @location(1) dist: f32, @location(2) rnd: f32, @location(3) under: f32 };
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VO {
  var o: VO;
  let p = gr[ii * 2u]; let v = gr[ii * 2u + 1u];
  var corners = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0));
  let c = corners[vi];
  o.q = c;
  if (p.w <= 0.0) { o.pos = vec4f(2.0, 2.0, 2.0, 1.0); return o; }
  let toCam = normalize(R.camPos.xyz - p.xyz);
  let sp = length(v.xyz);
  let dir = select(R.camUp.xyz, v.xyz / max(sp, 1e-4), sp > 1e-3);
  let side = normalize(cross(dir, toCam) + vec3f(1e-5, 0.0, 0.0));
  let wp = p.xyz + side * 0.0025 * c.x + dir * (0.0025 + sp * 0.006) * c.y;
  let rel = wp - R.camPos.xyz;
  let z = dot(rel, R.camFwd.xyz);
  let tf = R.camRight.w;
  o.pos = vec4f(dot(rel, R.camRight.xyz) / (tf * R.camUp.w), dot(rel, R.camUp.xyz) / tf, 0.5 * z, max(z, 1e-3));
  o.dist = length(rel);
  o.rnd = fract(f32(ii) * 0.6180339);
  // depth below the still surface (the clean sea level is close enough for how far the light has come)
  o.under = max(R.misc3.z - p.y, 0.0);
  return o;
}
${toneLib}
@fragment fn fs(i: VO) -> @location(0) vec4f {
  let r2 = dot(i.q, i.q);
  if (r2 > 1.0) { discard; }
  let dims = vec2f(textureDimensions(depthTex));
  // (the target is the traced buffer itself: the fragment position is already in its pixels)
  let tc = vec2i(i.pos.xy);
  let dsc = textureLoad(depthTex, clamp(tc, vec2i(0), vec2i(dims) - 1), 0).r;
  if (i.dist > dsc + 0.004) { discard; }
  let L = R.sunDir.xyz;
  let sunE = R.sunCol.rgb;
  let amb = R.ambCol.rgb;
  let alb = vec3f(0.55, 0.48, 0.37) * (0.75 + 0.5 * i.rnd);
  // under water the light reaching a clump has come through the water above it, and a clump seen by a diver
  // fades into the water by distance; a submerged clump is also a thin suspension, not a solid fleck
  let inW = i.under > 0.0;
  let Tl = select(vec3f(1.0), exp(-R.misc8.xyz * i.under), inW);
  let col = alb * (sunE * (0.55 + 0.35 * sqrt(1.0 - r2)) + amb) * Tl;
  let eyeW = R.camPos.y < R.misc3.z;
  let Tv = select(1.0, exp(-(R.absorb.y + R.scatter.y) * i.dist), inW && eyeW);
  let a = (1.0 - r2 * r2) * select(0.9, 0.3, inW) * Tv;
  // linear, premultiplied, no exposure: the present pass exposes and tone-maps the whole frame
  return vec4f(col * a, a);
}
`;

const inject = simHeader + /* wgsl */`
@group(0) @binding(1) var<storage, read_write> h: array<f32>;
@group(0) @binding(2) var<storage, read_write> u: array<f32>;
@group(0) @binding(3) var<storage, read_write> w: array<f32>;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; let j = id.y;
  if (S.splash.w != 0.0 && i < NX && j < NZ) {
    let c = (vec2f(f32(i), f32(j)) + 0.5) * DX;
    let d2 = dot(c - S.splash.xy, c - S.splash.xy);
    let r2 = S.splash.z * S.splash.z;
    let idx = j * NX + i;
    if (h[idx] > 0.002 && d2 < r2 * 9.0) {
      // crater with a raised rim -> ring wave
      let g = exp(-d2 / r2);
      let rim = exp(-d2 / (r2 * 3.0));
      h[idx] = max(0.0, h[idx] + S.splash.w * (1.6 * rim - 2.2 * g));
    }
  }
  if (S.stir.z != 0.0 || S.stir.w != 0.0) {
    let r2 = S.stirR * S.stirR;
    if (i <= NX && j < NZ && i > 0u && i < NX) {
      let p = vec2f(f32(i) * DX, (f32(j) + 0.5) * DX);
      let g = exp(-dot(p - S.stir.xy, p - S.stir.xy) / r2);
      u[j * (NX + 1u) + i] += S.stir.z * g;
    }
    if (i < NX && j <= NZ && j > 0u && j < NZ) {
      let p = vec2f((f32(i) + 0.5) * DX, f32(j) * DX);
      let g = exp(-dot(p - S.stir.xy, p - S.stir.xy) / r2);
      w[j * NX + i] += S.stir.w * g;
    }
  }
}
`;

const faceLib = /* wgsl */`
fn U(i: i32, j: i32) -> f32 {
  let ii = clamp(i, 0, i32(NX)); let jj = clamp(j, 0, i32(NZ) - 1);
  return u[u32(jj) * (NX + 1u) + u32(ii)];
}
fn Wv(i: i32, j: i32) -> f32 {
  let ii = clamp(i, 0, i32(NX) - 1); let jj = clamp(j, 0, i32(NZ));
  return w[u32(jj) * NX + u32(ii)];
}
fn sampU(p: vec2f) -> f32 {
  let fp = vec2f(p.x / DX, p.y / DX - 0.5);
  let i = vec2i(floor(fp)); let t = fp - floor(fp);
  return mix(mix(U(i.x, i.y), U(i.x + 1, i.y), t.x), mix(U(i.x, i.y + 1), U(i.x + 1, i.y + 1), t.x), t.y);
}
fn sampW(p: vec2f) -> f32 {
  let fp = vec2f(p.x / DX - 0.5, p.y / DX);
  let i = vec2i(floor(fp)); let t = fp - floor(fp);
  return mix(mix(Wv(i.x, i.y), Wv(i.x + 1, i.y), t.x), mix(Wv(i.x, i.y + 1), Wv(i.x + 1, i.y + 1), t.x), t.y);
}
`;

const advect = simHeader + /* wgsl */`
@group(0) @binding(1) var<storage, read> u: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> uOut: array<f32>;
@group(0) @binding(4) var<storage, read_write> wOut: array<f32>;
${faceLib}
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; let j = id.y;
  let dt = S.dt;
  if (i <= NX && j < NZ) {
    let p = vec2f(f32(i) * DX, (f32(j) + 0.5) * DX);
    let v = vec2f(U(i32(i), i32(j)), sampW(p));
    // side walls stay closed
    uOut[j * (NX + 1u) + i] = select(sampU(p - dt * v), 0.0, i == 0u || i == NX);
  }
  if (i < NX && j <= NZ) {
    let p = vec2f((f32(i) + 0.5) * DX, f32(j) * DX);
    let v = vec2f(sampU(p), Wv(i32(i), i32(j)));
    var nw = sampW(p - dt * v);
    if (j == NZ) { nw = 0.0; }
    if (j == 0u) { nw = w[i]; }   // offshore boundary keeps its prescribed flux
    wOut[j * NX + i] = nw;
  }
}
`;

const height = simHeader + /* wgsl */`
@group(0) @binding(1) var<storage, read> h: array<f32>;
@group(0) @binding(2) var<storage, read> u: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<f32>;
@group(0) @binding(4) var<storage, read> b: array<f32>;
@group(0) @binding(5) var<storage, read_write> hOut: array<f32>;
@group(0) @binding(6) var<storage, read_write> emAvg: array<f32>;
@group(0) @binding(7) var<storage, read> rockNear: array<f32>;
// The diorama compresses La Jolla Shores' gentle, wide surf zone into a short steep beach, and a long
// swell on a steep face is in the reflective regime (Iribarren ~2.3): ~40% of the wave came back out.
// On the real beach that energy is lost to breaking over a wide surf zone. So in the nearshore band the
// seaward-travelling part of the motion (linear Riemann split, eta- = (eta' - (h/c) w) / 2) is damped
// at KOUT per second; its slow running average (wave setup, undertow) is left alone so no water drains.
fn outZone(d0: f32) -> f32 { return smoothstep(0.12, 0.35, d0) * (1.0 - smoothstep(1.2, 1.6, d0)); }
// near a rock the reflected wave is broken up and lost in the turbulence around it

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; let j = id.y;
  if (i >= NX || j >= NZ) { return; }
  let idx = j * NX + i;
  let hc = h[idx];
  let uL = select(u[j * (NX + 1u) + i], 0.0, i == 0u);
  let uR = select(u[j * (NX + 1u) + i + 1u], 0.0, i == NX - 1u);
  let hl = select(hc, h[max(idx, 1u) - 1u], i > 0u);
  let hr = select(hc, h[min(idx + 1u, NX * NZ - 1u)], i < NX - 1u);
  let fL = uL * select(hc, hl, uL > 0.0);
  let fR = uR * select(hr, hc, uR > 0.0);
  let wB = w[j * NX + i];
  let wT = select(w[(j + 1u) * NX + i], 0.0, j == NZ - 1u);
  var hb: f32;
  if (j == 0u) { hb = max(0.0, etaIn((f32(i) + 0.5) * DX, S.time, S) - b[idx]); }
  else { hb = h[idx - NX]; }
  let ht = select(hc, h[min(idx + NX, NX * NZ - 1u)], j < NZ - 1u);
  let fB = wB * select(hc, hb, wB > 0.0);
  let fT = wT * select(ht, hc, wT > 0.0);
  var src = 0.0;
  if (S.pour.z > 0.0) {   // water bucket: poured water lands in a small round patch
    let d = vec2f((f32(i) + 0.5) * DX, (f32(j) + 0.5) * DX) - S.pour.xy;
    src = S.pour.z * exp(-dot(d, d) / (S.pour.w * S.pour.w));
  }
  // Water standing on the beach above the still-water line soaks into the sand (loose beach sand
  // takes in ~1.5 mm/s), so a poured bucket or a thin swash sheet disappears into the beach.
  let soak = select(0.0, 0.0015, b[idx] > S.tide + 0.05);
  // seaward-travelling part at this cell, minus its slow average
  let d0 = S.tide - b[idx];
  var damp = 0.0;
  if (hc > 0.05 && d0 > 0.05) {
    let s = hc / sqrt(G * hc);
    let em = 0.5 * (hc + b[idx] - S.tide - s * 0.5 * (wB + wT));
    let ea = emAvg[idx] + (em - emAvg[idx]) * min(1.0, S.dt / 20.0);
    emAvg[idx] = ea;
    damp = (S.dbg.y * outZone(d0) + S.dbg.z * rockNear[idx]) * (em - ea);   // (KOUT, KOUT_ROCK)
  }
  // thin water on top of an EMERGED rock drains off it (b is the rock top there); a submerged top keeps its
  // water, or the surface over it would be drained into a divot
  let runoff = select(0.0, hc / 0.35, rockNear[idx] > 0.99 && hc < 0.05 && b[idx] > S.tide + 0.02);
  hOut[idx] = max(0.0, hc - S.dt * ((fR - fL) + (fT - fB)) / DX + S.dt * (src - soak - damp - runoff));
}
`;

const velocity = simHeader + /* wgsl */`
@group(0) @binding(1) var<storage, read> h: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> u: array<f32>;
@group(0) @binding(4) var<storage, read_write> w: array<f32>;
@group(0) @binding(5) var<storage, read> rockNear: array<f32>;
@group(0) @binding(6) var<storage, read> emAvg: array<f32>;
const EPS: f32 = 0.0001;
// The diorama compresses La Jolla Shores' gentle, wide surf zone into a short steep beach, and a long
// swell on a steep face is in the reflective regime (Iribarren ~2.3): ~40% of the wave came back out.
// On the real beach that energy is lost to breaking over a wide surf zone. So in the nearshore band the
// seaward-travelling part of the motion (linear Riemann split, eta- = (eta' - (h/c) w) / 2) is damped
// at KOUT per second; its slow running average (wave setup, undertow) is left alone so no water drains.
fn outZone(d0: f32) -> f32 { return smoothstep(0.12, 0.35, d0) * (1.0 - smoothstep(1.2, 1.6, d0)); }
// near a rock the reflected wave is broken up and lost in the turbulence around it

// Rough, porous rocks in surf don't bounce waves back cleanly: the water breaks over and around them
// and loses that energy to turbulence. Form drag acts on the rock body and on flow leaving a rock (its
// wake, and anything bouncing back off it), so a bore still runs right up to the upstream face. The
// reflected part of the motion is also absorbed in the band around each rock by KOUT_ROCK below.
const FRIC: f32 = 0.007;
fn faceVel(v0: f32, a: u32, c: u32, zdir: bool) -> f32 {
  let ha = h[a]; let hc = h[c];
  let ba = b[a]; let bc = b[c];
  let ea = ha + ba; let ec = hc + bc;
  if ((ha <= EPS && hc <= EPS) || (ha <= EPS && ec <= ba) || (hc <= EPS && ea <= bc)) { return 0.0; }
  var v = v0 - G * S.dt / DX * (ec - ea);
  let hf = max(0.5 * (ha + hc), 0.003);
  v /= (1.0 + S.dt * FRIC * abs(v) / hf);
  // Surf-zone breaking dissipation. Shallow water has no breaking, so a broken wave keeps travelling
  // as a bore far taller than real whitewater. Real inner-surf height saturates near GAMB x still-water
  // depth; crest water above that loses momentum, so the bore decays as it runs in. Fades out where the
  // still depth is near zero, so swash run-up is untouched.
  let d0 = S.tide - 0.5 * (ba + bc);
  let over = max(0.5 * (ea + ec) - S.tide - S.dbg2.x * max(d0, 0.0), 0.0);   // (GAMB)
  v /= (1.0 + S.dt * S.dbg2.y * smoothstep(0.03, 0.2, d0) * over / max(d0, 0.05));   // (KBRK)
  // Quadratic form drag, so slow flow is left alone. This kernel has no rock positions, but rockNear rises
  // towards the nearest rock (1 on the body, 0 at 60 cm), so along this face the flow leaves the rock when
  // rockNear falls in the direction of v. 2.5 DX is the steepest change of rockNear across one face.
  // KROCK / 30 is the bluff-body coefficient (0.6 at the default 18). The depth is floored at 15 cm because
  // in water shallower than the rock the frontal area shrinks with the depth, so a thin sheet must not stall.
  let rn = max(rockNear[a], rockNear[c]);
  if (rn > 0.0) {
    let rockBody = smoothstep(0.97, 1.0, min(rockNear[a], rockNear[c]));
    let rockWake = rn * smoothstep(0.0, 0.3, sign(v) * (rockNear[a] - rockNear[c]) / (2.5 * DX));
    v /= (1.0 + S.dt * (S.dbg.w / 30.0) * (rockBody + 3.0 * rockWake) * abs(v) / max(hf, 0.15));   // (KROCK)
  }
  // nearshore: the velocity half of damping the seaward-travelling wave (see KOUT)
  if (zdir && min(ha, hc) > 0.05 && d0 > 0.05) {
    let hm = 0.5 * (ha + hc);
    let s = hm / sqrt(G * hm);
    let em = 0.5 * (0.5 * (ea + ec) - S.tide - s * v) - 0.5 * (emAvg[a] + emAvg[c]);
    v += S.dt * (S.dbg.y * outZone(d0) + S.dbg.z * max(rockNear[a], rockNear[c])) * em / s;   // (KOUT, KOUT_ROCK)
  }
  let vmax = 0.25 * DX / S.dt;
  return clamp(v, -vmax, vmax);
}
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; let j = id.y;
  if (i <= NX && j < NZ) {
    let k = j * (NX + 1u) + i;
    if (i == 0u || i == NX) { u[k] = 0.0; }
    else { u[k] = faceVel(u[k], j * NX + i - 1u, j * NX + i, false); }
  }
  if (i < NX && j <= NZ) {
    let k = j * NX + i;
    if (j == NZ) { w[k] = 0.0; }
    else if (j == 0u) {
      // generating + absorbing boundary (incoming characteristic)
      // perturbations are measured about the current tide level, so a still sea at any tide has zero flux
      let c = i;
      let d0 = max(S.tide - b[c], 0.05);
      let e0 = h[c] + b[c];
      let vmax = 0.25 * DX / S.dt;
      w[k] = clamp(sqrt(G / d0) * (2.0 * etaIn((f32(i) + 0.5) * DX, S.time, S) - e0 - S.tide), -vmax, vmax);
    } else {
      w[k] = faceVel(w[k], (j - 1u) * NX + i, j * NX + i, true);
    }
  }
}
`;

const cellVel = common + /* wgsl */`
@group(0) @binding(0) var<storage, read> u: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> velC: array<vec2f>;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= NX || id.y >= NZ) { return; }
  let i = id.x; let j = id.y;
  let ku = j * (NX + 1u) + i;
  let kw = j * NX + i;
  velC[j * NX + i] = vec2f(0.5 * (u[ku] + u[ku + 1u]), 0.5 * (w[kw] + w[kw + NX]));
}
`;

const cellLib = /* wgsl */`
fn cidx(i: i32, j: i32) -> u32 {
  return u32(clamp(j, 0, i32(NZ) - 1)) * NX + u32(clamp(i, 0, i32(NX) - 1));
}
`;

// Foam (advected density + breaking sources), wet-sand memory, flow-map texture coordinates.
const foam = simHeader + /* wgsl */`
@group(0) @binding(1) var<storage, read> h: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read> velC: array<vec2f>;
@group(0) @binding(4) var<storage, read> foamIn: array<f32>;
@group(0) @binding(5) var<storage, read_write> foamOut: array<f32>;
@group(0) @binding(6) var<storage, read> landing: array<u32>;
@group(0) @binding(7) var<storage, read> uvIn: array<vec4f>;
@group(0) @binding(8) var<storage, read_write> uvOut: array<vec4f>;
${cellLib}
fn sampF(p: vec2f) -> f32 {
  let fp = p / DX - 0.5;
  let i = vec2i(floor(fp)); let t = fp - floor(fp);
  return mix(mix(foamIn[cidx(i.x, i.y)], foamIn[cidx(i.x + 1, i.y)], t.x),
             mix(foamIn[cidx(i.x, i.y + 1)], foamIn[cidx(i.x + 1, i.y + 1)], t.x), t.y);
}
fn sampUV(p: vec2f) -> vec4f {
  let fp = p / DX - 0.5;
  let i = vec2i(floor(fp)); let t = fp - floor(fp);
  return mix(mix(uvIn[cidx(i.x, i.y)], uvIn[cidx(i.x + 1, i.y)], t.x),
             mix(uvIn[cidx(i.x, i.y + 1)], uvIn[cidx(i.x + 1, i.y + 1)], t.x), t.y);
}
fn etaAt(i: i32, j: i32, fallback: f32) -> f32 {
  let k = cidx(i, j);
  return select(fallback, h[k] + b[k], h[k] > 0.001);
}
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= NX || id.y >= NZ) { return; }
  let i = i32(id.x); let j = i32(id.y);
  let idx = id.y * NX + id.x;
  let c = (vec2f(id.xy) + 0.5) * DX;
  let hc = h[idx];
  let vel = velC[idx];
  let dt = S.frameDt;
  let back = c - dt * vel;
  var F = sampF(back);
  var uv = sampUV(back);

  let e = hc + b[idx];
  let gx = (etaAt(i + 1, j, e) - etaAt(i - 1, j, e)) / (2.0 * DX);
  let gz = (etaAt(i, j + 1, e) - etaAt(i, j - 1, e)) / (2.0 * DX);
  let steep = length(vec2f(gx, gz));
  let div = (velC[cidx(i + 1, j)].x - velC[cidx(i - 1, j)].x + velC[cidx(i, j + 1)].y - velC[cidx(i, j - 1)].y) / (2.0 * DX);
  let bgx = (b[cidx(i + 1, j)] - b[cidx(i - 1, j)]) / (2.0 * DX);
  let bgz = (b[cidx(i, j + 1)] - b[cidx(i, j - 1)]) / (2.0 * DX);
  let bgrad = length(vec2f(bgx, bgz));
  let speed = length(vel);
  let fr = speed / sqrt(G * max(hc, 0.01));
  let isWet = hc > 0.002;
  var gen = 0.0;
  if (isWet) {
    gen += smoothstep(0.22, 0.55, steep) * 2.0;
    gen += smoothstep(0.7, 1.2, fr) * clamp(-div * 1.0, 0.0, 3.0);
    // (only rocks and dug holes have a bed this steep. At full strength this ringed every rock in saturated foam,
    // a flat white collar whenever a wave wrapped it; water over a rock only whitens where it really tumbles)
    gen += smoothstep(0.3, 1.0, bgrad) * smoothstep(0.6, 1.4, speed) * 0.3;
    gen += smoothstep(0.04, 0.0, hc) * smoothstep(0.5, 1.2, speed) * 0.5;
  }
  // saturating source: already-foamy water gains less
  F += gen * S.foamAmt * dt * 1.4 * (1.0 - 0.6 * clamp(F, 0.0, 1.0));
  // spray that rained back onto the water this frame
  F += f32(landing[idx]) * 0.02 * S.foamAmt * select(0.0, 1.0, isWet);
  // Decay split by state. Foam the sheet leaves behind on the sand (the cell drained under it) keeps
  // its lace for several seconds before the bubbles burst, so every uprush strands a line on the beach
  // and the next sheet lifts it again. Nothing else feeds a dry cell (generation and spray landing are
  // gated on isWet, and dry faces carry zero velocity, so the foam sits where the water left it), so a
  // dry cell with foam is always freshly drained sand and needs no wet-memory read. In thin swash
  // water foam lasts a few seconds, in deeper water a little longer, as before.
  let tau = select(8.0, mix(2.0, 3.5, smoothstep(0.01, 0.12, hc)), isWet);
  F *= exp(-dt / tau);
  if (id.y == 0u) { F = 0.0; }
  foamOut[idx] = clamp(F, 0.0, 2.0);

  let period = 3.0;
  let pA = fract(S.time / period);
  let pB = fract(S.time / period + 0.5);
  if (pA < dt / period) { uv = vec4f(c, uv.zw); }
  if (pB < dt / period) { uv = vec4f(uv.xy, c); }
  uvOut[idx] = uv;
}
`;

// Packs simulation state into filterable textures for rendering.
const pack = common + /* wgsl */`
@group(0) @binding(0) var<storage, read> h: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read> sand: array<f32>;
@group(0) @binding(3) var<storage, read> foamB: array<f32>;
@group(0) @binding(4) var<storage, read_write> wet: array<f32>;
@group(0) @binding(5) var<storage, read> velC: array<vec2f>;
@group(0) @binding(6) var<storage, read> uv: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> pk: array<vec4f>;
@group(0) @binding(8) var flowTex: texture_storage_2d<rgba32float, write>;
@group(0) @binding(9) var velTex: texture_storage_2d<rgba32float, write>;
@group(0) @binding(10) var<uniform> S: Sim;
@group(0) @binding(11) var<storage, read> rockNear: array<f32>;
${cellLib}
const EW: f32 = 0.0005;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= NX || id.y >= NZ) { return; }
  let i = i32(id.x); let j = i32(id.y);
  let idx = id.y * NX + id.x;
  let hc = h[idx];
  let sc = sand[idx];
  var eta = hc + b[idx];
  if (hc > EW) {
    // round off 1-2 cell shock fronts for rendering (5x5 Gaussian over wet cells)
    var sw = 0.0; var se = 0.0;
    for (var dj = -2; dj <= 2; dj++) {
      for (var di = -2; di <= 2; di++) {
        let k = cidx(i + di, j + dj);
        if (h[k] > EW) {
          let wgt = exp(-f32(di * di + dj * dj) * 0.35);
          sw += wgt; se += wgt * (h[k] + b[k]);
        }
      }
    }
    eta = max(se / sw, b[idx] + hc * 0.5);
  }
  if (hc <= EW) {
    var sum = 0.0; var cnt = 0.0;
    for (var dj = -1; dj <= 1; dj++) {
      for (var di = -1; di <= 1; di++) {
        let k = cidx(i + di, j + dj);
        if (h[k] > EW) { sum += h[k] + b[k]; cnt += 1.0; }
      }
    }
    eta = select(sc - 0.03, sum / max(cnt, 1.0) - 0.004, cnt > 0.0);
  }
  // A rock's footprint: the drawn surface continues through the rock at the level of the water round it
  // (the wet cells within 10 cm, else the still-water level), so it is hidden inside the rock and, where the
  // rock's underside leaves a gap, is simply the water level. (Lifting it to the rock top raised a skirt of
  // surface that showed under the rock's bulge as a chrome band; the dry-cell rule's sand - 3 cm dug a
  // trench round the base.)
  if (rockNear[idx] > 0.99 && hc <= EW) {
    var s9 = 0.0; var c9 = 0.0;
    for (var dj = -4; dj <= 4; dj++) {
      for (var di = -4; di <= 4; di++) {
        let k = cidx(i + di, j + dj);
        if (h[k] > EW && rockNear[k] < 0.99) { let wgt = exp(-f32(di * di + dj * dj) * 0.15); s9 += wgt; c9 += wgt * (h[k] + b[k]); }
      }
    }
    eta = select(S.tide, c9 / s9, s9 > 0.0);
  }
  let v = velC[idx];
  // wide-stencil surface gradient (2 cells) so bore fronts register as a single breaking face
  let gx = (h[cidx(i + 2, j)] + b[cidx(i + 2, j)] - h[cidx(i - 2, j)] - b[cidx(i - 2, j)]) / (4.0 * DX);
  let gz = (h[cidx(i, j + 2)] + b[cidx(i, j + 2)] - h[cidx(i, j - 2)] - b[cidx(i, j - 2)]) / (4.0 * DX);
  let g = vec2f(gx, gz);
  let gl = length(g);
  let bg = length(vec2f(b[cidx(i + 1, j)] - b[cidx(i - 1, j)], b[cidx(i, j + 1)] - b[cidx(i, j - 1)])) / (2.0 * DX);
  let speed = length(v);
  // A breaking front: steep face, water moving toward the low side, enough depth to throw a lip.
  var spray = 0.0;
  var jet = v;
  var up = 0.5;
  if (hc > 0.015 && gl > 1e-4) {
    let dir = -g / gl;
    let front = smoothstep(0.0, 0.25, dot(v, dir));
    let c = sqrt(G * max(hc, 0.02));
    let brk = smoothstep(0.25, 0.9, gl) * front * smoothstep(0.015, 0.08, hc);
    spray = brk * (1.0 + 3.0 * smoothstep(0.08, 0.4, hc)) * 2.2;
    jet = mix(v, dir * c * 1.15 + v * 0.35, brk);
    up = 0.4 + 2.4 * brk * smoothstep(0.03, 0.35, hc);
    // rocks deflect fast water upward
    let rs = smoothstep(0.3, 1.0, bg) * smoothstep(0.4, 1.4, speed);
    spray += rs * 1.8;
    up = max(up, 0.8 + 2.2 * rs * min(speed, 2.5) * 0.5);
  }
  // sand stays dark while water stands or has soaked in, then dries: the swash zone within ~35 s,
  // soaked patches on the upper beach over ~2 minutes as they evaporate in the sun
  let dryT = select(35.0, 120.0, b[idx] > S.tide + 0.05);
  // Once the film has gone the pores stay damp: half an hour low on the beach near the water table, ten minutes
  // up on the berm. The film's small constant term lets it reach the end of its stage in finite time.
  let dampT = mix(1800.0, 600.0, smoothstep(S.tide + 0.6, S.tide + 1.2, b[idx]));
  let s0 = wet[idx];
  var s1 = s0 * exp(-S.frameDt / dampT);
  if (s0 > WET_D) {
    let filmNext = (s0 - WET_D) / (1.0 - WET_D) * exp(-S.frameDt / dryT) - 0.001 * S.frameDt;
    s1 = WET_D + (1.0 - WET_D) * max(filmNext, 0.0);
  }
  wet[idx] = select(s1, 1.0, hc > 0.003);

  // (no foam inside a rock's footprint: the drawn surface there is a hidden skirt, and foam stranded on it showed
  // as a hard white collar round the rock's base)
  pk[idx] = vec4f(eta, hc, select(foamB[idx], 0.0, rockNear[idx] > 0.99 && hc <= EW), wet[idx]);
  textureStore(flowTex, vec2i(id.xy), uv[idx]);
  textureStore(velTex, vec2i(id.xy), vec4f(jet, spray * S.sprayAmt, up));
}
`;

// Render-only roller: a shallow-water bore is a 1-2 cell vertical step, which ray traces as a glassy wall.
// A separable cone dilation (L1 cone, max slope RSL) of the wet surface turns any step into a sloped,
// foam-covered roller face. The simulation state is untouched.
const rollerLib = /* wgsl */`
const RSL: f32 = 0.75;
const RD: i32 = 48;
const EWR: f32 = 0.0005;
// hyperbolic cone: round on top (radius ~RR0), slope RSL further out, so spikes become rounded
// rollers instead of pyramids
const RR0: f32 = 0.14;
fn coneDrop(d: f32) -> f32 { return RSL * (sqrt(d * d + RR0 * RR0) - RR0); }
`;
const dilateX = common + cellLib + rollerLib + /* wgsl */`
@group(0) @binding(0) var<storage, read> pk: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> tmp: array<f32>;
fn src(i: i32, j: i32) -> f32 {
  let p = pk[cidx(i, j)];
  return select(-1e3, p.x, p.y > EWR && i >= 0 && i < i32(NX));
}
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= NX || id.y >= NZ) { return; }
  let i = i32(id.x); let j = i32(id.y);
  var m = src(i, j);
  for (var d = 1; d <= RD; d++) {
    let s = coneDrop(f32(d) * DX);
    m = max(m, max(src(i - d, j), src(i + d, j)) - s);
  }
  tmp[id.y * NX + id.x] = m;
}
`;
const dilateZ = common + cellLib + rollerLib + /* wgsl */`
@group(0) @binding(0) var<storage, read> tmp: array<f32>;
@group(0) @binding(1) var<storage, read> pk: array<vec4f>;
@group(0) @binding(2) var renderTex: texture_storage_2d<rgba32float, write>;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= NX || id.y >= NZ) { return; }
  let i = i32(id.x); let j = i32(id.y);
  var m = -1e3;
  for (var d = -RD; d <= RD; d++) {
    let jj = j + d;
    if (jj < 0 || jj >= i32(NZ)) { continue; }
    m = max(m, tmp[cidx(i, jj)] - coneDrop(f32(abs(d)) * DX));
  }
  let p = pk[id.y * NX + id.x];
  let e = max(p.x, m);
  let roller = e - p.x;
  let foam = p.z + smoothstep(0.0, 0.08, roller) * 1.3;
  textureStore(renderTex, vec2i(id.xy), vec4f(e, p.y, foam, p.w));
}
`;

// ---------------------------------------------------------------- plunging breakers (barrels)
// Per beach column (x), find shoreward-moving steep fronts, classify with the Iribarren number,
// track up to 2 breakers per column across frames and run each through a lifecycle:
//   throw (lip flies for tf = 1.55*sqrt(H/g), Erinin et al. 2023) -> hold (tube stands) -> collapse.
// State per column: 4 x vec4  [slot0: (zc, yc, yt, age), (H0, c, alive, spent), slot1: same]
// alive: 0 = free slot, 1 = tracked, 1 + n = coasting through n missed detections (see BRK_GRACE).
const brkScan = common + /* wgsl */`
@group(0) @binding(0) var<uniform> S: Sim;
@group(0) @binding(1) var<storage, read> h: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<f32>;
@group(0) @binding(4) var<storage, read_write> st: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> outB: array<vec4f>;
const MAXC: i32 = 6;
// Consecutive missed detections a tracked breaker coasts through before its slot is freed.
const BRK_GRACE: f32 = 4.0;
fn E(i: u32, j: i32) -> f32 {
  let k = u32(clamp(j, 0, i32(NZ) - 1)) * NX + i;
  return h[k] + b[k];
}
fn H(i: u32, j: i32) -> f32 { return h[u32(clamp(j, 0, i32(NZ) - 1)) * NX + i]; }
fn B(i: u32, j: i32) -> f32 { return b[u32(clamp(j, 0, i32(NZ) - 1)) * NX + i]; }
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= NX) { return; }
  let dt = S.frameDt;
  // ---- find candidate fronts along the column
  var cz: array<f32, 6>; var cyc: array<f32, 6>; var cyt: array<f32, 6>; var cH: array<f32, 6>;
  var cplunge: array<f32, 6>; var cdep: array<f32, 6>;
  var nc = 0;
  let thr = 0.28;
  var inSeg = false; var segMax = 0.0; var jm = 0;
  let L0 = G * S.swellT * S.swellT / (2.0 * PI);
  for (var j = 4; j < i32(NZ) - 6; j += 2) {
    let wetj = H(i, j) > 0.03;
    let slope = (E(i, j - 1) - E(i, j + 2)) / (3.0 * DX);
    if (inSeg) {
      if (slope > segMax) { segMax = slope; jm = j; }
      if (slope < thr * 0.6 || !wetj || j >= i32(NZ) - 8) {
        inSeg = false;
        // crest behind the front, trough ahead of it
        var yc = -1e3; var jc = jm;
        for (var jj = jm; jj >= max(jm - 80, 0); jj--) {
          if (H(i, jj) > 0.03) { let e = E(i, jj); if (e > yc) { yc = e; jc = jj; } }
        }
        var yt = 1e3;
        for (var jj = jm; jj <= min(jm + 60, i32(NZ) - 1); jj++) {
          if (H(i, jj) > 0.01) { yt = min(yt, E(i, jj)); }
        }
        let hh = yc - yt;
        let wv = w[u32(jm) * NX + i];
        let dep = yc - B(i, jc);
        if (hh > 0.12 && hh < 2.0 && wv > 0.05 && dep > 0.15 && f32(jc) * DX > 1.5 && nc < MAXC) {
          let tanb = max((B(i, jm + 24) - B(i, jm - 24)) / (48.0 * DX), 0.0);
          let xi = tanb / sqrt(hh / L0);
          cz[nc] = (f32(jc) + 0.5) * DX; cyc[nc] = yc; cyt[nc] = yt; cH[nc] = hh;
          cplunge[nc] = select(0.0, 1.0, xi > 0.45); cdep[nc] = dep;
          nc++;
        }
      }
    } else if (slope > thr && wetj) {
      inSeg = true; segMax = slope; jm = j;
    }
  }
  // ---- match existing breakers, spawn new ones
  var taken: array<bool, 6>;
  for (var s = 0u; s < 2u; s++) {
    let a = st[i * 4u + s * 2u];
    var m = st[i * 4u + s * 2u + 1u];
    if (m.z < 0.5) { continue; }
    let pred = a.x + m.y * dt;
    var best = -1; var bd = 0.45;
    for (var k = 0; k < nc; k++) {
      let d = abs(cz[k] - pred);
      if (!taken[k] && d < bd) { bd = d; best = k; }
    }
    if (best >= 0) {
      taken[best] = true;
      st[i * 4u + s * 2u] = vec4f(cz[best], cyc[best], cyt[best], a.w + dt);
      m.y = sqrt(G * max(cdep[best], 0.1));
      m.z = 1.0;
      st[i * 4u + s * 2u + 1u] = m;
    } else {
      // Missed this frame: coast at the predicted speed and keep ageing, so a detection dropout
      // does not free the slot and respawn the same wave at age 0 (a collapsed tube re-throwing its lip).
      if (m.z < 1.0 + BRK_GRACE) {
        m.z += 1.0;
        st[i * 4u + s * 2u] = vec4f(pred, a.y, a.z, a.w + dt);
        st[i * 4u + s * 2u + 1u] = m;
      } else {
        st[i * 4u + s * 2u + 1u] = vec4f(0.0);
      }
    }
  }
  for (var k = 0; k < nc; k++) {
    if (taken[k] || cplunge[k] < 0.5) { continue; }
    for (var s = 0u; s < 2u; s++) {
      if (st[i * 4u + s * 2u + 1u].z < 0.5) {
        st[i * 4u + s * 2u] = vec4f(cz[k], cyc[k], cyt[k], 0.0);
        st[i * 4u + s * 2u + 1u] = vec4f(cH[k], sqrt(G * max(cdep[k], 0.1)), 1.0, 0.0);
        break;
      }
    }
  }
  // ---- lifecycle -> render parameters
  for (var s = 0u; s < 2u; s++) {
    let a = st[i * 4u + s * 2u];
    var m = st[i * 4u + s * 2u + 1u];
    let H0 = max(m.x, 0.05);
    let tf = 1.55 * sqrt(H0 / G);
    let thold = tf * 1.6 + 0.25;
    let tcol = 0.45;
    let age = a.w;
    if (m.z > 0.5 && age > tf + thold + tcol) { m.w = 1.0; st[i * 4u + s * 2u + 1u] = m; }
    let prog = clamp(age / tf, 0.0, 1.0);
    let size = select(0.0, 1.0 - smoothstep(tf + thold, tf + thold + tcol, age), m.z > 0.5 && m.w < 0.5) * step(0.01, S.barrel);
    // lip reach: jet leaves ~1.5c, crest moves at c -> relative 0.5c over the fall time sqrt(2H/g)
    let R = 0.5 * m.y * sqrt(2.0 * H0 / G) * S.barrel + 0.1;
    outB[i * 4u + s * 2u] = vec4f(a.x, a.y, a.z, prog);
    outB[i * 4u + s * 2u + 1u] = vec4f(R, size, H0, age);
  }
}
`;
// Smooths breaker geometry along the crest (x) so lips peel cleanly instead of stepping per column.
const brkSmooth = common + /* wgsl */`
@group(0) @binding(0) var<storage, read> inB: array<vec4f>;
@group(0) @binding(1) var brkTex: texture_storage_2d<rgba32float, write>;
const RADX: i32 = 14;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = i32(id.x);
  if (i >= i32(NX)) { return; }
  for (var s = 0; s < 2; s++) {
    var a0 = inB[u32(i) * 4u + u32(s) * 2u];
    let m0 = inB[u32(i) * 4u + u32(s) * 2u + 1u];
    // a column the detector missed borrows the nearest detected neighbour as its reference, so
    // a breaking section renders as one continuous tube instead of separate slats
    var found = m0.y > 0.0;
    for (var d = 1; d <= RADX && !found; d++) {
      for (var sg = -1; sg <= 1 && !found; sg += 2) {
        let ii = i + d * sg;
        if (ii < 0 || ii >= i32(NX)) { continue; }
        for (var s2 = 0; s2 < 2; s2++) {
          let m = inB[u32(ii) * 4u + u32(s2) * 2u + 1u];
          if (m.y > 0.0) { a0 = inB[u32(ii) * 4u + u32(s2) * 2u]; found = true; break; }
        }
      }
    }
    var sa = vec4f(0.0); var sm = vec4f(0.0); var sw = 0.0; var hits = 0.0; var cnt = 0.0;
    for (var d = -RADX; d <= RADX; d++) {
      let ii = i + d;
      cnt += 1.0;
      if (ii < 0 || ii >= i32(NX)) { continue; }
      // the same breaker may sit in either slot of the neighbour column
      for (var s2 = 0; s2 < 2; s2++) {
        let a = inB[u32(ii) * 4u + u32(s2) * 2u];
        let m = inB[u32(ii) * 4u + u32(s2) * 2u + 1u];
        if (m.y > 0.0 && abs(a.x - a0.x) < 0.4) {
          let wgt = exp(-f32(d * d) / 60.0);
          sa += a * wgt; sm += m * wgt; sw += wgt;
          hits += 1.0;
          break;
        }
      }
    }
    var A = a0; var M = vec4f(m0.x, 0.0, m0.z, m0.w);
    if (found && sw > 0.0) {
      A = sa / sw; M = sm / sw;
      // taper toward the ends of the breaking section; sparse, isolated detections fade out entirely
      M.y = M.y * smoothstep(0.3, 0.65, hits / cnt);
      // small surf spills; only big faces (rogue waves, big swell) throw a real tube
      M.y = M.y * smoothstep(0.9, 1.3, A.y - A.z);
    }
    textureStore(brkTex, vec2i(i, s * 2), A);
    textureStore(brkTex, vec2i(i, s * 2 + 1), M);
  }
}
`;

// ---------------------------------------------------------------- audio analysis
// Summarises what is happening into 4 x-zones x 8 metrics for the sound engine (read back ~10 Hz).
//  0 breaking intensity  1 foam  2 swash speed  3 backwash speed  4 wet beach area
//  5 deep-water motion   6 active barrel volume  7 lip landing impulse
const audioStats = common + /* wgsl */`
@group(0) @binding(0) var<storage, read> h: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read> velC: array<vec2f>;
@group(0) @binding(3) var<storage, read> foamB: array<f32>;
@group(0) @binding(4) var<storage, read> brk: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> stats: array<atomic<u32>>;
const NB: u32 = 4u;
const NM: u32 = 8u;
var<workgroup> wsum: array<atomic<u32>, 32>;
fn addm(bin: u32, m: u32, v: f32) { if (v >= 1.0) { atomicAdd(&wsum[bin * NM + m], u32(v)); } }
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li < 32u) { atomicStore(&wsum[li], 0u); }
  workgroupBarrier();
  let i = gid.x * 2u; let j = gid.y * 2u;
  if (i < NX && j < NZ) {
    let k = j * NX + i;
    let bin = min(i * NB / NX, NB - 1u);
    let hc = h[k];
    if (hc > 0.003) {
      let v = velC[k];
      let sp = length(v);
      let kx = j * NX + min(i + 2u, NX - 1u);
      let kz = min(j + 2u, NZ - 1u) * NX + i;
      let e = hc + b[k];
      let steep = length(vec2f(h[kx] + b[kx] - e, h[kz] + b[kz] - e)) / (2.0 * DX);
      addm(bin, 0u, smoothstep(0.3, 1.0, steep) * smoothstep(0.2, 1.2, sp) * min(hc * 4.0, 1.0) * 100.0);
      addm(bin, 1u, clamp(foamB[k], 0.0, 2.0) * 10.0);
      if (hc < 0.08) {
        addm(bin, 2u, sp * 100.0);
        if (v.y < 0.0) { addm(bin, 3u, sp * 100.0); }
      }
      if (f32(j) * DX > LZ * 0.66) { addm(bin, 4u, 1.0); }
      if (hc > 0.6) { addm(bin, 5u, sp * 10.0); }
    }
  }
  if (gid.y == 0u) {
    for (var c = gid.x * 2u; c < min(gid.x * 2u + 2u, NX); c++) {
      let bin = min(c * NB / NX, NB - 1u);
      for (var s = 0u; s < 2u; s++) {
        let m = brk[c * 4u + s * 2u + 1u];
        if (m.y > 0.05) {
          addm(bin, 6u, m.y * m.z * 100.0);
          let tf = 1.55 * sqrt(max(m.z, 0.05) / G);
          if (m.w > tf && m.w < tf + 0.2) { addm(bin, 7u, m.z * 1000.0); }
        }
      }
    }
  }
  workgroupBarrier();
  if (li < 32u) {
    let v = atomicLoad(&wsum[li]);
    if (v > 0u) { atomicAdd(&stats[li], v); }
  }
}
`;

// ---------------------------------------------------------------- caustics (photon splatting)
// ---------------------------------------------------------------- wind ripples for the caustics (FFT)
// Focusing goes with wave curvature (a k^2), so a sum of a few sines lets its steepest components draw a
// lattice: caustics that look tiled. Real ripples are thousands of random waves: two 256^2 FFT tiles of
// a wind-wave saturation spectrum (k^-4, 3 cm to 1 m, cos^8 spread about the wind; Tessendorf's method),
// 2.00 m and 3.236 m across (the golden ratio) with the second turned 33 deg, half the variance each:
// their sum has no common period. The initial spectra come from the CPU (main.js rippleSpectrum); each
// frame the waves advance (deep-water dispersion with capillarity), slopes come out of one complex
// inverse FFT per tile (i kx h + i (i kz h) -> slope x + i slope z), rows then columns.
const rippleLib = /* wgsl */`
var<workgroup> wb: array<vec2f, 256>;
fn cmul(a: vec2f, b: vec2f) -> vec2f { return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
fn brev8(i: u32) -> u32 { return reverseBits(i) >> 24u; }
// inverse FFT of the 256 values in wb, stored in bit-reversed order (radix 2, in place)
fn ifft256(i: u32) {
  for (var st = 1u; st <= 8u; st++) {
    workgroupBarrier();
    let size = 1u << st; let hs = size >> 1u;
    if (i < 128u) {
      let a = (i / hs) * size + (i % hs); let b = a + hs;
      let ang = 6.2831853 * f32(i % hs) / f32(size);
      let t = cmul(vec2f(cos(ang), sin(ang)), wb[b]);
      let xa = wb[a];
      wb[a] = xa + t; wb[b] = xa - t;
    }
  }
  workgroupBarrier();
}
`;
const rippleRows = common + rippleLib + /* wgsl */`
@group(0) @binding(0) var<uniform> R: RU;
@group(0) @binding(1) var<storage, read> h0: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> rf: array<vec2f>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3u, @builtin(workgroup_id) wid: vec3u) {
  let n = lid.x; let m = wid.x; let tile = wid.y;
  let lt = select(2.0, 3.2361, tile == 1u);
  let kx = 6.2831853 * (f32(n) - 128.0) / lt; let kz = 6.2831853 * (f32(m) - 128.0) / lt;
  let k = sqrt(kx * kx + kz * kz);
  let w = sqrt(9.81 * k + 7.3e-5 * k * k * k);
  let idx = tile * 65536u + m * 256u + n;
  let hh = h0[idx];
  let e = vec2f(cos(w * R.camPos.w), sin(w * R.camPos.w));
  let h = cmul(hh.xy, e) + cmul(hh.zw, vec2f(e.x, -e.y));   // h0(k) e^iwt + conj(h0(-k)) e^-iwt
  wb[brev8(n)] = vec2f(-kx * h.y, kx * h.x) + vec2f(-kz * h.x, -kz * h.y);
  ifft256(n);
  rf[idx] = wb[n];
}
`;
const rippleCols = rippleLib + /* wgsl */`
@group(0) @binding(0) var<storage, read> rf: array<vec2f>;
@group(0) @binding(1) var ripA: texture_storage_2d<rg32float, write>;
@group(0) @binding(2) var ripB: texture_storage_2d<rg32float, write>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3u, @builtin(workgroup_id) wid: vec3u) {
  let m = lid.x; let n = wid.x; let tile = wid.y;
  wb[brev8(m)] = rf[tile * 65536u + m * 256u + n];
  ifft256(m);
  // (the spectrum is stored centred: k index - 128, which flips every other sample)
  let g = wb[m] * select(1.0, -1.0, ((n + m) & 1u) == 1u);
  if (tile == 0u) { textureStore(ripA, vec2i(i32(n), i32(m)), vec4f(g, 0.0, 0.0)); }
  else { textureStore(ripB, vec2i(i32(n), i32(m)), vec4f(g, 0.0, 0.0)); }
}
`;

// the cloud field and the shadow it casts on the ground (shared by the tracer and the caustic photons)
// Sea fog. Advection fog: moist air chilled over the cold California Current and carried ashore by the same
// west-northwest sea breeze that moves the clouds. The bank is a slab of droplets with a lumpy front and top, moving
// along that wind. fogFront says how far inside the bank a point is.
const fogLib = /* wgsl */`
const FOG_W = vec2f(-0.371391, 0.928477);   // toward the land: (+x north, +z east), wind from about 292 degrees
fn fogFront(xz: vec2f) -> f32 {
  if (R.fog.w <= 0.0) { return 0.0; }
  let a = dot(xz, vec2f(FOG_W.y, -FOG_W.x));
  let s = dot(xz, FOG_W) - R.fog.x + 22.0 * sin(a * 0.017 + 1.7) + 11.0 * sin(a * 0.043 + R.fog2.y * 0.02 + 4.1);
  return smoothstep(25.0, -35.0, s);
}
// The light a droplet at height y sends toward the eye. Sunlight fades along its own slant path down through the bank (Beer's law).
// What it loses is not gone: droplets scatter almost without absorbing, strongly forward, and each further scattering widens the
// lobe, so with depth the tight glow round the sun spreads until the whole fog is one soft bright white (the two-stream term).
fn fogPhase(c: f32, g: f32) -> f32 { let g2 = g * g; return (1.0 - g2) / (12.566371 * pow(max(1.0 + g2 - 2.0 * g * c, 1e-4), 1.5)); }
fn fogLightAt(rd: vec3f, y: f32) -> vec3f {
  let L = R.sunTrue.xyz;
  let sy = max(L.y, 0.05);
  let tauS = R.fog.y * max(R.fog.z - y, 0.0) / sy;
  let g = 0.85 * exp(-0.22 * tauS);
  let direct = exp(-tauS) * 3.14159 * fogPhase(dot(rd, L), g);
  let diffuse = 0.95 / (1.0 + 0.11 * R.fog.y * max(R.fog.z - y, 0.0));
  let sun = R.sunCol.rgb * smoothstep(-0.02, 0.03, L.y);
  // the blue sky above the bank, independent of the fog below it (reading it from the fogged map would feed the fog's own colour back)
  let sky = R.sunCol.w * vec3f(0.85, 0.95, 1.1) * (0.035 + 0.16 * max(L.y, 0.0)) * smoothstep(-0.12, 0.02, L.y) + R.ambCol.rgb * 0.15;
  return sun * (min(direct, 7.0) + diffuse * max(L.y + 0.06, 0.06)) + sky + vec3f(0.0015, 0.002, 0.003);
}
// what the sky map holds (reflections, the view up through the water): the sky seen through the slab overhead
fn fogSky(rd: vec3f, c: vec3f) -> vec3f {
  if (R.fog.w <= 0.0) { return c; }
  let f = fogFront(R.camPos.xz + rd.xz / (abs(rd.y) + 0.12) * 30.0);
  let path = min(max(R.fog.z - R.fog2.z, 1.0) / max(rd.y, 0.04), 400.0);
  return mix(c, fogLightAt(rd, R.fog.z * 0.3), 1.0 - exp(-R.fog.y * f * path));
}
`;
const cloudLib = /* wgsl */`
${fogLib}
const CLOUD_H: f32 = 1500.0;
// Sunlight reaching ground point g. The cloud layer is 1.5 km up, so a true projection of the sky's cloud field
// would shade the whole diorama at once or not at all; the ground gets its own field of cumulus footprints at a
// scale where a view holds sun and shade together (blobs ten to twenty metres across), drifting at wind speed.
// Each octave of the value noise is turned 37 degrees from the last, so no square lattice cell shows at the
// shadow's crisp edge (the earlier magnified sky field drew its cells as glitching squares on the ground).
fn turn2(p: vec2f, a: f32) -> vec2f { let c = cos(a); let sn = sin(a); return vec2f(c * p.x - sn * p.y, sn * p.x + c * p.y); }
fn shadowField(g: vec2f) -> f32 {
  var p = (g - R.misc5.zw * 1200.0) / 28.0;   // (misc5.zw grows 0.001/s: 1.2 m/s along z, 0.5 m/s along x, a box crossed in ten seconds)
  // (the domain warped by a coarser noise, so the first octave's lattice never shows as straight edges)
  p += (vec2f(vnoise2(p * 0.7 + vec2f(5.2, 1.1)), vnoise2(p * 0.7 + vec2f(9.4, 3.3))) - 0.5) * 1.6;
  var a = 0.5; var s = 0.0; var w = 0.0;
  for (var i = 0; i < 4; i++) { s += a * vnoise2(p); w += a; p = turn2(p, 0.65) * 2.07 + vec2f(11.3, 5.1); a *= 0.55; }
  // cauliflower lobes along the outline, as a cumulus base has
  let b = 1.0 - abs(2.0 * vnoise2(p * 0.9 + vec2f(3.7, 8.1)) - 1.0);
  return s / w + (b - 0.5) * 0.08;
}
fn cloudShadow(g: vec2f) -> f32 {
  let L = R.sunDir.xyz;
  if (L.y <= -0.05) { return 1.0; }
  // the footprint slides with the sun's slant, so morning and afternoon shade fall differently
  let gs = g + vec2f(L.x, L.z) / max(L.y, 0.2) * 40.0;
  let n = shadowField(gs);
  // threshold from the cover setting (the field is roughly normal about 0.5, sd ~0.11): 0.05 cover leaves a
  // rare footprint or two, 0.35 shades a third of the ground, 1 is overcast
  let lo = 0.69 - R.misc2.w * 0.45;
  // penumbra: the sun is half a degree across and the cloud 1.5 km up, so a shadow's edge is soft over ten
  // metres or so, and the thin edge of the cloud lets more sun through than its core: the shade deepens from
  // the outline inward (0.3 of the sun cut at the edge, 0.66 under the core; the sky still lights the shade)
  let cx = smoothstep(lo - 0.05, lo + 0.07, n);
  let cy = smoothstep(lo, lo + 0.25, n);
  // under the fog bank the sun comes through as a pale disc at most; its edge crosses the beach with the front
  return (1.0 - cx * mix(0.3, 0.66, cy)) * (1.0 - R.fog2.x * fogFront(g));
}
`;
const photons = common + /* wgsl */`
@group(0) @binding(0) var<uniform> R: RU;
${cloudLib}
@group(0) @binding(1) var renderTex: texture_2d<f32>;
@group(0) @binding(2) var sandTex: texture_2d<f32>;
@group(0) @binding(3) var linSamp: sampler;
@group(0) @binding(4) var<storage, read_write> acc: array<atomic<u32>>;
@group(0) @binding(5) var ripA: texture_2d<f32>;
@group(0) @binding(6) var ripB: texture_2d<f32>;
@group(0) @binding(7) var repSamp: sampler;
fn rot2(v: vec2f, a: f32) -> vec2f { let c = cos(a); let s = sin(a); return vec2f(c * v.x - s * v.y, s * v.x + c * v.y); }
// wind-ripple slope from the two FFT tiles, sampled in world space aligned with the wind
fn rippleSlope(xz: vec2f) -> vec2f {
  let wd = R.misc2.x;
  let ga = textureSampleLevel(ripA, repSamp, rot2(xz, -wd) / 2.0, 0.0).xy;
  let gb = textureSampleLevel(ripB, repSamp, rot2(xz, -wd - 0.576) / 3.2361, 0.0).xy;
  return (rot2(ga, wd) + rot2(gb, wd + 0.576)) * sqrt(clamp(R.misc.z / 0.5, 0.0, 4.0));
}
fn uvOf(xz: vec2f) -> vec2f { return xz / vec2f(WX, LZ); }
fn E(xz: vec2f) -> f32 { return textureSampleLevel(renderTex, linSamp, uvOf(xz), 0.0).r; }
fn Sd(xz: vec2f) -> f32 { return textureSampleLevel(sandTex, linSamp, uvOf(xz), 0.0).r; }
fn splat(q: vec2f, wgt: f32) {
  let cp = q / vec2f(WX, LZ) * vec2f(f32(CNX), f32(CNZ)) - 0.5;
  let i = vec2i(floor(cp)); let t = cp - floor(cp);
  var ws = array<f32, 4>((1.0 - t.x) * (1.0 - t.y), t.x * (1.0 - t.y), (1.0 - t.x) * t.y, t.x * t.y);
  var os = array<vec2i, 4>(vec2i(0, 0), vec2i(1, 0), vec2i(0, 1), vec2i(1, 1));
  for (var k = 0; k < 4; k++) {
    let c = i + os[k];
    if (c.x < 0 || c.y < 0 || c.x >= i32(CNX) || c.y >= i32(CNZ)) { continue; }
    // (fixed point x 1024: at x 64 the rounding of a jittered grid sums to a uniform level error near 1 percent
    // that changes with each jitter offset, a whole-sea flicker)
    atomicAdd(&acc[u32(c.y) * CNX + u32(c.x)], u32(ws[k] * wgt * 1024.0 + 0.5));
  }
}
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let PNX = CNX * PM; let PNZ = CNZ * PM;
  if (id.x >= PNX || id.y >= PNZ) { return; }
  // the whole photon grid slides by the TAA jitter (a fraction of one photon spacing, about 6 mm at most), so
  // photons do not cross texel edges in the same fixed pattern every frame. The origins stay inside the box.
  let xz = (vec2f(id.xy) + 0.5 + R.misc5.xy) * vec2f(WX / f32(PNX), LZ / f32(PNZ));
  let eta = E(xz);
  let sH = Sd(xz);
  let depth = eta - sH;
  if (depth < 0.003) { splat(xz, 1.0); return; }
  let L = R.sunDir.xyz;
  let e = DX;
  var g = vec2f(E(xz + vec2f(e, 0.0)) - E(xz - vec2f(e, 0.0)), E(xz + vec2f(0.0, e)) - E(xz - vec2f(0.0, e))) / (2.0 * e);
  // + the wind ripples, the whole 3 cm - 1 m band: the 15-60 cm waves are the ones that focus at these
  // depths (a crest is a lens of focal length ~0.64 lambda / (a k))
  g += rippleSlope(xz) * smoothstep(0.0, 0.05, depth);
  let n = normalize(vec3f(-g.x, 1.0, -g.y));
  let rd = refract(-L, n, 1.0 / 1.333);
  let ry = min(rd.y, -0.05);
  var t = depth / -ry;
  var q = xz + rd.xz * t;
  t = max(eta - Sd(q), 0.0) / -ry;
  q = xz + rd.xz * t;
  let fs = 0.02 + 0.98 * pow(1.0 - max(dot(n, L), 0.0), 5.0);
  let f0 = 0.02 + 0.98 * pow(1.0 - max(L.y, 0.0), 5.0);
  // (the cloud gobo is applied per pixel by the kernels that read this map; weighting the photons too shaded the bed three times)
  splat(q, (1.0 - fs) / max(1.0 - f0, 0.05));
}
`;

const causticResolve = common + /* wgsl */`
@group(0) @binding(0) var<storage, read> acc: array<u32>;
@group(0) @binding(1) var causticOut: texture_storage_2d<r32float, write>;
@group(0) @binding(2) var causticPrev: texture_2d<f32>;
fn A(i: i32, j: i32) -> f32 {
  let ii = clamp(i, 0, i32(CNX) - 1); let jj = clamp(j, 0, i32(CNZ) - 1);
  return f32(acc[u32(jj) * CNX + u32(ii)]);
}
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= CNX || id.y >= CNZ) { return; }
  let i = i32(id.x); let j = i32(id.y);
  var s = 4.0 * A(i, j);
  s += 2.0 * (A(i - 1, j) + A(i + 1, j) + A(i, j - 1) + A(i, j + 1));
  s += A(i - 1, j - 1) + A(i + 1, j - 1) + A(i - 1, j + 1) + A(i + 1, j + 1);
  let norm = 1024.0 * f32(PM * PM) * 16.0;
  let fresh = s / norm;
  // half last frame's map, half this frame's, blended in the square of the map: the bed, the blades and the
  // shafts all light with the map squared, so a plain average would lower the contrast and with it their mean
  // brightness. This keeps the mean of the square and gives what those readers show one frame of mean lag.
  let hist = textureLoad(causticPrev, vec2i(id.xy), 0).r;
  textureStore(causticOut, vec2i(id.xy), vec4f(sqrt(0.5 * fresh * fresh + 0.5 * hist * hist), 0.0, 0.0, 0.0));
}
`;

// ---------------------------------------------------------------- spray particles
const particlesUpdate = simHeader + /* wgsl */`
@group(0) @binding(1) var<storage, read_write> parts: array<vec4f>;
@group(0) @binding(2) var renderTex: texture_2d<f32>;
@group(0) @binding(3) var velTex: texture_2d<f32>;
@group(0) @binding(4) var linSamp: sampler;
@group(0) @binding(5) var<storage, read_write> landing: array<atomic<u32>>;
@group(0) @binding(6) var brkTex: texture_2d<f32>;
fn uvOf(xz: vec2f) -> vec2f { return xz / vec2f(WX, LZ); }
fn etaAt(xz: vec2f) -> f32 { return textureSampleLevel(renderTex, linSamp, uvOf(xz), 0.0).x; }
// Per particle 3 x vec4: (pos, life left) (vel, size) (age, lifetime, kind 0 droplet / 1 mist, random)
// Droplets: tiny, ballistic, stretched along their velocity when drawn; they feed foam where they land.
// Mist: soft puffs that start small and billow out as they rise and drift, fading in and out over life.
var<private> gp: vec4f;
var<private> gv: vec4f;
var<private> gx: vec4f;
fn spawn(s: ptr<function, u32>, mist0: bool, pos: vec3f, vel: vec3f, scale: f32) {
  // billboard mist puffs read as blobs on camera in the photoreal look; every particle is a droplet
  let mist = mist0 && false;
  let life = select(0.5 + 0.7 * rnd(s), 0.9 + 1.0 * rnd(s), mist);
  let size = select((0.003 + 0.006 * rnd(s)) * scale, (0.07 + 0.1 * rnd(s)) * min(scale, 1.2), mist);
  gp = vec4f(pos, life);
  gv = vec4f(vel * select(1.0, 0.55, mist), size);
  gx = vec4f(0.0, life, select(0.0, 1.0, mist), rnd(s));
}
// a point jittered over a patch around xz, so a breaking section sprays as a sheet, not a dot
fn jitterDisk(s: ptr<function, u32>, xz: vec2f, r: f32) -> vec2f {
  let a = rnd(s) * 2.0 * PI;
  return xz + vec2f(cos(a), sin(a)) * sqrt(rnd(s)) * r;
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let pi = id.x;
  if (pi >= NPART) { return; }
  gp = parts[pi * 3u];
  gv = parts[pi * 3u + 1u];
  gx = parts[pi * 3u + 2u];
  let dt = min(S.frameDt, 0.05);   // spray is visual only: never take a huge step
  var seed = pcg(pi * 9781u + S.frame * 6271u + 17u);
  if (gp.w <= 0.0) {
    let r1 = rnd(&seed);
    if (S.splash.w != 0.0 && r1 < 0.05) {
      let xz = jitterDisk(&seed, S.splash.xy, S.splash.z * 0.8);
      let a = atan2(xz.y - S.splash.y, xz.x - S.splash.x);
      let out = 0.6 + 1.8 * rnd(&seed);
      spawn(&seed, rnd(&seed) < 0.12, vec3f(xz.x, etaAt(xz) + 0.02, xz.y),
            vec3f(cos(a) * out, 2.0 + 3.5 * rnd(&seed), sin(a) * out), 1.0);
    } else if (dt > 0.0 && r1 < 0.3) {
      // barrel spit: spray blasts out where the lip lands and as the tube closes
      let col = i32(rnd(&seed) * f32(NX));
      let s = i32(rnd(&seed) * 2.0) % 2;
      let a = textureLoad(brkTex, vec2i(col, s * 2), 0);
      let m = textureLoad(brkTex, vec2i(col, s * 2 + 1), 0);
      let H = max(a.y - a.z, 0.05);
      let landingNow = smoothstep(0.85, 1.0, a.w) * m.y;
      let closing = (1.0 - m.y) * step(0.05, m.y) * 2.0;
      if (m.y > 0.02 && rnd(&seed) < (landingNow * 0.6 + closing) * dt * 4.0 * S.sprayAmt) {
        let x = (f32(col) + rnd(&seed)) * DX;
        let zl = a.x + m.x * 0.9 - rnd(&seed) * m.x * 0.6;
        spawn(&seed, rnd(&seed) < 0.15, vec3f(x, a.z + 0.03, zl),
              vec3f((rnd(&seed) - 0.5) * 0.8, sqrt(2.0 * G * H) * (0.5 + 0.7 * rnd(&seed)), 1.5 + 2.0 * rnd(&seed)), 0.6 + H);
      }
    } else if (dt > 0.0) {
      let xz0 = vec2f(rnd(&seed) * WX, rnd(&seed) * LZ);
      let vt = textureSampleLevel(velTex, linSamp, uvOf(xz0), 0.0);
      // only real breaking throws droplets; swash turbulence does not
      if (rnd(&seed) < smoothstep(0.7, 1.6, vt.z) * vt.z * 0.09 * dt) {
        let jet = vt.xy;
        let js = length(jet);
        let dir = select(vec2f(0.0, 1.0), jet / js, js > 1e-3);
        // spread along the crest line, launch from the crest just behind the front face
        let along = vec2f(-dir.y, dir.x);
        let xz = xz0 + along * (rnd(&seed) - 0.5) * 0.5 - dir * rnd(&seed) * 0.1;
        let crest = max(etaAt(xz), max(etaAt(xz - dir * 0.08), etaAt(xz - dir * 0.16)));
        let hv = jet * (0.75 + 0.5 * rnd(&seed)) + along * (rnd(&seed) - 0.5) * 0.5;
        // plumes scale with how hard the water is breaking
        let strength = clamp(vt.z * 0.5, 0.4, 1.6);
        // only hard breaks make a little haze; most of what leaves the crest is droplets
        let mistP = 0.0;   // mist puffs read as blobs on camera; droplets carry the spray
        spawn(&seed, rnd(&seed) < mistP, vec3f(xz.x, crest + 0.01, xz.y), vec3f(hv.x, vt.w * (0.5 + 0.8 * rnd(&seed)), hv.y), strength);
      }
    }
  } else if (dt > 0.0) {
    let mist = gx.z > 0.5;
    gx.x += dt;
    if (mist) {
      // mist: heavy air drag, slightly buoyant, keeps billowing, rides above the water instead of popping
      gv = vec4f(gv.xyz * exp(-dt * 2.5) + vec3f(0.0, 0.05 * dt, 0.0), min(gv.w * (1.0 + dt * 0.25), 0.45));
      gp = vec4f(gp.xyz + gv.xyz * dt, gp.w - dt);
      gp.y = max(gp.y, etaAt(gp.xz) + gv.w * 0.3);
      if (gp.x < -1.0 || gp.x > WX + 1.0 || gp.z < -1.0 || gp.z > LZ + 1.0) { gp.w = 0.0; }
    } else {
      gv = vec4f(gv.xyz * exp(-dt * 0.4) + vec3f(0.0, -G * dt, 0.0), gv.w);
      gp = vec4f(gp.xyz + gv.xyz * dt, gp.w - dt);
      if (gp.x < 0.0 || gp.x > WX || gp.z < 0.0 || gp.z > LZ) { gp.w = 0.0; }
      else if (gp.y < etaAt(gp.xz) && gv.y < 0.0) {
        let c = vec2u(clamp(gp.xz / DX, vec2f(0.0), vec2f(f32(NX) - 1.0, f32(NZ) - 1.0)));
        atomicAdd(&landing[c.y * NX + c.x], 1u);
        gp.w = 0.0;
      }
    }
  }
  parts[pi * 3u] = gp;
  parts[pi * 3u + 1u] = gv;
  parts[pi * 3u + 2u] = gx;
}
`;

// ---------------------------------------------------------------- seaweed (giant kelp wrack)
// Clumps of drift kelp ride the simulated flow and strand when the swash drains away. A floating clump
// that touches a stranded one tangles onto it, so wrack builds up in clusters along the high-water line,
// as it does at La Jolla Shores. Stranded kelp dries over minutes and gets harder to refloat; very old
// wrack is replaced by fresh kelp arriving from offshore. Amount: S.carveC.z (0..1 of KN clumps).
// Per clump 2 x vec4: (x, z, vx, vz) (angle, radius, time stranded (0 = floating), seed)
const kelpLib = /* wgsl */`
const KN: u32 = 1024u;
const KDX: f32 = DX * 0.5;
fn hu(i: u32, k: u32) -> f32 { return f32(pcg(i * 9781u + k * 6271u + 17u) >> 8u) / 16777216.0; }
fn kelpDry(stuck: f32) -> f32 { return smoothstep(20.0, 240.0, stuck); }
`;
const kelpUpdate = simHeader + kelpLib + /* wgsl */`
@group(0) @binding(1) var<storage, read> kIn: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> kOut: array<vec4f>;
@group(0) @binding(3) var<storage, read> h: array<f32>;
@group(0) @binding(4) var<storage, read> velC: array<vec2f>;
fn depthAt(xz: vec2f) -> f32 {
  let c = clamp(vec2i(xz / DX), vec2i(0), vec2i(i32(NX) - 1, i32(NZ) - 1));
  return h[u32(c.y) * NX + u32(c.x)];
}
fn flowAt(xz: vec2f) -> vec2f {
  let fp = clamp(xz / DX - 0.5, vec2f(0.0), vec2f(f32(NX) - 1.001, f32(NZ) - 1.001));
  let i = vec2u(floor(fp)); let t = fp - floor(fp);
  let a = velC[i.y * NX + i.x]; let b = velC[i.y * NX + i.x + 1u];
  let c = velC[(i.y + 1u) * NX + i.x]; let d = velC[(i.y + 1u) * NX + i.x + 1u];
  return mix(mix(a, b, t.x), mix(c, d, t.x), t.y);
}
// fresh kelp drifting in from the kelp beds offshore
fn spawnOffshore(i: u32, salt: u32) -> array<vec4f, 2> {
  let r = hu(i, salt + 3u);
  return array<vec4f, 2>(vec4f(0.3 + (WX - 0.6) * hu(i, salt), 1.0 + 5.0 * hu(i, salt + 1u), 0.0, 0.0),
                         vec4f(hu(i, salt + 2u) * 2.0 * PI, 0.3 + 0.5 * r * r, 0.0, hu(i, salt + 4u)));
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= KN) { return; }
  var a = kIn[i * 2u]; var b = kIn[i * 2u + 1u];
  let dt = S.frameDt;
  let salt = u32(S.time * 7.0) * 13u;
  if (b.y <= 0.0) {
    // first run: the beach starts clean; all kelp waits offshore and only drifts in when the Seaweed
    // slider is raised
    let sp = spawnOffshore(i, 9u);
    a = sp[0]; b = sp[1];
    a.y += 12.0 * hu(i, 8u);
    kOut[i * 2u] = a; kOut[i * 2u + 1u] = b;
    return;
  }
  if (dt <= 0.0) { kOut[i * 2u] = a; kOut[i * 2u + 1u] = b; return; }
  let nAct = u32(f32(KN) * S.carveC.z);
  let p = a.xy;
  let d = depthAt(p);
  let fl = flowAt(p);
  if (b.z > 0.0) {
    // stranded: dries out; needs a deeper, faster swash to lift it as it dries and the pile grows
    b.z += dt;
    let dry = kelpDry(b.z);
    if (d > 0.035 + 0.25 * dry * b.y && length(fl) > 0.35 + 0.8 * dry) {
      b.z = 0.0; a = vec4f(a.xy, fl * 0.6);
    } else if (d > 0.006) {
      a = vec4f(a.xy + fl * dt * 0.12 * (1.0 - dry), 0.0, 0.0);   // wet kelp drags a little in the swash
    }
  } else {
    // floating: mostly submerged, so it follows the water; a slow onshore drift (wind + Stokes drift)
    let goal = fl + vec2f(0.0, 0.08);
    var v = a.zw + (goal - a.zw) * min(1.0, dt * 4.0 / (0.5 + b.y));
    var q = p;
    // tangling: drift together with nearby floating clumps, snag on stranded ones
    for (var j = 0u; j < nAct; j++) {
      if (j == i) { continue; }
      let oa = kIn[j * 2u]; let ob = kIn[j * 2u + 1u];
      let dv = oa.xy - p;
      let dist = length(dv);
      let rr = 0.55 * (b.y + ob.y);
      if (dist >= rr) { continue; }
      let w = 1.0 - dist / rr;
      if (ob.z > 0.0) {
        if (d < 0.08) { b.z = dt; v = vec2f(0.0); break; }
      } else {
        v += (oa.zw - v) * min(1.0, dt * 1.5) * w;
        q += dv * dt * 0.15 * w;
      }
    }
    if (b.z <= 0.0) {
      q += v * dt;
      a = vec4f(q, v);
      // left high and dry: stranded
      if (depthAt(q) < 0.012) { b.z = dt; a = vec4f(a.xy, 0.0, 0.0); }
    }
  }
  // closed side walls
  if (a.x < 0.08) { a.x = 0.08; a.z = abs(a.z); }
  if (a.x > WX - 0.08) { a.x = WX - 0.08; a.z = -abs(a.z); }
  a.y = min(a.y, LZ - 0.2);
  // carried out to sea, or old wrack: replaced by fresh kelp coming in from offshore
  if (a.y < 0.4 || b.z > 600.0 + 900.0 * b.w) {
    let s = spawnOffshore(i, salt);
    a = s[0]; b = s[1];
  }
  kOut[i * 2u] = a; kOut[i * 2u + 1u] = b;
}
`;
// Splat every clump into a half-cell (1.25 cm) height grid. A clump is a jumble of 3-6 long kelp chains
// (stipe, a ruffled blade off each link, a gas bladder at every joint) that meander, curl and cross over
// one another; there is no solid mat. One thread per chain link; heights add, so crossings stack.
const kelpSplat = simHeader + kelpLib + /* wgsl */`
@group(0) @binding(1) var<storage, read> kIn: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> kh: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> kd: array<atomic<u32>>;
const KSEG: u32 = 10u;
// joint j of chain k, clump-local: a curling random walk that turns back when it strays from the tangle
fn chainPt(sd: u32, k: u32, j: u32, s: f32) -> vec2f {
  var p = (vec2f(hu(sd, k * 7u + 1u), hu(sd, k * 7u + 2u)) - 0.5) * s * 0.6;
  var th = hu(sd, k * 7u + 3u) * 2.0 * PI;
  let curl = (hu(sd, k * 7u + 4u) - 0.5) * 0.9;
  let L = s * 0.3;
  for (var m = 0u; m < j; m++) {
    th += curl + (hu(sd, k * 31u + m * 5u + 9u) - 0.5) * 1.3;
    var dir = vec2f(cos(th), sin(th));
    let r = length(p);
    if (r > s * 0.7) { dir = normalize(dir - p / r * 1.2); th = atan2(dir.y, dir.x); }
    p += dir * L;
  }
  return p;
}
// height of link a->b (world) at point q
fn linkH(q: vec2f, a: vec2f, b: vec2f, j: u32, k: u32, shrink: f32) -> f32 {
  let ab = b - a;
  let L = max(length(ab), 1e-4);
  let u = ab / L;
  let d = q - a;
  let t = dot(d, u) / L;
  let side = d.x * u.y - d.y * u.x;
  var h = 0.0;
  if (t >= 0.0 && t < 1.0) {
    let w = 0.009 * shrink;
    h = 0.011 * shrink * (1.0 - smoothstep(w * 0.45, w, abs(side)));
    // a blade off one side of every link, ruffled along its length
    let sg = select(-1.0, 1.0, ((j + k) & 1u) == 0u);
    let e = length(vec2f((t - 0.55) / 0.42, (side - sg * 0.022 * shrink) / (0.017 * shrink)));
    h = max(h, (0.006 + 0.002 * sin(t * 40.0 + f32(k))) * shrink * (1.0 - smoothstep(0.6, 1.0, e)));
  }
  // gas bladder at the joint
  let br = 0.013 * shrink;
  let db = length(d);
  if (j > 0u && db < br) { h = max(h, 0.02 * shrink * sqrt(1.0 - db * db / (br * br))); }
  return h;
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let i = wg.x;
  if (f32(i) >= f32(KN) * S.carveC.z) { return; }
  let a = kIn[i * 2u]; let b = kIn[i * 2u + 1u];
  if (b.y <= 0.0) { return; }
  let s = b.y;
  let sd = u32(b.w * 65536.0);
  let nCh = 3u + u32(hu(sd, 99u) * 3.99);
  if (li >= nCh * KSEG) { return; }
  let k = li / KSEG; let j = li % KSEG;
  let ca = cos(b.x); let sa = sin(b.x);
  let la = chainPt(sd, k, j, s); let lb = chainPt(sd, k, j + 1u, s);
  let A = a.xy + vec2f(ca * la.x - sa * la.y, sa * la.x + ca * la.y);
  let B = a.xy + vec2f(ca * lb.x - sa * lb.y, sa * lb.x + ca * lb.y);
  let dry = kelpDry(b.z);
  let shrink = 1.0 - 0.35 * dry;
  // awash when floating: only a thin layer rides above the water
  let fs = select(1.0, 0.45, b.z <= 0.0);
  let c0 = vec2i(floor((min(A, B) - 0.045) / KDX));
  let c1 = vec2i(floor((max(A, B) + 0.045) / KDX));
  for (var cy = max(c0.y, 0); cy <= min(c1.y, i32(CNZ) - 1); cy++) {
    for (var cx = max(c0.x, 0); cx <= min(c1.x, i32(CNX) - 1); cx++) {
      let hh = linkH((vec2f(f32(cx), f32(cy)) + 0.5) * KDX, A, B, j, k, shrink) * fs;
      if (hh < 0.0008) { continue; }
      let idx = u32(cy) * CNX + u32(cx);
      atomicAdd(&kh[idx], u32(hh * 10000.0));
      atomicMax(&kd[idx], u32(dry * 255.0));
    }
  }
}
`;
const kelpResolve = common + /* wgsl */`
@group(0) @binding(0) var<storage, read> kh: array<u32>;
@group(0) @binding(1) var<storage, read> kd: array<u32>;
@group(0) @binding(2) var kelpTex: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= CNX || id.y >= CNZ) { return; }
  let idx = id.y * CNX + id.x;
  // stacked clumps settle into one another: piles flatten out around 20 cm instead of growing into towers
  let hs = f32(kh[idx]) * 0.0001;
  textureStore(kelpTex, vec2i(id.xy), vec4f(0.2 * (1.0 - exp(-hs / 0.2)), f32(kd[idx]) / 255.0, 0.0, 0.0));
}
`;

// ---------------------------------------------------------------- ray tracer
const kelpForestLib = /* wgsl */`
var<private> gKfNoStipe: bool = false;   // (the shadow pass skips stipes and holdfasts)
// Level of detail: the pixel's footprint where a surface is being shaded or marched (metres), from the
// pixel angle gPix (set per frame) times the distance along the ray (set at every hit and march step).
// fadeK(f) fades a detail of f cycles per metre out as its period falls below ~4 pixels (gone at 2, the
// Nyquist limit): detail no pixel can show only shimmers, and TAA smears shimmer.
var<private> gPix: f32 = 0.0;
var<private> gFoot: f32 = 0.0;
fn fadeK(freq: f32) -> f32 { return 1.0 - smoothstep(0.25, 0.5, gFoot * freq); }
// Far level of detail for the kelp forest: beyond the footprint at which a blade is a few pixels wide
// (R.dbgA.y; ?kfar=), the forest is marched as a scattering medium, a density per 0.2 m voxel from the blade
// area in it (kelpDens, sampled trilinearly), stepping voxel by voxel, instead of blade by blade through
// every piece the voxel lists. A blade no pixel can resolve then costs nothing. The threshold is dithered
// per pixel and frame, so the TAA blends the seam. (?kforce=1: the medium everywhere; -1: nowhere.)
struct KFC { sig: f32, ag: f32, st: f32 }
fn kelpFar(t: f32) -> bool {
  if (R.misc7.y <= 0.0) { return false; }
  if (R.dbgA.w > 0.5) { return true; }
  if (R.dbgA.w < -0.5) { return false; }
  return t * gPix > R.dbgA.y * (0.7 + 0.6 * gJit);
}
fn kelpCloud(p: vec3f) -> KFC {
  let uvw = (p - KG_O) / (vec3f(f32(KMX), f32(KMY), f32(KMZ)) * KM_VS);
  if (any(uvw < vec3f(0.0)) || any(uvw > vec3f(1.0))) { return KFC(0.0, 0.0, 0.0); }
  let s = textureSampleLevel(kelpDnTex, linSamp, uvw, 0.0);
  return KFC(s.x, s.y, clamp(s.z / max(s.x, 1e-3), 0.0, 1.0));
}
// how far the medium march may step from p: to the walls of this voxel (of this block, when empty)
fn kelpCloudStep(p: vec3f) -> f32 {
  let g = (p - KG_O) / KG_VS;
  let dims = vec3f(f32(KGX), f32(KGY), f32(KGZ));
  if (any(g < vec3f(0.0)) || any(g >= dims)) { return length(max(max(-g, g - dims), vec3f(0.0))) * KG_VS + 0.05; }
  let vi = vec3u(g);
  let bi = vi / 4u;
  if (kgBuf[KG_NV + (bi.z * KBY + bi.y) * KBX + bi.x] == 0u) { return kgExit(g, vec3f(bi * 4u), vec3f(bi * 4u + 4u)) + KG_M; }
  return kgExit(g, vec3f(vi), vec3f(vi + 1u)) + 0.01;
}
// direction of the ray being marched (zero: none), so a lookup can bound its step by where the ray leaves
// the voxel or empty block rather than by the nearest wall in any direction
var<private> gKRd: vec3f = vec3f(0.0);
// distance (m) along gKRd from grid point g to the walls of the box [lo, hi] (grid units), or the nearest
// wall in any direction when no ray is set
fn kgExit(g: vec3f, lo: vec3f, hi: vec3f) -> f32 {
  if (dot(gKRd, gKRd) < 0.5) { let dd = min(g - lo, hi - g); return min(min(dd.x, dd.y), dd.z) * KG_VS; }
  let wall = select(lo, hi, gKRd > vec3f(0.0));
  let tt = (wall - g) / select(gKRd, vec3f(1e-6), abs(gKRd) < vec3f(1e-6));
  return max(min(min(tt.x, tt.y), tt.z), 0.0) * KG_VS;
}
// ---- giant-kelp forest (Macrocystis pyrifera, as off La Jolla), grown by rule from each holdfast
// (main.js growKelpForest) and moved by the water every frame (kelpSim, kelpBuild). Fronds are chains
// drawn as tapering capsules; every blade is a thin rippling sheet on a gas bladder. A distance query
// only looks at the pieces the voxel grid lists near it.
// Hit record: distance, part (0 stipe, 1 blade, 2 bladder, 3 holdfast), the exact surface normal (thin
// sheets have no usable finite-difference normal), a blade-local texture coordinate (along 0..1,
// across -1..1) and age (0 new .. 1 old).
struct KFH { d: f32, part: f32, n: vec3f, uv: vec2f, ag: f32 }
fn kfStipe(p: vec3f, id: u32) -> KFH {
  let f = id / KMAXN; let i = id % KMAXN;
  let nb = KND_OFF + f * KMAXN * KNS;
  let a = kfBuf[nb + i * KNS].xyz; let b = kfBuf[nb + (i + 1u) * KNS].xyz;
  let fr0 = kfBuf[KFR_OFF + f * 3u];
  let ba = b - a; let pa = p - a;
  let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-8), 0.0, 1.0);
  let s = (f32(i) + h) / max(fr0.w - 1.0, 1.0);   // 0 at the holdfast .. 1 at the tip
  let rv = pa - ba * h;
  // a little thicker and thinner along its length (arc position sa, per frond seed)
  let seed = kfBuf[KFR_OFF + f * 3u + 2u].w;
  let sa = (f32(i) + h) * fr0.z;
  let wob = 1.0 + 0.1 * sin(sa * 23.0 + seed * 40.0) + 0.06 * sin(sa * 71.0 + seed * 13.0);
  let r = kfBuf[KFR_OFF + f * 3u + 1u].z * mix(1.0, 0.5, s) * wob;
  return KFH(length(rv) - r, 0.0, normalize(rv + vec3f(1e-6, 0.0, 0.0)), vec2f(sa, seed), s);
}
fn kfHold(p: vec3f, f: u32) -> KFH {
  // holdfast: a low, lumpy dome of branching haptera gripping the bottom
  let fr2 = kfBuf[KFR_OFF + f * 3u + 2u];
  let q = p - vec3f(fr2.x, kfBuf[KND_OFF + f * KMAXN * KNS].y - 0.012, fr2.y);
  let rr = vec3f(fr2.z, fr2.z * 0.55, fr2.z);
  let k0 = length(q / rr); let k1 = length(q / (rr * rr));
  let bump = 0.005 * sin(q.x * 70.0 + fr2.w * 9.0) * sin(q.z * 63.0) * sin(q.y * 90.0 + 1.0);
  return KFH((k0 * (k0 - 1.0) / max(k1, 1e-6) + bump) * 0.8, 3.0, normalize(q / (rr * rr) + vec3f(0.0, 1e-5, 0.0)), q.xz * 8.0, 1.0);
}
fn kfBlade(p: vec3f, b: u32, dmax: f32) -> KFH {
  var r = KFH(1e3, 1.0, vec3f(0.0, 1.0, 0.0), vec2f(0.0), 0.0);
  let r0 = kfBuf[KBD_OFF + b * 5u];
  let r1 = kfBuf[KBD_OFF + b * 5u + 1u];
  let r4 = kfBuf[KBD_OFF + b * 5u + 4u];
  let L = r0.w; let u = r1.xyz; let W = r1.w;
  let q = p - r0.xyz;
  // the sphere round this blade's own box first (three loads; its real curl and flutter, not the worst
  // case of any blade), then the box itself
  let he = vec3f(L * 0.5 + 0.03, W + 0.012 + abs(r4.w) * L * L + 0.4 * L, r4.y + abs(r4.z) * L * L + 0.025);
  if (length(q - u * (L * 0.5)) - length(he) > dmax) { return r; }
  let r2 = kfBuf[KBD_OFF + b * 5u + 2u];
  let side = r2.xyz; let ag = abs(r2.w);
  let wv = cross(side, u);
  // the blade's oriented box (with its curl, flutter, ruffle and float): nothing inside it can beat
  // the best so far if the box itself is farther
  let r3w = kfBuf[KBD_OFF + b * 5u + 3u].w;
  let kind = floor(r3w); let canopy = fract(r3w) / 0.9;
  let ob = abs(vec3f(dot(q, u) - L * 0.5, dot(q, side), dot(q, wv)))
         - vec3f(L * 0.5 + 0.03, W + 0.012 + abs(r4.w) * L * L + select(0.0, 0.4 * L, kind > 0.5 && kind < 1.5), r4.y + abs(r4.z) * L * L + 0.025);
  if (length(max(ob, vec3f(0.0))) > dmax) { return r; }
  // gas bladder (pneumatocyst): a small pear-shaped float (the lowest blades and the reproductive
  // sporophylls at the base have none)
  let nofloat = kind > 1.5;
  let br = select(0.006 + 0.005 * min(ag * 3.0, 1.0), 0.002, nofloat);
  let qa = dot(q, u);
  // a smooth pear (round cone): narrow on its stalk toward the stipe, swelling to the round float where the
  // blade starts (exact distance and normal)
  let qr = q - u * qa;
  let rl = length(qr);
  let h0 = -1.3 * br; let hb = 1.55 * br; let rr0 = 0.3 * br; let rr1 = br;
  let cb = (rr0 - rr1) / hb; let ca = sqrt(max(1.0 - cb * cb, 0.0));
  let qcn = vec2f(rl, qa - h0);
  let kk = dot(qcn, vec2f(-cb, ca));
  let rdir = select(side, qr / max(rl, 1e-6), rl > 1e-6);
  var dbl = dot(qcn, vec2f(ca, cb)) - rr0;
  var nbl = rdir * ca + u * cb;
  if (kk < 0.0) { dbl = length(qcn) - rr0; nbl = qr + u * (qa - h0); }
  else if (kk > ca * hb) { dbl = length(qcn - vec2f(0.0, hb)) - rr1; nbl = qr + u * (qa - h0 - hb); }
  r = KFH(select(dbl, 1e3, nofloat), 2.0, normalize(nbl + vec3f(0.0, 1e-7, 0.0)), vec2f(clamp((qa - h0) / (hb + rr1), 0.0, 1.0), 0.0), r2.w);
  // lamina from just past the bladder: lance-shaped, widest about a third along, a long point
  let qu = qa - br * 1.4;
  let xc = clamp(qu / L, 0.0, 1.0);
  var qv = dot(q, side);
  let ph0 = fract(f32(b) * 0.618034);
  // the scimitar blade at a growing tip curls to one side
  if (kind > 0.5 && kind < 1.5) { qv -= 0.4 * L * xc * xc; }
  // droop: the blade curls toward gravity along its length (in its plane and out of it)
  let qc = max(qu, 0.0);
  qv -= r4.w * qc * qc;
  var wd = W * pow(sin(PI * pow(xc, 0.6)), 0.8) + 0.002;
  wd *= 1.0 + 0.06 * fadeK(34.0 / max(L, 0.05)) * (fract(xc * 34.0 + ph0) - 0.5);   // finely toothed margin
  // flutter: a wave runs to the tip, growing along the blade, faster and stronger in faster water;
  // the margins ruffle (they grow faster than the midrib-less centre and buckle); a slight cup.
  // Canopy blades float flatter.
  let calm = 1.0 - 0.7 * canopy;
  let amp = r4.y * xc * xc;
  let kw = 6.2832 / (0.6 * L);
  let ph = qu * kw - r4.x + ph0 * 6.2832;
  // the margins' buckles are fixed in the tissue and never travel; the passing flutter wave only swells and
  // eases them (by a quarter at full flutter, not at all on a blade at rest)
  let arm = 0.25 * clamp(r4.y / max(0.08 * L, 0.001), 0.0, 1.0);
  let ar0 = 0.004 * calm * fadeK(17.0);
  let ar = ar0 * (1.0 + arm * sin(ph));
  let ph3 = qu * 105.0 + ph0 * 11.0;
  let vn = clamp(qv / wd, -1.0, 1.0);
  let off = amp * sin(ph) + ar * vn * vn * sin(ph3) + 1.5 * qv * qv + r4.z * qc * qc;
  let qw0 = dot(q, wv);
  let qw = qw0 - off;
  let dqu = amp * kw * cos(ph) + ar * vn * vn * 105.0 * cos(ph3) + ar0 * arm * kw * cos(ph) * vn * vn * sin(ph3) + 2.0 * r4.y * xc / max(L, 0.05) * sin(ph) + 2.0 * r4.z * qc;
  let dqv = ar * 2.0 * vn / max(wd, 0.004) * sin(ph3) + 3.0 * qv;
  // old blades fray at the tip
  let tat = smoothstep(0.75, 1.1, ag);
  let hl = 0.5 * L * (1.0 - tat * (0.18 + 0.12 * sin(qv * 120.0 + ph0 * 40.0)));
  let ax = abs(qu - hl) - hl; let av = abs(qv) - wd;
  let e2 = length(max(vec2f(ax, av), vec2f(0.0))) + min(max(ax, av), 0.0);
  // the sheet's distance, first order (divided by its local slope); far away the flat envelope
  // that holds every ripple is the exact bound
  let at = (abs(qw) - 0.001) / sqrt(1.0 + dqu * dqu + dqv * dqv);
  let ds = length(max(vec2f(e2, at), vec2f(0.0))) + min(max(e2, at), 0.0);
  let dbd = max(ds * 0.9, abs(qw0) - (amp + ar0 * (1.0 + arm) + 1.5 * wd * wd + abs(r4.z) * qc * qc + 0.002));
  if (dbd < r.d) {
    // + the rugose surface's ~1 mm corrugations, in the shading normal only
    let ph2 = qu * 75.0 + qv * 18.0 + ph0 * 19.0;
    let fr = fadeK(12.0);
    let gu = dqu + 0.12 * fr * cos(ph2); let gv = dqv + 0.03 * fr * cos(ph2);
    r = KFH(dbd, 1.0, normalize(wv - u * gu - side * gv), vec2f(xc, vn), r2.w);
  }
  return r;
}
fn kelpForestH(p: vec3f) -> KFH {
  var best = KFH(1e3, 0.0, vec3f(0.0, 1.0, 0.0), vec2f(0.0), 0.0);
  if (R.misc7.y <= 0.0 && R.debris.y <= 0.0) { return best; }
  let g = (p - KG_O) / KG_VS;
  let dims = vec3f(f32(KGX), f32(KGY), f32(KGZ));
  if (any(g < vec3f(0.0)) || any(g >= dims)) {
    // outside the grid (everything grown stays well inside it)
    best.d = length(max(max(-g, g - dims), vec3f(0.0))) * KG_VS + 0.05;
    return best;
  }
  let vi = vec3u(g);
  // an empty block: nothing within the margin anywhere in it
  let bi = vi / 4u;
  if (kgBuf[KG_NV + (bi.z * KBY + bi.y) * KBX + bi.x] == 0u) {
    best.d = kgExit(g, vec3f(bi * 4u), vec3f(bi * 4u + 4u)) + KG_M;
    return best;
  }
  // otherwise nothing unlisted is closer than the margin past this voxel's walls
  best.d = kgExit(g, vec3f(vi), vec3f(vi + 1u)) + KG_M;
  let v = (vi.z * KGY + vi.y) * KGX + vi.x;
  let cnt = min(kgBuf[v], KG_CAP);
  let e0 = KG_E0 + v * KG_CAP;
  for (var k = 0u; k < cnt; k++) {
    let e = kgBuf[e0 + k];
    let ty = e >> 30u; let id = e & 0x3fffffffu;
    var r: KFH;
    if (ty == 1u) { r = kfBlade(p, id, best.d); }
    else if (gKfNoStipe) { continue; }
    else if (ty == 0u) { r = kfStipe(p, id); }
    else { r = kfHold(p, id); }
    if (r.d < best.d) { best = r; }
  }
  return best;
}
fn kelpForestD(p: vec3f) -> vec2f { let hh = kelpForestH(p); return vec2f(hh.d, hh.part); }
`;

// Kelp shadow volume, once per frame: kelpBuild stamps every blade's footprint into the light-space grid
// (columns hanging from just above the water along the refracted sun ray, layers down to the deepest bed);
// this sums the coverage down each column into the sunlight left at every layer, each blade overlap
// taking its share (blades pass a little gold-green light). Everything under the water samples it:
// shark, sand, rocks, other kelp and the light shafts. (Marching every column through the kelp itself
// cost ~12 ms once the floating canopy grew dense; stamping costs a small fraction of that.)
// The far level of detail's medium, once per frame: the blade and stipe area summed in each 0.1 m cell
// (kelpSim, kelpBuild) becomes an extinction coefficient (plates of every orientation present half their
// one-sided area to a ray) and a mean age (colour), in a small 3D texture the tracer samples trilinearly.
const kelpDens = common + /* wgsl */`
@group(0) @binding(0) var<storage, read> kg: array<u32>;
@group(0) @binding(1) var dnOut: texture_storage_3d<rgba16float, write>;
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= KMX || id.y >= KMY || id.z >= KMZ) { return; }
  let v = (id.z * KMY + id.y) * KMX + id.x;
  let area = f32(kg[KG_DN + v]) * 1e-5;
  let ag = f32(kg[KG_AG + v]) * 1e-5 / max(area, 1e-6);
  let stipe = f32(kg[KG_ST + v]) * 1e-5;
  // (z: the stipes' own extinction, divided by the total after the trilinear lookup so empty neighbours do not dilute the share)
  textureStore(dnOut, id, vec4f(0.5 * area / (KM_VS * KM_VS * KM_VS), ag, 0.5 * stipe / (KM_VS * KM_VS * KM_VS), 0.0));
}
`;
const kelpShadow = common + /* wgsl */`
@group(0) @binding(0) var shOut: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(1) var<storage, read_write> ksc: array<u32>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= KSX || id.y >= KSZ) { return; }
  // a blade passes ~30% of red, 24% of green, 7% of blue (fucoxanthin and chlorophyll take the blue)
  let od = -log(vec3f(0.3, 0.24, 0.07));
  var cov = 0.0;
  for (var k = 0u; k < KSY; k++) {
    let ci = (k * KSZ + id.y) * KSX + id.x;
    cov += f32(ksc[ci]) * 0.001;
    ksc[ci] = 0u;
    textureStore(shOut, vec3u(id.x, k, id.y), vec4f(exp(-od * cov), 1.0));
  }
}
`;

// The scene kernel's library (every function the per-pixel tracer uses); the scene kernel and the inspection
// kernel are built from it with different entry points, so each compiles only what it reaches.
const traceLib = common + /* wgsl */`
@group(0) @binding(0) var<uniform> R: RU;
@group(0) @binding(1) var sandTex: texture_2d<f32>;
@group(0) @binding(2) var renderTex: texture_2d<f32>;
@group(0) @binding(3) var flowTex: texture_2d<f32>;
@group(0) @binding(4) var causticTex: texture_2d<f32>;
@group(0) @binding(5) var atlas: texture_3d<f32>;
@group(0) @binding(6) var linSamp: sampler;
@group(0) @binding(7) var<storage, read> rocks: array<vec4f>;
@group(0) @binding(8) var hdrOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(9) var depthOut: texture_storage_2d<r32float, write>;
@group(0) @binding(10) var brkTex: texture_2d<f32>;
@group(0) @binding(11) var<storage, read> props: array<vec4f>;
@group(0) @binding(12) var propAtlas: texture_3d<f32>;
@group(0) @binding(13) var kelpTex: texture_2d<f32>;
@group(0) @binding(14) var sandDetail: texture_2d_array<f32>;
@group(0) @binding(15) var repSamp: sampler;
@group(0) @binding(16) var<storage, read> ropeBuf: array<vec4f>;
@group(0) @binding(17) var duckCol: texture_3d<f32>;   // scanned rubber duck: base colour (sRGB) + roughness
@group(0) @binding(18) var<storage, read> kfBuf: array<vec4f>;   // kelp forest: fronds, nodes, blades (kelpSim, kelpBuild)
@group(0) @binding(19) var sharkCol: texture_3d<f32>;   // leopard shark model: base colour (sRGB) + roughness
@group(0) @binding(20) var kelpShTex: texture_3d<f32>;   // kelp shadow volume (kelpShadow)
@group(0) @binding(21) var<storage, read> kgBuf: array<u32>;   // kelp forest voxel grid
@group(0) @binding(22) var ripTex: texture_2d<f32>;   // wave ripples: height, crest normal (x, z), migration (bedRipple)
// Two-pass scene: the air kernel (trace) writes its colour and the deferred view into the water (the refracted
// ray and its weight) here; the underwater kernel (uwTrace) marches that ray and adds it into hdrOut. Each
// kernel is a separate, smaller compile (they share this library); the clean rooms (inspect) write hdrOut alone.
@group(0) @binding(23) var airOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(24) var uwAOut: texture_storage_2d<rgba32float, write>;   // ray origin, weight rg (half floats)
@group(0) @binding(25) var uwBOut: texture_storage_2d<rgba32float, write>;   // ray direction, weight b + eye-under flag
@group(0) @binding(26) var airIn: texture_2d<f32>;
@group(0) @binding(27) var uwAIn: texture_2d<f32>;
@group(0) @binding(28) var uwBIn: texture_2d<f32>;
// the sky with its clouds, baked once per frame into a lat-long map (skyBake): what reflections and the
// view up through the water surface use (sky() itself stays for the sky seen directly)
@group(0) @binding(29) var skyOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(30) var skyTex: texture_2d<f32>;
@group(0) @binding(31) var kelpDnTex: texture_3d<f32>;   // kelp forest as a medium, per voxel (kelpDens): extinction, mean age
@group(0) @binding(32) var driftTex: texture_2d<f32>;   // sea floor debris: surge drift of loose things on the bed (bedRipple)
@group(0) @binding(33) var modelColTex: texture_3d<f32>;   // baked animal models: base colour (sRGB) + roughness, one 128^3 slab per model slot
@group(0) @binding(34) var<storage, read> rigBuf: array<f32>;   // rig tables per model slot (main.js MODELS, tools/rig_mesh.py)
@group(0) @binding(35) var modelSkinTex: texture_3d<f32>;   // skinned models: bone a, bone b, weight a, weight b per voxel
@group(0) @binding(36) var filmTex: texture_2d_array<f32>;   // runoff film on the rocks (rockFilm): thickness, wetted-path memory

// ---- interactive giant-kelp fronds (rope.js): stipe capsules, a blade angled off one side of every
// link (alternating), and a gas bladder (pneumatocyst) at each blade's base, the way Macrocystis grows
fn ropeBound(j: u32) -> vec4f { return ropeBuf[j * RSTRIDE]; }
fn ellipsoidD(q: vec3f, r: vec3f) -> f32 {
  let k0 = length(q / r); let k1 = length(q / (r * r));
  return k0 * (k0 - 1.0) / max(k1, 1e-6);
}
// x: distance, y: part (0 stipe, 1 blade, 2 bladder)
struct RPH { d: f32, part: f32, n: vec3f, uv: vec2f }
fn ropePart(p: vec3f, j: u32) -> RPH {
  let bnd = ropeBound(j);
  if (bnd.w <= 0.0) { return RPH(1e3, 0.0, vec3f(0.0, 1.0, 0.0), vec2f(0.0)); }
  // the bound encloses every blade, so this is a true lower bound; only use it well clear of the
  // frond, or soft shadows read the jump to the real distance as a near miss (banding)
  let db = length(p - bnd.xyz) - bnd.w;
  if (db > 0.25) { return RPH(db, 0.0, vec3f(0.0, 1.0, 0.0), vec2f(0.0)); }
  var best = RPH(1e3, 0.0, vec3f(0.0, 1.0, 0.0), vec2f(0.0));
  let base = j * RSTRIDE + 1u;
  // link count read from the buffer (always ROPEN - 1): a constant bound gets unrolled by the D3D
  // compiler at every distance query, which made shader compilation take minutes
  let nl = min(u32(ropeBuf[base + ROPEN].z), ROPEN - 1u);
  for (var i = 0u; i < nl; i++) {
    let a = ropeBuf[base + i].xyz; let b = ropeBuf[base + i + 1u].xyz;
    let ba = b - a; let pa = p - a;
    let hh = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-8), 0.0, 1.0);
    let dc = length(pa - ba * hh);
    if (dc - 0.3 > best.d) { continue; }
    let rs = mix(0.0075, 0.0045, f32(i) / f32(ROPEN));
    if (dc - rs < best.d) { best = RPH(dc - rs, 0.0, normalize(pa - ba * hh + vec3f(1e-6, 0.0, 0.0)), vec2f(f32(i) + hh, 0.0)); }
    // blade frame: lies flat when the frond lies flat (side is horizontal)
    let u0 = ba / max(length(ba), 1e-5);
    var side = cross(u0, vec3f(0.0, 1.0, 0.0));
    if (dot(side, side) < 1e-4) { side = vec3f(1.0, 0.0, 0.0); }
    side = normalize(side);
    let sg = select(-1.0, 1.0, (i & 1u) == 0u);
    let bl = a + ba * 0.35 + side * sg * 0.016;
    let dbl = ellipsoidD(p - bl, vec3f(0.013, 0.011, 0.011));
    if (dbl < best.d) { best = RPH(dbl, 2.0, normalize(p - bl), vec2f(0.0)); }
    // limp blades lie back along the stipe (~20 deg), as they do in beach wrack
    let u = normalize(u0 * 0.94 + side * sg * 0.34);
    let w = cross(u, side);
    let c = bl + u * 0.13;
    let q0 = p - c;
    let qu = dot(q0, u);
    // ruffled, tapering blade ~30 cm x 6 cm
    let ph1 = qu * 45.0 + f32(i) * 1.7;
    let ruf = sin(ph1) * 0.0025 * smoothstep(-0.1, 0.12, qu);
    // flat, tapering leaf: a 2D outline (rounded at both ends) extruded 2 mm thick. Unlike a thin
    // ellipsoid its distance stays accurate away from the blade, so shadows don't smear.
    let qv = dot(q0, side) * sg;
    let qw = dot(q0, w) - ruf;
    let wd = 0.02 * (1.0 - 0.3 * smoothstep(0.0, 0.13, qu)) * pow(max(1.0 - (qu / 0.13) * (qu / 0.13), 0.0), 0.35);
    let e2 = length(vec2f(max(abs(qu) - 0.13, 0.0), max(abs(qv) - wd, 0.0))) + min(max(abs(qu) - 0.13, abs(qv) - wd), 0.0);
    let dbd = length(max(vec2f(e2, abs(qw) - 0.0011), vec2f(0.0))) + min(max(e2, abs(qw) - 0.0011), 0.0);
    if (dbd < best.d) {
      // analytic normal of the ruffled sheet (a finite-difference normal straddles the 2 mm blade)
      let dr = cos(ph1) * 0.1125 * smoothstep(-0.1, 0.12, qu);
      best = RPH(dbd, 1.0, normalize(w - u * dr), vec2f(qu / 0.13, qv / max(wd, 0.004)));
    }
  }
  return best;
}
fn ropeDistI(p: vec3f, j: u32) -> f32 { return ropePart(p, j).d; }

${kelpForestLib}
fn shadeKelpForest(p: vec3f, rd: vec3f, eta: f32) -> vec3f {
  let hh = kelpForestH(p);
  var n = hh.n;
  if (dot(n, rd) > 0.0) { n = -n; }
  let part = hh.part; let ag = abs(hh.ag);
  // blade texture pinned to the blade: fine ridges running its length, mottling
  // (9 radians per half width, and blades are 2-4 cm in half width: ~48 cycles per metre)
  let ridge = 0.5 + 0.5 * fadeK(48.0) * sin(hh.uv.y * 9.0 + 0.6 * sin(hh.uv.x * 7.0));
  let mott = vnoise2(hh.uv * vec2f(6.0, 2.0) + vec2f(ag * 13.0, 0.0));
  // olive-brown (Macrocystis blades reflect ~5-15%, a little more in the green-yellow): young blades
  // at the growing tips lighter and more golden, old ones darker
  var base = mix(vec3f(0.16, 0.13, 0.045), vec3f(0.11, 0.08, 0.03), smoothstep(0.0, 0.35, ag));
  base = mix(base, vec3f(0.07, 0.05, 0.02), smoothstep(0.6, 1.0, ag));
  var alb = base * (0.75 + 0.5 * mott) * (0.88 + 0.2 * ridge);
  // the leaf under the hand (its age is stored negative): a warm lift, reddening with its tension
  if (hh.ag < 0.0) { alb = mix(alb, mix(vec3f(0.62, 0.46, 0.14), vec3f(0.62, 0.16, 0.07), clamp(kfBuf[KGR_OFF + 1u].w, 0.0, 1.0)), 0.45); }
  // thin margins look paler; canopy blades bleach lighter in the sun
  let atTop = smoothstep(-0.1, -0.02, p.y - eta);
  alb *= 1.0 + 0.25 * smoothstep(0.75, 1.0, abs(hh.uv.y));
  // old canopy blades carry patches of white, lacy bryozoan crust (Membranipora)
  if (part > 0.5 && part < 1.5) {
    var cover = smoothstep(0.55, 0.95, ag) * (0.35 + 0.65 * atTop);
    if (cover > 0.0) { cover *= smoothstep(0.5, 0.7, vnoise2(hh.uv * vec2f(4.0, 1.5) + vec2f(ag * 31.0, 0.0))); }
    if (cover > 0.0) {
      // the lines cover ~15% of the crust. Once a pixel is wider than a line it is drawn wider and dimmer in
      // proportion, which keeps that share, and past ~2 mm per pixel (the cells' own limit) only the share is left
      var lace = 0.15;
      let laceF = fadeK(240.0);
      if (laceF > 0.0) {
        let laceW = max(0.12, 360.0 * gFoot);
        lace = mix(0.15, (0.12 / laceW) * (1.0 - smoothstep(0.0, laceW, worleyEdge(hh.uv * vec2f(60.0, 9.0)))), laceF);
      }
      alb = mix(alb, vec3f(0.55, 0.53, 0.47), cover * (0.35 + 0.65 * lace));
    }
  }
  if (part < 0.5) {
    // stipe: dark brown low down, olive higher, golden toward the growing tip; fine bands along it; old
    // lower stipes crusted with pale bryozoans and hydroids
    var sc = mix(vec3f(0.07, 0.05, 0.022), vec3f(0.12, 0.09, 0.032), smoothstep(0.0, 0.4, ag));
    sc = mix(sc, vec3f(0.2, 0.15, 0.05), smoothstep(0.55, 1.0, ag));
    sc *= 0.8 + 0.4 * vnoise2(vec2f(hh.uv.x * 30.0, hh.uv.y * 50.0));
    let crust = smoothstep(0.3, 0.0, ag) * smoothstep(0.55, 0.8, vnoise2(vec2f(hh.uv.x * 120.0, hh.uv.y * 90.0)));
    alb = mix(sc, vec3f(0.42, 0.4, 0.34), crust * 0.6);
  }
  if (part > 1.5 && part < 2.5) {
    // gas float: smooth amber-olive, darker on its stalk, lighter where it swells
    alb = mix(vec3f(0.11, 0.08, 0.03), vec3f(0.34, 0.26, 0.08), smoothstep(0.1, 0.8, hh.uv.x));
  }
  if (part > 2.5) { alb = vec3f(0.08, 0.06, 0.03) * (0.7 + 0.6 * mott); }
  if (p.y < eta) {
    // under water: direct (caustic-dappled) and sky light, plus sunlight passing through the thin
    // blades, which is what makes kelp glow gold from below
    // the lookup starts above this blade's own soft shadow edge
    gKsLift = 0.08; gInWater = true; gNoSS = true;
    var col = lightUnder(p, n, alb, eta, 1.0);
    gNoSS = false;
    let depth = max(eta - p.y, 0.0);
    let Ts = exp(-gKd * depth / max(-gRs.y, 0.1)) * gSunTrans;
    // the caustic pattern at this blade: the bed's, carried back up the refracted sun ray (the same place
    // lightUnder and the far medium read it)
    let toBedK = max(p.y - Sd(p.xz), 0.0);
    let caK = CA(p.xz + gRs.xz * (toBedK / max(-gRs.y, 0.1)));
    // (only on the side facing away from the sun: the sunlit face shows its diffuse reflection).
    // Transmission falls off through the thickness, more at grazing views: darker, richer rims
    if (part > 0.5 && part < 1.5 && dot(n, gRs) > 0.0) {
      let tr = vec3f(0.3, 0.2, 0.04) * mix(1.2, 0.7, smoothstep(0.2, 1.0, ag)) * exp(-0.35 / max(abs(dot(n, rd)), 0.15));
      col += tr * gSun * Ts * caK * kelpShade(p) * dot(n, gRs) * 0.9;
    }
    // a faint sheen: blade tissue against water reflects only ~0.3% head-on
    col += gSun * Ts * kelpShade(p) * ggx(n, -rd, -gRs, 0.38, 0.003) * select(0.0, 1.0, part > 0.5 && part < 1.5);
    if (part < 0.5 || (part > 1.5 && part < 2.5)) {
      // stipes and floats are thin wet tissue: backlit, light comes through them warm (a float most of
      // all, only its thin wall is in the way), and it wraps round to their shaded side
      let isFloat = part > 1.5;
      let tl = translucency(n, rd, -gRs, select(0.009, 0.002, isFloat), 0.006);
      let ksh = kelpShade(p);
      col += alb * vec3f(1.6, 1.2, 0.55) * gSun * Ts * caK * ksh * tl * 1.4;
      col += alb * gSun * Ts * ksh * (dot(n, -gRs) * 0.5 + 0.5) * 0.15;
      // a float is smooth and glossy: a small wet highlight
      if (isFloat) { col += gSun * Ts * ksh * ggx(n, -rd, -gRs, 0.16, 0.02) * 0.8; }
    }
    gKsLift = 0.015; gInWater = false;
    return col;
  }
  // floating canopy in the air: wet, so darker, with a glossy sheen; floats and stipes glow when backlit
  let L = R.sunDir.xyz;
  var col = alb * 0.7 * (gSun * max(dot(n, L), 0.0) + skyAmb(n));
  col += gSun * ggx(n, -rd, L, select(0.18, 0.12, part > 1.5 && part < 2.5), 0.04) * select(0.6, 1.0, part > 1.5 && part < 2.5);
  if (part < 0.5 || (part > 1.5 && part < 2.5)) {
    col += alb * vec3f(1.6, 1.2, 0.55) * gSun * translucency(n, rd, L, select(0.009, 0.002, part > 1.5), 0.006) * 1.2;
  }
  return col;
}
// what the blades at p send back along -rd, per unit of the medium's extinction: the blade albedo of the
// voxel's mean age under the light there (sun through the canopy's shadow and the caustic dapple, the water's
// glow, the sky), and the amber light that comes through the thin blades when the sun is behind them.
// Plates facing the eye at every angle: half of them catch the sun when it is behind the eye, none when it
// is behind them.
fn kelpCloudLight(p: vec3f, rd: vec3f, ag: f32, st: f32, eta: f32) -> vec3f {
  var alb = mix(vec3f(0.16, 0.13, 0.045), vec3f(0.11, 0.08, 0.03), smoothstep(0.0, 0.35, ag));
  alb = mix(alb, vec3f(0.07, 0.05, 0.02), smoothstep(0.6, 1.0, ag));
  let depth = max(eta - p.y, 0.0);
  // old canopy blades carry the pale bryozoan crust (shadeKelpForest): its share of their area
  let atTop = smoothstep(-0.1, -0.02, p.y - eta);
  alb = mix(alb, vec3f(0.55, 0.53, 0.47), smoothstep(0.55, 0.95, ag) * (0.35 + 0.65 * atTop) * 0.3);
  // the stipes' share: brown round rods, which show less lit area than plates and pass little light through
  alb = mix(alb, vec3f(0.09, 0.07, 0.027), st);
  let Ts = exp(-gKd * depth / max(-gRs.y, 0.1)) * gSunTrans;
  let toBed = max(p.y - Sd(p.xz), 0.0);
  let ca = CA(p.xz + gRs.xz * (toBed / max(-gRs.y, 0.1)));
  let dap = mix(1.0, ca * ca * 1.1 + 0.05, sqrt(clamp(depth / max(depth + toBed, 0.01), 0.0, 1.0)) * 0.85 + 0.15);
  let ks = kelpShade(p);
  let Es = gSun * Ts * dap * ks;
  let cosv = dot(rd, gRs);
  let glow = R.scatter.xyz / gSigT * gSun * Ts * 0.14 * PI * 0.6 * (0.35 + 0.65 * ks);
  var col = alb * (Es * 0.5 * (1.0 + cosv) + skyAmb(vec3f(0.0, 1.0, 0.0)) * 0.8 * exp(-gKd * depth) * 0.6 + glow) * R.dbgB.y;
  let tr = vec3f(0.3, 0.2, 0.04) * mix(1.2, 0.7, smoothstep(0.2, 1.0, ag)) * 0.56;
  col += tr * Es * 0.25 * (1.0 - cosv) * 0.9 * R.dbgB.z * (1.0 - 0.7 * st);
  return col;
}
var<private> gRopeMask: u32 = 0u;
fn ropeRayMask(ro: vec3f, rd: vec3f, tmax: f32) -> u32 {
  var m = 0u;
  for (var j = 0u; j < NROPE; j++) {
    let bnd = ropeBound(j);
    if (bnd.w <= 0.0) { continue; }
    let oc = ro - bnd.xyz;
    let t = clamp(-dot(oc, rd), 0.0, tmax);
    let q = oc + rd * t;
    if (dot(q, q) < bnd.w * bnd.w) { m |= 1u << j; }
  }
  return m;
}
// x: distance to the nearest masked frond, y: its index
fn ropeDist(p: vec3f) -> vec2f {
  var best = vec2f(1e3, -1.0);
  var m = gRopeMask;
  loop {
    if (m == 0u) { break; }
    let j = firstTrailingBit(m);
    m &= m - 1u;
    let d = ropeDistI(p, j);
    if (d < best.x) { best = vec2f(d, f32(j)); }
  }
  return best;
}
// sun shadow cast by the fronds (used for the sand only)
fn ropeShadow(p: vec3f, l: vec3f) -> f32 {
  gRopeMask = ropeRayMask(p, l, 3.0);
  if (gRopeMask == 0u) { return 1.0; }
  var res = 1.0; var t = 0.01;
  let nI = i32(R.lim2.y);
  for (var i = 0; i < nI; i++) {
    let d = ropeDist(p + l * t).x;
    res = min(res, 12.0 * d / t);
    if (res < 0.01) { return 0.0; }
    t += clamp(d * 0.9, 0.004, 0.3);
    if (t > 3.0) { break; }
  }
  return clamp(res, 0.0, 1.0);
}

// ---- water bucket (tool): a yellow beach pail held over the cursor; tipped, it pours a stream that
// thins and wobbles as it falls. x: distance, y: part (0 stream, 1 pail)
fn bucketPouring() -> bool { return abs(R.misc6.w - 2.0) < 0.5 || R.misc6.w > 3.5; }
fn bucketFrame() -> mat3x3f {
  let pouring = bucketPouring();
  let u = select(vec3f(0.0, 1.0, 0.0), normalize(vec3f(0.8, -0.35, 0.0)), pouring);
  let v = normalize(cross(u, vec3f(0.0, 0.0, 1.0)));
  return mat3x3f(u, v, cross(u, v));
}
fn bucketTop() -> vec3f { return vec3f(R.misc6.x, R.misc6.z + 0.6, R.misc6.y); }
fn bucketDist(p: vec3f) -> vec2f {
  if (R.misc6.w < 0.5) { return vec2f(1e3, 1.0); }
  let top = bucketTop();
  var best = vec2f(1e3, 1.0);
  // pail: open tapered shell with a base, tipped so its lip sits just above the stream
  let F = bucketFrame();
  let pouring = bucketPouring();
  let c = top + select(vec3f(0.0, 0.12, 0.0), vec3f(-0.11, 0.06, 0.0), pouring);
  let q = p - c;
  let h = dot(q, F[0]);
  let r = length(q - F[0] * h);
  let rad = 0.085 + 0.02 * clamp(h / 0.1, -1.0, 1.0);
  let wall = max(abs(r - rad) - 0.004, abs(h) - 0.1);
  let base = max(r - rad, abs(h + 0.1) - 0.004);
  let rim = length(vec2f(r - rad, h - 0.1)) - 0.007;
  best = vec2f(min(min(wall, base), rim), 1.0);
  if (pouring && R.misc6.w < 2.5) {
    // stream from the lip down to the ground (water only: poured sand is drawn as falling grains)
    let ground = R.misc6.z;
    let d2 = p.xz - top.xz;
    let fall = clamp(top.y - p.y, 0.0, 1.0);
    let rs = 0.016 / pow(1.0 + 6.0 * fall, 0.25) + 0.0025 * sin(p.y * 45.0 - R.camPos.w * 38.0);
    let ds = max(length(d2 + vec2f(sin(p.y * 13.0 + R.camPos.w * 9.0) * 0.004, 0.0)) - rs, max(p.y - top.y, ground - 0.01 - p.y));
    if (ds < best.x) { best = vec2f(ds, 0.0); }
  }
  return best;
}
fn shadeBucket(p: vec3f, rd: vec3f) -> vec3f {
  let e = 0.001;
  let k = vec2f(1.0, -1.0);
  var n = normalize(k.xyy * bucketDist(p + k.xyy * e).x + k.yyx * bucketDist(p + k.yyx * e).x +
                    k.yxy * bucketDist(p + k.yxy * e).x + k.xxx * bucketDist(p + k.xxx * e).x);
  if (dot(n, rd) > 0.0) { n = -n; }
  let L = R.sunDir.xyz;
  let F = fresnel(dot(n, -rd));
  let sandB = R.misc6.w > 2.5;
  if (bucketDist(p).y < 0.5 && sandB) {
    // falling dry sand: a matte, grainy column with flecks of light, catching the sun
    let gr = hash3i(vec3i(vec3f(p.x * 900.0, p.y * 900.0 + R.camPos.w * 1800.0, p.z * 900.0)));
    let alb = vec3f(0.55, 0.48, 0.37) * (0.75 + 0.5 * gr);
    let sh = softShadow(p + n * 0.01, L);
    return alb * (gSun * (max(dot(n, L), 0.0) * 0.8 + 0.25) * sh + skyAmb(n));
  }
  if (bucketDist(p).y < 0.5) {
    // falling water: sky reflection, see-through tint of what is behind, white where it's aerated
    let aer = smoothstep(0.25, 0.0, p.y - R.misc6.z);
    var col = F * skyR(reflect(rd, n)) + (1.0 - F) * (gAmbUp * 0.35 + gSun * 0.12) * vec3f(0.8, 0.92, 1.0);
    col += gSun * ggx(n, -rd, L, 0.06, 0.02);
    return mix(col, (gSun * max(L.y, 0.2) + gAmbUp) * 0.8, aer * 0.6);
  }
  let alb = select(vec3f(0.85, 0.58, 0.04), vec3f(0.75, 0.08, 0.05), sandB);
  let sh = softShadow(p + n * 0.01, L);
  return alb * (gSun * max(dot(n, L), 0.0) * sh + skyAmb(n)) + gSun * sh * ggx(n, -rd, L, 0.25, 0.05) + skyR(reflect(rd, n)) * F * 0.3;
}
${propCommon}
${propShapeLib}
${propTraceLib}
${rockLib}

var<private> gSun: vec3f;
var<private> gAmbUp: vec3f;
var<private> gSigT: vec3f;
var<private> gKd: vec3f;
var<private> gRs: vec3f;
var<private> gSunTrans: f32;
var<private> gSunVis: f32 = 1.0;
var<private> gSunSky: vec3f = vec3f(0.0);   // the sun above the cloud layer (the sky's own light; the gobo never dims it)
var<private> gJit: f32 = 0.5;   // per-pixel, per-frame random in [0, 1)
var<private> gEyeUnder: bool = false;
var<private> gUwT: f32 = 0.0;   // how far the underwater march went (for the suspended particles in front)
var<private> gInWater: bool = false;   // shading something that floats or swims in the water column

const BR = vec3f(0.058, 0.135, 0.331);
const BM = vec3f(0.021, 0.021, 0.021);
// ozone (Chappuis band) absorbs green-yellow: turns long sunset light paths orange-pink, not olive
const BO = vec3f(0.016, 0.034, 0.002);
const IOR: f32 = 1.333;

// x mirrors past the side walls (identity inside the box). The walls are closed, so the mirrored water is a
// continuous solution: in the seated view the beach and surf carry on to the left and right.
fn mirU(u: f32) -> f32 { return 1.0 - abs(1.0 - fract(u * 0.5) * 2.0); }
fn uvOf(xz: vec2f) -> vec2f { return vec2f(mirU(xz.x / WX), xz.y / LZ); }
fn Sd(xz: vec2f) -> f32 { return textureSampleLevel(sandTex, linSamp, uvOf(xz), 0.0).r; }
fn RT(xz: vec2f) -> vec4f { return textureSampleLevel(renderTex, linSamp, uvOf(xz), 0.0); }
// seaweed: height (m) above the sand or water it lies on, dryness
fn KT(xz: vec2f) -> vec2f { return textureSampleLevel(kelpTex, linSamp, uvOf(xz), 0.0).rg; }
fn kelpSurf(xz: vec2f) -> f32 { return max(Sd(xz), RT(xz).x) + KT(xz).x; }
fn CA(xz: vec2f) -> f32 {
  if (R.misc2.z < 0.5) { return 1.0; }
  return textureSampleLevel(causticTex, linSamp, uvOf(xz), 0.0).r;
}
fn fresnel(c: f32) -> f32 { return 0.02 + 0.98 * pow(1.0 - clamp(c, 0.0, 1.0), 5.0); }
// Sunlight left after the kelp forest above this point (rgb: blades let a little gold-green light
// through), from the kelp shadow volume. gKsLift moves the lookup toward the sun so a blade being
// shaded doesn't shadow itself.
var<private> gKsLift: f32 = 0.015;
fn kelpShade(p: vec3f) -> vec3f {
  if (R.misc7.y <= 0.0) { return vec3f(1.0); }
  let q = p - gRs * gKsLift;
  let yt = R.misc3.z + KS_UP;
  let dd = yt - q.y;
  if (dd <= 0.0) { return vec3f(1.0); }
  let top = q.xz - gRs.xz / max(-gRs.y, 0.1) * dd;
  let dl = (yt - KS_YBOT) / f32(KSY - 1u);
  let uvw = vec3f((top.x - KS_X0) / (f32(KSX) * KS_DX), (dd / dl + 0.5) / f32(KSY), (top.y - KS_Z0) / (f32(KSZ) * KS_DX));
  if (any(uvw < vec3f(0.0)) || any(uvw > vec3f(1.0))) { return vec3f(1.0); }
  return textureSampleLevel(kelpShTex, linSamp, uvw, 0.0).rgb;
}

// Rocks and props between a point in the water and the sun (coarse: a five-step sphere trace up the refracted
// sun ray, about every 1.3 m of march): the beam term of the water's glow is cut behind them, so the light shafts stop
// at a rock, a shark or a boat's hull instead of passing through (R3 item 6)
var<private> gSunOcc: f32 = 1.0;
fn sunOcc(p: vec3f) -> f32 {
  let up = -gRs;
  let m0 = gMask;
  // (the pad only has to exceed the widest tolerance below, 0.23 m at the 3 m reach, so the mask never pops)
  gMask = rayMask(p, up, 3.0, 0.25) & ~gSkip;
  var o = 1.0;
  if (gMask != 0u) {
    var tt = 0.12 + 0.06 * gJit;
    for (var k = 0; k < 5; k++) {
      let d = rockDist(p + up * tt).x;
      // the penumbra widens with distance, and the far end of the reach fades out so a shadow never stops in a band
      o = min(o, mix(clamp(d / (0.08 + 0.05 * tt), 0.0, 1.0), 1.0, smoothstep(1.8, 3.0, tt)));
      // fully shaded, or nothing can lie within the rest of the reach
      if (o < 0.02 || d > 3.0 - tt) { break; }
      // (capped: outside a rock's box the distance is only approximate)
      tt += clamp(d, 0.15, 0.7);
    }
  }
  gMask = m0;
  return o;
}
fn airmass(c: f32) -> f32 {
  let cc = clamp(c, 0.0, 1.0);
  let zd = acos(cc) * 57.2958;
  return 1.0 / (cc + 0.15 * pow(max(93.885 - zd, 0.01), -1.253));
}
fn sunLight() -> vec3f { return R.sunCol.rgb; }
// the sky's light on the scene, from the sky map itself, clouds and all: up, toward the sun and away from it
var<private> gAmbSun: vec3f = vec3f(0.0);
var<private> gAmbAway: vec3f = vec3f(0.0);
fn mapAt(d: vec3f, lvl: f32) -> vec3f {
  let u = atan2(d.z, d.x) * 0.15915494 + 0.5;
  let v = acos(clamp(d.y, -1.0, 1.0)) * 0.31830989;
  let hr = 0.5 * exp2(ceil(lvl)) / 256.0;
  return textureSampleLevel(skyTex, repSamp, vec2f(u, clamp(v, hr, 1.0 - hr)), lvl).rgb;
}
fn ambSetup() {
  let h = normalize(R.sunTrue.xz + vec2f(1e-5, 0.0));
  let k = mix(0.55, 0.36, smoothstep(0.0, 0.35, R.sunTrue.y));
  let up = mapAt(vec3f(0.0, 1.0, 0.0), 5.0);
  gAmbSun = mapAt(normalize(vec3f(h.x, 0.32, h.y)), 5.0) * k;
  gAmbAway = mapAt(normalize(vec3f(-h.x, 0.32, -h.y)), 5.0) * k;
  gAmbUp = mix(up * k, (gAmbSun + gAmbAway) * 0.5 * 0.8 + up * k * 0.2, 1.0 - smoothstep(0.0, 0.35, R.sunTrue.y));
}
${cloudLib}
// the same sky from the per-frame map: one fetch instead of ~15 noise evaluations (and one inlined copy of
// the sky code per call site for the shader compiler); lat-long, wrapping in azimuth
fn skyR(rd: vec3f) -> vec3f {
  let u = atan2(rd.z, rd.x) * 0.15915494 + 0.5;
  let v = acos(clamp(rd.y, -1.0, 1.0)) * 0.31830989;
  return textureSampleLevel(skyTex, repSamp, vec2f(u, clamp(v, 0.002, 0.998)), 0.0).rgb;
}
// the sky as a rough surface reflects it: a mip of the map (skyMip), level from roughness
fn skyRough(rd: vec3f, rough: f32) -> vec3f {
  let u = atan2(rd.z, rd.x) * 0.15915494 + 0.5;
  let v = acos(clamp(rd.y, -1.0, 1.0)) * 0.31830989;
  let lvl = clamp(rough * 7.0, 0.0, 5.0);
  // half a row of the coarser mip in use: repSamp repeats in V too, and past this the filter would wrap through the
  // pole and blend the zenith row with the sea row at the other end of the map
  let hr = 0.5 * exp2(ceil(lvl)) / 256.0;
  return textureSampleLevel(skyTex, repSamp, vec2f(u, clamp(v, hr, 1.0 - hr)), lvl).rgb;
}
fn stars(rd: vec3f) -> vec3f {
  if (R.misc3.x < 0.01 || rd.y < 0.0) { return vec3f(0.0); }
  // one star at most per cell of a Lambert equal-area map of the upper hemisphere: the same star density everywhere
  // and no pole. The jitter keeps a star's disc inside its cell. Size is measured on the sphere, so every star has
  // the same round disc and only its brightness varies.
  let p = rd.xz * sqrt(2.0 / (1.0 + rd.y));
  let ci = vec2i(floor(p * 220.0));
  let h = hash2i(ci);
  if (h < 0.996) { return vec3f(0.0); }
  let ctr = (vec2f(ci) + 0.35 + vec2f(hash2i(ci + vec2i(17, 5)), hash2i(ci + vec2i(3, 29))) * 0.3) / 220.0;
  let r2 = dot(ctr, ctr);
  let sd = vec3f(ctr.x, 0.0, ctr.y) * sqrt(max(1.0 - r2 * 0.25, 0.0)) + vec3f(0.0, 1.0 - r2 * 0.5, 0.0);
  let s = smoothstep(0.996, 1.0, h) * (1.0 - smoothstep(0.0, 0.0016, length(rd - sd)));
  // extinction through the air, about a quarter of a magnitude per airmass, referred to the zenith
  return vec3f(0.8, 0.85, 1.0) * s * 0.6 * R.misc3.x * exp(-0.23 * (airmass(rd.y) - 1.0));
}
fn sunDisk(rd: vec3f) -> vec3f {
  let mu = dot(rd, R.sunDir.xyz);
  return gSun * 60.0 * smoothstep(0.99985, 0.99995, mu) * smoothstep(-0.0005, 0.0015, rd.y);   // (cut by the sea horizon)
}
// sky seen through refraction and other secondary rays: the baked map (one fetch, and no inlined copy of the cloud
// noise in the pixel kernels)
fn background(rd: vec3f) -> vec3f {
  if (R.camFwd.w > 0.5) { return skyR(rd) + sunDisk(rd) * gSunVis * gSunVis + stars(rd); }
  return backgroundStudio(rd);
}
// Studio backdrop: deep black, a faint lift toward the top so the edges of the box read
fn backgroundStudio(rd: vec3f) -> vec3f {
  return mix(vec3f(0.002, 0.002, 0.0022), vec3f(0.009, 0.009, 0.0095), smoothstep(-0.3, 0.9, rd.y));
}
// Diffuse light arriving from every direction: the sky above, and below the horizon the light the
// sunlit ground bounces back up (one-bounce global illumination). Sunlit beach sand reflects ~35-45%
// of the sun as a warm fill, which is what keeps real shadows and undersides warm and readable
// instead of dark and blue.
fn skyAmb(n: vec3f) -> vec3f {
  let ground = vec3f(0.42, 0.37, 0.29) * (gSun * max(R.sunDir.y, 0.0) + gAmbUp * 0.5) * 0.85;
  let up = n.y * 0.5 + 0.5;
  // warm from the sunset side, blue from the land side: a single sky colour can't do dusk
  let side = dot(normalize(n.xz + vec2f(1e-5, 0.0)), normalize(R.sunTrue.xz + vec2f(1e-5, 0.0))) * 0.5 + 0.5;
  let sky = mix(mix(gAmbAway, gAmbSun, side), gAmbUp, clamp(abs(n.y) * 1.2, 0.0, 1.0));
  return mix(ground, sky, smoothstep(0.0, 1.0, up));
}
fn ggx(n: vec3f, v: vec3f, l: vec3f, rough: f32, f0: f32) -> f32 {
  let hv = normalize(v + l);
  let nl = max(dot(n, l), 0.0);
  let nv = max(dot(n, v), 1e-4);
  let nh = max(dot(n, hv), 0.0);
  let vh = max(dot(v, hv), 0.0);
  let a = rough * rough; let a2 = a * a;
  let dd = nh * nh * (a2 - 1.0) + 1.0;
  let D = a2 / (PI * dd * dd);
  let vis = 0.5 / (nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2) + 1e-5);
  let F = f0 + (1.0 - f0) * pow(1.0 - vh, 5.0);
  return min(D * vis * F * nl, 60.0);
}

// ---- materials
// La Jolla Shores sand: fine, warm grey-beige quartz/feldspar with scattered dark (magnetite) and
// bright (mica/quartz) grains; broad trampled and wind-sorted variations.
fn sandAlbedo(xz: vec2f) -> vec3f {
  let n1 = fbm2(xz * 0.9, 4);
  let n2 = vnoise2(xz * 55.0);
  let n3 = fbm2(xz * 3.5 + 4.0, 3);
  // individual grains: one per 4.5 mm cell, a round fleck at a random spot and size within it (a whole
  // cell per grain showed as little squares up close)
  let gc = xz * 220.0;
  let ci = vec2i(floor(gc));
  let grain = hash2i(ci);
  let gj = vec2f(hash2i(ci + vec2i(17, 5)), hash2i(ci + vec2i(3, 29))) * 0.5 + 0.25;
  let gr = 0.16 + 0.14 * hash2i(ci + vec2i(41, 7));
  let fleck = 1.0 - smoothstep(gr * 0.55, gr, length(fract(gc) - gj));
  var a = vec3f(0.47, 0.415, 0.33) * (0.84 + 0.3 * n1) * (0.9 + 0.2 * mix(0.5, n2, fadeK(55.0)));
  a = mix(a, vec3f(0.36, 0.33, 0.29), smoothstep(0.55, 0.8, n3) * 0.45);    // greyer patches
  // (fine 0.2 mm sand: grains blend into a soft texture, the darker and lighter ones only faintly)
  let fg = fadeK(220.0);   // (one grain per 4.5 mm: past ~2 cm per pixel they are a mean tint)
  a = mix(a, vec3f(0.2, 0.19, 0.17), mix(0.005, smoothstep(0.93, 1.0, grain) * fleck * 0.3, fg));   // dark heavy-mineral grains
  a = mix(a, vec3f(0.6, 0.56, 0.48), mix(0.003, (1.0 - smoothstep(0.0, 0.05, grain)) * fleck * 0.25, fg));   // bright grains (5%)
  return a;
}
// fine surface relief that the 2.5 cm heightfield can't hold: grain roughness and footprint scuffs
fn sandMicroNormal(xz: vec2f, n: vec3f, foot: f32) -> vec3f {
  let k = 1.0 - smoothstep(0.004, 0.02, foot);   // fade with distance (no shimmer)
  if (k <= 0.0) { return n; }
  let e = 0.004;
  let f = fbm2(xz * 38.0, 3) * 0.6 + fbm2(xz * 7.0 + 9.0, 3) * 0.4;
  let gx = fbm2((xz + vec2f(e, 0.0)) * 38.0, 3) * 0.6 + fbm2((xz + vec2f(e, 0.0)) * 7.0 + 9.0, 3) * 0.4 - f;
  let gz = fbm2((xz + vec2f(0.0, e)) * 38.0, 3) * 0.6 + fbm2((xz + vec2f(0.0, e)) * 7.0 + 9.0, 3) * 0.4 - f;
  return normalize(n - vec3f(gx, 0.0, gz) / e * 0.012 * k);
}
// Trampled dry sand: scattered oval footprints (heel/toe pits with a pushed-up rim) at random headings.
fn footH(xz: vec2f) -> f32 {
  let S = 0.5;
  let c0 = floor(xz / S);
  var h = 0.0;
  for (var dz = -1; dz <= 1; dz++) {
    for (var dx = -1; dx <= 1; dx++) {
      let c = c0 + vec2f(f32(dx), f32(dz));
      let r = hash2i(vec2i(c));
      if (r > 0.7) { continue; }
      let r2 = hash2i(vec2i(c) + vec2i(71, 13));
      let r3 = hash2i(vec2i(c) + vec2i(5, 97));
      let ctr = (c + vec2f(r2, r3)) * S;
      let a = r * 15.0 + r2 * 3.0;
      let d0 = xz - ctr;
      let q = vec2f(d0.x * cos(a) + d0.y * sin(a), -d0.x * sin(a) + d0.y * cos(a));
      // toe and heel lobes; older prints (high r3) are softer and shallower
      let toe = length((q - vec2f(0.045, 0.0)) / vec2f(0.075, 0.048));
      let heel = length((q + vec2f(0.075, 0.0)) / vec2f(0.05, 0.036));
      // dry sand slumps into the print: ragged, soft-walled, barely any rim
      let d = min(toe, heel) + (vnoise2(xz * 45.0 + c * 7.0) - 0.5) * 0.35;
      let depth = mix(0.016, 0.004, r3);
      h += -depth * (1.0 - smoothstep(0.2, 1.05, d)) + depth * 0.12 * smoothstep(0.9, 1.15, d) * (1.0 - smoothstep(1.15, 1.6, d));
    }
  }
  return h;
}
// A busy summer beach: loose dry sand on the berm is churned by feet into soft, rounded, pillowy mounds
// and hollows (dry sand slumps, so there are no sharp crests).
fn churnH(xz: vec2f) -> f32 {
  return (vnoise2(xz * 4.0) - 0.5) * 0.04 + (vnoise2(xz * 8.5 + 3.1) - 0.5) * 0.018
       + (vnoise2(xz * 17.0 + 7.7) - 0.5) * 0.004;
}
// ---------------------------------------------------------------- beach shells (La Jolla Shores)
// What the swash leaves at La Jolla Shores (San Diego shell guides, the Torrey Pines reserve's sandy-shore
// notes): Gould's bean clam (Donax gouldii: 1.5-2.5 cm, glossy, white, yellow, tan or purple, often rayed),
// the purple olive snail (Callianax biplicata: 2-3 cm, polished violet-grey), sand dollar tests (Dendraster
// excentricus: 5-7 cm, bleached, the five-petal "flower" off centre) whole and broken, wavy chione clams
// (Chione undatella: 3-5.5 cm, cream, wavy concentric ridges crossed by ribs), now and then a Pismo clam
// (Tivela stultorum: up to 11 cm, glossy buff with brown rays), and above all worn pieces of them.
// Two grids: small shells (8 cm cells) and big ones (32 cm cells), at most one per cell and wholly inside it,
// so a point only looks at one cell per grid. Sparse and patchy, gathered along the strandline at the top
// of the swash; under water the small ones settle in the ripple troughs.
// Each shell is a little heightfield on the sand: a valve lies convex side up (a quarter cupped up, some
// holding sand), a snail on its side, a sand dollar flat (some upside down); all sunk in a little.
// Level of detail, by the shell's size on screen:
//  - near (more than ~8 px): the ray is met with the shell's true shape (outline, silhouette, it hides the
//    sand behind it); sculpture in the normal, gloss, its shadow and a darker contact rim on the sand;
//  - mid: the same shape and pattern as a normal map where the ray met the sand (no silhouette), with
//    sculpture finer than a pixel faded out;
//  - far (under ~2 px): faded out (it would be far less than a pixel's worth of colour, only sparkle).
struct ShellI { c: vec2f, ax: vec2f, sz: f32, sp: i32, seed: f32, bury: f32, cup: f32, brk: f32, wear: f32 }
struct ShellS { h: f32, sand: f32, alb: vec3f, rough: f32, thin: f32 }
struct ShellHit { s: ShellI, e: ShellS }
var<private> gTray: bool = false;   // clean room shell tray (trayShell) in place of the beach
var<private> gUwDir: vec3f = vec3f(0.0, -1.0, 0.0);   // the ray's direction in the water (shells under water)
fn shellNone() -> ShellI { return ShellI(vec2f(0.0), vec2f(1.0, 0.0), 0.0, 0, 0.0, 0.0, 0.0, 0.0, 0.0); }
fn shellGrid(lv: i32) -> f32 {
  if (gTray) { return 0.1; }
  return select(0.08, 0.32, lv == 1);
}
// how many shells lie around c (times each grid's base rate, up to ~3)
fn shellDensity(c: vec2f, lv: i32) -> f32 {
  let y = Sd(c);
  let tide = R.misc3.z;
  // the swash-washed beach face and the bed below it; a few bleached ones left on the berm above
  let zone = mix(0.12, 1.0, 1.0 - smoothstep(tide + 0.55, tide + 0.8, y)) * (1.0 - smoothstep(tide + 1.2, tide + 1.6, y));
  if (zone <= 0.0) { return 0.0; }
  let pch = 0.25 + 0.75 * smoothstep(0.35, 0.7, vnoise2(c * 0.7 + vec2f(3.1, 7.7)));
  // the strandline: where the swash runs out it drops what it carried
  let sl = y - tide - 0.5 - (vnoise2(vec2f(c.x * 0.5, 2.0)) - 0.5) * 0.08;
  let strand = 2.0 * exp(-sl * sl / 0.006) * (0.4 + 0.6 * vnoise2(vec2f(c.x * 1.7, 5.0)));
  var d = zone * pch * (1.0 + strand);
  if (lv == 0 && y < tide - 0.1) { d *= 0.3 + 1.4 * bedRipple(c).w; }
  return d * R.dbgA.x;   // (?shells=N scales how many there are)
}
// The clean room's shell tray: a row per kind (bean clam, purple olive, sand dollar, wavy chione, Pismo
// clam, pieces); left to right: two whole ones, cupped (inside up; olive aperture up; sand dollar upside
// down), half buried, broken, sun-worn.
fn trayShell(ci: vec2i) -> ShellI {
  var s = shellNone();
  if (ci.x < 0 || ci.y < 0 || ci.x > 5 || ci.y > 5) { return s; }
  let row = 5 - ci.y; let col = 5 - ci.x;
  s.c = (vec2f(ci) + 0.5) * 0.1;
  let a = 0.3 + f32(col) * 0.7 + f32(row) * 0.4;
  s.ax = vec2f(cos(a), sin(a));
  s.seed = fract(f32(col) * 0.237 + f32(row) * 0.291 + 0.05);
  // (the Pismo row is sized so a cupped valve's wider flank, 0.655 shell lengths along x here, stays inside the 0.1 m tray cell)
  var sizes = array<f32, 6>(0.022, 0.026, 0.065, 0.045, 0.076, 0.034);
  s.sz = sizes[row];
  if (row < 5) {
    s.sp = row;
    if (col == 2) { s.cup = 1.0; }
    if (col == 3) { s.bury = 0.45; }
    if (col == 4) { s.brk = 1.0; s.wear = 0.4; }
    if (col == 5) { s.wear = 0.9; }
  } else {
    var kinds = array<i32, 6>(0, 3, 4, 2, 3, 4);
    s.sp = kinds[col];
    s.brk = 2.0; s.wear = 0.5 + 0.08 * f32(col); s.cup = select(0.0, 1.0, col == 4);
  }
  return s;
}
// the shell in grid cell ci (sz 0: none)
fn shellCell(ci: vec2i, lv: i32) -> ShellI {
  if (gTray) { if (lv == 0) { return trayShell(ci); } return shellNone(); }
  var s = shellNone();
  let S = shellGrid(lv);
  let k = ci + select(vec2i(0), vec2i(7919, -3571), lv == 1);
  let base = select(0.1, 0.1, lv == 1);
  let h0 = hash2i(k + vec2i(19, 3));
  if (h0 > base * 3.0) { return s; }
  if (h0 > base * shellDensity((vec2f(ci) + 0.5) * S, lv)) { return s; }
  let h1 = hash2i(k + vec2i(4, 41)); let h2 = hash2i(k + vec2i(77, 8)); let h3 = hash2i(k + vec2i(31, 47));
  let h4 = hash2i(k + vec2i(57, 11)); let h5 = hash2i(k + vec2i(2, 83)); let h6 = hash2i(k + vec2i(13, 2));
  let h7 = hash2i(k + vec2i(41, 7)); let h8 = hash2i(k + vec2i(9, 61)); let h9 = hash2i(k + vec2i(23, 19));
  s.seed = hash2i(k + vec2i(71, 3));
  if (lv == 0) {
    // small: bean clams, olives and pieces (sizes skewed small)
    if (h1 < 0.38) { s.sp = 0; s.sz = mix(0.014, 0.026, h2 * h2); }
    else if (h1 < 0.58) { s.sp = 1; s.sz = mix(0.017, 0.028, h2); }
    else {
      s.brk = 2.0; s.sz = mix(0.014, 0.034, h2 * h2);
      if (h3 < 0.2) { s.sp = 0; } else if (h3 < 0.45) { s.sp = 3; } else if (h3 < 0.6) { s.sp = 4; } else { s.sp = 2; }
    }
  } else {
    // big: sand dollar tests whole and broken, chiones, a rare Pismo clam, big pieces
    if (h1 < 0.3) { s.sp = 2; s.sz = mix(0.045, 0.07, h2); }
    else if (h1 < 0.52) { s.sp = 2; s.sz = mix(0.045, 0.07, h2); s.brk = 1.0; }
    else if (h1 < 0.78) { s.sp = 3; s.sz = mix(0.03, 0.055, h2); }
    else if (h1 < 0.86) { s.sp = 4; s.sz = mix(0.06, 0.11, h2); }
    else {
      s.brk = 2.0; s.sz = mix(0.04, 0.08, h2);
      if (h3 < 0.3) { s.sp = 4; } else if (h3 < 0.6) { s.sp = 3; } else { s.sp = 2; }
    }
  }
  let frag = s.brk > 1.5;
  // valves rest convex side up (the stable way in a current), some cupped; an olive sometimes lies aperture
  // up, a sand dollar upside down
  s.cup = select(0.0, 1.0, h4 < select(0.25, 0.4, frag));
  s.bury = select(h5 * 0.45, 0.15 + h5 * 0.5, frag) * select(1.0, 0.4, s.cup > 0.5);
  s.wear = select(h6 * 0.55, 0.45 + 0.5 * h6, s.brk > 0.5);
  // up on the berm the sun and sand bleach them
  s.wear = max(s.wear, smoothstep(R.misc3.z + 0.5, R.misc3.z + 0.8, Sd((vec2f(ci) + 0.5) * S)) * 0.75);
  let a = h7 * 6.2832;
  s.ax = vec2f(cos(a), sin(a));
  // the jitter keeps the shell's bounding circle (shellRay's r) inside its cell, since only its own cell draws it
  let m = max(1.0 - select(1.12, 1.44, s.cup > 0.5) * s.sz / S, 0.0);
  s.c = (vec2f(ci) + 0.5 + (vec2f(h8, h9) - 0.5) * m) * S;
  return s;
}
// sculpture of wavelength l (in shell lengths) fades out as it gets finer than a pixel (fq: footprint/size)
fn shFade(fq: f32, l: f32) -> f32 { return 1.0 - smoothstep(0.35, 0.8, fq / l); }
// Shell s at world xz: its height over the sand (<= 0: not on it) and, with col, its colour, roughness,
// how thin it is there, and sand lying in it (sand 1).
fn shellEval(s: ShellI, xz: vec2f, fq: f32, col: bool) -> ShellS {
  var o = ShellS(-1.0, 0.0, vec3f(0.0), 0.6, 0.0);
  let d0 = xz - s.c;
  let q = vec2f(dot(d0, s.ax), dot(d0, vec2f(-s.ax.y, s.ax.x))) / s.sz;
  // (a cupped valve's flank runs out to dn 1.25: a radius of about 0.69 shell lengths)
  if (dot(q, q) > select(0.31, 0.5, s.cup > 0.5)) { return o; }
  // broken: one jagged break (a second for most pieces, so they come out angular)
  var cut = -1.0;
  if (s.brk > 0.5) {
    let a1 = s.seed * 23.0;
    let jag = (vnoise2(q * 7.0 + s.seed * 40.0) - 0.5) * 0.14 + (vnoise2(q * 19.0 + s.seed * 9.0) - 0.5) * 0.05 * shFade(fq, 0.05);
    cut = dot(q, vec2f(cos(a1), sin(a1))) - mix(-0.12, 0.12, fract(s.seed * 7.1)) + jag;
    if (s.brk > 1.5 && fract(s.seed * 3.7) < 0.65) {
      let a2 = a1 + 1.2 + 1.9 * fract(s.seed * 5.3);
      cut = max(cut, dot(q, vec2f(cos(a2), sin(a2))) - mix(0.0, 0.18, fract(s.seed * 11.3)) + jag);
    }
    if (cut > 0.0) { return o; }
  }
  var h = 0.0; var hs = -1.0; var alb = vec3f(0.8); var rough = 0.5; var thin = 0.0;
  let wr = 1.0 - 0.75 * s.wear;   // worn: sculpture rubbed down
  if (s.sp == 1) {
    // purple olive on its side: a polished body whorl and a short spire cone (apex toward +x)
    let x = q.x;
    let wb = 0.24 * sqrt(max(1.0 - (x + 0.07) * (x + 0.07) / 0.2025, 0.0));
    let wc = max(0.5 - x, 0.0) * 0.62;
    let hk = clamp(0.5 + 0.5 * (wc - wb) / 0.03, 0.0, 1.0);
    let w = mix(wc, wb, hk) - 0.03 * hk * (1.0 - hk);
    let yy = q.y;
    if (abs(yy) >= w) { return o; }
    h = w + sqrt(w * w - yy * yy);
    // spire whorls: the suture spirals up, the whorls shrinking toward the apex
    let ap = max(0.53 - x, 0.004);
    let wv = log(ap / 0.33) / log(0.62) + yy / max(w, 0.01) * 0.2;
    let sut = smoothstep(0.12, 0.0, abs(fract(wv + 0.5) - 0.5)) * step(-0.3, wv) * shFade(fq, 0.38 * ap);
    h -= 0.012 * sut;
    // fasciole: the band round the front end
    let fas = smoothstep(0.025, 0.0, abs(x + 0.32 - yy * 0.25)) * shFade(fq, 0.05);
    h += 0.004 * fas * wr;
    // the aperture: a long slit down one side, seen when it lies aperture up
    var apm = 0.0;
    if (s.cup > 0.5) {
      apm = smoothstep(0.06, 0.025, abs(yy + 0.45 * w)) * smoothstep(0.24, 0.16, x) * smoothstep(-0.49, -0.42, x);
      h -= 0.09 * apm;
    }
    h -= s.bury * 0.48;
    if (col) {
      let pal = fract(s.seed * 5.17);
      alb = vec3f(0.4, 0.36, 0.46);
      if (pal > 0.45) { alb = vec3f(0.44, 0.46, 0.52); }
      if (pal > 0.8) { alb = vec3f(0.38, 0.3, 0.33); }
      if (pal < 0.12) { alb = vec3f(0.6, 0.57, 0.62); }
      // fine wavy axial lines, a pale band below the suture, a dark violet band at the front
      alb *= 0.9 + 0.12 * sin(yy / max(w, 0.01) * 9.0 + sin(x * 70.0) * 0.6 + s.seed * 30.0) * shFade(fq, 0.02);
      alb = mix(alb, vec3f(0.7, 0.67, 0.72), smoothstep(0.1, 0.16, x) * smoothstep(0.22, 0.18, x) * 0.7);
      alb = mix(alb, vec3f(0.24, 0.17, 0.28), smoothstep(-0.28, -0.34, x) * 0.8);
      alb = mix(alb, vec3f(0.13, 0.09, 0.12), apm);
      rough = 0.09;
    }
  } else if (s.sp == 2) {
    // sand dollar test: a thin flat disc, ~1.5 mm at the rim and ~6 mm in the middle
    let r = length(q) * 2.0;
    if (r >= 1.0) { return o; }
    let oral = s.cup > 0.5;
    let dome = select(1.0, 0.45, s.brk > 0.5);   // (a broken test is a thin curved plate: it lies flatter)
    h = select(0.022 + 0.075 * dome * pow(1.0 - r * r, 0.55), 0.022 + 0.06 * dome * pow(1.0 - r * r, 0.3), oral);
    var dk = 0.0;   // darker pattern: pores, grooves
    if (!oral) {
      // the five-petal "flower" round the apex, which sits off centre (Dendraster "excentricus")
      let apx = vec2f(0.075, 0.0);
      let a = q - apx;
      let kp = round((atan2(a.y, a.x) - 3.14159) / 1.25664);
      let pa = 3.14159 + kp * 1.25664;
      let u = vec2f(cos(pa), sin(pa));
      let al = dot(a, u); let ac = dot(a, vec2f(-u.y, u.x));
      let b = dot(apx, u);
      let Lp = (-b + sqrt(b * b - dot(apx, apx) + 0.25)) * 0.68;   // to 68% of the way to the rim
      let tp = clamp(al / Lp, 0.0, 1.0);
      let wp = 0.2 * Lp * pow(sin(3.14159 * min(tp * 0.92, 1.0)), 0.7);   // petals open at the tip
      let inP = step(0.015, al) * step(al, Lp);
      let pore = smoothstep(0.014, 0.004, abs(abs(ac) - wp)) * inP;   // the rows of pore pairs
      let pp = mix(1.0, 0.55 + 0.45 * sin(al * 260.0), shFade(fq, 0.024));
      h += (-0.004 * pore * pp + 0.002 * smoothstep(0.0, -0.012, abs(ac) - wp) * inP) * shFade(fq, 0.02) * wr;
      h += 0.003 * smoothstep(0.03, 0.0, length(a)) * shFade(fq, 0.03);
      dk = pore * pp * 0.6 * shFade(fq, 0.012) + smoothstep(0.0, -0.012, abs(ac) - wp) * inP * 0.1;
    } else {
      // underside: the mouth in the middle, food grooves branching out from it
      let ro = length(q);
      let kp = round(atan2(q.y, q.x) / 1.25664);
      let pa = kp * 1.25664;
      let u = vec2f(cos(pa), sin(pa));
      let al = dot(q, u); let ac = abs(dot(q, vec2f(-u.y, u.x)));
      let g1 = smoothstep(0.009, 0.0, ac) * step(0.03, al);
      let b1 = abs(ac - max(al - 0.13, 0.0) * 0.45);
      let g2 = smoothstep(0.007, 0.0, b1) * step(0.13, al);
      let b2 = abs(b1 - max(al - 0.27, 0.0) * 0.5);
      let g3 = smoothstep(0.006, 0.0, b2) * step(0.27, al);
      let gr = max(g1, max(g2, g3)) * shFade(fq, 0.02);
      let mo = smoothstep(0.035, 0.015, ro);
      h -= 0.004 * gr + 0.012 * mo;
      dk = gr * 0.5 + mo * 0.6;
    }
    // granulated all over with the bases of the spines it lost
    let tg = q * 55.0;
    let tci = vec2i(floor(tg));
    let tc = fract(tg) - 0.5 - (vec2f(hash2i(tci), hash2i(tci + vec2i(7, 3))) - 0.5) * 0.3;
    let tub = (1.0 - smoothstep(0.12, 0.32, length(tc))) * shFade(fq, 0.018);
    h += 0.0012 * tub * wr;
    h -= s.bury * 0.06;
    if (s.brk > 0.5) { h = min(h, 0.012 + max(-cut, 0.0) * 2.0); }   // the plate's thin edge where it broke
    thin = 0.25 * smoothstep(0.75, 1.0, r);
    if (col) {
      let st = fract(s.seed * 3.31);
      alb = mix(vec3f(0.8, 0.79, 0.74), vec3f(0.62, 0.63, 0.58), smoothstep(0.3, 1.0, st));
      if (st < 0.12) { alb = vec3f(0.3, 0.26, 0.31); }   // recently dead: still purple-grey
      alb *= 0.93 + 0.1 * vnoise2(q * 9.0 + s.seed * 20.0);
      alb *= 1.0 - 0.45 * dk;
      alb = mix(alb, alb * 1.08 + 0.03, tub * 0.5);
      rough = 0.8;
    }
  } else {
    // a clam valve: bean clam (wedge, beak behind the middle), wavy chione (round-triangular), Pismo
    // (beaks central). Outline: a superellipse made a little triangular toward the beak.
    var hy = 0.3; var ph = 1.85; var k3 = 0.07; var ne = 2.3; var Hf = 0.21;
    if (s.sp == 3) { hy = 0.45; ph = 1.72; k3 = 0.1; ne = 2.0; Hf = 0.2; }
    if (s.sp == 4) { hy = 0.42; ph = 1.5708; k3 = 0.08; ne = 2.05; Hf = 0.2; }
    if (s.brk > 1.5) { Hf *= 0.7; }   // pieces lie flatter
    let cupped = s.cup > 0.5;
    let p = q / vec2f(0.5, hy);
    let th = atan2(p.y, p.x);
    let dn = pow(pow(abs(p.x), ne) + pow(abs(p.y), ne), 1.0 / ne) / (1.0 + k3 * cos(3.0 * (th - ph)));
    // (a cupped valve's outside curves down from its rim to the sand: a rounded flank outside the outline)
    if (dn >= select(1.0, 1.25, cupped)) { return o; }
    let bk = vec2f(cos(ph), sin(ph)) * 0.62;   // the beak (umbo), by the hinge
    let bd = p - bk;
    let rb = length(bd);
    let ub = exp(-rb * rb * 2.5);
    let ext = Hf * sqrt(max(1.0 - dn * dn, 0.0)) * (0.82 + 0.3 * ub);   // the convex outside, highest near the beak
    // growth lines: successive margins grown out from the beak (g 0 at the beak .. 1 at the margin)
    let g = rb / (rb + max(1.0 - dn, 0.0) * 1.6);
    let ang = atan2(bd.y, bd.x);
    let lr = max(rb, 0.05) * 0.5;
    var sc = 0.0;
    if (s.sp == 0) {
      sc = 0.003 * sin(g * 113.0) * shFade(fq, 0.055) + 0.0012 * sin(ang * 90.0) * shFade(fq, lr * 0.07);
    } else if (s.sp == 3) {
      // wavy concentric ridges crossed by fine radial ribs
      let gg = g * 15.0 + 0.12 * sin(ang * 7.0 + s.seed * 30.0);
      sc = 0.014 * pow(0.5 + 0.5 * cos(6.2832 * gg), 4.0) * shFade(fq, 0.035);
      sc += 0.004 * (0.5 + 0.5 * cos(ang * 48.0)) * smoothstep(0.1, 0.4, g) * shFade(fq, lr * 0.13);
    } else {
      sc = 0.0018 * sin(g * 190.0 + 3.0 * vnoise2(p * 6.0)) * shFade(fq, 0.016) + 0.003 * sin(g * 21.0 + s.seed * 7.0) * shFade(fq, 0.15);
    }
    sc *= wr;
    let inside = cupped && dn < 0.995;
    if (cupped) {
      // inside up: a smooth porcelain bowl; the rim stands a valve's depth over the sand
      let top = Hf * 1.12 + 0.022;
      h = select(top * sqrt(max(1.0 - (dn - 1.0) * (dn - 1.0) * 16.0, 0.0)), top - ext, dn < 1.0);
      // sand lies only in the bowl: outside the rim it would stand as a flat plateau out to the flank's foot
      if (!gTray && dn < 1.0 && fract(s.seed * 13.1) < 0.45) { hs = Hf * (0.25 + 0.5 * fract(s.seed * 17.3)) + 0.004 * (vnoise2(q * 30.0) - 0.5); }
    } else {
      h = ext + sc;
      if (s.brk > 0.5) { h = min(h, 0.01 + max(-cut, 0.0) * 2.0); }   // a thin edge where it broke
    }
    h -= s.bury * Hf;
    hs -= s.bury * Hf;
    thin = select(0.25, 0.7, s.sp == 0 || s.brk > 1.5) * smoothstep(0.55, 1.0, dn);
    if (col) {
      if (inside) {
        // inside: white porcelain; bean clams and chiones often stained purple
        alb = select(vec3f(0.86, 0.84, 0.79), vec3f(0.78, 0.74, 0.8), s.sp == 0);
        let blot = select(exp(-rb * rb * 4.0), smoothstep(0.2, 0.8, p.x) * smoothstep(0.9, 0.3, dn), s.sp == 3);
        alb = mix(alb, vec3f(0.45, 0.3, 0.5), blot * select(0.0, 0.8, s.sp != 4) * step(0.4, fract(s.seed * 9.7)));
        alb *= 0.96 + 0.06 * sin(g * 40.0);
        rough = 0.22;
      } else if (s.sp == 0) {
        // Gould's bean clam: polished; white, yellow, tan, purple or blue-violet, often rayed
        let pk = fract(s.seed * 4.71);
        alb = vec3f(0.86, 0.83, 0.76);
        if (pk > 0.18) { alb = vec3f(0.84, 0.72, 0.42); }
        if (pk > 0.42) { alb = vec3f(0.66, 0.55, 0.42); }
        if (pk > 0.6) { alb = vec3f(0.54, 0.42, 0.58); }
        if (pk > 0.82) { alb = vec3f(0.5, 0.5, 0.64); }
        let nr = 3.0 + floor(fract(s.seed * 8.3) * 4.0);
        let ray = smoothstep(0.55, 0.85, sin(ang * nr * 2.0 + s.seed * 20.0)) * step(0.4, fract(s.seed * 6.1));
        alb = mix(alb, alb * vec3f(0.6, 0.5, 0.62), ray * 0.8);
        alb = mix(alb, vec3f(0.42, 0.3, 0.46), exp(-rb * rb * 12.0) * 0.7);
        alb *= 0.9 + 0.1 * sin(g * 44.0 + s.seed * 5.0);
        rough = 0.16;
      } else if (s.sp == 3) {
        // wavy chione: cream to grey-white, some with brown zigzags; ridge tops worn paler
        alb = mix(vec3f(0.8, 0.76, 0.67), vec3f(0.7, 0.68, 0.64), fract(s.seed * 2.9));
        let zz = smoothstep(0.55, 0.85, sin(ang * 14.0 + sin(g * 40.0) * 0.9 + s.seed * 9.0)) * step(0.6, fract(s.seed * 4.3));
        alb = mix(alb, vec3f(0.5, 0.38, 0.28), zz * 0.55);
        alb *= 0.88 + 0.16 * clamp(sc / 0.014, 0.0, 1.0);
        rough = 0.55;
      } else {
        // Pismo clam: glossy buff with broad brown rays from the beaks
        alb = vec3f(0.74, 0.64, 0.48);
        let nr = 4.0 + floor(fract(s.seed * 6.7) * 3.0);
        alb = mix(alb, vec3f(0.48, 0.36, 0.25), smoothstep(0.2, 0.8, sin(ang * nr + s.seed * 11.0)) * 0.55);
        alb *= 0.92 + 0.08 * sin(g * 60.0);
        rough = 0.24;
      }
      // a broken edge shows the chalky white inside of the shell wall
      if (s.brk > 0.5) { alb = mix(alb, vec3f(0.86, 0.85, 0.81), smoothstep(-0.025, 0.0, cut) * 0.8); }
    }
  }
  if (col) {
    // sun and sand wear it chalky and pale
    alb = mix(alb, vec3f(0.8, 0.78, 0.74), s.wear * 0.6);
    rough = mix(rough, 0.75, s.wear * 0.8);
  }
  o.h = h * s.sz; o.alb = alb; o.rough = rough; o.thin = thin;
  if (hs > h) { o.h = hs * s.sz; o.sand = 1.0; }
  return o;
}
// the tallest shell at xz (of the two grids)
fn shellPick(xz: vec2f, foot: f32, col: bool) -> ShellHit {
  var best = ShellHit(shellNone(), ShellS(-1.0, 0.0, vec3f(0.0), 0.6, 0.0));
  for (var lv = 0; lv < 2; lv++) {
    if (!gTray && foot > select(0.02, 0.05, lv == 1)) { continue; }   // (too small on screen to show)
    let S = shellGrid(lv);
    let s = shellCell(vec2i(floor(xz / S)), lv);
    if (s.sz <= 0.0) { continue; }
    let e = shellEval(s, xz, foot / s.sz, col);
    if (e.h > best.e.h) { best = ShellHit(s, e); }
  }
  return best;
}
fn shellHeight(xz: vec2f, foot: f32) -> f32 { return shellPick(xz, foot, false).e.h; }
// Near LOD: where the ray first meets a shell, marching back from where it met the sand at p over the stretch
// where it is lower than the tallest shell (3 cm). The sand there is taken as p's tangent plane (normal ns).
// Walks each grid's cells along the ray; only an occupied cell's shell is marched. Returns how far back
// from p the shell is met (0: none).
fn shellRay(p: vec3f, rd: vec3f, ns: vec3f, foot: f32) -> f32 {
  let back = min(0.03 / max(-dot(rd, ns), 0.03), 0.8);
  let o = p - rd * back;
  var best = 1e9;
  for (var lv = 0; lv < 2; lv++) {
    let S = shellGrid(lv);
    // only where shells of this grid cover enough pixels (dithered at the switch; TAA blends it)
    if (!gTray && foot > select(0.0025, 0.006, lv == 1) * (0.85 + 0.3 * gJit)) { continue; }
    let d2 = rd.xz;
    let gq = o.xz / S;
    var cell = vec2i(floor(gq));
    let stp = select(vec2i(-1), vec2i(1), d2 > vec2f(0.0));
    let ad = max(abs(d2), vec2f(1e-6));
    var tm = select(gq - floor(gq), floor(gq) + 1.0 - gq, d2 > vec2f(0.0)) * S / ad;
    let td = S / ad;
    let nK = i32(R.lim2.z);
    for (var k = 0; k < nK; k++) {
      let s = shellCell(cell, lv);
      if (s.sz > 0.0) {
        // the part of the ray over this shell's bounding circle
        let oc = o.xz - s.c;
        let a = max(dot(d2, d2), 1e-8);
        let b = dot(oc, d2);
        let r = select(0.56, 0.72, s.cup > 0.5) * s.sz;
        let disc = b * b - a * (dot(oc, oc) - r * r);
        if (disc > 0.0) {
          let sq = sqrt(disc);
          let t0 = max((-b - sq) / a, 0.0);
          let t1 = min((-b + sq) / a, back);
          if (t0 < t1) {
            let nsm = i32(R.lim2.w);
            let dt = (t1 - t0) / f32(nsm);
            var ta = t0;
            for (var j = 1; j <= nsm; j++) {
              let tt = t0 + dt * f32(j);
              let qp = o + rd * tt;
              let yS = p.y - (ns.x * (qp.x - p.x) + ns.z * (qp.z - p.z)) / ns.y;
              if (qp.y - yS < shellEval(s, qp.xz, foot / s.sz, false).h) {
                var tb = tt;
                for (var m = 0; m < 6; m++) {
                  let tc = 0.5 * (ta + tb);
                  let qc = o + rd * tc;
                  let yc = p.y - (ns.x * (qc.x - p.x) + ns.z * (qc.z - p.z)) / ns.y;
                  if (qc.y - yc < shellEval(s, qc.xz, foot / s.sz, false).h) { tb = tc; } else { ta = tc; }
                }
                best = min(best, tb);
                break;
              }
              ta = tt;
            }
            if (best < 1e8) { break; }
          }
        }
      }
      let tn = min(tm.x, tm.y);
      if (tn > back) { break; }
      if (tm.x < tm.y) { tm.x += td.x; cell.x += stp.x; } else { tm.y += td.y; cell.y += stp.y; }
    }
  }
  if (best > back) { return 0.0; }
  return back - best;
}
// The shells' shadows toward the light L, on the sand round them or (h0 > 0) on a shell itself: a short
// march over their heights
fn shellShadow(xz: vec2f, h0: f32, L: vec3f, foot: f32) -> f32 {
  let lh = length(L.xz);
  if (lh < 0.02 || L.y <= 0.0) { return 1.0; }
  let tanE = L.y / lh;
  let dir = L.xz / lh;
  let reach = min((0.03 - h0) / tanE, 0.12);
  if (reach <= 0.0) { return 1.0; }
  var res = 1.0;
  for (var k = 1; k <= 7; k++) {
    let f = f32(k) / 7.0;
    let d = reach * f * f + 0.0012;
    let hs = shellHeight(xz + dir * d, foot);
    let w = max(d * 0.012, foot * 0.5) + 0.0004;
    res = min(res, smoothstep(-w, w, h0 + d * tanE - hs));
  }
  return res;
}
// sand right against a shell is a little darker (it is shaded from the sky there)
fn shellAO(xz: vec2f, foot: f32) -> f32 {
  var o = 0.0;
  for (var k = 0; k < 4; k++) {
    let a = f32(k) * 1.5708 + 0.4;
    o += max(shellHeight(xz + vec2f(cos(a), sin(a)) * 0.005, foot), 0.0);
  }
  return 1.0 - 0.4 * clamp(o / 0.008, 0.0, 1.0);
}
// the shell's normal (on the sand's slope ns)
fn shellNormal(s: ShellI, xz: vec2f, ns: vec3f, foot: f32) -> vec3f {
  let e = max(foot * 0.5, s.sz * 0.003);
  let fq = foot / s.sz;
  let hx = max(shellEval(s, xz + vec2f(e, 0.0), fq, false).h, 0.0) - max(shellEval(s, xz - vec2f(e, 0.0), fq, false).h, 0.0);
  let hz = max(shellEval(s, xz + vec2f(0.0, e), fq, false).h, 0.0) - max(shellEval(s, xz - vec2f(0.0, e), fq, false).h, 0.0);
  return normalize(vec3f(ns.x / ns.y - hx / (2.0 * e), 1.0, ns.z / ns.y - hz / (2.0 * e)));
}
// Algae mats on the seabed below the low-water line; amount from the Algae slider.
fn algaeSand(xz: vec2f, y: f32) -> f32 {
  let a = R.misc3.y;
  if (a <= 0.0) { return 0.0; }
  let n = fbm2(xz * 0.55 + vec2f(11.0, 3.0), 4) + vnoise2(xz * 14.0) * 0.12;
  let under = smoothstep(R.misc3.z - 0.05, R.misc3.z - 0.3, y);
  return smoothstep(1.0 - a * 0.55, 1.08 - a * 0.45, n) * under;
}
// Algae on rocks in the intertidal band and below.
// Rock surface patterns live in the rock's own frame (they move and turn with it when it is dragged);
// tide-related bands stay in world height. Each rock gets its own offset into the noise.
fn rockLocal(p: vec3f, id: f32) -> vec3f {
  if (id < 0.0 || id >= f32(MAXR)) { return p; }
  let i = u32(id);
  let d = p - rocks[i * 2u].xyz;
  let yw = rocks[i * 2u + 1u].x;
  let cy = cos(yw); let sy = sin(yw);
  return vec3f(cy * d.x - sy * d.z, d.y, sy * d.x + cy * d.z) + vec3f(id * 17.3, id * 5.1, id * 11.7);
}
// rotate a gradient from a rock's frame back to world
fn rockToWorld(g: vec3f, id: f32) -> vec3f {
  if (id < 0.0 || id >= f32(MAXR)) { return g; }
  let yw = rocks[u32(id) * 2u + 1u].x;
  let cy = cos(yw); let sy = sin(yw);
  return vec3f(cy * g.x + sy * g.z, g.y, -sy * g.x + cy * g.z);
}
fn algaeRock(p: vec3f, id: f32) -> f32 {
  let a = R.misc3.y;
  if (a <= 0.0) { return 0.0; }
  let band = smoothstep(R.misc3.z + 0.4, R.misc3.z + 0.05, p.y);
  let lp = rockLocal(p, id);
  let m = fbm3(lp * 4.0, 3) + vnoise3(lp * 25.0) * 0.1;
  return clamp(band * smoothstep(0.62 - a * 0.35, 0.72 - a * 0.3, m), 0.0, 1.0);
}
// Night-time bioluminescence: a faint resting glow, much brighter where the water is churned (foam).
fn bioGlow(mask: f32, agitation: f32) -> vec3f {
  return GLOW * R.misc3.x * mask * (0.04 + 0.5 * smoothstep(0.6, 1.5, agitation));
}
// Wave ripples on the bed from the ripple field: height and slope (x, z) at a point, and how deep in a
// trough it is (0..1). Never perfect stripes: crests wander (+-10 deg) and a second train 12 deg off with a
// slightly longer spacing beats against the first, forking crests (Y-junctions) every few; steep ripples
// get sharp crests and flat troughs, low ones stay round; in deeper water crests break into segments.
fn bedRipple(xz: vec2f) -> vec4f {
  let r = textureSampleLevel(ripTex, linSamp, uvOf(xz), 0.0);
  if (r.x < 0.0004) { return vec4f(0.0); }
  let bedY = Sd(xz);
  let lam = 530.0 * mix(0.0001, 0.0002, smoothstep(-1.6, -0.4, bedY));
  let n1 = normalize(r.yz + vec2f(1e-6, 0.0));
  let c2 = cos(0.21); let s2 = sin(0.21);
  let n2 = vec2f(c2 * n1.x - s2 * n1.y, s2 * n1.x + c2 * n1.y);
  let w = (vnoise2(xz * 0.7) - 0.5) * 1.6 + (vnoise2(xz * 2.3 + 7.0) - 0.5) * 0.5;
  // measured from the middle of the ripple flats: a small change of crest direction between cells moves the
  // phase in proportion to the distance from this origin, so it is kept short
  let xr = xz - vec2f(6.0, 11.0);
  let ph1 = (dot(xr, n1) - r.w) / lam + w;
  let ph2 = (dot(xr, n2) - r.w) / (lam * 1.07) + w * 0.8 + 0.37;
  let sh = 1.0 + 1.5 * smoothstep(0.03, 0.12, r.x / lam);
  let b1 = 0.5 + 0.5 * sin(6.2832 * ph1); let b2 = 0.5 + 0.5 * sin(6.2832 * ph2);
  let y1 = 2.0 * pow(b1, sh) - 1.0; let y2 = 2.0 * pow(b2, sh) - 1.0;
  let dy1 = 2.0 * sh * pow(max(b1, 1e-4), sh - 1.0) * 0.5 * 6.2832 * cos(6.2832 * ph1);
  let dy2 = 2.0 * sh * pow(max(b2, 1e-4), sh - 1.0) * 0.5 * 6.2832 * cos(6.2832 * ph2);
  // short-crested in the deep part: crests break into segments along their length
  let seg = mix(1.0, 0.45 + 0.9 * vnoise2(vec2f(dot(xr, vec2f(-n1.y, n1.x)) / (lam * 3.0), ph1 * 0.5)), 1.0 - smoothstep(-1.6, -1.0, bedY));
  let a = r.x * 0.5 * seg * fadeK(1.0 / lam);
  let hgt = a * (0.75 * y1 + 0.35 * y2);
  let g = a * (0.75 * dy1 * n1 / lam + 0.35 * dy2 * n2 / (lam * 1.07));
  return vec4f(hgt, g, smoothstep(0.1, 0.9, -(0.75 * y1 + 0.35 * y2)));
}
fn sandNormal(xz: vec2f) -> vec3f {
  let e = DX;
  let hx = Sd(xz + vec2f(e, 0.0)) - Sd(xz - vec2f(e, 0.0));
  let hz = Sd(xz + vec2f(0.0, e)) - Sd(xz - vec2f(0.0, e));
  return normalize(vec3f(-hx, 2.0 * e, -hz));
}
fn sandAO(p: vec3f) -> f32 {
  // (pad 0.7: wide enough to hold the far end of the wide term below for rocks up to s = 1.27)
  gMask = pointMask(p, 0.7) & ((1u << MAXR) - 1u);
  let r = 0.25;
  let avg = 0.25 * (Sd(p.xz + vec2f(r, 0.0)) + Sd(p.xz - vec2f(r, 0.0)) + Sd(p.xz + vec2f(0.0, r)) + Sd(p.xz - vec2f(0.0, r)));
  var ao = clamp(1.0 - (avg - p.y) * 3.0, 0.5, 1.0);
  // Contact shade in proportion to each rock: a tight term from the true distance and a soft wide one round
  // the centre (0.4 * 0.75 keeps the old 0.3 at the foot). The tight term must end by 0.3 s: rockDistI is only
  // a jumpy lower bound outside the atlas box, never below 0.3 s, so a wider one would print the box on the sand.
  var m = gMask;
  loop {
    if (m == 0u) { break; }
    let i = firstTrailingBit(m);
    m &= m - 1u;
    let rw = rocks[i * 2u].w;
    let contact = smoothstep(0.0, 0.3 * rw, rockDistI(p, i));
    let wide = smoothstep(0.7 * rw, min(1.7 * rw, 1.15 * rw + 0.7), length(p - rocks[i * 2u].xyz));
    ao *= mix(0.4, 1.0, contact) * mix(0.75, 1.0, wide);
  }
  return ao;
}
fn rockAlbedo(p: vec3f, n: vec3f, id: f32) -> vec3f {
  let lp = rockLocal(p, id);
  let n1 = fbm3(lp * 2.5 + id * 3.1, 4);
  let n2 = fbm3(lp * 16.0, 3);
  let sp = vnoise3(lp * 60.0);
  // weathered coastal sandstone / conglomerate: tan-grey, iron-stained streaks, pale salt crust
  let tan = vec3f(0.43, 0.36, 0.28);
  let grey = vec3f(0.35, 0.34, 0.32);
  var a = mix(grey, tan, smoothstep(0.35, 0.65, fbm3(lp * 1.3 + id * 7.0, 3))) * (0.72 + 0.55 * n1) * (0.88 + 0.24 * mix(0.5, n2, fadeK(20.0)));
  a = mix(a, vec3f(0.42, 0.25, 0.14), smoothstep(0.62, 0.8, fbm3(vec3f(lp.x * 2.0, lp.y * 9.0, lp.z * 2.0), 3)) * 0.35);
  a = mix(a, vec3f(0.55, 0.53, 0.5), smoothstep(0.8, 0.93, sp) * 0.5 * fadeK(60.0));
  a = mix(a, vec3f(0.07, 0.07, 0.07), smoothstep(0.82, 0.95, 1.0 - sp) * 0.5 * fadeK(60.0));
  // sun- and salt-bleached tops above the reach of the waves
  let tide = R.misc3.z;
  // no two rocks zone at one height: each has its own offset (golden-ratio steps of its index, +-15 cm), wave
  // exposure carries the zones up the seaward face (the sea is at low z), and the stone's own low-frequency
  // noise makes the edge wander. Upper limits take the full lift, lower limits half of it.
  let lift = 0.3 * (fract(id * 0.61803 + 0.37) - 0.5) + 0.35 * (smoothstep(-0.3, 0.6, -n.z) - 0.35) + 0.3 * (n1 - 0.47);
  let tHi = tide + lift;
  let tLo = tide + 0.5 * lift;
  a = mix(a, a * 1.22 + vec3f(0.03), smoothstep(0.55, 0.95, n.y) * smoothstep(tHi + 0.5, tHi + 0.9, p.y));
  // the intertidal, on every rock that stands half in the water: a dense band of acorn barnacles just above
  // the still-water line, and below it the green algal film (the "moss") on everything the swash keeps wet
  let bb = smoothstep(tLo - 0.25, tLo + 0.05, p.y) * smoothstep(tHi + 0.8, tHi + 0.45, p.y);
  let barn = smoothstep(0.5, 0.72, mix(0.6, vnoise3(lp * 85.0), fadeK(85.0))) * smoothstep(0.3, 0.55, fbm3(lp * 6.0 + id, 2));
  a = mix(a, vec3f(0.6, 0.58, 0.53), barn * bb * 0.9);
  let ab = smoothstep(tLo - 0.7, tLo - 0.3, p.y) * smoothstep(tLo + 0.35, tLo + 0.05, p.y);
  let alg = smoothstep(0.35, 0.65, fbm3(lp * 5.0 + id * 1.7, 3)) * (0.5 + 0.5 * smoothstep(-0.2, 0.6, n.y));
  a = mix(a, vec3f(0.11, 0.15, 0.05), ab * alg * 0.7);
  return a;
}
// The inside of a rock where the wall cuts it: the stone and its bedding, with none of what only the
// weathered skin carries (barnacle band, algal film, salt crust, pits, bleached tops).
fn rockInterior(p: vec3f, id: f32) -> vec3f {
  let lp = rockLocal(p, id);
  let tan = vec3f(0.43, 0.36, 0.28);
  let grey = vec3f(0.35, 0.34, 0.32);
  let grain = 0.88 + 0.24 * mix(0.5, fbm3(lp * 16.0, 3), fadeK(20.0));
  let a = mix(grey, tan, smoothstep(0.35, 0.65, fbm3(lp * 1.3 + id * 7.0, 3))) * (0.72 + 0.55 * fbm3(lp * 2.5 + id * 3.1, 4)) * grain;
  return mix(a, vec3f(0.42, 0.25, 0.14), smoothstep(0.62, 0.8, fbm3(vec3f(lp.x * 2.0, lp.y * 9.0, lp.z * 2.0), 3)) * 0.35);
}
fn rockNormal(p: vec3f, id: f32) -> vec3f {
  let e = 0.004;
  let k = vec2f(1.0, -1.0);
  let n = normalize(k.xyy * rockDist(p + k.xyy * e).x + k.yyx * rockDist(p + k.yyx * e).x +
                    k.yxy * rockDist(p + k.yxy * e).x + k.xxx * rockDist(p + k.xxx * e).x);
  // procedural granular bump, in the rock's frame
  let s = 11.0; let eb = 0.012;
  let lp = rockLocal(p, id);
  let f0 = fbm3(lp * s, 3);
  let gb = rockToWorld(vec3f(fbm3((lp + vec3f(eb, 0.0, 0.0)) * s, 3) - f0,
                             fbm3((lp + vec3f(0.0, eb, 0.0)) * s, 3) - f0,
                             fbm3((lp + vec3f(0.0, 0.0, eb)) * s, 3) - f0) / eb, id);
  return normalize(n - 0.035 * fadeK(22.0) * (gb - n * dot(gb, n)));
}
fn rockAO(p: vec3f, n: vec3f) -> f32 {
  var occ = 0.0; var sca = 1.0;
  for (var i = 1; i <= 5; i++) {
    let hh = 0.02 + 0.07 * f32(i);
    let q = p + n * hh;
    let d = min(rockDist(q).x, q.y - Sd(q.xz));
    occ += (hh - d) * sca;
    sca *= 0.7;
  }
  return clamp(1.0 - 1.6 * occ, 0.15, 1.0);
}
// object excluded from softShadow while it is being shaded: its shadow on itself is a separate short march
// (propSelfShadow) that starts clear of the surface, and backlit translucency still needs the shadow of
// everything else without the prop's own body in it
var<private> gSkip: u32 = 0u;
fn softShadow(p: vec3f, l: vec3f) -> f32 {
  gMask = rayMask(p, l, 14.0, 0.3) & ~gSkip;
  var res = 1.0; var t = 0.03 * (0.6 + 0.8 * gJit);   // (per-pixel jitter of the start: the TAA resolves the sharp penumbra)
  let nI = i32(R.lim.z);
  for (var i = 0; i < nI; i++) {
    let q = p + l * t;
    if (q.y > YT || q.x < -1.5 || q.x > WX + 1.5 || q.z < -1.5 || q.z > LZ + 1.5) { break; }
    let d = rockDist(q).x;
    var hh = 1e3;
    if (q.x >= 0.0 && q.x <= WX && q.z >= 0.0 && q.z <= LZ) { hh = q.y - Sd(q.xz) - KT(q.xz).x; }
    res = min(res, min(SUN_K * d / t, SUN_K * 1.4 * hh / t));
    if (res < 0.002) { return 0.0; }
    t += clamp(min(d * 0.85, max(hh, 0.0) * 0.7 + 0.03), 0.03, 0.45);
  }
  return clamp(res, 0.0, 1.0);
}

// ---- water helpers
// the simulation surface's own gradient at the last waterN call, before the wind ripples are added:
// the breaking masks in shadeWaterN key on this, so chop alone never reads as a bore face
var<private> gSimG: vec2f = vec2f(0.0);
fn waterN(xz: vec2f, depth: f32, foot: f32) -> vec3f {
  // wide stencil: smooths over the simulation's 2.5 cm cells (fine detail comes from ripplesGrad)
  let e = DX * 1.6;
  var hXp = RT(xz + vec2f(e, 0.0)).x;
  var hXm = RT(xz - vec2f(e, 0.0)).x;
  var hZp = RT(xz + vec2f(0.0, e)).x;
  var hZm = RT(xz - vec2f(0.0, e)).x;
  // Past a thin sheet's edge the drawn surface (the roller cone off the last wet cell) runs under the sand,
  // and a tap landing there tilts the normal in a hairline along the sheet edge though no such surface is
  // visible. The surface actually seen there is the bed, so each tap stops at it. A tap 4 cm away cannot
  // be under the bed in water deeper than 12 cm (that would need a bed slope of 3), so the fetches are
  // skipped out there and the switch is seamless. sandTex holds sand only, so rocks raise no skirt here.
  var bead = vec2f(0.0);
  if (depth < 0.12) {
    let sXp = Sd(xz + vec2f(e, 0.0));
    let sXm = Sd(xz - vec2f(e, 0.0));
    let sZp = Sd(xz + vec2f(0.0, e));
    let sZm = Sd(xz - vec2f(0.0, e));
    hXp = max(hXp, sXp);
    hXm = max(hXm, sXm);
    hZp = max(hZp, sZp);
    hZm = max(hZm, sZm);
    // Contact bead: the sheet's last few mm are a convex meniscus, rising from the bed into the water, so
    // the extra tilt follows the depth gradient. A uniform thin film has no such gradient and gets none
    // (the gate also ignores the solver's small depth noise). Slope is capped at 0.25, about 14 degrees,
    // and it fades once a pixel is wider than the band, so it cannot alias at a distance.
    let gd = vec2f((hXp - sXp) - (hXm - sXm), (hZp - sZp) - (hZm - sZm)) / (2.0 * e);
    let gdl = length(gd);
    bead = gd / max(gdl, 0.125) * 0.25 * smoothstep(0.02, 0.06, gdl)
         * (1.0 - smoothstep(0.0, 0.005, depth)) * (1.0 - smoothstep(0.015, 0.05, foot));
  }
  var g = vec2f(hXp - hXm, hZp - hZm) / (2.0 * e);
  g = clamp(g, vec2f(-3.0), vec2f(3.0));
  gSimG = g;
  // ripple texture coarsens with depth: fine ripples in thin swash, a broader, gentler texture on the surf.
  // Depth only reweights the components (ripplesGradN's w); the domain and time are never scaled. A
  // depth-scaled time made every component's phase depend on the local depth, so the pattern tore
  // between neighbouring depths and drifted further out of step every frame the session ran.
  let w = smoothstep(0.08, 0.8, depth);
  g += ripplesGrad(xz, R.camPos.w, R.misc.z, R.misc2.x, foot, w) * smoothstep(0.0, 0.06, depth);
  // (after gSimG, so the breaking masks never read the meniscus as a bore face)
  g += bead;
  return normalize(vec3f(-g.x, 1.0, -g.y));
}
fn worleyEdge(p: vec2f) -> f32 {
  let i = floor(p); let fr = fract(p);
  var d1 = 8.0; var d2 = 8.0;
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      let gc = vec2i(i) + vec2i(x, y);
      let o = vec2f(hash2i(gc), hash2i(gc + vec2i(31, 17)));
      let r = vec2f(f32(x), f32(y)) + o - fr;
      let d = dot(r, r);
      if (d < d1) { d2 = d1; d1 = d; } else if (d < d2) { d2 = d; }
    }
  }
  return sqrt(d2) - sqrt(d1);
}
fn foamTex(q0: vec2f) -> f32 {
  // domain-warped cellular lace: curvy bubble-wall strands at two scales plus patchy mats
  let wq = vec2f(vnoise2(q0 * 1.7), vnoise2(q0 * 1.7 + 7.3)) - 0.5;
  let q = q0 + wq * 0.55;
  let wid = 0.09 + 0.12 * vnoise2(q0 * 0.9 + 3.0);
  let e1 = worleyEdge(q * 3.2);
  let e2 = worleyEdge(q * 9.0 + vec2f(5.2, 1.3) + wq * 2.0);
  // strands fade in and out along their length (real lace is torn, never a closed net)
  let tear = smoothstep(0.28, 0.62, fbm2(q * 1.3 + 9.1, 3));
  let lace = max(1.0 - smoothstep(0.0, wid, e1), 0.7 * fadeK(17.0) * (1.0 - smoothstep(0.0, wid * 0.7, e2))) * tear;
  let patchy = smoothstep(0.45, 0.8, fbm2(q * 1.8, 4));
  return clamp(max(lace, patchy) * (0.75 + 0.5 * mix(0.5, vnoise2(q0 * 22.0), fadeK(40.0))), 0.0, 1.0);
}
fn foamCover(xz: vec2f, F: f32) -> f32 {
  if (F < 0.08) { return 0.0; }
  let fl = textureSampleLevel(flowTex, linSamp, uvOf(xz), 0.0);
  let adv = mix(foamTex(fl.zw * 1.7), foamTex(fl.xy * 1.7), R.misc.w);
  // the advected pattern stretches into long strands where the flow shears; an unstretched lace fixed
  // to the ground keeps the round bubble cells real swash foam has while the water is at rest.
  // The two phases' triangular weights make the blend of their coordinates trail the position by 1.5 s
  // of flow at every moment of the cycle, so this is the local speed with no reset pops. Where the water
  // moves the advected pattern takes over, or the foam would slide through a fixed stencil. The flow
  // coordinates are in the box, so the position is mirrored the way uvOf mirrors it past the side walls.
  let still = foamTex(xz * 1.9 + vec2f(13.0, 4.0));
  let sp = length(vec2f(mirU(xz.x / WX) * WX, xz.y) - mix(fl.zw, fl.xy, R.misc.w)) / 1.5;
  let pat = mix(adv, still, mix(0.45, 0.15, smoothstep(0.1, 0.5, sp)));
  return smoothstep(0.32, 0.78, pat * min(F, 1.5) * 1.25 + F * 0.28) * R.absorb.w;
}

// ---- shading
var<private> gNoSS: bool = false;   // skip the terrain shadow ray (kelp: its shadow volume covers it)
// the shaded prop's shadow on itself, for the sun term in lightUnder (1 for everything but a prop)
var<private> gSelfSh: f32 = 1.0;
fn lightUnder(p: vec3f, n: vec3f, alb: vec3f, eta: f32, ao: f32) -> vec3f {
  let depth = max(eta - p.y, 0.0);
  let lw = -gRs;
  let Ts = exp(-gKd * depth / max(-gRs.y, 0.1)) * gSunTrans;
  var sh = 1.0;
  if (!gNoSS) { sh = softShadow(p + n * 0.006, lw) * gSelfSh; }
  let toBed = max(p.y - Sd(p.xz), 0.0);
  let cq = p.xz + gRs.xz * (toBed / max(-gRs.y, 0.1));
  let ca = CA(cq);
  // sun dapples: the caustic network seen at this depth (focused near the bed, but already strong
  // within a metre of the surface)
  let dap = mix(1.0, ca * ca * 1.1 + 0.05, sqrt(clamp(depth / max(depth + toBed, 0.01), 0.0, 1.0)) * 0.85 + 0.15);
  // and the shade of the kelp canopy above
  let ks = kelpShade(p + n * 0.006);
  // the sunlit water glows on every side (its multiply-scattered light, the colour of the water): it
  // is what lights a fish's flank and belly, and the shaded side of kelp. Things in the water column
  // always get it; the sea bed only in the diver's view (seen from above it keeps its calibration).
  let wg = select(0.0, 1.0, gEyeUnder || gInWater);
  let glow = R.scatter.xyz / gSigT * gSun * Ts * 0.14 * PI * 0.6 * (0.35 + 0.65 * ks) * wg;
  // the 0.6 on the sky ambient (the surface's reflection losses and the water's own absorption of the
  // hemisphere, calibrated for the subtidal bed) fades in over the first fifteen centimetres of depth: at a
  // swash sheet's edge the sand is lit by the same sky as the wet sand in air next to it
  let amb = mix(1.0, 0.6, smoothstep(0.0, 0.15, depth));
  return alb * (gSun * Ts * dap * ks * max(dot(n, lw), 0.0) * sh + skyAmb(n) * ao * exp(-gKd * depth) * amb + glow * ao);
}
// plastic toys, painted boats, crab shell
// Local thickness behind a surface point, from the distance field: march inward along -n and see
// how far until we come out the other side (thin fins, blade tips, vinyl walls) - capped at 'cap'.
fn propThickness(p: vec3f, n: vec3f, j: u32, cap: f32) -> f32 {
  var t = 0.004;
  for (var k = 0; k < 10; k++) {
    let d = extraDistI(p - n * t, j);
    if (d > 0.0) { return t; }
    t += max(-d, 0.004);
    if (t > cap) { break; }
  }
  return cap;
}
// Translucency after Barre-Brisebois & Bouchard (GDC 2011, GPU Pro 2): light entering the far side
// travels through the material and scatters out toward the eye. A view-dependent lobe (the light
// direction bent by the normal) plus a diffuse part, attenuated by local thickness.
fn translucency(n: vec3f, rd: vec3f, L: vec3f, thick: f32, mfp: f32) -> f32 {
  let ht = normalize(L + n * 0.35);
  let lobe = pow(max(dot(rd, ht), 0.0), 4.0) * 1.2 + max(-dot(n, L), 0.0) * 0.4;
  return lobe * exp(-thick / mfp);
}
// A prop's shadow on itself: a fin on the body, a gunwale into the boat. Marches only prop j, from a start
// bias of a few grid cells (closer in, the baked field's error is as large as the distance being measured)
// to where the ray leaves the prop's bounding sphere. c is dot(n, l). The first sample measures how far
// the origin sits inside the prop: the tracer's step floor (0.12 percent of the distance) can land the hit
// that deep, and the ray then needs that depth / c more before it is out. Fades out at the terminator,
// where the diffuse term is nearly gone and field error would show as speckle, and on props too small on
// screen to show the shadow.
fn propSelfShadow(o: vec3f, l: vec3f, c: f32, j: u32) -> f32 {
  if (c <= 0.0) { return 1.0; }
  let a = props[j * 4u];
  let rb = a.w * propBoundLocal(props[j * 4u + 1u].w);
  let lod = 1.0 - smoothstep(0.03 * rb, 0.06 * rb, gFoot);
  if (lod <= 0.0) { return 1.0; }
  let cell = rb * 2.0 / PBR;
  let oc = o - a.xyz;
  let b = -dot(oc, l);
  let tEnd = b + sqrt(max(b * b - dot(oc, oc) + rb * rb, 0.0));
  var t = 0.0;
  var res = 1.0;
  var dp = 1e3;
  for (var k = 0; k < 17; k++) {
    let ds = extraDistI(o + l * t, j);
    if (k == 0) {
      t = (max(0.02, 2.5 * cell) + max(-ds, 0.0) / max(c, 0.05)) * (0.85 + 0.3 * gJit);
      if (t >= tEnd) { break; }
      continue;
    }
    res = min(res, SUN_K * ds / t);
    if (res < 0.002) { res = 0.0; break; }
    // while the ray is drawing away from the surface it may stride (a grazing ray would use up the
    // steps crawling along a flat flank); while it closes on a surface, plain sphere tracing, so it
    // cannot jump a thin wall
    let st = ds * 0.85;
    t += max(select(st, max(st, 0.2 * t), ds >= dp), cell * 0.5);
    dp = ds;
    if (t >= tEnd) { break; }
  }
  return mix(1.0, clamp(res, 0.0, 1.0), lod * smoothstep(0.0, 0.12, c));
}
fn shadeProp(p: vec3f, rd: vec3f, j: u32, eta: f32) -> vec3f {
  gSkip = 1u << (MAXR + j);
  let c = shadePropI(p, rd, j, eta);
  gSkip = 0u;
  return c;
}
fn shadePropI(p: vec3f, rd: vec3f, j: u32, eta: f32) -> vec3f {
  // normal from the exact shape formula in the toy's own frame: the baked 128^3 grid's trilinear
  // steps showed as stripes ("zebra") in the shading. The scanned duck only has its grid.
  let tt = props[j * 4u + 1u].w;
  var n: vec3f;
  gPropVar = props[j * 4u + 3u].w;
  if (tt < 2.5 || (tt > 7.5 && tt < 8.5) || useModel(tt, gPropVar)) {
    let e = max(0.003, props[j * 4u].w * propBoundLocal(tt) * 2.0 / PBR * 0.7);
    let k = vec2f(1.0, -1.0);
    n = normalize(k.xyy * extraDistI(p + k.xyy * e, j) + k.yyx * extraDistI(p + k.yyx * e, j) +
                  k.yxy * extraDistI(p + k.yxy * e, j) + k.xxx * extraDistI(p + k.xxx * e, j));
  } else {
    var q = propLocal(p, j);
    let an = props[j * 4u + 2u].w;
    // the reef fish are baked straight and bent by the swim wave: un-bend the point, and keep the wave's
    // shear for the normal
    var shear = 0.0;
    if (tt > 9.5) {
      let l0 = propBend(q.x - 0.01, tt, an); let l1 = propBend(q.x + 0.01, tt, an);
      shear = (l1 - l0) / 0.02;
      q.z -= 0.5 * (l0 + l1);
    }
    let e = 0.0015;
    let k = vec2f(1.0, -1.0);
    var gl = k.xyy * propSDF(q + k.xyy * e, tt, an) + k.yyx * propSDF(q + k.yyx * e, tt, an) +
             k.yxy * propSDF(q + k.yxy * e, tt, an) + k.xxx * propSDF(q + k.xxx * e, tt, an);
    gl.x -= gl.z * shear;
    // local -> world: rows of the stored rotation are the body axes
    n = normalize(props[j * 4u + 1u].xyz * gl.x + props[j * 4u + 2u].xyz * gl.y + props[j * 4u + 3u].xyz * gl.z);
  }
  let m = propMat(propLocal(p, j), props[j * 4u + 1u].w, props[j * 4u + 2u].w);
  var alb = m.rgb;
  let L = R.sunDir.xyz;
  let t = props[j * 4u + 1u].w;
  // leopard sharks and rays are countershaded: pale cream-white below
  if (t > 7.5 && t < 8.5) { alb = mix(alb, vec3f(0.62, 0.6, 0.55), 1.0 - smoothstep(-0.7, -0.2, n.y)); }
  if (t > 8.5 && t < 9.5) { alb = mix(alb, vec3f(0.72, 0.7, 0.64), 1.0 - smoothstep(-0.5, 0.1, n.y)); }
  if (t > 10.5 && t < 11.5 && !useModel(t, gPropVar)) { alb = mix(alb, vec3f(0.6, 0.56, 0.38), 1.0 - smoothstep(-0.6, -0.1, n.y)); }   // kelp bass: yellowish below
  if (t > 9.5 && t < 10.5 && !useModel(t, gPropVar)) { alb = mix(alb, vec3f(0.98, 0.42, 0.08), (1.0 - smoothstep(-0.6, -0.1, n.y)) * 0.5); }
  // light transport through the material: hollow vinyl toys and the polyethylene kayak shell transmit
  // through their walls (tinted, two walls deep); the shark's flesh only lets light through its thin
  // fins and fin edges (mean free path of a few mm)
  var trans = 0.0;
  var tint = alb;
  if (t < 4.5) { trans = translucency(n, rd, L, 0.0, 1.0) * select(0.55, 0.22, t < 2.5); }
  else if (t < 5.5) { trans = translucency(n, rd, L, 0.0, 1.0) * 0.18; }
  else if (t > 7.5) {
    let th = propThickness(p, n, j, 0.08);
    trans = translucency(n, rd, L, th, 0.012) * 0.8;
    tint = alb * vec3f(1.0, 0.75, 0.6);   // light through flesh comes out warm
  }
  // the prop's shadow on itself, one call site for both branches. See-through vinyl lets a good part of
  // the sun through its own walls
  let lS = select(L, -gRs, p.y < eta);
  let sS = max(propSelfShadow(p + n * 0.01, lS, dot(n, lS), j), select(0.0, 0.45, t > 2.5 && t < 4.5));
  if (p.y < eta) {
    let depth = max(eta - p.y, 0.0);
    let Ts = exp(-gKd * depth / max(-gRs.y, 0.1)) * gSunTrans;
    gSelfSh = sS;
    gInWater = true;
    let cu = lightUnder(p, n, alb * 0.8, eta, 1.0) + tint * gSun * Ts * CA(p.xz) * kelpShade(p) * translucency(n, rd, -gRs, select(0.0, propThickness(p, n, j, 0.08), t > 7.5), select(1.0, 0.012, t > 7.5)) * select(0.4, 0.8, t > 7.5);
    gInWater = false;
    gSelfSh = 1.0;
    // the sun's highlight through the water (a flank, a fin: never fully matte)
    return cu + gSun * Ts * CA(p.xz) * kelpShade(p) * sS * ggx(n, -rd, -gRs, 0.28, 0.004) * 0.6;
  }
  // wet sheen just above the waterline
  let wet = smoothstep(eta + 0.08, eta, p.y);
  // an animal out of the water (stranded, flopping, a fin through the surface) is wet all over: a darker
  // skin, a tighter highlight and a film on top. On dry sand eta is the sand itself, so a beached body
  // stays inside this band
  let wetA = select(0.0, 1.0 - smoothstep(eta + 0.7, eta + 1.1, p.y), t > 7.5);
  let sh = softShadow(p + n * 0.01, L);
  gMask = pointMask(p, 0.3);
  let ao = clamp(0.5 + 0.5 * min(rockDist(p + n * 0.1).x / 0.1, 1.0), 0.4, 1.0);
  let Fp = fresnel(dot(n, -rd));
  var col = alb * mix(1.0, 0.72, wetA) * (gSun * max(dot(n, L), 0.0) * sh * sS + skyAmb(n) * ao) * (1.0 - Fp * 0.3);
  col += gSun * sh * sS * ggx(n, -rd, L, mix(m.w, 0.12, max(wet, wetA * 0.7)), 0.04);
  // transmitted sunlight, and skylight scattered through from the far side
  col += tint * gSun * sh * trans;
  if (t < 5.5) { col += tint * skyAmb(-n) * select(0.2, 0.06, t < 2.5 || t > 4.5); }
  // glossy vinyl and enamel paint have a clear top coat
  let coat = max(select(0.0, 1.0, t < 5.5 || (t > 5.5 && t < 6.5 && m.w < 0.26)), wetA * 0.6);
  col += gSun * sh * sS * ggx(n, -rd, L, 0.07, 0.04) * 0.6 * coat;
  let rr = reflect(rd, n);
  // the reflection sees sky only above the horizon; below it, the warm sunlit beach
  let env = select(skyAmb(vec3f(0.0, -1.0, 0.0)) * 0.6, skyRough(rr, m.w), rr.y > 0.0);
  col += env * fresnel(dot(n, -rd)) * mix(0.18, 0.35, coat) * ao;
  if (abs(f32(j + MAXR) - R.scatter.w) < 0.5) { col += vec3f(0.05, 0.09, 0.12); }
  return col;
}
// Giant kelp frond: olive-gold translucent blades, darker stipe, glossy bladders; slick when wet.
fn shadeRope(p: vec3f, rd: vec3f, j: u32, eta: f32) -> vec3f {
  let hh = ropePart(p, j);
  var n = hh.n;
  if (dot(n, rd) > 0.0) { n = -n; }
  let part = hh.part;
  // texture pinned to the frond (it moves with it instead of sliding over it)
  let v = vnoise2(hh.uv * vec2f(5.0, 2.0) + vec2f(f32(j) * 7.0, 0.0));
  let streak = 0.5 + 0.5 * sin(hh.uv.y * 9.0 + 0.6 * sin(hh.uv.x * 7.0));
  var alb = mix(vec3f(0.13, 0.085, 0.03), vec3f(0.22, 0.15, 0.05), v) * (0.8 + 0.35 * streak);   // blade
  if (part < 0.5) { alb = vec3f(0.14, 0.095, 0.035) * (0.85 + 0.3 * v); }   // stipe
  if (part > 1.5) { alb = vec3f(0.24, 0.18, 0.06) * (0.9 + 0.2 * v); }      // bladder
  if (p.y < eta) { return lightUnder(p, n, alb * 0.85, eta, 1.0); }
  let L = R.sunDir.xyz;
  let sh = softShadow(p + n * 0.01, L);
  var col = alb * (gSun * max(dot(n, L), 0.0) * sh + skyAmb(n));
  // thin blades glow amber with the sun behind them
  if (part > 0.5 && part < 1.5) { col += alb * vec3f(1.6, 1.1, 0.35) * gSun * sh * max(-dot(n, L), 0.0) * 0.7; }
  let wet = smoothstep(eta + 0.3, eta, p.y) * 0.6 + 0.4;
  col += gSun * sh * ggx(n, -rd, L, select(0.3, 0.18, part > 1.5), 0.04) * wet;
  col += skyR(reflect(rd, n)) * fresnel(dot(n, -rd)) * 0.25 * wet;
  return col;
}
fn shadeRock(p: vec3f, rd: vec3f, id: f32, eta: f32) -> vec3f {
  if (id >= f32(MAXR)) { return shadeProp(p, rd, u32(id) - MAXR, eta); }
  gMask = pointMask(p, 0.4);
  let n = rockNormal(p, id);
  var alb = rockAlbedo(p, n, id);
  let ao = rockAO(p, n);
  let am = algaeRock(p, id);
  alb = mix(alb, vec3f(0.05, 0.085, 0.03), am * 0.85);
  let glow = bioGlow(am, RT(p.xz).z);
  if (p.y < eta) {
    alb = mix(alb * 0.55, vec3f(0.07, 0.10, 0.05), 0.25);
    return lightUnder(p, n, alb, eta, ao) + glow;
  }
  let L = R.sunDir.xyz;
  // Runoff film (rockFilm), sampled by the direction from the rock's centre: clear water over the darkened
  // rock, its surface smooth and tilted by the thickness gradient (a running thread has a rounded top)
  let rc = rocks[u32(id) * 2u];
  let fd = normalize(p - rc.xyz);
  let fuv = rfUV(fd);
  let hF = textureSampleLevel(filmTex, repSamp, fuv, i32(id), 0.0).x;
  let du = vec2f(1.0 / RF_W, 0.0); let dv = vec2f(0.0, 1.0 / RF_H);
  let gx = textureSampleLevel(filmTex, repSamp, fuv + du, i32(id), 0.0).x - textureSampleLevel(filmTex, repSamp, fuv - du, i32(id), 0.0).x;
  let gy = textureSampleLevel(filmTex, repSamp, fuv + dv, i32(id), 0.0).x - textureSampleLevel(filmTex, repSamp, fuv - dv, i32(id), 0.0).x;
  // east is the +u direction of the map (rfDir: d/dlon = cos lat (-sin lon, 0, cos lon)), north the +v direction
  let east = normalize(cross(fd, vec3f(0.0, 1.0, 0.0)) + vec3f(1e-4, 0.0, 0.0)); let north = cross(east, fd);
  let wet = smoothstep(0.02, 0.3, hF);
  // damp rock (film memory, z): dark for minutes after the water leaves it, with only a faint sheen
  let damp = max(wet, textureSampleLevel(filmTex, repSamp, fuv, i32(id), 0.0).z);
  // (a millimetre of water over a 2.5 cm texel: a slope of a few hundredths, no more)
  let nF = normalize(n - (east * gx + north * gy) * 0.08 * wet);
  alb *= mix(1.0, 0.55, damp);
  let sh = softShadow(p + n * 0.006, L);
  let frF = fresnel(dot(nF, -rd));
  let roughF = mix(0.3, 0.12, smoothstep(0.2, 0.8, hF));
  var col = alb * (gSun * max(dot(n, L), 0.0) * sh + skyAmb(n) * ao) * (1.0 - frF * 0.15 * wet);
  col += gSun * sh * ggx(n, -rd, L, 0.55, 0.03) * 0.3 * (1.0 - wet);
  col += gSun * sh * ggx(n, -rd, L, 0.4, 0.03) * 0.15 * damp * (1.0 - wet);
  col += gSun * sh * ggx(nF, -rd, L, roughF, 0.02) * 0.5 * wet;
  col += skyRough(reflect(rd, nF), roughF) * frF * 0.15 * wet * ao;
  if (abs(id - R.scatter.w) < 0.5) { col += vec3f(0.05, 0.09, 0.12); }
  return col + glow * 0.6;
}
fn shadeRockSimple(p: vec3f, id: f32) -> vec3f {
  if (id >= f32(MAXR)) {
    let j = u32(id) - MAXR;
    return propMat(propLocal(p, j), props[j * 4u + 1u].w, props[j * 4u + 2u].w).rgb * (gSun * 0.5 + gAmbUp * 0.5);
  }
  gMask = pointMask(p, 0.1);
  let n = rockNormal(p, id);
  let L = R.sunDir.xyz;
  // the same darkened base the real rock shows (algae, damp from the film map), with a two-tap rockAO
  var alb = mix(rockAlbedo(p, n, id), vec3f(0.05, 0.085, 0.03), algaeRock(p, id) * 0.85);
  let f = textureSampleLevel(filmTex, repSamp, rfUV(normalize(p - rocks[u32(id) * 2u].xyz)), i32(id), 0.0);
  alb *= mix(1.0, 0.55, max(smoothstep(0.02, 0.3, f.x), f.z));
  let q1 = p + n * 0.09; let q2 = p + n * 0.3;
  let d1 = min(rockDist(q1).x, q1.y - Sd(q1.xz));
  let d2 = min(rockDist(q2).x, q2.y - Sd(q2.xz));
  let ao = clamp(1.0 - 1.6 * ((0.09 - d1) * 1.5 + (0.3 - d2) * 1.27), 0.15, 1.0);
  return alb * (gSun * max(dot(n, L), 0.0) + skyAmb(n) * ao);
}
// Photoscanned sand detail with hex-tiling (Heitz & Neyret 2018, Mikkelsen 2022): three randomly offset
// copies on a triangle grid, colour blended so variance (contrast) is preserved, normals with sharpened
// weights. No repeat or seam is visible. layer 0 = dry trampled sand, 1 = damp sand. Tile sizes in metres.
const SD_TS = vec2f(1.6, 1.2);
fn sdHash(v: vec2i) -> vec2f {
  let q = vec2f(v);
  return fract(sin(vec2f(dot(q, vec2f(127.1, 311.7)), dot(q, vec2f(269.5, 183.3)))) * 43758.5453);
}
struct SandDet { lum: f32, n: vec2f }
fn sandDet(xz: vec2f, layer: i32, foot: f32) -> SandDet {
  let ts = select(SD_TS.x, SD_TS.y, layer == 1);
  let uv = xz / ts;
  let lod = clamp(log2(max(foot, 1e-6) / ts * 2048.0), 0.0, 11.0);
  let sk = vec2f(uv.x - 0.57735027 * uv.y, 1.15470054 * uv.y) * 3.464;
  let base = vec2i(floor(sk));
  let f = fract(sk);
  let z = 1.0 - f.x - f.y;
  var w = vec3f(z, f.y, f.x);
  var v1 = base; var v2 = base + vec2i(0, 1); var v3 = base + vec2i(1, 0);
  if (z <= 0.0) { w = vec3f(-z, 1.0 - f.y, 1.0 - f.x); v1 = base + vec2i(1, 1); v2 = base + vec2i(1, 0); v3 = base + vec2i(0, 1); }
  let lc = layer * 2; let ln = layer * 2 + 1;
  let L = vec3f(0.2126, 0.7152, 0.0722);
  let mean = dot(textureSampleLevel(sandDetail, repSamp, vec2f(0.5), lc, 11.0).rgb, L);
  let u1 = uv + sdHash(v1); let u2 = uv + sdHash(v2); let u3 = uv + sdHash(v3);
  let c = vec3f(dot(textureSampleLevel(sandDetail, repSamp, u1, lc, lod).rgb, L),
                dot(textureSampleLevel(sandDetail, repSamp, u2, lc, lod).rgb, L),
                dot(textureSampleLevel(sandDetail, repSamp, u3, lc, lod).rgb, L));
  let lum = mean + dot(w, c - mean) / max(length(w), 1e-3);
  let ws = w * w * w;
  let n = (textureSampleLevel(sandDetail, repSamp, u1, ln, lod).xy * ws.x + textureSampleLevel(sandDetail, repSamp, u2, ln, lod).xy * ws.y
         + textureSampleLevel(sandDetail, repSamp, u3, ln, lod).xy * ws.z) / max(ws.x + ws.y + ws.z, 1e-5) * 2.0 - 1.0;
  return SandDet(lum / max(mean, 1e-3), n);
}
fn shadeSandAir(p: vec3f, rd: vec3f, t: f32) -> vec3f {
  let n0 = sandNormal(p.xz);
  let foot = t * R.camRight.w * 2.0 / R.misc.y;
  // on a grazing surface the pixel's footprint stretches along the view by 1 / cos: the scan LOD and the albedo
  // fades take the geometric mean of the two axes with a clamped ratio, as anisotropic filtering does
  let footA = foot * sqrt(clamp(1.0 / max(abs(dot(n0, -rd)), 1e-3), 1.0, 8.0));
  let rt = RT(p.xz);
  // the two stages of the moisture channel (WET_D): the surface film, and the damp memory of where water has been
  let wet = clamp((rt.w - WET_D) / (1.0 - WET_D), 0.0, 1.0);
  let damp = clamp(rt.w / WET_D, 0.0, 1.0);
  // freshly drained sand holds a water film: smooth and mirror-like; it roughens as it dries
  let film = smoothstep(0.55, 0.95, wet);
  // scanned detail: dry trampled sand up the beach, damp packed sand where the swash reaches
  let wz = 1.0 - smoothstep(0.1, 0.45, damp);
  var sdl = 1.0; var sdn = vec2f(0.0);
  if (wz > 0.02) { let d = sandDet(p.xz, 0, footA); sdl = d.lum; sdn = d.n * 0.55; }
  if (wz < 0.98) { let d = sandDet(p.xz, 1, footA); sdl = mix(d.lum, sdl, wz); sdn = mix(d.n * 0.7, sdn, wz); }
  // GL normal map: green points to image-up (world -z)
  var n = normalize(n0 + vec3f(sdn.x, 0.0, -sdn.y) * (1.0 - film));
  // keep the La Jolla colour calibrated from photos; take only (softened) brightness variation from the scan
  let gF0 = gFoot;
  gFoot = footA;
  var alb = sandAlbedo(p.xz) * clamp(mix(1.0, sdl, 0.75), 0.55, 1.5);
  gFoot = gF0;
  // trampled relief turns more facets toward the blue sky; keep the sunny midday beach warm beige
  alb *= vec3f(1.1, 1.04, 0.92);
  // trampled upper beach: churned lumps everywhere plus fresher prints (the swash wipes them lower down)
  let dryZone = 1.0 - smoothstep(0.05, 0.35, damp);
  let kc = dryZone * (1.0 - smoothstep(0.015, 0.06, foot));
  let kf = dryZone * (1.0 - smoothstep(0.006, 0.022, foot));
  if (kc > 0.0) {
    let e = 0.008;
    let c0 = churnH(p.xz);
    var g = vec2f(churnH(p.xz + vec2f(e, 0.0)) - c0, churnH(p.xz + vec2f(0.0, e)) - c0) / e * kc;
    var f0 = 0.0;
    if (kf > 0.0) {
      f0 = footH(p.xz);
      g += vec2f(footH(p.xz + vec2f(e, 0.0)) - f0, footH(p.xz + vec2f(0.0, e)) - f0) / e * kf;
    }
    n = normalize(n - vec3f(g.x, 0.0, g.y));
    alb *= 1.0 - 4.0 * min(-f0, 0.02) * kf;   // churned sand in the pits is a touch darker
  }
  // at full wetness take the submerged sand's tint (shadeSandUnder: sandAlbedo * 0.62, 0.6, 0.57; the 1.1,
  // 1.04, 0.92 warm factor above divided back out) so a zero-depth swash sheet meets the wet sand beside it
  // without a brightness step at its edge
  // once the film has gone, damp sand holds a part of that darkening and fades with the memory
  alb = mix(alb, alb * vec3f(0.564, 0.577, 0.62), max(smoothstep(0.0, 0.6, wet), 0.3 * damp));
  // dark heavy-mineral laminae on the beach face (Inman 1953): thin shore-parallel streaks exposed in the
  // swash zone where the backwash has cut into the laminated sand
  // (the fine streak term fades to its small mean past Nyquist: narrow streaks only alias further out)
  let lamF = 1.0 - smoothstep(0.25, 0.5, footA * 23.0);
  let lamZ = smoothstep(0.72, 0.9, vnoise2(vec2f(p.z * 5.0, p.x * 0.35) + 7.0)) * mix(0.026, smoothstep(0.84, 0.95, vnoise2(vec2f(p.z * 23.0, p.x * 0.9))), lamF);
  let swashBand = smoothstep(R.misc3.z - 0.1, R.misc3.z + 0.15, p.y) * smoothstep(R.misc3.z + 0.7, R.misc3.z + 0.35, p.y);
  alb *= 1.0 - 0.4 * lamZ * swashBand;
  let L = R.sunDir.xyz;
  let sh = softShadow(p + n * 0.006, L) * ropeShadow(p + n * 0.006, L);
  // shells (shellCell) lie where the swash reaches: their shadows and contact darkening on the sand
  let shellOn = p.y < R.misc3.z + 1.6 && foot < 0.05;
  var shS = 1.0; var shA = 1.0;
  if (shellOn && foot < 0.005) { shS = shellShadow(p.xz, 0.0, L, foot); shA = shellAO(p.xz, foot); }
  let ao = sandAO(p);
  // the floating canopy shades the beach beside it (the kelp shadow volume, read along the sun in air)
  let gRs0 = gRs; gRs = -L; let ks = kelpShade(p); gRs = gRs0;
  // wet sand reflects the sky like a dull mirror (the classic low-tide sheen at La Jolla Shores); what the
  // film reflects it does not pass on to the sand below (1 - F)
  let F = fresnel(dot(n0, -rd));
  let Fw = F * (0.15 + 0.85 * film) * wet;
  // sand is a rough granular diffuser, not Lambert (PHOTOREAL_TRICKS.md try 10): Oren-Nayar in Fujii's
  // form, sigma 0.85 dry, a little smoother damp; darker face-on, brighter toward grazing and backlit
  let nvS = max(dot(n, -rd), 1e-3); let nlS = max(dot(n, L), 0.0);
  let sON = dot(L, -rd) - nlS * nvS;
  let tON = select(1.0, max(nlS, nvS), sON > 0.0);
  let sig = mix(0.85, 0.55, wet);
  let on = (1.0 + sig * sON / tON) / (1.0 + 0.2876 * sig);   // (relative to Lambert: Fujii's A + B s/t, times pi)
  var col = alb * (gSun * nlS * on * sh * shS * ks + skyAmb(n) * ao * shA) * (1.0 - Fw);
  col += skyRough(reflect(rd, n0), mix(0.65, 0.07, film)) * Fw * ao;
  col += gSun * sh * shS * ks * ggx(n, -rd, L, mix(0.65, 0.07, film), 0.02) * wet;
  if (shellOn) { col = shellShadeAir(col, p, rd, n0, foot, wet, film, sh, ao, alb); }
  // drying foam residue on the sand
  let fc = foamCover(p.xz, max(rt.z - 0.3, 0.0));
  col = mix(col, vec3f(0.85) * (gSun * max(dot(n, L), 0.0) * sh + skyAmb(n)), fc * 0.35);
  return col * (1.0 - 0.45 * clamp(hoverRing(p, 2.0), 0.0, 1.0));
}
// A shell on the beach, seen in air: met along the ray when near (shellRay), else drawn where the ray met
// the sand; faded out under ~2 px. Wet shells darken only a little (they don't soak water up like sand) and
// turn glossy under the swash film; thin ones let the sun through.
fn shellShadeAir(cIn: vec3f, p: vec3f, rd: vec3f, n0: vec3f, foot: f32, wet: f32, film: f32, sh: f32, ao: f32, salb: vec3f) -> vec3f {
  let ps = p - rd * shellRay(p, rd, n0, foot);
  let sk = shellPick(ps.xz, foot, true);
  if (sk.e.h <= 0.0) { return cIn; }
  let sw = smoothstep(1.5, 3.0, sk.s.sz / foot);
  if (sw <= 0.0) { return cIn; }
  let L = R.sunDir.xyz;
  let nS = shellNormal(sk.s, ps.xz, n0, foot);
  var sa = sk.e.alb * mix(1.0, 0.82, wet);
  // sand: lying in a cup, and dusted over what barely shows above the sand
  let dust = smoothstep(0.003, 0.0, sk.e.h) * (0.4 + 0.6 * mix(0.5, vnoise2(ps.xz * 700.0), fadeK(700.0)));
  let sd = max(sk.e.sand, dust * 0.8);
  sa = mix(sa, salb, sd);
  let rough = mix(mix(sk.e.rough, 0.85, sd), 0.07, film * 0.85);
  let shS = shellShadow(ps.xz, sk.e.h + 0.0006, L, foot);
  var c = sa * (gSun * max(dot(nS, L), 0.0) * sh * shS + skyAmb(nS) * ao * mix(0.7, 1.0, smoothstep(0.0, 0.004, sk.e.h)));
  let Fs = fresnel(dot(nS, -rd));
  c += skyRough(reflect(rd, nS), rough) * Fs * (1.0 - rough) * (1.0 - sd);
  c += gSun * sh * shS * ggx(nS, -rd, L, max(rough, 0.06), 0.045) * (1.0 - sd * 0.8);
  // thin shell lets the sun through (bean clams, the edges of pieces)
  c += sa * vec3f(1.15, 1.0, 0.85) * gSun * sh * translucency(nS, rd, L, 0.0004, 0.0006) * sk.e.thin * 0.5;
  return mix(cIn, c, sw);
}
// Drift kelp: olive-amber and slick when fresh, shrivelled near-black (with sun-bleached bits) as it dries.
fn shadeKelp(p: vec3f, rd: vec3f) -> vec3f {
  let e = DX * 0.5;
  let c = kelpSurf(p.xz);
  let hx0 = kelpSurf(p.xz - vec2f(e, 0.0)); let hx1 = kelpSurf(p.xz + vec2f(e, 0.0));
  let hz0 = kelpSurf(p.xz - vec2f(0.0, e)); let hz1 = kelpSurf(p.xz + vec2f(0.0, e));
  let n = normalize(vec3f(hx0 - hx1, 2.0 * e, hz0 - hz1));
  let kt = KT(p.xz);
  let dry = kt.y;
  let v = fbm2(p.xz * 18.0, 3);
  var alb = mix(vec3f(0.15, 0.1, 0.045), vec3f(0.085, 0.06, 0.03), v);
  // fibrous streaks along the fronds
  alb *= 0.7 + 0.6 * vnoise2(p.xz * vec2f(140.0, 35.0) + vec2f(p.z * 20.0, 0.0));
  alb = mix(alb, mix(vec3f(0.05, 0.04, 0.03), vec3f(0.17, 0.14, 0.1), smoothstep(0.62, 0.85, v)), dry);
  // crevices between tangled strands stay dark
  let ao = clamp(0.8 + (c - 0.25 * (hx0 + hx1 + hz0 + hz1)) * 40.0, 0.45, 1.0);
  let L = R.sunDir.xyz;
  let sh = softShadow(p + n * 0.01, L);
  var col = alb * (gSun * max(dot(n, L), 0.0) * sh + skyAmb(n) * ao) * (1.0 - fresnel(dot(n, -rd)) * 0.3 * (1.0 - dry));
  let wet = 1.0 - dry;
  // thin wet fronds glow amber when the sun shines through them
  let back = pow(max(dot(rd, L), 0.0), 3.0);
  col += gSun * sh * vec3f(0.5, 0.33, 0.06) * back * 0.35 * wet * (1.0 - smoothstep(0.004, 0.03, kt.x));
  // slick surface
  col += gSun * sh * ggx(n, -rd, L, mix(0.32, 0.6, dry), 0.04) * (0.15 + 0.45 * wet);
  col += skyRough(reflect(rd, n), mix(0.32, 0.6, dry)) * fresnel(dot(n, -rd)) * 0.3 * wet * ao;
  return col;
}
// ---------------------------------------------------------------- sea floor debris (DEBRIS.md)
// Loose pieces lying on the sand under water, drawn into the sand shading: drift giant kelp (blade pieces,
// stipe lengths, straps of feather boa kelp), surfgrass ribbons, tufts of red algae, bleached old blades,
// dead sand dollar discs, and the hash (shell and sand dollar bits, small dark blade bits) on a finer grid.
// By count, surfgrass and kelp blade pieces are about equal, feather boa a tenth of the kelp, reds a few
// percent. Pieces collect in ripple troughs (the hash most of all), at the foot of rocks and in deeper water;
// float-less pieces slide back and forth with the surge (bedDrift) and turn to lie along it; fresh olive
// blades go dark brown, then pale. R.debris.x is the Sea floor debris setting: 0 clear (<0.05 pieces/m^2),
// 1 light (~0.2), 2 moderate (~0.6), 3 heavy (~2.5, windrows in the troughs), 4 very heavy (~6, troughs
// matted over). Two coarse grids (0.5 m cells, a piece each at most) and a fine one (0.15 m) for the hash.
struct DebI { c: vec2f, ax: vec2f, sz: f32, w: f32, kind: i32, age: f32, seed: f32 }
var<private> gDebXZ: vec2f = vec2f(0.0);   // the point being shaded (debrisCell skips pieces that cannot reach it)
struct DebS { d: f32, alb: vec3f, tilt: vec2f, thin: f32, h: f32 }
fn bedDrift(xz: vec2f) -> vec2f { return textureSampleLevel(driftTex, linSamp, uvOf(xz), 0.0).xy * R.debris.z; }
fn bedSed(xz: vec2f) -> f32 { return textureSampleLevel(driftTex, linSamp, uvOf(xz), 0.0).z; }
// pieces per m^2 at setting sv
fn debrisRate(sv: f32) -> f32 {
  var tab = array<f32, 5>(0.03, 0.35, 1.2, 4.0, 9.0);
  let i = i32(clamp(floor(sv), 0.0, 3.0));
  return mix(tab[i], tab[i + 1], clamp(sv - f32(i), 0.0, 1.0));
}
// how the bed here takes debris, relative to the flat's mean: under water only, patchy, more in deeper
// water (toward the forest that sheds it) and at the foot of a rock (asked at a piece's rest centre, so a piece
// is all there or not there at all)
fn debrisPlace(c: vec2f, rockF: f32) -> f32 {
  let y = Sd(c);
  let under = 1.0 - smoothstep(R.misc3.z - 0.3, R.misc3.z - 0.08, y);
  if (under <= 0.0) { return 0.0; }
  let pch = 0.4 + 0.6 * smoothstep(0.3, 0.7, vnoise2(c * 0.45 + vec2f(11.3, 4.1)));
  let deep = 0.6 + 0.5 * smoothstep(-0.3, -1.3, y);
  return under * pch * deep * (1.0 + 2.5 * rockF);
}
// how near a rest centre is to the rest places of pieces that could be drawn at the shaded point: the segment
// from most to least mobile (coarse kinds 1.0 to 0.1, hash kinds 0.5 to 0.15, see mobs in debrisCell)
fn debrisRestDist(c: vec2f, lv: i32, dr0: vec2f) -> f32 {
  let a = gDebXZ - dr0 * select(1.0, 0.5, lv == 2);
  let ab = dr0 * select(0.9, 0.35, lv == 2);
  let t = clamp(dot(c - a, ab) / max(dot(ab, ab), 1e-8), 0.0, 1.0);
  return length(c - a - ab * t);
}
// the rock foot term of debrisPlace at a rest centre, which can be metres from the shaded point: it builds its
// own rock mask (0.85 m pad, past the 0.8 m the term reaches) and leaves the caller's as it found it
fn debrisRockFoot(c: vec2f) -> f32 {
  let q = vec3f(c.x, Sd(c), c.y);
  let m0 = gMask;
  gMask = pointMask(q, 0.85) & ((1u << MAXR) - 1u);
  let d = rockDist(q).x;
  gMask = m0;
  return smoothstep(0.8, 0.1, d);
}
fn debrisCell(ci: vec2i, lv: i32, dr0: vec2f) -> DebI {
  var s = DebI(vec2f(0.0), vec2f(1.0, 0.0), 0.0, 0.0, 0, 0.0, 0.0);
  let S = select(0.5, 0.15, lv == 2);
  let k = ci + select(select(vec2i(0), vec2i(4231, -911), lv == 1), vec2i(-1777, 3019), lv == 2);
  let h0 = hash2i(k + vec2i(23, 5));
  // pieces per cell: the setting's rate over the two coarse grids; the hash about three times as many, and a
  // little of it in the troughs even on a clear day
  let rate = debrisRate(R.debris.x);
  let per = select(rate * 0.125, rate * 3.0 * 0.0225 + 0.006, lv == 2);
  // placement multiplies this by at most 3.85 (a rock's foot in deep water) and, for the hash, 1.85 more (a
  // trough): at the light settings most cells stop here
  if (h0 > per * select(3.85, 7.13, lv == 2)) { return s; }
  let h5 = hash2i(k + vec2i(3, 79)); let h6 = hash2i(k + vec2i(19, 67));
  // where it rests, in its cell; nothing to do if no piece of any kind from there can reach here (the largest
  // reach on each grid, from the sizes below and the test after the slide)
  let c0 = (vec2f(ci) + 0.5 + (vec2f(h5, h6) - 0.5) * 0.8) * S;
  if (debrisRestDist(c0, lv, dr0) > select(0.41, 0.04, lv == 2)) { return s; }
  let h1 = hash2i(k + vec2i(7, 43)); let h2 = hash2i(k + vec2i(61, 9)); let h3 = hash2i(k + vec2i(37, 29));
  let h4 = hash2i(k + vec2i(53, 17));
  s.seed = hash2i(k + vec2i(89, 11));
  s.age = h3;
  if (lv < 2) {
    // 0 kelp blade piece, 1 stipe length, 2 surfgrass ribbon, 3 red algae tuft, 4 feather boa strap, 5 bleached
    // old blade, 9 dead sand dollar disc
    // (a storm sheds whole blades: the pieces run bigger at the heavy settings)
    let big = 1.0 + 0.13 * clamp(R.debris.x - 1.0, 0.0, 3.0);
    if (h1 < 0.4) { s.kind = 0; s.sz = mix(0.05, 0.4, h2 * h2) * big; s.w = s.sz * mix(0.13, 0.2, h4); }
    else if (h1 < 0.6) { s.kind = 2; s.sz = mix(0.15, 0.5, h2); s.w = mix(0.002, 0.004, h4); }
    else if (h1 < 0.67) { s.kind = 1; s.sz = mix(0.06, 0.3, h2) * big; s.w = mix(0.004, 0.008, h4); }
    else if (h1 < 0.74) { s.kind = 4; s.sz = mix(0.1, 0.35, h2) * big; s.w = mix(0.008, 0.016, h4); }
    else if (h1 < 0.78) { s.kind = 3; s.sz = mix(0.03, 0.08, h2); s.w = s.sz; }
    else if (h1 < 0.9) { s.kind = 5; s.sz = mix(0.06, 0.3, h2 * h2) * big; s.w = s.sz * mix(0.13, 0.2, h4); s.age = 1.0; }
    else { s.kind = 9; s.sz = mix(0.05, 0.09, h2); s.w = s.sz; }
  } else {
    // 6 shell bit, 7 blade bit, 8 sand dollar bit
    if (h1 < 0.45) { s.kind = 6; s.sz = mix(0.005, 0.016, h2); s.w = s.sz * mix(0.5, 0.8, h4); }
    else if (h1 < 0.8) { s.kind = 7; s.sz = mix(0.008, 0.025, h2); s.w = s.sz * mix(0.25, 0.5, h4); }
    else { s.kind = 8; s.sz = mix(0.008, 0.02, h2); s.w = s.sz * mix(0.6, 0.9, h4); }
  }
  // slid along with the surge (a loose blade or ribbon goes with the water, a stipe or a shell bit less), and
  // turned to lie along the flow when it runs
  var mobs = array<f32, 10>(1.0, 0.5, 0.9, 0.6, 0.7, 1.0, 0.15, 0.5, 0.25, 0.1);
  let dr = dr0 * mobs[s.kind];
  s.c = c0 + dr;
  if (length(gDebXZ - s.c) > s.sz * 0.7 + 0.02) { s.sz = 0.0; return s; }
  // does this piece exist: asked once, at its rest centre, last because it costs the most. The hash sorts into
  // the ripple troughs; the bigger pieces lie anywhere. Only a piece a rock's foot could tip pays for rockDist.
  var lim = per * debrisPlace(c0, 0.0);
  if (h0 > lim * select(3.5, 6.48, lv == 2)) { s.sz = 0.0; return s; }
  if (lv == 2) { lim *= 0.25 + 1.6 * bedRipple(c0).w; }
  if (h0 > lim * 3.5) { s.sz = 0.0; return s; }
  if (h0 > lim && h0 > lim * (1.0 + 2.5 * debrisRockFoot(c0))) { s.sz = 0.0; return s; }
  let a0 = hash2i(k + vec2i(47, 31)) * 6.2832;
  var ax = vec2f(cos(a0), sin(a0));
  let dl = length(dr);
  if (dl > 0.01) { let dd = dr / dl; ax = normalize(mix(ax, dd * sign(dot(ax, dd) + 1e-3), smoothstep(0.01, 0.08, dl) * 0.75)); }
  s.ax = ax;
  return s;
}
// the piece's 2D distance (m) at xz, its colour, how thin it is, its height and the across-curl of its face
fn debrisEval(s: DebI, xz: vec2f, col: bool) -> DebS {
  var o = DebS(1.0, vec3f(0.0), vec2f(0.0), 0.0, 0.0);
  let d0 = xz - s.c;
  let q = vec2f(dot(d0, s.ax), dot(d0, vec2f(-s.ax.y, s.ax.x)));   // along, across (m)
  let u = clamp(q.x / s.sz + 0.5, 0.0, 1.0);
  let v = q.y;
  let across = vec2f(-s.ax.y, s.ax.x);
  var d = 1.0;
  let kd = s.kind;
  if (kd == 0 || kd == 5 || kd == 7) {
    // a lanceolate blade piece: widest a third along, torn ragged at one end
    let wd = s.w * pow(sin(PI * pow(u, 0.7)), 0.7) * (1.0 + 0.1 * (vnoise2(vec2f(u * 9.0, s.seed * 50.0)) - 0.5)) + 0.0005;
    let tear = 0.3 * s.sz * (vnoise2(vec2f(v * 25.0, s.seed * 30.0)) - 0.5) + 0.08 * s.sz * (vnoise2(vec2f(v * 110.0, s.seed * 70.0)) - 0.5);
    let du = max(-q.x - s.sz * 0.5, q.x - s.sz * 0.5 + tear);
    d = max(abs(v) - wd, du);
    o.thin = 1.0; o.h = 0.0015;
    o.tilt = across * clamp(v / max(s.w, 1e-3), -1.0, 1.0) * 0.5;
  } else if (kd == 1 || kd == 4) {
    // a stipe length / a strap of feather boa: a rounded bar
    d = length(vec2f(max(abs(q.x) - (s.sz * 0.5 - s.w), 0.0), v)) - s.w;
    o.thin = 0.0; o.h = s.w;
    o.tilt = across * clamp(v / max(s.w, 1e-3), -1.0, 1.0) * 0.9;
  } else if (kd == 2) {
    // a surfgrass ribbon, hair-thin, gently curved
    let vv = v - 0.1 * s.sz * sin(u * 5.0 + s.seed * 6.0);
    d = length(vec2f(max(abs(q.x) - (s.sz * 0.5 - s.w), 0.0), vv)) - s.w;
    o.thin = 1.0; o.h = 0.001;
  } else if (kd == 3) {
    // a tuft of red algae
    let ang = atan2(v, q.x);
    d = length(q) - s.sz * 0.5 * (0.75 + 0.35 * vnoise2(vec2f(ang * 2.0, s.seed * 40.0)));
    o.thin = 0.0; o.h = 0.012;
  } else if (kd == 9) {
    // a dead sand dollar: a low pale disc with its five-petal star
    d = length(q) - s.sz * 0.5;
    o.thin = 0.0; o.h = 0.008;
    o.tilt = normalize(d0 + vec2f(1e-5, 0.0)) * smoothstep(0.3, 1.0, length(q) / max(s.sz * 0.5, 1e-3)) * 0.6;
  } else {
    // shell hash / sand dollar bits: small ovals
    d = (length(vec2f(q.x / s.sz, v / s.w)) - 0.5) * min(s.sz, s.w);
    o.thin = 0.0; o.h = 0.003;
  }
  o.d = d;
  if (!col) { return o; }
  // colour by kind and age
  if (kd == 0 || kd == 7) {
    // the decomposition states (SEAFLOOR_REFERENCE.md P3): fresh amber-olive (rare), sunken and fouled dark
    // olive-brown (the usual), leached brown, blackened and sand-crusted
    let fresh = vec3f(0.17, 0.13, 0.05); let fouled = vec3f(0.075, 0.058, 0.028); let leached = vec3f(0.1, 0.075, 0.045); let black = vec3f(0.035, 0.03, 0.025);
    o.alb = mix(mix(fresh, fouled, smoothstep(0.0, 0.12, s.age)), mix(leached, black, smoothstep(0.75, 0.95, s.age)), smoothstep(0.5, 0.7, s.age));
  }
  else if (kd == 5) { o.alb = mix(vec3f(0.21, 0.19, 0.15), vec3f(0.32, 0.3, 0.25), s.seed) * (0.75 + 0.5 * vnoise2(xz * 25.0 + s.seed * 7.0)); }
  else if (kd == 1) { o.alb = vec3f(0.09, 0.065, 0.03); }
  else if (kd == 2) { o.alb = mix(vec3f(0.09, 0.19, 0.055), vec3f(0.34, 0.28, 0.12), smoothstep(0.35, 1.0, s.age)); }
  else if (kd == 3) { o.alb = vec3f(0.24, 0.06, 0.05); }
  else if (kd == 4) { o.alb = vec3f(0.08, 0.06, 0.035) * (0.8 + 0.7 * mix(0.19, smoothstep(0.62, 0.8, vnoise2(xz * 150.0)), fadeK(150.0))); }
  else if (kd == 6) { o.alb = vec3f(0.66, 0.63, 0.57); }
  else if (kd == 9) {
    let ang = atan2(v, q.x);
    let petal = smoothstep(0.55, 0.8, 0.5 + 0.5 * cos(ang * 5.0)) * smoothstep(0.75, 0.3, length(q) / max(s.sz * 0.5, 1e-3));
    o.alb = mix(vec3f(0.62, 0.6, 0.56), vec3f(0.5, 0.48, 0.47), petal) * mix(0.8, 1.0, s.seed);
  }
  else { o.alb = vec3f(0.42, 0.4, 0.44); }
  o.alb *= 0.85 + 0.3 * mix(0.5, vnoise2(xz * 90.0 + s.seed * 10.0), fadeK(90.0));
  if (kd == 0 || kd == 5 || kd == 7) {
    // blade tissue: fine ridges running its length, rugose mottling, and a paler, thinner margin
    let ridge = 0.5 + 0.5 * sin(v * 380.0 + 2.5 * vnoise2(vec2f(u * 18.0, v * 70.0)));
    let mott = vnoise2(vec2f(u * 14.0, v * 90.0) + s.seed * 5.0);
    o.alb *= (0.88 + 0.24 * ridge * fadeK(60.0)) * (0.8 + 0.4 * mix(0.5, mott, fadeK(90.0)));
    o.alb *= 1.0 + 0.35 * (1.0 - smoothstep(0.0, 0.004, abs(d)));
    o.tilt += across * 0.25 * (ridge - 0.5) * fadeK(60.0);
  }
  return o;
}
struct DebHit { d: f32, e: DebS, sz: f32 }
fn debrisPick(xz: vec2f, foot: f32) -> DebHit {
  var best = DebHit(1.0, DebS(1.0, vec3f(0.0), vec2f(0.0), 0.0, 0.0), 0.0);
  // (the slide is held to 4 m, which is what bounds the walk below)
  var dr0 = bedDrift(xz);
  let drL = length(dr0);
  if (drL > 4.0) { dr0 *= 4.0 / drL; }
  gDebXZ = xz;
  for (var lv = 0; lv < 3; lv++) {
    let S = select(0.5, 0.15, lv == 2);
    // pieces smaller than a couple of pixels are not worth looking for
    if (foot > select(0.08, 0.008, lv == 2)) { continue; }
    // walk the cells a piece drawn here could rest in: around the segment from xz - dr0 * (most mobile) to
    // xz - dr0 * (least mobile), widened by the largest reach and by how far a rest centre sits from its cell's
    // middle (0.4 S per axis, 0.566 S on the diagonal). With no drift this is the old 3x3, give or take a row.
    let a = xz - dr0 * select(1.0, 0.5, lv == 2);
    let b = xz - dr0 * select(0.1, 0.15, lv == 2);
    let rr = select(0.41, 0.04, lv == 2);
    let lo = vec2i(floor((min(a, b) - rr - 0.4 * S) / S));
    let hi = vec2i(floor((max(a, b) + rr + 0.4 * S) / S));
    for (var j = lo.y; j <= hi.y; j++) {
      for (var i = lo.x; i <= hi.x; i++) {
        if (debrisRestDist((vec2f(f32(i), f32(j)) + 0.5) * S, lv, dr0) > rr + 0.566 * S) { continue; }
        let sc = debrisCell(vec2i(i, j), lv, dr0);
        if (sc.sz <= 0.0) { continue; }
        let e = debrisEval(sc, xz, false);
        if (e.d < best.d) { best = DebHit(e.d, e, sc.sz); best.e = debrisEval(sc, xz, true); }
      }
    }
  }
  return best;
}
fn shadeSandUnder(p: vec3f, eta: f32) -> vec3f {
  // the wave ripples tilt the surface; shell hash and darker organic bits collect in their troughs
  let rp = bedRipple(p.xz);
  var n = normalize(sandNormal(p.xz) + vec3f(-rp.y, 0.0, -rp.z));
  let foot = length(p - R.camPos.xyz) * 2.0 * R.camRight.w / R.misc.y;
  // near range only: grain relief from the damp scan layer (its normal, not its brightness, so the bed keeps its
  // calibrated colour). It fades in over the first centimetres of depth because the swash film in air
  // (shadeSandAir) is smooth, so the two meet without a step at a sheet's edge.
  let footA = foot * sqrt(clamp(1.0 / max(abs(dot(n, gUwDir)), 1e-3), 1.0, 8.0));
  let kD = (1.0 - smoothstep(0.003, 0.008, footA)) * smoothstep(0.02, 0.1, eta - p.y);
  if (kD > 0.0) {
    let d = sandDet(p.xz, 1, footA);
    n = normalize(n + vec3f(d.n.x, 0.0, -d.n.y) * 0.5 * kD);
  }
  let am = algaeSand(p.xz, p.y);
  var sa = sandAlbedo(p.xz) * vec3f(0.62, 0.6, 0.57);
  sa *= 1.0 - 0.16 * rp.w * (0.5 + 0.5 * vnoise2(p.xz * 9.0));
  // dark fines (bedRipple, SEAFLOOR_REFERENCE.md P1): rusty diatom film and grey-black heavy-mineral streaks
  // lying in the troughs, never on the crests; thin and patchy on the open flat
  let sed = bedSed(p.xz);
  if (sed > 0.002) {
    let tr = smoothstep(0.35, 0.95, rp.w);
    let dark = mix(vec3f(0.17, 0.13, 0.08), vec3f(0.075, 0.075, 0.07), smoothstep(0.4, 0.6, vnoise2(p.xz * 1.7 + 4.0)));
    let streak = 0.6 + 0.4 * vnoise2(p.xz * vec2f(12.0, 40.0));
    sa = mix(sa, dark, clamp(sed * (0.15 + 0.85 * tr) * streak * 0.9, 0.0, 0.85));
  }
  // the dark heavy-mineral band just seaward of the surf (Inman 1953)
  sa *= 1.0 - 0.12 * smoothstep(1.0, 1.5, eta - p.y) * (0.6 + 0.4 * vnoise2(p.xz * vec2f(0.8, 3.0)));
  let alb = mix(sa, vec3f(0.04, 0.075, 0.03), am * 0.85);
  let ao = sandAO(p);
  var c = lightUnder(p, n, alb, eta, ao) + bioGlow(am, RT(p.xz).z);
  // shells (shellCell), in the troughs: met along the ray in the water (gUwDir) when near
  if (p.y < R.misc3.z + 0.55 && foot < 0.05) {
    let ns = sandNormal(p.xz);
    if (foot < 0.005) { c *= mix(1.0, shellShadow(p.xz, 0.0, -gRs, foot) * shellAO(p.xz, foot), 0.8); }
    let ps = p - gUwDir * shellRay(p, gUwDir, ns, foot);
    let sk = shellPick(ps.xz, foot, true);
    if (sk.e.h > 0.0) {
      let sw = smoothstep(1.5, 3.0, sk.s.sz / foot);
      let nS = shellNormal(sk.s, ps.xz, ns, foot);
      let dust = smoothstep(0.003, 0.0, sk.e.h) * (0.4 + 0.6 * mix(0.5, vnoise2(ps.xz * 700.0), fadeK(700.0)));
      let a2 = mix(sk.e.alb * 0.85, alb, max(max(sk.e.sand, dust * 0.8), am * 0.6));
      var cs = lightUnder(ps, nS, a2, eta, ao) * mix(1.0, shellShadow(ps.xz, sk.e.h + 0.0006, -gRs, foot), 0.8);
      cs += a2 * gSun * exp(-gKd * max(eta - ps.y, 0.0)) * translucency(nS, gUwDir, -gRs, 0.0004, 0.0006) * sk.e.thin * 0.3;
      c = mix(c, cs, sw);
    }
  }
  // sea floor debris: the heavy settings' windrows in the troughs first, then the pieces lying on top
  if (R.debris.x > 0.0 && p.y < R.misc3.z - 0.05 && foot < 0.08) {
    // heavy: windrows of tangled strands fill the troughs (past 2.5), matting them over at 4
    let matA = smoothstep(2.4, 4.0, R.debris.x) * smoothstep(0.4, 0.95, rp.w) * (1.0 - smoothstep(R.misc3.z - 0.3, R.misc3.z - 0.08, p.y));
    if (matA > 0.0) {
      let rr = textureSampleLevel(ripTex, linSamp, uvOf(p.xz), 0.0);
      let n1 = normalize(rr.yz + vec2f(1e-6, 0.0));
      let along = dot(p.xz, n1); let acr = dot(p.xz, vec2f(-n1.y, n1.x));
      // long strands lying along the trough, a centimetre or so across, wandering and crossing (the edges of
      // worley cells stretched eight to one along the trough)
      let wob = 0.6 * (vnoise2(vec2f(acr * 3.0, along * 9.0)) - 0.5);
      let e1 = worleyEdge(vec2f(acr * 5.0 + wob, along * 40.0));
      let e2 = worleyEdge(vec2f(acr * 7.0 - wob + along * 6.0, along * 28.0 + 3.7));
      let st1 = 1.0 - smoothstep(0.0, 0.14, e1);
      let st2 = 1.0 - smoothstep(0.0, 0.12, e2);
      let fib = max(st1, st2 * 0.85);
      let fibF = mix(0.4, fib, fadeK(60.0));
      let cov = clamp(matA * (0.5 + 0.5 * smoothstep(0.3, 0.7, vnoise2(p.xz * 2.5))) * fibF * 1.15, 0.0, 0.85);
      let mcol = mix(vec3f(0.08, 0.062, 0.03), vec3f(0.095, 0.105, 0.042), vnoise2(p.xz * 7.0)) * (0.75 + 0.5 * mix(0.5, vnoise2(vec2f(acr * 40.0, along * 300.0)), fadeK(300.0)));
      let nM = normalize(sandNormal(p.xz) + vec3f(-n1.y, 0.0, n1.x) * (fibF - 0.5) * 0.8);
      c = mix(c, lightUnder(p + vec3f(0.0, 0.01, 0.0), nM, mcol, eta, ao * 0.8), cov);
    }
    let db = debrisPick(p.xz, foot);
    if (db.d < 0.02) {
      let edge = max(foot * 0.7, 0.0006);
      let cov = (1.0 - smoothstep(-edge, edge, db.d)) * smoothstep(1.5, 4.0, db.sz / foot);
      // the sand just outside a piece lies in its contact shadow
      c *= 1.0 - 0.3 * (1.0 - smoothstep(0.0, 0.012, db.d)) * (1.0 - cov);
      if (cov > 0.0) {
        let ns = sandNormal(p.xz);
        let nP = normalize(ns + vec3f(db.e.tilt.x, 0.0, db.e.tilt.y));
        var cp = lightUnder(p + vec3f(0.0, db.e.h, 0.0), nP, db.e.alb, eta, ao);
        // thin blades and ribbons pass a little light; wet tissue has a soft sheen
        cp += db.e.alb * gSun * exp(-gKd * max(eta - p.y, 0.0)) * translucency(nP, gUwDir, -gRs, 0.0005, 0.0008) * db.e.thin * 0.25;
        cp += gSun * exp(-gKd * max(eta - p.y, 0.0) / max(-gRs.y, 0.1)) * gSunTrans * kelpShade(p) * ggx(nP, -gUwDir, -gRs, 0.3, 0.02) * 0.4;
        c = mix(c, cp, cov);
      }
    }
  }
  return c;
}
fn sectionColor(p: vec3f, n: vec3f) -> vec3f {
  let base = sandAlbedo(vec2f(p.x + p.z, p.y));
  // bedding: thin horizontal laminae, a few darker heavy-mineral bands, gently warped
  let yy = p.y + (fbm2(vec2f((p.x + p.z) * 0.25, 1.0), 3) - 0.5) * 0.25;
  let strata = fbm2(vec2f((p.x + p.z) * 0.6, yy * 14.0), 3);
  let lamPh = yy * 95.0 + fbm2(vec2f((p.x + p.z) * 2.0, yy * 30.0), 2) * 4.0;
  let lam = 0.5 + 0.5 * sin(lamPh);
  let darkBand = smoothstep(0.6, 0.85, fbm2(vec2f((p.x + p.z) * 0.15, yy * 6.0), 2));
  var alb = base * (0.8 + 0.3 * strata) * (0.92 + 0.12 * lam) * (1.0 - 0.35 * darkBand);
  alb *= mix(0.75, 1.0, smoothstep(YB, YB + 1.2, p.y));
  alb = mix(alb * vec3f(0.74, 0.72, 0.7), alb, smoothstep(-0.03, 0.1, p.y - R.misc3.z));   // saturated sand below the water table
  let L = R.sunDir.xyz;
  // cut faces get a soft fill (as if lit from the viewer's side), so strata read from any angle
  // the laminae stand about a millimetre proud: the slope of that bedding, from the phase already computed, tilts
  // the normal up and down (a floor face, whose normal is vertical, is unchanged)
  let nb = normalize(n - vec3f(0.0, 1.0, 0.0) * 0.12 * cos(lamPh) * fadeK(30.0));
  return alb * (gSun * (max(dot(nb, L), 0.0) * 0.9 + 0.38) + skyAmb(nb) * 0.8);
}

fn waterLightAt(p: vec3f, depth: f32, rd: vec3f, sH: f32) -> vec3f {
  let rs = gRs;
  let Ts = exp(-gKd * depth / max(-rs.y, 0.1)) * gSunTrans;
  let toBottom = max(p.y - sH, 0.0);
  let q = p.xz + rs.xz * (toBottom / max(-rs.y, 0.1));
  // the caustic pattern projected back along the refracted sun ray: bright where the surface focuses
  // sunlight into a beam, darker between them (god rays)
  let ca = CA(q);
  let Eb = mix(1.0, ca * ca * 0.8 + 0.2, clamp(depth / max(depth + toBottom, 0.01), 0.0, 1.0) * 0.9 + 0.1);
  // scattering angle between the sunlight (travelling along rs) and the light reaching the eye (-rd):
  // a diver sees the forward-scattering glow looking up toward the sun. (Seen from above, the view
  // into the water keeps its original calibration.)
  let mu = select(dot(rd, rs), -dot(rd, rs), gEyeUnder);
  let g = 0.7;
  var ph = (1.0 - g * g) / (4.0 * PI * pow(1.0 + g * g - 2.0 * g * mu, 1.5));
  if (gEyeUnder) {
    // seawater scatters mostly through small angles (Petzold): a bright, tight glow round the sun's
    // direction plus a broad one (two Henyey-Greenstein lobes, g 0.92 and 0.6)
    ph = 0.75 * (1.0 - 0.8464) / (4.0 * PI * pow(1.8464 - 1.84 * mu, 1.5)) + 0.25 * (1.0 - 0.36) / (4.0 * PI * pow(1.36 - 1.2 * mu, 1.5));
  }
  // + a diffuse term for multiply-scattered sun and skylight (the underwater light field is broad,
  // which is what makes a side view through clear water glow turquoise rather than go black)
  // shafts break up under the kelp: the single-scattered beam is fully shaded, the broad
  // multiple-scattered glow only partly
  let ks = kelpShade(p);
  // (in the diver's view the strongly forward-scattered light, left out of the haze, still builds the
  // broad diffuse glow of the water: a larger multiple-scattering share)
  let ms = select(0.14, 0.36, gEyeUnder);
  let so = gSunOcc;   // (rocks and props toward the sun, sunOcc)
  return gSun * Ts * Eb * (ph * ks * so + ms * (0.5 + 0.5 * ks * so)) + gAmbUp * exp(-gKd * depth) * select(0.34, 0.6, gEyeUnder);
}

// The view into the water is deferred: a surface that sees into it records where the refracted ray
// starts, its direction and how much of the result to add (after reflection, turbidity and foam), and
// main() marches it once at the end. The D3D shader compiler inlines every call site, and the water
// march pulls in all the underwater shading, so calling it from four places made compiles take minutes.
var<private> gUwW: vec3f = vec3f(0.0);
var<private> gUwRo: vec3f;
var<private> gUwRd: vec3f;
// What a diver sees mirrored in the underside of the surface: a cheap estimate, not a second march (the full
// march and its bed shading would cost several ms over the upper half of a level view). At most 8 steps down the
// reflected ray: the sand height, the rocks' distance fields and the kelp medium. The bed takes lightUnder's terms
// with a mean albedo and no shadow march or AO, a rock is a dark lit silhouette. Past the water's reach this
// comes back to Linf, the flat glow it replaces.
fn uwMirror(pe: vec3f, rd: vec3f, n: vec3f, eta: f32, Linf: vec3f) -> vec3f {
  var rr = reflect(rd, n);
  // (a ripple tilted past a grazing ray must not send it back up through the film)
  rr.y = -max(abs(rr.y), 0.02);
  rr = normalize(rr);
  let dn = -rr.y;
  let rm = rayMask(pe, rr, 12.0, 0.0) & ((1u << MAXR) - 1u);
  let kelpOn = R.misc7.y > 0.0;
  var t = 0.0;
  var tauK = 0.0;
  var tK = 0.0;
  var agK = 0.0; var stK = 0.0;
  var hitRock = false;
  for (var k = 0; k < 8; k++) {
    let q = pe + rr * t;
    let gap = q.y - Sd(q.xz);
    if (gap < 0.02) { break; }
    var dr = 1e3;
    var m = rm;
    loop {
      if (m == 0u) { break; }
      let i = firstTrailingBit(m);
      m &= m - 1u;
      dr = min(dr, rockDistI(q, i));
    }
    if (dr < 0.03) { hitRock = true; break; }
    // (0.15: the steepest bed slope this step allows for, so it does not pass through the sand)
    let st = min(min(gap / (dn + 0.15), dr * 0.85), 1.5);
    if (kelpOn) {
      let kc = kelpCloud(q + rr * st * gJit);
      if (kc.sig > 0.0) {
        if (tauK == 0.0) { tK = t + st * gJit; agK = kc.ag; stK = kc.st; }
        tauK += kc.sig * R.dbgA.z * st;
      }
    }
    t += st;
  }
  // whatever gap the steps left: run on to the bed as if it were flat from here
  if (!hitRock) {
    let qe = pe + rr * t;
    t += max(qe.y - Sd(qe.xz), 0.0) / dn;
  }
  let qb = pe + rr * t;
  let depth = max(eta - qb.y, 0.0);
  let Ts = exp(-gKd * depth / max(-gRs.y, 0.1)) * gSunTrans;
  let ks = kelpShade(qb);
  // the caustic network, faded to its mean with distance: a lookup at this range through a rippled mirror only sparkles
  let ca = min(CA(qb.xz), 2.5);
  let dap = mix(ca * ca * 1.1 + 0.05, 1.15, smoothstep(2.0, 8.0, t));
  // (the sand's mean albedo as shadeSandUnder dims it; a rock's algae-dark base)
  let alb = select(vec3f(0.29, 0.246, 0.186), vec3f(0.08, 0.1, 0.06), hitRock);
  let glow = R.scatter.xyz / gSigT * gSun * Ts * 0.14 * PI * 0.6 * (0.35 + 0.65 * ks);
  let bed = alb * (gSun * Ts * dap * ks * max(-gRs.y, 0.0) + gAmbUp * exp(-gKd * depth) * 0.6 + glow);
  var L = mix(Linf, bed, exp(-gSigT * t));
  if (tauK > 0.01) {
    let Lk = kelpCloudLight(pe + rr * tK, rr, agK, stK, eta);
    L = mix(mix(Linf, Lk, exp(-gSigT * tK)), L, vec3f(exp(-tauK)));
  }
  return L;
}
// The sand above the water on a diver's exit ray (the rim of Snell's window on the shore side): a short height-field
// march of Sd with a mean albedo. w is 1 on a hit. Rocks and props above the water are not in it.
fn uwBeach(pe: vec3f, to: vec3f) -> vec4f {
  let tEnd = min((YT - pe.y) / max(to.y, 0.005), (LZ - pe.z) / to.z);
  let dt = tEnd / 10.0;
  var t = dt;
  var g0 = pe.y - Sd(pe.xz);
  for (var k = 0; k < 10; k++) {
    let q = pe + to * t;
    let g = q.y - Sd(q.xz);
    if (g < 0.0) {
      let qh = pe + to * (t + dt * g / max(g0 - g, 1e-4));
      let ns = sandNormal(qh.xz);
      // (damp and darker just above the water, dry on the upper beach)
      let alb = vec3f(0.47, 0.415, 0.33) * mix(0.6, 1.0, smoothstep(0.0, 0.5, qh.y - R.misc3.z));
      return vec4f(alb * (gSun * max(dot(ns, R.sunDir.xyz), 0.0) + skyAmb(ns)), 1.0);
    }
    g0 = g;
    t += dt;
  }
  return vec4f(0.0);
}
// March inside the water body; returns radiance arriving back along -rd.
fn underwater(ro: vec3f, rd: vec3f) -> vec3f {
  gSunOcc = 1.0;
  // where along the ray the next sun-occlusion probe is due, and this pixel's place within the probe interval
  var occNext = 0.0;
  let occJ = fract(gJit * 5.0);
  gMask = rayMask(ro, rd, 25.0, 0.0);
  gRopeMask = ropeRayMask(ro, rd, 25.0);
  gKRd = rd;
  gUwDir = rd;
  var t = 0.0;
  var T = vec3f(1.0);
  var Lacc = vec3f(0.0);
  let horiz = length(rd.xz);
  let sigS = R.scatter.xyz;
  // in-scattered light at the last step: what an endless stretch of the same water sends back
  var Linf = sigS / gSigT * gAmbUp * 0.34;
  let nI = i32(R.lim.y);
  // the pixel's footprint here counts the way from the eye to where this ray entered the water
  let tEye = length(ro - R.camPos.xyz);
  for (var i = 0; i < nI; i++) {
    let p = ro + rd * t;
    gUwT = t;
    gFoot = (tEye + t) * gPix;
    let outside = p.x < 0.0 || p.x > WX || p.z < 0.0 || p.z > LZ;
    // a diver sees no walls: past the diorama's sides the bed carries on (mirrored sideways, as the seated
    // view extends the beach; seaward at the deep end's depth) until it fades into the water
    let noWalls = gEyeUnder || R.misc3.w > 0.5;
    if (outside && noWalls && (p.z > LZ || (p.z < 0.0 && !gEyeUnder) || t > 30.0)) { return Lacc + T * Linf; }
    if (outside && !noWalls) {
      var nO = vec3f(0.0, 0.0, -1.0);
      if (p.x < 0.0) { nO = vec3f(-1.0, 0.0, 0.0); }
      else if (p.x > WX) { nO = vec3f(1.0, 0.0, 0.0); }
      else if (p.z > LZ) { nO = vec3f(0.0, 0.0, 1.0); }
      let to = refract(rd, -nO, IOR);
      if (dot(to, to) < 1e-4) { return Lacc + T * gAmbUp * 0.02; }
      return Lacc + T * background(to);
    }
    // (once the water has taken nearly all of it, the rest is the endless water's glow)
    if (max(T.x, max(T.y, T.z)) < 0.02) { return Lacc + T * Linf; }
    if (p.y < YB) { return Lacc + T * sectionColor(p, vec3f(0.0, -1.0, 0.0)); }
    let sH = Sd(p.xz);
    let rt = RT(p.xz);
    let rk = rockDist(p);
    if (p.y < sH) {
      var a = max(t - 0.05, 0.0); var bq = t;
      for (var k = 0; k < 7; k++) {
        let m = 0.5 * (a + bq);
        let pm = ro + rd * m;
        if (pm.y < Sd(pm.xz)) { bq = m; } else { a = m; }
      }
      let ph = ro + rd * bq;
      return Lacc + T * shadeSandUnder(ph, RT(ph.xz).x);
    }
    if (rk.x < 0.002) { return Lacc + T * shadeRock(p, rd, rk.y, rt.x + 1.0); }
    let kp = ropeDist(p);
    if (kp.x < 0.002) { return Lacc + T * shadeRope(p, rd, u32(kp.y), rt.x + 1.0); }
    // the kelp forest: blade by blade while a blade is a few pixels wide, as a medium (kelpCloud) beyond
    var kf: f32;
    var kc = KFC(0.0, 0.0, 0.0);
    let far = kelpFar(tEye + t);
    if (far) {
      kc = kelpCloud(p);
      kf = kelpCloudStep(p);
      if (kc.sig > 0.0) { kf = min(kf, R.dbgB.x); }
    } else {
      kf = kelpForestD(p).x;
      // a hit within half a pixel's footprint counts (the air march does the same): far canopy no longer
      // costs hundreds of sub-millimetre steps for detail no pixel can show
      if (kf < 0.0015 + 0.0004 * t) { return Lacc + T * shadeKelpForest(p, rd, max(rt.x, p.y + 1e-4)); }
    }
    if (p.y > rt.x) {
      let n = waterN(p.xz, rt.x - sH, 0.01);
      let to = refract(rd, -n, IOR);
      let tir = dot(to, to) < 1e-4;
      // seen from below, a blade floating just above the film still blocks the window: carry on to it
      // (these few mm are not worth bending the ray for)
      if (!tir && rd.y > 0.0 && !far && kf < 0.02 && p.y < rt.x + 0.015) { t += max(kf * 0.95, 0.002); continue; }
      // outside Snell's window the surface is a mirror (one call site, so the window's rim, where the reflectance
      // climbs to 1, shows the same reflection and no seam). A view from above keeps the lit water.
      let Fu = select(fresnel(dot(to, n)), 1.0, tir);
      var Lr = Linf;
      if (gEyeUnder && Fu > 0.04) { Lr = uwMirror(p, rd, n, rt.x, Linf); }
      if (tir) { return Lacc + T * Lr; }
      // (the sun itself shows in Snell's window)
      var Lair = skyR(to) + sunDisk(to) * gSunVis * gSunVis;
      // the beach can only stand low on the shore side of the sky: only those few rim pixels pay for the march
      if (gEyeUnder && to.y < 0.35 && to.z > 0.05) {
        let bh = uwBeach(p, to);
        if (bh.w > 0.5) { Lair = bh.xyz; }
      }
      return Lacc + T * (Lair * (1.0 - Fu) + Lr * Fu);
    }
    let gapS = p.y - sH;
    let gapE = rt.x - p.y;
    var st = min(gapS / max(0.9 * horiz - rd.y, 0.02), gapE / max(0.9 * horiz + rd.y, 0.02));
    // (the kelp distance is already a 0.9 bound of the true one: stepping 0.95 of it is safe)
    st = min(st, min(min(rk.x, kp.x) * 0.8, select(kf * 0.95, kf, far)));
    // past the walls there is only bed and water: long steps
    // (open water inside the box: 0.45 m steps; the first step is jittered per pixel, so TAA keeps the
    // light shafts smooth)
    st = select(clamp(st, 0.004, 0.45), clamp(st, 0.04, 1.5), outside);
    if (i == 0) { st = max(st * gJit, 0.004); }
    // inside the far medium, read its density at the middle of this step and not at its start: a 12 cm step
    // through the 10 cm canopy layer otherwise lands on it or misses it by where the step happened to begin
    if (kc.sig > 0.0) { kc = kelpCloud(p + rd * 0.5 * st); }
    // Occlusion is refreshed by distance (three open-water steps), not by step count, so tiny steps near kelp
    // and rocks don't spend probes. The probe lands anywhere in the interval it stands for, so a thin shadow is
    // hit in proportion to its depth for the TAA to average; rk.x keeps it out of a rock this ray is about to hit,
    // and a probe that would land under the bed, past the end of this ray, stays at p.
    if (t >= occNext) {
      let occS = max(1.3, 3.0 * st);
      let occP = p + rd * min(occS * occJ, max(rk.x, 0.0));
      gSunOcc = sunOcc(select(p, occP, occP.y > Sd(occP.xz)));
      occNext = t + occS;
    }
    let WL = waterLightAt(p, rt.x - p.y, rd, sH);
    Linf = sigS / gSigT * WL;
    var segT = exp(-gSigT * st);
    var Lin = Linf;
    if (kc.sig > 0.0) {
      // + the kelp medium's extinction over this step and the light its blades send back
      let sigK = kc.sig * R.dbgA.z;
      let sigT = gSigT + vec3f(sigK);
      segT = exp(-sigT * st);
      Lin = (sigS * WL + sigK * kelpCloudLight(p, rd, kc.ag, kc.st, rt.x)) / sigT;
    }
    Lacc += T * (1.0 - segT) * Lin;
    // bioluminescent plankton lit up by turbulence near the surface
    Lacc += T * GLOW * (R.misc3.x * R.misc3.y * smoothstep(0.7, 1.6, rt.z) * smoothstep(0.3, 0.0, rt.x - p.y) * 0.5 * st);
    T *= segT;
    t += st;
  }
  return Lacc + T * Linf;
}

// Suspended particles ("marine snow": aggregates and plankton, 0.3-3 mm, about one per litre) within
// 3 m of a diver's eye. World-fixed 10 cm cells (a litre each) drift with the water; each holds a speck
// or not. A speck is a pixel-sized point lit mostly by forward scattering, so they glint when the sun is
// behind them and are faint otherwise.
fn marineSnow(ro: vec3f, rd: vec3f, tmax: f32) -> vec3f {
  let tt = R.camPos.w;
  let drift = vec3f(0.1 * sin(tt * 0.43), -0.004 * tt, 0.14 * sin(tt * 0.43 + 0.7) + 0.02 * tt);
  let o = (ro - drift) / 0.14;
  var cell = vec3i(floor(o));
  let stp = vec3i(sign(rd));
  let ird = 1.0 / max(abs(rd), vec3f(1e-6));
  var tm = (select(o - floor(o), floor(o) + 1.0 - o, rd > vec3f(0.0))) * ird * 0.14;
  let td = ird * 0.14;
  let pix = 2.0 * R.camRight.w / R.misc.y;   // pixel angle (rad)
  let mu = -dot(rd, gRs);
  // forward-scattering speck: HG g 0.95, plus a diffuse share
  let phs = (1.0 - 0.9025) / (4.0 * PI * pow(1.9025 - 1.9 * mu, 1.5)) + 0.05;
  var acc = vec3f(0.0);
  var t = 0.0;
  let nK = i32(R.lim2.x);
  for (var k = 0; k < nK; k++) {
    if (t > tmax) { break; }
    let h = hash3i(cell);
    if (h < 0.8) {
      let c = (vec3f(cell) + vec3f(hash3i(cell + vec3i(17, 3, 9)), hash3i(cell + vec3i(5, 29, 1)), hash3i(cell + vec3i(11, 7, 23)))) * 0.14 + drift;
      let tc = dot(c - ro, rd);
      if (tc > 0.3 && tc < tmax) {
        let dist = length(ro + rd * tc - c);
        let pr = tc * pix * 0.6;                     // a pixel's footprint there
        let ds = 0.00015 * pow(10.0, pow(hash3i(cell + vec3i(2, 41, 13)), 2.5));   // radius, power law
        let rad = max(ds, pr);
        let cov = (1.0 - smoothstep(rad * 0.5, rad * 1.5, dist)) * min(ds * ds / (pr * pr), 1.0);
        if (cov > 0.0) {
          let p = ro + rd * tc;
          let depth = max(RT(p.xz).x - p.y, 0.0);
          let ksn = kelpShade(p);
          let light = gSun * exp(-gKd * depth / max(-gRs.y, 0.1)) * gSunTrans * phs * 9.0 * ksn * gSunOcc + gAmbUp * exp(-gKd * depth) * 0.6 * (0.5 + 0.5 * ksn.g);
          acc += light * cov * exp(-gSigT * tc) * 0.5;
        }
      }
    }
    // next cell (Amanatides-Woo)
    if (tm.x < tm.y && tm.x < tm.z) { t = tm.x; tm.x += td.x; cell.x += stp.x; }
    else if (tm.y < tm.z) { t = tm.y; tm.y += td.y; cell.y += stp.y; }
    else { t = tm.z; tm.z += td.z; cell.z += stp.z; }
  }
  return acc;
}

fn marchRocks(ro: vec3f, rd: vec3f, tmax: f32) -> vec2f {
  gMask = rayMask(ro, rd, tmax, 0.0);
  if (gMask == 0u) { return vec2f(-1.0, -1.0); }
  var t = 0.0;
  let nI = i32(R.lim.w);
  for (var i = 0; i < nI; i++) {
    let r = rockDist(ro + rd * t);
    if (r.x < 0.003) { return vec2f(t, r.y); }
    t += r.x * 0.85;
    if (t > tmax) { break; }
  }
  return vec2f(-1.0, -1.0);
}

// ghost ring under the cursor: shows what a tap/drag will act on (kind 1 water, 2 sand)
fn hoverRing(p: vec3f, kind: f32) -> f32 {
  if (abs(R.misc4.z - kind) > 0.5) { return 0.0; }
  let d = length(p.xz - R.misc4.xy);
  return smoothstep(0.03, 0.0, abs(d - R.misc4.w)) + 0.12 * smoothstep(R.misc4.w, R.misc4.w * 0.9, d);
}
// the water surface (glassy: the inside wall of a barrel) - one inlined copy of shadeWaterN for both
fn shadeWater(p: vec3f, rd: vec3f, t: f32, glassy: bool) -> vec3f {
  // at grazing angles a pixel stretches along the view: widen the footprint so ripples don't alias
  let foot = t * R.camRight.w * 2.0 / R.misc.y / max(sqrt(abs(rd.y)), 0.3);
  var n: vec3f;
  if (glassy) {
    // a little of the wind ripple, laid into the wall's tangent plane so the wall still reads as glassy.
    // The pattern is indexed by x and z, so on a near vertical wall it runs up the face as faint lines.
    let nW = fieldNormal(p);
    let ripG = ripplesGrad(p.xz, R.camPos.w, R.misc.z, R.misc2.x, foot, 1.0) * 0.6;
    let dnW = vec3f(-ripG.x, 0.0, -ripG.y);
    n = normalize(nW + dnW - nW * dot(dnW, nW));
  } else {
    let rt = RT(p.xz);
    let depth = max(rt.x - Sd(p.xz), 0.0);
    n = waterN(p.xz, depth, foot);
  }
  let col = shadeWaterN(p, rd, n, glassy);
  if (glassy) { return col; }
  let hr = clamp(hoverRing(p, 1.0) * 0.5, 0.0, 0.6);
  gUwW *= mix(1.0, 0.6, hr);
  return mix(col, col * 0.6 + gAmbUp * 0.35 + vec3f(0.15), hr);
}
// glassy: the inside wall of a barrel — clean, no whitewater
fn shadeWaterN(p: vec3f, rd: vec3f, n: vec3f, glassy: bool) -> vec3f {
  let rt = RT(p.xz);
  let sH = Sd(p.xz);
  let depth = max(rt.x - sH, 0.0);
  let v = -rd;
  let F = fresnel(dot(n, v));
  var rr = reflect(rd, n);
  let rrBelow = max(-rr.y, 0.0);
  rr.y = abs(rr.y);
  var refl = skyRough(rr, 0.11);
  let rh = marchRocks(p + n * 0.01, rr, 6.0);
  if (rh.x > 0.0) { refl = shadeRockSimple(p + rr * rh.x, rh.y); }
  // The slope comes from the simulation surface alone (gSimG, set by waterN for this point), not the
  // rippled normal: wind chop must not pop white flecks or backlit turquoise on unbroken water, and
  // must not dim flat water here. The barrel wall has no waterN call, so it keeps the slope of its own
  // field normal.
  let slope = select(length(gSimG), length(n.xz) / max(n.y, 0.05), glassy);
  // A steep face's reflection ray that points below the horizon lands on the water in front of it, and
  // that water shows the mirrored sky only by its own Fresnel, its body colour otherwise. At the horizon
  // the Fresnel is 1, so this joins the plain sky reflection without a seam. Flat water is left exactly
  // as it was by the slope gate.
  if (rrBelow > 0.0) {
    let frontBody = R.scatter.xyz / gSigT * (gAmbUp * 0.34 + gSun * max(R.sunDir.y, 0.0) * 0.26);
    refl = mix(refl, mix(frontBody, refl, fresnel(rrBelow)), smoothstep(0.2, 0.6, slope));
  }
  let L = R.sunDir.xyz;
  // roughness ~0.11: the spread of wind-roughened water; a mirror-sharp lobe traces the contours of
  // the smooth ripple field, and where wave trains cross those contours read as stars/snowflakes
  let gRs0 = gRs; gRs = -L; let ks = kelpShade(p); gRs = gRs0;   // the floating canopy shades the surface
  // rocks and props shadow the surface too: one terrain shadow per pixel, taken only when the sun
  // ray from just above the surface passes near a rock or prop (the same sphere test softShadow
  // starts with, so open water keeps its early-out and pays no march)
  let pS = p + vec3f(0.0, 0.01, 0.0);
  let nearW = rayMask(pS, L, 14.0, 0.3) != 0u;
  var shW = 1.0;
  if (nearW) { shW = softShadow(pS, L); }
  var spec = gSun * ggx(n, v, L, 0.11, 0.02) * ks * shW;
  // sun glitter: tiny facets (~1.5 cm, re-rolled ~14x/s) that flash when they mirror the sun. Each is a
  // small soft dot at a random spot in its cell, a little longer across the wind, never a whole square
  if (!glassy) {
    let cell = floor(p.xz * 65.0);
    let tick = floor(R.camPos.w * 14.0 + hash2i(vec2i(cell)) * 7.0);
    let h1 = hash3i(vec3i(i32(cell.x), i32(cell.y), i32(tick)));
    let h2 = hash3i(vec3i(i32(cell.x) + 911, i32(cell.y), i32(tick)));
    let h3 = hash3i(vec3i(i32(cell.x), i32(cell.y) + 577, i32(tick)));
    let nm = normalize(n + vec3f(h1 - 0.5, 0.0, h2 - 0.5) * 0.5);
    let fpos = fract(p.xz * 65.0) - (0.25 + 0.5 * vec2f(h2, h1));
    let wd = vec2f(cos(R.misc2.x), sin(R.misc2.x));
    let dot2 = vec2f(dot(fpos, wd), dot(fpos, vec2f(-wd.y, wd.x)) * 0.6);
    let shape = 1.0 - smoothstep(0.08, 0.22, length(dot2));
    let gl = pow(max(dot(reflect(rd, nm), L), 0.0), 2500.0) * step(0.55, h3) * shape;
    // facets smaller than a pixel alias into a dotted grid: fade them out with distance
    let gfoot = length(p - R.camPos.xyz) * R.camRight.w * 2.0 / R.misc.y / max(sqrt(abs(rd.y)), 0.3);
    let gfF = 1.0 - smoothstep(0.008, 0.02, gfoot);
    spec += gSun * ks * shW * gl * 40.0 * smoothstep(-0.005, 0.03, L.y) * gfF;
    spec += seaGlitter(rd, p.xz) * ks * shW * (1.0 - gfF * 0.7);
  }
  let td = refract(rd, n, 1.0 / IOR);
  gUwRo = p + td * 0.002; gUwRd = td;
  var under = vec3f(0.0);   // added later by main() (deferred), weighted by gUwW
  // surf-zone turbidity: churned water carries sand and bubbles, so broken and breaking water reads
  // milky green-grey instead of clear blue
  let turb = smoothstep(0.15, 1.0, rt.z) * 0.6;
  let tcol = vec3f(0.3, 0.37, 0.31) * (gSun * max(L.y, 0.0) * 0.32 + skyAmb(vec3f(0.0, 1.0, 0.0)) * 0.55);
  under = mix(under, tcol, turb);
  gUwW = vec3f((1.0 - F) * (1.0 - turb));
  var col = F * refl + (1.0 - F) * under + spec;
  // steep bore faces become aerated whitewater (slope: see above)
  // sunlight transmitted through thin, steep crests (the glassy turquoise lip when backlit)
  let back = pow(max(dot(rd, L), 0.0), 2.5) + 0.05 * max(dot(-n, L), 0.0);
  let thin = smoothstep(0.2, 0.9, slope) * smoothstep(0.05, 0.3, depth);
  col += vec3f(0.16, 0.55, 0.42) * gSun * back * thin * shW * 0.35 * (1.0 - F);
  var white = smoothstep(0.45, 1.3, slope) * smoothstep(0.02, 0.08, depth) * R.absorb.w * select(1.0, 0.0, glassy);
  if (white > 0.0) {
    // streaks that pour down the face, broken up so the water shows through
    let tdir = normalize(vec2f(-n.z, n.x) + vec2f(1e-4, 0.0));
    let along = dot(p.xz, tdir);
    let sq = vec2f(along * 7.0, p.y * 4.0 - R.camPos.w * 1.6);
    let streak = fbm2(sq + vec2f(0.0, fbm2(vec2f(along * 2.0, R.camPos.w * 0.3), 2) * 2.0), 4);
    let blot = fbm2(p.xz * 5.0 + vec2f(R.camPos.w * 0.4, 0.0), 3);
    white *= smoothstep(0.32, 0.62, streak * 0.7 + blot * 0.5 + white * 0.15) * 0.95;
  }
  let cov = max(foamCover(p.xz, rt.z) * select(1.0, 0.25, glassy), white);
  if (cov > 0.001) {
    // the surface shadow above already covers rocks and props; with none near, foam still takes
    // the sand's own shadow as before
    var sh = shW;
    if (!nearW) { sh = softShadow(pS, L); }
    // bubble clusters self-shadow: deep creases go blue-grey, crests stay bright
    let gq = p.xz * 14.0 + vec2f(p.y * 20.0, R.camPos.w * 0.5);
    let gr0 = fbm2(gq, 3);
    let gr = gr0 * 0.65 + fbm2(p.xz * 45.0 + vec2f(R.camPos.w, p.y * 50.0), 2) * 0.35;
    let grain = 0.72 + 0.5 * gr;
    // the coarse grain as a height field about 1 cm in relief: the clusters face toward and away from the
    // sun. The difference step is never finer than a pixel, and the relief is gone by the time the 7 cm
    // clusters shrink to a pixel or two. nF stays unnormalized so the tilt averages to zero over the grain
    // and foam keeps the mean brightness the smooth normal gave it.
    var nF = n;
    let fW = gFoot / max(sqrt(abs(rd.y)), 0.3);
    let relief = select(1.0 - smoothstep(0.02, 0.05, fW), 0.0, glassy);
    if (relief > 0.0) {
      let eF = max(fW, 0.004);
      let dg = vec2f(fbm2(gq + vec2f(14.0 * eF, 0.0), 3), fbm2(gq + vec2f(0.0, 14.0 * eF), 3)) - gr0;
      nF += vec3f(-dg.x, 0.0, -dg.y) * (0.03 / eF) * relief;
    }
    // foam is a dense scatterer: wrap lighting + sky fill, slightly blue in shadow
    let wrap = clamp((dot(nF, L) + 0.6) / 1.6, 0.0, 1.0);
    // aerated water is translucent: backlit foam glows with forward-scattered sun
    let fwdS = pow(max(dot(rd, L), 0.0), 5.0) * 0.55;
    let fcol = mix(vec3f(0.72, 0.78, 0.81), vec3f(0.93), smoothstep(0.3, 0.8, gr)) * grain *
               (gSun * (wrap * 0.75 + 0.15 + fwdS) * sh + skyAmb(vec3f(0.0, 1.0, 0.0)) * 0.95);
    col = mix(col, fcol, cov);
    gUwW *= 1.0 - cov;
  }
  // breaking water and foam flash blue at night when algae/plankton are present
  col += GLOW * (R.misc3.x * R.misc3.y * (white * 1.6 + cov * smoothstep(0.6, 1.4, rt.z) * 0.5));
  return col;
}

struct Hit { t: f32, kind: i32, id: f32 };   // kind: 0 none, 1 sand, 2 water, 3 rock, 4 lip, 5 barrel wall, 6 seaweed

// ---- plunging-breaker geometry (from the brkScan/brkSmooth passes), in the (z, y) plane of each column
struct Brl { zc: f32, yc: f32, yt: f32, prog: f32, R: f32, size: f32, H0: f32, age: f32 };
struct BGeo { cz: f32, cy: f32, rz: f32, ry: f32, th0: f32, thEnd: f32, zc: f32, yt: f32, zEnd: f32, H: f32 };
var<private> gNoShell: bool = false;
fn loadBrl(x: f32, s: i32) -> Brl {
  let i = clamp(i32(mirU(x / WX) * WX / DX), 0, i32(NX) - 1);
  let a = textureLoad(brkTex, vec2i(i, s * 2), 0);
  let m = textureLoad(brkTex, vec2i(i, s * 2 + 1), 0);
  return Brl(a.x, a.y, a.z, a.w, m.x, m.y, m.z, m.w);
}
// Tube = ellipse under the lip, set slightly behind the crest so the face under the lip is concave.
// Lip = shell around the ellipse's upper-front, sweeping from the crest (125 deg) toward the trough (-90 deg)
// as the jet flies (prog 0 -> 1).
fn brlGeo(B: Brl) -> BGeo {
  let H = max(B.yc - B.yt, 0.05);
  let grow = mix(0.35, 1.0, smoothstep(0.0, 1.0, B.prog)) * B.size;
  let th = 0.16 * H;
  let Rr = B.R * grow;
  let rz = 0.55 * Rr + 0.02;
  let ry = max(0.5 * (H - th), 0.03) * mix(0.55, 1.0, B.prog) * max(B.size, 0.2);
  let cz = B.zc + 0.35 * Rr;
  let cy = B.yt - 0.04 * H + ry;
  return BGeo(cz, cy, rz, ry, 2.18, 2.18 - B.prog * 3.75, B.zc, B.yt, cz + rz + 0.05, H);
}
fn dVoid(g: BGeo, zy: vec2f) -> f32 {
  let q = (zy - vec2f(g.cz, g.cy)) / vec2f(g.rz, g.ry);
  return (length(q) - 1.0) * min(g.rz, g.ry);
}
fn dCut(g: BGeo, zy: vec2f) -> f32 { return max(max(g.zc - zy.x, g.yt - zy.y), zy.x - g.zEnd); }
fn shellParams(g: BGeo, zy: vec2f) -> vec3f {   // (signed distance, thickness, position along lip 0..1)
  let q = (zy - vec2f(g.cz, g.cy)) / vec2f(g.rz, g.ry);
  let th = atan2(q.y, q.x);
  let tr = clamp((g.th0 - th) / max(g.th0 - g.thEnd, 1e-3), 0.0, 1.0);
  let thick = mix(0.16, 0.05, tr) * g.H;
  let rad = 0.5 * (g.rz + g.ry);
  let dr = (length(q) - 1.0) * rad;
  let dRad = abs(dr - 0.5 * thick) - 0.5 * thick;
  var dAng = 0.0;
  if (th > g.th0) { dAng = (th - g.th0) * rad; } else if (th < g.thEnd) { dAng = (g.thEnd - th) * rad; }
  return vec3f(max(dRad, dAng), thick, tr);
}
// Water occupancy with barrels: (heightfield minus tube minus the ramp in front of the crest) plus the lip.
// Returns (field, kind, barrel slot) with kind 0 heightfield, 1 tube wall, 2 cut face, 3 lip; field < 0 is water.
fn waterField(p: vec3f, fhf: f32) -> vec3f {
  var f = fhf; var kind = 0.0; var slot = -1.0;
  var shell = 1e3; var sslot = -1.0;
  for (var s = 0; s < 2; s++) {
    let B = loadBrl(p.x, s);
    if (B.size < 0.01 || abs(p.z - B.zc) > 2.5) { continue; }
    let g = brlGeo(B);
    let zy = p.zy;
    let v = -dVoid(g, zy);
    if (v > f) { f = v; kind = 1.0; slot = f32(s); }
    let c = -dCut(g, zy);
    if (c > f) { f = c; kind = 2.0; slot = f32(s); }
    if (!gNoShell) {
      let sh = shellParams(g, zy).x;
      if (sh < shell) { shell = sh; sslot = f32(s); }
    }
  }
  if (shell < f) { return vec3f(shell, 3.0, sslot); }
  return vec3f(f, kind, slot);
}
fn waterF(p: vec3f) -> f32 { return waterField(p, p.y - RT(p.xz).x).x; }
fn fieldNormal(p: vec3f) -> vec3f {
  let e = 0.006;
  return normalize(vec3f(waterF(p + vec3f(e, 0.0, 0.0)) - waterF(p - vec3f(e, 0.0, 0.0)),
                         waterF(p + vec3f(0.0, e, 0.0)) - waterF(p - vec3f(0.0, e, 0.0)),
                         waterF(p + vec3f(0.0, 0.0, e)) - waterF(p - vec3f(0.0, 0.0, e))));
}

fn marchAir(ro: vec3f, rd: vec3f, t0: f32, t1: f32) -> Hit {
  gMask = rayMask(ro, rd, t1, 0.0);
  gRopeMask = ropeRayMask(ro, rd, t1);
  gKRd = rd;
  var t = t0; var tPrev = t0;
  let horiz = length(rd.xz);
  let nI = i32(R.lim.x);
  for (var i = 0; i < nI; i++) {
    let p = ro + rd * t;
    gFoot = t * gPix;
    let sH = Sd(p.xz);
    let fhf = p.y - RT(p.xz).x;
    let wf = waterField(p, fhf);
    let fs = p.y - sH;
    let kh = KT(p.xz).x;
    let fk = select(1e3, p.y - max(sH, p.y - fhf) - kh, kh > 0.002);
    let dh = min(min(fs, wf.x), fk);
    let rk = rockDist(p);
    if (rk.x < 0.00025 * max(t, 1.0)) { return Hit(t, 3, rk.y); }
    let bk = bucketDist(p).x;
    if (bk < 0.00025 * max(t, 1.0)) { return Hit(t, 7, -1.0); }
    let kp = ropeDist(p);
    if (kp.x < 0.00025 * max(t, 1.0)) { return Hit(t, 8, kp.y); }
    var kf = 1e3;
    if (!kelpFar(t)) {   // (far: the few mm of canopy above the film are not drawn in air; the water view draws the forest as a medium)
      kf = kelpForestD(p).x;
      if (kf < 0.0004 * max(t, 1.0)) { return Hit(t, 9, -1.0); }
    }
    if (dh < 0.0) {
      var a = tPrev; var bq = t;
      for (var k = 0; k < 8; k++) {
        let m = 0.5 * (a + bq);
        let pm = ro + rd * m;
        let km = KT(pm.xz).x;
        let fkm = select(1e3, pm.y - kelpSurf(pm.xz), km > 0.002);
        if (min(min(pm.y - Sd(pm.xz), waterField(pm, pm.y - RT(pm.xz).x).x), fkm) < 0.0) { bq = m; } else { a = m; }
      }
      let ph = ro + rd * bq;
      let fs2 = ph.y - Sd(ph.xz);
      let w2 = waterField(ph, ph.y - RT(ph.xz).x);
      let k2 = KT(ph.xz).x;
      if (k2 > 0.002 && ph.y - kelpSurf(ph.xz) <= min(fs2, w2.x) + 1e-4) { return Hit(bq, 6, -1.0); }
      if (fs2 <= w2.x) { return Hit(bq, 1, -1.0); }
      if (w2.y > 2.5) { return Hit(bq, 4, w2.z); }
      if (w2.y > 0.5) { return Hit(bq, 5, w2.z); }
      return Hit(bq, 2, -1.0);
    }
    tPrev = t;
    var st = dh / max(0.9 * horiz - rd.y, 0.02);
    // near a barrel the field is Euclidean-ish: step by its distance
    if (wf.z >= 0.0 || wf.x != fhf) { st = min(st, max(abs(wf.x) * 0.7, 0.003)); }
    st = min(st, min(min(min(rk.x, bk), kp.x), kf) * 0.8);
    t += clamp(st, max(0.002, t * 0.0012), 0.6);
    if (t > t1) { break; }
  }
  return Hit(t1, 0, -1.0);
}

// the open sea past the box, as the sky pass draws it, so the two meet without an edge
fn farSea(rd: vec3f) -> vec3f {
  let ny = max(-rd.y, 0.002);
  let nyE = ny + 0.07 * (1.0 - smoothstep(0.0, 0.5, ny));
  let fr = 0.02 + 0.98 * pow(1.0 - min(nyE, 1.0), 5.0);
  let refl = skyRough(normalize(vec3f(rd.x, nyE + ny * 0.6, rd.z)), 0.11);
  let lum = vec3f(0.3, 0.59, 0.11);
  let E = dot(R.sunCol.rgb, lum) * max(R.sunTrue.y, 0.0) + dot(mapAt(vec3f(0.0, 1.0, 0.0), 5.0), lum) * 0.8;
  return mix(vec3f(0.018, 0.075, 0.13) * E * 0.38, refl, fr);
}
// sunlight off a sea of many small slopes (Cox-Munk), for water too far away to resolve its facets: strong statistically and broken into dashes
fn seaGlitter(rd: vec3f, xz: vec2f) -> vec3f {
  let L = R.sunTrue.xyz;
  if (L.y < -0.01) { return vec3f(0.0); }
  let hv = normalize(L - rd);
  let t2 = dot(hv.xz, hv.xz) / max(hv.y * hv.y, 1e-4);
  let s2 = 0.02;
  let D = exp(-t2 / s2) / (PI * s2 * pow(max(hv.y, 0.05), 4.0));
  if (D < 0.02) { return vec3f(0.0); }
  // flashes on wave facets: soft, moving with the water, wider across the view than along it. Never a grid of cells
  let t = R.camPos.w;
  let n = vnoise2(xz * vec2f(2.3, 15.0) + vec2f(t * 0.5, t * 1.3)) * 0.6 + vnoise2(xz * vec2f(6.1, 37.0) - vec2f(t * 0.9, t * 2.1)) * 0.4;
  return gSun * 0.021 * D * 3.5 / (4.0 * max(-rd.y, 0.1) * max(L.y, 0.1)) * (0.15 + 5.0 * smoothstep(0.56, 0.78, n));
}
fn shadeHit(hit: Hit, ro: vec3f, rd: vec3f) -> vec3f {
  let p = ro + rd * hit.t;
  gFoot = hit.t * gPix;
  if (hit.kind == 1) { return shadeSandAir(p, rd, hit.t); }
  if (hit.kind == 2 || hit.kind == 5) {
    var cw = shadeWater(p, rd, hit.t, hit.kind == 5);
    if (R.misc3.w > 0.5 && p.z < 8.0) {
      let kf = smoothstep(8.0, 1.0, p.z);
      cw = mix(cw, farSea(rd), kf);
      gUwW *= 1.0 - kf;
    }
    return cw;
  }
  if (hit.kind == 3) { return shadeRock(p, rd, hit.id, RT(p.xz).x); }
  if (hit.kind == 6) { return shadeKelp(p, rd); }
  if (hit.kind == 7) { return shadeBucket(p, rd); }
  if (hit.kind == 8) { return shadeRope(p, rd, u32(hit.id), RT(p.xz).x); }
  if (hit.kind == 9) { return shadeKelpForest(p, rd, RT(p.xz).x); }
  return background(rd);
}

// The thrown lip: a thin sheet of water. Reflect the sky, transmit what is behind it (the tube),
// and glow turquoise where sunlight passes through. The tip and a collapsing lip turn to whitewater.
// The lip's own surface. What shows through it is marched by main() (deferred, like the water view):
// col is the lip's colour, w how much of the scene behind it to add, tNext where to resume.
struct LipOut { col: vec3f, w: vec3f, tNext: f32 }
fn shadeLip(hit: Hit, ro: vec3f, rd: vec3f) -> LipOut {
  let p = ro + rd * hit.t;
  let n0 = fieldNormal(p);
  let n = select(n0, -n0, dot(n0, rd) > 0.0);
  let B = loadBrl(p.x, i32(max(hit.id, 0.0)));
  let g = brlGeo(B);
  let sp = shellParams(g, p.zy);
  let L = R.sunDir.xyz;
  let F = fresnel(dot(n, -rd));
  let refl = skyRough(reflect(rd, n), 0.09);
  let spec = gSun * ggx(n, -rd, L, 0.09, 0.02);   // (its own Fresnel: not multiplied by F again)
  let path = sp.y / max(abs(dot(n, rd)), 0.25);
  let Tl = exp(-gSigT * path);
  let back = pow(max(dot(rd, L), 0.0), 2.0);
  let glow = vec3f(0.05, 0.55, 0.48) * gSun * ((1.0 - Tl.g) * 0.18 + back * 0.6) + gAmbUp * vec3f(0.02, 0.09, 0.09);
  var col = F * refl + spec + (1.0 - F) * glow;
  var w = (1.0 - F) * Tl;
  // whitewater: thin tip shredding, feathering along the crest, and the whole lip as it collapses
  let streak = fbm2(vec2f(p.x * 6.0, sp.z * 5.0 - R.camPos.w * 2.0), 4);
  let foam = clamp(smoothstep(0.55, 1.0, sp.z) * 0.8 + (1.0 - B.size) * 1.2 + smoothstep(0.75, 0.95, streak) * 0.5, 0.0, 1.0) * R.absorb.w;
  let wrap = clamp((dot(n, L) + 0.6) / 1.6, 0.0, 1.0);
  let fcol = vec3f(0.92) * (gSun * (wrap * 0.7 + 0.2) + gAmbUp * 0.3);
  let fm = foam * smoothstep(0.3, 0.7, streak + foam * 0.5);
  col = mix(col, fcol, fm);
  w *= 1.0 - fm;
  col += GLOW * (R.misc3.x * R.misc3.y * (0.6 + foam * 1.2));
  return LipOut(col, w, hit.t + sp.y * 1.2 + 0.01);
}

`;
// the per-pixel setup both kernels share
const tracePixel = (checker) => /* wgsl */`
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let res = vec2u(u32(R.misc.x), u32(R.misc.y));
  var id = gid;
  ${checker ? `// checkerboard (R.dbgB.w: 1 the pixels with x + y even, 2 odd, 0 all): a thread covers every other pixel of its
  // row, so the dispatch is half as wide and every lane works
  if (R.dbgB.w > 0.5) { id.x = gid.x * 2u + ((gid.y + u32(R.dbgB.w) + 1u) & 1u); }` : ''}
  if (id.x >= res.x || id.y >= res.y) { return; }
  let L = R.sunDir.xyz;
  gSun = sunLight(); gSunSky = gSun;
  gRs = refract(-L, vec3f(0.0, 1.0, 0.0), 1.0 / IOR);
  gSunTrans = 1.0 - fresnel(max(L.y, 0.0));
  gSigT = R.absorb.xyz + R.scatter.xyz;
  gKd = R.misc8.xyz;
  // sky fill: about a quarter of the direct sun on a clear day
  ambSetup();
  // under the bank the sun it takes comes down as soft light from every side: no shadows, not darkness
  gAmbUp += gSun * 0.3 * R.fog2.x * fogFront(R.camPos.xz);
  // sunlit clouds scatter some light back down as soft grey fill
  gAmbUp += gSun * 0.035 * R.misc2.w * select(0.0, 1.0, R.camFwd.w > 0.5);

  let ndc = (vec2f(id.xy) + 0.5 + R.misc5.xy) / vec2f(res) * 2.0 - 1.0;
  // interleaved gradient noise, moved every frame with the TAA jitter
  gJit = fract(52.9829189 * fract(dot(vec2f(id.xy) + R.misc5.xy * 13.7, vec2f(0.06711056, 0.00583715))));
  let tf = R.camRight.w;
  gPix = 2.0 * tf / R.misc.y;
  let rd = normalize(R.camFwd.xyz + R.camRight.xyz * ndc.x * tf * R.camUp.w - R.camUp.xyz * ndc.y * tf);
  let ro = R.camPos.xyz;
`;
const trace = traceLib + tracePixel(false) + /* wgsl */`
  // cloud shadows: where this pixel's ray meets the sea-level plane (or the camera, for the sky), how much
  // sun gets through the cloud layer. They sweep across the beach and the open sea as the clouds drift.
  // clouds only shade the scene when the sky is in view (seated view / sky backdrop); against the
  // black studio backdrop the beach stays in steady, clear sunshine
  let skyOn = R.camFwd.w > 0.5;
  gSunVis = select(1.0, cloudShadow(ro.xz), skyOn);
  var gp = ro.xz;
  if (rd.y < -0.001) { gp += rd.xz * clamp((R.misc3.z - ro.y) / rd.y, 0.0, 3000.0); }
  let sv = cloudShadow(gp);   // (both backdrops: the cutaway too shows the passing cloud shade)
  // in cloud shade the bright cloud underside becomes a big soft grey-white light
  let gSunClear = gSun; let gAmbClear = gAmbUp;
  gAmbUp += gSun * (1.0 - sv) * vec3f(0.07, 0.068, 0.064);
  gSun *= sv;

  var col = vec3f(0.0);
  var depth = 1e4;
  gUwW = vec3f(0.0);
  // eye under the water surface: everything is seen through the water (absorption, blue-green
  // scattering, Snell's window overhead); above it, the normal air view
  let eyeUnder = ro.x > 0.0 && ro.x < WX && ro.z > 0.0 && ro.z < LZ && ro.y > Sd(ro.xz) && ro.y < RT(ro.xz).x - 0.01;
  gEyeUnder = eyeUnder;
  if (eyeUnder) { gUwRo = ro; gUwRd = rd; gUwW = vec3f(1.0); depth = 3.0; }
  // seated view (misc3.w): the box extends sideways over the mirrored beach
  let ext = select(0.0, 3.0 * WX, R.misc3.w > 0.5);
  let bmin = vec3f(-ext, YB, 0.0);
  let bmax = vec3f(WX + ext, YT, LZ);
  let inv = 1.0 / rd;
  let ta = (bmin - ro) * inv;
  let tb = (bmax - ro) * inv;
  let tmn = min(ta, tb);
  let tmx = max(ta, tb);
  let tN = max(max(tmn.x, tmn.y), tmn.z);
  let tF = min(min(tmx.x, tmx.y), tmx.z);
  if (!eyeUnder && tN < tF && tF > 0.0) {
    var done = false;
    let t0 = max(tN, 0.0);
    let p0 = ro + rd * t0;
    gFoot = t0 * gPix;   // (the cut faces' grain fades with distance like everything else)
    if (tN > 0.0) {
      var nE = vec3f(0.0, -sign(rd.y), 0.0);
      if (tN == tmn.x) { nE = vec3f(-sign(rd.x), 0.0, 0.0); }
      else if (tN == tmn.z) { nE = vec3f(0.0, 0.0, -sign(rd.z)); }
      if (nE.y < -0.5) {
        col = sectionColor(p0, nE); depth = t0; done = true;
      } else if (abs(nE.y) < 0.5) {
        let pc = clamp(p0, bmin, bmax);
        gMask = pointMask(pc, 0.05);
        let rk = rockDist(pc);
        let sH = Sd(pc.xz);
        let rt = RT(pc.xz);
        if (rk.x < 0.0 && rk.y < f32(MAXR)) {
          // a rock cut by the wall: its interior, darker and more mottled than the weathered skin
          // (props now report a signed interior too: they are not rock, so they fall through as before)
          let a = rockInterior(pc, rk.y) * (0.45 + 0.5 * fbm3(pc * 4.0 + rk.y, 3));
          col = a * (gSun * (max(dot(nE, L), 0.0) + 0.22) + skyAmb(nE));
          depth = t0; done = true;
        } else if (pc.y < sH) {
          col = sectionColor(pc, nE); depth = t0; done = true;
        } else if (pc.y < rt.x) {
          let F = fresnel(dot(-rd, nE));
          let td = refract(rd, nE, 1.0 / IOR);
          col = F * skyR(reflect(rd, nE));
          gUwRo = pc + td * 0.002; gUwRd = td; gUwW = vec3f(1.0 - F);
          depth = t0; done = true;
        }
      }
    }
    if (!done) {
      // one march, plus one more behind a translucent breaking lip (the loop count comes from the CPU
      // so the compiler cannot unroll it into two copies of the whole scene)
      var thr = vec3f(1.0);
      var ts = t0 + 1e-4;
      let passes = i32(R.misc7.z);
      for (var ps = 0; ps < passes; ps++) {
        let hit = marchAir(ro, rd, ts, tF);
        if (hit.kind != 0 && ps == 0) {
          // the cloud shade at the point hit (the sea-level estimate slid over the beach and rocks as the camera moved)
          let svh = cloudShadow((ro + rd * hit.t).xz);
          gSun = gSunClear * svh; gAmbUp = gAmbClear + gSunClear * (1.0 - svh) * vec3f(0.07, 0.068, 0.064);
        }
        if (hit.kind == 4 && ps == 0) {
          let lo = shadeLip(hit, ro, rd);
          col += lo.col; thr = lo.w; ts = lo.tNext; depth = hit.t;
          gNoShell = true;
          continue;
        }
        // see-through vinyl (swim ring, flamingo): shade the surface, then carry on through the toy,
        // tinted by its two walls, to whatever is behind it
        var vinyl = false;
        var jp = 0u;
        if (hit.kind == 3 && hit.id >= f32(MAXR) && ps + 1 < passes) {
          jp = u32(hit.id) - MAXR;
          let tp = props[jp * 4u + 1u].w;
          vinyl = tp > 2.5 && tp < 4.5;
        }
        // (one call of shadeHit: every call site is a full inlined copy of all the surface shading)
        if (hit.kind != 0) { col += thr * shadeHit(hit, ro, rd) * select(1.0, 0.6, vinyl); }
        if (vinyl) {
          let ph = ro + rd * hit.t;
          let alb = propMat(propLocal(ph, jp), props[jp * 4u + 1u].w, props[jp * 4u + 2u].w).rgb;
          thr *= mix(vec3f(1.0), alb, 0.8) * 0.5;
          depth = min(depth, hit.t);
          // march out of the toy along the ray
          var te = hit.t + 0.004;
          for (var k = 0; k < 24; k++) {
            let d = extraDistI(ro + rd * te, jp);
            if (d > 0.002) { break; }
            te += max(-d, 0.004);
          }
          ts = te + 0.006;
          continue;
        }
        if (hit.kind != 0) {
          gUwW *= thr;
          depth = min(depth, hit.t);
        } else if (ps > 0) {
          col += thr * background(rd);
        }
        break;
      }
      gNoShell = false;
    }
  }
  if (depth >= 1e4) { col = backgroundStudio(rd); }   // (with the sky on, the sky pass draws over these pixels)
  // the deferred view into the water is marched by the underwater kernel: hand it the ray and its weight
  textureStore(airOut, vec2i(id.xy), vec4f(max(col, vec3f(0.0)), 1.0));
  textureStore(depthOut, vec2i(id.xy), vec4f(depth, 0.0, 0.0, 0.0));
  let w = select(gUwW, vec3f(0.0), max(gUwW.x, max(gUwW.y, gUwW.z)) <= 0.001);
  // (the water pass runs on a checkerboard: the pixels it skips this frame keep this colour, flagged in alpha
  // for the TAA to take their water from history)
  textureStore(hdrOut, vec2i(id.xy), vec4f(max(col, vec3f(0.0)), select(0.0, 1.0, max(w.x, max(w.y, w.z)) > 0.001)));
  textureStore(uwAOut, vec2i(id.xy), vec4f(gUwRo, bitcast<f32>(pack2x16float(w.rg))));
  textureStore(uwBOut, vec2i(id.xy), vec4f(gUwRd, bitcast<f32>(pack2x16float(vec2f(w.b, select(0.0, 1.0, eyeUnder))))));
}
`;
// Underwater kernel: the view into (or from within) the water that the air kernel handed over, marched and
// shaded here and added to the air kernel's colour. Its own compile: it carries none of the air view's
// surface, breaker, beach or wrack shading.
const uwTrace = traceLib + tracePixel(true) + /* wgsl */`
  // the same cloud-shadow setup as the air kernel, so the light in the water matches
  let skyOn = R.camFwd.w > 0.5;
  gSunVis = select(1.0, cloudShadow(ro.xz), skyOn);
  var gp = ro.xz;
  if (rd.y < -0.001) { gp += rd.xz * clamp((R.misc3.z - ro.y) / rd.y, 0.0, 3000.0); }
  let sv = cloudShadow(gp);   // (both backdrops: the cutaway too shows the passing cloud shade)
  gAmbUp += gSun * (1.0 - sv) * vec3f(0.07, 0.068, 0.064);
  gSun *= sv;
  let ua = textureLoad(uwAIn, vec2i(id.xy), 0);
  let ub = textureLoad(uwBIn, vec2i(id.xy), 0);
  var col = textureLoad(airIn, vec2i(id.xy), 0).rgb;
  let wrg = unpack2x16float(bitcast<u32>(ua.w));
  let wbe = unpack2x16float(bitcast<u32>(ub.w));
  let w = vec3f(wrg, wbe.x);
  if (max(w.x, max(w.y, w.z)) > 0.001) {
    let eyeUnder = wbe.y > 0.5;
    gEyeUnder = eyeUnder;
    gUwW = w;
    col += w * underwater(ua.xyz, ub.xyz);
    if (eyeUnder) { col += marineSnow(ro, rd, min(gUwT, 2.5)); }
  }
  textureStore(hdrOut, vec2i(id.xy), vec4f(max(col, vec3f(0.0)), 0.0));   // (alpha 0: complete)
}
`;
// Sky bake: the sky and clouds for every direction (512 x 256 lat-long), once per frame, lit as the pixel
// kernels light them (sun and sky fill, no cloud shadow at a ground point)
const skyMip = /* wgsl */`
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let dim = textureDimensions(dst);
  if (id.x >= dim.x || id.y >= dim.y) { return; }
  let p = vec2i(id.xy) * 2;
  let c = (textureLoad(src, p, 0) + textureLoad(src, p + vec2i(1, 0), 0) + textureLoad(src, p + vec2i(0, 1), 0) + textureLoad(src, p + vec2i(1, 1), 0)) * 0.25;
  textureStore(dst, vec2i(id.xy), c);
}
`;
// Inspection kernel (the clean rooms: kelp on white or black, the bed, the shell tray): its own pipeline,
// compiled only when a clean room is first opened, so the scene kernel does not carry these marches.
const inspect = traceLib + tracePixel(false) + /* wgsl */`
  // asset inspection (?inspect): the kelp alone on a plain white background, simply lit, with no water,
  // haze, caustics or particles in the way, to judge its shape and motion
  // clean room, bed (misc8.w 3): only the sand and its ripples, no water, caustics or haze, lit by one low
  // inspection light that brings out relief
  // clean room, shells (misc8.w 4 on white, 5 on black): every kind laid out on a plain tray under one light,
  // at full detail (trayShell)
  if (R.misc8.w > 3.5) {
    gTray = true;
    let blk = R.misc8.w > 4.5;
    let ekt = 1.0 / max(R.misc2.y * 0.4, 1e-3);
    let bgc = select(vec3f(2.4) * ekt, vec3f(0.0), blk);
    var ct = bgc;
    var tt = 1e4;
    if (rd.y < -1e-4) {
      let tp = -ro.y / rd.y;
      let pp = ro + rd * tp;
      let up = vec3f(0.0, 1.0, 0.0);
      let ft = tp * 2.0 * R.camRight.w / R.misc.y;
      let lt = normalize(vec3f(-0.45, 0.8, -0.4));
      let back = shellRay(pp, rd, up, ft);
      let ps = pp - rd * back;
      let sk = shellPick(ps.xz, ft, true);
      // the tray: plain, with the shells' soft shadows on it
      ct = bgc * mix(0.55, 1.0, shellShadow(pp.xz, 0.0, lt, ft)) * mix(0.6, 1.0, shellAO(pp.xz, ft));
      if (sk.e.h > 0.0) {
        let nS = shellNormal(sk.s, ps.xz, up, ft);
        let shT = shellShadow(ps.xz, sk.e.h + 0.0006, lt, ft);
        ct = sk.e.alb * (1.6 * max(dot(nS, lt), 0.0) * shT + 0.45 * (0.6 + 0.4 * nS.y)) * ekt * 0.9;
        ct += vec3f(1.6 * ekt) * shT * ggx(nS, -rd, lt, max(sk.e.rough, 0.06), 0.045);
        ct += vec3f(0.4 * ekt) * fresnel(dot(nS, -rd)) * (1.0 - sk.e.rough);
        ct += sk.e.alb * vec3f(1.15, 1.0, 0.85) * 1.6 * ekt * translucency(nS, rd, lt, 0.0004, 0.0006) * sk.e.thin * 0.5;
      }
      tt = tp - back;
    }
    textureStore(hdrOut, vec2i(id.xy), vec4f(ct, 1.0));
    textureStore(depthOut, vec2i(id.xy), vec4f(tt, 0.0, 0.0, 0.0));
    return;
  }
  if (R.misc8.w > 2.5) {
    var tb = 0.0; var hitB = false;
    for (var i = 0; i < 400; i++) {
      let pb = ro + rd * tb;
      let dh = pb.y - Sd(pb.xz);
      if (dh < 0.0005) { hitB = true; break; }
      tb += clamp(dh * 0.5, 0.002, 0.2);
      if (tb > 30.0) { break; }
    }
    let ekb = 1.0 / max(R.misc2.y * 0.4, 1e-3);
    var cb = vec3f(2.4) * ekb;
    gFoot = tb * gPix;
    if (hitB) {
      let pb = ro + rd * tb;
      let rp = bedRipple(pb.xz);
      let nb = normalize(sandNormal(pb.xz) + vec3f(-rp.y, 0.0, -rp.z));
      var sa = sandAlbedo(pb.xz);
      sa *= 1.0 - 0.16 * rp.w * (0.5 + 0.5 * vnoise2(pb.xz * 9.0));
      let lb = normalize(vec3f(0.55, 0.42, -0.72));
      let fb = tb * 2.0 * R.camRight.w / R.misc.y;
      cb = sa * (3.2 * max(dot(nb, lb), 0.0) * shellShadow(pb.xz, 0.0, lb, fb) + 0.5 * shellAO(pb.xz, fb)) * ekb * 0.7;
      // its shells, as they are drawn under the water (near: met along the ray)
      let nsb = sandNormal(pb.xz);
      let psb = pb - rd * shellRay(pb, rd, nsb, fb);
      let skb = shellPick(psb.xz, fb, true);
      if (skb.e.h > 0.0) {
        let nS = shellNormal(skb.s, psb.xz, nsb, fb);
        let a2 = mix(skb.e.alb, sa, skb.e.sand);
        var cs = a2 * (3.2 * max(dot(nS, lb), 0.0) * shellShadow(psb.xz, skb.e.h + 0.0006, lb, fb) + 0.5) * ekb * 0.7;
        cs += vec3f(3.2 * ekb * 0.7) * ggx(nS, -rd, lb, max(skb.e.rough, 0.06), 0.045) * (1.0 - skb.e.sand);
        cb = mix(cb, cs, smoothstep(1.5, 3.0, skb.s.sz / fb));
      }
    }
    textureStore(hdrOut, vec2i(id.xy), vec4f(cb, 1.0));
    textureStore(depthOut, vec2i(id.xy), vec4f(select(1e4, tb, hitB), 0.0, 0.0, 0.0));
    return;
  }
  if (R.misc8.w > 0.5) {
    gKRd = rd;
    var tk = 0.0;
    var hitK = false;
    for (var i = 0; i < 500; i++) {
      gFoot = tk * gPix;
      let d = kelpForestD(ro + rd * tk).x;
      if (d < 0.0003 * max(tk, 1.0)) { hitK = true; break; }
      tk += max(d, 0.0004);
      if (tk > 40.0) { break; }
    }
    let ek = 1.0 / max(R.misc2.y * 0.4, 1e-3);
    // white background (misc8.w 1) or black (2): black shows thin, pale and backlit parts white hides
    var ci = select(vec3f(2.4) * ek, vec3f(0.0), R.misc8.w > 1.5);
    if (hitK) {
      let hi = kelpForestH(ro + rd * tk);
      var ni = hi.n;
      if (dot(ni, rd) > 0.0) { ni = -ni; }
      var ai = vec3f(0.16, 0.12, 0.04);
      if (hi.part < 0.5) { ai = vec3f(0.1, 0.07, 0.03); }
      else if (hi.part > 1.5 && hi.part < 2.5) { ai = vec3f(0.3, 0.22, 0.07); }
      else if (hi.part > 2.5) { ai = vec3f(0.08, 0.06, 0.03); }
      ci = ai * (2.6 * max(dot(ni, normalize(vec3f(0.4, 0.8, 0.3))), 0.0) + 1.0) * ek * 2.0;
    }
    textureStore(hdrOut, vec2i(id.xy), vec4f(ci, 1.0));
    textureStore(depthOut, vec2i(id.xy), vec4f(select(1e4, tk, hitK), 0.0, 0.0, 0.0));
    return;
  }

  textureStore(hdrOut, vec2i(id.xy), vec4f(0.0, 0.0, 0.0, 1.0));
  textureStore(depthOut, vec2i(id.xy), vec4f(1e4, 0.0, 0.0, 0.0));
}
`;

// ---------------------------------------------------------------- water probes for floating props
// For each query point (x, z): water surface, depth, flow velocity and sand height, read back by the CPU.
const probeWater = common + /* wgsl */`
@group(0) @binding(0) var<storage, read> q: array<vec4f>;
@group(0) @binding(1) var renderTex: texture_2d<f32>;
@group(0) @binding(2) var sandTex: texture_2d<f32>;
@group(0) @binding(3) var linSamp: sampler;
@group(0) @binding(4) var<storage, read> velC: array<vec2f>;
@group(0) @binding(5) var<storage, read_write> outQ: array<vec4f>;
fn velAt(xz: vec2f) -> vec2f {
  let fp = clamp(xz / DX - 0.5, vec2f(0.0), vec2f(f32(NX) - 1.001, f32(NZ) - 1.001));
  let i = vec2u(floor(fp)); let t = fp - floor(fp);
  let a = velC[i.y * NX + i.x]; let b = velC[i.y * NX + i.x + 1u];
  let c = velC[(i.y + 1u) * NX + i.x]; let d = velC[(i.y + 1u) * NX + i.x + 1u];
  return mix(mix(a, b, t.x), mix(c, d, t.x), t.y);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let k = id.x;
  if (k >= arrayLength(&q)) { return; }
  let xz = clamp(q[k].xy, vec2f(0.01), vec2f(WX - 0.01, LZ - 0.01));
  let uv = xz / vec2f(WX, LZ);
  let r = textureSampleLevel(renderTex, linSamp, uv, 0.0);
  let s = textureSampleLevel(sandTex, linSamp, uv, 0.0).r;
  outQ[k * 2u] = vec4f(r.x, max(r.x - s, 0.0), velAt(xz));
  outQ[k * 2u + 1u] = vec4f(s, r.z, 0.0, 0.0);
}
`;

// ---------------------------------------------------------------- birds
// Low-poly flapping birds generated in the vertex shader (14 triangles each), depth-tested
// against the ray-traced scene. Per bird: (pos, flap angle) (heading, type 0 gull / 1 pelican, length, bank)
const birdsDraw = common + /* wgsl */`
@group(0) @binding(0) var<uniform> R: RU;
@group(0) @binding(1) var<storage, read> birds: array<vec4f>;
@group(0) @binding(2) var depthTex: texture_2d<f32>;
struct VO { @builtin(position) pos: vec4f, @location(0) wp: vec3f, @location(1) col: vec3f, @location(2) dist: f32 };
fn wingPt(x: f32, y: f32, z: f32, side: f32, flap: f32, outer: f32) -> vec3f {
  // rotate the outer part of the wing about the body axis by the flap angle
  let a = flap * outer;
  return vec3f(x, y + sin(a) * abs(z), side * cos(a) * abs(z));
}
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VO {
  var o: VO;
  let A = birds[ii * 2u]; let Bd = birds[ii * 2u + 1u];
  // a bird that is not in front of the camera is left out whole: a vertex at or behind the eye divided by a
  // near-zero w threw its triangles across the screen (huge grey quads over the open sea)
  let zc = dot(A.xyz - R.camPos.xyz, R.camFwd.xyz);
  if (Bd.z <= 0.0 || zc < 1.5 * Bd.z + 0.3) { o.pos = vec4f(2.0, 2.0, 2.0, 1.0); return o; }
  let pel = Bd.y > 0.5;
  let span = select(1.3, 0.95, pel);
  let tri = vi / 3u; let corner = vi % 3u;
  var v = array<vec3f, 3>(vec3f(0.0), vec3f(0.0), vec3f(0.0));
  var col = select(vec3f(0.85, 0.86, 0.88), vec3f(0.2, 0.18, 0.16), pel);
  let flap = A.w;
  let N = vec3f(0.5, 0.0, 0.0); let T = vec3f(-0.5, 0.03, 0.0);
  let BL = vec3f(0.05, 0.03, -0.09); let BR = vec3f(0.05, 0.03, 0.09);
  let BU = vec3f(0.0, 0.1, 0.0); let BD = vec3f(0.0, -0.07, 0.0);
  switch (tri) {
    case 0u: { v = array(N, BU, BL); }
    case 1u: { v = array(N, BR, BU); }
    case 2u: { v = array(T, BL, BU); }
    case 3u: { v = array(T, BU, BR); }
    case 4u: { v = array(N, BL, BD); }
    case 5u: { v = array(N, BD, BR); }
    default: {
      let w = tri - 6u;
      if (w < 6u) {
        let side = select(-1.0, 1.0, w >= 3u);
        let k = w % 3u;
        let RL = vec3f(0.14, 0.04, side * 0.07); let RT = vec3f(-0.12, 0.04, side * 0.07);
        let EL = wingPt(0.1, 0.03, span * 0.55, side, flap, 0.6); let ET = wingPt(-0.17, 0.03, span * 0.55, side, flap, 0.6);
        let TP = wingPt(-0.06, 0.0, span, side, flap * 1.3 - select(0.25, 0.1, pel), 1.0);
        col = select(vec3f(0.55, 0.58, 0.63), vec3f(0.17, 0.155, 0.14), pel);
        if (k == 0u) { v = array(RL, EL, RT); }
        else if (k == 1u) { v = array(RT, EL, ET); }
        else { v = array(EL, TP, ET); col = select(vec3f(0.08), vec3f(0.18, 0.16, 0.14), pel); }   // dark wingtips
      } else {
        // beak: the pelican's long bill and pouch, a small yellow bill for the gull
        let bl = select(0.12, 0.42, pel);
        let H = vec3f(0.48, 0.04, 0.0);
        if (pel) { col = vec3f(0.75, 0.62, 0.42); } else { col = vec3f(0.9, 0.75, 0.2); }
        if (w == 6u) { v = array(H + vec3f(0.0, 0.0, -0.03), H + vec3f(bl, -0.03, 0.0), H + vec3f(bl * 0.35, -0.09, 0.0)); }
        else { v = array(H + vec3f(0.0, 0.0, 0.03), H + vec3f(bl * 0.35, -0.09, 0.0), H + vec3f(bl, -0.03, 0.0)); }
        if (pel && tri == 13u) { col = vec3f(0.95, 0.92, 0.82); }
      }
    }
  }
  let lp = v[corner] * Bd.z;
  // bird frame: forward from heading, banked up vector
  let f = vec3f(cos(Bd.x), 0.0, sin(Bd.x));
  let r0 = vec3f(-f.z, 0.0, f.x);
  let u = vec3f(0.0, cos(Bd.w), 0.0) + r0 * sin(Bd.w);
  let r = normalize(cross(f, u)) * -1.0;
  let wp = A.xyz + f * lp.x + u * lp.y + r * lp.z;
  let rel = wp - R.camPos.xyz;
  let z = dot(rel, R.camFwd.xyz);
  let tf = R.camRight.w;
  o.pos = vec4f(dot(rel, R.camRight.xyz) / (tf * R.camUp.w), dot(rel, R.camUp.xyz) / tf, 0.5 * z, max(z, 1e-3));
  o.wp = wp; o.col = col; o.dist = length(rel);
  return o;
}
${toneLib}
@fragment fn fs(i: VO) -> @location(0) vec4f {
  let dims = vec2i(textureDimensions(depthTex));
  // (the target is the traced buffer itself: the fragment position is already in its pixels)
  let dsc = textureLoad(depthTex, clamp(vec2i(i.pos.xy), vec2i(0), dims - 1), 0).r;
  if (i.dist > dsc) { discard; }
  // (guarded: a NaN here would now reach the TAA and the bloom and spread, the tone curve no longer hides it)
  let nc = cross(dpdx(i.wp), dpdy(i.wp));
  var n = nc / max(length(nc), 1e-10);
  if (dot(n, i.wp - R.camPos.xyz) > 0.0) { n = -n; }
  let L = R.sunDir.xyz;
  let sunE = R.sunCol.rgb;
  let amb = R.ambCol.rgb * 0.5;
  let c = i.col * (sunE * (max(dot(n, L), 0.0) * 0.6 + 0.08) + amb);
  // linear, no exposure: the present pass exposes and tone-maps the whole frame. Alpha for the TAA: opaque, so
  // the pixel is complete (any stale-water flag under it is cleared) and 0.2 asks for a 0.6 new-frame weight
  return vec4f(c, 0.2);
}
`;

// ---------------------------------------------------------------- temporal anti-aliasing
// Rays are jittered by a Halton sub-pixel offset each frame. History is reprojected with the traced
// hit distance and the previous camera, clamped to the current 3x3 neighbourhood (rejects ghosting
// from moving water and foam), then blended. A still camera with frozen time converges to a clean image.
const taa = /* wgsl */`
struct TU {
  prevPos: vec4f, prevRight: vec4f, prevUp: vec4f, prevFwd: vec4f,   // w: tanFov, aspect, -, -
  curPos: vec4f, curRight: vec4f, curUp: vec4f, curFwd: vec4f,
  misc: vec4f,   // res.x, res.y, reset (1 = drop history), blend weight of the new frame
};
@group(0) @binding(0) var<uniform> U: TU;
@group(0) @binding(1) var cur: texture_2d<f32>;
@group(0) @binding(2) var depthTex: texture_2d<f32>;
@group(0) @binding(3) var hist: texture_2d<f32>;
@group(0) @binding(4) var linSamp: sampler;
@group(0) @binding(5) var outTex: texture_storage_2d<rgba16float, write>;
fn tm(c: vec3f) -> vec3f { return c / (1.0 + max(c.r, max(c.g, c.b))); }       // tonemap-space for clamping
fn itm(c: vec3f) -> vec3f { return c / max(1.0 - max(c.r, max(c.g, c.b)), 1e-3); }
// History colour by a 5-tap Catmull-Rom (Jimenez 2016): the bicubic with its four corner taps dropped and the rest
// renormalised, so repeated resampling during a slow camera move no longer softens the image. Returned in clamp space.
// Each bilinear tap goes through tm before weighting, the same space the blend runs in, so a hot glint cannot ring
// into its surroundings. The negative lobes can overshoot: the result stays above 0 and below halfway from the
// hottest tap to 1, because itm blows up near 1 (a single-pixel peak still sharpens past its bilinear taps).
fn histCR(uv: vec2f, res: vec2f) -> vec3f {
  let tc = uv * res - 0.5;
  let i0 = floor(tc);
  let f = tc - i0;
  let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
  let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
  let w3 = f * f * (-0.5 + 0.5 * f);
  let w12 = w1 + w2;
  let q0 = (i0 - 0.5) / res;
  let q12 = (i0 + 0.5 + w2 / w12) / res;
  let q3 = (i0 + 2.5) / res;
  let a = tm(textureSampleLevel(hist, linSamp, vec2f(q12.x, q0.y), 0.0).rgb);
  let b = tm(textureSampleLevel(hist, linSamp, vec2f(q0.x, q12.y), 0.0).rgb);
  let c = tm(textureSampleLevel(hist, linSamp, q12, 0.0).rgb);
  let d = tm(textureSampleLevel(hist, linSamp, vec2f(q3.x, q12.y), 0.0).rgb);
  let e = tm(textureSampleLevel(hist, linSamp, vec2f(q12.x, q3.y), 0.0).rgb);
  let wa = w12.x * w0.y; let wb = w0.x * w12.y; let wc = w12.x * w12.y; let wd = w3.x * w12.y; let we = w12.x * w3.y;
  let s = (a * wa + b * wb + c * wc + d * wd + e * we) / (wa + wb + wc + wd + we);
  let hi = max(a, max(b, max(c, max(d, e))));
  return clamp(s, vec3f(0.0), mix(hi, vec3f(1.0), 0.5));
}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let res = vec2i(i32(U.misc.x), i32(U.misc.y));
  let px = vec2i(id.xy);
  if (px.x >= res.x || px.y >= res.y) { return; }
  let cc = textureLoad(cur, px, 0);
  // checkerboard water pass (U.prevUp.w > 0): a pixel flagged in alpha has no water this frame. Its colour
  // comes from history; the clamp box is built from the fresh pixels round it (its four neighbours).
  // The flag is alpha 1. Alpha below 0.95 is the coverage of spray, grains or birds on a fresh pixel
  let ck = U.prevUp.w > 0.5;
  let stale = ck && cc.a > 0.95;
  var c0 = tm(cc.rgb);
  var mn = vec3f(1e9); var mx = vec3f(-1e9); var m1 = vec3f(0.0); var m2 = vec3f(0.0); var nn = 0.0;
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let cq = textureLoad(cur, clamp(px + vec2i(dx, dy), vec2i(0), res - 1), 0);
      if (ck && cq.a > 0.95) { continue; }
      let c = tm(cq.rgb);
      mn = min(mn, c); mx = max(mx, c); m1 += c; m2 += c * c; nn += 1.0;
    }
  }
  // variance clipping, tighter than min/max: keeps fine detail while rejecting stale history
  let mu = m1 / max(nn, 1.0);
  let sig = sqrt(max(m2 / max(nn, 1.0) - mu * mu, vec3f(0.0)));
  if (!stale) { mn = max(mn, mu - sig * 1.25); mx = min(mx, mu + sig * 1.25); }
  if (stale) { c0 = mu; }   // (no history: the mean of the fresh neighbours)
  // reproject: pixel centre ray (unjittered) to its hit point, then into the previous camera
  let ndc = (vec2f(px) + 0.5) / vec2f(res) * 2.0 - 1.0;
  let rd = normalize(U.curFwd.xyz + U.curRight.xyz * ndc.x * U.prevPos.w * U.prevRight.w - U.curUp.xyz * ndc.y * U.prevPos.w);
  let depth = min(textureLoad(depthTex, px, 0).r, 5000.0);
  let P = U.curPos.xyz + rd * depth;
  let v = P - U.prevPos.xyz;
  let z = dot(v, U.prevFwd.xyz);
  var col = c0;
  if (U.misc.z < 0.5 && z > 1e-3) {
    let x = dot(v, U.prevRight.xyz) / (z * U.prevPos.w * U.prevRight.w);
    let y = dot(v, U.prevUp.xyz) / (z * U.prevPos.w);
    let uv = vec2f(x * 0.5 + 0.5, 0.5 - y * 0.5);
    if (all(uv > vec2f(0.0)) && all(uv < vec2f(1.0))) {
      let hr = histCR(uv, vec2f(res));
      let h = clamp(hr, mn, mx);
      // history from another surface (its depth then against this pixel's depth now): the box's bright water
      // dragged over the open sea as the camera orbits, a fish's trail over the sand. Such history is
      // dropped, not colour-clamped (the clamp let a faint copy of the box drift across the sea for seconds)
      // History alpha is the hit distance from the previous camera, so it is compared with this point's distance
      // from that same camera. The four texels are tested apart, not bilinearly blended (a blend across an edge is
      // a depth neither surface has), and history is dropped only when all four disagree: a silhouette edge,
      // where at least one texel still holds this surface, keeps its anti-aliasing while the camera moves.
      // A texel at or below 0.5 m carries no depth information and never counts as a disagreement.
      let dPrev = length(v);
      let hd4 = textureGather(3, hist, linSamp, uv);
      let other = all((hd4 > vec4f(0.5)) & ((hd4 < vec4f(dPrev * 0.7)) | (hd4 > vec4f(dPrev * 1.4))));
      // spray, grains and birds have no motion vectors and this depth is the scene behind them, so history here
      // is the background: a thin moving droplet at the usual weight would keep a tenth of its light. Their
      // coverage in alpha raises the new frame's weight (mist, at most 0.03, keeps the usual weight)
      let rW = select(0.0, clamp(cc.a * 3.0, 0.0, 1.0), cc.a < 0.95);
      let wN = max(select(U.misc.w, 1.0, other), rW);
      // a flagged pixel keeps last frame's colour as it is while the camera is still (the box of its neighbours
      // would nibble a thin blade); with the camera moving, its fresh neighbours' mean is its new sample,
      // blended into history like any other pixel's (a sample shown raw next to blended neighbours stipples
      // every moving edge)
      let still = all(abs(uv * vec2f(res) - (vec2f(px) + 0.5)) < vec2f(0.05));
      // ... but clamped into its fresh neighbours' range with a quarter of that range as tolerance: lighting
      // that moved under it since last frame (caustics on a rock) no longer leaves a lattice of stale pixels,
      // while a feature within the range keeps its colour
      let tol = (mx - mn) * 0.25 + vec3f(0.015);
      var hs = clamp(hr, mn - tol, mx + tol);
      if (stale && still) {
        // did the light under this pixel move since last frame? Its fresh neighbours now against the same
        // neighbours a frame ago: where they changed (caustics playing over a rock) the old value is wrong
        // and would show as a lattice, so the fresh neighbours' mean fills in; where they did not, history
        // is right and a thin feature keeps its colour
        var mh = vec3f(0.0); var mc = vec3f(0.0); var nc = 0.0;
        for (var k = 0; k < 4; k++) {
          let d = select(select(vec2i(1, 0), vec2i(-1, 0), k == 1), select(vec2i(0, 1), vec2i(0, -1), k == 3), k >= 2);
          let q = clamp(px + d, vec2i(0), res - 1);
          let cq = textureLoad(cur, q, 0);
          if (cq.a > 0.95) { continue; }
          mc += tm(cq.rgb); mh += tm(textureSampleLevel(hist, linSamp, uv + vec2f(d) / vec2f(res), 0.0).rgb); nc += 1.0;
        }
        let moved = smoothstep(0.006, 0.03, length(mc - mh) / max(nc, 1.0));
        hs = mix(hs, mu, moved);
      }
      col = select(mix(h, c0, wN), select(mix(h, mu, wN), select(hs, mu, other), still), stale);
      if (U.misc.w > 1.5 && U.misc.w < 2.5) { col = select(c0 * 0.5, vec3f(1.0, 0.0, 0.0), other); }
    }
  }
  if (U.misc.w > 2.5) { col = vec3f(fract(depth / 30.0), select(0.0, 1.0, depth > 4999.0), 0.0); }
  textureStore(outTex, px, vec4f(itm(col), depth));
}
`;

// ---------------------------------------------------------------- present + particles
// Veiling glow (bloom): the frame averaged down to quarter and sixteenth resolution and blurred, for the
// present pass to spread light into its surroundings. Under water this is the water's own small-angle
// forward scattering: every bright region (the sunlit surface above all) blooms into a soft haze that
// also lifts dark kelp seen against it, as in underwater photographs.
const bloomDown = /* wgsl */`
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var dst: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let ds = textureDimensions(dst);
  if (id.x >= ds.x || id.y >= ds.y) { return; }
  let ss = vec2f(textureDimensions(src));
  let uv = (vec2f(id.xy) * 4.0 + 2.0) / ss;   // centre of the 4x4 block: four bilinear taps average it
  var c = vec3f(0.0);
  for (var k = 0; k < 4; k++) {
    let d = vec2f(f32(k & 1) * 2.0 - 1.0, f32(k >> 1) * 2.0 - 1.0);
    c += textureSampleLevel(src, samp, uv + d / ss, 0.0).rgb;
  }
  // (glints are clamped so a single hot pixel can't flare)
  textureStore(dst, vec2i(id.xy), vec4f(min(c * 0.25, vec3f(32.0)), 1.0));
}
`;
const bloomBlur = (dx, dy) => /* wgsl */`
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let ds = vec2i(textureDimensions(dst));
  let p = vec2i(id.xy);
  if (p.x >= ds.x || p.y >= ds.y) { return; }
  var c = vec3f(0.0);
  var ws = 0.0;
  for (var k = -8; k <= 8; k++) {
    let w = exp(-f32(k * k) / 24.0);   // gaussian, sigma ~3.5 texels
    c += textureLoad(src, clamp(p + vec2i(${dx}, ${dy}) * k, vec2i(0), ds - 1), 0).rgb * w;
    ws += w;
  }
  textureStore(dst, p, vec4f(c / ws, 1.0));
}
`;
const bloomBlurH = bloomBlur(1, 0), bloomBlurV = bloomBlur(0, 1);

const present = /* wgsl */`
struct P { exposure: f32, scale: f32, frame: f32, uw: f32, look: f32, iso: f32, k1: f32, pad: f32, sunUV: vec2f, sunOn: f32, pad2: f32 };
@group(0) @binding(0) var hdr: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> PP: P;
@group(0) @binding(3) var bloomQ: texture_2d<f32>;
@group(0) @binding(4) var bloomS: texture_2d<f32>;
struct VO { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VO {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  var o: VO;
  o.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0);
  o.uv = vec2f(p.x, 1.0 - p.y);
  return o;
}
${toneLib}
fn hdrAt(uv: vec2f, ts: vec2f) -> vec3f {
  if (PP.scale > 1.25) {
    let o = 0.25 / ts * PP.scale;
    return 0.25 * (textureSampleLevel(hdr, samp, uv + vec2f(-o.x, -o.y), 0.0).rgb + textureSampleLevel(hdr, samp, uv + vec2f(o.x, -o.y), 0.0).rgb +
                   textureSampleLevel(hdr, samp, uv + vec2f(-o.x, o.y), 0.0).rgb + textureSampleLevel(hdr, samp, uv + vec2f(o.x, o.y), 0.0).rgb);
  }
  return textureSampleLevel(hdr, samp, uv, 0.0).rgb;
}
// integer hash (the xxHash avalanche): a sin hash degrades at large pixel coordinates and frame counts. The bits of s
// feed it rather than its integer part, since callers pass frame * 0.1 and a truncated s would hold one pattern for 10 frames
fn hashN(p: vec2f, s: f32) -> f32 {
  let q = vec2u(p);
  var h = (q.x * 1664525u) ^ (q.y * 1013904223u) ^ (bitcast<u32>(s) * 374761393u);
  h ^= h >> 15u;
  h *= 2246822519u;
  h ^= h >> 13u;
  h *= 3266489917u;
  h ^= h >> 16u;
  return f32(h) / 4294967296.0;
}
@fragment fn fs(i: VO) -> @location(0) vec4f {
  if (PP.pad2 > 0.0) { gSat = PP.pad2; }
  let ts = vec2f(textureDimensions(hdr));
  let photo = PP.look > 0.5 && PP.uw > -0.5;
  // the lens (PHOTOREAL_TRICKS.md try 8): a little barrel distortion (division model) and lateral chromatic
  // aberration, red and blue scaled out and in by r^2 from the frame centre
  var uv = i.uv;
  let asp = ts.x / ts.y;
  let dd = (i.uv - 0.5) * vec2f(asp, 1.0);
  let r2 = dot(dd, dd);
  var c = vec3f(0.0);
  if (photo) {
    // the corner maps onto the corner (a crop, not an overscan that would clamp-to-edge streaks in every corner)
    let rc2 = 0.25 * (asp * asp + 1.0);
    uv = 0.5 + (i.uv - 0.5) * (1.0 + PP.k1 * rc2) / (1.0 + PP.k1 * r2);
    let ca = 0.0012 * r2;
    c = vec3f(hdrAt(0.5 + (uv - 0.5) * (1.0 + ca), ts).r, hdrAt(uv, ts).g, hdrAt(0.5 + (uv - 0.5) * (1.0 - ca), ts).b);
  } else {
    c = hdrAt(uv, ts);
  }
  // asset inspection (uw < 0): nothing added at all: no bloom, glow, vignette or grain, neutral white balance
  if (PP.uw < -0.5) { return vec4f(tonemap(c * PP.exposure / WB), 1.0); }
  // veiling glow: a share of the light spreads over a wide area (quarter and sixteenth resolution
  // blurs); strong under water (the water scatters it), faint in air (the lens)
  let blQ = textureSampleLevel(bloomQ, samp, uv, 0.0).rgb; let blS = textureSampleLevel(bloomS, samp, uv, 0.0).rgb;
  let bl = blQ * 0.4 + blS * 0.6;
  c = mix(c, bl, mix(0.022, 0.28, PP.uw));
  if (photo) {
    // the lens again (try 5): halation, the brightest light bleeding red-orange a little wider than the bloom,
    // and a veiling floor so the blacks never reach zero
    let ex = PP.exposure * EXPO_K;
    let hot = max(blS * ex - vec3f(0.8), vec3f(0.0));
    c += hot * vec3f(1.0, 0.35, 0.0) * 0.06 / ex;
    c += blS * 0.012;
    // the sun in frame: what a real lens does with a source thousands of times brighter than the sky.
    // Its strength is what actually reached the sensor there (the blurred frame), so a cloud in front of the sun or a rock
    // puts it out by itself. Starburst from a seven-blade aperture, then the ghosts strung along the line through the centre
    if (PP.sunOn > 0.0) {
      let sd = (uv - PP.sunUV) * vec2f(asp, 1.0);
      let sr = length(sd);
      let I = min(textureSampleLevel(bloomS, samp, PP.sunUV, 0.0).rgb * ex, vec3f(22.0)) * PP.sunOn;
      let I0 = max(max(I.r, I.g), I.b);
      if (I0 > 0.25) {
        let tint = I / max(I0, 1e-3);
        let th = atan2(sd.y, sd.x);
        let sb = pow(abs(cos(th * 3.5 + 0.4)), 60.0) + 0.6 * pow(abs(cos(th * 3.5 + 1.97)), 90.0);
        let glare = (0.042 / (sr * sr * 34.0 + 0.04) + sb * exp(-sr * 8.5) * 0.14) * smoothstep(0.25, 1.4, I0);
        var ghost = vec3f(0.0);
        let cen = vec2f(0.5);
        let dirS = (PP.sunUV - cen) * vec2f(asp, 1.0);
        for (var k = 0; k < 5; k++) {
          let fk = f32(k);
          let s = array<f32, 5>(-0.42, -0.78, -1.15, 0.38, -1.62)[k];
          let rad = array<f32, 5>(0.018, 0.045, 0.075, 0.012, 0.13)[k];
          let pc = dirS * s;
          let dg = length((uv - cen) * vec2f(asp, 1.0) - pc);
          let e = smoothstep(rad, rad * 0.82, dg) * (0.55 + 0.45 * smoothstep(rad * 0.4, rad, dg));
          let gc = array<vec3f, 5>(vec3f(0.3, 0.8, 0.55), vec3f(0.85, 0.5, 0.25), vec3f(0.35, 0.5, 0.9), vec3f(0.9, 0.75, 0.35), vec3f(0.6, 0.35, 0.65))[k];
          ghost += gc * e * (0.0042 - fk * 0.0005);
        }
        c += (tint * glare + ghost * smoothstep(0.5, 3.0, I0) * tint) / ex;
      }
    }
    // cos^4 vignette of a ~28 mm-equivalent lens, in linear
    let v = 1.0 / (1.0 + 0.36 * r2);
    c *= v * v;
  } else {
    c *= 1.0 - r2 * 0.25;
  }
  var ex2 = c * PP.exposure * camWB(PP.uw);
  if (photo) {
    // sensor noise (try 9): shot noise with the square root of the signal plus read noise, both growing with ISO,
    // added in linear before the curve; a fresh hash per frame
    let g = PP.iso / 100.0;
    let n1 = hashN(i.pos.xy, PP.frame * 0.37) - 0.5; let n2 = hashN(i.pos.xy + 17.0, PP.frame * 0.53 + 3.0) - 0.5;
    let L = max(dot(ex2, vec3f(0.3, 0.59, 0.11)) * EXPO_K, 0.0);
    let shot = sqrt(L * 0.00022 * g) * n1 * 2.4;
    let rdn = 0.00022 * g * n2 * 2.4;
    ex2 = max(ex2 + vec3f(shot + rdn) / EXPO_K * vec3f(1.0, 0.9, 1.15), vec3f(0.0));
  }
  let m = select(tonemap(ex2), tonemapPhoto(ex2), photo);
  // output dither (try 30): triangular, +/- 1/255, so the sky's gradients never step
  let n = hashN(i.pos.xy, PP.frame * 0.1) + hashN(i.pos.xy + 5.0, PP.frame * 0.1 + 1.0) - 1.0;
  return vec4f(m + n / 255.0, 1.0);
}
`;

// ------------------------------------------------------------------ the sky
// The atmosphere is computed, not painted: Hillaire 2020's lookup tables, in six wavelengths (two rgba textures of
// three) because at sunset the optical depths are large and an average over a wide band is wrong. All the sky's
// colours come from these tables. Radiance is per unit solar irradiance; the kernels that draw multiply by AU.sunL.w.
// See reports/La Jolla sunset rendering physics.md.
const atmLib = /* wgsl */`
struct AU {
  sunL: vec4f,   // unit vector to the sun, raised 0.6 degrees (the refraction that lowers the Earth's shadow); w: radiance scale
  mie: vec4f,    // aerosol optical depth at 500 nm, Angstrom exponent, g, single-scattering albedo
  mie2: vec4f,   // mixed-layer top km, free-troposphere scale km, share in the mixed layer, stratospheric optical depth
  smoke: vec4f,  // smoke layer: optical depth at 550 nm, height km, half thickness km, single-scattering albedo
  oz: vec4f,     // ozone column / 300 DU, ground albedo, city glow, twilight floor scale
  low: vec4f,    // low cloud: cover, base km, top km, optical depth
  mid: vec4f,    // middle cloud: cover, height km, optical depth, smoothness (0 altocumulus cells .. 1 altostratus sheet)
  high: vec4f,   // high cloud: cover, height km, optical depth, streak angle radians
  wind: vec4f,   // layer drift km x, z; low deck's sunward edge km (0: none); cloud time s
  tw: vec4f,     // the measured twilight zenith radiance, rgb (zero until the sun is 5 degrees down); w: solar depression deg
  seed: vec4f,   // today's offsets into the cloud maps
  misc: vec4f,   // solar glow of the moon, milky way, star scale, sharpness of the sun (0 sun disc off)
};
struct BU { lam: vec4f, ray: vec4f, oz: vec4f, pad: vec4f };   // wavelength um, Rayleigh and ozone at their peak, 1/km
const R0: f32 = 6360.0;
const RT: f32 = 6480.0;
fn tMap(r: f32, mu: f32) -> vec2f {
  let H = sqrt(RT * RT - R0 * R0);
  let rho = sqrt(max(r * r - R0 * R0, 0.0));
  let dsc = r * r * (mu * mu - 1.0) + RT * RT;
  let d = max(0.0, -r * mu + sqrt(max(dsc, 0.0)));
  let dmin = RT - r; let dmax = rho + H;
  return vec2f((d - dmin) / max(dmax - dmin, 1e-3), rho / H);
}
fn hgP(c: f32, g: f32) -> f32 { let g2 = g * g; return (1.0 - g2) / (12.566371 * pow(max(1.0 + g2 - 2.0 * g * c, 1e-4), 1.5)); }
fn rayP(c: f32) -> f32 { return 0.0596831 * (1.0 + c * c); }
`;
// everything that needs one band of the medium
const atmBand = /* wgsl */`
struct Med { ray: vec3f, mie: vec3f, ext: vec3f };
fn medium(h0: f32) -> Med {
  let h = max(h0, 0.0);
  var o: Med;
  o.ray = B.ray.xyz * exp(-h / 8.0);
  let l = B.lam.xyz;
  let zi = A.mie2.x; let Hf = A.mie2.y; let sh = A.mie2.z;
  let prof = sh * (1.0 - smoothstep(zi * 0.8, zi * 1.2, h)) / zi + (1.0 - sh) * exp(-h / Hf) / Hf;
  let tr = A.mie.x * pow(l / 0.5, vec3f(-A.mie.y)) * prof;
  let sd = (h - 20.0) / 3.5;
  let st = A.mie2.w * pow(l / 0.55, vec3f(-1.2)) * exp(-sd * sd) / 6.2;
  let kd = (h - A.smoke.y) / max(A.smoke.z, 0.1);
  let sm = A.smoke.x * pow(l / 0.55, vec3f(-1.6)) * exp(-kd * kd) / (max(A.smoke.z, 0.1) * 1.772);
  o.mie = tr * A.mie.w + st + sm * A.smoke.w;
  let ozo = B.oz.xyz * A.oz.x * max(1.0 - abs(h - 25.0) / 15.0, 0.0);
  o.ext = o.ray + tr + st + sm + ozo;
  return o;
}
fn rayShell(r: f32, mu: f32, rad: f32) -> f32 {   // distance to the sphere of radius rad, from inside, or -1
  let b = r * mu; let dsc = b * b - r * r + rad * rad;
  if (dsc < 0.0) { return -1.0; }
  return -b + sqrt(dsc);
}
fn rayGround(r: f32, mu: f32) -> f32 { let b = r * mu; return -b - sqrt(max(b * b - r * r + R0 * R0, 0.0)); }
fn hitsGround(r: f32, mu: f32) -> bool {
  return mu < 0.0 && r * r * (mu * mu - 1.0) + R0 * R0 >= 0.0;
}
`;
const atmTrans = atmLib + /* wgsl */`
@group(0) @binding(0) var<uniform> A: AU;
@group(0) @binding(1) var<uniform> B: BU;
@group(0) @binding(2) var out: texture_storage_2d<rgba16float, write>;
` + atmBand + /* wgsl */`
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= 256u || id.y >= 64u) { return; }
  let x = (f32(id.x) + 0.5) / 256.0; let y = (f32(id.y) + 0.5) / 64.0;
  let H = sqrt(RT * RT - R0 * R0);
  let rho = H * y;
  let r = sqrt(rho * rho + R0 * R0);
  let dmin = RT - r; let dmax = rho + H;
  let d = dmin + x * (dmax - dmin);
  let mu = clamp(select((H * H - rho * rho - d * d) / (2.0 * r * d), 1.0, d < 1e-3), -1.0, 1.0);
  var tau = vec3f(0.0);
  // squared spacing: the mixed layer is a few hundred metres thick, and equal steps along 120 km of ray stepped over it
  let n = 64;
  for (var i = 0; i < n; i++) {
    let xs = (f32(i) + 0.5) / f32(n);
    let t = xs * xs * d;
    let rr = sqrt(r * r + t * t + 2.0 * r * t * mu);
    tau += medium(rr - R0).ext * 2.0 * xs / f32(n) * d;
  }
  textureStore(out, vec2i(id.xy), vec4f(exp(-tau), 1.0));
}
`;
// Second order and beyond, Hillaire's approximation: Psi = L2 / (1 - fms). x spends its texels near the horizon
// (twilight spans a few degrees), y near the ground
const atmMS = atmLib + /* wgsl */`
@group(0) @binding(0) var<uniform> A: AU;
@group(0) @binding(1) var<uniform> B: BU;
@group(0) @binding(2) var tT: texture_2d<f32>;
@group(0) @binding(3) var ls: sampler;
@group(0) @binding(4) var out: texture_storage_2d<rgba16float, write>;
` + atmBand + /* wgsl */`
fn T(r: f32, mu: f32) -> vec3f { return textureSampleLevel(tT, ls, tMap(r, mu), 0.0).rgb; }
fn sunVis(r: f32, mu: f32) -> f32 { let m = sqrt(max(1.0 - R0 * R0 / (r * r), 0.0)); return smoothstep(-m - 0.004, -m + 0.004, mu); }
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= 64u || id.y >= 64u) { return; }
  let sx = (f32(id.x) + 0.5) / 64.0 * 2.0 - 1.0;
  let mus = sign(sx) * sx * sx;
  let yy = (f32(id.y) + 0.5) / 64.0;
  let r = R0 + (RT - R0) * yy * yy + 0.01;
  let Ls = vec2f(sqrt(max(1.0 - mus * mus, 0.0)), mus);
  var L2 = vec3f(0.0); var fms = vec3f(0.0);
  let ND = 8;
  for (var a = 0; a < ND; a++) { for (var b = 0; b < ND; b++) {
    let cu = 1.0 - 2.0 * (f32(a) + 0.5) / f32(ND);
    let ph = 6.283185 * (f32(b) + 0.5) / f32(ND);
    let su = sqrt(max(1.0 - cu * cu, 0.0));
    let dir = vec3f(su * cos(ph), cu, su * sin(ph));
    let gnd = hitsGround(r, cu);
    let tMax = select(rayShell(r, cu, RT), rayGround(r, cu), gnd);
    if (tMax <= 0.0) { continue; }
    var tau = vec3f(0.0); var Li = vec3f(0.0); var Lf = vec3f(0.0);
    let n = 20;
    for (var i = 0; i < n; i++) {
      let xs = (f32(i) + 0.5) / f32(n);
      let t = xs * xs * tMax; let dt = 2.0 * xs / f32(n) * tMax;
      let P = vec3f(0.0, r, 0.0) + dir * t;
      let rr = length(P);
      let m = medium(rr - R0);
      let scat = m.ray + m.mie;
      let Tv = exp(-tau - m.ext * dt * 0.5);
      let mu2 = dot(P, vec3f(Ls.x, Ls.y, 0.0)) / rr;
      // isotropic phase here, as the approximation does: the table is direction-averaged
      Li += Tv * scat * 0.0795775 * T(rr, mu2) * sunVis(rr, mu2) * dt;
      Lf += Tv * scat * dt;
      tau += m.ext * dt;
    }
    if (gnd) {
      let P = vec3f(0.0, r, 0.0) + dir * tMax;
      let up = normalize(P);
      let mu2 = dot(up, vec3f(Ls.x, Ls.y, 0.0));
      Li += exp(-tau) * A.oz.y * 0.31831 * max(mu2, 0.0) * T(R0 + 0.01, mu2);
    }
    L2 += Li; fms += Lf * 0.0795775;
  } }
  let w = 1.0 / f32(ND * ND);
  L2 *= w * 12.566371 * 0.0795775; fms *= w * 12.566371;
  textureStore(out, vec2i(id.xy), vec4f(L2 / max(vec3f(1.0) - fms, vec3f(0.01)), 1.0));
}
`;
// The sky as seen from the beach, one band set: azimuth from the sun 0..180 degrees across, elevation down, with most
// of the rows near the horizon. The march is split where the ray enters and leaves the Earth's shadow, so the Belt of
// Venus has a clean edge with no extra samples; in the shadow only the multiple-scattered light remains.
const atmView = atmLib + /* wgsl */`
@group(0) @binding(0) var<uniform> A: AU;
@group(0) @binding(1) var<uniform> B: BU;
@group(0) @binding(2) var tT: texture_2d<f32>;
@group(0) @binding(3) var tM: texture_2d<f32>;
@group(0) @binding(4) var ls: sampler;
@group(0) @binding(5) var out: texture_storage_2d<rgba16float, write>;
` + atmBand + /* wgsl */`
fn T(r: f32, mu: f32) -> vec3f { return textureSampleLevel(tT, ls, tMap(r, mu), 0.0).rgb; }
fn Psi(r: f32, mu: f32) -> vec3f {
  let s = sign(mu) * sqrt(abs(mu));
  let y = sqrt(clamp((r - R0) / (RT - R0), 0.0, 1.0));
  return textureSampleLevel(tM, ls, vec2f(s * 0.5 + 0.5, y), 0.0).rgb;
}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= 256u || id.y >= 128u) { return; }
  let u = (f32(id.x) + 0.5) / 256.0; let v = (f32(id.y) + 0.5) / 128.0;
  let az = u * 3.1415927;
  let s = v * 2.0 - 1.0;
  let el = sign(s) * s * s * 1.5707963;
  let sy = A.sunL.y;
  let Lv = vec3f(sqrt(max(1.0 - sy * sy, 0.0)), sy, 0.0);
  let d = vec3f(cos(el) * cos(az), sin(el), cos(el) * sin(az));
  let r = R0 + 0.005;
  let o = vec3f(0.0, r, 0.0);
  let gnd = hitsGround(r, d.y);
  let tMax = select(rayShell(r, d.y, RT), rayGround(r, d.y), gnd);
  // the shadow cylinder, axis through the Earth's centre along the sun
  var t0 = 1e9; var t1 = -1e9;
  let op = o - Lv * dot(o, Lv); let dp = d - Lv * dot(d, Lv);
  let qa = dot(dp, dp); let qb = dot(op, dp); let qc = dot(op, op) - R0 * R0;
  let dsc = qb * qb - qa * qc;
  if (dsc > 0.0 && qa > 1e-7) {
    let rt = sqrt(dsc);
    t0 = (-qb - rt) / qa; t1 = (-qb + rt) / qa;
    // only the half of the cylinder behind the Earth shades anything
    if (dot(o + d * max(t0, 0.0), Lv) > 0.0 && dot(o + d * t1, Lv) > 0.0) { t0 = 1e9; t1 = -1e9; }
  }
  let a0 = clamp(t0, 0.0, tMax); let a1 = clamp(t1, 0.0, tMax);
  // lit [0, a0], shadow [a0, a1], lit [a1, tMax]
  var edges = array<f32, 4>(0.0, a0, a1, tMax);
  if (t1 < t0) { edges = array<f32, 4>(0.0, tMax, tMax, tMax); }
  let lenLit = max(edges[1] - edges[0], 0.0) + max(edges[3] - edges[2], 0.0);
  var counts = array<i32, 3>(0, 0, 0);
  counts[0] = select(0, max(6, i32(30.0 * (edges[1] - edges[0]) / max(lenLit, 1e-3))), edges[1] - edges[0] > 1e-3);
  counts[1] = select(0, 8, edges[2] - edges[1] > 1e-3);
  counts[2] = select(0, max(6, i32(30.0 * (edges[3] - edges[2]) / max(lenLit, 1e-3))), edges[3] - edges[2] > 1e-3);
  let c = dot(d, Lv);
  let pR = rayP(c); let pM = hgP(c, A.mie.z);
  var tau = vec3f(0.0); var Lin = vec3f(0.0);
  for (var sg = 0; sg < 3; sg++) {
    let n = counts[sg];
    if (n == 0) { continue; }
    let a = edges[sg]; let b = edges[sg + 1];
    var tp = a;
    for (var i = 0; i < n; i++) {
      let f = (f32(i) + 1.0) / f32(n);
      let te = a + (b - a) * f * f;
      let dt = te - tp;
      let tm = tp + dt * 0.5;
      let P = o + d * tm;
      let rr = length(P);
      let m = medium(rr - R0);
      let mus = dot(P, Lv) / rr;
      var S = (m.ray + m.mie) * Psi(rr, mus);
      if (sg != 1) { S += (m.ray * pR + m.mie * pM) * T(rr, mus); }
      let e = m.ext;
      let Tr = exp(-tau);
      let od = exp(-e * dt);
      Lin += Tr * S * (vec3f(1.0) - od) / max(e, vec3f(1e-6));
      tau += e * dt;
      tp = te;
    }
  }
  textureStore(out, vec2i(id.xy), vec4f(Lin, 1.0));
}
`;
// six bands to linear sRGB: CIE matching functions (Wyman 2013 fit) over the solar spectrum, balanced so sunlight
// above the atmosphere is white (a camera on a daylight balance)
const SIX = /* wgsl */`
fn six(a: vec3f, b: vec3f) -> vec3f {
  return vec3f(0.06722 * a.x - 0.17109 * a.y - 0.25053 * a.z + 0.25919 * b.x + 0.93878 * b.y + 0.15643 * b.z,
               -0.08333 * a.x + 0.16385 * a.y + 0.53579 * a.z + 0.36683 * b.x + 0.03029 * b.y - 0.01344 * b.z,
               0.79843 * a.x + 0.31922 * a.y - 0.03829 * a.z - 0.0519 * b.x - 0.02556 * b.y - 0.0019 * b.z);
}
`;
const atmSix = SIX + /* wgsl */`
@group(0) @binding(0) var a: texture_2d<f32>;
@group(0) @binding(1) var b: texture_2d<f32>;
@group(0) @binding(2) var out: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let dim = textureDimensions(out);
  if (id.x >= dim.x || id.y >= dim.y) { return; }
  let c = six(textureLoad(a, vec2i(id.xy), 0).rgb, textureLoad(b, vec2i(id.xy), 0).rgb);
  textureStore(out, vec2i(id.xy), vec4f(max(c, vec3f(0.0)), 1.0));
}
`;
// The tiling cloud maps, baked once at startup. r: billowed fBm (low cloud), g: packed cells (altocumulus,
// cirrocumulus), b: stretched fibres (cirrus), a: fine detail. Periodic so the sky never shows a seam.
const cloudTileBake = /* wgsl */`
@group(0) @binding(0) var out: texture_storage_2d<rgba16float, write>;
fn h2(p: vec2i, per: vec2i) -> f32 {
  let q = vec2u(vec2i((p.x % per.x + per.x) % per.x, (p.y % per.y + per.y) % per.y));
  var h = (q.x * 1664525u) ^ (q.y * 1013904223u);
  h ^= h >> 15u; h *= 2246822519u; h ^= h >> 13u; h *= 3266489917u; h ^= h >> 16u;
  return f32(h) / 4294967296.0;
}
fn vn(p: vec2f, per: vec2i) -> f32 {
  let i = vec2i(floor(p)); let f = fract(p); let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  return mix(mix(h2(i, per), h2(i + vec2i(1, 0), per), u.x), mix(h2(i + vec2i(0, 1), per), h2(i + vec2i(1, 1), per), u.x), u.y);
}
fn wor(p: vec2f, per0: i32) -> f32 {
  let per = vec2i(per0, per0);
  let i = vec2i(floor(p)); let f = fract(p); var d = 9.0;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let c = i + vec2i(x, y);
    let o = vec2f(h2(c + vec2i(101, 7), per), h2(c + vec2i(13, 211), per));
    let q = vec2f(f32(x), f32(y)) + o - f;
    d = min(d, dot(q, q));
  } }
  return sqrt(d);
}
fn fbm(uv: vec2f, base: i32, oct: i32, ridge: bool) -> f32 {
  var a = 0.5; var s = 0.0; var w = 0.0; var per = base;
  for (var i = 0; i < oct; i++) {
    var n = vn(uv * f32(per) + f32(i) * 3.7, vec2i(per, per));
    if (ridge) { n = 1.0 - abs(2.0 * n - 1.0); }
    s += a * n; w += a; a *= 0.55; per *= 2;
  }
  return s / w;
}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let dim = textureDimensions(out);
  if (id.x >= dim.x || id.y >= dim.y) { return; }
  let uv = (vec2f(id.xy) + 0.5) / vec2f(dim);
  let warp = vec2f(fbm(uv, 4, 3, false), fbm(uv + 0.37, 4, 3, false)) - 0.5;
  let low = 0.65 * fbm(uv + warp * 0.08, 8, 6, false) + 0.35 * (1.0 - wor(uv * 12.0 + warp * 1.2, 12) * 0.9);
  // packed cells: a cell lattice broken by larger-scale waves, as altocumulus rolls are
  let wv = fbm(uv, 6, 3, false);
  let cell = 1.0 - smoothstep(0.1, 0.72, wor(uv * 48.0 + warp * 10.0, 48));
  let cells = cell * (0.55 + 0.75 * wv) * (0.75 + 0.25 * fbm(uv, 96, 3, false));
  // fibres: fBm far finer across than along, sheared by the warp so they comb and curl
  var fb = 0.0; var am = 0.5; var ps = 4; var wt = 0.0;
  for (var i = 0; i < 6; i++) {
    let q = (uv + warp * 0.12) * vec2f(f32(ps), f32(ps * 16));
    fb += am * vn(q + f32(i) * 2.3, vec2i(ps, ps * 16));
    wt += am; am *= 0.6; ps *= 2;
    if (ps > 128) { break; }
  }
  fb /= wt;
  let det = fbm(uv + warp * 0.05, 64, 3, true);
  textureStore(out, vec2i(id.xy), vec4f(low, cells, fb, det));
}
`;
// What the sky pass and the sky map share.
const skyLib = common + atmLib + /* wgsl */`
@group(0) @binding(0) var<uniform> R: RU;
@group(0) @binding(1) var<uniform> A: AU;
@group(0) @binding(2) var tSun: texture_2d<f32>;    // sunlight reaching radius r at cos(zenith) mu, linear sRGB
@group(0) @binding(3) var tSky: texture_2d<f32>;    // the sky from the beach, linear sRGB
@group(0) @binding(4) var tile: texture_2d<f32>;
@group(0) @binding(5) var ls: sampler;
@group(0) @binding(6) var rs: sampler;
${fogLib}
var<private> gPix: f32 = 0.0;
var<private> gJit: f32 = 0.5;
fn sunRGB(r: f32, mu: f32) -> vec3f { return textureSampleLevel(tSun, ls, tMap(r, mu), 0.0).rgb; }
fn sunTo(P: vec3f) -> vec3f {   // P from the planet's centre, km
  let r = length(P);
  let mu = dot(P, A.sunL.xyz) / r;
  let m = sqrt(max(1.0 - R0 * R0 / (r * r), 0.0));
  return sunRGB(r, mu) * smoothstep(-m - 0.0035, -m + 0.0035, mu);
}
fn skyS(rd: vec3f) -> vec3f {
  let e = asin(clamp(rd.y, -1.0, 1.0)) / 1.5707963;
  var v = 0.5 + 0.5 * sign(e) * sqrt(abs(e));
  if (rd.y >= 0.0) { v = max(v, 0.5 + 0.75 / 128.0); }
  let lh = normalize(vec2f(A.sunL.x, A.sunL.z) + vec2f(1e-6, 0.0));
  let rh = normalize(rd.xz + vec2f(1e-6, 0.0));
  let u = acos(clamp(dot(lh, rh), -1.0, 1.0)) / 3.1415927;
  let c0 = textureSampleLevel(tSky, ls, vec2f(u, v), 0.0).rgb * A.sunL.w;
  let dayT = smoothstep(0.1, 0.5, A.sunL.y) * smoothstep(-0.02, 0.35, rd.y);
  return c0 * mix(vec3f(1.0), vec3f(0.58, 0.9, 1.5), dayT);
}
fn airm(c: f32) -> f32 {
  let cc = clamp(c, 0.0, 1.0);
  let zd = acos(cc) * 57.2958;
  return 1.0 / (cc + 0.15 * pow(max(93.885 - zd, 0.01), -1.253));
}
// the deep twilight and the night: measured zenith curves where the single-scattering tables run out of sunlit air,
// the airglow and starlight background, and the city's glow on the land side and to the south
fn nightSky(rd: vec3f) -> vec3f {
  let y = max(rd.y, 0.0);
  let hz = pow(1.0 - y, 3.0);
  let toSun = 0.5 + 0.5 * dot(normalize(rd.xz + vec2f(1e-5, 0.0)), normalize(A.sunL.xz + vec2f(1e-5, 0.0)));
  let zen = textureSampleLevel(tSky, ls, vec2f(0.5, 0.996), 0.0).rgb * A.sunL.w;
  var c = max(A.tw.rgb - zen, vec3f(0.0)) * (1.0 + hz * (0.4 + 3.2 * toSun * toSun));
  c += vec3f(0.00013, 0.0002, 0.00034) * (1.0 + 2.2 * hz);
  // light pollution: scattered upward over the city, inland (+z) and south (-x), strongest low on the horizon
  let toCity = max(dot(normalize(rd.xz + vec2f(1e-5, 0.0)), vec2f(-0.5, 0.866)), 0.0);
  c += A.oz.z * vec3f(0.0045, 0.0029, 0.0018) * exp(-y * 6.0) * (0.25 + 1.3 * toCity * toCity);
  // moonlit air
  c += A.misc.x * vec3f(0.0023, 0.0042, 0.0084) * (1.0 + hz);
  return c;
}
// stars by magnitude: N grows about 3.2 times per magnitude, so most are faint; colour from a B-V spread
fn stars(rd: vec3f, trans: f32) -> vec3f {
  if (rd.y < 0.0 || A.misc.z <= 0.0) { return vec3f(0.0); }
  let p = rd.xz * sqrt(2.0 / (1.0 + rd.y));
  var s = vec3f(0.0);
  for (var lv = 0; lv < 2; lv++) {
    let gs = select(420.0, 130.0, lv == 1);
    let ci = vec2i(floor(p * gs));
    let h = hash2i(ci + vec2i(lv * 977, 13));
    if (h < select(0.93, 0.97, lv == 1)) { continue; }
    let ctr = (vec2f(ci) + 0.3 + vec2f(hash2i(ci + vec2i(17, 5 + lv)), hash2i(ci + vec2i(3, 29 + lv))) * 0.4) / gs;
    let r2 = dot(ctr, ctr);
    let sd = vec3f(ctr.x, 0.0, ctr.y) * sqrt(max(1.0 - r2 * 0.25, 0.0)) + vec3f(0.0, 1.0 - r2 * 0.5, 0.0);
    let dist = length(rd - sd);
    let sz = max(gPix * 0.9, 0.00035);
    let u = hash2i(ci + vec2i(41, 73 + lv));
    let mag = select(5.9 - 2.4 * pow(u, 3.0), 4.6 - 5.4 * pow(u, 5.0), lv == 1);
    let b = pow(10.0, -0.4 * (mag - 4.5)) * 0.012 * exp(-dist * dist / (sz * sz));
    let t = hash2i(ci + vec2i(91, 11 + lv));
    let col = mix(vec3f(1.0, 0.72, 0.45), vec3f(0.72, 0.84, 1.0), smoothstep(0.1, 0.8, t));
    s += col * b;
  }
  return s * A.misc.z * exp(-0.25 * (airm(rd.y) - 1.0)) * trans;
}
// the Milky Way, a soft great circle with a brighter centre low in the south in summer
fn milky(rd: vec3f) -> vec3f {
  if (rd.y < 0.0 || A.misc.y <= 0.0) { return vec3f(0.0); }
  let n = normalize(vec3f(0.62, 0.42, -0.66));
  let b = dot(rd, n);
  let ax = normalize(vec3f(0.75, 0.0, 0.66));
  let c = 0.5 + 0.5 * dot(normalize(rd - n * b), ax);
  let q = rd.xz / (rd.y + 0.6) * 5.0;
  let cl = vnoise2(q * 1.5) * 0.5 + vnoise2(q * 3.3 + 3.0) * 0.3 + vnoise2(q * 7.1 + 9.0) * 0.2;
  let band = exp(-b * b * 55.0) * (0.35 + 1.3 * c * c * c) * smoothstep(0.25, 0.75, cl + 0.15);
  return vec3f(0.0075, 0.0068, 0.0062) * band * A.misc.y * exp(-0.25 * (airm(rd.y) - 1.0));
}
// the sun's disc: flattened by refraction (Bennett: 1.2 at the horizon), limb darkened, reddened along the ray.
// Above the sensor's range anyway, so it is held to what the bloom can carry
fn sunDiscAt(rd: vec3f) -> vec3f {
  if (A.misc.w <= 0.0) { return vec3f(0.0); }
  let St = R.sunTrue.xyz;
  let ha = asin(clamp(rd.y, -1.0, 1.0)) * 57.29578;
  if (ha < -1.0) { return vec3f(0.0); }
  let bn = 1.0 / tan((ha + 7.31 / (ha + 4.4)) * 0.0174533) / 60.0;
  let h = (ha - bn) * 0.0174533;
  let rh = normalize(rd.xz + vec2f(1e-6, 0.0));
  let tr = vec3f(rh.x * cos(h), sin(h), rh.y * cos(h));
  let c = dot(tr, St);
  let rad = 0.00465;
  let d2 = 1.0 - c;
  let lim = rad * rad * 0.5;
  if (d2 > lim * 1.3) { return vec3f(0.0); }
  let q = clamp(1.0 - d2 / lim, 0.0, 1.0);
  let dark = 0.42 + 0.58 * sqrt(q);
  let col = sunRGB(R0 + 0.005, rd.y) * smoothstep(0.0, 0.08, q);
  return min(col * dark * 14700.0 * A.sunL.w, vec3f(1600.0)) * step(0.0, rd.y + 0.0002);
}
// the moon's disc
fn moonDisc(rd: vec3f) -> vec3f {
  let c = dot(rd, R.moonDir.xyz);
  if (c < 0.99998 || R.moonDir.y < -0.02) { return vec3f(0.0); }
  let q = smoothstep(0.999984, 0.999990, c);
  let p = rd - R.moonDir.xyz * c;
  let tex = 0.72 + 0.28 * vnoise2(p.xz * 900.0) ;
  let lit = R.moonDir.w;
  return vec3f(1.0, 0.97, 0.92) * q * tex * lit * 0.9 * exp(-0.25 * (airm(rd.y) - 1.0));
}
fn shellT(h: f32, rdY: f32) -> f32 {   // distance along a ray from the beach to the shell at height h km
  let r = R0 + 0.005; let rad = R0 + h; let b = r * rdY;
  return -b + sqrt(max(b * b - r * r + rad * rad, 0.0));
}
fn planetUp(x: f32, y: f32, z: f32) -> vec3f { return vec3f(x, R0 + y, z); }
fn lodFor(fp: f32, km: f32) -> f32 { return clamp(log2(max(fp / (km / 1024.0), 1e-3)), 0.0, 8.0); }
const TK_LOW: f32 = 18.0;
const TK_MID: f32 = 30.0;
const TK_HIGH: f32 = 70.0;
fn turnH(p: vec2f) -> vec2f { let a = A.high.w; let c = cos(a); let s = sin(a); return vec2f(c * p.x - s * p.y, s * p.x + c * p.y); }
// each layer's optical depth over a ground point (km from the camera)
fn lowEdge(xz: vec2f) -> f32 {
  if (A.wind.z <= 0.0) { return 1.0; }
  let w = dot(xz, normalize(A.sunL.xz + vec2f(1e-5, 0.0)));
  return 1.0 - smoothstep(A.wind.z * 0.8, A.wind.z, w);
}
fn lowCov(xz: vec2f, lod: f32) -> f32 {
  let uv = (xz - A.wind.xy) / TK_LOW + A.seed.xy;
  let t = textureSampleLevel(tile, rs, uv, lod);
  let big = textureSampleLevel(tile, rs, uv * 0.17 + 0.31, min(lod, 6.0)).r;
  let t2 = textureSampleLevel(tile, rs, vec2f(0.8 * uv.x - 0.6 * uv.y, 0.6 * uv.x + 0.8 * uv.y) * 2.6 + 0.19, min(lod + 1.0, 8.0));
  let v = t.r * 0.52 + big * 0.28 + t2.r * 0.2;
  let cv = A.low.x * lowEdge(xz);
  let th = mix(0.72, 0.16, cv);
  return smoothstep(th, th + 0.2, v);
}
fn midTau(xz: vec2f, lod: f32) -> f32 {
  if (A.mid.x <= 0.0) { return 0.0; }
  let uv = (xz - A.wind.xy * 1.6) / TK_MID + A.seed.zw;
  let t = textureSampleLevel(tile, rs, uv, lod);
  let big = textureSampleLevel(tile, rs, uv * 0.11 + 0.17, min(lod, 6.0));
  let th = mix(0.78, 0.2, A.mid.x);
  let patch0 = smoothstep(th, th + 0.2, big.r + (t.r - 0.5) * 0.3);
  let cell = mix(smoothstep(0.02, 0.75, t.g * (0.55 + 0.9 * t.a) + (big.a - 0.5) * 0.3), 0.55 + 0.45 * t.r, A.mid.w);
  return A.mid.z * patch0 * cell;
}
fn highTau(xz: vec2f, lod: f32) -> f32 {
  if (A.high.x <= 0.0) { return 0.0; }
  let uv = turnH((xz - A.wind.xy * 3.0) / TK_HIGH) + A.seed.yx;
  // the wind at that height combs the fibres, but shear hooks and fans them: warp at two scales, fibres at two scales and angles
  let w0 = textureSampleLevel(tile, rs, uv * 0.31 + 0.13, min(lod, 6.0));
  let w1 = textureSampleLevel(tile, rs, uv * 1.7 + 0.41, min(lod + 1.0, 8.0));
  let q = uv + (w0.ra - 0.5) * 0.05 + (w1.ar - 0.5) * 0.012;
  let f1 = textureSampleLevel(tile, rs, q, lod).b;
  let f2 = textureSampleLevel(tile, rs, vec2f(0.966 * q.x - 0.259 * q.y, 0.259 * q.x + 0.966 * q.y) * 2.3 + 0.27, min(lod + 1.0, 8.0)).b;
  let f = f1 * 0.62 + f2 * 0.38;
  let big = textureSampleLevel(tile, rs, uv * 0.19 + 0.71, min(lod, 6.0));
  let th = mix(0.74, 0.22, A.high.x);
  let patch0 = smoothstep(th, th + 0.26, big.r + (w1.a - 0.5) * 0.12);
  // fibres break into tufts rather than running on for ever
  let tuft = textureSampleLevel(tile, rs, q * 7.3 + 0.61, min(lod + 2.0, 8.0)).a;
  let fib = smoothstep(0.4, 0.82, f + (w0.a - 0.5) * 0.15) * smoothstep(0.15, 0.6, tuft + 0.18);
  return A.high.z * patch0 * (0.08 + 1.35 * fib * fib);
}
// sunlight on P after the layers it passes on the way: a straight ray toward the raised sun, which for a sun below
// the local horizon descends through the lower layers first. This is what shuts the lights off on one cloud and not its neighbour
fn layerShade(P: vec3f, skipLow: bool, skipMid: bool, skipHigh: bool) -> f32 {
  var od = 0.0;
  let L = A.sunL.xyz;
  let r = length(P); let mu = dot(P, L) / r;
  let hits = array<f32, 3>(R0 + 0.5 * (A.low.y + A.low.z), R0 + A.mid.y, R0 + A.high.y);
  for (var i = 0; i < 3; i++) {
    if (i == 0 && (skipLow || A.low.x <= 0.0)) { continue; }
    if (i == 1 && (skipMid || A.mid.x <= 0.0)) { continue; }
    if (i == 2 && (skipHigh || A.high.x <= 0.0)) { continue; }
    let b = r * mu; let dsc = b * b - r * r + hits[i] * hits[i];
    if (dsc < 0.0) { continue; }
    // no line where a ray just grazes a layer: a layer has thickness, so its shade fades in over the tangent
    let dz = select(0.25, max(A.low.z - A.low.y, 0.05), i == 0);
    let dmin = 2.0 * hits[i] * dz;
    let rt = sqrt(max(dsc, dmin));
    var d = -b + rt;
    if (r > hits[i]) { d = -b - rt; }
    if (d <= 0.0) { continue; }
    let Q = P + L * d;
    let cs = max(abs(dot(Q, L)) / length(Q), 0.05);
    var t0 = 0.0;
    if (i == 0) { t0 = lowCov(Q.xz, 3.0) * A.low.w; } else if (i == 1) { t0 = midTau(Q.xz, 3.0); } else { t0 = highTau(Q.xz, 3.0); }
    od += t0 / cs * smoothstep(0.0, dmin, dsc);
  }
  return exp(-min(od, 12.0));
}
// the low deck's own light: a ray to the sun that re-crosses the deck on its way is blocked, unless the deck has ended by then.
// That is the gap on the horizon: it lights a deck from underneath, and without one the deck goes out
fn lowSunward(Q: vec3f) -> f32 {
  let L = A.sunL.xyz;
  var od = 0.0;
  let ds = array<f32, 6>(5.0, 14.0, 30.0, 55.0, 90.0, 140.0);
  for (var i = 0; i < 6; i++) {
    let P = Q + L * ds[i];
    let h = length(P) - R0;
    if (h > A.low.y - 0.05 && h < A.low.z + 0.05) { od += lowCov(P.xz, 4.0) * A.low.w * 0.6; }
  }
  return exp(-min(od, 12.0));
}
// what lights a cloud from around it: the sky above and the sunward horizon, with a little from the sea below
fn ambientAt(c: f32) -> vec3f { return skyS(vec3f(0.0, 1.0, 0.0)) * 0.75 + skyS(normalize(vec3f(A.sunL.x, 0.2, A.sunL.z))) * 0.55 + nightSky(vec3f(0.0, 1.0, 0.0)) * 1.4; }
// a thin layer drawn as a sheet of slant optical depth
fn sheet(col: vec3f, rd: vec3f, H: f32, tau: f32, Q: vec3f, t: f32, ambient: vec3f, Tv: vec3f, shade: f32, g: f32, tauSun: f32) -> vec3f {
  if (tau <= 0.001) { return col; }
  let cz = max(dot(rd, normalize(Q)), 0.04);
  let a = 1.0 - exp(-tau / cz);
  let c = dot(rd, A.sunL.xyz);
  let sun = sunTo(Q) * A.sunL.w * shade;
  // lit from above and seen from below the light comes through it; once the sun is under the layer it falls straight on what we see
  let muL = dot(normalize(Q), A.sunL.xyz);
  let thru = mix(exp(-0.14 * tau), 1.0, smoothstep(0.03, -0.04, muL));
  // cloud toward the sun shadows this bit: thick cores go dark, the sun-facing rims burn. The rim peaks at moderate depth
  let self0 = exp(-0.75 * tauSun) * 0.8 + 0.2;
  let rim = 1.0 + 1.5 * exp(-tauSun * 1.5) * smoothstep(0.0, 0.5, tau) * exp(-tau * 0.35);
  let pf = 0.075 + hgP(c, g) * 0.42;
  let Lc = sun * pf * thru * self0 * rim + ambient * 0.14 * (0.7 + 0.3 * thru);
  return mix(col, Lc, clamp(a, 0.0, 1.0) * Tv);
}
fn viewT(rd: vec3f, Q: vec3f) -> vec3f {   // the air between the beach and a cloud: the ratio of two sunlight tables
  let t0 = sunRGB(R0 + 0.005, max(rd.y, 0.0));
  let r = length(Q);
  let t1 = sunRGB(r, dot(Q, rd) / r);
  return clamp(t0 / max(t1, vec3f(1e-4)), vec3f(0.0), vec3f(1.0));
}
// all the layers, far to near, over whatever is behind them
fn cloudLayers(col0: vec3f, rd: vec3f, steps: i32) -> vec4f {
  var col = col0; var trans = 1.0;
  if (rd.y <= 0.001) { return vec4f(col, 1.0); }
  let amb = ambientAt(0.0);
  let fade = smoothstep(0.001, 0.02, rd.y);
  let pxk = max(gPix, 0.0005);
  if (A.high.x > 0.0) {
    let t = shellT(A.high.y, rd.y);
    let P = rd * t;
    let Q = vec3f(P.x, R0 + 0.005 + P.y, P.z);
    let lod = lodFor(t * pxk / max(rd.y, 0.05), TK_HIGH);
    let tau = highTau(P.xz, lod) * fade;
    if (tau > 0.001) {
      col = sheet(col, rd, A.high.y, tau, Q, t, amb, viewT(rd, Q), layerShade(Q, false, false, true), 0.76, highTau(P.xz + normalize(A.sunL.xz + vec2f(1e-5, 0.0)) * 3.0, lod + 1.0));
      trans *= exp(-tau / max(rd.y, 0.05));
    }
  }
  if (A.mid.x > 0.0) {
    let t = shellT(A.mid.y, rd.y);
    let P = rd * t;
    let Q = vec3f(P.x, R0 + 0.005 + P.y, P.z);
    let lod = lodFor(t * pxk / max(rd.y, 0.05), TK_MID);
    let tau = midTau(P.xz, lod) * fade;
    if (tau > 0.001) {
      col = sheet(col, rd, A.mid.y, tau, Q, t, amb, viewT(rd, Q), layerShade(Q, false, true, false), 0.82, midTau(P.xz + normalize(A.sunL.xz + vec2f(1e-5, 0.0)) * 1.2, lod + 1.0));
      trans *= exp(-tau / max(rd.y, 0.05));
    }
  }
  if (A.low.x > 0.0) {
    if (steps <= 1) {
      let t = shellT(0.5 * (A.low.y + A.low.z), rd.y);
      let P = rd * t;
      let Q = vec3f(P.x, R0 + 0.005 + P.y, P.z);
      let tau = lowCov(P.xz, lodFor(t * pxk / max(rd.y, 0.05), TK_LOW)) * A.low.w * fade;
      let shL = layerShade(Q, true, false, false) * lowSunward(Q);
      col = sheet(col, rd, 1.0, tau, Q, t, amb, viewT(rd, Q), shL, 0.85, lowCov(P.xz + normalize(A.sunL.xz + vec2f(1e-5, 0.0)) * 0.8, 3.0) * A.low.w);
      trans *= exp(-tau / max(rd.y, 0.05));
    } else {
      // a real march through the low deck: its billows have sides and undersides, each point lit by the table at its own height
      let tA = shellT(A.low.y, rd.y); let tB = shellT(A.low.z, rd.y);
      let span = (tB - tA);
      let n = steps;
      let dt = span / f32(n);
      let thick = max(A.low.z - A.low.y, 0.05);
      let sigma = A.low.w / thick;
      let lod = lodFor(tA * pxk / max(rd.y, 0.05), TK_LOW);
      var Tr = 1.0; var acc = vec3f(0.0);
      let c = dot(rd, A.sunL.xyz);
      let pp = 0.72 * hgP(c, 0.8) + 0.28 * hgP(c, -0.25);
      var Tvn = vec3f(1.0);
      var haveTv = false;
      var sv0 = 1.0;
      for (var i = 0; i < n; i++) {
        let t = tA + (f32(i) + gJit) * dt;
        let P = rd * t;
        let Y = R0 + 0.005 + P.y;
        let Q = vec3f(P.x, Y, P.z);
        let rel = clamp((length(Q) - R0 - A.low.y) / thick, 0.0, 1.0);
        let cv = lowCov(P.xz, lod);
        if (cv <= 0.002) { continue; }
        // billows: tall in the middle of a cell, flat base; the detail bites the edges
        let duv = (P.xz - A.wind.xy) / (TK_LOW * 0.14) + A.seed.xy + vec2f(rel * 0.11, -rel * 0.07);
        let dt0 = textureSampleLevel(tile, rs, duv, min(lod + 1.0, 8.0));
        let det = dt0.a * 0.6 + dt0.r * 0.4;
        let topH = 0.3 + 0.7 * sqrt(cv);
        let u0 = rel / topH;
        let f = cv * (1.0 - u0 * u0) - (1.0 - det) * (0.28 + 0.5 * rel);
        let d = smoothstep(0.0, 0.16, f) * smoothstep(0.0, 0.05, rel);
        if (d <= 0.004) { continue; }
        if (!haveTv) { Tvn = viewT(rd, Q); sv0 = layerShade(Q, true, false, false) * lowSunward(Q); haveTv = true; }
        let sg = sigma * d;
        // two taps toward the sun; the same near-and-far idea as Horizon Zero Dawn's cone
        let L = A.sunL.xyz;
        let q1 = Q + L * thick * 0.35; let q2 = Q + L * thick * 1.4;
        let h1 = clamp((length(q1) - R0 - A.low.y) / thick, 0.0, 1.0); let h2 = clamp((length(q2) - R0 - A.low.y) / thick, 0.0, 1.0);
        let c1 = lowCov(q1.xz, lod + 1.0); let c2 = lowCov(q2.xz, lod + 2.0);
        let d1 = c1 * step(h1, c1); let d2 = c2 * step(h2, c2);
        let inside1 = select(1.0, 0.0, length(q1) > R0 + A.low.z || length(q1) < R0 + A.low.y);
        let inside2 = select(1.0, 0.0, length(q2) > R0 + A.low.z || length(q2) < R0 + A.low.y);
        let od = sigma * (d1 * inside1 * 0.35 + d2 * inside2 * 1.05) * thick + sigma * thick * max(topH - rel, 0.0) * smoothstep(-0.02, 0.2, dot(normalize(Q), L)) * 0.55 * (0.6 + 0.8 * det);
        let beer = exp(-od) * 0.45 + exp(-od * 0.14) * 0.55;
        let powder = 1.0 - exp(-sg * thick * 2.0 - 0.3);
        let sun = sunTo(Q) * A.sunL.w * sv0;
        let Lp = sun * beer * mix(0.55, 1.0, powder) * (pp * 3.14159 * 0.24 + 0.1) + amb * 0.27 * mix(0.6, 1.0, rel);
        let ab = 1.0 - exp(-sg * dt / 1.0);
        acc += Tr * ab * Lp;
        Tr *= 1.0 - ab;
        if (Tr < 0.02) { break; }
      }
      let a = 1.0 - Tr;
      if (a > 0.002) {
        let Lc = acc / a;
        col = mix(col, Lc, clamp(a * fade, 0.0, 1.0) * Tvn);
        trans *= mix(1.0, Tr, fade);
      }
    }
  }
  return vec4f(col, trans);
}
// the open Pacific beyond the box: the sky of the mirrored direction, Fresnel and glitter (Cox-Munk) on top
fn seaNoise(p: vec2f, foot: f32) -> f32 {
  let w = 1.0 - smoothstep(0.25, 0.7, foot);
  if (w <= 0.0) { return 0.5; }
  return mix(0.5, vnoise2(p), w);
}
fn seaFbm(p: vec2f, foot: f32) -> f32 {
  var a = 0.5; var s = 0.0; var q = p; var ft = foot;
  for (var i = 0; i < 4; i++) { s += a * seaNoise(q, ft); q = q * 2.03 + vec2f(17.1, 9.3); ft *= 2.03; a *= 0.5; }
  return s;
}
fn openSea(rd: vec3f, mapMode: bool) -> vec3f {
  let ny = -rd.y;
  let L = A.sunL.xyz;
  let fq = rd.xz / max(ny, 0.004);
  let nyf = max(ny, 0.004);
  let fa = (abs(rd.xz) / nyf + abs(rd.zx)) * gPix / nyf;
  let wv = seaFbm(fq * vec2f(0.35, 1.4) + vec2f(R.camPos.w * 0.03, R.camPos.w * 0.11), max(fa.x * 0.35, fa.y * 1.4)) * 0.7
         + seaNoise(fq * vec2f(2.0, 6.0) + vec2f(0.0, R.camPos.w * 0.4), max(fa.x * 2.0, fa.y * 6.0)) * 0.3;
  let nyw = clamp(ny + ((wv - 0.5) * 0.12 * (1.0 - smoothstep(0.0, 0.5, ny)) + (wv - 0.5) * 0.05) * smoothstep(0.002, 0.03, ny), 0.002, 1.0);
  let nyE = nyw + 0.07 * (1.0 - smoothstep(0.0, 0.5, ny));
  let fr = 0.02 + 0.98 * pow(1.0 - min(nyE, 1.0), 5.0);
  let up = normalize(vec3f(rd.x, nyE + nyw * 0.6, rd.z));
  var rs0 = skyS(up) + nightSky(up);
  let gp0 = gPix; gPix = max(gPix, 0.05);
  rs0 = cloudLayers(rs0, up, 1).rgb;
  gPix = gp0;
  rs0 *= mix(1.0, 0.5 + 1.0 * wv, 1.0 - smoothstep(0.0, 0.25, ny));
  // the water's body takes what reaches it: direct sun on the surface and the sky
  let lum = vec3f(0.3, 0.59, 0.11);
  let E = dot(R.sunCol.rgb, lum) * max(L.y, 0.0) + dot(skyS(vec3f(0.0, 1.0, 0.0)), lum) * 0.8;
  let body = vec3f(0.018, 0.075, 0.13) * E * 0.38;
  // sun glitter: Cox-Munk slopes, sigma^2 ~ 0.02 in a light breeze, broken into hot dashes across the view
  let hv = normalize(L - rd);
  let t2 = dot(hv.xz, hv.xz) / max(hv.y * hv.y, 1e-4);
  let s2 = 0.02;
  let D = exp(-t2 / s2) / (3.14159 * s2 * pow(max(hv.y, 0.05), 4.0));
  let ang = vec2f(atan2(rd.z, rd.x) * 90.0, asin(clamp(-rd.y, -1.0, 1.0)) * 900.0);
  let tw = vnoise2(ang + vec2f(R.camPos.w * 0.5, R.camPos.w * 1.3));
  let gl = R.sunCol.rgb * (1.0 - R.fog2.x * fogFront(R.camPos.xz)) * 0.021 * D * select(0.15 + 5.0 * smoothstep(0.56, 0.78, tw), 0.9, mapMode);
  let glint = gl * 3.5 / (4.0 * max(ny, 0.1) * max(L.y, 0.1)) * smoothstep(-0.005, 0.02, L.y);
  let sea = mix(body, rs0, fr) + glint;
  return mix(rs0, sea, smoothstep(0.0, 0.004, ny));
}
fn landAt(rd: vec3f) -> f32 {   // its top in sin(elevation), over the inland half of the horizon; negative: none
  let h = normalize(rd.xz + vec2f(1e-6, 0.0));
  let m = smoothstep(0.0, 0.3, h.y);
  if (m <= 0.0) { return -1.0; }
  let az = atan2(h.x, h.y);
  let sole = exp(-pow((az + 0.55) / 0.42, 2.0));
  let n = vnoise2(vec2f(az * 7.0, 3.1)) * 0.6 + vnoise2(vec2f(az * 19.0, 8.4)) * 0.3 + vnoise2(vec2f(az * 53.0, 1.7)) * 0.1;
  return m * (0.012 + 0.016 * n + 0.04 * sole * (0.75 + 0.5 * n));
}
fn landCol(rd: vec3f, top: f32) -> vec3f {
  let up = vec3f(0.0, 1.0, 0.0);
  let h0 = normalize(rd.xz + vec2f(1e-6, 0.0));
  let amb = (skyS(up) + nightSky(up)) * 0.09 * vec3f(0.78, 0.8, 0.66);
  var c = amb + R.sunCol.rgb * max(A.sunL.y, 0.0) * 0.09;
  let dep = A.tw.w;
  if (dep > 0.5) {
    // windows and street lights, packed along the slope
    let q = vec2f(atan2(h0.x, h0.y) * 620.0, rd.y * 720.0);
    let ci = floor(q);
    let rn = hash2i(vec2i(ci));
    let on = step(0.86, rn) * smoothstep(0.6 + rn * 3.0, 2.5 + rn * 3.0, dep);
    let f = fract(q) - 0.5;
    let spot = exp(-dot(f, f) * 22.0);
    c += mix(vec3f(1.0, 0.62, 0.28), vec3f(0.9, 0.92, 1.0), step(0.95, hash2i(vec2i(ci) + vec2i(7, 3)))) * on * spot * 0.018 * A.oz.z;
  }
  // brush and terraces, and the slope falling away below the ridge: nothing up there is one flat colour
  let az2 = atan2(h0.x, h0.y);
  let tx = vnoise2(vec2f(az2 * 150.0, rd.y * 700.0)) * 0.55 + vnoise2(vec2f(az2 * 420.0, rd.y * 1900.0)) * 0.45;
  let ridge = clamp(rd.y / max(top, 0.002), -1.0, 1.0);
  c *= (0.55 + 0.9 * tx) * mix(0.55, 1.15, clamp(ridge * 0.5 + 0.5, 0.0, 1.0));
  // the air between: more of the sky's colour on the far ridge than on the near slope
  let far = 0.14 + 0.28 * clamp(ridge, 0.0, 1.0);
  let hc = vec3f(rd.x, max(rd.y, 0.004), rd.z);
  return mix(c, skyS(hc) + nightSky(hc), far);
}
fn skyFull(rd: vec3f, steps: i32, mapMode: bool) -> vec3f {
  let top = landAt(rd);
  if (top > 0.0 && rd.y < top) { return fogSky(rd, landCol(rd, top)); }
  if (rd.y < 0.0) { return fogSky(rd, openSea(rd, mapMode)); }
  var c = skyS(rd) + nightSky(rd);
  // the disc and the stars sit behind the clouds
  let bg = cloudLayers(c, rd, steps);
  c = bg.rgb;
  let tr = bg.a;
  if (!mapMode) { c += (sunDiscAt(rd) + moonDisc(rd)) * tr; }
  if (!mapMode) { c += stars(rd, 1.0) * tr; }
  c += milky(rd) * tr;
  // the aureole: forward scattering by coarse sea salt, far brighter than the sky table's resolution can hold
  if (!mapMode) { c += sunRGB(R0 + 0.005, rd.y) * A.sunL.w * hgP(dot(rd, A.sunL.xyz), 0.975) * 0.018 * tr; }
  return c;
}
`;
const skyMapBake = skyLib + /* wgsl */`
@group(0) @binding(7) var skyOut: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= 512u || id.y >= 256u) { return; }
  gPix = 0.01227;
  let phi = ((f32(id.x) + 0.5) / 512.0 - 0.5) * 6.2831853;
  let th = (f32(id.y) + 0.5) / 256.0 * 3.1415927;
  let rd = vec3f(cos(phi) * sin(th), cos(th), sin(phi) * sin(th));
  var c = skyFull(rd, 1, true);
  if (rd.y >= 0.0) { c = fogSky(rd, c); }
  textureStore(skyOut, vec2i(id.xy), vec4f(c, 1.0));
}
`;
// The sky the camera sees, per pixel, wherever the traced scene hit nothing. Moving it out of the air kernel took its
// loops out of the longest shader compile.
const skyDraw = skyLib + /* wgsl */`
@group(0) @binding(7) var depthTex: texture_2d<f32>;
struct VO { @builtin(position) pos: vec4f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VO {
  var o: VO;
  o.pos = vec4f(f32((i << 1u) & 2u) * 2.0 - 1.0, f32(i & 2u) * 2.0 - 1.0, 0.0, 1.0);
  return o;
}
@fragment fn fs(i: VO) -> @location(0) vec4f {
  if (textureLoad(depthTex, vec2i(i.pos.xy), 0).r < 9e3) { discard; }
  let ndc = (i.pos.xy + R.misc5.xy) / R.misc.xy * 2.0 - 1.0;
  let tf = R.camRight.w;
  gPix = 2.0 * tf / R.misc.y;
  gJit = fract(52.9829189 * fract(dot(i.pos.xy + R.misc5.xy * 13.7, vec2f(0.06711056, 0.00583715))));
  let rd = normalize(R.camFwd.xyz + R.camRight.xyz * ndc.x * tf * R.camUp.w - R.camUp.xyz * ndc.y * tf);
  return vec4f(max(skyFull(rd, 22, false), vec3f(0.0)), 0.0);
}
`;
// The fog itself, drawn over the finished frame in linear light: a short march from the eye to the first surface.
// Only runs while there is fog. Ten steps, squared spacing (near detail, far is smooth), jittered for the TAA.
const fogDraw = common + /* wgsl */`
@group(0) @binding(0) var<uniform> R: RU;
@group(0) @binding(1) var depthTex: texture_2d<f32>;
${fogLib}
struct VO { @builtin(position) pos: vec4f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VO {
  var o: VO;
  o.pos = vec4f(f32((i << 1u) & 2u) * 2.0 - 1.0, f32(i & 2u) * 2.0 - 1.0, 0.0, 1.0);
  return o;
}
fn vn(q: vec2f) -> f32 {
  let i = vec2i(floor(q)); let f = fract(q); let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash2i(i), hash2i(i + vec2i(1, 0)), u.x), mix(hash2i(i + vec2i(0, 1)), hash2i(i + vec2i(1, 1)), u.x), u.y);
}
fn fogDens(p: vec3f) -> f32 {
  let fr = fogFront(p.xz);
  if (fr <= 0.0) { return 0.0; }
  let q = p.xz - FOG_W * R.fog2.y;
  let n1 = vn(q / 34.0);
  let n2 = vn(q / 9.0 + vec2f(p.y * 0.11, -p.y * 0.07) + vec2f(R.fog2.y * 0.015, 0.0));
  let n3 = vn(q / 13.0 + vec2f(3.1, 7.7));
  let top = R.fog.z * (0.4 + 0.85 * n1 + 0.4 * n3);
  return R.fog.y * fr * smoothstep(top, top * 0.72, p.y) * smoothstep(R.fog2.z, R.fog2.z + 5.0, p.y) * (0.55 + 0.9 * n2);
}
@fragment fn fs(i: VO) -> @location(0) vec4f {
  let eye = R.camPos.xyz;
  if (eye.y < R.misc3.z) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  let ndc = (i.pos.xy + R.misc5.xy) / R.misc.xy * 2.0 - 1.0;
  let tf = R.camRight.w;
  let rd = normalize(R.camFwd.xyz + R.camRight.xyz * ndc.x * tf * R.camUp.w - R.camUp.xyz * ndc.y * tf);
  var end = min(textureLoad(depthTex, vec2i(i.pos.xy), 0).r, 900.0);
  // the open sea past the box is drawn with the sky: stop at its surface
  if (rd.y < -1e-3) { end = min(end, (R.misc3.z - eye.y) / rd.y); }
  // march only inside the slab, so the steps go where the fog is and the sun's own ray gets its full optical depth
  let topM = R.fog.z * 1.65;
  var beg = 0.0;
  if (eye.y > topM) {
    if (rd.y >= 0.0) { return vec4f(0.0, 0.0, 0.0, 1.0); }
    beg = (topM - eye.y) / rd.y;
  } else if (rd.y > 1e-3) { end = min(end, (topM - eye.y) / rd.y); }
  if (end <= beg) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  let len = end - beg;
  let jit = hash3i(vec3i(i32(i.pos.x), i32(i.pos.y), i32(R.camPos.w * 60.0)));
  var T = 1.0;
  var Lf = vec3f(0.0);
  for (var k = 0; k < 10; k++) {
    let a = (f32(k) + jit) / 10.0;
    let w = (2.0 * f32(k) + 1.0) / 100.0;
    let p = eye + rd * (beg + len * a * a);
    let od = fogDens(p) * len * w;
    if (od <= 0.0) { continue; }
    let st = exp(-od);
    Lf += T * (1.0 - st) * fogLightAt(rd, p.y);
    T *= st;
  }
  // past a few optical depths nothing direct gets through at all, however bright its source
  if (T < 0.02) { T *= T / 0.02; }
  return vec4f(Lf, T);
}
`;
const particlesDraw = common + /* wgsl */`
@group(0) @binding(0) var<uniform> R: RU;
@group(0) @binding(1) var<storage, read> parts: array<vec4f>;
@group(0) @binding(2) var depthTex: texture_2d<f32>;
struct VO {
  @builtin(position) pos: vec4f,
  @location(0) q: vec2f,
  @location(1) dist: f32,
  @location(2) fade: f32,
  @location(3) wp: vec3f,
  @location(4) kind: f32,
  @location(5) rnd: f32,
};
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VO {
  var o: VO;
  let p = parts[ii * 3u];
  let v = parts[ii * 3u + 1u];
  let x3 = parts[ii * 3u + 2u];
  var corners = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0));
  let c = corners[vi];
  o.q = c;
  if (p.w <= 0.0 || dot(p.xyz - R.camPos.xyz, R.camFwd.xyz) < v.w * 2.0 + 0.01) { o.pos = vec4f(2.0, 2.0, 2.0, 1.0); return o; }   // (a droplet at the eye plane would fill the screen)
  let mist = x3.z > 0.5;
  // fade in over the first part of life, out over the last
  let age = x3.x; let life0 = max(x3.y, 0.05);
  o.fade = smoothstep(0.0, select(0.04, 0.35, mist), age) * smoothstep(0.0, select(0.15, life0 * 0.6, mist), p.w);
  o.kind = select(0.0, 1.0, mist);
  o.rnd = x3.w;
  var ax: vec3f; var ay: vec3f;
  let toCam = normalize(R.camPos.xyz - p.xyz);
  if (mist) {
    // camera-facing puff with a random rotation
    let a = x3.w * 6.283;
    ax = (R.camRight.xyz * cos(a) + R.camUp.xyz * sin(a)) * v.w;
    ay = (R.camUp.xyz * cos(a) - R.camRight.xyz * sin(a)) * v.w;
  } else {
    // droplet: a streak stretched along its velocity (what a fast drop looks like on camera)
    let sp = length(v.xyz);
    let dir = select(R.camUp.xyz, v.xyz / sp, sp > 1e-3);
    let side = normalize(cross(dir, toCam) + vec3f(1e-5, 0.0, 0.0));
    ax = side * v.w;
    ay = dir * (v.w + sp * 0.006);
  }
  let wp = p.xyz + ax * c.x + ay * c.y;
  let rel = wp - R.camPos.xyz;
  let z = dot(rel, R.camFwd.xyz);
  let tf = R.camRight.w;
  o.pos = vec4f(dot(rel, R.camRight.xyz) / (tf * R.camUp.w), dot(rel, R.camUp.xyz) / tf, 0.5 * z, max(z, 1e-3));
  o.dist = length(rel);
  o.wp = wp;
  return o;
}
fn h2(p: vec2f) -> f32 { return fract(sin(dot(p, vec2f(127.1, 311.7))) * 43758.5453); }
fn n2(p: vec2f) -> f32 {
  let i = floor(p); let f = fract(p); let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(h2(i), h2(i + vec2f(1.0, 0.0)), u.x), mix(h2(i + vec2f(0.0, 1.0)), h2(i + vec2f(1.0, 1.0)), u.x), u.y);
}
${toneLib}
@fragment fn fs(i: VO) -> @location(0) vec4f {
  let r2 = dot(i.q, i.q);
  if (r2 > 1.0) { discard; }
  let dims = vec2f(textureDimensions(depthTex));
  // (the target is the traced buffer itself: the fragment position is already in its pixels)
  let tc = vec2i(i.pos.xy);
  let dsc = textureLoad(depthTex, clamp(tc, vec2i(0), vec2i(dims) - 1), 0).r;
  let mist = i.kind > 0.5;
  // soft depth fade so mist puffs don't clip hard against the water
  let fade = clamp((dsc - i.dist) / select(0.02, 0.25, mist), 0.0, 1.0) * i.fade;
  if (fade <= 0.0) { discard; }
  let L = R.sunDir.xyz;
  let sunE = R.sunCol.rgb;
  let vdir = normalize(i.wp - R.camPos.xyz);
  // water droplets scatter strongly forward: spray glows when backlit
  let fwd = pow(max(dot(vdir, L), 0.0), 6.0);
  let amb = R.ambCol.rgb;
  let col = vec3f(0.9, 0.95, 1.0) * (sunE * (0.45 + 0.3 * sqrt(1.0 - r2) + 0.6 * fwd) + amb)
          + GLOW * (R.misc3.x * R.misc3.y * select(2.2, 0.8, mist));
  // mist is wispy: a soft falloff broken up by noise; droplets are small soft streaks
  let wisp = n2(i.q * 2.2 + i.rnd * 31.0) * 0.6 + n2(i.q * 5.0 + i.rnd * 17.0) * 0.4;
  let soft = select(1.0 - r2, (1.0 - r2) * (1.0 - r2) * smoothstep(0.25, 0.75, wisp), mist);
  let a = soft * select(0.3, 0.03, mist) * fade;
  // linear, premultiplied, no exposure: the present pass exposes and tone-maps the whole frame
  return vec4f(col * a, a);
}
`;

return { fogDraw, skyDraw, skyMapBake, atmTrans, atmMS, atmView, atmSix, cloudTileBake, sandInit, rockBake, rockResolve, bed, simInit, inject, advect, height, velocity, cellVel, foam, pack, dilateX, dilateZ,
  brkScan, brkSmooth, audioStats, carve, erode, sandApply, taa, probeWater, birdsDraw, propBake,
  photons, causticResolve, rippleRows, rippleCols, particlesUpdate, trace, present, particlesDraw, kelpUpdate, kelpSplat, kelpResolve, ropeImprint, bedFlow, bedRipple, inspect, uwTrace, kelpSim, kelpBuild, kelpShadow, kelpDens, rockFilmGeo, rockFilm, skyMip, bloomDown, bloomBlurH, bloomBlurV, grainUpdate, grainApply, grainsDraw };
};
