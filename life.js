// Floating props, the burrowing crab, and the birds.
// Props are ray traced on the GPU (shaders.js propLib); here they get their physics from water
// probes read back from the simulation each frame (surface height, depth, flow, sand height).
window.makeLife = function (C, api) {
  // api: { sandApprox(z), tide(), rocks(), audio, listen(x, y, z) }
  const MAXP = 16;
  // s: size; float/ground: height of the local origin above the waterline / sand (local units);
  // ext: footprint radius (local units); drag: how quickly it follows the water; windage: wind push
  // Rigid-body floats. hull: half-length L (local x), half-width W (z), bottom/top yb..yt (y), all in local
  // units (x s metres); vol: displaced volume when fully under (m^3 at s = 1, scales with s^3);
  // rho: mean density relative to sea water (sets how high it rides); cd: drag coefficients along
  // (length, up, width); air: windage area factor. Real objects: a vinyl duck rides with ~1/4 of its
  // height under, an inflated ring or floaty barely dimples the water, a kayak draws ~8 cm, a rowboat more.
  const TYPES = {
    duck:     { t: 1, label: 'Rubber duck',       s: 0.12, max: 10, ext: 0.6, hull: { L: 0.7, W: 0.5, yb: -0.31, yt: 0.8 }, vol: 0.95, rho: 0.17, cd: [0.6, 1.4, 0.6], air: 1.0 },
    bigduck:  { t: 2, label: 'Giant rubber duck', s: 1.1,  max: 1,  ext: 0.6, hull: { L: 0.7, W: 0.5, yb: -0.31, yt: 0.8 }, vol: 0.95, rho: 0.15, cd: [0.6, 1.4, 0.6], air: 1.0 },
    ring:     { t: 3, label: 'Pool ring',         s: 0.55, max: 2,  ext: 0.58, hull: { L: 0.57, W: 0.57, yb: -0.15, yt: 0.15 }, vol: 0.19, rho: 0.05, cd: [0.9, 1.6, 0.9], air: 1.2 },
    flamingo: { t: 4, label: 'Flamingo floaty',   s: 0.85, max: 2,  ext: 0.62, hull: { L: 0.58, W: 0.58, yb: -0.16, yt: 0.2 }, vol: 0.21, rho: 0.05, cd: [0.9, 1.6, 0.9], air: 1.6 },
    kayak:    { t: 5, label: 'Kayak',             s: 1.0,  max: 2,  ext: 1.0, hull: { L: 1.6, W: 0.33, yb: -0.17, yt: 0.12 }, vol: 0.31, rho: 0.085, cd: [0.08, 1.4, 1.1], air: 0.4 },
    boat:     { t: 6, label: 'Row boat',          s: 1.0,  max: 2,  ext: 1.0, hull: { L: 1.5, W: 0.64, yb: -0.42, yt: 0.12 }, vol: 0.95, rho: 0.08, cd: [0.25, 1.6, 1.2], air: 0.5 },
    crab:     { t: 7, label: 'Crab',              s: 0.13, max: 3,  float: 0, ground: 0, ext: 0.7, drag: 0, windage: 0 },
    // sea life: not placeable, they come and go on their own (see CREATURES)
    // (hb: half height of the body, hw: half width; local units x s. Rays lie on the sand and never strand)
    // (lie: half thickness of the trunk when lying on its side, not the fin span; falls back to hw. The shark's
    // comes from its pectoral roots, z +-0.13 in the rigged model's bake, the garibaldi's likewise)
    // (push: radius of the kelp-push capsule, where the larger of hb and hw would be the fin span)
    // (sep: half length of the body axis and the radius round it, the capsule the animals keep apart by)
    leopard:  { t: 8, label: 'Leopard shark',     s: 0.7,  max: 3,  ext: 1.0, creature: true, hb: 0.261, hw: 0.491, lie: 0.14, push: 0.14, sep: [0.75, 0.32] },   // (the rigged model's bake bounds: y +-0.261, z +-0.491 local)
    stingray: { t: 9, label: 'Round stingray',    s: 0.25, max: 2,  ext: 1.0, creature: true, hb: 0.06, hw: 0.46, flat: true, sep: [0, 0.6] },
    garibaldi: { t: 10, label: 'Garibaldi',       s: 0.14, max: 2,  ext: 1.0, creature: true, hb: 0.803, hw: 0.906, lie: 0.32, sep: [0.5, 0.5] },   // (bake bounds of the rigged garibaldi)
    bass:     { t: 11, label: 'Kelp bass',        s: 0.17, max: 8,  ext: 1.0, creature: true, hb: 0.3, hw: 0.13, sep: [0.75, 0.2] },
  };
  // The La Jolla Shores sea creatures (CREATURES.md), each at its own rarity: 'every' is the minutes between
  // sightings (sim time, a random draw in the range), 'tier' the rarity name, 'group' how many come, 'depth'
  // the water they keep to (m), 'how' what they do here ('cruise': in through one cut-away wall, along the
  // shallows, out through the other; 'bed': glides in, rests on the sand, hops along, leaves). A species
  // without a drawable kind yet ('kind' null) is on the list but waits for its model (a mesh baked
  // by tools/bake_mesh.py); it starts appearing the day the model lands. 'night' and 'morning' scale the
  // interval by the clock: sharks and rays are daytime animals here, dolphins favour the morning.
  const CREATURES = {
    stingray:   { name: 'Round stingray', tier: 'common', rank: 0, every: [3, 9], group: [1, 2], depth: [0.4, 1.6], speed: 0.3, clearance: 0.03, how: 'bed', kind: 'stingray', night: 2 },
    batray:     { name: 'Bat ray', tier: 'common', rank: 0, every: [4, 10], group: [1, 2], depth: [0.8, 2.2], speed: 0.5, clearance: 0.3, how: 'cruise', kind: null, night: 2 },
    guitarfish: { name: 'Shovelnose guitarfish', tier: 'uncommon', rank: 1, every: [6, 15], group: [1, 1], depth: [0.5, 1.8], speed: 0.35, clearance: 0.05, how: 'bed', kind: null, night: 1.5 },
    sealion:    { name: 'California sea lion', tier: 'uncommon', rank: 1, every: [8, 20], group: [1, 2], depth: [1.0, 3.0], speed: 1.4, clearance: 0.4, how: 'cruise', kind: null },
    dolphin:    { name: 'Bottlenose dolphin pod', tier: 'rare', rank: 2, every: [10, 25], group: [3, 6], depth: [1.2, 3.0], speed: 2.2, clearance: 0.5, how: 'cruise', kind: null, morning: 0.5 },
    seal:       { name: 'Harbor seal', tier: 'rare', rank: 2, every: [15, 30], group: [1, 1], depth: [1.0, 3.0], speed: 1.0, clearance: 0.4, how: 'cruise', kind: null },
    bass:       { name: 'Kelp bass school', tier: 'rare', rank: 2, every: [15, 30], group: [4, 7], depth: [0.7, 2.0], speed: 0.42, clearance: 0.35, how: 'school', kind: 'bass' },
    turtle:     { name: 'Green sea turtle', tier: 'very rare', rank: 3, every: [30, 60], group: [1, 1], depth: [1.0, 3.0], speed: 0.4, clearance: 0.5, how: 'cruise', kind: null },
    orca:       { name: 'Orca pod', tier: 'legendary', rank: 4, every: [60, 180], group: [2, 3], depth: [2.0, 4.0], speed: 2.0, clearance: 1.0, how: 'cruise', kind: null },
    whaleshark: { name: 'Whale shark', tier: 'legendary', rank: 4, every: [90, 240], group: [1, 1], depth: [2.0, 4.0], speed: 0.6, clearance: 1.2, how: 'cruise', kind: null },
    greatwhite: { name: 'Great white (juvenile)', tier: 'legendary', rank: 4, every: [90, 240], group: [1, 1], depth: [1.5, 3.5], speed: 1.0, clearance: 0.5, how: 'cruise', kind: null },
  };
  // the clock's pull on an interval
  function clockScale(S) {
    const h = api.time ? api.time() : 13;
    const night = h < 5.5 || h > 19.6, morning = h >= 6 && h < 11;
    return (night && S.night ? S.night : 1) * (morning && S.morning ? S.morning : 1);
  }
  const sightings = [];
  const props = [];
  let probes = null;          // Float32Array: 2 vec4 per query
  let queryMap = [];          // per prop: first query index
  const rnd = (a, b) => a + Math.random() * (b - a);

  function count(kind) { return props.filter((p) => p.kind === kind).length; }
  function canAdd(kind) { return props.length < MAXP && count(kind) < TYPES[kind].max; }
  function add(kind, x, z) {
    if (!canAdd(kind)) return null;
    const T = TYPES[kind];
    const p = { kind, T, x, z, y: Math.max(api.tide(), api.sandApprox(z)) + 0.5, vx: 0, vy: 0, vz: 0,
      yaw: rnd(0, Math.PI * 2), pitch: 0, roll: 0, spin: rnd(-0.3, 0.3), anim: 0, held: false };
    if (T.hull) {
      // rigid body: orientation quaternion (w, x, y, z) and world angular velocity
      const h = p.yaw / 2;
      p.q = [Math.cos(h), 0, -Math.sin(h), 0];
      p.w = [rnd(-0.5, 0.5), rnd(-0.3, 0.3), rnd(-0.5, 0.5)];
    }
    if (kind === 'crab') Object.assign(p, { state: 'walk', bury: 0, timer: 0, tx: x, tz: z, y: api.sandApprox(z) });
    props.push(p);
    if (kind === 'crab') pickCrabTarget(p, false);
    return p;
  }
  function remove(i) { props.splice(i, 1); }

  // ---- probes: centre, bow, stern, port, starboard
  function queries() {
    const q = [];
    queryMap = [];
    for (const p of props) {
      queryMap.push(q.length / 4);
      if (p.T.hull) {
        for (const c of columns(p)) q.push(c.x, c.z, 0, 0);
        continue;
      }
      const r = p.T.ext * p.T.s * 0.8;
      const fx = Math.cos(p.yaw) * r, fz = Math.sin(p.yaw) * r;
      q.push(p.x, p.z, 0, 0, p.x + fx, p.z + fz, 0, 0, p.x - fx, p.z - fz, 0, 0, p.x - fz, p.z + fx, 0, 0, p.x + fz, p.z - fx, 0, 0);
    }
    return q;
  }
  function setProbes(arr) { probes = arr; }
  function probe(pi, k) {
    const qi = queryMap[pi] + k;
    if (!probes || qi * 8 + 7 >= probes.length) return null;
    const o = qi * 8;
    for (let k = 0; k < 6; k++) if (!Number.isFinite(probes[o + k])) return null;   // a bad read: ignore it
    return { eta: probes[o], h: probes[o + 1], vx: probes[o + 2], vz: probes[o + 3], sand: probes[o + 4], foam: probes[o + 5] };
  }

  // ---- crab
  function shoreZ() {
    const tide = api.tide();
    let z = 10;
    while (z < C.L - 1 && api.sandApprox(z) < tide) z += 0.1;
    return z;
  }
  // crabs burrow in the damp upper beach, above where the swash normally runs up
  function pickCrabTarget(c, far) {
    const sz = shoreZ();
    for (let k = 0; k < 20; k++) {
      const tx = rnd(1, C.W - 1), tz = Math.min(C.L - 1, sz + rnd(3.5, 7.0));
      if (!far || Math.hypot(tx - c.x, tz - c.z) > 3) { c.tx = tx; c.tz = tz; return; }
    }
    c.tx = rnd(1, C.W - 1); c.tz = Math.min(C.L - 1, sz + 4.0);
  }
  function updateCrab(c, i, dt) {
    const pr = probe(i, 0);
    const sand = pr ? pr.sand : api.sandApprox(c.z);
    const wet = pr ? pr.h : 0;
    const dx = c.tx - c.x, dz = c.tz - c.z, d = Math.hypot(dx, dz);
    if (c.state === 'walk' || c.state === 'flee') {
      if (wet > 0.04 && c.state === 'walk') { c.state = 'flee'; pickCrabTarget(c, false); }   // dodge the swash
      const sp = c.state === 'flee' ? 0.7 : 0.32;
      if (d < 0.08) { c.state = 'dig'; c.timer = 0; }
      else {
        c.x += dx / d * sp * dt; c.z += dz / d * sp * dt;
        c.yaw = Math.atan2(dz, dx) + Math.PI / 2;   // crabs walk sideways
        c.anim += dt * sp * 40;
      }
      c.bury = Math.max(0, c.bury - dt * 1.5);
    } else if (c.state === 'dig') {
      c.timer += dt;
      c.anim += dt * 22;
      c.yaw += Math.sin(c.timer * 9) * dt * 0.8;
      c.bury = Math.min(0.58, c.bury + dt * 0.25);
      if (c.bury >= 0.58) c.state = 'buried';
    } else if (c.state === 'buried') {
      c.anim += dt * 0.5;
    } else if (c.state === 'pop') {
      c.timer += dt;
      c.bury = Math.max(0, c.bury - dt * 1.6);
      c.anim += dt * 30;
      if (c.bury <= 0) { c.state = 'flee'; pickCrabTarget(c, true); }
    }
    c.y = sand - c.bury * c.T.s;
    c.pitch = 0; c.roll = 0;
  }
  // a dig stroke over a buried crab uncovers it
  function onDig(seg, width) {
    for (const c of props) {
      if (c.kind !== 'crab' || (c.state !== 'buried' && c.state !== 'dig')) continue;
      const ax = seg[0], az = seg[1], bx = seg[2], bz = seg[3];
      const abx = bx - ax, abz = bz - az, l2 = abx * abx + abz * abz;
      const t = l2 > 1e-8 ? Math.max(0, Math.min(1, ((c.x - ax) * abx + (c.z - az) * abz) / l2)) : 0;
      const d = Math.hypot(c.x - (ax + abx * t), c.z - (az + abz * t));
      if (d < width + 0.12) { c.state = 'pop'; c.timer = 0; }
    }
  }
  function startle(i) {
    const c = props[i];
    if (c.kind === 'crab' && c.state !== 'buried') { c.state = 'flee'; pickCrabTarget(c, true); }
  }

  // ---- what the animals answer to: a fright, a stranding, one another
  // a splash, a stir, a dig, a pour or a toy landing scares every animal within r for a few seconds (strength
  // scales the time): it turns away from the spot and bolts, then goes back to what it was doing
  function scare(x, z, r, strength = 1) {
    for (const c of props) {
      if (!c.creature || c.hold || c.state === 'stranded') continue;
      const d = Math.hypot(c.x - x, c.z - z);
      if (d > r) continue;
      c.scareT = Math.max(c.scareT || 0, rnd(2.5, 5) * strength * (1 - 0.5 * d / r));
      c.scareFrom = [x, z];
    }
  }
  // the heading and speed factor a frightened animal takes: straight away from the spot, fast
  function fright(c, heading, dt) {
    if (!(c.scareT > 0)) return { heading, k: 1, rate: 1 };
    c.scareT -= dt;
    return { heading: Math.atan2(c.z - c.scareFrom[1], c.x - c.scareFrom[0]), k: 2.4, rate: 4 };
  }
  // a fish the water has left: on its side on the sand, a flop every second or three (a jump, a twist of
  // the tail, a few centimetres along), carried a little by any sheet of swash, and off again once the
  // water is deep enough to float it. Returns true while it has the animal.
  function strandStep(c, i, dt) {
    const T = c.T;
    if (T.flat) return false;
    const pr = probe(i, 0);
    const sand = pr ? pr.sand : api.sandApprox(c.z);
    const eta = pr ? pr.eta : api.tide();
    const hb = T.hb * T.s, lie = (T.lie || T.hw) * T.s;
    const depth = eta - sand;
    if (c.state !== 'stranded') {
      if (depth < hb * 1.2 && c.y - sand < hb * 1.6) { c.state = 'stranded'; c.prevState = c.prevState || 'cruise'; c.flopIn = rnd(0.5, 1.5); c.flopT = 0; c.side = Math.random() < 0.5 ? 1 : -1; c.speed = 0; c.lieY = c.y - sand; }
      else return false;
    }
    c.age += dt;
    // lying on its side
    const rollT = c.side * 1.35;
    c.roll += (rollT - c.roll) * (1 - Math.exp(-dt * 4));
    // pitched to the slope of the beach under it, so nose and tail both lie on the sand
    const slope = api.sandApprox(c.z + 0.5) - api.sandApprox(c.z - 0.5);
    c.pitch += (Math.atan(slope * Math.sin(c.yaw)) - c.pitch) * (1 - Math.exp(-dt * 4));
    c.flopIn -= dt;
    let lift = 0;
    if (c.flopT > 0) {
      c.flopT -= dt;
      const ph = 1 - c.flopT / 0.35;
      lift = Math.sin(Math.min(ph, 1) * Math.PI) * hb * 1.2;
      c.anim += dt * 28;
      c.x += Math.cos(c.flopDir) * 0.22 * dt; c.z += Math.sin(c.flopDir) * 0.22 * dt;
      c.yaw += c.flopTurn * dt;
    } else {
      c.anim += dt * 0.6;
      if (c.flopIn <= 0) { c.flopT = 0.35; c.flopIn = rnd(1.2, 3.5); c.flopDir = rnd(0, 6.28); c.flopTurn = rnd(-2.5, 2.5); if (Math.random() < 0.25) c.side = -c.side; }
    }
    // a sheet of swash slides it along a little
    if (pr && depth > 0.01) { c.x += pr.vx * dt * 0.5; c.z += pr.vz * dt * 0.5; }
    c.x = Math.max(0.3, Math.min(C.W - 0.3, c.x)); c.z = Math.max(0.3, Math.min(C.L - 0.3, c.z));
    // the flank on the sand: settles from its swimming height as it rolls over, at the same rate
    c.lieY += (lie - c.lieY) * (1 - Math.exp(-dt * 4));
    c.y = sand + c.lieY + lift;
    // the water comes back: swim off, seaward
    if (depth > hb * 2.4) {
      c.state = c.prevState === 'hold' || c.prevState === 'approach' ? 'approach' : 'cruise';
      c.prevState = null; c.heading = Math.atan2(-1, 0); c.speed = 0.3; c.scareT = 0;
      return false;
    }
    return true;
  }
  // how hard and which way to turn clear of the rocks, -1 to 1 (positive turns toward larger yaw). A point ahead
  // of the nose inside a rock's clearance ramps the steer up smoothly with how deep it is in, so there is no
  // on/off edge for the heading to chatter on; the side is chosen on the way in and kept until clear, so a rock
  // dead ahead cannot flip it
  function rockSteer(c, ahead, pad) {
    const rocks = api.rocks(), fx = Math.cos(c.yaw), fz = Math.sin(c.yaw);
    if (!c.rockSide) c.rockSide = [];
    let out = 0;
    for (let k = 0; k < rocks.length; k++) {
      const r = rocks[k], R = r.s * 1.4 + pad;
      const d = Math.hypot(c.x + fx * ahead - r.x, c.z + fz * ahead - r.z);
      if (d >= R) { c.rockSide[k] = 0; continue; }
      // (the cross product is positive when the rock lies toward larger yaw: turn the other way)
      if (!c.rockSide[k]) c.rockSide[k] = -Math.sign(fx * (r.z - c.z) - fz * (r.x - c.x) || 1);
      const w = Math.min(1, (R - d) / 0.8);
      out += c.rockSide[k] * w * w * (3 - 2 * w);
    }
    return Math.max(-1, Math.min(1, out));
  }
  // the axis of a swimming body in the plane, half length hl about its centre
  function bodyAxis(p, hl) {
    const c = Math.cos(p.yaw), s = Math.sin(p.yaw);
    return { ax: p.x - c * hl, az: p.z - s * hl, bx: p.x + c * hl, bz: p.z + s * hl };
  }
  // no two animals through one another: pushed apart in the plane, eased
  function separate(dt) {
    for (let a = 0; a < props.length; a++) {
      const p = props[a];
      if (!p.creature || p.hold) continue;
      for (let b = a + 1; b < props.length; b++) {
        const q = props[b];
        if (!q.creature || q.hold) continue;
        // a capsule along each body (closest points of the two axes, as the toys do it): a shark's nose keeps
        // off a neighbour's tail, and two alongside may still swim flank to flank
        const hp = p.T.sep[0] * p.T.s, hq = q.T.sep[0] * q.T.s, min = p.T.sep[1] * p.T.s + q.T.sep[1] * q.T.s;
        const cx = p.x - q.x, cz = p.z - q.z;
        if (Math.abs(p.y - q.y) >= min || Math.hypot(cx, cz) >= min + hp + hq) continue;
        const fa = bodyAxis(p, hp), fb = bodyAxis(q, hq);
        let [ax, az] = segClosest(fa, q.x, q.z);
        let [bx, bz] = segClosest(fb, ax, az);
        [ax, az] = segClosest(fa, bx, bz);
        [bx, bz] = segClosest(fb, ax, az);
        const d = Math.hypot(ax - bx, az - bz);
        // (written so a NaN position skips the pair instead of spreading to the neighbour)
        if (!(d < min)) continue;
        // (axes crossing: the closest points give no direction, so apart along the line between the centres)
        const cd = Math.hypot(cx, cz) || 1, nx = d > 1e-3 ? (ax - bx) / d : cx / cd, nz = d > 1e-3 ? (az - bz) / d : cz / cd;
        const push = (min - d) * Math.min(1, dt * 5) * 0.5;
        p.x += nx * push; p.z += nz * push; q.x -= nx * push; q.z -= nz * push;
      }
    }
  }
  // test bench: put one on the dry sand near the water's edge
  function strand(kind) {
    spawnCreature(kind);
    const c = props[props.length - 1];
    if (!c || c.kind !== kind) return null;
    const sz = shoreZ();
    Object.assign(c, { x: C.W / 2, z: sz + 0.4, y: api.sandApprox(sz + 0.4) + (c.T.lie || c.T.hw) * c.T.s, hold: false });
    return c;
  }
  // ---- sea life: swims in through one cutaway wall, cruises the shallows, leaves through the other
  const creatureTimers = {};
  for (const k in CREATURES) creatureTimers[k] = rnd(...CREATURES[k].every) * 60 * rnd(0.3, 1);
  function spawnCreature(kind) {
    const S = CREATURES[kind];
    if (!S.kind) return;   // (waiting for its model)
    const T = TYPES[S.kind];
    const n = Math.round(rnd(S.group[0], S.group[1]));
    const dir = Math.random() < 0.5 ? 1 : -1;
    // a lane where the water is about the right depth (still-water estimate)
    // (the diorama is 1.8 m deep at the cut-away wall: a deep-water species gets the deep end)
    let z0 = 5;
    for (let k = 0; k < 40; k++) {
      const z = rnd(2, 22), d = api.tide() - api.sandApprox(z);
      if (d > S.depth[0] + 0.15 && d < S.depth[1]) { z0 = z; break; }
    }
    let added = 0;
    const school = S.how === 'school' ? { phase: rnd(0, 6), members: [] } : null;
    for (let k = 0; k < n && props.length < MAXP; k++) {
      // (a group files in: staggered a little behind one another, never so far out that the far-wall test
      // would count them gone before they arrive)
      const gap = k * (rnd(0.25, 0.5) + 2 * (T.sep[0] + T.sep[1]) * T.s);   // (a body length each, so separation has nothing to shove apart at the wall)
      const c = { kind: S.kind, species: kind, T, creature: true, x: dir > 0 ? -1.2 - gap : C.W + 1.2 + gap,
        z: z0 + rnd(-0.6, 0.6), y: api.sandApprox(z0) + S.clearance + 0.1, vx: 0, vy: 0, vz: 0,
        yaw: dir > 0 ? 0 : Math.PI, pitch: 0, roll: 0, anim: rnd(0, 6), dir, phase: rnd(0, 6), speed: S.speed * rnd(0.85, 1.15), age: 0,
        state: S.how === 'bed' ? 'glide' : S.how === 'territory' ? 'approach' : 'cruise', timer: rnd(4, 8), life: rnd(150, 300), heading: dir > 0 ? 0 : Math.PI };
      if (school) { c.school = school; school.members.push(c); c.slot = [rnd(-0.5, 0.5), rnd(-0.35, 0.35), rnd(-0.12, 0.12)]; }
      if (S.how === 'territory') { c.home = pickTerritory(); c.variant = Math.random() < 0.25 ? 1 : 0; c.orbit = rnd(0, 6.28); }
      props.push(c);
      added++;
    }
    if (added) sightings.unshift({ kind: S.kind, species: kind, name: S.name, tier: S.tier, rank: S.rank, count: added, t: clock });
  }
  // a bed animal (round stingray): glides in low over the sand, settles and lies still, hops on a few metres,
  // and after its time heads for a wall and leaves
  function updateBedCreature(c, i, dt) {
    const S = CREATURES[c.species];
    c.age += dt; c.timer -= dt;
    if (c.hold) { c.anim += dt * 3; return false; }   // test bench
    const pr = probe(i, 0);
    const sand = pr ? pr.sand : api.sandApprox(c.z);
    const eta = pr ? pr.eta : api.tide();
    const inside = c.x > 0.6 && c.x < C.W - 0.6 && c.z > 1.0 && c.z < 20.0;
    if (c.scareT > 0 && c.state === 'rest') { c.state = 'glide'; c.timer = rnd(4, 9); }
    if (c.v === undefined) c.v = c.speed;   // the way it actually has on (c.speed is its cruising speed)
    if (c.state === 'rest') {
      c.anim += dt * 0.4;
      // coasting to a stop over half a second or so, not halting mid-glide
      c.v *= Math.exp(-dt * 3);
      c.x += Math.cos(c.yaw) * c.v * dt;
      c.z += Math.sin(c.yaw) * c.v * dt;
      c.roll += (0 - c.roll) * (1 - Math.exp(-dt * 6));
      if (c.timer <= 0) { c.state = 'glide'; c.timer = rnd(4, 9); c.heading = c.yaw + rnd(-1.2, 1.2); }
    } else {
      // glide: a wing ripple, low and slow; keep to the depth band and off the rocks
      const depth = eta - sand;
      if (c.state === 'glide' && inside) {
        if (depth < S.depth[0]) c.heading = Math.atan2(-1, (c.x < C.W / 2 ? 1 : -1) * 0.3);
        else if (depth > S.depth[1]) c.heading = Math.atan2(1, (c.x < C.W / 2 ? 1 : -1) * 0.3);
      }
      if (c.age > c.life) { c.state = 'leave'; c.heading = c.dir > 0 ? 0 : Math.PI; }
      // (an offset on top of the heading, not added to it: nothing accumulates, and a leaving ray, whose heading
      // is reset every frame, still goes round; the yaw follows at its own rate below, so no frame-rate term)
      const rockOff = rockSteer(c, 0.8, 0.4) * 0.8;
      const fr = fright(c, c.heading, dt);
      if (fr.k > 1) { c.heading = fr.heading; if (depth < S.depth[0] + 0.15) c.heading = Math.atan2(-1, (c.x < C.W / 2 ? 1 : -1) * 0.3); }
      const dy = Math.atan2(Math.sin(c.heading + rockOff - c.yaw), Math.cos(c.heading + rockOff - c.yaw));
      const dyA = dy * (1 - Math.exp(-dt * 1.5 * fr.rate));
      c.yaw += dyA;
      // the way on eases up to cruising speed (a hop from rest starts gently, a fright picks up fast)
      c.v += (c.speed * fr.k - c.v) * (1 - Math.exp(-dt * (fr.k > 1 ? 6 : 3)));
      c.x += Math.cos(c.yaw) * c.v * dt;
      c.z += Math.sin(c.yaw) * c.v * dt;
      // a bank from the turn actually made this frame, eased: no snap when the target heading jumps
      const rollT = -Math.max(-0.35, Math.min(0.35, dyA / Math.max(dt, 1e-3) * 0.2));
      c.roll += (rollT - c.roll) * (1 - Math.exp(-dt * 6));
      c.anim += dt * 6.5 * fr.k;
      if (c.state === 'glide' && c.timer <= 0 && inside && !(c.scareT > 0)) { c.state = 'rest'; c.timer = rnd(15, 50); }
    }
    // hugs the bottom: a hand's width up when gliding, on the sand at rest
    const yT = Math.min(sand + (c.state === 'rest' ? S.clearance : S.clearance + 0.12 + 0.04 * Math.sin(c.age * 0.8 + c.phase)), eta - 0.15);
    const vy = (yT - c.y) * (1 - Math.exp(-dt * 2.5));
    c.y += vy;
    // pitch from the motion it actually makes: the slope of its path, and none of it once it has no way on
    // (a ray settling in place sinks flat instead of nosing down)
    const pT = Math.max(-0.35, Math.min(0.35, Math.atan2(vy / Math.max(dt, 1e-3), Math.max(c.v, 0.05)) * 0.5 * Math.min(1, c.v / 0.15)));
    c.pitch += (pT - c.pitch) * (1 - Math.exp(-dt * 3));
    return c.x < -3 || c.x > C.W + 3 || c.z < -3 || c.z > C.L + 3;   // (gone past the walls in any state: no invisible prop lingers)
  }
  // a garibaldi's territory: the side of a rock standing in water of the right depth (the biggest such rock
  // more often than not); failing that a spot in the deeper water
  function pickTerritory() {
    const S = CREATURES.garibaldi;
    // (the diorama's rocks stand in the shallows: 45 cm of water will do, the fish keeps under the surface)
    // (a rock in water shallower than the fish's hover height sent it up the beach, under the bed: 0.9 m or deeper)
    const ok = api.rocks().filter((r) => { const d = api.tide() - api.sandApprox(r.z); return d > 0.9 && d < S.depth[1] + 0.4 && r.x > 0.8 && r.x < C.W - 0.8; });
    if (ok.length) {
      const r = ok[Math.random() < 0.6 ? ok.reduce((b, c, i, a) => (c.s > a[b].s ? i : b), 0) : Math.floor(Math.random() * ok.length)];
      return { x: r.x, z: r.z, r: r.s * 1.25 + 0.22, rock: true };
    }
    // no rock in the water: a spot out in the kelp, the deeper end
    for (let k = 0; k < 30; k++) {
      const z = rnd(2, 9), d = api.tide() - api.sandApprox(z);
      if (d > S.depth[0] + 0.3 && d < S.depth[1]) return { x: rnd(2, C.W - 2), z, r: 0.5, rock: false };
    }
    return { x: C.W / 2, z: 4, r: 0.5, rock: false };
  }
  // the garibaldi holds a territory: swims in to its rock, then hovers at its side, drifting slowly round it,
  // turning to face across the current, with a dart every so often (at an intruder, a bit of drifting food),
  // and after its time leaves the way the others do
  function updateTerritory(c, i, dt) {
    const S = CREATURES[c.species];
    if (!c.hold && strandStep(c, i, dt)) return false;
    c.age += dt; c.timer -= dt;
    if (c.hold) { c.anim += dt * 2.5; return false; }
    const pr = probe(i, 0);
    const sand = pr ? pr.sand : api.sandApprox(c.z);
    const eta = pr ? pr.eta : api.tide();
    const h = c.home;
    let tx, tz, sp;
    if (c.state === 'approach') {
      tx = h.x + Math.cos(c.orbit) * h.r; tz = h.z + Math.sin(c.orbit) * h.r; sp = 0.42;
      if (Math.hypot(tx - c.x, tz - c.z) < 0.25) { c.state = 'hold'; c.timer = rnd(6, 16); }
    } else if (c.state === 'dart') {
      tx = c.dx; tz = c.dz; sp = 0.95;
      if (c.timer <= 0 || Math.hypot(tx - c.x, tz - c.z) < 0.15) { c.state = 'hold'; c.timer = rnd(6, 18); }
    } else if (c.state === 'leave') {
      tx = c.dir > 0 ? C.W + 5 : -5; tz = c.z; sp = 0.4;
    } else {
      // hold: a slow drift round the rock, the orbit angle wandering, a little bob
      c.orbit += dt * (0.06 + 0.05 * Math.sin(c.age * 0.23 + c.phase));
      tx = h.x + Math.cos(c.orbit) * h.r; tz = h.z + Math.sin(c.orbit) * h.r; sp = 0.14;
      // knocked off station (a fright, a long dart): swim back at approach speed, not the hover crawl
      if (Math.hypot(tx - c.x, tz - c.z) > h.r * 0.5 + 0.3) { c.state = 'approach'; sp = 0.42; }
      else if (c.timer <= 0) {
        c.state = 'dart'; c.timer = rnd(1.0, 2.2);
        const a = rnd(0, 6.28), d = rnd(0.5, 1.1);
        c.dx = Math.max(1, Math.min(C.W - 1, c.x + Math.cos(a) * d)); c.dz = Math.max(1, Math.min(C.L - 1, c.z + Math.sin(a) * d));
        if (h.rock && Math.hypot(c.dx - h.x, c.dz - h.z) < h.r * 0.85) { c.dx = tx; c.dz = tz; }
      }
      if (c.age > c.life) { c.state = 'leave'; }
    }
    // steer: face the way it is moving while it moves; hovering, face across the rock (its flank to the viewer)
    const dx = tx - c.x, dz = tz - c.z, dd = Math.hypot(dx, dz);
    let heading = dd > 0.12 ? Math.atan2(dz, dx) : Math.atan2(Math.cos(c.orbit), -Math.sin(c.orbit)) + 0.35 * Math.sin(c.age * 0.4 + c.phase);
    if (c.state === 'approach' && dd > 0.6) heading += 0.25 * Math.sin(c.age * 0.7 + c.phase);   // (a gentle weave on the way in, not a dead-straight line)
    let want = c.state === 'hold' ? Math.min(sp, dd * 0.8) : Math.min(sp, dd * 2 + 0.05);
    const fr = fright(c, heading, dt);
    if (fr.k > 1) { heading = fr.heading; want = 0.9; if (eta - sand < S.depth[0] + 0.15) heading = Math.atan2(-1, (c.x < C.W / 2 ? 1 : -1) * 0.3); }
    const dy = Math.atan2(Math.sin(heading - c.yaw), Math.cos(heading - c.yaw));
    const dyA = dy * (1 - Math.exp(-dt * (c.state === 'dart' || fr.k > 1 ? 6 : 2)));
    c.yaw += dyA;
    c.speed += (want - c.speed) * (1 - Math.exp(-dt * (c.state === 'dart' || fr.k > 1 ? 8 : 2.5)));
    c.x += Math.cos(c.yaw) * c.speed * dt;
    c.z += Math.sin(c.yaw) * c.speed * dt;
    // mid-water at the rock's side, never breaking the surface
    // (never into the sand: in water too shallow for the surface cap the body rests on the bed until it strands)
    const yT = Math.max(Math.min(sand + S.clearance + 0.25 + 0.06 * Math.sin(c.age * 0.6 + c.phase), eta - 0.25), sand + c.T.hb * c.T.s + 0.02);
    const vy = (yT - c.y) * (1 - Math.exp(-dt * 2));
    c.y += vy;
    c.pitch += (Math.atan2(vy / Math.max(dt, 1e-3), Math.max(c.speed, 0.1)) * 0.5 - c.pitch) * (1 - Math.exp(-dt * 3));
    // a bank from the turn actually made this frame, eased: no snap onto its side when the target heading jumps
    const rollT = -Math.max(-0.4, Math.min(0.4, dyA / Math.max(dt, 1e-3) * 0.2));
    c.roll += (rollT - c.roll) * (1 - Math.exp(-dt * 6));
    c.anim += dt * (2.2 + c.speed * 9);   // a slow sway hovering, a proper beat on the move
    return c.state === 'leave' && (c.x < -3 || c.x > C.W + 3);
  }
  function updateCreature(c, i, dt) {
    const S = CREATURES[c.species || c.kind];
    if (!c.hold && strandStep(c, i, dt)) return false;
    if (S.how === 'bed') { return updateBedCreature(c, i, dt); }
    if (S.how === 'territory') { return updateTerritory(c, i, dt); }
    c.age += dt;
    if (c.hold) { c.anim += dt * 5; return false; }   // test bench: holds station, tail still beating
    const pr = probe(i, 0);
    const sand = pr ? pr.sand : api.sandApprox(c.z);
    const eta = pr ? pr.eta : api.tide();
    const depth = eta - sand;
    // wander gently around the travel direction; keep to the depth band; steer clear of rocks
    let heading = (c.dir > 0 ? 0 : Math.PI) + Math.sin(c.age * 0.35 + (c.school ? c.school.phase : c.phase)) * 0.3;
    if (c.school) {
      // a school: the fish hold a loose formation (each a slot beside and behind the group's centre),
      // closing in when they straggle and keeping a body length apart
      const m = c.school.members;
      let cx = 0, cz = 0, n = 0;
      for (const o of m) { if (o.kind === c.kind) { cx += o.x; cz += o.z; n++; } }
      if (n > 1) {
        cx /= n; cz /= n;
        const sx = cx + c.slot[0] * c.dir, sz = cz + c.slot[1];
        const ex = sx - c.x, ez = sz - c.z, ed = Math.hypot(ex, ez);
        if (ed > 0.25) heading += Math.atan2(Math.sin(Math.atan2(ez, ex) - heading), Math.cos(Math.atan2(ez, ex) - heading)) * Math.min(1, (ed - 0.25) * 1.6);
        for (const o of m) {
          if (o === c) continue;
          const ox = c.x - o.x, oz = c.z - o.z, od = Math.hypot(ox, oz);
          if (od < 0.3 && od > 1e-3) heading += Math.sign(ox * Math.sin(c.yaw) - oz * Math.cos(c.yaw) || 1) * (0.3 - od) * 3;
          // and never through one another: a body length apart, eased
          if (od < 0.38 && od > 1e-3) { const push = (0.38 - od) * 1.5 * dt; c.x += ox / od * push; c.z += oz / od * push; }
        }
        const want = CREATURES[c.species].speed * (1 + Math.min(0.6, Math.max(-0.3, (ed - 0.25) * 0.5)));
        c.speed += (want - c.speed) * (1 - Math.exp(-dt * 1.5));
      }
    }
    if (depth < S.depth[0]) heading += c.dir * -0.6;        // too shallow: turn seaward (-z)
    else if (depth > S.depth[1]) heading += c.dir * 0.6;    // too deep: turn toward shore
    heading += rockSteer(c, 1.2, 0.5) * 0.8;
    const fr = fright(c, heading, dt);
    if (fr.k > 1) {
      // bolting, but never up the beach: the shoreward (+z) part of the flee vector is reflected, and the
      // shallower the water the harder the seaward pull, so a splash on the seaward side sends it along the
      // shore and out instead of into the swash to strand
      let fx = Math.cos(fr.heading), fz = Math.sin(fr.heading);
      if (fz > 0) fz *= -0.3;
      fz -= 0.4 * Math.max(0, 1 - (depth - S.depth[0]) / 0.5);
      heading = Math.atan2(fz, fx);
    }
    const dy = Math.atan2(Math.sin(heading - c.yaw), Math.cos(heading - c.yaw));
    const dyA = dy * (1 - Math.exp(-dt * 1.2 * fr.rate));
    c.yaw += dyA;
    const spd = c.speed * fr.k;
    c.x += Math.cos(c.yaw) * spd * dt;
    c.z += Math.sin(c.yaw) * spd * dt;
    // cruise just above the bottom, never breaking the surface
    const yT = Math.max(Math.min(sand + S.clearance + (c.slot ? c.slot[2] + 0.15 : 0) + 0.08 * Math.sin(c.age * 0.5 + c.phase), eta - 0.14), sand + (c.T.hb || 0.1) * c.T.s + 0.02);
    const vy = (yT - c.y) * (1 - Math.exp(-dt * 2));
    c.y += vy;
    c.pitch += (Math.atan2(vy / Math.max(dt, 1e-3), c.speed) * 0.6 - c.pitch) * (1 - Math.exp(-dt * 3));
    // a bank from the turn actually made this frame, eased: no snap onto its side when the target heading jumps
    // (a fright, a rock kick; a refloated fish rights itself from its stranded 1.35 rad roll over half a second)
    const rollT = -Math.max(-0.55, Math.min(0.55, dyA / Math.max(dt, 1e-3) * 0.3));
    c.roll += (rollT - c.roll) * (1 - Math.exp(-dt * 6));
    c.anim += dt * (4.5 + spd * 3);   // tail beat
    return c.dir > 0 ? c.x > C.W + 3 : c.x < -3;     // gone out through the far wall
  }

  // ---- floating props: rigid bodies in the simulated water
  // quaternion helpers (w, x, y, z)
  const qRot = (q, v) => {
    const [w, x, y, z] = q;
    const tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]);
    return [v[0] + w * tx + y * tz - z * ty, v[1] + w * ty + z * tx - x * tz, v[2] + w * tz + x * ty - y * tx];
  };
  const qInvRot = (q, v) => qRot([q[0], -q[1], -q[2], -q[3]], v);
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  // five buoyancy columns: centre (40% of the volume) and bow, stern, port, starboard (15% each)
  const COLS = [[0, 0, 0.4], [0.6, 0, 0.15], [-0.6, 0, 0.15], [0, 0.6, 0.15], [0, -0.6, 0.15]];
  function columns(p) {
    const H = p.T.hull, s = p.T.s;
    return COLS.map(([u, v, f]) => {
      const r = qRot(p.q, [u * H.L * s, 0, v * H.W * s]);
      return { r, x: p.x + r[0], z: p.z + r[2], f };
    });
  }
  const RHO = 1025, G = 9.81, RHO_AIR = 1.2;
  function updateFloat(p, i, dt, wind) {
    const T = p.T, H = T.hull, s = T.s;
    if (!p.q || p.held) return;
    const env = COLS.map((_, k) => probe(i, k));
    if (!env[0]) return;
    // vertical water velocity at each column from how its surface moved since the last probe
    p.etaPrev = p.etaPrev || env.map((e) => (e ? e.eta : 0));
    const wv = env.map((e, k) => (e && e.h > 0.002 ? Math.max(-3, Math.min(3, (e.eta - p.etaPrev[k]) / Math.max(dt, 1e-3))) : 0));
    p.etaPrev = env.map((e) => (e ? e.eta : 0));
    const V = T.vol * s * s * s;                  // displaced volume when fully submerged
    const m = RHO * V * T.rho;                    // mass from mean density
    const a = H.L * s, b = (H.yt - H.yb) * s * 0.5, c = H.W * s;
    const I = [m * (b * b + c * c) / 5, m * (a * a + c * c) / 5, m * (a * a + b * b) / 5];   // ellipsoid inertia (local)
    const hh = (H.yt - H.yb) * s;                 // column height
    const yMid = (H.yt + H.yb) * 0.5 * s;
    // wave-surface slope from the column probes (Froude-Krylov: the pressure gradient pushes the hull)
    const surf = (e) => (e && e.h > 0.002 ? e.eta : -1e3);
    const sub = 8, h = Math.min(dt, 1 / 30) / sub;
    for (let st = 0; st < sub; st++) {
      const F = [0, -m * G, 0], Tq = [0, 0, 0];
      const cols = columns(p);
      const up = qRot(p.q, [0, 1, 0]);
      let subTot = 0;
      cols.forEach((col, k) => {
        const e = env[k] || env[0];
        const ctr = [col.r[0] + up[0] * yMid, col.r[1] + up[1] * yMid, col.r[2] + up[2] * yMid];
        const py = p.y + ctr[1];
        // point velocity
        const pv0 = cross(p.w, ctr);
        const pv = [p.vx + pv0[0], p.vy + pv0[1], p.vz + pv0[2]];
        const f = [0, 0, 0];
        // buoyancy: weight of the water this column displaces
        const eta = surf(e);
        const depthIn = Math.min(Math.max(eta - (py - hh * 0.5), 0), hh);
        const frac = depthIn / hh;
        if (frac > 0) {
          const Vs = V * col.f * frac;
          f[1] += RHO * G * Vs;
          subTot += Vs;
          // water drag, anisotropic in the hull frame (quadratic + a little linear for small speeds).
          // Applied as an exact exponential decay of the relative velocity over the step, using the
          // effective mass at this point (it also has to turn the body), so it can never overshoot.
          const rel = [pv[0] - e.vx, pv[1] - wv[k], pv[2] - e.vz];
          const lr = qInvRot(p.q, rel);
          const area = [2 * c * hh * frac, 4 * a * c, 2 * a * hh * frac];
          const rr = ctr[0] * ctr[0] + ctr[1] * ctr[1] + ctr[2] * ctr[2];
          const mEff = 1 / (1 / (m * col.f) + rr / Math.min(I[0], I[1], I[2]));
          const lf = lr.map((v, ax) => {
            const kd = 0.5 * RHO * T.cd[ax] * area[ax] * col.f * (Math.abs(v) + 0.05) / mEff;
            return -mEff * (1 - Math.exp(-kd * h)) * v / h;
          });
          const wf = qRot(p.q, lf);
          f[0] += wf[0]; f[1] += wf[1]; f[2] += wf[2];
        }
        // sand: stiff contact with Coulomb friction where the hull bottom touches
        const bottom = p.y + col.r[1] + up[1] * H.yb * s;
        const pen = e.sand - bottom;
        if (pen > 0) {
          const kc = m * col.f * 2500, cc = 2 * Math.sqrt(kc * m * col.f) * 0.8;
          const N = Math.max(0, kc * pen - cc * pv[1]);
          f[1] += N;
          const vt = Math.hypot(pv[0], pv[2]);
          if (vt > 1e-4) {
            const mu = e.h > 0.002 ? 0.3 : 0.55;
            const ft = Math.min(mu * N, m * col.f * vt / h);
            f[0] -= ft * pv[0] / vt; f[2] -= ft * pv[2] / vt;
          }
        }
        F[0] += f[0]; F[1] += f[1]; F[2] += f[2];
        const tq = cross(ctr, f);
        Tq[0] += tq[0]; Tq[1] += tq[1]; Tq[2] += tq[2];
      });
      // pressure-gradient (Froude-Krylov) force on the submerged volume, from the surface slope
      const eb = env[1], es = env[2], ep = env[3], eS = env[4];
      if (subTot > 0 && eb && es && ep && eS && eb.h > 0.002 && es.h > 0.002 && ep.h > 0.002 && eS.h > 0.002) {
        const fw = qRot(p.q, [1, 0, 0]), sw = qRot(p.q, [0, 0, 1]);
        const gL = (eb.eta - es.eta) / (1.2 * a), gW = (ep.eta - eS.eta) / (1.2 * c);
        const gx = gL * fw[0] + gW * sw[0], gz = gL * fw[2] + gW * sw[2];
        F[0] -= RHO * G * subTot * gx; F[2] -= RHO * G * subTot * gz;
      }
      // wind on the part above water
      const exposed = Math.max(0, 1 - subTot / V) * T.air;
      F[2] += 0.5 * RHO_AIR * 1.0 * (a * hh * 2) * exposed * wind * Math.abs(wind) * 2.0;
      // integrate (semi-implicit Euler)
      p.vx += F[0] / m * h; p.vy += F[1] / m * h; p.vz += F[2] / m * h;
      const lt = qInvRot(p.q, Tq);
      const lw = qInvRot(p.q, p.w);
      // gyroscopic term + torque, in the body frame
      const Iw = [I[0] * lw[0], I[1] * lw[1], I[2] * lw[2]];
      const gy = cross(lw, Iw);
      for (let ax = 0; ax < 3; ax++) lw[ax] += (lt[ax] - gy[ax]) / I[ax] * h;
      // a little rotational damping (air + water not captured by the five columns)
      const dmp = Math.exp(-h * (subTot > 0 ? 0.8 : 0.1));
      p.w = qRot(p.q, lw).map((v) => v * dmp);
      p.x += p.vx * h; p.y += p.vy * h; p.z += p.vz * h;
      const [qw, qx, qy, qz] = p.q, [wx, wy, wz] = p.w;
      // dq/dt = 0.5 (0, w) * q for a world-frame angular velocity
      const dq = [-qx * wx - qy * wy - qz * wz, qw * wx + wy * qz - wz * qy, qw * wy + wz * qx - wx * qz, qw * wz + wx * qy - wy * qx];
      const nq = p.q.map((v, k) => v + dq[k] * 0.5 * h);
      const nl = Math.hypot(...nq) || 1;
      p.q = nq.map((v) => v / nl);
    }
    // a blown-up state (bad probe, extreme throw) resets the toy instead of losing it
    if (![p.x, p.y, p.z, p.vx, p.vy, p.vz, ...p.q, ...p.w].every(Number.isFinite)) {
      p.y = Math.max(api.tide(), api.sandApprox(p.z)) + 0.5; p.vx = p.vy = p.vz = 0; p.q = [1, 0, 0, 0]; p.w = [0, 0, 0];
      if (!Number.isFinite(p.x)) p.x = C.W / 2;
      if (!Number.isFinite(p.z)) p.z = 20;
    }
    // heading for the probes and for the pick test
    const fw = qRot(p.q, [1, 0, 0]);
    p.yaw = Math.atan2(fw[2], fw[0]);
  }

  // footprint: a capsule along the toy's length (half-length L - W, radius W) for hulls
  function footprint(p) {
    const T = p.T;
    if (!T.hull) { const r = T.ext * T.s; return { ax: p.x, az: p.z, bx: p.x, bz: p.z, r }; }
    const hl = Math.max(0, T.hull.L - T.hull.W) * T.s, c = Math.cos(p.yaw), s = Math.sin(p.yaw);
    return { ax: p.x - c * hl, az: p.z - s * hl, bx: p.x + c * hl, bz: p.z + s * hl, r: T.hull.W * T.s };
  }
  // closest point on segment a-b to (x, z)
  function segClosest(f, x, z) {
    const dx = f.bx - f.ax, dz = f.bz - f.az, l2 = dx * dx + dz * dz;
    const t = l2 > 1e-9 ? Math.max(0, Math.min(1, ((x - f.ax) * dx + (z - f.az) * dz) / l2)) : 0;
    return [f.ax + dx * t, f.az + dz * t];
  }
  function collide(p) {
    const fp = footprint(p);
    const rad = fp.r;
    for (const r of api.rocks()) {
      const [cx, cz] = segClosest(fp, r.x, r.z);
      const dx = cx - r.x, dz = cz - r.z, d = Math.hypot(dx, dz), min = rad + r.s * 0.8;
      if (d < min && d > 1e-4) {
        const push = (min - d) / d;
        p.x += dx * push; p.z += dz * push;
        const vn = (p.vx * dx + p.vz * dz) / d;
        if (vn < 0) { p.vx -= 1.3 * vn * dx / d; p.vz -= 1.3 * vn * dz / d; }
      }
    }
    // walls: keep both ends of the footprint inside
    const minX = Math.min(fp.ax, fp.bx) - rad, maxX = Math.max(fp.ax, fp.bx) + rad;
    const minZ = Math.min(fp.az, fp.bz) - rad, maxZ = Math.max(fp.az, fp.bz) + rad;
    if (minX < 0) { p.x -= minX; p.vx = Math.abs(p.vx) * 0.3; }
    if (maxX > C.W) { p.x -= maxX - C.W; p.vx = -Math.abs(p.vx) * 0.3; }
    if (minZ < 0) { p.z -= minZ; p.vz = Math.abs(p.vz) * 0.3; }
    if (maxZ > C.L) { p.z -= maxZ - C.L; p.vz = -Math.abs(p.vz) * 0.3; }
  }

  // ---- birds
  const birds = [];
  let gullTimer = rnd(15, 40), pelTimer = rnd(70, 160), clock = 0;
  function spawnGull() {
    const dir = Math.random() < 0.5 ? 1 : -1;
    const z = rnd(8, 28);
    birds.push({ type: 0, x: dir > 0 ? -25 : C.W + 25, y: api.tide() + rnd(6, 10), z, heading: dir > 0 ? rnd(-0.25, 0.25) : Math.PI + rnd(-0.25, 0.25),
      speed: rnd(7, 9), L: 0.45, t0: clock, phase: rnd(0, 6), called: false, size: 1 });
  }
  // brown pelicans: a V skimming low over the surf, flaps rippling back through the line
  function spawnPelicans() {
    const n = 5 + Math.floor(Math.random() * 5);
    const dir = Math.random() < 0.5 ? 1 : -1;
    const z0 = rnd(12, 18), y0 = api.tide() + rnd(1.3, 2.2), x0 = dir > 0 ? -30 : C.W + 30;
    for (let k = 0; k < n; k++) {
      const rank = Math.ceil(k / 2), side = k % 2 ? 1 : -1;
      birds.push({ type: 1, x: x0 - dir * rank * 1.7, y: y0 + rnd(-0.1, 0.1) + rank * 0.05, z: z0 + dir * side * rank * 1.35,   // (the slot each follower steers for, so the line starts settled)
        heading: dir > 0 ? 0 : Math.PI, speed: 6.5, L: 1.2, t0: clock, k, dir, z0, y0, phase: rnd(0, 6), whooshed: false, size: 1 });
    }
  }
  function updateBirds(dt) {
    clock += dt;
    gullTimer -= dt; pelTimer -= dt;
    if (gullTimer <= 0) { gullTimer = rnd(45, 100); if (api.extras()) spawnGull(); }
    if (pelTimer <= 0) { pelTimer = rnd(150, 330); if (api.extras()) spawnPelicans(); }
    const cam = api.camPos();
    for (let i = birds.length - 1; i >= 0; i--) {
      const b = birds[i];
      const t = clock - b.t0;
      if (b.type === 0) {
        // flap for a bit, glide for a bit, wander gently
        b.heading += Math.sin(t * 0.4 + b.phase) * 0.12 * dt;
        const cyc = (t + b.phase) % 4;
        const ss = (a, b0, x) => { const u = Math.max(0, Math.min(1, (x - a) / (b0 - a))); return u * u * (3 - 2 * u); };
        const env = ss(0, 0.25, cyc) * ss(1.4, 1.15, cyc);   // (the bout eases in and out of the glide pose: no wing pop)
        b.flap = 0.18 + env * (Math.sin(cyc * 2 * Math.PI * 3.2) * 0.75 - 0.18);
        b.bank = Math.sin(t * 0.4 + b.phase) * 0.25;
        b.y += Math.sin(t * 0.7 + b.phase) * 0.3 * dt;
        if (!b.called && Math.abs(b.x - cam[0]) < 10) {
          b.called = true;
          const l = api.listen(b.x, b.y, b.z);
          api.audio.gull(l.pan, Math.max(1, l.dist / 8));
        }
      } else {
        // brown pelicans: a line skimming the surf. A flap bout (three or four slow beats) every 6-7 s starts at the
        // leader and ripples back down the line; the bird climbs a little while flapping and sinks through the
        // glide, wings bowed. The leader wanders gently and holds the surf band; each follower steers for its
        // slot behind the bird ahead, so the line whips and settles like a real V instead of a rigid stamp
        // (unhurried: about 6.5 m/s, three slow deep beats then a long glide, every turn eased in)
        const cyc = (t - b.k * 0.4) % 9.5;
        const flapping = cyc > 0 && cyc < 3.4;
        const glide = -0.07 + 0.03 * Math.sin(t * 0.6 + b.k);
        const envP = flapping ? Math.sin(Math.min(1, cyc / 0.6) * Math.PI / 2) * Math.max(0, Math.min(1, (3.4 - cyc) / 0.5)) : 0;
        b.flap = glide + envP * (Math.sin(cyc * 2 * Math.PI * 0.9) * 0.45 - glide);   // (eased in and out of the glide pose)
        const ahead = b.k === 0 ? null : birds.find((o) => o.type === 1 && o.t0 === b.t0 && o.k === (b.k <= 2 ? 0 : b.k - 2));
        if (!ahead) {
          b.heading += Math.sin(t * 0.17 + b.phase) * 0.04 * dt - b.dir * (b.z - b.z0) * 0.008 * dt;
          const yT = b.y0 + 0.3 * Math.sin(t * 0.3 + b.phase) + (flapping ? 0.25 : -0.1);
          b.y += (yT - b.y) * 0.35 * dt;
          b.speed += (6.5 - b.speed) * 0.3 * dt;
        } else {
          const side = b.k % 2 ? 1 : -1;
          const fx = Math.cos(ahead.heading), fz = Math.sin(ahead.heading);
          const sx = ahead.x - fx * 1.7 - fz * side * 1.35, sz = ahead.z - fz * 1.7 + fx * side * 1.35;
          const want = Math.atan2(sz - b.z, sx - b.x);
          let dh = want - b.heading; dh = Math.atan2(Math.sin(dh), Math.cos(dh));
          const gap = Math.hypot(sx - b.x, sz - b.z);
          b.heading += Math.max(-0.35, Math.min(0.35, dh * Math.min(1, gap))) * 0.9 * dt;
          // along the line: close a gap, ease off when crowding the slot
          const along = (sx - b.x) * Math.cos(b.heading) + (sz - b.z) * Math.sin(b.heading);
          b.speed += ((ahead.speed + Math.max(-1.2, Math.min(1.5, along * 0.8))) - b.speed) * 1.0 * dt;
          const yT = ahead.y + 0.05 + 0.08 * Math.sin(t * 0.5 + b.k) + (flapping ? 0.12 : -0.05);
          b.y += (yT - b.y) * 0.5 * dt;
        }
        b.bank = Math.max(-0.25, Math.min(0.25, (b.bankV = (b.bankV || 0) + ((b.heading - (b.lastH ?? b.heading)) / Math.max(dt, 1e-3) * 0.5 - (b.bankV || 0)) * 1.5 * dt)));
        b.lastH = b.heading;
        if (!b.whooshed && Math.hypot(b.x - cam[0], b.y - cam[1], b.z - cam[2]) < 12) {
          b.whooshed = true;
          api.audio.wings(api.listen(b.x, b.y, b.z).pan, 1);
        }
      }
      b.x += Math.cos(b.heading) * b.speed * dt;
      b.z += Math.sin(b.heading) * b.speed * dt;
      if (b.x < -45 || b.x > C.W + 45 || b.z < -30 || b.z > C.L + 30) birds.splice(i, 1);
    }
  }

  function update(dt, wind) {
    if (dt <= 0) return;
    const extras = api.extras();
    for (const k in CREATURES) {
      creatureTimers[k] -= dt;
      if (creatureTimers[k] <= 0) { creatureTimers[k] = rnd(...CREATURES[k].every) * 60 * clockScale(CREATURES[k]); if (extras) spawnCreature(k); }
    }
    const gone = [];
    for (const p of props) if (p.creature) { p.px = p.x; p.py = p.y; p.pz = p.z; }
    props.forEach((p, i) => {
      if (p.creature) { if (updateCreature(p, i, dt)) { gone.push(i); if (p.school) p.school.members = p.school.members.filter((o) => o !== p); } }
      else if (p.kind === 'crab') updateCrab(p, i, dt);
      else updateFloat(p, i, dt, wind);
    });
    for (let k = gone.length - 1; k >= 0; k--) props.splice(gone[k], 1);
    separate(dt);
    for (const p of props) if (p.creature && p.px !== undefined) { p.vx = (p.x - p.px) / dt; p.vy = (p.y - p.py) / dt; p.vz = (p.z - p.pz) / dt; }
    // safety net: anything that ended up at an invalid position is put back instead of vanishing
    for (const p of props) {
      if ([p.x, p.y, p.z, p.yaw, p.pitch, p.roll].every(Number.isFinite)) continue;
      if (!Number.isFinite(p.x)) p.x = C.W / 2;
      if (!Number.isFinite(p.z)) p.z = 14;
      p.y = p.creature ? api.sandApprox(p.z) + 0.3 : Math.max(api.tide(), api.sandApprox(p.z)) + 0.3;
      p.yaw = Number.isFinite(p.yaw) ? p.yaw : 0; p.pitch = 0; p.roll = 0; p.vx = p.vy = p.vz = 0;
    }
    for (let a = 0; a < props.length; a++) {
      const p = props[a];
      if (p.kind === 'crab' || p.creature) continue;
      collide(p);
      for (let b = a + 1; b < props.length; b++) {   // toys bump into each other
        const q = props[b];
        if (q.kind === 'crab' || q.creature) continue;
        // capsule vs capsule: closest points (two passes is plenty for these short segments)
        const fa = footprint(p), fb = footprint(q);
        let [ax, az] = segClosest(fa, q.x, q.z);
        let [bx, bz] = segClosest(fb, ax, az);
        [ax, az] = segClosest(fa, bx, bz);
        const dx = bx - ax, dz = bz - az, d = Math.hypot(dx, dz), min = fa.r + fb.r;
        if (d < min && d > 1e-4) {
          const push = (min - d) / d * 0.5;
          p.x -= dx * push; p.z -= dz * push; q.x += dx * push; q.z += dz * push;
        }
      }
    }
    updateBirds(dt);
  }

  // GPU upload: per prop (pos, s) (row0, type) (row1, anim) (row2, 0); rows = world -> local
  function writeProps(out) {
    out.fill(0);
    props.slice(0, MAXP).forEach((p, i) => {
      if (p.q) {   // rigid body: rows are the body axes in world space
        const f = qRot(p.q, [1, 0, 0]), u = qRot(p.q, [0, 1, 0]), z = qRot(p.q, [0, 0, 1]);
        out.set([p.x, p.y, p.z, p.T.s, ...f, p.T.t, ...u, p.anim, ...z, 0], i * 16);
        return;
      }
      const cp = Math.cos(p.pitch), sp = Math.sin(p.pitch);
      const f = [Math.cos(p.yaw) * cp, sp, Math.sin(p.yaw) * cp];
      let s = [-f[2], 0, f[0]];   // horizontal right
      const sl = Math.hypot(s[0], s[2]) || 1; s = [s[0] / sl, 0, s[2] / sl];
      let u = [s[1] * f[2] - s[2] * f[1], s[2] * f[0] - s[0] * f[2], s[0] * f[1] - s[1] * f[0]];
      if (u[1] < 0) u = u.map((v) => -v);
      const cr = Math.cos(p.roll), sr = Math.sin(p.roll);
      const u2 = [u[0] * cr + s[0] * sr, u[1] * cr + s[1] * sr, u[2] * cr + s[2] * sr];
      const z = [f[1] * u2[2] - f[2] * u2[1], f[2] * u2[0] - f[0] * u2[2], f[0] * u2[1] - f[1] * u2[0]];
      out.set([p.x, p.y, p.z, p.T.s, ...f, p.T.t, ...u2, p.anim, ...z, p.variant || 0], i * 16);
    });
  }
  // GPU upload for the kelp: the swimming bodies, (pos, radius) (axis, half length) (velocity, 0)
  function writeBodies(out) {
    out.fill(0);
    let n = 0;
    for (const p of props) {
      if (!p.creature || n >= 16) continue;
      const cp = Math.cos(p.pitch), s = p.T.s;
      out.set([p.x, p.y, p.z, s * (p.T.push || Math.max(p.T.hw, p.T.hb)) * 1.1 + 0.02, Math.cos(p.yaw) * cp, Math.sin(p.pitch), Math.sin(p.yaw) * cp, s * 0.95, p.vx || 0, p.vy || 0, p.vz || 0, 0], n * 12);
      n++;
    }
    return n;
  }
  // GPU upload: per bird (pos, flap) (heading, type, length, bank)
  function writeBirds(out) {
    out.fill(0);
    birds.slice(0, 16).forEach((b, i) => out.set([b.x, b.y, b.z, b.flap || 0, b.heading, b.type, b.L, b.bank || 0], i * 8));
    return Math.min(16, birds.length);
  }
  function pick(ray) {
    let best = -1, bt = 1e9;
    props.forEach((p, i) => {
      if (p.creature) return;   // wild animals can't be grabbed
      const fp = footprint(p);
      const rad = fp.r * 1.15 + (p.kind === 'crab' ? 0.1 : 0);
      for (let k = 0; k <= 4; k++) {
        const cx = fp.ax + (fp.bx - fp.ax) * k / 4, cz = fp.az + (fp.bz - fp.az) * k / 4;
        const oc = [ray.ro[0] - cx, ray.ro[1] - p.y, ray.ro[2] - cz];
        const b = oc[0] * ray.rd[0] + oc[1] * ray.rd[1] + oc[2] * ray.rd[2];
        const cc = oc[0] * oc[0] + oc[1] * oc[1] + oc[2] * oc[2] - rad * rad;
        const disc = b * b - cc;
        if (disc < 0) continue;
        const t = -b - Math.sqrt(disc);
        if (t > 0 && t < bt) { bt = t; best = i; }
      }
    });
    return best;
  }
  return { TYPES, props, add, remove, canAdd, count, queries, setProbes, update, writeProps, writeBirds, writeBodies, scare, strand, pick, onDig, startle,
    spawnGull, spawnPelicans, birds, spawnCreature, sightings, creatures: CREATURES, timers: creatureTimers, clock: () => clock };
};
