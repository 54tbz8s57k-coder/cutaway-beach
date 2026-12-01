// Interactive giant-kelp fronds (Macrocystis pyrifera, the kelp of the La Jolla kelp forest): a stipe
// with a blade and a gas bladder (pneumatocyst) at every joint, simulated as a Verlet rope.
//  - water: the bladders make a frond float, so nodes are lifted to the surface and carried by the flow
//  - sand: kelp tissue is a little denser than water, so out of the water it lies limp and heavy, drags
//    with friction and presses a shallow groove (the GPU imprint pass reads restY from here)
//  - air: falls under gravity; grab any node and throw
// Probes (water surface, depth, flow, sand height) come back from the GPU a frame or two late.
window.makeRopes = function makeRopes(C, api) {
  const MAXROPE = 4, N = 24, SEG = 0.1, RAD = 0.008;
  const G = 9.81;
  const ropes = [];
  let probes = null, probeBase = 0;

  function add(x, z, y) {
    if (ropes.length >= MAXROPE) return null;
    const a = Math.random() * Math.PI * 2;
    const nodes = [];
    for (let i = 0; i < N; i++) {
      // laid out in a loose S so it falls into a natural tangle
      const s = (i - N / 2) * SEG * 0.9;
      const bend = Math.sin(i * 0.35) * 0.25;
      const px = x + Math.cos(a) * s - Math.sin(a) * bend, pz = z + Math.sin(a) * s + Math.cos(a) * bend;
      const py = y + Math.sin(i * 0.5) * 0.04;
      nodes.push({ x: px, y: py, z: pz, ox: px, oy: py, oz: pz, contact: 0, restY: -1e3, sand: -1e3 });
    }
    const r = { nodes, held: -1, hx: 0, hy: 0, hz: 0, seed: Math.random() };
    ropes.push(r);
    return r;
  }
  function remove(i) { ropes.splice(i, 1); }

  // probe queries: one per node
  function queries(base) {
    probeBase = base;
    const q = [];
    for (const r of ropes) for (const n of r.nodes) q.push(n.x, n.z, 0, 0);
    return q;
  }
  function setProbes(arr) { probes = arr; }
  function probe(ri, ni) {
    const qi = probeBase + ri * N + ni;
    if (!probes || qi * 8 + 7 >= probes.length) return null;
    const o = qi * 8;
    return { eta: probes[o], h: probes[o + 1], vx: probes[o + 2], vz: probes[o + 3], sand: probes[o + 4] };
  }

  function step(dt) {
    if (dt <= 0) return;
    const sub = 4, h = Math.min(dt, 1 / 30) / sub;
    const rockList = api.rocks ? api.rocks() : [];
    for (let ri = 0; ri < ropes.length; ri++) {
      const r = ropes[ri];
      // environment per node (from the GPU probes, or the smooth beach profile until they arrive)
      const env = r.nodes.map((n, ni) => {
        const p = probe(ri, ni);
        const sand = p ? p.sand : api.sandApprox(n.z);
        const eta = p && p.h > 0.004 ? p.eta : -1e3;
        return { sand, eta, vx: p ? p.vx : 0, vz: p ? p.vz : 0 };
      });
      for (let s = 0; s < sub; s++) {
        for (let ni = 0; ni < N; ni++) {
          const n = r.nodes[ni], e = env[ni];
          let vx = (n.x - n.ox) / h, vy = (n.y - n.oy) / h, vz = (n.z - n.oz) / h;
          n.ox = n.x; n.oy = n.y; n.oz = n.z;
          let ay = -G;
          const dep = e.eta - n.y;
          if (dep > -RAD) {
            // floating: bladders pull the frond up to the surface (net buoyancy ~0.5 g when submerged),
            // and the water drags it along with the flow; heave with the waves comes through eta
            const f = Math.min(1, (dep + RAD) / 0.03);
            ay += G * 1.5 * f;
            const kh = 1 - Math.exp(-4 * f * h), kv = 1 - Math.exp(-6 * f * h);
            vx += (e.vx - vx) * kh; vz += (e.vz - vz) * kh; vy -= vy * kv;
          } else {
            const k = 1 - Math.exp(-0.15 * h);
            vx -= vx * k; vy -= vy * k; vz -= vz * k;
          }
          vy += ay * h;
          if (ni === r.held) continue;
          n.x += vx * h; n.y += vy * h; n.z += vz * h;
        }
        // stiffness: keep links at length (stipes barely stretch), a little bending resistance
        for (let it = 0; it < 10; it++) {
          for (let ni = 0; ni < N - 1; ni++) {
            const a = r.nodes[ni], b = r.nodes[ni + 1];
            const dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z;
            const d = Math.hypot(dx, dy, dz) || 1e-6;
            const c = (d - SEG) / d;
            const wa = ni === r.held ? 0 : 0.5, wb = ni + 1 === r.held ? 0 : 0.5;
            const sw = wa + wb || 1;
            a.x += dx * c * wa / sw; a.y += dy * c * wa / sw; a.z += dz * c * wa / sw;
            b.x -= dx * c * wb / sw; b.y -= dy * c * wb / sw; b.z -= dz * c * wb / sw;
          }
          for (let ni = 0; ni < N - 2; ni += 1) {
            const a = r.nodes[ni], b = r.nodes[ni + 2];
            const dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z;
            const d = Math.hypot(dx, dy, dz) || 1e-6;
            if (d >= SEG * 1.9) continue;   // resists any bend sharper than ~35 deg: curves, not zigzags
            const c = (d - SEG * 1.9) / d * 0.25;
            const wa = ni === r.held ? 0 : 0.5, wb = ni + 2 === r.held ? 0 : 0.5;
            a.x += dx * c * wa; a.y += dy * c * wa; a.z += dz * c * wa;
            b.x -= dx * c * wb; b.y -= dy * c * wb; b.z -= dz * c * wb;
          }
        }
        // ground and walls
        for (let ni = 0; ni < N; ni++) {
          const n = r.nodes[ni], e = env[ni];
          if (ni !== r.held) {
            n.x = Math.min(C.W - 0.03, Math.max(0.03, n.x));
            n.z = Math.min(C.L - 0.03, Math.max(0.03, n.z));
          }
          // rocks: a boulder is close to a sphere of radius 0.8 s round the centre the renderer and the
          // picker use (sandApprox(r.z) + yOff * s, main.js pickRock). A node inside it is pushed out
          // along the normal and loses most of its speed, so a frond drapes over the stone and slides
          // off slowly instead of falling through. No groove is pressed: restY stays the sand height
          if (ni !== r.held) {
            for (const rk of rockList) {
              const cy = api.sandApprox(rk.z) + rk.yOff * rk.s, rr = rk.s * 0.8 + RAD;
              const dx = n.x - rk.x, dy = n.y - cy, dz = n.z - rk.z;
              const d2 = dx * dx + dy * dy + dz * dz;
              if (d2 >= rr * rr) continue;
              const d = Math.sqrt(d2);
              if (d < 1e-4) { n.y = cy + rr; }
              else { const c = rr / d; n.x = rk.x + dx * c; n.y = cy + dy * c; n.z = rk.z + dz * c; }
              n.ox += (n.x - n.ox) * 0.3; n.oy += (n.y - n.oy) * 0.3; n.oz += (n.z - n.oz) * 0.3;
            }
          }
          // resting on sand: sits in its own shallow groove (restY is where the sand was when it landed)
          const dry = e.eta < n.y - RAD;
          if (n.restY < -100 || Math.hypot(n.x - (n.rx ?? 1e9), n.z - (n.rz ?? 1e9)) > 0.02) {
            n.restY = e.sand; n.rx = n.x; n.rz = n.z;
          }
          const press = dry ? 0.01 : 0.004;
          const floor = n.restY - press + RAD;
          if (n.y < floor && ni !== r.held) {
            n.y = floor;
            // friction: heavy limp kelp on dry sand barely slides; on wet sand it slips more
            const k = dry ? 0.35 : 0.12;
            n.ox += (n.x - n.ox) * k; n.oz += (n.z - n.oz) * k;
            n.oy = n.y;
            n.contact = 1;
          } else n.contact = Math.max(0, n.contact - h * 2);
        }
      }
      if (r.held >= 0) {
        const n = r.nodes[r.held];
        n.x = r.hx; n.y = r.hy; n.z = r.hz;
      }
    }
  }

  // GPU data: per rope a bound (centre, radius) then M points on a smooth Catmull-Rom curve through the
  // physics nodes (pos, contact) and M (rest height, seed, link count). The shader draws straight links
  // between these, so the stipe reads as one smooth curve instead of 10 cm kinks.
  const M = 40;
  const STRIDE = 1 + M * 2;
  function sample(r, u) {
    const f = u * (N - 1), i = Math.min(N - 2, Math.floor(f)), t = f - i;
    const P = (k) => r.nodes[Math.max(0, Math.min(N - 1, k))];
    const p0 = P(i - 1), p1 = P(i), p2 = P(i + 1), p3 = P(i + 2);
    const cr = (a, b, c, d) => 0.5 * (2 * b + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (-a + 3 * b - 3 * c + d) * t * t * t);
    return [cr(p0.x, p1.x, p2.x, p3.x), cr(p0.y, p1.y, p2.y, p3.y), cr(p0.z, p1.z, p2.z, p3.z),
      Math.min(p1.contact, p2.contact), p1.restY + (p2.restY - p1.restY) * t];
  }
  const data = new Float32Array(MAXROPE * STRIDE * 4);
  function write() {
    data.fill(0);
    ropes.forEach((r, ri) => {
      const o = ri * STRIDE * 4;
      let cx = 0, cy = 0, cz = 0;
      for (const n of r.nodes) { cx += n.x; cy += n.y; cz += n.z; }
      cx /= N; cy /= N; cz /= N;
      let rad = 0;
      for (const n of r.nodes) rad = Math.max(rad, Math.hypot(n.x - cx, n.y - cy, n.z - cz));
      data.set([cx, cy, cz, rad + 0.33], o);   // + blade reach (~32 cm from the stipe)
      for (let k = 0; k < M; k++) {
        const q = sample(r, k / (M - 1));
        data.set([q[0], q[1], q[2], q[3]], o + 4 + k * 4);
        data.set([q[4], r.seed, M - 1, 0], o + 4 + (M + k) * 4);   // z: link count for the shader loop
      }
    });
    return data;
  }

  // nearest node to a pointer ray, within reach
  function pick(ray) {
    let best = -1, bd = 0.09, bn = -1;
    ropes.forEach((r, ri) => r.nodes.forEach((n, ni) => {
      const ox = n.x - ray.ro[0], oy = n.y - ray.ro[1], oz = n.z - ray.ro[2];
      const t = ox * ray.rd[0] + oy * ray.rd[1] + oz * ray.rd[2];
      if (t <= 0) return;
      const d = Math.hypot(ox - ray.rd[0] * t, oy - ray.rd[1] * t, oz - ray.rd[2] * t) / Math.max(1, t * 0.08);
      if (d < bd) { bd = d; best = ri; bn = ni; }
    }));
    return best >= 0 ? { r: best, n: bn } : null;
  }
  function grab(ri, ni) { const r = ropes[ri]; r.held = ni; const n = r.nodes[ni]; r.hx = n.x; r.hy = n.y; r.hz = n.z; }
  function moveHeld(ri, x, y, z) { const r = ropes[ri]; if (r) { r.hx = x; r.hy = y; r.hz = z; } }
  // let go: the held node keeps the velocity it was moved with (Verlet), clamped to a sane throw.
  // x - ox spans a whole frame of hand motion; spread it over the 4 substeps (max ~7 m/s)
  function release(ri) {
    const r = ropes[ri]; if (!r || r.held < 0) return;
    const n = r.nodes[r.held];
    const cl = (v) => Math.max(-0.03, Math.min(0.03, v / 4));
    n.ox = n.x - cl(n.x - n.ox); n.oy = n.y - cl(n.y - n.oy); n.oz = n.z - cl(n.z - n.oz);
    r.held = -1;
  }
  const anyContact = () => ropes.some((r) => r.nodes.some((n) => n.contact > 0.5));
  return { MAXROPE, N, M, STRIDE, ropes, add, remove, queries, setProbes, step, write, pick, grab, moveHeld, release, anyContact,
    canAdd: () => ropes.length < MAXROPE, count: () => ropes.length };
};
