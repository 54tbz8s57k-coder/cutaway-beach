// A different sunset every day, the same for everyone on the same date. A pure function of the calendar date: the
// day's weather regime comes from a monthly table anchored on 20 years of sunset-hour observations at San Diego,
// then aerosol, cloud and wind are drawn given that regime. The sun's path comes from the date and is never random.
// Numbers and their evidence: reports/La Jolla sunset rendering physics.md. Regime weights and persistence are estimates.
(function () {
  const SALT = 0x1a70115a;   // bump only for a deliberate change of every day's sky
  function hash(a, b, c) {   // Murmur3 finaliser over three integers
    let h = SALT ^ Math.imul(a | 0, 0xcc9e2d51);
    h = Math.imul((h << 13) | (h >>> 19), 5) + 0xe6546b64 | 0;
    h ^= Math.imul(b | 0, 0x1b873593); h = Math.imul((h << 13) | (h >>> 19), 5) + 0xe6546b64 | 0;
    h ^= Math.imul(c | 0, 0xcc9e2d51); h ^= h >>> 16; h = Math.imul(h, 0x85ebca6b); h ^= h >>> 13; h = Math.imul(h, 0xc2b2ae35); h ^= h >>> 16;
    return h >>> 0;
  }
  const STREAM = { regime: 1, stay: 2, latent: 3, shapes: 4, art: 5, rare: 6, cand: 7 };
  const U = (s, d, k = 0) => hash(STREAM[s] * 7919 + k * 104729, d, k) / 4294967296;
  const N = (s, d, k = 0) => {   // a standard normal
    const a = Math.max(U(s, d, k * 2 + 1), 1e-9), b = U(s, d, k * 2 + 2);
    return Math.sqrt(-2 * Math.log(a)) * Math.cos(2 * Math.PI * b);
  };
  // the monthly tables, read at the day of the year through a periodic spline so 31 January doesn't jump
  function periodic(t, doy) {
    const x = ((doy - 15.2) / 30.44 % 12 + 12) % 12, i = Math.floor(x), f = x - i;
    const p = (k) => t[(i + k + 12) % 12];
    const a = p(-1), b = p(0), c = p(1), d = p(2);
    return b + 0.5 * f * (c - a + f * (2 * a - 5 * b + 4 * c - d + f * (3 * (b - c) + d - a)));
  }
  // AERONET La_Jolla Level 2.0 (computed from the record): median AOD at 500 nm, spread in ln, Angstrom exponent
  const AOD50 = [0.05, 0.059, 0.084, 0.099, 0.108, 0.131, 0.127, 0.131, 0.125, 0.085, 0.065, 0.05];
  const AODS = [0.68, 0.62, 0.35, 0.49, 0.57, 0.36, 0.59, 0.58, 0.81, 0.58, 0.5, 0.56];
  const AE = [0.81, 0.66, 0.69, 0.71, 0.72, 1.05, 1.08, 1.08, 1.05, 0.88, 0.88, 0.81];
  // KSAN sunset METARs: median stratus base, feet
  const BASEFT = [2300, 2750, 2000, 2000, 1900, 1500, 1400, 1500, 1800, 2000, 2100, 2550];
  // inversion base (about the cloud top), km: 730 m in early spring falling to 400 m in midsummer, Miramar soundings
  const INV = [0.72, 0.73, 0.73, 0.7, 0.62, 0.5, 0.42, 0.4, 0.45, 0.55, 0.65, 0.7];
  // buoy 46225 and the Scripps Pier at sunset: median significant height m, period s, mean direction deg, wind m/s
  const HS = [1.11, 0.94, 1.04, 1.05, 1.14, 0.89, 0.89, 0.87, 0.92, 0.86, 0.89, 1.03];
  const TP = [13.3, 13.3, 13.3, 13.3, 14.3, 14.3, 14.3, 14.3, 14.3, 14.3, 13.3, 13.3];
  const MWD = [273, 264, 253, 239, 208, 205, 202, 202, 204, 209, 250, 270];
  const WIND = [2.4, 2.8, 2.9, 2.8, 2.3, 2.4, 1.9, 2.0, 2.3, 1.8, 2.3, 2.1];
  // the day's regime: S solid stratus, B broken marine, C cirrus and mid, M monsoon, F frontal, P post-frontal, A dry offshore, K blank, Z smoke
  const REGIMES = ['S', 'B', 'C', 'M', 'F', 'P', 'A', 'K', 'Z'];
  const NAMES = { S: 'Marine layer', B: 'Broken marine cloud', C: 'High and middle cloud', M: 'Monsoon moisture', F: 'Front passing', P: 'Clearing behind a front', A: 'Santa Ana', K: 'Clear sky', Z: 'Wildfire smoke' };
  const W = [
    [10, 20, 15, 0, 18, 12, 20, 5, 0], [14, 22, 13, 0, 17, 12, 15, 7, 0], [18, 28, 11, 0, 16, 11, 9, 7, 0], [30, 30, 9, 0, 10, 7, 7, 7, 0],
    [46, 31, 4, 0, 6, 4, 3, 6, 0], [44, 42, 3, 1, 2, 1, 1, 5, 1], [26, 50, 5, 9, 1, 0, 0, 7, 2], [19, 52, 6, 11, 1, 0, 0, 8, 3],
    [15, 50, 7, 10, 3, 1, 2, 9, 3], [19, 34, 7, 2, 5, 3, 14, 13, 3], [12, 24, 13, 0, 14, 9, 20, 7, 1], [13, 22, 18, 0, 17, 11, 15, 4, 0]];
  // chance the regime holds from yesterday (METAR class persistence, rounded)
  const STAY = { S: 0.55, B: 0.6, C: 0.25, M: 0.3, F: 0.12, P: 0.12, A: 0.5, K: 0.15, Z: 0.7 };
  const doyOf = (d) => { const dt = new Date(Date.UTC(1970, 0, 1 + d)); return Math.floor((dt - Date.UTC(dt.getUTCFullYear(), 0, 1)) / 864e5) + 1; };
  function draw(d, stream) {
    const doy = doyOf(d), w = REGIMES.map((_, i) => periodic(W.map((r) => r[i]), doy)).map((v) => Math.max(v, 0));
    let u = U(stream, d) * w.reduce((a, b) => a + b, 0);
    for (let i = 0; i < w.length; i++) { u -= w[i]; if (u <= 0) return REGIMES[i]; }
    return 'B';
  }
  // Markov chain with a stationary distribution equal to the month's table: from observed next-day persistence q to hold probability
  // p = (q - w) / (1 - w). A pure function of the date: the chain always restarts 30 days back, whichever day was asked for first
  const memo = new Map();
  function regimeOf(d) {
    if (memo.has(d)) return memo.get(d);
    let r = draw(d - 30, 'regime');
    for (let e = d - 29; e <= d; e++) {
      const doy = doyOf(e), w = REGIMES.map((_, i) => Math.max(periodic(W.map((row) => row[i]), doy), 0)), tot = w.reduce((a, b) => a + b, 0);
      const wp = w[REGIMES.indexOf(r)] / tot;
      const hold = Math.max(0, (STAY[r] - wp) / Math.max(1 - wp, 1e-3));
      let next = draw(e, 'regime');
      if (r === 'F' && U('stay', e, 1) < 0.33) next = 'P';   // the sky clears behind a front
      else if (wp > 0.005 && U('stay', e) < hold) next = r;
      r = next;
    }
    memo.set(d, r);
    return r;
  }
  const lerp = (a, b, t) => a + (b - a) * t;
  const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
  const ft = (v) => v * 0.0003048;
  // a stateless AR(1) from hashes: slow weather without storing anything
  function latent(c, d, rho) { let z = 0, a = 1; for (let k = 0; k < 10; k++) { z += a * N('latent', d - k, c); a *= rho; } return z * Math.sqrt(1 - rho * rho); }
  function candidate(d, k) {
    const doy = doyOf(d), rg = regimeOf(d);
    const u = (i) => U('cand', d, k * 37 + i), n = (i) => N('cand', d, k * 37 + i);
    const zA = latent(1, d, 0.5);
    const winter = 0.5 + 0.5 * Math.cos(2 * Math.PI * (doy - 15) / 365);
    const base = { A: 0.038, F: 0.078, P: 0.056 + 0.019 * (1 - winter), M: periodic(AOD50, doy) * 1.4, C: periodic(AOD50, doy) * 0.95 }[rg] ?? periodic(AOD50, doy);
    let aod = base * Math.exp(periodic(AODS, doy) * 0.75 * zA);
    if (rg === 'A') aod = Math.min(aod, 0.1);
    const o = { regime: rg, aod: clamp(aod, 0.015, 0.5), alpha: periodic(AE, doy) + n(1) * 0.15, low: 0, base: ft(periodic(BASEFT, doy) * Math.exp(n(2) * 0.28)), lowTau: lerp(6, 18, u(3)),
      mid: 0, midH: lerp(3, 6, u(4)), midTau: lerp(1.2, 5, u(5)), midSheet: 0, high: 0, highH: lerp(8.5, 11, u(6)), highTau: lerp(0.12, 0.6, u(7)), gap: 0, smoke: 0, smokeZ: lerp(1.5, 5, u(8)), saod: 0, fog: false };
    const a = (i, lo, hi) => lerp(lo, hi, u(i));
    switch (rg) {
      case 'S': o.low = a(10, 0.78, 1); o.high = a(11, 0, 0.3); o.gap = U('rare', d, 7) < 0.15 ? a(13, 25, 150) : 0; break;
      case 'B': o.low = a(10, 0.12, 0.55); o.mid = u(11) < 0.3 ? a(12, 0.1, 0.35) : 0; o.high = u(13) < 0.45 ? a(14, 0.1, 0.5) : 0; break;
      case 'C': o.low = a(10, 0, 0.18); o.mid = a(11, 0.1, 0.55); o.high = a(12, 0.25, 0.85); break;
      case 'M': o.low = a(10, 0.05, 0.35); o.mid = a(11, 0.25, 0.7); o.high = a(12, 0.3, 0.9); o.base = ft(a(13, 1000, 1500)); o.midH = a(14, 3.3, 5); o.aod = clamp(a(15, 0.13, 0.28), 0.05, 0.5); o.alpha = 1.05; break;
      case 'F': o.low = a(10, 0.35, 0.9); o.mid = a(11, 0.4, 1); o.midSheet = a(12, 0.4, 1); o.midTau = a(13, 4, 14); o.high = a(14, 0.3, 0.9); o.base = ft(2500); o.gap = U('rare', d, 8) < 0.25 ? a(16, 40, 200) : 0; break;
      case 'P': o.low = a(10, 0.1, 0.45); o.base = ft(a(11, 3000, 5000)); o.mid = u(12) < 0.4 ? a(13, 0.05, 0.3) : 0; o.high = u(14) < 0.4 ? a(15, 0.05, 0.3) : 0; o.alpha = 0.65; break;
      case 'A': o.low = u(10) < 0.2 ? a(11, 0, 0.05) : 0; o.mid = u(12) < 0.15 ? a(13, 0.05, 0.2) : 0; o.high = u(14) < 0.5 ? a(15, 0.05, 0.5) : 0; break;
      case 'K': break;
      case 'Z': o.low = a(10, 0.05, 0.4); o.high = u(11) < 0.4 ? a(12, 0.1, 0.4) : 0; o.smoke = Math.exp(lerp(Math.log(0.25), Math.log(1.6), u(13) * u(13))); o.aod *= 0.7; o.alpha = 1.5; break;
    }
    // rare overlays: a volcanic veil lasts more than a year; it colours every twilight while it lasts
    const epoch = Math.floor(d / 540);
    if (U('rare', epoch) < 0.045) o.saod = lerp(0.03, 0.15, U('rare', epoch, 1));
    if (rg !== 'Z' && U('rare', d, 2) < 0.002) o.smoke = lerp(0.3, 0.9, U('rare', d, 3));   // far smoke on a clear Santa Ana evening has happened
    // dense sea fog: about two nights a month from October to February, under a low inversion, and it can follow a Santa Ana
    const fogP = periodic([0.065, 0.065, 0.03, 0.02, 0.008, 0.005, 0.005, 0.008, 0.02, 0.065, 0.065, 0.065], doy);
    o.fog = (rg === 'S' || rg === 'K' || regimeOf(d - 1) === 'A') && U('rare', d, 9) < fogP * 2.4;
    return o;
  }
  // how strong an evening it should be, from cloud screen, an open line to the sun and clean air. Heuristics, not science:
  // no study relates these to rated beauty, so this only chooses among candidates inside a regime, never the weather itself
  function score(o) {
    const up = 1 - (1 - o.mid) * (1 - o.high);
    const screen = Math.exp(-Math.pow((up - 0.5) / 0.32, 2));
    const block = o.gap > 0 ? 1 - o.low * 0.45 : 1 - Math.pow(o.low, 1.4);
    const clar = Math.exp(-8 * Math.max(o.aod - 0.04, 0));
    const sm = o.smoke > 0 ? Math.exp(-o.smoke * 1.1) * 0.8 + 0.2 : 1;
    return (0.2 + 0.8 * screen) * block * (0.45 + 0.55 * clar) * sm * (o.saod > 0 ? 1.25 : 1);
  }
  const TIERS = [0.137, 0.353, 0.56, 0.816];   // set from ten generated years so about 20, 35, 25, 16 and 4 percent of evenings fall in each
  function dayParams(d) {
    let best = null, bs = -1, kUsed = 0;
    const floor = { S: 0.12, B: 0.25, C: 0.5, M: 0.45, F: 0.15, P: 0.25, A: 0.2, K: 0.1, Z: 0.1 }[regimeOf(d)];
    for (let k = 0; k < 4; k++) {
      const c = candidate(d, k), s = score(c);
      if (s > bs) { best = c; bs = s; kUsed = k; }
      if (s >= floor) break;
    }
    const doy = doyOf(d), o = best;
    const tier = bs > TIERS[3] ? 'Rare' : bs > TIERS[2] ? 'Great' : bs > TIERS[1] ? 'Good' : bs > TIERS[0] ? 'Fair' : 'Muted';
    const windDirT = U('art', d, 1);
    return { ...o, day: d, doy, score: bs, tier, k: kUsed, name: NAMES[o.regime],
      seed: [U('shapes', d, 1), U('shapes', d, 2), U('shapes', d, 3), U('shapes', d, 4)], highAngle: U('shapes', d, 5) * 6.28,
      hs: periodic(HS, doy) * Math.exp(N('art', d, 2) * 0.25), tp: periodic(TP, doy) + N('art', d, 3) * 1.5, mwd: periodic(MWD, doy), wind: periodic(WIND, doy) * Math.exp(N('art', d, 4) * 0.4),
      inv: periodic(INV, doy), windX: 0.25 + 0.3 * windDirT };
  }
  const dayFromDate = (date) => Math.floor(Date.UTC(date.getFullYear(), date.getMonth(), date.getDate()) / 864e5);
  const dateFromDay = (d) => new Date(Date.UTC(1970, 0, 1 + d));
  // the calendar date at La Jolla, wherever the viewer is
  const dayInLaJolla = (date = new Date()) => {
    const p = Object.fromEntries(new Intl.DateTimeFormat('en-US', { timeZone: 'America/Los_Angeles', year: 'numeric', month: 'numeric', day: 'numeric' }).formatToParts(date).map((x) => [x.type, x.value]));
    return Math.floor(Date.UTC(+p.year, +p.month - 1, +p.day) / 864e5);
  };
  window.LJSunset = { dayParams, dayFromDate, dateFromDay, dayInLaJolla, regimeOf, score, REGIMES };
})();
