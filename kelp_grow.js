// One giant-kelp plant grown by rule: the loop body of main.js growKelpForest, moved here so the beach and the map test grow
// plants by the same code. The call order of r() is the beach's own, so the beach's random stream, and its forest, do not change
// (checked by SHA-256 of the two arrays; see research_notes/Asset unification/step1_log.md).
//   r: the random stream. pl: { x, z, rank, juv }, gets f0, f1. G: lengths and counts, in the units of the host.
//   C: KNF, KMAXN. out: { fr, nf, nb, addFrond(rec), addBlade(rec) } (the host's records). Dreal: still water depth here, real metres.
window.growPlant = function growPlant(r, pl, G, C, out, Dreal) {
  const rr = (a) => a[0] + (a[1] - a[0]) * r();
  const gauss = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(6.2832 * r());
  const { addFrond, addBlade, fr } = out;
  pl.f0 = out.nf;
  const vig = 0.85 + 0.3 * r();
  const nFr = pl.juv ? 1 + (r() < 0.5 ? 1 : 0) : G.fixedFronds ? G.fixedFronds : Math.min(G.frondsMax, Math.max(3, Math.round(G.frondsMedian * Math.exp(0.45 * gauss()))));
  const hold = pl.juv ? G.holdJuv[0] + G.holdJuv[1] * r() : G.hold[0] + G.hold[1] * r();
  // forked reproductive blades round the holdfast, on a short stub (adults); a young plant's holdfast
  if (pl.juv) addFrond([pl.x, pl.z, G.stubJuv[0], 2, out.nb, 0, G.stubJuv[1], pl.rank, pl.x, pl.z, hold, r()]);
  else {
    const f = addFrond([pl.x, pl.z, G.stub[0], 2, out.nb, 0, G.stub[1], pl.rank, pl.x, pl.z, hold, r()]);
    const ns = Math.round(rr(G.sporophylls));
    let c = 0;
    for (let j = 0; j < ns; j++) c += addBlade([f, G.sporoAt[0] + G.sporoAt[1] * r(), G.sporoLen[0] + G.sporoLen[1] * r(), G.sporoW[0] + G.sporoW[1] * r(), 0.65, j * 2.39996 + r() * 0.4, r(), 2]);
    fr[f * 12 + 5] = c;
  }
  for (let k = 0; k < nFr && out.nf < C.KNF; k++) {
    // age from the standing-frond distribution (survival curve), a few just starting
    let age;
    if (pl.juv) age = -6 + 16 * r();   // a young plant: short fronds
    else if (k < G.youngFronds) age = -6 * r();   // still under 1 m (real)
    else do { age = r() * 2.4 * G.life; } while (r() > Math.exp(-Math.pow(age / G.life, G.lifeK)));
    const v = Math.max(0.05, G.elong[0] + G.elong[1] * gauss()) * vig;
    const capLen = G.cap * Dreal;
    let Lreal = 1 + v * age, stopped = 0;
    if (Lreal > capLen) { stopped = age - (capLen - 1) / v; Lreal = capLen; }   // days since it stopped
    Lreal = Math.max(Lreal, 0.25);
    const L = Lreal * G.scale;
    // rendered blades, each standing for 'dpb' days of blade production at the tip
    const grown = Math.max(age, 0) + 7 - stopped;   // days of growth
    const n = Math.max(2, Math.min(G.blades, Math.round(L / G.bladeSpacing)));
    const dpb = Math.max(grown, 1) / n;
    const raw = [], blades = [];
    let sum = 0;
    for (let j = 0; j < n; j++) {
      const tau = stopped + (j + 0.5) * dpb;   // blade age (days)
      const seg = 1 - Math.exp(-tau / G.internodeT);   // segments lengthen for ~8 days
      raw.push(seg); sum += seg;
      blades.push(tau);
    }
    const basal = Math.min(G.basal[0] + G.basal[1] * r(), L * 0.3);
    const nn = Math.min(C.KMAXN, Math.max(2, Math.ceil(L / G.seg) + 1));
    const th = r() * 6.2832, off = 0.6 * hold * (0.5 + 0.5 * r());
    const f = addFrond([pl.x + Math.cos(th) * off, pl.z + Math.sin(th) * off, L / (nn - 1), nn,
      out.nb, 0, G.stipeR[0] + G.stipeR[1] * vig, pl.rank, pl.x, pl.z, 0, r()]);
    const full = rr(G.bladeLen) * vig;
    let twist = r() * 6.2832;
    let sTip = 0, c = 0, last = -1;
    for (let j = 0; j < n; j++) if (blades[j] < rr(G.bladeShed)) last = j;
    for (let j = 0; j < n; j++) {
      const tau = blades[j];
      const s = L - sTip;
      sTip += (L - basal) * raw[j] / sum;
      if (tau > rr(G.bladeShed)) continue;   // dropped off
      const apical = j === 0 && !stopped;
      const t = Math.min(tau / G.bladeGrowT, 1);
      let len = apical ? G.apical[0] + G.apical[1] * r() : Math.max(G.bladeMin, full * t * t * (3 - 2 * t));
      if (len < G.bladeSkip) continue;
      const kind = apical ? 1 : j >= last - 1 ? 2 : 0;   // the lowest blades carry no float
      // blades leave one side of the stipe, but the stipe twists as it grows, irregularly, so they
      // end up facing every way
      twist += 0.7 + 1.0 * r();
      c += addBlade([f, Math.max(0, s), Math.min(len, G.bladeCap), len * (0.085 + 0.03 * r()) + G.bladeW0, Math.min(tau / 80, 1.2), twist, r(), kind]);
    }
    fr[f * 12 + 5] = c;
  }
  pl.f1 = out.nf;
};
