// Adaptive procedural beach audio.
// No samples: every layer is shaped noise / oscillators, driven by a tiny GPU summary of the
// simulation (4 left-to-right zones x 8 metrics, read ~10x per second). Cost: ~30 Web Audio nodes.
//
// Built for long listening:
//  - every layer has its own long, seamlessly looped noise buffer (shared buffers at slightly different
//    rates beat against each other and are heard as pulsing)
//  - metrics are smoothed before they drive gains, so measurement jitter never flutters the volume
//  - no resonant filters or sustained low tones (no hum); gentle master high/low-pass and soft compression
//
// Layers                      driven by
//   distant surf              deep-water motion (swells with the waves, silent in calm)
//   breaking crash (per zone) breaking intensity (attack only on a real rise)
//   breaking roar body        breaking intensity (low, broadband: the weight of falling water)
//   lip landing whump + hiss  lip landing impulses (one-shots that swell in, never a sharp hit)
//   tube whoosh               active barrel volume (soft, broadband)
//   swash / backwash hiss     thin-water speed on the beach; backwash ducked under the crash
//   foam fizz                 foam amount
//   wind                      wind slider
//   gulls (day)               time of day
//   splash one-shots          user splashes
// a random start position on an exact sample, safely inside the buffer
const sampleOffset = (buf, maxSec = Infinity) => {
  const frames = Math.min(buf.length - 2, Math.floor(maxSec * buf.sampleRate));
  return Math.floor(Math.random() * Math.max(frames, 1)) / buf.sampleRate;
};
window.BeachAudio = class BeachAudio {
  constructor() {
    this.ctx = null;
    this.enabled = true;
    this.volume = 0.7;
    this.zones = [];
    this.nextGull = 6;
    this.calls = [];   // queued bird calls from the scene (pelican wings, gull cries)
  }

  // Must be called from a user gesture (browser autoplay policy).
  start() {
    if (this.ctx) { this.ctx.resume(); return; }
    const ctx = this.ctx = new (window.AudioContext || window.webkitAudioContext)();
    const sr = ctx.sampleRate;

    // long noise with a crossfaded seam so the loop point is inaudible
    const noise = (seconds, kind) => {
      const n = Math.floor(sr * seconds), fade = Math.floor(sr * 0.75);
      const raw = new Float32Array(n + fade);
      let l = 0, b0 = 0, b1 = 0, b2 = 0;
      for (let i = 0; i < raw.length; i++) {
        const w = Math.random() * 2 - 1;
        if (kind === 'brown') { l = (l + 0.02 * w) / 1.02; raw[i] = l * 3.5; }
        else if (kind === 'pink') {   // Paul Kellet's economical pink filter
          b0 = 0.99765 * b0 + w * 0.099046; b1 = 0.963 * b1 + w * 0.2965164; b2 = 0.57 * b2 + w * 1.0526913;
          raw[i] = (b0 + b1 + b2 + w * 0.1848) * 0.2;
        } else raw[i] = w;
      }
      const buf = ctx.createBuffer(1, n, sr);
      const d = buf.getChannelData(0);
      for (let i = 0; i < n; i++) d[i] = raw[i];
      for (let i = 0; i < fade; i++) {   // blend the tail into the head
        const a = i / fade;
        d[i] = raw[i] * Math.sqrt(a) + raw[n + i] * Math.sqrt(1 - a);
      }
      return buf;
    };
    this.white = noise(4, 'white');   // one-shots only
    const crackle = () => {
      const b = ctx.createBuffer(1, sr * 7, sr);
      const d = b.getChannelData(0);
      for (let i = 0; i < d.length; i++) d[i] = Math.random() < 0.0018 ? (Math.random() * 2 - 1) * (0.4 + Math.random()) : 0;
      return b;
    };

    // master chain: gentle band-limiting and soft compression (no pumping)
    // fade in gently: never start at full volume in someone's headphones
    this.master = ctx.createGain();
    this.master.gain.setValueAtTime(0, ctx.currentTime);
    if (this.enabled) this.master.gain.linearRampToValueAtTime(this.volume, ctx.currentTime + 2.5);
    this.startT = ctx.currentTime;
    const hp = ctx.createBiquadFilter(); hp.type = 'highpass'; hp.frequency.value = 40; hp.Q.value = 0.5;
    const lp = ctx.createBiquadFilter(); lp.type = 'lowpass'; lp.frequency.value = 11000; lp.Q.value = 0.5;
    const comp = ctx.createDynamicsCompressor();
    comp.threshold.value = -20; comp.knee.value = 18; comp.ratio.value = 2; comp.attack.value = 0.08; comp.release.value = 0.8;
    // safety limiter after the glue compressor: fast, hard ceiling around -3 dBFS
    const lim = ctx.createDynamicsCompressor();
    lim.threshold.value = -6; lim.knee.value = 0; lim.ratio.value = 20; lim.attack.value = 0.003; lim.release.value = 0.25;
    this.master.connect(hp).connect(lp).connect(comp).connect(lim).connect(ctx.destination);

    // Start offsets must land on an exact sample with explicit loop points: a fractional offset into
    // a looping buffer can make Chrome interpolate past the loop end and emit a NaN, which permanently
    // poisons every filter downstream (heard as a loud buzz, then silence).
    const loop = (buf) => {
      const s = ctx.createBufferSource();
      s.buffer = buf; s.loop = true;
      s.loopStart = 0; s.loopEnd = buf.duration;
      s.start(0, sampleOffset(buf));
      return s;
    };
    const filt = (type, f, q = 0.5) => { const n = ctx.createBiquadFilter(); n.type = type; n.frequency.value = f; n.Q.value = q; return n; };
    const gain = (v = 0) => { const g = ctx.createGain(); g.gain.value = v; return g; };

    // distant surf: soft, band-limited brown noise
    this.rumble = gain();
    loop(noise(13, 'brown')).connect(filt('highpass', 55)).connect(filt('lowpass', 260)).connect(this.rumble).connect(this.master);

    // IMPORTANT: no filter frequency is ever automated. Chrome's biquads can go unstable under
    // continuous cutoff automation (heard as a loud buzz, then NaN silence). Every change in
    // brightness is a crossfade between two fixed filters instead.

    // wind: two fixed bands of pink noise, slowly crossfaded
    this.windLo = gain(); this.windHi = gain();
    const windSrc = loop(noise(11, 'pink'));
    windSrc.connect(filt('bandpass', 330, 0.4)).connect(this.windLo).connect(this.master);
    windSrc.connect(filt('bandpass', 760, 0.4)).connect(this.windHi).connect(this.master);

    // per-zone layers, each with independent noise
    for (let z = 0; z < 4; z++) {
      const pan = ctx.createStereoPanner();
      pan.connect(this.master);
      // whole-second buffer lengths (exact sample counts at any rate)
      const crashSrc = loop(noise(9 + z, 'pink')).connect(filt('highpass', 120));
      const crashDull = gain(), crashBright = gain();
      crashSrc.connect(filt('lowpass', 900)).connect(crashDull).connect(pan);
      crashSrc.connect(filt('lowpass', 3200)).connect(crashBright).connect(pan);
      // the weight of the whitewater: a low broadband roar under the crash (noise only, no tones)
      const crashBody = gain();
      loop(noise(10 + z, 'brown')).connect(filt('highpass', 45)).connect(filt('lowpass', 420)).connect(crashBody).connect(pan);
      const hissS = loop(noise(8 + z, 'white'));
      const hissSrc = hissS.connect(filt('lowpass', 7000));
      const hissSoft = gain(), hissGrit = gain();
      const hissHP1 = filt('highpass', 2200), hissHP2 = filt('highpass', 3700);
      hissSrc.connect(hissHP1).connect(hissSoft).connect(pan);
      hissSrc.connect(hissHP2).connect(hissGrit).connect(pan);
      const fizzG = gain();
      loop(crackle()).connect(filt('highpass', 2200)).connect(filt('lowpass', 8000)).connect(fizzG).connect(pan);
      const tubeG = gain();
      loop(noise(5 + z, 'pink')).connect(filt('highpass', 250)).connect(filt('lowpass', 1800)).connect(tubeG).connect(pan);
      this.zones.push({ pan, crashDull, crashBright, crashBody, hissSoft, hissGrit, fizzG, tubeG, brk: 0, sw: 0, fz: 0, tube: 0 });
    }

    // watchdog: if anything ever goes non-finite or far too loud, mute at once and rebuild cleanly
    this.watch = ctx.createAnalyser(); this.watch.fftSize = 256;
    this.master.connect(this.watch);
    this.watchBuf = new Float32Array(256);
    this.watchTimer = setInterval(() => this.checkHealth(), 100);
  }

  checkHealth() {
    if (!this.ctx || !this.watch) return;
    this.watch.getFloatTimeDomainData(this.watchBuf);
    let bad = false;
    for (const v of this.watchBuf) if (!Number.isFinite(v) || Math.abs(v) > 3) { bad = true; break; }
    if (!bad) return;
    console.warn('BeachAudio: unstable output detected, rebuilding audio graph');
    this.master.gain.cancelScheduledValues(0);
    this.master.gain.setValueAtTime(0, this.ctx.currentTime);
    clearInterval(this.watchTimer);
    const old = this.ctx;
    this.ctx = null; this.zones = []; this.watch = null;
    old.close();
    setTimeout(() => this.start(), 300);   // the page already has user activation, so this may start
  }

  setEnabled(on) {
    this.enabled = on;
    if (this.master) this.master.gain.setTargetAtTime(on ? this.volume : 0, this.ctx.currentTime, 0.2);
  }
  setVolume(v) {
    this.volume = v;
    if (this.master && this.enabled) this.master.gain.setTargetAtTime(v, this.ctx.currentTime, 0.1);
  }

  // ---- one-shots
  burst({ pan = 0, dur = 0.6, lp = 400, hp = 20, gain = 0.5, attack = 0.005, sub = 0 }) {
    const ctx = this.ctx, t = ctx.currentTime;
    const s = ctx.createBufferSource(); s.buffer = this.white;
    const f1 = ctx.createBiquadFilter(); f1.type = 'lowpass'; f1.frequency.value = lp;   // fixed (see note in start)
    const f2 = ctx.createBiquadFilter(); f2.type = 'highpass'; f2.frequency.value = hp;
    const g = ctx.createGain(); g.gain.setValueAtTime(0, t);
    g.gain.linearRampToValueAtTime(gain, t + attack);
    g.gain.exponentialRampToValueAtTime(0.0008, t + dur);
    const p = ctx.createStereoPanner(); p.pan.value = Math.max(-1, Math.min(1, pan));
    s.connect(f1).connect(f2).connect(g).connect(p).connect(this.master);
    s.start(t, sampleOffset(this.white, Math.max(0, this.white.duration - dur - 0.1))); s.stop(t + dur + 0.05);
    if (sub > 0) {   // soft low thump: a short sine sweeping down, gone within half a second
      const o = ctx.createOscillator(); o.frequency.setValueAtTime(75, t); o.frequency.exponentialRampToValueAtTime(40, t + 0.35);
      const og = ctx.createGain(); og.gain.setValueAtTime(0, t); og.gain.linearRampToValueAtTime(sub, t + 0.015);
      og.gain.exponentialRampToValueAtTime(0.0005, t + 0.45);
      o.connect(og).connect(p); o.start(t); o.stop(t + 0.5);
    }
  }
  // A water splash is mostly noise: an impact slap, a wash that darkens as it settles, droplets
  // falling back, and a few tiny bubbles that ring with rising pitch (Minnaert resonance).
  splash(pan) {
    if (!this.ctx || !this.enabled) return;
    const ctx = this.ctx, t = ctx.currentTime;
    const out = ctx.createStereoPanner(); out.pan.value = Math.max(-1, Math.min(1, pan));
    out.connect(this.master);
    const noiseHit = (t0, dur, f0, f1, q, peak, attack) => {
      const s = ctx.createBufferSource(); s.buffer = this.white;
      const f = ctx.createBiquadFilter(); f.type = 'bandpass'; f.Q.value = q;
      f.frequency.value = Math.sqrt(f0 * f1);   // fixed centre (no cutoff automation)
      const g = ctx.createGain(); g.gain.setValueAtTime(0, t0);
      g.gain.linearRampToValueAtTime(peak, t0 + attack); g.gain.exponentialRampToValueAtTime(0.0005, t0 + dur);
      s.connect(f).connect(g).connect(out); s.start(t0, sampleOffset(this.white, 3)); s.stop(t0 + dur + 0.02);
    };
    noiseHit(t, 0.09, 2600, 1400, 0.7, 0.22, 0.004);          // slap
    noiseHit(t + 0.01, 0.55, 1800, 450, 0.5, 0.16, 0.03);     // wash
    for (let k = 0; k < 14; k++) {                            // droplets landing
      const t0 = t + 0.12 + Math.random() * 0.6;
      noiseHit(t0, 0.025 + Math.random() * 0.02, 3000 + Math.random() * 3000, 2500, 3, 0.03 + Math.random() * 0.03, 0.002);
    }
    for (let k = 0; k < 4; k++) {                             // bubbles
      const t0 = t + 0.05 + Math.random() * 0.35;
      const f0 = 700 + Math.random() * 900;
      const o = ctx.createOscillator();
      o.frequency.setValueAtTime(f0, t0); o.frequency.exponentialRampToValueAtTime(f0 * 1.6, t0 + 0.05);
      const g = ctx.createGain(); g.gain.setValueAtTime(0, t0);
      g.gain.linearRampToValueAtTime(0.012 + Math.random() * 0.012, t0 + 0.004); g.gain.exponentialRampToValueAtTime(0.0003, t0 + 0.06);
      o.connect(g).connect(out); o.start(t0); o.stop(t0 + 0.07);
    }
  }
  // a distant gull "kyow": soft triangle voice through two formant bands, with a slight warble;
  // no raw sawtooth (that reads as a buzzer)
  gull(pan, dist) {
    if (!this.ctx || !this.enabled) return;
    const ctx = this.ctx, t = ctx.currentTime;
    const out = ctx.createStereoPanner(); out.pan.value = Math.max(-1, Math.min(1, pan));
    const g0 = ctx.createGain(); g0.gain.value = 0.012 / Math.max(dist, 1);
    out.connect(this.master); g0.connect(out);
    const calls = 2 + Math.floor(Math.random() * 3);
    for (let k = 0; k < calls; k++) {
      const t0 = t + k * (0.26 + Math.random() * 0.14);
      const f0 = 950 + Math.random() * 250;
      const o = ctx.createOscillator(); o.type = 'triangle';
      o.frequency.setValueAtTime(f0 * 0.8, t0); o.frequency.linearRampToValueAtTime(f0 * 1.25, t0 + 0.06);
      o.frequency.exponentialRampToValueAtTime(f0 * 0.75, t0 + 0.24);
      const wob = ctx.createOscillator(); wob.frequency.value = 28;
      const wobG = ctx.createGain(); wobG.gain.value = f0 * 0.025;
      wob.connect(wobG).connect(o.frequency);
      const f1 = ctx.createBiquadFilter(); f1.type = 'bandpass'; f1.frequency.value = 1500; f1.Q.value = 1.2;
      const f2 = ctx.createBiquadFilter(); f2.type = 'bandpass'; f2.frequency.value = 2800; f2.Q.value = 1.5;
      const env = ctx.createGain(); env.gain.setValueAtTime(0, t0);
      env.gain.linearRampToValueAtTime(1, t0 + 0.04); env.gain.setTargetAtTime(0, t0 + 0.12, 0.05);
      o.connect(f1).connect(env); o.connect(f2).connect(env); env.connect(g0);
      o.start(t0); o.stop(t0 + 0.4); wob.start(t0); wob.stop(t0 + 0.4);
    }
  }
  // soft whoosh of big wings passing overhead
  wings(pan, strength = 1) {
    if (!this.ctx || !this.enabled) return;
    this.burst({ pan, dur: 0.9, lp: 900, hp: 200, gain: 0.05 * strength, attack: 0.25 });
  }

  // ---- adaptive update from the GPU summary
  // stats: Uint32Array(32) = 4 zones x 8 metrics (see audioStats in shaders.js)
  // view:  { zonePan[4], zoneDist[4], wind, swellH, night, dt, gulls }
  update(stats, view) {
    if (!this.ctx || !this.enabled) return;
    const t = this.ctx.currentTime;
    const m = (z, i) => stats[z * 8 + i];
    // for the first few seconds everything eases in slowly
    const warm = Math.min(1, (t - this.startT) / 4);
    const ema = (a, b, k) => a + (b - a) * k * (0.15 + 0.85 * warm);
    let deep = 0;
    for (let z = 0; z < 4; z++) {
      const Z = this.zones[z];
      const att = 1 / (1 + view.zoneDist[z] / 25);
      Z.pan.pan.setTargetAtTime(view.zonePan[z], t, 0.4);
      // breaking: smooth the measurement, attack only on a genuine rise
      const brkRaw = 1 - Math.exp(-m(z, 0) / 100 / 900);
      const rising = brkRaw > Z.brk + 0.12 && warm >= 1;
      Z.brk = ema(Z.brk, brkRaw, rising ? 0.6 : 0.25);
      // louder breaking is also brighter: crossfade the dull and bright crash bands. Breaking water
      // swells in over a few tenths of a second and its roar trails off over seconds (a fast attack
      // on filtered noise reads as something being struck)
      const tc = rising ? 0.28 : 1.1;
      Z.crashDull.gain.setTargetAtTime(Z.brk * 0.5 * (1 - 0.6 * Z.brk) * att, t, tc);
      Z.crashBright.gain.setTargetAtTime(Z.brk * Z.brk * 0.32 * att, t, tc);
      Z.crashBody.gain.setTargetAtTime(Z.brk * 0.6 * att, t, tc * 1.3);
      // swash: thin-water speed; receding water sits well under the crash
      const swRaw = 1 - Math.exp(-m(z, 2) / 100 / 12000);
      const back = m(z, 3) / Math.max(m(z, 2), 1);
      Z.sw = ema(Z.sw, swRaw, 0.2);
      const hiss = Z.sw * 0.14 * (1 - 0.65 * back) * att;
      Z.hissSoft.gain.setTargetAtTime(hiss * (1 - back), t, 0.5);
      Z.hissGrit.gain.setTargetAtTime(hiss * back, t, 0.5);
      // foam fizz
      Z.fz = ema(Z.fz, 1 - Math.exp(-m(z, 1) / 10 / 20000), 0.15);
      Z.fizzG.gain.setTargetAtTime(Z.fz * 0.35 * att, t, 0.6);
      // tube whoosh while a barrel stands
      Z.tube = ema(Z.tube, 1 - Math.exp(-m(z, 6) / 100 / 60), 0.3);
      Z.tubeG.gain.setTargetAtTime(Z.tube * 0.12 * att, t, 0.25);
      // lip landing: a soft low whump that swells in, then the hiss of the foam spreading out
      const land = m(z, 7) / 1000;
      if (land > 2 && warm >= 1 && t - (Z.lastLand || 0) > 1.6) {
        Z.lastLand = t;
        const s = Math.min(1, land / 60);
        this.burst({ pan: view.zonePan[z], dur: 2.0 + s * 1.2, lp: 450 + 250 * s, hp: 50, gain: (0.12 + 0.22 * s) * att, attack: 0.16 });
        this.burst({ pan: view.zonePan[z], dur: 2.2, lp: 6500, hp: 1500, gain: 0.06 * s * att, attack: 0.4 });
      }
      deep += m(z, 5) / 10;
    }
    // distant surf follows actual wave motion: quiet in a lull, swelling with sets
    this.rumble.gain.setTargetAtTime(0.03 + Math.min(0.22, deep / 50000), t, 1.5);
    // wind wanders between its low and high bands
    const wv = 0.5 + 0.35 * Math.sin(t * 0.23) + 0.15 * Math.sin(t * 0.071);
    this.windLo.gain.setTargetAtTime(view.wind * 0.06 * (1 - wv), t, 1.0);
    this.windHi.gain.setTargetAtTime(view.wind * 0.05 * wv, t, 1.0);
  }
};
