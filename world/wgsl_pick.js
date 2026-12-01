// Text tools over the WGSL strings makeShaders returns, so the map test reuses the beach's kernels without shaders.js changing.
// patch: one exact substitution, loud when the text is not there exactly once.
// pick: the exact text of the declarations a set of roots reaches, found by brace matching and an identifier walk.

export function patch(src, old, neu) {
  const a = src.indexOf(old);
  if (a < 0) throw new Error('patch: text not found: ' + old);
  if (src.indexOf(old, a + 1) >= 0) throw new Error('patch: text occurs more than once: ' + old);
  return src.slice(0, a) + neu + src.slice(a + old.length);
}

// blank out comments, keeping every offset, so the scan never reads a brace or a name inside one
function blankComments(s) {
  const c = s.split('');
  for (let i = 0; i < c.length - 1; i++) {
    if (c[i] === '/' && c[i + 1] === '/') { while (i < c.length && c[i] !== '\n') c[i++] = ' '; }
    else if (c[i] === '/' && c[i + 1] === '*') {
      let d = 1; c[i] = c[i + 1] = ' '; i += 2;
      while (i < c.length && d > 0) {
        if (c[i] === '/' && c[i + 1] === '*') { d++; c[i] = c[i + 1] = ' '; i += 2; }
        else if (c[i] === '*' && c[i + 1] === '/') { d--; c[i] = c[i + 1] = ' '; i += 2; }
        else { if (c[i] !== '\n') c[i] = ' '; i++; }
      }
      i--;
    }
  }
  return c.join('');
}

// top-level declarations: name -> { kind, start, end }. Bindings are recorded apart: the host provides those.
export function indexWGSL(src) {
  const t = blankComments(src), decls = new Map(), bindings = new Set();
  let i = 0;
  const ws = () => { while (i < t.length && /\s/.test(t[i])) i++; };
  const toSemi = () => { let d = 0; while (i < t.length) { const c = t[i++]; if (c === '(' || c === '[' || c === '{') d++; else if (c === ')' || c === ']' || c === '}') d--; else if (c === ';' && d === 0) return; } };
  const toBlockEnd = () => { while (i < t.length && t[i] !== '{') i++; let d = 0; while (i < t.length) { const c = t[i++]; if (c === '{') d++; else if (c === '}' && --d === 0) return; } };
  while (true) {
    ws(); if (i >= t.length) break;
    const start = i;
    // attributes
    while (t[i] === '@') { i++; while (/\w/.test(t[i])) i++; ws(); if (t[i] === '(') { let d = 0; do { if (t[i] === '(') d++; else if (t[i] === ')') d--; i++; } while (d > 0); } ws(); }
    const m = /^(fn|struct|const|override|alias|var(?:<[^>]*>)?)\s+([A-Za-z_]\w*)/.exec(t.slice(i, i + 200));
    if (!m) throw new Error('pick: cannot read a declaration at: ' + t.slice(i, i + 60));
    const kind = m[1], name = m[2];
    i += m[0].length;
    if (kind === 'fn' || kind === 'struct') { toBlockEnd(); ws(); if (t[i] === ';') i++; }
    else toSemi();
    if (t.slice(start, start + 6) === '@group') { bindings.add(name); continue; }
    if (name === 'main') continue;
    if (decls.has(name)) throw new Error('pick: declared twice: ' + name);
    decls.set(name, { kind, start, end: i });
  }
  return { t, decls, bindings };
}

function refsOf(text, kind) {
  const names = new Set(), locals = new Set();
  if (kind === 'fn') {
    const pa = text.indexOf('('), pb = text.indexOf('{');
    const head = text.slice(pa, pb);
    for (const m of head.matchAll(/([A-Za-z_]\w*)\s*:/g)) locals.add(m[1]);
    for (const m of text.matchAll(/\b(?:let|var(?:<[^>]*>)?|const)\s+([A-Za-z_]\w*)/g)) locals.add(m[1]);
  }
  for (const m of text.matchAll(/(^|[^.\w])([A-Za-z_]\w*)/g)) if (!locals.has(m[2])) names.add(m[2]);
  return names;
}

// roots: names to start from. provides: names the host supplies (not walked, not emitted).
// Returns { text, names, bindings }: text in source order; bindings the reached text needs from the host.
export function pick(src, roots, provides = []) {
  const { t, decls, bindings } = indexWGSL(src), keep = new Set(provides), seen = new Set(), need = new Set(), todo = [...roots];
  for (const r of roots) if (!decls.has(r)) throw new Error('pick: no such root: ' + r);
  while (todo.length) {
    const n = todo.pop();
    if (seen.has(n) || keep.has(n)) continue;
    const d = decls.get(n);
    if (!d) { if (bindings.has(n)) need.add(n); continue; }
    seen.add(n);
    for (const r of refsOf(t.slice(d.start, d.end), d.kind)) if (!seen.has(r)) todo.push(r);
  }
  const list = [...decls.entries()].filter(([n]) => seen.has(n)).sort((a, b) => a[1].start - b[1].start);
  return { text: list.map(([, d]) => src.slice(d.start, d.end)).join('\n'), names: list.map(([n]) => n), bindings: [...need] };
}
