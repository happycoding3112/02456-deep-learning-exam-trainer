// Shared helpers for question generators, static questions and the app.
(function (g) {
  const R = String.raw;
  const ri = (a, b) => a + Math.floor(Math.random() * (b - a + 1));
  const pick = (a) => a[ri(0, a.length - 1)];
  const shuffle = (a) => {
    a = a.slice();
    for (let i = a.length - 1; i > 0; i--) {
      const j = ri(0, i);
      [a[i], a[j]] = [a[j], a[i]];
    }
    return a;
  };
  const nz = (a, b) => { let v = 0; while (v === 0) v = ri(a, b); return v; };
  const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  const code = (s) => `<pre class="code"><code>${esc(s)}</code></pre>`;
  const ic = (s) => `<code>${esc(s)}</code>`;
  const fmt = (x) => String(parseFloat(Number(x).toFixed(4)));
  const m = (s) => R`\(` + s + R`\)`;
  const dm = (s) => R`\[` + s + R`\]`;
  const mat = (M) => R`\begin{bmatrix}` + M.map((r) => r.map((v) => (typeof v === 'number' ? fmt(v) : v)).join('&')).join(R`\\`) + R`\end{bmatrix}`;
  const gcd = (a, b) => (b ? gcd(b, a % b) : Math.abs(a));
  const frac = (n, d) => {
    const k = gcd(n, d) || 1; n /= k; d /= k;
    if (d < 0) { n = -n; d = -d; }
    return d === 1 ? `${n}` : (n < 0 ? '-' : '') + R`\frac{${Math.abs(n)}}{${d}}`;
  };

  // Build 4 unique options, the correct one first.
  function opts(correct, cands, fb) {
    const out = [String(correct)];
    for (const c of shuffle((cands || []).map(String))) {
      if (out.length < 4 && !out.includes(c)) out.push(c);
    }
    let k = 1;
    while (out.length < 4 && k < 200) {
      let c;
      if (fb) c = String(fb(k));
      else {
        const base = Number(correct);
        const step = Math.ceil(k / 2) * (k % 2 ? 1 : -1);
        c = fmt(base + step);
        if (base >= 0 && Number(c) < 0) { k++; continue; }
      }
      if (!out.includes(c)) out.push(c);
      k++;
    }
    return out;
  }

  const SUB = '₀₁₂₃₄₅₆₇₈₉';
  const sub = (n) => String(n).split('').map((d) => SUB[+d]).join('');

  // Fully connected network drawing (like the exam figures).
  function netSVG(sizes) {
    const W = 110 * (sizes.length - 1) + 60, maxN = Math.max(...sizes), H = maxN * 40 + 10;
    const pos = sizes.map((n, l) => Array.from({ length: n }, (_, i) => [30 + l * 110, H / 2 + (i - (n - 1) / 2) * 40]));
    let s = `<svg class="fig" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="fully connected network with layer sizes ${sizes.join(', ')}">`;
    for (let l = 0; l < sizes.length - 1; l++)
      for (const a of pos[l]) for (const b of pos[l + 1])
        s += `<line x1="${a[0] + 14}" y1="${a[1]}" x2="${b[0] - 14}" y2="${b[1]}" class="edge"/>`;
    pos.forEach((layer, l) => layer.forEach((p, i) => {
      const hid = l > 0 && l < sizes.length - 1;
      const name = l === 0 ? 'x' : l === sizes.length - 1 ? 'y' : (sizes.length > 3 ? 'h' : 'h');
      s += `<circle cx="${p[0]}" cy="${p[1]}" r="14" class="node${hid ? ' hid' : ''}"/><text x="${p[0]}" y="${p[1] + 4}" class="nlabel">${name}${sub(i + 1)}</text>`;
    }));
    return s + '</svg>';
  }

  // Undirected graph drawing; edges = [[i,j],...] 0-indexed, labels 1-indexed.
  function graphSVG(n, edges, line) {
    const W = line ? 44 * n + 20 : 200, H = line ? 60 : 180;
    const pos = Array.from({ length: n }, (_, i) => line
      ? [32 + i * 44, 30]
      : [100 + 68 * Math.cos(2 * Math.PI * i / n - Math.PI / 2), 90 + 68 * Math.sin(2 * Math.PI * i / n - Math.PI / 2)]);
    let s = `<svg class="fig" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="graph with ${n} nodes">`;
    for (const [a, b] of edges) s += `<line x1="${pos[a][0]}" y1="${pos[a][1]}" x2="${pos[b][0]}" y2="${pos[b][1]}" class="edge gedge"/>`;
    pos.forEach((p, i) => { s += `<circle cx="${p[0]}" cy="${p[1]}" r="14" class="node hid"/><text x="${p[0]}" y="${p[1] + 4}" class="nlabel">${i + 1}</text>`; });
    return s + '</svg>';
  }

  g.U = { R, ri, pick, shuffle, nz, esc, code, ic, fmt, m, dm, mat, gcd, frac, opts, netSVG, graphSVG };
})(typeof window !== 'undefined' ? window : globalThis);
