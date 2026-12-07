// Parametric question generators: every call produces a fresh variant with a computed answer.
// Each generator returns { q, o, s } where o[0] is the correct option.
(function (g) {
  const { R, ri, pick, shuffle, nz, code, ic, fmt, m, dm, mat, frac, opts, netSVG, graphSVG } = g.U;
  const G = [];
  const add = (id, week, topic, diff, type, fn) => G.push({ id, week, topic, diff, type, fn });
  const sum = (a) => a.reduce((x, y) => x + y, 0);
  const relu = (z) => Math.max(0, z);
  const mo = (arr) => arr.map((x) => m(x));
  const sgn = (v) => (v < 0 ? `- ${fmt(-v)}` : `+ ${fmt(v)}`);
  const par = (v) => (v < 0 ? `(${fmt(v)})` : fmt(v));

  // ---------- matrix helpers ----------
  const randMat = (r, c, f) => Array.from({ length: r }, () => Array.from({ length: c }, f));
  function conv2d(X, K, s = 1, p = 0, d = 1) {
    const H = X.length, W = X[0].length, kh = K.length, kw = K[0].length;
    const at = (i, j) => (i >= 0 && i < H && j >= 0 && j < W ? X[i][j] : 0);
    const oh = Math.floor((H + 2 * p - (d * (kh - 1) + 1)) / s) + 1;
    const ow = Math.floor((W + 2 * p - (d * (kw - 1) + 1)) / s) + 1;
    const O = [];
    for (let i = 0; i < oh; i++) {
      O.push([]);
      for (let j = 0; j < ow; j++) {
        let v = 0;
        for (let a = 0; a < kh; a++) for (let b = 0; b < kw; b++) v += K[a][b] * at(i * s + a * d - p, j * s + b * d - p);
        O[i].push(v);
      }
    }
    return O;
  }
  function pool2d(X, k, s, f) {
    const oh = Math.floor((X.length - k) / s) + 1, ow = Math.floor((X[0].length - k) / s) + 1, O = [];
    for (let i = 0; i < oh; i++) {
      O.push([]);
      for (let j = 0; j < ow; j++) {
        const w = [];
        for (let a = 0; a < k; a++) for (let b = 0; b < k; b++) w.push(X[i * s + a][j * s + b]);
        O[i].push(f(w));
      }
    }
    return O;
  }
  const crop = (M, r, c) => M.slice(0, r).map((row) => row.slice(0, c));
  const flip = (K) => K.slice().reverse().map((r) => r.slice().reverse());
  const perturb = (M) => (k) => {
    const C = M.map((r) => r.slice()), n = C.length * C[0].length, idx = (k * 3) % n;
    C[Math.floor(idx / C[0].length)][idx % C[0].length] += k % 2 ? 1 : 2;
    return mat(C);
  };
  const matmul = (A, B) => A.map((r) => B[0].map((_, j) => sum(r.map((v, k) => v * B[k][j]))));

  // =====================================================================
  // WEEK 1 — shallow and deep networks
  // =====================================================================
  function paramsMLP(hard) {
    let sizes;
    if (!hard) {
      sizes = [ri(2, 4), ri(2, 5), ri(2, 4)];
      if (Math.random() < 0.35) sizes.splice(1, 0, ri(2, 4));
    } else {
      sizes = [pick([10, 20, 64, 100, 784]), pick([16, 32, 64, 128]), pick([16, 32, 64]), pick([2, 3, 5, 10])];
      if (Math.random() < 0.4) sizes.splice(2, 0, pick([32, 64]));
    }
    let W = 0, B = 0; const wt = [], bt = [];
    for (let i = 0; i < sizes.length - 1; i++) { W += sizes[i] * sizes[i + 1]; B += sizes[i + 1]; wt.push(`${sizes[i]}\\times${sizes[i + 1]}`); bt.push(sizes[i + 1]); }
    const nodes = sum(sizes);
    const q = hard
      ? `A fully connected network maps an input \\(\\mathbf{x}\\in\\mathbb{R}^{${sizes[0]}}\\) to an output \\(\\mathbf{y}\\in\\mathbb{R}^{${sizes.at(-1)}}\\) through ${sizes.length - 2} hidden layers of sizes ${sizes.slice(1, -1).join(', ')} (in that order). Every hidden and output neuron has a bias. How many parameters does the model have in total?`
      : `Consider the fully connected neural network shown below, where \\(\\mathbf{x}\\in\\mathbb{R}^{${sizes[0]}}\\) is the input and \\(\\mathbf{y}\\in\\mathbb{R}^{${sizes.at(-1)}}\\) is the output.${netSVG(sizes)}Assume each neuron has a bias term. How many parameters does the model have in total?`;
    return {
      q, o: opts(W + B, [W, B, W + nodes, W + B - sizes.at(-1), nodes, W + B + sizes[0]], (k) => W + B + k * sizes[1]),
      s: `Weights: \\(${wt.join('+')}=${W}\\). Biases (one per hidden and output neuron): \\(${bt.join('+')}=${B}\\). Total \\(${W}+${B}=${W + B}\\). Input nodes have no bias.`,
    };
  }
  add('w1_params_mlp', 1, 'Parameter counting', 1, 'calc', () => paramsMLP(false));
  add('w1_params_mlp_h', 1, 'Parameter counting', 2, 'calc', () => paramsMLP(true));

  add('w1_weight_dims', 1, 'Weight matrix shapes', 1, 'calc', () => {
    const [a, h, o] = shuffle([2, 3, 4, 5]).slice(0, 3);
    const f = (n, mm, k, l) => m(`n=${n},\\ m=${mm},\\ k=${k},\\ \\ell=${l}`);
    return {
      q: `Consider the fully connected neural network with one hidden layer defined as ${dm(R`f(\mathbf{x}) = W^{(2)}\sigma(W^{(1)}\mathbf{x}),`)} where \\(W^{(1)}\\in\\mathbb{R}^{n\\times m}\\), \\(W^{(2)}\\in\\mathbb{R}^{k\\times\\ell}\\) and \\(\\sigma\\) is the activation function. The network has the architecture shown below.${netSVG([a, h, o])}What are the dimensions of the weight matrices?`,
      o: [f(h, a, o, h), f(a, h, h, o), f(h, a, h, o), f(a, h, o, h)],
      s: `\\(W^{(1)}\\) maps \\(\\mathbf{x}\\) (dim ${a}) to \\(\\mathbf{h}\\) (dim ${h}), so it is \\(\\dim(\\mathbf h)\\times\\dim(\\mathbf x)=${h}\\times${a}\\). \\(W^{(2)}\\) maps \\(\\mathbf h\\) to \\(\\mathbf y\\) (dim ${o}), so it is \\(${o}\\times${h}\\). Rule: a weight matrix is always (outputs × inputs).`,
    };
  });

  const C2 = (n) => n * (n - 1) / 2;
  add('w1_regions', 1, 'Linear regions', 1, 'calc', () => {
    const D = ri(3, 9);
    return {
      q: `A shallow neural network maps a scalar input to a scalar output using one hidden layer with \\(D=${D}\\) ReLU units. What is the maximum number of linear regions of the function it computes?`,
      o: opts(D + 1, [D, 2 * D, 2 ** D, D + 2, D - 1]),
      s: `Each ReLU unit contributes at most one "joint" (where it switches on/off). ${D} joints split the real line into at most \\(D+1=${D + 1}\\) linear regions.`,
    };
  });
  add('w1_regions_h', 1, 'Linear regions', 2, 'calc', () => {
    if (Math.random() < 0.5) {
      const K = pick([2, 3]), D = pick([3, 4, 5]);
      return {
        q: `A deep ReLU network has one scalar input, one scalar output and \\(K=${K}\\) hidden layers with \\(D=${D}\\) hidden units each. According to Prince (2023, ch. 4), what is the maximum number of linear regions it can create?`,
        o: opts((D + 1) ** K, [D ** K, K * (D + 1), K * D + 1, 2 ** (K * D), (D + 1) ** (K - 1), (D + 1) ** K - 1]),
        s: `A deep network with one input and \\(K\\) layers of \\(D>2\\) units can create up to \\((D+1)^K=${D + 1}^{${K}}=${(D + 1) ** K}\\) regions — each layer can "fold" the regions created so far. A shallow net with the same ${K * D} units only reaches ${K * D + 1}.`,
      };
    }
    const D = ri(3, 6), ans = 1 + D + C2(D);
    return {
      q: `A shallow ReLU network has \\(D_i=2\\) inputs and one hidden layer with \\(D=${D}\\) units. Each hidden unit defines a line in the input plane. What is the maximum number of linear regions (Prince 2023, ch. 3)?`,
      o: opts(ans, [D + 1, 2 ** D, D * D, C2(D), 2 * D, 2 * (D + 1)]),
      s: `For \\(D_i\\le D\\) the maximum is \\(\\sum_{j=0}^{D_i}\\binom{D}{j}=\\binom{${D}}{0}+\\binom{${D}}{1}+\\binom{${D}}{2}=1+${D}+${C2(D)}=${ans}\\) (the number of regions ${D} lines in general position cut the plane into).`,
    };
  });

  add('w1_forward', 1, 'Forward pass', 1, 'calc', () => {
    const x = pick([-2, -1, 1, 2, 3]);
    const t10 = nz(-2, 2), t11 = nz(-2, 2), t20 = nz(-2, 2), t21 = nz(-2, 2), p0 = nz(-1, 2), p1 = nz(-2, 3), p2 = nz(-2, 3);
    const a1 = t10 + t11 * x, a2 = t20 + t21 * x, y = p0 + p1 * relu(a1) + p2 * relu(a2);
    return {
      q: `Consider the shallow network ${dm(R`h_1=\mathrm{ReLU}(${t10} ${sgn(t11)}x),\quad h_2=\mathrm{ReLU}(${t20} ${sgn(t21)}x),\quad y=${p0} ${sgn(p1)}h_1 ${sgn(p2)}h_2 .`)} What is the output \\(y\\) for \\(x=${x}\\)?`,
      o: opts(y, [p0 + p1 * a1 + p2 * a2, p1 * relu(a1) + p2 * relu(a2), relu(y), p0 + p1 * relu(a1), p0 + p2 * relu(a2)]),
      s: `Pre-activations: \\(${fmt(a1)}\\) and \\(${fmt(a2)}\\). After ReLU: \\(h_1=${relu(a1)},\\ h_2=${relu(a2)}\\). Output: \\(y=${p0} ${sgn(p1)}\\cdot${relu(a1)} ${sgn(p2)}\\cdot${relu(a2)}=${y}\\).`,
    };
  });

  add('w1_params_compare', 1, 'Parameter counting', 2, 'calc', () => {
    const K = pick([2, 3, 4]), D = pick([3, 4, 5, 6, 8]);
    const n2 = 3 * D + 1 + (K - 1) * D * (D + 1), N = Math.floor((n2 - 1) / 3) + 1;
    return {
      q: `Recall (Prince 2023, Problem 4.10) that a network with a single input, a single output and \\(K\\) hidden layers of \\(D\\) units each has \\(3D+1+(K-1)D(D+1)\\) parameters. Network 1 has one hidden layer with \\(N\\) units. Network 2 has \\(K=${K}\\) hidden layers with \\(D=${D}\\) units each. What is the smallest \\(N\\) for which Network 1 has strictly more parameters than Network 2?`,
      o: opts(N, [N - 1, N + 1, K * D, n2, K * D + 1, Math.ceil(n2 / 3) + 1]),
      s: `Network 2: \\(3\\cdot${D}+1+${K - 1}\\cdot${D}\\cdot${D + 1}=${n2}\\). Network 1: \\(3N+1\\). We need \\(3N+1>${n2}\\Rightarrow N>${fmt((n2 - 1) / 3)}\\), so \\(N=${N}\\) (${3 * N + 1} parameters).`,
    };
  });

  // W1: Symbolic parameter comparison (Mock 2025 Q1 style)
  add('w1_params_symbolic', 1, 'Parameter counting', 2, 'calc', () => {
    const variant = pick(['scalar_L', 'multi_in_L', 'two_layer']);
    if (variant === 'scalar_L') {
      return {
        q: `Recall (Prince 2023, Problem 4.10) that a fully connected network with a single scalar input, a single scalar output, and \\(K\\) hidden layers of \\(D\\) units each has \\(3D+1+(K-1)D(D+1)\\) parameters. Network 1 has 1 hidden layer with \\(N\\) units; Network 2 has \\(L\\) hidden layers with \\(M\\) units each. For which \\(N\\) does Network 1 have strictly more parameters than Network 2?`,
        o: [
          m(R`N > M + \frac{(L-1)M(M+1)}{3}`),
          m(R`N > M + \frac{LM(M+1)}{3}`),
          m(R`N > M + (L-1)M(M+1)`),
          m(R`N > 3M + 1 + (L-1)M(M+1)`),
        ],
        s: `Set \\(3N+1 > 3M+1+(L-1)M(M+1)\\). Cancel the \\(+1\\) on both sides and divide by 3: \\(N > M + \\frac{(L-1)M(M+1)}{3}\\).`,
      };
    }
    if (variant === 'multi_in_L') {
      const Di = pick([2, 3, 4]), c = Di + 2;
      return {
        q: `A fully connected network with \\(D_i=${Di}\\) inputs, 1 scalar output, and \\(K\\) hidden layers of \\(D\\) units each has \\(${c}D+1+(K-1)D(D+1)\\) parameters. Network 1 has 1 hidden layer of \\(N\\) units, while Network 2 has \\(L\\) hidden layers of \\(M\\) units each. For which \\(N\\) does Network 1 have strictly more parameters than Network 2?`,
        o: [
          m(R`N > M + \frac{(L-1)M(M+1)}{${c}}`),
          m(R`N > M + \frac{(L-1)M(M+1)}{${Di}}`),
          m(R`N > M + \frac{LM(M+1)}{${c}}`),
          m(R`N > M + (L-1)M(M+1)`),
        ],
        s: `We require \\(${c}N+1 > ${c}M+1+(L-1)M(M+1)\\). Cancelling \\(+1\\) and dividing by \\(${c}\\) (which is \\(D_i+2\\), counting \\(D_i\\) input weights, 1 hidden bias, and 1 output weight per hidden unit) gives \\(N > M + \\frac{(L-1)M(M+1)}{${c}}\\).`,
      };
    }
    return {
      q: `Recall that a scalar-input, scalar-output fully connected network with \\(K\\) hidden layers of \\(D\\) units each has \\(3D+1+(K-1)D(D+1)\\) parameters. Network 1 has 1 hidden layer of \\(N\\) units and Network 2 has <b>2</b> hidden layers of \\(M\\) units each. For which \\(N\\) does Network 1 have at least as many parameters as Network 2?`,
      o: [
        m(R`N \ge \frac{M^2+4M}{3}`),
        m(R`N \ge \frac{M^2+3M}{3}`),
        m(R`N \ge M^2+4M`),
        m(R`N \ge \frac{M^2+4M+1}{3}`),
      ],
      s: `Network 1 has \\(3N+1\\) parameters; Network 2 (\\(K=2\\)) has \\(3M+1+M(M+1)=M^2+4M+1\\) parameters. Setting \\(3N+1\\ge M^2+4M+1\\), cancelling \\(+1\\), and dividing by 3 yields \\(N\\ge\\frac{M^2+4M}{3}\\).`,
    };
  });

  // =====================================================================
  // WEEK 2 — losses, backprop, initialisation, optimisation
  // =====================================================================
  add('w2_backprop', 2, 'Backpropagation', 1, 'calc', () => {
    let x, w, v, t, z, h, y, ask;
    do {
      x = pick([1, 2, -1]); w = nz(-3, 3); v = nz(-3, 4); t = ri(-3, 8); z = w * x; h = relu(z); y = v * h;
      ask = pick(['w', 'w', 'v']);
    } while (y === t || (z < 0 && Math.random() < 0.6));
    const d = y - t, act = z > 0 ? 1 : 0, dw = d * v * act * x, dv = d * h;
    const ans = ask === 'w' ? dw : dv;
    const cands = ask === 'w' ? [d * v * x, d * v, d * h, d, 0, -dw, d * x] : [d * v, d, d * z, 0, -dv, d * x, h];
    const sol = ask === 'w'
      ? `Chain rule: \\(\\frac{\\partial L}{\\partial w}=\\underbrace{(y-t)}_{${d}}\\cdot\\underbrace{v}_{${v}}\\cdot\\underbrace{\\mathrm{ReLU}'(wx)}_{${act}}\\cdot\\underbrace{x}_{${x}}=${dw}\\).${act ? '' : ' The pre-activation is negative, so the ReLU blocks the gradient.'}`
      : `\\(\\frac{\\partial L}{\\partial v}=(y-t)\\cdot h=${par(d)}\\cdot${h}=${dv}\\).`;
    return {
      q: `Consider the following simple neural network with a single hidden layer: ${dm(R`h=\mathrm{ReLU}(wx),\qquad y=vh,\qquad L=\tfrac12(y-t)^2,`)} where \\(\\mathrm{ReLU}(z)=\\max(0,z)\\). Assume that \\(x=${x}\\), \\(t=${t}\\), \\(w=${w}\\) and \\(v=${v}\\). What is the value of the gradient \\(\\frac{\\partial L}{\\partial ${ask}}\\)?`,
      o: opts(ans, cands),
      s: `Forward pass: \\(wx=${z}\\), \\(h=${h}\\), \\(y=${y}\\), so \\(y-t=${d}\\). ` + sol,
    };
  });

  add('w2_backprop_h', 2, 'Backpropagation', 2, 'calc', () => {
    let x, w1, b1, w2, v, t, z1, h1, z2, h2, y;
    do {
      x = pick([1, 2, -1]); w1 = nz(-2, 3); b1 = ri(-1, 2); w2 = nz(-2, 2); v = nz(-2, 3); t = ri(-2, 6);
      z1 = w1 * x + b1; h1 = relu(z1); z2 = w2 * h1; h2 = relu(z2); y = v * h2;
    } while (y === t || z1 === 0 || z2 === 0 || ((z1 < 0 || z2 < 0) && Math.random() < 0.75));
    const d = y - t, a1 = z1 > 0 ? 1 : 0, a2 = z2 > 0 ? 1 : 0;
    const dh1 = d * v * a2 * w2, g = { w_1: dh1 * a1 * x, b_1: dh1 * a1, w_2: d * v * a2 * h1 };
    const ask = pick(['w_1', 'w_1', 'b_1', 'w_2']);
    return {
      q: `Consider the network ${dm(R`h_1=\mathrm{ReLU}(w_1x+b_1),\qquad h_2=\mathrm{ReLU}(w_2h_1),\qquad y=vh_2,\qquad L=\tfrac12(y-t)^2 .`)} Assume \\(x=${x}\\), \\(t=${t}\\), \\(w_1=${w1}\\), \\(b_1=${b1}\\), \\(w_2=${w2}\\) and \\(v=${v}\\). What is \\(\\frac{\\partial L}{\\partial ${ask}}\\)?`,
      o: opts(g[ask], [d * v * w2 * x, d * v * w2, d * v * h1, d * v, d, 0, -g[ask], d * v * w2 * h1, d * h2, d * x]),
      s: `Forward: \\(z_1=${z1},\\ h_1=${h1},\\ z_2=${z2},\\ h_2=${h2},\\ y=${y}\\), so \\(\\delta_y=y-t=${d}\\). Backward: \\(\\frac{\\partial L}{\\partial h_2}=\\delta_y v=${d * v}\\); through ReLU (\\(z_2${z2 > 0 ? '>' : '<'}0\\)) \\(\\frac{\\partial L}{\\partial z_2}=${d * v * a2}\\); so \\(\\frac{\\partial L}{\\partial w_2}=${d * v * a2}\\cdot h_1=${g.w_2}\\) and \\(\\frac{\\partial L}{\\partial h_1}=${d * v * a2}\\cdot w_2=${dh1}\\); through ReLU (\\(z_1${z1 > 0 ? '>' : '<'}0\\)) \\(\\frac{\\partial L}{\\partial z_1}=${dh1 * a1}=\\frac{\\partial L}{\\partial b_1}\\), and \\(\\frac{\\partial L}{\\partial w_1}=${dh1 * a1}\\cdot x=${g.w_1}\\). Answer: \\(${g[ask]}\\).`,
    };
  });

  // W2: Scalar backprop with sigmoid, tanh, or logistic BCE
  add('w2_backprop_act', 2, 'Backpropagation', 1, 'calc', () => {
    const mode = pick(['sigmoid', 'tanh', 'bce']);
    if (mode === 'sigmoid') {
      const x = pick([-2, -1, 1, 2]), w = pick([-2, -1, 1, 2]), b = -w * x;
      const v = pick([-4, -2, 2, 4]), y = v / 2, d = pick([-4, -2, 2, 4]), t = y - d;
      const ans = (d * v * x) / 4;
      return {
        q: `Consider the network ${dm(R`h=\sigma(wx+b),\qquad y=vh,\qquad L=\tfrac12(y-t)^2,`)} where \\(\\sigma(z)=1/(1+e^{-z})\\). Assume \\(x=${x}\\), \\(w=${w}\\), \\(b=${b}\\), \\(v=${v}\\) and \\(t=${t}\\). What is \\(\\frac{\\partial L}{\\partial w}\\)?`,
        o: opts(fmt(ans), [d * v * x, (d * v * x) / 2, (d * x) / 4, (d * v) / 4, -ans, 0].map(fmt)),
        s: `Pre-activation \\(z=wx+b=${w}\\cdot${par(x)}+${par(b)}=0\\), so \\(h=\\sigma(0)=\\tfrac12\\) and \\(\\sigma'(0)=\\tfrac12(1-\\tfrac12)=\\tfrac14\\). Thus \\(y=vh=${y}\\), \\(y-t=${d}\\), and \\(\\frac{\\partial L}{\\partial w}=(y-t)\\cdot v\\cdot\\sigma'(0)\\cdot x=${par(d)}\\cdot${par(v)}\\cdot\\tfrac14\\cdot${par(x)}=${fmt(ans)}\\).`,
      };
    }
    if (mode === 'tanh') {
      const x = pick([-2, -1, 1, 2]), w = pick([-2, -1, 1, 2]), b = -w * x;
      const v = pick([-3, -2, -1, 1, 2, 3]), c = pick([-2, -1, 0, 1, 2]), d = pick([-3, -2, -1, 1, 2, 3]), t = c - d;
      const ans = d * v * x;
      return {
        q: `Consider the network ${dm(R`h=\tanh(wx+b),\qquad y=vh+c,\qquad L=\tfrac12(y-t)^2 .`)} Assume \\(x=${x}\\), \\(w=${w}\\), \\(b=${b}\\), \\(v=${v}\\), \\(c=${c}\\) and \\(t=${t}\\). What is \\(\\frac{\\partial L}{\\partial w}\\)?`,
        o: opts(fmt(ans), [0, d * v, d * x, -ans, 2 * ans, ans / 2].map(fmt)),
        s: `Pre-activation \\(z=wx+b=0\\), so \\(h=\\tanh(0)=0\\) and \\(\\tanh'(0)=1-\\tanh^2(0)=1\\). Output \\(y=v\\cdot 0+c=${c}\\), so \\(y-t=${d}\\). By the chain rule, \\(\\frac{\\partial L}{\\partial w}=(y-t)\\cdot v\\cdot\\tanh'(0)\\cdot x=${par(d)}\\cdot${par(v)}\\cdot 1\\cdot${par(x)}=${fmt(ans)}\\).`,
      };
    }
    const [bStr, p] = pick([['0', 0.5], ['\\ln 3', 0.75], ['-\\ln 3', 0.25]]);
    const x = pick([-4, -2, 2, 4]), y = pick([0, 1]), ans = (p - y) * x;
    return {
      q: `A single-neuron binary classifier computes \\(p=\\sigma(wx+b)\\) with binary cross-entropy loss ${dm(R`L=-[y\ln p+(1-y)\ln(1-p)] .`)} Assume \\(x=${x}\\), \\(y=${y}\\), \\(w=0\\) and \\(b=${bStr}\\). What is \\(\\frac{\\partial L}{\\partial w}\\)?`,
      o: opts(fmt(ans), [(y - p) * x, p - y, (p - y) * p * (1 - p) * x, p * x, 0, -2 * ans].map(fmt)),
      s: `At \\(w=0\\), \\(z=wx+b=${bStr}\\), so \\(p=\\sigma(${bStr})=${fmt(p)}\\). For sigmoid + BCE the derivative simplifies cleanly to \\(\\frac{\\partial L}{\\partial z}=p-y=${fmt(p - y)}\\). Multiplying by \\(\\frac{\\partial z}{\\partial w}=x=${x}\\) gives \\(\\frac{\\partial L}{\\partial w}=${fmt(p - y)}\\cdot${par(x)}=${fmt(ans)}\\).`,
    };
  });

  function initQ(hard) {
    const a = pick([28, 64, 100, 784]), h1 = pick([128, 256, 512]), h2 = pick([32, 48, 96]), o = pick([2, 5, 10]);
    const sizes = hard ? [a, h1, h2, o] : [a, h1, o];
    const names = hard ? ['the input', 'the first hidden layer', 'the second hidden layer', 'the output'] : ['the input', 'the hidden layer', 'the output'];
    const l = ri(0, sizes.length - 2), Din = sizes[l], Dout = sizes[l + 1], scheme = pick(['He', 'Glorot']);
    const f = (n, d) => m(`\\sigma^2=\\frac{${n}}{${d}}`);
    const other = l === 0 ? [sizes[1], sizes[2]] : [sizes[l - 1], sizes[l]];
    const correct = scheme === 'He' ? f(2, Din) : f(4, `${Din}+${Dout}`);
    const cands = scheme === 'He'
      ? [f(2, Dout), f(4, `${Din}+${Dout}`), f(1, Din), f(2, `${Din}+${Dout}`), f(2, other[0] === Din ? other[1] : other[0])]
      : [f(2, Din), f(4, `${other[0]}+${other[1]}`), f(4, sizes.join('+')), f(2, `${Din}+${Dout}`), f(4, `${sizes[0]}+${sizes.at(-1)}`)];
    const recall = hard ? '' : `Recall that for a layer with a ReLU activation function, the variance of the weights under He and Glorot initialisation is ${dm(R`\sigma^2_{\text{He}}=\frac{2}{D_{\text{in}}},\qquad \sigma^2_{\text{Glorot}}=\frac{4}{D_{\text{in}}+D_{\text{out}}},`)} where \\(D_{\\text{in}}\\) and \\(D_{\\text{out}}\\) are the input and output dimensionalities of the layer. `;
    return {
      q: `${recall}Consider a fully connected ReLU network with input dimension ${a}, ${hard ? `two hidden layers of sizes ${h1} and ${h2}` : `a single hidden layer of size ${h1}`}, and output dimension ${o}. We initialise the weight matrix that maps from ${names[l]} to ${names[l + 1]} using <b>${scheme}</b> initialisation${hard ? ' (in the form used by Prince for ReLU layers)' : ''}. What variance should we use?`,
      o: opts(correct, cands, (k) => f(2 * k + 4, `${Din}+${Dout}`)),
      s: `For this weight matrix \\(D_{\\text{in}}=${Din}\\) and \\(D_{\\text{out}}=${Dout}\\). ${scheme === 'He' ? `He: \\(\\sigma^2=2/D_{\\text{in}}=2/${Din}\\) (keeps the forward-pass variance stable through a ReLU).` : `Glorot: \\(\\sigma^2=4/(D_{\\text{in}}+D_{\\text{out}})=4/(${Din}+${Dout})\\) (a compromise between forward and backward stability).`}`,
    };
  }
  add('w2_init', 2, 'Initialisation', 1, 'calc', () => initQ(false));
  add('w2_init_h', 2, 'Initialisation', 2, 'calc', () => initQ(true));

  const lnS = (a) => (a === 1 ? '0' : `\\ln ${a}`);
  add('w2_softmax', 2, 'Softmax & cross-entropy', 1, 'calc', () => {
    const a = shuffle([1, 2, 3, 4, 5, 6]).slice(0, 3), S = sum(a), k = ri(0, 2);
    return {
      q: `A classifier outputs the logits ${dm(R`\mathbf{z}=\begin{bmatrix}${a.map(lnS).join('&')}\end{bmatrix}`)} for three classes. What probability does the softmax function assign to class ${k + 1}?`,
      o: mo(opts(frac(a[k], S), [frac(a[(k + 1) % 3], S), frac(a[(k + 2) % 3], S), frac(1, 3), frac(a[k], S + 1), frac(a[k], Math.max(...a))])),
      s: `\\(e^{\\ln a}=a\\), so the exponentiated logits are \\((${a.join(',')})\\) with sum ${S}. \\(\\text{softmax}(\\mathbf z)_{${k + 1}}=${a[k]}/${S}=${frac(a[k], S)}\\).`,
    };
  });
  add('w2_ce', 2, 'Softmax & cross-entropy', 2, 'calc', () => {
    const a = shuffle([1, 2, 3, 4, 5, 6]).slice(0, 3), S = sum(a), k = ri(0, 2);
    const L = (n, d) => { const f = frac(n, d); return `\\ln ${f}`; };
    return {
      q: `A network outputs the logits \\(\\mathbf{z}=\\begin{bmatrix}${a.map(lnS).join('&')}\\end{bmatrix}\\) for a single example whose true class is class ${k + 1}. What is the value of the cross-entropy loss (as computed by ${ic('nn.CrossEntropyLoss')}, natural logarithm)?`,
      o: mo(opts(L(S, a[k]), [L(S, a[(k + 1) % 3]), L(S, a[(k + 2) % 3]), `\\ln ${S}`, frac(a[k], S), L(a[k], S), `\\ln ${a[k] + 1}`])),
      s: `Softmax probability of the true class: \\(p=${a[k]}/${S}\\). Cross-entropy \\(=-\\ln p=\\ln\\frac{${S}}{${a[k]}}=${L(S, a[k])}\\approx${fmt(Math.log(S / a[k]))}\\).`,
    };
  });
  add('w2_bce', 2, 'Loss functions', 2, 'calc', () => {
    const a = pick([2, 3, 4, 7]), pos = Math.random() < 0.5, y = pick([0, 1]);
    const same = pos === (y === 1), correct = same ? `\\ln\\frac{${a + 1}}{${a}}` : `\\ln ${a + 1}`;
    return {
      q: `A binary classifier outputs the logit \\(z=${pos ? '' : '-'}\\ln ${a}\\), which is passed through a sigmoid to give \\(p=\\Pr(y=1\\mid x)\\). The true label is \\(y=${y}\\). What is the binary cross-entropy loss \\(-[y\\ln p+(1-y)\\ln(1-p)]\\)?`,
      o: mo(opts(correct, [`\\ln\\frac{${a + 1}}{${a}}`, `\\ln ${a + 1}`, `\\ln ${a}`, frac(a, a + 1), frac(1, a + 1)])),
      s: `\\(p=\\sigma(z)=\\frac{1}{1+e^{-z}}=${pos ? frac(a, a + 1) : frac(1, a + 1)}\\). With \\(y=${y}\\) the loss is \\(-\\ln ${y ? 'p' : '(1-p)'}=-\\ln ${same ? frac(a, a + 1) : frac(1, a + 1)}=${correct}\\).`,
    };
  });
  add('w2_gauss_nll', 2, 'Loss functions', 2, 'calc', () => {
    const sg = pick([2, 3]), r = pick([-3, -2, -1, 1, 2, 3]), mu = ri(-2, 4), d = r * sg, t = mu + d;
    const e = (c) => `\\ln ${sg} + ${fmt(c)}`;
    return {
      q: `A network predicts a Gaussian distribution over a scalar target with mean \\(\\mu=${mu}\\) and standard deviation \\(\\sigma=${sg}\\). The observed target is \\(t=${t}\\). Recall that ${dm(R`-\log p(t\mid\mu,\sigma)=\log\sigma+\frac12\left(\frac{t-\mu}{\sigma}\right)^2+\text{const.}`)} What is the negative log-likelihood, ignoring the constant?`,
      o: mo(opts(e(r * r / 2), [fmt(d * d / 2), e(d * d / 2), e(r * r), fmt(r * r / 2), `${sg} + ${fmt(r * r / 2)}`])),
      s: `\\(\\frac{t-\\mu}{\\sigma}=\\frac{${d}}{${sg}}=${r}\\), so the loss is \\(\\ln ${sg}+\\frac12\\cdot${r * r}=\\ln ${sg}+${fmt(r * r / 2)}\\).`,
    };
  });

  function sgdIters(hard) {
    let N, B;
    if (!hard) { N = pick([1000, 2000, 6000, 50000, 60000, 12800]); B = pick([10, 20, 50, 100, 200, 64, 128].filter((b) => N % b === 0)); }
    else { N = pick([1000, 10000, 50000, 60000]); B = pick([32, 64, 128, 256].filter((b) => N % b !== 0)); }
    const E = ri(2, hard ? 10 : 20), per = Math.ceil(N / B);
    return {
      q: `A model is trained with mini-batch SGD on a training set of ${N} examples using batch size ${B} for ${E} epochs.${hard ? ' The last, smaller batch of each epoch is also used (PyTorch default <code>drop_last=False</code>).' : ''} How many times is ${ic('optimizer.step()')} called (i.e. how many parameter updates are performed)?`,
      o: opts(E * per, [E * Math.floor(N / B), per, E * N, E * per + E, E * B, Math.floor(N / B), E * (per - 1)].filter((v) => v > 0)),
      s: `One epoch = one pass over the data = \\(\\lceil ${N}/${B}\\rceil=${per}\\) batches (updates). Over ${E} epochs: \\(${E}\\times${per}=${E * per}\\).`,
    };
  }
  add('w2_sgd_iters', 2, 'Optimisation', 1, 'calc', () => sgdIters(false));
  add('w2_sgd_iters_h', 2, 'Optimisation', 2, 'calc', () => sgdIters(true));

  add('w2_gd_step', 2, 'Optimisation', 1, 'calc', () => {
    let w, x, t, al, gr;
    do { w = ri(-2, 3); x = pick([1, 2, 3]); t = ri(-3, 6); al = pick([0.5, 0.1, 0.25]); gr = 2 * (w * x - t) * x; } while (gr === 0);
    return {
      q: `Consider the loss \\(L(w)=(wx-t)^2\\) for a single training example with \\(x=${x}\\) and \\(t=${t}\\). Starting from \\(w=${w}\\), what is the value of \\(w\\) after one step of gradient descent with learning rate \\(\\alpha=${al}\\)?`,
      o: opts(fmt(w - al * gr), [w + al * gr, w - al * gr / 2, w - al * 2 * (w * x - t), w - gr, gr].map(fmt)),
      s: `\\(\\frac{\\partial L}{\\partial w}=2(wx-t)x=2\\cdot${par(w * x - t)}\\cdot${x}=${gr}\\). Update: \\(w\\leftarrow w-\\alpha\\frac{\\partial L}{\\partial w}=${w}-${al}\\cdot${par(gr)}=${fmt(w - al * gr)}\\).`,
    };
  });

  add('w2_momentum', 2, 'Optimisation', 2, 'calc', () => {
    const p0 = pick([1, 2, 3, 5]), al = pick([0.1, 1]), g1 = pick([4, 8, -4, 12]), g2 = pick([2, 4, -2, 6, 8]);
    const m1 = g1 / 2, m2 = m1 / 2 + g2 / 2, ans = p0 - al * (m1 + m2);
    return {
      q: `SGD with momentum (Prince 2023, ch. 6) updates a parameter \\(\\phi\\) as ${dm(R`m_{t+1}=\beta\,m_t+(1-\beta)\,g_t,\qquad \phi_{t+1}=\phi_t-\alpha\,m_{t+1},`)} with \\(m_0=0\\). Let \\(\\phi_0=${p0}\\), \\(\\alpha=${al}\\), \\(\\beta=0.5\\), and suppose the gradients at the first two steps are \\(g_0=${g1}\\) and \\(g_1=${g2}\\). What is \\(\\phi_2\\)?`,
      o: opts(fmt(ans), [p0 - al * (g1 + g2), p0 - al * m1, p0 - al * m2, p0 - al * (g1 / 2 + g2 / 2), p0 + al * (m1 + m2)].map(fmt)),
      s: `\\(m_1=0.5\\cdot0+0.5\\cdot${par(g1)}=${fmt(m1)}\\), \\(\\phi_1=${p0}-${al}\\cdot${par(m1)}=${fmt(p0 - al * m1)}\\). \\(m_2=0.5\\cdot${par(m1)}+0.5\\cdot${par(g2)}=${fmt(m2)}\\), \\(\\phi_2=${fmt(p0 - al * m1)}-${al}\\cdot${par(m2)}=${fmt(ans)}\\).`,
    };
  });

  add('w2_autograd_accum', 2, 'Autograd', 1, 'code', () => {
    const x = pick([1, 2, 3]), a = pick([1, 2, 3]), k = pick([2, 3]), zero = Math.random() < 0.35;
    const one = 2 * a * x, ans = zero ? one : k * one;
    return {
      q: `Consider the following PyTorch code:${code(`x = torch.tensor(${x}.0, requires_grad=True)\nfor _ in range(${k}):\n${zero ? '    if x.grad is not None:\n        x.grad.zero_()\n' : ''}    y = ${a} * x**2\n    y.backward()\nprint(x.grad.item())`)}What is printed?`,
      o: opts(ans, [one, k * one, a * x * x, k * a * x * x, 0, 2 * a, (k + 1) * one]),
      s: `\\(\\frac{dy}{dx}=${2 * a}x=${one}\\) at \\(x=${x}\\). ${zero ? `The gradient is zeroed before each backward pass, so only the last one remains: ${one}.` : `PyTorch <b>accumulates</b> gradients in <code>.grad</code> on every <code>backward()</code> call, so after ${k} calls: \\(${k}\\times${one}=${ans}\\). This is why training loops call <code>optimizer.zero_grad()</code>.`}`,
    };
  });

  add('w2_autograd_graph', 2, 'Autograd', 1, 'code', () => {
    const a = ri(2, 5), b = ri(2, 5), T = pick([0, 1, 2]), ask = pick(['a', 'a', 'b']);
    const expr = ['a * b + a', '(a + b) * a', 'a * a * b'][T];
    const fa = [b + 1, 2 * a + b, 2 * a * b][T], fb = [a, a, a * a][T], fval = [a * b + a, (a + b) * a, a * a * b][T];
    const ans = ask === 'a' ? fa : fb;
    const why = [
      `\\(f=ab+a\\Rightarrow \\partial f/\\partial a=b+1=${fa}\\), \\(\\partial f/\\partial b=a=${fb}\\)`,
      `\\(f=a^2+ab\\Rightarrow \\partial f/\\partial a=2a+b=${fa}\\), \\(\\partial f/\\partial b=a=${fb}\\)`,
      `\\(f=a^2b\\Rightarrow \\partial f/\\partial a=2ab=${fa}\\), \\(\\partial f/\\partial b=a^2=${fb}\\)`][T];
    return {
      q: `Consider the following PyTorch code:${code(`a = torch.tensor(${a}.0, requires_grad=True)\nb = torch.tensor(${b}.0, requires_grad=True)\nf = ${expr}\nf.backward()`)}What is the value of ${ic(ask + '.grad')}?`,
      o: opts(ans, [fa, fb, b, a, fval, a + b, a * b, 1]),
      s: `${why}. When a variable is used several times in the graph, the contributions from each use are <b>summed</b>.`,
    };
  });

  // =====================================================================
  // WEEK 3 — performance, regularisation, residual networks
  // =====================================================================
  add('w3_dropout', 3, 'Dropout', 1, 'calc', () => {
    const [p, as] = pick([[0.2, [4, 8]], [0.25, [3, 6]], [0.5, [1, 3, 2]], [0.8, [1, 2]]]);
    const a = pick(as), train = Math.random() < 0.65, ans = train ? a / (1 - p) : a;
    return {
      q: `A hidden unit has activation \\(${a}\\) just before an ${ic(`nn.Dropout(p=${p})`)} layer. The model is in <b>${train ? 'training' : 'evaluation'}</b> mode (${ic(train ? 'model.train()' : 'model.eval()')})${train ? ' and this unit is <i>not</i> dropped' : ''}. What value does the dropout layer output for this unit?`,
      o: opts(fmt(ans), [a, a / (1 - p), a * (1 - p), a * p, a / p, 0].map(fmt)),
      s: train
        ? `PyTorch uses "inverted dropout": during training surviving activations are scaled by \\(\\frac{1}{1-p}=\\frac{1}{${fmt(1 - p)}}\\) so the expected value is unchanged: \\(${a}/${fmt(1 - p)}=${fmt(ans)}\\).`
        : `In evaluation mode dropout is the identity (no units dropped, no rescaling, because the rescaling already happened during training). Output: ${a}.`,
    };
  });

  add('w3_bn_params', 3, 'Batch normalisation', 1, 'calc', () => {
    const C = pick([16, 32, 64, 128]);
    return {
      q: `How many <b>learnable</b> parameters does ${ic(`nn.BatchNorm2d(${C})`)} have (default arguments)?`,
      o: opts(2 * C, [C, 4 * C, 2, 3 * C]),
      s: `One scale \\(\\gamma\\) and one shift \\(\\delta\\) per channel: \\(2\\times${C}=${2 * C}\\). The running mean and variance (another ${2 * C} numbers) are buffers updated by moving average, not learned by gradient descent.`,
    };
  });
  add('w3_bn_params_h', 3, 'Batch normalisation', 2, 'calc', () => {
    const Ci = pick([3, 16, 32]), Co = pick([32, 64, 128]), k = pick([3, 5]), W = k * k * Ci * Co;
    return {
      q: `How many learnable parameters does the following block have?${code(`nn.Sequential(\n    nn.Conv2d(${Ci}, ${Co}, kernel_size=${k}, padding=${(k - 1) / 2}, bias=False),\n    nn.BatchNorm2d(${Co}),\n    nn.ReLU(),\n)`)}`,
      o: opts(W + 2 * Co, [W + 3 * Co, W, W + 4 * Co, W + 2 * Ci, W + Co]),
      s: `Conv weights: \\(${k}\\cdot${k}\\cdot${Ci}\\cdot${Co}=${W}\\) (no bias — it would be cancelled by the batch-norm mean subtraction anyway). BatchNorm: \\(2\\cdot${Co}=${2 * Co}\\) (\\(\\gamma,\\delta\\) per channel). Total ${W + 2 * Co}.`,
    };
  });

  add('w3_bn_compute', 3, 'Batch normalisation', 1, 'calc', () => {
    const mu = ri(-2, 5), d = pick([2, 3, 4]), ga = pick([2, 3, 0.5, -1]), de = ri(-2, 3);
    const batch = shuffle([mu - d, mu - d, mu + d, mu + d]), i = ri(0, 3), x = batch[i], s = x > mu ? 1 : -1;
    return {
      q: `During training, a batch-normalisation layer receives the following pre-activations for one hidden unit across a batch of four examples: ${dm(`[${batch.join(',\\ ')}]`)} The layer has learned scale \\(\\gamma=${ga}\\) and shift \\(\\delta=${de}\\). Ignoring the small constant \\(\\epsilon\\), what does the layer output for example ${i + 1} (value ${x})?`,
      o: opts(fmt(ga * s + de), [s, ga * x + de, ga * s * d + de, -ga * s + de, ga * s, s + de, x - mu].map(fmt)),
      s: `Batch mean \\(m=${mu}\\); batch standard deviation \\(s=${d}\\) (every value is ${d} from the mean). Standardise: \\((${x}-${par(mu)})/${d}=${s}\\). Then scale and shift: \\(\\gamma\\cdot${par(s)}+\\delta=${fmt(ga * s + de)}\\).`,
    };
  });

  add('w3_res_paths', 3, 'Residual networks', 1, 'calc', () => {
    const K = ri(3, 8);
    return {
      q: `A residual network consists of \\(K=${K}\\) residual blocks in sequence, each computing \\(\\mathbf h_{k+1}=\\mathbf h_k+f_k(\\mathbf h_k)\\). When the network is "unravelled", how many distinct computational paths lead from the input to the output?`,
      o: opts(2 ** K, [K, 2 * K, K * K, K + 1, 2 ** (K - 1), 2 ** K - 1]),
      s: `At every block the signal can either take the skip connection or go through \\(f_k\\): 2 choices per block, so \\(2^{${K}}=${2 ** K}\\) paths. This is why residual networks can be viewed as ensembles of shallower networks.`,
    };
  });

  add('w3_l2_step', 3, 'Regularisation', 2, 'calc', () => {
    const w = pick([2, -2, 4, 1]), gr = pick([1, -1, 2, 0.5]), la = pick([0.5, 1, 0.1]), al = pick([0.1, 0.5]);
    const ans = w - al * (gr + la * w);
    return {
      q: `We train with L2 regularisation: the total loss is \\(\\tilde L(w)=L(w)+\\frac{\\lambda}{2}w^2\\) with \\(\\lambda=${la}\\). At the current value \\(w=${w}\\) the gradient of the data term is \\(\\frac{\\partial L}{\\partial w}=${gr}\\). What is \\(w\\) after one gradient-descent step with learning rate \\(\\alpha=${al}\\)?`,
      o: opts(fmt(ans), [w - al * gr, w - al * gr - la * w, w - al * (gr - la * w), w + al * (gr + la * w), w * (1 - al * la), w - al * (gr + la * w / 2)].map(fmt)),
      s: `\\(\\frac{\\partial\\tilde L}{\\partial w}=\\frac{\\partial L}{\\partial w}+\\lambda w=${gr}+${la}\\cdot${par(w)}=${fmt(gr + la * w)}\\). Update: \\(${w}-${al}\\cdot${par(fmt(gr + la * w))}=${fmt(ans)}\\). Equivalently \\(w\\leftarrow(1-\\alpha\\lambda)w-\\alpha\\frac{\\partial L}{\\partial w}\\) — "weight decay".`,
    };
  });

  // =====================================================================
  // WEEK 4 — convolutional networks
  // =====================================================================
  const shp = (c, h, w) => `<code>(channels, height, width) = (${c}, ${h}, ${w})</code>`;
  add('w4_conv_out', 4, 'Conv output size', 1, 'calc', () => {
    const N = pick([5, 7, 8, 10, 16, 28, 32]), K = pick([3, 5]), S = pick([1, 2]), P = pick([0, 1, 2]);
    const Ci = pick([1, 3, 5, 8]), Co = pick([6, 10, 16, 32]);
    const out = Math.floor((N + 2 * P - K) / S) + 1, np = Math.floor((N - K) / S) + 1;
    return {
      q: `Consider a 2D convolutional layer with padding ${P} (height and width), a stride of ${S} (height and width), no bias, and ${Co} kernels of size <code>(channels_in, kernel_height, kernel_width)=(${Ci}, ${K}, ${K})</code>. For an input tensor of size <code>(channels, height, width)=(${Ci}, ${N}, ${N})</code>, what is the output size of the layer?`,
      o: opts(shp(Co, out, out), [shp(Ci, out, out), shp(Co, N, N), shp(Co, Math.max(out - 1, out + 2 * (out < 2)), Math.max(out - 1, out + 2 * (out < 2))), shp(Co, out + 1, out + 1), shp(Co, np, np), shp(Co * Ci, out, out)], (k) => shp(Co, out + k + 1, out + k + 1)),
      s: `The layer has ${Co} kernels → ${Co} output channels. Spatial size: \\(\\left\\lfloor\\frac{N+2P-K}{S}\\right\\rfloor+1=\\left\\lfloor\\frac{${N}+${2 * P}-${K}}{${S}}\\right\\rfloor+1=${out}\\). Output: (${Co}, ${out}, ${out}).`,
    };
  });
  add('w4_conv_out_h', 4, 'Conv output size', 2, 'calc', () => {
    const H = pick([17, 24, 31, 40]), W = pick([20, 28, 33, 45]), kh = pick([3, 5]), kw = pick([3, 5, 7]), S = pick([2, 3]), P = pick([0, 1, 2]), D = pick([1, 2, 2]);
    const Ci = pick([3, 8]), Co = pick([12, 24]);
    const f = (n, k, d) => Math.floor((n + 2 * P - (d * (k - 1) + 1)) / S) + 1;
    const oh = f(H, kh, D), ow = f(W, kw, D);
    return {
      q: `What is the output shape of the following layer for an input of shape <code>[B, ${Ci}, ${H}, ${W}]</code>?${code(`nn.Conv2d(${Ci}, ${Co}, kernel_size=(${kh}, ${kw}), stride=${S}, padding=${P}, dilation=${D})`)}`,
      o: opts(`<code>[B, ${Co}, ${oh}, ${ow}]</code>`, [`<code>[B, ${Co}, ${f(H, kh, 1)}, ${f(W, kw, 1)}]</code>`, `<code>[B, ${Co}, ${ow}, ${oh}]</code>`, `<code>[B, ${Ci}, ${oh}, ${ow}]</code>`, `<code>[B, ${Co}, ${oh + 1}, ${ow + 1}]</code>`, `<code>[B, ${Co}, ${f(H, kh, D) - 1}, ${f(W, kw, D) - 1}]</code>`], (k) => `<code>[B, ${Co}, ${oh + k + 1}, ${ow + k}]</code>`),
      s: `Effective kernel size with dilation: \\(K_{\\text{eff}}=D(K-1)+1\\) → height ${D * (kh - 1) + 1}, width ${D * (kw - 1) + 1}. Height: \\(\\lfloor(${H}+${2 * P}-${D * (kh - 1) + 1})/${S}\\rfloor+1=${oh}\\). Width: \\(\\lfloor(${W}+${2 * P}-${D * (kw - 1) + 1})/${S}\\rfloor+1=${ow}\\). Channels = ${Co}.`,
    };
  });

  function convCompute(hard) {
    const cfg = hard ? pick([{ n: 4, k: 3, s: 1, p: 0 }, { n: 5, k: 3, s: 2, p: 0 }, { n: 3, k: 2, s: 2, p: 1 }]) : pick([{ n: 4, k: 2, s: 2, p: 0 }, { n: 4, k: 2, s: 2, p: 0 }, { n: 3, k: 2, s: 1, p: 0 }]);
    const X = randMat(cfg.n, cfg.n, () => ri(0, hard ? 2 : 3));
    let K;
    do { K = randMat(cfg.k, cfg.k, () => pick(hard ? [0, 0, 1, 1, -1] : [0, 1, 1, -1, 2])); } while (K.flat().filter((v) => v).length < 2);
    const O = conv2d(X, K, cfg.s, cfg.p), r = O.length, c = O[0].length;
    const cands = [];
    if (cfg.s > 1) { const alt = conv2d(X, K, 1, cfg.p); cands.push(mat(crop(alt, r, c)), mat(alt)); }
    if (cfg.p > 0) cands.push(mat(crop(conv2d(X, K, 1, 0), r, c)));
    cands.push(mat(conv2d(X, flip(K), cfg.s, cfg.p)));
    cands.push(mat(conv2d(X, K.map((row) => row.map(Math.abs)), cfg.s, cfg.p)));
    if (cfg.p === 0) cands.push(mat(pool2d(X, cfg.k, cfg.s, (w) => Math.max(...w))));
    // worked first element
    const terms = [];
    for (let a = 0; a < cfg.k; a++) for (let b = 0; b < cfg.k; b++) {
      const i = a - cfg.p, j = b - cfg.p, xv = i >= 0 && j >= 0 ? X[i][j] : 0;
      terms.push(`${par(K[a][b])}\\cdot${xv}`);
    }
    return {
      q: `Consider a 2D convolutional layer with ${cfg.p ? `zero padding ${cfg.p}` : 'no padding'}, a stride of ${cfg.s} (both height and width), no bias, and the kernel ${dm(`K=${mat(K)}.`)} The input to the layer is ${dm(`X=${mat(X)}.`)} What is the output of the layer? (As in PyTorch, the kernel is not flipped.)`,
      o: mo(opts(mat(O), cands, perturb(O))),
      s: `Output size: \\(\\lfloor(${cfg.n}+${2 * cfg.p}-${cfg.k})/${cfg.s}\\rfloor+1=${r}\\), so the output is \\(${r}\\times${c}\\). Slide the kernel in steps of ${cfg.s} and take the element-wise product-sum with each window. Top-left element: \\(${terms.join('+')}=${O[0][0]}\\). Full output: \\(${mat(O)}\\).`,
    };
  }
  add('w4_conv_compute', 4, 'Convolution by hand', 1, 'calc', () => convCompute(false));
  add('w4_conv_compute_h', 4, 'Convolution by hand', 2, 'calc', () => convCompute(true));

  function poolQ(hard) {
    const mean = (w) => sum(w) / w.length;
    let n, k, s, avg = false;
    if (!hard) { n = pick([4, 6]); k = 2; s = 2; avg = n === 4 && Math.random() < 0.4; }
    else { [n, k, s] = pick([[5, 3, 2], [4, 2, 1], [5, 2, 2]]); }
    const X = randMat(n, n, () => (avg ? 4 * ri(0, 3) : pick([0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9])));
    const f = avg ? mean : (w) => Math.max(...w), O = pool2d(X, k, s, f), r = O.length;
    const cands = [mat(pool2d(X, k, s, avg ? (w) => Math.max(...w) : (w) => Math.min(...w))), mat(crop(X, r, r))];
    if (!avg) cands.push(mat(pool2d(X, k, s, (w) => Math.round(mean(w)))));
    if (s !== 1) cands.push(mat(pool2d(X, k, 1, f))); else cands.push(mat(pool2d(X, k, 2, f)));
    if (hard && k === 3) cands.push(mat(pool2d(X, 2, 2, f)));
    if (hard && n === 5 && k === 2) cands.push(mat(pool2d(X.map((row) => row.concat([0])).concat([[0, 0, 0, 0, 0, 0]]), 2, 2, f)));
    return {
      q: `Consider a 2D ${avg ? 'average' : 'max'} pooling layer with a kernel size of \\((${k},${k})\\), no padding, and a stride of ${s}. The input to the layer is ${dm(`X=${mat(X)}.`)} What is the output of the layer?`,
      o: mo(opts(mat(O), cands, perturb(O))),
      s: `Output size: \\(\\lfloor(${n}-${k})/${s}\\rfloor+1=${r}\\). Take the ${avg ? 'mean' : 'maximum'} over each \\(${k}\\times${k}\\) window, moving ${s} step${s > 1 ? 's' : ''} at a time${hard && n === 5 && k === 2 ? ' (the last row and column do not fit a full window and are dropped)' : ''}: \\(${mat(O)}\\).`,
    };
  }
  add('w4_pool', 4, 'Pooling', 1, 'calc', () => poolQ(false));
  add('w4_pool_h', 4, 'Pooling', 2, 'calc', () => poolQ(true));

  add('w4_conv_params', 4, 'Conv parameters', 1, 'calc', () => {
    const Ci = pick([1, 3, 8, 16]), Co = pick([8, 16, 32, 64]), K = pick([1, 3, 5]), bias = Math.random() < 0.6;
    const W = K * K * Ci * Co, ans = W + (bias ? Co : 0);
    return {
      q: `How many learnable parameters does the following layer have?${code(`nn.Conv2d(in_channels=${Ci}, out_channels=${Co}, kernel_size=${K}, bias=${bias ? 'True' : 'False'})`)}`,
      o: opts(ans, [bias ? W : W + Co, K * Ci * Co + Co, K * K * Co + Co, (K * K + 1) * Ci * Co, Ci * Co + Co, W + Ci, K * K * (Ci + Co)]),
      s: `Each of the ${Co} kernels has \\(${K}\\times${K}\\times${Ci}=${K * K * Ci}\\) weights${bias ? ' plus one bias' : ''}: \\((${K * K * Ci}${bias ? '+1' : ''})\\times${Co}=${ans}\\). Note that this does not depend on the image size.`,
    };
  });

  add('w4_cnn_flatten', 4, 'CNN design', 1, 'code', () => {
    const N = pick([28, 32, 64]), Ci = pick([1, 3]), C1 = pick([8, 16]), C2 = pick([16, 32]), k1 = pick([3, 5]), k2 = pick([3, 5]);
    const p1 = pick([0, (k1 - 1) / 2]), p2 = pick([0, (k2 - 1) / 2]);
    const n1 = N + 2 * p1 - k1 + 1, n1p = Math.floor(n1 / 2), n2 = n1p + 2 * p2 - k2 + 1, n2p = Math.floor(n2 / 2), ans = C2 * n2p * n2p;
    return {
      q: `The following network should classify images of shape <code>[B, ${Ci}, ${N}, ${N}]</code> into 10 classes. What value must replace <code>???</code>?${code(`nn.Sequential(\n    nn.Conv2d(${Ci}, ${C1}, kernel_size=${k1}, padding=${p1}),\n    nn.ReLU(),\n    nn.MaxPool2d(2),\n    nn.Conv2d(${C1}, ${C2}, kernel_size=${k2}, padding=${p2}),\n    nn.ReLU(),\n    nn.MaxPool2d(2),\n    nn.Flatten(),\n    nn.Linear(???, 10),\n)`)}`,
      o: opts(ans, [C2 * n2 * n2, n2p * n2p, C2 * (N / 4) * (N / 4), C1 * n2p * n2p, C2 * n2p, C2 * N * N, (C1 + C2) * n2p * n2p]),
      s: `Track the spatial size: ${N} → conv(k=${k1}, p=${p1}) → ${n1} → pool → ${n1p} → conv(k=${k2}, p=${p2}) → ${n2} → pool → ${n2p}. After flattening: channels × height × width \\(=${C2}\\times${n2p}\\times${n2p}=${ans}\\).`,
    };
  });

  add('w4_receptive', 4, 'Receptive field', 2, 'calc', () => {
    const L = pick([2, 3, 3]), layers = Array.from({ length: L }, () => ({ k: pick([3, 3, 5]), s: pick([1, 2]) }));
    let r = 1, j = 1; const steps = [];
    for (const l of layers) { r += (l.k - 1) * j; steps.push(`${r}`); j *= l.s; }
    const sk = sum(layers.map((l) => l.k)), x = (v) => `${v} × ${v}`;
    return {
      q: `A CNN stacks the following convolutional layers (no pooling, no dilation):<ul>${layers.map((l, i) => `<li>Layer ${i + 1}: kernel ${l.k}×${l.k}, stride ${l.s}</li>`).join('')}</ul>What is the receptive field (in input pixels) of a single unit in the output of layer ${L}?`,
      o: opts(x(r), [x(sk), x(layers.reduce((a, l) => a * l.k, 1)), x(sk - (L - 1)), x(layers.at(-1).k), x(r + 2), x(r - 2)], (k) => x(r + 2 * k + 2)),
      s: `Use \\(r_\\ell=r_{\\ell-1}+(k_\\ell-1)\\cdot j_{\\ell-1}\\) where \\(j\\) is the product of all earlier strides (start \\(r_0=1,\\ j_0=1\\)). Receptive field after each layer: ${steps.join(' → ')}. Answer: ${x(r)}.`,
    };
  });

  function conv1dQ(hard) {
    const d = hard ? 2 : 1, n = hard ? 7 : 6, s = pick([1, 2]), p = pick([0, 1]);
    const x = Array.from({ length: n }, () => ri(0, 4));
    let w; do { w = [pick([-1, 0, 1, 2]), pick([-1, 0, 1, 2]), pick([-1, 1, 2])]; } while (w.filter((v) => v).length < 2);
    const f = (ww, ss, pp, dd) => mat(conv1(x, ww, ss, pp, dd));
    function conv1(xx, ww, ss, pp, dd) {
      const xp = Array(pp).fill(0).concat(xx, Array(pp).fill(0)), out = [];
      for (let i = 0; i + dd * (ww.length - 1) < xp.length; i += ss) out.push(sum(ww.map((v, a) => v * xp[i + a * dd])));
      return [out];
    }
    const O = conv1(x, w, s, p, d);
    const cands = [f(w, s === 1 ? 2 : 1, p, d), f(w, s, p ? 0 : 1, d), f(w.slice().reverse(), s, p, d)];
    if (hard) cands.push(f(w, s, p, 1));
    return {
      q: `Consider a 1D convolutional layer with kernel size 3, stride ${s}, ${p ? 'zero padding 1' : 'no padding'}${hard ? ', dilation 2' : ''}, no bias, and weights \\(\\boldsymbol\\omega=${mat([w])}\\). The input is ${dm(`\\mathbf{x}=${mat([x])}.`)} What is the output of the layer?`,
      o: mo(opts(mat(O), cands, perturb(O))),
      s: `${p ? `Padded input: \\(${mat([[0].concat(x, [0])])}\\). ` : ''}${hard ? 'With dilation 2 the kernel reads positions \\(i, i+2, i+4\\) (effective size 5). ' : ''}Output length: \\(\\lfloor(${n}+${2 * p}-${d * 2 + 1})/${s}\\rfloor+1=${O[0].length}\\). Each output is \\(\\omega_1x_i+\\omega_2x_{i+${d}}+\\omega_3x_{i+${2 * d}}\\): \\(${mat(O)}\\).`,
    };
  }
  add('w4_conv1d', 4, 'Convolution by hand', 1, 'calc', () => conv1dQ(false));
  add('w4_conv1d_h', 4, 'Convolution by hand', 2, 'calc', () => conv1dQ(true));

  add('w4_transposed', 4, 'Transposed convolution', 2, 'calc', () => {
    const N = pick([4, 7, 8, 14, 16]), k = pick([2, 3, 4]), s = pick([1, 2]), p = pick([0, 1]);
    const out = (N - 1) * s - 2 * p + k, x = (v) => `${v} × ${v}`;
    return {
      q: `A decoder upsamples a feature map of spatial size ${N} × ${N} with${code(`nn.ConvTranspose2d(16, 8, kernel_size=${k}, stride=${s}, padding=${p})`)}What is the spatial size of the output?`,
      o: opts(x(out), [x(N * s), x(Math.floor((N + 2 * p - k) / s) + 1), x((N - 1) * s + k), x(N * s + k), x((N - 1) * s + 2 * p + k)], (kk) => x(out + kk)),
      s: `Transposed convolution inverts the size formula of a convolution: \\(N_{\\text{out}}=(N_{\\text{in}}-1)S-2P+K=(${N}-1)\\cdot${s}-${2 * p}+${k}=${out}\\).`,
    };
  });

  // =====================================================================
  // WEEK 5 — recurrent networks
  // =====================================================================
  const sh = (...a) => `<code>[${a.join(', ')}]</code>`;
  add('w5_lstm_shape', 5, 'RNN tensor shapes', 1, 'code', () => {
    const T = pick([20, 50, 64]), B = pick([8, 12]), I = pick([10, 32, 100]), H = pick([16, 24, 48]);
    if (Math.random() < 0.5) {
      return {
        q: `Consider the PyTorch LSTM layer${code(`lstm = nn.LSTM(input_size=${I}, hidden_size=${H})\nx = torch.empty([${T}, ${I}])\nz, (h_n, c_n) = lstm(x)`)}The input <code>x</code> has shape <code>[T, input_size]</code> with no batch dimension. What is the shape of the LSTM output <code>z</code>?`,
        o: opts(sh(T, H), [sh(T, I), sh(1, H), sh(H, T), sh(T, I + H), sh(H)]),
        s: `For an unbatched input <code>[T, input_size]</code> the output contains the hidden state for every time step: <code>[T, hidden_size]</code> = [${T}, ${H}].`,
      };
    }
    return {
      q: `Consider the PyTorch LSTM layer${code(`lstm = nn.LSTM(input_size=${I}, hidden_size=${H})\nx = torch.empty([${T}, ${B}, ${I}])\nz, (h_n, c_n) = lstm(x)`)}With the default <code>batch_first=False</code>, the input has shape <code>[T, B, input_size]</code>. What is the shape of <code>h_n</code>?`,
      o: opts(sh(1, B, H), [sh(T, B, H), sh(B, H), sh(B, 1, H), sh(T, B, I), sh(1, T, H)]),
      s: `<code>h_n</code> holds the <b>final</b> hidden state for each layer and direction: <code>[num_layers × num_directions, B, hidden_size]</code> = [1, ${B}, ${H}]. (The output <code>z</code> would be [${T}, ${B}, ${H}].)`,
    };
  });
  add('w5_lstm_shape_h', 5, 'RNN tensor shapes', 2, 'code', () => {
    const T = pick([20, 50, 64]), B = pick([8, 12]), I = pick([10, 32, 100]), H = pick([16, 24, 48]);
    const bi = Math.random() < 0.6, L = pick([1, 2, 3]), d = bi ? 2 : 1, ask = pick(['z', 'h_n']);
    const correct = ask === 'z' ? sh(B, T, d * H) : sh(L * d, B, H);
    const cands = ask === 'z'
      ? [sh(T, B, d * H), sh(B, T, bi ? H : 2 * H), sh(B, T, L * d * H), sh(L * d, B, H), sh(B, d * H), sh(B, T, I)]
      : [sh(B, L * d, H), sh(bi ? L : 2 * L, B, H), sh(B, T, d * H), sh(L * d, B, d * H), sh(L * d, T, H), sh(1, B, H), sh(d, B, H)];
    return {
      q: `Consider the PyTorch code${code(`lstm = nn.LSTM(input_size=${I}, hidden_size=${H}, num_layers=${L},\n               batch_first=True, bidirectional=${bi ? 'True' : 'False'})\nx = torch.empty([${B}, ${T}, ${I}])\nz, (h_n, c_n) = lstm(x)`)}What is the shape of <code>${ask}</code>?`,
      o: opts(correct, cands),
      s: ask === 'z'
        ? `With <code>batch_first=True</code> the output is <code>[B, T, D × hidden_size]</code> where D = ${d} (${bi ? 'bidirectional: forward and backward states are concatenated' : 'unidirectional'}). It only contains the <b>last layer</b>, so num_layers does not appear: [${B}, ${T}, ${d * H}].`
        : `<code>h_n</code> is always <code>[num_layers × D, B, hidden_size]</code> — <code>batch_first</code> does <b>not</b> affect it. Here ${L} × ${d} = ${L * d}: [${L * d}, ${B}, ${H}].`,
    };
  });

  add('w5_rnn_params', 5, 'RNN parameters', 1, 'calc', () => {
    const I = pick([4, 8, 10]), H = pick([5, 16, 20]), O = pick([2, 3, 4]), T = pick([10, 25, 50]);
    const ans = H * I + H * H + H + O * H + O;
    return {
      q: `An Elman RNN is defined by ${dm(R`\mathbf h_t=\tanh(W\mathbf x_t+U\mathbf h_{t-1}+\mathbf b),\qquad \mathbf y_t=V\mathbf h_t+\mathbf c,`)} with \\(\\mathbf x_t\\in\\mathbb R^{${I}}\\), \\(\\mathbf h_t\\in\\mathbb R^{${H}}\\) and \\(\\mathbf y_t\\in\\mathbb R^{${O}}\\). It is applied to sequences of length \\(T=${T}\\). How many parameters does the model have?`,
      o: opts(ans, [T * ans, H * I + H + O * H + O, H * I + H * H + O * H, H * I + H * H + H, (I + H + O) * H]),
      s: `\\(W:${H}\\times${I}=${H * I}\\), \\(U:${H}\\times${H}=${H * H}\\), \\(\\mathbf b:${H}\\), \\(V:${O}\\times${H}=${O * H}\\), \\(\\mathbf c:${O}\\). Total ${ans}. The parameters are <b>shared across time steps</b>, so the sequence length does not matter.`,
    };
  });
  add('w5_rnn_params_h', 5, 'RNN parameters', 2, 'calc', () => {
    const [name, gn] = pick([['RNN', 1], ['LSTM', 4], ['LSTM', 4], ['GRU', 3]]), I = pick([8, 10, 32]), H = pick([16, 20, 64]);
    const base = H * I + H * H, ans = gn * (base + 2 * H);
    const cands = [gn * (base + H), gn * base, gn * H * (I + H) + H, (gn === 4 ? 3 : 4) * (base + 2 * H), (gn === 1 ? 2 : 1) * (base + 2 * H), gn * (H * I + H * H + I)];
    return {
      q: `How many learnable parameters does ${ic(`nn.${name}(input_size=${I}, hidden_size=${H})`)} have? Recall that PyTorch keeps <i>two</i> bias vectors (<code>bias_ih</code> and <code>bias_hh</code>) for every gate/transformation.`,
      o: opts(ans, cands),
      s: `Each gate/transformation has an input matrix (\\(${H}\\times${I}\\)), a recurrent matrix (\\(${H}\\times${H}\\)) and two biases (\\(2\\times${H}\\)): ${base + 2 * H} parameters. A${name === 'LSTM' ? 'n LSTM has 4 of these (input, forget, output gates + candidate)' : name === 'GRU' ? ' GRU has 3 (reset, update gates + candidate)' : ' vanilla RNN has 1'}: \\(${gn}\\times${base + 2 * H}=${ans}\\).`,
    };
  });

  add('w5_rnn_forward', 5, 'RNN forward pass', 1, 'calc', () => {
    const w = pick([1, 2, -1]), u = pick([1, 2, -1, 0.5]), b = pick([0, 1, -1]), x = [ri(-2, 3), ri(-2, 3), ri(-2, 3)];
    let h = 0, hl = 0; const tr = [];
    for (const xt of x) { h = relu(w * xt + u * h + b); hl = w * xt + u * hl + b; tr.push(fmt(h)); }
    return {
      q: `A scalar RNN is defined by ${dm(R`h_t=\mathrm{ReLU}(w\,x_t+u\,h_{t-1}+b),\qquad h_0=0,`)} with \\(w=${w}\\), \\(u=${u}\\) and \\(b=${b}\\). What is \\(h_3\\) for the input sequence \\((x_1,x_2,x_3)=(${x.join(',')})\\)?`,
      o: opts(fmt(h), [hl, relu(w * x[2] + b), w * sum(x) + 3 * b, relu(w * x[2] + u * relu(w * x[1] + b) + b), sum(tr.map(Number))].map(fmt)),
      s: `Unroll step by step: \\(h_1=${tr[0]}\\), \\(h_2=\\mathrm{ReLU}(${w}\\cdot${par(x[1])}+${u}\\cdot${tr[0]}+${par(b)})=${tr[1]}\\), \\(h_3=\\mathrm{ReLU}(${w}\\cdot${par(x[2])}+${u}\\cdot${tr[1]}+${par(b)})=${tr[2]}\\).`,
    };
  });
  add('w5_bptt', 5, 'Backprop through time', 2, 'calc', () => {
    const u = pick([2, 3, -1, 0.5, -2]), w = pick([1, 2]), x = [nz(-2, 3), nz(-2, 3), nz(-2, 3)];
    const ans = x[2] + u * x[1] + u * u * x[0];
    return {
      q: `Consider the linear scalar RNN \\(h_t=u\\,h_{t-1}+w\\,x_t\\) with \\(h_0=0\\), \\(u=${u}\\) and \\(w=${w}\\), applied to the sequence \\((x_1,x_2,x_3)=(${x.join(',')})\\). The loss is \\(L=h_3\\). Using backpropagation through time, what is \\(\\frac{\\partial L}{\\partial w}\\)?`,
      o: opts(fmt(ans), [x[2], sum(x), u * u * x[0], x[2] + u * x[1], u ** 3, w * ans, x[0] + u * x[1] + u * u * x[2]].map(fmt)),
      s: `Unrolling: \\(h_3=w(x_3+u\\,x_2+u^2x_1)\\). The shared weight \\(w\\) is used at every time step, so its gradient sums the contribution of each step: \\(\\frac{\\partial L}{\\partial w}=x_3+u\\,x_2+u^2x_1=${x[2]}+${par(u)}\\cdot${par(x[1])}+${fmt(u * u)}\\cdot${par(x[0])}=${fmt(ans)}\\). Note the powers of \\(u\\): this is where vanishing (\\(|u|<1\\)) and exploding (\\(|u|>1\\)) gradients come from.`,
    };
  });

  add('w5_lstm_cell', 5, 'LSTM cell', 1, 'calc', () => {
    let f, i, gg, c, ans;
    do { f = pick([0, 0.5, 1]); i = pick([0, 0.5, 1]); gg = pick([-1, -0.5, 0.5, 1]); c = pick([-2, 2, 4, 3, -1]); ans = f * c + i * gg; } while (f === i);
    return {
      q: `Recall the LSTM cell-state update ${dm(R`\mathbf c_t=\mathbf f_t\odot\mathbf c_{t-1}+\mathbf i_t\odot\mathbf g_t,`)} where \\(\\mathbf f_t\\) is the forget gate, \\(\\mathbf i_t\\) the input gate and \\(\\mathbf g_t\\) the candidate. For one unit, the gate activations (after the sigmoid) are \\(f_t=${f}\\), \\(i_t=${i}\\), \\(o_t=0.5\\), the candidate (after tanh) is \\(g_t=${gg}\\), and the previous cell state is \\(c_{t-1}=${c}\\). What is \\(c_t\\)?`,
      o: opts(fmt(ans), [i * c + f * gg, c + gg, f * c, i * gg, 0.5 * ans, f * c + gg, f * (c + i * gg)].map(fmt)),
      s: `\\(c_t=f_t\\,c_{t-1}+i_t\\,g_t=${f}\\cdot${par(c)}+${i}\\cdot${par(gg)}=${fmt(ans)}\\). The output gate only enters the hidden state, \\(h_t=o_t\\tanh(c_t)\\). The <i>additive</i> update of \\(c_t\\) is what lets gradients flow over many time steps.`,
    };
  });

  add('w5_embedding', 5, 'Embeddings', 1, 'code', () => {
    const V = pick([1000, 5000, 10000, 30000]), D = pick([50, 64, 128, 300]), B = pick([8, 16, 32]), T = pick([12, 20, 40]);
    if (Math.random() < 0.5) return {
      q: `How many learnable parameters does ${ic(`nn.Embedding(num_embeddings=${V}, embedding_dim=${D})`)} have?`,
      o: opts(V * D, [V + D, V * D + D, V * D + V, D * D, V]),
      s: `An embedding layer is a lookup table with one \\(${D}\\)-dimensional vector per token: \\(${V}\\times${D}=${V * D}\\) parameters, no bias. It is equivalent to multiplying a one-hot vector by a \\(${V}\\times${D}\\) matrix.`,
    };
    return {
      q: `Consider${code(`emb = nn.Embedding(num_embeddings=${V}, embedding_dim=${D})\nx = torch.randint(0, ${V}, [${B}, ${T}])   # token indices\ny = emb(x)`)}What is the shape of <code>y</code>?`,
      o: opts(sh(B, T, D), [sh(B, T, V), sh(B, D), sh(B, T), sh(V, D), sh(B, T * D)]),
      s: `Every integer index is replaced by its ${D}-dimensional embedding vector, so a new last dimension is appended: [${B}, ${T}, ${D}].`,
    };
  });

  // =====================================================================
  // WEEK 6 — transformers
  // =====================================================================
  const rs = (a, b) => m(`\\mathbb{R}^{${a}\\times ${b}}`);
  add('w6_attn_shape', 6, 'Attention shapes', 1, 'calc', () => {
    const N = pick([10, 32, 64]), d = pick([128, 256, 512]), dv = pick([48, 100, 300]);
    const askW = Math.random() < 0.35;
    return {
      q: `Consider scaled dot-product attention ${dm(R`A=\underbrace{\text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_m}}\right)}_{W}V.`)} The query \\(Q\\), key \\(K\\), and value \\(V\\) tensors have shapes ${dm(R`Q\in\mathbb{R}^{${N}\times${d}},\quad K\in\mathbb{R}^{${N}\times${d}},\quad V\in\mathbb{R}^{${N}\times${dv}}.`)} What is the shape of the ${askW ? 'attention weight matrix \\(W\\)' : 'attention output \\(A\\)'}?`,
      o: opts(askW ? rs(N, N) : rs(N, dv), [rs(d, dv), rs(N, N), rs(N, dv), rs(d, N), rs(N, d), rs(d, d)]),
      s: `\\(QK^\\top\\) is \\(${N}\\times${N}\\) (one logit per query–key pair); softmax keeps that shape. Multiplying by \\(V\\in\\mathbb R^{${N}\\times${dv}}\\) gives \\(A\\in\\mathbb R^{${N}\\times${dv}}\\): one output row per query, with the dimensionality of the values.`,
    };
  });
  add('w6_attn_shape_h', 6, 'Attention shapes', 2, 'calc', () => {
    const nq = pick([7, 12, 20]), nk = pick([35, 50, 80]), d = pick([128, 256]), dv = pick([64, 300]);
    const askW = Math.random() < 0.5;
    return {
      q: `In an encoder–decoder transformer, cross-attention is computed as \\(A=\\text{softmax}(QK^\\top/\\sqrt{d})\\,V\\) with decoder queries \\(Q\\in\\mathbb{R}^{${nq}\\times${d}}\\) and encoder keys and values \\(K\\in\\mathbb{R}^{${nk}\\times${d}}\\), \\(V\\in\\mathbb{R}^{${nk}\\times${dv}}\\). What is the shape of the ${askW ? 'attention weight matrix \\(\\text{softmax}(QK^\\top/\\sqrt d)\\)' : 'output \\(A\\)'}?`,
      o: opts(askW ? rs(nq, nk) : rs(nq, dv), [rs(nk, dv), rs(nq, nk), rs(nq, dv), rs(nk, nq), rs(nq, d), rs(nk, nk), rs(nq, nq)]),
      s: `\\(QK^\\top\\in\\mathbb R^{${nq}\\times${nk}}\\): each of the ${nq} queries gets a distribution over the ${nk} keys. Multiplying by \\(V\\) (\\(${nk}\\times${dv}\\)) gives \\(${nq}\\times${dv}\\). The number of outputs always equals the number of queries.`,
    };
  });

  function attnCompute(hard) {
    const cols = shuffle([0, 1, 2]);
    const c1 = cols[0], c2 = hard || Math.random() < 0.6 ? cols[1] : cols[0], mcols = pick([3, 4]);
    const K = [c1, c2].map((c) => [0, 1, 2].map((j) => (j === c ? 1 : 0)));
    let V, Q, Wt, types;
    const scale = hard ? 4 : 2;
    do { V = randMat(2, mcols, () => scale * ri(0, hard ? 3 : 4)); } while (V[0].join() === V[1].join() || sum(V.flat()) === 0);
    if (!hard) {
      const a = [ri(0, 2), ri(0, 2)];
      Q = a.map((ai) => [0, 1, 2].map((j) => (j === c1 || j === c2 ? ai : ri(0, 2))));
      Wt = [[0.5, 0.5], [0.5, 0.5]]; types = ['u', 'u'];
    } else {
      do { types = [pick(['u', 'l', 'r']), pick(['u', 'l', 'r'])]; } while (types.join('') === 'uu');
      Q = types.map((t) => [0, 1, 2].map((j) => (j === c1 ? (t === 'l' ? '\\ln 3' : 0) : j === c2 ? (t === 'r' ? '\\ln 3' : 0) : ri(0, 2))));
      Wt = types.map((t) => (t === 'u' ? [0.5, 0.5] : t === 'l' ? [0.75, 0.25] : [0.25, 0.75]));
    }
    const A = matmul(Wt, V), avg = matmul([[0.5, 0.5], [0.5, 0.5]], V), tot = matmul([[1, 1], [1, 1]], V);
    const cands = [mat(tot), mat(V), mat([avg[0], V[0].map(() => 0)]), mat([tot[0], V[0].map(() => 0)])];
    if (hard) {
      cands.unshift(mat(avg), mat(matmul(Wt.map((r) => r.slice().reverse()), V)), mat(matmul(types.map((t) => (t === 'u' ? [0.5, 0.5] : t === 'l' ? [1, 0] : [0, 1])), V)));
    }
    const lg = Q.map((r) => [r[c1], r[c2]]);
    const fr = (v) => ({ 0.5: '\\tfrac12', 0.75: '\\tfrac34', 0.25: '\\tfrac14' }[v]);
    return {
      q: `Consider the (non-scaled) dot-product attention ${dm(R`A=\text{softmax}(QK^\top)\,V,`)} where the softmax is applied row-wise. Let the query, key and value matrices be ${dm(`Q=${mat(Q)},\\quad K=${mat(K)},\\quad V=${mat(V)}.`)} What is the attention output \\(A\\)?`,
      o: mo(opts(mat(A), cands, perturb(A))),
      s: `Attention logits: \\(QK^\\top=${mat(lg)}\\). Row-wise softmax${hard ? ' (using \\(e^{\\ln 3}=3\\), so \\([\\ln 3,\\ 0]\\mapsto[\\tfrac34,\\tfrac14]\\); equal logits give uniform weights)' : ' (equal logits in a row give uniform weights, whatever their value)'}: \\(W=${mat(Wt.map((r) => r.map(fr)))}\\). Then \\(A=WV=${mat(A)}\\).`,
    };
  }
  add('w6_attn_compute', 6, 'Attention by hand', 1, 'calc', () => attnCompute(false));
  add('w6_attn_compute_h', 6, 'Attention by hand', 2, 'calc', () => attnCompute(true));

  add('w6_attn_params', 6, 'Transformer parameters', 2, 'calc', () => {
    const E = pick([16, 32, 64, 128, 512]);
    if (Math.random() < 0.5) {
      const h = pick([2, 4, 8]), ans = 4 * E * E + 4 * E;
      return {
        q: `How many learnable parameters does ${ic(`nn.MultiheadAttention(embed_dim=${E}, num_heads=${h})`)} have? It contains query, key and value projections (each \\(${E}\\to${E}\\) in total across heads) and an output projection, all with biases.`,
        o: opts(ans, [3 * E * E + 3 * E, 4 * E * E, h * ans, E * E + E, ans / h, 3 * E * E + 4 * E]),
        s: `Four linear maps of size \\(${E}\\times${E}\\) with biases (Q, K, V, output): \\(4(${E}^2+${E})=${ans}\\). The number of heads does <b>not</b> change the count — each head just uses a slice of size \\(${E}/${h}=${E / h}\\).`,
      };
    }
    const N = pick([10, 50, 100]), ans = 3 * E * E + 3 * E;
    return {
      q: `A single-head self-attention layer (Prince 2023, ch. 12) processes \\(N=${N}\\) tokens of dimension \\(D=${E}\\). Queries, keys and values are computed as \\(\\boldsymbol\\beta_\\bullet+\\boldsymbol\\Omega_\\bullet\\mathbf x_n\\) with \\(\\boldsymbol\\Omega_q,\\boldsymbol\\Omega_k,\\boldsymbol\\Omega_v\\in\\mathbb R^{D\\times D}\\). How many parameters does the layer have?`,
      o: opts(ans, [4 * E * E + 4 * E, 3 * E * E, E * E + E, N * ans, 3 * N * E + 3 * E, 3 * N * N]),
      s: `Three weight matrices and three bias vectors: \\(3(D^2+D)=3(${E * E}+${E})=${ans}\\). The same parameters are shared by all tokens, so \\(N\\) does not matter — a transformer can process sequences of any length.`,
    };
  });

  add('w6_block_params', 6, 'Transformer parameters', 2, 'calc', () => {
    const d = pick([16, 32, 64]), ff = 4 * d, mha = 4 * d * d + 4 * d, ffn = 2 * d * ff + ff + d, ln = 4 * d;
    return {
      q: `A transformer encoder layer with model dimension \\(d=${d}\\) consists of<ul><li>multi-head self-attention: query, key, value and output projections, each \\(d\\to d\\) with bias;</li><li>a feed-forward network \\(d\\to${ff}\\to d\\) with biases;</li><li>two LayerNorm layers, each with a learnable gain and bias per dimension.</li></ul>How many learnable parameters does one layer have?`,
      o: opts(mha + ffn + ln, [mha + ffn, 4 * d * d + 2 * d * ff, mha + ffn + ln / 2, mha, ffn + ln, 3 * d * d + 3 * d + ffn + ln]),
      s: `Attention: \\(4(d^2+d)=${mha}\\). FFN: \\(${d}\\cdot${ff}+${ff}+${ff}\\cdot${d}+${d}=${ffn}\\). LayerNorms: \\(2\\cdot2d=${ln}\\). Total \\(${mha + ffn + ln}\\). Note the FFN holds about two thirds of the parameters.`,
    };
  });

  add('w6_causal_mask', 6, 'Masked attention', 1, 'calc', () => {
    const N = ri(4, 10), allowed = Math.random() < 0.5, a = N * (N + 1) / 2, b = N * (N - 1) / 2;
    return {
      q: `A decoder-only (autoregressive) transformer uses a causal mask so that each token can only attend to itself and to earlier tokens. For a sequence of \\(N=${N}\\) tokens, how many of the \\(N\\times N\\) attention entries are <b>${allowed ? 'not masked (allowed)' : 'masked out'}</b>?`,
      o: opts(allowed ? a : b, [a, b, N * N, N, N * (N - 1), 2 * N]),
      s: `Token \\(n\\) may attend to positions \\(1,\\dots,n\\): \\(1+2+\\dots+${N}=\\frac{N(N+1)}{2}=${a}\\) allowed entries (lower triangle incl. diagonal). The remaining \\(\\frac{N(N-1)}{2}=${b}\\) are set to \\(-\\infty\\) before the softmax.`,
    };
  });

  add('w6_temperature', 6, 'Temperature', 2, 'calc', () => {
    const half = Math.random() < 0.6;
    const base = half ? shuffle([1, 2, 3, 4]).slice(0, 3) : shuffle([1, 4, 9]);
    const eff = base.map((v) => (half ? v * v : Math.sqrt(v))), S = sum(eff), Sb = sum(base), k = ri(0, 2), tau = half ? 0.5 : 2;
    return {
      q: `A language model outputs the logits \\(\\mathbf z=\\begin{bmatrix}${base.map(lnS).join('&')}\\end{bmatrix}\\) over a vocabulary of three tokens. Tokens are sampled from \\(\\text{softmax}(\\mathbf z/\\tau)\\) with temperature \\(\\tau=${tau}\\). What is the probability of sampling token ${k + 1}?`,
      o: mo(opts(frac(eff[k], S), [frac(base[k], Sb), frac(1, 3), frac(eff[(k + 1) % 3], S), frac(eff[(k + 2) % 3], S), frac(base[(k + 1) % 3], Sb)])),
      s: `\\(e^{\\ln(a)/\\tau}=a^{1/\\tau}\\). With \\(\\tau=${tau}\\) the unnormalised weights are \\((${base.join(',')})^{${half ? 2 : '1/2'}}=(${eff.join(',')})\\), sum ${S}. Probability of token ${k + 1}: \\(${frac(eff[k], S)}\\). ${half ? 'Low temperature sharpens the distribution (→ argmax as τ→0).' : 'High temperature flattens the distribution (→ uniform as τ→∞).'}`,
    };
  });

  add('w6_attn_count', 6, 'Attention complexity', 1, 'calc', () => {
    const N = pick([8, 16, 32, 100, 512]), D = pick([64, 128, 768]);
    return {
      q: `A self-attention head processes a sequence of \\(N=${N}\\) tokens, each of dimension \\(D=${D}\\). How many attention weights (entries of the attention matrix) does it compute?`,
      o: opts(N * N, [N * D, D * D, N, N * N * D, 2 * N]),
      s: `Every token attends to every token: \\(N^2=${N * N}\\) weights. This quadratic growth in sequence length is the main computational bottleneck of transformers.`,
    };
  });

  // =====================================================================
  // WEEK 7 — unsupervised learning: AE, VAE, GAN
  // =====================================================================
  add('w7_kl', 7, 'VAE: KL term', 1, 'calc', () => {
    let m1, m2; do { m1 = ri(-2, 3); m2 = ri(-2, 3); } while (m1 === 0 && m2 === 0);
    const ans = (m1 * m1 + m2 * m2) / 2;
    return {
      q: `Recall that for a diagonal Gaussian posterior and a standard normal prior ${dm(R`D_{KL}\big(\mathcal N(\boldsymbol\mu,\text{diag}(\boldsymbol\sigma^2))\,\|\,\mathcal N(\mathbf 0,\mathbf I)\big)=\frac12\sum_d\left(\mu_d^2+\sigma_d^2-1-\ln\sigma_d^2\right).`)} A VAE encoder outputs \\(\\boldsymbol\\mu=(${m1},${m2})\\) and \\(\\boldsymbol\\sigma=(1,1)\\) for some input. What is the KL term of the ELBO?`,
      o: opts(fmt(ans), [m1 * m1 + m2 * m2, (m1 + m2) / 2, (m1 + m2) ** 2 / 2, 0, ans + 1, ans - 1].map(fmt)),
      s: `With \\(\\sigma_d=1\\): \\(\\sigma_d^2-1-\\ln\\sigma_d^2=0\\), so \\(D_{KL}=\\frac12(\\mu_1^2+\\mu_2^2)=\\frac12(${m1 * m1}+${m2 * m2})=${fmt(ans)}\\).`,
    };
  });
  add('w7_kl_h', 7, 'VAE: KL term', 2, 'calc', () => {
    const mu = pick([0, 1, 2, -1]), big = Math.random() < 0.5, s2 = big ? 4 : 0.25, c = (mu * mu + s2 - 1) / 2;
    const e = (cc, sg, t) => `${fmt(cc)} ${sg} ${t}`;
    return {
      q: `A VAE with a one-dimensional latent space has prior \\(p(z)=\\mathcal N(0,1)\\). For some input the encoder outputs \\(\\mu=${mu}\\) and \\(\\sigma^2=${big ? '4' : '\\tfrac14'}\\). Recall that \\(D_{KL}(\\mathcal N(\\mu,\\sigma^2)\\|\\mathcal N(0,1))=\\frac12(\\mu^2+\\sigma^2-1-\\ln\\sigma^2)\\). What is the KL divergence?`,
      o: mo(opts(e(c, big ? '-' : '+', '\\ln 2'), [fmt(c), e(c, big ? '+' : '-', '\\ln 2'), fmt(mu * mu / 2), e(c, big ? '-' : '+', '\\ln 4'), e(2 * c, big ? '-' : '+', '\\ln 2')])),
      s: `\\(\\frac12(\\mu^2+\\sigma^2-1)=\\frac12(${mu * mu}+${s2}-1)=${fmt(c)}\\) and \\(-\\frac12\\ln\\sigma^2=-\\frac12\\ln ${big ? '4' : '\\tfrac14'}=${big ? '-' : '+'}\\ln 2\\). So \\(D_{KL}=${e(c, big ? '-' : '+', '\\ln 2')}\\approx${fmt(c - 0.5 * Math.log(s2))}\\).`,
    };
  });

  function reparam(hard) {
    const mu = pick([-1, 0, 1, 1.5, 2]), ep = pick([-2, -1, -0.5, 0.5, 1, 1.5]);
    const [lv, sg] = hard ? pick([['\\ln 4', 2], ['\\ln 9', 3], ['-\\ln 4', 0.5], ['\\ln 16', 4]]) : [null, pick([0.5, 2, 3])];
    const z = mu + sg * ep;
    return {
      q: hard
        ? `A VAE encoder outputs the mean \\(\\mu=${mu}\\) and the <b>log-variance</b> \\(\\log\\sigma^2=${lv}\\) for a one-dimensional latent variable. Using the reparameterisation trick with noise sample \\(\\epsilon=${ep}\\), what is the latent sample \\(z\\)?`
        : `A VAE encoder outputs \\(\\mu=${mu}\\) and \\(\\sigma=${sg}\\) for a one-dimensional latent variable. Using the reparameterisation trick with noise sample \\(\\epsilon=${ep}\\sim\\mathcal N(0,1)\\), what is the latent sample \\(z\\)?`,
      o: opts(fmt(z), [mu + sg * sg * ep, mu + ep, mu * sg + ep, sg + mu * ep, mu - sg * ep, mu + ep / sg].map(fmt)),
      s: `${hard ? `\\(\\sigma=\\exp(\\tfrac12\\log\\sigma^2)=${sg}\\). ` : ''}\\(z=\\mu+\\sigma\\epsilon=${mu}+${sg}\\cdot${par(ep)}=${fmt(z)}\\). The randomness is moved into \\(\\epsilon\\), so \\(z\\) is a deterministic, differentiable function of \\(\\mu\\) and \\(\\sigma\\).`,
    };
  }
  add('w7_reparam', 7, 'VAE: reparameterisation', 1, 'calc', () => reparam(false));
  add('w7_reparam_h', 7, 'VAE: reparameterisation', 2, 'calc', () => reparam(true));

  add('w7_ae_params', 7, 'Autoencoders', 1, 'calc', () => {
    const D = pick([784, 100, 64]), H = pick([128, 32, 50]), L = pick([2, 8, 16]);
    const enc = D * H + H + H * L + L, dec = L * H + H + H * D + D;
    return {
      q: `How many parameters does the following autoencoder have?${code(`encoder = nn.Sequential(nn.Linear(${D}, ${H}), nn.ReLU(), nn.Linear(${H}, ${L}))\ndecoder = nn.Sequential(nn.Linear(${L}, ${H}), nn.ReLU(), nn.Linear(${H}, ${D}))`)}`,
      o: opts(enc + dec, [enc, dec, 2 * (D * H + H * L), enc + dec - D - H, 2 * enc, 2 * dec]),
      s: `Encoder: \\(${D}\\cdot${H}+${H}+${H}\\cdot${L}+${L}=${enc}\\). Decoder: \\(${L}\\cdot${H}+${H}+${H}\\cdot${D}+${D}=${dec}\\). Total ${enc + dec}. (Not exactly twice the encoder: the bias sizes differ.)`,
    };
  });

  add('w7_gan_opt', 7, 'GANs', 2, 'calc', () => {
    const [a, b] = pick([[0.6, 0.2], [0.1, 0.3], [0.3, 0.1], [0.2, 0.6], [0.5, 0.3], [0.45, 0.05], [0.2, 0.3], [0.1, 0.4]]);
    return {
      q: `For a fixed generator, the optimal GAN discriminator is \\(D^*(x)=\\frac{p_{\\text{data}}(x)}{p_{\\text{data}}(x)+p_g(x)}\\). At a particular point \\(x\\), the data density is \\(p_{\\text{data}}(x)=${a}\\) and the generator density is \\(p_g(x)=${b}\\). What does the optimal discriminator output at \\(x\\)?`,
      o: opts(fmt(a / (a + b)), [b / (a + b), a, 0.5, Math.abs(a - b), 1, a + b].map(fmt)),
      s: `\\(D^*(x)=\\frac{${a}}{${a}+${b}}=${fmt(a / (a + b))}\\). When the generator matches the data distribution, \\(D^*(x)=\\tfrac12\\) everywhere.`,
    };
  });

  function elbo(hard) {
    const Rc = -ri(60, 120), k = ri(5, 25), beta = hard ? pick([2, 4, 0.5]) : 1, ans = Rc - beta * k;
    return {
      q: hard
        ? `A \\(\\beta\\)-VAE is trained by maximising \\(\\mathcal L^\\beta=\\mathbb E_{q(z|x)}[\\log p(x|z)]-\\beta\\,D_{KL}(q(z|x)\\|p(z))\\) with \\(\\beta=${beta}\\). For one data point, the expected reconstruction log-likelihood is ${Rc} nats and the KL term is ${k} nats. What is \\(\\mathcal L^\\beta\\)?`
        : `For one data point, a VAE has an expected reconstruction log-likelihood \\(\\mathbb E_{q(z|x)}[\\log p(x|z)]=${Rc}\\) nats and \\(D_{KL}(q(z|x)\\|p(z))=${k}\\) nats. What is the value of the evidence lower bound (ELBO)?`,
      o: opts(fmt(ans), [Rc + beta * k, -Rc - beta * k, Rc - k, beta * Rc - k, Rc, beta * (Rc - k), -Rc + beta * k].map(fmt)),
      s: `\\(\\mathcal L=\\text{reconstruction}-${hard ? '\\beta\\cdot' : ''}\\text{KL}=${Rc}-${hard ? `${beta}\\cdot` : ''}${k}=${fmt(ans)}\\). ${hard ? 'With β>1 the latent code is pushed harder towards the prior (more regularised/disentangled, worse reconstructions).' : 'By construction \\(\\log p(x)\\ge\\mathcal L\\), so the true log-likelihood is at least this value.'}`,
    };
  }
  add('w7_elbo', 7, 'VAE: ELBO', 1, 'calc', () => elbo(false));
  add('w7_elbo_h', 7, 'VAE: ELBO', 2, 'calc', () => elbo(true));

  // =====================================================================
  // WEEK 8 — graph neural networks
  // =====================================================================
  function randGraph(n, extra) {
    const order = shuffle(Array.from({ length: n }, (_, i) => i)), E = new Set();
    for (let i = 0; i < n - 1; i++) E.add([order[i], order[i + 1]].sort().join());
    let tries = 0;
    while (E.size < n - 1 + extra && tries++ < 50) { const a = ri(0, n - 1), b = ri(0, n - 1); if (a !== b) E.add([a, b].sort().join()); }
    const edges = [...E].map((e) => e.split(',').map(Number));
    const A = randMat(n, n, () => 0);
    for (const [a, b] of edges) { A[a][b] = 1; A[b][a] = 1; }
    return { edges, A };
  }
  function gcn(hard) {
    const n = pick([4, 5]), { edges, A } = randGraph(n, pick([0, 1, 2])), x = Array.from({ length: n }, () => ri(0, 4)), i = ri(0, n - 1);
    const nb = (k) => A[k].map((v, j) => (v ? j : -1)).filter((j) => j >= 0);
    const agg1 = (k) => x[k] + sum(nb(k).map((j) => x[j]));
    const fig = `${graphSVG(n, edges)}<p>The scalar node features are \\(x_1,\\dots,x_${n}=${x.join(',\\ ')}\\).</p>`;
    if (!hard) {
      const w = pick([1, 2, -1, 3]), b = ri(-2, 2), ans = relu(b + w * agg1(i)), nbs = sum(nb(i).map((j) => x[j]));
      return {
        q: `Consider the graph shown below.${fig}A graph convolutional layer updates each node as ${dm(R`h_n=\mathrm{ReLU}\Big(\beta+\omega\Big(x_n+\sum_{m\in\text{ne}[n]}x_m\Big)\Big),`)} where \\(\\text{ne}[n]\\) is the set of neighbours of node \\(n\\), with \\(\\omega=${w}\\) and \\(\\beta=${b}\\). What is \\(h_${i + 1}\\)?`,
        o: opts(ans, [relu(b + w * nbs), relu(b + w * x[i]), relu(w * agg1(i)), relu(b + w * sum(x)), b + w * agg1(i), relu(b + w * agg1(i) / (nb(i).length + 1))].map(fmt)),
        s: `Node ${i + 1} has neighbours {${nb(i).map((j) => j + 1).join(', ')}}. Aggregate (self + neighbours): \\(${x[i]}+${nb(i).map((j) => x[j]).join('+')}=${agg1(i)}\\). Then \\(h_${i + 1}=\\mathrm{ReLU}(${b}+${par(w)}\\cdot${agg1(i)})=${ans}\\). In matrix form this is \\(\\mathbf X(\\mathbf A+\\mathbf I)\\).`,
      };
    }
    const h1 = x.map((_, k) => agg1(k)), ans = h1[i] + sum(nb(i).map((j) => h1[j]));
    const a2 = sum(nb(i).map((j) => sum(nb(j).map((l) => x[l]))));
    return {
      q: `Consider the graph shown below.${fig}Two graph convolutional layers with sum aggregation are applied, each computing ${dm(R`h^{(k+1)}_n=h^{(k)}_n+\sum_{m\in\text{ne}[n]}h^{(k)}_m,\qquad h^{(0)}_n=x_n`)} (weights 1, no bias, no non-linearity). What is \\(h^{(2)}_${i + 1}\\)?`,
      o: opts(ans, [h1[i], a2, sum(x), sum(h1), 2 * h1[i], ans - x[i]].map(fmt)),
      s: `After layer 1: \\(\\mathbf h^{(1)}=(${h1.join(',')})\\). Node ${i + 1} has neighbours {${nb(i).map((j) => j + 1).join(', ')}}, so \\(h^{(2)}_${i + 1}=${h1[i]}+${nb(i).map((j) => h1[j]).join('+')}=${ans}\\). Equivalently \\(\\mathbf x(\\mathbf A+\\mathbf I)^2\\): after two layers a node sees its 2-hop neighbourhood.`,
    };
  }
  add('w8_gcn', 8, 'GCN by hand', 1, 'calc', () => gcn(false));
  add('w8_gcn_h', 8, 'GCN by hand', 2, 'calc', () => gcn(true));

  add('w8_walks', 8, 'Adjacency matrix', 2, 'calc', () => {
    const n = 4, { edges, A } = randGraph(n, pick([1, 2])), L = pick([2, 2, 3]), i = ri(0, n - 1), j = ri(0, n - 1);
    const A2 = matmul(A, A), A3 = matmul(A2, A), P = L === 2 ? A2 : A3, deg = sum(A[i]);
    return {
      q: `An undirected graph has the adjacency matrix ${dm(`\\mathbf A=${mat(A)}.`)}${graphSVG(n, edges)}How many distinct walks of length ${L} are there from node ${i + 1} to node ${j + 1}?`,
      o: opts(P[i][j], [A[i][j], deg, (L === 2 ? A3 : A2)[i][j], P[i][j] + 1, sum(A[j]), edges.length]),
      s: `The entry \\((i,j)\\) of \\(\\mathbf A^L\\) counts walks of length \\(L\\) from \\(i\\) to \\(j\\). Here \\(\\mathbf A^{${L}}=${mat(P)}\\), so the answer is \\((\\mathbf A^{${L}})_{${i + 1}${j + 1}}=${P[i][j]}\\).${i === j && L === 2 ? ' (For \\(i=j\\) and \\(L=2\\) this is just the degree of the node.)' : ''}`,
    };
  });

  add('w8_gnn_params', 8, 'GNN parameters', 1, 'calc', () => {
    const N = pick([50, 100, 1000]), D = [pick([8, 16, 32]), pick([16, 32, 64]), pick([2, 4, 8])];
    const W = D[0] * D[1] + D[1] * D[2], B = D[1] + D[2];
    return {
      q: `A two-layer graph convolutional network operates on a graph with \\(N=${N}\\) nodes. Each layer computes ${dm(R`\mathbf H_{k+1}=a\big[\boldsymbol\beta_k\mathbf 1^\top+\boldsymbol\Omega_k\mathbf H_k(\mathbf A+\mathbf I)\big].`)} The node embeddings have dimension ${D[0]} at the input, ${D[1]} after the first layer and ${D[2]} after the second. How many learnable parameters does the network have?`,
      o: opts(W + B, [N * (W + B), W, W + B + N * N, sum(D), W + N * B, N * W + B]),
      s: `\\(\\boldsymbol\\Omega_0:${D[1]}\\times${D[0]}\\), \\(\\boldsymbol\\beta_0:${D[1]}\\), \\(\\boldsymbol\\Omega_1:${D[2]}\\times${D[1]}\\), \\(\\boldsymbol\\beta_1:${D[2]}\\). Total \\(${W}+${B}=${W + B}\\). The parameters are shared by all nodes, so the count is independent of \\(N\\) (and the adjacency matrix is data, not a parameter).`,
    };
  });

  add('w8_edges', 8, 'Adjacency matrix', 1, 'calc', () => {
    const n = pick([4, 5, 6]), { edges, A } = randGraph(n, pick([0, 1, 2, 3])), tot = sum(A.flat());
    if (Math.random() < 0.5) return {
      q: `An undirected graph (no self-loops) has the adjacency matrix ${dm(`\\mathbf A=${mat(A)}.`)} How many edges does the graph have?`,
      o: opts(edges.length, [tot, n, n - 1, tot / 2 + 1, n * (n - 1) / 2]),
      s: `Every undirected edge appears twice in \\(\\mathbf A\\) (as \\(A_{ij}\\) and \\(A_{ji}\\)). Sum of all entries is ${tot}, so there are \\(${tot}/2=${edges.length}\\) edges.`,
    };
    const k = ri(0, n - 1), deg = sum(A[k]);
    return {
      q: `An undirected graph has the adjacency matrix ${dm(`\\mathbf A=${mat(A)}.`)} With sum aggregation over neighbours <i>and the node itself</i> (i.e. using \\(\\mathbf A+\\mathbf I\\)), how many node embeddings are summed when updating node ${k + 1}?`,
      o: opts(deg + 1, [deg, n, edges.length, deg + 2, n - 1]),
      s: `Node ${k + 1} has degree ${deg} (row sum of \\(\\mathbf A\\)). Adding the identity includes the node itself: ${deg} + 1 = ${deg + 1}.`,
    };
  });

  add('w8_khop', 8, 'GNN receptive field', 2, 'calc', () => {
    const n = ri(7, 12), K = ri(1, 3), c = pick([1, 2, n, ri(3, n - 2)]);
    const ans = Math.min(n, c + K) - Math.max(1, c - K) + 1;
    return {
      q: `A chain (path) graph has ${n} nodes connected in a line: 1 – 2 – … – ${n}.${graphSVG(n, Array.from({ length: n - 1 }, (_, i) => [i, i + 1]), true)}A GNN with \\(K=${K}\\) graph convolutional layer${K > 1 ? 's' : ''} (each aggregating over the node itself and its direct neighbours) is applied. How many input node features can influence the final embedding of node ${c}?`,
      o: opts(ans, [K, K + 1, 2 * K + 1, 2 * K, n, ans + 1, ans - 1].filter((v) => v > 0)),
      s: `Each layer extends the receptive field by one hop, so after ${K} layer${K > 1 ? 's' : ''} node ${c} sees all nodes within distance ${K}: nodes ${Math.max(1, c - K)}…${Math.min(n, c + K)}, i.e. ${ans} nodes (in the interior this would be \\(2K+1=${2 * K + 1}\\); at the boundary the chain is cut off).`,
    };
  });

  // ---------- extra GNN generators ----------
  const nbrs = (A, k) => A[k].map((v, j) => (v ? j : -1)).filter((j) => j >= 0);
  const f2 = (v) => Number(v).toFixed(2);

  add('w8_mean_agg', 8, 'GCN by hand', 1, 'calc', () => {
    const n = pick([4, 5]), { edges, A } = randGraph(n, pick([0, 1, 2])), x = Array.from({ length: n }, () => ri(0, 6)), i = ri(0, n - 1);
    const nb = nbrs(A, i), w = pick([1, 2, 3]), b = ri(-2, 1);
    const S = x[i] + sum(nb.map((j) => x[j])), Snb = S - x[i];
    const ans = relu(b + w * S / (nb.length + 1));
    return {
      q: `Consider the graph shown below.${graphSVG(n, edges)}<p>The scalar node features are \\(x_1,\\dots,x_${n}=${x.join(',\\ ')}\\).</p>A graph layer with <b>mean</b> aggregation over the node itself and its neighbours computes ${dm(R`h_n=\mathrm{ReLU}\Big(\beta+\omega\cdot\frac{1}{|\text{ne}[n]|+1}\Big(x_n+\sum_{m\in\text{ne}[n]}x_m\Big)\Big)`)} with \\(\\omega=${w}\\) and \\(\\beta=${b}\\). What is \\(h_${i + 1}\\)?`,
      o: opts(fmt(ans), [relu(b + w * S), relu(b + w * Snb / nb.length), relu(b + w * S / nb.length), relu(b + w * x[i]), relu(w * S / (nb.length + 1)), b + w * S / (nb.length + 1)].map(fmt)),
      s: `Node ${i + 1} has neighbours {${nb.map((j) => j + 1).join(', ')}}, so ${nb.length + 1} values are averaged: \\((${[x[i], ...nb.map((j) => x[j])].join('+')})/${nb.length + 1}=${fmt(S / (nb.length + 1))}\\). Then \\(h_${i + 1}=\\mathrm{ReLU}(${b}+${w}\\cdot${fmt(S / (nb.length + 1))})=${fmt(ans)}\\). In matrix form (nodes as columns): \\(\\mathbf X(\\mathbf A+\\mathbf I)\\tilde{\\mathbf D}^{-1}\\).`,
    };
  });

  add('w8_kipf', 8, 'GCN by hand', 2, 'calc', () => {
    const n = pick([4, 5]), { edges, A } = randGraph(n, pick([1, 2])), x = Array.from({ length: n }, () => ri(1, 6)), i = ri(0, n - 1);
    const d = A.map((r) => sum(r)), dt = d.map((v) => v + 1), set = [i, ...nbrs(A, i)];
    const ans = sum(set.map((j) => x[j] / Math.sqrt(dt[i] * dt[j])));
    const noSelfDeg = sum(set.map((j) => x[j] / Math.sqrt(d[i] * d[j])));
    const mean = sum(set.map((j) => x[j])) / dt[i];
    const colOnly = sum(set.map((j) => x[j] / dt[j]));
    return {
      q: `Consider the graph shown below.${graphSVG(n, edges)}<p>The scalar node features are \\(x_1,\\dots,x_${n}=${x.join(',\\ ')}\\).</p>A Kipf &amp; Welling graph convolution (no weights, no bias, no activation) computes \\(\\mathbf h=\\tilde{\\mathbf D}^{-1/2}(\\mathbf A+\\mathbf I)\\tilde{\\mathbf D}^{-1/2}\\mathbf x\\), where \\(\\tilde{\\mathbf D}\\) is the diagonal degree matrix of \\(\\mathbf A+\\mathbf I\\). That is ${dm(R`h_n=\sum_{m\in\text{ne}[n]\cup\{n\}}\frac{x_m}{\sqrt{\tilde d_n\,\tilde d_m}},\qquad \tilde d_n=\deg(n)+1.`)}What is \\(h_${i + 1}\\) (rounded to two decimals)?`,
      o: opts(f2(ans), [mean, noSelfDeg, colOnly, sum(set.map((j) => x[j])), ans * dt[i]].map(f2), (k) => f2(ans + 0.13 * k)),
      s: `\\(\\tilde d=(${dt.join(',')})\\). Node ${i + 1} (\\(\\tilde d=${dt[i]}\\)) sums over {${set.map((j) => j + 1).join(', ')}}: ${m(set.map((j) => `\\frac{${x[j]}}{\\sqrt{${dt[i]}\\cdot${dt[j]}}}`).join('+') + `\\approx${f2(ans)}`)}. Compare plain mean aggregation, \\(${sum(set.map((j) => x[j]))}/${dt[i]}=${f2(mean)}\\): the symmetric normalisation also down-weights messages from high-degree neighbours.`,
    };
  });

  add('w8_gat', 8, 'Graph attention', 2, 'calc', () => {
    const k = ri(2, 3), ids = [1, ...shuffle([2, 3, 4, 5]).slice(0, k)];
    let w, z;
    do { w = ids.map(() => ri(1, 4)); z = ids.map(() => ri(-3, 6)); } while (new Set(w).size < 2);
    const W = sum(w), ans = sum(w.map((v, j) => v * z[j])) / W;
    const best = z[w.indexOf(Math.max(...w))];
    const lab = (v) => (v === 1 ? '0' : `\\ln ${v}`);
    return {
      q: `In a graph attention layer, node 1 attends to itself and to its neighbours ${ids.slice(1).join(', ')}. The transformed (scalar) embeddings are \\(z_${ids[0]},${ids.slice(1).map((j) => `z_${j}`).join(',')}=${z.join(',\\ ')}\\), and the unnormalised attention scores are \\(e_{1${ids[0]}},${ids.slice(1).map((j) => `e_{1${j}}`).join(',')}=${w.map(lab).join(',\\ ')}\\). The attention weights are the softmax of the scores over \\(\\{1\\}\\cup\\text{ne}[1]\\), and the output (before any activation) is \\(h_1=\\sum_m a_{1m}z_m\\). What is \\(h_1\\)?`,
      o: opts(fmt(ans), [sum(z) / z.length, sum(w.map((v, j) => v * z[j])), best, sum(w.map((v, j) => Math.log(v) * z[j])), sum(z)].map(fmt)),
      s: `\\(e^{e_{1m}}=(${w.join(',')})\\), so the softmax weights are \\((${w.map((v) => frac(v, W)).join(',')})\\). Then \\(h_1=\\frac{${w.map((v, j) => `${v}\\cdot${par(z[j])}`).join('+')}}{${W}}=${fmt(ans)}\\). Unlike a GCN, the weights come from the embeddings themselves, not from the node degrees.`,
    };
  });

  add('w8_sage_params', 8, 'GNN parameters', 2, 'calc', () => {
    const D = [pick([8, 16, 32]), pick([16, 32, 64]), pick([16, 32])], C = pick([2, 3, 10]), N = pick([30, 200]);
    const layers = [0, 1].map((k) => 2 * D[k] * D[k + 1] + D[k + 1]), head = D[2] * C + C, ans = sum(layers) + head;
    const gcn = sum([0, 1].map((k) => D[k] * D[k + 1] + D[k + 1])) + head;
    return {
      q: `A graph classifier for molecules with about ${N} atoms uses two GraphSAGE-style layers, each with separate weights for the node itself and for the mean of its neighbours: ${dm(R`\mathbf h^{(k+1)}_n=\mathrm{ReLU}\Big(\boldsymbol\beta_k+\boldsymbol\Omega^{\text{self}}_k\mathbf h^{(k)}_n+\boldsymbol\Omega^{\text{nb}}_k\tfrac{1}{|\text{ne}[n]|}\textstyle\sum_{m\in\text{ne}[n]}\mathbf h^{(k)}_m\Big).`)} The embedding sizes are ${D[0]} → ${D[1]} → ${D[2]}. The node embeddings are then mean-pooled and passed to a linear layer with ${C} outputs. How many learnable parameters does the model have?`,
      o: opts(ans, [gcn, sum(layers), ans * N, ans + sum([0, 1].map((k) => D[k + 1])), sum(layers) + D[2] * C]),
      s: `Layer 1: \\(2\\cdot${D[0]}\\cdot${D[1]}+${D[1]}=${layers[0]}\\). Layer 2: \\(2\\cdot${D[1]}\\cdot${D[2]}+${D[2]}=${layers[1]}\\). Head: \\(${D[2]}\\cdot${C}+${C}=${head}\\). Total ${ans}. Mean pooling has no parameters, and nothing depends on the number of atoms. A GCN with a single shared \\(\\boldsymbol\\Omega_k\\) would have ${gcn}.`,
    };
  });

  add('w8_sampling', 8, 'GNN receptive field', 2, 'calc', () => {
    const K = pick([2, 2, 3]), s = Array.from({ length: K }, () => pick([5, 10, 15, 25])), B = pick([1, 8, 32]);
    let prod = 1, tot = 1; for (const v of s) { prod *= v; tot += prod; }
    const ans = B * tot;
    return {
      q: `To train a ${K}-layer GNN on a huge graph, GraphSAGE-style neighbour sampling is used: for each target node, ${s.map((v, k) => `${v} neighbours are sampled at hop ${k + 1}`).join(', ')} (with each sampled node sampling its own neighbours at the next hop). A mini-batch contains ${B} target node${B > 1 ? 's' : ''}. In the worst case (no overlaps), how many node embeddings must be computed across all hops, including the target nodes themselves?`,
      o: opts(ans, [B * (1 + sum(s)), B * prod, B * (tot - 1), tot, B * sum(s)]),
      s: `Per target: \\(1${s.map((_, k) => '+' + s.slice(0, k + 1).join('\\cdot')).join('')}=${tot}\\). Times ${B} targets gives ${ans}. Without sampling, the \\(K\\)-hop neighbourhood grows like \\(\\bar d^K\\) (e.g. average degree 50 → \\(50^${K}\\) nodes per target), which is why full-batch or full-neighbourhood training does not scale.`,
    };
  });

  add('w8_link', 8, 'Link prediction', 1, 'calc', () => {
    const pairs = [[1, 2], [1, 3], [1, 4], [2, 3], [2, 4], [3, 4]];
    let H, dots, cand;
    do {
      H = Array.from({ length: 4 }, () => [ri(-2, 2), ri(-2, 2)]);
      cand = shuffle(pairs).slice(0, 4);
      dots = cand.map(([a, b]) => H[a - 1][0] * H[b - 1][0] + H[a - 1][1] * H[b - 1][1]);
    } while (dots.filter((v) => v === Math.max(...dots)).length > 1);
    const best = dots.indexOf(Math.max(...dots)), name = ([a, b]) => `Nodes ${a} and ${b}`;
    return {
      q: `A GNN has produced the final node embeddings ${m(H.map((h, k) => `\\mathbf h_${k + 1}=(${h.join(',')})`).join(',\\ '))}. The probability of an edge between nodes \\(m\\) and \\(n\\) is predicted as \\(\\sigma(\\mathbf h_m^\\top\\mathbf h_n)\\). Which of the following pairs is predicted to be <b>most likely</b> to be connected?`,
      o: [name(cand[best]), ...cand.filter((_, k) => k !== best).map(name)],
      s: `\\(\\sigma\\) is increasing, so compare the dot products: ${cand.map(([a, b], k) => `\\(\\mathbf h_${a}^\\top\\mathbf h_${b}=${dots[k]}\\)`).join(', ')}. The largest is for nodes ${cand[best].join(' and ')}.`,
    };
  });

  // =====================================================================
  // PYTORCH CODE GENERATORS (2025 exam & lab patterns across Weeks 1–8)
  // =====================================================================

  // W1: Image-to-MLP nn.Sequential with Flatten (2025 Exam Q4 pattern)
  add('w1_seq_image_mlp', 1, 'PyTorch networks', 1, 'code', () => {
    const C = pick([1, 3]), H = pick([8, 10, 12, 16, 28]), W = H;
    const h = pick([32, 64, 128]), K = pick([3, 4, 5, 10]), flat = C * H * W;
    const [actName, actCls] = pick([['ReLU', 'nn.ReLU()'], ['tanh', 'nn.Tanh()']]);
    const soft = Math.random() < 0.6;
    const tail = soft ? `,\n    nn.Softmax(dim=1)` : '';
    const ok = code(`nn.Sequential(\n    nn.Flatten(),\n    nn.Linear(${flat}, ${h}),\n    ${actCls},\n    nn.Linear(${h}, ${h}),\n    ${actCls},\n    nn.Linear(${h}, ${K})${tail}\n)`);
    const d1 = code(`nn.Sequential(\n    nn.Linear(${C}, ${H}, ${W}, ${h}),\n    ${actCls},\n    nn.Linear(${h}, ${h}),\n    ${actCls},\n    nn.Linear(${h}, ${K})${tail}\n)`);
    const d2 = code(`nn.Sequential(\n    nn.Linear(${flat}, ${h}),\n    ${actCls},\n    nn.Linear(${h}, ${h}),\n    ${actCls},\n    nn.Linear(${h}, ${K})${tail}\n)`);
    const d3 = code(`nn.Sequential(\n    nn.Flatten(${h}),\n    ${actCls},\n    nn.Linear(${h}, ${h}),\n    ${actCls},\n    nn.Linear(${K})${tail}\n)`);
    return {
      q: `Consider constructing a fully connected network with two hidden layers of size ${h} that takes a ${H}×${W} image with ${C} channel${C > 1 ? 's' : ''} as input and classifies it into ${K} classes${soft ? ' (outputting class probabilities)' : ' (outputting raw logits)'}. All internal nodes use the ${actName} activation function. The input tensor has shape <code>[B, ${C}, ${H}, ${W}]</code>, and <code>nn</code> has been imported from <code>torch</code>. Which snippet implements this network correctly?`,
      o: [ok, d1, d2, d3],
      s: `An image tensor <code>[B, ${C}, ${H}, ${W}]</code> must be flattened first (<code>nn.Flatten()</code> keeps batch dim <code>B</code> and produces \\(${C}\\cdot${H}\\cdot${W}=${flat}\\) features). Each <code>nn.Linear(in_features, out_features)</code> requires exactly two dimension arguments. Omitting <code>Flatten</code> causes a shape mismatch on the last dimension.`,
    };
  });

  // W1: Network diagram to nn.Sequential (2025 Mock Q2 pattern)
  add('w1_diag_to_seq', 1, 'PyTorch networks', 1, 'code', () => {
    const [a, h, o] = shuffle([2, 3, 4, 5]).slice(0, 3);
    const [actName, actCls] = pick([['sigmoid', 'nn.Sigmoid()'], ['ReLU', 'nn.ReLU()'], ['tanh', 'nn.Tanh()']]);
    const ok = code(`nn.Sequential(\n    nn.Linear(${a}, ${h}),\n    ${actCls},\n    nn.Linear(${h}, ${o}),\n)`);
    const d1 = code(`nn.Sequential(\n    nn.Linear(${o}, ${h}),\n    ${actCls},\n    nn.Linear(${h}, ${a}),\n)`);
    const d2 = code(`nn.Sequential(\n    nn.Linear(${a}, ${h}, ${o}),\n    ${actCls},\n)`);
    const d3 = code(`nn.Sequential(\n    nn.Linear(${a}, ${h}),\n    ${actCls},\n    nn.Linear(${h}, ${h}),\n    ${actCls},\n    nn.Linear(${h}, ${o}),\n)`);
    return {
      q: `Consider the fully connected neural network shown below, where \\(\\mathbf x\\in\\mathbb R^{${a}}\\) is the input and \\(\\mathbf y\\in\\mathbb R^{${o}}\\) is the output.${netSVG([a, h, o])}All internal nodes use the ${actName} activation function, and there is no activation function on the output. Assuming <code>nn</code> has been imported from <code>torch</code>, which snippet implements this network correctly?`,
      o: [ok, d1, d2, d3],
      s: `The diagram has ${a} inputs, one hidden layer of ${h} units, and ${o} outputs: <code>nn.Linear(${a}, ${h})</code> → <code>${actCls}</code> → <code>nn.Linear(${h}, ${o})</code>. Remember <code>nn.Linear(in_features, out_features)</code> takes the input dimension first.`,
    };
  });

  // W2: Model + Loss input/target shape compatibility (2025 Mock Q4 pattern)
  add('w2_loss_shapes', 2, 'PyTorch losses', 1, 'code', () => {
    const Din = pick([4, 6, 8, 12]), H = pick([16, 32]);
    const kind = pick(['mse', 'ce', 'bce']);
    const Dout = kind === 'bce' ? 1 : pick([2, 3, 5]);
    const lossCls = kind === 'mse' ? 'nn.MSELoss()' : kind === 'ce' ? 'nn.CrossEntropyLoss()' : 'nn.BCEWithLogitsLoss()';
    const pair = (ix, tx) => `<code>input : ${ix}, target : ${tx}</code>`;
    const ok = kind === 'ce' ? pair(`[B, ${Din}]`, `[B]`) : pair(`[B, ${Din}]`, `[B, ${Dout}]`);
    const cands = kind === 'ce'
      ? [pair(`[B, ${Din}]`, `[B, ${Dout}]`), pair(`[B, ${H}]`, `[B]`), pair(`[B, ${Dout}]`, `[B, ${Din}]`), pair(`[${Din}, B]`, `[B]`)]
      : [pair(`[B, ${Din}]`, `[B]`), pair(`[B, ${H}]`, `[B, ${Dout}]`), pair(`[B, ${Din}]`, `[${Dout}, B]`), pair(`[B, ${Dout}]`, `[B, ${Din}]`)];
    const why = kind === 'ce'
      ? `<code>nn.CrossEntropyLoss()</code> expects logits of shape <code>[B, ${Dout}]</code> and integer class indices of shape <code>[B]</code>.`
      : `<code>${lossCls}</code> requires the prediction <code>[B, ${Dout}]</code> and <code>target</code> to have the exact same shape (passing <code>[B]</code> would either error or silently broadcast).`;
    return {
      q: `Consider the following PyTorch model and loss function:${code(`model = nn.Sequential(\n    nn.Linear(${Din}, ${H}),\n    nn.ReLU(),\n    nn.Linear(${H}, ${Dout})\n)\nloss = ${lossCls}`)}Let <code>B</code> denote the batch size. For which shapes of <code>input</code> and <code>target</code> (with appropriate dtypes) does <code>loss(model(input), target)</code> evaluate correctly?`,
      o: opts(ok, cands),
      s: `The first linear layer expects input shape <code>[*, ${Din}]</code> and outputs <code>[B, ${Dout}]</code>. ${why}`,
    };
  });

  // W2: Pick correct classifier + loss snippet (2025 Exam Q7 pattern)
  add('w2_ce_vs_softmax', 2, 'PyTorch losses', 1, 'code', () => {
    const Din = pick([8, 10, 16, 20]), H = pick([16, 32, 64]), C = pick([3, 4, 5, 10]);
    const ok = code(`model = nn.Sequential(\n    nn.Linear(${Din}, ${H}),\n    nn.ReLU(),\n    nn.Linear(${H}, ${C})\n)\nloss = nn.CrossEntropyLoss()`);
    const d1 = code(`model = nn.Sequential(\n    nn.Linear(${Din}, ${H}),\n    nn.ReLU(),\n    nn.Linear(${H}, ${C}),\n    nn.Softmax(dim=1)\n)\nloss = nn.CrossEntropyLoss()`);
    const d2 = code(`model = nn.Sequential(\n    nn.Linear(${Din}, ${H}),\n    nn.ReLU(),\n    nn.Linear(${H}, ${C})\n)\nloss = nn.Softmax(dim=1)`);
    const d3 = code(`model = nn.Sequential(\n    nn.Linear(${Din}, ${H}),\n    nn.ReLU(),\n    nn.Linear(${H}, 1)\n)\nloss = nn.CrossEntropyLoss()`);
    return {
      q: `Consider a fully connected network with one hidden layer of size ${H} that maps an <code>input</code> tensor of shape <code>[B, ${Din}]</code> to ${C} classes. The loss is computed as <code>loss(model(input), target)</code>, where <code>target</code> is a tensor of class indices of shape <code>[B]</code>. Which snippet defines the network and loss correctly?`,
      o: [ok, d1, d2, d3],
      s: `<code>nn.CrossEntropyLoss()</code> takes raw logits of shape <code>[B, ${C}]</code> and applies <code>log_softmax</code> internally, so the model must <b>not</b> end with <code>nn.Softmax</code>. Outputting 1 value does not match ${C} classes, and <code>nn.Softmax</code> is not a loss function.`,
    };
  });

  // W2: Autograd with .detach() / torch.no_grad()
  add('w2_autograd_detach', 2, 'Autograd', 2, 'code', () => {
    const x = pick([2, 3, 4]), a = pick([1, 2, 3]), b = pick([2, 3, 4]);
    const mode = pick(['detach', 'nograd']);
    if (mode === 'detach') {
      const yVal = a * x * x, ans = yVal * b, full = 3 * a * b * x * x, yBranch = 2 * a * b * x * x;
      return {
        q: `What is printed by the following PyTorch code?${code(`x = torch.tensor(${x}.0, requires_grad=True)\ny = ${a} * x**2\nz = y.detach() * (${b} * x)\nz.backward()\nprint(x.grad.item())`)}`,
        o: opts(ans, [full, yBranch, 0, b * x, a * x * x, ans + b]),
        s: `<code>y.detach()</code> evaluates to \\(${a}\\cdot${x}^2=${yVal}\\) as a constant cut off from the graph, so \\(z=${yVal}\\cdot(${b}x)=${ans}x\\) and \\(dz/dx=${ans}\\). Without <code>detach()</code> it would be \\(\\frac{d}{dx}(${a * b}x^3)=${full}\\).`,
      };
    }
    const ans = 2 * b * x, full = a + 2 * b * x;
    return {
      q: `What is printed by the following PyTorch code?${code(`x = torch.tensor(${x}.0, requires_grad=True)\nwith torch.no_grad():\n    y = ${a} * x\nz = y + ${b} * x**2\nz.backward()\nprint(x.grad.item())`)}`,
      o: opts(ans, [full, a, 0, b * x * x, a * x + b * x * x, 2 * b]),
      s: `Inside <code>torch.no_grad()</code>, <code>y</code> is not tracked (it acts as the constant ${a * x}). Only the <code>${b} * x**2</code> term contributes to the gradient: \\(\\frac{dz}{dx}=${2 * b}x=${ans}\\).`,
    };
  });

  // W3: Residual block code (2025 Mock Q6 + projection skip)
  add('w3_resblock_code', 3, 'Residual networks', 1, 'code', () => {
    const proj = Math.random() < 0.45;
    const act = pick(['nn.ReLU()', 'nn.GELU()']);
    if (!proj) {
      const ok = code(`class ResBlock(nn.Module):\n    def __init__(self, d):\n        super().__init__()\n        self.net = nn.Sequential(nn.Linear(d, d), ${act})\n    def forward(self, x):\n        return x + self.net(x)`);
      const d1 = code(`class ResBlock(nn.Module):\n    def __init__(self, d):\n        super().__init__()\n        self.net = nn.Sequential(nn.Linear(d, d), ${act}, nn.Identity())\n    def forward(self, x):\n        return self.net(x)`);
      const d2 = code(`class ResBlock(nn.Module):\n    def __init__(self, d):\n        super().__init__()\n        self.net = nn.Sequential(nn.Linear(d, d), ${act})\n    def forward(self, x):\n        return torch.cat([x, self.net(x)], dim=-1)`);
      const d3 = code(`class ResBlock(nn.Module):\n    def __init__(self, d):\n        super().__init__()\n        self.net = nn.Sequential(nn.Linear(d, d), ${act})\n    def forward(self, x):\n        return self.net(torch.cat([x, x], dim=-1))`);
      return {
        q: `Recall that a residual layer computes \\(\\mathbf h_{i+1}=\\mathbf h_i+f_i(\\mathbf h_i)\\). Which PyTorch snippet defines a residual block correctly?`,
        o: [ok, d1, d2, d3],
        s: `A residual connection adds the input to the transformed output: <code>return x + self.net(x)</code>. <code>nn.Identity()</code> inside <code>Sequential</code> does nothing, and <code>torch.cat</code> concatenates instead of adding (changing the feature dimension).`,
      };
    }
    const di = pick([16, 32, 64]), do_ = di * 2;
    const ok = code(`class ResBlock(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.net = nn.Sequential(nn.Linear(${di}, ${do_}), ${act})\n        self.skip = nn.Linear(${di}, ${do_})\n    def forward(self, x):\n        return self.skip(x) + self.net(x)`);
    const d1 = code(`class ResBlock(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.net = nn.Sequential(nn.Linear(${di}, ${do_}), ${act})\n    def forward(self, x):\n        return x + self.net(x)`);
    const d2 = code(`class ResBlock(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.net = nn.Sequential(nn.Linear(${di}, ${do_}), ${act})\n        self.skip = nn.Linear(${do_}, ${di})\n    def forward(self, x):\n        return self.skip(x) + self.net(x)`);
    const d3 = code(`class ResBlock(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.net = nn.Sequential(nn.Linear(${di}, ${do_}), ${act})\n    def forward(self, x):\n        return torch.cat([x, self.net(x)], dim=-1)`);
    return {
      q: `You want a residual block that maps inputs of shape <code>[B, ${di}]</code> to outputs of shape <code>[B, ${do_}]</code>. Which PyTorch snippet works without shape errors and implements a projected skip connection?`,
      o: [ok, d1, d2, d3],
      s: `Because <code>d_in = ${di} != d_out = ${do_}</code>, adding <code>x + self.net(x)</code> raises a shape mismatch. A linear projection <code>nn.Linear(${di}, ${do_})</code> on the skip path aligns the dimensions before addition.`,
    };
  });

  // W4: Multi-layer CNN shape tracer (Labs 4.1 & 4.2)
  add('w4_cnn_shape_trace', 4, 'CNN design', 1, 'code', () => {
    const B = pick([4, 8, 16]), Ci = pick([1, 3]), N = pick([16, 28, 32]);
    const C1 = pick([8, 16]), C2 = pick([16, 32, 64]);
    const k1 = pick([3, 5]), p1 = pick([0, (k1 - 1) / 2]), k2 = 3, p2 = pick([0, 1]);
    const h1 = N + 2 * p1 - k1 + 1, h1p = Math.floor(h1 / 2), h2 = h1p + 2 * p2 - k2 + 1, h2p = Math.floor(h2 / 2);
    const gap = Math.random() < 0.3;
    const ok = gap ? sh(B, C2, 1, 1) : sh(B, C2, h2p, h2p);
    const cands = gap
      ? [sh(B, C2, h2, h2), sh(B, C2), sh(B, C1, 1, 1), sh(B, 1, h2, h2), sh(B, C2, 2, 2)]
      : [sh(B, C2, h2, h2), sh(B, C1, h2p, h2p), sh(B, C2, Math.floor(N / 4), Math.floor(N / 4)), sh(B, C2, h1p, h1p), sh(C2, h2p, h2p), sh(B, C2, h2p + 1, h2p + 1)];
    const body = gap
      ? `model = nn.Sequential(\n    nn.Conv2d(${Ci}, ${C1}, kernel_size=${k1}, padding=${p1}),\n    nn.ReLU(),\n    nn.MaxPool2d(2),\n    nn.Conv2d(${C1}, ${C2}, kernel_size=${k2}, padding=${p2}),\n    nn.ReLU(),\n    nn.AdaptiveAvgPool2d(1),\n)\nx = torch.randn(${B}, ${Ci}, ${N}, ${N})\ny = model(x)`
      : `model = nn.Sequential(\n    nn.Conv2d(${Ci}, ${C1}, kernel_size=${k1}, padding=${p1}),\n    nn.ReLU(),\n    nn.MaxPool2d(2),\n    nn.Conv2d(${C1}, ${C2}, kernel_size=${k2}, padding=${p2}),\n    nn.ReLU(),\n    nn.MaxPool2d(2),\n)\nx = torch.randn(${B}, ${Ci}, ${N}, ${N})\ny = model(x)`;
    return {
      q: `What is the shape of <code>y</code> in the following PyTorch snippet?${code(body)}`,
      o: opts(ok, cands),
      s: gap
        ? `After conv1 → <code>[${B}, ${C1}, ${h1}, ${h1}]</code> → pool → <code>[${B}, ${C1}, ${h1p}, ${h1p}]</code> → conv2 → <code>[${B}, ${C2}, ${h2}, ${h2}]</code>. <code>AdaptiveAvgPool2d(1)</code> averages each channel to a 1×1 spatial map, giving <code>[${B}, ${C2}, 1, 1]</code>.`
        : `Track spatial size: ${N} → conv(k=${k1}, p=${p1}) → ${h1} → pool(2) → ${h1p} → conv(k=${k2}, p=${p2}) → ${h2} → pool(2) → ${h2p}. Channels end at ${C2}, so <code>[${B}, ${C2}, ${h2p}, ${h2p}]</code>.`,
    };
  });

  // W4: Pick valid Conv + BatchNorm + Pool + Flatten + Linear snippet
  add('w4_conv_bn_code', 4, 'CNN design', 2, 'code', () => {
    const Ci = pick([1, 3]), N = pick([16, 28, 32]), C1 = pick([8, 16, 32]), K = pick([5, 10]);
    const np = N / 2, flat = C1 * np * np;
    const ok = code(`nn.Sequential(\n    nn.Conv2d(${Ci}, ${C1}, kernel_size=3, padding=1, bias=False),\n    nn.BatchNorm2d(${C1}),\n    nn.ReLU(),\n    nn.MaxPool2d(2),\n    nn.Flatten(),\n    nn.Linear(${flat}, ${K}),\n)`);
    const d1 = code(`nn.Sequential(\n    nn.Conv2d(${Ci}, ${C1}, kernel_size=3, padding=1, bias=False),\n    nn.BatchNorm2d(${Ci}),\n    nn.ReLU(),\n    nn.MaxPool2d(2),\n    nn.Flatten(),\n    nn.Linear(${flat}, ${K}),\n)`);
    const d2 = code(`nn.Sequential(\n    nn.Conv2d(${Ci}, ${C1}, kernel_size=3, padding=1, bias=False),\n    nn.BatchNorm2d(${C1}),\n    nn.ReLU(),\n    nn.MaxPool2d(2),\n    nn.Flatten(),\n    nn.Linear(${C1 * N * N}, ${K}),\n)`);
    const d3 = code(`nn.Sequential(\n    nn.Conv2d(${Ci}, ${C1}, kernel_size=3, padding=1, bias=False),\n    nn.BatchNorm2d(${C1}),\n    nn.ReLU(),\n    nn.MaxPool2d(2),\n    nn.Linear(${flat}, ${K}),\n)`);
    return {
      q: `You want to classify images of shape <code>[B, ${Ci}, ${N}, ${N}]</code> into ${K} classes using a 3×3 same-padded convolution with ${C1} output channels, 2D batch normalisation, ReLU, 2×2 max pooling, and a linear classifier. Which snippet runs without error?`,
      o: [ok, d1, d2, d3],
      s: `<code>BatchNorm2d</code> takes the number of channels entering it (${C1}, not ${Ci}). After same-padded 3×3 conv (${N}×${N}) and 2×2 pooling (${np}×${np}), <code>nn.Flatten()</code> produces \\(${C1}\\cdot${np}\\cdot${np}=${flat}\\) features for <code>nn.Linear</code>.`,
    };
  });

  // W5: Many-to-one LSTM / GRU classifier (2025 Exam Q10 pattern, unbatched & batched)
  add('w5_lstm_many_to_one', 5, 'PyTorch RNNs', 1, 'code', () => {
    const H = pick([16, 32, 64]), C = pick([2, 3, 4, 5]), unbatched = Math.random() < 0.55;
    if (unbatched) {
      const ok = code(`class MyLSTM(nn.Module):\n    def __init__(self, V):\n        super().__init__()\n        self.lstm = nn.LSTM(input_size=V, hidden_size=${H})\n        self.linear = nn.Linear(${H}, ${C})\n    def forward(self, x):\n        x, (h_n, c_n) = self.lstm(x)\n        return self.linear(x[-1])`);
      const d1 = code(`class MyLSTM(nn.Module):\n    def __init__(self, V):\n        super().__init__()\n        self.lstm = nn.LSTM(input_size=V, hidden_size=${H})\n        self.linear = nn.Linear(${H}, ${C})\n    def forward(self, x):\n        x, (h_n, c_n) = self.lstm(x)\n        return self.linear(x[:-1])`);
      const d2 = code(`class MyLSTM(nn.Module):\n    def __init__(self, V):\n        super().__init__()\n        self.lstm = nn.LSTM(input_size=V, hidden_size=${H})[-1]\n        self.linear = nn.Linear(${H}, ${C})\n    def forward(self, x):\n        x, (h_n, c_n) = self.lstm(x)\n        return self.linear(x)`);
      const d3 = code(`class MyLSTM(nn.Module):\n    def __init__(self, V):\n        super().__init__()\n        self.lstm = nn.LSTM(input_size=V, hidden_size=${H})\n    def forward(self, x):\n        x, (h_n, c_n) = self.lstm(x)\n        return x[-1]`);
      return {
        q: `Consider constructing an LSTM for classifying sequences into ${C} classes (many-to-one). An input sentence is one-hot encoded to shape <code>[T, V]</code> with <b>no batch dimension</b>. The model should output logits of shape <code>[${C}]</code> for <code>nn.CrossEntropyLoss</code>. Which snippet is correct?`,
        o: [ok, d1, d2, d3],
        s: `For unbatched <code>[T, V]</code>, <code>self.lstm(x)</code> returns <code>x</code> of shape <code>[T, ${H}]</code>. Taking <code>x[-1]</code> selects the last time step (<code>[${H}]</code>), and <code>self.linear</code> maps it to <code>[${C}]</code>. <code>x[:-1]</code> returns all steps <i>except</i> the last (<code>[T-1, ${H}]</code>), and a module cannot be sliced with <code>[-1]</code> in <code>__init__</code>.`,
      };
    }
    const ok = code(`class MyGRU(nn.Module):\n    def __init__(self, V):\n        super().__init__()\n        self.gru = nn.GRU(input_size=V, hidden_size=${H}, batch_first=True)\n        self.linear = nn.Linear(${H}, ${C})\n    def forward(self, x):\n        out, h_n = self.gru(x)\n        return self.linear(out[:, -1])`);
    const d1 = code(`class MyGRU(nn.Module):\n    def __init__(self, V):\n        super().__init__()\n        self.gru = nn.GRU(input_size=V, hidden_size=${H}, batch_first=True)\n        self.linear = nn.Linear(${H}, ${C})\n    def forward(self, x):\n        out, h_n = self.gru(x)\n        return self.linear(out[-1])`);
    const d2 = code(`class MyGRU(nn.Module):\n    def __init__(self, V):\n        super().__init__()\n        self.gru = nn.GRU(input_size=V, hidden_size=${H}, batch_first=True)\n        self.linear = nn.Linear(${H}, ${C})\n    def forward(self, x):\n        out, h_n = self.gru(x)\n        return self.linear(out[:, :-1])`);
    const d3 = code(`class MyGRU(nn.Module):\n    def __init__(self, V):\n        super().__init__()\n        self.gru = nn.GRU(input_size=V, hidden_size=${H}, batch_first=True)\n        self.linear = nn.Linear(${H}, ${C})\n    def forward(self, x):\n        out, h_n = self.gru(x)\n        return self.linear(h_n)`);
    return {
      q: `Consider a GRU classifying a batch of sequences of shape <code>[B, T, V]</code> into ${C} classes (many-to-one), returning logits of shape <code>[B, ${C}]</code>. Which snippet is correct?`,
      o: [ok, d1, d2, d3],
      s: `With <code>batch_first=True</code>, <code>out</code> has shape <code>[B, T, ${H}]</code>, so <code>out[:, -1]</code> has shape <code>[B, ${H}]</code> and <code>self.linear</code> outputs <code>[B, ${C}]</code>. <code>out[-1]</code> selects the last batch item (<code>[T, ${H}]</code>), <code>out[:, :-1]</code> drops the last time step, and <code>h_n</code> has shape <code>[1, B, ${H}]</code> (giving <code>[1, B, ${C}]</code>).`,
    };
  });

  // W5: Embedding + RNN/LSTM Language Model pipeline shape (Lab 5.1 & 6.1)
  add('w5_rnn_lm_shape', 5, 'RNN tensor shapes', 2, 'code', () => {
    const B = pick([4, 8, 16]), T = pick([12, 20, 32]), V = pick([500, 1000, 5000]);
    const D = pick([32, 64]), H = pick([48, 128]), bi = Math.random() < 0.4, d = bi ? 2 : 1;
    return {
      q: `Consider the sequence model below:${code(`emb = nn.Embedding(${V}, ${D})\nrnn = nn.LSTM(${D}, ${H}, batch_first=True, bidirectional=${bi ? 'True' : 'False'})\nhead = nn.Linear(${d * H}, ${V})\n\nx = torch.randint(0, ${V}, (${B}, ${T}))\nout, _ = rnn(emb(x))\nlogits = head(out)`)}What is the shape of <code>logits</code>?`,
      o: opts(sh(B, T, V), [sh(B, T, d * H), sh(B, V), sh(T, B, V), sh(B, T, D), sh(B, d * H), sh(B, T, H)]),
      s: `<code>emb(x)</code> maps <code>[${B}, ${T}]</code> → <code>[${B}, ${T}, ${D}]</code>. The LSTM outputs <code>[${B}, ${T}, ${d * H}]</code>. <code>nn.Linear</code> acts on the last dimension only, producing <code>[${B}, ${T}, ${V}]</code> (one distribution over the vocabulary at every position).`,
    };
  });

  // W6: PyTorch batched attention code shape tracer (Lab 6.1)
  add('w6_attn_code_shape', 6, 'Attention shapes', 1, 'code', () => {
    const B = pick([2, 4, 8]), Tq = pick([6, 10, 16]), Tk = pick([6, 12, 24]), d = pick([32, 64]), dv = pick([48, 128]);
    const ask = pick(['scores', 'out', 'out']);
    const ans = ask === 'scores' ? sh(B, Tq, Tk) : sh(B, Tq, dv);
    const cands = ask === 'scores'
      ? [sh(B, Tk, Tq), sh(B, Tq, d), sh(B, d, d), sh(B, Tq, dv), sh(Tq, Tk)]
      : [sh(B, Tk, dv), sh(B, Tq, Tk), sh(B, Tq, d), sh(B, d, dv), sh(Tq, dv)];
    return {
      q: `Consider the following PyTorch attention snippet:${code(`Q = torch.randn(${B}, ${Tq}, ${d})\nK = torch.randn(${B}, ${Tk}, ${d})\nV = torch.randn(${B}, ${Tk}, ${dv})\nscores = Q @ K.transpose(-2, -1) / (${d} ** 0.5)\nw = torch.softmax(scores, dim=-1)\nout = w @ V`)}What is the shape of <code>${ask}</code>?`,
      o: opts(ans, cands),
      s: `<code>K.transpose(-2, -1)</code> has shape <code>[${B}, ${d}, ${Tk}]</code>, so <code>scores = Q @ Kᵀ</code> has shape <code>[${B}, ${Tq}, ${Tk}]</code>. Softmax preserves the shape, and <code>w @ V</code> multiplies <code>[${B}, ${Tq}, ${Tk}] @ [${B}, ${Tk}, ${dv}]</code> → <code>[${B}, ${Tq}, ${dv}]</code>.`,
    };
  });

  // W7: VAE encoder chunk + reparameterisation shape (Lab 7.2)
  add('w7_vae_shapes', 7, 'VAE: reparameterisation', 1, 'code', () => {
    const B = pick([8, 16, 32]), D = pick([64, 128, 784]), L = pick([2, 8, 16, 20]);
    const askEnc = Math.random() < 0.5;
    if (askEnc) {
      return {
        q: `A VAE encodes inputs of shape <code>[${B}, ${D}]</code> into a diagonal Gaussian posterior over a <b>${L}-dimensional</b> latent space:${code(`h = encoder(x)                   # shape [${B}, ???]\nmu, log_sigma = h.chunk(2, dim=-1)\nz = mu + torch.exp(log_sigma) * torch.randn_like(mu)`)}What must replace <code>???</code> so that <code>z</code> has shape <code>[${B}, ${L}]</code>?`,
        o: opts(2 * L, [L, L * L, D, 2 * D, L + 2, 4 * L]),
        s: `The encoder predicts both a mean \\(\\boldsymbol\\mu\\in\\mathbb R^{${L}}\\) and a log standard deviation \\(\\log\\boldsymbol\\sigma\\in\\mathbb R^{${L}}\\) per example, so <code>h</code> must have width \\(2\\cdot${L}=${2 * L}\\); <code>chunk(2, dim=-1)</code> splits it into two tensors of shape <code>[${B}, ${L}]</code>.`,
      };
    }
    return {
      q: `Consider this VAE forward pass:${code(`encoder = nn.Sequential(nn.Linear(${D}, 128), nn.ReLU(), nn.Linear(128, ${2 * L}))\ndecoder = nn.Sequential(nn.Linear(${L}, 128), nn.ReLU(), nn.Linear(128, ${D}))\n\nx = torch.randn(${B}, ${D})\nmu, logvar = encoder(x).chunk(2, dim=-1)\nz = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)\nx_hat = decoder(z)`)}What are the shapes of <code>z</code> and <code>x_hat</code>?`,
      o: opts(`<code>z: [${B}, ${L}], x_hat: [${B}, ${D}]</code>`, [
        `<code>z: [${B}, ${2 * L}], x_hat: [${B}, ${D}]</code>`,
        `<code>z: [${B}, ${L}], x_hat: [${B}, ${2 * L}]</code>`,
        `<code>z: [${B}, 128], x_hat: [${B}, ${D}]</code>`,
        `<code>z: [${L}], x_hat: [${D}]</code>`,
      ]),
      s: `<code>encoder(x)</code> has shape <code>[${B}, ${2 * L}]</code>, which <code>chunk(2, dim=-1)</code> splits into <code>mu</code> and <code>logvar</code> of shape <code>[${B}, ${L}]</code>. Thus <code>z</code> is <code>[${B}, ${L}]</code> and <code>decoder(z)</code> reconstructs shape <code>[${B}, ${D}]</code>.`,
    };
  });

  // W2: Parametric Gaussian NLL in PyTorch (2025 Exam Q9 pattern)
  add('w2_gauss_nll_code', 2, 'Loss functions', 1, 'code', () => {
    const Din = pick([3, 4, 5, 6, 8, 10]), H = pick([8, 16, 32, 64]);
    const useSoftplus = Math.random() < 0.45;
    if (!useSoftplus) {
      const ok = code(`model = nn.Sequential(nn.Linear(${Din}, ${H}), nn.ReLU(), nn.Linear(${H}, 2))\ndef loss(y, target):\n    return (y[:, 1] + 0.5 * ((target - y[:, 0]) / torch.exp(y[:, 1]))**2).mean()`);
      const d1 = code(`model = nn.Sequential(nn.Linear(${Din}, ${H}), nn.ReLU(), nn.Linear(${H}, 2), nn.Softplus())\ndef loss(y, target):\n    return (torch.log(y[:, 1]) + 0.5 * ((target - y[:, 0]) / y[:, 1])**2).mean()`);
      const d2 = code(`model = nn.Sequential(nn.Linear(${Din}, ${H}), nn.ReLU(), nn.Linear(${H}, 2))\ndef loss(y, target):\n    return (torch.log(y[:, 1]) + 0.5 * ((target - y[:, 0]) / y[:, 1])**2).mean()`);
      const d3 = code(`model = nn.Sequential(nn.Linear(${Din}, ${H}), nn.ReLU(), nn.Linear(${H}, 1))\ndef loss(y, target):\n    return ((y - target)**2).mean()`);
      return {
        q: `A network with one hidden layer of size ${H} takes inputs of shape <code>[B, ${Din}]</code> and predicts the mean \\(\\mu\\) and standard deviation \\(\\sigma>0\\) of a Gaussian over scalar targets <code>target</code> of shape <code>[B]</code>. Recall \\(-\\log p(t\\mid\\mu,\\sigma)=\\log\\sigma+\\frac12\\big(\\frac{t-\\mu}{\\sigma}\\big)^2+\\text{const}\\). Which snippet implements this correctly?`,
        o: [ok, d1, d2, d3],
        s: `Interpreting <code>y[:, 0]</code> as \\(\\mu\\) and <code>y[:, 1]</code> as \\(\\log\\sigma\\) leaves \\(\\mu\\) unconstrained while guaranteeing \\(\\sigma=\\exp(y_{:,1})>0\\), so \\(\\log\\sigma\\) is simply <code>y[:, 1]</code>. Putting <code>nn.Softplus()</code> on the whole output layer wrongly forces \\(\\mu>0\\); raw <code>y[:, 1]</code> can be non-positive (<code>log</code> → NaN); a 1-output MSE ignores uncertainty.`,
      };
    }
    const ok = code(`model = nn.Sequential(nn.Linear(${Din}, ${H}), nn.ReLU(), nn.Linear(${H}, 2))\ndef loss(y, target):\n    mu, sigma = y[:, 0], F.softplus(y[:, 1])\n    return (torch.log(sigma) + 0.5 * ((target - mu) / sigma)**2).mean()`);
    const d1 = code(`model = nn.Sequential(nn.Linear(${Din}, ${H}), nn.ReLU(), nn.Linear(${H}, 2), nn.Softplus())\ndef loss(y, target):\n    mu, sigma = y[:, 0], y[:, 1]\n    return (torch.log(sigma) + 0.5 * ((target - mu) / sigma)**2).mean()`);
    const d2 = code(`model = nn.Sequential(nn.Linear(${Din}, ${H}), nn.ReLU(), nn.Linear(${H}, 2))\ndef loss(y, target):\n    mu, sigma = y[:, 0], y[:, 1]\n    return (torch.log(sigma) + 0.5 * ((target - mu) / sigma)**2).mean()`);
    const d3 = code(`model = nn.Sequential(nn.Linear(${Din}, ${H}), nn.ReLU(), nn.Linear(${H}, 2))\ndef loss(y, target):\n    mu, sigma = y[:, 0], F.softplus(y[:, 1])\n    return (sigma + 0.5 * ((target - mu) / sigma)**2).mean()`);
    return {
      q: `A network with one hidden layer of size ${H} takes inputs of shape <code>[B, ${Din}]</code> and predicts the mean \\(\\mu\\) and standard deviation \\(\\sigma>0\\) of a Gaussian over scalar targets <code>target</code> of shape <code>[B]</code>. Recall \\(-\\log p(t\\mid\\mu,\\sigma)=\\log\\sigma+\\frac12\\big(\\frac{t-\\mu}{\\sigma}\\big)^2+\\text{const}\\), and assume <code>F</code> is <code>torch.nn.functional</code>. Which snippet implements this correctly?`,
      o: [ok, d1, d2, d3],
      s: `Applying <code>F.softplus</code> only to <code>y[:, 1]</code> ensures \\(\\sigma>0\\) while leaving \\(\\mu=\\)<code>y[:, 0]</code> unconstrained, and the first term is <code>torch.log(sigma)</code>. Putting <code>nn.Softplus()</code> on the whole layer constrains \\(\\mu>0\\); raw <code>y[:, 1]</code> can be negative; dropping <code>torch.log</code> replaces \\(\\log\\sigma\\) with \\(\\sigma\\).`,
    };
  });

  // W3: Residual block parameter count & scalar residual backprop
  add('w3_res_params_grad', 3, 'Residual networks', 1, 'calc', () => {
    if (Math.random() < 0.5) {
      const proj = Math.random() < 0.5;
      if (!proj) {
        const D = pick([8, 16, 32, 64]), H = pick([16, 32, 64]);
        const ans = (D * H + H) + (H * D + D);
        return {
          q: `A residual block computes \\(\\mathbf h'=\\mathbf x+f(\\mathbf x)\\) for \\(\\mathbf x\\in\\mathbb R^{${D}}\\), where \\(f\\) is a two-layer MLP \\(${D}\\to${H}\\to${D}\\) with ReLU and biases on every linear layer. How many learnable parameters does this residual block have?`,
          o: opts(ans, [ans + D * D + D, 2 * D * H, D * H + H, ans + D * D, 2 * D * H + D, ans - H]),
          s: `The identity skip connection \\(+\\mathbf x\\) has <b>zero</b> parameters. Layer 1 (\\(${D}\\to${H}\\)): \\(${D}\\cdot${H}+${H}=${D * H + H}\\). Layer 2 (\\(${H}\\to${D}\\)): \\(${H}\\cdot${D}+${D}=${H * D + D}\\). Total: \\(${ans}\\).`,
        };
      }
      const Di = pick([8, 16, 32]), Do = Di * 2;
      const main = Di * Do + Do, ans = 2 * main;
      return {
        q: `A residual block maps \\(\\mathbf x\\in\\mathbb R^{${Di}}\\) to \\(\\mathbb R^{${Do}}\\) via \\(\\mathbf h'=W_s\\mathbf x+\\mathbf b_s+\\mathrm{ReLU}(W_1\\mathbf x+\\mathbf b_1)\\), using a linear projection on the skip connection to match dimensions. Every linear map has weights and biases. How many learnable parameters does the block have in total?`,
        o: opts(ans, [main, 2 * Di * Do, 2 * Di * Do + Do, main + Do * Do, main + Di * Di + Di, ans + Di]),
        s: `Main branch (\\(${Di}\\to${Do}\\)): \\(${Di}\\cdot${Do}+${Do}=${main}\\). Skip projection (\\(${Di}\\to${Do}\\)): another \\(${main}\\). Total: \\(2\\times${main}=${ans}\\).`,
      };
    }
    let x, w, v;
    do {
      x = pick([-2, -1, 1, 2]); w = pick([-3, -2, -1, 1, 2, 3]); v = pick([-3, -2, -1, 1, 2, 3]);
    } while ((w * x < 0 && Math.random() < 0.5) || v * w === 0);
    const active = w * x > 0 ? 1 : 0, ans = 1 + active * v * w;
    return {
      q: `Consider the scalar residual layer ${dm(R`h = x + v\,\mathrm{ReLU}(wx) .`)} Assume \\(x=${x}\\), \\(w=${w}\\) and \\(v=${v}\\). What is the derivative \\(\\frac{\\partial h}{\\partial x}\\)?`,
      o: opts(ans, [active * v * w, 1 + v * w, 0, v * w, 1 + v * x, 1 - v * w, active ? 1 : -1]),
      s: `By the sum and chain rules, \\(\\frac{\\partial h}{\\partial x}=1+v\\,w\\,\\mathbb I[wx>0]\\). Here \\(wx=${w * x}${active ? '>0' : '<0'}\\), so \\(\\mathbb I[wx>0]=${active}\\) and \\(\\frac{\\partial h}{\\partial x}=1+${par(active * v * w)}=${ans}\\).${active ? '' : ' Even when the ReLU branch is inactive, the skip connection preserves a gradient of 1!'}`,
    };
  });

  // W4: 2-input-channel 2D convolution + bias by hand (extends 2025 Exam Q5)
  add('w4_conv_multichannel', 4, 'Convolution by hand', 2, 'calc', () => {
    let X1, X2, K1, K2, b, O1, O2, O;
    do {
      X1 = randMat(3, 3, () => ri(0, 2));
      X2 = randMat(3, 3, () => ri(0, 2));
      K1 = randMat(2, 2, () => pick([-1, 0, 1]));
      K2 = randMat(2, 2, () => pick([-1, 0, 1]));
      b = pick([-2, -1, 1, 2]);
      O1 = conv2d(X1, K1, 1, 0);
      O2 = conv2d(X2, K2, 1, 0);
      O = O1.map((r, i) => r.map((v, j) => v + O2[i][j] + b));
    } while (K1.flat().every((v) => v === 0) || K2.flat().every((v) => v === 0));
    const addM = (A, B, c = 0) => A.map((r, i) => r.map((v, j) => v + B[i][j] + c));
    const subM = (A, B, c = 0) => A.map((r, i) => r.map((v, j) => v - B[i][j] + c));
    const O_nb = addM(O1, O2, 0);
    const O_c1 = O1.map((r) => r.map((v) => v + b));
    const O_fl = addM(conv2d(X1, flip(K1), 1, 0), conv2d(X2, flip(K2), 1, 0), b);
    const O_sub = subM(O1, O2, b);
    return {
      q: `A 2D convolutional layer has 2 input channels, 1 output channel, stride 1, padding 0, and scalar bias \\(b=${b}\\). Compute the \\(2\\times 2\\) output for input channels ${dm(R`X^{(1)}=${mat(X1)},\qquad X^{(2)}=${mat(X2)}`)} and corresponding \\(2\\times 2\\) kernels ${dm(R`K^{(1)}=${mat(K1)},\qquad K^{(2)}=${mat(K2)}.`)}`,
      o: mo(opts(mat(O), [O_nb, O_c1, O_fl, O_sub].map(mat), perturb(O))),
      s: `Convolve each channel separately (cross-correlation, no kernel flip): \\(X^{(1)}*K^{(1)}=${mat(O1)}\\) and \\(X^{(2)}*K^{(2)}=${mat(O2)}\\). Sum across channels and add the bias \\(b=${b}\\) to every entry: \\(${mat(O)}\\).`,
    };
  });

  // W5: Multi-layer LSTM/GRU/RNN parameter count & output tensor element count
  add('w5_rnn_steps', 5, 'RNN parameters', 1, 'calc', () => {
    if (Math.random() < 0.55) {
      const [name, gn] = pick([['LSTM', 4], ['GRU', 3], ['RNN', 1]]);
      let I, H;
      do { I = pick([4, 8, 10, 16, 20]); H = pick([4, 8, 10, 16, 20]); } while (I === H);
      const l1 = gn * (H * I + H * H + 2 * H);
      const l2 = gn * (H * H + H * H + 2 * H);
      const ans = l1 + l2;
      const cands = [2 * l1, l1, ans - 2 * gn * H, gn * (H * I + 2 * H * H + 2 * H), 2 * l2, ans + gn * H * I];
      return {
        q: `How many learnable parameters does the <b>2-layer</b> unidirectional layer ${ic(`nn.${name}(input_size=${I}, hidden_size=${H}, num_layers=2)`)} have? Recall that PyTorch keeps two bias vectors per gate/transformation.`,
        o: opts(ans, cands),
        s: `Layer 1 takes input size \\(I=${I}\\): \\(${gn}(${H}\\cdot${I}+${H}^2+2\\cdot${H})=${l1}\\). Layer 2 takes layer 1's hidden state of size \\(H=${H}\\) (not \\(I\\)!): \\(${gn}(${H}^2+${H}^2+2\\cdot${H})=${l2}\\). Total: \\(${l1}+${l2}=${ans}\\).`,
      };
    }
    const B = pick([2, 4, 8]), T = pick([5, 10, 12]), I = pick([8, 16]), H = pick([16, 32]), L = pick([2, 3]);
    const bi = Math.random() < 0.5, D = bi ? 2 : 1;
    const askZ = Math.random() < 0.5;
    const ans = askZ ? B * T * D * H : L * D * B * H;
    const cands = askZ
      ? [B * T * H, L * B * T * D * H, B * T * I, L * D * B * H, B * D * H, T * D * H]
      : [B * H, L * B * H, B * T * D * H, D * B * H, L * D * H, L * B * I];
    return {
      q: `Consider ${ic(`nn.LSTM(input_size=${I}, hidden_size=${H}, num_layers=${L}, bidirectional=${bi ? 'True' : 'False'}, batch_first=True)`)} applied to an input tensor of shape <code>[${B}, ${T}, ${I}]</code>, returning <code>z, (h_n, c_n)</code>. How many scalar numbers (elements) are in <code>${askZ ? 'z' : 'h_n'}</code>?`,
      o: opts(ans, cands),
      s: askZ
        ? `<code>z</code> has shape <code>[B, T, D·H] = [${B}, ${T}, ${D * H}]</code> (with \\(D=${D}\\)), so it contains \\(${B}\\cdot${T}\\cdot${D * H}=${ans}\\) elements (only the top layer's outputs are in <code>z</code>).`
        : `<code>h_n</code> always has shape <code>[L·D, B, H] = [${L * D}, ${B}, ${H}]</code> (independent of <code>T</code> and <code>batch_first</code>), so it contains \\(${L * D}\\cdot${B}\\cdot${H}=${ans}\\) elements.`,
    };
  });

  // W6: Scaled (sqrt(d_k)=2) and/or causal-masked dot-product attention by hand
  add('w6_attn_masked_compute', 6, 'Attention by hand', 2, 'calc', () => {
    if (Math.random() < 0.5) {
      // Causal-masked scaled dot-product attention (d_k = 4 => sqrt(d_k) = 2)
      let v1, v2;
      do {
        v1 = [pick([-4, -2, 0, 2, 4, 6]), pick([-4, -2, 0, 2, 4, 6])];
        v2 = [pick([-4, -2, 0, 2, 4, 6]), pick([-4, -2, 0, 2, 4, 6])];
      } while (v1[0] === v2[0] && v1[1] === v2[1]);
      const avg = [(v1[0] + v2[0]) / 2, (v1[1] + v2[1]) / 2];
      const Q = [[0, 0, 1, 0], [1, 1, 0, 0]];
      const K = [[1, 1, 0, 0], [1, 1, 2, 0]];
      const V = [v1, v2];
      const ans = [v1, avg];
      const dUnmasked = [avg, avg];
      const dTriu = [avg, v2];
      const dId = [v1, v2];
      const dSwap = [v2, avg];
      return {
        q: `Compute the <b>causally masked</b> scaled dot-product attention output ${dm(R`A=\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V,\qquad M=\begin{bmatrix}0&-\infty\\0&0\end{bmatrix},`)} with \\(d_k=4\\) for ${dm(R`Q=${mat(Q)},\quad K=${mat(K)},\quad V=${mat(V)}.`)}`,
        o: mo(opts(mat(ans), [dUnmasked, dTriu, dId, dSwap].map(mat), perturb(ans))),
        s: `Compute \\(QK^\\top/\\sqrt{4}=\\frac12\\begin{bmatrix}0&2\\\\2&2\\end{bmatrix}=\\begin{bmatrix}0&1\\\\1&1\\end{bmatrix}\\). Adding the causal mask \\(M\\) sets entry \\((1,2)\\) to \\(-\\infty\\). Row-wise softmax gives \\(W=\\begin{bmatrix}1&0\\\\1/2&1/2\\end{bmatrix}\\): row 1 can only attend to \\(\\mathbf v_1\\), and row 2 averages \\(\\mathbf v_1,\\mathbf v_2\\), yielding \\(${mat(ans)}\\).`,
      };
    }
    // Scaled dot-product attention (d_k = 4 => sqrt(d_k) = 2) with 2*ln(3)
    let v1, v2;
    do {
      v1 = [pick([-4, 0, 4, 8]), pick([-4, 0, 4, 8])];
      v2 = [pick([-4, 0, 4, 8]), pick([-4, 0, 4, 8])];
    } while (v1[0] === v2[0] && v1[1] === v2[1]);
    const w31 = [0.75 * v1[0] + 0.25 * v2[0], 0.75 * v1[1] + 0.25 * v2[1]];
    const w13 = [0.25 * v1[0] + 0.75 * v2[0], 0.25 * v1[1] + 0.75 * v2[1]];
    const avg = [0.5 * (v1[0] + v2[0]), 0.5 * (v1[1] + v2[1])];
    const unscaled = [0.9 * v1[0] + 0.1 * v2[0], 0.9 * v1[1] + 0.1 * v2[1]];
    const flipRows = Math.random() < 0.5;
    const Qm = flipRows
      ? [['0', '0', '0', '0'], ['2\\ln 3', '0', '0', '0']]
      : [['2\\ln 3', '0', '0', '0'], ['0', '0', '0', '0']];
    const K = [[1, 0, 0, 0], [0, 1, 0, 0]];
    const V = [v1, v2];
    const ans = flipRows ? [avg, w31] : [w31, avg];
    const dUnsc = flipRows ? [avg, unscaled] : [unscaled, avg];
    const dSwapW = flipRows ? [avg, w13] : [w13, avg];
    const dUnif = [avg, avg];
    const dFlip = flipRows ? [w31, avg] : [avg, w31];
    return {
      q: `Compute the <b>scaled</b> dot-product attention output ${dm(R`A=\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V`)} with \\(d_k=4\\) for ${dm(R`Q=${mat(Qm)},\quad K=${mat(K)},\quad V=${mat(V)}.`)}`,
      o: mo(opts(mat(ans), [dUnsc, dSwapW, dUnif, dFlip].map(mat), perturb(ans))),
      s: `Divide \\(QK^\\top\\) by \\(\\sqrt{d_k}=\\sqrt{4}=2\\): the \\(2\\ln 3\\) entry becomes \\(\\ln 3\\), so its row has logits \\([\\ln 3, 0]\\) and softmax weights \\([\\frac{3}{3+1},\\frac{1}{3+1}]=[\\frac34,\\frac14]\\). The zero row has uniform weights \\([\\frac12,\\frac12]\\). Multiplying by \\(V\\) gives \\(${mat(ans)}\\). (Forgetting \\(\\sqrt{4}=2\\) would give weights \\([\\frac{9}{10},\\frac{1}{10}]\\).)`,
    };
  });

  // W8: PyTorch GCN forward & readout code / shape tracer
  add('w8_gcn_code', 8, 'GNN theory', 1, 'code', () => {
    const N = pick([12, 20, 30, 50]);
    const [D, H, C] = shuffle([4, 8, 16, 32, 64]).slice(0, 3);
    if (Math.random() < 0.55) {
      const readout = Math.random() < 0.5;
      const op = pick(['mean', 'sum']);
      const body = readout
        ? `A = torch.randint(0, 2, (${N}, ${N})).float()\nH0 = torch.randn(${N}, ${D})\nW1 = torch.randn(${D}, ${H})\nW2 = torch.randn(${H}, ${C})\nA_hat = A + torch.eye(${N})\nH1 = F.relu(A_hat @ H0 @ W1)\nout = A_hat @ H1 @ W2\ng = out.${op}(dim=0)`
        : `A = torch.randint(0, 2, (${N}, ${N})).float()\nH0 = torch.randn(${N}, ${D})\nW1 = torch.randn(${D}, ${H})\nW2 = torch.randn(${H}, ${C})\nA_hat = A + torch.eye(${N})\nH1 = F.relu(A_hat @ H0 @ W1)\nout = A_hat @ H1 @ W2`;
      const ans = readout ? sh(C) : sh(N, C);
      const cands = readout
        ? [sh(N), sh(N, C), sh(H), sh(D), sh(C, N)]
        : [sh(N, H), sh(N, D), sh(C, N), sh(D, C), sh(N, N)];
      return {
        q: `Consider this 2-layer PyTorch GCN snippet on a graph with ${N} nodes:${code(body)}What is the shape of <code>${readout ? 'g' : 'out'}</code>?`,
        o: opts(ans, cands),
        s: `<code>A_hat</code> is <code>[${N}, ${N}]</code>, so <code>A_hat @ H0 @ W1</code> maps <code>[${N}, ${D}] @ [${D}, ${H}]</code> → <code>[${N}, ${H}]</code>, and <code>out = A_hat @ H1 @ W2</code> has shape <code>[${N}, ${C}]</code>.${readout ? ` Taking <code>.${op}(dim=0)</code> pools across the ${N} nodes, producing a single graph-level vector of shape <code>[${C}]</code>.` : ''}`,
      };
    }
    const ok = code(`A_hat = A + torch.eye(${N})\nH_next = F.relu(A_hat @ H @ W)\ng = H_next.mean(dim=0)`);
    const d1 = code(`A_hat = A + torch.eye(${N})\nH_next = F.relu(A_hat @ H @ W)\ng = H_next.mean(dim=1)`);
    const d2 = code(`A_hat = A + torch.eye(${D})\nH_next = F.relu(A_hat @ H @ W)\ng = H_next.mean(dim=0)`);
    const d3 = code(`A_hat = A + torch.eye(${N})\nH_next = F.relu(A_hat @ W @ H)\ng = H_next.mean(dim=0)`);
    return {
      q: `A graph has <code>N=${N}</code> nodes with adjacency matrix <code>A</code> (<code>[${N}, ${N}]</code>), node features <code>H</code> (<code>[${N}, ${D}]</code>), and layer weight <code>W</code> (<code>[${D}, ${H}]</code>). Which PyTorch snippet computes one GCN layer with self-loops and ReLU, followed by a permutation-invariant graph-level mean readout of shape <code>[${H}]</code>?`,
      o: [ok, d1, d2, d3],
      s: `Self-loops require <code>torch.eye(${N})</code> (matching <code>A</code>'s <code>[${N}, ${N}]</code> shape, not <code>${D}</code>). The matrix product <code>A_hat @ H @ W</code> has shape <code>[${N}, ${H}]</code> (multiplying <code>W @ H</code> fails dimensionally), and <code>.mean(dim=0)</code> averages across nodes to yield <code>[${H}]</code> (<code>dim=1</code> would average across features, giving <code>[${N}]</code>).`,
    };
  });

  // W1: Missing middle layer in nn.Sequential
  add('w1_seq_missing_layer', 1, 'PyTorch networks', 1, 'code', () => {
    let d_in, h1, h2, d_out;
    do {
      d_in = pick([10, 16, 20, 28]);
      h1 = pick([48, 64, 96, 128]);
      h2 = pick([12, 24, 32, 40]);
      d_out = pick([3, 4, 5, 8]);
    } while (new Set([d_in, h1, h2, d_out]).size < 4);
    const act = pick(['ReLU', 'Tanh']);
    return {
      q: `Consider the following PyTorch model applied to an input tensor of shape <code>[B, ${d_in}]</code>, returning logits of shape <code>[B, ${d_out}]</code>:${code(`model = nn.Sequential(\n    nn.Linear(${d_in}, ${h1}),\n    nn.${act}(),\n    layer,\n    nn.${act}(),\n    nn.Linear(${h2}, ${d_out})\n)`)}Which of the following can be used as <code>layer</code>?`,
      o: [
        ic('nn.Linear(' + h1 + ', ' + h2 + ')'),
        ic('nn.Linear(' + d_in + ', ' + h2 + ')'),
        ic('nn.Linear(' + h2 + ', ' + h1 + ')'),
        ic('nn.Linear(' + h1 + ', ' + d_out + ')'),
      ],
      s: `The first layer outputs shape <code>[B, ${h1}]</code> (preserved by <code>nn.${act}()</code>), and the final layer expects input shape <code>[B, ${h2}]</code>. Since <code>nn.Linear(in_features, out_features)</code> takes the input dimension first and output dimension second, <code>layer</code> must be <code>nn.Linear(${h1}, ${h2})</code>. Using <code>(${d_in}, ${h2})</code> mismatches the first layer's output (${h1}); <code>(${h2}, ${h1})</code> swaps input and output sizes; and <code>(${h1}, ${d_out})</code> mismatches the final layer's input (${h2}).`,
    };
  });

  // W3: Dropout weight-scaling inference rule (Prince Section 9.3.3)
  add('w3_dropout_weight_scaling', 3, 'Dropout', 1, 'calc', () => {
    const [a, b] = pick([[1, 4], [1, 3], [1, 5], [2, 5], [3, 5], [3, 4]]);
    return {
      q: `A fully connected neural network is trained with dropout: at each training step, the output of each hidden unit is set to zero with probability \\(\\rho = ${frac(a, b)}\\), and the remaining outputs are <b>not</b> rescaled during training. At test time, all hidden units are used. By which factor should the outgoing weights of the hidden units be multiplied at test time so that the expected input to the next layer is the same as during training?`,
      o: mo([frac(b - a, b), frac(a, b), '1', frac(b, b - a)]),
      s: `During training, each hidden unit is kept with probability \\(1 - \\rho = 1 - ${frac(a, b)} = ${frac(b - a, b)}\\), so its expected output is \\(1 - \\rho\\) times its unmasked activation. By the weight-scaling inference rule (Prince, 2023, Section 9.3.3), multiplying the outgoing weights by \\(1 - \\rho = ${frac(b - a, b)}\\) at test time matches the training-time expectation. (Note: PyTorch's <code>nn.Dropout</code> instead uses inverted dropout, scaling remaining outputs by \\(\\frac{1}{1-\\rho} = ${frac(b, b - a)}\\) during training and multiplying by \\(1\\) at test time.)`,
    };
  });

  // W4: Transfer learning — freezing pre-trained backbone before replacing head
  add('w4_transfer_freeze', 4, 'Transfer learning', 1, 'code', () => {
    const feat = pick([256, 512, 1024, 2048]);
    const nNew = pick([5, 10, 12, 20, 50]);
    const head = pick(['fc', 'classifier']);
    const o0 = code(`for param in model.parameters():\n    param.requires_grad = False\nmodel.${head} = nn.Linear(${feat}, ${nNew})`);
    const o1 = code(`model.${head} = nn.Linear(${feat}, ${nNew})\nfor param in model.parameters():\n    param.requires_grad = False`);
    const o2 = code(`model.${head} = nn.Linear(${feat}, ${nNew})`);
    const o3 = code(`for param in model.${head}.parameters():\n    param.requires_grad = False\nmodel.${head} = nn.Linear(${feat}, ${nNew})`);
    return {
      q: `You load a convolutional network <code>model</code> pre-trained on ImageNet (1000 classes) whose last layer is <code>model.${head} = nn.Linear(${feat}, 1000)</code>. You want to train <b>only</b> a new last layer for ${nNew} classes while keeping all other parameters fixed (setting <code>param.requires_grad = False</code> excludes a parameter from training, and parameters of a newly created layer have <code>requires_grad = True</code>). Which PyTorch snippet achieves this?`,
      o: [o0, o1, o2, o3],
      s: `Freezing all <code>model.parameters()</code> first sets <code>requires_grad = False</code> on every pre-trained parameter, and then assigning <code>model.${head} = nn.Linear(${feat}, ${nNew})</code> creates new head parameters with <code>requires_grad = True</code>. Replacing <code>model.${head}</code> before the loop freezes the new layer as well (no parameters train); replacing it without freezing leaves all backbone parameters trainable; and freezing only <code>model.${head}.parameters()</code> before replacement freezes the discarded head while leaving the backbone trainable.`,
    };
  });

  // W8: Undirected graph drawing to adjacency matrix
  add('w8_graph_to_adj', 8, 'Adjacency matrix', 1, 'calc', () => {
    const { edges, A } = randGraph(4, pick([0, 1, 2]));
    const AplusI = A.map((r, i) => r.map((v, j) => (i === j ? 1 : v)));
    const Aupper = A.map((r, i) => r.map((v, j) => (i < j ? v : 0)));
    const nonEdges = [];
    for (let i = 0; i < 4; i++) for (let j = i + 1; j < 4; j++) if (!A[i][j]) nonEdges.push([i, j]);
    const [u1, v1] = pick(edges);
    const [u2, v2] = pick(nonEdges);
    const Awrong = A.map((r) => r.slice());
    Awrong[u1][v1] = Awrong[v1][u1] = 0;
    Awrong[u2][v2] = Awrong[v2][u2] = 1;
    const edgeStr = edges
      .map(([a, b]) => [Math.min(a, b) + 1, Math.max(a, b) + 1])
      .sort((x, y) => x[0] - y[0] || x[1] - y[1])
      .map(([a, b]) => `(${a},${b})`)
      .join(', ');
    return {
      q: `Consider the undirected graph shown below (no self-loops).${graphSVG(4, edges)}What is its adjacency matrix \\(A\\), where \\(A_{uv} = 1\\) if nodes \\(u\\) and \\(v\\) are connected and \\(0\\) otherwise?`,
      o: mo([mat(A), mat(AplusI), mat(Aupper), mat(Awrong)]),
      s: `The undirected edges (1-indexed) are ${edgeStr}. Because the graph is undirected with no self-loops, \\(A\\) is symmetric (\\(A_{uv} = A_{vu}\\)) with zeros on the diagonal, giving ${m(mat(A))}. Putting 1s on the diagonal gives \\(A + I\\) (self-loops); keeping only the upper triangle omits the symmetric entries \\(A_{vu}\\); and swapping edge \\((${Math.min(u1, v1) + 1},${Math.max(u1, v1) + 1})\\) with non-edge \\((${Math.min(u2, v2) + 1},${Math.max(u2, v2) + 1})\\) mismatches the graph.`,
    };
  });

  // W8: GNN layer with separate self and neighbour weights by hand (Mock Q10 pattern)
  add('w8_gnn_separate_weights', 8, 'GCN by hand', 1, 'calc', () => {
    const buildAdj = (es) => {
      const M = randMat(3, 3, () => 0);
      for (const [a, b] of es) { M[a][b] = 1; M[b][a] = 1; }
      return M;
    };
    const evalLayer = (Amat, Xvec, ws, wn, bias) => {
      const XA = [0, 1, 2].map((j) => sum([0, 1, 2].map((i) => Xvec[i] * Amat[i][j])));
      const pre = Xvec.map((v, j) => ws * v + wn * XA[j] + bias);
      const ans = pre.map(relu);
      const dNoRelu = pre;
      const dNoBias = Xvec.map((v, j) => relu(ws * v + wn * XA[j]));
      const dSwap = Xvec.map((v, j) => relu(wn * v + ws * XA[j] + bias));
      return { XA, pre, ans, dNoRelu, dNoBias, dSwap };
    };
    let edges = pick([[[0, 1], [0, 2], [1, 2]], [[0, 1], [0, 2], [1, 2]], [[0, 1], [1, 2]], [[0, 1], [0, 2]], [[0, 2], [1, 2]]]);
    let A = buildAdj(edges);
    let X, wSelf, wNeigh, b, res, ok = false;
    for (let t = 0; t < 100; t++) {
      X = [ri(-2, 3), ri(-2, 3), ri(-2, 3)];
      wSelf = pick([-2, -1, 1, 2]);
      wNeigh = pick([-2, -1, 1, 2].filter((v) => v !== wSelf));
      b = pick([-2, -1, 1, 2]);
      res = evalLayer(A, X, wSelf, wNeigh, b);
      const strs = [res.ans, res.dNoRelu, res.dNoBias, res.dSwap].map((v) => mat([v]));
      if (res.pre.some((v) => v < 0) && res.pre.some((v) => v > 0) && new Set(strs).size === 4) {
        ok = true;
        break;
      }
    }
    if (!ok) {
      edges = [[0, 1], [0, 2], [1, 2]];
      A = buildAdj(edges);
      X = [2, -1, 1]; wSelf = 1; wNeigh = -1; b = 1;
      res = evalLayer(A, X, wSelf, wNeigh, b);
    }
    const { XA, pre, ans, dNoRelu, dNoBias, dSwap } = res;
    return {
      q: `Consider the 3-node undirected graph shown below with adjacency matrix \\(A\\) (no self-loops) and scalar node features stored as columns of \\(X = ${mat([X])}\\).${graphSVG(3, edges)}A graph neural network layer computes ${dm(R`H = \mathrm{ReLU}\!\left(W_{\mathrm{self}} X + W_{\mathrm{neigh}} X A + b\mathbf{1}^\top\right)`)} with \\(W_{\\mathrm{self}} = ${wSelf}\\), \\(W_{\\mathrm{neigh}} = ${wNeigh}\\), \\(b = ${b}\\), and \\(\\mathbf{1}^\\top = \\begin{bmatrix}1 & 1 & 1\\end{bmatrix}\\). What is the output \\(H\\)?`,
      o: mo([mat([ans]), mat([dNoRelu]), mat([dNoBias]), mat([dSwap])]),
      s: `First compute each node's neighbour sum: \\(XA = ${mat([XA])}\\). Then compute the pre-activation \\(W_{\\mathrm{self}}X + W_{\\mathrm{neigh}}XA + b\\mathbf{1}^\\top = ${par(wSelf)}${mat([X])} + ${par(wNeigh)}${mat([XA])} + ${par(b)}\\begin{bmatrix}1&1&1\\end{bmatrix} = ${mat([pre])}\\). Applying \\(\\mathrm{ReLU}\\) elementwise gives \\(H = ${mat([ans])}\\). (The distractors omit \\(\\mathrm{ReLU}\\), omit the bias \\(b\\), or swap \\(W_{\\mathrm{self}}\\) and \\(W_{\\mathrm{neigh}}\\).)`,
    };
  });

  g.GENERATORS = G;
})(typeof window !== 'undefined' ? window : globalThis);
