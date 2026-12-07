// Cheat sheet content: formulas and tricks, organised by course week.
(function (g) {
  const { R, code } = g.U;
  const S = [];
  const add = (week, title, html) => S.push({ week, title, html });
  const trick = (s) => `<div class="trick"><b>Trick.</b> ${s}</div>`;
  const trap = (s) => `<div class="trap"><b>Trap.</b> ${s}</div>`;

  // ---------------- Exam tactics ----------------
  add(0, 'How the exam asks things', R`
<ul>
<li>Multiple choice, options A–D plus "Don't know". The 2025 exam had 10 questions and the 2026 mock exam had 10 questions (4 PyTorch code, 5 calculations/graph matrices, 1 VAE ELBO concept).</li>
<li>Recurring question types (both papers): <b>count parameters</b>, <b>weight-matrix shapes</b>, <b>one backprop gradient by hand</b>, <b>pick the correct PyTorch snippet</b>, <b>conv / max-pool by hand</b>, <b>conv output size</b>, <b>loss + shapes</b> (MSE vs CrossEntropy), <b>attention by hand / shapes</b>, <b>residual connection</b>, <b>He / Glorot variance</b>, <b>LSTM shapes and many-to-one</b>, <b>Gaussian NLL in code</b>, <b>classical dropout weight scaling</b>, <b>transfer learning freezing</b>, <b>manual RNN step</b>, and <b>graph adjacency matrix &amp; separate-weight GNN</b>.</li>
<li>Formulas you might not remember (init variances, Gaussian NLL, parameter-count formula) were <i>given</i> in the question. You must know how to apply them.</li>
</ul>`
    + trick(R`For "which snippet is correct" questions, eliminate: (1) wrong <code>in/out</code> sizes between consecutive layers, (2) missing <code>Flatten</code>, (3) a <code>Softmax</code> before <code>CrossEntropyLoss</code>, (4) wrong number of outputs for the loss, (5) wrong indexing (<code>x[-1]</code> vs <code>x[:-1]</code>).`)
    + trick(R`For numeric questions, do the forward pass first and write down every intermediate value — the wrong options are usually the values you get by skipping a step (forgetting the ReLU derivative, the bias, the stride, or \(x\)).`));

  // ---------------- Week 1 ----------------
  add(1, 'Shallow and deep networks', R`
<p>Shallow network: \(\mathbf h=a[\boldsymbol\theta_0+\boldsymbol\Theta\mathbf x]\), \(\mathbf y=\boldsymbol\phi_0+\boldsymbol\Phi\mathbf h\). Deep network: \(\mathbf h_{k+1}=a[\boldsymbol\beta_k+\boldsymbol\Omega_k\mathbf h_k]\).</p>
<table>
<tr><th>Activation</th><th>\(a[z]\)</th><th>Derivative</th></tr>
<tr><td>ReLU</td><td>\(\max(0,z)\)</td><td>\(1\) if \(z>0\), else \(0\)</td></tr>
<tr><td>Sigmoid</td><td>\(\sigma(z)=\frac{1}{1+e^{-z}}\)</td><td>\(\sigma(z)(1-\sigma(z))\le\frac14\)</td></tr>
<tr><td>Tanh</td><td>\(\frac{e^z-e^{-z}}{e^z+e^{-z}}\)</td><td>\(1-\tanh^2(z)\le1\)</td></tr>
</table>
<ul>
<li>No activation ⇒ a stack of linear layers collapses to a single affine map.</li>
<li><b>Universal approximation:</b> a shallow net with enough hidden units approximates any continuous function on a compact domain (existence only).</li>
<li>ReLU networks compute continuous <b>piecewise linear</b> functions.</li>
</ul>`);

  add(1, 'Counting parameters (fully connected)', R`
\[\#\text{params}=\sum_{\text{layers}}\underbrace{D_{\text{in}}\cdot D_{\text{out}}}_{\text{weights}}+\underbrace{D_{\text{out}}}_{\text{biases}}=\sum_{\text{layers}}(D_{\text{in}}+1)\,D_{\text{out}}\]
<ul>
<li>Scalar in/out, one hidden layer of \(D\): \(3D+1\).</li>
<li>Scalar in/out, \(K\) hidden layers of \(D\): \(3D+1+(K-1)D(D+1)\).</li>
<li>General shallow: \(D(D_i+1)+D_o(D+1)\).</li>
<li>Weight matrix shape is always <b>(outputs × inputs)</b>: \(W^{(1)}\in\mathbb R^{\dim\mathbf h\times\dim\mathbf x}\). In PyTorch <code>nn.Linear(in, out).weight.shape == [out, in]</code>.</li>
</ul>`
    + trick(R`From a figure: weights = number of arrows; biases = number of non-input nodes. Example \(2\to4\to3\): \(2\cdot4+4\cdot3=20\) arrows \(+\ 7\) nodes \(=27\).`)
    + trick(R`Symbolic comparison (Mock Q1): to find when a 1-layer net (\(3N+1\)) beats an \(L\)-layer net (\(3M+1+(L-1)M(M+1)\)), cancel the \(+1\) on both sides and divide by 3: \(N > M + \frac{(L-1)M(M+1)}{3}\).`)
    + trap(R`Input nodes have <i>no</i> bias. Activation functions, dropout, pooling and flatten have <i>no</i> parameters.`));

  add(1, 'Linear regions', R`
<ul>
<li>Shallow, scalar input, \(D\) ReLU units: at most \(D\) joints ⇒ \(D+1\) regions.</li>
<li>Shallow, \(D_i\) inputs (\(D_i\le D\)): at most \(\sum_{j=0}^{D_i}\binom{D}{j}\) regions (e.g. 2D input: \(1+D+\binom D2\)).</li>
<li>Deep, scalar input, \(K\) layers of \(D\) units: up to \((D+1)^K\) regions — <b>depth efficiency</b>.</li>
</ul>`);

  // ---------------- Week 2 ----------------
  add(2, 'Loss functions = negative log-likelihood', R`
<p><b>Recipe:</b> pick a distribution over \(y\) → let the network predict its parameters → minimise \(-\sum_i\log p(y_i\mid f(x_i))\).</p>
<table>
<tr><th>Target</th><th>Distribution</th><th>Output activation</th><th>Loss / PyTorch</th></tr>
<tr><td>Real number</td><td>Gaussian (fixed \(\sigma\))</td><td>none</td><td>Least squares · <code>nn.MSELoss</code></td></tr>
<tr><td>Real, with uncertainty</td><td>Gaussian (\(\mu,\sigma\) predicted)</td><td>\(\sigma\): exp / softplus</td><td>\(\log\sigma+\frac12\big(\frac{t-\mu}{\sigma}\big)^2\)</td></tr>
<tr><td>Binary</td><td>Bernoulli</td><td>sigmoid</td><td>BCE · <code>nn.BCEWithLogitsLoss</code></td></tr>
<tr><td>One of \(K\) classes</td><td>Categorical</td><td>softmax</td><td>CE · <code>nn.CrossEntropyLoss</code></td></tr>
<tr><td>Counts</td><td>Poisson</td><td>exp</td><td>\(\lambda-y\log\lambda\)</td></tr>
</table>
\[\text{softmax}(\mathbf z)_k=\frac{e^{z_k}}{\sum_je^{z_j}},\qquad \text{CE}=-\log\text{softmax}(\mathbf z)_{\text{true}}\]
\[\text{BCE}=-[y\log p+(1-y)\log(1-p)]\]`
    + trick(R`If logits are written as \(\ln a_k\), the softmax is just \(a_k/\sum_ja_j\). Equal logits ⇒ uniform probabilities. Adding a constant to all logits changes nothing.`)
    + trick(R`\(\sigma(\ln a)=\frac{a}{a+1}\) and \(\sigma(-\ln a)=\frac{1}{a+1}\); \(\sigma(0)=\frac12\).`)
    + trap(R`Gaussian NLL parametrisation: predicting \(\log\sigma\) gives \(\log\sigma+\frac12\big(\frac{t-\mu}{e^{\log\sigma}}\big)^2\); predicting \(\log\sigma^2\) (<code>logvar</code>) puts a <b>\(\frac12\)</b> in front of <code>logvar</code>: \(\frac12\big(\text{logvar}+\frac{(t-\mu)^2}{e^{\text{logvar}}}\big)\).`));

  add(2, 'PyTorch loss shapes', R`
<table>
<tr><th>Loss</th><th>Model output</th><th>Target</th></tr>
<tr><td><code>nn.MSELoss()</code></td><td><code>[B, D]</code></td><td><code>[B, D]</code> — same shape, float</td></tr>
<tr><td><code>nn.CrossEntropyLoss()</code></td><td><code>[B, C]</code> raw <b>logits</b></td><td><code>[B]</code> class indices (long)</td></tr>
<tr><td><code>nn.BCEWithLogitsLoss()</code></td><td><code>[B, 1]</code> raw <b>logits</b></td><td><code>[B, 1]</code> floats in {0, 1}</td></tr>
<tr><td><code>nn.BCELoss()</code></td><td><code>[B, 1]</code> probabilities (after sigmoid)</td><td><code>[B, 1]</code> floats</td></tr>
</table>`
    + trap(R`<code>CrossEntropyLoss</code> applies <code>log_softmax</code> internally — never put <code>nn.Softmax</code> at the end of the model. Unbatched also works: logits <code>[C]</code> with target <code>[]</code>, and sequences use logits <code>[T, V]</code> with targets <code>[T]</code>.`)
    + trap(R`MSE between <code>[B, 1]</code> and <code>[B]</code> silently broadcasts to <code>[B, B]</code>.`));

  add(2, 'Backpropagation', R`
<p>Forward: \(\mathbf f_k=\boldsymbol\beta_k+\boldsymbol\Omega_k\mathbf h_k\), \(\mathbf h_{k+1}=a[\mathbf f_k]\). Backward (Prince ch. 7):</p>
\[\frac{\partial\ell}{\partial\boldsymbol\beta_k}=\frac{\partial\ell}{\partial\mathbf f_k},\qquad \frac{\partial\ell}{\partial\boldsymbol\Omega_k}=\frac{\partial\ell}{\partial\mathbf f_k}\mathbf h_k^\top,\qquad \frac{\partial\ell}{\partial\mathbf f_{k-1}}=\mathbb I[\mathbf f_{k-1}>0]\odot\Big(\boldsymbol\Omega_k^\top\frac{\partial\ell}{\partial\mathbf f_k}\Big)\]
<p>Week-1 notation: \(\delta_j=h'(a_j)\sum_kw_{kj}\delta_k\), \(\ \partial E/\partial w_{ji}=\delta_jz_i\). Output layer: \(\boldsymbol\delta=\mathbf y-\mathbf t\) for softmax + cross-entropy, linear + squared error, and sigmoid + BCE.</p>
<p><b>Scalar exam example</b> \(h=\text{ReLU}(wx),\ y=vh,\ L=\frac12(y-t)^2\):</p>
\[\frac{\partial L}{\partial v}=(y-t)\,h,\qquad \frac{\partial L}{\partial w}=(y-t)\cdot v\cdot\mathbb I[wx>0]\cdot x\]`
    + trick(R`Gradient of a weight = (error arriving at its output) × (value at its input). Walk backwards and multiply one factor per arrow; a ReLU with negative input multiplies by 0 and kills everything upstream.`)
    + trap(R`With \(L=\frac12(y-t)^2\) the derivative is \((y-t)\); with \(L=(y-t)^2\) it is \(2(y-t)\). Check which one the question uses.`));

  add(2, 'Initialisation', R`
\[\sigma^2_{\text{He}}=\frac{2}{D_{\text{in}}}\ \ (\text{forward}),\qquad \sigma^2=\frac{2}{D_{\text{out}}}\ \ (\text{backward}),\qquad \sigma^2_{\text{Glorot}}=\frac{4}{D_{\text{in}}+D_{\text{out}}}\ \ (\text{compromise, ReLU form})\]
<ul>
<li>\(D_{\text{in}}, D_{\text{out}}\) are the sizes on the two sides of <b>that</b> weight matrix. For the hidden layer of a 28 → 128 → 10 net: \(D_{\text{in}}=28,\ D_{\text{out}}=128\).</li>
<li>Too small ⇒ vanishing activations/gradients; too large ⇒ exploding. ReLU halves the second moment, hence the factor 2.</li>
<li>All-equal initial weights ⇒ symmetry is never broken.</li>
</ul>`);

  add(2, 'Optimisers', R`
\[\textbf{SGD:}\ \ \phi\leftarrow\phi-\alpha\,g\qquad\qquad \textbf{Momentum:}\ \ m\leftarrow\beta m+(1-\beta)g,\ \ \phi\leftarrow\phi-\alpha m\]
\[\textbf{Adam:}\ \ m\leftarrow\beta m+(1-\beta)g,\ \ v\leftarrow\gamma v+(1-\gamma)g^2,\ \ \tilde m=\frac{m}{1-\beta^{t+1}},\ \ \tilde v=\frac{v}{1-\gamma^{t+1}},\ \ \phi\leftarrow\phi-\alpha\frac{\tilde m}{\sqrt{\tilde v}+\epsilon}\]
<ul>
<li>Updates per epoch \(=\lceil N/B\rceil\); total updates \(=\text{epochs}\times\lceil N/B\rceil\).</li>
<li>SGD noise helps escape saddle points / poor minima and regularises; momentum smooths the path; Adam normalises the step per parameter.</li>
</ul>`
    + code(`for x, y in loader:
    optimizer.zero_grad()            # 1. clear old gradients (they accumulate!)
    loss = criterion(model(x), y)    # 2. forward
    loss.backward()                  # 3. backward
    optimizer.step()                 # 4. update`)
    + trap(R`<code>.backward()</code> <b>adds</b> to <code>.grad</code>. Calling it \(k\) times without zeroing gives \(k\times\) the gradient. A variable used twice in a graph gets the <b>sum</b> of both contributions (\(f=ab+a\Rightarrow\partial f/\partial a=b+1\)).`));

  // ---------------- Week 3 ----------------
  add(3, 'Measuring performance', R`
\[\mathbb E[\text{test error}]=\underbrace{\text{bias}^2}_{\text{model too simple}}+\underbrace{\text{variance}}_{\text{sensitivity to training sample}}+\underbrace{\text{noise}}_{\text{irreducible}}\]
<ul>
<li>More capacity: bias ↓, variance ↑ (classical regime). More data: variance ↓.</li>
<li><b>Double descent:</b> test error falls, rises near the interpolation threshold, then falls again when heavily over-parameterised.</li>
<li>Train ↓ & validation ↑ ⇒ overfitting. Both high ⇒ underfitting.</li>
<li>Train set → weights; validation set → hyperparameters; test set → final number, used once.</li>
</ul>`);

  add(3, 'Regularisation', R`
<ul>
<li><b>L2 / weight decay:</b> \(\tilde L=L+\frac\lambda2\sum\phi^2\Rightarrow\phi\leftarrow(1-\alpha\lambda)\phi-\alpha\frac{\partial L}{\partial\phi}\). Equivalent to a Gaussian prior (MAP). L1 gives sparsity.</li>
<li><b>Classical dropout (Prince 9.3.3 weight scaling inference rule):</b> training — zero each hidden unit with probability \(\rho\) with <i>no</i> rescaling; test time — multiply outgoing weights by \(1-\rho\).</li>
<li><b>Inverted dropout (PyTorch <code>nn.Dropout(p)</code>):</b> training — zero each unit with probability \(p\) and scale survivors by \(\frac{1}{1-p}\); test time — identity (no scaling).</li>
<li><b>Early stopping</b>, <b>data augmentation</b>, <b>ensembling</b> (averaging reduces variance), <b>adding noise</b>, <b>transfer / multi-task / self-supervised learning</b>.</li>
<li><b>Implicit regularisation:</b> finite step size and SGD noise themselves favour flatter, better-generalising solutions.</li>
</ul>`
    + trap(R`Do not mix classical and inverted dropout: Prince's classical rule does <b>not</b> scale during training and instead multiplies weights by \(1-\rho\) at test time, whereas PyTorch's <code>nn.Dropout(p)</code> scales survivors by \(\frac{1}{1-p}\) during training and is the identity at test time.`)
    + trap(R`<code>model.eval()</code> changes Dropout and BatchNorm behaviour. <code>torch.no_grad()</code> turns off gradient tracking. They are independent — use both for evaluation.`));

  add(3, 'Residual networks and batch norm', R`
\[\mathbf h_{k+1}=\mathbf h_k+f_k[\mathbf h_k]\qquad\Rightarrow\qquad\frac{\partial\mathbf h_{k+1}}{\partial\mathbf h_k}=\mathbf I+\frac{\partial f_k}{\partial\mathbf h_k}\]
<ul>
<li>In code: <code>return x + self.network(x)</code> — requires input and output of the block to have the <b>same shape</b>. <code>torch.cat</code> is <i>not</i> a residual connection.</li>
<li>\(K\) blocks ⇒ \(2^K\) paths (ensemble of shallower networks); avoids shattered gradients.</li>
<li>Each addition doubles the variance (with He init) ⇒ exploding activations ⇒ use batch norm (or scale by \(1/\sqrt2\)).</li>
</ul>
\[\textbf{BatchNorm:}\quad \hat h=\frac{h-m_{\text{batch}}}{s_{\text{batch}}+\epsilon},\qquad h\leftarrow\gamma\hat h+\delta\]
<ul>
<li>Statistics over the batch (and \(H,W\) for conv): one \((m,s)\) per channel. Learnable parameters: \(2C\). Running mean/var (\(2C\) more) are buffers, used in eval mode.</li>
<li>Layer norm: statistics over the features of each example/token (used in transformers).</li>
<li>A bias directly before batch norm is redundant (<code>bias=False</code>).</li>
</ul>`);

  // ---------------- Week 4 ----------------
  add(4, 'Convolution: sizes and parameters', R`
\[N_{\text{out}}=\left\lfloor\frac{N_{\text{in}}+2P-K}{S}\right\rfloor+1\qquad\qquad\text{with dilation: }K\to K_{\text{eff}}=D(K-1)+1\]
\[\#\text{params}(\texttt{Conv2d})=(K_h\cdot K_w\cdot C_{\text{in}}+1)\cdot C_{\text{out}}\qquad\text{weight shape }[C_{\text{out}},C_{\text{in}},K_h,K_w]\]
<ul>
<li>Output channels = number of kernels. Parameters do <b>not</b> depend on the image size.</li>
<li>"Same" padding (stride 1, odd \(K\)): \(P=(K-1)/2\). 3×3 → 1, 5×5 → 2.</li>
<li>Pooling uses the same size formula: <code>MaxPool2d(2)</code> halves (floor) and has 0 parameters; the channel count is unchanged.</li>
<li>Transposed convolution (upsampling): \(N_{\text{out}}=(N_{\text{in}}-1)S-2P+K\).</li>
<li>Receptive field: \(r_\ell=r_{\ell-1}+(K_\ell-1)\prod_{i\lt\ell}S_i\); \(n\) stacked 3×3 stride-1 layers see \((2n+1)\times(2n+1)\).</li>
<li>Input to the first <code>Linear</code> after <code>Flatten</code>: \(C\times H\times W\) of the last feature map.</li>
</ul>`
    + trick(R`Quick size check without the formula: pad the input, then count how many start positions the kernel has: \(0, S, 2S,\dots\) while \(\text{start}+K\le N+2P\). Exam example: 5×5, pad 1 → 7; kernel 3, stride 2 → starts 0, 2, 4 → 3.`)
    + trick(R`Common chains: 28 →(conv5)→ 24 →(pool)→ 12 →(conv5)→ 8 →(pool)→ 4. And 32 →(conv3,p1)→ 32 →(pool)→ 16 →(conv3,p1)→ 16 →(pool)→ 8.`));

  add(4, 'Convolution and pooling by hand', R`
<ol>
<li>Compute the output size first — it immediately eliminates options of the wrong shape.</li>
<li>Place the kernel at the top-left, multiply element-wise, sum. Move by the <b>stride</b> (not by 1!).</li>
<li>PyTorch "convolution" is cross-correlation: the kernel is <b>not flipped</b>.</li>
<li>Max pooling: take the maximum of each window; with kernel 2, stride 2 the windows do not overlap.</li>
</ol>
<p>Exam example: \(K=\begin{bmatrix}1&0\\0&1\end{bmatrix}\), stride 2 on a 4×4 input → output 2×2, each entry = top-left + bottom-right of a non-overlapping 2×2 block.</p>
<ul>
<li>Convolution is translation <b>equivariant</b>; pooling/global averaging gives approximate <b>invariance</b>.</li>
<li>1×1 convolution = per-pixel linear layer across channels (changes the channel count).</li>
<li>Conv2d expects <code>[B, C, H, W]</code>.</li>
</ul>`
    + trick(R`With a kernel made of 0s and 1s, just add up the input entries under the 1s. Compute one or two entries that differ between the options instead of the whole matrix.`));

  // ---------------- Week 5 ----------------
  add(5, 'RNN and LSTM equations', R`
\[\textbf{RNN:}\quad\mathbf h_t=\tanh(W\mathbf x_t+U\mathbf h_{t-1}+\mathbf b),\qquad\mathbf y_t=V\mathbf h_t+\mathbf c\]
\[\textbf{LSTM:}\quad\begin{aligned}\mathbf i_t&=\sigma(W_i[\mathbf x_t,\mathbf h_{t-1}]+\mathbf b_i)&\mathbf f_t&=\sigma(W_f[\mathbf x_t,\mathbf h_{t-1}]+\mathbf b_f)\\ \mathbf o_t&=\sigma(W_o[\mathbf x_t,\mathbf h_{t-1}]+\mathbf b_o)&\mathbf g_t&=\tanh(W_g[\mathbf x_t,\mathbf h_{t-1}]+\mathbf b_g)\\ \mathbf c_t&=\mathbf f_t\odot\mathbf c_{t-1}+\mathbf i_t\odot\mathbf g_t&\mathbf h_t&=\mathbf o_t\odot\tanh(\mathbf c_t)\end{aligned}\]
<ul>
<li>Weights are <b>shared across time</b> ⇒ parameter count independent of sequence length.</li>
<li>BPTT: \(\partial\mathbf h_T/\partial\mathbf h_t\) is a product of \(T-t\) Jacobians ⇒ vanishing/exploding gradients. Scalar linear RNN: factor \(u^{T-t}\).</li>
<li>LSTM's additive cell state keeps gradients alive; <b>gradient clipping</b> handles explosions. GRU: 2 gates (reset, update), no cell state.</li>
</ul>
<table>
<tr><th>Layer (input I, hidden H)</th><th>PyTorch parameters (two biases)</th><th>Textbook (one bias)</th></tr>
<tr><td><code>nn.RNN</code></td><td>\(H I+H^2+2H\)</td><td>\(HI+H^2+H\)</td></tr>
<tr><td><code>nn.LSTM</code></td><td>\(4(HI+H^2+2H)\)</td><td>\(4(HI+H^2+H)\)</td></tr>
<tr><td><code>nn.GRU</code></td><td>\(3(HI+H^2+2H)\)</td><td>\(3(HI+H^2+H)\)</td></tr>
<tr><td><code>nn.Embedding(V, D)</code></td><td colspan="2">\(V\cdot D\) (lookup table, no bias); input <code>[B, T]</code> → output <code>[B, T, D]</code></td></tr>
</table>`
    + trap(R`For stacked recurrent layers (<code>num_layers > 1</code>), layer 1 has input size \(I\), while layer 2 (and above) receives the previous layer's hidden state of size \(D\cdot H\) (where \(D=2\) if bidirectional, else \(1\)) — not \(I\).`));

  add(5, 'nn.LSTM shapes', R`
<p><code>z, (h_n, c_n) = lstm(x)</code> with \(D=2\) if bidirectional else 1, \(L\) = <code>num_layers</code>:</p>
<table>
<tr><th>Input <code>x</code></th><th>Output <code>z</code></th><th><code>h_n</code>, <code>c_n</code></th></tr>
<tr><td><code>[T, I]</code> (unbatched)</td><td><code>[T, D·H]</code></td><td><code>[L·D, H]</code></td></tr>
<tr><td><code>[T, B, I]</code> (default)</td><td><code>[T, B, D·H]</code></td><td><code>[L·D, B, H]</code></td></tr>
<tr><td><code>[B, T, I]</code> (<code>batch_first=True</code>)</td><td><code>[B, T, D·H]</code></td><td><code>[L·D, B, H]</code></td></tr>
</table>
<ul>
<li><code>z</code> = hidden states of the <b>last layer</b> at <b>every</b> time step. <code>h_n</code> = final hidden state of <b>every</b> layer.</li>
<li><code>batch_first</code> never changes the shape of <code>h_n</code>/<code>c_n</code>.</li>
<li><b>Many-to-one:</b> take the last time step, then a linear layer: <code>self.linear(z[-1])</code> (unbatched or time-first) or <code>self.linear(z[:, -1])</code> (batch-first).</li>
<li>For one layer, one direction: <code>z[-1] == h_n[0]</code>.</li>
</ul>`
    + trap(R`<code>x[-1]</code> = last element; <code>x[:-1]</code> = everything except the last. And <code>nn.LSTM(...)[-1]</code> in <code>__init__</code> is nonsense — a module cannot be indexed.`));

  // ---------------- Week 6 ----------------
  add(6, 'Attention', R`
\[A=\text{softmax}\!\left(\frac{QK^\top}{\sqrt d}\right)V\qquad Q\in\mathbb R^{N_q\times d},\ K\in\mathbb R^{N_k\times d},\ V\in\mathbb R^{N_k\times d_v}\]
<table>
<tr><th>Quantity</th><th>Shape</th></tr>
<tr><td>Logits \(QK^\top\) and weights (softmax row-wise)</td><td>\(N_q\times N_k\) — each row sums to 1</td></tr>
<tr><td>Output \(A\)</td><td>\(N_q\times d_v\) — one row per <b>query</b>, value dimensionality</td></tr>
</table>
<ul>
<li>Self-attention: \(Q,K,V\) are linear maps of the same tokens ⇒ \(N\times N\) weights ⇒ \(O(N^2)\) cost.</li>
<li>Cross-attention: queries from the decoder, keys/values from the encoder.</li>
<li>\(\sqrt d\) scaling keeps the logits small so the softmax does not saturate.</li>
<li>Prince's convention stores tokens as <b>columns</b>: \(\text{Sa}[\mathbf X]=\mathbf V\cdot\text{Softmax}[\mathbf K^\top\mathbf Q]\) (softmax over columns) — same thing, transposed.</li>
<li>Temperature: \(\text{softmax}(\mathbf z/\tau)\); \(\tau\to0\) argmax, \(\tau\to\infty\) uniform. If \(z_k=\ln a_k\): weights \(\propto a_k^{1/\tau}\).</li>
</ul>`
    + trick(R`By hand: (1) compute \(QK^\top\); (2) rows with equal logits ⇒ uniform weights \(1/N_k\) — the output row is just the <b>average of the rows of \(V\)</b>; (3) a logit of \(\ln3\) vs \(0\) ⇒ weights \(\frac34,\frac14\). In the 2025 exam both rows were uniform, so both output rows equal the mean of \(V\)'s rows.`));

  add(6, 'Transformer architecture', R`
<ul>
<li><b>Layer:</b> \(\mathbf X\leftarrow\text{LN}[\mathbf X+\text{MhSa}[\mathbf X]]\), then \(\mathbf x_n\leftarrow\text{LN}[\mathbf x_n+\text{mlp}[\mathbf x_n]]\).</li>
<li><b>Multi-head:</b> \(h\) heads of dimension \(d/h\), concatenated then linearly mixed. Parameter count independent of \(h\).</li>
<li><b>Positional encoding</b> is needed because self-attention is permutation equivariant.</li>
<li><b>Causal mask:</b> set logits for \(j>i\) to \(-\infty\) <i>before</i> the softmax (<code>torch.tril</code>). Allowed entries: \(N(N+1)/2\).</li>
<li><b>Encoder (BERT):</b> bidirectional, masked-token objective, good for representations. <b>Decoder (GPT):</b> causal, next-token objective \(p(\mathbf x)=\prod_tp(x_t|x_{\lt t})\), generates text. <b>Encoder–decoder:</b> translation, with cross-attention.</li>
<li>Autoregressive training: inputs are the targets <b>shifted right</b>; otherwise the answer leaks.</li>
<li>Tokenisation: sub-word (BPE) — finite vocabulary, no unknown words.</li>
</ul>
<table>
<tr><th>Module (model dim \(d\))</th><th>Parameters</th></tr>
<tr><td>Single-head self-attention (Prince: \(\Omega_q,\Omega_k,\Omega_v\) + biases)</td><td>\(3(d^2+d)\)</td></tr>
<tr><td><code>nn.MultiheadAttention(d, h)</code> (Q, K, V + output projection)</td><td>\(4(d^2+d)\)</td></tr>
<tr><td>Feed-forward \(d\to d_{ff}\to d\)</td><td>\(2\,d\,d_{ff}+d_{ff}+d\)</td></tr>
<tr><td>LayerNorm</td><td>\(2d\)</td></tr>
<tr><td>Embedding / output layer over vocabulary \(V\)</td><td>\(Vd\) / \(dV+V\)</td></tr>
</table>`);

  // ---------------- Week 7 ----------------
  add(7, 'Autoencoders and VAEs', R`
<ul>
<li><b>Autoencoder:</b> \(\hat{\mathbf x}=h_\theta(g_\phi(\mathbf x))\), loss = reconstruction error between \(\hat{\mathbf x}\) and \(\mathbf x\) (no labels). The bottleneck forces compression. A linear AE ≈ PCA.</li>
<li><b>VAE generative model:</b> \(\mathbf z\sim p(\mathbf z)=\mathcal N(\mathbf 0,\mathbf I)\), \(\mathbf x\sim p_\theta(\mathbf x|\mathbf z)\). Encoder \(q_\phi(\mathbf z|\mathbf x)=\mathcal N(\boldsymbol\mu_\phi(\mathbf x),\text{diag}\,\boldsymbol\sigma^2_\phi(\mathbf x))\) — outputs \(2\times\) latent dim numbers.</li>
</ul>
\[\log p_\theta(\mathbf x)\ \ge\ \mathcal L=\underbrace{\mathbb E_{q_\phi(\mathbf z|\mathbf x)}[\log p_\theta(\mathbf x|\mathbf z)]}_{\text{reconstruction}}-\underbrace{D_{KL}\big(q_\phi(\mathbf z|\mathbf x)\,\|\,p(\mathbf z)\big)}_{\text{regulariser}}\]
\[\log p_\theta(\mathbf x)-\mathcal L=D_{KL}\big(q_\phi(\mathbf z|\mathbf x)\,\|\,p_\theta(\mathbf z|\mathbf x)\big)\ge0\]
\[D_{KL}\big(\mathcal N(\boldsymbol\mu,\text{diag}\,\boldsymbol\sigma^2)\,\|\,\mathcal N(\mathbf 0,\mathbf I)\big)=\frac12\sum_d\big(\mu_d^2+\sigma_d^2-1-\ln\sigma_d^2\big)\]
\[\textbf{Reparameterisation:}\quad\mathbf z=\boldsymbol\mu+\boldsymbol\sigma\odot\boldsymbol\epsilon,\quad\boldsymbol\epsilon\sim\mathcal N(\mathbf 0,\mathbf I);\qquad\sigma=\exp(\log\sigma)=\exp(\tfrac12\log\sigma^2)\]
<ul>
<li>\(\beta\)-VAE: \(\mathcal L^\beta=\text{recon}-\beta\,\text{KL}\). Large \(\beta\) ⇒ closer to prior, blurrier, risk of posterior collapse.</li>
<li>Generate: sample \(\mathbf z\) from the prior → decoder. The encoder is not needed.</li>
<li>Bernoulli decoder ⇒ BCE reconstruction; Gaussian decoder (fixed variance) ⇒ squared error.</li>
<li>Importance-weighted bound with \(K\) samples is tighter: \(\text{ELBO}=\mathcal L_1\le\mathcal L_K\le\log p(\mathbf x)\).</li>
</ul>`
    + trick(R`KL shortcuts: \(\sigma=1\Rightarrow D_{KL}=\frac12\sum\mu_d^2\). \(\mu=0,\sigma=1\Rightarrow0\). The KL is never negative.`)
    + trap(R`The KL term inside the ELBO is to the <b>prior</b> \(p(\mathbf z)\), <i>not</i> to the true posterior \(p_\theta(\mathbf z|\mathbf x)\). Making \(\mathrm{KL}(q_\phi\|p)=0\) does <b>not</b> close the gap \(\log p_\theta(\mathbf x)-\mathcal L = D_{KL}\big(q_\phi(\mathbf z|\mathbf x)\,\|\,p_\theta(\mathbf z|\mathbf x)\big)\), and maximising the ELBO w.r.t. the encoder \(\phi\) does <b>not</b> change \(\log p_\theta(\mathbf x)\) — it only tightens the bound.`)
    + code(`z = mu + torch.exp(log_sigma) * torch.randn_like(mu)     # differentiable
z = torch.distributions.Normal(mu, sigma).rsample()      # same thing (.sample() is NOT differentiable)`));

  add(7, 'GANs', R`
\[\min_G\max_D\ \ \mathbb E_{\mathbf x\sim p_{data}}[\log D(\mathbf x)]+\mathbb E_{\mathbf z\sim p(\mathbf z)}[\log(1-D(G(\mathbf z)))]\]
<ul>
<li>Generator: noise → sample. Discriminator: sample → probability of being real.</li>
<li>Optimal discriminator: \(D^*(\mathbf x)=\dfrac{p_{data}(\mathbf x)}{p_{data}(\mathbf x)+p_g(\mathbf x)}\). At equilibrium \(p_g=p_{data}\), \(D=\frac12\), discriminator BCE \(=2\ln2\approx1.39\) (value function \(=-\ln4\)).</li>
<li>With the optimal discriminator the generator minimises the Jensen–Shannon divergence.</li>
<li><b>Non-saturating loss:</b> generator maximises \(\log D(G(\mathbf z))\) to avoid vanishing gradients early on.</li>
<li>Problems: <b>mode collapse</b>, unstable training, no likelihood, no encoder. Wasserstein GAN addresses vanishing gradients when distributions do not overlap.</li>
<li>Sample quality: Inception score (higher better), FID (lower better).</li>
</ul>`
    + code(`# discriminator step                       # generator step
fake = G(z).detach()                       fake = G(z)
d_loss = bce(D(x), ones) \\                 g_loss = bce(D(fake), ones)
       + bce(D(fake), zeros)`)
    + R`
<table>
<tr><th></th><th>Likelihood</th><th>Encoder</th><th>Samples</th></tr>
<tr><td>VAE</td><td>lower bound (ELBO)</td><td>yes</td><td>fast, blurrier</td></tr>
<tr><td>GAN</td><td>none</td><td>no</td><td>fast, sharp, may miss modes</td></tr>
</table>`);

  // ---------------- Week 8 ----------------
  add(8, 'Graph neural networks', R`
<p>Graph: \(N\) nodes, undirected simple-graph adjacency \(\mathbf A\in\{0,1\}^{N\times N}\) (symmetric with zero diagonal: \(A_{ij}=A_{ji}\), \(A_{ii}=0\)), node features \(\mathbf X\in\mathbb R^{D\times N}\) (Prince: one <b>column</b> per node).</p>
\[\textbf{GCN layer:}\quad\mathbf H_{k+1}=a\big[\boldsymbol\beta_k\mathbf 1^\top+\boldsymbol\Omega_k\mathbf H_k(\mathbf A+\mathbf I)\big]\qquad\text{per node: }\mathbf h_n'=a\Big[\boldsymbol\beta+\boldsymbol\Omega\Big(\mathbf h_n+\sum_{m\in\text{ne}[n]}\mathbf h_m\Big)\Big]\]
\[\textbf{Separate self / neighbour weights:}\quad H = \mathrm{ReLU}\big(W_{\mathrm{self}}X + W_{\mathrm{neigh}}XA + b\mathbf{1}^\top\big)\]
<ul>
<li>\(XA\) sums each node's <b>neighbours'</b> features (without self), while \(W_{\mathrm{self}}X\) transforms the node's own features separately. Parameters: \(2\,D_{\text{out}}D_{\text{in}}+D_{\text{out}}\) (vs \(D_{\text{out}}D_{\text{in}}+D_{\text{out}}\) with shared weights) — always <b>independent of the number of nodes</b>.</li>
<li>\(+\mathbf I\) includes the node itself. Mean aggregation: \(\mathbf H\mathbf A\mathbf D^{-1}\). Kipf: \(\mathbf H\,\mathbf D^{-1/2}(\mathbf A+\mathbf I)\mathbf D^{-1/2}\).</li>
<li>\(K\) layers ⇒ each node sees its \(K\)-hop neighbourhood. Too many layers ⇒ <b>over-smoothing</b>.</li>
<li>Permutation: node outputs <b>equivariant</b>, graph outputs <b>invariant</b>.</li>
<li>Tasks: node-level (per-node output), edge-level (e.g. \(\text{sig}[\mathbf h_m^\top\mathbf h_n]\)), graph-level (\(\text{sig}[\beta_K+\boldsymbol\omega_K\mathbf H_K\mathbf 1/N]\), mean pooling).</li>
<li>Transductive (one big partially labelled graph) vs inductive (generalise to new graphs).</li>
<li>Graph attention: neighbour weights computed from embeddings. A CNN is a GNN on a grid with position-specific weights; a transformer is a GAT on a fully connected graph.</li>
</ul>
<table>
<tr><th>Adjacency fact</th><th>How to read it</th></tr>
<tr><td>Degree of node \(n\)</td><td>row (or column) sum of \(\mathbf A\)</td></tr>
<tr><td>Number of undirected edges</td><td>\(\frac12\sum_{ij}A_{ij}\)</td></tr>
<tr><td>Walks of length \(L\) from \(i\) to \(j\)</td><td>\((\mathbf A^L)_{ij}\); \((\mathbf A^2)_{ii}\) = degree of \(i\)</td></tr>
</table>`
    + trick(R`GCN by hand: for the asked node, add its own feature and its neighbours' features, multiply by \(\omega\), add \(\beta\), apply ReLU. Two layers: first compute layer 1 for the node <i>and all its neighbours</i>.`)
    + trap(R`For an undirected simple graph, the adjacency matrix \(A\) is <b>symmetric with zero diagonal</b> (not \(A+I\) and not upper-triangular). In \(H = \mathrm{ReLU}(W_{\mathrm{self}}X + W_{\mathrm{neigh}}XA + b\mathbf{1}^\top)\), \(XA\) holds only neighbour sums because \(A\) has no self-loops.`));

  // ---------------- PyTorch quick reference ----------------
  add(9, 'PyTorch layer quick reference', R`
<table>
<tr><th>Layer</th><th>Input → output shape</th><th>Parameters</th></tr>
<tr><td><code>nn.Linear(i, o)</code></td><td><code>[*, i]</code> → <code>[*, o]</code></td><td>\(io+o\)</td></tr>
<tr><td><code>nn.Flatten()</code></td><td><code>[B, C, H, W]</code> → <code>[B, C·H·W]</code></td><td>0</td></tr>
<tr><td><code>nn.Conv2d(ci, co, k, stride, padding)</code></td><td><code>[B, ci, H, W]</code> → <code>[B, co, H', W']</code></td><td>\((k^2c_i+1)c_o\)</td></tr>
<tr><td><code>nn.MaxPool2d(k)</code> (stride = k)</td><td>\(H'=\lfloor H/k\rfloor\)</td><td>0</td></tr>
<tr><td><code>nn.BatchNorm2d(c)</code></td><td>unchanged</td><td>\(2c\)</td></tr>
<tr><td><code>nn.Dropout(p)</code></td><td>unchanged</td><td>0</td></tr>
<tr><td><code>nn.Embedding(V, D)</code></td><td><code>[B, T]</code> → <code>[B, T, D]</code></td><td>\(VD\)</td></tr>
<tr><td><code>nn.LSTM(I, H)</code></td><td><code>[T, B, I]</code> → <code>[T, B, H]</code></td><td>\(4(HI+H^2+2H)\)</td></tr>
<tr><td><code>nn.MultiheadAttention(d, h)</code></td><td><code>[T, B, d]</code> → <code>[T, B, d]</code></td><td>\(4(d^2+d)\)</td></tr>
</table>
<ul>
<li>A 10×10 image with 3 channels flattened: \(3\cdot10\cdot10=300\) features (2025 exam Q4).</li>
<li><code>x.view(B, -1)</code> / <code>x.flatten(1)</code> flatten everything but the batch.</li>
<li><code>nn.AdaptiveAvgPool2d(1)</code> + <code>nn.Flatten()</code> turns <code>[B, C, H, W]</code> → <code>[B, C]</code> for <i>any</i> spatial size.</li>
<li>Custom weights inside <code>nn.Module</code> must be wrapped in <code>nn.Parameter(...)</code> after <code>super().__init__()</code>.</li>
<li><code>nn.CrossEntropyLoss()</code> ≡ <code>nn.LogSoftmax(dim=1)</code> + <code>nn.NLLLoss()</code>. Never add <code>nn.Softmax</code> before <code>CrossEntropyLoss</code>.</li>
<li>Broadcasting aligns shapes from the right: <code>[4,1] + [3] → [4,3]</code> (watch out for <code>[B,1] - [B]</code> in MSE!).</li>
<li>Gaussian NLL in code: two outputs; make \(\sigma\) positive with <code>exp</code>/<code>softplus</code>: <code>y[:,1] + 0.5*((t - y[:,0]) / torch.exp(y[:,1]))**2</code> when <code>y[:,1]</code> is \(\log\sigma\).</li>
<li>Gradient clipping goes <b>after</b> <code>loss.backward()</code> and <b>before</b> <code>optimizer.step()</code>.</li>
<li>Autoregressive LM shift: inputs <code>tokens[:, :-1]</code>, targets <code>tokens[:, 1:]</code>, loss on <code>logits.reshape(-1, V)</code>.</li>
<li>Validation loop: <code>model.eval()</code> + <code>with torch.no_grad():</code>, then <code>model.train()</code> afterwards.</li>
</ul>`);

  g.CHEATSHEET = S;
})(typeof window !== 'undefined' ? window : globalThis);
