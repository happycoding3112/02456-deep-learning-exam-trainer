// Hand-written concept and code questions. The FIRST option is always the correct one
// (the app shuffles them). diff: 1 = exam level, 2 = harder, 3 = challenge.
(function (g) {
  const { R, code, ic, dm } = g.U;
  const Q = [];
  const add = (week, topic, diff, type, q, o, s) => Q.push({ id: `s${week}_${Q.length}`, week, topic, diff, type, q, o, s });

  // =========================== WEEK 1 ===========================
  add(1, 'PyTorch networks', 1, 'code',
    `You want to implement a custom <code>nn.Module</code> MLP that maps <code>[B, 10]</code> through <b>two</b> hidden layers of sizes 32 and 16 (with ReLU activations) to 4 output logits (no activation on the output). Which class definition is correct?`,
    [code(`class MLP(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.fc1 = nn.Linear(10, 32)\n        self.fc2 = nn.Linear(32, 16)\n        self.fc3 = nn.Linear(16, 4)\n    def forward(self, x):\n        x = F.relu(self.fc1(x))\n        x = F.relu(self.fc2(x))\n        return self.fc3(x)`),
     code(`class MLP(nn.Module):\n    def __init__(self):\n        self.fc1 = nn.Linear(10, 32)\n        self.fc2 = nn.Linear(32, 16)\n        self.fc3 = nn.Linear(16, 4)\n    def forward(self, x):\n        x = F.relu(self.fc1(x))\n        x = F.relu(self.fc2(x))\n        return self.fc3(x)`),
     code(`class MLP(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.fc1 = nn.Linear(32, 10)\n        self.fc2 = nn.Linear(16, 32)\n        self.fc3 = nn.Linear(4, 16)\n    def forward(self, x):\n        x = F.relu(self.fc1(x))\n        x = F.relu(self.fc2(x))\n        return self.fc3(x)`),
     code(`class MLP(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.fc1 = nn.Linear(10, 32)\n        self.fc2 = nn.Linear(32, 16)\n        self.fc3 = nn.Linear(16, 4)\n    def forward(self, x):\n        x = F.relu(self.fc1(x))\n        x = F.relu(self.fc2(x))\n        return F.relu(self.fc3(x))`)],
    `A custom <code>nn.Module</code> must call <code>super().__init__()</code> before registering submodules, pass <code>(in_features, out_features)</code> to <code>nn.Linear</code> (10→32→16→4), and omit <code>F.relu</code> on the output logits (applying ReLU would clamp negative logits to 0).`);

  add(1, 'Network theory', 1, 'concept',
    `A network consists of three fully connected layers but <b>no</b> activation functions: \\(f(\\mathbf x)=W_3(W_2(W_1\\mathbf x+\\mathbf b_1)+\\mathbf b_2)+\\mathbf b_3\\). Which statement is correct?`,
    [`The network can only represent affine (linear) functions of \\(\\mathbf x\\), exactly like a single linear layer.`,
     `The network is a universal approximator because it has more than one hidden layer.`,
     `The network represents a piecewise linear function with up to three linear regions.`,
     `The network can represent quadratic functions because weights are multiplied together.`],
    `A composition of affine maps is affine: \\(f(\\mathbf x)=W_3W_2W_1\\mathbf x+\\text{const}\\). The non-linearity is what gives neural networks their expressive power.`);

  add(1, 'Network theory', 1, 'concept',
    `What does the universal approximation theorem state?`,
    [`A shallow network with enough hidden units can approximate any continuous function on a compact domain to arbitrary precision.`,
     `Gradient descent is guaranteed to find the weights that best approximate any continuous function.`,
     `Only networks with at least two hidden layers can approximate arbitrary continuous functions.`,
     `A network with as many parameters as training points always generalises to unseen data.`],
    `The theorem is an <i>existence</i> statement about shallow networks with sufficiently many hidden units. It says nothing about how to find the weights, how many units are needed, or generalisation.`);

  add(1, 'Parameter counting', 1, 'calc',
    `A shallow network has \\(D_i\\) inputs, one hidden layer with \\(D\\) units and \\(D_o\\) outputs. Every hidden and output unit has a bias. How many parameters does it have?`,
    [`\\(D(D_i+1)+D_o(D+1)\\)`, `\\(D\\,D_i+D_o\\,D\\)`, `\\((D_i+1)(D+1)(D_o+1)\\)`, `\\(D(D_i+D_o)+D_i+D_o\\)`],
    `Each hidden unit has \\(D_i\\) weights + 1 bias; each output has \\(D\\) weights + 1 bias. For \\(D_i=D_o=1\\) this gives the familiar \\(3D+1\\).`);

  add(1, 'Network theory', 2, 'concept',
    `Which of the following functions of a scalar \\(x\\) can be represented <b>exactly</b> by a shallow ReLU network with a finite number of hidden units?`,
    [`\\(f(x)=|x|\\)`, `\\(f(x)=x^2\\)`, `\\(f(x)=\\sin(x)\\)`, `The step function \\(f(x)=1\\) for \\(x>0\\), else \\(0\\)`],
    `A shallow ReLU network computes a <i>continuous piecewise linear</i> function with finitely many joints. \\(|x|=\\mathrm{ReLU}(x)+\\mathrm{ReLU}(-x)\\) is one. \\(x^2\\) and \\(\\sin x\\) are curved (only approximable), and the step function is discontinuous.`);

  add(1, 'Network theory', 2, 'concept',
    `Which statement comparing shallow and deep ReLU networks is correct (Prince 2023, ch. 4)?`,
    [`Both can approximate any continuous function given enough hidden units, but deep networks can create many more linear regions for the same number of parameters.`,
     `Only deep networks are universal approximators; shallow networks are limited to convex functions.`,
     `Shallow networks create more linear regions per parameter, but deep networks are easier to train.`,
     `A deep network with \\(K\\) layers of \\(D\\) units always produces exactly \\(K\\cdot D\\) linear regions.`],
    `Depth efficiency: a deep network with \\(K\\) layers of \\(D\\) units can reach \\((D+1)^K\\) regions for a scalar input, versus roughly one extra region per hidden unit for a shallow network. (These regions are not independent — they contain complex dependencies/symmetries.)`);

  add(1, 'PyTorch tensors', 1, 'code',
    `What is printed by the following code?${code(`layer = nn.Linear(20, 30)\nprint(layer.weight.shape, layer.bias.shape)`)}`,
    [`<code>torch.Size([30, 20]) torch.Size([30])</code>`, `<code>torch.Size([20, 30]) torch.Size([30])</code>`, `<code>torch.Size([20, 30]) torch.Size([20])</code>`, `<code>torch.Size([30, 20]) torch.Size([20])</code>`],
    `PyTorch stores the weight as <code>[out_features, in_features]</code> (it computes \\(\\mathbf y=W\\mathbf x+\\mathbf b\\)), and there is one bias per output.`);

  add(1, 'PyTorch tensors', 2, 'code',
    `What is the shape of <code>z</code>?${code(`x = torch.ones(4, 1)\ny = torch.ones(3)\nz = x + y`)}`,
    [`<code>[4, 3]</code>`, `<code>[4, 1]</code>`, `<code>[3]</code>`, `The code raises a shape-mismatch error`],
    `Broadcasting aligns shapes from the right: <code>[4, 1]</code> and <code>[3]</code> → <code>[4, 1]</code> and <code>[1, 3]</code> → <code>[4, 3]</code>. This silent broadcasting is a classic source of bugs, e.g. an MSE between predictions of shape <code>[B, 1]</code> and targets of shape <code>[B]</code>.`);

  add(1, 'PyTorch tensors', 1, 'code',
    `What is the shape of <code>y</code>?${code(`x = torch.zeros(8, 3, 10, 10)\ny = x.view(x.size(0), -1)`)}`,
    [`<code>[8, 300]</code>`, `<code>[8, 3, 100]</code>`, `<code>[2400]</code>`, `<code>[8, 30, 10]</code>`],
    `<code>-1</code> lets PyTorch infer the remaining size: \\(3\\cdot10\\cdot10=300\\). This is what <code>nn.Flatten()</code> does (it keeps the batch dimension).`);

  add(1, 'Activation functions', 1, 'concept',
    `What is the maximum value of the derivative of the logistic sigmoid \\(\\sigma(z)=1/(1+e^{-z})\\)?`,
    [`\\(\\tfrac14\\), attained at \\(z=0\\)`, `\\(1\\), attained at \\(z=0\\)`, `\\(\\tfrac12\\), attained at \\(z=0\\)`, `\\(1\\), attained as \\(z\\to\\infty\\)`],
    `\\(\\sigma'(z)=\\sigma(z)(1-\\sigma(z))\\), maximal when \\(\\sigma=\\tfrac12\\): \\(\\tfrac12\\cdot\\tfrac12=\\tfrac14\\). Multiplying many such factors during backpropagation is one cause of vanishing gradients. (For tanh, \\(\\tanh'(z)=1-\\tanh^2z\\le1\\).)`);

  // =========================== WEEK 2 ===========================
  add(2, 'Loss functions', 1, 'concept',
    `Minimising the least-squares loss \\(\\sum_i(f(x_i)-y_i)^2\\) is equivalent to maximum likelihood estimation under which assumption?`,
    [`The targets follow a Gaussian distribution with mean \\(f(x)\\) and constant variance.`,
     `The targets follow a Bernoulli distribution with parameter \\(\\text{sigmoid}(f(x))\\).`,
     `The targets follow a Poisson distribution with rate \\(\\exp(f(x))\\).`,
     `The targets follow a Gaussian distribution whose mean <i>and</i> variance are both predicted by the network.`],
    `\\(-\\log\\mathcal N(y\\mid f(x),\\sigma^2)=\\frac{(y-f(x))^2}{2\\sigma^2}+\\text{const}\\). With constant \\(\\sigma^2\\) the minimiser does not depend on it, leaving least squares. If the network also predicts the variance you get the heteroscedastic loss with an extra \\(\\log\\sigma\\) term.`);

  add(2, 'Loss functions', 1, 'concept',
    `You want to predict the <b>number of pedestrians</b> crossing a bridge in an hour (a non-negative integer). Following the maximum-likelihood recipe of Prince (2023, ch. 5), which is the most appropriate choice?`,
    [`A Poisson distribution whose rate is the exponential of the network output.`,
     `A categorical distribution with a softmax over the network outputs.`,
     `A Bernoulli distribution with a sigmoid applied to the network output.`,
     `A Gaussian distribution with the network output as its mean.`],
    `Recipe: choose a distribution defined over the domain of \\(y\\) (counts → Poisson), then make the network predict its parameters, mapping outputs to the valid range (rate \\(\\lambda>0\\) → exp), and minimise the negative log-likelihood.`);

  add(2, 'PyTorch losses', 1, 'code',
    `A network predicts 5 <b>independent</b> binary attributes (multi-label classification) from an input of shape <code>[B, 20]</code>. The ground truth <code>target</code> is a float tensor of 0s and 1s with shape <code>[B, 5]</code>. Which snippet defines the network and loss correctly?`,
    [code(`model = nn.Sequential(\n    nn.Linear(20, 64),\n    nn.ReLU(),\n    nn.Linear(64, 5)\n)\nloss = nn.BCEWithLogitsLoss()`),
     code(`model = nn.Sequential(\n    nn.Linear(20, 64),\n    nn.ReLU(),\n    nn.Linear(64, 5),\n    nn.Sigmoid()\n)\nloss = nn.BCEWithLogitsLoss()`),
     code(`model = nn.Sequential(\n    nn.Linear(20, 64),\n    nn.ReLU(),\n    nn.Linear(64, 5)\n)\nloss = nn.BCELoss()`),
     code(`model = nn.Sequential(\n    nn.Linear(20, 64),\n    nn.ReLU(),\n    nn.Linear(64, 5)\n)\nloss = nn.CrossEntropyLoss()`)],
    `<code>nn.BCEWithLogitsLoss</code> applies sigmoid + binary cross-entropy independently to each of the 5 raw logits. Adding <code>nn.Sigmoid()</code> before it applies sigmoid twice; <code>nn.BCELoss</code> expects probabilities in [0, 1] rather than raw logits; <code>nn.CrossEntropyLoss</code> assumes 5 mutually exclusive classes (softmax) and integer targets of shape <code>[B]</code>.`);

  add(2, 'PyTorch losses', 2, 'code',
    `A network for <b>binary</b> classification maps an input of shape <code>[B, 12]</code> to one output per example. <code>target</code> is a float tensor of zeros and ones. Which snippet is correct?`,
    [code(`model = nn.Sequential(nn.Linear(12, 32), nn.ReLU(), nn.Linear(32, 1))\nloss = nn.BCEWithLogitsLoss()   # target shape [B, 1]`),
     code(`model = nn.Sequential(nn.Linear(12, 32), nn.ReLU(), nn.Linear(32, 1), nn.Sigmoid())\nloss = nn.BCEWithLogitsLoss()   # target shape [B, 1]`),
     code(`model = nn.Sequential(nn.Linear(12, 32), nn.ReLU(), nn.Linear(32, 1))\nloss = nn.BCELoss()             # target shape [B, 1]`),
     code(`model = nn.Sequential(nn.Linear(12, 32), nn.ReLU(), nn.Linear(32, 1))\nloss = nn.CrossEntropyLoss()    # target shape [B, 1]`)],
    `<code>BCEWithLogitsLoss</code> = sigmoid + binary cross-entropy, applied to raw logits with a float target of the same shape. <code>BCELoss</code> expects probabilities (needs a sigmoid first); adding a sigmoid before <code>BCEWithLogitsLoss</code> applies it twice.`);

  add(2, 'PyTorch losses', 1, 'code',
    `A sequence tagger outputs raw logits <code>logits</code> of shape <code>[B, T, C]</code> (batch size <code>B</code>, sequence length <code>T</code>, <code>C</code> classes), and ground-truth class indices <code>target</code> have shape <code>[B, T]</code>. Which line computes the cross-entropy loss correctly without reshaping to 2D?`,
    [ic(`nn.CrossEntropyLoss()(logits.transpose(1, 2), target)`),
     ic(`nn.CrossEntropyLoss()(logits, target)`),
     ic(`nn.CrossEntropyLoss()(F.softmax(logits, dim=-1).transpose(1, 2), target)`),
     ic(`nn.CrossEntropyLoss()(logits, target.unsqueeze(1))`)],
    `For higher-dimensional inputs, <code>nn.CrossEntropyLoss</code> always expects the class dimension <code>C</code> in <b>position 1</b>: <code>[B, C, T]</code> against target <code>[B, T]</code>. Transposing dims 1 and 2 converts <code>[B, T, C]</code> to <code>[B, C, T]</code>. Passing <code>[B, T, C]</code> directly treats <code>T</code> as the number of classes (and crashes unless <code>T == C</code>); never apply <code>softmax</code> before <code>CrossEntropyLoss</code>.`);

  add(2, 'Training loop', 1, 'code',
    `Which of the following is a correct training step in PyTorch?`,
    [code(`optimizer.zero_grad()\nloss = criterion(model(x), y)\nloss.backward()\noptimizer.step()`),
     code(`loss = criterion(model(x), y)\noptimizer.step()\nloss.backward()\noptimizer.zero_grad()`),
     code(`optimizer.zero_grad()\nloss = criterion(model(x), y)\noptimizer.step()`),
     code(`loss = criterion(model(x), y)\nloss.backward()\noptimizer.zero_grad()\noptimizer.step()`)],
    `Clear old gradients → forward pass → <code>loss.backward()</code> computes gradients → <code>optimizer.step()</code> updates parameters. Calling <code>zero_grad()</code> between <code>backward()</code> and <code>step()</code> erases the gradients before they are used; omitting <code>backward()</code> leaves no gradients at all.`);

  add(2, 'Initialisation', 1, 'concept',
    `What happens if <b>all</b> weights and biases of a fully connected ReLU network are initialised to the same constant (e.g. zero)?`,
    [`All hidden units in a layer compute the same function and receive the same gradient, so they never become different from each other.`,
     `Training works normally because the random mini-batches break the symmetry.`,
     `The gradients explode because the variance of the activations doubles in every layer.`,
     `The network converges faster because it starts at the centre of the loss surface.`],
    `Symmetry: identical units get identical updates. Random initialisation is needed to break the symmetry (and with all-zero weights in a ReLU network the gradients are zero as well).`);

  add(2, 'Initialisation', 2, 'concept',
    `Why does He initialisation use the variance \\(\\sigma^2=2/D_{\\text{in}}\\) for layers followed by ReLU activations?`,
    [`The ReLU zeroes roughly half of the pre-activations, halving the second moment; the factor 2 compensates so the variance of the activations stays constant across layers in the forward pass.`,
     `The factor 2 accounts for the weights and the biases, which are both sampled from the same distribution.`,
     `It keeps the variance of the gradients constant in the backward pass, which requires dividing by the number of outputs of the layer.`,
     `It makes all pre-activations positive so that no ReLU unit is inactive at the start of training.`],
    `Without the compensation, the signal would shrink by a factor of 2 per layer (vanishing) — or grow if the variance is too large (exploding). Using \\(D_{\\text{out}}\\) instead stabilises the backward pass; Glorot's \\(4/(D_{\\text{in}}+D_{\\text{out}})\\) is a compromise.`);

  add(2, 'Optimisation', 1, 'concept',
    `Which statement about stochastic gradient descent (SGD) with mini-batches, compared to full-batch gradient descent, is correct?`,
    [`Each update is cheaper and uses a noisy estimate of the gradient; the noise can help escape saddle points and poor local minima.`,
     `Each update always decreases the loss on the full training set.`,
     `It computes the exact gradient but applies it to a random subset of the parameters.`,
     `It requires a smaller learning rate because the gradient is summed over more examples.`],
    `A mini-batch gradient is an unbiased but noisy estimate of the full gradient. Individual steps may increase the full loss, but the method is much cheaper per update and the noise acts as a form of (implicit) regularisation.`);

  add(2, 'Optimisation', 2, 'concept',
    `Why does the Adam optimiser apply a bias correction \\(\\tilde m=m/(1-\\beta^{t+1})\\) to its moving averages?`,
    [`The moving averages are initialised at zero and are therefore biased towards zero during the first iterations.`,
     `It prevents the learning rate from decaying to zero late in training.`,
     `It removes the noise introduced by sampling mini-batches.`,
     `It guarantees that the update has unit norm in every iteration.`],
    `With \\(m_0=0\\), the first average is \\((1-\\beta)g\\) — far too small. Dividing by \\(1-\\beta^{t+1}\\) rescales it; the correction disappears as \\(t\\) grows. Adam then normalises each parameter's step by \\(\\sqrt{\\tilde v}\\), so parameters with consistently small or large gradients move at similar speeds.`);

  add(2, 'Optimisation', 1, 'concept',
    `What is the effect of adding momentum to SGD?`,
    [`The update is a weighted combination of the current gradient and previous updates, which smooths the trajectory and reduces oscillation in narrow valleys.`,
     `Each parameter gets its own learning rate, normalised by the magnitude of its gradient.`,
     `The learning rate is decreased automatically whenever the validation loss stops improving.`,
     `The gradient is computed at a larger batch size, reducing its variance.`],
    `\\(m\\leftarrow\\beta m+(1-\\beta)g\\), \\(\\phi\\leftarrow\\phi-\\alpha m\\): an exponentially weighted average of past gradients. Per-parameter normalisation is what Adam/RMSProp add.`);

  add(2, 'Backpropagation', 1, 'concept',
    `Why does the backpropagation algorithm store the activations computed during the forward pass?`,
    [`The derivatives with respect to the weights of a layer depend on the activations feeding into that layer (and on whether each ReLU was active).`,
     `They are needed to re-run the forward pass with updated weights without recomputation.`,
     `They are used to estimate the Hessian of the loss function.`,
     `They are only needed for networks with batch normalisation.`],
    `\\(\\partial\\ell/\\partial\\boldsymbol\\Omega_k=\\frac{\\partial\\ell}{\\partial\\mathbf f_k}\\mathbf h_k^\\top\\) — the gradient of a weight is (error signal at its output) × (activation at its input). This is why training needs far more memory than inference.`);

  add(2, 'Backpropagation', 2, 'concept',
    `For a classification network with a softmax output and cross-entropy loss, what is the derivative of the loss with respect to the logits \\(\\mathbf z\\) (pre-softmax activations) for one example with one-hot target \\(\\mathbf t\\) and predicted probabilities \\(\\mathbf y=\\text{softmax}(\\mathbf z)\\)?`,
    [`\\(\\mathbf y-\\mathbf t\\)`, `\\(-\\mathbf t/\\mathbf y\\)`, `\\(\\mathbf y(1-\\mathbf y)\\)`, `\\((\\mathbf y-\\mathbf t)\\odot\\mathbf y\\odot(1-\\mathbf y)\\)`],
    `The softmax Jacobian and the \\(-t/y\\) from the log cancel neatly, leaving \\(\\delta=\\mathbf y-\\mathbf t\\) (Week 1 exercise i). The same simple form appears for a linear output with squared error, and a sigmoid output with binary cross-entropy.`);

  add(2, 'Autograd', 2, 'concept',
    `You want to check a gradient computed by backpropagation numerically. Which finite-difference estimate of \\(f'(x)\\) is the most accurate for small \\(h\\)?`,
    [`\\(\\dfrac{f(x+h)-f(x-h)}{2h}\\)`, `\\(\\dfrac{f(x+h)-f(x)}{2h}\\)`, `\\(\\dfrac{f(x+h)-f(x-h)}{h}\\)`, `\\(\\dfrac{f(x+h)+f(x-h)}{2h}\\)`],
    `The central difference has error \\(O(h^2)\\); the one-sided \\((f(x+h)-f(x))/h\\) has error \\(O(h)\\). The other options are off by a factor of 2 or are not difference quotients at all.`);

  add(2, 'Autograd', 1, 'concept',
    `What is the purpose of the <code>with torch.no_grad():</code> block that is typically wrapped around validation code?`,
    [`It disables the construction of the computation graph, saving memory and time when no gradients are needed.`,
     `It switches dropout and batch-norm layers to evaluation behaviour.`,
     `It resets all accumulated gradients to zero.`,
     `It freezes the model weights so that <code>optimizer.step()</code> has no effect afterwards.`],
    `<code>torch.no_grad()</code> only turns off gradient tracking. Changing layer behaviour is done by <code>model.eval()</code>; zeroing gradients by <code>optimizer.zero_grad()</code>. You normally want both <code>model.eval()</code> and <code>no_grad()</code> for evaluation.`);

  add(2, 'Loss functions', 2, 'code',
    `A network takes inputs of shape <code>[B, 8]</code> and must parametrise the mean and standard deviation of a Gaussian over a scalar target (shape <code>[B]</code>). Recall \\(-\\log p(t\\mid\\mu,\\sigma)=\\log\\sigma+\\frac12\\big(\\frac{t-\\mu}{\\sigma}\\big)^2+\\text{const}\\). Assume <code>F</code> is <code>torch.nn.functional</code>. Which snippet implements this correctly?`,
    [code(`model = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 2))\ndef loss(y, target):\n    mu, sigma = y[:, 0], F.softplus(y[:, 1])\n    return (torch.log(sigma) + 0.5*((target - mu)/sigma)**2).mean()`),
     code(`model = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 2))\ndef loss(y, target):\n    mu, sigma = y[:, 0], y[:, 1]\n    return (torch.log(sigma) + 0.5*((target - mu)/sigma)**2).mean()`),
     code(`model = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 2), nn.Softmax(dim=1))\ndef loss(y, target):\n    mu, sigma = y[:, 0], y[:, 1]\n    return (torch.log(sigma) + 0.5*((target - mu)/sigma)**2).mean()`),
     code(`model = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 1))\ndef loss(y, target):\n    return ((y[:, 0] - target)**2).mean()`)],
    `The network needs two outputs, and the standard deviation must be made positive (softplus or exp) — but the mean must stay unconstrained. Using a raw output as σ can be negative (log of a negative number); a softmax would force μ into (0,1) and couple μ and σ; a single output with MSE assumes a fixed variance.`);

  add(2, 'Softmax & cross-entropy', 2, 'concept',
    `A constant \\(c\\) is added to <b>all</b> logits of a classifier before the softmax. What happens to the predicted class probabilities?`,
    [`They do not change.`, `They are all multiplied by \\(e^c\\).`, `They become more uniform if \\(c>0\\) and more peaked if \\(c<0\\).`, `They are all shifted by \\(c\\) and then renormalised, changing their ratios.`],
    `\\(\\frac{e^{z_i+c}}{\\sum_je^{z_j+c}}=\\frac{e^ce^{z_i}}{e^c\\sum_je^{z_j}}\\). Softmax is invariant to shifts; it is <i>scaling</i> the logits (temperature) that changes the sharpness.`);

  add(2, 'Optimisation', 2, 'concept',
    `During training the loss first decreases, then suddenly becomes <code>nan</code>. Which change is most likely to fix this?`,
    [`Decrease the learning rate (and/or clip the gradients).`, `Increase the batch size while keeping everything else unchanged.`, `Remove the call to <code>optimizer.zero_grad()</code>.`, `Train for more epochs.`],
    `A diverging loss typically means the steps are too large, so the parameters overshoot and the activations/gradients explode. A smaller learning rate or gradient clipping is the standard remedy; not zeroing gradients would make it worse.`);

  // =========================== WEEK 3 ===========================
  add(3, 'Bias–variance', 1, 'concept',
    `In the classical bias–variance trade-off, what happens when the capacity of a model is increased (staying in the under-parameterised regime)?`,
    [`The bias decreases and the variance increases.`, `The bias increases and the variance decreases.`, `Both the bias and the variance decrease.`, `The noise term decreases while the bias and variance stay constant.`],
    `A more flexible model can fit the true function better (lower bias) but also fits the particular noisy training sample more closely (higher variance). The noise is irreducible.`);

  add(3, 'Bias–variance', 1, 'concept',
    `The expected test error of a regression model can be decomposed into three terms. Which term can <b>not</b> be reduced by collecting more training data or changing the model?`,
    [`Noise`, `Variance`, `Bias`, `All three can be reduced to zero with enough data`],
    `Noise is inherent randomness in the data-generating process (the same input can give different outputs). Variance shrinks with more data; bias shrinks with a more flexible model.`);

  add(3, 'Bias–variance', 2, 'concept',
    `What does the <b>double descent</b> phenomenon describe?`,
    [`As model capacity grows, the test error first decreases, then increases near the point where the model can just fit the training data, and then decreases again in the over-parameterised regime.`,
     `The training loss decreases in two phases, separated by a plateau caused by a saddle point.`,
     `The test error decreases when the learning rate is reduced twice during training.`,
     `Both the bias and the variance decrease monotonically as capacity increases.`],
    `The second descent happens for models with far more parameters than data points; among the many solutions that interpolate the training data, training tends to find smooth ones (implicit regularisation).`);

  add(3, 'Generalisation', 1, 'concept',
    `During training you observe that the training loss keeps decreasing while the validation loss starts to increase. What is happening, and what is a reasonable response?`,
    [`The model is overfitting; use early stopping or stronger regularisation (e.g. dropout, weight decay, data augmentation).`,
     `The model is underfitting; increase the number of hidden units and train longer.`,
     `The learning rate is too high; the optimiser is diverging on the training set.`,
     `The validation set is too large; move validation data into the training set.`],
    `A growing gap between training and validation loss is the signature of overfitting. Underfitting would show both losses high; divergence would show the <i>training</i> loss increasing.`);

  add(3, 'Generalisation', 1, 'concept',
    `You compare several architectures and learning rates. How should the data be used?`,
    [`Fit weights on the training set, choose hyperparameters on the validation set, and report final performance once on the test set.`,
     `Fit weights on the training set and choose hyperparameters on the test set, since it is the most reliable estimate.`,
     `Fit weights and hyperparameters on the union of all data to make the best use of it.`,
     `Fit weights on the validation set and hyperparameters on the training set.`],
    `If hyperparameters are tuned on the test set, the test error becomes an optimistically biased estimate of generalisation.`);

  add(3, 'Regularisation', 1, 'concept',
    `Which statement about L2 regularisation (adding \\(\\frac\\lambda2\\sum\\phi^2\\) to the loss) is correct?`,
    [`It encourages small weights, giving smoother functions, and corresponds to placing a zero-mean Gaussian prior on the weights.`,
     `It forces many weights to be exactly zero, giving sparse networks.`,
     `It randomly sets a fraction \\(\\lambda\\) of the weights to zero in every iteration.`,
     `It always reduces the training loss compared to the unregularised model.`],
    `L2 = weight decay = MAP estimation with a Gaussian prior. Exact sparsity is associated with L1. Regularisation typically <i>increases</i> the training loss but can reduce the test loss.`);

  add(3, 'Dropout', 1, 'code',
    `What is printed by the following PyTorch snippet?${code(`drop = nn.Dropout(p=0.5)\nx = torch.ones(4)\ndrop.eval()\nprint(drop(x))`)}`,
    [`<code>tensor([1., 1., 1., 1.])</code>`,
     `<code>tensor([0.5000, 0.5000, 0.5000, 0.5000])</code>`,
     `<code>tensor([2., 2., 2., 2.])</code>`,
     `A random tensor with roughly half <code>0.</code> and half <code>2.</code>`],
    `After calling <code>drop.eval()</code>, inverted dropout acts as the identity function — it neither zeroes elements nor rescales them. During training (<code>drop.train()</code>), surviving entries are scaled by \\(1/(1-p)=2\\) so that no rescaling is needed at evaluation time.`);

  add(3, 'Dropout', 2, 'concept',
    `Which interpretation of dropout is given in Prince (2023, ch. 9)?`,
    [`It makes the network less dependent on any single hidden unit and can be seen as approximately training and averaging an ensemble of sub-networks.`,
     `It reduces the number of parameters of the final model by permanently deleting units.`,
     `It normalises the activations so that they have zero mean and unit variance.`,
     `It is a form of data augmentation applied only to the labels.`],
    `Each mini-batch trains a different random sub-network (all sharing weights). At test time all units are used, which approximates averaging the predictions of these sub-networks.`);

  add(3, 'Regularisation', 1, 'concept',
    `Which of the following is <b>not</b> a regularisation technique?`,
    [`Increasing the number of hidden units per layer`, `Early stopping`, `Data augmentation`, `Ensembling several independently trained models`],
    `Adding hidden units increases capacity. Early stopping, augmentation, ensembling, dropout, weight decay and adding noise all aim to reduce the gap between training and test performance.`);

  add(3, 'Residual networks', 1, 'code',
    `Consider the layer below, which implements a residual connection.${code(`class Layer(nn.Module):\n    def __init__(self, d_in, d_out):\n        super().__init__()\n        self.network = nn.Sequential(nn.Linear(d_in, d_out), nn.ReLU())\n    def forward(self, x):\n        return x + self.network(x)`)}Which statement is correct?`,
    [`The addition only works if <code>d_in == d_out</code> (the shapes of <code>x</code> and <code>self.network(x)</code> must match).`,
     `The layer doubles the dimensionality of its input, because the input is concatenated with the output.`,
     `The layer has no learnable parameters, because the identity path bypasses the linear layer.`,
     `Gradients cannot flow through the identity path, so only <code>self.network</code> receives a gradient.`],
    `\\(\\mathbf h_{k+1}=\\mathbf h_k+f(\\mathbf h_k)\\) requires both terms to have the same shape. When the dimension must change, a (1×1 conv / linear) projection is applied on the skip path. Concatenation (<code>torch.cat</code>) would be a DenseNet-style connection, not a residual one.`);

  add(3, 'Residual networks', 1, 'concept',
    `What is the main reason residual connections make very deep networks easier to train?`,
    [`The identity paths give gradients a direct route to early layers, so the loss surface is smoother and gradients do not "shatter" or vanish with depth.`,
     `They reduce the number of parameters by sharing weights between consecutive layers.`,
     `They guarantee that every layer computes a linear function of its input.`,
     `They remove the need for non-linear activation functions.`],
    `Since \\(\\partial\\mathbf h_{k+1}/\\partial\\mathbf h_k=\\mathbf I+\\partial f/\\partial\\mathbf h_k\\), every layer contributes directly to the output. In plain deep networks the gradients become uncorrelated between nearby inputs ("shattered gradients").`);

  add(3, 'Residual networks', 2, 'concept',
    `In a residual network with He-initialised blocks, each block adds the output of its residual branch to its input. Why is batch normalisation (or rescaling) needed for stable forward propagation?`,
    [`Each addition roughly doubles the variance of the activations, so it would grow exponentially with the number of blocks.`,
     `Each addition halves the variance of the activations, so the signal would vanish.`,
     `The skip connections make the gradients exactly zero at initialisation.`,
     `He initialisation cannot be used with ReLU activations.`],
    `With He initialisation the residual branch preserves the variance of its input; adding it to the input sums two (roughly independent) signals of equal variance → variance doubles per block. Batch norm (or multiplying by \\(1/\\sqrt2\\)) compensates.`);

  add(3, 'Batch normalisation', 1, 'concept',
    `How does batch normalisation behave at <b>test</b> time in PyTorch (<code>model.eval()</code>)?`,
    [`It normalises using running estimates of the mean and variance collected during training, so the output for an example does not depend on the other examples in the batch.`,
     `It normalises using the mean and variance of the current test batch.`,
     `It is skipped completely and acts as the identity function.`,
     `It normalises each example separately over its own features.`],
    `During training the statistics are computed over the batch (and spatial positions, for conv layers), and moving averages are stored. At test time those stored statistics are used. Normalising each example over its features describes <i>layer</i> normalisation.`);

  add(3, 'Batch normalisation', 2, 'concept',
    `For an activation tensor of shape <code>[B, C, H, W]</code>, over which dimensions does <code>nn.BatchNorm2d</code> compute its mean and variance during training?`,
    [`Over <code>B</code>, <code>H</code> and <code>W</code> — one mean and variance per channel.`,
     `Over <code>B</code> only — one mean and variance per channel and pixel position.`,
     `Over <code>C</code>, <code>H</code> and <code>W</code> — one mean and variance per example.`,
     `Over all four dimensions — a single mean and variance.`],
    `Batch norm for convolutions shares statistics across the batch and all spatial positions, giving \\(C\\) means/variances and \\(2C\\) learnable parameters. Option 3 describes layer normalisation.`);

  add(3, 'Transfer learning', 1, 'code',
    `You want to use a ResNet pre-trained on ImageNet as a <b>fixed feature extractor</b> for a new dataset with 101 classes, training only a new classification layer. Which snippet does this?`,
    [code(`for p in model.parameters():\n    p.requires_grad = False\nmodel.fc = nn.Linear(model.fc.in_features, 101)\noptimizer = torch.optim.Adam(model.fc.parameters())`),
     code(`model.fc = nn.Linear(model.fc.in_features, 101)\nfor p in model.parameters():\n    p.requires_grad = False\noptimizer = torch.optim.Adam(model.fc.parameters())`),
     code(`for p in model.fc.parameters():\n    p.requires_grad = False\noptimizer = torch.optim.Adam(model.parameters())`),
     code(`model.fc = nn.Linear(1000, 101)\noptimizer = torch.optim.Adam(model.parameters())`)],
    `Freeze the pre-trained weights first, then replace the head: a newly created layer has <code>requires_grad=True</code> by default. Freezing after replacing also freezes the new head; option 3 freezes only the head; option 4 has the wrong input size (the head takes the feature dimension, not 1000) and fine-tunes everything.`);

  add(3, 'Regularisation', 2, 'concept',
    `Which statement about <b>implicit regularisation</b> (Prince 2023, ch. 9) is correct?`,
    [`Gradient descent with a finite step size and SGD themselves bias the solution, e.g. towards regions where gradients are small and consistent across batches, even without an explicit penalty term.`,
     `It refers to adding an L2 penalty whose coefficient is chosen automatically by the optimiser.`,
     `It only occurs when dropout is used together with batch normalisation.`,
     `It means that over-parameterised models cannot fit random labels.`],
    `The discrete steps of GD and the noise of SGD can be shown to add effective penalty terms to the loss. This helps explain why larger learning rates and smaller batches often generalise better.`);

  // =========================== WEEK 4 ===========================
  add(4, 'CNN design', 1, 'code',
    `Consider constructing a CNN that classifies images of shape <code>[B, 3, 32, 32]</code> into 10 classes using one convolutional layer with 16 kernels of size 3×3 (padding 1), ReLU, 2×2 max pooling and a linear layer. Which snippet implements such a network correctly?`,
    [code(`nn.Sequential(\n    nn.Conv2d(3, 16, kernel_size=3, padding=1),\n    nn.ReLU(),\n    nn.MaxPool2d(2),\n    nn.Flatten(),\n    nn.Linear(16 * 16 * 16, 10),\n)`),
     code(`nn.Sequential(\n    nn.Conv2d(3, 16, kernel_size=3, padding=1),\n    nn.ReLU(),\n    nn.MaxPool2d(2),\n    nn.Flatten(),\n    nn.Linear(16 * 32 * 32, 10),\n)`),
     code(`nn.Sequential(\n    nn.Conv2d(3, 16, kernel_size=3, padding=1),\n    nn.ReLU(),\n    nn.MaxPool2d(2),\n    nn.Linear(16 * 16 * 16, 10),\n)`),
     code(`nn.Sequential(\n    nn.Conv2d(32, 16, kernel_size=3, padding=1),\n    nn.ReLU(),\n    nn.MaxPool2d(2),\n    nn.Flatten(),\n    nn.Linear(16 * 16 * 16, 10),\n)`)],
    `The conv keeps 32×32 (padding 1 with a 3×3 kernel) and outputs 16 channels; pooling halves to 16×16. Flatten gives \\(16\\cdot16\\cdot16=4096\\) features. The first argument of <code>Conv2d</code> is the number of input <i>channels</i> (3), and a <code>Flatten</code> is needed before the linear layer.`);

  add(4, 'CNN theory', 1, 'concept',
    `Which property does a convolutional layer (stride 1) have with respect to translations of its input?`,
    [`Equivariance: translating the input translates the output feature map by the same amount.`,
     `Invariance: translating the input leaves the output feature map unchanged.`,
     `Neither: the output changes in an unpredictable way.`,
     `Equivariance to translations <i>and</i> rotations of the input.`],
    `The same kernel is applied at every position, so \\(f[t[\\mathbf x]]=t[f[\\mathbf x]]\\). (Approximate) <i>invariance</i> is obtained later by pooling / global averaging. Standard convolutions are not rotation-equivariant.`);

  add(4, 'CNN theory', 1, 'concept',
    `Why are convolutional layers preferred over fully connected layers for image inputs?`,
    [`Weights are shared across positions and each unit only looks at a local neighbourhood, giving far fewer parameters and a useful inductive bias.`,
     `Convolutional layers can represent functions that fully connected layers cannot.`,
     `Convolutional layers do not require activation functions.`,
     `Convolutional layers have more parameters and therefore fit the training data better.`],
    `A convolutional layer is a special case of a fully connected layer (most weights zero, the rest tied). It is the restriction — locality and parameter sharing — that helps generalisation.`);

  add(4, 'CNN theory', 1, 'concept',
    `What does a convolution with kernel size 1×1 do?`,
    [`It computes, at every pixel, a linear combination of the input channels — typically used to change the number of channels.`,
     `It leaves the input unchanged, since each kernel covers only one pixel.`,
     `It averages each channel over all spatial positions.`,
     `It doubles the spatial resolution of the feature map.`],
    `A 1×1 convolution is a fully connected layer applied independently to the channel vector at each position: \\(C_{in}\\cdot C_{out}\\) weights (+ biases).`);

  add(4, 'Conv output size', 1, 'calc',
    `A convolutional layer has an odd kernel size \\(K\\), stride 1 and dilation 1. Which zero padding \\(P\\) (on each side) keeps the output the same spatial size as the input ("same" padding)?`,
    [`\\(P=(K-1)/2\\)`, `\\(P=K/2+1\\)`, `\\(P=K-1\\)`, `\\(P=K\\)`],
    `Output size \\(N+2P-K+1=N\\Rightarrow P=(K-1)/2\\): 1 for 3×3, 2 for 5×5, 3 for 7×7.`);

  add(4, 'CNN theory', 2, 'concept',
    `What is the main benefit of a <b>dilated</b> convolution compared to a standard convolution with the same kernel size?`,
    [`It has a larger receptive field with the same number of weights.`,
     `It has more weights with the same receptive field.`,
     `It increases the spatial resolution of the output.`,
     `It makes the layer invariant to the scale of the input.`],
    `Dilation intersperses zeros between the kernel weights: a 3-tap kernel with dilation 2 spans 5 positions (\\(K_{\\text{eff}}=D(K-1)+1\\)) while still having 3 weights.`);

  add(4, 'Conv parameters', 1, 'code',
    `What is the shape of the weight tensor of ${ic('nn.Conv2d(in_channels=3, out_channels=8, kernel_size=5)')}?`,
    [`<code>[8, 3, 5, 5]</code>`, `<code>[3, 8, 5, 5]</code>`, `<code>[5, 5, 3, 8]</code>`, `<code>[8, 5, 5]</code>`],
    `<code>[out_channels, in_channels, kernel_height, kernel_width]</code>: each of the 8 kernels spans all 3 input channels. That is \\(8\\cdot3\\cdot25=600\\) weights plus 8 biases.`);

  add(4, 'Conv parameters', 2, 'calc',
    `A convolutional layer with 3×3 kernels, 16 input channels and 32 output channels is applied first to a 32×32 image and then to a 64×64 image. How do the number of parameters and the number of output activations change?`,
    [`The number of parameters is unchanged; the number of activations grows by a factor of 4.`,
     `Both the parameters and the activations grow by a factor of 4.`,
     `The number of parameters grows by a factor of 4; the number of activations is unchanged.`,
     `Both are unchanged.`],
    `Parameters depend only on kernel size and channel counts (\\((3\\cdot3\\cdot16+1)\\cdot32\\)). The feature maps scale with the image area: \\(2\\times\\) per side → \\(4\\times\\) activations (and compute/memory).`);

  add(4, 'CNN design', 2, 'concept',
    `A typical image-classification CNN repeatedly halves the spatial resolution while increasing the number of channels. Which of the following does <b>not</b> reduce the spatial resolution of a feature map?`,
    [`A 3×3 convolution with stride 1 and padding 1`, `A 2×2 max pooling layer with stride 2`, `A 3×3 convolution with stride 2 and padding 1`, `A 3×3 convolution with stride 1 and no padding`],
    `Stride 1 with "same" padding preserves the size. Pooling with stride 2 and strided convolutions halve it; a valid 3×3 convolution shrinks each side by 2.`);

  add(4, 'CNN design', 1, 'code',
    `A model starts with ${ic('nn.Conv2d(1, 8, kernel_size=3)')}. Which input tensor shape can be passed to it for a batch of 16 grey-scale images of size 28×28?`,
    [`<code>[16, 1, 28, 28]</code>`, `<code>[16, 28, 28]</code>`, `<code>[16, 28, 28, 1]</code>`, `<code>[16, 784]</code>`],
    `PyTorch convolutions expect <code>[B, C, H, W]</code> (channels first). <code>[16, 28, 28]</code> would be interpreted as an unbatched image with 16 channels and fails; a flattened <code>[16, 784]</code> tensor is what a fully connected network would take.`);

  add(4, 'Transfer learning', 1, 'concept',
    `In the transfer-learning exercise (Caltech101), a network pre-trained on ImageNet reaches a much higher accuracy than the same kind of network trained from scratch. Why?`,
    [`The early layers have already learned generic visual features (edges, textures, parts) from a large dataset, which transfer to the new, small dataset.`,
     `The pre-trained network has seen the Caltech101 test images during pre-training.`,
     `Pre-trained networks have fewer parameters and therefore overfit less.`,
     `Pre-training removes the need for a classification layer.`],
    `Transfer learning re-uses representations learned on a large related dataset; only the final layer(s) need to be learned (or the whole network is fine-tuned with a small learning rate).`);

  add(4, 'Pooling', 2, 'concept',
    `A network ends with <b>global average pooling</b> over a feature map of shape <code>[B, 512, 7, 7]</code> followed by a linear classifier. What is the input dimension of that linear layer, and what is one advantage over flattening?`,
    [`512; the classifier becomes independent of the spatial size of the input image.`,
     `25088; the classifier has more parameters and hence more capacity.`,
     `49; the classifier ignores the channel dimension.`,
     `512; the classifier becomes equivariant to translations.`],
    `Averaging over the 7×7 positions leaves one number per channel → 512 features, regardless of image size (flattening would give \\(512\\cdot49=25088\\)). The result is (approximately) translation <i>invariant</i>.`);

  // =========================== WEEK 5 ===========================
  add(5, 'RNN theory', 1, 'concept',
    `Why are vanilla RNNs hard to train on long sequences?`,
    [`Backpropagation through time multiplies by the same recurrent weight matrix (and activation derivatives) at every step, so gradients tend to vanish or explode.`,
     `The number of parameters grows linearly with the sequence length, causing overfitting.`,
     `They cannot process sequences of different lengths.`,
     `The hidden state is reset to zero at every time step.`],
    `\\(\\partial\\mathbf h_T/\\partial\\mathbf h_t\\) is a product of \\(T-t\\) Jacobians. If their norms are consistently below (above) 1 the gradient vanishes (explodes). The parameters are shared across time, so their number is independent of the length.`);

  add(5, 'LSTM cell', 1, 'concept',
    `How does the LSTM mitigate the vanishing-gradient problem of vanilla RNNs?`,
    [`The cell state is updated additively, \\(\\mathbf c_t=\\mathbf f_t\\odot\\mathbf c_{t-1}+\\mathbf i_t\\odot\\mathbf g_t\\), so gradients can flow through time largely unchanged when the forget gate is close to 1.`,
     `It replaces the tanh non-linearity with ReLU everywhere.`,
     `It clips the gradients to a maximum norm inside the cell.`,
     `It processes the sequence in both directions simultaneously.`],
    `The cell state acts like a conveyor belt (compare residual connections). Gradient clipping is a separate trick that addresses <i>exploding</i> gradients.`);

  add(5, 'LSTM cell', 1, 'concept',
    `Which activation functions are used in a standard LSTM cell?`,
    [`Sigmoid for the input, forget and output gates; tanh for the candidate cell update (and for squashing the cell state in the output).`,
     `Tanh for the gates; sigmoid for the candidate cell update.`,
     `ReLU for the gates; softmax for the candidate cell update.`,
     `Softmax across the three gates so that they sum to one.`],
    `Gates must lie in (0, 1) to act as soft switches → sigmoid. The candidate values lie in (−1, 1) → tanh. \\(\\mathbf h_t=\\mathbf o_t\\odot\\tanh(\\mathbf c_t)\\).`);

  add(5, 'PyTorch RNNs', 1, 'code',
    `We want a <b>2-layer</b> unidirectional LSTM that classifies batches of sequences of shape <code>[B, T, 20]</code> into 4 classes (many-to-one), returning logits of shape <code>[B, 4]</code> from the <b>top layer's</b> final hidden state. Which snippet is correct?`,
    [code(`class Model(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.lstm = nn.LSTM(20, 64, num_layers=2, batch_first=True)\n        self.linear = nn.Linear(64, 4)\n    def forward(self, x):\n        _, (h_n, c_n) = self.lstm(x)\n        return self.linear(h_n[-1])`),
     code(`class Model(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.lstm = nn.LSTM(20, 64, num_layers=2, batch_first=True)\n        self.linear = nn.Linear(64, 4)\n    def forward(self, x):\n        _, (h_n, c_n) = self.lstm(x)\n        return self.linear(h_n[0])`),
     code(`class Model(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.lstm = nn.LSTM(20, 64, num_layers=2, batch_first=True)\n        self.linear = nn.Linear(64, 4)\n    def forward(self, x):\n        _, (h_n, c_n) = self.lstm(x)\n        return self.linear(h_n)`),
     code(`class Model(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.lstm = nn.LSTM(20, 64, num_layers=2, batch_first=True)\n        self.linear = nn.Linear(64, 4)\n    def forward(self, x):\n        _, (h_n, c_n) = self.lstm(x)\n        return self.linear(c_n[-1])`)],
    `<code>h_n</code> always has shape <code>[num_layers, B, H] = [2, B, 64]</code> regardless of <code>batch_first</code>. Index <code>-1</code> selects the top layer's final hidden state of shape <code>[B, 64]</code>, which <code>self.linear</code> maps to <code>[B, 4]</code>. <code>h_n[0]</code> is layer 1; passing <code>h_n</code> directly returns <code>[2, B, 4]</code>; <code>c_n[-1]</code> is the cell state rather than the hidden state.`);

  add(5, 'PyTorch RNNs', 2, 'code',
    `For a <b>single-layer, unidirectional</b> LSTM with default arguments, <code>z, (h_n, c_n) = lstm(x)</code> where <code>x</code> has shape <code>[T, B, input_size]</code>. Which expression is <code>True</code>?`,
    [`<code>torch.equal(z[-1], h_n[0])</code>`, `<code>torch.equal(z[0], h_n[0])</code>`, `<code>torch.equal(z[-1], c_n[0])</code>`, `<code>torch.equal(z[:, -1], h_n[0])</code>`],
    `<code>z</code> stacks the hidden states \\(\\mathbf h_1,\\dots,\\mathbf h_T\\); <code>h_n</code> is the final hidden state \\(\\mathbf h_T\\) with a leading layer dimension. So <code>z[-1] == h_n[0]</code> (both <code>[B, H]</code>). The cell state \\(\\mathbf c_T\\) is different from \\(\\mathbf h_T=\\mathbf o_T\\odot\\tanh(\\mathbf c_T)\\).`);

  add(5, 'RNN theory', 1, 'concept',
    `An RNN language model with vocabulary size \\(V\\) is trained on sequences of length 20 and then applied to a sequence of length 200. What happens to the number of parameters?`,
    [`It stays the same, because the same weights are applied at every time step.`,
     `It grows by a factor of 10, because each time step has its own weights.`,
     `It grows by a factor of 100, because every pair of time steps interacts.`,
     `The model cannot be applied, because its input size is fixed to 20 tokens.`],
    `Parameter sharing across time is the defining property of RNNs — it lets them process sequences of arbitrary length (whether they <i>extrapolate</i> well is a different question, cf. Exercise g).`);

  add(5, 'RNN theory', 1, 'concept',
    `Which technique directly addresses <b>exploding</b> gradients in RNN training?`,
    [`Gradient clipping: rescaling the gradient when its norm exceeds a threshold.`, `Using a sigmoid instead of a tanh activation.`, `Increasing the learning rate.`, `One-hot encoding the inputs.`],
    `Clipping bounds the step size without changing the direction (e.g. <code>torch.nn.utils.clip_grad_norm_</code>). Vanishing gradients need architectural solutions (LSTM/GRU, residual connections, attention).`);

  add(5, 'RNN theory', 2, 'concept',
    `How does a GRU differ from an LSTM?`,
    [`A GRU has two gates (reset and update) and no separate cell state, so it has fewer parameters.`,
     `A GRU has four gates and two cell states, so it has more parameters.`,
     `A GRU has no gates; it is another name for a vanilla RNN with ReLU activation.`,
     `A GRU can only be used in bidirectional models.`],
    `GRU: 3 weight blocks (reset gate, update gate, candidate) vs. the LSTM's 4 (input, forget, output gates + candidate) → about ¾ of the parameters for the same hidden size.`);

  add(5, 'Sequence models', 1, 'code',
    `An RNN outputs logits for each time step of one sequence, with shape <code>[T, V]</code> (sequence length T, vocabulary size V). The targets are the correct next-token indices. Which call computes the average cross-entropy over the sequence?`,
    [`<code>nn.CrossEntropyLoss()(logits, targets)</code> with <code>targets</code> of shape <code>[T]</code> (integer indices)`,
     `<code>nn.CrossEntropyLoss()(logits, targets)</code> with <code>targets</code> of shape <code>[T, 1]</code> (float values)`,
     `<code>nn.CrossEntropyLoss()(logits.argmax(dim=1), targets)</code> with <code>targets</code> of shape <code>[T]</code>`,
     `<code>nn.MSELoss()(logits, targets)</code> with <code>targets</code> of shape <code>[T]</code>`],
    `Each time step is treated as one classification example: logits <code>[N, C]</code> = <code>[T, V]</code> and targets <code>[N]</code> = <code>[T]</code>. Taking an argmax first destroys the gradient (and the shape).`);

  add(5, 'Sequence models', 2, 'concept',
    `Why can a <b>bidirectional</b> RNN not be used directly as an autoregressive language model that generates text one token at a time?`,
    [`Its hidden state at position \\(t\\) depends on future tokens, which are not available during generation (and would leak the answer during training).`,
     `It has twice as many parameters, which always leads to overfitting.`,
     `Its output dimension is twice the hidden size, which is incompatible with a softmax layer.`,
     `Bidirectional RNNs cannot be trained with backpropagation through time.`],
    `An autoregressive model factorises \\(p(\\mathbf x)=\\prod_tp(x_t\\mid x_{\lt t})\\); each prediction may only use the past. Bidirectional models (like BERT) are suited for encoding/classifying complete sequences.`);

  add(5, 'Embeddings', 1, 'concept',
    `What is the main advantage of learned embeddings over one-hot encodings for representing words from a large vocabulary?`,
    [`They are low-dimensional dense vectors in which similar words can have similar representations.`,
     `They do not need to be learned and therefore add no parameters.`,
     `They make all words orthogonal to each other, which simplifies learning.`,
     `They remove the need to tokenise the text.`],
    `One-hot vectors are \\(V\\)-dimensional, sparse and all equally far apart. An embedding matrix (\\(V\\times D\\)) maps each token to a dense \\(D\\)-dimensional vector; multiplying a one-hot vector by this matrix is the same as a table lookup.`);

  // =========================== WEEK 6 ===========================
  add(6, 'Attention theory', 1, 'concept',
    `Why are the dot products divided by \\(\\sqrt{d}\\) in scaled dot-product attention?`,
    [`Dot products grow in magnitude with the dimension; without scaling, the softmax saturates (one weight ≈ 1) and its gradients become very small.`,
     `It makes the attention weights in each row sum to one.`,
     `It makes the attention mechanism aware of the order of the tokens.`,
     `It reduces the computational complexity from quadratic to linear in the sequence length.`],
    `For random vectors with unit-variance components the dot product has variance \\(d\\). Dividing by \\(\\sqrt d\\) keeps the logits at unit scale. Normalisation to one is done by the softmax itself.`);

  add(6, 'Attention theory', 1, 'concept',
    `Why do transformers need positional encodings?`,
    [`Self-attention is equivariant to permutations of the input tokens, so without them the model has no information about word order.`,
     `They prevent tokens from attending to future positions.`,
     `They reduce the dimensionality of the token embeddings.`,
     `They are needed to make the attention weights sum to one.`],
    `Permuting the inputs of a self-attention layer just permutes its outputs. Positional encodings (learned or sinusoidal, added to the embeddings) break this symmetry. Blocking attention to the future is the job of the causal mask.`);

  add(6, 'Attention theory', 1, 'code',
    `In an encoder–decoder transformer, the decoder has hidden states <code>dec</code> of shape <code>[B, T_dec, d]</code> and the encoder has outputs <code>enc</code> of shape <code>[B, T_enc, d]</code>. Which snippet implements scaled <b>cross-attention</b> returning shape <code>[B, T_dec, d]</code>?`,
    [code(`Q = W_q(dec)\nK = W_k(enc)\nV = W_v(enc)\nscores = (Q @ K.transpose(-2, -1)) / (d ** 0.5)\nout = F.softmax(scores, dim=-1) @ V`),
     code(`Q = W_q(enc)\nK = W_k(dec)\nV = W_v(dec)\nscores = (Q @ K.transpose(-2, -1)) / (d ** 0.5)\nout = F.softmax(scores, dim=-1) @ V`),
     code(`Q = W_q(dec)\nK = W_k(enc)\nV = W_v(enc)\nscores = (Q @ K.transpose(-2, -1)) / (d ** 0.5)\nout = F.softmax(scores, dim=-2) @ V`),
     code(`Q = W_q(dec)\nK = W_k(enc)\nV = W_v(enc)\nscores = (Q @ K) / (d ** 0.5)\nout = F.softmax(scores, dim=-1) @ V`)],
    `In cross-attention, <b>queries</b> come from the decoder (<code>[B, T_dec, d]</code>) while <b>keys and values</b> come from the encoder (<code>[B, T_enc, d]</code>). Then <code>scores = Q @ Kᵀ</code> has shape <code>[B, T_dec, T_enc]</code>, softmax over <code>dim=-1</code> normalises across encoder keys for each decoder query, and multiplying by <code>V</code> returns <code>[B, T_dec, d]</code>. Swapping <code>dec</code> and <code>enc</code> returns <code>[B, T_enc, d]</code>; <code>dim=-2</code> normalises over queries; omitting <code>transpose(-2, -1)</code> fails unless <code>T_enc == d</code>.`);

  add(6, 'Language models', 1, 'concept',
    `What is the key difference between BERT-style and GPT-style transformers?`,
    [`BERT is an encoder trained with masked language modelling and attends in both directions; GPT is a decoder trained autoregressively with causal (masked) self-attention.`,
     `BERT is trained autoregressively to predict the next token; GPT is trained to reconstruct randomly masked tokens.`,
     `BERT uses recurrent layers, whereas GPT uses only attention.`,
     `BERT has no positional encodings, whereas GPT does.`],
    `Encoder models produce contextual representations for classification/retrieval tasks; decoder models define \\(p(\\mathbf x)=\\prod_tp(x_t\\mid x_{\lt t})\\) and can generate text.`);

  add(6, 'Temperature', 1, 'concept',
    `Tokens are sampled from \\(\\text{softmax}(\\mathbf z/\\tau)\\). What happens in the limits \\(\\tau\\to0\\) and \\(\\tau\\to\\infty\\)?`,
    [`\\(\\tau\\to0\\): all probability goes to the largest logit (greedy/argmax); \\(\\tau\\to\\infty\\): the distribution becomes uniform.`,
     `\\(\\tau\\to0\\): the distribution becomes uniform; \\(\\tau\\to\\infty\\): all probability goes to the largest logit.`,
     `In both limits the distribution becomes uniform.`,
     `The temperature only rescales the logits and has no effect on the probabilities.`],
    `Dividing by a small \\(\\tau\\) amplifies differences between logits (sharp, deterministic); a large \\(\\tau\\) shrinks them (flat, random). The same holds for the attention weights in Exercise 5 of the transformer notebook.`);

  add(6, 'Language models', 2, 'concept',
    `When training an autoregressive language model, the input sequence is shifted one position to the right relative to the targets. What would happen without this shift (and with no other change)?`,
    [`The model could see the token it is supposed to predict and would learn to copy it, reaching a very low training loss without learning anything useful.`,
     `Nothing would change, because the causal mask already hides the current token.`,
     `The model would predict the previous token instead of the next token.`,
     `The loss would become undefined, because inputs and targets would have different lengths.`],
    `The model at position \\(t\\) must predict \\(x_t\\) from \\(x_{\lt t}\\). The causal mask allows attending to the <i>current input position</i>, so if the input at position \\(t\\) is \\(x_t\\) itself, information leaks from the target.`);

  add(6, 'Tokenisation', 1, 'concept',
    `Why do modern language models use sub-word tokenisers (e.g. byte-pair encoding) rather than word-level vocabularies?`,
    [`A limited vocabulary of frequent sub-word units can represent any text, including rare and unseen words, without an "unknown" token.`,
     `Sub-word tokens make sequences shorter than word-level tokens.`,
     `Sub-word tokenisers do not need to be fitted on a text corpus.`,
     `Sub-word tokens remove the need for an embedding layer.`],
    `BPE merges frequent character pairs into tokens; common words become single tokens and rare words are split into pieces. Sequences get somewhat <i>longer</i> than with words, but the vocabulary stays manageable.`);

  add(6, 'Transformer architecture', 1, 'concept',
    `Which components make up a standard transformer encoder layer?`,
    [`Multi-head self-attention and a position-wise feed-forward network, each wrapped in a residual connection followed by layer normalisation.`,
     `A convolution and a max-pooling layer, each followed by batch normalisation.`,
     `An LSTM cell followed by multi-head self-attention and dropout.`,
     `Multi-head self-attention followed by a softmax over the vocabulary.`],
    `\\(\\mathbf X\\leftarrow\\text{LN}[\\mathbf X+\\text{MhSa}[\\mathbf X]]\\), then \\(\\mathbf x_n\\leftarrow\\text{LN}[\\mathbf x_n+\\text{mlp}[\\mathbf x_n]]\\) applied to each token separately.`);

  add(6, 'Transformer architecture', 2, 'concept',
    `A multi-head self-attention layer has model dimension \\(d=512\\) and \\(h=8\\) heads. Which statement is correct?`,
    [`Each head computes attention with queries, keys and values of dimension 64; the head outputs are concatenated (and linearly recombined) to give dimension 512.`,
     `Each head works with dimension 512 and the outputs of the heads are averaged.`,
     `Each head attends to a different eighth of the sequence.`,
     `The layer has 8 times as many parameters as a single-head layer with \\(d=512\\).`],
    `\\(d_{\\text{head}}=d/h=64\\). Different heads can attend to different things (all over the <i>whole</i> sequence). The total parameter count is the same as for a single head of dimension 512.`);

  add(6, 'Transformer architecture', 2, 'concept',
    `Why do transformers use layer normalisation rather than batch normalisation?`,
    [`Layer normalisation computes statistics over the features of each token separately, so it does not depend on batch size or on other (variable-length) sequences in the batch.`,
     `Layer normalisation has no learnable parameters, which reduces overfitting.`,
     `Batch normalisation cannot be differentiated through.`,
     `Layer normalisation makes self-attention sensitive to the order of the tokens.`],
    `Batch statistics are unreliable for small batches and padded variable-length sequences. LayerNorm still has a learnable gain and bias per feature.`);

  add(6, 'Attention theory', 2, 'concept',
    `In the cross-attention layers of an encoder–decoder transformer (e.g. for translation), where do the queries, keys and values come from?`,
    [`Queries from the decoder; keys and values from the encoder output.`,
     `Queries and keys from the encoder; values from the decoder.`,
     `Queries, keys and values all from the decoder.`,
     `Queries from the encoder; keys and values from the decoder.`],
    `Each decoder position "asks a question" (query) and retrieves information from the encoded source sentence (keys/values). The output has one row per decoder position.`);

  add(6, 'Attention theory', 1, 'code',
    `Which snippet implements scaled dot-product attention \\(\\text{softmax}(QK^\\top/\\sqrt d)\\,V\\) for <code>Q</code>: <code>[B, Tq, d]</code>, <code>K</code>: <code>[B, Tk, d]</code>, <code>V</code>: <code>[B, Tk, dv]</code>?`,
    [code(`w = torch.softmax(Q @ K.transpose(-2, -1) / d**0.5, dim=-1)\nout = w @ V`),
     code(`w = torch.softmax(Q @ K.transpose(-2, -1) / d**0.5, dim=-1)\nout = V @ w`),
     code(`w = torch.softmax(Q @ K / d**0.5, dim=-1)\nout = w @ V`),
     code(`w = torch.softmax(Q @ K.transpose(-2, -1) / d**0.5, dim=0)\nout = w @ V`)],
    `<code>Q @ Kᵀ</code> gives logits <code>[B, Tq, Tk]</code>; the softmax runs over the keys (last dim) so each query's weights sum to 1; <code>w @ V</code> gives <code>[B, Tq, dv]</code>. <code>dim=0</code> would normalise across the batch.`);

  add(6, 'Attention complexity', 2, 'concept',
    `How do the memory and compute requirements of a self-attention layer scale with the sequence length \\(N\\), and how does this compare to an RNN?`,
    [`Quadratically, \\(O(N^2)\\), versus linearly for an RNN — but all positions can be processed in parallel and any two tokens are connected in a single step.`,
     `Linearly, \\(O(N)\\), the same as an RNN, but with a larger constant.`,
     `Quadratically, \\(O(N^2)\\), and the tokens must still be processed one after another.`,
     `Exponentially, \\(O(2^N)\\), because every subset of tokens interacts.`],
    `The attention matrix has \\(N\\times N\\) entries. The path length between any two positions is 1 (vs. up to \\(N\\) in an RNN), which helps learning long-range dependencies, and training parallelises over positions.`);

  add(6, 'Language models', 1, 'concept',
    `In the transformer notebook, word vectors satisfy relations such as \\(\\mathbf v_{\\text{king}}-\\mathbf v_{\\text{man}}+\\mathbf v_{\\text{woman}}\\approx\\mathbf v_{\\text{queen}}\\). What does this illustrate?`,
    [`Semantic relations between words are encoded as (approximately) linear directions in the embedding space.`,
     `Embeddings of related words are always orthogonal.`,
     `Word embeddings are one-hot vectors that can be added to form new words.`,
     `The embedding of a sentence is the sum of the one-hot vectors of its words.`],
    `Embeddings learned from co-occurrence statistics (word2vec, GloVe) place words with similar contexts close together, and consistent offsets capture relations such as gender or capital-of.`);

  // =========================== WEEK 7 ===========================
  add(7, 'Autoencoders', 1, 'concept',
    `Why is the hidden (latent) layer of a standard autoencoder made smaller than its input?`,
    [`The bottleneck forces the network to learn a compressed representation capturing the main structure of the data, rather than simply copying the input.`,
     `It reduces the reconstruction loss to exactly zero.`,
     `It is required for backpropagation to work without labels.`,
     `It guarantees that the latent codes follow a standard normal distribution.`],
    `With enough capacity and no bottleneck (or other regularisation) the identity mapping would be a trivial solution. A Gaussian latent distribution is what the KL term of a <i>variational</i> autoencoder encourages.`);

  add(7, 'VAE: ELBO', 1, 'code',
    `In a VAE for binarised images <code>x</code> (shape <code>[B, 784]</code>), the decoder outputs probabilities <code>x_hat</code> and you have already computed the per-example KL divergence <code>kl</code> (shape <code>[B]</code>, \\(\\ge 0\\)). Which snippet computes the scalar training <code>loss</code> to <b>minimise</b> (negative ELBO)?`,
    [code(`nll = F.binary_cross_entropy(x_hat, x, reduction='none').sum(dim=1)\nloss = (nll + kl).mean()`),
     code(`nll = F.binary_cross_entropy(x_hat, x, reduction='none').sum(dim=1)\nloss = (nll - kl).mean()`),
     code(`nll = F.binary_cross_entropy(x_hat, x, reduction='none').sum(dim=1)\nloss = (-nll - kl).mean()`),
     code(`nll = F.binary_cross_entropy(x_hat, x, reduction='none').sum(dim=1)\nloss = (-nll + kl).mean()`)],
    `Since \\(\\text{ELBO}=\\log p(\\mathbf x|\\mathbf z)-D_{KL}\\) and binary cross-entropy is already the <b>negative</b> log-likelihood (\\(\\text{nll}=-\\log p(\\mathbf x|\\mathbf z)\\ge 0\\)), the negative ELBO to minimise is \\(-\\text{ELBO}=\\text{nll}+D_{KL}\\). Writing <code>nll - kl</code> is a classic sign-flip bug that pushes the KL divergence toward \\(+\\infty\\).`);

  add(7, 'Autoencoders', 2, 'concept',
    `In the autoencoder exercise, a classifier is added on top of the latent code and trained with only a small fraction of labelled examples, together with the reconstruction loss on all examples. What is this setting called and why can it help?`,
    [`Semi-supervised learning: the unlabelled data shapes a useful representation, so few labels are needed to learn the classifier.`,
     `Self-supervised learning: the labels are generated automatically from the inputs.`,
     `Transfer learning: the classifier is pre-trained on a different dataset.`,
     `Reinforcement learning: the reconstruction loss acts as a reward signal.`],
    `The total loss is (reconstruction loss on all data) + (classification loss on the labelled subset). The encoder must produce features that are good for both.`);

  add(7, 'VAE: reparameterisation', 1, 'concept',
    `Why is the reparameterisation trick needed to train a VAE?`,
    [`Sampling \\(\\mathbf z\\sim q_\\phi(\\mathbf z|\\mathbf x)\\) is not differentiable; writing \\(\\mathbf z=\\boldsymbol\\mu+\\boldsymbol\\sigma\\odot\\boldsymbol\\epsilon\\) with \\(\\boldsymbol\\epsilon\\sim\\mathcal N(\\mathbf 0,\\mathbf I)\\) lets gradients flow to the encoder parameters.`,
     `It makes the KL divergence term analytically tractable.`,
     `It guarantees that the decoder output lies between 0 and 1.`,
     `It removes the need for a prior distribution over the latent variables.`],
    `The ELBO contains an expectation over \\(q_\\phi\\), whose parameters we want to optimise. Moving the randomness into a parameter-free noise variable gives a low-variance (pathwise) gradient estimator.`);

  add(7, 'VAE: reparameterisation', 1, 'code',
    `A VAE encoder returns <code>mu</code> and <code>log_sigma</code>, both of shape <code>[B, latent_dim]</code>. Which line draws a latent sample in a way that allows gradients to flow back to the encoder?`,
    [`<code>z = mu + torch.exp(log_sigma) * torch.randn_like(mu)</code>`,
     `<code>z = torch.normal(mu, torch.exp(log_sigma))</code>`,
     `<code>z = mu + log_sigma * torch.randn_like(mu)</code>`,
     `<code>z = mu * torch.randn_like(mu) + torch.exp(log_sigma)</code>`],
    `\\(\\mathbf z=\\boldsymbol\\mu+\\boldsymbol\\sigma\\odot\\boldsymbol\\epsilon\\) with \\(\\boldsymbol\\sigma=\\exp(\\log\\boldsymbol\\sigma)\\). <code>torch.normal</code> samples correctly but is not differentiable w.r.t. its parameters (in <code>torch.distributions</code>, use <code>rsample()</code> rather than <code>sample()</code>).`);

  add(7, 'VAE: ELBO', 1, 'concept',
    `The ELBO of a VAE is \\(\\mathcal L=\\mathbb E_{q_\\phi(\\mathbf z|\\mathbf x)}[\\log p_\\theta(\\mathbf x|\\mathbf z)]-D_{KL}(q_\\phi(\\mathbf z|\\mathbf x)\\,\\|\\,p(\\mathbf z))\\). What is the role of the two terms?`,
    [`The first rewards accurate reconstruction of the input; the second regularises the approximate posterior towards the prior.`,
     `The first regularises the posterior towards the prior; the second measures the reconstruction error.`,
     `The first trains the discriminator; the second trains the generator.`,
     `Both terms measure the reconstruction error, in pixel space and in latent space respectively.`],
    `Maximising the ELBO trades off reconstruction quality against keeping the latent codes close to \\(p(\\mathbf z)=\\mathcal N(\\mathbf 0,\\mathbf I)\\), which is what makes sampling from the prior meaningful.`);

  add(7, 'VAE: ELBO', 2, 'concept',
    `What is the gap between the log-likelihood \\(\\log p_\\theta(\\mathbf x)\\) and the ELBO?`,
    [`\\(D_{KL}\\big(q_\\phi(\\mathbf z|\\mathbf x)\\,\\|\\,p_\\theta(\\mathbf z|\\mathbf x)\\big)\\ge0\\): the divergence between the approximate and the true posterior.`,
     `\\(D_{KL}\\big(q_\\phi(\\mathbf z|\\mathbf x)\\,\\|\\,p(\\mathbf z)\\big)\\): the divergence between the approximate posterior and the prior.`,
     `Zero: the ELBO always equals the log-likelihood.`,
     `The reconstruction error \\(-\\mathbb E_q[\\log p_\\theta(\\mathbf x|\\mathbf z)]\\).`],
    `\\(\\log p_\\theta(\\mathbf x)=\\mathcal L+D_{KL}(q_\\phi(\\mathbf z|\\mathbf x)\\|p_\\theta(\\mathbf z|\\mathbf x))\\). The bound is tight exactly when the encoder matches the true posterior, so maximising the ELBO w.r.t. \\(\\phi\\) improves the posterior approximation.`);

  add(7, 'VAE: ELBO', 1, 'concept',
    `How do you generate a <b>new</b> sample with a trained VAE?`,
    [`Sample \\(\\mathbf z\\) from the prior \\(\\mathcal N(\\mathbf 0,\\mathbf I)\\) and pass it through the decoder.`,
     `Pass random noise through the encoder and then through the decoder.`,
     `Sample \\(\\mathbf z\\) from the prior and pass it through the encoder.`,
     `Run gradient descent on a random image until the discriminator classifies it as real.`],
    `The generative model is \\(p(\\mathbf z)\\,p_\\theta(\\mathbf x|\\mathbf z)\\); the encoder is only needed for training (inference of \\(\\mathbf z\\) given \\(\\mathbf x\\)).`);

  add(7, 'VAE: ELBO', 2, 'concept',
    `In a \\(\\beta\\)-VAE the KL term is multiplied by \\(\\beta\\). What is the typical effect of choosing \\(\\beta\\gg1\\)?`,
    [`The posterior is pushed closer to the prior: latent codes carry less information about the input, so reconstructions get blurrier, and in the extreme the latent variables are ignored (posterior collapse).`,
     `Reconstructions become sharper, because the decoder is weighted more heavily.`,
     `The model reduces to a deterministic autoencoder.`,
     `The ELBO becomes a tighter bound on the log-likelihood.`],
    `\\(\\beta<1\\) moves towards a plain autoencoder (good reconstructions, poorly structured latent space); \\(\\beta>1\\) emphasises regularisation. Only \\(\\beta=1\\) gives a valid lower bound on \\(\\log p(\\mathbf x)\\).`);

  add(7, 'GANs', 1, 'concept',
    `What are the roles of the two networks in a GAN?`,
    [`The generator maps random noise to synthetic samples; the discriminator is a binary classifier that tries to tell real samples from generated ones.`,
     `The generator compresses real samples into latent codes; the discriminator reconstructs them.`,
     `The generator classifies real samples; the discriminator generates adversarial examples for it.`,
     `Both networks are trained to minimise the same reconstruction loss.`],
    `They play a minimax game: \\(\\min_G\\max_D\\ \\mathbb E_{x}[\\log D(x)]+\\mathbb E_{z}[\\log(1-D(G(z)))]\\).`);

  add(7, 'GANs', 2, 'calc',
    `At the theoretical optimum of the GAN game the generator distribution equals the data distribution. What does the optimal discriminator output, and what is the discriminator's binary cross-entropy loss \\(-\\log D(x)-\\log(1-D(G(z)))\\) there?`,
    [`\\(D=\\tfrac12\\) everywhere; the loss is \\(2\\ln2\\approx1.39\\).`, `\\(D=1\\) for real and \\(0\\) for fake samples; the loss is \\(0\\).`, `\\(D=\\tfrac12\\) everywhere; the loss is \\(0\\).`, `\\(D=0\\) everywhere; the loss is \\(\\ln2\\approx0.69\\).`],
    `\\(D^*(x)=\\frac{p_{data}(x)}{p_{data}(x)+p_g(x)}=\\tfrac12\\) when \\(p_g=p_{data}\\). Then \\(-\\log\\tfrac12-\\log\\tfrac12=2\\ln2\\). A discriminator loss near 0 means the discriminator is winning.`);

  add(7, 'GANs', 2, 'concept',
    `In practice the generator is often trained to <b>maximise</b> \\(\\log D(G(\\mathbf z))\\) instead of minimising \\(\\log(1-D(G(\\mathbf z)))\\). Why?`,
    [`Early in training the discriminator easily rejects generated samples, so \\(\\log(1-D(G(\\mathbf z)))\\) saturates and gives vanishing gradients; the alternative gives strong gradients in exactly that situation.`,
     `The alternative loss makes the generator's objective identical to maximum likelihood.`,
     `The alternative loss prevents the discriminator from being updated.`,
     `The original loss cannot be differentiated with respect to the generator's parameters.`],
    `This is the "non-saturating" generator loss: in code, binary cross-entropy between \\(D(G(\\mathbf z))\\) and the label <i>real</i>.`);

  add(7, 'GANs', 1, 'code',
    `Which snippet computes the <b>discriminator</b> loss for one GAN training step correctly? (<code>bce</code> is binary cross-entropy on probabilities, <code>ones</code>/<code>zeros</code> are label tensors, <code>x</code> is a real batch.)`,
    [code(`fake = G(z).detach()\nd_loss = bce(D(x), ones) + bce(D(fake), zeros)`),
     code(`fake = G(z).detach()\nd_loss = bce(D(x), zeros) + bce(D(fake), ones)`),
     code(`fake = G(z)\nd_loss = bce(D(fake), ones)`),
     code(`fake = G(x).detach()\nd_loss = bce(D(z), ones) + bce(D(fake), zeros)`)],
    `The discriminator should output 1 for real and 0 for generated samples. <code>.detach()</code> stops gradients from flowing into the generator during the discriminator update. <code>bce(D(G(z)), ones)</code> is the (non-saturating) <i>generator</i> loss.`);

  add(7, 'GANs', 1, 'concept',
    `What is <b>mode collapse</b> in GAN training?`,
    [`The generator produces only a small subset of the plausible outputs (e.g. only a few digit classes), ignoring other modes of the data distribution.`,
     `The discriminator assigns probability ½ to every sample.`,
     `The latent codes of all inputs collapse onto the prior distribution.`,
     `The generator's weights all converge to zero.`],
    `Nothing in the GAN loss directly forces coverage of the whole data distribution: fooling the discriminator with a few convincing samples can be enough. (Latent codes collapsing to the prior is <i>posterior collapse</i> in VAEs.)`);

  add(7, 'Generative models', 2, 'concept',
    `Which statement comparing VAEs and GANs is correct?`,
    [`A VAE provides a lower bound on the likelihood and an encoder for inferring latent codes; a standard GAN provides neither, but typically generates sharper samples.`,
     `A GAN can evaluate the exact likelihood of a data point, while a VAE cannot evaluate any bound.`,
     `Both are trained by directly maximising the exact log-likelihood of the data.`,
     `A VAE requires labelled data, while a GAN is unsupervised.`],
    `GANs are implicit models: they can sample but do not define a tractable density, and they have no encoder. VAEs optimise the ELBO; their samples tend to be blurrier.`);

  add(7, 'Generative models', 2, 'concept',
    `The log-likelihood \\(\\log p_\\theta(\\mathbf x)\\) of a VAE can be estimated with importance sampling using \\(K\\) samples from \\(q_\\phi(\\mathbf z|\\mathbf x)\\). How does the estimate relate to the standard ELBO?`,
    [`It is a tighter lower bound for \\(K>1\\) and approaches \\(\\log p_\\theta(\\mathbf x)\\) as \\(K\\to\\infty\\); for \\(K=1\\) it equals the ELBO.`,
     `It is always a looser bound than the ELBO.`,
     `It is an upper bound on \\(\\log p_\\theta(\\mathbf x)\\).`,
     `It equals the ELBO for every \\(K\\).`],
    `\\(\\mathcal L_K=\\mathbb E\\big[\\log\\frac1K\\sum_k\\frac{p_\\theta(\\mathbf x,\\mathbf z_k)}{q_\\phi(\\mathbf z_k|\\mathbf x)}\\big]\\), with \\(\\mathcal L_1=\\text{ELBO}\\le\\mathcal L_K\\le\\log p_\\theta(\\mathbf x)\\) (supplementary material of the VAE notebook).`);

  add(7, 'VAE: ELBO', 2, 'concept',
    `A VAE is trained on binarised MNIST with a Bernoulli observation model \\(p_\\theta(\\mathbf x|\\mathbf z)\\). What does the decoder output, and which loss corresponds to \\(-\\log p_\\theta(\\mathbf x|\\mathbf z)\\)?`,
    [`One logit (Bernoulli parameter) per pixel; the binary cross-entropy summed over pixels.`,
     `One mean and variance per pixel; the mean squared error.`,
     `A probability for each of the ten digit classes; the categorical cross-entropy.`,
     `A sample of binary pixels; the number of mismatching pixels.`],
    `\\(-\\log\\prod_d\\text{Bern}(x_d|p_d)=-\\sum_d[x_d\\log p_d+(1-x_d)\\log(1-p_d)]\\). A Gaussian observation model with fixed variance would give a squared error instead.`);

  // =========================== WEEK 8 ===========================
  add(8, 'GNN theory', 1, 'concept',
    `Node indices in a graph are arbitrary. Which property must a graph neural network therefore have?`,
    [`Node-level outputs must be equivariant, and graph-level outputs invariant, to permutations of the node ordering.`,
     `Node-level outputs must be invariant to permutations, and graph-level outputs equivariant.`,
     `The network must contain one set of weights for every possible node ordering.`,
     `The adjacency matrix must be sorted by node degree before it is used.`],
    `Relabelling the nodes permutes the columns of \\(\\mathbf X\\) and the rows/columns of \\(\\mathbf A\\); node embeddings should be permuted in the same way and a graph-level prediction should not change.`);

  add(8, 'GNN theory', 1, 'concept',
    `In a graph convolutional layer \\(\\mathbf H_{k+1}=a[\\boldsymbol\\beta_k\\mathbf 1^\\top+\\boldsymbol\\Omega_k\\mathbf H_k(\\mathbf A+\\mathbf I)]\\), what is the purpose of adding the identity matrix to the adjacency matrix?`,
    [`It includes each node's own embedding in the aggregation, in addition to those of its neighbours.`,
     `It normalises the aggregated embeddings by the degree of the node.`,
     `It makes the adjacency matrix symmetric.`,
     `It removes self-loops from the graph.`],
    `\\(\\mathbf H\\mathbf A\\) sums the neighbours' embeddings; without the identity a node's update would ignore its own current state (unless the graph has self-loops).`);

  add(8, 'GNN theory', 1, 'concept',
    `A GNN is used to predict whether a <b>molecule</b> is toxic (one label per graph). How is the prediction typically obtained from the final node embeddings \\(\\mathbf H_K\\)?`,
    [`The node embeddings are pooled (e.g. averaged) into one vector, which is passed to a linear layer and a sigmoid.`,
     `The embedding of the first node is passed to a sigmoid, since all nodes contain the same information.`,
     `Each node embedding is classified separately and all predictions are reported.`,
     `The adjacency matrix is flattened and passed to a fully connected network.`],
    `Graph-level task: \\(\\Pr(y=1)=\\text{sig}[\\beta_K+\\boldsymbol\\omega_K\\mathbf H_K\\mathbf 1/N]\\). Mean (or sum/max) pooling is permutation invariant and works for any number of nodes.`);

  add(8, 'GNN theory', 1, 'concept',
    `Which of the following is an <b>edge-level</b> prediction task?`,
    [`Predicting whether two users of a social network who are not yet connected will become friends.`,
     `Predicting the solubility of a molecule.`,
     `Predicting the research field of each paper in a citation network.`,
     `Predicting whether a whole point cloud represents a chair or a table.`],
    `Link prediction is edge-level (typically from the two node embeddings, e.g. sigmoid of their dot product). Solubility and point-cloud classification are graph-level; paper topics are node-level.`);

  add(8, 'GNN theory', 2, 'concept',
    `What is <b>over-smoothing</b> in graph neural networks?`,
    [`With many layers, repeated neighbourhood averaging makes the embeddings of all nodes increasingly similar, which hurts performance.`,
     `With many layers, the adjacency matrix becomes dense and no longer fits in memory.`,
     `The loss surface becomes too smooth for gradient descent to make progress.`,
     `Node features are normalised too strongly by batch normalisation.`],
    `Each layer mixes a node's embedding with its neighbours'; after \\(K\\) layers each node aggregates its \\(K\\)-hop neighbourhood. This is why GNNs are usually much shallower than CNNs or transformers.`);

  add(8, 'GNN theory', 2, 'concept',
    `Kipf-normalised graph convolution uses \\(\\mathbf D^{-1/2}(\\mathbf A+\\mathbf I)\\mathbf D^{-1/2}\\) instead of \\(\\mathbf A+\\mathbf I\\). What problem does the normalisation address?`,
    [`With plain sum aggregation, nodes with many neighbours get much larger pre-activations; normalising by the degrees keeps the scale comparable and down-weights information from very high-degree neighbours.`,
     `It makes the layer applicable to directed graphs.`,
     `It removes the need for a non-linear activation function.`,
     `It reduces the number of learnable parameters of the layer.`],
    `Mean aggregation divides by the node's own degree (\\(\\mathbf H\\mathbf A\\mathbf D^{-1}\\)); Kipf normalisation divides by the square roots of both degrees. Neither changes the parameter count.`);

  add(8, 'GNN theory', 2, 'concept',
    `What is the difference between <b>transductive</b> and <b>inductive</b> learning on graphs?`,
    [`Transductive: one large graph with labelled and unlabelled nodes, all present during training; inductive: train on a set of graphs and generalise to entirely new graphs.`,
     `Transductive models have learnable parameters, whereas inductive models do not.`,
     `Transductive learning uses directed graphs; inductive learning uses undirected graphs.`,
     `Transductive learning predicts graph-level labels; inductive learning predicts node-level labels.`],
    `Node classification in a citation network (semi-supervised: unlabelled nodes still take part in message passing) is the classic transductive setting; molecule property prediction is inductive.`);

  add(8, 'GNN theory', 2, 'concept',
    `Why can an image CNN be viewed as a special case of a graph neural network?`,
    [`Pixels are nodes connected to their grid neighbours — but a CNN can use a different weight for each relative neighbour position, while a basic GCN treats all neighbours identically.`,
     `Both use fully connected layers between all pairs of nodes.`,
     `Both require the adjacency matrix as an explicit input.`,
     `A CNN is permutation invariant with respect to the ordering of the pixels.`],
    `On a regular grid the neighbours have a consistent ordering (up, down, left, right…), so weights can depend on position. On a general graph there is no such ordering, so the aggregation must be permutation invariant (sum/mean/max).`);

  add(8, 'GNN parameters', 1, 'concept',
    `A GCN is trained on graphs with 20–30 nodes. Can it be applied to a graph with 500 nodes?`,
    [`Yes: the same weights are applied at every node, so the number of parameters does not depend on the size of the graph.`,
     `No: the weight matrices have one row per node.`,
     `Only after padding the adjacency matrix of every training graph to 500 × 500.`,
     `Only if the new graph has the same number of edges per node.`],
    `\\(\\boldsymbol\\Omega_k\\) acts on the embedding dimension, not on the node dimension. This parameter sharing across nodes is analogous to sharing across positions in a CNN and across time in an RNN.`);

  add(8, 'GNN theory', 1, 'code',
    `Node embeddings are stored as rows of <code>H</code> (shape <code>[N, D_in]</code>), <code>A</code> is the <code>[N, N]</code> adjacency matrix, <code>W</code> has shape <code>[D_in, D_out]</code> and <code>b</code> has shape <code>[D_out]</code>. Which line implements a graph convolutional layer with sum aggregation over each node and its neighbours?`,
    [`<code>H_new = torch.relu((A + torch.eye(N)) @ H @ W + b)</code>`,
     `<code>H_new = torch.relu(H @ (A + torch.eye(N)) @ W + b)</code>`,
     `<code>H_new = torch.relu(A * H @ W + b)</code>`,
     `<code>H_new = torch.relu((H @ W + b) + torch.eye(N))</code>`],
    `<code>(A + I) @ H</code> ([N,N] @ [N,D_in]) sums, for each node, its own and its neighbours' embedding rows; <code>@ W</code> then transforms the features. With nodes stored as <i>columns</i> (Prince's convention) the same thing is written \\(\\boldsymbol\\Omega\\mathbf H(\\mathbf A+\\mathbf I)\\). Option 2 has incompatible shapes ([N,D_in] @ [N,N]).`);

  add(8, 'GNN theory', 2, 'concept',
    `How does a graph attention network (GAT) differ from a standard graph convolutional network?`,
    [`The weights with which neighbours are aggregated are computed from the node embeddings themselves, instead of being fixed by the graph structure.`,
     `Every node attends to every other node, so the adjacency matrix is no longer used.`,
     `It replaces message passing with a recurrent network over a random ordering of the nodes.`,
     `It can only be applied to fully connected graphs.`],
    `A GAT computes attention coefficients between a node and each of its neighbours (masked by \\(\\mathbf A+\\mathbf I\\)), normalised with a softmax. A transformer can be seen as a GAT on a fully connected graph.`);

  // =====================================================================
  // CHALLENGE SET (diff 3): a step above the 2025 papers. Appended here so the ids of the
  // questions above stay stable (progress is stored by id).
  // =====================================================================

  // ---------- Week 1 ----------
  add(1, 'Network theory', 3, 'calc',
    `A shallow ReLU network with a scalar input computes \\(f(x)=\\mathrm{ReLU}(x)-2\\,\\mathrm{ReLU}(x-1)+\\mathrm{ReLU}(x-2)\\). Which statement describes \\(f\\)?`,
    [`A triangular bump: \\(f=0\\) for \\(x\\le0\\), it rises to \\(f(1)=1\\), falls back to \\(f(2)=0\\) and stays at 0 for all \\(x\\ge2\\).`,
     `It rises to \\(f(1)=1\\) and then decreases without bound with slope \\(-1\\) for all \\(x>1\\).`,
     `It is constant everywhere, because the output weights \\(1-2+1\\) sum to zero.`,
     `It is 0 for \\(x\\le0\\) and increases with slope 1 for all \\(x>0\\).`],
    `Add up the slopes region by region: \\(x<0\\): 0; \\(0<x<1\\): 1; \\(1<x<2\\): \\(1-2=-1\\); \\(x>2\\): \\(1-2+1=0\\). So \\(f(1)=1\\) and \\(f(2)=2-2=0\\). Option 2 forgets the third unit. Summing shifted, scaled bumps like this one approximates any continuous function, which is the idea behind the universal approximation theorem.`);

  add(1, 'Parameter counting', 3, 'code',
    `What is printed?${code(`lin = nn.Linear(10, 10)\nmodel = nn.Sequential(lin, nn.ReLU(), lin, nn.ReLU(), nn.Linear(10, 1))\nprint(sum(p.numel() for p in model.parameters()))`)}`,
    [`<code>121</code>`, `<code>231</code>`, `<code>220</code>`, `<code>111</code>`],
    `The same <code>lin</code> module is used twice, so its weights are <b>shared</b>. <code>parameters()</code> returns each parameter only once: \\(10\\cdot10+10=110\\) for <code>lin</code> plus \\(10+1=11\\) for the last layer, which gives 121. (231 counts <code>lin</code> twice.) During backpropagation, the gradient of a shared weight is the sum of the contributions from both uses, just as in an unrolled RNN.`);

  add(1, 'PyTorch tensors', 3, 'code',
    `What is printed?${code(`x = torch.arange(6).reshape(2, 3)\ny = x.T.reshape(2, 3)\nprint(y)`)}`,
    [`<code>tensor([[0, 3, 1], [4, 2, 5]])</code>`, `<code>tensor([[0, 1, 2], [3, 4, 5]])</code>`, `<code>tensor([[0, 3], [1, 4], [2, 5]])</code>`, `A <code>RuntimeError</code>, because <code>x.T</code> is not contiguous`],
    `<code>x.T</code> is <code>[[0,3],[1,4],[2,5]]</code>. <code>reshape</code> reads its elements in row-major order (0, 3, 1, 4, 2, 5) and refills a 2×3 tensor. Because <code>x.T</code> is not contiguous, <code>reshape</code> makes a copy; <code>.view(2, 3)</code> would raise the error. A transpose and a reshape do different things, and mixing them up is a classic bug when converting between <code>[B, T, D]</code> and <code>[T, B, D]</code>.`);

  add(1, 'PyTorch tensors', 3, 'code',
    `What is the shape of <code>c</code>?${code(`a = torch.randn(8, 1, 4, 5)\nb = torch.randn(3, 5, 2)\nc = a @ b`)}`,
    [`<code>[8, 3, 4, 2]</code>`, `<code>[8, 1, 4, 2]</code>`, `<code>[24, 4, 2]</code>`, `The code raises a shape-mismatch error`],
    `<code>@</code> treats the last two dimensions as matrices (<code>[4,5] @ [5,2] → [4,2]</code>) and broadcasts the remaining "batch" dimensions: <code>[8, 1]</code> and <code>[3]</code> → <code>[8, 3]</code>. Result: <code>[8, 3, 4, 2]</code>.`);

  // ---------- Week 2 ----------
  add(2, 'Softmax & cross-entropy', 3, 'calc',
    `A classifier produces softmax probabilities \\(\\mathbf p=(0.7,\\,0.2,\\,0.1)\\) for three classes. The true class is class <b>2</b>. What is the gradient of the cross-entropy loss \\(L=-\\log p_2\\) with respect to the logits, \\(\\partial L/\\partial\\mathbf z\\)?`,
    [`\\((0.7,\\,-0.8,\\,0.1)\\)`, `\\((-0.3,\\,0.2,\\,0.1)\\)`, `\\((0,\\,-0.8,\\,0)\\)`, `\\((0.7,\\,0.2,\\,0.1)\\)`],
    `\\(\\partial L/\\partial z_k=p_k-\\mathbb 1[k=y]\\), so subtract 1 at the true class: \\((0.7,\\,0.2-1,\\,0.1)\\). The entries sum to zero. Gradient descent raises the true logit and lowers each wrong logit in proportion to its probability. Option 2 uses class 1 as the target.`);

  add(2, 'Autograd', 3, 'code',
    `What is printed?${code(`a = torch.tensor(3.0, requires_grad=True)\nb = torch.tensor(2.0, requires_grad=False)\nc = a * b + b ** 2\nc.backward()\nprint(a.grad, b.grad)`)}`,
    [`<code>tensor(2.) None</code>`, `<code>tensor(2.) tensor(7.)</code>`, `<code>tensor(2.) tensor(0.)</code>`, `<code>tensor(5.) None</code>`],
    `Because <code>b.requires_grad</code> is <code>False</code>, autograd does not compute or store a gradient for <code>b</code>, so <code>b.grad</code> remains <code>None</code> (not <code>tensor(0.)</code>). For <code>a</code>, \\(\\partial c/\\partial a = b = 2\\), giving <code>tensor(2.)</code>.`);

  add(2, 'Autograd', 3, 'code',
    `What is printed?${code(`w = torch.tensor(2.0, requires_grad=True)\nl1 = w ** 2\nl1.backward()\nl2 = 3 * w\nl2.backward()\nprint(w.grad)`)}`,
    [`<code>tensor(7.)</code>`, `<code>tensor(3.)</code>`, `<code>tensor(4.)</code>`, `A <code>RuntimeError</code>, because <code>backward()</code> cannot be called twice without zeroing <code>w.grad</code>`],
    `PyTorch <b>accumulates</b> (adds) gradients into <code>.grad</code> across calls to <code>.backward()</code>. The first call adds \\(2w=4\\), and the second adds \\(3\\), leaving <code>w.grad == tensor(7.)</code>. This is why training loops must call <code>optimizer.zero_grad()</code> each iteration.`);

  add(2, 'Loss functions', 3, 'calc',
    `For a particular input \\(x\\), the target is \\(y=0\\) with probability 0.6 and \\(y=10\\) with probability 0.4. A very flexible model is trained on plenty of data with the <b>absolute-error</b> loss \\(|f(x)-y|\\). Which prediction \\(f(x)\\) does it converge to?`,
    [`\\(0\\)`, `\\(4\\)`, `\\(10\\)`, `\\(5\\)`],
    `Expected loss for \\(0\\le f\\le10\\): \\(0.6f+0.4(10-f)=4+0.2f\\), which is minimised at \\(f=0\\). This is the <b>median</b> of the target distribution. Squared error would give the mean, \\(0.4\\cdot10=4\\). The L1 loss corresponds to maximum likelihood under a Laplace distribution.`);

  add(2, 'Optimisation', 3, 'calc',
    `Adam is run with learning rate \\(\\alpha=0.01\\), \\(\\beta_1=0.9\\), \\(\\beta_2=0.999\\) and negligible \\(\\epsilon\\). At the very first iteration, the gradient of a parameter is \\(g=0.001\\). With bias correction, by how much does this parameter decrease?`,
    [`\\(0.01\\)`, `\\(0.00001\\)`, `\\(\\approx0.0316\\)`, `\\(0.1\\)`],
    `After bias correction, \\(\\tilde m=g\\) and \\(\\tilde v=g^2\\), so the step is \\(\\alpha\\,g/\\sqrt{g^2}=\\alpha\\,\\mathrm{sign}(g)=0.01\\), regardless of how small \\(g\\) is. Plain SGD would move \\(\\alpha g=10^{-5}\\). Without bias correction you get \\(0.01\\cdot10^{-4}/\\sqrt{10^{-9}}\\approx0.0316\\).`);

  // ---------- Week 3 ----------
  add(3, 'Regularisation', 3, 'concept',
    `With plain SGD, adding an L2 penalty \\(\\tfrac\\lambda2\\|\\boldsymbol\\phi\\|^2\\) to the loss is equivalent to weight decay (shrinking every weight by a constant factor at each step). Why is this <b>not</b> true for Adam?`,
    [`Adam divides each parameter's gradient, including the penalty term \\(\\lambda\\boldsymbol\\phi\\), by that parameter's running gradient magnitude, so weights with large gradients are decayed less. AdamW therefore applies the decay directly to the weights.`,
     `Adam uses only the sign of the loss, so the penalty has no effect at all.`,
     `Adam's momentum cancels the penalty gradient after a few iterations.`,
     `Adam's bias correction multiplies the penalty by \\(1/(1-\\beta^{t+1})\\), so the penalty grows without bound.`],
    `SGD: \\(\\boldsymbol\\phi\\leftarrow\\boldsymbol\\phi-\\alpha(\\nabla L+\\lambda\\boldsymbol\\phi)=(1-\\alpha\\lambda)\\boldsymbol\\phi-\\alpha\\nabla L\\), which is exactly weight decay. In Adam the \\(\\lambda\\boldsymbol\\phi\\) term is normalised per parameter by \\(\\sqrt{\\tilde v}\\), so the effective decay differs between weights. AdamW decouples the two: Adam step on \\(L\\), then \\(\\boldsymbol\\phi\\leftarrow\\boldsymbol\\phi-\\alpha\\lambda\\boldsymbol\\phi\\).`);

  add(3, 'Regularisation', 3, 'calc',
    `You average the predictions of \\(M=5\\) models. The prediction error of each model has variance \\(\\sigma^2=1\\), and the errors of any two models have correlation \\(\\rho=0.5\\). What is the variance of the error of the averaged prediction?`,
    [`\\(0.6\\)`, `\\(0.2\\)`, `\\(0.5\\)`, `\\(1\\)`],
    `\\(\\mathrm{Var}\\big[\\tfrac1M\\sum_i e_i\\big]=\\tfrac{1}{M^2}\\big(M\\sigma^2+M(M-1)\\rho\\sigma^2\\big)=\\rho\\sigma^2+\\tfrac{(1-\\rho)\\sigma^2}{M}=0.5+0.1=0.6\\). With independent errors (\\(\\rho=0\\)) you would get 0.2. No matter how many models you add, the variance cannot drop below \\(\\rho\\sigma^2\\), which is why ensembles need diverse members (different initialisations, bagging, …).`);

  add(3, 'Batch normalisation', 3, 'code',
    `A model containing <code>nn.BatchNorm1d</code> layers has been trained. It is then evaluated as follows:${code(`model.train()\nwith torch.no_grad():\n    preds = model(x_test)`)}What goes wrong?`,
    [`Batch norm normalises with the statistics of the current test batch, so each prediction depends on the other examples in the batch, and the running mean/variance are overwritten with test data. <code>model.eval()</code> is missing.`,
     `The weights are updated using the test data, because <code>no_grad</code> does not stop the optimiser.`,
     `Nothing: <code>torch.no_grad()</code> automatically switches all layers to evaluation mode.`,
     `It raises an error, because batch norm cannot run without gradient tracking.`],
    `The mode flag (<code>train()</code>/<code>eval()</code>) and gradient tracking (<code>no_grad</code>) are independent. In training mode batch norm uses batch statistics <i>and</i> updates its running buffers. Buffers are not parameters, so they change even without gradients or an optimiser step.`);

  // ---------- Week 4 ----------
  add(4, 'Conv parameters', 3, 'code',
    `How many learnable parameters does this layer have?${code(`nn.Conv2d(64, 64, kernel_size=3, groups=64)`)}`,
    [`<code>640</code>`, `<code>36928</code>`, `<code>576</code>`, `<code>4160</code>`],
    `With <code>groups=64</code> every output channel only sees \\(64/64=1\\) input channel (a <i>depthwise</i> convolution). The weight has shape <code>[64, 1, 3, 3]</code>, i.e. 576 weights, plus 64 biases, giving 640. A standard convolution would have \\(64\\cdot64\\cdot9+64=36928\\). A depthwise convolution followed by a 1×1 convolution (a "depthwise separable" convolution) is how MobileNet saves parameters.`);

  add(4, 'CNN theory', 3, 'concept',
    `A convolutional layer with <b>stride 2</b> (no pooling) is applied to an image. The image is then shifted one pixel to the right and passed through the same layer. Which statement is correct?`,
    [`In general the new output is not a shifted copy of the old one: a strided convolution is equivariant only to shifts by multiples of the stride.`,
     `The output is shifted by one pixel, because convolution is always translation equivariant.`,
     `The output is identical, because strided convolutions are translation invariant.`,
     `The output is shifted by exactly half a pixel.`],
    `A stride-1 convolution is equivariant. With stride 2 the layer only evaluates every other position, and a one-pixel shift moves the input onto the positions that are skipped. Max pooling has the same issue, which is why CNN predictions can change under one-pixel shifts (aliasing).`);

  add(4, 'CNN design', 3, 'concept',
    `Compare (i) two stacked 3×3 convolutional layers with a ReLU in between with (ii) one 5×5 convolutional layer. All layers have \\(C\\) input and \\(C\\) output channels, stride 1 and no biases. Which statement is correct?`,
    [`Both have a 5×5 receptive field, but (i) uses \\(18C^2\\) parameters versus \\(25C^2\\) for (ii), and it adds an extra non-linearity.`,
     `(i) has a 6×6 receptive field and \\(18C^2\\) parameters.`,
     `(i) has a 5×5 receptive field and \\(81C^2\\) parameters, because the two kernels multiply.`,
     `They are equivalent: (i) can always be rewritten as a single 5×5 convolution with the same parameters.`],
    `Receptive field: \\(3+(3-1)=5\\). Parameters: \\(2\\cdot 3\\cdot3\\cdot C\\cdot C=18C^2\\) vs \\(25C^2\\). <i>Without</i> the ReLU, (i) would be a 5×5 convolution with a restricted kernel. With the ReLU it is a deeper, more expressive function. This is the VGG design principle.`);

  add(4, 'CNN design', 3, 'code',
    `<code>x</code> has shape <code>[B, C, H, W]</code>. Which computation gives the same result as <code>nn.Conv2d(C, D, kernel_size=1)(x)</code> (with the weights copied across appropriately)?`,
    [ic(`nn.Linear(C, D)(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)`),
     ic(`nn.Linear(C, D)(x)`),
     ic(`nn.Linear(C * H * W, D)(x.flatten(1))`),
     ic(`nn.Linear(H * W, D)(x.flatten(2))`)],
    `A 1×1 convolution applies the same linear map \\(\\mathbb R^C\\to\\mathbb R^D\\) to the channel vector at each pixel independently. <code>nn.Linear</code> acts on the <i>last</i> dimension, so you move channels last, apply it, and move them back to get <code>[B, D, H, W]</code>. Option 2 would act on the width dimension; options 3 and 4 mix different pixels together.`);

  // ---------- Week 5 ----------
  add(5, 'RNN theory', 3, 'calc',
    `During RNN training the gradient vector is \\(\\mathbf g=(3,\\,4,\\,0)\\). It is processed by <code>torch.nn.utils.clip_grad_norm_(params, max_norm=2.5)</code>, which rescales the gradient whenever its Euclidean norm exceeds <code>max_norm</code>. What is the clipped gradient?`,
    [`\\((1.5,\\,2,\\,0)\\)`, `\\((2.5,\\,2.5,\\,0)\\)`, `\\((3,\\,4,\\,0)\\)`, `\\((0.6,\\,0.8,\\,0)\\)`],
    `\\(\\|\\mathbf g\\|=5>2.5\\), so multiply by \\(2.5/5=0.5\\). Clipping by <i>value</i> would give \\((2.5,2.5,0)\\) and change the direction of the gradient; clipping by norm keeps the direction and only shortens the step. \\((0.6,0.8,0)\\) is the gradient normalised to unit length.`);

  add(5, 'LSTM cell', 3, 'concept',
    `A common trick when training LSTMs is to initialise the bias of the <b>forget gate</b> to a positive value such as 1. Why does this help?`,
    [`The forget gate \\(\\mathbf f_t=\\sigma(\\cdot)\\) then starts well above 0.5 (\\(\\sigma(1)\\approx0.73\\)), so the cell state is largely carried over and gradients can flow back over many time steps early in training.`,
     `It pushes the forget gate towards 0, so the cell state is reset at every step and gradients cannot explode.`,
     `It opens the output gate, so that the hidden state equals the cell state.`,
     `A positive bias makes the sigmoid linear, which removes the vanishing-gradient problem of the tanh.`],
    `Along the cell-state path \\(\\partial\\mathbf c_t/\\partial\\mathbf c_{t-1}=\\mathbf f_t\\) (element-wise). With zero bias, \\(f\\approx0.5\\) and the product over \\(T\\) steps shrinks like \\(0.5^T\\). A larger forget-gate value makes the decay much slower, so long-range dependencies can be picked up from the start of training.`);

  add(5, 'Sequence models', 2, 'concept',
    `An RNN decoder is trained with <b>teacher forcing</b>. What does this mean, and what problem can it cause?`,
    [`During training the decoder receives the ground-truth previous token as input instead of its own prediction. At test time it has to consume its own (possibly wrong) predictions, a train–test mismatch known as exposure bias.`,
     `The decoder is trained to copy the encoder's input sequence, which makes the encoder overfit.`,
     `Gradients are only propagated through a fixed number of steps, which makes long-range dependencies impossible to learn.`,
     `A pre-trained teacher network provides soft targets, which makes the decoder over-confident.`],
    `Teacher forcing makes training stable and parallelisable over time steps (this is also how transformer decoders are trained with a causal mask). Errors at test time can compound, because the model never saw its own mistakes during training.`);

  add(5, 'PyTorch RNNs', 3, 'code',
    `A batch of sentences of different lengths is padded at the end to length <code>T</code>, giving <code>x</code> of shape <code>[B, T, D]</code>; <code>lengths</code> holds the true lengths.${code(`rnn = nn.GRU(D, H, batch_first=True)\nout, h = rnn(x)\nfeatures = out[:, -1, :]`)}What is wrong with using <code>features</code> as a summary of each sentence?`,
    [`For sentences shorter than <code>T</code>, <code>out[:, -1]</code> is the state after the GRU has also read the padding tokens, not the state at the last real token. Use e.g. <code>out[torch.arange(B), lengths - 1]</code> or packed sequences.`,
     `<code>out[:, -1, :]</code> selects the last sentence in the batch, not the last time step.`,
     `<code>out</code> has shape <code>[B, T, 2H]</code>, so <code>features</code> has the wrong size.`,
     `Nothing: the GRU skips zero vectors automatically.`],
    `With <code>batch_first=True</code>, <code>out</code> is <code>[B, T, H]</code> and <code>out[:, -1]</code> is the last time step for every sentence. The GRU has no idea that zeros mean padding; it keeps updating its state. <code>nn.utils.rnn.pack_padded_sequence</code> makes <code>h</code> the state at each sequence's true last step.`);

  // ---------- Week 6 ----------
  add(6, 'Language models', 3, 'calc',
    `A language model's next-token distribution over five tokens is \\((0.50,\\,0.20,\\,0.15,\\,0.10,\\,0.05)\\). With <b>nucleus (top-p) sampling</b> and \\(p=0.8\\), we keep the smallest set of most probable tokens whose total probability is at least 0.8, renormalise, and sample. What is the probability of sampling the most likely token?`,
    [`\\(\\approx0.588\\)`, `\\(0.5\\)`, `\\(\\approx0.714\\)`, `\\(0.625\\)`],
    `Cumulative probabilities: 0.5, 0.7, 0.85 ≥ 0.8, so three tokens are kept. \\(0.5/0.85\\approx0.588\\). Keeping only two tokens (top-k with \\(k=2\\)) would give \\(0.5/0.7\\approx0.714\\). Unlike top-k, the size of the nucleus adapts to how peaked the distribution is.`);

  add(6, 'Attention theory', 3, 'code',
    `<code>x</code> has shape <code>[B, T, D]</code>, and it is split into <code>h</code> heads of size <code>D // h</code> before multi-head attention. Which line gives a tensor of shape <code>[B, h, T, D // h]</code> where each head sees a slice of the features of <i>every</i> token?`,
    [ic(`x.view(B, T, h, D // h).transpose(1, 2)`),
     ic(`x.view(B, h, T, D // h)`),
     ic(`x.view(B, T, h, D // h)`),
     ic(`x.transpose(1, 2).view(B, h, T, D // h)`)],
    `Split the <i>feature</i> dimension first (<code>[B, T, h, D/h]</code>), then move the head dimension in front of the token dimension. Option 2 has the right shape but the wrong content: it reinterprets memory, so "head 0" would contain the full features of the first \\(T/h\\) tokens. Option 4 generally raises an error, because <code>view</code> cannot regroup a transposed (non-contiguous) tensor like this.`);

  add(6, 'Language models', 2, 'concept',
    `A decoder-only transformer is trained on whole sequences in a single forward pass, but at generation time it has to produce tokens one at a time. Why?`,
    [`The causal mask lets every position predict its next token from the true previous tokens simultaneously during training. At generation time, token \\(t+1\\) depends on token \\(t\\), which has to be sampled first.`,
     `Self-attention can only be parallelised on GPUs during training, not during inference.`,
     `During training the model does not use attention, only the feed-forward layers.`,
     `At generation time the positional encodings must be recomputed after every token, which forces sequential computation.`],
    `A training sequence of length \\(T\\) gives \\(T\\) next-token prediction tasks that are all solved in one pass (teacher forcing plus masking). Generation is autoregressive: each sampled token becomes input for the next step. Caching keys and values avoids recomputing earlier positions.`);

  // ---------- Week 7 ----------
  add(7, 'VAE: ELBO', 3, 'code',
    `The encoder of a VAE outputs <code>mu</code> and <code>logvar</code> \\(=\\log\\boldsymbol\\sigma^2\\), each of shape <code>[B, K]</code>. Which line computes \\(D_{KL}\\big[\\mathcal N(\\boldsymbol\\mu,\\mathrm{diag}\\,\\boldsymbol\\sigma^2)\\,\\|\\,\\mathcal N(\\mathbf 0,\\mathbf I)\\big]\\) for each example, summed over the latent dimensions?`,
    [ic(`kl = -0.5 * torch.sum(1 + logvar - mu**2 - logvar.exp(), dim=1)`),
     ic(`kl = 0.5 * torch.sum(1 + logvar - mu**2 - logvar.exp(), dim=1)`),
     ic(`kl = -0.5 * torch.sum(1 + logvar - mu**2 - logvar, dim=1)`),
     ic(`kl = -0.5 * torch.sum(1 + logvar - mu**2 - logvar.exp(), dim=0)`)],
    `\\(D_{KL}=\\tfrac12\\sum_k(\\sigma_k^2+\\mu_k^2-1-\\log\\sigma_k^2)\\). Sanity checks: it is 0 for \\(\\mu=0,\\ \\log\\sigma^2=0\\), and it is never negative (option 2 is the negative KL). Option 3 replaces \\(\\sigma^2\\) by \\(\\log\\sigma^2\\). Option 4 sums over the batch instead of over the latent dimensions. Predicting <code>logvar</code> keeps \\(\\sigma^2=e^{\\text{logvar}}\\) positive without any constraint.`);

  add(7, 'Autoencoders', 3, 'concept',
    `An autoencoder has a linear encoder \\(\\mathbf z=\\mathbf W_e\\mathbf x\\) with \\(\\mathbf z\\in\\mathbb R^k\\) and a linear decoder \\(\\hat{\\mathbf x}=\\mathbf W_d\\mathbf z\\). It is trained with squared reconstruction error on centred data. What does it learn at the optimum?`,
    [`A decoder whose columns span the same subspace as the top \\(k\\) principal components (PCA). The columns themselves need not be the orthonormal principal directions.`,
     `Exactly the principal components, ordered by explained variance, as the columns of \\(\\mathbf W_d\\).`,
     `A curved manifold through the data, because composing two linear layers is non-linear.`,
     `The identity mapping, for any \\(k\\ge1\\).`],
    `Any invertible \\(k\\times k\\) matrix \\(\\mathbf M\\) can be inserted as \\(\\mathbf W_d\\mathbf M^{-1}\\mathbf M\\mathbf W_e\\) without changing the reconstruction, so only the subspace is identified. The identity is impossible when \\(k\\) is smaller than the input dimension. Non-linear autoencoders generalise PCA to curved manifolds.`);

  add(7, 'GANs', 3, 'concept',
    `Early in training, the real data and the generated samples lie on disjoint low-dimensional manifolds, and the discriminator becomes (near) perfect. What happens to the original minimax generator loss \\(\\log(1-D(G(\\mathbf z)))\\), and what is one motivation for the Wasserstein GAN?`,
    [`\\(D(G(\\mathbf z))\\approx0\\) everywhere, so the loss saturates and the generator gets almost no gradient (the Jensen–Shannon divergence is constant at \\(\\log2\\)). The Wasserstein distance still changes smoothly as the generated distribution moves towards the data.`,
     `The generator loss explodes to \\(-\\infty\\), so the generator's updates become huge. The Wasserstein GAN fixes this with gradient clipping.`,
     `The discriminator's gradients vanish, but the generator's gradients stay informative. The Wasserstein GAN removes the discriminator altogether.`,
     `Nothing happens, because a perfect discriminator gives the generator the most informative gradient.`],
    `For distributions with disjoint supports, the JS divergence is \\(\\log 2\\) no matter how far apart they are, so it carries no information about the direction to move in. The non-saturating loss \\(-\\log D(G(\\mathbf z))\\) helps in practice. WGAN replaces the JS divergence with the earth-mover distance, which is computed by a Lipschitz-constrained critic.`);

  add(7, 'GANs', 3, 'code',
    `<code>G</code> and <code>D</code> are the generator and discriminator, <code>D</code> outputs probabilities, <code>bce</code> is binary cross-entropy and <code>ones</code> is a tensor of "real" labels. Which snippet performs a correct (non-saturating) <b>generator</b> update?`,
    [code(`g_loss = bce(D(G(z)), ones)\ng_opt.zero_grad()\ng_loss.backward()\ng_opt.step()`),
     code(`g_loss = bce(D(G(z).detach()), ones)\ng_opt.zero_grad()\ng_loss.backward()\ng_opt.step()`),
     code(`g_loss = bce(D(G(z)), zeros)\ng_opt.zero_grad()\ng_loss.backward()\ng_opt.step()`),
     code(`g_loss = bce(D(G(z)), ones)\ng_opt.zero_grad()\ng_loss.backward()\nd_opt.step()`)],
    `The generator wants \\(D(G(\\mathbf z))\\) to be classified as real, so it minimises \\(-\\log D(G(\\mathbf z))\\) = BCE against <code>ones</code>. With <code>.detach()</code>, no gradient reaches <code>G</code> and the step does nothing. With <code>zeros</code>, the generator would learn to look <i>fake</i>. <code>d_opt.step()</code> would update the discriminator with the generator's objective. (The discriminator also gets gradients here, so zero them before its own update.)`);

  // ---------- Week 8: graph neural networks (extra) ----------
  add(8, 'Adjacency matrix', 1, 'concept',
    `Which matrix is a valid adjacency matrix of an <b>undirected</b> graph without self-loops?`,
    [`\\(\\begin{bmatrix}0&1&1\\\\1&0&0\\\\1&0&0\\end{bmatrix}\\)`,
     `\\(\\begin{bmatrix}0&1&1\\\\0&0&1\\\\1&0&0\\end{bmatrix}\\)`,
     `\\(\\begin{bmatrix}1&1&0\\\\1&1&1\\\\0&1&1\\end{bmatrix}\\)`,
     `\\(\\begin{bmatrix}0&2&1\\\\2&0&1\\\\1&1&0\\end{bmatrix}\\)`],
    `Undirected means \\(A_{ij}=A_{ji}\\) (symmetric); no self-loops means a zero diagonal; a simple graph has binary entries. Option 2 is not symmetric (it describes a directed graph), option 3 has self-loops, and option 4 has a weight of 2.`);

  add(8, 'Adjacency matrix', 1, 'calc',
    `A graph has \\(N=6\\) nodes, each with a feature vector of length \\(D=4\\), and 7 undirected edges. Using Prince's convention (one column per node), what are the shapes of the node-data matrix \\(\\mathbf X\\) and the adjacency matrix \\(\\mathbf A\\), and how many entries of \\(\\mathbf A\\) are 1?`,
    [`\\(\\mathbf X:4\\times6\\), \\(\\mathbf A:6\\times6\\), with 14 ones`,
     `\\(\\mathbf X:4\\times6\\), \\(\\mathbf A:6\\times6\\), with 7 ones`,
     `\\(\\mathbf X:6\\times4\\), \\(\\mathbf A:7\\times7\\), with 14 ones`,
     `\\(\\mathbf X:4\\times7\\), \\(\\mathbf A:6\\times6\\), with 7 ones`],
    `\\(\\mathbf X\\in\\mathbb R^{D\\times N}\\) and \\(\\mathbf A\\in\\mathbb R^{N\\times N}\\). Each undirected edge appears twice (\\(A_{ij}=A_{ji}=1\\)), giving \\(2\\cdot7=14\\) ones. (In PyTorch code nodes are often rows instead, \\(N\\times D\\).)`);

  add(8, 'GNN theory', 2, 'concept',
    `In Prince's convention, node data \\(\\mathbf X\\in\\mathbb R^{D\\times N}\\) has one column per node. The nodes are relabelled with a permutation matrix \\(\\mathbf P\\). How do \\(\\mathbf X\\) and \\(\\mathbf A\\) change?`,
    [`\\(\\mathbf X'=\\mathbf X\\mathbf P\\) and \\(\\mathbf A'=\\mathbf P^\\top\\mathbf A\\mathbf P\\)`,
     `\\(\\mathbf X'=\\mathbf P\\mathbf X\\) and \\(\\mathbf A'=\\mathbf P\\mathbf A\\)`,
     `\\(\\mathbf X'=\\mathbf X\\mathbf P\\) and \\(\\mathbf A'=\\mathbf A\\mathbf P\\)`,
     `\\(\\mathbf X'=\\mathbf X\\) and \\(\\mathbf A'=\\mathbf P^\\top\\mathbf A\\mathbf P\\)`],
    `Right-multiplying by \\(\\mathbf P\\) permutes the columns (nodes) of \\(\\mathbf X\\). For \\(\\mathbf A\\), both the rows and the columns index nodes, so both are permuted. \\(\\mathbf A\\mathbf P\\) alone would make the matrix inconsistent (and in general no longer symmetric). A GCN layer satisfies \\(\\mathbf H'_{k+1}=\\mathbf H_{k+1}\\mathbf P\\): it is equivariant.`);

  add(8, 'GNN theory', 1, 'concept',
    `In a general message-passing layer, each node combines its own embedding with an aggregate of its neighbours' messages. Which part <b>must</b> be invariant to the order in which the neighbours are listed?`,
    [`The aggregation over the neighbours (e.g. sum, mean or max).`,
     `The update function (e.g. an MLP) that combines the node's own embedding with the aggregate.`,
     `The weight matrix, which must be symmetric.`,
     `The loss function.`],
    `The neighbours of a node form an unordered set (a multiset of embeddings), so the aggregation must give the same result for any ordering. The update is applied to a single fixed pair (own embedding, aggregate) and can be any function; using the same function for every node makes the whole layer permutation equivariant.`);

  add(8, 'GNN theory', 3, 'concept',
    `Node \\(u\\) has two neighbours, both with embedding \\(\\mathbf a\\). Node \\(v\\) has one neighbour with embedding \\(\\mathbf a\\). Aggregation is over neighbours only (no self term). Which aggregation functions give <b>different</b> results for \\(u\\) and \\(v\\)?`,
    [`Only sum aggregation.`,
     `Sum and mean aggregation.`,
     `Sum, mean and max aggregation.`,
     `None: every permutation-invariant aggregation gives the same result here.`],
    `Sum: \\(2\\mathbf a\\) vs \\(\\mathbf a\\). Mean: \\(\\mathbf a\\) vs \\(\\mathbf a\\). Max: \\(\\mathbf a\\) vs \\(\\mathbf a\\). Mean and max only see the <i>distribution</i> or the <i>set</i> of neighbour embeddings, not how many of each there are. This is why the Graph Isomorphism Network (GIN) uses sum aggregation: it can be injective on multisets, which makes it the most expressive message-passing choice.`);

  add(8, 'GNN theory', 3, 'concept',
    `All nodes have the same input features. Graph \\(G_1\\) consists of two disjoint triangles, and \\(G_2\\) is a single cycle of 6 nodes. A message-passing GNN with any number of layers is applied, followed by sum pooling. What happens?`,
    [`The two graphs get identical outputs: every node in both graphs has degree 2 and receives identical messages at every layer, so all node embeddings coincide.`,
     `The outputs differ after 3 layers, because nodes in a triangle receive their own message back via the cycle.`,
     `The outputs differ, because \\(G_1\\) has two connected components, which the pooling detects.`,
     `The outputs differ, because the graphs have different numbers of edges.`],
    `Both graphs are 2-regular with 6 nodes and 6 edges. By induction, all nodes start equal and every node aggregates two identical neighbour embeddings, so all nodes stay equal. Standard message passing is at most as powerful as the 1-dimensional Weisfeiler–Lehman test, which cannot tell these graphs apart. Remedies include random or positional node features and higher-order GNNs.`);

  add(8, 'GNN theory', 3, 'concept',
    `A GNN predicts a molecule's <b>total mass</b> (the sum of its atoms' masses) from one-hot atom-type node features. Which graph-level readout is best suited, and why?`,
    [`Sum pooling: the target grows with the number of atoms, and mean pooling gives the same output for a molecule and for a molecule with the same proportions of atoms but twice as many of each.`,
     `Mean pooling: it is the only readout that is permutation invariant.`,
     `Max pooling: it selects the heaviest atom, which determines the total mass.`,
     `Taking the embedding of node 1: all nodes contain the same information after message passing.`],
    `Sum, mean and max are all permutation invariant. Mean pooling normalises away the size of the graph, which suits <i>intensive</i> properties (e.g. average polarity). For <i>extensive</i> properties that scale with the number of nodes, sum pooling is the natural choice.`);

  add(8, 'GNN theory', 2, 'code',
    `Transductive node classification: <code>out = model(X, A)</code> returns logits of shape <code>[N, C]</code> for <b>all</b> nodes in the graph. Only the nodes in the boolean mask <code>train_mask</code> (shape <code>[N]</code>) have training labels in <code>y</code> (shape <code>[N]</code>). Which loss is correct?`,
    [ic(`loss = F.cross_entropy(out[train_mask], y[train_mask])`),
     ic(`loss = F.cross_entropy(model(X[train_mask], A), y[train_mask])`),
     ic(`loss = F.cross_entropy(out, y)`),
     ic(`loss = F.cross_entropy(out[train_mask], y)`)],
    `Run the forward pass on the whole graph, so that the unlabelled nodes still pass messages, and compute the loss only on the labelled nodes. Option 2 removes nodes so they no longer match <code>A</code>. Option 3 trains on validation/test labels. Option 4 has mismatched shapes.`);

  add(8, 'GNN theory', 2, 'concept',
    `You want to train a GCN on mini-batches of 32 molecules that each have a different number of atoms, using one forward pass per batch. What is the standard approach?`,
    [`Merge them into one large graph: concatenate the node features, place the adjacency matrices on the diagonal of a block-diagonal matrix (so the graphs stay disconnected), and record which graph each node belongs to for pooling.`,
     `Connect the first node of every molecule to all others, so information can flow between the graphs.`,
     `Resize the weight matrices of the GCN for every molecule so that they match its number of nodes.`,
     `It is not possible; graphs of different sizes must always be processed one at a time.`],
    `Because the layer weights do not depend on \\(N\\), one large disconnected graph is processed exactly as the individual graphs would be: no messages cross the block boundaries. Graph-level readouts then pool per graph using the batch-assignment vector (as in PyTorch Geometric).`);

  add(8, 'GNN theory', 2, 'code',
    `Graph libraries often store the edges as an <code>edge_index</code> tensor of (source, target) node pairs, with one column per <b>directed</b> edge. What is the shape of <code>edge_index</code> for an undirected graph with 9 nodes and 12 edges?`,
    [`<code>[2, 24]</code>`, `<code>[2, 12]</code>`, `<code>[9, 9]</code>`, `<code>[12, 2]</code>`],
    `Each undirected edge is stored in both directions so that messages flow both ways: \\(2\\cdot12=24\\) columns. This sparse format needs \\(O(E)\\) memory instead of the \\(O(N^2)\\) of a dense adjacency matrix, which matters for large, sparse graphs.`);

  add(8, 'GNN theory', 2, 'concept',
    `A GNN for <b>link prediction</b> scores a node pair by \\(\\sigma(\\mathbf h_m^\\top\\mathbf h_n)\\) and is trained with binary cross-entropy. Why do we also sample <b>negative</b> pairs (node pairs without an edge) during training?`,
    [`With only positive examples, the loss is minimised by predicting "edge" for every pair, e.g. by making all embeddings large and aligned. Negatives teach the model to tell connected pairs from unconnected ones.`,
     `Negative pairs make the adjacency matrix symmetric.`,
     `Negative sampling is needed to make the GNN permutation invariant.`,
     `Negative pairs replace the message-passing step, which is too expensive.`],
    `There are \\(O(N^2)\\) unconnected pairs, so we sample a manageable number of them instead of using all. The edges being predicted must also be removed from the graph that is used for message passing, otherwise the target leaks into the input.`);

  add(8, 'GNN theory', 3, 'concept',
    `Mean aggregation over a node and its neighbours (no weights, no non-linearity) is applied repeatedly to scalar node features on a <b>connected</b> graph. What do the node values converge to as the number of layers goes to infinity?`,
    [`The same value at every node: a weighted average of the initial features, where node \\(j\\) has weight proportional to its degree plus one.`,
     `The plain (unweighted) mean of the initial features, at every node.`,
     `Zero at every node.`,
     `Each node keeps its own initial value, because the self-loop dominates.`],
    `One step multiplies by the row-stochastic matrix \\(\\mathbf M=\\tilde{\\mathbf D}^{-1}(\\mathbf A+\\mathbf I)\\). The self-loops make it aperiodic, so \\(\\mathbf M^k\\to\\mathbf 1\\boldsymbol\\pi^\\top\\) with \\(\\pi_j\\propto\\tilde d_j=d_j+1\\). Every node ends up with \\(\\sum_j\\pi_jx_j\\). This is the extreme form of over-smoothing. The plain mean is only reached for regular graphs.`);

  add(8, 'GNN theory', 3, 'concept',
    `A graph has no node features, so a GCN is given one-hot node IDs as input (\\(\\mathbf X=\\mathbf I_N\\)). What is a consequence?`,
    [`The first weight matrix effectively becomes a learned embedding for each node (\\(D_1\\times N\\) parameters), so the model is tied to this particular graph and cannot be applied to new nodes or graphs (it is transductive).`,
     `The GCN can no longer use the adjacency matrix.`,
     `The number of parameters becomes independent of the input dimension.`,
     `All node embeddings become identical after the first layer.`],
    `\\(\\boldsymbol\\Omega_0\\mathbf I=\\boldsymbol\\Omega_0\\), so column \\(n\\) of \\(\\boldsymbol\\Omega_0\\) is node \\(n\\)'s own embedding. This works for a single graph (e.g. semi-supervised node classification), but an unseen node has no column. Constant features or structural features (degree, random-walk statistics) keep the model inductive.`);

  add(8, 'Adjacency matrix', 2, 'concept',
    `A <b>directed</b> graph has \\(A_{mn}=1\\) if there is an edge from node \\(m\\) to node \\(n\\). Node embeddings are the columns of \\(\\mathbf H\\) (Prince's convention). What does column \\(n\\) of \\(\\mathbf H\\mathbf A\\) contain?`,
    [`The sum of the embeddings of the nodes with an edge <i>into</i> \\(n\\) (its in-neighbours).`,
     `The sum of the embeddings of the nodes that \\(n\\) points <i>to</i> (its out-neighbours).`,
     `The sum of the embeddings of all nodes connected to \\(n\\) in either direction.`,
     `The embedding of node \\(n\\) multiplied by its out-degree.`],
    `\\((\\mathbf H\\mathbf A)_{:,n}=\\sum_m\\mathbf h_mA_{mn}\\), which sums over all \\(m\\) with an edge \\(m\\to n\\). Using \\(\\mathbf A^\\top\\) aggregates over out-neighbours, and \\(\\mathbf A+\\mathbf A^\\top\\) treats the graph as undirected. For undirected graphs \\(\\mathbf A\\) is symmetric and the distinction disappears.`);

  // =====================================================================
  // EXAM-STYLE PYTORCH CODE SNIPPET SET (Weeks 1–8)
  // Appended here so all existing question IDs stay unchanged.
  // =====================================================================

  // ---------- Week 1: FNN & PyTorch basics ----------
  add(1, 'PyTorch networks', 1, 'code',
    `You want to define a custom linear layer inside an <code>nn.Module</code> so that its weights are included in <code>model.parameters()</code> and updated by the optimiser. Which snippet is correct?`,
    [code(`class MyLayer(nn.Module):\n    def __init__(self, d_in, d_out):\n        super().__init__()\n        self.W = nn.Parameter(torch.randn(d_out, d_in))\n    def forward(self, x):\n        return x @ self.W.T`),
     code(`class MyLayer(nn.Module):\n    def __init__(self, d_in, d_out):\n        super().__init__()\n        self.W = torch.randn(d_out, d_in, requires_grad=True)\n    def forward(self, x):\n        return x @ self.W.T`),
     code(`class MyLayer(nn.Module):\n    def __init__(self, d_in, d_out):\n        self.W = nn.Parameter(torch.randn(d_out, d_in))\n    def forward(self, x):\n        return x @ self.W.T`),
     code(`class MyLayer(nn.Module):\n    def __init__(self, d_in, d_out):\n        super().__init__()\n        self.W = nn.Parameter(torch.randn(d_in, d_out))\n    def forward(self, x):\n        return x @ self.W.T`)],
    `Assigning a plain tensor (even with <code>requires_grad=True</code>) does <b>not</b> register it in <code>model.parameters()</code> — you must wrap it in <code>nn.Parameter(...)</code>. Calling <code>super().__init__()</code> is mandatory before assigning parameters/submodules, and <code>x @ self.W.T</code> requires <code>W</code> to have shape <code>[d_out, d_in]</code>.`);

  add(1, 'PyTorch tensors', 1, 'code',
    `A classifier outputs logits of shape <code>[B, C]</code> (batch size <code>B</code>, <code>C</code> classes). Which line converts each example's logits into a class probability distribution that sums to 1?`,
    [ic(`probs = torch.softmax(logits, dim=1)`),
     ic(`probs = torch.softmax(logits, dim=0)`),
     ic(`probs = torch.sigmoid(logits)`),
     ic(`probs = logits / logits.sum(dim=1, keepdim=True)`)],
    `Classes lie along dimension 1 (or <code>-1</code>), so <code>dim=1</code> normalises each row to sum to 1. <code>dim=0</code> normalises across the <i>batch</i>; <code>sigmoid</code> produces independent probabilities in (0, 1) that need not sum to 1; dividing raw logits fails when logits are negative or sum to 0.`);

  add(1, 'PyTorch networks', 1, 'code',
    `You want a fully connected network for <b>regression</b> mapping <code>[B, 10]</code> to a real-valued scalar target \\(y\\in\\mathbb R\\) (which can be positive or negative) through one hidden layer of 32 ReLU units. Which snippet is appropriate?`,
    [code(`nn.Sequential(\n    nn.Linear(10, 32),\n    nn.ReLU(),\n    nn.Linear(32, 1),\n)`),
     code(`nn.Sequential(\n    nn.Linear(10, 32),\n    nn.ReLU(),\n    nn.Linear(32, 1),\n    nn.ReLU(),\n)`),
     code(`nn.Sequential(\n    nn.Linear(10, 32),\n    nn.ReLU(),\n    nn.Linear(32, 1),\n    nn.Sigmoid(),\n)`),
     code(`nn.Sequential(\n    nn.Linear(10, 32),\n    nn.ReLU(),\n    nn.Linear(32, 1),\n    nn.Softmax(dim=1),\n)`)],
    `Unconstrained real regression needs <b>no</b> output activation. A final <code>ReLU</code> can never output negative numbers, <code>Sigmoid</code> restricts outputs to (0, 1), and <code>Softmax(dim=1)</code> on a single output always produces 1.`);

  add(1, 'PyTorch tensors', 1, 'code',
    `Given classification logits <code>out</code> of shape <code>[B, C]</code> and integer ground-truth labels <code>y</code> of shape <code>[B]</code>, which snippet computes the batch classification accuracy (a float between 0 and 1)?`,
    [ic(`acc = (out.argmax(dim=1) == y).float().mean()`),
     ic(`acc = (out.argmax(dim=0) == y).float().mean()`),
     ic(`acc = (out == y).float().mean()`),
     ic(`acc = (torch.max(out, dim=1)[0] == y).float().mean()`)],
    `<code>out.argmax(dim=1)</code> (equivalently <code>torch.max(out, dim=1)[1]</code>) picks the predicted class index per example, giving shape <code>[B]</code>. <code>torch.max(out, dim=1)[0]</code> returns the <i>maximum logit values</i>, not the class indices, and <code>dim=0</code> takes the argmax across the batch.`);

  // ---------- Week 2: Losses, Autograd & Init ----------
  add(2, 'Loss functions', 1, 'code',
    `A network maps inputs of shape <code>[B, 5]</code> to two outputs <code>y</code> of shape <code>[B, 2]</code>, where <code>y[:, 0]</code> predicts the Gaussian mean \\(\\mu\\) and <code>y[:, 1]</code> predicts the <b>log-variance</b> \\(\\log\\sigma^2\\) for scalar targets <code>target</code> of shape <code>[B]</code>. Recall \\(-\\log p(t\\mid\\mu,\\sigma^2)=\\frac12\\log\\sigma^2+\\frac{(t-\\mu)^2}{2\\sigma^2}+\\text{const}\\). Which snippet implements this correctly?`,
    [code(`model = nn.Sequential(nn.Linear(5, 16), nn.ReLU(), nn.Linear(16, 2))\ndef loss(y, target):\n    mu, logvar = y[:, 0], y[:, 1]\n    return (0.5 * (logvar + (target - mu)**2 / torch.exp(logvar))).mean()`),
     code(`model = nn.Sequential(nn.Linear(5, 16), nn.ReLU(), nn.Linear(16, 2))\ndef loss(y, target):\n    mu, logvar = y[:, 0], y[:, 1]\n    return (logvar + 0.5 * (target - mu)**2 / torch.exp(logvar)).mean()`),
     code(`model = nn.Sequential(nn.Linear(5, 16), nn.ReLU(), nn.Linear(16, 2), nn.Softplus())\ndef loss(y, target):\n    mu, logvar = y[:, 0], y[:, 1]\n    return (0.5 * (logvar + (target - mu)**2 / torch.exp(logvar))).mean()`),
     code(`model = nn.Sequential(nn.Linear(5, 16), nn.ReLU(), nn.Linear(16, 2))\ndef loss(y, target):\n    mu, logvar = y[:, 0], y[:, 1]\n    return (0.5 * (logvar + ((target - mu) / torch.exp(logvar))**2)).mean()`)],
    `With \\(\\text{logvar}=\\log\\sigma^2\\), we have \\(\\sigma^2=\\exp(\\text{logvar})>0\\) and \\(\\log\\sigma=\\frac12\\text{logvar}\\), so the NLL is \\(\\frac12\\big(\\text{logvar}+(t-\\mu)^2/\\exp(\\text{logvar})\\big)\\). Omitting <code>0.5</code> on <code>logvar</code> confuses \\(\\log\\sigma^2\\) with \\(\\log\\sigma\\); putting <code>nn.Softplus()</code> on the layer constrains both \\(\\mu>0\\) and \\(\\sigma^2>1\\); squaring <code>torch.exp(logvar)</code> divides by \\(\\sigma^4\\) instead of \\(\\sigma^2\\).`);

  add(2, 'Loss functions', 2, 'code',
    `You predict non-negative integer counts <code>target</code> (shape <code>[B]</code>) from inputs <code>[B, 6]</code> using a Poisson model (Prince ch. 5): \\(-\\log p(y\\mid\\lambda)=\\lambda-y\\log\\lambda+\\text{const}\\) with rate \\(\\lambda>0\\). Which snippet implements this correctly?`,
    [code(`model = nn.Sequential(nn.Linear(6, 16), nn.ReLU(), nn.Linear(16, 1))\ndef loss(out, target):\n    log_lam = out.squeeze(-1)\n    return (torch.exp(log_lam) - target * log_lam).mean()`),
     code(`model = nn.Sequential(nn.Linear(6, 16), nn.ReLU(), nn.Linear(16, 1))\ndef loss(out, target):\n    lam = out.squeeze(-1)\n    return (lam - target * torch.log(lam)).mean()`),
     code(`model = nn.Sequential(nn.Linear(6, 16), nn.ReLU(), nn.Linear(16, 1), nn.Sigmoid())\ndef loss(out, target):\n    lam = out.squeeze(-1)\n    return (lam - target * torch.log(lam)).mean()`),
     code(`model = nn.Sequential(nn.Linear(6, 16), nn.ReLU(), nn.Linear(16, 1))\ndef loss(out, target):\n    log_lam = out.squeeze(-1)\n    return (torch.exp(log_lam) + target * log_lam).mean()`)],
    `Letting the network output \\(\\log\\lambda\\) ensures \\(\\lambda=\\exp(\\log\\lambda)>0\\) without bounding \\(\\lambda\\) above (unlike <code>Sigmoid</code>, which caps \\(\\lambda\\le1\\)). Substituting \\(\\log\\lambda\\) gives \\(\\exp(\\log\\lambda)-y\\log\\lambda\\) (note the minus sign).`);

  add(2, 'PyTorch losses', 2, 'code',
    `Which combination of final layer and loss function is mathematically equivalent to raw logits followed by <code>nn.CrossEntropyLoss()</code>?`,
    [code(`out = nn.LogSoftmax(dim=1)(logits)\nloss = nn.NLLLoss()(out, target)`),
     code(`out = nn.Softmax(dim=1)(logits)\nloss = nn.NLLLoss()(out, target)`),
     code(`out = nn.LogSoftmax(dim=1)(logits)\nloss = nn.CrossEntropyLoss()(out, target)`),
     code(`out = nn.Sigmoid()(logits)\nloss = nn.NLLLoss()(out, target)`)],
    `In PyTorch, <code>nn.CrossEntropyLoss</code> is literally <code>nn.LogSoftmax(dim=1)</code> followed by <code>nn.NLLLoss</code>. Passing plain probabilities from <code>Softmax</code> into <code>NLLLoss</code> omits the logarithm; passing <code>LogSoftmax</code> into <code>CrossEntropyLoss</code> applies log-softmax twice.`);

  add(2, 'Initialisation', 1, 'code',
    `You want to initialise the weight matrix of a <code>nn.Linear</code> layer followed by a <b>ReLU</b> activation from a zero-mean normal distribution with variance \\(\\sigma^2=2/D_{\\text{in}}\\) so that forward activation variance stays constant. Which PyTorch call does this?`,
    [ic(`nn.init.kaiming_normal_(layer.weight, mode='fan_in', nonlinearity='relu')`),
     ic(`nn.init.kaiming_normal_(layer.weight, mode='fan_out', nonlinearity='relu')`),
     ic(`nn.init.xavier_normal_(layer.weight)`),
     ic(`nn.init.kaiming_normal_(layer.weight, mode='fan_in', nonlinearity='sigmoid')`)],
    `<code>kaiming_normal_</code> with <code>mode='fan_in'</code> and <code>nonlinearity='relu'</code> sets \\(\\sigma^2=\\text{gain}^2/D_{\\text{in}}=2/D_{\\text{in}}\\) (He forward initialisation). <code>mode='fan_out'</code> uses \\(D_{\\text{out}}\\) (backward pass); <code>xavier_normal_</code> uses \\(2/(D_{\\text{in}}+D_{\\text{out}})\\) (for linear/tanh); <code>nonlinearity='sigmoid'</code> uses gain 1 instead of \\(\\sqrt 2\\).`);

  add(2, 'PyTorch losses', 2, 'code',
    `A regression model outputs <code>pred</code> of shape <code>[32, 1]</code>, while <code>target</code> has shape <code>[32]</code>. Consider:${code(`loss = ((pred - target) ** 2).mean()`)}What happens?`,
    [`<code>pred - target</code> silently broadcasts to shape <code>[32, 32]</code>, computing all pairwise squared differences instead of per-example errors. Fix with <code>pred.squeeze(-1) - target</code>.`,
     `PyTorch raises a <code>RuntimeError</code> because <code>[32, 1]</code> and <code>[32]</code> do not match.`,
     `PyTorch automatically squeezes <code>pred</code> to <code>[32]</code> and computes the standard MSE.`,
     `Only the first element of <code>target</code> is subtracted from every prediction.`],
    `Broadcasting aligns <code>[32, 1]</code> with <code>[1, 32]</code> → <code>[32, 32]</code>! This is one of the nastiest silent bugs in PyTorch regression code. Even <code>nn.MSELoss()(pred, target)</code> broadcasts (with a warning). Always make shapes match explicitly.`);

  add(2, 'Training loop', 2, 'code',
    `Spot the bug in this PyTorch training loop:${code(`for x, y in train_loader:\n    out = model(x)\n    loss = criterion(out, y)\n    loss.backward()\n    optimizer.zero_grad()\n    optimizer.step()`)}What happens during training?`,
    [`The model parameters are never updated meaningfully (effectively zero gradient), because <code>zero_grad()</code> erases the freshly computed gradients right before <code>optimizer.step()</code>.`,
     `Gradients accumulate across batches and explode.`,
     `PyTorch raises an error because <code>zero_grad()</code> cannot be called after <code>backward()</code>.`,
     `Nothing is wrong: <code>zero_grad()</code> only clears gradients from the previous batch.`],
    `<code>optimizer.zero_grad()</code> sets every parameter's <code>.grad</code> to 0/None immediately. Calling it between <code>backward()</code> and <code>step()</code> wipes out the gradients you just computed! Move <code>optimizer.zero_grad()</code> before <code>loss.backward()</code> (or after <code>optimizer.step()</code>).`);

  // ---------- Week 3: Regularisation, BatchNorm & ResNets ----------
  add(3, 'Residual networks', 2, 'code',
    `A convolutional ResNet downsampling block maps <code>[B, 64, 32, 32]</code> to <code>[B, 128, 16, 16]</code>. Which snippet implements the skip connection correctly?`,
    [code(`class DownBlock(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.main = nn.Sequential(\n            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),\n            nn.BatchNorm2d(128),\n            nn.ReLU(),\n            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False),\n            nn.BatchNorm2d(128),\n        )\n        self.skip = nn.Conv2d(64, 128, kernel_size=1, stride=2, bias=False)\n    def forward(self, x):\n        return F.relu(self.main(x) + self.skip(x))`),
     code(`class DownBlock(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.main = nn.Sequential(\n            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),\n            nn.BatchNorm2d(128),\n            nn.ReLU(),\n        )\n    def forward(self, x):\n        return F.relu(self.main(x) + x)`),
     code(`class DownBlock(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.main = nn.Sequential(\n            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),\n            nn.BatchNorm2d(128),\n        )\n        self.skip = nn.Conv2d(64, 128, kernel_size=1, stride=1)\n    def forward(self, x):\n        return F.relu(self.main(x) + self.skip(x))`),
     code(`class DownBlock(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.main = nn.Sequential(\n            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),\n            nn.BatchNorm2d(128),\n        )\n        self.skip = nn.Conv2d(128, 64, kernel_size=1, stride=2)\n    def forward(self, x):\n        return F.relu(self.main(x) + self.skip(x))`)],
    `The main branch halves spatial resolution (<code>stride=2</code>) and doubles channels (64 → 128). The skip branch must match both: a 1×1 convolution with <code>64 → 128</code> and <code>stride=2</code>. Raw <code>+ x</code> or <code>stride=1</code> causes a shape mismatch.`);

  add(3, 'Dropout', 1, 'code',
    `You want to add dropout (\\(p=0.5\\)) to regularise a 10-class MLP trained with <code>nn.CrossEntropyLoss()</code>. Which placement is best?`,
    [code(`nn.Sequential(\n    nn.Linear(784, 256),\n    nn.ReLU(),\n    nn.Dropout(0.5),\n    nn.Linear(256, 10),\n)`),
     code(`nn.Sequential(\n    nn.Linear(784, 256),\n    nn.ReLU(),\n    nn.Linear(256, 10),\n    nn.Dropout(0.5),\n)`),
     code(`nn.Sequential(\n    nn.Linear(784, 256),\n    nn.ReLU(),\n    nn.Linear(256, 10),\n    nn.Softmax(dim=1),\n    nn.Dropout(0.5),\n)`),
     code(`nn.Sequential(\n    nn.Dropout(0.5),\n    nn.Linear(784, 256),\n    nn.ReLU(),\n    nn.Linear(256, 10),\n    nn.Dropout(0.5),\n)`)],
    `Dropout belongs on hidden representations, <b>never</b> after the final output layer: zeroing out class logits directly corrupts predictions and the cross-entropy loss (and option 3 also puts a <code>Softmax</code> before <code>CrossEntropyLoss</code>).`);

  add(3, 'Dropout', 1, 'code',
    `Which validation function evaluates a model containing <code>BatchNorm</code> and <code>Dropout</code> layers properly and leaves it ready for the next training epoch?`,
    [code(`def evaluate(model, val_loader):\n    model.eval()\n    correct, total = 0, 0\n    with torch.no_grad():\n        for x, y in val_loader:\n            preds = model(x).argmax(dim=1)\n            correct += (preds == y).sum().item()\n            total += y.size(0)\n    model.train()\n    return correct / total`),
     code(`def evaluate(model, val_loader):\n    correct, total = 0, 0\n    with torch.no_grad():\n        for x, y in val_loader:\n            preds = model(x).argmax(dim=1)\n            correct += (preds == y).sum().item()\n            total += y.size(0)\n    return correct / total`),
     code(`def evaluate(model, val_loader):\n    model.eval()\n    correct, total = 0, 0\n    for x, y in val_loader:\n        preds = model(x).argmax(dim=1)\n        correct += (preds == y).sum().item()\n        total += y.size(0)\n    return correct / total`),
     code(`def evaluate(model, val_loader):\n    model.eval()\n    with torch.no_grad():\n        for x, y in val_loader:\n            loss = F.cross_entropy(model(x), y)\n            loss.backward()\n    model.train()`)],
    `Proper evaluation uses <b>both</b> <code>model.eval()</code> (disables dropout and freezes batch-norm stats) and <code>with torch.no_grad():</code> (skips building the autograd graph), then restores <code>model.train()</code> before training resumes. Calling <code>loss.backward()</code> inside <code>no_grad()</code> raises an error.`);

  add(3, 'Regularisation', 1, 'code',
    `Instead of using the optimiser's <code>weight_decay</code> argument, you want to add an explicit L2 regularisation penalty \\(\\frac{\\lambda}{2}\\sum_i \\phi_i^2\\) to the data loss <code>loss</code> in PyTorch. Which snippet is correct?`,
    [code(`l2 = sum((p ** 2).sum() for p in model.parameters())\ntotal_loss = loss + 0.5 * lam * l2`),
     code(`l2 = sum(p.sum() for p in model.parameters())\ntotal_loss = loss + 0.5 * lam * l2`),
     code(`l2 = sum((p ** 2).sum() for p in model.parameters())\ntotal_loss = loss - 0.5 * lam * l2`),
     code(`total_loss = loss + 0.5 * lam * (out ** 2).sum()`)],
    `L2 regularisation adds \\(+\\frac{\\lambda}{2}\\sum \\phi_i^2\\) over all model parameters to the data loss. Omitting <code>** 2</code> sums signed weights (pushing them to \\(-\\infty\\)); subtracting the penalty encourages weights to grow without bound; penalising <code>out ** 2</code> shrinks activations rather than weights.`);

  add(3, 'Batch normalisation', 2, 'code',
    `An activation tensor <code>x</code> from a 1D convolutional layer has shape <code>[B, C, L]</code> where <code>B=16, C=32, L=50</code>. Which layer normalises each channel across the batch and length dimensions?`,
    [ic(`nn.BatchNorm1d(32)`),
     ic(`nn.BatchNorm1d(50)`),
     ic(`nn.BatchNorm2d(32)`),
     ic(`nn.LayerNorm(32)`)],
    `<code>nn.BatchNorm1d(num_features)</code> expects shape <code>[B, C]</code> or <code>[B, C, L]</code> and normalises each of the <code>C=32</code> channels across <code>B</code> (and <code>L</code>). <code>BatchNorm2d</code> requires 4D input <code>[B, C, H, W]</code>, and <code>LayerNorm(32)</code> would expect 32 as the <i>last</i> dimension.`);

  // ---------- Week 4: CNNs & Transfer Learning ----------
  add(4, 'CNN design', 1, 'code',
    `You want a CNN classifier that accepts RGB images of <b>arbitrary</b> height and width (e.g. both 32×32 and 224×224) and outputs logits for 10 classes. Which snippet achieves this?`,
    [code(`nn.Sequential(\n    nn.Conv2d(3, 16, kernel_size=3, padding=1),\n    nn.ReLU(),\n    nn.Conv2d(16, 32, kernel_size=3, padding=1),\n    nn.ReLU(),\n    nn.AdaptiveAvgPool2d(1),\n    nn.Flatten(),\n    nn.Linear(32, 10),\n)`),
     code(`nn.Sequential(\n    nn.Conv2d(3, 16, kernel_size=3, padding=1),\n    nn.ReLU(),\n    nn.Conv2d(16, 32, kernel_size=3, padding=1),\n    nn.ReLU(),\n    nn.MaxPool2d(2),\n    nn.Flatten(),\n    nn.Linear(32 * 16 * 16, 10),\n)`),
     code(`nn.Sequential(\n    nn.Conv2d(3, 16, kernel_size=3, padding=1),\n    nn.ReLU(),\n    nn.Conv2d(16, 32, kernel_size=3, padding=1),\n    nn.ReLU(),\n    nn.AdaptiveAvgPool2d(1),\n    nn.Linear(32, 10),\n)`),
     code(`nn.Sequential(\n    nn.Conv2d(3, 16, kernel_size=3, padding=1),\n    nn.ReLU(),\n    nn.AdaptiveAvgPool2d(1),\n    nn.Flatten(),\n    nn.Linear(10, 16),\n)`)],
    `<code>nn.AdaptiveAvgPool2d(1)</code> collapses any <code>[B, 32, H, W]</code> to <code>[B, 32, 1, 1]</code> (global average pooling), and <code>nn.Flatten()</code> turns it into <code>[B, 32]</code> for <code>nn.Linear(32, 10)</code>. Option 2 hard-codes 32×32 images; option 3 forgets <code>Flatten</code> (passing <code>[B, 32, 1, 1]</code> into <code>Linear(32, 10)</code> fails); option 4 swaps <code>Linear</code> dims.`);

  add(4, 'Transfer learning', 2, 'code',
    `You load a pre-trained ResNet18 and want to <b>fine-tune the entire network</b> on a 5-class dataset (updating all layers, not just the new head). Which snippet does this?`,
    [code(`model = models.resnet18(weights='DEFAULT')\nmodel.fc = nn.Linear(model.fc.in_features, 5)\noptimizer = torch.optim.Adam(model.parameters(), lr=1e-4)`),
     code(`model = models.resnet18(weights='DEFAULT')\nfor p in model.parameters():\n    p.requires_grad = False\nmodel.fc = nn.Linear(model.fc.in_features, 5)\noptimizer = torch.optim.Adam(model.fc.parameters(), lr=1e-4)`),
     code(`model = models.resnet18(weights='DEFAULT')\nmodel.fc = nn.Linear(5, model.fc.out_features)\noptimizer = torch.optim.Adam(model.parameters(), lr=1e-4)`),
     code(`model = models.resnet18(weights='DEFAULT')\nmodel.fc = nn.Linear(model.fc.in_features, 5)\noptimizer = torch.optim.Adam(model.fc.parameters(), lr=1e-4)`)],
    `Replacing <code>model.fc</code> adapts the output to 5 classes while keeping <code>requires_grad=True</code> on all layers, and passing <code>model.parameters()</code> lets the optimiser update the entire network (usually with a smaller learning rate). Options 2 and 4 only train <code>model.fc</code>.`);

  add(4, 'CNN design', 2, 'code',
    `You want a 2-layer CNN that classifies inputs of shape <code>[B, 3, 16, 16]</code> into 10 classes. Only <b>one</b> of the snippets below runs without a shape or channel mismatch error. Which one?`,
    [code(`nn.Sequential(\n    nn.Conv2d(3, 16, kernel_size=3, padding=1),\n    nn.ReLU(),\n    nn.MaxPool2d(2),\n    nn.Conv2d(16, 32, kernel_size=3, padding=1),\n    nn.ReLU(),\n    nn.MaxPool2d(2),\n    nn.Flatten(),\n    nn.Linear(32 * 4 * 4, 10),\n)`),
     code(`nn.Sequential(\n    nn.Conv2d(3, 16, kernel_size=3, padding=1),\n    nn.ReLU(),\n    nn.MaxPool2d(2),\n    nn.Conv2d(8, 32, kernel_size=3, padding=1),\n    nn.ReLU(),\n    nn.MaxPool2d(2),\n    nn.Flatten(),\n    nn.Linear(32 * 4 * 4, 10),\n)`),
     code(`nn.Sequential(\n    nn.Conv2d(3, 16, kernel_size=3, padding=1),\n    nn.ReLU(),\n    nn.MaxPool2d(2),\n    nn.Conv2d(16, 32, kernel_size=3, padding=1),\n    nn.ReLU(),\n    nn.MaxPool2d(2),\n    nn.Flatten(),\n    nn.Linear(32 * 8 * 8, 10),\n)`),
     code(`nn.Sequential(\n    nn.Conv2d(3, 16, kernel_size=3, padding=1),\n    nn.ReLU(),\n    nn.MaxPool2d(2),\n    nn.Conv2d(16, 32, kernel_size=3, padding=0),\n    nn.ReLU(),\n    nn.MaxPool2d(2),\n    nn.Flatten(),\n    nn.Linear(32 * 4 * 4, 10),\n)`)],
    `Track <code>[C, H, W]</code>: <code>[3, 16, 16]</code> → conv1 (k=3, p=1) → <code>[16, 16, 16]</code> → pool(2) → <code>[16, 8, 8]</code> → conv2 (in=16, out=32, k=3, p=1) → <code>[32, 8, 8]</code> → pool(2) → <code>[32, 4, 4]</code> → flatten → <code>32×4×4 = 512</code>. Option 2 has a channel mismatch (16 vs 8); option 3 forgets the second pooling; option 4 uses <code>padding=0</code> on conv2, shrinking 8→6→3 so flattened size is <code>32×3×3 = 288</code>.`);

  add(4, 'Conv parameters', 2, 'code',
    `Which snippet implements a <b>depthwise separable</b> 3×3 convolution mapping <code>C_in</code> channels to <code>C_out</code> channels (preserving spatial size)?`,
    [code(`nn.Sequential(\n    nn.Conv2d(C_in, C_in, kernel_size=3, padding=1, groups=C_in),\n    nn.Conv2d(C_in, C_out, kernel_size=1),\n)`),
     code(`nn.Sequential(\n    nn.Conv2d(C_in, C_out, kernel_size=3, padding=1),\n    nn.Conv2d(C_out, C_out, kernel_size=1),\n)`),
     code(`nn.Sequential(\n    nn.Conv2d(C_in, C_out, kernel_size=3, padding=1, groups=C_out),\n    nn.Conv2d(C_out, C_out, kernel_size=1),\n)`),
     code(`nn.Conv2d(C_in, C_out, kernel_size=3, padding=1, dilation=C_in)`)],
    `A depthwise separable convolution applies one 3×3 filter per input channel (<code>groups=C_in</code>, mapping <code>C_in → C_in</code>), followed by a 1×1 pointwise convolution mixing channels (<code>C_in → C_out</code>).`);

  add(4, 'Transposed convolution', 2, 'code',
    `A decoder takes a feature map <code>x</code> of shape <code>[B, 32, 7, 7]</code> and needs to double its spatial dimensions to <code>[B, 16, 14, 14]</code>. Which layer does this?`,
    [ic(`nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)`),
     ic(`nn.Conv2d(32, 16, kernel_size=2, stride=2)`),
     ic(`nn.ConvTranspose2d(16, 32, kernel_size=2, stride=2)`),
     ic(`nn.MaxPool2d(kernel_size=2, stride=2)`)],
    `For <code>ConvTranspose2d</code>, \\(N_{\\text{out}}=(N_{\\text{in}}-1)S-2P+K=(7-1)\\cdot2-0+2=14\\), and channels map <code>32 → 16</code>. Standard <code>Conv2d</code> or <code>MaxPool2d</code> with stride 2 would halve the resolution instead.`);

  // ---------- Week 5: RNNs, LSTMs & Sequence LMs ----------
  add(5, 'PyTorch RNNs', 2, 'code',
    `You build a <b>bidirectional</b> LSTM for many-to-one sequence classification into 3 classes from input <code>[B, T, 20]</code>. Which snippet cleanly combines the final forward and backward hidden states and returns logits of shape <code>[B, 3]</code>?`,
    [code(`class BiLSTM(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.lstm = nn.LSTM(20, 32, batch_first=True, bidirectional=True)\n        self.head = nn.Linear(64, 3)\n    def forward(self, x):\n        out, (h_n, c_n) = self.lstm(x)\n        h = torch.cat([h_n[-2], h_n[-1]], dim=-1)\n        return self.head(h)`),
     code(`class BiLSTM(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.lstm = nn.LSTM(20, 32, batch_first=True, bidirectional=True)\n        self.head = nn.Linear(32, 3)\n    def forward(self, x):\n        out, (h_n, c_n) = self.lstm(x)\n        return self.head(out[:, -1])`),
     code(`class BiLSTM(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.lstm = nn.LSTM(20, 32, batch_first=True, bidirectional=True)\n        self.head = nn.Linear(64, 3)\n    def forward(self, x):\n        out, (h_n, c_n) = self.lstm(x)\n        return self.head(h_n[-1])`),
     code(`class BiLSTM(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.lstm = nn.LSTM(20, 32, batch_first=True, bidirectional=True)\n        self.head = nn.Linear(64, 3)\n    def forward(self, x):\n        out, (h_n, c_n) = self.lstm(x)\n        return self.head(out)`)],
    `With <code>bidirectional=True</code> and <code>hidden_size=32</code>, <code>h_n</code> has shape <code>[2, B, 32]</code>: <code>h_n[-2]</code> is the final forward state (after reading the whole sequence left→right) and <code>h_n[-1]</code> is the final backward state (after reading right→left). Concatenating them gives <code>[B, 64]</code> → <code>Linear(64, 3)</code> → <code>[B, 3]</code>.`);

  add(5, 'Sequence models', 2, 'code',
    `<code>tokens</code> is a batch of token-ID sequences of shape <code>[B, T]</code>. An autoregressive language model <code>lm</code> takes token IDs and returns next-token logits of shape <code>[B, L, V]</code>. Which snippet computes the next-token cross-entropy loss without target leakage?`,
    [code(`x = tokens[:, :-1]\ntargets = tokens[:, 1:]\nlogits = lm(x)                                 # [B, T-1, V]\nloss = F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1))`),
     code(`logits = lm(tokens)                            # [B, T, V]\nloss = F.cross_entropy(logits.reshape(-1, V), tokens.reshape(-1))`),
     code(`x = tokens[:, 1:]\ntargets = tokens[:, :-1]\nlogits = lm(x)\nloss = F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1))`),
     code(`x = tokens[:, :-1]\ntargets = tokens[:, 1:]\nlogits = lm(x)\nloss = F.cross_entropy(logits, targets)`)],
    `Position <code>t</code> sees <code>tokens[:, t]</code> and must predict <code>tokens[:, t+1]</code>, so inputs are <code>tokens[:, :-1]</code> and targets are <code>tokens[:, 1:]</code>. <code>F.cross_entropy</code> expects class dim in axis 1 (<code>[N, V]</code> or <code>[B, V, L]</code>), not <code>[B, L, V]</code>, so reshaping to <code>[B*(T-1), V]</code> and <code>[B*(T-1)]</code> is required.`);

  add(5, 'PyTorch RNNs', 1, 'code',
    `You want a <b>many-to-many</b> sequence tagger that predicts one of 5 tags for <b>every</b> token in a batch <code>x</code> of shape <code>[B, T, 20]</code>, returning logits of shape <code>[B, T, 5]</code>. Which snippet is correct?`,
    [code(`class Tagger(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.rnn = nn.GRU(20, 64, batch_first=True)\n        self.head = nn.Linear(64, 5)\n    def forward(self, x):\n        out, _ = self.rnn(x)\n        return self.head(out)`),
     code(`class Tagger(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.rnn = nn.GRU(20, 64, batch_first=True)\n        self.head = nn.Linear(64, 5)\n    def forward(self, x):\n        out, _ = self.rnn(x)\n        return self.head(out[:, -1])`),
     code(`class Tagger(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.rnn = nn.GRU(20, 64, batch_first=True)\n        self.head = nn.Linear(64, 5)\n    def forward(self, x):\n        _, h_n = self.rnn(x)\n        return self.head(h_n)`),
     code(`class Tagger(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.rnn = nn.GRU(20, 64, batch_first=False)\n        self.head = nn.Linear(64, 5)\n    def forward(self, x):\n        out, _ = self.rnn(x)\n        return self.head(out)`)],
    `With <code>batch_first=True</code>, <code>out</code> has shape <code>[B, T, 64]</code>. <code>nn.Linear(64, 5)</code> applies the same linear map to every time step independently, returning <code>[B, T, 5]</code>. Slicing <code>out[:, -1]</code> or using <code>h_n</code> gives only one prediction per sequence.`);

  add(5, 'RNN theory', 1, 'code',
    `Where should gradient clipping be placed in an RNN training step?`,
    [code(`optimizer.zero_grad()\nloss = criterion(model(x), y)\nloss.backward()\ntorch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)\noptimizer.step()`),
     code(`optimizer.zero_grad()\ntorch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)\nloss = criterion(model(x), y)\nloss.backward()\noptimizer.step()`),
     code(`optimizer.zero_grad()\nloss = criterion(model(x), y)\nloss.backward()\noptimizer.step()\ntorch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`),
     code(`loss = criterion(model(x), y)\nloss.backward()\ntorch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)\noptimizer.zero_grad()\noptimizer.step()`)],
    `You must clip gradients <b>after</b> <code>loss.backward()</code> has populated <code>.grad</code> and <b>before</b> <code>optimizer.step()</code> uses them to update the weights.`);

  add(5, 'PyTorch RNNs', 2, 'code',
    `Consider a <b>2-layer</b> unidirectional LSTM:${code(`lstm = nn.LSTM(input_size=16, hidden_size=32, num_layers=2, batch_first=True)\nx = torch.randn(8, 25, 16)\nout, (h_n, c_n) = lstm(x)`)}Which tensor equals the <b>top (second) layer's</b> hidden state at the final time step?`,
    [`<code>h_n[-1]</code> (equivalently <code>out[:, -1, :]</code>), shape <code>[8, 32]</code>`,
     `<code>h_n[0]</code>, shape <code>[8, 32]</code>`,
     `<code>h_n[:, -1, :]</code>, shape <code>[2, 32]</code>`,
     `<code>c_n[-1]</code>, shape <code>[8, 32]</code>`],
    `<code>h_n</code> always has shape <code>[num_layers, B, H] = [2, 8, 32]</code>: index 0 is layer 1 and index 1 (<code>h_n[-1]</code>) is the top layer (layer 2), which matches <code>out[:, -1, :]</code>. <code>c_n[-1]</code> is the cell state, not the hidden state.`);

  // ---------- Week 6: Transformers & Attention ----------
  add(6, 'Masked attention', 1, 'code',
    `Consider implementing scaled masked attention in PyTorch (Week 6 lab), where <code>Q</code>: <code>[B, T, d]</code>, <code>K</code>: <code>[B, T, d]</code>, <code>V</code>: <code>[B, T, d]</code>, and <code>mask</code> is a <code>[T, T]</code> tensor with <code>1</code> for allowed positions and <code>0</code> for forbidden ones. Which function is correct?`,
    [code(`def attention(Q, K, V, mask):\n    d = Q.size(-1)\n    scores = (Q @ K.transpose(-2, -1)) / (d ** 0.5)\n    scores = scores.masked_fill(mask == 0, float('-inf'))\n    weights = F.softmax(scores, dim=-1)\n    return weights @ V`),
     code(`def attention(Q, K, V, mask):\n    d = Q.size(-1)\n    scores = (Q @ K.transpose(-2, -1)) / (d ** 0.5)\n    weights = F.softmax(scores, dim=-1)\n    weights = weights.masked_fill(mask == 0, 0.0)\n    return weights @ V`),
     code(`def attention(Q, K, V, mask):\n    d = Q.size(-1)\n    scores = (Q @ K.transpose(-2, -1)) / (d ** 0.5)\n    scores = scores.masked_fill(mask == 0, 0.0)\n    weights = F.softmax(scores, dim=-1)\n    return weights @ V`),
     code(`def attention(Q, K, V, mask):\n    d = Q.size(-1)\n    scores = (Q @ K.transpose(-2, -1)) / (d ** 0.5)\n    scores = scores.masked_fill(mask == 0, float('-inf'))\n    weights = F.softmax(scores, dim=-2)\n    return weights @ V`)],
    `Masking must set forbidden logits to \\(-\\infty\\) <b>before</b> <code>softmax(..., dim=-1)</code> so that allowed weights still sum to 1 along each row. Zeroing weights <i>after</i> softmax leaves rows summing to less than 1; setting logits to 0 gives \\(e^0=1\\); <code>dim=-2</code> normalises over queries instead of keys.`);

  add(6, 'Attention theory', 2, 'code',
    `After multi-head attention, <code>x</code> has shape <code>[B, h, T, d_k]</code> where <code>D = h * d_k</code>. Which line concatenates the heads back to <code>[B, T, D]</code> so that each token gathers its own slices from all <code>h</code> heads?`,
    [ic(`x = x.transpose(1, 2).contiguous().view(B, T, D)`),
     ic(`x = x.view(B, T, D)`),
     ic(`x = x.transpose(1, 2).view(B, T, D)`),
     ic(`x = x.sum(dim=1)`)],
    `First swap <code>h</code> and <code>T</code> (<code>[B, T, h, d_k]</code>) so the head slices of each token sit next to each other in memory, call <code>.contiguous()</code> (or use <code>.reshape(B, T, D)</code>), then merge <code>h * d_k</code> into <code>D</code>. Calling <code>view(B, T, D)</code> without transposing mixes different tokens together, and <code>view</code> on a non-contiguous transposed tensor raises a <code>RuntimeError</code>.`);

  add(6, 'Transformer architecture', 1, 'code',
    `Which <code>forward</code> method implements a standard (post-LN) transformer encoder layer with residual connections around both multi-head self-attention and the feed-forward network?`,
    [code(`def forward(self, x):\n    attn_out, _ = self.mha(x, x, x)\n    x = self.norm1(x + attn_out)\n    x = self.norm2(x + self.ffn(x))\n    return x`),
     code(`def forward(self, x):\n    attn_out, _ = self.mha(x, x, x)\n    x = self.norm1(attn_out)\n    x = self.norm2(self.ffn(x))\n    return x`),
     code(`def forward(self, x):\n    attn_out, _ = self.mha(x, x, x)\n    x = self.norm1(torch.cat([x, attn_out], dim=-1))\n    x = self.norm2(torch.cat([x, self.ffn(x)], dim=-1))\n    return x`),
     code(`def forward(self, x):\n    attn_out = self.mha(x)\n    x = self.norm1(x + attn_out)\n    return x`)],
    `Each sub-layer wraps its output in a residual addition and LayerNorm: \\(\\mathrm{LN}(x+\\mathrm{MHA}(x,x,x))\\) and \\(\\mathrm{LN}(x+\\mathrm{FFN}(x))\\). Note that <code>nn.MultiheadAttention</code> takes <code>(query, key, value)</code> and returns a tuple <code>(output, weights)</code>.`);

  add(6, 'Temperature', 1, 'code',
    `A language model produces next-token logits <code>logits</code> of shape <code>[V]</code>. Which snippet samples one token using temperature <code>tau > 0</code>?`,
    [code(`probs = F.softmax(logits / tau, dim=-1)\ntoken = torch.multinomial(probs, num_samples=1)`),
     code(`probs = F.softmax(logits, dim=-1) / tau\ntoken = torch.multinomial(probs, num_samples=1)`),
     code(`probs = F.softmax(logits * tau, dim=-1)\ntoken = torch.multinomial(probs, num_samples=1)`),
     code(`token = torch.argmax(logits / tau, dim=-1)`)],
    `Temperature divides the <b>logits</b> before the softmax: \\(\\text{softmax}(\\mathbf z/\\tau)\\), and <code>torch.multinomial</code> draws a random sample from the resulting categorical distribution. Dividing probabilities by \\(\\tau\\) breaks normalisation; multiplying by \\(\\tau\\) inverts the effect; <code>argmax</code> is always greedy regardless of \\(\\tau>0\\).`);

  add(6, 'Transformer architecture', 2, 'code',
    `Consider the default PyTorch multi-head attention layer:${code(`mha = nn.MultiheadAttention(embed_dim=64, num_heads=4)\nx = torch.randn(10, 8, 64)\nout, weights = mha(x, x, x)`)}Remember <code>batch_first</code> defaults to <code>False</code>. What are the shapes of <code>out</code> and <code>weights</code>?`,
    [`<code>out: [10, 8, 64], weights: [8, 10, 10]</code>`,
     `<code>out: [10, 8, 64], weights: [10, 8, 8]</code>`,
     `<code>out: [8, 10, 64], weights: [8, 10, 10]</code>`,
     `<code>out: [10, 8, 16], weights: [4, 10, 10]</code>`],
    `With <code>batch_first=False</code>, <code>x</code> is <code>[T=10, B=8, E=64]</code>, so <code>out</code> has the same shape <code>[10, 8, 64]</code>. The averaged attention weights have batch first: <code>[B, T_q, T_k] = [8, 10, 10]</code>.`);

  // ---------- Week 7: Autoencoders, VAEs & GANs ----------
  add(7, 'VAE: reparameterisation', 1, 'code',
    `In the Week 7 VAE lab, <code>qz = torch.distributions.Normal(mu, sigma)</code> represents the approximate posterior \\(q_\\phi(\\mathbf z|\\mathbf x)\\). Which line samples <code>z</code> so that gradients flow back into <code>mu</code> and <code>sigma</code>?`,
    [ic(`z = qz.rsample()`),
     ic(`z = qz.sample()`),
     ic(`z = qz.sample().requires_grad_(True)`),
     ic(`z = qz.mean`)],
    `<code>rsample()</code> implements the reparameterisation trick (\\(\\mu+\\sigma\\odot\\epsilon\\)), keeping <code>mu</code> and <code>sigma</code> in the autograd graph. <code>sample()</code> runs under <code>no_grad</code> and cuts off gradients (calling <code>requires_grad_(True)</code> afterwards only makes <code>z</code> a leaf tensor without connecting it to <code>mu</code>/<code>sigma</code>); <code>qz.mean</code> ignores the variance.`);

  add(7, 'VAE: ELBO', 1, 'code',
    `For a mini-batch of size <code>B</code>, you have computed per-example reconstruction log-likelihood <code>log_px</code> (shape <code>[B]</code>) and per-example KL divergence <code>kl</code> (shape <code>[B]</code>). You want to <b>minimise</b> the negative \\(\\beta\\)-ELBO with <code>loss.backward()</code>. Which snippet is correct?`,
    [code(`elbo = log_px - beta * kl\nloss = -elbo.mean()`),
     code(`elbo = log_px - beta * kl\nloss = elbo.mean()`),
     code(`elbo = log_px + beta * kl\nloss = -elbo.mean()`),
     code(`elbo = -log_px - beta * kl\nloss = -elbo.mean()`)],
    `The \\(\\beta\\)-ELBO is \\(\\mathcal L^\\beta=\\mathbb E_q[\\log p(\\mathbf x|\\mathbf z)]-\\beta\\,D_{KL}(q\\|p)\\), which we want to <b>maximise</b>. Because PyTorch optimisers <i>minimise</i> <code>loss</code>, we minimise <code>-elbo.mean()</code> = <code>(-log_px + beta * kl).mean()</code>.`);

  add(7, 'Autoencoders', 1, 'code',
    `You train an autoencoder on MNIST images flattened to <code>[B, 784]</code> with pixel values in <code>[0, 1]</code>, using a 16-dimensional bottleneck and MSE reconstruction loss. Which snippet is correct?`,
    [code(`ae = nn.Sequential(\n    nn.Linear(784, 128), nn.ReLU(),\n    nn.Linear(128, 16),\n    nn.Linear(16, 128), nn.ReLU(),\n    nn.Linear(128, 784), nn.Sigmoid(),\n)\nloss = F.mse_loss(ae(x), x)`),
     code(`ae = nn.Sequential(\n    nn.Linear(784, 128), nn.ReLU(),\n    nn.Linear(128, 16),\n    nn.Linear(16, 128), nn.ReLU(),\n    nn.Linear(128, 10), nn.Sigmoid(),\n)\nloss = F.mse_loss(ae(x), x)`),
     code(`ae = nn.Sequential(\n    nn.Linear(784, 128), nn.ReLU(),\n    nn.Linear(128, 16),\n    nn.Linear(16, 128), nn.ReLU(),\n    nn.Linear(128, 784), nn.Softmax(dim=1),\n)\nloss = F.mse_loss(ae(x), x)`),
     code(`ae = nn.Sequential(\n    nn.Linear(784, 128), nn.ReLU(),\n    nn.Linear(128, 16),\n    nn.Linear(16, 128), nn.ReLU(),\n    nn.Linear(128, 784), nn.Sigmoid(),\n)\nloss = F.cross_entropy(ae(x), x)`)],
    `The decoder must map back to 784 pixels; <code>Sigmoid()</code> keeps each pixel in (0, 1) independently (<code>Softmax</code> would force all 784 pixels to sum to 1!). <code>F.mse_loss(ae(x), x)</code> reconstructs the input.`);

  add(7, 'GANs', 2, 'code',
    `In a <b>Conditional GAN</b> (Week 7 lab), the generator takes noise <code>z</code> of shape <code>[B, 64]</code> and one-hot class labels <code>c</code> of shape <code>[B, 10]</code> to generate flattened 28×28 images (<code>[B, 784]</code>). Which snippet implements the generator correctly?`,
    [code(`class CondGen(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.net = nn.Sequential(nn.Linear(74, 256), nn.ReLU(), nn.Linear(256, 784), nn.Sigmoid())\n    def forward(self, z, c):\n        return self.net(torch.cat([z, c], dim=1))`),
     code(`class CondGen(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.net = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 784), nn.Sigmoid())\n    def forward(self, z, c):\n        return self.net(torch.cat([z, c], dim=1))`),
     code(`class CondGen(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.net = nn.Sequential(nn.Linear(74, 256), nn.ReLU(), nn.Linear(256, 784), nn.Sigmoid())\n    def forward(self, z, c):\n        return self.net(torch.cat([z, c], dim=0))`),
     code(`class CondGen(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.net = nn.Sequential(nn.Linear(74, 256), nn.ReLU(), nn.Linear(256, 784), nn.Sigmoid())\n    def forward(self, z, c):\n        return self.net(z + c)`)],
    `Concatenating along the feature dimension (<code>dim=1</code>) combines <code>[B, 64]</code> and <code>[B, 10]</code> into <code>[B, 74]</code>, matching <code>nn.Linear(74, 256)</code>. <code>dim=0</code> fails because feature widths differ; <code>z + c</code> fails due to mismatched sizes.`);

  add(7, 'VAE: ELBO', 1, 'code',
    `You have a trained VAE with <code>vae.encoder</code> and <code>vae.decoder</code> and latent dimension <code>L = 16</code>. Which snippet generates 8 brand-new synthetic images from the prior \\(\\mathcal N(\\mathbf 0,\\mathbf I)\\)?`,
    [code(`vae.eval()\nwith torch.no_grad():\n    z = torch.randn(8, 16)\n    samples = vae.decoder(z)`),
     code(`vae.eval()\nwith torch.no_grad():\n    x = torch.randn(8, 784)\n    samples = vae(x)`),
     code(`vae.eval()\nwith torch.no_grad():\n    z = torch.randn(8, 16)\n    samples = vae.encoder(z)`),
     code(`vae.eval()\nwith torch.no_grad():\n    z = torch.zeros(8, 16)\n    samples = vae.decoder(z)`)],
    `To generate new samples, draw \\(\\mathbf z\\sim\\mathcal N(\\mathbf 0,\\mathbf I)\\) with <code>torch.randn(8, 16)</code> and pass it directly through the <b>decoder</b>. Passing random noise through the encoder is meaningless, and <code>torch.zeros</code> produces 8 identical copies of the mean decoding.`);

  // ---------- Week 8: Graph Neural Networks ----------
  add(8, 'GNN theory', 1, 'code',
    `Node features are stored as rows of <code>H</code> (shape <code>[N, D_in]</code>) and <code>A</code> is the <code>[N, N]</code> binary adjacency matrix (no self-loops). Which snippet implements Kipf &amp; Welling's symmetrically normalised GCN update \\(\\mathrm{ReLU}(\\tilde D^{-1/2}\\tilde A\\tilde D^{-1/2}HW+b)\\)?`,
    [code(`A_hat = A + torch.eye(N)\nd_inv_sqrt = A_hat.sum(dim=1).pow(-0.5)\nD_inv_sqrt = torch.diag(d_inv_sqrt)\nH_new = torch.relu(D_inv_sqrt @ A_hat @ D_inv_sqrt @ H @ W + b)`),
     code(`A_hat = A + torch.eye(N)\nd_inv = A_hat.sum(dim=1).pow(-1.0)\nD_inv = torch.diag(d_inv)\nH_new = torch.relu(D_inv @ A_hat @ D_inv @ H @ W + b)`),
     code(`A_hat = A + torch.eye(N)\nd_inv_sqrt = A_hat.sum(dim=1).pow(-0.5)\nD_inv_sqrt = torch.diag(d_inv_sqrt)\nH_new = torch.relu(H @ D_inv_sqrt @ A_hat @ D_inv_sqrt @ W + b)`),
     code(`d_inv_sqrt = A.sum(dim=1).pow(-0.5)\nD_inv_sqrt = torch.diag(d_inv_sqrt)\nH_new = torch.relu(D_inv_sqrt @ A @ D_inv_sqrt @ H @ W + b)`)],
    `Add self-loops (\\(\\tilde A=A+I\\)), compute \\(\\tilde d_i^{-1/2}\\), and sandwich \\(\\tilde A\\) with \\(\\tilde D^{-1/2}\\) on both sides before left-multiplying <code>H</code>. Option 2 divides by \\(\\tilde d\\) twice; option 3 has incompatible matrix shapes; option 4 omits self-loops (and divides by zero on isolated nodes).`);

  add(8, 'GNN theory', 1, 'code',
    `After several GCN layers on a single molecule graph, <code>H</code> has shape <code>[N, D]</code> (one row per atom). You want to classify the <b>whole molecule</b> into 2 classes using mean pooling and <code>head = nn.Linear(D, 2)</code>. Which line is correct?`,
    [ic(`logits = head(H.mean(dim=0))`),
     ic(`logits = head(H.mean(dim=1))`),
     ic(`logits = head(H)`),
     ic(`logits = head(H.flatten())`)],
    `Averaging over the node axis (<code>dim=0</code>) collapses <code>[N, D]</code> to a single graph vector of shape <code>[D]</code>, which <code>head</code> maps to <code>[2]</code>. <code>dim=1</code> averages over features (giving shape <code>[N]</code>); <code>head(H)</code> produces per-node logits <code>[N, 2]</code>; flattening depends on <code>N</code>.`);

  add(8, 'Link prediction', 2, 'code',
    `A GNN outputs node embeddings <code>H</code> of shape <code>[N, D]</code>. You have <code>M</code> candidate node pairs given by index tensors <code>src</code> and <code>dst</code> (each shape <code>[M]</code>) and binary edge labels <code>labels</code> (shape <code>[M]</code>, float). Which snippet computes the dot-product link-prediction loss?`,
    [code(`scores = (H[src] * H[dst]).sum(dim=-1)\nloss = F.binary_cross_entropy_with_logits(scores, labels)`),
     code(`scores = H[src] @ H[dst]\nloss = F.binary_cross_entropy_with_logits(scores, labels)`),
     code(`scores = (H[src] * H[dst]).sum(dim=0)\nloss = F.binary_cross_entropy_with_logits(scores, labels)`),
     code(`scores = torch.sigmoid((H[src] * H[dst]).sum(dim=-1))\nloss = F.binary_cross_entropy_with_logits(scores, labels)`)],
    `<code>H[src]</code> and <code>H[dst]</code> each have shape <code>[M, D]</code>; element-wise multiplication followed by <code>.sum(dim=-1)</code> computes the \\(M\\) dot products \\(\\mathbf h_u^\\top\\mathbf h_v\\) (shape <code>[M]</code>), which go straight into <code>binary_cross_entropy_with_logits</code> (no extra <code>sigmoid</code>!).`);

  // =====================================================================
  // LAB PYTORCH POLISH (appended to preserve all existing question IDs)
  // =====================================================================
  add(6, 'Masked attention', 1, 'code',
    `You have scaled attention scores <code>scores</code> of shape <code>[B, T, T]</code> where entry <code>(i, j)</code> is the score from query position <code>i</code> to key position <code>j</code>. Which snippet builds and applies a <b>causal (left-to-right)</b> mask so each token <code>i</code> may attend only to positions \\(j\\le i\\)?`,
    [code(`mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)\nscores = scores.masked_fill(mask, float('-inf'))\nweights = F.softmax(scores, dim=-1)`),
     code(`mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=0)\nscores = scores.masked_fill(mask, float('-inf'))\nweights = F.softmax(scores, dim=-1)`),
     code(`mask = torch.tril(torch.ones(T, T, dtype=torch.bool), diagonal=1)\nscores = scores.masked_fill(mask, float('-inf'))\nweights = F.softmax(scores, dim=-1)`),
     code(`mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)\nscores = scores.masked_fill(mask, 0.0)\nweights = F.softmax(scores, dim=-1)`)],
    `<code>torch.triu(..., diagonal=1)</code> marks the strictly upper triangle (\\(j>i\\), future positions) as <code>True</code>, and <code>masked_fill(mask, float('-inf'))</code> drives their post-softmax weights to 0 while keeping \\(j\\le i\\) normalised. Using <code>diagonal=0</code> also masks the diagonal (row 0 becomes all \\(-\\infty\\) → <code>NaN</code>); <code>tril</code> masks past/present tokens; filling with <code>0.0</code> leaves \\(e^0=1\\) in the softmax.`);

  add(6, 'Language modelling', 2, 'code',
    `A language model outputs unnormalised next-token logits <code>logits</code> of shape <code>[B, T, V]</code> and integer target token IDs <code>targets</code> of shape <code>[B, T]</code>. Which snippet computes the mean negative log-likelihood loss using <code>torch.distributions.Categorical</code> (Week 6 lab)?`,
    [code(`dist = torch.distributions.Categorical(logits=logits)\nloss = -dist.log_prob(targets).mean()`),
     code(`dist = torch.distributions.Categorical(logits=logits)\nloss = dist.log_prob(targets).mean()`),
     code(`dist = torch.distributions.Categorical(probs=logits)\nloss = -dist.log_prob(targets).mean()`),
     code(`dist = torch.distributions.Categorical(logits=logits.transpose(1, 2))\nloss = -dist.log_prob(targets).mean()`)],
    `<code>Categorical(logits=logits)</code> treats the <b>last</b> dimension (<code>V</code>) as the category logits and internally applies log-softmax; <code>dist.log_prob(targets)</code> returns shape <code>[B, T]</code>, and negating its mean gives the NLL loss to minimise. Omitting the minus sign minimises log-likelihood; passing raw logits to <code>probs=</code> is invalid; transposing to <code>[B, V, T]</code> is for <code>F.cross_entropy</code>, not <code>Categorical</code>.`);

  add(7, 'VAE: ELBO', 1, 'code',
    `In the Week 7 VAE lab, <code>qz = Normal(mu, sigma)</code> is the approximate posterior \\(q_\\phi(\\mathbf z|\\mathbf x)\\) and <code>pz = Normal(torch.zeros_like(mu), torch.ones_like(mu))</code> is the prior \\(p(\\mathbf z)\\), where <code>mu</code> and <code>sigma</code> have shape <code>[B, L]</code>. Which snippet computes a differentiable per-example Monte Carlo estimate of \\(D_{\\mathrm{KL}}(q_\\phi(\\mathbf z|\\mathbf x)\\,\\|\\,p(\\mathbf z))\\) with shape <code>[B]</code>?`,
    [code(`z = qz.rsample()\nkl = qz.log_prob(z).sum(dim=-1) - pz.log_prob(z).sum(dim=-1)`),
     code(`z = qz.rsample()\nkl = pz.log_prob(z).sum(dim=-1) - qz.log_prob(z).sum(dim=-1)`),
     code(`z = qz.rsample()\nkl = qz.log_prob(z) - pz.log_prob(z)`),
     code(`z = qz.sample()\nkl = qz.log_prob(z).sum(dim=-1) - pz.log_prob(z).sum(dim=-1)`)],
    `By definition, \\(D_{\\mathrm{KL}}(q\\|p)=\\mathbb E_{\\mathbf z\\sim q}[\\log q(\\mathbf z|\\mathbf x)-\\log p(\\mathbf z)]\\), so the sign is <code>qz - pz</code> (not <code>pz - qz</code>). Because the latent dimensions are independent, we sum <code>.log_prob(z)</code> over <code>dim=-1</code> to get one scalar per batch element (<code>[B]</code>), and use <code>rsample()</code> so pathwise gradients flow through <code>z</code> into <code>mu</code> and <code>sigma</code>.`);

  add(2, 'Autograd', 1, 'code',
    `What is printed by the following PyTorch snippet?${code(`x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)\ny = x * 2\nz = y.sum()\nz.backward()\nprint(y.grad)`)}`,
    [`<code>None</code>`,
     `<code>tensor([1., 1., 1.])</code>`,
     `<code>tensor([2., 2., 2.])</code>`,
     `A <code>RuntimeError</code> is raised when accessing <code>y.grad</code>`],
    `PyTorch only populates <code>.grad</code> for <b>leaf</b> tensors (like <code>x</code>, where <code>x.grad</code> is <code>tensor([2., 2., 2.])</code>). Intermediate (non-leaf) tensors like <code>y</code> discard their gradients after <code>backward()</code> to save memory, so <code>y.grad</code> is <code>None</code> (with a warning) unless you call <code>y.retain_grad()</code> before <code>z.backward()</code>.`);

  add(1, 'PyTorch networks', 2, 'code',
    `What is printed by the following PyTorch code?${code(`class Block(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.W = nn.Parameter(torch.randn(4, 3))\n        self.b = torch.zeros(4, requires_grad=True)\n        self.scale = nn.Parameter(torch.ones(4))\n\nm = Block()\nprint(sum(p.numel() for p in m.parameters()))`)}`,
    [`<code>16</code>`,
     `<code>20</code>`,
     `<code>12</code>`,
     `<code>0</code>`],
    `Only tensors wrapped in <code>nn.Parameter</code> (or inside registered submodules) are included in <code>m.parameters()</code>: <code>self.W</code> (\\(4\\times 3=12\\)) and <code>self.scale</code> (\\(4\\)), giving \\(12+4=16\\). Assigning a plain tensor like <code>self.b</code> does <b>not</b> register it even if <code>requires_grad=True</code>, so an optimiser passed <code>m.parameters()</code> will never update <code>self.b</code>.`);

  add(1, 'PyTorch tensors', 2, 'code',
    `Consider the following PyTorch snippet:${code(`x = torch.randn(2, 3, 4)\ny = x.transpose(1, 2)      # shape [2, 4, 3]\nz = y.view(2, 12)`)}What happens when this code runs, and why?`,
    [`It raises a <code>RuntimeError</code> because <code>transpose</code> returns a non-contiguous view; use <code>y.contiguous().view(2, 12)</code> or <code>y.reshape(2, 12)</code> instead.`,
     `It succeeds and returns a tensor <code>z</code> of shape <code>[2, 12]</code> sharing memory with <code>x</code>.`,
     `It raises a <code>RuntimeError</code> because <code>2 × 12</code> does not match the number of elements in <code>y</code>.`,
     `It succeeds, but silently keeps shape <code>[2, 4, 3]</code> because <code>view</code> ignores transposed dimensions.`],
    `<code>x.transpose(1, 2)</code> swaps strides without copying memory, producing a <b>non-contiguous</b> tensor. <code>.view()</code> requires a contiguous memory layout for merged dimensions and raises a <code>RuntimeError</code>; calling <code>y.contiguous().view(2, 12)</code> or <code>y.reshape(2, 12)</code> (which copies when needed) fixes it. Both tensors have \\(2\\times 4\\times 3=24=2\\times 12\\) elements.`);

  add(6, 'Transformer architecture', 2, 'code',
    `In the Week 6 Transformer lab, a fixed (non-learnable) sinusoidal positional encoding table <code>pe</code> has shape <code>[1, max_len, d_model]</code> and inputs <code>x</code> have shape <code>[B, T, d_model]</code> (with \\(T\\le\\text{max\\_len}\\)). Which <code>PositionalEncoding</code> implementation moves <code>pe</code> with <code>.to(device)</code>, saves it in <code>state_dict()</code>, keeps it <b>unmodified</b> by the optimiser, and adds it to variable-length sequences?`,
    [code(`class PositionalEncoding(nn.Module):\n    def __init__(self, pe):\n        super().__init__()\n        self.register_buffer('pe', pe)\n    def forward(self, x):\n        return x + self.pe[:, :x.size(1)]`),
     code(`class PositionalEncoding(nn.Module):\n    def __init__(self, pe):\n        super().__init__()\n        self.pe = nn.Parameter(pe)\n    def forward(self, x):\n        return x + self.pe[:, :x.size(1)]`),
     code(`class PositionalEncoding(nn.Module):\n    def __init__(self, pe):\n        super().__init__()\n        self.pe = pe\n    def forward(self, x):\n        return x + self.pe[:, :x.size(1)]`),
     code(`class PositionalEncoding(nn.Module):\n    def __init__(self, pe):\n        super().__init__()\n        self.register_buffer('pe', pe)\n    def forward(self, x):\n        return x + self.pe[:x.size(1)]`)],
    `<code>self.register_buffer('pe', pe)</code> stores a non-trainable tensor that moves with <code>.to(device)</code> and is saved in <code>state_dict()</code> without appearing in <code>model.parameters()</code>. Slicing <code>self.pe[:, :x.size(1)]</code> selects the first <code>T</code> positions (shape <code>[1, T, d_model]</code>) to broadcast across batch <code>B</code>. Using <code>nn.Parameter</code> makes <code>pe</code> trainable; plain <code>self.pe = pe</code> is not moved by <code>.to(device)</code>; <code>self.pe[:x.size(1)]</code> slices the batch axis instead of the sequence axis.`);

  // =====================================================================
  // MOCK EXAM 2026 ADDITIONS (appended to preserve all existing question IDs)
  // =====================================================================
  add(5, 'PyTorch RNNs', 1, 'code',
    `Consider the recurrent neural network \\(\\mathbf{h}_t = \\tanh(W\\mathbf{h}_{t-1} + U\\mathbf{x}_t + \\mathbf{b})\\), \\(t = 1, \\dots, T\\), with \\(\\mathbf{h}_0 = \\mathbf{0}\\), implemented in PyTorch below (where <code>x</code> has shape <code>[T, n_in]</code> and <code>x[t]</code> is the input at time step <code>t</code>):${code(`class RNN(nn.Module):\n    def __init__(self, n_in, n_hid):\n        super().__init__()\n        self.n_hid = n_hid\n        self.in_hid = nn.Linear(n_in, n_hid)\n        self.hid_hid = nn.Linear(n_hid, n_hid, bias=False)\n\n    def forward(self, x):\n        h = torch.zeros(self.n_hid)\n        hs = []\n        for t in range(len(x)):\n            h = ...  # missing line\n            hs.append(h)\n        return hs`)}Which line should replace <code>h = ...</code>?`,
    [ic('h = torch.tanh(self.in_hid(x[t]) + self.hid_hid(h))'),
     ic('h = torch.tanh(self.in_hid(x[t]))'),
     ic('h = torch.tanh(self.in_hid(x[t])) + self.hid_hid(h)'),
     ic('h = torch.tanh(self.in_hid(x[t]) + h)')],
    `<code>self.in_hid(x[t])</code> computes \\(U\\mathbf{x}_t + \\mathbf{b}\\), <code>self.hid_hid(h)</code> (with <code>bias=False</code>) computes \\(W\\mathbf{h}_{t-1}\\), and <code>torch.tanh</code> is applied to their sum (as in the Week 5 <code>RNNLayer</code> notebook). Calling <code>torch.tanh(self.in_hid(x[t]))</code> drops the recurrent term \\(W\\mathbf{h}_{t-1}\\); <code>torch.tanh(self.in_hid(x[t])) + self.hid_hid(h)</code> adds \\(W\\mathbf{h}_{t-1}\\) outside the nonlinearity; and <code>torch.tanh(self.in_hid(x[t]) + h)</code> omits the recurrent weight matrix \\(W\\) (<code>self.hid_hid</code>).`);

  add(6, 'Attention theory', 1, 'code',
    `Consider the (non-scaled) attention \\(A = \\mathrm{softmax}(QK^\\top)V\\), where softmax is applied row-wise, and the rows of \\(Q, K, V \\in \\mathbb{R}^{N \\times D}\\) are the queries, keys and values stored as PyTorch tensors <code>Q</code>, <code>K</code>, <code>V</code> of shape <code>[N, D]</code> (<code>@</code> is matrix multiplication, <code>.T</code> is transpose, and <code>x.softmax(dim=0)</code> and <code>x.softmax(dim=1)</code> apply softmax to each column and each row of <code>x</code>, respectively). Which line of code computes <code>A</code>?`,
    [ic('A = (Q @ K.T).softmax(dim=1) @ V'),
     ic('A = (Q @ K.T).softmax(dim=0) @ V'),
     ic('A = (Q @ K.T @ V).softmax(dim=1)'),
     ic('A = (K @ Q.T).softmax(dim=1) @ V')],
    `<code>Q @ K.T</code> has shape <code>[N, N]</code> with one row per query and one column per key; <code>softmax(dim=1)</code> normalises each query's attention weights over the keys before multiplying by <code>V</code> (as in the Week 6 notebook <code>attention</code> function). Using <code>dim=0</code> normalises across queries for each key (column-wise) instead of across keys for each query; applying <code>softmax</code> after multiplying by <code>V</code> normalises the output features rather than the attention weights; and <code>K @ Q.T</code> transposes the attention matrix so rows correspond to keys instead of queries.`);

  add(7, 'VAE: ELBO', 1, 'concept',
    `A variational autoencoder (VAE) is trained by maximising the evidence lower bound (ELBO) \\[\\mathcal{L}(\\theta,\\phi) = \\mathbb{E}_{\\mathbf{z}\\sim q_\\phi(\\mathbf{z}\\mid\\mathbf{x})}[\\log p_\\theta(\\mathbf{x}\\mid\\mathbf{z})] - \\mathrm{KL}\\big(q_\\phi(\\mathbf{z}\\mid\\mathbf{x}) \\parallel p(\\mathbf{z})\\big),\\] where \\(p(\\mathbf{z})\\) is the prior, \\(p_\\theta(\\mathbf{x}\\mid\\mathbf{z})\\) is the observation model with decoder parameters \\(\\theta\\), and \\(q_\\phi(\\mathbf{z}\\mid\\mathbf{x})\\) is the variational posterior with encoder parameters \\(\\phi\\). Which one of the following statements is true?`,
    [`The gap \\(\\log p_\\theta(\\mathbf{x}) - \\mathcal{L}(\\theta,\\phi)\\) equals \\(\\mathrm{KL}\\big(q_\\phi(\\mathbf{z}\\mid\\mathbf{x}) \\parallel p_\\theta(\\mathbf{z}\\mid\\mathbf{x})\\big)\\).`,
     `If \\(\\mathrm{KL}\\big(q_\\phi(\\mathbf{z}\\mid\\mathbf{x}) \\parallel p(\\mathbf{z})\\big) = 0\\), then \\(\\mathcal{L}(\\theta,\\phi) = \\log p_\\theta(\\mathbf{x})\\).`,
     `The KL term in the ELBO measures the difference between the variational posterior \\(q_\\phi(\\mathbf{z}\\mid\\mathbf{x})\\) and the true posterior \\(p_\\theta(\\mathbf{z}\\mid\\mathbf{x})\\).`,
     `Maximising the ELBO with respect to the encoder parameters \\(\\phi\\) increases the log-likelihood \\(\\log p_\\theta(\\mathbf{x})\\).`],
    `By the standard ELBO identity (Prince 2023, Problem 17.4), \\(\\log p_\\theta(\\mathbf{x}) = \\mathcal{L}(\\theta,\\phi) + \\mathrm{KL}\\big(q_\\phi(\\mathbf{z}\\mid\\mathbf{x}) \\parallel p_\\theta(\\mathbf{z}\\mid\\mathbf{x})\\big)\\), so the gap between the marginal log-likelihood and the ELBO is the KL divergence to the true posterior \\(p_\\theta(\\mathbf{z}\\mid\\mathbf{x})\\). The KL term inside the ELBO instead compares \\(q_\\phi(\\mathbf{z}\\mid\\mathbf{x})\\) to the <b>prior</b> \\(p(\\mathbf{z})\\) (not the true posterior); setting \\(\\mathrm{KL}(q_\\phi \\parallel p) = 0\\) does not close the gap because the bound is tight if and only if \\(q_\\phi(\\mathbf{z}\\mid\\mathbf{x}) = p_\\theta(\\mathbf{z}\\mid\\mathbf{x})\\); and \\(\\log p_\\theta(\\mathbf{x})\\) does not depend on \\(\\phi\\), so maximising the ELBO w.r.t. \\(\\phi\\) only reduces the KL gap (tightens the bound) without changing \\(\\log p_\\theta(\\mathbf{x})\\).`);

  g.QUESTIONS = Q;
})(typeof window !== 'undefined' ? window : globalThis);
