# 02456 Deep Learning — Exam Trainer

An interactive, zero-dependency web app for practising the **DTU 02456 Deep Learning** written exam (aligned with the 2025–2026 written & mock exam format, course labs, and Simon J.D. Prince's *Understanding Deep Learning*).

It runs entirely in the browser with no build step or backend required — just clone and open `index.html`.

---

## Features

- **299 Question Sources (198 written + 101 parametric generators)** across all 8 course weeks:
  - **107 PyTorch / code-snippet questions** (85 written + **22 parametric code generators** that regenerate dimensions and layer sizes each time)
  - **91 hand-calculation questions** (12 written + **79 parametric generators** for parameter counting, backprop, convolutions, pooling, attention, KL/ELBO, GNNs, etc.)
  - **101 conceptual questions** covering theory and pitfalls
- **5 Built-in Modes:**
  1. **Practice** — filter by week (1–8), difficulty (*Exam level*, *Harder*, *Challenge*), type (*Calculation*, *PyTorch / code*, *Concept*), or *"Only questions I got wrong"*. Supports keyboard shortcuts (`A`–`E` to answer, `Enter` / `N` for next).
  2. **All questions** — browse and answer the full bank in order, jump via question index chips, and clear answers to retake.
  3. **Mock exam** — timed A–D + *"Don't know"* exam simulations with solutions hidden until hand-in:
     - *Exam level (2025–26 pattern: ~40% code, ~50% calc, ~10% concept)*
     - *PyTorch / code snippets only*
     - *Mixed (code, calc & concepts)*
     - *Harder only* & *Challenge*
  4. **Cheat sheet** — searchable, printable (PDF-friendly) formula and PyTorch reference organised by week.
  5. **Progress** — tracks accuracy per week and weakest topics locally in `localStorage`.

---

## How to Run

### Option 1: Open directly in your browser (fastest)
1. Clone or download this repository:
   ```bash
   git clone https://github.com/happycoding3112/02456-deep-learning-exam-trainer.git
   cd 02456-deep-learning-exam-trainer
   ```
2. Open `index.html` in any modern browser (Chrome, Firefox, Safari, Edge).
   - **macOS:** `open index.html`
   - **Windows:** `start index.html`
   - **Linux:** `xdg-open index.html`

> **Note:** An internet connection is recommended so KaTeX can render LaTeX math formulas from CDNJS (the app still works offline, showing raw LaTeX).

### Option 2: Run with a local static server
If you prefer serving over `localhost` (helpful on some browsers for consistent `localStorage`):

```bash
python3 -m http.server 8000
```
Then open [http://localhost:8000](http://localhost:8000) in your browser.

---

## Project Structure

```text
.
├── index.html       # Single-page shell, navigation tabs, and KaTeX CDN imports
├── style.css        # Clean responsive layout, code block styling, and print styles for the cheat sheet
├── util.js          # Shared helpers: random sampling, option deduplication, LaTeX/code formatters, SVG network & graph builders
├── generators.js    # 101 parametric question generators (fresh numbers/shapes every run across Weeks 1–8)
├── questions.js     # 198 curated static questions (PyTorch code snippets, calculations, concepts, and Challenge set)
├── cheatsheet.js    # Searchable & printable exam tactics, formulas, and PyTorch quick reference
├── app.js           # UI logic for Practice, All questions, Mock exam timer/builder, Cheat sheet, Progress, and localStorage persistence
└── README.md        # Project overview and usage instructions
```

### Course Week Coverage

| Week | Topics |
| :---: | :--- |
| **1** | Shallow & deep networks, parameter counting, weight shapes, linear regions, `nn.Sequential` & `nn.Flatten` |
| **2** | Loss functions (MSE, CE, BCE, Gaussian & Poisson NLL), backpropagation, autograd, He/Glorot initialisation, SGD/Adam |
| **3** | Bias–variance, double descent, L2/weight decay, dropout, batch norm, residual connections & projection shortcuts |
| **4** | 1D/2D convolutions, output sizes, dilation, transposed conv, pooling, `AdaptiveAvgPool2d`, receptive fields, transfer learning |
| **5** | Vanilla RNNs, BPTT, LSTM/GRU gates & tensor shapes (`batch_first`, `bidirectional`, `num_layers`), embeddings, LM shifting |
| **6** | Scaled dot-product & masked attention, multi-head reshaping, positional encoding, Transformer layers, temperature & top-p sampling |
| **7** | Autoencoders, VAEs (ELBO, $\beta$-VAE, KL divergence, reparameterisation / `rsample`), GANs & Conditional GANs |
| **8** | Graph neural networks, adjacency matrices, GCN & Kipf–Welling normalisation, GraphSAGE, GAT, node/edge/graph readouts |

---

## Contributing / Adding Questions

- Append new static questions to the bottom of `questions.js` (keeping existing entries in place preserves saved `localStorage` progress IDs).
- Append new parametric generators to `generators.js` using `add(id, week, topic, diff, type, fn)` where `o[0]` is always the correct answer (the app shuffles options automatically).
- You can sanity-check all generators and static questions with Node:
  ```bash
  node -e 'globalThis.window=globalThis; require("./util.js"); require("./generators.js"); require("./questions.js"); console.log("Loaded", QUESTIONS.length, "static +", GENERATORS.length, "generators");'
  ```
