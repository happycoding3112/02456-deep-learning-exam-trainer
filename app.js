// 02456 Deep Learning exam trainer — UI logic.
(function () {
  const { shuffle, pick } = window.U;
  const $ = (sel, el = document) => el.querySelector(sel);
  const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };

  const WEEKS = {
    1: 'Shallow & deep networks', 2: 'Losses, backprop & initialisation', 3: 'Performance, regularisation & ResNets',
    4: 'Convolutional networks', 5: 'Recurrent networks', 6: 'Transformers', 7: 'Autoencoders, VAEs & GANs', 8: 'Graph neural networks',
  };
  const SHEET_TITLES = Object.assign({ 0: 'Exam tactics', 9: 'PyTorch reference' }, WEEKS);
  const DIFFS = { 1: ['easy', 'Exam level'], 2: ['hard', 'Harder'], 3: ['chal', 'Challenge'] };
  const TYPES = { calc: 'Calculation', code: 'PyTorch / code', concept: 'Concept' };

  // Every question source: a fixed question or a generator producing fresh variants.
  const SOURCES = [
    ...window.QUESTIONS.map((q) => ({ id: q.id, week: q.week, topic: q.topic, diff: q.diff, type: q.type, gen: false, make: () => q })),
    ...window.GENERATORS.map((g) => ({ id: g.id, week: g.week, topic: g.topic, diff: g.diff, type: g.type, gen: true, make: g.fn })),
  ];
  const SRC = Object.fromEntries(SOURCES.map((s) => [s.id, s]));

  function instantiate(src) {
    const base = src.make();
    const numeric = base.o.every((o) => /^-?\d+(\.\d+)?$/.test(o));
    const order = numeric ? [0, 1, 2, 3].sort((a, b) => base.o[a] - base.o[b]) : shuffle([0, 1, 2, 3]);
    return { src, order, q: base.q, s: base.s, opts: order.map((i) => base.o[i]), correct: order.indexOf(0) };
  }

  // ---------- persistence ----------
  const KEY = 'dl02456_trainer_v1';
  let store = { stats: {}, wrong: {}, browse: {} };
  try { const raw = JSON.parse(localStorage.getItem(KEY)); if (raw && raw.stats) store = raw; } catch (e) { /* storage unavailable */ }
  store.browse = store.browse || {};
  const save = () => { try { localStorage.setItem(KEY, JSON.stringify(store)); } catch (e) { /* ignore */ } };
  function record(id, ok) {
    const st = store.stats[id] || (store.stats[id] = { a: 0, c: 0 });
    st.a++; if (ok) { st.c++; delete store.wrong[id]; } else store.wrong[id] = 1;
    save();
  }

  function typeset(node) {
    if (window.renderMathInElement) {
      window.renderMathInElement(node, { delimiters: [{ left: '\\[', right: '\\]', display: true }, { left: '\\(', right: '\\)', display: false }], throwOnError: false });
    }
  }

  // ---------- question card ----------
  const LETTERS = ['A', 'B', 'C', 'D', 'E'];
  // state: { chosen: index|null, revealed: bool }
  function questionCard(inst, state, onChoose, number) {
    const card = el('article', 'qcard');
    const s = inst.src;
    card.appendChild(el('div', 'qmeta',
      `${number ? `<span class="qnum">Question ${number}</span>` : ''}<span class="tag">Week ${s.week}</span><span class="tag">${s.topic}</span>` +
      `<span class="tag ${DIFFS[s.diff][0]}">${DIFFS[s.diff][1]}</span>${s.gen ? '<span class="tag gen" title="Numbers are regenerated every time">new numbers each time</span>' : ''}`));
    card.appendChild(el('div', 'qtext', inst.q));
    const list = el('div', 'opts');
    [...inst.opts, "Don't know"].forEach((o, i) => {
      const b = el('button', 'opt', `<span class="letter">${LETTERS[i]}</span><span class="otext">${o}</span>`);
      b.type = 'button';
      if (state.chosen === i) b.classList.add('chosen');
      if (state.revealed) {
        b.disabled = true;
        if (i === inst.correct) b.classList.add('right');
        else if (state.chosen === i && i < 4) b.classList.add('wrong');
      } else b.addEventListener('click', () => onChoose(i));
      list.appendChild(b);
    });
    card.appendChild(list);
    if (state.revealed) {
      const ok = state.chosen === inst.correct;
      const verdict = ok ? 'Correct' : state.chosen == null ? `Not answered — the answer is ${LETTERS[inst.correct]}` : state.chosen === 4 ? `The answer is ${LETTERS[inst.correct]}` : `Not quite — the answer is ${LETTERS[inst.correct]}`;
      card.appendChild(el('div', `solution ${ok ? 'ok' : 'no'}`, `<div class="verdict">${verdict}</div><div><b>Solution.</b> ${inst.s}</div>`));
    }
    typeset(card);
    return card;
  }

  // =====================================================================
  // PRACTICE
  // =====================================================================
  const P = { weeks: new Set([1, 2, 3, 4, 5, 6, 7, 8]), diff: 'all', type: 'all', mistakes: false, inst: null, state: null, n: 0, c: 0, recent: [] };

  function practicePool() {
    return SOURCES.filter((s) => P.weeks.has(s.week) && (P.diff === 'all' || s.diff === +P.diff) && (P.type === 'all' || s.type === P.type) && (!P.mistakes || store.wrong[s.id]));
  }
  function nextPractice() {
    const pool = practicePool();
    if (!pool.length) { P.inst = null; return renderPractice(); }
    const keep = Math.min(P.recent.length, Math.max(0, pool.length - 1), 25);
    const block = new Set(P.recent.slice(-keep));
    const fresh = pool.filter((s) => !block.has(s.id));
    const src = pick(fresh.length ? fresh : pool);
    P.recent.push(src.id); if (P.recent.length > 60) P.recent.shift();
    P.inst = instantiate(src); P.state = { chosen: null, revealed: false };
    renderPractice();
  }
  function choosePractice(i) {
    if (P.state.revealed) return;
    P.state = { chosen: i, revealed: true };
    const ok = i === P.inst.correct;
    P.n++; if (ok) P.c++;
    record(P.inst.src.id, ok);
    renderPractice();
  }
  // Week chips + difficulty/type selects, shared by Practice and All questions.
  function buildFilters(box, F, onChange) {
    box.innerHTML = '';
    const weeks = el('div', 'chips');
    weeks.appendChild(el('span', 'flabel', 'Weeks'));
    for (let w = 1; w <= 8; w++) {
      const b = el('button', 'chip' + (F.weeks.has(w) ? ' on' : ''), `${w}`); b.type = 'button'; b.title = WEEKS[w];
      b.setAttribute('aria-pressed', F.weeks.has(w));
      b.addEventListener('click', () => { F.weeks.has(w) ? F.weeks.delete(w) : F.weeks.add(w); onChange(); });
      weeks.appendChild(b);
    }
    const all = el('button', 'chip ghost', F.weeks.size === 8 ? 'none' : 'all'); all.type = 'button';
    all.addEventListener('click', () => { F.weeks = new Set(F.weeks.size === 8 ? [] : [1, 2, 3, 4, 5, 6, 7, 8]); onChange(); });
    weeks.appendChild(all);
    box.appendChild(weeks);
    const row = el('div', 'frow');
    row.sel = (label, key, options) => {
      const l = el('label', 'fsel', `<span class="flabel">${label}</span>`), s = el('select');
      for (const [v, t] of options) { const o = el('option', null, t); o.value = v; if (String(F[key]) === v) o.selected = true; s.appendChild(o); }
      s.addEventListener('change', () => { F[key] = s.value; onChange(); });
      l.appendChild(s); row.appendChild(l);
    };
    row.sel('Difficulty', 'diff', [['all', 'All'], ['1', 'Exam level'], ['2', 'Harder'], ['3', 'Challenge']]);
    row.sel('Type', 'type', [['all', 'All'], ['calc', TYPES.calc], ['code', TYPES.code], ['concept', TYPES.concept]]);
    box.appendChild(row);
    return row;
  }
  function renderPracticeFilters() {
    const row = buildFilters($('#p-filters'), P, () => { renderPracticeFilters(); nextPractice(); });
    const m = el('label', 'fcheck', `<input type="checkbox" ${P.mistakes ? 'checked' : ''}> Only questions I got wrong (${Object.keys(store.wrong).filter((id) => SRC[id]).length})`);
    $('input', m).addEventListener('change', (e) => { P.mistakes = e.target.checked; nextPractice(); });
    row.appendChild(m);
  }
  function renderPractice() {
    const body = $('#p-body'); body.innerHTML = '';
    const pool = practicePool();
    $('#p-score').textContent = P.n ? `This session: ${P.c} / ${P.n} correct (${Math.round(100 * P.c / P.n)}%)` : `${pool.length} question sources match the filters`;
    if (!P.inst) {
      body.appendChild(el('div', 'empty', P.mistakes ? 'No outstanding mistakes with these filters. Untick "Only questions I got wrong" to continue.' : 'No questions match these filters. Select at least one week.'));
      return;
    }
    body.appendChild(questionCard(P.inst, P.state, choosePractice));
    const bar = el('div', 'actions');
    if (P.state.revealed) {
      const nx = el('button', 'btn primary', 'Next question <kbd>Enter</kbd>'); nx.type = 'button'; nx.addEventListener('click', nextPractice); bar.appendChild(nx);
      const clr = el('button', 'btn', 'Clear answer & retry'); clr.type = 'button';
      clr.addEventListener('click', () => { P.n--; if (P.state.chosen === P.inst.correct) P.c--; P.state = { chosen: null, revealed: false }; renderPractice(); });
      bar.appendChild(clr);
      if (P.inst.src.gen) {
        const again = el('button', 'btn', 'Same type, new numbers'); again.type = 'button';
        again.addEventListener('click', () => { P.inst = instantiate(P.inst.src); P.state = { chosen: null, revealed: false }; renderPractice(); });
        bar.appendChild(again);
      }
    } else {
      const sk = el('button', 'btn', 'Skip'); sk.type = 'button'; sk.addEventListener('click', nextPractice); bar.appendChild(sk);
      bar.appendChild(el('span', 'hint', 'Keys: A–E to answer'));
    }
    body.appendChild(bar);
  }

  // =====================================================================
  // ALL QUESTIONS — one scrollable list, answer in any order, clear to retake
  // =====================================================================
  const B = { weeks: new Set([1, 2, 3, 4, 5, 6, 7, 8]), diff: 'all', type: 'all', status: 'all', items: {} };
  function bItem(src) {
    let it = B.items[src.id];
    if (!it) {
      const inst = instantiate(src), saved = store.browse[src.id];
      const chosen = src.gen || saved == null ? null : saved === 4 ? 4 : inst.order.indexOf(saved);
      it = B.items[src.id] = { inst, state: { chosen, revealed: chosen != null } };
    }
    return it;
  }
  const bStatus = (it) => (!it.state.revealed ? 'open' : it.state.chosen === it.inst.correct ? 'right' : 'wrong');
  function bClear(src) {
    const it = bItem(src);
    it.state = { chosen: null, revealed: false };
    delete store.browse[src.id];
  }
  function renderBrowse() {
    const row = buildFilters($('#b-filters'), B, renderBrowse);
    row.sel('Show', 'status', [['all', 'All'], ['open', 'Unanswered'], ['wrong', 'Answered wrong'], ['right', 'Answered right'], ['done', 'All answered']]);
    const inFilter = SOURCES.filter((s) => B.weeks.has(s.week) && (B.diff === 'all' || s.diff === +B.diff) && (B.type === 'all' || s.type === B.type))
      .sort((a, b) => a.week - b.week || a.diff - b.diff);
    const list = inFilter.filter((s) => { const st = bStatus(bItem(s)); return B.status === 'all' || B.status === st || (B.status === 'done' && st !== 'open'); });
    const summary = $('#b-summary'), index = $('#b-index'), body = $('#b-body');
    index.innerHTML = ''; body.innerHTML = '';
    const chips = {};
    const refresh = () => {
      const sts = list.map((s) => bStatus(bItem(s)));
      const r = sts.filter((x) => x === 'right').length, w = sts.filter((x) => x === 'wrong').length;
      summary.innerHTML = '';
      summary.appendChild(el('span', null, `${list.length} questions · ${r + w} answered · ${r} right · ${w} wrong`));
      const clr = el('button', 'btn small', `Clear all answers (${r + w})`); clr.type = 'button'; clr.disabled = !(r + w);
      clr.addEventListener('click', () => { if (confirm(`Clear your answers to the ${r + w} answered questions in this list so you can retake them?`)) { list.forEach(bClear); save(); renderBrowse(); } });
      summary.appendChild(clr);
      list.forEach((s, i) => { chips[s.id].className = 'qi ' + sts[i]; chips[s.id].setAttribute('aria-label', `Question ${i + 1}, ${sts[i] === 'open' ? 'unanswered' : sts[i]}`); });
    };
    if (!list.length) { summary.textContent = ''; body.appendChild(el('div', 'empty', 'No questions match these filters.')); return; }
    list.forEach((src, i) => {
      const slot = el('div', 'bslot'), it = bItem(src);
      const chip = el('button', 'qi', `${i + 1}`); chip.type = 'button'; chip.title = `Week ${src.week} · ${src.topic}`;
      chip.addEventListener('click', () => slot.scrollIntoView({ behavior: 'smooth', block: 'start' }));
      chips[src.id] = chip; index.appendChild(chip);
      const draw = () => {
        slot.innerHTML = '';
        slot.appendChild(questionCard(it.inst, it.state, (c) => {
          it.state = { chosen: c, revealed: true };
          record(src.id, c === it.inst.correct);
          if (!src.gen) store.browse[src.id] = c === 4 ? 4 : it.inst.order[c];
          save(); draw(); refresh();
        }, i + 1));
        const bar = el('div', 'actions cardactions');
        if (it.state.revealed) {
          const clr = el('button', 'btn small', 'Clear answer'); clr.type = 'button';
          clr.addEventListener('click', () => { bClear(src); save(); draw(); refresh(); });
          bar.appendChild(clr);
        }
        if (src.gen) {
          const nw = el('button', 'btn small', 'New numbers'); nw.type = 'button';
          nw.addEventListener('click', () => { it.inst = instantiate(src); it.state = { chosen: null, revealed: false }; draw(); refresh(); });
          bar.appendChild(nw);
        }
        if (bar.children.length) slot.firstChild.appendChild(bar);
      };
      draw(); body.appendChild(slot);
    });
    refresh();
  }

  // =====================================================================
  // MOCK EXAM
  // =====================================================================
  const X = { phase: 'setup', items: [], states: [], end: 0, timer: null, n: 10, mins: 60, mode: 'exam', used: 0 };

  function buildExam(n, mode) {
    const weeks = shuffle([1, 2, 3, 4, 5, 6, 7, 8]), used = new Set(), items = [];
    // Real 2025–2026 written & mock papers are ~40% PyTorch code, ~50% calculations, and ~10% concepts.
    let slots = null;
    if (mode === 'code') {
      slots = Array(n).fill('code');
    } else if (mode === 'exam') {
      const nConcept = Math.max(1, Math.round(n * 0.1));
      const nCode = Math.round(n * 0.4);
      const nCalc = n - nCode - nConcept;
      slots = shuffle([...Array(nCode).fill('code'), ...Array(nCalc).fill('calc'), ...Array(nConcept).fill('concept')]);
    }
    for (let i = 0; i < n; i++) {
      const w = weeks[i % 8];
      const d = mode === 'exam' ? 1 : mode === 'hard' ? 2 : mode === 'challenge' ? (Math.random() < 0.6 ? 3 : 2) : Math.random() < 0.35 ? 2 : 1;
      let c;
      if (slots) {
        const want = slots[i];
        c = SOURCES.filter((s) => s.week === w && s.type === want && s.diff === d && !used.has(s.id));
        if (!c.length) c = SOURCES.filter((s) => s.week === w && s.type === want && s.diff <= 2 && !used.has(s.id));
        if (!c.length) c = SOURCES.filter((s) => s.week === w && s.type === want && !used.has(s.id));
        if (!c.length) c = SOURCES.filter((s) => s.type === want && s.diff <= 2 && !used.has(s.id));
        if (!c.length) c = SOURCES.filter((s) => s.type === want && !used.has(s.id));
      } else {
        c = SOURCES.filter((s) => s.week === w && s.diff === d && !used.has(s.id));
        if (!c.length && d === 3) c = SOURCES.filter((s) => s.week === w && s.diff === 2 && !used.has(s.id));
      }
      if (!c.length) c = SOURCES.filter((s) => s.week === w && !used.has(s.id));
      if (!c.length) c = SOURCES.filter((s) => !used.has(s.id));
      let src;
      if (slots) src = pick(c);
      else {
        const heavy = c.filter((s) => s.type !== 'concept');
        src = pick(heavy.length && Math.random() < 0.75 ? heavy : c);
      }
      used.add(src.id); items.push(instantiate(src));
    }
    return items.sort((a, b) => a.src.week - b.src.week);
  }
  function startExam() {
    X.items = buildExam(X.n, X.mode); X.states = X.items.map(() => ({ chosen: null, revealed: false }));
    X.phase = 'run'; X.end = Date.now() + X.mins * 60000; X.used = 0;
    clearInterval(X.timer); X.timer = setInterval(tick, 500);
    renderExam(); window.scrollTo(0, 0);
  }
  function tick() {
    const left = Math.max(0, X.end - Date.now()), t = $('#x-time');
    if (t) { const s = Math.ceil(left / 1000); t.textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`; t.classList.toggle('low', s < 300); }
    if (left <= 0) finishExam();
  }
  function finishExam() {
    if (X.phase !== 'run') return;
    clearInterval(X.timer);
    X.used = Math.round((X.mins * 60000 - Math.max(0, X.end - Date.now())) / 1000);
    X.states.forEach((st, i) => { st.revealed = true; record(X.items[i].src.id, st.chosen === X.items[i].correct); });
    X.phase = 'review'; renderExam(); window.scrollTo(0, 0);
  }
  function renderExam() {
    const root = $('#x-body'); root.innerHTML = '';
    if (X.phase === 'setup') {
      const f = el('div', 'panel', `
        <h2>Mock exam</h2>
        <p>A timed paper in the format of the 2025–2026 exam: multiple choice with options A–D and "Don't know", one question after another, mixed across all eight weeks. Solutions are shown only after you hand in.</p>
        <div class="frow">
          <label class="fsel"><span class="flabel">Questions</span><select id="x-n"><option>8</option><option selected>10</option><option>15</option><option>20</option></select></label>
          <label class="fsel"><span class="flabel">Time</span><select id="x-m"><option value="30">30 min</option><option value="45">45 min</option><option value="60" selected>60 min</option><option value="90">90 min</option><option value="120">120 min</option></select></label>
          <label class="fsel"><span class="flabel">Difficulty / mix</span><select id="x-d"><option value="exam">Exam level (2025–26 pattern: ~40% code, ~50% calc, ~10% concept)</option><option value="code">PyTorch / code snippets only</option><option value="mixed">Mixed (code, calc &amp; concepts, ~1/3 harder)</option><option value="hard">Harder only</option><option value="challenge">Challenge (above the real exam)</option></select></label>
        </div>
        <div class="actions"><button type="button" class="btn primary" id="x-start">Start exam</button></div>
        <p class="hint">Check the official exam information for the real duration and how answers are scored; this trainer just counts correct answers.</p>`);
      root.appendChild(f);
      $('#x-n').value = X.n; $('#x-m').value = X.mins; $('#x-d').value = X.mode;
      $('#x-start').addEventListener('click', () => { X.n = +$('#x-n').value; X.mins = +$('#x-m').value; X.mode = $('#x-d').value; startExam(); });
      return;
    }
    if (X.phase === 'run') {
      const done = X.states.filter((s) => s.chosen != null).length;
      const bar = el('div', 'xbar', `<span><b id="x-done">${done}</b> / ${X.items.length} answered</span><span class="xtime" id="x-time"></span>`);
      const hand = el('button', 'btn primary', 'Hand in'); hand.type = 'button';
      hand.addEventListener('click', () => { const open = X.states.filter((s) => s.chosen == null).length; if (!open || confirm(`${open} question${open > 1 ? 's are' : ' is'} unanswered. Hand in anyway?`)) finishExam(); });
      bar.appendChild(hand); root.appendChild(bar);
      X.items.forEach((inst, i) => {
        const slot = el('div');
        const draw = () => { slot.innerHTML = ''; slot.appendChild(questionCard(inst, X.states[i], (c) => { X.states[i].chosen = X.states[i].chosen === c ? null : c; draw(); $('#x-done').textContent = X.states.filter((s) => s.chosen != null).length; }, i + 1)); };
        draw(); root.appendChild(slot);
      });
      tick();
      return;
    }
    // review
    const right = X.states.filter((s, i) => s.chosen === X.items[i].correct).length;
    const dk = X.states.filter((s) => s.chosen == null || s.chosen === 4).length, wrong = X.items.length - right - dk;
    const byWeek = {};
    X.items.forEach((inst, i) => { const w = inst.src.week, b = byWeek[w] || (byWeek[w] = [0, 0]); b[1]++; if (X.states[i].chosen === inst.correct) b[0]++; });
    const res = el('div', 'panel', `
      <h2>Result: ${right} / ${X.items.length} correct</h2>
      <p>${wrong} wrong · ${dk} "Don't know" or unanswered · time used ${Math.floor(X.used / 60)} min ${X.used % 60} s</p>
      <div class="wkgrid">${Object.keys(byWeek).map((w) => `<span class="wk ${byWeek[w][0] === byWeek[w][1] ? 'good' : byWeek[w][0] === 0 ? 'bad' : ''}">Week ${w}: ${byWeek[w][0]}/${byWeek[w][1]}</span>`).join('')}</div>
      <div class="actions"><button type="button" class="btn primary" id="x-again">New exam</button></div>`);
    root.appendChild(res);
    $('#x-again').addEventListener('click', () => { X.phase = 'setup'; renderExam(); });
    X.items.forEach((inst, i) => root.appendChild(questionCard(inst, X.states[i], () => {}, i + 1)));
  }

  // =====================================================================
  // CHEAT SHEET
  // =====================================================================
  const C = { week: 'all', q: '' };
  function renderSheet() {
    const nav = $('#c-nav'); nav.innerHTML = '';
    const mk = (v, label, title) => {
      const b = el('button', 'chip' + (String(C.week) === String(v) ? ' on' : ''), label); b.type = 'button'; if (title) b.title = title;
      b.addEventListener('click', () => { C.week = v; renderSheet(); }); nav.appendChild(b);
    };
    mk('all', 'All'); mk(0, 'Tactics');
    for (let w = 1; w <= 8; w++) mk(w, `W${w}`, WEEKS[w]);
    mk(9, 'PyTorch');
    const body = $('#c-body'); body.innerHTML = '';
    const q = C.q.trim().toLowerCase();
    let shown = 0, lastWeek = null;
    for (const s of window.CHEATSHEET) {
      if (C.week !== 'all' && +C.week !== s.week) continue;
      const card = el('section', 'sheet', `<h3>${s.title}</h3>${s.html}`);
      if (q && !card.textContent.toLowerCase().includes(q)) continue;
      if (s.week !== lastWeek) { body.appendChild(el('h2', 'sheetweek', s.week >= 1 && s.week <= 8 ? `Week ${s.week} — ${WEEKS[s.week]}` : SHEET_TITLES[s.week])); lastWeek = s.week; }
      body.appendChild(card); shown++;
    }
    if (!shown) body.appendChild(el('div', 'empty', 'Nothing matches that search.'));
    typeset(body);
  }

  // =====================================================================
  // PROGRESS
  // =====================================================================
  function renderProgress() {
    const root = $('#g-body'); root.innerHTML = '';
    const agg = (key) => {
      const m = {};
      for (const s of SOURCES) {
        const k = key(s), r = m[k] || (m[k] = { a: 0, c: 0, total: 0, seen: 0 }), st = store.stats[s.id];
        r.total++; if (st) { r.a += st.a; r.c += st.c; r.seen++; }
      }
      return m;
    };
    const tot = Object.values(store.stats).reduce((t, s) => [t[0] + s.a, t[1] + s.c], [0, 0]);
    root.appendChild(el('div', 'panel', `<h2>Progress</h2><p>${tot[0] ? `${tot[0]} questions answered, ${tot[1]} correct (${Math.round(100 * tot[1] / tot[0])}%).` : 'Nothing answered yet — start in Practice.'} The bank has ${window.QUESTIONS.length} written questions and ${window.GENERATORS.length} generators that produce new numbers every time.</p>`));
    const row = (name, r) => {
      const pct = r.a ? Math.round(100 * r.c / r.a) : null;
      return `<tr><td>${name}</td><td class="num">${r.seen}/${r.total}</td><td class="num">${r.a}</td><td class="num">${pct == null ? '–' : pct + '%'}</td><td><div class="meter" role="img" aria-label="${pct == null ? 'no data' : pct + ' percent correct'}"><div style="width:${pct || 0}%" class="${pct == null ? '' : pct >= 75 ? 'good' : pct >= 50 ? 'mid' : 'bad'}"></div></div></td></tr>`;
    };
    const head = '<tr><th></th><th class="num">Sources seen</th><th class="num">Answered</th><th class="num">Correct</th><th>Accuracy</th></tr>';
    const bw = agg((s) => s.week);
    root.appendChild(el('div', 'panel', `<h3>By week</h3><div class="tscroll"><table class="ptable">${head}${Object.keys(bw).map((w) => row(`Week ${w} — ${WEEKS[w]}`, bw[w])).join('')}</table></div>`));
    const bt = agg((s) => `W${s.week} · ${s.topic}`);
    const weak = Object.entries(bt).filter(([, r]) => r.a >= 3).sort((a, b) => a[1].c / a[1].a - b[1].c / b[1].a).slice(0, 8);
    root.appendChild(el('div', 'panel', `<h3>Weakest topics</h3>${weak.length ? `<div class="tscroll"><table class="ptable">${head}${weak.map(([k, r]) => row(k, r)).join('')}</table></div>` : '<p class="hint">Appears once you have answered at least three questions on a topic.</p>'}`));
    const act = el('div', 'actions');
    const nWrong = Object.keys(store.wrong).filter((id) => SRC[id]).length;
    const rev = el('button', 'btn primary', `Practise my mistakes (${nWrong})`); rev.type = 'button'; rev.disabled = !nWrong;
    rev.addEventListener('click', () => { P.mistakes = true; P.weeks = new Set([1, 2, 3, 4, 5, 6, 7, 8]); P.diff = 'all'; P.type = 'all'; show('practice'); renderPracticeFilters(); nextPractice(); });
    const reset = el('button', 'btn danger', 'Reset progress'); reset.type = 'button';
    reset.addEventListener('click', () => { if (confirm('Delete all saved progress on this device?')) { store = { stats: {}, wrong: {}, browse: {} }; B.items = {}; save(); renderProgress(); } });
    act.appendChild(rev); act.appendChild(reset); root.appendChild(act);
  }

  // ---------- navigation ----------
  function show(tab) {
    document.querySelectorAll('main > section').forEach((s) => { s.hidden = s.id !== tab; });
    document.querySelectorAll('nav button').forEach((b) => { const on = b.dataset.tab === tab; b.classList.toggle('on', on); b.setAttribute('aria-selected', on); });
    if (tab === 'sheet') renderSheet();
    if (tab === 'progress') renderProgress();
    if (tab === 'practice') { renderPracticeFilters(); renderPractice(); }
    if (tab === 'exam') renderExam();
    if (tab === 'browse') renderBrowse();
    try { localStorage.setItem(KEY + '_tab', tab); } catch (e) { /* ignore */ }
  }
  document.querySelectorAll('nav button').forEach((b) => b.addEventListener('click', () => show(b.dataset.tab)));
  $('#c-search').addEventListener('input', (e) => { C.q = e.target.value; renderSheet(); });
  $('#c-print').addEventListener('click', () => window.print());
  document.addEventListener('keydown', (e) => {
    if ($('#practice').hidden || !P.inst || e.metaKey || e.ctrlKey || e.altKey || /INPUT|SELECT|TEXTAREA/.test(e.target.tagName)) return;
    const k = e.key.toLowerCase(), i = 'abcde'.indexOf(k);
    if (!P.state.revealed && i >= 0 && k.length === 1) { e.preventDefault(); choosePractice(i); }
    else if (P.state.revealed && (k === 'enter' || k === 'n')) { e.preventDefault(); nextPractice(); }
  });

  // ---------- theme toggle (Antigravity dark default + light mode) ----------
  const THEME_KEY = KEY + '_theme';
  const SUN_SVG = '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32 1.41 1.41M2 12h2m16 0h2M4.93 19.07l1.41-1.41m11.32-11.32 1.41-1.41"/></svg>';
  const MOON_SVG = '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>';
  function applyTheme(t) {
    const theme = t === 'light' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', theme);
    const btn = $('#theme-toggle');
    if (btn) {
      btn.innerHTML = theme === 'dark' ? SUN_SVG : MOON_SVG;
      btn.setAttribute('aria-label', theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode');
    }
    try { localStorage.setItem(THEME_KEY, theme); } catch (e) { /* ignore */ }
  }
  let savedTheme = 'dark';
  try { savedTheme = localStorage.getItem(THEME_KEY) || 'dark'; } catch (e) { /* ignore */ }
  applyTheme(savedTheme);
  const themeBtn = $('#theme-toggle');
  if (themeBtn) themeBtn.addEventListener('click', () => applyTheme(document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark'));

  if (!window.katex) $('#offline').hidden = false;
  let startTab = 'practice';
  try { startTab = localStorage.getItem(KEY + '_tab') || 'practice'; } catch (e) { /* ignore */ }
  if (!['practice', 'browse', 'exam', 'sheet', 'progress'].includes(startTab)) startTab = 'practice';
  renderPracticeFilters(); nextPractice(); show(startTab);
})();
