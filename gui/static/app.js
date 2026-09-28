'use strict';

const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));

const S = {
  frames: [],          // telemetry samples for the current episode
  route: null,
  bounds: {planner: {}, mpc: {}},
  params: {planner: {}, mpc: {}},
  proposal: null,
  phase: 'idle',
  hasEpisode: false,
  project: null,
  scripts: {},
};

const MAX_POINTS = 4000;

/* ── bootstrap ─────────────────────────────────────────────────────────── */

async function boot() {
  const r = await fetch('/api/bootstrap').then((x) => x.json());
  S.bounds.planner = r.planner_bounds;
  S.bounds.mpc = r.mpc_bounds;
  S.params.planner = r.planner_params;
  S.params.mpc = r.mpc_params;

  renderConfig(r.config_fields, r.towns);
  renderModels(r.models, r.model);
  renderParams();
  renderChips();
  if (r.api_key_set) $('#key-state').textContent = 'set';
  renderProject(r.project, r.projects, r.baseline);
  S.scripts = r.scripts || {}; renderScriptSelect();
  applyState(r.state || {});
  connect();
  sizeCanvases();
}

function renderConfig(fields, towns) {
  const host = $('#config-fields');
  host.innerHTML = '';
  fields.forEach((f) => {
    const wrap = document.createElement('label');
    wrap.className = 'field';
    const span = document.createElement('span');
    span.textContent = f.label;
    wrap.appendChild(span);
    let el;
    if (f.kind === 'select') {
      el = document.createElement('select');
      towns.forEach((t) => {
        const o = document.createElement('option');
        o.value = t; o.textContent = t;
        if (t === f.value) o.selected = true;
        el.appendChild(o);
      });
    } else if (f.kind === 'bool') {
      el = document.createElement('input');
      el.type = 'checkbox';
      el.checked = !!f.value;
    } else {
      el = document.createElement('input');
      el.type = (f.kind === 'text') ? 'text' : 'number';
      if (f.kind === 'float') el.step = 'any';
      el.value = f.value;
    }
    el.dataset.name = f.name;
    el.dataset.kind = f.kind;
    wrap.appendChild(el);
    host.appendChild(wrap);
  });
}

function renderModels(models, current) {
  const sel = $('#model-select');
  sel.innerHTML = '';
  models.forEach(([id, label]) => {
    const o = document.createElement('option');
    o.value = id; o.textContent = label;
    if (id === current) o.selected = true;
    sel.appendChild(o);
  });
}

function renderParams() {
  ['planner', 'mpc'].forEach((which) => {
    const host = $('#params-' + which);
    host.innerHTML = '';
    Object.entries(S.params[which]).forEach(([k, v]) => {
      const b = S.bounds[which][k] || [null, null];
      const row = document.createElement('div');
      row.className = 'prow';
      const lab = document.createElement('label');
      lab.textContent = k;
      const sm = document.createElement('span');
      sm.className = 'bounds';
      sm.textContent = (b[0] === null) ? '' : b[0] + ' … ' + b[1];
      lab.appendChild(sm);
      const inp = document.createElement('input');
      inp.type = 'number'; inp.step = 'any'; inp.value = v;
      inp.dataset.key = k; inp.dataset.which = which;
      inp.addEventListener('input', () => {
        const n = parseFloat(inp.value);
        const bad = b[0] !== null && (n < b[0] || n > b[1]);
        inp.classList.toggle('out', bad);
      });
      row.append(lab, inp);
      host.appendChild(row);
    });
  });
}

const CHIPS = ['drive more smoothly', 'drive slow', 'reduce velocity oscillations',
  'overtake sooner', 'keep a bigger gap', 'you may take longer'];

function renderChips() {
  const host = $('#feedback-chips');
  CHIPS.forEach((c) => {
    const b = document.createElement('button');
    b.className = 'chip'; b.textContent = c; b.type = 'button';
    b.onclick = () => {
      const ta = $('#feedback');
      ta.value = ta.value ? ta.value.replace(/\s*$/, ', ') + c : c;
      ta.focus();
    };
    host.appendChild(b);
  });
}

/* ── live stream ───────────────────────────────────────────────────────── */

function connect() {
  const es = new EventSource('/api/stream');
  es.onopen = () => $('#conn-dot').classList.add('on');
  es.onerror = () => $('#conn-dot').classList.remove('on');
  es.onmessage = (ev) => {
    let m;
    try { m = JSON.parse(ev.data); } catch (e) { return; }
    if (m.kind === 'telemetry') {
      S.frames.push(...m.payload);
      if (S.frames.length > MAX_POINTS) S.frames.splice(0, S.frames.length - MAX_POINTS);
      draw();
    } else if (m.kind === 'state') {
      applyState(m.payload);
    }
  };
}

/* The loop has an order: an episode must exist before feedback means
   anything, and a proposal must exist before it can be applied. The stepper
   shows where you are and the buttons enforce it. */
function setStep(n) {
  $$('#stepper li').forEach((li) => {
    const i = Number(li.dataset.step);
    li.classList.toggle('active', i === n);
    li.classList.toggle('done', i < n);
  });
}

function applyState(st) {
  if (!st) return;
  // 1. Absorb everything the message carries into S FIRST. The button
  //    enable/disable logic below reads S.proposal and S.hasEpisode; in the
  //    original order it ran before renderProposal() had stored the proposal,
  //    so a proposal arriving in a single state message (the normal path
  //    after "Ask the agent") left "Apply & run" visible but disabled. A page
  //    reload masked it because bootstrap + the SSE welcome message run this
  //    function twice.
  if (st.message !== undefined) $('#status-msg').textContent = st.message || '';
  if (st.route) { S.route = st.route; draw(); }
  if (st.phase === 'running' && st.metrics === null) { S.frames = []; draw(); }
  if (st.metrics) { S.hasEpisode = true; renderMetrics(st.metrics); }
  if (st.proposal !== undefined) renderProposal(st.proposal);   // sets S.proposal
  if (st.history) renderHistory(st.history);

  // 2. Now derive the controls from the up-to-date S.
  if (st.phase) {
    S.phase = st.phase;
    const p = $('#phase-pill');
    p.textContent = st.phase;
    p.className = 'pill ' + st.phase;
    const busy = st.phase === 'running';
    $('#run-baseline').disabled = busy;
    $('#run-validate').disabled = busy;
    $('#project-open').disabled = busy;
    $('#project-select').disabled = busy;
    // Feedback is only meaningful once there is an episode to react to.
    $('#ask-agent').disabled = busy || !S.hasEpisode;
    $('#apply-proposal').disabled = busy || !S.proposal;
    $('#feedback').placeholder = S.hasEpisode
      ? 'e.g. drive more smoothly, you may reduce speed'
      : 'Run the baseline first, then describe what you want changed.';
    if (busy) setStep(S.hasEpisode ? 4 : 1);
    else if (!S.hasEpisode) setStep(1);
    else if (S.proposal) setStep(4);
    else setStep(3);
  }
}

/* ── canvas helpers ────────────────────────────────────────────────────── */

function sizeCanvases() {
  const dpr = window.devicePixelRatio || 1;
  $$('canvas').forEach((c) => {
    const r = c.getBoundingClientRect();
    c.width = Math.max(1, Math.floor(r.width * dpr));
    c.height = Math.max(1, Math.floor((c.dataset.h || c.clientHeight) * dpr));
    c.getContext('2d').setTransform(dpr, 0, 0, dpr, 0, 0);
  });
  draw();
}
window.addEventListener('resize', sizeCanvases);

function css(v) { return getComputedStyle(document.body).getPropertyValue(v).trim(); }

function drawMap() {
  const c = $('#map'), g = c.getContext('2d');
  const W = c.clientWidth, H = c.clientHeight;
  g.clearRect(0, 0, W, H);
  g.fillStyle = '#0a0d13'; g.fillRect(0, 0, W, H);

  const pts = [];
  if (S.route) pts.push(...S.route);
  S.frames.forEach((f) => { if (f.x != null) pts.push([f.x, f.y]); });
  if (!pts.length) {
    g.fillStyle = '#5d6779'; g.font = '12px system-ui'; g.textAlign = 'center';
    g.fillText('waiting for telemetry…', W / 2, H / 2);
    return;
  }
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  pts.forEach(([x, y]) => {
    x0 = Math.min(x0, x); x1 = Math.max(x1, x);
    y0 = Math.min(y0, y); y1 = Math.max(y1, y);
  });
  const pad = 26;
  const sx = (x1 - x0) || 1, sy = (y1 - y0) || 1;
  const s = Math.min((W - 2 * pad) / sx, (H - 2 * pad) / sy);
  const ox = (W - s * sx) / 2 - s * x0;
  const oy = (H - s * sy) / 2 - s * y0;
  const P = (x, y) => [x * s + ox, y * s + oy];   // CARLA y is south-positive

  if (S.route && S.route.length > 1) {
    g.strokeStyle = '#3a4457'; g.lineWidth = 6; g.lineJoin = 'round';
    g.beginPath();
    S.route.forEach(([x, y], i) => { const [a, b] = P(x, y); i ? g.lineTo(a, b) : g.moveTo(a, b); });
    g.stroke();
  }
  // ego trail
  g.strokeStyle = css('--ego'); g.lineWidth = 2; g.beginPath();
  let started = false;
  S.frames.forEach((f) => {
    if (f.x == null) return;
    const [a, b] = P(f.x, f.y);
    started ? g.lineTo(a, b) : (g.moveTo(a, b), started = true);
  });
  g.stroke();

  const last = S.frames[S.frames.length - 1];
  if (last) {
    (last.others || []).forEach((o) => carAt(g, P(o[0], o[1]), o[2], css('--other')));
    if (last.x != null) carAt(g, P(last.x, last.y), last.yaw, css('--ego'), true);
    $('#planner-state').textContent = last.state || '—';
  }
}

function carAt(g, [x, y], yaw, color, big) {
  const L = big ? 9 : 7, Wd = big ? 4.5 : 3.5;
  g.save(); g.translate(x, y); g.rotate(yaw || 0);
  g.fillStyle = color;
  g.beginPath();
  g.moveTo(L, 0); g.lineTo(-L * 0.7, Wd); g.lineTo(-L * 0.5, 0); g.lineTo(-L * 0.7, -Wd);
  g.closePath(); g.fill();
  g.restore();
}

const PLOTS = {
  speed: {series: [['v', '--ego'], ['v_ref', '--warn']], unit: 'm/s', el: '#r-speed'},
  steer: {series: [['steer', '--accent-2']], unit: 'rad', el: '#r-steer'},
  accel: {series: [['accel', '--ok']], unit: 'm/s²', el: '#r-accel'},
  solve: {series: [['solve_ms', '--bad']], unit: 'ms', el: '#r-solve'},
};

function drawPlot(canvas) {
  const key = canvas.dataset.plot, spec = PLOTS[key];
  const g = canvas.getContext('2d');
  const W = canvas.clientWidth, H = canvas.clientHeight;
  g.clearRect(0, 0, W, H);
  g.fillStyle = '#0a0d13'; g.fillRect(0, 0, W, H);
  if (S.frames.length < 2) return;

  let lo = Infinity, hi = -Infinity;
  spec.series.forEach(([f]) => S.frames.forEach((s) => {
    const v = s[f];
    if (v != null && isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  }));
  if (!isFinite(lo)) return;
  if (hi - lo < 1e-6) { hi += 0.5; lo -= 0.5; }
  const m = (hi - lo) * 0.12; lo -= m; hi += m;
  const pad = 4;
  const X = (i) => pad + i * (W - 2 * pad) / (S.frames.length - 1);
  const Y = (v) => H - pad - (v - lo) * (H - 2 * pad) / (hi - lo);

  // zero line
  if (lo < 0 && hi > 0) {
    g.strokeStyle = '#242c3a'; g.lineWidth = 1;
    g.beginPath(); g.moveTo(0, Y(0)); g.lineTo(W, Y(0)); g.stroke();
  }
  spec.series.forEach(([f, col], si) => {
    g.strokeStyle = css(col); g.lineWidth = si ? 1.3 : 1.8;
    if (si) g.setLineDash([4, 3]); else g.setLineDash([]);
    g.beginPath();
    let started = false;
    S.frames.forEach((s, i) => {
      const v = s[f];
      if (v == null || !isFinite(v)) return;
      const x = X(i), y = Y(v);
      started ? g.lineTo(x, y) : (g.moveTo(x, y), started = true);
    });
    g.stroke();
  });
  g.setLineDash([]);
  const last = S.frames[S.frames.length - 1];
  const v = last[spec.series[0][0]];
  if (v != null && isFinite(v)) {
    $(spec.el).textContent = v.toFixed(2) + ' ' + spec.unit;
  }
}

let raf = null;
function draw() {
  if (raf) return;
  raf = requestAnimationFrame(() => {
    raf = null;
    drawMap();
    $$('.plot').forEach(drawPlot);
  });
}

/* ── metrics / proposal / history ──────────────────────────────────────── */

const SHOW = [
  ['overtakes_completed', 'Overtakes', (v, m) => v + ' / ' + (m.n_slow_vehicles ?? '?')],
  ['race_time_s', 'Race time', (v) => (v > 0 ? v.toFixed(1) + ' s' : 'DNF')],
  ['termination_reason', 'Ended', (v) => v],
  ['candidate_retained', 'Outcome', (v) => (v >= 0.5 ? 'KEPT' : 'REVERTED')],
  ['collision_count', 'Collisions', (v) => v],
  ['min_body_clearance_m', 'Min body gap', (v) => v.toFixed(2) + ' m'],
  ['min_same_lane_ttc_s', 'Min TTC', (v) => v.toFixed(2) + ' s'],
  ['mean_ego_speed_mps', 'Mean speed', (v) => v.toFixed(2) + ' m/s'],
  ['max_ego_speed_mps', 'Max speed', (v) => v.toFixed(2) + ' m/s'],
  ['rms_speed_err', 'Speed error', (v) => v.toFixed(3)],
  ['rms_jerk_mps3', 'Jerk (RMS)', (v) => v.toFixed(2)],
  ['rms_steer_rate_radps', 'Steer rate', (v) => v.toFixed(3)],
  ['rms_cross_track_err', 'Cross-track', (v) => v.toFixed(3) + ' m'],
  ['ax_tracking_rms_m_s2', 'ax tracking', (v) => v.toFixed(2)],
  ['feasibility_rate', 'Feasibility', (v) => (100 * v).toFixed(2) + '%'],
  ['max_solver_constraint_violation', 'Max violation', (v) => v.toExponential(1)],
  ['avg_solve_time_ms', 'Solve avg', (v) => v.toFixed(0) + ' ms'],
  ['peak_solve_time_ms', 'Solve peak', (v) => v.toFixed(0) + ' ms'],
];

function tone(key, v, m) {
  if (key === 'collision_count') return v > 0 ? 'bad' : 'good';
  if (key === 'candidate_retained') return v >= 0.5 ? 'good' : 'bad';
  if (key === 'overtakes_completed') return v >= (m.n_slow_vehicles || 0) ? 'good' : 'warn';
  if (key === 'min_body_clearance_m') return v < 0.5 ? 'bad' : (v < 1.2 ? 'warn' : '');
  if (key === 'termination_reason') return v === 'finished' ? 'good' : 'warn';
  if (key === 'feasibility_rate') return v < 0.98 ? 'warn' : '';
  return '';
}

function renderMetrics(m) {
  const host = $('#metrics');
  host.className = 'metrics';
  host.innerHTML = '';
  SHOW.forEach(([k, label, fmt]) => {
    if (m[k] === undefined || m[k] === null) return;
    const d = document.createElement('div');
    d.className = 'metric ' + tone(k, m[k], m);
    let text;
    try { text = fmt(m[k], m); } catch (e) { text = String(m[k]); }
    d.innerHTML = '<span class="k"></span><span class="v"></span>';
    d.querySelector('.k').textContent = label;
    d.querySelector('.v').textContent = text;
    host.appendChild(d);
  });
}

function renderProposal(p) {
  const host = $('#proposal');
  const btn = $('#apply-proposal');
  S.proposal = p;
  if (!p) {
    host.className = 'proposal empty';
    host.textContent = 'Nothing proposed yet.';
    btn.classList.add('hidden');
    return;
  }
  host.className = 'proposal';
  host.innerHTML = '';
  const why = document.createElement('div');
  why.className = 'why'; why.textContent = p.reasoning || '';
  const hyp = document.createElement('div');
  hyp.className = 'hyp'; hyp.textContent = p.hypothesis || '';
  host.append(why, hyp);
  let n = 0;
  ['planner_params', 'mpc_params'].forEach((grp) => {
    Object.entries(p[grp] || {}).forEach(([k, v]) => {
      n++;
      const row = document.createElement('div');
      row.className = 'chg';
      const a = document.createElement('span'); a.textContent = k;
      const b = document.createElement('b'); b.textContent = v;
      row.append(a, b);
      host.appendChild(row);
    });
  });
  if (!n) {
    const none = document.createElement('div');
    none.className = 'hint'; none.textContent = 'No parameter changes proposed.';
    host.appendChild(none);
  }
  if (p.confidence != null) {
    const c = document.createElement('div');
    c.className = 'hint';
    c.textContent = 'confidence ' + Number(p.confidence).toFixed(2);
    host.appendChild(c);
  }
  (p.warnings || []).forEach((w) => {
    const d = document.createElement('div');
    d.className = 'hint'; d.textContent = '⚠ ' + w;
    host.appendChild(d);
  });
  btn.classList.toggle('hidden', !n);
  // Un-hiding must never leave the button dead: own its enabled state here
  // rather than relying on whoever called us to recompute it afterwards.
  btn.disabled = (S.phase === 'running') || !n;
}

function renderHistory(h) {
  const host = $('#history');
  if (!h || !h.length) {
    host.className = 'history empty';
    host.textContent = 'No iterations yet.';
    return;
  }
  host.className = 'history';
  host.innerHTML = '';
  h.slice().reverse().forEach((e) => {
    const d = document.createElement('div');
    d.className = 'hrow ' + (e.accepted ? 'kept' : 'rev');
    const m = e.metrics || {};
    const top = document.createElement('div');
    top.className = 'top';
    const l = document.createElement('span');
    l.textContent = (e.kind === 'validation')
      ? 'validation #' + (e.iteration - 999) + ' · ' + (e.accepted ? 'PASS' : 'FAIL')
      : 'iter ' + e.iteration + ' · ' + (e.accepted ? 'KEPT' : 'REVERTED');
    const r = document.createElement('span');
    r.textContent = (m.overtakes_completed ?? '?') + '/' + (m.n_slow_vehicles ?? '?')
      + ' · ' + (m.race_time_s > 0 ? Number(m.race_time_s).toFixed(1) + 's' : 'DNF');
    top.append(l, r);
    d.appendChild(top);
    if (e.feedback) {
      const f = document.createElement('div');
      f.className = 'fb'; f.textContent = '“' + e.feedback + '”';
      d.appendChild(f);
    }
    if (!e.accepted && e.reason) {
      const rs = document.createElement('div');
      rs.className = 'rs'; rs.textContent = e.reason;
      d.appendChild(rs);
    }
    if (e.plot) {
      const a = document.createElement('a');
      a.href = e.plot; a.target = '_blank'; a.textContent = 'open plot';
      a.className = 'rs'; a.style.display = 'block';
      a.onclick = (ev) => ev.stopPropagation();
      d.appendChild(a);
    }
    d.onclick = () => renderMetrics(m);
    host.appendChild(d);
  });
}

/* ── actions ───────────────────────────────────────────────────────────── */

function collectConfig() {
  const out = {};
  $$('#config-fields [data-name]').forEach((el) => {
    const k = el.dataset.kind;
    out[el.dataset.name] =
      k === 'bool' ? el.checked :
      k === 'int' ? parseInt(el.value, 10) :
      k === 'float' ? parseFloat(el.value) : el.value;
  });
  return out;
}

async function post(url, body) {
  const r = await fetch(url, {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body || {}),
  });
  return r.json();
}

$('#save-config').onclick = async () => {
  await post('/api/config', {config: collectConfig()});
  $('#status-msg').textContent = 'Scenario saved — applies on the next run.';
};

$('#save-agent').onclick = async () => {
  const key = $('#api-key').value.trim();
  const r = await post('/api/config', {model: $('#model-select').value, api_key: key});
  if (r.api_key_set) { $('#key-state').textContent = 'set'; $('#api-key').value = ''; }
  $('#status-msg').textContent = 'Agent settings saved.';
};

$('#save-params').onclick = async () => {
  const planner = {}, mpc = {};
  $$('.prow input').forEach((i) => {
    const v = parseFloat(i.value);
    if (!isFinite(v)) return;
    (i.dataset.which === 'planner' ? planner : mpc)[i.dataset.key] = v;
  });
  const r = await post('/api/params', {planner_params: planner, mpc_params: mpc});
  S.params.planner = r.planner_params; S.params.mpc = r.mpc_params;
  renderParams();
  $('#status-msg').textContent = 'Parameters applied (clipped to bounds).';
};

$('#run-baseline').onclick = async () => {
  await post('/api/config', {config: collectConfig()});
  S.frames = []; S.route = null; S.proposal = null;
  renderProposal(null); setStep(2); draw();
  const r = await post('/api/run', {iteration: 0});
  if (!r.ok) $('#status-msg').textContent = r.error || 'could not start';
};

$('#run-validate').onclick = async () => {
  await post('/api/config', {config: collectConfig()});
  S.frames = []; S.route = null; draw();
  const repeats = Math.max(1, Math.min(20, parseInt($('#validate-repeats').value, 10) || 1));
  const r = await post('/api/run', {validate: true, repeats});
  if (!r.ok) $('#status-msg').textContent = r.error || 'could not start';
};

$('#ask-agent').onclick = async () => {
  const fb = $('#feedback').value.trim();
  if (!fb) { $('#status-msg').textContent = 'Type some feedback first.'; return; }
  const r = await post('/api/feedback', {feedback: fb});
  if (!r.ok) $('#status-msg').textContent = r.error || 'could not start';
};

$('#apply-proposal').onclick = async () => {
  if (!S.proposal) return;
  S.frames = []; S.route = null; draw();
  const r = await post('/api/apply_and_run', {
    proposal: S.proposal, feedback: $('#feedback').value.trim(),
  });
  if (!r.ok) $('#status-msg').textContent = r.error || 'could not start';
};

$$('.tab').forEach((t) => {
  t.onclick = () => {
    $$('.tab').forEach((x) => x.classList.remove('active'));
    t.classList.add('active');
    $('#params-planner').classList.toggle('hidden', t.dataset.tab !== 'planner');
    $('#params-mpc').classList.toggle('hidden', t.dataset.tab !== 'mpc');
  };
});

/* ── projects ──────────────────────────────────────────────────────────── */

function renderProject(p, list, baseline) {
  S.project = p || null;
  $('#project-name').value = (p && p.name) || '';
  const sel = $('#project-select');
  sel.innerHTML = '';
  const none = document.createElement('option');
  none.value = ''; none.textContent = '— switch to an existing branch —';
  sel.appendChild(none);
  (list || []).forEach((x) => {
    const o = document.createElement('option');
    o.value = x.slug;
    o.textContent = x.name + ' (' + x.runs + ' run' + (x.runs === 1 ? '' : 's') + (x.model ? ', ' + x.model : '') + ')';
    if (p && x.slug === p.slug) o.selected = true;
    sel.appendChild(o);
  });
  $('#project-status').textContent = (p && p.slug)
    ? 'active branch: ' + p.name
    : 'no git branch';
  $('#baseline-status').textContent = baseline
    ? 'retained metrics ' + baseline.created
    : 'no baseline recorded yet (run it on main)';
}

async function openProject(name) {
  if (!name) return;
  const r = await post('/api/project', {name});
  if (!r.ok) { $('#status-msg').textContent = r.error || 'could not open project'; return; }
  const b = await fetch('/api/bootstrap').then((x) => x.json());
  S.params.planner = b.planner_params; S.params.mpc = b.mpc_params; renderParams();
  renderConfig(b.config_fields, b.towns); renderModels(b.models, b.model);
  renderProject(b.project, b.projects, b.baseline);
  S.frames = []; S.route = null; S.proposal = null; S.hasEpisode = false;
  renderProposal(null); draw();
  applyState(b.state || {});
  updateScriptPos();
}

$('#project-open').onclick = () => openProject($('#project-name').value.trim());
$('#project-select').onchange = (e) => { if (e.target.value) openProject(e.target.value); };

$('#project-export').onclick = async () => {
  const r = await post('/api/export', {});
  $('#status-msg').textContent = r.ok ? 'Summary written: ' + r.md : (r.error || 'export failed');
};

$('#baseline-freeze').onclick = async () => {
  if (!confirm('Overwrite the frozen baseline with the CURRENT parameters?\nEvery NEW project will start from them.')) return;
  const r = await post('/api/baseline/freeze', {});
  if (r.ok) $('#baseline-status').textContent = 'baseline frozen ' + r.baseline.created;
};

/* ── fixed feedback scripts (reproducible personas) ────────────────────── */

function scriptKey() {
  return 'co_script_' + ((S.project && S.project.slug) || 'x') + '_' + $('#script-select').value;
}
function scriptIdx() {
  try { return parseInt(localStorage.getItem(scriptKey()) || '0', 10) || 0; } catch (e) { return 0; }
}
function setScriptIdx(i) {
  try { localStorage.setItem(scriptKey(), String(i)); } catch (e) { /* ignore */ }
  updateScriptPos();
}
function renderScriptSelect() {
  const sel = $('#script-select');
  sel.innerHTML = '';
  const none = document.createElement('option');
  none.value = ''; none.textContent = '— free-text feedback —';
  sel.appendChild(none);
  Object.entries(S.scripts).forEach(([k, v]) => {
    const o = document.createElement('option');
    o.value = k; o.textContent = (v && v.label) || k;
    sel.appendChild(o);
  });
  updateScriptPos();
}
function updateScriptPos() {
  const s = S.scripts[$('#script-select').value];
  $('#script-pos').textContent = s ? 'line ' + Math.min(scriptIdx() + 1, s.lines.length) + ' / ' + s.lines.length : '';
  $('#script-next').disabled = !s;
  $('#script-reset').disabled = !s;
}
$('#script-select').onchange = updateScriptPos;
$('#script-next').onclick = () => {
  const s = S.scripts[$('#script-select').value];
  if (!s) return;
  const i = scriptIdx();
  if (i >= s.lines.length) { $('#status-msg').textContent = 'Script finished — every line has been given.'; return; }
  $('#feedback').value = s.lines[i];
  setScriptIdx(i + 1);
};
$('#script-reset').onclick = () => setScriptIdx(0);

boot();
