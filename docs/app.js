/* COMPASS client-side inference engine.
 *
 * Everything here runs with zero backend: a TF-IDF + logistic-regression
 * task-type classifier (exact coefficients distilled from the trained
 * scikit-learn model), a heuristic complexity/token estimator, Beta/Gamma
 * sampling for Thompson Sampling over meta-learner-derived priors, and a
 * multi-objective (cost/latency/confidence) optimizer with a Pareto check --
 * all ported 1:1 from the Python implementation in src/.
 */

let BUNDLE = null;

const EXAMPLES = [
  "Write a Python function that merges two sorted linked lists and explain the time complexity.",
  "Summarize this quarterly earnings report about renewable energy in three sentences.",
  "Translate this product description about electric vehicles into Spanish.",
  "Determine the sentiment of this customer review about a cloud infrastructure outage.",
  "Extract all named entities and dates from this healthcare policy document.",
  "Write a short story about space exploration set in a near-future city.",
  "Solve this multi-step probability puzzle about supply chain logistics and show your work.",
  "Continue this customer support chat helping a user plan remote work travel.",
];

// ---------------------------------------------------------------------------
// TF-IDF + Logistic Regression task-type classifier (ported from sklearn)
// ---------------------------------------------------------------------------
const TOKEN_RE = /[A-Za-z0-9_]{2,}/g;

function tokenize(text) {
  const words = (text.toLowerCase().match(TOKEN_RE)) || [];
  const grams = [...words];
  for (let i = 0; i < words.length - 1; i++) {
    grams.push(words[i] + " " + words[i + 1]);
  }
  return grams;
}

function classifyTaskType(text) {
  const { vocab, idf, classes, coef, intercept } = BUNDLE.classifier;
  const grams = tokenize(text);

  const counts = new Map();
  for (const g of grams) {
    if (g in vocab) counts.set(g, (counts.get(g) || 0) + 1);
  }

  // sublinear tf (1 + log(count)) * idf, then L2-normalize
  const entries = []; // [index, weightedValue]
  let sumSq = 0;
  for (const [term, count] of counts) {
    const idx = vocab[term];
    const tf = 1 + Math.log(count);
    const val = tf * idf[idx];
    entries.push([idx, val]);
    sumSq += val * val;
  }
  const norm = Math.sqrt(sumSq) || 1;

  const scores = classes.map((_, ci) => {
    let s = intercept[ci];
    for (const [idx, val] of entries) {
      s += (val / norm) * coef[ci][idx];
    }
    return s;
  });

  const maxScore = Math.max(...scores);
  const exps = scores.map((s) => Math.exp(s - maxScore));
  const sumExp = exps.reduce((a, b) => a + b, 0);
  const probs = exps.map((e) => e / sumExp);

  let bestIdx = 0;
  for (let i = 1; i < probs.length; i++) if (probs[i] > probs[bestIdx]) bestIdx = i;

  return { taskType: classes[bestIdx], confidence: probs[bestIdx] };
}

// ---------------------------------------------------------------------------
// Complexity / token heuristics (ported from src/features.py)
// ---------------------------------------------------------------------------
const MULTI_STEP_RE = /\b(step|steps|first|then|next|finally|prove|derive|multi-step|refactor|optimi[sz]e|architecture|pipeline|edge case|trade-?off)\b/gi;
const JARGON_RE = /\b(asymptotic|regularization|homomorphic|eigenvalue|thermodynamic|compliance|jurisdiction|amortized|concurrency|idempotent|calibration)\b/gi;

function estimateTokens(text) {
  return Math.max(1, Math.round(text.length / 4));
}

function estimateComplexity(text) {
  const nWords = Math.max(1, text.trim().split(/\s+/).length);
  const lengthScore = Math.min(1, nWords / 120);
  const multiStepHits = (text.match(MULTI_STEP_RE) || []).length;
  const jargonHits = (text.match(JARGON_RE) || []).length;
  const structureScore = Math.min(1, multiStepHits * 0.25 + jargonHits * 0.35);
  const score = 0.55 * lengthScore + 0.45 * structureScore;
  return Math.min(1, Math.max(0, score));
}

// ---------------------------------------------------------------------------
// Random sampling primitives: Gamma (Marsaglia-Tsang), Beta, Normal/LogNormal
// ---------------------------------------------------------------------------
function randNormal() {
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function gammaSample(shape) {
  if (shape < 1) {
    const u = Math.random();
    return gammaSample(shape + 1) * Math.pow(u, 1 / shape);
  }
  const d = shape - 1 / 3;
  const c = 1 / Math.sqrt(9 * d);
  while (true) {
    let x, v;
    do {
      x = randNormal();
      v = 1 + c * x;
    } while (v <= 0);
    v = v * v * v;
    const u = Math.random();
    if (u < 1 - 0.0331 * x * x * x * x) return d * v;
    if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
  }
}

function betaSample(alpha, beta) {
  const x = gammaSample(alpha);
  const y = gammaSample(beta);
  return x / (x + y);
}

// Beta pdf via Lanczos log-gamma approximation (for the posterior density plot)
const LANCZOS_G = 7;
const LANCZOS_COEF = [
  0.99999999999980993, 676.5203681218851, -1259.1392167224028,
  771.32342877765313, -176.61502916214059, 12.507343278686905,
  -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
];
function logGamma(x) {
  if (x < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * x)) - logGamma(1 - x);
  x -= 1;
  let a = LANCZOS_COEF[0];
  const t = x + LANCZOS_G + 0.5;
  for (let i = 1; i < LANCZOS_G + 2; i++) a += LANCZOS_COEF[i] / (x + i);
  return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
}
function betaPdf(x, a, b) {
  if (x <= 0 || x >= 1) return 0;
  const logB = logGamma(a) + logGamma(b) - logGamma(a + b);
  return Math.exp((a - 1) * Math.log(x) + (b - 1) * Math.log(1 - x) - logB);
}

// ---------------------------------------------------------------------------
// Meta-learner prior lookup (precomputed grid, nearest-complexity match)
// ---------------------------------------------------------------------------
function nearestGridComplexity(c) {
  const grid = BUNDLE.complexity_grid;
  return grid.reduce((best, g) => (Math.abs(g - c) < Math.abs(best - c) ? g : best), grid[0]);
}

function getPriors(taskType, complexity) {
  const grid = nearestGridComplexity(complexity);
  return BUNDLE.meta_predictions.filter(
    (r) => r.task_type === taskType && r.complexity === grid
  );
}

// ---------------------------------------------------------------------------
// Bandit round: sample quality/confidence (Beta) + cost/latency (log-normal
// around the deterministic catalog estimate) for every candidate model.
// ---------------------------------------------------------------------------
function sampleCandidates(taskType, complexity, estTokens) {
  const priors = getPriors(taskType, complexity);
  const catalogById = Object.fromEntries(BUNDLE.catalog.map((m) => [m.id, m]));

  return priors.map((p) => {
    const cat = catalogById[p.model_id];
    const outputTokens = estTokens * 0.9;
    const detCost = (estTokens / 1000) * cat.cost_per_1k_input + (outputTokens / 1000) * cat.cost_per_1k_output;
    const detLatency = cat.base_latency_ms + cat.latency_per_1k_tokens_ms * (outputTokens / 1000);

    const quality = betaSample(p.alpha_quality, p.beta_quality);
    const confidence = betaSample(p.alpha_confidence, p.beta_confidence);
    const cost = Math.exp(Math.log(Math.max(detCost, 1e-6)) + randNormal() * Math.sqrt(0.20));
    const latency = Math.exp(Math.log(Math.max(detLatency, 1)) + randNormal() * Math.sqrt(0.08));

    return {
      model_id: p.model_id,
      provider: cat.provider,
      tier: cat.tier,
      quality, confidence,
      cost_usd: cost,
      latency_ms: latency,
      alpha_quality: p.alpha_quality,
      beta_quality: p.beta_quality,
    };
  });
}

// ---------------------------------------------------------------------------
// Multi-objective optimizer (weighted scalarization + Pareto frontier)
// ---------------------------------------------------------------------------
function minMaxNorm(values, higherIsBetter) {
  const lo = Math.min(...values), hi = Math.max(...values);
  return values.map((v) => {
    const n = hi - lo < 1e-9 ? 0.5 : (v - lo) / (hi - lo);
    return higherIsBetter ? n : 1 - n;
  });
}

function isParetoOptimal(rows) {
  return rows.map((r, i) => {
    for (let j = 0; j < rows.length; j++) {
      if (i === j) continue;
      const o = rows[j];
      const betterOrEqual = o.confidence >= r.confidence && o.cost_usd <= r.cost_usd && o.latency_ms <= r.latency_ms;
      const strictlyBetter = o.confidence > r.confidence || o.cost_usd < r.cost_usd || o.latency_ms < r.latency_ms;
      if (betterOrEqual && strictlyBetter) return false;
    }
    return true;
  });
}

function scoreCandidates(rows, wCost, wLat, wConf) {
  const total = wCost + wLat + wConf || 1;
  const [nc, nl, nf] = [wCost / total, wLat / total, wConf / total];

  const costScore = minMaxNorm(rows.map((r) => r.cost_usd), false);
  const latScore = minMaxNorm(rows.map((r) => r.latency_ms), false);
  const confScore = minMaxNorm(rows.map((r) => r.confidence), true);
  const pareto = isParetoOptimal(rows);

  const scored = rows.map((r, i) => ({
    ...r,
    utility: nc * costScore[i] + nl * latScore[i] + nf * confScore[i],
    pareto_optimal: pareto[i],
  }));
  scored.sort((a, b) => b.utility - a.utility);
  scored.forEach((r, i) => (r.rank = i + 1));
  return scored;
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------
const $ = (id) => document.getElementById(id);
const fmtPct = (x) => `${Math.round(x * 100)}%`;
const fmtUsd = (x) => `$${x.toFixed(5)}`;
const fmtMs = (x) => `${Math.round(x)} ms`;

function renderExamples() {
  const row = $("exampleRow");
  row.innerHTML = "";
  EXAMPLES.forEach((ex) => {
    const chip = document.createElement("span");
    chip.className = "example-chip";
    chip.textContent = ex.length > 46 ? ex.slice(0, 44) + "…" : ex;
    chip.title = ex;
    chip.onclick = () => { $("taskInput").value = ex; };
    row.appendChild(chip);
  });
}

function wireSliders() {
  const pairs = [["costWeight", "costVal"], ["latWeight", "latVal"], ["confWeight", "confVal"]];
  pairs.forEach(([sliderId, labelId]) => {
    const el = $(sliderId);
    el.addEventListener("input", () => { $(labelId).textContent = `${el.value}%`; });
  });
}

function renderDetected(taskType, ttConf, complexity, estTokens) {
  const row = $("detectedRow");
  row.style.display = "flex";
  row.innerHTML = `
    <span class="badge">task type: <b>${taskType}</b></span>
    <span class="badge">classifier confidence: <b>${fmtPct(ttConf)}</b></span>
    <span class="badge">complexity: <b>${complexity.toFixed(2)}</b></span>
    <span class="badge">≈ tokens: <b>${estTokens}</b></span>
  `;
}

function renderResult(ranked, weights, ttConf) {
  const top = ranked[0];
  const runnerUp = ranked[1];
  const warnings = [];
  if (ttConf < 0.45) warnings.push("Task-type classification confidence is low; consider rephrasing with more specific detail.");
  if (top.confidence < 0.50) warnings.push("Even the top-ranked model has modest predicted confidence; treat the output as a draft.");

  const body = $("resultBody");
  body.innerHTML = `
    <div class="top-pick">
      <div>
        <div class="top-pick-name">${top.model_id}</div>
        <div class="top-pick-sub">${top.provider} · ${top.tier} tier ${top.pareto_optimal ? "· <span style='color:var(--good)'>Pareto-optimal</span>" : ""}</div>
      </div>
    </div>
    <div class="stat-grid">
      <div class="stat"><div class="k">Utility</div><div class="v">${top.utility.toFixed(3)}</div></div>
      <div class="stat"><div class="k">Confidence</div><div class="v">${top.confidence.toFixed(2)}</div></div>
      <div class="stat"><div class="k">Cost / call</div><div class="v">${fmtUsd(top.cost_usd)}</div></div>
      <div class="stat"><div class="k">Latency</div><div class="v">${fmtMs(top.latency_ms)}</div></div>
    </div>
    <div class="explanation ${warnings.length ? "warn" : ""}">
      Weights used → cost: ${fmtPct(weights.cost)}, latency: ${fmtPct(weights.latency)}, confidence: ${fmtPct(weights.confidence)}.
      ${runnerUp ? `Runner-up <b>${runnerUp.model_id}</b>: ${(top.confidence - runnerUp.confidence >= 0 ? "+" : "")}${(top.confidence - runnerUp.confidence).toFixed(2)} confidence, ${(top.cost_usd - runnerUp.cost_usd >= 0 ? "+" : "")}${fmtUsd(top.cost_usd - runnerUp.cost_usd)} cost vs. the recommendation.` : ""}
      ${warnings.length ? "<br><br><b>Note:</b> " + warnings.join(" ") : ""}
    </div>
  `;

  $("tableCard").style.display = "block";
  const tbody = $("rankTableBody");
  tbody.innerHTML = ranked.map((r) => `
    <tr>
      <td>${r.rank}</td>
      <td>
        <div class="model-cell">${r.pareto_optimal ? '<span class="pareto-dot"></span>' : ""}${r.model_id}</div>
        <div class="provider-tag">${r.provider}</div>
      </td>
      <td style="min-width:110px;">
        <div class="util-bar-track"><div class="util-bar-fill" style="width:${Math.max(3, r.utility * 100)}%"></div></div>
      </td>
      <td>${r.confidence.toFixed(2)}</td>
      <td>${fmtUsd(r.cost_usd)}</td>
      <td>${fmtMs(r.latency_ms)}</td>
    </tr>
  `).join("");

  renderScatter(ranked);
  renderBeta(ranked.slice(0, 3));
  $("vizCard").style.display = "block";
}

function renderScatter(rows) {
  const svg = $("scatterSvg");
  const W = 460, H = 300, PAD = 40;
  const costs = rows.map((r) => r.cost_usd);
  const lats = rows.map((r) => r.latency_ms);
  const cLo = Math.min(...costs), cHi = Math.max(...costs);
  const lLo = Math.min(...lats), lHi = Math.max(...lats);
  const xScale = (v) => PAD + ((v - cLo) / (cHi - cLo || 1)) * (W - PAD * 2);
  const yScale = (v) => H - PAD - ((v - lLo) / (lHi - lLo || 1)) * (H - PAD * 2);

  let svgContent = `
    <line x1="${PAD}" y1="${H - PAD}" x2="${W - PAD}" y2="${H - PAD}" stroke="var(--border)" stroke-width="1"/>
    <line x1="${PAD}" y1="${PAD}" x2="${PAD}" y2="${H - PAD}" stroke="var(--border)" stroke-width="1"/>
    <text x="${W / 2}" y="${H - 8}" fill="var(--text-2)" font-size="11" text-anchor="middle">cost per call →</text>
    <text x="14" y="${H / 2}" fill="var(--text-2)" font-size="11" text-anchor="middle" transform="rotate(-90 14 ${H / 2})">latency (ms) →</text>
  `;
  rows.forEach((r) => {
    const x = xScale(r.cost_usd), y = yScale(r.latency_ms);
    const radius = 6 + r.confidence * 14;
    const color = r.pareto_optimal ? "var(--good)" : "var(--text-2)";
    svgContent += `<circle cx="${x}" cy="${y}" r="${radius}" fill="${color}" fill-opacity="0.55" stroke="${color}" stroke-width="1.5"><title>${r.model_id}\nconfidence ${r.confidence.toFixed(2)}\ncost ${fmtUsd(r.cost_usd)}\nlatency ${fmtMs(r.latency_ms)}</title></circle>`;
    svgContent += `<text x="${x}" y="${y - radius - 5}" fill="var(--text-1)" font-size="10" text-anchor="middle">${r.model_id.split("-")[0]}</text>`;
  });
  svg.innerHTML = svgContent;
}

function renderBeta(topRows) {
  const svg = $("betaSvg");
  const W = 380, H = 300, PAD = 36;
  const colors = ["var(--accent)", "var(--accent-2)", "var(--good)"];
  const N = 80;
  let maxPdf = 0;
  const curves = topRows.map((r) => {
    const pts = [];
    for (let i = 0; i <= N; i++) {
      const x = i / N;
      const y = betaPdf(x, r.alpha_quality, r.beta_quality);
      maxPdf = Math.max(maxPdf, y);
      pts.push([x, y]);
    }
    return pts;
  });

  const xScale = (v) => PAD + v * (W - PAD * 2);
  const yScale = (v) => H - PAD - (v / (maxPdf || 1)) * (H - PAD * 2);

  let svgContent = `
    <line x1="${PAD}" y1="${H - PAD}" x2="${W - PAD}" y2="${H - PAD}" stroke="var(--border)" stroke-width="1"/>
    <line x1="${PAD}" y1="${PAD}" x2="${PAD}" y2="${H - PAD}" stroke="var(--border)" stroke-width="1"/>
    <text x="${W / 2}" y="${H - 8}" fill="var(--text-2)" font-size="11" text-anchor="middle">predicted quality (posterior belief) →</text>
  `;
  curves.forEach((pts, i) => {
    const d = pts.map(([x, y], idx) => `${idx === 0 ? "M" : "L"} ${xScale(x)} ${yScale(y)}`).join(" ");
    svgContent += `<path d="${d}" fill="none" stroke="${colors[i % colors.length]}" stroke-width="2"/>`;
  });
  svg.innerHTML = svgContent;

  $("betaLegend").innerHTML = topRows.map((r, i) => `<span><i style="background:${colors[i % colors.length]}"></i>${r.model_id}</span>`).join("");
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
async function loadBundle() {
  const res = await fetch("data/model_bundle.json");
  BUNDLE = await res.json();
}

function runRecommendation() {
  const text = $("taskInput").value.trim();
  if (!text) return;

  const { taskType, confidence: ttConf } = classifyTaskType(text);
  const complexity = estimateComplexity(text);
  const estTokens = estimateTokens(text);
  renderDetected(taskType, ttConf, complexity, estTokens);

  const candidates = sampleCandidates(taskType, complexity, estTokens);
  const wCost = +$("costWeight").value, wLat = +$("latWeight").value, wConf = +$("confWeight").value;
  const ranked = scoreCandidates(candidates, wCost, wLat, wConf);
  const total = wCost + wLat + wConf || 1;
  renderResult(ranked, { cost: wCost / total, latency: wLat / total, confidence: wConf / total }, ttConf);
}

window.addEventListener("DOMContentLoaded", async () => {
  renderExamples();
  wireSliders();
  $("recommendBtn").addEventListener("click", runRecommendation);
  try {
    await loadBundle();
  } catch (e) {
    $("resultBody").innerHTML = `<div class="placeholder">Failed to load model bundle: ${e}</div>`;
  }
});
