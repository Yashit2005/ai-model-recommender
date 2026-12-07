/* COMPASS client-side inference engine.
 *
 * Everything here runs with zero backend: a TF-IDF + logistic-regression
 * task-type classifier (exact coefficients distilled from the trained
 * scikit-learn model), a heuristic complexity/token estimator, Beta/Gamma
 * sampling for contextual Thompson Sampling over interpolated meta-learner
 * priors (with live in-session feedback updates), and a multi-objective
 * (log-cost / latency / confidence) optimizer with a Pareto check --
 * ported 1:1 from the Python implementation in src/.
 */

let BUNDLE = null;
let SESSION_ARMS = new Map(); // `${taskType}|${modelId}` -> online residual state
let LAST_RUN = null;

const EXAMPLES = [
  "Write a Python function that merges two sorted linked lists and prove its asymptotic time complexity.",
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

  const entries = [];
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
const MULTI_STEP_RE = /\b(step|steps|first|then|next|finally|prove|derive|multi-step|refactor|optimi[sz]e|architecture|pipeline|edge case|edge cases|trade-?off|debug|benchmark|migrate|compare|analy[sz]e|evaluate|synthesi[sz]e|verify|proof|constraint|constraints|explain|implement|design|algorithm|schema|contract|whitepaper|multi-turn)\b/gi;
const JARGON_RE = /\b(asymptotic|regularization|homomorphic|eigenvalue|eigenvalues|thermodynamic|compliance|jurisdiction|amortized|concurrency|concurrent|idempotent|calibration|distributed|consensus|invariant|invariants|cryptographic|differential|integral|stochastic|bayesian|latency|throughput|deadlock|race condition|kubernetes|theorem|backpressure|quantization|complexity|probability|recursion|dynamic programming|linked list|linked lists|time complexity|matrix|calculus)\b/gi;

function estimateTokens(text) {
  return Math.max(1, Math.round(text.length / 4));
}

function estimateComplexity(text) {
  const nWords = Math.max(1, text.trim().split(/\s+/).length);
  const lengthScore = Math.min(1, nWords / 80);
  const multiStepHits = (text.match(MULTI_STEP_RE) || []).length;
  const jargonHits = (text.match(JARGON_RE) || []).length;
  const structureScore = Math.min(1, multiStepHits * 0.25 + jargonHits * 0.35);
  const score = Math.max(0.35 * lengthScore + 0.65 * structureScore, 0.70 * structureScore);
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

function betaFromMoments(mean, std, minCount = 4.0, maxCount = 400.0) {
  const m = Math.min(Math.max(mean, 0.02), 0.98);
  let v = Math.max(std * std, 1e-4);
  if (m * (1 - m) > 1e-4) {
    v = Math.min(v, m * (1 - m) - 1e-4);
  } else {
    v = 1e-4;
  }
  let total = m * (1 - m) / v - 1;
  total = Math.min(Math.max(total, minCount), maxCount);
  return [Math.max(m * total, 0.5), Math.max((1 - m) * total, 0.5)];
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
// Meta-learner prior lookup (linear interpolation over complexity_grid)
// ---------------------------------------------------------------------------
function getPriors(taskType, complexity) {
  const grid = [...BUNDLE.complexity_grid].sort((a, b) => a - b);
  const c = Math.min(Math.max(complexity, grid[0]), grid[grid.length - 1]);
  let lo = grid[0], hi = grid[grid.length - 1];
  for (let i = 0; i < grid.length - 1; i++) {
    if (c >= grid[i] && c <= grid[i + 1]) {
      lo = grid[i];
      hi = grid[i + 1];
      break;
    }
  }
  const t = hi > lo ? (c - lo) / (hi - lo) : 0;
  const loRows = BUNDLE.meta_predictions.filter((r) => r.task_type === taskType && r.complexity === lo);
  const hiMap = Object.fromEntries(
    BUNDLE.meta_predictions
      .filter((r) => r.task_type === taskType && r.complexity === hi)
      .map((r) => [r.model_id, r])
  );

  return loRows.map((a) => {
    const b = hiMap[a.model_id] || a;
    return {
      model_id: a.model_id,
      task_type: taskType,
      pred_quality: a.pred_quality * (1 - t) + b.pred_quality * t,
      pred_confidence: a.pred_confidence * (1 - t) + b.pred_confidence * t,
      prior_uncertainty: (a.prior_uncertainty || 0.035) * (1 - t) + (b.prior_uncertainty || 0.035) * t,
    };
  });
}

// ---------------------------------------------------------------------------
// Expected cost & latency + contextual Thompson Sampling (ported from src/)
// ---------------------------------------------------------------------------
const PRIOR_STRENGTH = 3.0;
const DISCOUNT = 0.94;
const ANOMALY_DISCOUNT = 0.55;
const BLEND_TOWARD_CATALOG = 0.6;

function getArmState(taskType, modelId) {
  const key = `${taskType}|${modelId}`;
  if (!SESSION_ARMS.has(key)) {
    SESSION_ARMS.set(key, {
      nPulls: 0,
      nEff: 0,
      sumResidQ: 0,
      sumResidC: 0,
      surpriseBoost: 0,
      lastPredQ: 0.7,
      lastPredC: 0.7,
      lastPriorStd: 0.04,
    });
  }
  return SESSION_ARMS.get(key);
}

function recordFeedback(taskType, modelId, observedQuality, observedConfidence) {
  const arm = getArmState(taskType, modelId);
  const residQ = observedQuality - arm.lastPredQ;
  const residC = observedConfidence - arm.lastPredC;
  const prevShiftQ = arm.sumResidQ / (PRIOR_STRENGTH + arm.nEff);
  const surprise = Math.abs(residQ - prevShiftQ);
  const anomalyThresh = Math.max(0.12, 3.0 * arm.lastPriorStd);

  let discount = DISCOUNT;
  if (surprise > anomalyThresh) {
    discount = ANOMALY_DISCOUNT;
    arm.surpriseBoost = Math.min(0.08, 0.5 * surprise);
  } else {
    arm.surpriseBoost *= 0.7;
  }
  arm.nEff = discount * arm.nEff + 1.0;
  arm.sumResidQ = discount * arm.sumResidQ + residQ;
  arm.sumResidC = discount * arm.sumResidC + residC;
  arm.nPulls += 1;
}

function expectedCostAndLatency(cat, estTokens, complexity, taskType) {
  const mults = BUNDLE.output_multipliers || { task: {}, tier: {} };
  const taskMult = (mults.task && mults.task[taskType]) || 1.0;
  const tierMult = (mults.tier && mults.tier[cat.tier]) || 1.0;
  const outTokens = Math.min(4000, Math.max(15, estTokens * taskMult * (0.6 + 0.8 * complexity) * tierMult));
  const cost = (estTokens / 1000) * cat.cost_per_1k_input + (outTokens / 1000) * cat.cost_per_1k_output;
  const latency = (cat.base_latency_ms + cat.latency_per_1k_tokens_ms * (outTokens / 1000)) * (1 + 0.25 * complexity);
  return { cost, latency };
}

function sampleCandidates(taskType, complexity, estTokens, explore = false) {
  const priors = getPriors(taskType, complexity);
  const catalogById = Object.fromEntries(BUNDLE.catalog.map((m) => [m.id, m]));

  return priors.map((p) => {
    const cat = catalogById[p.model_id];
    const arm = getArmState(taskType, p.model_id);
    const baseStd = Math.max(p.prior_uncertainty, 0.02);
    const denom = PRIOR_STRENGTH + arm.nEff;
    const meanQ = Math.min(Math.max(p.pred_quality + arm.sumResidQ / denom, 0.01), 0.99);
    const meanC = Math.min(Math.max(p.pred_confidence + arm.sumResidC / denom, 0.01), 0.99);
    const effStd = Math.max(0.012, baseStd * Math.sqrt(PRIOR_STRENGTH / denom) + arm.surpriseBoost);

    arm.lastPredQ = p.pred_quality;
    arm.lastPredC = p.pred_confidence;
    arm.lastPriorStd = baseStd;

    const [alphaQ, betaQ] = betaFromMoments(meanQ, effStd);
    const [alphaC, betaC] = betaFromMoments(meanC, effStd);
    const { cost: detCost, latency: detLatency } = expectedCostAndLatency(cat, estTokens, complexity, taskType);

    let quality, confidence, finalCost, finalLatency;
    if (explore) {
      quality = betaSample(alphaQ, betaQ);
      confidence = betaSample(alphaC, betaC);
      const sampledCost = detCost * Math.exp(randNormal() * Math.sqrt(0.02));
      const sampledLatency = detLatency * Math.exp(randNormal() * Math.sqrt(0.015));
      const confInSample = Math.min(0.85, arm.nPulls / (arm.nPulls + 10));
      const wCat = BLEND_TOWARD_CATALOG * (1 - confInSample);
      finalCost = wCat * detCost + (1 - wCat) * sampledCost;
      finalLatency = wCat * detLatency + (1 - wCat) * sampledLatency;
    } else {
      quality = meanQ;
      confidence = meanC;
      finalCost = detCost;
      finalLatency = detLatency;
    }

    return {
      model_id: p.model_id,
      provider: cat.provider,
      tier: cat.tier,
      context_window: cat.context_window,
      n_pulls: arm.nPulls,
      quality,
      confidence,
      cost_usd: finalCost,
      latency_ms: finalLatency,
      alpha_quality: alphaQ,
      beta_quality: betaQ,
    };
  });
}

// ---------------------------------------------------------------------------
// Multi-objective optimizer (log-cost weighted scalarization + Pareto frontier)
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

  const sqrtCosts = rows.map((r) => Math.sqrt(Math.max(r.cost_usd, 0)));
  const costScore = minMaxNorm(sqrtCosts, false);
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
const fmtUsd = (x) => `$${x.toFixed(x < 0.01 ? 5 : 4)}`;
const fmtMs = (x) => `${Math.round(x)} ms`;
const fmtCtx = (n) => (n >= 1000000 ? `${(n / 1000000).toFixed(n % 1000000 === 0 ? 0 : 1)}M` : `${Math.round(n / 1000)}K`);

function shortLabel(modelId) {
  return modelId
    .replace("claude-", "cl-")
    .replace("gemini-", "gem-")
    .replace("deepseek-", "ds-")
    .replace("mistral-", "mis-")
    .replace("command-", "cmd-")
    .replace("llama-4-", "llama4-")
    .replace("-flash-lite", "-fl");
}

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
    el.addEventListener("input", () => {
      $(labelId).textContent = `${el.value}%`;
      if (LAST_RUN) runRecommendation(false);
    });
  });
  $("contextSelect").addEventListener("change", () => {
    const v = $("contextSelect").value;
    $("ctxVal").textContent = v ? fmtCtx(+v) : "Auto";
    if (LAST_RUN) runRecommendation(false);
  });
}

function renderDetected(taskType, ttConf, complexity, effectiveTokens) {
  const row = $("detectedRow");
  row.style.display = "flex";
  row.innerHTML = `
    <span class="badge">task type: <b>${taskType}</b></span>
    <span class="badge">classifier confidence: <b>${fmtPct(ttConf)}</b></span>
    <span class="badge">complexity: <b>${complexity.toFixed(2)}</b></span>
    <span class="badge">≈ tokens: <b>${effectiveTokens.toLocaleString()}</b></span>
  `;
}

function renderResult(ranked, weights, ttConf, extraWarnings, taskType) {
  const top = ranked[0];
  const runnerUp = ranked[1];
  const warnings = [...extraWarnings];
  if (ttConf < 0.45) warnings.push("Task-type classification confidence is low; consider rephrasing with more specific detail.");
  if (top.confidence < 0.50) warnings.push("Even the top-ranked model has modest predicted confidence; treat the output as a draft.");

  const ctxOverride = $("contextSelect").value ? +$("contextSelect").value : 0;
  const filterBanner = ctxOverride > 0 && ranked.length < BUNDLE.catalog.length
    ? `<div class="explanation warn" style="margin-top:0;margin-bottom:14px;display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
        <span><b>Context filter active (${fmtCtx(ctxOverride)}+):</b> showing ${ranked.length} of ${BUNDLE.catalog.length} models.</span>
        <button type="button" class="btn-ghost" id="clearCtxBtn">Reset to Auto</button>
      </div>`
    : "";

  $("actionRow").style.display = "flex";
  const body = $("resultBody");
  body.innerHTML = `
    ${filterBanner}
    <div class="top-pick">
      <div>
        <div class="top-pick-name">${top.model_id}<span class="tier-pill">${top.tier}</span></div>
        <div class="top-pick-sub">${top.provider} · ${fmtCtx(top.context_window)} context ${top.pareto_optimal ? "· <span style='color:var(--good)'>Pareto-optimal</span>" : ""} ${top.n_pulls > 0 ? `· ${top.n_pulls} session pull${top.n_pulls > 1 ? "s" : ""}` : ""}</div>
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
    <div class="feedback-bar">
      <span>Simulate live bandit feedback for <b>${top.model_id}</b> (${taskType}):</span>
      <div class="action-row">
        <button type="button" class="btn-ghost good" id="fbGoodBtn">👍 Great (0.97)</button>
        <button type="button" class="btn-ghost bad" id="fbBadBtn">👎 Regressed (0.35)</button>
      </div>
    </div>
  `;

  $("fbGoodBtn").addEventListener("click", () => {
    recordFeedback(taskType, top.model_id, 0.97, 0.97);
    runRecommendation();
  });
  $("fbBadBtn").addEventListener("click", () => {
    recordFeedback(taskType, top.model_id, 0.35, 0.38);
    runRecommendation();
  });
  const clearBtn = $("clearCtxBtn");
  if (clearBtn) {
    clearBtn.addEventListener("click", () => {
      $("contextSelect").value = "";
      $("ctxVal").textContent = "Auto";
      runRecommendation();
    });
  }

  $("tableCard").style.display = "block";
  const tbody = $("rankTableBody");
  tbody.innerHTML = ranked.map((r) => `
    <tr>
      <td>${r.rank}</td>
      <td>
        <div class="model-cell">${r.pareto_optimal ? '<span class="pareto-dot"></span>' : ""}${r.model_id}<span class="tier-pill">${r.tier}</span></div>
        <div class="provider-tag">${r.provider}${r.n_pulls > 0 ? ` · ${r.n_pulls} feedback` : ""}</div>
      </td>
      <td style="min-width:110px;">
        <div class="util-bar-track"><div class="util-bar-fill" style="width:${Math.max(3, r.utility * 100)}%"></div></div>
      </td>
      <td>${r.confidence.toFixed(2)}</td>
      <td>${fmtUsd(r.cost_usd)}</td>
      <td>${fmtMs(r.latency_ms)}</td>
      <td>${fmtCtx(r.context_window)}</td>
    </tr>
  `).join("");

  renderScatter(ranked);
  renderBeta(ranked.slice(0, 3));
  $("vizCard").style.display = "block";
}

function renderScatter(rows) {
  const svg = $("scatterSvg");
  const W = 460, H = 300, PAD = 42;
  const logCosts = rows.map((r) => Math.log10(Math.max(r.cost_usd, 1e-8)));
  const lats = rows.map((r) => r.latency_ms);
  const cLo = Math.min(...logCosts), cHi = Math.max(...logCosts);
  const lLo = Math.min(...lats), lHi = Math.max(...lats);
  const xScale = (c) => PAD + ((Math.log10(Math.max(c, 1e-8)) - cLo) / (cHi - cLo || 1)) * (W - PAD * 2);
  const yScale = (v) => H - PAD - ((v - lLo) / (lHi - lLo || 1)) * (H - PAD * 2);

  let svgContent = `
    <line x1="${PAD}" y1="${H - PAD}" x2="${W - PAD}" y2="${H - PAD}" stroke="var(--border)" stroke-width="1"/>
    <line x1="${PAD}" y1="${PAD}" x2="${PAD}" y2="${H - PAD}" stroke="var(--border)" stroke-width="1"/>
    <text x="${W / 2}" y="${H - 8}" fill="var(--text-2)" font-size="11" text-anchor="middle">log cost per call →</text>
    <text x="14" y="${H / 2}" fill="var(--text-2)" font-size="11" text-anchor="middle" transform="rotate(-90 14 ${H / 2})">latency (ms) →</text>
  `;
  rows.forEach((r) => {
    const x = xScale(r.cost_usd), y = yScale(r.latency_ms);
    const radius = 5 + r.confidence * 11;
    const color = r.rank === 1 ? "var(--accent)" : (r.pareto_optimal ? "var(--good)" : "var(--text-2)");
    const opacity = r.pareto_optimal || r.rank <= 3 ? 0.65 : 0.35;
    svgContent += `<circle cx="${x}" cy="${y}" r="${radius}" fill="${color}" fill-opacity="${opacity}" stroke="${color}" stroke-width="1.5"><title>#${r.rank} ${r.model_id} (${r.provider})\nconfidence ${r.confidence.toFixed(2)}\ncost ${fmtUsd(r.cost_usd)}\nlatency ${fmtMs(r.latency_ms)}</title></circle>`;
    if (r.rank <= 3 || r.pareto_optimal) {
      svgContent += `<text x="${x}" y="${y - radius - 4}" fill="var(--text-1)" font-size="9.5" text-anchor="middle">${shortLabel(r.model_id)}</text>`;
    }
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
  const res = await fetch("data/model_bundle.json?v=3");
  BUNDLE = await res.json();
  const countEl = $("modelCount");
  if (countEl && BUNDLE.catalog) countEl.textContent = BUNDLE.catalog.length;
}

function runRecommendation(explore = false) {
  if (!BUNDLE) return;
  const text = $("taskInput").value.trim();
  if (!text) return;

  const { taskType, confidence: ttConf } = classifyTaskType(text);
  const complexity = estimateComplexity(text);
  const estTokens = estimateTokens(text);
  const ctxOverride = $("contextSelect").value ? +$("contextSelect").value : 0;
  const effectiveTokens = Math.max(estTokens, ctxOverride);

  renderDetected(taskType, ttConf, complexity, effectiveTokens);

  let candidates = sampleCandidates(taskType, complexity, effectiveTokens, explore);
  const extraWarnings = [];
  const fitting = candidates.filter((c) => c.context_window >= effectiveTokens);
  if (fitting.length > 0 && fitting.length < candidates.length) {
    extraWarnings.push(`Filtered out ${candidates.length - fitting.length} model(s) with context window below ${effectiveTokens.toLocaleString()} tokens.`);
    candidates = fitting;
  } else if (fitting.length === 0) {
    extraWarnings.push(`Requested context (${effectiveTokens.toLocaleString()} tokens) exceeds every catalog model's context window.`);
  }

  const wCost = +$("costWeight").value, wLat = +$("latWeight").value, wConf = +$("confWeight").value;
  const ranked = scoreCandidates(candidates, wCost, wLat, wConf);
  const total = wCost + wLat + wConf || 1;
  LAST_RUN = { text, taskType };
  renderResult(ranked, { cost: wCost / total, latency: wLat / total, confidence: wConf / total }, ttConf, extraWarnings, taskType);
}

window.addEventListener("DOMContentLoaded", async () => {
  renderExamples();
  wireSliders();
  $("recommendBtn").addEventListener("click", () => runRecommendation(false));
  $("resampleBtn").addEventListener("click", () => runRecommendation(true));
  $("resetBanditBtn").addEventListener("click", () => {
    SESSION_ARMS.clear();
    runRecommendation(false);
  });
  try {
    await loadBundle();
  } catch (e) {
    $("resultBody").innerHTML = `<div class="placeholder">Failed to load model bundle: ${e}</div>`;
  }
});
