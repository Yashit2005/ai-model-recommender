# COMPASS — AI Model Recommender using Meta-Learning

**Cost-Optimized Model Pathing via Adaptive Sampling & Selection**

A multi-agent, meta-learned, Bayesian-bandit LLM router. Given a free-text task description and
user-adjustable cost / latency / confidence weights (plus optional context-window constraints),
COMPASS recommends which of **24 LLMs across 10 providers** (catalog updated through December 2026)
to call — learning from historical `(task, model)` outcomes and continuing to adapt online as real
feedback comes in, instead of hard-coding "use the biggest flagship for everything."

**[Live demo →](https://Yashit2005.github.io/ai-model-recommender/)** (100% client-side — a
distilled version of the trained model runs entirely in the browser, no backend, no API keys.)

![Cumulative regret vs. oracle](reports/regret_curve.png)

---

## Why this exists

Routing every request to the biggest reasoning flagship (`gpt-6.2-astra`, `claude-fable-5-2`,
`gemini-4-carbon`) is the default and it's wasteful: a sentiment classification query doesn't need
the same model as a multi-step proof. The interesting problem isn't "call an LLM" — every framework
does that — it's **picking the right one under competing objectives (cost, latency, confidence,
context window) without having tried every model on every task**. That's the classic
*algorithm-selection* framing of meta-learning (Rice, 1976 / AutoFolio-style): learn a function from
task meta-features to *which learner to use*, not the task itself.

## Supported model catalog (24 models, 10 providers, up to Dec 2026)

- **OpenAI:** `gpt-6.2-astra` (reasoning), `gpt-6.2-sol` (flagship), `gpt-6-luna` (efficient)
- **Anthropic:** `claude-fable-5-2` (reasoning), `claude-opus-5-5` (flagship), `claude-sonnet-5-5` (flagship), `claude-haiku-5-5` (efficient)
- **Google:** `gemini-4-carbon` (reasoning), `gemini-4-neon` (flagship), `gemini-4-hydrogen` (efficient), `gemini-3.5-flash-lite` (efficient)
- **DeepSeek:** `deepseek-v4-pro` (reasoning), `deepseek-v4.1-flash` (open-weight)
- **xAI:** `grok-4.7` (flagship), `grok-4.3` (efficient)
- **Meta (hosted):** `llama-4-maverick` (open-weight, 1M ctx), `llama-4-scout` (open-weight, 10M ctx)
- **Mistral AI:** `mistral-large-4` (flagship), `mistral-small-4` (efficient)
- **Alibaba (Qwen):** `qwen4-max` (flagship), `qwen3.8-flash` (open-weight)
- **Cohere:** `command-a` (flagship), `command-a-plus` (efficient)
- **Z.ai:** `glm-5.4` (open-weight)

## Architecture

A LangGraph `StateGraph` with six agents and one conditional branch:

```mermaid
flowchart LR
    A[Intake Agent<br/>TF-IDF task-type classifier<br/>+ complexity heuristic] --> B[Meta-Learner Agent<br/>HistGradientBoosting quality/<br/>confidence predictor]
    B --> C[Bandit Agent<br/>Contextual Thompson Sampling,<br/>warm-started priors]
    C --> D[Cost/Latency Agent<br/>blends catalog curve<br/>with sampled ratio]
    D --> E[Optimizer Agent<br/>log-cost scalarization,<br/>context filter + Pareto]
    E -->|confident| F[Explainer Agent]
    E -->|low confidence| G[Clarify Agent]
    F --> H([Recommendation])
    G --> H
```

| Agent | Responsibility |
|---|---|
| **Intake** | Classifies free text into 1 of 10 task types (CV-tuned TF-IDF + Logistic Regression) and estimates complexity/token count from surface heuristics. |
| **Meta-Learner** | A `HistGradientBoostingRegressor` trained with `GroupShuffleSplit` on `task_id` (preventing task leakage) over `(task_type, model_id, tier, provider, complexity, log_prompt_tokens) → (quality, confidence)`. |
| **Bandit** | Contextual Thompson Sampling per `(task_type, model)` arm: re-centers on the current request's meta-learner prediction plus a discounted online residual shift (with change-point decay on large surprises) and multiplicative log-normal cost/latency ratios. |
| **Cost/Latency** | Reconciles the bandit's stochastic sample against the deterministic catalog pricing/latency curve (`src/catalog.py`) accounting for task verbosity and reasoning-tier thinking tokens. |
| **Optimizer** | Optionally filters models by `context_tokens`, normalizes square-root cost / latency / confidence into a weighted utility score, and computes the Pareto frontier. |
| **Explainer / Clarify** | Conditional branch: if task-type classification, top-pick confidence, or context compatibility triggers a warning, routes to a clarification message alongside the tentative pick. |

## The core technical bet: meta-learning + Bayesian bandits

A meta-learner alone gives a single point estimate — useful, but static: trained once, offline, it
has no way to notice that a provider silently regressed a model's quality after that snapshot. A
pure multi-armed bandit alone has to learn everything from scratch with no prior, which is slow and
expensive when "trying an arm" means an actual paid API call across 24 candidate models.

COMPASS combines them: the meta-learner's prediction (+ per-`(task_type, model)` residual std) is
converted to Beta/log-normal priors via method-of-moments, so the bandit starts with an informed,
request-contextual belief instead of a flat one, then **keeps updating from real feedback**
(`POST /feedback`) as production traffic arrives.

Two evaluations back this design (`scripts/evaluate_bandit.py`, real measured numbers):

1. **Stationary environment, 600 simulated rounds (24 models).** Thompson Sampling cuts cumulative
   regret **88.0%** vs. random routing (`10.22` vs `84.88`), while a greedy meta-learner (no
   exploration) achieves **99.1%** (`0.78`) — because when the prior is already accurate,
   exploration is a small, honest cost.
2. **Mid-stream quality regression** (`reports/regime_shift_regret.png`): at round 200, we inject a
   large synthetic quality regression into the top model (`deepseek-v4.1-flash`) without updating
   the frozen meta-learner — simulating a provider incident the offline model doesn't know about yet.

   | | pre-shift avg regret | post-shift avg regret |
   |---|---|---|
   | Greedy meta-learner (frozen) | 0.0002 | 0.2144 (**1,165× worse, never recovers**) |
   | Thompson Sampling (online) | 0.0062 | 0.0312 (**6.9× lower than frozen greedy, post-shift**) |

   This is the actual payoff of the bandit: in a stable world, exploiting a good prior wins; the
   moment the world drifts, only the strategy that keeps observing reality adapts.

## Measured results

| Component | Metric | Value |
|---|---|---|
| Task-type classifier (TF-IDF + LogReg, 10 classes) | accuracy / macro-F1 / log-loss | 1.000 / 1.000 / 0.046 (CV-selected `C=5.0`, held-out 20% split) |
| Meta-learner — quality regressor (`HistGradientBoosting`) | MAE / R² | 0.0259 / 0.9276 (task-grouped 20% split) |
| Meta-learner — confidence regressor (`HistGradientBoosting`) | MAE / R² | 0.0377 / 0.8527 (task-grouped 20% split) |
| Confidence calibration (ECE) | Interaction logs / Meta-learner held-out | 0.0156 / 0.0143 |
| Bandit vs. random routing (stationary, 600 rounds, 24 models) | cumulative regret reduction | 88.0% |
| Bandit vs. frozen greedy, post-regime-shift | regret ratio | 6.9× lower |

All numbers are reproduced by running `python scripts/train.py` — nothing here is hand-typed.

## Interactive demo (GitHub Pages, zero backend)

`docs/` is a static site with no build step. The trained TF-IDF+LogReg classifier, the
meta-learner's predictions (precomputed over a 5-point complexity grid `[0, 0.25, 0.5, 0.75, 1.0]`
and linearly interpolated in-browser), output multipliers, and the 24-model catalog are distilled
into `docs/data/model_bundle.json` (`src/export/export_client_bundle.py`). Dependency-free `app.js`
re-implements TF-IDF vectorization + linear classification, Gamma/Beta sampling (Marsaglia-Tsang)
with live in-session feedback updates, context-window filtering, and square-root-cost Pareto
optimization entirely in vanilla JS.

## Running it locally

```bash
python -m venv venv && source venv/Scripts/activate   # or venv/bin/activate on macOS/Linux
pip install -r requirements.txt
python scripts/train.py          # generates data, trains models, evaluates the bandit, exports the site bundle
uvicorn src.api.main:app --reload
```

Then `POST /recommend`:

```bash
curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"task_description": "Write a Python function that merges two sorted linked lists.", "cost_weight": 0.3, "latency_weight": 0.2, "confidence_weight": 0.5}'
```

Or close the online-learning loop after observing a real outcome:

```bash
curl -X POST http://localhost:8000/feedback \
  -H "Content-Type: application/json" \
  -d '{"task_type": "code_generation", "model_id": "claude-opus-5-5", "quality": 0.94, "confidence": 0.92, "cost_usd": 0.002, "latency_ms": 1400}'
```

Serve the static demo directly (no backend needed):

```bash
cd docs && python -m http.server 8000
```

Run the test suite (38 pytest tests — catalog & bundle parity, classifier accuracy, deterministic
routing & contextual bandit adaptation, Pareto correctness, API contracts, end-to-end graph runs):

```bash
pytest tests/ -v
```

## Project layout

```
data/                    24-model catalog + synthetic prompts & interaction logs
src/
  catalog.py             shared catalog loader + task/tier cost & latency curves
  features.py            CV-tuned task-type classifier + complexity/token heuristics
  meta_learner.py        HistGradientBoosting quality/confidence predictor (task-grouped split)
  bandit.py              contextual Thompson Sampling router (Beta + log-normal ratio posteriors)
  optimizer.py           sqrt-cost weighted scalarization + Pareto frontier
  confidence.py          calibration (ECE) analysis
  agents/                LangGraph nodes + graph.py wiring
  api/                   FastAPI app (/recommend, /feedback, /models)
  export/                distills trained artifacts to docs/data/model_bundle.json
docs/                    static GitHub Pages demo (zero backend)
scripts/
  generate_dataset.py    synthetic benchmark log generator
  train.py               orchestrates the full pipeline
  evaluate_bandit.py     regret evaluation + regime-shift experiment
tests/                   38 pytest tests across every module
reports/                 regret_curve.png, regime_shift_regret.png, bandit_eval_summary.json
```

## Honest scope notes

- **The interaction log is synthetic**, generated from a documented data-generating process in
  `scripts/generate_dataset.py` (per-model base quality × task type, tier-dependent complexity
  penalties and reasoning-token verbosity, calibration noise) grounded in approximate public pricing —
  not real multi-provider API logs. The point of the project is the routing/learning system on top of
  that signal, not a benchmark leaderboard.
- **The task-type classifier hits 100% accuracy** because the training prompts are templated across
  100+ synthetic templates; that's still easier than unconstrained open-domain user text.
- **Pricing/latency figures in `data/models_catalog.json`** are illustrative, order-of-magnitude
  representative of public API list prices circa December 2026, not pulled live from any provider API.

## Tech stack

Python · LangGraph · scikit-learn (HistGradientBoosting, TF-IDF, LogisticRegression) · FastAPI ·
pandas/numpy · Thompson Sampling / Bayesian bandits · multi-objective optimization (Pareto
frontiers) · vanilla JS (client-side ML inference) · pytest

---
