# COMPASS — AI Model Recommender using Meta-Learning

**Cost-Optimized Model Pathing via Adaptive Sampling & Selection**

A multi-agent, meta-learned, Bayesian-bandit LLM router. Given a free-text task description and
user-adjustable cost / latency / confidence weights, COMPASS recommends which LLM to call —
learning from historical (task, model) outcomes and continuing to adapt online as real feedback
comes in, instead of hard-coding "use GPT-4 for everything."

**[Live demo →](https://Yashit2005.github.io/ai-model-recommender/)** (100% client-side — a
distilled version of the trained model runs entirely in the browser, no backend, no API keys.)

![Cumulative regret vs. oracle](reports/regret_curve.png)

---

## Why this exists

Routing every request to the biggest flagship model is the default and it's wasteful: a sentiment
classification query doesn't need the same model as a multi-step proof. The interesting problem
isn't "call an LLM" — every framework does that — it's **picking the right one under three
competing objectives (cost, latency, confidence) without having tried every model on every task**.
That's exactly the classic *algorithm-selection* framing of meta-learning (Rice, 1976 /
AutoFolio-style): learn a function from task meta-features to *which learner to use*, not the task
itself.

## Architecture

A LangGraph `StateGraph` with six agents and one conditional branch:

```mermaid
flowchart LR
    A[Intake Agent<br/>TF-IDF task-type classifier<br/>+ complexity heuristic] --> B[Meta-Learner Agent<br/>GradientBoosting quality/<br/>confidence predictor]
    B --> C[Bandit Agent<br/>Thompson Sampling,<br/>warm-started priors]
    C --> D[Cost/Latency Agent<br/>blends catalog estimate<br/>with sampled value]
    D --> E[Optimizer Agent<br/>weighted scalarization<br/>+ Pareto frontier]
    E -->|confident| F[Explainer Agent]
    E -->|low confidence| G[Clarify Agent]
    F --> H([Recommendation])
    G --> H
```

| Agent | Responsibility |
|---|---|
| **Intake** | Classifies free text into 1 of 10 task types (TF-IDF + Logistic Regression, trained — not keyword-matched) and estimates complexity/token count from surface heuristics. |
| **Meta-Learner** | A GradientBoosting regressor trained on historical `(task_type, complexity, tokens, model) → (quality, confidence)` logs predicts expected performance per candidate model — the "which learner to pick" step. |
| **Bandit** | Maintains a Beta posterior (quality, confidence) and log-normal posterior (cost, latency) per `(task_type, model)` arm, warm-started from the meta-learner's prediction + residual uncertainty. Draws one Thompson-Sampling value per model per request. |
| **Cost/Latency** | Reconciles the bandit's stochastic sample against a deterministic estimate from the model catalog's declared pricing/latency curve — damps early-posterior noise. |
| **Optimizer** | Normalizes and combines the three objectives with user-supplied weights into a utility score; separately flags which models are Pareto-optimal (no model dominates them on all three axes). |
| **Explainer / Clarify** | Conditional branch: if task-type classification or the top pick's confidence is too low to trust blindly, routes to a clarification message instead of a confident recommendation. |

## The core technical bet: meta-learning + Bayesian bandits

A meta-learner alone gives a single point estimate — useful, but static: trained once, offline, it
has no way to notice that a provider silently regressed a model's quality after that snapshot. A
pure multi-armed bandit alone has to learn everything from scratch with no prior, which is slow and
expensive when "trying an arm" means an actual paid API call.

COMPASS combines them: the meta-learner's prediction (+ its own residual error, per model) is
converted to Beta/log-normal prior parameters via method-of-moments, so the bandit starts with an
informed belief instead of a flat one, then **keeps updating from real feedback** (`POST /feedback`)
as production traffic arrives.

Two evaluations back this design (`scripts/evaluate_bandit.py`, real numbers, not illustrative):

1. **Stationary environment, 600 simulated rounds.** Thompson Sampling cuts cumulative regret
   44.6% vs. random routing — but a greedy meta-learner (no exploration) does *even better*
   (98.9% reduction), because when the prior is already accurate, exploration is a pure cost. This
   is an honest, expected result, not a manufactured win.
2. **Mid-stream quality regression** (`reports/regime_shift_regret.png`): at round 200, we inject a
   large synthetic quality regression into one model's *true* behavior without updating the frozen
   meta-learner — simulating a provider incident the offline model doesn't know about yet.

   | | pre-shift avg regret | post-shift avg regret |
   |---|---|---|
   | Greedy meta-learner (frozen) | 0.0004 | 0.288 (**710× worse, never recovers**) |
   | Thompson Sampling (online) | 0.044 | 0.049 (**~6× lower than frozen greedy, post-shift**) |

   This is the actual payoff of the bandit: in a stable world, exploiting a good prior wins; the
   moment the world drifts, only the strategy that keeps observing reality adapts.

## Measured results

| Component | Metric | Value |
|---|---|---|
| Task-type classifier (TF-IDF + LogReg, 10 classes) | accuracy / macro-F1 | 1.00 / 1.00 (held-out 20% split; templated-prompt task is easier than open-domain text — see [LEARNING.md](LEARNING.md)) |
| Meta-learner — quality regressor | MAE / R² | 0.030 / 0.878 |
| Meta-learner — confidence regressor | MAE / R² | 0.044 / 0.755 |
| Confidence calibration (ECE across all models) | Expected Calibration Error | 0.020 |
| Bandit vs. random routing (stationary, 600 rounds) | cumulative regret reduction | 44.6% |
| Bandit vs. frozen greedy, post-regime-shift | regret ratio | ~6× lower |

All numbers are reproduced by running `python scripts/train.py` — nothing here is hand-typed.

## Interactive demo (GitHub Pages, zero backend)

`docs/` is a static site with no build step. The trained TF-IDF+LogReg classifier, the
meta-learner's predictions (precomputed over a complexity grid), and the model catalog are
distilled into `docs/data/model_bundle.json` (`src/export/export_client_bundle.py`). A ~700-line
dependency-free `app.js` re-implements, in vanilla JS: TF-IDF vectorization + linear
classification, Gamma/Beta sampling (Marsaglia-Tsang) for Thompson Sampling, and the multi-objective
optimizer with Pareto-frontier check — so the demo is a real (distilled) inference engine, not a
canned lookup table.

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
  -d '{"task_type": "code_generation", "model_id": "claude-3.5-sonnet", "quality": 0.92, "confidence": 0.9, "cost_usd": 0.004, "latency_ms": 1200}'
```

Serve the static demo directly (no backend needed):

```bash
cd docs && python -m http.server 8000
```

Run the test suite (30 tests — classifier accuracy, Pareto correctness, bandit posterior
convergence, API contracts, end-to-end graph runs):

```bash
pytest tests/ -v
```

## Project layout

```
data/                    model catalog + synthetic interaction logs
src/
  features.py            task-type classifier + complexity/token heuristics
  meta_learner.py         GradientBoosting quality/confidence predictor
  bandit.py                Thompson Sampling router (Beta + log-normal posteriors)
  optimizer.py             weighted scalarization + Pareto frontier
  confidence.py            calibration (ECE) analysis
  agents/                   LangGraph nodes + graph.py wiring
  api/                       FastAPI app (/recommend, /feedback, /models)
  export/                    distills trained artifacts to docs/data/model_bundle.json
docs/                     static GitHub Pages demo (zero backend)
scripts/
  generate_dataset.py        synthetic benchmark log generator
  train.py                    orchestrates the full pipeline
  evaluate_bandit.py           regret evaluation + regime-shift experiment
tests/                    30 pytest tests across every module
reports/                  regret_curve.png, regime_shift_regret.png, bandit_eval_summary.json
```

## Honest scope notes

- **The interaction log is synthetic**, generated from a documented data-generating process in
  `scripts/generate_dataset.py` (per-model base quality × task type, complexity penalties,
  calibration noise) grounded in approximate public pricing — not real multi-provider API logs
  (paying for thousands of calls across 10 providers was out of scope). The point of the project is
  the routing/learning system on top of that signal, not a benchmark leaderboard.
- **The task-type classifier hits 100% accuracy** because the training prompts are templated;
  that's an easier problem than open-domain text. A production version would train on a larger,
  human-labeled, non-templated corpus.
- **Pricing/latency figures in `data/models_catalog.json`** are illustrative, order-of-magnitude
  representative of public list prices circa 2024–2025, not pulled live from any provider API.

## Resume bullets

- Built **COMPASS**, a multi-agent LLM router using **LangGraph** (6 agents, conditional
  low-confidence branch) that combines a trained **meta-learner** (GradientBoosting, R²=0.88) with a
  **Bayesian Thompson Sampling bandit** to recommend the optimal LLM per task under cost/latency/
  confidence trade-offs, cutting simulated routing regret 44.6% vs. random baseline.
- Designed and ran a **regime-shift evaluation** proving the online bandit recovers ~6× faster than
  a frozen meta-learner after a simulated provider quality regression — demonstrating the practical
  case for online Bayesian updating over static ML in production routing.
- Shipped a **zero-backend interactive demo** on GitHub Pages by distilling a scikit-learn
  TF-IDF+LogisticRegression classifier and Beta/Gamma sampling logic into ~700 lines of dependency-
  free vanilla JS, plus a **FastAPI** backend with an online-learning feedback endpoint.
- Wrote 30 pytest tests covering classifier accuracy, Pareto-frontier correctness, Bayesian
  posterior convergence, and end-to-end multi-agent graph execution.

## Tech stack

Python · LangGraph · scikit-learn (GradientBoosting, TF-IDF, LogisticRegression) · FastAPI ·
pandas/numpy · Thompson Sampling / Bayesian bandits · multi-objective optimization (Pareto
frontiers) · vanilla JS (client-side ML inference) · pytest

---

See [LEARNING.md](LEARNING.md) for an interview-prep walkthrough of the design decisions and
trade-offs behind this project.
