# LEARNING.md — Interview prep for COMPASS

This file exists so you can defend every design decision in this project without re-reading the
code first. It's organized as questions an interviewer would actually ask, with the honest answer
— including the parts of the project that are simplifications.

---

## "Walk me through what this project does."

Given a free-text task description, COMPASS recommends which of 10 LLMs to call, optimizing a
user-weighted combination of cost, latency, and predicted response confidence. It does this in two
learned layers:

1. A **meta-learner** (offline, trained once on historical logs) predicts expected quality/
   confidence per candidate model for a new task, from task meta-features (task type, complexity,
   length). This is "algorithm selection" — learning which model to pick, not solving the task.
2. A **Bayesian bandit** (Thompson Sampling) sits on top, warm-started from the meta-learner's
   prediction, and keeps updating from real production feedback — so it can adapt if a model's
   real-world behavior drifts from what the offline meta-learner predicted.

Six agents wired in a LangGraph `StateGraph` (Intake → MetaLearner → Bandit → CostLatency →
Optimizer → Explainer/Clarify) implement this as an actual pipeline with a conditional branch, not
a single function.

---

## "Why is this 'meta-learning' and not just a recommendation model?"

Because the object being predicted is *which learner performs best*, not the task's answer itself.
Classic meta-learning (Rice's 1976 "algorithm selection problem," later formalized in AutoML work
like AutoFolio) frames it as: given meta-features of a problem instance, predict which of a
portfolio of algorithms will perform best on it. That's precisely `src/meta_learner.py` —
`f(task_type, complexity, tokens, model_id) → (expected_quality, expected_confidence)`, trained
jointly across all 10 models so it can share statistical strength across models of similar tier
(e.g. it generalizes "efficient-tier models degrade more under complexity" across providers, not
just within one).

A pure recommendation model (e.g. "given a task, output the best model" as a classification
target) would conflate task-representation learning with algorithm comparison and couldn't express
*why* — the regression-per-model structure is what lets the optimizer downstream reason about
trade-offs (a Pareto frontier needs each model's separate quality/cost/latency estimate, not a
single "winner" label).

---

## "Why Thompson Sampling instead of epsilon-greedy or UCB?"

Three reasons, in order of how much they mattered in practice:

1. **It uses the meta-learner's uncertainty natively.** The meta-learner already estimates
   per-model residual error (`prior_uncertainty`). Thompson Sampling consumes that directly as the
   Beta posterior's width — a model the meta-learner is confident about starts with a tight
   posterior (mostly exploited); a model it's unsure about starts wide (gets explored more). UCB
   would need a separately-tuned exploration bonus; epsilon-greedy throws the uncertainty estimate
   away entirely and explores uniformly at random.
2. **No exploration schedule to tune.** Epsilon-greedy needs you to pick and decay an epsilon.
   Thompson Sampling's exploration rate falls out naturally as posteriors sharpen with data — one
   less hyperparameter to get wrong in production.
3. **It composes cleanly with multiple objectives.** Sampling once per objective (quality,
   confidence, cost, latency) per model, then running them all through the same weighted-
   scalarization optimizer, means the "explore vs exploit" decision and the "which objective
   matters more" decision are cleanly separated into two different modules
   (`bandit.py` vs `optimizer.py`).

**Trade-off I'd flag if asked:** Thompson Sampling assumes you can sample from a posterior and
that conjugate updates are tractable. I used Beta (quality/confidence, naturally bounded [0,1]) and
log-normal via Normal-Normal conjugacy (cost/latency, positive and right-skewed) specifically
because they have closed-form updates — no MCMC needed. A more general (e.g. non-conjugate) reward
model would need approximate inference and is a legitimate "if I had more time" answer.

---

## "Your own evaluation shows greedy beating Thompson Sampling on regret. Doesn't that undercut the bandit?"

This is the question I most want asked, because the honest answer is the interesting part of the
project. In the stationary 600-round simulation (`reports/regret_curve.png`), greedy exploitation
of the meta-learner's point prediction has *lower* cumulative regret than Thompson Sampling —
because TS spends real regret on exploration, and if the prior is already accurate and the world
isn't changing, that exploration doesn't pay for itself. I could have hidden this and only shown
the regime-shift result, but reporting a result that "loses" and explaining *why* is more credible
than cherry-picking, and it's true to how bandits actually behave.

The payoff shows up in the second experiment (`reports/regime_shift_regret.png`): I inject a
synthetic quality regression into one model's *true* behavior mid-stream (simulating a provider
incident) without updating the frozen meta-learner. Post-shift, the frozen-greedy strategy's regret
jumps 710× and never recovers — it has no mechanism to learn it's wrong. Thompson Sampling's
posterior, still being updated from live traffic, adapts: post-shift regret ends up ~6× lower than
frozen greedy. **The real claim isn't "TS beats greedy," it's "TS is the strategy that doesn't
silently rot when the world changes and your offline model doesn't know it."** That's the actual
argument for online Bayesian updating over a static ML model in a production routing system.

---

## "Why LangGraph instead of just writing six Python functions in sequence?"

Two honest reasons. First, the pipeline genuinely isn't linear: the Optimizer node has a
conditional edge (`route_after_optimizer`) that sends low-confidence requests to a `clarify` node
instead of `explain` — that branching is exactly what a graph framework is for, and encoding it as
`StateGraph.add_conditional_edges` documents the control flow explicitly instead of burying it in
an `if` statement three functions deep. Second, using an actual shared, typed `RouterState`
(`src/agents/state.py`) forces each agent to declare its inputs/outputs instead of reaching into
whatever's in scope — that's the same discipline you'd want in any multi-stage pipeline, and
LangGraph gives you it with visualization/inspection for free (you can call `graph.get_graph()` and
render the node/edge structure, which is how the Mermaid diagram in the README was checked against
the real wiring, not hand-drawn from memory).

**Where I'd push back on my own choice:** for a purely linear pipeline with no branching, plain
function composition would be simpler and I wouldn't reach for LangGraph — the conditional
explain/clarify branch is the actual justification here, not "agents are trendy."

---

## "How would this break in production, and what would you fix first?"

- **Cold start on a genuinely novel task type.** The meta-learner was trained on 10 fixed task
  types; a task that doesn't fit any of them gets misclassified with (correctly) low confidence,
  which triggers the `clarify` branch — but the fallback recommendation is still whatever the
  optimizer ranked first, which could be arbitrary. I'd add an explicit "unknown task type" class
  with a maximally wide (uninformative) prior instead of forcing a best-of-10 classification.
- **The task-type classifier hits 100% accuracy in testing, which is a red flag, not a win** — it's
  because the training prompts are templated (`scripts/generate_dataset.py`'s `TASK_TEMPLATES`).
  Real user text is messier and more ambiguous across categories (e.g. "explain why my code is
  slow" straddles code_generation and qa_factual). I'd retrain on human-labeled, non-templated
  queries before trusting this number, and I say so directly in the README rather than letting the
  number imply more than it does.
- **The interaction log itself is synthetic** (documented top-of-file in
  `scripts/generate_dataset.py`), generated from a hand-specified data-generating process, not real
  multi-provider API logs. The learned *system* (meta-learner + bandit + optimizer) is real and
  genuinely trained/evaluated; the *ground truth it learns from* is a stand-in for what would, in
  production, be real logged `(task, model, quality, cost, latency)` tuples from actual API calls
  and a downstream quality signal (e.g. thumbs up/down, automatic eval, or a judge model).
- **The bandit's posteriors are in-process and reset on restart.** A real deployment would
  persist `ThompsonSamplingRouter.contexts` (e.g. to Redis/Postgres) so learned posteriors survive
  process restarts and are shared across replicas.

---

## "Why did you build a second, hand-written inference engine in JavaScript instead of just calling the Python API from the frontend?"

Because the deliverable had to be a working GitHub Pages demo, and GitHub Pages only serves static
files — there's no Python runtime. Two options: (a) point the static site at a separately-hosted
backend (extra infra, costs money, could go down and break the demo), or (b) distill the trained
artifacts into a format a static page can execute itself. I chose (b): `export_client_bundle.py`
exports the *exact* trained TF-IDF vocabulary/IDF weights and logistic-regression coefficients (not
an approximation), plus the meta-learner's predictions precomputed over a small complexity grid,
and `docs/app.js` re-implements TF-IDF vectorization, softmax classification, and Marsaglia-Tsang
Gamma/Beta sampling in vanilla JS. The FastAPI backend (`src/api/main.py`) still exists and is the
one with genuine online learning (`POST /feedback` mutates live bandit posteriors) — the static
site is a faithful, self-contained snapshot, not a mock.

---

## Quick-reference: key numbers, if asked cold

- Meta-learner quality regressor: **R²=0.878, MAE=0.030** (held-out 20% split).
- Meta-learner confidence regressor: **R²=0.755, MAE=0.044**.
- Task-type classifier: **100% held-out accuracy** (caveat: templated prompts, see above).
- Confidence calibration (ECE) across all 10 models: **0.020** (well-calibrated; lower is better).
- Bandit vs. random routing, 600 rounds, stationary environment: **44.6% regret reduction**.
- Bandit vs. frozen greedy, after a simulated mid-stream quality regression: **~6× lower post-shift
  regret**; frozen greedy's regret rises **710×** and never recovers.
