# LEARNING.md — Interview prep for COMPASS

This file exists so you can defend every design decision in this project without re-reading the
code first. It's organized as questions an interviewer would actually ask, with the honest answer
— including the parts of the project that are simplifications.

---

## "Walk me through what this project does."

Given a free-text task description, COMPASS recommends which of 24 LLMs (across OpenAI, Anthropic,
Google, DeepSeek, xAI, Meta, Mistral, Alibaba Qwen, Cohere, and Z.ai up through December 2026) to
call, optimizing a user-weighted combination of cost, latency, and predicted response confidence
(plus optional context-window constraints). It does this in two learned layers:

1. A **meta-learner** (offline, trained on historical logs using `GroupShuffleSplit` by `task_id`)
   predicts expected quality/confidence per candidate model for a new task, from task meta-features
   (`task_type`, `model_id`, `tier`, `provider`, `complexity`, `log_prompt_tokens`). This is
   "algorithm selection" — learning which model to pick, not solving the task.
2. A **contextual Bayesian bandit** (Thompson Sampling) sits on top, warm-started from each
   request's meta-learner prediction, tracking discounted online residual shifts + multiplicative
   cost/latency ratios — so it preserves request-level sensitivity to complexity/tokens AND adapts
   rapidly if a model's real-world behavior drifts from the offline snapshot.

Six agents wired in a LangGraph `StateGraph` (Intake → MetaLearner → Bandit → CostLatency →
Optimizer → Explainer/Clarify) implement this as an actual pipeline with a conditional branch, not
a single function.

---

## "Why is this 'meta-learning' and not just a recommendation model?"

Because the object being predicted is *which learner performs best*, not the task's answer itself.
Classic meta-learning (Rice's 1976 "algorithm selection problem," later formalized in AutoML work
like AutoFolio) frames it as: given meta-features of a problem instance, predict which of a
portfolio of algorithms will perform best on it. That's precisely `src/meta_learner.py` —
`f(task_type, model_id, tier, provider, complexity, tokens) → (expected_quality, expected_confidence)`,
trained jointly across all 24 models so it shares statistical strength across models of similar
tier/provider (e.g. learning that reasoning-tier models degrade less under complexity while emitting
more thinking tokens, whereas efficient-tier models degrade faster on hard instances).

---

## "Why Thompson Sampling instead of epsilon-greedy or UCB?"

1. **It uses the meta-learner's uncertainty natively.** The meta-learner estimates per-`(task_type, model_id)`
   residual error (`prior_uncertainty`). Thompson Sampling consumes that directly as the Beta
   posterior's width — a model the meta-learner is confident about starts with a tight posterior;
   a model it's unsure about starts wide and gets explored more.
2. **No exploration schedule to tune.** Exploration rate falls out naturally as posteriors sharpen
   with data, and discounted change-point updates reopen exploration automatically if a large
   surprise residual indicates provider drift.
3. **It composes cleanly with multiple objectives.** Sampling once per objective (quality,
   confidence, cost, latency) per model, then running them all through the same log-cost
   weighted-scalarization optimizer, separates "explore vs exploit" (`bandit.py`) from "which
   objective matters more" (`optimizer.py`).

---

## "Your own evaluation shows greedy beating Thompson Sampling on stationary regret. Doesn't that undercut the bandit?"

In the stationary 600-round simulation (`reports/regret_curve.png`), greedy exploitation of the
meta-learner's point prediction achieves `0.78` regret (`99.1%` reduction vs random `84.88`), while
contextual Thompson Sampling achieves `10.22` (`88.0%` reduction vs random) — because TS pays a
small exploration cost even with tight, well-calibrated priors.

The payoff shows up in the second experiment (`reports/regime_shift_regret.png`): we inject a
synthetic `-0.40` quality regression into the top-ranked model (`deepseek-v4.1-flash`) mid-stream
at round 200 without updating the frozen meta-learner. Post-shift, frozen greedy's average regret
jumps **1,165×** (`0.0002 → 0.2144`) and never recovers — it has no mechanism to learn it's wrong.
Thompson Sampling detects the anomaly via surprise-triggered discounting and adapts: post-shift
average regret stays at `0.0312` (**6.9× lower than frozen greedy**). **The real claim isn't
"TS beats greedy in a static world," it's "TS is the strategy that doesn't silently rot when the
world changes and your offline model doesn't know it."**

---

## "Why normalize cost with square-root compression in the optimizer?"

Modern LLM pricing spans ~100×–500× from ultra-efficient models (`llama-4-scout` at `$0.08/1M` input,
`gpt-6-luna` / `claude-haiku-5-5` at `$0.10/1M`) up to frontier reasoning models (`gpt-6.2-astra` /
`claude-fable-5-2` at `$8/1M` input, `$40/1M` output). Linear min-max squashes `$0.08` and `$2.00`
into `1.00` vs `0.95` because `$40/1M` stretches the upper bound, while unbounded `log(cost)`
over-amplifies sub-cent ratios so a `$0.0002` call looks expensive next to `$0.00001`. Scale-invariant
`sqrt(cost)` compression balances both: ultra-cheap models still score highest on cost without
crowding out balanced workhorses (`deepseek-v4.1-flash`, `mistral-large-4`, `gpt-6.2-sol`) under
balanced weights.

---

## "How would this break in production, and what would you fix first?"

- **Cold start on a genuinely novel task type.** The meta-learner was trained on 10 fixed task
  types; an ambiguous or out-of-distribution task triggers the `clarify` branch, and a production
  system should add an explicit "unknown/other" class or embedding-based OOD detector.
- **The task-type classifier hits 100% accuracy in testing** because the training prompts are
  templated (`TASK_TEMPLATES` in `scripts/generate_dataset.py`). Real user text is messier and
  multi-intent; a production router would train on human-labeled production queries.
- **The interaction log itself is synthetic** — generated from `data/models_catalog.json` priors,
  not live multi-provider API telemetry.
- **The bandit's posteriors are in-process and reset on restart.** A real deployment would persist
  `ThompsonSamplingRouter.contexts` (e.g., to Redis or Postgres) across replicas and restarts.

---

## Quick-reference: key numbers

- Catalog: **24 models across 10 providers** (updated Dec 2026), 4 tiers (`reasoning`, `flagship`, `open-weight`, `efficient`).
- Meta-learner quality regressor (`HistGradientBoostingRegressor`, task-grouped 20% split): **R²=0.928, MAE=0.0259**.
- Meta-learner confidence regressor: **R²=0.853, MAE=0.0377**.
- Task-type classifier: **100% held-out accuracy, log-loss=0.046** (caveat: templated prompts).
- Confidence calibration (ECE): **0.0143** on held-out meta-learner predictions.
- Bandit vs. random routing, 600 rounds, stationary environment: **88.0% regret reduction**.
- Bandit vs. frozen greedy, post-regime-shift: **6.9× lower post-shift regret**; frozen greedy jumps **1,165×** and never recovers.
