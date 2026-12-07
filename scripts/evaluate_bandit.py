"""
Online bandit evaluation: simulates a stream of incoming tasks and compares
three routing strategies against an oracle that always picks the true-best
model (computed from noise-free expected outcomes, never revealed to any
strategy):

  1. thompson_sampling -- our router: meta-learner-warm-started Beta/LogNormal
     posteriors, one Thompson-Sampling draw per model per round, updated with
     the *true* (noisy) revealed outcome after each round.
  2. greedy_meta_learner -- always picks the meta-learner's point-prediction
     argmax, no online updating, no exploration.
  3. random -- uniformly random model choice, as a lower-bound baseline.

Regret per round is measured on the *expected*-value utility scale (not the
noisy realized outcome) so the metric isn't dominated by observation noise:
regret_t = utility(oracle_t) - utility(chosen_model_t), both evaluated with
expected_outcome(). Cumulative regret should grow roughly sub-linearly for a
working bandit (shrinking marginal regret as posteriors sharpen) and should
be interpreted as "the online bandit exploring/updating" — the two baselines
have no online learning, only the meta-learner's fixed initial predictions.

Saves reports/regret_curve.png and reports/bandit_eval_summary.json.
"""
import json
import random as pyrandom
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_dataset as gd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.bandit import ThompsonSamplingRouter, CATALOG_BY_ID  # noqa: E402
from src.meta_learner import MetaLearner  # noqa: E402
from src.optimizer import Weights, score_candidates  # noqa: E402

REPORTS_DIR = ROOT / "reports"
N_ROUNDS = 600
WEIGHTS = Weights.normalized(cost=0.34, latency=0.33, confidence=0.33)
MODEL_IDS = list(CATALOG_BY_ID.keys())
MODELS_BY_ID = {m["id"]: m for m in gd.MODELS}


def sample_task():
    task_type = pyrandom.choice(gd.TASK_TYPES)
    complexity = float(np.clip(np.random.beta(2, 3), 0, 1))
    prompt_tokens = int(np.clip(np.random.lognormal(mean=5.1, sigma=0.65), 20, 2500))
    return task_type, complexity, prompt_tokens


def expected_utility_table(task_type: str, complexity: float, prompt_tokens: int) -> pd.DataFrame:
    rows = []
    for model_id in MODEL_IDS:
        exp = gd.expected_outcome(MODELS_BY_ID[model_id], task_type, complexity, prompt_tokens)
        rows.append({"model_id": model_id, **exp})
    df = pd.DataFrame(rows)
    return score_candidates(df, WEIGHTS)


def run_thompson_sampling(ml: MetaLearner) -> list[float]:
    router = ThompsonSamplingRouter(MODEL_IDS, seed=123)
    cum_regret = []
    total = 0.0
    for _ in range(N_ROUNDS):
        task_type, complexity, prompt_tokens = sample_task()
        meta_preds = ml.predict_all(task_type, complexity, prompt_tokens, MODEL_IDS)
        samples = router.sample_round(
            task_type, meta_predictions=meta_preds, est_tokens=prompt_tokens, complexity=complexity
        )
        df = pd.DataFrame([{"model_id": k, **v} for k, v in samples.items()])
        ranked = score_candidates(df, WEIGHTS)
        chosen = ranked.iloc[0]["model_id"]

        outcome = gd.simulate_outcome(MODELS_BY_ID[chosen], task_type, complexity, prompt_tokens)
        router.update(task_type, chosen, outcome["quality"], outcome["confidence"], outcome["cost_usd"], outcome["latency_ms"])

        oracle_table = expected_utility_table(task_type, complexity, prompt_tokens)
        oracle_utility = oracle_table.iloc[0]["utility"]
        chosen_expected_utility = oracle_table.loc[oracle_table["model_id"] == chosen, "utility"].iloc[0]
        total += max(0.0, oracle_utility - chosen_expected_utility)
        cum_regret.append(total)
    return cum_regret


def run_greedy_meta_learner(ml: MetaLearner) -> list[float]:
    cum_regret = []
    total = 0.0
    for _ in range(N_ROUNDS):
        task_type, complexity, prompt_tokens = sample_task()
        meta_preds = ml.predict_all(task_type, complexity, prompt_tokens, MODEL_IDS)
        df = meta_preds.rename(columns={"pred_quality": "quality", "pred_confidence": "confidence"}).copy()
        # deterministic cost/latency from catalog (no exploration signal)
        rows = []
        for model_id in MODEL_IDS:
            exp = gd.expected_outcome(MODELS_BY_ID[model_id], task_type, complexity, prompt_tokens)
            rows.append({"cost_usd": exp["cost_usd"], "latency_ms": exp["latency_ms"]})
        det = pd.DataFrame(rows)
        df["cost_usd"], df["latency_ms"] = det["cost_usd"], det["latency_ms"]
        ranked = score_candidates(df, WEIGHTS)
        chosen = ranked.iloc[0]["model_id"]

        oracle_table = expected_utility_table(task_type, complexity, prompt_tokens)
        oracle_utility = oracle_table.iloc[0]["utility"]
        chosen_expected_utility = oracle_table.loc[oracle_table["model_id"] == chosen, "utility"].iloc[0]
        total += max(0.0, oracle_utility - chosen_expected_utility)
        cum_regret.append(total)
    return cum_regret


def run_random() -> list[float]:
    cum_regret = []
    total = 0.0
    for _ in range(N_ROUNDS):
        task_type, complexity, prompt_tokens = sample_task()
        chosen = pyrandom.choice(MODEL_IDS)
        oracle_table = expected_utility_table(task_type, complexity, prompt_tokens)
        oracle_utility = oracle_table.iloc[0]["utility"]
        chosen_expected_utility = oracle_table.loc[oracle_table["model_id"] == chosen, "utility"].iloc[0]
        total += max(0.0, oracle_utility - chosen_expected_utility)
        cum_regret.append(total)
    return cum_regret


def run_regime_shift_experiment(ml: MetaLearner, n_rounds: int = 400, shift_at: int = 200, task_type: str = "code_generation"):
    """Stress-tests the core claim for online Bayesian routing: the
    meta-learner is trained once, offline, on historical logs -- it has no
    way to know if a provider silently regresses a model's quality after
    that snapshot (a realistic failure mode: model updates, incidents,
    deprecations). Thompson Sampling keeps updating its posterior from live
    traffic, so it should adapt post-shift; a frozen "trust the meta-learner
    forever" strategy cannot, by construction, since it never re-observes
    reality.

    We pick the task_type's true best model pre-shift, inject a large
    quality regression into the *ground-truth* DGP for that model starting
    at round `shift_at` (the meta-learner's training data / point prediction
    is left untouched, simulating staleness), and compare per-round regret
    before vs. after the shift for both strategies.
    """
    baseline_table = expected_utility_table(task_type, 0.5, 200)
    regressed_model_id = baseline_table.iloc[0]["model_id"]

    shifted_models_by_id = {k: dict(v) for k, v in MODELS_BY_ID.items()}
    shifted_models_by_id[regressed_model_id] = dict(shifted_models_by_id[regressed_model_id])
    shifted_models_by_id[regressed_model_id]["base_quality"] = dict(shifted_models_by_id[regressed_model_id]["base_quality"])
    shifted_models_by_id[regressed_model_id]["base_quality"][task_type] = max(
        0.05, shifted_models_by_id[regressed_model_id]["base_quality"][task_type] - 0.40
    )

    def models_at(round_idx):
        return shifted_models_by_id if round_idx >= shift_at else MODELS_BY_ID

    def oracle_at(round_idx, complexity, prompt_tokens):
        models = models_at(round_idx)
        rows = [{"model_id": mid, **gd.expected_outcome(models[mid], task_type, complexity, prompt_tokens)} for mid in MODEL_IDS]
        return score_candidates(pd.DataFrame(rows), WEIGHTS)

    router = ThompsonSamplingRouter(MODEL_IDS, seed=321)
    ts_regret_per_round = []
    for r in range(n_rounds):
        complexity = float(np.clip(np.random.beta(2, 3), 0, 1))
        prompt_tokens = int(np.clip(np.random.lognormal(mean=5.1, sigma=0.65), 20, 2500))
        meta_preds = ml.predict_all(task_type, complexity, prompt_tokens, MODEL_IDS)
        samples = router.sample_round(
            task_type, meta_predictions=meta_preds, est_tokens=prompt_tokens, complexity=complexity
        )
        df = pd.DataFrame([{"model_id": k, **v} for k, v in samples.items()])
        ranked = score_candidates(df, WEIGHTS)
        chosen = ranked.iloc[0]["model_id"]

        outcome = gd.simulate_outcome(models_at(r)[chosen], task_type, complexity, prompt_tokens)
        router.update(task_type, chosen, outcome["quality"], outcome["confidence"], outcome["cost_usd"], outcome["latency_ms"])

        oracle_table = oracle_at(r, complexity, prompt_tokens)
        oracle_u = oracle_table.iloc[0]["utility"]
        chosen_u = oracle_table.loc[oracle_table["model_id"] == chosen, "utility"].iloc[0]
        ts_regret_per_round.append(max(0.0, oracle_u - chosen_u))

    np.random.seed(11); pyrandom.seed(11)
    greedy_regret_per_round = []
    for r in range(n_rounds):
        complexity = float(np.clip(np.random.beta(2, 3), 0, 1))
        prompt_tokens = int(np.clip(np.random.lognormal(mean=5.1, sigma=0.65), 20, 2500))
        meta_preds = ml.predict_all(task_type, complexity, prompt_tokens, MODEL_IDS)
        df = meta_preds.rename(columns={"pred_quality": "quality", "pred_confidence": "confidence"}).copy()
        det_rows = [gd.expected_outcome(MODELS_BY_ID[mid], task_type, complexity, prompt_tokens) for mid in MODEL_IDS]  # meta-learner/greedy never learns of the shift
        df["cost_usd"] = [d["cost_usd"] for d in det_rows]
        df["latency_ms"] = [d["latency_ms"] for d in det_rows]
        ranked = score_candidates(df, WEIGHTS)
        chosen = ranked.iloc[0]["model_id"]

        oracle_table = oracle_at(r, complexity, prompt_tokens)
        oracle_u = oracle_table.iloc[0]["utility"]
        chosen_u = oracle_table.loc[oracle_table["model_id"] == chosen, "utility"].iloc[0]
        greedy_regret_per_round.append(max(0.0, oracle_u - chosen_u))

    def window_avg(series, lo, hi):
        return float(np.mean(series[lo:hi]))

    result = {
        "regressed_model": regressed_model_id,
        "task_type": task_type,
        "shift_at_round": shift_at,
        "avg_regret_pre_shift": {
            "thompson_sampling": window_avg(ts_regret_per_round, 0, shift_at),
            "greedy_meta_learner": window_avg(greedy_regret_per_round, 0, shift_at),
        },
        "avg_regret_post_shift": {
            "thompson_sampling": window_avg(ts_regret_per_round, shift_at, n_rounds),
            "greedy_meta_learner": window_avg(greedy_regret_per_round, shift_at, n_rounds),
        },
        "avg_regret_last_50_rounds": {
            "thompson_sampling": window_avg(ts_regret_per_round, n_rounds - 50, n_rounds),
            "greedy_meta_learner": window_avg(greedy_regret_per_round, n_rounds - 50, n_rounds),
        },
    }

    plt.figure(figsize=(8, 5))
    def smooth(s, k=15):
        s = np.array(s)
        return np.convolve(s, np.ones(k) / k, mode="valid")
    plt.plot(smooth(ts_regret_per_round), label="Thompson Sampling (adapts online)", linewidth=2)
    plt.plot(smooth(greedy_regret_per_round), label="Greedy meta-learner (frozen, stale)", linewidth=2, linestyle="--")
    plt.axvline(shift_at, color="red", linestyle=":", label=f"quality regression injected ({regressed_model_id})")
    plt.xlabel("Round (15-round moving average)")
    plt.ylabel("Per-round regret (expected-utility scale)")
    plt.title(f"Adapting to a mid-stream quality regression -- {task_type}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "regime_shift_regret.png", dpi=140)

    return result


def main():
    np.random.seed(11)
    pyrandom.seed(11)
    ml = MetaLearner()

    ts_regret = run_thompson_sampling(ml)
    np.random.seed(11); pyrandom.seed(11)
    greedy_regret = run_greedy_meta_learner(ml)
    np.random.seed(11); pyrandom.seed(11)
    random_regret = run_random()

    REPORTS_DIR.mkdir(exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.plot(ts_regret, label="Thompson Sampling (meta-learner warm start)", linewidth=2)
    plt.plot(greedy_regret, label="Greedy meta-learner (no exploration)", linewidth=2, linestyle="--")
    plt.plot(random_regret, label="Random routing", linewidth=2, linestyle=":")
    plt.xlabel("Round")
    plt.ylabel("Cumulative regret (expected-utility scale)")
    plt.title("COMPASS bandit routing: cumulative regret vs. oracle")
    plt.legend()
    plt.tight_layout()
    out_png = REPORTS_DIR / "regret_curve.png"
    plt.savefig(out_png, dpi=140)

    np.random.seed(11); pyrandom.seed(11)
    regime_shift = run_regime_shift_experiment(ml)

    summary = {
        "stationary_environment": {
            "n_rounds": N_ROUNDS,
            "final_cumulative_regret": {
                "thompson_sampling": ts_regret[-1],
                "greedy_meta_learner": greedy_regret[-1],
                "random": random_regret[-1],
            },
            "pct_regret_reduction_vs_random": {
                "thompson_sampling": 100 * (1 - ts_regret[-1] / random_regret[-1]),
                "greedy_meta_learner": 100 * (1 - greedy_regret[-1] / random_regret[-1]),
            },
            "note": "In a stationary environment with an already-accurate meta-learner prior, "
                    "greedy exploitation has lower cumulative regret than Thompson Sampling -- TS "
                    "pays a real exploration cost. See regime_shift_experiment for the payoff.",
        },
        "regime_shift_experiment": regime_shift,
    }
    with open(REPORTS_DIR / "bandit_eval_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"Saved plot -> {out_png}")


if __name__ == "__main__":
    main()
