"""
Meta-learner: the "learning to learn" core of COMPASS.

Classic algorithm-selection framing (Rice, 1976 / AutoFolio-style meta-learning):
instead of trying every LLM on every task (expensive, slow), learn a function

    f(task_meta_features, candidate_model) -> (expected_quality, expected_confidence)

from a corpus of historical (task, model) -> outcome records. At inference time
this function is evaluated once per candidate model (cheap) and used to
*warm-start* the Bayesian bandit's posteriors (src/bandit.py) so the router
makes a well-informed choice even for a task type/model pairing it has never
directly observed online -- the meta-learner generalizes across the task-type x
model-tier x provider structure it was trained on.

Two histogram gradient-boosted regressors (HistGradientBoostingRegressor) are
trained (quality, confidence) using GroupShuffleSplit by task_id (preventing
task-level data leakage across train/test) over joint categorical and numeric
meta-features: task_type, model_id, tier, provider, complexity, and
log(prompt_tokens).
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from src.catalog import CATALOG_BY_ID, DATA_DIR
from src.confidence import expected_calibration_error

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
QUALITY_MODEL_PATH = MODELS_DIR / "meta_learner_quality.joblib"
CONFIDENCE_MODEL_PATH = MODELS_DIR / "meta_learner_confidence.joblib"
METRICS_PATH = MODELS_DIR / "meta_learner_metrics.json"

CATEGORICAL = ["task_type", "model_id", "tier", "provider"]
NUMERIC = ["complexity", "log_prompt_tokens"]
FEATURE_COLS = CATEGORICAL + NUMERIC


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["log_prompt_tokens"] = np.log1p(df["prompt_tokens"])
    if "tier" not in df.columns:
        df["tier"] = df["model_id"].map(
            lambda m: CATALOG_BY_ID.get(m, {}).get("tier", "flagship")
        )
    if "provider" not in df.columns:
        df["provider"] = df["model_id"].map(
            lambda m: CATALOG_BY_ID.get(m, {}).get("provider", "unknown")
        )
    return df


def _build_pipeline() -> Pipeline:
    pre = ColumnTransformer([
        (
            "cat",
            OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
            CATEGORICAL,
        ),
        ("num", "passthrough", NUMERIC),
    ])
    reg = HistGradientBoostingRegressor(
        max_iter=500,
        max_leaf_nodes=31,
        learning_rate=0.04,
        min_samples_leaf=20,
        l2_regularization=0.1,
        early_stopping=True,
        n_iter_no_change=20,
        categorical_features=list(range(len(CATEGORICAL))),
        random_state=42,
    )
    return Pipeline([("pre", pre), ("reg", reg)])


def train(save: bool = True) -> dict:
    logs = pd.read_csv(DATA_DIR / "interaction_logs.csv")
    logs = _prep(logs)

    # Group by task_id so all candidate-model rows for a given task stay in
    # either train or test (prevents task-level leakage).
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(logs, groups=logs["task_id"]))
    train_df = logs.iloc[train_idx].copy()
    test_df = logs.iloc[test_idx].copy()

    metrics = {}
    models = {}
    for target in ["quality", "confidence"]:
        pipe = _build_pipeline()
        pipe.fit(train_df[FEATURE_COLS], train_df[target])
        preds = pipe.predict(test_df[FEATURE_COLS])
        metrics[target] = {
            "mae": float(mean_absolute_error(test_df[target], preds)),
            "r2": float(r2_score(test_df[target], preds)),
            "n_iter": int(pipe.named_steps["reg"].n_iter_),
        }
        models[target] = pipe

    # Residual error estimates on held-out tasks -- used as the informative
    # prior's uncertainty (both per-model and per-(task_type, model_id)).
    test_df["quality_pred"] = models["quality"].predict(test_df[FEATURE_COLS])
    test_df["confidence_pred"] = models["confidence"].predict(test_df[FEATURE_COLS])
    metrics["confidence_calibration_ece"] = expected_calibration_error(
        np.clip(test_df["confidence_pred"].to_numpy(), 0.01, 0.99),
        test_df["quality"].to_numpy(),
    )

    abs_err = (test_df["quality"] - test_df["quality_pred"]).abs()
    resid_by_model = abs_err.groupby(test_df["model_id"]).mean().to_dict()
    metrics["residual_abs_error_by_model"] = {k: float(v) for k, v in resid_by_model.items()}

    resid_std_task_model = (
        (test_df["quality"] - test_df["quality_pred"])
        .groupby([test_df["task_type"], test_df["model_id"]])
        .std()
        .fillna(0.035)
        .to_dict()
    )
    metrics["residual_std_by_task_model"] = {
        f"{tt}|{mid}": float(val) for (tt, mid), val in resid_std_task_model.items()
    }

    if save:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(models["quality"], QUALITY_MODEL_PATH)
        joblib.dump(models["confidence"], CONFIDENCE_MODEL_PATH)
        with open(METRICS_PATH, "w") as f:
            json.dump(metrics, f, indent=2)

    return metrics


class MetaLearner:
    """Loads trained regressors and predicts (quality, confidence) for every
    candidate model given a task's meta-features."""

    def __init__(self):
        if not QUALITY_MODEL_PATH.exists() or not CONFIDENCE_MODEL_PATH.exists():
            train(save=True)
        self.quality_model = joblib.load(QUALITY_MODEL_PATH)
        self.confidence_model = joblib.load(CONFIDENCE_MODEL_PATH)
        with open(METRICS_PATH) as f:
            self.metrics = json.load(f)

    def predict_all(
        self,
        task_type: str,
        complexity: float,
        est_prompt_tokens: int,
        model_ids: list[str],
    ) -> pd.DataFrame:
        rows = pd.DataFrame({
            "task_type": [task_type] * len(model_ids),
            "model_id": model_ids,
            "tier": [CATALOG_BY_ID.get(m, {}).get("tier", "flagship") for m in model_ids],
            "provider": [CATALOG_BY_ID.get(m, {}).get("provider", "unknown") for m in model_ids],
            "complexity": [complexity] * len(model_ids),
            "log_prompt_tokens": [np.log1p(est_prompt_tokens)] * len(model_ids),
        })
        quality_pred = self.quality_model.predict(rows[FEATURE_COLS])
        confidence_pred = self.confidence_model.predict(rows[FEATURE_COLS])

        by_task_model = self.metrics.get("residual_std_by_task_model", {})
        by_model = self.metrics.get("residual_abs_error_by_model", {})
        prior_uncertainty = np.array([
            by_task_model.get(f"{task_type}|{m}", by_model.get(m, 0.06))
            for m in model_ids
        ])
        out = pd.DataFrame({
            "model_id": model_ids,
            "pred_quality": np.clip(quality_pred, 0.01, 0.99),
            "pred_confidence": np.clip(confidence_pred, 0.01, 0.99),
            "prior_uncertainty": prior_uncertainty,
        })
        return out


if __name__ == "__main__":
    m = train(save=True)
    print(f"quality    -> MAE={m['quality']['mae']:.4f}  R2={m['quality']['r2']:.4f}  iters={m['quality']['n_iter']}")
    print(f"confidence -> MAE={m['confidence']['mae']:.4f}  R2={m['confidence']['r2']:.4f}  iters={m['confidence']['n_iter']}")
    print(f"meta-learner ECE={m['confidence_calibration_ece']:.4f}")

    model_ids = list(CATALOG_BY_ID.keys())
    ml = MetaLearner()
    preds = ml.predict_all("code_generation", complexity=0.7, est_prompt_tokens=200, model_ids=model_ids)
    print(preds.sort_values("pred_quality", ascending=False).to_string(index=False))
