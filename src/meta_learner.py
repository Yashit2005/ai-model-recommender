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
model-tier structure it was trained on.

Two gradient-boosted regressors are trained (quality, confidence) over shared
tabular features: task_type (one-hot), complexity, log(prompt_tokens), and
model_id (one-hot) -- a single joint model rather than one-model-per-LLM, so it
can share statistical strength across models of similar tier/provider.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
QUALITY_MODEL_PATH = MODELS_DIR / "meta_learner_quality.joblib"
CONFIDENCE_MODEL_PATH = MODELS_DIR / "meta_learner_confidence.joblib"
METRICS_PATH = MODELS_DIR / "meta_learner_metrics.json"

FEATURE_COLS = ["task_type", "model_id", "complexity", "log_prompt_tokens"]
CATEGORICAL = ["task_type", "model_id"]
NUMERIC = ["complexity", "log_prompt_tokens"]


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["log_prompt_tokens"] = np.log1p(df["prompt_tokens"])
    return df


def _build_pipeline() -> Pipeline:
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", "passthrough", NUMERIC),
    ])
    reg = GradientBoostingRegressor(
        n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.9, random_state=42
    )
    return Pipeline([("pre", pre), ("reg", reg)])


def train(save: bool = True) -> dict:
    logs = pd.read_csv(DATA_DIR / "interaction_logs.csv")
    logs = _prep(logs)

    train_df, test_df = train_test_split(
        logs, test_size=0.2, random_state=42, stratify=logs["task_type"]
    )

    metrics = {}
    models = {}
    for target in ["quality", "confidence"]:
        pipe = _build_pipeline()
        pipe.fit(train_df[FEATURE_COLS], train_df[target])
        preds = pipe.predict(test_df[FEATURE_COLS])
        metrics[target] = {
            "mae": float(mean_absolute_error(test_df[target], preds)),
            "r2": float(r2_score(test_df[target], preds)),
        }
        models[target] = pipe

    # residual std per model_id -- used as the informative prior's uncertainty
    # (models the meta-learner is less certain about get wider Beta priors,
    # so the bandit explores them more readily online).
    test_df = test_df.copy()
    test_df["quality_pred"] = models["quality"].predict(test_df[FEATURE_COLS])
    resid_std = (
        (test_df["quality"] - test_df["quality_pred"]).abs()
        .groupby(test_df["model_id"]).mean()
        .to_dict()
    )
    metrics["residual_abs_error_by_model"] = {k: float(v) for k, v in resid_std.items()}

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

    def predict_all(self, task_type: str, complexity: float, est_prompt_tokens: int, model_ids: list[str]) -> pd.DataFrame:
        rows = pd.DataFrame({
            "task_type": [task_type] * len(model_ids),
            "model_id": model_ids,
            "complexity": [complexity] * len(model_ids),
            "log_prompt_tokens": [np.log1p(est_prompt_tokens)] * len(model_ids),
        })
        quality_pred = self.quality_model.predict(rows[FEATURE_COLS])
        confidence_pred = self.confidence_model.predict(rows[FEATURE_COLS])
        prior_uncertainty = np.array([
            self.metrics["residual_abs_error_by_model"].get(m, 0.08) for m in model_ids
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
    print(f"quality  -> MAE={m['quality']['mae']:.4f}  R2={m['quality']['r2']:.4f}")
    print(f"confidence -> MAE={m['confidence']['mae']:.4f}  R2={m['confidence']['r2']:.4f}")

    with open(DATA_DIR / "models_catalog.json") as f:
        catalog = json.load(f)
    model_ids = [mm["id"] for mm in catalog["models"]]

    ml = MetaLearner()
    preds = ml.predict_all("code_generation", complexity=0.7, est_prompt_tokens=200, model_ids=model_ids)
    print(preds.sort_values("pred_quality", ascending=False).to_string(index=False))
