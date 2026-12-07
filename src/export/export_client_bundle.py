"""
Distills the trained Python artifacts (TF-IDF+LogisticRegression task-type
classifier, HistGradientBoosting meta-learner, model catalog, and output-token
curves) into a single JSON bundle that a dependency-free vanilla-JS app
(docs/app.js) can load and run entirely client-side -- no backend, so it works
as a static GitHub Pages site.

What gets exported:
  - classifier: raw TF-IDF vocabulary + idf weights + logistic-regression
    coefficients, so the *exact* trained classifier (not an approximation)
    can be re-evaluated in JS.
  - meta_predictions: precomputed MetaLearner.predict_all() output for every
    (task_type, model) pair across a 5-point complexity grid [0, 0.25, 0.5,
    0.75, 1.0], which the JS side linearly interpolates.
  - catalog: pricing/latency/provider/tier/context_window metadata per model.
  - output_multipliers: shared TASK_OUTPUT_MULT and TIER_OUTPUT_MULT tables.
"""
import json
from pathlib import Path

import joblib

from src.bandit import _beta_from_moments
from src.catalog import CATALOG_BY_ID, TASK_OUTPUT_MULT, TIER_OUTPUT_MULT
from src.features import CLASSIFIER_PATH, train_task_type_classifier
from src.meta_learner import MetaLearner

ROOT = Path(__file__).resolve().parent.parent.parent
DOCS_DATA_DIR = ROOT / "docs" / "data"
TASK_TYPES = [
    "code_generation", "summarization", "creative_writing", "math_reasoning",
    "qa_factual", "translation", "classification", "sentiment_analysis",
    "data_extraction", "conversational",
]
COMPLEXITY_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]
TOKEN_ESTIMATE_DEFAULT = 200


def export_classifier() -> dict:
    if not CLASSIFIER_PATH.exists():
        train_task_type_classifier(save=True)
    pipe = joblib.load(CLASSIFIER_PATH)
    tfidf = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]

    vocab = tfidf.vocabulary_
    idf = tfidf.idf_.tolist()
    return {
        "vocab": vocab,
        "idf": idf,
        "ngram_range": list(tfidf.ngram_range),
        "classes": clf.classes_.tolist(),
        "coef": clf.coef_.tolist(),
        "intercept": clf.intercept_.tolist(),
    }


def export_meta_predictions() -> list[dict]:
    ml = MetaLearner()
    model_ids = list(CATALOG_BY_ID.keys())
    rows = []
    for task_type in TASK_TYPES:
        for complexity in COMPLEXITY_GRID:
            preds = ml.predict_all(task_type, complexity, TOKEN_ESTIMATE_DEFAULT, model_ids)
            for _, r in preds.iterrows():
                uncert = max(float(r["prior_uncertainty"]), 0.02)
                alpha_q, beta_q = _beta_from_moments(float(r["pred_quality"]), uncert)
                alpha_c, beta_c = _beta_from_moments(float(r["pred_confidence"]), uncert)
                rows.append({
                    "task_type": task_type,
                    "complexity": complexity,
                    "model_id": r["model_id"],
                    "pred_quality": round(float(r["pred_quality"]), 4),
                    "pred_confidence": round(float(r["pred_confidence"]), 4),
                    "prior_uncertainty": round(uncert, 4),
                    "alpha_quality": round(alpha_q, 3),
                    "beta_quality": round(beta_q, 3),
                    "alpha_confidence": round(alpha_c, 3),
                    "beta_confidence": round(beta_c, 3),
                })
    return rows


def export_catalog() -> list[dict]:
    return list(CATALOG_BY_ID.values())


def main():
    DOCS_DATA_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "version": 2,
        "task_types": TASK_TYPES,
        "complexity_grid": COMPLEXITY_GRID,
        "output_multipliers": {
            "task": TASK_OUTPUT_MULT,
            "tier": TIER_OUTPUT_MULT,
        },
        "classifier": export_classifier(),
        "meta_predictions": export_meta_predictions(),
        "catalog": export_catalog(),
    }
    out_path = DOCS_DATA_DIR / "model_bundle.json"
    with open(out_path, "w") as f:
        json.dump(bundle, f)
    size_kb = out_path.stat().st_size / 1024
    print(f"Wrote client bundle -> {out_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
