from src.meta_learner import MetaLearner, train
from src.bandit import CATALOG_BY_ID


def test_training_metrics_meet_minimum_bar():
    metrics = train(save=False)
    assert metrics["quality"]["r2"] > 0.6
    assert metrics["confidence"]["r2"] > 0.5


def test_predict_all_returns_row_per_model_and_valid_ranges():
    ml = MetaLearner()
    model_ids = list(CATALOG_BY_ID.keys())
    preds = ml.predict_all("code_generation", complexity=0.5, est_prompt_tokens=200, model_ids=model_ids)
    assert len(preds) == len(model_ids)
    assert (preds["pred_quality"].between(0, 1)).all()
    assert (preds["pred_confidence"].between(0, 1)).all()


def test_higher_complexity_lowers_predicted_quality_on_average():
    ml = MetaLearner()
    model_ids = list(CATALOG_BY_ID.keys())
    easy = ml.predict_all("math_reasoning", complexity=0.1, est_prompt_tokens=150, model_ids=model_ids)
    hard = ml.predict_all("math_reasoning", complexity=0.9, est_prompt_tokens=150, model_ids=model_ids)
    assert easy["pred_quality"].mean() > hard["pred_quality"].mean()
