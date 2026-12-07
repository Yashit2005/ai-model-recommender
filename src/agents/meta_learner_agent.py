"""MetaLearnerAgent: predicts expected (quality, confidence) per candidate
model for this task, used to warm-start the bandit's Bayesian priors."""
from src.agents.state import RouterState
from src.bandit import CATALOG_BY_ID
from src.meta_learner import MetaLearner

_meta_learner: MetaLearner | None = None
MODEL_IDS = list(CATALOG_BY_ID.keys())


def _get_meta_learner() -> MetaLearner:
    global _meta_learner
    if _meta_learner is None:
        _meta_learner = MetaLearner()
    return _meta_learner


def meta_learner_agent(state: RouterState) -> dict:
    est_tokens = state.get("context_tokens") or state["est_prompt_tokens"]
    preds = _get_meta_learner().predict_all(
        task_type=state["task_type"],
        complexity=state["complexity"],
        est_prompt_tokens=est_tokens,
        model_ids=MODEL_IDS,
    )
    return {"meta_predictions": preds.to_dict(orient="records")}
