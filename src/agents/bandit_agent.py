"""BanditAgent: draws one Thompson-Sampling round per candidate model,
contextualized on task_type, warm-started by the meta-learner's priors.

A module-level router instance persists posteriors across requests within a
process (so the bandit genuinely "learns" as it's queried repeatedly) --
mirroring how a production routing service would keep long-lived posteriors
per task context rather than re-initializing on every call.
"""
import pandas as pd

from src.agents.state import RouterState
from src.bandit import ThompsonSamplingRouter
from src.agents.meta_learner_agent import MODEL_IDS

_router: ThompsonSamplingRouter | None = None


def get_router() -> ThompsonSamplingRouter:
    global _router
    if _router is None:
        _router = ThompsonSamplingRouter(MODEL_IDS)
    return _router


def bandit_agent(state: RouterState) -> dict:
    meta_df = pd.DataFrame(state["meta_predictions"])
    samples = get_router().sample_round(
        task_type=state["task_type"],
        meta_predictions=meta_df,
        est_tokens=state["est_prompt_tokens"],
    )
    return {"bandit_samples": samples}
