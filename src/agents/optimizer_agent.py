"""OptimizerAgent: applies the user's cost/latency/confidence weights to rank
candidates, and flags the request for clarification if the top pick's task-
type classification or predicted confidence is too shaky to trust blindly."""
import pandas as pd

from src.agents.state import RouterState
from src.optimizer import Weights, score_candidates

TASK_TYPE_CONFIDENCE_FLOOR = 0.45
TOP_PICK_CONFIDENCE_FLOOR = 0.50


def optimizer_agent(state: RouterState) -> dict:
    df = pd.DataFrame(state["candidates"])
    weights = Weights.normalized(
        cost=state["cost_weight"],
        latency=state["latency_weight"],
        confidence=state["confidence_weight"],
    )
    ranked = score_candidates(df, weights)

    warnings = []
    needs_clarification = False
    if state["task_type_confidence"] < TASK_TYPE_CONFIDENCE_FLOOR:
        warnings.append(
            f"Task-type classification confidence is low ({state['task_type_confidence']:.2f}); "
            "consider rephrasing the task description with more specific detail."
        )
        needs_clarification = True
    top_confidence = float(ranked.iloc[0]["confidence"])
    if top_confidence < TOP_PICK_CONFIDENCE_FLOOR:
        warnings.append(
            f"Even the top-ranked model has modest predicted confidence ({top_confidence:.2f}); "
            "treat the output as a draft and consider ensembling or human review."
        )
        needs_clarification = True

    return {
        "ranked": ranked.to_dict(orient="records"),
        "warnings": warnings,
        "needs_clarification": needs_clarification,
    }
