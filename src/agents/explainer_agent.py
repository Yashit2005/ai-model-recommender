"""ExplainerAgent: turns the ranked candidate table into a human-readable
recommendation + trade-off explanation."""
import pandas as pd

from src.agents.state import RouterState
from src.optimizer import Weights, explain_choice


def explainer_agent(state: RouterState) -> dict:
    ranked = pd.DataFrame(state["ranked"])
    weights = Weights.normalized(
        cost=state["cost_weight"], latency=state["latency_weight"], confidence=state["confidence_weight"]
    )
    explanation = explain_choice(ranked, weights)
    if state.get("warnings"):
        explanation += " Note: " + " ".join(state["warnings"])

    return {
        "explanation": explanation,
        "recommendation": ranked.iloc[0]["model_id"],
        "top_alternatives": ranked.head(4).to_dict(orient="records"),
    }
