"""ClarifyAgent: reached instead of ExplainerAgent when the optimizer flags
low task-type classification confidence or low top-pick confidence. Still
surfaces a tentative recommendation (useful degrade, not a dead end) but
leads with the caveat so the user knows to double check it."""
import pandas as pd

from src.agents.state import RouterState
from src.optimizer import Weights, explain_choice


def clarify_agent(state: RouterState) -> dict:
    ranked = pd.DataFrame(state["ranked"])
    weights = Weights.normalized(
        cost=state["cost_weight"], latency=state["latency_weight"], confidence=state["confidence_weight"]
    )
    tentative = explain_choice(ranked, weights)
    caveats = " ".join(state.get("warnings", []))
    explanation = (
        f"Low-confidence routing -- {caveats} "
        f"Tentative pick based on current evidence: {tentative}"
    )
    return {
        "explanation": explanation,
        "recommendation": ranked.iloc[0]["model_id"],
        "top_alternatives": ranked.head(4).to_dict(orient="records"),
    }
