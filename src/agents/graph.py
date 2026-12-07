"""LangGraph wiring for the COMPASS multi-agent pipeline.

    Intake -> MetaLearner -> Bandit -> CostLatency -> Optimizer -+-> Explainer -> END
                                                                  +-> Clarify   -> END

The Optimizer node decides which branch to take via a conditional edge based
on `needs_clarification` (set when task-type classification or top-pick
confidence is too low to trust blindly) -- a simple but genuine example of
agentic control flow rather than a fixed linear pipeline.
"""
from langgraph.graph import StateGraph, END

from src.agents.state import RouterState
from src.agents.intake_agent import intake_agent
from src.agents.meta_learner_agent import meta_learner_agent
from src.agents.bandit_agent import bandit_agent
from src.agents.cost_latency_agent import cost_latency_agent
from src.agents.optimizer_agent import optimizer_agent
from src.agents.explainer_agent import explainer_agent
from src.agents.clarify_agent import clarify_agent


def route_after_optimizer(state: RouterState) -> str:
    return "clarify" if state.get("needs_clarification") else "explain"


def build_graph():
    graph = StateGraph(RouterState)

    graph.add_node("intake", intake_agent)
    graph.add_node("meta_learner", meta_learner_agent)
    graph.add_node("bandit", bandit_agent)
    graph.add_node("cost_latency", cost_latency_agent)
    graph.add_node("optimizer", optimizer_agent)
    graph.add_node("explain", explainer_agent)
    graph.add_node("clarify", clarify_agent)

    graph.set_entry_point("intake")
    graph.add_edge("intake", "meta_learner")
    graph.add_edge("meta_learner", "bandit")
    graph.add_edge("bandit", "cost_latency")
    graph.add_edge("cost_latency", "optimizer")
    graph.add_conditional_edges(
        "optimizer", route_after_optimizer, {"explain": "explain", "clarify": "clarify"}
    )
    graph.add_edge("explain", END)
    graph.add_edge("clarify", END)

    return graph.compile()


_compiled_graph = None


def get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph


def recommend(
    raw_text: str,
    cost_weight: float = 0.34,
    latency_weight: float = 0.33,
    confidence_weight: float = 0.33,
    context_tokens: int | None = None,
    explore: bool = False,
) -> RouterState:
    graph = get_graph()
    initial_state: RouterState = {
        "raw_text": raw_text,
        "cost_weight": cost_weight,
        "latency_weight": latency_weight,
        "confidence_weight": confidence_weight,
        "context_tokens": context_tokens,
        "explore": explore,
    }
    return graph.invoke(initial_state)


if __name__ == "__main__":
    result = recommend(
        "Write a Python function that merges two sorted linked lists and explain the time complexity.",
        cost_weight=0.2, latency_weight=0.2, confidence_weight=0.6,
    )
    print("task_type:", result["task_type"], f"(conf={result['task_type_confidence']:.2f})")
    print("recommendation:", result["recommendation"])
    print("explanation:", result["explanation"])
    print("\ntop alternatives:")
    for row in result["top_alternatives"]:
        print(f"  {row['rank']}. {row['model_id']:<20} utility={row['utility']:.3f}")
