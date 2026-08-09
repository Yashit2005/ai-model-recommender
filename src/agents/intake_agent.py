"""IntakeAgent: parses the raw task description into meta-features."""
from src.agents.state import RouterState
from src.features import TaskFeatureExtractor

_extractor: TaskFeatureExtractor | None = None


def _get_extractor() -> TaskFeatureExtractor:
    global _extractor
    if _extractor is None:
        _extractor = TaskFeatureExtractor()
    return _extractor


def intake_agent(state: RouterState) -> dict:
    features = _get_extractor().extract(state["raw_text"])
    return {
        "task_type": features.task_type,
        "task_type_confidence": features.task_type_confidence,
        "complexity": features.complexity,
        "est_prompt_tokens": features.est_prompt_tokens,
    }
