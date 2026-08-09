"""
Task feature extraction: turns a raw natural-language task description into
the meta-features the meta-learner and bandit router condition on.

Three signals are combined:
  1. task_type      -- predicted by a TF-IDF + Logistic Regression classifier
                        trained on data/task_prompts.csv (a genuine trained
                        text classifier, not a keyword lookup).
  2. complexity      -- a hand-engineered heuristic in [0, 1] estimating how
                        hard the specific instance is (length, nesting/step
                        language, domain-specific jargon density).
  3. est_tokens      -- a cheap token-count estimate (chars / 4, OpenAI's
                        public rule of thumb) used for cost/latency projection.
"""
import re
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
CLASSIFIER_PATH = MODELS_DIR / "task_type_classifier.joblib"

MULTI_STEP_WORDS = re.compile(
    r"\b(step|steps|first|then|next|finally|prove|derive|multi-step|refactor|"
    r"optimi[sz]e|architecture|pipeline|edge case|trade-?off)\b", re.IGNORECASE
)
JARGON_WORDS = re.compile(
    r"\b(asymptotic|regularization|homomorphic|eigenvalue|thermodynamic|"
    r"compliance|jurisdiction|amortized|concurrency|idempotent|calibration)\b",
    re.IGNORECASE
)


@dataclass
class TaskFeatures:
    task_type: str
    task_type_confidence: float
    complexity: float
    est_prompt_tokens: int
    raw_text: str


def estimate_tokens(text: str) -> int:
    # Rule-of-thumb approximation (~4 chars/token for English text), the same
    # heuristic OpenAI publishes for quick client-side estimates.
    return max(1, round(len(text) / 4))


def estimate_complexity(text: str) -> float:
    """Heuristic complexity score in [0, 1] from surface-level cues:
    length, multi-step/procedural language, and domain jargon density."""
    n_words = max(1, len(text.split()))
    length_score = min(1.0, n_words / 120)  # long prompts -> more complex
    multi_step_hits = len(MULTI_STEP_WORDS.findall(text))
    jargon_hits = len(JARGON_WORDS.findall(text))
    structure_score = min(1.0, (multi_step_hits * 0.25 + jargon_hits * 0.35))
    score = 0.55 * length_score + 0.45 * structure_score
    return round(min(1.0, max(0.0, score)), 4)


def train_task_type_classifier(save: bool = True) -> dict:
    df = pd.read_csv(DATA_DIR / "task_prompts.csv")
    X_train, X_test, y_train, y_test = train_test_split(
        df["prompt"], df["task_type"], test_size=0.2, random_state=42, stratify=df["task_type"]
    )
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, C=5.0)),
    ])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, preds),
        "macro_f1": f1_score(y_test, preds, average="macro"),
        "report": classification_report(y_test, preds, output_dict=True),
    }
    if save:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipe, CLASSIFIER_PATH)
    return metrics


class TaskFeatureExtractor:
    def __init__(self):
        if not CLASSIFIER_PATH.exists():
            train_task_type_classifier(save=True)
        self.classifier: Pipeline = joblib.load(CLASSIFIER_PATH)

    def extract(self, text: str) -> TaskFeatures:
        proba = self.classifier.predict_proba([text])[0]
        classes = self.classifier.classes_
        best_idx = proba.argmax()
        return TaskFeatures(
            task_type=str(classes[best_idx]),
            task_type_confidence=float(proba[best_idx]),
            complexity=estimate_complexity(text),
            est_prompt_tokens=estimate_tokens(text),
            raw_text=text,
        )


if __name__ == "__main__":
    m = train_task_type_classifier(save=True)
    print(f"Task-type classifier: accuracy={m['accuracy']:.4f}  macro_f1={m['macro_f1']:.4f}")

    extractor = TaskFeatureExtractor()
    demo = extractor.extract(
        "Write a Python function that merges two sorted arrays, then prove its time complexity."
    )
    print(demo)
