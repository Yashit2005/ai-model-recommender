"""
Task feature extraction: turns a raw natural-language task description into
the meta-features the meta-learner and bandit router condition on.

Three signals are combined:
  1. task_type      -- predicted by a TF-IDF + Logistic Regression classifier
                        trained on data/task_prompts.csv with CV-tuned
                        regularization C for calibrated class probabilities.
  2. complexity      -- a hand-engineered heuristic in [0, 1] estimating how
                        hard the specific instance is (length, procedural/
                        reasoning cues, and technical jargon density).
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
from sklearn.metrics import accuracy_score, classification_report, f1_score, log_loss
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
CLASSIFIER_PATH = MODELS_DIR / "task_type_classifier.joblib"

MULTI_STEP_WORDS = re.compile(
    r"\b(step|steps|first|then|next|finally|prove|derive|multi-step|refactor|"
    r"optimi[sz]e|architecture|pipeline|edge case|edge cases|trade-?off|debug|benchmark|"
    r"migrate|compare|analy[sz]e|evaluate|synthesi[sz]e|verify|proof|constraint|constraints|"
    r"explain|implement|design|algorithm|schema|contract|whitepaper|multi-turn)\b",
    re.IGNORECASE,
)
JARGON_WORDS = re.compile(
    r"\b(asymptotic|regularization|homomorphic|eigenvalue|eigenvalues|thermodynamic|"
    r"compliance|jurisdiction|amortized|concurrency|concurrent|idempotent|"
    r"calibration|distributed|consensus|invariant|invariants|cryptographic|"
    r"differential|integral|stochastic|bayesian|latency|throughput|deadlock|"
    r"race condition|kubernetes|theorem|backpressure|quantization|complexity|"
    r"probability|recursion|dynamic programming|linked list|linked lists|time complexity|matrix|calculus)\b",
    re.IGNORECASE,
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
    length_score = min(1.0, n_words / 80)  # long prompts -> more complex
    multi_step_hits = len(MULTI_STEP_WORDS.findall(text))
    jargon_hits = len(JARGON_WORDS.findall(text))
    structure_score = min(1.0, (multi_step_hits * 0.25 + jargon_hits * 0.35))
    score = max(0.35 * length_score + 0.65 * structure_score, 0.70 * structure_score)
    return round(min(1.0, max(0.0, score)), 4)


def train_task_type_classifier(save: bool = True) -> dict:
    df = pd.read_csv(DATA_DIR / "task_prompts.csv")
    X_train, X_test, y_train, y_test = train_test_split(
        df["prompt"], df["task_type"], test_size=0.2, random_state=42, stratify=df["task_type"]
    )

    # Select regularization C via 5-fold stratified CV minimizing log-loss so
    # predicted probabilities are well-calibrated rather than over-confident.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_c = 2.0
    best_cv_score = -float("inf")
    for c_val in (0.5, 1.0, 2.0, 5.0):
        candidate = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000, C=c_val)),
        ])
        scores = cross_val_score(candidate, X_train, y_train, cv=cv, scoring="neg_log_loss")
        mean_score = float(scores.mean())
        if mean_score > best_cv_score:
            best_cv_score = mean_score
            best_c = c_val

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, C=best_c)),
    ])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    probs = pipe.predict_proba(X_test)
    metrics = {
        "best_c": best_c,
        "cv_log_loss": float(-best_cv_score),
        "test_log_loss": float(log_loss(y_test, probs, labels=pipe.classes_)),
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
    print(
        f"Task-type classifier (C={m['best_c']}): "
        f"accuracy={m['accuracy']:.4f}  macro_f1={m['macro_f1']:.4f}  "
        f"log_loss={m['test_log_loss']:.4f}"
    )

    extractor = TaskFeatureExtractor()
    demo = extractor.extract(
        "Write a Python function that merges two sorted arrays, then prove its time complexity."
    )
    print(demo)
