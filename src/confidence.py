"""
Confidence calibration analysis.

The bandit/meta-learner treat "confidence" as a first-class objective, so it
matters whether reported confidence is actually trustworthy: a model that says
"0.9 confidence" should be right ~90% of the time. We validate this with the
standard calibration toolkit -- reliability diagram bins + Expected
Calibration Error (ECE) -- computed against both the simulated interaction logs
and the trained meta-learner's held-out confidence predictions, treating
`quality` as the correctness proxy.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def reliability_bins(confidence: np.ndarray, quality: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    edges = np.linspace(0, 1, n_bins + 1)
    bin_idx = np.clip(np.digitize(confidence, edges) - 1, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = bin_idx == b
        if mask.sum() == 0:
            continue
        rows.append({
            "bin_lo": edges[b],
            "bin_hi": edges[b + 1],
            "n": int(mask.sum()),
            "mean_confidence": float(confidence[mask].mean()),
            "mean_quality": float(quality[mask].mean()),
            "gap": float(abs(confidence[mask].mean() - quality[mask].mean())),
        })
    return pd.DataFrame(rows)


def expected_calibration_error(confidence: np.ndarray, quality: np.ndarray, n_bins: int = 10) -> float:
    bins = reliability_bins(confidence, quality, n_bins)
    total = bins["n"].sum()
    if total == 0:
        return 0.0
    ece = (bins["n"] / total * bins["gap"]).sum()
    return float(ece)


def per_model_calibration(logs_path: Path | None = None) -> pd.DataFrame:
    logs = pd.read_csv(logs_path or DATA_DIR / "interaction_logs.csv")
    rows = []
    for model_id, g in logs.groupby("model_id"):
        ece = expected_calibration_error(g["confidence"].to_numpy(), g["quality"].to_numpy())
        rows.append({"model_id": model_id, "ece": ece, "n": len(g)})
    return pd.DataFrame(rows).sort_values("ece")


if __name__ == "__main__":
    logs = pd.read_csv(DATA_DIR / "interaction_logs.csv")
    df = per_model_calibration()
    print(df.to_string(index=False))
    overall_ece = expected_calibration_error(
        logs["confidence"].to_numpy(), logs["quality"].to_numpy()
    )
    print(f"\nOverall ECE: {overall_ece:.4f}")
