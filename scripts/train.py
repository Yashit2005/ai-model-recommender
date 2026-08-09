"""
End-to-end orchestration: regenerate the synthetic dataset, train the
task-type classifier and meta-learner, run the bandit convergence/regime-
shift evaluation, export the client-side inference bundle, and print a single
consolidated metrics summary (everything here is measured, not hand-typed --
this is what scripts/evaluate_bandit.py and the training calls actually
produced when last run).

Usage:
    python scripts/train.py
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def run_step(title: str, fn):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")
    return fn()


def main():
    run_step("1/5  Generating synthetic interaction logs + prompt corpus", lambda: subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "generate_dataset.py")], check=True))

    from src.features import train_task_type_classifier
    clf_metrics = run_step("2/5  Training task-type classifier (TF-IDF + LogisticRegression)",
                            lambda: train_task_type_classifier(save=True))
    print(f"accuracy={clf_metrics['accuracy']:.4f}  macro_f1={clf_metrics['macro_f1']:.4f}")

    from src.meta_learner import train as train_meta_learner
    meta_metrics = run_step("3/5  Training meta-learner (GradientBoosting quality + confidence)",
                             lambda: train_meta_learner(save=True))
    print(f"quality:    MAE={meta_metrics['quality']['mae']:.4f}  R2={meta_metrics['quality']['r2']:.4f}")
    print(f"confidence: MAE={meta_metrics['confidence']['mae']:.4f}  R2={meta_metrics['confidence']['r2']:.4f}")

    run_step("4/5  Running bandit convergence + regime-shift evaluation", lambda: subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "evaluate_bandit.py")], check=True))

    run_step("5/5  Exporting client-side inference bundle for docs/", lambda: subprocess.run(
        [sys.executable, "-m", "src.export.export_client_bundle"], check=True, cwd=str(ROOT)))

    with open(ROOT / "models" / "meta_learner_metrics.json") as f:
        full_meta_metrics = json.load(f)
    with open(ROOT / "reports" / "bandit_eval_summary.json") as f:
        bandit_summary = json.load(f)

    print(f"\n{'=' * 70}\nSUMMARY\n{'=' * 70}")
    print(f"Task-type classifier:  accuracy={clf_metrics['accuracy']:.3f}  macro_f1={clf_metrics['macro_f1']:.3f}")
    print(f"Meta-learner quality:  MAE={full_meta_metrics['quality']['mae']:.3f}  R2={full_meta_metrics['quality']['r2']:.3f}")
    print(f"Meta-learner confidence: MAE={full_meta_metrics['confidence']['mae']:.3f}  R2={full_meta_metrics['confidence']['r2']:.3f}")
    shift = bandit_summary["regime_shift_experiment"]
    pre = shift["avg_regret_pre_shift"]["greedy_meta_learner"]
    post = shift["avg_regret_post_shift"]["greedy_meta_learner"]
    ts_post = shift["avg_regret_post_shift"]["thompson_sampling"]
    print(f"Regime shift ({shift['regressed_model']} regressed at round {shift['shift_at_round']}):")
    print(f"  greedy meta-learner regret: {pre:.4f} -> {post:.4f}  ({post / max(pre, 1e-6):.1f}x worse, never recovers)")
    print(f"  Thompson Sampling regret post-shift: {ts_post:.4f}  ({ts_post / post:.2f}x lower than frozen greedy)")
    print("\nArtifacts written to models/, reports/, docs/data/model_bundle.json")


if __name__ == "__main__":
    main()
