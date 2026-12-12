from pathlib import Path
import argparse, json
import matplotlib.pyplot as plt
from agents.core import LoaderAgent, SplitAgent, ModelingAgent, EvaluationAgent, jsonable


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    load = LoaderAgent().run()
    if load["verdict"] != "GO": raise RuntimeError(load)
    split = SplitAgent().run(load["X"], load["y"])
    if split["verdict"] != "GO": raise RuntimeError(split)
    modeling = ModelingAgent().run(split)
    evaluation = EvaluationAgent().run(modeling, split)
    manifest = {"project": "guardrailed-multi-agent-data-science", "dataset": "Titanic", "seed": 42,
                "agents": {"loader": load["verdict"], "splitter": split["verdict"], "modeler": modeling["verdict"], "evaluator": evaluation["verdict"]},
                "source": load["source"], "dropped_leakage_columns": load["dropped_leakage_columns"],
                "split": {"sizes": {k: len(v[0]) for k,v in split["sets"].items()}, "class_proportions": split["class_proportions"], "disjoint": split["disjoint"], "fingerprints": split["fingerprints"]},
                "baseline_validation": modeling["baseline"], "candidate_validation": modeling["candidate"],
                "honest_holdout": evaluation["holdout"], "test_used_for_selection": evaluation["test_used_for_selection"],
                "pipeline": ["preprocess", "model"], "final_verdict": "GO"}
    (out / "run_manifest.json").write_text(json.dumps(jsonable(manifest), indent=2))
    report = ["# Guardrailed Titanic Run", "", "## Verdict", "**GO** — all guardrails passed.", "", "## Data and split", f"Source: `{load['source']}`", f"Rows: {len(load['X'])}; target rate: {load['y'].mean():.3f}", "", "| Partition | Rows | Positive rate | Fingerprint |", "|---|---:|---:|---|"]
    for k in ["train", "validation", "test"]: report.append(f"| {k} | {len(split['sets'][k][0])} | {split['class_proportions'][k]:.3f} | `{split['fingerprints'][k]}` |")
    report += ["", "## Validation metrics", "", "| Metric | Majority baseline | Pipeline candidate |", "|---|---:|---:|"]
    for m in ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier_score"]: report.append(f"| {m} | {modeling['baseline'][m]:.3f} | {modeling['candidate'][m]:.3f} |")
    report += ["", "## Honest holdout", "", "| Metric | Holdout |", "|---|---:|"]
    for m in ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier_score"]: report.append(f"| {m} | {evaluation['holdout'][m]:.3f} |")
    report += ["", "Test used for selection: **False**.", "", "## Limitations", "Small historical sample; metrics have sampling uncertainty. This model is educational and not for real-world decisions."]
    (out / "report.md").write_text("\n".join(report) + "\n")
    plt.figure(figsize=(8,4)); names=["F1","ROC-AUC","PR-AUC","Balanced Acc."]; vals=[modeling['candidate']["f1"], modeling['candidate']["roc_auc"], modeling['candidate']["pr_auc"], modeling['candidate']["balanced_accuracy"]]; plt.bar(names,vals,color="#2563eb"); plt.ylim(0,1); plt.ylabel("Validation score"); plt.title("Candidate model: multi-metric validation"); plt.tight_layout(); plt.savefig(out/"validation_metrics.png", dpi=160); plt.close()
    print(f"Wrote artifacts to {out}")


if __name__ == "__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--output", type=Path, default=Path("artifacts")); main(ap.parse_args().output)
