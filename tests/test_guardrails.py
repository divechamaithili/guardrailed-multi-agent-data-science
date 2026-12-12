import json
from pathlib import Path

def test_manifest_guardrails():
    p=Path("artifacts/run_manifest.json")
    assert p.exists()
    m=json.loads(p.read_text())
    assert m["split"]["disjoint"] is True
    assert m["test_used_for_selection"] is False
    assert m["pipeline"] == ["preprocess", "model"]

def test_all_metrics_present():
    m=json.loads(Path("artifacts/run_manifest.json").read_text())
    required={"accuracy","balanced_accuracy","precision","recall","f1","roc_auc","pr_auc","brier_score"}
    assert required <= set(m["honest_holdout"])
