# Guardrailed Multi-Agent Data Science

An end-to-end, reproducible Titanic survival classification project built as a small multi-agent system. The agents have explicit contracts and produce inspectable artifacts rather than optimizing for a single flattering score.

## What this demonstrates

- Data loading and schema checks
- Exploratory profiling on training data only
- A stratified train/validation split plus an untouched stratified holdout test set
- All learned preprocessing inside `sklearn.Pipeline` / `ColumnTransformer`
- A majority-class baseline and a regularized logistic-regression model
- Multi-metric evaluation: accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, PR-AUC, and Brier score
- Leakage probes and an honest final holdout evaluation
- JSON/CSV/PNG/HTML artifacts for every stage

## Run

```bash
python -m pip install -r requirements.txt
python run_pipeline.py --output artifacts
```

The run downloads the public seaborn Titanic dataset, with a deterministic local fallback if the network is unavailable. The main report is `artifacts/report.md`; the machine-readable audit is `artifacts/run_manifest.json`.

## Guardrails

The test set is split before any fitting and is never used for model selection. Imputation, one-hot encoding, and scaling are fit only within the training folds through a pipeline. Threshold selection is performed on validation data only. If an agent detects a failed guardrail, the orchestrator emits `FIX_FIRST` and does not claim a production-ready result.

## Project map

| Path | Purpose |
|---|---|
| `skills/` | Reusable SKILL.md decision contracts |
| `agents/` | Specialized deterministic agents |
| `run_pipeline.py` | Multi-agent orchestrator |
| `artifacts/` | Generated outputs after a run |
| `video/` | Captioned explanation video and script |
| `tests/` | Guardrail and smoke tests |

## Video

`video/explanation.mp4` is a short captioned walkthrough generated from the run artifacts. `video/explanation_script.md` contains the narration/script for a human-recorded version.

## Limitations

This is an educational demonstration, not a deployment recommendation. Titanic is a small historical dataset; the holdout interval is uncertain and the model should not be used for real decisions.
