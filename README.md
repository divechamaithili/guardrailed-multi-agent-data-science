# Guardrailed Multi-Agent Data Science

An end-to-end, reproducible Titanic survival classification project built as a small multi-agent system. Each agent has an explicit decision contract and produces inspectable artifacts instead of optimizing for a single flattering score.

[Open the standalone Google Colab notebook](Guardrailed_Multi_Agent_Data_Science_Colab.ipynb)

## What this demonstrates

- Data loading and schema checks
- Exploratory profiling on training data only
- A stratified train/validation split plus an untouched stratified holdout test set
- All learned preprocessing inside `sklearn.Pipeline` / `ColumnTransformer`
- A majority-class baseline and a regularized logistic-regression model
- Multi-metric evaluation: accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, PR-AUC, and Brier score
- Leakage probes and an honest final holdout evaluation
- JSON/CSV/PNG/HTML artifacts for every stage

## Results from the committed run

The selected logistic-regression pipeline was evaluated once on an untouched holdout. The reported holdout results are accuracy **0.827**, balanced accuracy **0.813**, F1 **0.770**, ROC-AUC **0.855**, PR-AUC **0.814**, and Brier score **0.136**. These numbers are educational results on a small historical dataset, not a deployment recommendation.

## Run

```bash
python -m pip install -r requirements.txt
python run_pipeline.py --output artifacts
```

The run downloads the public seaborn Titanic dataset, with a deterministic local fallback if the network is unavailable. The main report is `artifacts/report.md`; the machine-readable audit is `artifacts/run_manifest.json`.

To run the automated smoke checks after installing dependencies:

```bash
python -m pytest -q
```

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

## Video and presentation

`video/explanation.mp4` is a short captioned walkthrough generated from the run artifacts. `video/explanation_script.md` contains a timestamped narration script for a human-recorded version.

## Reproducibility checklist

- Fixed seed: `42`
- Target: `survived`
- Holdout created before fitting any transformer or model
- Train, validation, and test row fingerprints saved in the manifest
- Post-outcome columns `alive`, `boat`, and `body` excluded
- Preprocessing fit only inside `Pipeline` / `ColumnTransformer`
- Test labels never used for model selection
- Baseline and candidate compared on eight metrics

## Limitations

This is an educational demonstration, not a deployment recommendation. Titanic is a small historical dataset; the holdout interval is uncertain and the model should not be used for real decisions.
