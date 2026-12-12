# Honest Evaluation Skill

## Contract

Evaluate baseline and selected candidate on multiple metrics, including a discrimination metric and a calibration-sensitive metric. Report validation and final holdout results separately. Do not tune after seeing holdout results. Include uncertainty caveats and a `GO`, `FIX_FIRST`, or `STOP` verdict.

## Required evidence

- accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, PR-AUC, Brier score
- confusion matrix
- validation-versus-holdout comparison
- explicit test lock status
