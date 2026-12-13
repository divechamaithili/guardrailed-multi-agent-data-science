# Explanation Video Script

## 0:00–0:20 — Opening

This project is a guardrailed multi-agent data-science system evaluated on Titanic survival. The goal is not just to get a high score; it is to produce a result that is reproducible and resistant to data leakage.

## 0:20–0:50 — Data and leakage control

The loader agent records the public dataset source and removes post-outcome columns such as alive, boat, and body. These fields reveal the answer after the event and would make evaluation dishonest.

## 0:50–1:20 — Splitting agent

The splitter creates a stratified training set, validation set, and untouched stratified holdout test set. The row fingerprints and class proportions are saved. The workflow asserts that all three partitions are disjoint.

## 1:20–1:55 — Modeling agent

The modeling agent starts with a majority-class baseline. The candidate is a logistic-regression pipeline. Imputation, one-hot encoding, and scaling are all inside the pipeline, so they are fitted only on training data. Model selection uses validation data and never uses the holdout.

## 1:55–2:30 — Evaluation agent

The evaluator reports accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, PR-AUC, Brier score, and a confusion matrix. The final holdout is evaluated once after selection. The manifest explicitly records that the test set was not used for selection.

## 2:30–2:55 — Results

The honest holdout accuracy is 0.827 and ROC-AUC is 0.855. F1 is 0.770 and the Brier score is 0.136. These metrics are reported together because no single metric tells the whole story.

## 2:55–3:10 — Closing

The final verdict is GO because the split, pipeline, baseline, metric, and holdout checks passed. This is an educational run on a small historical dataset, so it is not a deployment recommendation. All code, skill contracts, artifacts, and the audit manifest are included in the repository.
