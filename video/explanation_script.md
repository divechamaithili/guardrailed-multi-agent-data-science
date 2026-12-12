# Explanation video script

This project is a guardrailed multi-agent data-science system evaluated on Titanic survival.

The loader agent records provenance and removes post-outcome columns such as alive, boat, and body. The splitter creates a stratified development set and an untouched stratified holdout test set. Disjoint fingerprints and class proportions are saved in the manifest.

The modeling agent starts with a majority-class baseline. The candidate is a logistic-regression pipeline whose imputers, one-hot encoder, and scaler are fit only inside the pipeline. Selection is based on validation data, never on the holdout.

The evaluator reports accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, PR-AUC, and Brier score. The final verdict is GO only when the audit checks pass. The holdout result is shown once and no tuning follows it.

This is an educational run on a small historical dataset, so the results are not a deployment recommendation.
