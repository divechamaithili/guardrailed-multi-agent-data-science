# Guardrailed Titanic Run

## Verdict
**GO** — all guardrails passed.

## Data and split
Source: `https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv`
Rows: 891; target rate: 0.384

| Partition | Rows | Positive rate | Fingerprint |
|---|---:|---:|---|
| train | 534 | 0.384 | `849439d18eb53e39` |
| validation | 178 | 0.382 | `2fa4cfa7944d0cb4` |
| test | 179 | 0.385 | `fe110e2ab2da89cd` |

## Validation metrics

| Metric | Majority baseline | Pipeline candidate |
|---|---:|---:|
| accuracy | 0.618 | 0.826 |
| balanced_accuracy | 0.500 | 0.820 |
| precision | 0.000 | 0.761 |
| recall | 0.000 | 0.794 |
| f1 | 0.000 | 0.777 |
| roc_auc | 0.500 | 0.884 |
| pr_auc | 0.382 | 0.857 |
| brier_score | 0.382 | 0.129 |

## Honest holdout

| Metric | Holdout |
|---|---:|
| accuracy | 0.827 |
| balanced_accuracy | 0.813 |
| precision | 0.788 |
| recall | 0.754 |
| f1 | 0.770 |
| roc_auc | 0.855 |
| pr_auc | 0.814 |
| brier_score | 0.136 |

Test used for selection: **False**.

## Limitations
Small historical sample; metrics have sampling uncertainty. This model is educational and not for real-world decisions.
