# Data Loading Skill

## Contract

Load a named public dataset, record its source, shape, columns, target, dtypes, and missingness. Never infer labels from post-outcome or split-specific artifacts. Return `GO` only when the target is present, row identity is unique enough for the task, and the schema is reproducible.

## Required evidence

- source URL or package source
- dataset hash when saved locally
- target and feature list
- row/column counts and missing-value summary
- explicit dropped identifiers and leakage rationale
