# Leakage-Safe Splitting Skill

## Contract

Create an untouched stratified holdout test set first. Split the remaining development data into stratified train and validation partitions using a fixed seed. Fit no transformer, selector, imputer, encoder, model, or threshold on the holdout. Return `GO` only when class proportions and disjoint row fingerprints are recorded.

## Required evidence

- split sizes and class proportions
- random seed and split strategy
- disjointness assertion
- test-set lock assertion
