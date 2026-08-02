# Preregistration: Acrylamide Prediction from Ingredient Lists

**Status:** Frozen  
**Date:** 2026-08-02

## Hypothesis

Acrylamide concentration in packaged foods is predictable from declared ingredient lists and product category beyond a category-median baseline.

## Primary Metric

RMSE on log10(ppb), evaluated on a held-out test set.

## Success Threshold

≥20% RMSE reduction versus an EFSA category-median baseline.

## Secondary Metric

80% prediction interval empirical coverage, with an acceptable band of 72–88%.

## Test Set Policy

The test set is frozen before any modelling. It is committed and dated with this preregistration.

## Pre-declared Failure Condition

If success thresholds are missed, the negative result will be published unchanged.
