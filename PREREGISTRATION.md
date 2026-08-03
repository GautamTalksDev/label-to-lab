# Preregistration: Acrylamide Prediction from Ingredient Lists

**Status:** Frozen  
**Date:** 2026-08-02  
**TEST_SET_HASH:** `3f40962f357badd84983d800aad8f248c6f41ffc58cdde6d601cee8ad1830277`

## Hypothesis

Acrylamide concentration in packaged foods is predictable from declared ingredient lists and product category beyond a category-median baseline.

## Primary Metric

RMSE on log10(ppb), evaluated on a held-out test set.

## Success Threshold

≥20% RMSE reduction versus an EFSA category-median baseline.

## Secondary Metric

80% prediction interval empirical coverage, with an acceptable band of 72–88%.

## Test Set Policy

The test set is the 2015 survey wave (temporal holdout), frozen before any modelling. Its SHA-256 is recorded as TEST_SET_HASH below and in the amendment.

## Pre-declared Failure Condition

If success thresholds are missed, the negative result will be published unchanged.

## Amendment — 2011/2015 temporal holdout (2026-08-02)

**Status:** Amended before modelling (thresholds unchanged).

Primary analysis uses the FDA individual-product survey waves **2011 (train)**
and **2015 (test)** from `data/raw/fda_acrylamide_2011_2015.csv`
(1066 train rows / 1041 test rows after exclusions). The 2002–2006
scrape remains an external sanity-check corpus only (no replicates; temporally
stale).

**Exclusions from primary analysis (noise-floor grounds):**
categories matching ['breads and bakery', 'coffee (in ground', 'coffee (ground'].

**TEST_SET_HASH:** `3f40962f357badd84983d800aad8f248c6f41ffc58cdde6d601cee8ad1830277`

SHA-256 of `data/processed/test.csv` (frozen temporal holdout). Recompute with
`sha256sum data/processed/test.csv` after any accidental rewrite.

Success threshold (≥20% RMSE reduction vs EFSA category-median baseline) and
secondary coverage band (72–88%) are **unchanged**.

## Amendment — OFF match selection bias (pre-modelling)

**Status:** Amended before modelling.

Gated OFF matching recovers 472 / 991 primary products (47.6%). Uncensored log10(ppb) mean is 2.076 (SD 0.542) in matched rows vs 2.195 (SD 0.537) unmatched (Welch p=2.6e-05). Censoring rates: matched 30.1% vs unmatched 31.8%. Category composition differs (χ² p=8.016e-39).

Row-level residual SD vs full-sample category medians: matched 0.474, unmatched 0.473, full 0.474 (full−matched Δ=+0.000). Product-level: matched 0.449 vs full 0.454 (Δ=+0.005). Matched vs full-sample **residual SD** does **not** differ by the pre-declared material threshold (0.03 log10), so the 20% bar is not silently softened by an easier matched sample. Selection bias is still present on **levels** and **category mix** (matched products run lower mean acrylamide; χ² category shift). The analysis baseline remains the train-wave category median within the matched modelling sample.

**Third pre-declared outcome — underpowered:** with a thin temporal test set, the primary claim reports a bootstrap CI on the RMSE ratio (model / train-only category-median baseline). If that CI spans the 20% reduction threshold, the verdict is **underpowered** (distinct from pass and fail). Pass/fail thresholds (20% RMSE reduction; 72–88% coverage) are unchanged.

**Baseline leakage rule:** category medians for the baseline are fit on the **2011 training wave only**, then applied to 2015 test. Tobit LOQs are read per row from `loq_ppb`.
