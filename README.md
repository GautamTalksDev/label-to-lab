# label-to-lab

**Can a packaged food's ingredient list predict its measured acrylamide? A pre-registered test against FDA survey data.**

---

## Verdict: the hypothesis failed its pre-registered threshold

| | |
|---|---|
| Pre-registered threshold | ≥20% RMSE reduction vs category-median baseline |
| **Achieved** | **9.8%** |
| RMSE ratio (model / baseline) | **0.902**, 95% CI **[0.861, 0.949]** |
| 80% prediction interval coverage | **60.8%** (pre-registered band: 72 to 88%) |
| **Verdict** | **FAIL** |

The confidence interval excludes 1.0, so ingredient labels do carry real information about acrylamide. It also excludes 0.80, so that information is decisively less than we pre-committed to calling useful. This is not an underpowered result; it is a clear negative one.

Thresholds, metrics, and the failure rule were committed before any modelling (`PREREGISTRATION.md`). The test wave was hashed before it was seen. No model was refit after the test was unsealed.

---

## What the numbers actually say

Three quantities bound how well *any* label-based model could ever do.

**1. Lot-to-lot noise sets a hard floor: 0.223 log10 units.**
FDA measured many products more than once. The pooled within-product standard deviation across replicates is 0.223 in log10 ppb, roughly a factor of 1.7 between two samples of the same product. No model built from labels can predict this, because the label is identical across replicates. Against a category-median residual SD of 0.474, this caps the maximum achievable RMSE reduction at roughly 50%.

**2. Labels carry a small but real signal: ~10%.**
Tightly estimated (CI 5 to 14%). Ingredient lists are informative. They are not informative enough to support a per-product claim.

**3. Category labels are not stable food populations, and this is the finding we did not expect.**

A category-median baseline fitted on the 2011 wave scored RMSE 0.751 on the 2015 wave. A 2015 oracle median scored 0.563. The 0.188 gap looked at first like reformulation drift.

It is not. It is sampling composition.

Only **22 of 626** product names in the 2015 wave (3.5%) also appear in 2011. On the 17 of those with uncensored measurements in both waves, the mean within-product shift is **+0.023 log10** with SD 0.233. That shift is indistinguishable from zero, and its spread is identical to pure replicate noise (0.223). **There is no detectable product-level change between waves.**

What changed was which foods FDA put under each category name. The clearest case is Infant Foods, where the category median fell 1.56 log10 units:

| Wave | Typical sampled items | Median |
|---|---|---|
| 2011 | Teething biscuits, baked grahams, puffs, crackers | 128 ppb |
| 2015 | Fruit and vegetable purées, jarred stage-2 foods | 10 ppb (69% below LOQ) |

These are not the same foods reformulated. They are different foods sharing a label. The category shifted from baked cereal products to wet purées, and the "drift" is entirely that substitution. Eight of the 21 categories in the 2015 wave do not appear in 2011 at all.

**Secondary (exploratory): declared ammonium bicarbonate is associated with higher acrylamide.**
Products declaring ammonium bicarbonate as a leavening agent show 0.193 log10 higher acrylamide (95% CI [0.041, 0.347]), roughly 1.6x (1.1x to 2.2x). The direction was pre-specified from the known mechanism, and the interval excludes zero. **This rests on 13 training rows and is exploratory, not confirmatory.** It is reported because it is the only ingredient-level result here with both a prior mechanistic hypothesis and a directionally consistent estimate, and because it is cheaply testable at larger scale. Point estimate in `outputs/model_coefficients.csv`; interval from a 2000× train-wave bootstrap at the locked λ.

**The generalisable claim:** food category labels bundle heterogeneous processes. A statistic computed over one sample of a category transfers poorly to another sample of the same category, even with no underlying change in any product. This limits category-based inference independently of any modelling choice.

---

## What this means for food-scanning apps

Consumer apps assign a product a score from its barcode, its label, or a photograph. This study measures how much of a process contaminant such inputs can recover, and the answer is: a tenth of the variation, against a floor set by variation the label cannot see at all.

Three specific consequences:

- **A per-product point estimate is not supportable.** Two bags of the same chips differ by ~1.7× in acrylamide. Any interface showing one number for a SKU is presenting sampling noise as a property of the product.
- **Category-based inference is weaker than it appears.** Category medians are unstable across independent samples of the same category (see above). Scores that lean on category priors inherit this.
- **Photographs are strictly worse than labels.** An image contains no molecular information; it recovers, at best, the label. Ten percent is therefore an upper bound on the photo-based approach, not a target for it.

None of this says such apps are worthless. It says the honest version reports an interval and a staleness date, and no product currently does.

---

## Method

- **Outcome:** FDA acrylamide survey of individual food products, 2011 and 2015 waves (2,517 rows, brand-named). Left-censored at a per-row LOQ (10 ppb; ~30% of rows).
- **Predictors:** ingredient lists from Open Food Facts, joined by brand-then-descriptor fuzzy matching.
- **Split:** temporal. Train = 2011 wave (537 matched rows), test = 2015 wave (520 matched rows). Harder and more honest than a random split.
- **Model:** left-censored (Tobit) regression on log10 ppb, per-row LOQ, train-wave category fixed effects, L2 penalty with λ = 15.85 selected by 5-fold CV within the training wave only.
- **Features:** ~20 mechanistic flags specified in `outputs/feature_dictionary.md` **before fitting**: asparagine sources, reducing sugars vs sucrose-only, leavening chemistry, declared process tokens, asparaginase, structure.
- **Intervals:** from cross-validated out-of-fold residual quantiles, not in-sample residuals.
- **Excluded from primary analysis:** breads/bakery and ground coffee, whose residual SD (0.239, 0.232) already sits at the noise floor, leaving nothing to predict. Excluded on noise-floor grounds before modelling.
- **Not used:** `data/processed/efsa_baseline.csv` and the `rmse_efsa_baseline` column are an unfilled stub. An EFSA category baseline was scoped in early planning and dropped when the study moved to the FDA 2011 and 2015 waves, which supply their own within-study baseline. The stub is left in place rather than back-filled, because entering those values after seeing results would break the pre-registration.

**Pre-registration hash:** `d5e1dbb`
**Test set SHA256:** `3f40962f357badd84983d800aad8f248c6f41ffc58cdde6d601cee8ad1830277`

**Tooling disclosure:** analysis code was written with AI coding assistance. All statistical decisions (thresholds, metrics, model class, feature set, failure rule) were pre-registered and committed before execution, and the test wave was hashed before it was seen.

### Reproduce

```bash
git clone https://github.com/GautamTalksDev/label-to-lab.git && cd label-to-lab
python -m venv .venv && .venv/bin/pip install -e .
.venv/bin/python src/ingest_fda_xlsx.py
.venv/bin/python src/variance_decomposition.py
.venv/bin/python src/match_off.py          # downloads ~12.6 GB OFF dump
.venv/bin/python src/diagnose_matching.py  # matcher integrity check
.venv/bin/python src/split.py
.venv/bin/python src/features.py
.venv/bin/python src/model.py
.venv/bin/streamlit run app.py     # optional: match-review instrument
```

`app.py` is a lab instrument for manually confirming record links and inspecting results, not a product interface.

---

## Everything that broke

Reported because the failures are reusable, and because a study that reports only its successes is not evidence.

### The fuzzy matcher silently collapsed onto brand names

The first implementation used `rapidfuzz.token_set_ratio` and returned a **97.4% match rate**, which should have been implausible on its face. It was. `token_set_ratio` scores 100 whenever one token set is a subset of the other, so every product matched its own brand page:

```
Ore Ida Waffle Fries            → "Waffle"        100.0
Burger King French Fries        → "Burger"        100.0
Kellogg's Eggo Blueberry Waffles → "[Kellogg's]"  100.0
```

**The diagnostic that catches it** (`src/diagnose_matching.py`): count distinct matched IDs. 991 products collapsed onto **436** distinct Open Food Facts codes (2.27×), crowding onto tokens like `Chips` (34), `Cookies` (33), `Great Value` (24). A second signal: 97.1% of matches had a top-1 minus top-2 margin of exactly zero.

**The fix:** WRatio primary, `token_sort_ratio ≥ 75` gate (token_sort does not reward subsets), length-ratio ≥ 0.6, and a two-stage match that strips brand tokens before comparing descriptors. Collapse fell to 1.08×, with residual sharing traceable to genuine replicates.

### The two largest public datasets in this domain do not join

After the fix, the honest match rate against Open Food Facts is:

| Threshold | Rate |
|---|---|
| ≥80 | 44.7% |
| ≥90 | 38.3% |
| ≥95 | 34.9% |

Of 472 gated matches, **364** had usable ingredient text. So roughly a third of a public, brand-named FDA contaminant survey can currently be linked to public ingredient data. Unmatched products skew toward regional bakeries, restaurant items, and store brands.

We report this as a finding, not a footnote: **the open food-data ecosystem cannot currently support product-level contaminant research at scale**, and the measured join rate is roughly 35 to 45%.

### Selection bias was checked, and did not affect the headline

Matched products differ from unmatched ones in level (mean log10 2.076 vs 2.195, Welch p ≈ 3e-5) and category mix (χ² p ≈ 8e-39). But the quantity the threshold is measured against, within-category residual SD, is **identical**: 0.474 matched vs 0.473 unmatched. The matching filter did not select for predictability, so the 20% bar was not softened. Baselines use train-wave medians computed within the matched set.

### The drift finding was initially wrong

Our first reading attributed the 0.474 → 0.751 baseline inflation to reformulation. The paired within-product analysis (above) shows a mean shift of +0.023 log10, meaning no reformulation signal at all. The corrected explanation is category composition. **The original interpretation is preserved here because it was wrong in an instructive way:** two waves of the "same" categories can diverge substantially without any product changing.

---

## Limitations

- Single contaminant, single country, two waves.
- ~30% of outcomes left-censored; handled by Tobit, but censoring is concentrated in low-level categories.
- Ingredient text reflects the product's *current* formulation; the assay reflects 2011 or 2015. The paired analysis suggests this matters less than expected, but it is not zero.
- The fried-vs-baked contrast on consumer fries, the only true process variable in the data, exists in 28 test rows and 0 training rows. Reported separately as exploratory and underpowered; it cannot support inference.
- Ingredient lists do not encode time or temperature, the dominant drivers of acrylamide formation. This is the most likely explanation for the 10% ceiling, and it is a property of labels, not of this model.

---

## Data sources

- FDA, Survey Data on Acrylamide in Food: Individual Food Products (2011 and 2015 waves)
- FDA, Total Diet Study acrylamide results (secondary; not used in primary analysis)
- Open Food Facts database dump

## Licence

Code MIT. Analysis outputs CC-BY. FDA data is US public domain. Open Food Facts data is ODbL, so attribute accordingly. See `DATA_LICENSE.md` for a file-by-file breakdown.
