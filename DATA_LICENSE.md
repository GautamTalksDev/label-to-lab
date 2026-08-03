# Data licensing

This repository mixes three licensing regimes. Read this before reusing any file.

## Code (MIT)

Everything in `src/`, plus `app.py` and `pyproject.toml`. See `LICENSE`.

## FDA data (US public domain)

- `data/raw/fda_acrylamide.csv`
- `data/raw/fda_acrylamide_2011_2015.csv`
- `data/processed/train.csv`, `data/processed/test.csv`

Derived from the FDA's *Survey Data on Acrylamide in Food: Individual Food Products* and *Total Diet Study* releases. Works of the US federal government are not subject to copyright in the United States (17 U.S.C. § 105). No restrictions, though attribution is courteous and the FDA should not be represented as endorsing this analysis.

## Open Food Facts derived data (ODbL 1.0)

**Share-alike applies.** Any file below contains or is derived from the Open Food Facts database:

- `data/processed/features_train.csv`, `features_test.csv` (ingredient-derived flags, nutriment columns, `off_code`)
- `data/processed/predictions.csv`, `outputs/predictions.csv` (carry `off_code`)
- `data/interim/*` (not committed)

Open Food Facts is made available under the [Open Database License (ODbL) v1.0](https://opendatacommons.org/licenses/odbl/1-0/). Individual product images are under CC-BY-SA; none are redistributed here.

**If you redistribute these files or a database derived from them, you must:**
1. Attribute Open Food Facts.
2. Keep the derived database under ODbL.
3. Make any additions or corrections publicly available under ODbL.

Attribution string:

> Contains information from Open Food Facts (https://world.openfoodfacts.org), made available under the Open Database License (ODbL).

The MIT licence on the code does **not** extend to these data files. Using the code to regenerate your own extract from an Open Food Facts dump puts the result under ODbL as well.

## Model outputs

`outputs/model_coefficients.csv`, `model_metrics.csv`, `noise_floor.json`, `drift.json`, `selection_bias.json` are aggregate statistics rather than substantial extracts of any source database. Released CC-BY 4.0, with the ODbL attribution above retained for the Open Food Facts contribution.

## Not redistributed

The Open Food Facts bulk dump (~12.6 GB) is not included. `src/match_off.py` downloads it from source at run time.
