"""EFSA acrylamide category-median baseline lookup.

##############################################################################
# HAND-ENTER STATISTICS FROM THE PDFs — DO NOT AUTOCOMPLETE / ESTIMATE
#
# Required sources (read the tables yourself; type numbers in by hand):
#   - EFSA Journal 2012;10(10):2938
#     "Update on acrylamide levels in food from monitoring years 2007 to 2010"
#     doi:10.2903/j.efsa.2012.2938
#   - EFSA Journal 2015;13(6):4104
#     "Scientific Opinion on acrylamide in food"
#     doi:10.2903/j.efsa.2015.4104
#
# Fill mean_ppb, p95_ppb, and n_samples for every row below. Replace any
# TODO_* subcategory label with the exact EFSA wording from those papers.
# Inventing or estimating values silently falsifies the preregistered baseline.
##############################################################################
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

OUTPUT_PATH = Path("data/processed/efsa_baseline.csv")

# Sentinel used in the lookup table until values are typed from the PDFs.
TODO: float | None = None

# Category labels for the 10 main groups follow Commission Recommendation
# 2010/307/EU (the revised monitoring categorisation EFSA 2012 uses).
# Subcategory labels that appear in that Annex are listed by name; remaining
# EFSA subcategories (to reach 26) are TODO name slots — rename from the PDFs.
#
# Columns: category, mean_ppb, p95_ppb, n_samples, source_citation
EFSA_BASELINE_ROWS: list[dict[str, Any]] = [
    # --- 10 main categories ---
    {
        "category": "French fries, sold as ready-to-eat",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
    {
        "category": "Potato crisps",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
    {
        "category": "Pre-cooked French fries/potato products for home cooking",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
    {
        "category": "Soft bread",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
    {
        "category": "Breakfast cereals (excluding muesli and porridge)",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
    {
        "category": "Biscuits, crackers, crisp bread and similar",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
    {
        "category": "Coffee and coffee substitutes",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
    {
        "category": "Baby foods, other than processed cereal based foods",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
    {
        "category": "Processed cereal based foods for infants and young children",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
    {
        "category": "Other products",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
    # --- 26 subcategories (names from 2010/307/EU Annex where listed; rest TODO) ---
    {
        "category": "French fries from fresh potatoes",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
    {
        "category": "French fries from potato dough",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
    {
        "category": "Potato crisps from fresh potatoes",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
    {
        "category": "Potato crisps from potato dough (formed crisps, stacked crisps)",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
    {
        "category": "Fries baked in the oven (oven fries)",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
    {
        "category": "Deep fried fries",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
    {
        "category": "Crackers",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
    {
        "category": "Crisp bread",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
    {
        "category": "Wafers",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
    {
        "category": "Gingerbread",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
    {
        "category": "Biscuits, crackers, crisp bread and similar — other",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
    {
        "category": "Roast coffee",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
    {
        "category": "Instant (soluble) coffee",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
    {
        "category": "Coffee substitutes",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
    {
        "category": "Biscuits and rusks for infants and young children",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
    {
        "category": "Other processed cereal based foods for infants and young children",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
    # Remaining subcategory slots: rename + fill from EFSA PDFs (do not invent).
    {
        "category": "TODO_EFSA_SUBCATEGORY_17",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
    {
        "category": "TODO_EFSA_SUBCATEGORY_18",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
    {
        "category": "TODO_EFSA_SUBCATEGORY_19",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
    {
        "category": "TODO_EFSA_SUBCATEGORY_20",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
    {
        "category": "TODO_EFSA_SUBCATEGORY_21",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
    {
        "category": "TODO_EFSA_SUBCATEGORY_22",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
    {
        "category": "TODO_EFSA_SUBCATEGORY_23",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
    {
        "category": "TODO_EFSA_SUBCATEGORY_24",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
    {
        "category": "TODO_EFSA_SUBCATEGORY_25",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
    {
        "category": "TODO_EFSA_SUBCATEGORY_26",
        "mean_ppb": TODO,
        "p95_ppb": TODO,
        "n_samples": TODO,
        "source_citation": "TODO: cite EFSA Journal 2012;10(10):2938 / 2015;13(6):4104 table",
    },
]

COLUMNS = ["category", "mean_ppb", "p95_ppb", "n_samples", "source_citation"]

# Z for one-sided ~95% and two-sided 80% under a normal approximation.
_Z_P95 = 1.64485
_Z_80 = 1.28155


def build_baseline_frame(rows: list[dict[str, Any]] | None = None) -> pd.DataFrame:
    data = rows if rows is not None else EFSA_BASELINE_ROWS
    df = pd.DataFrame(data, columns=COLUMNS)
    if len(df) != 36:
        raise ValueError(
            f"Expected 10 main + 26 subcategory rows (36 total); got {len(df)}"
        )
    return df


def load_baseline(path: Path | None = None) -> pd.DataFrame:
    csv_path = path or OUTPUT_PATH
    return pd.read_csv(csv_path)


def baseline_predict(
    category: str,
    baseline: pd.DataFrame | None = None,
) -> tuple[float, tuple[float, float]]:
    """Return (mean_ppb, (lower_ppb, upper_ppb)) for an EFSA category.

    Point prediction is the hand-entered category mean.

    Interval: approximate an 80% central interval from the reported mean and
    p95 under a normal assumption on the ppb scale:
        sd ≈ (p95 - mean) / z_0.95
        (lower, upper) = mean ± z_0.80 * sd
    Lower bound is floored at 0.
    """
    df = baseline if baseline is not None else load_baseline()
    matches = df.loc[df["category"] == category]
    if matches.empty:
        raise KeyError(f"Unknown EFSA baseline category: {category!r}")
    row = matches.iloc[0]
    mean = row["mean_ppb"]
    p95 = row["p95_ppb"]
    if pd.isna(mean) or pd.isna(p95):
        raise ValueError(
            f"EFSA stats for {category!r} are still TODO placeholders. "
            "Hand-enter mean_ppb and p95_ppb from EFSA Journal "
            "2012;10(10):2938 and/or 2015;13(6):4104 before predicting."
        )
    mean_f = float(mean)
    p95_f = float(p95)
    if p95_f < mean_f:
        raise ValueError(
            f"Invalid EFSA row for {category!r}: p95_ppb ({p95_f}) < mean_ppb ({mean_f})"
        )
    sd = (p95_f - mean_f) / _Z_P95
    half = _Z_80 * sd
    lower = max(0.0, mean_f - half)
    upper = mean_f + half
    return mean_f, (lower, upper)


def main() -> None:
    df = build_baseline_frame()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    n_todo = int(df["mean_ppb"].isna().sum())
    print(f"wrote {OUTPUT_PATH} ({len(df)} rows; {n_todo} mean_ppb values still TODO)")


if __name__ == "__main__":
    main()
