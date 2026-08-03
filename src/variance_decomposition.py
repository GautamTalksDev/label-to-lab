"""Variance decomposition / noise floor for the PRIMARY FDA 2011–2015 set.

Excludes "breads and bakery products" and "coffee (ground / in ground form)"
from primary analysis on noise-floor grounds (see PREREGISTRATION amendment).
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PRIMARY_CSV = ROOT / "data" / "raw" / "fda_acrylamide_2011_2015.csv"
OUTPUT_PATH = ROOT / "outputs" / "noise_floor.json"

# Category labels to drop from primary analysis (case-insensitive prefix match).
EXCLUDED_CATEGORY_PREFIXES = (
    "breads and bakery",
    "coffee (in ground",
    "coffee (ground",
)


def _norm_category(value: object) -> str:
    text = re.sub(r"\s+", " ", str(value).strip().lower())
    return text


def is_primary_category(category_raw: object) -> bool:
    cat = _norm_category(category_raw)
    return not any(cat.startswith(prefix) for prefix in EXCLUDED_CATEGORY_PREFIXES)


def load_primary_analysis_frame(path: Path = PRIMARY_CSV) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.loc[df["category_raw"].map(is_primary_category)].copy()
    df["log10_ppb"] = np.log10(
        pd.to_numeric(df["acrylamide_ppb_numeric"], errors="coerce").clip(lower=1e-12)
    )
    return df


def pooled_within_product_sd(df: pd.DataFrame) -> dict:
    """Pooled within-product replicate SD in log10 space (uncensored, n>=2)."""
    unc = df.loc[~df["is_censored"]].copy()
    rows = []
    for product, grp in unc.groupby("product_name_raw"):
        n = len(grp)
        if n < 2:
            continue
        # Sample variance with ddof=1; skip if all identical (var=0 still valid).
        var = float(grp["log10_ppb"].var(ddof=1))
        if pd.isna(var):
            continue
        rows.append({"product_name_raw": product, "n": n, "var": var})
    if not rows:
        return {
            "n_products_with_replicates": 0,
            "n_replicate_observations": 0,
            "pooled_within_product_sd_log10": None,
        }
    rep = pd.DataFrame(rows)
    # Pooled SD: sqrt( sum((n_i-1)*s_i^2) / sum(n_i-1) )
    df_w = (rep["n"] - 1).astype(float)
    pooled_var = float((df_w * rep["var"]).sum() / df_w.sum())
    return {
        "n_products_with_replicates": int(len(rep)),
        "n_replicate_observations": int(rep["n"].sum()),
        "pooled_within_product_sd_log10": math.sqrt(pooled_var),
    }


def residual_vs_category_median(df: pd.DataFrame) -> dict:
    """Residual SD of uncensored log10(ppb) after subtracting category median."""
    unc = df.loc[~df["is_censored"]].copy()
    if unc.empty:
        return {
            "residual_sd_vs_category_median_log10": None,
            "total_sd_log10": None,
            "n_uncensored": 0,
            "per_category": [],
        }

    cat_median = unc.groupby("category_raw")["log10_ppb"].transform("median")
    residual = unc["log10_ppb"] - cat_median
    total_sd = float(unc["log10_ppb"].std(ddof=1))
    resid_sd = float(residual.std(ddof=1))

    per_cat = []
    for category, grp in unc.groupby("category_raw"):
        med = float(grp["log10_ppb"].median())
        resid = grp["log10_ppb"] - med
        per_cat.append(
            {
                "category_raw": str(category),
                "n_uncensored_rows": int(len(grp)),
                "n_products": int(grp["product_name_raw"].nunique()),
                "category_median_log10": med,
                "residual_sd_log10": float(resid.std(ddof=1)) if len(grp) >= 2 else 0.0,
                "total_sd_log10": float(grp["log10_ppb"].std(ddof=1))
                if len(grp) >= 2
                else 0.0,
            }
        )
    per_cat.sort(key=lambda r: r["category_raw"])

    return {
        "residual_sd_vs_category_median_log10": resid_sd,
        "total_sd_log10": total_sd,
        "n_uncensored": int(len(unc)),
        "per_category": per_cat,
    }


def implied_max_rmse_reduction(within_sd: float | None, residual_sd: float | None) -> dict:
    """Upper bound on RMSE reduction vs category-median baseline.

    If baseline RMSE ≈ residual SD and irreducible error ≳ within-product SD,
    max relative reduction ≈ 1 - within_sd / residual_sd.
    """
    if within_sd is None or residual_sd is None or residual_sd <= 0:
        return {
            "implied_max_rmse_reduction": None,
            "note": "Insufficient replicate or residual statistics.",
        }
    ratio = within_sd / residual_sd
    return {
        "within_over_residual_sd": ratio,
        "implied_max_rmse_reduction": max(0.0, 1.0 - ratio),
        "note": (
            "Assumes category-median baseline RMSE ≈ residual SD and that "
            "irreducible observation-level error is at least the pooled "
            "within-product replicate SD."
        ),
    }


def compute_noise_floor(df: pd.DataFrame) -> dict:
    within = pooled_within_product_sd(df)
    resid = residual_vs_category_median(df)
    implied = implied_max_rmse_reduction(
        within["pooled_within_product_sd_log10"],
        resid["residual_sd_vs_category_median_log10"],
    )
    return {
        "dataset": str(PRIMARY_CSV.relative_to(ROOT)),
        "n_rows_primary_analysis": int(len(df)),
        "n_products": int(df["product_name_raw"].nunique()),
        "excluded_category_prefixes": list(EXCLUDED_CATEGORY_PREFIXES),
        "pooled_within_product_replicate_sd_log10": within[
            "pooled_within_product_sd_log10"
        ],
        "n_products_with_uncensored_replicates": within["n_products_with_replicates"],
        "n_uncensored_replicate_observations": within["n_replicate_observations"],
        "residual_sd_vs_category_median_log10": resid[
            "residual_sd_vs_category_median_log10"
        ],
        "total_sd_log10": resid["total_sd_log10"],
        "n_uncensored": resid["n_uncensored"],
        "implied_max_rmse_reduction_vs_category_median": implied[
            "implied_max_rmse_reduction"
        ],
        "implied_max_rmse_reduction_detail": implied,
        "per_category": resid["per_category"],
    }


def main() -> None:
    if not PRIMARY_CSV.exists():
        raise FileNotFoundError(
            f"Missing {PRIMARY_CSV}; run src/ingest_fda_xlsx.py first."
        )
    df = load_primary_analysis_frame(PRIMARY_CSV)
    result = compute_noise_floor(df)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT_PATH}")
    print(
        "within_sd={:.4f} residual_sd={:.4f} total_sd={:.4f} max_reduction={:.1%}".format(
            result["pooled_within_product_replicate_sd_log10"] or float("nan"),
            result["residual_sd_vs_category_median_log10"] or float("nan"),
            result["total_sd_log10"] or float("nan"),
            result["implied_max_rmse_reduction_vs_category_median"] or float("nan"),
        )
    )


if __name__ == "__main__":
    main()
