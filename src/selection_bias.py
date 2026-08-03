"""Selection-bias audit: matched vs unmatched primary FDA products.

Matching to Open Food Facts is an exposure/covariate filter, not an
outcome filter — acrylamide is observed for all 991 primary products.
This script quantifies whether the gated-match subset is an easier
prediction problem than the full primary set (esp. residual SD vs
category median), and amends PREREGISTRATION.md BEFORE modelling.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from variance_decomposition import (  # noqa: E402
    is_primary_category,
    load_primary_analysis_frame,
)

PRIMARY_CSV = ROOT / "data" / "raw" / "fda_acrylamide_2011_2015.csv"
CANDIDATES_CSV = ROOT / "data" / "interim" / "match_candidates.csv"
OUTPUT_JSON = ROOT / "outputs" / "selection_bias.json"
PREREG_PATH = ROOT / "PREREGISTRATION.md"

# Material drop in residual SD relative to full-sample baseline (absolute log10).
MATERIAL_RESID_DROP = 0.03


def _strip_name(value: object) -> str:
    return str(value).strip()


def load_match_status(path: Path = CANDIDATES_CSV) -> pd.DataFrame:
    cand = pd.read_csv(path, dtype={"off_code": str})
    top1 = (
        cand.loc[cand["candidate_rank"] == 1]
        .assign(product_name_raw=lambda d: d["product_name_raw"].map(_strip_name))
        .drop_duplicates(subset=["product_name_raw"], keep="first")
        .copy()
    )
    top1["matched"] = top1["score"].astype(float) > 0
    return top1[["product_name_raw", "matched", "score", "off_code"]]


def attach_match_status(df: pd.DataFrame, status: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["product_name_raw"] = out["product_name_raw"].map(_strip_name)
    out = out.merge(status, on="product_name_raw", how="left", validate="many_to_one")
    if out["matched"].isna().any():
        missing = out.loc[out["matched"].isna(), "product_name_raw"].nunique()
        raise ValueError(
            f"{missing} primary products lack match status in {CANDIDATES_CSV}"
        )
    out["matched"] = out["matched"].astype(bool)
    return out


def residual_sd(log_y: pd.Series, categories: pd.Series, medians: pd.Series) -> float | None:
    """SD of log_y - category_median; medians indexed by category label."""
    if len(log_y) < 2:
        return None
    med = categories.map(medians)
    resid = log_y.astype(float) - med.astype(float)
    return float(resid.std(ddof=1))


def category_medians(unc: pd.DataFrame) -> pd.Series:
    return unc.groupby("category_raw")["log10_ppb"].median()


def two_sample_log10(matched: pd.Series, unmatched: pd.Series) -> dict:
    """Welch t-test + Mann-Whitney on uncensored log10 acrylamide."""
    from scipy import stats

    a = matched.dropna().astype(float)
    b = unmatched.dropna().astype(float)
    t_res = stats.ttest_ind(a, b, equal_var=False, nan_policy="omit")
    # Mann-Whitney: alternative two-sided
    if len(a) and len(b):
        u_res = stats.mannwhitneyu(a, b, alternative="two-sided")
        u_stat, u_p = float(u_res.statistic), float(u_res.pvalue)
    else:
        u_stat, u_p = None, None
    return {
        "matched_n": int(len(a)),
        "unmatched_n": int(len(b)),
        "matched_mean_log10": float(a.mean()) if len(a) else None,
        "unmatched_mean_log10": float(b.mean()) if len(b) else None,
        "matched_sd_log10": float(a.std(ddof=1)) if len(a) > 1 else None,
        "unmatched_sd_log10": float(b.std(ddof=1)) if len(b) > 1 else None,
        "welch_t": float(t_res.statistic) if t_res.statistic is not None else None,
        "welch_pvalue": float(t_res.pvalue) if t_res.pvalue is not None else None,
        "mannwhitney_u": u_stat,
        "mannwhitney_pvalue": u_p,
    }


def category_composition(df: pd.DataFrame) -> dict:
    """Contingency of category × match status with row proportions."""
    tab = pd.crosstab(df["category_raw"], df["matched"], margins=False)
    # Ensure both columns exist
    for col in [False, True]:
        if col not in tab.columns:
            tab[col] = 0
    tab = tab.rename(columns={True: "matched", False: "unmatched"})
    tab["matched_prop"] = tab["matched"] / tab["matched"].sum() if tab["matched"].sum() else 0.0
    tab["unmatched_prop"] = (
        tab["unmatched"] / tab["unmatched"].sum() if tab["unmatched"].sum() else 0.0
    )
    tab["matched_within_cat"] = tab["matched"] / (tab["matched"] + tab["unmatched"])
    # Chi-square on counts
    from scipy.stats import chi2_contingency

    count = tab[["unmatched", "matched"]].to_numpy()
    # drop all-zero rows
    mask = count.sum(axis=1) > 0
    count = count[mask]
    chi2, p, dof, _ = chi2_contingency(count)
    rows = []
    for cat, r in tab.iterrows():
        rows.append(
            {
                "category_raw": str(cat),
                "n_matched_rows": int(r["matched"]),
                "n_unmatched_rows": int(r["unmatched"]),
                "prop_of_matched_sample": float(r["matched_prop"]),
                "prop_of_unmatched_sample": float(r["unmatched_prop"]),
                "match_rate_within_category": float(r["matched_within_cat"]),
            }
        )
    rows.sort(key=lambda x: x["category_raw"])
    return {
        "chi2": float(chi2),
        "chi2_pvalue": float(p),
        "dof": int(dof),
        "table": rows,
    }


def censoring_rates(df: pd.DataFrame) -> dict:
    def rate(sub: pd.DataFrame) -> dict:
        n = len(sub)
        n_c = int(sub["is_censored"].sum())
        return {
            "n_rows": n,
            "n_censored": n_c,
            "censoring_rate": (n_c / n) if n else None,
        }

    return {
        "all": rate(df),
        "matched": rate(df.loc[df["matched"]]),
        "unmatched": rate(df.loc[~df["matched"]]),
    }


def residual_sd_comparison(df: pd.DataFrame) -> dict:
    """Point 4 — residual SD vs category median for full / matched / unmatched.

    Uses uncensored rows and (separately) product-level means of uncensored
    log10(ppb). Reports residuals against (a) full-sample category medians and
    (b) group-specific category medians.
    """
    unc = df.loc[~df["is_censored"]].copy()
    full_med = category_medians(unc)
    matched_unc = unc.loc[unc["matched"]]
    unmatched_unc = unc.loc[~unc["matched"]]
    matched_med = category_medians(matched_unc) if len(matched_unc) else pd.Series(dtype=float)
    unmatched_med = (
        category_medians(unmatched_unc) if len(unmatched_unc) else pd.Series(dtype=float)
    )

    full_resid = residual_sd(unc["log10_ppb"], unc["category_raw"], full_med)
    matched_vs_full = residual_sd(
        matched_unc["log10_ppb"], matched_unc["category_raw"], full_med
    )
    unmatched_vs_full = residual_sd(
        unmatched_unc["log10_ppb"], unmatched_unc["category_raw"], full_med
    )
    matched_vs_own = residual_sd(
        matched_unc["log10_ppb"], matched_unc["category_raw"], matched_med
    )
    unmatched_vs_own = residual_sd(
        unmatched_unc["log10_ppb"], unmatched_unc["category_raw"], unmatched_med
    )

    # Product-level (one mean log10 per product among uncensored rows).
    prod = (
        unc.groupby(["product_name_raw", "category_raw", "matched"], as_index=False)[
            "log10_ppb"
        ]
        .mean()
    )
    prod_full_med = category_medians(prod)
    prod_m = prod.loc[prod["matched"]]
    prod_u = prod.loc[~prod["matched"]]
    prod_full_resid = residual_sd(prod["log10_ppb"], prod["category_raw"], prod_full_med)
    prod_m_vs_full = residual_sd(prod_m["log10_ppb"], prod_m["category_raw"], prod_full_med)
    prod_u_vs_full = residual_sd(prod_u["log10_ppb"], prod_u["category_raw"], prod_full_med)
    prod_m_own = residual_sd(
        prod_m["log10_ppb"],
        prod_m["category_raw"],
        category_medians(prod_m) if len(prod_m) else pd.Series(dtype=float),
    )
    prod_u_own = residual_sd(
        prod_u["log10_ppb"],
        prod_u["category_raw"],
        category_medians(prod_u) if len(prod_u) else pd.Series(dtype=float),
    )

    drop_vs_full = None
    if full_resid is not None and matched_vs_full is not None:
        drop_vs_full = float(full_resid - matched_vs_full)
    prod_drop = None
    if prod_full_resid is not None and prod_m_vs_full is not None:
        prod_drop = float(prod_full_resid - prod_m_vs_full)

    # Decisive: material if either row- or product-level matched residual SD
    # is materially below the corresponding full-sample figure.
    material = bool(
        (drop_vs_full is not None and drop_vs_full >= MATERIAL_RESID_DROP)
        or (prod_drop is not None and prod_drop >= MATERIAL_RESID_DROP)
    )

    return {
        "n_uncensored_all": int(len(unc)),
        "n_uncensored_matched": int(len(matched_unc)),
        "n_uncensored_unmatched": int(len(unmatched_unc)),
        "row_level": {
            "full_sample_residual_sd_log10": full_resid,
            "matched_residual_sd_vs_full_sample_category_median": matched_vs_full,
            "unmatched_residual_sd_vs_full_sample_category_median": unmatched_vs_full,
            "matched_residual_sd_vs_matched_category_median": matched_vs_own,
            "unmatched_residual_sd_vs_unmatched_category_median": unmatched_vs_own,
            "full_minus_matched_residual_sd": drop_vs_full,
        },
        "product_level": {
            "n_products_with_uncensored": int(len(prod)),
            "n_matched": int(len(prod_m)),
            "n_unmatched": int(len(prod_u)),
            "full_sample_residual_sd_log10": prod_full_resid,
            "matched_residual_sd_vs_full_sample_category_median": prod_m_vs_full,
            "unmatched_residual_sd_vs_full_sample_category_median": prod_u_vs_full,
            "matched_residual_sd_vs_matched_category_median": prod_m_own,
            "unmatched_residual_sd_vs_unmatched_category_median": prod_u_own,
            "full_minus_matched_residual_sd": prod_drop,
        },
        # Flat aliases for the decisive row-level comparison (backward compatible).
        "full_sample_residual_sd_log10": full_resid,
        "matched_residual_sd_vs_full_sample_category_median": matched_vs_full,
        "unmatched_residual_sd_vs_full_sample_category_median": unmatched_vs_full,
        "matched_residual_sd_vs_matched_category_median": matched_vs_own,
        "unmatched_residual_sd_vs_unmatched_category_median": unmatched_vs_own,
        "matched_minus_full_residual_sd": (
            float(matched_vs_full - full_resid)
            if matched_vs_full is not None and full_resid is not None
            else None
        ),
        "full_minus_matched_residual_sd": drop_vs_full,
        "product_level_full_minus_matched_residual_sd": prod_drop,
        "material_easier_matched_sample": material,
        "material_threshold_abs_log10": MATERIAL_RESID_DROP,
        "baseline_recommendation": (
            "Use matched-group category-median residual SD / matched-group "
            "baseline for headline RMSE reduction (matched sample is materially "
            "lower-variance than the full primary set)."
            if material
            else "Full-sample residual SD remains appropriate for framing; "
            "still compute the category-median baseline on the training wave "
            "only within the analysis (matched) sample."
        ),
    }


def product_level_counts(df: pd.DataFrame) -> dict:
    products = (
        df.groupby("product_name_raw", as_index=False)
        .agg(matched=("matched", "first"), n_rows=("matched", "size"))
    )
    return {
        "n_products": int(len(products)),
        "n_matched_products": int(products["matched"].sum()),
        "n_unmatched_products": int((~products["matched"]).sum()),
        "match_rate_products": float(products["matched"].mean()),
    }


def prose_amendment(result: dict) -> str:
    resid = result["residual_sd_comparison"]
    levels = result["log10_two_sample"]
    cens = result["censoring"]
    row = resid["row_level"]
    prod = resid["product_level"]
    full = row["full_sample_residual_sd_log10"]
    matched_r = row["matched_residual_sd_vs_full_sample_category_median"]
    unmatched_r = row["unmatched_residual_sd_vs_full_sample_category_median"]
    matched_own = row["matched_residual_sd_vs_matched_category_median"]
    prod_full = prod["full_sample_residual_sd_log10"]
    prod_m = prod["matched_residual_sd_vs_full_sample_category_median"]
    prod_drop = prod["full_minus_matched_residual_sd"]

    bias_clause = (
        f"Row-level residual SD vs full-sample category medians: matched "
        f"{matched_r:.3f}, unmatched {unmatched_r:.3f}, full {full:.3f} "
        f"(full−matched Δ={row['full_minus_matched_residual_sd']:+.3f}). "
        f"Product-level: matched {prod_m:.3f} vs full {prod_full:.3f} "
        f"(Δ={prod_drop:+.3f}). "
        if full is not None
        and matched_r is not None
        and unmatched_r is not None
        and prod_full is not None
        and prod_m is not None
        and prod_drop is not None
        else ""
    )

    if resid["material_easier_matched_sample"]:
        claim = (
            "This is a **material selection bias** on residual SD: the OFF-matched "
            "subset is an easier prediction problem than the full primary set. "
            "Headline RMSE reduction will be measured against the **matched-group** "
            f"category-median baseline (matched residual SD={matched_own:.3f} on "
            "own-group medians), not the full-sample noise-floor figure."
            if matched_own is not None
            else "This is a **material selection bias**; headline RMSE reduction "
            "will use the matched-group baseline."
        )
    else:
        claim = (
            "Matched vs full-sample **residual SD** does **not** differ by the "
            f"pre-declared material threshold ({MATERIAL_RESID_DROP:.2f} log10), "
            "so the 20% bar is not silently softened by an easier matched sample. "
            "Selection bias is still present on **levels** and **category mix** "
            "(matched products run lower mean acrylamide; χ² category shift). "
            "The analysis baseline remains the train-wave category median within "
            "the matched modelling sample."
        )

    return f"""
## Amendment — OFF match selection bias (pre-modelling)

**Status:** Amended before modelling.

Gated OFF matching recovers {result['products']['n_matched_products']} / {result['products']['n_products']} primary products ({result['products']['match_rate_products']:.1%}). Uncensored log10(ppb) mean is {levels['matched_mean_log10']:.3f} (SD {levels['matched_sd_log10']:.3f}) in matched rows vs {levels['unmatched_mean_log10']:.3f} (SD {levels['unmatched_sd_log10']:.3f}) unmatched (Welch p={levels['welch_pvalue']:.4g}). Censoring rates: matched {cens['matched']['censoring_rate']:.1%} vs unmatched {cens['unmatched']['censoring_rate']:.1%}. Category composition differs (χ² p={result['category_composition']['chi2_pvalue']:.4g}).

{bias_clause}{claim}

**Third pre-declared outcome — underpowered:** with a thin temporal test set, the primary claim reports a bootstrap CI on the RMSE ratio (model / train-only category-median baseline). If that CI spans the 20% reduction threshold, the verdict is **underpowered** (distinct from pass and fail). Pass/fail thresholds (20% RMSE reduction; 72–88% coverage) are unchanged.

**Baseline leakage rule:** category medians for the baseline are fit on the **2011 training wave only**, then applied to 2015 test. Tobit LOQs are read per row from `loq_ppb`.
""".strip()


def amend_preregistration(result: dict) -> None:
    text = PREREG_PATH.read_text(encoding="utf-8")
    amendment = prose_amendment(result)
    pattern = re.compile(
        r"\n## Amendment — OFF match selection bias \(pre-modelling\).*?(?=\n## |\Z)",
        flags=re.S,
    )
    if pattern.search(text):
        text = pattern.sub("\n" + amendment + "\n", text)
    else:
        if not text.endswith("\n"):
            text += "\n"
        text += "\n" + amendment + "\n"
    PREREG_PATH.write_text(text, encoding="utf-8")
    print(f"Amended {PREREG_PATH}")


def compute(df: pd.DataFrame) -> dict:
    unc = df.loc[~df["is_censored"]]
    result = {
        "dataset": str(PRIMARY_CSV.relative_to(ROOT)),
        "match_source": str(CANDIDATES_CSV.relative_to(ROOT)),
        "products": product_level_counts(df),
        "log10_two_sample": two_sample_log10(
            unc.loc[unc["matched"], "log10_ppb"],
            unc.loc[~unc["matched"], "log10_ppb"],
        ),
        "category_composition": category_composition(df),
        "censoring": censoring_rates(df),
        "residual_sd_comparison": residual_sd_comparison(df),
    }
    return result


def main() -> None:
    if not CANDIDATES_CSV.exists():
        raise FileNotFoundError(f"Missing {CANDIDATES_CSV}; run match_off.py first.")
    status = load_match_status(CANDIDATES_CSV)
    df = load_primary_analysis_frame(PRIMARY_CSV)
    df = attach_match_status(df, status)
    result = compute(df)

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT_JSON}")

    resid = result["residual_sd_comparison"]
    row = resid["row_level"]
    prod = resid["product_level"]
    print("\n=== Point 4 — within-category residual SD (log10) ===")
    print("--- row-level ---")
    print(f"full sample:     {row['full_sample_residual_sd_log10']:.4f}")
    print(
        f"matched (vs full-sample medians):   "
        f"{row['matched_residual_sd_vs_full_sample_category_median']:.4f}"
    )
    print(
        f"unmatched (vs full-sample medians): "
        f"{row['unmatched_residual_sd_vs_full_sample_category_median']:.4f}"
    )
    print(
        f"matched (own medians):   "
        f"{row['matched_residual_sd_vs_matched_category_median']:.4f}"
    )
    print(
        f"unmatched (own medians): "
        f"{row['unmatched_residual_sd_vs_unmatched_category_median']:.4f}"
    )
    print(f"full − matched (vs full medians): {row['full_minus_matched_residual_sd']:+.4f}")
    print("--- product-level ---")
    print(f"full sample:     {prod['full_sample_residual_sd_log10']:.4f}")
    print(
        f"matched (vs full-sample medians):   "
        f"{prod['matched_residual_sd_vs_full_sample_category_median']:.4f}"
    )
    print(
        f"unmatched (vs full-sample medians): "
        f"{prod['unmatched_residual_sd_vs_full_sample_category_median']:.4f}"
    )
    print(f"full − matched (vs full medians): {prod['full_minus_matched_residual_sd']:+.4f}")
    print(f"material easier matched sample: {resid['material_easier_matched_sample']}")
    print(f"recommendation: {resid['baseline_recommendation']}")

    amend_preregistration(result)


if __name__ == "__main__":
    main()
