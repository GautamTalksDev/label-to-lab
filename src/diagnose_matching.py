"""Diagnose OFF fuzzy-match degeneracy (token_set_ratio subset artifact).

A healthy brand/product matcher has large top-1 vs top-2 margins and nearly
one distinct OFF code per FDA product. Collapse onto brand pages (many FDA
names → few OFF codes) and mass exact-100.0 scores indicate the scorer is
rewarding token-set containment, not product identity.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES_CSV = ROOT / "data" / "interim" / "match_candidates.csv"
RNG_SEED = 42
N_RANDOM_TRIPLES = 25


def load_top_two(path: Path = CANDIDATES_CSV) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"off_code": str})
    # One row per FDA product name for ranks 1 and 2 (names may repeat across rows).
    top = (
        df.loc[df["candidate_rank"].isin([1, 2])]
        .sort_values(["product_name_raw", "candidate_rank", "score"], ascending=[True, True, False])
        .drop_duplicates(subset=["product_name_raw", "candidate_rank"], keep="first")
    )
    wide = top.pivot_table(
        index="product_name_raw",
        columns="candidate_rank",
        values=["score", "off_code", "off_product_name", "off_brands", "off_match_key"],
        aggfunc="first",
    )
    # Flatten MultiIndex columns: (field, rank) -> field_rank
    wide.columns = [f"{field}_top{int(rank)}" for field, rank in wide.columns]
    wide = wide.reset_index()
    if "score_top1" not in wide.columns:
        raise ValueError("Need candidate_rank 1 for each product_name_raw in match_candidates.csv")
    if "score_top2" not in wide.columns:
        wide["score_top2"] = 0.0
        wide["off_code_top2"] = ""
        wide["off_product_name_top2"] = ""
        wide["off_brands_top2"] = ""
        wide["off_match_key_top2"] = ""
    wide["score_top2"] = wide["score_top2"].fillna(0.0)
    wide["margin"] = wide["score_top1"].astype(float) - wide["score_top2"].astype(float)
    return wide


def print_margin_distribution(margins: pd.Series) -> None:
    print("\n=== Top-1 − top-2 margin distribution ===")
    print(margins.describe(percentiles=[0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]).to_string())
    bins = [-0.01, 0.0, 0.01, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0]
    labels = ["=0 (tie)", "(0,0.01]", "(0.01,1]", "(1,5]", "(5,10]", "(10,25]", "(25,50]", ">50"]
    # Exact ties at 0 are the degeneracy signal.
    cats = pd.cut(margins, bins=bins, labels=labels, include_lowest=True)
    print("\nMargin bins:")
    print(cats.value_counts().sort_index().to_string())
    n = len(margins)
    n_tie = int((margins <= 0).sum())
    n_exact_zero = int((margins == 0).sum())
    print(
        f"\nTies (margin <= 0): {n_tie}/{n} ({n_tie / n:.1%}); "
        f"exact margin==0: {n_exact_zero}/{n} ({n_exact_zero / n:.1%})"
    )


def main() -> None:
    if not CANDIDATES_CSV.exists():
        raise FileNotFoundError(
            f"Missing {CANDIDATES_CSV}; run match_off.py first."
        )

    wide = load_top_two(CANDIDATES_CSV)
    n = len(wide)
    print(f"Loaded top-1/top-2 for {n:,} unique FDA product names from {CANDIDATES_CSV}")

    # 1. Margin distribution
    print_margin_distribution(wide["margin"].astype(float))

    # 2. Exact 100.0 top-1 scores (among all queries, including unmatched score=0)
    top1 = wide["score_top1"].astype(float)
    n_100 = int((top1 == 100.0).sum())
    print("\n=== Exact 100.0 top-1 scores ===")
    print(f"top-1 == 100.0: {n_100}/{n} ({n_100 / n:.1%})")
    print(f"top-1 >= 95:    {int((top1 >= 95).sum())}/{n} ({(top1 >= 95).mean():.1%})")
    print(f"top-1 == 0 (no gated survivor): {int((top1 == 0).sum())}/{n} ({(top1 == 0).mean():.1%})")

    # 3. Distinct OFF codes among top-1 (decisive collapse check)
    matched = wide.loc[top1 > 0].copy()
    codes = matched["off_code_top1"].astype(str)
    codes = codes[codes.notna() & (codes != "") & (codes != "nan") & (codes != "<NA>")]
    n_matched = len(matched)
    n_distinct = int(codes.nunique())
    print("\n=== Distinct OFF codes among top-1 matches (decisive) ===")
    print(f"unique FDA products:              {n}")
    print(f"FDA products with gated match:    {n_matched}")
    print(f"distinct OFF top-1 codes (matched): {n_distinct}")
    if n_matched:
        print(
            f"collapse ratio among matched (FDA/OFF): {n_matched / n_distinct:.2f}×"
            if n_distinct
            else "n/a"
        )
        if n_distinct < n_matched:
            print(
                f"COLLAPSE among matched: {n_matched - n_distinct} FDA products share an "
                f"OFF code ({n_distinct / n_matched:.1%} unique OFF coverage of matches)."
            )
        else:
            print("No collapse among matched: one distinct OFF code per matched FDA product.")
    # Show the most crowded OFF landing pages (exclude empty no-match placeholders).
    crowd = (
        matched.loc[codes.index]
        .groupby(["off_code_top1", "off_product_name_top1", "off_match_key_top1"], dropna=False)
        .size()
        .reset_index(name="n_fda_products")
        .sort_values("n_fda_products", ascending=False)
    )
    print("\nTop 15 OFF codes by # of FDA products landing on them as top-1:")
    print(crowd.head(15).to_string(index=False))

    # 4. 25 random (fda_name, off_name, score) triples
    rng = np.random.default_rng(RNG_SEED)
    idx = rng.choice(n, size=min(N_RANDOM_TRIPLES, n), replace=False)
    sample = wide.iloc[idx][
        ["product_name_raw", "off_product_name_top1", "off_brands_top1", "score_top1", "margin"]
    ]
    print(f"\n=== {len(sample)} random (fda_name, off_name, score) triples ===")
    for _, row in sample.iterrows():
        brand = "" if pd.isna(row["off_brands_top1"]) else str(row["off_brands_top1"])
        off_name = "" if pd.isna(row["off_product_name_top1"]) else str(row["off_product_name_top1"])
        off_disp = f"{off_name}" + (f" [{brand}]" if brand else "")
        print(
            f"  FDA: {row['product_name_raw']!r}\n"
            f"  OFF: {off_disp!r}\n"
            f"  score={float(row['score_top1']):.1f}  margin={float(row['margin']):.1f}\n"
        )


if __name__ == "__main__":
    main()
