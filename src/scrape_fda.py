"""Scrape FDA acrylamide survey HTML tables into a tidy CSV.

General LOQ is 10 ppb; ~1 ppb for brewed coffee (FDA footnote on survey pages).
Values like "<10" or "ND" are LEFT-CENSORED: not zero and not silently dropped.
"""

from __future__ import annotations

import re
import time
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

USER_AGENT = (
    "label-to-lab/0.1 (academic research; acrylamide preregistration study; "
    "contact: local-dev)"
)
REQUEST_DELAY_SEC = 2.0

SOURCES = [
    {
        "url": (
            "https://www.fda.gov/food/process-contaminants-food/"
            "survey-data-acrylamide-food"
        ),
        "source": "fda_individual_food_products",
        "kind": "individual",
    },
    {
        "url": (
            "https://www.fda.gov/food/process-contaminants-food/"
            "survey-data-acrylamide-food-total-diet-study-results"
        ),
        "source": "fda_total_diet_study",
        "kind": "tds",
    },
]

OUTPUT_PATH = Path("data/raw/fda_acrylamide.csv")

# Year labels for individual-product accordion tables (document order).
INDIVIDUAL_TABLE_YEARS = [2004, 2003, 2003, 2002]

FOODISH_SECOND_TOKENS = {
    "bread",
    "cereal",
    "coffee",
    "chips",
    "cookie",
    "cookies",
    "crackers",
    "fries",
    "pie",
    "cake",
    "candy",
    "candies",
    "chocolate",
    "milk",
    "juice",
    "soup",
    "sauce",
    "beans",
    "rice",
    "pasta",
    "potato",
    "potatoes",
    "apple",
    "apples",
    "baby",
    "infant",
    "formula",
    "food",
    "foods",
    "snack",
    "snacks",
    "toasted",
    "fresh",
    "frozen",
    "canned",
    "organic",
    "original",
    "classic",
    "regular",
    "light",
    "dark",
    "white",
    "wheat",
    "whole",
}


def fetch_html(url: str, session: requests.Session) -> str:
    resp = session.get(url, timeout=60)
    resp.raise_for_status()
    return resp.text


def extract_year_from_heading(text: str) -> int | None:
    m = re.search(r"\b(20\d{2})\b", text)
    if m:
        return int(m.group(1))
    m = re.search(r"\bFY\s*0?(\d{2})\b", text, flags=re.I)
    if m:
        yy = int(m.group(1))
        return 2000 + yy if yy < 100 else yy
    return None


def guess_brand(product_name: str) -> str:
    """Best-effort brand from a product string; empty when none is plausible."""
    name = re.sub(r"\s+", " ", str(product_name)).strip()
    if not name or "," in name.split()[0]:
        # TDS-style "Butter, regular..." has no brand.
        if "," in name:
            return ""
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9&'.\-]*", name)
    if not tokens:
        return ""
    brand = [tokens[0]]
    if len(tokens) > 1:
        second = tokens[1]
        if second[:1].isupper() and second.lower() not in FOODISH_SECOND_TOKENS:
            brand.append(second)
    return " ".join(brand)


def is_brewed_coffee(product_name: str, category_raw: str = "") -> bool:
    blob = f"{product_name} {category_raw}".lower()
    return "brewed" in blob and "coffee" in blob


def parse_acrylamide_value(
    raw: object,
    *,
    product_name: str = "",
    category_raw: str = "",
) -> tuple[str, float | None, bool, str | None]:
    """Return (raw_str, numeric, is_censored, censoring_direction).

    Left-censored values keep the detection limit in acrylamide_ppb_numeric.
    Never coerce censored values to zero.
    """
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return "", None, False, None

    text = str(raw).strip()
    if text == "" or text.lower() in {"nan", "none"}:
        return "", None, False, None

    # Not analysed / blank placeholders on FDA pages.
    if text in {"X", "x", "<>"} or text.upper() == "NA":
        return text, None, False, None

    # Drop footnote markers such as ** but keep the token for raw output.
    cleaned = re.sub(r"\*+$", "", text).strip()

    # Explicit inequality censoring, e.g. "<10", "< 10", ">100".
    ineq = re.fullmatch(r"([<>]=?)\s*(\d+(?:\.\d+)?)", cleaned)
    if ineq:
        op, num_s = ineq.group(1), ineq.group(2)
        limit = float(num_s)
        if op.startswith("<"):
            return text, limit, True, "left"
        if op.startswith(">"):
            return text, limit, True, "right"

    # ND / not detected: left-censored at method LOQ.
    # General LOQ is 10 ppb but ~1 ppb for brewed coffee.
    if cleaned.upper() == "ND":
        loq = 1.0 if is_brewed_coffee(product_name, category_raw) else 10.0
        return text, loq, True, "left"

    num = re.fullmatch(r"(\d+(?:\.\d+)?)", cleaned)
    if num:
        return text, float(num.group(1)), False, None

    # Unrecognised token: keep raw, do not silently coerce.
    return text, None, False, None


def normalize_individual_table(
    df: pd.DataFrame,
    *,
    source: str,
    table_year: int,
) -> pd.DataFrame:
    cols = list(df.columns)
    acryl_cols = [c for c in cols if "acrylamide" in str(c).lower()]
    if not acryl_cols:
        return pd.DataFrame()
    acryl_col = acryl_cols[0]
    product_cols = [c for c in cols if c != acryl_col]
    if not product_cols:
        return pd.DataFrame()

    name_col = product_cols[-1]
    category_cols = product_cols[:-1]

    rows: list[dict] = []
    for _, rec in df.iterrows():
        product_name = rec[name_col]
        if pd.isna(product_name) or str(product_name).strip() == "":
            continue
        # Skip repeated header-like rows.
        if str(product_name).strip().lower() in {"product", "food description"}:
            continue

        cat_parts: list[str] = []
        for c in category_cols:
            val = rec[c]
            if pd.isna(val):
                continue
            s = str(val).strip()
            if s and s not in cat_parts:
                cat_parts.append(s)
        category_raw = " | ".join(cat_parts)
        product_name_raw = str(product_name).strip()
        raw_val = rec[acryl_col]
        raw_str, numeric, censored, direction = parse_acrylamide_value(
            raw_val,
            product_name=product_name_raw,
            category_raw=category_raw,
        )
        rows.append(
            {
                "source": source,
                "table_year": table_year,
                "product_name_raw": product_name_raw,
                "brand_guess": guess_brand(product_name_raw),
                "category_raw": category_raw,
                "acrylamide_ppb_raw": raw_str,
                "acrylamide_ppb_numeric": numeric,
                "is_censored": censored,
                "censoring_direction": direction,
                "sample_year": table_year,
            }
        )
    return pd.DataFrame(rows)


def normalize_tds_table(
    df: pd.DataFrame,
    *,
    source: str,
    fallback_year: int | None,
) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    work = df.copy()
    # First rows often repeat header labels (FY0x / Market Basket N).
    table_year = fallback_year
    if len(work) >= 1:
        y = extract_year_from_heading(" ".join(map(str, work.iloc[0].tolist())))
        if y is not None:
            table_year = y
    if table_year is None:
        table_year = fallback_year or 0

    # Drop banner / section rows without a food description.
    desc_col = next(
        (c for c in work.columns if "description" in str(c).lower()),
        None,
    )
    cat_col = next(
        (c for c in work.columns if "category" in str(c).lower()),
        work.columns[0],
    )
    if desc_col is None:
        return pd.DataFrame()

    value_cols = [
        c
        for c in work.columns
        if "acrylamide" in str(c).lower() or str(c).lower().startswith("market")
    ]
    if not value_cols:
        value_cols = [
            c
            for c in work.columns
            if c not in {cat_col, desc_col}
            and "food #" not in str(c).lower()
            and "food ;#" not in str(c).lower()
            and "tds food" not in str(c).lower()
        ]

    rows: list[dict] = []
    for _, rec in work.iterrows():
        desc = rec[desc_col]
        if pd.isna(desc):
            continue
        product_name_raw = str(desc).strip()
        if product_name_raw.lower() in {
            "",
            "food description",
            "nan",
        }:
            continue
        category_raw = "" if pd.isna(rec[cat_col]) else str(rec[cat_col]).strip()
        if category_raw.lower() in {"tds food category", "nan"}:
            continue
        # Category band rows sometimes repeat the category with empty measures only.
        if product_name_raw == category_raw:
            continue

        for vc in value_cols:
            raw_val = rec[vc]
            # Skip FY / Market Basket header cells retained in the body.
            if isinstance(raw_val, str) and (
                raw_val.upper().startswith("FY")
                or "market basket" in raw_val.lower()
            ):
                continue
            raw_str, numeric, censored, direction = parse_acrylamide_value(
                raw_val,
                product_name=product_name_raw,
                category_raw=category_raw,
            )
            if raw_str == "" and numeric is None and not censored:
                # Entirely empty cell.
                if pd.isna(raw_val):
                    continue
            rows.append(
                {
                    "source": source,
                    "table_year": table_year,
                    "product_name_raw": product_name_raw,
                    "brand_guess": guess_brand(product_name_raw),
                    "category_raw": category_raw,
                    "acrylamide_ppb_raw": raw_str,
                    "acrylamide_ppb_numeric": numeric,
                    "is_censored": censored,
                    "censoring_direction": direction,
                    "sample_year": table_year,
                }
            )
    return pd.DataFrame(rows)


def scrape() -> pd.DataFrame:
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    frames: list[pd.DataFrame] = []
    for i, spec in enumerate(SOURCES):
        if i > 0:
            time.sleep(REQUEST_DELAY_SEC)
        html = fetch_html(spec["url"], session)
        # pandas.read_html expects a file-like or URL; feed HTML via StringIO.
        tables = pd.read_html(StringIO(html))

        if spec["kind"] == "individual":
            for t_i, table in enumerate(tables):
                year = (
                    INDIVIDUAL_TABLE_YEARS[t_i]
                    if t_i < len(INDIVIDUAL_TABLE_YEARS)
                    else None
                )
                if year is None:
                    year = 0
                frames.append(
                    normalize_individual_table(
                        table,
                        source=spec["source"],
                        table_year=year,
                    )
                )
        else:
            tds_years = [2003, 2004, 2005, 2006]
            for t_i, table in enumerate(tables):
                frames.append(
                    normalize_tds_table(
                        table,
                        source=spec["source"],
                        fallback_year=tds_years[t_i]
                        if t_i < len(tds_years)
                        else None,
                    )
                )

    if not frames:
        return pd.DataFrame(
            columns=[
                "source",
                "table_year",
                "product_name_raw",
                "brand_guess",
                "category_raw",
                "acrylamide_ppb_raw",
                "acrylamide_ppb_numeric",
                "is_censored",
                "censoring_direction",
                "sample_year",
            ]
        )

    out = pd.concat(frames, ignore_index=True)
    # Drop accidental empties.
    out = out[out["product_name_raw"].astype(str).str.len() > 0].reset_index(drop=True)
    return out


def main() -> None:
    df = scrape()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"rows: {len(df)}")
    print(f"censored: {int(df['is_censored'].fillna(False).sum())}")
    print("null count per column:")
    print(df.isna().sum().to_string())


if __name__ == "__main__":
    main()
