"""Ingest the FDA 2011/2015 acrylamide survey as the PRIMARY study dataset.

The cleaned CSV (exported from FDA xlsx survey tables) is validated and
written to data/raw/fda_acrylamide_2011_2015.csv.

The older 2002–2006 scrape (data/raw/fda_acrylamide.csv) is retained only as
an external sanity-check corpus — not for train/test or primary modelling.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "fda_acrylamide_2011_2015.csv"
OUTPUT_PATH = ROOT / "data" / "raw" / "fda_acrylamide_2011_2015.csv"

REQUIRED_COLUMNS = [
    "category_raw",
    "product_name_raw",
    "ppb_raw",
    "survey_wave",
    "is_censored",
    "censoring_direction",
    "acrylamide_ppb_numeric",
    "loq_ppb",
    "source",
]


def ingest(source: Path = DEFAULT_SOURCE, dest: Path = OUTPUT_PATH) -> pd.DataFrame:
    if not source.exists():
        raise FileNotFoundError(
            f"Missing primary FDA file: {source}. "
            "Place fda_acrylamide_2011_2015.csv at the project root."
        )
    df = pd.read_csv(source)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Primary FDA file missing columns: {missing}")

    out = df[REQUIRED_COLUMNS].copy()
    out["survey_wave"] = pd.to_numeric(out["survey_wave"], errors="raise").astype(int)
    out["is_censored"] = out["is_censored"].astype(bool)
    out["acrylamide_ppb_numeric"] = pd.to_numeric(
        out["acrylamide_ppb_numeric"], errors="raise"
    )
    out["loq_ppb"] = pd.to_numeric(out["loq_ppb"], errors="coerce")

    dest.parent.mkdir(parents=True, exist_ok=True)
    # Write via pandas so dtypes/normalisation are explicit (not a raw copy).
    out.to_csv(dest, index=False)
    print(
        f"Wrote PRIMARY dataset {dest} "
        f"({len(out):,} rows; waves={sorted(out['survey_wave'].unique().tolist())}; "
        f"unique products={out['product_name_raw'].nunique():,})"
    )
    return out


def main() -> None:
    ingest()


if __name__ == "__main__":
    main()
