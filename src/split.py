"""Temporal train/test split for the PRIMARY FDA 2011–2015 study.

Train = survey_wave 2011, test = survey_wave 2015.
Excludes breads/bakery and coffee (ground) from primary analysis.
Writes data/processed/train.csv and test.csv, prints SHA256 of test.csv,
and amends PREREGISTRATION.md with TEST_SET_HASH (thresholds unchanged).
"""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from variance_decomposition import EXCLUDED_CATEGORY_PREFIXES, is_primary_category  # noqa: E402

PRIMARY_CSV = ROOT / "data" / "raw" / "fda_acrylamide_2011_2015.csv"
TRAIN_PATH = ROOT / "data" / "processed" / "train.csv"
TEST_PATH = ROOT / "data" / "processed" / "test.csv"
PREREG_PATH = ROOT / "PREREGISTRATION.md"

TEST_SET_HASH_MARKER = "TEST_SET_HASH"


def load_primary_analysis(path: Path = PRIMARY_CSV) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df.loc[df["category_raw"].map(is_primary_category)].copy()


def split_temporal(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = df.loc[df["survey_wave"] == 2011].reset_index(drop=True)
    test = df.loc[df["survey_wave"] == 2015].reset_index(drop=True)
    if train.empty or test.empty:
        raise ValueError(
            f"Temporal split failed: train={len(train)} test={len(test)}. "
            "Expected survey_wave values 2011 and 2015."
        )
    return train, test


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def amend_preregistration(test_hash: str, train_n: int, test_n: int) -> None:
    """Insert/update TEST_SET_HASH and amendment note; do not touch thresholds."""
    text = PREREG_PATH.read_text(encoding="utf-8")
    amendment = f"""
## Amendment — 2011/2015 temporal holdout (2026-08-02)

**Status:** Amended before modelling (thresholds unchanged).

Primary analysis uses the FDA individual-product survey waves **2011 (train)**
and **2015 (test)** from `data/raw/fda_acrylamide_2011_2015.csv`
({train_n} train rows / {test_n} test rows after exclusions). The 2002–2006
scrape remains an external sanity-check corpus only (no replicates; temporally
stale).

**Exclusions from primary analysis (noise-floor grounds):**
categories matching {list(EXCLUDED_CATEGORY_PREFIXES)}.

**TEST_SET_HASH:** `{test_hash}`

SHA-256 of `data/processed/test.csv` (frozen temporal holdout). Recompute with
`sha256sum data/processed/test.csv` after any accidental rewrite.

Success threshold (≥20% RMSE reduction vs EFSA category-median baseline) and
secondary coverage band (72–88%) are **unchanged**.
""".strip()

    # Replace a previous amendment block if present; else append.
    pattern = re.compile(
        r"\n## Amendment — 2011/2015 temporal holdout.*?(?=\n## |\Z)",
        flags=re.S,
    )
    if pattern.search(text):
        text = pattern.sub("\n" + amendment + "\n", text)
    else:
        if not text.endswith("\n"):
            text += "\n"
        text += "\n" + amendment + "\n"

    # Keep a machine-grepable one-liner near the top status block.
    hash_line = f"**{TEST_SET_HASH_MARKER}:** `{test_hash}`"
    if TEST_SET_HASH_MARKER in text.split("## Amendment", 1)[0]:
        text = re.sub(
            rf"\*\*{TEST_SET_HASH_MARKER}:\*\* `[0-9a-f]+`",
            hash_line,
            text,
            count=1,
        )
    else:
        text = text.replace(
            "**Date:** 2026-08-02",
            f"**Date:** 2026-08-02  \n{hash_line}",
            1,
        )

    # Clarify test-set policy without altering metric thresholds.
    text = text.replace(
        "The test set is frozen before any modelling. It is committed and dated with this preregistration.",
        "The test set is the 2015 survey wave (temporal holdout), frozen before any "
        "modelling. Its SHA-256 is recorded as TEST_SET_HASH below and in the amendment.",
    )

    PREREG_PATH.write_text(text, encoding="utf-8")
    print(f"Amended {PREREG_PATH} with {TEST_SET_HASH_MARKER}={test_hash}")


def main() -> None:
    if not PRIMARY_CSV.exists():
        raise FileNotFoundError(
            f"Missing {PRIMARY_CSV}; run src/ingest_fda_xlsx.py first."
        )
    df = load_primary_analysis(PRIMARY_CSV)
    train, test = split_temporal(df)

    TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(TRAIN_PATH, index=False)
    test.to_csv(TEST_PATH, index=False)

    digest = sha256_file(TEST_PATH)
    print(f"Wrote {TRAIN_PATH} ({len(train):,} rows)")
    print(f"Wrote {TEST_PATH} ({len(test):,} rows)")
    print(f"SHA256(test.csv)={digest}")
    amend_preregistration(digest, len(train), len(test))


if __name__ == "__main__":
    main()
