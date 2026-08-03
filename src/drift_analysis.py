"""Pre-specified temporal drift analysis (no model refitting).

Single analysis on the matched modelling sample (features_train / features_test):

1. For every category present in both 2011 and 2015 waves:
   median log10 acrylamide, shift (2015 − 2011) with bootstrap 95% CI, and n.

2. Drift cost: RMSE on 2015 of a 2011-category-median baseline vs an
   oracle 2015-category-median baseline. The gap is the cost of temporal
   drift under the committed train-wave baseline rule.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FEATURES_TRAIN = ROOT / "data" / "processed" / "features_train.csv"
FEATURES_TEST = ROOT / "data" / "processed" / "features_test.csv"
OUT_JSON = ROOT / "outputs" / "drift.json"
OUT_CSV = ROOT / "outputs" / "drift_table.csv"
OUT_MD = ROOT / "outputs" / "drift_table.md"

N_BOOTSTRAP = 2000
RNG_SEED = 20260802


def log10_ppb(series: pd.Series) -> np.ndarray:
    return np.log10(np.clip(series.astype(float).to_numpy(), 1e-12, None))


def category_medians(df: pd.DataFrame, y: np.ndarray) -> dict[str, float]:
    tmp = pd.DataFrame({"category_raw": df["category_raw"].astype(str), "y": y})
    med = tmp.groupby("category_raw")["y"].median().to_dict()
    med["__overall__"] = float(np.median(y))
    return {str(k): float(v) for k, v in med.items()}


def predict_from_medians(df: pd.DataFrame, medians: dict[str, float]) -> np.ndarray:
    overall = medians["__overall__"]
    return (
        df["category_raw"]
        .astype(str)
        .map(lambda c: medians.get(c, overall))
        .to_numpy(dtype=float)
    )


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def bootstrap_median_shift(
    y_2011: np.ndarray,
    y_2015: np.ndarray,
    *,
    n_boot: int = N_BOOTSTRAP,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Bootstrap CI for median_2015 − median_2011 (resample within each wave)."""
    n1, n5 = len(y_2011), len(y_2015)
    point = float(np.median(y_2015) - np.median(y_2011))
    if n1 < 1 or n5 < 1:
        return {
            "shift_log10": point,
            "shift_ci95_lo": float("nan"),
            "shift_ci95_hi": float("nan"),
        }

    shifts = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        s1 = y_2011[rng.integers(0, n1, size=n1)]
        s5 = y_2015[rng.integers(0, n5, size=n5)]
        shifts[b] = float(np.median(s5) - np.median(s1))
    lo, hi = np.quantile(shifts, [0.025, 0.975])
    return {
        "shift_log10": point,
        "shift_ci95_lo": float(lo),
        "shift_ci95_hi": float(hi),
    }


def category_drift_rows(
    train: pd.DataFrame,
    test: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
    *,
    rng: np.random.Generator,
) -> list[dict]:
    cats_train = set(train["category_raw"].astype(str))
    cats_test = set(test["category_raw"].astype(str))
    shared = sorted(cats_train & cats_test)

    rows: list[dict] = []
    for cat in shared:
        m1 = train["category_raw"].astype(str) == cat
        m5 = test["category_raw"].astype(str) == cat
        y1 = y_train[m1.to_numpy()]
        y5 = y_test[m5.to_numpy()]
        shift = bootstrap_median_shift(y1, y5, rng=rng)
        rows.append(
            {
                "category_raw": cat,
                "n_2011": int(m1.sum()),
                "n_2015": int(m5.sum()),
                "median_log10_2011": float(np.median(y1)),
                "median_log10_2015": float(np.median(y5)),
                **shift,
            }
        )
    return rows


def drift_cost(
    train: pd.DataFrame,
    test: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """2011-median baseline RMSE on 2015 vs oracle 2015-median RMSE on 2015."""
    med_2011 = category_medians(train, y_train)
    med_2015 = category_medians(test, y_test)
    pred_train_wave = predict_from_medians(test, med_2011)
    pred_oracle = predict_from_medians(test, med_2015)
    rmse_2011 = rmse(y_test, pred_train_wave)
    rmse_oracle = rmse(y_test, pred_oracle)
    return {
        "n_test": int(len(test)),
        "rmse_2011_category_median_on_2015": rmse_2011,
        "rmse_2015_oracle_category_median_on_2015": rmse_oracle,
        "drift_cost_rmse": rmse_2011 - rmse_oracle,
        "drift_cost_rmse_ratio_vs_oracle": (
            rmse_2011 / rmse_oracle if rmse_oracle > 1e-12 else float("nan")
        ),
    }


def format_markdown_table(rows: list[dict], cost: dict) -> str:
    lines = [
        "# Temporal category drift (matched modelling sample)",
        "",
        "Median log10 acrylamide (ppb) by FDA category present in both waves. "
        "Shift = 2015 − 2011; 95% CI from 2000 within-wave bootstrap resamples.",
        "",
        "| Category | n 2011 | n 2015 | Median 2011 | Median 2015 | Shift | 95% CI |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        ci = f"[{r['shift_ci95_lo']:.3f}, {r['shift_ci95_hi']:.3f}]"
        lines.append(
            f"| {r['category_raw']} | {r['n_2011']} | {r['n_2015']} | "
            f"{r['median_log10_2011']:.3f} | {r['median_log10_2015']:.3f} | "
            f"{r['shift_log10']:+.3f} | {ci} |"
        )
    lines.extend(
        [
            "",
            "## Drift cost (2015 holdout)",
            "",
            f"- RMSE, 2011 category-median baseline on 2015: "
            f"**{cost['rmse_2011_category_median_on_2015']:.4f}**",
            f"- RMSE, 2015 oracle category-median on 2015: "
            f"**{cost['rmse_2015_oracle_category_median_on_2015']:.4f}**",
            f"- Drift cost (gap): **{cost['drift_cost_rmse']:.4f}** "
            f"({cost['drift_cost_rmse_ratio_vs_oracle']:.3f}× oracle)",
            "",
        ]
    )
    return "\n".join(lines)


def run() -> dict:
    train = pd.read_csv(FEATURES_TRAIN)
    test = pd.read_csv(FEATURES_TEST)
    if train.empty or test.empty:
        raise RuntimeError("Empty features — run features.py first.")

    y_train = log10_ppb(train["acrylamide_ppb_numeric"])
    y_test = log10_ppb(test["acrylamide_ppb_numeric"])
    rng = np.random.default_rng(RNG_SEED)

    rows = category_drift_rows(train, test, y_train, y_test, rng=rng)
    cost = drift_cost(train, test, y_train, y_test)

    # Categories in only one wave (reported for transparency; not in shift table).
    only_2011 = sorted(
        set(train["category_raw"].astype(str)) - set(test["category_raw"].astype(str))
    )
    only_2015 = sorted(
        set(test["category_raw"].astype(str)) - set(train["category_raw"].astype(str))
    )

    payload = {
        "analysis": "temporal_category_drift",
        "sample": "matched_modelling_features",
        "n_train_2011": int(len(train)),
        "n_test_2015": int(len(test)),
        "n_shared_categories": len(rows),
        "categories_only_2011": only_2011,
        "categories_only_2015": only_2015,
        "n_bootstrap": N_BOOTSTRAP,
        "seed": RNG_SEED,
        "shift_definition": "median_log10_2015_minus_median_log10_2011",
        "category_shifts": rows,
        "drift_cost": cost,
        "note": (
            "No model refitting. Drift cost isolates how much worse a locked "
            "2011 category-median baseline is than an infeasible 2015 oracle "
            "median on the same 2015 matched holdout."
        ),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    table = pd.DataFrame(rows)
    # Paper-friendly column order.
    table = table[
        [
            "category_raw",
            "n_2011",
            "n_2015",
            "median_log10_2011",
            "median_log10_2015",
            "shift_log10",
            "shift_ci95_lo",
            "shift_ci95_hi",
        ]
    ]
    table.to_csv(OUT_CSV, index=False)
    OUT_MD.write_text(format_markdown_table(rows, cost), encoding="utf-8")

    print(f"Shared categories: {len(rows)}")
    print(
        f"RMSE 2011-median→2015: {cost['rmse_2011_category_median_on_2015']:.4f}"
    )
    print(
        f"RMSE 2015-oracle→2015: {cost['rmse_2015_oracle_category_median_on_2015']:.4f}"
    )
    print(f"Drift cost (gap):      {cost['drift_cost_rmse']:.4f}")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_CSV}")
    print(f"Wrote {OUT_MD}")
    return payload


def main() -> None:
    run()


if __name__ == "__main__":
    main()
