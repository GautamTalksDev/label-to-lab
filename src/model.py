"""L2-regularised Tobit model for log10 acrylamide (left-censored).

All tuning is confined to the 2011 training wave:
  - category fixed effects from train categories only
  - lambda via 5-fold CV on train
  - prediction-interval residual quantiles from CV out-of-fold residuals

2015 is touched only at final evaluation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.model_selection import KFold

from features import FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
FEATURES_TRAIN = ROOT / "data" / "processed" / "features_train.csv"
FEATURES_TEST = ROOT / "data" / "processed" / "features_test.csv"
OUT_DIR = ROOT / "outputs"
PROCESSED_DIR = ROOT / "data" / "processed"

N_BOOTSTRAP = 2000
N_CV_FOLDS = 5
RMSE_RATIO_PASS = 0.80  # ≤0.80 ⇒ ≥20% RMSE reduction
COVERAGE_LO, COVERAGE_HI = 0.72, 0.88
PI_ALPHA = 0.20  # 80% interval → 10th/90th residual quantiles
RNG_SEED = 20260802

# Continuous columns: impute + standardise on train only.
CONTINUOUS_FEATURES = [
    "first_asparagine_source_position",
    "earliest_reducing_sugar_position",
    "n_ingredients",
    "ingredient_list_char_length",
    "fat_100g",
    "sugars_100g",
    "salt_100g",
]


@dataclass
class DesignBundle:
    feature_names: list[str]
    category_levels: list[str]  # train categories used as FE (minus reference)
    reference_category: str
    impute_medians: dict[str, float]
    scale_mean: dict[str, float]
    scale_std: dict[str, float]


@dataclass
class TobitResult:
    beta: np.ndarray
    sigma: float
    feature_names: list[str]
    lambda_: float
    success: bool
    message: str


def _log10_safe(x: np.ndarray | pd.Series) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    return np.log10(np.clip(arr, 1e-12, None))


def prepare_outcomes(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = _log10_safe(df["acrylamide_ppb_numeric"])
    c = _log10_safe(df["loq_ppb"])
    cens = df["is_censored"].astype(bool).to_numpy()
    return y, c, cens


def fit_design(
    train: pd.DataFrame,
    feature_cols: list[str] | None = None,
) -> DesignBundle:
    cols = feature_cols or FEATURE_COLUMNS
    cats = sorted(train["category_raw"].dropna().astype(str).unique().tolist())
    if not cats:
        raise ValueError("No training categories found.")
    reference = cats[0]
    category_levels = cats[1:]

    impute_medians: dict[str, float] = {}
    scale_mean: dict[str, float] = {}
    scale_std: dict[str, float] = {}
    for col in CONTINUOUS_FEATURES:
        if col not in train.columns:
            continue
        med = float(train[col].median(skipna=True))
        if np.isnan(med):
            med = 0.0
        impute_medians[col] = med
        filled = train[col].fillna(med).astype(float)
        mu = float(filled.mean())
        sd = float(filled.std(ddof=0))
        if sd < 1e-12:
            sd = 1.0
        scale_mean[col] = mu
        scale_std[col] = sd

    return DesignBundle(
        feature_names=list(cols),
        category_levels=category_levels,
        reference_category=reference,
        impute_medians=impute_medians,
        scale_mean=scale_mean,
        scale_std=scale_std,
    )


def build_X(df: pd.DataFrame, design: DesignBundle) -> np.ndarray:
    n = len(df)
    blocks: list[np.ndarray] = [np.ones((n, 1))]  # intercept
    names_check: list[str] = ["intercept"]

    for col in design.feature_names:
        if col not in df.columns:
            raise KeyError(f"Missing feature column: {col}")
        series = df[col].astype(float)
        if col in design.impute_medians:
            series = series.fillna(design.impute_medians[col])
            mu = design.scale_mean[col]
            sd = design.scale_std[col]
            vals = ((series.to_numpy() - mu) / sd).reshape(-1, 1)
        else:
            vals = series.fillna(0.0).to_numpy().reshape(-1, 1)
        blocks.append(vals)
        names_check.append(col)

    cat = df["category_raw"].astype(str)
    for level in design.category_levels:
        blocks.append((cat == level).astype(float).to_numpy().reshape(-1, 1))
        names_check.append(f"cat__{level}")

    # Unseen test categories → all zeros (absorb into reference intercept).
    X = np.hstack(blocks)
    return X


def design_matrix_names(design: DesignBundle) -> list[str]:
    return (
        ["intercept"]
        + list(design.feature_names)
        + [f"cat__{c}" for c in design.category_levels]
    )


def tobit_neg_loglik(
    params: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    c: np.ndarray,
    cens: np.ndarray,
    lam: float,
    penalty_mask: np.ndarray,
) -> float:
    beta = params[:-1]
    log_sigma = params[-1]
    # Keep sigma in a stable range.
    sigma = float(np.exp(np.clip(log_sigma, -8.0, 4.0)))
    mu = X @ beta
    nll = 0.0

    unc = ~cens
    if np.any(unc):
        z = (y[unc] - mu[unc]) / sigma
        nll -= float(np.sum(stats.norm.logpdf(z) - np.log(sigma)))

    if np.any(cens):
        zc = (c[cens] - mu[cens]) / sigma
        # Left-censoring: P(Y* <= c) = Φ((c - μ)/σ)
        nll -= float(np.sum(stats.norm.logcdf(zc)))

    nll += float(lam * np.sum(beta[penalty_mask] ** 2))
    if not np.isfinite(nll):
        return 1e12
    return nll


def fit_tobit(
    X: np.ndarray,
    y: np.ndarray,
    c: np.ndarray,
    cens: np.ndarray,
    lam: float,
    *,
    warm_start: np.ndarray | None = None,
) -> TobitResult:
    n_params = X.shape[1] + 1
    penalty_mask = np.ones(X.shape[1], dtype=bool)
    penalty_mask[0] = False  # do not shrink intercept

    if warm_start is not None and len(warm_start) == n_params:
        x0 = warm_start.copy()
    else:
        # OLS-ish start on uncensored rows when available.
        x0 = np.zeros(n_params)
        unc = ~cens
        if unc.sum() >= X.shape[1]:
            try:
                beta0, _, _, _ = np.linalg.lstsq(X[unc], y[unc], rcond=None)
                x0[:-1] = beta0
                resid = y[unc] - X[unc] @ beta0
                x0[-1] = np.log(max(float(np.std(resid, ddof=1)), 1e-3))
            except np.linalg.LinAlgError:
                x0[-1] = np.log(max(float(np.std(y[unc])) if unc.any() else 0.5, 1e-3))
        else:
            x0[0] = float(np.median(y))
            x0[-1] = np.log(max(float(np.std(y)) if len(y) > 1 else 0.5, 1e-3))

    opt = optimize.minimize(
        tobit_neg_loglik,
        x0,
        args=(X, y, c, cens, lam, penalty_mask),
        method="L-BFGS-B",
        options={"maxiter": 500, "ftol": 1e-8},
    )
    beta = opt.x[:-1]
    sigma = float(np.exp(np.clip(opt.x[-1], -8.0, 4.0)))
    return TobitResult(
        beta=beta,
        sigma=sigma,
        feature_names=[],
        lambda_=lam,
        success=bool(opt.success),
        message=str(opt.message),
    )


def predict_mu(result: TobitResult, X: np.ndarray) -> np.ndarray:
    return X @ result.beta


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def train_category_medians(train: pd.DataFrame) -> dict[str, float]:
    y = _log10_safe(train["acrylamide_ppb_numeric"])
    tmp = train.assign(_y=y)
    med = tmp.groupby("category_raw")["_y"].median().to_dict()
    overall = float(np.median(y))
    med["__overall__"] = overall
    return {str(k): float(v) for k, v in med.items()}


def baseline_predict(
    df: pd.DataFrame, medians: dict[str, float]
) -> np.ndarray:
    overall = medians["__overall__"]
    return df["category_raw"].astype(str).map(lambda c: medians.get(c, overall)).to_numpy(
        dtype=float
    )


def choose_lambda_cv(
    X: np.ndarray,
    y: np.ndarray,
    c: np.ndarray,
    cens: np.ndarray,
    lambdas: np.ndarray,
    *,
    n_folds: int = N_CV_FOLDS,
    seed: int = RNG_SEED,
) -> tuple[float, dict[float, float], np.ndarray]:
    """Return best lambda, CV RMSE curve, and OOF residuals at best lambda."""
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    cv_scores: dict[float, float] = {}
    # Store OOF predictions per lambda to recover residuals at the winner.
    oof_pred_by_lam: dict[float, np.ndarray] = {
        float(lam): np.full(len(y), np.nan) for lam in lambdas
    }

    for lam in lambdas:
        lam_f = float(lam)
        fold_rms = []
        for train_idx, val_idx in kf.split(X):
            fit = fit_tobit(
                X[train_idx], y[train_idx], c[train_idx], cens[train_idx], lam_f
            )
            pred = predict_mu(fit, X[val_idx])
            oof_pred_by_lam[lam_f][val_idx] = pred
            fold_rms.append(rmse(y[val_idx], pred))
        cv_scores[lam_f] = float(np.mean(fold_rms))

    best_lam = min(cv_scores, key=cv_scores.get)
    oof_resid = y - oof_pred_by_lam[best_lam]
    return best_lam, cv_scores, oof_resid


def residual_interval_offsets(oof_residuals: np.ndarray) -> tuple[float, float]:
    r = oof_residuals[np.isfinite(oof_residuals)]
    if len(r) < 10:
        # Fallback: wide interval if CV residuals are pathological.
        return -1.0, 1.0
    lo = float(np.quantile(r, PI_ALPHA / 2))
    hi = float(np.quantile(r, 1.0 - PI_ALPHA / 2))
    return lo, hi


def bootstrap_rmse_ratio(
    y: np.ndarray,
    y_model: np.ndarray,
    y_base: np.ndarray,
    *,
    n_boot: int = N_BOOTSTRAP,
    seed: int = RNG_SEED,
) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y)
    ratios = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        rm = rmse(y[idx], y_model[idx])
        rb = rmse(y[idx], y_base[idx])
        ratios[b] = rm / rb if rb > 1e-12 else np.nan
    ratios = ratios[np.isfinite(ratios)]
    point = rmse(y, y_model) / rmse(y, y_base)
    lo, hi = np.quantile(ratios, [0.025, 0.975])
    return {
        "rmse_ratio": float(point),
        "rmse_ratio_ci95_lo": float(lo),
        "rmse_ratio_ci95_hi": float(hi),
        "n_bootstrap": int(len(ratios)),
    }


def verdict_from_ratio_ci(ci_lo: float, ci_hi: float) -> str:
    """PASS / FAIL / UNDERPOWERED per committed preregistration rules."""
    thr = RMSE_RATIO_PASS
    if ci_hi <= thr:
        return "PASS"
    if ci_lo > thr:
        return "FAIL"
    return "UNDERPOWERED"


def run() -> dict:
    train = pd.read_csv(FEATURES_TRAIN)
    test = pd.read_csv(FEATURES_TEST)
    if train.empty or test.empty:
        raise RuntimeError("Empty features_train/features_test — run features.py first.")

    design = fit_design(train)
    X_train = build_X(train, design)
    X_test = build_X(test, design)
    names = design_matrix_names(design)

    y_tr, c_tr, cens_tr = prepare_outcomes(train)
    y_te, c_te, cens_te = prepare_outcomes(test)

    lambdas = np.logspace(-4, 2, 16)
    best_lam, cv_scores, oof_resid = choose_lambda_cv(
        X_train, y_tr, c_tr, cens_tr, lambdas
    )
    print(f"CV-selected lambda={best_lam:.6g} (train-only 5-fold)")
    print("CV RMSE by lambda (top 5):")
    for lam, score in sorted(cv_scores.items(), key=lambda kv: kv[1])[:5]:
        print(f"  lambda={lam:.6g}  cv_rmse={score:.4f}")

    q_lo, q_hi = residual_interval_offsets(oof_resid)
    print(f"80% PI residual offsets from CV OOF: [{q_lo:.4f}, {q_hi:.4f}]")

    final = fit_tobit(X_train, y_tr, c_tr, cens_tr, best_lam)
    final.feature_names = names
    print(f"Final Tobit fit success={final.success} sigma={final.sigma:.4f}")

    mu_te = predict_mu(final, X_test)
    pi_lo = mu_te + q_lo
    pi_hi = mu_te + q_hi

    medians = train_category_medians(train)
    base_te = baseline_predict(test, medians)

    rmse_model = rmse(y_te, mu_te)
    rmse_base = rmse(y_te, base_te)
    boot = bootstrap_rmse_ratio(y_te, mu_te, base_te)
    verdict = verdict_from_ratio_ci(boot["rmse_ratio_ci95_lo"], boot["rmse_ratio_ci95_hi"])

    covered = (y_te >= pi_lo) & (y_te <= pi_hi)
    coverage = float(np.mean(covered))
    coverage_ok = COVERAGE_LO <= coverage <= COVERAGE_HI

    metrics = {
        "model": "L2_Tobit_log10",
        "n_train_rows": int(len(train)),
        "n_test_rows": int(len(test)),
        "n_features": int(len(design.feature_names)),
        "n_category_fe": int(len(design.category_levels)),
        "reference_category": design.reference_category,
        "lambda": best_lam,
        "sigma": final.sigma,
        "rmse_model_log10": rmse_model,
        "rmse_category_median_baseline_log10": rmse_base,
        "rmse_efsa_baseline": np.nan,  # EFSA numbers still TODO placeholders
        "rmse_ratio_model_over_baseline": boot["rmse_ratio"],
        "rmse_ratio_ci95_lo": boot["rmse_ratio_ci95_lo"],
        "rmse_ratio_ci95_hi": boot["rmse_ratio_ci95_hi"],
        "rmse_reduction_pct": (1.0 - boot["rmse_ratio"]) * 100.0,
        "pi_80_coverage": coverage,
        "pi_80_coverage_in_band_72_88": coverage_ok,
        "pi_residual_q10": q_lo,
        "pi_residual_q90": q_hi,
        "primary_verdict": verdict,
        "pass_threshold_rmse_ratio": RMSE_RATIO_PASS,
        "n_bootstrap": boot["n_bootstrap"],
        "cv_folds": N_CV_FOLDS,
    }

    metrics_df = pd.DataFrame([metrics])
    preds = test[
        [
            "product_name_raw",
            "category_raw",
            "survey_wave",
            "acrylamide_ppb_numeric",
            "is_censored",
            "loq_ppb",
            "off_code",
        ]
    ].copy()
    preds["y_true_log10"] = y_te
    preds["y_pred_log10"] = mu_te
    preds["y_baseline_log10"] = base_te
    preds["pi_low"] = pi_lo
    preds["pi_high"] = pi_hi
    preds["in_interval"] = covered

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for directory in (OUT_DIR, PROCESSED_DIR):
        metrics_df.to_csv(directory / "model_metrics.csv", index=False)
        preds.to_csv(directory / "predictions.csv", index=False)

    # Persist CV curve + coefficients for audit.
    coef = pd.DataFrame({"feature": names, "coefficient": final.beta})
    coef.to_csv(OUT_DIR / "model_coefficients.csv", index=False)
    (OUT_DIR / "model_cv_lambda.json").write_text(
        json.dumps(
            {
                "best_lambda": best_lam,
                "cv_rmse_by_lambda": {str(k): v for k, v in cv_scores.items()},
                "pi_offsets_from_cv_residuals": {"q10": q_lo, "q90": q_hi},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print("\n=== Test evaluation (2015) ===")
    print(f"RMSE model:     {rmse_model:.4f}")
    print(f"RMSE baseline:  {rmse_base:.4f}")
    print(
        f"RMSE ratio:     {boot['rmse_ratio']:.4f} "
        f"[{boot['rmse_ratio_ci95_lo']:.4f}, {boot['rmse_ratio_ci95_hi']:.4f}]"
    )
    print(f"Reduction:      {(1.0 - boot['rmse_ratio']) * 100:.1f}%")
    print(f"80% PI cover:   {coverage:.1%} (band 72–88%: {coverage_ok})")
    print(f"VERDICT:        {verdict}")
    return metrics


def main() -> None:
    run()


if __name__ == "__main__":
    main()
