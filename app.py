"""Label-to-Lab review + export UI (Streamlit)."""

from __future__ import annotations

import io
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
FDA_CSV = ROOT / "data" / "raw" / "fda_acrylamide_2011_2015.csv"
LEGACY_FDA_CSV = ROOT / "data" / "raw" / "fda_acrylamide.csv"
CANDIDATES_CSV = ROOT / "data" / "interim" / "match_candidates.csv"
OFF_US_PARQUET = ROOT / "data" / "interim" / "off_us.parquet"
CONFIRMED_CSV = ROOT / "data" / "processed" / "confirmed_matches.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
PREREG_PATH = ROOT / "PREREGISTRATION.md"
METRICS_CSV = PROCESSED_DIR / "model_metrics.csv"
PREDICTIONS_CSV = PROCESSED_DIR / "predictions.csv"

NO_MATCH = "__no_match__"
ACCENT = "#0F6E56"
ACCENT_MUTED = "#5B8F7E"
CENSORED_COLOR = "#B35C1E"
COVERAGE_LO, COVERAGE_HI = 0.72, 0.88

CONFIRMED_COLUMNS = [
    "fda_row_id",
    "product_name_raw",
    "category_raw",
    "acrylamide_ppb_raw",
    "acrylamide_ppb_numeric",
    "is_censored",
    "censoring_direction",
    "decision",
    "off_code",
    "off_product_name",
    "off_brands",
    "score",
    "ingredients_text_en",
    "confirmed_at",
]


# ---------------------------------------------------------------------------
# Page chrome
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Label to Lab",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
      :root {{ --accent: {ACCENT}; }}
      .block-container {{ padding-top: 1.25rem; padding-bottom: 2rem; }}
      h1, h2, h3 {{ letter-spacing: -0.02em; }}
      h1 {{ font-size: 1.85rem !important; }}
      h2 {{
        font-size: 1.25rem !important;
        border-bottom: 2px solid var(--accent);
        padding-bottom: 0.35rem;
        margin-top: 0.5rem;
      }}
      div[data-testid="stRadio"] label {{
        padding: 0.35rem 0.5rem;
        border-radius: 0.35rem;
      }}
      .stProgress > div > div > div > div {{ background-color: var(--accent); }}
      .stDownloadButton button, .stButton > button {{
        border: 1px solid var(--accent);
        color: var(--accent);
      }}
      .stDownloadButton button:hover, .stButton > button:hover {{
        background-color: var(--accent);
        color: white;
        border-color: var(--accent);
      }}
      .metric-chip {{
        display: inline-block;
        background: #F3F7F5;
        border-left: 3px solid var(--accent);
        padding: 0.4rem 0.75rem;
        margin: 0.2rem 0.4rem 0.2rem 0;
        font-size: 0.95rem;
      }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_fda() -> pd.DataFrame:
    df = pd.read_csv(FDA_CSV)
    df = df.reset_index(drop=True)
    if "fda_row_id" not in df.columns:
        df.insert(0, "fda_row_id", df.index.astype(int))
    return df


@st.cache_data(show_spinner=False)
def load_candidates() -> pd.DataFrame:
    df = pd.read_csv(CANDIDATES_CSV, dtype={"off_code": str})
    df["off_code"] = df["off_code"].astype(str)
    return df


@st.cache_data(show_spinner=False)
def load_off_rows(codes: tuple[str, ...]) -> pd.DataFrame:
    if not codes:
        return pd.DataFrame(
            columns=["code", "product_name", "brands", "ingredients_text_en"]
        )
    import duckdb

    con = duckdb.connect()
    codes_df = pd.DataFrame({"code": [str(c) for c in codes]})
    con.register("codes_df", codes_df)
    # CSV round-trips may drop leading zeros from GTIN/UPC codes.
    out = con.execute(
        """
        SELECT o.code, o.product_name, o.brands, o.ingredients_text_en
        FROM read_parquet(?) AS o
        INNER JOIN codes_df AS c
          ON LTRIM(CAST(o.code AS VARCHAR), '0')
           = LTRIM(CAST(c.code AS VARCHAR), '0')
        """,
        [str(OFF_US_PARQUET)],
    ).df()
    con.close()
    return out


def empty_confirmed() -> pd.DataFrame:
    return pd.DataFrame(columns=CONFIRMED_COLUMNS)


def load_confirmed() -> pd.DataFrame:
    if CONFIRMED_CSV.exists():
        df = pd.read_csv(CONFIRMED_CSV)
        for col in CONFIRMED_COLUMNS:
            if col not in df.columns:
                df[col] = pd.NA
        return df[CONFIRMED_COLUMNS]
    return empty_confirmed()


def save_confirmed(df: pd.DataFrame) -> None:
    CONFIRMED_CSV.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    for col in CONFIRMED_COLUMNS:
        if col not in out.columns:
            out[col] = pd.NA
    out = out[CONFIRMED_COLUMNS].sort_values("fda_row_id").reset_index(drop=True)
    # Preserve barcode strings (avoid Excel/pandas float coercion).
    out["off_code"] = out["off_code"].astype("string")
    out.to_csv(CONFIRMED_CSV, index=False)


def upsert_confirmation(
    confirmed: pd.DataFrame,
    *,
    fda_row: pd.Series,
    decision: str,
    candidate: pd.Series | None,
    ingredients: str | None,
) -> pd.DataFrame:
    fda_row_id = int(fda_row["fda_row_id"])
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    row = {
        "fda_row_id": fda_row_id,
        "product_name_raw": fda_row.get("product_name_raw"),
        "category_raw": fda_row.get("category_raw"),
        "acrylamide_ppb_raw": fda_row.get("acrylamide_ppb_raw"),
        "acrylamide_ppb_numeric": fda_row.get("acrylamide_ppb_numeric"),
        "is_censored": fda_row.get("is_censored"),
        "censoring_direction": fda_row.get("censoring_direction"),
        "decision": decision,
        "off_code": None if candidate is None else candidate.get("off_code"),
        "off_product_name": None if candidate is None else candidate.get("off_product_name"),
        "off_brands": None if candidate is None else candidate.get("off_brands"),
        "score": None if candidate is None else candidate.get("score"),
        "ingredients_text_en": ingredients,
        "confirmed_at": now,
    }
    keep = confirmed.loc[confirmed["fda_row_id"] != fda_row_id]
    return pd.concat([keep, pd.DataFrame([row])], ignore_index=True)


def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def build_study_bundle_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        if PREREG_PATH.exists():
            zf.write(PREREG_PATH, arcname="PREREGISTRATION.md")
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        for path in sorted(PROCESSED_DIR.glob("*.csv")):
            zf.write(path, arcname=f"processed/{path.name}")
        # Always include confirmed template if missing so the bundle is complete.
        if not CONFIRMED_CSV.exists():
            zf.writestr(
                "processed/confirmed_matches.csv",
                empty_confirmed().to_csv(index=False),
            )
    return buf.getvalue()


def download_csv_button(label: str, df: pd.DataFrame, filename: str, key: str) -> None:
    st.download_button(
        label,
        data=csv_bytes(df),
        file_name=filename,
        mime="text/csv",
        key=key,
        disabled=df.empty,
    )


# ---------------------------------------------------------------------------
# Sidebar / global export
# ---------------------------------------------------------------------------
fda = load_fda()
candidates = load_candidates()
if "confirmed" not in st.session_state:
    st.session_state.confirmed = load_confirmed()

st.sidebar.markdown("## Label to Lab")
st.sidebar.caption("Acrylamide · ingredient-list study")
st.sidebar.markdown(
    f'<div class="metric-chip">FDA rows: <b>{len(fda):,}</b></div>'
    f'<div class="metric-chip">Reviewed: '
    f'<b>{st.session_state.confirmed["fda_row_id"].nunique() if not st.session_state.confirmed.empty else 0:,}</b></div>',
    unsafe_allow_html=True,
)
st.sidebar.download_button(
    "Export full study bundle",
    data=build_study_bundle_zip(),
    file_name="label_to_lab_study_bundle.zip",
    mime="application/zip",
    key="export_bundle",
    help="Zip of data/processed/*.csv plus PREREGISTRATION.md",
)

tab_review, tab_explorer, tab_results = st.tabs(
    ["Match Review", "Data Explorer", "Results"]
)


# ---------------------------------------------------------------------------
# Tab 1 — Match Review
# ---------------------------------------------------------------------------
with tab_review:
    st.header("Match Review")
    st.caption(
        "Confirm the best Open Food Facts candidate for each FDA product, "
        "or mark no match. Saves to data/processed/confirmed_matches.csv on every change."
    )

    fda_ids = fda["fda_row_id"].astype(int).tolist()
    n_total = len(fda_ids)
    reviewed_ids = set(
        st.session_state.confirmed["fda_row_id"].astype(int).tolist()
        if not st.session_state.confirmed.empty
        else []
    )
    n_reviewed = len(reviewed_ids)
    progress = n_reviewed / n_total if n_total else 0.0

    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        st.progress(progress, text=f"Progress: {n_reviewed} / {n_total} reviewed")
    with c2:
        download_csv_button(
            "Download CSV",
            st.session_state.confirmed,
            "confirmed_matches.csv",
            key="dl_review",
        )
    with c3:
        jump = st.number_input(
            "Go to FDA row id",
            min_value=int(min(fda_ids)) if fda_ids else 0,
            max_value=int(max(fda_ids)) if fda_ids else 0,
            value=int(st.session_state.get("review_idx", fda_ids[0] if fda_ids else 0)),
            step=1,
        )

    if "review_idx" not in st.session_state:
        st.session_state.review_idx = fda_ids[0] if fda_ids else 0
    if jump != st.session_state.review_idx and jump in fda_ids:
        st.session_state.review_idx = int(jump)

    nav_l, nav_r, _ = st.columns([1, 1, 6])
    cur = int(st.session_state.review_idx)
    cur_pos = fda_ids.index(cur) if cur in fda_ids else 0
    with nav_l:
        if st.button("← Previous", disabled=cur_pos <= 0, key="prev_fda"):
            st.session_state.review_idx = fda_ids[cur_pos - 1]
            st.rerun()
    with nav_r:
        if st.button("Next →", disabled=cur_pos >= n_total - 1, key="next_fda"):
            st.session_state.review_idx = fda_ids[cur_pos + 1]
            st.rerun()

    cur = int(st.session_state.review_idx)
    fda_row = fda.loc[fda["fda_row_id"] == cur].iloc[0]
    cand_rows = candidates.loc[candidates["fda_row_id"] == cur].sort_values(
        "candidate_rank"
    )

    left, right = st.columns([1.1, 1.4])
    with left:
        st.subheader("FDA product")
        st.markdown(f"**{fda_row['product_name_raw']}**")
        st.write(
            {
                "fda_row_id": int(fda_row["fda_row_id"]),
                "category_raw": fda_row.get("category_raw"),
                "brand_guess": fda_row.get("brand_guess"),
                "acrylamide_ppb_raw": fda_row.get("acrylamide_ppb_raw"),
                "acrylamide_ppb_numeric": fda_row.get("acrylamide_ppb_numeric"),
                "is_censored": fda_row.get("is_censored"),
                "sample_year": fda_row.get("sample_year"),
                "source": fda_row.get("source"),
            }
        )
        status = "reviewed" if cur in reviewed_ids else "unreviewed"
        st.markdown(
            f'<div class="metric-chip">Status: <b>{status}</b></div>',
            unsafe_allow_html=True,
        )

    with right:
        st.subheader("OFF candidates")
        options: list[str] = []
        labels: dict[str, str] = {}
        cand_by_key: dict[str, pd.Series] = {}
        for _, c in cand_rows.iterrows():
            key = str(c["off_code"])
            brand = "" if pd.isna(c.get("off_brands")) else str(c["off_brands"])
            name = "" if pd.isna(c.get("off_product_name")) else str(c["off_product_name"])
            score = c.get("score")
            score_s = "—" if pd.isna(score) else f"{float(score):.1f}"
            label = (
                f"#{int(c['candidate_rank'])} · {name}"
                + (f" ({brand})" if brand else "")
                + f" · score {score_s} · code {key}"
            )
            options.append(key)
            labels[key] = label
            cand_by_key[key] = c
        options.append(NO_MATCH)
        labels[NO_MATCH] = "No match"

        existing = st.session_state.confirmed.loc[
            st.session_state.confirmed["fda_row_id"] == cur
        ]
        if not existing.empty:
            prev_decision = existing.iloc[0]["decision"]
            if prev_decision == "no_match":
                default_key = NO_MATCH
            else:
                code = str(existing.iloc[0]["off_code"])
                default_key = code if code in options else options[0]
        else:
            default_key = options[0]

        radio_key = f"radio_{cur}"
        st.session_state[f"cand_lookup_{cur}"] = cand_by_key
        st.session_state[f"fda_row_{cur}"] = fda_row
        if radio_key not in st.session_state:
            st.session_state[radio_key] = default_key

        def _persist_radio_choice() -> None:
            row_id = int(st.session_state.review_idx)
            choice = st.session_state.get(f"radio_{row_id}")
            fda_current = st.session_state.get(f"fda_row_{row_id}")
            lookup = st.session_state.get(f"cand_lookup_{row_id}", {})
            if choice is None or fda_current is None:
                return
            if choice == NO_MATCH:
                updated = upsert_confirmation(
                    st.session_state.confirmed,
                    fda_row=fda_current,
                    decision="no_match",
                    candidate=None,
                    ingredients=None,
                )
            else:
                cand = lookup[choice]
                off_info = load_off_rows((str(cand["off_code"]),))
                ingredients = None
                if not off_info.empty:
                    ingredients = off_info.iloc[0].get("ingredients_text_en")
                updated = upsert_confirmation(
                    st.session_state.confirmed,
                    fda_row=fda_current,
                    decision="match",
                    candidate=cand,
                    ingredients=None if pd.isna(ingredients) else str(ingredients),
                )
            st.session_state.confirmed = updated
            save_confirmed(updated)
            st.session_state["last_saved_fda_row_id"] = row_id

        st.radio(
            "Confirm one candidate",
            options=options,
            format_func=lambda k: labels[k],
            key=radio_key,
            on_change=_persist_radio_choice,
        )

        if st.session_state.get("last_saved_fda_row_id") == cur:
            st.success("Saved to data/processed/confirmed_matches.csv")
        elif cur in reviewed_ids:
            st.caption("Previously saved — change the selection to update.")
        else:
            st.caption("Select a candidate or “No match” to save.")
# ---------------------------------------------------------------------------
# Tab 2 — Data Explorer
# ---------------------------------------------------------------------------
with tab_explorer:
    st.header("Data Explorer")
    st.caption(
        "Confirmed OFF matches with measured acrylamide and ingredient text. "
        "Filter by category and censoring; inspect log10(ppb) by category."
    )

    confirmed = st.session_state.confirmed.copy()
    matched = confirmed.loc[confirmed["decision"] == "match"].copy()

    if matched.empty:
        st.info("No confirmed matches yet. Use Match Review to confirm OFF links.")
        download_csv_button(
            "Download CSV",
            matched,
            "confirmed_matches_explorer.csv",
            key="dl_explorer_empty",
        )
    else:
        matched["is_censored"] = matched["is_censored"].astype(str).str.lower().isin(
            {"true", "1", "yes"}
        )
        matched["log10_ppb"] = np.log10(
            pd.to_numeric(matched["acrylamide_ppb_numeric"], errors="coerce").clip(
                lower=1e-6
            )
        )
        categories = sorted(
            matched["category_raw"].dropna().astype(str).unique().tolist()
        )
        f1, f2, f3 = st.columns([2, 1.2, 1])
        with f1:
            selected_cats = st.multiselect(
                "Category",
                options=categories,
                default=categories,
                key="explorer_cats",
            )
        with f2:
            censor_filter = st.selectbox(
                "Censoring status",
                options=["all", "censored only", "uncensored only"],
                key="explorer_censor",
            )
        with f3:
            download_csv_button(
                "Download CSV",
                matched,
                "confirmed_matches_explorer.csv",
                key="dl_explorer",
            )

        view = matched.loc[matched["category_raw"].astype(str).isin(selected_cats)]
        if censor_filter == "censored only":
            view = view.loc[view["is_censored"]]
        elif censor_filter == "uncensored only":
            view = view.loc[~view["is_censored"]]

        show_cols = [
            "fda_row_id",
            "product_name_raw",
            "category_raw",
            "acrylamide_ppb_raw",
            "acrylamide_ppb_numeric",
            "is_censored",
            "off_code",
            "off_product_name",
            "off_brands",
            "ingredients_text_en",
            "score",
        ]
        st.dataframe(
            view[show_cols],
            use_container_width=True,
            hide_index=True,
            height=360,
        )

        st.subheader("log10 acrylamide by category")
        plot_df = view.dropna(subset=["log10_ppb", "category_raw"]).copy()
        plot_df["censor_label"] = np.where(
            plot_df["is_censored"], "censored (LOD/LOQ)", "detected"
        )
        if plot_df.empty:
            st.warning("No numeric acrylamide values in the current filter.")
        else:
            fig = px.histogram(
                plot_df,
                x="log10_ppb",
                color="censor_label",
                facet_col="category_raw",
                facet_col_wrap=3,
                barmode="overlay",
                opacity=0.75,
                color_discrete_map={
                    "detected": ACCENT,
                    "censored (LOD/LOQ)": CENSORED_COLOR,
                },
                labels={
                    "log10_ppb": "log10(acrylamide ppb)",
                    "censor_label": "Status",
                    "category_raw": "Category",
                },
                title="Distribution of log10(ppb) — censored values marked separately",
            )
            fig.update_layout(
                margin=dict(l=20, r=20, t=60, b=20),
                legend_title_text="",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="#FAFBFA",
            )
            fig.for_each_annotation(
                lambda a: a.update(text=a.text.split("=")[-1][:48])
            )
            st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Tab 3 — Results
# ---------------------------------------------------------------------------
with tab_results:
    st.header("Results")
    st.caption(
        "Preregistered metrics once modelling artefacts exist "
        f"({METRICS_CSV.name}, {PREDICTIONS_CSV.name}). "
        "Coverage acceptance band: 72–88%."
    )

    metrics_ok = METRICS_CSV.exists()
    preds_ok = PREDICTIONS_CSV.exists()

    top = st.columns([1, 1])
    with top[0]:
        if metrics_ok:
            download_csv_button(
                "Download CSV (metrics)",
                pd.read_csv(METRICS_CSV),
                "model_metrics.csv",
                key="dl_metrics",
            )
        else:
            st.download_button(
                "Download CSV (metrics)",
                data=b"",
                file_name="model_metrics.csv",
                disabled=True,
                key="dl_metrics_disabled",
            )
    with top[1]:
        if preds_ok:
            download_csv_button(
                "Download CSV (predictions)",
                pd.read_csv(PREDICTIONS_CSV),
                "predictions.csv",
                key="dl_preds",
            )
        else:
            st.download_button(
                "Download CSV (predictions)",
                data=b"",
                file_name="predictions.csv",
                disabled=True,
                key="dl_preds_disabled",
            )

    if not (metrics_ok and preds_ok):
        st.info(
            "Modelling outputs not found yet. Expected files:\n\n"
            f"- `{METRICS_CSV.relative_to(ROOT)}` with columns such as "
            "`model`, `rmse_log10`, `rmse_efsa_baseline`, `rmse_category_baseline`\n"
            f"- `{PREDICTIONS_CSV.relative_to(ROOT)}` with columns "
            "`y_true_log10`, `y_pred_log10`, `pi_low`, `pi_high` "
            "(80% prediction interval)"
        )
    else:
        metrics = pd.read_csv(METRICS_CSV)
        preds = pd.read_csv(PREDICTIONS_CSV)

        st.subheader("RMSE vs baselines")
        # Prefer long or wide layouts; try common column names.
        rmse_cols = [
            c
            for c in metrics.columns
            if "rmse" in c.lower() or c.lower() in {"model", "baseline"}
        ]
        st.dataframe(metrics[rmse_cols] if rmse_cols else metrics, hide_index=True)

        # Bar chart if we can find model vs baseline RMSEs.
        model_rmse = None
        efsa_rmse = None
        cat_rmse = None
        for _, row in metrics.iterrows():
            joined = " ".join(str(v).lower() for v in row.values)
            for col in metrics.columns:
                if "rmse" not in col.lower():
                    continue
                val = pd.to_numeric(row[col], errors="coerce")
                if pd.isna(val):
                    continue
                name = f"{row.to_string()} {col}".lower()
                if "efsa" in name:
                    efsa_rmse = float(val)
                elif "category" in name or "median" in name:
                    cat_rmse = float(val)
                elif "model" in name or model_rmse is None:
                    model_rmse = float(val)
        # Also support one-row wide metrics.
        for col in metrics.columns:
            series = pd.to_numeric(metrics[col], errors="coerce").dropna()
            if series.empty:
                continue
            cl = col.lower()
            if "efsa" in cl and "rmse" in cl:
                efsa_rmse = float(series.iloc[0])
            elif ("category" in cl or "median" in cl) and "rmse" in cl:
                cat_rmse = float(series.iloc[0])
            elif cl in {"rmse", "rmse_log10", "model_rmse", "rmse_model"}:
                model_rmse = float(series.iloc[0])

        bar_x, bar_y = [], []
        if model_rmse is not None:
            bar_x.append("Model")
            bar_y.append(model_rmse)
        if efsa_rmse is not None:
            bar_x.append("EFSA baseline")
            bar_y.append(efsa_rmse)
        if cat_rmse is not None:
            bar_x.append("Category-median baseline")
            bar_y.append(cat_rmse)
        if bar_x:
            fig_rmse = go.Figure(
                data=[
                    go.Bar(
                        x=bar_x,
                        y=bar_y,
                        marker_color=[ACCENT, ACCENT_MUTED, "#8AA399"][: len(bar_x)],
                        text=[f"{v:.3f}" for v in bar_y],
                        textposition="outside",
                    )
                ]
            )
            fig_rmse.update_layout(
                yaxis_title="RMSE (log10 ppb)",
                margin=dict(l=20, r=20, t=30, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="#FAFBFA",
            )
            st.plotly_chart(fig_rmse, use_container_width=True)

        st.subheader("Calibration — predicted vs actual")
        y_true_col = next(
            (
                c
                for c in preds.columns
                if c.lower() in {"y_true_log10", "y_true", "actual_log10", "actual"}
            ),
            None,
        )
        y_pred_col = next(
            (
                c
                for c in preds.columns
                if c.lower() in {"y_pred_log10", "y_pred", "predicted_log10", "predicted"}
            ),
            None,
        )
        if y_true_col and y_pred_col:
            yt = pd.to_numeric(preds[y_true_col], errors="coerce")
            yp = pd.to_numeric(preds[y_pred_col], errors="coerce")
            mask = yt.notna() & yp.notna()
            fig_cal = go.Figure()
            fig_cal.add_trace(
                go.Scatter(
                    x=yt[mask],
                    y=yp[mask],
                    mode="markers",
                    marker=dict(color=ACCENT, size=8, opacity=0.7),
                    name="Predictions",
                )
            )
            lo = float(min(yt[mask].min(), yp[mask].min()))
            hi = float(max(yt[mask].max(), yp[mask].max()))
            fig_cal.add_trace(
                go.Scatter(
                    x=[lo, hi],
                    y=[lo, hi],
                    mode="lines",
                    line=dict(color="#333", dash="dash"),
                    name="Ideal",
                )
            )
            fig_cal.update_layout(
                xaxis_title="Actual log10(ppb)",
                yaxis_title="Predicted log10(ppb)",
                margin=dict(l=20, r=20, t=30, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="#FAFBFA",
            )
            st.plotly_chart(fig_cal, use_container_width=True)
        else:
            st.warning(
                "Could not find y_true / y_pred columns in predictions.csv "
                "(expected y_true_log10, y_pred_log10)."
            )

        st.subheader("80% prediction interval coverage")
        pi_low_col = next(
            (c for c in preds.columns if c.lower() in {"pi_low", "lower", "pred_low"}),
            None,
        )
        pi_high_col = next(
            (c for c in preds.columns if c.lower() in {"pi_high", "upper", "pred_high"}),
            None,
        )
        if y_true_col and pi_low_col and pi_high_col:
            yt = pd.to_numeric(preds[y_true_col], errors="coerce")
            lo = pd.to_numeric(preds[pi_low_col], errors="coerce")
            hi = pd.to_numeric(preds[pi_high_col], errors="coerce")
            mask = yt.notna() & lo.notna() & hi.notna()
            covered = ((yt[mask] >= lo[mask]) & (yt[mask] <= hi[mask])).mean()
            covered_f = float(covered)

            fig_cov = go.Figure()
            # Acceptance band as shaded region on a 0–1 coverage axis.
            fig_cov.add_vrect(
                x0=COVERAGE_LO,
                x1=COVERAGE_HI,
                fillcolor=ACCENT,
                opacity=0.18,
                line_width=0,
                annotation_text="Acceptance 72–88%",
                annotation_position="top left",
            )
            fig_cov.add_trace(
                go.Scatter(
                    x=[covered_f],
                    y=["Empirical coverage"],
                    mode="markers",
                    marker=dict(
                        size=18,
                        color=ACCENT
                        if COVERAGE_LO <= covered_f <= COVERAGE_HI
                        else CENSORED_COLOR,
                        symbol="diamond",
                    ),
                    name="Observed",
                )
            )
            fig_cov.add_vline(x=0.80, line_dash="dot", line_color="#333")
            fig_cov.update_layout(
                xaxis=dict(range=[0.5, 1.0], title="Coverage"),
                yaxis_title="",
                height=220,
                margin=dict(l=20, r=20, t=40, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="#FAFBFA",
                showlegend=False,
            )
            st.plotly_chart(fig_cov, use_container_width=True)
            band_ok = COVERAGE_LO <= covered_f <= COVERAGE_HI
            st.markdown(
                f'<div class="metric-chip">Empirical 80% PI coverage: '
                f"<b>{covered_f:.1%}</b> — "
                f"{'within' if band_ok else 'outside'} acceptance band "
                f"[{COVERAGE_LO:.0%}–{COVERAGE_HI:.0%}]</div>",
                unsafe_allow_html=True,
            )
        else:
            st.warning(
                "Need y_true_log10 plus pi_low / pi_high in predictions.csv "
                "to compute interval coverage."
            )
