"""Download Open Food Facts, extract US products via DuckDB, fuzzy-match to FDA."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import duckdb
import pandas as pd
import requests
from rapidfuzz import fuzz, process
from tqdm import tqdm

OFF_URL = "https://static.openfoodfacts.org/data/openfoodfacts-products.jsonl.gz"
OFF_GZ_PATH = Path("data/raw/openfoodfacts-products.jsonl.gz")
OFF_US_PARQUET = Path("data/interim/off_us.parquet")
# PRIMARY study corpus (2011/2015). Legacy 2002–2006 scrape is sanity-check only.
FDA_CSV = Path("data/raw/fda_acrylamide_2011_2015.csv")
LEGACY_FDA_CSV = Path("data/raw/fda_acrylamide.csv")
MATCH_CANDIDATES_CSV = Path("data/interim/match_candidates.csv")
MATCH_SUMMARY_JSON = Path("outputs/off_match_summary.json")

USER_AGENT = (
    "label-to-lab/0.1 (academic research; acrylamide preregistration study; "
    "contact: local-dev)"
)
CHUNK_SIZE = 8 * 1024 * 1024  # 8 MiB
TOP_K = 5

# Gated matcher (replaces token_set_ratio subset artefact).
TOKEN_SORT_MIN = 75
LENGTH_RATIO_MIN = 0.6
BRAND_WRATIO_MIN = 80
BRAND_RETRIEVAL_LIMIT = 40
NAME_FALLBACK_LIMIT = 250


def download_off_dump(url: str = OFF_URL, dest: Path = OFF_GZ_PATH) -> Path:
    """Download the OFF JSONL.gz dump with resume support and progress."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    head = session.head(url, allow_redirects=True, timeout=60)
    head.raise_for_status()
    final_url = head.url
    total = int(head.headers.get("Content-Length", 0)) or None

    existing = dest.stat().st_size if dest.exists() else 0
    if total is not None and existing >= total and total > 0:
        print(f"OFF dump already present ({existing:,} bytes): {dest}")
        return dest

    headers: dict[str, str] = {}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"
        print(f"Resuming download from byte {existing:,} …")

    with session.get(
        final_url,
        stream=True,
        headers=headers,
        allow_redirects=True,
        timeout=120,
    ) as resp:
        # 200 = full body (server ignored Range); 206 = partial content.
        if resp.status_code == 200 and existing > 0:
            print("Server returned full file; restarting download from byte 0.")
            existing = 0
            mode = "wb"
        elif resp.status_code in {200, 206}:
            mode = "ab" if existing > 0 and resp.status_code == 206 else "wb"
            if mode == "wb":
                existing = 0
        else:
            resp.raise_for_status()
            mode = "wb"
            existing = 0

        # Prefer total from final response when restarting.
        resp_total = resp.headers.get("Content-Length")
        if total is None and resp_total and resp.status_code == 200:
            total = int(resp_total)
        if resp.status_code == 206 and resp_total and total is None:
            # Content-Length on 206 is remaining bytes.
            total = existing + int(resp_total)

        with open(dest, mode) as fh, tqdm(
            total=total,
            initial=existing,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=dest.name,
            file=sys.stdout,
        ) as pbar:
            for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
                if not chunk:
                    continue
                fh.write(chunk)
                pbar.update(len(chunk))

    size = dest.stat().st_size
    print(f"Download complete: {dest} ({size:,} bytes)")
    return dest


def extract_off_us(
    gz_path: Path = OFF_GZ_PATH,
    out_path: Path = OFF_US_PARQUET,
) -> Path:
    """Query gzipped JSONL with DuckDB (no full decompress) → US parquet."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    # Explicit columns avoid brittle full-schema inference on the huge dump.
    # nutriments kept as JSON so salt/sugars/fat can be extracted uniformly.
    gz_str = str(gz_path).replace("'", "''")
    out_str = str(out_path).replace("'", "''")
    con.execute(
        f"""
        COPY (
            SELECT
                code,
                product_name,
                brands,
                categories_tags,
                ingredients_text_en,
                countries_tags,
                TRY_CAST(json_extract_string(nutriments, '$.salt_100g') AS DOUBLE)
                    AS salt_100g,
                TRY_CAST(json_extract_string(nutriments, '$.sugars_100g') AS DOUBLE)
                    AS sugars_100g,
                TRY_CAST(json_extract_string(nutriments, '$.fat_100g') AS DOUBLE)
                    AS fat_100g
            FROM read_json(
                '{gz_str}',
                format := 'newline_delimited',
                ignore_errors := true,
                columns := {{
                    'code': 'VARCHAR',
                    'product_name': 'VARCHAR',
                    'brands': 'VARCHAR',
                    'categories_tags': 'VARCHAR[]',
                    'ingredients_text_en': 'VARCHAR',
                    'countries_tags': 'VARCHAR[]',
                    'nutriments': 'JSON'
                }}
            )
            WHERE countries_tags IS NOT NULL
              AND len(
                  list_filter(
                      countries_tags,
                      x -> x LIKE '%en:united-states%'
                  )
              ) > 0
        ) TO '{out_str}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    n = con.execute(
        f"SELECT COUNT(*) FROM read_parquet('{out_str}')"
    ).fetchone()[0]
    print(f"Wrote {out_path} ({n:,} US rows)")
    con.close()
    return out_path


def _off_match_key(product_name: object, brands: object) -> str:
    name = "" if product_name is None or (isinstance(product_name, float) and pd.isna(product_name)) else str(product_name)
    brand = "" if brands is None or (isinstance(brands, float) and pd.isna(brands)) else str(brands)
    return f"{brand} {name}".strip()


def _is_primary_category(category_raw: object) -> bool:
    cat = " ".join(str(category_raw).strip().lower().split())
    return not (
        cat.startswith("breads and bakery")
        or cat.startswith("coffee (in ground")
        or cat.startswith("coffee (ground")
    )


def _as_text(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return str(value).strip()


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", text.lower())


def _length_ratio(a: str, b: str) -> float:
    la, lb = len(a), len(b)
    if max(la, lb) == 0:
        return 0.0
    return min(la, lb) / max(la, lb)


def _remove_brand_tokens(text: str, brand_tokens: set[str]) -> str:
    if not brand_tokens:
        return " ".join(_tokens(text))
    kept = [t for t in _tokens(text) if t not in brand_tokens]
    return " ".join(kept)


def _descriptor_score(
    fda_name: str,
    off_brands: str,
    off_product_name: str,
) -> tuple[float, float, float, float] | None:
    """Two-stage gated score.

    Returns (final_wratio, brand_wratio, token_sort, length_ratio) or None if rejected.
    Primary score is WRatio on brand-stripped descriptors; token_sort_ratio must be
    >= TOKEN_SORT_MIN and length ratio >= LENGTH_RATIO_MIN.
    """
    brand = off_brands.strip()
    brand_tokens = set(_tokens(brand))
    brand_wr = 0.0

    if brand_tokens:
        brand_wr = float(fuzz.WRatio(brand, fda_name))
        if brand_wr < BRAND_WRATIO_MIN:
            return None
        fda_desc = _remove_brand_tokens(fda_name, brand_tokens)
        off_desc = _remove_brand_tokens(off_product_name, brand_tokens)
    else:
        # No OFF brand: score full strings with the same descriptor gates.
        fda_desc = " ".join(_tokens(fda_name))
        off_desc = " ".join(_tokens(f"{off_brands} {off_product_name}"))

    if not fda_desc or not off_desc:
        return None

    lr = _length_ratio(fda_desc, off_desc)
    if lr < LENGTH_RATIO_MIN:
        return None

    ts = float(fuzz.token_sort_ratio(fda_desc, off_desc))
    if ts < TOKEN_SORT_MIN:
        return None

    wr = float(fuzz.WRatio(fda_desc, off_desc))
    return wr, brand_wr, ts, lr


def summarize_match_rate(candidates: pd.DataFrame) -> dict:
    """Match-rate summary from top-1 scores per unique FDA product name."""
    top1 = (
        candidates.loc[candidates["candidate_rank"] == 1]
        .drop_duplicates(subset=["product_name_raw"])
        .copy()
    )
    n = len(top1)
    if n == 0:
        return {"n_unique_products": 0}
    scores = top1["score"].astype(float)
    codes = top1["off_code"].astype(str)
    real = top1.loc[scores > 0]
    real_codes = real["off_code"].astype(str)
    real_codes = real_codes[real_codes.notna() & (real_codes != "") & (real_codes != "<NA>")]
    summary = {
        "n_unique_products": int(n),
        "n_candidate_rows": int(len(candidates)),
        "n_with_gated_match": int(len(real)),
        "distinct_off_codes_top1": int(real_codes.nunique()),
        "top1_score_mean": float(scores.mean()),
        "top1_score_median": float(scores.median()),
        "match_rate_top1_ge_70": float((scores >= 70).mean()),
        "match_rate_top1_ge_80": float((scores >= 80).mean()),
        "match_rate_top1_ge_90": float((scores >= 90).mean()),
        "match_rate_top1_ge_95": float((scores >= 95).mean()),
        "scorer": "WRatio + token_sort>=75 + length_ratio>=0.6 + brand stage",
    }
    return summary


def fuzzy_match_fda_to_off(
    fda_path: Path = FDA_CSV,
    off_parquet: Path = OFF_US_PARQUET,
    out_path: Path = MATCH_CANDIDATES_CSV,
    top_k: int = TOP_K,
    primary_analysis_only: bool = True,
) -> Path:
    """Top-k gated WRatio candidates per FDA row; confirmed blank.

    Scoring (replaces degenerate token_set_ratio):
      1) Brand stage — OFF brand must WRatio-match the FDA name (>= BRAND_WRATIO_MIN).
      2) Descriptor stage — strip brand tokens from both sides; require
         length_ratio >= 0.6 and token_sort_ratio >= 75; rank by WRatio.
    """
    import json
    from collections import defaultdict

    fda = pd.read_csv(fda_path)
    if primary_analysis_only and "category_raw" in fda.columns:
        fda = fda.loc[fda["category_raw"].map(_is_primary_category)].reset_index(
            drop=True
        )
    off = pd.read_parquet(
        off_parquet,
        columns=["code", "product_name", "brands"],
    ).reset_index(drop=True)
    off["brands"] = off["brands"].map(_as_text)
    off["product_name"] = off["product_name"].map(_as_text)
    off["match_key"] = [
        _off_match_key(n, b) for n, b in zip(off["product_name"], off["brands"])
    ]
    off = off.loc[off["match_key"].str.len() > 0].reset_index(drop=True)

    # Brand → row indices for stage-1 retrieval.
    brand_to_idxs: dict[str, list[int]] = defaultdict(list)
    for i, brand in enumerate(off["brands"].tolist()):
        if brand:
            brand_to_idxs[brand].append(i)
    unique_brands = list(brand_to_idxs.keys())
    # Fallback pool: product names (with or without brands) for WRatio shortlist.
    name_choices = off["match_key"].tolist()

    unique_queries = (
        fda["product_name_raw"]
        .dropna()
        .astype(str)
        .map(str.strip)
        .loc[lambda s: s.str.len() > 0]
        .unique()
        .tolist()
    )
    print(
        f"Fuzzy-matching {len(fda):,} FDA rows "
        f"({len(unique_queries):,} unique 2011–2015 primary products) against "
        f"{len(off):,} OFF US rows / {len(unique_brands):,} brands "
        f"(WRatio+gates, top {top_k})…"
    )

    hits_by_query: dict[str, list[dict]] = {}
    for query in tqdm(unique_queries, desc="unique FDA names", file=sys.stdout):
        candidate_idxs: set[int] = set()

        # Stage 1: brand retrieval.
        brand_hits = process.extract(
            query,
            unique_brands,
            scorer=fuzz.WRatio,
            limit=BRAND_RETRIEVAL_LIMIT,
            score_cutoff=BRAND_WRATIO_MIN,
        )
        for brand, _brand_score, _ in brand_hits:
            candidate_idxs.update(brand_to_idxs[brand])

        # If brand stage is empty/sparse, shortlist by full-string WRatio.
        if len(candidate_idxs) < 25:
            name_hits = process.extract(
                query,
                name_choices,
                scorer=fuzz.WRatio,
                limit=NAME_FALLBACK_LIMIT,
            )
            for _key, _score, idx in name_hits:
                candidate_idxs.add(idx)

        scored: list[tuple[float, float, float, float, int]] = []
        for idx in candidate_idxs:
            row = off.iloc[idx]
            gated = _descriptor_score(query, row["brands"], row["product_name"])
            if gated is None:
                continue
            wr, brand_wr, ts, lr = gated
            scored.append((wr, brand_wr, ts, lr, idx))

        scored.sort(key=lambda t: t[0], reverse=True)
        top_hits: list[dict] = []
        for rank, (wr, brand_wr, ts, lr, idx) in enumerate(scored[:top_k], start=1):
            hit = off.iloc[idx]
            top_hits.append(
                {
                    "rank": rank,
                    "off_idx": idx,
                    "score": wr,
                    "brand_score": brand_wr,
                    "token_sort_score": ts,
                    "length_ratio": lr,
                    "off_code": hit["code"],
                    "off_product_name": hit["product_name"],
                    "off_brands": hit["brands"],
                    "off_match_key": hit["match_key"],
                }
            )
        # Explicit no-match placeholder so rates/diagnostics stay honest.
        if not top_hits:
            top_hits.append(
                {
                    "rank": 1,
                    "off_idx": -1,
                    "score": 0.0,
                    "brand_score": 0.0,
                    "token_sort_score": 0.0,
                    "length_ratio": 0.0,
                    "off_code": "",
                    "off_product_name": "",
                    "off_brands": "",
                    "off_match_key": "",
                }
            )
        hits_by_query[query] = top_hits

    rows: list[dict] = []
    for fda_row_id, fda_row in fda.iterrows():
        query = fda_row["product_name_raw"]
        if pd.isna(query) or str(query).strip() == "":
            continue
        query_s = str(query).strip()
        for hit in hits_by_query[query_s]:
            rows.append(
                {
                    "fda_row_id": int(fda_row_id),
                    "product_name_raw": query_s,
                    "candidate_rank": hit["rank"],
                    "off_code": hit["off_code"],
                    "off_product_name": hit["off_product_name"],
                    "off_brands": hit["off_brands"],
                    "off_match_key": hit["off_match_key"],
                    "score": float(hit["score"]),
                    "brand_score": float(hit["brand_score"]),
                    "token_sort_score": float(hit["token_sort_score"]),
                    "length_ratio": float(hit["length_ratio"]),
                    "confirmed": "",
                }
            )

    out = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out["off_code"] = out["off_code"].astype("string")
    out.to_csv(out_path, index=False)
    print(f"Wrote {out_path} ({len(out):,} candidate rows)")

    summary = summarize_match_rate(out)
    summary["fda_source"] = str(fda_path)
    summary["primary_analysis_only"] = primary_analysis_only
    MATCH_SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    MATCH_SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {MATCH_SUMMARY_JSON}")
    print(
        "Match rate (unique products, top-1 gated WRatio): "
        f">=80 {summary['match_rate_top1_ge_80']:.1%} | "
        f">=90 {summary['match_rate_top1_ge_90']:.1%} | "
        f">=95 {summary['match_rate_top1_ge_95']:.1%} | "
        f"mean={summary['top1_score_mean']:.1f} | "
        f"distinct OFF codes={summary['distinct_off_codes_top1']}"
    )
    return out_path


def main() -> None:
    download_off_dump()
    if OFF_US_PARQUET.exists():
        print(f"Using existing {OFF_US_PARQUET}")
    else:
        extract_off_us()
    if not FDA_CSV.exists():
        raise FileNotFoundError(
            f"Missing primary FDA file {FDA_CSV}; run src/ingest_fda_xlsx.py first."
        )
    fuzzy_match_fda_to_off()


if __name__ == "__main__":
    main()
