"""Rule-based acrylamide features from OFF ingredient text + nutriments.

No parameters are fit on any wave. Train and test rows are featurised
independently with the same deterministic dictionaries/patterns so the
2015 holdout cannot leak into feature construction.
"""

from __future__ import annotations

import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PRIMARY_CSV = ROOT / "data" / "raw" / "fda_acrylamide_2011_2015.csv"
TRAIN_CSV = ROOT / "data" / "processed" / "train.csv"
TEST_CSV = ROOT / "data" / "processed" / "test.csv"
CANDIDATES_CSV = ROOT / "data" / "interim" / "match_candidates.csv"
OFF_PARQUET = ROOT / "data" / "interim" / "off_us.parquet"
FEATURES_TRAIN = ROOT / "data" / "processed" / "features_train.csv"
FEATURES_TEST = ROOT / "data" / "processed" / "features_test.csv"
FEATURE_DICT = ROOT / "outputs" / "feature_dictionary.md"

# ---------------------------------------------------------------------------
# Deterministic pattern dictionaries (not estimated from data)
# ---------------------------------------------------------------------------

ASPARAGINE_SOURCES: dict[str, tuple[str, ...]] = {
    "potato_flag": (
        r"\bpotatoes?\b",
        r"\bpotato\s+flakes?\b",
        r"\bpotato\s+starch\b",
        r"\bpotato\s+flour\b",
        r"\bsweet\s+potatoes?\b",
        r"\byams?\b",
    ),
    "wheat_flag": (
        r"\bwheat\b",
        r"\bwheat\s+flour\b",
        r"\benriched\s+(?:wheat\s+)?flour\b",
        r"\bunbleached\s+(?:wheat\s+)?flour\b",
        r"\bbleached\s+(?:wheat\s+)?flour\b",
        r"\bwhole[\s-]*wheat\b",
        r"\bsemolina\b",
        r"\bdurum\b",
        r"\bwheat\s+gluten\b",
        r"\bgraham\s+(?:flour|crackers)?\b",
    ),
    "rye_flag": (r"\brye\b",),
    "corn_flag": (
        r"\bcorn\b",
        r"\bmaize\b",
        r"\bcornmeal\b",
        r"\bcorn\s+flour\b",
        r"\bcorn\s+starch\b",
        r"\bmasa\b",
    ),
    "oat_flag": (r"\boats?\b", r"\boatmeal\b", r"\brolled\s+oats\b"),
    "rice_flag": (r"\brice\b", r"\brice\s+flour\b", r"\brice\s+starch\b"),
    "almond_flag": (r"\balmonds?\b", r"\balmond\s+flour\b", r"\balmond\s+butter\b"),
    "coffee_flag": (r"\bcoffee\b", r"\bcoffee\s+beans?\b", r"\barabica\b", r"\brobusta\b"),
}

REDUCING_SUGAR_PATTERNS: tuple[str, ...] = (
    r"\bdextrose\b",
    r"\bglucose\b",
    r"\bfructose\b",
    r"\binvert\s+sugar\b",
    r"\bhoney\b",
    r"\bmolasses\b",
    r"\bhigh[\s-]*fructose\s+corn\s+syrup\b",
    r"\bhfcs\b",
    r"\bmaltose\b",
    r"\bmalt\b",
    r"\bmalted\s+barley\b",
    r"\bmalt\s+extract\b",
    r"\bcorn\s+syrup\s+solids\b",
    r"\bcorn\s+syrup\b",
    r"\bglucose[\s-]*fructose\b",
)

SUCROSE_PATTERNS: tuple[str, ...] = (
    r"\bsucrose\b",
    r"\bcane\s+sugar\b",
    r"\bbeet\s+sugar\b",
    r"\bgranulated\s+sugar\b",
    r"\bwhite\s+sugar\b",
    r"\bbrown\s+sugar\b",
    r"\bsugar\b",
)

AMMONIUM_BICARB_PATTERNS = (
    r"\bammonium\s+bicarbonate\b",
    r"\bammonium\s+hydrogen\s+carbonate\b",
    r"\bbaker'?s\s+ammonia\b",
    r"\bammonium\s+carbonate\b",
)
SODIUM_BICARB_PATTERNS = (
    r"\bsodium\s+bicarbonate\b",
    r"\bbaking\s+soda\b",
    r"\bbicarbonate\s+of\s+soda\b",
)
CALCIUM_SALT_PATTERNS = (
    r"\bcalcium\s+chloride\b",
    r"\bcalcium\s+carbonate\b",
    r"\bcalcium\s+phosphate\b",
    r"\bcalcium\s+lactate\b",
    r"\bcalcium\s+citrate\b",
    r"\bcalcium\s+sulfate\b",
    r"\bcalcium\s+sulphate\b",
    r"\bmonocalcium\s+phosphate\b",
    r"\bdicalcium\s+phosphate\b",
    r"\btricalcium\s+phosphate\b",
)
CITRIC_ACID_PATTERNS = (r"\bcitric\s+acid\b",)
ASPARAGINASE_PATTERNS = (
    r"\basparaginase\b",
    r"\bpreventase\b",
    r"\bacrylaway\b",
)

PROCESS_TOKENS: dict[str, str] = {
    "process_fried": r"\bfried\b",
    "process_baked": r"\bbaked\b",
    "process_roasted": r"\broasted\b",
    "process_toasted": r"\btoasted\b",
    "process_extruded": r"\bextruded\b",
    "process_popped": r"\bpopped\b",
}

CONSUMER_FRIES_CATEGORY = "french fries and other potato foods (consumer)"


def _compile(patterns: tuple[str, ...]) -> list[re.Pattern[str]]:
    return [re.compile(p, flags=re.IGNORECASE) for p in patterns]


_ASPARAGINE_RE = {k: _compile(v) for k, v in ASPARAGINE_SOURCES.items()}
_REDUCING_RE = _compile(REDUCING_SUGAR_PATTERNS)
_SUCROSE_RE = _compile(SUCROSE_PATTERNS)
_AMMONIUM_RE = _compile(AMMONIUM_BICARB_PATTERNS)
_SODIUM_BICARB_RE = _compile(SODIUM_BICARB_PATTERNS)
_CALCIUM_RE = _compile(CALCIUM_SALT_PATTERNS)
_CITRIC_RE = _compile(CITRIC_ACID_PATTERNS)
_ASPARAGINASE_RE = _compile(ASPARAGINASE_PATTERNS)
_PROCESS_RE = {k: re.compile(v, flags=re.IGNORECASE) for k, v in PROCESS_TOKENS.items()}


def split_ingredients(text: object) -> list[str]:
    """Split an ingredients declaration into ordered ingredient strings."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return []
    raw = str(text).strip()
    if not raw:
        return []
    # Drop trailing allergen / "may contain" clauses for counting/positions.
    cut = re.split(
        r"\b(?:contains|may contain|manufactured in|allergen)\b",
        raw,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    parts = [p.strip(" .;:") for p in cut.split(",")]
    return [p for p in parts if p]


def _matches_any(text: str, patterns: list[re.Pattern[str]]) -> bool:
    return any(p.search(text) for p in patterns)


def first_match_position(ingredients: list[str], patterns: list[re.Pattern[str]]) -> float:
    """1-indexed position of first matching ingredient; NaN if none."""
    for i, ing in enumerate(ingredients, start=1):
        if _matches_any(ing, patterns):
            return float(i)
    return float("nan")


def any_in_list_or_blob(
    ingredients: list[str], blob: str, patterns: list[re.Pattern[str]]
) -> bool:
    if any(_matches_any(ing, patterns) for ing in ingredients):
        return True
    return bool(_matches_any(blob, patterns))


def parse_consumer_fries_process(product_name: str, category_raw: str) -> dict[str, float]:
    """FDA consumer-fries preparation recorded in the product name as (baked)/(fried)."""
    cat = " ".join(str(category_raw).strip().lower().split())
    out = {
        "consumer_fries_baked": 0.0,
        "consumer_fries_fried": 0.0,
        "consumer_fries_process_known": 0.0,
    }
    if not cat.startswith(CONSUMER_FRIES_CATEGORY):
        return out
    name = str(product_name)
    baked = bool(re.search(r"\(\s*baked\s*\)", name, flags=re.IGNORECASE))
    fried = bool(re.search(r"\(\s*fried\s*\)", name, flags=re.IGNORECASE))
    # Also accept trailing words when parentheses absent but token present.
    if not baked and not fried:
        baked = bool(re.search(r"\bbaked\b", name, flags=re.IGNORECASE)) and not bool(
            re.search(r"\bfried\b", name, flags=re.IGNORECASE)
        )
        fried = bool(re.search(r"\bfried\b", name, flags=re.IGNORECASE))
    if baked:
        out["consumer_fries_baked"] = 1.0
        out["consumer_fries_process_known"] = 1.0
    if fried:
        out["consumer_fries_fried"] = 1.0
        out["consumer_fries_process_known"] = 1.0
    return out


def featurize_ingredients(
    ingredients_text: object,
    *,
    product_name: str = "",
    category_raw: str = "",
) -> dict[str, float]:
    ingredients = split_ingredients(ingredients_text)
    blob = " | ".join(ingredients)
    search_blob = f"{blob} {product_name}"

    feats: dict[str, float] = {}

    # Asparagine substrates
    asparagine_positions: list[float] = []
    for flag, patterns in _ASPARAGINE_RE.items():
        pos = first_match_position(ingredients, patterns)
        present = 1.0 if not np.isnan(pos) else 0.0
        # Also allow match in product name when ingredient list empty/short.
        if present == 0.0 and _matches_any(product_name, patterns):
            present = 1.0
            pos = 1.0
        feats[flag] = present
        if present:
            asparagine_positions.append(pos if not np.isnan(pos) else 1.0)
    feats["first_asparagine_source_position"] = (
        float(min(asparagine_positions)) if asparagine_positions else float("nan")
    )

    # Reducing sugars vs sucrose-only
    red_pos = first_match_position(ingredients, _REDUCING_RE)
    if np.isnan(red_pos) and _matches_any(product_name, _REDUCING_RE):
        red_pos = 1.0
    feats["reducing_sugar_flag"] = 0.0 if np.isnan(red_pos) else 1.0
    feats["earliest_reducing_sugar_position"] = red_pos
    sucrose_present = any_in_list_or_blob(ingredients, search_blob, _SUCROSE_RE)
    feats["sucrose_only_flag"] = (
        1.0 if sucrose_present and feats["reducing_sugar_flag"] == 0.0 else 0.0
    )

    # pH / leavening
    feats["ammonium_bicarbonate_flag"] = (
        1.0 if any_in_list_or_blob(ingredients, search_blob, _AMMONIUM_RE) else 0.0
    )
    feats["sodium_bicarbonate_flag"] = (
        1.0 if any_in_list_or_blob(ingredients, search_blob, _SODIUM_BICARB_RE) else 0.0
    )
    feats["calcium_salt_flag"] = (
        1.0 if any_in_list_or_blob(ingredients, search_blob, _CALCIUM_RE) else 0.0
    )
    feats["citric_acid_flag"] = (
        1.0 if any_in_list_or_blob(ingredients, search_blob, _CITRIC_RE) else 0.0
    )

    # Mitigation / process
    feats["asparaginase_flag"] = (
        1.0 if any_in_list_or_blob(ingredients, search_blob, _ASPARAGINASE_RE) else 0.0
    )
    for name, pattern in _PROCESS_RE.items():
        feats[name] = 1.0 if pattern.search(search_blob) else 0.0

    feats.update(parse_consumer_fries_process(product_name, category_raw))

    # Structure
    text = "" if ingredients_text is None or (isinstance(ingredients_text, float) and pd.isna(ingredients_text)) else str(ingredients_text)
    feats["n_ingredients"] = float(len(ingredients))
    feats["ingredient_list_char_length"] = float(len(text))
    feats["has_ingredients_text"] = 1.0 if text.strip() else 0.0

    return feats


def load_gated_matches() -> pd.DataFrame:
    cand = pd.read_csv(CANDIDATES_CSV, dtype={"off_code": str})
    top1 = (
        cand.loc[cand["candidate_rank"] == 1]
        .assign(product_name_raw=lambda d: d["product_name_raw"].astype(str).str.strip())
        .drop_duplicates("product_name_raw")
    )
    top1 = top1.loc[top1["score"].astype(float) > 0, ["product_name_raw", "off_code", "score"]]
    return top1.rename(columns={"score": "off_match_score"})


def attach_off_fields(matches: pd.DataFrame) -> pd.DataFrame:
    con = duckdb.connect()
    con.register("matches", matches)
    out = con.execute(
        f"""
        SELECT
            m.product_name_raw,
            m.off_code,
            m.off_match_score,
            o.ingredients_text_en,
            o.fat_100g,
            o.sugars_100g,
            o.salt_100g,
            o.product_name AS off_product_name,
            o.brands AS off_brands
        FROM matches m
        LEFT JOIN read_parquet('{OFF_PARQUET.as_posix()}') o
          ON LTRIM(CAST(o.code AS VARCHAR), '0')
           = LTRIM(CAST(m.off_code AS VARCHAR), '0')
        """
    ).df()
    con.close()
    return out


def build_feature_frame(fda: pd.DataFrame, off_by_product: pd.DataFrame) -> pd.DataFrame:
    """Row-level features for FDA rows whose product gated-matched to OFF."""
    fda = fda.copy()
    fda["product_name_raw"] = fda["product_name_raw"].astype(str).str.strip()
    merged = fda.merge(off_by_product, on="product_name_raw", how="inner")

    feature_rows = []
    for _, row in merged.iterrows():
        feats = featurize_ingredients(
            row.get("ingredients_text_en"),
            product_name=str(row.get("product_name_raw", "")),
            category_raw=str(row.get("category_raw", "")),
        )
        feats["fat_100g"] = (
            float(row["fat_100g"]) if pd.notna(row.get("fat_100g")) else float("nan")
        )
        feats["sugars_100g"] = (
            float(row["sugars_100g"]) if pd.notna(row.get("sugars_100g")) else float("nan")
        )
        feats["salt_100g"] = (
            float(row["salt_100g"]) if pd.notna(row.get("salt_100g")) else float("nan")
        )
        feats["product_name_raw"] = row["product_name_raw"]
        feats["category_raw"] = row["category_raw"]
        feats["survey_wave"] = int(row["survey_wave"])
        feats["acrylamide_ppb_numeric"] = row["acrylamide_ppb_numeric"]
        feats["is_censored"] = bool(row["is_censored"])
        feats["loq_ppb"] = row["loq_ppb"]
        feats["ppb_raw"] = row["ppb_raw"]
        feats["off_code"] = row["off_code"]
        feats["off_match_score"] = row["off_match_score"]
        feature_rows.append(feats)

    return pd.DataFrame(feature_rows)


FEATURE_COLUMNS = [
    # asparagine substrates
    "potato_flag",
    "wheat_flag",
    "rye_flag",
    "corn_flag",
    "oat_flag",
    "rice_flag",
    "almond_flag",
    "coffee_flag",
    "first_asparagine_source_position",
    # sugars
    "reducing_sugar_flag",
    "sucrose_only_flag",
    "earliest_reducing_sugar_position",
    # pH / leavening
    "ammonium_bicarbonate_flag",
    "sodium_bicarbonate_flag",
    "calcium_salt_flag",
    "citric_acid_flag",
    # mitigation / process
    "asparaginase_flag",
    "process_fried",
    "process_baked",
    "process_roasted",
    "process_toasted",
    "process_extruded",
    "process_popped",
    "consumer_fries_baked",
    "consumer_fries_fried",
    "consumer_fries_process_known",
    # structure + OFF nutriments
    "n_ingredients",
    "ingredient_list_char_length",
    "has_ingredients_text",
    "fat_100g",
    "sugars_100g",
    "salt_100g",
]


def write_feature_dictionary(path: Path = FEATURE_DICT) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        """# Feature dictionary — acrylamide label→lab features

**Status:** Committed before any model fitting.  
**Construction:** Deterministic regex / token rules only. No vocabulary, IDF,
scaler, or embedding is estimated from either survey wave. Train (2011) and
test (2015) are featurised independently with the same rules.

Mechanistic frame: acrylamide forms in the Maillard reaction between free
**asparagine** and **reducing sugars** under heat. Formulation (substrates,
sugars, pH/leavening salts) and process (fry/bake/roast) are the declared
levers available from ingredient lists.

| Feature | Rationale | Directional hypothesis |
|---|---|---|
| `potato_flag` | Potato is asparagine-rich; major acrylamide source in fries/chips. | ↑ acrylamide |
| `wheat_flag` | Wheat flour supplies asparagine in bakery/cereal products. | ↑ acrylamide |
| `rye_flag` | Rye typically higher free asparagine than wheat. | ↑ acrylamide |
| `corn_flag` | Corn-based snacks/tortilla chips; asparagine present, often lower than potato. | ↑ (usually < potato) |
| `oat_flag` | Oat asparagine in granola/cereal matrices. | ↑ acrylamide |
| `rice_flag` | Rice generally lower asparagine than wheat/potato. | weak ↑ / near null |
| `almond_flag` | Tree-nut asparagine; relevant in nut snacks/butters. | ↑ acrylamide |
| `coffee_flag` | Roasted coffee beans; acrylamide formed during roasting. | ↑ acrylamide |
| `first_asparagine_source_position` | 1 = first ingredient; proxy for substrate dominance in the recipe. | ↓ position (more dominant) → ↑ acrylamide |
| `reducing_sugar_flag` | Glucose/fructose/honey/HFCS/maltose etc. are direct Maillard reactants. | ↑ acrylamide |
| `sucrose_only_flag` | Sucrose does not participate directly until inverted; sugar without reducing sugars. | ↓ vs reducing-sugar recipes |
| `earliest_reducing_sugar_position` | Earlier reducing sugar ⇒ more available reactant. | ↓ position → ↑ acrylamide |
| `ammonium_bicarbonate_flag` | NH₄HCO₃ strongly promotes acrylamide in biscuits (documented). | ↑ acrylamide |
| `sodium_bicarbonate_flag` | Raises pH; can increase Maillard browning / acrylamide vs acidic systems. | mild ↑ |
| `calcium_salt_flag` | Ca²⁺ salts reported to suppress acrylamide in some dough/fry systems. | ↓ acrylamide |
| `citric_acid_flag` | Acidulants lower pH and can reduce acrylamide formation. | ↓ acrylamide |
| `asparaginase_flag` | Enzyme depletes free asparagine before heating (industrial mitigation). | ↓ acrylamide |
| `process_fried` | Frying tokens in ingredients/name; high-T oil process. | ↑ acrylamide |
| `process_baked` | Baking tokens; oven heat, typically lower than deep-fry for same matrix. | ↑ but usually < fried |
| `process_roasted` | Roasting (coffee, nuts, potatoes). | ↑ acrylamide |
| `process_toasted` | Toasting concentrates surface heat. | ↑ acrylamide |
| `process_extruded` | Extrusion-cooked snacks; variable but often elevated. | ↑ acrylamide |
| `process_popped` | Popped grain snacks; high-T short process. | ↑ acrylamide |
| `consumer_fries_baked` | **True process variable** from FDA consumer-fries labels `(baked)`. | ↓ vs fried |
| `consumer_fries_fried` | **True process variable** from FDA consumer-fries labels `(fried)`. | ↑ vs baked |
| `consumer_fries_process_known` | Whether baked/fried was recoverable for that consumer-fries row. | (coverage indicator) |
| `n_ingredients` | Recipe complexity / opportunity for reactants and additives. | weak / exploratory |
| `ingredient_list_char_length` | Length proxy for declaration detail / formulation complexity. | weak / exploratory |
| `has_ingredients_text` | OFF ingredient text present after gated match. | (coverage indicator) |
| `fat_100g` | OFF nutriment; frying/oil content correlates with fry-type products. | ↑ in fry matrices |
| `sugars_100g` | OFF total sugars (includes sucrose); coarse reactant proxy. | ↑ acrylamide |
| `salt_100g` | OFF sodium chloride; process/seasoning correlate, not a direct reactant. | exploratory |

## Notes

1. Ingredient positions are 1-indexed in the comma-split declaration after
   dropping trailing allergen clauses. Missing matches are `NaN`.
2. `consumer_fries_*` is the only FDA-recorded cook-method contrast; report
   fries baked-vs-fried analyses separately from the general process tokens.
3. Because features are rule-based, applying them to the 2015 test wave does
   **not** constitute fitting on the test set.
""",
        encoding="utf-8",
    )
    print(f"Wrote {path}")


def main() -> None:
    write_feature_dictionary(FEATURE_DICT)

    matches = load_gated_matches()
    off_fields = attach_off_fields(matches)
    print(
        f"Gated matches: {len(matches):,}; "
        f"with ingredients: "
        f"{(off_fields['ingredients_text_en'].fillna('').astype(str).str.len() > 0).sum():,}"
    )

    train_fda = pd.read_csv(TRAIN_CSV)
    test_fda = pd.read_csv(TEST_CSV)

    # Featurise each wave independently (identical rules; no shared fit).
    feat_train = build_feature_frame(train_fda, off_fields)
    feat_test = build_feature_frame(test_fda, off_fields)

    id_cols = [
        "product_name_raw",
        "category_raw",
        "survey_wave",
        "ppb_raw",
        "acrylamide_ppb_numeric",
        "is_censored",
        "loq_ppb",
        "off_code",
        "off_match_score",
    ]
    out_cols = id_cols + FEATURE_COLUMNS
    FEATURES_TRAIN.parent.mkdir(parents=True, exist_ok=True)
    feat_train[out_cols].to_csv(FEATURES_TRAIN, index=False)
    feat_test[out_cols].to_csv(FEATURES_TEST, index=False)

    print(f"Wrote {FEATURES_TRAIN} ({len(feat_train):,} rows)")
    print(f"Wrote {FEATURES_TEST} ({len(feat_test):,} rows)")
    print(
        "consumer fries process known — train: "
        f"{int(feat_train['consumer_fries_process_known'].sum())}, "
        f"test: {int(feat_test['consumer_fries_process_known'].sum())}"
    )
    print(
        "reducing_sugar_flag rate — train: "
        f"{feat_train['reducing_sugar_flag'].mean():.1%}, "
        f"test: {feat_test['reducing_sugar_flag'].mean():.1%}"
    )


if __name__ == "__main__":
    main()
