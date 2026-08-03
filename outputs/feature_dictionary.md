# Feature dictionary — acrylamide label→lab features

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
   In `fda_acrylamide_2011_2015.csv` the explicit `(baked)` / `(fried)`
   annotations appear on the **2015** consumer-fries rows (not 2011), so this
   contrast is available for test-wave / within-2015 analyses after matching.
3. Because features are rule-based, applying them to the 2015 test wave does
   **not** constitute fitting on the test set.
