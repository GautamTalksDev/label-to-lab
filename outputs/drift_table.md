# Temporal category drift (matched modelling sample)

Median log10 acrylamide (ppb) by FDA category present in both waves. Shift = 2015 − 2011; 95% CI from 2000 within-wave bootstrap resamples.

| Category | n 2011 | n 2015 | Median 2011 | Median 2015 | Shift | 95% CI |
|---|---:|---:|---:|---:|---:|---|
| Breakfast Foods (Other Than Cereal) | 35 | 18 | 1.362 | 1.000 | -0.362 | [-0.462, -0.204] |
| Cereals | 126 | 26 | 2.079 | 1.602 | -0.477 | [-1.104, -0.006] |
| Cookies and Granola Bars | 103 | 46 | 1.869 | 1.772 | -0.097 | [-0.598, 0.452] |
| Crackers | 43 | 28 | 2.190 | 1.602 | -0.588 | [-1.258, -0.187] |
| French Fries and Other Potato Foods (Consumer) | 46 | 28 | 2.118 | 1.751 | -0.367 | [-0.968, -0.186] |
| French Fries and Other Potato Foods (Restaurant and Take-Out) | 12 | 14 | 2.488 | 2.792 | +0.305 | [0.151, 0.469] |
| Frozen Entrees and Snacks | 37 | 54 | 1.000 | 1.000 | +0.000 | [0.000, 0.000] |
| Infant Foods | 21 | 22 | 2.555 | 1.000 | -1.555 | [-1.732, -0.991] |
| Potato Chips | 59 | 30 | 2.386 | 2.568 | +0.182 | [-0.034, 0.367] |
| Pretzels | 10 | 7 | 2.420 | 1.954 | -0.466 | [-0.677, -0.158] |
| Snack Foods (Miscellaneous) | 8 | 55 | 1.742 | 1.602 | -0.140 | [-0.874, 0.233] |
| Tortilla Chips | 15 | 17 | 2.013 | 2.176 | +0.163 | [-0.362, 0.545] |

## Drift cost (2015 holdout)

- RMSE, 2011 category-median baseline on 2015: **0.7511**
- RMSE, 2015 oracle category-median on 2015: **0.5629**
- Drift cost (gap): **0.1883** (1.334× oracle)
