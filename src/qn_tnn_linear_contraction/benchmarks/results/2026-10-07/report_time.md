# Optimisation time

Median time per call in ms (geometric mean over the instances of each size). Implementations differ in quality: compare slopes, not absolute ms.

| planner | n=6 | n=8 | n=10 | n=12 | n=14 | n=18 | n=24 | n=32 |
|---|---|---|---|---|---|---|---|---|
| `exact_linear_dp[qn]` | 2.03 | 7.68 | 26.6 | 94.9 | 361 | – | – | – |
| `exact_linear_dp[dense]` | 0.668 | 2.64 | 10.5 | 42.2 | 183 | – | – | – |
| `tensor_ikkbz` | 0.753 | 1.56 | 2.74 | 4.55 | 6.54 | 12.4 | 26.5 | 56.9 |
| `fixed_parent_ikkbz` | 2.47 | 5.28 | 9.84 | 16.9 | 25.4 | 54.1 | 127 | 338 |
| `fixed_parent_ikkbz[repair]` | 2.64 | 5.66 | 10.4 | 17.8 | 27 | 57.3 | 131 | 349 |
| `top_down_greedy` | 1.28 | 2.85 | 5.61 | 9.1 | 13.9 | 28.4 | 70.3 | 181 |
| `best_tree[qn]` | 2.5 | 10.9 | 43.7 | – | – | – | – | – |
| `lindp[dense]` | 1.14 | 2.39 | 4.34 | 7.58 | 11.3 | 22.9 | 36.1 | 70.8 |
| `lindp[qn]` | 3.52 | 7.56 | 14 | 25.7 | 37.3 | 82.3 | 194 | 513 |
| `oe_dp` | 0.303 | 0.84 | 2.34 | 5.64 | 15.7 | – | – | – |
| `ctg[16]` | 16.5 | 27.1 | 68.4 | 97 | 139 | 209 | 341 | 555 |
| `ctg[128]` | 129 | 215 | 618 | 853 | 1.14e+03 | 1.66e+03 | 2.72e+03 | 4.49e+03 |
