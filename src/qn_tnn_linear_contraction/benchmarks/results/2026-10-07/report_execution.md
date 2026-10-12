# Execution with QN ITensors

Every planner's tree contracted with ITensors; the count is ITensor's block-pair multiply-accumulates, which must equal our qn-cost.  Time ratio = execution time / fastest planner's on the same instance.

| planner | executed | count = qn-cost | geomean time ratio | notes |
|---|---|---|---|---|
| `exact_linear_dp[qn]` | 192 | 192 | 2.460 |  |
| `exact_linear_dp[dense]` | 192 | 192 | 2.466 |  |
| `tensor_ikkbz` | 241 | 241 | 2.341 |  |
| `fixed_parent_ikkbz` | 241 | 241 | 2.338 |  |
| `fixed_parent_ikkbz[repair]` | 241 | 241 | 2.322 |  |
| `top_down_greedy` | 241 | 241 | 2.363 |  |
| `best_tree[qn]` | 132 | 132 | 1.067 |  |
| `lindp[dense]` | 241 | 241 | 1.075 |  |
| `lindp[qn]` | 241 | 241 | 1.081 |  |
| `oe_dp` | 192 | 192 | 1.396 |  |
| `ctg[16]` | 241 | 241 | 1.643 |  |
| `ctg[128]` | 241 | 241 | 1.627 |  |
| `itensor_optimal` | 162 | 162 | 1.315 |  |

## ITensor's optimal_contraction_sequence: optimisation time (Julia)

Kept apart from 1_time: a different language and runtime.

| n | instances | geomean ms | max ms |
|---|---|---|---|
| 3 | 1 | 0.0431 | 0.0431 |
| 4 | 2 | 0.0538 | 0.0555 |
| 5 | 6 | 0.0774 | 0.0873 |
| 6 | 40 | 0.113 | 0.236 |
| 7 | 7 | 0.148 | 0.171 |
| 8 | 39 | 0.185 | 0.276 |
| 9 | 5 | 0.408 | 0.43 |
| 10 | 32 | 0.296 | 0.368 |
| 12 | 30 | 0.457 | 0.739 |
