# 0_cost

`run_cost.py` runs every planner on every instance of the cost suite (fixtures;
MPS at five fillings, TTN and random trees at n ∈ {6, 8, 10, 12, 14} with exact
references and n ∈ {18, 24, 32} without; stars with 4-8 leaves; seeds 0-4),
prices every tree with `pricing.price`, asserts `checks.py`, and writes
`costs.csv`:

`family, n, seed, params, planner, space, dense_cost, qn_cost, ratio_qn, ratio_dense, ref_qn_exact, ref_dense_exact, note`

Costs are in multiply-accumulates (qn-cost: block-pair multiply-accumulates).
Each ratio is relative to the reference of the planner's **own** search space:
linear → `exact_linear_dp[qn]` (qn) and `exact_linear_dp[dense]` (dense); bushy
→ `best_tree[qn]` (qn, n ≤ 10) and `oe_dp` (dense, n ≤ 16).  Beyond those sizes
the best cost found by any planner of the space is the reference and
`ref_*_exact` is 0.  A skipped or failed planner keeps its row, with empty costs
and the reason in `note`.  `trees.json` keeps every network spec and tree for
`2_execution`.

`report_cost.py` writes `report_cost.md` (per family, separate tables for linear
and bushy planners: #optimal, geometric-mean and worst `ratio_qn`), the CDFs of
`ratio_qn` (`cdf_linear.png`, `cdf_bushy.png`) and `ratio_qn` against the
filling on the MPS sweep (`mps_filling_*.png`).
