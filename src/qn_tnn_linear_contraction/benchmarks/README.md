# benchmarks

Every planner on every instance, priced by the package's own cost functions.

```bash
# from the repo root
python -m qn_tnn_linear_contraction.benchmarks.0_cost.run_cost              # -> results/<date>/costs.csv, trees.json
python -m qn_tnn_linear_contraction.benchmarks.0_cost.report_cost
python -m qn_tnn_linear_contraction.benchmarks.1_time.run_time              # -> results/<date>/times.csv
python -m qn_tnn_linear_contraction.benchmarks.1_time.report_time
python -m qn_tnn_linear_contraction.benchmarks.2_execution.run_execution    # optional, needs Julia + ITensors
python -m qn_tnn_linear_contraction.benchmarks.2_execution.report_execution
```

Every `run_*` script takes `--date` (the results sub-folder, default today), and
`run_cost` / `run_time` take `--quick`.  The report scripts read the newest
`results/<date>/` unless given `--dir`.  `results/` is git-ignored.

## The common layer

| module | role |
|---|---|
| `instances.py` | seeded generators of **pruned** networks, each an `Instance` tagged `(family, n, seed, params)` |
| `planners.py` | one `Planner` per planner, `plan(net) -> Tree`, registered in `PLANNERS` with `space`, `objective`, `exact`, `max_n` |
| `pricing.py` | `price(net, tree) -> {"dense": ..., "qn": ...}` via `tree_cost`; **no planner reports its own cost** |
| `checks.py` | the cross-relations asserted on every instance |
| `common.py` | the suites, the results folder, CSV / JSON I/O, the chart style |

**Families.** `fixture` (the six example networks, pruned); `mps` at fixed
particle number, filling N/n in {0.1, 0.25, 0.5, 0.75, 0.9}, flux N on the last
tensor, `d(b_k)(q) = min(chi, C(k+1, q), C(n-k-1, N-q))`; `ttn`, a binary tree
tensor network at fixed particle number with the same capped binomial bonds;
`random`, random trees with 1-3 charge sectors per leg and `d(e)(q)` in 1..6;
`star`, a centre with 4-8 leaves.  Skewed dimensions as in Stoian et al.'s
Netzwerk `gen.py` (f = 2: 50% in [f, f²], 40% in [f², f³], 10% in [f³, f⁴]) give
`chi` for `mps` / `ttn` and the total dimension `|e|` of each star bond, split
across its charge sectors.  `random` and `star` are redrawn until every bond
keeps `|e| ≥ 2` after pruning: a bond of total dimension 1 is a product, and
the charge-blind libraries then pair clusters that share no bond.

**Topologies.** `parents(topology, n)` gives the MPS chain, the binary TTN
(heap order, physical legs in the missing child slots; at n = 2^h − 1 the HT of
Stoian et al.'s benchmark), the HT (hierarchical Tucker format: balanced
dimension tree, one physical leg per leaf, n = 2L − 1) and the FTPS comb (a
spine of max(2, round √n) tensors with one arm each, filled round-robin) as
parent lists. `open_tree` places the physical legs and gives every bond a window
of 2–3 live charges around the expected particle number of its subtree, with a
skewed total dimension split across them; `closed_tree` has no open legs and,
after pruning, one live sector per bond. `layout` positions either for
`draw_network`. These feed `examples/6_benchmark`; `suite()` does not include
them.

**Planners.**

| name | space | objective | exact | max n |
|---|---|---|---|---|
| `exact_linear_dp[qn]`, `exact_linear_dp[dense]` | linear | qn / dense | yes | 14 |
| `tensor_ikkbz` | linear | dense | yes | |
| `fixed_parent_ikkbz`, `fixed_parent_ikkbz[repair]` | linear | qn | no | |
| `top_down_greedy` | linear | qn | no | |
| `best_tree[qn]` | bushy | qn | yes | 10 |
| `lindp[dense]` (on `tensor_ikkbz`'s order), `lindp[qn]` (on `fixed_parent_ikkbz`'s order) | bushy | dense / qn | no | |
| `oe_dp`: `opt_einsum.DynamicProgramming(minimize="flops", search_outer=False)` | bushy | dense | yes | 16 |
| `ctg[16]`, `ctg[128]`: `cotengra.HyperOptimizer(methods=["greedy"], max_repeats=16 / 128, parallel=False)`, seed 0 | bushy | dense | no | |

cotengra adds `"kahypar"` to its methods when the `kahypar` module is installed.
opt_einsum and cotengra are charge-blind by construction: each leg `e` is one
index of size `|e|`, the open legs are the output.  Their answers are converted
to package trees (`oe_path_to_tree`, `ctg_tree_to_tree`); the tests check that
the converted tree's dense cost matches the library's own count.  **Flop
conventions:** opt_einsum's `opt_cost` uses `flop_count(..., inner=True,
num_terms=2)`, i.e. 2 × the product of every index of the pair (a multiply and
an add), so it is exactly **twice** our dense cost; cotengra's
`contraction_cost()` (`total_flops(dtype=None)`) is exactly our dense cost.

**Cross-relations** (`checks.py`): `exact_linear_dp[qn]` ≤ every linear planner
(qn-cost); `tensor_ikkbz` = `exact_linear_dp[dense]` (dense cost); `lindp[qn]` ≤
`fixed_parent_ikkbz` (qn); `lindp[dense]` ≤ `tensor_ikkbz` (dense);
`best_tree[qn]` ≤ every planner (qn); `oe_dp` ≤ every planner (dense).

## The three studies

| folder | question | output |
|---|---|---|
| `0_cost/` | how far is each plan from the optimum of its search space? | `costs.csv`, `report_cost.md`, CDF and filling charts |
| `1_time/` | how does optimisation time grow with n? | `times.csv`, `report_time.md`, time-vs-n charts |
| `2_execution/` | does ITensor perform exactly the qn-cost, and how long does it take? | `execution.csv`, `itensor_optimise.csv`, `report_execution.md` |
