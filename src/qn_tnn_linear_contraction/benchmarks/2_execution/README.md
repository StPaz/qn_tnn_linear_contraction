# 2_execution (optional, needs Julia)

Requires Julia ≥ 1.10 with `ITensors`, `TensorOperations` (the backend for
`optimal_contraction_sequence`, loaded as an ITensors package extension) and
`JSON`: `julia -e 'using Pkg; Pkg.add(["ITensors", "TensorOperations", "JSON"])'`.
The first run precompiles ITensors (a few minutes).  Without `julia` on the PATH
`run_execution.py` exits cleanly.

`run_execution.py` reads `trees.json` from `0_cost`, keeps the instances whose
most expensive tree costs at most `--budget` block-pair multiply-accumulates
(default 2,000,000), and writes each planner's tree as an SSA path (leaves
`0..n-1`, contraction k creates id `n + k`) with the network spec to
`exec_input.json`.  `execute.jl` then

* builds one `Index` per leg with a `QN("N", q) => d(e)(q)` sector per charge,
  and every tensor as `random_itensor(QN("N", f(T)), legs...)`, with `dag` on the
  legs where its sign is −1;
* contracts along every path, counting the block-pair multiply-accumulates
  from the operands' stored blocks, and **asserts count == our qn-cost**;
* times each execution (one warm-up, batches doubled to ≥ 50 ms, median of ≥ 5);
* runs ITensor's own `optimal_contraction_sequence` (n ≤ `--itensor-max-n`,
  default 12) as the extra planner `itensor_optimal`, timing its optimisation.

Back in Python, `itensor_optimal`'s tree is priced by `pricing.py` and its count
checked against that price.  Outputs: `execution.csv` (qn-cost, ITensor's
count, execution time per instance × planner) and `itensor_optimise.csv`
(ITensor's optimisation time, kept here rather than in `1_time`: a different
runtime).  `report_execution.py` writes `report_execution.md` and
`exec_time_vs_qn_cost.png`.

## Used by `examples/6_benchmark`

The benchmark notebook writes `exec_input_closed.json` and `exec_input_open.json`
in the same format (every instance whose most expensive order costs at most
`EXEC_BUDGET` block-pair multiply-accumulates, with each planner's order as an
SSA path). Running

```bash
julia benchmarks/2_execution/execute.jl exec_input_closed.json exec_output_closed.json 18
julia benchmarks/2_execution/execute.jl exec_input_open.json   exec_output_open.json   18
```

and re-running the notebook's `merge_itensor` cells adds ITensor's
`optimal_contraction_sequence` (its sequence priced by the package under both
costs, its optimisation time) as a fifth planner and fills the fourth row, the
ITensor contraction time of every order. A quick check of the Julia side before
the long run: `julia execute.jl smoke_input.json smoke_output.json 7` executes
four fixtures and must report every count matching.
