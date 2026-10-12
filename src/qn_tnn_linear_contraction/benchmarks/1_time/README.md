# 1_time

`run_time.py` times the **optimisation only**: `Planner.optimise(args)`.
Building the instance, preparing the einsum inputs, converting the answer and
pricing are outside the clock.  With `time.perf_counter`: one warm-up call; the
number of calls per batch is doubled until a batch takes ≥ 50 ms; the median
(and minimum) per call over ≥ 5 batches is reported in ms.  The network's cache
of capped sizes is cleared before every call.  `lindp[*]` includes the
heuristic that produces its linearisation.  cotengra runs at both budgets.

Suite: MPS and TTN at half filling and random trees, n ∈ {6, 8, 10, 12, 14,
18, 24, 32}, seeds 0-2.  Output: `times.csv`.

`report_time.py` draws median time against n on a log scale (`time_linear.png`,
`time_bushy.png`), with the exact linear DP as the exponential reference, and
tabulates it in `report_time.md`.

**Implementations differ in quality** (pure Python here; tuned libraries with
compiled parts there), so compare slopes, not absolute milliseconds.
