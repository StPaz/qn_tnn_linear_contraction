"""
Optimisation time per planner -> times.csv.

    python -m qn_tnn_linear_contraction.benchmarks.1_time.run_time      (from the repo root)
    python -m qn_tnn_linear_contraction.benchmarks.1_time.run_time --quick

Only the search is timed: ``Planner.optimise(args)``.  Building the instance,
``prepare`` (the einsum inputs for opt_einsum / cotengra), ``convert`` and
pricing happen outside the clock.  The protocol, with time.perf_counter:

    one warm-up call;
    k = 1, doubled until one batch of k calls takes >= 50 ms;
    at least 5 batches of k calls; report the median and the minimum per call, in ms.

The network's cache of capped sizes t(S ; ...) is cleared before every call, so
no call reuses a table measured by an earlier one.  lindp's time includes the
heuristic that produces its linearisation.  cotengra runs at both budgets
(``ctg[16]``, ``ctg[128]``).
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time

from ..common import results_dir, time_suite, write_csv
from ..planners import PLANNERS

COLUMNS = ["family", "n", "seed", "params", "planner", "space", "objective", "exact",
           "calls_per_batch", "batches", "median_ms", "min_ms", "note"]

MIN_BATCH_S = 0.050
BATCHES = 5


def time_call(fn) -> tuple:
    """``(calls per batch, batches, median ms, min ms)`` for one zero-argument call."""
    fn()                                                     # warm-up
    k = 1
    while True:
        t0 = time.perf_counter()
        for _ in range(k):
            fn()
        dt = time.perf_counter() - t0
        if dt >= MIN_BATCH_S:
            break
        k *= 2
    per_call = [dt / k]                                      # the calibrating batch counts
    while len(per_call) < BATCHES:
        t0 = time.perf_counter()
        for _ in range(k):
            fn()
        per_call.append((time.perf_counter() - t0) / k)
    return k, len(per_call), 1e3 * statistics.median(per_call), 1e3 * min(per_call)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--quick", action="store_true", help="n in {6, 10}, seed 0")
    ap.add_argument("--date", help="results sub-folder (default: today)")
    ap.add_argument("--planners", nargs="*", help="only these planners")
    args = ap.parse_args(argv)
    suite = time_suite((6, 10), (0,)) if args.quick else time_suite()
    names = args.planners or list(PLANNERS)
    out = results_dir(args.date)
    rows = []
    t_start = time.perf_counter()
    for inst in suite:
        net = inst.net
        for name in names:
            p = PLANNERS[name]
            row = {"family": inst.family, "n": net.n, "seed": inst.seed,
                   "params": inst.params_str, "planner": name, "space": p.space,
                   "objective": p.objective, "exact": int(p.exact), "note": ""}
            why = p.applicable(net)
            if why:
                row["note"] = f"skipped: {why}"
            else:
                a = p.prepare(net)

                def call(a=a, p=p):
                    net._cache.clear()
                    return p.optimise(a)
                k, b, med, mn = time_call(call)
                row.update(calls_per_batch=k, batches=b, median_ms=f"{med:.4f}", min_ms=f"{mn:.4f}")
            rows.append(row)
            print(f"[{time.perf_counter() - t_start:7.1f}s] {inst} {name:28s} "
                  f"{row.get('median_ms', row['note'])}", flush=True)
    write_csv(out / "times.csv", rows, COLUMNS)
    print("wrote", out / "times.csv", f"({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
