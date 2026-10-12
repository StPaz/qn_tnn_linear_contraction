"""
Every planner x every instance -> costs.csv (and trees.json, for 2_execution).

    python -m qn_tnn_linear_contraction.benchmarks.0_cost.run_cost      (from the repo root)
    python -m qn_tnn_linear_contraction.benchmarks.0_cost.run_cost --quick

Each planner's tree is priced by :func:`benchmarks.pricing.price`, never by the
planner.  The ratios are relative to the reference of the planner's own search
space:

    linear:  ratio_qn    = qn_cost    / qn_cost(exact_linear_dp[qn])
             ratio_dense = dense_cost / dense_cost(exact_linear_dp[dense])
    bushy:   ratio_qn    = qn_cost    / qn_cost(best_tree[qn])           (n <= 10)
             ratio_dense = dense_cost / dense_cost(oe_dp)                (exact, n <= 16)

Where the exact reference was not run (n beyond its size limit), the best cost
any planner of that space found is used instead and ``ref_qn_exact`` /
``ref_dense_exact`` is 0.  Exact methods beyond their size limits are recorded
with empty costs and the reason in ``note``.  Every instance is checked against
:mod:`benchmarks.checks`; violations go to checks.txt and fail the run.
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback

from ..checks import violations
from ..common import cost_suite, dump_json, net_to_json, results_dir, tree_to_json, write_csv
from ..planners import PLANNERS
from ..pricing import price

COLUMNS = ["family", "n", "seed", "params", "planner", "space", "dense_cost", "qn_cost",
           "ratio_qn", "ratio_dense", "ref_qn_exact", "ref_dense_exact", "note"]

LINEAR_REF = {"qn": "exact_linear_dp[qn]", "dense": "exact_linear_dp[dense]"}
BUSHY_REF = {"qn": "best_tree[qn]", "dense": "oe_dp"}


def run_instance(inst):
    """``(rows, trees, violations)`` for one instance."""
    net = inst.net
    prices, trees, notes = {}, {}, {}
    for name, p in PLANNERS.items():
        why = p.applicable(net)
        if why:
            notes[name] = f"skipped: {why}"
            continue
        try:
            tree = p.plan(net)
            prices[name] = price(net, tree)
            trees[name] = tree_to_json(tree)
        except Exception as e:                          # noqa: BLE001  recorded, not hidden
            notes[name] = f"error: {type(e).__name__}: {e}"
    rows = []
    for space, refs in (("linear", LINEAR_REF), ("bushy", BUSHY_REF)):
        members = [n for n, p in PLANNERS.items() if p.space == space]
        ref, exact = {}, {}
        for kind in ("qn", "dense"):
            if refs[kind] in prices:
                ref[kind], exact[kind] = prices[refs[kind]][kind], 1
            else:
                found = [prices[m][kind] for m in members if m in prices]
                ref[kind], exact[kind] = (min(found) if found else None), 0
        for name in members:
            row = {"family": inst.family, "n": net.n, "seed": inst.seed,
                   "params": inst.params_str, "planner": name, "space": space,
                   "ref_qn_exact": exact["qn"], "ref_dense_exact": exact["dense"],
                   "note": notes.get(name, "")}
            if name in prices:
                pr = prices[name]
                row.update(dense_cost=pr["dense"], qn_cost=pr["qn"],
                           ratio_qn=f"{pr['qn'] / ref['qn']:.6f}",
                           ratio_dense=f"{pr['dense'] / ref['dense']:.6f}")
            rows.append(row)
    return rows, trees, violations(prices)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--quick", action="store_true", help="n in {6, 8, 18}, seeds {0}")
    ap.add_argument("--date", help="results sub-folder (default: today)")
    args = ap.parse_args(argv)
    suite = cost_suite((6, 8, 18), (0,)) if args.quick else cost_suite()
    out = results_dir(args.date)
    rows, trees, bad = [], {}, []
    t0 = time.perf_counter()
    for k, inst in enumerate(suite):
        try:
            r, tr, v = run_instance(inst)
        except Exception:                               # noqa: BLE001
            traceback.print_exc()
            bad.append(f"{inst}: crashed")
            continue
        rows += r
        trees["|".join(map(str, inst.key))] = {"family": inst.family, "n": inst.n,
                                                "seed": inst.seed, "params": inst.params,
                                                "net": net_to_json(inst.net), "trees": tr}
        bad += [f"{inst}: {x}" for x in v]
        print(f"[{time.perf_counter() - t0:7.1f}s] {k + 1:4d} {inst}"
              + (f"  VIOLATIONS: {v}" if v else ""), flush=True)
    write_csv(out / "costs.csv", rows, COLUMNS)
    dump_json(out / "trees.json", trees)
    (out / "checks.txt").write_text("\n".join(bad) + "\n" if bad else "all cross-relations hold\n")
    print(f"wrote {out / 'costs.csv'} ({len(rows)} rows); checks: "
          + (f"{len(bad)} VIOLATIONS" if bad else "all hold"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
