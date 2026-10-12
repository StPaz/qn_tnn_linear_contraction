"""
Tables and a chart from execution.csv and itensor_optimise.csv.

    python -m qn_tnn_linear_contraction.benchmarks.2_execution.report_execution [--dir results/<date>]

Writes, next to them:

* ``report_execution.md``: per planner, the number of executed instances, how
  many ITensor counts equal the qn-cost, and the geometric-mean execution time
  relative to the fastest planner on the same instance; then ITensor's own
  optimisation time per instance size (separate from 1_time).
* ``exec_time_vs_qn_cost.png``: execution time (ms) against qn-cost
  (block-pair multiply-accumulates), every (instance, planner) one point.
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

from ..common import latest_results, read_csv, setup_axes


def _geomean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, help="results folder (default: the newest)")
    args = ap.parse_args(argv)
    out = args.dir or latest_results()
    rows = [r for r in read_csv(out / "execution.csv")]
    opt = read_csv(out / "itensor_optimise.csv")

    best = defaultdict(lambda: math.inf)
    for r in rows:
        if r["exec_median_ms"]:
            k = (r["family"], r["n"], r["seed"], r["params"])
            best[k] = min(best[k], float(r["exec_median_ms"]))
    by = defaultdict(list)
    for r in rows:
        by[r["planner"]].append(r)
    md = ["# Execution with QN ITensors", "",
          "Every planner's tree contracted with ITensors; the count is ITensor's block-pair "
          "multiply-accumulates, which must equal our qn-cost.  Time ratio = execution time / "
          "fastest planner's on the same instance.", "",
          "| planner | executed | count = qn-cost | geomean time ratio | notes |", "|---|---|---|---|---|"]
    for p, rs in by.items():
        done = [r for r in rs if r["exec_median_ms"]]
        match = sum(r["count_matches"] == "1" for r in done)
        ratio = [float(r["exec_median_ms"]) / best[(r["family"], r["n"], r["seed"], r["params"])]
                 for r in done]
        notes = len([r for r in rs if r["note"]])
        md.append(f"| `{p}` | {len(done)} | {match} | "
                  f"{_geomean(ratio):.3f} | {notes or ''} |" if ratio else f"| `{p}` | 0 | | | {notes} |")
    md += ["", "## ITensor's optimal_contraction_sequence: optimisation time (Julia)", "",
           "Kept apart from 1_time: a different language and runtime.", "",
           "| n | instances | geomean ms | max ms |", "|---|---|---|---|"]
    byn = defaultdict(list)
    for r in opt:
        byn[int(r["n"])].append(float(r["optimise_median_ms"]))
    for n in sorted(byn):
        md.append(f"| {n} | {len(byn[n])} | {_geomean(byn[n]):.3g} | {max(byn[n]):.3g} |")
    (out / "report_execution.md").write_text("\n".join(md) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pts = [(int(r["qn_cost"]), float(r["exec_median_ms"])) for r in rows
           if r["exec_median_ms"] and r["qn_cost"]]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=14, color="#2a78d6", alpha=0.6,
               edgecolors="none")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("qn-cost (block-pair multiply-accumulates, log scale)")
    ax.set_ylabel("ITensor execution time (ms, log scale)")
    ax.set_title("Execution time vs qn-cost, every instance × planner", loc="left")
    setup_axes(ax)
    fig.tight_layout()
    fig.savefig(out / "exec_time_vs_qn_cost.png", dpi=150)
    plt.close(fig)
    print("wrote", out / "report_execution.md", "and", out / "exec_time_vs_qn_cost.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
