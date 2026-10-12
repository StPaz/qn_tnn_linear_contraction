"""
Charts from times.csv.

    python -m qn_tnn_linear_contraction.benchmarks.1_time.report_time [--dir results/<date>]

Writes, next to times.csv:

* ``time_linear.png``, ``time_bushy.png``: median optimisation time (ms, log
  scale) against n, one line per planner: the geometric mean over the
  instances of that size (MPS, TTN and random trees, every seed).  The exact
  linear DP is drawn on both, as the exponential reference.
* ``report_time.md``: the same numbers as a table.

Implementations differ in quality (pure Python here, compiled kernels in the
libraries), so compare slopes, not absolute milliseconds.
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from ..common import latest_results, planner_style, read_csv, setup_axes
from ..planners import PLANNERS

REFERENCE = "exact_linear_dp[qn]"


def _geomean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def series(rows: List[Dict]) -> Dict[str, Dict[int, float]]:
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["median_ms"]:
            by[r["planner"]][int(r["n"])].append(float(r["median_ms"]))
    return {p: {n: _geomean(v) for n, v in sorted(d.items())} for p, d in by.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, help="results folder (default: the newest)")
    args = ap.parse_args(argv)
    out = args.dir or latest_results()
    rows = read_csv(out / "times.csv")
    s = series(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for space in ("linear", "bushy"):
        fig, ax = plt.subplots(figsize=(7, 4.2))
        names = [n for n, p in PLANNERS.items() if p.space == space]
        if space == "bushy":
            names = [REFERENCE] + names
        for name in names:
            if name not in s:
                continue
            ns = list(s[name])
            st = planner_style(name)
            if space == "bushy" and name == REFERENCE:
                st.update(color="#8a8984", linestyle="--", marker="o")
                label = f"{name} (linear, reference)"
            else:
                label = name
            ax.plot(ns, [s[name][n] for n in ns], label=label, **st)
        ax.set_yscale("log")
        ax.set_xlabel("number of tensors n")
        ax.set_ylabel("optimisation time per call (ms, log scale)")
        ax.set_title(f"{space} planners: optimisation time vs n (geomean over instances)", loc="left")
        setup_axes(ax)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f"time_{space}.png", dpi=150)
        plt.close(fig)

    ns = sorted({n for d in s.values() for n in d})
    md = ["# Optimisation time", "",
          "Median time per call in ms (geometric mean over the instances of each size). "
          "Implementations differ in quality: compare slopes, not absolute ms.", "",
          "| planner | " + " | ".join(f"n={n}" for n in ns) + " |", "|---|" + "---|" * len(ns)]
    for name in PLANNERS:
        if name in s:
            md.append(f"| `{name}` | " + " | ".join(
                f"{s[name][n]:.3g}" if n in s[name] else "–" for n in ns) + " |")
    (out / "report_time.md").write_text("\n".join(md) + "\n")
    print("wrote", out / "report_time.md", "and the charts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
