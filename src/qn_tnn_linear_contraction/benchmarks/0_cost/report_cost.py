"""
Tables and charts from costs.csv.

    python -m qn_tnn_linear_contraction.benchmarks.0_cost.report_cost [--dir results/<date>]

Writes, next to costs.csv:

* ``report_cost.md``: per family, one table for the linear planners and one for
  the bushy planners: instances, #optimal (ratio_qn = 1), geometric-mean and
  worst ratio_qn, and the geometric-mean ratio_dense.  Instances with an exact
  qn reference and instances measured against the best found are tabulated
  separately; #optimal is reported only against an exact reference.
* ``cdf_linear.png``, ``cdf_bushy.png``: the fraction of instances whose ratio_qn
  is at most x, per planner (exact references only).
* ``mps_filling_linear.png``, ``mps_filling_bushy.png``: geometric-mean ratio_qn
  against the filling N/n on the MPS sweep (exact references only).
* ``networks/<family>.png``: one small example network per generated family,
  drawn by :func:`p0_foundations.plot.draw_network`.
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from ..common import latest_results, planner_style, read_csv, setup_axes
from ..planners import PLANNERS

FAMILIES = ("fixture", "mps", "ttn", "random", "star")
EPS = 1e-9


def _geomean(xs: List[float]) -> float:
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def _planners(space: str) -> List[str]:
    return [n for n, p in PLANNERS.items() if p.space == space]


def _table(rows: List[Dict], space: str, exact: bool) -> List[str]:
    by = defaultdict(list)
    for r in rows:
        by[r["planner"]].append(r)
    head = "| planner | instances | #optimal | geomean ratio_qn | worst ratio_qn | geomean ratio_dense | skipped |"
    out = [head, "|" + "---|" * 7]
    for name in _planners(space):
        rs = by.get(name, [])
        done = [r for r in rs if r["ratio_qn"]]
        skipped = len(rs) - len(done)
        if not done:
            out.append(f"| `{name}` | 0 | | | | | {skipped} |")
            continue
        q = [float(r["ratio_qn"]) for r in done]
        d = [float(r["ratio_dense"]) for r in done]
        opt = sum(x <= 1 + EPS for x in q) if exact else "n/a"
        out.append(f"| `{name}` | {len(done)} | {opt} | {_geomean(q):.4f} | {max(q):.4f} "
                   f"| {_geomean(d):.4f} | {skipped} |")
    return out


def tables(rows: List[Dict]) -> str:
    md = ["# Cost report", "",
          "Costs in multiply-accumulates: qn-cost in block-pair multiply-accumulates, dense "
          "cost by Stoian et al.'s Eq. (4).  ratio = cost / reference cost of the same search "
          "space (linear: `exact_linear_dp[qn]` / `exact_linear_dp[dense]`; bushy: "
          "`best_tree[qn]` / `oe_dp`).  1.0000 is optimal.", ""]
    for fam in FAMILIES:
        fr = [r for r in rows if r["family"] == fam]
        if not fr:
            continue
        md += [f"## {fam}", ""]
        for space in ("linear", "bushy"):
            sr = [r for r in fr if r["space"] == space]
            for exact in (True, False):
                part = [r for r in sr if (r["ref_qn_exact"] == "1") == exact]
                if not part:
                    continue
                ns = sorted({int(r["n"]) for r in part})
                label = "exact reference" if exact else "reference = best found (flagged)"
                md += [f"### {space} planners, {label}, n in {ns}", ""]
                md += _table(part, space, exact) + [""]
    notes = sorted({(r["planner"], r["note"]) for r in rows if r["note"]})
    if notes:
        md += ["## Skipped and failed runs", "", "| planner | reason |", "|---|---|"]
        md += [f"| `{p}` | {n} |" for p, n in notes] + [""]
    return "\n".join(md)


def charts(rows: List[Dict], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter

    exact = [r for r in rows if r["ratio_qn"] and r["ref_qn_exact"] == "1"]
    for space in ("linear", "bushy"):
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for name in _planners(space):
            xs = sorted(float(r["ratio_qn"]) for r in exact if r["planner"] == name)
            if not xs:
                continue
            ys = [100 * (i + 1) / len(xs) for i in range(len(xs))]
            st = planner_style(name)
            ax.step(xs, ys, where="post", label=f"{name} (n={len(xs)})", color=st["color"],
                    linestyle=st["linestyle"], linewidth=st["linewidth"])
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.3g"))
        ax.xaxis.set_minor_formatter(FormatStrFormatter("%.3g"))
        ax.set_xlabel("qn-cost / exact qn reference (ratio, log scale; 1 = optimal)")
        ax.set_ylabel("instances with ratio ≤ x (%)")
        ref = "exact_linear_dp[qn]" if space == "linear" else "best_tree[qn]"
        ax.set_title(f"{space} planners: CDF of ratio_qn against {ref}", loc="left")
        ax.set_ylim(0, 102)
        setup_axes(ax)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        fig.tight_layout()
        fig.savefig(out / f"cdf_{space}.png", dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 4.2))
        mps = [r for r in exact if r["family"] == "mps"]
        for name in _planners(space):
            by = defaultdict(list)
            for r in mps:
                if r["planner"] == name:
                    filling = float(dict(kv.split("=") for kv in r["params"].split(";"))["filling"])
                    by[filling].append(float(r["ratio_qn"]))
            if not by:
                continue
            fs = sorted(by)
            st = planner_style(name)
            ax.plot([100 * f for f in fs], [_geomean(by[f]) for f in fs], label=name, **st)
        ax.set_xlabel("filling N/n (%)")
        ax.set_ylabel("geometric-mean qn-cost ratio (×, 1 = optimal)")
        ax.set_title(f"MPS at fixed particle number: {space} planners vs filling", loc="left")
        setup_axes(ax)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f"mps_filling_{space}.png", dpi=150)
        plt.close(fig)


def network_figures(out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .. import instances as I
    from ...p0_foundations.plot import draw_network

    (out / "networks").mkdir(exist_ok=True)
    for inst in (I.mps(6, 0.5, 0), I.ttn(5, 0.5, 0), I.random_tree(6, 0), I.star(4, 0)):
        ax = draw_network(inst.net, title=f"{inst.family}: n={inst.n}, {inst.params_str or 'seed 0'}")
        ax.figure.savefig(out / "networks" / f"{inst.family}.png", dpi=150, bbox_inches="tight")
        plt.close(ax.figure)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, help="results folder (default: the newest)")
    args = ap.parse_args(argv)
    out = args.dir or latest_results()
    rows = read_csv(out / "costs.csv")
    (out / "report_cost.md").write_text(tables(rows))
    charts(rows, out)
    network_figures(out)
    print("wrote", out / "report_cost.md", "and the charts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
