"""
Shared by the run and report scripts: the benchmark suites, the results folder,
CSV I/O, and the chart style.

Results go to ``benchmarks/results/<date>/``; ``latest_results()`` finds the
newest one for the report scripts.
"""

from __future__ import annotations

import csv
import datetime
import json
from pathlib import Path
from typing import Dict, Iterator, List, Sequence

from . import instances as I
from .instances import Instance

__all__ = ["RESULTS", "results_dir", "latest_results", "write_csv", "read_csv",
           "cost_suite", "time_suite", "SERIES", "planner_style", "setup_axes",
           "tree_to_json", "tree_from_json", "net_to_json", "net_from_json", "dump_json"]

RESULTS = Path(__file__).resolve().parent / "results"
SEEDS = (0, 1, 2, 3, 4)
EXACT_NS = (6, 8, 10, 12, 14)          # exact references available
LARGE_NS = (18, 24, 32)                # no exact linear reference


def results_dir(date: str = None) -> Path:
    d = RESULTS / (date or datetime.date.today().isoformat())
    d.mkdir(parents=True, exist_ok=True)
    return d


def latest_results() -> Path:
    runs = sorted(p for p in RESULTS.iterdir() if p.is_dir()) if RESULTS.exists() else []
    if not runs:
        raise FileNotFoundError(f"no results under {RESULTS}; run the run_*.py scripts first")
    return runs[-1]


def write_csv(path: Path, rows: Sequence[Dict], columns: Sequence[str]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(columns), extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- suites

def cost_suite(ns: Sequence[int] = EXACT_NS + LARGE_NS,
               seeds: Sequence[int] = SEEDS) -> Iterator[Instance]:
    """Fixtures, the MPS filling sweep, TTN at half filling, random trees and stars."""
    yield from I.suite(ns, seeds)


def time_suite(ns: Sequence[int] = (6, 8, 10, 12, 14, 18, 24, 32),
               seeds: Sequence[int] = (0, 1, 2)) -> Iterator[Instance]:
    """Time vs n: MPS and TTN at half filling and random trees, a few seeds each."""
    for seed in seeds:
        for n in ns:
            yield I.mps(n, 0.5, seed)
            yield I.ttn(n, 0.5, seed)
            yield I.random_tree(n, seed)


# ---------------------------------------------------------------- trees as JSON

def tree_to_json(t):
    return t if isinstance(t, int) else [tree_to_json(t[0]), tree_to_json(t[1])]


def tree_from_json(j):
    return j if isinstance(j, int) else (tree_from_json(j[0]), tree_from_json(j[1]))


def net_to_json(net) -> Dict:
    """The network spec: ``{"legs": {leg: {charge: dim}}, "tensors": [[name, legs, signs, flux]]}``."""
    return {"name": net.name,
            "legs": {name: {str(q): d for q, d in net.profile[l].items()}
                     for l, name in enumerate(net.leg_names)},
            "tensors": [[n, list(legs), list(signs), flux] for n, legs, signs, flux in net.rows]}


def net_from_json(j):
    from ..p0_foundations.network import Network
    return Network({leg: {int(q): d for q, d in p.items()} for leg, p in j["legs"].items()},
                   [tuple(r) for r in j["tensors"]], j["name"])


# ---------------------------------------------------------------- chart style

# The reference categorical palette, light mode, in its fixed order.  A planner
# keeps its colour in every chart; no chart shows more than eight series.
_HUES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
SERIES = {
    # linear planners
    "exact_linear_dp[qn]": 0, "exact_linear_dp[dense]": 1, "tensor_ikkbz": 2,
    "fixed_parent_ikkbz": 3, "fixed_parent_ikkbz[repair]": 4, "top_down_greedy": 5,
    # bushy planners
    "best_tree[qn]": 0, "lindp[dense]": 2, "lindp[qn]": 3, "oe_dp": 1,
    "ctg[16]": 5, "ctg[128]": 6, "itensor_optimal": 7,
}
_DASH = {"exact_linear_dp[qn]": "-", "exact_linear_dp[dense]": "--", "tensor_ikkbz": "-.",
         "fixed_parent_ikkbz": "-", "fixed_parent_ikkbz[repair]": ":", "top_down_greedy": "--",
         "best_tree[qn]": "-", "lindp[dense]": "-.", "lindp[qn]": "-", "oe_dp": "--",
         "ctg[16]": ":", "ctg[128]": "-", "itensor_optimal": "--"}
_MARK = {"exact_linear_dp[qn]": "o", "exact_linear_dp[dense]": "s", "tensor_ikkbz": "^",
         "fixed_parent_ikkbz": "D", "fixed_parent_ikkbz[repair]": "v", "top_down_greedy": "P",
         "best_tree[qn]": "o", "lindp[dense]": "^", "lindp[qn]": "D", "oe_dp": "s",
         "ctg[16]": "P", "ctg[128]": "X", "itensor_optimal": "*"}


def planner_style(name: str) -> Dict:
    return {"color": _HUES[SERIES.get(name, 7)], "linestyle": _DASH.get(name, "-"),
            "marker": _MARK.get(name, "o"), "linewidth": 2, "markersize": 6}


def setup_axes(ax) -> None:
    """Recessive grid and axes."""
    ax.grid(True, color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#8a8984")
    ax.tick_params(colors="#52514e")


def dump_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1))

