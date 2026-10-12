"""
Execute every planner's tree with QN ITensors (optional; needs Julia with
ITensors, TensorOperations and JSON).

    python -m qn_tnn_linear_contraction.benchmarks.2_execution.run_execution [--dir results/<date>]

1. Export: from ``trees.json`` (written by 0_cost/run_cost.py) take every instance
   whose most expensive tree costs at most ``--budget`` block-pair
   multiply-accumulates, and write ``exec_input.json``: the network spec and,
   per planner, the tree as an SSA path (leaves 0..n-1; contraction k creates
   id n + k) with its qn-cost from :func:`benchmarks.pricing.price`.
2. ``julia execute.jl``: builds QN ITensors, contracts along every path, counts
   the block-pair multiply-accumulates and asserts count == qn-cost, times the
   execution, and runs ITensor's own optimal_contraction_sequence.
3. Collect: ``execution.csv`` (one row per instance x planner: qn-cost, ITensor's
   count, execution time) and ``itensor_optimise.csv`` (ITensor's optimisation
   time, kept apart from 1_time).  ``itensor_optimal``'s tree is priced here by
   pricing.py and its count checked against that price.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from ..common import latest_results, net_from_json, tree_from_json, write_csv
from ..pricing import price

HERE = Path(__file__).resolve().parent

EXEC_COLUMNS = ["family", "n", "seed", "params", "planner", "dense_cost", "qn_cost",
                "itensor_count", "count_matches", "exec_median_ms", "exec_min_ms",
                "calls_per_batch", "note"]
OPT_COLUMNS = ["family", "n", "seed", "params", "optimise_median_ms", "optimise_min_ms",
               "calls_per_batch", "dense_cost", "qn_cost"]


def ssa_path(tree, n: int):
    path, nxt = [], [n]

    def walk(t):
        if isinstance(t, int):
            return t
        a, b = walk(t[0]), walk(t[1])
        path.append([a, b])
        nxt[0] += 1
        return nxt[0] - 1
    walk(tree)
    return path


def export(trees_json: Path, budget: int):
    data = json.loads(trees_json.read_text())
    jobs = []
    for key, rec in data.items():
        net = net_from_json(rec["net"])
        prices = {p: price(net, tree_from_json(t)) for p, t in rec["trees"].items()}
        if not prices or max(pr["qn"] for pr in prices.values()) > budget:
            continue
        jobs.append({"key": key, "family": rec["family"], "n": rec["n"], "seed": rec["seed"],
                     "params": rec["params"], "net": rec["net"],
                     "paths": {p: ssa_path(tree_from_json(t), net.n) for p, t in rec["trees"].items()},
                     "qn_cost": {p: pr["qn"] for p, pr in prices.items()},
                     "dense_cost": {p: pr["dense"] for p, pr in prices.items()}})
    return jobs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--dir", type=Path, help="results folder holding trees.json (default: the newest)")
    ap.add_argument("--budget", type=int, default=2_000_000,
                    help="largest qn-cost executed, in block-pair multiply-accumulates")
    ap.add_argument("--itensor-max-n", type=int, default=12,
                    help="largest n for ITensor's optimal_contraction_sequence")
    ap.add_argument("--reuse", action="store_true",
                    help="collect an existing exec_output.json instead of running Julia again")
    args = ap.parse_args(argv)
    out = args.dir or latest_results()
    if args.reuse:
        jobs = json.loads((out / "exec_input.json").read_text())
    else:
        if shutil.which("julia") is None:
            print("julia not found: 2_execution is optional, skipping")
            return 0
        jobs = export(out / "trees.json", args.budget)
        (out / "exec_input.json").write_text(json.dumps(jobs))
        print(f"exported {len(jobs)} instances (max qn-cost <= {args.budget:,})", flush=True)
        subprocess.run(["julia", str(HERE / "execute.jl"), str(out / "exec_input.json"),
                        str(out / "exec_output.json"), str(args.itensor_max_n)], check=True)
    res = json.loads((out / "exec_output.json").read_text())

    rows, opt_rows, bad = [], [], []
    for job in jobs:
        r = res[job["key"]]
        base = {"family": job["family"], "n": job["n"], "seed": job["seed"],
                "params": ";".join(f"{k}={v}" for k, v in sorted(job["params"].items()))}
        for planner in job["paths"]:
            x = r[planner]
            rows.append({**base, "planner": planner, "dense_cost": job["dense_cost"][planner],
                         "qn_cost": job["qn_cost"][planner], "itensor_count": x["count"],
                         "count_matches": int(x["count"] == job["qn_cost"][planner]),
                         "exec_median_ms": f"{x['median_ms']:.4f}", "exec_min_ms": f"{x['min_ms']:.4f}",
                         "calls_per_batch": x["calls_per_batch"], "note": ""})
        x = r.get("itensor_optimal")
        if x is None:
            continue
        net = net_from_json(job["net"])
        tree = tree_from_json(x["tree"])
        row = {**base, "planner": "itensor_optimal", "note": ""}
        orow = {**base, "optimise_median_ms": f"{x['optimise']['median_ms']:.4f}",
                "optimise_min_ms": f"{x['optimise']['min_ms']:.4f}",
                "calls_per_batch": x["optimise"]["calls_per_batch"]}
        try:
            pr = price(net, tree)
            row.update(dense_cost=pr["dense"], qn_cost=pr["qn"])
            orow.update(dense_cost=pr["dense"], qn_cost=pr["qn"])
        except Exception as e:                       # noqa: BLE001  e.g. an outer product
            row["note"] = f"not priced: {type(e).__name__}: {e}"
        if "error" in x:
            row["note"] = (row["note"] + "; " if row["note"] else "") + "execution: " + x["error"]
        else:
            row.update(itensor_count=x["count"], exec_median_ms=f"{x['median_ms']:.4f}",
                       exec_min_ms=f"{x['min_ms']:.4f}", calls_per_batch=x["calls_per_batch"])
            if "qn_cost" in row:
                row["count_matches"] = int(x["count"] == row["qn_cost"])
        rows.append(row)
        opt_rows.append(orow)
    bad += [f"{r['family']} {r['params']} {r['planner']}" for r in rows if r.get("count_matches") == 0]
    write_csv(out / "execution.csv", rows, EXEC_COLUMNS)
    write_csv(out / "itensor_optimise.csv", opt_rows, OPT_COLUMNS)
    print(f"wrote {out / 'execution.csv'} ({len(rows)} rows), {out / 'itensor_optimise.csv'}; "
          + (f"{len(bad)} COUNT MISMATCHES" if bad else "every count equals the qn-cost"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
