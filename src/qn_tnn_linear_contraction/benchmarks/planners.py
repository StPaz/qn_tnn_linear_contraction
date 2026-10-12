"""
One adapter per planner.  Every adapter is a :class:`Planner` whose
``plan(net)`` returns a contraction tree in the package format
(:data:`p0_foundations.order.Tree`: an int leaf or a ``(Tree, Tree)`` pair).
**No planner reports its own cost**: every tree is priced afterwards by
:func:`benchmarks.pricing.price`.

A plan has three stages, so that :mod:`benchmarks.1_time` can time the
optimisation alone:

    args = prepare(net)          building the planner's input        (not timed)
    raw  = optimise(args)        the search itself                    (timed)
    tree = convert(net, raw)     turning its answer into a Tree       (not timed)

Linear orders become left-deep trees.  opt_einsum and cotengra are charge-blind
by construction: they see every leg e as one index of size |e|, every tensor as
its tuple of indices, and the open legs as the output.

Metadata per planner: ``space`` ("linear" | "bushy"), ``objective``
("qn" | "dense"), ``exact`` (optimal in its space under its objective), and
``max_n``, the largest n it is run on (``None``: no limit).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..p0_foundations.dense_cost import dense_cost
from ..p0_foundations.network import Network, NetworkError
from ..p0_foundations.order import Tree, best_tree
from ..p1_symmetry.qn_cost import qn_cost
from ..p2_baseline.linear_dp import exact_linear_dp
from ..p3_dense_ikkbz.ikkbz import tensor_ikkbz
from ..p5_heuristics.fixed_parent_TensorIKKBZ import fixed_parent_ikkbz
from ..p5_heuristics.lindp import lindp
from ..p5_heuristics.top_down_greedy import top_down_greedy

__all__ = ["Planner", "PLANNERS", "left_deep", "einsum_args", "oe_path_to_tree",
           "ctg_tree_to_tree", "CTG_METHODS", "SEED"]

SEED = 0
EXACT_LINEAR_MAX_N = 14
BEST_TREE_MAX_N = 10
OE_DP_MAX_N = 16


@dataclass
class Planner:
    name: str
    space: str
    objective: str
    exact: bool
    optimise: Callable[[Any], Any]
    prepare: Callable[[Network], Any] = lambda net: net
    convert: Callable[[Network, Any], Tree] = lambda net, raw: raw
    max_n: Optional[int] = None

    def applicable(self, net: Network) -> Optional[str]:
        """``None`` if the planner runs on ``net``, else the reason it is skipped."""
        if self.max_n is not None and net.n > self.max_n:
            return f"n={net.n} > max_n={self.max_n}"
        return None

    def plan(self, net: Network) -> Tree:
        why = self.applicable(net)
        if why:
            raise NetworkError(f"{self.name}: {why}")
        return self.convert(net, self.optimise(self.prepare(net)))


# ---------------------------------------------------------------- package planners

def left_deep(order: Sequence[int]) -> Tree:
    """[a, b, c, ...] -> (((a, b), c), ...)."""
    tree: Tree = order[0]
    for v in order[1:]:
        tree = (tree, v)
    return tree


def _order_planner(name, space, objective, exact, fn, max_n=None) -> Planner:
    return Planner(name, space, objective, exact, optimise=fn,
                   convert=lambda net, raw: left_deep(raw[1]), max_n=max_n)


def _lindp_qn(net: Network) -> Tuple[int, Tree]:
    return lindp(net, fixed_parent_ikkbz(net)[1], qn_cost)


def _lindp_dense(net: Network) -> Tuple[int, Tree]:
    return lindp(net, tensor_ikkbz(net)[1], dense_cost)


# ---------------------------------------------------------------- charge-blind libraries

def einsum_args(net: Network) -> Tuple[List[frozenset], frozenset, Dict[str, int]]:
    """``(inputs, output, size_dict)``: one index per leg, of size |e|; the open legs are the output."""
    inputs = [frozenset(net.leg_names[l] for l in net.legs[v]) for v in range(net.n)]
    output = frozenset(net.leg_names[l] for l in range(len(net.leg_names)) if not net.is_bond(l))
    size_dict = {name: net.dim(l) for l, name in enumerate(net.leg_names)}
    return inputs, output, size_dict


def oe_path_to_tree(path: Sequence[Tuple[int, ...]], n: int) -> Tree:
    """
    opt_einsum's linear path: each step names positions in the current list of
    operands, removes them and appends their contraction at the end.
    """
    ops: List[Tree] = list(range(n))
    for step in path:
        if len(step) != 2:
            raise NetworkError(f"expected pairwise contractions, got {step}")
        i, j = sorted(step)
        a, b = ops[i], ops[j]
        del ops[j], ops[i]
        ops.append((a, b))
    if len(ops) != 1:
        raise NetworkError("the path does not contract the network to one tensor")
    return ops[0]


def ctg_tree_to_tree(tree) -> Tree:
    """cotengra's ContractionTree -> package Tree, leaves are the input positions."""
    def walk(node) -> Tree:
        if tree.is_leaf(node):
            return tree.node_to_input(node)
        a, b = tree.children[node]
        return walk(a), walk(b)
    return walk(tree.root)


def _oe_dp(args):
    import opt_einsum as oe
    inputs, output, size_dict = args
    return oe.DynamicProgramming(minimize="flops", search_outer=False)(inputs, output, size_dict)


def _kahypar_available() -> bool:
    try:
        import kahypar  # noqa: F401
        return True
    except ImportError:
        return False


CTG_METHODS = ["greedy", "kahypar"] if _kahypar_available() else ["greedy"]


def _ctg(max_repeats: int):
    def optimise(args):
        import cotengra as ctg
        inputs, output, size_dict = args
        opt = ctg.HyperOptimizer(methods=CTG_METHODS, max_repeats=max_repeats, parallel=False,
                                 progbar=False, optlib_opts={"seed": SEED})
        return opt.search([tuple(sorted(x)) for x in inputs], tuple(sorted(output)), size_dict)
    return optimise


def _libraries_available() -> Dict[str, bool]:
    out = {}
    for mod in ("opt_einsum", "cotengra"):
        try:
            __import__(mod)
            out[mod] = True
        except ImportError:
            out[mod] = False
    return out


# ---------------------------------------------------------------- the registry

def _build() -> Dict[str, Planner]:
    ps = [
        _order_planner("exact_linear_dp[qn]", "linear", "qn", True,
                       lambda net: exact_linear_dp(net, qn_cost, max_n=EXACT_LINEAR_MAX_N),
                       max_n=EXACT_LINEAR_MAX_N),
        _order_planner("exact_linear_dp[dense]", "linear", "dense", True,
                       lambda net: exact_linear_dp(net, dense_cost, max_n=EXACT_LINEAR_MAX_N),
                       max_n=EXACT_LINEAR_MAX_N),
        _order_planner("tensor_ikkbz", "linear", "dense", True, tensor_ikkbz),
        _order_planner("fixed_parent_ikkbz", "linear", "qn", False, fixed_parent_ikkbz),
        _order_planner("fixed_parent_ikkbz[repair]", "linear", "qn", False,
                       lambda net: fixed_parent_ikkbz(net, repair_order=True)),
        _order_planner("top_down_greedy", "linear", "qn", False, top_down_greedy),
        Planner("best_tree[qn]", "bushy", "qn", True,
                optimise=lambda net: best_tree(net, qn_cost, max_n=BEST_TREE_MAX_N),
                convert=lambda net, raw: raw[1], max_n=BEST_TREE_MAX_N),
        Planner("lindp[dense]", "bushy", "dense", False, optimise=_lindp_dense,
                convert=lambda net, raw: raw[1]),
        Planner("lindp[qn]", "bushy", "qn", False, optimise=_lindp_qn,
                convert=lambda net, raw: raw[1]),
    ]
    libs = _libraries_available()
    if libs["opt_einsum"]:
        ps.append(Planner("oe_dp", "bushy", "dense", True, optimise=_oe_dp, prepare=einsum_args,
                          convert=lambda net, raw: oe_path_to_tree(raw, net.n), max_n=OE_DP_MAX_N))
    if libs["cotengra"]:
        for r in (16, 128):
            ps.append(Planner(f"ctg[{r}]", "bushy", "dense", False, optimise=_ctg(r),
                              prepare=einsum_args, convert=lambda net, raw: ctg_tree_to_tree(raw)))
    return {p.name: p for p in ps}


PLANNERS: Dict[str, Planner] = _build()
