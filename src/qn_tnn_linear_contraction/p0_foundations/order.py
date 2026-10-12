"""
Contraction orders.

A network is evaluated by contracting two clusters at a time until one tensor is
left.  **The result does not depend on the order; the work does**, often by
orders of magnitude.  Every contraction is across at least one shared bond.

Two search spaces:

* **Linear (left-deep):** one cluster grows, absorbing one tensor at a time.  An
  order is a permutation; it is *admissible* when every prefix is connected, so
  that each absorbed tensor shares a bond with the cluster.  This is the space
  Stoian et al. solve in polynomial time, and the one this package is about.
* **Bushy:** any binary contraction tree whose every internal node joins two
  connected clusters that share a bond.  It contains the linear space, so its
  optimum is never worse.

Everything here is generic in the pairwise cost: ``pair_cost(net, A, B)`` prices
contracting cluster A with cluster B.  :mod:`p0_foundations.dense_cost` supplies the
dense cost; :mod:`p1_symmetry.qn_cost` the qn-cost.
"""

from __future__ import annotations

import itertools
from typing import Callable, Iterator, List, Sequence, Tuple, Union

from .network import Network, NetworkError

__all__ = ["PairCost", "Tree", "is_admissible", "admissible_orders", "run_cost",
           "linear_cost", "tree_members", "tree_cost", "best_tree"]

PairCost = Callable[[Network, frozenset, frozenset], int]
Tree = Union[int, Tuple["Tree", "Tree"]]        # a leaf is a tensor id


def is_admissible(net: Network, order: Sequence[int]) -> bool:
    """Every prefix connected: each tensor is absorbed across a bond."""
    return (sorted(order) == list(range(net.n))
            and all(net.connected(order[:k + 1]) for k in range(len(order))))


def admissible_orders(net: Network) -> Iterator[List[int]]:
    for perm in itertools.permutations(range(net.n)):
        if all(net.connected(perm[:k + 1]) for k in range(net.n)):
            yield list(perm)


def run_cost(net: Network, start: Sequence[int], seq: Sequence[int], pair_cost: PairCost) -> int:
    """Cost of absorbing ``seq`` one tensor at a time into the cluster ``start``."""
    acc = set(start)
    total = 0
    for v in seq:
        if acc:
            total += pair_cost(net, frozenset(acc), frozenset((v,)))
        acc.add(v)
    return total


def linear_cost(net: Network, order: Sequence[int], pair_cost: PairCost) -> int:
    """Total cost of a linear order: grow one cluster from order[0]."""
    return run_cost(net, (), order, pair_cost)


def tree_members(t: Tree) -> frozenset:
    return frozenset((t,)) if isinstance(t, int) else tree_members(t[0]) | tree_members(t[1])


def tree_cost(net: Network, t: Tree, pair_cost: PairCost) -> int:
    """Total cost of a contraction tree."""
    if isinstance(t, int):
        return 0
    left, right = t
    return (tree_cost(net, left, pair_cost) + tree_cost(net, right, pair_cost)
            + pair_cost(net, tree_members(left), tree_members(right)))


def best_tree(net: Network, pair_cost: PairCost, max_n: int = 10) -> Tuple[int, Tree]:
    """
    The cheapest bushy contraction tree. Here to illustrate that the linear
    space is a restriction.  Memoised over connected sets: best(S) = min over
    splits of S into two connected halves sharing a bond of
    best(L) + best(R) + cost(L, R).  Exponential; small networks only.
    """
    if net.n > max_n:
        raise NetworkError(f"best_tree is exponential; n={net.n} > max_n={max_n}")
    memo = {}

    def best(S: frozenset):
        if len(S) == 1:
            return 0, next(iter(S))
        if S in memo:
            return memo[S]
        items = sorted(S)
        first, rest = items[0], items[1:]
        top = None
        for r in range(len(rest)):
            for extra in itertools.combinations(rest, r):
                L = frozenset((first,) + extra)
                R = S - L
                if not (net.connected(L) and net.connected(R) and net.cut_legs(L, R)):
                    continue
                cl, tl = best(L)
                cr, tr = best(R)
                c = cl + cr + pair_cost(net, L, R)
                if top is None or c < top[0]:
                    top = (c, (tl, tr))
        memo[S] = top
        return top

    if not net.connected(range(net.n)):
        raise NetworkError("a contraction tree needs a connected network")
    return best(frozenset(range(net.n)))
