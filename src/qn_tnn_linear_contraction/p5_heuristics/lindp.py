"""
LinDP -- Neumann & Radke: the best bushy contraction tree that keeps a given
linear order's tensors in place.

A heuristic linear order (from :func:`p3_dense_ikkbz.ikkbz.tensor_ikkbz` or
:func:`p5_heuristics.fixed_parent_TensorIKKBZ.fixed_parent_ikkbz`) is used as a
*linearisation*: the tensors stay in that order, and only how they are bracketed
is optimised.  Every cluster is a contiguous interval [i, j] of the order:

    best[i][i] = 0
    best[i][j] = min over i <= k < j of
                 best[i][k] + best[k+1][j] + pair_cost([i, k], [k+1, j]),

a split allowed only when both halves are connected and share a bond.  An
interval that is not connected has no tree.

The left-deep tree of the linearisation is one of the bracketings (every prefix
[0, j-1] is connected, and so is {j}), so

    lindp(order) <= linear_cost(order)

under the same pair cost.  O(n^3) pair costs; the result is bushy in general.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from ..p0_foundations.network import Network, NetworkError
from ..p0_foundations.order import PairCost, Tree, is_admissible
from ..p1_symmetry.qn_cost import qn_cost

__all__ = ["lindp"]


def lindp(net: Network, linearisation: Sequence[int],
          pair_cost: PairCost = qn_cost) -> Tuple[int, Tree]:
    """Return ``(cost, Tree)``: the cheapest bracketing of ``linearisation``."""
    order = list(linearisation)
    if not is_admissible(net, order):
        raise NetworkError("the linearisation must be an admissible linear order")
    n = len(order)
    ok = [[net.connected(order[i:j + 1]) for j in range(n)] for i in range(n)]
    best: List[List[Optional[Tuple[int, Tree]]]] = [[None] * n for _ in range(n)]
    for i in range(n):
        best[i][i] = (0, order[i])
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length - 1
            if not ok[i][j]:
                continue
            top = None
            for k in range(i, j):
                left, right = best[i][k], best[k + 1][j]
                if left is None or right is None:
                    continue
                L, R = frozenset(order[i:k + 1]), frozenset(order[k + 1:j + 1])
                if not net.cut_legs(L, R):
                    continue
                c = left[0] + right[0] + pair_cost(net, L, R)
                if top is None or c < top[0]:
                    top = (c, (left[1], right[1]))
            best[i][j] = top
    return best[0][n - 1]
