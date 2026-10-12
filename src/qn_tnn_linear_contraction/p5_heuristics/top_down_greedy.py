"""
Top-Down Greedy: grow the contracted cluster one tensor at a time, always by
the cheapest next contraction under the qn-cost.

The planner is the one-step-lookahead counterpart of fixed-parent TensorIKKBZ.
It prices every step in the **true prefix**, not in the parent's context, but it
never looks further than that one step:

    cluster = {root}
    repeat n - 1 times:
        for every tensor v adjacent to the cluster:  price  qn_cost(cluster, v)
        absorb the cheapest v

A tensor adjacent to the cluster shares exactly one bond with it (the network
is a tree), so each step is a contraction over that bond, every prefix is
connected, and the order is admissible.  The cost of a step is the qn-cost of
one contraction,

    qn_cost(A, {v}) = sum_q t(A ; e)(q) * d(e)(q) * t(v ; e)(q),

with ``t(A ; e)`` the capped size per charge of the cluster so far (see
:mod:`p1_symmetry.qn_cost`).  The planner is run from every root and the
cheapest order is kept, so the total work is at most n roots x (n - 1) steps x
(number of adjacent tensors) prices, each price a variable elimination.

**What one step of lookahead misses.**  The next contraction is cheapest when
the tensor it absorbs has a small capped size on the bond, but a small tensor
can leave behind a cluster whose capped sizes on the *remaining* bonds are
large.  Fixed-parent TensorIKKBZ weighs the two through its rank
(cost_p(S), shrink_p(S)); the greedy weighs only the first.  On a chain every
cluster has at most two adjacent tensors and the choice rarely matters; on
branching trees the greedy tends to clear the cheap leaves first and pays for
it on the heavy ones.

The network is pruned first (a no-op if it already is).
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from ..p0_foundations.network import Network
from ..p1_symmetry.pruning import prune
from ..p1_symmetry.qn_cost import qn_cost, qn_linear_cost

__all__ = ["top_down_greedy_rooted", "top_down_greedy"]


def top_down_greedy_rooted(net: Network, root: int) -> Tuple[int, List[int]]:
    """
    The greedy order that starts at ``root``: ``(qn-cost, order)``.

    At each step every tensor adjacent to the cluster is priced by
    ``qn_cost(cluster, {v})`` and the cheapest is absorbed; ties go to the
    smaller tensor id.  The returned cost is the sum of the step prices, which is
    the qn-cost of the returned order.
    """
    cluster, order, total = {root}, [root], 0
    while len(cluster) < net.n:
        best: Optional[Tuple[int, int]] = None
        for u in list(cluster):
            for v, _ in net.neighbours(u):
                if v in cluster:
                    continue
                c = qn_cost(net, cluster, (v,))
                if best is None or c < best[0] or (c == best[0] and v < best[1]):
                    best = (c, v)
        total += best[0]
        cluster.add(best[1])
        order.append(best[1])
    return total, order


def top_down_greedy(net: Network) -> Tuple[int, List[int]]:
    """
    Best greedy order over all roots: ``(qn-cost, order)``.

    The network is pruned first; the cost is the qn-cost on the pruned network.
    Ties between roots go to the smaller root id.
    """
    net, _ = prune(net)
    best = None
    for root in range(net.n):
        c, order = top_down_greedy_rooted(net, root)
        if best is None or c < best[0]:
            best = (c, order)
    assert best[0] == qn_linear_cost(net, best[1])
    return best
