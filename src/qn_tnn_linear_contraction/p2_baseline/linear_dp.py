"""
The baseline: the exact optimum over linear orders, by Held-Karp over connected
prefixes.

A linear order grows one cluster, absorbing one tensor at a time.  Because the
capped sizes t(S ; ...) of a cluster depend only on its **set**, every
continuation from a set S costs the same however S was built, so only the
cheapest way of reaching S matters:

    best[S] = min over v in S of  best[S \\ v] + cost(S \\ v, v),     best[{v}] = 0.

Only **connected** sets are reachable: every step contracts across a bond.  If S
and S \\ v are both connected, v shares a bond with S \\ v, so the recurrence
ranges over exactly the admissible moves.

The state is the set alone, not (set, last tensor) as in Held-Karp for TSP: the
cost of absorbing v depends on the whole cluster, not on its last member.

O(2^n * n); practical to about n = 18.  The yardstick for every heuristic.
Pass ``pair_cost=dense_cost`` to obtain the dense-optimal order instead.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from ..p0_foundations.network import Network, NetworkError
from ..p0_foundations.order import PairCost
from ..p1_symmetry.qn_cost import qn_cost

__all__ = ["exact_linear_dp"]


def exact_linear_dp(net: Network, pair_cost: PairCost = qn_cost,
                    max_n: int = 18) -> Tuple[int, List[int]]:
    """Return ``(optimal cost, optimal order as tensor ids)``."""
    n = net.n
    if n > max_n:
        raise NetworkError(f"exact_linear_dp is O(2^n n); n={n} > max_n={max_n}")
    if not net.connected(range(n)):
        raise NetworkError("a linear order needs a connected network")
    members = lambda mask: [v for v in range(n) if mask >> v & 1]
    best: Dict[int, int] = {1 << v: 0 for v in range(n)}
    back: Dict[int, int] = {}
    for mask in sorted(range(1, 1 << n), key=lambda m: bin(m).count("1")):
        if bin(mask).count("1") < 2 or not net.connected(members(mask)):
            continue
        top = None
        for v in members(mask):
            rest = mask & ~(1 << v)
            if rest in best:                                  # connected and reached
                c = best[rest] + pair_cost(net, frozenset(members(rest)), frozenset((v,)))
                if top is None or c < top[0]:
                    top = (c, v)
        if top is not None:
            best[mask], back[mask] = top
    full = (1 << n) - 1
    order, mask = [], full
    while bin(mask).count("1") > 1:
        v = back[mask]
        order.append(v)
        mask &= ~(1 << v)
    order.append(members(mask)[0])
    order.reverse()
    return best[full], order
