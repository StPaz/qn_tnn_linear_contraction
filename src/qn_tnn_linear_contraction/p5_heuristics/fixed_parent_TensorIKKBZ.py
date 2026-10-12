"""
Fixed-parent TensorIKKBZ: Stoian's TensorIKKBZ under the qn-cost, with each
subsequence ranked as if its parent were the only tensor contracted before it.

The qn-cost has no context-free rank: the prefix enters through its weight
table t(A ; e), not as one positive factor.  *Fixing the parent* replaces the
prefix by {p}, whose table is a known constant, so every decision is local.

**The rank.**  For a subsequence S whose head hangs off its parent p through e:

    cost_p(S)   = qn-cost of absorbing S, in its order, right after {p}
                = sum_q t(p ; e)(q) * W(S ; e)(q)
    shrink_p(S) = #qn({p}) - #qn({p} + S)

    sigma_hat(S) = (cost_p(S), shrink_p(S)),  ordered as in Stoian et al.:

    sigma_hat(S1) < sigma_hat(S2)  <=>  cost_p(S1) shrink_p(S2) < cost_p(S2) shrink_p(S1).

With one sector per leg the parent's factor cancels and sigma_hat is Stoian's
sigma.  shrink_p may be zero or negative; the cross-multiplication handles it
as it handles |e_S| - cap(S).

**The algorithm.**  Prune; for each root, root the tree breadth-first, then
bottom-up: merge the children's rank-sorted chains, normalise (Theorem 2: while
[v] does not rank strictly below the next element, glue that element onto it
and re-rank the compound), and set v's chain to [v-compound] + the rest.  The
root's chain, flattened, is the order.  Keep the cheapest order over all roots
by :func:`qn_linear_cost`.  Optionally, :func:`repair` then swaps adjacent
tensors while an admissible swap is strictly cheaper in the actual prefix.

**What the assumption costs.**  The real prefix can be larger than {p}, and
then its weight table differs: in ``asi_minimal`` rooted at P the ranks put V
before U, right after {P} but wrong after {P, X} (the optimum ties there).

Polynomial: about n roots x n normalisation steps x one rank each, every rank
a short qn run cost plus two qn sizes by variable elimination.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from ..p0_foundations.network import Network
from ..p1_symmetry.capped_size import qn_size
from ..p1_symmetry.pruning import prune
from ..p1_symmetry.qn_cost import qn_linear_cost, qn_run_cost

__all__ = ["Seq", "rank_lt", "merge_chains", "fixed_parent_ikkbz_rooted",
           "fixed_parent_ikkbz", "repair"]


class Seq:
    """A subsequence (head first) with its rank in its parent's context."""

    __slots__ = ("tensors", "parent", "cost", "shrink")

    def __init__(self, net: Network, tensors: Sequence[int], parent: Optional[int]):
        self.tensors, self.parent = list(tensors), parent
        if parent is None:                                  # the root: never ranked
            self.cost = self.shrink = None
        else:
            self.cost = qn_run_cost(net, (parent,), self.tensors)
            self.shrink = qn_size(net, (parent,)) - qn_size(net, [parent] + self.tensors)

    def __repr__(self) -> str:
        return f"Seq({self.tensors}, p={self.parent}, cost={self.cost}, shrink={self.shrink})"


def rank_lt(a: Seq, b: Seq) -> bool:
    """sigma_hat(a) < sigma_hat(b), strictly."""
    return a.cost * b.shrink < b.cost * a.shrink


def merge_chains(chains: List[List[Seq]]) -> List[Seq]:
    """Merge rank-sorted chains, always taking the head of lowest rank."""
    chains = [list(c) for c in chains if c]
    out: List[Seq] = []
    while chains:
        best = 0
        for i in range(1, len(chains)):
            if rank_lt(chains[i][0], chains[best][0]):
                best = i
        out.append(chains[best].pop(0))
        if not chains[best]:
            chains.pop(best)
    return out


def fixed_parent_ikkbz_rooted(net: Network, root: int) -> List[int]:
    """The fixed-parent TensorIKKBZ order for one choice of root (net already pruned)."""
    parent: Dict[int, Optional[int]] = {root: None}
    order, children = [root], {root: []}
    for v in order:                                         # 1a: root the tree
        for u, _ in net.neighbours(v):
            if u not in parent:
                parent[u] = v
                children[u] = []
                children[v].append(u)
                order.append(u)
    chain: Dict[int, List[Seq]] = {}
    for v in reversed(order):                               # 1c: leaves up to the root
        merged = merge_chains([chain[c] for c in children[v]])
        node = Seq(net, [v], parent[v])
        if parent[v] is not None:
            while merged and not rank_lt(node, merged[0]):  # normalise
                node = Seq(net, node.tensors + merged.pop(0).tensors, parent[v])
        chain[v] = [node] + merged
    return [x for s in chain[root] for x in s.tensors]      # 1d


def repair(net: Network, order: Sequence[int]) -> List[int]:
    """Swap adjacent tensors while the swap is admissible and strictly cheaper."""
    order = list(order)
    changed = True
    while changed:
        changed = False
        for i in range(1, len(order) - 1):              # swapping the first pair changes nothing
            a, b = order[i], order[i + 1]
            prefix = order[:i]
            if not net.cut_legs(prefix, (b,)):              # b must attach to the prefix
                continue
            if qn_run_cost(net, prefix, [b, a]) < qn_run_cost(net, prefix, [a, b]):
                order[i], order[i + 1] = b, a
                changed = True
    return order


def fixed_parent_ikkbz(net: Network, repair_order: bool = False) -> Tuple[int, List[int]]:
    """
    Best fixed-parent TensorIKKBZ order over all roots: ``(qn-cost, order)``.

    The network is pruned first (a no-op if it already is); the cost is the qn-cost
    on the pruned network.  ``repair_order`` applies :func:`repair` to the winner.
    """
    net, _ = prune(net)
    best = None
    for root in range(net.n):
        order = fixed_parent_ikkbz_rooted(net, root)
        c = qn_linear_cost(net, order)
        if best is None or c < best[0]:
            best = (c, order)
    if repair_order:
        order = repair(net, best[1])
        best = (qn_linear_cost(net, order), order)
    return best
