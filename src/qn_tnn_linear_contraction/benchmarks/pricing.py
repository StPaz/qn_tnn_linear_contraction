"""
Pricing: every planner's tree is priced here, by the package's own cost
functions, never by the planner.

    price(net, tree) = {"dense": tree_cost(net, tree, dense_cost),
                        "qn":    tree_cost(net, tree, qn_cost)}

``dense`` is Stoian et al.'s Eq. (4) summed over the contractions (one
multiply-accumulate per element of the pair's index space, every leg at its total
dimension |e|); ``qn`` is the qn-cost in block-pair multiply-accumulates.  A tree
whose contraction joins two clusters sharing no bond is refused.
"""

from __future__ import annotations

from typing import Dict

from ..p0_foundations.dense_cost import dense_cost
from ..p0_foundations.network import Network
from ..p0_foundations.order import Tree, tree_cost, tree_members
from ..p1_symmetry.qn_cost import qn_cost

__all__ = ["price", "is_complete"]


def is_complete(net: Network, tree: Tree) -> bool:
    """The tree contains every tensor exactly once."""
    def leaves(t):
        return [t] if isinstance(t, int) else leaves(t[0]) + leaves(t[1])
    return sorted(leaves(tree)) == list(range(net.n)) and tree_members(tree) == frozenset(range(net.n))


def price(net: Network, tree: Tree) -> Dict[str, int]:
    if not is_complete(net, tree):
        raise ValueError("the tree must contain every tensor exactly once")
    return {"dense": tree_cost(net, tree, dense_cost), "qn": tree_cost(net, tree, qn_cost)}
