"""
The dense cost: every leg counts with its total dimension |e| = sum_q d(e)(q), and
charges are ignored.  The size of a tensor is

    #T(T) = prod_l |l|,

and contracting clusters A and B across their shared bonds costs (Stoian et al.,
Eq. 4)

    c(A, B) = #T(A) * #T(B) / prod_{shared e} |e|.

On a tree, the contracted tensor T^[S] of a connected cluster S has exactly the
open legs of S, so #T(S) is the product of their total dimensions.

This equals the qn-cost of the network's dense twin (one sector per leg); the
two differ exactly when charges split the legs unevenly.
"""

from __future__ import annotations

from typing import Iterable, Sequence

from .network import Network, NetworkError
from .order import linear_cost

__all__ = ["dense_size", "dense_cost", "dense_linear_cost"]


def dense_size(net: Network, S: Iterable[int]) -> int:
    """#T(S) = product of the total dimensions of S's open legs."""
    out = 1
    for leg in net.open_legs(S):
        out *= net.dim(leg)
    return out


def dense_cost(net: Network, A: Iterable[int], B: Iterable[int]) -> int:
    """Stoian et al.'s Eq. (4): #T(A) #T(B) / prod of the shared bonds' dimensions."""
    A, B = frozenset(A), frozenset(B)
    if A & B:
        raise NetworkError("clusters must be disjoint")
    cut = net.cut_legs(A, B)
    if not cut:
        raise NetworkError("the two clusters share no bond")
    shared = 1
    for leg in cut:
        shared *= net.dim(leg)
    return dense_size(net, A) * dense_size(net, B) // shared


def dense_linear_cost(net: Network, order: Sequence[int]) -> int:
    return linear_cost(net, order, dense_cost)
