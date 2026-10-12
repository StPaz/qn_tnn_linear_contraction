"""
The qn-cost of a contraction.

Contracting two clusters A and B across their shared bonds K: charge
conservation keeps the charges of the cut apart, so each joint cut assignment
(q_e)_{e in K} is an independent piece of work,

    qn_cost(A, B) = sum over (q_e)  t(A ; K)(q) * prod_{e in K} d(e)(q_e) * t(B ; K)(q),

with t(A ; K) and t(B ; K) the two clusters' sizes capped on the cut.  With a
single shared bond e -- the only case in a linear order on a tree --

    qn_cost(A, B) = sum_q  t(A ; e)(q) * d(e)(q) * t(B ; e)(q).

The unit is block-pair multiply-accumulates: the work a qn-aware engine such as
ITensor performs, and can count for itself.  With one sector per leg it reduces
to Stoian et al.'s Eq. (4) (:func:`p0_foundations.dense_cost.dense_cost`).
"""

from __future__ import annotations

from typing import Iterable, Sequence

from ..p0_foundations.network import Network, NetworkError
from ..p0_foundations.order import linear_cost, run_cost, tree_cost, Tree
from .capped_size import t

__all__ = ["qn_cost", "qn_linear_cost", "qn_run_cost", "qn_tree_cost"]


def qn_cost(net: Network, A: Iterable[int], B: Iterable[int]) -> int:
    A, B = frozenset(A), frozenset(B)
    if A & B:
        raise NetworkError("clusters must be disjoint")
    cut = net.cut_legs(A, B)
    if not cut:
        raise NetworkError("the two clusters share no bond")
    tA = t(net, A, cut)
    tB = t(net, B, cut)
    total = 0
    for k, a in tA.items():
        b = tB.get(k)
        if b:
            d = 1
            for leg, q in zip(cut, k):
                d *= net.profile[leg][q]
            total += a * d * b
    return total


def qn_linear_cost(net: Network, order: Sequence[int]) -> int:
    return linear_cost(net, order, qn_cost)


def qn_run_cost(net: Network, start: Iterable[int], seq: Sequence[int]) -> int:
    """qn-cost of absorbing ``seq`` one tensor at a time into the cluster ``start``."""
    return run_cost(net, tuple(start), seq, qn_cost)


def qn_tree_cost(net: Network, tr: Tree) -> int:
    return tree_cost(net, tr, qn_cost)
