"""
Blocks of a single tensor.

A **charge assignment** c gives one charge per leg of the tensor T: c(l) in Q(l).
It is a label -- a tuple of integers -- not an array.  It is **admissible** when
it satisfies T's conservation law,

    Adm(T) = { c : sum_l s(l) * c(l) = f(T) }.

The **block** T_c is the dense sub-array of T labelled by c.  It is stored only
for c in Adm(T); for every other c it is identically zero.  Its shape is
(d(l)(c(l)))_l and its **block size** is

    size(c) = prod_l d(l)(c(l)).

**qn size** -- the elements a qn-aware engine stores:

    #qn(T) = t(T ; ) = sum over c in Adm(T) of size(c)

**Dense size** -- Stoian et al.'s #T:

    #T(T) = prod_l ( sum_q d(l)(q) ) = prod_l |l|

Expanding the dense product gives the same sum *without the admissibility
condition*, so #T(T) >= #qn(T), with equality only when every leg has one sector.
The **fill** is their ratio.  Uneven fill across tensors is what lets the
qn-optimal order differ from the dense one: a constant fill would scale every
cost alike.
"""

from __future__ import annotations

import itertools
from typing import Dict, List, Tuple

from ..p0_foundations.dense_cost import dense_size
from ..p0_foundations.network import Network
from .capped_size import qn_size

__all__ = ["admissible", "fill"]


def admissible(net: Network, v: int) -> List[Tuple[Dict[str, int], int]]:
    """``[(c, size(c))]`` for every c in Adm(T_v), c as ``{leg name: charge}``."""
    legs, signs, f = net.legs[v], net.signs[v], net.flux[v]
    out = []
    for combo in itertools.product(*[sorted(net.profile[l]) for l in legs]):
        if sum(s * q for s, q in zip(signs, combo)) != f:
            continue
        size = 1
        for l, q in zip(legs, combo):
            size *= net.profile[l][q]
        out.append(({net.leg_names[l]: q for l, q in zip(legs, combo)}, size))
    return out


def fill(net: Network, v: int) -> float:
    """#qn(T) / #T(T) for the tensor v."""
    return qn_size(net, (v,)) / dense_size(net, (v,))
