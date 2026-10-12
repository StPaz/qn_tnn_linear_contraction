"""
TensorIKKBZ -- Stoian, Milbradt & Mendl, SIAM J. Sci. Comput. 46(5):B647 (2024).
The optimal linear order under the dense cost, in polynomial time.

**Full and capped size.**  The full size of a tensor is #T(T) = prod_l |l|.  The
capped size of a subsequence S is the size of T^[S] without the leg e_S to its
parent:

    cap(S) = #T(S) / |e_S|.

**Eq. (5): the unit price C(S)**, the price of S per unit of what came before it:

    C(S) = 0                                        S empty, or S = the root
           #T(v)                                    S = a single non-root tensor v   (full)
           C(S1) + cap(S1)/|e_{S1,S2}| * C(S2)      S = S1 S2                        (capped)

Contraction cost is linear in the size of the prefix, so absorbing S costs
(capped size of the prefix) * C(S).  The multiplier cap(S1)/|e| is what S1 leaves
behind, per state of the next cut.  For a sequence starting at the root, C is the
literal total cost.

**Eq. (6):**  cap(S1 S2) = cap(S1) * cap(S2) / |e_{S1,S2}|.

**Theorem 1: the rank.**  sigma(S) = (C(S), |e_S| - cap(S)), ordered by

    sigma(U) <= sigma(V)   <=>   sigma_1(U) sigma_2(V) <= sigma_2(U) sigma_1(V):

cost per unit of shrinkage.  C has the adjacent-sequence-interchange (ASI)
property for sigma: comparing U and V needs nothing about the prefix, because
under the dense cost the prefix enters every term as one positive factor.

**TensorIKKBZ.**  For each root: rank every tensor; *normalise* (Theorem 2: while
a tensor's rank is not below the next element of its children's merged chain,
merge the two into a compound -- some optimal sequence has them adjacent); merge
the children's rank-sorted chains.  The best order over all roots is optimal
under the dense cost.

Everything here uses total leg dimensions.  Applied to a U(1) network it is the
charge-blind planner: it optimises the dense cost, which is what ITensor's
planner does.  Price its order with :func:`p1_symmetry.qn_cost.qn_linear_cost` to
see what that plan actually costs.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

from ..p0_foundations.dense_cost import dense_linear_cost
from ..p0_foundations.network import Network, NetworkError

__all__ = ["full_size", "cap", "unit_price", "Compound", "rank", "rank_le",
           "tensor_ikkbz_rooted", "tensor_ikkbz"]


def full_size(net: Network, v: int) -> int:
    """#T(v) = product of total leg dimensions."""
    out = 1
    for leg in net.legs[v]:
        out *= net.dim(leg)
    return out


def cap(net: Network, v: int, parent_leg: int) -> Fraction:
    """cap(v) = #T(v) / |e_parent|: the capped size of a single tensor."""
    return Fraction(full_size(net, v), net.dim(parent_leg))


def unit_price(net: Network, seq: Sequence[int], entry_leg: Optional[int] = None
               ) -> Tuple[Fraction, Fraction]:
    """
    ``(C(seq), cap(seq))`` by Eqs. (5) and (6).  ``entry_leg`` is the bond by
    which seq[0] attaches to its parent; ``None`` means seq[0] is the root.
    Each later tensor must share exactly one bond with the tensors before it.
    """
    v1 = seq[0]
    f1 = full_size(net, v1)
    if entry_leg is None:
        C, c = Fraction(0), Fraction(f1)                            # the root
    else:
        C, c = Fraction(f1), Fraction(f1, net.dim(entry_leg))       # full size
    acc = [v1]
    for v in seq[1:]:
        cut = net.cut_legs(acc, (v,))
        if len(cut) != 1:
            raise NetworkError("each tensor must share exactly one bond with those before it")
        e = net.dim(cut[0])
        fv = full_size(net, v)
        C = C + c / e * fv                                          # Eq. (5)
        c = c * Fraction(fv, e) / e                                 # Eq. (6)
        acc.append(v)
    return C, c


class Compound:
    """A normalised run of tensors: its unit price, capped size and entry dimension."""

    __slots__ = ("tensors", "C", "cap", "e_in")

    def __init__(self, tensors: List[int], C: Fraction, cap_: Fraction, e_in: Optional[int]):
        self.tensors, self.C, self.cap, self.e_in = tensors, C, cap_, e_in

    @classmethod
    def single(cls, net: Network, v: int, parent_leg: Optional[int]) -> "Compound":
        C, c = unit_price(net, [v], parent_leg)
        return cls([v], C, c, None if parent_leg is None else net.dim(parent_leg))

    def then(self, other: "Compound") -> "Compound":
        """self followed by other, whose head attaches inside self (Eqs. 5 and 6)."""
        e = other.e_in
        return Compound(self.tensors + other.tensors,
                        self.C + self.cap / e * other.C,
                        self.cap * other.cap / e, self.e_in)

    def __repr__(self) -> str:
        return f"Compound({self.tensors}, C={self.C}, cap={self.cap}, e={self.e_in})"


def rank(c: Compound) -> Tuple[Fraction, Fraction]:
    """sigma(S) = (C(S), |e_S| - cap(S))."""
    if c.e_in is None:
        raise NetworkError("the root is never ranked")
    return c.C, c.e_in - c.cap


def rank_le(a: Compound, b: Compound, strict: bool = False) -> bool:
    """sigma(a) <= sigma(b)  <=>  sigma_1(a) sigma_2(b) <= sigma_2(a) sigma_1(b)."""
    a1, a2 = rank(a)
    b1, b2 = rank(b)
    return a1 * b2 < a2 * b1 if strict else a1 * b2 <= a2 * b1


def _merge_chains(chains: List[List[Compound]]) -> List[Compound]:
    chains = [list(c) for c in chains if c]
    out: List[Compound] = []
    while chains:
        best = 0
        for i in range(1, len(chains)):
            if rank_le(chains[i][0], chains[best][0], strict=True):
                best = i
        out.append(chains[best].pop(0))
        if not chains[best]:
            chains.pop(best)
    return out


def tensor_ikkbz_rooted(net: Network, root: int) -> List[int]:
    """The TensorIKKBZ order for one choice of root."""
    parent_leg: Dict[int, Optional[int]] = {root: None}
    order, children = [root], {root: []}
    for v in order:
        for u, leg in net.neighbours(v):
            if u not in parent_leg:
                parent_leg[u] = leg
                children[u] = []
                children[v].append(u)
                order.append(u)
    chain: Dict[int, List[Compound]] = {}
    for v in reversed(order):
        merged = _merge_chains([chain[c] for c in children[v]])
        node = Compound.single(net, v, parent_leg[v])
        if parent_leg[v] is not None:
            while merged and not rank_le(node, merged[0], strict=True):     # normalise
                node = node.then(merged.pop(0))
        chain[v] = [node] + merged
    return [x for c in chain[root] for x in c.tensors]


def tensor_ikkbz(net: Network) -> Tuple[int, List[int]]:
    """Best TensorIKKBZ order over all roots, by the dense cost: ``(dense cost, order)``."""
    best = None
    for root in range(net.n):
        order = tensor_ikkbz_rooted(net, root)
        c = dense_linear_cost(net, order)
        if best is None or c < best[0]:
            best = (c, order)
    return best
