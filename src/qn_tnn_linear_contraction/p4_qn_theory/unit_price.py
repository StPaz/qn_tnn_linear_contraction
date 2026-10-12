"""
The qn unit price W(S ; e): Stoian et al.'s C(S), itemised by charge.

Under the dense cost the prefix A enters a contraction as one number, cap(A), and
cost(A, S) = cap(A) * C(S).  Under the qn-cost the prefix enters as a table, its
capped size per charge on the entry bond e, and charges never mix:

    qn_cost(A, S) = sum_q  t(A ; e)(q) * W(S ; e)(q).

There is no single factor outside the sum to divide by.  W(S ; e)(q) is the price
of the subsequence S, entered through e, per unit of prefix at charge q:

    W(S ; e)(q) = d(e)(q) * t(S ; e)(q)                            S a single tensor

    W(H.T ; e)(q) = W(H ; e)(q) + sum_r t(H ; e, f)(q, r) * W(T ; f)(r)
                                                             S = the head H, then the
                                                             tail T attached to H by f

q indexes the entry bond e, r the internal bond f: different bonds, different
charge sets.  The recursion has the shape of Eq. (5); its multiplier is the head
**doubly capped**, t(H ; e, f) -- what one unit entering H at charge q leaves on f
at charge r -- where Stoian et al.'s multiplier is the scalar cap(S1)/|e|.  A
scalar factors out of a comparison; a table mixes the charges and does not.

**DUMMY(q)**: one unit of prefix at charge q.  A one-legged tensor on the entry
bond e with sign opposite to the head's and flux -sign*q, so that its only
admissible assignment is c(e) = q; with one leg the product in t is empty, so
t(DUMMY(q) ; e) = {q: 1}.  The bond keeps its real profile, so d(e)(q) is right.
W(S ; e)(q) is the qn-cost of running S after DUMMY(q).

The check W(v ; e)(q) == d(e)(q) * t(v ; e)(q) on single tensors catches a wrong
sign or flux in the dummy: a dummy with no admissible assignment prices to 0
without raising.
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

from ..p0_foundations.network import Network, NetworkError, Row
from ..p1_symmetry.capped_size import capped_size, doubly_capped_size
from ..p1_symmetry.qn_cost import qn_linear_cost

__all__ = ["dummy_row", "W", "terms", "W_by_recursion", "multiplier_by_dummy"]


def dummy_row(net: Network, head: int, entry_leg: int, q: int) -> Row:
    """DUMMY(q): one leg on ``entry_leg``, sign opposite to ``head``'s, law pins charge q."""
    s = net.sign_of[(head, entry_leg)]
    return ("DUMMY", [net.leg_names[entry_leg]], [-s], -s * q)


def W(net: Network, seq: Sequence[int], entry_leg: int) -> Dict[int, int]:
    """``{q: W(seq ; e)(q)}``: the qn-cost of running ``seq`` (in its order) after DUMMY(q)."""
    if entry_leg not in net.legs[seq[0]]:
        raise NetworkError("entry_leg must be a leg of the subsequence's first tensor")
    out = {}
    for q in net.profile[entry_leg]:
        sub = net.restricted(seq, before=[dummy_row(net, seq[0], entry_leg, q)])
        out[q] = qn_linear_cost(sub, list(range(len(seq) + 1)))
    return out


def terms(net: Network, seq: Sequence[int], entry_leg: int) -> Dict[int, Tuple[int, int, int]]:
    """
    ``{q: (d(e)(q), t(seq ; e)(q), W(seq ; e)(q))}`` at every charge q of e.

    A charge at which t(seq ; e)(q) = 0 is kept, with t = 0: on an unpruned network
    the prefix still weights it by d(e)(q) when the other candidate goes first, so the
    interchange matrix needs the entry.  On a pruned network every charge of e has
    t > 0 and nothing is zero.
    """
    tS = capped_size(net, seq, entry_leg)
    w = W(net, seq, entry_leg)
    d = net.profile[entry_leg]
    return {q: (d[q], tS.get(q, 0), w[q]) for q in d}


def W_by_recursion(net: Network, head: Sequence[int], tail: Sequence[int],
                   entry_leg: int, internal_leg: int) -> Dict[int, int]:
    """W(H.T ; e)(q) = W(H ; e)(q) + sum_r t(H ; e, f)(q, r) * W(T ; f)(r)."""
    WH = W(net, head, entry_leg)
    WT = W(net, tail, internal_leg)
    tH = doubly_capped_size(net, head, entry_leg, internal_leg)
    return {q: WH[q] + sum(w * WT[r] for (qq, r), w in tH.items() if qq == q) for q in WH}


def multiplier_by_dummy(net: Network, head: Sequence[int], entry_leg: int, internal_leg: int
                        ) -> Dict[Tuple[int, int], int]:
    """
    ``{(q, r): value}``: the capped size on f of the cluster {DUMMY(q)} + head.  This
    is t(head ; e, f) measured operationally, one dummy per charge q.
    """
    name_f = net.leg_names[internal_leg]
    out = {}
    for q in net.profile[entry_leg]:
        sub = net.restricted(head, before=[dummy_row(net, head[0], entry_leg, q)])
        for r, w in capped_size(sub, range(sub.n), sub.leg_id[name_f]).items():
            out[(q, r)] = w
    return out
