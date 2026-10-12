"""
The per-sector interchange identity.

For two candidates U and V -- subsequences attached to a prefix cluster A through
distinct bonds e_U and e_V, both available after A --

    Delta = C(A U V) - C(A V U) = < t(A ; e_U, e_V) , D(U,V ; e_U, e_V) >

    D(U,V ; e_U, e_V)(q, q') = W(U ; e_U)(q) * ( d(e_V)(q') - t(V ; e_V)(q') )
                             - W(V ; e_V)(q') * ( d(e_U)(q) - t(U ; e_U)(q) )

The weight table t(A ; e_U, e_V) is the prefix **doubly capped**: its size at
e_U = q and e_V = q' jointly, both bonds' own dimensions excluded.  It is a table,
not two lists: the two bonds are correlated through A's own conservation laws, so
it does not factor into its two single-capped marginals.  The prefix is not the
parent; it is everything contracted so far, and it contains both candidates'
parents.

**Derivation.**  Absorbing U first, the cut is e_U and e_V is still an open leg of
A, so uncapping e_V gives t(A ; e_U)(q) = sum_q' t(A ; e_U,e_V)(q,q') d(e_V)(q'):

    qn_cost(A, U)     = sum_{q,q'} t(A ; e_U,e_V)(q,q') d(e_V)(q')  W(U ; e_U)(q)
    qn_cost(A+U, V)   = sum_{q,q'} t(A ; e_U,e_V)(q,q') t(U ; e_U)(q) W(V ; e_V)(q')

the second because composing across the cut e_U gives
t(A+U ; e_V)(q') = sum_q t(A ; e_U,e_V)(q,q') t(U ; e_U)(q).  Add, do the same
with V first, subtract, and collect by which candidate supplies W.  Every step
after the pair costs the same in both orders: A+U+V is the same set either way,
and t depends only on the set.

**Relation to Stoian et al.**  With one sector D has one entry,
C(U)(|e_V| - cap(V)) - C(V)(|e_U| - cap(U)): their Theorem 1 comparison.  The
weight table has one entry, a positive number, so sign(Delta) = sign(D) whatever
the prefix: ASI.  Their proof reaches this by dividing both sides by the prefix's
capped size.  With several sectors their Eq. (6) becomes a sum, the weight is a
table, and nothing can be divided out.  A positive scalar cannot reverse an
inequality; a non-negative table can re-weight a sum.

**Consequence.**  t(A ; e_U,e_V) >= 0 always, so if every entry of D has the same
sign no prefix can change the sign of Delta: the pair's order is fixed in every
context (:func:`one_signed`).  If D has mixed signs the order may depend on the
prefix, and on the ``asi_minimal`` and ``demo`` networks it does.
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence, Tuple

from ..p0_foundations.network import Network, NetworkError
from ..p1_symmetry.capped_size import doubly_capped_size
from ..p1_symmetry.qn_cost import qn_run_cost
from .unit_price import terms

__all__ = ["interchange_matrix", "one_signed", "delta_identity", "delta_direct"]

Terms = Dict[int, Tuple[int, int, int]]


def interchange_matrix(TU: Terms, TV: Terms) -> Dict[Tuple[int, int], int]:
    """D(U,V ; e_U,e_V)(q, q') from the (d, t, W) terms of the two candidates.  D < 0: U first."""
    return {(a, b): TU[a][2] * (TV[b][0] - TV[b][1]) - TV[b][2] * (TU[a][0] - TU[a][1])
            for a in TU for b in TV}


def one_signed(D: Dict[Tuple[int, int], int]) -> Optional[int]:
    """-1 / +1 / 0 if every non-zero entry agrees (the order is fixed); None if mixed."""
    signs = {(x > 0) - (x < 0) for x in D.values() if x}
    if len(signs) > 1:
        return None
    return signs.pop() if signs else 0


def delta_identity(net: Network, A: Iterable[int], U: Sequence[int], eU: int,
                   V: Sequence[int], eV: int) -> int:
    """< t(A ; e_U,e_V) , D(U,V ; e_U,e_V) >."""
    A = frozenset(A)
    open_ = net.open_legs(A)
    if eU not in open_ or eV not in open_:
        raise NetworkError("both candidates must be available after the prefix")
    D = interchange_matrix(terms(net, U, eU), terms(net, V, eV))
    tA = doubly_capped_size(net, A, eU, eV)
    return sum(w * D[k] for k, w in tA.items() if k in D)


def delta_direct(net: Network, A: Iterable[int], U: Sequence[int], V: Sequence[int]) -> int:
    """C(A U V) - C(A V U), by pricing both orders outright."""
    return qn_run_cost(net, A, list(U) + list(V)) - qn_run_cost(net, A, list(V) + list(U))
