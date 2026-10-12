"""
The measurement function t: the size of a cluster, capped on some of its legs.

For a connected set of tensors S (a *cluster*) and a list of its open legs,

    t(S ; l_1, .., l_k)(q_1, .., q_k)
        =  sum over c in Adm(S) with c(l_i) = q_i for every i
           of  prod over open legs l of S not in {l_1, .., l_k}  of  d(l)(c(l)).

Adm(S) is the set of charge assignments to the legs of S that satisfy every law
in S.  The charge conditions say **which assignments count**; the capped legs say
**which dimensions are left out of the product**.  Capping a leg keeps its charge
as an index and drops its dimension, so that whoever sits on the other side of
that leg supplies the factor.  The arity fixes what is obtained:

    t(S ; )          the qn size  #qn(S): the elements the contracted tensor
                     T^[S] stores                                    -> qn_size
    t(S ; e)         the capped size per charge, capped on e         -> capped_size
    t(S ; e, f)      the doubly capped size per charge pair          -> doubly_capped_size

Uncapping is the inverse: multiply the dimension back in and sum the index away,
#qn(S) = sum_q d(e)(q) * t(S ; e)(q).  With one sector per leg, t(S ; e) is Stoian
et al.'s capped size #T(S)/|e| and t(S ; ) their #T(S).

**Variable elimination, never materialising T^[S].**  On a tree each internal
bond's charge is fixed by the charges on one side of it, so summing over internal
charges with weight 1 counts each admissible assignment of S exactly once.  Each
tensor sends its parent a message keyed by the charge on the bond between them,
built by adding the tensor's legs one at a time while tracking the running signed
charge sum; the parent bond's charge is then fixed by the tensor's law.

**t depends only on the set S**, never on an order of contraction.  Everything
in the theory rests on this: the exact linear DP's state is a set, and the tail
cancels in the interchange identity.  (The *cost* of building T^[S] does depend
on the order.)
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, Sequence, Tuple

from ..p0_foundations.network import Network, NetworkError

__all__ = ["t", "qn_size", "capped_size", "doubly_capped_size"]

KeyTuple = Tuple[Tuple[int, int], ...]          # sorted ((leg, charge), ...)


def _merge(a: KeyTuple, b: KeyTuple) -> KeyTuple:
    return tuple(sorted(a + b)) if b else a


def _eliminate(net: Network, S: frozenset, capped: frozenset) -> Dict[KeyTuple, int]:
    root = min(S)
    parent_leg = {root: None}
    order = [root]
    for v in order:
        for u, leg in net.neighbours(v):
            if u in S and u not in parent_leg:
                parent_leg[u] = leg
                order.append(u)
    msg: Dict[int, Dict[Tuple[int, KeyTuple], int]] = {}
    for v in reversed(order):
        state: Dict[int, Dict[KeyTuple, int]] = {0: {(): 1}}
        for leg, s in zip(net.legs[v], net.signs[v]):
            if leg == parent_leg[v]:
                continue
            new: Dict[int, Dict[KeyTuple, int]] = defaultdict(lambda: defaultdict(int))
            ends = net.ends[leg]
            if len(ends) == 2 and ends[0] in S and ends[1] in S:          # bond to a child
                child = ends[0] if ends[1] == v else ends[1]
                for p, kd in state.items():
                    for kt, w in kd.items():
                        for (q, kt2), w2 in msg[child].items():
                            new[p + s * q][_merge(kt, kt2)] += w * w2
            else:                                                          # open leg of S
                is_capped = leg in capped
                for p, kd in state.items():
                    for kt, w in kd.items():
                        for q, d in net.profile[leg].items():
                            if is_capped:
                                new[p + s * q][_merge(kt, ((leg, q),))] += w
                            else:
                                new[p + s * q][kt] += w * d
            state = new
        f = net.flux[v]
        if parent_leg[v] is None:
            return dict(state.get(f, {}))
        pl = parent_leg[v]
        sp = net.sign_of[(v, pl)]
        out: Dict[Tuple[int, KeyTuple], int] = defaultdict(int)
        for p, kd in state.items():
            qp = (f - p) * sp                    # sp * qp = f - p,  sp = +-1
            if qp in net.profile[pl]:
                for kt, w in kd.items():
                    out[(qp, kt)] += w
        msg[v] = out
    raise AssertionError("unreachable")


def t(net: Network, S: Iterable[int], legs: Sequence[int] = ()) -> Dict[Tuple[int, ...], int]:
    """
    t(S ; l_1, .., l_k) as ``{(q_1, .., q_k): value}``, the charges in the order the
    legs are given.  S must be connected, and every capped leg an open leg of S.
    Entries that would be zero are absent.
    """
    S = frozenset(S)
    legs = tuple(legs)
    memo = ("t", S, legs)
    hit = net._cache.get(memo)
    if hit is not None:
        return hit
    if not net.connected(S):
        raise NetworkError("a cluster must be a non-empty connected set of tensors")
    open_ = net.open_legs(S)
    bad = [net.leg_names[k] for k in legs if k not in open_]
    if bad:
        raise NetworkError(f"capped legs {bad} are not open legs of the cluster")
    out = {}
    for kt, w in _eliminate(net, S, frozenset(legs)).items():
        if w:
            charges = dict(kt)
            out[tuple(charges[k] for k in legs)] = w
    net._cache[memo] = out
    return out


def qn_size(net: Network, S: Iterable[int]) -> int:
    """#qn(S) = t(S ; ): the elements stored by the contracted tensor of the cluster S."""
    return t(net, S, ()).get((), 0)


def capped_size(net: Network, S: Iterable[int], leg: int) -> Dict[int, int]:
    """t(S ; e) as ``{q: value}``: the capped size per charge, capped on e."""
    return {k[0]: w for k, w in t(net, S, (leg,)).items()}


def doubly_capped_size(net: Network, S: Iterable[int], e: int, f: int) -> Dict[Tuple[int, int], int]:
    """t(S ; e, f) as ``{(q, q'): value}``: the doubly capped size per charge pair."""
    return t(net, S, (e, f))
