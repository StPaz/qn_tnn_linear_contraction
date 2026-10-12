"""
Certification: deciding a pair's order in every context without enumerating the
contexts.

For a pair (U, V) of sibling leaves under a parent P:

  decided    D is one-signed.  The weight table t(A ; e_U,e_V) is >= 0, so no
             prefix can overturn a unanimous vote: the order is fixed everywhere.
  certified  D has mixed signs, but no reachable prefix can tip it.
  open       neither test decides.  "Open" is the absence of a verdict, never a
             verdict.

**Why a finite test exists on a tree.**  The prefix reaches P through P's other
legs, and different sides of P are absorbed independently.  Written through P's
own admissible assignments,

    < t(A ; e_U,e_V) , D >  =  sum_r  c_r * prod_l w_l(r_l)

where r ranges over charge assignments to P's other legs, c_r collects the D
entries compatible with r, and w_l is the weight the prefix puts on leg l at
charge r_l: the leg's own dimension d(l)(r_l) if that side is not yet absorbed,
otherwise the capped size, on l, of what has been absorbed there.  The reachable
weights form a **product over legs**, and the form is **multilinear** in them.

:class:`Bounds` propagates a sound interval [lo, hi] per (directed bond, charge)
in one memoised pass over the tree: polynomial.  A multilinear form keeps one
sign over a box exactly when it does at the box's corners, so
:func:`certify_box` checks corners: sound, exponential in parent degree times
sectors.  :func:`certify_interval` bounds each term separately: polynomial,
sound, weaker.

Every certificate over-approximates the reachable set: it can fail to certify a
safe pair, never certify an unsafe one.
"""

from __future__ import annotations

import itertools
from typing import Dict, List, Optional, Tuple

from ..p0_foundations.network import Network
from ..p1_symmetry.capped_size import t
from .identity import interchange_matrix, one_signed
from .unit_price import terms

__all__ = ["sibling_pairs", "Bounds", "certify_box", "certify_interval", "certify_pair"]

Interval = Tuple[int, int]


def sibling_pairs(net: Network) -> List[Tuple[int, int, int, int, int]]:
    """``(U, V, P, e_U, e_V)`` for every two leaves (one bond each) sharing a parent P."""
    leaves = [v for v in range(net.n) if sum(net.is_bond(l) for l in net.legs[v]) == 1]
    parent = {}
    for v in leaves:
        (u, leg), = net.neighbours(v)
        parent[v] = (u, leg)
    return [(U, V, parent[U][0], parent[U][1], parent[V][1])
            for U, V in itertools.combinations(leaves, 2) if parent[U][0] == parent[V][0]]


class Bounds:
    """
    ``side(e, away_from)`` -> ``{q: (lo, hi)}``: sound bounds on t(S ; e)(q) over every
    connected set S on the far side of bond e that contains the far endpoint.  The
    far endpoint contributes its admissible assignments; each of its other legs is
    either unabsorbed (weight d) or carries the capped size of its own far side.
    Both extremes are monotone in every weight, so the product's extremes are at
    the factors' extremes.  Sound, not exact: the per-charge extremes need not be
    simultaneously reachable.
    """

    def __init__(self, net: Network):
        self.net = net
        self._memo: Dict[Tuple[int, int], Dict[int, Interval]] = {}

    def leg_interval(self, leg: int, at: int) -> Dict[int, Interval]:
        """The weight leg ``leg`` of tensor ``at`` can carry, per charge."""
        net = self.net
        prof = net.profile[leg]
        if not net.is_bond(leg):
            return {q: (d, d) for q, d in prof.items()}
        far = self.side(leg, at)
        # an absorbed far side with nothing at q contributes 0
        return {q: (min(prof[q], far[q][0] if q in far else 0),
                    max(prof[q], far[q][1] if q in far else 0)) for q in prof}

    def side(self, e: int, away_from: int) -> Dict[int, Interval]:
        key = (e, away_from)
        if key in self._memo:
            return self._memo[key]
        net = self.net
        ends = net.ends[e]
        if len(ends) == 1:
            out = {q: (d, d) for q, d in net.profile[e].items()}
            self._memo[key] = out
            return out
        c = ends[0] if ends[1] == away_from else ends[1]
        legs = net.legs[c]
        others = [l for l in legs if l != e]
        Wt = {l: self.leg_interval(l, c) for l in others}
        lo: Dict[int, int] = {}
        hi: Dict[int, int] = {}
        for k in t(net, (c,), legs):
            a = dict(zip(legs, k))
            plo = phi = 1
            for l in others:
                l_lo, l_hi = Wt[l][a[l]]
                plo *= l_lo
                phi *= l_hi
            lo[a[e]] = lo.get(a[e], 0) + plo
            hi[a[e]] = hi.get(a[e], 0) + phi
        out = {q: (lo[q], hi[q]) for q in lo}
        self._memo[key] = out
        return out


def _form(net: Network, bounds: Bounds, D, P: int, eU: int, eV: int):
    """The multilinear form's coefficients c_r and the weight box on P's other legs."""
    keysU = {a for a, _ in D}
    keysV = {b for _, b in D}
    legs = net.legs[P]
    others = [l for l in legs if l not in (eU, eV)]
    c: Dict[Tuple[int, ...], int] = {}
    for k in t(net, (P,), legs):
        a = dict(zip(legs, k))
        if a[eU] in keysU and a[eV] in keysV:
            r = tuple(a[l] for l in others)
            c[r] = c.get(r, 0) + D[(a[eU], a[eV])]
    box = {l: bounds.leg_interval(l, P) for l in others}
    return others, c, box


def certify_box(net: Network, bounds: Bounds, D, P: int, eU: int, eV: int
                ) -> Tuple[str, Optional[int]]:
    """Decided if D is one-signed; otherwise test the form's sign at every box corner."""
    sg = one_signed(D)
    if sg is not None:
        return "decided", sg
    others, c, box = _form(net, bounds, D, P, eU, eV)
    used = {cell for r, cr in c.items() if cr for cell in zip(others, r)}
    cells = [(l, q) for l in others for q in box[l] if (l, q) in used]
    vals = set()
    for choice in itertools.product((0, 1), repeat=len(cells)):
        w = {cell: box[cell[0]][cell[1]][bit] for cell, bit in zip(cells, choice)}
        tot = 0
        for r, cr in c.items():
            if cr:
                p = 1
                for l, q in zip(others, r):
                    p *= w[(l, q)]
                tot += cr * p
        if tot:
            vals.add((tot > 0) - (tot < 0))
        if len(vals) > 1:
            return "open", None
    return "certified", (vals.pop() if vals else 0)


def certify_interval(net: Network, bounds: Bounds, D, P: int, eU: int, eV: int
                     ) -> Tuple[str, Optional[int]]:
    """Polynomial and sound: bound each term by its own interval, then sum."""
    sg = one_signed(D)
    if sg is not None:
        return "decided", sg
    others, c, box = _form(net, bounds, D, P, eU, eV)
    lo = hi = 0
    for r, cr in c.items():
        plo = phi = 1
        for l, q in zip(others, r):
            a, b = box[l][q]
            plo *= a
            phi *= b
        if cr >= 0:
            lo += cr * plo
            hi += cr * phi
        else:
            lo += cr * phi
            hi += cr * plo
    if lo > 0:
        return "certified", 1
    if hi < 0:
        return "certified", -1
    if lo == hi == 0:
        return "certified", 0
    return "open", None


def certify_pair(net: Network, bounds: Bounds, U: int, V: int, P: int, eU: int, eV: int,
                 method: str = "box") -> Tuple[str, Optional[int]]:
    """Certify a sibling pair.  Sign < 0: U first.  ``method`` is "box" or "interval"."""
    D = interchange_matrix(terms(net, [U], eU), terms(net, [V], eV))
    fn = certify_box if method == "box" else certify_interval
    return fn(net, bounds, D, P, eU, eV)
