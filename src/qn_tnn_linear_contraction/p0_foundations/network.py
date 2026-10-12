"""
A U(1)-symmetric tree tensor network.

**Legs.**  A leg e carries a charge set Q(e) and a dimension table d(e), written
``{charge: dimension}``.  A leg used by two tensors is a *bond*; a leg used by one
is *open* (physical).

**Tensors.**  Each tensor T has an ordered list of legs, one sign s(l) per leg
(+1 outgoing, -1 incoming) and a flux f(T).  A charge assignment c -- one charge
c(l) in Q(l) per leg -- is *admissible* for T when

    sum_l  s(l) * c(l)  =  f(T).

The set of admissible assignments is Adm(T).  The block T_c is the dense
sub-array labelled by c; it is stored only for c in Adm(T).

A bond carries opposite signs at its two ends: charge flows out of one tensor
into the other.  In figures a bond is drawn as an arrow from its +1 end to its
-1 end.

**Trees only.**  The network must be a tree (or a forest).  The theory depends on
it: the capped sizes of a cluster are computed exactly by variable elimination,
and the certificates rest on the product structure of a tree.

**No pruning happens here.**  Construction keeps every declared charge.  Charges
that no global configuration reaches are removed only by an explicit call to
:func:`p1_symmetry.pruning.prune`.
"""

from __future__ import annotations

from typing import Dict, FrozenSet, Iterable, List, Sequence, Tuple

__all__ = ["Network", "NetworkError", "Profile", "Row"]

Profile = Dict[int, int]                                  # charge -> dimension
Row = Tuple[str, Sequence[str], Sequence[int], int]       # (name, legs, signs, flux)


class NetworkError(ValueError):
    """An invalid network, or an operation it does not support."""


class Network:
    def __init__(self, indices: Dict[str, Profile], rows: Sequence[Row], name: str = "network"):
        rows = [(n, list(l), list(s), int(f)) for n, l, s, f in rows]
        used = {leg for _, legs, _, _ in rows for leg in legs}
        missing = used - set(indices)
        if missing:
            raise NetworkError(f"legs used but not declared: {sorted(missing)}")

        self.name = name
        self.rows = rows
        self.leg_names: List[str] = sorted(used)
        self.leg_id: Dict[str, int] = {n: i for i, n in enumerate(self.leg_names)}
        self.profile: List[Profile] = [dict(sorted(indices[n].items())) for n in self.leg_names]
        if any(not p for p in self.profile):
            raise NetworkError("every leg needs at least one charge sector")
        self.names: List[str] = [r[0] for r in rows]
        if len(set(self.names)) != len(self.names):
            raise NetworkError("tensor names must be unique")
        self.index_of: Dict[str, int] = {n: i for i, n in enumerate(self.names)}

        self.legs: List[Tuple[int, ...]] = []
        self.signs: List[Tuple[int, ...]] = []
        self.flux: List[int] = []
        self.ends: List[List[int]] = [[] for _ in self.leg_names]
        self.sign_of: Dict[Tuple[int, int], int] = {}
        for v, (n, legs, signs, f) in enumerate(rows):
            if len(legs) != len(signs) or len(set(legs)) != len(legs):
                raise NetworkError(f"tensor {n!r}: one sign per leg, legs distinct")
            if any(s not in (1, -1) for s in signs):
                raise NetworkError(f"tensor {n!r}: signs must be +1 or -1")
            ids = tuple(self.leg_id[l] for l in legs)
            self.legs.append(ids)
            self.signs.append(tuple(signs))
            self.flux.append(f)
            for leg, s in zip(ids, signs):
                self.ends[leg].append(v)
                self.sign_of[(v, leg)] = s
        for leg, ends in enumerate(self.ends):
            if len(ends) > 2:
                raise NetworkError(f"leg {self.leg_names[leg]!r} is used by {len(ends)} tensors")
            if len(ends) == 2 and self.sign_of[(ends[0], leg)] == self.sign_of[(ends[1], leg)]:
                raise NetworkError(f"bond {self.leg_names[leg]!r} needs opposite signs at its ends")
        bonds = sum(1 for leg in range(len(self.leg_names)) if self.is_bond(leg))
        if bonds != self.n - len(self._components(range(self.n))):
            raise NetworkError("the network must be a tree (or forest): it contains a cycle")
        self._cache: Dict = {}

    # ---------------------------------------------------------------- structure
    @property
    def n(self) -> int:
        return len(self.names)

    def is_bond(self, leg: int) -> bool:
        return len(self.ends[leg]) == 2

    def d(self, leg: int) -> Profile:
        """d(e): the dimension table of leg e, ``{charge: dimension}``."""
        return self.profile[leg]

    def dim(self, leg: int) -> int:
        """|e| = sum_q d(e)(q): the total dimension a charge-blind planner sees."""
        return sum(self.profile[leg].values())

    def neighbours(self, v: int) -> List[Tuple[int, int]]:
        """``[(u, bond)]`` for every tensor u sharing a bond with v."""
        return [(u, leg) for leg in self.legs[v] if self.is_bond(leg)
                for u in self.ends[leg] if u != v]

    def open_legs(self, S: Iterable[int]) -> FrozenSet[int]:
        """Legs with exactly one end in S: the legs of the contracted tensor T^[S]."""
        S = set(S)
        return frozenset(leg for v in S for leg in self.legs[v]
                         if sum(e in S for e in self.ends[leg]) == 1)

    def cut_legs(self, A: Iterable[int], B: Iterable[int]) -> Tuple[int, ...]:
        """Bonds with one end in A and the other in B."""
        A, B = set(A), set(B)
        return tuple(sorted(leg for v in A for leg in self.legs[v]
                            if self.is_bond(leg) and any(e in B for e in self.ends[leg])))

    def connected(self, S: Iterable[int]) -> bool:
        S = set(S)
        return bool(S) and len(self._components(S)) == 1

    def _components(self, S: Iterable[int]) -> List[FrozenSet[int]]:
        S, out = set(S), []
        while S:
            start = min(S)
            comp, stack = {start}, [start]
            while stack:
                x = stack.pop()
                for u, _ in self.neighbours(x):
                    if u in S and u not in comp:
                        comp.add(u)
                        stack.append(u)
            out.append(frozenset(comp))
            S -= comp
        return out

    # ---------------------------------------------------------------- derived networks
    def dense_twin(self) -> "Network":
        """Every leg collapsed to one sector of its total dimension |e|; every flux 0."""
        idx = {n: {0: self.dim(i)} for i, n in enumerate(self.leg_names)}
        return Network(idx, [(n, l, s, 0) for n, l, s, _ in self.rows], self.name + "-dense")

    def restricted(self, tensors: Sequence[int], before: Sequence[Row] = (),
                   after: Sequence[Row] = (), name: str = "sub") -> "Network":
        """
        ``before`` rows, then these tensors in the given order, then ``after`` rows,
        keeping this network's leg profiles.  Used to measure a subsequence in isolation.
        """
        rows = list(before) + [self.rows[v] for v in tensors] + list(after)
        legs = {leg for _, ls, _, _ in rows for leg in ls}
        idx = {leg: dict(self.profile[self.leg_id[leg]]) for leg in legs}
        return Network(idx, rows, name)

    def __repr__(self) -> str:
        return f"Network({self.name!r}, {self.n} tensors, {len(self.leg_names)} legs)"
