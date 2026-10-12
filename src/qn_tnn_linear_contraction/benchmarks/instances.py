"""
Seeded benchmark networks.  Every generator returns a **pruned** :class:`Network`
wrapped in an :class:`Instance` tagged ``(family, n, seed, params)``; the same
arguments always give the same network.

Families:

* ``fixture``: the six example networks of :mod:`fixtures`, pruned.
* ``mps``: an open chain of n sites at fixed particle number N.  Site k has a
  physical leg p_k with Q(p_k) = {0, 1}, d(p_k)(q) = 1, and the law
  b_{k-1} + p_k - b_k = 0; the flux N sits on the last tensor.  The bond b_k
  carries the particle number of sites 0..k, and

      d(b_k)(q) = min(chi, C(k+1, q), C(n-k-1, N-q)),

  the exact sector dimension capped at chi.  The filling N/n is swept over
  :data:`FILLINGS`; chi is drawn from the skewed distribution below.
* ``ttn``: a binary tree tensor network at fixed particle number: n tensors in
  heap order, every missing child slot filled by a physical leg (n + 1 sites).
  The bond above a tensor carries the particle number of its subtree, with the
  same capped binomial dimensions; the flux N sits on the root.
* ``random``: a random recursive tree; every leg has 1-3 charge sectors with
  d(e)(q) in 1..6.
* ``star``: a centre with 4-8 leaves.  Each bond's total dimension |e| is drawn
  from the skewed distribution and split across 1-3 charge sectors.

``random`` and ``star`` are redrawn (from the same seeded stream) until every
bond keeps |e| >= 2 after pruning.

**The three topologies** (:data:`TOPOLOGIES`, :func:`parents`), used by
:func:`open_tree` and :func:`closed_tree`:

* ``mps``: a chain, T0 - T1 - ... - T(n-1); one physical leg per tensor.
* ``ttn``: a binary tree in heap order (the parent of Tv is T((v-1)//2));
  physical legs fill the missing child slots, so the n tensors carry n + 1
  sites and only the leaves and half-filled tensors touch the physical level.
  At n = 2^h - 1 this is the HT of Stoian et al.'s benchmark (Netzwerk's
  ``ttn`` generator: a complete binary tree whose lowest-level tensors carry
  two open legs each).
* ``ht``: the hierarchical Tucker format proper (Hackbusch; Grasedyck): a
  balanced dimension tree over L leaves, each leaf a matrix with one physical
  leg, each interior tensor three bonds, the root two.  n = 2L - 1, so n is
  odd.  Leaf ranges are halved top-down, the larger half to the left.
* ``ftps``: a comb.  A spine of w = max(2, round(sqrt(n))) tensors forms a
  chain; the remaining tensors are appended round-robin as one arm (a chain)
  below each spine tensor.  One physical leg per tensor.

:func:`open_tree` is an open tree at fixed particle number N, with the
physical legs as open legs.  The bond above Tv carries the particle number of
the m_v sites below it; its live charges are the **window** round(N m_v / sites)
+- width, clipped to the feasible range, and its total dimension |e| (drawn
from the skewed distribution, at least one per sector) is split at random
across the window.  Every bond then keeps two or three live sectors at every
n, mostly with unequal dimensions, which is what separates qn-aware planners
from charge-blind ones.

:func:`closed_tree` has no open legs: each tensor carries a flux in {-1, 0, 1}
(the root's is fixed by the others), and each bond is declared with three
charges around the one its subtree forces.  After pruning **every bond keeps
exactly one live sector**, because the charge on a bond equals the total flux
on one side of it.  The qn-cost of any order is then the dense cost of the
pruned network, and every planner agrees.

**Skewed dimensions** as in Stoian et al.'s Netzwerk ``gen.py``, with f = 2:
50% in [f, f^2], 40% in [f^2, f^3], 10% in [f^3, f^4].

**Every network has a valid configuration.**  The ``random`` and ``star``
generators build the tree leaves-up, choosing each bond's charge set Q(e) among
the charges its subtree can reach, and carry one drawn assignment that satisfies
every law (see :func:`_charged`); then :func:`prune` removes what no global
configuration reaches.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from math import comb
from typing import Dict, Iterator, List, Sequence, Tuple

from .. import fixtures as fx
from ..p0_foundations.network import Network
from ..p1_symmetry.pruning import prune

__all__ = ["Instance", "FILLINGS", "TOPOLOGIES", "skewed_dim", "fixtures", "mps", "ttn",
           "random_tree", "star", "parents", "layout", "open_tree", "closed_tree", "suite"]

FILLINGS = (0.1, 0.25, 0.5, 0.75, 0.9)
PHYS = {0: 1, 1: 1}
TOPOLOGIES = ("mps", "ttn", "ht", "ftps")


@dataclass
class Instance:
    family: str
    n: int
    seed: int
    params: Dict[str, object] = field(default_factory=dict)
    net: Network = None

    @property
    def params_str(self) -> str:
        return ";".join(f"{k}={v}" for k, v in sorted(self.params.items()))

    @property
    def key(self) -> Tuple[str, int, int, str]:
        return self.family, self.n, self.seed, self.params_str

    def __repr__(self) -> str:
        return f"Instance({self.family}, n={self.n}, seed={self.seed}, {self.params_str})"


def _pruned(family: str, seed: int, params: Dict[str, object], net: Network) -> Instance:
    net, _ = prune(net)
    return Instance(family, net.n, seed, params, net)


def skewed_dim(rng: random.Random, f: int = 2) -> int:
    """A dimension drawn as in Netzwerk's gen.py: 50% [f, f^2], 40% [f^2, f^3], 10% [f^3, f^4]."""
    r = rng.random()
    lo, hi = (f, f ** 2) if r < 0.5 else (f ** 2, f ** 3) if r < 0.9 else (f ** 3, f ** 4)
    return rng.randint(lo, hi)


def _split(rng: random.Random, total: int, k: int) -> List[int]:
    """total split into min(k, total) positive parts."""
    k = min(k, total)
    cuts = sorted(rng.sample(range(1, total), k - 1))
    return [b - a for a, b in zip([0] + cuts, cuts + [total])]


# ---------------------------------------------------------------- fixtures

def fixtures() -> List[Instance]:
    out = []
    for f in (fx.asi_minimal, fx.demo, fx.crossover, fx.fig11, fx.certified_example,
              fx.pruning_example):
        net = f()
        out.append(_pruned("fixture", 0, {"name": net.name}, net))
    return out


# ---------------------------------------------------------------- fixed particle number

def _particles(n_sites: int, filling: float) -> int:
    return max(1, min(n_sites - 1, round(filling * n_sites)))


def _sector_dims(m: int, sites: int, N: int, chi: int) -> Dict[int, int]:
    """d(b)(q) for a bond with m sites on one side: min(chi, C(m, q), C(sites - m, N - q))."""
    out = {}
    for q in range(max(0, N - (sites - m)), min(m, N) + 1):
        d = min(chi, comb(m, q), comb(sites - m, N - q))
        if d:
            out[q] = d
    return out


def mps(n: int, filling: float, seed: int) -> Instance:
    rng = random.Random(f"mps/{n}/{filling}/{seed}")
    chi = skewed_dim(rng)
    N = _particles(n, filling)
    idx, rows = {}, []
    for k in range(n):
        idx[f"p{k}"] = dict(PHYS)
        legs, signs = [f"p{k}"], [1]
        if k > 0:
            legs.insert(0, f"b{k - 1}")
            signs.insert(0, 1)
        if k < n - 1:
            idx[f"b{k}"] = _sector_dims(k + 1, n, N, chi)
            legs.append(f"b{k}")
            signs.append(-1)
        rows.append((f"S{k}", legs, signs, N if k == n - 1 else 0))
    return _pruned("mps", seed, {"filling": filling, "N": N, "chi": chi},
                   Network(idx, rows, f"mps-{n}-{filling}-{seed}"))


def ttn(n: int, filling: float, seed: int) -> Instance:
    rng = random.Random(f"ttn/{n}/{filling}/{seed}")
    chi = skewed_dim(rng)
    sites = n + 1
    N = _particles(sites, filling)
    children = {v: [c for c in (2 * v + 1, 2 * v + 2) if c < n] for v in range(n)}
    m = {}
    for v in reversed(range(n)):
        m[v] = sum(m[c] for c in children[v]) + (2 - len(children[v]))
    idx, rows = {}, []
    for v in range(n):
        legs, signs = [], []
        for c in children[v]:
            legs.append(f"b{c}")
            signs.append(1)
        for j in range(2 - len(children[v])):
            idx[f"p{v}_{j}"] = dict(PHYS)
            legs.append(f"p{v}_{j}")
            signs.append(1)
        if v > 0:
            idx[f"b{v}"] = _sector_dims(m[v], sites, N, chi)
            legs.append(f"b{v}")
            signs.append(-1)
        rows.append((f"T{v}", legs, signs, N if v == 0 else 0))
    return _pruned("ttn", seed, {"filling": filling, "N": N, "chi": chi},
                   Network(idx, rows, f"ttn-{n}-{filling}-{seed}"))


# ---------------------------------------------------------------- random charges

def _charged(rng: random.Random, parent: Sequence[int], bond_dims, open_dims,
             name: str) -> Network:
    """
    A tree with one open leg per tensor; ``parent[v] < v`` for every v > 0.

    Built leaves-up so that every bond charge is reachable from below: tensor v
    draws its open leg (1-3 consecutive charges around a drawn one) and a flux,
    collects the set R of charges its parent bond can take given the legs below
    it, and keeps a run of 1-3 consecutive members of R as Q(parent bond).  One
    drawn charge per leg is carried along and satisfies every law, so the
    network has a valid configuration; the root's flux is fixed by it.
    ``bond_dims(k)`` / ``open_dims(k)`` return at most k sector dimensions.
    """
    n = len(parent)
    idx: Dict[str, Dict[int, int]] = {}
    drawn: Dict[str, int] = {}
    legs: List[List[Tuple[str, int]]] = [[] for _ in range(n)]
    rows: Dict[int, Tuple] = {}
    for v in reversed(range(n)):
        x = f"x{v}"
        dims = open_dims(rng.randint(1, 3))
        c = rng.choice((-1, 0, 1))
        start = c - rng.randrange(len(dims))
        idx[x], drawn[x] = {start + i: d for i, d in enumerate(dims)}, c
        legs[v].append((x, rng.choice((1, -1))))
        sums = {0}                                     # what the legs so far can sum to
        for l, s in legs[v]:
            sums = {t + s * q for t in sums for q in idx[l]}
        here = sum(s * drawn[l] for l, s in legs[v])
        if v == 0:
            flux = here
        else:
            flux = rng.choice((-1, 0, 1))
            e, sp = f"e{parent[v]}_{v}", rng.choice((1, -1))
            reach = sorted({(flux - t) * sp for t in sums})     # sp * q + t = flux
            drawn[e] = (flux - here) * sp
            dims = bond_dims(min(rng.randint(1, 3), len(reach)))
            i = reach.index(drawn[e])
            lo = rng.randint(max(0, i - len(dims) + 1), min(i, len(reach) - len(dims)))
            idx[e] = dict(zip(reach[lo:lo + len(dims)], dims))
            legs[v].append((e, sp))
            legs[parent[v]].append((e, -sp))
        rows[v] = (f"T{v}", [l for l, _ in legs[v]], [s for _, s in legs[v]], flux)
    return Network(idx, [rows[v] for v in range(n)], name)


def _redraw(family: str, seed: int, params: Dict[str, object], build) -> Instance:
    """
    Draw until every bond keeps |e| >= 2 after pruning.  A bond of total dimension
    1 is a product, not a contraction: charge-blind libraries then pair clusters
    that share no bond, which the package refuses to price.
    """
    for _ in range(1000):
        inst = _pruned(family, seed, params, build())
        net = inst.net
        if all(net.dim(l) >= 2 for l in range(len(net.leg_names)) if net.is_bond(l)):
            return inst
    raise RuntimeError(f"{family} seed {seed}: no draw with every bond |e| >= 2")


def random_tree(n: int, seed: int) -> Instance:
    rng = random.Random(f"random/{n}/{seed}")

    def build() -> Network:
        parent = [-1] + [rng.randrange(v) for v in range(1, n)]
        small = lambda k: [rng.randint(1, 6) for _ in range(k)]
        return _charged(rng, parent, small, small, f"random-{n}-{seed}")
    return _redraw("random", seed, {}, build)


def star(leaves: int, seed: int) -> Instance:
    rng = random.Random(f"star/{leaves}/{seed}")
    parent = [-1] + [0] * leaves
    bond = lambda k: _split(rng, skewed_dim(rng), k)
    phys = lambda k: [1] * k
    return _redraw("star", seed, {"leaves": leaves},
                   lambda: _charged(rng, parent, bond, phys, f"star-{leaves}-{seed}"))


# ---------------------------------------------------------------- the three topologies

def parents(topology: str, n: int) -> List[int]:
    """
    The tree of ``topology`` on n tensors as a parent list: ``parent[0] = -1`` and
    ``parent[v] < v`` for v > 0, so T0 is the root and the list is a top-down order.
    ``ht`` needs an odd n (2L - 1 tensors for L leaves).
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    if topology == "mps":
        return [-1] + list(range(n - 1))
    if topology == "ttn":
        return [-1] + [(v - 1) // 2 for v in range(1, n)]
    if topology == "ht":
        if n % 2 == 0:
            raise ValueError("an HT has 2L - 1 tensors for L leaves: n must be odd")
        par = [-1]
        queue = [(0, 0, (n + 1) // 2)]             # (tensor, first leaf, one past its last leaf)
        while queue:
            v, lo, hi = queue.pop(0)
            if hi - lo == 1:                       # a leaf: one physical leg, no children
                continue
            mid = (lo + hi + 1) // 2
            for a, b in ((lo, mid), (mid, hi)):
                par.append(v)
                queue.append((len(par) - 1, a, b))
        return par
    if topology == "ftps":
        w = min(n, max(2, round(n ** 0.5)))
        par = [-1] + list(range(w - 1))            # the spine
        tail = {s: s for s in range(w)}            # the last tensor of each arm
        k = 0
        while len(par) < n:
            s = k % w
            par.append(tail[s])
            tail[s] = len(par) - 1
            k += 1
        return par
    raise ValueError(f"unknown topology {topology!r}; one of {TOPOLOGIES}")


def layout(topology: str, n: int) -> Dict[str, Tuple[float, float]]:
    """
    Positions for :func:`p0_foundations.plot.draw_network`: the MPS and the
    comb's spine run left to right; in the binary trees everything hangs below
    its parent, the leaves evenly spaced.
    """
    par = parents(topology, n)
    if topology == "mps":
        return {f"T{v}": (3.4 * v, 0.0) for v in range(n)}
    if topology in ("ttn", "ht"):
        depth = [0] * n
        for v in range(1, n):
            depth[v] = depth[par[v]] + 1
        kids = _children(par)
        x: Dict[int, float] = {}
        next_x = [0.0]

        def place(v: int) -> None:
            if not kids[v]:
                x[v] = next_x[0]
                next_x[0] += 3.8
                return
            for u in kids[v]:
                place(u)
            x[v] = sum(x[u] for u in kids[v]) / len(kids[v])

        place(0)
        return {f"T{v}": (x[v], -3.0 * depth[v]) for v in range(n)}
    w = min(n, max(2, round(n ** 0.5)))                                       # the spine: T0 .. T(w-1)
    pos = {v: (4.6 * v, 0.0) for v in range(w)}
    for v in range(w, n):
        px, py = pos[par[v]]
        pos[v] = (px, py - 3.4)
    return {f"T{v}": pos[v] for v in range(n)}


def _children(par: Sequence[int]) -> Dict[int, List[int]]:
    kids: Dict[int, List[int]] = {v: [] for v in range(len(par))}
    for v in range(1, len(par)):
        kids[par[v]].append(v)
    return kids


def _physical_legs(topology: str, kids: Dict[int, List[int]]) -> Dict[int, int]:
    """How many physical legs each tensor carries."""
    if topology == "ttn":
        return {v: 2 - len(kids[v]) for v in kids}
    if topology == "ht":
        return {v: (0 if kids[v] else 1) for v in kids}
    return {v: 1 for v in kids}


def open_tree(topology: str, n: int, seed: int, filling: float = 0.5, width: int = 1) -> Instance:
    """
    An open ``topology`` tree on n tensors at fixed particle number N = filling x sites.

    Physical legs have Q = {0, 1}, d = 1.  The bond b_v above T_v carries the
    particle number of the m_v sites below it; its live charges are the window
    round(N m_v / sites) +- width, clipped to [max(0, N - (sites - m_v)), min(m_v, N)].
    Its total dimension is drawn from the skewed distribution (at least one per
    sector) and split at random across the window.  The flux N sits on the root.
    The network is pruned before it is returned.
    """
    rng = random.Random(f"open/{topology}/{n}/{seed}/{filling}/{width}")
    par = parents(topology, n)
    kids = _children(par)
    phys = _physical_legs(topology, kids)
    sites = sum(phys.values())
    N = _particles(sites, filling)
    m: Dict[int, int] = {}
    for v in reversed(range(n)):
        m[v] = phys[v] + sum(m[c] for c in kids[v])
    idx, rows = {}, []
    for v in range(n):
        legs, signs = [], []
        for c in kids[v]:
            legs.append(f"b{c}")
            signs.append(1)
        for j in range(phys[v]):
            name = f"p{v}" if phys[v] == 1 else f"p{v}_{j}"
            idx[name] = dict(PHYS)
            legs.append(name)
            signs.append(1)
        if v > 0:
            mu = round(N * m[v] / sites)
            lo, hi = max(0, N - (sites - m[v])), min(m[v], N)
            Q = [q for q in range(mu - width, mu + width + 1) if lo <= q <= hi]
            dims = _split(rng, max(skewed_dim(rng), len(Q)), len(Q))
            idx[f"b{v}"] = dict(zip(Q, dims))
            legs.append(f"b{v}")
            signs.append(-1)
        rows.append((f"T{v}", legs, signs, N if v == 0 else 0))
    return _pruned(topology, seed, {"filling": filling, "N": N, "width": width, "sites": sites},
                   Network(idx, rows, f"{topology}-{n}-{seed}"))


def closed_tree(topology: str, n: int, seed: int) -> Instance:
    """
    A closed ``topology`` tree on n tensors: no open legs.  Each tensor T_v (v > 0)
    carries a flux f_v in {-1, 0, 1}; the root's flux is fixed by the others.  The
    bond above T_v is declared with the three charges around -s_v, where s_v is
    the total flux of T_v's subtree; each sector's dimension is drawn from the
    skewed distribution.  Only the charge -s_v survives pruning: on a closed tree
    every bond has exactly one live sector.  The network is pruned before it is
    returned.
    """
    rng = random.Random(f"closed/{topology}/{n}/{seed}")
    par = parents(topology, n)
    kids = _children(par)
    flux = {v: rng.choice((-1, 0, 1)) for v in range(1, n)}
    s: Dict[int, int] = {}
    for v in reversed(range(1, n)):
        s[v] = flux[v] + sum(s[c] for c in kids[v])
    flux[0] = -sum(s[c] for c in kids[0])
    idx, rows = {}, []
    for v in range(n):
        legs, signs = [], []
        for c in kids[v]:
            legs.append(f"b{c}")
            signs.append(1)
        if v > 0:
            idx[f"b{v}"] = {q: skewed_dim(rng) for q in (-s[v] - 1, -s[v], -s[v] + 1)}
            legs.append(f"b{v}")
            signs.append(-1)
        rows.append((f"T{v}", legs, signs, flux[v]))
    return _pruned(f"closed-{topology}", seed, {}, Network(idx, rows, f"closed-{topology}-{n}-{seed}"))


# ---------------------------------------------------------------- the suite

def suite(ns: Sequence[int], seeds: Sequence[int]) -> Iterator[Instance]:
    """Every family at every size in ``ns`` (stars: 4-8 leaves) and every seed."""
    yield from fixtures()
    for seed in seeds:
        for n in ns:
            for filling in FILLINGS:
                yield mps(n, filling, seed)
            yield ttn(n, 0.5, seed)
            yield random_tree(n, seed)
        for leaves in range(4, 9):
            yield star(leaves, seed)
