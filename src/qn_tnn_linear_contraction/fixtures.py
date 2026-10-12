"""
The example networks.  None is pruned on construction; every one except
``pruning_example`` is already a pruning fixed point.  ``POSITIONS`` gives a
layout for :func:`p0_foundations.plot.draw_network`.
"""

from __future__ import annotations

from .p0_foundations.network import Network

__all__ = ["asi_minimal", "demo", "crossover", "fig11", "fig11_dense", "chain_dense",
           "pruning_example", "certified_example", "POSITIONS"]


def asi_minimal() -> Network:
    """
    The smallest network on which ASI fails: four tensors, nine charge sectors,
    total dimension 13.

    A star with centre P and leaves U, V, X.  The pair (U, V) can be compared
    after exactly two prefixes, {P} and {P, X}, and prefers opposite orders:

        D(U,V ; u,v)  = {(0,0): +1, (1,0): -1}
        t({P} ; u,v)   = {(0,0): 2, (1,0): 1}   ->  Delta = +1   V before U
        t({P,X} ; u,v) = {(0,0): 1, (1,0): 2}   ->  Delta = -1   U before V

    P's law q_u + q_v + q_w = 1 with q_v = 0 forces q_w = 1 - q_u, so u and w are
    anti-correlated.  The prefix {P} weights D by d(w)(1 - q); absorbing X
    replaces that weight by X's capped size on w, d(c)(1 - q).  Same D, tilted
    the other way.

    Nothing smaller exists.  Three tensors give a comparable pair only one
    prefix.  On a four-tensor star, D needs two live entries (|Q(u)|*|Q(v)| >= 2)
    and the two prefixes differ only through w, so |Q(w)| >= 2, else the two
    weight tables are proportional; a leaf whose bond carries two live charges
    needs an open leg carrying two, which gives 2+2 sectors on the w side and
    2+2+1 on the u/v side.  An exhaustive scan over every shape with at most
    nine sectors and every dimension table in 1..5 finds no flip below nine
    sectors, and at nine a minimum total dimension of 13.
    """
    idx = {'u': {0: 1, 1: 2},          # P - U bond
           'v': {0: 1},                # P - V bond
           'w': {0: 1, 1: 2},          # P - X bond
           'a': {0: 2, 1: 1},          # U's open leg
           'c': {0: 2, 1: 1}}          # X's open leg
    rows = [('P', ['u', 'v', 'w'], [1, 1, 1], 1),        # law:  u + v + w = 1
            ('U', ['u', 'a'], [-1, 1], 0),               # law:  a = u
            ('V', ['v'], [-1], 0),                       # law:  v = 0
            ('X', ['w', 'c'], [-1, 1], 0)]               # law:  c = w
    return Network(idx, rows, "asi-minimal")


def demo() -> Network:
    """
    Seven tensors.  The two leaves under N1, N3 and N6, prefer opposite orders
    depending on what was contracted before them.
    """
    idx = {
        'x_N0': {-1: 1, 0: 1, 1: 1}, 'x_N1': {-1: 1, 0: 1, 1: 1}, 'x_N2': {0: 1, 1: 1},
        'x_N3': {0: 1, 1: 1}, 'x_N4': {-1: 1, 0: 1, 1: 1}, 'x_N5': {-1: 1, 0: 1, 1: 1},
        'x_N6': {-1: 1, 0: 1, 1: 1},
        'e_N1': {-1: 4, 0: 2, 1: 2}, 'e_N2': {0: 2, 1: 4}, 'e_N3': {0: 1, 1: 4},
        'e_N4': {0: 2}, 'e_N5': {-1: 2, 0: 2, 1: 2}, 'e_N6': {-1: 3, 0: 2, 1: 1},
    }
    rows = [
        ('N0', ['e_N1', 'e_N2', 'x_N0'], [1, 1, 1], 0),
        ('N1', ['e_N1', 'e_N3', 'e_N6', 'x_N1'], [-1, 1, 1, 1], 0),
        ('N2', ['e_N2', 'e_N4', 'x_N2'], [-1, 1, 1], 0),
        ('N3', ['e_N3', 'x_N3'], [-1, 1], 0),
        ('N4', ['e_N4', 'e_N5', 'x_N4'], [-1, 1, 1], 0),
        ('N5', ['e_N5', 'x_N5'], [-1, 1], 0),
        ('N6', ['e_N6', 'x_N6'], [-1, 1], 0),
    ]
    return Network(idx, rows, "demo")


def crossover() -> Network:
    """
    A -e1- B -e2- C.  e1 = {-1:3, 0:1} is thin but lopsided; e2 = {-1:3, 0:3, 1:3}
    is fat but uniform.  The dense-optimal order costs 42 under the qn-cost; the
    qn-optimal order costs 36.
    """
    idx = {'x0': {0: 1, 1: 1}, 'x1': {-1: 1, 0: 1, 1: 1}, 'x2': {-1: 1, 0: 1, 1: 1},
           'e1': {-1: 3, 0: 1}, 'e2': {-1: 3, 0: 3, 1: 3}}
    rows = [('A', ['e1', 'x0'], [1, 1], 0),
            ('B', ['e1', 'e2', 'x1'], [-1, 1, 1], 0),
            ('C', ['e2', 'x2'], [-1, 1], 0)]
    return Network(idx, rows, "crossover")


def fig11() -> Network:
    """Stoian et al.'s Figure 11 shape (T1 -> T2 -> T3 -> T5, T1 -> T4) with U(1) charges."""
    idx = {'p': {0: 2, 1: 3}, 'q': {0: 1, 1: 1}, 'r': {0: 1, 1: 2}, 's': {0: 2, 1: 1},
           'x': {-1: 1, 0: 2, 1: 3}, 'z': {-1: 1, 0: 1, 1: 1},
           'w': {0: 1, 1: 1}, 'y': {0: 1, 1: 1}}
    rows = [('T1', ['p', 'q', 'z'], [1, 1, 1], 1),
            ('T2', ['p', 'r', 'x'], [-1, 1, 1], 0),
            ('T3', ['r', 's'], [-1, 1], 0),
            ('T4', ['q', 'w'], [-1, 1], 0),
            ('T5', ['s', 'y'], [-1, 1], 0)]
    return Network(idx, rows, "fig11")


def fig11_dense(p: int = 3, q: int = 4, r: int = 5, s: int = 2) -> Network:
    """Figure 11 as in the paper: one sector per leg."""
    idx = {'p': {0: p}, 'q': {0: q}, 'r': {0: r}, 's': {0: s}}
    rows = [('T1', ['p', 'q'], [1, 1], 0), ('T2', ['p', 'r'], [-1, 1], 0),
            ('T3', ['r', 's'], [-1, 1], 0), ('T4', ['q'], [-1], 0), ('T5', ['s'], [-1], 0)]
    return Network(idx, rows, "fig11-dense")


def chain_dense(alpha: int = 5, a: int = 3, b: int = 4) -> Network:
    """A -a- S1 -b- S2, one sector per leg; A's open leg x has dimension alpha."""
    idx = {'a': {0: a}, 'b': {0: b}, 'x': {0: alpha}}
    rows = [('A', ['a', 'x'], [1, 1], 0), ('S1', ['a', 'b'], [-1, 1], 0), ('S2', ['b'], [-1], 0)]
    return Network(idx, rows, "chain")


def pruning_example() -> Network:
    """
    A star, UNPRUNED.  Several declared charges (+-2 on the bonds and a few on
    open legs) are admissible at each tensor alone but occur in no valid
    configuration of the whole network.  Planning on it unpruned picks an order
    whose true qn-cost is 35,361; after pruning the optimum is 31,315.
    """
    idx = {'x_N0': {-1: 1, 0: 1, 1: 1}, 'x_N1': {-1: 1, 0: 1, 1: 1}, 'x_N2': {-1: 1, 0: 1, 1: 1},
           'x_N3': {-1: 1, 0: 1, 1: 1}, 'x_N4': {-1: 1, 0: 1, 1: 1}, 'x_N5': {-1: 1, 0: 1, 1: 1},
           'x_N6': {-1: 1, 0: 1, 1: 1},
           'e_N1': {0: 1, 1: 4, 2: 3}, 'e_N2': {-2: 2, -1: 3, 0: 4, 1: 4, 2: 3},
           'e_N3': {-2: 2, -1: 2, 0: 3, 1: 4, 2: 1}, 'e_N4': {-2: 3, 0: 4, 1: 1, 2: 4},
           'e_N5': {-1: 3, 0: 3, 1: 3, 2: 4}, 'e_N6': {-1: 4, 0: 1, 2: 2}}
    rows = [('N0', ['e_N1', 'e_N6', 'x_N0'], [1, 1, 1], 0),
            ('N1', ['e_N1', 'e_N2', 'e_N3', 'e_N4', 'e_N5', 'x_N1'], [-1, 1, 1, 1, 1, 1], 0),
            ('N2', ['e_N2', 'x_N2'], [-1, 1], 0), ('N3', ['e_N3', 'x_N3'], [-1, 1], 0),
            ('N4', ['e_N4', 'x_N4'], [-1, 1], 0), ('N5', ['e_N5', 'x_N5'], [-1, 1], 0),
            ('N6', ['e_N6', 'x_N6'], [-1, 1], 0)]
    return Network(idx, rows, "pruning-example")


def certified_example() -> Network:
    """
    Four tensors, three sibling leaves under N1.  (N0, N2) and (N2, N3) have
    mixed-sign interchange matrices yet no reachable prefix can tip them: the box
    certificate decides them while the weaker interval certificate stays open.
    """
    idx = {'x_N0': {-1: 1, 0: 1}, 'x_N1': {-1: 1, 0: 1, 1: 1}, 'x_N2': {-1: 1, 0: 1, 1: 1},
           'x_N3': {0: 1, 1: 1}, 'e_N1': {0: 2, 1: 3}, 'e_N2': {-1: 4, 0: 2, 1: 1},
           'e_N3': {0: 3, 1: 2}}
    rows = [('N0', ['e_N1', 'x_N0'], [1, 1], 0),
            ('N1', ['e_N1', 'e_N2', 'e_N3', 'x_N1'], [-1, 1, 1, 1], 0),
            ('N2', ['e_N2', 'x_N2'], [-1, 1], 0), ('N3', ['e_N3', 'x_N3'], [-1, 1], 0)]
    return Network(idx, rows, "certified-example")


POSITIONS = {
    "asi-minimal": {'P': (0.0, 0.0), 'U': (-3.6, -3.0), 'V': (0.0, -3.0), 'X': (3.6, -3.0)},
    "demo": {'N0': (0, 0), 'N1': (-3.2, -2.8), 'N2': (3.2, -2.8), 'N3': (-5.4, -5.8),
             'N6': (-1.0, -5.8), 'N4': (3.2, -5.8), 'N5': (3.2, -8.8)},
    "crossover": {'A': (0, 0), 'B': (4.2, 0), 'C': (8.4, 0)},
    "fig11": {'T1': (0, 0), 'T2': (-3.0, -2.8), 'T4': (3.0, -2.8), 'T3': (-3.0, -5.8),
              'T5': (-3.0, -8.8)},
    "fig11-dense": {'T1': (0, 0), 'T2': (-3.0, -2.8), 'T4': (3.0, -2.8), 'T3': (-3.0, -5.8),
                    'T5': (-3.0, -8.8)},
    "chain": {'A': (0, 0), 'S1': (4.2, 0), 'S2': (8.4, 0)},
    "pruning-example": {'N1': (0, 0), 'N0': (0, 3.6), 'N6': (0, 7.2), 'N2': (-4.2, -1.4),
                        'N3': (-2.0, -4.2), 'N4': (2.0, -4.2), 'N5': (4.2, -1.4)},
    "certified-example": {'N1': (0, 0), 'N0': (0, 3.4), 'N2': (-3.6, -2.0), 'N3': (3.6, -2.0)},
}
