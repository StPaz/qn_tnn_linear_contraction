"""
One checkpoint per concept, grouped by sub-folder.

    python -m qn_tnn_linear_contraction.tests
    pytest src/qn_tnn_linear_contraction/tests.py

The figure test needs matplotlib and the converter tests need opt_einsum /
cotengra; each is skipped without its library.  Nothing else needs anything
beyond the standard library.
"""

from __future__ import annotations

import itertools
from fractions import Fraction

from . import fixtures as fx
from .p0_foundations.dense_cost import dense_cost, dense_linear_cost, dense_size
from .p0_foundations.network import Network, NetworkError
from .p0_foundations.order import admissible_orders, best_tree, is_admissible, linear_cost, tree_cost
from .p1_symmetry.blocks import admissible, fill
from .p1_symmetry.capped_size import capped_size, doubly_capped_size, qn_size, t
from .p1_symmetry.pruning import prune
from .p1_symmetry.qn_cost import qn_cost, qn_linear_cost, qn_run_cost
from .p2_baseline.linear_dp import exact_linear_dp
from .p3_dense_ikkbz.ikkbz import cap, full_size, tensor_ikkbz, unit_price
from .p4_qn_theory.unit_price import W, W_by_recursion, multiplier_by_dummy, terms
from .p4_qn_theory.identity import delta_direct, delta_identity, interchange_matrix, one_signed
from .p4_qn_theory.certify import Bounds, certify_pair, sibling_pairs
from .p5_heuristics.fixed_parent_TensorIKKBZ import Seq, fixed_parent_ikkbz, fixed_parent_ikkbz_rooted, rank_lt
from .p5_heuristics.lindp import lindp
from .p5_heuristics.top_down_greedy import top_down_greedy, top_down_greedy_rooted
from .benchmarks.instances import random_tree, star

FIXED_POINTS = (fx.asi_minimal, fx.demo, fx.crossover, fx.fig11, fx.fig11_dense,
                fx.chain_dense, fx.certified_example)


def _contexts(net, must, exclude):
    rest = [v for v in range(net.n) if v not in exclude]
    for k in range(1, len(rest) + 1):
        for A in itertools.combinations(rest, k):
            if must in A and net.connected(A):
                yield A


def _block_pair_cost(net, order):
    """
    The qn-cost of a linear order from the definition alone: a tensor is its set of
    admissible assignments with block sizes, a contraction pairs the blocks that
    agree on the cut, and the unit is one block-pair multiply-accumulate.  Shares
    nothing with :mod:`p1_symmetry.capped_size`.
    """
    def blocks_of(v):
        return {frozenset((net.leg_id[l], q) for l, q in c.items()): size
                for c, size in admissible(net, v)}

    def contract(BA, BB):
        lA = {l for l, _ in next(iter(BA))}
        lB = {l for l, _ in next(iter(BB))}
        cut = lA & lB
        out, macs = {}, 0
        for a, da in BA.items():
            am = dict(a)
            for b, db in BB.items():
                bm = dict(b)
                if any(am[l] != bm[l] for l in cut):
                    continue
                k = 1
                for l in cut:
                    k *= net.profile[l][am[l]]
                macs += da * (db // k)
                key = frozenset((l, q) for l, q in {**am, **bm}.items() if l not in cut)
                d = 1
                for l, q in key:
                    d *= net.profile[l][q]
                out[key] = d
        return out, macs

    acc, total = blocks_of(order[0]), 0
    for v in order[1:]:
        acc, m = contract(acc, blocks_of(v))
        total += m
    return total


# ================================================================ p0_foundations

def test_order_matters():
    net = fx.demo()
    costs = [dense_linear_cost(net, o) for o in admissible_orders(net)]
    assert max(costs) > 2 * min(costs)


def test_dense_cost_is_eq4():
    net = fx.demo()
    a, b = net.index_of['N0'], net.index_of['N1']
    shared = net.dim(net.leg_id['e_N1'])
    assert dense_cost(net, (a,), (b,)) == full_size(net, a) * full_size(net, b) // shared
    assert dense_size(net, (a,)) == full_size(net, a)


def test_dense_cost_is_the_qn_cost_of_the_dense_twin():
    for make in FIXED_POINTS:
        net = make()
        twin = net.dense_twin()
        for o in itertools.islice(admissible_orders(net), 30):
            assert dense_linear_cost(net, o) == qn_linear_cost(twin, o)


def test_every_contraction_shares_a_bond():
    net = fx.demo()
    N3, N5 = net.index_of['N3'], net.index_of['N5']
    for cost in (qn_cost, dense_cost):
        try:
            cost(net, (N3,), (N5,))
            raise AssertionError("a contraction without a shared bond was priced")
        except NetworkError:
            pass


def test_bushy_space_contains_the_linear_space():
    for net in (fx.demo(), fx.crossover(), fx.fig11(), fx.certified_example(), fx.asi_minimal()):
        for cost in (qn_cost, dense_cost):
            assert best_tree(net, cost)[0] <= exact_linear_dp(net, pair_cost=cost)[0]


def test_network_validation():
    try:
        Network({'a': {0: 1}}, [('A', ['a'], [1], 0), ('B', ['a'], [1], 0)])
        raise AssertionError("a same-sign bond was accepted")
    except NetworkError:
        pass
    try:
        Network({'a': {0: 1}, 'b': {0: 1}, 'c': {0: 1}},
                [('A', ['a', 'c'], [1, -1], 0), ('B', ['a', 'b'], [-1, 1], 0),
                 ('C', ['b', 'c'], [-1, 1], 0)])
        raise AssertionError("a cycle was accepted")
    except NetworkError:
        pass


def test_no_automatic_pruning():
    net = fx.pruning_example()
    assert net.profile[net.leg_id['e_N2']] == {-2: 2, -1: 3, 0: 4, 1: 4, 2: 3}


def test_figures_label_everything():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    from matplotlib.text import Annotation
    from .p0_foundations.plot import draw_network
    for make in FIXED_POINTS + (fx.pruning_example,):
        net = make()
        ax = draw_network(net, fx.POSITIONS[net.name])
        texts = [x.get_text() for x in ax.texts]
        for v in range(net.n):
            assert net.names[v] in texts and f"f={net.flux[v]}" in texts
        for leg, name in enumerate(net.leg_names):
            prof = "{" + ", ".join(f"{q}:{d}" for q, d in sorted(net.profile[leg].items())) + "}"
            assert f"{name}\n{prof}" in texts, (net.name, name)
        arrows = [x for x in ax.texts if isinstance(x, Annotation) and x.arrow_patch is not None]
        assert len(arrows) == len(net.leg_names)            # one direction arrow per leg
        plt.close(ax.figure)


# ================================================================ p1_symmetry

def test_admissible_assignments_and_sizes():
    net = fx.demo()
    N1 = net.index_of['N1']
    adm = admissible(net, N1)
    assert len(adm) == 13 and sum(size for _, size in adm) == qn_size(net, (N1,)) == 174
    assert dense_size(net, (N1,)) == 720 and fill(net, N1) == 174 / 720
    assert sum(qn_size(net, (v,)) for v in range(net.n)) == 255
    assert sum(dense_size(net, (v,)) for v in range(net.n)) == 970
    twin = net.dense_twin()
    assert all(len(admissible(twin, v)) == 1 and qn_size(twin, (v,)) == dense_size(twin, (v,))
               for v in range(twin.n))


def test_capped_size_per_charge():
    net = fx.demo()
    N1, e1 = net.index_of['N1'], net.leg_id['e_N1']
    tN1 = capped_size(net, (N1,), e1)                                  # t(N1 ; e_N1)
    assert tN1 == {-1: 17, 0: 26, 1: 27}
    assert sum(net.profile[e1][q] * tN1[q] for q in tN1) == qn_size(net, (N1,))   # uncapping
    e3 = net.leg_id['e_N3']
    assert capped_size(net, (N1,), e3) == {0: 38, 1: 34}                # a different leg, a different table
    assert t(net, (N1,), (e1,)) == {(q,): w for q, w in tN1.items()}


def test_doubly_capped_size_does_not_factor():
    net = fx.demo()
    N1, eU, eV = net.index_of['N1'], net.leg_id['e_N3'], net.leg_id['e_N6']
    tA = doubly_capped_size(net, (N1,), eU, eV)                        # t(N1 ; e_N3, e_N6)
    assert tA == {(0, -1): 6, (0, 0): 8, (0, 1): 4, (1, -1): 8, (1, 0): 4, (1, 1): 2}
    mU = sum(w for (a, _), w in tA.items() if a == 0)
    mV = sum(w for (_, b), w in tA.items() if b == -1)
    assert Fraction(mU * mV, sum(tA.values())) != tA[(0, -1)]          # 7.875 vs 6
    # uncapping e_N6 recovers t(N1 ; e_N3)
    d6 = net.profile[eV]
    assert {q: sum(w * d6[b] for (a, b), w in tA.items() if a == q) for q in (0, 1)} \
        == capped_size(net, (N1,), eU)


def test_composition_is_a_sum():
    """t(A+U ; f)(q') = sum_q t(A ; e,f)(q,q') * t(U ; e)(q): the counterpart of Eq. (6)."""
    net = fx.demo()
    N1, N3 = net.index_of['N1'], net.index_of['N3']
    e, f = net.leg_id['e_N3'], net.leg_id['e_N6']
    tA, tU = doubly_capped_size(net, (N1,), e, f), capped_size(net, (N3,), e)
    composed = {}
    for (q, qq), w in tA.items():
        composed[qq] = composed.get(qq, 0) + w * tU.get(q, 0)
    assert composed == capped_size(net, (N1, N3), f) == {-1: 14, 0: 12, 1: 6}


def test_qn_cost_of_one_contraction():
    net = fx.demo()
    N1, N3, e3 = net.index_of['N1'], net.index_of['N3'], net.leg_id['e_N3']
    tA, tB, d = capped_size(net, (N1,), e3), capped_size(net, (N3,), e3), net.profile[e3]
    assert {q: tA[q] * d[q] * tB[q] for q in tA} == {0: 38, 1: 136}
    assert qn_cost(net, (N1,), (N3,)) == 174


def test_t_depends_only_on_the_set():
    net = fx.demo()
    for k in range(2, net.n):
        for S in itertools.combinations(range(net.n), k):
            if net.connected(S):
                for leg in net.open_legs(S):
                    assert t(net, S, (leg,)) == t(net, tuple(reversed(S)), (leg,))
    S = [net.index_of[x] for x in ('N0', 'N1', 'N2', 'N3')]
    build = {qn_run_cost(net, (), p) for p in itertools.permutations(S)
             if all(net.connected(p[:k + 1]) for k in range(len(p)))}
    assert len(build) > 1                         # same tensor, different build costs


def test_qn_cost_equals_block_pair_count():
    for make in (fx.asi_minimal, fx.crossover, fx.fig11, fx.certified_example):
        net = make()
        for o in admissible_orders(net):
            assert qn_linear_cost(net, o) == _block_pair_cost(net, o)


def test_pruning():
    for make in FIXED_POINTS:
        assert prune(make())[1] == {}
    n = 10
    idx = {f'e{j}': {0: 1, 1: 1} for j in range(n - 1)}
    idx['end'] = {0: 1}
    rows = [('T0', ['e0', 'end'], [1, -1], 0)]
    rows += [(f'T{j}', [f'e{j-1}', f'e{j}'], [-1, 1], 0) for j in range(1, n - 1)]
    rows += [(f'T{n-1}', [f'e{n-2}'], [-1], 0)]
    chain, removed = prune(Network(idx, rows))
    assert all(chain.profile[chain.leg_id[f'e{j}']] == {0: 1} for j in range(n - 1))
    assert prune(chain)[1] == {}                  # a fixed point


def test_pruning_changes_the_optimum():
    raw = fx.pruning_example()
    true, removed = prune(raw)
    assert removed
    _, planned_unpruned = exact_linear_dp(raw)
    best, _ = exact_linear_dp(true)
    assert qn_linear_cost(true, planned_unpruned) == 35361 and best == 31315


# ================================================================ p2_baseline

def test_exact_linear_dp_equals_brute_force():
    for net in (fx.demo(), fx.crossover(), fx.fig11(), fx.certified_example(), fx.asi_minimal()):
        for cost in (qn_cost, dense_cost):
            best, order = exact_linear_dp(net, pair_cost=cost)
            assert best == min(linear_cost(net, o, cost) for o in admissible_orders(net))
            assert linear_cost(net, order, cost) == best


def test_the_optimum_moves():
    cx = fx.crossover()
    best, order = exact_linear_dp(cx)
    _, dense_order = exact_linear_dp(cx, pair_cost=dense_cost)
    assert best == 36 and [cx.names[v] for v in order] == ['C', 'B', 'A']
    assert qn_linear_cost(cx, dense_order) == 42      # what a charge-blind planner pays


# ================================================================ p3_dense_ikkbz

def test_unit_price_chain():
    for alpha in range(1, 8):
        net = fx.chain_dense(alpha=alpha, a=3, b=4)
        C, _ = unit_price(net, [1, 2], entry_leg=net.leg_id['a'])
        assert C == 3 * 4 + (Fraction(3 * 4, 3) / 4) * 4 == 16
        assert dense_linear_cost(net, [0, 1, 2]) == alpha * C


def test_eq5_base_case_is_the_full_size():
    p, r, s = 3, 5, 2
    net = fx.fig11_dense(p=p, r=r, s=s)
    T2, T3 = net.index_of['T2'], net.index_of['T3']
    C, _ = unit_price(net, [T2, T3], entry_leg=net.leg_id['p'])
    assert C == p * r + r * s                     # 25, as in the paper's Figure 11
    assert W(net, [T2, T3], net.leg_id['p'])[0] == C


def test_eq5_from_the_root_is_the_total_cost():
    net = fx.demo()
    for o in itertools.islice(admissible_orders(net), 60):
        assert unit_price(net, o)[0] == dense_linear_cost(net, o)


def test_eq6_capped_sizes_compose():
    net = fx.chain_dense(alpha=5, a=3, b=4)
    S1, S2, a, b = 1, 2, net.leg_id['a'], net.leg_id['b']
    _, cap12 = unit_price(net, [S1, S2], entry_leg=a)
    assert cap12 == cap(net, S1, a) * cap(net, S2, b) / net.dim(b) \
        == Fraction(dense_size(net, [S1, S2]), net.dim(a)) == 1


def test_asi_dense_prefix_cancels():
    d = fx.demo().dense_twin()
    U, V, P = d.index_of['N3'], d.index_of['N6'], d.index_of['N1']
    eU, eV = d.leg_id['e_N3'], d.leg_id['e_N6']
    ratios = {Fraction(delta_direct(d, A, [U], [V]), sum(doubly_capped_size(d, A, eU, eV).values()))
              for A in _contexts(d, P, (U, V))}
    assert len(ratios) == 1                       # the prefix only scales the difference
    CU, CV = full_size(d, U), full_size(d, V)
    capU, capV = Fraction(CU, d.dim(eU)), Fraction(CV, d.dim(eV))
    assert ratios.pop() == CU * (d.dim(eV) - capV) - CV * (d.dim(eU) - capU)


def test_tensor_ikkbz_is_optimal_under_the_dense_cost():
    for make in FIXED_POINTS + (fx.pruning_example,):
        net = make()
        assert tensor_ikkbz(net)[0] == exact_linear_dp(net, pair_cost=dense_cost)[0]


# ================================================================ p4_qn_theory

def test_W_single_tensor_is_d_times_t():
    for net in (fx.demo(), fx.crossover(), fx.fig11(), fx.asi_minimal()):
        for e in range(len(net.leg_names)):
            if net.is_bond(e):
                for v in net.ends[e]:
                    assert all(Wq == d * tq for d, tq, Wq in terms(net, [v], e).values())


def test_W_figure11_and_the_recursion():
    net = fx.fig11()
    T2, T3, p, r = net.index_of['T2'], net.index_of['T3'], net.leg_id['p'], net.leg_id['r']
    assert W(net, [T2], p) == {0: 8, 1: 21}
    assert W(net, [T3], r) == {0: 2, 1: 2}
    tT2 = doubly_capped_size(net, (T2,), p, r)                              # t(T2 ; p, r) = d(x)(q - r)
    assert tT2 == {(0, 0): 2, (0, 1): 1, (1, 0): 3, (1, 1): 2}
    assert W(net, [T2, T3], p) == W_by_recursion(net, [T2], [T3], p, r) == {0: 14, 1: 31}


def test_multiplier_is_the_head_doubly_capped():
    for net in (fx.fig11(), fx.demo(), fx.certified_example()):
        for e in range(len(net.leg_names)):
            if not net.is_bond(e):
                continue
            for head in net.ends[e]:
                for f in net.legs[head]:
                    if f != e and net.is_bond(f):
                        assert multiplier_by_dummy(net, [head], e, f) == doubly_capped_size(net, (head,), e, f)


def test_W_subsequence_is_not_d_times_t():
    net = fx.demo()
    N1, N3, e1 = net.index_of['N1'], net.index_of['N3'], net.leg_id['e_N1']
    assert terms(net, [N1, N3], e1)[-1] == (4, 8, 85)    # 68 handed to N3 + 17 inside N1, not 4*8


def test_interchange_identity():
    # pruning_example is unpruned: charges with t(U ; e_U)(q) = 0 still weigh in through d(e_U)(q)
    for net in (fx.demo(), fx.certified_example(), fx.crossover(), fx.asi_minimal(), fx.pruning_example()):
        for U, V, P, eU, eV in sibling_pairs(net):
            for A in _contexts(net, P, (U, V)):
                assert delta_identity(net, A, [U], eU, [V], eV) == delta_direct(net, A, [U], [V])
    net = fx.demo()                               # a compound candidate
    N0, N1, N2, N3 = (net.index_of[x] for x in ('N0', 'N1', 'N2', 'N3'))
    e1, e2 = net.leg_id['e_N1'], net.leg_id['e_N2']
    assert delta_identity(net, (N0,), [N1, N3], e1, [N2], e2) \
        == delta_direct(net, (N0,), [N1, N3], [N2]) == 510


def test_one_sector_D_is_stoians_comparison():
    d = fx.demo().dense_twin()
    U, V = d.index_of['N3'], d.index_of['N6']
    eU, eV = d.leg_id['e_N3'], d.leg_id['e_N6']
    (D,) = interchange_matrix(terms(d, [U], eU), terms(d, [V], eV)).values()
    CU, CV = full_size(d, U), full_size(d, V)
    capU, capV = Fraction(CU, d.dim(eU)), Fraction(CV, d.dim(eV))
    assert D == CU * (d.dim(eV) - capV) - CV * (d.dim(eU) - capU)


def test_asi_minimal_flips():
    net = fx.asi_minimal()
    P, U, V, X = (net.index_of[x] for x in 'PUVX')
    eU, eV = net.leg_id['u'], net.leg_id['v']
    D = interchange_matrix(terms(net, [U], eU), terms(net, [V], eV))
    assert D == {(0, 0): 1, (1, 0): -1} and one_signed(D) is None
    assert doubly_capped_size(net, (P,), eU, eV) == {(0, 0): 2, (1, 0): 1}
    assert doubly_capped_size(net, (P, X), eU, eV) == {(0, 0): 1, (1, 0): 2}
    assert delta_direct(net, (P,), [U], [V]) == delta_identity(net, (P,), [U], eU, [V], eV) == +1
    assert delta_direct(net, (P, X), [U], [V]) == delta_identity(net, (P, X), [U], eU, [V], eV) == -1
    assert (qn_run_cost(net, (P,), [U, V]), qn_run_cost(net, (P,), [V, U])) == (11, 10)
    assert (qn_run_cost(net, (P, X), [U, V]), qn_run_cost(net, (P, X), [V, U])) == (10, 11)
    twin = net.dense_twin()                       # the dense twin is indifferent in both prefixes
    assert [delta_direct(twin, A, [U], [V]) for A in ((P,), (P, X))] == [0, 0]


def test_asi_minimal_size():
    net = fx.asi_minimal()
    assert net.n == 4 and prune(net)[1] == {}
    assert sum(len(p) for p in net.profile) == 9                  # live charge sectors
    assert sum(sum(p.values()) for p in net.profile) == 13        # total dimension
    P, U, V, X = (net.index_of[x] for x in 'PUVX')
    contexts = list(_contexts(net, P, (U, V)))
    assert sorted(contexts) == [(P,), (P, X)]                     # exactly two prefixes
    U_first = min(qn_linear_cost(net, o) for o in admissible_orders(net) if o.index(U) < o.index(V))
    V_first = min(qn_linear_cost(net, o) for o in admissible_orders(net) if o.index(V) < o.index(U))
    assert U_first == V_first == exact_linear_dp(net)[0] == 16    # the pair appears once per order


def test_asi_fails_the_N3_N6_flip():
    net = fx.demo()
    U, V, N0, N1 = (net.index_of[x] for x in ('N3', 'N6', 'N0', 'N1'))
    eU, eV = net.leg_id['e_N3'], net.leg_id['e_N6']
    assert one_signed(interchange_matrix(terms(net, [U], eU), terms(net, [V], eV))) is None
    assert delta_direct(net, (N1,), [U], [V]) == -2           # N3 first
    assert delta_direct(net, (N0, N1), [U], [V]) == +2        # N6 first
    assert (qn_run_cost(net, (N1,), [U, V]), qn_run_cost(net, (N1,), [V, U])) == (246, 248)
    assert (qn_run_cost(net, (N0, N1), [U, V]), qn_run_cost(net, (N0, N1), [V, U])) == (444, 442)


def test_decided_pair_never_flips():
    net = fx.demo()                               # N0 and N6 both hang off N1
    N0, N6, N1 = net.index_of['N0'], net.index_of['N6'], net.index_of['N1']
    e1, e6 = net.leg_id['e_N1'], net.leg_id['e_N6']
    sign = one_signed(interchange_matrix(terms(net, [N0], e1), terms(net, [N6], e6)))
    assert sign == 1                              # unanimous: N6 before N0, always
    far = tuple(net.index_of[x] for x in ('N2', 'N4', 'N5'))
    for A in _contexts(net, N1, (N0, N6) + far):
        dlt = delta_direct(net, A, [N0], [N6])
        assert dlt == 0 or (dlt > 0) == (sign > 0)


def test_certification():
    for net in (fx.demo(), fx.certified_example(), fx.crossover(), fx.asi_minimal()):
        b = Bounds(net)
        for U, V, P, eU, eV in sibling_pairs(net):
            for method in ("box", "interval"):
                status, sign = certify_pair(net, b, U, V, P, eU, eV, method=method)
                signs = {(x > 0) - (x < 0) for x in
                         (delta_direct(net, A, [U], [V]) for A in _contexts(net, P, (U, V))) if x}
                if status != "open":              # sound: a verdict is never contradicted
                    assert len(signs) <= 1 and (not signs or signs == {sign})
    net = fx.demo()
    U, V, P = net.index_of['N3'], net.index_of['N6'], net.index_of['N1']
    assert certify_pair(net, Bounds(net), U, V, P, net.leg_id['e_N3'], net.leg_id['e_N6'])[0] == "open"
    mn = fx.asi_minimal()
    P, U, V = (mn.index_of[x] for x in 'PUV')
    assert certify_pair(mn, Bounds(mn), U, V, P, mn.leg_id['u'], mn.leg_id['v']) == ("open", None)
    ce = fx.certified_example()
    U, V, P, eU, eV = next(p for p in sibling_pairs(ce)
                           if {ce.names[p[0]], ce.names[p[1]]} == {'N0', 'N2'})
    assert certify_pair(ce, Bounds(ce), U, V, P, eU, eV) == ("certified", -1)
    assert certify_pair(ce, Bounds(ce), U, V, P, eU, eV, method="interval")[0] == "open"
    cx = fx.crossover()
    (U, V, P, eU, eV), = sibling_pairs(cx)
    assert certify_pair(cx, Bounds(cx), U, V, P, eU, eV)[0] == "decided"


# ================================================================ p5_heuristics

def test_fixed_parent_crossover():
    cx = fx.crossover()
    A, B, C = (cx.index_of[x] for x in 'ABC')
    a, c = Seq(cx, [A], B), Seq(cx, [C], B)
    assert (a.cost, a.shrink, c.cost, c.shrink) == (27, 12, 27, 18)
    assert rank_lt(c, a)
    assert fixed_parent_ikkbz_rooted(cx, B) == [B, C, A]
    assert qn_linear_cost(cx, fixed_parent_ikkbz_rooted(cx, A)) == 42
    assert fixed_parent_ikkbz(cx) == (36, [B, C, A])


def test_fixed_parent_hits_the_fixture_optima():
    for f in (fx.asi_minimal, fx.demo, fx.crossover, fx.fig11, fx.certified_example,
              fx.pruning_example):
        net = prune(f())[0]
        assert fixed_parent_ikkbz(net)[0] == exact_linear_dp(net)[0], net.name


FIXTURE_OPTIMA = {"asi-minimal": 16, "demo": 892, "crossover": 36, "fig11": 91,
                  "certified-example": 214, "pruning-example": 31315}


def _heuristic_fixtures():
    return [prune(f())[0] for f in (fx.asi_minimal, fx.demo, fx.crossover, fx.fig11,
                                     fx.certified_example, fx.pruning_example)]


def _random_trees():
    """30 seeded random pruned trees, n = 5..8."""
    return [random_tree(5 + seed % 4, seed).net for seed in range(30)]


def test_fixed_parent_fixture_values():
    for net in _heuristic_fixtures():
        assert fixed_parent_ikkbz(net)[0] == FIXTURE_OPTIMA[net.name], net.name
        assert exact_linear_dp(net)[0] == FIXTURE_OPTIMA[net.name], net.name


def test_fixed_parent_random_trees():
    for net in _random_trees():
        opt = exact_linear_dp(net)[0]
        plain, order = fixed_parent_ikkbz(net)
        repaired, order_r = fixed_parent_ikkbz(net, repair_order=True)
        assert plain == qn_linear_cost(net, order) and repaired == qn_linear_cost(net, order_r)
        assert opt <= repaired <= plain, (net.name, opt, repaired, plain)


def test_fixed_parent_one_sector_is_stoians_sigma():
    # one sector per leg: the parent's table t(p ; e) is one number and cancels,
    # so sigma_hat is Stoian's sigma and the order is dense-optimal
    for f in (fx.asi_minimal, fx.demo, fx.crossover, fx.fig11, fx.fig11_dense, fx.chain_dense,
              fx.certified_example, fx.pruning_example):
        net = f()
        twin = net.dense_twin()
        _, order = fixed_parent_ikkbz(twin)
        assert dense_linear_cost(net, order) == tensor_ikkbz(net)[0], net.name


def test_top_down_greedy_crossover():
    cx = fx.crossover()
    A, B, C = (cx.index_of[x] for x in 'ABC')
    # from B both leaves cost 27: the tie goes to the smaller id, A, and the order costs 42
    assert qn_cost(cx, {B}, (A,)) == qn_cost(cx, {B}, (C,)) == 27
    assert top_down_greedy_rooted(cx, B) == (42, [B, A, C])
    assert top_down_greedy_rooted(cx, C) == (36, [C, B, A])
    assert top_down_greedy(cx) == (36, [C, B, A])


GREEDY_VALUES = {"asi-minimal": 16, "demo": 892, "crossover": 36, "fig11": 91,
                 "certified-example": 214, "pruning-example": 31482}


def test_top_down_greedy_fixture_values():
    # optimal on five fixtures; on the pruned star it clears the cheap leaves first
    for net in _heuristic_fixtures():
        c, order = top_down_greedy(net)
        assert is_admissible(net, order)
        assert c == qn_linear_cost(net, order) == GREEDY_VALUES[net.name], net.name
        assert c >= FIXTURE_OPTIMA[net.name]
    assert GREEDY_VALUES["pruning-example"] > FIXTURE_OPTIMA["pruning-example"]


def test_top_down_greedy_random_trees():
    for net in _random_trees():
        c, order = top_down_greedy(net)
        assert is_admissible(net, order) and c == qn_linear_cost(net, order)
        assert exact_linear_dp(net)[0] <= c, net.name
        for root in range(net.n):
            cr, o = top_down_greedy_rooted(net, root)
            assert o[0] == root and cr == qn_linear_cost(net, o) >= c


def test_top_down_greedy_versus_fixed_parent_on_stars():
    # one step of lookahead prices the next contraction only; the fixed-parent rank
    # also weighs what a choice leaves behind.  On these seeded stars the rank is
    # optimal every time and the greedy never is.
    for leaves in range(4, 9):
        for seed in range(4):
            net = star(leaves, seed).net
            opt = exact_linear_dp(net)[0]
            assert fixed_parent_ikkbz(net)[0] == opt, (leaves, seed)
            assert top_down_greedy(net)[0] > opt, (leaves, seed)


def test_lindp_never_worse_than_its_linearisation():
    for net in _heuristic_fixtures() + _random_trees():
        dense, d_order = tensor_ikkbz(net)
        c, tr = lindp(net, d_order, dense_cost)
        assert c == tree_cost(net, tr, dense_cost) and c <= dense, net.name
        qn, q_order = fixed_parent_ikkbz(net)
        c, tr = lindp(net, q_order, qn_cost)
        assert c == tree_cost(net, tr, qn_cost) and c <= qn, net.name


def test_lindp_left_deep_is_one_bracketing():
    # on a chain whose linearisation runs end to end, every interval is connected
    cx = fx.crossover()
    A, B, C = (cx.index_of[x] for x in 'ABC')
    assert lindp(cx, [A, B, C], qn_cost)[0] == min(qn_linear_cost(cx, [A, B, C]),
                                                   tree_cost(cx, (A, (B, C)), qn_cost))
    try:
        lindp(cx, [A, C, B], qn_cost)
        raise AssertionError("an inadmissible linearisation must be refused")
    except NetworkError:
        pass


# ================================================================ benchmarks

def _bench_instances():
    from .benchmarks import instances as I
    return [I.random_tree(10, 0), I.random_tree(8, 5), I.mps(9, 0.5, 1), I.mps(12, 0.25, 2),
            I.star(7, 2), I.ttn(8, 0.5, 3)]


def test_left_deep_tree_is_the_linear_order():
    from .benchmarks.planners import left_deep
    from .benchmarks.pricing import price
    assert left_deep([3, 0, 2, 1]) == (((3, 0), 2), 1)
    for inst in _bench_instances():
        net = inst.net
        cost, order = exact_linear_dp(net)
        assert price(net, left_deep(order))["qn"] == cost
        assert price(net, left_deep(order))["dense"] == dense_linear_cost(net, order)


def test_opt_einsum_converter():
    # opt_einsum counts flop_count(idx, inner=True, num_terms=2) = 2 * prod of every index
    # in the pair (one multiply and one add), so its opt_cost is exactly twice our dense cost
    try:
        import opt_einsum as oe
    except ImportError:
        return
    from .benchmarks.planners import PLANNERS, einsum_args
    from .benchmarks.pricing import price
    p = PLANNERS["oe_dp"]
    for inst in _bench_instances():
        net = inst.net
        inputs, output, size_dict = einsum_args(net)
        sym = {k: oe.get_symbol(i) for i, k in enumerate(sorted(size_dict))}
        eq = (",".join("".join(sym[x] for x in sorted(i)) for i in inputs) + "->"
              + "".join(sym[x] for x in sorted(output)))
        shapes = [tuple(size_dict[x] for x in sorted(i)) for i in inputs]
        raw = p.optimise(p.prepare(net))
        _, info = oe.contract_path(eq, *shapes, shapes=True, optimize=list(raw))
        assert info.opt_cost == 2 * price(net, p.convert(net, raw))["dense"], inst


def test_cotengra_converter():
    # cotengra's contraction_cost() = total_flops(dtype=None) = sum over contractions of
    # prod of every index in the pair: exactly our dense cost
    try:
        import cotengra  # noqa: F401
    except ImportError:
        return
    from .benchmarks.planners import PLANNERS
    from .benchmarks.pricing import price
    p = PLANNERS["ctg[16]"]
    for inst in _bench_instances():
        net = inst.net
        raw = p.optimise(p.prepare(net))
        assert raw.contraction_cost() == price(net, p.convert(net, raw))["dense"], inst


def test_benchmark_instances_are_pruned_and_seeded():
    from .benchmarks import instances as I
    for inst in list(I.fixtures()) + _bench_instances():
        assert prune(inst.net)[1] == {}, inst
    a, b = I.random_tree(9, 4).net, I.random_tree(9, 4).net
    assert a.rows == b.rows and a.profile == b.profile
    m = I.mps(10, 0.5, 0).net
    assert m.flux[-1] == 5 and all(f == 0 for f in m.flux[:-1])


def test_topologies_open_and_closed():
    from .benchmarks.instances import TOPOLOGIES, parents, layout, open_tree, closed_tree
    assert parents("mps", 5) == [-1, 0, 1, 2, 3]
    assert parents("ttn", 7) == [-1, 0, 0, 1, 1, 2, 2]
    assert parents("ftps", 7) == [-1, 0, 1, 0, 1, 2, 3]          # spine of 3, arms round-robin
    assert parents("ht", 9) == [-1, 0, 0, 1, 1, 2, 2, 3, 3]        # 5 leaves, balanced, 2L - 1 tensors
    assert parents("ht", 7) == parents("ttn", 7)                   # complete trees agree as trees
    try:
        parents("ht", 8)
        raise AssertionError("an HT with an even number of tensors must be refused")
    except ValueError:
        pass
    ht = open_tree("ht", 9, 0).net                                 # one physical leg per leaf, none inside
    assert [len(ht.legs[v]) for v in range(ht.n)] == [2, 3, 3, 3, 2, 2, 2, 2, 2]
    for topo in TOPOLOGIES:
        inst = open_tree(topo, 9, 1)
        net = inst.net
        assert prune(net)[1] == {} and net.flux[0] == inst.params["N"] and set(layout(topo, 9)) == set(net.names)
        bonds = [l for l in range(len(net.leg_names)) if net.is_bond(l)]
        assert len(bonds) == 8 and all(2 <= len(net.profile[l]) <= 3 for l in bonds)
        phys = [l for l in range(len(net.leg_names)) if not net.is_bond(l)]
        assert len(phys) == inst.params["sites"] and all(net.profile[l] == {0: 1, 1: 1} for l in phys)
        net = closed_tree(topo, 9, 1).net                      # one live sector per bond: every planner agrees
        assert all(len(net.profile[l]) == 1 for l in range(len(net.leg_names)))
        opt = exact_linear_dp(net)[0]
        assert fixed_parent_ikkbz(net)[0] == opt == qn_linear_cost(net, tensor_ikkbz(net)[1])
        assert top_down_greedy(net)[0] >= opt


# ================================================================ runner

def main() -> int:
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  ok    {name}")
        except Exception as e:                    # noqa: BLE001
            failed += 1
            print(f"  FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
