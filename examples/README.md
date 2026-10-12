# Examples

One notebook per concept of `qn_tnn_linear_contraction`. Each shows a **trivial**
example, small enough to check by hand, and a **non-trivial** one, and ends with a
checkpoint cell of assertions. The sub-folders mirror the package.

**Notation.** Every measured quantity is written `name(object ; legs)(charges)`:
`d(e)(q)` for a leg's dimension at a charge; `t(S ; e)(q)` for the capped size per charge of
a cluster, `t(S ; )` for its qn size, `t(S ; e, f)(q, q′)` for its doubly capped size;
`W(S ; e)(q)` for the qn unit price of a subsequence; `D(U,V ; e_U,e_V)(q, q′)` for the
interchange matrix; `Δ = ⟨t(A ; e_U,e_V), D⟩` for the interchange difference after the prefix `A`.

**Figures.** Every network figure shows each tensor's name and flux, and each leg's
name, direction and charge profile. An arrow points from the end where the leg has sign
+1 to the end where it has sign −1.

All notebooks are stored executed, with their outputs.

## 0_foundations

| notebook | concept | trivial | non-trivial |
|---|---|---|---|
| `01_network_legs_signs_flux` | legs `Q(e)`, `d(e)`; signs, flux, conservation law; bonds vs open legs | two tensors, one bond | demo network |
| `02_network_validation_trees` | opposite signs on bonds; trees only | same-sign bond, 3-way leg, triangle: rejected | connectivity, open legs, cuts on the demo |
| `03_dense_twin` | one sector per leg, flux 0 | pair | demo |
| `04_admissible_linear_orders` | every prefix connected | 3-chain: 4 of 6 permutations | demo: all admissible orders |
| `05_dense_cost_and_order_matters` | Stoian et al.'s Eq. (4); order changes the work | one contraction = 45; 3-chain: 22 vs 30 | demo: every order |
| `06_contraction_trees_bushy_vs_linear` | bushy trees contain the linear space | 4-chain: 300 bushy vs 1,200 linear | demo, dense and qn-cost |
| `07_drawing_networks` | the drawing conventions | one tensor, one leg in and one out | Figure 11; a six-bond star; the minimal counterexample |

## 1_symmetry

| notebook | concept | trivial | non-trivial |
|---|---|---|---|
| `01_blocks_and_conservation` | charge assignments `c`, `Adm(T)`, blocks `T_c`, `size(c)` | tensor A of the pair: 2 admissible | N1: 13 admissible |
| `02_qn_size_vs_dense_size` | `#qn(T) = t(T ; )` ≤ `#T(T)`; fill | 8 / 15 and 7 / 15 | demo: 255 / 970 |
| `03_capped_size_per_charge` | `t(S ; e)(q)`; uncapping gives `#qn` | `t(A ; e) = (1, 2)`, `t(B ; e) = (2, 1)` | N1 through `e_N1` and through `e_N3` |
| `04_measuring_a_cluster` | `t(S ; l₁,…,l_k)` by variable elimination; the three arities | {A, B} of a 3-chain, capped on `f` | a 4-tensor cluster of the demo |
| `05_t_depends_only_on_the_set` | one tensor, many build costs | crossover: 36 vs 42, one table | every cluster of the demo |
| `06_qn_cost_of_one_contraction` | `Σ_q t(A ; e)(q)·d(e)(q)·t(B ; e)(q)` | pair: 10 (dense: 45) | {N1} × N3 = 38 + 136 |
| `07_qn_cost_of_an_order` | qn-cost of a linear order | crossover's four orders | demo: qn vs dense cost |
| `08_pruning` | local laws vs global reachability | killer is an operand: cost right (1 = 1); killer is a third tensor: cost wrong (10 vs 4) | 10-chain cascade; pruning changes the optimum (35,361 vs 31,315) |

## 2_baseline

| notebook | concept | trivial | non-trivial |
|---|---|---|---|
| `01_exact_linear_dp` | Held–Karp over connected prefixes | 3-chain DP table by hand | demo vs brute force |
| `02_dense_optimum_vs_qn_optimum` | the charge-blind planner's price | crossover: 42 vs 36 | all fixtures; pruned star 1.129× |

## 3_dense_ikkbz

| notebook | concept | trivial | non-trivial |
|---|---|---|---|
| `01_full_and_capped_size` | `#T(S)` and `cap(S) = #T(S)/\|e_S\|` | 3-chain | Figure 11 |
| `02_unit_price_eq5` | `C(S)`, Eq. (5) | chain: cost = α × 16 | Figure 11: pr + rs; demo sequences = total cost |
| `03_capped_size_eq6` | Eq. (6) | chain | every sequence of the demo, every bond |
| `04_rank_and_asi` | the rank σ; the prefix cancels | dense 4-tensor star: Δ / t(A ; u,v) = 12 in both prefixes | demo N3 / N6, dense |
| `05_tensor_ikkbz` | normalise, merge, best root | 3-chain, each root | optimal on every fixture |

## 4_qn_theory

| notebook | concept | trivial | non-trivial |
|---|---|---|---|
| `01_qn_unit_price_single_tensor` | `W(S ; e)(q) = d(e)(q)·t(S ; e)(q)`; `DUMMY(q)`; a silent failure | pair | Figure 11; every bond of the demo |
| `02_the_recursion_for_W` | `W(H·T ; e)` and its multiplier `t(H ; e, f)` | subsequence (B, C) of a 3-chain | Figure 11 (T2, T3); demo subsequences |
| `03_doubly_capped_size` | `t(A ; e_U,e_V)` is a table, not a product; composing across a cut is a sum | two-leaf star | demo {N1}; {N1} + N3 |
| `04_interchange_identity` | `Δ = ⟨t(A ; e_U,e_V), D⟩` | two-leaf star by hand: Δ = 2 | every context of every sibling pair; a compound candidate |
| `05_asi_fails` | the same pair flips with the prefix | `asi_minimal`: +1 vs −1, by hand | demo N3 / N6 |
| `06_decided_pairs` | one-signed `D` fixes the order | crossover A / C | demo N0 / N6 |
| `07_certification` | decided / certified / open; box vs interval | mixed `D`, one weighting: certified | `asi_minimal` and demo N3 / N6 stay open; soundness across fixtures |
| `08_minimal_asi_counterexample` | the smallest network on which ASI fails; why nothing smaller exists; the box test corner by corner | 4 tensors, 9 sectors, dimension 13 | exhaustive scan of every shape with ≤ 9 sectors |

## 5_heuristics

| notebook | concept | trivial | non-trivial |
|---|---|---|---|
| `01_fixed_parent_tensor_ikkbz` | the fixed-parent rank `σ̂_p(S) = (cost_p(S), shrink_p(S))`; normalise, merge, best root; `repair` | crossover: `(27, 12)` vs `(27, 18)`, C first; the dense twin gives Stoian's `σ` | demo rooted at N1 (a negative shrink); optimal on every fixture; `asi_minimal` rooted at P; 28 of 30 random trees |
| `02_top_down_greedy` | one step of lookahead in the true prefix; best root | crossover step by step: a tie from B costs 42, from C the optimum 36 | the pruned star: every leaf costs `#qn(N1)` next, 31,482 vs 31,315; seeded stars: fixed-parent optimal on all 20, the greedy on none; 120 random trees |
| `03_lindp` | the best bracketing of a linearisation; `lindp(order) ≤ linear cost(order)` | crossover: `((A B) C)` = 42 vs `(A (B C))` = 36; an inadmissible linearisation is refused | demo: 892 → 572 = the bushy optimum (dense: 15,912 → 6,660); every fixture; 30 random trees |

## 6_benchmark

| notebook | what it runs | output |
|---|---|---|
| `01_time_and_cost_on_mps_ttn_ht_ftps` | exact linear DP (n ≤ 18), Top-Down Greedy, Fixed-Parent TensorIKKBZ, charge-blind TensorIKKBZ and, through the Julia step, ITensor's `optimal_contraction_sequence` (n ≤ 18), on the MPS chain, the binary TTN, the HT (hierarchical Tucker, one physical leg per leaf, n = 2L − 1) and the FTPS comb, n = 6 … 96, three seeds; once on closed trees (one live sector per bond) and once on open trees at fixed particle number | two Figure-9-style grids with four rows — dense cost of the order, qn-cost of the order, optimisation time (ms), ITensor contraction time (ms) — one column per topology, lower is better; `fig9_closed.png`, `fig9_open.png`, `results_*.csv`, `exec_input_*.json` for `benchmarks/2_execution/execute.jl` |
