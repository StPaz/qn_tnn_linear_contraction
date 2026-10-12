# qn_tnn_linear_contraction

Optimal **linear** contraction ordering for **U(1)-symmetric tree tensor
networks** under the **qn-cost**.

```bash
python -m qn_tnn_linear_contraction.tests           # 52 checkpoints
python -m qn_tnn_linear_contraction.make_figures    # regenerate figures/
```

## Setup

The package lives in `src/qn_tnn_linear_contraction/` and is installed in editable
mode, so code changes take effect without reinstalling and every command below
works from any directory.

**1. Virtual environment** (once, from this directory; on Debian/Ubuntu/WSL first
`sudo apt install python3-venv`):

```bash
python3 -m venv .venv
source .venv/bin/activate               # every new terminal; the prompt shows (.venv)
pip install -r requirements.txt
pip install -e .                        # installs the package from src/
```

`requirements.txt` installs `numpy` and `matplotlib` (the package and figures),
`opt_einsum` and `cotengra` (the benchmark planners; `tests.py` skips their
checkpoints if they are missing) and `jupyter` (the notebooks). `kahypar` is
optional: if importable, cotengra also uses its `kahypar` method, otherwise only `greedy`.

**2. Check the installation:**

```bash
python -m qn_tnn_linear_contraction.tests           # 52 checkpoints
python -m qn_tnn_linear_contraction.make_figures    # writes src/qn_tnn_linear_contraction/figures/
```

**3. Notebooks** (`examples/`): start Jupyter with the environment active; the
notebooks import the installed package.

```bash
jupyter lab                             # or: jupyter notebook
```

In VS Code, select the `.venv` interpreter as the notebook kernel instead.

**4. Benchmarks** (`src/qn_tnn_linear_contraction/benchmarks/`, details in its README):
`--quick` runs only seed 0 and n ∈ {6, 8, 18} (`run_cost`) or n ∈ {6, 10} (`run_time`) instead of the full suite. Results go to `benchmarks/results/<date>/` inside the package.

```bash
python -m qn_tnn_linear_contraction.benchmarks.0_cost.run_cost --quick
python -m qn_tnn_linear_contraction.benchmarks.0_cost.report_cost
python -m qn_tnn_linear_contraction.benchmarks.1_time.run_time --quick
python -m qn_tnn_linear_contraction.benchmarks.1_time.report_time
```

**5. Optional: Julia** for `benchmarks/2_execution` (executes the orders with QN ITensors).
Not installable with pip; without `julia` on the PATH, `run_execution` skips cleanly.

```bash
curl -fsSL https://install.julialang.org | sh       # installs juliaup + Julia (≥ 1.10 needed)
deactivate; . ~/.bashrc; source .venv/bin/activate   # puts julia on the PATH (or open a new terminal)
julia -e 'using Pkg; Pkg.add(["ITensors", "TensorOperations", "JSON"])'
python -m qn_tnn_linear_contraction.benchmarks.2_execution.run_execution     # needs 0_cost results first
python -m qn_tnn_linear_contraction.benchmarks.2_execution.report_execution
```

The first Julia run precompiles ITensors (a few minutes).

**6. Optional: the Julia step of `examples/6_benchmark`.** In
`01_time_and_cost_on_mps_ttn_ht_ftps.ipynb`, the fourth row of each figure (ITensor
contraction time) and planner e (ITensor's `optimal_contraction_sequence`) are read
from `exec_output_closed.json` and `exec_output_open.json`; until those exist the
panels say "needs the Julia step". With Julia installed as in step 5:

1. Run the notebook from the top through the two `run(...)` / `export_jobs(...)`
   cells (closed and open trees). They write `exec_input_closed.json` and
   `exec_input_open.json` next to the notebook and print the Julia command.
   Run every cell above them first: `run`, `export_jobs` and `merge_itensor` are
   defined in the harness cell, so a fresh kernel raises `NameError` otherwise.
2. From the notebook's folder, run Julia on both inputs (the last argument must
   equal `ITENSOR_MAX_N` in the harness cell):

   ```bash
   cd examples/6_benchmark
   EXEC=../../src/qn_tnn_linear_contraction/benchmarks/2_execution/execute.jl
   julia $EXEC exec_input_closed.json exec_output_closed.json 18
   julia $EXEC exec_input_open.json   exec_output_open.json   18
   ```

3. Back in the notebook, run the `merge_itensor(...)` / `plot(...)` cells, the
   tables and the checkpoint. `merge_itensor` asserts that ITensor's block-pair
   count equals the qn-cost of every order, and is safe to run twice.

The merge matches Julia's output to the jobs by key, so do not change `NS`, `NS_HT`,
`SEEDS` or `EXEC_BUDGET` between exporting and merging. After a kernel restart,
re-run the cells above the merge (same settings) before merging again.

## Notation

Every measured quantity is written **`name(object ; legs)(charges)`**: *what* is
measured, *through which legs*, *at which charges*. Without the final group it is
a whole table; with it, one number.

| written | meaning | in code |
|---|---|---|
| `Q(e)`, `d(e)(q)` | the charge set of leg `e` and its dimension at charge `q` | `net.profile[e]`, `net.d(e)[q]` |
| `\|e\|` | `Σ_q d(e)(q)`, the total dimension a charge-blind planner sees | `net.dim(e)` |
| `s(l)`, `f(T)` | the sign of leg `l` at a tensor; the tensor's flux | `net.sign_of[(v, l)]`, `net.flux[v]` |
| `c`, `Adm(T)` | a charge assignment (one charge per leg, a label); the admissible ones, `Σ_l s(l)·c(l) = f(T)` | `blocks.admissible` |
| `T_c`, `size(c)` | the block labelled by `c`; its size `Π_l d(l)(c(l))` | |
| `t(S ; l₁,…,l_k)(q₁,…,q_k)` | the size of the cluster `S` capped on the listed legs: `Σ over c ∈ Adm(S) with c(lᵢ) = qᵢ of Π over the other open legs of d(l)(c(l))` | `capped_size.t` |
| `#qn(S) = t(S ; )` | the qn size: the elements the contracted tensor stores | `qn_size` |
| `t(S ; e)` | the capped size per charge, capped on `e` | `capped_size` |
| `t(S ; e, f)` | the doubly capped size per charge pair | `doubly_capped_size` |
| `#T(S)`, `cap(S)` | Stoian et al.'s dense size `Π_l \|l\|` and capped size `#T(S)/\|e_S\|` | `dense_size`, `ikkbz.cap` |
| `C(S)` | Stoian et al.'s unit price, Eq. (5) | `ikkbz.unit_price` |
| `W(S ; e)(q)` | the qn unit price of the subsequence `S` entered through `e`, per unit of prefix at charge `q` | `unit_price.W` |
| `DUMMY(q)` | one unit of prefix at charge `q` | `unit_price.dummy_row` |
| `D(U,V ; e_U,e_V)(q,q′)` | the interchange matrix of two candidates | `identity.interchange_matrix` |
| `Δ = ⟨t(A ; e_U,e_V), D(U,V ; e_U,e_V)⟩` | the interchange difference `C(A U V) − C(A V U)` after the prefix `A` | `identity.delta_identity` |

Vocabulary: a **cluster** is a set of tensors already contracted into one; a
**subsequence** is an ordered run of tensors; a **compound** is a subsequence
treated as one unit; the **prefix** `A` is the cluster contracted so far. The word
**block** is used only for `T_c`.

## Layout

```
pyproject.toml, requirements.txt, README.md
examples/                        one executed notebook per concept, trivial and non-trivial example each
src/qn_tnn_linear_contraction/   the package (below)
```

| sub-folder | module | concepts |
|---|---|---|
| `p0_foundations/` | `network.py` | legs as charge sectors; signs, flux, conservation law; bonds; trees only; no pruning on construction |
| | `order.py` | order matters; admissible linear orders; contraction trees; every contraction shares a bond; `best_tree` (bushy, for comparison) |
| | `dense_cost.py` | Stoian et al.'s dense size `#T(S)` and cost, Eq. (4) |
| | `plot.py` | network figures |
| `p1_symmetry/` | `blocks.py` | `Adm(T)`, blocks `T_c` and their sizes; fill |
| | `capped_size.py` | the measurement function `t(S ; legs)`: qn size, capped size per charge, doubly capped size; variable elimination; `t` depends only on the set |
| | `pruning.py` | local laws vs global reachability; explicit `prune()` |
| | `qn_cost.py` | the qn-cost of one contraction and of an order |
| `p2_baseline/` | `linear_dp.py` | `exact_linear_dp`: Held-Karp over connected prefixes |
| `p3_dense_ikkbz/` | `ikkbz.py` | full size `#T` and capped size `cap`; unit price `C(S)` (Eq. 5); Eq. (6); rank σ; ASI; TensorIKKBZ |
| `p4_qn_theory/` | `unit_price.py` | the qn unit price `W(S ; e)`; `DUMMY(q)`; the recursion and its multiplier `t(H ; e, f)` |
| | `identity.py` | `D(U,V ; e_U,e_V)`; `Δ = ⟨t(A ; e_U,e_V), D⟩`; one-signed `D` |
| | `certify.py` | decided / certified / open; bound propagation; box and interval certificates |
| `p5_heuristics/` | `fixed_parent_TensorIKKBZ.py` | Fixed-Parent TensorIKKBZ: the rank `σ̂` with the prefix fixed to the parent; `repair` by adjacent swaps |
| | `top_down_greedy.py` | Top-Down Greedy: grow the cluster by the cheapest next contraction under the qn-cost; best root |
| | `lindp.py` | LinDP (Neumann & Radke): the best bracketing of a given linear order, O(n³) over contiguous intervals |
| `benchmarks/` | `instances.py` | seeded, pruned benchmark networks: fixtures, MPS and binary TTN at fixed particle number, random trees, stars; the four topologies (MPS chain, binary TTN, HT, FTPS comb) as open trees at fixed particle number and as closed trees |
| | `planners.py` | one adapter per planner, `plan(net) -> Tree`, in `PLANNERS`; opt_einsum and cotengra converters |
| | `pricing.py`, `checks.py` | every tree priced by `dense_cost` / `qn_cost`; the cross-relations between planners |
| | `0_cost/`, `1_time/`, `2_execution/` | cost ratios, optimisation time, execution with QN ITensors (see `benchmarks/README.md`) |
| | | |
| top level | `fixtures.py` | the example networks and their layouts |
| | `tests.py` | one checkpoint per concept, grouped by sub-folder |
| | `make_figures.py` | renders `figures/` |
| `figures/` | | one labelled figure per example network |

Not included, by design: the module / Glue Lemma machinery, Symmetric
TensorIKKBZ, and the complexity material.

## Quick start

```python
from qn_tnn_linear_contraction import fixtures as fx
from qn_tnn_linear_contraction.p2_baseline.linear_dp import exact_linear_dp
from qn_tnn_linear_contraction.p0_foundations.dense_cost import dense_cost
from qn_tnn_linear_contraction.p1_symmetry.qn_cost import qn_linear_cost

net = fx.crossover()                                        # A -e1- B -e2- C
cost, order = exact_linear_dp(net)                          # qn-optimal: 36, [C, B, A]
_, dense_order = exact_linear_dp(net, pair_cost=dense_cost) # what a charge-blind planner picks
qn_linear_cost(net, dense_order)                            # 42
```

Defining a network: legs are `{charge: dimension}`; tensors are
`(name, legs, signs, flux)`, with sign +1 for an outgoing leg and −1 for an
incoming one. A bond must have opposite signs at its two ends.

```python
from qn_tnn_linear_contraction.p0_foundations.network import Network
net = Network(
    {'e': {0: 2, 1: 3}, 'x': {0: 1, 1: 1}, 'y': {0: 1, 1: 1}},
    [('A', ['e', 'x'], [1, 1], 1),                          # law:  e + x = 1
     ('B', ['e', 'y'], [-1, 1], 0)])                        # law: -e + y = 0
```

Measuring a cluster:

```python
from qn_tnn_linear_contraction.p1_symmetry.capped_size import t, qn_size, capped_size, doubly_capped_size
d = fx.demo(); N1 = d.index_of['N1']; e1, e3, e6 = (d.leg_id[x] for x in ('e_N1', 'e_N3', 'e_N6'))
qn_size(d, (N1,))                        # t(N1 ; )            -> 174
capped_size(d, (N1,), e1)                # t(N1 ; e_N1)        -> {-1: 17, 0: 26, 1: 27}
doubly_capped_size(d, (N1,), e3, e6)     # t(N1 ; e_N3, e_N6)  -> {(0, -1): 6, (0, 0): 8, ...}
t(d, (N1,), (e3, e6))                    # the same, keyed by charge tuples
```

## Pruning is explicit

A `Network` keeps every declared charge. To remove charges that no global
configuration reaches, call

```python
from qn_tnn_linear_contraction.p1_symmetry.pruning import prune
pruned, removed = prune(net)          # a new Network, and {leg: removed charges}
```

Costing an unpruned network can change which order wins:
`fixtures.pruning_example()` is planned at 35,361 unpruned against a true
optimum of 31,315. Every other fixture is already a pruning fixed point.

## Figures

`make_figures.py` draws every example network into `figures/`. In every figure:

* each **tensor** shows its **name** and **flux** (`f=…`); tensors are white;
* each **leg** (bonds and open legs alike) shows its **name**, its
  **direction**, and its **charge profile** `{charge: dimension}`;
* a leg's arrow points from the end where it has sign +1 to the end where it has
  sign −1; an open leg's arrow leaves the tensor (+1) or enters it (−1).

`test_figures_label_everything` checks these conditions on every fixture.

| file | network |
|---|---|
| `asi_minimal.png` | the smallest network on which ASI fails: (U, V) flips between {P} and {P, X} |
| `demo.png` | N3 and N6 flip with the prefix |
| `crossover.png` | the qn-optimal order differs from the dense one (36 vs 42) |
| `fig11.png`, `fig11_dense.png` | Stoian et al.'s Figure 11, with charges / one sector per leg |
| `chain_dense.png` | cost = cap(prefix) × unit price |
| `pruning_example_unpruned.png`, `pruning_example_pruned.png` | before and after `prune()` |
| `certified_example.png` | pairs the box certifies and the interval test cannot |

## The example networks (`fixtures.py`)

| fixture | role |
|---|---|
| `asi_minimal()` | 4 tensors, 9 charge sectors, total dimension 13: the smallest network on which ASI fails. `Δ = +1` after `{P}`, `−1` after `{P, X}` |
| `demo()` | 7 tensors; the pair (N3, N6) under N1 flips with the prefix |
| `crossover()` | the dense-optimal order costs 42 under the qn-cost; the qn-optimum is 36 |
| `fig11()`, `fig11_dense()` | Stoian et al.'s Figure 11 shape, with charges / as in the paper |
| `chain_dense()` | `A -a- S1 -b- S2` |
| `pruning_example()` | unpruned; pruning changes the optimum |
| `certified_example()` | mixed-sign pairs decided by the box certificate |

## The minimal ASI counterexample

```
      V  f=0                      u {0:1, 1:2}      a {0:2, 1:1}
      ↑ v {0:1}                   v {0:1}
      P  f=1                      w {0:1, 1:2}      c {0:2, 1:1}
    ↙   ↘                         P's law:  q_u + q_v + q_w = 1
   U      X
```

```
D(U,V ; u,v)   = {(0,0): +1, (1,0): −1}          mixed signs
t({P} ; u,v)   = {(0,0):  2, (1,0):  1}    →   Δ = +1    V before U
t({P,X} ; u,v) = {(0,0):  1, (1,0):  2}    →   Δ = −1    U before V
```

Three tensors give a comparable pair only one prefix, so four is the floor; on a
four-tensor star `D` needs two live entries and the two prefixes differ only
through `w`, which forces nine live sectors. Every dimension table in 1..5 was
scanned: no flip below nine sectors, and at nine a minimum total dimension of 13.
The pair still appears once in any order, so both precedences reach the optimum
(16): what fails is the interchange test itself, which is exactly what ASI
asserts cannot happen.

## The heuristics (`p5_heuristics/`)

Two polynomial planners for the qn-cost, both returning `(qn-cost, order)` on
the pruned network and both run from every root:

- **Fixed-Parent TensorIKKBZ** (`fixed_parent_ikkbz`): TensorIKKBZ with every
  subsequence `S` ranked as if its parent `p` were the whole prefix,
  `σ̂_p(S) = (cost_p(S), shrink_p(S))` with `cost_p(S) = Σ_q t(p ; e)(q)·W(S ; e)(q)`
  and `shrink_p(S) = #qn({p}) − #qn({p} ∪ S)`, compared by cross-multiplication.
  With one sector per leg it is Stoian's `σ`, so the planner is TensorIKKBZ there.
- **Top-Down Greedy** (`top_down_greedy`): grow the cluster from the root by the
  cheapest next contraction, `qn_cost(cluster, {v})` over the adjacent tensors.
  One step of lookahead in the true prefix; no rank.

`lindp(net, order)` re-brackets either planner's order into the best bushy tree
that keeps the tensors in place.

```python
from qn_tnn_linear_contraction.p5_heuristics.fixed_parent_TensorIKKBZ import fixed_parent_ikkbz
from qn_tnn_linear_contraction.p5_heuristics.top_down_greedy import top_down_greedy
from qn_tnn_linear_contraction.p5_heuristics.lindp import lindp
net = fx.crossover()
fixed_parent_ikkbz(net)                                     # (36, [B, C, A])
top_down_greedy(net)                                        # (36, [C, B, A])
lindp(net, [A, B, C])                                       # (36, (A, (B, C)))
```

## Conventions enforced by the code

- **Every contraction shares a bond.** `qn_cost` and `dense_cost` raise
  otherwise, and `t` is defined for connected clusters only.
- **The dense cost is its own function** (`p0_foundations/dense_cost.py`, Eq. 4).
  It equals the qn-cost of the dense twin (tested).
- **`tensor_ikkbz` plans with Stoian et al.'s dense quantities throughout.** On a
  U(1) network it is the charge-blind planner, which is what ITensor's planner does.
- **The root's unit price is 0**, as Eq. (5) says.
- **Tables are keyed by charge tuples** in the order the legs are listed, e.g.
  `t(net, A, (eU, eV))[(q, q')]`.
- **The box certificate enumerates only the corners of cells that appear in a
  non-zero term.** The other cells cannot change the form's value. The
  enumeration is still exponential in parent degree × sectors.
