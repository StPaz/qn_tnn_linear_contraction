"""
Render every example network to figures/.

    python -m qn_tnn_linear_contraction.make_figures

Each figure shows every tensor's name and flux, and every leg's name, direction
and charge profile.
"""

from __future__ import annotations

from pathlib import Path

from . import fixtures as fx
from .p0_foundations.plot import draw_network
from .p1_symmetry.pruning import prune

OUT = Path(__file__).resolve().parent / "figures"


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(exist_ok=True)
    pruned, _ = prune(fx.pruning_example())
    jobs = [
        ("asi_minimal", fx.asi_minimal(),
         "the smallest network on which ASI fails: (U, V) flips between {P} and {P, X}"),
        ("demo", fx.demo(), "demo network: N3 and N6 flip with the prefix"),
        ("crossover", fx.crossover(), "crossover network: the qn-optimal order differs from the dense one"),
        ("fig11", fx.fig11(), "Figure 11 shape with U(1) charges"),
        ("fig11_dense", fx.fig11_dense(), "Figure 11 as in Stoian et al.: one sector per leg"),
        ("chain_dense", fx.chain_dense(), "dense chain: cost = cap(prefix) x unit price"),
        ("pruning_example_unpruned", fx.pruning_example(), "pruning example, as declared (unpruned)"),
        ("pruning_example_pruned", pruned, "pruning example, after prune()"),
        ("certified_example", fx.certified_example(), "certified example"),
    ]
    for fname, net, title in jobs:
        pos = fx.POSITIONS[net.name]
        ax = draw_network(net, pos, title=title)
        ax.figure.savefig(OUT / f"{fname}.png", dpi=150, bbox_inches="tight")
        plt.close(ax.figure)
        print("wrote", OUT / f"{fname}.png")


if __name__ == "__main__":
    main()
