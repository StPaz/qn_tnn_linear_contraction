"""
Drawing a network.

Every figure shows, for every tensor, its **name** and **flux**; for every leg
(bonds and open legs alike) its **name**, its **direction** and its **charge
profile** ``{charge: dimension}``.

Direction follows the signs: an arrow points from the end where the leg has
sign +1 (outgoing) to the end where it has sign -1 (incoming).  A bond is an
arrow between two tensors; an open leg is a short arrow leaving the tensor
(sign +1) or entering it (sign -1).

Requires matplotlib; nothing else in the package does.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

from .network import Network

__all__ = ["draw_network", "tree_layout"]

Pos = Dict[str, Tuple[float, float]]


def _profile_text(p) -> str:
    return "{" + ", ".join(f"{q}:{d}" for q, d in sorted(p.items())) + "}"


def _open_leg_angle(p, nbrs, k: int, count: int) -> float:
    """Place open leg k of ``count`` inside the largest angular gap between the bonds."""
    if not nbrs:
        return -math.pi / 2 + (k - (count - 1) / 2) * 0.8
    angles = sorted(math.atan2(q[1] - p[1], q[0] - p[0]) % (2 * math.pi) for q in nbrs)
    gaps = [((angles[(i + 1) % len(angles)] - angles[i]) % (2 * math.pi) or 2 * math.pi, angles[i])
            for i in range(len(angles))]
    width, start = max(gaps)
    return start + width * (k + 1) / (count + 1)


def tree_layout(net: Network) -> Pos:
    """A top-down layout.  The root is a tensor all of whose bonds point away from it."""
    roots = [v for v in range(net.n)
             if all(net.sign_of[(v, l)] == 1 for l in net.legs[v] if net.is_bond(l))]
    root = roots[0] if roots else 0
    depth, kids, order = {root: 0}, {root: []}, [root]
    for v in order:
        for u, _ in net.neighbours(v):
            if u not in depth:
                depth[u], kids[u] = depth[v] + 1, []
                kids[v].append(u)
                order.append(u)
    xs, next_x = {}, [0.0]

    def place(v):
        if not kids[v]:
            xs[v] = next_x[0]
            next_x[0] += 1.0
            return
        for c in kids[v]:
            place(c)
        xs[v] = sum(xs[c] for c in kids[v]) / len(kids[v])

    place(root)
    return {net.names[v]: (2.6 * xs[v], -2.2 * depth[v]) for v in order}


def draw_network(net: Network, pos: Optional[Pos] = None, ax=None, title: Optional[str] = None,
                 highlight: Optional[Dict[str, str]] = None, radius: float = 0.32,
                 stub: float = 0.95, fontsize: float = 8.0):
    """
    Draw ``net``.  ``pos`` maps tensor names to (x, y); by default a tree layout.
    ``highlight`` maps tensor names to a face colour (tensors are white otherwise).
    Returns the matplotlib Axes.
    """
    import matplotlib.pyplot as plt

    pos = pos or tree_layout(net)
    highlight = highlight or {}
    P = {net.index_of[k]: v for k, v in pos.items()}
    xs = [p[0] for p in P.values()]
    ys = [p[1] for p in P.values()]
    if ax is None:
        w = max(xs) - min(xs) + 4.5
        h = max(ys) - min(ys) + 3.8
        _, ax = plt.subplots(figsize=(max(5.5, 1.25 * w), max(3.5, 1.25 * h)))
    arrow = dict(arrowstyle="-|>", color="0.2", lw=1.3, mutation_scale=13)
    box = dict(boxstyle="round,pad=0.2", fc="white", ec="0.75", lw=0.6)

    def shift(p, ux, uy, d):
        return (p[0] + ux * d, p[1] + uy * d)

    extent = [min(xs), max(xs), min(ys), max(ys)]
    for leg, ends in enumerate(net.ends):
        name = net.leg_names[leg]
        label = f"{name}\n{_profile_text(net.profile[leg])}"
        if len(ends) == 2:
            a, b = ends
            src, dst = (a, b) if net.sign_of[(a, leg)] == 1 else (b, a)
            (x1, y1), (x2, y2) = P[src], P[dst]
            L = math.hypot(x2 - x1, y2 - y1)
            ux, uy = (x2 - x1) / L, (y2 - y1) / L
            ax.annotate("", xy=shift(P[dst], -ux, -uy, radius), xytext=shift(P[src], ux, uy, radius),
                        arrowprops=arrow)
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            nx, ny = -uy, ux
            if ny < 0 or (ny == 0 and nx < 0):
                nx, ny = -nx, -ny
            # clear the line by the label's half-extent measured along the normal
            chars = max(len(line) for line in label.split("\n"))
            hw = 0.5 * (chars * 0.056 * fontsize / 8 + 0.12)
            hh = 0.5 * (0.30 * fontsize / 8 + 0.12)
            off = hw * abs(nx) + hh * abs(ny) + 0.18
            ax.text(mx + nx * off, my + ny * off, label, fontsize=fontsize, ha="center",
                    va="center", bbox=box, zorder=5)
        else:
            (v,) = ends
            p = P[v]
            opens = [l for l in net.legs[v] if not net.is_bond(l)]
            ang = _open_leg_angle(p, [P[u] for u, _ in net.neighbours(v)],
                                  opens.index(leg), len(opens))
            ux, uy = math.cos(ang), math.sin(ang)
            base, tip = shift(p, ux, uy, radius), shift(p, ux, uy, radius + stub)
            if net.sign_of[(v, leg)] == 1:
                ax.annotate("", xy=tip, xytext=base, arrowprops=arrow)
            else:
                ax.annotate("", xy=base, xytext=tip, arrowprops=arrow)
            lx, ly = shift(p, ux, uy, radius + stub + 0.5)
            ax.text(lx, ly, label, fontsize=fontsize, ha="center", va="center", bbox=box, zorder=5)
            extent = [min(extent[0], lx), max(extent[1], lx), min(extent[2], ly), max(extent[3], ly)]
    for v in range(net.n):
        x, y = P[v]
        ax.add_patch(plt.Circle((x, y), radius, facecolor=highlight.get(net.names[v], "white"),
                                edgecolor="black", lw=1.5, zorder=6))
        ax.text(x, y + 0.08, net.names[v], ha="center", va="center", fontsize=fontsize + 2,
                fontweight="bold", zorder=7)
        ax.text(x, y - 0.14, f"f={net.flux[v]}", ha="center", va="center",
                fontsize=fontsize - 0.5, zorder=7)
    ax.set_xlim(extent[0] - 1.3, extent[1] + 1.3)
    ax.set_ylim(extent[2] - 0.9, extent[3] + 0.9)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(0.0, -0.02, "arrows point from a leg's +1 end to its -1 end;  labels: leg name, {charge: dimension}",
            transform=ax.transAxes, fontsize=fontsize - 1, color="0.4", va="top")
    if title:
        ax.set_title(title, fontsize=fontsize + 3)
    return ax
