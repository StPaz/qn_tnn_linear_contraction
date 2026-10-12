"""
Cross-relations every instance must satisfy, asserted on the priced trees
``{planner name: {"dense": ..., "qn": ...}}`` of one instance:

    exact_linear_dp[qn]    <= every linear planner        (qn-cost)
    tensor_ikkbz           == exact_linear_dp[dense]      (dense cost)
    lindp[qn]              <= fixed_parent_ikkbz          (qn-cost)
    lindp[dense]           <= tensor_ikkbz                (dense cost)
    best_tree[qn]          <= every planner               (qn-cost)
    oe_dp                  <= every planner               (dense cost; exact over bushy trees)

A relation is checked only when every planner it names was run.
"""

from __future__ import annotations

from typing import Dict, List, Mapping

from .planners import PLANNERS

__all__ = ["CheckError", "violations", "check"]

Prices = Mapping[str, Mapping[str, int]]


class CheckError(AssertionError):
    pass


def violations(prices: Prices) -> List[str]:
    out: List[str] = []
    have = lambda *names: all(n in prices for n in names)

    def le(a: str, b: str, kind: str) -> None:
        if have(a, b) and prices[a][kind] > prices[b][kind]:
            out.append(f"{a} {prices[a][kind]} > {b} {prices[b][kind]} ({kind})")

    for name in prices:
        meta = PLANNERS.get(name)
        if meta is not None and meta.space == "linear":
            le("exact_linear_dp[qn]", name, "qn")
        le("best_tree[qn]", name, "qn")
        le("oe_dp", name, "dense")
    if have("tensor_ikkbz", "exact_linear_dp[dense]") and \
            prices["tensor_ikkbz"]["dense"] != prices["exact_linear_dp[dense]"]["dense"]:
        out.append(f"tensor_ikkbz {prices['tensor_ikkbz']['dense']} != exact_linear_dp[dense] "
                   f"{prices['exact_linear_dp[dense]']['dense']} (dense)")
    le("lindp[qn]", "fixed_parent_ikkbz", "qn")
    le("lindp[dense]", "tensor_ikkbz", "dense")
    return out


def check(prices: Prices, label: str = "") -> None:
    bad = violations(prices)
    if bad:
        raise CheckError(f"{label}: " + "; ".join(bad))
