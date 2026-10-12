"""
Pruning: removing charges that no global configuration reaches.

Each tensor's conservation law is local.  A charge can be legal at every tensor
separately and still be unreachable once all the laws are imposed together.  A
cluster sees only its own members' laws, so a cluster that does not contain the
tensor that kills a charge still counts it.  Costing an unpruned network can
therefore change *which* order wins, not merely shift every cost by the same
amount.

**Pruning is explicit.**  A :class:`Network` keeps every declared charge; call
:func:`prune` to obtain a new network with the unreachable charges removed.

The algorithm is generalised arc consistency iterated to a fixed point: a charge
q survives on leg l of tensor T if some choice of charges on T's other legs,
drawn from their current live sets, satisfies T's law.  On a tree the constraint
hypergraph is acyclic, so arc consistency is global consistency: every surviving
charge occurs in some valid configuration of the whole network.  The result is
a fixed point: pruning it again removes nothing.
"""

from __future__ import annotations

from typing import Dict, Set, Tuple

from ..p0_foundations.network import Network, NetworkError

__all__ = ["prune", "live_charges"]


def live_charges(net: Network) -> Dict[str, Dict[int, int]]:
    """``{leg name: {charge: dimension}}`` after pruning, without building a network."""
    prof = {net.leg_names[i]: dict(p) for i, p in enumerate(net.profile)}
    changed = True
    while changed:
        changed = False
        for name, legs, signs, flux in net.rows:
            for i, leg in enumerate(legs):
                sums = {0}                      # every value the other legs can sum to
                for j, other in enumerate(legs):
                    if j != i:
                        sums = {s + signs[j] * q for s in sums for q in prof[other]}
                live = {q for q in prof[leg] if (flux - signs[i] * q) in sums}
                if live != set(prof[leg]):
                    if not live:
                        raise NetworkError(f"tensor {name!r}: leg {leg!r} has no reachable "
                                           f"charge; the network has no valid configuration")
                    prof[leg] = {q: prof[leg][q] for q in sorted(live)}
                    changed = True
    return prof


def prune(net: Network) -> Tuple[Network, Dict[str, Set[int]]]:
    """Return ``(pruned network, {leg name: removed charges})``."""
    prof = live_charges(net)
    removed = {leg: set(net.profile[net.leg_id[leg]]) - set(p)
               for leg, p in prof.items() if set(p) != set(net.profile[net.leg_id[leg]])}
    return Network(prof, net.rows, net.name), removed
