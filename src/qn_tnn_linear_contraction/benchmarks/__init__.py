"""
Benchmarks: every planner, priced by the package's own cost functions.

    instances.py   seeded, pruned networks tagged (family, n, seed, params)
    planners.py    one adapter per planner, plan(net) -> Tree, registered in PLANNERS
    pricing.py     price(net, tree) -> {"dense": ..., "qn": ...}
    checks.py      the cross-relations every instance must satisfy
"""
