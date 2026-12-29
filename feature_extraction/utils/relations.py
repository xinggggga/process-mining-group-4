"""Distinct visible activity relations, without synthetic boundaries."""


def eventually_follows_pairs(variants):
    """Ordered, non-reflexive existential pairs, without crossing traces."""
    pairs = set()
    for variant in variants:
        first, last = {}, {}
        for position, label in enumerate(variant):
            first.setdefault(label, position)
            last[label] = position
        pairs.update((a, b) for a in first for b in first if a != b and first[a] < last[b])
    return pairs


def parallel_pairs(dfg):
    return {frozenset((a, b)) for a, b in dfg if a != b and (b, a) in dfg}


def footprint_relation(dfg, a, b):
    """0=#; diagonal 1=SL; off-diagonal 1=forward, 2=reverse, 3=parallel."""
    if a == b:
        return int((a, a) in dfg)
    return int((a, b) in dfg) | (int((b, a) in dfg) << 1)
