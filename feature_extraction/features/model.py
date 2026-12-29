"""37 Petri net features covering structure (34) and simulated behavior (3)."""

from collections import Counter
from dataclasses import dataclass, field
from heapq import heappop, heappush
from itertools import count
from math import fsum
from numbers import Integral

import networkx as nx

from ..utils.statistics import entropy, ratio, ratio_or_nan, value_stats


@dataclass
class ModelSummary:
    places: set
    transitions: set
    graph: nx.DiGraph
    incoming: Counter
    outgoing: Counter
    initial_marking: dict
    final_marking: dict
    n_arcs: int
    arc_frequencies: Counter = field(default_factory=Counter)

    @property
    def labels(self):
        return {t.label for t in self.transitions if t.label is not None}


def summarize_model(net, initial_marking, final_marking):
    """Use explicit markings; pass {} for a deliberately empty marking.

    Degrees count arc objects once (weights do not multiply degrees). Parallel
    arcs collapse for graph connectivity and distinct-neighbor topology.
    """
    places, transitions = (set(net.places), set(net.transitions))
    if places & transitions:
        raise ValueError("Place and transition sets must be disjoint")
    for t in transitions:
        if t.label is not None and (not isinstance(t.label, str)):
            raise ValueError("Visible transition labels must be strings")
    markings = []
    for marking in (initial_marking, final_marking):
        if marking is None:
            raise ValueError("Initial and final markings must be explicit; use {} if empty")
        marking = dict(marking)
        for place, tokens in marking.items():
            if (
                place not in places
                or isinstance(tokens, bool)
                or (not isinstance(tokens, Integral))
                or (tokens < 0)
            ):
                raise ValueError("Markings require net places and nonnegative integer token counts")
        markings.append(marking)
    graph = nx.DiGraph()
    graph.add_nodes_from(places | transitions)
    incoming, outgoing = (Counter(), Counter())
    arc_frequencies = Counter()
    for arc in net.arcs:
        if not (
            arc.source in places
            and arc.target in transitions
            or (arc.source in transitions and arc.target in places)
        ):
            raise ValueError("Every arc must connect a place and a transition in this net")
        graph.add_edge(arc.source, arc.target)
        arc_frequencies[arc.source, arc.target] += 1
        incoming[arc.target] += 1
        outgoing[arc.source] += 1
    return ModelSummary(
        places, transitions, graph, incoming, outgoing, *markings, len(net.arcs), arc_frequencies
    )


def prepare_complexity_features(summary):
    """Connector and topology features from the project feature workbook.

    Connector membership and mismatch use arc-object degrees. Presets/postsets
    are sets of distinct neighbors; weights do not enter these features.
    A connector with both split and join roles counts as one connector node
    for heterogeneity and average degree.
    """
    places, transitions, graph = (summary.places, summary.transitions, summary.graph)
    incoming, outgoing = (summary.incoming, summary.outgoing)
    xor_splits = {p for p in places if outgoing[p] > 1}
    xor_joins = {p for p in places if incoming[p] > 1}
    and_splits = {t for t in transitions if outgoing[t] > 1}
    and_joins = {t for t in transitions if incoming[t] > 1}
    xor_connectors = xor_splits | xor_joins
    and_connectors = and_splits | and_joins
    connectors = xor_connectors | and_connectors
    presets = {t: frozenset(graph.predecessors(t)) for t in transitions}
    postsets = {t: frozenset(graph.successors(t)) for t in transitions}
    visible = {t for t in transitions if t.label is not None}
    silent_signatures = {(presets[t], postsets[t]) for t in transitions if t.label is None}
    choices = [set(graph.successors(p)) for p in places if graph.out_degree(p) > 1]
    return {
        "connector_mismatch": lambda: (
            abs(sum((outgoing[p] for p in xor_splits)) - sum((incoming[p] for p in xor_joins)))
            + abs(sum((outgoing[t] for t in and_splits)) - sum((incoming[t] for t in and_joins)))
        ),
        "connector_heterogeneity": lambda: entropy([len(xor_connectors), len(and_connectors)]),
        "token_split": lambda: sum((len(postsets[t]) - 1 for t in and_splits)),
        "control_flow_complexity": lambda: (
            len(and_splits) + sum((graph.out_degree(p) for p in xor_splits))
        ),
        "separability": lambda: (
            1 - len(list(nx.articulation_points(graph.to_undirected()))) / (len(graph) - 2)
            if len(graph) > 2
            else None
        ),
        "avg_connector_degree": lambda: ratio(
            sum((incoming[node] + outgoing[node] for node in connectors)), len(connectors)
        ),
        "non_free_choice_share": lambda: ratio(
            sum((len({presets[t] for t in successors}) > 1 for successors in choices)), len(choices)
        ),
        "flower_score": lambda: ratio(
            max(
                (
                    len(set(graph.predecessors(p)) & set(graph.successors(p)) & visible)
                    for p in places
                ),
                default=0,
            ),
            len(visible),
        ),
        "skippable_visible_ratio": lambda: ratio(
            sum(((presets[t], postsets[t]) in silent_signatures for t in visible)), len(visible)
        ),
    }


def cross_connectivity(summary):
    """1 minus the mean maximum-product path strength for ordered u != v.

    XOR weights use distinct preset/postset cardinalities. Every edge weight
    lies in (0, 1], so cycles cannot improve a product. Maximum-product Dijkstra
    therefore finds the same optimum as maximizing over directed simple paths,
    without enumerating them. Heap ties use a counter, never Petri-node ordering.
    """
    graph = summary.graph
    node_count = len(graph)
    if node_count < 2:
        return float("nan")
    weights = {
        node: 1 / (graph.in_degree(node) + graph.out_degree(node))
        if node in summary.places and (graph.in_degree(node) > 1 or graph.out_degree(node) > 1)
        else 1.0
        for node in graph
    }
    adjacency = {
        node: [(target, weights[node] * weights[target]) for target in graph.successors(node)]
        for node in graph
    }
    totals = []
    for source in graph:
        strengths = {source: 1.0}
        tickets = count()
        pending = [(-1.0, next(tickets), source)]
        while pending:
            negative_strength, _, node = heappop(pending)
            strength = -negative_strength
            if strength < strengths[node]:
                continue
            for target, edge_weight in adjacency[node]:
                candidate = strength * edge_weight
                if candidate > strengths.get(target, 0.0):
                    strengths[target] = candidate
                    heappush(pending, (-candidate, next(tickets), target))
        totals.append(
            fsum((strength for target, strength in strengths.items() if target != source))
        )
    return 1 - fsum(totals) / (node_count * (node_count - 1))


def prepare_path_structure_features(summary):
    """Three model features using the pasted document's set definitions."""
    graph = summary.graph
    connectors = {node for node in graph if graph.in_degree(node) > 1 or graph.out_degree(node) > 1}
    and_splits = {t for t in summary.transitions if graph.out_degree(t) > 1}
    and_joins = {t for t in summary.transitions if graph.in_degree(t) > 1}
    return {
        "cross_connectivity": lambda: cross_connectivity(summary),
        "sequentiality": lambda: (
            1
            - ratio_or_nan(
                sum(
                    (
                        frequency
                        for (source, target), frequency in summary.arc_frequencies.items()
                        if source not in connectors and target not in connectors
                    )
                ),
                summary.n_arcs,
            )
        ),
        "empty_sequence_flows": lambda: sum(
            (
                set(graph.predecessors(p)) <= and_splits and set(graph.successors(p)) <= and_joins
                for p in summary.places
            )
        ),
    }


def prepare_features(summary):
    p, t, graph = (summary.places, summary.transitions, summary.graph)
    incoming, outgoing = (summary.incoming, summary.outgoing)
    visible = sum((node.label is not None for node in t))
    cyclic = [
        c
        for c in nx.strongly_connected_components(graph)
        if len(c) > 1 or any((graph.has_edge(node, node) for node in c))
    ]
    return {
        # Size and markings
        "model_places": lambda: len(p),
        "model_transitions": lambda: len(t),
        "model_silent_transitions": lambda: len(t) - visible,
        "model_unique_activity_labels": lambda: len(summary.labels),
        "model_arcs": lambda: summary.n_arcs,
        "model_source_places": lambda: sum((incoming[node] == 0 for node in p)),
        "model_sink_places": lambda: sum((outgoing[node] == 0 for node in p)),
        "model_initial_tokens": lambda: int(sum(summary.initial_marking.values())),
        "model_final_tokens": lambda: int(sum(summary.final_marking.values())),
        # Branching and synchronization
        "model_place_splits": lambda: sum((outgoing[node] > 1 for node in p)),
        "model_place_joins": lambda: sum((incoming[node] > 1 for node in p)),
        "model_transition_splits": lambda: sum((outgoing[node] > 1 for node in t)),
        "model_transition_joins": lambda: sum((incoming[node] > 1 for node in t)),
        # Connectivity, degrees and cycles
        "model_weak_components": lambda: nx.number_weakly_connected_components(graph),
        "model_in_degree_std": lambda: value_stats((incoming[node] for node in graph))["std"],
        "model_in_degree_max": lambda: max(incoming.values(), default=0),
        "model_out_degree_std": lambda: value_stats((outgoing[node] for node in graph))["std"],
        "model_out_degree_max": lambda: max(outgoing.values(), default=0),
        "model_cyclic_components": lambda: len(cyclic),
        "model_cyclic_node_fraction": lambda: ratio(sum(map(len, cyclic)), len(graph)),
        "model_silent_transition_fraction": lambda: ratio(len(t) - visible, len(t)),
        "model_duplicate_visible_label_fraction": lambda: ratio(
            visible - len(summary.labels), visible
        ),
        **prepare_complexity_features(summary),
        **prepare_path_structure_features(summary),
    }


def extract_process_model_features(net, initial_marking, final_marking):
    return features_from_summary(summarize_model(net, initial_marking, final_marking))


def complexity_features(summary):
    return {name: compute() for name, compute in prepare_complexity_features(summary).items()}


def path_structure_features(summary):
    return {name: compute() for name, compute in prepare_path_structure_features(summary).items()}


def features_from_summary(summary):
    return {name: compute() for name, compute in prepare_features(summary).items()}


# Simulation-based model features
def prepare_model_features(result):
    summary = result.summary
    return {
        "playout_variant_diversity": lambda: ratio_or_nan(
            len(summary.completed_variants), summary.n_completed
        ),
        "sim_completion_share": lambda: ratio_or_nan(summary.n_completed, len(result.runs)),
        "sim_unobserved_visible_transition_share": lambda: unobserved_visible_share(result),
    }


def extract_simulation_model_features(result):
    return {name: compute() for name, compute in prepare_model_features(result).items()}


def unobserved_visible_share(result):
    visible_ids = {name for name, label in result.transition_labels if label is not None}
    return ratio_or_nan(len(visible_ids - result.summary.fired_transition_ids), len(visible_ids))
