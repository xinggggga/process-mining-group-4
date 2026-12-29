"""The 41 selected event-log features; event order is input order."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import combinations, groupby

import networkx as nx

from ..utils.statistics import (
    bias_corrected_completeness,
    entropy,
    histogram_statistic,
    ratio,
    ratio_or_nan,
    value_statistic,
    variant_coverage,
)


@dataclass
class LogSummary:
    """Reusable counts shared by log features and log-model matching."""

    n_traces: int = 0
    n_events: int = 0
    variants: Counter = field(default_factory=Counter)
    activities: Counter = field(default_factory=Counter)
    starts: Counter = field(default_factory=Counter)
    ends: Counter = field(default_factory=Counter)
    dfg: Counter = field(default_factory=Counter)
    lengths: Counter = field(default_factory=Counter)
    distinct: Counter = field(default_factory=Counter)
    loops: Counter = field(default_factory=Counter)
    empty_traces: int = 0


def summarize_log(traces, activity_key="concept:name"):
    """Consume sequences of string labels or PM4Py event mappings once.

    Empty traces are counted. Missing/non-string activity labels are errors;
    timestamps are not used to reorder events. DataFrames should be converted
    to traces first, with their desired case grouping and event ordering.
    """
    summary = LogSummary()
    for trace in traces:
        if isinstance(trace, (str, bytes, Mapping)):
            raise ValueError("Each trace must be an iterable of events or labels")
        sequence = []
        for event in trace:
            label = event.get(activity_key) if isinstance(event, Mapping) else event
            if not isinstance(label, str):
                raise ValueError(f"Every event requires a string activity label ({activity_key})")
            sequence.append(label)
        sequence = tuple(sequence)
        summary.n_traces += 1
        summary.n_events += len(sequence)
        summary.variants[sequence] += 1
        summary.activities.update(sequence)
        summary.dfg.update(zip(sequence, sequence[1:]))
        summary.lengths[len(sequence)] += 1
        summary.distinct[len(set(sequence))] += 1
        loops = sum((sum((1 for _ in run)) >= 2 for _, run in groupby(sequence)))
        summary.loops[loops] += 1
        if sequence:
            summary.starts[sequence[0]] += 1
            summary.ends[sequence[-1]] += 1
        else:
            summary.empty_traces += 1
    return summary


def interleaving_pair_ratio(variants):
    """Existential eventually-follows evidence over unordered distinct pairs.

    First/last positions give both directions without enumerating all event
    position pairs. A single ABA variant supplies both A-before-B and B-before-A.
    Repeated variants do not change existence evidence.
    """
    evidence = {}
    for variant in variants:
        first, last = ({}, {})
        for position, activity in enumerate(variant):
            first.setdefault(activity, position)
            last[activity] = position
        for a, b in combinations(sorted(first), 2):
            directions = int(first[a] < last[b]) | int(first[b] < last[a]) << 1
            evidence[a, b] = evidence.get((a, b), 0) | directions
    return ratio_or_nan(sum((directions == 3 for directions in evidence.values())), len(evidence))


def prepare_features(summary):
    n, events = (summary.n_traces, summary.n_events)
    frequencies = list(summary.variants.values())
    graph = nx.DiGraph()
    start, end = (object(), object())
    graph.add_nodes_from([start, end])
    graph.add_nodes_from(summary.activities)
    graph.add_edges_from(summary.dfg)
    graph.add_edges_from(((start, label) for label in summary.starts))
    graph.add_edges_from(((label, end) for label in summary.ends))
    if summary.empty_traces:
        graph.add_edge(start, end)
    node_count = len(graph)
    sequential_nodes = {
        node for node in graph if graph.in_degree(node) < 2 and graph.out_degree(node) < 2
    }
    features = {
        # Log size and variant ratio
        "n_traces": lambda: n,
        "n_events": lambda: events,
        "ratio_variants_per_number_of_traces": lambda: ratio(len(frequencies), n),
        **{
            f"trace_len_{key}": lambda key=key: histogram_statistic(summary.lengths, key)
            for key in ("min", "max", "median", "iqr", "skewness")
        },
        "trace_len_coefficient_variation": lambda: histogram_statistic(summary.lengths, "cv"),
        # Variant frequencies
        "ratio_most_common_variant": lambda: ratio(max(frequencies, default=0), n),
        "rel_coverage_variants": lambda: relative_variant_coverage(frequencies, n),
        "skewness_variant_occurrence": lambda: value_statistic(frequencies, "skewness"),
        # Activities and boundary labels
        "n_unique_activities": lambda: len(summary.activities),
        "activities_std": lambda: value_statistic(summary.activities.values(), "std"),
        "activities_skewness": lambda: value_statistic(summary.activities.values(), "skewness"),
        "n_unique_start_activities": lambda: len(summary.starts),
        "start_activities_std": lambda: value_statistic(summary.starts.values(), "std"),
        "n_unique_end_activities": lambda: len(summary.ends),
        "end_activities_std": lambda: value_statistic(summary.ends.values(), "std"),
        # Entropy and activity density
        "eventropy_trace": lambda: entropy(frequencies),
        "distinct_activities_max": lambda: histogram_statistic(summary.distinct, "max"),
        "distinct_activities_std": lambda: histogram_statistic(summary.distinct, "std"),
        "event_density": lambda: ratio(
            sum((x * count for x, count in summary.distinct.items())), events
        ),
        # Loops
        "avg_traces_with_loop": lambda: ratio(n - summary.loops[0], n),
        "avg_loops_per_trace": lambda: ratio(
            sum((x * count for x, count in summary.loops.items())), n
        ),
        "max_loops_per_trace": lambda: max(summary.loops, default=0),
        # Directly-follows graph
        "number_of_successions": lambda: len(summary.dfg),
        "max_node_degree_dfg": lambda: max(dict(graph.degree()).values(), default=0),
        "density_dfg": lambda: ratio(
            sum((source != target for source, target in graph.edges)), node_count * (node_count - 1)
        ),
        "cyclicity_dfg": lambda: ratio(
            sum(
                (
                    len(component)
                    for component in nx.strongly_connected_components(graph)
                    if len(component) > 1
                )
            ),
            node_count,
        ),
        "sequentiality_ratio_dfg": lambda: ratio(
            sum(
                (
                    source in sequential_nodes and target in sequential_nodes
                    for source, target in graph.edges
                )
            ),
            node_count,
        ),
        "separability_ratio_dfg": lambda: ratio(
            len(list(nx.articulation_points(graph.to_undirected()))), len(graph)
        ),
        # Activity and edge distributions
        "log_activity_entropy_normalized": lambda: entropy(
            summary.activities.values(), normalized=True
        ),
        "log_dfg_entropy_normalized": lambda: entropy(summary.dfg.values(), normalized=True),
        "log_top_activity_event_fraction": lambda: ratio(
            max(summary.activities.values(), default=0), events
        ),
        "df_singleton_share": lambda: ratio(
            sum((count == 1 for count in summary.dfg.values())), len(summary.dfg)
        ),
        "log_parallel_pair_ratio": lambda: ratio(
            sum(((b, a) in summary.dfg for a, b in summary.dfg)), len(summary.activities) ** 2
        ),
    }
    features.update(
        {
            # Coverage and completeness
            "variant_completeness": lambda: bias_corrected_completeness(frequencies),
            "variant_coverage": lambda: variant_coverage(frequencies),
            "df_completeness": lambda: bias_corrected_completeness(summary.dfg.values()),
            "log_interleaving_pair_ratio": lambda: interleaving_pair_ratio(summary.variants),
        }
    )
    return features


def extract_event_log_features(traces, activity_key="concept:name"):
    return features_from_summary(summarize_log(traces, activity_key))


def features_from_summary(summary):
    return {name: compute() for name, compute in prepare_features(summary).items()}


def relative_variant_coverage(frequencies, n):
    covered = 0
    for count, frequency in enumerate(sorted(frequencies, reverse=True), 1):
        covered += frequency
        if covered * 5 >= n * 4:
            return ratio(count, len(frequencies))
    return 0.0
