"""20 log–model features covering structure (11) and simulated behavior (9).

For structural matching, paths stop at the first visible transition; token enabling and concurrency
interleavings are intentionally ignored, as specified by the catalog.
"""

from collections import Counter

from ..features.log import LogSummary, summarize_log
from ..features.model import summarize_model
from ..utils.relations import (
    eventually_follows_pairs,
    footprint_relation,
    parallel_pairs,
)
from ..utils.statistics import ratio, ratio_or_nan, wasserstein_from_histograms


def first_visible_labels(model, seeds, reverse=False):
    graph = model.graph
    neighbors = graph.predecessors if reverse else graph.successors
    pending, visited, labels = (list(seeds), set(), set())
    while pending:
        node = pending.pop()
        if node in visited:
            continue
        visited.add(node)
        if node in model.transitions and node.label is not None:
            labels.add(node.label)
            continue
        pending.extend(neighbors(node))
    return labels


def structural_relations(model):
    pairs = set()
    for transition in model.transitions:
        if transition.label is not None:
            pairs.update(
                (
                    (transition.label, label)
                    for label in first_visible_labels(model, model.graph.successors(transition))
                )
            )
    starts = first_visible_labels(
        model, (p for p, count in model.initial_marking.items() if count > 0)
    )
    ends = first_visible_labels(
        model, (p for p, count in model.final_marking.items() if count > 0), reverse=True
    )
    return (pairs, starts, ends)


def prepare_features(log, model):
    labels = model.labels
    shared = log.activities.keys() & labels
    pairs, starts, ends = structural_relations(model)
    shared_pairs = log.dfg.keys() & pairs
    return {
        # Activity matching
        "match_activity_log_coverage": lambda: ratio(len(shared), len(log.activities)),
        "match_activity_model_coverage": lambda: ratio(len(shared), len(labels)),
        "match_missing_log_event_fraction": lambda: ratio(
            sum((count for a, count in log.activities.items() if a not in labels)), log.n_events
        ),
        # Directly-follows coverage
        "match_structural_dfg_log_coverage": lambda: ratio(len(shared_pairs), len(log.dfg)),
        "match_structural_dfg_model_coverage": lambda: ratio(len(shared_pairs), len(pairs)),
        "match_structural_dfg_weighted_log_coverage": lambda: ratio(
            sum((log.dfg[pair] for pair in shared_pairs)), sum(log.dfg.values())
        ),
        # Start and end labels
        "match_structural_start_weighted_log_coverage": lambda: ratio(
            sum((count for a, count in log.starts.items() if a in starts)), sum(log.starts.values())
        ),
        "match_structural_start_extra_label_fraction": lambda: ratio(
            len(starts - log.starts.keys()), len(starts)
        ),
        "match_structural_end_weighted_log_coverage": lambda: ratio(
            sum((count for a, count in log.ends.items() if a in ends)), sum(log.ends.values())
        ),
        "match_structural_end_extra_label_fraction": lambda: ratio(
            len(ends - log.ends.keys()), len(ends)
        ),
        "traces_with_unmodelled_act_share": lambda: ratio(
            sum(
                (
                    count
                    for variant, count in log.variants.items()
                    if any((a not in labels for a in variant))
                )
            ),
            log.n_traces,
        ),
    }


def extract_log_model_features(
    traces, net, initial_marking, final_marking, activity_key="concept:name"
):
    return features_from_summaries(
        summarize_log(traces, activity_key), summarize_model(net, initial_marking, final_marking)
    )


def features_from_summaries(log, model):
    return {name: compute() for name, compute in prepare_features(log, model).items()}


# Simulation-based matching features
def prepare_trace_length_features(log, result):
    """Frequency-weighted length matching against completed visible runs only."""
    completed = result.summary.completed_variants
    lengths = Counter()
    for variant, frequency in completed.items():
        lengths[len(variant)] += frequency
    mean_log = ratio_or_nan(log.n_events, log.n_traces)
    return {
        "match_sim_mean_trace_length_ratio": lambda: ratio_or_nan(
            ratio_or_nan(
                sum((length * count for length, count in lengths.items())),
                result.summary.n_completed,
            ),
            mean_log,
        ),
        "match_sim_trace_length_wasserstein_normalized": lambda: ratio_or_nan(
            wasserstein_from_histograms(log.lengths, lengths), mean_log
        ),
    }


def prepare_matching_features(log, result):
    summary = result.summary
    log_dfg, simulated_dfg = (set(log.dfg), set(summary.dfg))
    common_dfg = log_dfg & simulated_dfg
    return {
        # Simulated behavior and observed relations
        "df_coverage_by_model_sim": lambda: ratio_or_nan(len(common_dfg), len(log_dfg)),
        "df_coverage_weighted_sim": lambda: ratio_or_nan(
            sum((log.dfg[pair] for pair in common_dfg)), sum(log.dfg.values())
        ),
        "model_df_unseen_ratio_sim": lambda: ratio_or_nan(
            len(simulated_dfg - log_dfg), len(simulated_dfg)
        ),
        "footprint_cell_agreement": lambda: footprint_agreement(
            log_dfg, simulated_dfg, log.activities, result.transition_labels
        ),
        "parallel_relation_jaccard": lambda: parallel_jaccard(log_dfg, simulated_dfg),
        "ef_coverage_by_model_sim": lambda: ef_coverage(log.variants, summary.eventually_follows),
        "playout_variant_hit_rate": lambda: ratio_or_nan(
            len(summary.completed_variants.keys() & log.variants.keys()),
            len(summary.completed_variants),
        ),
        **prepare_trace_length_features(log, result),
    }


def extract_simulation_log_model_features(traces, result, activity_key="concept:name"):
    log = traces if isinstance(traces, LogSummary) else summarize_log(traces, activity_key)
    return simulation_log_model_features_from_summary(log, result)


def completed_trace_length_features(log, result):
    return {name: compute() for name, compute in prepare_trace_length_features(log, result).items()}


def simulation_log_model_features_from_summary(log, result):
    return {name: compute() for name, compute in prepare_matching_features(log, result).items()}


def ef_coverage(variants, simulated):
    observed = eventually_follows_pairs(variants)
    return ratio_or_nan(len(observed & simulated), len(observed))


def parallel_jaccard(observed, simulated):
    left, right = parallel_pairs(observed), parallel_pairs(simulated)
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def footprint_agreement(observed, simulated, log_activities, transition_labels):
    universe = log_activities.keys() | {
        label for _, label in transition_labels if label is not None
    }
    candidates = observed | simulated
    candidates |= {(b, a) for a, b in candidates}
    disagreements = sum(
        footprint_relation(observed, a, b) != footprint_relation(simulated, a, b)
        for a, b in candidates
    )
    return 1 - ratio_or_nan(disagreements, len(universe) ** 2)
