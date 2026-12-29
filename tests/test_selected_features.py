"""Hand-calculated catalog examples and integration checks for the selected 98."""

import csv
import json
from math import isnan, log2, sqrt

import pytest
from pm4py.objects.log.obj import Event, EventLog, Trace
from pm4py.objects.petri_net.obj import Marking, PetriNet
from pm4py.objects.petri_net.utils.petri_utils import add_arc_from_to

from feature_extraction import (
    EVENT_LOG_FEATURES, PROCESS_MODEL_FEATURES, LOG_MODEL_FEATURES,
    FEATURE_DEFINITIONS, FEATURE_NAMES, extract_all_features,
    STRUCTURAL_PROCESS_MODEL_FEATURES, STRUCTURAL_LOG_MODEL_FEATURES,
    extract_event_log_features, extract_process_model_features,
    extract_log_model_features, summarize_log, summarize_model,
)
from feature_extraction.features.log_model import structural_relations
from feature_extraction.utils.statistics import distribution_stats


def make_net(labels, edges, initial, final, extra_places=()):
    net = PetriNet('example')
    place_names = set(initial) | set(final) | set(extra_places)
    place_names.update(n for edge in edges for n in edge if n not in labels)
    nodes = {name: PetriNet.Place(name) for name in place_names}
    net.places.update(nodes.values())
    for name, label in labels.items():
        nodes[name] = PetriNet.Transition(name, label)
        net.transitions.add(nodes[name])
    for source, target in edges:
        add_arc_from_to(nodes[source], nodes[target], net)
    return (net, Marking({nodes[p]: c for p, c in initial.items()}),
            Marking({nodes[p]: c for p, c in final.items()}))


def chain():
    return make_net({'a': 'A', 'b': 'B'},
                    [('p0', 'a'), ('a', 'p1'), ('p1', 'b'), ('b', 'p2')],
                    {'p0': 2}, {'p2': 3})


def test_exact_98_schema_and_single_pass():
    net, im, fm = chain()
    class Once:
        def __init__(self):
            self.used = False
        def __iter__(self):
            assert not self.used
            self.used = True
            yield ['A', 'B']
    features = extract_all_features(Once(), net, im, fm)
    assert tuple(features) == FEATURE_NAMES
    assert len(set(FEATURE_NAMES)) == 98
    assert tuple(map(len, (EVENT_LOG_FEATURES, PROCESS_MODEL_FEATURES, LOG_MODEL_FEATURES))) == (41, 37, 20)
    assert set(FEATURE_DEFINITIONS) == set(features)
    assert all(value['formula'] and value['source_paper'] for value in FEATURE_DEFINITIONS.values())
    assert set(extract_event_log_features([['A', 'B']])) == set(EVENT_LOG_FEATURES)
    assert set(extract_process_model_features(net, im, fm)) == set(STRUCTURAL_PROCESS_MODEL_FEATURES)
    assert set(extract_log_model_features([['A', 'B']], net, im, fm)) == set(STRUCTURAL_LOG_MODEL_FEATURES)
    assert isnan(features['variant_coverage'])
    json.dumps({k: None if isinstance(v, float) and isnan(v) else v for k, v in features.items()}, allow_nan=False)


def test_log_hand_calculated_full_distribution():
    f = extract_event_log_features([list('AAABBA'), list('AB'), ['C'], []])
    expected = {
        'n_traces': 4, 'n_events': 9, 'ratio_variants_per_number_of_traces': 1,
        'trace_len_min': 0, 'trace_len_max': 6, 'trace_len_median': 1.5,
        'trace_len_iqr': 2.25, 'trace_len_skewness': 630 / (83 * sqrt(83)),
        'trace_len_coefficient_variation': sqrt(83) / 9,
        'ratio_most_common_variant': .25, 'rel_coverage_variants': 1,
        'skewness_variant_occurrence': None, 'n_unique_activities': 3,
        'activities_std': sqrt(8/3), 'activities_skewness': 0,
        'n_unique_start_activities': 2, 'start_activities_std': .5,
        'n_unique_end_activities': 3, 'end_activities_std': 0,
        'eventropy_trace': 2, 'distinct_activities_max': 2,
        'distinct_activities_std': sqrt(11) / 4, 'event_density': 5/9,
        'avg_traces_with_loop': .25, 'avg_loops_per_trace': .5,
        'max_loops_per_trace': 2, 'number_of_successions': 4,
        'max_node_degree_dfg': 6, 'separability_ratio_dfg': 0,
        'density_dfg': .4, 'cyclicity_dfg': .4, 'sequentiality_ratio_dfg': 0,
        'log_activity_entropy_normalized': -sum(p * log2(p) for p in (5/9, 3/9, 1/9)) / log2(3),
        'log_dfg_entropy_normalized': -sum(p * log2(p) for p in (1/3, 1/3, 1/6, 1/6)) / 2,
        'log_top_activity_event_fraction': 5/9,
        'df_singleton_share': .5, 'log_parallel_pair_ratio': 4/9,
        'variant_completeness': .4, 'variant_coverage': 0,
        'df_completeness': pytest.approx(12/13), 'log_interleaving_pair_ratio': 1,
    }
    for name, value in expected.items():
        if value is None:
            assert f[name] is None
        else:
            assert f[name] == pytest.approx(value), name


def test_coverage_threshold_variant_skewness_and_loop_definition():
    f = extract_event_log_features([['A']] * 8 + [['B']] + [['C']])
    assert f['rel_coverage_variants'] == pytest.approx(1/3)
    assert f['ratio_most_common_variant'] == .8
    assert f['skewness_variant_occurrence'] == pytest.approx(1/sqrt(2))
    f = extract_event_log_features([list('ABA'), list('AAAA'), list('AABBAA')])
    assert f['avg_traces_with_loop'] == pytest.approx(2/3)
    assert f['avg_loops_per_trace'] == pytest.approx(4/3)
    assert f['max_loops_per_trace'] == 3


def test_dfg_boundaries_isolates_and_label_collisions():
    f = extract_event_log_features([['A', 'B']])
    assert f['number_of_successions'] == 1
    assert f['max_node_degree_dfg'] == 2
    assert f['separability_ratio_dfg'] == .5
    f = extract_event_log_features([['START', 'END']])
    assert f['separability_ratio_dfg'] == .5
    f = extract_event_log_features([['A'], ['B']])
    assert f['number_of_successions'] == 0
    assert f['max_node_degree_dfg'] == 2
    assert f['log_dfg_entropy_normalized'] == 0
    assert f['separability_ratio_dfg'] == 0
    # An empty trace adds a boundary bypass, removing the only articulation.
    assert extract_event_log_features([['A']])['separability_ratio_dfg'] == pytest.approx(1/3)
    assert extract_event_log_features([['A'], []])['separability_ratio_dfg'] == 0


def test_empty_logs_empty_traces_and_constant_skewness():
    f = extract_event_log_features([])
    assert f['trace_len_min'] is None
    assert f['trace_len_coefficient_variation'] is None
    assert f['distinct_activities_std'] is None
    assert f['activities_std'] is None
    assert f['rel_coverage_variants'] == f['eventropy_trace'] == f['max_loops_per_trace'] == 0
    f = extract_event_log_features([[], []])
    assert f['n_traces'] == 2 and f['n_events'] == 0
    assert f['ratio_variants_per_number_of_traces'] == .5
    assert f['trace_len_min'] == f['trace_len_coefficient_variation'] == 0
    assert f['trace_len_skewness'] is None
    assert f['start_activities_std'] is None
    assert f['max_node_degree_dfg'] == 1
    json.dumps({k: None if isinstance(v, float) and isnan(v) else v for k, v in f.items()}, allow_nan=False)


def test_pm4py_log_and_custom_activity_key():
    log = EventLog([Trace([Event({'act': 'B'}), Event({'act': 'A'})]), Trace()])
    assert summarize_log(log, 'act').dfg == {('B', 'A'): 1}
    with pytest.raises(ValueError, match='string activity'):
        extract_event_log_features(log)
    for traces in [[['A', None]], ['ABC'], [[{'concept:name': 1}]]]:
        with pytest.raises(ValueError):
            extract_event_log_features(traces)


def test_model_chain_all_34_features():
    net, im, fm = chain()
    f = extract_process_model_features(net, im, fm)
    assert f == {
        'model_places': 3, 'model_transitions': 2, 'model_silent_transitions': 0,
        'model_unique_activity_labels': 2, 'model_arcs': 4,
        'model_source_places': 1, 'model_sink_places': 1,
        'model_initial_tokens': 2, 'model_final_tokens': 3,
        'model_place_splits': 0, 'model_place_joins': 0,
        'model_transition_splits': 0, 'model_transition_joins': 0,
        'model_weak_components': 1, 'model_in_degree_std': pytest.approx(.4),
        'model_in_degree_max': 1, 'model_out_degree_std': pytest.approx(.4),
        'model_out_degree_max': 1, 'model_cyclic_components': 0,
        'model_cyclic_node_fraction': 0, 'model_silent_transition_fraction': 0,
        'model_duplicate_visible_label_fraction': 0,
        'connector_mismatch': 0, 'connector_heterogeneity': 0,
        'token_split': 0, 'control_flow_complexity': 0, 'separability': 0,
        'avg_connector_degree': 0, 'non_free_choice_share': 0,
        'flower_score': 0, 'skippable_visible_ratio': 0,
        'cross_connectivity': .5, 'sequentiality': 0, 'empty_sequence_flows': 0,
    }


def test_model_cycles_branches_duplicates_and_empty_visible_labels():
    net, im, fm = make_net(
        {'a': 'A', 'a2': 'A', 'tau': None, 'empty': '', 'word': 'tau'},
        [('p0', 'a'), ('p0', 'a2'), ('a', 'p1'), ('a2', 'p1'),
         ('p1', 'tau'), ('tau', 'p1'), ('tau', 'p2'),
         ('p2', 'empty'), ('p1', 'empty'), ('empty', 'p3'),
         ('p3', 'word'), ('word', 'p4')], {'p0': 1}, {'p4': 1}, ['isolated'])
    f = extract_process_model_features(net, im, fm)
    assert f['model_places'] == 6
    assert f['model_weak_components'] == 2
    assert f['model_source_places'] == f['model_sink_places'] == 2
    assert f['model_place_splits'] == 2
    assert f['model_place_joins'] == 1
    assert f['model_transition_splits'] == f['model_transition_joins'] == 1
    assert f['model_cyclic_components'] == 1
    assert f['model_cyclic_node_fraction'] == pytest.approx(2/11)
    assert f['model_silent_transition_fraction'] == .2
    assert f['model_unique_activity_labels'] == 3
    assert f['model_duplicate_visible_label_fraction'] == .25


def test_model_parallel_arcs_weights_and_marking_validation():
    net, im, fm = chain()
    arc = next(iter(net.arcs))
    add_arc_from_to(arc.source, arc.target, net, weight=7)
    f = extract_process_model_features(net, im, fm)
    assert f['model_arcs'] == 5
    assert f['model_in_degree_max'] == f['model_out_degree_max'] == 2
    for bad in [None, {next(iter(net.places)): -1}, {next(iter(net.places)): 1.5}, {PetriNet.Place('other'): 1}]:
        with pytest.raises(ValueError, match='marking|Marking'):
            extract_process_model_features(net, bad, fm)
    # Arc endpoints must belong to this net and respect its bipartition.
    a = next(iter(net.transitions))
    net.arcs.add(PetriNet.Arc(PetriNet.Place('foreign'), a))
    with pytest.raises(ValueError, match='Every arc'):
        extract_process_model_features(net, im, fm)


def test_empty_model_and_zero_match_denominators():
    net = PetriNet('empty')
    f = extract_process_model_features(net, {}, {})
    assert f['model_in_degree_std'] is None
    assert f['model_weak_components'] == 0
    assert all(v in (None, 0) or (isinstance(v, float) and isnan(v)) for v in f.values())
    assert all(v == 0 for v in extract_log_model_features([], net, {}, {}).values())


def test_matching_weighted_counts_and_extra_boundary_labels():
    net, im, fm = make_net({'a': 'A', 'b': 'B', 'd': 'D'},
                          [('p0', 'a'), ('a', 'p1'), ('p1', 'b'), ('b', 'p2'),
                           ('p0', 'd'), ('d', 'p2')], {'p0': 1}, {'p2': 1})
    traces = [['A', 'B'], ['A', 'B'], ['A', 'C'], ['C']]
    f = extract_log_model_features(traces, net, im, fm)
    assert f == {
        'match_activity_log_coverage': pytest.approx(2/3),
        'match_activity_model_coverage': pytest.approx(2/3),
        'match_missing_log_event_fraction': pytest.approx(2/7),
        'match_structural_dfg_log_coverage': .5,
        'match_structural_dfg_model_coverage': 1,
        'match_structural_dfg_weighted_log_coverage': pytest.approx(2/3),
        'match_structural_start_weighted_log_coverage': .75,
        'match_structural_start_extra_label_fraction': .5,
        'match_structural_end_weighted_log_coverage': .5,
        'match_structural_end_extra_label_fraction': .5,
        'traces_with_unmodelled_act_share': .5,
    }


def test_matching_tau_cycles_stop_at_first_visible_and_positive_markings():
    net, im, fm = make_net({'x': None, 'a': 'A', 'y': None, 'b': 'B', 'z': None, 'd': 'D'},
                          [('p0', 'x'), ('x', 'p1'), ('p1', 'a'), ('a', 'p2'),
                           ('p2', 'y'), ('y', 'p2'), ('y', 'p3'), ('p3', 'b'),
                           ('b', 'p4'), ('p4', 'z'), ('z', 'p5'),
                           ('q0', 'd'), ('d', 'q1')],
                          {'p0': 1, 'q0': 0}, {'p5': 1, 'q1': 0})
    pairs, starts, ends = structural_relations(summarize_model(net, im, fm))
    assert pairs == {('A', 'B')}
    assert starts == {'A'} and ends == {'B'}
    f = extract_log_model_features([['A', 'B']], net, im, fm)
    assert f['match_activity_model_coverage'] == pytest.approx(2/3)
    assert f['match_structural_dfg_log_coverage'] == 1
    assert f['match_structural_start_extra_label_fraction'] == 0
    assert f['match_structural_end_weighted_log_coverage'] == 1
    assert structural_relations(summarize_model(net, {}, {}))[1:] == (set(), set())


def test_matching_visible_return_cycle_and_duplicate_labels():
    net, im, fm = make_net({'a': 'A', 'a2': 'A'},
                          [('p', 'a'), ('a', 'p'), ('p', 'a2'), ('a2', 'p')],
                          {'p': 1}, {'p': 1})
    assert structural_relations(summarize_model(net, im, fm)) == ({('A', 'A')}, {'A'}, {'A'})
    f = extract_log_model_features([['A', 'A']], net, im, fm)
    assert f['match_structural_dfg_model_coverage'] == 1


def test_histogram_quantiles_against_expanded_reference():
    import numpy as np
    from collections import Counter
    for values in [[0], [1, 2], [0, 0, 0, 2, 4], list(range(10))]:
        f = distribution_stats(Counter(values))
        assert f['median'] == pytest.approx(np.median(values))
        assert f['iqr'] == pytest.approx(np.quantile(values, .75) - np.quantile(values, .25))
        assert f['std'] == pytest.approx(np.std(values))


def test_cli_xes_pnml_json_csv_and_subgroups(tmp_path):
    from feature_extraction.__main__ import main
    from pm4py.objects.petri_net.exporter import exporter
    net, im, fm = chain()
    pnml, xes = tmp_path / 'model.pnml', tmp_path / 'log.xes'
    exporter.apply(net, im, str(pnml), final_marking=fm)
    xes.write_text('<log><trace><event><string key="act" value="A"/></event>'
                   '<event><string key="act" value="B"/></event></trace></log>')
    output = tmp_path / 'nested' / 'features.json'
    args = ['--xes', str(xes), '--pnml', str(pnml), '--activity-key', 'act']
    f = main(args + ['--output', str(output)])
    assert len(f) == 98
    assert json.loads(output.read_text())['features'] == {
        k: None if isinstance(v, float) and isnan(v) else v for k, v in f.items()}
    assert json.loads(output.read_text())['features']['variant_coverage'] is None
    assert f['model_initial_tokens'] == 2 and f['model_final_tokens'] == 3
    output = tmp_path / 'features.csv'
    main(args + ['--output', str(output)])
    with output.open(newline='') as stream:
        reader = csv.DictReader(stream)
        assert tuple(reader.fieldnames) == FEATURE_NAMES
        row, = list(reader)
    assert row['n_traces'] == '1'
    assert row['trace_len_skewness'] == ''
    assert row['variant_coverage'] == ''
    assert len(main(['--xes', str(xes), '--activity-key', 'act'])) == 41
    assert len(main(['--pnml', str(pnml)])) == 37
    with pytest.raises(SystemExit):
        main([])
    with pytest.raises(SystemExit):
        main(args + ['--output', str(xes)])


@pytest.mark.parametrize('traces,density,cyclicity,sequentiality', [
    ([], 0, 0, 0),
    ([[]], 1/2, 0, 1/2),
    ([['A']], 1/3, 0, 2/3),
    ([list('AA')], 1/3, 0, 0),
    ([list('AB')], 1/4, 0, 3/4),
    ([list('ABC')], 1/5, 0, 4/5),
    ([list('ABA')], 1/3, 1/2, 0),
    ([list('AB'), list('AC')], 1/4, 0, 0),
    ([list('AB'), list('CD')], 1/5, 0, 1/3),
    ([list('AA'), list('AB'), list('BA'), list('BB')], 1/2, 1/2, 0),
])
def test_added_dfg_metrics_hand_calculated(traces, density, cyclicity, sequentiality):
    features = extract_event_log_features(traces)
    assert features['density_dfg'] == pytest.approx(density)
    assert features['cyclicity_dfg'] == pytest.approx(cyclicity)
    assert features['sequentiality_ratio_dfg'] == pytest.approx(sequentiality)


def test_density_excludes_loops_without_changing_other_graph_features():
    simple = extract_event_log_features([list('AB')])
    repeated = extract_event_log_features([list('AAB')])
    assert repeated['density_dfg'] == simple['density_dfg'] == .25
    assert simple['sequentiality_ratio_dfg'] == .75
    assert repeated['sequentiality_ratio_dfg'] == .25
    assert repeated['max_node_degree_dfg'] == 4
    assert repeated['number_of_successions'] == 2
    for name in ('density_dfg', 'cyclicity_dfg', 'sequentiality_ratio_dfg'):
        assert extract_event_log_features([list('AB')] * 10)[name] == simple[name]
    definition = FEATURE_DEFINITIONS['density_dfg']
    assert 'definition_override' in definition
    assert definition['catalog_formula'] == 'm / (n * (n-1))'


@pytest.mark.parametrize('traces,singleton,parallel', [
    ([], 0, 0),
    ([[], ['A']], 0, 0),
    ([list('AB')], 1, 0),
    ([list('AB')] * 3, 0, 0),
    ([list('ABA')], 1, 1/2),
    ([list('AB'), list('BA'), ['C']], 1, 2/9),
    ([list('AA')], 1, 1),
    ([list('AAA')], 0, 1),
    ([list('AB'), list('AB'), list('BA'), list('AC')], 2/3, 2/9),
])
def test_project_log_features(traces, singleton, parallel):
    features = extract_event_log_features(traces)
    assert features['df_singleton_share'] == pytest.approx(singleton)
    assert features['log_parallel_pair_ratio'] == pytest.approx(parallel)


def test_connector_metrics_balanced_xor_and_parallel_branches():
    net, im, fm = make_net(
        {'a': 'A', 'b': 'B', 'fork': None, 'join': None},
        [('p0', 'a'), ('p0', 'b'), ('a', 'p1'), ('b', 'p1'),
         ('p1', 'fork'), ('fork', 'p2'), ('fork', 'p3'),
         ('p2', 'join'), ('p3', 'join'), ('join', 'p4')],
        {'p0': 1}, {'p4': 1})
    features = extract_process_model_features(net, im, fm)
    assert features['connector_mismatch'] == 0
    assert features['connector_heterogeneity'] == 1
    assert features['token_split'] == 1
    assert features['control_flow_complexity'] == 3
    assert features['separability'] == pytest.approx(4/7)
    assert features['avg_connector_degree'] == pytest.approx(11/4)
    assert features['non_free_choice_share'] == 0
    assert features['flower_score'] == features['skippable_visible_ratio'] == 0


@pytest.mark.parametrize('labels,edges,token,cfc,avg_degree', [
    ({'t': 'T'}, [('p', 't'), ('t', 'q'), ('t', 'r')], 1, 1, 3),
    ({'a': 'A', 'b': 'B'}, [('p', 'a'), ('p', 'b'), ('a', 'q'), ('b', 'r')], 0, 2, 2),
])
def test_connector_metrics_unbalanced_splits(labels, edges, token, cfc, avg_degree):
    net, im, fm = make_net(labels, edges, {}, {})
    features = extract_process_model_features(net, im, fm)
    assert features['connector_mismatch'] == 2
    assert features['connector_heterogeneity'] == 0
    assert features['token_split'] == token
    assert features['control_flow_complexity'] == cfc
    assert features['avg_connector_degree'] == avg_degree


def test_connector_with_both_roles_counted_once_in_type_entropy_and_degree():
    # p is both an XOR join and split; j is an AND split. Three roles, two nodes.
    net, im, fm = make_net(
        {'a': 'A', 'b': 'B', 'j': 'J', 'k': 'K'},
        [('a', 'p'), ('b', 'p'), ('p', 'j'), ('p', 'k'), ('j', 'q'), ('j', 'r')], {}, {})
    features = extract_process_model_features(net, im, fm)
    assert features['connector_heterogeneity'] == 1
    assert features['avg_connector_degree'] == 3.5
    assert features['connector_mismatch'] == 2
    assert features['token_split'] == 1
    assert features['control_flow_complexity'] == 3


def test_non_free_choice_compares_complete_presets_and_distinct_successors():
    net, im, fm = make_net(
        {'a': 'A', 'b': 'B', 'c': 'C', 'd': 'D'},
        [('p', 'a'), ('p', 'b'), ('q', 'b'), ('r', 'c'), ('r', 'd')], {}, {})
    assert extract_process_model_features(net, im, fm)['non_free_choice_share'] == .5
    # Equal, multi-place presets still satisfy the workbook's criterion.
    a = next(t for t in net.transitions if t.name == 'a')
    q = next(p for p in net.places if p.name == 'q')
    add_arc_from_to(q, a, net)
    assert extract_process_model_features(net, im, fm)['non_free_choice_share'] == 0


def test_parallel_arcs_do_not_duplicate_postsets_or_choice_successors():
    net, im, fm = make_net({'t': 'T'}, [('p', 't'), ('t', 'q')], {}, {})
    t = next(iter(net.transitions))
    p, q = (next(p for p in net.places if p.name == name) for name in ['p', 'q'])
    add_arc_from_to(p, t, net, weight=7)
    add_arc_from_to(t, q, net, weight=9)
    features = extract_process_model_features(net, im, fm)
    assert features['connector_mismatch'] == 0
    assert features['token_split'] == 0
    assert features['control_flow_complexity'] == 2
    assert features['avg_connector_degree'] == pytest.approx(8/3)
    assert features['non_free_choice_share'] == 0


def test_flower_hub_counts_transition_identities_and_ignores_silent_transitions():
    net, im, fm = make_net(
        {'a': 'A', 'a2': 'A', 'b': 'B', 'tau': None},
        [('p', 'a'), ('a', 'p'), ('p', 'a2'), ('a2', 'p'),
         ('p', 'tau'), ('tau', 'p'), ('p', 'b'), ('b', 'q')], {'p': 1}, {'q': 1})
    features = extract_process_model_features(net, im, fm)
    assert features['flower_score'] == pytest.approx(2/3)
    assert features['skippable_visible_ratio'] == pytest.approx(2/3)


def test_skippable_requires_exact_single_transition_presets_and_postsets():
    net, im, fm = make_net(
        {'a': 'A', 'b': 'B', 'c': 'C', 'tau': None},
        [('p', 'a'), ('a', 'q'), ('p', 'tau'), ('tau', 'q'),
         ('p', 'b'), ('r', 'b'), ('b', 'q'),
         ('p', 'c'), ('c', 'q'), ('c', 's')], {}, {})
    # Arc weights do not enter the workbook's equality of place sets.
    next(arc for arc in net.arcs if arc.source.name == 'a').weight = 5
    assert extract_process_model_features(net, im, fm)['skippable_visible_ratio'] == pytest.approx(1/3)
    net, im, fm = make_net(
        {'a': 'A', 'tau1': None, 'tau2': None},
        [('p', 'a'), ('a', 'q'), ('p', 'tau1'), ('tau1', 'mid'),
         ('mid', 'tau2'), ('tau2', 'q')], {}, {})
    assert extract_process_model_features(net, im, fm)['skippable_visible_ratio'] == 0
    net, im, fm = make_net({'tau': None}, [('p', 'tau'), ('tau', 'p')], {}, {})
    features = extract_process_model_features(net, im, fm)
    assert features['skippable_visible_ratio'] == features['flower_score'] == 0


@pytest.mark.parametrize('node_count', [0, 1, 2])
def test_model_separability_small_models_is_undefined(node_count):
    net, im, fm = make_net({}, [], {}, {}, [str(i) for i in range(node_count)])
    assert extract_process_model_features(net, im, fm)['separability'] is None


def test_model_separability_disconnected_and_cycle_graphs():
    net, im, fm = make_net({'a': 'A', 'b': 'B'},
                          [('p', 'a'), ('a', 'q'), ('r', 'b'), ('b', 's')], {}, {})
    assert extract_process_model_features(net, im, fm)['separability'] == .5
    net, im, fm = make_net({'a': 'A', 'b': 'B'},
                          [('p', 'a'), ('a', 'q'), ('q', 'b'), ('b', 'p')], {}, {})
    assert extract_process_model_features(net, im, fm)['separability'] == 1


def test_unmodelled_trace_share_is_trace_weighted_and_counts_each_case_once():
    net, im, fm = chain()
    traces = [list('AXXX')] * 3 + [list('AB')] * 2 + [[], ['X', 'Y']]
    features = extract_log_model_features(traces, net, im, fm)
    assert features['traces_with_unmodelled_act_share'] == pytest.approx(4/7)
    assert features['match_missing_log_event_fraction'] == pytest.approx(11/18)
    assert extract_log_model_features([], net, im, fm)['traces_with_unmodelled_act_share'] == 0
    assert extract_log_model_features([[]], net, im, fm)['traces_with_unmodelled_act_share'] == 0
    assert extract_log_model_features(traces, PetriNet('empty'), {}, {})['traces_with_unmodelled_act_share'] == pytest.approx(6/7)


def test_project_catalog_preserves_workbook_formulas_and_requested_groups():
    names = ('df_singleton_share log_parallel_pair_ratio connector_mismatch '
             'connector_heterogeneity token_split control_flow_complexity separability '
             'avg_connector_degree non_free_choice_share flower_score skippable_visible_ratio '
             'traces_with_unmodelled_act_share').split()
    assert len(names) == 12
    for name in names:
        definition = FEATURE_DEFINITIONS[name]
        assert definition['source_workbook'] == 'processing mining project features.xlsx'
        assert definition['formula'] and definition['source_paper']
    for name in ('flower_score', 'skippable_visible_ratio'):
        assert FEATURE_DEFINITIONS[name]['group'] == 'process_model'
        assert FEATURE_DEFINITIONS[name]['catalog_group'] == 'Experimental Log-Model Match'


@pytest.mark.parametrize('frequencies,completeness,coverage', [
    ([1], 1, None),
    ([2], 1, 1),
    ([3], 1, None),
    ([1, 1], 2/3, 0),
    ([1, 2], 1, 5/6),
    ([1, 1, 2], 6/7, 5/8),
    ([1, 1, 1, 2, 2], 5/6, 50/77),
    ([], None, None),
])
def test_chao1_and_coverage_supplied_formula(frequencies, completeness, coverage):
    traces = [[str(i)] for i, count in enumerate(frequencies) for _ in range(count)]
    features = extract_event_log_features(traces)
    for name, expected in [('variant_completeness', completeness), ('variant_coverage', coverage)]:
        if expected is None:
            assert isnan(features[name])
        else:
            assert features[name] == pytest.approx(expected)


def test_df_completeness_counts_ordered_pair_abundances_without_boundaries():
    traces = [list('AA'), list('AB'), list('BA'), list('BB'), list('BB')]
    features = extract_event_log_features(traces)
    # Four species, three singletons, one doubleton: 4/(4+3*2/(2*2)).
    assert features['df_completeness'] == pytest.approx(8/11)
    assert extract_event_log_features(traces + [['X']])['df_completeness'] == pytest.approx(8/11)
    assert isnan(extract_event_log_features([['A'], ['B'], []])['df_completeness'])
    assert extract_event_log_features([list('AAAA')])['df_completeness'] == 1
    assert extract_event_log_features([list('AA')])['variant_completeness'] == 1


@pytest.mark.parametrize('traces,expected', [
    ([], None),
    ([[], ['A'], ['B']], None),
    ([list('AAA')], None),
    ([list('AB')], 0),
    ([list('AB'), list('BA')], 1),
    ([list('ABA')], 1),
    ([list('ABA'), ['C']], 1),
    ([list('ABCA')], 2/3),
    ([list('AXB'), list('BXA')], 1),
    ([list('AB')] * 5 + [list('BA')], 1),
])
def test_eventually_follows_unordered_interleaving(traces, expected):
    value = extract_event_log_features(traces)['log_interleaving_pair_ratio']
    if expected is None:
        assert isnan(value)
    else:
        assert value == pytest.approx(expected)


def test_optimized_interleaving_matches_event_position_evidence():
    from itertools import combinations
    from random import Random
    random = Random(23)
    for _ in range(20):
        traces = [[random.choice('ABC') for _ in range(random.randrange(7))] for _ in range(3)]
        ordered = {(trace[i], trace[j]) for trace in traces
                   for i in range(len(trace)) for j in range(i + 1, len(trace)) if trace[i] != trace[j]}
        cooccurring = {frozenset(pair) for trace in traces for pair in combinations(set(trace), 2)}
        observed = extract_event_log_features(traces)['log_interleaving_pair_ratio']
        if not cooccurring:
            assert isnan(observed)
        else:
            interleaving = sum((a, b) in ordered and (b, a) in ordered for a, b in map(tuple, cooccurring))
            assert observed == pytest.approx(interleaving / len(cooccurring))


def test_cross_connectivity_maximum_path_not_sum_of_paths():
    # XOR diamond: four edge strengths .5 and one reachable p->q strength .25.
    net, im, fm = make_net({'a': 'A', 'b': 'B'},
                          [('p', 'a'), ('p', 'b'), ('a', 'q'), ('b', 'q')], {}, {})
    features = extract_process_model_features(net, im, fm)
    assert features['cross_connectivity'] == pytest.approx(13/16)
    assert features['sequentiality'] == 1
    assert features['empty_sequence_flows'] == 0


@pytest.mark.parametrize('labels,edges,extra_places,expected', [
    ({}, [], ['p', 'q'], 1),
    ({'a': 'A'}, [('p', 'a'), ('a', 'p')], [], 0),
    ({'tau': None}, [('p', 'tau'), ('tau', 'q')], [], .5),
    ({'tau': None}, [('p', 'tau'), ('tau', 'q')], ['isolated'], .75),
    ({'a': 'A', 'b': 'B'}, [('p', 'a'), ('q', 'b')], [], 5/6),
])
def test_cross_connectivity_direction_silence_and_unreachable_pairs(labels, edges, extra_places, expected):
    net, im, fm = make_net(labels, edges, {}, {}, extra_places)
    assert extract_process_model_features(net, im, fm)['cross_connectivity'] == pytest.approx(expected)


def test_maximum_product_search_matches_exhaustive_simple_paths():
    from itertools import permutations
    from math import prod
    import networkx as nx
    cases = [
        ({'before': None, 'a': 'A', 'b': 'B'},
         [('before', 'p'), ('p', 'a'), ('p', 'b'), ('a', 'q'), ('b', 'q')]),
        ({'a': 'A', 'b': 'B', 'tau': None},
         [('p', 'a'), ('a', 'q'), ('q', 'b'), ('b', 'p'), ('p', 'tau'), ('tau', 'q')]),
        ({'a': 'A', 'b': 'B', 'c': 'C'},
         [('p', 'a'), ('a', 'q'), ('p', 'b'), ('b', 'r'), ('r', 'c'), ('c', 'q')]),
    ]
    for labels, edges in cases:
        net, im, fm = make_net(labels, edges, {}, {})
        model = summarize_model(net, im, fm)
        graph = model.graph
        weights = {v: 1 / graph.degree(v) if v in model.places and
                   (graph.in_degree(v) > 1 or graph.out_degree(v) > 1) else 1 for v in graph}
        total = 0
        for source, target in permutations(graph, 2):
            strengths = [prod(weights[u] * weights[v] for u, v in zip(path, path[1:]))
                         for path in nx.all_simple_paths(graph, source, target)]
            total += max(strengths, default=0)
        expected = 1 - total / (len(graph) * (len(graph) - 1))
        assert extract_process_model_features(net, im, fm)['cross_connectivity'] == pytest.approx(expected)


def test_sequentiality_and_empty_flows_use_literal_neighbor_sets():
    net, im, fm = make_net({'fork': None, 'join': None},
                          [('p', 'fork'), ('fork', 'q'), ('fork', 'r'),
                           ('q', 'join'), ('r', 'join'), ('join', 's')], {}, {})
    features = extract_process_model_features(net, im, fm)
    assert features['sequentiality'] == 1
    assert features['empty_sequence_flows'] == 2
    # Parallel arcs do not turn a single distinct input/output into a connector.
    net, im, fm = make_net({'t': 'T'}, [('p', 't'), ('t', 'q')], {}, {})
    arc = next(iter(net.arcs))
    add_arc_from_to(arc.source, arc.target, net, weight=8)
    features = extract_process_model_features(net, im, fm)
    assert features['sequentiality'] == 0
    assert features['empty_sequence_flows'] == 0
    assert features['cross_connectivity'] == .5


def test_empty_sequence_flows_vacuous_sets_and_source_sink_places():
    net, im, fm = make_net({'t': None},
                          [('p0', 't'), ('p1', 't'), ('t', 'q0'), ('t', 'q1')],
                          {}, {}, ['isolated'])
    # t is both split and join; all source/sink places plus isolated qualify.
    assert extract_process_model_features(net, im, fm)['empty_sequence_flows'] == 5
    net, im, fm = make_net({'t': None}, [('p0', 't'), ('p1', 't'), ('t', 'q')], {}, {})
    assert extract_process_model_features(net, im, fm)['empty_sequence_flows'] == 2
    net, im, fm = make_net({'t': None}, [('p', 't'), ('t', 'q0'), ('t', 'q1')], {}, {})
    assert extract_process_model_features(net, im, fm)['empty_sequence_flows'] == 2


@pytest.mark.parametrize('places', [[], ['p']])
def test_new_model_metrics_undefined_small_models(places):
    net, im, fm = make_net({}, [], {}, {}, places)
    features = extract_process_model_features(net, im, fm)
    assert isnan(features['cross_connectivity'])
    assert isnan(features['sequentiality'])
    assert features['empty_sequence_flows'] == len(places)


def test_cli_serializes_nan_as_null_or_blank_without_changing_python_values(tmp_path):
    from feature_extraction.__main__ import main
    from pm4py.objects.petri_net.exporter import exporter
    log = tmp_path / 'empty.xes'
    log.write_text('<log/>')
    model = tmp_path / 'empty.pnml'
    exporter.apply(PetriNet('empty'), Marking(), str(model), final_marking=Marking())
    output = tmp_path / 'features.json'
    returned = main(['--xes', str(log), '--pnml', str(model), '--output', str(output)])
    def reject_constant(value):
        raise AssertionError(f'Nonstandard JSON constant: {value}')
    saved = json.loads(output.read_text(), parse_constant=reject_constant)['features']
    for name in ('variant_completeness', 'variant_coverage', 'df_completeness',
                 'log_interleaving_pair_ratio', 'cross_connectivity', 'sequentiality'):
        assert isnan(returned[name])
        assert saved[name] is None
    output = tmp_path / 'features.csv'
    main(['--xes', str(log), '--pnml', str(model), '--output', str(output)])
    with output.open(newline='') as stream:
        row, = list(csv.DictReader(stream))
    assert row['log_interleaving_pair_ratio'] == row['cross_connectivity'] == ''
    assert row['empty_sequence_flows'] == '0'
