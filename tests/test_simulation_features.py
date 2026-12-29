"""Protocol, token semantics and independently calculated simulation metrics."""

from collections import Counter
import json
from math import isnan
import random

import pytest
from pm4py.objects.petri_net.obj import Marking, PetriNet
from pm4py.objects.petri_net.utils.petri_utils import add_arc_from_to

from feature_extraction import (
    DEFAULT_SIMULATION_CONFIG, FEATURE_NAMES, PROCESS_MODEL_FEATURES, LOG_MODEL_FEATURES,
    SIMULATION_MODEL_FEATURES, SIMULATION_LOG_MODEL_FEATURES, STRUCTURAL_FEATURE_NAMES,
    SimulationConfig, SimulationResult, SimulationRun, extract_all_features,
    extract_simulation_model_features, extract_simulation_log_model_features, simulate_model,
)


def make_net(labels, edges, initial, final, extra_places=()):
    net = PetriNet('simulation')
    places = set(initial) | set(final) | set(extra_places)
    places.update(n for edge in edges for n in edge if n not in labels)
    nodes = {name: PetriNet.Place(name) for name in sorted(places)}
    net.places.update(nodes.values())
    for name, label in labels.items():
        nodes[name] = PetriNet.Transition(name, label)
        net.transitions.add(nodes[name])
    for source, target in edges:
        add_arc_from_to(nodes[source], nodes[target], net)
    return net, Marking({nodes[p]: c for p, c in initial.items()}), Marking({nodes[p]: c for p, c in final.items()})


def simple_chain():
    return make_net({'a': 'A', 'tau': None, 'b': 'B'},
                    [('p', 'a'), ('a', 'q'), ('q', 'tau'), ('tau', 'r'), ('r', 'b'), ('b', 's')],
                    {'p': 1}, {'s': 1})


def config(**changes):
    return SimulationConfig(n_simulations=changes.pop('n_simulations', 8), **changes)


def synthetic_result(traces, complete=None, labels=None):
    if complete is None:
        complete = [True] * len(traces)
    if labels is None:
        labels = {a: a for trace in traces for a in trace}
    runs = []
    for index, (trace, completed) in enumerate(zip(traces, complete)):
        fired = tuple(next(name for name, label in labels.items() if label == a) for a in trace)
        runs.append(SimulationRun(index, tuple(trace), fired, (), completed,
                                  'final_marking_reached' if completed else 'deadlock'))
    return SimulationResult(config(n_simulations=len(runs)), 'synthetic', tuple(sorted(labels.items())), tuple(runs))


def test_exact_protocol_defaults_and_config_file():
    expected = {
        'sampling_strategy': 'uniform_random', 'n_simulations': 1000,
        'max_visible_events': 200, 'max_total_firing_steps': 2000, 'random_seed': 42,
        'final_marking_policy': 'exact_match', 'reset_marking_per_run': True,
        'include_silent_transitions': True, 'record_incomplete_runs': True, 'record_stop_reason': True,
    }
    assert DEFAULT_SIMULATION_CONFIG == expected
    from pathlib import Path
    assert json.loads(Path('feature_extraction/simulation/config.json').read_text()) == expected
    supplied = {'n_simulations': 3}
    assert SimulationConfig.from_value(supplied).n_simulations == 3
    assert supplied == {'n_simulations': 3}


@pytest.mark.parametrize('bad', [
    {'n_simulations': 0}, {'n_simulations': True}, {'n_simulations': 1.2},
    {'max_visible_events': 0}, {'max_total_firing_steps': -1}, {'random_seed': 2.5},
    {'random_seed': True}, {'sampling_strategy': 'weighted'}, {'final_marking_policy': 'covers'},
    {'reset_marking_per_run': False}, {'include_silent_transitions': False},
    {'record_incomplete_runs': False}, {'record_stop_reason': False}, {'unknown': 1},
])
def test_invalid_config_is_rejected(bad):
    with pytest.raises(ValueError):
        SimulationConfig.from_value(bad)


def test_completion_wins_at_both_limits_silent_firing_and_reset():
    net, im, fm = simple_chain()
    before_im, before_fm = dict(im), dict(fm)
    state = random.getstate()
    result = simulate_model(net, im, fm, config(max_visible_events=2, max_total_firing_steps=3))
    assert random.getstate() == state
    assert dict(im) == before_im and dict(fm) == before_fm
    for run in result.runs:
        assert run.completed and run.stop_reason == 'final_marking_reached'
        assert run.visible_trace == ('A', 'B')
        assert run.fired_transition_ids == ('a', 'tau', 'b')
        assert run.total_firing_steps == 3
        assert run.final_marking == (('s', 1),)
    assert extract_simulation_model_features(result) == {
        'playout_variant_diversity': 1/8, 'sim_completion_share': 1,
        'sim_unobserved_visible_transition_share': 0,
    }
    assert result.summary.dfg == {('A', 'B'): 8}
    assert result.summary is result.summary
    assert result.to_dict()['stop_reason_counts']['final_marking_reached'] == 8


def test_exact_marking_rejects_extra_tokens_and_ignores_explicit_zero_entries():
    net, im, fm = make_net({'a': 'A'}, [('p', 'a'), ('a', 'q')], {'p': 1, 'extra': 1}, {'q': 1})
    result = simulate_model(net, im, fm, config())
    assert all(not run.completed and run.stop_reason == 'deadlock' for run in result.runs)
    net, im, fm = make_net({'a': 'A'}, [('p', 'a'), ('a', 'q')], {'p': 1}, {'q': 1, 'p': 0})
    assert all(run.completed for run in simulate_model(net, im, fm, config()).runs)


def test_initial_final_marking_stops_at_step_zero_and_empty_variant_counts():
    net, im, fm = make_net({'a': 'A'}, [('p', 'a'), ('a', 'p')], {'p': 1}, {'p': 1})
    result = simulate_model(net, im, fm, config())
    assert all(run.completed and run.visible_trace == () and run.total_firing_steps == 0 for run in result.runs)
    assert extract_simulation_model_features(result) == {
        'playout_variant_diversity': 1/8, 'sim_completion_share': 1,
        'sim_unobserved_visible_transition_share': 1,
    }
    assert extract_simulation_log_model_features([[]], result)['playout_variant_hit_rate'] == 1
    assert extract_simulation_log_model_features([], result)['playout_variant_hit_rate'] == 0


@pytest.mark.parametrize('label,expected_reason,steps,visible', [
    ('A', 'max_visible_events', 3, ('A', 'A', 'A')),
    (None, 'max_total_firing_steps', 5, ()),
])
def test_visible_and_total_firing_limits_keep_incomplete_runs(label, expected_reason, steps, visible):
    net, im, fm = make_net({'loop': label}, [('p', 'loop'), ('loop', 'p')], {'p': 1}, {'q': 1})
    result = simulate_model(net, im, fm, config(max_visible_events=3, max_total_firing_steps=5))
    assert len(result.runs) == 8
    for run in result.runs:
        assert not run.completed and run.stop_reason == expected_reason
        assert run.visible_trace == visible and run.total_firing_steps == steps
    features = extract_simulation_model_features(result)
    assert features['sim_completion_share'] == 0
    assert isnan(features['playout_variant_diversity'])
    if label is None:
        assert isnan(features['sim_unobserved_visible_transition_share'])
    else:
        assert features['sim_unobserved_visible_transition_share'] == 0
        assert result.summary.dfg == {('A', 'A'): 16}


def test_noncompletion_stop_reason_precedence_is_explicit():
    net, im, fm = make_net({'a': 'A'}, [('p', 'a'), ('a', 'p')], {'p': 1}, {'q': 1})
    result = simulate_model(net, im, fm, config(max_visible_events=1, max_total_firing_steps=1))
    assert all(run.stop_reason == 'max_visible_events' for run in result.runs)
    net, im, fm = make_net({'a': 'A'}, [('p', 'a'), ('a', 'r')], {'p': 1}, {'q': 1})
    result = simulate_model(net, im, fm, config(max_visible_events=1, max_total_firing_steps=1))
    assert all(run.stop_reason == 'deadlock' for run in result.runs)


def test_uniform_sampling_is_over_transition_ids_not_labels_and_is_reproducible():
    labels = {'a': 'A', 'a2': 'A', 'b': 'B'}
    edges = [(x, y) for name in labels for x, y in [('p', name), (name, 'q')]]
    net, im, fm = make_net(labels, edges, {'p': 1}, {'q': 1})
    result = simulate_model(net, im, fm)  # all 1000 default runs
    reference = random.Random(42)
    expected = [reference.choice(['a', 'a2', 'b']) for _ in range(1000)]
    assert [run.fired_transition_ids[0] for run in result.runs] == expected
    counts = Counter(expected)
    assert all(250 < count < 420 for count in counts.values())
    same_net, same_im, same_fm = make_net(dict(reversed(list(labels.items()))), list(reversed(edges)), {'p': 1}, {'q': 1})
    assert simulate_model(same_net, same_im, same_fm).to_dict() == result.to_dict()
    features = extract_simulation_model_features(result)
    assert features['playout_variant_diversity'] == .002  # two labels, three IDs
    assert features['sim_unobserved_visible_transition_share'] == 0


def test_unobserved_visible_transition_ids_survive_duplicate_labels():
    net, im, fm = make_net({'live': 'A', 'unreachable': 'A', 'tau': None},
                          [('p', 'live'), ('live', 'q'), ('r', 'unreachable'), ('unreachable', 'q'),
                           ('r', 'tau'), ('tau', 'r')], {'p': 1}, {'q': 1})
    result = simulate_model(net, im, fm, config())
    assert extract_simulation_model_features(result)['sim_unobserved_visible_transition_share'] == .5


def test_weighted_and_parallel_arcs_require_aggregate_tokens_and_produce_weights():
    net, im, fm = make_net({'t': 'T'}, [('p', 't'), ('t', 'q')], {'p': 2}, {'q': 5})
    t = next(iter(net.transitions))
    p, q = (next(p for p in net.places if p.name == name) for name in ('p', 'q'))
    add_arc_from_to(p, t, net, weight=2)  # total input weight 3
    next(arc for arc in net.arcs if arc.source is t).weight = 2
    add_arc_from_to(t, q, net, weight=3)  # total output weight 5
    assert all(run.stop_reason == 'deadlock' and run.total_firing_steps == 0
               for run in simulate_model(net, im, fm, config()).runs)
    im[p] = 3
    result = simulate_model(net, im, fm, config())
    assert all(run.completed and run.final_marking == (('q', 5),) for run in result.runs)


def test_concurrency_interleavings_are_enabled_by_tokens():
    net, im, fm = make_net({'fork': None, 'a': 'A', 'b': 'B', 'join': None},
                          [('p', 'fork'), ('fork', 'p1'), ('fork', 'p2'),
                           ('p1', 'a'), ('a', 'r1'), ('p2', 'b'), ('b', 'r2'),
                           ('r1', 'join'), ('r2', 'join'), ('join', 'q')], {'p': 1}, {'q': 1})
    result = simulate_model(net, im, fm, config(n_simulations=40))
    assert set(result.summary.completed_variants) == {('A', 'B'), ('B', 'A')}
    for run in result.runs:
        assert run.completed and run.fired_transition_ids[0] == 'fork' and run.fired_transition_ids[-1] == 'join'
        assert run.total_firing_steps == 4
    f = extract_simulation_log_model_features([list('AB'), list('BA')], result)
    assert f['df_coverage_by_model_sim'] == f['ef_coverage_by_model_sim'] == 1


def test_all_twelve_features_against_hand_calculated_counts():
    result = synthetic_result(['AB', 'AB', 'AC', 'BA', 'AA'],
                              [True, True, True, False, False], {'a': 'A', 'b': 'B', 'c': 'C', 'd': 'D'})
    log = [list('AB')] * 3 + [list('AD'), ['B']]
    assert extract_simulation_model_features(result) == {
        'playout_variant_diversity': pytest.approx(2/3),
        'sim_completion_share': pytest.approx(3/5),
        'sim_unobserved_visible_transition_share': .25,
    }
    assert extract_simulation_log_model_features(log, result) == {
        'df_coverage_by_model_sim': .5, 'df_coverage_weighted_sim': .75,
        'model_df_unseen_ratio_sim': .75, 'footprint_cell_agreement': pytest.approx(9/16),
        'parallel_relation_jaccard': 0, 'ef_coverage_by_model_sim': .5,
        'playout_variant_hit_rate': .5,
        'match_sim_mean_trace_length_ratio': pytest.approx(10/9),
        'match_sim_trace_length_wasserstein_normalized': pytest.approx(1/9),
    }


def test_relation_features_use_incomplete_prefixes_but_variants_only_completed():
    result = synthetic_result(['A', 'AB'], [True, False])
    f = extract_simulation_log_model_features([list('AB')], result)
    assert f['df_coverage_by_model_sim'] == f['df_coverage_weighted_sim'] == f['ef_coverage_by_model_sim'] == 1
    assert f['playout_variant_hit_rate'] == 0
    result = synthetic_result(['AB'], [False])
    assert isnan(extract_simulation_log_model_features([list('AB')], result)['playout_variant_hit_rate'])
    assert isnan(extract_simulation_model_features(result)['playout_variant_diversity'])


def test_weighted_coverage_uses_only_real_log_frequencies():
    log = [list('AB')] * 3 + [list('AC')]
    once = synthetic_result(['AB', 'XY'])
    many = synthetic_result(['AB'] * 100 + ['XY'])
    for result in (once, many):
        f = extract_simulation_log_model_features(log, result)
        assert f['df_coverage_weighted_sim'] == .75
        assert f['df_coverage_by_model_sim'] == .5
        assert f['model_df_unseen_ratio_sim'] == .5


def test_no_cross_trace_relations_and_empty_denominators():
    result = synthetic_result(['A', 'B'])
    f = extract_simulation_log_model_features([list('AB')], result)
    assert f['df_coverage_by_model_sim'] == f['df_coverage_weighted_sim'] == f['ef_coverage_by_model_sim'] == 0
    assert isnan(f['model_df_unseen_ratio_sim'])
    f = extract_simulation_log_model_features([], synthetic_result([()], labels={}))
    for name in ('df_coverage_by_model_sim', 'df_coverage_weighted_sim', 'model_df_unseen_ratio_sim',
                 'footprint_cell_agreement', 'ef_coverage_by_model_sim'):
        assert isnan(f[name])
    assert f['parallel_relation_jaccard'] == 1


def test_footprint_diagonal_and_unobserved_model_activity_universe():
    result = synthetic_result(['A'], labels={'a': 'A', 'b': 'B'})
    # Only diagonal (A,A) differs, but all four cells in {A,B}^2 count.
    f = extract_simulation_log_model_features([list('AA')], result)
    assert f['footprint_cell_agreement'] == .75
    assert f['parallel_relation_jaccard'] == 1  # self-loop is not an unordered parallel pair
    result = synthetic_result(['A'], labels={'a': 'A'})
    assert extract_simulation_log_model_features([list('AA')], result)['footprint_cell_agreement'] == 0


def test_footprint_forward_reverse_parallel_and_absent_cells_example():
    log = [list('AB'), list('AC'), list('BC'), list('CB')]
    result = synthetic_result(['AB', 'AC', 'BC'])
    assert extract_simulation_log_model_features(log, result)['footprint_cell_agreement'] == pytest.approx(7/9)


@pytest.mark.parametrize('log,simulated,expected', [
    (['AB'], ['AB'], 1),
    (['AB', 'BA'], ['AB'], 0),
    (['AB', 'BA'], ['AB', 'BA'], 1),
    (['AB', 'BA', 'AC', 'CA'], ['AB', 'BA'], .5),
    (['AA'], ['AA'], 1),
])
def test_parallel_jaccard_unordered_direct_pairs(log, simulated, expected):
    result = synthetic_result(simulated)
    assert extract_simulation_log_model_features([list(trace) for trace in log], result)['parallel_relation_jaccard'] == expected


def test_ef_covers_distant_positions_and_excludes_self_relations():
    result = synthetic_result(['ACBD'])
    f = extract_simulation_log_model_features([list('ABCD')], result)
    assert f['df_coverage_by_model_sim'] == 0
    assert f['ef_coverage_by_model_sim'] == pytest.approx(5/6)
    result = synthetic_result(['ABA'])
    assert extract_simulation_log_model_features([list('ABA')], result)['ef_coverage_by_model_sim'] == 1
    assert isnan(extract_simulation_log_model_features([list('AAA')], result)['ef_coverage_by_model_sim'])


def test_unified_interface_uses_one_batch_and_reuses_supplied_result(monkeypatch):
    import feature_extraction.simulation.simulator as simulation
    original = simulation._run_simulation
    calls = []
    def counted(compiled, cfg):
        result = original(compiled, cfg)
        calls.append(result)
        return result
    monkeypatch.setattr(simulation, '_run_simulation', counted)
    net, im, fm = simple_chain()
    f = extract_all_features([list('AB')], net, im, fm, simulation_config=config())
    assert len(calls) == 1
    assert tuple(f) == FEATURE_NAMES and len(f) == 98
    assert (len(PROCESS_MODEL_FEATURES), len(LOG_MODEL_FEATURES)) == (37, 20)
    assert len(SIMULATION_MODEL_FEATURES) == 3 and len(SIMULATION_LOG_MODEL_FEATURES) == 9
    again = extract_all_features([list('AB')], net, im, fm, simulation_result=calls[0])
    assert len(calls) == 1
    for name in SIMULATION_MODEL_FEATURES + SIMULATION_LOG_MODEL_FEATURES:
        assert again[name] == f[name]
    static = extract_all_features([list('AB')], net, im, fm, include_simulation=False)
    assert tuple(static) == STRUCTURAL_FEATURE_NAMES and len(static) == 86
    assert len(calls) == 1
    with pytest.raises(ValueError, match='require'):
        extract_all_features([], net, im, fm, include_simulation=False, simulation_config={})


def test_cached_result_cannot_be_reused_with_different_markings_model_or_config():
    net, im, fm = simple_chain()
    result = simulate_model(net, im, fm, config())
    with pytest.raises(ValueError, match='does not match'):
        extract_all_features([], net, im, fm, simulation_result=result, simulation_config=config(random_seed=7))
    with pytest.raises(ValueError, match='does not match'):
        extract_all_features([], net, {}, fm, simulation_result=result)
    next(iter(net.arcs)).weight = 2
    with pytest.raises(ValueError, match='does not match'):
        extract_all_features([], net, im, fm, simulation_result=result)


@pytest.mark.parametrize('kind', ['place', 'transition'])
def test_duplicate_id_names_rejected_without_conflating_activity_labels(kind):
    net, im, fm = simple_chain()
    if kind == 'place':
        net.places.add(PetriNet.Place('p'))
    else:
        net.transitions.add(PetriNet.Transition('a', 'X'))
    with pytest.raises(ValueError, match='unique string'):
        simulate_model(net, im, fm, config())


@pytest.mark.parametrize('weight', [0, -1, 1.5, True])
def test_invalid_arc_weights_rejected(weight):
    net, im, fm = simple_chain()
    next(iter(net.arcs)).weight = weight
    with pytest.raises(ValueError, match='positive integers'):
        simulate_model(net, im, fm, config())


def test_inhibitor_arcs_are_not_silently_simulated_as_ordinary_arcs():
    from pm4py.objects.petri_net.obj import InhibitorNet
    net, im, fm = make_net({'a': 'A'}, [], {'p': 1}, {'q': 1})
    t = next(iter(net.transitions))
    p = next(p for p in net.places if p.name == 'p')
    net.arcs.add(InhibitorNet.InhibitorArc(p, t))
    with pytest.raises(ValueError, match='reset/inhibitor'):
        simulate_model(net, im, fm, config())


def test_cli_writes_shared_run_audit_and_config_and_can_skip_simulation(tmp_path):
    from feature_extraction.__main__ import main
    from pm4py.objects.petri_net.exporter import exporter
    net, im, fm = simple_chain()
    pnml, xes = tmp_path / 'model.pnml', tmp_path / 'log.xes'
    exporter.apply(net, im, str(pnml), final_marking=fm)
    xes.write_text('<log><trace><event><string key="concept:name" value="A"/></event>'
                   '<event><string key="concept:name" value="B"/></event></trace></log>')
    cfg = tmp_path / 'config.json'
    cfg.write_text(json.dumps({'n_simulations': 5, 'max_visible_events': 2, 'max_total_firing_steps': 3}))
    output = tmp_path / 'features.json'
    args = ['--xes', str(xes), '--pnml', str(pnml), '--output', str(output)]
    f = main(args + ['--simulation-config', str(cfg)])
    saved = json.loads(output.read_text())
    assert len(f) == 98 and saved['features']['sim_completion_share'] == 1
    audit = tmp_path / 'features.simulation.json'
    full = json.loads(audit.read_text())
    assert len(full['runs']) == 5
    assert full['config']['n_simulations'] == 5 and full['config']['random_seed'] == 42
    assert all(run['stop_reason'] == 'final_marking_reached' and run['total_firing_steps'] == 3 for run in full['runs'])
    assert saved['simulation']['runs_file'] == str(audit.resolve())
    assert saved['simulation']['model_fingerprint'] == full['model_fingerprint']
    assert len(main(args + ['--no-simulation'])) == 86
    explicit = tmp_path / 'runs.json'
    csv_output = tmp_path / 'features.csv'
    main(['--pnml', str(pnml), '--simulation-config', str(cfg), '--output', str(csv_output), '--simulation-output', str(explicit)])
    assert len(json.loads(explicit.read_text())['runs']) == 5
    assert csv_output.read_text().splitlines()[0].endswith('sim_unobserved_visible_transition_share')
    for bad in [args + ['--simulation-output', str(output)],
                args + ['--simulation-output', str(pnml)],
                ['--xes', str(xes), '--simulation-config', str(cfg)],
                args + ['--no-simulation', '--simulation-config', str(cfg)]]:
        with pytest.raises(SystemExit):
            main(bad)


def test_deprecated_names_are_not_exposed():
    assert 'sim_dead_visible_share' not in FEATURE_NAMES
    assert 'execution_order_compliance' not in FEATURE_NAMES
    assert 'sim_unobserved_visible_transition_share' in FEATURE_NAMES
    assert 'ef_coverage_by_model_sim' in FEATURE_NAMES


def length_trace(length, label='A'):
    return [label] * length


@pytest.mark.parametrize('log_lengths,sim_lengths,expected_ratio,expected_normalized', [
    ([4, 3, 5, 4], [3, 2, 3, 4], .75, .25),
    ([4, 4, 4, 4], [3, 3, 5, 5], 1, .25),
    ([4, 4, 4, 4], [1, 1, 7, 7], 1, .75),
    ([1, 1], [4, 4], 4, 3),  # Neither feature is bounded above by 1.
    ([0, 2], [0, 2], 1, 0),  # Empty completed traces are part of both distributions.
    ([2, 2], [0, 0], 0, 1),
    ([2, 2, 2, 2, 2], [1, 3], 1, .5),  # Unequal sample counts.
])
def test_completed_length_matching_examples(log_lengths, sim_lengths, expected_ratio, expected_normalized):
    log = [length_trace(length) for length in log_lengths]
    result = synthetic_result([length_trace(length) for length in sim_lengths])
    features = extract_simulation_log_model_features(log, result)
    assert features['match_sim_mean_trace_length_ratio'] == pytest.approx(expected_ratio)
    assert features['match_sim_trace_length_wasserstein_normalized'] == pytest.approx(expected_normalized)


def test_completed_length_histograms_preserve_frequencies_and_exclude_incomplete_prefixes():
    # Completed lengths 1,1,1,5 have mean 2; incomplete lengths are not observations.
    result = synthetic_result([length_trace(n) for n in [1, 1, 1, 5, 100, 0]],
                              [True, True, True, True, False, False])
    features = extract_simulation_log_model_features([length_trace(2)] * 3, result)
    assert features['match_sim_mean_trace_length_ratio'] == 1
    assert features['match_sim_trace_length_wasserstein_normalized'] == .75
    # True log frequencies also matter: mean is (1+1+1+5)/4, not (1+5)/2.
    features = extract_simulation_log_model_features([length_trace(n) for n in [1, 1, 1, 5]],
                                                     synthetic_result([length_trace(2)]))
    assert features['match_sim_mean_trace_length_ratio'] == 1
    assert features['match_sim_trace_length_wasserstein_normalized'] == .75


@pytest.mark.parametrize('log,simulated,completed', [
    ([], [['A']], [True]),
    ([[]], [['A']], [True]),
    ([[], []], [[], []], [True, True]),
    ([['A']], [['A']], [False]),
])
def test_length_matching_missing_cases(log, simulated, completed):
    result = synthetic_result(simulated, completed)
    features = extract_simulation_log_model_features(log, result)
    assert isnan(features['match_sim_mean_trace_length_ratio'])
    assert isnan(features['match_sim_trace_length_wasserstein_normalized'])


def test_lengths_count_repetitions_but_not_silent_firing_and_reuse_batch(monkeypatch):
    net, im, fm = simple_chain()  # A, silent tau, B has two visible events and three firings.
    result = simulate_model(net, im, fm, config())
    import feature_extraction.simulation.simulator as simulation
    def no_resimulation(*args, **kwargs):
        raise AssertionError('Length matching must reuse the existing simulation')
    monkeypatch.setattr(simulation, '_run_simulation', no_resimulation)
    features = extract_all_features([list('XXYY')], net, im, fm, simulation_result=result)
    assert features['match_sim_mean_trace_length_ratio'] == .5
    assert features['match_sim_trace_length_wasserstein_normalized'] == .5
    assert len(result.runs) == 8
    assert 'match_sim_trace_length_wasserstein' not in features  # Only the requested normalized version.


def test_length_features_can_reuse_a_precomputed_log_summary():
    from feature_extraction import summarize_log
    summary = summarize_log([list('AB'), list('ABCD')])
    result = synthetic_result(['XX', 'YYYY'])
    features = extract_simulation_log_model_features(summary, result)
    assert features['match_sim_mean_trace_length_ratio'] == 1
    assert features['match_sim_trace_length_wasserstein_normalized'] == 0


def test_histogram_wasserstein_matches_independent_scipy_weighted_reference():
    from scipy.stats import wasserstein_distance
    from feature_extraction.utils.statistics import wasserstein_from_histograms
    rng = random.Random(58)
    for _ in range(20):
        first = Counter(rng.randrange(20) for _ in range(rng.randrange(1, 30)))
        second = Counter(rng.randrange(20) for _ in range(rng.randrange(1, 30)))
        expected = wasserstein_distance(list(first), list(second),
                                        u_weights=list(first.values()), v_weights=list(second.values()))
        assert wasserstein_from_histograms(first, second) == pytest.approx(expected)
    assert isnan(wasserstein_from_histograms(Counter(), Counter({0: 1})))
    assert wasserstein_from_histograms(Counter({0: 10**12}), Counter({10**12: 10**12})) == 10**12


def test_cli_exports_length_missing_values_as_null_and_blank(tmp_path):
    from feature_extraction.__main__ import main
    from pm4py.objects.petri_net.exporter import exporter
    net, im, fm = make_net({}, [], {}, {})  # Legal completed empty variants.
    pnml, xes = tmp_path / 'model.pnml', tmp_path / 'log.xes'
    exporter.apply(net, im, str(pnml), final_marking=fm)
    xes.write_text('<log><trace/></log>')
    cfg = tmp_path / 'config.json'
    cfg.write_text(json.dumps({'n_simulations': 2}))
    output = tmp_path / 'lengths.json'
    args = ['--xes', str(xes), '--pnml', str(pnml), '--simulation-config', str(cfg)]
    returned = main(args + ['--output', str(output)])
    saved = json.loads(output.read_text())['features']
    assert len(returned) == 98
    for name in ('match_sim_mean_trace_length_ratio', 'match_sim_trace_length_wasserstein_normalized'):
        assert isnan(returned[name])
        assert saved[name] is None
    output = tmp_path / 'lengths.csv'
    main(args + ['--output', str(output)])
    import csv
    with output.open(newline='') as stream:
        row, = list(csv.DictReader(stream))
    assert row['match_sim_mean_trace_length_ratio'] == ''
    assert row['match_sim_trace_length_wasserstein_normalized'] == ''
