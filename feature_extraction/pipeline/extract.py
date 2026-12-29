"""Shared feature preparation for single pairs and manifest jobs."""

from ..catalog.schema import FEATURE_NAMES, STRUCTURAL_FEATURE_NAMES
from ..features import log as event_log
from ..features import log_model, model
from ..simulation.simulator import obtain_simulation_result


def prepare_pair(
    log,
    net,
    initial_marking,
    final_marking,
    *,
    simulation_config=None,
    simulation_result=None,
    include_simulation=True,
):
    """Build scalar evaluators for a model and its match with a prepared log."""
    if not include_simulation and (simulation_config is not None or simulation_result is not None):
        raise ValueError("Simulation arguments require include_simulation=True")
    summary = model.summarize_model(net, initial_marking, final_marking)
    evaluators = {**model.prepare_features(summary), **log_model.prepare_features(log, summary)}
    result = None
    if include_simulation:
        result = obtain_simulation_result(net, summary, simulation_config, simulation_result)
        evaluators.update(model.prepare_model_features(result))
        evaluators.update(log_model.prepare_matching_features(log, result))
    return evaluators, result


def extract_all_features(
    traces,
    net,
    initial_marking,
    final_marking,
    activity_key="concept:name",
    *,
    simulation_config=None,
    simulation_result=None,
    include_simulation=True,
):
    """Extract one pair, optionally reusing a validated simulation or skipping simulation."""
    log = event_log.summarize_log(traces, activity_key)
    values = event_log.features_from_summary(log)
    evaluators, _ = prepare_pair(
        log,
        net,
        initial_marking,
        final_marking,
        simulation_config=simulation_config,
        simulation_result=simulation_result,
        include_simulation=include_simulation,
    )
    values.update({name: compute() for name, compute in evaluators.items()})
    names = FEATURE_NAMES if include_simulation else STRUCTURAL_FEATURE_NAMES
    return {name: values[name] for name in names}
