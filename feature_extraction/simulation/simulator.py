"""Shared, reproducible uniform-random playout of weighted ordinary P/T nets."""

import hashlib
import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from functools import cached_property
from numbers import Integral
from random import Random

from ..features.model import summarize_model
from ..utils.relations import eventually_follows_pairs

SIMULATOR_VERSION = "1.0.0"
STOP_REASONS = ("final_marking_reached", "deadlock", "max_visible_events", "max_total_firing_steps")


@dataclass(frozen=True)
class SimulationConfig:
    sampling_strategy: str = "uniform_random"
    n_simulations: int = 1000
    max_visible_events: int = 200
    max_total_firing_steps: int = 2000
    random_seed: int = 42
    final_marking_policy: str = "exact_match"
    reset_marking_per_run: bool = True
    include_silent_transitions: bool = True
    record_incomplete_runs: bool = True
    record_stop_reason: bool = True

    def __post_init__(self):
        for name in ("n_simulations", "max_visible_events", "max_total_firing_steps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
            object.__setattr__(self, name, int(value))
        if isinstance(self.random_seed, bool) or not isinstance(self.random_seed, Integral):
            raise ValueError("random_seed must be an integer")
        object.__setattr__(self, "random_seed", int(self.random_seed))
        if self.sampling_strategy != "uniform_random" or self.final_marking_policy != "exact_match":
            raise ValueError(
                "Only uniform_random selection and exact_match final marking are supported"
            )
        for name in (
            "reset_marking_per_run",
            "include_silent_transitions",
            "record_incomplete_runs",
            "record_stop_reason",
        ):
            if getattr(self, name) is not True:
                raise ValueError(f"{name} must be True for the shared simulation protocol")

    @classmethod
    def from_value(cls, value=None):
        if isinstance(value, cls):
            return value
        if value is None:
            return cls()
        if not isinstance(value, Mapping):
            raise ValueError("simulation_config must be a mapping or SimulationConfig")
        unknown = set(value) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown simulation configuration keys: {sorted(unknown)}")
        return cls(**value)


DEFAULT_SIMULATION_CONFIG = asdict(SimulationConfig())


@dataclass(frozen=True)
class SimulationRun:
    run_index: int
    visible_trace: tuple[str, ...]
    fired_transition_ids: tuple[str, ...]
    final_marking: tuple[tuple[str, int], ...]
    completed: bool
    stop_reason: str

    @property
    def total_firing_steps(self):
        return len(self.fired_transition_ids)

    def to_dict(self):
        return {
            **asdict(self),
            "total_firing_steps": self.total_firing_steps,
            "n_visible_events": len(self.visible_trace),
        }


@dataclass(frozen=True)
class SimulationSummary:
    all_variants: Counter
    completed_variants: Counter
    n_completed: int
    fired_transition_ids: frozenset
    dfg: Counter
    eventually_follows: frozenset


@dataclass(frozen=True)
class SimulationResult:
    config: SimulationConfig
    model_fingerprint: str
    transition_labels: tuple[tuple[str, str | None], ...]
    runs: tuple[SimulationRun, ...]

    def __post_init__(self):
        if len(self.runs) != self.config.n_simulations:
            raise ValueError("Simulation result must retain every configured run")
        for index, run in enumerate(self.runs):
            if run.run_index != index or run.stop_reason not in STOP_REASONS:
                raise ValueError("Invalid simulation run index or stop reason")
            if run.completed != (run.stop_reason == "final_marking_reached"):
                raise ValueError("Completion status must agree with the recorded stop reason")

    @cached_property
    def summary(self):
        all_variants, completed_variants = Counter(), Counter()
        fired = set()
        for run in self.runs:
            all_variants[run.visible_trace] += 1
            if run.completed:
                completed_variants[run.visible_trace] += 1
            fired.update(run.fired_transition_ids)
        dfg = Counter()
        for variant, frequency in all_variants.items():
            for pair in zip(variant, variant[1:]):
                dfg[pair] += frequency
        return SimulationSummary(
            all_variants,
            completed_variants,
            sum(completed_variants.values()),
            frozenset(fired),
            dfg,
            frozenset(eventually_follows_pairs(all_variants)),
        )

    def to_dict(self, include_runs=True):
        record = {
            "simulator_version": SIMULATOR_VERSION,
            "config": asdict(self.config),
            "model_fingerprint": self.model_fingerprint,
            "transition_order": "ascending unique transition.name; local RNG seeded once per batch",
            "transition_labels": dict(self.transition_labels),
            "n_runs": len(self.runs),
            "n_completed": sum(run.completed for run in self.runs),
            "stop_reason_counts": {
                reason: sum(run.stop_reason == reason for run in self.runs)
                for reason in STOP_REASONS
            },
        }
        if include_runs:
            record["runs"] = [run.to_dict() for run in self.runs]
        return record


@dataclass(frozen=True)
class _CompiledModel:
    place_names: tuple
    transitions: tuple
    initial: tuple
    final: tuple
    requirements: tuple
    productions: tuple
    fingerprint: str


def _compile_model(net, model):
    """Compile token semantics from net.arcs, aggregating parallel arc weights."""
    from pm4py.objects.petri_net.obj import PetriNet

    def ordered(nodes, kind):
        names = [node.name for node in nodes]
        if any(not isinstance(name, str) for name in names) or len(set(names)) != len(names):
            raise ValueError(
                f"Simulation requires unique string {kind} names (transition IDs are not labels)"
            )
        return tuple(sorted(nodes, key=lambda node: node.name))

    places = ordered(model.places, "place")
    transitions = ordered(model.transitions, "transition")
    place_indices = {place: i for i, place in enumerate(places)}
    transition_indices = {transition: i for i, transition in enumerate(transitions)}
    requirements = [Counter() for _ in transitions]
    productions = [Counter() for _ in transitions]
    for arc in net.arcs:
        if type(arc) is not PetriNet.Arc or arc.properties.get("arctype") is not None:
            raise ValueError(
                "Simulation supports ordinary P/T arcs; reset/inhibitor arcs are not supported"
            )
        if isinstance(arc.weight, bool) or not isinstance(arc.weight, Integral) or arc.weight <= 0:
            raise ValueError("Simulation arc weights must be positive integers")
        if arc.source in model.places:
            requirements[transition_indices[arc.target]][place_indices[arc.source]] += int(
                arc.weight
            )
        else:
            productions[transition_indices[arc.source]][place_indices[arc.target]] += int(
                arc.weight
            )
    requirements = tuple(tuple(sorted(counts.items())) for counts in requirements)
    productions = tuple(tuple(sorted(counts.items())) for counts in productions)
    initial = tuple(int(model.initial_marking.get(place, 0)) for place in places)
    final = tuple(int(model.final_marking.get(place, 0)) for place in places)
    place_names = tuple(place.name for place in places)
    identity = {
        "places": place_names,
        "transitions": [(t.name, t.label) for t in transitions],
        "requirements": requirements,
        "productions": productions,
        "initial_marking": initial,
        "final_marking": final,
    }
    fingerprint = hashlib.sha256(
        json.dumps(identity, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
    return _CompiledModel(
        place_names, transitions, initial, final, requirements, productions, fingerprint
    )


def _run_simulation(compiled, config):
    random = Random(config.random_seed)
    runs = []
    for run_index in range(config.n_simulations):
        marking = list(compiled.initial)
        visible, fired = [], []
        while True:
            # Exact completion wins over deadlock and both limits, including at step 0.
            if tuple(marking) == compiled.final:
                reason = "final_marking_reached"
                break
            enabled = [
                i
                for i, requirements in enumerate(compiled.requirements)
                if all(marking[place] >= weight for place, weight in requirements)
            ]
            if not enabled:
                reason = "deadlock"
                break
            if len(visible) >= config.max_visible_events:
                reason = "max_visible_events"
                break
            if len(fired) >= config.max_total_firing_steps:
                reason = "max_total_firing_steps"
                break
            index = random.choice(enabled)
            for place, weight in compiled.requirements[index]:
                marking[place] -= weight
            for place, weight in compiled.productions[index]:
                marking[place] += weight
            transition = compiled.transitions[index]
            fired.append(transition.name)
            if transition.label is not None:
                visible.append(transition.label)
        terminal = tuple(
            (name, marking[i]) for i, name in enumerate(compiled.place_names) if marking[i]
        )
        runs.append(
            SimulationRun(
                run_index,
                tuple(visible),
                tuple(fired),
                terminal,
                reason == "final_marking_reached",
                reason,
            )
        )
    return SimulationResult(
        config,
        compiled.fingerprint,
        tuple((t.name, t.label) for t in compiled.transitions),
        tuple(runs),
    )


def obtain_simulation_result(net, model, simulation_config=None, simulation_result=None):
    """Obtain or validate one shared batch, tied to net, markings and config."""
    if simulation_result is not None and not isinstance(simulation_result, SimulationResult):
        raise ValueError("simulation_result must be a SimulationResult")
    config = SimulationConfig.from_value(
        simulation_result.config
        if simulation_result is not None and simulation_config is None
        else simulation_config
    )
    compiled = _compile_model(net, model)
    if simulation_result is not None:
        if (
            simulation_result.config != config
            or simulation_result.model_fingerprint != compiled.fingerprint
        ):
            raise ValueError(
                "Simulation result does not match this model, markings or configuration"
            )
        return simulation_result
    return _run_simulation(compiled, config)


def simulate_model(net, initial_marking, final_marking, simulation_config=None):
    """Run the shared protocol once; no input net, marking or global RNG mutation."""
    model = summarize_model(net, initial_marking, final_marking)
    return obtain_simulation_result(net, model, simulation_config)


def result_from_dict(record):
    """Restore our JSON audit format without generating any new runs."""
    if record.get("simulator_version") != SIMULATOR_VERSION:
        raise ValueError("Unsupported simulation audit version")
    runs = tuple(
        SimulationRun(
            run["run_index"],
            tuple(run["visible_trace"]),
            tuple(run["fired_transition_ids"]),
            tuple((name, int(tokens)) for name, tokens in run["final_marking"]),
            run["completed"],
            run["stop_reason"],
        )
        for run in record["runs"]
    )
    return SimulationResult(
        SimulationConfig.from_value(record["config"]),
        record["model_fingerprint"],
        tuple(sorted(record["transition_labels"].items())),
        runs,
    )
