#!/usr/bin/env python3
"""Create auditable, constrained Petri-net perturbations for a pilot study.

This is deliberately separate from subset discovery. It selects parent models
whose alignment fitness and precision completed, makes one restrictive, one
permissive, and one mixed variant per selected parent, and saves candidates for
``evaluate_subset_candidates.py``. Scores are not used to select parents or
choose mutation operators.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

import pm4py
from pm4py.objects.petri_net.obj import PetriNet
from pm4py.objects.petri_net.utils import check_soundness, petri_utils

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.generate_subset_candidates_current import structural_hash

PARENT_METRICS = ("alignment_fitness", "alignment_precision")
TREATMENTS = ("restrictive", "permissive", "mixed")


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def complete_parents(path: Path) -> list[dict]:
    """Load exactly the models for which both original alignment metrics completed."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    by_id: dict[str, dict[str, dict]] = {}
    for row in rows:
        if row.get("metric") in PARENT_METRICS:
            by_id.setdefault(row["model_id"], {})[row["metric"]] = row
    parents = []
    for model_id, metric_rows in by_id.items():
        if set(metric_rows) != set(PARENT_METRICS) or not all(row.get("status") == "completed" for row in metric_rows.values()):
            continue
        row = metric_rows["alignment_fitness"]
        required = ("dataset", "pnml_file", "algorithm", "variant", "parameters")
        if not all(row.get(field) for field in required):
            continue
        if not Path(row["pnml_file"]).is_file():
            continue
        parents.append({field: row.get(field, "") for field in (
            "model_id", "dataset", "origin", "source_id", "configuration_id", "algorithm", "variant", "parameters", "pnml_file"
        )})
    return parents


def visible_transitions(net: PetriNet) -> list[PetriNet.Transition]:
    return [transition for transition in net.transitions if transition.label is not None]


def relabel_visible_transition(net: PetriNet, rng: random.Random, token: str, excluded: set[str]) -> dict:
    candidates = [transition for transition in visible_transitions(net) if str(transition.name) not in excluded]
    if not candidates:
        raise ValueError("No visible transition is available for a restrictive mutation")
    transition = rng.choice(candidates)
    excluded.add(str(transition.name))
    old_label = transition.label
    transition.label = f"__synthetic_unobserved_{token}__"
    return {"operator": "relabel_visible_transition", "transition": str(transition.name), "old_label": old_label}


def add_silent_bypass(net: PetriNet, rng: random.Random, token: str, excluded: set[str]) -> dict:
    """Add a local tau alternative around a simple visible transition.

    The operation preserves the original route and introduces a route that can
    skip one visible activity.  A post-mutation easy-soundness check remains
    mandatory because arbitrary discovered nets need not be block structured.
    """
    candidates = [
        transition for transition in visible_transitions(net)
        if str(transition.name) not in excluded
        and len(transition.in_arcs) == 1 and len(transition.out_arcs) == 1
        and isinstance(next(iter(transition.in_arcs)).source, PetriNet.Place)
        and isinstance(next(iter(transition.out_arcs)).target, PetriNet.Place)
    ]
    if not candidates:
        raise ValueError("No simple visible transition is available for a permissive mutation")
    transition = rng.choice(candidates)
    excluded.add(str(transition.name))
    source = next(iter(transition.in_arcs)).source
    target = next(iter(transition.out_arcs)).target
    bypass = PetriNet.Transition(f"tau_bypass_{token}", None)
    net.transitions.add(bypass)
    petri_utils.add_arc_from_to(source, bypass, net)
    petri_utils.add_arc_from_to(bypass, target, net)
    return {"operator": "add_silent_bypass", "transition": str(transition.name), "bypass": str(bypass.name)}


def mutate(parent: dict, treatment: str, intensity: int, rng: random.Random, token: str):
    net, initial, final = pm4py.read_pnml(parent["pnml_file"])
    net, initial, final = copy.deepcopy((net, initial, final))
    operations, used_transitions = [], set()
    for operation_no in range(1, intensity + 1):
        operation_token = f"{token}_{operation_no}"
        if treatment in {"restrictive", "mixed"}:
            operations.append(relabel_visible_transition(net, rng, operation_token, used_transitions))
        if treatment in {"permissive", "mixed"}:
            operations.append(add_silent_bypass(net, rng, operation_token, used_transitions))
    if not check_soundness.check_easy_soundness_net_in_fin_marking(net, initial, final):
        raise ValueError("easy_soundness_failed")
    return net, initial, final, operations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parents-results", type=Path, required=True, help="Long-form results.csv containing the four metrics.")
    parser.add_argument("--output", type=Path, required=True, help="New, empty augmentation output directory.")
    parser.add_argument("--parent-count", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--treatments", default=",".join(TREATMENTS),
                        help="Comma-separated mutation treatments (default: all three).")
    parser.add_argument("--mixed-intensities", default="1",
                        help="Comma-separated operation counts for mixed variants (default: 1).")
    args = parser.parse_args()
    if args.parent_count <= 0:
        parser.error("--parent-count must be positive")
    treatments = tuple(item for item in args.treatments.split(",") if item)
    if not treatments or any(item not in TREATMENTS for item in treatments) or len(set(treatments)) != len(treatments):
        parser.error(f"--treatments must be a non-empty, duplicate-free subset of: {', '.join(TREATMENTS)}")
    try:
        mixed_intensities = tuple(int(item) for item in args.mixed_intensities.split(",") if item)
    except ValueError:
        parser.error("--mixed-intensities must contain positive integers")
    if not mixed_intensities or any(item <= 0 for item in mixed_intensities) or len(set(mixed_intensities)) != len(mixed_intensities):
        parser.error("--mixed-intensities must contain distinct positive integers")
    if not args.parents_results.is_file():
        parser.error(f"Missing parent results: {args.parents_results}")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    parents = complete_parents(args.parents_results)
    if len(parents) < args.parent_count:
        parser.error(f"Only {len(parents)} fully evaluated parents are available")
    rng = random.Random(args.seed)
    selected = rng.sample(parents, args.parent_count)
    variant_specs = [(treatment, intensity)
                     for treatment in treatments
                     for intensity in (mixed_intensities if treatment == "mixed" else (1,))]
    pnml_dir = args.output / "pnml"
    pnml_dir.mkdir(parents=True)
    rows, seen, rejected = [], set(), Counter()
    for parent_no, parent in enumerate(selected, 1):
        for variant_no, (treatment, intensity) in enumerate(variant_specs, 1):
            token = f"{parent_no}_{treatment}_i{intensity}_{rng.randrange(10**12):012d}"
            try:
                net, initial, final, operations = mutate(parent, treatment, intensity, rng, token)
                key = structural_hash(net, initial, final)
                scoped_key = (parent["dataset"], key)
                if scoped_key in seen:
                    rejected["duplicate_structural_hash"] += 1
                    continue
                seen.add(scoped_key)
                model_id = f"{parent['dataset']}__synthetic__{key}"
                pnml_file = pnml_dir / f"{model_id}.pnml"
                pm4py.write_pnml(net, initial, final, str(pnml_file))
                rows.append({
                    "merged_model_id": model_id,
                    "dataset": parent["dataset"],
                    "origin": "synthetic_perturbation",
                    "source_id": parent["model_id"],
                    "configuration_id": f"synthetic_{treatment}_intensity_{intensity}",
                    "algorithm": parent["algorithm"],
                    "variant": parent["variant"],
                    "parameters": parent["parameters"],
                    "structural_hash": key,
                    "pnml_file": str(pnml_file.resolve()),
                    "parent_model_id": parent["model_id"],
                    "mutation_treatment": treatment,
                    "mutation_intensity": intensity,
                    "mutation_operations": json.dumps(operations, sort_keys=True),
                    "random_seed": args.seed,
                })
            except Exception as error:
                rejected[f"{treatment}_intensity_{intensity}: {type(error).__name__}: {error}"] += 1
            print(f"PROGRESS_GENERATION parent={parent_no}/{args.parent_count} "
                  f"treatment={variant_no}/{len(variant_specs)} accepted={len(rows)}", flush=True)
    write_csv(args.output / "candidates.csv", rows)
    manifest = {
        "parents_results": str(args.parents_results.resolve()), "parent_count": args.parent_count,
        "seed": args.seed, "treatments": list(treatments), "mixed_intensities": list(mixed_intensities),
        "variant_specs": [{"treatment": treatment, "intensity": intensity} for treatment, intensity in variant_specs],
        "attempted": args.parent_count * len(variant_specs),
        "accepted": len(rows), "rejected": dict(rejected),
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
