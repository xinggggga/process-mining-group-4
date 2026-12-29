#!/usr/bin/env python3
"""Generate 3,000 random Petri-net perturbations in intensity strata."""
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
from pm4py.objects.petri_net.utils import check_soundness

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.generate_synthetic_perturbations import add_silent_bypass, relabel_visible_transition
from scripts.generate_subset_candidates_current import structural_hash

CORE_METRICS = ("alignment_fitness", "alignment_precision", "token_fitness", "token_precision")


def complete_subset_parents(path: Path) -> list[dict]:
    """Keep only subset models with all four core metrics completed."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    grouped = {}
    for row in rows:
        if row.get("origin") != "subset" or "/source_logs/" not in row.get("log_path", ""):
            continue
        grouped.setdefault(row["model_id"], {}).setdefault(row["metric"], row)
    parents = []
    for model_id, metrics in grouped.items():
        if set(metrics) != set(CORE_METRICS) or any(metrics[m].get("status") != "completed" for m in CORE_METRICS):
            continue
        row = metrics["alignment_fitness"]
        required = ("dataset", "pnml_file", "algorithm", "variant", "parameters", "source_id", "log_path")
        if not all(row.get(field) for field in required) or not Path(row["pnml_file"]).is_file():
            continue
        parents.append({field: row.get(field, "") for field in (
            "model_id", "dataset", "origin", "source_id", "configuration_id", "algorithm",
            "variant", "parameters", "pnml_file", "log_path"
        )})
    return parents


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def random_mutation(parent: dict, intensity: int, rng: random.Random, token: str):
    net, initial, final = pm4py.read_pnml(parent["pnml_file"])
    net, initial, final = copy.deepcopy((net, initial, final))
    operations, used_transitions = [], set()
    for operation_no in range(1, intensity + 1):
        operation_token = f"{token}_{operation_no}"
        treatment = rng.choice(("restrictive", "permissive"))
        if treatment == "restrictive":
            operation = relabel_visible_transition(net, rng, operation_token, used_transitions)
        else:
            operation = add_silent_bypass(net, rng, operation_token, used_transitions)
        operation["treatment"] = treatment
        operation["operation_no"] = operation_no
        operations.append(operation)
    if not check_soundness.check_easy_soundness_net_in_fin_marking(net, initial, final):
        raise ValueError("easy_soundness_failed")
    return net, initial, final, operations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parents-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-intensity", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20261215)
    args = parser.parse_args()
    if args.per_intensity <= 0 or args.output.exists():
        parser.error("--per-intensity must be positive and --output must not exist")
    if not args.parents_results.is_file():
        parser.error(f"Missing parent results: {args.parents_results}")

    parents = complete_subset_parents(args.parents_results)
    if not parents:
        parser.error("No subset parents with completed alignment metrics found")
    rng = random.Random(args.seed)
    args.output.mkdir(parents=True)
    (args.output / "pnml").mkdir()
    rows, rejected = [], Counter()
    target_total = args.per_intensity * 10
    for intensity in range(1, 11):
        accepted = 0
        attempts = 0
        while accepted < args.per_intensity:
            attempts += 1
            parent = rng.choice(parents)
            token = f"{intensity}_{accepted + 1}_{rng.randrange(10**12):012d}"
            try:
                net, initial, final, operations = random_mutation(parent, intensity, rng, token)
                key = structural_hash(net, initial, final)
                model_id = f"{parent['dataset']}__synthetic_random_i{intensity}__{key}"
                pnml_file = args.output / "pnml" / f"{model_id}.pnml"
                pm4py.write_pnml(net, initial, final, str(pnml_file))
                rows.append({
                    "merged_model_id": model_id,
                    "dataset": parent["dataset"],
                    "origin": "synthetic_random_perturbation",
                    "source_id": parent["model_id"],
                    "source_log_path": str(Path(parent["log_path"]).resolve().relative_to(ROOT)),
                    "parent_model_id": parent["model_id"],
                    "configuration_id": f"synthetic_random_intensity_{intensity}",
                    "algorithm": parent["algorithm"],
                    "variant": parent["variant"],
                    "parameters": parent["parameters"],
                    "structural_hash": key,
                    "pnml_file": str(pnml_file.resolve()),
                    "mutation_intensity": intensity,
                    "mutation_operations": json.dumps(operations, sort_keys=True),
                    "random_seed": args.seed,
                })
                accepted += 1
            except Exception as error:
                rejected[f"intensity_{intensity}: {type(error).__name__}: {error}"] += 1
            if attempts > args.per_intensity * 100:
                raise RuntimeError(f"Could not reach {args.per_intensity} accepted perturbations at intensity {intensity}")
        print(f"intensity={intensity} accepted={accepted}/{args.per_intensity} attempts={attempts}", flush=True)

    write_csv(args.output / "candidates.csv", rows)
    manifest = {
        "parents_results": str(args.parents_results.resolve()),
        "parent_pool": len(parents), "seed": args.seed,
        "per_intensity": args.per_intensity, "intensities": list(range(1, 11)),
        "total_requested": target_total, "total_accepted": len(rows),
        "operation_types": ["restrictive", "permissive"],
        "operation_sampling": "independent uniform choice per operation",
        "rejected": dict(rejected),
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
