#!/usr/bin/env python3
"""Merge subset models with existing full-log models, deduplicated per dataset.

No discovery or conformance calculation is performed.  Existing full-log
models are admitted only when their recorded discovery runtime is within the
requested cap; PNML is read solely to compute the same structural hash used by
the subset generator.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import pm4py

ROOT = Path(__file__).resolve().parents[1]
# This file is invoked by path from the Bash launcher. In that case Python
# places ``scripts/`` rather than the repository root on sys.path, so the
# sibling module is otherwise not importable as ``scripts.<module>``.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.generate_subset_candidates_current import structural_hash

DEFAULT_RESULTS = [
    ROOT / "model_artifacts/evaluation-existing-10min-20261129/records/results.csv",
    ROOT / "model_artifacts/completion-existing-three-20261202-203000/records/results.csv",
    ROOT / "model_artifacts/expanded-datasets-discovery-20261203-034922/records/results.csv",
    ROOT / "model_artifacts/expanded-datasets-discovery-20261204-143122/records/results.csv",
]


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(field for row in rows for field in row))
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def full_log_candidates(dataset, result_paths, max_seconds):
    """Read already-created full-log PNMLs that meet the historic cap."""
    seen_configurations = set()
    candidates = []
    for result_path in result_paths:
        for row in read_csv(result_path):
            if row.get("dataset") != dataset or row.get("status") != "completed":
                continue
            if float(row["discovery_runtime_seconds"]) > max_seconds:
                continue
            configuration = (row["algorithm"], row["variant"], row["parameters"])
            if configuration in seen_configurations:
                continue
            seen_configurations.add(configuration)
            pnml_path = result_path.parent.parent / row["model_file"]
            if not pnml_path.is_file():
                raise FileNotFoundError(f"Historical PNML is missing: {pnml_path}")
            net, initial, final = pm4py.read_pnml(str(pnml_path))
            candidates.append({
                "dataset": dataset,
                "origin": "existing_full_log",
                "source_id": "full_log",
                "configuration_id": "",
                "algorithm": row["algorithm"],
                "variant": row["variant"],
                "parameters": row["parameters"],
                "baseline_discovery_seconds": row["discovery_runtime_seconds"],
                "pnml_file": str(pnml_path.resolve()),
                "structural_hash": structural_hash(net, initial, final),
            })
    return candidates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset-root", type=Path, required=True,
                        help="Output directory created by run_subset_only_candidates.sh")
    parser.add_argument("--full-max-seconds", type=float, default=5.0)
    parser.add_argument("--results", type=Path, nargs="+", default=DEFAULT_RESULTS)
    parser.add_argument("--output", type=Path, help="Defaults to <subset-root>/merged-with-full-cap<N>")
    parser.add_argument("--resume", action="store_true", help="Allow rewriting an existing merge output directory.")
    args = parser.parse_args()
    if args.full_max_seconds <= 0:
        raise ValueError("--full-max-seconds must be positive")
    if not args.subset_root.is_dir():
        raise FileNotFoundError(args.subset_root)
    for path in args.results:
        if not path.is_file():
            raise FileNotFoundError(path)
    output = args.output or args.subset_root / f"merged-with-full-cap{args.full_max_seconds:g}"
    output.mkdir(parents=True, exist_ok=args.resume)

    dataset_dirs = sorted(path for path in args.subset_root.iterdir() if (path / "all_candidates.csv").is_file())
    if not dataset_dirs:
        raise ValueError(f"No completed dataset all_candidates.csv files under {args.subset_root}")
    merged, provenance = [], []
    for dataset_dir in dataset_dirs:
        dataset = dataset_dir.name
        subset = read_csv(dataset_dir / "all_candidates.csv")
        candidates = full_log_candidates(dataset, args.results, args.full_max_seconds)
        for row in subset:
            if row.get("status") != "completed":
                continue
            pnml_path = Path(row["pnml_file"])
            if not pnml_path.is_file():
                raise FileNotFoundError(f"Subset PNML is missing: {pnml_path}")
            net, initial, final = pm4py.read_pnml(str(pnml_path))
            candidates.append({
                "dataset": dataset,
                "origin": "subset",
                "source_id": row.get("source_id", ""),
                "configuration_id": row.get("configuration_id", ""),
                "algorithm": row.get("algorithm", ""),
                "variant": row.get("variant", ""),
                "parameters": row.get("parameters", ""),
                "baseline_discovery_seconds": "",
                "pnml_file": str(pnml_path.resolve()),
                "structural_hash": structural_hash(net, initial, final),
            })

        first = {}
        for candidate in candidates:
            key = candidate["structural_hash"]
            candidate["included"] = key not in first
            if candidate["included"]:
                candidate["merged_model_id"] = f"{dataset}__{key}"
                first[key] = candidate
            else:
                candidate["merged_model_id"] = first[key]["merged_model_id"]
            provenance.append(candidate)
        merged.extend(first.values())
        print(f"{dataset}: {len(candidates)} inputs -> {len(first)} unique models", flush=True)

    write_csv(output / "merged_unique_models.csv", merged)
    write_csv(output / "merge_provenance.csv", provenance)
    manifest = {
        "subset_root": str(args.subset_root.resolve()),
        "full_max_seconds": args.full_max_seconds,
        "results": [str(path.resolve()) for path in args.results],
        "datasets": [path.name for path in dataset_dirs],
        "unique_models": len(merged),
    }
    (output / "merge_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Merged {len(merged)} dataset-scoped unique models: {output}", flush=True)


if __name__ == "__main__":
    main()
