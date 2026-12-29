#!/usr/bin/env python3
"""Deduplicate subset discoveries without requiring historical full-log artifacts."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import pm4py

from scripts.generate_subset_candidates_current import structural_hash


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dataset_dirs = sorted(path for path in args.subset_root.iterdir()
                          if (path / "all_candidates.csv").is_file())
    if not dataset_dirs:
        raise SystemExit(f"No dataset candidate directories under {args.subset_root}")
    args.output.mkdir(parents=True, exist_ok=True)
    merged, provenance = [], []
    for dataset_dir in dataset_dirs:
        dataset = dataset_dir.name
        first: dict[str, dict] = {}
        for row in read_csv(dataset_dir / "all_candidates.csv"):
            if row.get("status") != "completed" or not row.get("pnml_file"):
                continue
            pnml = Path(row["pnml_file"])
            if not pnml.is_file():
                raise FileNotFoundError(pnml)
            net, initial, final = pm4py.read_pnml(str(pnml))
            key = structural_hash(net, initial, final)
            candidate = {
                "dataset": dataset,
                "origin": "subset",
                "source_id": row.get("source_id", ""),
                "configuration_id": row.get("configuration_id", ""),
                "algorithm": row.get("algorithm", ""),
                "variant": row.get("variant", ""),
                "parameters": row.get("parameters", ""),
                "structural_hash": key,
                "pnml_file": str(pnml.resolve()),
            }
            if key not in first:
                candidate["merged_model_id"] = f"{dataset}__{key}"
                first[key] = candidate
                candidate["included"] = True
                merged.append(candidate.copy())
            else:
                candidate["merged_model_id"] = first[key]["merged_model_id"]
                candidate["included"] = False
            provenance.append(candidate)
        print(f"{dataset}: {len(first)} unique subset models", flush=True)
    write_csv(args.output / "merged_unique_models.csv", merged)
    write_csv(args.output / "merge_provenance.csv", provenance)
    (args.output / "merge_manifest.json").write_text(
        json.dumps({"subset_root": str(args.subset_root.resolve()),
                    "origin": "subset_only", "unique_models": len(merged)}, indent=2) + "\n",
        encoding="utf-8")
    print(f"Wrote {len(merged)} unique subset models to {args.output}")


if __name__ == "__main__":
    main()
