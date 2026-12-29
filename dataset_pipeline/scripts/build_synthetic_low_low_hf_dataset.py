#!/usr/bin/env python3
"""Build a self-contained Hugging Face package for synthetic low-low models."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CORE = ("alignment_fitness", "alignment_precision", "token_fitness", "token_precision")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def read_results(path: Path, origin: str | None = None, low_low: bool = False) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    grouped: dict[str, dict[str, dict]] = {}
    for row in rows:
        grouped.setdefault(row["model_id"], {})[row["metric"]] = row
    selected = []
    for model_id, metrics in grouped.items():
        if set(metrics) != set(CORE):
            continue
        if any(metrics[name].get("status") != "completed" for name in CORE):
            continue
        if origin is not None and metrics["alignment_fitness"].get("origin") != origin:
            continue
        fitness = float(metrics["alignment_fitness"]["value"])
        precision = float(metrics["alignment_precision"]["value"])
        if low_low and (fitness >= 0.5 or precision >= 0.5):
            continue
        selected.append({"model_id": model_id, "metrics": metrics})
    selected.sort(key=lambda item: item["model_id"])
    return selected


def copy_once(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if sha256(source) != sha256(destination):
            raise RuntimeError(f"Destination collision with different content: {destination}")
        return
    shutil.copy2(source, destination)


def copy_gzip_once(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return
    with source.open("rb") as source_handle, gzip.open(destination, "wb", compresslevel=6) as destination_handle:
        shutil.copyfileobj(source_handle, destination_handle)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "model_artifacts/synthetic-random-intensity-3000-20261215-v2/evaluation/results.csv")
    parser.add_argument("--base-results", type=Path, default=ROOT / "model_artifacts/subset-source-v3/results.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Output already exists; choose a new directory: {args.output}")

    base = read_results(args.base_results, origin="subset")
    selected = read_results(args.results, origin="synthetic_random_perturbation", low_low=True)
    if len(base) != 5691 or len(selected) != 518:
        raise SystemExit(f"Expected 5691 base subset and 518 synthetic low-low models, found {len(base)} and {len(selected)}")
    selected = base + selected

    models_dir = args.output / "models"
    traces_dir = args.output / "traces"
    models_dir.mkdir(parents=True)
    traces_dir.mkdir()

    records: list[dict] = []
    copied_logs: dict[str, str] = {}
    for item in selected:
        model_id = item["model_id"]
        metrics = item["metrics"]
        alignment = metrics["alignment_fitness"]
        candidate = {
            "model_id": model_id,
            "dataset": alignment["dataset"],
            "origin": alignment["origin"],
            "source_id": alignment["source_id"],
            "parent_model_id": alignment.get("parent_model_id", "") if alignment["origin"] != "synthetic_random_perturbation" else alignment["source_id"],
            "algorithm": alignment["algorithm"],
            "variant": alignment["variant"],
            "parameters": alignment["parameters"],
            "mutation_intensity": alignment.get("configuration_id", "").rsplit("_", 1)[-1] if alignment["origin"] == "synthetic_random_perturbation" else "",
            "structural_hash": alignment["structural_hash"],
            "model_hash": alignment.get("model_hash", ""),
            "random_seed": "20261215",
            "alignment_fitness": alignment["value"],
            "alignment_precision": metrics["alignment_precision"]["value"],
            "token_fitness": metrics["token_fitness"]["value"],
            "token_precision": metrics["token_precision"]["value"],
            "alignment_fitness_status": alignment["status"],
            "alignment_precision_status": metrics["alignment_precision"]["status"],
            "token_fitness_status": metrics["token_fitness"]["status"],
            "token_precision_status": metrics["token_precision"]["status"],
            "alignment_fitness_runtime_seconds": alignment["runtime"],
            "alignment_precision_runtime_seconds": metrics["alignment_precision"]["runtime"],
            "token_fitness_runtime_seconds": metrics["token_fitness"]["runtime"],
            "token_precision_runtime_seconds": metrics["token_precision"]["runtime"],
        }
        denominator = float(candidate["alignment_fitness"]) + float(candidate["alignment_precision"])
        candidate["alignment_f1"] = str(
            2 * float(candidate["alignment_fitness"]) * float(candidate["alignment_precision"])
            / denominator if denominator else 0.0
        )

        model_source = Path(alignment["pnml_file"])
        model_destination = models_dir / alignment["dataset"] / f"{model_id}.pnml"
        copy_once(model_source, model_destination)
        candidate["model_file"] = str(model_destination.relative_to(args.output))

        log_source = Path(alignment["log_path"])
        log_key = str(log_source.resolve())
        if log_key not in copied_logs:
            log_destination = traces_dir / alignment["dataset"] / f"{log_source.name}.gz"
            copy_gzip_once(log_source, log_destination)
            copied_logs[log_key] = str(log_destination.relative_to(args.output))
        candidate["event_log_file"] = copied_logs[log_key]
        candidate["event_log_sha256"] = sha256(log_source)
        candidate["model_sha256"] = sha256(model_source)
        records.append(candidate)

    fields = list(dict.fromkeys(key for row in records for key in row))
    with (args.output / "data.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

    manifest = {
        "task": "predict_alignment_fitness_and_alignment_precision_from_event_log_and_process_model",
        "selection": "all 5691 completed subset records plus 518 synthetic records with alignment_fitness < 0.5 and alignment_precision < 0.5",
        "records": len(records),
        "unique_models": len({row["model_sha256"] for row in records}),
        "unique_event_logs": len(copied_logs),
        "source_results": [str(args.base_results.resolve()), str(args.results.resolve())],
        "source_run": ["subset-source-v3", "synthetic-random-intensity-3000-20261215-v2"],
        "source_seed": 20261215,
        "targets": ["alignment_fitness", "alignment_precision"],
        "additional_scores": ["token_fitness", "token_precision", "alignment_f1"],
        "files": ["data.csv", "models/", "traces/", "README.md", "manifest.json"],
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    readme = """# Process-model alignment training dataset\n\nThis package contains 5,691 completed subset-discovery records plus 518 structurally unique synthetic low-low Petri-net augmentations, paired with their exact subset event logs.\n\nThe intended supervised task is to predict the two target scores from the paired event log and process model:\n\n- `alignment_fitness`\n- `alignment_precision`\n\nEvery row in `data.csv` has completed finite values for both targets and also includes `token_fitness`, `token_precision`, and the derived `alignment_f1`. The raw PNML file is referenced by `model_file`, and the corresponding XES event log is referenced by `event_log_file`; both paths are relative to this package.\n\nThe 5,691 base records are completed subset models. The additional 518 records were selected from the random perturbation scoring run using `alignment_fitness < 0.5` and `alignment_precision < 0.5`; they are synthetic augmentation examples, not independent process-discovery runs.\n"""
    (args.output / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
