"""Extract a manifest in parallel, checkpointing one group per distinct log."""

import argparse
import csv
import gzip
import hashlib
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path
from time import perf_counter

from ..catalog.schema import (
    EVENT_LOG_FEATURES,
    EXTRACTOR_VERSION,
    FEATURE_DEFINITIONS,
    FEATURE_NAMES,
    LOG_MODEL_FEATURES,
    PROCESS_MODEL_FEATURES,
)
from ..features.log import prepare_features, summarize_log
from ..simulation.simulator import SIMULATOR_VERSION, SimulationConfig
from ..utils.io import atomic_json, atomic_write, iter_xes_traces, read_pnml, write_csv
from .extract import prepare_pair
from .timing import measure_features

PAIR_FEATURES = PROCESS_MODEL_FEATURES + LOG_MODEL_FEATURES
DIAGNOSTICS = (
    "extraction_status",
    "extraction_error",
    "feature_missing_count",
    "feature_cache_reused",
    "simulation_record_file",
)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    """Manifest checksums for gzipped XES refer to the uncompressed XML."""
    path = Path(path)
    if path.name.endswith(".xes.gz"):
        with gzip.open(path, "rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
    else:
        actual = digest(path)
    if actual != expected.removeprefix("sha256:"):
        raise ValueError(f"Input SHA256 mismatch: {path}")


def checked_input(root, row, kind):
    path = (root / row[kind + "_file"]).resolve()
    if root not in path.parents:
        raise ValueError(f"Input path escapes dataset: {path}")
    verify(path, row[kind + "_sha256"])
    return path


def read_manifest(source, limit):
    with source.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames or [], list(reader)[:limit]
    required = {
        "model_id",
        "dataset",
        "origin",
        "model_file",
        "event_log_file",
        "model_sha256",
        "event_log_sha256",
    }
    if missing := required - set(fields):
        raise ValueError(f"Missing manifest columns: {sorted(missing)}")
    if set(fields).intersection(FEATURE_NAMES + DIAGNOSTICS):
        raise ValueError("Source columns collide with extraction output")
    if not rows or len({r["model_id"] for r in rows}) != len(rows):
        raise ValueError("Expected a nonempty manifest with unique model IDs")
    groups = defaultdict(list)
    for row in rows:
        key = row["model_id"]
        if not key or "/" in key or "\\" in key:
            raise ValueError(f"Invalid model ID: {key!r}")
        group = groups[row["event_log_file"]]
        if group and group[0]["event_log_sha256"] != row["event_log_sha256"]:
            raise ValueError("Inconsistent SHA256 for a shared log")
        group.append(row)
    return rows, groups


def measure(names, prepare):
    """Keep preparation outside scalar timers and retain failed rows for diagnosis."""
    start = perf_counter()
    try:
        evaluators = prepare()
        if set(evaluators) != set(names):
            raise ValueError("Feature definitions and evaluators disagree")
        elapsed = perf_counter() - start
        values, timings = measure_features(evaluators, {})
        errors = [t["error"] for t in timings if t["error"]]
    except Exception as exc:
        elapsed = perf_counter() - start
        errors = [f"{type(exc).__name__}: {exc}"]
        values = {}
        timings = [
            dict(
                feature_name=name,
                status="failed",
                error=errors[0],
                feature_runtime_seconds=None,
                is_missing=True,
            )
            for name in names
        ]
    return dict(values=values, timings=timings, error="; ".join(errors), seconds=elapsed)


def load_checkpoint(path, rows, dataset, output):
    """Recheck source and optional audit files before trusting completed work."""
    try:
        with gzip.open(path, "rt") as stream:
            data = json.load(stream)
        checked_input(dataset, rows[0], "event_log")
        for row in rows:
            checked_input(dataset, row, "model")
            record = data["models"][row["model_id"]]
            if record["audit"]:
                verify(output / record["audit"], record["audit_sha256"])
        return data
    except (OSError, EOFError, ValueError, KeyError):
        return None


def process_log(rows, *, dataset, output, config, save_simulation):
    first = rows[0]
    key = hashlib.sha256(first["event_log_file"].encode()).hexdigest()
    checkpoint = output / "cache" / (key + ".json.gz")
    if checkpoint.exists():
        cached = load_checkpoint(checkpoint, rows, dataset, output)
        if cached is not None:
            return cached, True

    log = None

    def prepare_log():
        nonlocal log
        path = checked_input(dataset, first, "event_log")
        log = summarize_log(iter_xes_traces(path))
        return prepare_features(log)

    log_record = measure(EVENT_LOG_FEATURES, prepare_log)
    models = {}
    for row in rows:
        model_id = row["model_id"]
        audit = f"simulation/{model_id}.json.gz" if save_simulation else ""

        def prepare_model():
            if log is None:
                raise ValueError("Log unavailable")
            path = checked_input(dataset, row, "model")
            evaluators, result = prepare_pair(log, *read_pnml(path), simulation_config=config)
            if audit:
                payload = json.dumps(result.to_dict(), allow_nan=False).encode()
                atomic_write(output / audit, gzip.compress(payload, compresslevel=3))
            return evaluators

        record = measure(PAIR_FEATURES, prepare_model)
        record["audit"] = audit if audit and record["values"] else ""
        if record["audit"]:
            record["audit_sha256"] = digest(output / audit)
        models[model_id] = record

    data = dict(log=log_record, models=models)
    if not log_record["error"] and all(not rec["error"] for rec in models.values()):
        atomic_write(checkpoint, gzip.compress(json.dumps(data, allow_nan=False).encode(), 1))
    return data, False


def export(output, rows, groups, results):
    """Join by ID, preserving the original manifest order even for interleaved logs."""
    logs, models, timings, preparations = {}, {}, [], []

    def add_measurements(record, path, model_id, reused):
        context = dict(event_log_file=path, model_id=model_id, cache_reused=reused)
        preparations.append(dict(**context, preparation_runtime_seconds=record["seconds"]))
        for t in record["timings"]:
            scope = FEATURE_DEFINITIONS[t["feature_name"]]["group"]
            timings.append(dict(**context, feature_scope=scope, **t))

    for (path, group), (data, reused) in zip(groups.items(), results, strict=True):
        log = data["log"]
        add_measurements(log, path, "", reused)
        logs[path] = dict(
            event_log_file=path,
            event_log_sha256=group[0]["event_log_sha256"],
            dataset=group[0]["dataset"],
            **log["values"],
            status="failed" if log["error"] else "success",
            error=log["error"],
        )
        for model_id, record in data["models"].items():
            add_measurements(record, path, model_id, reused)
            values = {**log["values"], **record["values"]}
            error = "; ".join(filter(None, [log["error"], record["error"]]))
            status = "success" if not error else ("partial" if values else "failed")
            models[model_id] = dict(
                **values,
                extraction_status=status,
                extraction_error=error,
                feature_missing_count=sum(values.get(k) is None for k in FEATURE_NAMES),
                feature_cache_reused=reused,
                simulation_record_file=record["audit"],
            )

    write_csv(
        output / "features.csv",
        [*rows[0], *FEATURE_NAMES, *DIAGNOSTICS],
        ({**row, **models[row["model_id"]]} for row in rows),
    )
    write_csv(
        output / "log_features.csv",
        ["event_log_file", "event_log_sha256", "dataset", *EVENT_LOG_FEATURES, "status", "error"],
        logs.values(),
    )
    write_csv(output / "feature_runtimes.csv", list(timings[0]), timings)
    write_csv(output / "shared_preparation_runtimes.csv", list(preparations[0]), preparations)
    summary = dict(
        n_rows=len(rows),
        n_logs=len(logs),
        n_feature_timing_rows=len(timings),
        expected_feature_timing_rows=len(logs) * len(EVENT_LOG_FEATURES)
        + len(rows) * len(PAIR_FEATURES),
        status_counts=dict(Counter(r["extraction_status"] for r in models.values())),
        missing_by_feature={
            k: sum(r.get(k) is None for r in models.values()) for k in FEATURE_NAMES
        },
        cached_models=sum(r["feature_cache_reused"] for r in models.values()),
    )
    atomic_json(output / "summary.json", summary)
    return summary


def run_batch(
    dataset, output, *, config=None, limit=None, workers=1, resume=False, save_simulation=False
):
    dataset, output = Path(dataset).resolve(), Path(output).resolve()
    if output == dataset or dataset in output.parents:
        raise ValueError("Output must be outside the input dataset")
    if workers < 1 or (limit is not None and limit < 1):
        raise ValueError("Workers and model limit must be positive")
    source = dataset / "data.csv"
    config = SimulationConfig.from_value(config)
    rows, groups = read_manifest(source, limit)
    identity = dict(
        manifest_sha256=digest(source),
        limit=limit,
        config=asdict(config),
        save_simulation=save_simulation,
        features=list(FEATURE_NAMES),
        extractor=EXTRACTOR_VERSION,
        simulator=SIMULATOR_VERSION,
        format=3,
    )
    info = output / "run_info.json"
    if resume:
        if not info.exists() or json.loads(info.read_text()) != identity:
            raise ValueError(
                "Incompatible checkpoint. Use the same settings or a new output directory."
            )
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("Output is not empty. Use --resume or a new directory.")
        atomic_json(info, identity)

    job = partial(
        process_log, dataset=dataset, output=output, config=config, save_simulation=save_simulation
    )
    if workers == 1 or len(groups) == 1:
        return export(output, rows, groups, map(job, groups.values()))
    with ProcessPoolExecutor(max_workers=min(workers, len(groups))) as pool:
        return export(output, rows, groups, pool.map(job, groups.values()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/process-model-alignment"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--simulation-config", type=Path)
    parser.add_argument("--limit-models", type=int)
    parser.add_argument(
        "--save-simulation", action="store_true", help="Save full compressed simulation traces"
    )
    parser.add_argument(
        "--resume", action="store_true", help="Reuse successful log groups from this output"
    )
    args = parser.parse_args(argv)
    config = json.loads(args.simulation_config.read_text()) if args.simulation_config else None
    summary = run_batch(
        args.dataset,
        args.output,
        config=config,
        limit=args.limit_models,
        workers=args.workers,
        resume=args.resume,
        save_simulation=args.save_simulation,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "missing_by_feature"}))


if __name__ == "__main__":
    main()
