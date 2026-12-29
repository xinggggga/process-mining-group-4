#!/usr/bin/env python3
"""Evaluate merged subset candidates in per-model metric order.

Alignment fitness and precision run before token metrics.  A timeout stops the
remaining metrics for that model; completed measurements and skip reasons are
persisted after every metric so a later ``--resume`` only schedules unfinished
work.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import signal
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiment_planning.storage import content_hash
from model_evaluation.io import atomic_json
from model_generation.metadata import THREAD_LIMITS, hardware_snapshot, software_snapshot
from model_generation.runner import stop_group
from model_generation.store import now, read_json


METRICS = ("alignment_fitness", "alignment_precision", "token_fitness", "token_precision")
TERMINAL = {"completed", "timeout", "error", "skipped_after_timeout"}
DEFAULT_ORDER = (
    "road_traffic_fines", "hospital_billing", "sepsis_cases", "wabo_receipt_phase",
    "helpdesk", "bpi_2013_incidents", "bpi_2013_open_problems",
    "bpi_2020_request_for_payment", "bpi_2020_prepaid_travel_cost",
)


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    os.replace(temporary, path)


def load_candidates(path: Path, datasets: dict[str, dict], log_column: str = "dataset"):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    missing = sorted({row["dataset"] for row in rows} - set(datasets))
    if missing:
        raise ValueError(f"Datasets absent from config/datasets.yaml: {', '.join(missing)}")
    for row in rows:
        if log_column == "dataset":
            log_path = ROOT / datasets[row["dataset"]]["file_path"]
        else:
            if not row.get(log_column):
                raise ValueError(f"Candidate row is missing log column {log_column!r}")
            log_path = ROOT / row[log_column]
        model_path = Path(row["pnml_file"])
        if not log_path.is_file():
            raise FileNotFoundError(f"Missing XES for {row['dataset']}: {log_path}")
        if not model_path.is_file():
            raise FileNotFoundError(f"Missing PNML for {row['merged_model_id']}: {model_path}")
        row["log_path"] = str(log_path.resolve())
    return rows


def save_state(path: Path, state: dict):
    atomic_json(path, state)


def metric_result(request: dict, timeout: float, env: dict, cancelled: threading.Event):
    request_path = Path(request["result_path"]).with_suffix(".request.json")
    result_path = Path(request["result_path"])
    atomic_json(request_path, request)
    started = time.perf_counter()
    process = subprocess.Popen(
        [sys.executable, "-m", "model_evaluation.worker", str(request_path)],
        cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        while process.poll() is None:
            if cancelled.is_set():
                stop_group(process)
                return {"status": "interrupted", "value": None, "runtime": None,
                        "total_runtime": time.perf_counter() - started,
                        "error": "Evaluation interrupted by SIGINT/SIGTERM"}
            if time.perf_counter() - started >= timeout:
                stop_group(process)
                result = read_json(result_path) if result_path.exists() else {}
                if result.get("status") != "completed":
                    result.update(status="timeout", value=None, runtime=None,
                                  total_runtime=time.perf_counter() - started,
                                  time_limit_seconds=timeout,
                                  error=f"Metric worker exceeded {timeout:g}s including loading; process group terminated",
                                  finished_at=now())
                    atomic_json(result_path, result)
                return read_json(result_path)
            time.sleep(0.1)
        if not result_path.exists():
            return {"status": "error", "value": None, "runtime": None,
                    "total_runtime": time.perf_counter() - started,
                    "error": f"Worker exited {process.returncode} without a result"}
        return read_json(result_path)
    finally:
        if process.poll() is None:
            stop_group(process)
        request_path.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--metric-timeout", type=float, default=600)
    parser.add_argument("--metrics", default=",".join(METRICS),
                        help="Comma-separated ordered metric subset (default: all four metrics).")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--log-column", default="dataset",
                        help="Candidate column containing a repo-relative scoring XES path; default uses the full dataset log.")
    args = parser.parse_args(argv)
    if args.workers <= 0 or args.metric_timeout <= 0:
        parser.error("workers and metric timeout must be positive")
    metrics = tuple(metric for metric in args.metrics.split(",") if metric)
    if not metrics or any(metric not in METRICS for metric in metrics) or len(set(metrics)) != len(metrics):
        parser.error(f"--metrics must be a non-empty, duplicate-free subset of: {', '.join(METRICS)}")
    if tuple(metric for metric in METRICS if metric in metrics) != metrics:
        parser.error("--metrics must preserve the standard metric order")
    config = yaml.safe_load((ROOT / "config/datasets.yaml").read_text(encoding="utf-8"))
    datasets = {row["dataset_id"]: row for row in config["datasets"]}
    candidates = load_candidates(args.candidates.resolve(), datasets, args.log_column)
    order = {dataset: index for index, dataset in enumerate(DEFAULT_ORDER)}
    candidates.sort(key=lambda row: (order.get(row["dataset"], len(order)), row["merged_model_id"]))
    output = args.output.resolve()
    # The Bash launcher creates ``logs/`` before invoking this program so its
    # tee output has a destination. Treat only an existing run manifest as an
    # actual prior evaluation requiring an explicit resume.
    if (output / "run_info.json").exists() and not args.resume:
        parser.error("Output already contains an evaluation; use --resume")
    output.mkdir(parents=True, exist_ok=True)
    state_dir, work_dir = output / "states", output / "work"
    state_dir.mkdir(exist_ok=True); work_dir.mkdir(exist_ok=True)
    log_hashes = {path: content_hash(path) for path in sorted({row["log_path"] for row in candidates})}
    metadata = {
        "run_id": "subset_evaluation_" + uuid.uuid4().hex,
        "started_at": now(), "candidates": str(args.candidates.resolve()),
        "settings": {"workers": args.workers, "metric_timeout_seconds": args.metric_timeout,
                     "metric_order": list(metrics), "stop_after_alignment_timeout": True,
                     "thread_limits": THREAD_LIMITS},
        "hardware": hardware_snapshot(), "software": software_snapshot(),
    }
    atomic_json(output / "run_info.json", metadata)
    env = {**os.environ, **THREAD_LIMITS, "PYTHONUNBUFFERED": "1",
           "PM4PY_DEFAULT_IS_THREADING_MANAGEMENT_ENABLED": "False",
           "PYTHONPATH": str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    lock, progress = threading.Lock(), {"started": 0, "models": 0, "metrics": 0}
    cancelled = threading.Event()

    def request_stop(signum, _frame):
        if not cancelled.is_set():
            print(f"Received signal {signum}; terminating active metric workers and preserving checkpoints...", flush=True)
        cancelled.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    def run_model(candidate):
        model_id = candidate["merged_model_id"]
        if cancelled.is_set():
            return None
        with lock:
            progress["started"] += 1
            print(f"STARTED models={progress['started']}/{len(candidates)} dataset={candidate['dataset']}", flush=True)
        state_path = state_dir / f"{model_id}.json"
        state = read_json(state_path) if state_path.exists() else {
            "model_id": model_id, "dataset": candidate["dataset"], "origin": candidate["origin"],
            "source_id": candidate["source_id"], "configuration_id": candidate["configuration_id"],
            "algorithm": candidate["algorithm"], "variant": candidate["variant"],
            "parameters": candidate["parameters"], "structural_hash": candidate["structural_hash"],
            "pnml_file": candidate["pnml_file"], "log_path": candidate["log_path"], "metrics": {},
        }
        model_hash = state.get("model_hash") or content_hash(candidate["pnml_file"])
        state["model_hash"] = model_hash
        for index, metric in enumerate(metrics):
            if cancelled.is_set():
                save_state(state_path, state)
                return state
            existing = state["metrics"].get(metric, {})
            if existing.get("status") in TERMINAL:
                continue
            request = {
                "evaluation_id": metadata["run_id"], "root": str(ROOT), "metric": metric,
                "result_path": str(work_dir / model_id / f"{metric}.json"), "settings": metadata["settings"],
                "experiment": {"experiment_id": model_id, "file_path": str(Path(candidate["log_path"]).relative_to(ROOT)),
                               "dataset_content_hash": log_hashes[candidate["log_path"]], "model_path": candidate["pnml_file"],
                               "model_hash": model_hash},
            }
            result = metric_result(request, args.metric_timeout, env, cancelled)
            state["metrics"][metric] = result
            if result.get("status") == "interrupted":
                save_state(state_path, state)
                return state
            if result.get("status") == "timeout":
                for later in metrics[index + 1:]:
                    state["metrics"].setdefault(later, {"status": "skipped_after_timeout", "value": None,
                        "runtime": None, "total_runtime": None, "blocked_by": metric,
                        "error": f"Not run because {metric} timed out"})
                save_state(state_path, state)
                break
            save_state(state_path, state)
        with lock:
            progress["models"] += 1
            progress["metrics"] += sum(1 for value in state["metrics"].values() if value.get("status") in TERMINAL)
            print(f"PROGRESS models={progress['models']}/{len(candidates)} metrics={progress['metrics']}/{len(candidates)*len(metrics)} dataset={candidate['dataset']}", flush=True)
        return state

    pending = []
    for candidate in candidates:
        state_path = state_dir / f"{candidate['merged_model_id']}.json"
        state = read_json(state_path) if state_path.exists() else {}
        if all(state.get("metrics", {}).get(metric, {}).get("status") in TERMINAL for metric in metrics):
            progress["models"] += 1
            progress["metrics"] += len(metrics)
        else:
            pending.append(candidate)
    print(f"Starting {len(pending)} unfinished models; {progress['models']} already terminal", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(run_model, candidate) for candidate in pending]):
            future.result()
    rows = []
    for path in sorted(state_dir.glob("*.json")):
        state = read_json(path)
        for metric in metrics:
            result = state["metrics"].get(metric, {"status": "pending"})
            rows.append({key: state.get(key, "") for key in ("model_id", "dataset", "origin", "source_id", "configuration_id", "algorithm", "variant", "parameters", "structural_hash", "pnml_file", "model_hash", "log_path")}
                        | {"metric": metric, **result})
    write_csv(output / "results.csv", rows)
    metadata.update(finished_at=now(), status="finished", models=len(candidates), metric_rows=len(rows))
    if cancelled.is_set():
        metadata["status"] = "interrupted"
    atomic_json(output / "run_info.json", metadata)
    print(("Interrupted" if cancelled.is_set() else "Finished") + f": {output / 'results.csv'}", flush=True)
    return 130 if cancelled.is_set() else 0


if __name__ == "__main__":
    raise SystemExit(main())
