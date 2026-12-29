#!/usr/bin/env python3
"""Discover candidate models from case-level subsamples.

Uses the project's current 55-configuration miner grid.  It deliberately
does not bootstrap cases or compute conformance scores.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import warnings
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import networkx as nx
import numpy as np
import pandas as pd
import pm4py

# NetworkX 3.5 emits this migration note for every directed WL hash.  All
# hashes in a run use the same installed version, so it is not actionable for
# within-run structural de-duplication and would otherwise obscure progress.
warnings.filterwarnings(
    "ignore",
    message=r"The hashes produced for directed graphs changed in version v3\.5.*",
    category=UserWarning,
)
warnings.filterwarnings(
    "ignore",
    message=r"solution from scipy may be unstable\. Please install PuLP.*",
    category=UserWarning,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiment_planning.configuration import algorithm_configurations
from scripts.discovery_core import discover_model

CASE_ID = "case:concept:name"
TIMESTAMP = "time:timestamp"


def floats(value):
    return [float(x) for x in value.split(",") if x]


def integers(value):
    return [int(x) for x in value.split(",") if x]


def subsample(log, case_ids, fraction, seed):
    rng = np.random.default_rng(seed)
    chosen = rng.choice(case_ids, size=math.ceil(len(case_ids) * fraction), replace=False)
    return log.loc[log[CASE_ID].isin(chosen)].copy().sort_values([CASE_ID, TIMESTAMP], kind="stable")


def structural_hash(net, initial, final):
    graph = nx.DiGraph()
    for i, place in enumerate(net.places):
        key = f"p{i}"
        graph.add_node(key, label=f"p|i={initial.get(place, 0)}|f={final.get(place, 0)}")
        place.properties["_subset_id"] = key
    for i, transition in enumerate(net.transitions):
        key = f"t{i}"
        graph.add_node(key, label=f"t|{'<tau>' if transition.label is None else transition.label}")
        transition.properties["_subset_id"] = key
    for arc in net.arcs:
        graph.add_edge(arc.source.properties["_subset_id"], arc.target.properties["_subset_id"], kind="arc")
    return nx.weisfeiler_lehman_graph_hash(graph, node_attr="label", edge_attr="kind", iterations=5)


def write_csv(path, rows):
    if rows:
        # Successful and failed discoveries have different optional fields
        # (notably ``error``).  Build a stable union rather than assuming the
        # first row defines the complete CSV schema.
        fieldnames = list(dict.fromkeys(field for row in rows for field in row))
        temporary = path.with_name(f".{path.name}.tmp")
        with temporary.open("w", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=fieldnames)
            writer.writeheader(); writer.writerows(rows)
        os.replace(temporary, path)


def unique_rows(first, provenance, rows):
    unique = []
    raw_counts = defaultdict(int)
    for row in rows:
        if row.get("structural_hash"):
            raw_counts[row["structural_hash"]] += 1
    for key, row in first.items():
        out = dict(row)
        out["source_log_count"] = len(provenance[key])
        out["raw_candidate_count"] = raw_counts[key]
        unique.append(out)
    return unique


def append_checkpoint(path, rows):
    """Durably append a small batch of completed discovery attempts."""
    if not rows:
        return
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _discover_worker(connection, log, algorithm, parameters, temporary_pnml):
    """Forked worker: a parent can terminate it for a genuine wall-time cap."""
    try:
        (net, initial, final), timings, _ = discover_model(log, algorithm, parameters)
        pm4py.write_pnml(net, initial, final, temporary_pnml)
        connection.send({"status": "completed", "timings": timings})
    except BaseException as error:
        connection.send({"status": "failed", "error": f"{type(error).__name__}: {error}"})
    finally:
        connection.close()


def discover_with_timeout(log, algorithm, parameters, temporary_pnml, timeout_seconds):
    """Run one miner in a killable child process and return its small result."""
    context = get_context("fork")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(target=_discover_worker,
                              args=(child, log, algorithm, parameters, str(temporary_pnml)))
    started = perf_counter()
    process.start()
    child.close()
    try:
        process.join(timeout_seconds)
        if process.is_alive():
            process.terminate()
            process.join()
            return {"status": "timeout", "error": f"Discovery exceeded {timeout_seconds:g}s wall-time limit"}
        if parent.poll():
            return parent.recv()
        return {"status": "failed", "error": f"Discovery worker exited {process.exitcode} without a result"}
    finally:
        parent.close()
        if process.is_alive():
            process.terminate()
            process.join()
        # The caller records wall time, including worker startup and PNML write.
        _ = perf_counter() - started


def restore_checkpoint(path):
    """Return durable rows and reconstruct the structural de-duplication state."""
    if not path.is_file():
        return [], {}, defaultdict(set), defaultdict(set)
    rows = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for line_no, line in enumerate(lines, 1):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if line_no == len(lines):
                print("Ignoring incomplete final checkpoint record", flush=True)
                break
            raise ValueError(f"Invalid checkpoint record {line_no} in {path}")

    # A repeated launch can leave duplicate journal rows only if a process was
    # interrupted after writing the journal but before rendering progress.
    latest = {}
    for row in rows:
        latest[(row["source_id"], row["configuration_id"])] = row
    rows = list(latest.values())

    first, provenance, completed = {}, defaultdict(set), defaultdict(set)
    for row in rows:
        # A resumed run preserves successful results and deliberate timeout
        # observations, but retries prior implementation/runtime failures.
        # The latter is necessary when a code defect is fixed (for example an
        # incompatible PM4Py call) without re-running all successful models.
        if row.get("status") != "failed":
            completed[row["source_id"]].add(row["configuration_id"])
        key = row.get("structural_hash", "")
        if not key:
            continue
        provenance[key].add(row["source_id"])
        if key not in first:
            first[key] = {**row, "model_id": row["model_id"], "pnml_file": row["pnml_file"]}
    return rows, first, provenance, completed


def configuration_key(algorithm, variant, parameters):
    """Stable key shared by config/algorithms.yaml and historical results CSVs."""
    if isinstance(parameters, str):
        parameters = json.loads(parameters)
    return algorithm, variant, json.dumps(parameters, sort_keys=True, separators=(",", ":"))


def select_configs(configs, dataset_id, results_paths, minimum, maximum):
    """Select settings from measured full-log discovery runtimes.

    The lower bound is exclusive and the upper bound inclusive, which makes a
    later 5--10 second supplement disjoint from the initial 0--5 second run.
    """
    measured = {}
    for path in results_paths:
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("dataset") != dataset_id or row.get("status") != "completed":
                    continue
                try:
                    runtime = float(row["discovery_runtime_seconds"])
                    key = configuration_key(row["algorithm"], row["variant"], row["parameters"])
                except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                    raise ValueError(f"Invalid baseline row in {path}: {error}") from error
                if key in measured and abs(measured[key] - runtime) > 1e-9:
                    raise ValueError(f"Conflicting baseline runtimes for {dataset_id}, {key}")
                measured[key] = runtime

    selected, manifest, missing = [], [], []
    for config in configs:
        key = configuration_key(config["algorithm_id"], config["variant"], config["hyperparameters"])
        runtime = measured.get(key)
        if runtime is None:
            missing.append(config["configuration_id"])
            continue
        eligible = minimum < runtime <= maximum
        manifest.append({"configuration_id": config["configuration_id"], "algorithm": config["algorithm_id"],
                         "variant": config["variant"], "parameters": json.dumps(config["hyperparameters"], sort_keys=True),
                         "baseline_discovery_seconds": runtime, "selected": eligible})
        if eligible:
            selected.append(config)
    if missing:
        raise ValueError(f"Missing completed baseline runtime(s) for {dataset_id}: {', '.join(missing)}")
    return selected, manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--xes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fractions", type=floats, required=True)
    parser.add_argument("--seeds", type=integers, required=True)
    parser.add_argument("--include-full-log", action="store_true", help="Also rediscover the full log (off by default).")
    parser.add_argument("--dataset-id", help="Dataset identifier used in baseline results.")
    parser.add_argument("--baseline-results", type=Path, nargs="+", help="Completed full-log discovery result CSVs.")
    parser.add_argument("--baseline-min-seconds", type=float, default=0.0)
    parser.add_argument("--baseline-max-seconds", type=float)
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint.jsonl in an existing output directory.")
    parser.add_argument("--discovery-timeout-seconds", type=float, help="Hard wall-time limit for each actual discovery.")
    parser.add_argument("--checkpoint-every", type=int, default=10, help="Durably save every N completed configurations.")
    args = parser.parse_args()
    if not args.xes.is_file(): raise FileNotFoundError(args.xes)
    if any(not 0 < x <= 1 for x in args.fractions): raise ValueError("fractions must be in (0, 1]")
    if bool(args.dataset_id) != bool(args.baseline_results):
        raise ValueError("--dataset-id and --baseline-results must be supplied together")
    if args.baseline_max_seconds is not None and args.baseline_max_seconds <= args.baseline_min_seconds:
        raise ValueError("baseline max must be greater than baseline min")
    if args.baseline_results and args.baseline_max_seconds is None:
        raise ValueError("--baseline-max-seconds is required with baseline results")
    if args.discovery_timeout_seconds is not None and args.discovery_timeout_seconds <= 0:
        raise ValueError("--discovery-timeout-seconds must be positive")
    if args.checkpoint_every <= 0:
        raise ValueError("--checkpoint-every must be positive")
    for path in args.baseline_results or []:
        if not path.is_file():
            raise FileNotFoundError(path)
    args.output.mkdir(parents=True, exist_ok=args.resume)
    pnml = args.output / "pnml"; pnml.mkdir(exist_ok=args.resume)
    configs = algorithm_configurations(ROOT / "config/algorithms.yaml")["configurations"]
    if args.baseline_results:
        configs, manifest = select_configs(configs, args.dataset_id, args.baseline_results,
                                           args.baseline_min_seconds, args.baseline_max_seconds)
        write_csv(args.output / "selection_manifest.csv", manifest)
        print(f"Baseline selection: ({args.baseline_min_seconds:g}, {args.baseline_max_seconds:g}] seconds; "
              f"{len(configs)} settings selected", flush=True)
    log = pm4py.read_xes(str(args.xes), show_progress_bar=False)
    case_ids = log[CASE_ID].drop_duplicates().to_numpy()
    sources = []
    if args.include_full_log:
        sources.append(("full_log", "full", log))
    for fraction in args.fractions:
        if fraction == 1.0: continue
        for seed in args.seeds:
            sources.append((f"subsample_fraction_{fraction:.2f}_seed_{seed}", "subsample", subsample(log, case_ids, fraction, seed)))
    print(f"Log: {len(log):,} events, {len(case_ids):,} cases; {len(sources)} sources × {len(configs)} settings = {len(sources)*len(configs)} new discovery candidates", flush=True)
    checkpoint_path = args.output / "checkpoint.jsonl"
    rows, _, _, completed = restore_checkpoint(checkpoint_path)
    pending_checkpoint = []
    if rows:
        print(f"Resuming: {len(rows)} durable candidates already recorded in {checkpoint_path.name}", flush=True)
    for source_no, (source_id, method, source_log) in enumerate(sources, 1):
        print(f"SOURCE {source_no}/{len(sources)} {source_id}: {source_log[CASE_ID].nunique()} cases", flush=True)
        for config_no, config in enumerate(configs, 1):
            if config["configuration_id"] in completed[source_id]:
                print(f"PROGRESS source={source_no}/{len(sources)} config={config_no}/{len(configs)}", flush=True)
                continue
            started = perf_counter()
            row = {"source_id":source_id,"sampling_method":method,"source_cases":int(source_log[CASE_ID].nunique()),
                   "algorithm":config["algorithm_id"],"variant":config["variant"],"parameters":config["hyperparameters"],
                   "configuration_id":config["configuration_id"],"status":"completed"}
            temporary_pnml = pnml / f".inflight-{source_no}-{config_no}.pnml"
            try:
                if args.discovery_timeout_seconds is None:
                    (net, initial, final), timings, _ = discover_model(source_log, config["algorithm_id"], config["hyperparameters"])
                    pm4py.write_pnml(net, initial, final, str(temporary_pnml))
                    result = {"status": "completed", "timings": timings}
                else:
                    result = discover_with_timeout(source_log, config["algorithm_id"], config["hyperparameters"],
                                                   temporary_pnml, args.discovery_timeout_seconds)
                if result["status"] != "completed":
                    raise RuntimeError(result["error"])
                model_id = f"{source_id}__{config['configuration_id']}"
                target = pnml / f"{model_id}.pnml"
                os.replace(temporary_pnml, target)
                row["model_id"] = model_id; row["pnml_file"] = str(target)
                row.update(result["timings"])
            except Exception as error:
                temporary_pnml.unlink(missing_ok=True)
                status = "timeout" if "wall-time limit" in str(error) else "failed"
                row.update(status=status, error=f"{type(error).__name__}: {error}", model_id="", pnml_file="")
            row["discovery_seconds"] = perf_counter()-started; rows.append(row)
            pending_checkpoint.append(row)
            completed[source_id].add(config["configuration_id"])
            if len(pending_checkpoint) >= args.checkpoint_every:
                append_checkpoint(checkpoint_path, pending_checkpoint)
                pending_checkpoint.clear()
            print(f"PROGRESS source={source_no}/{len(sources)} config={config_no}/{len(configs)}", flush=True)
        append_checkpoint(checkpoint_path, pending_checkpoint)
        pending_checkpoint.clear()
        # Compact, human-readable snapshots are refreshed after every source;
        # checkpoint.jsonl remains the per-configuration recovery journal.
        write_csv(args.output/"all_candidates.csv", rows)
    write_csv(args.output/"all_candidates.csv", rows)
    succeeded = sum(r["status"] == "completed" for r in rows)
    print(f"Completed: {len(rows)} attempted candidates, {succeeded} successful models, {sum(r['status']=='timeout' for r in rows)} timeouts.", flush=True)

if __name__ == "__main__": main()
