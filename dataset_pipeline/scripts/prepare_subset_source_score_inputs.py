#!/usr/bin/env python3
"""Materialize the exact discovery subsets used for same-subset scoring.

Full-log candidates can also be mapped to their original XES.
The sampling order matches generate_subset_candidates_current.py exactly.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import csv
import math
import re
from datetime import datetime
from time import perf_counter
from pathlib import Path

import numpy as np
from lxml import etree

ROOT = Path(__file__).resolve().parents[1]
CASE_ID = "case:concept:name"
TIMESTAMP = "time:timestamp"
DATASETS = {
    "sepsis_cases": "datasets/Sepsis Cases - Event Log_1_all/Sepsis Cases - Event Log.xes",
    "hospital_billing": "datasets/Hospital Billing - Event Log_1_all/Hospital Billing - Event Log.xes",
    "road_traffic_fines": "datasets/Road Traffic Fine Management Process_1_all/Road_Traffic_Fine_Management_Process.xes",
    "bpi_2013_open_problems": "datasets/expanded/bpi_2013_open_problems/BPI_Challenge_2013_open_problems.xes",
    "bpi_2013_incidents": "datasets/expanded/bpi_2013_incidents/BPI_Challenge_2013_incidents.xes",
    "bpi_2020_request_for_payment": "datasets/expanded/bpi_2020_request_for_payment/RequestForPayment.xes",
    "helpdesk": "datasets/expanded/helpdesk/Helpdesk.xes",
    "wabo_receipt_phase": "datasets/expanded/wabo_receipt_phase/receipt_phase_synthetic_time.xes",
    "bpi_2020_prepaid_travel_cost": "datasets/expanded/bpi_2020_prepaid_travel_cost/PrepaidTravelCost.xes",
}
SOURCE_RE = re.compile(r"^subsample_fraction_(0\.\d+)_seed_(\d+)$")


def _trace_case_id(trace):
    for child in trace:
        if child.tag.rsplit("}", 1)[-1] == "string" and child.get("key") == "concept:name":
            return child.get("value")
    raise ValueError("XES trace has no case:concept:name")


def read_xes_traces(path):
    """Read trace XML once, retaining compact serialized traces, not a DataFrame."""
    traces = []
    root = None
    header = None
    context = etree.iterparse(str(path), events=("start", "end"), huge_tree=True)
    for event, element in context:
        if event == "start" and root is None:
            root = element
        if event == "start" and element is not root and element.tag.rsplit("}", 1)[-1] == "trace" and header is None:
            # iterparse may already have attached several traces to root.
            prefix = etree.Element(root.tag, root.attrib, nsmap=root.nsmap)
            for child in list(root):
                if child is element:
                    break
                prefix.append(child)
            prefix.text = "\n"
            full_header = etree.tostring(prefix, encoding="utf-8", xml_declaration=True)
            close_at = full_header.rfind(b"</")
            if close_at < 0:
                raise ValueError(f"Could not identify XES log closing tag in {path}")
            header = (full_header[:close_at], full_header[close_at:])
        if event == "end" and element.tag.rsplit("}", 1)[-1] == "trace":
            case_id = _trace_case_id(element)
            events = element.findall("{*}event")
            if not events:
                element.clear()
                continue
            times = [datetime.fromisoformat(e.find("{*}date[@key='time:timestamp']").get("value"))
                     for e in events]
            if times != sorted(times):
                element.extend(e for _, e in sorted(zip(times, events), key=lambda pair: pair[0]))
            event_count = len(events)
            traces.append((case_id, etree.tostring(element, encoding="utf-8"), event_count))
            element.clear()
            parent = element.getparent()
            while element.getprevious() is not None:
                del parent[0]
    if header is None:
        raise ValueError(f"No XES traces found in {path}")
    case_ids = [item[0] for item in traces]
    if len(set(case_ids)) != len(case_ids):
        raise ValueError(f"Duplicate trace identifiers in {path}")
    return np.asarray(case_ids, dtype=object), header, {k: (xml, n) for k, xml, n in traces}


def write_subset_xes(path, header, traces, selected):
    event_count = 0
    temporary = path.with_suffix(".xes.part")
    with temporary.open("wb", buffering=1024 * 1024) as handle:
        handle.write(header[0])
        for case_id in sorted(selected):
            payload, count = traces[case_id]
            handle.write(payload)
            event_count += count
        handle.write(header[1])
    temporary.replace(path)
    return event_count


def prepare_dataset(dataset, sources, output_relative):
    print(f"PREPARE loading={dataset}", flush=True)
    case_ids, header, traces = read_xes_traces(ROOT / DATASETS[dataset])
    manifest = []
    for source_id, (fraction, seed) in sorted(sources.items()):
        started = perf_counter()
        rng = np.random.default_rng(seed)
        chosen = rng.choice(case_ids, size=math.ceil(len(case_ids) * fraction), replace=False)
        relative = output_relative / "source_logs" / dataset / f"{source_id}.xes"
        target = ROOT / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        event_count = write_subset_xes(target, header, traces, chosen)
        manifest.append({"dataset": dataset, "source_id": source_id,
                         "fraction": fraction, "seed": seed,
                         "case_count": len(chosen),
                         "event_count": event_count,
                         "source_log_path": str(relative)})
        print(f"PREPARE dataset={dataset} source_id={source_id} seconds={perf_counter()-started:.2f}", flush=True)
    return manifest


def combined_inputs(output, candidates):
    with (output / "source_candidates.csv").open(newline="") as handle:
        subsets = {r["merged_model_id"]: r for r in csv.DictReader(handle)}
    target = output / "combined_candidates.csv"
    temporary = target.with_suffix(".tmp")
    seen = set()
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*candidates[0], "source_log_path"])
        writer.writeheader()
        for row in candidates:
            mid = row["merged_model_id"]
            if mid in seen:
                raise ValueError(f"Duplicate model {mid}")
            seen.add(mid)
            if row["origin"] == "subset":
                path = (output.resolve() / "source_logs" / row["dataset"] /
                        (row["source_id"] + ".xes")).relative_to(ROOT)
                if subsets.pop(mid) != dict(row, source_log_path=str(path)):
                    raise ValueError(f"Changed subset input for {mid}")
            elif row["origin"] == "existing_full_log" and row["source_id"] == "full_log":
                path = DATASETS[row["dataset"]]
            else:
                raise ValueError(f"Unknown source for {mid}")
            if not (ROOT / path).is_file():
                raise FileNotFoundError(path)
            writer.writerow(dict(row, source_log_path=str(path)))
    if subsets:
        raise ValueError("Unexpected subset models in previous run")
    temporary.replace(target)
    print(f"Combined scoring inputs: {len(seen)} models")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-full", action="store_true")
    args = parser.parse_args()
    marker = args.output / ".validated-source-format-v2"
    if not marker.exists() and ((args.output / "run_info.json").exists() or
                                (args.output / "states").exists()):
        raise ValueError("Existing scores may use older XES inputs. Choose a new OUTPUT_ROOT.")
    candidates = list(csv.DictReader(args.candidates.open(newline="", encoding="utf-8")))
    merged = candidates
    if args.include_full and marker.exists():
        combined_inputs(args.output, merged)
        return 0
    candidates = [row for row in merged if row.get("origin") == "subset"]
    if not candidates:
        raise ValueError("No subset-origin candidates found")
    args.output.mkdir(parents=True, exist_ok=True)
    output_relative = args.output.resolve().relative_to(ROOT)
    log_dir = args.output / "source_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    source_params = {}
    for row in candidates:
        match = SOURCE_RE.fullmatch(row["source_id"])
        if not match:
            raise ValueError(row["source_id"])
        value = (float(match.group(1)), int(match.group(2)))
        old = source_params.setdefault((row["dataset"], row["source_id"]), value)
        if old != value:
            raise ValueError(f"Inconsistent source parameters: {row['source_id']}")

    groups = {}
    for (dataset, source), params in source_params.items():
        groups.setdefault(dataset, {})[source] = params
    order = sorted(groups, key=lambda d: (ROOT / DATASETS[d]).stat().st_size, reverse=True)
    manifest = []
    workers = min(len(groups), int(os.environ.get("PREPARE_WORKERS", "4")))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(prepare_dataset, d, groups[d], output_relative) for d in order]
        for job in as_completed(jobs):
            manifest.extend(job.result())
            print(f"PREPARE finished sources={len(manifest)}/{len(source_params)}", flush=True)
    manifest.sort(key=lambda r: (r["dataset"], r["source_id"]))
    source_paths = {(r["dataset"], r["source_id"]): r["source_log_path"] for r in manifest}

    output_candidates = args.output / "source_candidates.csv"
    fields = list(candidates[0]) + ["source_log_path"]
    with output_candidates.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in candidates:
            row = dict(row)
            row["source_log_path"] = source_paths[(row["dataset"], row["source_id"])]
            writer.writerow(row)
    with (args.output / "source_log_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
        writer.writeheader(); writer.writerows(manifest)
    marker.touch()
    if args.include_full:
        combined_inputs(args.output, merged)
    print(f"Prepared {len(candidates)} candidates and {len(manifest)} source logs", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
