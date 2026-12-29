"""File entry point: python -m feature_extraction --xes log.xes --pnml model.pnml."""

import argparse
import csv
import io
import json
from math import isnan
from pathlib import Path

from . import (
    EXTRACTOR_VERSION,
    SimulationConfig,
    extract_all_features,
    extract_event_log_features,
    extract_process_model_features,
    extract_simulation_model_features,
    simulate_model,
)
from .utils.io import atomic_json, atomic_write, iter_xes_traces


def main(argv=None):
    """Dispatch manifest jobs separately from single-file extraction."""
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["batch"] or any(arg.split("=")[0] == "--dataset" for arg in argv):
        from .pipeline.batch import main as batch_main

        return batch_main(argv[1:] if argv[:1] == ["batch"] else argv)

    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="For manifest extraction use python -m feature_extraction batch --help",
    )
    parser.add_argument("--xes", type=Path, help="XES event log; retains document event order")
    parser.add_argument("--pnml", type=Path, help="Petri net with initial/final markings")
    parser.add_argument("--activity-key", default="concept:name")
    parser.add_argument(
        "--output", type=Path, help="JSON (.json) or one-row CSV (.csv); otherwise stdout JSON"
    )
    parser.add_argument(
        "--simulation-config",
        type=Path,
        help="JSON simulation configuration; omitted fields use defaults",
    )
    parser.add_argument(
        "--simulation-output",
        type=Path,
        help="Full run audit JSON; default: <output stem>.simulation.json",
    )
    parser.add_argument(
        "--no-simulation", action="store_true", help="Extract only the previous 86 static features"
    )
    args = parser.parse_args(argv)
    if not args.xes and not args.pnml:
        parser.error("Provide --xes and/or --pnml")
    if args.output and args.output.suffix.lower() not in (".csv", ".json"):
        parser.error("--output must end in .csv or .json")
    enabled = bool(args.pnml and not args.no_simulation)
    if (args.simulation_config or args.simulation_output) and not enabled:
        parser.error("Simulation options require --pnml and cannot be used with --no-simulation")
    config = SimulationConfig()
    if args.simulation_config:
        try:
            config = SimulationConfig.from_value(json.loads(args.simulation_config.read_text()))
        except (OSError, ValueError, TypeError) as error:
            parser.error(f"Invalid simulation configuration: {error}")
    audit = args.simulation_output
    if enabled and audit is None and args.output:
        audit = args.output.with_name(args.output.stem + ".simulation.json")
    inputs = [p.resolve() for p in (args.xes, args.pnml, args.simulation_config) if p]
    outputs = [p.resolve() for p in (args.output, audit) if p]
    if len(set(outputs)) != len(outputs) or any(p in inputs for p in outputs):
        parser.error("Feature/audit outputs must differ from each other and all input files")
    result = None
    if args.pnml:
        from .utils.io import read_pnml

        net, im, fm = read_pnml(args.pnml)
        if enabled:
            result = simulate_model(net, im, fm, config)
    if args.xes:
        traces = iter_xes_traces(args.xes, args.activity_key)
    if args.xes and args.pnml:
        features = extract_all_features(
            traces, net, im, fm, include_simulation=enabled, simulation_result=result
        )
    elif args.xes:
        features = extract_event_log_features(traces)
    else:
        features = extract_process_model_features(net, im, fm)
        if result is not None:
            features.update(extract_simulation_model_features(result))
    output_features = {
        name: None if isinstance(value, float) and isnan(value) else value
        for name, value in features.items()
    }
    if args.output and args.output.suffix.lower() == ".csv":
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=list(features))
        writer.writeheader()
        writer.writerow(output_features)
        content = stream.getvalue()
    else:
        record = {
            "extractor_version": EXTRACTOR_VERSION,
            "inputs": {
                "xes": str(args.xes) if args.xes else None,
                "pnml": str(args.pnml) if args.pnml else None,
                "activity_key": args.activity_key,
                "event_order": "xes_document_order",
            },
            "features": output_features,
        }
        if result is not None:
            record["simulation"] = result.to_dict(include_runs=audit is None)
            if audit:
                record["simulation"]["runs_file"] = str(audit.resolve())
        content = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    # Audit is published before its feature record. It contains all run details.
    if result is not None and audit:
        atomic_json(audit, result.to_dict())
    if args.output:
        atomic_write(args.output, content.encode("utf-8"))
    else:
        print(content, end="")
    return features


if __name__ == "__main__":
    main()
