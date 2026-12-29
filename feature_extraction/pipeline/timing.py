"""Measure actual scalar evaluators; shared preparation is timed separately."""

import argparse
from math import isfinite
from pathlib import Path
from time import perf_counter


def measure_features(evaluators, context):
    values, records = {}, []
    for name, compute in evaluators.items():
        started = perf_counter()
        error, status = "", "success"
        try:
            value = compute()
        except Exception as exc:
            value, status, error = None, "failed", f"{type(exc).__name__}: {exc}"
        elapsed = perf_counter() - started
        missing = value is None or (isinstance(value, float) and not isfinite(value))
        values[name] = None if missing else value
        records.append(
            {
                **context,
                "feature_name": name,
                "feature_runtime_seconds": elapsed,
                "status": status,
                "error": error,
                "is_missing": missing,
            }
        )
    return values, records


def summarize(path):
    """Aggregate successful scalar calls by scope and feature."""
    import pandas as pd

    keys = ["feature_scope", "feature_name"]
    data = pd.read_csv(path, usecols=keys + ["feature_runtime_seconds", "status"])
    if not data.status.eq("success").all():
        raise ValueError("Check failed measurements before aggregation")
    return data.groupby(keys).feature_runtime_seconds.agg(
        calls="size", total_seconds="sum", mean_seconds="mean", median_seconds="median"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    folder = parser.parse_args().run
    summarize(folder / "feature_runtimes.csv").to_csv(folder / "feature_runtime_summary.csv")
