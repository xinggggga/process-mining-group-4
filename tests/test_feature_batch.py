"""Small real-file pipeline checks, including original-column preservation and resume."""

import csv
import gzip
import hashlib
import json
from math import isnan

import pytest
from pm4py.objects.petri_net.exporter import exporter
from pm4py.objects.petri_net.obj import Marking, PetriNet
from pm4py.objects.petri_net.utils.petri_utils import add_arc_from_to

from feature_extraction import EVENT_LOG_FEATURES, FEATURE_NAMES, extract_all_features
from feature_extraction.pipeline.batch import digest, run_batch
from feature_extraction.simulation.simulator import result_from_dict


def sample_dataset(tmp_path):
    root = tmp_path / "dataset"
    (root / "models").mkdir(parents=True)
    (root / "traces").mkdir()
    xes = b'<log><trace><event><string key="concept:name" value="A"/></event></trace><trace/></log>'
    (root / "traces/log.xes.gz").write_bytes(gzip.compress(xes))
    net = PetriNet("chain")
    p, q = PetriNet.Place("p"), PetriNet.Place("q")
    t = PetriNet.Transition("a", "A")
    net.places.update([p, q])
    net.transitions.add(t)
    add_arc_from_to(p, t, net)
    add_arc_from_to(t, q, net)
    rows = []
    for i in range(2):
        target = root / f"models/{i}.pnml"
        exporter.apply(net, Marking({p: 1}), str(target), final_marking=Marking({q: 1}))
        rows.append(
            {
                "model_id": f"m{i}",
                "dataset": "example",
                "origin": "subset",
                "model_file": f"models/{i}.pnml",
                "event_log_file": "traces/log.xes.gz",
                "model_sha256": "sha256:" + digest(target),
                "event_log_sha256": "sha256:" + hashlib.sha256(xes).hexdigest(),
                "alignment_fitness": "0.123456789",
                "parameters": "{'x': 2}",
                "original_runtime": "7.5",
            }
        )
    with (root / "data.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return root, rows


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_pipeline_preserves_values_and_reuses_one_simulation_per_model(tmp_path, monkeypatch):
    from feature_extraction.simulation import simulator
    from feature_extraction.utils.io import iter_xes_traces, read_pnml

    root, original = sample_dataset(tmp_path)
    output = tmp_path / "output"
    calls = []
    original_simulate = simulator._run_simulation

    def track(*args):
        calls.append(1)
        return original_simulate(*args)

    monkeypatch.setattr(simulator, "_run_simulation", track)
    options = dict(config={"n_simulations": 3}, save_simulation=True)
    summary = run_batch(root, output, **options)
    assert len(calls) == 2
    assert summary["status_counts"] == {"success": 2}
    assert summary["n_logs"] == 1
    assert summary["n_feature_timing_rows"] == summary["expected_feature_timing_rows"] == 155
    rows = read_csv(output / "features.csv")
    for old, new in zip(original, rows, strict=True):
        assert all(new[k] == v for k, v in old.items())
        assert all(name in new for name in FEATURE_NAMES)
    measured = read_csv(output / "feature_runtimes.csv")
    assert len(measured) == 155
    assert all(float(row["feature_runtime_seconds"]) >= 0 for row in measured)
    assert len(read_csv(output / "shared_preparation_runtimes.csv")) == 3
    with gzip.open(output / "simulation/m0.json.gz", "rt") as stream:
        result = result_from_dict(json.load(stream))
    expected = extract_all_features(
        iter_xes_traces(root / "traces/log.xes.gz"),
        *read_pnml(root / "models/0.pnml"),
        simulation_result=result,
    )
    for name, value in expected.items():
        if value is None or isinstance(value, float) and isnan(value):
            assert rows[0][name] == ""
        else:
            assert float(rows[0][name]) == pytest.approx(value), name
    assert run_batch(root, output, resume=True, **options)["cached_models"] == 2
    assert len(calls) == 2
    assert all(r["cache_reused"] == "True" for r in read_csv(output / "feature_runtimes.csv"))
    (output / "simulation/m0.json.gz").write_bytes(b"corrupt")
    assert run_batch(root, output, resume=True, **options)["cached_models"] == 0
    assert len(calls) == 4


def test_default_outputs_and_input_failure_on_resume(tmp_path):
    root, original = sample_dataset(tmp_path)
    output = tmp_path / "output"
    opts = dict(config={"n_simulations": 1})
    run_batch(root, output, **opts)
    assert not (output / "simulation").exists()
    assert not (output / "worker_runtimes.csv").exists()
    assert not (output / "cache/ledger").exists()
    assert len(list((output / "cache").iterdir())) == 1
    with pytest.raises(ValueError, match="not empty"):
        run_batch(root, output, **opts)
    with pytest.raises(ValueError, match="Incompatible"):
        run_batch(root, output, resume=True, config={"n_simulations": 2})
    (root / "models/0.pnml").write_text("changed")
    run_batch(root, output, resume=True, **opts)
    rows = read_csv(output / "features.csv")
    assert len(rows) == 2 and rows[0]["extraction_status"] == "partial"
    assert "SHA256" in rows[0]["extraction_error"]
    assert rows[0]["alignment_fitness"] == original[0]["alignment_fitness"]
    assert rows[1]["extraction_status"] == "success"
    timings = read_csv(output / "feature_runtimes.csv")
    failed = [row for row in timings if row["model_id"] == "m0"]
    assert len(failed) == len(FEATURE_NAMES) - len(EVENT_LOG_FEATURES)
    assert all(row["status"] == "failed" for row in failed)


def test_parallel_resume_interleaved_logs(tmp_path):
    root, rows = sample_dataset(tmp_path)
    output = tmp_path / "output"
    (root / "traces/other.xes.gz").write_bytes((root / "traces/log.xes.gz").read_bytes())
    rows.insert(1, dict(rows[0], model_id="other", event_log_file="traces/other.xes.gz"))
    with (root / "data.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    opts = dict(config={"n_simulations": 2}, workers=2)
    assert run_batch(root, output, **opts)["n_logs"] == 2
    assert [r["model_id"] for r in read_csv(output / "features.csv")] == ["m0", "other", "m1"]
    next((output / "cache").glob("*.gz")).write_bytes(b"incomplete")
    assert run_batch(root, output, resume=True, **opts)["cached_models"] in (1, 2)
    assert run_batch(root, output, resume=True, **opts)["cached_models"] == 3
    (root / "traces/log.xes.gz").write_bytes(gzip.compress(b"changed"))
    summary = run_batch(root, output, resume=True, **opts)
    assert summary["status_counts"] == {"failed": 2, "success": 1}
    assert summary["cached_models"] == 1


def test_distribution_statistics_are_computed_inside_scalar_timers(monkeypatch):
    import feature_extraction.features.log as module
    from feature_extraction.pipeline.timing import measure_features

    summary = module.summarize_log([["A"], ["A", "B"], ["A", "B", "B", "C"]])
    original = module.histogram_statistic
    calls = []

    def counted(counts, statistic):
        calls.append(statistic)
        return original(counts, statistic)

    monkeypatch.setattr(module, "histogram_statistic", counted)
    evaluators = module.prepare_features(summary)
    assert calls == [], "Feature answers must not be precomputed in shared preparation"
    values, records = measure_features({"trace_len_skewness": evaluators["trace_len_skewness"]}, {})
    assert calls == ["skewness"]
    assert records[0]["feature_runtime_seconds"] >= 0
    assert values["trace_len_skewness"] is not None
