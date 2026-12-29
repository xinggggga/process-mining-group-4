"""Integrity checks for the packaged data and saved results."""
import pandas as pd
from feature_extraction.pipeline.batch import verify
from machine_learning.src.data import RESULTS, ROOT, TARGETS, load_data
from machine_learning.src.evaluation import metrics
import pytest


def test_dataset():
    root = ROOT / "datasets/process-model-alignment"
    if not root.exists():
        pytest.skip("Optional raw dataset is unavailable")
    data = pd.read_csv(root / "data.csv", low_memory=False)
    features, _ = load_data()
    pd.testing.assert_frame_equal(data, features[data.columns])
    for kind in ["model", "event_log"]:
        pairs = data[[kind+"_file", kind+"_sha256"]].drop_duplicates()
        for path, digest in pairs.itertuples(index=False, name=None):
            verify(root / path, digest)


@pytest.mark.parametrize("scenario", ["within_domain", "out_of_domain"])
def test_exports(scenario):
    frame, groups = load_data()
    out = RESULTS / scenario
    split = pd.read_csv(out / "split_manifest.csv")
    ids = set(split.loc[split.role == "test", "model_id"])
    preds = pd.read_csv(out / "predictions.csv")
    scores = pd.read_csv(out / "test_metrics.csv").set_index(["target", "group"])
    for target in TARGETS:
        for group in groups:
            rows = preds[(preds.target == target) & (preds.group == group)]
            assert set(rows.model_id) == ids and len(rows) == len(ids)
            assert frame.set_index("model_id").loc[rows.model_id, target].tolist() == rows.actual.tolist()
            for key, value in metrics(rows.actual, rows.predicted).items():
                assert scores.loc[(target, group), key] == pytest.approx(value, nan_ok=True)
