import json
from pathlib import Path

import numpy as np
import pandas as pd

from .feature_groups import feature_groups

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "machine_learning/results"
TARGETS = ["alignment_fitness", "alignment_precision"]


def load_data():
    catalog = json.loads((ROOT / "feature_extraction/catalog/features.json").read_text())
    groups = feature_groups(catalog)
    frame = pd.read_csv(ROOT / "extracted_features/features.csv", low_memory=False)
    if not frame.extraction_status.eq("success").all() or set(catalog).intersection(TARGETS):
        raise ValueError("Check extraction status and predictor names")
    frame[list(catalog)] = frame[list(catalog)].astype(float)
    if np.isinf(frame[list(catalog)]).any().any() or not np.isfinite(frame[TARGETS]).all().all():
        raise ValueError("Invalid feature or target values")
    return frame, groups
