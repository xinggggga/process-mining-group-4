"""Load ordered feature definitions. DFG density excludes self-loops."""

import json
from pathlib import Path

EXTRACTOR_VERSION = "1.6.1"
FEATURE_DEFINITIONS = json.loads(Path(__file__).with_name("features.json").read_text())
EVENT_LOG_FEATURES = tuple(k for k, v in FEATURE_DEFINITIONS.items() if v["group"] == "event_log")
PROCESS_MODEL_FEATURES = tuple(
    k for k, v in FEATURE_DEFINITIONS.items() if v["group"] == "process_model"
)
LOG_MODEL_FEATURES = tuple(k for k, v in FEATURE_DEFINITIONS.items() if v["group"] == "log_model")
FEATURE_NAMES = EVENT_LOG_FEATURES + PROCESS_MODEL_FEATURES + LOG_MODEL_FEATURES

SIMULATION_MODEL_FEATURES = tuple(
    k for k in PROCESS_MODEL_FEATURES if FEATURE_DEFINITIONS[k].get("requires_simulation")
)
SIMULATION_LOG_MODEL_FEATURES = tuple(
    k for k in LOG_MODEL_FEATURES if FEATURE_DEFINITIONS[k].get("requires_simulation")
)
STRUCTURAL_PROCESS_MODEL_FEATURES = tuple(
    k for k in PROCESS_MODEL_FEATURES if k not in SIMULATION_MODEL_FEATURES
)
STRUCTURAL_LOG_MODEL_FEATURES = tuple(
    k for k in LOG_MODEL_FEATURES if k not in SIMULATION_LOG_MODEL_FEATURES
)
STRUCTURAL_FEATURE_NAMES = (
    EVENT_LOG_FEATURES + STRUCTURAL_PROCESS_MODEL_FEATURES + STRUCTURAL_LOG_MODEL_FEATURES
)
