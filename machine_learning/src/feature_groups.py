"""Keep catalog order stable when combining predictor groups."""

GROUPS = {
    "log": ("event_log",),
    "model": ("process_model",),
    "log-model": ("log_model",),
    "log+model": ("event_log", "process_model"),
    "log+log-model": ("event_log", "log_model"),
    "model+log-model": ("process_model", "log_model"),
    "all98": ("event_log", "process_model", "log_model"),
}


def feature_groups(catalog):
    groups = {key: [col for col, spec in catalog.items() if spec["group"] in kinds]
              for key, kinds in GROUPS.items()}
    if list(map(len, groups.values())) != [41, 37, 20, 78, 61, 57, 98]:
        raise ValueError("Unexpected feature catalog")
    return groups
