# Feature extraction

Each XES log and PNML model pair yields [98 features](catalog/features.json) across [log](features/log.py) (41), [model](features/model.py) (37) and [log–model](features/log_model.py) (20).

The ML notebooks use the [precomputed features](../extracted_features/features.csv) by default. To extract features yourself, follow the [environment setup](../README.md) and run the commands below from the repository root.

## Batch extraction

Place `data.csv`, `models/` and `traces/` under `datasets/process-model-alignment/`. The raw dataset is excluded from Git. File paths in `data.csv` are relative to its directory.

Choose a new or empty output directory.

```bash
uv run python -m feature_extraction batch --dataset datasets/process-model-alignment --output runs/full
```

Check `runs/full/summary.json` for failures. Use `features.csv` for one row per log–model pair and `log_features.csv` for one row per distinct log.

- **Resume** — Repeat the command with `--resume` to reuse completed log groups.
- **Save simulation traces** — Add `--save-simulation` to the initial run and any resume command. By default, the 12 simulation-based features share [1,000 runs](simulation/config.json) per model in memory. Only the feature values are retained.
- **Summarize timings** — After a successful run, use `uv run python -m feature_extraction.pipeline.timing runs/full` to create `feature_runtime_summary.csv`.

## Single pair

Replace the example paths with your own files.

```bash
uv run python -m feature_extraction --xes example.xes --pnml example.pnml --output runs/pair.csv
```
