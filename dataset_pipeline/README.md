# Dataset Pipeline

This module builds the dataset used in *Predicting Alignment-Based Fitness and Precision Using Machine Learning*. It transforms event logs into process models, conformance labels, and feature tables for the machine-learning experiments.

## Dataset construction

The pipeline uses nine event logs and samples complete cases at the experimental sampling ratios. It discovers process models with the configured algorithms, removes structurally duplicate models, and computes four reference labels for each log–model pair:

- alignment-based fitness;
- alignment-based precision;
- token-based fitness;
- token-based precision.

The paper dataset contains 5,691 discovered log–model pairs and 518 synthetic models selected to increase coverage of cases where both fitness and precision are below 0.5. Dataset sources, licences, paths, and checksums are documented in [`docs/DATASETS.md`](docs/DATASETS.md) and [`sources/`](sources/).

## Environment and inputs

The repository uses one Python environment managed by the root `pyproject.toml`:

```bash
uv sync --locked
```

Place the nine XES event logs under `dataset_pipeline/datasets/` according to the paths in `config/datasets.yaml`. Review the source and licence information before downloading each dataset.

## Build the paper dataset

Run the orchestration script from the repository root:

```bash
bash dataset_pipeline/scripts/run_article_dataset_pipeline.sh
```

The script runs subset discovery, structural deduplication, model generation, scoring, synthetic augmentation, and final dataset assembly. The generated package is written under `dataset_pipeline/model_artifacts/` and contains the final `data.csv`, process models, event-log traces, and run metadata.

To run the complete repository workflow instead:

```bash
bash scripts/run_full_pipeline.sh
```

Set `PIPELINE_ROOT` to choose the local directory for generated outputs. The two main stages can also be run independently:

```bash
bash scripts/01_build_dataset.sh
bash scripts/02_extract_features.sh
```

## Feature extraction

Feature extraction produces 98 features for every log–model pair:

- 41 event-log features;
- 37 process-model features;
- 20 log–model relationship features.

Run batch extraction with:

```bash
uv run python -m feature_extraction batch \
  --dataset datasets/process-model-alignment \
  --output runs/features
```

The output contains one row per log–model pair in `features.csv` and one row per event log in `log_features.csv`. The feature definitions are catalogued in [`../feature_extraction/catalog/features.json`](../feature_extraction/catalog/features.json).

## Reproducibility settings

The reported experiment uses nine event logs, case-level sampling from 10% to 90%, three random seeds, 55 discovery configurations, structural model deduplication, and the synthetic augmentation procedure described in the report. Keep these settings fixed when reproducing the reported dataset and record any new configuration as a separate experiment.

The detailed algorithm and evaluation configuration is stored in `config/algorithms.yaml` and `config/datasets.yaml`. Generated runs record their configuration, software versions, hardware information, hashes, runtimes, and status in the run metadata.
