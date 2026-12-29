# Process Mining Group 4

This repository contains the dataset construction, feature extraction, and machine-learning experiments for the paper **Predicting Alignment-Based Fitness and Precision Using Machine Learning**.

## Project pipeline

```text
Raw XES event logs
        ↓
dataset_pipeline
        ↓
Sublogs, process models, model deduplication, alignment/token labels
        ↓
feature_extraction
        ↓
98 features for each log–model pair
        ↓
machine_learning
        ↓
Predictions, errors, feature importance, and figures
```

## Directory responsibilities

```text
dataset_pipeline/                Dataset construction, discovery, deduplication, and ground truth
feature_extraction/               41 log + 37 model + 20 log–model features
extracted_features/               Precomputed feature tables
machine_learning/                 Within-domain and out-of-domain training and analysis
tests/                            Unit tests
```

`dataset_pipeline/` was migrated from another location and is now integrated as the dataset-construction module of this repository. Its code remains grouped in one directory, while the root `pyproject.toml` provides the single environment for the entire workflow.

## Current data status

The repository already contains:

- `extracted_features/features.csv` with 6,209 log–model pairs;
- 5,691 discovered pairs and 518 synthetic pairs;
- alignment fitness/precision and token fitness/precision;
- results for both experimental settings under `machine_learning/results/`.

The repository does not include the original `.xes`, `.xes.gz`, or `.pnml` files. Download the event logs according to [`dataset_pipeline/docs/DATASETS.md`](dataset_pipeline/docs/DATASETS.md) and the sources and licensing information under `sources/`. Place the downloaded files in the `datasets/` path expected by the pipeline.

The final `process-model-alignment/` package is also intentionally not part of the GitHub repository. It is a local generated artifact containing `data.csv`, `models/`, and `traces/`. The reproducible workflow below creates it from the raw event logs.

## Environment

The repository now uses one Python environment for dataset construction, feature extraction, and machine learning. The pipeline code remains under `dataset_pipeline/`, and its former standalone `pyproject.toml` has been merged into the root project dependencies.

```bash
uv sync --locked
```

The dataset-construction package documents its entry points and requirements in:

- [`dataset_pipeline/README.md`](dataset_pipeline/README.md)
- [`dataset_pipeline/README.repository.md`](dataset_pipeline/README.repository.md)
- [`dataset_pipeline/AGENTS.md`](dataset_pipeline/AGENTS.md)

## End-to-end reproduction from raw event logs

### 1. Download the raw event logs

Read the source and licence information in [`dataset_pipeline/docs/DATASETS.md`](dataset_pipeline/docs/DATASETS.md). Download the nine required XES files yourself and place them under:

```text
dataset_pipeline/datasets/
```

Do not commit these files to GitHub. The repository `.gitignore` excludes local datasets and generated artifacts.

### 2. Build the process-model alignment dataset

From the repository root, install the unified environment:

```bash
uv sync --locked
```

Then run the dataset construction pipeline:

```bash
cd dataset_pipeline
bash scripts/run_article_dataset_pipeline.sh
```

The pipeline regenerates the sublogs, process models, ground-truth labels, synthetic augmentations, and the final package. By default, the final output is written to a directory similar to:

```text
dataset_pipeline/model_artifacts/paper-dataset-<timestamp>/final-6209/
├── data.csv
├── models/
├── traces/
└── README.md
```

This local `final-6209/` directory is the equivalent of the Hugging Face `process-model-alignment` package. It is not uploaded to GitHub by this repository.

A rerun is not guaranteed to produce byte-identical files because results may depend on the environment, data versions, and timeouts.

### 3. Run the complete local pipeline

After the unified environment is installed, all stages can be run together from the repository root:

```bash
bash scripts/run_full_pipeline.sh
```

The script writes all generated outputs under an ignored `runs/pipeline-<timestamp>/` directory. Set `PIPELINE_ROOT` to choose another local output directory.

The two top-level stages can also be run independently:

```bash
bash scripts/01_build_dataset.sh
bash scripts/02_extract_features.sh
```

Use the same `PIPELINE_ROOT` for both commands. The dataset-construction script itself has five guarded internal stages and reuses completed output files, so an interrupted run can continue from the last completed stage.

### 4. Extract the 98 features manually

If you are running the feature-extraction stage separately, use the same `PIPELINE_ROOT` as in step 3:

```bash
uv sync --locked

uv run python -m feature_extraction batch \
  --dataset runs/pipeline-<timestamp>/dataset-build/final-6209 \
  --output runs/pipeline-<timestamp>/features
```

The output contains one row per log–model pair and can be used by the machine-learning notebooks. The checked-in `extracted_features/features.csv` is the precomputed 6,209-row feature table used by the existing experiments.

### 5. Run the machine-learning experiments

The notebooks under `machine_learning/` load the precomputed feature table and reproduce the within-domain and out-of-domain analyses. Their existing outputs are stored under `machine_learning/results/`.

## Experimental constraints

For comparison with the paper, keep the following settings unchanged: nine event logs, case-level sampling from 10% to 90%, three random seeds, 55 discovery configurations, structural model deduplication, and the synthetic augmentation procedure specified in the paper. Record any change as a new experiment instead of overwriting the existing results.

## GitHub and data policy

GitHub contains the source code, configurations, documentation, tests, notebooks, precomputed analysis results, and feature catalog. It does not contain downloaded event logs, generated PNML models, or the generated `process-model-alignment/` package. Those files must be created locally after checking the licence and access conditions of each source dataset.
