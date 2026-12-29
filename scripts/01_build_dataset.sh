#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
package_root="$repo_root/dataset_pipeline"
pipeline_root="${PIPELINE_ROOT:-$repo_root/runs/pipeline-$(date +%Y%m%d-%H%M%S)}"

if [[ ! -d "$package_root/datasets" ]]; then
    echo "Missing raw datasets directory: $package_root/datasets" >&2
    echo "Download the nine XES files described in dataset_pipeline/docs/DATASETS.md first." >&2
    exit 2
fi

mkdir -p "$pipeline_root"
echo "Building dataset under: $pipeline_root"
(
    cd "$package_root"
    PYTHON_BIN="$repo_root/.venv/bin/python" \
    OUTPUT_ROOT="$pipeline_root/dataset-build" \
        bash scripts/run_article_dataset_pipeline.sh
)
