#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
pipeline_root="${PIPELINE_ROOT:-$repo_root/runs/pipeline-latest}"
dataset_dir="${DATASET_DIR:-$pipeline_root/dataset-build/final-6209}"
feature_output="${FEATURE_OUTPUT:-$pipeline_root/features}"

if [[ ! -f "$dataset_dir/data.csv" || ! -d "$dataset_dir/models" || ! -d "$dataset_dir/traces" ]]; then
    echo "Missing generated dataset package: $dataset_dir" >&2
    echo "Run scripts/01_build_dataset.sh first, or set DATASET_DIR." >&2
    exit 2
fi

cd "$repo_root"
uv run python -m feature_extraction batch \
    --dataset "$dataset_dir" \
    --output "$feature_output"
