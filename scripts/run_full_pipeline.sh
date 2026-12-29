#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
pipeline_root="${PIPELINE_ROOT:-$repo_root/runs/pipeline-$(date +%Y%m%d-%H%M%S)}"

PIPELINE_ROOT="$pipeline_root" bash "$repo_root/scripts/01_build_dataset.sh"
PIPELINE_ROOT="$pipeline_root" bash "$repo_root/scripts/02_extract_features.sh"

echo
echo "Finished full local pipeline: $pipeline_root"
