#!/usr/bin/env bash
# Reconstruct the paper-style 5,691 + 518 dataset from a full repository checkout.
#
# This is intentionally a guarded driver: it does not download third-party logs,
# and it refuses to publish anything.  Set REPO_ROOT when this package has been
# moved away from the original checkout.  The generated final directory contains
# copied XES traces, so keep it local unless redistribution rights are confirmed.
set -euo pipefail

package_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
repo_root="${REPO_ROOT:-$package_root}"
python_bin="${PYTHON_BIN:-$repo_root/../.venv/bin/python}"
output_root="${OUTPUT_ROOT:-$repo_root/model_artifacts/paper-dataset-$(date +%Y%m%d-%H%M%S)}"
subset_root="${SUBSET_ROOT:-$output_root/subset-candidates}"
score_root="${SCORE_ROOT:-$output_root/base-scoring}"
synthetic_root="${SYNTHETIC_ROOT:-$output_root/synthetic-random-intensity-3000}"
synthetic_score_root="${SYNTHETIC_SCORE_ROOT:-$output_root/synthetic-scoring}"
final_root="${FINAL_ROOT:-$output_root/final-6209}"

if [[ ! -x "$python_bin" ]]; then
    echo "Missing Python interpreter: $python_bin" >&2
    exit 2
fi
if [[ ! -f "$repo_root/scripts/run_subset_only_discovery_local.sh" ||
      ! -f "$repo_root/scripts/merge_subset_only_local.py" ||
      ! -f "$repo_root/scripts/run_subset_source_score_evaluation.sh" ||
      ! -f "$repo_root/scripts/generate_random_intensity_perturbations.py" ||
      ! -f "$repo_root/scripts/build_synthetic_low_low_hf_dataset.py" ]]; then
    echo "REPO_ROOT does not contain the required project scripts: $repo_root" >&2
    exit 2
fi

cd "$repo_root"
mkdir -p "$output_root"

if [[ ! -f "$subset_root/merged-with-full-cap5/merged_unique_models.csv" ]]; then
    echo "[1/5] Discovering subset candidates"
    OUTPUT_ROOT="$subset_root" \
    bash scripts/run_subset_only_discovery_local.sh
    "$python_bin" scripts/merge_subset_only_local.py \
        --subset-root "$subset_root" \
        --output "$subset_root/merged-with-full-cap5"
else
    echo "[1/5] Reusing existing subset candidates: $subset_root"
fi

if [[ ! -f "$score_root/results.csv" ]]; then
    echo "[2/5] Scoring candidates on their discovery sublogs"
    SUBSET_ROOT="$subset_root" OUTPUT_ROOT="$score_root" \
    bash scripts/run_subset_source_score_evaluation.sh
else
    echo "[2/5] Reusing existing base scores: $score_root/results.csv"
fi

echo "[3/5] Checking that the base score table contains the paper target"
"$python_bin" - "$score_root/results.csv" <<'PY'
import csv, sys
path = sys.argv[1]
with open(path, newline='', encoding='utf-8') as f:
    rows = list(csv.DictReader(f))
base = {r['model_id'] for r in rows if r.get('origin') == 'subset'
        and r.get('status') == 'completed'
        and r.get('metric') in {'alignment_fitness','alignment_precision','token_fitness','token_precision'}}
groups = {}
for r in rows:
    if r.get('origin') == 'subset' and r.get('status') == 'completed':
        groups.setdefault(r['model_id'], set()).add(r.get('metric'))
complete = sum(set(v) == {'alignment_fitness','alignment_precision','token_fitness','token_precision'} for v in groups.values())
if complete != 5691:
    raise SystemExit(f'Expected 5,691 complete subset models, found {complete}; refusing synthetic/final stages.')
print(f'Validated {complete} complete base models.')
PY

if [[ ! -f "$synthetic_root/candidates.csv" ]]; then
    echo "[4/5] Generating 3,000 random perturbation candidates"
    "$python_bin" scripts/generate_random_intensity_perturbations.py \
        --parents-results "$score_root/results.csv" \
        --output "$synthetic_root" \
        --per-intensity 300 \
        --seed 20261215
else
    echo "[4/5] Reusing synthetic candidates: $synthetic_root/candidates.csv"
fi

if [[ ! -f "$synthetic_score_root/results.csv" ]]; then
    echo "[5/5] Scoring synthetic candidates and selecting the final 6,209 rows"
    mkdir -p "$synthetic_score_root/logs"
    "$python_bin" scripts/evaluate_subset_candidates.py \
        --candidates "$synthetic_root/candidates.csv" \
        --output "$synthetic_score_root" \
        --workers "${EVALUATION_WORKERS:-128}" \
        --metric-timeout "${METRIC_TIMEOUT_SECONDS:-600}" \
        --log-column source_log_path \
        2>&1 | tee "$synthetic_score_root/logs/evaluation.log"
else
    echo "[5/5] Reusing synthetic scores: $synthetic_score_root/results.csv"
fi

"$python_bin" scripts/build_synthetic_low_low_hf_dataset.py \
    --base-results "$score_root/results.csv" \
    --results "$synthetic_score_root/results.csv" \
    --output "$final_root"

echo
echo "Finished paper-style dataset: $final_root"
echo "This directory contains copied event logs. Do not redistribute it until every source licence permits that use."
