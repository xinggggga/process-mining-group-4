#!/usr/bin/env bash
# Score both subset and historical full-log models on their discovery logs.
# This is a separate experiment from run_subset_evaluation.sh, which scores
# every candidate on its dataset's full log.
set -euo pipefail

task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
task_python="${PYTHON_BIN:-$task_root/../.venv/bin/python}"
task_subset="${SUBSET_ROOT:-$task_root/model_artifacts/subset-only-nine-all55-timeout5-20261204-165505}"
task_candidates="$task_subset/merged-with-full-cap5/merged_unique_models.csv"
task_timeout="${METRIC_TIMEOUT_SECONDS:-600}"
task_workers="${EVALUATION_WORKERS:-128}"
task_output="${OUTPUT_ROOT:-$task_subset/evaluation-subset-source-all4-timeout${task_timeout}}"

if [[ ! -x "$task_python" ]]; then
    echo "Missing Python environment: $task_python" >&2
    exit 2
fi
if [[ ! -f "$task_candidates" ]]; then
    echo "Missing merged candidate table: $task_candidates" >&2
    exit 2
fi

cd "$task_root"
mkdir -p "$task_output/logs"
exec 9>"$task_output/.scoring.lock"
flock -n 9 || { echo "Scoring already active in $task_output" >&2; exit 1; }
if [[ -f "$task_output/run_info.json" ]]; then
    task_archive="$(mktemp -d "$task_output/logs/previous-XXXXXXXX")"
    for task_file in run_info.json results.csv logs/prepare.log logs/evaluation.log; do
        if [[ -f "$task_output/$task_file" ]]; then
            cp "$task_output/$task_file" "$task_archive/"
        fi
    done
fi
PYTHONUNBUFFERED=1 "$task_python" scripts/prepare_subset_source_score_inputs.py \
    --include-full \
    --candidates "$task_candidates" \
    --output "$task_output" \
    2>&1 | tee "$task_output/logs/prepare.log"

render_progress() {
    local line done total metrics metric_total percent filled empty bar space dataset
    while IFS= read -r line; do
        if [[ "$line" =~ ^PROGRESS\ models=([0-9]+)/([0-9]+)\ metrics=([0-9]+)/([0-9]+)\ dataset=(.+)$ ]]; then
            done="${BASH_REMATCH[1]}"; total="${BASH_REMATCH[2]}"; metrics="${BASH_REMATCH[3]}"; metric_total="${BASH_REMATCH[4]}"; dataset="${BASH_REMATCH[5]}"
            percent=$((done * 100 / total)); filled=$((done * 36 / total)); empty=$((36 - filled))
            printf -v bar '%*s' "$filled" ''; printf -v space '%*s' "$empty" ''
            bar=${bar// /#}; space=${space// /-}
            printf '\rEvaluation [%s%s] %3d%% | models %s/%s | metric rows %s/%s | %s\033[K' "$bar" "$space" "$percent" "$done" "$total" "$metrics" "$metric_total" "$dataset"
        elif [[ "$line" =~ ^STARTED\ models=([0-9]+)/([0-9]+)\ dataset=(.+)$ ]]; then
            done="${BASH_REMATCH[1]}"; total="${BASH_REMATCH[2]}"; dataset="${BASH_REMATCH[3]}"
            printf '\rInitializing workers | started %s/%s models | %s\033[K' "$done" "$total" "$dataset"
        else
            printf '\n%s\n' "$line"
        fi
    done
}

printf 'Evaluating subset and full-log models on their respective discovery logs.\n'
printf 'Workers: %s | per-metric timeout: %ss | output: %s\n' "$task_workers" "$task_timeout" "$task_output"
PYTHONUNBUFFERED=1 "$task_python" scripts/evaluate_subset_candidates.py \
    --candidates "$task_output/combined_candidates.csv" \
    --output "$task_output" \
    --workers "$task_workers" \
    --metric-timeout "$task_timeout" \
    --log-column source_log_path \
    --resume \
    2>&1 | tee "$task_output/logs/evaluation.log" | render_progress

printf '\nCompleted combined scoring. Results: %s\n' "$task_output/results.csv"
