#!/usr/bin/env bash
# Create candidate Petri nets from case-level subsamples only.
# No bootstrap samples and no fitness/precision evaluation are performed.

set -euo pipefail

task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
task_python="${PYTHON_BIN:-$task_root/../.venv/bin/python}"
task_generator="$task_root/scripts/generate_subset_candidates_current.py"
task_merger="$task_root/scripts/merge_subset_with_existing_full_models.py"
task_stamp="$(date +%Y%m%d-%H%M%S)"
task_discovery_timeout_seconds="${DISCOVERY_TIMEOUT_SECONDS:-5}"
task_checkpoint_every="${CHECKPOINT_EVERY:-1}"
task_full_log_max_seconds="${FULL_LOG_MAX_SECONDS:-5}"
task_output="${OUTPUT_ROOT:-$task_root/model_artifacts/subset-only-nine-all55-timeout${task_discovery_timeout_seconds}-${task_stamp}}"

if [[ ! -x "$task_python" ]]; then
    echo "Missing Python environment: $task_python" >&2
    exit 2
fi
if [[ ! -f "$task_generator" ]]; then
    echo "Missing subset generator: $task_generator" >&2
    exit 2
fi
if [[ ! -f "$task_merger" ]]; then
    echo "Missing merge script: $task_merger" >&2
    exit 2
fi

# dataset_id|XES path. These nine are the score-fast study set.
task_datasets=(
    "sepsis_cases|datasets/Sepsis Cases - Event Log_1_all/Sepsis Cases - Event Log.xes"
    "hospital_billing|datasets/Hospital Billing - Event Log_1_all/Hospital Billing - Event Log.xes"
    "road_traffic_fines|datasets/Road Traffic Fine Management Process_1_all/Road_Traffic_Fine_Management_Process.xes"
    "bpi_2013_open_problems|datasets/expanded/bpi_2013_open_problems/BPI_Challenge_2013_open_problems.xes"
    "bpi_2013_incidents|datasets/expanded/bpi_2013_incidents/BPI_Challenge_2013_incidents.xes"
    "bpi_2020_request_for_payment|datasets/expanded/bpi_2020_request_for_payment/RequestForPayment.xes"
    "helpdesk|datasets/expanded/helpdesk/Helpdesk.xes"
    "wabo_receipt_phase|datasets/expanded/wabo_receipt_phase/receipt_phase_synthetic_time.xes"
    "bpi_2020_prepaid_travel_cost|datasets/expanded/bpi_2020_prepaid_travel_cost/PrepaidTravelCost.xes"
)

# 9 fractions * 3 seeds = 27 source logs per dataset. Full-log PNML models
# already exist in historical artifacts and are deliberately not rediscovered.
task_sources_per_dataset=27
task_total_datasets=${#task_datasets[@]}
task_total_sources=$((task_total_datasets * task_sources_per_dataset))

cd "$task_root"
for task_item in "${task_datasets[@]}"; do
    IFS='|' read -r task_dataset task_xes <<< "$task_item"
    if [[ ! -f "$task_xes" ]]; then
        echo "Missing XES for $task_dataset: $task_xes" >&2
        exit 2
    fi
done
mkdir -p "$task_output/logs"
printf 'subset-only candidate generation: 9 datasets × 27 case-level subsamples; existing full-log models are not rerun\n'
printf 'All 55 current miner settings are attempted on every subset; actual per-configuration limit: %s seconds\n' \
    "$task_discovery_timeout_seconds"
printf 'Durable checkpoint every %s configuration(s)\n' \
    "$task_checkpoint_every"
printf 'New-discovery workload: 9 × 27 × 55 = 13,365 candidate attempts\n'
printf 'Output: %s\n' "$task_output"

render_progress() {
    local task_dataset_number="$1"
    local task_dataset="$2"
    local task_line task_source task_sources task_config task_configs task_done task_total task_filled task_empty task_percent task_bar task_space
    while IFS= read -r task_line; do
        if [[ "$task_line" =~ ^PROGRESS\ source=([0-9]+)/([0-9]+)\ config=([0-9]+)/([0-9]+)$ ]]; then
            task_source="${BASH_REMATCH[1]}"
            task_sources="${BASH_REMATCH[2]}"
            task_config="${BASH_REMATCH[3]}"
            task_configs="${BASH_REMATCH[4]}"
            task_done=$(((task_source - 1) * task_configs + task_config))
            task_total=$((task_sources * task_configs))
            task_filled=$((task_done * 36 / task_total))
            task_empty=$((36 - task_filled))
            task_percent=$((task_done * 100 / task_total))
            printf -v task_bar '%*s' "$task_filled" ''
            printf -v task_space '%*s' "$task_empty" ''
            task_bar=${task_bar// /#}
            printf '\rsubset [%s%s] %3d%% | dataset %d/%d: %s | source %d/%d, setting %d/%d\033[K' \
                "$task_bar" "$task_space" "$task_percent" "$task_dataset_number" \
                "$task_total_datasets" "$task_dataset" "$task_source" "$task_sources" "$task_config" "$task_configs"
        else
            printf '\n[%s] %s\n' "$task_dataset" "$task_line"
        fi
    done
}

for task_index in "${!task_datasets[@]}"; do
    IFS='|' read -r task_dataset task_xes <<< "${task_datasets[$task_index]}"
    task_dataset_number=$((task_index + 1))
    task_log="$task_output/logs/${task_dataset}.log"
    printf '\nStarting dataset %d/%d: %s\n' "$task_dataset_number" "$task_total_datasets" "$task_dataset"
    PYTHONUNBUFFERED=1 "$task_python" "$task_generator" \
        --xes "$task_xes" \
        --output "$task_output/$task_dataset" \
        --resume \
        --discovery-timeout-seconds "$task_discovery_timeout_seconds" \
        --checkpoint-every "$task_checkpoint_every" \
        --fractions 0.10,0.20,0.30,0.40,0.50,0.60,0.70,0.80,0.90,1.00 \
        --seeds 101,202,303 \
        2>&1 | tee "$task_log" | render_progress "$task_dataset_number" "$task_dataset"
    printf '\nCompleted dataset %d/%d: %s\n' "$task_dataset_number" "$task_total_datasets" "$task_dataset"
done

printf '\nCompleted subset-only discovery. Results: %s\n' "$task_output"
printf 'Merging each dataset with existing full-log models whose historical discovery runtime is <= %s seconds\n' \
    "$task_full_log_max_seconds"
PYTHONUNBUFFERED=1 "$task_python" "$task_merger" \
    --subset-root "$task_output" \
    --full-max-seconds "$task_full_log_max_seconds" \
    --resume
printf 'Completed dataset-internal merge: %s/merged-with-full-cap%s\n' "$task_output" "$task_full_log_max_seconds"
