# Subset-only candidate experiment

## Scope

This repository currently has one experiment of interest: run

```bash
bash scripts/run_subset_only_candidates.sh
```

Do not broaden this experiment into a full-log rediscovery, bootstrap study,
or conformance evaluation unless the user explicitly asks. The script creates
candidate Petri nets from **case-level subsamples only** and then merges them
with eligible historical full-log models. It does not calculate fitness or
precision.

## Fixed experimental design

- **Datasets (9):** `sepsis_cases`, `hospital_billing`,
  `road_traffic_fines`, `bpi_2013_open_problems`, `bpi_2013_incidents`,
  `bpi_2020_request_for_payment`, `helpdesk`, `wabo_receipt_phase`, and
  `bpi_2020_prepaid_travel_cost`.
- **Why these nine:** they are the score-fast study set and jointly cover
  healthcare, public administration, IT service management, and travel
  expenses; they include small/large logs and relatively simple/diverse
  process behaviour. Keep this exact list unless the user changes the
  experimental design.
- **Sampling:** 10%, 20%, ..., 90% of cases, with random seeds 101, 202 and
  303. The full log (100%) is deliberately skipped during discovery.
- **Sources per dataset:** 9 fractions × 3 seeds = 27. Subsamples are drawn
  without replacement at the case level and are deterministically reproducible
  for a given input XES and seed.
- **Miners/settings:** all 55 configurations expanded from
  `config/algorithms.yaml` (11 Inductive, 31 Heuristics including its default,
  11 ILP, 1 Alpha, 1 Split).
- **Workload:** 9 × 27 × 55 = 13,365 discovery attempts before timeouts or
  structural deduplication.
- **Timeout:** each discovery attempt has a real wall-time cap of 5 seconds
  by default. A timeout is a recorded outcome, not a successful model and not
  a score of zero.
- **WABO caveat:** `wabo_receipt_phase` uses an XES file with synthetic
  one-second timestamps that preserve activity order. Do not use it for
  duration or time-based conclusions.

## Execution and outputs

The required Python interpreter is `.venv/bin/python`. The launcher verifies
that every XES file exists before it starts and writes a timestamped output
directory by default:

```text
model_artifacts/subset-only-nine-all55-timeout5-<timestamp>/
```

Important environment variables, set before launching if a deliberate rerun
needs different operational limits:

```bash
DISCOVERY_TIMEOUT_SECONDS=5
CHECKPOINT_EVERY=1
FULL_LOG_MAX_SECONDS=5
OUTPUT_ROOT=/explicit/output/directory
```

Do not change these parameters silently when comparing runs. If `OUTPUT_ROOT`
is reused, the generator runs with `--resume` and resumes from its durable
checkpoint rather than treating an incomplete run as new.

For each dataset, the generator writes:

- `checkpoint.jsonl`: authoritative append-only recovery journal; a final
  partial JSON line may be ignored on resume.
- `all_candidates.csv`: readable snapshot of every attempted configuration.
- `pnml/`: PNML files only for completed discoveries.
- `logs/<dataset>.log`: launcher output and progress.

Each row includes source ID, sampling method, source case count, miner,
parameters, configuration ID, status, discovery wall time and, for completed
models, a structural hash and PNML path. Preserve these files; do not infer a
missing model as a failure without checking the checkpoint/status fields.

## Merge stage

After all nine dataset directories finish, the launcher calls
`scripts/merge_subset_with_existing_full_models.py`.

- It **does not run discovery or scoring**.
- It loads historical full-log models only when their recorded discovery time
  is at most `FULL_LOG_MAX_SECONDS` (default 5 seconds).
- Historical result sources are the four paths in that script's
  `DEFAULT_RESULTS`; do not replace them without recording the change.
- Deduplication is dataset-scoped and uses a Weisfeiler--Lehman structural
  hash over Petri-net nodes, arcs, labels and initial/final markings.
- Merge outputs are `merged-with-full-cap5/merged_unique_models.csv`,
  `merge_provenance.csv` and `merge_manifest.json`. `merge_provenance.csv` is
  the audit trail for why each candidate was included or deduplicated.

## Safe agent behaviour

Before running or modifying this experiment:

1. Read the launcher and both helper scripts:
   `scripts/run_subset_only_candidates.sh`,
   `scripts/generate_subset_candidates_current.py`, and
   `scripts/merge_subset_with_existing_full_models.py`.
2. Do not edit `config/datasets.yaml` just to run this experiment: the
   launcher uses its own explicit nine-XES list; `config/algorithms.yaml` is
   the only current configuration input used for the 55 miner settings.
3. Keep the nine datasets, fractions, seeds, timeout and historical merge cap
   fixed for a comparable rerun. Describe any departure as a new experiment.
4. Do not delete checkpoints, PNML files, logs, or historical artifacts.
   Diagnose an interrupted run first and prefer `--resume`.
5. Do not claim model quality, fitness, precision, or generalisation from this
   run alone. This stage produces structural candidate models only.
