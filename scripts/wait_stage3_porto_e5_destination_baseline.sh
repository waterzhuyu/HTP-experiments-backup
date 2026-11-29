#!/usr/bin/env bash
# Score the exact E5 baseline from the independently evaluated Porto E3-c rankings.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --check ) ]]; then
    printf 'Usage: %s [--check]\n' "$0" >&2
    exit 2
fi
check_only=${1-}
tag=stage3_porto_e5_road_only_pilot10_destination
h2=stage2_porto_e3c_destination_pilot10
output=artifacts/diagnostics/${tag}_reused_e3c_predictions_seed42_20261122_attempt1
score=artifacts/diagnostics/${h2}_portable_score_seed42_attempt1
pre=artifacts/checks/${tag}_sft_cpu_preflight_seed42_attempt1
fit=artifacts/runs/porto/${h2}_portable_math_4090s_seed42_sft_attempt1
terminal=artifacts/checks/${h2}_portable_math_4090s_seed42_sft_terminal_attempt1.json
equivalence=artifacts/checks/${tag}_e3c_equivalence_seed42_20261122_attempt1.json
adapter=artifacts/checks/${tag}_baseline_adapter_check_seed42_20261122_attempt1/run.json
snapshot=artifacts/portable_sft/e3_all_tasks_20261121_attempt2/transfer_manifest.json
digest() { sha256sum "$1" | cut -d' ' -f1; }
test ! -e "$output"
jq -e --arg sha "$(digest "$fit/run.json")" '
    .status == "completed" and .layout == "road_only" and .mode == "adapter_check"
    and .task == "destination" and .city == "porto" and .sft_sha256 == $sha
    and .seed == 42 and .test_dispatch_allowed == false and .validation_model_calls == 0
' "$adapter" >/dev/null

printf 'Waiting for the certified Porto E3-c destination VAL rankings.\n'
while true; do
    if [[ -f "$score/run.json" ]]; then
        score_status=$(jq -er '.status' "$score/run.json")
        case "$score_status" in
            completed) break ;;
            running) ;;
            *) printf 'Porto E3-c VAL score ended as %s.\n' "$score_status" >&2; exit 1 ;;
        esac
    fi
    if [[ $check_only == --check ]]; then exit 0; fi
    sleep 45
done
test -z "$(git status --porcelain)"
inference=$(realpath -e --relative-to="$PWD" "$(jq -er '.inference_run' "$score/run.json")")
if [[ ! $inference =~ ^artifacts/inference/${h2}_val_seed42_attempt[0-9]+$ ]]; then
    printf 'Unexpected Porto E3-c inference path %s.\n' "$inference" >&2
    exit 1
fi
inference_sha=$(digest "$inference/run.json")
metrics_sha=
if [[ $(jq -er '.kind' "$score/run.json") == stage2_pilot10_portable_score ]]; then
    metrics_sha=$(digest "$score/metrics.json")
fi
jq -e --arg sha "$inference_sha" --arg metrics_sha "$metrics_sha" '
    .status == "completed" and .city == "porto" and .task == "destination" and .variant == "E3-c"
    and .split == "validation" and .source_inference_run_sha256 == $sha and .test_dispatch_allowed == false
    and (
        (.kind == "stage2_pilot10_destination_evaluation" and .selected_unique_coverage == 2422)
        or
        (.kind == "stage2_pilot10_portable_score" and .seed == 42 and .max_new_tokens == 1
         and .metrics.all_trips.samples == 2422 and .prediction_audit.rows == 2422
         and .prediction_audit.all_ids_prefixes_stop_flags_and_journal_verified
         and .metrics_sha256 == $metrics_sha)
    )
' "$score/run.json" >/dev/null
printf 'Using verified inference %s (%s).\n' "$inference" "$inference_sha"
if [[ $check_only == --check ]]; then exit 0; fi
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
    nice -n 10 ionice -c 3 uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_val --mode score \
    --preflight "$pre" --preflight-sha256 "$(digest "$pre/run.json")" \
    --sft-run "$fit" --sft-sha256 "$(digest "$fit/run.json")" \
    --terminal "$terminal" --terminal-sha256 "$(digest "$terminal")" \
    --baseline-equivalence "$equivalence" --baseline-equivalence-sha256 "$(digest "$equivalence")" \
    --portable-snapshot "$snapshot" --portable-snapshot-sha256 "$(digest "$snapshot")" \
    --inference "$inference" --inference-sha256 "$inference_sha" --output "$output"
jq -e --arg sha "$inference_sha" '.status == "completed" and .inference_sha256 == $sha
   and .validation_model_calls == 0' "$output/run.json" >/dev/null
sha256sum "$output/run.json" "$output/metrics.json"
