#!/usr/bin/env bash
# Prepare both downstream tasks and native VAL from the city's independent gap60 fit.
set -euo pipefail
check=false
tasks=(given_route destination)
while [[ "${1-}" == --* ]]; do
    case "$1" in
        --check) check=true ;;
        --given-route-only) tasks=(given_route) ;;
        *) break ;;
    esac
    shift
done
if [[ $# != 1 || ! $1 =~ ^(chengdu|porto)$ ]]; then
    printf 'Usage: %s [--check] [--given-route-only] CITY\n' "$0" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
test -z "$(git status --porcelain)"

city=$1
layout=rule_gap60s
stem="stage3_${city}_e5_${layout}_pilot10"
tokenizer="artifacts/runs/$city/${stem}_tokenizer_seed42_attempt1"
manifest="artifacts/pilot10/stage234_${city}_pilot10_population_seed42_attempt1"
cost="artifacts/stage3_e5/stage3_${city}_e5_pilot10_train_cost_seed42_attempt1"
cost_terminal="artifacts/checks/stage3_${city}_e5_pilot10_train_cost_terminal_seed42_attempt1"
model_terminal="artifacts/checks/${stem}_tokenizer_terminal_seed42_attempt1"
matching="artifacts/stage2_prefix/stage2_${city}_prefix80_full_matching_seed42_attempt1"
labels="artifacts/stage2_destination/stage2_${city}_full_destination_labels_seed42_attempt1"
native="artifacts/diagnostics/${stem}_native_reconstruction_val_seed42_20261122_attempt1"
base=(--city "$city" --layout "$layout" --tokenizer "$tokenizer" --manifest "$manifest" --cost-run "$cost"
      --cost-terminal "$cost_terminal")
digest() { sha256sum "$1" | cut -d' ' -f1; }

required_inputs=("$manifest" "$cost")
if (( ${#tasks[@]} == 2 )); then
    required_inputs+=("$matching" "$labels")
fi
for path in "${required_inputs[@]}"; do
    jq -e --arg city "$city" '.status == "completed" and .city == $city and .seed == 42' "$path/run.json" >/dev/null
done
jq -e --arg city "$city" '.status == "passed" and .city == $city and .seed == 42' "$cost_terminal/run.json" >/dev/null

stage() {
    local module=$1 status=$2 out=$3 log code start
    shift 3
    local -a cmd=(uv run --frozen python -m "htp_reproduction.$module" "$@" --output "$out")
    if [[ "$check" == true ]]; then
        printf '%s %s\n' "$status" "$out"
        return
    fi
    if [[ -e "$out" ]]; then
        jq -e --arg code "htp_reproduction.$module" --arg status "$status" --arg city "$city" --arg layout "$layout" '
            .status == $status and .city == $city and .layout == $layout and .seed == 42
            and .command[5] == $code
        ' "$out/run.json" >/dev/null
        return
    fi
    log=$(mktemp "artifacts/logs/${out##*/}.XXXXXX.log")
    printf '%s %s\n' "$module" "$log"
    while true; do
        code=0
        start=$(stat -c %s "$log")
        CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
            TOKENIZERS_PARALLELISM=false nice -n 10 ionice -c 3 "${cmd[@]}" >>"$log" 2>&1 || code=$?
        if (( code == 0 )); then
            break
        fi
        if [[ -e "$out" ]] || ! tail -c "+$((start + 1))" "$log" | grep 'BlockingIOError:.*Resource temporarily unavailable' >/dev/null; then
            return "$code"
        fi
        sleep 30
    done
    test "$(jq -er .status "$out/run.json")" = "$status"
    sha256sum "$out/run.json"
}

if [[ "$check" == false ]]; then
    jq -e --arg city "$city" --arg layout "$layout" '
        .kind == "stage3_e5_pilot10_tokenizer_training" and .status == "completed"
        and .city == $city and .layout == $layout and .seed == 42 and .test_dispatch_allowed == false
    ' "$tokenizer/run.json" >/dev/null
    mkdir -p artifacts/logs artifacts/gpu_locks
    exec 9>"artifacts/gpu_locks/${stem}_postfit.lock"
    flock -n 9
fi
stage verify_stage3_e5_pilot10_tokenizer passed "$model_terminal" "${base[@]}"
certified=("${base[@]}" --model-terminal "$model_terminal")
for task in "${tasks[@]}"; do
    view=full_native
    match=()
    targets=()
    if [[ "$task" == destination ]]; then
        view=prefix80
        match=(--matching "$matching")
        targets=(--labels "$labels")
    fi
    encoded="artifacts/stage3_e5_encoded/${stem}_${view}_encoding_seed42_attempt1"
    encoded_terminal="artifacts/checks/${stem}_${view}_encoding_terminal_seed42_attempt1"
    corpus="artifacts/stage3_e5_tasks/${stem}_${task}_corpus_seed42_attempt1"
    verified="artifacts/checks/${stem}_${task}_corpus_terminal_seed42_attempt1"
    sft="artifacts/checks/${stem}_${task}_sft_cpu_preflight_seed42_attempt1"
    val="artifacts/checks/${stem}_${task}_val_input_preflight_seed42_20261122_attempt1"
    encode=("${certified[@]}" "${match[@]}" --view "$view")
    task_args=("${certified[@]}" "${match[@]}" "${targets[@]}" --task "$task" --encoded "$encoded"
               --encoded-terminal "$encoded_terminal")
    stage stage3_e5_pilot10_encode_run completed "$encoded" "${encode[@]}"
    stage stage3_e5_pilot10_encoded_source passed "$encoded_terminal" "${encode[@]}" --encoded "$encoded"
    stage stage3_e5_pilot10_task_corpus completed "$corpus" "${task_args[@]}"
    stage verify_stage3_e5_pilot10_task_corpus passed "$verified" "${task_args[@]}" --corpus "$corpus"
    stage stage3_e5_pilot10_sft_preflight completed "$sft" "${task_args[@]}" --corpus "$corpus" --verification "$verified"
    sft_sha=
    if [[ "$check" == false ]]; then sft_sha=$(digest "$sft/run.json"); fi
    stage stage3_e5_pilot10_val completed "$val" --mode preflight --preflight "$sft" --preflight-sha256 "$sft_sha"
done
full="artifacts/stage3_e5_encoded/${stem}_full_native_encoding_seed42_attempt1"
stage stage3_e5_pilot10_reconstruction completed "$native" "${certified[@]}" --encoded "$full"
