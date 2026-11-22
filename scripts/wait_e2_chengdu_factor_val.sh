#!/usr/bin/env bash
# Recover missing Chengdu factor VAL phases after the exact original workflow ends.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# == 2 && $1 =~ ^[0-9]+$ && $2 =~ ^[0-9]+$ ]]
pid=$1
start=$2
stem=stage3_e2_chengdu_factors_qwen_math_4090s_seed42_20261122_attempt1
sft=artifacts/runs/chengdu/"${stem}"_sft
terminal=artifacts/checks/"${stem}"_sft_terminal.json

active() {
    local stat cmd
    stat=$(cat "/proc/$pid/stat" 2>/dev/null) || return 1
    read -ra parts <<< "${stat##*) }"
    [[ ${parts[0]} != Z && ${parts[19]} == "$start" ]] || return 1
    cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null) || return 1
    [[ "$cmd" == *"scripts/run_e2_chengdu_cross_city_qwen_arm_4090s.sh factors 5 20261122_attempt1"* ]]
}

active
printf '%s watching original Chengdu factors workflow %s/%s\n' "$(date -Iseconds)" "$pid" "$start"
while active; do sleep 45; done
test "$(jq -er .status "$sft/run.json")" = completed
test "$(jq -er .status "$terminal")" = passed
test "$(jq -er .source_run_sha256 "$terminal")" = "$(sha256sum "$sft/run.json" | cut -d' ' -f1)"
echo "$(date -Iseconds) certified original Chengdu factor SFT available"

# Explicit retry only after the original process exits, leaving its artifacts intact.
for target in porto chengdu; do
    original=artifacts/inference/"${stem}_${target}_val"
    old_score=artifacts/diagnostics/"${stem}_${target}_score"
    pred=artifacts/inference/"${stem}_${target}_val_resume_attempt1"
    score=artifacts/diagnostics/"${stem}_${target}_score_resume_attempt1"
    if [[ -f "$old_score/run.json" && $(jq -r .status "$old_score/run.json") == completed ]]; then
        echo "$(date -Iseconds) $target original score completed"
        continue
    fi
    if [[ -f "$original/run.json" && $(jq -r .status "$original/run.json") == completed ]]; then
        pred=$original
    else
        printf '%s waiting for an idle card for %s\n' "$(date -Iseconds)" "$target"
        while true; do
            snapshot=$(nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)
            busy=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader)
            launched=false
            while IFS=, read -r gpu uuid mem util; do
                gpu=${gpu// /}; uuid=${uuid// /}; mem=${mem// /}; util=${util// /}
                [[ "$mem" =~ ^[0-9]+$ && "$util" == 0 && "$busy" != *"$uuid"* ]] || continue
                (( mem <= 24 )) || continue
                echo "$(date -Iseconds) attempting $target on idle GPU $gpu"
                if bash scripts/run_e2_chengdu_qwen_phase.sh infer factors "$sft" "$terminal" "$target" "$pred" --gpu "$gpu"; then
                    launched=true
                    break
                fi
                if [[ -e "$pred" || -e "artifacts/logs/${pred##*/}.log" ]]; then
                    printf 'Inference produced evidence of failure; inspect %s\n' "$pred" >&2
                    exit 3
                fi
            done <<< "$snapshot"
            [[ "$launched" == true ]] && break
            sleep 45
        done
    fi
    bash scripts/score_stage3_e2_chengdu_pilot10_val.sh "$target" factors "$pred" "$score"
done
