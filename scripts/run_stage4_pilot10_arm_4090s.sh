#!/usr/bin/env bash
# Run a matched H4 arm on the fixed pilot10 population through seven-task scoring.
set -euo pipefail
if [[ $# != 5 || ! $1 =~ ^(chengdu|porto)$ || ! $2 =~ ^E3-[abc]$ ||
      ! $3 =~ ^(g_only|u_only|joint_1_1|joint_2_1|joint_1_2)$ ||
      ! $4 =~ ^[0-9]+$ || ! $5 =~ ^[a-zA-Z0-9_]+$ ]]; then
    printf 'Usage: %s CITY E3_VARIANT ARM PHYSICAL_GPU ATTEMPT\n' "$0" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
test -z "$(git status --porcelain)"

city=$1
variant=$2
arm=$3
gpu=$4
attempt=$5
layout=${variant,,}
layout=${layout/-/}
input="stage4_${city}_${layout}_pilot10"
packet="artifacts/stage4_train_packets/${input}_train_packet_seed42_20261122_attempt1"
preflight="artifacts/checks/${input}_sft_stream_preflight_seed42_20261122_attempt1"
val_preflight="artifacts/checks/stage4_pilot10_h4_val_preflight_seed42_20261122_attempt1.json"

digest() {
    sha256sum "$1" | cut -d' ' -f1
}

packet_sha=$(digest "$packet/run.json")
preflight_sha=$(digest "$preflight/run.json")
val_preflight_sha=$(digest "$val_preflight")
jq -e --arg city "$city" --arg variant "$variant" --arg arm "$arm" '
    .kind == "stage4_pilot10_train_packet" and .status == "completed"
    and .city == $city and .variant == $variant and .seed == 42
    and .test_dispatch_allowed == false and .arms[$arm].planned_optimizer_steps > 0
' "$packet/run.json" >/dev/null
jq -e --arg sha "$packet_sha" --arg city "$city" --arg variant "$variant" '
    .kind == "stage4_pilot10_sft_stream_preflight" and .status == "completed"
    and .city == $city and .variant == $variant and .packet_sha256 == $sha
    and .sft_updates == 0 and .test_dispatch_allowed == false
' "$preflight/run.json" >/dev/null
val_key="$city/$variant"
val_packet=$(jq -er --arg key "$val_key" '
    select(.kind == "stage4_pilot10_val_preflight" and .status == "completed"
           and .seed == 42 and .validation_model_calls == 0 and .test_dispatch_allowed == false)
    | .arms[$key].packet
' "$val_preflight")
val_sha=$(jq -er --arg key "$val_key" '.arms[$key].packet_sha256' "$val_preflight")
[[ "$(realpath -e "$val_packet")" == "$PWD/artifacts/stage4_val_packets/"* ]]
test "$(digest "$val_packet/run.json")" = "$val_sha"

stem="${input}_${arm}_${attempt}"
engineering="artifacts/checks/${stem}_engineering"
sft="artifacts/runs/${city}/${stem}_sft"
terminal="artifacts/checks/${stem}_sft_terminal.json"
inference="artifacts/inference/${stem}_val"
g_score="artifacts/diagnostics/${stem}_val_g_score"
u_score="artifacts/diagnostics/${stem}_val_u_score"
for path in "$engineering" "$sft" "$terminal" "$inference" "$g_score" "$u_score"; do
    if [[ -e "$path" || -e "artifacts/logs/${path##*/}.log" ]]; then
        printf 'Use a new attempt ID because %s has an existing output or log.\n' "$path" >&2
        exit 2
    fi
done

export TOKENIZERS_PARALLELISM=false
mkdir -p artifacts/logs
uv run --frozen python - "$gpu" <<'PY'
import sys
from htp_reproduction.diagnose_pilot10_sft_replay import idle_unreserved
idle_unreserved(int(sys.argv[1]))
PY
train=(--packet "$packet" --packet-sha256 "$packet_sha"
       --preflight "$preflight" --preflight-sha256 "$preflight_sha")
gpu_run() {
    CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
        uv run --frozen python -m "$@"
}
cpu_run() {
    CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        nice -n 10 ionice -c 3 uv run --frozen python -m "$@"
}

printf 'H4 %s %s %s engineering and SFT on GPU %s\n' "$city" "$variant" "$arm" "$gpu"
trainer=htp_reproduction.stage4_pilot10_joint_sft_run
gpu_run "$trainer" "${train[@]}" --arm "$arm" --gpu "$gpu" --mode engineering \
    --output "$engineering" >"artifacts/logs/${engineering##*/}.log" 2>&1
gpu_run "$trainer" "${train[@]}" --arm "$arm" --gpu "$gpu" --mode full \
    --engineering-run "$engineering" --output "$sft" >"artifacts/logs/${sft##*/}.log" 2>&1
test "$(jq -er .status "$sft/run.json")" = completed
printf 'H4 CPU terminal audit of %s\n' "$sft"
cpu_run htp_reproduction.verify_stage4_pilot10_joint_sft "${train[@]}" \
    --sft-run "$sft" --sft-run-sha256 "$(digest "$sft/run.json")" --output "$terminal" \
    >"artifacts/logs/${terminal##*/}.log" 2>&1
test "$(jq -er .status "$terminal")" = passed

printf 'H4 seven-task VAL inference on GPU %s\n' "$gpu"
gpu_run htp_reproduction.stage4_pilot10_val_inference --gpu "$gpu" --train-packet "$packet" \
    --val-packet "$val_packet" --val-packet-sha256 "$val_sha" \
    --val-preflight "$val_preflight" --val-preflight-sha256 "$val_preflight_sha" \
    --terminal "$terminal" --terminal-sha256 "$(digest "$terminal")" --output "$inference" \
    >"artifacts/logs/${inference##*/}.log" 2>&1
test "$(jq -er .status "$inference/run.json")" = completed
eval_args=(--inference "$inference" --inference-sha256 "$(digest "$inference/run.json")")
printf 'H4 CPU generation and understanding scoring\n'
cpu_run htp_reproduction.stage4_pilot10_g_score_run "${eval_args[@]}" --output "$g_score" \
    >"artifacts/logs/${g_score##*/}.log" 2>&1
cpu_run htp_reproduction.stage4_pilot10_u_score_run "${eval_args[@]}" --output "$u_score" \
    >"artifacts/logs/${u_score##*/}.log" 2>&1
test "$(jq -er .status "$g_score/run.json")" = completed
test "$(jq -er .status "$u_score/run.json")" = completed
sha256sum "$g_score/run.json" "$u_score/run.json"
