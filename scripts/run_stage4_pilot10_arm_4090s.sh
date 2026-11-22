#!/usr/bin/env bash
# Run a matched H4 arm on the fixed pilot10 population through seven-task scoring.
set -euo pipefail
phase=all
case ${1-} in
    --check) phase=check; shift ;;
    --sft-only) phase=sft; shift ;;
    --infer-only) phase=infer; shift ;;
esac
if [[ ( $# != 5 && $# != 6 ) || ! $1 =~ ^(chengdu|porto)$ || ! $2 =~ ^E3-[abc]$ ||
      ! $3 =~ ^(g_only|u_only|joint_1_1|joint_2_1|joint_1_2)$ ||
      ! $4 =~ ^[0-9]+$ || ! $5 =~ ^[a-zA-Z0-9_]+$ ||
      ! ${6-default} =~ ^(default|continuous|random_backbone|pretrained_backbone|random_tokens|projected_tokens)$ ]]; then
    printf 'Usage: %s [--check|--sft-only|--infer-only] CITY E3_VARIANT ARM PHYSICAL_GPU ATTEMPT [CONTROL]\n' "$0" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
test -z "$(git status --porcelain)"

city=$1
variant=$2
arm=$3
gpu=$4
attempt=$5
control=${6-default}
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

control_args=()
case "$control" in
    continuous)
        plan="artifacts/checks/${input}_continuous_input_layout_seed42_20261122_attempt1"
        features="artifacts/diagnostics/${input}_continuous_features_full_seed42_20261122_attempt1"
        binding="artifacts/checks/${input}_continuous_binding_readback_seed42_20261122_attempt1.json"
        # The initial Porto E3-c full verification used the earlier receipt name.
        if [[ $city == porto && $layout == e3c && ! -f $binding ]]; then
            binding="artifacts/checks/${input}_continuous_features_full_verified_seed42_20261122_attempt1.json"
        fi
        plan_sha=$(digest "$plan/run.json")
        features_sha=$(digest "$features/run.json")
        jq -e --arg packet "$packet_sha" --arg val "$val_sha" --arg city "$city" --arg variant "$variant" '
            .status == "completed" and .kind == "stage4_pilot10_continuous_input_plan"
            and .train_packet_sha256 == $packet and .val_packet_sha256 == $val
            and .city == $city and .variant == $variant and .validation_labels_read == false
        ' "$plan/run.json" >/dev/null
        jq -e --arg plan "$plan_sha" --arg features "$features_sha" --arg city "$city" '
            .status == "passed" and .plan_sha256 == $plan and .features_sha256 == $features
            and .city == $city and .seed == 42 and .test_dispatch_allowed == false
        ' "$binding" >/dev/null
        control_args=(--continuous-plan "$plan" --continuous-plan-sha256 "$plan_sha"
                      --continuous-features "$features" --continuous-features-sha256 "$features_sha")
        ;;
    random_backbone|pretrained_backbone)
        recipe=${control%_backbone}
        backbone="artifacts/checks/${input}_backbone_initialization_preflight_seed42_20261122_attempt1/run.json"
        jq -e --arg packet "$packet_sha" --arg city "$city" --arg variant "$variant" '
            .status == "completed" and .kind == "stage4_pilot10_backbone_initialization_preflight"
            and .packet_sha256 == $packet and .city == $city and .variant == $variant
            and .initial_adapter_bitwise_identical and .random_reconstruction_bitwise_identical
            and .test_dispatch_allowed == false
        ' "$backbone" >/dev/null
        control_args=(--backbone-init "$recipe")
        ;;
    random_tokens|projected_tokens)
        scheme=${control%_tokens}
        init_attempt=1
        if [[ $layout == e3c ]]; then init_attempt=2; fi
        init="artifacts/checks/${input}_token_initialization_seed42_20261122_attempt${init_attempt}"
        init_sha=$(digest "$init/run.json")
        jq -e --arg packet "$packet_sha" --arg city "$city" --arg variant "$variant" --arg scheme "$scheme" '
            .status == "completed" and .kind == "stage4_pilot10_new_token_initialization"
            and .packet_sha256 == $packet and .city == $city and .variant == $variant
            and (.schemes | index($scheme) != null) and .test_dispatch_allowed == false
        ' "$init/run.json" >/dev/null
        control_args=(--token-init "$init" --token-init-sha256 "$init_sha" --token-init-scheme "$scheme")
        ;;
esac

stem="${input}_${arm}"
if [[ $control != default ]]; then stem+="_$control"; fi
stem+="_$attempt"
engineering="artifacts/checks/${stem}_engineering"
sft="artifacts/runs/${city}/${stem}_sft"
terminal="artifacts/checks/${stem}_sft_terminal.json"
inference="artifacts/inference/${stem}_val"
g_score="artifacts/diagnostics/${stem}_val_g_score"
u_score="artifacts/diagnostics/${stem}_val_u_score.json"
if [[ $phase == infer ]]; then
    paths=("$inference")
    jq -e --arg sft "$(realpath -e "$sft")" --arg sha "$(digest "$sft/run.json")" \
        --arg city "$city" --arg variant "$variant" --arg arm "$arm" '
        .kind == "stage4_pilot10_joint_sft_terminal" and .status == "passed"
        and .city == $city and .variant == $variant and .arm == $arm and .test_dispatch_allowed == false
        and .sft_run == $sft and .sft_run_sha256 == $sha
    ' "$terminal" >/dev/null
else
    paths=("$engineering" "$sft" "$terminal" "$inference" "$g_score" "$u_score")
fi
for path in "${paths[@]}"; do
    if [[ -e "$path" || -e "artifacts/logs/${path##*/}.log" ]]; then
        printf 'Use a new attempt ID because %s has an existing output or log.\n' "$path" >&2
        exit 2
    fi
done

if [[ $phase == check ]]; then
    printf 'H4 source checks passed: %s %s %s %s\n' "$city" "$variant" "$arm" "$control"
    printf 'Train: %s (%s)\nVAL: %s (%s)\nOutput: %s\n' "$packet" "$packet_sha" "$val_packet" "$val_sha" "$sft"
    if (( ${#control_args[@]} )); then printf 'Control: %s\n' "${control_args[*]}"; fi
    exit 0
fi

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

if [[ $phase != infer ]]; then
    printf 'H4 %s %s %s engineering and SFT on GPU %s\n' "$city" "$variant" "$arm" "$gpu"
    trainer=htp_reproduction.stage4_pilot10_joint_sft_run
    gpu_run "$trainer" "${train[@]}" "${control_args[@]}" --arm "$arm" --gpu "$gpu" --mode engineering \
        --output "$engineering" >"artifacts/logs/${engineering##*/}.log" 2>&1
    gpu_run "$trainer" "${train[@]}" "${control_args[@]}" --arm "$arm" --gpu "$gpu" --mode full \
        --engineering-run "$engineering" --output "$sft" >"artifacts/logs/${sft##*/}.log" 2>&1
    test "$(jq -er .status "$sft/run.json")" = completed
    printf 'H4 CPU terminal audit of %s\n' "$sft"
    cpu_run htp_reproduction.verify_stage4_pilot10_joint_sft "${train[@]}" \
        --sft-run "$sft" --sft-run-sha256 "$(digest "$sft/run.json")" --output "$terminal" \
        >"artifacts/logs/${terminal##*/}.log" 2>&1
    test "$(jq -er .status "$terminal")" = passed
fi
if [[ $phase == sft ]]; then exit 0; fi

printf 'H4 seven-task VAL inference on GPU %s\n' "$gpu"
gpu_run htp_reproduction.stage4_pilot10_val_inference --gpu "$gpu" --train-packet "$packet" \
    --val-packet "$val_packet" --val-packet-sha256 "$val_sha" \
    --val-preflight "$val_preflight" --val-preflight-sha256 "$val_preflight_sha" \
    --terminal "$terminal" --terminal-sha256 "$(digest "$terminal")" --output "$inference" \
    >"artifacts/logs/${inference##*/}.log" 2>&1
test "$(jq -er .status "$inference/run.json")" = completed
if [[ $phase == infer ]]; then exit 0; fi
printf 'H4 CPU generation and understanding scoring\n'
exec bash scripts/score_stage4_pilot10_val_cpu.sh "$inference"
