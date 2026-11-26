#!/usr/bin/env bash
# Run independent Porto POI arms from the certified pair through sealed validation.
set -euo pipefail
usage() {
    printf 'Usage: bash %s {check|train|infer|score} TASK ARM ATTEMPT [GPU]\n' "$0" >&2
    exit 2
}
[[ $# -ge 4 && $1 =~ ^(check|train|infer|score)$ && $2 =~ ^(given_route|next_road)$ &&
   $3 =~ ^(masked|poi)$ && $4 =~ ^[A-Za-z0-9_]+$ ]] || usage
op=$1
task=$2
arm=$3
attempt=$4
gpu=${5-}
if [[ $op == train || $op == infer ]]; then
    [[ $# == 5 && $gpu =~ ^[0-9]+$ ]] || usage
else
    [[ $# == 4 ]] || usage
fi
cd "$(dirname "$0")/.."
test -z "$(git status --porcelain)"
stem=stage3_porto_e_poi_pilot10_e3a
packet="artifacts/stage3_tasks/""$stem""_pairs_seed42_20261122_attempt1"
proof="artifacts/checks/""$stem""_pairs_seed42_20261122_attempt1_verified.json"
prep="artifacts/checks/""$stem""_""$task""_""$arm""_preflight_seed42_20261122_attempt1"
run="$stem"_"$task"_"$arm"_seed42_20261122_"$attempt"
eng="artifacts/checks/""$run""_engineering"
sft="artifacts/runs/porto/""$run""_sft"
terminal="artifacts/checks/""$run""_sft_terminal.json"
pred="artifacts/inference/""$run""_val"
score="artifacts/diagnostics/""$run""_val_scored"
digest() { sha256sum "$1" | cut -d' ' -f1; }
fresh() {
    for path in "$@"; do
        if [[ -e $path || -L $path ]]; then
            printf 'Attempt output exists at %s\n' "$path" >&2
            exit 2
        fi
    done
}
idle() {
    CUDA_VISIBLE_DEVICES="$gpu" uv run --frozen python -c \
       'import sys; from htp_reproduction.diagnose_pilot10_sft_replay import idle_unreserved; idle_unreserved(int(sys.argv[1]))' "$gpu"
}
csha=$(digest "$packet/run.json")
proofsha=$(digest "$proof")
prep_sha=$(digest "$prep/run.json")
jq -e --arg c "$csha" --arg proof "$proofsha" --arg t "$task" --arg a "$arm" '
    .kind=="stage3_porto_e_poi_pilot10_e3a_sft" and .status=="completed" and .mode=="preflight"
    and .task==$t and .arm==$a and .variant=="E3-a" and .corpus_sha256==$c
    and .verification_sha256==$proof and .labels_in_blind_packet==false
    and .test_dispatch_allowed==false
' "$prep/run.json" >/dev/null
public_sha=$(digest "$prep/public_val.parquet")
[[ $(jq -r .blind_val_sha256 "$prep/run.json") == "$public_sha" ]]
if [[ $op == check ]]; then
    printf 'Porto E3-a %s %s corpus=%s verified=%s preflight=%s\n' "$task" "$arm" "$csha" "$proofsha" "$prep_sha"
    exit
fi
common=(--corpus "$packet" --corpus-sha256 "$csha" --verification "$proof" --verification-sha256 "$proofsha"
        --task "$task" --arm "$arm")
blind=(--preflight "$prep" --preflight-sha256 "$prep_sha")
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
set -o noclobber
case "$op" in
    train)
        fresh "$eng" "$sft" "$terminal"
        idle
        CUDA_VISIBLE_DEVICES="$gpu" uv run --frozen python -m htp_reproduction.stage3_e_poi_pilot10_e3a_sft \
          "${common[@]}" --mode engineering --gpu "$gpu" --output "$eng" >"artifacts/logs/""$run""_engineering.log" 2>&1
        CUDA_VISIBLE_DEVICES="$gpu" uv run --frozen python -m htp_reproduction.stage3_e_poi_pilot10_e3a_sft \
          "${common[@]}" --mode full --engineering-run "$eng" --gpu "$gpu" --output "$sft" >"artifacts/logs/""$run""_sft.log" 2>&1
        CUDA_VISIBLE_DEVICES='' uv run --frozen python -m htp_reproduction.verify_stage3_e_poi_pilot10_e3a_sft \
          --sft-run "$sft" --sft-sha256 "$(digest "$sft/run.json")" --engineering-run "$eng" --output "$terminal" \
          >"artifacts/logs/""$run""_terminal.log" 2>&1
        sha256sum "$terminal"
        ;;
    infer)
        fresh "$pred"
        idle
        CUDA_VISIBLE_DEVICES="$gpu" uv run --frozen python -m htp_reproduction.stage3_e_poi_pilot10_e3a_eval \
          --operation infer "${blind[@]}" --gpu "$gpu" --sft-run "$sft" --sft-sha256 "$(digest "$sft/run.json")" \
          --terminal "$terminal" --terminal-sha256 "$(digest "$terminal")" --output "$pred" >"artifacts/logs/""$run""_val.log" 2>&1
        sha256sum "$pred/run.json"
        ;;
    score)
        mkdir -p artifacts/gpu_locks
        exec 9>>"artifacts/gpu_locks/${run}_score.lock"
        flock -x 9
        prediction_sha=$(digest "$pred/run.json")
        if [[ -e $score || -L $score ]]; then
            [[ -d $score && ! -L $score && ! -L $score/run.json && ! -L $score/metrics.json ]]
            jq -e --arg p "$prediction_sha" --arg pre "$prep_sha" --arg corpus "$csha" \
                --arg proof "$proofsha" --arg task "$task" --arg arm "$arm" \
                --arg sha "$(digest "$score/metrics.json")" \
                --slurpfile prediction "$pred/run.json" --slurpfile metrics "$score/metrics.json" '
                .kind=="stage3_porto_e_poi_pilot10_e3a_eval" and .status=="completed"
                and .operation=="score" and .device=="cpu" and .gpu_hours==0
                and .city=="porto" and .variant=="E3-a" and .split=="validation" and .seed==42
                and .test_dispatch_allowed==false and .task==$task and .arm==$arm
                and .predictions_sha256==$p and .preflight_sha256==$pre
                and .corpus_sha256==$corpus and .verification_sha256==$proof
                and .sft_sha256==$prediction[0].sft_sha256
                and .terminal_sha256==$prediction[0].terminal_sha256
                and .val_requests==2422 and .val_support_count==$prediction[0].val_support_count
                and .metrics_sha256==$sha and .metrics==$metrics[0]
                and .val_support_count==(if $task=="given_route" then .metrics.requested_samples
                                        else .metrics.has_next_road.trips end)
            ' "$score/run.json" >/dev/null
            printf 'Verified existing score for %s\n' "$run"
        else
            CUDA_VISIBLE_DEVICES='' uv run --frozen python scripts/score_stage3_cached_vocab.py htp_reproduction.stage3_e_poi_pilot10_e3a_eval \
              --operation score "${blind[@]}" --predictions "$pred" --predictions-sha256 "$prediction_sha" \
              --output "$score" >"artifacts/logs/""$run""_val_scored.log" 2>&1
        fi
        sha256sum "$score/run.json"
        ;;
esac
