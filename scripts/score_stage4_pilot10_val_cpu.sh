#!/usr/bin/env bash
# Score completed H4 VAL predictions using the authoritative CPU references on this host.
set -euo pipefail

if [[ $# != 1 && $# != 2 ]]; then
    printf 'Usage: %s INFERENCE_RUN_DIRECTORY [ORIGINAL_RUN_STEM]\n' "$0" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
test -z "$(git status --porcelain)"
inference=$(realpath -e "$1")
if [[ "$(dirname "$inference")" != "$PWD/artifacts/inference" || "$inference" != *_val ]]; then
    printf 'Expected a completed H4 directory directly under artifacts/inference with a _val suffix.\n' >&2
    exit 2
fi
manifest="$inference/run.json"
jq -e '
    .kind == "stage4_pilot10_val_inference" and .status == "completed"
    and .split == "validation" and .seed == 42 and .test_dispatch_allowed == false
' "$manifest" >/dev/null
digest=$(sha256sum "$manifest" | cut -d' ' -f1)
stem=$(basename "$inference" _val)
if [[ $# == 2 ]]; then
    [[ $2 =~ ^[a-zA-Z0-9_]+$ && $stem == "$2"_retry* ]]
    retry=${stem#"$2"_retry}
    [[ $retry =~ ^[1-9][0-9]*$ ]]
    stem=$2
fi
mkdir -p artifacts/logs artifacts/diagnostics

score() {
    local module=$1 output=$2 receipt=$3 kind=$4
    local log="artifacts/logs/${output##*/}.log"
    if [[ -e "$output" ]]; then
        jq -e --arg sha "$digest" --arg path "$inference" --arg kind "$kind" '
            .kind == $kind and .status == "completed"
            and .inference_sha256 == $sha and .inference == $path
            and .split == "validation" and .test_dispatch_allowed == false
        ' "$receipt" >/dev/null
        return
    fi
    if [[ -e "$log" ]]; then
        printf 'Scoring log already exists at %s. Inspect it before retrying.\n' "$log" >&2
        return 2
    fi
    (
        set -o noclobber
        # Best-effort priority 7 preserves progress while other jobs read the disk.
        CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
            nice -n 10 ionice -c 2 -n 7 uv run --frozen python -m "$module" \
                --inference "$inference" --inference-sha256 "$digest" --output "$output" >"$log" 2>&1
    ) || return
    jq -e --arg sha "$digest" --arg kind "$kind" '
        .kind == $kind and .status == "completed" and .inference_sha256 == $sha
    ' "$receipt" >/dev/null
}

g_score="artifacts/diagnostics/${stem}_val_g_score"
u_score="artifacts/diagnostics/${stem}_val_u_score.json"
g_status=0
u_status=0
score htp_reproduction.stage4_pilot10_g_score_run "$g_score" "$g_score/run.json" \
    stage4_pilot10_g_evaluation || g_status=$?
score htp_reproduction.stage4_pilot10_u_score_run "$u_score" "$u_score" \
    stage4_pilot10_u_evaluation || u_status=$?
if (( g_status != 0 || u_status != 0 )); then
    printf 'H4 VAL scoring exit codes: generation=%s understanding=%s\n' "$g_status" "$u_status" >&2
    exit 1
fi
sha256sum "$g_score/run.json" "$u_score"
