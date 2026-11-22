#!/usr/bin/env bash
# Use the frozen Chengdu-source E2 corpus without tying validation to the training GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
usage() {
    printf '%s\n' "Usage: $0 check {4090s|3090s}" \
        "       $0 train-raw {4090s|3090s} --gpu INDEX" \
        "       $0 infer {raw|factors} SFT TERMINAL {chengdu|porto} OUTPUT --gpu INDEX" >&2
    exit 2
}
[[ $# -ge 2 ]] || usage
test -z "$(git status --porcelain)"
corpus=artifacts/stage3_tasks/stage3_e2_pilot10_qwen_route_corpus_seed42_20261122_attempt1
corpus_sha=c193be55d003dad809f079e3302d8d82dff77b462ef8c3d3e11ed19224de6c26
chengdu=artifacts/diagnostics/stage4_chengdu_pilot10_od_conditions_seed42_20261122_attempt1
chengdu_sha=ddfd5fd94f98302e9f5c1b65fb5419df5e3a1aab321e90f9c754ae73284d3457
porto=artifacts/diagnostics/stage4_porto_pilot10_od_conditions_seed42_20261122_attempt1
porto_sha=8590c1aa8a3d76ddc0f58b35e9cde9de2566a360b9f14aa15329d662963c11e5
digest() { sha256sum "$1" | cut -d' ' -f1; }

check_inputs() {
    local rep=$1 target=$2 path
    test "$(digest "$corpus/run.json")" = "$corpus_sha"
    if [[ "$target" == porto ]]; then
        test "$(digest "$porto/run.json")" = "$porto_sha"
        path="artifacts/checks/stage3_e2_chengdu_to_porto_${rep}_cross_city_preflight_seed42_20261122_attempt1/run.json"
        jq -e --arg r "$rep" --arg c "$corpus_sha" --arg d "$porto_sha" '
            .kind=="stage3_e2_pilot10_cross_city_eval" and .status=="completed" and .operation=="preflight"
            and .contract.source_domain=="chengdu" and .contract.target_domain=="porto"
            and .contract.representation==$r and .contract.requested==2422 and .contract.horizon==256
            and .all_ods_reachable==true and .test_dispatch_allowed==false
            and .corpus_sha256==$c and .conditions_sha256==$d
        ' "$path" >/dev/null
    else
        test "$(digest "$chengdu/run.json")" = "$chengdu_sha"
    fi
}

check_raw_host() {
    local host=$1
    check_inputs raw chengdu
    check_inputs raw porto
    if [[ "$host" == 3090s ]]; then
        local root=artifacts/checks
        local train="$root/stage3_e2_chengdu_raw_qwen_math_3090s_seed42_20261122_preflight_attempt1/run.json"
        local local_val="$root/stage3_e2_chengdu_to_chengdu_raw_preflight_3090s_seed42_20261122_attempt1/run.json"
        local transfer="$root/stage3_e2_chengdu_to_porto_raw_preflight_3090s_seed42_20261122_attempt1/run.json"
        test "$(digest "$train")" = 05cd04e618353e8347b7a81cb26bd9a3c19b523ed81b739656c22e154a07db3f
        test "$(digest "$local_val")" = ce661051517ced05ae60bb44a0456afaab51531946c9ed4e6509845594ed8dc0
        test "$(digest "$transfer")" = 6812ac9ba235510e09ff81fa14927ce2f9b81e3cc200c038d7138352a957baf0
    fi
}

gpu_check() {
    CUDA_VISIBLE_DEVICES='' uv run --frozen python -c \
        'import sys; from htp_reproduction.diagnose_pilot10_sft_replay import idle_unreserved; idle_unreserved(int(sys.argv[1]))' "$gpu"
}
gpu_run() {
    CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
        uv run --frozen python -m "$@"
}
gpu_eval() {
    CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
        uv run --frozen python scripts/run_seeded_e2_validation.py "$@"
}
cpu_run() {
    CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        nice -n 10 ionice -c 3 uv run --frozen python -m "$@"
}
fresh() {
    for f; do
        [[ ! -e "$f" && ! -e "artifacts/logs/${f##*/}.log" ]] || {
            printf 'Existing output or log for %s\n' "$f" >&2
            exit 2
        }
    done
}

export TOKENIZERS_PARALLELISM=false
case "$1" in
check)
    [[ $# == 2 && $2 =~ ^(4090s|3090s)$ ]] || usage
    check_raw_host "$2"
    printf '%s E2 raw training and both VAL inputs verified\n' "$2"
    ;;
train-raw)
    [[ $# == 4 && $2 =~ ^(4090s|3090s)$ && $3 == --gpu && $4 =~ ^[0-9]+$ ]] || usage
    host=$2
    gpu=$4
    stem=stage3_e2_chengdu_raw_qwen_math_"$host"_seed42_20261122_attempt2
    engineering=artifacts/checks/"${stem}"_engineering
    sft=artifacts/runs/chengdu/"${stem}"_sft
    terminal=artifacts/checks/"${stem}"_sft_terminal.json
    check_raw_host "$host"
    fresh "$engineering" "$sft" "$terminal"
    gpu_check
    mkdir -p artifacts/logs
    common=(--representation raw --corpus "$corpus" --corpus-sha256 "$corpus_sha" --domain chengdu --gpu "$gpu")
    module=htp_reproduction.stage3_e2_pilot10_route_sft
    gpu_run "$module" "${common[@]}" --mode engineering --output "$engineering" >"artifacts/logs/${engineering##*/}.log" 2>&1
    gpu_run "$module" "${common[@]}" --mode full --engineering-run "$engineering" --output "$sft" >"artifacts/logs/${sft##*/}.log" 2>&1
    test "$(jq -er .status "$sft/run.json")" = completed
    cpu_run htp_reproduction.verify_stage3_e2_pilot10_route_sft --sft-run "$sft" --sft-sha256 "$(digest "$sft/run.json")" \
        --engineering-run "$engineering" --output "$terminal" >"artifacts/logs/${terminal##*/}.log" 2>&1
    test "$(jq -er .status "$terminal")" = passed
    sha256sum "$terminal"
    ;;
infer)
    [[ $# == 8 && $2 =~ ^(raw|factors)$ && $5 =~ ^(chengdu|porto)$ && $7 == --gpu && $8 =~ ^[0-9]+$ ]] || usage
    rep=$2
    sft=$(realpath -e "$3")
    terminal=$(realpath -e "$4")
    target=$5
    out=$6
    gpu=$8
    [[ "$sft" == "$PWD/artifacts/runs/chengdu/"* && "$terminal" == "$PWD/artifacts/checks/"* &&
       "$out" =~ ^artifacts/inference/stage3_e2_chengdu_[a-zA-Z0-9_]+$ ]] || usage
    check_inputs "$rep" "$target"
    sft_sha=$(digest "$sft/run.json")
    terminal_sha=$(digest "$terminal")
    jq -e --arg rep "$rep" --arg sha "$sft_sha" '
        .kind=="stage3_e2_pilot10_qwen_route_sft_terminal" and .status=="passed"
        and .source_domain=="chengdu" and .representation==$rep and .source_run_sha256==$sha
        and .seed==42 and .test_dispatch_allowed==false
    ' "$terminal" >/dev/null
    fresh "$out"
    gpu_check
    mkdir -p artifacts/logs
    common=(--operation infer --representation "$rep" --corpus "$corpus" --corpus-sha256 "$corpus_sha"
        --sft-run "$sft" --sft-sha256 "$sft_sha" --terminal "$terminal" --terminal-sha256 "$terminal_sha"
        --gpu "$gpu" --output "$out")
    if [[ "$target" == porto ]]; then
        preflight="artifacts/checks/stage3_e2_chengdu_to_porto_${rep}_cross_city_preflight_seed42_20261122_attempt1/run.json"
        gpu_eval htp_reproduction.stage3_e2_pilot10_cross_city_eval "${common[@]}" \
            --conditions "$porto" --conditions-sha256 "$porto_sha" --preflight "$preflight" \
            --preflight-sha256 "$(digest "$preflight")" >"artifacts/logs/${out##*/}.log" 2>&1
    else
        gpu_eval htp_reproduction.stage3_e2_pilot10_route_eval "${common[@]}" --domain chengdu --decode graph \
            --conditions "$chengdu" --conditions-sha256 "$chengdu_sha" >"artifacts/logs/${out##*/}.log" 2>&1
    fi
    test "$(jq -er .status "$out/run.json")" = completed
    sha256sum "$out/run.json"
    ;;
*) usage ;;
esac
