#!/usr/bin/env bash
# Run the two E3-a speed arms on the same host and score the frozen pair.
set -euo pipefail
check=false
if [[ "${1-}" == --check ]]; then
    check=true
    shift
fi
if [[ $# != 3 || ! $1 =~ ^(chengdu|porto)$ || ! $2 =~ ^[0-9]+$ || ! $3 =~ ^[a-zA-Z0-9_]+$ ]]; then
    printf 'Usage: %s [--check] CITY PHYSICAL_GPU ATTEMPT\n' "$0" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
test -z "$(git status --porcelain)"
city=$1
gpu=$2
attempt=$3
digest() { sha256sum "$1" | cut -d' ' -f1; }

variant=E3-a
h2=artifacts/diagnostics/stage2_h2_primary_destination_gate_review_seed42_20261122_attempt2/run.json
test "$(digest "$h2")" = 34cc5c2b1e0d413ecb6b392d57125819bd7c3a3535de9c88844e4e70029e0784
jq -e '.status == "completed" and .seed == 42 and .test_dispatch_allowed == false
       and .e3c_fails_required_primary_destination == true and .downstream_reference == "E3-a"' "$h2" >/dev/null
case "$city" in
    chengdu)
        city_rows=51653
        prior_sha=d7c3cc4134083b1211dd455d709451ae036b638a0035d492043e57fab6d0949b
        engineering_attempt=2
        engineering_sha=add968b94a69925a2bc0103035e763a3fff7c49c10a9f2834ca2ac3c4d8c1942
        ;;
    porto)
        city_rows=51377
        prior_sha=7464458d01b8b0d1e971a66ec5fde8808d094312f02fb44373796192d65a16de
        engineering_attempt=1
        engineering_sha=29ce6e12366cb946d87fbd7fda698f01766ea1a6c4e8f3aaab0b35791148110b
        ;;
esac
manifest="artifacts/pilot10/stage234_${city}_pilot10_population_seed42_attempt1"
prior="artifacts/checks/stage3_${city}_e3prime_pilot10_train_prior_seed42_20261122_attempt2_verified.json"
engineering="artifacts/diagnostics/stage3_${city}_e3prime_e3a_paired_evaluation_engineering_seed42_20261122_attempt${engineering_attempt}/run.json"
test "$(digest "$prior")" = "$prior_sha"
test "$(digest "$engineering")" = "$engineering_sha"
prior_run_sha=$(jq -er '.source_run_sha256' "$prior")
jq -e --arg city "$city" --arg variant "$variant" --arg prior "$prior_run_sha" --arg manifest "$(digest "$manifest/run.json")" '
    .status == "completed" and .engineering_only == true and .city == $city and .variant == $variant
    and .test_dispatch_allowed == false and .seed == 42
    and .prior_run_sha256 == $prior and .manifest_sha256 == $manifest
' "$engineering" >/dev/null

CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    uv run --frozen python - "$city" "$manifest" "$prior_run_sha" <<'PYCHECK'
import sys

import numpy as np

from htp_reproduction.h1_sources import Evidence
from htp_reproduction.stage2_pilot10_model_source import owned
from htp_reproduction.stage3_e3prime_pilot10_rhythm_probe import read_targets

city, folder, sha = sys.argv[1:]
manifest = owned(folder)
labels = {
    split: {'traj_ids': np.load(manifest / (split + '_traj_ids.npy'), allow_pickle=False)}
    for split in ('train', 'validation')
}
evidence = Evidence()
targets = read_targets(city, manifest, sha, labels, evidence)
evidence.recheck()
print('Frozen rhythm labels checked:', {split: len(ys) for split, (_, ys) in targets.items()}, flush=True)
PYCHECK

stem="stage3_${city}_e3prime_e3a"
absolute="artifacts/runs/$city/${stem}_absolute_pilot10_seed42_${attempt}"
relative="artifacts/runs/$city/${stem}_relative_pilot10_seed42_${attempt}"
output="artifacts/diagnostics/${stem}_paired_evaluation_pilot10_seed42_${attempt}"
if [[ "$check" == true ]]; then
    printf 'E3-prime %s prior, E3-a reference and engineering pair passed.\n' "$city"
    printf 'Absolute %s\nRelative %s\nEvaluation %s\n' "$absolute" "$relative" "$output"
    exit 0
fi

mkdir -p artifacts/gpu_locks artifacts/logs
exec 9>"artifacts/gpu_locks/${stem}_pair.lock"
flock -n 9
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
terminal_fit() {
    local path=$1 arm=$2
    jq -e --arg city "$city" --arg variant "$variant" --arg arm "$arm" --arg prior "$prior_sha" --argjson rows "$city_rows" '
        .status == "completed" and .kind == "stage3_e3prime_pilot10_training" and .mode == "pilot10"
        and .city == $city and .variant == $variant and .arm == $arm and .seed == 42 and .test_dispatch_allowed == false
        and .prior_certificate_sha256 == $prior and .training_rows == $rows
        and .completed_epochs == 100 and .optimizer_steps == 2600 and .gpu_hours > 0
    ' "$path/run.json" >/dev/null
}
wait_for_idle() {
    local details uuid memory use processes
    while true; do
        if details=$(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits) &&
            processes=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits); then
            IFS=, read -r uuid memory use <<<"${details// /}"
            if [[ "$use" == 0 && "$memory" =~ ^[0-9]+$ && "$processes" != *"$uuid"* ]] && (( memory <= 24 )) &&
                uv run --frozen python -c 'import sys; from htp_reproduction.diagnose_pilot10_sft_replay import idle_unreserved; idle_unreserved(int(sys.argv[1]))' "$gpu"; then
                return
            fi
        fi
        printf '%s waiting for an idle GPU %s\n' "$(date -Iseconds)" "$gpu"
        sleep 45
    done
}

for arm in absolute relative; do
    path=${!arm}
    if [[ ! -e "$path" ]]; then
        log="artifacts/logs/${path##*/}.log"
        test ! -e "$log"
        wait_for_idle
        printf '%s launching %s %s on GPU %s\n' "$(date -Iseconds)" "$city" "$arm" "$gpu"
        (
            set -o noclobber
            CUDA_VISIBLE_DEVICES="$gpu" uv run --frozen python -m htp_reproduction.stage3_e3prime_pilot10_train \
                --mode pilot10 --city "$city" --variant "$variant" --arm "$arm" --gpu "$gpu" --manifest "$manifest" \
                --prior-certificate "$prior" --prior-certificate-sha256 "$prior_sha" --output "$path" >"$log" 2>&1
        )
    fi
    terminal_fit "$path" "$arm"
done
if [[ ! -e "$output" ]]; then
    log="artifacts/logs/${output##*/}.log"
    (
        set -o noclobber
        CUDA_VISIBLE_DEVICES='' nice -n 10 ionice -c 3 uv run --frozen python -m htp_reproduction.stage3_e3prime_pilot10_paired_evaluation \
            --rhythm-probes --absolute "$absolute" --absolute-sha256 "$(digest "$absolute/run.json")" \
            --relative "$relative" --relative-sha256 "$(digest "$relative/run.json")" \
            --output "$output" >"$log" 2>&1
    )
fi
jq -e --arg a "$(digest "$absolute/run.json")" --arg r "$(digest "$relative/run.json")" '
    .status == "completed" and .engineering_only == false and .formal_hypothesis_result == true
    and .certified_training_modes.absolute.run_sha256 == $a and .certified_training_modes.relative.run_sha256 == $r
' "$output/run.json" >/dev/null
sha256sum "$output/run.json" "$output/metrics.json"
