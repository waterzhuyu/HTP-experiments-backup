#!/usr/bin/env bash
# Wait for an eligible primary-host slot and continue the independent gap60 fit through CPU preflight.
set -euo pipefail
check=false
if [[ "${1-}" == --check ]]; then
    check=true
    shift
fi
if [[ $# != 2 || ! $1 =~ ^(chengdu|porto)$ || ! $2 =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    printf 'Usage: %s [--check] CITY ELIGIBLE_GPU_IDS\n' "$0" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
test -z "$(git status --porcelain)"
city=$1
set -f
IFS=, read -r -a candidates <<<"$2"
IFS=, read -r -a holds <<<"${E5_ACTIVE_GPU_HOLDS-}"
for hold in "${holds[@]}"; do
    [[ "$hold" =~ ^[0-9]+:[1-9][0-9]*:[1-9][0-9]*$ ]] || { printf 'Invalid active GPU hold: %s\n' "$hold" >&2; exit 2; }
done

active_hold() {
    local gpu=$1 hold slot pid start stat fields
    for hold in "${holds[@]}"; do
        IFS=: read -r slot pid start <<<"$hold"
        if [[ "$gpu" != "$slot" ]] || ! IFS= read -r stat 2>/dev/null < "/proc/$pid/stat"; then
            continue
        fi
        read -r -a fields <<<"${stat##*) }"
        if [[ "${fields[0]}" != Z && "${fields[19]}" == "$start" ]]; then
            return 0
        fi
    done
    return 1
}
fit=scripts/run_stage3_e5_gap60_native_4090s.sh
prepare=scripts/prepare_stage3_e5_gap60_val_4090s.sh
launcher_hashes=$(sha256sum "$fit" "$prepare")
bash "$fit" --check "$city" "${candidates[0]}" attempt1
if [[ "$check" == true ]]; then
    exec bash "$prepare" --check "$city"
fi
mkdir -p artifacts/gpu_locks
exec 9>"artifacts/gpu_locks/stage3_e5_gap60_${city}_waiter.lock"
flock -n 9
printf '%s waiting for %s gap60 on eligible GPUs %s\n' "$(date -Iseconds)" "$city" "$2"
while true; do
    if [[ -n "$(git status --porcelain)" ]] || [[ "$(sha256sum "$fit" "$prepare")" != "$launcher_hashes" ]]; then
        printf 'Workspace or launcher changed while waiting.\n' >&2
        exit 1
    fi
    if ! jobs=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits); then
        sleep 30
        continue
    fi
    for gpu in "${candidates[@]}"; do
        if active_hold "$gpu"; then continue; fi
        if ! attributes=$(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits); then
            continue
        fi
        IFS=, read -r uuid memory utilization <<<"${attributes// /}"
        if [[ "$utilization" != 0 || ! "$memory" =~ ^[0-9]+$ || "$jobs" == *"$uuid"* ]] || (( memory > 24 )); then
            continue
        fi
        if ! uv run --frozen python -c \
            'import sys; from htp_reproduction.diagnose_pilot10_sft_replay import idle_unreserved; idle_unreserved(int(sys.argv[1]))' \
            "$gpu"; then
            continue
        fi
        printf '%s dispatching %s gap60 on GPU %s\n' "$(date -Iseconds)" "$city" "$gpu"
        status=0
        bash "$fit" "$city" "$gpu" attempt1 || status=$?
        case "$status" in
            0) exec bash "$prepare" "$city" ;;
            3) continue ;;
            *) exit "$status" ;;
        esac
    done
    sleep 30
done
