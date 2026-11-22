#!/usr/bin/env bash
# Certify one Porto E2 adapter and run its frozen city or D5 validation requests.
set -euo pipefail
cd /workspace/guozuyu/HTP-full-reproduction-20261113

sft="${1:?completed or live E2 SFT artifact directory}"
engineering="${2:?matched E2 engineering artifact directory}"
producer="${3:?live producer PID or 0 for already completed SFT}"
gpu="${4:?physical GPU slot}"
attempt="${5:?new inference attempt number}"
[[ "$gpu" =~ ^[0-9]+$ && "$producer" =~ ^[0-9]+$ && "$attempt" =~ ^[1-9][0-9]*$ ]]

if [[ "$producer" != 0 ]]; then
    identity=$(python3 - "$producer" "$sft" <<'PY'
from pathlib import Path
import sys
p = Path('/proc') / sys.argv[1]
argv = (p / 'cmdline').read_bytes().split(b'\0')
argv = [a.decode() for a in argv if a]
assert 'htp_reproduction.stage3_e2_pilot10_route_sft' in argv
assert Path(argv[argv.index('--output') + 1]).resolve() == Path(sys.argv[2]).resolve()
stat = (p / 'stat').read_text().rsplit(')', 1)[1].split()
assert stat[0] != 'Z'
print(stat[19])
PY
)
    printf 'waiting for E2 producer PID %s startticks %s\n' "$producer" "$identity"
    while [[ -r "/proc/$producer/stat" ]]; do
        current=$(awk '{
            sub(/^[^)]*\)/, ""); if ($1 != "Z") print $20
        }' "/proc/$producer/stat" 2>/dev/null || true)
        [[ "$current" == "$identity" ]] || break
        sleep 30
    done
fi
test "$(jq -r '.status' "$sft/run.json")" = completed
source=$(jq -r '.domain' "$sft/run.json")
rep=$(jq -r '.representation' "$sft/run.json")
case "$source" in
    porto) targets=(porto) ;;
    porto_west) targets=(porto_west porto_east) ;;
    porto_east) targets=(porto_east porto_west) ;;
    *) printf '%s\n' 'This launcher requires a Porto E2 source' >&2; exit 2 ;;
esac
[[ "$rep" == raw || "$rep" == factors ]]
corpus=$(jq -er '.corpus' "$sft/run.json")
csha=$(jq -er '.corpus_sha256' "$sft/run.json")
sftsha=$(sha256sum "$sft/run.json" | cut -d' ' -f1)
conditions=artifacts/diagnostics/stage4_porto_pilot10_od_conditions_seed42_20261122_attempt1
psha=8590c1aa8a3d76ddc0f58b35e9cde9de2566a360b9f14aa15329d662963c11e5
terminal=artifacts/checks/"${sft##*/}_validation_terminal_attempt$attempt.json"
mkdir -p artifacts/logs
[[ ! -e "$terminal" ]]
printf 'verifying frozen TRAIN stream/checkpoints %s\n' "$sftsha"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    uv run --frozen python -m htp_reproduction.verify_stage3_e2_pilot10_route_sft \
    --sft-run "$sft" --sft-sha256 "$sftsha" --engineering-run "$engineering" --output "$terminal" \
    > "artifacts/logs/${terminal##*/}.log" 2>&1
test "$(jq -r '.status' "$terminal")" = passed
tsha=$(sha256sum "$terminal" | cut -d' ' -f1)

for target in "${targets[@]}"; do
    stem="stage3_e2_${source}_to_${target}_${rep}_qwen_graph_val_seed42_20261122_attempt$attempt"
    predictions="artifacts/inference/$stem"
    score="artifacts/diagnostics/${stem}_scored"
    test ! -e "$predictions"
    test ! -e "$score"
    uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
    while true; do
        jobs=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader)
        if [[ "$jobs" != *"$uuid"* ]]; then
            break
        fi
        printf 'waiting for GPU %s before %s at %s\n' "$gpu" "$target" "$(date -Iseconds)"
        sleep 60
    done
    common=(--domain "$target" --representation "$rep" --decode graph --corpus "$corpus" --corpus-sha256 "$csha"
            --conditions "$conditions" --conditions-sha256 "$psha")
    printf 'inference %s on GPU %s\n' "$target" "$gpu"
    evaluator=(-m htp_reproduction.stage3_e2_pilot10_route_eval)
    if [[ "$source" == porto ]]; then
        evaluator=(scripts/run_seeded_e2_validation.py htp_reproduction.stage3_e2_pilot10_route_eval)
    fi
    CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false \
        uv run --frozen python "${evaluator[@]}" "${common[@]}" \
        --operation infer --sft-run "$sft" --sft-sha256 "$sftsha" --terminal "$terminal" --terminal-sha256 "$tsha" \
        --gpu "$gpu" --output "$predictions" > "artifacts/logs/$stem.log" 2>&1
    predsha=$(sha256sum "$predictions/run.json" | cut -d' ' -f1)
    printf 'scoring %s\n' "$target"
    CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
        uv run --frozen python -m htp_reproduction.stage3_e2_pilot10_route_eval "${common[@]}" \
        --operation score --predictions "$predictions" --predictions-sha256 "$predsha" --output "$score" \
        > "artifacts/logs/${stem}_scored.log" 2>&1
    test "$(jq -r '.status' "$score/run.json")" = completed
    sha256sum "$score/run.json"
done
