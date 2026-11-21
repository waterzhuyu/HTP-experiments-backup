#!/usr/bin/env bash
set -euo pipefail
cd /workspace/guozuyu/HTP-full-reproduction-20261113
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p artifacts/logs
for city in chengdu porto; do
    id="stage3_${city}_e_detail_pilot10_features_seed42_20261122_attempt1"
    uv run --frozen python -m htp_reproduction.stage3_e_detail_pilot10_features --city "$city" \
        --tokenizer "artifacts/runs/$city/stage2_${city}_e3c_pilot10_tokenizer_seed42_attempt2" \
        --manifest "artifacts/pilot10/stage234_${city}_pilot10_population_seed42_attempt1" \
        --encoded "artifacts/stage2_encoded/stage2_${city}_e3c_pilot10_full_native_encoding_seed42_attempt1" \
        --output "artifacts/diagnostics/$id" > "artifacts/logs/$id.log" 2>&1
done
