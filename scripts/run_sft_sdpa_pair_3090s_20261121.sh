#!/usr/bin/env bash
# One matched default/math pair on a single idle physical GPU.
set -euo pipefail
cd /workspace/guozuyu/HTP-full-reproduction-20261113
gpu="${1:?pass the idle physical GPU index}"
export CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
input=artifacts/diagnostics/stage2_chengdu_e3c_activation_inputs_3090s_seed42_attempt1/inputs.json
digest=8d389dbf4bb74f282c79f5a3ac3ca15baeedc81c83d97532c0f130a815469c27
prefix=stage2_chengdu_e3c_sft_sdpa
for backend in default math; do
    test ! -e "artifacts/diagnostics/${prefix}_${backend}_3090s_seed42_attempt1"
done
for backend in default math; do
    id="${prefix}_${backend}_3090s_seed42_attempt1"
    uv run --frozen python -m htp_reproduction.portable_pilot10_sft_activation replay \
        --inputs "$input" --inputs-sha256 "$digest" --sdpa-backend "$backend" \
        --gpu "$gpu" --output "artifacts/diagnostics/$id" > "artifacts/logs/$id.log" 2>&1
done
