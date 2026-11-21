#!/usr/bin/env bash
set -euo pipefail
cd /workspace/guozuyu/HTP-full-reproduction-20261113
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1
for city in chengdu porto; do
  for layout in road_only rule_gap0s rule_gap15s rule_gap30s; do
    uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_reconstruction \
      --city "$city" --layout "$layout" \
      --tokenizer "artifacts/runs/$city/stage3_${city}_e5_${layout}_pilot10_tokenizer_seed42_attempt1" \
      --manifest "artifacts/pilot10/stage234_${city}_pilot10_population_seed42_attempt1" \
      --cost-run "artifacts/stage3_e5/stage3_${city}_e5_pilot10_train_cost_seed42_attempt1" \
      --cost-terminal "artifacts/checks/stage3_${city}_e5_pilot10_train_cost_terminal_seed42_attempt1" \
      --model-terminal "artifacts/checks/stage3_${city}_e5_${layout}_pilot10_tokenizer_terminal_seed42_attempt1" \
      --encoded "artifacts/stage3_e5_encoded/stage3_${city}_e5_${layout}_pilot10_full_native_encoding_seed42_attempt1" \
      --output "artifacts/diagnostics/e5_${city}_${layout}_pilot10_reconstruction_seed42_20261121_attempt1"
  done
done
