# 固定 10% 阶段二验证衔接

成都给定路线 E3-a/E3-c 的 3090s 训练提交为 `d4cb6570c19bca3e8d727cb998c6e8d7255e526b`。两组各覆盖 51,653 条 TRAIN 两次，计划 1,616 次优化器更新。训练序列相同；监督 token 数有差异。VAL 共 2,605 个固定 canonical ID，seed42，TEST 封存。生成共同上限为 768 个 token，取两城六份 TRAIN 语料最大含 EOS 长度之后向上取整。该上限不匹配实际生成 token 成本。

## 3090s 生成完整 VAL

进入权威工作区，运行 `uv sync --frozen`。选用已结束训练的变体和空闲、未预留的物理 GPU。命令会重新验证该 GPU、已完成的 SFT 和独立终态证书。每一次重试使用新输出目录。

```sh
cd /workspace/guozuyu/HTP-full-reproduction-20261113
uv sync --frozen
variant=e3a
gpu=2
prefix=stage2_chengdu_${variant}_given_route_pilot10_portable_math_3090s_seed42_sft
snapshot=artifacts/portable_sft/e3_all_tasks_20261121_attempt2/transfer_manifest.json
snapshot_sha=f8a94199924be097c8a3c89e3c8f9e898548b9db61ef5fb47e3a72055850dcdf
inference=artifacts/inference/stage2_chengdu_${variant}_given_route_pilot10_val_seed42_attempt1
CUDA_VISIBLE_DEVICES="$gpu" uv run --frozen python -m htp_reproduction.stage2_pilot10_portable_inference \
  --sft-run "artifacts/runs/chengdu/${prefix}_attempt1" \
  --verification "artifacts/checks/${prefix}_terminal_attempt1.json" \
  --snapshot "$snapshot" --snapshot-sha256 "$snapshot_sha" --gpu "$gpu" --output "$inference"
```

在能解析两台 SSH 别名的操作端运行以下命令，并将验证通过的 JSON 输出保存为本次传输凭证。传输限于预测分片、批次日志、推理清单和 SFT 终态 JSON。适配器、GPS 参考和私有训练数据留在原机。

```sh
python3 scripts/transfer_stage2_portable_val.py \
  --inference-run artifacts/inference/stage2_chengdu_e3a_given_route_pilot10_val_seed42_attempt1
```

## 4090s 冻结解码和评分

把上一步 JSON 输出传给 `receipt` 变量所指的文件。原生解码使用同城、同变体的认证 100 轮 tokenizer 和 TRAIN 归一化统计。从模型预测规范解析道路、点数和时间。评分使用全 VAL 的原始参考，所以失败、截断和偏离都可见。目的地任务直接使用 `--mode score`，省略解码运行和 SHA。

```sh
cd /workspace/guozuyu/HTP-full-reproduction-20261113
uv sync --frozen
receipt=/path/to/verified_transfer_receipt.json
field() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$receipt" "$1"; }
inference=$(field inference)
decode="artifacts/diagnostics/${inference##*/}_decoded"
score="artifacts/diagnostics/${inference##*/}_scored"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
args=(
  --inference-run "$inference" --inference-sha256 "$(field inference_sha256)"
  --sft-verification "$(field verification)" --sft-verification-sha256 "$(field sft_verification_sha256)"
  --snapshot artifacts/portable_sft/e3_all_tasks_20261121_attempt2/transfer_manifest.json
  --snapshot-sha256 "$(field transfer_manifest_sha256)"
)
uv run --frozen python -m htp_reproduction.stage2_pilot10_portable_evaluate "${args[@]}" \
  --mode decode --output "$decode"
uv run --frozen python -m htp_reproduction.stage2_pilot10_portable_evaluate "${args[@]}" \
  --mode score --decode-run "$decode" --decode-sha256 "$(sha256sum "$decode/run.json" | cut -d' ' -f1)" \
  --output "$score"
```

合成/受控测试覆盖预测认证、维护无效样本、真实冻结 decoder、终态收据和 VAL 入口，41 项通过。真实迁移和校验等待 SFT 终态及 VAL 推理产物。原始预测不经过本机磁盘。

Notion [实验方案与运行记录](https://app.notion.com/p/416c24a261be813ca2b2d65a55087051)。
