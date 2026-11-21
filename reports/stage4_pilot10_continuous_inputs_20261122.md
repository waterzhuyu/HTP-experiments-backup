# 阶段四连续输入、离散输出对照

连续臂只替换五项理解任务的原四个 RQ 观察前缀槽位。目的地和下一道路从独立匹配的 prefix80 重新编码，另外三项使用完整原生轨迹。沿用 E3-a 原 stride8、E3-b 最多 8 点的非空路块、E3-c 每非空道路一次 latent。持续保存 64 维 FP32 预量化向量，并逐条重放原编码的四层码、观察 SHA、路序和时间支持。失败匹配保留原输入标记。生成任务输入、所有离散输出、样本、任务配比、更新数及注意力 mask 保持一致。

同一 64 维向量分别映射到四个原槽位。每张 64×2048 投影表从 PCG64 seed42 高斯矩阵做薄 QR 后固定符号。以对应视图全部 TRAIN 的向量 RMS L2 校准至 Qwen 初始尺度 0.02×√2048。投影和原轨迹编码冻结，保留同一 Qwen3 基座、LoRA 和新词行可训练参数。正负比较针对固定投影的连续输入。所有真实 VAL 标签只供原计分，TEST 封存。

完整布局共六份，每变体本城 VAL 为五项×2,605（Chengdu）或五项×2,422（Porto），每任务的原 H4 采样 TRAIN 数通过收据校验。两城 E3-c 各按两视图和两划分重放首 24 条，另用真实请求与合成词嵌入表检验各城 30 个任务请求。连续嵌入只改变指定槽，训练右填充、推理左填充。小 Qwen 验证实际前后向、道路排序及缓存下的离散生成，相关 7 项测试通过。

| 城市与变体 | 布局 run.json SHA256 |
| --- | --- |
| Chengdu E3-a | `914c9aeb042bec3282d281bec687926e1eef9249ee766789fb4b9c0ec55b3181` |
| Chengdu E3-b | `7eb2623991cf03371c2403f4ec85679fa06327a0ee239352c70b385131dcbc7d` |
| Chengdu E3-c | `860db2a84115b1884a80fb733a6726cd7e40093ae36635d50c2ca43cddef087b` |
| Porto E3-a | `38ffe108a3e8110320cfe3b7eb3a048ccf0e83303f95d030e45582567b53c288` |
| Porto E3-b | `61f6816244845128e074e092ef1ccca99c4b544171762d95b3275af03bf02111` |
| Porto E3-c | `1503d64ee79c63099e0ae47b809ac33c21fbf8b514284481c5827d80b40a54f6` |

布局 `4b1f1d6`，实际全量固定视图导出 `7f5f48f`，训练 `312511a`，推理 `c2f7cd6`，终态核验 `4d2dd5b`，计分比较 `ad792d8`。阈值按每城目的地及下一道路 Acc@1、另外三项 macro-F1 的均值，至少增加 1 个百分点且单项相对退化不超过 3%。两项生成分别报告。实际 SFT 和 VAL 待 GPU。

```sh
# 4090s。train、val 分别是同一城、同一变体的 H4 权威包。
CUDA_VISIBLE_DEVICES='' uv run --frozen python -m htp_reproduction.stage4_pilot10_continuous_layout --train-packet "$train" --train-packet-sha256 "$train_sha" --val-packet "$val" --val-packet-sha256 "$val_sha" --output "$plan"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 uv run --frozen python -m htp_reproduction.stage4_pilot10_continuous_features --packet "$train" --packet-sha256 "$train_sha" --mode full --output "$features"
```

普通离散臂沿用原 H4 训练。连续臂在 engineering 和 full 命令同时附加 `--continuous-plan "$plan" --continuous-plan-sha256 "$plan_sha" --continuous-features "$features" --continuous-features-sha256 "$features_sha"`。训练终态逐步验证实际替换的槽位数，七任务推理从终态载入同一特征文件。完成 G 与 U 计分后使用以下入口。

```sh
CUDA_VISIBLE_DEVICES='' uv run --frozen python -m htp_reproduction.stage4_pilot10_continuous_compare \
  --discrete "$discrete_g" "$discrete_g_sha" "$discrete_u" "$discrete_u_sha" \
  --continuous "$continuous_g" "$continuous_g_sha" "$continuous_u" "$continuous_u_sha" \
  --output "$paired_report"
```

[Notion 逐项验收](https://app.notion.com/p/41fc24a261be818bb294dfe3678ccc93)
