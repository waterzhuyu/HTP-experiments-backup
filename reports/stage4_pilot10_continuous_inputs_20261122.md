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

布局 `4b1f1d6`，实际全量固定视图导出 `7f5f48f`，训练 `312511a`，推理 `c2f7cd6`，终态核验 `4d2dd5b`，计分比较 `ad792d8`。阈值按每城目的地及下一道路 Acc@1、另外三项 macro-F1 的均值，至少增加 1 个百分点且单项相对退化不超过 3%。两项生成分别报告。Porto 正式配对见下文。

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

## 2026-12-01 Porto E3-a 正式配对

固定 Porto 10% 原生整趟，TRAIN 51,377 趟，VAL 2,422 趟，seed 42。七项任务各生成 2,422 条，共 16,954 条。TRAIN 以相同的冻结 Joint 1:1 课表做两轮、1,606 次更新及 3,905,766 个监督 token。训练与推理均为 RTX 3090。TEST 封存。

| 方法组成 | 默认离散输入 | 连续输入 | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | 同一整趟中的一项任务 | 沿用同一任务和 trip ID | 否 |
| 视图构造与覆盖范围 | 目的地、下一道路取前 `floor(0.8N)` 个原生点并独立匹配，其他理解任务使用完整原生轨迹 | 沿用同一索引和匹配，按同一条路序、观察位置和时间支持绑定替换 | 否 |
| 输入特征与单位 | 经纬度按同城 MBR 归一化，理解前缀以四个 RQ 码表示每个观察 | 同一归一化输入，取 64 维 FP32 预量化向量校准并投影到原四槽 | 仅五项理解任务的输入表示 |
| encoder/downsampling | 冻结的 E3-a encoder，三层 stride 2 | 同一 encoder，从量化前取值 | 否 |
| token 时间/空间支持 | 原 stride 8 观察位置及其原生时间支持，保留原 padding 与 mask | 同一位置、长度、时间支持及前缀槽数 | 否 |
| quantizer/codebook | 四级残差码本 32/64/128/256 | 路序与码本沿用，五项理解任务用量化前向量替换其原 RQ 输入槽 | 取值位置变化 |
| decoder 与输出时间锚点 | 离散生成沿用 E3-a 冻结 GPS 解码器，以原路序、时间锚点、点支持和 MBR 反归一化还原 GPS。五项理解任务按离散结果计分 | 相同，生成任务的输入和输出格式沿用离散合同 | 否 |
| 初始化与冻结模块 | 同一 Qwen3-1.7B BF16 冻结基座，seed 42 的 FP32 LoRA 与新增词行 | 同一配置，另使用四张各 64×2048 的冻结投影表，按 TRAIN 向量 RMS 校准 | 增加固定投影 |
| reconstruction/VQ loss | 本轮冻结 tokenizer，无重建或量化训练损失 | 相同 | 否 |
| 新增 loss 与权重 | 每次更新的回答与 EOS 交叉熵之和除以实际监督 token 数 | 相同，系数 1 | 否 |
| 训练数据与超参数 | 两轮，微批 2，累积 32，有效批 64，保留尾批。AdamW 5e-4、WD 1e-4、β 0.9/0.999、ε 1e-8、梯度裁剪 1、5% 线性 warmup 后线性衰减。LoRA r16、α32、dropout 0.05，作用于 q/k/v/o/gate/up/down；math SDPA、非重入梯度检查点 | 全部相同 | 否 |
| 评估对齐与指标 | 同一冻结 VAL trip ID、任务与支持掩码，批 16。给定路线、起终点各预留 768 token，目的地、下一道路各 1，其余三项各 8。报告两项生成的覆盖率、HTP8 E 与 PR-W，以及五项理解的 Acc@1 或 Macro-F1 | 全部相同 | 否 |

| 指标 | 默认离散 | 连续输入 |
| --- | ---: | ---: |
| 目的地 Acc@1 | 18.41% | 18.08% |
| 下一道路 Acc@1 | 72.63% | 72.84% |
| 出行类型 Macro-F1 | 0.6359 | 0.6886 |
| 拥堵 Macro-F1 | 0.4914 | 0.5383 |
| 异常停车 Macro-F1 | 0.4833 | 0.4833 |
| 给定路线有效覆盖 | 100% | 100% |
| 给定路线 HTP8 E | 0.072190 | 0.066942 |
| 给定路线 PR-W（m） | 4.102629 | 4.085271 |
| 起终点有效覆盖 | 71.26% | 73.70% |
| 起终点 HTP8 E | 0.087117 | 0.101991 |
| 起终点 PR-W（m） | 44.463030 | 64.239408 |

五项理解指标等权平均增加 1.9685 个百分点，超过预设的 1 个百分点。最差单项是目的地 Acc@1，相对下降 1.7937%，低于 3% 上限。Porto 通过理解侧单城门槛。给定路线 HTP8 E 下降 7.27%，起终点 HTP8 E 上升 17.07%。生成两项沿原方案单列报告。固定 seed 42 的成都同城门槛待默认离散臂评分。

两臂的训练和推理 Git 均为 `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`，独立配对 Git 为 `85a0737c0c22d586d4474db9c61b0ed9d23996de`。训练 GPU 小时为离散 5.905、连续 5.730，推理为离散 2.599、连续 2.592。
正式产物 `artifacts/diagnostics/stage4_porto_e3a_pilot10_continuous_comparison_seed42_20261201_discrete_ready_attempt1.json`，SHA-256 `eb04259b014ca62dcf0a7cc9665f45bf8621dc5c9b11b5b3ffed4bf473c3e633`。训练、终验、推理和独立评分的命令、配置及输出散列可由该 JSON 的证据链逐项追溯。两臂推理清单 SHA-256 分别为 `7210494013af75929b485ed5d0d63a06d683d10ea0cf07c8bf7ff44091803e30`、`8fe452cd1a7a034061065af78c76c4c6dd32e7a7bb3f0391f0800559b18e61cb`。

```sh
uv run --frozen python -m htp_reproduction.stage4_pilot10_continuous_compare \
  --discrete artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_1_1_20261122_3090s_workflow_attempt44_val_g_score/run.json fc50a84ea94328f01f37f1a63086d02f4203968f2205ce100f6a7e03946810ab artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_1_1_20261122_3090s_workflow_attempt44_val_u_score.json dc8d79f72c9e8657d7cdde797b691fb00639e3e325f8e044fbfaa9f854c98eb8 \
  --continuous artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_1_1_continuous_20261122_3090s_workflow_attempt1_val_g_score/run.json 5b11621fe25c1589cd291c4549e67bdbd105219a143abe31c347f18edf58581a artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_1_1_continuous_20261122_3090s_workflow_attempt1_val_u_score.json fc7ebc88c6c627f4493d40c3fb79505fd39769814fbac118ebb94e4da586ed85 \
  --output artifacts/diagnostics/stage4_porto_e3a_pilot10_continuous_comparison_seed42_20261201_discrete_ready_attempt1.json
```

## 2026-12-02｜连续输入与离散输出两城配对完成

同城使用固定 seed 42 的原生整趟、Joint 1:1、相同冻结七任务请求与离散输出。连续嵌入替换理解任务的指定输入位，生成仍沿用冻结离散提示。成都每臂 18,235 个请求，Porto 每臂 16,954。成都两臂训练使用同型号 GPU，连续与离散验证分别使用 RTX 4090 和 RTX 3090，推理成本按各臂设备记录。Porto 两臂训练和验证分别保持同型号。TEST 封存。

| 指标 | 成都离散 → 连续 | Porto 离散 → 连续 |
| --- | ---: | ---: |
| 五项理解主指标平均变化 | −0.6653 个百分点 | +1.9685 个百分点 |
| 最差单项理解相对变化 | −6.1583%（出行类型） | −1.7937%（目的地） |
| 给定路线 HTP8 E | 0.076030 → 0.080704（+6.15%） | 0.072190 → 0.066942（−7.27%） |
| 起终点 HTP8 E | 0.191191 → 0.196169（+2.60%） | 0.087117 → 0.101991（+17.07%） |

预设门槛为每座城市五项等权平均增益至少 1 个百分点，且任一项相对退化最多 3%。Porto 达标，成都两项条件均未达到。固定小样本结果未支持连续输入在双城稳定优于离散输入。

- 成都 配对清单 `artifacts/diagnostics/stage4_chengdu_e3a_pilot10_continuous_comparison_seed42_20261122_workflow_attempt1.json`，SHA-256 `e55db2b6752da6357248dddd43fa8f64dd5c5927693985be9cc8a3f8a24d694a`。
- Porto 配对清单 `artifacts/diagnostics/stage4_porto_e3a_pilot10_continuous_comparison_seed42_20261122_workflow_attempt1.json`，SHA-256 `adba1cbd7a920289f7535a937a3edf5212df3db0837909f19f1bae968222a454`。

评分提交 `85a0737c0c22d586d4474db9c61b0ed9d23996de`。独立复核 506 个文件、12 份去重预测清单、211,134 条预测。收据 `artifacts/reports/stage4_pilot10_joint_continuous_completion_audit_seed42_20261202_attempt1.json` 记录四份正式产物、命令及 SHA-256。
