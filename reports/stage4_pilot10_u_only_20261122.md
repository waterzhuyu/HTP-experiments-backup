# 阶段四 U-only 训练对照

两城均用固定 10% 原生整趟子集，seed 42。U-only 的职责是为同城 Joint 提供固定训练步数下的理解侧对照。验收要求是同城步数匹配、允许任务覆盖完整及两个生成任务训练曝光为零。TEST 封存。

| 方法组成 | G-only 对照 | U-only | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | 一条原生整趟中的一项生成任务 | 同一整趟子集上的单项理解任务 | 任务不同 |
| 视图与时间支持 | 给定路线和起终点生成使用原公开条件 | 目的地、下一道路重新截取原生前 `floor(0.8N)` 个点并独立匹配；出行类型、拥堵、异常停车使用完整原生轨迹 | 任务决定观察信息，所有臂沿用各自任务的冻结索引 |
| 输入特征与单位 | 经纬度按同城 MBR 归一化，用冻结 E3-a 路序和原生点序观察 | 同一 E3-a 特征与归一化，按各任务冻结的裁切与匹配形成输入 | tokenizer 与单位相同 |
| encoder/downsampling | E3-a 三层 stride 2，64 维 latent | 同一 encoder | 否 |
| token 支持 | stride 8 形成每八点的观察位置，沿用原生时间支持与边界处理 | 同一规则 | 否 |
| quantizer/codebook | 冻结四级残差码本 32/64/128/256 | 相同 | 否 |
| decoder 与输出时间 | G 评分按冻结 E3-a GPS 解码器与原路段、点支持、时间锚点重建，坐标反归一化 | 同一 G 评分；U 评分读取离散输出，未执行 GPS 解码 | 否 |
| 初始化与冻结 | BF16 Qwen3-1.7B 冻结基座；FP32 LoRA 和新增词行可训练，seed 42 | 相同 | 否 |
| reconstruction/VQ loss | tokenizer 冻结，本轮不拟合重建或量化 | 相同 | 否 |
| SFT loss | 每次更新的回答与 EOS 交叉熵之和除以实际监督 token，系数 1 | 相同 | 否 |
| 训练数据与超参数 | 同城冻结子集，两轮、有效批 64、微批 2、累积 32，保留每轮尾批。AdamW 5e-4、WD 1e-4、β 0.9/0.999、ε 1e-8、梯度裁剪 1、5% 线性 warmup 后线性衰减。LoRA r16、α32、dropout 0.05，覆盖 q/k/v/o/gate/up/down；math SDPA 与非重入梯度检查点 | 同城更新预算及超参数一致，仅将训练样本配额分配至五个理解任务 | 训练任务组合变化 |
| 评估对齐与指标 | 七任务用同一 VAL ID、原预留和支持掩码；批 16，生成预留 768/768，路段预测 1/1，分类 8/8/8 | 相同。目的地分母为全 VAL；下一道路 Acc@1/5 用有目标道路的请求；Macro-F1 使用有标签支持并保留无效回答；生成覆盖以全部请求计 | 否 |

| 城市 | TRAIN / VAL | SFT 步数 | 七任务请求 | 目的地 Acc@1 / Acc@5 | 目的地平均距离误差（m） | 下一道路 Acc@1 / Acc@5（分母） | 出行 / 拥堵 / 异常停车 Macro-F1 | 给定路线、起终点可解码 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 成都 | 51,653 / 2,605 | 1,616 | 18,235 | 12.40% / 27.52% | 1078.84 | 31.17% / 58.63%（2,480） | 0.6833 / 0.4900 / 0.4830 | 0/2,605、0/2,605 |
| Porto | 51,377 / 2,422 | 1,606 | 16,954 | 22.25% / 45.62% | 460.32 | 60.24% / 81.98%（2,364） | 0.7220 / 0.4914 / 0.4833 | 0/2,422、0/2,422 |

两城均满足预定对照验收，可供后续同城 Joint 比较。两项未训练的生成任务在固定解码口径下均无有效 GPS 样本。不同城市的理解分母和路网不同，本页只记录各城控制臂数值。

## 复现实验清单

### 成都

训练任务曝光数按目的地、下一道路、出行、拥堵、异常停车顺序为 20,661、20,662、20,662、20,662、20,661。监督 token 206,616。

| 步骤 | Git | 清单路径 | SHA-256 |
| --- | --- | --- | --- |
| SFT | `1c7aaebe7dc85fa5d310dc6c3144abf27ebbf7da` | `artifacts/runs/chengdu/stage4_chengdu_e3a_pilot10_u_only_20261122_3090s_attempt1_sft/run.json` | `3bb85b74990bf56e36e701f7da2874a66b43a59fbb46550e1891126ac1455491` |
| CPU 终验 | `25df6f3a750dcd233481a25419c2601a91b91fbd` | `artifacts/checks/stage4_chengdu_e3a_pilot10_u_only_20261122_3090s_attempt1_sft_terminal.json` | `23a005076952a48efeb5268bfc316c8351ea89f22fbcfb895d2632070839e524` |
| VAL 推理 | `7894bc0616d9445e1ff5f8547398b863cd727654` | `artifacts/inference/stage4_chengdu_e3a_pilot10_u_only_20261122_3090s_attempt1_retry1_val/run.json` | `770937711928fad26814057e0cbfe500cb643dce35d5bfc07af8728c7498a54a` |
| 独立 G 评分 | `79331b41f2c33fb8b534790de14b438017227882` | `artifacts/diagnostics/stage4_chengdu_e3a_pilot10_u_only_20261122_3090s_attempt1_val_g_score/run.json` | `a73f186f1efec24aa8f5860ccb635f3496bc2037d1aaf5773c03c032ae96f333` |
| 独立 U 评分 | `79331b41f2c33fb8b534790de14b438017227882` | `artifacts/diagnostics/stage4_chengdu_e3a_pilot10_u_only_20261122_3090s_attempt1_val_u_score.json` | `e9e8df37886c9c9c93e29fbd16a9d73c6bd951d11f5bded1a6d372e0dc24e462` |

以下命令从已验收的运行清单读回。

```sh
# SFT
uv run --frozen python -m htp_reproduction.stage4_pilot10_joint_sft_run --packet artifacts/stage4_train_packets/stage4_chengdu_e3a_pilot10_train_packet_seed42_20261122_attempt1 --packet-sha256 d560b552a228454c1f55e7340bedfcfcae0e6f2ebc94b2d0e33e2b2a47b813a5 --preflight artifacts/checks/stage4_chengdu_e3a_pilot10_sft_stream_preflight_seed42_20261122_attempt1 --preflight-sha256 6027c7fc993d80ed96eb205533175d18f65216c1b4e7f03870791cf816272c92 --arm u_only --gpu 1 --mode full --engineering-run artifacts/checks/stage4_chengdu_e3a_pilot10_u_only_20261122_3090s_attempt1_engineering --output artifacts/runs/chengdu/stage4_chengdu_e3a_pilot10_u_only_20261122_3090s_attempt1_sft
# CPU 终验
uv run --frozen python -m htp_reproduction.verify_stage4_pilot10_joint_sft --packet artifacts/stage4_train_packets/stage4_chengdu_e3a_pilot10_train_packet_seed42_20261122_attempt1 --packet-sha256 d560b552a228454c1f55e7340bedfcfcae0e6f2ebc94b2d0e33e2b2a47b813a5 --preflight artifacts/checks/stage4_chengdu_e3a_pilot10_sft_stream_preflight_seed42_20261122_attempt1 --preflight-sha256 6027c7fc993d80ed96eb205533175d18f65216c1b4e7f03870791cf816272c92 --sft-run artifacts/runs/chengdu/stage4_chengdu_e3a_pilot10_u_only_20261122_3090s_attempt1_sft --sft-run-sha256 3bb85b74990bf56e36e701f7da2874a66b43a59fbb46550e1891126ac1455491 --output artifacts/checks/stage4_chengdu_e3a_pilot10_u_only_20261122_3090s_attempt1_sft_terminal.json
# VAL 推理
uv run --frozen python -m htp_reproduction.stage4_pilot10_val_inference --gpu 3 --train-packet artifacts/stage4_train_packets/stage4_chengdu_e3a_pilot10_train_packet_seed42_20261122_attempt1 --val-packet /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage4_val_packets/stage4_chengdu_e3a_pilot10_val_prompts_seed42_20261122_attempt2 --val-packet-sha256 7299540a264cd2adaf19c21cdbd0f7e53321f3c5d81a9fadaa895c8d04e2ed56 --val-preflight artifacts/checks/stage4_pilot10_h4_val_preflight_seed42_20261122_attempt1.json --val-preflight-sha256 ff0560ccf3cc709c3630eb4a0073de6e885198d5acc0860c9e399923200600b4 --terminal artifacts/checks/stage4_chengdu_e3a_pilot10_u_only_20261122_3090s_attempt1_sft_terminal.json --terminal-sha256 23a005076952a48efeb5268bfc316c8351ea89f22fbcfb895d2632070839e524 --output artifacts/inference/stage4_chengdu_e3a_pilot10_u_only_20261122_3090s_attempt1_retry1_val
# 独立 G 评分
uv run --frozen python -m htp_reproduction.stage4_pilot10_g_score_run --inference /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/inference/stage4_chengdu_e3a_pilot10_u_only_20261122_3090s_attempt1_retry1_val --inference-sha256 770937711928fad26814057e0cbfe500cb643dce35d5bfc07af8728c7498a54a --output artifacts/diagnostics/stage4_chengdu_e3a_pilot10_u_only_20261122_3090s_attempt1_val_g_score
# 独立 U 评分
uv run --frozen python -m htp_reproduction.stage4_pilot10_u_score_run --inference /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/inference/stage4_chengdu_e3a_pilot10_u_only_20261122_3090s_attempt1_retry1_val --inference-sha256 770937711928fad26814057e0cbfe500cb643dce35d5bfc07af8728c7498a54a --output artifacts/diagnostics/stage4_chengdu_e3a_pilot10_u_only_20261122_3090s_attempt1_val_u_score.json
```

### Porto

训练任务曝光数按目的地、下一道路、出行、拥堵、异常停车顺序为 20,551、20,552、20,552、20,551、20,550。监督 token 205,512。

| 步骤 | Git | 清单路径 | SHA-256 |
| --- | --- | --- | --- |
| SFT | `85a0737c0c22d586d4474db9c61b0ed9d23996de` | `artifacts/runs/porto/stage4_porto_e3a_pilot10_u_only_20261122_4090s_workflow_attempt2_sft/run.json` | `fafe88624a2c7d88f875ca0261bd61e677ba005d0696e37c16a4157922eda208` |
| CPU 终验 | `85a0737c0c22d586d4474db9c61b0ed9d23996de` | `artifacts/checks/stage4_porto_e3a_pilot10_u_only_20261122_4090s_workflow_attempt2_sft_terminal.json` | `efd19df03054d3fa2d23e28cf42f26c1109d05d1549cdf4c01a35dc4db89ad76` |
| VAL 推理 | `5071089c33ce8a966d4d650587ccc1c8f0bba6e2` | `artifacts/inference/stage4_porto_e3a_pilot10_u_only_20261122_3090s_workflow_attempt1_val/run.json` | `5bf0a2957784577b05048814ebaaa4e44a8457a7be175496c58ed9abb2a01410` |
| 独立 G 评分 | `85a0737c0c22d586d4474db9c61b0ed9d23996de` | `artifacts/diagnostics/stage4_porto_e3a_pilot10_u_only_20261122_3090s_workflow_attempt1_val_g_score/run.json` | `c020b35e5af00b682c2783872a2a3d8cd02d202aac92d15f0cef5a773cc60a85` |
| 独立 U 评分 | `85a0737c0c22d586d4474db9c61b0ed9d23996de` | `artifacts/diagnostics/stage4_porto_e3a_pilot10_u_only_20261122_3090s_workflow_attempt1_val_u_score.json` | `4485b862a9218ca4ccf78bf0a9c900dfbf6bae58f9cb66f008879477a95f5cff` |

以下命令从已验收的运行清单读回。

```sh
# SFT
uv run --frozen python -m htp_reproduction.stage4_pilot10_joint_sft_run --packet artifacts/stage4_train_packets/stage4_porto_e3a_pilot10_train_packet_seed42_20261122_attempt1 --packet-sha256 a8ea273c7626ce0eb0e0a7b76352962ea95099801e53d26bf2c5a8588bf3c6eb --preflight artifacts/checks/stage4_porto_e3a_pilot10_sft_stream_preflight_seed42_20261122_attempt1 --preflight-sha256 a535ddd3b3c3def1533ef3f4e594f4260170593cc4292a8a8bd239a556932534 --arm u_only --gpu 3 --mode full --engineering-run artifacts/checks/stage4_porto_e3a_pilot10_u_only_20261122_4090s_workflow_attempt2_engineering --output artifacts/runs/porto/stage4_porto_e3a_pilot10_u_only_20261122_4090s_workflow_attempt2_sft
# CPU 终验
uv run --frozen python -m htp_reproduction.verify_stage4_pilot10_joint_sft --packet artifacts/stage4_train_packets/stage4_porto_e3a_pilot10_train_packet_seed42_20261122_attempt1 --packet-sha256 a8ea273c7626ce0eb0e0a7b76352962ea95099801e53d26bf2c5a8588bf3c6eb --preflight artifacts/checks/stage4_porto_e3a_pilot10_sft_stream_preflight_seed42_20261122_attempt1 --preflight-sha256 a535ddd3b3c3def1533ef3f4e594f4260170593cc4292a8a8bd239a556932534 --sft-run artifacts/runs/porto/stage4_porto_e3a_pilot10_u_only_20261122_4090s_workflow_attempt2_sft --sft-run-sha256 fafe88624a2c7d88f875ca0261bd61e677ba005d0696e37c16a4157922eda208 --output artifacts/checks/stage4_porto_e3a_pilot10_u_only_20261122_4090s_workflow_attempt2_sft_terminal.json
# VAL 推理
uv run --frozen python -m htp_reproduction.stage4_pilot10_val_inference --gpu 2 --train-packet artifacts/stage4_train_packets/stage4_porto_e3a_pilot10_train_packet_seed42_20261122_attempt1 --val-packet /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage4_val_packets/stage4_porto_e3a_pilot10_val_prompts_seed42_20261122_attempt2 --val-packet-sha256 f5ba108ded6077143c4a2c942102885bbef305c012806e712810b3b7a24445f7 --val-preflight artifacts/checks/stage4_pilot10_h4_val_preflight_seed42_20261122_attempt1.json --val-preflight-sha256 ff0560ccf3cc709c3630eb4a0073de6e885198d5acc0860c9e399923200600b4 --terminal artifacts/checks/stage4_porto_e3a_pilot10_u_only_20261122_4090s_workflow_attempt2_sft_terminal.json --terminal-sha256 efd19df03054d3fa2d23e28cf42f26c1109d05d1549cdf4c01a35dc4db89ad76 --output artifacts/inference/stage4_porto_e3a_pilot10_u_only_20261122_3090s_workflow_attempt1_val
# 独立 G 评分
uv run --frozen python -m htp_reproduction.stage4_pilot10_g_score_run --inference /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/inference/stage4_porto_e3a_pilot10_u_only_20261122_3090s_workflow_attempt1_val --inference-sha256 5bf0a2957784577b05048814ebaaa4e44a8457a7be175496c58ed9abb2a01410 --output artifacts/diagnostics/stage4_porto_e3a_pilot10_u_only_20261122_3090s_workflow_attempt1_val_g_score
# 独立 U 评分
uv run --frozen python -m htp_reproduction.stage4_pilot10_u_score_run --inference /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/inference/stage4_porto_e3a_pilot10_u_only_20261122_3090s_workflow_attempt1_val --inference-sha256 5bf0a2957784577b05048814ebaaa4e44a8457a7be175496c58ed9abb2a01410 --output artifacts/diagnostics/stage4_porto_e3a_pilot10_u_only_20261122_3090s_workflow_attempt1_val_u_score.json
```
