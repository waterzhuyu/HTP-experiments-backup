# 阶段四七任务训练包和实际批次重放

2026-11-22，4090s CPU，固定 10% 整 trip pilot，seed42。核对已有五臂排程是否能经过同一读取器和训练 collator 读取正确的训练行。保留 G-only、U-only 及 Joint 三个配比作为同城、同更新步数的共同对照。两城 E3-a 用于验证输入路径，最终 H4 tokenizer 由阶段二小样本结果选择。

源任务的完整输入、E3-a 特征及解码定义见 [七任务排程](stage4_pilot10_joint_schedule_20261122.md)、[理解任务语料](stage4_pilot10_understanding_corpora_20261122.md) 和 [起终点语料](stage4_pilot10_od_corpora_20261122.md)。TRAIN 分区与冻结 VAL 的 canonical ID 沿用各城人口清单，源任务通过各自终态验证，清单及源分片 SHA 在 run.json 中。TEST 封存。

| 方法组成 | 对照 | 本次设置 | 变化 |
| --- | --- | --- | --- |
| 样本物理单元 | 已验收的 E3-a 七任务语料与计划 | 整 trip 按任务构成一个监督样本。以 (task_index, canonical trip ID) 作为身份，七项任务允许使用同一 trip 的各自答案。 | 数据和方法沿用 |
| 视图构造与覆盖 | 已验收的 E3-a 七任务语料与计划 | 继承各任务已验收的整 trip、原 route/OD 提示及理解任务规定的前缀。按任务读取已生成序列，不取额外视图、不重采样、不改变原索引或时间范围。次道路沿用已核验的 prefix 规则及可用标签。 | 数据和方法沿用 |
| 输入特征与单位 | 已验收的 E3-a 七任务语料与计划 | 输入为不带物理单位的 Qwen 整数 ID。包中记录逐任务排序 trip ID、int32 扁平 ID、int64 offsets 与 assistant prefix 长度。批张量为 [B,Lmax]，右侧 padding，padding 与 prompt 的标签为 -100，assistant 部分含 EOS。 | 新增加载和校验 |
| encoder/downsampling | 已验收的 E3-a 七任务语料与计划 | 沿用 E3-a 文本任务语料和既有固定点分组编码，不重计算 encoder，也不修改 stride/downsampling。 | 数据和方法沿用 |
| token 时间/空间支持 | 已验收的 E3-a 七任务语料与计划 | 沿用语料现有 road 符号与 E3-a GP token/完整 RQ tuple。token 序列及轨迹支持继承语料产生时的设定。 | 数据和方法沿用 |
| quantizer/codebook | 已验收的 E3-a 七任务语料与计划 | 沿用生成已验收语料的 E3-a RQ-VAE 与共享 Qwen token ID。未训练量化器或改码本。 | 数据和方法沿用 |
| decoder 与输出时间锚点 | 已验收的 E3-a 七任务语料与计划 | 保留原语料 assistant 答案和 EOS。CPU 校验未执行 GPS 解码，输出点、时间锚点和 GPS 误差不适用。 | 数据和方法沿用 |
| 初始化与冻结模块 | 已验收的 E3-a 七任务语料与计划 | 包生成和 CPU 重放均未加载模型或执行参数更新。模型初始化与冻结不适用。三项单元测试另含微型 CPU Qwen LoRA checkpoint 恢复。 | 数据和方法沿用 |
| reconstruction/VQ loss | 已验收的 E3-a 七任务语料与计划 | 未计算重建、VQ 或 SFT 损失。 | 数据和方法沿用 |
| 新增 loss 与权重 | 已验收的 E3-a 七任务语料与计划 | 无。本次只校验 assistant mask 与预算。 | 数据和方法沿用 |
| 训练数据与超参数 | 已验收的 E3-a 七任务语料与计划 | 固定两城 seed42 的 10% 整 trip TRAIN。只取五套排程使用的七项任务行。2 个 epoch，有效 batch 64，保留尾批。优化器、学习率与精度不适用于 CPU 重放。 | 数据和方法沿用 |
| 评估对齐与指标 | 已验收的 E3-a 七任务语料与计划 | 逐 batch 按 task 和 trip ID 回放原 token、assistant 边界及次数，逐组核对真实 sample/target/context 合计；每轮首尾调用实际训练 collator。VAL 未用于训练输入，TEST 封存，H4 任务表现未检验。 | 新增加载和校验 |

排程比较固定每城样本数和更新步数。先校验源与包文件哈希，再重放全部批次，以顺序 SHA-256 绑定每条 task/trip、原始 token 和答案边界，逐组实数核对 task 曝光、上下文及监督 token；另外物化每组两轮各自首尾共四个实际 collator 批次。任一标识、终止符、长度、掩码或预算不一致均失败。完整出入清单包含在各次 run.json。所有下表数据为实际 CPU 重放。

## Chengdu

冻结 TRAIN 51653、VAL 2605，每轮尾批 6。训练包词表 191693，最大上下文 40960。包的唯一任务–轨迹对 206614，按 `given_route`、`origin_destination`、`destination`、`next_road`、`travel_type`、`congestion`、`abnormal_stop` 顺序分别为 51653、51653、20661、20662、20662、20662、20661。

| 组 | 样本数 | 批次 | 监督 token | 上下文 token |
| --- | ---: | ---: | ---: | ---: |
| G-only | 103308 | 1616 | 8186456 | 23898689 |
| U-only | 103308 | 1616 | 206616 | 15535180 |
| Joint 1:1 | 103308 | 1616 | 4210911 | 19733857 |
| Joint 2:1 | 103308 | 1616 | 5537930 | 21130841 |
| Joint 1:2 | 103308 | 1616 | 2876885 | 18345357 |

- 排程 `artifacts/diagnostics/stage4_chengdu_e3a_pilot10_joint_schedule_seed42_20261122_attempt1/run.json`，SHA-256 `4c5b580217bb4f90b7c92211f080c9fd06b00dc173096cb052aa5206cb6f4b34`。
- 打包 `artifacts/stage4_train_packets/stage4_chengdu_e3a_pilot10_train_packet_seed42_20261122_attempt1/run.json`，运行 Git `9924a3e9d4b04faa5b0f6ba38beeb88ec8361c53`，SHA-256 `d560b552a228454c1f55e7340bedfcfcae0e6f2ebc94b2d0e33e2b2a47b813a5`。
- 批次重放 `artifacts/checks/stage4_chengdu_e3a_pilot10_sft_stream_preflight_seed42_20261122_attempt1/run.json`，运行 Git `3e08faaf909073aad583cf8cda545aca8b649e0e`，SHA-256 `6027c7fc993d80ed96eb205533175d18f65216c1b4e7f03870791cf816272c92`。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 ionice -c 2 -n 7 uv run --frozen python -m htp_reproduction.stage4_pilot10_train_packet --plan artifacts/diagnostics/stage4_chengdu_e3a_pilot10_joint_schedule_seed42_20261122_attempt1 --plan-sha256 4c5b580217bb4f90b7c92211f080c9fd06b00dc173096cb052aa5206cb6f4b34 --output artifacts/stage4_train_packets/stage4_chengdu_e3a_pilot10_train_packet_seed42_20261122_attempt1
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage4_pilot10_sft_stream_preflight --packet artifacts/stage4_train_packets/stage4_chengdu_e3a_pilot10_train_packet_seed42_20261122_attempt1 --packet-sha256 d560b552a228454c1f55e7340bedfcfcae0e6f2ebc94b2d0e33e2b2a47b813a5 --output artifacts/checks/stage4_chengdu_e3a_pilot10_sft_stream_preflight_seed42_20261122_attempt1
```

## Porto

冻结 TRAIN 51377、VAL 2422，每轮尾批 50。训练包词表 162727，最大上下文 40960。包的唯一任务–轨迹对 205510，按 `given_route`、`origin_destination`、`destination`、`next_road`、`travel_type`、`congestion`、`abnormal_stop` 顺序分别为 51377、51377、20551、20552、20552、20551、20550。

| 组 | 样本数 | 批次 | 监督 token | 上下文 token |
| --- | ---: | ---: | ---: | ---: |
| G-only | 102756 | 1606 | 7609273 | 26626909 |
| U-only | 102756 | 1606 | 205512 | 15765886 |
| Joint 1:1 | 102756 | 1606 | 3905766 | 21196267 |
| Joint 2:1 | 102756 | 1606 | 5139811 | 23002319 |
| Joint 1:2 | 102756 | 1606 | 2671486 | 19383031 |

- 排程 `artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_schedule_seed42_20261122_attempt1/run.json`，SHA-256 `0529c4ac98c93fc62e10aae6335cb5355dd5f91e74c025f3ac76e096b6d5baa5`。
- 打包 `artifacts/stage4_train_packets/stage4_porto_e3a_pilot10_train_packet_seed42_20261122_attempt1/run.json`，运行 Git `0a9382cad84175215f6e0113a2ae33738f0e9ab8`，SHA-256 `a8ea273c7626ce0eb0e0a7b76352962ea95099801e53d26bf2c5a8588bf3c6eb`。
- 批次重放 `artifacts/checks/stage4_porto_e3a_pilot10_sft_stream_preflight_seed42_20261122_attempt1/run.json`，运行 Git `0a9382cad84175215f6e0113a2ae33738f0e9ab8`，SHA-256 `a535ddd3b3c3def1533ef3f4e594f4260170593cc4292a8a8bd239a556932534`。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 ionice -c 2 -n 7 uv run --frozen python -m htp_reproduction.stage4_pilot10_train_packet --plan artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_schedule_seed42_20261122_attempt1 --plan-sha256 0529c4ac98c93fc62e10aae6335cb5355dd5f91e74c025f3ac76e096b6d5baa5 --output artifacts/stage4_train_packets/stage4_porto_e3a_pilot10_train_packet_seed42_20261122_attempt1
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 ionice -c 2 -n 7 uv run --frozen python -m htp_reproduction.stage4_pilot10_sft_stream_preflight --packet artifacts/stage4_train_packets/stage4_porto_e3a_pilot10_train_packet_seed42_20261122_attempt1 --packet-sha256 a8ea273c7626ce0eb0e0a7b76352962ea95099801e53d26bf2c5a8588bf3c6eb --output artifacts/checks/stage4_porto_e3a_pilot10_sft_stream_preflight_seed42_20261122_attempt1
```

## 验收及下一步

两城 16,110 个批次输入重放通过，其中 40 个首尾批次做了 collator 实张量检查。两城按比例各有独立 SHA-256 账本；等更新步数下，G-only 的监督 token 多于 U-only，具体差异见表。未产出城市评价指标、模型 checkpoint 或 H4 结论。

训练入口 Git `0a9382cad84175215f6e0113a2ae33738f0e9ab8`，微型 CPU Qwen LoRA 完成真实 optimizer update 与 checkpoint 恢复对照。两项源批读取测试和一项真实微型模型测试均通过。后续在空闲物理 GPU 对最终候选运行真实长上下文批次、LoRA 更新与恢复检查，然后启动对应五组训练并用冻结 VAL 比较七项任务。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen pytest -q tests/test_stage4_pilot10_joint_sft_run.py tests/test_stage4_pilot10_train_stream.py
```

## E3-b 与 E3-c 的双城训练输入

2026-11-22 在 4090s 完成四条依赖链，每条执行排程、训练包和 CPU 重放。数据沿用两城固定 10% 整 trip、seed42。五臂在同城保持同样的请求数、更新数和混合比例，VARIANT 变化带来已编码的长度及单位变化，具体 E3 方法沿用原版语料。E3-b 监督序列使用块长度，E3-c 使用时长；E3-a 使用旧按点分组。排程、文件格式、实际张量边界和验收方法同上。此次核对每个配置的绝对 token 账本，城市性能、H4 决策和 tokenizer 最终选择均待真实训练与评估。

| 方法组成 | 对照 | 本次设置 | 变化 |
| --- | --- | --- | --- |
| 样本物理单元 | 两城 E3-a 训练输入预检 | 整 trip 按任务构成一个监督样本。以 (task_index, canonical trip ID) 作为身份，七项任务允许使用同一 trip 的各自答案。 | 流水线相同 |
| 视图构造与覆盖 | 两城 E3-a 训练输入预检 | 继承各任务已验收的整 trip、原 route/OD 提示及理解任务规定的前缀。按任务读取已生成序列，不取额外视图、不重采样、不改变原索引或时间范围。次道路沿用已核验的 prefix 规则及可用标签。 | 流水线相同 |
| 输入特征与单位 | 两城 E3-a 训练输入预检 | 输入为不带物理单位的 Qwen 整数 ID。包中记录逐任务排序 trip ID、int32 扁平 ID、int64 offsets 与 assistant prefix 长度。批张量为 [B,Lmax]，右侧 padding，padding 与 prompt 的标签为 -100，assistant 部分含 EOS。 | 流水线相同 |
| encoder/downsampling | 两城 E3-a 训练输入预检 | E3-b/c 使用源语料的按道路块模型，继承各自已认证的 encoder 层、上下文和下采样。 | 沿用不同已训练 tokenizer |
| token 时间/空间支持 | 两城 E3-a 训练输入预检 | E3-b 保留源块点数；E3-c 保留源时长。量化轨迹结构保留原规则。 | 沿用不同已训练 tokenizer |
| quantizer/codebook | 两城 E3-a 训练输入预检 | 沿用 E3-b/c 各自已拟合的源 RQ 模型与同城 Qwen 静态词表，完整 tuple 与词表顺序保持原样。 | 沿用不同已训练 tokenizer |
| decoder 与输出时间锚点 | 两城 E3-a 训练输入预检 | 保留原语料 assistant 答案和 EOS。CPU 校验未执行 GPS 解码，输出点、时间锚点和 GPS 误差不适用。 | 流水线相同 |
| 初始化与冻结模块 | 两城 E3-a 训练输入预检 | 包生成和 CPU 重放均未加载模型或执行参数更新。模型初始化与冻结不适用。三项单元测试另含微型 CPU Qwen LoRA checkpoint 恢复。 | 流水线相同 |
| reconstruction/VQ loss | 两城 E3-a 训练输入预检 | 未计算重建、VQ 或 SFT 损失。 | 流水线相同 |
| 新增 loss 与权重 | 两城 E3-a 训练输入预检 | 无。本次只校验 assistant mask 与预算。 | 流水线相同 |
| 训练数据与超参数 | 两城 E3-a 训练输入预检 | 固定两城 seed42 的 10% 整 trip TRAIN。只取五套排程使用的七项任务行。2 个 epoch，有效 batch 64，保留尾批。优化器、学习率与精度不适用于 CPU 重放。 | 流水线相同 |
| 评估对齐与指标 | 两城 E3-a 训练输入预检 | 逐 batch 按 task 和 trip ID 回放原 token、assistant 边界及次数，逐组核对真实 sample/target/context 合计；每轮首尾调用实际训练 collator。VAL 未用于训练输入，TEST 封存，H4 任务表现未检验。 | 流水线相同 |

| 城市 | 变体 | arm | 样本数 | 批次 | 监督 token | 上下文 token |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| chengdu | E3-b | g_only | 103308 | 1616 | 16899864 | 32612097 |
| chengdu | E3-b | u_only | 103308 | 1616 | 206616 | 22662641 |
| chengdu | E3-b | joint_1_1 | 103308 | 1616 | 8593722 | 27681817 |
| chengdu | E3-b | joint_2_1 | 103308 | 1616 | 11362302 | 29337966 |
| chengdu | E3-b | joint_1_2 | 103308 | 1616 | 5805358 | 26029248 |
| chengdu | E3-c | g_only | 103308 | 1616 | 16444254 | 32156487 |
| chengdu | E3-c | u_only | 103308 | 1616 | 206616 | 22284406 |
| chengdu | E3-c | joint_1_1 | 103308 | 1616 | 8364917 | 27264307 |
| chengdu | E3-c | joint_2_1 | 103308 | 1616 | 11057762 | 28907341 |
| chengdu | E3-c | joint_1_2 | 103308 | 1616 | 5652433 | 25623603 |
| porto | E3-b | g_only | 102756 | 1606 | 24321072 | 43338708 |
| porto | E3-b | u_only | 102756 | 1606 | 205512 | 29304162 |
| porto | E3-b | joint_1_1 | 102756 | 1606 | 12259213 | 36323536 |
| porto | E3-b | joint_2_1 | 102756 | 1606 | 16273987 | 38653399 |
| porto | E3-b | joint_1_2 | 102756 | 1606 | 8234695 | 33973608 |
| porto | E3-c | g_only | 102756 | 1606 | 24216522 | 43234158 |
| porto | E3-c | u_only | 102756 | 1606 | 205512 | 29223072 |
| porto | E3-c | joint_1_1 | 102756 | 1606 | 12206898 | 36231241 |
| porto | E3-c | joint_2_1 | 102756 | 1606 | 16204242 | 38557044 |
| porto | E3-c | joint_1_2 | 102756 | 1606 | 8199455 | 33884768 |

新增 32,220 个 CPU 训练输入批次，80 个首尾批次做实际 collator 检查。合计两城三变体共 48,330 个 CPU 批次。每项训练包无 VAL 或 TEST；物理 SFT 更新为 0。分步运行 ID、哈希与命令如下。

### chengdu E3-b

按任务打包的唯一对数为 `given_route` 51653、`origin_destination` 51653、`destination` 20661、`next_road` 20662、`travel_type` 20662、`congestion` 20662、`abnormal_stop` 20661。

- 权威结果 `artifacts/diagnostics/stage4_chengdu_e3b_pilot10_joint_schedule_seed42_20261122_attempt1/run.json`，运行 Git `752b4fafbc721caada01e281f92739a0844faaeb`，SHA-256 `fc5ef39c8d83af43e38b6b421154092eef7dea8aa961e7c21bae8aaf87198991`。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 ionice -c 2 -n 7 uv run --frozen python -m htp_reproduction.stage4_pilot10_joint_preflight --city chengdu --variant E3-b --u-verification artifacts/checks/stage4_chengdu_e3b_pilot10_u_corpora_seed42_20261122_attempt1_verified.json --u-verification-sha256 d9498b1aa61da9195e34712963829fefd5f9731368534d5dfbcdf85bc59cb482 --od-verification artifacts/checks/stage4_chengdu_e3b_pilot10_od_corpus_seed42_20261122_attempt1_verified.json --od-verification-sha256 283b98dbeacb2cacff9bf43a1d272e37507e8e2ee3af9c2f02a4f9acc314754c --examples-per-epoch 51654 --effective-batch 64 --epochs 2 --output artifacts/diagnostics/stage4_chengdu_e3b_pilot10_joint_schedule_seed42_20261122_attempt1
```

- 权威结果 `artifacts/stage4_train_packets/stage4_chengdu_e3b_pilot10_train_packet_seed42_20261122_attempt1/run.json`，运行 Git `752b4fafbc721caada01e281f92739a0844faaeb`，SHA-256 `20534bc1ec67c42e83e2f1c5be0f90a02cc588453c39649ef7c2f77375383e68`。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 ionice -c 2 -n 7 uv run --frozen python -m htp_reproduction.stage4_pilot10_train_packet --plan artifacts/diagnostics/stage4_chengdu_e3b_pilot10_joint_schedule_seed42_20261122_attempt1 --plan-sha256 fc5ef39c8d83af43e38b6b421154092eef7dea8aa961e7c21bae8aaf87198991 --output artifacts/stage4_train_packets/stage4_chengdu_e3b_pilot10_train_packet_seed42_20261122_attempt1
```

- 权威结果 `artifacts/checks/stage4_chengdu_e3b_pilot10_sft_stream_preflight_seed42_20261122_attempt1/run.json`，运行 Git `4a710f35e4af184a18cd50aa81434d2c991458bf`，SHA-256 `fc3bfbdf2032da5581c2643246e4ca0431c6a6d44b28ba0763164176a09db5d9`。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 ionice -c 2 -n 7 uv run --frozen python -m htp_reproduction.stage4_pilot10_sft_stream_preflight --packet artifacts/stage4_train_packets/stage4_chengdu_e3b_pilot10_train_packet_seed42_20261122_attempt1 --packet-sha256 20534bc1ec67c42e83e2f1c5be0f90a02cc588453c39649ef7c2f77375383e68 --output artifacts/checks/stage4_chengdu_e3b_pilot10_sft_stream_preflight_seed42_20261122_attempt1
```

### chengdu E3-c

按任务打包的唯一对数为 `given_route` 51653、`origin_destination` 51653、`destination` 20661、`next_road` 20662、`travel_type` 20662、`congestion` 20662、`abnormal_stop` 20661。

- 权威结果 `artifacts/diagnostics/stage4_chengdu_e3c_pilot10_joint_schedule_seed42_20261122_attempt1/run.json`，运行 Git `4a710f35e4af184a18cd50aa81434d2c991458bf`，SHA-256 `5d5371811bb166ae8331ac182666c93cb69f75c022c45d95ce872ddf4df7dbd4`。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 ionice -c 2 -n 7 uv run --frozen python -m htp_reproduction.stage4_pilot10_joint_preflight --city chengdu --variant E3-c --u-verification artifacts/checks/stage4_chengdu_e3c_pilot10_u_corpora_seed42_20261122_attempt1_verified.json --u-verification-sha256 22d040a373e43b3bdeaea4c4db20070372ff820627a3be3bd5e0ead1fac275e3 --od-verification artifacts/checks/stage4_chengdu_e3c_pilot10_od_corpus_seed42_20261122_attempt1_verified.json --od-verification-sha256 4767909501227038fc691f14e407498ffb93de77bebeed536ed4a905cabe297a --examples-per-epoch 51654 --effective-batch 64 --epochs 2 --output artifacts/diagnostics/stage4_chengdu_e3c_pilot10_joint_schedule_seed42_20261122_attempt1
```

- 权威结果 `artifacts/stage4_train_packets/stage4_chengdu_e3c_pilot10_train_packet_seed42_20261122_attempt1/run.json`，运行 Git `4a710f35e4af184a18cd50aa81434d2c991458bf`，SHA-256 `6435a11e2eb94468aba79c351e0ffda83501907add271e48d3df95e7414f81e5`。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 ionice -c 2 -n 7 uv run --frozen python -m htp_reproduction.stage4_pilot10_train_packet --plan artifacts/diagnostics/stage4_chengdu_e3c_pilot10_joint_schedule_seed42_20261122_attempt1 --plan-sha256 5d5371811bb166ae8331ac182666c93cb69f75c022c45d95ce872ddf4df7dbd4 --output artifacts/stage4_train_packets/stage4_chengdu_e3c_pilot10_train_packet_seed42_20261122_attempt1
```

- 权威结果 `artifacts/checks/stage4_chengdu_e3c_pilot10_sft_stream_preflight_seed42_20261122_attempt1/run.json`，运行 Git `564e45225d0ad2f1fc7cc6421134f33ed6e808ab`，SHA-256 `a80477608093dabb291e2ecd250f6a7f25e75fe12093db81b93e9a3a24e39cac`。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 ionice -c 2 -n 7 uv run --frozen python -m htp_reproduction.stage4_pilot10_sft_stream_preflight --packet artifacts/stage4_train_packets/stage4_chengdu_e3c_pilot10_train_packet_seed42_20261122_attempt1 --packet-sha256 6435a11e2eb94468aba79c351e0ffda83501907add271e48d3df95e7414f81e5 --output artifacts/checks/stage4_chengdu_e3c_pilot10_sft_stream_preflight_seed42_20261122_attempt1
```

### porto E3-b

按任务打包的唯一对数为 `given_route` 51377、`origin_destination` 51377、`destination` 20551、`next_road` 20552、`travel_type` 20552、`congestion` 20551、`abnormal_stop` 20550。

- 权威结果 `artifacts/diagnostics/stage4_porto_e3b_pilot10_joint_schedule_seed42_20261122_attempt1/run.json`，运行 Git `752b4fafbc721caada01e281f92739a0844faaeb`，SHA-256 `f41cecebb35d459a118afb4320a9fda24b9b25005089e834c6d7389d32ad4a61`。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 ionice -c 2 -n 7 uv run --frozen python -m htp_reproduction.stage4_pilot10_joint_preflight --city porto --variant E3-b --u-verification artifacts/checks/stage4_porto_e3b_pilot10_u_corpora_seed42_20261122_attempt1_verified.json --u-verification-sha256 5d5384d53798e457fd4f78fab65eda0b035d53b43fe770383cd9557d34d93ef1 --od-verification artifacts/checks/stage4_porto_e3b_pilot10_od_corpus_seed42_20261122_attempt1_verified.json --od-verification-sha256 48296a677fda1a979d8717d36e237ff2e9aafbf9d2c609eeb2aafb27ca54ddfb --examples-per-epoch 51378 --effective-batch 64 --epochs 2 --output artifacts/diagnostics/stage4_porto_e3b_pilot10_joint_schedule_seed42_20261122_attempt1
```

- 权威结果 `artifacts/stage4_train_packets/stage4_porto_e3b_pilot10_train_packet_seed42_20261122_attempt1/run.json`，运行 Git `752b4fafbc721caada01e281f92739a0844faaeb`，SHA-256 `16325ebce88662ce026f2d69ec86586918d598158e71481fe453c6ed2fcb6610`。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 ionice -c 2 -n 7 uv run --frozen python -m htp_reproduction.stage4_pilot10_train_packet --plan artifacts/diagnostics/stage4_porto_e3b_pilot10_joint_schedule_seed42_20261122_attempt1 --plan-sha256 f41cecebb35d459a118afb4320a9fda24b9b25005089e834c6d7389d32ad4a61 --output artifacts/stage4_train_packets/stage4_porto_e3b_pilot10_train_packet_seed42_20261122_attempt1
```

- 权威结果 `artifacts/checks/stage4_porto_e3b_pilot10_sft_stream_preflight_seed42_20261122_attempt1/run.json`，运行 Git `4a710f35e4af184a18cd50aa81434d2c991458bf`，SHA-256 `e61918040aa3f486ed058f5d53fd1aba4c83f531711699186cf3e4e866284f4e`。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 ionice -c 2 -n 7 uv run --frozen python -m htp_reproduction.stage4_pilot10_sft_stream_preflight --packet artifacts/stage4_train_packets/stage4_porto_e3b_pilot10_train_packet_seed42_20261122_attempt1 --packet-sha256 16325ebce88662ce026f2d69ec86586918d598158e71481fe453c6ed2fcb6610 --output artifacts/checks/stage4_porto_e3b_pilot10_sft_stream_preflight_seed42_20261122_attempt1
```

### porto E3-c

按任务打包的唯一对数为 `given_route` 51377、`origin_destination` 51377、`destination` 20551、`next_road` 20552、`travel_type` 20552、`congestion` 20551、`abnormal_stop` 20550。

- 权威结果 `artifacts/diagnostics/stage4_porto_e3c_pilot10_joint_schedule_seed42_20261122_attempt1/run.json`，运行 Git `4a710f35e4af184a18cd50aa81434d2c991458bf`，SHA-256 `82317d7f79e18c8a9aebb33baae3625393d0eaf4f9ae1005224a9ac7e8557b85`。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 ionice -c 2 -n 7 uv run --frozen python -m htp_reproduction.stage4_pilot10_joint_preflight --city porto --variant E3-c --u-verification artifacts/checks/stage4_porto_e3c_pilot10_u_corpora_seed42_20261122_attempt1_verified.json --u-verification-sha256 963039a68b88caf7e999b789fd6aacc9d91c6094dd718841fac74c190d07a755 --od-verification artifacts/checks/stage4_porto_e3c_pilot10_od_corpus_seed42_20261122_attempt1_verified.json --od-verification-sha256 ffa8bd913420feb12d0d527d55a6dcb68ac325bf24e3288cb197c172576af10b --examples-per-epoch 51378 --effective-batch 64 --epochs 2 --output artifacts/diagnostics/stage4_porto_e3c_pilot10_joint_schedule_seed42_20261122_attempt1
```

- 权威结果 `artifacts/stage4_train_packets/stage4_porto_e3c_pilot10_train_packet_seed42_20261122_attempt1/run.json`，运行 Git `4a710f35e4af184a18cd50aa81434d2c991458bf`，SHA-256 `9f9a4f628b039c388b1bc94047cbc1d135ae75932a469918e2a1411498a3ad41`。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 ionice -c 2 -n 7 uv run --frozen python -m htp_reproduction.stage4_pilot10_train_packet --plan artifacts/diagnostics/stage4_porto_e3c_pilot10_joint_schedule_seed42_20261122_attempt1 --plan-sha256 82317d7f79e18c8a9aebb33baae3625393d0eaf4f9ae1005224a9ac7e8557b85 --output artifacts/stage4_train_packets/stage4_porto_e3c_pilot10_train_packet_seed42_20261122_attempt1
```

- 权威结果 `artifacts/checks/stage4_porto_e3c_pilot10_sft_stream_preflight_seed42_20261122_attempt1/run.json`，运行 Git `564e45225d0ad2f1fc7cc6421134f33ed6e808ab`，SHA-256 `a71cbb03278127bf56a5b166b5a96455e984d5684189e61f50afe6f10bab1501`。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 ionice -c 2 -n 7 uv run --frozen python -m htp_reproduction.stage4_pilot10_sft_stream_preflight --packet artifacts/stage4_train_packets/stage4_porto_e3c_pilot10_train_packet_seed42_20261122_attempt1 --packet-sha256 9f9a4f628b039c388b1bc94047cbc1d135ae75932a469918e2a1411498a3ad41 --output artifacts/checks/stage4_porto_e3c_pilot10_sft_stream_preflight_seed42_20261122_attempt1
```

## 推理和理解评分入口

七项 VAL 结果统一用经 CPU 终态验收的真实 LoRA adapter，使用相同模型输入列和实际 token/time 账本。训练/推理仍为独立 run。微型随机 Qwen 在 CPU 覆盖七条推理和写盘路径，相关 10 项测试通过。真实推理的阶段四冻结预检绑定验证双城三个变体，E3-a 的现有 TRAIN 和 VAL 词表文件逐个哈希相同。五项理解标签亦完成六个实际包的 identity 覆盖核对，选中 TRAIN 未见的目的地有 Chengdu 192 条、Porto 80 条。此步骤只验收来源，无该 adapter 的模型预测。

推理入口 `uv run --frozen python -m htp_reproduction.stage4_pilot10_val_inference --help`，可用 GPU 的完整调用参数见实现。已完成七项推理的结果可交给 `CUDA_VISIBLE_DEVICES='' uv run --frozen python -m htp_reproduction.stage4_pilot10_u_score_run --inference <推理目录> --inference-sha256 <run.json的SHA-256> --output <独立结果JSON>`，使用独立评分数组和冻结口径。
