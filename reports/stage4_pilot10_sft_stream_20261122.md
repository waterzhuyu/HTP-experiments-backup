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
