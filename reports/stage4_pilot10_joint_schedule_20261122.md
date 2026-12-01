# 阶段四同更新步数的七任务预检

对照组为 G-only 两生成任务、U-only 五理解任务、Joint 1:1、2:1、1:2。混合比例根据实际样本数。每个类别内将名额均分给其任务，余数随 epoch 轮转。每项任务用固定独立 seed42 乱序流，各组从同一个流顺序取得各自所需的条数。某项任务的全部 eligible 样本取完之后才重新乱序并允许重复。只读取原生语料的 TRAIN 任务 ID 和 token 长度，从不把缺有效答案的请求插入训练。目的地引用具有独立终态的原语料。

当前数据预检在两城的 E3-a 文件上执行，用两轮、有效批 64 的阶段二式比较预算。将各城固定 TRAIN 整轨迹数向上取至 6 的倍数，以保留每轮精确的三种混合比例。Chengdu 每轮 51,654 样本两轮 1,616 次计划更新，Porto 每轮 51,378 样本两轮 1,606 次。所有组都保留尾批。该次预算只为验证分配和测量成本。每个 arm 记录各任务池、实际选取条数、唯一覆盖、未取条数与重复条数，并另报让所有比例都可在共同预算覆盖全部可用训练池的样本容量界。

该配置与用户要求的统一多任务训练对照兼容。正式 tokenizer 配置和模型运行仍依阶段二选择。调度预检完全由已验收的真实语料和固定种子产生，未加载 LLM 或更新参数。输出五组计划的 (task_index,traj_id) 二维 epoch 数组、逐组 token 上下文和目标成本、源码／源数据／结果哈希。同更新步数的方案可能使用不同的真实输入与监督 token 数，均以实际统计报告。

运行 `bash scripts/run_stage4_pilot10_joint_preflight_20261122.sh <理解语料核验PID>`。接受已验收的给定路线、起终点及五项 U 标签语料。完成后仍需训练实现逐样本重放计划及保存真实消费账本。TEST 封存。

## 成都实测预检

全部七项 TRAIN 池均从验收数据重新读取。五组输出的样本 ID、准确比例、唯一覆盖和实际 token 成本由保存后的排程逐项重算。

| arm | 样本 | 更新步 | 监督 token | 上下文 token |
| --- | ---: | ---: | ---: | ---: | ---: |
| g_only | 103,308 | 1,616 | 8,186,456 | 23,898,689 |
| u_only | 103,308 | 1,616 | 206,616 | 15,535,180 |
| joint_1_1 | 103,308 | 1,616 | 4,210,911 | 19,733,857 |
| joint_2_1 | 103,308 | 1,616 | 5,537,930 | 21,130,841 |
| joint_1_2 | 103,308 | 1,616 | 2,876,885 | 18,345,357 |

在组内均匀分配任务的定义下，使各比例允许完整覆盖各自有效训练池的保守共同总量为 774,798 个样本。
本次实际产物按预检预算生成，按任务细记已取、未取和重复。正式训练尚未启动。
- 权威产物 `artifacts/diagnostics/stage4_chengdu_e3a_pilot10_joint_schedule_seed42_20261122_attempt1/run.json`，运行 Git `5d9caa8ed340a92747e2a82c71f2d0d65002cdb2`。

## 生产运行与四个附加对照

`run_stage4_pilot10_arm_4090s.sh` 的五个原参数保持原顺序，接续工程回放、完整 SFT、CPU 终验、七任务 VAL 和两份评分。附加第六参数 `continuous`、`random_backbone`、`pretrained_backbone`、`random_tokens` 或 `projected_tokens`，分别启用已独立验收的连续绑定、骨干构造或新增行初始化。每次仅改变一个对照变量。同一城市、布局、H4 混合臂和冻结预测包用于配对，产物名含对照和独立 attempt。加 `--check` 可在无 GPU 的情况下核对真实输入和输出规划。正式派发仍使用空闲显卡验证和单卡锁。

```sh
bash scripts/run_stage4_pilot10_arm_4090s.sh --check chengdu E3-a joint_1_1 0 validation_attempt1 continuous
bash scripts/run_stage4_pilot10_arm_4090s.sh chengdu E3-a joint_1_1 "$gpu" "$training_attempt" continuous
```

相同两项生成和五项理解的完整分数进入原有 CPU 配对分析器。普通五臂用 `stage4_pilot10_h4_compare`，连续输入用 `stage4_pilot10_continuous_compare`，骨干用 `stage4_pilot10_backbone_init_compare`，新增行用 `stage4_pilot10_token_init_compare`。每个臂传入 G / U 各自终态收据及 SHA256。回放阶段只用冻结 VAL，TEST 封存。随机骨干和预训练骨干共用 LoRA 及适配参数范围。

条件打乱从同一个普通 H4 已终验的适配器分别跑给定道路与起终点，两个任务以独立输出保留。原条件和置换条件共用逐请求随机种子及固定预算，CPU 评分使用原请求目标。

```sh
bash scripts/run_stage4_pilot10_condition_4090s.sh chengdu E3-a given_route joint_1_1 "$gpu" "$training_attempt" "$shuffle_attempt"
bash scripts/run_stage4_pilot10_condition_4090s.sh chengdu E3-a origin_destination joint_1_1 "$gpu" "$training_attempt" "$shuffle_attempt"
```

## 3090s 的两组 H4 运行与自动评分交接

两组 3090s 生产训练提交 `1c7aaebe7dc85fa5d310dc6c3144abf27ebbf7da`，Porto E3-a G-only 在 GPU 0，成都 E3-a U-only 在 GPU 1。以当前实际写入的完整 JSONL 行作为只读前缀，独立比较冻结 TRAIN 的 task、样本和监督 token 账本。Porto 405/1606 步、25,920 例、1,914,345 个监督 token，成都 387/1616 步、24,768 例、49,536 个监督 token。该检查使用 `verify_stage4_pilot10_joint_sft.audit_steps` 与 `expected_trace`，运行 Git `6421d37a0fc6ac9bd1af8513373da154f7af2f03`。输出 `3090s:artifacts/logs/stage4_e3a_3090s_live_train_prefix_seed42_20261122_attempt2.jsonl`，SHA-256 `0a6a339e32677611f4cd222e90d612ee9c1fe812dceb7f2d103cfe9b49f6d272`。完整 GPU 训练和 VAL 指标以新终态为准。

对 3090s 运行真实评分读取路径，两城七任务提示和共同预算可读，生成评分缺少原 E3-a 训练终态，理解评分缺少下一路段评分验收回执。检查文件 `3090s:artifacts/checks/stage4_e3a_3090s_val_score_source_readiness_seed42_20261122_attempt1.json`，SHA-256 `f66ee719f462edc0f1c008330d3d22c655382ef45061948b9788d8b4b88a08ec`。训练完成后，现有 3090s 入口执行 CPU 终验及七任务 GPU 推理。提交 `47a0157d6ee649da46c6bcd6cadf1413d001d2c2` 在具备两个 SSH 别名的客户端运行下列监控。每个监控按进程起始刻度验证当前启动进程，完成时用 `--protocol h4` 认证和传送七任务预测与 SFT 终验收据，由 4090s 对冻结来源执行 CPU 评分。真实推理失败或产物缺失时保留日志并退出。

```sh
python3 scripts/wait_stage4_backup_val_score.py --city porto --variant E3-a --arm g_only --producer 491204 --startticks 1191116750 --inference artifacts/inference/stage4_porto_e3a_pilot10_g_only_20261122_3090s_attempt1_val
python3 scripts/wait_stage4_backup_val_score.py --city chengdu --variant E3-a --arm u_only --producer 491674 --startticks 1191117462 --inference artifacts/inference/stage4_chengdu_e3a_pilot10_u_only_20261122_3090s_attempt1_val
```

两个客户端监控均通过实际 `--check`，不匹配的起始刻度被拒绝。原校验传输测试 5 项通过。固定 VAL 物理样本是整 trip；Porto 2,422 条、成都 2,605 条。两生成任务各请求每城的全部冻结 VAL，使用 768 个新 token 上限。目的地和下一路段保留 1 token，其余三个分类任务保留 8 token。生成评分使用原冻结解码器与独立路线、端点和 GPS 参考。理解评分按原任务支持数计算。监控验证期间 GPU 推理调用数为 0。

## 2026-12-02｜Porto 五臂正式 VAL

固定 Porto 原生整旅程 10% 数据，TRAIN 51,377 条，VAL 2,422 条，seed 42。五臂各 1,606 次更新，两轮、有效批 64，共用 E3-a tokenizer、冻结 Qwen3-1.7B 基座及 LoRA 配置。G-only 只训练给定路线和起终点任务，U-only 只训练五类理解任务。联合臂按生成与理解的样本比例混合。训练监督 token 由各任务实际答案长度决定，附表保留实际值。七项 VAL 都对每个臂请求 16,954 条，五臂共 84,770 条；全部在 RTX 3090 推理，4090s CPU 独立解码、评分和比较。两种生成的预算上限均为 768 新 token。TEST 封存。

### 方法差异表

| 方法组成 | G-only／U-only | Joint 1:1、2:1、1:2 | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | 原生整 trip 为抽样单位，每条 SFT 例包含一个 trip 的单项问答。G-only 取两生成任务，U-only 取五理解任务。 | 同一 trip 抽样和问答构造，按生成:理解的样本数混合。 | 任务采样 |
| 视图构造与覆盖 | 给定路线、起终点及三项分类用完整 native。目的地与下一道路先截取原始 N 点的前 floor(4N/5) 点，再独立地图匹配和重新编码。保留匹配失败，按任务单列无目标请求。 | 与基线相同。保持原点顺序及采样间隔，无时序插值。 | 无 |
| 输入特征与单位 | GPS 编码接收经纬度度值，按 Porto MBR 逐轴归一到无量纲坐标；FP32 张量为 B×T×2，按实际长度掩码。Qwen 接收离散道路 ID、完整 RQ4 tuple、长度类型及任务文字。给定路线公开真实道路序列；起终点只提供首尾道路、出发本地时刻和日类、城市及 15 秒 cadence。 | 与基线相同。Qwen 使用同一系统消息和 tokenizer，推理批内左填充及注意力掩码。 | 无 |
| Encoder／downsampling | 冻结原 E3-a U-Net 编码器，基础宽度 64、通道倍率 1/2/2/4、每层 2 个残差块、三次 stride 2，投影到 64 维量化。编码时仅处理有效点。 | 与基线相同。 | 无 |
| Token 时空支持 | 每个运动 tuple 对应原生序列的 8 点下采样步幅；尾部长度向上取整，三层奇偶位随序列保存，支持跨度未按道路或固定秒数切块。道路 ID 单独编码。 | 与基线相同。 | 无 |
| Quantizer／codebook | 四层残差最近邻量化，按平方欧氏距离选码，码本 32/64/128/256，每个向量 64 维，保留完整 tuple。原量化器具有 straight-through，当前编码、SFT 和 VAL 均使用冻结权重。 | 与基线相同。 | 无 |
| Decoder 与输出时间锚点 | 给定路线从公开道路取几何，起终点从模型输出恢复完整路线。冻结解码器读取四阶代码、奇偶位和道路几何，预测归一化路段比例与二维偏移，按冻结 TRAIN 统计反归一并恢复经纬度。令 n 为 tuple 数，按倒序奇偶位逐层作 n←2n−bit 得输出点数，时间为 0、15、30…相对秒。理解任务不执行 GPS 解码。 | 与基线相同。保留语法错误、碰上限未发 EOS 及非法道路在原请求分母。 | 无 |
| 初始化与冻结 | 加载同一 Porto E3-a 第 100 轮 tokenizer 和原预训练 Qwen3-1.7B。Qwen 底座 BF16 冻结，新增行以默认 mean resize 初始化。训练 FP32 新增词表行及 LoRA（r=16、α=32、dropout 0.05，作用于 q/k/v/o 与 gate/up/down 投影）。 | 与基线相同。 | 无 |
| 重构／VQ loss | 原 tokenizer 已冻结，本次无重构或量化损失。 | 与基线相同。 | 无 |
| 新增 loss 与权重 | 每次更新汇总答案与 EOS 的 token 交叉熵，除以该更新的监督 token 总数，权重 1。屏蔽输入和填充 token。 | 同一公式。样本配比改变实际答案 token 分布。 | 无新增损失 |
| 训练数据与超参 | seed 42 固定 TRAIN 51,377 个唯一 trip。两轮各 51,378 次任务样本访问，1,606 步，有效批 64（微批 2、累积 32、每轮尾批 50）。AdamW，LR 5e−4、衰减 1e−4、β=(0.9,0.999)、ε=1e−8，梯度裁剪 1，5% warmup 后线性衰减，math SDPA。 | 同一预算和优化合同。按预先冻结的分任务排列控制抽样，保留每臂真实任务数、监督和上下文 token。 | 任务配比、样本曝光与 token 成本 |
| 评估对齐与指标 | 所有臂使用同一组 2,422 个 VAL ID 以及七项提示，batch 16，生成上限 768，目的地／下一道路上限 1，三分类上限 8。生成报告 HTP8、PR-W、物理 JSD、覆盖率及起终点道路指标；理解报告 Acc@1/5、距离误差和 Macro-F1。 | 与基线相同。生成与 G-only 比、理解与 U-only 比，报告全部单项方向与相对 3% 退化标志。 | 无 |

Porto tokenizer 最终检查点 SHA-256 `d0ac1f81a920418fd1c712a50bf7fd2a5afcd61c2570a4b0d10d1968f0d53334`，冻结训练包 SHA-256 `a8ea273c7626ce0eb0e0a7b76352962ea95099801e53d26bf2c5a8588bf3c6eb`。如需复查下一道路目标，按最后一个前缀 GPS 对应的原生道路 occurrence 的下一项取标签，完整后续路线只用于标签构造。

### 生成任务

| 配置 | 给定路线 HTP8 E | 路线有效 GPS | 起终点 HTP8 E | 起终点有效 GPS | 合法路线且两端匹配 |
| --- | ---: | ---: | ---: | ---: | ---: |
| G-only | 0.064241 | 100.00% | 0.079606 | 80.84% | 78.16% |
| U-only | 未定义 | 0.00% | 未定义 | 0.00% | 0.00% |
| Joint 1:1 | 0.072190 | 100.00% | 0.087117 | 71.26% | 67.18% |
| Joint 2:1 | 0.063161 | 100.00% | 0.085654 | 71.39% | 68.54% |
| Joint 1:2 | 0.067484 | 100.00% | 0.119105 | 67.59% | 61.07% |

HTP8 E 对四个距离项和四个相似度的反向项各取等权平均，数值较低表示分布误差较小。HTP8 E 按可用 GPS 计算，覆盖率、合法路线且两端匹配率均以每任务 2,422 条请求为分母。U-only 的两个生成任务均无有效 GPS，HTP8 E 保留为未定义。起终点按模型生成的路径解码，给定路线按公开道路条件解码。

### 理解任务与训练成本

| 配置 | 目的地 Acc@1 | 下一道路 Acc@1 | 出行类型 Macro-F1 | 拥堵 Macro-F1 | 异常停车 Macro-F1 | 训练监督 token | 训练 GPU h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G-only | 0.04% | 0.17% | 0.0000 | 0.0000 | 0.0000 | 7,609,273 | 5.9942 |
| U-only | 22.25% | 60.24% | 0.7220 | 0.4914 | 0.4833 | 205,512 | 6.1777 |
| Joint 1:1 | 18.41% | 72.63% | 0.6359 | 0.4914 | 0.4833 | 3,905,766 | 5.9050 |
| Joint 2:1 | 16.89% | 70.85% | 0.3200 | 0.4914 | 0.4833 | 5,139,811 | 5.8954 |
| Joint 1:2 | 19.45% | 72.25% | 0.6828 | 0.4914 | 0.4833 | 2,671,486 | 5.7749 |

目的地准确率分母为全部 2,422 条请求，下一道路准确率分母为存在后续道路的 2,364 条请求，保留其中 17 条前缀匹配失败。分类按冻结标签支持计算。所有理解指标及每任务分母保存在独立评分文件。

### 预设 3% 相对退化线

| 联合比例 | 生成指标超过退化线 | 理解指标超过退化线 | 起终点 HTP8 E 相对变化 |
| --- | ---: | ---: | ---: |
| Joint 1:1 | 19 / 34 | 5 / 11 | 9.44% |
| Joint 2:1 | 17 / 34 | 5 / 11 | 7.60% |
| Joint 1:2 | 21 / 34 | 4 / 11 | 49.62% |

生成参照 G-only，理解参照 U-only。三个比例的下一道路 Acc@1 上升 10.62–12.39 个百分点；目的地 Acc@1 和出行类型 Macro-F1 均下降，拥堵及异常停车 Macro-F1 相同。2:1 的给定路线 HTP8 E 下降 1.68%，起终点 HTP8 E 增加 7.60%。三个联合比例均在起终点 HTP8 E 单项超过 3% 退化线，因此 Porto 的固定 VAL 上均未通过联合门槛。成都验证正在运行。完整比较保留每项方向、差值和相对变化。

### 复现与证据

- 4090s 正式五臂报告 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_comparison_seed42_20261122_workflow_attempt1.json`，SHA-256 `d501a204c1afa7931f7ee12664c2747489081d884afe301b78709963abd7907a`，Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`。复核十份评分清单与五份原始推理清单的 SHA-256，并用报告程序从同一输入重新计算全部成对差值。
- G-only 生成 `artifacts/diagnostics/stage4_porto_e3a_pilot10_g_only_20261122_3090s_attempt1_val_g_score/run.json`（SHA-256 `dd06aa0f82a28fb20c5bc9c3d3f83c368efc0bdc6e99864873fe4a82333576e4`），理解 `artifacts/diagnostics/stage4_porto_e3a_pilot10_g_only_20261122_3090s_attempt1_val_u_score.json`（SHA-256 `c1daa9f47fe9b0d47be67e21e52ac632f42ef71ef5fad73d37ad4197bcd28b99`）；同一推理清单 SHA-256 `5611a3597c5879dcca3ba158f1991e9e87263a3a0c9ecb6674f495f8823bffde`，推理 2.6363 GPU 小时。
- U-only 生成 `artifacts/diagnostics/stage4_porto_e3a_pilot10_u_only_20261122_3090s_workflow_attempt1_val_g_score/run.json`（SHA-256 `c020b35e5af00b682c2783872a2a3d8cd02d202aac92d15f0cef5a773cc60a85`），理解 `artifacts/diagnostics/stage4_porto_e3a_pilot10_u_only_20261122_3090s_workflow_attempt1_val_u_score.json`（SHA-256 `4485b862a9218ca4ccf78bf0a9c900dfbf6bae58f9cb66f008879477a95f5cff`）；同一推理清单 SHA-256 `5bf0a2957784577b05048814ebaaa4e44a8457a7be175496c58ed9abb2a01410`，推理 0.1190 GPU 小时。
- Joint 1:1 生成 `artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_1_1_20261122_3090s_workflow_attempt44_val_g_score/run.json`（SHA-256 `fc50a84ea94328f01f37f1a63086d02f4203968f2205ce100f6a7e03946810ab`），理解 `artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_1_1_20261122_3090s_workflow_attempt44_val_u_score.json`（SHA-256 `dc8d79f72c9e8657d7cdde797b691fb00639e3e325f8e044fbfaa9f854c98eb8`）；同一推理清单 SHA-256 `7210494013af75929b485ed5d0d63a06d683d10ea0cf07c8bf7ff44091803e30`，推理 2.5994 GPU 小时。
- Joint 2:1 生成 `artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_2_1_20261122_3090s_workflow_attempt158_val_g_score/run.json`（SHA-256 `1760b86a0d7d40d3885f569dbac1cea7d2434ea89851c318886cbeab3751081c`），理解 `artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_2_1_20261122_3090s_workflow_attempt158_val_u_score.json`（SHA-256 `65164093d0c42e6037ed7546fef29fa647f53a214cd63a43c6d7933c50482e43`）；同一推理清单 SHA-256 `56ed301c9a76ba486f77596e4f59da1979210212df3ff57f72336a31b9a78cf6`，推理 2.6357 GPU 小时。
- Joint 1:2 生成 `artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_1_2_20261122_3090s_workflow_attempt1_val_g_score/run.json`（SHA-256 `1d9dbc29f3768a3e7e6d7dcba32b6c30a7e32244ed2c7b257c4ddb931dd64ac6`），理解 `artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_1_2_20261122_3090s_workflow_attempt1_val_u_score.json`（SHA-256 `bbbefb5a879954801a9c092b065e30b9720a60db723aa17517a7ca2a93edc7ca`）；同一推理清单 SHA-256 `1c17c7070d983ab470de6a7b34b0781a20a1614ad83e7f1c32b63b7de51d28e8`，推理 2.6355 GPU 小时。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage4_pilot10_h4_compare \
  --pair artifacts/diagnostics/stage4_porto_e3a_pilot10_g_only_20261122_3090s_attempt1_val_g_score/run.json dd06aa0f82a28fb20c5bc9c3d3f83c368efc0bdc6e99864873fe4a82333576e4 artifacts/diagnostics/stage4_porto_e3a_pilot10_g_only_20261122_3090s_attempt1_val_u_score.json c1daa9f47fe9b0d47be67e21e52ac632f42ef71ef5fad73d37ad4197bcd28b99 \
  --pair artifacts/diagnostics/stage4_porto_e3a_pilot10_u_only_20261122_3090s_workflow_attempt1_val_g_score/run.json c020b35e5af00b682c2783872a2a3d8cd02d202aac92d15f0cef5a773cc60a85 artifacts/diagnostics/stage4_porto_e3a_pilot10_u_only_20261122_3090s_workflow_attempt1_val_u_score.json 4485b862a9218ca4ccf78bf0a9c900dfbf6bae58f9cb66f008879477a95f5cff \
  --pair artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_1_1_20261122_3090s_workflow_attempt44_val_g_score/run.json fc50a84ea94328f01f37f1a63086d02f4203968f2205ce100f6a7e03946810ab artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_1_1_20261122_3090s_workflow_attempt44_val_u_score.json dc8d79f72c9e8657d7cdde797b691fb00639e3e325f8e044fbfaa9f854c98eb8 \
  --pair artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_2_1_20261122_3090s_workflow_attempt158_val_g_score/run.json 1760b86a0d7d40d3885f569dbac1cea7d2434ea89851c318886cbeab3751081c artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_2_1_20261122_3090s_workflow_attempt158_val_u_score.json 65164093d0c42e6037ed7546fef29fa647f53a214cd63a43c6d7933c50482e43 \
  --pair artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_1_2_20261122_3090s_workflow_attempt1_val_g_score/run.json 1d9dbc29f3768a3e7e6d7dcba32b6c30a7e32244ed2c7b257c4ddb931dd64ac6 artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_1_2_20261122_3090s_workflow_attempt1_val_u_score.json bbbefb5a879954801a9c092b065e30b9720a60db723aa17517a7ca2a93edc7ca \
  --output artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_comparison_seed42_20261122_workflow_attempt1.json
```

## 2026-12-02｜成都 Joint 1:2 单臂配对

成都冻结 seed 42 的 10% 原生 trip，TRAIN 51,653 条、VAL 2,605 条。与上节同样使用 E3-a、两种生成和五项理解；GPS 解码采用成都 10 秒 cadence。每臂七项请求共 18,235 条。比较程序核对三臂全部 117 份证据文件，匹配训练包、词表、优化预算、已认证权重、VAL 包与请求口径。生成参照 G-only，理解参照 U-only。TEST 封存。

| 主指标 | 单任务对照 | Joint 1:2 | 有利方向的相对变化 |
| --- | ---: | ---: | ---: |
| 给定路线 HTP8 E | 0.081710 | 0.076042 | 6.94% |
| 起终点 HTP8 E | 0.175144 | 0.240500 | -37.32% |
| 目的地 Acc@1 | 12.40% | 11.94% | -3.72% |
| 下一道路 Acc@1 | 31.17% | 64.72% | 107.63% |
| 出行类型 Macro-F1 | 0.68330 | 0.62741 | -8.18% |
| 拥堵 Macro-F1 | 0.49002 | 0.49002 | 0.00% |
| 异常停车 Macro-F1 | 0.48301 | 0.48301 | 0.00% |

起终点有效 GPS 由 52.78% 降至 36.62%，分母为 2,605。下一道路 Acc@1 增加 33.55 个百分点，目的地 Acc@1 和出行类型 Macro-F1 下降。起终点 HTP8 E 增加 37.32%，超过 3% 相对退化线。此处记录成都 1:2 与两个单任务对照，1:1、2:1 正在验证。

- 4090s 单臂比较 `artifacts/checks/stage4_chengdu_pilot10_joint_1_2_vs_single_task_val_seed42_20261202_attempt1.json`，SHA-256 `a5dd9039d319141b060746d4d2793bad91e68b2135c10089e78cca8d4a4b39c4`，Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`。使用正式比较模块的 `read_arm`、`match_arms`、`generation_vector`、`understanding_vectors` 与 `differences`，保留逐项结果。
- 1:2 原推理 3.5220 GPU 小时，SHA-256 `a2b56918fd070ff1a79d855dbd7a88bfd7519cf08b6d9ac1607231a06ee01e75`，Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。生成评分 SHA-256 `f1b3a6c7d2210fcfa8af81ed71b34d4ffd1f1c0ff7cb11636b6d5f21b82e2ff7`，理解评分 SHA-256 `b95b8c35cc5082fbe056f97936de9b8003207295e7d6f8e288eef93a456a9021`。确切输入路径见配对收据。
## 2026-12-02｜成都 Joint 1:1 给定路线任务验收

3090s GPU 1，Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`，seed 42。逐一核对冻结 prompt 的 trip ID、顺序、匹配状态和哈希，给定路线全部 2,605 条请求有独立输出。输入 527,680 token，生成 172,004 token，0 条触及生成上限，耗时约 0.5750 GPU 小时。该臂余下推理和七任务评分仍在进行，TEST 封存。

- `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/inference/stage4_chengdu_e3a_pilot10_joint_1_1_20261122_3090s_workflow_attempt1_val/given_route` 的批日志 SHA-256 `4c1b269dd449d72910629fbca2565edd926605df387f23e7ab26f68379c7f43e`，三个输出 SHA-256 依次为 `9a90cebb90a817bd7249f0c3a50a9c5e94cd291778ebb6746f9a6d70a7913d41`、`efa67f3966b48327323ca58f06a94c5c2c741bffc43217f847e09f7d50b94b56`、`cec451ae762d44680688f9a48fc372067073af4e6b6040a73e147619e7da8c98`。原始 VAL 包 SHA-256 `7299540a264cd2adaf19c21cdbd0f7e53321f3c5d81a9fadaa895c8d04e2ed56`。核验代码 Git `256d814e09debad814622a682942a1396a8860c5` 的 `audit_completed_route_task.py --task given_route`。

## 2026-12-02｜起终点 VAL 推理验收

3090s GPU 2，成都 Joint 2:1 的起终点任务完成冻结 VAL 全部 2,605 条请求，逐条核对 prompt 的 trip ID、顺序、匹配状态及哈希，三个输出分片与 163 批日志一致。共输入 265,710 token、生成 1,159,221 token，1,156 条触及生成上限（44.38%）。起终点任务推理耗时约 2.8822 GPU 小时。这是生成账目，解码有效率与 HTP8 由独立评分另行给出。其余理解任务继续运行，TEST 封存。

目录 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/inference/stage4_chengdu_e3a_pilot10_joint_2_1_20261122_3090s_workflow_attempt1_val/origin_destination`，Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`，seed 42。VAL prompt 包 SHA-256 `7299540a264cd2adaf19c21cdbd0f7e53321f3c5d81a9fadaa895c8d04e2ed56`，批日志 `bbeb491b3bc6937aef5e0cd053198914d383f19512aa74f11f4a187f6d02f802`。三个分片 SHA-256 依次为 `02c2cd1158a56f7ac9b15588b2cf4c2bdec28f0a29294546e1969df54d078b96`、`a18645ea0e60d6224f0de45b98b54fd3e6ee6144100ae89c01b8beedd374f925`、`e2f7062a42507d80cb38d1d5668bbf4f567f08aac08630e22dac634b0ae0e5c2`。

独立核验程序为 `audit_completed_route_task.py --task origin_destination`，Git `256d814e09debad814622a682942a1396a8860c5`。

## 2026-12-02｜成都 Joint 2:1 七任务推理完成

02:53:52 CST，3090s GPU 2 完成固定成都 VAL 七任务共 18,235 条请求，每项 2,605 条，耗时 3.52768 GPU 小时。逐一核对 28 份输出文件和配套 SFT 终验 SHA-256 `d4ee3c872b93d58c79da481250d947c3e9645a083d2b0eb717548ad854e65fd9`。原始推理清单 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/inference/stage4_chengdu_e3a_pilot10_joint_2_1_20261122_3090s_workflow_attempt1_val/run.json`，SHA-256 `f5b51a1b0f7dc43c53ee3353a55fcb368337fa79a6a158da602e8f88d9c656b6`，Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`，seed 42。原始预测已开始交接 4090s 的 CPU 生成和理解评分。TEST 封存。

## 2026-12-02｜成都 Joint 2:1 单臂配对结果

固定成都 seed 42 的 10% 原生整趟，VAL 2,605 条，每臂共 18,235 个请求。严格匹配训练任务包、适配器与代码证据、冻结 VAL 请求、词表和预算。生成与 G-only 比较，理解与 U-only 比较，共核验 117 份来源文件。

| 指标 | 单任务对照 | Joint 2:1 | 绝对或相对变化 |
| --- | ---: | ---: | ---: |
| 给定路线 HTP8 E | 0.081710 | 0.077506 | −5.15% |
| 起终点 HTP8 E | 0.175144 | 0.184614 | +5.41% |
| 起终点有效 GPS | 52.78% | 49.52% | −3.26 个百分点 |
| 目的地 Acc@1 | 12.40% | 9.14% | −3.26 个百分点 |
| 下一道路 Acc@1 | 31.17% | 64.76% | +33.59 个百分点 |
| 出行类型 Macro-F1 | 0.68330 | 0.51970 | −0.16360 |
| 拥堵 Macro-F1 | 0.49002 | 0.49002 | 0 |
| 异常停车 Macro-F1 | 0.48301 | 0.48301 | 0 |

2:1 的起终点 HTP8 E 比 G-only 高 5.41%，超过 3% 相对退化线。成都最终五臂比较还等默认 1:1 的推理与评分，TEST 封存。

- 4090s 配对文件 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage4_chengdu_pilot10_joint_2_1_vs_single_task_val_seed42_20261202_attempt1.json`，SHA-256 `01ec9b9993c48f86a98bd5c25d1b287555ee45b849ae3e88e7e36c9a22f8a4e1`，科研 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`。
- 正式生成评分 `artifacts/diagnostics/stage4_chengdu_e3a_pilot10_joint_2_1_20261122_3090s_workflow_attempt1_val_g_score/run.json`，SHA-256 `07410f20daa48a67c868b47b3256d3a8719c36c02011c43b6b0ec276f953e3d5`；理解评分 `artifacts/diagnostics/stage4_chengdu_e3a_pilot10_joint_2_1_20261122_3090s_workflow_attempt1_val_u_score.json`，SHA-256 `43861ce43b593529823aa8d02161904da5688f90f04840e21c506a6fad8d1393`。固定原始推理 SHA-256 `f5b51a1b0f7dc43c53ee3353a55fcb368337fa79a6a158da602e8f88d9c656b6`。
- 核验脚本 `audit_chengdu_joint_2_1_pair.py`，Git `ec28318f7156b8388d46cd74881ca3fb51cc1ef6`，脚本 SHA-256 `80a4e6eb00ca649ad42e620a0c11fe37e4340db877b9a28f4a78a3b5dc1e4869`。

## 2026-12-02｜成都 Joint 1:1 给定路线盲推文件核验

3090s GPU 1 的默认 1:1 适配器已完成给定路线阶段。CPU 复用正式评分器的逐行验证逻辑，逐条核对冻结 prompt 顺序、身份、token 数、生成终止位及解码文本，并核对独立批日志和三个输出分片的 SHA-256。总计 2,605 条 VAL、163 批、527,680 个输入 token、172,004 个输出 token。全部 2,605 条以 EOS 终止，未触及 768 token 上限。此次审计记录推理完整性，无模型调用或质量评分。完整七任务 VAL 与同城配对仍待下游任务结束，TEST 封存。

- 验证任务包 SHA-256 `7299540a264cd2adaf19c21cdbd0f7e53321f3c5d81a9fadaa895c8d04e2ed56`，训练终验 SHA-256 `9b4ca6cb627f1c411a0bf60419f726690173adace98a0b0927a1059d6f147c7e`，推理 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`，seed 42。
- 核验收据 `artifacts/checks/stage4_chengdu_joint_1_1_given_route_sealed_val_seed42_20261202_attempt1.json`。复现脚本 `scripts/audit_chengdu_joint_1_1_sealed_val_task.py`，在科学工作区以 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$val" given_route < "$script"` 执行，`$val` 为默认 Joint 1:1 的绝对推理目录，`$script` 为核验脚本路径。

## 2026-12-02｜成都 Joint 1:1 起终点生成盲推文件核验

起终点生成覆盖全部 2,605 条冻结 VAL、163 批。CPU 沿用给定路线核验脚本和正式逐行验证器，核对 prompt、顺序、生成 token、解码文本、批日志及三个分片的 SHA-256。265,710 个输入 token，1,256,926 个输出 token。1,283 条以 EOS 终止，1,322 条触及 768 token 上限，占 50.75%。汇总仍以全部请求为分母。此次只读核验的模型调用数和 GPU 小时均为 0，其余五项任务及正式质量评分待完成，TEST 封存。

- 验证任务包 SHA-256 `7299540a264cd2adaf19c21cdbd0f7e53321f3c5d81a9fadaa895c8d04e2ed56`，终验 SHA-256 `9b4ca6cb627f1c411a0bf60419f726690173adace98a0b0927a1059d6f147c7e`，推理提交 `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。
- 核验收据 `artifacts/checks/stage4_chengdu_joint_1_1_origin_destination_sealed_val_seed42_20261202_attempt1.json`。复现时使用 `scripts/audit_chengdu_joint_1_1_sealed_val_task.py`，将最后一个位置参数置为 `origin_destination`。

## 2026-12-02｜Joint 两城五臂配对完成

在固定 seed 42 的 10% 原生整趟 VAL 上，成都和 Porto 各完成 G-only、U-only、Joint 1:1、1:2、2:1。各臂使用同城相同的 2,605 或 2,422 条验证轨迹与七任务固定请求，生成以 G-only、理解以 U-only 为对照。各城五臂在同型号 GPU 推理，固定预留、提示、评分和分母一致，TEST 封存。

| 城市 | 生成:理解 | 给定路线 HTP8 E（相对变化） | 起终点 HTP8 E（相对变化） | 起终点覆盖（百分点） | 目的地 Acc@1（百分点） | 下一道路 Acc@1（百分点） | 出行类型 Macro-F1（百分点） |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 成都 | 1:1 | −6.95% | +9.16% | −10.06 | −2.19 | +34.31 | −22.05 |
| 成都 | 1:2 | −6.94% | +37.32% | −16.16 | −0.46 | +33.55 | −5.59 |
| 成都 | 2:1 | −5.15% | +5.41% | −3.26 | −3.26 | +33.59 | −16.36 |
| Porto | 1:1 | +12.37% | +9.44% | −9.58 | −3.84 | +12.39 | −8.61 |
| Porto | 1:2 | +5.05% | +49.62% | −13.25 | −2.81 | +12.01 | −3.92 |
| Porto | 2:1 | −1.68% | +7.60% | −9.45 | −5.37 | +10.62 | −40.20 |

两城三个 Joint 配比的起终点 HTP8 E 均相对增加超过 3%，因此未通过 H4 的联合退化门槛。六个配比均提高下一道路 Acc@1，目的地 Acc@1 和出行类型 Macro-F1 均下降，拥堵与异常停留 Macro-F1 在各城相同。完整评分清单保留每一项指标、代价和 3% 退化标记。

- 成都 配对清单 `artifacts/diagnostics/stage4_chengdu_e3a_pilot10_joint_comparison_seed42_20261122_workflow_attempt1.json`，SHA-256 `93d172847f8974fa2787d9adc3c355dcb88f92d68033d203d8bfbcb087ba6685`。
- Porto 配对清单 `artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_comparison_seed42_20261122_workflow_attempt1.json`，SHA-256 `d501a204c1afa7931f7ee12664c2747489081d884afe301b78709963abd7907a`。

评分提交 `85a0737c0c22d586d4474db9c61b0ed9d23996de`。独立复核 506 个文件、12 份去重预测清单、211,134 条预测。收据 `artifacts/reports/stage4_pilot10_joint_continuous_completion_audit_seed42_20261202_attempt1.json` 记录四份正式产物、命令及 SHA-256。
