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
