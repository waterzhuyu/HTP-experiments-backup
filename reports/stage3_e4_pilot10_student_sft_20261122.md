# E4 共同训练计划和学生工程入口

基线、蒸馏、蒸馏加弱标签共用同城固定的 E3-c 给定路线和 next-road 语言样本，按同一顺序和预算优化。三臂的 CPU 工程更新与当前代码的完整预检已全部通过。真实 GPU 学习与 VAL 指标待执行。

| 方法组成 | 实现 |
| --- | --- |
| 样本物理单元 | 完整给定路线 trip 或独立 prefix80 next-road 事件。两轮使用全部冻结的给定路线及全部有标签 next-road TRAIN。 |
| 视图和覆盖 | 给定路线 full-native。理解使用先截轨迹，再匹配路网，直接复用已核验的下一道路来源。VAL 任务保留完整请求分母和标签支持计数。 |
| 输入与单位 | 原 E3-c 共享词表和所有答复边界，含时长 token。给定路线道路槽位只在公开前缀内。 |
| 编码与下采样 | 原 E3-c RQ 与分段不变。学生辅助头读取最后一层 Qwen 因果隐藏态。教师为固定宽度 256 的 START 输出。 |
| Token 支持 | 教师与学生的出现次序严格对齐，零点道路保留。学生不使用真实 VAL 教师向量。 |
| 量化与码本 | 原 RQ 量化及静态道路原子，跨臂相同。 |
| 解码与输出锚点 | 当前工程无 GPS 解码。GPU 流程导出 E3-c 共用词表 adapter，辅助权重只在单独 checkpoint 留证。 |
| 初始化与冻结 | 正式 Qwen3 冻结 BF16 基座、FP32 LoRA、新增 token 行和实际臂的辅助头。工程为同一随机单层 32 维 Qwen，真实样本仅通过整数 ID 双射缩表。 |
| 重建与量化目标 | 答复及 EOS 交叉熵除以实际累积更新的语言监督 token 数。 |
| 新增损失 | 蒸馏权重 .1，按实际道路出现数聚合 1−cos。弱类型权重 .05，按实际弱标签 trip 数聚合均值池化后的 CE，只有弱臂可打开 TRAIN 标签。 |
| 数据与超参数 | 10% 整 trip，seed42/43 的两轮 torch.randperm 混合两个任务，保留尾批。有效 batch64，microbatch2，学习率 5e-4，5% warmup、线性衰减、LoRA r16 α32 dropout .05。工程每臂使用相同两条长路和两条 next-road，执行两次 CPU 更新并确认参数变化。 |
| 评估 | CPU 逐优化步核验共享顺序、预算、弱标签和教师访问边界。正式终态核验另检查优化器与每个检查点、最终 adapter 和最后一轮权重逐张量一致。E4 的 held-out 指标为 next-road 和给定路线 GPS 生成，排除行程类型。 |

| 城市 | 每轮给定路线 / next-road | 每轮监督 tokens | 每臂更新数 | 工程更新与全预检 |
| --- | --- | --- | --- | --- |
| Chengdu | 51,653 / 49,296 | 8,320,552 | 3,156 | 三臂均通过 |
| Porto | 51,377 / 50,079 | 12,208,160 | 3,172 | 三臂均通过 |

CPU 运行使用空 CUDA、OMP/OPENBLAS/MKL 单线程和 `nice -n 10`，SFT 验证额外设置 `TOKENIZERS_PARALLELISM=false`。两城工程答复 CE 在三臂精确相等，只有预期投影或弱头变化。终态核验尚无正式训练输入。

## chengdu

| 运行 | Git | 终态 SHA-256 |
| --- | --- | --- |
| `stage3_chengdu_e4_pilot10_train_packet_seed42_20261122_attempt1` | `c50d97743d9b3e67b78bd0c560e6e7bb447c4c5f` | `ba2af79883c74d4a0b89193acf1c64700aed1a448fb97ac9eab6075f60187ca8` |
| `stage3_chengdu_e4_pilot10_baseline_student_engineering_seed42_20261122_attempt1` | `1dcfca1527dbd3f4f7e4939eb75bbbd54cbf0170` | `724a5d37ac15f08c0c0e59140a202dc7e9b003253a5845cd6d915382b8b960f8` |
| `stage3_chengdu_e4_pilot10_distill_student_engineering_seed42_20261122_attempt1` | `1dcfca1527dbd3f4f7e4939eb75bbbd54cbf0170` | `d8e63d5c0fa823e473ef084131555cc796a5a45adc02ef59f9f520c356c3ee99` |
| `stage3_chengdu_e4_pilot10_distill_weak_student_engineering_seed42_20261122_attempt1` | `1dcfca1527dbd3f4f7e4939eb75bbbd54cbf0170` | `7f5552fbc28da79dc227af84201ac45aebcb7b1daaea6c1ae77316d057f86f92` |
| `stage3_chengdu_e4_pilot10_baseline_student_preflight_seed42_20261122_attempt1` | `c19ff3714682aa7b724078a9338b9ddabe3ef2c2` | `19110b915e15169342d78a3e83608e4999dbda22f3e01f8bfe0609dcc565e288` |
| `stage3_chengdu_e4_pilot10_distill_student_preflight_seed42_20261122_attempt1` | `c19ff3714682aa7b724078a9338b9ddabe3ef2c2` | `a09629cc98412be95deb4165211d853504a6e7fa9b282923af4e23a306f52cfe` |
| `stage3_chengdu_e4_pilot10_distill_weak_student_preflight_seed42_20261122_attempt1` | `c19ff3714682aa7b724078a9338b9ddabe3ef2c2` | `1b8a087194b74fc5d2c503ffa3a95c50b34464956bcb282fac52f8bc6d098eee` |

```bash
uv run --frozen python -m htp_reproduction.stage3_e4_pilot10_train_packet --city chengdu --aligned artifacts/stage3_tasks/stage3_chengdu_e4_pilot10_student_inputs_seed42_20261122_attempt1 --aligned-sha256 930567ea22a8e93b33a690152838baf9ce58e9611cfbb8b9603e60d4ae78a62e --output artifacts/stage3_tasks/stage3_chengdu_e4_pilot10_train_packet_seed42_20261122_attempt1
uv run --frozen python -m htp_reproduction.stage3_e4_pilot10_student_sft --mode engineering --arm baseline --packet artifacts/stage3_tasks/stage3_chengdu_e4_pilot10_train_packet_seed42_20261122_attempt1 --packet-sha256 ba2af79883c74d4a0b89193acf1c64700aed1a448fb97ac9eab6075f60187ca8 --output artifacts/checks/stage3_chengdu_e4_pilot10_baseline_student_engineering_seed42_20261122_attempt1
uv run --frozen python -m htp_reproduction.stage3_e4_pilot10_student_sft --mode engineering --arm distill --packet artifacts/stage3_tasks/stage3_chengdu_e4_pilot10_train_packet_seed42_20261122_attempt1 --packet-sha256 ba2af79883c74d4a0b89193acf1c64700aed1a448fb97ac9eab6075f60187ca8 --features artifacts/checks/stage3_chengdu_e4_start_pilot10_frozen_features_engineering_seed42_20261122_attempt1 --features-sha256 dd46cf60eeeb517a01215198c1816557796ff6b91e3c42bda716b2bd9c2f7218 --output artifacts/checks/stage3_chengdu_e4_pilot10_distill_student_engineering_seed42_20261122_attempt1
uv run --frozen python -m htp_reproduction.stage3_e4_pilot10_student_sft --mode engineering --arm distill_weak --packet artifacts/stage3_tasks/stage3_chengdu_e4_pilot10_train_packet_seed42_20261122_attempt1 --packet-sha256 ba2af79883c74d4a0b89193acf1c64700aed1a448fb97ac9eab6075f60187ca8 --features artifacts/checks/stage3_chengdu_e4_start_pilot10_frozen_features_engineering_seed42_20261122_attempt1 --features-sha256 dd46cf60eeeb517a01215198c1816557796ff6b91e3c42bda716b2bd9c2f7218 --output artifacts/checks/stage3_chengdu_e4_pilot10_distill_weak_student_engineering_seed42_20261122_attempt1
uv run --frozen python -m htp_reproduction.stage3_e4_pilot10_student_sft --mode preflight --arm baseline --packet artifacts/stage3_tasks/stage3_chengdu_e4_pilot10_train_packet_seed42_20261122_attempt1 --packet-sha256 ba2af79883c74d4a0b89193acf1c64700aed1a448fb97ac9eab6075f60187ca8 --output artifacts/checks/stage3_chengdu_e4_pilot10_baseline_student_preflight_seed42_20261122_attempt1
uv run --frozen python -m htp_reproduction.stage3_e4_pilot10_student_sft --mode preflight --arm distill --packet artifacts/stage3_tasks/stage3_chengdu_e4_pilot10_train_packet_seed42_20261122_attempt1 --packet-sha256 ba2af79883c74d4a0b89193acf1c64700aed1a448fb97ac9eab6075f60187ca8 --output artifacts/checks/stage3_chengdu_e4_pilot10_distill_student_preflight_seed42_20261122_attempt1
uv run --frozen python -m htp_reproduction.stage3_e4_pilot10_student_sft --mode preflight --arm distill_weak --packet artifacts/stage3_tasks/stage3_chengdu_e4_pilot10_train_packet_seed42_20261122_attempt1 --packet-sha256 ba2af79883c74d4a0b89193acf1c64700aed1a448fb97ac9eab6075f60187ca8 --output artifacts/checks/stage3_chengdu_e4_pilot10_distill_weak_student_preflight_seed42_20261122_attempt1
```

## porto

| 运行 | Git | 终态 SHA-256 |
| --- | --- | --- |
| `stage3_porto_e4_pilot10_train_packet_seed42_20261122_attempt1` | `c50d97743d9b3e67b78bd0c560e6e7bb447c4c5f` | `9abaa401acc6f165e8bf8bddc4136a93aeecb878e668296de1294a41c807746a` |
| `stage3_porto_e4_pilot10_baseline_student_engineering_seed42_20261122_attempt1` | `1dcfca1527dbd3f4f7e4939eb75bbbd54cbf0170` | `ffa81fa7a0be86683a841cbd118a394888192c239465d096b4f2a724290b07ff` |
| `stage3_porto_e4_pilot10_distill_student_engineering_seed42_20261122_attempt1` | `1dcfca1527dbd3f4f7e4939eb75bbbd54cbf0170` | `d699e35a86b90ac60b1a2ef5d09061a2b1f9dfedd6b956abb9228ef7bc2272a6` |
| `stage3_porto_e4_pilot10_distill_weak_student_engineering_seed42_20261122_attempt1` | `1dcfca1527dbd3f4f7e4939eb75bbbd54cbf0170` | `0b0256255278b332fd038e78bf60c62a781bb24156d7a5083c84ae2676aa099e` |
| `stage3_porto_e4_pilot10_baseline_student_preflight_seed42_20261122_attempt1` | `c19ff3714682aa7b724078a9338b9ddabe3ef2c2` | `9a0e664615865d9683fd80e7b5b5e3048437c2d1eb13e99f0859bf5401e7651b` |
| `stage3_porto_e4_pilot10_distill_student_preflight_seed42_20261122_attempt1` | `c19ff3714682aa7b724078a9338b9ddabe3ef2c2` | `31d32ba6ec8ce03d1d9fe14731c838aa632d7eee4efd0c2729ea071066431c15` |
| `stage3_porto_e4_pilot10_distill_weak_student_preflight_seed42_20261122_attempt1` | `c19ff3714682aa7b724078a9338b9ddabe3ef2c2` | `7e6819680bbb0fe9fb4cd6058ca09dfc8362ea16690bbe783cd5f9adf66ea86f` |

```bash
uv run --frozen python -m htp_reproduction.stage3_e4_pilot10_train_packet --city porto --aligned artifacts/stage3_tasks/stage3_porto_e4_pilot10_student_inputs_seed42_20261122_attempt1 --aligned-sha256 97635850c956a795e5a011984b507400c30b1d1cd44af1e982be9e9658133edc --output artifacts/stage3_tasks/stage3_porto_e4_pilot10_train_packet_seed42_20261122_attempt1
uv run --frozen python -m htp_reproduction.stage3_e4_pilot10_student_sft --mode engineering --arm baseline --packet artifacts/stage3_tasks/stage3_porto_e4_pilot10_train_packet_seed42_20261122_attempt1 --packet-sha256 9abaa401acc6f165e8bf8bddc4136a93aeecb878e668296de1294a41c807746a --output artifacts/checks/stage3_porto_e4_pilot10_baseline_student_engineering_seed42_20261122_attempt1
uv run --frozen python -m htp_reproduction.stage3_e4_pilot10_student_sft --mode engineering --arm distill --packet artifacts/stage3_tasks/stage3_porto_e4_pilot10_train_packet_seed42_20261122_attempt1 --packet-sha256 9abaa401acc6f165e8bf8bddc4136a93aeecb878e668296de1294a41c807746a --features artifacts/checks/stage3_porto_e4_start_pilot10_frozen_features_engineering_seed42_20261122_attempt1 --features-sha256 16ff84106a7753119da326dc8cd4994edec99d4679dd5da8eb612fc1a36608ba --output artifacts/checks/stage3_porto_e4_pilot10_distill_student_engineering_seed42_20261122_attempt1
uv run --frozen python -m htp_reproduction.stage3_e4_pilot10_student_sft --mode engineering --arm distill_weak --packet artifacts/stage3_tasks/stage3_porto_e4_pilot10_train_packet_seed42_20261122_attempt1 --packet-sha256 9abaa401acc6f165e8bf8bddc4136a93aeecb878e668296de1294a41c807746a --features artifacts/checks/stage3_porto_e4_start_pilot10_frozen_features_engineering_seed42_20261122_attempt1 --features-sha256 16ff84106a7753119da326dc8cd4994edec99d4679dd5da8eb612fc1a36608ba --output artifacts/checks/stage3_porto_e4_pilot10_distill_weak_student_engineering_seed42_20261122_attempt1
uv run --frozen python -m htp_reproduction.stage3_e4_pilot10_student_sft --mode preflight --arm baseline --packet artifacts/stage3_tasks/stage3_porto_e4_pilot10_train_packet_seed42_20261122_attempt1 --packet-sha256 9abaa401acc6f165e8bf8bddc4136a93aeecb878e668296de1294a41c807746a --output artifacts/checks/stage3_porto_e4_pilot10_baseline_student_preflight_seed42_20261122_attempt1
uv run --frozen python -m htp_reproduction.stage3_e4_pilot10_student_sft --mode preflight --arm distill --packet artifacts/stage3_tasks/stage3_porto_e4_pilot10_train_packet_seed42_20261122_attempt1 --packet-sha256 9abaa401acc6f165e8bf8bddc4136a93aeecb878e668296de1294a41c807746a --output artifacts/checks/stage3_porto_e4_pilot10_distill_student_preflight_seed42_20261122_attempt1
uv run --frozen python -m htp_reproduction.stage3_e4_pilot10_student_sft --mode preflight --arm distill_weak --packet artifacts/stage3_tasks/stage3_porto_e4_pilot10_train_packet_seed42_20261122_attempt1 --packet-sha256 9abaa401acc6f165e8bf8bddc4136a93aeecb878e668296de1294a41c807746a --output artifacts/checks/stage3_porto_e4_pilot10_distill_weak_student_preflight_seed42_20261122_attempt1
```

在权威工作区用 `scripts/run_e4_pilot10_20261122.sh` 启动正式教师或三臂学生。教师入口会接续全 TRAIN 冻结特征导出，学生入口会接续实际训练终态核验。

[成都记录](https://app.notion.com/p/41fc24a261be81a299aacf9f1351039f) · [Porto 记录](https://app.notion.com/p/41fc24a261be8154b5bcc4f1ebf670f6)
