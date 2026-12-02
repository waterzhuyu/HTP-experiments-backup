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

## 2026-12-01｜E3-a 四任务正式学生对照

检验 START 道路蒸馏和 TRAIN 弱标签能否在维持生成质量的前提下提升理解。按 seed 42 固定原生整趟 10%，成都 TRAIN 51,653／VAL 2,605，Porto TRAIN 51,377／VAL 2,422。继承原 TRAIN/VAL 车辆隔离，先选整趟再构造任务视图。每城三臂使用同一固定课表，两轮各臂合计 6,382 步。TEST 封存。

| 方法组成 | 纯语言基线 | START 蒸馏 | START 蒸馏＋弱标签 |
| --- | --- | --- | --- |
| 样本物理单元 | 给定路线及两个分类以原生整趟为单位，下一道路用整趟的前缀事件 | 同一旅程与任务包 | 同一旅程与任务包 |
| 视图与覆盖 | 下一道路先取原生前 floor(0.8N) 点，再单独地图匹配。给定路线、拥堵、异常停车用原生整趟 | 同一视图和轨迹 ID | 同一视图和轨迹 ID |
| 输入与单位 | 共同道路和 RQ 词表。经纬度按同城 MBR 归一化、原始时间为秒 | 额外使用按旅程和道路出现位置匹配的冻结 256 维 START 向量，只读 TRAIN | 教师向量及 TRAIN 出行类型标签 |
| 编码与下采样 | E3-a 全趟编码器三次 stride 2，ceil(N/8) 个 64 维潜码位置 | 同一冻结编码器 | 同一冻结编码器 |
| Token 支持 | 原三层长度位、原生点边界。学生用公开提示道路 token 的因果隐藏态 | 同一路段出现次序逐槽位监督，零点道路出现保留 | 同一对齐 |
| 量化与码本 | 冻结四阶 32/64/128/256，每阶 64 维，逐层量化残差 | 相同 RQ 与共同词表 | 相同 RQ 与共同词表 |
| 解码与锚点 | 以生成长度位和 tuple 数恢复点数，沿公开路线插值并叠加经纬度偏移。生成从相对 0 秒以成都 10 秒、Porto 15 秒固定节奏输出 | 同一冻结解码器 | 同一冻结解码器 |
| 初始化与冻结 | Qwen3-1.7B BF16 冻结骨干，训练 LoRA 和新增词行，辅助头冻结 | 同一骨干与策略，激活 seed 42 的无偏置 256 维线性投影，START 冻结 | 同一投影，并激活弱标签线性头 |
| 重建和量化损失 | Tokenizer 冻结。SFT 语言损失为答案及 EOS 的 CE 之和除以该步监督 token 数 | 相同 CE | 相同 CE |
| 附加损失与权重 | 蒸馏与弱标签权重均为 0 | 0.1 × 当前更新内对齐道路出现的平均 1−cos，教师向量停止梯度 | 0.1 × 蒸馏项，加 0.05 × 当前更新置入弱标签的 TRAIN trip 的 CE 均值，先平均公开道路槽位隐藏态 |
| 训练与超参 | 两轮 6,382 步，microbatch 2、累积 32、有效批 64。AdamW 5e−4，权重衰减 1e−4，β 0.9/0.999、ε 1e−8，裁剪 1，5% warmup 后线性衰减。LoRA r16/α32/dropout 0.05，math SDPA | 同一课表和优化器，训练激活投影 | 同一课表和优化器，训练激活投影和标签头 |
| 对齐和指标 | 冻结 trip IDs。给定路线、下一道路、拥堵、异常停车输出上限 768、1、8、8。下一道路和分类指标按固定标签掩码，生成报告覆盖和 HTP8 E | 同一四任务口径 | 同一四任务口径，类型标签限 TRAIN |

理解门槛为下一道路 Acc@1 与两项分类 macro-F1 的等权绝对增益均值达到 +1 个百分点。生成要求 HTP8 E 相对增加至多 5%，可解码覆盖相对降低至多 5%。联合判定要求三项全部通过。HTP8 E 取 T_Dist、S_Dist、Radius、PR_Dist 及 1−G_Den、1−G_Pat、1−R_Den、1−R_Pat 的平均。

| Porto 冻结 VAL 指标 | 纯语言基线 | START 蒸馏＋弱标签 |
| --- | ---: | ---: |
| 下一道路 Acc@1 | 71.40% | 71.91% |
| 拥堵 macro-F1 | 0.7241 | 0.7527 |
| 异常停车 macro-F1 | 0.4831 | 0.4895 |
| 给定路线 HTP8 E | 0.059822 | 0.064632 |
| 给定路线可解码率 | 100.00% | 100.00% |

Porto 两臂各有 2,422 个 VAL 请求、2,364 个下一道路标签，共用 6,382 步预算。弱蒸馏的理解均值提升 1.335 个百分点，覆盖门槛通过。HTP8 E 增加 8.04%，弱蒸馏对基线的联合门槛未通过。Porto 完整蒸馏仍在训练。

成都完整蒸馏已评分，有效标签数为下一道路 2,480、拥堵 2,605、异常停车 2,602。成都基线在训练，蒸馏＋弱标签等待空卡。正式配对在同城其余评分完成后计算。

### 复现与证据

4090s CPU Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`。按正式比较器的约束校验评分清单、独立指标、来源 Git 与 SHA，共核对 142 项证据。对 Porto 两份评分的 `metrics` 调用 `htp_reproduction.stage3_e4_pilot10_e3a_compare.metrics_pair`。配对核对公共 TRAIN/VAL、提示合同与标签掩码、训练课表和训练预算，并核对两臂学生 checkpoint 身份独立。

- porto baseline CPU 评分 `artifacts/diagnostics/stage3_porto_e4_pilot10_e3a_baseline_seed42_20261122_3090s_workflow_attempt1_val_independent_cpu_score_early/run.json`，SHA-256 `9696f8468adee66fdf492f5ac336f731faea55a3a5c1a4bfa4f733b443c3bf48`，运行 Git `eeb199a8dc58d551c6f021cbdb121b5945afdeb8`。

- porto distill_weak CPU 评分 `artifacts/diagnostics/stage3_porto_e4_pilot10_e3a_distill_weak_seed42_20261122_3090s_workflow_attempt1_val_independent_cpu_score/run.json`，SHA-256 `37262a43b964fcebce23cd9d89c252221ded93f0c26adfaaf555265d8408d749`，运行 Git `32d5f17e6763d7bddfebecb47407e4dc40d28bee`。

- chengdu distill CPU 评分 `artifacts/diagnostics/stage3_chengdu_e4_pilot10_e3a_distill_seed42_20261122_3090s_workflow_attempt1_val_independent_cpu_score_early/run.json`，SHA-256 `06c31cf96dbb6ff48c599e0d0246057a3f47d7c69d6018d5a1666e9fb02a00ec`，运行 Git `adb6684b86f7e510ecef8a420d42d781df1cf4de`。

Porto 两份评分的实际命令：

```sh
uv run --frozen python -m htp_reproduction.stage3_e4_pilot10_e3a_val --operation score --arm baseline --train-packet /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_tasks/stage3_porto_e4_pilot10_e3a_train_packet_seed42_20261122_attempt1 --train-packet-sha256 2501b2532f970ade9ccbc1b298dede18bf63caca7719eb446e7da47a52d2dc9a --val-packet /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage4_val_packets/stage4_porto_e3a_pilot10_val_prompts_seed42_20261122_attempt2 --val-packet-sha256 f5ba108ded6077143c4a2c942102885bbef305c012806e712810b3b7a24445f7 --predictions artifacts/inference/stage3_porto_e4_pilot10_e3a_baseline_seed42_20261122_3090s_workflow_attempt1_val --predictions-sha256 d59e8912692f23067868c89d4782ab275f3e8a8204e159182b26e4d6d743e5d6 --output artifacts/diagnostics/stage3_porto_e4_pilot10_e3a_baseline_seed42_20261122_3090s_workflow_attempt1_val_independent_cpu_score_early
uv run --frozen python -m htp_reproduction.stage3_e4_pilot10_e3a_val --operation score --arm distill_weak --train-packet /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_tasks/stage3_porto_e4_pilot10_e3a_train_packet_seed42_20261122_attempt1 --train-packet-sha256 2501b2532f970ade9ccbc1b298dede18bf63caca7719eb446e7da47a52d2dc9a --val-packet /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage4_val_packets/stage4_porto_e3a_pilot10_val_prompts_seed42_20261122_attempt2 --val-packet-sha256 f5ba108ded6077143c4a2c942102885bbef305c012806e712810b3b7a24445f7 --predictions artifacts/inference/stage3_porto_e4_pilot10_e3a_distill_weak_seed42_20261122_3090s_workflow_attempt1_val --predictions-sha256 6c2c03399c1d104d41032b364fdf2a4cff07d5cf6548562c69e1d122fe9d3072 --output artifacts/diagnostics/stage3_porto_e4_pilot10_e3a_distill_weak_seed42_20261122_3090s_workflow_attempt1_val_independent_cpu_score
```

[Notion E4 实验进度](https://app.notion.com/p/417c24a261be8123aed8ff7c1ed90582)

## 2026-12-02｜Porto 完整蒸馏第 5,000 步核验

4090s GPU 2 的 E4 完整 START 蒸馏已写入第 5,000 / 6,382 步状态。逐批核对冻结课表、任务曝光、监督 token 和对齐道路 occurrence。累计 319,986 次任务样本曝光、4,543,664 个语言监督 token、3,548,825 个对齐道路 occurrence，按监督 token 加权的语言 CE 为 0.867898。各步目标为语言 CE 加 0.1 倍蒸馏项，弱标签不开启。

- 主状态 SHA-256 `00611ca5879d47f10987fee067b2b5a0a5341de04abe5ffbcd795ea53b6bb845`，辅助状态 SHA-256 `db3b8c37f8767e4d48b29114f9781248806b389a4523a770373c57bfc8dc8f0d`。前 5,000 行步日志 SHA-256 `d0e5f4a567c998aa99e36e5b06a47cb44c60dcaa880921260ac93292c9079fff`。训练 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`，seed 42。
- 收据 `artifacts/checks/stage3_porto_e4_distill_checkpoint5000_seed42_20261202_attempt1.json`。核验脚本 `scripts/audit_porto_e4_distill_checkpoint5000.py`，在科学工作区以 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$fit" < "$script"` 执行，`$fit` 为正式学生目录。
- Porto 四项各 2,422 条 VAL 待训练终验。出行类型和 TEST 封存。

## 2026-12-02｜成都 E4 基线第 5,000 步核验

4090s GPU 0 成都基线已写入第 5,000 / 6,382 步检查点。逐批核对冻结课表、任务样本索引、监督 token 和道路位置计数，累计 319,973 次任务样本曝光、5,736,696 个语言监督 token、2,060,551 个道路位置。按语言 token 加权的训练 CE 为 1.021011，各步蒸馏与弱标签损失权重和实际项均为 0。

- 状态文件 SHA-256 `d1343b57e06915c060e2a71ea7fbad86eac24b510862e7306243cfbe1be61e0e`，辅助文件 SHA-256 `a96f9b76e644849ac1a02d9cb6123f39548658ecd2f41b378a0b72c77f404f81`；独立重算两份均一致。步日志前 5,000 行 SHA-256 `ed2edb250537f1c08e57add67be6489e9941cb7a5c48b85a041e03e4cc7851e4`。科学 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`，seed 42。
- 核验收据 `artifacts/checks/stage3_chengdu_e4_baseline_checkpoint5000_seed42_20261202_attempt1.json`，脚本 `scripts/audit_chengdu_e4_baseline_checkpoint5000.py`。从科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$fit" < "$script"`，`$fit` 为正式训练目录。
- 成都四任务各 2,605 条 VAL 待训练终验。出行类型和 TEST 封存。

## 2026-12-02｜3090s E4 备用验证加载核验

以已完成的 Porto 基线正式 fit 进行备用流程实测。在 3090s 上重新传输并按训练及终验证据核对 11 个适配器和词表文件及 2 份清单，再从私有 NVMe 以正式 E4 验证入口加载 Qwen 和适配器。CPU 复建冻结 VAL 的 2,422 条行程，四任务合计 9,688 个请求，核对 178 个来源文件。给定路线、下一道路、拥堵及异常停留的输出预算依次为 768、1、8、8 token。GPU 小时和模型生成调用均为 0。出行类型和 TEST 未进入验证。

- Porto 已完成基线 fit SHA-256 `1f341182d403bd0d3df645da24c9f7fe62b2c5f69d2bf23db52049f021b7c987`，独立终验 SHA-256 `9dc47aca7ed7d79ef3d6975276577f668b9c03a8c8418fa751cc0ff26a1d0015`。3090s 运行 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。
- 收据 `4090s:/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_e4_porto_baseline_private_val_reference_seed42_20261202_attempt1.json`，SHA-256 `19c5146a1eb26c7b2d62fbfec5944fffc676c767d505e3b9623b6d777723905c`。备用流程 Git `fb5c62b08ba74b82988201052d77c89033ffebf5`，执行命令 `python3 -B -u prepare_e4_backup_val.py porto-reference`，私有目录 `/home/guozuyu/htp-private-e4-val-20261202.C9Ks2yFI`。
- 三个待验证分支接上终验监听，成都基线、成都弱蒸馏、Porto 完整蒸馏分别等待 4090s 的 launcher `1295413/1267618478`、`2641227/1271863805`、`1295720/1267618557`。启动日志成功退出且 6,382 步适配器通过独立终验后，监听器在 3090s 准备各自专用适配器并执行 CPU 加载检查。监听 Git `e3a6230e6b59748d11666a84d3d8f0f54ca11988`，命令 `python3 -B -u watch_e4_backup_preparation.py <workpoint>`。当前正式 GPU 验证仍由原 4090s 调度接续。

## 2026-12-02｜E4 验证队列接入 3090s

在三个 4090s 训练 launcher 仍存活且两台机器均无同名 VAL 产物时接续观察。旧本地进程 38446 交接给本地进程 2092。新进程持有同一调度锁，原 4090s 训练 launcher、CUDA 进程与起始 tick 保持一致，分别继续至成都基线 5,111，成都弱蒸馏 2,286，Porto 完整蒸馏 5,350 步。

- 接续 Git `7082ec838b15dcdd65dbb2c9f05e4a658fd1a283`。命令 `python3 -B -u follow_e4_terminal_validation.py --dispatch`，工作目录为本机 `~/Library/Logs/Codex/trajectory-tokenizer/20261201-e4-recovery-verified-uy0mq6bt`，日志 `dispatch_dual_host.log`。复用的 E4 评分和调度入口来自本仓库 `dd4457a81122be5859ee00c9901bcd9f96e900ef:scripts/watch_stage3_e4_e3a_pilot10.py`，SHA-256 `43d1e691bb161eafb424a8a40e72de5cd9c02e634599a47c5986b2d150701fcb`。
- 各臂训练独立终验后优先使用 4090s 空卡。3090s 需要同一适配器的独立终验、备用 CPU 加载收据和 GPU 锁，候补推理结果会按四任务协议传回 4090s 后独立评分。调度分支已用模拟卡位验证，覆盖三臂接续、4090s 优先、3090s 未就绪退回队列及两城评分回调。两机尚无可用 GPU，正式推理仍待各臂训练结束。冻结 VAL 不含出行类型，TEST 封存。

### Porto E4 完整蒸馏第 5,500 步检查点

4090s GPU 2 完成并保存第 5,500 / 6,382 步。CPU 逐步重建冻结课表和 START 对齐，核对 351,986 次任务样本曝光、4,996,694 个答案 token、3,903,275 次道路位置对齐。训练 loss 每步满足答案交叉熵加 0.1 倍蒸馏损失，弱监督项为 0。按答案 token 加权的训练交叉熵 0.843146。485,629,213 字节主状态及 2,124,046 字节辅助状态均与清单一致。正式训练继续，四任务冻结 VAL 等待训练终验。出行类型及 TEST 封存。

- 路径 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage3_porto_e4_pilot10_e3a_distill_seed42_20261122_4090s_workflow_attempt3_student/checkpoints/update_005500`。主状态 SHA-256 `12d5e828d3fa72bb09462ae841f1376b925b2b8c198a80bc296548366a60478e`，辅助状态 SHA-256 `50e8d2cadbf60effc69fd50160b9fbc3a50903bfa01c6c464eb11b6d7c078c12`。训练 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`。
- 前 5,500 步日志 SHA-256 `fda7a512dfda161aa3c511db52e50090321ada04dea56292e581940fcd5a3765`，复现脚本 `scripts/audit_porto_e4_distill_checkpoint5500.py`。从 4090s 科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$fit" < "$script"`。核验 GPU 小时和模型验证调用均为 0。
- 核验收据 `artifacts/checks/stage3_porto_e4_distill_checkpoint5500_seed42_20261202_attempt1.json`，SHA-256 `5df8db5e6d4f11760586fd66d02638f65b5d86b8afb4433040dc659b87a670f0`。

### 成都弱监督第 2,500 步检查点和三臂同序训练

4090s GPU 6 的弱监督正式训练达第 2,500 / 6,382 步。逐步重建冻结 TRAIN 采样及标签可用范围。40,455 次弱监督均发生于 TRAIN 给定路线样本，对齐到同一 51,653 条训练轨迹索引；每步损失为答案交叉熵、0.1 倍 START 蒸馏与 0.05 倍弱监督损失之和。主状态与辅助状态 SHA-256 已实测核对。弱监督训练继续，出行类型不进入 VAL，TEST 封存。

三臂首 2,500 步使用相同种子、训练代码、共享基座、课表、超参数和 2,875,894 个答案 token，覆盖 160,000 次任务样本访问。仅蒸馏的完整日志由独立训练终验签名。按答案 token 加权的同序 TRAIN 交叉熵如下。

| 训练分支 | 实际训练主机 | 答案 token 加权交叉熵 |
| --- | --- | --- |
| 基线 | 4090s | 1.268098 |
| START 完整蒸馏 | 3090s | 1.252831 |
| START 蒸馏和弱监督 | 4090s | 1.253420 |

四任务冻结 VAL 需在各臂通过终验后独立推理和配对评分。本次审计为 CPU，验证模型调用与 GPU 小时均为 0。

- 弱监督第 2,500 步主状态 SHA-256 `5dd2c44e36f39e414cdd8869da8e25c7303b7e1828e273fb515b35585f8998e8`，辅助状态 SHA-256 `69beb25cdbb8c38b37f0a3ef03d36d72370c5cfe640eb986b30dcda4dbf259ff`。训练 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`。
- 复现脚本 `scripts/audit_chengdu_e4_distill_weak_checkpoint.py` 和 `scripts/audit_chengdu_e4_matched_train_prefix.py`。各自从科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$fit" 2500 < "$checkpoint_script"` 与 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$fit" "$arm" 2500 < "$match_script"`。各臂训练输出、日志前缀和输入哈希记录在收据中。
- 核验收据 `artifacts/checks/stage3_chengdu_e4_matched_training_checkpoint2500_seed42_20261202_attempt1.json`，SHA-256 `091b77decd17bef95062857e60d80910f1f04282e94c9e02d72159944da9dec4`。

### 成都 E4 基线第 5,500 步检查点

4090s GPU 0 正式第 5,500 / 6,382 步检查点通过。逐步匹配冻结 task 课表、351,973 次任务行程曝光、6,322,030 个答案 token 和 2,270,598 道路位置。蒸馏与弱监督损失均为 0。按答案 token 加权训练交叉熵 0.992360。主状态、辅助状态 SHA-256 均与清单一致。继续正式训练，四任务 VAL 待独立终验。出行类型与 TEST 封存。

- 检查点 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage3_chengdu_e4_pilot10_e3a_baseline_seed42_20261122_4090s_workflow_attempt3_student/checkpoints/update_005500`。主状态 SHA-256 `a25a93daa596fa111de40bdb792800ac2182251d80a7a15c8509bffd6a0ce201`，辅助状态 SHA-256 `a96f9b76e644849ac1a02d9cb6123f39548658ecd2f41b378a0b72c77f404f81`。训练 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`，日志前缀 SHA-256 `ec11253e45693dcd13405d8a912c39e376c1e1f532564b8cb09907295b87ca96`。复现脚本 `scripts/audit_chengdu_e4_baseline_checkpoint5500.py`。

- 在对应科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$fit" < "$script"`。
- 核验收据 `artifacts/checks/stage3_chengdu_e4_baseline_checkpoint5500_seed42_20261202_attempt1.json`，SHA-256 `239e938658d5a8a974738930f6c965caff6609d23a9064db30a4396a048cf8a0`。

### Porto E4 完整蒸馏第 6,000 步检查点

4090s GPU 2 正式完成 6,000 / 6,382 步。重建冻结课表核对 383,986 次任务行程曝光、5,451,292 个答案 token、4,258,337 次道路位置对齐。每步 loss 为答案交叉熵加 0.1 倍 START 蒸馏项，弱监督为 0。按答案 token 加权的训练交叉熵 0.821395。主状态 485,629,213 字节，辅助状态 2,124,046 字节，两者 SHA-256 均匹配。仍在完成余下 382 步，四任务冻结 VAL 待终验，出行类型与 TEST 封存。

- 检查点 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage3_porto_e4_pilot10_e3a_distill_seed42_20261122_4090s_workflow_attempt3_student/checkpoints/update_006000`。主状态 SHA-256 `8e00864577eaf8628e0dd18356b5213c90f78b639b86f8adb5931bdd2cf00517`，辅助状态 SHA-256 `f1b633a08669536de3e15702835e075c46f24ba0faa09b966ab5e5d26de8a26b`，步账本前缀 SHA-256 `3db8163bd39955ab16691b52d4f0186491f06d4b7c0b9e11e0fd7bb2fd635807`。
- 从 4090s 科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$fit" < "$script"`，脚本 `scripts/audit_porto_e4_distill_checkpoint6000.py`。
- 核验收据 `artifacts/checks/stage3_porto_e4_distill_checkpoint6000_seed42_20261202_attempt1.json`，SHA-256 `c2af906b317564ea30486fa7817a681f2fb994e8e4fe9fe3affa0f59e02f793c`。

### 成都 E4 弱监督第 3,000 步检查点

4090s GPU 6 完成第 3,000 / 6,382 步。逐步重建冻结 TRAIN 课表，核对 192,000 次样本曝光、3,447,062 个答案 token、1,238,529 次道路位置对齐及 48,587 次弱监督样本。弱监督全部来自冻结 TRAIN 的给定路线输入对应标签。逐步损失与 0.1 倍 START 蒸馏和 0.05 倍弱监督权重匹配。按答案 token 加权训练交叉熵 1.184071，主状态、辅助状态 SHA-256 与清单匹配。首轮继续，四任务 VAL 待训练终验，出行类型与 TEST 封存。

- 路径 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage3_chengdu_e4_pilot10_e3a_distill_weak_seed42_20261122_4090s_workflow_attempt78_student/checkpoints/update_003000`，主状态 SHA-256 `ce8c64518140f23b2427cac62ffb8916951c4ee3710d1333497b341fcd5fb6ad`，辅助状态 SHA-256 `62eef30a9fc4315d634668d7ce3dd22735f9b8482f386c7c7e828437344f59f9`，前 3,000 步日志 SHA-256 `458b73dafd32988a4aa6d4430017b1ae571ed7224e40cf9732264a4b3c82ebcf`。
- 从 4090s 科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$fit" 3000 < "$script"`，脚本 `scripts/audit_chengdu_e4_distill_weak_checkpoint.py`。
- 核验收据 `artifacts/checks/stage3_chengdu_e4_distill_weak_checkpoint3000_seed42_20261202_attempt1.json`，SHA-256 `3c4c0ade6580ab7d74d63ad2d90bb539210fb26f971329eb3f9c3935d89bbe58`。

## 2026-12-02｜成都基线及 Porto START 蒸馏训练终验

两臂在 4090s 完成冻结原生 TRAIN 的两轮四任务 SFT。科学 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`，seed 42。以 `CUDA_VISIBLE_DEVICES='' uv run --frozen python -m htp_reproduction.verify_stage3_e4_pilot10_e3a_sft --run "$fit" --run-sha256 "$sha" --output "$receipt"` 独立终验，CPU GPU 小时为 0。正式四任务 VAL 分别为 2,605 和 2,422 条，等待同城配对评分。类别弱标记只用于已定义弱标签臂 TRAIN，TEST 封存。

| 实验臂 | GPU | 优化步 | 两轮监督 token | 训练 GPU 小时 | 训练清单 SHA-256 | 独立终验 SHA-256 |
| --- | --- | --- | --- | --- | --- | --- |
| 成都基线 | 0 | 6,382 | 7,326,216 | 25.958234 | `af8dc485b428ebb7e43a244d40bd1b9e71d91e89ce176558a813e8df5d211423` | `d8d0edb7bff93a0cb7a2fd81b48e7654bc0f0b302f18843a9f206d9c3fdd9870` |
| Porto START 完整蒸馏 | 2 | 6,382 | 5,800,172 | 24.809491 | `36f5e96b57f26f89a2cf654f9695b98dc691056059d3e65a8fc0a4108e8a4d4a` | `aa2eccd33250c34332ee54c9c7e7db222886d2e6eefe7ecf3206368f0a3d3d63` |

- 成都 fit `artifacts/runs/chengdu/stage3_chengdu_e4_pilot10_e3a_baseline_seed42_20261122_4090s_workflow_attempt3_student`，终验 `artifacts/checks/stage3_chengdu_e4_pilot10_e3a_baseline_seed42_20261122_4090s_workflow_attempt3_student_terminal.json`。
- Porto fit `artifacts/runs/porto/stage3_porto_e4_pilot10_e3a_distill_seed42_20261122_4090s_workflow_attempt3_student`，终验 `artifacts/checks/stage3_porto_e4_pilot10_e3a_distill_seed42_20261122_4090s_workflow_attempt3_student_terminal.json`。

### Porto START 完整蒸馏通过 3090s 验证加载

通过第 3 次 4090s 运行的原适配器，在 3090s CPU 上核验 178 个源文件、2,422 条同城冻结 VAL、四项任务共 9,688 个请求。出行类型未进入 VAL。正式模型调用与 GPU 小时均为 0。TEST 封存。

- 3090s 收据 `/home/guozuyu/htp-private-e4-val-20261202.jPPSVQnY/ready.json`，SHA-256 `f99f4e2edb61a9b2069bc48d1c4919fcfe36cb22c4a83629f8537a27f1996f10`。
- 源训练/终验科学 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`，3090s 评估 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。资格核验以 `python3 -B -u watch_e4_backup_preparation.py porto-distill` 接原训练终验，工具 Git `7082ec8`。

### 成都基线通过 3090s 验证加载

成都基线第 3 次独立终验适配器通过正式入口在 3090s CPU 的核验。固定成都 2,605 条、四项任务共 10,420 个请求。校验 178 个来源文件，验证模型调用和 GPU 小时均为 0，出行类型不评估，TEST 封存。原基线训练结果、验证预检与配对预算相同。

- 准备程序 `python3 -B -u watch_e4_backup_preparation.py chengdu-baseline`，Git `090c5de821a6685fa534e6dfade86bc8f53f9c85`。上一传输超时后，将已签名的 432,875,520 字节适配器归档分成独立下载和上传，收件端重新核验每个 SHA-256。验证源文件依旧由正式终验绑定。
- 3090s 收据 `/home/guozuyu/htp-private-e4-val-20261202.f9eQ2tdh/ready.json`，SHA-256 `a6286948a6d3d9c546a6843fc0c505c122697206d4f05fe790dce8bcdb606961`。传输计划 SHA-256 `cb27e8a4a257cae1094e68faba99787215dd6b7c70b08e4657f6f5cef93ea70b`。已交给现有双机空卡队列。

### 成都 START＋弱标签第 4,500 步核验

4090s GPU 6 的第 78 次正式 E4 弱标签蒸馏，核验前 4,500 / 6,382 步。每步重建 seed 42 冻结四任务 TRAIN 课表、任务行程 SHA-256、道路 occurrence 对齐及辅助标签输入。跨轮重置内部索引，累计 287,973 次任务行程曝光、5,164,268 个答案 token、1,854,321 个道路对齐位置与 72,773 次弱头 TRAIN 参与。逐步核对总损失等于答案 CE 加 0.1×START 蒸馏项与 0.05×弱标签项。逐答案 token 加权 CE 1.042383。道路加权蒸馏项 0.182126，按弱头访问数加权 CE 0.477125。验证只做四任务，出行类型未用于验证。CPU 核验正式模型调用和 GPU 小时为 0，TEST 封存。

- 主状态 1,197,532,253 字节，SHA-256 `4fa79649725cff838f63f3345f2425c44bf3eaa86bd0e0440b2ba7787330be17`，辅助状态 SHA-256 `fdbc7bfc1acfaec522882fad5d93c0d2ed2a739d842dc5fbe789fbdabeb7d237`。与正式检查点及活动清单匹配。
- 核验收据 `artifacts/checks/stage3_chengdu_e4_distill_weak_checkpoint4500_seed42_20261202_attempt1.json`，SHA-256 `5c13835f8c64036df72de7bb0c073063a1f43f862b0659fde2d2a04fe66f8084`，前 4,500 行日志 SHA-256 `3758d9e960b413d51c1fe83b3edc858ba77ae6a2c2f6d3c555015fc65c026fb9`。
- 从 4090s 科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$fit" 4500 < audit_chengdu_e4_distill_weak_checkpoint.py`，`$fit` 为第 78 次正式训练目录。核验代码 Git `51d44ee83d76aa729462ecc3cf938fbece49d652`，科学 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`。正式训练继续。

### 成都 START＋弱标签第 5,000 步核验

4090s GPU 6 的 E4 弱标签蒸馏通过前 5,000 / 6,382 步核验。冻结的成都原生整趟 10% TRAIN 为 51,653 条，seed 42。逐步重建四项任务日程、任务行程哈希和道路 occurrence 对齐，累计 319,973 次任务样本曝光、5,736,696 个答案 token、2,060,551 个道路对齐位置、80,939 次 TRAIN 弱头参与。逐步匹配总损失为答案 CE 加 0.1×START 蒸馏和 0.05×弱标签损失。逐 token 加权答案 CE 1.010045，按道路对齐数加权蒸馏损失 0.175293，按弱头访问数加权弱标签 CE 0.469261。训练继续，2,605 条冻结 VAL 等待正式四任务评分，出行类型只以弱标记进入 TRAIN 辅助头，TEST 封存。CPU 核验使用 0 GPU 小时、0 次 VAL 模型调用。

- 成都 fit `artifacts/runs/chengdu/stage3_chengdu_e4_pilot10_e3a_distill_weak_seed42_20261122_4090s_workflow_attempt78_student`，检查点 `checkpoints/update_005000`。主状态 1,197,532,253 字节，SHA-256 `428cd431c9e98ccb949230a2604bb245799b5f91226f4bacda900443db82c207`，辅助状态 SHA-256 `6e3c3645087f6015947c7cfe2ec82e2d22759bc669088627d806cc50eb3b7ffe`。前 5,000 行日志 SHA-256 `a9fb507cae967415b7df04dea75e43ab7d6e34bcedd6ec84ae8c8be44d5a42c0`。
- 收据 `artifacts/checks/stage3_chengdu_e4_distill_weak_checkpoint5000_seed42_20261202_attempt1.json`，SHA-256 `3d10cf858fc16d06fb112c29e6ca2d11519bd5872bf086e5000ea38a22348198`。
- 从 4090s 科学工作区运行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$fit" 5000 < audit_chengdu_e4_distill_weak_checkpoint.py`。核验脚本 Git `51d44ee83d76aa729462ecc3cf938fbece49d652`，科学 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`。TRAIN 包、START 特征清单和 TRAIN 弱标签的 SHA-256 列于收据。

### Porto START 完整蒸馏启动 3090s 四任务 VAL

北京时间 2026-12-02 17:02:47 启动 3090s GPU 2，原训练与终验不变。PID 1425274 实际持卡并写入给定路线批日志。固定 Porto 原生整趟 10% TRAIN 51,377、VAL 2,422，seed 42。验证四任务为给定路线、下一道路、拥堵和异常停车，每项 2,422 请求，共 9,688。类型不进入 E4 验证，TEST 封存。启动绑定 GPU 后正常返回首批日志，完整覆盖和正式分数待验证结束。

- 训练清单 SHA-256 `36f5e96b57f26f89a2cf654f9695b98dc691056059d3e65a8fc0a4108e8a4d4a`，独立训练终验 SHA-256 `aa2eccd33250c34332ee54c9c7e7db222886d2e6eefe7ecf3206368f0a3d3d63`，VAL 提示包 SHA-256 `f5ba108ded6077143c4a2c942102885bbef305c012806e712810b3b7a24445f7`，VAL 预检 SHA-256 `2ba60c0c0cfefad11548f2f315ecd3d590883712e5e3e426a71b5d34eb63ebab`。
- 在 3090s 科学工作区运行 `bash /home/guozuyu/htp-private-e4-val-20261202.jPPSVQnY/run_e4_private_val.sh infer /home/guozuyu/htp-private-e4-val-20261202.jPPSVQnY 2 artifacts/inference/stage3_porto_e4_pilot10_e3a_distill_seed42_20261122_4090s_workflow_attempt3_inference001_val 7dca0730d85dea0b1fde8ee6a11b7b267a3266c39e2cdbfeb98f696b1218f512`。子命令为 `uv run --frozen python -m htp_reproduction.stage3_e4_pilot10_e3a_val --operation infer`，实际全部参数保存在输出 `run.json` 的 `command`。验证科学 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。
- 启动器 `1425127/1279086142`，日志 `artifacts/logs/stage3_porto_e4_pilot10_e3a_distill_seed42_20261122_4090s_workflow_attempt3_inference001_val.launcher.NPxUpWpY.log`。

## 2026-12-02｜Porto E4 三臂四任务 VAL 完成

Porto 原生整趟 10% TRAIN 51,377、VAL 2,422，seed 42。三臂均训练 2 轮、6,382 步、5,800,172 个答案监督 token，共用任务课表（SHA-256 `3c71cdf046238b691629da20ab18b7712c0cba14e4134413ffbc2d3fb8766957`）和固定评估预算。三份运行清单列出的 86 个训练源文件哈希逐一一致。目标为按监督 token 计的答案 CE，START 蒸馏权重依次为 0、0.1、0.1，弱标签头权重依次为 0、0、0.05。四任务各 2,422 个验证请求，三臂每臂 9,688 个。下一道路准确率的分母为含后续道路标签的 2,364 条，拥堵和异常停车均有 2,422 条标注。出行类型只进入弱标签臂 TRAIN 辅助头，TEST 封存。

| 指标 | 无语义基线 | START 蒸馏 | START 蒸馏＋弱标签 |
| --- | --- | --- | --- |
| 下一道路 Acc@1 | 71.40% | 72.12% | 71.91% |
| 拥堵 macro-F1 | 0.724105 | 0.739415 | 0.752699 |
| 异常停车 macro-F1 | 0.483141 | 0.483252 | 0.489534 |
| 给定路线 HTP8 E | 0.059822 | 0.066235 | 0.064632 |
| 给定路线可解码覆盖 | 100.00% | 100.00% | 100.00% |
| 给定路线 PR Wasserstein（m） | 4.041883 | 4.072831 | 4.040652 |

| 配对 | 理解均值变化（百分点） | HTP8 E 相对变化 | 通过联合门槛 |
| --- | --- | --- | --- |
| START 蒸馏 vs 基线 | +0.754 | +10.719% | 否 |
| START 蒸馏＋弱标签 vs 基线 | +1.335 | +8.039% | 否 |
| START 蒸馏＋弱标签 vs START 蒸馏 | +0.582 | -2.420% | 否 |

预设联合门槛要求理解三项均值至少提高 1 个百分点，给定路线 HTP8 E 相对增加及可解码覆盖相对下降均至多 5%。Porto 的三个配对均未通过联合门槛。相对基线，START＋弱标签达到理解门槛，HTP8 E 增幅为 8.04%。相对只蒸馏，加入弱标签降低 HTP8 E 2.42%，理解均值增加 0.582 个百分点。 该结论限 Porto 冻结验证，成都仍在进行。

| 成本 | 无语义基线 | START 蒸馏 | START 蒸馏＋弱标签 |
| --- | --- | --- | --- |
| 训练 GPU 型号 | RTX 3090 | RTX 4090 | RTX 3090 |
| 训练 GPU 小时 | 23.227006 | 24.809491 | 24.134272 |
| RTX 3090 验证推理 GPU 小时 | 0.333555 | 0.326416 | 0.336864 |

Porto START 蒸馏原 4090s 模型在 3090s GPU 2 完成验证，结束时间 17:23:07 CST。4090s 独立核验三个预测与分数的 SHA-256，并按预设门槛完成比较，评分和比较 GPU 小时均为 0。训练 Git 分别为 `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`、`85a0737c0c22d586d4474db9c61b0ed9d23996de` 和 `fc08b02a5531d1cc8c2de3baa9bfb3898c9aea00`，三臂推理 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。

| 实验臂 | 原预测清单 SHA-256 | 独立评分 SHA-256 | 训练终验 SHA-256 |
| --- | --- | --- | --- |
| baseline | `d59e8912692f23067868c89d4782ab275f3e8a8204e159182b26e4d6d743e5d6` | `9696f8468adee66fdf492f5ac336f731faea55a3a5c1a4bfa4f733b443c3bf48` | `9dc47aca7ed7d79ef3d6975276577f668b9c03a8c8418fa751cc0ff26a1d0015` |
| distill | `79be3850c3aa4c3ade5b792ad6abdc45350bc743df791ce329c579e3c09e3fc4` | `110291a6fea35e78d5de321b332a4fcd797d1889ad4582bef076d7870351d0e3` | `aa2eccd33250c34332ee54c9c7e7db222886d2e6eefe7ecf3206368f0a3d3d63` |
| distill_weak | `6c2c03399c1d104d41032b364fdf2a4cff07d5cf6548562c69e1d122fe9d3072` | `37262a43b964fcebce23cd9d89c252221ded93f0c26adfaaf555265d8408d749` | `efc31815d30e760bee023bf7944ae895b9621b7fdc0ad20f32df63c97764cbc4` |

- 三臂比较 `4090s:artifacts/diagnostics/stage3_porto_e4_pilot10_e3a_comparison_seed42_20261122_workflow_attempt1.json`，SHA-256 `6e1ecf917fb34a909cdf1f78a6ca8c7a14f72e8294effdfe9dd0c1bc24e82a78`。实际 CPU 比较由 `uv run --frozen python -m htp_reproduction.stage3_e4_pilot10_e3a_compare` 执行，完整命令和来源在 `command` 和 `source_sha256`。
- START 独立评分 `4090s:artifacts/diagnostics/stage3_porto_e4_pilot10_e3a_distill_seed42_20261122_4090s_workflow_attempt3_inference001_val_independent_cpu_score/run.json`，对应指标文件 SHA-256 `788e336465ca72e7e301023f1303c15decca0605faf8269dd87d06da9f2effc6`，评分科学 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`。原预测 `3090s:artifacts/inference/stage3_porto_e4_pilot10_e3a_distill_seed42_20261122_4090s_workflow_attempt3_inference001_val/run.json`。

### 成都基线启动四任务 VAL

成都基线的独立终验和双机预检通过，17:26:41 CST 开始 3090s GPU 2 验证。实际进程 1474718 占卡并持续写入给定路线日志。固定 10% 原生整趟、seed 42，成都 TRAIN 51,653、VAL 2,605，四任务各 2,605 个请求，共 10,420。类型不评估，TEST 封存。

- 在 3090s 科学工作区执行 `bash /home/guozuyu/htp-private-e4-val-20261202.f9eQ2tdh/run_e4_private_val.sh infer /home/guozuyu/htp-private-e4-val-20261202.f9eQ2tdh 2 artifacts/inference/stage3_chengdu_e4_pilot10_e3a_baseline_seed42_20261122_4090s_workflow_attempt3_inference001_val cb27e8a4a257cae1094e68faba99787215dd6b7c70b08e4657f6f5cef93ea70b`，完整子命令保存在输出 `run.json`。
- 启动器 `1474555/1279229349`，推理 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。原训练终验 SHA-256 `d8d0edb7bff93a0cb7a2fd81b48e7654bc0f0b302f18843a9f206d9c3fdd9870`，VAL 提示包 SHA-256 `7299540a264cd2adaf19c21cdbd0f7e53321f3c5d81a9fadaa895c8d04e2ed56`，VAL 预检 SHA-256 `76f6a4c10f5d9894c317c6acfab47b3c93c2930a06b312fac063b6739c03e9ba`。

### 2026-12-02｜成都基线完成四任务预测并认证传输

3090s GPU 2 于 18:04:50 CST 完成给定路线、下一道路、拥堵、异常停车各 2,605 个请求，合计 10,420 个独立任务请求。实际推理 0.606191 GPU 小时。原生整趟 10% 冻结 VAL、seed 42，出行类型未评估，TEST 封存。

- 原预测 `3090s:artifacts/inference/stage3_chengdu_e4_pilot10_e3a_baseline_seed42_20261122_4090s_workflow_attempt3_inference001_val/run.json`，SHA-256 `ad70ee07bf9a18c1d9737b0769a23a6a2602dc7281286674c6985bd8e66ec98e`，原训练终验、预检、完整执行命令见原清单。
- 执行 `transfer_stage2_portable_val.py --protocol e4-e3a --inference-run "$inference"`（脚本 SHA-256 `271a99d02cefb93e20424a66730f08326a2ac2201dfada8964dcd48bbfd151a2`），逐项认证 19 个文件及 2 个共享来源。4090s 接收的原预测清单 SHA-256 与 3090s 一致。待成都弱标签臂完成后，按同一协议独立评分并运行三臂比较。

### 2026-12-02｜成都基线与 START 蒸馏两臂配对

两臂共享成都原生整趟 10% TRAIN 51,653 条、固定 VAL 2,605 条和 seed 42。目标从共用答案 CE 增加权重 0.1 的 START 道路蒸馏，两个臂的弱标签权重均为 0。两臂均训练两轮、6,382 步、7,326,216 个答案监督 token，训练源文件 SHA-256 映射一致，课表 SHA-256 `b64b6188fc00bd146c98e3e4afde3adb17dd3b3a795f9366dcac761953309fc2`。四项验证每项 2,605 个请求，下一道路分母为 2,480 条有后续道路标签的样本，拥堵与异常停车分别使用 2,605、2,602 条有标签样本。出行类型未评估，TEST 封存。

| 成都冻结 VAL | 无语义基线 | START 蒸馏 |
| --- | --- | --- |
| 下一道路 Acc@1 | 61.05% | 60.85% |
| 拥堵 macro-F1 | 0.552235 | 0.576784 |
| 异常停车 macro-F1 | 0.483012 | 0.494765 |
| 给定路线 HTP8 E | 0.072216 | 0.079823 |
| 给定路线可解码覆盖 | 100.00% | 100.00% |
| 给定路线 PR Wasserstein（m） | 4.0573 | 4.0622 |

相对基线，START 蒸馏的三项理解均值增加 1.143 个百分点，达到 1 个百分点的门槛。给定路线 HTP8 E 相对增加 10.53%，超过 5% 上限。两臂生成覆盖均为 100%。这两臂未通过联合门槛，成都弱标签臂仍在训练，待其完成后做原计划三臂对照。

无语义基线在 RTX 4090 训练 25.958234 GPU 小时，START 蒸馏在 RTX 3090 训练 24.026320 GPU 小时。推理均在 RTX 3090，分别为 0.606191、0.635745 GPU 小时。CPU 两臂比较使用 0 GPU 小时。

- 基线独立评分 `artifacts/diagnostics/stage3_chengdu_e4_pilot10_e3a_baseline_seed42_20261122_4090s_workflow_attempt3_inference001_val_independent_cpu_score_early/run.json`，SHA-256 `cfb09c6a13a4715226385c43524f3cf0e6a0582e02b4b463e8d9245f04fd78e4`，指标 SHA-256 `6f3989b1d21ec42041e5b1e6bc3d90c022cd045e5d89bf3cf2d7ae46fbc20d97`。评分由科学 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de` 的 `uv run --frozen python -m htp_reproduction.stage3_e4_pilot10_e3a_val --operation score --arm baseline` 执行，其他全部实参绑定在评分清单 `command`。原预测 SHA-256 `ad70ee07bf9a18c1d9737b0769a23a6a2602dc7281286674c6985bd8e66ec98e`。
- START 已归档独立评分 `artifacts/diagnostics/stage3_chengdu_e4_pilot10_e3a_distill_seed42_20261122_3090s_workflow_attempt1_val_independent_cpu_score_early/run.json`，SHA-256 `06c31cf96dbb6ff48c599e0d0246057a3f47d7c69d6018d5a1666e9fb02a00ec`，其科学 Git `adb6684b86f7e510ecef8a420d42d781df1cf4de`，原预测 SHA-256 `16b3797a9bbd0b0141ccd3c462dbdbe11e01283e39767cd61d69960fffd8515e`。比较入口按正式程序重新核验两份评分的实际源文件哈希及同一评估口径。
- 两臂配对 `4090s:artifacts/diagnostics/stage3_chengdu_e4_baseline_start_two_arm_readout_seed42_20261202_attempt1.json`，SHA-256 `ceeff3a4c23452d77cb2aacdeddee61a507869f769ea7bbe1eaf4fdd18036d08`。在 4090s 科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$baseline_score_dir" "$baseline_score_sha256" "$start_score_dir" "$start_score_sha256" < read_chengdu_e4_start_vs_baseline.py`，使用上列两份评分目录及清单哈希。核验脚本 Git `b62b6f8f06b5658e5d8218de8ee1d48eacc10f54`。

### 2026-12-02｜成都 START＋弱标签第 5,500 步核验

4090s GPU 6 的成都正式弱标签臂通过 5,500 / 6,382 步核验。使用原生整趟 10% TRAIN 51,653 条、seed 42，从冻结四任务课表逐步重建行程序列、道路出现和弱头参照。累计 351,973 次任务样本曝光、6,322,030 个答案 token、2,270,598 个道路位置以及 89,202 次 TRAIN 弱辅助头访问。按答案 token 加权 CE 0.981896，按道路位置加权蒸馏损失 0.169347，按弱头访问加权 CE 0.462765。逐步匹配总损失为答案 CE＋0.1×START 蒸馏＋0.05×弱标签损失。训练继续，四任务冻结 VAL 为 2,605 条；出行类型未评估，TEST 封存。

- 主状态 1,197,532,253 字节，SHA-256 `a3ac4176deb59efe536888ce47f4d75b676e65b57fbfd96b934802070f63951a`；辅助状态 SHA-256 `047571b85a3338db444f430e324a9dd2805c1233df75469f351d048b07b76a64`；前 5,500 步日志 SHA-256 `7c6857cdf9acb063d8fec8412a9648166373bbadc078a7d47b4ba18d4d66f9fd`。原检查点和活动清单的主辅状态相符。
- 4090s 收据 `artifacts/checks/stage3_chengdu_e4_distill_weak_checkpoint5500_seed42_20261202_attempt1.json`，SHA-256 `9297c09ba8fa0472344cfbd11579db72fac05e2d225d7ca47d6e34bbfb411b47`。
- 在 4090s 科学工作区运行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$fit" 5500 < audit_chengdu_e4_distill_weak_checkpoint.py`。核验 Git `51d44ee83d76aa729462ecc3cf938fbece49d652`，科学 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`。CPU 审计使用 0 GPU 小时，0 次验证模型调用。

### 2026-12-02｜成都 START＋弱标签第 6,000 步核验

4090s GPU 6 的正式弱标签臂通过 6,000 / 6,382 步核验。实际训练依照成都原生整趟 10% TRAIN 51,653 条、seed 42 和四任务冻结日程。累计 383,973 次任务样本曝光、6,895,400 个答案 token、2,476,630 个道路位置和 97,223 次 TRAIN 弱头参与。逐步比较同一批行程、START 道路对齐、弱标签输入范围和三项损失权重。答案 token 加权 CE 为 0.957778，按道路位置加权蒸馏损失为 0.164403，按弱头访问加权的 CE 为 0.456533。训练继续，终验后的四任务验证固定 2,605 条，出行类型不评估，TEST 封存。

- 主状态 1,197,532,253 字节，SHA-256 `b092b97b9987f16e25741d21e6140a701877e801e26ad559f1561259eeaad78a`，辅助状态 SHA-256 `57fb018a9574e9c08daefb2533f8730f43105545afccab88be4b9fe86995bd71`，与原运行清单相符。前 6,000 步日志 SHA-256 `fafc9ec54288e9ee63048d7953401197845938ee4717f27735e4737fd521e37e`。
- 4090s 收据 `artifacts/checks/stage3_chengdu_e4_distill_weak_checkpoint6000_seed42_20261202_attempt1.json`，SHA-256 `931d1becffc30828805a7890aee9af8063f2437a8babc432abdaea402f41c90c`。
- 从 4090s 科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$fit" 6000 < audit_chengdu_e4_distill_weak_checkpoint.py`。核验 Git `51d44ee83d76aa729462ecc3cf938fbece49d652`，科学 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`。CPU 核验使用 0 GPU 小时，0 次验证模型调用。

### 2026-12-02｜成都 START＋弱标签完成 6,382 步并通过终验

4090s GPU 6 的成都第 78 次正式运行于 22:40:41 CST 完成，共两轮 6,382 步，实际训练 25.681942 GPU 小时。22:50:41 CST 的独立 CPU 终验通过，原启动器退出码为 0。验证 14 个检查点及最终适配器与第二轮检查点的一致性。与成都无语义基线和 START 臂共享相同的课程顺序、408,394 次任务样本访问、7,326,216 个答案监督 token 和 2,630,614 个道路蒸馏位置。本臂的弱头在 TRAIN 中共访问 103,306 次，每轮 51,653 次。

| TRAIN 区间 | 答案 token 加权 CE | 道路位置加权 START 损失 | 弱头访问加权 CE |
| --- | --- | --- | --- |
| 第一轮 | 1.162621 | 0.207980 | 0.504808 |
| 第二轮 | 0.719858 | 0.114248 | 0.400512 |

答案 CE、START、弱头训练权重分别为 1、0.1、0.05。冻结成都原生整趟 10%、seed 42，TRAIN 51,653、VAL 2,605。验证为给定路线、下一道路、拥堵及异常停车四项，各 2,605 个请求。出行类型用作 TRAIN 弱辅助任务，TEST 封存。

- 生产 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`，训练 `artifacts/runs/chengdu/stage3_chengdu_e4_pilot10_e3a_distill_weak_seed42_20261122_4090s_workflow_attempt78_student/run.json`，SHA-256 `2e63709ff8e48c006627b11f72c3c6cc5e7d2b0011eaea53dbbea02f3e583d36`。逐步日志 SHA-256 `f5030a703f0119526ad22836a77992a01dbb0e4b127a3eb664adbfbcbb511563`，认证日程 SHA-256 `b64b6188fc00bd146c98e3e4afde3adb17dd3b3a795f9366dcac761953309fc2`。
- CPU 终验 `artifacts/checks/stage3_chengdu_e4_pilot10_e3a_distill_weak_seed42_20261122_4090s_workflow_attempt78_student_terminal.json`，SHA-256 `6aada4c840a8d8dcb0a004f8d00a820bff4ce0cbd126838a9acc0afc3a501d1c`，训练原退出收据 SHA-256 `9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa`。训练命令与四任务共享合同在训练清单 `command`。
- 成都冻结 VAL 预检 SHA-256 `76f6a4c10f5d9894c317c6acfab47b3c93c2930a06b312fac063b6739c03e9ba`。原双机调度接续经认证权重，优先使用 4090s 空闲卡，3090s 的认证副本作为候补。

```bash
uv run --frozen python -m htp_reproduction.verify_stage3_e4_pilot10_e3a_sft --run artifacts/runs/chengdu/stage3_chengdu_e4_pilot10_e3a_distill_weak_seed42_20261122_4090s_workflow_attempt78_student --run-sha256 2e63709ff8e48c006627b11f72c3c6cc5e7d2b0011eaea53dbbea02f3e583d36 --output artifacts/checks/stage3_chengdu_e4_pilot10_e3a_distill_weak_seed42_20261122_4090s_workflow_attempt78_student_terminal.json
```

### 2026-12-02｜成都 START＋弱标签接续四任务冻结 VAL

4090s GPU 6 的验证入口于 22:52:06 CST 建立清单。启动器 `1690014/1281180012`，Python `1690053`。22:55:04 CST 的 CUDA 进程占用已核对，给定路线前 80 条预测已写入。输出目录 `artifacts/inference/stage3_chengdu_e4_pilot10_e3a_distill_weak_seed42_20261122_4090s_workflow_attempt78_inference001_val`，启动日志 `artifacts/logs/stage3_chengdu_e4_pilot10_e3a_distill_weak_seed42_20261122_4090s_workflow_attempt78_inference001_val.launcher.n6A8GsP2.log`。四任务各 2,605 个冻结请求，出行类型用作 TRAIN 弱辅助任务，TEST 封存。

```bash
CUDA_VISIBLE_DEVICES=6 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.stage3_e4_pilot10_e3a_val --operation infer --arm distill_weak --gpu 6 --train-packet artifacts/stage3_tasks/stage3_chengdu_e4_pilot10_e3a_train_packet_seed42_20261122_attempt1 --train-packet-sha256 14b04e69405a9bd629284daf9a98ffc6df5852ea23fcdabfaec291d02daec619 --val-packet artifacts/stage4_val_packets/stage4_chengdu_e3a_pilot10_val_prompts_seed42_20261122_attempt2 --val-packet-sha256 7299540a264cd2adaf19c21cdbd0f7e53321f3c5d81a9fadaa895c8d04e2ed56 --preflight artifacts/checks/stage3_chengdu_e4_pilot10_e3a_val_preflight_seed42_20261122_attempt2 --preflight-sha256 76f6a4c10f5d9894c317c6acfab47b3c93c2930a06b312fac063b6739c03e9ba --sft-run artifacts/runs/chengdu/stage3_chengdu_e4_pilot10_e3a_distill_weak_seed42_20261122_4090s_workflow_attempt78_student --sft-sha256 2e63709ff8e48c006627b11f72c3c6cc5e7d2b0011eaea53dbbea02f3e583d36 --terminal artifacts/checks/stage3_chengdu_e4_pilot10_e3a_distill_weak_seed42_20261122_4090s_workflow_attempt78_student_terminal.json --terminal-sha256 6aada4c840a8d8dcb0a004f8d00a820bff4ce0cbd126838a9acc0afc3a501d1c --output artifacts/inference/stage3_chengdu_e4_pilot10_e3a_distill_weak_seed42_20261122_4090s_workflow_attempt78_inference001_val
```

## 2026-12-03｜E4 双城三臂正式评分与联合门槛

两城固定原生整趟 10%、seed 42。成都 TRAIN 51,653／VAL 2,605，Porto TRAIN 51,377／VAL 2,422，TEST 封存。城内三个 E3-a 学生使用同一任务日程、两轮 6,382 步与任务推理预算。START 蒸馏权重 0.1，弱头仅在第三臂使用 TRAIN 出行类型标签，权重 0.05。验证只包含给定路线、下一道路、拥堵及异常停车。

### 成都

每项 2,605 条请求。下一道路主分母 2,480，拥堵 2,605，异常停车 2,602。

| 成都 VAL | 无语义基线 | START 蒸馏 | START＋弱标签 |
| --- | --- | --- | --- |
| 下一道路 Acc@1 | 61.05% | 60.85% | 61.01% |
| 拥堵 macro-F1 | 0.552235 | 0.576784 | 0.562013 |
| 异常停车 macro-F1 | 0.483012 | 0.494765 | 0.488650 |
| 给定路线 HTP8 E | 0.072216 | 0.079823 | 0.075035 |
| 给定路线可解码覆盖 | 100.00% | 100.00% | 100.00% |
| 给定路线 PR-W（m） | 4.0573 | 4.0622 | 4.0484 |

### Porto

每项 2,422 条请求。下一道路主分母 2,364，拥堵 2,422，异常停车 2,422。

| Porto VAL | 无语义基线 | START 蒸馏 | START＋弱标签 |
| --- | --- | --- | --- |
| 下一道路 Acc@1 | 71.40% | 72.12% | 71.91% |
| 拥堵 macro-F1 | 0.724105 | 0.739415 | 0.752699 |
| 异常停车 macro-F1 | 0.483141 | 0.483252 | 0.489534 |
| 给定路线 HTP8 E | 0.059822 | 0.066235 | 0.064632 |
| 给定路线可解码覆盖 | 100.00% | 100.00% | 100.00% |
| 给定路线 PR-W（m） | 4.0419 | 4.0728 | 4.0407 |

### 相对同城无语义基线

| 城市 | 相对无语义基线 | 理解均值（百分点） | HTP8 E 相对变化 | 覆盖相对变化 | 联合门槛 |
| --- | --- | --- | --- | --- | --- |
| 成都 | START 蒸馏 | +1.143 | +10.53% | 0.00% | 未通过 |
| 成都 | START＋弱标签 | +0.500 | +3.90% | 0.00% | 未通过 |
| Porto | START 蒸馏 | +0.754 | +10.72% | 0.00% | 未通过 |
| Porto | START＋弱标签 | +1.335 | +8.04% | 0.00% | 未通过 |

联合门槛要求下一道路 Acc@1、拥堵 macro-F1 和异常停车 macro-F1 的等权平均绝对增益至少 1 个百分点，给定路线 HTP8 E 相对增加和可解码覆盖相对下降各最多 5%。两城四个相对基线对照均未同时达到门槛。成都弱标签臂的 HTP8 E 相对增加 3.90%，理解均值提高 0.500 个百分点。Porto 的弱标签臂理解提高 1.335 个百分点，HTP8 E 相对增加 8.04%。三臂给定路线可解码覆盖均为 100%。

相对 START 蒸馏，加入弱标签使成都 HTP8 E 相对降低 6.00%，理解均值减少 0.642 个百分点。Porto 的 HTP8 E 相对降低 2.42%，理解均值增加 0.582 个百分点。

### 成都硬件与成本

| 成都实验臂 | 训练硬件 | 训练 GPU 小时 | 验证硬件 | 验证 GPU 小时 |
| --- | --- | ---: | --- | ---: |
| 无语义基线 | RTX 4090 | 25.958234 | RTX 3090 | 0.606191 |
| START 蒸馏 | RTX 3090 | 24.026320 | RTX 3090 | 0.635745 |
| START＋弱标签 | RTX 4090 | 25.681942 | RTX 4090 | 0.633909 |

### 产物与复现

- 成都三臂配对 `4090s:artifacts/diagnostics/stage3_chengdu_e4_pilot10_e3a_comparison_seed42_20261122_workflow_attempt1.json`，SHA-256 `ec2c5fa11db80acac46176e99631fe6832b8282cfe9aff451dbd34937758cfd1`，科学 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`。Porto 三臂配对 `4090s:artifacts/diagnostics/stage3_porto_e4_pilot10_e3a_comparison_seed42_20261122_workflow_attempt1.json`，SHA-256 `6e1ecf917fb34a909cdf1f78a6ca8c7a14f72e8294effdfe9dd0c1bc24e82a78`。各臂成本、完整命令、训练、预测与评分的来源指纹均可按配对追溯。
- 成都弱标签臂在原 GPU 6 完成四任务共 10,420 条冻结预测，推理 23:32:00 CST 完成，实际 0.633909 GPU 小时，清单 `artifacts/inference/stage3_chengdu_e4_pilot10_e3a_distill_weak_seed42_20261122_4090s_workflow_attempt78_inference001_val/run.json`，SHA-256 `a59da076a47eccce41af7ace760f18d97c8e8bdd9fa5af47f1e2fe2d8a6197d9`。CPU 独立评分 2026-12-03 00:01:17 CST 完成，清单 `artifacts/diagnostics/stage3_chengdu_e4_pilot10_e3a_distill_weak_seed42_20261122_4090s_workflow_attempt78_inference001_val_independent_cpu_score/run.json`，SHA-256 `78f48564729920ddbca271d36369f941c8d2f16fd9e67da445373a86dac1852d`，指标 SHA-256 `7c89fbd6bec8baf13de0a5d7d634e45e3ef12f7f394c04648bfb99e96158f945`。给定路线空间误差与原任务预测账本、冻结 VAL 序列关联。
- 成都基线以同一封存预测复核，最终配对采用独立评分 SHA-256 `dad80b861d09458bd6d71483d22445ef21385cfafe4a44965f461963ca75a80c`，保持同一预测 SHA-256 `ad70ee07bf9a18c1d9737b0769a23a6a2602dc7281286674c6985bd8e66ec98e`。START 评分复用已认证的 `06c31cf96dbb6ff48c599e0d0246057a3f47d7c69d6018d5a1666e9fb02a00ec`。基线 CPU 复核在共享盘读入等待时使用最低级别的尽力 I/O 优先级，原评分进程持续运行。
- 独立验收 Git `5b9c79cd88fadd56864cb95afa152758fff5e48a`。核对两城六组训练终验、城内训练分母、四任务覆盖及全套得分，按预设阈值重算联合判定。

```bash
cd /workspace/guozuyu/HTP-full-reproduction-20261113
CUDA_VISIBLE_DEVICES='' uv run --frozen python -m htp_reproduction.stage3_e4_pilot10_e3a_val --operation score --arm distill_weak --train-packet artifacts/stage3_tasks/stage3_chengdu_e4_pilot10_e3a_train_packet_seed42_20261122_attempt1 --train-packet-sha256 14b04e69405a9bd629284daf9a98ffc6df5852ea23fcdabfaec291d02daec619 --val-packet artifacts/stage4_val_packets/stage4_chengdu_e3a_pilot10_val_prompts_seed42_20261122_attempt2 --val-packet-sha256 7299540a264cd2adaf19c21cdbd0f7e53321f3c5d81a9fadaa895c8d04e2ed56 --predictions artifacts/inference/stage3_chengdu_e4_pilot10_e3a_distill_weak_seed42_20261122_4090s_workflow_attempt78_inference001_val --predictions-sha256 a59da076a47eccce41af7ace760f18d97c8e8bdd9fa5af47f1e2fe2d8a6197d9 --output artifacts/diagnostics/stage3_chengdu_e4_pilot10_e3a_distill_weak_seed42_20261122_4090s_workflow_attempt78_inference001_val_independent_cpu_score
CUDA_VISIBLE_DEVICES='' uv run --frozen python -m htp_reproduction.stage3_e4_pilot10_e3a_compare --baseline artifacts/diagnostics/stage3_chengdu_e4_pilot10_e3a_baseline_seed42_20261122_4090s_workflow_attempt3_inference001_val_independent_cpu_score --baseline-sha256 dad80b861d09458bd6d71483d22445ef21385cfafe4a44965f461963ca75a80c --distill-weak artifacts/diagnostics/stage3_chengdu_e4_pilot10_e3a_distill_weak_seed42_20261122_4090s_workflow_attempt78_inference001_val_independent_cpu_score --distill-weak-sha256 78f48564729920ddbca271d36369f941c8d2f16fd9e67da445373a86dac1852d --distill artifacts/diagnostics/stage3_chengdu_e4_pilot10_e3a_distill_seed42_20261122_3090s_workflow_attempt1_val_independent_cpu_score_early --distill-sha256 06c31cf96dbb6ff48c599e0d0246057a3f47d7c69d6018d5a1666e9fb02a00ec --output artifacts/diagnostics/stage3_chengdu_e4_pilot10_e3a_comparison_seed42_20261122_workflow_attempt1.json
```
