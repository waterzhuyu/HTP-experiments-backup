# E4 START 教师输入及工程更新

上游 START 源 Git `8e5dfca136b63fab402ea43a9a5bf5fffed5074b` 已重新认证。上游清单没有预训练权重。本轮从随机 seed42 初始化 START 图和时间 Transformer，采用 HTP 两城固定 10% 整 trip 数据。TRAIN 和 VAL 保持用户隔离，TEST 封存，弱标签尚未使用。

| 方法组成 | 实现 |
| --- | --- |
| 样本物理单元 | 整条 native trip，一个内容实例对应一个道路出现位置，重复道路 ID 是独立位置。 |
| 视图与覆盖 | E3-c 同一最早单调道路出现布局。记录各出现的原点位半开索引范围。至少一原观测点，空道路出现的进入时刻按相邻有观测出现的位置次序插值，首尾夹到边界。 |
| 输入与单位 | 道路类别 one-hot，log1p 道路长度、方位角 sin/cos、log1p 去自环入出度。方位角缺失时该两维标准化后置零，并加缺失指标。Unix 秒转本地分钟及星期，注意力使用绝对秒差。无用户、flag/call_type 或坐标输入。 |
| 编码与下采样 | 原 START BERTContrastiveLM 六层宽 256、八头，三层 GAT 头数 8/16/1，时序注意力无因果遮罩，位置上限 512（含 CLS）。无道路切断或时序下采样。GAT 用静态有向 K=1 图加自环，入边概率按 TRAIN K=1 计数列归一。 |
| Token 支持 | 原始道路 ID+3，PAD0、MASK1、CLS2。路段出现与 E3-c 原点索引和时刻对齐，空道路出现也保留。 |
| 量化与码本 | 教师连续内容表示，无 VQ。 |
| 解码与输出锚点 | 导出整理的数据以及教师工程权重。无轨迹/GPS 解码或重建。 |
| 初始化与冻结 | 上游源经固定 Git/文件 SHA，随机 seed42。GAT、BERT、池化、MLM 头可训练。工程权重保留复核，正式整 TRAIN 八轮的权重之后才可提供给蒸馏学生。 |
| 重建与量化目标 | 原道路 MLM。几何掩码率 .15、平均长度 2，若无掩码则一条随机道路，CLS 不掩。掩位非 road 字段置零，保留绝对时差矩阵。 |
| 新增损失 | 0.6×掩码道路交叉熵 + 0.4×温度 .05 的 2B SimCLR 交叉熵。每个真实 trip 的连续 80% 道路窗口与全路序时间平移组成正对。时间偏移在 −60 至 60 分钟均匀离散。排除对角线，同批其他视图为负样本。 |
| 数据与超参数 | seed42、正式 8 全 TRAIN 轮、batch32、AdamW lr 2e-4 / weight decay .01、第一轮 warmup 后余弦衰减、梯度范数裁剪 5、FP32。工程取 TRAIN 最长两条，各执行一个 CPU 更新。 |
| 评估与指标 | 对齐逐冻结 ID、原始点范围覆盖、训练转移计数归一化复核。按节点表索引的 GAT 端口与原实现输出相等，稀疏 MLM 与原位置上的稠密 LogSoftmax 等价。工程 loss 验证可执行性，理解与生成指标需要正式师生实验。 |

成都首轮失败于 39,503 条静态道路中 57 条方位角缺失。所有路长有效。两城用相同缺失标记和保留策略导出第二次产物。Porto 首轮亦完整，仅第二轮进入正式教师输入链。CPU GPU 小时均为 0。所有运行从 `/workspace/guozuyu/HTP-full-reproduction-20261113` 启动，正常运行使用空 CUDA、OMP/OPENBLAS/MKL 单线程、`nice -n 10`。此表仅报告物理输入规模与工程更新。

| 城市 | TRAIN/VAL 样本 | TRAIN/VAL 道路出现 | TRAIN/VAL 无原点道路出现 | GAT 边 | 实际工程掩码/损失 |
| --- | --- | --- | --- | --- | --- |
| Chengdu | 51,653/2,605 | 1,315,307/66,220 | 285,037/14,546 | 140,825 | 33 / 7.01807 |
| Porto | 51,377/2,422 | 2,266,141/104,100 | 977,279/44,794 | 34,990 | 26 / 6.21580 |

## 运行命令与证据

### chengdu

| 运行 | 状态 | Git | run.json SHA-256 |
| --- | --- | --- | --- |
| `stage3_chengdu_e4_start_pilot10_teacher_inputs_seed42_20261122_attempt1` | failed | `7e3dee645f4a6072b18a6720325fd526dce0265d` | `f4cb45444567e56f1cec6ed0ec7e20fbf1656e6b7ce8f11cfff02781b8739124` |
| `stage3_chengdu_e4_start_pilot10_teacher_inputs_seed42_20261122_attempt2` | completed | `d5b82555f46bbc135e87fc6216572352febdc9c7` | `4fa118b4d4670db803f48a61241f42c220ecb90fa612709d63bcdd41ef721ce9` |
| `stage3_chengdu_e4_start_pilot10_teacher_engineering_seed42_20261122_attempt1` | completed | `4dc97da4237c99b4aedf98a0c2cc7f486d6c97c4` | `0d2164a2f860647f02ffd832c318b82e193d3917f4f7d47a7bffffda536d1e54` |

```bash
uv run --frozen python -m htp_reproduction.stage3_e4_start_pilot10_data --city chengdu --manifest artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --output artifacts/diagnostics/stage3_chengdu_e4_start_pilot10_teacher_inputs_seed42_20261122_attempt1
uv run --frozen python -m htp_reproduction.stage3_e4_start_pilot10_data --city chengdu --manifest artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --output artifacts/diagnostics/stage3_chengdu_e4_start_pilot10_teacher_inputs_seed42_20261122_attempt2
uv run --frozen python -m htp_reproduction.stage3_e4_start_pilot10_teacher --city chengdu --mode engineering --inputs artifacts/diagnostics/stage3_chengdu_e4_start_pilot10_teacher_inputs_seed42_20261122_attempt2 --inputs-sha256 4fa118b4d4670db803f48a61241f42c220ecb90fa612709d63bcdd41ef721ce9 --output artifacts/checks/stage3_chengdu_e4_start_pilot10_teacher_engineering_seed42_20261122_attempt1
```

### porto

| 运行 | 状态 | Git | run.json SHA-256 |
| --- | --- | --- | --- |
| `stage3_porto_e4_start_pilot10_teacher_inputs_seed42_20261122_attempt1` | completed | `7e3dee645f4a6072b18a6720325fd526dce0265d` | `1bfdc9200b7d80d81375608ba04c510758d0a262fe1b33627d4735e41fa4e047` |
| `stage3_porto_e4_start_pilot10_teacher_inputs_seed42_20261122_attempt2` | completed | `d5b82555f46bbc135e87fc6216572352febdc9c7` | `19e27a69aeaa2751e75f6bdf6b1451d3e0117a8e4410e5b8301125659965fc58` |
| `stage3_porto_e4_start_pilot10_teacher_engineering_seed42_20261122_attempt1` | completed | `4dc97da4237c99b4aedf98a0c2cc7f486d6c97c4` | `6f7191f4136cdb51704f229dfa0b65b357e94b3be4ec717bc274c7ec8599ae64` |

```bash
uv run --frozen python -m htp_reproduction.stage3_e4_start_pilot10_data --city porto --manifest artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --output artifacts/diagnostics/stage3_porto_e4_start_pilot10_teacher_inputs_seed42_20261122_attempt1
uv run --frozen python -m htp_reproduction.stage3_e4_start_pilot10_data --city porto --manifest artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --output artifacts/diagnostics/stage3_porto_e4_start_pilot10_teacher_inputs_seed42_20261122_attempt2
uv run --frozen python -m htp_reproduction.stage3_e4_start_pilot10_teacher --city porto --mode engineering --inputs artifacts/diagnostics/stage3_porto_e4_start_pilot10_teacher_inputs_seed42_20261122_attempt2 --inputs-sha256 19e27a69aeaa2751e75f6bdf6b1451d3e0117a8e4410e5b8301125659965fc58 --output artifacts/checks/stage3_porto_e4_start_pilot10_teacher_engineering_seed42_20261122_attempt1
```

正式入口为 `htp_reproduction.stage3_e4_start_pilot10_teacher --mode full`，使用经过认证的 attempt2 数据 SHA 和空闲的物理 GPU。

[成都记录](https://app.notion.com/p/41fc24a261be812096baf4fc593646f1) · [Porto 记录](https://app.notion.com/p/41fc24a261be8188a402f24a8c11568f) · [成都首次失败](https://app.notion.com/p/41fc24a261be81e08764d2d9b1971257)

## Porto 正式教师与跨机特征导出

3090s GPU 3 于 2026-11-22 06:58:27 CST 完成正式教师，8 轮，每轮 51,377 条整 trip，共 12,848 步和 0.337629 GPU 小时。第 1 → 8 轮 TRAIN 总损失 4.928176 → 1.325536，掩盖道路准确率 0.9422% → 36.0055%。相关准确率是教师 TRAIN 过程指标。学生和 VAL 尚无结果。

| 产物 | Git 或 SHA256 |
| --- | --- |
| 3090s 前向和训练生产提交 | `2bdf9108f1e26ea2d055bd58db2345f327734a87` |
| 教师 run.json | `debda80c5bd00cb57d140efc8fdee08fe6e544641d76411ab16b57c07972b48e` |
| teacher_weights.pt | `3dca5fa8de9c8d62b5a8bf44111d3e5310f694c4b0a56d3a04890709242c3a7f` |
| training_state.pt | `b05b2c1358e3748b01a9fd41d34579f8be8f93ce36463bc49591e0d02e4bc79b` |
| 4090s 传输收据 | `db9e56336a7eb65382c4f3ee5bb6c6b36b78b607185d36aeebabfab288d7fb06` |
| 4090s CPU 特征导出生产提交 | `4df5235d2fbe550e3dd16a4a857a308bcf775ec1` |

源和目的机器使用同一相对目录 `artifacts/runs/porto/stage3_porto_e4_pilot10_start_teacher_3090s_seed42_20261122_attempt1`。4090s 已导入独立的 3090s 源代码提交，特征导出会重验代码与训练产物。迁移入口提交 `118f12ddb317cc00982d31fb1fe689429009c113`。工程迁移后用相同的 2 条真实 Porto TRAIN trip 导出 256 次道路出现特征，三个结果文件与 3090s 的 SHA256 均相同。初次 CLI 因 JSON bytes 传给 SSH 参数失败，文本修复同时覆盖 E3 的跨机预测入口。

```sh
# 能解析两台 SSH 别名的操作端。
python3 -B scripts/transfer_stage3_e4_teacher.py --city porto --mode full --attempt 1 --teacher-sha256 debda80c5bd00cb57d140efc8fdee08fe6e544641d76411ab16b57c07972b48e
# 4090s。实际启用 CPU，3090s GPU 3 交接成都 E3-c VAL。
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 uv run --frozen python -m htp_reproduction.stage3_e4_start_pilot10_features --city porto --mode full --teacher artifacts/runs/porto/stage3_porto_e4_pilot10_start_teacher_3090s_seed42_20261122_attempt1 --teacher-sha256 debda80c5bd00cb57d140efc8fdee08fe6e544641d76411ab16b57c07972b48e --output artifacts/diagnostics/stage3_porto_e4_pilot10_start_features_4090s_from_3090s_cpu_seed42_20261122_attempt1
```

[教师训练记录](https://app.notion.com/p/41fc24a261be8193b0a5d0645053cd4d) · [特征导出记录](https://app.notion.com/p/41fc24a261be81bfbd02e344283b2b30)

## Porto 全部教师特征与释放核验

4090s 导出于 07:26:13 CST 完成，用时 1,596.98 CPU 秒。处理 51,377 条固定 TRAIN 和 2,266,141 次道路出现，逐道路及 CLS 向量为 256 维 FP16。首批缓存与原图注意力最大差 0。导出 `run.json` SHA256 `07041eacc3209f2a4f36303e40112c475ea312e75aca04cb68282da33407adc6`。独立验收从原 TRAIN 核对全部 trip ID、offset、road ID、进入 UTC 秒和点起止索引，所有特征有限，且能绑定学生包中原 3,172 步与 51,377 条 TRAIN 弱标签。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 uv run --frozen python -m htp_reproduction.verify_stage3_e4_pilot10_feature_release --packet artifacts/stage3_tasks/stage3_porto_e4_pilot10_train_packet_seed42_20261122_attempt1 --packet-sha256 9abaa401acc6f165e8bf8bddc4136a93aeecb878e668296de1294a41c807746a --features artifacts/diagnostics/stage3_porto_e4_pilot10_start_features_4090s_from_3090s_cpu_seed42_20261122_attempt1 --features-sha256 07041eacc3209f2a4f36303e40112c475ea312e75aca04cb68282da33407adc6 --output artifacts/checks/stage3_porto_e4_pilot10_teacher_release_verified_seed42_20261122_attempt1.json
```

释放验收 Git `d217e3c6f0568ea8f3bb134d08e34a291986bebf`，收据 SHA256 `1ccd165d7ab01c18bcdb62b8ee2f0090ba367e380d6ed752610c8ff60401294c`。三臂学生待空闲 GPU。
