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
