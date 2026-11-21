# 阶段四仅给起终点的生成语料

按固定 10% 整 trip 划分。Chengdu TRAIN51,653/VAL2,605，Porto TRAIN51,377/VAL2,422，seed42。两城各 E3-a、E3-b、E3-c 三臂共享同一组原生样本、同城道路词表、条件文字和 Qwen 系统消息。TEST 封存。

输入的起终点是原始匹配路线首尾道路 ID。出发时刻为第一个原始观测的本地 HH:MM:SS，含工作日／周末，不带日历日期。另给城市和固定城市 cadence（Chengdu 10 秒，Porto 15 秒）。不把真实路线、长度、时长、GPS、途中道路名、出行类型或后续时间放入 prompt。条件 NPZ 仅含上述五个数组（含用于连接的 trip ID），不存完整 GPS 或原始时间戳。路线有不合法邻接时保留训练原样并统计。

助手标签来自各自已通过终态验收的完整 native 码和原路线。E3-a 先输出一个带已有 traj/end 标记的完整 road ID 序列，再输出原长度类型和完整 RQ4 模式串。加入的路线序列属于该任务的新监督成本。E3-b/c 直接用既有 interleaving，沿用续接过空路段的标记、每个非空块的 RQ4、E3-b 的 n 或 E3-c 的时长桶。路段名、真实坐标、真实观测时刻和精确时长不作为助手答案。开始与终点在独立条件记录和每条监督轨迹中一致，逐行核验。

共享 Qwen tokenizer 复用已认证的阶段二 given_route 快照，词表、特殊符号和 token ID 完全沿用。只在答案加 EOS 处计算监督损失，全部用户和助手起始 token 被屏蔽。不截断，不丢行。每城三臂分别记录 prefix、target、context 的实际 token 长度。各臂共同用户文本不构成实际 token 预算已经配平的证据。

推理后解析器从模型实际生成答案恢复完整道路序列和模式。E3-a 从答案首段取路线，E3-b/c 从交错语法取路线。坐标解码只接受模型发出的路线、RQ 与 n／d、固定 cadence 和原冻结解码器。评估保留全部请求、无 EOS、语法错误和非法路线。报告静态有向边的合法率、首尾道路分别满足和同时满足率、合法且首尾满足率。道路终点满足与精确 GPS 终点距离分开。HTP8、PR-W、物理 JS 和基于 GPS 的条件指标须待真实推理和 GPS 解码后产生。

| 方法项 | 本轮固定做法 |
| --- | --- |
| 样本单元 | 整条自然轨迹，同一城市三臂 canonical ID 一一对齐 |
| 视图构造 | 原始 native，不重采样或截前缀 |
| 输入与单位 | 原始道路 ID、城市本地时刻（秒）与日类、固定 cadence |
| Encoder / downsampling | 复用本城本 E3 变体已完成且独立验收的 100epoch 原生码 |
| token 时空支持 | E3-a 固定 8 点 stride parity；E3-b road 内8点上限；E3-c road 和16时长桶 |
| 量化码本 | 原各自产物 RQ4（32/64/128/256），本工序无新量化 |
| Decoder / 时间锚点 | 不执行 GPS 解码，条件和答案规范及以后真实输出适配已接通 |
| 初始化与冻结 | 原生编码和 Qwen 字符词表冻结，无 LLM 训练 |
| 重构／VQ 损失 | 不适用 |
| 新损失 | 本工序无优化器。为后续 SFT 仅保留答案+EOS 的监督边界 |
| 数据与超参 | 两城固定 10%、seed42、CPU 单工序；1024 样本分片，保留尾分片 |
| 评估／对齐 | canonical ID、独立输入字段、答案端点与序列、Qwen 边界和各 split 完整覆盖 |

运行 `bash scripts/run_stage4_pilot10_od_conditions_20261122.sh 1` 后，再用 `bash scripts/run_stage4_pilot10_od_corpora_20261122.sh 1 <条件脚本PID>`。后者等各城真实终态并锁定对应 run SHA，再依次写 E3-a、E3-c、E3-b。两类 artifact 分别位于 `artifacts/diagnostics`、`artifacts/stage4_tasks`，逐运行保存命令、源码 SHA、验证凭据、文件 SHA 和实际 token 计数。
