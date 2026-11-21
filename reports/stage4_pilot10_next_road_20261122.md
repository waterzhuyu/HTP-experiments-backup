# 阶段四下一路段标签

使用相同固定 10% 的原生整 trip，Chengdu TRAIN51,653/VAL2,605、Porto TRAIN51,377/VAL2,422，seed42，用户隔离。TEST 封存。任务输入采用项目现有独立重匹配的 prefix80，先按前 floor(4N/5) 原点构造 GPSView，之后重匹配和重新编码。独立副本中的完整原路段只在本次标签工序可见。不得以完整路线截取前缀或筛选候选。

以最后一条前缀 GPS 的原生匹配 occurrence j 为基准。如果原生后续点到达更后的 occurrence，目标为完整路线的第 j+1 个 occurrence。即使这个中间道路没有 GPS 点，它仍是原生匹配路径上的下一个道路，回环或重访不按 road ID 合并。如果剩余观测均未进入新的 occurrence，目标缺失，保留 canonical 行，指标单独报告它。原生转移是否属于静态有向图只作诊断，不用于删除目标或在输入侧暴露真实路线。

输出仅包括轨迹 ID、独立 GPSView 的 SHA、目标 road ID、标签侧原转移是否在静态图内的诊断。推理只能使用原生前缀可见的数据。输出解释器计算 Acc@1/@5，匹配失败和无预测候选留在有真实目标的分母，另外报告前缀匹配失败子集；无后续道路的样本不属于有目标准确率的分母，仍计入完整请求数。

| 方法项 | 本次实际工序 |
| --- | --- |
| 样本 | 固定整 trip 的 prefix80 样本和后续目标 |
| 视图和覆盖 | 原 GPS 的前 floor(4N/5) 点，独立重匹配，时间不插值 |
| 输入与单位 | 经度、纬度、Unix 秒和 native occurrence。完整路径只在标签侧读取 |
| 编码或降采样 | 未执行。下游复用 E3-a/b/c 各自已经独立生成的前缀编码 |
| token 时间/空间支持 | 本工序无 token，仅单一目标 road ID |
| 量化、码本 | 不适用 |
| 解码与 GPS 重建 | 不适用 |
| 初始化与冻结 | 静态道路及已认证 split，无参数 |
| 重构和 VQ loss | 不适用 |
| 新增损失 | 本次没有 SFT 训练 |
| 数据与超参 | 固定10%，seed42，CPU单进程，前缀比例 0.8 |
| 评估和对齐 | 所有 canonical ID 与所选 GPSView SHA，Acc@1/5 留下失败和无目标分母 |

运行 `bash scripts/run_stage4_pilot10_next_road_20261122.sh 1`。输出 `artifacts/diagnostics/stage4_{city}_pilot10_next_road_seed42_20261122_attempt1`，每城保存两个标签 NPZ 和 run.json。实际任务模型输入还需与目标的 canonical ID 和 SHA 全量配对。
