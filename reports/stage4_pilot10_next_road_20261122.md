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

## 频数基线与邻接对照

仅用 TRAIN 中有下一路段标签的样本计数。正常前缀按独立重匹配的最后一条道路分组，未匹配或局部候选不足回退全城 TRAIN 频数。排序按局部频数、全城频数和确定性 road ID。邻接臂只允许前缀末道路的静态有向后继，匹配失败时沿相同全城回退。没有学习 VAL 阈值或读取 VAL 标签拟合。

| 城市 | 有目标 / 全 VAL | 最多可达（匹配成功且有目标） | 频数 Acc@1 / @5 | 频数+邻接 Acc@1 / @5 |
| --- | ---: | ---: | ---: | ---: |
| chengdu | 2,480 / 2,605 | 2,061 / 2,480 | 63.51% / 82.30% | 64.80% / 83.10% |
| porto | 2,364 / 2,422 | 1,896 / 2,347 | 73.18% / 89.76% | 71.87% / 80.25% |

缺匹配、缺候选和无后续道路的数量分别保留。两个城市的输出均从保存下来的完整排行和标签重新核算；三种独立前缀编码的输入身份也全部通过逐条 SHA 连接。Stage4 联合 SFT 与原位生成仍待执行。

- chengdu 运行 Git `f61a30142d0460383f5d7e3644519b87a7cd9ac7`，耗时 1.65 秒，路径 `artifacts/diagnostics/stage4_chengdu_pilot10_next_road_frequency_seed42_20261122_attempt1`。run.json SHA `0638057a0d43b61931f1c4561240e9909ffe942f3560bb6181c4f5fb7878045a`，目标验收 SHA `20d6fb4bb398f79c60d2a56f0da7f711a1fdd67b32a1f04a1ef15205029b4013`。
  运行命令 `uv run --frozen python -m htp_reproduction.stage4_pilot10_next_road_baseline --run artifacts/diagnostics/stage4_chengdu_pilot10_next_road_seed42_20261122_attempt1 --verification artifacts/checks/stage4_chengdu_pilot10_next_road_seed42_20261122_attempt1_verified.json --verification-sha256 20d6fb4bb398f79c60d2a56f0da7f711a1fdd67b32a1f04a1ef15205029b4013 --output artifacts/diagnostics/stage4_chengdu_pilot10_next_road_frequency_seed42_20261122_attempt1`。
- porto 运行 Git `f61a30142d0460383f5d7e3644519b87a7cd9ac7`，耗时 1.14 秒，路径 `artifacts/diagnostics/stage4_porto_pilot10_next_road_frequency_seed42_20261122_attempt1`。run.json SHA `ef6ea607329b261ec08bf1e32944b28fec19221e85acf80d2cd1d0cbdb443b1f`，目标验收 SHA `63c462aaeb5f64d9bccfcc33ba054e10b25cc8f710ebdf50b1652d1065940d29`。
  运行命令 `uv run --frozen python -m htp_reproduction.stage4_pilot10_next_road_baseline --run artifacts/diagnostics/stage4_porto_pilot10_next_road_seed42_20261122_attempt1 --verification artifacts/checks/stage4_porto_pilot10_next_road_seed42_20261122_attempt1_verified.json --verification-sha256 63c462aaeb5f64d9bccfcc33ba054e10b25cc8f710ebdf50b1652d1065940d29 --output artifacts/diagnostics/stage4_porto_pilot10_next_road_frequency_seed42_20261122_attempt1`。
