# Porto E-POI D6｜历史路段标签与 500 m 覆盖

## 研究范围

在固定 Porto 10% pilot 上检查静态 OSM 路段字段与历史 POI 的覆盖，判断配对训练是否有足够的可用路段特征。工程审计终态，运行日期 2026-11-22 03:22:59 CST。

## 数据与方法

Geofabrik 葡萄牙 2014-01-01 OSM PBF 中，bbox [-8.705, 41.125, -8.540, 41.200] 内保留可见、至少含一个非空且非 `no` 的 amenity/shop/tourism/leisure/office/healthcare 标签、版本有效、最后编辑严格早于 2013-07-01 00:00 UTC 的节点。TRAIN 最早 2013-07-01 08:29:55 UTC。1,942 个候选中排除 630 个更新较晚节点，保留 1,312 个唯一节点（amenity 905、shop 323、tourism 71、leisure 33，可能重叠）。该存档见不到后来被删除或修改的旧版本，也排除了 way 与 relation，因此结果是这些可证实历史节点的覆盖下界。

[Geofabrik 葡萄牙历史存档](https://download.geofabrik.de/europe/portugal/)

| 方法组成 | Baseline | 本次实验 | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | 原静态道路和 pilot10 TRAIN 整 trip | 全 10,537 条有向道路折线。用 51,377 条 TRAIN 的原始连续 `cpath` 逐 occurrence 计数 | 添加 POI 测量 |
| 视图构造与覆盖范围 | 原路网，原生整 trip | 同一折线与 `cpath`，无切窗、插值或重采样 | 同基线 |
| 输入特征与单位 | `edge_info.csv`：WGS84 折线、`highway_type`、`lanes`、`road_name` | 另加折线 WGS84 坐标与带标签节点；局部等距圆柱近似在 bbox 中心纬度投影，地球半径 6,371,000 m | 测距与获知节点 |
| encoder/downsampling | 不适用 | 不适用 | 无 |
| token 时间/空间支持 | 不适用 | 仅道路几何 500 m 邻域统计，未生成 token | 新增静态空间审计 |
| quantizer/codebook | 不适用 | 不适用 | 无 |
| decoder 与输出时间锚点 | 不适用 | 未执行解码 | 无 |
| 初始化与冻结模块 | 不适用 | 不适用，无 checkpoint | 无 |
| reconstruction/VQ loss | 不适用 | 不适用 | 无 |
| 新增 loss 与权重 | 不适用 | 不适用 | 无 |
| 训练数据与超参数 | 固定整 trip pilot10 seed42 | 只读 TRAIN 51,377 条，并从原始 `time[0]` 核对采集起点；VAL、TEST 均未评分。CPU 单线程，无优化器 | 新增审计，无训练 |
| 评估对齐与指标 | 静态道路标签有效值统计 | 按原道路 ID 对齐，节点与全折线最短距离 ≤500 m。`total>0` 分别除以静态道路、TRAIN 出现过的道路、TRAIN occurrence；另计各标签及节点数分位数 | 新增覆盖指标 |

## 结果

| 口径 | 有 ≥1 个 POI | 分母 | 覆盖率 |
| --- | ---: | ---: | ---: |
| 全路网 | 9,708 | 10,537 | 92.1325% |
| TRAIN 实际出现的道路 | 8,049 | 8,632 | 93.2461% |
| 按 TRAIN 道路 occurrence 加权 | 2,180,851 | 2,266,141 | 96.2363% |

每路节点数的 P0/P25/P50/P75/P95/max 为 0/3/6/12/44/391。各 POI 键的路网覆盖为 amenity 90.41%、shop 50.05%、tourism 36.38%、leisure 14.60%、office 和 healthcare 0%。静态字段覆盖为 highway 类型编码非空 10,537/10,537（100%），正 lanes 2,885/10,537（27.38%），有效路名 9,543/10,537（90.57%）。

使用独立数组读取复算所有分母与覆盖率，核对 dtype、维数、各类次序，并验证输出哈希。本审计证明该组保守历史节点覆盖了约 96.24% 的 TRAIN 道路访问量。覆盖审计无预设数值阈值，不判定 POI 对生成有利。下一步在执行前冻结有/无 POI 配对训练的指标与增量门槛，两臂保持相同任务、数据支持和生成预算。

## 执行与产物

**工作目录** `4090s:/workspace/guozuyu/HTP-full-reproduction-20261113`。真实运行 Git `0780a2f67dddb1a4629a54f7f2f506ac2aba7c0e`，种子 42。公开 PBF 提取使用仓库脚本与独立 uv 环境，版本 `osmium==4.3.2`，extractor SHA-256 `e394a472f4e037c52db95ced82d20ba95143cafd6fcfef1a0e82ddef84a321fa`。在空输出位置执行：

```bash
archive=artifacts/osm/porto_geofabrik_140101_pre20130701_attempt1
uv run --no-project --isolated --with osmium==4.3.2 python scripts/extract_porto_d6_poi_nodes.py --pbf "$archive/portugal-140101.osm.pbf" --output "$archive/poi_nodes.json"
```

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ionice -c 3 nice -n 10 \
  uv run --frozen python -m htp_reproduction.stage3_e_poi_pilot10_coverage \
  --manifest artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 \
  --manifest-sha256 48133cc4b11794044318fdf5ea21f481630619e52813b707a6652409a9285c25 \
  --pbf artifacts/osm/porto_geofabrik_140101_pre20130701_attempt1/portugal-140101.osm.pbf \
  --pbf-sha256 99d89f11dcaac9b9307102ff69cde179e44eb76b8493217b9e1efbb2fa856bb8 \
  --points artifacts/osm/porto_geofabrik_140101_pre20130701_attempt1/poi_nodes.json \
  --points-sha256 3c3d9db356f0aa42bf10d22ff5b6d121e4c5620945a8807cd7c78e6ae68cc265 \
  --output artifacts/diagnostics/stage3_porto_pilot10_e_poi_d6_coverage_seed42_20261122_attempt2
```

日志 `artifacts/logs/stage3_porto_pilot10_e_poi_d6_coverage_seed42_20261122_attempt2.log`。最终 `run.json` SHA-256 `3cd4e3305ecf3b634b5b6f595d14b6c4277e93e6f0c76618a7ea516575c44c68`。产物 `road_poi_counts.npz` SHA-256 `bb697b091269c183c8c81cb1f45bbaa765d6a1eadf370eb966557615175f6816`。

ohsome 查询远程超时且本地为 HTTP 403。两个 Overpass 端点分别 HTTP 406 和超时，均未用于结果。公开 Geofabrik 存档首次下载中断，标准断点续传完成 65,742,554 字节并用 SHA 校验。`attempt1` 的路名过滤漏掉 994 个 `Unnamed road` 占位，错误报为 100%；修复 Git `0780a2f67dddb1a4629a54f7f2f506ac2aba7c0e` 后，`attempt2` 的覆盖数组与首次逐字节相同。保留首轮并只在本报告引用修正字段。
