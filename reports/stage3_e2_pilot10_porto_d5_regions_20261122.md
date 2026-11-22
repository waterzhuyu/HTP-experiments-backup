# Porto E2｜D5 东西分区冻结与路线迁移计数基线

## 研究问题与分区

D5 源核对后，按原方案使用 Porto 内部分区。以冻结静态路网的 WGS84 bbox 中点经度 −8.62259505° 划分东西，在市域中心纬度 41.16286865° 按局部米制换算，向两边各留 250 m 隔离带。整条道路折线的最大经度 ≤−8.625581473629001° 为西，最小经度 ≥−8.619608626371° 为东。其它 575 条道路剔除。一个整 trip 只有当原 `cpath` 每个 occurrence 都在同侧时才纳入。

使用原 fixed 10% Porto 整 trip 的 51,377 TRAIN 与 2,422 VAL。跨区或触缓冲道路剔除 27,738 TRAIN、1,281 VAL。训练两区等量 8,121 个 trip，东区由符合条件的 canonical ID 排序后用 NumPy default_rng(42) 无放回抽样；西区全部保留。验证保留符合条件的完整 1,141/2,422 条，TEST 封存。匹配单位是 trip，两区道路转移观测量仍不同。

| 区域 | 道路数 | 符合条件 TRAIN | 匹配后 TRAIN | 匹配后转移数 | VAL |
| --- | ---: | ---: | ---: | ---: | ---: |
| 西 | 4860 | 8121 | 8121 | 328998 | 368 |
| 东 | 5102 | 15518 | 8121 | 311429 | 773 |

## 方法

| 方法组成 | Porto 全市同任务基线 | 本次分区 | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | 原连续路段 `cpath` 的整 trip | 额外要求全部道路的折线在同一侧 | 采样资格 |
| 视图构造与覆盖范围 | 原生完整路线，无增强 | 保留完整原生序列，排除跨区或有缓冲道路的 trip | 地理范围 |
| 输入特征与单位 | 公开首尾 road ID、长度米、方位和截断入/出度 | 同特征，静态几何用经度与米换算固定分区 | 分区输入 |
| encoder/downsampling | 相邻四元组经验计数，无 encoder | 同计数定义 | 无 |
| token 时间/空间支持 | 每 road occurrence 四个静态因子 | 同一套 26 个有类型符号 | 无 |
| quantizer/codebook | 静态分箱 | 与全市相同 | 无 |
| decoder 与输出时间锚点 | 有向图 Dijkstra；输出变长 road ID，无 GPS 解码 | 限制在目标区有向诱导图。仍未执行 GPS 解码 | 图支持 |
| 初始化与冻结模块 | 静态路网，跨城臂冻结源 TRAIN 频数 | 跨区臂只在源区 TRAIN 计数，零目标统计更新 | 训练域 |
| reconstruction/VQ loss | 不适用 | 不适用 | 无 |
| 新增 loss 与权重 | 不适用；加一平滑负对数转移＋1e−9 每边 | 相同 | 无 |
| 训练数据与超参数 | 域内全部 TRAIN | 8,121 条/区，seed42，CPU 单线程，无拟合优化器 | 匹配预算 |
| 评估对齐与指标 | canonical trip、exact、道路和有向转移 F1、路数和米 MAE、合法率 | 同规则，西 368/东 773，端点后无真实路线信息进入推理 | 地理分区 |

三个计数臂在目标道路 i 的合法后继内归一化 `C[s(i),s(j)]+1`，负对数加 1e−9 作为边成本。路长臂按后继的长度累加。西→东、东→西独立打分。四组共享相同目标区、公开端点和完整 VAL 分母，未见目标路线长短或内部因子。报告 per-trip 多重集 F1 与绝对米数等指标；无预先冻结的数值门槛。

## 结果

| 目标区 | 成本 | 完整路线 exact | 有向转移 F1 | 路长 MAE (m) | 有向路网合法率 |
| --- | --- | ---: | ---: | ---: | ---: |
| 西 | 最短路长 | 65/368 (17.66%) | 0.5212 | 514.91 | 100.0% |
| 西 | 同区 road ID | 163/368 (44.29%) | 0.6501 | 710.78 | 100.0% |
| 西 | 同区共享因子 | 158/368 (42.93%) | 0.6412 | 705.13 | 100.0% |
| 西 | 对侧共享因子 | 23/368 (6.25%) | 0.3569 | 983.96 | 100.0% |
| 东 | 最短路长 | 201/773 (26.00%) | 0.5802 | 491.61 | 100.0% |
| 东 | 同区 road ID | 367/773 (47.48%) | 0.7122 | 465.54 | 100.0% |
| 东 | 同区共享因子 | 328/773 (42.43%) | 0.6750 | 489.91 | 100.0% |
| 东 | 对侧共享因子 | 41/773 (5.30%) | 0.3872 | 962.06 | 100.0% |

在同一目标子图上，异区因子的 exact 西区 6.25%、东区 5.30%，均低于最短路长；同区道路 ID 分别 44.29%/47.48%，同区因子 42.93%/42.43%。全部预测合法来自目标子图约束。这个负结果针对无梯度的计数转移模型和完全在区内的路线。已保存固定分区供同预算 Qwen 与邻接约束生成测试。

## 复现

4090s，工作目录 `/workspace/guozuyu/HTP-full-reproduction-20261113`，CPU，2026-11-22 03:37:17 CST 完成。运行 Git `b06ef257d2736608fee164afea8de9c1a51afcbb`。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ionice -c 3 nice -n 10 \
  uv run --frozen python -m htp_reproduction.stage3_e2_pilot10_porto_regions \
  --porto-manifest artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 \
  --porto-sha256 48133cc4b11794044318fdf5ea21f481630619e52813b707a6652409a9285c25 \
  --output artifacts/diagnostics/stage3_e2_pilot10_porto_d5_regions_seed42_20261122_attempt1
```

日志 `artifacts/logs/stage3_e2_pilot10_porto_d5_regions_seed42_20261122_attempt1.log`。输出 `artifacts/diagnostics/stage3_e2_pilot10_porto_d5_regions_seed42_20261122_attempt1`。run.json SHA-256 `d6ac755889e11178b6155bd43712aa7a487b80e3be873117fcc929c0e7159e92`。

- `west_train_factor_bigrams.json` SHA-256 `b01a6f441f09dad799d63130ae4559797fe570eed234a62569adc9cef6fc1402`
- `east_train_ids.npy` SHA-256 `302423f77461ee62e2a6fa6e07a5d59ab15e667d8be5bdcb4bcf93b457f4f34e`
- `road_region.npy` SHA-256 `45688c5f4872b78f09d06d0e1df53754996613d33923bab70646056981a89905`
- `porto_east_validation_routes.jsonl` SHA-256 `84d53e562a7b2a4438e7dae1087b79698bd8188422565a04e4911bd7dab56de6`
- `east_validation_ids.npy` SHA-256 `65150eb6365b9459df0250b09f43382a81dd47bb10446746a7688b83efd9a076`
- `east_train_factor_bigrams.json` SHA-256 `fd0c1c090ef35d8354ce236e6dadcd04693b7bbb19a319feac219fdffa5d22ad`
- `west_validation_ids.npy` SHA-256 `e37e21d7860293c6966b9579a726f11d78b2f4f788126dfbe80027ba475b7d97`
- `porto_west_validation_routes.jsonl` SHA-256 `5bcff88b7a3f502606d23e4f04be8b33d48aeeeed0afe7413eb07be2b133d6fa`
- `west_train_ids.npy` SHA-256 `add3b2e809337a60abfcddff57c80a5db7872df787b1f4fdc83921438aa55154`

7 个针对切分、预算与图解码的代码测试通过。独立读取原几何与全 `cpath` 重算路段分区、全部 1,141 条 VAL、匹配 TRAIN IDs 和预测有向邻接，核对全部输出哈希。无失败或重跑。
