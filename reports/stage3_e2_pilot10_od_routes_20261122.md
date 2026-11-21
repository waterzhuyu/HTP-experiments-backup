# E2 给定起终点的道路路线与双向转移基线

## 目标与数据

Chengdu TRAIN/VAL 51,653/2,605，Porto 51,377/2,422。沿用固定 10% 整 trip、seed42、按 canonical ID 验证，TEST 封存。对照在同一目标图逐条给相同公开首尾道路；模型没有看到目标真实路线长度、中间因子、GPS 或时间。异城臂只交换 TRAIN 学来的四元组转移表，同城因素和 road ID 两臂各自只用同城 TRAIN。

D5 来源核对：HTP 原论文 §A.2 的 Chengdu 脚注指向 DataCastle/PKBigData，论文报告 10 s 采样、载客轨迹数据与 39,503 条道路。滴滴官方开放资料将其 GAIA 西安集标为滴滴快专车平台的部分区域订单轨迹。依 Notion D5 规则，正式迁移采用 Porto 内部分区。此运行的 Chengdu↔Porto 是额外的异源通用性筛选，不代替正式分区。当前 HTP 数据目录无西安数据。

[HTP 原论文附录 A.2 与表 4](https://arxiv.org/html/2605.30014v1#A2) · [滴滴公开报告](https://img-hxy021.didistatic.com/static/outreach/158371623488634c072dc368a4c9ab20cc85252d04421.pdf)

## 方法

| 方法组成 | Baseline | 本次实验 | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | 一条原始道路序列 | 同一原始 `cpath` 整 trip，首尾道路为公开输入，只在评分时读取中间道路和长度 | 相同 |
| 视图构造与覆盖范围 | 冻结原生整 trip | 不做 GPS 重采样；训练统计使用原序列每一有向相邻道路，验证用完整 canonical ID | 相同 |
| 输入特征与单位 | 道路 ID、最短路长度米 | 固定四因子长度档（10、25、50、100、200、500 m 切点）、8 个居中 45° 方位加未知、入度与出度各截断在 4 | 输入道路表示 |
| encoder/downsampling | 不适用 | 静态分箱，无神经 encoder 或下采样。训练计数相邻完整四元组 | 计数表键 |
| token 时间/空间支持 | 每个道路 occurrence 一个 ID | 每个道路 occurrence 四个有类型符号，联合做相邻四元组统计；不设物理时间锚点 | 词表大小和码长 |
| quantizer/codebook | 原每城道路 ID | 静态 26 种有类型符号，连续长度与方位手工分箱，无可训练码本 | 静态词表 |
| decoder 与输出时间锚点 | 目标有向路网 Dijkstra | 共用同一张目标图、OD-only；输出变长道路列表。精确成本见下文。未执行 GPS 解码 | 成本，图求解相同 |
| 初始化与冻结模块 | 每城冻结静态图 | 异城臂冻结源城 TRAIN 计数，目标城只使用静态道路几何、拓扑、请求当前 OD；不做校准 | 计数来源 |
| reconstruction/VQ loss | 不适用 | 不适用，无原点重建或 VQ | 无 |
| 新增 loss 与权重 | 不适用 | 不做梯度训练；TRAIN 邻接计数为经验频率；Dijkstra 最小化受约束路径代价 | 优化目标只在推理期 |
| 训练数据与超参数 | 同城 ID 计数使用同城 TRAIN | 同城因素用同城 TRAIN；异城计数只用对侧 TRAIN；加一平滑、每边 ε=1e−9。固定整 trip 10%，seed42，4090s CPU 单线程 | 跨城不更新 |
| 评估对齐与指标 | 真值完整道路序列 | 比较全序列，含重复 occurrence 和有向转移；端点正确与邻接逐条检查。报 exact、有向转移/道路 occurrence F1、路数/米误差、合法率 | 相同 |

最短路长成本为后继道路米长。三个频率臂对每条候选有向边 i→j 使用 `−log((C[s(i),s(j)]+1) / Σ_{k∈succ(i)}(C[s(i),s(k)]+1)) + 1e−9`。`s(i)` 为道路 ID 或完整有序因子四元组。只在目标路网合法后继上归一化，CSR 邻接有序，SciPy 1.15.3 的 Dijkstra 每批 32 个唯一公开起点复用前驱。重复 OD 共享该臂的同一输出。起终点相同时输出单道路，本次两城 VAL 没有此类样本。

覆盖与合法率以全部 VAL 为分母。exact 要求全列表相同。道路和有向转移的 F1 是每 trip `2 * 多重集交集基数 / 两表长度之和` 的均值；无法生成给 0。路长 MAE 是预测与真值道路长度和的绝对差，仅成功预测计入；完整结果也包含 road occurrence 数误差。原方案未冻结具体数值阈值，本次保留所有臂，不按此轮结果选择模型。

## 结果

| 城市 | 解码成本 | 完整路线 exact | 道路 F1 | 有向转移 F1 | 路长 MAE (m) | 合法率 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| chengdu | 最短路长 | 730/2605 (28.02%) | 0.6226 | 0.5652 | 570.41 | 100.0% |
| chengdu | 同城 road ID bigram | 1262/2605 (48.45%) | 0.7612 | 0.7259 | 458.10 | 100.0% |
| chengdu | 同城共享因子 bigram | 896/2605 (34.40%) | 0.6766 | 0.6283 | 709.05 | 100.0% |
| chengdu | 异城共享因子 bigram | 375/2605 (14.40%) | 0.5067 | 0.4326 | 1866.04 | 100.0% |
| porto | 最短路长 | 508/2422 (20.97%) | 0.5654 | 0.5312 | 714.41 | 100.0% |
| porto | 同城 road ID bigram | 1118/2422 (46.16%) | 0.7105 | 0.6899 | 756.46 | 100.0% |
| porto | 同城共享因子 bigram | 984/2422 (40.63%) | 0.6740 | 0.6507 | 827.75 | 100.0% |
| porto | 异城共享因子 bigram | 105/2422 (4.34%) | 0.4119 | 0.3577 | 1732.23 | 100.0% |

同城共享因子相对最短路长度改善完整路线 exact，但相对同城 road ID 在成都低 14.05 个百分点、Porto 低 5.53 个百分点。源城市 bigram 在成都和 Porto VAL 的 exact 为 14.40% 和 4.34%，均低于最短路；两城合法率 100% 来自共享目标图约束。结果仅支持对该计数模型及本次 OD 条件的判断。后续用同预算 Qwen SFT 验证神经生成，保留本次计数基线。

## 执行与可核验产物

2026-11-22 03:32:19 CST 完成。4090s，仓库 `/workspace/guozuyu/HTP-full-reproduction-20261113`。Git `3d5f0288292a821f5e7b425bfb0f50ccacdcd711`，锁定环境，seed42、CPU、无 GPU。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  ionice -c 3 nice -n 10 uv run --frozen python -m htp_reproduction.stage3_e2_pilot10_od_routes \
  --chengdu-manifest artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 \
  --chengdu-sha256 f5b582f4bc7cbc37d77d5787205b9009e6652b5e378acfb9e61cc1b373a08ab6 \
  --porto-manifest artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 \
  --porto-sha256 48133cc4b11794044318fdf5ea21f481630619e52813b707a6652409a9285c25 \
  --output artifacts/diagnostics/stage3_e2_pilot10_od_routes_seed42_20261122_attempt1
```

输出 `artifacts/diagnostics/stage3_e2_pilot10_od_routes_seed42_20261122_attempt1`，日志 `artifacts/logs/stage3_e2_pilot10_od_routes_seed42_20261122_attempt1.log`，run.json SHA-256 `4401abe9553c284f8287dacb4341bdf596910a49a36bf73a6c5d6880c0b90aa8`。

- `chengdu_validation_routes.jsonl` SHA-256 `e0a39dec6b949013ebeea4dfbcc95787393d68d02a61fc754ce83df03bb0d575`。
- `chengdu_train_factor_bigrams.json` SHA-256 `efa6cc4d3d84c3581741ab128ac748d4794d28c2ddbe725af43da9e1df3990ee`。
- `porto_validation_routes.jsonl` SHA-256 `747e1d91e00e7564ec189b373f4bc7cfde0828a7632a04e71439f821939f57fb`。
- `porto_train_factor_bigrams.json` SHA-256 `4ef85f079ffeb615e509a141ffc99d63961de52a51ea33dec8791757f0553e59`。

固定 5 个针对方向、端点、变长及转移计数的单测通过。实际输出另用真实原始 `cpath`、冻结的 ID 和路网复算所有指标。对每城 TRAIN 的相邻四元组完整重计，分别核验 15,349 与 10,224 条非零键。没有失败或重跑。
