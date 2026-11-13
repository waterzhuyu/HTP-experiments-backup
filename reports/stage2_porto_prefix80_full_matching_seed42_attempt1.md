## 完整终态核验（2026-11-14 05:04 +08）

全部597771条完成：TRAIN513770/VAL24223/TEST59778；匹配510902/24090/59457，失败2868/133/321（总3322）均保留。293个chunk、1465个文件SHA与聚合行数及12个源文件核验通过（6.428秒）；生产完整ID检查由不可变manifest认证，本检查未另行重放每条ID。原worker已退出，既有CPU编码队列已自动启动新E3-a前缀编码。报告 `reports/stage2_porto_prefix_terminal_check.json`。此为数据准备完成，未执行LLM预测/正式H2；下方运行中段落是历史快照。

## 最新阶段核验（2026-11-13T20:48:46.972319+00:00）

完整TRAIN513770及VAL24223已结束，251+12个chunk的1315个manifest/inputCSV/outputCSV/log/JSONL SHA与汇总行数全部一致。TRAIN匹配510902/失败2868，VAL匹配24090/失败133，全部失败保留。核验见 `reports/stage2_porto_prefix_phase_check.json`；TEST仍运行，整个实验不能标已完成。worker421864真实argv已核验。原始匹配不重跑，不新增实验ID。

下游已固定统一 `<match_failed>` 前缀，并将失败保留在目的地全样本分母；原启动快照的“策略未定”是历史描述。当前尚无真实目的地SFT或预测指标。Notion原卡同步完成。

以下保留原启动快照与完整方法。

# stage2_porto_prefix80_full_matching_seed42_attempt1

状态：running；CPU worker 421864；计划处理完整三分区，共597771条。当前快照 `{"train": {"status": "running", "samples": 2048, "expected": 513770, "statuses": {"matched": 2036, "unmatched_disconnected": 12}, "matched_points": 66638, "mean_matching_error_m": 8.314763938560471, "max_matching_error_m": 272.885}}`。失败匹配不丢样本，尚无模型任务指标或H2结论。源run.json持续更新，本报告为启动快照。

Git `dede53fa504edd06b5139e97794ec5b69ccc46f0`；seed42；启动UTC 2026-11-13T18:11:07.087438+00:00；实际输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_porto_prefix80_full_matching_seed42_attempt1`；日志 `artifacts/queues/stage2_porto_prefix80_full_matching_seed42_attempt1/worker.log`。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage2_match_run --mode full-prefix --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_porto_prefix80_full_matching_seed42_attempt1 --city porto --network /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_prefix_matching_engineering_seed42_attempt1/porto
```

结果JSON `reports/results/stage2_porto_prefix80_full_matching_seed42_attempt1.json`，原始产物只在4090s。完整方法和逐项变化表如下。

# 阶段二：仅基于保留 GPS 的前缀道路匹配

这是 E3-a/b/c 共用的数据准备和工程检查，不是 H2 质量实验。停止旧复现的最新用户指令继续有效；读取已完成 RQ/corpus 的 manifest 仅用于认证完整冻结数据来源，不启动复现或要求完成旧 SFT。

样本为一条原始 trip；prefix80 严格保留原索引 `[0:floor(4*N/5)]`，不插值、不补末点、不重排。只读取 raw parquet 的 traj_id、geometry、time，匹配器不能接收完整 cpath/opath、目的地标签或未来 GPS/时间。原始 N 和索引仅作审计。时间沿用逐点秒值；每条输出的 duration 必须等于保留时间戳的相邻差。原冻结分区 Chengdu TRAIN/VAL/TEST=516534/26058/60288、Porto=513770/24223/59778，seed42（匹配无随机采样）；TRAIN/VAL用户隔离保持，TEST与TRAIN原有车辆/道路重合不能宣传为外推无泄漏。

固定官方 FMM Git `19ef34e1f57ff2f2484231aa0d01dfffea986ec1`，未修改 C++；既有 Docker image SHA `9a34272bdf240d33c625350a3e2196f5b63bbbcecf4986fe50db17c9c2fe3c29`。每容器 CPU1、内存4GiB、无网络、无GPU、OMP线程1；同一chunk串行执行，以保持一输入一输出顺序。原程序无候选时丢失ID并写0，适配器只在已核验单线程、完整行数与相邻时间差后按输入顺序恢复失败身份，绝不把ID0当原始trip ID。每chunk2048条，所有失败显式保留，不以完整轨迹匹配结果回填，也不删样本。下游对失败的统一输入策略尚未预注册，因此匹配完成不能当作目的地任务已完成。

固定本地米坐标：R=6371008.8；(lon0,lat0)=原城市固定MBR中心；x=R*cos(lat0)*deg2rad(lon-lon0)，y=R*deg2rad(lat-lat0)。GPS与道路使用同一原数值坐标系；原数据地理基准是否WGS84/GCJ02未证明，不宣称做过datum校正。此小区域等距近似不通过TEST拟合。道路以edge_info原行号为0基ID，FMM ID=row+1；原有折线/方向不改变，不合并、不添加反向道路。按完全相同的端点坐标构造节点，诱导的有向edge adjacency须与原edge_graph所有边完全相同；GDAL导出后逐道路核验ID、节点和坐标（atol1e-6米/rtol1e-12）。

STMATCH全部固定参数来自其CLI默认值并显式传入：candidates=8、radius=300m、error=50m、vmax=30m/s、factor=1.5、reverse_tolerance=0；不使用XML不同默认值，也不按TEST调参。输出opath/cpath/tpath/pgeom/offset/error/length/duration。tpath给出各相邻观测点之间的完整道路路径，从0累计每段长度减1，恢复每个点在cpath中的精确 occurrence，避免重复道路最早/最晚猜测；逐段路径、端点、方向、投影距离、offset和原道路长度都检查。失败分无候选/不连通，保留原CLI日志/CSV。

预先定义工程通过标准：合成有向路线精确恢复、无候选失败正确关联、单点prefix不复制点、不连通显式失败、改变未观察后缀后CLI输入与结果逐值不变；两城全部静态道路拓扑/导出回读通过。正式数据准备通过标准：全冻结分区唯一覆盖、原始SHA前后相同、所有已匹配结果结构与单位校验通过；匹配率和距离是准备诊断，无H2通过阈值、无模型质量结论。工程合成点不是缩减正式训练/评测的pilot。

所有网络/原GPS/匹配CSV与JSONL留远端；本地/Notion仅小报告和聚合计数。每次独立attempt，失败不覆盖。`uv sync --frozen`；测试 `uv run --frozen pytest -q tests/test_stage2_matching.py tests/test_h1_views.py`：43 passed（13条既有Transformer警告）。运行前Git提交；运行命令、Git、解析配置、源/产物SHA由run.json自动记录。无encoder、降采样、token、量化器、decoder、初始化/冻结权重、loss、optimizer、lr、epoch、early stopping或gradient clip，均不适用；未执行GPS生成解码。

|方法组成|此前完整轨迹缓存|本次前缀匹配|变化|
|---|---|---|---|
|样本物理单元|一条完整trip|同一冻结trip的观察前缀|覆盖改变|
|视图构造与覆盖|全部点/道路|精确前80%原点后重新匹配|改变|
|输入特征与单位|原lon/lat与已有完整道路|保留GPS和秒；固定本地米坐标|改变，非仅截token|
|encoder/downsampling|不适用本准备步骤|不适用|无|
|token支持|不适用|不适用|无|
|quantizer/codebook|不适用|不适用|无|
|decoder/时间锚点|不适用|不适用；未执行GPS解码|无|
|初始化/冻结|不适用|不适用|无|
|reconstruction/VQ loss|不适用|不适用|无|
|新增loss与权重|无|无|无|
|数据/超参数|完整冻结分区seed42|相同分区；固定FMM参数上文|没有减少样本|
|对齐与指标|原全路段匹配|精确逐点occurrence、完整覆盖、匹配失败率/距离|准备诊断，不是H2|
