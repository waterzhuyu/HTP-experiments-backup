# E3′ 固定 10% 典型速度表及配对协议

两城各用固定 seed42 整轨迹 pilot10。Chengdu TRAIN/VAL 为 51,653/2,605 条，Porto 为 51,377/2,422 条。使用已经冻结的原生匹配产物、点级时间与 GPS。用 earliest 发生索引从原路线还原每个点的道路 ID。没有轨迹重采样。TEST 不进入这次拟合、标签或评价。

## 本次统计工序

1. 从点 i-1 到 i 用半径 6,371 km 的 Haversine 计算速度 v_i，后向时间为 Δt。只将 Δt>0 且 0≤v≤60 m/s 的间隔用于统计拟合。跨道路间隔归到终点道路，首点没有后向间隔。重复时间及统计筛除点仍在原轨迹中。
2. 按终点时间转 IANA 本地时区（成都 Asia/Shanghai，Porto Europe/Lisbon）再分工作日/周末 × 48 半小时。道路类型使用原 CSV 行号与静态 road_type/highway_type。统计原始均速为 Σ v_iΔt / Σ Δt。先全城，再按道路等级、等级时间桶、道路时间桶逐层对上级按 n/(n+20) 收缩，n 为有效间隔数。稀疏或未见路段沿等级回退。最终 typical 舍入为 FP32，并截在 1–60 m/s。
3. 写出并生成固定 TRAIN 表 SHA 后才打开 VAL 原生数据。TRAIN 和 VAL 均采用同一张表，逐 split 存精确 canonical ID、时间加权均值相对速度、低于典型速度一半的正时间比例和正时间总秒数。没有正间隔的整 trip 保留、前两项目标为缺失。预测用典型速度的均值、标准差及对数均值作为共同控制。低速比率是规则代理标签，不能作为交通拥堵真实标注。报告覆盖全部 ID、未见道路、未见/稀疏道路时间桶比例。
4. table 只包含聚合统计和道路类别，无 GPS 坐标或逐点原始时间。原始数据和用户 ID 留在 4090s。两个城市依次执行，nice/idle I/O 优先级，单线程，空 CUDA，和 E-detail 使用不同产物路径。每城各自保存源文件和程序 SHA、日志、运行状态、拟合与标签文件 SHA。

## 后续配对

选择完成阶段二的基线布局后，两个头一起加入相同的典型速度 decoder 条件。两组的独立变量是输入速度归一化，absolute 为 log1p(v / 1 m/s) / log31，relative 为 log1p(v / typical) / log31。首点和非正时间的速度输入为 0。每块条件取典型速度按后向正 Δt 加权的均值除 15 m/s，零总权重使用块内点典型速度平均。既有 GPS 重建参照保持原时间/原点对齐。若执行生成，typical 条件根据公开出发时钟和模型实际生成的道路/时间重新查询，不借用 VAL 参考轨迹的时间或道路。

同城两组复用数据、布局、尺度、训练预算、其余条件、辅助目标和初始参数规则。只在 TRAIN 拟合线性 probe 并用完整 VAL 量化可评估的标签。保留之前冻结的小样本筛选阈值作为 10% 配对门槛。逐层 PPL≥2、最大码占比<.95；GPS RMSE 增幅不超过 5%；四层 PPL 几何均值提高至少 5%，平均最大码占比不增加；relative_mean_speed 与 low_speed_time_fraction 的 MAE 各降低至少 5%。报告每个子项和无正时间分母。相同 decoder 条件的 absolute 才是配对对照；原无 prior 基线仅作参照。

## 当前工序方法差异

| 项目 | 当前统计运行 |
| --- | --- |
| 样本单元 | 固定整 trip；原生相邻后向区间为统计观测 |
| 视图构造 | 无增强、无多视图；原始点、时间与 occurrence 对齐 |
| 输入与单位 | GPS 经纬度、Unix 秒、道路 ID/等级，速度 m/s |
| 编码与降采样 | 未运行 |
| token 支持 | 未生成 token |
| 量化与码本 | 未运行 |
| 解码和 GPS 重建 | 未运行 |
| 初始化与冻结 | 无参数；原始匹配与 split 冻结 |
| 重构和 VQ 损失 | 不适用 |
| 新增损失 | 无；定值收缩 n/(n+20) |
| 超参和数据 | seed42 只用于原 split，统计确定性，单 CPU；时间桶 96、速度有效范围 0–60 m/s |
| 评估对齐 | canonical ID；同表 TRAIN/VAL 覆盖和低速/相对速度标签完整性，无模型质量结论 |

## 两城终态复核

两次正式统计 attempt2 均完成，并独立重新核对了冻结统计、SHA 和全部标签 ID。训练提交 8194fb07da54b2f34a77b76c01c8f2ae3e82a708，固定 10%、seed42、CPU 单线程。

| 城市 | TRAIN / VAL trip | 使用 / 排除训练间隔 | VAL 未见道路×时段间隔占比 | VAL 少于20样本间隔占比 |
| --- | ---: | ---: | ---: | ---: |
| chengdu | 51,653 / 2,605 | 2,919,319 / 736 | 19.94% | 76.99% |
| porto | 51,377 / 2,422 | 2,159,864 / 0 | 6.63% | 49.53% |

覆盖率分母是该城 VAL 的正时长间隔，稀疏道路×时段通过层级收缩回退。两城所有选中轨迹都有正时间。该工序未训练 tokenizer 或探测器。

成都 attempt1 在写输出清单时因缺少 SPLITS 导入失败。已保留产物。修复只改变终态清单和可复现调度，成都 attempt2 的统计表、TRAIN 标签和 VAL 标签均与第一次写出的文件逐字节相同。

| 城市 | 耗时 (秒) | 统计表 SHA256 | run.json SHA256 | 核验收据 SHA256 |
| --- | ---: | --- | --- | --- |
| chengdu | 121.73 | `477704c159fde7b477e4e78c6706e187935e5a0d4a8e54cade3acbb0edb265a5` | `f95c9bf0dc532c90307a7dc4cddb182fb26a2a85240651183f88badfe32bc7a2` | `d7c3cc4134083b1211dd455d709451ae036b638a0035d492043e57fab6d0949b` |
| porto | 201.49 | `a4df5621ca1b4683ae650adf4766edac5b4230f8125c9f2946ca1b744b2941a0` | `dc273e97f4254a056f235f5a09f830a9a313f70fbbfb18c0fe5054303eeccf78` | `7464458d01b8b0d1e971a66ec5fde8808d094312f02fb44373796192d65a16de` |

- chengdu 的运行 `artifacts/diagnostics/stage3_chengdu_e3prime_pilot10_train_prior_seed42_20261122_attempt2/run.json`，验收 `artifacts/checks/stage3_chengdu_e3prime_pilot10_train_prior_seed42_20261122_attempt2_verified.json`，验收 Git `0fb019723a1079d679112db8b6802b2f8abffc3c`。
- porto 的运行 `artifacts/diagnostics/stage3_porto_e3prime_pilot10_train_prior_seed42_20261122_attempt2/run.json`，验收 `artifacts/checks/stage3_porto_e3prime_pilot10_train_prior_seed42_20261122_attempt2_verified.json`，验收 Git `39cdd71dccdd1672b12d82b5da63040a0268496b`。

终态写出和配对数据组件的 8 项测试通过。

## E3-a 正式配对入口与两台服务器的输入

H2 原判据中成都 E3-c 的目的地结果低于 E3-a，本轮 E3′ 固定用 E3-a 为参考。证据为 `artifacts/diagnostics/stage2_h2_primary_destination_gate_review_seed42_20261122_attempt2/run.json`，SHA-256 `34cc5c2b1e0d413ecb6b392d57125819bd7c3a3535de9c88844e4e70029e0784`。两城 E3-a 真实工程配对均通过，训练和 VAL 继续使用各自独立认证的 TRAIN 典型速度表。

`scripts/run_stage3_e3prime_pilot10_pair.sh` 接受城市、实际空闲 GPU 和独立 attempt。两个速度臂在同一主机同一显卡使用各自输出并各覆盖完整选中 TRAIN，100 轮及 2,600 次更新。两臂完成后，CPU 认证优化器日志、同一顺序、物理分母和最终 checkpoint，对 TRAIN 拟合韵律 probe，在完整 VAL 对齐评分。GPU 正式训练和最终评分仍待派发。入口在 4090s 的 Git 为 `57853646537aa912cdac10bfa85c01685d20e72b`，3090s 为 `4551cddb1349393953ff9bf98955fb5e1ffa4037`，两处脚本 SHA-256 均为 `f5c9af8ca590192e71179dd21faaa23a8104df14a2d5c9b80561592d0b9eec76`。

```sh
cd /workspace/guozuyu/HTP-full-reproduction-20261113
bash scripts/run_stage3_e3prime_pilot10_pair.sh --check chengdu 0 20261122_4090s_attempt1
bash scripts/run_stage3_e3prime_pilot10_pair.sh --check porto 0 20261122_4090s_attempt1
```

4090s CPU 以正式数据读取函数重放 TRAIN 速度表、全 TRAIN 的容量和 TRAIN/VAL 标签，成都覆盖 51,653/2,605 条，Porto 覆盖 51,377/2,422 条。两城所有 TRAIN 轨迹均通过单轨迹容量检查，所有轨迹的连续标签有正时长。检查 `artifacts/checks/stage3_e3prime_e3a_pilot10_primary_readiness_seed42_20261122_attempt1.json`，SHA-256 `217d1b6aa74eb291972a042e24164bb669351f4eeeed3a2c335945e576e2c497`。使用 `released_train_table`、`load_prior`、`audit_single_trip_capacity` 和来源证据重校验，CPU 单线程、零优化步。E3′ 组件测试 8 项通过。

3090s 已接收两城先验、标签、双臂工程回执和 H2 元数据共 13 个认证文件，141,156,079 字节。原生读取首轮发现缺少两城原生缓存与预处理账本，失败回执 `artifacts/checks/stage3_e3prime_e3a_pilot10_backup_readiness_seed42_20261122_attempt1.json`，SHA-256 `7ba5280e7e6fd3a3b494be66df87ecf8d927d9215b06375f2b4e827568cdc499`。提交 `3ac6faa9d437faa5a78e6f6d522437d30f2ae60b` 的客户端 `python3 scripts/transfer_stage2_pilot10_native_sources.py` 从 4090s 独立校验并传输 34 个必要来源文件，包括 TRAIN/VAL 预处理和已归档的对齐缓存，合计 3,605,331,929 字节。3090s 上复用本地原始 `traj.parquet`、路网和道路嵌入，持有原始路径和预期 SHA。传输完成后接续同一 CPU 检查的第二个独立 attempt。两城保持 TEST 封存。

## 冻结拥堵与异常停车分类

正式配对评估追加两项冻结规则任务。原 stage4 标签证书和协议绑定相同城市、相同整 trip TRAIN/VAL 列表、相同 TRAIN 速度表。拥堵以低于同路段时段典型速度一半的观测时间占比大于 50% 定义。异常停车按冻结的 0.5 m/s、30 m 路口排除、连续时长超过 60 秒规则，长间隔按两倍原生 cadence 截断。

两臂与仅先验控制对照都用相同监督支持的行。特征为每条轨迹四层各归一化的 RQ 直方图加相同的 3 个先验协变量。标准化仅用有标签 TRAIN，确定性 L2 logistic（C=1、lbfgs、类别权重平衡）在同一冻结 VAL 以 0.5 阈值输出类别。保留无标签请求数、负正例支持、混淆矩阵与 Macro-F1 等分数。平衡准确率和 AP 的计算需要 VAL 两类均有样本。数值门槛以原连续指标协议为准，规则分类输出独立字段。

| 城市 | 受试 TRAIN / VAL | 工程拥堵 VAL 正例 | 工程异常停车 VAL 正例 | 完整 VAL 拥堵 / 异常停车正例 | 完整 VAL 停车不可观测 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chengdu | 64 / 32 | 1 | 3 | 102 / 171 | 3 |
| Porto | 64 / 32 | 0 | 2 | 82 / 157 | 0 |

两城各复用原 E3-a 两臂 2 更新的 CPU 工程 checkpoint。成都绝对与相对的拥堵、异常停车 Macro-F1 分别同为 73.33%、72.56%。Porto 分别同为 48.39%、46.67%，拥堵 AP 不可估计。该结果用于工程接入核验，正式模型需要完整 TRAIN 训练和完整 VAL 评分。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 ionice -c 3 uv run --frozen python -m htp_reproduction.stage3_e3prime_pilot10_paired_evaluation --absolute artifacts/diagnostics/stage3_chengdu_e3prime_e3a_absolute_pilot10_training_engineering_seed42_20261122_attempt1 --absolute-sha256 b039f9c66d65d8ae045f4434d9676989de04e46e8deedf4bd102aaaf0ff5c0cd --relative artifacts/diagnostics/stage3_chengdu_e3prime_e3a_relative_pilot10_training_engineering_seed42_20261122_attempt1 --relative-sha256 b0bd353d2a611341a64177d49ca7dab326c3ba58076573816849a20cfeefe0a4 --rhythm-probes --output artifacts/diagnostics/stage3_chengdu_e3prime_e3a_rhythm_paired_evaluation_engineering_seed42_20261122_attempt1
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 ionice -c 3 uv run --frozen python -m htp_reproduction.stage3_e3prime_pilot10_paired_evaluation --absolute artifacts/diagnostics/stage3_porto_e3prime_e3a_absolute_pilot10_training_engineering_seed42_20261122_attempt1 --absolute-sha256 7ac1a247da843b69f9237a03a930cc2f1470f5326aa423467125729d0acdea7a --relative artifacts/diagnostics/stage3_porto_e3prime_e3a_relative_pilot10_training_engineering_seed42_20261122_attempt1 --relative-sha256 7bce62cc15204eab993b430e5d9fd9de1b626e7bac5db56ee18760374339c165 --rhythm-probes --output artifacts/diagnostics/stage3_porto_e3prime_e3a_rhythm_paired_evaluation_engineering_seed42_20261122_attempt1
```

工程运行 Git `be5148ac9dcdcf233346601f66e9482ad19ca464`。成都 run.json / metrics.json SHA-256 分别为 `b86d7aae64de1895a884ab1e5bba0f1dd02abb929cad23eef17930be09fdbc39` / `a584060e5a5898079719c44b47682fe8792408478f6d1d014048933d4314253a`。Porto 为 `8e56fc003a8c055e4e62909594f1652acbc0cf2a52fcf42598d32e6b4a43522b` / `7d682348573c6a10bbde6b31f021057bf2c2b00d49e96da2a3c430cc1eb15210`。正式入口预检 Git 4090s `3defd407ba62e075605779dcefcde663e312d07b`、3090s `51621c736d36a1c1c9c1db1c04527ef4246ace6e`，脚本同为 SHA-256 `306de1555ae9222a3115463d613e35dbce1fb9fb4947fef9d2b3c159d73ead82`，两台均通过完整标签读取。备机新增 10 个 SHA 核验的标签、协议和终态文件，合计 7,207,268 字节。

## 3090s 独立数据读取通过

原生文件首轮回传的 34 项均核验通过。第二次读取发现缺少两城固定抽样的 `train/validation_positions.npy` 与 `train/validation_raw_rows.npy`。失败回执 `artifacts/checks/stage3_e3prime_e3a_pilot10_backup_readiness_seed42_20261122_attempt2.json`，SHA-256 `9e396a45fd3f3091ee967a1a2553be951cdb81c8dac3fe03a0313202e956a72b`。传输 Git `d965ccc1303e594a5402c842f0f20bc486e1a774` 复核 46 项，只发送缺少的 8 个索引文件。

3090s 读取验收第三次通过。运行 Git `51621c736d36a1c1c9c1db1c04527ef4246ace6e`，回执 `artifacts/checks/stage3_e3prime_e3a_pilot10_backup_readiness_seed42_20261122_attempt3.json`，SHA-256 `0f9e1cf8deb8392117240de00f725424f97f227b6420a0455d48c9663431bd51`。成都实际 TRAIN/VAL 51,653/2,605，Porto 51,377/2,422；两城所有 TRAIN 样本均符合模型单轨迹容量，两城的连续探测目标支持分母与主机一致。等待首个可用的实际空闲 GPU。
