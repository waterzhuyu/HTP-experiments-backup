# 10% 生成GPS与质量评价组件记录

实现Git `fa7ebdd836eb64d290c0edbefee3e7bfe2b5701b`；107项相关测试16.23秒通过、20条既有Transformer优化提示，两个CLI帮助通过。首轮12通过/1测试夹具NameError已修正；没有生产失败或重试。

只自己的10% E3-a/b/c raw/SFT/RQ来源，选中TRAIN归一化、CPU1线程FP32 batch1；生成支持恢复GPS，独立消费者核对全ID/SHA/grammar/时间/多road packet一致率和账目，独立评分保留全部所选VAL失败分母。无实际生产解码/评价、无新运行卡或队列、无正式质量结论。

监控 2026-11-14T07:01:07.504460+00:00：ChE3c pilot10 56/100epoch、1465updates，真实argv/cwd/父进程与源码SHA通过；epoch56 checkpoint SHA `43599e895dfaf9b0b00f57720b0ac3838c453ee834ac68536a7d7a22c61a4adc`通过（仅SHA，无tensor重载/resume）。队列1launch，0/8空闲；旧取消/失败输出保留。

测试命令：`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' uv run --frozen pytest -q tests/test_stage2_pilot10_generation.py tests/test_stage2_generation_decode.py tests/test_stage2_generation_metrics.py tests/test_stage2_codec.py tests/test_stage2_pilot10_inference.py`。详细测试边界、来源和12项差异见下文与JSON；合成组件验证不算实验。

下一步：为已实现10%下游建立独立认证/编码/task/SFT/VAL调度，自己的100epoch完成后才能执行；继续阶段三四10%来源适配、阶段二选择与公平预算/数值gate。现有来源/编码/task/SFT/raw/GPS组件勿重复开发，不恢复旧全量队列。

# 阶段二 pilot10 生成 GPS、独立消费与质量评价

本组件只支持固定 10% TRAIN/VAL、seed42 的 E3-a/b/c given_route。它是工程实现，不是生产推理完成或质量结论；没有新队列、自动重试、resume、TEST 或全量派发。必须先有自己的100epoch10% tokenizer、真实编码、任务语料和逐行终态、完整两轮10% SFT 与 passed CPU 终态，以及已完成的 selected-VAL raw 预测。不能用旧全量模型/答案/code，也不恢复独立 HTP/Table1/H1 门槛。

## 来源、人口与正常化

`stage2_pilot10_generation_decode_run` 显式接受 city/variant/task、raw inference、SFT 与 CPU terminal、tokenizer、population manifest、encoded、corpus、task terminal 和两城 cap populations。`Pilot10PredictionSource` 认证上述同源链、producer Git/全部SHA、选中TRAIN cap 和实际SFT target长度、raw预测分片/ID/text/EOS/cap/批账目；不能由解码文件自行指定另一个可信 raw 来源。给定路线以外的任务拒绝。

人口沿 `stage234_pilot10_seed42_v1`：原 TRAIN/VAL 各自按 SHA256(policy|city|split|traj_id) 排序取 floor(N/10)，全任务共用 canonical ID。成都51653/2605，Porto51377/2422；不缩每条 GPS，原 TRAIN/VAL 用户隔离保留，不声称道路隔离。没有 TEST 样本入口。

`decoder_assets` 重新加载自己的 `load_terminal_pilot10`，要求 provenance 与实际 SFT/raw 所用 tokenizer 完全相同、manifest 和归一化一致。冻结 eval、全部参数 CPU FP32。GPS逆变换严格使用模型已认证的 selected TRAIN `prepared.normalization == population.normalization`，fit scope 必须为 `selected TRAIN only`。不读取旧全量 `z_score.json`。静态 `rn/edge_info.csv` 和模型 mbr 经来源SHA认证；加载阶段可认证原数据文件SHA，不能把参考逐点值传入实际生成函数。历史native cache训练时未单独pin manifest的局限继续保留。

## 仅依赖生成输出的 GPS 还原

CPU1线程、FP32、batch1、无GPU、无梯度。共享既有 `EmittedDecoder`/`decode_row`，每条函数只收到 traj_id、实际 answer_text、公开 given_route、EOS/cap 标记。不存在参考点数/时间/真实终点/逐点road参数；不会用真实轨迹插值、填补或修复。

- E3-a：严格原legacy grammar，四层RQ索引范围32/64/128/256，dim64；从生成 tuple 数和三位 stride parity 反推N，沿三层stride2 decoder和公开route静态特征还原。相对时间 `arange(N)*cadence`，无segment-road一致率。
- E3-b：原8点块，每个生成tuple携带 n∈1..8；逐块解码，生成点总数为各n之和，时间为全局均匀 cadence。空road支持保留；允许grammar已有的多road packet。
- E3-c：每个生成road块携带dur类别，用冻结duration代表秒数D和公开cadence恢复点数。第一非空块 D>0 至少2点，intervals=floor(D/cadence+.5)，点数=max(2,intervals+1)，时间linspace(0,D)；D=0为1点。后续块 max(1,intervals) 点，时间cursor+D*(1..n)/n。零D重复时间保留，空road块无输出点。没有真值时长/点数对齐。

公开cadence成都10秒、Porto15秒。GPS沿原模型预测的道路进度和偏移以及静态road geometry，用原vendor两条逆变换语句恢复经纬度（度）；使用选中TRAIN的percent-distance/dx/dy均值与标准差。输出road为模型解码结果，不替换为真值逐点匹配。B/C segment-road agreement 是逐点解码road属于该生成块road packet的比例，不能把多road packet错当单个road。

固定操作上界MAX_POINTS=65536，独立于VAL/TEST拟合；超限、语法错误、无EOS触cap、非有限模型输出、越界坐标等明确模型无效保留原因和null数组。MemoryError等工程异常仍使attempt failed，不伪装为无效生成或静默跳过。每1024行Parquet分片及尾片，所有选中VAL ID恰好一行，失败不重采样。保存点数、重复时间间隔、segment agreement、CPU decode秒数，LLM inference秒数另列。

## 独立产物消费

`Pilot10DecodedSource` 要求调用者显式 raw/SFT/CPU终态及全部source绑定。重新认证raw/SFT链和producer Git源码，不只检查当前文件SHA；检查完整选中VAL、population/normalization、CPU1/FP32来源、batch1、输出owned路径和1024+尾文件清单/全部SHA。逐行与raw同步读取，重解析生成grammar，复核ID/EOS/cap/token数、null失败分类、有限GPS/road/时间形状、生成支持点数/时间/重复时间和多road packet一致率。全量耗尽后才核对status/failure/coverage/点数/CPU耗时和raw批账目。

该独立消费者不重新执行RQ/decoder，也不独立重新计算合法token后的GPS数值或数值失败；这些依赖已认证生产链。既有raw消费者也不重跑logits。SHA和语义核验范围不能夸大为独立数值复现。

## 独立选中 VAL 评价

`stage2_pilot10_generation_evaluate` 先认证completed raw/decode来源，随后才读参考。沿真实 `traj.parquet` 的物理row位置取manifest所选VAL，逐条比对原traj_id，跳过没有所选行的row group；只构造选中行的geometry/opath/time，按canonical ID排序要求精确覆盖。原Parquet row group可能物理包含其他分区行，但不构造或评价未选中轨迹，不创建TEST参考集。源SHA前后检查，参考数据只进入评分阶段。

共享 `score_generated_population`：所有选中参考 vs 所有请求输出，不能只保留成功ID交集。HTP8原函数（T/S/Radius/PR原km JSD，G/R density cosine与原top100 pattern非标准F1）保持语义，只有生成GPS按原代码round6位；PR-Wasserstein另报米。空间分布由全部选中参考和有效生成几何组成，必须同时报告coverage；全失败八项和PR-W为null，单点无S_dist时明确null，不捏造0误差。无效、零时间、无interval均保留完整物理分母。

物理指标使用未round GPS、相对生成时间或原参考秒。速度阈值/箱不从VAL拟合：speed m/s `[0,.1,.5,1,2,3,5,8,12,20,30,45,60,90,inf]`；最长stop秒 `[0,1,10,30,60,120,300,600,1800,3600,inf]`，停车≤0.5m/s；点数 `[0,20,40,60,80,100,120,160,200,256,512,inf]`。每trip等权全人口扩展JSD含failure、invalid-time、no-interval类别；正时间interval条件速度诊断另列。零时间不加epsilon、不删trip。完整公式与原指标细节沿 `stage2_generation_evaluation_protocol.md` 的指标段落，其旧全量/TEST人口与命令不适用于本组件。

记录实际generated tokens、LLM推理/CPU解码/评分耗时。共同cap不代表等实际token/FLOPs/时间；`actual_budget_matched=false`、`formal_hypothesis_result=false`。本组件不选择阶段二赢家，不放行阶段三科学gate，不使用质量数值作为临时调参后验门槛。

## 12项差异表

| 方法组成 | 原阶段二全量入口 | 本组件 | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 整trip | 同；固定10%整trip | 数量变化 |
| 视图与覆盖 | native given_route全VAL | 固定所选VAL全部请求，包括失败 | 分母变化 |
| 特征与单位 | 生成token、公开route、静态road；GPS度/时间秒 | 同；归一化只选中TRAIN | 拟合人口变化 |
| encoder/downsampling | 自己全量E3a/b/c模型 | 自己100epoch10%模型；无encoder前向 | 模型来源变化 |
| token时间/空间支持 | A三stride2；B8点/n；Croad/dur | 同；时间与点数仅生成支持 | 无 |
| quantizer/codebook | 四层32/64/128/256，dim64 | 同；只读取自己10%码本向量 | 来源变化 |
| decoder/时间锚点 | 原variant decoder，生成相对0时间 | 同；原逆变换，所选TRAIN归一化 | 拟合人口变化 |
| 初始化与冻结 | 最终RQ/SFT全冻结 | 自己10%模型精确加载FP32CPU冻结eval；无warmstart | 来源变化 |
| reconstruction/VQ loss | 解码/评价无loss | 不适用，无训练/optimizer | 无 |
| 新loss/权重 | 无 | 无 | 无 |
| 数据/超参数 | 全VAL，CPU1/batch1/seed42 | 所选VAL，同参数；TEST/full关闭 | 分母变化 |
| 对齐与指标 | HTP8、PR-W米、扩展物理分布 | 同；原物理位置核对选中ID，完整失败分母 | 来源认证/人口变化 |

## 运行与验证边界

先提交实现，output为不存在的新独立attempt。解码命令模板：

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
uv run --frozen python -m htp_reproduction.stage2_pilot10_generation_decode_run \
 --city <city> --variant <E3-a/b/c> --task given_route \
 --sft-run <own_pilot_sft> --verification <own_sft_cpu_terminal> \
 --tokenizer <own_100epoch_pilot_tokenizer> --manifest <own_population> \
 --encoded <own_pilot_native_export> --corpus <own_pilot_task> --task-verification <own_task_terminal> \
 --chengdu-manifest <Ch_population> --porto-manifest <Po_population> \
 --inference-run <own_completed_pilot_raw> --output <new_owned_decode_attempt>
```

评分同样全部显式来源参数，改模块为 `htp_reproduction.stage2_pilot10_generation_evaluate`，增加 `--decode-run <own_completed_decode>`、独立output。无split/limit/GPU参数；所有大GPS/权重/token/Parquet只留4090s。失败/完成输出保留，禁止自动重试。没有已验证full resume。

测试用3个variant真实随机原架构CPU RQ解码→1024+1 Parquet→独立reader→真实评分器，每组2有效/1023失败；另17行全失败空间null。多road packet、零时间、非法/触cap、ID/点数/时间/一致率/失败字段/账目篡改、选中物理索引错误、TEST拒绝、错误旧归一化不得读取、FP32冻结、工程异常传播均覆盖。参考时间变化不改变生成物理统计。生产RQ/SFT/raw/城市人口/Git认证显式由集成夹具替代，百轮训练或1.7B生产不在此测试中；1025人口是合成请求，不能当城市10%实验。原架构nested-tensor优化提示如实保留。真实生产10%解码/评价均未启动，组件测试不新增实验卡。
