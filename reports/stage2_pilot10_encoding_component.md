# 10% 实际编码与独立消费组件记录

实现 Git `74424b8d63ab36e6159fe018b47192e1e05c1c1b`，权威目录 `/workspace/guozuyu/HTP-full-reproduction-20261113`。77项相关测试10.49秒通过，5条既有Transformer优化提示；两个CLI帮助通过。

测试命令：`CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen pytest -q tests/test_stage2_pilot10_encoding.py tests/test_stage2_prefix.py tests/test_stage2_text.py tests/test_stage2_codec.py`。早期15项8.92秒、扩展77项10.48秒均通过；因增加跳过无所选行row-group逻辑，再次完成77项10.49秒验证。第一次shell调用无python命令，exit127且未执行编辑或测试；已用uv冻结入口，无新实验attempt。

组件测试不计实验卡。尚无实际10%生产编码/terminal、SFT、生成或质量结果；没有新队列。真实三变体CPU forward/无decoder/无未来信息/真实writer-consumer、选中输入support、2049+1尾分片与损坏检测通过，但城市人口/100epoch生产认证为合成夹具；2049人口复用一个实际codes结果，不冒充2049次真实编码。

13:24 +08快照：Ch E3-c pilot10已24/100epoch、625更新；argv/cwd/父进程与pin源码通过，epoch24 checkpoint SHA `0f06b8842a636bd1531f27f8229d2742eda79547dff69ac11da59d06bd398183`通过，仅SHA、未tensor重载。0/8空闲，queue launch仍1。历史attempt1的source不同是已记录修复，不是新失败。原full队列/训练取消证据保持，旧任务未恢复。

下一步10%任务语料与SFT/VAL适配；对应100epoch模型完成后再启动新ID生产编码/独立消费，不绕过来源门槛。

# 阶段二 10% 实际编码与独立消费协议

2026-11-14。范围是工程组件；不是已完成的生产编码、SFT、生成、重构质量或正式假设结果。用户已指定后续全部实验仅10%，不自动扩为全量。旧全量输出保持原分母/名称；E3-a 也必须使用其自己的10%模型，不能复用旧全量训练模型产生的 codes。

## 来源和人口

生产入口 `stage2_pilot10_encode_run` 显式接收 city/variant/view/tokenizer/manifest；prefix80 另需自己的独立匹配目录。首先调用已实现的 `load_terminal_pilot10`：认证同城同变体自己的100epoch、seed42、选中TRAIN归一化、最终模型=epoch100、所有checkpoint SHA、optimizer/LR/RNG，以及 producer Git/source SHA。该认证没有训练重放或 full resume。当前模型未完成100epoch，不启动生产导出。

固定 `stage234_pilot10_seed42_v1` manifest：Chengdu TRAIN51653 / VAL2605；Porto TRAIN51377 / VAL2422。同城所有变体/任务共用固定整tripID，按traj_id升序输出；从冻结原TRAIN/VAL内部以 seed42政策的 SHA256排序抽floor(N/10)，原用户隔离保留。编码不再次抽样、不缩单tripGPS、不拟合任何统计。仅允许 train/validation，无 TEST参数、无全量参数、无自动重试。

native：复用原静态路网与原始点的匹配occurrence，读取 `PilotNativeDataset` 的所选记录。当前native cache manifest及五个数组逐一SHA固定。父processed TRAIN/VAL pickle需要整体反序列化后选择，只有所选记录进入forward；不是只读取10%的物理字节。

prefix80：只读原parquet的 traj_id/geometry/time 三列，不读full route、destination标签或旧tokens。跳过没有所选行的row group；含所选行的columnar batch可能物理读取其他行，只有manifest指定位置/ID被转换为GPSView。先取原索引 `[0:floor(4N/5)]`，无插值/补尾点/时间重构。按ID消费此前独立FMM前缀匹配，认证匹配root/network/所需TRAIN或VAL全部分片及输入输出SHA；不读取TEST匹配分片。旧root中TEST计数及原父TEST索引可能作为来源元数据被哈希，不形成TEST请求。所选GPS指纹、长度、原索引、route/occurrence逐条与匹配输出核对，失败不丢弃。路网可跨split共享是原设定，不宣称road-disjoint。

## 精确编码方法

CPU单线程、batch1、FP32参数与运算、autocast关闭，eval、所有参数冻结。没有GPU分配、模型训练、优化器步骤或Qwen加载；seed42是来源模型/人口政策。按原MBR：先将经纬度cast FP32，再分别减min并除(max-min)，输入形状 `[1,N,2]` 加有效长度。时间单位秒，只用于块support序列化；encoder不接收时间或decoder目标。

- E3-a：自己的原RQVAE encoder（3次stride2），对完整所选native或独立prefix GPS做forward，latent数ceil(N/8)，不预切不重叠8点块；`rq_pre_quant_linear` 后四层残差RQ，码本32/64/128/256，每码64维。完整4整数tuple和3个逐层奇偶bit全部保留，native文本由 `legacy_answer` 构造；prefix文本是独立匹配road序列+换行+同样的legacy答案。native不是伪造一个GPSView或读取旧corpus答案。
- E3-b：沿用Stage2BlockRQVAE；每条road occurrence内从首点顺序分最多8点一块，跨road不合块，空road保留 `<empty>`。输入为所选GPS、有效长度、逐点块ID，沿用原全序列上下文/块汇聚encoder；每非空块一个完整4层RQtuple，文本携带真实点数 `<n_1>.. <n_8>`。
- E3-c：同一个已认证Stage2BlockRQVAE架构，每条非空road occurrence一个tuple，空road显式保留。第i点拥有incoming interval `[t[i-1],t[i]]`，第0点0秒；块时长为其所有incoming intervals之和。固定 `expm1(linspace(0,log1p(3600),17))` 分箱、clip0..15，文本为 `<dur_k>`。时间不来自future或真值补偿。

prefix最后开放块从所选点重新编码，不裁native codes。失败状态只允许既有 `unmatched_no_candidate` / `unmatched_disconnected`，输出相同ID与selected_points、selected_input_sha256、match_status、`<match_failed>`，codes/route/block support为null；工程异常直接失败保留输出，绝不伪装成匹配失败。每次forward后恢复原codebook_hit，故推理不改变checkpoint统计。保留单trip注意力/块packing容量检查：N²≤2000000、非空块数×最大块点数≤32768；超出即失败，不静默丢样本。

未执行解码，未计算重构/CE/VQ训练损失。没有GPS重建、LLM生成、实际token预算配对或阶段二赢家选择。

## 输出和独立核验

每split按canonical ID输出2048条JSONL分片，尾分片保留全部行。记录每行真实4层codes、点数、route、a的奇偶bits或b/c块点数与时长、视图fingerprint和文本。native fingerprint绑定ID/view/GPS/time/route/occurrence的类型固定字节；prefix沿用GPSView SHA。每split记录samples、encoded、失败数、总点数、RQtuple、逐状态计数、逐层codebook hit分母、used codes、perplexity、最大码占比。不将全量匹配失败数当作10%失败数。

`Pilot10EncodedSource` 必须由调用者提供已认证的同一model_provenance和manifest/city/variant/view/matching。逐项检查run布局/来源/producer Git与source SHA、所有分片SHA和2048+尾长度。必须耗尽每个split；逐条重新读所选原输入/匹配并重建fingerprint、点数、路由、块点数/秒数或奇偶bits、失败状态，再核对codes与文本语法，重算逐层直方图、分母和汇总。消费结束重新检查producer来源SHA。源一致性及support重建是真实检查；**不独立重跑encoder/RQ，不证明数值重放一致性**。

同模块CPU终态CLI重新调用完整模型认证、消费两split所有行并输出passed/failed JSON；只创建新文件，失败/完成不覆盖。现无生产terminal。正在运行的训练/队列源码未修改；新增独立模块不加入旧full队列。

## 待100epoch后执行的命令模板（本次未运行）

在权威 `/workspace/guozuyu/HTP-full-reproduction-20261113`，先提交Git、保持clean，再用独立pilot10实验ID。以下变量均须指定真实同城来源与新输出，不是当前生产命令：

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage2_pilot10_encode_run --city chengdu --variant E3-c --view prefix80 --tokenizer "$PILOT_MODEL" --manifest "$PILOT_POPULATION" --matching "$PREFIX_MATCHING" --output "$NEW_ENCODED_OUTPUT"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage2_pilot10_encoded_source --city chengdu --variant E3-c --view prefix80 --tokenizer "$PILOT_MODEL" --manifest "$PILOT_POPULATION" --matching "$PREFIX_MATCHING" --encoded "$NEW_ENCODED_OUTPUT" --output "$NEW_TERMINAL_JSON"
```

native使用 `--view full_native` 且不传matching；a/b使用各自同城同变体100epoch pilot模型。所有条件同样适用于Porto。没有自动派发队列；后续需先实现10%任务语料、SFT和VAL适配。

## 12项方法差异表

| 方法组成 | 旧全量E3编码 | 本组件10%编码 | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 完整trip | 相同完整trip，固定10%ID | 数量变化 |
| 视图构造与覆盖范围 | native、独立前80%GPS | 同样native/prefix，先选整trip | 选择范围变化 |
| 输入特征与单位 | MBR经纬度、有效长度/块ID | 同baseline，秒只用于support | 不变 |
| encoder/downsampling | a原3层stride2，b/c块encoder | 各自相同架构的pilot模型 | 架构不变；来源变化 |
| token时间/空间支持 | a近8点，b≤8点，c road occurrence | 与各自baseline相同，开放prefix重编码 | 不变 |
| quantizer/codebook | RQ4层32/64/128/256×64 | 相同结构，自己的10%训练参数 | 参数来源变化 |
| decoder与输出时间锚点 | 编码阶段未解码 | 未执行解码；不推断GPS锚点 | 不变 |
| 初始化与冻结模块 | 完整100epoch模型冻结，a native复用旧codes | 每个a/b/c自己的100epoch10%模型冻结；a native真实forward | 来源/执行变化 |
| reconstruction/VQ loss | 无训练loss | 无训练loss | 不适用、无变化 |
| 新增loss与权重 | 无 | 无 | 不适用、无变化 |
| 训练数据与超参数 | 编码不训练，全量三split | 编码不训练，10%TRAIN/VAL；CPU1线程batch1 | 人口/推理batch变化 |
| 评估对齐与指标 | 全量ID/统计/SHA | 固定ID/原输入support重建/语法/统计/SHA/Git | 核验范围变化，无质量结论 |

## 局限与验证边界

来源训练未单独pin native cache manifest，模型来源模块会核对当前cache但不能证明训练期间历史cache未变；本导出新增当前cache完整SHA并不能追溯修复旧训练证据。前99checkpoint仅SHA/metadata、CUDA RNG仅格式，无full resume。冻结人口不等于同实际token/算力预算；CPU batch1也不提供跨模型预算相等结论。

组件测试采用真实随机初始化原架构CPU encoder、三变体两视图、拒绝decoder访问、suffix/标签扰动、失败保留、Parquet选择和坏数据隔离。3条合成prefix请求经真实匹配缓存读取、编码、生产writer与consumer；2049+1合成人口分片测试复用一个实际code结果，并覆盖删改身份/指纹/奇偶位/文本/点数/summary。城市计数、100epoch来源和该集成夹具Git认证明确替代；另测源码完整inventory和producer字节比对逻辑。没有真实10%生产编码、独立FMM重跑、Qwen/SFT/生成/质量结果，不新增实验卡。
