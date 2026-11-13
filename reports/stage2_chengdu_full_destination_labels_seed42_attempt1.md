## 全量标签准备完成并核验

CPU wall 174.336秒，0GPU小时。完整三分区唯一ID、标签数组与全部source/output SHA已核验；对应uv/Python真实进程均已退出。未删除TRAIN未见的终点类别或样本。下列中点距离只是目标空间量化诊断，不是模型预测误差，不是H2结果。

| 分区 | 完整样本 | 终点道路种类 | TRAIN未见终点道路的样本 | 真值道路中点到GPS均值m |
| --- | --- | --- | --- | --- |
| train | 516534 | 18950 | 0 | 90.599083 |
| validation | 26058 | 7907 | 205 | 91.130936 |
| test | 60288 | 11059 | 463 | 90.821381 |

核验 `reports/stage2_chengdu_full_destination_labels_seed42_attempt1_verification.json`。下一步等待完整prefix匹配和最终训练checkpoint，接正式编码与共同预算的LLM任务。

本运行是E3-a/b/c共用的完整目的地标签准备，不是H2质量结论。实验ID `stage2_chengdu_full_destination_labels_seed42_attempt1`；状态 `completed`；seed42；Git `9ab98e56a7d4958c8a727662193aa1d7ebec8f39`；设备CPU、0GPU小时。完整三分区人口 `{"train": 516534, "validation": 26058, "test": 60288}`。源列traj_id/geometry/opath，匹配/前缀编码不读取该标签产物。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_destination/stage2_chengdu_full_destination_labels_seed42_attempt1`；启动与日志 `artifacts/queues/stage2_chengdu_full_destination_labels_seed42_attempt1/launch.json`、`worker.log`；配置/源SHA/聚合数 `reports/results/stage2_chengdu_full_destination_labels_seed42_attempt1.json`（完整结果，原始run.json在输出目录）。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage2_destination_labels --city chengdu --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_destination/stage2_chengdu_full_destination_labels_seed42_attempt1
```

组合测试67 passed（14条既有Transformer警告）；追加独立标签loader认证后目的地11项测试通过（2.03秒）。下面是预先固定的具体方法、评测与变化表。原始终点/标签数组不镜像到本地。

# 阶段二前缀编码与目的地任务：冻结接口与评测口径

依据原Notion阶段二E3-a/b/c目的地要求及设计页“目的地答案本身就是内容token”，本轮答案采用原始道路ID，不另建网格类别。以下是补全原文未指定细节的实现决策，尚无正式H2任务指标；不恢复阶段0/H1门槛。

## 独立标签

标签端独立读取完整原始trip的geometry和opath，`y_road=opath[-1]`，真实终点为`geometry[-1]`；要求两列点数相同、至少2点、全部road ID在静态词表范围。不用cpath尾部作为替代，防止没有观测点的尾路段混入目标。原数据匹配结果只是dataset标签，未独立核验为道路真值；此局限须随结果报告。道路类表为同城edge_info全部原始0基行号，不从VAL/TEST推导、不丢TRAIN没出现的终点类别。输出按trip ID排序，与全部冻结TRAIN/VAL/TEST严格一一相等；两城共1,200,651条，无子集或pilot。Chengdu516534/26058/60288、Porto513770/24223/59778；seed42，提取本身无随机操作。分区/车辆隔离沿用已有协议，TEST与TRAIN共享城市道路不称跨路泛化。

目的地坐标代表：每条静态道路折线在既定城市局部米坐标内累计长度，取一半弧长位置，插值后反变换到原lon/lat。原点=原MBR中心，R=6371008.8，x=R*cos(lat0)*Δlon(rad)，y=R*Δlat(rad)，与FMM相同。中点不是顶点平均，不在任何split的终点上拟合，也不按真实终点选择道路上最近点。原坐标datum未知，使用同一原数值坐标，未声称WGS84/GCJ02转换。标签NPZ与road_midpoints数组仅留4090s；本地/Notion仅聚合数、配置与哈希。

## 输入端与失败策略

匹配/编码不读取上述标签产物。输入严格先保留`[0:floor(4*N/5)]`的原GPS/逐点秒，再使用完成且SHA认证的视图内FMM。`verified_prefix_batches`拒绝正在运行的目录，逐chunk校验路径、manifest、input/outputs SHA、视图fingerprint、行数及身份；最终要求完整冻结split唯一覆盖且状态数一致。读取标签与读取输入在不同模块/函数进行，task runner只能在两端完成后按trip ID联结，禁止将目标塞进编码tensor。

`encode_prefix_batch`仅接受GPSView+该视图匹配结果。E3-a重新运行原三个stride2、全局注意力encoder，仅对这个观察前缀计算，不切完整trajectory code；E3-b/c重新构造该前缀的road occurrence块，E3-b每块<=8点、E3-c整次道路出现一块，原块内卷积/块间因果attention与四层RQ不变。非空块各一tuple，空路段保留显式empty，最后未闭合块必须重新编码。原始N/索引/hash只作审计，不拼入模型特征。GPS按原float32 cast再固定MBR归一化；模型输入只有x、真实保留长度、block_ids；不包含目的地、完整路线、dxy、progress目标或未来时间。E3-c输出时长仍按保留点的incoming interval及固定16个log秒桶，E3-b输出真实保留点数1..8。未执行GPS decoder，未输入生成时不存在的真值锚点。

已确认的两种匹配失败（无候选/不连通）统一替换为`<match_failed>`，E3-a/b/c都相同，不编码任何GPS/道路/未来信息，也不删除该trip；必须将该特殊token作为三组共有输入词表的一员。该策略会丢失这些失败样本的可用GPS信号，因此同时报告全分区主要指标、成功匹配子集及失败子集的诊断，不能用成功子集替换主结果。解析异常、身份不符、越界、模型容量等工程错误直接失败，不伪装成匹配失败。正式LLM词表/corpus和公平预算尚未接通，当前函数返回原codes/交错文本；E3-a legacy serializer单独接入。

所有推断模块要求eval且冻结FP32参数、显式CPU/CUDA设备；正式runner还必须认证最终100epoch checkpoint与空闲卡。组件不自行分配设备或启动训练。本轮测试的模型是原尺寸架构的合成初始化，不能当作正式编码产物。编码恢复RQ hit buffer、不改变Torch RNG；输出为JSON可序列化普通整数/列表。无优化器、无loss更新，非恢复训练。

## 评测

答案为整个静态道路词表上的一组logits，top5按降序，完全同分时按原road ID升序。主要Acc@1/5分别为top1命中率与top5包含真值比例。距离误差为top1道路固定中点到真实原GPS终点的Haversine距离，R=6371008.8米；报告全样本均值。另报真值道路中点到原终点的平均误差，描述道路级输出的空间量化误差，但不把它称作所有错路预测的下界。

`DestinationMetrics`按trip ID严格联结，拒绝重复ID、未知ID、重复/越界top5、非finite logits、缺少完整分区预测；不求子集交集、不让无结果样本消失。匹配失败也必须给出道路预测，参加主要分母；所有类包括TRAIN未出现类。LLM理解评测将直接比较受限道路词表的下一token logits，避免自由文本非法格式产生选择性丢样本；尚未运行这一步。完整数据单seed42，模型拟合只用TRAIN，选择只用VAL，TEST不调参。H2标准仍须正式生成同预算下降<=5%且前缀目的地不低于E3-a；本轮标签提取、接口测试都不能满足H2。

## 方法变化表

|方法组成|已有完整native准备|本轮前缀/标签/指标接口|变化|
|---|---|---|---|
|样本物理单元|完整trip|输入为观察前缀，标签独立完整trip末点|任务划分改变|
|视图覆盖|全部点|前floor(4N/5)点，无插值/强补端点|改变|
|输入特征与单位|归一化lon/lat及重构目标|相同GPS归一化；秒只用于观察时长；标签不进encoder|去掉重构目标接口|
|encoder/downsampling|a原stride2；b/c块编码|同各自结构，前缀重跑|权重结构不变|
|token支持|native对应原点块|前缀内新匹配块，开放末块重新编码|只改变观察支持|
|quantizer/codebook|RQ4层32/64/128/256×64|相同，eval冻结|不变|
|decoder与时间锚点|native重构|未执行GPS解码；无目标锚点输入|本任务不适用|
|初始化/冻结|训练协议另记|测试合成初始化；正式须最终权重，全部冻结|不新增训练|
|reconstruction/VQ loss|训练用原目标|不拟合、不更新；无新loss|本步骤不适用|
|新增loss与权重|无|无|无|
|数据/超参数|完整冻结分区、seed42|相同；CPU标签扫描batch2048；无epoch/lr/optimizer|不缩减|
|评估对齐/指标|native准备核验|trip严格一一联结，全部道路Acc@1/5、米距离；失败保留|新增任务口径|

代码/测试命令和每次真实运行Git、来源SHA、解析配置、分区、输出、结果必须逐run保存。下一步完成全量匹配、独立标签认证，接正式prefix重编码/corpus与共享token预算。阶段三/四不凭这些组件宣布完成。
