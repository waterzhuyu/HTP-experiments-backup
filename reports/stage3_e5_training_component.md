### E5训练组件与Chengdu目的地数据流程更新

<date start="2026-11-14" start-time="06:59" time-zone="Asia/Shanghai" />：新增E5完整TRAIN训练worker，Git `648502fb077f7fdbfc595657d1915990cf64e9f1`，40项测试6.44秒通过。相同原E3-c输入/目标/RQ/初始化/100epoch预算，验证点与块损失权重和4+1逻辑rank尾部；真实原架构CPU更新通过。没有实际E5 GPU训练，阶段二选择、公平预算和各模块数值gate仍需先固定。完整方法见 <mention url="https://app.notion.com/p/417c24a261be81e9b1caf54481cf0df4">E5 切分</mention> 和 `docs/stage3_e5_training_protocol.md`。

Chengdu目的地语料全602880条、414匹配失败保留，独立逐行核验562.558548秒passed，947源/产物SHA复查；后续CPU预检27.868112秒完成，全TRAIN516534、1010边界、两轮完整索引及952唯一来源/代码SHA通过。无真实1.7B forward/SFT或H2指标。<mention url="https://app.notion.com/p/417c24a261be815bb14bc89f5bcf15ff">完整语料</mention>；<mention url="https://app.notion.com/p/417c24a261be81dba27ac7dfac7f8bd2">CPU预检</mention>。

新看板已按ID去重：18组+23运行=41唯一ID，21工程/数据完成、1工程失败、1运行（ChE3-c完整tokenizer）。七队列真实argv/cwd与固定源码SHA均核验存活，0/8空闲GPU；两城a的两task数据/CPU预检现在均就绪，现有GPU队列接管，无重复启动。其余阶段三/四与正式H2/E5仍未完成。


# E5 完整数据训练组件

对应原表 **E5 切分**，源码 `src/htp_reproduction/stage3_e5_training.py`。已实现完整TRAIN worker、规则collator、按逻辑rank聚合的训练epoch、100epoch检查点和终态来源复查。**组件尚无CLI/自动队列；未实际运行E5全量GPU训练，未产生E5模型质量结论。** 阶段二最好配置和正式配对率失真/数值门槛尚未确定，因此本组件本轮不启动正式实验。若阶段二最终配置不是E3-c，必须先适配所选架构，不把当前E3-c接口当成已选结论。

## 数据与表示

一条样本是一条完整冻结native trip：Chengdu TRAIN516534、Porto TRAIN513770。读取既有full_native/earliest occurrence缓存，校验整TRAIN唯一raw row与原traj_id/点数/route，额外把native run及所有布局文件SHA纳入终态证据。保留重复道路、空路段、单点尾块和全部原点。不存在prefix/降采样/子集选项；前缀任务未来仍须先截GPS再独立FMM。

输入、归一化、目标、架构完全沿用E3-c。GPS为MBR归一化经纬度；time_seq秒只用于E5规则边界。原TRAIN均值/标准差归一化的完整路径进度增量与经纬度偏移作为decoder目标，不按块重置、不添加速度输入/辅助loss。边界详见 [规则协议](stage3_e5_rule_protocol.md)：incoming Haversine m/s，停车阈值0.5m/s、速度突变3m/s、closed至少2点，refractory预声明0/15/30/60s；当前点前切、只看当前及过去，unknown dt不填0。rule=None为真正只按路段对照，不以大阈值近似。

原HTP三个stride2块内encoder、块间因果注意力；每非空E5块一个64维RQ tuple，码本32/64/128/256。原decoder扩展至本块真实点数（**训练重建**），原percent/dxdy头保持。真实生成只准用已实现的duration-token支持，见 [I/O协议](stage3_e5_io_protocol.md)；本训练worker不执行任何生成解码。

## 损失与完整预算

每个逻辑rank最多512条trip，连续最多4个rank构成一个更新，有效batch2048；最后不足4个rank只平均实际rank数。rank内部按可控内存策略拆microbatch，单trip超限直接报错且不丢弃。排序只在rank内按块宽/route宽稳定排序，保留原dropout随机性；production不关闭dropout。

设rank r的有效点数为P_r、非空块数B_r；microbatch m对应P_m、B_m；本更新实际rank数K：
`L = sum_r sum_m [(P_m/P_r)*(L_percent_m+L_dxy_m) + (B_m/B_r)*L_RQ_m] / K`。
L_percent为全部有效点标量进度增量MSE，L_dxy为有效点×2坐标MSE，原RQ损失/内部系数不变。无额外梯度累积除数、无padding loss、无新增损失。模型实际point_mask/codes行数必须与声明分母相等。所有rank唯一ID必须覆盖完整TRAIN一次，少一条、重复或外来ID均不能报告epoch完成。

从原构造器seed42重新初始化，原Node2Vec，所有原模块可训练；不读取阶段二/工程检查模型权重。100epoch，AdamW1e-4、wd0.01、beta(0.9,0.999)、eps1e-8，原cosine100epoch/warm10/min1e-5，无gradient clip。参数FP32、CUDA BF16 autocast，seed42+epoch决定shuffle。精确更新预算Ch25300/Po25100；每epoch完整516534/513770，尾部一次且无DDP重复。仅CPU FP32的epoch接口用于合成工程单测，不提供正式短预算模式。

逐GPU flock共享锁；初始nvidia-smi与首次CUDA分配前复查显存≤100MiB/util≤1%。不在忙卡上共跑。完整数据预检在CPU；每epoch保存原model/optimizer/scheduler/Python+NumPy+Torch+CUDA+shuffle RNG、步数、规则和来源SHA；检查点不可覆盖。最终model与100epoch预算、源数据/代码/协议SHA复查后才completed。失败保留run/error/已有checkpoint，不自动重试；恢复执行尚未实现。

## 执行边界及证据

本模块是未来launcher的内部worker：`fit_full_e5(city=..., rule=E5Rule(...), gpu=..., output=..., paired_protocol_path=...)`，没有本轮生产调用命令。paired_protocol_path仅作为可追踪来源，**非授权/科学gate验证器**；它的存在不能证明阶段二选择、定量门槛或预算对齐。正式launcher仍须接入阶段二结果认证、配对协议、运行命令和队列。规则细切每多一块增加5个target token，不能用padding或重复采样宣称同预算。学习边界保持未放行。

验证包括：与原E3-c无细切collator逐tensor精确一致；真实原架构CPU前后向/更新；独立直接rank均值参照验证microbatch加权和4+1rank尾部；完整ID/point/block分母、非有限loss/gradient、超限不丢样本。GPU BF16、完整100epoch检查点链尚未执行验证。合成测试不写为实际科学实验，不新增实验结果卡片。

## 方法差异表

| 方法组成 | 只按路段E3-c | E5训练worker | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 完整冻结trip | 相同 | 否 |
| 视图构造与覆盖范围 | full_native | 相同；拒绝partial | 否 |
| 输入特征与单位 | MBR GPS、原TRAIN归一化目标 | 相同；物理速度只用于边界 | 边界信号 |
| encoder/downsampling | 三次stride2、块间因果 | 同一原架构 | 否 |
| token时间/空间支持 | 每非空road一个tuple | 规则road内细切 | 是，核心变量 |
| quantizer/codebook | RQ4/32,64,128,256/64维 | 相同 | 否 |
| decoder与输出时间锚点 | 训练真实点数、生成duration支持 | 相同；此worker不生成 | 否 |
| 初始化与冻结模块 | 原构造器seed42、Node2Vec、全可训练 | 相同，独立新初始化 | 否 |
| reconstruction/VQ loss | 点均值重建、块均值RQ | 相同，精确micro权重 | 否 |
| 新增loss与权重 | 无 | 无 | 否 |
| 训练数据与超参数 | 全TRAIN/100epoch/有效2048 | 相同 | 否 |
| 评估对齐与指标 | 完整VAL/TEST独立评价 | 尚未接入E5真实模型评估 | 待完成 |

后续：阶段二选择+公平预算/定量gate → E5独立启动/终态认证 → 完整VAL s/l米级重建与码本指标、率失真 → 筛选后SFT/生成/理解。不得用本组件通过测试代替这些结果。

