# 连续输入与量化向量输入：保持位置和适配器一致的配对（启动前）

检验量化损失是否限制类型理解。两城各做U-only与Joint1:1，每类比较quantized和residual两臂（共8个正式run，seed42）；首先做Chengdu Joint的两个1步工程smoke。保持1024条、128步、同LoRA和序列位置，U256/G64（Joint）评估；U-only不执行GPS解码。不会向G输入真实连续轨迹，不用多seed或增加epoch。原离散token-only U/Joint是外部参考；主要单变量比较是两个同投影层的向量输入组，不能把相对原离散输入的变化全归因于连续信息。

## 特征提取与支持

载入同健康road tokenizer（local_motion6+aux1、RQ32/64/128/256），全部冻结，native整trip，同TRAIN1024/VAL256顺序。输入local6=[路段fraction、dxy_m/30两维、log1p(speed_mps)/log31、log1p(dt_s)/log31、首点速度有效标记]；CNN三次stride2总stride8，masked mean后Linear256→64，两层4头causal Transformer（无块位置编码）。每个live road occurrence得到量化前z∈R64；空road保持EMPTY，无连续位置。按原owner/slot严格对齐，同路重复出现视为独立occurrence。

q_l=C_l[code_l]；r_1=z，r_l=z−sum_{j<l}q_j，l=1..4，均64维。quantized臂输入四个q_l；residual臂输入四个量化前残差r_l。r1包含完整z，后级残差同时包含先前离散选择的信息，**不是完全不使用量化器的编码器**。两组都保留原road/duration/marker位置，不是单个全局连续embedding。提取重新序列化所有code/duration/empty，要求逐字等于冻结corpus答案；按trip index与顺序验证。特征仅写remote features.pkl，无GPS解码、0优化步。

## 相同归一化与投影层

只汇合TRAIN的所有live block q和r样本；每layer计算共同向量mean_l∈R64及单个RMS_l=sqrt(mean_{样本,维}(v−mean_l)^2)。同一mean/RMS用于两臂及VAL，RMS<1e−8拒绝。归一化(v−mean_l)/RMS_l；不按trip或VAL拟合、不做每臂独立归一化。统计包含两臂TRAIN特征，故配对中共享；幅值/分布差异仍是输入表示的一部分。

共享Linear64→2048，无bias，131072个额外可训参数，独立CPUseed31042，W~N(0,(0.02/sqrt64)^2)，两臂逐元素相同。四层共享W，没有额外layer embedding；token位置维持原四个pattern位置。每个U样本由现有type_prompt重建，严格不含trip_type，native数字标签+EOS仍离散输出。仅替换U prompt内pattern token的input embedding；验证实际ID序列必须等于codes逐块四元组，替换位置labels必须全−100。road/duration/普通文本embedding保持原路径，答案位置不注入连续信息。投影输出cast到embedding dtype再index_copy，可反向传播到W与LoRA；tokenizer与特征冻结。

所有新增token行仍与旧实验相同可训且input/output tie；U中pattern输入行被替代，但仍参与全词表输出softmax梯度。两向量臂可训参数完全相等，比原token-only多131072。主干Qwen3-1.7B pretrained BF16冻结，LoRA与所有新词行FP32、W FP32；其它初始化不变、无蒸馏/辅助loss。保存adapter及单独continuous_projector.pt，运行JSON记录两者SHA和features SHA；仅adapter不能重现此模型的U预测。

## 训练、评估与预设解释

与原U/Joint同数据、type目标、mix_rows和预算。U=1024U；Joint=512G/512U，每trip一次、128step，独立seed42任务分配及shuffle，microbatch1、accum8、1epoch、AdamW lr2e−4/wd.01/clip1、恒定LR、无earlystop。L=mean_trip(mean_{answer+EOS}CE)，权重1；G输入普通条件，输出仍离散trajectory序列，完全不经过continuous_forward。无VQ/重构loss。特征提取和投影创建不改变LoRA随机数状态。

U256：TRAIN数字候选约束argmax、macroF1/Acc/balanced Acc/majority；U-only NLL用连续输入，Joint NLL仍原G64。Joint G64：完全同原generate、语法、seed42及token-only GPS decoder，8指标/物理分布/有效率/token与延时全报，不给真实count/time。首轮判定residual是否同时F1严格高于quantized且Joint生成E相对quantized增幅≤3%并64/64有效；U-only仅看F1配对差并保留其它指标取舍。未超过则不支持本pilot中的连续信息优势；单seed不声称显著或普遍结论。原H4类型参考与此控制的意义分开，不能冒充完整BIGCity复现或完整七任务统一训练。

| 方法组成 | quantized向量输入配对baseline | residual连续残差输入 | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | native整trip U或Joint | 相同 | 否 |
| 视图构造与覆盖范围 | 同TRAIN/VAL，无多视图 | 相同 | 否 |
| 输入特征与单位 | U四个q_l经共同TRAIN归一化 | U四个r_l经同归一化 | 是 |
| encoder/downsampling | 同frozen tokenizer + frozen Qwen/LoRA/W | 同结构/初始化/参数量 | 否 |
| token时间/空间支持 | 每live road同四个位置+duration | 相同，无额外位置 | 否 |
| quantizer/codebook | frozen RQ逐层向量 | frozen RQ用于构造前级残差 | 输入取量化前值 |
| decoder与输出锚点 | Joint G token-only；U不解码 | 相同 | 否 |
| 初始化与冻结模块 | 同pretrained/LoRA/new rows + Wseed31042 | 相同 | 否 |
| reconstruction/VQ loss | 不适用，冻结tokenizer | 相同 | 否 |
| 新增loss与权重 | answer+EOS CE1，无新loss | 相同 | 否 |
| 训练数据与超参数 | 1024/128步/seed42/同任务分配 | 相同 | 否 |
| 评估对齐与指标 | U256、Joint G64原index | 相同，预设配对gate | 否 |

相对原token-only baseline，两向量臂均新增W、替换pattern input lookup、共同TRAIN标准化，这是同时发生的架构变化，不能隐藏。用户划分/官方TEST排除、整trip map matching限制、duration半开支持及全部GPS重构语义见h2_generation_method；损失细节与8指标见h2_sft_method；任务定义见h4_type_pilot_method。

## 提取设备修正（首次失败后，连续SFT尚未开始）

CPU首次两城提取在严格corpus匹配检查处失败；保留失败目录continuous_features_{city}_seed42，不覆盖。相同checkpoint的CPU和原CUDA forward可能在近量化边界出现不同code，不能把重新量化结果静默替换既有corpus。新增显式--device cuda，在首张空闲4090上以原batch8/float32/seed42重提取，输出新目录continuous_features_{city}_seed42_gpu；保持逐字一致门槛，失败则继续定位，绝不容忍错配训练。后续SFT配置全部引用新GPU特征目录，方法/训练预算不变。
