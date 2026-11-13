# 完整冻结语料的工程子集

本步骤kind为official_frozen_corpus_subset，CPU复制既有文本，不重新编码或训练。目的仅是为真实1.7B单卡内存/优化检查准备64条整native trip；正式SFT仍使用完整TRAIN，不能从工程子集生成正式结论。

来源为成功完成的official_frozen_corpus且smoke_rows0。每个TRAIN/VAL/TEST parquet先核对原run中的SHA和行数，再要求traj_id唯一且递增，取frame.iloc[:64]。desc、answer与其他列原样保留，三个分区分别选取，不混合或重新划分。TRAIN用于后续工程SFT；VAL/TEST切片不训练、选超参或评测。记录源run SHA、各完整parquet SHA及输出SHA。用户/道路重叠边界沿用原冻结分区，不据此声称TEST用户独立。

无随机抽样；seed42仅继承记录。无新视图、时间窗、点删除、插值或重对齐。样本仍为整trip，文本使用官方route、时间秒、duration、route长度、cadence及四层RQ tuple/长度bits。既有RQ encoder为三次stride2+全局注意力，latent64，codebooks32/64/128/256，约8点/tuple并非固定时间支撑。所有模型调用、初始化、训练超参、loss、GPU参数均不适用；未执行GPS解码，无重构/生成/假设指标。检查仅为样本身份、文本恒等、文件完整性。

Porto工程子集来自100epoch正式RQ的全量语料；Chengdu既有工程smoke语料来自两步RQ，两者不能合并成同一模型质量比较。来源checkpoint SHA与训练revision逐run记录。CLI的rows用于显式工程切片，计划固定64；任何失败保留输出，新尝试必须不同路径和ID。

| 方法组成 | 完整冻结语料 | 本工程切片 | 变化 |
|---|---|---|---|
| 样本物理单元 | 整native trip | 相同 | 否 |
| 视图构造与覆盖范围 | native，无多视图 | 相同 | 否 |
| 输入特征与单位 | 原官方desc/answer文本 | 原样复制 | 否 |
| encoder/downsampling | 冻结三次stride2/全局注意力 | 不调用，继承来源语义 | 不适用 |
| token时间/空间支持 | 约8点，全局感受野 | 已有tuple不变 | 否 |
| quantizer/codebook | 四层32/64/128/256 | 不调用/不更新 | 不适用 |
| decoder与输出时间锚点 | 语料无GPS解码 | 未执行GPS解码 | 否 |
| 初始化与冻结模块 | 冻结100epoch RQ | 不加载模型 | 不适用 |
| reconstruction/VQ loss | 无优化 | 无优化 | 否 |
| 新增loss与权重 | 无 | 无 | 否 |
| 训练数据与超参数 | 完整三分区，不训练 | 各前64个递增ID，不训练 | 工程样本减少 |
| 评估对齐与指标 | 全量ID/码本统计 | 原样本ID/文本/SHA核验 | 工程检查范围 |
