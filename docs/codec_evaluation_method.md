# 与SFT同split的oracle-token解码诊断

两城road/road8，固定VAL前64，与已注册G-only生成集合一致；seed42，CPU4threads。读取冻结encoder从完整真实GPS提取的答案token（corpus SHA固定），不是LLM生成。把答案token送入同一个`decode_trajectory`，只使用离散码、时长桶、静态道路几何与冻结decoder；无真实point count/parity/timestamps、无参考插值。半开支持、由时长中心/city cadence推点数、road/road8裁点上限、EMPTY和fraction语义见h2_generation_method，完全不变。decoder eval且torch.no_grad，无模型参数更新，无多视图、无LLM/LoRA、无训练loss。检查checkpoint SHA与语料元数据一致。

输出与G-only一致的8个GPS分布指标及物理分布/PR Wasserstein、点数裁剪、fraction超界、均值token数。方法及单位/归一化/分桶严格同h2_sft_method。只做oracle信息下的codec参照，不把它等同真正生成结果，也不称所有分布指标的数学上界（分布指标不一定随重构变好）。它用于区分tokenizer/时长解码损伤与LLM预测误差。没有预设质量胜负门槛；所有结果包括差结果保留。

| 方法组成 | G-only生成评估 | 本次oracle-token诊断 | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | VAL前64trip | 相同索引 | 否 |
| 视图构造与覆盖范围 | 给定route条件生成 | full真实GPS编码答案 | 信息来源变化 |
| 输入特征与单位 | LLM条件city/start/type/route | 冻结encoder local6米/秒得到token | 是 |
| encoder/downsampling | tokenizer冻结，LLM输出 | 同冻结CNN stride8+causal，预提取语料 | 无参数变化 |
| token 时间/空间支持 | 生成road/road8块、duration16 | oracle真实块及duration16 | 来源变化 |
| quantizer/codebook | 同RQ4 checkpoint | 同RQ4 checkpoint | 否 |
| decoder 与输出时间锚点 | token-only decoder，自推点数/锚点 | 完全相同，无参考时间 | 否 |
| 初始化与冻结模块 | LLM adapter+冻结tokenizer | 只加载冻结tokenizer best.pt | 不使用LLM |
| reconstruction/VQ loss | 评估不优化 | 不优化 | 否 |
| 新增 loss 与权重 | 评估不优化 | 不优化 | 否 |
| 训练数据与超参数 | SFT已完成，当前评估 | 0训练/0更新，CPU4threads | 是 |
| 评估对齐与指标 | 64条生成总体分布对真实 | 64条oracle-code解码总体分布对真实 | 同口径，信息上oracle |
