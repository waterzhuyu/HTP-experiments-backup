# 官方冻结RQ语料转换方法

此步骤加载指定已完成RQ run 的 `rqvae.pt`，CPU map_location 后按指定device执行，冻结所有参数、eval/no_grad、FP32；没有新训练、loss优化或GPS生成。正式run要求source完成100epoch；`smoke_rows>0`只取每个冻结分区顺序前N条，用于端到端工程检查，不作生成质量或正式语义结论。source路径、实际training Git和checkpoint SHA固定。

完整GPU语料launcher在提取前验证RQ终态：100epoch/全部优化步与epoch历史完整，冻结源码/uv.lock/预处理文件SHA未变，rqvae.pt与训练记录SHA相等，所有浮点状态有限，与最终recovery safetensors逐项完全一致（只允许已明确重置的codebook_hit诊断buffer不同）；optimizer步数、scheduler与四rank RNG文件也检查并记录SHA。它验证文件内容与预算，不声称已执行恢复训练。任何验证失败均阻止该launcher提取，失败验证文件保留。

新增只读诊断按每个split全部有效latent位置统计各层counts、used codes、utilization、原始perplexity=exp(-sum p log p)、normalized perplexity=PPL/K、最大code占比和完整tuple种类/最大占比，padding不计入。官方info.ppl实际是每batch的PPL/K，avg_usage又是截至当前batch累计命中率；不能把日志中的小于1的ppl当作原始perplexity，也不能把batch均值当作整个分区的全局分布。完整tuple统计不被第一层code替代。诊断不改变code、checkpoint、文本或训练；非坍缩并不代表H1语义成立。此字段仅出现在加入诊断后的新run中，先前4/64条工程转换未报告该全局统计。

样本仍是整native trip，数据与TRAIN z_score同来源。原始`dataloader_stage2`归一化/长度mask/道路几何不改；VAL用同collator替换dataset为processed_validation，绝不混入TRAIN。调用官方`get_latent_code`（encoder、四层RQ以及decoder重构loss计算），校验输出trip ID按排序后完全等于输入分区的唯一ID。冻结模型不会更新参数，usage buffer是诊断计数，源码checkpoint文件SHA在末尾再次核对。

官方make_token输出长度奇偶bit的8类t标记，以及每latent位置的a/b/c/d四个离散ID。它不是只保留第一层；padding code不输出。推理batch默认512，官方preprocess默认2048：硬件内存选择明确记录，模型仍FP32、完整样本分区和相同函数；数值受batch浮点顺序影响的可能性不能隐藏。所有shape/配置沿用来源RQ的stage1_config.yaml。

调用原始`get_parquet`生成描述和答案；为了避免每条轨迹都扫描全部60万行，将raw_trips按该chunk的trip ID查找后传入，chunk默认2048。单元测试在两城市验证分块结果、顺序与官方整表调用逐字段完全相等。括号道路名先用ast.literal_eval验证为非空字符串列表，防止源码eval执行任意表达式，合法字段内容不改。datetime.fromtimestamp保留官方本机时区行为，实际tzname/TZ记录run.json，不暗自切换Porto当地时区。

官方生成条件包括完整给定road序列、road名称、出发weekday/时段/时刻、真实trip持续时间、路线长度和城市固定采样间隔；不含flag/call_type。持续时间是已给定的条件，不能把这套生成评测称为完全未知时长预测。答案是`t_type, <|t_begin|><|p_begin|>a b c d<|p_end|>, ...<|t_end|>`；road只在条件中。这一步未运行LLM，未预测token，未解码GPS。

| 方法组成 | 官方stage2/3转换 | 本run | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 整native trip | 正式全分区；smoke每分区前N条 | smoke样本量变化 |
| 视图构造与覆盖范围 | 无多视图，完整GPS | 相同 | 否 |
| 输入特征与单位 | MBR lon/lat、全路线、TRAIN percent/dxy z-score | 相同 | 否 |
| encoder/downsampling | 官方encoder三次stride2 | 指定checkpoint冻结 | 相同 |
| token时间/空间支持 | 约8点/tuple，全局注意力感受野 | 相同，奇偶长度bit保留 | 否 |
| quantizer/codebook | RQ32/64/128/256 | 同checkpoint四层全tuple | 否 |
| decoder与输出时间锚点 | encode内计算native锚点重构loss | 相同；未GPS生成/重放 | 否 |
| 初始化与冻结模块 | 已训练RQ冻结 | SHA固定；无初始化训练 | 否 |
| reconstruction/VQ loss | 只评估source loss | 相同，无优化 | 否 |
| 新增loss与权重 | 无 | 不适用 | 否 |
| 训练数据与超参数 | 无训练；默认推理batch2048 | 无训练；正式batch512，CPU smoke按run配置；FP32；seed42 | 推理batch/设备与路径适配 |
| 评估对齐与指标 | latent/文本转换 | 加完整trip ID一致、各split SHA/长度/全局逐层与完整tuple统计；非生成指标 | 增加审计 |
