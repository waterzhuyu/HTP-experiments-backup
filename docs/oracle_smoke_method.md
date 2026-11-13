# 四条真实数据的 oracle codec 工程检查

本run只验证“已编码的真实token→原始decoder→GPS→指标”接口。使用已完成 `htp_chengdu_corpus_cpu_smoke_seed42` 的TEST4条语料，来源为seed42、4096训练样本、2次更新的RQ smoke checkpoint，绝非正式100epoch模型。没有LLM调用、SFT或自由生成，不计算Table1 gate，不支持H1–H4或生成质量主张。原始GPS/预测坐标只留远端；JSON报告保存聚合值和长度。

每个样本是该冻结分区顺序前4条整native trip；无窗口、插值、多视图和对齐学习。将官方desc与真实answer拼接，由同一parser解析真实四层RQ tuple、真实长度bit和条件road。因此长度bit/tuple数来自GT，必须标为oracle；不能用长度匹配称为LLM正确预测。仅为工程检查，允许读取这4条TEST原始GPS计算诊断，结果不用于训练/调参。先检查checkpoint/语料SHA，所有参数冻结、CPU FP32、batch4、seed42、eval/no_grad，无优化器/epoch/新loss。encoder、64维RQ32/64/128/256、三次stride2来自此前已记录的smoke，不在本run更新。

GPS解码器本身不接收参考GPS/真实时间；其输入为上述oracle tuple/bits/route。逐项执行共享downstream方法中的原始abs(cumsum(percent))、clip、路线插值、度偏移和道路分配。输入codes的M与反序长度bit独立恢复N，要求N等于当前4条参考点数，且坐标有限、ID/顺序完全不变。时间不传解码器；补充速度按生成index×10秒、参考原生time，绝不向参考时长拉伸。训练loss不适用，全部loss权重不适用。

工程通过条件：4条全部parse/decode，无NaN，四条长度一致，原八指标与PR-W和补充物理统计均为有限数。质量数值仅诊断，2步模型的很差数值不是正式HTP性能。没有第一层agreement、probe、检索或码本利用率评测，这些在本run不适用。下一步依然是完成正式RQ100epoch→全语料→SFT2epoch→全TEST预测/解码/评估。

| 方法组成 | 正式HTP生成链 | 本oracle工程检查 | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 全官方TEST整trip | 固定4条整trip | 样本量变化 |
| 视图构造与覆盖范围 | 无多视图 | 相同 | 否 |
| 输入特征与单位 | 生成tuple/bits与route | 真实oracle tuple/bits与route | token来源变化 |
| encoder/downsampling | 正式100epoch RQ，三次stride2 | 2步smoke来源，encoder本run不调用 | checkpoint变化 |
| token时间/空间支持 | 约8点/tuple，全局感受野 | 相同结构，完整四层tuple | 否 |
| quantizer/codebook | 32/64/128/256冻结 | 同结构2步checkpoint冻结 | checkpoint变化 |
| decoder与输出时间锚点 | 预测长度，原GPS重构 | oracle长度，原GPS重构；物理统计10秒cadence | 长度为oracle |
| 初始化与冻结模块 | 正式冻结RQ/LLM | 仅冻结smoke RQ；无LLM | 来源与范围变化 |
| reconstruction/VQ loss | 推理无优化 | 无优化；不适用 | 否 |
| 新增loss与权重 | 无 | 不适用 | 否 |
| 训练数据与超参数 | 本步骤无训练，通常GPU batch512 | CPU batch4/seed42，无训练 | 设备/batch变化 |
| 评估对齐与指标 | 全TEST生成分布+Table1 gate | 同4条重构诊断、finite/长度/身份检查；无Table1 gate | 只工程验证 |
