# 冻结诊断（探索性，无新增训练）

加载各自预注册规则选出的 best.pt，使用同一固定validation，seed42。代码和checkpoint分别记录revision；不选择/更新任何模型权重、阈值或训练集。

四个arms：(1) original逐值重算；(2) shuffled_patterns用CUDA generator seed42在每个validation batch的全部非空块之间打乱完整四层RQ tuple与量化向量，road条件、duration、原点数保持原样；(3) constant_gps把有效GPS输入全部改成MBR中心[.5,.5]，保持padding、真实长度、road/slot/position、duration不变，重新编码；(4) duration_only保持原tuple与road/duration，用duration桶几何中心/city cadence四舍五入决定输出点数，clip到[1,200]，重新算三次downsample的奇偶状态，不用真实点数解码。输出fraction与offset按相对时间线性插值到原timestamp，仅用于评分；超过生成支持范围采用端点保持，全部明确记录。

指标：四arm的GPS RMSE、相对original变化；constant_gps逐层与完整tuple agreement（同一块一一比较，分母为全部非空块）；duration点数clip率。这里shuffle不仅改变运动，可能同时改变位置/序号信息；constant_gps仍保留长度和位置，不能称完全无信息。二者仅诊断依赖，不能等同语义probe。没有显著性检验和正式pass threshold，任何诊断都不能改变先前训练checkpoint选择。

方法变更表：样本/视图范围/encoder/quantizer/decoder参数/初始化与冻结/训练超参/损失相对对应训练run均不变或N/A（无训练）；只有上述明确说明的评估输入扰动、完整tuple排列或decoder目标点数发生变化。重构原生GPS依然走局部road fraction+offset反投影；无LLM生成。
