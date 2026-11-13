# 完整TEST的冻结RQ重构诊断（CPU）

用户允许先推进少卡实验；当前无空闲GPU，因此在CPU重放Chengdu完整60288条TEST。来源是已完成100epoch/seed42的RQ及其完整corpus，启动前校验终态状态、checkpoint及corpus和TEST索引SHA，按trip ID逐条匹配官方TEST，不抽样或取交集。运行路径与代码Git写入run.json。此步骤不训练LLM，不是自由生成，不能代替HTP Table1复现或H1–H4结论。

一个样本是完整native trip；使用真实编码的四层tuple、真实3bit长度类别和给定真实route。它是oracle重构，点数信息通过长度类别和tuple数给出，不能把这一条件称为未知点数预测。输入encoder已在完整语料阶段运行，本步骤只解析官方desc+answer并调用原decoder；不建立新采样视图、不截轨迹。

来源encoder是原三层stride2、全局注意力网络；码本为32/64/128/256，每层64维，梯度RQ；decoder及码本全部冻结，FP32、CPU、batch64、8个Torch线程。模型初始化后严格加载已训练checkpoint，随机种子42仅控制初始化过程，不进行优化；optimizer、epoch、学习率、loss权重、辅助目标均不适用。CPU线程/环境和完整模型配置记录在run.json。原100epoch训练参数见来源RQ记录，不是本次重复训练预算。

沿用官方decode：四层code求和及输出投影，给定道路及几何经原decoder输出TRAIN z-score空间中的percent增量和dxy；逆归一化后abs(cumsum(percent))、clip[0,0.9999999]，在route拼接几何的经纬度平面上插值，再加度偏移。调用方不向decoder传真实GPS或time；GPS重放后的长度必须与oracle bits/tuple推导及对应真实点数完全一致，所有值有限。原始及重构GPS只保留远端。

主诊断为同trip/native点索引的球面haversine距离（半径6371000m），报告按点mean/RMSE/p50/p90/p95/p99/max及等trip均值。坐标不先round，无DTW、时间扭曲或重新map matching；这不是纵向s/横向l误差。另报告原八个分布指标（仅重构GPS按官方round6）和PR-Wasserstein米及物理分布，字段明确命名oracle_distribution_metrics，不执行paper_gate。物理统计仍用真实native时间和重构点index×给定城市cadence10秒，不把真实持续时间用于重构时间重标定。

完整覆盖/ID/长度/finite及来源不变通过，只代表诊断管线完成；重构数值如实报告，无事后质量门槛，不据TEST调参。运行失败保留原目录与错误。完成后单独入Notion看板；运行中进度写执行页，不能提前标完成。

| 方法组成 | 原HTP生成链 | 本次oracle诊断 | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 完整TEST trip | 全部60288条同split | 无子采样 |
| 视图/覆盖 | 原native trip | 相同，无多视图 | 否 |
| 输入/单位 | LLM预测code/长度，给定route | 真实code/长度，给定route | oracle条件不同 |
| encoder/downsampling | 冻结RQ生成解码 | 源corpus已经编码，本步骤不编码 | 执行范围不同 |
| token支持 | 三层stride2、全局感受野 | 同来源 | 否 |
| quantizer/codebook | 四层RQ固定 | 同checkpoint | 否 |
| decoder/GPS/时间轴 | 官方decode、固定cadence | 同解码函数；oracle点数 | oracle vs生成 |
| 初始化/冻结 | 已训练RQ | 严格加载100epoch，全部冻结 | 相同 |
| reconstruction/VQ loss | 推理无优化 | 无优化，事后配对距离 | 不适用 |
| 新loss | 无 | 无 | 不适用 |
| 训练超参数 | 无；推理GPU | 无；CPU FP32 batch64/8线程 | 硬件/batch改变 |
| 评估对齐 | 自由生成分布 | native点配对+oracle分布 | 不作生成或H1结论 |
