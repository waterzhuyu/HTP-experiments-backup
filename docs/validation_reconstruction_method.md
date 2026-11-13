# 完整验证集的冻结RQ重构误差诊断

目的：在已完成100epoch的原HTP RQ上，区分官方预处理目标/几何还原与预测percent、dxy带来的GPS误差。不更新参数、不重新编码或选择checkpoint、不基于TEST调参。这是阶段0诊断，不能代替LLM生成/Table1匹配或正式H1–H4。观测数值无预先质量阈值，只对来源一致、完整覆盖、对齐与finite作工程检查。

样本为冻结完整VALIDATION中的每条native trip，Chengdu26058条；来自原TRAIN按用户组seed20261113留出的全部验证集，验证用户与TRAIN无交集。沿用源cpath/geometry及预处理percent_dist、dxy，按trip ID排序；raw分区索引、processed pickle和完整RQ corpus的ID集合必须完全一致，不取交集、不抽样。验证路线与训练可共享，本诊断不声称跨道路泛化。没有多视图、窗口、插值或时间对齐变换。

输入code来自原100epoch/seed42 RQ完整验证语料，四层梯度RQ词表32/64/128/256、每层64维；真实三bit长度类别与给定route。来源encoder三次stride2、全局注意力，约8点/tuple并非独立8点块。本次不重新运行encoder，不训练或修改码本。严格加载相同RQ checkpoint，decoder FP32/CPU/eval/no_grad、batch64、Torch8线程，seed42仅控制初始化，无优化；学习率、epoch、optimizer、loss权重与新增loss均不适用。运行JSON保存checkpoint/语料/预处理/路网/road embedding和源码SHA及完整来源架构配置。

decoder输入为四层code、码长、真实长度bits、road ID+1（0留padding）、按city MBR分别归一化的道路lon/lat几何，原road embedding与原decoder全部冻结。输出为TRAIN标准化的路线进度增量percent和dx/dy；有效点数按oracle bits/tuple数恢复，必须等于验证原生点数。decoder不接收真实GPS、timestamp或目标percent/dxy。读取真实目标仅用于后续显式oracle替换，不能称为独立预测。

目标percent_dist=diff([0]+path_percent)，无量纲；dxy是lon/lat度偏移。真实目标通过TRAIN均值/标准差标准化至与decoder输出相同空间。固定四种替换，全部相同trip/route/点索引，不寻找最佳权重：

| 诊断 | percent增量 | dxy | 含义 |
|---|---|---|---|
| true_percent_true_dxy | 真实目标 | 真实目标 | 预处理目标经官方几何函数回放的误差 |
| pred_percent_pred_dxy | 原RQ预测 | 原RQ预测 | 完整冻结RQ oracle重构 |
| pred_percent_true_dxy | 原RQ预测 | 真实目标 | 仅percent预测的反事实诊断 |
| true_percent_pred_dxy | 真实目标 | 原RQ预测 | 仅dxy预测的反事实诊断 |

四组均调用未修改vendor的同一GPS纯代码块：percent逆标准化→cumsum→abs→clip[0,0.9999999]；给定route按道路顺序连接LineString，在经纬度平面按归一化进度插值；dxy逆标准化后以度相加。道路ID由累计几何长度searchsorted获得。没有重做map matching、时间扭曲、轨迹对齐或坐标修正。仅true-target组合使用FP64标准化真实目标；模型输出保持FP32原值，其余还原按同一NumPy/Shapely实现。模型预测原始目标留远端pickle，其余大GPS数组只内存计算，不传本地/Notion。

主指标为相同trip、相同native点索引的未round经纬度haversine（R=6371000米），输出全体点mean/RMSE/p50/p90/p95/p99/max及等trip均值。四组是耦合的反事实替换，不是正交、可加的纵向/横向误差分解；不将两组差值称为独立因果贡献。另报告全验证有效点percent MSE和dxy双坐标MSE（TRAIN z-score空间，排除padding），不是batch平均训练loss。未计算官方分布指标，不运行Table1 gate，不更新H1 gate。没有时间预测：保留native点索引用于重构对齐，未执行速度或固定cadence评测。

| 方法组成 | 原HTP冻结RQ oracle | 本次诊断 | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 整条native trip | 全26058条VALIDATION | 评估split明确为VAL |
| 视图构造与覆盖 | native，无多视图 | 相同，全覆盖 | 否 |
| 输入/单位 | RQ code/长度bit/给定route | 相同，额外读取真实标准化目标作显式替换 | 部分组合oracle条件更强 |
| encoder/downsampling | 原三层stride2+全局注意力 | 已在来源corpus编码，本次不编码 | 执行范围区别 |
| token支持 | 约8点/tuple，全局感受野 | 同源 | 否 |
| quantizer/codebooks | 32/64/128/256梯度RQ | 全冻结，同checkpoint | 否 |
| decoder与GPS | 官方预测percent/dxy后还原 | 相同decoder；四组固定预测/真值替换后同一还原 | oracle反事实诊断 |
| 初始化/冻结 | 已训练100epoch checkpoint | 同一SHA，所有参数冻结 | 否 |
| reconstruction/VQ loss | 推理不优化 | 无优化，另报告事后MSE/距离 | 非训练loss |
| 新loss/权重 | 无 | 不适用 | 无 |
| 训练超参数 | 不适用 | 不适用；CPU FP32 batch64/8线程 | 硬件预算单列 |
| 评估对齐/指标 | oracle可用native点索引 | 精确trip/native点对齐，四组配对距离 | 无Table1/H1结论 |
