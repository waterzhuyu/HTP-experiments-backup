# H1完整native分类标签、线性探测与两层MLP

本项只准备组件，尚未运行真实H1、没有H1结果、未训练LLM。正式runner仍需两城阶段0完整执行与Table1审查后才调用。现有代码没有CLI或自动队列入口，不绕过前置。阶段0真实GPU任务及其源码/vendor/uv.lock不变。

## 样本、标签与输入隔离

一个样本是完整native trip，没有新窗口、插值、降采样或新view。`h1_labels.load_travel_type_labels`读取已冻结prepared目录，只读traj_id/user_id/原始类型列：Chengdu flag、Porto call_type；不读GPS、时间、duration、cpath或LLM文本。它单独校验raw parquet及三分区index SHA、固定完整人口/seed20261113、trip位置索引、完整互斥分区、TRAIN/VAL用户零交叠；沿用官方TEST用户/道路重叠局限。

类别取TRAIN原始非负整数的sorted unique，保留原整数含义、不重新编号写回标签；内部softmax列按声明顺序映射。Chengdu须2类、Porto须3类，否则停止检查数据，不自动合并/丢类；VAL/TEST不参与确定值域，出现TRAIN之外类别也显式失败。只读schema检查已确认两城对应字段均为int64；未据schema推断实际值域、标签质量或任务可预测性。没有把这些标签加入RQ/LLM输入或E4弱监督，E4二选一用途仍须在该阶段预注册。

`travel_type_split`要求特征与标签city/split/task/view/data路径/样本数一致，prepared/raw/全部index来源SHA逐项相等，再按traj_id精确join。禁止行位置假定、重复ID、缺失/额外样本或静默取交集。目标labels与input features分开保存。当前独立标签loader只实现出行类型；拥堵/异常停车的规则标签、TRAIN统计、VAL冻结阈值仍待实现，不能用现有类型列替代。

features保持h1_full_trip_features.md与h1_source_loading.md定义：原始Node2Vec均值R128；各层码本均值P_L1至P_L4各64；四层均值求和P64；R+P192。原RQ来自阶段0、100epoch/seed42、四码本32/64/128/256×64、三次stride2及全局注意力。此步骤不调用或训练RQ；约8点/tuple不是固定秒或独立局部8点。接口只接受full_native的travel_type/congestion/abnormal_stop，拒绝前缀、下一路段、目的地、检索和TTE。未来接入后两种规则标签前，不能宣称其已被评估。

## 探测器与预定共同预算

`h1_probes.fit_classifier`只接受TRAIN和VALIDATION角色，拒绝TEST作为fit参数及TRAIN/VAL trip ID交叠；TEST只经已拟合对象的predict与独立metrics函数。线性与MLP使用相同完整TRAIN、50epoch、batch1024、seed42，没有drop_last/重采样/类别权重、scheduler或early stopping；每epoch shuffle、所有尾批参与。每个feature/head组合独立从头初始化，不共用前一模型权重或最优epoch。配置在configs/h1_classification_probe_seed42.json；不是已执行的真实预算。

输入按每维TRAIN均值和population std标准化，FP64计算统计，std=0时scale=1；VAL/TEST复用该统计，转换FP32。线性为Linear(D,C)含bias；两层MLP为Linear(D,128)→ReLU→Linear(128,C)，含bias，无dropout/额外层。均CPU FP32，PyTorch默认Linear初始化，seed42；记录实际参数量（线性C×(D+1)，MLP128×(D+1)+C×129）。D不同带来的参数量差异明确报告，不据此直接声称信息解耦。

总loss为标准无权重分类CE：`L=mean_i[-log softmax(logits_i)[y_i]]`，每minibatch按实际样本数平均；epoch训练loss按样本数加权平均报告。无RQ重构、VQ、对比、一致性或额外监督loss。AdamW lr1e-3、wd1e-4、betas(0.9,0.999)、eps1e-8、gradient norm clip1；全部head参数可训，输入数组和来源模型冻结。无GPU自动选择或资源占用。

所有50epoch都执行，每epoch在完整VAL评估，以fixed-class macro-F1最大值选择checkpoint；完全同分取最早epoch。选择仅涉及head权重，标准化始终TRAIN-only，不以TEST选epoch、阈值或超参。初始化使用隔离CPU RNG，shuffle另用独立seed42 Generator，所以不同D/不同head的同ID样本每epoch顺序一致；返回实际epoch顺序ID SHA、例数/优化步、验证曲线、best epoch及best state。函数恢复调用前CPU RNG和deterministic设置；不声称跨机器/PyTorch版本逐位一致。未实现训练中断恢复，不可把返回最终权重当成可恢复optimizer checkpoint。

## 评估与输出

主要指标macro-F1，混淆矩阵按声明class列/行，`F1_c=2TP_c/(row_sum_c+column_sum_c)`；零分母为0，对所有预声明类别等权平均，不删除某次预测/评估缺席的类。另报每类support/F1、accuracy、Acc@min(5,C)，同logit时按声明类别顺序稳定排序。二/三分类的top5必然无鉴别力，因此不作H1主结论。非法标签、非finite输入/logits、维数变化直接失败，不丢弃坏样本。

返回CPU模型、TRAIN mean/scale、class顺序、config、真实参数量、TRAIN class count、全部训练/VAL曲线和选择信息。组件不写实验文件，未来runner必须保存这些值及真实数据/代码SHA、精确命令/配置、全部TEST逐trip预测和metrics到独立远端输出，再按唯一实验ID同步三处。当前不计算H1增量门槛，不以类型分类单独替代内容/韵律完整矩阵、START/TrajCL或H1决策。

## 方法差异表

| 方法组成 | Notion H1要求 | 当前分类组件 | 变化/待完成 |
|---|---|---|---|
| 样本物理单元 | 各任务整trip或指定视图 | 整native trip | 内容任务另做 |
| 视图构造与覆盖 | 完整/前缀/奇偶 | 只完整native，其他拒绝 | 前缀/奇偶未接入 |
| 输入特征与单位 | R/P/R+P均值池化 | 原无量纲向量，TRAIN标准化 | 明确共同probe预处理 |
| encoder/downsampling | 冻结100epoch RQ | 不调用encoder | 冻结 |
| token时间/空间支持 | 原约8点且全局感受野 | 原缓存不变 | 否 |
| quantizer/codebook | 四层分别评估 | 支持七组已有feature | 无RQ优化 |
| decoder/GPS/时间锚点 | 不要求生成 | 未执行GPS解码 | 不适用 |
| 初始化/冻结模块 | 线性与两层MLP | head seed42从头，输入冻结 | 初始化/参数量明确 |
| reconstruction/VQ loss | H1不重训RQ | 无，只有head CE | 否 |
| 新增loss与权重 | 各任务监督probe | 分类CE权重1 | 其余任务待实现 |
| 训练数据与超参 | 同冻结完整分区、单seed覆盖 | 计划fullTRAIN50ep/batch1024/seed42 | 目前只合成测试 |
| 评估对齐与指标 | 完整任务矩阵与H1门槛 | ID精确join/fixed-class macro-F1/VAL选择 | 正式评估未执行 |

## 验证与局限

命令：`CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --frozen pytest -q tests/test_h1_labels.py tests/test_h1_probes.py tests/test_h1_sources.py tests/test_h1_features.py`。74项通过（5.79秒）。新测试实际训练CPU微型线性/MLP，包括线性可分/XOR非线性、精确记录CE调用验证每条样本及尾批、相同seed复算及两head相同shuffle、TRAIN-only标准化/TEST预测不改权重、与sklearn逐类macro-F1独立对照、稳定tie及最早VAL epoch。8条合成文件完成来源→原始标签→按ID join→TRAIN拟合/VAL选择→独立TEST评估，另测Porto三类字段分支和跨城/跨来源混入拒绝；并非真实数据小样本或全量H1结果。

首次单测1失败/64通过（5.49秒）：fixture错误要求对TRAIN恒定维度被大幅改变的OOD测试点仍保证准确率1。修正为同支持范围检查分类能力，保留该OOD输入以独立检查不重拟合mean/scale/权重；没有改变模型算法、真实数据或指标以迁就测试。后续65项通过，标签链加入后73项通过，再补Porto分支后最终74项通过。失败是单测假设不成立，不是实际H1模型失败或可报告科学负结果。

剩余：两城阶段0 gate与正式运行/归档入口、真实全量feature/label集成、拥堵/异常停车、前缀/检索、START/TrajCL教师及全部H1对照和决策。正式H1未启动，看板不增加组件测试记录。
