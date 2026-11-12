# H2原始点前缀probe（预注册，单seed42探索）

在G-only SFT占用GPU时，用CPU4threads冻结提取前缀特征并拟合线性分类器。两个城市、road/road8四个已训练checkpoint。tokenizer checkpoint/架构/权重/loss已在h2_generation_method详记；本run无神经训练、无LLM、未执行GPS解码，只有TRAIN-only scaler和logistic probe拟合。

同一个缓存的1024 TRAIN/256用户留出validation，official TEST记录不使用。每条trip原始GPS先保留前floor(.8N)个点，末20%（向上取整）删除；gps/time/opath/occurrence/fraction/offset/speed全部同步裁剪，cpath裁到最后可见occurrence。然后重新计算local_motion6、分块、时长及encoder，不能先编码全trip再截latent。最后prefix点拥有城市cadence10/15秒，不使用下一真实点的时间。R仅平均prefix cpath的原始Node2Vec128（含EMPTY），P平均prefix非空块的完整RQ量化q64（4层求和），T为prefix点数/路段数/首末秒数/Δt mean/std五维log1p。比较R、P、R_P、R_T、R_T_P，不能将类型label、目标路段、目标GPS或全trip时长加入特征。没有多视图/时间插值/目标latent对齐。

目的地标签精确定义为full trip最后**观测点**的opath road ID（而非可能包含尾部EMPTY的cpath末路段），next-road标签为prefix最后可见occurrence后的下一个cpath occurrence，可能是EMPTY路段；若不存在则只从next-road任务排除，该trip仍用于目的地任务。记录各任务实际TRAIN/VAL数量、训练标签类别覆盖、VAL目标road在TRAIN标签里出现的比例，以及最后观测road本来就是目标的比例。保留所有VAL未见目标类别，不通过删除难样本提高指标。最后road baseline top1=prefix last observed road、top5仍只一个预测；TRAIN-frequency baseline按TRAIN目标频次降序（同频按road ID）取前5。

每task/arm独立StandardScaler(只fit TRAIN)+LogisticRegression(C1,class_weight=balanced,lbfgs,max_iter2000,tol1e−4,seed42)。优化目标为scikit-learn默认L2多项logistic NLL及其class_weight；无early stop/验证调参，保存模型。按概率降序取至多5个TRAIN支持类别（并列保持类ID顺序），Acc@1/5以该任务全部VAL为分母。目的地距离=预测top1 road所有静态polyline vertices经纬度均值到真实最后观测GPS的haversine米；没有GPS生成。下一路段只报分类准确率，不与真实GPS错误对齐。报告R_P−R与R_T_P−R_T的Acc1百分点增量；探索性不重新定义研究总gate。

泄露界限：输入/编码器按前缀裁剪，块间因果已测试；但缓存opath/cpath/fraction来自上游**完整trip map matching**，未对前缀重跑matcher，因此不能声称整个pipeline无未来信息。本probe不是原HTP H1复现，也不满足H2相对原HTP比较要求。Porto road8第一层健康门槛失败，作为负对照明确标记，不升级候选。按用户要求不多seed，不把单次差异称统计显著。

| 方法组成 | 完整trip冻结probe | 本次prefix probe | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | native完整trip | 同trip的前floor(.8N)原始点 | 是 |
| 视图构造与覆盖范围 | 整trip单视图 | 原始点先裁后重编码；无重采样 | 是 |
| 输入特征与单位 | local6米/秒，全trip R/P/T | 相同定义仅prefix，无target字段 | 支持变化 |
| encoder/downsampling | 冻结CNN stride8+causal64 | 同checkpoint，重新跑prefix | 无架构变化 |
| token 时间/空间支持 | road/road8半开观测支持 | prefix内重新算，尾点city cadence | 支持变化 |
| quantizer/codebook | 冻结RQ4 32/64/128/256 | 同checkpoint不更新 | 否 |
| decoder 与输出时间锚点 | 无GPS解码 | 无GPS解码；预测road位置仅评距离 | 否 |
| 初始化与冻结模块 | best.pt冻结 | 相同；probe从头fit TRAIN | 否 |
| reconstruction/VQ loss | 不优化 | 不优化 | 否 |
| 新增 loss 与权重 | 类型分类/运动Ridge | 目的地/next-road L2平衡多项logistic | 标签/目标变化 |
| 训练数据与超参数 | 1024/256，C1/maxiter2000等 | 同split和classifier；next-road缺失单独排除 | 标签支持变化 |
| 评估对齐与指标 | motion MAE/type F1 | Acc1/5、目的地米误差、标签覆盖、last-road baseline | 是 |
