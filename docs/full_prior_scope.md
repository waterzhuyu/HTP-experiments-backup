# 典型速度统计扩展到全部允许TRAIN（独立数据实验）

1024条的首轮prior审计显示验证road×时段未见率Chengdu93.91%、Porto73.41%，平均road分量仅0.99%/3.53%。这不足以将实验解释为精确的road/time残差。保留首轮已完成训练/结果，另行拟合full-TRAIN prior，不覆盖任何已有priors.pkl或run。

重新用原始user_id元数据、官方train_index和split_seed20261113，按与prepare.py完全相同的np.unique→rng.permutation→ceil(5%)用户holdout构造允许行集。所有holdout用户的全部轨迹排除，不仅排除当前256条validation；官方test所有行排除，且检查官方train/test traj_id无交叉。验证当前1024 pilot TRAIN均在允许集、256 validation均不在允许集。逐batch扫描可能接触混合test行字节，但只取允许TRAIN进入记录、统计和输出。

按原native数据规则过滤：20–200点、GPS2维有限、t/opath逐点对齐、时间严格递增、合法road ID、opath→cpath可单调匹配。速度仍为相邻GPS经固定城市米制投影后的距离/真实秒数。统计记录只保留index/traj_id/opath/time/speed；不重做map matching，不把完整GPS保存到新artifact。原traj.parquet/train_index/test_index/road_info SHA必须与pilot cache源hash相同。

统计公式、道路原类别处理、本地时区/DST、96 timebins、shrink20、[0,60]拟合速度过滤、[1,60]输出范围、P85自由流proxy、relative curve/volume percentile全部沿用docs/residual_prior_ablation.md，不调超参。唯一区别是拟合population从固定1024扩为所有允许官方TRAIN。保存完整fit row/traj IDs为远端npy并记录hash；prior.pkl存cache SHA、fit revision和scope。新manifest只含聚合数值/hash，不在Notion展开几十万ID。

这是确定性CPU统计；无encoder、quantizer、decoder、loss、epoch、checkpoint或多seed。后续神经模型仍可保持原1024/256、seed42、5epochs；若使用新表，必须另建absolute-fullprior/relative-fullprior配置与run，不能把旧run改标成新表。新配对H3门槛与原表版本相同，不能因结果更好而换标准。

|组成|1024 prior|full-TRAIN prior|变化|
|---|---|---|---|
|样本物理单元|固定1024 TRAIN的后向区间|全部允许TRAIN的后向区间|拟合population扩大|
|视图覆盖|native|相同，无重采样|否|
|输入特征单位|v m/s、Δt s、road类别、local timebin|相同|否|
|encoder/downsampling|无|无|不适用|
|token支持|不生成token|不生成token|不适用|
|quantizer/codebook|无|无|不适用|
|decoder/时间锚点|无decode|无decode|不适用|
|初始化/冻结|确定性统计|相同|不适用|
|重构/VQ loss|无|无|不适用|
|新增loss权重|无|无；shrink20保持|否|
|数据/超参|1024fit，原验证holdout|全官方TRAIN排除整个holdout用户集；同公式超参|数据量变化|
|评估对齐/指标|pilot train/validation查表覆盖|同一pilot集合另报完整拟合覆盖、排除数、IDs hash|增加审计|

解释依旧限于离线TRAIN统计；不把统计扩大当作增加神经模型训练数据或多seed。所有原CRS/完整map matching/稀疏跨road观测区间等限制保留。
