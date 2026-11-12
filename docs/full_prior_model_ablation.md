# E3′ full-TRAIN prior 配对神经实验（预注册）

本节覆盖 residual_prior_ablation.md 中“统计只用1024 TRAIN”的范围描述。当前统计由6185c76abdc8321baf915181d4287c131aec0120拟合；成都516534条、Porto513770条，排除整个5% holdout用户集与官方test。具体公式和过滤完全相同，来源见full_prior_scope.md。神经训练仍只用原1024 TRAIN，256 validation，seed42，5ep；不是全量神经训练。

每城absolute-fullprior与relative-fullprior均重新从头训练，同一full prior文件与条件架构；唯一组间变量仍为速度列absolute log1p(v)/log31或relative log1p(v/typical)/log31。模型、loss、初始化流程、辅助头、超参、oracle点数/真实时刻典型值条件、best选择方式、probe方法均沿用residual_prior_ablation.md。相对旧1024-prior版本，仅统计population与查表值改变；后者连带改变relative输入、两组decoder/aux条件、kmeans中心、proxy标签与S特征，不是新损失实验。

Chengdu prior SHA256 750205501a9ada7b70543dc05c10f73b6a24db3c4f0d77d12e2a770be15707aa；Porto 99c97daa213a9e313b65fc4bc735ed987bbcbcda596fe11f159a10b10ef0a301。缓存仍为原车辆隔离split；道路可重叠，不是时间外推，完整map matching仍依赖整trip。

配对H3 pilot门槛保持：relative各层PPL>=2/max_share<.95；GPS RMSE<=1.05×absolute；四层PPL几何均值>=1.05×absolute且四层最大码占比均值不增加；R_TS_P相对速度和低速比例MAE均<=.95×absolute。旧绝对速度/停车/类型指标完整报告。每模型R_TS_P对R_TS的5%双增量只是子门槛。与旧1024-prior相比proxy标签数值改变，不能跨prior版本直接比较MAE优劣或算相对改善；只在同一prior的absolute/relative内配对。

|组成|1024-prior源模型|fullprior源模型|变化|
|---|---|---|---|
|样本物理单元|1024整trip/road occurrence|相同1024|神经样本不变|
|视图覆盖|native|相同|无重采样|
|输入特征单位|local6，absolute或relative速度|同定义，relative分母用fullprior|仅查表值连带变化|
|encoder/downsampling|三次stride2，64维因果context|相同|否|
|token支持|road四层tuple+16桶duration|相同|否|
|quantizer/codebook|RQ32/64/128/256，dim64；TRAIN4096块kmeans|相同流程，relative中心随输入变|数值可能变化|
|decoder/时间锚点|post(q)+duration+prior条件，真实点数parity|相同，prior条件值改变|仍是oracle重构|
|初始化/冻结|从头训练；seed42/10042/20042|同随机初始化|无冻结/新预训练|
|重构/VQ loss|fraction/dxy MSE+原RQ commit.25|相同|否|
|辅助loss|绝对速度/停车MSE，lambda1|相同|否|
|数据/超参|统计1024；模型1024/256、5ep、batch8、AdamW1e-4|仅统计扩大；全部神经超参相同|统计population变化|
|评估对齐/指标|同256原GPS点；R_TS控制probe|同方法；S和相对标签随fullprior更新|只做本prior内配对|

诊断仍无新增训练：四arm共用冻结checkpoint。constant输入将fraction=.5、dx/dy/speed=0，保留dt/valid/road/duration/典型值条件；shuffle只打乱同batch完整tuple；duration-only只换点数，典型值聚合仍使用真实时刻/Δt，因此不能称完全脱离原观测时间的生成。记录精确checkpoint/cache/prior哈希、GPU及两份Git。
