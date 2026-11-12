# RQ 初始化单变量诊断

首轮两组在前几个 epoch 均出现四层单码坍缩。原运行保留，不重写结果。用户要求单种子快速验证，故新增仅初始化变量的 seed42 pilot，非正式统计确认。

对照：相同 city/mode 的 uniform RQ。变量：训练前以 TRAIN latent 做 sequential residual MiniBatchKMeans 初始化。其余模型参数初始化、损失、数据split、预算、learning rate、时长与解码保持相同。

流程：模型完成随机初始化后设 eval（关闭dropout），按固定TRAIN顺序、batch8收集前4096个非空块latent（不足则用全部）；不使用validation/test。对第l层残差运行 sklearn MiniBatchKMeans(n_clusters=K_l, random_state=42+l, n_init=1, batch_size=1024, max_iter=50, reassignment_ratio=0)，将中心拷贝到码本并减去该中心后拟合下一层。收集过程独立DataLoader generator及fork_rng，保持后续训练随机顺序不被预处理改变。初始化日志记录pool大小、层数和前后量化MSE。然后所有模块继续可训练，仍5epochs；不做AE warmup、不冻结模块、不换loss、不加正则、不增加训练步数。

预先判据：各层validation perplexity≥2且max_share<.95，且GPS oracle RMSE相对同mode uniform不增加超过5%。任何一层失败即判未通过。至多先做两种mode各一次，不扫超参/seed。只支持当前小数据探索结论。

|方法组成|uniform对照|train_kmeans|变化|
|---|---|---|---|
|样本物理单元|整trip内road块|相同|否|
|视图与覆盖|native|相同|否|
|输入与单位|MBR GPS，局部fraction/dxy目标|相同|否|
|encoder/downsampling|官方块内Encoder+池化+因果context|相同|否|
|token支持|对应mode的road8或road|相同|否|
|quantizer/codebook|RQ [32,64,128,256]|相同|否|
|decoder锚点|原点数oracle|相同|否|
|初始化与冻结|code uniform(-1/K,1/K)，无冻结|码本TRAIN残差kmeans，其余相同|是，仅此项|
|重构/VQ loss|Lpercent+Ldxy+原cumulative RQ|相同|否|
|新增loss|无|无|否|
|数据超参|1024/256，5ep，seed42|相同；另加初始化CPU时间|仅初始化额外成本|
|评估|原指标与冻结健康门槛|相同|否|
