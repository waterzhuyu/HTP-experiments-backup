## 本次冻结 probe 的12项差异表
源checkpoint的absolute/relative及prior范围差异见源训练表；以下单独比较当前checkpoint内R_TS与R_TS_P以免混淆。
|组成|R_TS控制|R_TS_P probe|变化|
|---|---|---|---|
|样本物理单元|固定1024/256整trip|完全相同|否|
|视图构造覆盖|native整trip|相同，无重采样|否|
|输入特征单位|原Node2Vec cpath均值128+T5+S3|再拼非空road块q均值64|维数136→200|
|encoder/downsampling|不使用tokenizer特征|源CNN3次stride2+因果context eval冻结|新增冻结特征，网络未更新|
|token支持|不适用|每road完整RQ tuple求和再均值|保持源token支持|
|quantizer/codebook|不适用|冻结RQ4 32/64/128/256 dim64|无码本拟合|
|decoder/时间锚点|未执行GPS解码|未执行GPS解码|不适用|
|初始化/冻结|线性probe从头拟合|相同；源tokenizer全冻结|无tokenizer更新|
|重构/VQ loss|无|无|不适用|
|新增loss权重|Ridge Σ残差²+10||w||²；分类balanced Logistic C1|相同|否|
|训练数据超参|TRAIN-only scaler；SVD Ridge10；分类lbfgs/maxiter2000/tol1e-4/seed42|相同|否|
|评估对齐指标|同256整trip的5任务MAE/RMSE/R²/F1|相同|增加量化特征增量|
模型训练与probe使用同一验证集，属于探索，不是独立确认。完整prior标签为后向时间加权mean(v/typical)与mean(1[v<.5typical])，阈值固定。旧mean speed/stop/type全部保留，回归预测不裁剪；无学习的分类阈值。
