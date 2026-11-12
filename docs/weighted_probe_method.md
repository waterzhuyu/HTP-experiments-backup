## 本次冻结时间加权probe的精确方法

本run不训练tokenizer；加载指定best.pt，原encoder/quantizer/decoder权重全冻结，不执行GPS decode。整trip样本1024train/256validation，same车辆隔离探索集。速度/停车标签按后向观测区间加权：mean_speed=Σ(v_iΔt_i)/ΣΔt_i，stop_fraction=Σ(Δt_i·1[v_i<=0.5m/s])/ΣΔt_i；i>0，首点不贡献。trip_type仍为flag/call_type，不用于tokenizer监督。

对非空road块B，W_B为终点落入块的后向Δt之和。P是完整4层RQ tuple查表求和64维，再按W_B归一化加权；Z和P_L1..4同样权重。R改为Σ_{i>0}Δt_i·原始Node2Vec(opath_i)/ΣΔt_i，128维；EMPTY不贡献权重。T不变：log1p(点数、cpath数、总秒数、Δt均值/std)。R/P/R+P/R+T/R+T+P/R+T+Z、四层P和constant均比较。R与P使用同一观测时间支持；原均值probe的R包含所有cpath，本run的R定义不同，因此跨pooling增益不能全部归因P。

TRAIN-only StandardScaler；Ridge alpha10/SVD，目标Σ(y−Xw−b)^2+10||w||²；分类balanced LogisticRegression C1/lbfgs/max_iter2000/tol1e-4/random_state42，L2类别平衡交叉熵。没有超参搜索、没有额外tokenizer loss、没有视图或正负样本，回归不裁剪。GPU冻结提取，CPU拟合；输出特征维数与标签分布见JSON。

主要比较为同pooling下R+T+P对R+T的速度和停车MAE，分别要求>=5%下降作为本次次要诊断门槛；分类macro-F1为次要。它不能替换辅助目标实验预注册的原均值probe主要门槛，也不是独立确认、H3语义或token-only生成。真实Δt是额外观测信息；所有decoder目标、输出时间锚点和GPS重构均不适用。

|组成|同checkpoint均值probe|本次时间加权probe|变化|
|---|---|---|---|
|样本物理单元|整trip1024/256|相同|否|
|视图覆盖|native|相同，无重采样|否|
|输入特征与单位|源checkpoint配置|相同|否|
|encoder/downsampling|源CNN三次stride2+因果context|相同并冻结|否|
|token支持|每非空road完整RQ tuple|相同|否|
|quantizer/codebook|RQ4 32/64/128/256 dim64|相同冻结|否|
|decoder和时间锚点|不解码|不解码|不适用|
|初始化/冻结|加载指定best.pt|同一best.pt全冻结|否|
|reconstruction/VQ loss|不优化|不优化|不适用|
|新增loss权重|probe CE/L2和Ridge alpha10|相同|否|
|数据与超参|固定1024/256、seed42|相同|否|
|评估聚合/指标|非空块等权P，cpath等权R|P按W_B，R按同一后向区间权重；原F1/MAE/RMSE/R²|聚合改变|

源checkpoint为辅助模型时，其物理辅助训练需另看源run方法；本probe仍全部冻结、无新增训练。正式test未使用；前缀map matching、CRS和共享道路等原局限保留。
