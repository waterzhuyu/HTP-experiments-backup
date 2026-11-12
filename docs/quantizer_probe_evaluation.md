## 冻结probe评估差异表
加载各自训练best.pt，eval且冻结全部encoder/投影/量化器/decoder/aux。只提取表示；不执行GPS解码、不优化tokenizer。P为完整单码ID反解q64的road块等权平均；FSQ三个标量打包后经过其已训3→64投影，P_L1=P，不能虚构P_L2..4；Z是额外FSQ投影前的context64。
|组成|R_T控制|R_T_P probe|变化|
|---|---|---|---|
|样本物理单元|固定1024/256整trip|同一split/sample|否|
|视图构造覆盖|native|相同，无视图|否|
|输入特征单位|Node2Vec cpath均值128+T5|拼P64|133→197维|
|encoder/downsampling|不使用tokenizer特征|源CNN三次stride2/context64全冻结|只增加已训特征|
|token支持|不适用|每road一个VQ/FSQ512 ID|源支持不变|
|quantizer/codebook|不适用|源单码本参数/投影冻结|无新量化训练|
|decoder/时间锚点|未执行GPS解码|未执行GPS解码|不适用|
|初始化/冻结|线性probe从头|线性probe从头，tokenizer冻结|无新增tokenizer初始化|
|重构/VQ loss|无|无|不适用|
|新增loss权重|Ridge L2 alpha10；分类balanced Logistic C1|相同|否|
|训练数据超参|TRAIN-only scaler；SVD Ridge；分类lbfgs/maxiter2000/tol1e-4/seed42|相同1024条|否|
|评估对齐指标|同256整trip，MAE/RMSE/R²/type F1|相同；与旧RQ_R_T_P再配对|只是同validation探索|
labels为后向Δt加权mean speed m/s、stop(v<=.5m/s)比例与原flag/call_type；速度/停车也是源aux监督，不能当作独立语义迁移。回归不裁剪。probe子门槛是R_T_P对R_T双MAE下降>=5%；最终候选门槛还要求对RQ不退化及重构/token/F1等，不能混淆。
