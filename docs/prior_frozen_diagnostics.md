## 冻结诊断的可复现方法
同一城市固定256条车辆隔离validation，原native GPS点；无新视图或训练。加载对应best.pt（按原验证GPS RMSE选epoch）后eval，所有参数冻结。源网络local6输入：fraction、dx/30、dy/30、log速度/log31、log1p(dt)/log31、valid；absolute以1m/s为速度单位，relative除TRAIN typical。三次stride2 CNN、masked pool、64维两层因果context；无块位置；每非空road occurrence一组RQ4(32/64/128/256,dim64)，含road/16桶duration，EMPTY保持。decoder以量化向量、road Node2Vec128/geometry、duration及后向时间加权typical/15为条件，预测fraction首值+差分、dxdy/30，按真实road插值与米制偏移反投影到GPS。
四arms：original；shuffle用CUDA generator seed42在每batch全部非空块间同排列打乱完整tuple及q，不换road/duration/prior条件；constant将有效fraction=.5、dx=dy=speed=0，保留dt/valid/长度/road/duration/prior，重新编码；duration-only保持原q和条件，用16桶几何中心秒数/city cadence(Chengdu10s、Porto15s)四舍五入、clip1..200生成点数及三次下采样parity，再线性插值fraction/offset到原timestamp仅评分，区间外端点保持。后者仍以真实时刻/Δt聚合typical，不是token-only生成。
original/shuffle/constant以原点数与time anchors评分；GPS RMSE在同一原GPS点上比较。constant逐层agreement与完整tuple agreement分母为全非空road块。所有指标为探索诊断，无正式pass门槛；不得用第一层agreement代替完整tuple或把依赖性当作语义。
无optimizer、训练epoch、重构/VQ/辅助loss更新、正负样本或一致性权重；计算loss仅诊断。源训练5ep/batch8/AdamW1e-4 wd.01/cosine1e-5/clip1/float32/seed42/aux1；其训练方法与prior细节见共享方法，当前配置/两份Git/输出在JSON中。
|组成|原checkpoint原始评估|冻结诊断|变化|
|---|---|---|---|
|样本物理单元|整trip拆road块|同256整trip|否|
|视图构造覆盖|native|同native，不重采样|否|
|输入特征单位|原local6/relative6|constant仅清空上述4列|扰动arm改变|
|encoder/downsampling|三次stride2+因果context|同模型冻结|否|
|token支持|road完整四层tuple|支持不变；shuffle重排tuple|shuffle改变归属|
|quantizer/codebook|源RQ4|权重冻结|否|
|decoder/时间锚点|真实原点数parity|duration-only改计数；评分时间不变|仅该arm改变|
|初始化/冻结|加载best.pt|相同已训参数全冻结|无新初始化|
|重构/VQ loss|仅计算|不优化|无训练|
|辅助loss权重|源模型lambda1|不优化|不适用|
|数据/超参|固定256val/batch8|相同；CUDA shuffle seed42|无训练超参|
|评估对齐/指标|原GPS对齐|加arm差值、逐层/全tuple agreement|诊断指标增加|
