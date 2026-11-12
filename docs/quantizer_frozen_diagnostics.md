## 本次冻结干预的精确方法
固定256 validation、batch8、seed42，加载对应best.pt并eval，不训练任何模块。input native local6：fraction、dx/30、dy/30、log1p(v)/log31、log1p(dt)/log31、valid；源CNN三次stride2/context64及单VQ/FSQ512、decoder/aux保持。没有prior条件或多视图。
original重算；shuffle用CUDA generator seed42在每个batch的非空块之间同排列打乱完整单码ID与q64，road/duration/点数不变；constant将fraction=.5、dx=dy=speed=0，保留dt/valid/padding/长度/road/duration并重新编码；duration-only用原q与road/duration，从duration桶几何中心/cadence(Ch10s/Po15s)四舍五入并clip1..200决定点数，重新算parity解码。输出fraction/offset线性插值回原timestamp仅用于评分，区间外端点保持。
解码为fraction首值+差分累计后road米制插值，添加dxdy/30反缩放偏移并反投影GPS。original/shuffle/constant用真实原点数oracle；duration-only替换计数。GPS RMSE按同原GPS点；constant逐码层及完整tuple agreement分母为全部非空road块。单码本tuple就是一个packed ID，不虚构四层。无正式诊断pass门槛，不能替代RQ候选gate或称生成结果。
|组成|原始冻结评估|本次干预|变化|
|---|---|---|---|
|样本物理单元|256 native整trip/road块|相同|否|
|视图覆盖|完整native|无重采样|否|
|输入特征单位|local6|constant清空4列|仅该arm改变|
|encoder/downsampling|CNN3stride2/context64|同权重eval冻结|否|
|token支持|每road单完整ID|shuffle重排ID/q；其余支持不变|仅shuffle归属|
|quantizer/codebook|源VQ512或FSQ8³及投影|冻结|无训练|
|decoder/时间锚点|真实点数parity|duration-only桶秒数计数；评分用原时刻|仅该arm改变|
|初始化/冻结|已训best.pt|相同全部冻结|无新初始化|
|重构/VQ loss|只计算|不优化|无训练|
|辅助loss|只计算源aux1|不优化|无训练/无一致性loss|
|数据/超参|val256/batch8|同批次；shuffle seed42|无epoch/optimizer|
|评估对齐/指标|原GPS逐点|增加RMSE差值与逐层/完整tuple agreement|不调checkpoint或阈值|
