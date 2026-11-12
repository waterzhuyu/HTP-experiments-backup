# 显式运动辅助目标与聚合对照（2026-11-13）

本轮新增2训练、2冻结内容诊断、6冻结probe，共10条；累计16训练、10内容诊断、10probe、2数据审计=38条看板记录。仍为seed42、1024/256、5epochs；不复现HTP、不做多seed。原研究目标仍未全部完成。

运行代码revision：571052ee51cfeb9009dc57d4aced18d0d81b5436。19 tests passed in8.30s。全部源/结果代码先提交再运行；报告工具后续提交7b7ed26，未改变已完成实验。完整方法见docs/motion_auxiliary_ablation.md与docs/weighted_probe_method.md；逐run完整配置/命令/cache和checkpoint SHA见reports/results与逐run.md。

## 主要门槛：原均值probe

|城市|GPS基线→辅助 m|GPS变化|速度MAE R+T→R+T+P m/s|速度MAE下降|停车MAE下降|类型macro-F1差 vs R+T|最终gate|
|---|---:|---:|---:|---:|---:|---:|---|
|chengdu|97.381→88.117|-9.51%|1.1486→0.6817|40.65%|27.39%|+1.31pp|通过|
|porto|47.320→45.950|-2.90%|0.8097→0.4846|40.15%|26.92%|-0.04pp|通过|

通过标准预先固定为：所有码本PPL>=2且max_share<0.95；GPS不恶化>5%；原均值R+T+P相对R+T的速度及停车MAE均下降>=5%。没有用次要加权probe替换主要门槛。每road仍是同一完整四层tuple+duration，平均token数不变。

辅助head仅新增4290参数，训练期从64维完整tuple量化向量预测[vbar/15,stop_fraction]；输入、切分、RQ、GPS decoder与原loss权重不变。新增辅助MSE权重1，按有效块与两目标均值。后向观测区间按终点归块，首点权重0；时间加权目标严格覆盖trip总秒数，测试验证这一恒等关系。共同模块初始化和shuffle RNG保持，辅助头CPUseed10042。

运动proxy与辅助训练使用同一物理目标，因而这些结果证明可读性和探索性持出车辆效果，不构成独立任务或H3语义结论。same validation选best-GPS epoch并多次探索，不作统计显著声明。

## 分类取舍和时间加权诊断

|城市/模型|pooling|速度MAE下降 vs R+T|停车MAE下降|类型F1差 vs R+T|
|---|---|---:|---:|---:|
|chengdu/local_motion|原均值|1.62%|-0.41%|+0.13pp|
|chengdu/local_motion|后向秒数|5.20%|9.89%|+1.41pp|
|chengdu/motion_aux|原均值|40.65%|27.39%|+1.31pp|
|chengdu/motion_aux|后向秒数|68.86%|48.46%|-1.01pp|
|porto/local_motion|原均值|2.33%|2.51%|+4.14pp|
|porto/local_motion|后向秒数|0.43%|7.91%|-3.96pp|
|porto/motion_aux|原均值|40.15%|26.92%|-0.04pp|
|porto/motion_aux|后向秒数|64.22%|50.88%|-6.87pp|

时间加权不仅改变P，也把R改成同一后向观测秒数加权的opath Node2Vec；不能将跨pooling变化全部归因P。对辅助前后只能在相同pooling/R+T控制下比较。Chengdu已有baseline在时间加权下通过双proxy，说明原均值probe确实可能低估部分运动信息。Porto原均值类型F1由baseline的+4.14pp变为辅助的−0.04pp（相对同一R+T），下降约4.18pp；加权辅助的类型F1也下降6.87pp。必须保留，不称全面理解改善。

## 冻结内容诊断

|城市|常量内容tuple agreement|常量内容GPS RMSE变化|shuffle变化|duration-only变化|
|---|---:|---:|---:|---:|
|chengdu|0.162%|+43.90%|+26.74%|+16.74%|
|porto|0.269%|+85.93%|+103.30%|+0.47%|

冻结干预确认当前GPS重构依赖tuple内容。主重构仍用真实road/duration/点数parity；duration-only还使用真实road/duration和评分时间对齐，不是LLM自由生成。其余CRS未外查、完整map matching未按prefix重做、共享道路、duration非真实道路通行时间等限制仍保留。所有失败/未过门槛的旧run不删除。

## 下一步：原计划E3'配对残差实验

权威数据事实已核对：Chengdu TRAIN样本起点epoch秒范围1407016997–1407167787（约两天），Porto1372954264–1404163247（约一年）。道路等级字段分别是road_type和highway_type；原路网另有length/speed_kph等属性。不能将Chengdu两天的典型速度表当成年周期交通规律。
下一轮只用固定TRAIN拟合road×工作日/周末×48半小时典型速度，稀疏条目按样本量向道路等级均值收缩，记录分层fallback覆盖、样本数、时间区、自由流统计和缓存hash。比较绝对速度+相同典型值decoder/辅助头条件，与相对典型速度+相同条件；主比较只改变velocity输入归一化。新增条件相对当前aux baseline的改动必须另列，不能把它与残差变量混为一谈。
H3、量化器、语义教师、style/detail/content/POI、正式生成/前缀任务和联合SFT仍待执行；本轮不宣告原计划完成。
