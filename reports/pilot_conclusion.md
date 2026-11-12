# 第一轮快速验证结论（2026-11-13）

10个单种子训练、6个冻结诊断、2个数据审计已完成。它们验证实现和定位失效模式，不代表原研究方案已经完成，也不是HTP复现或正式生成比较。全部训练seed=42、1024 train / 256 validation、5 epochs，最佳epoch按validation GPS RMSE选；test未使用。训练累计 19.08 GPU分钟。详见逐run报告和docs/pilot_method.md。

| Run | GPS RMSE (m) | 完整tuple数 | 最低层PPL | 平均token/轨迹 |
|---|---:|---:|---:|---:|
| chengdu_road8_kmeans_seed42 | 104.940 | 487 | 8.692 | 159.50 |
| chengdu_road8_seed42 | 110.363 | 1 | 1.000 | 159.50 |
| chengdu_road_kmeans_no_position_seed42 | 98.146 | 809 | 2.781 | 153.51 |
| chengdu_road_kmeans_seed42 | 94.649 | 419 | 10.788 | 153.51 |
| chengdu_road_seed42 | 99.018 | 1 | 1.000 | 153.51 |
| porto_road8_kmeans_seed42 | 61.610 | 438 | 19.952 | 228.61 |
| porto_road8_seed42 | 60.340 | 1 | 1.000 | 228.61 |
| porto_road_kmeans_no_position_seed42 | 57.165 | 583 | 1.954 | 227.25 |
| porto_road_kmeans_seed42 | 63.085 | 405 | 23.707 | 227.25 |
| porto_road_seed42 | 58.091 | 1 | 1.000 | 227.25 |

## 观测与判定

- uniform初始化在两城、两种切分中均四层单码坍缩。TRAIN-only残差kmeans恢复码本使用；Chengdu两种切分和Porto road8通过预定义初始化门槛，Porto road GPS RMSE恶化8.60%，超过5%门槛。
- 恒定GPS干预保留长度、empty-road槽位、路段条件和duration，不是纯语义干预。位置编码保留时约91–92%的完整tuple不变；去除绝对块位置后仍约87%不变。码本利用率不能证明编码器学到了轨迹运动内容。
- 去位置后的Chengdu GPS 98.146m，相对同城road-kmeans恶化3.70%；Porto 57.165m，改善9.38%。但两者恒定GPS重构变化绝对值均不足0.1%，未达预定义5%信息利用门槛。Porto第二层PPL=1.954，另未达到健康门槛PPL>=2。两组最终判定均未通过。
- 这些是小样本短训的探索性负结果，不能推断分层Tokenizer研究方向无效。不能因oracle重构改善就声称生成、理解或采样鲁棒性改善。

## 冻结诊断

| Run | 恒定GPS完整tuple agreement | shuffle RMSE变化 | constant GPS RMSE变化 | duration-only RMSE变化 |
|---|---:|---:|---:|---:|
| chengdu_road8_kmeans_seed42 | 91.82% | +6.213% | -0.003% | +13.125% |
| chengdu_road_kmeans_no_position_seed42 | 86.76% | +6.197% | +0.065% | +8.256% |
| chengdu_road_kmeans_seed42 | 91.09% | +6.881% | +0.025% | +10.526% |
| porto_road8_kmeans_seed42 | 92.42% | +2.954% | +0.002% | +4.174% |
| porto_road_kmeans_no_position_seed42 | 87.26% | +9.710% | -0.041% | +2.317% |
| porto_road_kmeans_seed42 | 92.04% | -0.118% | +0.105% | +3.999% |

## 可复现性与解释边界

- 权威代码：4090s:/workspace/guozuyu/HTP-hierarchical-tokenizer。逐run JSON/Markdown记录训练revision、完整命令、配置、种子、缓存SHA和输出路径；训练前均为已提交代码。vendor upstream=66b5f0ccb4b685d5a75729c5ae7e1e8b81b68d75，未修改且未执行HTP复现。uv锁定环境。最近源代码检查：uv run pytest -q，11 passed。
- 每个数据样本为原始整trip，road/road8构造只用native视图；train/validation车辆隔离。同城道路重叠，不是unseen-road划分。CRS仍沿用原数据，未经OSM外部核对。
- 主指标是给定真实road、duration、原始点数/parity的条件重构，不是token-only生成。duration-only去掉点数/parity条件后还保留真实road、duration，时间插值只用于评分；它不是LLM生成实验。
- duration对应观测点持有的半开时间支持；无点道路间隔被记到前一个有点块，末点增加固定城市cadence。它不等于真实路段进入/离开时间。
- encoder/context因果性测试通过；map matching仍来自完整原轨迹，未对截断前缀重新匹配，因此不能声称端到端前缀任务无泄漏。
- 预算没有匹配平均token长度，未执行H1语义probe、H2完整生成、H3残差韵律任务或H4联合SFT；三者均不能据此标记完成。
- 原计划中的学习式切分、VQ/FSQ、教师蒸馏、style/detail/content/POI和多任务仍待前置筛选；依用户要求跳过HTP复现与多seed。

## 下一轮控制实验

先检验量化前网络对GPS/时间输入的敏感度，再加入显式路段局部运动特征（fraction、米制偏移、秒级速度/时间），使用相同切分、码本、decoder和预算，记录输入与首层投影的同时变化。保留固定长度/槽位干预和冻结tuple shuffle，以防把长度或empty-road模式误称为运动语义。在表示信息利用门槛通过前不扩展昂贵联合SFT。
