# E-detail：局部随机细节改善分布，但未解决整体物理质量

单seed42、640步的6个小头训练与6个实际生成token重解码均已完成。保留12条重解码工程失败：6条checkpoint版本元数据加载失败，6条CPU/GPU数值检查失败；修正不改变权重或门槛。全部正式生成重解码使用同城同64条冻结LLM文本，原CUDA decoder坐标逐点精确重现（最大差异0），生成点数与时间由duration推得，不使用真实点数。

| 城市 | 评估输入 | 小头 | 横向W(m) | PR-W(m) | ACF1绝对误差 | 速度JS | 停车JS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| chengdu | oracle | regression | 7.1165 | 6.6782 | 0.0113 | 0.033048 | 0.092336 |
| chengdu | oracle | gaussian | 1.3513 | 1.2566 | 0.8604 | 0.057091 | 0.241509 |
| chengdu | oracle | ar1 | 1.4095 | 0.8924 | 0.7451 | 0.053106 | 0.209791 |
| chengdu | generated | regression | 6.8061 | 6.3953 | 0.0597 | 0.102094 | 0.034783 |
| chengdu | generated | gaussian | 1.2604 | 1.0340 | 0.8647 | 0.139111 | 0.449450 |
| chengdu | generated | ar1 | 1.4536 | 0.7665 | 0.7316 | 0.136713 | 0.438269 |
| porto | oracle | regression | 4.7934 | 4.5215 | 0.1271 | 0.006844 | 0.007520 |
| porto | oracle | gaussian | 1.4777 | 1.2497 | 0.8979 | 0.027771 | 0.135073 |
| porto | oracle | ar1 | 1.0171 | 0.9643 | 0.7881 | 0.025524 | 0.122947 |
| porto | generated | regression | 4.7201 | 4.4019 | 0.0705 | 0.083075 | 0.153441 |
| porto | generated | gaussian | 2.1555 | 1.9462 | 0.7997 | 0.108290 | 0.090443 |
| porto | generated | ar1 | 1.6983 | 1.6167 | 0.6834 | 0.104366 | 0.025068 |

oracle为真实codes/原点数/时间锚点、VAL256；generated为实际G-only64条生成文本、生成点数/时间。两者总体、ACF块划分及对齐不同，不跨表直接比较数值当作改进量。前者ACF按原feature块，后者按连续同opath观测段；W在各自总体比较，无逐点配对。完整8项、mean/sample GPS（仅oracle）、道路等级方差、σ/ρ、所有SHA与配置见逐run报告。

## 预设门槛与观测

oracle局部gate：两城Gaussian相对局部回归均通过，横向W下降81.01%/69.17%，PR-W下降81.18%/72.36%；AR相对Gaussian的ACF1误差下降13.41%/12.23%，且其余局部保护通过。该gate没有要求速度/停车，因此通过不能解释为全部运动质量改善。

generated迁移gate在重放前增加物理保护。两城Gaussian相对局部回归均未通过：速度JS分别增加36.26%/30.35%；成都停车JS由较小基数增长约12倍，完整绝对值见表。Chengdu AR相对Gaussian的ACF误差下降15.40%、PR-W改善25.87%，但横向W增加15.33%，超出5%保护，未通过。Porto AR相对Gaussian各门槛通过：ACF误差下降14.54%、横向W下降21.21%、PR-W下降16.93%，速度和停车也改善。

**Porto AR的通过只针对Gaussian这一配对基准，而Gaussian相对回归失败；不能将局部通过外推为整条方法替换通过。** AR的绝对ACF误差仍大；速度JS相对回归仍更差。随机偏移能补回道路距离的边际分布，却可能使慢行/停车GPS产生抖动，是当前结果支持的风险解释，不是已经证明的唯一因果机制。没有追加seed/epochs/放宽门槛。

## 可复现信息

- head训练实际Git：5cf8f2b110901476fa6352c19cd2ae2c1e7d2f7a；6个config `detail_{city}_{regression|gaussian|ar1}_seed42.json`，输出`artifacts/detail/`。
- 成功重放实际Git：5b0ea676a4526c0dd2c38b669e97442418afb376；6个`detail_generate_{city}_{head}_seed42_v3.json`，输出`artifacts/detail_generation/`。原配置/v2失败保留。
- 配对脚本：`uv run python -m hierarchical_tokenizer.detail_report --city CITY`；`uv run python -m hierarchical_tokenizer.detail_generation_report --city CITY --suffix _v3`。检查源特征/生成文本SHA、共同配置与完全相同冻结参考，不改原metrics。
- 完整方法和强制12项变化表：docs/detail_training_method.md、docs/detail_generation_method.md。原Cartesian只作描述性参考，新局部回归/随机头之间才是同预算配对。

## 流匹配容量对照已完成，均未通过筛选

两城CPU各640步、seed42，25410参数的两层k3时间卷积条件流，Euler32。沿用同冻结oracle特征；独立sample42042评价分布，4对反向noise的MC8估计均值仅作GPS保护项，不作为解析均值。依据预先固定的ACF/分布/物理门槛，未将它预称为数学上界。

| 城市 | 横向W(m) | PR-W(m) | ACF1误差 | 相对AR的ACF误差变化 | 相对AR横向W变化 | 相对AR PR-W变化 | 总gate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Chengdu | 2.9437 | 1.8682 | 0.4148 | −44.32% | +108.85% | +109.34% | 未通过 |
| Porto | 2.3827 | 2.4297 | 0.4373 | −44.51% | +134.27% | +151.96% | 未通过 |

成都速度/停车JS改善7.92%/15.21%，Porto恶化18.26%/50.59%；mean8 GPS为88.3840/46.4502m，相对AR变化小。时序相关性改善伴随边际偏移误差恶化，完整门槛均失败，因此按预设规则不再把这两个flow配置推进生成token迁移，不追加seed或轮次。不能将此有限容量/预算结果泛化为流匹配方法无效。实际运行Git732a55dd876ec61403204ccc8200d40dcdba974c，输出artifacts/detail/detail_{city}_flow_seed42，完整方法docs/detail_flow_method.md。

E-detail本轮快速筛选已覆盖局部回归/异方差Gaussian/AR(1)/时间卷积flow参考，并补了符合预先筛选条件的生成token诊断。未发现能同时解决偏移边际分布、时间相关性和物理指标的整体赢家。完整E4/style/content/POI、多任务等仍未完成，goal保持active。

