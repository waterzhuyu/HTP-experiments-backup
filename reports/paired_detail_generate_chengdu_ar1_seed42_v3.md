# paired_detail_generate_chengdu_ar1_seed42_v3

生成迁移gate：未通过。

```json
{
  "experiment_id": "detail_generate_chengdu_ar1_seed42_v3",
  "baseline": "detail_generate_chengdu_gaussian_seed42_v3",
  "run_revisions": {
    "ar1": "5b0ea676a4526c0dd2c38b669e97442418afb376",
    "gaussian": "5b0ea676a4526c0dd2c38b669e97442418afb376"
  },
  "analysis_git_revision": "5b0ea676a4526c0dd2c38b669e97442418afb376",
  "relative_changes": {
    "lateral": 0.15330082852461974,
    "pr": -0.2586781953782758,
    "speed": -0.017237868298289796,
    "stop": -0.024877663581794315,
    "acf1": -0.15402562207999063
  },
  "gates": {
    "lateral": false,
    "pr": true,
    "speed": true,
    "stop": true,
    "valid": true,
    "acf1": true
  },
  "gate_passed": false,
  "scope": "Single-seed replay of same frozen LLM64 generated texts; no oracle counts or pointwise alignment; physical safeguards were fixed before replay"
}
```

# E-detail：真实生成token上的冻结细节头验证（运行前）

oracle-count首轮已观察到随机头改善横向分布，但速度/停车分布变差、ACF误差仍大。本轮检验这些小头在真正生成的token/点数下能否迁移；不重训tokenizer、LLM或细节头，不增加训练seed。两城各regression/Gaussian/AR(1)共6次CPU评估。源为同城`sft_{city}_road_seed42`已保存64条成功生成，使用原顺序和generated_text，三臂使用完全相同文本字节/SHA，不重新抽样LLM。

## 无reference的解码接口

`decode_detail(text,model,road_wkt,city,head,generator)`唯一输入为生成token、冻结模型、静态道路/城市和固定采样RNG。原`decode_trajectory`保持不变：每live road occurrence，duration桶中心秒除城市cadence后round，至少1点、最多200；从生成点数计算decoder各层length/parity，查RQ32/64/128/256码本，从生成road ID读取冻结道路embedding/静态geometry、duration embedding，进入原decoder。EMPTY不产生GPS，支持秒数已经包含在前一个live块。Chengdu10秒、Porto15秒锚点；块起点按duration桶中心累计；无原始GPS、time、count、encoder调用。

用forward hook读取同一次decoder的逐点hidden64和原percent_head增量；cumsum为fraction，重构时clip[0,1]。每个头在同hidden上产生局部切向/法向偏移（单位30m），方向基按**生成fraction**在米投影道路上确定；加到该fraction道路位置，再转lon/lat。独立高斯每点采样；AR(1)每live块重置，点间gap/cadence=1；固定独立CPU generator seed42042，按trip/块/点顺序产生一次采样，不是多seed训练。局部回归仅均值。细节头checkpoint的SHA、训练Git/配置、源feature/corpus SHA全部写入run。

CPU重放原Cartesian decoder作为共同参考；对每条验证point_counts/opath/relative_time/emitted_route与已保存GPU结果完全相同，GPS最大米误差≤0.01（1cm）。这是预设数值容差，失败保留运行并调查，不自动放宽。CPU浮点/六位GPS取整可能改变少量分桶，因此配对采用同次CPU重放baseline；原GPU指标也保留在源run。实际LLM token数及原耗时只引用一次，CPU解码评估总耗时另记，不冒充重新测得的LLM速度。

## 训练与评估

本轮0优化步、无loss、无初始化更新；所有模块eval/frozen，CPU float32、4线程。每头来自上一轮TRAIN1024、640步、seed42、最终checkpoint；没有VAL选epoch。头的训练特征使用oracle原始点数/parity，而这里用生成点数，存在明确训练/推理长度分布差异。训练具体初始化、损失、σ/ρ约束、参数量见detail_training_method，不把三个头的架构和目标差异隐藏。

只有完成text-only GPS解码后才按index取VAL64原始完整reference计分。真实/生成点数不强制相同，不插值、不按真实时间对齐、不报pointwise RMSE。报告原8指标（生成GPS只为该8指标round6），全精度速度/停车/长度JS、PR-W、越界/超速。横向偏移：各自GPS投影到各自opath指定道路最近点，取左法向有符号米；比较总体Wasserstein、均值/方差及道路等级分组方差。道路geometry需与cache逐项相等，road_type/highway_type只用于评估，n<30组标记稀疏，不删除。

ACF：真实/生成分别按**连续相同opath观测段**划分，lag1..5只在段内配对，拼接所有配对后Pearson，不去各段均值，按点索引而非固定秒，不能跨两总体一一对齐。该定义可能合并无观测间隙隔开的同road occurrence，区别于oracle-feature块划分，报告中明确命名within_road_run_acf。两侧各自报告pair数；无方差时null，不把null算好结果。

## 预设迁移gate

先固定再运行：Gaussian相对局部regression的横向W和PR-W各下降至少5%，**同时速度JS和停车JS各不增加超过5%**；AR(1)相对Gaussian的ACF1绝对误差下降至少5%，横向W/PR-W/速度JS/停车JS各不增加超过5%；都要求64/64有效。relative=(new−old)/max(abs(old),1e−9)。不适用oracle mean-GPS保护项，因为本轮无点对齐。该迁移门槛比oracle局部分布gate增加物理保护，依据已知oracle风险预先设定，不混同为原计划的HTP比较。原Cartesian参考仅描述性，不作为相同训练预算的因果对照。

| 方法组成 | 局部regression / Gaussian配对baseline | Gaussian / AR(1)迁移臂 | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | 同64条冻结LLM生成完整trip | 相同文本/顺序 | 否 |
| 视图构造与覆盖范围 | 无多视图，生成完整trip | 相同 | 否 |
| 输入特征与单位 | 生成road/RQ4/duration→hidden64 | 相同 | 否 |
| encoder/downsampling | 不调用encoder，同冻结上采样decoder | 相同 | 否 |
| token时间/空间支持 | 同road occurrence和duration生成点数 | 相同 | 否 |
| quantizer/codebook | 冻结RQ，仅lookup | 相同 | 否 |
| decoder与输出时间锚点 | 同fraction/生成锚点；局部μ或独立采样 | Gaussian随机σ / AR(1)相关噪声 | 细节头变化 |
| 初始化与冻结模块 | 加载上一轮各自最终head，全部冻结 | 相同加载策略，不同已训练head | 是 |
| reconstruction/VQ loss | 本轮无优化 | 相同 | 不适用 |
| 新增loss与权重 | 本轮无loss；原head为MSE/Gaussian NLL | 原head为Gaussian/AR NLL | 训练目标不同，已记录 |
| 训练数据与超参数 | 本轮0步，源head同1024/640步 | 相同，参数数按头不同 | 是 |
| 评估对齐与指标 | 无点对齐的分布/段内ACF/物理gate | 相同 | 否 |

已知完整route由条件提供并由语法强制，不能据道路指标证明路线选择能力。本轮不做flow matching；那是单独待做的容量对照，也不把它预称为数学上界。

## 首次加载失败后的修正

首批6次在head checkpoint载入前失败：保存的resolved config含`torch.__version__`的TorchVersion字符串子类，weights_only加载器拒绝。未生成任何GPS、未修改任何权重；保留原目录/日志并补全失败元数据。修正仅在严格加载上下文中允许已知TorchVersion元数据类型，不启用任意pickle加载；新增使用真实torch版本类型的save/reload回归测试。新配置后缀`_v2`仅改变experiment_id和output，训练源/生成文本/采样RNG/门槛均不变；旧6次失败继续入板。

## v2数值检查失败后的设备对齐

v2六组在1cm预设重放校验处停止，均保留。首条定位：Chengdu CPU相对原GPU最大3.289cm，Porto1.134cm；同checkpoint CUDA重放两城首条均逐坐标完全一致，point_counts相同。**不放宽1cm门槛**。v3显式device=cuda恢复原decoder设备；小头仍在CPU float32计算（hidden复制CPU）并用CPU generator42042，保持与训练实现一致。6组顺序共用空闲GPU7，不与LLM计时生成同卡并行。输出后缀_v3；除decoder设备/版本标记外，checkpoint/源文本/采样RNG/质量gate不变。每条都验证同一1cm容差并报告source_baseline_max_drift_m；这次参考是GPU重放而非上文原计划的CPU参考。GPU小时时长按本次整run保守记账，不假称重新生成LLM文本。
