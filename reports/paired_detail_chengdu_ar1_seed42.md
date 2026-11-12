# E-detail配对筛选

```json
{
  "experiment_id": "detail_chengdu_ar1_seed42",
  "baseline": "detail_chengdu_gaussian_seed42",
  "run_revisions": {
    "ar1": "5cf8f2b110901476fa6352c19cd2ae2c1e7d2f7a",
    "gaussian": "5cf8f2b110901476fa6352c19cd2ae2c1e7d2f7a"
  },
  "lateral_wasserstein_relative_change": 0.0431030533163702,
  "pr_wasserstein_relative_change": -0.289824588468444,
  "mean_gps_rmse_relative_change": -0.00012247979853749006,
  "acf1_absolute_error_control": 0.7450677803473698,
  "acf1_absolute_error_baseline": 0.8604057736025726,
  "acf1_error_relative_change": -0.13405069653621166,
  "gates": {
    "lateral": true,
    "pr": true,
    "mean_gps": true,
    "acf1": true
  },
  "gate_passed": true,
  "analysis_git_revision": "5cf8f2b110901476fa6352c19cd2ae2c1e7d2f7a",
  "scope": "Single-seed frozen-feature oracle-count detail diagnostic; no LLM generation claim"
}
```

# E-detail：冻结特征上的局部回归 / 异方差高斯 / AR1（训练前冻结）

本轮隔离细节头，不重训tokenizer或LLM。两城各3个head，seed42，使用已完成detail_features缓存；三组共同输入/码本/点数/原percent head完全固定。CPU运行，与GPU上的LLM实验独立。原Cartesian head在同CPU缓存上重建的结果为描述性参照；主要受控比较为新local regression→gaussian→ar1。不是HTP复现，也不是H2自由生成，流匹配上限头与token-only后续解码尚未做。

## 预注册筛选（启动前，不据结果修改）

1. gaussian vs新local regression：采样后GPS的signed lateral Wasserstein和PR Wasserstein都至少降低5%，确定性mean GPS RMSE增幅≤5%。三个子项全满足才入下一步候选。
2. ar1 vs独立gaussian：块内lag1 lateral相关系数的绝对误差至少降低5%，lateral/PR Wasserstein和mean GPS RMSE各增幅≤5%。任一退化/不可评估则未通过；rho≠0本身不是通过证据。
3. 相对变动=(new−old)/max(abs(old),1e−9)。真实或生成侧lag1方差退化或没有pairs时记null，该ACF gate不可通过。其它lag2–5、道路等级方差、8指标、sigma触界与sample GPS RMSE为必须报告的诊断，不事后替换主指标。

这是探索性小样本screening，非正式论文显著性门槛。单seed与一个固定采样流，不追加seed或挑噪声；失败仍记录全部指标。

## 样本与输入

TRAIN1024/VAL256固定原用户分组探索集，官方TEST未进入。每个样本是一条完整native trip；batch8条，变长live road块按原顺序打包，不padding，MSE/NLL在当前batch所有点×2局部分量等权平均，非trip等权。原road/EMPTY/duration与corpus严格匹配；复用原完整GPS的RQ4，读取冻结decoder hidden64，使用真实点数/parity与native时间锚点。详见detail_feature_method的精确提取/局部基/字段定义。无新多视图、无新的数据统计拟合；每块AR1重置，不跨road occurrence/trip串接。

头输入仅hidden[n,64]；监督为真实Cartesian offset旋转到真fraction处切向/左法向后的两维offset/30m。解码时使用原percent head预测fraction处的局部基把mu/sample转回Cartesian米并叠加到预测road位置，fraction只在GPS重建时clip[0,1]。不使用真fraction定位预测GPS。固定fraction/road/point count是真实限制，不能把道路指标或点数相同当新方法成绩。

## 初始化、结构与损失

三组共同trunk Linear64→256/ReLU，复制原dxy_head首层；mean Linear256→2零初始化。仅新trunk/head可训，原encoder/RQ/decoder/percent全部冻结且不在训练图内。regression有17154参数；gaussian多scale Linear256→2（共17668）；ar1再多两个全局rho参数（共17670）。共同参数初始值相同、CPUseed42且不扰乱shuffle RNG。

regression L=mean((mu−y)^2)。gaussian与ar1的sigma=clamp(softplus(raw)+.01,max100/30)，初始5/30（物理sigma0.3–100m）。gaussian rho固定0；ar1每个局部分量rho=.99sigmoid(raw)，初始.1，限制非负。alpha_t=rho^(Δt/city_cadence)，块首alpha=0，Ch cadence10s/Po15s；z_t=(y_t−mu_t)/sigma_t。

L_NLL=mean[0.5(z_t−alpha_t z_(t−1))²/(1−alpha_t²)+log sigma_t+0.5log(1−alpha_t²)+0.5log(2pi)]，含变换Jacobian，块首z_prev=0。总loss只有对应MSE或NLL，权重1；无VQ/重构/蒸馏/辅助目标。每维米制NLL=normalized NLL+log30，只比较概率模型之间的NLL，不与MSE横比。

训练5epoch，每epoch1024/8=128步，总640步；AdamW lr1e−3、wd.01、clip1、恒定LR，无scheduler/earlystop/VAL选epoch，固定最终head。CPU float32、4线程，deterministic_algorithms=False；torch shuffle Generator seed42，每epochrandperm。保存head.pt及SHA、history、原feature/road metadata SHA。独立采样Generator seed42042，每个模型相同VAL顺序，共用同一innovation序列；这是一个固定采样流，不是多训练seed。rho对innovation作递推后输出mu+sigma z。

## 指标与对齐

每个模型同时报告mean与sample GPS点对点二维RMSE，单位米，使用同原native时间锚点；新mean的局部offset RMSE与原Cartesian头RMSE分开。主要分布指标用一次sample（regression sample=mean）。signed lateral通过城市米制几何对每个GPS重新投影到其原assigned road，取最近位置处左法向带符号偏移，按全VAL点等权W1(m)；报告均值/方差。PR-W沿用generation_metrics原定义：经纬度road上的最近投影，再Haversine距离，W1转米；同时报告原HTP8定义及固定bins速度/停车/点数JS。HTP8仅对预测GPS round6，附加物理/局部统计用全精度。不同PR投影定义明确保留，不混称完全相同几何量。

ACF lag1..5只连接同一live road块内相隔k个native观测的lateral偏移；将所有这样的前后值汇总后计算Pearson相关（不先按块去均值），报告pair数及生成/真实相关绝对差。它是观测索引lag，不插值到统一秒网格；时间间隔差异由原time/gap保留，不能泛化为固定秒ACF。生成状态的rho不等于原始lateral观测相关。

道路等级读取同city rn/edge_info.csv（Ch road_type，Po highway_type），逐行geometry必须与feature cache完全相同；缺失为unknown。每等级报告point数、均值、总体方差ddof0及lateral W；不足30点标sparse但不删除。等级仅用于评估分组，不输入head、不用于选择模型。文件SHA记录。

原Cartesian参照和三个新头都共享原opath与point counts，R_Den/R_Pat/点数一致受设定保证。新头相对原Cartesian参照还改变坐标目标、初始化并增加head训练预算，不能把它称严格单因素改善；主要三新头配对控制这些共同改变。采样GPS/targets/features/checkpoint仅留4090，Notion同步聚合指标/方法/原始正负结果。

| 方法组成 | 新local regression | gaussian / ar1 | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | 1024 native整trip，batch8 | 相同 | 否 |
| 视图构造与覆盖范围 | 原完整码与oracle点数/时间 | 相同，无新多视图 | 否 |
| 输入特征与单位 | 冻结hidden64，local目标offset/30m | 相同 | 否 |
| encoder/downsampling | 冻结原CNN/causal context/RQ/decoder；仅新head | 相同主干；增加scale/rho头 | 是，明确参数差 |
| token时间/空间支持 | 原road/RQ4/duration/EMPTY | 相同，token没有变化 | 否 |
| quantizer/codebook | 固定原码与checkpoint | 相同，不重选/不更新 | 否 |
| decoder与输出锚点 | 原fraction+新local mean，oracle native锚点 | 同fraction+local mean/高斯或AR1采样 | 细节分布变 |
| 初始化与冻结模块 | 原trunk复制、mean0、全其它冻结 | 相同共同参数，scale5m/rho.1新增 | 是，新增模块 |
| reconstruction/VQ loss | local MSE1，无VQ | local Gaussian条件NLL1，无VQ | 是，目标函数变 |
| 新增loss与权重 | 无额外辅助loss | scale/Jacobian/AR条件项属于NLL | 是，概率模型 |
| 训练数据与超参数 | 1024/256、5ep640步、seed42 | 完全相同，采样seed42042 | 否 |
| 评估对齐与指标 | native oracle重构、分布/ACF/分等级方差 | 相同，预设配对gate | 否 |
