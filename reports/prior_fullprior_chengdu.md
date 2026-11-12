# prior_fullprior_chengdu

确定性统计数据审计；无神经训练。

# E3'：TRAIN典型速度与绝对/残差输入配对（预注册）

当前选择基线为同城road_motion_aux，绝对局部运动输入、lambda_aux=1。原H3主张相对典型值的韵律更均匀且更有用。本轮先做小样本单seed配对，不宣称完成正式H3确认或生成比较。

## 典型速度拟合：只用1024 TRAIN

沿用冻结cache，TRAIN/validation车辆隔离。road metadata静态道路等级Chengdu取road_type、Porto取highway_type，按原CSV行号对齐cache road_wkt，逐项验证几何列表一致。原timestamp为epoch秒；分别用IANA Asia/Shanghai、Europe/Lisbon转本地时钟，自动处理DST。bin=48·1[星期六/日]+2·hour+floor(minute/30)，展平2×48。观测区间以终点时刻和终点opath路段归组；首点排除。

拟合只接收TRAIN records，不接收validation。验证集只在fit完成后查询coverage/标签，不更新统计。统计拟合排除非有限、Δt<=0、非法road、v<0或v>60m/s；不改tokenizer输入或监督目标中的速度，不剪真实轨迹。记录总样本、排除数和训练row/traj IDs。每组原始均速μ=ΣvΔt/ΣΔt，样本量n为有效观测区间数，不是秒数；shrink(x,n,parent)=n/(n+20)·x+20/(n+20)·parent。

依次拟合全局μ0；每道路等级全时段μc向μ0收缩；每等级×daytype×半小时μcb向μc收缩；每road×daytype×半小时μrb向μcb收缩。最终typical=clip(μrb,1,60)m/s；零样本自动退到parent。道路全未见也按其静态等级回退，未知road ID回退clip后的全局均速。保存road/bin与class/bin计数、road总计数及验证unseen/bin<20比例和平均road分量权重，不能把强回退表解释为精确road交通模式。

另存free-flow proxy：moving v>0.5且<=60的原始观测85%分位数，等级向全局P85、road向等级P85按相同n/(n+20)收缩，clip[1,60]。它不是经外部标定的真实自由流。保存typical/free-flow的96维相对速度曲线和road通行量mid-rank分位数(左rank+右rank+1)/(2·road总数)。这些附加统计本轮不输入tokenizer；不能把未使用的free-flow称为本次归一化。

缓存artifact保存cache SHA256和fit revision；训练/诊断/probe加载时校验当前cache hash，记录prior文件SHA。两个城市各形成一个独立数据审计记录。当前Chengdu子集只约两天、Porto约一年，不能声称学到同质量的长期规律。

## 绝对/残差两组的精确区别

两组都使用同一prior表、相同条件网络、seed42和完整TRAIN-kmeans初始化流程，唯一实验输入变量为第4列速度特征：absolute=log1p(v/(1m/s))/log31；relative=log1p(v/typical(road_i,local_time_i))/log31。其它fraction、dx/30、dy/30、log1p(Δt)/log31、valid列逐点相同；首点v=0依旧输入0。没有重采样、多视图、teacher或weak-label头。

每个road occurrence仍产生一个完整4层RQ tuple（32/64/128/256,dim64）和16桶duration；EMPTY保持。原三次stride2 CNN、池化、两层64维因果context、无绝对块位置不变。速度归一化改变量化前latent，因此TRAIN-kmeans的数值中心会相应改变；同初始化过程不等于相同中心值。

两组decoder均新增已知典型速度条件：按块后向Δt权重平均point typical，除15m/s得c_B；首点singleton无过去权重时用其自身typical/15。GPS latent入口z=post(q)+duration_emb+Linear(1,256)(c_B)。辅助head改为Linear(65,64)→SiLU→Linear(64,2)，输入concat(q,c_B)，仍预测绝对[vbar_B/15,stop_B]，不把辅助目标改成relative。典型值条件不作为单独encoder输入，只有relative组速度分母使用它。源模型新增条件相对旧road_motion_aux是架构变化；必须用本轮absolute-prior为relative-prior对照，不能直接把relative与旧无prior模型的差异归为速度归一化。

所有模块从头训练，无冻结。共享模块初始化保持；两组相同参数shape及相同随机初始化。新增/变长辅助头CPUseed10042，prior_emb CPUseed20042，均在fork_rng中创建，不扰动共享参数或后续shuffle RNG。prior_emb用默认Linear初始化，没有预训练或冻结。数据、road Node2Vec初始化、TRAIN-only前4096块残差kmeans、全部训练超参都与旧aux相同。

## 目标、预算与GPS重构

L=有效点fraction差分MSE+有效点dxdy/30 MSE+原累计RQ loss+1.0·有效块两个物理目标MSE；RQ commitment=0.25，所有原权重不变，block motion目标按真实后向区间时间加权，loss对块等权。不新增一致性、对比、语义损失或正负样本。

每城absolute-prior和relative-prior各一次seed42，1024train/256val、5epochs、batch8、AdamW lr1e-4 wd0.01、clip1、cosine至1e-5、float32、CPU4，deterministic_algorithms=False。依旧按validation GPS RMSE选择best epoch，不能为H3 probe事后换epoch；正式test不用于拟合/选择/指标。

GPS重构仍是给定真实road/duration/原点数parity的oracle重构：首fraction+差分累计，fraction只在地图插值时clip[0,1]，再加米制dxdy偏移并反投影到lon/lat。prior条件额外使用真实观测时刻/Δt聚合，不能称token-only生成；两组完全相同条件，因此只支持配对的输入归一化比较。原duration为前向观测支持，aux/prior为后向区间支持，二者不同；跨无GPS路段区间按观测终点归组，不是真实road旅行时间。

## Probe、主指标和预定义H3 pilot门槛

延续原均值线性probe及R/P/R+P/R+T等全部旧指标，不删除绝对速度、停车与出行类型的退化。增加S为每trip按后向Δt加权的典型速度均值/15、标准差/15、mean(log1p typical)/log31（3维）。R_TS=128维原始Node2Vec cpath均值+T五维+S三维=136维；R_TS_P=200维；R_TS_Z为连续表示对照。S不含真实v、停车或拥堵标签。两组使用同一S和同一R_TS控制，量化P仍对非空road块等权均值。

H3两项主要任务为relative_mean_speed=Σ(v_i/typical_i)Δt_i/ΣΔt_i，以及congestion_fraction=ΣΔt_i·1[v_i<0.5·typical_i]/ΣΔt_i，i>0，均为无单位连续回归。后者是相对TRAIN统计的观测低速比例，不是真实交通拥堵标注；不额外调验证阈值或二值分类阈值。两者没有直接用作辅助head训练目标，辅助head仍为绝对速度/停车。其它weak标签不监督tokenizer。

probe只在1024train拟合StandardScaler+Ridge(alpha10,SVD)或balanced LogisticRegression(C1,lbfgs,max_iter2000,tol1e-4,seed42)，256val评估；无超参搜索、无tokenizer再训练、无GPS decode。报告MAE/RMSE/R²与分类F1。单个probe也报告R_TS_P相对R_TS的增量（>=5%二任务为probe诊断门槛），但这不是最终配对H3门槛。

**最终配对H3 pilot门槛（每城relative对absolute-prior）：**所有层PPL>=2且max_share<0.95；GPS RMSE不恶化>5%；四层PPL几何均值至少提高5%，四层最大码占比的均值不增加；R_TS_P的relative_mean_speed与congestion_fraction MAE都至少降低5%。码使用率/tuple数及绝对运动/分类变化同时报告。任一项不满足即未通过本次pilot；不从单seed短训推翻整个H3，不改门槛追求通过。

## 强制12项差异表（absolute-prior→relative-prior）

|组成|absolute-prior|relative-prior|变化|
|---|---|---|---|
|样本物理单元|整trip/road occurrence|相同|否|
|视图覆盖|native，不重采样|相同|否|
|输入特征单位|速度以1m/s为分母的log1p|速度除TRAIN typical后的log1p|仅速度列归一化|
|encoder/downsampling|6维首投影，三次stride2，因果context|相同|否|
|token支持|每road四层tuple+duration|相同|否|
|quantizer/codebook|RQ4及TRAIN residual-kmeans|同过程但输入latent变，中心随之变|初始化数值连带变化|
|decoder/输出时间|相同典型值条件，真实点数parity|完全相同|否|
|初始化/冻结|全部从头，参数形状/RNG一致|相同|否|
|重构/VQ loss|原fraction/dxy/RQ|相同|否|
|辅助loss权重|绝对速度/停车，lambda1，head带prior|相同，不改监督定义|否|
|训练数据/超参|1024/256、seed42、5ep等|相同|否|
|评估对齐/指标|原GPS点一一对齐，R_TS控制probe|相同prior/标签/样本/线性probe|否|

原CRS、完整map matching前缀依赖、共享道路、同validation多轮探索等限制继续保留。每个数据拟合、训练、冻结诊断和probe都独立记Git/命令/config/seed/hash/路径/结果并进入Notion；checkpoint和GPS留在4090s。


# 典型速度统计扩展到全部允许TRAIN（独立数据实验）

1024条的首轮prior审计显示验证road×时段未见率Chengdu93.91%、Porto73.41%，平均road分量仅0.99%/3.53%。这不足以将实验解释为精确的road/time残差。保留首轮已完成训练/结果，另行拟合full-TRAIN prior，不覆盖任何已有priors.pkl或run。

重新用原始user_id元数据、官方train_index和split_seed20261113，按与prepare.py完全相同的np.unique→rng.permutation→ceil(5%)用户holdout构造允许行集。所有holdout用户的全部轨迹排除，不仅排除当前256条validation；官方test所有行排除，且检查官方train/test traj_id无交叉。验证当前1024 pilot TRAIN均在允许集、256 validation均不在允许集。逐batch扫描可能接触混合test行字节，但只取允许TRAIN进入记录、统计和输出。

按原native数据规则过滤：20–200点、GPS2维有限、t/opath逐点对齐、时间严格递增、合法road ID、opath→cpath可单调匹配。速度仍为相邻GPS经固定城市米制投影后的距离/真实秒数。统计记录只保留index/traj_id/opath/time/speed；不重做map matching，不把完整GPS保存到新artifact。原traj.parquet/train_index/test_index/road_info SHA必须与pilot cache源hash相同。

统计公式、道路原类别处理、本地时区/DST、96 timebins、shrink20、[0,60]拟合速度过滤、[1,60]输出范围、P85自由流proxy、relative curve/volume percentile全部沿用docs/residual_prior_ablation.md，不调超参。唯一区别是拟合population从固定1024扩为所有允许官方TRAIN。保存完整fit row/traj IDs为远端npy并记录hash；prior.pkl存cache SHA、fit revision和scope。新manifest只含聚合数值/hash，不在Notion展开几十万ID。

这是确定性CPU统计；无encoder、quantizer、decoder、loss、epoch、checkpoint或多seed。后续神经模型仍可保持原1024/256、seed42、5epochs；若使用新表，必须另建absolute-fullprior/relative-fullprior配置与run，不能把旧run改标成新表。新配对H3门槛与原表版本相同，不能因结果更好而换标准。

|组成|1024 prior|full-TRAIN prior|变化|
|---|---|---|---|
|样本物理单元|固定1024 TRAIN的后向区间|全部允许TRAIN的后向区间|拟合population扩大|
|视图覆盖|native|相同，无重采样|否|
|输入特征单位|v m/s、Δt s、road类别、local timebin|相同|否|
|encoder/downsampling|无|无|不适用|
|token支持|不生成token|不生成token|不适用|
|quantizer/codebook|无|无|不适用|
|decoder/时间锚点|无decode|无decode|不适用|
|初始化/冻结|确定性统计|相同|不适用|
|重构/VQ loss|无|无|不适用|
|新增loss权重|无|无；shrink20保持|否|
|数据/超参|1024fit，原验证holdout|全官方TRAIN排除整个holdout用户集；同公式超参|数据量变化|
|评估对齐/指标|pilot train/validation查表覆盖|同一pilot集合另报完整拟合覆盖、排除数、IDs hash|增加审计|

解释依旧限于离线TRAIN统计；不把统计扩大当作增加神经模型训练数据或多seed。所有原CRS/完整map matching/稀疏跨road观测区间等限制保留。


```json
{
  "status": "completed",
  "experiment_id": "prior_full_chengdu_20261113",
  "git_revision": "6185c76abdc8321baf915181d4287c131aec0120",
  "city": "chengdu",
  "command": "uv run python -m hierarchical_tokenizer.priors_full --cache artifacts/data/chengdu/cache.pkl --data-root /workspace/guozuyu/htp_data/traj_data/chengdu --output artifacts/priors_full/chengdu",
  "cache_sha256": "a096ee9ddc84842c6ad358ca9195367db92736dca845cde849af6aec88242d0c",
  "source_hashes": {
    "traj.parquet": "73937a301e74f74465dd69bba51f8837d64f35586dbd3459e97cc4bf4df9cd92",
    "train_index.npy": "fa665ad3172973ffe9c31c4cd65cc577fd9e0d5a4373e0afc49f479018fc38e4",
    "test_index.npy": "bd626a93a0561b037b18561a68c68cf9de3fb45d83ce23ca5478850c5191c049",
    "rn/edge_info.csv": "8563096dc9d7a98599c48e95693f59f8e6b4553f7a5e213ffaef0d8dd551f39d"
  },
  "prior_sha256": "750205501a9ada7b70543dc05c10f73b6a24db3c4f0d77d12e2a770be15707aa",
  "fit_rows_sha256": "1135e692208d289b4aca66cc4fdb93b55248cc64485a8755f88550907cb8b675",
  "fit_traj_ids_sha256": "1135e692208d289b4aca66cc4fdb93b55248cc64485a8755f88550907cb8b675",
  "timezone": "Asia/Shanghai",
  "road_type_column": "road_type",
  "types": [
    "['motorway', 'motorway_link']",
    "['motorway', 'trunk']",
    "['primary', 'primary_link']",
    "['primary', 'secondary']",
    "['primary', 'secondary_link']",
    "['primary', 'tertiary']",
    "['primary', 'trunk']",
    "['primary_link', 'motorway']",
    "['primary_link', 'motorway_link']",
    "['primary_link', 'trunk_link']",
    "['residential', 'living_street']",
    "['residential', 'unclassified', 'living_street']",
    "['residential', 'unclassified']",
    "['secondary', 'motorway']",
    "['secondary', 'motorway_link']",
    "['secondary', 'primary']",
    "['secondary', 'residential']",
    "['secondary', 'secondary_link']",
    "['secondary', 'tertiary']",
    "['secondary', 'trunk_link']",
    "['secondary_link', 'motorway_link']",
    "['secondary_link', 'secondary', 'motorway_link']",
    "['secondary_link', 'secondary']",
    "['tertiary', 'living_street']",
    "['tertiary', 'residential']",
    "['tertiary', 'secondary']",
    "['tertiary', 'trunk_link']",
    "['tertiary', 'unclassified']",
    "['trunk', 'trunk_link']",
    "['trunk_link', 'motorway_link']",
    "['unclassified', 'living_street']",
    "living_street",
    "motorway",
    "motorway_link",
    "primary",
    "primary_link",
    "residential",
    "secondary",
    "secondary_link",
    "tertiary",
    "tertiary_link",
    "trunk",
    "trunk_link",
    "unclassified"
  ],
  "strength": 20.0,
  "floor_mps": 1.0,
  "ceiling_mps": 60.0,
  "split_seed": 20261113,
  "held_out_user_count": 672,
  "official_train_rows": 542592,
  "eligible_rows": 516534,
  "retained_rows": 516534,
  "pilot_train_rows_included": 1024,
  "pilot_validation_rows_used": 0,
  "held_out_users_used": 0,
  "official_test_records_used": false,
  "parquet_batch_scan_contains_official_test_rows": true,
  "rejected_rows": {},
  "total_intervals": 29232180,
  "rejected_intervals": 7242,
  "global_mean_mps": 7.496445812995668,
  "global_free_flow_p85_mps": 14.149231891673669,
  "training_interval_coverage": {
    "accepted_intervals": 29224938,
    "road_bin_below20_fraction": 0.1416354074044571,
    "road_component_weight_mean": 0.7430696051921812
  },
  "pilot_train_coverage": {
    "intervals": 57291,
    "road_bin_unseen_fraction": 0.0,
    "road_bin_below20_fraction": 0.12522036620062488,
    "class_bin_unseen_fraction": 0.0,
    "road_unseen_fraction": 0.0,
    "road_bin_count_quantiles": [
      1.0,
      94.0,
      340.0,
      792.0,
      1836.0
    ],
    "typical_mps_quantiles": [
      1.1082102060317993,
      2.2632012367248535,
      6.7166748046875,
      18.168219375610327,
      23.499065399169922
    ],
    "road_component_weight_mean": 0.7540404853897565,
    "time_bins_seen": 72
  },
  "validation_coverage": {
    "intervals": 13869,
    "road_bin_unseen_fraction": 0.016872160934458143,
    "road_bin_below20_fraction": 0.16958684836686136,
    "class_bin_unseen_fraction": 0.0,
    "road_unseen_fraction": 0.00043261951113995244,
    "road_bin_count_quantiles": [
      0.0,
      82.0,
      320.0,
      617.3199999999997,
      894.0
    ],
    "typical_mps_quantiles": [
      1.5992496013641357,
      2.2642321586608887,
      6.468554496765137,
      17.45745849609375,
      21.302562713623047
    ],
    "road_component_weight_mean": 0.7208201543312759,
    "time_bins_seen": 70
  },
  "elapsed_seconds": 279.5363470297307
}
```
