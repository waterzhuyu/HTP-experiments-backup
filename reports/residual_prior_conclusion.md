# E3′ 残差韵律配对结果

全部为固定1024 TRAIN/256探索validation、seed42、5ep；不是HTP复现、多seed确认或LLM生成。统计population与神经训练数据量分别记录。不同prior版本产生不同proxy标签，禁止跨版本直接比较proxy MAE。

|统计表|城市|GPS绝对→相对 m|GPS变化|PPL几何均值变化|平均maxshare变化|相对速度MAE下降|低速比例MAE下降|H3配对|
|---|---|---:|---:|---:|---:|---:|---:|---|
|prior|chengdu|89.657→85.871|-4.22%|-26.47%|+0.0429|+7.20%|-1.83%|False|
|prior|porto|39.159→44.154|+12.76%|+31.75%|-0.0689|+4.86%|+11.01%|False|
|fullprior|chengdu|90.063→90.799|+0.82%|+3.61%|-0.0102|-0.05%|+4.92%|False|
|fullprior|porto|48.505→43.019|-11.31%|+36.22%|-0.0427|+1.95%|+3.66%|False|

## chengdu_prior

绝对控制健康=False；相对模型健康=False。门槛逐项：{"relative_codebooks_healthy": false, "gps_within_5pct": true, "ppl_geomean_up_5pct": false, "mean_maxshare_nonincreasing": false, "relative_speed_mae_down_5pct": true, "congestion_mae_down_5pct": false}。

R_TS_P旧任务变化：绝对速度MAE下降-15.62%、停车MAE下降-13.59%、类型macro-F1差-0.17pp。

|模型|相对速度MAE|低速比例MAE|R_TS增量子门槛|逐层PPL|逐层maxshare|
|---|---:|---:|---|---|---|
|absolute|0.102437|0.064330|True|1.026 / 10.245 / 20.259 / 33.332|0.9962 / 0.2548 / 0.1616 / 0.1168|
|relative|0.095058|0.065507|True|1.021 / 5.817 / 12.263 / 28.484|0.9974 / 0.4018 / 0.2029 / 0.0988|

单模型增量通过不代表配对H3通过；不依据诊断/分类结果重新选择epoch。

## porto_prior

绝对控制健康=False；相对模型健康=True。门槛逐项：{"relative_codebooks_healthy": true, "gps_within_5pct": false, "ppl_geomean_up_5pct": true, "mean_maxshare_nonincreasing": true, "relative_speed_mae_down_5pct": false, "congestion_mae_down_5pct": true}。

R_TS_P旧任务变化：绝对速度MAE下降-21.07%、停车MAE下降-7.25%、类型macro-F1差+0.34pp。

|模型|相对速度MAE|低速比例MAE|R_TS增量子门槛|逐层PPL|逐层maxshare|
|---|---:|---:|---|---|---|
|absolute|0.087925|0.054988|True|1.786 / 16.029 / 31.849 / 51.106|0.8401 / 0.1565 / 0.1647 / 0.0924|
|relative|0.083652|0.048932|True|2.785 / 17.905 / 40.291 / 69.887|0.7125 / 0.1220 / 0.0704 / 0.0731|

单模型增量通过不代表配对H3通过；不依据诊断/分类结果重新选择epoch。

## chengdu_fullprior

绝对控制健康=False；相对模型健康=False。门槛逐项：{"relative_codebooks_healthy": false, "gps_within_5pct": true, "ppl_geomean_up_5pct": false, "mean_maxshare_nonincreasing": true, "relative_speed_mae_down_5pct": false, "congestion_mae_down_5pct": false}。

R_TS_P旧任务变化：绝对速度MAE下降-18.27%、停车MAE下降-0.84%、类型macro-F1差+2.50pp。

|模型|相对速度MAE|低速比例MAE|R_TS增量子门槛|逐层PPL|逐层maxshare|
|---|---:|---:|---|---|---|
|absolute|0.082425|0.057149|True|1.028 / 11.605 / 19.596 / 33.335|0.9957 / 0.2290 / 0.1958 / 0.1235|
|relative|0.082465|0.054339|True|1.121 / 9.445 / 20.672 / 41.016|0.9810 / 0.2813 / 0.1679 / 0.0731|

单模型增量通过不代表配对H3通过；不依据诊断/分类结果重新选择epoch。

## porto_fullprior

绝对控制健康=False；相对模型健康=True。门槛逐项：{"relative_codebooks_healthy": true, "gps_within_5pct": true, "ppl_geomean_up_5pct": true, "mean_maxshare_nonincreasing": true, "relative_speed_mae_down_5pct": false, "congestion_mae_down_5pct": false}。

R_TS_P旧任务变化：绝对速度MAE下降-25.49%、停车MAE下降-4.16%、类型macro-F1差-3.87pp。

|模型|相对速度MAE|低速比例MAE|R_TS增量子门槛|逐层PPL|逐层maxshare|
|---|---:|---:|---|---|---|
|absolute|0.082662|0.050773|True|1.859 / 15.201 / 30.008 / 54.052|0.8252 / 0.1637 / 0.2098 / 0.0699|
|relative|0.081048|0.048913|True|2.519 / 17.829 / 41.398 / 84.882|0.7700 / 0.1595 / 0.1087 / 0.0598|

单模型增量通过不代表配对H3通过；不依据诊断/分类结果重新选择epoch。

## 决策边界

未通过的相对残差配置不进入后续LLM SFT主候选。继续以已通过proxy筛选的绝对local_motion+aux模型为模块消融参考；本轮不追加seed或调阈值。E-quant及其它模块、H2生成、H4联合SFT仍待执行。

典型值条件使用真实时刻/后向Δt；decoder主指标还使用原点数，不能当作token-only生成。完整map matching前缀依赖与CRS外部核对仍未解决；道路可重叠；同一validation反复探索，不声称独立确认。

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


# E3′ full-TRAIN prior 配对神经实验（预注册）

本节覆盖 residual_prior_ablation.md 中“统计只用1024 TRAIN”的范围描述。当前统计由6185c76abdc8321baf915181d4287c131aec0120拟合；成都516534条、Porto513770条，排除整个5% holdout用户集与官方test。具体公式和过滤完全相同，来源见full_prior_scope.md。神经训练仍只用原1024 TRAIN，256 validation，seed42，5ep；不是全量神经训练。

每城absolute-fullprior与relative-fullprior均重新从头训练，同一full prior文件与条件架构；唯一组间变量仍为速度列absolute log1p(v)/log31或relative log1p(v/typical)/log31。模型、loss、初始化流程、辅助头、超参、oracle点数/真实时刻典型值条件、best选择方式、probe方法均沿用residual_prior_ablation.md。相对旧1024-prior版本，仅统计population与查表值改变；后者连带改变relative输入、两组decoder/aux条件、kmeans中心、proxy标签与S特征，不是新损失实验。

Chengdu prior SHA256 750205501a9ada7b70543dc05c10f73b6a24db3c4f0d77d12e2a770be15707aa；Porto 99c97daa213a9e313b65fc4bc735ed987bbcbcda596fe11f159a10b10ef0a301。缓存仍为原车辆隔离split；道路可重叠，不是时间外推，完整map matching仍依赖整trip。

配对H3 pilot门槛保持：relative各层PPL>=2/max_share<.95；GPS RMSE<=1.05×absolute；四层PPL几何均值>=1.05×absolute且四层最大码占比均值不增加；R_TS_P相对速度和低速比例MAE均<=.95×absolute。旧绝对速度/停车/类型指标完整报告。每模型R_TS_P对R_TS的5%双增量只是子门槛。与旧1024-prior相比proxy标签数值改变，不能跨prior版本直接比较MAE优劣或算相对改善；只在同一prior的absolute/relative内配对。

|组成|1024-prior源模型|fullprior源模型|变化|
|---|---|---|---|
|样本物理单元|1024整trip/road occurrence|相同1024|神经样本不变|
|视图覆盖|native|相同|无重采样|
|输入特征单位|local6，absolute或relative速度|同定义，relative分母用fullprior|仅查表值连带变化|
|encoder/downsampling|三次stride2，64维因果context|相同|否|
|token支持|road四层tuple+16桶duration|相同|否|
|quantizer/codebook|RQ32/64/128/256，dim64；TRAIN4096块kmeans|相同流程，relative中心随输入变|数值可能变化|
|decoder/时间锚点|post(q)+duration+prior条件，真实点数parity|相同，prior条件值改变|仍是oracle重构|
|初始化/冻结|从头训练；seed42/10042/20042|同随机初始化|无冻结/新预训练|
|重构/VQ loss|fraction/dxy MSE+原RQ commit.25|相同|否|
|辅助loss|绝对速度/停车MSE，lambda1|相同|否|
|数据/超参|统计1024；模型1024/256、5ep、batch8、AdamW1e-4|仅统计扩大；全部神经超参相同|统计population变化|
|评估对齐/指标|同256原GPS点；R_TS控制probe|同方法；S和相对标签随fullprior更新|只做本prior内配对|

诊断仍无新增训练：四arm共用冻结checkpoint。constant输入将fraction=.5、dx/dy/speed=0，保留dt/valid/road/duration/典型值条件；shuffle只打乱同batch完整tuple；duration-only只换点数，典型值聚合仍使用真实时刻/Δt，因此不能称完全脱离原观测时间的生成。记录精确checkpoint/cache/prior哈希、GPU及两份Git。

