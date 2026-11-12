# E-quant 快速验证

同城固定split/seed42/5ep，复用已完成RQ+aux；只验证tokenizer和冻结probe，不是正式LLM生成。正误差变化表示恶化。

|城市|量化器|GPS m|token/trip|token下降|GPS变化|速度MAE变化|停车MAE变化|类型F1差pp|PPL|候选gate|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
|chengdu|vq512|93.024|95.64|37.70%|+5.57%|+13.14%|-3.96%|+0.96|7.056|False|
|chengdu|fsq512|88.252|95.64|37.70%|+0.15%|+10.46%|+14.22%|+1.50|163.579|False|
|porto|vq512|53.465|153.17|32.60%|+16.36%|+27.84%|+30.10%|+1.34|2.226|False|
|porto|fsq512|42.371|153.17|32.60%|-7.79%|+23.23%|+20.43%|+0.00|179.668|False|

## chengdu_vq512

逐项gate：{"codebook_health": true, "gps_within_5pct": false, "logical_tokens_down_20pct": true, "speed_mae_within_5pct": false, "stop_mae_within_5pct": true, "type_f1_within_3pp": true}

RQ基线GPS=88.116611m；新量化器GPS=93.024051m。RQ mean_tokens/trip=153.511719。新模型参数=13967047，量化器参数=32768。名义pattern容量9.0bit；pattern词表512。

|模型|R_T_P速度MAE m/s|停车MAE|类型macro-F1|R_T增量子门槛|
|---|---:|---:|---:|---|
|RQ|0.681707|0.050447|0.633841|True|
|vq|0.771275|0.048447|0.643429|True|

完整run/config/checkpoint/cache SHA与其它probe arms在同名JSON、逐训练和逐probe报告。

## chengdu_fsq512

逐项gate：{"codebook_health": true, "gps_within_5pct": true, "logical_tokens_down_20pct": true, "speed_mae_within_5pct": false, "stop_mae_within_5pct": false, "type_f1_within_3pp": true}

RQ基线GPS=88.116611m；新量化器GPS=88.252170m。RQ mean_tokens/trip=153.511719。新模型参数=13934730，量化器参数=451。名义pattern容量9.0bit；pattern词表512。

|模型|R_T_P速度MAE m/s|停车MAE|类型macro-F1|R_T增量子门槛|
|---|---:|---:|---:|---|
|RQ|0.681707|0.050447|0.633841|True|
|fsq|0.752999|0.057619|0.648796|True|

完整run/config/checkpoint/cache SHA与其它probe arms在同名JSON、逐训练和逐probe报告。

## porto_vq512

逐项gate：{"codebook_health": true, "gps_within_5pct": false, "logical_tokens_down_20pct": true, "speed_mae_within_5pct": false, "stop_mae_within_5pct": false, "type_f1_within_3pp": true}

RQ基线GPS=45.949620m；新量化器GPS=53.465362m。RQ mean_tokens/trip=227.246094。新模型参数=10259399，量化器参数=32768。名义pattern容量9.0bit；pattern词表512。

|模型|R_T_P速度MAE m/s|停车MAE|类型macro-F1|R_T增量子门槛|
|---|---:|---:|---:|---|
|RQ|0.484620|0.039210|0.402407|True|
|vq|0.619542|0.051011|0.415784|False|

完整run/config/checkpoint/cache SHA与其它probe arms在同名JSON、逐训练和逐probe报告。

## porto_fsq512

逐项gate：{"codebook_health": true, "gps_within_5pct": true, "logical_tokens_down_20pct": true, "speed_mae_within_5pct": false, "stop_mae_within_5pct": false, "type_f1_within_3pp": true}

RQ基线GPS=45.949620m；新量化器GPS=42.370592m。RQ mean_tokens/trip=227.246094。新模型参数=10227082，量化器参数=451。名义pattern容量9.0bit；pattern词表512。

|模型|R_T_P速度MAE m/s|停车MAE|类型macro-F1|R_T增量子门槛|
|---|---:|---:|---:|---|
|RQ|0.484620|0.039210|0.402407|True|
|fsq|0.597220|0.047221|0.402451|True|

完整run/config/checkpoint/cache SHA与其它probe arms在同名JSON、逐训练和逐probe报告。

## 范围

候选gate只决定是否值得进入后续生成评测；不能把逻辑序列缩短当作实测LLM加速。RQ的26-bit与单码本9-bit容量不同；VQ与FSQ虽同512容量，投影维数/loss/初始化连带变化已明确。所有指标来自反复探索的同validation，不是独立确认。

# E-quant：RQ4 → 单VQ512 / FSQ512（预注册）

本轮用同城已通过主要运动proxy门槛的road_motion_aux作RQ控制（实际训练571052e，非HTP复现）。不使用未通过配对H3的relative-prior，两个新模型无prior条件，native局部6维绝对运动输入，aux lambda1。两城各VQ512/FSQ512一次seed42，1024 TRAIN/256探索validation、5ep。旧RQ checkpoint与均值probe直接复用，不重复基线训练，不开展多seed或正式生成。

## 公平口径与容量

|量化器|每非空road pattern token数|pattern词表|名义tuple容量|量化器参数|
|---|---:|---:|---:|---:|
|RQ4(32/64/128/256)|4|480|26 bit|30720|
|VQ512|1|512|9 bit|32768|
|FSQ(8×8×8)|1，三个标量打包成一个ID|512|9 bit|451（64→3→64投影）|

这是相近词表规模、不同率/容量的压缩比较；不是同26-bit容量、相同参数或相同生成推理预算比较。VQ/FSQ二者相同512容量，但瓶颈维数、损失及初始化不一样，这些都是量化方法的组成，不伪称只改一个argmin。理论bit为log2(组合容量)，不是实测熵码率；没有entropy coding。本轮不跑LLM，不宣称生成延迟/质量改善。所有seg、road、duration、pattern ID各按一个逻辑token计数，实际LLM词表尚未接入。

## 样本、支持、网络和解码

固定cache native整trip（20–200点），官方TRAIN内5%用户holdout，split_seed20261113，1024训练/256验证；原始test不进入缓存/拟合/指标。允许相同道路；不声称时间外推；既有整trip map matching未按prefix重跑。无重采样、正负视图或插值训练。

每个road occurrence的连续观测点构成非空block；无点路段用EMPTY，不产生pattern/duration。局部6维输入逐点为fraction、dx/30、dy/30（米制偏移）、log1p(v/(1m/s))/log31、log1p(Δt/1s)/log31、速度有效位；首点v/dt/valid为0。v是相邻GPS固定城市equirectangular投影米距离/真实秒，跨road用前一观测点。padding mask/变长处理与RQ一致。真实时间不作为quantizer新输入。

上游CNN ch64/[1,2,2,4]、每尺度2残差块/attention、三次stride2；mask平均池化256→64；两层64维、4头、FF256的块间因果context，无绝对块位置，输出z64。decoder、road条件与aux head和原RQ完全相同；q64经post64→256加16桶duration embedding，再按ceil(n/8)重复加decoder位置编码；原CNN decoder结合current-road Node2Vec128/geometry，预测fraction首值+差分及dxdy/30。真实原点数及三次下采样parity为oracle；地图插值时fraction clip[0,1]，加米制dxdy偏移反投影并拼接，主GPS指标逐原观测点一一对齐。

单码本序列为 `<traj><seg><road_r><vq_k或fsq_k><dur_d>…<end>`；非空block4 token，EMPTY仍3 token；RQ非空7 token。dur为原前向半开观测支持的16个[1,3600]秒对数桶，末点加Chengdu10s/Porto15s cadence；非真实road旅行时间。序列parse必须显式传匹配schema，词表越界/缺层/缺duration/坏包络一律拒绝；不能用RQ默认parser读取单码本序列。

## 精确量化、初始化和loss

**VQ512**：直接用未改upstream RQBottleneck(base512,dim64,rq_layer1,multi[1],beta.25)。欧氏最近邻，q=e[argmin||z-e||²]，训练ST=z+stopgrad(q−z)。Lq=MSE(stopgrad(z),q)+.25 MSE(z,stopgrad(q))。TRAIN前4096非空block latent做MiniBatchKMeans(K512,seed42,n_init1,batch1024,max_iter50,reassignment_ratio0)，不见validation；原RQ为相同池上的四层顺序残差kmeans。warm-start以eval latent构造，专用DataLoader generator20261113和fork_rng，不改变后续训练shuffle。

**FSQ512**：本地PyTorch适配作者官方JAX公式，source [official fsq.ipynb](https://github.com/google-research/google-research/blob/master/fsq/fsq.ipynb)，论文 [Mentzer et al., ICLR 2024](https://arxiv.org/abs/2309.15505)。设u=Linear64→3(z)，L=(8,8,8)，h=(L−1)(1−.001)/2，o=.5（偶数级数），b=tanh(u+tan(o/h))h−o。注意使用作者listing的tan，不自行替换atanh。r=round(b)，round用straight-through导数1；a=r/floor(L/2)，量化后q=Linear3→64(a)。digit=r+4，packed ID=d0+8d1+64d2，ID范围0..511；逆变换按混合进制取digit后还原a，再过同一project_out。投影含bias，全部可训练，无额外非线性、LayerNorm、白化、校准或kmeans。无学习的码向量表、无commitment/entropy loss，Lq=0。不把论文的防坍缩主张当作本数据已证实，仍实测码使用。

所有共享参数先按原RQ模型顺序构造，再在CPU fork_rng seed30042内替换量化器，保证共同模块初始权重和下一RNG抽样完全一致。FSQ新增投影/单VQ初始表使用30042；VQ表随后被TRAIN-kmeans覆盖。aux head仍CPUseed10042。所有模块从头训练、无冻结或teacher，无prior网络。

共同总损失 L=MSE有效点fraction差分+MSE有效点dxdy/30+Lq+1.0 Laux。Laux=有效block上平均的两维MSE，head Linear64→64 SiLU Linear64→2，只读q，预测后向区间按真实Δt加权的均速/15与停车比例(v<=.5m/s)。首点无过去区间权重0，无有效区间块不参与aux；各有效块等权。RQ的Lq是四个累计code和的上述codebook/commitment loss平均，VQ只有一项，FSQ零项；因此总loss数值不能直接跨量化器当质量指标。

AdamW lr1e-4/wd.01，batch8，5epochs，clip norm1，cosine到1e-5，float32，CPU4，torch deterministic_algorithms=False。seed42；best按同一validation GPS RMSE选epoch，不为probe换epoch。每个run先提交clean Git，记录cache/checkpoint/hash、配置、设备、运行时和峰值显存。

## 评估与预注册门槛

主要比较同城新模型对旧RQ+aux：GPS RMSE不恶化>5%；总逻辑token/trip下降>=20%；单码本PPL>=2且max_share<.95；均值R_T_P probe的速度MAE及停车MAE均不恶化>5%；类型macro-F1下降不超过3pp。六项全部满足才进入后续生成候选；不得以单个指标改善改变门槛。另报R_T_P对R_T的旧双proxy>=5%子门槛，不能替代相对RQ的保留门槛。报告VQ vs FSQ的同容量差值，不从单seed称显著。

probe保持R=原cache Node2Vec cpath均值128；T=log1p(点数、cpath数、总秒、Δt均值/std)5；P=非空块q64均值；Z=量化前context z64均值。FSQ Z特指64→3投影之前，不能误称其3维量化前值；P_L1=唯一完整单码向量，FSQ用反解ID后的project_out，不把三个标量伪造为三层。线性分类TRAIN StandardScaler+balanced Logistic C1/lbfgs/maxiter2000/tol1e-4/seed42，回归TRAIN StandardScaler+Ridge alpha10/SVD；同1024训练256验证，无新tokenizer训练/无GPS decode。labels为Chengdu flag、Porto call_type与后向时间加权mean speed/stop(v<=.5)，只有后两项用于tokenizer aux。保留所有R/P/R_P/R_T/R_T_P/R_T_Z/P_L层指标。

训练指标另报pattern词表、容量bit、参数数、逐层used/PPL/max_share、完整code tuple数、沿路/偏移/GPS RMSE、mean_tokens_per_trip、耗时/显存；所有量化器同原点对齐。冻结干预沿用constant content、同batch完整code置乱、duration-only重构，完整tuple在单码本即该ID；没有额外pass标准。generator评测与严格equal-token-budget SFT在后续完成，不能用oracle重构替代。

|组成|RQ4+aux基线|单VQ512|FSQ512|
|---|---|---|---|
|样本物理单元|整trip/road occurrence|相同|相同|
|视图构造覆盖|native无视图|相同|相同|
|输入特征单位|绝对local6|相同|相同|
|encoder/downsampling|CNN3次stride2+context64|相同|新增量化内部64→3投影|
|token支持|每road四个pattern token|每road一个VQ ID|每road三个标量打包一个ID|
|quantizer/codebook|RQ4 sizes32/64/128/256|单欧氏VQ512|8³固定网格，无learned码表|
|decoder/时间锚点|q64、road/duration、原点数parity|相同|以3→64投影q接相同decoder|
|初始化/冻结|共享seed42、aux10042、残差kmeans|共同权重/RNG相同；单512 kmeans|共同权重/RNG相同；投影30042；无kmeans|
|重构/VQ loss|rec+4层累计Lq均值|相同rec，Lq单项|相同rec，Lq=0|
|辅助loss权重|速度/停车lambda1|相同|相同|
|训练数据/超参|1024/256/5ep/seed42|完全相同|完全相同|
|评估对齐/指标|原GPS点、均值probe、码率|同对齐；仅1层code|同对齐；单packed ID，Z为额外投影前|

CRS外部核验、完整map matching前缀依赖、同validation多轮探索等既有局限保留。FSQ公式/索引/全部码组合、梯度与共享初始化、单码codec错误拒绝、evaluate/probe smoke必须通过后才能启动。

