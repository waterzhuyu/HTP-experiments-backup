# codec_chengdu_road8_seed42

状态：completed。oracle-token独立解码诊断；不是LLM生成，不是数学性能上界

Git：02b0cd9707d9cb8d6915a18eff01b33e2cdbb629

输出：`artifacts/codec_eval/codec_chengdu_road8_seed42`（4090s）

```bash
cd /workspace/guozuyu/HTP-hierarchical-tokenizer
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.codec_evaluate --corpus artifacts/language_data/chengdu_road8_seed42 --output artifacts/codec_eval/codec_chengdu_road8_seed42 --samples 64 --device cpu
```

## 解析配置与结果

```json
{
  "run": {
    "experiment_id": "codec_chengdu_road8_seed42",
    "status": "completed",
    "git_revision": "02b0cd9707d9cb8d6915a18eff01b33e2cdbb629",
    "seed": 42,
    "device": "cpu",
    "corpus": "artifacts/language_data/chengdu_road8_seed42",
    "corpus_metadata": {
      "git_revision": "41cd2a988db61b8b51d67082aa09fab9404d7394",
      "status": "completed",
      "seed": 42,
      "city": "chengdu",
      "tokenizer_run": "artifacts/pilot/chengdu_road8_motion_aux_seed42",
      "tokenizer_training_revision": "f3b98185830acf37eecd0e3f177c385805b1eb72",
      "checkpoint_sha256": "a6dd805f80ca95ac382cff82f106888610e3aa615a596298aacfe9c4369519d0",
      "cache_sha256": "a096ee9ddc84842c6ad358ca9195367db92736dca845cde849af6aec88242d0c",
      "tokenizer_config": {
        "experiment_id": "pilot_chengdu_road8_motion_aux_seed42",
        "kind": "pilot_h2_segmentation_control",
        "city": "chengdu",
        "mode": "road8",
        "quantizer_init": "train_kmeans",
        "block_position": false,
        "seed": 42,
        "cache": "artifacts/data/chengdu/cache.pkl",
        "output": "artifacts/pilot/chengdu_road8_motion_aux_seed42",
        "train_size": 1024,
        "val_size": 256,
        "epochs": 5,
        "batch_size": 8,
        "learning_rate": 0.0001,
        "weight_decay": 0.01,
        "gradient_clip": 1,
        "cpu_threads": 4,
        "device": "cuda",
        "feature_mode": "local_motion",
        "motion_aux_weight": 1.0,
        "git_revision": "f3b98185830acf37eecd0e3f177c385805b1eb72",
        "cache_sha256": "a096ee9ddc84842c6ad358ca9195367db92736dca845cde849af6aec88242d0c",
        "prior_sha256": null,
        "cuda_visible_devices": "5",
        "torch_version": "2.12.1+cu130",
        "deterministic_algorithms": false,
        "status": "completed",
        "elapsed_seconds": 113.55997972935438
      },
      "cuda_visible_devices": "6",
      "sample_unit": "whole native trip, frozen encoder; no GPS decoder in corpus extraction",
      "split": "1024 TRAIN / 256 held-out-user validation; exploratory; official test excluded",
      "prompt_allowlist": [
        "city",
        "departure time",
        "day type",
        "trip type",
        "complete route"
      ],
      "num_roads": 39503,
      "sizes": [
        32,
        64,
        128,
        256
      ],
      "prefixes": [
        "a",
        "b",
        "c",
        "d"
      ],
      "mode": "road8",
      "model_updates": 0,
      "elapsed_seconds": 11.386995360255241
    },
    "corpus_sha256": "6f2fb2cb231ef4fcaff6c8de14d1f91b2749dc27c0707645356da765d919560a",
    "samples": 64,
    "oracle_token_diagnostic": true,
    "model_updates": 0,
    "reference_point_counts_or_timestamps_in_decoder": false,
    "source": "full-validation-GPS encoded oracle answer tokens; not LLM-generated tokens",
    "command": "CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.codec_evaluate --corpus artifacts/language_data/chengdu_road8_seed42 --output artifacts/codec_eval/codec_chengdu_road8_seed42 --samples 64 --device cpu",
    "elapsed_seconds": 3.6190742645412683
  },
  "metrics": {
    "distribution_metrics": {
      "htp8": {
        "T_Dist": 0.011265629207068941,
        "S_Dist": 0.007679155597921169,
        "Radius": 0.0018419235246888634,
        "G_Den": 0.8441812838225239,
        "G_Pat": 0.38095238095238093,
        "R_Den": 1.0,
        "R_Pat": 1.0,
        "PR_Dist": 0.03960833432544985
      },
      "physical": {
        "speeds_js_fixed": 0.032700992059202155,
        "max_stop_js_fixed": 0.0871172025384771,
        "counts_js_fixed": 0.05136942060850748,
        "pr_wasserstein_m": 3.472507843866732,
        "pr_real_mean_m": 7.4318611318431165,
        "pr_generated_mean_m": 3.9593532879763855,
        "mean_generated_points": 68.625,
        "mean_real_points": 58.828125,
        "generated_speed_over_60mps_fraction": 0.0016173752310536045,
        "generated_out_of_bounds_fraction": 0.0
      },
      "samples": 64,
      "metric_alignment": "Unaligned population distributions of generated GPS; HTP8 rounds generated GPS to six decimals, no reference point counts or timestamps used for decoding",
      "road_metric_caveat": "Generated opath at generated points, so EMPTY choices affect density; emitted complete route is given and grammar-enforced"
    },
    "mean_answer_tokens": 170.96875,
    "point_count_clipped_blocks": 31,
    "fraction_out_of_range_mean": 0.02492191833891299,
    "elapsed_seconds": 3.6190742645412683
  },
  "command": "CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.codec_evaluate --corpus artifacts/language_data/chengdu_road8_seed42 --output artifacts/codec_eval/codec_chengdu_road8_seed42 --samples 64 --device cpu",
  "output": "artifacts/codec_eval/codec_chengdu_road8_seed42",
  "kind": "oracle-token独立解码诊断；不是LLM生成，不是数学性能上界"
}
```

## 方法差异

# 与SFT同split的oracle-token解码诊断

两城road/road8，固定VAL前64，与已注册G-only生成集合一致；seed42，CPU4threads。读取冻结encoder从完整真实GPS提取的答案token（corpus SHA固定），不是LLM生成。把答案token送入同一个`decode_trajectory`，只使用离散码、时长桶、静态道路几何与冻结decoder；无真实point count/parity/timestamps、无参考插值。半开支持、由时长中心/city cadence推点数、road/road8裁点上限、EMPTY和fraction语义见h2_generation_method，完全不变。decoder eval且torch.no_grad，无模型参数更新，无多视图、无LLM/LoRA、无训练loss。检查checkpoint SHA与语料元数据一致。

输出与G-only一致的8个GPS分布指标及物理分布/PR Wasserstein、点数裁剪、fraction超界、均值token数。方法及单位/归一化/分桶严格同h2_sft_method。只做oracle信息下的codec参照，不把它等同真正生成结果，也不称所有分布指标的数学上界（分布指标不一定随重构变好）。它用于区分tokenizer/时长解码损伤与LLM预测误差。没有预设质量胜负门槛；所有结果包括差结果保留。

| 方法组成 | G-only生成评估 | 本次oracle-token诊断 | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | VAL前64trip | 相同索引 | 否 |
| 视图构造与覆盖范围 | 给定route条件生成 | full真实GPS编码答案 | 信息来源变化 |
| 输入特征与单位 | LLM条件city/start/type/route | 冻结encoder local6米/秒得到token | 是 |
| encoder/downsampling | tokenizer冻结，LLM输出 | 同冻结CNN stride8+causal，预提取语料 | 无参数变化 |
| token 时间/空间支持 | 生成road/road8块、duration16 | oracle真实块及duration16 | 来源变化 |
| quantizer/codebook | 同RQ4 checkpoint | 同RQ4 checkpoint | 否 |
| decoder 与输出时间锚点 | token-only decoder，自推点数/锚点 | 完全相同，无参考时间 | 否 |
| 初始化与冻结模块 | LLM adapter+冻结tokenizer | 只加载冻结tokenizer best.pt | 不使用LLM |
| reconstruction/VQ loss | 评估不优化 | 不优化 | 否 |
| 新增 loss 与权重 | 评估不优化 | 不优化 | 否 |
| 训练数据与超参数 | SFT已完成，当前评估 | 0训练/0更新，CPU4threads | 是 |
| 评估对齐与指标 | 64条生成总体分布对真实 | 64条oracle-code解码总体分布对真实 | 同口径，信息上oracle |


# H2 G-only启动前SFT/生成方法与门槛

先运行真实Qwen3-1.7B工程smoke：固定TRAIN前8trip、VAL前4做NLL/前2做生成，一epoch一次optimizer更新，seed42。之后两城road/road8各使用TRAIN1024、一epoch128次更新，VAL固定前64做NLL和生成。保持用户单seed快速验证。除数据量与步数外smoke/正式pilot同配置；smoke不用于性能选择。预注册工程gate=训练loss/gradient有限、新token行确实更新、全部请求样本生成能严格parse且GPS有限；任何失败如实记录，不作H2通过结论。

### 初始化、损失与优化

base=已校验Qwen3-1.7B本地权重（HF原Git未知，12文件SHA固定），torch2.12.1/transformers5.13.0/peft0.19.1。新token规则及tie契约见h2_generation_method；N(0,.02)seed1042，LoRA r16alpha32dropout.05,q/k/v/o/gate/up/down、seed42，旧base全部冻结。base与forward BF16/SDPA，全部可训LoRA/new-row参数及AdamW状态FP32；gradient checkpoint(use_reentrant=False)，input require grads，CPU4。单GPU，microbatch1，累积8trip，AdamW lr2e−4 wd.01，clip1，恒定lr/无scheduler/无warmup，无early stopping，保留最后一步，不按验证选择checkpoint。随机trip排列用CPUtorch.Generator seed42；deterministic=False；每个运行从base和相同初始化重新开始。

L = (1/B) Σ_trip mean_{answer+EOS tokens} CE(logits[t−1],target[t])，B=本累积组实际trip数。整个prompt和padding标签−100，非思考chat template(enable_thinking=False)。各trip等权，不是所有trip的token全局等权；不对强制road/marker token减权。NLL另外按答案token数加权，避免误称等同训练loss平均。无重构/RQ/aux损失更新，tokenizer全冻结，decoder不参与SFT。最长context4096，超长直接失败，不截断/丢样本。答案格式、输入条件白名单与encoder方法见共享方法。

### 生成与token-only GPS

固定VAL前64（smoke前2），seed42，batch1，temperature=.9,top_p=.95,top_k=0,beams1,repetition_penalty1,max_new_tokens2048，以新`<end>`为停止符。每个实例由给定route构造状态语法，强制合法格式/road顺序；模式码/时长/EMPTY和road8重复块由LLM采样。实际生成token数、单trip耗时（不含GPU GPS解码，包含LM推理/grammar）及峰值显存另报。两种切分只有相同推理上限和优化步数，不声称实际token/计算相同。若2048内未结束，保留原串、记失败，不将截断补齐为成功；分布指标只在成功子集与相同索引真实trip配对，另报成功率/失败数，不能隐去失败。工程gate要求全部成功。

严格使用token-only decoder，没有真实point count/parity/时间锚点，不执行reference interpolation；时长中心/cadence决定点数与锚点。GPS有界性、fraction超界、点数裁剪和速度>60m/s单独记录，不隐式修复。给定route和trip_type是合法任务条件；这不是endpoint-only路线生成，也不是类型理解评估。前缀预测/H4仍待执行。

### 生成指标定义

核对upstream `66b5f0c` 的stage4_evaluation.py，重新实现相同定义，不调用其读取official TEST的main。8指标：T-Dist=整trip haversine总距离分布JSD，S-Dist=相邻点距离JSD，Radius=点到经纬度均值中心的平均haversine距离分布JSD；公里单位。G-Den=100m grid计数cosine，连续重复grid仅计1，严格城市bounds内；G-Pat=最高100个density grid的原定义score（precision=intersection/100，recall=intersection/union，然后调和平均，并非通常分类F1）。R-Den/R-Pat同法按连续去重的generated opath（生成点所属道路）；EMPTY选择会改变它，完整route顺序本身被条件/语法强制，不能说学会路线选择。PR-Dist在源码中实际为point到assigned road最近点haversine距离的JSD，**不是均值**。8指标的generated GPS按原实现round6，real未round。

JSD使用base2、epsilon1e−10，加到各自归一化hist之后；bin边界是real/generated联合min/max外扩1e−6，边界数=min(max(int(log2(Nreal+Ngen))+1,5),50)，实际bins数比边界数少1，常数范围补1e−6。保留这个upstream自适应口径但不将其视为TRAIN拟合的固定分桶。PR额外报全精度分布Wasserstein米及real/generated均值米。

新物理分布用全精度生成GPS和生成timestamps；速度m/s bins=[0,.5,1,2,5,10,15,20,30,40,60,inf]；每trip最大连续停车时长（相邻速度≤.5m/s的连续dt求和，无停车为0）bins=[0,15,30,60,120,300,600,1800,inf]；点数bins=[0,20,40,80,120,160,200,400,800,inf]。固定定义不读取VAL拟合。分母为实际样本/interval数；无speed intervals则null并保留失败语义，不虚构0。报告新JS、平均点数、速度超60比例、城市越界比例。这些是长度/停车代理，与所有停车event分布/物理道路通行时长区别明确。

本轮H2探索比较：road vs road8在新模型同SFT配置下，分别报告8指标方向/相对差值和原始值，不对8个不同量纲直接求平均决定原HTP门槛。没有复现HTP E3-a，原H2正式gate仍“未检验”。这遵循用户跳过复现指令而非伪造baseline。

| 方法组成 | 所选tokenizer训练 | G-only SFT/生成 | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | 整trip由road或road8块构成 | 同trip的route条件→完整交错token答案 | 任务变化 |
| 视图构造与覆盖范围 | native全trip | 同样，无多视图/前缀 | 否 |
| 输入特征与单位 | local6米/秒 | 冻结encoder生成目标；LLM仅city/start/type/route | 是 |
| encoder/downsampling | CNN stride8+causal block context | 全冻结；LLM为Qwen3 28层hidden2048 | 新LM |
| token 时间/空间支持 | RQ4/块+秒时长 | 同checkpoint支持，交错自回归 | 采样方式变化 |
| quantizer/codebook | TRAIN kmeans RQ4 | 全冻结，不更新 | 是 |
| decoder 与输出时间锚点 | oracle真实点数/时间 | 冻结decoder，生成时长中心推n/parity/锚点 | 是 |
| 初始化与冻结模块 | tokenizer从头全训 | tokenizer/base冻结，预训练Qwen+LoRA/new rows随机 | 是 |
| reconstruction/VQ loss | fraction+xy+RQ | 不优化；答案CE | 是 |
| 新增 loss 与权重 | aux1 | aux不更新，CE权重1，无其它 | 是 |
| 训练数据与超参数 | 1024/256,5ep | 1024/64,1ep/128步；smoke8/4/1步 | 是 |
| 评估对齐与指标 | oracle重构/health | 分布8指标+物理分布、真正生成、无参考对齐 | 是 |

记录每run的base-manifest、checkpoint、cache、corpus、adapter SHA，实际Git、GPU、精度、参数数、序列长度、耗时、结果/失败。完整GPS/生成串和adapter只在4090保存。所有前序失败和这次工程失败都进Notion看板。


# H2快速生成闭环：启动前方法（2026-11-13）

按用户指令不复现HTP，不做多seed。先补road8绝对local_motion+aux1新方案对照，再做给定路线G-only。这里的road8是新模型按路段截断的最多8点块，不能称原HTP E3-a；因此本轮不宣称原H2相对HTP门槛已满足。既有E-quant/H3失败配置不进入SFT主候选。

## Tokenizer切分对照

baseline为`artifacts/pilot/{city}_road_motion_aux_seed42`，训练Git `571052ee51cfeb9009dc57d4aced18d0d81b5436`；新配置`configs/pilot_{city}_road8_motion_aux.json`只改mode road→road8以及运行名称/路径。保持同cache、seed42、local_motion、无块位置、RQ4、aux1以及全部训练超参。两个城市各一run。这个对照用于后续生成消融，没有单独为重构提升选择SFT配置的门槛；记录GPS/沿路/offset RMSE、token数、逐层PPL/used/maxshare。后续按相同SFT优化步数与相同max_new_tokens上限报告实际token/耗时，不能声称实际计算量或平均token完全相同。

数据沿用official TRAIN中5%用户留出，split seed20261113，1024训练/256验证；20–200点，验证用户与训练不交叉，城市内道路重叠；未用official TEST样本。Parquet batch扫描可能经过test字节但记录被排除。GPS经固定城市原点等距投影到米，静态地图坐标按城市bounds归一化。输入6维[fraction, dx/30, dy/30, log1p(v)/log31, log1p(dt)/log31, valid]，v m/s、dt秒，首点v/dt/valid=0。多视图不适用；仅native。

路段occurrence保持cpath顺序和非连续重访；无观测点路段EMPTY，road8对每个非空occurrence按连续索引8点切，末块保留余点。每点拥有[t_i,t_{i+1})，最后点延长城市cadence（成都10s/Porto15s）；块支持为首点至末点拥有区间末端。不是道路真实行驶时间。

encoder沿用CNN ch64/[1,2,2,4]、2res+attention、3次stride2，mask mean256→64，2层64维4head FF256块间因果Transformer，不加块位置。RQ4词表32/64/128/256，距离及STE沿用vendor，beta=.25；仅TRAIN前4096块latent依次MiniBatchKMeans初始化（seed42,n_init1,batch1024,max_iter50）。一个非空块4个pattern ID+1时长16桶（1..3600秒geomspace），完整语法`<traj><seg><road_r><a_i><b_j><c_k><d_l><dur_m>…<end>`；EMPTY为seg+road+empty。

tokenizer训练decoder将q64投影256+durationEmbedding256并重复ceil(n/8)+位置；仅当前road的原128维Node2Vec+道路几何线性/mean+4层road Transformer。原CNN decoder，fraction增量head64→128→1，xy/30 head64→256→2。训练/原重构评估用真实点数/parity和原锚点；fraction累加后clip[0,1]插道路并加xy米offset、反投影GPS。aux q64→64SiLU→2，预测duration-weighted meanv/15和stop(v≤.5m/s)fraction；后向区间(t[i−1],t[i]]归端点块。loss=MSE_fraction+MSE_xy+RQloss+1*MSE_aux，两维aux元素平均，零时长块排除。所有模块从头训练，road embedding可训，未冻模块。float32, AdamW1e−4/wd.01,batch8,5epochs,clip1,cosine到1e−5,4CPUthreads；deterministic=False；best=最小验证GPS RMSE，同验证探索集。

| 方法组成 | road baseline | road8对照 | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | 整trip minibatch/路段块 | 整trip minibatch/路段内≤8点块 | 块变化 |
| 视图构造与覆盖范围 | native全trip | 相同 | 否 |
| 输入特征与单位 | local6，米/秒 | 相同 | 否 |
| encoder/downsampling | CNN stride8+causal block Transformer | 相同网络；块数量变化 | 无架构变化 |
| token 时间/空间支持 | road occurrence实际观测支持 | occurrence内8点支持，末块余数 | 是 |
| quantizer/codebook | RQ32/64/128/256，TRAIN kmeans | 相同配置、不同分块训练latent | 训练样本变化 |
| decoder 与输出时间锚点 | 训练/原重构真实点数锚点 | 相同；新生成另述 | 否 |
| 初始化与冻结模块 | seed42从头、全训 | 相同策略 | 否 |
| reconstruction/VQ loss | fraction+xy+RQ | 相同 | 否 |
| 新增 loss 与权重 | motion aux1 | 相同 | 否 |
| 训练数据与超参数 | 同cache1024/256、5ep batch8 | 相同 | 否 |
| 评估对齐与指标 | oracle重构、token数、code健康 | 相同；后续单独生成指标 | 否 |

## 冻结语料和真正生成的解码

从上述best.pt冻结提取TRAIN1024/VAL256，每sample保存原index/traj_id、条件、答案token序列；不更新模型、不在提取阶段解码GPS。训练/验证分别生成，语法验证每条。完整语料只存远端，报告保存cache/checkpoint/corpus SHA和两个Git（提取/训练）、城市、mode、每split长度统计。输入条件严格allowlist=city、出发本地时间ISO（成都Asia/Shanghai、PortoEurope/Lisbon）、weekday/weekend、trip_type、真实完整cpath；不给结束时间/观测点数/EMPTY掩码/时长/pattern。给定路线与类型是本任务允许的条件，不用于理解任务。

解码接口`decode_trajectory(text,model,road_wkt,city,mode)`无参考轨迹参数，不调用encoder。查码本得到q，时长桶中心D决定n=max(1,round(D/cadence))，road裁到200，road8裁到8，报告裁剪数。按n计算全部CNN parity。生成时间为block累计D+arange(n)*cadence，前后块直接拼接；EMPTY无点且不额外增加时间（其区间已算在前一观测块）。只有生成时间用于速度。仍使用静态当前road几何/embedding条件；fraction超界先报告再按既有decode clip，横向offset不裁。没有真实时间插值的生成指标。真实目标token解码可作为oracle codec参照，明确不是生成性能。

给定路线语法必须依序覆盖每个route occurrence；road每occurrence一个块；road8可选择重复当前road，最多全局24个额外块（固定数据上限200/8−1），不读取每条真实点数。EMPTY可生成但至少一个非空块；不允许同一occurrence EMPTY和非空混合。生成合法路序属于语法约束，不能作为学会路线选择的证据。

## 新词表与LoRA契约

Qwen3-1.7B来自3090已有目录，12文件SHA列于`reports/qwen3_1.7b_source.sha256`且4090逐项校验通过。未获得原HF Git revision，不臆测。词表新增全部city road ID、480 RQ ID、16时长及4marker，每个都验证单token。以tokenizer原长度判定新ID（可能落在原模型预留padding词行里），所有新ID统一N(0,.02),seed1042；resize mean_resizing=False，输入/output先tie。PEFT0.19.1 `trainable_token_indices={'embed_tokens':new_ids}`自动绑输出行，LoRA r16/alpha32/dropout.05覆盖q/k/v/o/gate/up/down。base frozen，仅LoRA和新词行可训；新词行是替换权重，不是加法残差。`ensure_weight_tying=False`用于LoRA模块参数，与TrainableTokensWrapper内部自动tie机制不同；单测验证未出现在input的新ID获得output梯度、旧词行冻结、新行单一参数、adapter重载恢复logits。

chat template enable_thinking=False，直接拼prompt IDs+answer IDs+native EOS，prompt和pad标签−100；不做字符串定位或截断。后续SFT/GPS生成预算与具体门槛随配置另行预注册，提交后运行。当前此方法文档只授权已明确的切分对照与冻结提取，不提前宣称未运行的SFT结果。

冻结提取相对训练的12项差异：sample/视图/input/encoder/token/quantizer同所选checkpoint；decoder未执行；初始化为best.pt且全冻结；rec/VQ/aux loss均不优化；同cache1024/256,batch8,seed42无optimizer；评估为语法覆盖和token长度，非重构/任务改善。具体每run报告仍展开完整表。
