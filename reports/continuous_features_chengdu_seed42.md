# continuous_features_chengdu_seed42

状态：failed。冻结连续特征提取；CPU、0优化步、未执行GPS解码

Git：84dc8631f971d5d15223123c1a10b148b7c5b097

输出：`artifacts/continuous_features/continuous_features_chengdu_seed42`（4090s）

```bash
cd /workspace/guozuyu/HTP-hierarchical-tokenizer
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.continuous_data --corpus artifacts/language_data/chengdu_road_seed42 --output artifacts/continuous_features/continuous_features_chengdu_seed42
```

## 解析配置与结果

```json
{
  "run": {
    "experiment_id": "continuous_features_chengdu_seed42",
    "kind": "continuous_features",
    "status": "failed",
    "git_revision": "84dc8631f971d5d15223123c1a10b148b7c5b097",
    "seed": 42,
    "corpus": "artifacts/language_data/chengdu_road_seed42",
    "corpus_sha256": "9d6b89f2c407dfbe41287c85cf842433275bf8742067d0ec8f4d9353664f1a4b",
    "corpus_metadata": {
      "git_revision": "f3b98185830acf37eecd0e3f177c385805b1eb72",
      "status": "completed",
      "seed": 42,
      "city": "chengdu",
      "tokenizer_run": "artifacts/pilot/chengdu_road_motion_aux_seed42",
      "tokenizer_training_revision": "571052ee51cfeb9009dc57d4aced18d0d81b5436",
      "checkpoint_sha256": "ae03eef0ea987afa0119c771f5f66b7edf15e6b027a7be75dcf08f6fa4b50b16",
      "cache_sha256": "a096ee9ddc84842c6ad358ca9195367db92736dca845cde849af6aec88242d0c",
      "tokenizer_config": {
        "experiment_id": "pilot_chengdu_road_motion_aux_seed42",
        "kind": "pilot_motion_auxiliary",
        "city": "chengdu",
        "mode": "road",
        "quantizer_init": "train_kmeans",
        "block_position": false,
        "seed": 42,
        "cache": "artifacts/data/chengdu/cache.pkl",
        "output": "artifacts/pilot/chengdu_road_motion_aux_seed42",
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
        "git_revision": "571052ee51cfeb9009dc57d4aced18d0d81b5436",
        "cache_sha256": "a096ee9ddc84842c6ad358ca9195367db92736dca845cde849af6aec88242d0c",
        "cuda_visible_devices": "6",
        "torch_version": "2.12.1+cu130",
        "deterministic_algorithms": false,
        "status": "completed",
        "elapsed_seconds": 121.00341316498816
      },
      "cuda_visible_devices": "7",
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
      "mode": "road",
      "model_updates": 0,
      "elapsed_seconds": 12.079361354932189
    },
    "device": "cpu",
    "optimizer_steps": 0,
    "error": "ValueError('Re-extracted codes do not match frozen corpus')"
  },
  "metrics": {},
  "command": "CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.continuous_data --corpus artifacts/language_data/chengdu_road_seed42 --output artifacts/continuous_features/continuous_features_chengdu_seed42",
  "output": "artifacts/continuous_features/continuous_features_chengdu_seed42",
  "kind": "冻结连续特征提取；CPU、0优化步、未执行GPS解码"
}
```

## 方法差异

# 连续输入与量化向量输入：保持位置和适配器一致的配对（启动前）

检验量化损失是否限制类型理解。两城各做U-only与Joint1:1，每类比较quantized和residual两臂（共8个正式run，seed42）；首先做Chengdu Joint的两个1步工程smoke。保持1024条、128步、同LoRA和序列位置，U256/G64（Joint）评估；U-only不执行GPS解码。不会向G输入真实连续轨迹，不用多seed或增加epoch。原离散token-only U/Joint是外部参考；主要单变量比较是两个同投影层的向量输入组，不能把相对原离散输入的变化全归因于连续信息。

## 特征提取与支持

载入同健康road tokenizer（local_motion6+aux1、RQ32/64/128/256），全部冻结，native整trip，同TRAIN1024/VAL256顺序。输入local6=[路段fraction、dxy_m/30两维、log1p(speed_mps)/log31、log1p(dt_s)/log31、首点速度有效标记]；CNN三次stride2总stride8，masked mean后Linear256→64，两层4头causal Transformer（无块位置编码）。每个live road occurrence得到量化前z∈R64；空road保持EMPTY，无连续位置。按原owner/slot严格对齐，同路重复出现视为独立occurrence。

q_l=C_l[code_l]；r_1=z，r_l=z−sum_{j<l}q_j，l=1..4，均64维。quantized臂输入四个q_l；residual臂输入四个量化前残差r_l。r1包含完整z，后级残差同时包含先前离散选择的信息，**不是完全不使用量化器的编码器**。两组都保留原road/duration/marker位置，不是单个全局连续embedding。提取重新序列化所有code/duration/empty，要求逐字等于冻结corpus答案；按trip index与顺序验证。特征仅写remote features.pkl，无GPS解码、0优化步。

## 相同归一化与投影层

只汇合TRAIN的所有live block q和r样本；每layer计算共同向量mean_l∈R64及单个RMS_l=sqrt(mean_{样本,维}(v−mean_l)^2)。同一mean/RMS用于两臂及VAL，RMS<1e−8拒绝。归一化(v−mean_l)/RMS_l；不按trip或VAL拟合、不做每臂独立归一化。统计包含两臂TRAIN特征，故配对中共享；幅值/分布差异仍是输入表示的一部分。

共享Linear64→2048，无bias，131072个额外可训参数，独立CPUseed31042，W~N(0,(0.02/sqrt64)^2)，两臂逐元素相同。四层共享W，没有额外layer embedding；token位置维持原四个pattern位置。每个U样本由现有type_prompt重建，严格不含trip_type，native数字标签+EOS仍离散输出。仅替换U prompt内pattern token的input embedding；验证实际ID序列必须等于codes逐块四元组，替换位置labels必须全−100。road/duration/普通文本embedding保持原路径，答案位置不注入连续信息。投影输出cast到embedding dtype再index_copy，可反向传播到W与LoRA；tokenizer与特征冻结。

所有新增token行仍与旧实验相同可训且input/output tie；U中pattern输入行被替代，但仍参与全词表输出softmax梯度。两向量臂可训参数完全相等，比原token-only多131072。主干Qwen3-1.7B pretrained BF16冻结，LoRA与所有新词行FP32、W FP32；其它初始化不变、无蒸馏/辅助loss。保存adapter及单独continuous_projector.pt，运行JSON记录两者SHA和features SHA；仅adapter不能重现此模型的U预测。

## 训练、评估与预设解释

与原U/Joint同数据、type目标、mix_rows和预算。U=1024U；Joint=512G/512U，每trip一次、128step，独立seed42任务分配及shuffle，microbatch1、accum8、1epoch、AdamW lr2e−4/wd.01/clip1、恒定LR、无earlystop。L=mean_trip(mean_{answer+EOS}CE)，权重1；G输入普通条件，输出仍离散trajectory序列，完全不经过continuous_forward。无VQ/重构loss。特征提取和投影创建不改变LoRA随机数状态。

U256：TRAIN数字候选约束argmax、macroF1/Acc/balanced Acc/majority；U-only NLL用连续输入，Joint NLL仍原G64。Joint G64：完全同原generate、语法、seed42及token-only GPS decoder，8指标/物理分布/有效率/token与延时全报，不给真实count/time。首轮判定residual是否同时F1严格高于quantized且Joint生成E相对quantized增幅≤3%并64/64有效；U-only仅看F1配对差并保留其它指标取舍。未超过则不支持本pilot中的连续信息优势；单seed不声称显著或普遍结论。原H4类型参考与此控制的意义分开，不能冒充完整BIGCity复现或完整七任务统一训练。

| 方法组成 | quantized向量输入配对baseline | residual连续残差输入 | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | native整trip U或Joint | 相同 | 否 |
| 视图构造与覆盖范围 | 同TRAIN/VAL，无多视图 | 相同 | 否 |
| 输入特征与单位 | U四个q_l经共同TRAIN归一化 | U四个r_l经同归一化 | 是 |
| encoder/downsampling | 同frozen tokenizer + frozen Qwen/LoRA/W | 同结构/初始化/参数量 | 否 |
| token时间/空间支持 | 每live road同四个位置+duration | 相同，无额外位置 | 否 |
| quantizer/codebook | frozen RQ逐层向量 | frozen RQ用于构造前级残差 | 输入取量化前值 |
| decoder与输出锚点 | Joint G token-only；U不解码 | 相同 | 否 |
| 初始化与冻结模块 | 同pretrained/LoRA/new rows + Wseed31042 | 相同 | 否 |
| reconstruction/VQ loss | 不适用，冻结tokenizer | 相同 | 否 |
| 新增loss与权重 | answer+EOS CE1，无新loss | 相同 | 否 |
| 训练数据与超参数 | 1024/128步/seed42/同任务分配 | 相同 | 否 |
| 评估对齐与指标 | U256、Joint G64原index | 相同，预设配对gate | 否 |

相对原token-only baseline，两向量臂均新增W、替换pattern input lookup、共同TRAIN标准化，这是同时发生的架构变化，不能隐藏。用户划分/官方TEST排除、整trip map matching限制、duration半开支持及全部GPS重构语义见h2_generation_method；损失细节与8指标见h2_sft_method；任务定义见h4_type_pilot_method。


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
