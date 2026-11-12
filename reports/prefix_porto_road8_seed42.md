# prefix_porto_road8_seed42

状态：completed。先裁原始GPS再编码的冻结前缀线性probe；map matching仍来自完整trip

Git：02b0cd9707d9cb8d6915a18eff01b33e2cdbb629

输出：`artifacts/prefix_probes/prefix_porto_road8_seed42`（4090s）

```bash
cd /workspace/guozuyu/HTP-hierarchical-tokenizer
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.prefix_probe --run artifacts/pilot/porto_road8_motion_aux_seed42 --output artifacts/prefix_probes/prefix_porto_road8_seed42 --device cpu
```

## 解析配置与结果

```json
{
  "run": {
    "experiment_id": "prefix_porto_road8_seed42",
    "status": "completed",
    "git_revision": "02b0cd9707d9cb8d6915a18eff01b33e2cdbb629",
    "seed": 42,
    "device": "cpu",
    "cuda_visible_devices": "",
    "tokenizer_run": "artifacts/pilot/porto_road8_motion_aux_seed42",
    "tokenizer_config": {
      "experiment_id": "pilot_porto_road8_motion_aux_seed42",
      "kind": "pilot_h2_segmentation_control",
      "city": "porto",
      "mode": "road8",
      "quantizer_init": "train_kmeans",
      "block_position": false,
      "seed": 42,
      "cache": "artifacts/data/porto/cache.pkl",
      "output": "artifacts/pilot/porto_road8_motion_aux_seed42",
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
      "cache_sha256": "76e6905e4289604a9cae1e6ea9391f146328374780ea61c678a806b9f9430bda",
      "prior_sha256": null,
      "cuda_visible_devices": "6",
      "torch_version": "2.12.1+cu130",
      "deterministic_algorithms": false,
      "status": "completed",
      "elapsed_seconds": 115.18090795911849
    },
    "checkpoint_sha256": "4c279aad047b897b6c65c873c87c09d4f79dbfba3a258c22ff8cfca5412c7cb4",
    "cache_sha256": "76e6905e4289604a9cae1e6ea9391f146328374780ea61c678a806b9f9430bda",
    "split": "same 1024 TRAIN / 256 user-heldout validation; exploratory; official test excluded",
    "raw_crop": "retain first floor(0.8*N) GPS observations, aligned arrays and cpath only through last observed occurrence; recompute blocks/features/duration from raw prefix",
    "task": "destination=last observed road of full trip; next_road=next cpath occurrence after last observed prefix occurrence; absent next road excluded only from next-road task",
    "tokenizer_frozen": true,
    "GPS_decode": false,
    "LLM_training": false,
    "leakage_limit": "Upstream map matching used whole trips; this controls encoder/prefix input leakage, not the map-matching pipeline",
    "classifier": "TRAIN-only StandardScaler+balanced LogisticRegression C1/lbfgs/max_iter2000/tol1e-4/seed42",
    "pre_registered_gate": "exploratory H1/H2 content probe, no original HTP gate claimed",
    "elapsed_seconds": 36.242405749857426
  },
  "metrics": {
    "tasks": {
      "destination": {
        "scores": {
          "last_observed_road": {
            "acc1": 0.0390625,
            "acc5": 0.0390625,
            "samples": 256,
            "destination_error_m": 663.1174596471436
          },
          "train_frequency": {
            "acc1": 0.015625,
            "acc5": 0.0703125,
            "samples": 256,
            "destination_error_m": 4018.5963100835024
          },
          "R": {
            "acc1": 0.05859375,
            "acc5": 0.1171875,
            "samples": 256,
            "destination_error_m": 1192.8461946822715
          },
          "P": {
            "acc1": 0.0,
            "acc5": 0.0,
            "samples": 256,
            "destination_error_m": 3193.9407133857944
          },
          "R_P": {
            "acc1": 0.04296875,
            "acc5": 0.109375,
            "samples": 256,
            "destination_error_m": 1454.7124828812762
          },
          "R_T": {
            "acc1": 0.046875,
            "acc5": 0.125,
            "samples": 256,
            "destination_error_m": 1229.5835041462649
          },
          "R_T_P": {
            "acc1": 0.04296875,
            "acc5": 0.11328125,
            "samples": 256,
            "destination_error_m": 1455.7278845825824
          }
        },
        "train_samples": 1024,
        "validation_samples": 256,
        "train_target_classes": 643,
        "validation_seen_target_fraction": 0.53125,
        "last_road_already_target_fraction": 0.0390625,
        "R_P_minus_R_acc1_pp": -1.5625,
        "R_T_P_minus_R_T_acc1_pp": -0.390625
      },
      "next_road": {
        "scores": {
          "last_observed_road": {
            "acc1": 0.0,
            "acc5": 0.0,
            "samples": 246
          },
          "train_frequency": {
            "acc1": 0.032520325203252036,
            "acc5": 0.04878048780487805,
            "samples": 246
          },
          "R": {
            "acc1": 0.08943089430894309,
            "acc5": 0.17479674796747968,
            "samples": 246
          },
          "P": {
            "acc1": 0.0040650406504065045,
            "acc5": 0.016260162601626018,
            "samples": 246
          },
          "R_P": {
            "acc1": 0.07317073170731707,
            "acc5": 0.17479674796747968,
            "samples": 246
          },
          "R_T": {
            "acc1": 0.07723577235772358,
            "acc5": 0.17886178861788618,
            "samples": 246
          },
          "R_T_P": {
            "acc1": 0.07723577235772358,
            "acc5": 0.16666666666666666,
            "samples": 246
          }
        },
        "train_samples": 992,
        "validation_samples": 246,
        "train_target_classes": 658,
        "validation_seen_target_fraction": 0.5284552845528455,
        "last_road_already_target_fraction": 0.0,
        "R_P_minus_R_acc1_pp": -1.626016260162602,
        "R_T_P_minus_R_T_acc1_pp": 0.0
      }
    },
    "elapsed_seconds": 36.242405749857426,
    "mean_prefix_points": 34.16015625,
    "pooling": "mean cpath Node2Vec (incl EMPTY) / nonempty block full-RQ q64; T=log1p(prefix point count, cpath count, seconds, mean/std dt)",
    "destination_location": "mean of static predicted road polyline vertices in lon/lat; haversine to true final observed GPS",
    "top5": "at most 5 TRAIN-supported road classes; last-road baseline supplies only one, so acc5=acc1"
  },
  "command": "CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.prefix_probe --run artifacts/pilot/porto_road8_motion_aux_seed42 --output artifacts/prefix_probes/prefix_porto_road8_seed42 --device cpu",
  "output": "artifacts/prefix_probes/prefix_porto_road8_seed42",
  "kind": "先裁原始GPS再编码的冻结前缀线性probe；map matching仍来自完整trip"
}
```

## 方法差异

# H2原始点前缀probe（预注册，单seed42探索）

在G-only SFT占用GPU时，用CPU4threads冻结提取前缀特征并拟合线性分类器。两个城市、road/road8四个已训练checkpoint。tokenizer checkpoint/架构/权重/loss已在h2_generation_method详记；本run无神经训练、无LLM、未执行GPS解码，只有TRAIN-only scaler和logistic probe拟合。

同一个缓存的1024 TRAIN/256用户留出validation，official TEST记录不使用。每条trip原始GPS先保留前floor(.8N)个点，末20%（向上取整）删除；gps/time/opath/occurrence/fraction/offset/speed全部同步裁剪，cpath裁到最后可见occurrence。然后重新计算local_motion6、分块、时长及encoder，不能先编码全trip再截latent。最后prefix点拥有城市cadence10/15秒，不使用下一真实点的时间。R仅平均prefix cpath的原始Node2Vec128（含EMPTY），P平均prefix非空块的完整RQ量化q64（4层求和），T为prefix点数/路段数/首末秒数/Δt mean/std五维log1p。比较R、P、R_P、R_T、R_T_P，不能将类型label、目标路段、目标GPS或全trip时长加入特征。没有多视图/时间插值/目标latent对齐。

目的地标签精确定义为full trip最后**观测点**的opath road ID（而非可能包含尾部EMPTY的cpath末路段），next-road标签为prefix最后可见occurrence后的下一个cpath occurrence，可能是EMPTY路段；若不存在则只从next-road任务排除，该trip仍用于目的地任务。记录各任务实际TRAIN/VAL数量、训练标签类别覆盖、VAL目标road在TRAIN标签里出现的比例，以及最后观测road本来就是目标的比例。保留所有VAL未见目标类别，不通过删除难样本提高指标。最后road baseline top1=prefix last observed road、top5仍只一个预测；TRAIN-frequency baseline按TRAIN目标频次降序（同频按road ID）取前5。

每task/arm独立StandardScaler(只fit TRAIN)+LogisticRegression(C1,class_weight=balanced,lbfgs,max_iter2000,tol1e−4,seed42)。优化目标为scikit-learn默认L2多项logistic NLL及其class_weight；无early stop/验证调参，保存模型。按概率降序取至多5个TRAIN支持类别（并列保持类ID顺序），Acc@1/5以该任务全部VAL为分母。目的地距离=预测top1 road所有静态polyline vertices经纬度均值到真实最后观测GPS的haversine米；没有GPS生成。下一路段只报分类准确率，不与真实GPS错误对齐。报告R_P−R与R_T_P−R_T的Acc1百分点增量；探索性不重新定义研究总gate。

泄露界限：输入/编码器按前缀裁剪，块间因果已测试；但缓存opath/cpath/fraction来自上游**完整trip map matching**，未对前缀重跑matcher，因此不能声称整个pipeline无未来信息。本probe不是原HTP H1复现，也不满足H2相对原HTP比较要求。Porto road8第一层健康门槛失败，作为负对照明确标记，不升级候选。按用户要求不多seed，不把单次差异称统计显著。

| 方法组成 | 完整trip冻结probe | 本次prefix probe | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | native完整trip | 同trip的前floor(.8N)原始点 | 是 |
| 视图构造与覆盖范围 | 整trip单视图 | 原始点先裁后重编码；无重采样 | 是 |
| 输入特征与单位 | local6米/秒，全trip R/P/T | 相同定义仅prefix，无target字段 | 支持变化 |
| encoder/downsampling | 冻结CNN stride8+causal64 | 同checkpoint，重新跑prefix | 无架构变化 |
| token 时间/空间支持 | road/road8半开观测支持 | prefix内重新算，尾点city cadence | 支持变化 |
| quantizer/codebook | 冻结RQ4 32/64/128/256 | 同checkpoint不更新 | 否 |
| decoder 与输出时间锚点 | 无GPS解码 | 无GPS解码；预测road位置仅评距离 | 否 |
| 初始化与冻结模块 | best.pt冻结 | 相同；probe从头fit TRAIN | 否 |
| reconstruction/VQ loss | 不优化 | 不优化 | 否 |
| 新增 loss 与权重 | 类型分类/运动Ridge | 目的地/next-road L2平衡多项logistic | 标签/目标变化 |
| 训练数据与超参数 | 1024/256，C1/maxiter2000等 | 同split和classifier；next-road缺失单独排除 | 标签支持变化 |
| 评估对齐与指标 | motion MAE/type F1 | Acc1/5、目的地米误差、标签覆盖、last-road baseline | 是 |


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
