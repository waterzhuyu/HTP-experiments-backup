# detail_features_chengdu_seed42

状态：completed。E-detail冻结decoder特征准备；oracle原始点数/时间；0优化步，非LLM生成

Git：6c499aed2af9321c735bf88027f4e69305ab1af0

输出：`artifacts/detail_features/detail_features_chengdu_seed42`（4090s）

```bash
cd /workspace/guozuyu/HTP-hierarchical-tokenizer
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.detail_data --corpus artifacts/language_data/chengdu_road_seed42 --output artifacts/detail_features/detail_features_chengdu_seed42
```

## 解析配置与结果

```json
{
  "run": {
    "experiment_id": "detail_features_chengdu_seed42",
    "kind": "detail_frozen_features",
    "status": "completed",
    "git_revision": "6c499aed2af9321c735bf88027f4e69305ab1af0",
    "seed": 42,
    "city": "chengdu",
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
    "alignment": "Existing full-trip codes, oracle native point counts/parities/time anchors; no new encoding and no LLM generation",
    "elapsed_seconds": 23.35546207986772
  },
  "metrics": {
    "samples": {
      "train": 1024,
      "validation": 256
    },
    "blocks": {
      "train": 20189,
      "validation": 4938
    },
    "points": {
      "train": 58315,
      "validation": 14125
    },
    "source_codes_preserved": true,
    "features_sha256": "134954db5c898fe703d413c9bb8039d3289ea6369c11fd7b53d5005a56b92602",
    "elapsed_seconds": 23.35546207986772
  },
  "command": "CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.detail_data --corpus artifacts/language_data/chengdu_road_seed42 --output artifacts/detail_features/detail_features_chengdu_seed42",
  "output": "artifacts/detail_features/detail_features_chengdu_seed42",
  "kind": "E-detail冻结decoder特征准备；oracle原始点数/时间；0优化步，非LLM生成"
}
```

## 方法差异

# E-detail 冻结decoder特征提取（头训练之前）

目的：为局部回归/异方差高斯/AR1细节头提供完全相同的冻结输入，避免重训encoder或改变token混入细节头比较。此阶段0优化步、CPU提取；不执行新头训练或完整GPS评价，不是LLM生成结果。后续头训练/评估和流匹配仍待实现，不能把缓存成功算E-detail假设通过。

来源：同健康road RQ local_motion6+aux1 tokenizer checkpoint及已冻结GPU语料，TRAIN1024/VAL256，官方TRAIN中的用户组隔离探索划分，原始20–200点native trip。整trip上游map matching不重新运行，道路共享限制仍在。复用已经存储的四层code，不在CPU重新编码/重新量化，因此避免连续特征提取遇到的CPU/GPU临界码差异。原码来自完整真实GPS，明确不是生成码。

每条原轨迹仍按同road occurrence切分，保留分开的重复road与EMPTY；逐块验证road、EMPTY状态、duration bin与原corpus一致，按trip index/顺序验证。读取原四个ID对应q=sum_l C_l[code_l]，同duration embedding和road特征喂给冻结原decoder。length_state直接由真实native块点数计算CNN三层stride2的lens/parity；不调用encoder/latent。decoder最终每点hidden64通过hook提取，同时保存冻结percent head的累计fraction和原Cartesian dxy head输出（×30m）。mask有效长度必须等于原点数。

因此本诊断明确使用**oracle原始点数/parity、真实时间锚点和完整GPS编码**，不具备H2 token-only生成的独立性。模型全部eval/frozen，no_grad，CPU float32；CPU decoder数值可能与旧GPU reconstruction细微不同，后续baseline必须用同缓存重新评估，不能直接借用旧GPU数字来做小头配对。

路段几何通过原城市等距近似投影为米制（geometry.project，Chengdu原点104.065/30.675，Porto−8.62/41.16，R6371000m）。在真fraction处按弧长获取前向切向t/左法向n，target_local=(dxy_m/30)^T[t,n]，两维为切向/法向标准化偏移；若点投影到端点，切向偏移仍保留。预测fraction处另算basis_pred，供未来小头输出转回米制Cartesian偏移并叠加到预测road位置；不要用真实fraction构建生成位置。几何重复零长段跳过，内部折点选后段，末点选末段。

每live块保存hidden[n,64]、target_local[n,2]、basis_pred[n,2,2]、fraction_pred[n]、baseline_offset_m[n,2]、reference_gps[n,2]、time[n]、road和gap_ratio[n]。gap_ratio首点=1，后点Δt/cadence（Ch10s/Po15s），必须正；后续AR1在每块重置，不能跨块连续。整个cache按train/validation分开，不拟合归一化或阈值，目标仅用于后续TRAIN loss/VAL指标。EMPTY无hidden，不添加伪点或插值。

另外保存原dxy_head首个Linear64→256参数作为未来三头共同trunk初始化；其余原tokenizer/decoder均保持冻结，尚无新参数训练。features.pkl含私有轨迹，只保留4090s；报告仅含样本/块/点计数、SHA、命令/Git、源checkpoint/corpus/cache元数据和0优化步。

| 方法组成 | 原冻结RQ重构 | 本次缓存提取 | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | native整trip与road块 | 相同1024/256 | 否 |
| 视图构造与覆盖范围 | 全trip，无多视图 | 相同原码，不重新编码 | 否 |
| 输入特征与单位 | local6编码后RQ/road/duration | 直接使用原码；新增局部目标/米制坐标基 | 新增训练准备 |
| encoder/downsampling | CNN stride8+causal context | encoder不执行；decoder同权重，真实length/parity | 原码复用 |
| token时间/空间支持 | live road四码+16时长桶，EMPTY | 相同，严格逐块验证 | 否 |
| quantizer/codebook | 冻结RQ32/64/128/256 | 只lookup并求和，不重选码 | 否 |
| decoder与输出时间锚点 | 原模型、真实point counts/time | 同decoder，提hidden64与旧head输出；不做完整GPS评价 | 新增缓存 |
| 初始化与冻结模块 | 已训练best.pt | 全部eval/no_grad冻结，首层仅保存待用 | 否 |
| reconstruction/VQ loss | 原训练定义 | 不计算优化loss，0更新 | 不适用 |
| 新增loss与权重 | 无 | 无；新头未训练 | 不适用 |
| 训练数据与超参数 | 同源数据/seed42 | batch8 CPU提取，seed42，0epoch/step | 无训练 |
| 评估对齐与指标 | oracle GPS重构 | 码/road/duration/mask/索引对齐与计数SHA | 仅工程准备 |

输出为artifacts/detail_features/detail_features_{city}_seed42，命令CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.detail_data --corpus artifacts/language_data/{city}_road_seed42 --output artifacts/detail_features/detail_features_{city}_seed42。具体头数学定义见detail_head_implementation，头训练方案必须另行冻结后启动。


# E-detail 数学模块：已实现，尚未进行实验

`detail_head.py`只提供局部坐标基、回归/独立异方差高斯/AR(1)三个小头及条件似然、采样。已另实现detail_data冻结decoder特征提取（见detail_feature_method）；尚未实现训练入口、GPS评估、实验配置，不能将单元测试视为E-detail实验完成。后续接入前必须补完整12项差异表、数据对齐与预注册门槛。

局部坐标基按城市米制投影后的road polyline构建，零长相邻段忽略；fraction先clip[0,1]，累计弧长定位段，正好在内部折点采用后段，终点采用末段。矩阵列为前向单位切向t和左法向n；global offset = [t,n] local offset。对端点最近投影，切向偏移可能不为0，因此两个局部分量都保留。不可将lon/lat度坐标直接传入。

计划使用冻结RQ+decoder输出的每点hidden64；模块为Linear64→256/ReLU→mean2，支持复制原dxy_head首层，mean层零初始化。三个小头共享这些初始参数，初始化独立CPUseed42且不改变外部RNG。输入不包含目标offset。regression仅优化局部两维MSE；gaussian和ar1增加同一Linear256→scale2，初始weight0、bias使sigma=5/30；sigma=clamp(softplus(raw)+0.01,max=100/30)，目标单位为offset_m/30，物理标准差下界0.3m、上界100m。方差界属于显式建模限制，未来报告须包含触界比例。

独立高斯rho=0。AR1每个局部分量有一个全局可训rho=0.99 sigmoid(raw_rho)，初始0.1，只支持非负相关。每个road occurrence重新开始；给定相邻观测间隔/city cadence的ratio g_t>0，alpha_t=rho^g_t，块首alpha=0。标准化残差e_t=(y_t−mu_t)/sigma_t，条件e_t|e_(t−1)~N(alpha_t e_(t−1),1−alpha_t²)。似然包括每点log(sigma_t)和条件方差项：

L = mean_{点,两局部分量}[0.5(e_t−alpha_t e_(t−1))²/(1−alpha_t²) + log sigma_t + 0.5 log(1−alpha_t²) + 0.5 log(2pi)]。

块首按标准正态起步；这是normalized offset的每维平均NLL，若报告米制每维NLL需加log30。不能把不同目标的MSE/NLL数值直接比较。采样依相同递推从独立正态innovation得到e，再输出mu+sigma e，显式传入generator，未来训练seed与采样seed须分别记录。reset用于隔离不同块，禁止跨trip串接；不使用真实future offset作为生成条件。

数学测试检查局部基/折点/重复点的逆变换、不规则间隔AR1条件似然与稠密多元正态精确一致、块首reset后与独立高斯相同，以及共同初始化和RNG隔离。它们尚未证明真实轨迹上的改善。下一步应冻结已有码、原decoder与token支持，只训练小头，分别报告相对原Cartesian回归和匹配局部回归的差异；新局部目标、方差头及AR1的同时变化必须拆开描述。流匹配对照仍未实现。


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
