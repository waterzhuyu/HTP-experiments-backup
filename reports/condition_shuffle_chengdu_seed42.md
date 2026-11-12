# condition_shuffle_chengdu_seed42

状态：completed。冻结条件bundle干预；不重训，route不变，非条件满足能力的充分检验

Git：16795d29a392d57f61cfa9060288f0e8fd7ef764

输出：`artifacts/condition_shuffle/condition_shuffle_chengdu_seed42`（4090s）

```bash
cd /workspace/guozuyu/HTP-hierarchical-tokenizer
CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false uv run python -m hierarchical_tokenizer.condition_shuffle --config configs/condition_shuffle_chengdu_seed42.json
```

## 解析配置与结果

```json
{
  "run": {
    "experiment_id": "condition_shuffle_chengdu_seed42",
    "kind": "condition_shuffle",
    "city": "chengdu",
    "seed": 42,
    "source": "artifacts/language/sft_chengdu_road_seed42",
    "output": "artifacts/condition_shuffle/condition_shuffle_chengdu_seed42",
    "git_revision": "16795d29a392d57f61cfa9060288f0e8fd7ef764",
    "status": "completed",
    "source_run": {
      "experiment_id": "sft_chengdu_road_seed42",
      "kind": "h2_given_route_g_only_pilot",
      "city": "chengdu",
      "seed": 42,
      "base_model": "/workspace/guozuyu/htp_models/Qwen3-1.7B",
      "corpus": "artifacts/language_data/chengdu_road_seed42",
      "output": "artifacts/language/sft_chengdu_road_seed42",
      "train_size": 1024,
      "val_size": 64,
      "generation_samples": 64,
      "epochs": 1,
      "accumulation_steps": 8,
      "learning_rate": 0.0002,
      "max_context": 4096,
      "max_new_tokens": 2048,
      "git_revision": "0088e0507002e0153dbc9146ee06898e9ead3f87",
      "status": "completed",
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
      "corpus_sha256": "9d6b89f2c407dfbe41287c85cf842433275bf8742067d0ec8f4d9353664f1a4b",
      "cuda_visible_devices": "5",
      "torch_version": "2.12.1+cu130",
      "deterministic_algorithms": false,
      "base_file_manifest_sha256": "a3ae656ec42b2fd03262c7e3bd0b4ca0c12cc0443bfe2499c55e33152a814a48",
      "prompt_mask": "All prompt and pad tokens -100; answer and native EOS supervised",
      "generation_seed": 42,
      "base_weights_frozen": true,
      "precision": "BF16 base/forward; FP32 trainable adapter/token rows and optimizer states",
      "vocabulary": {
        "original_model_vocab": 151936,
        "expanded_vocab": 191672,
        "new_token_count": 40003,
        "embedding_init_seed": 1042
      },
      "trainable_parameters": 99358720,
      "total_parameters": 1901313024,
      "max_train_sequence": 802,
      "max_val_sequence": 718,
      "elapsed_seconds": 1177.8428849726915
    },
    "cuda_visible_devices": "5",
    "optimizer_steps": 0,
    "checkpoint_sha256": "a5616e2e002b22f10b829d6db411f6e66de5e61af662bfb5f50ab6f2ab806f27",
    "intervention": "joint departure/day-type/trip-type bundle derangement; route/city unchanged",
    "shuffle_seed": 42017,
    "reference": "original unaltered validation GPS, same first64 trip order",
    "rebuilt_base": {
      "kind": "pretrained",
      "base_config_sha256": "1ddb5b89ebc90dcb417a45c213d818577e65976454d29385c8f6140771d95197",
      "initial_parameter_sha256": null
    },
    "elapsed_seconds": 844.4563510846347
  },
  "metrics": {
    "generation": {
      "requested": 64,
      "successful": 64,
      "valid_rate": 1.0,
      "mean_generated_tokens": 156.34375,
      "mean_generation_seconds": 12.17776592404698,
      "elapsed_seconds": 782.416223263368,
      "distribution_metrics": {
        "htp8": {
          "T_Dist": 0.0031569870093047315,
          "S_Dist": 0.013472300545763424,
          "Radius": 0.005649874100375289,
          "G_Den": 0.7130127659452526,
          "G_Pat": 0.2471910112359551,
          "R_Den": 0.7857191661424644,
          "R_Pat": 0.4193548387096775,
          "PR_Dist": 0.0982913739866225
        },
        "physical": {
          "speeds_js_fixed": 0.10479181542799992,
          "max_stop_js_fixed": 0.05579677369556431,
          "counts_js_fixed": 0.057566968682485634,
          "pr_wasserstein_m": 4.918088433730373,
          "pr_real_mean_m": 7.4318611318431165,
          "pr_generated_mean_m": 2.513772698112743,
          "mean_generated_points": 52.375,
          "mean_real_points": 58.828125,
          "generated_speed_over_60mps_fraction": 0.030413625304136254,
          "generated_out_of_bounds_fraction": 0.0
        },
        "samples": 64,
        "metric_alignment": "Unaligned population distributions of generated GPS; HTP8 rounds generated GPS to six decimals, no reference point counts or timestamps used for decoding",
        "road_metric_caveat": "Generated opath at generated points, so EMPTY choices affect density; emitted complete route is given and grammar-enforced"
      },
      "point_count_clipped_blocks": 0,
      "fraction_out_of_range_mean": 0.006309439495874491,
      "failures": []
    },
    "reference_generation": {
      "requested": 64,
      "successful": 64,
      "valid_rate": 1.0,
      "mean_generated_tokens": 156.34375,
      "mean_generation_seconds": 12.061523435811978,
      "elapsed_seconds": 775.2271671406925,
      "distribution_metrics": {
        "htp8": {
          "T_Dist": 0.00272277768808522,
          "S_Dist": 0.0206001270978216,
          "Radius": 0.001551595568216236,
          "G_Den": 0.7074974647198354,
          "G_Pat": 0.2058823529411765,
          "R_Den": 0.7856165335340124,
          "R_Pat": 0.42914979757085026,
          "PR_Dist": 0.09964183751154887
        },
        "physical": {
          "speeds_js_fixed": 0.10230138879321059,
          "max_stop_js_fixed": 0.05823554159352897,
          "counts_js_fixed": 0.05815264670637262,
          "pr_wasserstein_m": 4.935429443853553,
          "pr_real_mean_m": 7.4318611318431165,
          "pr_generated_mean_m": 2.4964316879895647,
          "mean_generated_points": 51.75,
          "mean_real_points": 58.828125,
          "generated_speed_over_60mps_fraction": 0.031096059113300493,
          "generated_out_of_bounds_fraction": 0.0
        },
        "samples": 64,
        "metric_alignment": "Unaligned population distributions of generated GPS; HTP8 rounds generated GPS to six decimals, no reference point counts or timestamps used for decoding",
        "road_metric_caveat": "Generated opath at generated points, so EMPTY choices affect density; emitted complete route is given and grammar-enforced"
      },
      "point_count_clipped_blocks": 0,
      "fraction_out_of_range_mean": 0.0053821277410771185,
      "failures": []
    },
    "reload_nll": {
      "answer_token_nll": 1.409943316376054,
      "answer_tokens": 10586,
      "samples": 64
    },
    "original_nll": {
      "answer_token_nll": 1.409943316376054,
      "answer_tokens": 10586,
      "samples": 64
    },
    "identity_first2_exact_match": true,
    "changed_text_fraction": 0.6875,
    "donor_positions_sha256": "ef084092e9a1e59b92ee80e8375cb6f02a5774ae0e353f65fd3fc9a2672bae44",
    "conditions_changed_fraction": 1.0,
    "trip_type_changed_fraction": 0.25,
    "generation_error_original": 0.24954627363747467,
    "generation_error_shuffled": 0.24441159420108952,
    "generation_error_relative_increase": -0.02057606135142894,
    "elapsed_seconds": 844.4563510846347,
    "peak_gpu_memory_mib": 5638.93310546875,
    "scope": "Frozen within-city joint metadata intervention, not route shuffle; marginal metrics do not establish condition satisfaction or linguistic reasoning"
  },
  "command": "CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false uv run python -m hierarchical_tokenizer.condition_shuffle --config configs/condition_shuffle_chengdu_seed42.json",
  "output": "artifacts/condition_shuffle/condition_shuffle_chengdu_seed42",
  "kind": "冻结条件bundle干预；不重训，route不变，非条件满足能力的充分检验"
}
```

## 方法差异

# 条件文本打乱：冻结生成模型配对评估（启动前）

目的：检验现有G-only在给定真实路线后是否利用出发时刻/日型/出行类型。两城分别评估，各用原64条VAL，不训练模型、不改变seed或挑选样本。源为sft_{city}_road_seed42；保存的LoRA与新词行全部冻结，普通base仍冻结。不是重新SFT，也不是HTP复现。

在同城64条的固定顺序上，NumPy独立Generator seed42017产生排列order，再设置donors[order]=roll(order,1)，保证一一置换且没有自己作为donor。将donor的(start_time,day_type,trip_type)作为联合bundle替换，保留目标trip的city、完整route、index及参考GPS。时间与日型保持相互一致；路线和时间/类型之间的自然关联被破坏，这正是干预。文本重新由同一generation_prompt构建，不从字符串局部替换。每条答案和参考轨迹不变，donor位置只存remote并报告SHA。可能有trip_type值相同，单独报告实际类型改变比例。不是打乱文字顺序，也不是路线打乱。

重载使用与训练一致的BF16 base factory、resize词表、PeftModel.from_pretrained。核对adapter SHA、corpus SHA、base manifest、tokenizer全部原子token ID及expanded vocab；随机base将额外校验初始全参数SHA，虽本轮源模型为预训练。保存的新词行覆盖其初始值，不重复投影。先复算原64条teacher-forced NLL，须与原值rtol1e-5/atol1e-6内相同；再用原seed42生成原前2条，要求生成文本逐字等于原记录。任一不符则失败，不能把重载差异记为条件干预效果。

通过重载检查后，重新seed42，使用完全相同generate函数在64条干预prompt上采样；temp.9/top_p.95/top_k0/beam1/max_new2048、路线语法及token-only GPS decoder不变。源生成器的前缀语法约束只用原route，不从真实点数/时长提供信息。decoder冻结同RQ best.pt，duration中心和本城采样间隔推断点数，不读真实时间锚点。所有参考GPS为原trip，不是donor。

报告全部8指标、PR-W、固定bins速度/最长停车/点数JS、有效率、token与延时、文本改变比例。描述性综合错误E=mean(T-JSD,S-JSD,Radius-JSD,PR-JSD,1−Gden,1−Gpat,1−Rden,1−Rpat)，报告(E_shuffle−E_original)/max(E_original,1e−6)，不设事后通过阈值。单seed64条边际分布不敏感可能掩盖条件差异；小变化不能证明完全忽略文本，大变化也不能单独证明语言推理或条件满足能力。完整route固定的结论不能推广到仅端点生成。词数/时间长度可能变化，报告实际生成token/耗时；不宣称实际推理成本严格相等。

| 方法组成 | 原G-only | 冻结条件干预 | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | 64条给定route的整trip生成 | 同index/顺序/参考GPS | 否 |
| 视图构造与覆盖范围 | 原VAL native参考 | 相同；同城metadata置换 | 条件配对变 |
| 输入特征与单位 | city/time ISO/day/type/route | 只联合替换time/day/type | 是，命名变量 |
| encoder/downsampling | frozen Qwen/LoRA/rows，RQ decoder | 所有权重不更新 | 否 |
| token时间/空间支持 | road/RQ4/16 duration桶 | 相同 | 否 |
| quantizer/codebook | 同frozen tokenizer checkpoint | 相同；不重新编码原始GPS | 否 |
| decoder与输出锚点 | token-only，无真实count/time | 相同 | 否 |
| 初始化与冻结模块 | 已训练final adapter | 重载、全冻结，NLL/前2条精确检查 | 无重新初始化训练 |
| reconstruction/VQ loss | SFT中不优化 | 不适用，无训练 | 否 |
| 新增loss与权重 | answer+EOS CE1 | 不适用，0优化步 | 是，纯评估 |
| 训练数据与超参数 | 1024/128步/seed42历史训练 | 0训练；shuffle seed42017/采样seed42 | 无新训练 |
| 评估对齐与指标 | 原64参考的边际分布 | 同原参考及所有指标，新增配对差 | 条件干预 |

Tokenizer输入local6米/秒、CNN stride8、两层causal context、四码表32/64/128/256、半开时长支持及GPS重建详见h2_generation_method；原训练损失、超参及8指标语义详见h2_sft_method。数据/生成GPS/adapter只保留4090s。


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
