# continuous_porto_joint_quantized_seed42

状态：completed。连续/量化向量输入配对；非BIGCity复现

Git：13d5810870456931b9542cc720cdfadbb367128a

输出：`artifacts/language/continuous_porto_joint_quantized_seed42`（4090s）

```bash
cd /workspace/guozuyu/HTP-hierarchical-tokenizer
CUDA_VISIBLE_DEVICES=7 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false uv run python -m hierarchical_tokenizer.language_train --config configs/continuous_porto_joint_quantized_seed42.json
```

## 解析配置与结果

```json
{
  "run": {
    "experiment_id": "continuous_porto_joint_quantized_seed42",
    "kind": "continuous_input_control",
    "city": "porto",
    "seed": 42,
    "task": "joint",
    "generation_fraction": 0.5,
    "base_model": "/workspace/guozuyu/htp_models/Qwen3-1.7B",
    "corpus": "artifacts/language_data/porto_road_seed42",
    "output": "artifacts/language/continuous_porto_joint_quantized_seed42",
    "train_size": 1024,
    "val_size": 64,
    "generation_samples": 64,
    "understanding_samples": 256,
    "epochs": 1,
    "accumulation_steps": 8,
    "learning_rate": 0.0002,
    "max_context": 4096,
    "max_new_tokens": 2048,
    "continuous_input": "quantized",
    "continuous_features": "artifacts/continuous_features/continuous_features_porto_seed42_gpu",
    "git_revision": "13d5810870456931b9542cc720cdfadbb367128a",
    "status": "completed",
    "corpus_metadata": {
      "git_revision": "f3b98185830acf37eecd0e3f177c385805b1eb72",
      "status": "completed",
      "seed": 42,
      "city": "porto",
      "tokenizer_run": "artifacts/pilot/porto_road_motion_aux_seed42",
      "tokenizer_training_revision": "571052ee51cfeb9009dc57d4aced18d0d81b5436",
      "checkpoint_sha256": "32a2cc963018f778dfb188d5cba73a043b81765203c54344ede309683cb957b3",
      "cache_sha256": "76e6905e4289604a9cae1e6ea9391f146328374780ea61c678a806b9f9430bda",
      "tokenizer_config": {
        "experiment_id": "pilot_porto_road_motion_aux_seed42",
        "kind": "pilot_motion_auxiliary",
        "city": "porto",
        "mode": "road",
        "quantizer_init": "train_kmeans",
        "block_position": false,
        "seed": 42,
        "cache": "artifacts/data/porto/cache.pkl",
        "output": "artifacts/pilot/porto_road_motion_aux_seed42",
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
        "cache_sha256": "76e6905e4289604a9cae1e6ea9391f146328374780ea61c678a806b9f9430bda",
        "cuda_visible_devices": "7",
        "torch_version": "2.12.1+cu130",
        "deterministic_algorithms": false,
        "status": "completed",
        "elapsed_seconds": 124.60749195329845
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
      "num_roads": 10537,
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
      "elapsed_seconds": 11.812229875475168
    },
    "corpus_sha256": "30036a35572d106572cc21196ff1fe55dc43a7dcc303c178b62040e841cfcafe",
    "cuda_visible_devices": "7",
    "torch_version": "2.12.1+cu130",
    "deterministic_algorithms": false,
    "base_file_manifest_sha256": "a3ae656ec42b2fd03262c7e3bd0b4ca0c12cc0443bfe2499c55e33152a814a48",
    "prompt_mask": "All prompt and pad tokens -100; answer and native EOS supervised",
    "generation_seed": 42,
    "base_weights_frozen": true,
    "precision": "BF16 base/forward; FP32 trainable adapter/token rows and optimizer states",
    "continuous_features_sha256": "744144f74354a098add8e4aeeadf1ab2720e9eac83212f7a5e8b49897c7a704e",
    "continuous_feature_run": {
      "experiment_id": "continuous_features_porto_seed42_gpu",
      "kind": "continuous_features",
      "status": "completed",
      "git_revision": "b86da906c09360819edbc23b22a15c82a26a10e5",
      "seed": 42,
      "corpus": "artifacts/language_data/porto_road_seed42",
      "corpus_sha256": "30036a35572d106572cc21196ff1fe55dc43a7dcc303c178b62040e841cfcafe",
      "corpus_metadata": {
        "git_revision": "f3b98185830acf37eecd0e3f177c385805b1eb72",
        "status": "completed",
        "seed": 42,
        "city": "porto",
        "tokenizer_run": "artifacts/pilot/porto_road_motion_aux_seed42",
        "tokenizer_training_revision": "571052ee51cfeb9009dc57d4aced18d0d81b5436",
        "checkpoint_sha256": "32a2cc963018f778dfb188d5cba73a043b81765203c54344ede309683cb957b3",
        "cache_sha256": "76e6905e4289604a9cae1e6ea9391f146328374780ea61c678a806b9f9430bda",
        "tokenizer_config": {
          "experiment_id": "pilot_porto_road_motion_aux_seed42",
          "kind": "pilot_motion_auxiliary",
          "city": "porto",
          "mode": "road",
          "quantizer_init": "train_kmeans",
          "block_position": false,
          "seed": 42,
          "cache": "artifacts/data/porto/cache.pkl",
          "output": "artifacts/pilot/porto_road_motion_aux_seed42",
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
          "cache_sha256": "76e6905e4289604a9cae1e6ea9391f146328374780ea61c678a806b9f9430bda",
          "cuda_visible_devices": "7",
          "torch_version": "2.12.1+cu130",
          "deterministic_algorithms": false,
          "status": "completed",
          "elapsed_seconds": 124.60749195329845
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
        "num_roads": 10537,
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
        "elapsed_seconds": 11.812229875475168
      },
      "device": "cuda",
      "cuda_visible_devices": "7",
      "optimizer_steps": 0,
      "elapsed_seconds": 12.738313499838114
    },
    "continuous_projector_seed": 31042,
    "continuous_projector_parameters": 131072,
    "continuous_normalization": "joint TRAIN quantized/residual per-layer mean64 and scalar RMS, shared by both arms",
    "task_counts": {
      "g": 512,
      "u": 512
    },
    "task_assignment_sha256": "289ce24d2f50803f19f854d2373cd5b53bc8a1131858bdc20f7ce214c899efac",
    "task_class_counts": {
      "g": {
        "0": 156,
        "1": 235,
        "2": 121
      },
      "u": {
        "0": 146,
        "1": 238,
        "2": 128
      }
    },
    "base_initialization_info": {
      "kind": "pretrained",
      "base_config_sha256": "1ddb5b89ebc90dcb417a45c213d818577e65976454d29385c8f6140771d95197",
      "initial_parameter_sha256": null
    },
    "token_initialization_info": {
      "kind": "random",
      "embedding_init_seed": 1042
    },
    "vocabulary": {
      "original_model_vocab": 151936,
      "expanded_vocab": 162706,
      "new_token_count": 11037,
      "embedding_init_seed": 1042
    },
    "trainable_parameters": 40167424,
    "total_parameters": 1782799360,
    "max_train_sequence": 797,
    "max_val_sequence": 629,
    "elapsed_seconds": 1382.7531754039228
  },
  "metrics": {
    "validation": {
      "answer_token_nll": 1.3539958317069607,
      "answer_tokens": 14393,
      "samples": 64
    },
    "generation": {
      "requested": 64,
      "successful": 64,
      "valid_rate": 1.0,
      "mean_generated_tokens": 226.390625,
      "mean_generation_seconds": 14.842583940102486,
      "elapsed_seconds": 953.2680006343871,
      "distribution_metrics": {
        "htp8": {
          "T_Dist": 0.01582237932143811,
          "S_Dist": 0.013854906353805048,
          "Radius": 0.005887431236395674,
          "G_Den": 0.8091179184719566,
          "G_Pat": 0.3529411764705882,
          "R_Den": 0.7427687099691767,
          "R_Pat": 0.40963855421686746,
          "PR_Dist": 0.03942350846139124
        },
        "physical": {
          "speeds_js_fixed": 0.06024952788644867,
          "max_stop_js_fixed": 0.2080392831846656,
          "counts_js_fixed": 0.027243149298488912,
          "pr_wasserstein_m": 3.2810116116032026,
          "pr_real_mean_m": 5.450653932306899,
          "pr_generated_mean_m": 2.1696431764881194,
          "mean_generated_points": 44.8125,
          "mean_real_points": 41.203125,
          "generated_speed_over_60mps_fraction": 0.006419400855920114,
          "generated_out_of_bounds_fraction": 0.0
        },
        "samples": 64,
        "metric_alignment": "Unaligned population distributions of generated GPS; HTP8 rounds generated GPS to six decimals, no reference point counts or timestamps used for decoding",
        "road_metric_caveat": "Generated opath at generated points, so EMPTY choices affect density; emitted complete route is given and grammar-enforced"
      },
      "point_count_clipped_blocks": 0,
      "fraction_out_of_range_mean": 0.001349389332003988,
      "failures": []
    },
    "understanding": {
      "scores": {
        "macro_f1": 0.3013407538578295,
        "accuracy": 0.4765625,
        "balanced_accuracy": 0.34899749373433586
      },
      "train_majority": {
        "macro_f1": 0.22793487574978577,
        "accuracy": 0.51953125,
        "balanced_accuracy": 0.3333333333333333
      },
      "samples": 256,
      "train_classes": [
        0,
        1,
        2
      ],
      "train_class_counts": [
        302,
        473,
        249
      ],
      "validation_class_counts": {
        "0": 64,
        "1": 133,
        "2": 59
      },
      "validation_unseen_class_count": 0,
      "inference": "Full observed U trajectory; only prompt pattern positions replaced; TRAIN numeric candidates; type absent from prompt",
      "continuous_input": "quantized"
    },
    "optimizer_steps": 128,
    "epochs": 1,
    "trainable_token_max_update": 0.025586571544408798,
    "training_seconds": 385.3722680080682,
    "elapsed_seconds": 1382.7531754039228,
    "peak_gpu_memory_mib": 6430.10791015625,
    "adapter_sha256": "1983cfc65a1224efca26ab81ee9808a61e1abd1bd90c6d7ec46c73c4b7452665",
    "engineering_gate_passed": true,
    "formal_H2_gate": "Not claimed: no reproduced HTP baseline; single-seed exploratory given-route pilot",
    "continuous_projector_sha256": "ea66366e9d28025cdfd6e49c468e19ce9ad044685bed76f0017d0b6ffb2c992e",
    "continuous_projector_max_update": 0.008995206095278263,
    "saved_projector_max_update_verified": 0.008995206095278263
  },
  "command": "CUDA_VISIBLE_DEVICES=7 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false uv run python -m hierarchical_tokenizer.language_train --config configs/continuous_porto_joint_quantized_seed42.json",
  "output": "artifacts/language/continuous_porto_joint_quantized_seed42",
  "kind": "连续/量化向量输入配对；非BIGCity复现"
}
```

## 方法差异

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


# H4第一步：给定路线生成与出行类型理解的预算匹配pilot

启动前预注册。使用当前健康road绝对local_motion+aux1 RQ checkpoint，城市Chengdu/Porto；不将Porto road8负对照升级主候选。先比较G-only（已运行配置）、U-only、Joint 1:1。这里U只含出行类型，是H4多任务路线的最小干扰检查，不代表目的地/next-road/拥堵/异常停车/endpoint-only生成全部完成。E4尚未使用trip type弱监督，当前aux只监督物理均速/停车，因此类型标签仍可用于本次评估。今后若E4用此标签，必须调整用途，不重复用作未见标签评估。

## 数据、任务与防泄露

同cache的TRAIN1024、VAL256用户隔离，splitseed20261113，official TEST未进cache。G输入同H2：city、出发本地时间、daytype、trip_type、完整route，输出交错token全序列。U输入严格重新构造白名单：city、出发时间、daytype、**完整观察到的轨迹token序列**；输出numeric trip_type（Chengdu flag或Porto call_type，实际类别从TRAIN确定）。U绝不能复用G的prompt，因为G含type条件；单测修改condition.trip_type和G prompt时U prompt逐字符不变。U使用整个观察轨迹，不是前缀预测，已知全部运动/时长是合法输入。数字标签使用原Qwen单token，每个编码长度必须为1；prompt和pad掩码−100，数字与native EOS都监督。没有GPS解码、额外tokenizer损失或弱标签头参与U训练。

G/U视图来自同一1024trip，Joint仍只有1024训练样本而不是2048。用独立np.random.default_rng(42).permutation(1024)确定任务分配，前round(N*generation_fraction)个分配G，其余U；每个trip恰好出现一次、任务比例精确1:1=512/512。之后仍用原CPUtorch.Generator42 shuffle。G-only全部1024G，U-only全部1024U，Joint512G+512U；全部一epoch128 optimizer步、microbatch1×accum8。保存任务分配SHA及各task类别直方图；任务分配不扰动全局Torch/NumPy RNG。同总步数/总样本数，不宣称相同每任务样本数、监督token数或实际计算量。后续2:1/1:2必须独立记录实际整数分配683/341或341/683，不能悄悄增加总步数。

## 模型、loss与训练

base/词表初始化、PEFT tied input/output新行、LoRA、BF16 forward与FP32可训参数、AdamW2e−4/wd.01/clip1、恒定lr、无warmup、无early stopping、final adapter、decoder/encoder/RQ冻结完全沿用h2_sft_method。每run从同Qwen3 base独立初始化seed42，new rows seed1042；从来不由G-only adapter续训。RQs/roads/duration/markers词表完全相同。U的数字class与EOS属于原词表，原embedding/LM头基础权重冻结，但LoRA隐藏状态和新的轨迹输入行可训练。

L=(1/B)Σ_trip mean_{该task答案+EOS} CE，每sample均值等权。G平均长答案，U只有2个target token，因此相同sample权重并不等于相同监督token权重；明确记录，不事后调loss权重。G-only默认代码路径不改变；新分支只影响显式task=u/joint的配置。所有超长4096context直接失败，不截断。每run给出真实trainable/total参数数、task count、序列长度、优化步、峰值显存和时间。

## 评估与固定pilot gate

G-only/Joint：相同VAL前64、seed42、grammar、2048新token上限、采样与token-only decoder，8指标和物理分布完全同H2。U-only不执行无训练目标的G采样，generation_samples=0。U-only/Joint：VAL全部256，每条独立输入U prompt，在下一token logits的TRAIN数字类别集合内argmax，不把真实标签放进模型。报告macro-F1、accuracy、balanced accuracy、TRAIN-majority baseline、各split类别数、VAL未见类别数；类别约束合法率不作为能力指标。这里U eval不是teacher forcing预测答案。

探索性类型干扰gate预先定义：共同G错误分数 E 为8项的等权平均 [T-JSD,S-JSD,Radius-JSD,1−G-Den,1−G-Pat,1−R-Den,1−R-Pat,PR-JSD]，所有这些数值范围均为0..1，但权重是本pilot约定，不是论文原复现表。必须64/64生成有效且finite；Joint相对G-only的E增幅≤3%，分母max(E_G,1e−6)；Joint类型macro-F1必须高于U-only，且另报相对变化/百分点。任何一项失败就记录type-pilot未过，不修改阈值或以另一个ratio覆盖失败。单seed差异仅探索、不宣称统计显著。完整H4多任务总命题仍待其它任务和附加对照，不把这个最小pilot称为H4已验证。

| 方法组成 | G-only | U-only / Joint type pilot | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | 整trip条件→token序列 | 整trip tokens→type / 任务混合 | 是 |
| 视图构造与覆盖范围 | native整trip | 同trip，同冻结目标tokens，无重采样 | 否 |
| 输入特征与单位 | city/start/day/type/route | U仅city/start/day/完整tokens，不含type | 任务输入变化 |
| encoder/downsampling | 冻结CNN+causal64，Qwen28层2048 | 相同 | 否 |
| token 时间/空间支持 | road RQ4+duration16 | 相同；U数字来自原词表 | 答案变化 |
| quantizer/codebook | 冻结32/64/128/256 | 相同 | 否 |
| decoder 与输出时间锚点 | token-only GPS | U不decode；Joint G完全相同 | U不适用 |
| 初始化与冻结模块 | 预训练Qwen+随机LoRA/new rows | 相同独立从base开始，不接续G adapter | 否 |
| reconstruction/VQ loss | 不优化，CE | 相同答案均值CE | 目标内容变化 |
| 新增 loss 与权重 | per-trip CE1 | 同CE1，G/U按sample比例而非token比例 | 任务组成变化 |
| 训练数据与超参数 | 1024G/128steps | 1024U或512G+512U/128steps，其余同 | 每task数量变化 |
| 评估对齐与指标 | 64条G真实分布比较 | 同64G（Joint）+256U macroF1等 | 增U评估 |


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

## 提取设备修正（首次失败后，连续SFT尚未开始）

CPU首次两城提取在严格corpus匹配检查处失败；保留失败目录continuous_features_{city}_seed42，不覆盖。相同checkpoint的CPU和原CUDA forward可能在近量化边界出现不同code，不能把重新量化结果静默替换既有corpus。新增显式--device cuda，在首张空闲4090上以原batch8/float32/seed42重提取，输出新目录continuous_features_{city}_seed42_gpu；保持逐字一致门槛，失败则继续定位，绝不容忍错配训练。后续SFT配置全部引用新GPU特征目录，方法/训练预算不变。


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
