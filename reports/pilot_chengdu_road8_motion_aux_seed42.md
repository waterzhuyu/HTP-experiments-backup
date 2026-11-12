# pilot_chengdu_road8_motion_aux_seed42

状态：completed。新模型road8切分对照；非HTP复现、非生成质量

Git：f3b98185830acf37eecd0e3f177c385805b1eb72

输出：`artifacts/pilot/chengdu_road8_motion_aux_seed42`（4090s）

```bash
cd /workspace/guozuyu/HTP-hierarchical-tokenizer
CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.train --config configs/pilot_chengdu_road8_motion_aux.json
```

## 解析配置与结果

```json
{
  "run": {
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
  "metrics": {
    "gps_rmse_m": 77.73110254862019,
    "along_road_rmse_m": 77.86745495632287,
    "offset_rmse_m": 11.072545051574707,
    "loss": 0.1389235584065318,
    "points": 14125,
    "blocks": 5157,
    "fraction_out_of_range": 0.00368141592920354,
    "codebooks": [
      {
        "layer": 1,
        "size": 32,
        "used": 21,
        "utilization": 0.65625,
        "perplexity": 7.1754168638406135,
        "max_share": 0.4250533255768858
      },
      {
        "layer": 2,
        "size": 64,
        "used": 40,
        "utilization": 0.625,
        "perplexity": 20.852176591421628,
        "max_share": 0.12255187124297072
      },
      {
        "layer": 3,
        "size": 128,
        "used": 82,
        "utilization": 0.640625,
        "perplexity": 36.74044625575708,
        "max_share": 0.11246848943184022
      },
      {
        "layer": 4,
        "size": 256,
        "used": 145,
        "utilization": 0.56640625,
        "perplexity": 66.89964067946586,
        "max_share": 0.04789606360286989
      }
    ],
    "unique_tuples": 2717,
    "quantizer_type": "rq",
    "pattern_tokens_per_block": 4,
    "pattern_vocab_size": 480,
    "pattern_capacity_bits_per_block": 26.0,
    "quantizer_trainable_parameters": 30720,
    "trainable_parameters": 13964999,
    "mean_tokens_per_trip": 159.5,
    "mean_blocks_per_trip": 20.14453125,
    "duration_mae_seconds": 3.709163284856814,
    "duration_only_point_count_mae": 0.6625945317044794,
    "reconstruction_alignment": "oracle original point counts and time anchors; duration-conditioned; no LLM generation",
    "motion_auxiliary": {
      "block_mae_speed_mps_stop_fraction": [
        0.8439818444946753,
        0.05090407227674091
      ],
      "trip_mae_speed_mps_stop_fraction": [
        0.3759544136119075,
        0.03706655608175424
      ],
      "aggregation": "true backward interval seconds; auxiliary targets not supplied to encoder or decoder"
    },
    "best_epoch": 5,
    "git_revision": "f3b98185830acf37eecd0e3f177c385805b1eb72",
    "seed": 42,
    "training_samples": 1024,
    "validation_samples": 256,
    "elapsed_seconds": 113.55941593274474,
    "peak_gpu_memory_mib": 431.494140625
  },
  "command": "CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.train --config configs/pilot_chengdu_road8_motion_aux.json",
  "output": "artifacts/pilot/chengdu_road8_motion_aux_seed42",
  "kind": "新模型road8切分对照；非HTP复现、非生成质量"
}
```

## 方法差异

逐项差异表见下方“Tokenizer切分对照”章节；本run仅road→road8，其他配置不变。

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
