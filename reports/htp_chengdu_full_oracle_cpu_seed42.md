# htp_chengdu_full_oracle_cpu_seed42

状态：completed。Git：c591368a7bb018bcf3c6108071d4a1fd52a15a97。

仅执行完整运行记录kind对应步骤；其他下游步骤仍须分别记录，不能由共享方法说明推断已完成。

## 完整运行记录

```json
{
  "experiment_id": "htp_chengdu_full_oracle_cpu_seed42",
  "run": {
    "experiment_id": "htp_chengdu_full_oracle_cpu_seed42",
    "kind": "official_oracle_codec_full",
    "status": "completed",
    "phase": "completed",
    "git_revision": "c591368a7bb018bcf3c6108071d4a1fd52a15a97",
    "corpus": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/corpus/htp_chengdu_full_corpus_seed42",
    "output": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/oracle/htp_chengdu_full_oracle_cpu_seed42",
    "device": "cpu",
    "gpu_hours": 0,
    "batch_size": 64,
    "threads": 8,
    "seed": 42,
    "environment": {
      "CUDA_VISIBLE_DEVICES": "",
      "OMP_NUM_THREADS": "8",
      "MKL_NUM_THREADS": "8"
    },
    "started_utc": "2026-11-13T07:24:21.083378+00:00",
    "command": "uv run --frozen python -m htp_reproduction.oracle_full --corpus artifacts/corpus/htp_chengdu_full_corpus_seed42 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/oracle/htp_chengdu_full_oracle_cpu_seed42 --experiment-id htp_chengdu_full_oracle_cpu_seed42 --batch-size 64 --threads 8",
    "scope": "Complete official TEST oracle reconstruction from the100epoch RQ. True code tuples, length bits and given route; no LLM prediction or Table1 generation-equivalence claim.",
    "city": "chengdu",
    "tokenizer_run": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/htp_chengdu_full_seed42",
    "source_training_revision": "a1bcba9a3fb217655087647f528b9b0c19391f6f",
    "source_corpus_revision": "87ef01c1a52164f4ddbc7fc36fd86db871b5e738",
    "rq_checkpoint_sha256": "668865ae905e7012829e56ecb51101252e8745d3c08930d816d685792fe52590",
    "oracle_corpus_sha256": "b69b5cf55f22fc957088f38efedf987ef6080bbee8a55736d5a6cb68bed13cf0",
    "test_index_sha256": "bd626a93a0561b037b18561a68c68cf9de3fb45d83ce23ca5478850c5191c049",
    "config": {
      "RQ_quant": {
        "base_vocab_size": 256,
        "beta": 0.25,
        "d_model": 64,
        "decay": 0.99,
        "n_codebooks": 4,
        "vocab_multi": [
          8,
          4,
          2,
          1
        ]
      },
      "Unet": {
        "ch_multi": [
          1,
          2,
          2,
          4
        ],
        "coords_in_chs": 2,
        "hidden_chs": 64,
        "nheads": 2,
        "num_res_blocks": 2,
        "out_chs": 2,
        "road_dim": 128,
        "road_layers": 4,
        "tlayers": 2
      },
      "args_settings": {
        "city": "chengdu",
        "exp_name": "htp_chengdu_full_seed42",
        "seed": 42
      },
      "batch_size": 512,
      "city": "chengdu",
      "data_dir": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/data_v2",
      "dropout": 0.1,
      "mbr": {
        "max_lat": 30.79,
        "max_lon": 104.21,
        "min_lat": 30.56,
        "min_lon": 103.92
      },
      "num_roads": 39503,
      "optimizer": {
        "lr": 0.0001,
        "lr_min": 1e-05,
        "n_epochs": 100,
        "opt": "AdamW",
        "sched": "cos",
        "warmup_epoch": 10,
        "warmup_lr_init": 1e-06
      },
      "save_dir": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu",
      "save_per": 1,
      "start_epoch": 0
    },
    "requested_samples": 60288,
    "source_sha256": {
      "uv.lock": "7ed690a672df6ea70a8f2f0feaab620d1cc7d748f7a7580a835f81fca9ed71b2",
      "src/htp_reproduction/oracle_full.py": "56a25dca05de41139876fa8924b5c14a316dc906479d95811c3e421a8f1b40e4",
      "src/htp_reproduction/decode.py": "0f6df0c71953426d86c4cc1c150eb3257442e2f504212e2cc818b78f4fc871d7",
      "src/htp_reproduction/generation_schema.py": "237c184975162af082e3d9a5bfc57825a8fb4dea8ef69f593f2b8a1b2f5960d1",
      "src/htp_reproduction/official_metrics.py": "fce572da23bc5800f75dd4ae47f6f8938f69e4c5b0dca506303bb051013e61d2",
      "third_party/htp/stage3_traj_generation.py": "20a3a702e667b1ca0255958af99ef9cce3ef0d827f4cc0c2878d9c469face53d",
      "third_party/htp/stage4_evaluation.py": "b916d0279572ee305e12a0273c24f3d20da95a751ac92b8344599011626e38b3"
    },
    "decoded_samples": 60288,
    "all_lengths_match_reference": true,
    "finite_gps": true,
    "generated_artifact_sha256": "22dcad9f4d20eded4800c006149b0d10ab8ad97fbbf3d9170daaf8f73daf16d8",
    "paired_reconstruction": {
      "samples": 60288,
      "points": 3475397,
      "point_mean_m": 155.04725022922128,
      "point_rmse_m": 252.79852975588898,
      "point_quantiles_m": {
        "0.5": 93.50303206629495,
        "0.9": 351.1902082176723,
        "0.95": 502.3273336003618,
        "0.99": 967.8146903299612,
        "1": 5879.721420800942
      },
      "equal_trip_mean_m": 119.76623084154963,
      "definition": "Unrounded lon/lat, paired by trip ID then native point index; haversine sphere radius6371000m. No time warping or realignment. Not longitudinal/lateral errors."
    },
    "oracle_distribution_metrics": {
      "htp8": {
        "T_Dist": 0.00022328355125024864,
        "S_Dist": 5.830421777825459e-05,
        "Radius": 0.00010681487519036277,
        "G_Den": 0.9961554722677288,
        "G_Pat": 0.8436018957345972,
        "R_Den": 0.9974343087557147,
        "R_Pat": 0.9411764705882353,
        "PR_Dist": 0.0300965236680395
      },
      "additional": {
        "pr_wasserstein_m": 3.1998728622476476,
        "real_pr_mean_m": 7.675208458716337,
        "generated_pr_mean_m": 4.47533559646944,
        "real_points": 3475397,
        "generated_points": 3475397,
        "real_samples": 60288,
        "generated_samples": 60288
      },
      "convention": "Exact vendor functions: GENERATED GPS rounded6 decimals; source km preserved for JSD. No pointwise or time warping.",
      "physical": {
        "speed_js_fixed": 0.00874632019408908,
        "longest_stop_js_fixed": 0.05210032633092196,
        "point_count_js_fixed": 0.0,
        "real_mean_longest_stop_seconds": 41.51879312632696,
        "generated_mean_longest_stop_seconds": 26.630672770700638,
        "generated_speed_over_60mps_fraction": 0.0009671726436842865,
        "generated_out_of_bounds_fraction": 0.0,
        "histogram_edges": {
          "speed_mps": [
            0.0,
            0.1,
            0.5,
            1.0,
            2.0,
            3.0,
            5.0,
            8.0,
            12.0,
            20.0,
            30.0,
            45.0,
            60.0,
            90.0,
            "+inf"
          ],
          "longest_stop_seconds": [
            0.0,
            1.0,
            10.0,
            30.0,
            60.0,
            120.0,
            300.0,
            600.0,
            1800.0,
            3600.0,
            "+inf"
          ],
          "point_count": [
            0.0,
            20.0,
            40.0,
            60.0,
            80.0,
            100.0,
            120.0,
            160.0,
            200.0,
            256.0,
            512.0,
            "+inf"
          ]
        },
        "definition": "Raw unrounded GPS; speed is interval geodesic distance / seconds; stop <=0.5m/s and longest contiguous stopped duration per trip. Generated timestamps are index*given city cadence, never warped to true duration.",
        "generated_cadence_seconds": 10.0
      }
    },
    "conclusion": "FullTEST oracle RQ reconstruction diagnostic only. Does not replace language generation, Table1 reproduction, or H1-H4.",
    "elapsed_seconds": 704.706904867664
  },
  "analysis_revision": "16f13ae28a04ae590d9d14f171b9946cd1e69848",
  "output": "artifacts/oracle/htp_chengdu_full_oracle_cpu_seed42",
  "launch": {
    "experiment_id": "htp_chengdu_full_oracle_cpu_seed42",
    "command": [
      "uv",
      "run",
      "--frozen",
      "python",
      "-m",
      "htp_reproduction.oracle_full",
      "--corpus",
      "artifacts/corpus/htp_chengdu_full_corpus_seed42",
      "--output",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/oracle/htp_chengdu_full_oracle_cpu_seed42",
      "--experiment-id",
      "htp_chengdu_full_oracle_cpu_seed42",
      "--batch-size",
      "64",
      "--threads",
      "8"
    ],
    "git_revision": "c591368a7bb018bcf3c6108071d4a1fd52a15a97",
    "pid": 4012472,
    "log": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/logs/htp_chengdu_full_oracle_cpu_seed42.log",
    "output": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/oracle/htp_chengdu_full_oracle_cpu_seed42",
    "started_utc": "2026-11-13T07:24:15.300190+00:00",
    "environment": {
      "CUDA_VISIBLE_DEVICES": "",
      "OMP_NUM_THREADS": "8",
      "MKL_NUM_THREADS": "8"
    }
  },
  "launcher_attempts": []
}
```

# 完整TEST的冻结RQ重构诊断（CPU）

用户允许先推进少卡实验；当前无空闲GPU，因此在CPU重放Chengdu完整60288条TEST。来源是已完成100epoch/seed42的RQ及其完整corpus，启动前校验终态状态、checkpoint及corpus和TEST索引SHA，按trip ID逐条匹配官方TEST，不抽样或取交集。运行路径与代码Git写入run.json。此步骤不训练LLM，不是自由生成，不能代替HTP Table1复现或H1–H4结论。

一个样本是完整native trip；使用真实编码的四层tuple、真实3bit长度类别和给定真实route。它是oracle重构，点数信息通过长度类别和tuple数给出，不能把这一条件称为未知点数预测。输入encoder已在完整语料阶段运行，本步骤只解析官方desc+answer并调用原decoder；不建立新采样视图、不截轨迹。

来源encoder是原三层stride2、全局注意力网络；码本为32/64/128/256，每层64维，梯度RQ；decoder及码本全部冻结，FP32、CPU、batch64、8个Torch线程。模型初始化后严格加载已训练checkpoint，随机种子42仅控制初始化过程，不进行优化；optimizer、epoch、学习率、loss权重、辅助目标均不适用。CPU线程/环境和完整模型配置记录在run.json。原100epoch训练参数见来源RQ记录，不是本次重复训练预算。

沿用官方decode：四层code求和及输出投影，给定道路及几何经原decoder输出TRAIN z-score空间中的percent增量和dxy；逆归一化后abs(cumsum(percent))、clip[0,0.9999999]，在route拼接几何的经纬度平面上插值，再加度偏移。调用方不向decoder传真实GPS或time；GPS重放后的长度必须与oracle bits/tuple推导及对应真实点数完全一致，所有值有限。原始及重构GPS只保留远端。

主诊断为同trip/native点索引的球面haversine距离（半径6371000m），报告按点mean/RMSE/p50/p90/p95/p99/max及等trip均值。坐标不先round，无DTW、时间扭曲或重新map matching；这不是纵向s/横向l误差。另报告原八个分布指标（仅重构GPS按官方round6）和PR-Wasserstein米及物理分布，字段明确命名oracle_distribution_metrics，不执行paper_gate。物理统计仍用真实native时间和重构点index×给定城市cadence10秒，不把真实持续时间用于重构时间重标定。

完整覆盖/ID/长度/finite及来源不变通过，只代表诊断管线完成；重构数值如实报告，无事后质量门槛，不据TEST调参。运行失败保留原目录与错误。完成后单独入Notion看板；运行中进度写执行页，不能提前标完成。

| 方法组成 | 原HTP生成链 | 本次oracle诊断 | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 完整TEST trip | 全部60288条同split | 无子采样 |
| 视图/覆盖 | 原native trip | 相同，无多视图 | 否 |
| 输入/单位 | LLM预测code/长度，给定route | 真实code/长度，给定route | oracle条件不同 |
| encoder/downsampling | 冻结RQ生成解码 | 源corpus已经编码，本步骤不编码 | 执行范围不同 |
| token支持 | 三层stride2、全局感受野 | 同来源 | 否 |
| quantizer/codebook | 四层RQ固定 | 同checkpoint | 否 |
| decoder/GPS/时间轴 | 官方decode、固定cadence | 同解码函数；oracle点数 | oracle vs生成 |
| 初始化/冻结 | 已训练RQ | 严格加载100epoch，全部冻结 | 相同 |
| reconstruction/VQ loss | 推理无优化 | 无优化，事后配对距离 | 不适用 |
| 新loss | 无 | 无 | 不适用 |
| 训练超参数 | 无；推理GPU | 无；CPU FP32 batch64/8线程 | 硬件/batch改变 |
| 评估对齐 | 自由生成分布 | native点配对+oracle分布 | 不作生成或H1结论 |


## 整体复现协议（上下文，实际执行范围以上述run配置为准）

# 全量 HTP 复现协议（运行前冻结）

用户最新指令恢复 Notion 阶段0前置；先两城完整流程，再 H1–H4。此处“全量”是全部允许 TRAIN、100 epoch RQ-VAE、2 epoch SFT、完整官方 TEST 生成，不是 1024 条 pilot。用户已确认“先全量单种子，沿用此前约束”：阶段0与后续H1–H4先固定seed42，不安排多种子实验。

上游仓库 https://github.com/slzhou-xy/HTP ，main `66b5f0ccb4b685d5a75729c5ae7e1e8b81b68d75`（联网确认）。vendor 不改动；`src/htp_reproduction/` 放封装。论文 https://arxiv.org/html/2605.30014 。论文没有发布精确环境锁，官方库没有 requirements/pyproject；独立建立 uv 环境，使用 PyTorch2.7.1（论文2.7系列），其他实际版本在 pyproject.toml/uv.lock 保存。版本选择不声称与作者私有环境完全相同。

## 数据与完整预处理

原始源 `/workspace/guozuyu/htp_data/traj_data/{city}` 只读；复制源文件 SHA，原始 GPS 不进入本机/Git。官方 train_index/test_index 是 parquet 的位置索引。按 Notion 从官方 TRAIN 留出 5% 验证，采用原 pilot 已冻结的用户组方案：`default_rng(20261113).permutation(unique(user[official_train]))`，前 `ceil(0.05*N_users)` 个用户全部进入验证，其余训练。保持官方 index 顺序，不再截取子集。因此验证轨迹比例不严格等于5%；相对论文90%全训练的偏差明确记录。所有 source trip ID 必须唯一，train/val/test 行不重叠；验证车辆不出现在 TRAIN。官方 TEST 可能与 TRAIN 共享车辆/道路，只用于同城给定路线分布评测，不作车辆或道路留出泛化主张。共享道路是该任务给定条件；后续跨道路/车辆评测应另建分区。

调用未修改的官方 `preprocess_stage1.traj_csv_to_pkl`：样本是整条 native trip；不做多视图、降采样、插值、额外筛选或窗口。geometry 为 lon/lat 度，目标 dx/dy 为相对道路投影点的经纬度偏移（度），目标 percent_dist=`diff([0]+path_percent)`（整条给定路线的无量纲增量）。TRAIN 所有有效点计算均值/总体标准差，VAL/TEST 仅套用 TRAIN z_score；附带生成的 val/test 统计丢弃，不用于训练。保留完整 time_seq，但 RQ 编码器只接收坐标，不接收时间。已有 road_emb_128d.pt 作为官方预处理资产复用，记录 SHA；不是重新训练 Node2Vec，原始 Node2Vec 的训练日志/种子不可追溯。路网是无标签固定图，码本与归一化不会使用 TEST。

## 模型与目标：严格以代码为准

预处理兼容修复：首轮两城使用官方fastparquet读取失败，nested geometry 被读取为None；均在模型/归一化拟合前终止并保留日志。v2改用PyArrow读取嵌套数组，官方`traj_csv_to_pkl`算法不改；验证行号、trip ID和人工两点样本的percent/dxy/均值标准差。v1保留在`artifacts/data/`，v2独立写`artifacts/data_v2/`，不覆盖失败记录。

官方 RQVAE：整条GPS按city固定MBR归一化；pad零+长度mask。三次 stride2 下采样，通道64→128→128→256；encoder 中存在无因果mask的全局注意力。因此“8点token”是下采样率，不是独立8点块，其感受野能跨全轨迹。记录三层奇偶长度bit供decoder恢复精确点数。量化前Linear256→64；RQ四层词表32/64/128/256，欧氏最近邻、均匀初始化，完整tuple四个ID，训练straight-through。**官方代码是可训练梯度码本，不是 EMA**；YAML decay0.99未被该实现使用。

令 z 为有效latent，q_l 为第 l 层选中向量，Q_l=∑_{j≤l}q_j，代码实际 `L_q=mean_l[MSE(sg(z),Q_l)+0.25*MSE(z,sg(Q_l))]`。Residual 从 `z.detach().clone()` 开始逐层减去q，不改官方梯度链。重构 `L_rec=MSE(percent_pred, normalized_percent)+MSE(dxy_pred,normalized_dxy)`，按有效点/维取mean。总loss=`L_rec+L_q`，没有新目标、物理aux或一致性loss。

量化后Linear64→256；decoder三次上采样，交叉注意力读取完整给定路线。道路表示是可训练Node2Vec128、道路几何点线性映射均值、位置编码之和，经4层、4头Transformer（FF512，SiLU，dropout0.1）。percent head 64→128→1 ReLU；dxy head64→256→2 ReLU。训练用真实native点数的长度bit，正式生成由LLM预测bit和tuple个数决定点数，不将TEST真实点数传decoder。GPS使用官方stage3累计percent、Shapely路线插值和经纬度offset反归一化；按官方实现记录其clipping与插值细节后再做生成。当前预处理没有执行GPS解码。

## 训练与代码/论文差异

Stage1从头训练整个RQ-VAE，road embedding也训练。AdamW(lr1e-4, betas默认0.9/0.999, eps1e-8, weight_decay默认0.01)，100epoch，timm cosine，warmup10epoch从1e-6起、最低1e-5，无clip、无early stop，默认最后epoch。BF16 autocast、参数FP32，seed42。源码stage1_main调用accelerate.set_seed，而非utils.set_seed，因此没有额外强制cudnn deterministic=True；实际flags保存run.json。

**batch冲突**：论文每卡256；官方 YAML512，README4进程。按 Notion“官方默认超参”先以每rank512、4rank、全局2048为准；若硬件要求调整，必须先公开记录实际microbatch/accumulation/有效batch与loss权重，不暗中缩小预算。4090与论文A100不同，报告实测时间/显存。保留未改模型与逐step损失；外部封装仅增加运行元数据、全量数据路径与可恢复checkpoint。工程smoke另记，不计入正式100epoch。

Stage2以本地Qwen3-1.7B官方结构加载；模型文件SHA已有审计，HF原始commit缺失须标明。官方新增词包括road、RQ及长度标记；PEFT trainable_token_indices 明确训练这些输入行，LoRA r16/alpha32/dropout0.05覆盖q/k/v/o/gate/up/down。完整默认预算：per-device16×4，有效batch64，2epoch，AdamW lr5e-4、wd1e-4、linear、warmup0.05、clip1、BF16、grad checkpoint、ZeRO2 CPU optimizer offload。正式开始前仍需检查当前依赖对新增词 tied output 的行为和全量上下文显存。

## 评测与门槛

沿用官方stage4八指标，全官方TEST条件逐条生成。HTP只生成采样长度type和pattern序列；road序列在条件中，不是LLM生成目标。PR-Dist是距离分布JSD（非平均距离），越低越好；额外保留PR-Wasserstein米与物理指标，不替代原表。Table1参考：Chengdu T=.00027/GPat=.84360/RPat=.94118/PR=.02955；Porto T=.00020/GPat=.83019/RPat=.92683/PR=.01799。四项各自 `abs(reproduced-reference)/abs(reference)≤0.10` 为阶段0数值匹配gate。验证集用于诊断；不据TEST调参。未达标按 Notion排查版本/种子，仍不匹配就完整公开实际基线。完成前不声称阶段0、H1–H4成立。

## 强制方法变化表

| 方法组成 | 官方 HTP | 本次全量复现 | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 整native trip | 同官方，不截1024 | 否 |
| 视图构造与覆盖范围 | 完整点序列，无多视图 | 相同 | 否 |
| 输入特征与单位 | MBR归一化lon/lat度、路线 | 相同 | 否 |
| encoder/downsampling | 原始Unet，stride2三次，全局注意力 | 原文件直接导入 | 否 |
| token时间/空间支持 | 约每8点一个RQ tuple，但全局感受野 | 相同，不宣称独立块 | 否 |
| quantizer/codebook | 梯度RQ32/64/128/256，64维 | 相同，无kmeans/EMA | 否 |
| decoder与输出时间锚点 | 上采样、长度bit、路线条件percent/dxy | 相同；预处理未解码 | 否 |
| 初始化与冻结模块 | 均匀码本、默认网络初始化、路嵌入训练 | 相同；路嵌入源SHA固定 | 否 |
| reconstruction/VQ loss | percent+dxy+四层累计RQ | 相同 | 否 |
| 新增loss与权重 | 无 | 无 | 否 |
| 训练数据与超参数 | 官方90%TRAIN；100epoch；512×4 | 完整TRAIN再留5%用户组验证；其余默认；uv锁/4090 | 数据验证留出与环境不同 |
| 评估对齐与指标 | 完整TEST，8分布指标 | 相同，额外报告诊断；10%匹配gate来自Notion | 只增加报告 |
