# htp_porto_corpus64_fullrq_cpu_seed42

状态：completed。Git：87415f7f5b778d6816873b15a83b51865d79cf14。

仅执行完整运行记录kind对应步骤；其他下游步骤仍须分别记录，不能由共享方法说明推断已完成。

## 完整运行记录

```json
{
  "experiment_id": "htp_porto_corpus64_fullrq_cpu_seed42",
  "run": {
    "experiment_id": "htp_porto_corpus64_fullrq_cpu_seed42",
    "kind": "official_frozen_corpus_subset",
    "status": "completed",
    "git_revision": "87415f7f5b778d6816873b15a83b51865d79cf14",
    "source_corpus": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/corpus/htp_porto_full_corpus_seed42",
    "output": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/corpus/htp_porto_corpus64_fullrq_cpu_seed42",
    "smoke_rows": 64,
    "seed": 42,
    "device": "cpu",
    "gpu_hours": 0,
    "started_utc": "2026-11-13T14:25:22.633419+00:00",
    "command": "uv run --frozen python -m htp_reproduction.subset_corpus --source /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/corpus/htp_porto_full_corpus_seed42 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/corpus/htp_porto_corpus64_fullrq_cpu_seed42 --experiment-id htp_porto_corpus64_fullrq_cpu_seed42 --rows 64",
    "scope": "First sorted trip IDs per split for engineering only; copy already frozen desc/answer, no new encoding or LLM fitting.",
    "city": "porto",
    "source_run": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/htp_porto_full_seed42",
    "checkpoint_sha256": "c1102b41e71811d791dd62db45bccb237cb0c44fb7e7e5358fe951015ed4aa8f",
    "source_training_revision": "f158318273cb2add6c187bb2765ca314930c9138",
    "source_corpus_revision": "87415f7f5b778d6816873b15a83b51865d79cf14",
    "source_corpus_record_sha256": "a41434894b0cdae49cb47802a03ac27b32808d7cc41bb5ab4f7ecb7c6fd305f6",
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
        "city": "porto",
        "exp_name": "htp_porto_full_seed42",
        "seed": 42
      },
      "batch_size": 512,
      "city": "porto",
      "data_dir": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/data_v2",
      "dropout": 0.1,
      "mbr": {
        "max_lat": 41.19,
        "max_lon": -8.55,
        "min_lat": 41.13,
        "min_lon": -8.69
      },
      "num_roads": 10537,
      "optimizer": {
        "lr": 0.0001,
        "lr_min": 1e-05,
        "n_epochs": 100,
        "opt": "AdamW",
        "sched": "cos",
        "warmup_epoch": 10,
        "warmup_lr_init": 1e-06
      },
      "save_dir": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto",
      "save_per": 1,
      "start_epoch": 0
    },
    "splits": {
      "train": {
        "samples": 64,
        "parquet_sha256": "cd0b1fd7d2d098261a9491f11065f3796d6d16c79cec452089c8284f33231f2b",
        "source_parquet_sha256": "6116c386a1a65663b36200d1d19e852615534a7c0d5402e87f016712a3ee1d0e",
        "selection": "First64 sorted native tripIDs"
      },
      "validation": {
        "samples": 64,
        "parquet_sha256": "966054159cb8034009881ce99983f5e9780a3fe3808b6ea28b4422f0d9341b12",
        "source_parquet_sha256": "f605798bbe7dd8af4f2530be1efa3fe15ee87cd41c5671baea8278ad2299061a",
        "selection": "First64 sorted native tripIDs"
      },
      "test": {
        "samples": 64,
        "parquet_sha256": "a196bdc007f4be78eff72ea06b2087803bfa559a8673245df67b4462a76a1478",
        "source_parquet_sha256": "fc852d767958943d179a701f53ef83e42e692efdf5d95e061c4aea362e78a4bc",
        "selection": "First64 sorted native tripIDs"
      }
    },
    "conclusion": "Engineering corpus slice only. Full official SFT must use original complete corpus; no scientific metric or generation claim.",
    "elapsed_seconds": 3.9338072407990694
  },
  "analysis_revision": "87415f7f5b778d6816873b15a83b51865d79cf14",
  "output": "artifacts/corpus/htp_porto_corpus64_fullrq_cpu_seed42",
  "launch": {
    "git_revision": "87415f7f5b778d6816873b15a83b51865d79cf14",
    "command": [
      "uv",
      "run",
      "--frozen",
      "python",
      "-m",
      "htp_reproduction.subset_corpus",
      "--source",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/corpus/htp_porto_full_corpus_seed42",
      "--output",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/corpus/htp_porto_corpus64_fullrq_cpu_seed42",
      "--experiment-id",
      "htp_porto_corpus64_fullrq_cpu_seed42",
      "--rows",
      "64"
    ],
    "environment": {
      "CUDA_VISIBLE_DEVICES": "",
      "OMP_NUM_THREADS": "4",
      "MKL_NUM_THREADS": "4",
      "RAYON_NUM_THREADS": "4",
      "TOKENIZERS_PARALLELISM": "false"
    },
    "status": "completed",
    "started_utc": "2026-11-13T14:25:22.192147+00:00",
    "result": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/corpus/htp_porto_corpus64_fullrq_cpu_seed42/run.json",
    "log": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/logs/htp_porto_corpus64_fullrq_cpu_seed42.log",
    "exit_code": 0,
    "elapsed_seconds": 4.550045296549797
  },
  "launcher_attempts": [],
  "artifact_check": {
    "status": "passed",
    "analysis_revision": "87415f7f5b778d6816873b15a83b51865d79cf14",
    "checked_utc": "2026-11-13T15:03:49.497154+00:00",
    "full_split_populations": {
      "train": 513770,
      "validation": 24223,
      "test": 59778
    },
    "scope": "Each3split64row parquet exactly equals originalfullcorpus prefix including alltext andIDs."
  }
}
```

# 完整冻结语料的工程子集

本步骤kind为official_frozen_corpus_subset，CPU复制既有文本，不重新编码或训练。目的仅是为真实1.7B单卡内存/优化检查准备64条整native trip；正式SFT仍使用完整TRAIN，不能从工程子集生成正式结论。

来源为成功完成的official_frozen_corpus且smoke_rows0。每个TRAIN/VAL/TEST parquet先核对原run中的SHA和行数，再要求traj_id唯一且递增，取frame.iloc[:64]。desc、answer与其他列原样保留，三个分区分别选取，不混合或重新划分。TRAIN用于后续工程SFT；VAL/TEST切片不训练、选超参或评测。记录源run SHA、各完整parquet SHA及输出SHA。用户/道路重叠边界沿用原冻结分区，不据此声称TEST用户独立。

无随机抽样；seed42仅继承记录。无新视图、时间窗、点删除、插值或重对齐。样本仍为整trip，文本使用官方route、时间秒、duration、route长度、cadence及四层RQ tuple/长度bits。既有RQ encoder为三次stride2+全局注意力，latent64，codebooks32/64/128/256，约8点/tuple并非固定时间支撑。所有模型调用、初始化、训练超参、loss、GPU参数均不适用；未执行GPS解码，无重构/生成/假设指标。检查仅为样本身份、文本恒等、文件完整性。

Porto工程子集来自100epoch正式RQ的全量语料；Chengdu既有工程smoke语料来自两步RQ，两者不能合并成同一模型质量比较。来源checkpoint SHA与训练revision逐run记录。CLI的rows用于显式工程切片，计划固定64；任何失败保留输出，新尝试必须不同路径和ID。

| 方法组成 | 完整冻结语料 | 本工程切片 | 变化 |
|---|---|---|---|
| 样本物理单元 | 整native trip | 相同 | 否 |
| 视图构造与覆盖范围 | native，无多视图 | 相同 | 否 |
| 输入特征与单位 | 原官方desc/answer文本 | 原样复制 | 否 |
| encoder/downsampling | 冻结三次stride2/全局注意力 | 不调用，继承来源语义 | 不适用 |
| token时间/空间支持 | 约8点，全局感受野 | 已有tuple不变 | 否 |
| quantizer/codebook | 四层32/64/128/256 | 不调用/不更新 | 不适用 |
| decoder与输出时间锚点 | 语料无GPS解码 | 未执行GPS解码 | 否 |
| 初始化与冻结模块 | 冻结100epoch RQ | 不加载模型 | 不适用 |
| reconstruction/VQ loss | 无优化 | 无优化 | 否 |
| 新增loss与权重 | 无 | 无 | 否 |
| 训练数据与超参数 | 完整三分区，不训练 | 各前64个递增ID，不训练 | 工程样本减少 |
| 评估对齐与指标 | 全量ID/码本统计 | 原样本ID/文本/SHA核验 | 工程检查范围 |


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


## Notion 归档

https://app.notion.com/p/417c24a261be81f98a85d82c5c250aaa

2026-11-13T15:17:21.694175+00:00：按唯一实验ID去重入板；看板180条/180个唯一ID。产物复核详见本报告 artifact_check。两城正式SFT已启动；本记录不代表Table1或H1–H4完成。
