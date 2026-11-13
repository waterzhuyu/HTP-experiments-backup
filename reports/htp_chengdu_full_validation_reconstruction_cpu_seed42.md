# htp_chengdu_full_validation_reconstruction_cpu_seed42

## 结果与判断

完整VALIDATION26058条、1488356点，CPU444.980秒、0GPU小时。全部按相同trip/native点对齐、未roundGPS，haversine米。

| 固定诊断组合 | 点均误差（米） | RMSE（米） | p95（米） |
|---|---|---|---|
| 真实percent＋真实dxy | 0.000000219 | 0.000013771 | 0 |
| 预测percent＋预测dxy | 156.370 | 252.991 | 509.566 |
| 预测percent＋真实dxy | 155.855 | 252.945 | 509.703 |
| 真实percent＋预测dxy | 5.939 | 9.130 | 17.169 |

真实目标回放最大误差0.003077米，支持原目标、单位与官方几何还原在此完整验证集上一致。在固定条件下，真dxy仍保留约155.85米误差，真percent后为5.94米，支持后续重点诊断路线进度预测。四组为耦合oracle替换，不是正交/可加分解，不能由差值推导独立因果贡献或证明新方案有效。全验证标准化percent MSE0.2121210433、dxy MSE0.6657953017，不混同逐batch训练loss。

当前只诊断原100epoch RQ，未修改模型/损失/解码，不利用TEST调参。下一步仍是原HTP完整SFT/生成/Table1及Porto，再正式H1-H4；本诊断完成不表示完整复现或假设通过。Notion：https://app.notion.com/p/417c24a261be812d99e3cc2d56822b94 。

状态：completed。Git：e02da3f39ce0145137377a1b261fb7f6ee57c328。

仅执行完整运行记录kind对应步骤；其他下游步骤仍须分别记录，不能由共享方法说明推断已完成。

## 完整运行记录

```json
{
  "experiment_id": "htp_chengdu_full_validation_reconstruction_cpu_seed42",
  "run": {
    "experiment_id": "htp_chengdu_full_validation_reconstruction_cpu_seed42",
    "kind": "official_validation_reconstruction_diagnostic",
    "status": "completed",
    "phase": "completed",
    "git_revision": "e02da3f39ce0145137377a1b261fb7f6ee57c328",
    "device": "cpu",
    "gpu_hours": 0,
    "seed": 42,
    "batch_size": 64,
    "threads": 8,
    "split": "validation",
    "output": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/diagnostics/htp_chengdu_full_validation_reconstruction_cpu_seed42",
    "environment": {
      "CUDA_VISIBLE_DEVICES": "",
      "OMP_NUM_THREADS": "8",
      "MKL_NUM_THREADS": "8"
    },
    "started_utc": "2026-11-13T07:56:51.989722+00:00",
    "command": "uv run --frozen python -m htp_reproduction.validation_reconstruction --corpus artifacts/corpus/htp_chengdu_full_corpus_seed42 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/diagnostics/htp_chengdu_full_validation_reconstruction_cpu_seed42 --experiment-id htp_chengdu_full_validation_reconstruction_cpu_seed42 --batch-size 64 --threads 8",
    "city": "chengdu",
    "corpus": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/corpus/htp_chengdu_full_corpus_seed42",
    "tokenizer_run": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/htp_chengdu_full_seed42",
    "requested_samples": 26058,
    "source_training_revision": "a1bcba9a3fb217655087647f528b9b0c19391f6f",
    "source_corpus_revision": "87ef01c1a52164f4ddbc7fc36fd86db871b5e738",
    "rq_checkpoint_sha256": "668865ae905e7012829e56ecb51101252e8745d3c08930d816d685792fe52590",
    "data_sha256": {
      "processed_validation_traj.pkl": "994b3478488f669b2a2b1b5b7006ebc85f15f50ee114c04ad850f82fff64534a",
      "validation_index.npy": "e50d909bbd7d633e863c83e1cef2720d7a8ae96a91aac0135c460a71c12fc8af",
      "z_score.json": "e829ce21f1325abbd40c40548642477d9b5366b54f833ba76a74b604e33c8296",
      "traj.parquet": "73937a301e74f74465dd69bba51f8837d64f35586dbd3459e97cc4bf4df9cd92",
      "rn/edge_info.csv": "8563096dc9d7a98599c48e95693f59f8e6b4553f7a5e213ffaef0d8dd551f39d",
      "road_emb_128d.pt": "40ea1f4248cbb6f71ad4cb6ed3df3796820ef7226b53c0c871578b20a127e7ad",
      "corpus_validation": "a63e02800f0cb02a1ea2e174632cf9a4921b4984f9fc845b46fe241ca193d858"
    },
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
    "normalization": {
      "mean_dx": 3.099768584972282e-06,
      "mean_dy": 2.4912682451276268e-05,
      "std_dx": 7.46151093906064e-05,
      "std_dy": 7.737973420323498e-05,
      "mean_percent_dist": 0.0166683812200564,
      "std_percent_dist": 0.01914363693822756
    },
    "source_sha256": {
      "src/htp_reproduction/validation_reconstruction.py": "5c7d7aee932550b592f7e944c447bc4ac992c9453f16aef595246dc0d556f8c8",
      "uv.lock": "7ed690a672df6ea70a8f2f0feaab620d1cc7d748f7a7580a835f81fca9ed71b2",
      "src/htp_reproduction/decode.py": "0f6df0c71953426d86c4cc1c150eb3257442e2f504212e2cc818b78f4fc871d7",
      "src/htp_reproduction/generation_schema.py": "237c184975162af082e3d9a5bfc57825a8fb4dea8ef69f593f2b8a1b2f5960d1",
      "src/htp_reproduction/oracle_full.py": "56a25dca05de41139876fa8924b5c14a316dc906479d95811c3e421a8f1b40e4",
      "third_party/htp/stage3_traj_generation.py": "20a3a702e667b1ca0255958af99ef9cce3ef0d827f4cc0c2878d9c469face53d"
    },
    "target_predictions_sha256": "fb3a4cb41824ecadfa4e8a8f4c16762193feb3a8d814721bf38aa4272a00218f",
    "standardized_target_errors": {
      "percent_mse": 0.21212104328102663,
      "dxy_mse": 0.6657953017480686,
      "definition": "Global valid-point MSE; dxy averages both coordinates. No padding. Not mean per-trip training batch loss."
    },
    "variants": {
      "true_percent_true_dxy": {
        "samples": 26058,
        "points": 1488356,
        "point_mean_m": 2.1909377686276221e-07,
        "point_rmse_m": 1.3771244777037875e-05,
        "point_quantiles_m": {
          "0.5": 0.0,
          "0.9": 0.0,
          "0.95": 0.0,
          "0.99": 0.0,
          "1": 0.003077220775429807
        },
        "equal_trip_mean_m": 2.1687347388299946e-07,
        "definition": "Unrounded lon/lat, paired by trip ID then native point index; haversine sphere radius6371000m. No time warping or realignment. Not longitudinal/lateral errors."
      },
      "pred_percent_pred_dxy": {
        "samples": 26058,
        "points": 1488356,
        "point_mean_m": 156.37004148320779,
        "point_rmse_m": 252.9905351832407,
        "point_quantiles_m": {
          "0.5": 93.91412322668207,
          "0.9": 356.857546733591,
          "0.95": 509.56588767187935,
          "0.99": 974.1097739549228,
          "1": 4134.434705536208
        },
        "equal_trip_mean_m": 121.23002902326589,
        "definition": "Unrounded lon/lat, paired by trip ID then native point index; haversine sphere radius6371000m. No time warping or realignment. Not longitudinal/lateral errors."
      },
      "pred_percent_true_dxy": {
        "samples": 26058,
        "points": 1488356,
        "point_mean_m": 155.85466772346624,
        "point_rmse_m": 252.94460457075186,
        "point_quantiles_m": {
          "0.5": 93.72238654727613,
          "0.9": 356.99923121000654,
          "0.95": 509.70254482432574,
          "0.99": 973.7810361218138,
          "1": 4131.957304633987
        },
        "equal_trip_mean_m": 120.61764495193295,
        "definition": "Unrounded lon/lat, paired by trip ID then native point index; haversine sphere radius6371000m. No time warping or realignment. Not longitudinal/lateral errors."
      },
      "true_percent_pred_dxy": {
        "samples": 26058,
        "points": 1488356,
        "point_mean_m": 5.938590895105991,
        "point_rmse_m": 9.130353408463703,
        "point_quantiles_m": {
          "0.5": 4.0834688521216265,
          "0.9": 12.483808177620002,
          "0.95": 17.168769994929157,
          "0.99": 31.47627421409679,
          "1": 403.3242011178052
        },
        "equal_trip_mean_m": 6.051136585312189,
        "definition": "Unrounded lon/lat, paired by trip ID then native point index; haversine sphere radius6371000m. No time warping or realignment. Not longitudinal/lateral errors."
      }
    },
    "conclusion": "FullVAL frozen-model diagnostic only. True-target substitutions are oracle counterfactuals, not a new predictor or independent longitudinal/lateral decomposition. No training, TEST tuning, LLM generation, Table1 gate or H1-H4 conclusion.",
    "elapsed_seconds": 444.9802315123379
  },
  "analysis_revision": "e02da3f39ce0145137377a1b261fb7f6ee57c328",
  "output": "artifacts/diagnostics/htp_chengdu_full_validation_reconstruction_cpu_seed42",
  "launch": {
    "experiment_id": "htp_chengdu_full_validation_reconstruction_cpu_seed42",
    "git_revision": "e02da3f39ce0145137377a1b261fb7f6ee57c328",
    "pid": 4042409,
    "command": [
      "uv",
      "run",
      "--frozen",
      "python",
      "-m",
      "htp_reproduction.validation_reconstruction",
      "--corpus",
      "artifacts/corpus/htp_chengdu_full_corpus_seed42",
      "--output",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/diagnostics/htp_chengdu_full_validation_reconstruction_cpu_seed42",
      "--experiment-id",
      "htp_chengdu_full_validation_reconstruction_cpu_seed42",
      "--batch-size",
      "64",
      "--threads",
      "8"
    ],
    "environment": {
      "CUDA_VISIBLE_DEVICES": "",
      "OMP_NUM_THREADS": "8",
      "MKL_NUM_THREADS": "8"
    },
    "output": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/diagnostics/htp_chengdu_full_validation_reconstruction_cpu_seed42",
    "log": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/logs/htp_chengdu_full_validation_reconstruction_cpu_seed42.log",
    "started_utc": "2026-11-13T07:56:46.234234+00:00",
    "validation_tests": "7 passed in43.99s; tests/test_validation_reconstruction.py tests/test_oracle_full.py tests/test_decode.py"
  },
  "launcher_attempts": []
}
```

# 完整验证集的冻结RQ重构误差诊断

目的：在已完成100epoch的原HTP RQ上，区分官方预处理目标/几何还原与预测percent、dxy带来的GPS误差。不更新参数、不重新编码或选择checkpoint、不基于TEST调参。这是阶段0诊断，不能代替LLM生成/Table1匹配或正式H1–H4。观测数值无预先质量阈值，只对来源一致、完整覆盖、对齐与finite作工程检查。

样本为冻结完整VALIDATION中的每条native trip，Chengdu26058条；来自原TRAIN按用户组seed20261113留出的全部验证集，验证用户与TRAIN无交集。沿用源cpath/geometry及预处理percent_dist、dxy，按trip ID排序；raw分区索引、processed pickle和完整RQ corpus的ID集合必须完全一致，不取交集、不抽样。验证路线与训练可共享，本诊断不声称跨道路泛化。没有多视图、窗口、插值或时间对齐变换。

输入code来自原100epoch/seed42 RQ完整验证语料，四层梯度RQ词表32/64/128/256、每层64维；真实三bit长度类别与给定route。来源encoder三次stride2、全局注意力，约8点/tuple并非独立8点块。本次不重新运行encoder，不训练或修改码本。严格加载相同RQ checkpoint，decoder FP32/CPU/eval/no_grad、batch64、Torch8线程，seed42仅控制初始化，无优化；学习率、epoch、optimizer、loss权重与新增loss均不适用。运行JSON保存checkpoint/语料/预处理/路网/road embedding和源码SHA及完整来源架构配置。

decoder输入为四层code、码长、真实长度bits、road ID+1（0留padding）、按city MBR分别归一化的道路lon/lat几何，原road embedding与原decoder全部冻结。输出为TRAIN标准化的路线进度增量percent和dx/dy；有效点数按oracle bits/tuple数恢复，必须等于验证原生点数。decoder不接收真实GPS、timestamp或目标percent/dxy。读取真实目标仅用于后续显式oracle替换，不能称为独立预测。

目标percent_dist=diff([0]+path_percent)，无量纲；dxy是lon/lat度偏移。真实目标通过TRAIN均值/标准差标准化至与decoder输出相同空间。固定四种替换，全部相同trip/route/点索引，不寻找最佳权重：

| 诊断 | percent增量 | dxy | 含义 |
|---|---|---|---|
| true_percent_true_dxy | 真实目标 | 真实目标 | 预处理目标经官方几何函数回放的误差 |
| pred_percent_pred_dxy | 原RQ预测 | 原RQ预测 | 完整冻结RQ oracle重构 |
| pred_percent_true_dxy | 原RQ预测 | 真实目标 | 仅percent预测的反事实诊断 |
| true_percent_pred_dxy | 真实目标 | 原RQ预测 | 仅dxy预测的反事实诊断 |

四组均调用未修改vendor的同一GPS纯代码块：percent逆标准化→cumsum→abs→clip[0,0.9999999]；给定route按道路顺序连接LineString，在经纬度平面按归一化进度插值；dxy逆标准化后以度相加。道路ID由累计几何长度searchsorted获得。没有重做map matching、时间扭曲、轨迹对齐或坐标修正。仅true-target组合使用FP64标准化真实目标；模型输出保持FP32原值，其余还原按同一NumPy/Shapely实现。模型预测原始目标留远端pickle，其余大GPS数组只内存计算，不传本地/Notion。

主指标为相同trip、相同native点索引的未round经纬度haversine（R=6371000米），输出全体点mean/RMSE/p50/p90/p95/p99/max及等trip均值。四组是耦合的反事实替换，不是正交、可加的纵向/横向误差分解；不将两组差值称为独立因果贡献。另报告全验证有效点percent MSE和dxy双坐标MSE（TRAIN z-score空间，排除padding），不是batch平均训练loss。未计算官方分布指标，不运行Table1 gate，不更新H1 gate。没有时间预测：保留native点索引用于重构对齐，未执行速度或固定cadence评测。

| 方法组成 | 原HTP冻结RQ oracle | 本次诊断 | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 整条native trip | 全26058条VALIDATION | 评估split明确为VAL |
| 视图构造与覆盖 | native，无多视图 | 相同，全覆盖 | 否 |
| 输入/单位 | RQ code/长度bit/给定route | 相同，额外读取真实标准化目标作显式替换 | 部分组合oracle条件更强 |
| encoder/downsampling | 原三层stride2+全局注意力 | 已在来源corpus编码，本次不编码 | 执行范围区别 |
| token支持 | 约8点/tuple，全局感受野 | 同源 | 否 |
| quantizer/codebooks | 32/64/128/256梯度RQ | 全冻结，同checkpoint | 否 |
| decoder与GPS | 官方预测percent/dxy后还原 | 相同decoder；四组固定预测/真值替换后同一还原 | oracle反事实诊断 |
| 初始化/冻结 | 已训练100epoch checkpoint | 同一SHA，所有参数冻结 | 否 |
| reconstruction/VQ loss | 推理不优化 | 无优化，另报告事后MSE/距离 | 非训练loss |
| 新loss/权重 | 无 | 不适用 | 无 |
| 训练超参数 | 不适用 | 不适用；CPU FP32 batch64/8线程 | 硬件预算单列 |
| 评估对齐/指标 | oracle可用native点索引 | 精确trip/native点对齐，四组配对距离 | 无Table1/H1结论 |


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
