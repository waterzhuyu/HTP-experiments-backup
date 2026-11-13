# htp_chengdu_ddp_smoke_seed42

状态：completed。Git：d1b8be74688b4dabce2618e9370f624f03ea0477。

RQ训练/工程检查记录；完整SFT、生成及表1比较尚需另行完成。

## 完整运行记录

```json
{
  "experiment_id": "htp_chengdu_ddp_smoke_seed42",
  "run": {
    "experiment_id": "htp_chengdu_ddp_smoke_seed42",
    "status": "completed",
    "city": "chengdu",
    "git_revision": "d1b8be74688b4dabce2618e9370f624f03ea0477",
    "upstream_revision": "66b5f0ccb4b685d5a75729c5ae7e1e8b81b68d75",
    "started_utc": "2026-11-13T00:39:18.008420+00:00",
    "seed": 42,
    "command": "/workspace/guozuyu/HTP-full-reproduction-20261113/src/htp_reproduction/train_stage1.py --city chengdu --exp-name htp_chengdu_ddp_smoke_seed42 --seed 42 --expected-world-size 4 --data-dir artifacts/data_v2 --smoke-steps 2",
    "cuda_visible_devices": "4,5,6,7",
    "world_size": 4,
    "smoke_steps": 2,
    "scope": "engineering smoke",
    "torch_version": "2.7.1+cu126",
    "cuda_version": "12.6",
    "precision": "bf16 autocast, FP32 parameters",
    "output": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/htp_chengdu_ddp_smoke_seed42",
    "cudnn_deterministic": false,
    "cudnn_benchmark": false,
    "data_preparation": {
      "experiment_id": "full_prepare_chengdu_v2",
      "status": "completed",
      "git_revision": "c153edd91fde4b1ffa6ce37e29a252e9386998be",
      "city": "chengdu",
      "split_seed": 20261113,
      "command": "/workspace/guozuyu/HTP-full-reproduction-20261113/src/htp_reproduction/prepare.py --city chengdu --output artifacts/data_v2/chengdu --experiment-id full_prepare_chengdu_v2",
      "source": "/workspace/guozuyu/htp_data/traj_data/chengdu",
      "output": "artifacts/data_v2/chengdu",
      "started_utc": "2026-11-13T00:33:32.497822+00:00",
      "gpu_hours": 0,
      "scope": "Full official TRAIN minus 5% user groups; full official TEST. No subsampling.",
      "source_sha256": {
        "traj.parquet": "73937a301e74f74465dd69bba51f8837d64f35586dbd3459e97cc4bf4df9cd92",
        "traj_rel_info.parquet": "004bbfc41d1e5dfe6d90b616973d818c92b5877881a9618afac6dbcd9cdde714",
        "train_index.npy": "fa665ad3172973ffe9c31c4cd65cc577fd9e0d5a4373e0afc49f479018fc38e4",
        "test_index.npy": "bd626a93a0561b037b18561a68c68cf9de3fb45d83ce23ca5478850c5191c049",
        "rn/edge_info.csv": "8563096dc9d7a98599c48e95693f59f8e6b4553f7a5e213ffaef0d8dd551f39d",
        "rn/edge_graph.csv": "b72d8941e45256ea363407a60722d6ec4b28f20b1cfd43a9ec873c0976311402",
        "road_emb_128d.pt": "40ea1f4248cbb6f71ad4cb6ed3df3796820ef7226b53c0c871578b20a127e7ad",
        "z_score.json": "826ebc4875f7432beb8c09e7b261792e951465fdc992476c6d7b023ee6813714"
      },
      "parquet_engine": "pyarrow (nested-list compatibility fix; upstream fastparquet failed)",
      "counts": {
        "train": 516534,
        "validation": 26058,
        "test": 60288
      },
      "official_train_count": 542592,
      "held_out_user_count": 672,
      "users": {
        "train": 12760,
        "validation": 672,
        "test": 11894
      },
      "train_validation_user_overlap": 0,
      "train_test_user_overlap": 11292,
      "validation_fraction_of_official_train": 0.04802503538570418,
      "split_caveat": "Official TEST is trip-random and may share users/roads with TRAIN; no held-out-user/road test claim. Validation users are disjoint.",
      "road_counts": {
        "train": 29371,
        "validation": 19969,
        "test": 22885
      },
      "lengths": {
        "train": {
          "points_min": 20,
          "points_max": 200,
          "points_mean": 57.59294451091313,
          "route_min": 6,
          "route_max": 139
        },
        "validation": {
          "points_min": 20,
          "points_max": 200,
          "points_mean": 57.117046588379765,
          "route_min": 6,
          "route_max": 125
        },
        "test": {
          "points_min": 20,
          "points_max": 200,
          "points_mean": 57.64657975053078,
          "route_min": 6,
          "route_max": 129
        }
      },
      "output_sha256": {
        "processed_train_traj.pkl": "c4aaa10b652a5a3402bb4c791116aa5d5c6bbd01c0e91808f87b21bd3c81b501",
        "train_index.npy": "0b84368ea28b999a5332ab7cadccb2f75059f6484de90d6c7c8d3f900608abf0",
        "processed_validation_traj.pkl": "994b3478488f669b2a2b1b5b7006ebc85f15f50ee114c04ad850f82fff64534a",
        "validation_index.npy": "e50d909bbd7d633e863c83e1cef2720d7a8ae96a91aac0135c460a71c12fc8af",
        "processed_test_traj.pkl": "b15fd3894eb8b2cc927bf39b473b88e2debb3d2c9045921cfc886a6b0b695ca5",
        "test_index.npy": "bd626a93a0561b037b18561a68c68cf9de3fb45d83ce23ca5478850c5191c049",
        "z_score.json": "e829ce21f1325abbd40c40548642477d9b5366b54f833ba76a74b604e33c8296"
      },
      "normalization": {
        "mean_dx": 3.099768584972282e-06,
        "mean_dy": 2.4912682451276268e-05,
        "std_dx": 7.46151093906064e-05,
        "std_dy": 7.737973420323498e-05,
        "mean_percent_dist": 0.0166683812200564,
        "std_percent_dist": 0.01914363693822756
      },
      "train_validation_road_overlap": 19827,
      "train_test_road_overlap": 22620,
      "elapsed_seconds": 316.59541548229754
    },
    "resolved_config": {
      "data_dir": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/data_v2",
      "city": "chengdu",
      "save_dir": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu",
      "save_per": 1,
      "start_epoch": 0,
      "mbr": {
        "min_lon": 103.92,
        "min_lat": 30.56,
        "max_lon": 104.21,
        "max_lat": 30.79
      },
      "batch_size": 512,
      "optimizer": {
        "opt": "AdamW",
        "lr": 0.0001,
        "sched": "cos",
        "n_epochs": 1,
        "warmup_epoch": 10,
        "warmup_lr_init": 1e-06,
        "lr_min": 1e-05
      },
      "dropout": 0.1,
      "Unet": {
        "coords_in_chs": 2,
        "ch_multi": [
          1,
          2,
          2,
          4
        ],
        "hidden_chs": 64,
        "num_res_blocks": 2,
        "out_chs": 2,
        "nheads": 2,
        "tlayers": 2,
        "road_dim": 128,
        "road_layers": 4
      },
      "RQ_quant": {
        "n_codebooks": 4,
        "base_vocab_size": 256,
        "vocab_multi": [
          8,
          4,
          2,
          1
        ],
        "d_model": 64,
        "decay": 0.99,
        "beta": 0.25
      },
      "num_roads": 39503,
      "args_settings": {
        "seed": 42,
        "city": "chengdu",
        "exp_name": "htp_chengdu_ddp_smoke_seed42"
      }
    },
    "per_rank_batch": 512,
    "effective_batch": 2048,
    "resume_controls": {
      "config": {
        "data_dir": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/data_v2",
        "city": "chengdu",
        "save_dir": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu",
        "save_per": 1,
        "start_epoch": 0,
        "mbr": {
          "min_lon": 103.92,
          "min_lat": 30.56,
          "max_lon": 104.21,
          "max_lat": 30.79
        },
        "batch_size": 512,
        "optimizer": {
          "opt": "AdamW",
          "lr": 0.0001,
          "sched": "cos",
          "n_epochs": 1,
          "warmup_epoch": 10,
          "warmup_lr_init": 1e-06,
          "lr_min": 1e-05
        },
        "dropout": 0.1,
        "Unet": {
          "coords_in_chs": 2,
          "ch_multi": [
            1,
            2,
            2,
            4
          ],
          "hidden_chs": 64,
          "num_res_blocks": 2,
          "out_chs": 2,
          "nheads": 2,
          "tlayers": 2,
          "road_dim": 128,
          "road_layers": 4
        },
        "RQ_quant": {
          "n_codebooks": 4,
          "base_vocab_size": 256,
          "vocab_multi": [
            8,
            4,
            2,
            1
          ],
          "d_model": 64,
          "decay": 0.99,
          "beta": 0.25
        }
      },
      "seed": 42,
      "world_size": 4,
      "smoke_steps": 2
    },
    "source_sha256": {
      "third_party/htp/model/rqvae.py": "8fc38131aff0a1a3cba96a46374fed25754eac780b38a567d760195d43ccd057",
      "third_party/htp/model/unet.py": "b80e72332b8eb0ff4ef6e77e0f922a8cf922657399a69b990acffaaa1e32a577",
      "third_party/htp/model/rq_quant.py": "a57dac0c1b68429c507552191b887538895aa0932d5cbb46c5871cbb007db43e",
      "third_party/htp/dataloader_stage1.py": "5a408b78c7df6e7f8d09a4530a08b659dcebe610aef18a64253a889ddab49460",
      "third_party/htp/stage1_trainer.py": "dc8f3e548b72a4b537bf4d63ccd301d0772659763b451b085d8876869ec76434",
      "third_party/htp/utils.py": "76eaa111f502595259f749f3a1afe702a3f9e396333615904e80a7f1cbacf40a",
      "src/htp_reproduction/train_stage1.py": "426a70ac12042fb1c90734b7c6770ac4e433da55963ab0eb3ff8f8cd4cd4c1ef",
      "uv.lock": "7ed690a672df6ea70a8f2f0feaab620d1cc7d748f7a7580a835f81fca9ed71b2",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/data_v2/chengdu/processed_train_traj.pkl": "c4aaa10b652a5a3402bb4c791116aa5d5c6bbd01c0e91808f87b21bd3c81b501",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/data_v2/chengdu/train_index.npy": "0b84368ea28b999a5332ab7cadccb2f75059f6484de90d6c7c8d3f900608abf0",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/data_v2/chengdu/processed_validation_traj.pkl": "994b3478488f669b2a2b1b5b7006ebc85f15f50ee114c04ad850f82fff64534a",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/data_v2/chengdu/validation_index.npy": "e50d909bbd7d633e863c83e1cef2720d7a8ae96a91aac0135c460a71c12fc8af",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/data_v2/chengdu/processed_test_traj.pkl": "b15fd3894eb8b2cc927bf39b473b88e2debb3d2c9045921cfc886a6b0b695ca5",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/data_v2/chengdu/test_index.npy": "bd626a93a0561b037b18561a68c68cf9de3fb45d83ce23ca5478850c5191c049",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/data_v2/chengdu/z_score.json": "e829ce21f1325abbd40c40548642477d9b5366b54f833ba76a74b604e33c8296"
    },
    "training_dataset_rows": 4096,
    "model_parameters": 13856517,
    "completed_epochs": 1,
    "optimizer_steps": 2,
    "last_epoch": {
      "epoch": 1,
      "optimizer_steps": 2,
      "loss": 2.0519095212221146,
      "recon_loss": 2.0137068331241608,
      "quant_loss": 0.03820270160213113,
      "percent_loss": 1.0053147599101067,
      "dxy_loss": 1.0083920657634735,
      "samples_with_ddp_tail_padding": 4096,
      "epoch_seconds": 5.34629893116653,
      "lr": 1e-06
    },
    "resume_checkpoint": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/htp_chengdu_ddp_smoke_seed42/recovery/epoch_001",
    "training_seconds": 8.804694077000022,
    "peak_memory_mib_per_rank": [
      9096.921875,
      9041.892578125,
      8979.337890625,
      9966.94921875
    ],
    "encoder_max_update_from_seeded_init": 2.0265579223632812e-06,
    "first_codebook_max_update_from_seeded_init": 2.002343535423279e-06,
    "checkpoint_sha256": "fd984f0e04f1f7ec2fdbc955ae52129f567c74d8d6c34e394bd55fc42f41ec66",
    "elapsed_seconds": 21.516499802470207,
    "gpu_hours": 0.023907222002744675
  },
  "analysis_revision": "a1bcba9a3fb217655087647f528b9b0c19391f6f",
  "output": "artifacts/runs/chengdu/htp_chengdu_ddp_smoke_seed42",
  "launch": {
    "experiment_id": "htp_chengdu_ddp_smoke_seed42",
    "git_revision": "d1b8be74688b4dabce2618e9370f624f03ea0477",
    "command": "uv run --frozen accelerate launch --multi_gpu --num_processes 4 --num_machines 1 --mixed_precision bf16 --main_process_port 29671 --num_cpu_threads_per_process 4 -m htp_reproduction.train_stage1 --city chengdu --exp-name htp_chengdu_ddp_smoke_seed42 --seed 42 --expected-world-size 4 --data-dir artifacts/data_v2 --smoke-steps 2",
    "environment": {
      "CUDA_VISIBLE_DEVICES": "4,5,6,7",
      "OMP_NUM_THREADS": "4",
      "MKL_NUM_THREADS": "4",
      "TOKENIZERS_PARALLELISM": "false"
    },
    "started_utc": "2026-11-13T00:39:07.650409+00:00",
    "idle_preflight": {
      "0": [
        19044,
        100
      ],
      "1": [
        19024,
        100
      ],
      "2": [
        19028,
        100
      ],
      "3": [
        21165,
        100
      ],
      "4": [
        1,
        0
      ],
      "5": [
        1,
        0
      ],
      "6": [
        1,
        0
      ],
      "7": [
        1,
        0
      ]
    },
    "log": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/logs/htp_chengdu_ddp_smoke_seed42.log",
    "exit_code": 0,
    "elapsed_seconds": 36.35768147371709
  },
  "epochs": [
    {
      "epoch": 1,
      "optimizer_steps": 2,
      "loss": 2.0519095212221146,
      "recon_loss": 2.0137068331241608,
      "quant_loss": 0.03820270160213113,
      "percent_loss": 1.0053147599101067,
      "dxy_loss": 1.0083920657634735,
      "samples_with_ddp_tail_padding": 4096,
      "epoch_seconds": 5.34629893116653,
      "lr": 1e-06
    }
  ]
}
```

## 本run为四卡工程smoke，非全量训练结果

TRAIN按冻结顺序前4096条（512×4×2），shuffle seed42，1epoch/每rank2步。timm t_initial=1而正式配置100；本次处于warmup首epoch，实际lr1e-6。没有VAL/TEST模型评测、GPS生成或HTP数值匹配结论。检查finite loss、encoder/码本实际更新、四rank RNG与optimizer checkpoint落盘。恢复执行尚未实测。后文100epoch协议描述正式训练计划，不是本run的预算。

| 方法组成 | 正式HTP协议 | 本smoke | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 整native trip | 相同 | 否 |
| 视图构造与覆盖范围 | 无多视图 | 相同 | 否 |
| 输入特征与单位 | MBR归一化lon/lat、路线、TRAIN z-score | 相同 | 否 |
| encoder/downsampling | 官方Unet stride2三层 | 相同原始实现 | 否 |
| token时间/空间支持 | 约8点/tuple，全局感受野 | 相同 | 否 |
| quantizer/codebook | 梯度RQ32/64/128/256 | 相同 | 否 |
| decoder与输出时间锚点 | 原decoder、native点数重构 | 相同重构loss，未GPS生成 | 评估范围缩小 |
| 初始化与冻结模块 | seed42从头全训，road embedding可训 | 相同 | 否 |
| reconstruction/VQ loss | percent+dxy+累计RQ | 相同 | 否 |
| 新增loss与权重 | 无 | 无 | 否 |
| 训练数据与超参数 | 516534条100epoch，512×4 | 首4096条1epoch/2步，512×4，scheduler总期数1 | 工程预算不同 |
| 评估对齐与指标 | 全TEST最终八指标 | 仅finite/update/显存/保存一致；未执行正式评测 | 是 |

## 整体复现协议（上下文，实际执行范围以上述run配置为准）

# 全量 HTP 复现协议（运行前冻结）

用户最新指令恢复 Notion 阶段0前置；先两城完整流程，再 H1–H4。此处“全量”是全部允许 TRAIN、100 epoch RQ-VAE、2 epoch SFT、完整官方 TEST 生成，不是 1024 条 pilot。首个 seed42 是此前单种子与可选三种子策略的共同部分；是否增加 seed 尚待回复。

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
