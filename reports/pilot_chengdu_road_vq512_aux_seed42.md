# pilot_chengdu_road_vq512_aux_seed42

状态：completed。健康门槛：True。单种子pilot，非正式生成指标。

Git: 9dd6f33f2218d86d46a54b14f46244a78599ebf4

Cache SHA256: a096ee9ddc84842c6ad358ca9195367db92736dca845cde849af6aec88242d0c

Command:

```bash
cd /workspace/guozuyu/HTP-hierarchical-tokenizer
CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.train --config configs/pilot_chengdu_road_vq512_aux.json
```

Output: artifacts/pilot/chengdu_road_vq512_aux_seed42

完整解析配置和指标：

```json
{
  "run": {
    "experiment_id": "pilot_chengdu_road_vq512_aux_seed42",
    "kind": "pilot_quantizer",
    "city": "chengdu",
    "mode": "road",
    "quantizer_init": "train_kmeans",
    "block_position": false,
    "seed": 42,
    "cache": "artifacts/data/chengdu/cache.pkl",
    "output": "artifacts/pilot/chengdu_road_vq512_aux_seed42",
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
    "quantizer_type": "vq",
    "codebook_size": 512,
    "git_revision": "9dd6f33f2218d86d46a54b14f46244a78599ebf4",
    "cache_sha256": "a096ee9ddc84842c6ad358ca9195367db92736dca845cde849af6aec88242d0c",
    "prior_sha256": null,
    "cuda_visible_devices": "5",
    "torch_version": "2.12.1+cu130",
    "deterministic_algorithms": false,
    "status": "completed",
    "elapsed_seconds": 121.03189093619585
  },
  "metrics": {
    "gps_rmse_m": 93.02405091556452,
    "along_road_rmse_m": 93.05117228443594,
    "offset_rmse_m": 13.251094818115234,
    "loss": 0.18160451319999993,
    "points": 14125,
    "blocks": 4938,
    "fraction_out_of_range": 0.003964601769911504,
    "codebooks": [
      {
        "layer": 1,
        "size": 512,
        "used": 17,
        "utilization": 0.033203125,
        "perplexity": 7.056463883621888,
        "max_share": 0.3359659781287971
      }
    ],
    "unique_tuples": 17,
    "quantizer_type": "vq",
    "pattern_tokens_per_block": 1,
    "pattern_vocab_size": 512,
    "pattern_capacity_bits_per_block": 9.0,
    "quantizer_trainable_parameters": 32768,
    "trainable_parameters": 13967047,
    "mean_tokens_per_trip": 95.64453125,
    "mean_blocks_per_trip": 19.2890625,
    "duration_mae_seconds": 4.061154435491839,
    "duration_only_point_count_mae": 0.7193195625759417,
    "reconstruction_alignment": "oracle original point counts and time anchors; duration-conditioned; no LLM generation",
    "motion_auxiliary": {
      "block_mae_speed_mps_stop_fraction": [
        1.250270776796177,
        0.04372361006492624
      ],
      "trip_mae_speed_mps_stop_fraction": [
        0.5684447326348163,
        0.04236097150078422
      ],
      "aggregation": "true backward interval seconds; auxiliary targets not supplied to encoder or decoder"
    },
    "best_epoch": 5,
    "git_revision": "9dd6f33f2218d86d46a54b14f46244a78599ebf4",
    "seed": 42,
    "training_samples": 1024,
    "validation_samples": 256,
    "elapsed_seconds": 121.03132060356438,
    "peak_gpu_memory_mib": 968.96923828125
  },
  "diagnostics": {
    "diagnostic_git_revision": "8339dfaa66b19c9a37da2333e1d97cb3e11fd0e6",
    "training_git_revision": "9dd6f33f2218d86d46a54b14f46244a78599ebf4",
    "checkpoint": "artifacts/pilot/chengdu_road_vq512_aux_seed42/best.pt",
    "seed": 42,
    "split": "same fixed validation; exploratory",
    "checkpoint_sha256": "12765857805492beb725159367c27094a5d38b372fff3f1cc4792cc8350a3472",
    "cache_sha256": "a096ee9ddc84842c6ad358ca9195367db92736dca845cde849af6aec88242d0c",
    "prior_sha256": null,
    "cuda_visible_devices": "6",
    "prior_condition_held_fixed": false,
    "duration_only_prior_condition_uses_observed_timestamps": false,
    "training_added": 0,
    "feature_mode": "local_motion",
    "quantizer_type": "vq",
    "content_intervention": "fraction=.5, dx=dy=speed=0; dt and velocity-valid retained",
    "constant_gps_code_agreement_per_layer": [
      0.08525718914540299
    ],
    "constant_gps_full_tuple_agreement": 0.08525718914540299,
    "original": {
      "gps_rmse_m": 93.02405091556452,
      "along_road_rmse_m": 93.05117228443594,
      "offset_rmse_m": 13.251094818115234,
      "loss": 0.18160451319999993,
      "points": 14125,
      "blocks": 4938,
      "fraction_out_of_range": 0.003964601769911504,
      "codebooks": [
        {
          "layer": 1,
          "size": 512,
          "used": 17,
          "utilization": 0.033203125,
          "perplexity": 7.056463883621888,
          "max_share": 0.3359659781287971
        }
      ],
      "unique_tuples": 17,
      "quantizer_type": "vq",
      "pattern_tokens_per_block": 1,
      "pattern_vocab_size": 512,
      "pattern_capacity_bits_per_block": 9.0,
      "quantizer_trainable_parameters": 32768,
      "trainable_parameters": 13967047,
      "mean_tokens_per_trip": 95.64453125,
      "mean_blocks_per_trip": 19.2890625,
      "duration_mae_seconds": 4.061154435491839,
      "duration_only_point_count_mae": 0.7193195625759417,
      "reconstruction_alignment": "oracle original point counts and time anchors; duration-conditioned; no LLM generation",
      "motion_auxiliary": {
        "block_mae_speed_mps_stop_fraction": [
          1.250270776796177,
          0.04372361006492624
        ],
        "trip_mae_speed_mps_stop_fraction": [
          0.5684447326348163,
          0.04236097150078422
        ],
        "aggregation": "true backward interval seconds; auxiliary targets not supplied to encoder or decoder"
      }
    },
    "shuffled_patterns": {
      "gps_rmse_m": 104.66757587839516,
      "along_road_rmse_m": 104.69672014375715,
      "offset_rmse_m": 13.261415481567383,
      "loss": 0.28013530978932977,
      "points": 14125,
      "blocks": 4938,
      "fraction_out_of_range": 0.005097345132743363,
      "codebooks": [
        {
          "layer": 1,
          "size": 512,
          "used": 17,
          "utilization": 0.033203125,
          "perplexity": 7.056463883621888,
          "max_share": 0.3359659781287971
        }
      ],
      "unique_tuples": 17,
      "quantizer_type": "vq",
      "pattern_tokens_per_block": 1,
      "pattern_vocab_size": 512,
      "pattern_capacity_bits_per_block": 9.0,
      "quantizer_trainable_parameters": 32768,
      "trainable_parameters": 13967047,
      "mean_tokens_per_trip": 95.64453125,
      "mean_blocks_per_trip": 19.2890625,
      "duration_mae_seconds": 4.061154435491839,
      "duration_only_point_count_mae": 0.7193195625759417,
      "reconstruction_alignment": "oracle original point counts and time anchors; duration-conditioned; no LLM generation",
      "motion_auxiliary": {
        "block_mae_speed_mps_stop_fraction": [
          4.761267223057318,
          0.10300041728872514
        ],
        "trip_mae_speed_mps_stop_fraction": [
          2.584770094254054,
          0.10359130890947199
        ],
        "aggregation": "true backward interval seconds; auxiliary targets not supplied to encoder or decoder"
      }
    },
    "constant_gps": {
      "gps_rmse_m": 121.08096999503444,
      "along_road_rmse_m": 121.50930338862202,
      "offset_rmse_m": 13.266170501708984,
      "loss": 1.0085055492818356,
      "points": 14125,
      "blocks": 4938,
      "fraction_out_of_range": 0.0020530973451327434,
      "codebooks": [
        {
          "layer": 1,
          "size": 512,
          "used": 3,
          "utilization": 0.005859375,
          "perplexity": 2.0886607246808837,
          "max_share": 0.586269744835966
        }
      ],
      "unique_tuples": 3,
      "quantizer_type": "vq",
      "pattern_tokens_per_block": 1,
      "pattern_vocab_size": 512,
      "pattern_capacity_bits_per_block": 9.0,
      "quantizer_trainable_parameters": 32768,
      "trainable_parameters": 13967047,
      "mean_tokens_per_trip": 95.64453125,
      "mean_blocks_per_trip": 19.2890625,
      "duration_mae_seconds": 4.061154435491839,
      "duration_only_point_count_mae": 0.7193195625759417,
      "reconstruction_alignment": "oracle original point counts and time anchors; duration-conditioned; no LLM generation",
      "motion_auxiliary": {
        "block_mae_speed_mps_stop_fraction": [
          5.594435435414571,
          0.2673461276012697
        ],
        "trip_mae_speed_mps_stop_fraction": [
          3.8434204974328168,
          0.2549199762288481
        ],
        "aggregation": "true backward interval seconds; auxiliary targets not supplied to encoder or decoder"
      }
    },
    "duration_only": {
      "gps_rmse_m": 107.28951481684436,
      "along_road_rmse_m": 107.65257440764475,
      "offset_rmse_m": 13.271427154541016,
      "loss": 0.11771828588098288,
      "points": 14125,
      "blocks": 4938,
      "fraction_out_of_range": 0.005663716814159292,
      "codebooks": [
        {
          "layer": 1,
          "size": 512,
          "used": 17,
          "utilization": 0.033203125,
          "perplexity": 7.056463883621888,
          "max_share": 0.3359659781287971
        }
      ],
      "unique_tuples": 17,
      "quantizer_type": "vq",
      "pattern_tokens_per_block": 1,
      "pattern_vocab_size": 512,
      "pattern_capacity_bits_per_block": 9.0,
      "quantizer_trainable_parameters": 32768,
      "trainable_parameters": 13967047,
      "mean_tokens_per_trip": 95.64453125,
      "mean_blocks_per_trip": 19.2890625,
      "duration_mae_seconds": 4.061154435491839,
      "duration_only_point_count_mae": 0.7193195625759417,
      "reconstruction_alignment": "duration-code counts (clamped to 200); city cadence; linear fraction/offset interpolation onto reference timestamps solely for scoring; endpoint hold beyond generated support"
    },
    "duration_only_count_clip_fraction": 0.0,
    "gps_rmse_relative_changes": {
      "shuffled_patterns": 0.12516682350674202,
      "constant_gps": 0.30160930214634973,
      "duration_only": 0.15335242618307632
    },
    "elapsed_seconds": 18.44103292748332,
    "peak_gpu_memory_mib": 241.42333984375
  },
  "healthy": true
}
```

# 单种子新方案快速验证（2026-11-13）

用户明确跳过 HTP 复现，取消多种子；允许空闲 GPU 并行。此实验检验新的路段交错 tokenizer 的可实现性和初步率失真表现，不是完整 SFT/生成验证，不对应已通过 H2。研究主目标仍包含后续模块，但本轮先验证最小方案。

## 假设与冻结判据

- P1：整路段支持 road 相比 road8，在相同 trip 数据、5 epochs、seed 42 下减少平均序列 token 数，GPS oracle RMSE 上升不超过 5%。这里只是探索性候选筛选，不能当同 token 预算的正式 H2。
- 工程门槛：不丢点/不重复点；空路段与重复访问显式编码；token 序列完整 RQ tuple 可往返；前缀先截原始 GPS，因果上下文不读取未来块；编码器与码本梯度非零；所有 loss/gradient 有限。
- 防坍缩暂定门槛：每层验证集 perplexity ≥2，最大码占比 <0.95。失败必须报告，不通过简单平均掩盖单层坍缩。
- 正式生成八指标、理解 probe、同 token/推理预算 H2、跨城泛化本轮均未执行，不能以重构结果替代。

## 数据与切分

来源 3090s `/workspace/guozuyu/HTP/traj_data/{city}`，复制到 4090s `/workspace/guozuyu/htp_data/traj_data/{city}`；不修改源数据。仅使用官方 train_index 所属轨迹。对其 user_id 集合排序后用 NumPy default_rng(20261113) 打乱，前 ceil(5% users) 全部划为 validation；在两个不交叉的用户池中随机抽取最多 1024 / 256 条轨迹。与原草稿的随机 5% trips 不同，此处额外隔离车辆。保存原始索引、保留索引、数据哈希和 rejection reason。官方 test 只读索引以检查交叉，不读取 test GPS、标签。路网为同城共享条件，不声称 unseen-road 泛化；道路隔离评测留待后续。

样本物理单元是整条 20–200 点轨迹，batch_size=8 trips；其所有块始终属于同一个 split。没有新增采样视图、插值或噪声增强。time 与 geometry 与 opath 长度必须相同且 dt>0；非有限值、无效路段、不能单调映射到 cpath 或连续重复 cpath 歧义均拒绝。每个 observed road run 按 opath→cpath 单调映射保留访问顺序，保留没有点的 cpath occurrence 为 EMPTY（不产生码本项）。原始城市坐标保留；WGS84/GCJ02 尚未外部确认，不擅自转换。局部米制坐标采用固定城市中心的等距圆柱近似，仅用于几何投影/误差，不声称地理坐标系核验完成。

## 输入、支持与时间

- encoder 输入 `[N_nonempty_blocks, max_points_in_batch_block, 2]`，经纬度用官方 MBR min-max 归一化；零 padding 与有效长度 mask。
- road8 在每个 observed road occurrence 内从首点起不重叠切至多8点；road 保持该路段的全部观测点一块。保留首末点，不跨路段混合。
- 一个块得到一组四层 RQ tuple，不把第一层当完整 tuple。块内 native 点均作为输入、目标，不插值。
- 时间支持是点拥有的半开区间：从首点 t 到下一块首点 t；整条轨迹最后一点补城市 cadence（Porto 15s / Chengdu 10s）。单点块仍有正时长。边界在新路段第一个点到达后才能确认；部分末块必须重新编码，不能声称实时零延迟因果。
- duration 使用 geomspace(1s,3600s,17) 划16桶，左右超出时截到边缘桶；生成取几何中心。EMPTY 不占时长桶。duration-only 点数近似 round(桶中心/cadence)，至少1点；当前主重构采用真实点数/时间锚点，同时单独报告这种点数近似的 MAE，不能当完全离散 token 解码误差。

## 架构及损失

官方参考代码 `66b5f0ccb4b685d5a75729c5ae7e1e8b81b68d75` 存于 third_party/htp，只直接复用 unet.py 与 rq_quant.py。不运行 HTP 复现。

每块运行官方 Encoder：ch=64, ch_multi=[1,2,2,4], 每级2 residual/attention blocks，3次 stride2，隐藏通道64→128→128→256，dropout=.1。将有效 latent 位置均值池化为一个256向量，线性投到64。按整条轨迹的块顺序填回，加入正弦位置编码；2层 Transformer（dim64, heads4, FF256, SiLU, dropout .1）用严格上三角 attention mask 阻止读未来块；EMPTY 位置输入零向量加位置编码，作为路径位置存在，不进量化器。

官方 RQBottleneck 使用4层，K=[32,64,128,256]、dim64、欧氏最近邻、uniform(-1/K,1/K)初始化、训练时 straight-through；没有 EMA / kmeans / dead-code reset。保留原 cumulative quantization loss：Lq=mean_l[MSE(stopgrad(z),sum_{j≤l}e_j)+0.25 MSE(z,stopgrad(sum_{j≤l}e_j))]。不是另行替换的逐残差 EMA 目标。

量化向量经64→256投影，加16桶 duration embedding，再复制到 ceil(n/8) latent 位置并加正弦位置；使用官方 Decoder 和3次上采样，按原 n 的奇偶信息恢复精确点数。road ID 初始化为数据包 Node2Vec128（可训练），道路几何线性投影后均值池化，与 embedding 相加，4层 road Transformer（这里每块条件只有当前路段，长度1）；进入原 decoder cross-attention。原 percent head(64→128→1) 与 dxy head(64→256→2) 重建。

目标在给定 opath 路段的局部米制 polyline 投影：fraction=s/road_length，dxy_m 为投影点至 GPS 的二维偏移。每块 percent 目标=[首点fraction, 后续fraction差分]；dxy目标=dxy_m/30，固定尺度不拟合 test统计。总损失 L=Lpercent+Ldxy+Lq，三项权重均1；MSE 仅在有效点上计算，无一致性、语义、风格或对抗损失。GPS 解码为 clip(cumsum(percent),0,1) 沿路段插值得投影坐标，加预测 dxy_m，然后反投影回经纬度；拼接保留原点顺序。截断比例另外报告，不能用裁剪隐瞒越界。

## 初始化与训练

全部网络从头初始化；仅道路 embedding 从数据包载入且可训练。无已有 tokenizer checkpoint，无冻结模块。seed42 同时设 Python/NumPy/Torch；float32，CUDA，cuDNN benchmark=False，deterministic_algorithms=False（不承诺逐比特可复现）。AdamW lr1e-4、weight_decay=.01、gradient clip1、cosine5epochs到1e-5，无 warmup，无 early stopping。每epoch评一次固定 validation，按最低 GPS oracle RMSE 保存 best.pt（选择规则预先固定）。每配置5 epochs、1024 train、256 validation；若拒绝样本会记录实际数量，不从 test 补样。GPU耗时/峰值显存、解析配置、缓存hash、epoch日志、tokens和metrics均落盘。

## 评估

主指标原始点对齐的 GPS RMSE_m、沿路段 s RMSE_m、二维 offset RMSE_m；共同分母为有效点数。代码本健康逐层报告 used/K、perplexity和max_share，完整 tuple 报唯一数。序列 `<traj>(<seg><road_ID><a><b><c><d><dur> | <seg><road_ID><empty>)*<end>`：每个符号是词表一个token，分别统计真实 token 数与非空块数。Oracle GPS 仍需真实点数（奇偶恢复），因此完整 token-only 生成验证属于下一步，不能称已完成。当前无 probe、无采样agreement，明确 N/A。

## 方法变更表

|组成|官方 HTP 参考|road8|road|
|---|---|---|---|
|样本|整轨迹|整轨迹内路段块|同 road8|
|视图|native|native，无多视图|同 road8|
|特征/单位|MBR归一化GPS|相同encoder输入，目标偏移改米/30|同 road8|
|encoder/downsample|全轨迹3次stride2|块内相同CNN/attention + 池化 + 2层块因果context|同 road8|
|支持|约8点latent，全局感受野|路段内≤8点一个tuple|整个observed road一tuple|
|量化|4层RQ [32,64,128,256]|相同类/初始化/目标|同 road8|
|decoder/时间锚点|全路线条件、真实奇偶长度|块内原decoder，当前road条件、duration embedding，真实点数|同 road8|
|初始化/冻结|从头+Node2Vec|同样从头；无冻结|同 road8|
|重构/VQ|路线全局percent差分+dxy zscore+RQ|局部road fraction差分+dxy米/30+原RQ|同 road8|
|新增loss|无|无|无|
|训练超参|官方完整预算|本节明确的快速pilot预算|同 road8|
|评估|生成8指标|oracle重构+码本+token成本|同 road8|

因此这个 adapter 同时引入了支持、池化、因果上下文和目标坐标适配；不能把它与未运行 HTP 的差异归因于单一切分变量。road8 与 road 的直接对比才保持这些实现共同不变。

## 后续覆盖

完整方案仍需：token-only 时长解码与 LLM SFT、E5规则细切、残差韵律、量化器对照、蒸馏/弱标签、风格与细节头、路段语义ID与POI、联合任务和必要对照。先根据本轮结果定位失败，再决定下一个单种子实验；不自动启动多种子或HTP复现。


# RQ 初始化单变量诊断

首轮两组在前几个 epoch 均出现四层单码坍缩。原运行保留，不重写结果。用户要求单种子快速验证，故新增仅初始化变量的 seed42 pilot，非正式统计确认。

对照：相同 city/mode 的 uniform RQ。变量：训练前以 TRAIN latent 做 sequential residual MiniBatchKMeans 初始化。其余模型参数初始化、损失、数据split、预算、learning rate、时长与解码保持相同。

流程：模型完成随机初始化后设 eval（关闭dropout），按固定TRAIN顺序、batch8收集前4096个非空块latent（不足则用全部）；不使用validation/test。对第l层残差运行 sklearn MiniBatchKMeans(n_clusters=K_l, random_state=42+l, n_init=1, batch_size=1024, max_iter=50, reassignment_ratio=0)，将中心拷贝到码本并减去该中心后拟合下一层。收集过程独立DataLoader generator及fork_rng，保持后续训练随机顺序不被预处理改变。初始化日志记录pool大小、层数和前后量化MSE。然后所有模块继续可训练，仍5epochs；不做AE warmup、不冻结模块、不换loss、不加正则、不增加训练步数。

预先判据：各层validation perplexity≥2且max_share<.95，且GPS oracle RMSE相对同mode uniform不增加超过5%。任何一层失败即判未通过。至多先做两种mode各一次，不扫超参/seed。只支持当前小数据探索结论。

|方法组成|uniform对照|train_kmeans|变化|
|---|---|---|---|
|样本物理单元|整trip内road块|相同|否|
|视图与覆盖|native|相同|否|
|输入与单位|MBR GPS，局部fraction/dxy目标|相同|否|
|encoder/downsampling|官方块内Encoder+池化+因果context|相同|否|
|token支持|对应mode的road8或road|相同|否|
|quantizer/codebook|RQ [32,64,128,256]|相同|否|
|decoder锚点|原点数oracle|相同|否|
|初始化与冻结|code uniform(-1/K,1/K)，无冻结|码本TRAIN残差kmeans，其余相同|是，仅此项|
|重构/VQ loss|Lpercent+Ldxy+原cumulative RQ|相同|否|
|新增loss|无|无|否|
|数据超参|1024/256，5ep，seed42|相同；另加初始化CPU时间|仅初始化额外成本|
|评估|原指标与冻结健康门槛|相同|否|


# 量化前绝对块位置消融

动机：Chengdu两种切分的TRAIN-kmeans模型在恒定GPS干预下仍有>91%完整tuple不变，重构几乎不变。位置/长度可能主导，不能因为码本健康就推进语义蒸馏或联合SFT。

只改变 `block_position=false`：去掉进入块间因果Transformer之前加的sinusoidal block index。保留decoder内部point/latent位置编码、两层因果attention、路段条件、duration、数据、TRAIN-kmeans初始化、loss、seed42、1024/256和5ep预算。主要架构从头初始化流程和随机数保持一致；去掉的是无参数加法。仅对整路段road组在两城各做一次，非多seed。

探索性预定义判据：所有码本PPL>=2且max_share<.95；GPS oracle RMSE相对同城road-kmeans不恶化>5%；恒定GPS干预后重构RMSE至少恶化5%才称当前decoder确实利用了GPS相关token信息。agreement变化仅辅助，不独立证明语义。若未通过，记录失败，不扩展昂贵SFT。

方法变更表：样本物理单元、native视图与覆盖、GPS特征单位、三次stride2与池化、token支持、四层RQ、decoder目标与时间锚点、TRAIN初始化/冻结设置、重构/VQ loss、新增loss（无）、数据与全部超参、评估指标与对齐均与road-kmeans baseline相同；唯一变更是encoder/context输入的绝对块位置加法被移除。无新增训练目标。没有动作语义标签、没有多任务或生成验证。


# 冻结诊断（探索性，无新增训练）

加载各自预注册规则选出的 best.pt，使用同一固定validation，seed42。代码和checkpoint分别记录revision；不选择/更新任何模型权重、阈值或训练集。

四个arms：(1) original逐值重算；(2) shuffled_patterns用CUDA generator seed42在每个validation batch的全部非空块之间打乱完整四层RQ tuple与量化向量，road条件、duration、原点数保持原样；(3) constant_gps把有效GPS输入全部改成MBR中心[.5,.5]，保持padding、真实长度、road/slot/position、duration不变，重新编码；(4) duration_only保持原tuple与road/duration，用duration桶几何中心/city cadence四舍五入决定输出点数，clip到[1,200]，重新算三次downsample的奇偶状态，不用真实点数解码。输出fraction与offset按相对时间线性插值到原timestamp，仅用于评分；超过生成支持范围采用端点保持，全部明确记录。

指标：四arm的GPS RMSE、相对original变化；constant_gps逐层与完整tuple agreement（同一块一一比较，分母为全部非空块）；duration点数clip率。这里shuffle不仅改变运动，可能同时改变位置/序号信息；constant_gps仍保留长度和位置，不能称完全无信息。二者仅诊断依赖，不能等同语义probe。没有显著性检验和正式pass threshold，任何诊断都不能改变先前训练checkpoint选择。

方法变更表：样本/视图范围/encoder/quantizer/decoder参数/初始化与冻结/训练超参/损失相对对应训练run均不变或N/A（无训练）；只有上述明确说明的评估输入扰动、完整tuple排列或decoder目标点数发生变化。重构原生GPS依然走局部road fraction+offset反投影；无LLM生成。


# 显式局部运动输入（第二轮，2026-11-13）

研究问题：第一轮中全球归一化GPS输入对完整tuple和重构影响很弱。只替换输入表示及其必要的第一层投影，检验显式局部空间/时间特征能否使quantized表示携带可用于重构的轨迹内容。Baseline为同城road+kmeans+no_position，不是HTP复现。

## 预定义探索门槛

全部四层PPL>=2、max_share<0.95；GPS oracle RMSE相对baseline不恶化超过5%；冻结内容消融后的GPS RMSE至少恶化5%。三项均满足才称本小样本验证通过。此门槛不证明H2生成或H3语义，也不支持显著性声明。结果不佳时保留负结果，不改门槛。

## 精确输入与支持

样本仍是一条native完整trip，1024 train / 256 validation，固定车辆隔离划分。无多视图、插值、重采样或新增标签。先在完整输入前缀中逐点计算特征，再按road occurrence切分。点i的6维输入依次为：当前road投影fraction s/L；投影残差东西dx/30米；南北dy/30米；log(1+v_i)/log(31)，其中v_i=||project(GPS_i)-project(GPS_(i-1))||/(t_i-t_(i-1))，单位m/s；log(1+Δt_i)/log(31)，Δt为秒；速度有效位。首点v=Δt=valid=0，其余valid=1；Δt必须为正。速度可跨road边界，使用前一个已观测点，不使用未来点。无速度裁剪、训练统计归一化或典型速度除法，因此不是E3'残差韵律实验。投影为geometry.py固定城市原点的局部等距近似，不改数据坐标系。

batch x形状为[该批全部非空road块数, 最大块点数,6]；padding为0，真实length mask。块内三次stride2、mask池化、64维两层因果Transformer保留；绝对块位置仍关闭。Linear(2,64)换为Linear(6,64)，在原所有模块初始化后替换，fork_rng保留共同参数初始化和后续训练shuffle RNG。所有模块从头训练，road embedding沿用原Node2Vec可训练；没有加载已训checkpoint或冻结模块。

每个非空road occurrence输出四层RQ完整tuple（32/64/128/256，dim64），TRAIN-only前4096块残差kmeans初始化不变。每层code及16桶duration各占一个token，空road保持EMPTY。token支持、半开duration语义及真实点数/时间条件同第一轮。四层tuple可精确查表求和，经post和duration embedding后输入原decoder；真实road ID/geometry继续作为条件。输出首点fraction、后续fraction差分及dxdy/30；累计fraction后裁剪用于GPS反变换，loss中不裁剪。

## 目标与训练

L=MSE(pred_percent,target_percent)+MSE(pred_dxy/30,target_dxy/30)+mean_l[MSE(stop(z),cumulative_e_l)+0.25*MSE(z,stop(cumulative_e_l))]。各点重构按有效点取mean，VQ按layer/latent均值；权重均1，commitment=0.25，无新增目标、对比损失、正负样本或多视图一致性。

seed42；5 epochs；batch8整trip；AdamW lr1e-4,wd0.01；clip1；cosine epoch scheduler至1e-5；float32；CPUthreads4；GPU6/7启动前复核空闲；deterministic_algorithms=False。按validation GPS RMSE选择best epoch，正式test不读。只做一次seed，没有跨seed统计。

## 冻结评估

same 256 validation；米制GPS/along-road/offset RMSE、tuple数、逐层used/PPL/max_share、平均token和duration误差。内容消融只把有效点的fraction设0.5、dx/dy/v设0；保留Δt与valid位、length、road、duration和empty槽位。模型与checkpoint冻结，无额外训练；完整tuple agreement分母为所有非空块，同时报各层agreement。为兼容旧结果JSON，该臂仍存储在constant_gps键，但content_intervention字段明确其局部特征操作，并非重新计算全部GPS派生量。shuffle仍按seed42在batch内置换完整tuple。duration-only仍用桶中心/cadence估计点数，裁剪[1,200]，只在评分时线性插值到参考时刻。消融保持时间支持，不是语义标签干预。

## 强制方法变更表

|方法组成|Baseline|本次实验|是否变化|
|---|---|---|---|
|样本物理单元|整trip再切road occurrence|相同|否|
|视图构造与覆盖范围|native原始点，无多视图|相同|否|
|输入特征与单位|MBR归一化lon/lat两维|fraction、dxdy米制缩放、秒级速度/Δt对数、valid六维|是|
|encoder/downsampling|Linear2→64，三次stride2，64维两层因果context，无块位置|Linear6→64，其余相同|仅首投影|
|token时间/空间支持|每个非空road occurrence一个四层tuple及duration|相同|否|
|quantizer/codebook|RQ4，32/64/128/256，dim64|相同|否|
|decoder与输出时间锚点|真实road/duration及点数parity；fraction差分+dxdy|相同|否|
|初始化与冻结模块|所有模块从头可训练；Node2Vec；TRAIN残差kmeans|相同流程，新首投影重初始化；共同模块和shuffle RNG相同|必要首层变化|
|reconstruction/VQ loss|fraction/dxy MSE及累计RQ loss|相同|否|
|新增loss与权重|无|无，不适用|否|
|训练数据与超参数|1024/256，seed42，5ep，AdamW等|相同|否|
|评估对齐与指标|oracle点数；冻结GPS常量干预|主重构对齐相同；干预改为局部特征常量，保留时间列|必要干预变化|

逐run的Git、完整命令、cache SHA、配置、日志、checkpoint、结果保存于artifacts/pilot及reports/results，并同步Notion卡片。prefix map matching、duration非真实路段时间、同城道路重叠和CRS未外查等第一轮局限继续适用。


# 显式运动辅助目标：预注册与实现

动机：局部6维输入已使GPS重构依赖tuple内容，但在R+时间/长度控制后的均值线性probe中，两城速度和停车双proxy均未达到5%增量。当前重构目标可能更偏向路段位置/偏移，而不是运动。Baseline为同城road_local_motion；实验唯一新增一组物理辅助预测头和相应目标，不更改输入、切分、码本、GPS decoder或预算。

## 样本、输入和目标时间支持

整trip、native GPS、1024 train/256 validation、车辆隔离；同一已探索validation，不是独立确认。所有输入仍为fraction、dx/30、dy/30、log1p(v)/log31、log1p(Δt)/log31、valid六维。速度来自相邻GPS的米制欧氏距离/真实秒数。无多视图、重采样、weak-label监督、教师、SFT或test记录使用。

对块B的原始点索引I_B，取I_B^+={i∈I_B:i>0}。每个后向区间(t_(i−1),t_i]归于终点i所在的块。W_B=Σ_i Δt_i，vbar_B=Σ_i v_i Δt_i/W_B，stop_B=Σ_i Δt_i·1[v_i<=0.5m/s]/W_B。目标y_B=[vbar_B/15,stop_B]。首点无过去区间，权重0；仅含首点的块不参与辅助loss。每条trip所有块的W_B恰好等于原始总秒数，目标按W_B聚合可恢复trip速度/停车proxy。跨road和跨无GPS道路的观测区间整体归终点块，不是真实道路通行时间或路段拥堵标签。

辅助目标的后向区间权重W_B与原有duration token的前向半开观测支持不同。W_B和y_B不作为encoder或GPS decoder输入；只用于训练目标、辅助评估及明确标注的时间加权probe。不改变duration token、不增加token数、不把W_B隐式提供给LLM生成。

## 网络、初始化和loss

原三次stride2 CNN、mask池化、64维两层块间因果context、无绝对块位置、四层RQ（32/64/128/256，dim64）不变。新增motion_head=Linear(64,64)→SiLU→Linear(64,2)，输入完整tuple查表求和的量化向量（训练使用原straight-through路径），没有road/duration条件或连续z旁路。GPS decoder仍是post+duration→原解码器、road ID/geometry条件、首fraction与后续差分和dxdy/30回归。辅助head不参与GPS重构。

全部从头训练，无冻结模块；Node2Vec初始化和TRAIN-only前4096块残差kmeans过程相同。共同模块初始化、后续shuffle RNG保持与baseline一致。新增head在CPU fork_rng内使用seed+10000（本次10042），不扰动共同CPU/CUDA RNG。保存的checkpoint包含辅助头，旧checkpoint按默认weight0继续加载。

L_total=L_fraction_MSE+L_dxy_MSE+L_RQ+1.0·L_motion。

L_motion=mean_{B:W_B>0, j∈{speed,stop}} (head(q_B)_j−y_Bj)^2。每个有效块等权、两个目标等权；不是按W_B加权loss。速度除15m/s、停车比例无需缩放；不裁剪预测或速度。L_RQ保持原累计残差MSE及commitment0.25，原重构权重均1。无对比/一致性loss或正负样本。辅助loss的梯度经ST影响encoder，码本沿原RQ目标更新。

固定seed42、5epochs、batch8整trip、AdamW1e-4/weight_decay0.01、clip1、cosine到1e-5、float32、CPU4、deterministic_algorithms=False。仍按validation GPS RMSE选择best epoch，不能因probe好而事后换checkpoint。每城只跑weight1一次，不搜索权重或多seed。

## 预定义门槛及评估

主要门槛同时要求：(1)四层PPL>=2、max_share<0.95；(2)oracle GPS RMSE不比同城road_local_motion恶化>5%；(3)保持之前的整trip均值probe，R+T+P相对R+T的速度MAE和停车比例MAE都至少改善5%。分类macro-F1为次要指标，保留正负结果。辅助head直接预测同一物理proxy是训练目标的可读性检查，不能冒充独立语义泛化或H3证据。

同时单独报告辅助head块级MAE以及按W_B加权的trip MAE，速度乘15回m/s。冻结内容干预、完整tuple/逐层agreement、shuffle和duration-only重构按原标准执行；不能因辅助loss通过而删除这些控制。旧的目标包含原GPS派生值，内容干预只替换encoder输入，目标不变。

## 次要时间加权probe

除原均值probe外，对baseline与辅助模型都运行--pooling backward_seconds。P/Z/各层向量由mean改成Σ_B W_B q_B/Σ_B W_B。为了控制同样的时间加权路线信息，R也改成Σ_{i>0} Δt_i Node2Vec(opath_i)/ΣΔt_i，不包含权重为零的EMPTY道路；T的5个长度/时间特征不变。两种pooling的baseline R定义不同，不能把跨pooling差值完全归因为P；只能在同一pooling、同一R+T控制内比较辅助前后。

probe同样训练1024、验证256；TRAIN-only StandardScaler+Ridge(alpha10,SVD)或balanced LogisticRegression(C1,lbfgs,max_iter2000,seed42)。不改阈值、不搜索超参、不读test、不重新训练tokenizer。加权probe作为预定义次要诊断，不能事后替代均值probe的主要门槛。时间权重是真实观测时刻额外信息，不是仅凭离散token的读出。

## 12项方法差异表

|组成|Baseline road_local_motion|本实验|是否变化|
|---|---|---|---|
|样本物理单元|整trip/road occurrence|相同|否|
|视图与覆盖|native完整观测|相同，无重采样|否|
|输入特征/单位|局部6维|相同，辅助目标不输入网络|否|
|encoder/downsampling|三次stride2、因果context|相同|否|
|token支持|每非空road一个完整RQ tuple+duration|相同；另定义后向辅助目标支持|token不变，目标支持新增|
|quantizer/codebook|RQ4，32/64/128/256|相同|否|
|decoder/时间锚点|真实road/duration/点数parity|相同GPS decoder；新增tuple→2维物理head|增加辅助head|
|初始化/冻结|从头全部可训练；TRAIN-kmeans|共同初始化相同，新增head CPUseed10042|仅新头|
|reconstruction/VQ loss|原fraction/dxy/RQ|相同公式与权重|否|
|新增loss与权重|无|物理目标MSE，lambda=1.0|是|
|训练数据/超参|1024/256、seed42、5ep等|相同|否|
|评估对齐/指标|原点oracle重构、均值probe|相同主指标；加辅助MAE及配对时间加权probe|增加次要诊断|

原有CRS未外查、完整map matching未按前缀重做、同城道路共享和duration非道路真实时间等边界继续适用。每次run先提交代码，再记录完整Git、命令、实际配置、cache/源checkpoint哈希、seed、输出路径与结果。失败和未过gate均入Notion。


本记录量化器/序列/loss/初始化的实际方法以以下E-quant节覆盖历史RQ4基线描述。

# E-quant：RQ4 → 单VQ512 / FSQ512（预注册）

本轮用同城已通过主要运动proxy门槛的road_motion_aux作RQ控制（实际训练571052e，非HTP复现）。不使用未通过配对H3的relative-prior，两个新模型无prior条件，native局部6维绝对运动输入，aux lambda1。两城各VQ512/FSQ512一次seed42，1024 TRAIN/256探索validation、5ep。旧RQ checkpoint与均值probe直接复用，不重复基线训练，不开展多seed或正式生成。

## 公平口径与容量

|量化器|每非空road pattern token数|pattern词表|名义tuple容量|量化器参数|
|---|---:|---:|---:|---:|
|RQ4(32/64/128/256)|4|480|26 bit|30720|
|VQ512|1|512|9 bit|32768|
|FSQ(8×8×8)|1，三个标量打包成一个ID|512|9 bit|451（64→3→64投影）|

这是相近词表规模、不同率/容量的压缩比较；不是同26-bit容量、相同参数或相同生成推理预算比较。VQ/FSQ二者相同512容量，但瓶颈维数、损失及初始化不一样，这些都是量化方法的组成，不伪称只改一个argmin。理论bit为log2(组合容量)，不是实测熵码率；没有entropy coding。本轮不跑LLM，不宣称生成延迟/质量改善。所有seg、road、duration、pattern ID各按一个逻辑token计数，实际LLM词表尚未接入。

## 样本、支持、网络和解码

固定cache native整trip（20–200点），官方TRAIN内5%用户holdout，split_seed20261113，1024训练/256验证；原始test不进入缓存/拟合/指标。允许相同道路；不声称时间外推；既有整trip map matching未按prefix重跑。无重采样、正负视图或插值训练。

每个road occurrence的连续观测点构成非空block；无点路段用EMPTY，不产生pattern/duration。局部6维输入逐点为fraction、dx/30、dy/30（米制偏移）、log1p(v/(1m/s))/log31、log1p(Δt/1s)/log31、速度有效位；首点v/dt/valid为0。v是相邻GPS固定城市equirectangular投影米距离/真实秒，跨road用前一观测点。padding mask/变长处理与RQ一致。真实时间不作为quantizer新输入。

上游CNN ch64/[1,2,2,4]、每尺度2残差块/attention、三次stride2；mask平均池化256→64；两层64维、4头、FF256的块间因果context，无绝对块位置，输出z64。decoder、road条件与aux head和原RQ完全相同；q64经post64→256加16桶duration embedding，再按ceil(n/8)重复加decoder位置编码；原CNN decoder结合current-road Node2Vec128/geometry，预测fraction首值+差分及dxdy/30。真实原点数及三次下采样parity为oracle；地图插值时fraction clip[0,1]，加米制dxdy偏移反投影并拼接，主GPS指标逐原观测点一一对齐。

单码本序列为 `<traj><seg><road_r><vq_k或fsq_k><dur_d>…<end>`；非空block4 token，EMPTY仍3 token；RQ非空7 token。dur为原前向半开观测支持的16个[1,3600]秒对数桶，末点加Chengdu10s/Porto15s cadence；非真实road旅行时间。序列parse必须显式传匹配schema，词表越界/缺层/缺duration/坏包络一律拒绝；不能用RQ默认parser读取单码本序列。

## 精确量化、初始化和loss

**VQ512**：直接用未改upstream RQBottleneck(base512,dim64,rq_layer1,multi[1],beta.25)。欧氏最近邻，q=e[argmin||z-e||²]，训练ST=z+stopgrad(q−z)。Lq=MSE(stopgrad(z),q)+.25 MSE(z,stopgrad(q))。TRAIN前4096非空block latent做MiniBatchKMeans(K512,seed42,n_init1,batch1024,max_iter50,reassignment_ratio0)，不见validation；原RQ为相同池上的四层顺序残差kmeans。warm-start以eval latent构造，专用DataLoader generator20261113和fork_rng，不改变后续训练shuffle。

**FSQ512**：本地PyTorch适配作者官方JAX公式，source [official fsq.ipynb](https://github.com/google-research/google-research/blob/master/fsq/fsq.ipynb)，论文 [Mentzer et al., ICLR 2024](https://arxiv.org/abs/2309.15505)。设u=Linear64→3(z)，L=(8,8,8)，h=(L−1)(1−.001)/2，o=.5（偶数级数），b=tanh(u+tan(o/h))h−o。注意使用作者listing的tan，不自行替换atanh。r=round(b)，round用straight-through导数1；a=r/floor(L/2)，量化后q=Linear3→64(a)。digit=r+4，packed ID=d0+8d1+64d2，ID范围0..511；逆变换按混合进制取digit后还原a，再过同一project_out。投影含bias，全部可训练，无额外非线性、LayerNorm、白化、校准或kmeans。无学习的码向量表、无commitment/entropy loss，Lq=0。不把论文的防坍缩主张当作本数据已证实，仍实测码使用。

所有共享参数先按原RQ模型顺序构造，再在CPU fork_rng seed30042内替换量化器，保证共同模块初始权重和下一RNG抽样完全一致。FSQ新增投影/单VQ初始表使用30042；VQ表随后被TRAIN-kmeans覆盖。aux head仍CPUseed10042。所有模块从头训练、无冻结或teacher，无prior网络。

共同总损失 L=MSE有效点fraction差分+MSE有效点dxdy/30+Lq+1.0 Laux。Laux=有效block上平均的两维MSE，head Linear64→64 SiLU Linear64→2，只读q，预测后向区间按真实Δt加权的均速/15与停车比例(v<=.5m/s)。首点无过去区间权重0，无有效区间块不参与aux；各有效块等权。RQ的Lq是四个累计code和的上述codebook/commitment loss平均，VQ只有一项，FSQ零项；因此总loss数值不能直接跨量化器当质量指标。

AdamW lr1e-4/wd.01，batch8，5epochs，clip norm1，cosine到1e-5，float32，CPU4，torch deterministic_algorithms=False。seed42；best按同一validation GPS RMSE选epoch，不为probe换epoch。每个run先提交clean Git，记录cache/checkpoint/hash、配置、设备、运行时和峰值显存。

## 评估与预注册门槛

主要比较同城新模型对旧RQ+aux：GPS RMSE不恶化>5%；总逻辑token/trip下降>=20%；单码本PPL>=2且max_share<.95；均值R_T_P probe的速度MAE及停车MAE均不恶化>5%；类型macro-F1下降不超过3pp。六项全部满足才进入后续生成候选；不得以单个指标改善改变门槛。另报R_T_P对R_T的旧双proxy>=5%子门槛，不能替代相对RQ的保留门槛。报告VQ vs FSQ的同容量差值，不从单seed称显著。

probe保持R=原cache Node2Vec cpath均值128；T=log1p(点数、cpath数、总秒、Δt均值/std)5；P=非空块q64均值；Z=量化前context z64均值。FSQ Z特指64→3投影之前，不能误称其3维量化前值；P_L1=唯一完整单码向量，FSQ用反解ID后的project_out，不把三个标量伪造为三层。线性分类TRAIN StandardScaler+balanced Logistic C1/lbfgs/maxiter2000/tol1e-4/seed42，回归TRAIN StandardScaler+Ridge alpha10/SVD；同1024训练256验证，无新tokenizer训练/无GPS decode。labels为Chengdu flag、Porto call_type与后向时间加权mean speed/stop(v<=.5)，只有后两项用于tokenizer aux。保留所有R/P/R_P/R_T/R_T_P/R_T_Z/P_L层指标。

训练指标另报pattern词表、容量bit、参数数、逐层used/PPL/max_share、完整code tuple数、沿路/偏移/GPS RMSE、mean_tokens_per_trip、耗时/显存；所有量化器同原点对齐。冻结干预沿用constant content、同batch完整code置乱、duration-only重构，完整tuple在单码本即该ID；没有额外pass标准。generator评测与严格equal-token-budget SFT在后续完成，不能用oracle重构替代。

|组成|RQ4+aux基线|单VQ512|FSQ512|
|---|---|---|---|
|样本物理单元|整trip/road occurrence|相同|相同|
|视图构造覆盖|native无视图|相同|相同|
|输入特征单位|绝对local6|相同|相同|
|encoder/downsampling|CNN3次stride2+context64|相同|新增量化内部64→3投影|
|token支持|每road四个pattern token|每road一个VQ ID|每road三个标量打包一个ID|
|quantizer/codebook|RQ4 sizes32/64/128/256|单欧氏VQ512|8³固定网格，无learned码表|
|decoder/时间锚点|q64、road/duration、原点数parity|相同|以3→64投影q接相同decoder|
|初始化/冻结|共享seed42、aux10042、残差kmeans|共同权重/RNG相同；单512 kmeans|共同权重/RNG相同；投影30042；无kmeans|
|重构/VQ loss|rec+4层累计Lq均值|相同rec，Lq单项|相同rec，Lq=0|
|辅助loss权重|速度/停车lambda1|相同|相同|
|训练数据/超参|1024/256/5ep/seed42|完全相同|完全相同|
|评估对齐/指标|原GPS点、均值probe、码率|同对齐；仅1层code|同对齐；单packed ID，Z为额外投影前|

CRS外部核验、完整map matching前缀依赖、同validation多轮探索等既有局限保留。FSQ公式/索引/全部码组合、梯度与共享初始化、单码codec错误拒绝、evaluate/probe smoke必须通过后才能启动。


## 本次冻结干预的精确方法
固定256 validation、batch8、seed42，加载对应best.pt并eval，不训练任何模块。input native local6：fraction、dx/30、dy/30、log1p(v)/log31、log1p(dt)/log31、valid；源CNN三次stride2/context64及单VQ/FSQ512、decoder/aux保持。没有prior条件或多视图。
original重算；shuffle用CUDA generator seed42在每个batch的非空块之间同排列打乱完整单码ID与q64，road/duration/点数不变；constant将fraction=.5、dx=dy=speed=0，保留dt/valid/padding/长度/road/duration并重新编码；duration-only用原q与road/duration，从duration桶几何中心/cadence(Ch10s/Po15s)四舍五入并clip1..200决定点数，重新算parity解码。输出fraction/offset线性插值回原timestamp仅用于评分，区间外端点保持。
解码为fraction首值+差分累计后road米制插值，添加dxdy/30反缩放偏移并反投影GPS。original/shuffle/constant用真实原点数oracle；duration-only替换计数。GPS RMSE按同原GPS点；constant逐码层及完整tuple agreement分母为全部非空road块。单码本tuple就是一个packed ID，不虚构四层。无正式诊断pass门槛，不能替代RQ候选gate或称生成结果。
|组成|原始冻结评估|本次干预|变化|
|---|---|---|---|
|样本物理单元|256 native整trip/road块|相同|否|
|视图覆盖|完整native|无重采样|否|
|输入特征单位|local6|constant清空4列|仅该arm改变|
|encoder/downsampling|CNN3stride2/context64|同权重eval冻结|否|
|token支持|每road单完整ID|shuffle重排ID/q；其余支持不变|仅shuffle归属|
|quantizer/codebook|源VQ512或FSQ8³及投影|冻结|无训练|
|decoder/时间锚点|真实点数parity|duration-only桶秒数计数；评分用原时刻|仅该arm改变|
|初始化/冻结|已训best.pt|相同全部冻结|无新初始化|
|重构/VQ loss|只计算|不优化|无训练|
|辅助loss|只计算源aux1|不优化|无训练/无一致性loss|
|数据/超参|val256/batch8|同批次；shuffle seed42|无epoch/optimizer|
|评估对齐/指标|原GPS逐点|增加RMSE差值与逐层/完整tuple agreement|不调checkpoint或阈值|


# 数据读取口径澄清

prepare.py对原始混合train/test的Parquet执行逐batch列扫描，再按预选的official-train row indices过滤。低层batch包含test行，但它们从未进入缓存、训练、初始化、验证指标或模型选择。

早期manifest中的 `official_test_gps_read=false` 和文档“未读test GPS”过于宽泛：正确说法是“未使用official test记录参与实验”。不改历史manifest或cache，不改变哈希和实验split。新代码将字段改为 `official_test_records_used=false` 与 `parquet_batch_scan_contains_official_test_rows=true`。此文档是对早期审计记录的口径更正；不涉及重跑或改变任何结果。
