# pilot_porto_road_kmeans_no_position_seed42

状态：completed。健康门槛：False。单种子pilot，非正式生成指标。

Git: 40613bfb51272e32d651af55ab4d27eb174d9a3f

Cache SHA256: 76e6905e4289604a9cae1e6ea9391f146328374780ea61c678a806b9f9430bda

Command:

```bash
cd /workspace/guozuyu/HTP-hierarchical-tokenizer
CUDA_VISIBLE_DEVICES=7 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.train --config configs/pilot_porto_road_kmeans_no_position.json
```

Output: artifacts/pilot/porto_road_kmeans_no_position_seed42

完整解析配置和指标：

```json
{
  "run": {
    "experiment_id": "pilot_porto_road_kmeans_no_position_seed42",
    "kind": "pilot_position_ablation",
    "city": "porto",
    "mode": "road",
    "quantizer_init": "train_kmeans",
    "block_position": false,
    "seed": 42,
    "cache": "artifacts/data/porto/cache.pkl",
    "output": "artifacts/pilot/porto_road_kmeans_no_position_seed42",
    "train_size": 1024,
    "val_size": 256,
    "epochs": 5,
    "batch_size": 8,
    "learning_rate": 0.0001,
    "weight_decay": 0.01,
    "gradient_clip": 1,
    "cpu_threads": 4,
    "device": "cuda",
    "git_revision": "40613bfb51272e32d651af55ab4d27eb174d9a3f",
    "cache_sha256": "76e6905e4289604a9cae1e6ea9391f146328374780ea61c678a806b9f9430bda",
    "cuda_visible_devices": "7",
    "torch_version": "2.12.1+cu130",
    "deterministic_algorithms": false,
    "status": "completed",
    "elapsed_seconds": 119.61589478328824
  },
  "metrics": {
    "gps_rmse_m": 57.16504915414911,
    "along_road_rmse_m": 56.80030914413802,
    "offset_rmse_m": 10.136241912841797,
    "loss": 0.11614934587851167,
    "points": 11065,
    "blocks": 6321,
    "fraction_out_of_range": 0.0076818798011748755,
    "codebooks": [
      {
        "layer": 1,
        "size": 32,
        "used": 11,
        "utilization": 0.34375,
        "perplexity": 3.345791822546124,
        "max_share": 0.6536940357538364
      },
      {
        "layer": 2,
        "size": 64,
        "used": 28,
        "utilization": 0.4375,
        "perplexity": 1.954324227978495,
        "max_share": 0.8663186204714444
      },
      {
        "layer": 3,
        "size": 128,
        "used": 55,
        "utilization": 0.4296875,
        "perplexity": 5.791865624177318,
        "max_share": 0.44233507356430946
      },
      {
        "layer": 4,
        "size": 256,
        "used": 95,
        "utilization": 0.37109375,
        "perplexity": 13.789126116721489,
        "max_share": 0.4111691188103148
      }
    ],
    "unique_tuples": 583,
    "mean_tokens_per_trip": 227.24609375,
    "mean_blocks_per_trip": 24.69140625,
    "duration_mae_seconds": 3.00127423532872,
    "duration_only_point_count_mae": 0.10093339661445974,
    "reconstruction_alignment": "oracle original point counts and time anchors; duration-conditioned; no LLM generation",
    "best_epoch": 4,
    "git_revision": "40613bfb51272e32d651af55ab4d27eb174d9a3f",
    "seed": 42,
    "training_samples": 1024,
    "validation_samples": 256,
    "elapsed_seconds": 119.61536957323551,
    "peak_gpu_memory_mib": 871.69091796875
  },
  "diagnostics": {
    "diagnostic_git_revision": "40613bfb51272e32d651af55ab4d27eb174d9a3f",
    "training_git_revision": "40613bfb51272e32d651af55ab4d27eb174d9a3f",
    "checkpoint": "artifacts/pilot/porto_road_kmeans_no_position_seed42/best.pt",
    "seed": 42,
    "split": "same fixed validation; exploratory",
    "training_added": 0,
    "constant_gps_code_agreement_per_layer": [
      1.0,
      0.9944629014396457,
      0.9538047777250435,
      0.8740705584559405
    ],
    "constant_gps_full_tuple_agreement": 0.8726467331118494,
    "original": {
      "gps_rmse_m": 57.16504915414911,
      "along_road_rmse_m": 56.80030914413802,
      "offset_rmse_m": 10.136241912841797,
      "loss": 0.11614934587851167,
      "points": 11065,
      "blocks": 6321,
      "fraction_out_of_range": 0.0076818798011748755,
      "codebooks": [
        {
          "layer": 1,
          "size": 32,
          "used": 11,
          "utilization": 0.34375,
          "perplexity": 3.345791822546124,
          "max_share": 0.6536940357538364
        },
        {
          "layer": 2,
          "size": 64,
          "used": 28,
          "utilization": 0.4375,
          "perplexity": 1.954324227978495,
          "max_share": 0.8663186204714444
        },
        {
          "layer": 3,
          "size": 128,
          "used": 55,
          "utilization": 0.4296875,
          "perplexity": 5.791865624177318,
          "max_share": 0.44233507356430946
        },
        {
          "layer": 4,
          "size": 256,
          "used": 95,
          "utilization": 0.37109375,
          "perplexity": 13.789126116721489,
          "max_share": 0.4111691188103148
        }
      ],
      "unique_tuples": 583,
      "mean_tokens_per_trip": 227.24609375,
      "mean_blocks_per_trip": 24.69140625,
      "duration_mae_seconds": 3.00127423532872,
      "duration_only_point_count_mae": 0.10093339661445974,
      "reconstruction_alignment": "oracle original point counts and time anchors; duration-conditioned; no LLM generation"
    },
    "shuffled_patterns": {
      "gps_rmse_m": 62.715532576465115,
      "along_road_rmse_m": 62.41437594160603,
      "offset_rmse_m": 10.149394035339355,
      "loss": 0.11796349682845175,
      "points": 11065,
      "blocks": 6321,
      "fraction_out_of_range": 0.016177135110709444,
      "codebooks": [
        {
          "layer": 1,
          "size": 32,
          "used": 11,
          "utilization": 0.34375,
          "perplexity": 3.345791822546124,
          "max_share": 0.6536940357538364
        },
        {
          "layer": 2,
          "size": 64,
          "used": 28,
          "utilization": 0.4375,
          "perplexity": 1.954324227978495,
          "max_share": 0.8663186204714444
        },
        {
          "layer": 3,
          "size": 128,
          "used": 55,
          "utilization": 0.4296875,
          "perplexity": 5.791865624177318,
          "max_share": 0.44233507356430946
        },
        {
          "layer": 4,
          "size": 256,
          "used": 95,
          "utilization": 0.37109375,
          "perplexity": 13.789126116721489,
          "max_share": 0.4111691188103148
        }
      ],
      "unique_tuples": 583,
      "mean_tokens_per_trip": 227.24609375,
      "mean_blocks_per_trip": 24.69140625,
      "duration_mae_seconds": 3.00127423532872,
      "duration_only_point_count_mae": 0.10093339661445974,
      "reconstruction_alignment": "oracle original point counts and time anchors; duration-conditioned; no LLM generation"
    },
    "constant_gps": {
      "gps_rmse_m": 57.141414006688535,
      "along_road_rmse_m": 56.779502790446934,
      "offset_rmse_m": 10.135973930358887,
      "loss": 0.1161307143047452,
      "points": 11065,
      "blocks": 6321,
      "fraction_out_of_range": 0.007772254857659286,
      "codebooks": [
        {
          "layer": 1,
          "size": 32,
          "used": 11,
          "utilization": 0.34375,
          "perplexity": 3.345791822546124,
          "max_share": 0.6536940357538364
        },
        {
          "layer": 2,
          "size": 64,
          "used": 26,
          "utilization": 0.40625,
          "perplexity": 1.953553436177322,
          "max_share": 0.8661604176554343
        },
        {
          "layer": 3,
          "size": 128,
          "used": 55,
          "utilization": 0.4296875,
          "perplexity": 5.821725619402998,
          "max_share": 0.4337921214997627
        },
        {
          "layer": 4,
          "size": 256,
          "used": 94,
          "utilization": 0.3671875,
          "perplexity": 13.07831131758209,
          "max_share": 0.41180193007435534
        }
      ],
      "unique_tuples": 539,
      "mean_tokens_per_trip": 227.24609375,
      "mean_blocks_per_trip": 24.69140625,
      "duration_mae_seconds": 3.00127423532872,
      "duration_only_point_count_mae": 0.10093339661445974,
      "reconstruction_alignment": "oracle original point counts and time anchors; duration-conditioned; no LLM generation"
    },
    "duration_only": {
      "gps_rmse_m": 58.489455904323556,
      "along_road_rmse_m": 58.21121044486049,
      "offset_rmse_m": 10.102277755737305,
      "loss": 0.11353223980404437,
      "points": 11065,
      "blocks": 6321,
      "fraction_out_of_range": 0.005151378219611387,
      "codebooks": [
        {
          "layer": 1,
          "size": 32,
          "used": 11,
          "utilization": 0.34375,
          "perplexity": 3.345791822546124,
          "max_share": 0.6536940357538364
        },
        {
          "layer": 2,
          "size": 64,
          "used": 28,
          "utilization": 0.4375,
          "perplexity": 1.954324227978495,
          "max_share": 0.8663186204714444
        },
        {
          "layer": 3,
          "size": 128,
          "used": 55,
          "utilization": 0.4296875,
          "perplexity": 5.791865624177318,
          "max_share": 0.44233507356430946
        },
        {
          "layer": 4,
          "size": 256,
          "used": 95,
          "utilization": 0.37109375,
          "perplexity": 13.789126116721489,
          "max_share": 0.4111691188103148
        }
      ],
      "unique_tuples": 583,
      "mean_tokens_per_trip": 227.24609375,
      "mean_blocks_per_trip": 24.69140625,
      "duration_mae_seconds": 3.00127423532872,
      "duration_only_point_count_mae": 0.10093339661445974,
      "reconstruction_alignment": "duration-code counts (clamped to 200); city cadence; linear fraction/offset interpolation onto reference timestamps solely for scoring; endpoint hold beyond generated support"
    },
    "duration_only_count_clip_fraction": 0.0,
    "gps_rmse_relative_changes": {
      "shuffled_patterns": 0.09709575176518759,
      "constant_gps": -0.0004134545112843835,
      "duration_only": 0.023168120552176985
    },
    "elapsed_seconds": 17.28127870708704,
    "peak_gpu_memory_mib": 192.302734375
  },
  "healthy": false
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


# 数据读取口径澄清

prepare.py对原始混合train/test的Parquet执行逐batch列扫描，再按预选的official-train row indices过滤。低层batch包含test行，但它们从未进入缓存、训练、初始化、验证指标或模型选择。

早期manifest中的 `official_test_gps_read=false` 和文档“未读test GPS”过于宽泛：正确说法是“未使用official test记录参与实验”。不改历史manifest或cache，不改变哈希和实验split。新代码将字段改为 `official_test_records_used=false` 与 `parquet_batch_scan_contains_official_test_rows=true`。此文档是对早期审计记录的口径更正；不涉及重跑或改变任何结果。
