# htp_chengdu_oracle_codec_cpu_smoke_seed42

状态：completed。Git：d0073a077026a30abdba3fd4e3571216335aa500。

4条真实数据oracle重构工程检查；无LLM生成，不作HTP数值或假设成立结论。

## 完整运行记录

```json
{
  "experiment_id": "htp_chengdu_oracle_codec_cpu_smoke_seed42",
  "run": {
    "experiment_id": "htp_chengdu_oracle_codec_cpu_smoke_seed42",
    "kind": "official_oracle_codec_smoke",
    "status": "completed",
    "git_revision": "d0073a077026a30abdba3fd4e3571216335aa500",
    "corpus": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/corpus/htp_chengdu_corpus_cpu_smoke_seed42",
    "output": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/htp_chengdu_oracle_codec_cpu_smoke_seed42",
    "device": "cpu",
    "gpu_hours": 0,
    "batch_size": 4,
    "seed": 42,
    "started_utc": "2026-11-13T02:45:53.708593+00:00",
    "command": "uv run --frozen python -m htp_reproduction.oracle_smoke --corpus artifacts/corpus/htp_chengdu_corpus_cpu_smoke_seed42 --output artifacts/checks/htp_chengdu_oracle_codec_cpu_smoke_seed42 --experiment-id htp_chengdu_oracle_codec_cpu_smoke_seed42",
    "scope": "Four-row TEST oracle reconstruction engineering check from the two-update RQ smoke. No LLM, predicted length/type, full-reproduction or hypothesis claim.",
    "tokenizer_run": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/htp_chengdu_ddp_smoke_seed42",
    "city": "chengdu",
    "rq_checkpoint_sha256": "fd984f0e04f1f7ec2fdbc955ae52129f567c74d8d6c34e394bd55fc42f41ec66",
    "oracle_corpus_sha256": "57b9abf27e151d8cad7f62db4522f81b82be271170775e0ed13ef1b43cc081ac",
    "metrics": {
      "htp8": {
        "T_Dist": 0.14315587687252626,
        "S_Dist": 0.3857089912480758,
        "Radius": 0.15563906062571575,
        "G_Den": 0.7649546616354214,
        "G_Pat": 0.553191489361702,
        "R_Den": 0.803135606026566,
        "R_Pat": 0.631578947368421,
        "PR_Dist": 0.2724026805606284
      },
      "additional": {
        "pr_wasserstein_m": 5.289511218996107,
        "real_pr_mean_m": 8.726690768504698,
        "generated_pr_mean_m": 3.4378217004136746,
        "real_points": 204,
        "generated_points": 204,
        "real_samples": 4,
        "generated_samples": 4
      },
      "convention": "Exact vendor functions: GENERATED GPS rounded6 decimals; source km preserved for JSD. No pointwise or time warping.",
      "physical": {
        "speed_js_fixed": 0.27832847957284856,
        "longest_stop_js_fixed": 0.9999999980794012,
        "point_count_js_fixed": 0.0,
        "real_mean_longest_stop_seconds": 82.5,
        "generated_mean_longest_stop_seconds": 0.0,
        "generated_speed_over_60mps_fraction": 0.0,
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
    "samples": 4,
    "oracle_point_counts": [
      48,
      54,
      59,
      43
    ],
    "all_lengths_match_reference": true,
    "finite_gps": true,
    "generated_artifact_sha256": "f77315dca59cba1d04ec7e1e71ae9472ac277c5fb98940c6e76fe12c6cd98660",
    "source_sha256": {
      "third_party/htp/stage3_traj_generation.py": "20a3a702e667b1ca0255958af99ef9cce3ef0d827f4cc0c2878d9c469face53d",
      "third_party/htp/stage4_evaluation.py": "b916d0279572ee305e12a0273c24f3d20da95a751ac92b8344599011626e38b3",
      "src/htp_reproduction/decode.py": "0f6df0c71953426d86c4cc1c150eb3257442e2f504212e2cc818b78f4fc871d7",
      "src/htp_reproduction/official_metrics.py": "fce572da23bc5800f75dd4ae47f6f8938f69e4c5b0dca506303bb051013e61d2"
    },
    "conclusion": "Engineering pass only: real-data oracle tokens -> original decoder -> GPS -> metrics completed. Quality metrics are diagnostic values from an untrained smoke checkpoint, not HTP generation results.",
    "elapsed_seconds": 16.089143930003047
  },
  "analysis_revision": "d0073a077026a30abdba3fd4e3571216335aa500",
  "output": "artifacts/checks/htp_chengdu_oracle_codec_cpu_smoke_seed42",
  "launcher_attempts": []
}
```

# 四条真实数据的 oracle codec 工程检查

本run只验证“已编码的真实token→原始decoder→GPS→指标”接口。使用已完成 `htp_chengdu_corpus_cpu_smoke_seed42` 的TEST4条语料，来源为seed42、4096训练样本、2次更新的RQ smoke checkpoint，绝非正式100epoch模型。没有LLM调用、SFT或自由生成，不计算Table1 gate，不支持H1–H4或生成质量主张。原始GPS/预测坐标只留远端；JSON报告保存聚合值和长度。

每个样本是该冻结分区顺序前4条整native trip；无窗口、插值、多视图和对齐学习。将官方desc与真实answer拼接，由同一parser解析真实四层RQ tuple、真实长度bit和条件road。因此长度bit/tuple数来自GT，必须标为oracle；不能用长度匹配称为LLM正确预测。仅为工程检查，允许读取这4条TEST原始GPS计算诊断，结果不用于训练/调参。先检查checkpoint/语料SHA，所有参数冻结、CPU FP32、batch4、seed42、eval/no_grad，无优化器/epoch/新loss。encoder、64维RQ32/64/128/256、三次stride2来自此前已记录的smoke，不在本run更新。

GPS解码器本身不接收参考GPS/真实时间；其输入为上述oracle tuple/bits/route。逐项执行共享downstream方法中的原始abs(cumsum(percent))、clip、路线插值、度偏移和道路分配。输入codes的M与反序长度bit独立恢复N，要求N等于当前4条参考点数，且坐标有限、ID/顺序完全不变。时间不传解码器；补充速度按生成index×10秒、参考原生time，绝不向参考时长拉伸。训练loss不适用，全部loss权重不适用。

工程通过条件：4条全部parse/decode，无NaN，四条长度一致，原八指标与PR-W和补充物理统计均为有限数。质量数值仅诊断，2步模型的很差数值不是正式HTP性能。没有第一层agreement、probe、检索或码本利用率评测，这些在本run不适用。下一步依然是完成正式RQ100epoch→全语料→SFT2epoch→全TEST预测/解码/评估。

| 方法组成 | 正式HTP生成链 | 本oracle工程检查 | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 全官方TEST整trip | 固定4条整trip | 样本量变化 |
| 视图构造与覆盖范围 | 无多视图 | 相同 | 否 |
| 输入特征与单位 | 生成tuple/bits与route | 真实oracle tuple/bits与route | token来源变化 |
| encoder/downsampling | 正式100epoch RQ，三次stride2 | 2步smoke来源，encoder本run不调用 | checkpoint变化 |
| token时间/空间支持 | 约8点/tuple，全局感受野 | 相同结构，完整四层tuple | 否 |
| quantizer/codebook | 32/64/128/256冻结 | 同结构2步checkpoint冻结 | checkpoint变化 |
| decoder与输出时间锚点 | 预测长度，原GPS重构 | oracle长度，原GPS重构；物理统计10秒cadence | 长度为oracle |
| 初始化与冻结模块 | 正式冻结RQ/LLM | 仅冻结smoke RQ；无LLM | 来源与范围变化 |
| reconstruction/VQ loss | 推理无优化 | 无优化；不适用 | 否 |
| 新增loss与权重 | 无 | 不适用 | 否 |
| 训练数据与超参数 | 本步骤无训练，通常GPU batch512 | CPU batch4/seed42，无训练 | 设备/batch变化 |
| 评估对齐与指标 | 全TEST生成分布+Table1 gate | 同4条重构诊断、finite/长度/身份检查；无Table1 gate | 只工程验证 |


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
