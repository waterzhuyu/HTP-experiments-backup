# htp_chengdu_full_train_context_audit

状态：completed。Git：cbdf631b8836340bfc8190678cd0d6298962543d。

全允许TRAIN文本长度审计；无模型训练/编码/生成，不把占位code用于SFT。

## 完整运行记录

```json
{
  "experiment_id": "htp_chengdu_full_train_context_audit",
  "run": {
    "experiment_id": "htp_chengdu_full_train_context_audit",
    "kind": "official_training_context_audit",
    "status": "completed",
    "git_revision": "cbdf631b8836340bfc8190678cd0d6298962543d",
    "city": "chengdu",
    "device": "cpu",
    "gpu_hours": 0,
    "output": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/htp_chengdu_full_train_context_audit",
    "data": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/data_v2/chengdu",
    "base_model": "/workspace/guozuyu/htp_models/Qwen3-1.7B",
    "started_utc": "2026-11-13T03:13:49.030279+00:00",
    "timezone": [
      "CST",
      "CST"
    ],
    "tz_env": null,
    "environment": {
      "CUDA_VISIBLE_DEVICES": "",
      "OMP_NUM_THREADS": "4",
      "MKL_NUM_THREADS": "4",
      "TOKENIZERS_PARALLELISM": "true",
      "RAYON_NUM_THREADS": "4"
    },
    "seed_policy": "No random sampling or model initialization; full frozen TRAIN, split_seed20261113.",
    "command": "uv run --frozen python -m htp_reproduction.context_audit --city chengdu --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/htp_chengdu_full_train_context_audit --experiment-id htp_chengdu_full_train_context_audit",
    "scope": "All allowed TRAIN context lengths only. Placeholder code0 values are never encoded, fitted, generated, decoded, or saved as SFT corpus.",
    "all_train_gps_time_lengths_match": true,
    "samples": 516534,
    "vocabulary_size": 191664,
    "special_tokens": 39995,
    "all_special_tokens_atomic": true,
    "train_index_sha256": "0b84368ea28b999a5332ab7cadccb2f75059f6484de90d6c7c8d3f900608abf0",
    "source_sha256": {
      "third_party/htp/stage2_main.py": "138f9158c664ef6c66b7c466156416a740a0b6a75afdab5c6f8f6575e5e15fdd",
      "third_party/htp/preprocess_stage3_data4llm.py": "a265bc0951a1268baad67191fbe22ea3196e25d44163303233d2bedc4f0114e0",
      "src/htp_reproduction/context_audit.py": "9c4f931dcd45b6d5e2bf0f1ed49a829d451f82f2cef55e146faca81206ca7153"
    },
    "base_tokenizer_files_sha256": {
      "model.safetensors.index.json": "0d660e94b165eb912669a5249dff44b83188c4777a07ddb9611fb78d91b0578d",
      "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
      "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
      "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
      "generation_config.json": "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
      "config.json": "1ddb5b89ebc90dcb417a45c213d818577e65976454d29385c8f6140771d95197"
    },
    "processed_rows": 493568,
    "context_quantiles": {
      "0": 169.0,
      "0.5": 258.0,
      "0.9": 378.0,
      "0.95": 420.0,
      "0.99": 503.0,
      "1": 765.0
    },
    "context_mean": 276.3663592328869,
    "target_mean": 65.07508895832608,
    "max_target": 204,
    "all_train_rows_audited": 516534,
    "length_array_sha256": "d96e3807707f8863ad3ea22c6439f48d6fe3a11c1720261e086fc9fbd3c646d8",
    "fp32_logits_only_gib_at_max_context": {
      "1": 0.5462130904197693,
      "2": 1.0924261808395386,
      "4": 2.184852361679077,
      "8": 4.369704723358154,
      "16": 8.739409446716309
    },
    "memory_note": "Single FP32 logits tensor only, not peak training memory. Excludes gradients, activations, model, ZeRO buffers and optimizer. Actual GPU fit must be tested.",
    "conclusion": "Full TRAIN text-length audit; exact length follows native point count and atomic special tokens, not checkpoint values. No quality or Table1/H1-H4 result.",
    "elapsed_seconds": 323.842578927055
  },
  "analysis_revision": "0769ed7b20e1df9f93df9d42f70a06d809d90073",
  "output": "artifacts/checks/htp_chengdu_full_train_context_audit",
  "launcher_attempts": []
}
```

# 全量TRAIN的SFT长度与显存下界审计

本run仅审计允许TRAIN的文本长度，不训练/调用RQ或LLM，不生成GPS，不计算Table1/H1–H4。输入为已冻结用户留出后的train_index；所有允许TRAIN均逐条处理，不抽样、不筛掉长序列。底层parquet包含其他分区，只将TRAIN位置选入审计；核对各TRAIN原始GPS点数和time长度相同。VAL/TEST不用于最长样本选择或显存策略。

三层官方stride2卷积将N依次变为ceil(N/2)，记录每层原长度mod2，最终M=ceil(N/8)。3bits对应官方t类别，M对应完整四层tuple数。为了在100epoch模型尚训练时检查长度，每个tuple临时写成a0/b0/c0/d0；只计算长度，不把这些占位code当作真实编码或导出SFT语料。加载同一Qwen tokenizer、加入全部官方特殊词，逐词验证编码恰为单个ID；因此code数值不影响文本token数。使用原始get_parquet生成相同route/名称/出发时间/真实持续秒/路程/city cadence描述；SFT聊天模板逐字对照原prepare_chat_dataset测试，包含相同system、空think、答案和im_end，不截断、不padding。每chunk2048，CPU，无随机过程，数据切分seed20261113，既不初始化模型也不拟合参数。

完整text逐条分词后保存长度均值/分位数/最大值、目标长度、总词表大小和全部特殊词atomic校验。远端context_lengths.npz保留行位置/ID与长度，最长64个TRAIN位置仅用于后续硬件压力检查；本机/Notion仅聚合数值。不存在可被SFT入口误用的placeholder parquet。推导单个FP32 logits张量大小为microbatch×max_context×vocab×4字节，分别列1/2/4/8/16；它不是总峰值显存，未包含activation、梯度、权重、ZeRO通信缓冲或optimizer，不能单凭此结果宣称某个batch必定能运行。正式默认16×4和2epoch保持，硬件适配必须另行实测并记录。

通过标准为完整TRAIN覆盖、GPS/time长度一致、每个新增词一个ID、原formatter相等与所有统计有限；这是工程审计通过，无生成质量通过阈值。初始化/冻结模块、训练optimizer/loss/epoch、token agreement/probe/检索均不适用。将来完整真实corpus产生后还应比较真实SFT长度与本审计结果，不能用占位内容训练模型。

| 方法组成 | 官方HTP SFT文本 | 本次长度审计 | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 完整native trip | 全允许TRAIN的同一trip | 否 |
| 视图构造与覆盖范围 | 原始整trip，无多视图 | 相同，不抽样 | 否 |
| 输入特征与单位 | route/时间秒/长度/cadence与四层code | 相同条件；code值临时为0 | 内容值替换仅计长度 |
| encoder/downsampling | 已训练encoder三次stride2 | 不调用encoder，只计算相同长度规则 | 执行范围变化 |
| token时间/空间支持 | 约8点/tuple，全局感受野 | 只计tuple数，无表征结论 | 仅长度 |
| quantizer/codebook | 32/64/128/256与真实codes | 不调用量化，验证四层所有词atomic | 无量化执行 |
| decoder与输出时间锚点 | 后续从预测token解码GPS | 未执行解码，无输出时间轴 | 不适用 |
| 初始化与冻结模块 | 基座+LoRA+新词训练 | 仅加载tokenizer，不初始化模型 | 不适用 |
| reconstruction/VQ loss | SFT答案CE | 无loss/梯度 | 不适用 |
| 新增loss与权重 | 无 | 不适用 | 否 |
| 训练数据与超参数 | 全TRAIN2epoch/16×4 | 同分区1次CPU长度遍历，chunk2048 | 仅审计，无训练 |
| 评估对齐与指标 | 真实文本SFT及全TEST生成 | 全TRAIN逐ID长度与显存下界，非质量指标 | 执行范围变化 |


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
