## 当前终态：独立全量核验通过

2026-11-13T22:05:54.658734UTC，完整597771条（513770/24223/59778）逐行文本、token边界及完整唯一ID均通过；耗时541.709451秒。939个源/产物文件SHA复核一致。终态SHA d73b3fa46241a5e037932ba77ca628dc690359aaefc471c73d4bd778948ef9c7；run SHA 3773db0ccfe2fb4c2c9e70f7d9e7623aeb21973c24e802305dc43188af464d0f。真实verifier已退出，原日志保留。只证明语料工程完整，没有LLM/H2结果；下方为历史记录。

## Producer completed; independent verification running (2026-11-14 05:58 +08)

All597771 rows produced across513770/24223/59778. Verified593 output files and340 source fingerprints plus code fingerprints,1.602s; immutable run SHA3773db0ccfe2fb4c2c9e70f7d9e7623aeb21973c24e802305dc43188af464d0f. This artifact check does not replace independent row/text/token verification. Existing CPU queue automatically started verifier uv731293/worker731296; actual argv confirmed. Board record remains running until that terminal check passes, no SFT yet. TRAIN mean prefix135.449592, target exactly2, max context373; matching failures2868/133/321 retained. Not destination accuracy or H2. Report: `reports/stage2_porto_destination_corpus_producer_check.json`.

# stage2_porto_e3a_destination_full_corpus_seed42_attempt1

状态 running；CPU任务队列自动于 2026-11-14 05:48:16 +08 启动，uv723918/worker723921 已以真实 argv 和产物核验。05:51 快照 TRAIN246784/513770，整项尚未完成。完整 Porto TRAIN/VAL/TEST=513770/24223/59778，单 seed42；这是数据转换，不是 SFT、目的地准确率或 H2 结论。

生产 Git `d41ce9785a417533b80306d4cfecff887fd5032a`；语料构建实现 `7f7b2ea15339d891be35b246f31091358b521503`，新CPU队列实现 `7b04ff76e96d5d16bc141e87092b3b1ecb824b76`。前缀来源 `stage2_porto_e3a_prefix80_full_encoding_seed42_attempt1` 已完整597771条，终态run SHA `d8a74fa2cc366f3d90be907324ab2d3856da8e06398c73525b87ba1f2d6ae5aa`。293个JSONL chunk/16来源 SHA 认证，3322条匹配失败保留。

本次只构建 E3-a destination：从仅前80%原始GPS独立匹配/真实编码的输入先构造prompt，然后按trip ID查询独立目标road。不能读取原给定完整路线描述，不把终点GPS/未来道路放进输入。目标是单个road token加EOS；失败前缀仍有合法目标，全部保留。共用词表，不加载LLM/RQ权重、不执行encoder/decoder、无训练或loss；保存未来SFT的明确answer监督边界。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.stage2_task_corpus --city porto --variant E3-a --task destination --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3a_prefix80_full_encoding_seed42_attempt1 --model /workspace/guozuyu/htp_models/Qwen3-1.7B --labels /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_destination/stage2_porto_full_destination_labels_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3a_destination_full_corpus_seed42_attempt1
```

输出 `artifacts/stage2_tasks/stage2_porto_e3a_destination_full_corpus_seed42_attempt1`；日志 `artifacts/queues/stage2_porto_e3a_destination_full_corpus_seed42_attempt1/worker.log`。真实prompt/answer/IDs和Parquet只留4090s。完成后同CPU队列会逐行独立核验全部三split，再做CPU SFT预检；新remaining_sft队列在本组预检和空闲GPU条件满足后才运行真实工程检查/独立全量SFT。没有缩减正式数据。

当前解析配置：

```json
{
  "experiment_id": "stage2_porto_e3a_destination_full_corpus_seed42_attempt1",
  "kind": "stage2_full_task_corpus",
  "status": "running",
  "city": "porto",
  "variant": "E3-a",
  "task": "destination",
  "seed": 42,
  "device": "cpu",
  "gpu_hours": 0,
  "git_revision": "d41ce9785a417533b80306d4cfecff887fd5032a",
  "started_utc": "2026-11-13T21:48:21.567742+00:00",
  "command": [
    "uv",
    "run",
    "--frozen",
    "python",
    "-m",
    "htp_reproduction.stage2_task_corpus",
    "--city",
    "porto",
    "--variant",
    "E3-a",
    "--task",
    "destination",
    "--encoded",
    "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3a_prefix80_full_encoding_seed42_attempt1",
    "--model",
    "/workspace/guozuyu/htp_models/Qwen3-1.7B",
    "--labels",
    "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_destination/stage2_porto_full_destination_labels_seed42_attempt1",
    "--output",
    "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3a_destination_full_corpus_seed42_attempt1"
  ],
  "counts": {
    "train": 513770,
    "validation": 24223,
    "test": 59778
  },
  "num_roads": 10537,
  "source_corpus": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/corpus/htp_porto_full_corpus_seed42",
  "encoded_artifact": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3a_prefix80_full_encoding_seed42_attempt1",
  "tokenizer_base": "/workspace/guozuyu/htp_models/Qwen3-1.7B",
  "context_capacity": 40960,
  "vocabulary": {
    "base_size": 151669,
    "added_token_count": 11058,
    "vocabulary_size": 162727,
    "legacy_added_tokens": 11029,
    "shared_extension_tokens": 29,
    "first_added_id": 151669,
    "last_added_id": 162726,
    "all_symbols_atomic": true
  },
  "batch_size": 1024,
  "training": "None; tokenizer-only CPU preparation, no optimizer or LLM weights",
  "view": "prefix80",
  "loss_boundary": "Mask complete assistant prefix; supervise only actual answer+EOS. Right padding added later by TaskCollator.",
  "target_access": "Independent road ID only; no endpoint coordinates in prompt/token examples",
  "decoder": "Not executed",
  "snapshot_note": "Running data preparation snapshot; no completed task verification, full SFT, or H2 claim"
}
```

下方为共用语料协议；本次未运行 given_route 或其他 variant。

# E3 完整生成/目的地任务语料

此步骤准备阶段二 E3-a/b/c 的同一 LLM 接口，不是重新执行独立 HTP 复现，也不是 SFT/生成/质量结论。每城、每variant、每task 使用独立ID与输出，不合并研究任务。两类task为 given_route（给定路线生成）与 destination（prefix80目的地预测）；OD生成与完整七任务混合另行实现，不将这两项说成完整阶段四。

## 来源、数据与防泄露

完整冻结三分区：Chengdu516534/26058/60288，Porto513770/24223/59778；一行对应一个trip，单seed42，不抽样/筛选/重划分。验证trip ID、原source/config/分区与输入artifact全部SHA。旧分区中可能共享道路或部分用户的局限保留，不宣称额外的道路/车辆/时间隔离。

given_route 的 E3-a 直接读已经完成且认证的真实原始 corpus `answer`，不重新运行RQ编码器、不用零码。b/c 必须读各自最终100epoch模型导出的 complete full_native encoded artifact；逐chunk验证SHA、ID、实际codes与串行化文本、point support，并将每行输出路线与原官方条件中的完整路线逐ID核对。不得错配别的模型、城市、split、视图或伪造文本。三split均需full unique completed；导出不完整不能进入语料。

given_route 三组共享完全相同的官方条件字节（真实给定路线、路名、出发时刻、期望时长、静态路长、采样cadence），只有统一system和最终任务请求相对旧HTP改变。这些是此生成设定的公共条件；不能移植为目的地任务的输入。E3-a答案保留原长度类别/tuple envelope/逗号语法，b/c答案为真实交错road/code/count-or-duration串；不把同时存在的额外路段/分段/时长token成本藏起来。

destination 完全不读官方desc/frame。先仅从已独立重匹配/重新编码的prefix80构造每条prompt，再按trip ID查询独立全量标签artifact中的目标road ID并构造单road-token答案。坐标终点数组只用于标签来源认证，不进入prompt、input IDs或输出parquet。前缀模型输入是原始前floor(4N/5)点（至少1点）经重新匹配/编码的真实码；a前缀route+旧格式，b/c交错格式。匹配失败的共用match_failed marker保留完整trip分母；不能用标签或未来字段修复/填补输入。目标继承原匹配噪声，不宣称独立道路真值。

## 表示、LLM边界与序列化

复用实际本地Qwen3-1.7B tokenizer，三个组同一有序词表：原始HTP所有special与静态road IDs后追加29符号。每个符号单独/相邻均认证为原子token，原ID顺序保持；后续embedding初始化/训练仍待单独执行。这里不加载RQ/LLM权重，不初始化embedding、不拟合参数、不使用优化器/LR/epochs/loss；训练参数均不适用。没有encoder/downsampling或GPS解码forward。

读取的编码仍是对应E3模型结果：a原全局stride2×3；b路段边界内≤8原始点，c每非空道路occurrence一个tuple；b/c原权重块内卷积+块间因果，c池化块内latents；四层RQ32/64/128/256、dim64；空road保留，无码；b n1..8，c既定log1p秒时长16桶。经原固定MBR归一化的GPS和秒时间仅存在上游编码过程，本步骤不再次处理坐标/重采样/时间对齐。细节decoder未执行，未生成点数/时间锚点/GPS。

固定system/user/assistant模板和空THINK后接answer+EOS。每1024行分别批量编码prefix、answer+EOS和完整串，要求完整串IDs逐值等于两段拼接；不通过就失败。用户文本出现THINK不改变监督边界。保存 `input_ids`、`prefix_tokens`、`target_tokens`；SFT adapter 构造 `labels=[-100]*prefix_tokens + input_ids[prefix_tokens:]`，attention全1，后续TaskCollator统一右padding，pad attention0、label-100，EOS仍被监督。

每条完整例子的context上限读自本地base config `max_position_embeddings`，不依据TEST分布调参；超限明确失败并保留attempt，不静默截断或丢样本。原始prompt/answer/token IDs只留远端。VAL/TEST语料可提前做确定性格式转换但禁止混入训练或据其结果改变模型/分区/阈值。

## 产物与验证

每split按输入次序逐chunk写不可覆盖的zstd parquet（traj_id、prompt、answer、input_ids、prefix_tokens、target_tokens、match_status）。每行真正的code来自认证artifact，不使用成本审计中的占位码。E3-a完整旧语料无需等新tokenizer；其新的共享接口parquet是转换结果，不是新的RQ复现。

最终验证每个原split完整唯一ID，所有输入source/base文件/代码指纹不变；保存tokenizer、词表、逐split完整分母/匹配状态、实际prefix/target/context的mean/min/max/p50/p90/p95/p99、输出SHA与耗时。状态只代表数据转换；没有LLM训练、生成时间、预测指标或H2结论，actual_budget_matched=false。相同max_new_tokens/padding不等于实际预算匹配。完成/失败按唯一ID进入新看板，与模型训练/真实生成/正式假设判定区分。

| 方法组成 | 对照/原来 | 本次任务语料 | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 冻结trip | 每task每trip一行，完整三split | 否 |
| 视图构造与覆盖范围 | 完整native或prefix80 | 直接读认证对应视图编码，不裁完整码 | 无新增视图 |
| 输入特征与单位 | 上游lon/lat、秒、road | 本步骤仅文本与实际离散码；无坐标输入 | 非模型forward |
| encoder/downsampling | 对应a/b/c已训练encoder | 未执行encoder，认证最终产物 | 不适用 |
| token 时间/空间支持 | a约8点，b路内≤8点，c道路occurrence | 与对应上游编码相同 | 否 |
| quantizer/codebook | 四层RQ32/64/128/256、dim64 | 真实已有code，不拟合/重编码 | 否 |
| decoder 与输出时间锚点 | 对应decoder | 未执行解码 | 不适用 |
| 初始化与冻结模块 | 原Qwen tokenizer | 共享有序词表；未加载LLM权重 | 不适用 |
| reconstruction/VQ loss | 上游训练 | 此次无loss | 不适用 |
| 新增 loss 与权重 | 无 | 无；只保存将来CE监督边界 | 否 |
| 训练数据与超参数 | 未来完整TRAIN单seed42 | CPU转换batch1024，0训练epoch/步/GPU | 非训练 |
| 评估对齐与指标 | 冻结trip ID | 完整覆盖、实际token计数与来源认证 | 工程准备 |

## 命令

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
uv run --frozen python -m htp_reproduction.stage2_task_corpus \
  --city CITY --variant VARIANT --task given_route \
  --model /workspace/guozuyu/htp_models/Qwen3-1.7B \
  --output INDEPENDENT_ATTEMPT
```

b/c另给 `--encoded COMPLETED_FULL_NATIVE_EXPORT`。destination改 `--task destination --encoded COMPLETED_PREFIX_EXPORT --labels COMPLETED_INDEPENDENT_LABELS`。所有运行先Git提交，真实命令/配置/source SHA/seed/输出/状态与完整方法保存远端及Notion，小报告镜像本地。失败输出保留，新Git和独立attempt重试。

