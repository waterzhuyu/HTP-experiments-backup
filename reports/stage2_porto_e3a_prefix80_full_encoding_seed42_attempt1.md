## Complete and terminal-checked 2026-11-14 05:51 +08

All597771 rows across TRAIN513770/VAL24223/TEST59778 completed. Encoded510902/24090/59457; matching failures2868/133/321 retained. Verified293 JSONL chunk SHA plus16 source/code hashes in1.345s. Full ID/code text replay delegated to task builder and independent verifier; this check authenticates producer coverage/counts, not model quality. TRAIN layer PPL29.459349/61.619357/122.289583/235.472784; all codes used. Source run SHA d8a74fa2cc366f3d90be907324ab2d3856da8e06398c73525b87ba1f2d6ae5aa. Task queue started independent destination corpus. Report: `reports/stage2_porto_encoding_terminal_check.json`.

## Phase update 2026-11-14 05:44 +08

Full TRAIN513770 and VAL24223 complete; encoded510902/24090, matching failures2868/133 retained. All 251 TRAIN and 12 VAL JSONL chunk SHA plus aggregate rows verified. Producer full ID coverage authenticated, not independently replayed. TEST continues; whole encoding experiment is still running, not an LLM or H2 result. See `reports/stage2_porto_encoding_phase_check.json`.

# stage2_porto_e3a_prefix80_full_encoding_seed42_attempt1

状态running；既有CPU编码队列自动启动，launcher679371/worker679374，真实argv和首批产物已核验。数据准备/真实编码任务，不是LLM生成或H2结论。完整Porto三分区513770/24223/59778，单seed42。失败匹配保留match_failed。

生产Git `697e36d09a30437ab763e149e94092ddda84342a`；编码实现最早提交5f351490116193a253ca85a88c13b1730947648b。原100epoch RQ checkpoint SHA `c1102b41e71811d791dd62db45bccb237cb0c44fb7e7e5358fe951015ed4aa8f`，所有模块eval冻结FP32，CPU1，未加载LLM。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.stage2_encode_run --city porto --variant E3-a --view prefix80 --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/htp_porto_full_seed42 --cpu-threads 1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3a_prefix80_full_encoding_seed42_attempt1 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_porto_prefix80_full_matching_seed42_attempt1
```

输出 `artifacts/stage2_encoded/stage2_porto_e3a_prefix80_full_encoding_seed42_attempt1`；日志 `artifacts/queues/stage2_porto_e3a_prefix80_full_encoding_seed42_attempt1/worker.log`；原始token只留4090s。独立完整实验，未复用旧prefix token。

方法与运行解析配置：

```json
{
  "experiment_id": "stage2_porto_e3a_prefix80_full_encoding_seed42_attempt1",
  "kind": "stage2_full_encoded_corpus",
  "status": "running",
  "city": "porto",
  "variant": "E3-a",
  "view": "prefix80",
  "seed": 42,
  "git_revision": "697e36d09a30437ab763e149e94092ddda84342a",
  "device": "cpu",
  "cpu_threads": 1,
  "started_utc": "2026-11-13T21:00:57.612890+00:00",
  "command": [
    "uv",
    "run",
    "--frozen",
    "python",
    "-m",
    "htp_reproduction.stage2_encode_run",
    "--city",
    "porto",
    "--variant",
    "E3-a",
    "--view",
    "prefix80",
    "--tokenizer",
    "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/htp_porto_full_seed42",
    "--cpu-threads",
    "1",
    "--output",
    "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3a_prefix80_full_encoding_seed42_attempt1",
    "--matching",
    "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_porto_prefix80_full_matching_seed42_attempt1"
  ],
  "counts": {
    "train": 513770,
    "validation": 24223,
    "test": 59778
  },
  "num_roads": 10537,
  "resolved_model_config": {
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
  "model_provenance": {
    "variant": "E3-a",
    "training_run": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/htp_porto_full_seed42",
    "git_revision": "f158318273cb2add6c187bb2765ca314930c9138",
    "checkpoint_sha256": "c1102b41e71811d791dd62db45bccb237cb0c44fb7e7e5358fe951015ed4aa8f",
    "initialization": "Reused authenticated original complete 100epoch RQ model"
  },
  "precision": "Frozen FP32, autocast disabled",
  "encoder_batch_policy": "Original order, max16 trips, full-trip attention pairs<=2000000, packed block positions<=32768",
  "encoder_inputs": "Selected normalized GPS, valid lengths, occurrence-derived block IDs only; no decoder/labels",
  "decoder": "Not executed",
  "training": "None; model entirely frozen; original Qwen tokenizer/LLM not loaded",
  "no_future_inputs": true,
  "reuse_note": "E3-a full native corpus must be reused, not rerun",
  "snapshot_note": "Running snapshot; no completed full encoding or downstream SFT claim"
}
```

本次仅E3-a prefix80；下方b/c/native分支为共用组件协议而非本次额外训练。实际progress快照在同名reports/results JSON，以实时远端run为准。当前仅已写首批真实编码，不给出终态PPL/完整覆盖或模型效果结论。下一步等三split完整结束后独立认证，构建真实destination任务语料与SFT。

# E3 最终模型认证与完整分区真实编码导出

此组件将已经完整训练的模型接入真实 LLM 语料，覆盖 E3-b/c 的 full_native 与 E3-a/b/c 的 prefix80。它不是 SFT、GPS 生成、重构评测或 H2 判断。E3-a 已完成的全 native corpus 直接复用，不重跑。保持原始完整 TRAIN/VAL/TEST 与单 seed42；没有 row-limit、pilot 或中间 epoch 模式。

## 最终模型与来源

E3-a 仍用其已认证的原始 100epoch RQ，校验完整官方 corpus / frozen split / 原 source / checkpoint SHA，严格加载原模型并全冻结。E3-b/c 必须是 `stage2_full_tokenizer_training` completed，城市/variant/seed42/100epochs/全部 TRAIN/effective2048/512×4 逻辑 rank / 预期和实际 updates 全部一致（Chengdu25300，Porto25100）。逐个验证100条 epoch 的完整唯一覆盖、updates、有限 loss 与独立 checkpoint 的 SHA；最后 `model.pt` 必须逐 tensor 等于 epoch100 training state。训练配置、TRAIN normalization、原 Node2Vec、原始 source 与实现指纹必须一致。运行中、失败、2步工程、中途 checkpoint、旧 baseline 暖启动均不能作为新模型来源。

只有本工作区已认证 SHA 的自有最终 training.pt 因 optimizer / RNG 包含 NumPy 状态，使用 weights_only=False 读取；其他 model.pt/Node2Vec 均 weights_only=True。严格加载后所有模块 eval、所有参数 requires_grad=False，FP32，autocast关闭。初始化临时模型不消耗调用方 Torch RNG；所有参数均由 checkpoint 覆盖。编码前后恢复 RQ codebook_hit 计数，实际使用频数由导出的 codes 独立统计。

## 样本、特征与编码

样本是一条冻结 trip。Chengdu TRAIN/VAL/TEST=516534/26058/60288；Porto=513770/24223/59778；每城每个 view/variant 一次性导出全部三个 split，每条恰好一行。保持原分区，不重新抽样/筛选/训练；TEST 可能与 TRAIN 共享道路或用户的既有分区局限保留，不宣称这些维度完全隔离。训练模型只来自 TRAIN，编码 VAL/TEST 不更新参数、统计或阈值。

full_native 只允许 b/c，使用已经完成的 native occurrence cache，earliest 对齐，完整原始 GPS/时间/道路出现序列；缓存全部 output SHA 在前后认证。Porto 已知歧义原样保留，不依据 VAL/TEST 选另一对齐。prefix80 必须等待匹配任务三个 split 完整 completed；每条先选原始前 floor(4N/5) 点（最少1点规则沿用已有视图组件），只用所选 GPS 重新匹配的路线/occurrence，最后开放块重新编码。完整轨迹 route、目标 road、全程时长、decoder targets 均不进入 prefix 模型。

实际 tensor 输入为 `(B,T,2)` 的原 lon/lat（degrees）按原固定城市 MBR 做 FP32 min-max，int64 有效 lengths，以及 b/c 的 int64 point→block ID；右侧 padding 有效位mask，不参与编码。时间为原字段秒值，只参与所选道路块的时长 token，不作为 encoder tensor；不插值、不改采样节律。原 `percent_dist` / dxy / road geometry / destination label 均不传入 encoder。

a 使用原全局三次 stride2 encoder，每条选中前缀 ceil(N/8) tuple，保存三次奇偶长度类别和前缀 route，用原 envelope/逗号语法串行化。b 每个 road occurrence 内按连续最多8点分块，road边界强制截断；c 每个非空 occurrence 一块。b/c 使用原权重/原 hidden/层数/注意力参数，但卷积限制在各块内、注意力在块内双向和块间因果；三次 stride2 后 c 对块内 ceil(n/8) latents 求均值，b 每块一个 latent。之后原 rq_pre_quant_linear + 四层 RQ（32/64/128/256、dim64），得到真实四层整数码。具体模型 resolved config 随 run 保存。

b/c 文本保留每个道路 occurrence（包括重复和空路段）：traj、seg、road、四层 RQ code、n1..8 或 dur0..15，最后 end。c 的输入点 i 归属入边时间区间 [t(i-1),t(i)]，首点零秒；使用既定 log1p(0..3600秒)16桶。空道路用 empty，不伪造 RQ。未执行 decoder 或 GPS 还原；本次没有时间锚点生成、oracle重构或预测指标。

匹配返回 unmatched_no_candidate / unmatched_disconnected 的条目输出同一 match_failed marker、codes=None，仍保留 trip ID、视图指纹、匹配状态与所选点数。其他错误直接失败，不能丢样本或当成缺失匹配。原 matcher 可能有误差/噪声，认证完整性不证明独立道路真值。

## 批处理、导出与诊断

依原输入顺序，原始 chunk2048条；编码 microbatch 最多16条，并约束 `B*max_selected_points²<=2,000,000`、`sum(nonempty_blocks)*max_block_points<=32,768`。注意力容量按整条所选轨迹算，不错误地只按每个短块估计；任何单条超容量直接失败，绝不丢行。此时模型全部冻结，microbatch仅影响数值执行，不存在梯度累积、优化器、学习率、epochs、loss 或 early stopping（均不适用）。CPU默认单线程；如果显式用GPU，须逐GPU锁、≤100MiB且≤1%利用率、分配前复查，不允许忙卡共跑。

每个 chunk 原子写入 JSONL，包含 trip ID、view、真实四层 codes、route、文本、块内点数/原长度类型及必要前缀匹配指纹；不保存原始 GPS 到导出文件。运行器逐条验证 ID 顺序，最终对每个冻结 split 做唯一完整集合核对，并再次检查 source 与输出 SHA。prefix 失败计数必须与原匹配任务完全一致。每层统计真实 tuple 频数、使用码数、PPL=exp(-sum(p log p))、最大码占比；匹配失败不提供码，代码分母为实际编码tuple，任务覆盖分母仍包含所有失败样本；无可用码时PPL记null，不误判为坍缩。

所有 token JSONL/大数组只留4090s。报告只同步方法、配置、命令、Git、SHA、数量、码本诊断和局限。该诊断不等于生成质量、理解收益或同预算 H2 通过。后续必须独立认证导出结果，再连接真正的 SFT、完整测试与预算比较。

| 方法组成 | 对照/原来 | 本次完整真实编码导出 | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 完整冻结trip | 全native或完整trip的所选prefix；全部三split | 前缀支持改变，身份不变 |
| 视图构造与覆盖范围 | 原完整轨迹 | prefix截前80%后独立匹配，末块重编码 | 是，防未来泄露 |
| 输入特征与单位 | lon/lat、固定MBR | 相同；仅有效所选GPS进入encoder | 仅支持改变 |
| encoder/downsampling | 原全局stride2×3 | a相同；b/c块内卷积+块间因果，c池化 | 已在对应训练中改变 |
| token 时间/空间支持 | a约8点 | b路内≤8点；c每非空道路occurrence | 对应实验变量 |
| quantizer/codebook | RQ四层32/64/128/256、dim64 | 相同形式，各自最终已训练权重 | 权重来源不同 |
| decoder 与输出时间锚点 | 原decoder | 未执行解码 | 不适用 |
| 初始化与冻结模块 | 各自已完成100epoch | 严格加载，所有模块冻结；不暖启动训练 | 推理 |
| reconstruction/VQ loss | 对应训练协议 | 无loss/梯度；保留RQ计数buffer | 不适用 |
| 新增 loss 与权重 | 无 | 无 | 否 |
| 训练数据与超参数 | 既有完整TRAIN训练 | 三split全量推理，seed42，FP32，batch容量固定 | 非训练 |
| 评估对齐与指标 | 冻结trip ID | 完整唯一覆盖/每层codes频数/PPL/失败保留 | 工程/表示诊断 |

## 队列与命令

`queue_stage2_encoding` 每30秒检查依赖，最多两个并发CPU导出，每个单线程、CUDA_VISIBLE_DEVICES空。先排两城 E3-a prefix；随后Chengdu c/b、Porto c/b各full_native和prefix共10个输出。依赖只从真实 completed 全量记录放行，worker仍执行完整深度认证。E3-a native不重复。按唯一实验ID，已有输出、launch目录或真实进程均禁止再次启动；以 /proc 实际argv及本队列Popen handle统计占用，不依旧PID/锁判定任务死亡；没有自动重试。源码SHA变化暂停派发，既有子进程不被终止。

```sh
uv run --frozen python -m htp_reproduction.queue_stage2_encoding --output artifacts/queues/QUEUE_ID/runtime
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
uv run --frozen python -m htp_reproduction.stage2_encode_run \
  --city CITY --variant VARIANT --view VIEW --tokenizer COMPLETED_RQ_RUN \
  --matching COMPLETED_PREFIX_MATCHING --cpu-threads 1 --output INDEPENDENT_ATTEMPT
```

队列本身不是实验结果，不添加“已完成实验”卡。实际worker启动/完成/失败按ID去重后加入新看板，并同步JSON/Markdown。工程失败保留原目录和traceback，修改先commit，新attempt重试；不能覆盖、裁剪正式数据、用临时模型继续，也不能恢复旧复现队列。
