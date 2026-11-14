### CPU66链完成与独立microtrace单次启动

<date start="2026-11-15" start-time="06:55" time-zone="Asia/Shanghai" />

Porto E3-a destination任务独立终态：固定TRAIN51377/VAL2422共53799行原Qwen text/token/ID/边界/长度/统计独立重建通过，307/17失败prefix全部保留；43源码current/producerGit一致。原uv2451836/python2451839已退出，非encoder/RQ/FMM数值重放或LLM质量。 started=2026-11-14T22:36:00.051576+00:00；finished=2026-11-14T22:43:35.781488+00:00；elapsed=455.73029793053865秒；exit0 receipt和真实producer退出实核。

Porto E3-a destination SFT CPU预检：102 reader边界、canonical后seed42+epoch两轮完整51377ID排列，各803组尾49；监督102754/轮205508两轮、context7069524/轮。1606更新仅未来预算，无1.7B forward/optimizer，48源码current/producerGit一致，actual_budget_matched=false。 started=2026-11-14T22:44:06.961203+00:00；finished=2026-11-14T22:46:51.539700+00:00；elapsed=164.58180775120854秒；exit0 receipt和真实producer退出实核。

Chengdu E3-c SFT逐micro梯度诊断：已登记唯一新ID单次启动，worker运行中。真实uv2466628/python2466631、父2466627/2466628、startticks1128543611/1128543614，ROOTcwd/实际--output/CUDA0/OMP MKL OPENBLAS2核验。启动前GPU0=1MiB/0%，CPU66完成并退出后共享CPU槽空闲；诊断持CPU槽公开执行。当前尚无完成/replay结论，原rootcause/release_gate=false。 worker started=2026-11-14T22:52:29.907745+00:00；producerGit=0142cf63b2e2bf1874b67d6448f8d90bd311f6e6。

CPU recovery attempt2已completed66launch66成功receipt，controller1578421/1578424真实退出；全66receipt与当前manifest SHA另核。六tokenizer全100epoch2600updates完成退出；原tokenizercontroller退出6launch、原SFTdownstream失败退出1/0；14/70/89pin未改。原两轮SFT/VALraw/LLM/GPS质量仍0，TEST封存。

启动前临时机械检查脚本误用receipt不存在的manifest_path字段，发生在任何launch/output创建前；修正为receipt.job.output对应JSON/run.json，全部SHA校验通过后仅实际启动一次，不是实验失败或重试。未改任何被pin源码、未新增自动queue。下一步监控新microtrace真实终态并从记录定位梯度/clip/optimizer分歧；不可重跑该ID/旧诊断/原SFT队列。CPU66完成后E5兼容约束可重新评估，自己的10%SFT/VAL及其余阶段三四7任务/比例/实际tokencompute公平/数值gate仍待推进。
### Porto E3-a destination任务独立终态

固定TRAIN51377/VAL2422共53799行原Qwen text/token/ID/边界/长度/统计独立重建通过，307/17失败prefix全部保留；43源码current/producerGit一致。原uv2451836/python2451839已退出，非encoder/RQ/FMM数值重放或LLM质量。 started=2026-11-14T22:36:00.051576+00:00；finished=2026-11-14T22:43:35.781488+00:00；elapsed=455.73029793053865秒；exit0 receipt和真实producer退出实核。

ID `stage2_porto_e3a_pilot10_destination_corpus_terminal_seed42_attempt1`；Git `c788e784d10fb36560fe356ac577963276d4f1b7`；seed42；输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3a_pilot10_destination_corpus_terminal_seed42_attempt1.json`；recordSHA `c5153c9c601842df881e9ed148f1e15eb3df24b737b1faf3042f851e2dd95b59`；receiptSHA `f420847240850c0c62582b0139479c20e06119261a97b9def8599f738f517976`。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_task_corpus --city porto --variant E3-a --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3a_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3a_pilot10_prefix80_encoding_seed42_attempt1 --task destination --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3a_pilot10_destination_corpus_seed42_attempt1 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_porto_prefix80_full_matching_seed42_attempt1 --labels /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_destination/stage2_porto_full_destination_labels_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3a_pilot10_destination_corpus_terminal_seed42_attempt1.json
```


| 项目 | 具体方法及相对变化 |
|---|---|
| 1 样本/分母 | 同城冻结TRAIN/VAL内seed42先抽floor(N/10)整trip：Porto51377/2422；canonicalID、原用户隔离/全部点保留，TEST封存，失败307/17不丢弃。 |
| 2 视图与对齐 | 先抽整trip再原序列[0:floor(4N/5)]；自己的10%E3-a重新整个prefix encoder/RQ forward，独立旧prefix matching按SHA复用。destination先构造prompt再读独立road标签，禁端点坐标/全TRAIN support。 |
| 3 输入与单位 | encoder输入为Porto固定MBR[-8.69,-8.55]×[41.13,41.19]归一化lon/lat与真实长度；GPS度、时间秒。相邻dxy度使用selectedTRAIN统计，仅作为decoder重建目标；无未来端点输入。 |
| 4 encoder/downsample | E3-a原全trip卷积attention hidden64、ch[1,2,2,4]、每级2ResBlock、三次kernel3 stride2→ceil(N/8)，全局感受野；不是预切独立8点块。 |
| 5 token支持/语法 | 原整个prefix的ceil(N/8)潜变量，每个4RQ整数加全序列3奇偶bit；自己编码、不复用旧full codes。destination目标独立road+EOS恰2token。 |
| 6 量化器 | 4级64维残差RQ，码本32/64/128/256，Euclidean/ST、beta.25、EMA.99；当前终态/预检不训练RQ。 |
| 7 decoder/GPS | 上游原Node2Vec128 route条件、progress/dxy解码、selectedTRAIN逆标准化/cumsum和真实N三奇偶bit；本次文本终态/预检无GPS重建，不作质量。 |
| 8 初始化/冻结 | 上游own100epoch10%E3-a freshseed42；CPU终态原Qwen tokenizer逐行重建，预检只认证base文件SHA，无1.7B forward/optimizer。未来工程通过后freshseed42 Qwen1.7B，冻结BF16base，FP32 LoRA/新增token，不能warmstart工程权重。 |
| 9 损失 | 当前无训练loss。未来answer+EOS CE总和/整update实际监督token；上游RQ progressMSE+dxyMSE+4层累计RQ平均+.25commit，当前不优化。 |
| 10 超参/账目 | 本次CPU1/空CUDA/sharedslot，task1024+尾177/374。预检两轮完整ID各803组尾49，监督102754/轮、205508两轮，context7069524/轮。未来micro2有效64累积32/2epoch、1606更新仅预算；AdamW5e-4 wd1e-4(norm/bias0) betas.9/.999 eps1e-8 clip1，5%ceil warmup+linear；LoRA16 alpha32 dropout.05 q/k/v/o/gate/up/down nonreentrant。 |
| 11 验证/阈值 | 终态全53799行原Qwen文本/token/边界/ID/统计与SHA；预检102 reader边界及两轮完整排列，全成功exit0/proc退出凭据。非encoder/RQ/FMM数值重放、无VAL loss/LLM生成/GPS指标。 |
| 12 同时变化/局限 | E3-a/b/c同时改encoder边界/支持/grammar/decoder/padding等，不能只归因8点切分。tokenizer151669+11058=162727。计数不是实际padding/tokencompute公平gate；小样本工程检查无正式假设/阶段二赢家。前99模型checkpoint SHA/metadata及CUDA RNG字节格式非resume，旧nativecache训练历史未单独pin。 |
### Porto E3-a destination SFT CPU预检

102 reader边界、canonical后seed42+epoch两轮完整51377ID排列，各803组尾49；监督102754/轮205508两轮、context7069524/轮。1606更新仅未来预算，无1.7B forward/optimizer，48源码current/producerGit一致，actual_budget_matched=false。 started=2026-11-14T22:44:06.961203+00:00；finished=2026-11-14T22:46:51.539700+00:00；elapsed=164.58180775120854秒；exit0 receipt和真实producer退出实核。

ID `stage2_porto_e3a_pilot10_destination_sft_cpu_preflight_seed42_attempt1`；Git `0142cf63b2e2bf1874b67d6448f8d90bd311f6e6`；seed42；输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3a_pilot10_destination_sft_cpu_preflight_seed42_attempt1/run.json`；recordSHA `2ea4c43fdb809cc8b8b6689aeebed41712537111cc3c30cc5c869553e4309849`；receiptSHA `3b820d879f3a1628ad290a115a7c96bbc6589f239bf9ad6f42e0f64fc6ac68e3`。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage2_pilot10_sft_run --city porto --variant E3-a --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3a_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3a_pilot10_prefix80_encoding_seed42_attempt1 --task destination --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3a_pilot10_destination_corpus_seed42_attempt1 --mode preflight --verification /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3a_pilot10_destination_corpus_terminal_seed42_attempt1.json --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_porto_prefix80_full_matching_seed42_attempt1 --labels /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_destination/stage2_porto_full_destination_labels_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3a_pilot10_destination_sft_cpu_preflight_seed42_attempt1
```


| 项目 | 具体方法及相对变化 |
|---|---|
| 1 样本/分母 | 同城冻结TRAIN/VAL内seed42先抽floor(N/10)整trip：Porto51377/2422；canonicalID、原用户隔离/全部点保留，TEST封存，失败307/17不丢弃。 |
| 2 视图与对齐 | 先抽整trip再原序列[0:floor(4N/5)]；自己的10%E3-a重新整个prefix encoder/RQ forward，独立旧prefix matching按SHA复用。destination先构造prompt再读独立road标签，禁端点坐标/全TRAIN support。 |
| 3 输入与单位 | encoder输入为Porto固定MBR[-8.69,-8.55]×[41.13,41.19]归一化lon/lat与真实长度；GPS度、时间秒。相邻dxy度使用selectedTRAIN统计，仅作为decoder重建目标；无未来端点输入。 |
| 4 encoder/downsample | E3-a原全trip卷积attention hidden64、ch[1,2,2,4]、每级2ResBlock、三次kernel3 stride2→ceil(N/8)，全局感受野；不是预切独立8点块。 |
| 5 token支持/语法 | 原整个prefix的ceil(N/8)潜变量，每个4RQ整数加全序列3奇偶bit；自己编码、不复用旧full codes。destination目标独立road+EOS恰2token。 |
| 6 量化器 | 4级64维残差RQ，码本32/64/128/256，Euclidean/ST、beta.25、EMA.99；当前终态/预检不训练RQ。 |
| 7 decoder/GPS | 上游原Node2Vec128 route条件、progress/dxy解码、selectedTRAIN逆标准化/cumsum和真实N三奇偶bit；本次文本终态/预检无GPS重建，不作质量。 |
| 8 初始化/冻结 | 上游own100epoch10%E3-a freshseed42；CPU终态原Qwen tokenizer逐行重建，预检只认证base文件SHA，无1.7B forward/optimizer。未来工程通过后freshseed42 Qwen1.7B，冻结BF16base，FP32 LoRA/新增token，不能warmstart工程权重。 |
| 9 损失 | 当前无训练loss。未来answer+EOS CE总和/整update实际监督token；上游RQ progressMSE+dxyMSE+4层累计RQ平均+.25commit，当前不优化。 |
| 10 超参/账目 | 本次CPU1/空CUDA/sharedslot，task1024+尾177/374。预检两轮完整ID各803组尾49，监督102754/轮、205508两轮，context7069524/轮。未来micro2有效64累积32/2epoch、1606更新仅预算；AdamW5e-4 wd1e-4(norm/bias0) betas.9/.999 eps1e-8 clip1，5%ceil warmup+linear；LoRA16 alpha32 dropout.05 q/k/v/o/gate/up/down nonreentrant。 |
| 11 验证/阈值 | 终态全53799行原Qwen文本/token/边界/ID/统计与SHA；预检102 reader边界及两轮完整排列，全成功exit0/proc退出凭据。非encoder/RQ/FMM数值重放、无VAL loss/LLM生成/GPS指标。 |
| 12 同时变化/局限 | E3-a/b/c同时改encoder边界/支持/grammar/decoder/padding等，不能只归因8点切分。tokenizer151669+11058=162727。计数不是实际padding/tokencompute公平gate；小样本工程检查无正式假设/阶段二赢家。前99模型checkpoint SHA/metadata及CUDA RNG字节格式非resume，旧nativecache训练历史未单独pin。 |


```json
{
  "config": {
    "seed": 42,
    "epochs": 2,
    "microbatch": 2,
    "effective_batch": 64,
    "gradient_accumulation": 32,
    "learning_rate": 0.0005,
    "weight_decay": 0.0001,
    "betas": [
      0.9,
      0.999
    ],
    "eps": 1e-08,
    "max_grad_norm": 1.0,
    "warmup_ratio": 0.05,
    "scheduler": "linear",
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "lora_targets": [
      "q_proj",
      "k_proj",
      "v_proj",
      "o_proj",
      "gate_proj",
      "up_proj",
      "down_proj"
    ],
    "base_dtype": "bfloat16",
    "trainable_dtype": "float32",
    "gradient_checkpointing": "nonreentrant",
    "resize_mean_resizing": true,
    "loss": "sum answer+EOS cross entropy / actual supervised tokens across one update",
    "shuffle": "torch CPU randperm seed42+zero-based epoch; retain incomplete last update"
  },
  "budget": {
    "samples": 51377,
    "epochs": 2,
    "updates_per_epoch": 803,
    "total_updates": 1606,
    "final_update_samples": 49,
    "full_samples_over_training": 102754
  },
  "training_token_accounting": {
    "rows": 51377,
    "selected_train_only": true,
    "all_lengths_from_passed_text_token_terminal": true,
    "per_epoch_supervised_tokens": 102754,
    "two_epoch_supervised_tokens": 205508,
    "per_epoch_unpadded_context_tokens": 7069524,
    "actual_budget_matched": false,
    "limitation": "Own selected population token ledger; no full-TRAIN cost reuse or cross-method compute equivalence. Actual padding/runtime measured by training/inference separately."
  },
  "complete_epoch_samplers": [
    {
      "epoch": 1,
      "rows": 51377,
      "updates": 803,
      "tail": 49,
      "index_sha256": "bf5561cd14c25796577fbe5763d9f9f3c2b528a0ce255a25178297bf97b144bb",
      "traj_id_order_sha256": "83f42cdaf205d51899ef3330290b0bc12dff5f7d1d300f2ce775393f2c3177f5"
    },
    {
      "epoch": 2,
      "rows": 51377,
      "updates": 803,
      "tail": 49,
      "index_sha256": "911356daa66376e5a2af11f376026c628aabf4458b3161a0ff9c6d00de228e12",
      "traj_id_order_sha256": "120bed6fc0f62eabe77743f3fa695d39d397d8370e9c6f20e4b65ba6fe674f6b"
    }
  ],
  "data_order": {
    "policy": "Fixed pilot manifest sorted traj_id before seed42+epoch permutation",
    "rows": 51377,
    "canonical_traj_ids_sha256": "a51cbdda84c1310a289a78a535c1c605c4542e2935955bdd73d588f07db51b64",
    "canonical_to_physical_sha256": "24ce30d1bc325d2c76dbbf471ddfef0714382bcf6b86275d83840789eb9650af",
    "prefix_tokens_sha256": "18cf1a74d8f3c49b11f385a036d253ea4067c8426255c1db9c072d7112c4689c",
    "target_tokens_sha256": "030e206b52410517eefa38e987d681326b8df479779a48e9da36c0abd91a4146"
  },
  "reader_shard_boundary_positions_checked": 102
}
```

### Chengdu E3-c SFT逐micro梯度诊断

已登记唯一新ID单次启动，worker运行中。真实uv2466628/python2466631、父2466627/2466628、startticks1128543611/1128543614，ROOTcwd/实际--output/CUDA0/OMP MKL OPENBLAS2核验。启动前GPU0=1MiB/0%，CPU66完成并退出后共享CPU槽空闲；诊断持CPU槽公开执行。当前尚无完成/replay结论，原rootcause/release_gate=false。 worker started=2026-11-14T22:52:29.907745+00:00；producerGit=0142cf63b2e2bf1874b67d6448f8d90bd311f6e6。

ID `stage2_chengdu_e3c_pilot10_sft_microtrace_diagnostic_seed42_attempt1`；Git `0142cf63b2e2bf1874b67d6448f8d90bd311f6e6`；实现fe4ce504c171d36ae1abbcf56a6b64f2c3c6a857，86相关CPU测试19.44秒通过，无warnings/CLI帮助通过；这些测试不代表生产1.7B/CUDA结果。review提交a46677ac5a13738224035aee4218a99b4fe2e3c3，SHA `2fc8d10662c03484cf14699dbf9ae979d0f78efbfd4bf70bbc039378ac48e077`，52源码/原失败与停止证据/已完成旧诊断SHA复核不变。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/diagnostics/stage2_chengdu_e3c_pilot10_sft_microtrace_diagnostic_seed42_attempt1`；running runSHA `2738663dd0d9ca6814601ccf4938ecd8e63b15f6d22c9acca0888a65070ceee8`仅启动快照；机械launch/launch_observation/worker.log/exit.json在 `artifacts/queues/stage2_chengdu_e3c_pilot10_sft_microtrace_diagnostic_seed42_attempt1`，日志/exit为原/tmp文件symlink。启动前完整66份CPU成功receipt与manifestSHA验证，CPU controller1578421/1578424已退出。

```sh
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run --frozen python -m htp_reproduction.diagnose_pilot10_sft_microtrace --review /workspace/guozuyu/HTP-full-reproduction-20261113/configs/stage2_pilot10_sft_microtrace_review_20261115.json --failed-run /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3c_pilot10_given_route_sft_engineering_seed42_attempt1 --gpu 0 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/diagnostics/stage2_chengdu_e3c_pilot10_sft_microtrace_diagnostic_seed42_attempt1
```

原工程attempt1/旧GPU诊断未重跑；新诊断freshseed42，只恢复本次自己的step1，最多3物理更新，不能作resume或两轮SFT。

| 项目 | 具体方法及相对变化 |
|---|---|
| 1 样本/分母 | 同城固定10% Chengdu TRAIN51653/VAL2605；选原工程两组64最长context/64最长target，重叠49、唯一79 selectedTRAIN trip，不是51653条两轮训练。VAL/TEST不生成。 |
| 2 视图/顺序 | own100epoch10%E3-c native编码→given_route公开desc+自己的codes→passed文本终态；固定原两组ID与micro顺序。freshseed42，step1原core，连续step2与本诊断step1恢复后的step2新trace，最多3物理更新。 |
| 3 输入/单位 | LLM真实tokenID和attentionmask，prompt labels=-100，完整answer+EOS，不截断。上游GPS度/秒与selectedTRAIN归一化；原始GPS/权重/数组只远端。 |
| 4 encoder | RQ来源E3-c road occurrence连续块；hidden64 ch[1,2,2,4]两ResBlock/级、三stride2，blockcausal k≤q且块内bidirectional，masked块pool；此次不更新RQ。Qwen3-1.7B原backbone。 |
| 5 token支持/语法 | 每非空road occurrence块一个4RQ tuple；stride/n/duration grammar，duration17桶expm1(linspace(0,log1p3600))，point0incoming0后续相邻秒；LLM真实padding后的input/labels shape/dtype/SHA逐micro。Ch词表151669+40024=191693。 |
| 6 量化器 | own10% E3-c四级64维RQ，32/64/128/256、Euclidean/ST beta.25 EMA.99，冻结不学习；无旧full权重冒充。 |
| 7 decoder/输出 | 不生成GPS或质量预测；保留6阶段adapter/optimizer/scheduler/Python NumPy CPU CUDA RNG和frozen参数buffer字节SHA。每路径trace.json及preclip/postclip完整梯度、optimizer前后named状态4PT；大张量只远端。 |
| 8 初始化/冻结 | freshseed42本地Qwen3-1.7B BF16 base冻结、FP32 LoRA/新增token可训；不从原failed权重续训。LoRA r16 alpha32 dropout.05 q/k/v/o/gate/up/down，nonreentrant checkpoint。原backend/dropout/dtype/determinism不改。 |
| 9 损失/梯度 | 完整answer+EOS CE总和/整update实际target数，逐micro记录forward前后/backward后RNG、loss及全部trainable累计梯度SHA/finite/CPUfloat64L2/maxabs/nonzero；真实optimizer参数对象建立name→group/position/serializedslot一一映射，不靠shape推断。 |
| 10 超参/资源 | micro2有效64累积32，原AdamW lr5e-4 wd1e-4 norm/bias0 betas.9/.999 eps1e-8 clip1，5%ceil warmup+linear以1616预算作原工程对照；仅3物理更新上限。threads2 GPU0独占/sharedCPUslot、逐GPU锁、启动前与worker CUDA前idle检查；真实argv预留，不忙卡共跑。 |
| 11 比较/阈值 | 立即restore数值叶exact，rawmode单记(core会model.train)。原rtol2e-4/atol2e-6 adapter/边界比较与loss2e-4/2e-4不变；entered/returned分别记账；逐micro只摘要、clip/optimizer边界逐元素比较。完成后需exit0+实际argv退出+全部证据SHA才立receipt。 |
| 12 同时变化/局限 | 唯一新增变量是观测插桩/复制/hash/统计/I/O，改变时序，不改算法或放宽阈值。无activation/logits/逐算子定位，首个记录差异≠首个因果算子。无论结果如何original_failure_root_cause_established/release_gate/sft_release_allowed均false；旧失败/旧诊断保留不重跑，不恢复旧队列，无resume/质量结论。 |


Notion原方案/执行页/E3-a/E3-c/原失败卡/最后终态完成卡及2新增运行卡同步。分页运行100+7，18组+107运行=125唯一ID，has_more=false，{'已完成': 100, '失败': 5, '已取消': 1, '运行中': 1}；工程104/pilot10运行84。无源码变更/新queue；新microtrace已实际单次启动，勿再执行。
