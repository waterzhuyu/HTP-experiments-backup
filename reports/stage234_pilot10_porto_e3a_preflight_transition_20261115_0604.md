### Porto E3-a 10% given_route终态/CPU预检完成与prefix80交接

<date start="2026-11-15" start-time="06:04" time-zone="Asia/Shanghai" />

Porto E3-a given_route任务独立终态：全53799行固定TRAIN51377/VAL2422原Qwen text/token/ID/边界/长度/统计重建通过；原uv2416575/python2416578真实退出，43源码current/producerGit一致。非encoder/RQ/FMM数值重放或LLM质量。 status=passed；started=2026-11-14T21:52:35.588819+00:00；finished=2026-11-14T21:59:23.924583+00:00；elapsed=408.33627579547465秒。

Porto E3-a given_route SFT CPU预检：102 reader边界、canonical后seed42+epoch两轮完整51377ID排列、每轮803组尾49通过；监督2594420/轮、5188840两轮，context16422589/轮。1606更新仅未来预算，没有1.7B forward/optimizer，actual_budget_matched=false。uv2422967/python2422971真实退出；48源码current/producerGit一致。 status=completed；started=2026-11-14T22:00:07.040018+00:00；finished=2026-11-14T22:02:32.710105+00:00；elapsed=145.67346476390958秒。

Porto E3-a prefix80真实编码：固定TRAIN51377/VAL2422先选整trip再原点[0:floor(4N/5)]前缀，自己的passed100epoch10%E3-a CPU1 FP32batch1重新整个prefix encoder/RQ forward，ceil(prefixN/8)tuple与三奇偶bit，无旧全量codes复用。独立旧prefix matching带SHA复用，失败保留，2048分片+尾177/374。尚无完成receipt或独立消费；34源码current/producerGit一致。 status=running；started=2026-11-14T22:03:00.559568+00:00；finished=尚未结束；elapsed=尚未完成秒。 真实进程：[{'pid': 2425280, 'ppid': 1578424, 'start_ticks': 1128246718, 'cwd': '/workspace/guozuyu/HTP-full-reproduction-20261113', 'safe_environment': {'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}}, {'pid': 2425283, 'ppid': 2425280, 'start_ticks': 1128246721, 'cwd': '/workspace/guozuyu/HTP-full-reproduction-20261113', 'safe_environment': {'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}}]；实际--output已核。

完整snapshot 2026-11-14T22:03:43.176105+00:00：原CPU recovery活62launch/61成功receipt；六tokenizer均100epoch2600updates完成退出，tokenizercontroller正常退出6launch，原SFTdownstream失败退出1/0；14/70/89pin一致。8/8GPU空闲但sharedCPUslot由prefix编码占用。microtrace唯一新ID仍已登记未执行/无output、launch或卡；finalreviewSHA2fc8d10662c03484cf14699dbf9ae979d0f78efbfd4bf70bbc039378ac48e077、52源码和原stop不变。仅当前worker真实退出+成功receipt、无CPUworker/预留且CPUslot/GPU均闲时可显式单次执行；不抢占/隐藏argv/绕锁/重建review/复跑旧诊断/恢复失败SFT队列。rootcause/release_gate=false。

本次仅原CPU交接记录，无源码修改/手动实验派发/新queue/完整两轮SFT/VAL raw/LLM/GPS质量；TEST封存。初次收集恰逢预检完成，旧快照与新receipt不一致的assert在写入前停止，刷新06:03:43后通过，非实验失败。继续原CPU66链、microtrace资源窗口、E5自身10%SFT/VAL兼容调度与阶段三四七任务/比例/实际tokencompute公平及数值gate。

### Porto E3-a given_route任务独立终态

全53799行固定TRAIN51377/VAL2422原Qwen text/token/ID/边界/长度/统计重建通过；原uv2416575/python2416578真实退出，43源码current/producerGit一致。非encoder/RQ/FMM数值重放或LLM质量。 status=passed；started=2026-11-14T21:52:35.588819+00:00；finished=2026-11-14T21:59:23.924583+00:00；elapsed=408.33627579547465秒。

ID `stage2_porto_e3a_pilot10_given_route_corpus_terminal_seed42_attempt1`；Git `31a2d85474735b71d9be835097e968bae57e842a`；seed42；输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3a_pilot10_given_route_corpus_terminal_seed42_attempt1.json`；recordSHA `f23787e9b064c4e8af27f456dc85bb3306db9300bbd0521d5ff732d4f1e4cbca`（running仅为快照）；receiptSHA `8f8b8d914103f673cfcf6d33d1710658d485b11a6752bccdbb7a467db95ee583`；43源码current/producerGit一致。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_task_corpus --city porto --variant E3-a --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3a_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3a_pilot10_full_native_encoding_seed42_attempt1 --task given_route --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3a_pilot10_given_route_corpus_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3a_pilot10_given_route_corpus_terminal_seed42_attempt1.json
```

### Porto E3-a given_route SFT CPU预检

102 reader边界、canonical后seed42+epoch两轮完整51377ID排列、每轮803组尾49通过；监督2594420/轮、5188840两轮，context16422589/轮。1606更新仅未来预算，没有1.7B forward/optimizer，actual_budget_matched=false。uv2422967/python2422971真实退出；48源码current/producerGit一致。 status=completed；started=2026-11-14T22:00:07.040018+00:00；finished=2026-11-14T22:02:32.710105+00:00；elapsed=145.67346476390958秒。

ID `stage2_porto_e3a_pilot10_given_route_sft_cpu_preflight_seed42_attempt1`；Git `f5685ba1d7b6dcc5197720674725f484501a5d3c`；seed42；输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3a_pilot10_given_route_sft_cpu_preflight_seed42_attempt1/run.json`；recordSHA `034597ee633bc3f25ea408589f52a9e5c45e2b3dcda2e04f91050776bc046551`（running仅为快照）；receiptSHA `79bd1145fb3f20e5f36fddf798127be458cf2c91b8d74f0658e1e0a7da98d5ec`；48源码current/producerGit一致。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage2_pilot10_sft_run --city porto --variant E3-a --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3a_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3a_pilot10_full_native_encoding_seed42_attempt1 --task given_route --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3a_pilot10_given_route_corpus_seed42_attempt1 --mode preflight --verification /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3a_pilot10_given_route_corpus_terminal_seed42_attempt1.json --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3a_pilot10_given_route_sft_cpu_preflight_seed42_attempt1
```

| 项 | 具体方法与差异 |
| --- | --- |
| 1 样本/隔离 | 冻结Porto TRAIN/VAL内seed42固定整trip floor(N/10)，51377/2422；同城各变体/任务/视图共享固定ID；原点数/用户隔离保留，TEST封存。 |
| 2 视图/对齐 | given_route来自自己的10% full_native编码与passed任务终态，公开desc只读不读旧answer。canonical IDs后以seed42+epoch完整排列两轮；CPU预检实际核全部ID序列和分片边界，未执行LLM训练。 |
| 3 特征/单位 | 来源encoder输入MBR归一化lon/lat和真实长度；Porto lon[-8.69,-8.55] lat[41.13,41.19]。时间秒、GPS度。拟合/逆GPS统计只选中TRAIN。公开desc含官方per-trip start/duration/road长度名称/cadence，无全TRAIN拟合统计。 |
| 4 encoder/下采样 | 原E3-a全trip RQVAE hidden64、ch_multi[1,2,2,4]、2ResBlocks/级、三次kernel3 stride2，全trip卷积/注意力，非预切独立8点块；latent长ceil(N/8)，全trip感受野。 |
| 5 token支持/语法 | 每latent位置四整数RQ tuple；三次stride2奇偶bit用于真实N恢复，legacy_answer文本。原Qwen词表151669+11058=162727，11029legacy+29扩展；原子/邻接与answer+EOS边界验证，整个assistant prefix masked，无截断。 |
| 6 quantizer/码本 | 四级残差RQ，32/64/128/256码本各64维，欧氏最近邻/残差相减/straight-through，beta.25 EMA.99。当前编码全冻结；消费核码本hit统计但不独立重跑RQ数值。 |
| 7 decoder/GPS语义 | 来源decoder使用Node2Vec128路线条件和真实长度/三奇偶bit上采样，输出progress增量/标准化lonlat位移，选中TRAIN zscore逆变换/cumsum；当前编码/语料/消费不执行GPS decoder或LLM生成，无参考GPS修复。 |
| 8 初始化/冻结 | 源模型93dc0558e0557ca025893e7861c851a125052a0b，freshseed42完整10%100epoch2600updates，无全量warmstart。当前消费自己的passed模型/人口/编码/task与独立终态。预检只认证Qwen tokenizer/base文件SHA，不进行1.7B forward/optimizer。未来工程通过后必须freshseed42独立初始化两轮训练，不warmstart工程权重；BF16 base冻结、FP32 LoRA与新增token可训练。 |
| 9 loss及权重 | 本次CPU预检无训练，loss结果不适用。源RQ为progress MSE+两维标准化位移MSE及四级累计量化MSE均值+beta.25 commitment；本工序不改目标。未来SFT按整update实际answer+EOS监督token总数归一化CE，本次无SFT loss结果。 |
| 10 同时变化/对照 | E3-a与E3-b/c同时改变卷积/注意力边界、latent支持、语法、decoder边界、padding，不能归因单独8点切分。当前工序无新增模型变量；同城固定10%配对ID、实际tokencompute尚未配平，未选科学赢家。 |
| 11 超参与账目 | 源100epoch batch512×4有效2048/micro≤64 FP32参数/BF16；AdamW1e-4→1e-5cos、10epochwarmup1e-6、betas.9/.999 eps1e-8 wd.01无clip。本次空CUDA/CPU1/sharedslot，无优化器更新/GPU小时。未来SFT2轮micro2/有效64/累积32，尾49保留；AdamW5e-4、wd1e-4（norm/bias0）、betas.9/.999 eps1e-8、clip1、5%ceil warmup+linear；LoRA r16 alpha32 dropout.05，q/k/v/o/gate/up/down、nonreentrant checkpoint。每轮803组共1606仅预算；监督2594420/轮5188840两轮，context16422589/轮，不含padding/实际计算，不是公平gate。 |
| 12 评价/局限 | 102 reader边界、canonical后seed42+epoch两轮完整51377ID排列、每轮803组尾49通过；监督2594420/轮、5188840两轮，context16422589/轮。1606更新仅未来预算，没有1.7B forward/optimizer，actual_budget_matched=false。uv2422967/python2422971真实退出；48源码current/producerGit一致。 status=completed；started=2026-11-14T22:00:07.040018+00:00；finished=2026-11-14T22:02:32.710105+00:00；elapsed=145.67346476390958秒。 独立消费仅ID/GPS指纹/route/support/grammar/统计/source/Git/SHA；任务终态仅原Qwen text/token/边界/统计重建。非encoder/RQ/FMM/logits数值重放、LLM/GPS质量。源模型前99checkpoint仅SHA/metadata，最终tensor/optimizer核对，CUDA RNG仅格式，训练时native-cache历史未单独pin，无resume。 |


CPU预检实际账目与排列：
```json
{
  "budget": {
    "samples": 51377,
    "epochs": 2,
    "updates_per_epoch": 803,
    "total_updates": 1606,
    "final_update_samples": 49,
    "full_samples_over_training": 102754
  },
  "data_order": {
    "policy": "Fixed pilot manifest sorted traj_id before seed42+epoch permutation",
    "rows": 51377,
    "canonical_traj_ids_sha256": "a51cbdda84c1310a289a78a535c1c605c4542e2935955bdd73d588f07db51b64",
    "canonical_to_physical_sha256": "24ce30d1bc325d2c76dbbf471ddfef0714382bcf6b86275d83840789eb9650af",
    "prefix_tokens_sha256": "582688fecc768ef44edb91d8c5645e3f6e71f3022980eb98856c3a458a288087",
    "target_tokens_sha256": "ae4cb75a8b71a975d4e9241dff1fa7321da92da38fe6263bdb7543b21e4bbbb7"
  },
  "training_token_accounting": {
    "rows": 51377,
    "selected_train_only": true,
    "all_lengths_from_passed_text_token_terminal": true,
    "per_epoch_supervised_tokens": 2594420,
    "two_epoch_supervised_tokens": 5188840,
    "per_epoch_unpadded_context_tokens": 16422589,
    "actual_budget_matched": false,
    "limitation": "Own selected population token ledger; no full-TRAIN cost reuse or cross-method compute equivalence. Actual padding/runtime measured by training/inference separately."
  },
  "reader_shard_boundary_positions_checked": 102,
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
  }
}
```

### Porto E3-a prefix80真实编码

固定TRAIN51377/VAL2422先选整trip再原点[0:floor(4N/5)]前缀，自己的passed100epoch10%E3-a CPU1 FP32batch1重新整个prefix encoder/RQ forward，ceil(prefixN/8)tuple与三奇偶bit，无旧全量codes复用。独立旧prefix matching带SHA复用，失败保留，2048分片+尾177/374。尚无完成receipt或独立消费；34源码current/producerGit一致。 status=running；started=2026-11-14T22:03:00.559568+00:00；finished=尚未结束；elapsed=尚未完成秒。 真实进程：[{'pid': 2425280, 'ppid': 1578424, 'start_ticks': 1128246718, 'cwd': '/workspace/guozuyu/HTP-full-reproduction-20261113', 'safe_environment': {'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}}, {'pid': 2425283, 'ppid': 2425280, 'start_ticks': 1128246721, 'cwd': '/workspace/guozuyu/HTP-full-reproduction-20261113', 'safe_environment': {'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}}]；实际--output已核。

ID `stage2_porto_e3a_pilot10_prefix80_encoding_seed42_attempt1`；Git `f5685ba1d7b6dcc5197720674725f484501a5d3c`；seed42；输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3a_pilot10_prefix80_encoding_seed42_attempt1/run.json`；recordSHA `8f3c3fb4751ad2b2427a20410034b078d71164b4ab83b395715b8686d26d6ec7`（running仅为快照）；receiptSHA `尚无`；34源码current/producerGit一致。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage2_pilot10_encode_run --city porto --variant E3-a --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3a_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --view prefix80 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_porto_prefix80_full_matching_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3a_pilot10_prefix80_encoding_seed42_attempt1
```

| 项 | 具体方法与差异 |
| --- | --- |
| 1 样本/隔离 | 冻结Porto TRAIN/VAL内seed42固定整trip floor(N/10)，51377/2422；同城各变体/任务/视图共享固定ID；原点数/用户隔离保留，TEST封存。 |
| 2 视图/对齐 | 先固定整trip，再按原序列[0:floor(4N/5)]构造prefix80；原GPS点不重采样。整个prefix重新encoder/RQ forward。独立旧prefix matching只带SHA复用，开放末尾重新编码，不读未来端点/标签、不复用全量codes；失败保留完整分母。 |
| 3 特征/单位 | 来源encoder输入MBR归一化lon/lat和真实长度；Porto lon[-8.69,-8.55] lat[41.13,41.19]。时间秒、GPS度。拟合/逆GPS统计只选中TRAIN。公开desc含官方per-trip start/duration/road长度名称/cadence，无全TRAIN拟合统计。 |
| 4 encoder/下采样 | 原E3-a全trip RQVAE hidden64、ch_multi[1,2,2,4]、2ResBlocks/级、三次kernel3 stride2，全trip卷积/注意力，非预切独立8点块；latent长ceil(N/8)，全trip感受野。 |
| 5 token支持/语法 | 每latent位置四整数RQ tuple；三次stride2奇偶bit用于真实N恢复，legacy_answer文本。原Qwen词表151669+11058=162727，11029legacy+29扩展；当前编码prefix文本为匹配road序列加newline/legacy_answer（失败保留原因）；无SFT labels/teacher forcing。下游tokenizer才验证原子邻接和answer+EOS边界。 |
| 6 quantizer/码本 | 四级残差RQ，32/64/128/256码本各64维，欧氏最近邻/残差相减/straight-through，beta.25 EMA.99。当前编码全冻结；消费核码本hit统计但不独立重跑RQ数值。 |
| 7 decoder/GPS语义 | 来源decoder使用Node2Vec128路线条件和真实长度/三奇偶bit上采样，输出progress增量/标准化lonlat位移，选中TRAIN zscore逆变换/cumsum；当前编码/语料/消费不执行GPS decoder或LLM生成，无参考GPS修复。 |
| 8 初始化/冻结 | 源模型93dc0558e0557ca025893e7861c851a125052a0b，freshseed42完整10%100epoch2600updates，无全量warmstart。当前消费自己的passed模型/人口/编码链；CPU1 FP32batch1冻结编码。task仅Qwen tokenizer，未加载1.7B权重。 |
| 9 loss及权重 | 当前无训练，loss不适用。源RQ为progress MSE+两维标准化位移MSE及四级累计量化MSE均值+beta.25 commitment；本工序不改目标。未来SFT按整update实际answer+EOS监督token总数归一化CE，本次无SFT loss结果。 |
| 10 同时变化/对照 | E3-a与E3-b/c同时改变卷积/注意力边界、latent支持、语法、decoder边界、padding，不能归因单独8点切分。当前工序无新增模型变量；同城固定10%配对ID、实际tokencompute尚未配平，未选科学赢家。 |
| 11 超参与账目 | 源100epoch batch512×4有效2048/micro≤64 FP32参数/BF16；AdamW1e-4→1e-5cos、10epochwarmup1e-6、betas.9/.999 eps1e-8 wd.01无clip。当前空CUDA/CPU1/sharedslot；编码2048分片26/2尾177/374，任务1024分片51/3尾177/374。无优化器更新，无GPU训练小时；actual_budget_matched=false。 |
| 12 评价/局限 | 固定TRAIN51377/VAL2422先选整trip再原点[0:floor(4N/5)]前缀，自己的passed100epoch10%E3-a CPU1 FP32batch1重新整个prefix encoder/RQ forward，ceil(prefixN/8)tuple与三奇偶bit，无旧全量codes复用。独立旧prefix matching带SHA复用，失败保留，2048分片+尾177/374。尚无完成receipt或独立消费；34源码current/producerGit一致。 status=running；started=2026-11-14T22:03:00.559568+00:00；finished=尚未结束；elapsed=尚未完成秒。 真实进程：[{'pid': 2425280, 'ppid': 1578424, 'start_ticks': 1128246718, 'cwd': '/workspace/guozuyu/HTP-full-reproduction-20261113', 'safe_environment': {'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}}, {'pid': 2425283, 'ppid': 2425280, 'start_ticks': 1128246721, 'cwd': '/workspace/guozuyu/HTP-full-reproduction-20261113', 'safe_environment': {'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}}]；实际--output已核。 独立消费仅ID/GPS指纹/route/support/grammar/统计/source/Git/SHA；任务终态仅原Qwen text/token/边界/统计重建。非encoder/RQ/FMM/logits数值重放、LLM/GPS质量。源模型前99checkpoint仅SHA/metadata，最终tensor/optimizer核对，CUDA RNG仅格式，训练时native-cache历史未单独pin，无resume。 |


Notion原方案/执行页/E3-a/Porto given_route任务终态完成卡及2新增实际工序卡同步。分页18组+102运行=120唯一ID，has_more=false；{'已完成': 95, '失败': 5, '已取消': 1, '运行中': 1}；工程99，pilot10运行79。本轮无源码改动/人工实验派发/新queue，诊断未执行，TEST封存。
