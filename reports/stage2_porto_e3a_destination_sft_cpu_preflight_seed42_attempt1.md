# stage2_porto_e3a_destination_sft_cpu_preflight_seed42_attempt1

状态 completed；生产 Git `3aeb03c7f311de4652aec0947ba7b92e7eb3e4b9`，SFT/CPU预检实现 `d4ef641bb3350295a73e80aa1882fa12e63e2c12`。既有 CPU 队列自动启动，uv739519（worker已退出），耗时 18.667632 秒，GPU小时0。

本次仅 CPU 预检查，没有加载1.7B模型、forward/backward、真实两步工程检查或完整SFT。验证完整Porto destination TRAIN513770条的来源、已通过的三split逐行语料终态、随机读取/右padding/监督边界以及两轮全量采样索引。两轮各513770样本/8028更新分组、尾批42，完整预算16056步只是未来训练计划，当前未执行这些优化器更新。

已检查1004处分片边界位置；缓存紧凑Arrow 301765386 bytes。未来真实GPU检查选完整TRAIN的64个最长上下文（最大373、目标2）和64个最长目标（最大上下文179、目标2，稳定索引打破并列）；本次只计算这些组，没有用它们开展pilot或训练。所有源/代码/终态/语料SHA再核验通过。无目标准确率、生成质量或H2结论。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.stage2_sft_run --city porto --variant E3-a --task destination --mode preflight --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3a_destination_full_corpus_seed42_attempt1 --verification /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3a_destination_task_corpus_terminal_verification_attempt1.json --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3a_destination_sft_cpu_preflight_seed42_attempt1
```

输出 `artifacts/checks/stage2_porto_e3a_destination_sft_cpu_preflight_seed42_attempt1`；日志 `artifacts/queues/stage2_porto_e3a_destination_sft_cpu_preflight_seed42_attempt1/worker.log`。数据仍完整冻结TRAIN513770/VAL24223/TEST59778，seed42。VAL/TEST仅认证不变来源，不参与训练或GPU组选择。全部3322前缀匹配失败已在原语料保留，不能删掉。原始样本与token只留4090s。

下一步等待真实空闲GPU，由remaining_sft队列执行该组自己的1.7B工程检查及checkpoint回放；通过后从seed42重新初始化完整两轮SFT。此预检查不能替代GPU容量/数值验证。

解析配置、完整索引SHA与检查结果：

```json
{
  "experiment_id": "stage2_porto_e3a_destination_sft_cpu_preflight_seed42_attempt1",
  "kind": "stage2_sft_cpu_preflight",
  "status": "completed",
  "mode": "preflight",
  "city": "porto",
  "variant": "E3-a",
  "task": "destination",
  "seed": 42,
  "gpu": null,
  "git_revision": "3aeb03c7f311de4652aec0947ba7b92e7eb3e4b9",
  "source_code_sha256": {
    "src/htp_reproduction/stage2_sft_run.py": "e96a7830a312d67e08cfd87b6ddf4b41092c7b7b0458de4f1005945680129a7f",
    "src/htp_reproduction/stage2_sft_core.py": "e13e3244bddd7766b83c0b7c1a239e8b0823e236d478c66888ceed6c9e155e02",
    "src/htp_reproduction/stage2_sft_data.py": "dbff3bd716620bde2428210b85b45ba336c2a5746e9840010d98146f6be44abc",
    "src/htp_reproduction/stage2_task_source.py": "dd9386174d298f24b0805bdc78e36c81a7ba8788b22fc69a9844213c4b534296",
    "src/htp_reproduction/stage2_task_corpus.py": "ce06f0a7e2aadf6b78db3654c33ebb5b2b758da1f6a8b20a0725d00c9e0210ef",
    "src/htp_reproduction/stage2_text.py": "8203bf7e228c7636c18d745001d98f22e5b495298183f0769c66ad2c414e08a1",
    "src/htp_reproduction/stage2_encoded_source.py": "f8792a5c48eaffca6332e34e97a8b7a3748de742143682232a8565435b5fab1d",
    "src/htp_reproduction/stage2_destination_labels.py": "c67e3b732febd5d86bbceae4967c0bd2d23fd77b6bd23ec6b71976391e02924d",
    "src/htp_reproduction/stage2_destination.py": "efa83ea1fe68a612550c39ba867c955873a5ee8d693c4891e324ef553bab8eed",
    "src/htp_reproduction/stage2_codec.py": "47b594a9f3d3daa6ba4f57772c4b5bbce7b9c19da7dbbe6540c7a5ee102c9c76",
    "src/htp_reproduction/stage2_segments.py": "486f30817f662e8ea84fd3996dd883cefdd7bdbad7d84402ed499d5603327b1d",
    "src/htp_reproduction/h1_sources.py": "c85e95b19f0cc7a5dbebc26f988ee90ef55eebb54d803ed5f3a83e5520f56626",
    "src/htp_reproduction/h1_probes.py": "105e9d09f1118dc6f9e17abe987d88d55136868655aa97c047e2d91a235e7f8f",
    "src/htp_reproduction/stage2_matching.py": "648b51f3d93abae42cb5c1c732d05e7cb55e36b853b52e1acaec4a4c3809533d",
    "src/htp_reproduction/common.py": "2c8bbd84b7010b68d3185878caf2e18f5136c82291bd49aab3c810fa67278ca5",
    "src/htp_reproduction/gpu_guard.py": "dd562f6e4ec0a078083838d120578e79258f6804ef05ad85dc27db4a51d7bc82",
    "src/htp_reproduction/stage2_gpu_check.py": "abb73cbada0a6a0edc0cfc9456890d7ac988b462eeb14e9681a050c6ba657b79",
    "uv.lock": "7ed690a672df6ea70a8f2f0feaab620d1cc7d748f7a7580a835f81fca9ed71b2"
  },
  "started_utc": "2026-11-13T22:06:24.204105+00:00",
  "corpus": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3a_destination_full_corpus_seed42_attempt1",
  "verification": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3a_destination_task_corpus_terminal_verification_attempt1.json",
  "command": [
    "uv",
    "run",
    "--frozen",
    "python",
    "-m",
    "htp_reproduction.stage2_sft_run",
    "--city",
    "porto",
    "--variant",
    "E3-a",
    "--task",
    "destination",
    "--mode",
    "preflight",
    "--corpus",
    "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3a_destination_full_corpus_seed42_attempt1",
    "--verification",
    "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3a_destination_task_corpus_terminal_verification_attempt1.json",
    "--output",
    "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3a_destination_sft_cpu_preflight_seed42_attempt1"
  ],
  "full_resume_cli": "Not implemented; save/replay verified in engineering, no automatic full-run restart",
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
    "eps": 1e-8,
    "max_grad_norm": 1,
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
    "samples": 513770,
    "epochs": 2,
    "updates_per_epoch": 8028,
    "total_updates": 16056,
    "final_update_samples": 42,
    "full_samples_over_training": 1027540
  },
  "source_task_run_sha256": "3773db0ccfe2fb4c2c9e70f7d9e7623aeb21973c24e802305dc43188af464d0f",
  "source_task_git": "d41ce9785a417533b80306d4cfecff887fd5032a",
  "terminal_verification_sha256": "d73b3fa46241a5e037932ba77ca628dc690359aaefc471c73d4bd778948ef9c7",
  "base_model": "/workspace/guozuyu/htp_models/Qwen3-1.7B",
  "base_model_files_sha256": {
    "model.safetensors.index.json": "0d660e94b165eb912669a5249dff44b83188c4777a07ddb9611fb78d91b0578d",
    "model-00001-of-00002.safetensors": "169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "model-00002-of-00002.safetensors": "912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9",
    "generation_config.json": "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
    "config.json": "1ddb5b89ebc90dcb417a45c213d818577e65976454d29385c8f6140771d95197"
  },
  "full_train_rows": 513770,
  "task_counts": {
    "train": 513770,
    "validation": 24223,
    "test": 59778
  },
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
  "unused_splits": "VAL/TEST authenticated as immutable data provenance only; no loss, tuning or generation here",
  "actual_budget_matched": false,
  "formal_hypothesis_result": false,
  "reader_shard_boundary_positions_checked": 1004,
  "complete_epoch_samplers": [
    {
      "epoch": 1,
      "rows": 513770,
      "updates": 8028,
      "tail": 42,
      "index_sha256": "47457bfef5efe4c5c58b65eab3581efaeebcd00005e21e95003afa87d679a45d"
    },
    {
      "epoch": 2,
      "rows": 513770,
      "updates": 8028,
      "tail": 42,
      "index_sha256": "f7d34e018f3fbd667d23929dd001a5ee092f8dce2c4fbc2c6ec6b187e062f33b"
    }
  ],
  "engineering_groups": [
    {
      "samples": 64,
      "index_sha256": "8a79787ada37dedd928686cb563b472bca3c656c37cae49e0331d6ccac7e4e0d",
      "max_context": 373,
      "max_target": 2
    },
    {
      "samples": 64,
      "index_sha256": "7a4644928f3a08db905254fd7e5e53ef19a46d932a2ecd372b45462413a82619",
      "max_context": 179,
      "max_target": 2
    }
  ],
  "compact_cached_arrow_bytes": 301765386,
  "gpu_hours": 0,
  "limitation": "CPU authentication and reader/collator/sampler checks only; no 1.7B model loaded, GPU check, SFT or quality result.",
  "elapsed_seconds": 18.66763175651431,
  "finished_utc": "2026-11-13T22:06:42.869802+00:00",
  "artifact_check": {
    "checked_utc": "2026-11-13T22:08:01.078508+00:00",
    "run_sha256": "862a990601de207b591786e589598c3189afea904caae5183977f460633179d9",
    "verified_source_files": 940,
    "all_source_and_code_sha_equal": true,
    "seconds": 1.5504478886723518,
    "no_actual_llm_load_or_forward": true
  }
}
```

以下是共用SFT协议与12项方法差异；其中GPU工程/full训练为未来阶段，本次只执行明确标出的CPU preflight。

# 阶段二新任务SFT、真实GPU检查与调度

实现Git `d4ef641bb3350295a73e80aa1882fa12e63e2c12`。这是原文E3-a/b/c共同训练接口；当前仅两城E3-a given_route数据就绪并入队。旧独立HTP复现不恢复；destination与新b/c的语料、训练仍需等待真实编码及全量核验，不能宣称已经运行。保持完整冻结数据、单seed42。

## 来源与样本

一个样本是一条完整trip的独立任务。Chengdu TRAIN/VAL/TEST516534/26058/60288，Porto513770/24223/59778。只对TRAIN进行优化；VAL/TEST仅认证文件来源，没有计算loss、调参或生成。源任务语料必须completed，全部原数据/分区/RQ/corpus/代码/词表/输出SHA、完整唯一ID、所有文本/token/答案边界经过独立终态passed验证。given_route还要求TRAIN逐trip的prefix/target/context与完整成本审计一致。完整源方法见 `stage2_task_corpus_protocol.md` 和 `stage2_terminal_data_verification_protocol.md`。

E3-a复用已完成原RQ的实际答案；b/c须来自各自100epoch真实冻结新模型。共同system和最终request、共享扩展词表不变。输入为保存的int32 token ID，完整assistant前缀不监督，只有实际答案+EOS监督；右侧EOS padding的attention=0、labels=-100。没有截断、丢样本或新增视图。GPS/时间/道路的归一化和token支持继承真实源；本训练不运行RQ或GPS decoder。给定路线是此任务明确公共条件，不能当作未知OD生成或前缀预测的合法输入。

## 模型、初始化与训练

固定本地 `/workspace/guozuyu/htp_models/Qwen3-1.7B`，全部config/tokenizer/safetensors文件SHA记录并在结束重验。Transformers4.57.6、PEFT0.17.1来自冻结uv环境，不改依赖。加载BF16基础模型，SDPA、use_cache=False；按共享实际词表 `resize_token_embeddings(..., mean_resizing=True)`，seed42，与原HF默认初始化一致。区分基础模型vocab容量与基础tokenizer实际长度，部分原未使用位置可能由新增token占用；完整added ID顺序保留。

LoRA r16、alpha32、dropout0.05，q/k/v/o/gate/up/down projection；仅LoRA与全部新增token的TrainableTokens delta可训练，其他参数冻结。基础embedding与LM head必须tied，PEFT保持新增行的共享语义。所有可训练参数显式FP32，基础BF16，前向BF16 autocast；gradient checkpointing为nonreentrant。

两epoch，microbatch2，每完整update最多32个microbatch，有效64条；末尾仍保留真实样本，不drop或复制。每epoch独立CPU torch.randperm，seed42+零基epoch，与模型dropout的全局RNG分离。Chengdu每epoch8071updates、末尾54条，合计16142updates/1033068样本遍历；Porto8028/42，合计16056updates/1027540样本遍历。逐epoch记录完整唯一覆盖与顺序SHA，逐update记录样本数、真实监督token数和索引SHA。不存在基于验证集的early stopping。

AdamW lr5e-4、wd1e-4、betas(0.9,0.999)、eps1e-8；参数分组沿HF Trainer规则，bias/各类norm不衰减，其他可训练参数衰减。全局梯度clip1。线性scheduler，warmup=ceil(0.05*全部两epoch update数)，由0开始；不为了2步检查加大学习率。基础权重、训练产物等只留远端。

## 损失与等价节省

一个optimizer update的损失为所有真实答案+EOS位置的交叉熵之和，除以该update跨所有microbatch的真实监督token总数。每个microbatch的loss都用同一分母，backward后不再除以梯度累积次数；尾组用自己的实际token分母。无额外loss、无label smoothing，无prompt loss。

Transformer仍处理完整prompt和answer并保留prefix的反向传播，只在LM head之前取出 `hidden[:, :-1][labels[:, 1:] != -100]`。这去掉本来无监督位置的巨大词表logits，不改变目标、softmax词表或监督位置；不裁输入或减少答案。FP32 cross entropy，NaN/Inf或梯度/参数非有限立即失败并保留独立输出。

测试使用实际Qwen3实现的CPU小模型、LoRA和tied TrainableTokens：完整HF前向与答案位置head在普通/gradient checkpointing模式的loss及每个可训练参数梯度一致；不同长度microbatch的token归一化与大batch一致。CPU等价不冒充真实1.7B GPU等价，后者由独立工程运行验证。

## Checkpoint与工程检查

每500updates及每个完整epoch保存独立checkpoint目录，不覆盖。只保存全部LoRA/新增token行、优化器、scheduler、Python/NumPy/Torch/CUDA RNG和精确progress；checkpoint SHA和config/data/code完整contract写JSON。冻结基础embedding不重复保存，新增行由TrainableTokens delta完整保留。加载仅接受本地自己产生、SHA认证的checkpoint（NumPy RNG需要受信pickle）。最终adapter用safetensors保存，连同完整tokenizer和shared vocabulary。CPU测试已验证最终adapter在新建相同基础模型后精确恢复eval logits。

完整训练入口尚无自动resume CLI；不能把保存文件或工程回放当作完整中断续训已验证。发生实际失败先保留并检查，再按独立attempt实现/验证续训，不覆盖旧输出。

真实工程运行只在独立空闲GPU进行：完整真实TRAIN中按context长度稳定排序取最长64条，按target长度取最长64条，两组可重叠，均不截断。先对第一组前两条比较真实1.7B dense与答案位置loss（eval，无dropout，rtol/atol2e-4）；再用正式训练器做两次optimizer update，保持完整训练的学习率计划。第1步后保存checkpoint，第2步后保存全部可训练参数参考，释放原GPU模型/优化器，再重新加载基础模型及checkpoint，重放第2步。全部adapter/token tensors及loss必须在预设容差内一致（参数rtol2e-4/atol2e-6，loss rtol/atol2e-4），并确认新增token有非零更新。记录峰值allocated/reserved显存。共2个逻辑update、3次物理optimizer执行；仅工程验证，不是完整训练、pilot质量实验或H2。

同城同variant/task完整SFT只能在这个工程运行completed、回放通过、数据/终态核验/config/budget/基础文件/实现SHA全部一致后开始；完整SFT重新seed42初始化，不接续工程权重。完整训练结果只证明任务训练完成；TEST生成、GPS解码/目的地指标、实际推理预算和H2结论仍需后续独立产物。

## CPU预检与队列

CPU preflight不加载1.7B模型，只认证基础文件指纹和完整真实任务来源。通过真实读取器/TaskCollator检查所有分片边界与首尾样本，遍历两个完整epoch的所有索引检查无重复/丢样本，选出真实最长工程组；Arrow缓存仅保留紧凑token列。不能以边界读取检查替代已完成的全语料逐条核验。

两城预检ID为 `stage2_<city>_e3a_given_route_sft_cpu_preflight_seed42_attempt1`，路径 `artifacts/checks/<ID>/run.json`，实际命令/耗时/检查数以该JSON为准。Chengdu33.220秒，1010个边界位置，Arrow580202835字节；Porto24.076秒，1004个位置，687330296字节。两城两epoch完整索引覆盖通过，0GPU小时。测试23项通过；这些结果不是模型训练性能或质量。

新队列 `queue_stage2_sft_20261114_attempt1` 每30秒检查资源与真实/proc argv，只有显存≤100MiB且util≤1%的独立卡，逐GPU锁+启动前复查。已存在output、launch记录或实际同输出进程均不重复，失败不自动重试。当前计划两城E3-a given_route工程与对应完整SFT共4项；输出 `artifacts/stage2_sft/<ID>`。队列不会恢复旧复现，不要求已经训练完b/c才准备合法E3-a共同接口对照。实际GPU运行开始时才新增对应Notion运行卡；队列本身不是实验。

## 方法差异表

| 方法组成 | 原完整HTP/已转换任务数据 | 本次共同SFT接口 | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 完整trip | 完整trip，不抽样的正式训练 | 否 |
| 视图/覆盖 | full_native给定路线；目的地另用prefix80 | 读取已核验对应任务，不构造新视图 | 否 |
| 输入特征/单位 | 文本token ID，源GPS语义已记录 | 完整ID和显式监督边界，共同system/request继承转换器 | system/request是此前已声明共同变化 |
| encoder/downsampling | 原a stride8；b道路内≤8；c道路occurrence | 本训练不运行RQ encoder | 不适用 |
| token支持 | 继承已完成真实编码 | 支持不变，共享扩展词表 | 否 |
| quantizer/codebook | 四层真实RQ | 不重新量化或训练RQ | 不适用 |
| decoder/时间锚点 | 后续GPS重构 | 未执行GPS解码 | 不适用 |
| 初始化/冻结 | Qwen3基础、LoRA与新增token可训练 | 相同超参数；额外29符号为三组共同扩展，可训练参数明确FP32 | 共同词表/精度控制明确 |
| reconstruction/VQ loss | RQ阶段的损失 | SFT无这两项 | 不适用 |
| 新增loss/权重 | masked causal CE | 同一CE，仅移除无监督head行；按整个update监督token归一化 | 计算实现变化，无新目标 |
| 训练数据/超参数 | 完整TRAIN、2epochs、seed42 | 完整TRAIN、micro2/有效64，独立全排列并保留尾组，原AdamW/LoRA计划 | 尾组/实际步数显式固定 |
| 评估对齐/指标 | 下游生成/理解质量 | 当前CPU数据、loss/梯度等价、GPU检查/回放；正式质量待后续 | 工程证据不得代替H2 |

成本限制不变：Chengdu b/c回答token为a的2.518/2.450倍，Porto4.687/4.667倍；相同训练epoch或同一max_new_tokens不是实际同推理预算。后续必须真实VAL测量并预先固定原方案允许的公平比较协议。

