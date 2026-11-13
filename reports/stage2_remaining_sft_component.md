# Remaining full task SFT scheduling

Implementation `9d154187405a02a4ec0725f4a5d00eaa5b371515`; 35 tests passed in 5.96s. Deployed queue attempt2 uv727555/worker727559; true argv/state verified. 10 remaining combinations, 30 stages, no training budget changes. Initial queue attempt1 was rejected by clean Git after report writes during import; no dispatch/GPU allocation. Logs preserved and reports committed before independent attempt2, productionGit f8dba02. Queue failure is not a failed scientific experiment.

Porto real prefix export completed all597771 rows; 293 JSONL hashes/16 source hashes verified, 3322 matching failures retained. Existing task queue started real Porto destination corpus uv723918/worker723921. New board:18 groups+18runs=36 unique IDs,14 data/engineering completed,1 engineering failed,3running. No formal H2. Six actual queues source-pinned; 0/8 idle GPUs.

# 阶段二剩余十组 SFT 与终态核验调度

本组件复用 `stage2_sft_run`、`verify_stage2_sft` 的既有实现，连接已经部署的 CPU 任务流水线。两城 E3-a given_route 已有专属队列，继续由它们管理，不重复派发。新增两城 E3-a destination，以及两城 E3-b/c 的 given_route/destination：10 组合、各 engineering/full/verification 三阶段，共 30 个独立输出。

## 门槛和完整数据

1. 自己的完整任务语料 completed、逐行终态 passed、CPU preflight completed，城市/variant/task/seed42/完整 TRAIN 行数/2epoch 预算/来源与代码 SHA 全部相同。生成语料要求已有完整 TRAIN token 成本核验；目的地语料使用真实 prefix80 编码和独立 road 标签，匹配失败保留。
2. 每组独立执行真实 Qwen3-1.7B engineering：完整 TRAIN 的最长64个上下文和最长64个目标两组，micro2/effective64；两逻辑更新，加独立恢复后重放第二步，共三物理更新。稠密和 answer-only loss 容差2e-4、adapter重放rtol2e-4/atol2e-6，新token参数确实更新。仅工程检查，不是正式子集实验。
3. 自己的上述工程检查 completed 后，full 从原始 Qwen3-1.7B、seed42 重新初始化，不能继承 engineering 权重。完整 TRAIN 两轮、不删样本、不截断、不多seed。Chengdu516534条，每轮8071步，尾批54，共16142步；Porto513770条，每轮8028步，尾批42，共16056步。
4. 自己的 full completed 且完整预算/来源/工程依赖一致后，CPU `verify_stage2_sft` 深度认证所有步骤的索引顺序、token分母、LR、两轮覆盖和loss汇总，checkpoint/adapter/optimizer/scheduler/RNG及来源SHA；BF16 base+精确FP32 adapter加载和公开合成token的有限logits/KV检查。不是全VAL推理或质量评测。

轻量调度门不替代 worker 的深度认证。参考 `stage2_task_pipeline.md`、`stage2_task_corpus_protocol.md`、`stage2_sft_protocol.md` 及 `stage2_sft_verification_protocol.md`。

## 保持不变的训练方法

样本为完整冻结 trip 的单任务 prompt/answer。given_route 提供完整公开道路条件，answer为该 variant 自身真实轨迹token；destination 先裁 `floor(4N/5)` 原始GPS、独立匹配/重编码，输入不含未来道路、终点GPS或标签，目标为完整静态道路词表中的终点road+EOS。全部匹配失败仍保留合法目标与完整任务分母。共享词表，显式assistant边界；prefix标签mask=-100，右padding由mask排除，无截断。

Qwen3-1.7B BF16/SDPA，LoRA r16/alpha32/dropout0.05，q/k/v/o/gate/up/down，新增token行TrainableTokens，FP32可训练参数，其余base冻结；非重入梯度检查点。仅answer位置投影LM head。每次有效64条更新，`L=sum(answer+EOS token CE)/该更新实际有效目标token数`，所有microbatch相加，不额外除累积步数。AdamW lr5e-4/wd1e-4/betas0.9,0.999/eps1e-8，clip1；线性调度、ceil(5%总步数)warmup，初始lr0；固定两轮。每500步及每轮保留独立checkpoint，final adapter保留精度、不做BF16权重合并。全部配置与源码由原runner逐run记录。本调度没有新增loss，不训练tokenizer，不执行GPS decoder。

## 资源与失败处理

每30秒检查；单例 `stage2_remaining_sft_queue.lock`。GPU只用 nvidia-smi 显存≤100MiB、利用率≤1%者；检查真实 `/proc` 模块、cwd、输出及GPU参数，已启动但尚未分配CUDA显存的本项目进程也预留对应GPU。共享逐GPU flock、启动前重新查询 idle、worker持同一锁完成CPU认证并在CUDA分配前再次idle复查。另一个队列若先取得卡，后者只能拒绝/留下失败现场，不能忙卡共跑。外部任务不会被终止。

新队列最多一个自有CPU终态核验，CPU线程1/CUDA不可见；实际看到任何同工作区CPU verifier时等待。既有 E3-a given_route CPU核验队列仍独立，跨队列同时检查的极短启动竞争不提供全局CPU槽原子保证；两者都不申请GPU。新GPU训练线程2；每轮至多启动一个新GPU任务，后续有其他真空卡时可逐轮并行。

检查所有该逻辑ID的历史attempt、输出和launch目录，存在即不重启；真实进程和本队列Popen句柄共同核验，不能凭旧PID/锁判断停止。源码指纹固定，改变则停止派发；启动前clean Git。失败保留原产物/traceback，不自动重试/恢复、不覆盖。先检查真实进程和失败原因，必要修复先commit后独立attempt。现有runner未提供完整full SFT断点恢复CLI，不声称已验证。

## 命名和启动

stem=`stage2_<city>_<e3a/e3b/e3c>_<given_route/destination>`：

- engineering：`artifacts/stage2_sft/<stem>_sft_engineering_seed42_attempt1`
- full：`artifacts/stage2_sft/<stem>_full_sft_seed42_attempt1`
- terminal：`artifacts/checks/<stem>_full_sft_seed42_attempt1_terminal_verification_attempt1.json`

各自同ID `artifacts/queues/<id>/launch.json`、`worker.log`，真实解析命令和环境逐次记录。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.queue_stage2_remaining_sft --output artifacts/queues/queue_stage2_remaining_sft_20261114_attempt2/runtime
```

部署队列/通过代码测试不新增实验卡；实际worker启动或结束才依唯一ID同步。完整VAL推理、GPS解码和评价在完整SFT/终态passed之后独立进行；本队列没有自动TEST步骤。相同训练轮数、1024生成cap不代表实际预算匹配；完整VAL测量并预先固定公平比较协议后才能进行正式H2 TEST。阶段三/四仍按原表逐项检验。

部署记录：attempt1 在导入依赖期间遇到新报告写入，被 clean Git 检查拦下，未派发任何训练/核验、未申请GPU。日志和 `reports/stage2_remaining_sft_queue_attempt1_failure.json` 保留。提交报告后，以独立 attempt2 重新启动；生产Git `f8dba02a0819defd11f7d42e2175a0b39ddfd3a2`、实现Git `9d154187405a02a4ec0725f4a5d00eaa5b371515`。uv727555/worker727559 真实argv、runtime状态均已核验，再继续写报告；没有把首次失败当成GPU实验失败卡。

## 方法差异表

| 方法组成 | 既有单组 SFT/终态 worker | 本次剩余组合调度 | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 完整冻结trip的单任务样本 | 相同 | 否 |
| 视图构造与覆盖范围 | 生成full_native；目的地prefix80先裁GPS | 相同 | 否 |
| 输入特征与单位 | 共享词表的真实离散token/文本 | 相同 | 否 |
| encoder/downsampling | 原Qwen3-1.7B及各自已冻结tokenizer | 相同 | 否 |
| token 时间/空间支持 | 对应E3-a/b/c真实编码 | 相同 | 否 |
| quantizer/codebook | 对应已完成100epoch RQ，SFT中不训练 | 相同 | 否 |
| decoder 与输出时间锚点 | 此步骤未执行GPS解码 | 相同 | 否 |
| 初始化与冻结模块 | 新seed42 base/LoRA/token行，base冻结 | 相同，不能从工程检查暖启动 | 否 |
| reconstruction/VQ loss | 不适用，当前为LLM SFT | 相同 | 否 |
| 新增 loss 与权重 | 有效目标token CE | 相同，无新loss | 否 |
| 训练数据与超参数 | 全TRAIN2epoch/micro2/effective64/seed42 | 相同 | 否 |
| 评估对齐与指标 | 独立工程回放、全训练来源/步骤核验 | 相同，新增调度安全测试 | 仅执行方式 |
