# Full task CPU pipeline deployment

Code: `7b04ff76e96d5d16bc141e87092b3b1ecb824b76`; 25 tests passed in 7.40s. Queue uv713021/worker713025 verified with real argv; one CPU worker maximum, 30-second dependency checks, 10 remaining combinations/30 stages. Existing E3-a given-route outputs excluded. No experiment result for queue/tests.

Current real change: Chengdu prefix matching completed all 602880 trips (414 failures retained), verified 296 chunks/1480 files plus 12 sources. Existing encoding queue launched Chengdu prefix export uv712845/worker712848 alongside Porto. New board has 18 groups + 17 actual runs = 35 IDs, 13 completed data/engineering, 1 engineering failure, 3 running; formal H2=0.

No real new full SFT or generated metrics yet. Remaining 10 combinations GPU scheduling is next; full VAL cost measurement before fair TEST comparison.

# 阶段二真实编码到完整任务语料的 CPU 调度

本组件只调度既有实现，不改变模型或训练预算。覆盖两城 E3-a 目的地，以及两城 E3-b/c 的 given_route、destination，共 10 个组合、30 个独立阶段。两组已经完成并核验的 E3-a given_route 不在队列中。

## 依赖与唯一输出

每个组合依次执行：

1. `stage2_task_corpus`：完整真实编码完成后构建所有 TRAIN/VAL/TEST，1024 行 Parquet 分片；冻结共享 Qwen3-1.7B tokenizer，不加载 LLM 权重。
2. `verify_stage2_task_corpus`：重新读原始来源、真实编码与独立标签，逐行重建文本和 token，核验全部 ID、边界、输出与来源 SHA。given_route 额外要求已有完整 TRAIN token 成本核验，destination 不使用该生成成本表。
3. `stage2_sft_run --mode preflight`：仅 CPU 验证完整 TRAIN 读取、分片边界、两轮全量索引排列和有效 batch64 尾批；不加载或训练 1.7B 模型。

stem=`stage2_<city>_<e3a/e3b/e3c>_<given_route/destination>`；产物分别为：

- `artifacts/stage2_tasks/<stem>_full_corpus_seed42_attempt1/`
- `artifacts/checks/<stem>_task_corpus_terminal_verification_attempt1.json`
- `artifacts/checks/<stem>_sft_cpu_preflight_seed42_attempt1/`

每阶段另有同 ID 的 `artifacts/queues/<id>/launch.json` 和 `worker.log`。城市为 chengdu、porto；完整分区分别 516534/26058/60288 和 513770/24223/59778。seed42 固定，不采样、不截断、不删失败行。不是新的正式 H2 结果。

## 输入与任务语义

given_route 使用给定完整道路条件，输出自身真实全轨迹编码；E3-b/c 不能使用成本扫描的占位码。destination 使用 `floor(4N/5)` 原始点先裁剪、再独立 FMM、再冻结自身 tokenizer 编码的 `prefix80` 产物。先构造仅含前缀的 prompt，再按 trip ID 合并独立目的地道路标签；不得读取未来路线或把终点 GPS 放入 prompt。匹配失败保留 `<match_failed>`、合法道路标签和全量分母。目标为 answer+EOS，assistant prefix 全部 mask；无 padding 截断。共享词表、编码细节和 SFT 定义见 `stage2_sft_protocol.md` 及已有 task corpus 实现；本组件未执行 GPS 解码。

## 资源、不可变性与调度条件

队列每 30 秒检查，仅一个 CPU worker；CUDA_VISIBLE_DEVICES 为空，OMP/MKL/OPENBLAS/RAYON 各 1、TOKENIZERS_PARALLELISM=false。现有两槽编码队列和 GPU 队列继续独立工作。

单例 flock；扫描真实 `/proc/*/cmdline` 和 cwd，uv 启动器和 Python 子进程按绝对输出路径去重，同时保留自己的 Popen 句柄。运行中的 corpus/verification/CPU preflight（包括非本队列发起者）都会占用这个槽；不会把 GPU SFT 进程当成 CPU worker。无输出路径的匹配进程也阻止启动。

输出目录、launch 目录或该逻辑 ID 的任意 attempt 历史存在时一律跳过，不覆写、不自动重试。失败上游不解锁下游；仅生产者 completed 不等于核验 passed。调度前再次检查进程、历史、依赖和 clean Git。队列固定全部相关来源 SHA；变化后停止调度，由监控检查并明确记录修复。轻量依赖门只决定是否可启动，worker 仍须完成深度数据认证。启动之后异常仍保留 attempt 现场。

启动命令：

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.queue_stage2_tasks --output artifacts/queues/queue_stage2_tasks_20261114_attempt1/runtime
```

GPU 工程检查、全量 SFT、终态验证和 VAL 推理仍各有独立依赖；本队列结束不代表那些步骤完成。未改为多种子，未恢复旧 HTP 复现。

## 方法差异表

| 方法组成 | Baseline：既有 task/verify/preflight 手动运行 | 本次实验调度组件 | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 冻结整条 trip，一个任务样本 | 相同 | 否 |
| 视图构造与覆盖范围 | 生成 full_native；目的地原始前 80% 独立编码 | 相同 | 否 |
| 输入特征与单位 | 真实离散 token/文本，原 GPS 经已认证编码 | 相同 | 否 |
| encoder/downsampling | 各自 E3-a/b/c 已完成 tokenizer | 相同，只消费完成产物 | 否 |
| token 时间/空间支持 | 各自已注册支持与序列 | 相同 | 否 |
| quantizer/codebook | 自身冻结 RQ 权重与真实码 | 相同 | 否 |
| decoder 与输出时间锚点 | 本步骤未执行解码 | 相同 | 否 |
| 初始化与冻结模块 | 共享 tokenizer 固定；不载入 LLM | 相同 | 否 |
| reconstruction/VQ loss | 不适用，CPU 数据准备 | 相同 | 否 |
| 新增 loss 与权重 | 无 | 相同 | 否 |
| 训练数据与超参数 | 全量分区 seed42；预检两轮有效 batch64 | 相同；单 CPU worker、自动依赖调度 | 仅执行方式 |
| 评估对齐与指标 | 全 ID/逐行文本与 token/SHA/索引覆盖 | 相同；增加调度安全单测 | 仅工程检查 |
