## 2026-11-14 终态成本结果与核验

完整TRAIN 516534，CPU 2234.073秒，0 GPU小时；终态验证passed，Git 99276b632edf132a26cbd2f58e6f1d395ee45510。

| 序列 | target均值 | context均值 | target/a |
|---|---:|---:|---:|
| E3-a | 65.075089 | 267.366359 | 1.000000 |
| E3-b | 163.858559 | 366.149829 | 2.517992 |
| E3-c | 159.455819 | 361.747089 | 2.450336 |

验证报告：`artifacts/checks/stage2_chengdu_token_budget_terminal_verification_attempt1.json`；完整方法/12项差异表：`docs/stage2_terminal_data_verification_protocol.md`。
全部ID/逐行公式/统计/source-output-native SHA与词表原子性通过。实际预算不同，无LLM生成、GPS解码或H2质量结论。同推理预算路径须真实模型VAL测量和预先固定公平协议。

以下为启动时方法与历史记录。
# stage2_chengdu_full_train_token_budget_seed42_attempt1

Snapshot: 2026-11-13T18:48:20.246565+00:00

Status: running; processed rows (last persisted batch): 17408; Git: aecfc7d70b308401216dcbfca629956856e08d2e; seed42; CPU / 0 GPU hours.

Notion: https://app.notion.com/p/417c24a261be81228c59ce779c4fc874

Output: `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_text/stage2_chengdu_full_train_token_budget_seed42_attempt1`

Log: `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/queues/stage2_chengdu_full_train_token_budget_seed42_attempt1/worker.log`

```sh
uv run --frozen python -m htp_reproduction.stage2_token_budget --city chengdu --model /workspace/guozuyu/htp_models/Qwen3-1.7B --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_text/stage2_chengdu_full_train_token_budget_seed42_attempt1
```

Thread environment: {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false"}

Tests: 58 passed / 4 existing Transformer warnings (7.03 seconds). Initial pure-vocabulary fixture omitted runtime num_roads; corrected before experiment launch. No audit rerun.

No final token ratios, LLM forward/training/generation, GPS decoding or H2 result yet. Check live run.json for later state.


本协议属于 E3-a / E3-b / E3-c 的共同准备工作，不是 H2 正式结论、LLM 训练或生成。独立 HTP 复现已按用户要求取消；只读取已经完成并校验的原始 RQ / corpus。保持完整冻结数据和单 seed42，不用样本缩减替代完整实验。

## 数据、序列与来源

一个样本是完整原始 TRAIN trip，Chengdu 516534 条、Porto 513770 条。采用现有冻结 partition，原始 trip ID 与官方 corpus 一一校验，按 native dataset 原顺序逐条处理，最终验证完整唯一 ID 集。VAL / TEST 不参与本成本审计的计数或选型；来源认证会读取其分区元信息与原始文件指纹，但不编码其样本。冻结分区的局限沿用原记录，不宣称道路或所有时间完全隔离。

使用已认证 `artifacts/stage2_native/{city}_20261114_attempt1`，full_native、earliest occurrence 对齐；不重新匹配、不重采样、不删除点。时间单位为秒；GPS 仅用于检查有效点数，审计不做坐标变换、归一化、encoder forward 或 GPS 解码。包含空道路和重复路段，空道路保留显式 marker。与 E3-c 全量训练使用同一 occurrence 规则，另一规则保存在原缓存，不据 TEST 选取。

E3-a 读取已完成全量官方 TRAIN corpus 的真实 `answer`，先检查 SHA、完整 ID，再检查每行 ceil(N/8) 个 RQ tuple 和三次 stride2 的长度奇偶类别。它仍为全轨迹 stride2×3 的原 encoder 表示，不是预切互不重叠 8 点块。

E3-b 按道路 occurrence 切开，每个非空 occurrence 再连续分成最多 8 个原始点的块；E3-c 每个非空 occurrence 一个块。空 occurrence 零个 RQ tuple。输入点 i 归属其入边时间区间 [t(i-1),t(i)]，第一个点贡献零秒；E3-c 时长码为预注册 log1p(0..3600 秒) 的 16 档，极值裁剪到 0..15。每块输出一个四层 RQ tuple，原四层词表 32/64/128/256，维度64；这里只统计其串行长度。占位 code=0 仅临时构造文本，所有码值都必须被真实 Qwen tokenizer 认证为单 token，连续相邻仍为两个 token。不得把占位串保存为语料、用于 SFT 或称为真实模型预测。

## 共享词表与任务边界

使用本地 Qwen3-1.7B 的实际 tokenizer，不下载或加载大模型权重。三个 E3 组使用同一词表并保持添加顺序：原四个 envelope、8 个长度类别、4 层 480 个码、所有静态 road token，随后追加 `<traj>`、`<seg>`、`<empty>`、`<end>`、n1..8、dur0..15、`<match_failed>` 共29个。原 token ID 顺序保持，所有组新增 embedding 行数量相同；后续初始化策略须再记录，此次未初始化 embedding / 未拟合任何参数。

给定路线任务保留原官方 `desc` 的全部公共条件字节：完整给定路段、路名、出发时刻、期望行程时长、静态路长、采样 cadence。仅统一替换最终请求语句，三个组使用同一新 system 指令。这两处文本变化相对旧 HTP 必须作为共同控制变化记录，不能说原提示词完全不变。

目的地任务接口只接收已独立重匹配、重编码的 prefix80 字典，原始完整路线、完整时长、未来 GPS 或 destination label 不参与 prompt。a 输入前缀 road tokens + 原格式 RQ；b/c 输入前缀交错文本。独立 label 模块提供单个目标 road token。确认的匹配失败对三组均使用同一 `<match_failed>` 输入并保留所有行；异常或未完成编码不能伪装成匹配失败。此审计不运行目的地任务。

SFT 接口构造明确的 system / user / assistant 边界与空 THINK 序列，先独立编码完整 prefix，再独立编码 answer + EOS，同时要求全串编码等于两段拼接。用户文本中出现 THINK 不改变边界。loss labels 仅 assistant answer + EOS 可见，其余 -100；右 padding 为 EOS token ID、attention 0、label -100。超过指定 context capacity 直接失败，不能截断或丢行。本次未计算任何 SFT loss；未来采用逐监督 token 交叉熵，具体跨 batch 归约与优化预算须在训练协议中固定。

## 计量公式与判定

用真实 tokenizer 批量1024、不截断、不 padding，对每条完整 TRAIN 计数共同 prompt、answer+EOS、全 context。a 采用真实原答案。b/c 精确符号数为 `2 + 2*道路occurrence数 + 空道路数 + 5*非空块数`，再加一个 EOS；逐行验证实际 tokenizer 长度相符。保存每行 trip ID 和计数数组，不保存临时字符串。报告 mean/min/max/p50/p90/p95/p99、b/c 相对 a 的总 target/context token 比例、RQ tuple 数、空路段数与超过 base config context capacity 的条数。

额外诊断量 `target*prefix + target*(target+1)/2` 是逐 decode attention pair 计数代理，不是实测 GPU 时间、FLOPs 等价或完整模型成本。词表维度在三个组相同。真实编码后的 b/c 还必须复核本计数；实际 LLM 生成长度、错误语法、提前 EOS 与运行速度尚未知。

审计通过标准：全 TRAIN 无缺失/重复，source/hash 不变，所有 special tokens 原子化，逐行长度等式通过。该标准仅验证审计工程正确性。`actual_budget_matched=false`、`formal_hypothesis_result=false`。相同 max_new_tokens、padding、额外重复输出或人为降低 baseline 效率均不能声称实际预算相同。H2 原文的同预算质量条件仍待可复现预算协议和真实生成/理解实验检验。

| 方法组成 | E3-a 对照 | E3-b / E3-c 与本次审计 | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 完整 TRAIN trip | 相同全部 trip | 否 |
| 视图构造与覆盖范围 | 全 native GPS | 相同全部点；按道路 occurrence 分块 | 覆盖不变，分组改变 |
| 输入特征与单位 | 原 lon/lat、秒时间与 route | 仅计数/分块使用，未输入模型 | 本次未 forward |
| encoder/downsampling | 原全局 stride2×3 | b 路内≤8点；c 路段聚合；本次不执行 encoder | 正式架构变化，审计未训练 |
| token 时间/空间支持 | ceil(N/8) tuple | b 每≤8点块，c 每非空 occurrence；保留空路段 | 是 |
| quantizer/codebook | RQ 32/64/128/256、dim64 | 相同；零码只作原子 token 计数占位 | 不声称拟合或比较码值 |
| decoder 与输出时间锚点 | 原 decoder | 未执行解码，不产出 GPS | 不适用 |
| 初始化与冻结模块 | 已完成原 corpus 实际码 | 不加载 RQ/LLM 权重；无可训练参数 | 不适用 |
| reconstruction/VQ loss | 历史训练已有记录 | 此次未计算 | 不适用 |
| 新增 loss 与权重 | 无 | 无 | 否 |
| 训练数据与超参数 | 全 TRAIN、seed42 | CPU 确定性全扫描、batch1024，0 epoch/optimizer/GPU | 非训练 |
| 评估对齐与指标 | 同 trip ID | 实际 tokenizer 的 target/context 成本逐 trip 对齐 | 是，工程成本诊断 |

## 运行与产物

Git 提交后才启动独立 attempt；失败目录原样保留，修复需新 Git + 新 attempt。uv frozen 环境，依赖不变。每城命令：

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
uv run --frozen python -m htp_reproduction.stage2_token_budget \
  --city CITY --model /workspace/guozuyu/htp_models/Qwen3-1.7B \
  --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_text/EXPERIMENT_ID
```

保存 run.json、共享 tokenizer/词表、lengths.npz、源码/base tokenizer/source/output SHA、elapsed、逐批进度及 traceback。大数组和真实 corpus 均仅留远端；本地与 Notion 只同步小报告、配置、Git、命令、指标、局限与下一步。测试用真实 tokenizer 验证原词表顺序、legacy 拼接、内部 THINK 无干扰、EOS监督、padding、前缀 label 隔离以及不同码值的成本不变性。
