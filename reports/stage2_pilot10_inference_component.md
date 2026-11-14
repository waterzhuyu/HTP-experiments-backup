# 10% VAL推理与目的地评价组件记录

实现 Git `f03b87181caa2b954556407d41c770be4059e413`。85项相关测试16.32秒通过，无warnings，首次组件24项9.65秒通过；两个CLI帮助通过。仅组件夹具验证，没有实际生产10%推理/评价或新增运行卡。

测试命令：
```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' uv run --frozen pytest -q tests/test_stage2_pilot10_inference.py tests/test_stage2_pilot10_sft_source.py tests/test_stage2_inference_core.py tests/test_stage2_inference_inputs.py tests/test_stage2_destination.py
```

2026-11-14T06:46:38.304122+00:00 实查：ChE3c pilot10 attempt2 51/100epoch、1335updates；真实argv/cwd/父进程与源码SHA通过，队列1launch、0/8空闲。epoch checkpoint SHA `dabd8fa49cda9d04ee865a57d51698a5d2328756fb010f44ed55eaf08c935b9d`通过，仅SHA未tensor重载/resume。旧full队列/训练继续政策停止。

局限：

- Real tiny-Qwen CPU17 generation +1025 destination forward,1024+1 shards, raw writer/consumer/evaluation exercised; full upstream RQ/SFT/task/population/Git authentication and real1.7B construction replaced in integration fixture.
- Actual Qwen tokenizer length proof on3synthetic trips and six city/variant fixture combinations; no production full selected TRAIN cap audited yet. Own SFT target vector and canonical IDs must match at runtime. Placeholder zero codes only ephemeral text length proof, never model training input.
- Hidden answers changed without changing real tiny-model generation; predictive text/IDs/EOS/cap/batch journals checked, not independent replay of production logits/sampling.
- Selected TRAIN road support and selected VAL endpoints tested with synthetic label sources. Old full-TRAIN support is ignored; original matching error persists. TEST label arrays never loaded.
- Missing-CPU-terminal preCUDA refusal tested with stubs, not realGPU; no actual production10% SFT/VAL/GPS quality. No newqueue/retry/resume. Historical nativecache training-time pin limitation persists.
- GPS generation decode/quality evaluation adaptation and remainingStage3/4/fair-compute scientific numerical gates still pending.

# 阶段二 pilot10 VAL 推理、独立预测消费和目的地评价

这是独立组件实现协议，不是已完成的小样本实验。只覆盖用户指定固定 10% TRAIN/VAL、seed42；TEST 和全量派发均关闭。生产模型未完成时不能启动本入口。没有新调度队列、重试或 resume。

## 数据与来源门槛

每城整 trip 为单位，沿 `stage234_pilot10_seed42_v1`，原 TRAIN/VAL 内 SHA256(policy|city|split|traj_id) 排序取 floor(N/10)，canonical traj_id 升序。成都 TRAIN51653/VAL2605、Porto TRAIN51377/VAL2422；所有表示和任务共用同城 ID。原用户隔离保留，不缩每条 GPS。原分区可能共享静态道路；不声称道路隔离。

`stage2_pilot10_inference_source.authenticate` 要求显式 city/variant/task、自己的 tokenizer/population/encoded/task corpus/逐行 task terminal、SFT run 和 passed CPU SFT terminal；目的地还需自己已绑定的 matching/labels。通过 `Pilot10SftSource` 重建本 SFT 两轮选中 TRAIN canonical ID/监督 token/LR/checkpoint/producer Git 认证，并通过 `require_terminal_verification` 核对 CPU1.7B 加载和合成 forward/cache 证据。缺少任一自身来源即拒绝。没有 full-TRAIN 或 E5 模型门槛。给定路线入口拒绝目的地 matching/labels 参数。

来源认证可检查已保存任务答案以证明 SFT 数据，但模型只收到构造边界之前的 prefix input IDs/attention mask/positions。不传真实答案、target length、终点、GPS。完整选择集包括失败匹配行，不能筛掉困难样本。原 Qwen tokenizer、共享 token IDs、提示词、assistant boundary、额外词表和 EOS 保持一致。

## TRAIN-only 公共生成容量

显式绑定两城 pilot manifest（CLI 默认是已冻结的两个 population attempt1）。当前模型的 manifest 必须与对应 cap manifest 相同。分别重新验证 `PilotNativeDataset(city, manifest, 'train')` 的确定性选择和选中 TRAIN 归一化，核验当前 native cache SHA。只处理所选 TRAIN 的点数、原道路 occurrence 和时间，不使用旧 full-TRAIN 成本文件、答案、RQ code 或训练权重；不扫描 VAL/TEST 的长度。

用各城真实共享 Qwen tokenizer 验证全部 RQ/road/length/duration 特殊符号独立与拼接均为单 token。每个选中 trip：E3-a 按 ceil(N/8) 个四层零值 RQ tuple、原 stride parity 和原标点构造临时文本；E3-b/c 按原 road_blocks/empty-road/支持符号序列构造临时零值文本。零值只证明长度，既不保存为语料也不做模型输入。B/C 实测 token 数须等于 `2 + 2*road_occurrences + empty_roads + 5*nonempty_blocks + EOS`。对当前 SFT 的每条真实 TRAIN target_tokens 逐项等值校验，包含 canonical IDs，而非只比较均值或最大值。

公共 `max_new_tokens = 256 * ceil(max(两城×E3-a/b/c 共六个选中 TRAIN answer+EOS 最大值)/256)`。记录每组真实分母、最大值、ID 和长度数组 SHA；不预先宣称数值为1024，生产执行后才有实际值。两城数据 loader 的父来源元数据可能含 TEST 路径/SHA；不读取 TEST 样本或 labels 数组。源训练当时 native-cache manifest 未单独 pin 的历史局限仍在，当前 SHA 不能证明历史未变。

cap 是输出容量，不是 token/FLOPs/时间公平配对。`actual_budget_matched=false`，正式比较数值 gate 尚未冻结。同 epoch、padding 或相同 cap 均不构成同实际预算。

## 真正模型执行

`stage2_pilot10_inference_run` CLI 只允许 validation，全选中 VAL，batch16，保留不完整尾批；不截断 prefix，prefix+cap 超 context 抛工程错误。seed42 采样：temperature0.7/top_k20/top_p0.95/do_sample true/单 beam/单返回/repetition_penalty1/min_new_tokens0，继承已认证 base 的 EOS/bos，pad 为 tokenizer EOS。完整配置保存，实际继承 config 另存。

从自己的完整10%两轮 SFT 重新构造 BF16 Qwen3-1.7B base、精确 FP32 LoRA/TrainableTokens adapter；冻结 eval，禁 gradient checkpoint，KV cache 开启，不 merge、不更新参数。GPU autocast BF16。共享逐GPU锁、初始 idle 检查和所有CPU认证/模型加载完成后的 preCUDA idle 复查；只显存≤100MiB且利用率≤1%。真实 argv 在导入时已预留 GPU，由外部监控判定。CPU计数/推理入口2线程；评价CPU1线程，GPU不可见。

给定路线保存所有实际生成 ID、原公共 route、解码文本、首个 EOS、触 cap 标志；只移除首 EOS 后的 batch padding。无 EOS 且达到 cap 的输出全保留。工程异常记录 failed，不当作模型无效。未执行 GPS 解码，点数/时间/GPS 不在此处用真值修复。

目的地只做一次 next-token 分布，在完整静态 road 词表上排序 top5，等值按更小 road ID；未见道路仍可输出。另存条件 road log probs、全词表 road 概率总质量和 unconstrained top1 是否 road。它不是采样生成。

每1024行独立 Parquet 分片及尾片，批日志存 ID SHA、未padding prefix token、padding slots、实际 emitted tokens、同步 GPU forward/generate 秒数。load/认证和最终全部墙钟时间另计；单条生成 tokens 包含 EOS、排除其后 batch padding。无效/失败行不减分母，不补采样。

## 独立预测消费与目的地指标

`Pilot10PredictionSource` 由调用者显式提供 SFT、SFT CPU terminal、全部 task/tokenizer/population 源和 cap populations；重认证自身 SFT/CPU gate、重新计算 TRAIN cap 与实际 SFT target 长度、producer Git 全部源码SHA、实际 base generation config、所有输出清单和 SHA、1024+尾、canonical VAL ID。逐行核对 prefix长度、matching status、原公共 route、ID→text、EOS/cap；完整耗尽才核对 batch 日志 ID/token/padding/time 和汇总。不是独立重跑模型 logits 或 sampling。

`stage2_pilot10_destination_evaluate` 先认证已 completed 的真实预测，再加载独立 label 来源：沿旧标签的真实SHA/producer Git验证，选中 TRAIN 只读 road IDs，选中 VAL 取 ID/road/endpoint；不读取 TEST label 数组。静态道路中点是投影弧长中点，不按任何终点拟合。原大 NPZ 在远端可物理读取整父数组，指标和支持统计只选择固定 pilot IDs。

共享 `DestinationMetrics/evaluate_rows`：完整VAL Acc@1/5、预测top1道路静态中点到真实终点的 Haversine 距离（米），并分别报告匹配成功/失败诊断；所有失败前缀保留完整主分母。road未见统计重新由选中 TRAIN bincount 得出，忽略旧 full-TRAIN support；另报 unconstrained top1 road rate/accuracy 和 mean road probability mass。不声称重跑 FMM，labels 继承原匹配误差。

## 12项差异表

| 方法组成 | 原阶段二全量入口 | 本组件 | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 整trip | 同，固定10%整trip | 数量变化 |
| 视图构造与覆盖范围 | given_route native；destination prefix80先裁后FMM | 同；仅选中 TRAIN/VAL | 分母变化 |
| 输入特征与单位 | LLM整数token，静态road IDs | 同，显式prefix边界 | 无 |
| encoder/downsampling | 自己E3-a/b/c100epoch模型 | 自己100epoch10%模型；推理不运行RQ encoder | 来源变化 |
| token时间/空间支持 | E3-a三stride2；B8点块；C road持续时间 | 同原各variant；零值仅长度证明 | 无 |
| quantizer/codebook | 四层32/64/128/256，dim64 | 同原模型；LLM不重做量化 | 无 |
| decoder与输出时间锚点 | raw文本/road排名，另做GPS | 同，未执行GPS解码 | 无 |
| 初始化与冻结模块 | 自己全量两轮SFT固定base+adapter | 自己10%两轮SFT，精确加载全冻结 | 来源变化 |
| reconstruction/VQ loss | inference不计算 | 不适用，无loss/optimizer | 无 |
| 新增loss与权重 | 无 | 无 | 无 |
| 训练数据与超参数 | 全TRAIN SFT，VAL批16seed42 | 选中TRAIN SFT；相同VAL推理参数；cap只从选中TRAIN拟合 | 分母和cap来源变化 |
| 评估对齐与指标 | 全VAL IDs，原全TRAIN道路支持 | 固定10%VAL IDs，完整失败分母；道路支持只选中TRAIN | 分母和support变化 |

## 命令与验证边界

所有生产运行必须先提交实现，再 `uv run --frozen python -m htp_reproduction.stage2_pilot10_inference_run --city <city> --variant <E3-a/b/c> --task <given_route/destination> --sft-run <own10_sft> --verification <own10_sft_cpu_terminal> --tokenizer <own100epoch10_tokenizer> --manifest <own_population> --encoded <own10_export> --corpus <own10_task> --task-verification <own10_task_terminal> --chengdu-manifest <Ch_population> --porto-manifest <Po_population> --split validation --gpu <idle_physical_gpu> --output <new_owned_attempt>`；CUDA_VISIBLE_DEVICES须与gpu相同，目的地附 `--matching <own_prefix_match> --labels <independent_labels>`。不提供测试集/全量选项。

评价同样显式来源参数，改模块 `htp_reproduction.stage2_pilot10_destination_evaluate`，task固定destination，加 `--inference-run <completed_raw>`，省split/gpu，CUDA_VISIBLE_DEVICES空且 OMP/MKL/OPENBLAS=1。所有 output 预先不存在，成功/失败保留，禁止自动覆盖重试。

测试涉及真实 tiny-Qwen CPU17生成和1025目的地forward/1024+1尾片，隐藏答案变化不改变生成，真实 writer→独立reader→目的地评估；同时含错误population/source/config/Git/SHA/ID/route/text/账目拒绝、真实Qwen tokenizer三合成trip六组长度及自己的目标等值检查、TRAIN支持与VAL端点独立选择。完整RQ/SFT/人口/任务/1.7B来源在预测集成夹具中显式替代；GPU路径拒绝用stub，无生产CUDA/1.7B或真实pilot VAL推理/指标。组件测试不新增实验卡，不证明科学假设。GPS解码/质量评价、阶段三四与公平比较数值gate待后续实现。
