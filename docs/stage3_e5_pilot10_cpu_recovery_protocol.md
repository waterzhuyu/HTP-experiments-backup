# E5 pilot10 CPU88：一次明确审阅的产物接纳与独立调度

## 原因与范围

旧 `queue_stage3_e5_pilot10_cpu_20261115_attempt1` 在第三工序真实 passed/exit0 后停止：计划的 encoding_check 清单有45项，而执行入口的完整清单有46项，唯一遗漏为 `stage3_e5_pilot10_encoded_source.py` 本身。公共45项SHA一致，完整46项current/producer Git一致。旧控制器、计划、日志、worker产物和缺失receipt状态均保持原样。

新 `queue_stage3_e5_pilot10_cpu_recovery` 只支持明确登记的 attempt2，采用同一88个job、相同依赖、原始worker和命令。原先两个成功receipt继续使用；第三个已通过worker只做来源及机械证据接纳，在**新控制器目录**写 `reviewed_existing_worker_adoption.json`，不重执行worker，也不补造旧目录completion_receipt。剩余85个ID不变，必须全部没有历史产物才能接管。禁止原队列重启、自动重试、resume、GPU/SFT训练/VAL推理/GPS/TEST/full派发。

## 精确入口清单与凭据

等待控制器不import Torch。它以每个实际执行模块为起点，按原worker `code_paths(entry)` 的相对import、4个上游Python文件及5个配置/环境文件计算完整清单，不能拿consumer import的writer SOURCES替代consumer入口。六种worker清单为34/45/**46**/55/57/63；review精确绑定全部键和值。除新增consumer入口外，旧计划其余内容必须相同。不是放宽为子集认证。

新review先Git提交并clean，kind=`explicit_e5_pilot10_cpu_receipt_recovery_review`。绑定新controller/output、原88job、两个已有成功ID、第三唯一接纳ID、剩余85ID、95项controller源码/config闭包、全部六类worker完整SHA、原stop审计及完整机械文件SHA、第三worker完整source_sha256。review自身另由运行时Git/current SHA认证并加入96项运行pin。所有release/retry/restart/full/TEST/GPU权限false。

启动时同singleton和sharedCPUslot独占，重新认证：旧停止原因/3launch/2receipt/原94源码、10项stop冻结清单、前3工序run/launch/observation/log/exit及前2receipt、实际argv/parent/start_ticks退出、每工序完整合同/producerGit/current源码；三个工序source_sha256取一致并集全部只读hash，不加载PT或重新编码。来源核验后再次核机械证据。旧第三receipt必须一直不存在，随后创建新adoption凭据。每轮继续检查小型冻结文件、运行pin、receipt、所有历史和真实/proc；大型来源的启动SHA核验不冒充每30秒全量重哈希，后续worker继续执行自身完整深度认证。

## 调度与失败行为

CPU1，显式空CUDA，OMP/MKL/OPENBLAS/RAYON=1、TOKENIZERS_PARALLELISM=false，每30秒、单worker。八个既有E5模型须100epoch/2600updates/完整selectedTRAIN、actualproducer退出、机械exit0和finalmodelSHA通过。未知历史、部分输出、额外attempt、外来worker、来源改变、exit非0或合同不符均阻止后续派发；新controller已有history也不能重启。

控制器只排除自己的PID和实际uv父进程，不隐藏同模块的其他进程。CPUslot内复核，再建立完整真实argv的pipe等待子进程；释放启动锁后放行导入，worker取得相同slot后创建run。独立任务在交接间隙先取得锁会使worker失败并停队列，不重试，也不声称原子约束不守锁程序。子进程退出0、实际argv消失、完整输出合同、精确source闭包和import Git匹配后才写新工序receipt。失败输出保留，观察/日志/exit均留存。

首次authenticate若失败，新controller状态保留stopped_requires_review；旧产物不变，不能借新名字循环尝试。新接纳凭据属于调度证据，不新增实验卡，不证明encoder/RQ/FMM/LLM数值重放、训练恢复或原SFT数值gate。

## 方法与12项差异

| 字段 | 本次具体方法及变化 |
|---|---|
| 样本单位与人口 | 相同城市固定10%整trip，Ch TRAIN51653/VAL2605，Po51377/2422，seed42；恢复只hash已有字节，不重新选人口。 |
| 视图/对齐 | 原native全部点、prefix原索引 `[0:floor(4N/5)]`；先选整trip再构建，失败保留；恢复不重新生成视图。 |
| 输入特征/单位 | 原encoder MBR归一化lonlat/length；时间秒、速度m/s仅规则边界，dxy仅decoder目标。本控制器无特征tensor。 |
| Encoder/downsampling | 原E3-c探索架构、三stride2与块attention不改；恢复不构建模型。 |
| Token支持 | road_only或既定gap0/15/30s最短经过时间规则，每非空块tuple；gap非固定窗。接纳不改变支持。 |
| Quantizer | 原dim64、4层RQ32/64/128/256不变；恢复没有RQ forward。 |
| Decoder/GPS | 原模型来源与目标语义不变；恢复与CPU88都不执行生成GPS。 |
| 初始化/冻结 | 原模型freshseed42、Node2Vec road embedding可训练；编码原FP32 CPU全冻结。恢复不初始化/warmstart/恢复训练。 |
| 损失与权重 | 原pointmean重构+blockmeanRQ不变；恢复无loss或optimizer，SFTgate仍false。 |
| 同时改变 | 仅新增完整46项清单的精确接纳、独立adoption receipt和新controller；模型/数据/worker/原计划未变。 |
| 训练/执行参数 | 原训练100epoch2600updates；新调度CPU1单worker30秒、空CUDA、共享锁、无重试。相同epoch/step不代表同token/compute预算。 |
| 验证/局限 | 机械exit0/真实argv退出/current+producerGit/SHA/完整合同；不是独立数值重放或质量。原SFT失败与正式科学选择仍未释放，TEST封存。 |

## 测试边界

新测试真实临时Git/current源码、实际文件SHA、真实/proc和pipe/flock短子进程、精确46项清单、rehashed错误合同、历史/孤儿/失败保留、新controller启动接纳与禁止再次启动。合成机械fixture中的城市人口、100epoch、模型及source内容明确为占位证据；不加载生产模型/真实训练。回归保留已有三合成trip随机原架构CPU RQ和真实Qwen tokenizer writer→reader→textterminal合同，以及编码/任务来源测试；其生产城市/100epoch/Git来源由fixture替代。所有组件测试不新增运行卡或视为生产质量。

实际启动命令只有先提交的明确review：

```sh
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.queue_stage3_e5_pilot10_cpu_recovery --review /workspace/guozuyu/HTP-full-reproduction-20261113/configs/stage3_e5_pilot10_cpu_recovery_20261115.json --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/queues/queue_stage3_e5_pilot10_cpu_20261115_attempt2
```

启动后先核真实argv/cwd/parent/start_ticks与state，再写tracked报告；第一份新worker运行/完成记录沿原唯一ID进入看板。原88工序不是GPU工程/生产SFT或VAL自动队列。
