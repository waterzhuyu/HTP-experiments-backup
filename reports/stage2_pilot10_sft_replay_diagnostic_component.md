# 独立SFT回放诊断组件

## 2026-11-14 21:43+08｜独立GPU回放诊断组件，尚未派发

实现 `7dc3322dd0ef274dd7466fe6faac80478181703c`，只新增独立模块、测试和方法文档3文件；原14/70/89pin逐项相同。52项相关CPU测试10.97秒通过，无warnings，CLI帮助通过（首轮37项11.34秒通过）。无新reviewed ID、GPU诊断执行、生产attempt、实验卡或队列。

新 diagnose_pilot10_sft_replay 具备显式review准入，重新认证旧失败所绑定的完整own10%来源/固定TRAIN两组/任务/模型/base/合同及停止审计。以freshseed42执行连续两步，再恢复本诊断自己的step1做第三次回放；原failed step1只绑定证据，不写入或恢复旧attempt。原容差rtol2e-4/atol2e-6不变。六阶段远端状态保存adapter/optimizer/scheduler/Python、NumPy、CPU、CUDA RNG；冻结参数/全部buffer逐tensor byteSHA、layout/raw training flags。立即恢复的数值状态不exact则先保存差异再停止，raw mode另存，因为原train_update会model.train()；回放逐tensor保存maxabs、超阈值元素数、maxratio、actual/expected SHA，先写证据再报告。每次update进入/返回分别记账。

未来运行必须先审阅并提交明确新ID及全部sourceSHA，原failed/controller退出、冻结失败/停止凭据不变，sharedGPU锁+真实argv预留+启动/首次CUDA前闲卡复查；整个诊断持有共享CPUslot、真实ROOTcwd可见，可能暂缓E3CPU队列，须审阅交接时机。没有自动派发或SFT放行，无resume；诊断未发现失配也不能证明原GPU根因或恢复成功。snapshot/hash/I/O改变时间安排是明确局限。

测试是2层40词表tinyQwen、3合成token序列的FP32/BF16 CPU真实两步保存恢复第三步，六文件读回/SHA/状态一致；adapter/optimizer/scheduler/RNG/冻结参数/dtype篡改和第三步失配保存通过，异常entered日志保留。GPU预留用真实/proc子进程，idle为stub；review/停止绑定为临时夹具。无生产人口→1.7B/CUDA整链测试，未重复实际CPU审计。原工程attempt1仍failed，downstream仍stopped_requires_review/1launch0receipt且退出，不放行两轮SFT/VAL。

21:43:18+08完整snapshot：PoE3c97/100epoch2540更新（epoch97 SHA d1a4889236415349e04e6e9e2c4a8a42f8a5607701554b817aa7b12c20033a25通过）；Cha28epoch740、Chb23epoch610、Poa26epoch680、Pob23epoch610。五真实训练worker和最新checkpointSHA均核验，仅SHA不tensor重载。tokenizer controller6launch正常退出，CPUrecovery11launch11receipt仍活，downstream已停，0/8idle，Gitclean时采样。生产两轮SFT/VALraw/LLM/GPS质量仍0，TEST封存。Notion仍18组+50运行=68唯一ID，39完成/5失败/1取消/5运行，分页has_more=false。

# 独立 pilot10 SFT GPU 回放诊断（准备组件，尚未生产执行）

目的：为原 Ch E3-c given_route engineering attempt1 的 checkpoint 回放失配补足可定位的数值证据。原失败没有保存具体张量差异；已完成的 CPU 审计仅证明所检查的 CPU 加载路径逐值正确。本模块不修改旧源码、不重写旧 attempt，不放宽原容差，也不提供 SFT 放行、自动重试或恢复训练。

## 具体方法与 12 项差异表

| 项 | 本诊断的可复现方法 / 与原工程的差异 |
|---|---|
| 1. 样本单位与分母 | 固定 seed42 城市 10% 整 trip 人口。重新认证原 failed run 绑定的 own100epoch tokenizer、人口、编码、任务和 passed task terminal；只从 selected TRAIN 选择 64 个最长 context 与 64 个最长 target，canonical index 稳定打破并列，分组 index/ID SHA 必须与旧工程一致。Ch 原工程两组重叠49、唯一79，非全人口训练。 |
| 2. 视图与对齐 | 消费原 given_route native 或 destination prefix 任务链，来自先抽 trip 后构建视图；没有新 GPS 重采样或增删点。两连续 update 与恢复后第二 update 使用完全相同 token 行和顺序。 |
| 3. 输入与单位 | 已认证 Qwen token IDs、attention mask、answer+EOS labels；GPS物理特征不再次计算。selected TRAIN token 分母保持原任务；不读取 TEST，不做 VAL 生成。 |
| 4. Encoder/downsampling | RQ encoder 不参与诊断训练，自己的100epoch10%模型仅作为任务来源认证；继承原 E3 variant，不引入新编码架构。 |
| 5. Token support | 原共享 vocabulary，road/stride/n/dur/RQ tokens 及原 EOS/边界；不截断。沿原长序列两组，非新数据缩减策略。 |
| 6. Quantizer/codebooks | 不更新 RQ codebook；已有 own10% 编码真实来源链仍必需。非 encoder/RQ/FMM 数值重放。 |
| 7. Decoder/GPS | Qwen3-1.7B 仅监督训练与工程 eval；无生成 GPS、端点评分或轨迹修复。 |
| 8. 初始化与冻结 | 每次 build_model 采用原 fresh seed42 BF16 base、FP32 LoRA/added token 参数；r16/alpha32/dropout.05，原 q/k/v/o/gate/up/down targets、原 nonreentrant checkpoint。重建后只恢复本诊断自己的 step1，不把旧失败权重 warm-start 为生产训练。 |
| 9. Loss | 原 answer+EOS 的整个逻辑 update 实际监督 token mean；micro2/有效64、clip1。两例 dense/answer-only eval 延续原方法。诊断不改 dropout/backend/dtype/损失或随机数策略。 |
| 10. 优化与预算 | 原 AdamW lr5e-4/wd1e-4/betas.9,.999/eps1e-8，5%warmup线性scheduler，保留 Ch1616/Po1606 的原预算参数，但只2逻辑/最多3物理 update。不是两轮10%训练，也不是公平预算实验。 |
| 11. 数值评价 | 每个 adapter 记录 dtype/shape/SHA、exact、finite、max abs、原 asymmetric atol2e-6+rtol2e-4×abs(expected) 超阈值元素数及最大比率；loss沿原rtol/atol均2e-4。立即restore用数值状态exact比较；原始module training flags另存，因为原 train_update 自己调用 model.train()。 |
| 12. 同时变化与局限 | 唯一执行改变是添加CPU snapshot/hash/磁盘写入与比较，可能改变wall-time与kernel时序；不声称与旧失败逐位相同。冻结参数/全部buffer只有逐张量byteSHA，adapter/optimizer/scheduler/Python/NumPy/CPU/CUDA RNG完整状态留远端。诊断发现或未发现失配均不能证明原根因或放行SFT/resume。 |

## 证据顺序

独立新诊断输出依次保存 initial、before_continuous_step2、after_continuous_step2、before_restore、after_restore、after_restored_step2 六个 `.pt`，逐文件SHA登记。snapshot不抽随机数；所有tensor拥有独立CPU副本。自己的step1保存原checkpoint格式。每次update进入前和返回后分别持久化，异常时不能把未填成功计数解释为0更新。

每阶段记录adapter、optimizer、scheduler、Python/NumPy/CPU/CUDA RNG、冻结参数/全部buffer hash、trainable layout和原始module modes。立即restore的数值状态若不exact，写出完整逐leaf差异并停止后续replay。原始mode差异不误判数值加载失败，因为原train_update总是先model.train()。若立即状态相等，执行第三update，先保存actual/expected与所有比较，再报告diagnosis。即使adapter/loss在原容差内，optimizer/RNG/frozen/buffer逐leaf差异仍保留，不能归纳为所有状态等价。

保存数值环境：torch/CUDA/cuDNN、TF32、SDPA后端开关、deterministic算法开关、CUBLAS_WORKSPACE_CONFIG、GPU型号/capability、CPU线程数。此组件不改变上述设置，不声称控制外部GPU nondeterminism。

## 准入与未来命令

CLI必须指定 `--review <tracked-config.json> --failed-run <original-dir> --gpu <physical-id> --output <new-artifacts/diagnostics/pilot10-ID>`。review必须已提交、reviewed=true、给出明确新ID/完整输出/原failed目录/当前诊断全部源码SHA、原run/state SHA、原停止审计路径/SHA、原queue runtime、具体review_note，并明确 automatic_retry_allowed=false、sft_release_allowed=false。**本组件提交不生成 reviewed 注册，也不派发 GPU**；独立审阅新ID后另行提交。任何历史同ID产物禁止复用。

启动需要Git clean、真实源producer/原controller均已退出、停止audit绑定该failed ID、原failure/controller冻结文件SHA不变；原源码逐一对当前文件和producer Git。完整任务/人口/模型/统计/词表/base重认证后的checkpoint合同必须仍相同。共享逐GPU flock、真实argv GPU声明预留及两次≤100MiB/≤1%检查。整个诊断还持有共享CPUslot，真实ROOT cwd/argv不隐藏；现CPU控制器可能因此暂缓派发，所以运行时要审阅CPU交接时机。原tokenizer/CPU队列/固定来源源码不修改，原failed downstream不重启。

记录状态仅 diagnostic_completed / diagnostic_failed 和 diagnosis；任何结果都 release_gate=false。无新实验卡用于组件/合成测试；未来实际GPU诊断需独立登记真实事件，仍不得冒充正式质量实验。

## 验证范围

CPU测试使用2层40词表tiny-Qwen、3条合成token序列、真实LoRA/added tokens、FP32或BF16 base、dropout.05/nonreentrant checkpoint和1616warmup预算，实际两步→checkpoint→恢复→第三步，并读回六个状态/比较SHA。注入adapter、optimizer、scheduler、RNG、冻结参数、dtype错误验证在replay前保留失败证据；第三步注入失配检验逐张量maxerror与原容差；异常保留entered计数。真实/proc子进程验证GPU argv预留，但nvidia-smi闲卡数据为stub。review/stop绑定为临时文件夹具。未执行生产源认证→真实1.7B GPU整链，未运行GPU诊断、没有新生产attempt，也未定位原根因。
