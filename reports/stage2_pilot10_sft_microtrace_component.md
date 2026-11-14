### 独立逐 micro 梯度取证组件已实现，尚未生产执行

<date start="2026-11-15" start-time="01:10" time-zone="Asia/Shanghai" /> 新增独立 `diagnose_pilot10_sft_microtrace`、测试和协议3文件，实现Git `fe4ce504c171d36ae1abbcf56a6b64f2c3c6a857`；86项相关CPU测试19.44秒通过、无warnings，CLI帮助通过（首轮31项14.52秒）。原14/70/89队列pin、旧诊断51pin和原stopSHA均未改。

新入口仍fresh seed42、2逻辑/最多3物理更新。保留原backend/dropout/dtype/容差/样本顺序；step1用原core，两个step2路径记录每micro真实canonical ID、padding后input/labels SHA、RNG、loss及全部trainable累计梯度摘要，保存clip前后完整梯度与optimizer前后named参数/槽/scheduler。name→slot由实际参数对象与序列化group建立一一映射，拒绝shape猜测。按观察顺序区分raw gradient、clip与optimizer阶段；hash/搬运/I/O改变时序，最早记录差异不是已证明首个因果算子。

测试是真实tiny-Qwen2层40词表、3合成token行CPU FP32/BF16，原core与插桩两步state/RNG/metrics exact，自有step1恢复第三步及文件消费；分别注入gradient/clip/optimizer差异、NaN/部分失败、SHA/顺序/新review/旧凭据。生产人口与真实1.7B/CUDA整链未执行；旧完成凭据测试为临时Git/文件且exit stub。没有新reviewed ID、新GPU执行、queue或运行卡；旧诊断attempt1已完成且不重跑，旧工程仍失败、原downstream停止退出1/0，rootcause/release_gate=false。

01:10实查六个tokenizer均已训练完成/退出。原CPU recovery活29launch28成功receipt，唯一worker仍Ch E3-b full_native编码（自己的固定10%TRAIN51653/VAL2605），真实uv2126857/python2126860 ROOTcwd/父/startticks/空CUDA/CPU1和34源码current/producerGit已复核。GPU0/4/5/6/7空闲但sharedCPUslot由编码持有。下一步须独立新ID明确review并提交、允许CPU/GPU交接后才执行新取证；不绕过原CPU链或E5兼容限制。无完整两轮SFT/VALraw/LLM/GPS质量，TEST封存。


# 独立 pilot10 SFT 逐 micro 数值取证组件

这是新的诊断入口，不是旧诊断的重跑、SFT修复或恢复训练。原 GPU 诊断 attempt1 已完成并留下 replay_difference；只读分析表明差异最迟已在 clip 返回的 preclip norm 出现。当前证据尚不能区分累计梯度、norm归约或更早 forward/backward，原根因与 release_gate 仍为 false。本组件只新增源码，不改原 core、诊断、worker 或任何队列 pin。

## 具体方法与 12 项差异

| 项 | 可复现定义及与原工程的差异 |
|---|---|
| 1 样本单位/分母 | 沿用同城 seed42 固定10%整trip，Ch TRAIN51653/VAL2605、Po51377/2422。重新认证原失败来源，selected TRAIN选最长context64与最长target64，canonical index打破并列。当前原Ch工程重叠49、唯一79trip，不称全人口训练。 |
| 2 视图/对齐 | 自己100epoch10% tokenizer→原native或prefix任务→passed全行终态。原两组index/ID SHA须相同；两个step2路径使用相同真实canonical ID与token顺序，不新采样、不缩GPS点。 |
| 3 输入/单位 | 原Qwen input_ids、attention_mask、answer+EOS labels。逐micro保存实际padding后batch shape/dtype/byteSHA及canonical IDs；不把原GPS或token数组下载到本地，不读TEST或做VAL生成。 |
| 4 Encoder/downsampling | RQ encoder只作为自己任务来源认证，不参与诊断更新；不改变E3a/b/c架构或重新编码。 |
| 5 Token support | 原任务词表、road/stride/n/dur/RQ语法与EOS边界、无截断；有效batch64，micro2，尾micro保留。每个逻辑update除以实际监督token总数。 |
| 6 Quantizer/codebook | 原自己10%模型的4层RQ与静态匹配来源带SHA认证，不更新RQ，不声称encoder/RQ/FMM数值重放。 |
| 7 Decoder/GPS | Qwen3-1.7B监督诊断；原两例dense/answer-only eval保留。无LLM生成、GPS解码、端点评分、质量结论。 |
| 8 初始化/冻结 | 原seed42 fresh初始化、BF16 base、FP32 LoRA/added-token参数；r16/alpha32/dropout.05、q/k/v/o/gate/up/down、nonreentrant checkpoint不变。重建后恢复本新诊断自己的step1；旧失败和旧完成诊断仅SHA证据绑定，绝不读旧.pt续训。 |
| 9 Loss/计算路径 | 与 pinned core train_update 相同：model.train→zero_grad(None)→micro2原顺序BF16 autocast answer_loss→backward→clip_grad_norm_(1,error_if_nonfinite)→AdamW→scheduler→zero_grad(None)。新增观察会同步/搬运张量并改变时序，不保证生产CUDA与未插桩逐位一致。 |
| 10 优化/预算 | 原AdamW lr5e-4/wd1e-4/betas.9,.999/eps1e-8、5%warmup线性scheduler，原Ch1616/Po1606仅scheduler预算。总2逻辑/最多3物理更新；step1用原core，连续step2/restore后step2用新取证更新。不是两轮10%SFT，actual token/compute fairness没有成立。 |
| 11 证据/阈值 | 原adapter rtol2e-4/atol2e-6、loss rtol2e-4/atol2e-4不变；立即restore数值exact，raw mode另记。每micro输入/RNG、forward后RNG、backward后loss/RNG/全部trainable累计梯度SHA/finite/CPUfloat64 L2/maxabs/nonzero。保留preclip/postclip完整梯度、optimizer前后完整named参数/槽/scheduler，并以原容差逐元素比较。name→slot由实际optimizer参数对象与state_dict group逐个对应，拒绝缺失/重复，不能靠shape猜测。 |
| 12 同时变化/局限 | CPU复制、hash、统计、checkpoint与JSON/.pt I/O改变GPU同步与执行时序；不改backend/dropout/dtype/determinism/TF32/CUBLAS。逐micro梯度只存摘要，不能给出该micro逐元素误差；边界保存真实值。记录的首个差异是观察顺序，不是已定位首个因果算子；无activation/logits/逐算子梯度取证。即使全部相同也不能证明旧失败根因或GPU resume，所有release标志恒false。 |

## 产物与失败处理

复用原六阶段状态布局（initial、before_continuous_step2、after_continuous_step2、before_restore、after_restore、after_restored_step2），新增两个trace目录continuous_step2/restored_step2。每目录trace.json按micro/phase原子持久化；4个.pt分别是preclip_gradients、postclip_gradients、before_optimizer、after_optimizer，全部SHA登记。optimizer后快照先于scheduler.step，因此可以隔开optimizer和scheduler结果。所有张量独立CPU副本留远端。

保留原update entered/returned日志，发生异常仍保存已进入的物理更新与最后micro，不能将未填成功计数写为0更新。立即restore失配时停止第三次更新；梯度非finite先保留摘要与preclip值，再按原clip规则失败。比较先验证边界文件SHA，再逐元素读取两个本诊断自有文件；不用旧完成诊断的.pt。trace的input/RNG/ID等按exact比，梯度SHA差异并不自动作为新的SFT拒绝/通过阈值。

microtrace_comparison.json给出第一处已记录差异、每micro不同字段/梯度参数名、4个边界的完整逐leaf误差；原adapter/loss诊断仍单独记录。不能因loss相同、norm相同或A参数不变推断全梯度相同。

## 新生产准入（尚未登记或执行）

命令形式：`CUDA_VISIBLE_DEVICES=<gpu> uv run --frozen python -m htp_reproduction.diagnose_pilot10_sft_microtrace --review <new-tracked-review.json> --failed-run <original-failed-dir> --gpu <gpu> --output <new-artifacts/diagnostics/pilot10-ID>`。

独立review必须kind=explicit_pilot10_microtrace_diagnostic_review、reviewed=true；明确新ID/output/failed_run/current52源码SHA/原失败run/state SHA/原stopped_queue_audit路径与SHA/原runtime/review_note；automatic_retry_allowed=false、sft_release_allowed=false。新增prior_diagnostic与prior_diagnostic_receipt绝对路径及两个SHA，绑定已经完成的旧诊断run、exit0且真实argv消失凭据、同一原失败、3个comparison JSON、原producerGit源码SHA。旧诊断.pt仅在旧run清单中，不在本准入重载或重hash其数值文件。旧review kind/旧ID不允许复用。

Git clean、review文件已tracked且当前commit字节一致；新ID历史任何输出禁止复用；原producer/原downstream/旧诊断真实退出且冻结failure/controller SHA全部不变；完整own10%人口/模型/编码/task/终态/base/词表合同重认证。共享GPU锁+真实ROOTcwd/argv预留+启动前与CUDA前≤100MiB且≤1%复查；整个诊断持共享CPUslot，不隐藏argv，不抢占既有CPU工序。CPU/GPU均允许交接且新ID明确审阅提交后才可执行。本组件没有自动queue或自动retry/resume。

## CPU验证边界

2层40词表tiny-Qwen，3条合成token行，FP32/BF16 base与真实FP32 LoRA/added tokens/dropout.05/nonreentrant checkpoint。原core与插桩更新连续两步metrics/adapter/optimizer/scheduler/RNG逐值比较；自有step1保存恢复、实际第三更新和所有trace/边界消费。分别注入梯度hook、clip后梯度、optimizer后参数差异，检查最早观察阶段；检查NaN/部分失败证据、name-slot真实对象映射、SHA/path/status/顺序篡改和新review/旧完成凭据绑定。

合成人口和tiny模型不代表真实1.7B/CUDA训练或生产人口端到端认证。旧完成凭据绑定测试用临时真实Git/文件与producer-exit stub；继承相关测试的GPU闲卡为stub、/proc预留子进程为真实。没有新GPU运行/新review登记/新运行卡，原工程仍失败、根因未定。


Notion原方案/执行页/E3c/原失败卡/已完成诊断卡已同步，完整12项方法表附于执行页及两卡；分页18组69运行=87唯一ID，has_more=false，62完成5失败1取消1运行/工程66/pilot10运行46。无新运行卡。
