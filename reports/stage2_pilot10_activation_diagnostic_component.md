# 独立首micro activation生产诊断入口：实现与CPU验证

2026-11-15 10:09+08：独立首micro activation生产诊断入口已实现并提交 d1f4b53b0fafef7a6c211d0998e73bf53926dde5，55源码闭包；仅新增模块、测试和协议3文件。216相关测试64.17秒/无warnings通过，其中新增52项（首轮47项35.31秒）；CLI help通过。没有新生产review、ID、attempt、output、queue或运行卡，没有读取生产PT数值/构建1.7B/执行CUDA。

新入口绑定已完成microtrace的52源码/22证据、保存边界CPU分析的4源码/全部3结果、两者exit0 receipt及真实退出、同一原failed/stop和自己的10%来源。旧PT仅SHA。保持freshseed42、原两组64/自己的step1恢复/最多3物理更新、backend/dropout/dtype/原adapter与loss阈值；仅连续及恢复step2首micro保存embedding/所有decoder层/finalnorm/answerhead输入输出与aggregate tensor梯度，其余31micro仍完整计算。六状态及逐micro/preclip/postclip/optimizer边界证据保留，首microreader逐张量/逐对weights_only CPU读取，完整事件/来源SHA及末次重核。hooks/同步/I/O影响时序；边界容差仅描述，首观测差异不是因果算子或原失败根因。

真实tinyQwen2层hidden32/vocab40 CPU FP32/BF16+FP32adapter/dropout.05/非重入checkpoint，3合成token行和64合成行的完整三更新/自有checkpoint恢复通过，原core与插桩state/loss/RNG exact。来源完整52/4清单用临时Git夹具，城市/1.7B来源和GPU admission在入口边界测试由stub替代；不代表生产1.7B/CUDA或10%人口结果。失败/NaN/I/O、事件/重hash来源篡改、真实/proc/flock、同ID历史拒绝及留档已测。

10:09:03+08实时/proc/current+producerGit30pin和最新checkpointSHA：8 E5训练健康，road_only Ch61/1590、Po58/1510；gap0 Ch52/1365、Po55/1445；gap15 Ch48/1255、Po51/1345；gap30 Ch43/1130、Po44/1145（epoch/update）。8GPU全预留0idle；CPU88 waiting0launch0receipt，94pin/88空history。checkpoint仅SHA，无tensor reload/resume；六E3/CPU66已退出，原失败SFTqueue停止1/0不恢复。

下一步必须新显式review-ID先提交，再等idle GPU和sharedCPUslot合法交接，才能单次运行此入口；当前没有review/实际定位，不重复开发入口或重跑已完成diagnostic/microtrace/CPU分析/审计。原rootcause/release/SFT=false，TEST封存，无生产两轮SFT/VALraw/LLM/GPS质量。CPU88继续拥有88工序，gap60未派发。方法 docs/stage2_pilot10_activation_diagnostic_protocol.md；报告 reports/stage2_pilot10_activation_diagnostic_component.json/md。

# 独立首micro activation诊断：生产入口协议

新增 `htp_reproduction.diagnose_pilot10_sft_activation`，只对原失败的同城、同variant、同task、同固定10% TRAIN来源进行一次新的工程取证；不是旧attempt重跑、生产两轮SFT、恢复能力或数值修复。已有CPU-only边界组件、原训练/CPU88/下游来源pin均不修改。当前没有新review、生产ID、output、queue或运行卡，GPU入口尚未实际执行。

## 方法与12项差异表

|项目|具体方法与相对原失败工程的变化|
|---|---|
|1 样本单位与人口|原seed42整trip固定10%，Ch TRAIN51653/VAL2605、Po51377/2422；重新认证自己的100epoch模型、编码、任务及逐行终态。实际工程只用原最长context64与最长target64两组，canonical ID、原group index及ID摘要必须与原失败相等；同组不重复ID。只TRAIN，不读TEST样本，不把工程79 unique trip称完整10%训练。|
|2 视图与对齐|仍原given_route/native或destination/prefix80认证链；本次针对同一个原失败，不另挑样本。第二组32个micro各2条，保留全部64条顺序；只第一个micro安装边界hooks，其后31个micro卸载hooks。完整更新监督token分母用于首micro，不能用首micro自身token数替代。|
|3 输入特征与单位|原Qwen真实padding后input_ids/attention_mask/labels，labels首位及−100语义沿原collator；无重采样/GPS缩点。保存三batch张量/字节SHA、ID、完整分母。模型embedding及各层所选input-ID/hidden张量维度原样保留。|
|4 Encoder/下采样|自己的10% RQ来源只认证，不训练/改其encoder。LLM固定本地Qwen3-1.7B、SDPA、非重入gradient checkpoint；原backend/determinism/TF32/dropout/dtype配置不修改。普通module pre/post hooks记录PEFT embedding、每decoder layer、finalnorm和answer head，site+invocation ordinal+forward/backward阶段定位。|
|5 Token支持|原词表及新增行ID/文本/tokenizer语义与来源contract一致。answer head只计算受监督位置logits，未保存未监督位置完整logits。其余31micro记录输入SHA/RNG/loss/累计梯度摘要。|
|6 Quantizer/码本|沿自己通过100epoch终态的10%模型，不重跑RQ，不用旧full权重或codes。源码闭包涵盖所有来源消费者。此诊断不增加码本、聚类或新token初始化方案。|
|7 Decoder/GPS语义|仅LLM loss及activation/gradient工程观测；不生成轨迹、raw VAL预测或解码GPS，无路线/运动质量指标。没有参考修复或oracle输出。|
|8 初始化与冻结|fresh seed42原1.7B BF16 base、FP32 LoRA与新增token参数，原LoRA r16/alpha32/dropout.05和冻结策略。连续step1/step2后重建模型，恢复本诊断自己的step1；旧failed/microtrace/CPU分析PT仅SHA，不反序列化旧权重。六状态完整保存，立即恢复数值exact才允许第三物理更新；raw train/eval modes单列，原core每update仍model.train。|
|9 Loss|原answer_loss受监督交叉熵sum除完整64条监督token总数；dense/answer-only前2条eval检查沿原2e-4/2e-4。不新增loss或权重。普通hooks不替换输出，tensor hooks返回None不替换梯度；拷贝/hash/I/O会改变时序与内存。|
|10 训练超参数/预算|仍2逻辑/最多3物理update、micro2/有效64、原AdamW/clip1/scheduler；1616/1606仅原两轮未来预算用于LR合同，本诊断不训练完整人口。每次update进入/返回先写run，逐micro及preclip/postclip/optimizer前后named参数与槽证据保存。最终adapter rtol2e-4/atol2e-6及loss2e-4/2e-4不变，loss通过不替代adapter。|
|11 评价与比较|首micro普通module invocation输入/输出/对应aggregate tensor gradient、loss和所有trainable参数最终梯度逐张量保存CPU PT；checkpoint重算提前停止用call_no_output，不补零。reader核完整唯一inventory、事件顺序/身份/闭合、path/SHA/shape/dtype/finite，weights_only CPU载入，每次只一个或一对tensor，末次rehash。比较初态参数/buffer/config/RNG/环境/ID/分母一致，拓扑变化明确保留；首个观测差异不是第一因果算子。边界2e-4/2e-6仅描述系数，不是已验证activation gate或原adapter gate。|
|12 同时变化与局限|新增逐首micro module边界插桩、全张量CPU快照、双前驱认证与流式reader；保留原六状态及逐micro/clip/optimizer证据，新增I/O/同步可能影响CUDA顺序。alias可能多次观测同一aggregate梯度，不是各边Jacobian；不观察attention内部算子或完整mask/rotary/cache kwargs，既有parameter tensorhooks未完全枚举。无独立CUDA等价、首因果算子、根因、resume或SFT释放证明。actual_budget_matched=false。|

## 来源与显式执行合同

必须先创建并Git提交新的review，`kind=explicit_pilot10_activation_diagnostic_review`、reviewed=true、新new_diagnostic_id/output/failed_run、完整diagnostic_source_sha256、原failedrun/state/stopSHA与stopped_queue_runtime、非空review_note；automatic_retry_allowed=false、sft_release_allowed=false、original_numerical_gate_resolved=false。

`microtrace_binding`含绝对microtrace/receipt路径、microtrace_run_sha256/receipt_sha256及完整52源码producer_source_sha256；要求completed/replay_difference、立即恢复exact、完整22证据SHA、producer current+Git、exit0 receipt、actual producer退出、原failed/stop/controller冻结证据、两分支四边界metadata绑定。旧PT只hash。

`analysis_binding`含绝对analysis/receipt路径、run_sha256/receipt_sha256及完整4源码producer_source_sha256；要求analysis_completed、CPU1/0模型/0forward/0optimizer、分析8边界、同一完整microtrace/failed/stop来源SHA清单、全部3result SHA、current+producerGit、机械launch/observation/log/exit SHA及exit0receipt/真实退出。成功分析不解释为原数值gate通过。两链执行结束后重新认证。

CLI仅接受 `--review --failed-run --gpu --output`，不允许缩写、mode/full或CPU生产旁路。完整示意命令（占位值，不是已登记命令）：

```sh
CUDA_VISIBLE_DEVICES=<idle_gpu> OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run --frozen python -m htp_reproduction.diagnose_pilot10_sft_activation --review configs/<new_review>.json --failed-run artifacts/checks/stage2_chengdu_e3c_pilot10_given_route_sft_engineering_seed42_attempt1 --gpu <idle_gpu> --output artifacts/diagnostics/<new_unique_pilot10_id>
```

ROOTcwd及真实完整argv公开；cleanGit、review在producer提交中逐字一致、任意同ID output/queue历史拒绝；共享GPU锁+真实argv预留+启动前/分配CUDA前双重≤100MiB且≤1%检查，整个诊断持共享CPUslot。CPU88已拥有88工序，只能无其worker/预留且槽空闲、GPU空闲的明确交接窗口显式单次执行；不抢占、不隐藏argv、不改94pin。worker创建run并验证真实argv后才能补机械launch证据，避免预建同ID历史被拒绝。无新自动queue、重试或恢复入口。

## 验证边界

实际tinyQwen两层hidden32/vocab40 CPU FP32/BF16 base+FP32 adapter、dropout.05、非重入checkpoint，3条合成token行及64条重复语料但唯一ID，原core两步与插桩两步loss/完整state/RNG exact；自己的step1保存恢复后第三步及首micro所有边界exact。64行是合成数据，不是生产79trip或城市人口。测试真实前向/梯度/NaN/快照失败留档与hook清理、事件/来源/重hash篡改拒绝、逐对CPU weights_only读取、真实临时Git、真实/proc子进程和flock；production入口执行边界使用stub来源与GPU idle，不代表真实CUDA admission或1.7B执行。原生产数据/模型完整authenticate调用在入口，但没有生产整链数值测试。

所有比较无论一致与否，release_gate/sft_release_allowed/original_failure_root_cause_established=false；保留失败输出。原SFT工程仍failed，原下游1launch/0receipt停止退出，TEST封存。只有未来此新诊断本身完成并实际退出才可记录新工程运行卡；组件/单测不新增卡。

完整测试命令见同名JSON；实现Git d1f4b53b0fafef7a6c211d0998e73bf53926dde5。无生产输出/新review；测试临时合成tensor未镜像。
