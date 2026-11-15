# 独立activation诊断：明确review登记，未执行

2026-11-15 10:22+08｜独立activation诊断review已登记，尚未执行

新唯一ID `stage2_chengdu_e3c_pilot10_sft_activation_diagnostic_seed42_attempt1`，登记文件 `configs/stage2_pilot10_sft_activation_review_20261115.json`；Git `d2d7e218f2a900555ad647bad821a31a4ecc2c2c`，review SHA `c917a40d190021211842743a051c751931b41a36ff2b88d0eabe016be431e9a7`。实现仍为 `d1f4b53b0fafef7a6c211d0998e73bf53926dde5`，55源码闭包不改；原14/70/89、CPU88的94、八训练各30pin不改。已有216项CPU测试/64.17秒/无warnings，本轮没有重跑测试或新增生产attempt/queue/card。

登记前只作44.264644秒metadata/SHA审阅：55当前+producerGit源码、原失败48源码；已完成microtrace的52源码/22证据/exit0receipt/86完整绑定来源，以及已完成保存边界CPU分析4源码/3结果/机械launch-observation-log-exit/exit0receipt、实际producer退出全部核验。只hash旧PT，0张量反序列化/0模型构建/forward/optimizer/CUDA初始化。自己的10% RQ/编码/task/base完整数值来源认证留在未来获准资源窗口后的worker，不将此次登记称生产诊断通过。

仍保持原两组64/79个唯一selectedTRAIN trip、freshseed42、自己step1恢复、最多3物理update、BF16base/FP32adapter/dropout/backend/原阈值。只连续/恢复step2首micro观察模块边界，余31micro正常计算并保存摘要；六状态、clip/optimizer边界及原adapter/loss门槛均保留。首观测事件差异不等于第一因果算子；边界描述系数、hooks/拷贝/I/O均不能证明根因、数值修复、resume或SFT释放。

当前八E5训练均健康、GPU0–7全预留，CPU88 waiting 0launch/0receipt并拥有88工序。新ID无output/launch/history；不是新自动调度。未来显式单次执行须重新核所有history/来源/真实argv/cwd/父/startticks、cleanGit、同ID空历史、≤100MiB且≤1%的空闲GPU、共享GPU锁、无CPU88 worker/预留且共享CPUslot合法空闲；全程持CPUslot可短暂推迟后续CPU88工序，不抢占、不隐藏或修改94pin。worker建run并核真实argv后才补机械launch。已有登记不可重建；旧microtrace/诊断/CPU分析/CPUcheckpoint审计与原失败SFTqueue不可重跑。

原rootcause/release/SFT仍false，原失败queue停止退出1launch/0receipt。无完整两轮SFT、VALraw、LLM或GPS质量，TEST封存；gap60仍未登记。看板分页100+16运行及18组，134唯一ID、has_more=false：102完成/5失败/1取消/8运行，无新卡。完整报告 `reports/stage234_pilot10_activation_review_20261115_1022.json/md`。

待资源窗口后的命令模板（`<idle_gpu>`需以实时合法空闲卡替换，当前未执行）：
```sh
CUDA_VISIBLE_DEVICES=<idle_gpu> OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run --frozen python -m htp_reproduction.diagnose_pilot10_sft_activation --review /workspace/guozuyu/HTP-full-reproduction-20261113/configs/stage2_pilot10_sft_activation_review_20261115.json --failed-run /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3c_pilot10_given_route_sft_engineering_seed42_attempt1 --gpu <idle_gpu> --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/diagnostics/stage2_chengdu_e3c_pilot10_sft_activation_diagnostic_seed42_attempt1
```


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


实时核验 2026-11-15T02:21:38.773168+00:00；检查点仅SHA，无tensor重载/resume。

|城市|布局|GPU|epoch|updates|
|---|---|---|---|---|
|chengdu|road_only|0|65|1710|
|porto|road_only|1|62|1625|
|chengdu|rule_gap0s|2|57|1485|
|porto|rule_gap0s|3|60|1570|
|chengdu|rule_gap15s|4|52|1370|
|porto|rule_gap15s|5|56|1475|
|chengdu|rule_gap30s|6|48|1248|
|porto|rule_gap30s|7|48|1270|

完整55/52/4源码清单、命令模板、原失败及两个已完成前驱run/receipt SHA、资源交接条件均见登记JSON。大张量仅远端；此次metadata验证不是新增实验或重复数值分析。
