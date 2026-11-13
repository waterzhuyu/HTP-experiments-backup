# 官方 SFT、合并、生成、GPS 解码与评测

这是共享方法说明；每个 run 只执行其 `kind` 对应步骤。`official_full_sft` 训练语言模型，`official_adapter_merge` 只合并已训练权重，`official_generation` 只生成文本/token，`official_gps_decode` 只解码已有预测，`official_full_evaluation` 只计算指标。失败/preflight run 不算该步骤完成；`smoke_steps>0` 或 `limit>0` 仅工程检查。下列尚未执行的步骤不能从文档存在推断已完成。所有正式实验先固定单种子42，用户已明确不做多种子。

## 输入、学习目标与初始化

样本为整条 native trip，无新视图、窗口、插值或采样对齐。TRAIN/VAL/TEST 沿用 `protocol.md` 的冻结行号分区；语料源与RQ checkpoint SHA一一对应。正式SFT只用完整TRAIN，2epoch；VAL不用于梯度，TEST不用于选超参。输入是官方desc：给定道路ID/名称、出发时间、真实持续时间、路线长度、城市固定采样间隔；道路不是生成目标。答案包含8种长度bit类别与四层完整RQ tuple，非第一层code。RQ为64维、32/64/128/256梯度码本，encoder三次stride2且有全局注意力；此处RQ全冻结。

SFT直接调用未改的 `stage2_main.main` 与其formatter/collator。右padding，tokenize不截断；从第一个 `<think>\n\n</think>\n\n` 模板结束前的所有labels置-100，padding置-100，其余答案和结尾im_end参与标准shifted causal-token cross entropy。即 `L=-sum_valid log p(y_t|context,y_<t)/N_valid`，权重1，无RQ重构、VQ、语义、一致性或物理loss。保留当前锁定Transformers Trainer实际分布式归一化，完整resolved TrainingArguments存run.json。原始SFT/生成system message文字不同，分别沿用原函数，不擅自统一。

Qwen3-1.7B从本机官方结构资产加载BF16；来源HF commit未知，逐文件SHA固定。旧基座冻结，LoRA r16/alpha32/dropout0.05训练q/k/v/o/gate/up/down七类投影；新增特殊词用PEFT trainable_token_indices训练embed_tokens对应行，模型保持输入/输出weight tying。token顺序为4个边界、8个长度、a32/b64/c128/d256、全部道路词；具体词表按city配置。调用原始resize_token_embeddings，当前Transformers默认mean-resizing；不能称为全部新行独立随机初始化（基座embedding含预留padding行）。小结构测试证明新词行更新、旧行固定、共享输出和adapter重载/merge成立，真实1.7B GPU行为须另行实测。

官方默认每卡16、4卡、accum1、有效batch64，2epoch；AdamW lr5e-4/wd1e-4，linear、warmup0.05、clip1；BF16、非reentrant gradient checkpoint、ZeRO2 CPU optimizer offload。用户随后明确允许先推进少卡实验：SFT现支持1/2/4卡，microbatch为16的约数，accum=64/(world_size×microbatch)，完整优化步有效batch固定64、完整TRAIN仍2epoch。当前单卡配置microbatch2、accum32；world/RNG/归约顺序及dropout抽样与四卡不同，不能声称逐位等价。完整epoch尾组可能不足64，按实际监督token归一化。单卡正式配置每500步保存（最多3个恢复checkpoint），而官方按epoch保存；只改变恢复频率，不选TEST checkpoint，无early stopping，最终adapter用于生成。

单卡用torchrun nproc_per_node1显式设置分布式环境，2/4卡仍用Accelerate；不改vendor、模型结构或uv.lock。当前Transformers4.57.6默认average_tokens_across_devices=true；Trainer向支持的模型传入整个累积组的num_items_in_batch，多卡求监督token总数，并为DeepSpeed关闭额外GAS loss缩放。实际Trainer若不接受该loss参数或有效batch不等64即中止。CPU微型Qwen3+PEFT（含可训练新词）测试覆盖不等长样本、mask及最后不足一个累积组的尾批：batch4×accum1与batch1×accum4连续3步、同10条样本，所有可训参数差<2e-6。加runtime/launcher/memory专项共19项通过（11.16秒）；这不代替真实1.7B/DeepSpeed GPU验证。

smoke使用显式max_steps与独立输出，不覆盖正式训练。模型、adapter、语料、源文件和uv.lock SHA固定；恢复须新attempt ID且world等控制字段一致。launcher对所请求的每张卡要求显存≤100MiB且util≤1%，不终止现存进程；各attempt保存精确argv/env/退出码。这个瞬时检查不等于集群调度器的独占预留。

## 输出隔离与GPU互斥

CPUAdam环境预检首次因系统CUDA缺少可供链接的libcurand失败（c45af34，0次优化）；c6483f2新增仅位于artifacts的libcurand.so符号链接，指向uv.lock已经安装的nvidia-curand-cu12/libcurand.so.10，并在SFT launcher记录LIBRARY_PATH/LD_LIBRARY_PATH、源文件SHA。未修改系统CUDA、wheel或uv.lock。JIT缓存隔离在artifacts/torch_extensions，MAX_JOBS=2。系统nvcc12.4、torch2.7.1+cu126的版本组合由当前DeepSpeed接受；CPU257维参数连续3次更新与Torch AdamW比较rtol3e-6/atol1e-7通过，CUDA分配0，11.44秒。该环境单测不代替真实四卡ZeRO2训练，也不是研究实验；两次日志和JUnit均保留。

每个SFT experiment使用独立runtime/work/logs/city/exp实体目录，仅将源stage1_config和指定corpus链接进去；不会将整个RQ目录用作可写SFT输出。因此两个smoke/重试或两种配置不会覆盖彼此的adapter、stage2_config或原RQ数据链接。launcher另用workspace内部逐GPU非阻塞flock协调RQ和SFT/生成，锁持有至子进程退出，并在取得锁后再次检查真实显存/利用率。内部锁无法约束其他用户的外部作业，仍不声称机器级独占调度。

真实1.7B GPU smoke预设64条TRAIN、2次优化、seed42；原四卡16×4配置保留但尚未执行，当前排队的是独立单卡配置microbatch2×accum32。语料来自2步RQ smoke，使用独立64行CPU转换，不使用先前仅4行语料去冒充64样本有效batch。它验证硬件链路，不是正式质量结果。正式SFT使用100epoch RQ对应完整TRAIN，2epoch，不由smoke替代。

该smoke启动前另读取已完成的全TRAIN上下文审计，将每批右padding到已审计最大长度；新增padding的attention_mask=0、labels=-100，不截断、不增加监督token，不改变原64条目标。run.json保存最大长度、审计SHA和TRAIN索引一致校验。此为最大张量形状的硬件检查，不能称为真实最长64条语义训练；是否满足24GiB仍以实测为准。正式SFT禁止此固定padding选项，继续使用原collator的batch内动态padding。

Chengdu完整corpus已经完成。用户少卡指令后改为两个独立队列：single_sft等待1张空闲卡，先执行上述2步最大长度765的smoke；只有终态成功、global_step2、有效batch64、loss有限、新词参数确实更新、loss归一化符合预期且源码SHA未变时，才启动单卡完整SFT。Porto队列独立等待4卡执行原100epoch RQ；资源足够时可与单卡SFT并行。各launcher仍共用逐卡flock并重新查真实显存，避免两个队列重复占卡。失败或未知已存在目录保留、停止依赖步骤等待检查，不自动覆盖重跑；父队列不把工程失败说成HTP质量失败。

## 合并与预测

Porto衔接见`porto_after_rq_queue.md`：完整TRAIN513770、VAL24223、TEST59778；单卡SFT同为micro2/accum32/global64、2epoch，完整更新数16056；工程检查最大padding876，来源100epoch RQ的完整语料前64条（Chengdu工程语料来自两步RQ，来源差异单列）。正式SFT只消费完整语料，后续生成batch16/limit0，CPU解码batch64。通用下游队列以city参数选择独立路径、预算与端口，默认Chengdu行为保持。

合并按原始base+特殊词扩容+PeftModel加载+merge_and_unload，CPU BF16，所有模块eval。adapter所有文件与base所有已审计文件SHA校验。合并前后用不含真实轨迹的固定合成token串检查实际模型logits差异，并报告BF16舍入偏差；保存后重载logits要求rtol=atol=1e-5、共享权重保持。合并不训练、不选择TEST输出。

生成直接使用原始TestDataset/TestCollator，左padding、不截断。每rank16、seed42；原始4rank，现支持1/2/4rank，Chengdu计划用1rank完成全部60288条TEST，limit=0。BF16 model，官方max_new_tokens256、temperature0.7，继承base generation_config的do_sample=true/top_k20/top_p0.95及EOS/pad设置。不加grammar constraint、强制闭合或失败重采样。完整TEST的每个唯一trip必须被尝试；多卡Accelerate默认even_batches可能重复尾部trip，按官方rank gather顺序取第一个有效输出，并报告重复/无效slot、有效唯一覆盖率、截断、缺失t_end和意外道路变动。单卡无跨rank尾部补齐；world改变随机数分配和批次顺序，因此不声称单卡与四卡逐条采样结果相同。seed与采样分布参数不变，不缩小TEST。

单卡后续队列`queue_chengdu_downstream`等待完整SFT及其launcher成功：516534条TRAIN、global64、2epoch、16142更新、seed42、smoke_steps0及finite loss均核对；工程子集或不足预算不能进入全TEST链。随后CPU合并、等待1空闲GPU完整生成、CPU FP32/batch64解码、CPU评测。每步独立run/output/不可覆盖日志；失败停止依赖步骤，保留首个失败，无自动采样重试。各CPU步骤设CUDA_VISIBLE_DEVICES为空及OMP/MKL4线程；合并/解码/评测名称中的1gpu指来源SFT方案，不表示它们占用GPU。队列的completed只说明Chengdu四步骤终止成功，Table1是否匹配仍以评测gate为准，不代表Porto或H1–H4完成。

解析首先调用官方extract_response；额外检查四列code范围、三个二进制长度bit、有效道路范围和位置编码长度上限，防止非法输出进入decoder。不是修复无效文本。官方parser可能接受没有t_end但已有完整p块的输出，仍保留并单独计数；模型若续写road词会被官方parser并入route，此行为不暗中纠正，报告route-change数。每batch原始文本、预测token ID、解析结果、CPU/CUDA RNG原子保存到远端；恢复跳过已完成batch并恢复采样RNG。CPU原子保存/RNG恢复已测，不等于四rank中断恢复实测通过。重启必须同模型/语料/种子/world/batch/源代码SHA。

## GPS 与时间语义

解码仅接收生成tuple、生成长度bits、给定或实际解析出的道路序列；不接收TEST真实GPS、点数或时间。原dataset要求但不用的real_opath以空数组替代。模型用FP32、eval/no_grad，所有参数冻结；封装默认推理batch512（原脚本2048），当前Chengdu单卡链后续解码使用CPU/batch64，硬件及数值顺序差异如实记录。由tuple数M依次遍历反序三个bit，`N=2*N-bit`，恢复预测点数；不强行变成真实点数。

重构直接执行未改vendor中经检查的纯GPS代码块：percent预测反归一化后cumsum，再abs，clip到[0,0.9999999]；不是对每步abs后累加。拼接给定道路LineString，在经纬度平面按归一化路线进度Shapely插值，再加反归一化dx/dy度偏移。按道路累计几何长度searchsorted分配每个点的road ID，未重新做FMM。没有将真实GPS插入结果、将预测时间拉伸到真实时长或事后路线吸附。

官方八指标不要求时间锚点，按整个真实/生成分布比较。补充物理统计中的生成时间固定为index×城市给定cadence（Chengdu10秒、Porto15秒），真实速度用原始timestamp差；不将给定真实duration用于重定时。停止定义速度≤0.5m/s、每trip最长连续停止秒数；固定bins、点数JS、>60m/s比例、出界率保存JSON。它们是额外诊断，不替代官方指标或用于调整TEST超参。

## 指标与通过规则

沿用未改 `stage4_evaluation.py` 全部八函数：T-Dist/S-Dist/Radius/PR-Dist为JSD（base2），G-Den/R-Den cosine，G-Pat/R-Pat原top100实现。仅GENERATED GPS先round6，REAL不round；source geodistance单位km，原JSD继续用km（epsilon与bins依赖该单位），额外PR-W才×1000成米。原Radius是相对均值中心的平均距离，非论文文字的RMS；原pattern recall为I/(2k-I)，precision=I/k，两者调和得到2I/(3k-I)，非通常top-k F1。原grid/road density折叠连续重复；grid过滤出界点。保留这些公开代码行为并明确差异。

完整请求的REAL TEST与有效GEN子集计算官方指标，同时报告分母/漏失数，禁止悄悄只保留相同ID的REAL。Notion四项Table1数值gate各自绝对相对差≤10%；另要求完整TEST唯一ID全部有效解码才声明full-table equivalence。numeric_match与full_test_coverage分开；subset/smoke永不通过全量gate。未匹配先诊断版本/种子差异，再按Notion公开实际基线；不利用TEST反复调参。合并/生成/解码步骤无训练loss，未到评估的run明确“尚未计算最终指标”。

| 方法组成 | 官方HTP完整下游 | 本次封装（以run kind限定执行范围） | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 整native trip | 相同；limit仅工程子集 | 正式无变化 |
| 视图构造与覆盖范围 | 无多视图，整trip | 相同 | 否 |
| 输入特征与单位 | route、时间/持续秒、长度、city cadence、RQ文本 | 相同 | 否 |
| encoder/downsampling | 冻结RQ三次stride2 | 相同checkpoint，仅语料提取时编码 | 否 |
| token时间/空间支持 | 全局感受野，约8点/tuple | 相同完整tuple与长度bits | 否 |
| quantizer/codebook | 四层32/64/128/256 | 冻结不更新 | 否 |
| decoder与输出时间锚点 | 生成长度+原GPS解码；原八指标无时轴 | 同代码；去除未用real_opath；补充固定cadence统计 | 增审计/诊断 |
| 初始化与冻结模块 | Qwen3基座冻结、LoRA+新token行可训 | 原调用；base/adapter SHA与共享权重验证 | 环境明确锁定 |
| reconstruction/VQ loss | SFT仅答案CE；其他步骤无优化 | 相同，无RQ再训练 | 否 |
| 新增loss与权重 | 无 | 无 | 否 |
| 训练数据与超参数 | 官方TRAIN、2epoch、16×4 | 留出验证后完整TRAIN；当前单卡2×accum32，仍global64/2epoch；smoke单列 | 分区/环境/world/累积与保存频率差异已登记 |
| 评估对齐与指标 | 原八分布指标，重复去重 | 保留原函数，增加无效/覆盖率/原始预测/物理诊断 | 增审计，不替换原指标 |
