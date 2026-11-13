> 最新指令覆盖下文历史状态：按Notion先全量HTP复现，再逐一验证H1–H4。3个连续Joint已收尾，Notion累计161条；Porto Joint residual暂缓。全量复现独立工作区 /workspace/guozuyu/HTP-full-reproduction-20261113。此前跳过复现与小样本优先不再适用；首个seed42继续，额外种子待用户回复。

# 最新交接：H4比例完成，初始化/连续输入/条件干预推进中

覆盖progress_h2/progress_h4旧运行状态。原goal仍active，完整原计划未完成；用户要求跳过HTP、seed42快速验证、不多seed、空闲卡并行、每个完成/失败run同步Notion，不变。勿重复已完成run或把预设配置当结果。

## 权威状态

最新完整测试57 passed in14.32s；无未解决测试失败。

4090s:/workspace/guozuyu/HTP-hierarchical-tokenizer，branch exp/hierarchical-tokenizer-20261113。本文更新前HEADf962eb539d10cd74b0c0b7b5b5d31ffa2d9f6802；报告commit会继续推进HEAD。uv only，原始GPS/特征/adapter/Qwen只留remote。3090只读。Qwen传输早已完成，勿再启动。local implementation是源码/配置/docs/小报告镜像。

Notion123条完成/失败记录（此前112已分页核验，后续11条创建成功；再次查询要分页）。board f37af8f9-8752-44ea-97cb-bb76e2091f40，source collection://b1508689-caae-469f-9ea4-e61143b1691a，view://416c24a2-61be-81b8-96b9-000c8202e13c；执行页416c24a2-61be-81eb-8db1-d3ff0bfde406。运行中不加board，只放执行页。报告全方法与12项表不省略，负结果保留。

## 三个仍在运行的任务（不要重复启动）

| GPU | run/config名称 | uv launcher PID | 实际run Git |
| --- | --- | --- | --- |
| 5 | control_porto_u_projected_patterns_seed42 | 1658004 | c830bbae0987c233a3019216daccf1cab960a0f6 |
| 6 | control_porto_g_projected_patterns_seed42 | 1042872 | 22750330f74d49159d48a6ffca065ef7762cb0ef |
| 7 | control_porto_u_random_base_seed42 | 1658005 | c830bbae0987c233a3019216daccf1cab960a0f6 |

全部1024/128步；U256评估、G64生成。输出artifacts/language/{run}；日志artifacts/logs/{run}.log。GPU0–4他人负载不碰。只在无本任务运行且memory<100MiB/util≤1的卡启动；random-base CPU初始化约一分钟期间GPU可能显示空闲，但已被该run预留，不能再次分配。新任务须clean committed tree；报告生成后先commit，再启动，曾因此0步拒绝启动已入board，勿重复这个错误。

## H4六组正式配比都完成并同步

两城Joint1:1/2:1/1:2各128步，64/64生成有效；Chengdu F1全部.428571，与U-only/majority一致。Porto F1依次.133333/.133333/.227935，均低于U-only .268189。G综合E相对G-only成都+6.00995%/−2.65827%/−2.07628%，Porto+4.84742%/−1.99042%/+11.54915%。六组总gate均未过。原始8项/物理指标有取舍，不能用E替代全部指标。类型最小pilot，不是完整7任务H4。

总报告reports/h4_type_conclusion.md，逐组reports/paired_h4_type_*.md。脚本hierarchical_tokenizer.h4_report验证共同config/corpus/labels/参数/步数/核心函数AST，重算不改原run。H2三组G-only已完成、旧结论不变，见h2_generation_conclusion。

## 初始化正式对照：三个G与两个Chengdu U已完成入board，三个Porto任务运行中

已完成（全部64/64有效）：
- control_chengdu_g_random_base_seed42：实际Git346575441b77cde5b1278132880db04d38be260d；NLL3.275168 vs1.409943，E+1.798606%，PR-W3.786673 vs4.935429m，tokens160.40625 vs156.34375，12.17816 vs12.06152s。NLL/Tdist/Radius/速度停车较差，PR较好。
- control_chengdu_g_projected_patterns_seed42：实际Git877241872c320d8fc4b59e5ea71b994210473702；NLL1.359638 vs1.409943，E+1.896195%，PR-W5.242070 vs4.935429，tokens163.84375，12.60352s。NLL/GPat/点数改善，PR/Radius/GDen等较差。
- control_porto_g_random_base_seed42：实际Git5af7efe922c8e3f7d661e33e0cfcf32b2bd4d779；NLL2.706276 vs1.177353，E−8.945633%，PR-W3.666642 vs3.678161，tokens198.578125，12.83805s。速度停车/道路模式较好，但Tdist/GPat/点数等较差。

不能称预训练全面胜出，也不能由边际E结果否定LLM。给定完整route+grammar已有强结构；random是同架构随机初始化后冻结base、同LoRA/new-row128步预算，非全参数充分scratch。所有new rows与LoRA初始值相同；只projection臂的480pattern行改成码本投影，详见docs/llm_control_method.md。

新增完成：Chengdu U random-base与projected-patterns均F1 .428571/Acc.75/多数类，ΔF1=0；NLL .215299655/.230302233 vs原.1984448，已入board。实际Git分别510129c/9e5c2b7。剩余仅上面3个Porto live（最后1个G+两个U），勿重复启动。两个initialization engineering smoke早已完成入board，勿重复。

新增hierarchical_tokenizer.control_report --run artifacts/language/{control}：比较对应已完成pretrained+randomrows G-only/U-only；检查参数/128步/config/corpus/vocab/GIDs或Utargets/核心函数AST；生成reports/paired_{run}.md及JSON，不设事后质量gate。原G-only没有task_assignment字段，脚本已兼容，单任务control的实际assignment全g/u仍验证。每次run完成流程language_report→control_report→commit→Notion完整run+paired，必须等前一命令完成后再读报告。

## 连续输入：特征和两个smoke完成，8个正式run尚未启动

代码b7cf30b；修复提取设备da7ebc1，投影层更新验证477ffa9；文档docs/continuous_input_method.md。实现continuous_input.py/continuous_data.py，language_train可选continuous_input=quantized/residual，默认原路径不变。

冻结健康road RQ tokenizer与原corpus。每live块z64，q_l四码本向量；r_l=z−sum(q_<l)。两臂用相同四个pattern位置、共享Linear64→2048无bias（额外131072参数，seed31042，Nstd.02/sqrt64）和共同TRAIN q+r统计（每层mean64及scalarRMS）。U prompt只替换pattern input embedding，强校验实际ID序列/codes对应及labels全−100；绝不注入G答案。G输入输出完全原路径。U-only/Joint1:1都保持1024样本128步，同LoRA/new rows/任务分配；Joint512G512U；8正式配置continuous_{city}_{u|joint}_{quantized|residual}_seed42.json。预注册residual F1严格高于quantized，Joint还需G E增幅≤3%和64/64有效。相对原token-only还多了projector与输入lookup变化，不能归因单一量化信息；residual使用前级codes，不是完全不用quantizer。

CPU提取失败目录continuous_features_{city}_seed42已保留入board（0步）。首差TRAIN batch_start16：Ch852个code中1个、Po1028中3个差异，首差第4层，CPU距离gap2.648e−4/1.111e−4。改原CUDA后严格逐字匹配全部corpus，通过，未放宽门槛；两GPU提取实际Gitb86da906c09360819edbc23b22a15c82a26a10e5。

有效features位置：artifacts/continuous_features/continuous_features_{city}_seed42_gpu/features.pkl；全部SFT配置已改指这里。1024/256样本，Ch live blocks20189/4938，Po26117/6321。SHA Ch08f78be19ba6ca26836107cf7e277ebcbc43bd1c80bf0ffe4f7eb0ea666b294c，Po744144f74354a098add8e4aeeadf1ab2720e9eac83212f7a5e8b49897c7a704e。请不要重提取。

两个Chengdu Joint smoke（8条4G4U、1步、U4/G2）均完成入board：quantized实际Git7ad6692、residual2275033；2/2生成、U F1 .428571多数类，仅工程。保存projector相对seed31042初值maxupdate约.00020002，language_report已独立复核并写derived metrics；没有改原run metrics。未来正式训练还记录continuous_projector_max_update并拒绝0更新。adapter与continuous_projector.pt分别保存SHA，仅adapter不能重建U推理。

尚无正式continuous配对report脚本，可仿control_report核对两臂共同featureSHA/assignment/参数/训练步数/targets，预设gate在文档，不得事后改。

## 条件shuffle：实现已提交，两个正式评估尚未启动

代码75d6879，docs/condition_shuffle_method.md，configs/condition_shuffle_{city}_seed42.json，入口hierarchical_tokenizer.condition_shuffle --config configs/{name}.json。源为已完成sft_{city}_road_seed42，全部冻结，不训练。每城原64条joint bundle(start_time/day_type/trip_type)无自身置换（seed42017），保留city/route/index及原参考GPS；先复核adapter/corpus/vocab/base SHA，原64 NLL容差1e−5/1e−6，再原前2条seed42生成文本必须逐字一致，之后重seed42执行64条shuffle。否则直接失败不能当干预效果。报告完整8项/物理指标/文本改变比/实际type改变比例/成本/E差；边际分布不能独自证明条件满足或语言推理。

重载language_reload.py支持pretrained和random base，random需重建并核对初始化全参数SHA，saved新行覆盖init（无须再projection），微型BF16 save/reload及参数SHA测试通过。未支持连续projector模型通用重载，当前shuffle源为普通G-only所以不受影响。

## E-detail数学模块与两城冻结特征已完成；还没有头训练

3870f1e新增detail_head.py/tangent_basis/LocalDetailHead(regression,gaussian,ar1)，docs/detail_head_implementation.md。局部坐标切向+左法向、归一化offset/30；σsoftplus+.01并cap100/30，初值5/30；rho=.99sigmoid初始.1，两坐标各一，全局正相关；按gap/cadence指数衰减、block首reset；条件NLL含logσ/条件方差Jacobian，sample用同递推。4数学测试通过，含不规则间隔条件似然与稠密多元正态精确核对。新增6c499ae实现detail_data.py及docs/detail_feature_method.md（完整特征提取12表），5项detail测试通过3.41s（最新完整suite仍是此前57 passed）。两城CPU提取已完成并入board，直接lookup冻结原corpus code，绝不重新编码；真实point counts/parity/native时间锚点用于原decoder，缓存hidden64、局部目标offset/30、预测fraction处局部basis、旧dxy输出、referenceGPS与time/gap。这是oracle重构细节诊断准备，不是H2 token-only生成。源checkpoint/原corpus保持，CPU decoder新baseline需在同cache上评估，不能借旧GPU小差值。

特征输出artifacts/detail_features/detail_features_{city}_seed42/features.pkl，运行Git6c499aed2af9321c735bf88027f4e69305ab1af0；ChTRAIN/VAL点58315/14125、blocks20189/4938，SHA134954db5c898fe703d413c9bb8039d3289ea6369c11fd7b53d5005a56b92602；Po点44924/11065、blocks26117/6321，SHA6066883bf29e912603a1a275207989ccc21429d099ba58d80bf0b1aa4eb73968。0优化步、CPU23.36/25.53s。source_trunk含原dxy_head首Linear参数，可为三个新头共同初始化。请勿重提取。

仍没有head训练入口、GPS/局部偏移分布与ACF评估、训练配置或质量门槛；需要先冻结训练方法/12表，再按seed42快速训练。可在CPU上训练小头并与GPU上LLM任务并行；流匹配未实现。

## 尚未完成范围

初始化剩余3（均运行中）、两城shuffle、8连续正式、H4其它任务/端点路线生成、E4教师/弱标签、style/detail/content/POI等。E5学习边界未触发原规则成本gate，不做；多seed/HTP明确跳过。完整goal不得标complete或blocked，当前无外部阻塞。每轮维持Notion同步，不新增多seed或为正结果反复调阈值。
