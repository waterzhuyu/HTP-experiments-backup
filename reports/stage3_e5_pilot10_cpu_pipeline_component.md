# E5 pilot10 CPU下游调度已接管等待

实现 `8ddf2f089838a67d1bc9cab7e550dce8c5e96242`；148相关回归128.78秒/4既有Transformer提示，另3边界测试6.42秒通过，共151项；CLIhelp通过。94源码/配置pin，4新增文件；原14/70/89和8训练各30pin未改。

`queue_stage3_e5_pilot10_cpu_20261115_attempt1`已真实启动，uv2585527/python2585531（历史定位，下次实时/proc核验）；88阶段、30秒、CPU1、空CUDA、单worker。当前0launch/0receipt，自己的100epoch/退出后才放行，禁止重复或人工派发。无GPU工程/SFT/VAL/TEST/full派发入口。

完整运行快照 2026-11-15T01:01:47.064704+00:00：8E5训练真实running、GPU0–7均预留、0idle；各30源码current/producerGit和最新checkpoint SHA通过（仅SHA，无tensor重载/resume）。

| 城市/布局 | epoch | updates | GPU |
|---|---:|---:|---:|
|chengdu/road_only|36|950|0|
|porto/road_only|34|890|1|
|chengdu/rule_gap0s|28|745|2|
|porto/rule_gap0s|30|785|3|
|chengdu/rule_gap15s|24|635|4|
|porto/rule_gap15s|25|665|5|
|chengdu/rule_gap30s|19|505|6|
|porto/rule_gap30s|18|490|7|

原CPU66完成退出，六E3训练完成，旧SFTqueue失败停止1/0；已完成diagnostic/microtrace不可复跑，rootcause/release_gate=false。Notion原方案/执行页/E5已同步，分页100+15与18组133唯一IDhas_more=false：101完成5失败1取消8运行，无新实验卡。

# E5 pilot10 CPU交接调度

只为已显式登记的两城road_only、rule_gap0s/15s/30s共8个独立tokenizer提供88项CPU交接。每个模型11项：模型CPU终态；native/given_route与prefix80/destination各编码、编码独立消费、任务语料、任务逐行终态、SFT CPU预检5项。gap60没有登记或派发，不纳入本计划。不是新GPU训练队列，不派发工程、两轮SFT、SFT CPU终态、VAL推理/评价、TEST或全量。原数值release_gate仍false。

## 准入与失败保留

`queue_stage3_e5_pilot10_cpu.py`等待阶段只导入标准库与轻量工具，不构建Torch模型、不扫描GPS。固定计划`configs/stage3_e5_pilot10_cpu_pipeline_20261115.json`登记88个独立ID、完整命令与各worker源码闭包。启动必须Gitclean且计划已提交；单例flock，30秒检查，最多一个CPUworker、空CUDA可见性与OMP/MKL/OPENBLAS/RAYON各1。

每周期先审阅全部8个训练的原registry/launch、所有同名历史attempt、真实/proc argv/cwd/ppid/start_ticks、来源current/producerGit SHA及run身份，不能仅凭running JSON或GPU瞬时利用率判断。任意来源failed/cancelled/未知状态、running但无真实进程、错误argv或额外attempt停止全部进一步派发。completed仍活则等待；仅自身100epoch/2600update、完整同城selectedTRAIN、真实producer退出、机械exit0和final model SHA满足时，才允许该模型CPU终态。其他7个模型无需同时完成，但仍须健康。

后继必须依赖全部指定成功receipt，且原producer真实退出。receipt包含完整job/command、workerGit、run SHA、child poll exit0与真实argv消失；完整identity/city/layout/own模型与cost/manifest、selected TRAIN/VAL计数、view/task、证书SHA及逐行终态/两轮索引覆盖再次检查。收集终态还核worker完整已登记源码闭包及current/producerGit。实际重型数据/模型认证由已有worker完成，不把调度合同称为独立数值重放。后续每次使用仍由worker重新认证来源与产物SHA。

输出、queue或历史attempt存在时绝不自动retry；新controller不接管已有工序。当前controller自有活子进程和已完成exit0receipt是唯一可继续识别的历史。任何新失败、残留、未知终态、receipt失配或源码变化，保留输出/log/exit/state并停止。没有resume。

## 共享锁交接

原E3 CPU66已完成退出；8个E5 GPU训练只在来源预检阶段持CPUslot。新controller只把本计划、身份已核验的E5训练argv视为GPU工作，其余ROOTcwd项目Python/uv进程均阻止CPU派发；不隐瞒cwd/argv。

启动时controller先取同一`stage234_pilot10_cpu_slot.lock`并再次查历史/proc/健康/依赖/cleanGit，持久化独立launch意图，建立真实带完整argv的pipe等待子进程；释放锁后才打开pipe允许worker导入。现有worker自行取得同一非阻塞锁后创建自己的run。controller不在worker期间重复持锁，防止自我锁冲突。worker导入窗口遇到独立人工worker先取得锁时，本次worker会失败，队列停止并保留attempt，不抢占或重试。此机制不宣称可原子约束不遵守共享锁的外部任务。运行中的真实argv/run先被记录到launch_observation，再写tracked报告。

## 方法与12项差异

| 项 | 具体方法和本组件影响 |
|---|---|
|1 样本单位/分母|固定seed42整trip10%：Ch TRAIN51653/VAL2605，Po51377/2422；各布局同城ID，不缩点。队列不另抽样。|
|2 视图/对齐|先选整trip；native全部原点；prefix[0:floor(4N/5)]重新编码开放尾块，失败保留；任务仍canonical ID。|
|3 输入/单位|已有E5 tokenizer：MBR归一化lonlat/length；规则只用真实正dt的incoming Haversine m/s划分边界，zero-dt未知；不新增输入。|
|4 编码/下采样|已有原E3-c固定探索架构，非阶段二赢家；各自100epoch后CPU1 FP32 batch1冻结编码。|
|5 token支持|road occurrence或已冻结gap规则；0/15/30是闭块最短经过秒数，非固定窗口；全部点/空块/短尾保留。|
|6 量化/码本|各自独立训练的dim64、4RQ32/64/128/256；不复用旧full/E3/其他布局权重。|
|7 decoder/GPS|模型终态检查final tensors；本队列不执行GPS decoder或生成质量评价。|
|8 初始化/冻结|已有各训练freshseed42原构造器，Node2Vec road embedding可训练；下游编码冻结；预检不构建LLM。|
|9 loss|不新增loss，不执行SFT forward/optimizer；原tokenizer pointmean重建+blockmeanRQ不改。|
|10 超参数|训练100epoch2600step协议不改；CPU1/编码batch1，2048+尾；任务1024+尾；预检两轮canonical排列，Ch1616/Po1606只是未来预算。|
|11 评价/核验|模型CPU终态；编码原GPS/ID/grammar/统计/SHA消费；任务原Qwen text/token/边界全行重建；预检reader/collator/两轮索引。非RQ/FMM/LLM数值重放。|
|12 同时变化/局限|只新增独立调度/锁交接/成功receipt和来源准入，不改已pin worker。不同布局块attention/latent/decoder支持/RQ分母不同，同epoch/step不等实际tokencompute预算；无质量/正式结论。|

生产模型终态前99checkpoint只SHA/metadata、final真实CPUtensor/optimizer检查，CUDA RNG只格式，无GPU恢复或resume。所有权重/GPS/token/parquet留远端。组件测试用合成模型/人口/证书；真实CLI/proc/flock短进程，以及3条合成trip真实随机原架构RQ+Qwen任务writer/逐行终态接入调度合同，不是生产100epoch/城市人口/完整88工序结果。
