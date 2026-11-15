# E5 pilot10 Porto task terminal passed / CPU preflight completed / prefix80 encoding: 2026-11-15 17:31+08

2026-11-15 17:31+08实核：Porto E5 road_only pilot10 given_route任务独立终态于17:19:26.357519+08 passed并真实退出，847.9027067199349秒，Git b1b66a61018bd17a97eaec378fd49092cc3b5cde；57完整源码current+producerGit一致。全部TRAIN51377/VAL2422共53799行原Qwen prompt/answer/text/token/ID/监督边界/长度/统计重建通过。runSHA c58f64e1bb742a93494f4596c11196f84a68c994ee7a1fdc80cd7e00ec72b51b，exit0receiptSHA 9de0630403f66db36e14559b18a2c0f0a9d5f5a670f185a3e0b3328711e5c1c5。非encoder/RQ/FMM独立数值重放或LLM/GPS质量。

Porto stage3_porto_e5_road_only_pilot10_given_route_sft_cpu_preflight_seed42_attempt1于17:25:18.173522+08 completed并真实退出，337.93189418129623秒，Git 6e6a8e86945873d7f735feb5d10119e6bef12a4e；63完整源码current+producerGit一致。102 reader分片边界、两轮各51377完整canonical ID排列、每轮803组尾49通过；监督12108002/轮、24216004两轮，context25936171/轮，逐ID目标长度与自己的road_only TRAIN成本一致。1606更新仅未来预算，无1.7B权重forward/optimizer，actual_budget_matched=false。runSHA 00f46d8f416ceff04dd4c38c1991b17087d286377b0d2df2cf1b4fd44cafc87e，exit0receiptSHA 95fd8a31560b8cefaf067a173d7175feff206a8f7155bb5f3ebc3ccdcb24f170。

CPU88 recovery attempt2自动17:25:48.913439+08启动 stage3_porto_e5_road_only_pilot10_prefix80_encoding_seed42_attempt1，Git 6e6a8e86945873d7f735feb5d10119e6bef12a4e。17:31:14完整snapshot核验真实uv3036779/python3036782、父2853959/3036779、startticks1132343551/1132343554、ROOTcwd/完整--output/空CUDA/线程1；45完整源码current+producerGit相等。固定TRAIN51377/VAL2422先抽整trip再原点[0:floor(4N/5)]prefix，自己的100epoch10%road_only模型+passedCPU终态，CPU1 FP32 batch1重新encoder/RQ forward和开放尾块；旧独立prefix匹配按SHA复用，失败保留，2048+尾177/374。仍running，无completed/独立消费/receipt，不提前放行。

恢复队列15新launch/14新receipt+3已有接纳，70ID尚未派发。旧attempt1仍stopped3/2且旧第三receipt缺失，adoptionSHA3921ebbdfeac98d28c38149d4f1b6128f475b1b3f1df44b5d11fe4135596933a及23冻结机械SHA/316来源并集不变；原14/70/89/94、八训练各30与新96pins未改。8GPU均1MiB0%、compute-process空，sharedCPUslot由prefix编码worker持有。activation已登记未执行，不与当前或ready CPU88争抢；gap60未登记。六E3/CPU66及八E5训练全完成退出，原SFTdownstream失败退出1/0不恢复，rootcause/release/SFT=false；TEST封存，无完整两轮SFT/VALraw/LLM/GPS质量。

### Given_route任务独立终态

| 项 | 具体方法和差异 |
|---|---|
|1 样本/分割|Porto固定seed42整trip10% TRAIN51377/VAL2422；先选trip再视图，保留原点，同城各实验共享ID、用户隔离，TEST封存。|
|2 视图/对齐|given_route只用自己的full_native编码canonical ID；native全点，1024行分片+尾177/374，失败保留，full_native不是全数据。|
|3 输入/单位|prompt只读旧公开route描述，绝不读旧answer；目标用自己的10% codes/duration语法。底层GPS坐标/秒及selectedTRAIN归一化来源绑定。|
|4 Encoder/downsampling|来源自己的100epoch10% road_only原E3-c，三次stride2+road块attention，仅探索固定架构非赢家；本工序不重做encoder。|
|5 Token支持|来源每非空road occurrence一64维tuple，无speedgap切分；目标保留已认证块支持和duration语法，追加EOS，原Qwen tokenizer验证原子邻接及完整边界。|
|6 Quantizer|来源4RQ32/64/128/256、dim64；本工序消费自己的passed编码链，不用旧全量codes、不重跑RQ数值。|
|7 Decoder/GPS|前驱只构建任务文本与token；本终态独立重建并核验，不执行decoder/GPS生成或质量评价。|
|8 初始化/冻结|来源训练freshseed42原构造器、无E3/full/其他layout warmstart；Node2Vec road embedding训练freeze=False，前驱编码eval冻结。本工序只用Qwen tokenizer，无1.7B权重或LoRA初始化。|
|9 目标/损失|独立重新构建prompt/answer/text/token/监督边界与长度账目，无loss/optimizer；来源训练pointmean重建+blockmeanRQ各1、原logical rank分母。|
|10 超参/执行|CPU1、空CUDA、sharedCPUslot、canonical1024+尾、无截断/丢失败、无retry/resume。两轮SFT1616/1606属于未来预算，本工序0训练更新。|
|11 来源/验收|显式city/layout/task、own模型+CPU终态、同城manifest、owncost+原输入重放终态、own编码+passed独立消费；本终态57完整源码current+producerGit，前驱writer55源码；所有前驱真实退出与receipt。全部逐行text/token/边界/长度/统计及完整tokenizer语义重建通过、exit0真实退出后才放行63源码CPU预检，不提前SFT。|
|12 同时变化/局限|从已完成公开route条件语料切到独立逐行文本token重建，未改架构/训练目标；不是RQ/FMM数值重放、LLM输出或GPS质量。同epoch/steps/cap非同实际tokencompute，actual_budget_matched/rootcause/release/SFT/formal均false。|

### SFT CPU预检

| 项 | 具体方法和差异 |
|---|---|
|1 样本/分割|Porto固定seed42整trip10% TRAIN51377/VAL2422；先选整trip再视图，不缩原点；同城共享ID、原用户隔离，TEST封存。本预检排列只用TRAIN。|
|2 视图/对齐|自己的full_native→given_route已认证语料；canonical ID Arrow索引，真实物理分片边界collator检查102位置，两轮seed42+epoch完整排列，各803组尾49，无截断丢尾。|
|3 输入/单位|prompt来源旧公开route描述不读旧answer；target来自自己的10%编码duration语法+EOS。底层GPS坐标/秒和selectedTRAIN归一化链认证，原Qwen tokenizer完整语义。|
|4 Encoder/downsampling|来源own100epoch10% road_only E3-c三次stride2+块attention，仅探索架构非阶段二赢家；来源认证会CPU加载RQ，本预检不新编码。|
|5 Token支持|每非空road occurrence一64维tuple，无speedgap切分；逐ID目标长度与自己的已认证road_only TRAIN成本NPZ一致。监督12108002/轮，context25936171/轮。|
|6 Quantizer|来源4RQ32/64/128/256、dim64；不复用旧full训练权重或codes，不执行新的量化实验。|
|7 Decoder/GPS|不生成GPS、不解码或评价；不使用VAL质量选模型。|
|8 初始化/冻结|来源训练freshseed42无warmstart、Node2Vec road embedding训练freeze=False；前驱编码eval冻结。本工序fixedbase文件SHA不反序列化1.7B权重，无LoRA初始化/forward/optimizer。|
|9 目标/损失|只核验数据/监督边界/长度/索引/预算，不计算LLM loss；来源pointmean重构+blockmeanRQ各1。TRAIN两轮监督24216004，非实际训练消耗。|
|10 超参/执行|CPU1空CUDA/sharedCPUslot；未来micro2/有效64/两轮1606update、尾49完整保留。最长context64和target64仅选择记录，未执行工程更新。无retry/resume。|
|11 来源/验收|显式city/layout/task，own模型/CPU终态、manifest、cost/原输入重放终态、编码/独立消费、语料/逐行text-token终态；63完整源码current+producerGit、真实退出/exit0receipt。全部canonical排列与目标长度账目通过。|
|12 同时变化/局限|从独立文本token核验转为真实reader/采样/预算预检，未改变架构/目标。0 LLM更新；同epoch/cap不等于实际tokencompute公平，actual_budget_matched/rootcause/release/SFT=false。工程/CPU预检完成不等于生产SFT释放。|

### Prefix80编码

| 项 | 具体方法和差异 |
|---|---|
|1 样本/分割|Porto固定seed42整trip10% TRAIN51377/VAL2422；同城所有实验共享ID和原用户隔离；不缩被选trip原点，TEST封存。|
|2 视图/对齐|先选trip再原索引[0:floor(4N/5)]prefix，canonical ID对齐；开放尾块重新forward，不裁全轨迹codes代替；2048+尾177/374，失败全保留。|
|3 输入/单位|原GPS经selectedTRAIN MBR归一化lonlat/length输入；真实秒/原点索引支持，dxy仅decoder目标。匹配采用独立prefix旧静态结果SHA绑定，不用未来点/endpoint标签。|
|4 Encoder/downsampling|自己的100epoch10% road_only原E3-c三次stride2+块attention；独立freshseed42训练模型及passed CPU终态。实际CPU FP32 batch1编码，不复用旧全量codes。|
|5 Token支持|每非空road occurrence一64维tuple，road_only无speedgap切分；prefix重新构建块/开放尾支持，保留短尾/空road/zero-dt语义与失败分母。|
|6 Quantizer|4RQ32/64/128/256、dim64；自己训练码本eval冻结，实际encoder/RQ forward；源码/码本状态及语法/统计登记。|
|7 Decoder/GPS|本工序不调用decoder、不生成GPS、不作质量评分；输出codes和支持/时间/route/failure等元数据。|
|8 初始化/冻结|来源训练freshseed42原构造器无其他layout/E3/full warmstart，Node2Vec road embedding训练freeze=False；编码阶段所有模型参数eval冻结，无新增初始化/优化。|
|9 目标/损失|本工序0训练更新/无loss。来源训练pointmean重构+blockmeanRQ各1、原logical rank分母；无新增一致性或风格损失。|
|10 超参/执行|CPU1空CUDA、FP32 batch1、sharedCPUslot、独立output、2048分片+尾；模型100epoch/2600updates已完成，编码无epoch/optimizer/resume/自动retry。|
|11 来源/验收|显式city/layout/manifest/owncost及重放终态/自己的100epoch模型+CPU终态/prefix matching；45完整源码current+producerGit和所有来源SHA，原producer真实退出。完成exit0/完整人口后还须46源码独立消费，不提前下游。|
|12 同时变化/局限|从native视图转prefix80会改变点支持、尾块、route匹配和RQ数量；不是仅重命名。同epoch/steps不等实际tokencompute；编码不是LLM预测或质量结论，rootcause/release/SFT=false。|

```sh
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_encode_run --city porto --layout road_only --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage3_porto_e5_road_only_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --cost-run /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_porto_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_porto_e5_pilot10_train_cost_terminal_seed42_attempt1 --model-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_porto_e5_road_only_pilot10_tokenizer_terminal_seed42_attempt1 --view prefix80 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_porto_prefix80_full_matching_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5_encoded/stage3_porto_e5_road_only_pilot10_prefix80_encoding_seed42_attempt1
```
