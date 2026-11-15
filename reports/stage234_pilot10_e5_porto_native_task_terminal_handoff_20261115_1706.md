# E5 pilot10 Porto native consumer passed / task completed / task terminal: 2026-11-15 17:06+08

2026-11-15 17:01+08实核：Porto E5 road_only pilot10 native编码独立消费于16:52:18.118340+08 passed并真实退出，450.87876788526773秒，Git 8b1984bbdee5c261210b57e9755b747627b8f523；46完整源码current+producerGit一致。全TRAIN51377/VAL2422共53799 canonical IDs、原GPS指纹、route、点数/时间/块支持、失败、grammar、码本统计及来源SHA核验通过。runSHA34f5c0ab505718cbc39db85e0ef642074f22ec41f14a9a9b3d3714fb9c65992b，exit0receiptSHA24473cd1a832b8c8d5c06e85bb8d480c93db6d181797bacf0116491dc526d854。非encoder/RQ/FMM独立数值重放或LLM/GPS质量。

Porto stage3_porto_e5_road_only_pilot10_given_route_corpus_seed42_attempt1于17:04:51.248462+08 completed并真实退出，742.1254078038037秒，Git b1b66a61018bd17a97eaec378fd49092cc3b5cde；55完整源码current+producerGit一致。固定TRAIN51377/VAL2422，51/3共54 parquet片尾177/374 SHA另实核。TRAINtarget均值235.66969655682504/max698、contextmax1335；VALtarget均值229.88852188274154/max655、contextmax1205，无截断、actual_budget_matched=false。只读旧公开route desc不读旧answer，自己的10% native codes作为目标，原Qwen tokenizer；无1.7B权重forward/optimizer。runSHA09b24ba1ee3914b4f1f0f718bb6fc9c3ef6d28de76200cd05937c79ff80de2c3，exit0receiptSHAc016b2b743a4423d744f2a01d167a4e042b7a34d3d7acb96b3432d04402cf467。

CPU88 recovery attempt2自动17:05:18.455433+08启动 stage3_porto_e5_road_only_pilot10_given_route_corpus_terminal_seed42_attempt1，Git b1b66a61018bd17a97eaec378fd49092cc3b5cde。17:05:50完整snapshot核验真实uv3018106/python3018109、父2853959/3018106、startticks1132220467/1132220470、ROOTcwd/完整--output/空CUDA/线程1；57完整源码current+producerGit相等。将用原Qwen tokenizer逐行重建全部53799行prompt/answer/text/token/ID/监督边界/长度/统计与SHA；仍running，无passed或receipt，非encoder/RQ/FMM数值重放或LLM/GPS质量，不能直接SFT。

恢复队列13新launch/12新receipt+3已有接纳，72ID尚未派发。旧attempt1仍stopped3/2且旧第三receipt缺失，adoptionSHA3921ebbdfeac98d28c38149d4f1b6128f475b1b3f1df44b5d11fe4135596933a及23冻结机械SHA/316来源并集不变；原14/70/89/94、八训练各30与新96pins未改。8GPU均1MiB0%、compute-process空，sharedCPUslot由任务终态worker持有。activation已登记未执行，不与当前或ready CPU88争抢；gap60未登记。六E3/CPU66及八E5训练全完成退出，原SFTdownstream失败退出1/0不恢复，rootcause/release/SFT=false；TEST封存，无完整两轮SFT/VALraw/LLM/GPS质量。

### Given_route语料方法

| 项 | 具体方法和差异 |
|---|---|
|1 样本/分割|Porto固定seed42整trip10% TRAIN51377/VAL2422；先选trip再视图，保留原点，同城各实验共享ID、用户隔离，TEST封存。|
|2 视图/对齐|given_route只用自己的full_native编码canonical ID；native全点，1024行分片+尾177/374，失败保留，full_native不是全数据。|
|3 输入/单位|prompt只读旧公开route描述，绝不读旧answer；目标用自己的10% codes/duration语法。底层GPS坐标/秒及selectedTRAIN归一化来源绑定。|
|4 Encoder/downsampling|来源自己的100epoch10% road_only原E3-c，三次stride2+road块attention，仅探索固定架构非赢家；本工序不重做encoder。|
|5 Token支持|来源每非空road occurrence一64维tuple，无speedgap切分；目标保留已认证块支持和duration语法，追加EOS，原Qwen tokenizer验证原子邻接及完整边界。|
|6 Quantizer|来源4RQ32/64/128/256、dim64；本工序消费自己的passed编码链，不用旧全量codes、不重跑RQ数值。|
|7 Decoder/GPS|只构建任务文本与token，未执行decoder/GPS生成或质量评价。|
|8 初始化/冻结|来源训练freshseed42原构造器、无E3/full/其他layout warmstart；Node2Vec road embedding训练freeze=False，前驱编码eval冻结。本工序只用Qwen tokenizer，无1.7B权重或LoRA初始化。|
|9 目标/损失|生成prompt/answer/text/token/监督边界与长度账目，无loss/optimizer；来源训练pointmean重建+blockmeanRQ各1、原logical rank分母。|
|10 超参/执行|CPU1、空CUDA、sharedCPUslot、canonical1024+尾、无截断/丢失败、无retry/resume。两轮SFT1616/1606属于未来预算，本工序0训练更新。|
|11 来源/验收|显式city/layout/task、own模型+CPU终态、同城manifest、owncost+原输入重放终态、own编码+passed独立消费；55完整源码current+producerGit、真实producer退出与receipt。完成后仍须自己57源码文本token逐行终态及63源码CPU预检，不提前SFT。|
|12 同时变化/局限|从已通过编码独立核验切到公开route条件任务构建，未改架构/训练目标；不是RQ/FMM数值重放、LLM输出或GPS质量。同epoch/steps/cap非同实际tokencompute，actual_budget_matched/rootcause/release/SFT/formal均false。|

### 独立任务终态方法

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

```sh
uv run --frozen python -m htp_reproduction.verify_stage3_e5_pilot10_task_corpus --city porto --layout road_only --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage3_porto_e5_road_only_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --cost-run /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_porto_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_porto_e5_pilot10_train_cost_terminal_seed42_attempt1 --model-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_porto_e5_road_only_pilot10_tokenizer_terminal_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5_encoded/stage3_porto_e5_road_only_pilot10_full_native_encoding_seed42_attempt1 --task given_route --encoded-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_porto_e5_road_only_pilot10_full_native_encoding_terminal_seed42_attempt1 --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5_tasks/stage3_porto_e5_road_only_pilot10_given_route_corpus_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_porto_e5_road_only_pilot10_given_route_corpus_terminal_seed42_attempt1
```
