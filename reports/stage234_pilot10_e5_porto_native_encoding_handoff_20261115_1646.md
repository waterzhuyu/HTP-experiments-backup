# E5 pilot10 Porto native encoding completion / independent consumer: 2026-11-15 16:46+08

2026-11-15 16:46+08实核：Porto E5 road_only pilot10 native编码于16:44:20.943157+08 completed并真实退出，2218.3647369258106秒，Git 933f65e1903a7d5d8b87124f90d5523acbdce667；45完整源码current+producerGit相等。固定TRAIN51377/VAL2422全部encoded、missing_match_input0，原点2211241/101905、RQ tuples1288862/59306。26/2共28 JSONL分片、尾177/374 SHA另实核；runSHA bd6d8ef7e997480b5c69167437740a2f8004cf0191f071d47d588433098b10c8，exit0receiptSHA 1a764e7ad0da19f398f6d0bf200b2c2485d8d28f01628dd6c35e90f9c193c05f。full_native仅视图名，仍为固定10%；自己的100epoch模型真实CPU encoder/RQ forward，无旧全量codes替代。

CPU88 recovery attempt2自动16:44:47.400568+08启动 stage3_porto_e5_road_only_pilot10_full_native_encoding_terminal_seed42_attempt1，Git 8b1984bbdee5c261210b57e9755b747627b8f523。16:46:15完整snapshot核验真实uv2999668/python2999671、父2853959/2999668、startticks1132097354/1132097357，ROOTcwd/完整--output/空CUDA/线程1，46完整源码current+producerGit一致。将核验全部53799 canonical IDs、原GPS指纹、route、点数/时间/块支持、失败、grammar、码本统计及来源SHA；仍running，无passed或receipt，不独立重跑encoder/RQ/FMM数值或LLM/GPS质量。

恢复队列11新launch/10新receipt+3已有接纳，74ID尚未派发。旧attempt1仍stopped3/2且旧第三receipt缺失，adoptionSHA3921ebbdfeac98d28c38149d4f1b6128f475b1b3f1df44b5d11fe4135596933a及23冻结机械SHA/316来源并集不变；原14/70/89/94、八训练各30与新96pins未改。8GPU均1MiB0%、compute-process空，CPUslot由消费worker持有。activation已登记未执行，不与当前或ready CPU88争抢；gap60未登记。六E3/CPU66/八E5训练全完成退出，原SFTdownstream失败退出1/0不恢复，rootcause/release/SFT=false；TEST封存，无完整两轮SFT/VALraw/LLM/GPS质量。

| 项 | 具体方法和差异 |
|---|---|
|1 样本/分割|Porto同城固定seed42整trip10% TRAIN51377/VAL2422，先选trip，原点全保留；用户隔离、TEST封存。|
|2 视图/对齐|native全点；逐canonical ID回到原GPS物理行，核原坐标指纹/route occurrence/点数/时间/support；full_native不是全量。|
|3 输入/单位|原编码encoder用selectedTRAIN MBR归一化lonlat/length；时间秒、原GPS坐标保留；dxy仅训练decoder目标，速度不作road_only输入。|
|4 Encoder/downsampling|来源为自己的100epoch10%E5 road_only原E3-c探索架构，三次stride2+road块attention；本消费不重跑encoder，不是阶段二已选赢家。|
|5 Token支持|每非空road occurrence一个64维tuple；road_only无speed-gap切分；核所有原点/块支持，失败完整分母保留。|
|6 Quantizer|来源4级RQ32/64/128/256、dim64；消费逐行codes语法/码本使用统计，非独立RQ数值重放。|
|7 Decoder/GPS|前驱编码无decoder；本消费核原GPS指纹和metadata，不做LLM生成/GPS重建/质量评价。|
|8 初始化/冻结|来源训练freshseed42原构造器，无E3/full/其他layout RQ warmstart，Node2Vec road embedding训练freeze=False；来源编码全eval冻结。本工序不初始化或训练LLM。|
|9 目标/损失|本消费无loss/optimizer；原模型pointmean重建+blockmeanRQ权重各1、原logical rank分母不变。|
|10 超参/执行|CPU1/空CUDA/sharedCPUslot；消费前驱CPU1 FP32batch1的2048片+尾，26/2片尾177/374；全53799条，不截断不丢失败，无retry/resume。|
|11 来源/验收|显式city/layout/own模型及模型CPU终态/manifest/cost+成本终态/encoded/native匹配与cache SHA；46完整源码current+producerGit，真实producer退出+exit0receipt，完整同源合同后才放行后续。|
|12 同时变化/局限|从已完成真实编码切到独立来源/逐行消费，未改变模型/目标；不是独立encoder/RQ/FMM数值重放或LLM质量。同epoch/steps/cap非同实际tokencompute，actual_budget_matched及SFTrelease/formal/quality均false。|

```sh
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_encoded_source --city porto --layout road_only --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage3_porto_e5_road_only_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --cost-run /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_porto_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_porto_e5_pilot10_train_cost_terminal_seed42_attempt1 --model-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_porto_e5_road_only_pilot10_tokenizer_terminal_seed42_attempt1 --view full_native --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5_encoded/stage3_porto_e5_road_only_pilot10_full_native_encoding_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_porto_e5_road_only_pilot10_full_native_encoding_terminal_seed42_attempt1
```
