# E5 pilot10 Porto prefix80 encoding completed / independent consumer passed / destination corpus: 2026-11-15 18:07+08

2026-11-15 18:01+08实核：Porto E5 road_only pilot10 prefix80编码于17:56:51.871751+08 completed并真实退出，1862.9588788487017秒，Git 6e6a8e86945873d7f735feb5d10119e6bef12a4e；45完整源码current+producerGit相等。固定TRAIN51377/VAL2422，TRAIN51070 matched+307 unmatched_disconnected、VAL2405 matched+17失败全保留；前缀原点1748456/80547、RQ tuples1066949/48455。26/2共28 JSONL分片尾177/374 SHA另实核。runSHA 9f51e98e3d4d9af5334ae26c250d3ba8ad9f329bec6aa266698a94cbfa602a45，exit0receiptSHA 0a0e8f60e34aa8d0685fb1f1c70d2c5c109d2e40a15a57ebea591e71c856d018。

18:07+08更新：prefix80独立消费于18:06:15.799414+08 passed547.0781151615083秒，uv3077125/python3077128真实退出；46完整源码current+producerGit相等，全部53799 canonical IDs/原GPS指纹/route/support/time/失败/grammar/统计和SHA核验。TRAIN307/VAL17失败保留。runSHA a5f245d40f8bb094bd36c7c015864e3a68ed067d14caacabe92becc9a9cc2442，exit0receiptSHA 52a82937974a15f0c9ee9f070a852c34cc6616b36225aac8cd334b100d359dde。非encoder/RQ/FMM独立数值重放或LLM/GPS质量。

CPU88 recovery attempt2自动18:06:53.201779+08启动 stage3_porto_e5_road_only_pilot10_destination_corpus_seed42_attempt1，Git 47ffb3dcb777645cec854a210aef60284c82b4c9。18:07:12完整snapshot实核uv3088366/python3088369、父2853959/3088366、startticks1132589930/1132589932、ROOTcwd/完整--output/空CUDA/线程1，55源码current+producerGit相等。固定TRAIN51377/VAL2422，prefix prompt先构造后读独立road标签，不读端点坐标/全TRAIN class support，307/17失败保留；road+EOS两token、canonical1024+尾。仍running，无completed/任务终态/receipt，无1.7B权重forward/optimizer。

恢复队列17新launch/16新receipt+3已有接纳，68ID尚未派发。旧attempt1仍stopped3/2且第三旧receipt缺失，adoptionSHA3921ebbdfeac98d28c38149d4f1b6128f475b1b3f1df44b5d11fe4135596933a与23机械冻结SHA/316来源并集不变；原14/70/89/94、八训练各30及新96pins未改。8GPU各9662MiB被其他任务使用、0空闲，sharedCPUslot由destination任务持有。activation已登记未执行，不与当前或ready CPU88争抢；gap60未登记。六E3/CPU66及八E5训练均完成退出，原SFTdownstream失败退出1/0不恢复，rootcause/release/SFT=false；TEST封存，无完整两轮SFT/VALraw/LLM/GPS质量。

| 项 | 具体方法和差异 |
|---|---|
|1 样本/分割|Porto固定seed42整trip10% TRAIN51377/VAL2422，沿原TRAIN/VAL用户隔离，全实验同城共享ID，TEST封存。|
|2 视图/对齐|canonical ID顺序，原点prefix[0:floor(4N/5)]已用自己模型重新编码开放尾块；TRAIN307/VAL17失败prefix保留。任务1024分片+尾177/374。|
|3 输入/单位|prompt只含观测prefix编码/公开route和时间语义；先构造prompt再读独立road标签，不读端点坐标或全TRAIN class support。独立匹配/标签带SHA。|
|4 Encoder/downsampling|依赖自己的100epoch10% road_only E3-c三次stride2+块attention与passedCPU终态；任务writer消费自己的prefix编码和passed独立消费，不重新数值编码。|
|5 Token支持|prefix每非空road occurrence一64维RQ tuple，保留短尾/zero-dt/失败语义；目标为独立destination road ID+EOS两token，原Qwen tokenizer精确边界无截断。|
|6 Quantizer|来源4RQ32/64/128/256、dim64，前驱encoder/RQ已CPUFP32batch1；此任务工序无新RQ学习或数值重放。|
|7 Decoder/GPS|不解码GPS，不读取端点坐标构造prompt；独立road标签仅目标，不是LLM预测或oracle质量结果。|
|8 初始化/冻结|来源模型freshseed42原构造器无E3/full/其他layout warmstart；训练road embedding freeze=False。writer只原Qwen tokenizer，不加载1.7B权重、不训练新增行或LoRA。|
|9 目标/损失|写监督目标和完整text/token/边界，不计算loss或optimizer；未来SFT目标仅答复token，数值释放gate仍false。|
|10 超参/执行|CPU1空CUDA/sharedCPUslot，canonical1024+尾、失败不丢弃，唯一output且任何历史禁重试。无epoch/LR/训练步数/resume。|
|11 来源/验收|显式city/layout/task/manifest/owncost及终态/own100epoch模型+CPU终态/prefix编码+passed46源码消费/matching/labels；本writer55完整源码current+producerGit及全来源SHA。完成exit0后还须独立57源码文本token终态，不能提前SFT。|
|12 同时变化/局限|given_route变destination同时改变prefix输入和两tokenroad目标；不是同实际tokencompute预算。自己的10%数据工程，不是1.7Bforward、数值根因、LLM/GPS质量或正式假设结果；TEST封存。|

```sh
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_task_corpus --city porto --layout road_only --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage3_porto_e5_road_only_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --cost-run /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_porto_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_porto_e5_pilot10_train_cost_terminal_seed42_attempt1 --model-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_porto_e5_road_only_pilot10_tokenizer_terminal_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5_encoded/stage3_porto_e5_road_only_pilot10_prefix80_encoding_seed42_attempt1 --task destination --encoded-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_porto_e5_road_only_pilot10_prefix80_encoding_terminal_seed42_attempt1 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_porto_prefix80_full_matching_seed42_attempt1 --labels /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_destination/stage2_porto_full_destination_labels_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5_tasks/stage3_porto_e5_road_only_pilot10_destination_corpus_seed42_attempt1
```

Recording note: Initial18:01 writer stopped before tracked writes after consumer actually completed. Refreshed18:07 snapshot. First18:07 report writer wrote five reports then GPU listing pid/UUID column parsing failed; corrected only remaining runtime/board, read back all seven. No production attempt changes, queue restart or retry.
