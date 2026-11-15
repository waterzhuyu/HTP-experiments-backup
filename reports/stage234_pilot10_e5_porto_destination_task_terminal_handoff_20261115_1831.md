# E5 pilot10 Porto destination corpus completed / independent task terminal running: 2026-11-15 18:31+08

2026-11-15 18:31+08实核：Porto E5 road_only pilot10 destination语料于18:19:36 completed并真实退出，762.9538628552109秒，Git47ffb3dcb777645cec854a210aef60284c82b4c9；55完整源码current+producerGit一致。固定TRAIN51377/VAL2422，51/3共54 parquet片尾177/374 SHA另实核，TRAIN51070matched+307失败、VAL2405matched+17失败全部保留；target全road+EOS两token，TRAIN/VALprefix均值253.0541682075637/245.89099917423616，contextmax693/650，无截断/1.7B权重forward/optimizer，actual_budget_matched=false。runSHAe75294699276b7bfd3d34f617397b8271ffb4617afb138c74c869c4f18f6c55d，exit0receiptSHAc92c6f5d4329df9e6079aedef0801c307bb28bbd38807d66cb4570d32df63dbe。

CPU88 recovery attempt2自动18:20:14.316780+08启动自己的destination任务独立终态，Gitf329f52cfeca7431d8f6a8657aca4fa9261a9131，uv3103902/python3103905，父2853959/3103902、startticks1132670034/1132670037、ROOTcwd/完整argv/空CUDA/线程1核验；57完整源码current+producerGit一致。18:31:23快照仍running，无passed或receipt，将原Qwen tokenizer逐行重建53799行text/token/ID/边界/统计，307/17失败保留；非encoder/RQ/FMM独立数值重放或LLM/GPS质量。

恢复队列18新launch/17新receipt+3已有接纳，67ID尚未派发。旧attempt1仍stopped3/2、第三旧receipt缺失；独立adoption SHA3921ebbdfeac98d28c38149d4f1b6128f475b1b3f1df44b5d11fe4135596933a与23冻结机械SHA/316来源并集不变，原14/70/89/94、八训练各30与新96pins未改。8GPU各9662MiB被其他任务占用、0idle，共享CPUslot由任务终态持有。activation已登记未执行，不与当前或ready CPU88争抢；gap60未登记。六E3/CPU66/八E5训练均完成退出，原SFTdownstream失败退出1/0不恢复，rootcause/release/SFT=false，TEST封存；无完整两轮SFT/VALraw/LLM/GPS质量。

| 项 | 具体方法和差异 |
|---|---|
|1 样本/分割|Porto固定seed42整trip10% TRAIN51377/VAL2422，沿原TRAIN/VAL用户隔离，全实验同城共享ID，TEST封存。|
|2 视图/对齐|canonical ID顺序，原点prefix[0:floor(4N/5)]已用自己模型重新编码开放尾块；TRAIN307/VAL17失败prefix保留。前驱任务1024分片+尾177/374；本终态逐行重建。|
|3 输入/单位|prompt只含观测prefix编码/公开route和时间语义；先构造prompt再读独立road标签，不读端点坐标或全TRAIN class support。独立匹配/标签带SHA。|
|4 Encoder/downsampling|依赖自己的100epoch10% road_only E3-c三次stride2+块attention与passedCPU终态；任务writer消费自己的prefix编码和passed独立消费，不重新数值编码。|
|5 Token支持|prefix每非空road occurrence一64维RQ tuple，保留短尾/zero-dt/失败语义；目标为独立destination road ID+EOS两token，原Qwen tokenizer精确边界无截断。|
|6 Quantizer|来源4RQ32/64/128/256、dim64，前驱encoder/RQ已CPUFP32batch1；此任务工序无新RQ学习或数值重放。|
|7 Decoder/GPS|不解码GPS，不读取端点坐标构造prompt；独立road标签仅目标，不是LLM预测或oracle质量结果。|
|8 初始化/冻结|来源模型freshseed42原构造器无E3/full/其他layout warmstart；训练road embedding freeze=False。writer只原Qwen tokenizer，不加载1.7B权重、不训练新增行或LoRA。|
|9 目标/损失|写监督目标和完整text/token/边界，不计算loss或optimizer；未来SFT目标仅答复token，数值释放gate仍false。|
|10 超参/执行|CPU1空CUDA/sharedCPUslot，canonical1024+尾、失败不丢弃，唯一output且任何历史禁重试。无epoch/LR/训练步数/resume。|
|11 来源/验收|显式city/layout/task/manifest/owncost及终态/own100epoch模型+CPU终态/prefix编码+passed46源码消费/matching/labels；前驱writer55源码；当前独立终态verify_stage3_e5_pilot10_task_corpus共57完整源码current+producerGit与全来源SHA，逐行重新构建原Qwen text/token/ID/监督边界/长度/统计及完整tokenizer语义，实际exit0+producer退出+完整receipt后才能后继CPU预检，不能提前SFT。|
|12 同时变化/局限|given_route变destination同时改变prefix输入和两tokenroad目标；不是同实际tokencompute预算。自己的10%数据工程，不是1.7Bforward、数值根因、LLM/GPS质量或正式假设结果；TEST封存。|

```sh
uv run --frozen python -m htp_reproduction.verify_stage3_e5_pilot10_task_corpus --city porto --layout road_only --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage3_porto_e5_road_only_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --cost-run /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_porto_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_porto_e5_pilot10_train_cost_terminal_seed42_attempt1 --model-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_porto_e5_road_only_pilot10_tokenizer_terminal_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5_encoded/stage3_porto_e5_road_only_pilot10_prefix80_encoding_seed42_attempt1 --task destination --encoded-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_porto_e5_road_only_pilot10_prefix80_encoding_terminal_seed42_attempt1 --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5_tasks/stage3_porto_e5_road_only_pilot10_destination_corpus_seed42_attempt1 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_porto_prefix80_full_matching_seed42_attempt1 --labels /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_destination/stage2_porto_full_destination_labels_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_porto_e5_road_only_pilot10_destination_corpus_terminal_seed42_attempt1
```
