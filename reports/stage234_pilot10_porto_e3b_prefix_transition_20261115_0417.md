### Porto E3-b 10% prefix80编码、消费及destination语料完成，任务终态接管

<date start="2026-11-15" start-time="04:17" time-zone="Asia/Shanghai" /> prefix80编码于04:03:14.993990+08 completed1539.1076737288386秒，原uv2309272/python2309275真实退出。固定TRAIN51377/VAL2422：TRAIN51070matched+307unmatched_disconnected、VAL2405matched+17失败均保留；prefix点1748456/80547，RQ tuples1071440/48684。28JSONL片26/2尾177/374 SHA另实核，34源码current/producerGit一致。生产Gitf398e40f17e37fe41924c4681384e04e955aea71。

原CPU自动04:03:39.357158—04:09:03.487536+08完成独立编码消费，passed324.13308347016573秒并真实退出。全53799 canonical ID、原prefix GPS指纹/route/support/点数/时间/失败/grammar/码本统计与来源SHA核验，35源码一致；非encoder/RQ/FMM数值重放或LLM质量。

原CPU自动04:09:27.217508—04:17:09.768146+08完成destination任务语料，completed462.55113677307963秒并真实退出，原uv2334117退出。固定TRAIN51377/VAL2422，54parquet片51/3尾177/374 SHA另实核，41源码一致；307/17失败prefix保留。所有target是road+EOS两token，TRAIN/VAL prefix均值253.4912314849057/246.3637489677952、contextmax693/655，无截断，actual_budget_matched=false。先prefix prompt再读独立road标签，不读端点坐标或全TRAIN class support；无1.7B权重forward/optimizer。

CPU recovery attempt2现48launch47成功receipt，自动worker04:17:34.400995+08启动destination任务独立终态，Git1153eb43957841e0446512885278293d61789a0a（以上消费/语料亦同Git）。04:17:39.106098+08完整snapshot真实uv2340471/python2340474、父1578424/2340471、startticks1127614105/1127614107，ROOTcwd/实际--output/空CUDA/OMP MKL OPENBLAS1；43源码current/producerGit一致。全53799行原Qwen text/token/ID/边界/统计重建进行中，无passed/receipt，不提前放行SFT。后续仍由原CPU66队列接管，不人工重复或重试。

六tokenizer全部100epoch2600updates完成退出；tokenizercontroller6launch正常退出，CPU恢复活48/47，原SFTdownstream失败退出1/0，14/70/89pin一致。8/8GPU空闲但sharedCPUslot由任务终态持有。新microtrace唯一ID仍已登记未执行；review SHA2fc8d10662c03484cf14699dbf9ae979d0f78efbfd4bf70bbc039378ac48e077、52pin/原stopSHA需报告前再核。只在当前worker退出+成功receipt、无CPUworker/预留且CPUslot/GPU均闲时显式单次执行；不抢占/绕锁/隐藏argv/重建review/复跑旧诊断或恢复失败队列。rootcause/release_gate=false，无完整两轮SFT/VALraw/LLM/GPS质量；TEST封存。E5自身10%SFT/VAL兼容调度、其余阶段三四七任务/比例/实际tokencompute公平/数值gate待推进。

| 方法项 | 本次具体方法 | 与源训练及旧全量的差异 |
|---|---|---|
| 1. 样本单元 | Porto固定seed42整trip10%，TRAIN51377/VAL2422，共53799 canonical ID；原TRAIN/VAL用户隔离，TEST封存 | 所有组共用同城ID，只缩trip数，原trip点数不缩 |
| 2. 视图/对齐 | 先抽整trip再取原点[0:floor(4N/5)] prefix80；原顺序与时间保留，开放尾块重新forward；旧独立prefix matching按SHA复用 | 不读未来点/原终点，不把prefix定义误称额外人口抽样；TRAIN307/VAL17匹配失败保留 |
| 3. 输入/单位 | 原GPS FP32，Porto静态MBR 冻结Porto MBR归一化；encoder读GPS/长度/观测块ID。秒数用于support；destination先从prefix构造prompt，再读取独立road标签 | 不读端点坐标/全TRAIN class support/旧answer；拟合统计只来自选中TRAIN，不声称只读10%磁盘字节 |
| 4. encoder | own100epoch10% E3-b，road occurrence内切≤8原点块，尾保留；块内conv、当前及历史块causal attention；hidden64/ch_multi[1,2,2,4]、3次ceil/2、每级2resblocks、2头/2层attention、非空块masked pool | 本次编码CPU1 FP32batch1真实重做forward；独立消费与语料构建不重跑encoder |
| 5. token支持 | 每非空块一个4级RQ tuple；空road显式empty；点0 incoming interval0，其他点拥有前一采样区间；dur固定expm1(linspace(0,log1p3600,17))分箱 | 开放尾块重新编码，无未来/参考修复；失败保留完整分母 |
| 6. 量化器 | RQ64维，四级32/64/128/256（base256整除[8,4,2,1]），beta.25/EMA.99；编码全冻结、codebook_hit恢复 | 不更新模型，不复用旧全量权重或codes冒充10% |
| 7. decoder/GPS | 四项均不执行decoder或GPS重建；语料仅原Qwen tokenizer，answer是destination road+EOS两token | 无1.7B权重forward/optimizer、oracle/LLM/GPS质量结果；GPS重建语义本工序不适用 |
| 8. 初始化/冻结 | 来源模型自己的freshseed42训练100epoch2600步+passed CPU模型终态；本工序全冻结。任务词表使用原Qwen tokenizer，canonical ID、完整answer/EOS边界，无截断 | 无新训练初始化或旧模型warmstart；未来SFT需自己独立seed42初始化 |
| 9. reconstruction/VQ loss | 本工序不计算重建/VQ训练loss、不更新参数 | 不适用；来源TRAIN loss不是本次质量结果 |
| 10. 任务loss/权重 | 只构建destination prompt及road+EOS监督文本/token，不计算CE或新loss | 不适用实际SFT，未配平prompt/padding/实际token compute；actual_budget_matched=false |
| 11. 运行参数 | CPU1、空CUDA、OMP/MKL/OPENBLAS1、sharedCPUslot；编码2048+尾，TRAIN26片尾177/VAL2片尾374；任务1024+尾，计划TRAIN51片尾177/VAL3片尾374 | 原CPU恢复队列自有工序顺序执行，无人工重复/自动retry/resume；不新增训练或队列 |
| 12. 核验/局限 | 独立消费全53799 ID、原prefix GPS指纹/route/点数/时间/块支持/失败、codes grammar及码本统计、Git/来源/分片SHA；任务独立终态以原Qwen tokenizer逐行重新构建全部53799 prompt/answer/token/ID/边界/长度/统计及tokenizer完整语义；passed后才具备后续来源 | 不独立重跑encoder/RQ/FMM数值；nativecache历史未单独pin、前99checkpoint仅SHA/metadata、CUDA RNG格式局限继承。无正式结论/VAL质量；原SFT失败gate关闭 |

### prefix80真实编码

ID `stage2_porto_e3b_pilot10_prefix80_encoding_seed42_attempt1`；status `completed`；Git `f398e40f17e37fe41924c4681384e04e955aea71`；started `2026-11-15T03:37:35.886805+08:00`；finished `2026-11-15T04:03:14.993990+08:00`；elapsed `1539.1076737288386` 秒。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3b_pilot10_prefix80_encoding_seed42_attempt1/run.json`；recordSHA `ca5326384accf9e40ddaeae1c88ca6ee8cb3dd01c39ed27ff9d9cbca91b27fed`（running为快照SHA）；exit0且真实argv退出receiptSHA `c5b566983b1417f3f249c310e3c0ccfce78fdaeb680658a7cb08096ebab4282f`；34源码current/producerGit一致；分片SHA另核28项。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage2_pilot10_encode_run --city porto --variant E3-b --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3b_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --view prefix80 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_porto_prefix80_full_matching_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3b_pilot10_prefix80_encoding_seed42_attempt1
```

### prefix80编码独立消费

ID `stage2_porto_e3b_pilot10_prefix80_encoding_terminal_seed42_attempt1`；status `passed`；Git `1153eb43957841e0446512885278293d61789a0a`；started `2026-11-15T04:03:39.357158+08:00`；finished `2026-11-15T04:09:03.487536+08:00`；elapsed `324.13308347016573` 秒。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3b_pilot10_prefix80_encoding_terminal_seed42_attempt1.json`；recordSHA `1dd47a2aad33ec2b1682bcf8535398123265671c53e90506cb90323df1d56ca4`（running为快照SHA）；exit0且真实argv退出receiptSHA `61abd3e20c5d18a8f8eab65ea5c84c50ee4563fb22c73f502c1cb9a35ba096e3`；35源码current/producerGit一致；分片SHA另核0项。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage2_pilot10_encoded_source --city porto --variant E3-b --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3b_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --view prefix80 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3b_pilot10_prefix80_encoding_seed42_attempt1 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_porto_prefix80_full_matching_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3b_pilot10_prefix80_encoding_terminal_seed42_attempt1.json
```

### destination任务语料

ID `stage2_porto_e3b_pilot10_destination_corpus_seed42_attempt1`；status `completed`；Git `1153eb43957841e0446512885278293d61789a0a`；started `2026-11-15T04:09:27.217508+08:00`；finished `2026-11-15T04:17:09.768146+08:00`；elapsed `462.55113677307963` 秒。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3b_pilot10_destination_corpus_seed42_attempt1/run.json`；recordSHA `32c1873fec1513d7a09a6b6e386a801a490d40b2924d8356b5ab597b5d70fe7e`（running为快照SHA）；exit0且真实argv退出receiptSHA `f340a28c07a6ca71c69e121715ab238f6bb3a37ce967da6ae27b34101c4e156e`；41源码current/producerGit一致；分片SHA另核54项。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage2_pilot10_task_corpus --city porto --variant E3-b --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3b_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3b_pilot10_prefix80_encoding_seed42_attempt1 --task destination --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_porto_prefix80_full_matching_seed42_attempt1 --labels /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_destination/stage2_porto_full_destination_labels_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3b_pilot10_destination_corpus_seed42_attempt1
```

### destination任务独立终态

ID `stage2_porto_e3b_pilot10_destination_corpus_terminal_seed42_attempt1`；status `running`；Git `1153eb43957841e0446512885278293d61789a0a`；started `2026-11-15T04:17:34.400995+08:00`；finished `尚未完成`；elapsed `未完成` 秒。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3b_pilot10_destination_corpus_terminal_seed42_attempt1.json`；recordSHA `283c8489ea5a2cf9d5a0e20af7b84f128ef6c085a0958c58d8dca8ff803802b2`（running为快照SHA）；exit0且真实argv退出receiptSHA `尚无`；43源码current/producerGit一致；分片SHA另核0项。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_task_corpus --city porto --variant E3-b --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3b_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3b_pilot10_prefix80_encoding_seed42_attempt1 --task destination --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3b_pilot10_destination_corpus_seed42_attempt1 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_porto_prefix80_full_matching_seed42_attempt1 --labels /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_destination/stage2_porto_full_destination_labels_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3b_pilot10_destination_corpus_terminal_seed42_attempt1.json
```


Notion原方案/执行页/E3-b/原prefix编码完成卡与新增prefix消费、destination语料、destination终态卡同步。分页18组+88运行=106唯一ID，has_more=false；{'已完成': 81, '失败': 5, '已取消': 1, '运行中': 1}；工程85，pilot10运行65。本轮无源码改动/人工实验派发/新queue，诊断未执行，TEST封存。
