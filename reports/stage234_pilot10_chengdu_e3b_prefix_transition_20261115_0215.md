### Chengdu E3-b 10% prefix80编码及独立消费完成，destination语料接管

<date start="2026-11-15" start-time="02:15" time-zone="Asia/Shanghai" /> prefix80编码于02:08:04.629512+08 completed1581.8801413532346秒并真实退出，Git1c406ec0e15e2ae1d8b55c41dec2c54a9c4e7bae。固定TRAIN51653/VAL2605；TRAIN51611 matched+42 unmatched_disconnected、VAL2605 matched，失败全部保留。前缀点2356595/117750、RQ tuples888979/44512。26/2共28JSONL片尾453/557另核SHA，34源码current/producerGit一致。

原CPU自动02:08:22.936042—02:14:58.733699+08完成prefix80独立消费，passed395.8004623167217秒并退出，Gitc774abfa587e46255a5f25b62d6383a04f5df489。全54258 canonical ID、原prefix GPS指纹/route/support/时间/失败/grammar/码本统计与SHA核验，35源码一致；不是encoder/RQ/FMM数值重放或LLM质量。

CPU recovery attempt2现36launch35成功receipt，自动worker02:15:20.444287+08启动destination语料，Gitc774abfa。02:15:52.329431+08完整snapshot真实uv2239208/python2239211，父1578424/2239208、startticks1126880697/1126880699、ROOTcwd/实际--output、空CUDA/OMP MKL OPENBLAS1；41源码current/producerGit一致。只固定TRAIN51653/VAL2605，prefix prompt先构造再读独立road标签，不读端点坐标/全TRAIN class support，42失败保留；原Qwen tokenizer、road+EOS两token、1024+尾。仍running，无完成receipt或任务终态，无1.7B权重forward/optimizer。

六tokenizer全部100epoch2600updates完成退出；tokenizercontroller6launch正常退出，CPU恢复活36/35，原downstream失败退出1/0，14/70/89pin一致。8/8GPU符合空闲门槛，但CPUslot由destination语料占有。已登记microtrace唯一ID仍无output/launch/执行，review SHA2fc8d10662c03484cf14699dbf9ae979d0f78efbfd4bf70bbc039378ac48e077、52源码pin和原stopSHA不变。只在当前worker退出+receipt落盘、无其他CPUworker/预留且CPUslot/GPU均闲置时显式单次执行，不抢占/隐藏/绕锁/重建登记/复跑旧诊断或恢复失败队列。原根因和release_gate仍false。无完整两轮SFT/VALraw/LLM/GPS质量，TEST封存；E5兼容调度及其余阶段三四、实际tokencompute公平仍待推进。

| 方法项 | 本次具体方法 | 与源训练及旧全量的差异 |
|---|---|---|
| 1. 样本单元 | Chengdu固定seed42整trip10%，TRAIN51653/VAL2605，共54258 canonical ID；原TRAIN/VAL用户隔离，TEST封存 | 所有组共用同城ID，只缩trip数，原trip点数不缩 |
| 2. 视图/对齐 | 先抽整trip再取原点[0:floor(4N/5)] prefix80；原顺序与时间保留，开放尾块重新forward；旧独立prefix matching按SHA复用 | 不读未来点/原终点，不把prefix定义误称额外人口抽样；TRAIN42匹配失败保留 |
| 3. 输入/单位 | 原GPS FP32，Chengdu静态MBR lon[103.92,104.21]/lat[30.56,30.79]归一化；encoder读GPS/长度/观测块ID。秒数用于support；destination先从prefix构造prompt，再读取独立road标签 | 不读端点坐标/全TRAIN class support/旧answer；拟合统计只来自选中TRAIN，不声称只读10%磁盘字节 |
| 4. encoder | own100epoch10% E3-b，road occurrence内切≤8原点块，尾保留；块内conv、当前及历史块causal attention；hidden64/ch_multi[1,2,2,4]、3次ceil/2、每级2resblocks、2头/2层attention、非空块masked pool | 本次编码CPU1 FP32batch1真实重做forward；独立消费与语料构建不重跑encoder |
| 5. token支持 | 每非空块一个4级RQ tuple；空road显式empty；点0 incoming interval0，其他点拥有前一采样区间；dur固定expm1(linspace(0,log1p3600,17))分箱 | 开放尾块重新编码，无未来/参考修复；失败保留完整分母 |
| 6. 量化器 | RQ64维，四级32/64/128/256（base256整除[8,4,2,1]），beta.25/EMA.99；编码全冻结、codebook_hit恢复 | 不更新模型，不复用旧全量权重或codes冒充10% |
| 7. decoder/GPS | 三项均不执行decoder或GPS重建；语料仅原Qwen tokenizer，answer是destination road+EOS两token | 无1.7B权重forward/optimizer、oracle/LLM/GPS质量结果；GPS重建语义本工序不适用 |
| 8. 初始化/冻结 | 来源模型自己的freshseed42训练100epoch2600步+passed CPU模型终态；本工序全冻结。任务词表使用原Qwen tokenizer，canonical ID、完整answer/EOS边界，无截断 | 无新训练初始化或旧模型warmstart；未来SFT需自己独立seed42初始化 |
| 9. reconstruction/VQ loss | 本工序不计算重建/VQ训练loss、不更新参数 | 不适用；来源TRAIN loss不是本次质量结果 |
| 10. 任务loss/权重 | 只构建destination prompt及road+EOS监督文本/token，不计算CE或新loss | 不适用实际SFT，未配平prompt/padding/实际token compute；actual_budget_matched=false |
| 11. 运行参数 | CPU1、空CUDA、OMP/MKL/OPENBLAS1、sharedCPUslot；编码2048+尾，TRAIN26片尾453/VAL2片尾557；任务1024+尾，计划TRAIN51片尾453/VAL3片尾557 | 原CPU恢复队列自有工序顺序执行，无人工重复/自动retry/resume；不新增训练或队列 |
| 12. 核验/局限 | 独立消费全54258 ID、原prefix GPS指纹/route/点数/时间/块支持/失败、codes grammar及码本统计、Git/来源/分片SHA；任务需自己的独立text/token终态后才具备后续来源 | 不独立重跑encoder/RQ/FMM数值；nativecache历史未单独pin、前99checkpoint仅SHA/metadata、CUDA RNG格式局限继承。无正式结论/VAL质量；原SFT失败gate关闭 |

### prefix80真实编码

ID `stage2_chengdu_e3b_pilot10_prefix80_encoding_seed42_attempt1`；status `completed`；Git `1c406ec0e15e2ae1d8b55c41dec2c54a9c4e7bae`；started `2026-11-14T17:41:42.749839+00:00`；finished `2026-11-14T18:08:04.629512+00:00`；elapsed `1581.8801413532346` 秒。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3b_pilot10_prefix80_encoding_seed42_attempt1/run.json`；recordSHA `d286c1e9c73b215a55d979f67134df984e4597248fb9eac8bb9925fa906d4dec`（running为快照SHA）；exit0且实际argv消失receiptSHA `c9aa60bf30300b92980bae78755357e0eea8fec862bfd24335304a84c9c0b619`；34源码current/producerGit一致。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage2_pilot10_encode_run --city chengdu --variant E3-b --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3b_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --view prefix80 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_chengdu_prefix80_full_matching_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3b_pilot10_prefix80_encoding_seed42_attempt1
```

### prefix80编码独立消费

ID `stage2_chengdu_e3b_pilot10_prefix80_encoding_terminal_seed42_attempt1`；status `passed`；Git `c774abfa587e46255a5f25b62d6383a04f5df489`；started `2026-11-14T18:08:22.936042+00:00`；finished `2026-11-14T18:14:58.733699+00:00`；elapsed `395.8004623167217` 秒。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3b_pilot10_prefix80_encoding_terminal_seed42_attempt1.json`；recordSHA `459a4110c2ec8e33f7e95c930dafbf1def05013138691b599179ed37ca7e9ff9`（running为快照SHA）；exit0且实际argv消失receiptSHA `4c69c0c2083af40cd3322de2763f14ed9b29bb5c12013b1efae86b8cd2a34de5`；35源码current/producerGit一致。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage2_pilot10_encoded_source --city chengdu --variant E3-b --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3b_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --view prefix80 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3b_pilot10_prefix80_encoding_seed42_attempt1 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_chengdu_prefix80_full_matching_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3b_pilot10_prefix80_encoding_terminal_seed42_attempt1.json
```

### destination任务语料

ID `stage2_chengdu_e3b_pilot10_destination_corpus_seed42_attempt1`；status `running`；Git `c774abfa587e46255a5f25b62d6383a04f5df489`；started `2026-11-14T18:15:20.444287+00:00`；finished `尚未结束`；elapsed `未完成` 秒。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_chengdu_e3b_pilot10_destination_corpus_seed42_attempt1/run.json`；recordSHA `e4a873b7dd029c90d6418267ce6f384ebc84410a7183615453f81e3d2a2329fe`（running为快照SHA）；exit0且实际argv消失receiptSHA `尚无`；41源码current/producerGit一致。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage2_pilot10_task_corpus --city chengdu --variant E3-b --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3b_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3b_pilot10_prefix80_encoding_seed42_attempt1 --task destination --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_chengdu_prefix80_full_matching_seed42_attempt1 --labels /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_destination/stage2_chengdu_full_destination_labels_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_chengdu_e3b_pilot10_destination_corpus_seed42_attempt1
```


Notion原方案/执行页/E3b/原prefix编码完成卡及编码消费、destination语料两新卡同步；分页18组76运行=94唯一IDhas_more=false，69完成5失败1取消1运行，工程73/pilot10运行53。
