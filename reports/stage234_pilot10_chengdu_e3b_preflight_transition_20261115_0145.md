### Chengdu E3-b 10%任务终态、CPU预检完成，prefix80编码接管

<date start="2026-11-15" start-time="01:45" time-zone="Asia/Shanghai" /> Ch E3-b given_route任务独立终态于01:37:16.794887+08 passed570.5953938178718秒并真实退出，固定TRAIN51653/VAL2605全54258行原Qwen text/token/ID/边界/统计重建；43源码current/producerGit一致。不是encoder/RQ/FMM数值重放或LLM质量。

原CPU自动01:37:39.051917—01:40:58.589814+08完成given_route SFT CPU预检，199.5411520525813秒并退出；48源码current/producerGit一致，102 reader边界、canonical后seed42+epoch两轮完整51653ID、每轮808组尾5通过。每轮监督8449765/context18893119，两轮监督16899530；1616更新仅未来预算，无1.7B forward/optimizer，actual_budget_matched=false。

CPU recovery attempt2现34launch33成功receipt，自动worker01:41:42.749839+08启动Ch E3-b prefix80编码，Git1c406ec0e15e2ae1d8b55c41dec2c54a9c4e7bae。01:45:12.938400+08完整snapshot真实uv2207595/python2207598、父1578424/2207595、startticks1126678940/1126678942、ROOTcwd/真实--output/空CUDA/OMP MKL OPENBLAS1；34源码current/producerGit一致。固定TRAIN51653/VAL2605先选trip再[0:floor(4N/5)]，自己的100epoch10%E3-b CPU1 FP32 batch1重编码开放尾块、旧独立prefix匹配带SHA复用，失败保留，2048+尾453/557。仍running，尚无completed或独立消费receipt，不重复派发。

六tokenizer均完成并退出，原tokenizercontroller退出6launch、CPU恢复存活34/33、原downstream失败退出1/0，14/70/89pin一致。当前8/8 GPU符合空闲门槛，但共享CPUslot非阻塞检查被prefix编码占用。已登记microtrace唯一ID仍无output/launch/执行，finalreview SHA2fc8d10662c03484cf14699dbf9ae979d0f78efbfd4bf70bbc039378ac48e077、52pin与原stopSHA不变。只有当前worker退出+receipt落盘、无CPU预留且CPU/GPU均闲置时显式单次执行，不抢占/绕锁/恢复旧失败队列或复跑旧诊断。根因和release_gate仍false；无完整两轮SFT/VALraw/LLM/GPS质量，TEST封存。

| 方法项 | 本次具体方法 | 与源模型训练/旧全量的差异 |
|---|---|---|
| 1. 样本物理单元 | Chengdu固定seed42整trip10%，TRAIN51653/VAL2605，canonical ID；原TRAIN/VAL用户隔离，TEST封存 | 只缩trip数，不缩原单trip点数；所有组共用人口 |
| 2. 视图与覆盖 | given_route终态/预检消费native任务；prefix编码先选trip再取原点[0:floor(4N/5)]，开放尾块重新forward，不强制保留原终点 | prefix任务定义的前80%视图不是额外抽样；旧独立prefix matching只按SHA复用 |
| 3. 输入与单位 | 原GPS转FP32按Chengdu MBR lon[103.92,104.21]/lat[30.56,30.79]归一化；encoder接GPS/有效长度/块ID；秒数仅用于support。预检使用已认证token ID及answer边界 | 不用全TRAIN拟合统计；读取父文件再按固定ID选择，不声称只读10%磁盘字节 |
| 4. encoder/downsampling | own100epoch10% E3-b：road occurrence内≤8原点块，块内conv、当前及历史块causal attention，hidden64/ch_multi[1,2,2,4]，3次ceil/2、每级2resblocks、2头/2层attention；非空块masked pool | prefix真实CPU1 FP32 batch1重新编码；task终态/预检不重跑encoder |
| 5. token支持 | 每road occurrence内切≤8原点块、尾保留，每非空块一个四级RQ tuple，空road显式empty；原点0的incoming interval0秒，其他点拥有前一采样区间；dur用expm1(linspace(0,log1p(3600),17))固定分箱 | 失败prefix保留原人口分母，开放尾块重新编码；不从终点/未来点修复 |
| 6. quantizer/codebook | RQ64维、四级32/64/128/256，base256整除[8,4,2,1]，beta.25/decay.99；全冻结并恢复codebook_hit | 不更新RQ，不复用旧全量codes冒充10% |
| 7. decoder/GPS | 三项均未执行decoder/GPS生成；预检未执行Qwen权重forward或optimizer | 不适用生成质量/端点评价；没有oracle或LLM轨迹结果 |
| 8. 初始化/冻结 | 编码用自己freshseed42训练100epoch/2600步且passedCPU终态的冻结模型；task终态重建原Qwen tokenizer；预检只认证base/vocab/来源 | 未来SFT须重新seed42初始化，不能继承工程权重；本次无新LLM初始化训练 |
| 9. reconstruction/VQ loss | 编码/终态/预检不计算重建或VQ训练损失，不更新参数 | 不适用，不能将来源TRAIN loss当新质量 |
| 10. 新loss/权重 | 本次无新loss。未来原SFT合同为answer+EOS CE总和除整个逻辑update实际监督token；prefix标签mask，无截断 | 仅账目和边界验证，不是CE实测/梯度等价证明 |
| 11. 数据/超参数 | CPU1空CUDA/sharedCPUslot；编码2048+尾。预检检查102 reader边界、canonical后seed42+epoch完整排列两轮，各808组尾5；micro2/有效64，未来1616update。原lr5e-4/wd1e-4/betas.9,.999/eps1e-8/clip1/5%warmup线性，LoRA16/32/.05，BF16base/FP32adapter/nonreentrant | 预算仅未来值；没有实际1616更新。每轮监督8449765/context18893119，两轮监督16899530；actual_budget_matched=false |
| 12. 评估/局限 | 任务终态全54258行重建text/token/边界/ID/统计/sourceSHA；预检两轮覆盖/reader与账目；prefix尚未完成，无独立消费receipt | 非encoder/RQ/FMM数值重放；nativecache历史未单独pin、前99checkpoint仅SHA/metadata、CUDA RNG格式限制继承。无resume/正式结论/VAL质量，原SFT失败门槛关闭 |

### given_route任务独立终态

ID `stage2_chengdu_e3b_pilot10_given_route_corpus_terminal_seed42_attempt1`；status `passed`；Git `4e710348a073118d9ba0c171efe2040c00382754`；started `2026-11-14T17:27:46.199914+00:00`；finished `2026-11-14T17:37:16.794887+00:00`；elapsed `570.5953938178718秒`。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3b_pilot10_given_route_corpus_terminal_seed42_attempt1.json`；recordSHA `2b6dea33a44bedbb1e06140a411416ad7d789b72d54df20f11a4e00fb824eff4`（运行中为快照SHA）；exit0/真实argv消失receiptSHA `c5c75c1b8c1c5949b907a30996c6a07fe504582f3e249ebb786c22f7e80706e7`；43源码current/producerGit一致。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_task_corpus --city chengdu --variant E3-b --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3b_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3b_pilot10_full_native_encoding_seed42_attempt1 --task given_route --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_chengdu_e3b_pilot10_given_route_corpus_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3b_pilot10_given_route_corpus_terminal_seed42_attempt1.json
```

### given_route SFT CPU预检

ID `stage2_chengdu_e3b_pilot10_given_route_sft_cpu_preflight_seed42_attempt1`；status `completed`；Git `1c406ec0e15e2ae1d8b55c41dec2c54a9c4e7bae`；started `2026-11-14T17:37:39.051917+00:00`；finished `2026-11-14T17:40:58.589814+00:00`；elapsed `199.5411520525813秒`。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3b_pilot10_given_route_sft_cpu_preflight_seed42_attempt1/run.json`；recordSHA `b3f40a0256e3cc63702281c5ea7b2ad24b77e589da566ab7a2ffdeb171e33d7c`（运行中为快照SHA）；exit0/真实argv消失receiptSHA `3a6e8e03852a6779974470df13d77640a6786d868535debd75a8ca836ecc10ea`；48源码current/producerGit一致。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage2_pilot10_sft_run --city chengdu --variant E3-b --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3b_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3b_pilot10_full_native_encoding_seed42_attempt1 --task given_route --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_chengdu_e3b_pilot10_given_route_corpus_seed42_attempt1 --mode preflight --verification /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3b_pilot10_given_route_corpus_terminal_seed42_attempt1.json --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3b_pilot10_given_route_sft_cpu_preflight_seed42_attempt1
```

### prefix80真实编码

ID `stage2_chengdu_e3b_pilot10_prefix80_encoding_seed42_attempt1`；status `running`；Git `1c406ec0e15e2ae1d8b55c41dec2c54a9c4e7bae`；started `2026-11-14T17:41:42.749839+00:00`；finished `尚未结束`；elapsed `未完成秒`。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3b_pilot10_prefix80_encoding_seed42_attempt1/run.json`；recordSHA `b3590e435ec3cd5d8d6817fb2c44094085026a26b43272969fd71f096174fa65`（运行中为快照SHA）；exit0/真实argv消失receiptSHA `尚无`；34源码current/producerGit一致。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage2_pilot10_encode_run --city chengdu --variant E3-b --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3b_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --view prefix80 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_chengdu_prefix80_full_matching_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3b_pilot10_prefix80_encoding_seed42_attempt1
```


Notion原方案/执行页/E3b/原任务终态完成卡及预检、prefix编码两新卡同步；分页18组74运行=92唯一IDhas_more=false，67完成5失败1取消1运行，工程71/pilot10运行51。
