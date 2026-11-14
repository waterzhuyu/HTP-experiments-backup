### Porto E3-b 10% given_route终态与CPU预检完成，prefix80编码接管

<date start="2026-11-15" start-time="03:47" time-zone="Asia/Shanghai" />

Porto E3-b given_route任务独立终态03:25:26.547437—03:34:24.118025+08 passed537.5709590408951秒并真实退出，固定TRAIN51377/VAL2422全53799行原Qwen text/token/ID/边界/统计重建；43源码current/producerGit一致。非encoder/RQ/FMM数值重放或LLM质量。

原CPU自动03:34:42.399740—03:37:16.323820+08完成given_route SFT CPU预检，153.92726850882173秒并退出，Gitf398e40f17e37fe41924c4681384e04e955aea71；48源码current/producerGit一致。102 reader边界、canonical后seed42+epoch两轮完整51377ID，各803组尾49；监督12160277/轮、24320554两轮，context25988446/轮。1606更新仍仅未来预算；无1.7B forward/optimizer，actual_budget_matched=false。

原CPU recovery attempt2现45launch44成功receipt，自动worker03:37:35.886805+08启动Porto E3-b prefix80编码，Gitf398e40f17e37fe41924c4681384e04e955aea71。03:47:11.786271+08完整snapshot真实uv2309272/python2309275、父1578424/2309272、startticks1127374243/1127374245，ROOTcwd/实际--output/空CUDA/OMP MKL OPENBLAS1，34源码current/producerGit核验。固定TRAIN51377/VAL2422先选trip再原点[0:floor(4N/5)]，自己的100epoch10%E3-b CPU1 FP32batch1重编码开放尾块，旧独立prefix matching按SHA复用，失败保留，2048+尾177/374。仍running、无完成receipt/独立消费，不提前放行或人工重复。

六tokenizer全100epoch2600updates完成退出；tokenizercontroller6launch正常退出，CPU恢复活45/44，原SFTdownstream失败退出1/0，14/70/89pin相同。8/8GPU闲置但CPUslot被prefix编码持有；microtrace唯一新ID仍已登记未执行、无output/launch，finalreviewSHA2fc8d10662c03484cf14699dbf9ae979d0f78efbfd4bf70bbc039378ac48e077、52pin/原stopSHA不变。当前worker退出+成功receipt、无CPUworker/预留且CPUslot/GPU均闲时才显式单次执行，不抢占/绕锁/隐藏argv/重建review/复跑旧诊断或恢复失败队列。rootcause/release_gate=false；无完整两轮SFT/VALraw/LLM/GPS质量，TEST封存。

| 方法项 | 本次具体方法 | 与源模型训练/旧全量的差异 |
|---|---|---|
| 1. 样本物理单元 | Porto固定seed42整trip10%，TRAIN51377/VAL2422，canonical ID；原TRAIN/VAL用户隔离，TEST封存 | 只缩trip数，不缩原单trip点数；所有组共用人口 |
| 2. 视图与覆盖 | given_route终态/预检消费native任务；prefix编码先选trip再取原点[0:floor(4N/5)]，开放尾块重新forward，不强制保留原终点 | prefix任务定义的前80%视图不是额外抽样；旧独立prefix matching只按SHA复用 |
| 3. 输入与单位 | 原GPS转FP32按冻结Porto MBR归一化；encoder接GPS/有效长度/块ID；秒数仅用于support。预检使用已认证token ID及answer边界 | 不用全TRAIN拟合统计；读取父文件再按固定ID选择，不声称只读10%磁盘字节 |
| 4. encoder/downsampling | own100epoch10% E3-b：road occurrence内≤8原点块，块内conv、当前及历史块causal attention，hidden64/ch_multi[1,2,2,4]，3次ceil/2、每级2resblocks、2头/2层attention；非空块masked pool | prefix真实CPU1 FP32 batch1重新编码；task终态/预检不重跑encoder |
| 5. token支持 | 每road occurrence切≤8原点块、尾保留，每非空块一个四级RQ tuple，空road显式empty；原点0的incoming interval0秒，其他点拥有前一采样区间；dur用expm1(linspace(0,log1p(3600),17))固定分箱 | 失败prefix保留原人口分母，开放尾块重新编码；不从终点/未来点修复 |
| 6. quantizer/codebook | RQ64维、四级32/64/128/256，base256整除[8,4,2,1]，beta.25/decay.99；全冻结并恢复codebook_hit | 不更新RQ，不复用旧全量codes冒充10% |
| 7. decoder/GPS | 三项均未执行decoder/GPS生成；预检未执行Qwen权重forward或optimizer | 不适用生成质量/端点评价；没有oracle或LLM轨迹结果 |
| 8. 初始化/冻结 | 编码用自己freshseed42训练100epoch/2600步且passedCPU终态的冻结模型；task终态重建原Qwen tokenizer；预检只认证base/vocab/来源 | 未来SFT须重新seed42初始化，不能继承工程权重；本次无新LLM初始化训练 |
| 9. reconstruction/VQ loss | 编码/终态/预检不计算重建或VQ训练损失，不更新参数 | 不适用，不能将来源TRAIN loss当新质量 |
| 10. 新loss/权重 | 本次无新loss。未来原SFT合同为answer+EOS CE总和除整个逻辑update实际监督token；prefix标签mask，无截断 | 仅账目和边界验证，不是CE实测/梯度等价证明 |
| 11. 数据/超参数 | CPU1空CUDA/sharedCPUslot；编码2048+尾。预检检查102 reader边界、canonical后seed42+epoch完整排列两轮，各803组尾49；micro2/有效64，未来1606update。原lr5e-4/wd1e-4/betas.9,.999/eps1e-8/clip1/5%warmup线性，LoRA16/32/.05，BF16base/FP32adapter/nonreentrant | 预算仅未来值；没有实际1606更新。每轮监督12160277/context25988446，两轮监督24320554；actual_budget_matched=false |
| 12. 评估/局限 | 任务终态全53799行重建text/token/边界/ID/统计/sourceSHA；预检两轮覆盖/reader与账目；prefix尚未完成，无独立消费receipt | 非encoder/RQ/FMM数值重放；nativecache历史未单独pin、前99checkpoint仅SHA/metadata、CUDA RNG格式限制继承。无resume/正式结论/VAL质量，原SFT失败门槛关闭 |

### given_route任务独立终态

ID `stage2_porto_e3b_pilot10_given_route_corpus_terminal_seed42_attempt1`；status `passed`；Git `26e0b9f5e25b3ae7965ffd5c7572c202afb1508c`；started `2026-11-14T19:25:26.547437+00:00`；finished `2026-11-14T19:34:24.118025+00:00`；elapsed `537.5709590408951秒`。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3b_pilot10_given_route_corpus_terminal_seed42_attempt1.json`；recordSHA `31043fea278b33f13a6a44dc60feadca38581c27b9c937de16ecbcddc8d643f0`（运行中为快照SHA）；exit0/真实argv消失receiptSHA `cc08f4b3d463339390ee1a9352e6ac2eebf7bf64aeecd4412715c6c97300a4eb`；43源码current/producerGit一致。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_task_corpus --city porto --variant E3-b --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3b_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3b_pilot10_full_native_encoding_seed42_attempt1 --task given_route --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3b_pilot10_given_route_corpus_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3b_pilot10_given_route_corpus_terminal_seed42_attempt1.json
```

### given_route SFT CPU预检

ID `stage2_porto_e3b_pilot10_given_route_sft_cpu_preflight_seed42_attempt1`；status `completed`；Git `f398e40f17e37fe41924c4681384e04e955aea71`；started `2026-11-14T19:34:42.399740+00:00`；finished `2026-11-14T19:37:16.323820+00:00`；elapsed `153.92726850882173秒`。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3b_pilot10_given_route_sft_cpu_preflight_seed42_attempt1/run.json`；recordSHA `44c881190d2a30fe3c3438c23789f3a88487baf04d4fc9f4791ce489e98aa573`（运行中为快照SHA）；exit0/真实argv消失receiptSHA `298920daf243add3261474c22173cd0a79b946450ee41ca13f432dd82346a989`；48源码current/producerGit一致。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage2_pilot10_sft_run --city porto --variant E3-b --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3b_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3b_pilot10_full_native_encoding_seed42_attempt1 --task given_route --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3b_pilot10_given_route_corpus_seed42_attempt1 --mode preflight --verification /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3b_pilot10_given_route_corpus_terminal_seed42_attempt1.json --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3b_pilot10_given_route_sft_cpu_preflight_seed42_attempt1
```

### prefix80真实编码

ID `stage2_porto_e3b_pilot10_prefix80_encoding_seed42_attempt1`；status `running`；Git `f398e40f17e37fe41924c4681384e04e955aea71`；started `2026-11-14T19:37:35.886805+00:00`；finished `尚未结束`；elapsed `未完成秒`。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3b_pilot10_prefix80_encoding_seed42_attempt1/run.json`；recordSHA `f1edaccc3abcb5f1877821266b5b45683bce6dcd3ad46b6e86855066165bcfe4`（运行中为快照SHA）；exit0/真实argv消失receiptSHA `尚无`；34源码current/producerGit一致。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage2_pilot10_encode_run --city porto --variant E3-b --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3b_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --view prefix80 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_porto_prefix80_full_matching_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3b_pilot10_prefix80_encoding_seed42_attempt1
```


Notion原方案/执行页/E3-b/原任务终态完成卡与新增CPU预检、prefix80编码卡同步。分页18组+85运行=103唯一ID，has_more=false；{'已完成': 78, '失败': 5, '已取消': 1, '运行中': 1}；工程82，pilot10运行62。本轮无源码改动/人工实验派发/新queue，诊断未执行，TEST封存。
