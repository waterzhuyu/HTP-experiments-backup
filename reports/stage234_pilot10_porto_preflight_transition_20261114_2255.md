## Porto 10%任务终态、预检完成与prefix编码交接

<date start="2026-11-14" start-time="22:55" time-zone="Asia/Shanghai" /> 实查：Porto given_route任务终态passed574.644975秒，完整TRAIN51377/VAL2422共53799行重建；CPU预检completed154.719155秒，两轮完整TRAIN排列、每轮803组尾49、102 reader边界通过。每轮监督12108002/context25936171，两轮监督24216004；1606更新仅未来预算，无1.7B forward/optimizer。

原CPU recovery attempt2已18launch/17成功receipt，自动22:52:53+08启动Porto E3-c pilot10 prefix80编码。真实uv2000075/python2000078，父1578424/2000075，ROOTcwd、CPU1空CUDA，实际--output与running记录一致；尚无完成或独立消费。先选固定trip后取[0:floor(4N/5)]前缀，自己的100epoch10%模型重新编码，开放尾块重算、失败保留；不手工重复派发。

22:54:59+08四训练Cha66epoch1730步/Chb54epoch1410步/Poa66epoch1735步/Pob54epoch1420步，最新checkpoint SHA通过（仅SHA，无tensor重载/resume）。tokenizer控制器6launch正常退出、CPU恢复队列存活、downstream失败退出1launch0receipt；14/70/89pin一致。GPU0空闲，但共享CPUslot被prefix编码持有；已审阅诊断ID仍无output/launch，51源码与原stopSHA一致，继续等待窗口，不抢占、不重启旧队列。无两轮SFT/VALraw/LLM/GPS质量，TEST封存。

| 方法项 | 本次具体方法 | 与源模型训练/旧全量的差异 |
|---|---|---|
| 1. 样本物理单元 | Porto固定seed42整trip10%，TRAIN51377/VAL2422，canonical ID；原TRAIN/VAL用户隔离，TEST封存 | 只缩trip数，不缩原单trip点数；所有组共用人口 |
| 2. 视图与覆盖 | given_route终态/预检消费native任务；prefix编码先选trip再取原点[0:floor(4N/5)]，开放尾块重新forward，不强制保留原终点 | prefix任务定义的前80%视图不是额外抽样；旧独立prefix matching只按SHA复用 |
| 3. 输入与单位 | 原GPS转FP32按Porto MBR lon[-8.69,-8.55]/lat[41.13,41.19]归一化；encoder接GPS/有效长度/块ID；秒数仅用于support。预检使用已认证token ID及answer边界 | 不用全TRAIN拟合统计；读取父文件再按固定ID选择，不声称只读10%磁盘字节 |
| 4. encoder/downsampling | own100epoch10% E3-c：块内conv、当前及历史块causal attention，hidden64/ch_multi[1,2,2,4]，3次ceil/2、每级2resblocks、2头/2层attention；非空块masked pool | prefix真实CPU1 FP32 batch1重新编码；task终态/预检不重跑encoder |
| 5. token支持 | 每非空road occurrence一个四级RQ tuple，空road显式empty；原点0的incoming interval0秒，其他点拥有前一采样区间；dur用expm1(linspace(0,log1p(3600),17))固定分箱 | 失败prefix保留原人口分母，开放尾块重新编码；不从终点/未来点修复 |
| 6. quantizer/codebook | RQ64维、四级32/64/128/256，base256整除[8,4,2,1]，beta.25/decay.99；全冻结并恢复codebook_hit | 不更新RQ，不复用旧全量codes冒充10% |
| 7. decoder/GPS | 三项均未执行decoder/GPS生成；预检未执行Qwen权重forward或optimizer | 不适用生成质量/端点评价；没有oracle或LLM轨迹结果 |
| 8. 初始化/冻结 | 编码用自己freshseed42训练100epoch/2600步且passedCPU终态的冻结模型；task终态重建原Qwen tokenizer；预检只认证base/vocab/来源 | 未来SFT须重新seed42初始化，不能继承工程权重；本次无新LLM初始化训练 |
| 9. reconstruction/VQ loss | 编码/终态/预检不计算重建或VQ训练损失，不更新参数 | 不适用，不能将来源TRAIN loss当新质量 |
| 10. 新loss/权重 | 本次无新loss。未来原SFT合同为answer+EOS CE总和除整个逻辑update实际监督token；prefix标签mask，无截断 | 仅账目和边界验证，不是CE实测/梯度等价证明 |
| 11. 数据/超参数 | CPU1空CUDA/sharedCPUslot；编码2048+尾。预检检查102 reader边界、canonical后seed42+epoch完整排列两轮，各803组尾49；micro2/有效64，未来1606update。原lr5e-4/wd1e-4/betas.9,.999/eps1e-8/clip1/5%warmup线性，LoRA16/32/.05，BF16base/FP32adapter/nonreentrant | 预算仅未来值；没有实际1606更新。每轮监督12108002/context25936171，两轮监督24216004；actual_budget_matched=false |
| 12. 评估/局限 | 任务终态全53799行重建text/token/边界/ID/统计/sourceSHA；预检两轮覆盖/reader与账目；prefix尚未完成，无独立消费receipt | 非encoder/RQ/FMM数值重放；nativecache历史未单独pin、前99checkpoint仅SHA/metadata、CUDA RNG格式限制继承。无resume/正式结论/VAL质量，原SFT失败门槛关闭 |

### given_route任务独立终态

ID `stage2_porto_e3c_pilot10_given_route_corpus_terminal_seed42_attempt1`；status `passed`；Git `0f7a8e1503af154093ec610aa67942cb72ad2814`；started `2026-11-14T14:39:24.123036+00:00`；finished `2026-11-14T14:48:58.767623+00:00`；elapsed `574.6449754685163秒`。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3c_pilot10_given_route_corpus_terminal_seed42_attempt1.json`；record SHA `d7ef671f0fd6e3af5ff0cb5900d025d8c0361fadf710736ab099e19fbbfc4cf8`（运行中记录是快照SHA）；receipt SHA `10bf17c71a3155a9d6f4716f1b59312461123c1d13fec3296f975c934106a77c`；源码43项对当前文件及producer Git一致。实际producer匹配严格使用module/--output，不把consumer来源路径当producer存活。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_task_corpus --city porto --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3c_pilot10_full_native_encoding_seed42_attempt1 --task given_route --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3c_pilot10_given_route_corpus_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3c_pilot10_given_route_corpus_terminal_seed42_attempt1.json
```

### given_route SFT CPU预检

ID `stage2_porto_e3c_pilot10_given_route_sft_cpu_preflight_seed42_attempt1`；status `completed`；Git `a7edb3f69f7894e8e8239794510811efb4a18013`；started `2026-11-14T14:49:57.122730+00:00`；finished `2026-11-14T14:52:31.838637+00:00`；elapsed `154.7191547062248秒`。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3c_pilot10_given_route_sft_cpu_preflight_seed42_attempt1/run.json`；record SHA `0db3a3a22f61d051866a8f484fde0b9f91961dde73c1ea059aade3f356cb025c`（运行中记录是快照SHA）；receipt SHA `7c12da295b16f2f7dd2529615b5b62c9a9f1ab48859546cb072f19412d64cff3`；源码48项对当前文件及producer Git一致。实际producer匹配严格使用module/--output，不把consumer来源路径当producer存活。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.stage2_pilot10_sft_run --city porto --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3c_pilot10_full_native_encoding_seed42_attempt1 --task given_route --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3c_pilot10_given_route_corpus_seed42_attempt1 --mode preflight --verification /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3c_pilot10_given_route_corpus_terminal_seed42_attempt1.json --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3c_pilot10_given_route_sft_cpu_preflight_seed42_attempt1
```

预检两轮监督token24216004，context25936171/轮；sampler两轮完整51377行，不是实际1.7B训练。

### prefix80真实编码

ID `stage2_porto_e3c_pilot10_prefix80_encoding_seed42_attempt1`；status `running`；Git `a7edb3f69f7894e8e8239794510811efb4a18013`；started `2026-11-14T14:52:53.512641+00:00`；finished `尚未结束`；elapsed `未完成秒`。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3c_pilot10_prefix80_encoding_seed42_attempt1/run.json`；record SHA `d0ba55a2f7c53b2c965c9592c45c1c4cd3345425ed56f38c4b313f8f47bec814`（运行中记录是快照SHA）；receipt SHA `尚无`；源码34项对当前文件及producer Git一致。实际producer匹配严格使用module/--output，不把consumer来源路径当producer存活。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.stage2_pilot10_encode_run --city porto --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --view prefix80 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_porto_prefix80_full_matching_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3c_pilot10_prefix80_encoding_seed42_attempt1
```


Notion分页：18组+57运行=75唯一ID，has_more=false；46完成/5失败/1政策取消/5运行。新增两项实际运行卡，不新增组件卡。当前记录仅报告变更，没有源码修改、手动实验派发或新队列。
