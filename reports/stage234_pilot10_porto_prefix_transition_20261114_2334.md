## Porto 10% prefix与destination交接

<date start="2026-11-14" start-time="23:39" time-zone="Asia/Shanghai" /> 实查：Porto prefix80编码completed1664.139694秒、独立消费passed347.457458秒，均已真实退出并取得exit0 receipt。固定TRAIN51377/VAL2422中，TRAIN51070 matched+307 unmatched_disconnected、VAL2405 matched+17 unmatched_disconnected全部保留。前缀点1748456/80547，RQ tuples1066949/48455；28 JSONL分片及来源Git/SHA另实核。

destination语料于23:35:44+08 completed494.583847秒并真实退出；全53799行、54 parquet片及来源SHA通过。所有target为road+EOS两token，TRAIN/VAL prefix均值253.0541682075637/245.89099917423616，context max693/650，无截断。不是1.7B训练或目的地预测质量。

原CPU recovery attempt2已21launch/20成功receipt，自动23:36:18.945525+08启动destination任务独立终态：uv2065711/python2065714，父1578424/2065711，startticks1125926560/1125926562，实际ROOTcwd/--output/空CUDA、OMP/MKL/OPENBLAS1已核。当前running，尚无passed/receipt，不提前放行。tokenizer控制器6launch正常退出；四训练Cha90epoch2345updates、Chb73epoch1905、Poa91epoch2380、Pob73epoch1920，最新checkpoint SHA通过（仅SHA无tensorreload/resume）。CPU控制器仍活，downstream已失败退出1launch0receipt，14/70/89pin相同。

GPU0空闲但共享CPUslot由任务终态占用。已审阅独立诊断ID仍无history/output/launch，51pin与原stopSHA一致；未抢占、未启动、不恢复旧队列。原SFT工程失败根因仍未知，两轮SFT/VALraw/LLM/GPS质量均0、TEST封存。E5自己的10% SFT/VAL与兼容调度、其余阶段三四及实际token/compute公平和数值gate仍待推进。

| 方法组成 | Baseline/来源 | 本次具体方法 | 是否变化 |
|---|---|---|---|
| 1. 样本物理单元 | 同城固定seed42整trip10%人口 | Porto TRAIN51377/VAL2422 canonical ID，保持原TRAIN/VAL用户隔离；TEST封存 | 人口不变，失败不丢弃；只缩trip数，不额外缩原轨迹点数 |
| 2. 视图与覆盖 | own100epoch10%模型、旧独立prefix matching带SHA | 先选trip再取原点[0:floor(4N/5)]前缀，不强制保留原终点；开放尾块重新forward。destination先构造prefix prompt，再加载独立road标签 | prefix是任务定义视图；不使用未来GPS/端点坐标/全TRAIN class support修复 |
| 3. 输入与单位 | 原GPS及时间戳；冻结Porto MBR | FP32按lon[-8.69,-8.55]/lat[41.13,41.19] MBR归一化；encoder接GPS/有效长度/块ID；秒数用于support/duration | 不用全TRAIN拟合统计；父文件物理读取后按固定ID选择，不宣称只读10%磁盘字节 |
| 4. encoder/downsampling | 自己freshseed42训练100epoch/2600步的E3-c | 块内conv、当前及历史块causal attention；hidden64/ch_multi[1,2,2,4]，3次ceil/2，每级2resblocks、2头/2层attention，非空块masked pool；编码CPU1 FP32 batch1 | 架构不变；语料/独立终态不重新执行encoder |
| 5. token时间/空间支持 | 每非空road occurrence一个完整四级RQ tuple，空road显式empty | 原点0 incoming interval为0秒，后续点拥有前一采样区间；dur用expm1(linspace(0,log1p(3600),17))固定分箱；失败prefix保留显式状态 | 支持语义不变，开放尾块重新编码，不借助未来点 |
| 6. quantizer/codebook | RQ维度64、4级、base256整除[8,4,2,1] | 真实码本32/64/128/256，beta.25/decay.99；全冻结并恢复codebook_hit；统计用实际encoded tuple分母 | 不学习RQ，不把旧全量codes当10%模型产物 |
| 7. decoder与GPS | 来源模型decoder未调用 | 编码、消费、任务语料及任务终态均未执行decoder/GPS生成，也未执行1.7B权重forward/optimizer | GPS/端点评分不适用；没有oracle或LLM轨迹质量结果 |
| 8. 初始化/冻结模块 | 自己100epoch10%模型及passedCPU终态 | 模型eval全冻结；任务writer/终态使用原Qwen3-1.7B tokenizer，151669基础+11058新增=162727词表，原子邻接验证 | 无新模型初始化训练；未来SFT必须独立seed42，禁止工程权重warmstart |
| 9. reconstruction/VQ loss | 源模型训练诊断已记录 | 本次无重建/VQ loss，不更新参数 | 不适用；源TRAIN loss不当VAL质量 |
| 10. 新增loss与权重 | 原answer+EOS边界合同 | destination target为独立road token+EOS共2token；完整assistant prefix masked，无截断；本次不计算CE | 仅构建/核验监督目标，无新增loss或优化 |
| 11. 数据与超参数 | 同人口/同源码合同/seed42 | CPU1空CUDA，共享CPU槽；编码2048+尾共26/2片，任务1024+尾51/3片，尾177/374。TRAIN51070matched+307失败，VAL2405matched+17失败全部保留 | 无GPU训练；actual_budget_matched=false，同人口/epoch/cap不是token或compute公平证明 |
| 12. 评估对齐与指标 | 完整canonical人口及各自来源Git/SHA | prefix消费核53799 ID/原GPS指纹/route/点数/时间/块支持/失败/grammar/码本统计；任务终态从原Qwen tokenizer逐行重建prompt/answer/token/边界/ID/统计 | prefix终态passed；任务终态运行中未放行。非独立encoder/RQ/FMM数值重放；前99checkpoint仅SHA/metadata、CUDA RNG格式、旧nativecache历史未单独pin局限继承；无resume/正式结论 |

### prefix80真实编码

ID `stage2_porto_e3c_pilot10_prefix80_encoding_seed42_attempt1`；status `completed`；producer Git `a7edb3f69f7894e8e8239794510811efb4a18013`；started `2026-11-14T14:52:53.512641+00:00`；finished `2026-11-14T15:20:37.651829+00:00`；elapsed `1664.139693569392秒`。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3c_pilot10_prefix80_encoding_seed42_attempt1/run.json`；record SHA `239f8b972e8c832b8fea4fbd35929af91feaa472e41aae4cc9fe38bd31c5a7cb`（running仅快照SHA）；receipt SHA `423544ad864ee4e675dfb03922986c43e6374976b457b95fbcb34c662f2b2f99`。源码34项当前文件/producer Git一致；产物分片28项SHA另实核。完成项均有exit0且实际producer退出凭据；严格按module及--output识别producer，不将消费者来源引用当存活。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.stage2_pilot10_encode_run --city porto --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --view prefix80 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_porto_prefix80_full_matching_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3c_pilot10_prefix80_encoding_seed42_attempt1
```

### prefix80编码独立消费

ID `stage2_porto_e3c_pilot10_prefix80_encoding_terminal_seed42_attempt1`；status `passed`；producer Git `b6ade42f1e4e96e55ca344d417f421f218c7b236`；started `2026-11-14T15:21:02.423653+00:00`；finished `2026-11-14T15:26:49.878162+00:00`；elapsed `347.4574578013271秒`。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3c_pilot10_prefix80_encoding_terminal_seed42_attempt1.json`；record SHA `d2f8e29f01e33b097c6c7c9f866747497f92187ebbb838bc3aa169a23e07d36f`（running仅快照SHA）；receipt SHA `4f0d5a9f275c14d3bc1fd75f1c783e59b69c44c642dabe05365f68391d0d9d39`。源码35项当前文件/producer Git一致；产物分片0项SHA另实核。完成项均有exit0且实际producer退出凭据；严格按module及--output识别producer，不将消费者来源引用当存活。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.stage2_pilot10_encoded_source --city porto --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --view prefix80 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3c_pilot10_prefix80_encoding_seed42_attempt1 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_porto_prefix80_full_matching_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3c_pilot10_prefix80_encoding_terminal_seed42_attempt1.json
```

### destination任务语料

ID `stage2_porto_e3c_pilot10_destination_corpus_seed42_attempt1`；status `completed`；producer Git `b6ade42f1e4e96e55ca344d417f421f218c7b236`；started `2026-11-14T15:27:29.913450+00:00`；finished `2026-11-14T15:35:44.496795+00:00`；elapsed `494.58384745568037秒`。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3c_pilot10_destination_corpus_seed42_attempt1/run.json`；record SHA `59a79e8b2a7d3b985cff5093add6ce686430636817cd8f93fa5e0238de9bab55`（running仅快照SHA）；receipt SHA `9e4f949a598bf64f754692f0e58f2b0f097facfff412c1a89a24aabeffb9e2ba`。源码41项当前文件/producer Git一致；产物分片54项SHA另实核。完成项均有exit0且实际producer退出凭据；严格按module及--output识别producer，不将消费者来源引用当存活。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.stage2_pilot10_task_corpus --city porto --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3c_pilot10_prefix80_encoding_seed42_attempt1 --task destination --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_porto_prefix80_full_matching_seed42_attempt1 --labels /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_destination/stage2_porto_full_destination_labels_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3c_pilot10_destination_corpus_seed42_attempt1
```

### destination任务独立终态

ID `stage2_porto_e3c_pilot10_destination_corpus_terminal_seed42_attempt1`；status `running`；producer Git `b6ade42f1e4e96e55ca344d417f421f218c7b236`；started `2026-11-14T15:36:18.945525+00:00`；finished `尚未结束`；elapsed `未完成秒`。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3c_pilot10_destination_corpus_terminal_seed42_attempt1.json`；record SHA `e0b83df86f3c30798b4148a2b530a538bcf69f2c6fbf4be634835527c3997492`（running仅快照SHA）；receipt SHA `尚无`。源码43项当前文件/producer Git一致；产物分片0项SHA另实核。完成项均有exit0且实际producer退出凭据；严格按module及--output识别producer，不将消费者来源引用当存活。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_task_corpus --city porto --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3c_pilot10_prefix80_encoding_seed42_attempt1 --task destination --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3c_pilot10_destination_corpus_seed42_attempt1 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_porto_prefix80_full_matching_seed42_attempt1 --labels /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_destination/stage2_porto_full_destination_labels_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3c_pilot10_destination_corpus_terminal_seed42_attempt1.json
```

真实uv2065711/python2065714、ROOTcwd/实际--output及环境已核验；尚无终态成功结论。


Notion分页：18组+60运行=78唯一ID，has_more=false；49完成/5失败/1政策取消/5运行。新增三项实际运行卡，没有组件卡。当前仅报告变更，无源码修改、手动实验派发或新队列。
