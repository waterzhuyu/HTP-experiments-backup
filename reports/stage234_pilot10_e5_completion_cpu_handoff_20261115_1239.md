## 2026-11-15 12:39+08 追加真实交接（覆盖上段实时状态）

E5现7/8训练均已100epoch/2600updates并真实退出/机械exit0：两城road_only、两城gap0、两城gap15、Porto gap30。仅Chengdu gap30在此快照仍98epoch/2548updates，GPU6预留，其余7卡空闲。每epoch完整10% TRAIN、全部原点、freshseed42，30源码current+producerGit及100条epoch/最终模型/epoch100 SHA通过；TRAIN loss仅诊断，无质量结论。

Ch road_only native编码已完成并退出，TRAIN51653/VAL2605全encoded，原点2971708/148462、RQtuples1030270/51674，28分片26/2、尾453/557 SHA另实核，45源码一致。CPU88自动3launch/2成功receipt，现为全54258条编码独立消费，真实uv2774697/python2774700/ROOTcwd/argv/父/startticks核验，46源码一致；尚无passed/完成receipt。模型CPU终态226.9279秒passed不变。full_native仍为10%视图。

<mention url="https://app.notion.com/p/419c24a261be81b49440c6da61180fb1?pvs=204">Ch road_only native独立消费</mention>。

共享CPU槽仍由CPU88工序占有；activation已审阅登记但未执行、55pins/reviewSHA及空history通过，不抢CPU交接；gap60仍未登记未派发。原失败SFTqueue退出1/0不恢复、已完成诊断/分析不重跑；rootcause/release/SFT=false，TEST封存，无完整两轮SFT/VALraw/LLM/GPS质量。

## 2026-11-15 12:24+08 E5训练完成与CPU88真实交接

5项自己的10%模型已100epoch/2600updates并真实退出/机械exit0：两城road_only、两城rule_gap0s、Porto rule_gap15s。每epoch同城固定TRAIN51653/51377全部trip，原点保留，freshseed42独立初始化；30源码current+producerGit、100条epoch完整人口、最终模型及epoch100 checkpoint SHA逐项核验。TRAIN loss仅训练诊断，不是VAL/LLM/GPS质量或阶段二赢家。

Chengdu road_only自己的CPU模型终态已passed226.927907679秒并真实退出；34完整源码与272来源SHA实核，100checkpoint SHA/metadata/coverage、615FP32参数、613AdamW槽2无槽及LR通过，final=epoch100。前99checkpoint仅SHA/metadata，CUDA RNG仅字节格式，无resume。E5训练开始时native-cache已pin。

CPU88自动接管Chengdu road_only full_native编码，worker11:59:36+08开始，uv2741885/python2741888真实ROOTcwd/argv/父/startticks已核。只固定TRAIN51653/VAL2605、全部原点，CPU1 FP32batch1，2048+尾453/557；45源码一致。full_native仅视图名，尚无完成receipt/独立消费，不提前当编码完成。CPU88现2launch/1receipt，继续拥有全部88工序；其他模型等待现有队列接管，禁止人工重复。

12:24:44+08来源/proc/nvidia快照：其余Ch gap15 96epoch2500updates、Ch gap30 92/2400、Po gap30 95/2475继续运行；GPU0/1/2/3/5空闲，4/6/7预留。共享CPU槽由编码持有；已登记activation诊断仍未执行，同ID无history/output，reviewSHA c917a40d190021211842743a051c751931b41a36ff2b88d0eabe016be431e9a7与55pins不变。不能争抢CPU88交接或忙槽启动。gap60未登记/派发。

六E3与CPU66已完成退出；原SFT失败queue退出1launch0receipt不恢复，已完成诊断/microtrace/CPU审计/保存边界分析不重跑。原rootcause/release/SFT=false；仍无完整两轮SFT、VAL raw、LLM/GPS质量，TEST封存。继续E5两轮释放协议/自身SFT CPU终态/VAL及阶段三四7任务、1:1/2:1/1:2同总步数、实际tokencompute公平/科学选择。

<mention url="https://app.notion.com/p/419c24a261be8142b33ac31b4628d6f7?pvs=204">Ch road_only模型CPU终态</mention>；<mention url="https://app.notion.com/p/419c24a261be81458c40f3d63bb26543?pvs=204">Ch road_only native编码</mention>。

|项目|训练来源与本次CPU工序的具体实现/差异|
|---|---|
|1 样本单位/划分|固定seed42整trip 10%，Ch TRAIN51653/VAL2605，Po51377/2422；先选trip再构造视图，保留TRAIN/VAL用户隔离，全部原GPS点；TEST封存。|
|2 视图与对齐|本次road_only native按原时间/点序和独立旧matching SHA逐road occurrence；不重采样。后续prefix需另工序按[0:floor(4N/5)]重编码开放尾块。|
|3 特征/单位|encoder MBR归一化lonlat与length；selectedTRAIN拟合归一化。dxy只decoder训练目标；速度m/s仅规则切分边界。current nativecache manifest/数组已在E5训练起点pin。|
|4 编码器|探索固定E3-c，原3层stride2块内encoder与块间因果attention；不是阶段二胜出架构。CPU编码用自己的100epoch模型，FP32、batch1、eval冻结。|
|5 token支持|road_only每非空road occurrence一个64维RQ tuple；空road保留。规则切分会同时改变attention/latent归属/decoder展开/RQ分母与容量micro划分。|
|6 量化器|原4级RQ，词表32/64/128/256、dim64；编码eval不更新码本。原beta .25/decay .99；不是旧全量codes复用。|
|7 decoder/GPS语义|训练按真实块点数展开，目标全trip percent增量+dxy，不在块边界重置。终态只验证最终模型状态，编码不调用decoder、不重建/生成GPS。|
|8 初始化/冻结|训练各自freshseed42原构造器，无E3/full/其他布局权重warmstart；原Node2Vec road embedding freeze=False可训练。终态加载自己的最终权重；编码全部冻结。|
|9 损失/权重|原训练每实际rank按微批点数Pm/Pr加权percent+dxy重构、块数Bm/Br加权RQ，再除实际rank数K；没有新增损失。CPU终态与编码不优化、无loss实验指标。|
|10 同时变化/对照|road_only对既定gap规则；gap0/15/30/60是切分接受的最短elapsed秒，不是固定时间窗口。incoming Haversine R6371008.8m、正dt，zero-dt未知；第3点起停车<=.5状态改变或abs速度跳变>=3，闭块>=2点且elapsed>=gap才在i前切，road变化强制，短尾空块保留。|
|11 超参数/运行|源训练100epoch/2600updates，FP32参数/BF16autocast、512×4有效2048、micro≤64+容量约束、尾批保留；AdamW1e-4/wd.01/β.9,.999/eps1e-8、cos100/warm10/init1e-6/min1e-5、无clip/earlystop。CPU工序1线程/空CUDA/sharedCPUslot，uv冻结环境。|
|12 评价/门槛/局限|终态100checkpoint SHA/metadata/coverage、final=epoch100、615FP32参数、613AdamW槽+2无槽/LR/RNG格式；前99不tensor重放，CUDA RNG仅格式，不是resume。native编码2048分片+尾453/557，失败全留；后续独立消费需全canonical ID/原GPS指纹/route/support/time/grammar/SHA通过，不独立重跑encoder/RQ/FMM。TRAIN loss、工程核验、oracle和LLM/GPS质量分开；无科学结论/actual tokencompute公平/SFT释放。|

## stage3_chengdu_e5_road_only_pilot10_tokenizer_seed42_attempt1

Git c08de90ae4ef631d199e080f022a1a57633ea5f4；finished UTC 2026-11-15T03:55:06.000207+00:00；elapsed 16503.631472291425秒；GPUh 4.542685290739561。每epoch 51653，100epoch/2600updates。末TRAIN {"epoch": 100, "optimizer_steps": 2600, "epoch_seconds": 162.30283029563725, "lr": 1.002220478354208e-05, "exact_unique_trips": 51653, "microbatches": 908, "loss": 1.3809516962187796, "recon_loss": 1.3610360179761973, "quant_loss": 0.019915672048285392}。

runSHA 7fdaa49c39fae246f6fc11dee4e89bb2bf4aae5f6f6796f763e7a221a9c12496；modelSHA c9f6a97b40464fd7767f70ce2045ab8204f1604529c602e0c5da10f295d4b0a9；epoch100 training.pt SHA b7158c4f6577859733673a0b03d2d0b08538c8ba808cc90aaa8e0f0de52e7fe9；exit0SHA c94b8550405256c871ccd4913d4cd72da35f8b6b6361ee236b02f6093305c781。

```sh
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_training --city chengdu --layout road_only --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --cost-run /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_chengdu_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_pilot10_train_cost_terminal_seed42_attempt1 --gpu 0 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage3_chengdu_e5_road_only_pilot10_tokenizer_seed42_attempt1
```

## stage3_porto_e5_road_only_pilot10_tokenizer_seed42_attempt1

Git c08de90ae4ef631d199e080f022a1a57633ea5f4；finished UTC 2026-11-15T04:07:45.459570+00:00；elapsed 17033.724964380264秒；GPUh 4.6957586944869。每epoch 51377，100epoch/2600updates。末TRAIN {"epoch": 100, "optimizer_steps": 2600, "epoch_seconds": 168.3606696166098, "lr": 1.002220478354208e-05, "exact_unique_trips": 51377, "microbatches": 901, "loss": 1.1642875355901197, "recon_loss": 1.1119850674415146, "quant_loss": 0.05230246939233367}。

runSHA 3cf278ab24969550d813b08d2e95844dc73eed3ef997b1e8ac5f61f8e86a8fcc；modelSHA f3140a578b21dca3b11ecfbd4870d277971e469693ad100d585c218d64db91b6；epoch100 training.pt SHA f031aeb1b3c0576a0ef0f5963f6460195540811e9793b03564ea7b274211cb5f；exit0SHA 80d688dcbb2b2d9f471b46d7175b1eff5fa12f78c8781afbd1cf25ebc7362dfa。

```sh
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_training --city porto --layout road_only --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --cost-run /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_porto_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_porto_e5_pilot10_train_cost_terminal_seed42_attempt1 --gpu 1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage3_porto_e5_road_only_pilot10_tokenizer_seed42_attempt1
```

## stage3_chengdu_e5_rule_gap0s_pilot10_tokenizer_seed42_attempt1

Git 57ca4691c86a658f175575b189e056c65c2c8ed3；finished UTC 2026-11-15T04:21:30.397585+00:00；elapsed 17119.613731063902秒；GPUh 4.708727626313662。每epoch 51653，100epoch/2600updates。末TRAIN {"epoch": 100, "optimizer_steps": 2600, "epoch_seconds": 165.36300027929246, "lr": 1.002220478354208e-05, "exact_unique_trips": 51653, "microbatches": 907, "loss": 1.4604960263308244, "recon_loss": 1.4507209045048481, "quant_loss": 0.009775124095624142}。

runSHA 3f81aa2fd7a6e5d92a419d65bc492771557175acd90a0133c988e907a12c0984；modelSHA 2554b201209f0ba124b5e8ed5599c87fee3db879cdcea0351b451f74c9d59a82；epoch100 training.pt SHA 73d33660fedfa7e3e6e0837dddbffeecf1bf9cf8f6a7ddd66f2396040e626623；exit0SHA 3707db1e24494556ae98894f82226c9296269285df6300cc9cc694e7798ac0e0。

```sh
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_training --city chengdu --layout rule_gap0s --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --cost-run /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_chengdu_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_pilot10_train_cost_terminal_seed42_attempt1 --gpu 2 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage3_chengdu_e5_rule_gap0s_pilot10_tokenizer_seed42_attempt1
```

## stage3_porto_e5_rule_gap0s_pilot10_tokenizer_seed42_attempt1

Git 57ca4691c86a658f175575b189e056c65c2c8ed3；finished UTC 2026-11-15T04:06:42.179813+00:00；elapsed 16043.827593624592秒；GPUh 4.41681731980087。每epoch 51377，100epoch/2600updates。末TRAIN {"epoch": 100, "optimizer_steps": 2600, "epoch_seconds": 161.54440603218973, "lr": 1.002220478354208e-05, "exact_unique_trips": 51377, "microbatches": 845, "loss": 1.2630574274315642, "recon_loss": 1.182391932401878, "quant_loss": 0.08066549178703546}。

runSHA 885ea1197bd8ebb4c44c675246ca9a9c6f63bdc5cbf343964ff750d2211e4548；modelSHA fee176d53bfef06696076af363e2890fdb2439927d03570fdb9bb0ccfdc37897；epoch100 training.pt SHA 2435505392fd9c464187fd9847b1e545096ccf06fb673ffe7c4abb506b38b5a5；exit0SHA bf8b26b0b038fe54fdc5e86a67f76f49899382f05d36e8c78795d36ae74c20fc。

```sh
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_training --city porto --layout rule_gap0s --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --cost-run /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_porto_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_porto_e5_pilot10_train_cost_terminal_seed42_attempt1 --gpu 3 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage3_porto_e5_rule_gap0s_pilot10_tokenizer_seed42_attempt1
```

## stage3_chengdu_e5_rule_gap15s_pilot10_tokenizer_seed42_attempt1

Git 883b8c0aeff5e1bb2e7f3f1a67745f34ba67a3e7；finished UTC 2026-11-15T04:35:19.599523+00:00；elapsed 17223.30150383152秒；GPUh 4.736672660752406。每epoch 51653，100epoch/2600updates。末TRAIN {"epoch": 100, "optimizer_steps": 2600, "epoch_seconds": 174.63777382485569, "lr": 1.002220478354208e-05, "exact_unique_trips": 51653, "microbatches": 907, "loss": 1.4597201548704806, "recon_loss": 1.4499808398642704, "quant_loss": 0.009739316305838656}。

runSHA 2adc7a098cd93a0f9b97990c95e5da01b9c3206017ffb1613ff142e8638af9b0；modelSHA 502d0d8306f9f932c77c10308b75eafb70126f51899535743500536dd4befe7c；epoch100 training.pt SHA b4134d7f552b41b46b02a0bcdab2082f1f07c5ab8337f4d378916fe5c33817df；exit0SHA b940fad4b58a8667af275e8eba3227f1ee4d51f81c982347d03a186ac9cbfd7e。

```sh
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_training --city chengdu --layout rule_gap15s --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --cost-run /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_chengdu_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_pilot10_train_cost_terminal_seed42_attempt1 --gpu 4 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage3_chengdu_e5_rule_gap15s_pilot10_tokenizer_seed42_attempt1
```

## stage3_porto_e5_rule_gap15s_pilot10_tokenizer_seed42_attempt1

Git 883b8c0aeff5e1bb2e7f3f1a67745f34ba67a3e7；finished UTC 2026-11-15T04:14:45.791329+00:00；elapsed 15749.086865279824秒；GPUh 4.333475761096407。每epoch 51377，100epoch/2600updates。末TRAIN {"epoch": 100, "optimizer_steps": 2600, "epoch_seconds": 157.91009574569762, "lr": 1.002220478354208e-05, "exact_unique_trips": 51377, "microbatches": 845, "loss": 1.2630574274315642, "recon_loss": 1.182391932401878, "quant_loss": 0.08066549178703546}。

runSHA 31b720c26f9c94da1d8a88c67fedf8dae4fa9fa4248478000f47674a74a24b1b；modelSHA fee176d53bfef06696076af363e2890fdb2439927d03570fdb9bb0ccfdc37897；epoch100 training.pt SHA 846a143f537e56addb28ec1767794e8fbdeae5713c8965e238ffd4e2c75227f9；exit0SHA 38dc8ab0d006a59e9b1f48c90556e784c0ee768cbbe22da15be80d6a41d829e1。

```sh
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_training --city porto --layout rule_gap15s --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --cost-run /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_porto_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_porto_e5_pilot10_train_cost_terminal_seed42_attempt1 --gpu 5 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage3_porto_e5_rule_gap15s_pilot10_tokenizer_seed42_attempt1
```

## stage3_porto_e5_rule_gap30s_pilot10_tokenizer_seed42_attempt1

Git a87885317e44375e80fd3175cfd020cc1300a7fe；finished UTC 2026-11-15T04:36:35.699458+00:00；elapsed 16136.93178586103秒；GPUh 4.442346839521391。每epoch 51377，100epoch/2600updates。末TRAIN {"epoch": 100, "optimizer_steps": 2600, "epoch_seconds": 153.7176526337862, "lr": 1.002220478354208e-05, "exact_unique_trips": 51377, "microbatches": 845, "loss": 1.2630574274315642, "recon_loss": 1.182391932401878, "quant_loss": 0.08066549178703546}。

runSHA c5d4d808c40c3b60c496dcb09d55867c0e6f6ba8b2ed18bb1dab7a88c0ba6f63；modelSHA fee176d53bfef06696076af363e2890fdb2439927d03570fdb9bb0ccfdc37897；epoch100 training.pt SHA 3df75919b67d3667cc1e5d3a01077b455ccfdc319d9d0202181ef644bd1037c6；exit0SHA d11dddcd5f49bcd405a36088483bed6986210c3c52fb96f2914c6f8cff8d874d。

```sh
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_training --city porto --layout rule_gap30s --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --cost-run /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_porto_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_porto_e5_pilot10_train_cost_terminal_seed42_attempt1 --gpu 7 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage3_porto_e5_rule_gap30s_pilot10_tokenizer_seed42_attempt1
```

Chengdu E5 road_only｜10% 模型CPU终态 seed42 attempt1

命令：CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.verify_stage3_e5_pilot10_tokenizer --city chengdu --layout road_only --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage3_chengdu_e5_road_only_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --cost-run /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_chengdu_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_pilot10_train_cost_terminal_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_road_only_pilot10_tokenizer_terminal_seed42_attempt1

Notion https://app.notion.com/p/419c24a261be8142b33ac31b4628d6f7?pvs=204

Chengdu E5 road_only｜10% native编码 seed42 attempt1

命令：CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_encode_run --city chengdu --layout road_only --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage3_chengdu_e5_road_only_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --cost-run /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_chengdu_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_pilot10_train_cost_terminal_seed42_attempt1 --model-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_road_only_pilot10_tokenizer_terminal_seed42_attempt1 --view full_native --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5_encoded/stage3_chengdu_e5_road_only_pilot10_full_native_encoding_seed42_attempt1

Notion https://app.notion.com/p/419c24a261be81458c40f3d63bb26543?pvs=204

Chengdu E5 road_only｜10% native编码独立消费 seed42 attempt1

命令：CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_encoded_source --city chengdu --layout road_only --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage3_chengdu_e5_road_only_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --cost-run /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_chengdu_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_pilot10_train_cost_terminal_seed42_attempt1 --model-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_road_only_pilot10_tokenizer_terminal_seed42_attempt1 --view full_native --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5_encoded/stage3_chengdu_e5_road_only_pilot10_full_native_encoding_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_road_only_pilot10_full_native_encoding_terminal_seed42_attempt1

Notion https://app.notion.com/p/419c24a261be81b49440c6da61180fb1?pvs=204


全部源清单/命令/机械launch/exit/receipt/真实proc证据见同名JSON；本次无代码改动、无人工实验派发/重试，未运行重复测试或生产数值审计。
