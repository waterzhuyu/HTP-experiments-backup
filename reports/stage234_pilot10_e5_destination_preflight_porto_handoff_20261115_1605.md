# E5 pilot10 destination CPU preflight completion / Porto model terminal: 2026-11-15 16:04+08

2026-11-15 16:01+08实核：Chengdu E5 road_only pilot10 destination任务独立终态于15:55:26.435939+08 passed并真实退出，1006.8358029425144秒，Git cf6623cc5e43cecd6c131087728aba9a158af7a1；57完整源码current+producerGit一致。全部TRAIN51653/VAL2605共54258行原Qwen prompt/answer/text/token/ID/边界/长度/统计重建通过，TRAIN42失败prefix保留。runSHA 0ed5caf24d2410a258a354e34f461261abbbe72d9bb61ba4057274138b504917；exit0receiptSHA e9112a016b670eb17d09bf9bc33f03654775d87b23caf97b1292c369e79aa3dc。非encoder/RQ/FMM数值重放或LLM/GPS质量。

自己的destination SFT CPU预检于16:03:32.742503+08 completed并真实退出，477.56473950855434秒，Git2cd86263715f7c4025ed1c3f5c9f162782d538b5；63完整源码current+producerGit一致。102个reader分片边界，两轮各51653 canonical ID完整排列、每轮808组尾5；监督103306/轮、206612两轮，未padding context10143644/轮。1616更新只是未来预算，最长context64/target64仅选择，无1.7B权重forward/optimizer、actual_budget_matched=false。runSHA e79794fe211c2ad738c43d3760b2b46d797e2947fbde51b93d8d05bdaaaa5670，exit0receiptSHA80f8ea95b6d264a461cbc1681ad8acfd8790ae0b85925fad2b1748fa097ddbf2。

恢复CPU88 attempt2现9新launch/8新receipt+3已有接纳，76ID尚未派发；Ch road_only全部11 CPU工序已完成（旧native消费通过独立adoption，原receipt不补造）。队列自动16:03:46.653276+08启动stage3_porto_e5_road_only_pilot10_tokenizer_terminal_seed42_attempt1，Git2cd86263715f7c4025ed1c3f5c9f162782d538b5。16:04:11 snapshot真实uv2963120/python2963124、父2853959/2963120、startticks1131851319/1131851321、ROOTcwd/完整--output/空CUDA/线程1；34完整源码current+producerGit一致。检查自己的100epoch2600updates、每epoch51377完整TRAIN/1288862RQ支持、100checkpoint SHA/metadata/final=epoch100及真实CPU FP32原架构/optimizer槽/LR/RNG结构；记录时running，无passed/receipt，不提前编码。前99checkpoint只SHA/metadata，CUDA RNG只格式，非resume/质量。

旧attempt1仍stopped3/2、第三旧receipt缺失，adoptionSHA3921ebbdfeac98d28c38149d4f1b6128f475b1b3f1df44b5d11fe4135596933a、23冻结机械SHA/316来源并集不变；原14/70/89/94、八训练各30与新96pins未改。8GPU均1MiB0%，sharedCPUslot由模型终态持有。activation已登记未执行，不与当前或ready CPU88争抢；gap60未登记。六E3/CPU66/八E5训练均完成退出，原SFTdownstream失败退出1/0不恢复，rootcause/release/SFT=false，TEST封存，无完整两轮SFT/VALraw/LLM/GPS质量。

| 项 | 可复现定义与与既有流程关系 |
|---|---|
| 1 样本与隔离 | 冻结 TRAIN/VAL 内 seed42 抽 floor(N/10) 整 trip，Chengdu 51653/2605，Porto 51377/2422；全方法共享同城 canonical ID。只减少 trip 数，保留原点和失败；TEST 封存。预检只索引 TRAIN，VAL 仅来源/终态认证。 |
| 2 视图与对齐 | given_route 消费 own full_native；destination 消费同 trip 原点 [0:floor(4N/5)] prefix80。先抽 trip 后构建视图，前缀开放尾块由已有 E5 编码重算；本入口不重新构造或编码视图。 |
| 3 特征单位与切分 | 原 E5 encoder 输入 MBR 归一化 lon/lat 和长度；速度仅用于规则边界，dxy 仅 decoder 目标。road_only 或 gap0/15/30/60：incoming Haversine R6371008.8m、真实正 dt 秒，dt0 未知；每 road occurrence 从第三点起，两相邻已知 incoming 速度的停车状态 <=0.5m/s 改变或 abs 跳变 >=3m/s 触发 i 前候选；闭块>=2点且 t_i-t_start>=gap 接受，start=i，抑制不回填；road变化强制切、空块短尾保留。gap非重采样窗口。 |
| 4 Encoder/支持 | 各布局自己的原 E3-c 架构，只是探索固定架构，不是阶段二赢家。每非空规则块一64维 latent；布局同时影响 attention/latent 归属、decoder展开、RQ分母与容量micro划分。fixed8仅成本诊断，不接受为本入口布局。 |
| 5 Quantizer | 原4级 RQ 32/64/128/256码本、dim64，自己的100epoch10%训练模型；不复用其他布局/E3/full权重。预检的已有来源认证会CPU加载own RQ，非LLM forward或新RQ训练。 |
| 6 Decoder/GPS | 原 dxy 目标与选中TRAIN归一化；本组件不执行GPS解码/参考修复/评价，后续仍须独立own来源适配。 |
| 7 文本与监督 | given_route只消费公开route desc与own E5答案；destination先prefix prompt后独立road标签，失败prefix保留，目标road+EOS两token。已passed任务终态逐行重建原Qwen tokenizer的text/token/边界/ID/长度/统计；非RQ/FMM数值重放。Reader完整prompt屏蔽为-100，answer+EOS监督，无截断。 |
| 8 初始化/冻结 | 本预检不构建Qwen1.7B权重、不初始化LoRA/新增token、不更新参数。未来计划固定本地Qwen3-1.7B BF16 base冻结、FP32 LoRA/新增token可训练、seed42独立初始化，不能继承工程权重；E5生产两轮释放入口仍待适配。原RQ训练Node2Vec road embedding freeze=False可训练，预检不改变它。 |
| 9 损失 | 本入口不计算loss。记录原共享未来SFT协议：一个完整update的answer+EOS总CE / 实际监督token数；不新增loss或配权。CPU预检只计算每轮与两轮监督token账目、未padding context账目。 |
| 10 顺序与超参 | canonical ID后每轮seed42+epoch完整排列，计划TRAIN两轮、micro2/有效64，保留尾批；Ch每轮808组尾5、Po803组尾49，1616/1606仅未来更新预算。共享未来配置AdamW lr5e-4/wd1e-4/betas.9,.999/eps1e-8/clip1/5%warmup线性调度，LoRA r16 alpha32 dropout.05 q/k/v/o/gate/up/down，nonreentrant checkpoint，新增embedding mean resize；无实际optimizer。 |
| 11 来源与预检 | 显式city/layout/task/population/cost+cost终态/own100epoch RQ+CPU终态/编码+编码终态/任务+任务终态；拒绝live producer、错来源、旧full及current/producerGit SHA差异。canonical Arrow索引校验全TRAIN ID/长度；读取各物理分片两侧+首尾并collate；重放两轮索引排列与尾批；最长context64和最长target64仅选择/记hash，不执行工程更新。given_route逐ID比对own已认证10%成本NPZ的同布局目标长度；destination只验证2token，不用生成成本替代。 |
| 12 评价、公平与准入 | 输出只是工程预检证据，非oracle/LLM输出/VAL质量。target语法长度相等不含prompt/padding/真实运行计算，不是actual-token/compute公平；同epoch/step也非公平预算。actual_budget_matched/stage2_winner_verified/formal_hypothesis_result均false。原SFT replay失配未定位根因，不放宽原阈值或恢复旧queue。 |

| 项 | 精确方法与限制 |
|---|---|
| 1 样本 | Porto固定seed42整trip10% TRAIN51377/VAL2422，训练只51377完整原trip、2211241点；TEST封存。 |
| 2 视图对齐 | own road_only native全点训练；完整canonical人口/100轮每轮覆盖核验，非新采样视图。 |
| 3 输入单位 | encoder MBR归一化lonlat/length，selectedTRAIN归一化；dxy仅decoder目标；road_only无速度切分。 |
| 4 Encoder支持 | 原E3-c探索架构、三次stride2与road块attention，每非空road occurrence一64维tuple；非阶段二赢家。 |
| 5 量化 | 4级RQ32/64/128/256，dim64；每epoch1288862支持分母，own100epoch10%权重。 |
| 6 Decoder/GPS | 原dxy重构/自己的selectedTRAIN归一化；本终态只固定CPU重载检查，不生成/评价GPS。 |
| 7 初始化/冻结 | 训练freshseed42独立原构造器，原Node2Vec road embedding freeze=False可训练，无E3/full/其他布局warmstart；终态CPU FP32加载，无训练更新。 |
| 8 损失 | 原pointmean重建+blockmeanRQ各权重1、logical rank分母；本终态不重新训练或计算质量loss。 |
| 9 训练协议 | 原100epoch2600updates，FP32参数/BF16autocast，logical512×4有效2048、micro<=64/尾批；AdamW1e-4 wd.01 β.9/.999 eps1e-8，cos100/warm10初始1e-6/min1e-5，无clip/earlystop。 |
| 10 终态执行 | CPU1/空CUDA/sharedCPUslot，检查100checkpoint SHA/metadata/coverage、final model=epoch100、真实FP32原架构/optimizer参数槽/LR/RNG结构；无optimizer update。 |
| 11 来源 | 显式city/layout/own模型/manifest/own已完成10%cost与passed成本终态；34完整源码current+producerGit及训练nativecache起点/数组SHA、实际producer退出/exit0。原8模型已完成，不重跑。 |
| 12 评价限制 | 前99checkpoint只SHA/metadata、CUDA RNG只byte结构，非训练数值重放/GPU恢复/resume。不是LLM/VAL/GPS质量；同epochs/steps非实际tokencompute公平。只有passed+exit0+实际退出与同源receipt后队列才编码。 |


```sh
uv run --frozen python -m htp_reproduction.verify_stage3_e5_pilot10_tokenizer --city porto --layout road_only --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage3_porto_e5_road_only_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --cost-run /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_porto_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_porto_e5_pilot10_train_cost_terminal_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_porto_e5_road_only_pilot10_tokenizer_terminal_seed42_attempt1
```
