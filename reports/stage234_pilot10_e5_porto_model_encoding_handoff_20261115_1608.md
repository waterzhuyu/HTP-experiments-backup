# E5 pilot10 Porto model terminal completion / native encoding: 2026-11-15 16:07+08

2026-11-15 16:07+08实核：Porto E5 road_only pilot10模型CPU终态于16:06:48 passed并真实退出，181.5561839863658秒，Git 2cd86263715f7c4025ed1c3f5c9f162782d538b5。34完整源码current+producerGit一致，worker认证268来源文件；100epoch/2600updates、每epoch51377完整TRAIN和1288862 RQ支持、100checkpoint SHA/metadata、final=epoch100，615 FP32参数/613 AdamW槽/2无槽、2600step与100epoch LR通过。runSHA 45a49a01ee53bf2e6911b1c95a237ea60748b39c0bb5b4e733587c37c520a0e2；exit0receiptSHA b539777fc50bd119e8a5f3258c8caac22437501bca7c692b79d57a763dd7b2ec。前99checkpoint仅SHA/metadata、CUDA RNG仅格式，非数值训练重放或resume；E5训练起点nativecache有pin，不补证旧E3历史。

CPU88 recovery attempt2自动16:07:22.578965+08启动 stage3_porto_e5_road_only_pilot10_full_native_encoding_seed42_attempt1，Git 933f65e1903a7d5d8b87124f90d5523acbdce667。16:07:28完整snapshot核验真实uv2967616/python2967619、父2853959/2967616、startticks1131872897/1131872899、ROOTcwd/完整--output/空CUDA/线程1，45完整源码current+producerGit相等。仅固定TRAIN51377/VAL2422，自己的100epoch10%road_only模型+passedCPU终态，CPU1 FP32 batch1重新全原点encoder/RQ forward，2048分片+尾177/374，失败保留；full_native仅视图名。仍running，无completed/独立消费/receipt，不提前放行。

恢复队列10新launch/9新receipt+3已有接纳，75ID尚未派发。Chengdu road_only的11个CPU工序全完成；旧attempt1仍stopped3/2且第三旧receipt缺失，独立adoptionSHA3921ebbdfeac98d28c38149d4f1b6128f475b1b3f1df44b5d11fe4135596933a及23冻结机械SHA/316来源并集不变。原14/70/89/94、八训练各30与新96pin未改；8GPU均1MiB0%、compute-process空，CPUslot由编码持有。activation已登记未执行，不与当前或ready CPU88争抢；gap60未登记。六E3/CPU66及八E5训练全完成退出，原SFTdownstream失败退出1/0不恢复，rootcause/release/SFT=false，TEST封存，无完整两轮SFT/VALraw/LLM/GPS质量。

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


| 项目 | 具体方法与相对前驱变化 |
| --- | --- |
| 1 样本单位/分割 | Porto同城固定10%整trip，seed42从冻结TRAIN/VAL内部各floor(N/10)，51377/2422；用户隔离、TEST封存，保留原点。 |
| 2 视图/对齐 | 先选canonical trip再native全点；按原ID/物理行/时间/匹配road occurrence对齐。full_native不是全量，2048+尾177/374。 |
| 3 输入特征/单位 | encoder使用选中TRAIN统计的MBR归一化lonlat及length；真实GPS时间/秒和原坐标保留，dxy仅训练decoder目标，编码不以速度作encoder输入。 |
| 4 Encoder/downsampling | 自己100epoch的E5 road_only原E3-c探索架构，原三层stride2 encoder和road block attention；不是阶段二已选赢家。 |
| 5 Token支持 | 每非空road occurrence一个64维tuple；road_only不作speed-gap切分，空块/短尾/失败分母保留。 |
| 6 Quantizer | 4层RQ码本32/64/128/256、dim64，真实FP32 forward，目标codes由本模型产生，不复用旧full/E3 token数组。 |
| 7 Decoder/GPS语义 | 本工序输出codes/route/support/time元数据，不执行LLM生成或decoder恢复GPS；逆GPS/质量评价不适用。 |
| 8 初始化/冻结 | 来源训练freshseed42独立初始化、无旧RQ warmstart，Node2Vec road embedding在训练freeze=False；当前编码加载自己的passed模型，全参数eval冻结，码本不更新。 |
| 9 Loss | 编码无loss/optimizer。来源训练pointmean重建+blockmeanRQ各权重1及原logical-rank分母；没有新增目标。 |
| 10 超参/执行 | CPU1、空CUDA、FP32、batch1、canonical TRAIN/VAL、2048片+尾；来源100epoch2600steps/有效2048/micro≤64/FP32参数BF16训练。共享CPUslot与exclusive output，无retry/resume。 |
| 11 来源/评价 | own10%模型/CPU终态、manifest、cost+原输入重放终态、nativecache/独立matching SHA及45完整current+producerGit闭包；completed后须自己的全人口独立消费，不能用running片数冒充通过。 |
| 12 同时变化/局限 | 本次只从已passed模型认证切换到真实编码，无新训练变量；源码/数据认证非独立RQ/FMM数值重放。CPU/gpu预算不可据同epoch或cap认定公平；actual_budget_matched/quality/formal/release皆false。 |

```sh
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_encode_run --city porto --layout road_only --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage3_porto_e5_road_only_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --cost-run /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_porto_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_porto_e5_pilot10_train_cost_terminal_seed42_attempt1 --model-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_porto_e5_road_only_pilot10_tokenizer_terminal_seed42_attempt1 --view full_native --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5_encoded/stage3_porto_e5_road_only_pilot10_full_native_encoding_seed42_attempt1
```
