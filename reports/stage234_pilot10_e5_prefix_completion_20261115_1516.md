# E5 pilot10 prefix encoding / independent consumption: 2026-11-15 15:16+08

2026-11-15 15:16+08实核：Chengdu E5 road_only pilot10 prefix80编码于15:12:59 completed并真实退出，1902.7362615689635秒，Git 00886d79d1674c502e319a64058d615d101cf89f；45完整源码current+producerGit一致。固定TRAIN51653/VAL2605，TRAIN51611 matched+42 unmatched_disconnected、VAL2605 matched全部保留；prefix原点2356595/117750，RQ tuples863176/43206。28 JSONL分片26/2、尾453/557 SHA另实核；runSHA 61ab5d9a834a0137b2982b1f157bbffba00108e68300e163b95a7ad5b9603772，exit0receiptSHA 9f21e780d37b322a88883270a42eea5439ee28e5cbaae45ae44be58c437c6a27。

CPU88 recovery attempt2自动15:13:32.545262+08启动 stage3_chengdu_e5_road_only_pilot10_prefix80_encoding_terminal_seed42_attempt1，Git ab4bc09b02bdcf2dcc15965c207c78793cc2efda，uv2914565/python2914568、父2853959/2914565、startticks1131549891/1131549894，ROOTcwd/完整--output/空CUDA/线程1与46完整源码current+producerGit一致。15:16:10快照仍running、无passed或receipt；将核验全部54258 canonical IDs、原prefix GPS指纹、route、点数/时间/块支持、失败、grammar、码本统计及来源SHA，不独立重跑encoder/RQ/FMM数值或LLM质量。

恢复队列5新launch/4新receipt，另3已完成工序由原2receipt+独立adoption接纳，80ID尚未派发；原attempt1仍stopped3/2且旧第三receipt缺失。23冻结机械SHA/316来源并集、原14/70/89/94、八训练各30与新96pin未改。8GPU均1MiB0%，sharedCPUslot由消费worker持有。activation已登记未执行，不与当前或ready CPU88争抢；gap60未登记。六E3/CPU66/八E5训练均完成退出，原SFTdownstream失败退出1/0不恢复，rootcause/release/SFT=false，TEST封存，无完整两轮SFT/VALraw/LLM/GPS质量。

| 项目 | 可复现方法与本工序边界 |
| --- | --- |
| 1 样本单位与人口 | 先在原隔离TRAIN/VAL按seed42固定整trip floor(N/10)，Ch TRAIN51653/VAL2605；同城所有布局/任务共用ID，TEST封存。 |
| 2 视图与对齐 | 原GPS按canonical ID取[0:floor(4N/5)]prefix，保留采样点和真实时间，不重采样；原独立prefix matching按SHA复用，不裁剪native匹配替代，不读未来端点。消费从选中原GPS逐行重建指纹/route/支持/时间/失败状态并与自己的prefix编码对齐。 |
| 3 特征与单位 | encoder为MBR归一化lonlat和长度；秒为原真实时间单位，dxy只decoder目标。road_only无速度切分；消费检查原点/时间，不新增特征或拟合统计。 |
| 4 encoder/downsampling | 来源自己的100epoch10% E5 E3-c探索架构，三次stride2及road block attention；不是阶段二已验证赢家。本消费不执行encoder数值forward；模型来源认证可CPU加载原RQ。 |
| 5 token支持 | 每非空road occurrence一个64维latent，空road支持保留；prefix开放尾块由前驱从完整prefix重新编码，不复用native/旧全量codes。 |
| 6 量化 | 四级RQ码本32/64/128/256、dim64；验证代码语法/范围/布局支持及码本hits统计。不是独立encoder/RQ浮点重放。 |
| 7 decoder/GPS语义 | 不调用decoder、不输出生成GPS或重建质量；只检查自己的prefix codes和持续时间文本/原GPS指纹，不用参考终点修复输出。 |
| 8 初始化与冻结 | 前驱模型由seed42原构造器独立100epoch10%训练，无E3/full/其他layout warmstart；原Node2Vec road embedding训练时freeze=False。前驱编码eval且全冻结、CPU1 FP32 batch1；消费无参数更新。 |
| 9 loss及权重 | 本消费无loss/optimizer/LLM forward。来源训练为原point-mean reconstruction + block-mean RQ，各权重1、原logical rank分母；本工序不变更训练目标。 |
| 10 超参数与分片 | 本工序CPU1、空CUDA、共享CPUslot；读取前驱2048+尾，TRAIN26片尾453、VAL2片尾557。训练来源FP32/BF16、512×4有效2048、micro≤64、100epoch2600update、AdamW1e-4 wd.01/cos100 warm10；本消费不训练。 |
| 11 验证和验收 | 显式city/layout/manifest/own cost+passed cost terminal、own100epoch模型+passed model terminal、ownprefix编码/matching；全54258原ID/物理行指纹/route/点数/时间/块支持/失败/grammar/统计/完整source SHA和producerGit认证。只有passed、实际exit0/argv消失和恢复队列完整合同receipt才放行后继。 |
| 12 同时变化/预算/局限 | 新独立消费ID，实际入口stage3_e5_pilot10_encoded_source完整46源码；前驱writer45，不能混淆。无新架构/loss/样本分母变化；42失败保留。same epochs/steps非same tokencompute；actual_budget_matched=false。仅小样本数据/工程验证，非oracle/LLM预测/正式假设/质量/数值重放/resume，rootcause/release=false。 |

```sh
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_encoded_source --city chengdu --layout road_only --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage3_chengdu_e5_road_only_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --cost-run /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_chengdu_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_pilot10_train_cost_terminal_seed42_attempt1 --model-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_road_only_pilot10_tokenizer_terminal_seed42_attempt1 --view prefix80 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5_encoded/stage3_chengdu_e5_road_only_pilot10_prefix80_encoding_seed42_attempt1 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_chengdu_prefix80_full_matching_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_road_only_pilot10_prefix80_encoding_terminal_seed42_attempt1
```
