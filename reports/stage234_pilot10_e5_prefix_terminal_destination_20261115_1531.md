# E5 pilot10 prefix independent consumption / destination corpus: 2026-11-15 15:31+08

2026-11-15 15:31+08实核：Chengdu E5 road_only pilot10 prefix80独立消费于15:23:58 passed并真实退出，626.2731649801135秒，Git ab4bc09b02bdcf2dcc15965c207c78793cc2efda。46完整源码current+producerGit一致；全部TRAIN51653/VAL2605共54258 canonical IDs、原prefix GPS指纹、route、点数/时间/块支持、失败、grammar、码本统计与来源SHA核验通过，TRAIN42失败prefix全部保留。runSHA d4aa190e98ecf7feda2d591cd57337ddfdf5d32f1244a4432a67044ebbb5be0b；exit0receiptSHA d77c655d1976f2cda2989f9908fb8159bc7d04d89443cd72668afbc82b8468ab。非encoder/RQ/FMM独立数值重放或LLM/GPS质量。

CPU88 recovery attempt2自动15:24:18.310032+08启动 stage3_chengdu_e5_road_only_pilot10_destination_corpus_seed42_attempt1，Git b0f58338d2a5c35d50cb0fa18ed756676170f325。15:31:13完整snapshot核验uv2924083/python2924086、父2853959/2924083、startticks1131614469/1131614472、ROOTcwd/完整--output/空CUDA/线程1；55完整源码current+producerGit一致。固定TRAIN51653/VAL2605、canonical1024+尾；先从自己的10%prefix构造prompt，再读独立road标签，不读端点坐标/全TRAIN class support，42失败prefix保留，target为road+EOS两token。仍running，无完成receipt/任务独立终态；无1.7B权重forward/optimizer，不提前放行SFT。

恢复队列6新launch/5新receipt，另3已有工序由原2receipt+独立adoption接纳，79ID尚未派发。旧attempt1仍stopped3/2且旧第三receipt缺失，adoptionSHA3921ebbdfeac98d28c38149d4f1b6128f475b1b3f1df44b5d11fe4135596933a不变。23机械冻结SHA/316来源并集、原14/70/89/94、八训练各30与新96pin未改；8GPU均1MiB0%、compute-process实际空，sharedCPUslot由任务worker持有。activation已登记未执行，不与当前或ready CPU88争抢；gap60未登记。六E3/CPU66及八E5训练均完成退出，原SFTdownstream失败退出1/0不恢复，rootcause/release/SFT=false，TEST封存，无完整两轮SFT/VALraw/LLM/GPS质量。

| 项目 | 本次具体方法与同步变化 |
|---|---|
| 1 样本单位/划分 | Chengdu冻结TRAIN/VAL内部seed42固定整trip floor(N/10)，TRAIN51653/VAL2605，共用同城canonical IDs、用户隔离；先选trip再prefix，原GPS点不重采样，TEST封存。 |
| 2 视图/对齐 | prefix=[0:floor(4N/5)]；自己的100epoch10% road_only模型已真实重编码，开放尾块重做；独立prefix matching按SHA复用。逐trip ID/原GPS指纹/route/点数/时间/support已passed消费；42条TRAIN unmatched_disconnected保留，不丢弃。 |
| 3 特征/单位 | 本task入口消费prefix codes及公开route/stride/n/duration语法。上游encoder输入MBR归一化lonlat和长度；selectedTRAIN统计，dxy仅decoder目标，road_only无速度边界。任务先构造prefix prompt后才加载独立road标签，不访问端点坐标或全TRAIN class support。 |
| 4 Encoder/降采样 | 本工序不重新encoder forward；上游E3-c探索架构为3次stride2与road-block attention，自己的10%模型和CPU终态认证；不是阶段二赢家。 |
| 5 token支持 | road_only每非空road occurrence一个64维tuple。prefix目标支持由全前缀重新编码确定；E3-a奇偶bit不适用。prompt使用自己的prefix codes，answer为独立目的地road token+EOS。 |
| 6 量化器/码本 | 上游4级RQ码本32/64/128/256、dim64；自己的成本、100epoch模型/CPU终态、编码/独立消费同源，拒绝旧full模型或其他layout。task不执行RQ forward/更新。 |
| 7 Decoder/重建 | 本工序不执行GPS decoder或重建；上游dxy decoder语义保持，不用真实终点修复生成。仅文本任务语料，非LLM输出/预测/质量。 |
| 8 初始化/冻结 | 生产模型来自freshseed42独立10%训练，无E3/full/其他layout warmstart。原Node2Vec road embedding在训练freeze=False；本任务来源认证CPU加载冻结eval模型，Qwen tokenizer原始文件语义与SHA认证，无1.7B权重forward。 |
| 9 损失/权重 | 不适用：task writer没有loss/backward/optimizer。上游pointmean重建+blockmean RQ均权重1；没有新增objective。 |
| 10 参数/批次 | CPU1、空CUDA、OMP/MKL/OPENBLAS/RAYON1；canonical TRAIN/VAL，1024行parquet分片+尾，预计51/3片及尾453/557，实际完成需run/receipt核验。原Qwen3-1.7B tokenizer验证原子邻接、完整answer+EOS边界，无截断。 |
| 11 评价/门槛 | 本工序完成须exit0、实际producer退出、完整55源码current+producerGit/同源合同/SHA/人口账目；之后原CPU队列独立task terminal逐行重建text/token/ID/边界/统计。当前running不能当passed；不进行FMM/RQ数值重放、LLM推理或GPS评分。 |
| 12 对照/同时变化/局限 | E5固定E3-c探索架构，road_only对照gap0/15/30/60；本次是destination任务语料工程链。相比given_route同时改变prefix输入、prompt、road标签与两token目标，不是单纯token数量对照。同epochs/steps不等于实际token/算力预算，actual_budget_matched=false。没有SFT释放、resume或正式科学结论。 |

```sh
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_task_corpus --city chengdu --layout road_only --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage3_chengdu_e5_road_only_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --cost-run /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_chengdu_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_pilot10_train_cost_terminal_seed42_attempt1 --model-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_road_only_pilot10_tokenizer_terminal_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5_encoded/stage3_chengdu_e5_road_only_pilot10_prefix80_encoding_seed42_attempt1 --task destination --encoded-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_road_only_pilot10_prefix80_encoding_terminal_seed42_attempt1 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_chengdu_prefix80_full_matching_seed42_attempt1 --labels /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_destination/stage2_chengdu_full_destination_labels_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5_tasks/stage3_chengdu_e5_road_only_pilot10_destination_corpus_seed42_attempt1
```
