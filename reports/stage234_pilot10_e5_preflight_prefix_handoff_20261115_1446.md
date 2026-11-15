# E5 pilot10 CPU preflight / prefix encoding: 2026-11-15 14:46+08

2026-11-15 14:46+08实核：Chengdu E5 road_only pilot10 given_route SFT CPU预检于14:40:42 completed并真实退出，425.9392663165927秒，Git b512781588508b66c253d256837326b5af9893bb。63完整源码current+producerGit一致，102个reader分片边界、两轮各51653 canonical ID完整排列、每轮808组尾5通过；监督8221960/轮、16443920两轮，context18665314/轮，全部逐ID目标长度与own road_only TRAIN成本一致。1616更新仅未来预算，无1.7B权重forward/optimizer，actual_budget_matched=false。runSHA35f26fbab09529795ef87572d2198bbfa6b4494b09743773b5dd23e60902dc4c；exit0receiptSHAe080657c5d64b60195bcb5238abbf705a6abababddf7c67db4682c24c7b57179。

原CPU88 recovery attempt2已自动14:41:16.974812+08启动 stage3_chengdu_e5_road_only_pilot10_prefix80_encoding_seed42_attempt1，Git00886d79d1674c502e319a64058d615d101cf89f。14:46:10 snapshot真实uv2888198/python2888201、父2853959/2888198、startticks1131356358/1131356360，ROOTcwd/完整--output/空CUDA/线程1，45完整源码current+producerGit相等。固定TRAIN51653/VAL2605先抽整trip再原点[0:floor(4N/5)]，own100epoch10%模型+passed终态，CPU1 FP32batch1重新prefix encoder/RQ forward和开放尾块；旧独立prefix匹配按SHA复用，失败保留、2048+尾453/557。仍running，无completed/独立消费/receipt，不能提前放行。

恢复队列4新launch/3新receipt，另3已存在工序由原2receipt+独立adoption接纳，81ID尚未派发；旧attempt1保持stopped3/2且旧第三receipt仍缺失。adoptionSHA3921ebbdfeac98d28c38149d4f1b6128f475b1b3f1df44b5d11fe4135596933a、23机械冻结SHA、原14/70/89/94及八训练各30和新96pins未改。8GPU均1MiB0%，CPUslot由prefix编码持有。activation已登记未执行，不与当前或ready CPU88争抢；gap60未登记。六E3/CPU66及八E5训练全部完成退出，原SFTdownstream失败退出1/0不恢复，rootcause/release/SFT=false，TEST封存，无完整两轮SFT/VALraw/LLM/GPS质量。

## 可复现方法与12项差异

| 项 | 本次prefix80编码；相对已完成native编码 |
|---|---|
| 1 样本单位/人口 | 同城固定seed42整trip10%，TRAIN51653/VAL2605，先选trip再建view；原用户隔离，TEST样本封存；原始轨迹数量/分母不变。 |
| 2 视图/对齐 | 从每条原轨迹取索引[0:floor(4N/5)]，无重采样/未来终点补齐；独立prefix matching按SHA复用，不裁native route代替；开放尾块重新forward。 |
| 3 输入/单位 | MBR归一化lon/lat和真实length/mask及可见road occurrence支持；时间秒保留在支持账目；不读目的地标签/未来GPS。dxy仅训练decoder目标，本编码不输入dxy。 |
| 4 encoder/downsampling | 自己的E3-c原3次stride2块内encoder及块间因果attention；探索固定架构，不是阶段二赢家。无架构改动，prefix改变支持域。 |
| 5 token支持 | road_only：每非空可见road occurrence一个64维tuple，空road为empty；无速度gap切分，无E3-a parity位。 |
| 6 quantizer | 4层RQ32/64/128/256、dim64，自己的100epoch10% road_only模型；不复用native或旧全量codes，codebook_hit推理后恢复。 |
| 7 decoder/GPS | 不执行decoder或GPS反演/时间锚点恢复；不生成LLM/GPS预测。 |
| 8 初始化/冻结 | 已完成freshseed42训练的own100epoch10%模型+passed CPU模型终态、own cost及其passed终态/manifest；本编码全参数冻结eval，未warmstart旧全量或另一layout。原训练road embedding freeze=False可训练，与当前编码冻结不同。 |
| 9 原loss/权重 | 编码不计算重建/VQ loss，不反向或更新optimizer；训练原pointmean recon+blockmean RQ保持在来源证据中。 |
| 10 新目标/同时变化 | 无新loss或权重。native→prefix同时改变可见GPS、独立匹配route、开放尾块和RQ支持；不能说只改视图名称或公平token预算。 |
| 11 执行/分片 | CPU1 FP32/autocast off/encoder batch1，空CUDA/OMP MKL OPENBLAS RAYON1，canonical JSONL2048+尾，计划TRAIN26片尾453/VAL2片尾557；以完成实际产物为准。失败保留原ID/指纹/点数/时长/具体类别与match_failed，工程异常不伪装匹配失败。 |
| 12 核验/评价 | 当前仅running，完成后由同一CPU88队列独立消费全canonical ID/原GPS指纹/route/支持/时间/失败/grammar/码本统计/Git/SHA。不是encoder/RQ/FMM数值重放、质量、阶段二选择或实际tokencompute公平gate，无resume。 |

前驱预检的真实完成方法：同own100epoch模型/成本/编码/task/passed逐行text-token终态，63源码完整认证；TRAIN canonical Arrow索引后seed42+epoch两轮完整排列、有效64/micro2、尾5；102实际reader边界collator检查。最长context64/target64只做选择，不1.7B forward或optimizer；own RQ来源认证有CPU加载。每轮监督8221960/context18665314，与own layout NPZ逐ID目标长度一致。两轮16443920监督token是数据账目，1616更新是未来预算。生产SFT gate仍false。

工程验证来源局限：本轮未改源码或重跑测试；编码组件既有合成trip/random RQ/真实Qwen tokenizer等测试不当生产质量结果。模型前99 checkpoint仅SHA/metadata，CUDA RNG仅格式；不是恢复或训练数值重放。旧第三consumer receipt仍不存在，仅新独立adoption接纳未重跑的passed产物。

```sh
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_encode_run --city chengdu --layout road_only --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage3_chengdu_e5_road_only_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --cost-run /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_chengdu_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_pilot10_train_cost_terminal_seed42_attempt1 --model-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_road_only_pilot10_tokenizer_terminal_seed42_attempt1 --view prefix80 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_chengdu_prefix80_full_matching_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5_encoded/stage3_chengdu_e5_road_only_pilot10_prefix80_encoding_seed42_attempt1
```
