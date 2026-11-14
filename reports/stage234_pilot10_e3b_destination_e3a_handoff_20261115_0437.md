### Porto E3-b destination终态与两项CPU预检完成，Chengdu E3-a prefix80接管

<date start="2026-11-15" start-time="04:37" time-zone="Asia/Shanghai" />

Porto E3-b destination任务终态04:26:36.030270+08 passed541.6296859588474秒并真实退出，全53799行原Qwen text/token/ID/边界/统计重建，TRAIN307/VAL17失败prefix保留；43源码current/producerGit一致，exit0成功凭据通过。非encoder/RQ/FMM数值重放或LLM质量。

其destination SFT CPU预检04:26:50.928242—04:29:37.549884+08完成166.62476601451635秒；102 reader边界、两轮完整51377 canonical ID各803组尾49；监督102754/轮、205508两轮，context13126373/轮。随后Chengdu E3-a given_route CPU预检04:30:19.533406—04:33:29.205974+08完成189.67568877339363秒；102 reader边界、两轮完整51653ID各808组尾5；监督3358020/轮、6716040两轮，context13801374/轮。两预检Git均b5830ac84d24f340cb60d982a27705eab1edfece、各48源码相等、exit0且真实退出；1606/1616更新仅未来预算，无1.7B forward/optimizer，actual_budget_matched=false。

原CPU recovery attempt2现51launch50成功receipt，04:33:48.445068+08自动worker启动Chengdu E3-a prefix80编码，Gitb5830ac。04:37:30.209095+08完整snapshot真实uv2354322/python2354335、父1578424/2354322、startticks1127711504/1127711506，ROOTcwd/实际--output/空CUDA/OMP MKL OPENBLAS1；34源码current/producerGit一致。自己的100epoch10%E3-a+passedCPU模型终态，固定TRAIN51653/VAL2605先选trip再[0:floor(4N/5)]原点，CPU1 FP32batch1全冻结真实重做全prefix encoder/RQ forward，ceil(prefixN/8)tuple与三奇偶bit；不读取旧全量codes。独立prefixmatching带SHA复用、失败保留、2048+尾453/557。尚running，无完成receipt或独立消费，禁止人工重复。

六tokenizer全100epoch2600updates完成退出；tokenizercontroller6launch正常退出、CPU恢复活51/50、原SFTdownstream失败退出1/0，14/70/89pin一致。8/8GPU空闲但CPUslot被Ch E3-a编码持有；已登记microtrace新ID仍无output/launch，52pin、finalreviewSHA2fc8d10662c03484cf14699dbf9ae979d0f78efbfd4bf70bbc039378ac48e077及原stop未变。只在worker退出+成功receipt、无CPU预留且CPUslot/GPU都空闲时显式单次执行；不抢占/绕锁/复跑旧诊断或恢复失败队列。rootcause/release_gate=false，无完整两轮SFT/VALraw/LLM/GPS质量，TEST封存。

本轮初次SSH超时，EasyConnect显示会话过期；处理提示后SSH恢复，以上结果均为恢复后的远端实核，不将连接问题记作实验失败。

### Porto E3-b destination任务独立终态

ID `stage2_porto_e3b_pilot10_destination_corpus_terminal_seed42_attempt1`；status `passed`；Git `1153eb43957841e0446512885278293d61789a0a`；started `2026-11-14T20:17:34.400995+00:00`；finished `2026-11-14T20:26:36.030270+00:00`；elapsed `541.6296859588474`秒。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3b_pilot10_destination_corpus_terminal_seed42_attempt1.json`；recordSHA `cf52698d094e35a1841192964ed7d6ecbdcaac9b491d3c121bc1e71c0a61b7e4`（运行中为快照SHA）；exit0/真实argv消失receiptSHA `46c9fd0f7add5bbbf82591ab28f1a511326dd5f835218a238318a6f290ae08ad`；43源码current/producerGit一致。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_task_corpus --city porto --variant E3-b --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3b_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3b_pilot10_prefix80_encoding_seed42_attempt1 --task destination --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3b_pilot10_destination_corpus_seed42_attempt1 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_porto_prefix80_full_matching_seed42_attempt1 --labels /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_destination/stage2_porto_full_destination_labels_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3b_pilot10_destination_corpus_terminal_seed42_attempt1.json
```

### Porto E3-b destination SFT CPU预检

ID `stage2_porto_e3b_pilot10_destination_sft_cpu_preflight_seed42_attempt1`；status `completed`；Git `b5830ac84d24f340cb60d982a27705eab1edfece`；started `2026-11-14T20:26:50.928242+00:00`；finished `2026-11-14T20:29:37.549884+00:00`；elapsed `166.62476601451635`秒。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3b_pilot10_destination_sft_cpu_preflight_seed42_attempt1/run.json`；recordSHA `cfa74c4bc9595503268931da1c396f1fb1116fbfa51427ab2fb2eb3aebde95c6`（运行中为快照SHA）；exit0/真实argv消失receiptSHA `af73a038ed63715c6edfdfb26ae7d9af75c83560aaceef4fecb18447a1ac0c6a`；48源码current/producerGit一致。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage2_pilot10_sft_run --city porto --variant E3-b --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3b_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3b_pilot10_prefix80_encoding_seed42_attempt1 --task destination --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3b_pilot10_destination_corpus_seed42_attempt1 --mode preflight --verification /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3b_pilot10_destination_corpus_terminal_seed42_attempt1.json --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_porto_prefix80_full_matching_seed42_attempt1 --labels /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_destination/stage2_porto_full_destination_labels_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3b_pilot10_destination_sft_cpu_preflight_seed42_attempt1
```

| 项 | 具体可复现方法与差异 |
| --- | --- |
| 1 样本单位/隔离 | Porto同城seed42固定整trip10% TRAIN51377/VAL2422，原用户隔离，先选ID再建视图，原点数不缩；TEST封存。预检只迭代选中TRAIN，VAL仅来源认证。 |
| 2 视图/时间对齐 | destination使用自己的prefix80编码，先构造prefix prompt再读独立road标签；不读endpoint坐标/全TRAIN class support，TRAIN307/VAL17失败prefix保留。 |
| 3 输入特征/单位 | 本次预检读取passed逐行终态的prompt+answer+EOS token IDs/边界/长度，非新增GPS特征；来源encoder输入城市固定MBR归一化lon/lat和长度，b另有观测块ID；Node2Vec128路线条件仅来源decoder。 |
| 4 encoder/downsampling | 来源E3-b：road occurrence内切≤8原点块并保留尾，hidden64、ch_multi[1,2,2,4]、2ResBlocks/级、三次kernel3 stride2；块内卷积/双向注意力，同trip块间key_block≤query_block因果；非空块masked pool。 |
| 5 token支持/词表 | E3-b每非空≤8点块一tuple+真实点数，空road有empty语法；点0 incoming interval0、后点拥有前间隔；dur固定expm1(linspace(0,log1p3600,17))。destination answer=road+EOS恰2token。 原Qwen词表151669+11058=162727。 |
| 6 RQ/冻结 | 四级残差RQ，各32/64/128/256码、64维、欧氏argmin/残差相减/straight-through，原beta.25 EMA.99。自己的100epoch10%模型全冻结；当前不学习码本，编码恢复codebook hit统计。 |
| 7 decoder/GPS语义 | 当前不执行GPS decoder或LLM生成，GPS评价不适用。来源decoder按真实长度/奇偶上采样，b按块边界和短块padding合回trip，a为全trip；progress增量+经纬度dxdy的selectedTRAIN zscore逆变换/cumsum，路线条件Node2Vec128。无参考轨迹修复。 |
| 8 初始化/模块变化 | 自己的freshseed42 100epoch2600updates 10%tokenizer+passedCPU终态及producer退出；绝不warmstart旧全量权重/codes。当前只来源/reader/sampler预检，未加载1.7B权重或forward/optimizer；未来须freshseed42原Qwen3-1.7B BF16 base，LoRA16/alpha32/dropout.05覆盖qkvogateupdown，FP32新增token/adapter，nonreentrant checkpoint，工程权重不可warmstart两轮。 |
| 9 损失公式/权重 | 当前无训练损失、无optimizer，reconstruction/VQ/辅助loss不适用。预检认证的未来SFT合同：一个update全部answer+EOS位置CE之和/该update实际监督token数；不是micro均值，prefix hidden仍参与梯度；无额外重建/VQ/consistency或蒸馏权重。 |
| 10 同时变化/对照 | 本工序不改变已训练架构/目标。a与b同时有卷积和注意力边界、支持/语法及decoder边界/padding变化，不能归因为单一8点切分；与c差异亦不能以同epoch声称实际token公平。无阶段二赢家/正式假设结论。 |
| 11 超参/账目 | 实际预检102 reader边界，canonical后CPU randperm seed42+epoch完整两轮，各803组尾49；监督102754/轮、205508两轮，context13126373/轮。未来micro2/有效64(≤32micro)/两轮1606update，仅预算；AdamW5e-4 wd1e-4 betas.9/.999 eps1e-8 clip1、ceil(总步×.05)warmup+linear。actual_budget_matched=false。 |
| 12 验证/局限 | 完整来源/producerGit/SHA/选中ID/已passed终态链；exit0、实际argv退出后receipt有效。真实selectedTRAIN sampler与token账目通过，但不等1.7B/CUDA训练、VAL、oracle重建或LLM输出质量。 模型终态前99checkpoint仅SHA/metadata、final tensor/optimizer验证，CUDA RNG仅字节格式；旧nativecache训练历史未单独pin，无resume。 |

### Chengdu E3-a given_route SFT CPU预检

ID `stage2_chengdu_e3a_pilot10_given_route_sft_cpu_preflight_seed42_attempt1`；status `completed`；Git `b5830ac84d24f340cb60d982a27705eab1edfece`；started `2026-11-14T20:30:19.533406+00:00`；finished `2026-11-14T20:33:29.205974+00:00`；elapsed `189.67568877339363`秒。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3a_pilot10_given_route_sft_cpu_preflight_seed42_attempt1/run.json`；recordSHA `8bcd4e8d8484b2ed86974c515c2d3d4c35eb15ff67b55cea02c3f15d10ee1a85`（运行中为快照SHA）；exit0/真实argv消失receiptSHA `a79fea172c45ede4d1ef5f218d3c4dd27de2572656643b330f6af00868b50a45`；48源码current/producerGit一致。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage2_pilot10_sft_run --city chengdu --variant E3-a --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3a_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3a_pilot10_full_native_encoding_seed42_attempt1 --task given_route --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_chengdu_e3a_pilot10_given_route_corpus_seed42_attempt1 --mode preflight --verification /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3a_pilot10_given_route_corpus_terminal_seed42_attempt1.json --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3a_pilot10_given_route_sft_cpu_preflight_seed42_attempt1
```

| 项 | 具体可复现方法与差异 |
| --- | --- |
| 1 样本单位/隔离 | Chengdu同城seed42固定整trip10% TRAIN51653/VAL2605，原用户隔离，先选ID再建视图，原点数不缩；TEST封存。预检只迭代选中TRAIN，VAL仅来源认证。 |
| 2 视图/时间对齐 | given_route使用自己的native全点编码，公开route desc只读、旧answer不读；canonical traj_id映射物理Arrow行。 |
| 3 输入特征/单位 | 本次预检读取passed逐行终态的prompt+answer+EOS token IDs/边界/长度，非新增GPS特征；来源encoder输入城市固定MBR归一化lon/lat和长度，b另有观测块ID；Node2Vec128路线条件仅来源decoder。 |
| 4 encoder/downsampling | 来源E3-a原全trip RQVAE：hidden64、ch_multi[1,2,2,4]、每级2ResBlocks、三次kernel3 stride2；trip内卷积/全局注意力，不预切不重叠8点块。 |
| 5 token支持/词表 | E3-a ceil(N/8)四整数RQ tuples+三逐层奇偶bit；legacy_answer语法，prefix为独立匹配road序列+换行+legacy答案；codebook局部索引与原Qwen新增token映射固定。 原Qwen词表151669+40024=191693。 |
| 6 RQ/冻结 | 四级残差RQ，各32/64/128/256码、64维、欧氏argmin/残差相减/straight-through，原beta.25 EMA.99。自己的100epoch10%模型全冻结；当前不学习码本，编码恢复codebook hit统计。 |
| 7 decoder/GPS语义 | 当前不执行GPS decoder或LLM生成，GPS评价不适用。来源decoder按真实长度/奇偶上采样，b按块边界和短块padding合回trip，a为全trip；progress增量+经纬度dxdy的selectedTRAIN zscore逆变换/cumsum，路线条件Node2Vec128。无参考轨迹修复。 |
| 8 初始化/模块变化 | 自己的freshseed42 100epoch2600updates 10%tokenizer+passedCPU终态及producer退出；绝不warmstart旧全量权重/codes。当前只来源/reader/sampler预检，未加载1.7B权重或forward/optimizer；未来须freshseed42原Qwen3-1.7B BF16 base，LoRA16/alpha32/dropout.05覆盖qkvogateupdown，FP32新增token/adapter，nonreentrant checkpoint，工程权重不可warmstart两轮。 |
| 9 损失公式/权重 | 当前无训练损失、无optimizer，reconstruction/VQ/辅助loss不适用。预检认证的未来SFT合同：一个update全部answer+EOS位置CE之和/该update实际监督token数；不是micro均值，prefix hidden仍参与梯度；无额外重建/VQ/consistency或蒸馏权重。 |
| 10 同时变化/对照 | 本工序不改变已训练架构/目标。a与b同时有卷积和注意力边界、支持/语法及decoder边界/padding变化，不能归因为单一8点切分；与c差异亦不能以同epoch声称实际token公平。无阶段二赢家/正式假设结论。 |
| 11 超参/账目 | 实际预检102 reader边界，canonical后CPU randperm seed42+epoch完整两轮，各808组尾5；监督3358020/轮、6716040两轮，context13801374/轮。未来micro2/有效64(≤32micro)/两轮1616update，仅预算；AdamW5e-4 wd1e-4 betas.9/.999 eps1e-8 clip1、ceil(总步×.05)warmup+linear。actual_budget_matched=false。 |
| 12 验证/局限 | 完整来源/producerGit/SHA/选中ID/已passed终态链；exit0、实际argv退出后receipt有效。真实selectedTRAIN sampler与token账目通过，但不等1.7B/CUDA训练、VAL、oracle重建或LLM输出质量。 模型终态前99checkpoint仅SHA/metadata、final tensor/optimizer验证，CUDA RNG仅字节格式；旧nativecache训练历史未单独pin，无resume。 |

### Chengdu E3-a prefix80真实编码

ID `stage2_chengdu_e3a_pilot10_prefix80_encoding_seed42_attempt1`；status `running`；Git `b5830ac84d24f340cb60d982a27705eab1edfece`；started `2026-11-14T20:33:48.445068+00:00`；finished `尚未结束`；elapsed `尚未完成`秒。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3a_pilot10_prefix80_encoding_seed42_attempt1/run.json`；recordSHA `678a19c9243b8b777972946f46b44deee78a53c88d818ec531fe386607e89f16`（运行中为快照SHA）；exit0/真实argv消失receiptSHA `尚无`；34源码current/producerGit一致。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage2_pilot10_encode_run --city chengdu --variant E3-a --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3a_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --view prefix80 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_chengdu_prefix80_full_matching_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3a_pilot10_prefix80_encoding_seed42_attempt1
```

| 项 | 具体可复现方法与差异 |
| --- | --- |
| 1 样本单位/隔离 | Chengdu同城seed42固定整trip10% TRAIN51653/VAL2605，原用户隔离，先选ID再建视图，原点数不缩；TEST封存。预检只迭代选中TRAIN，VAL仅来源认证。 |
| 2 视图/时间对齐 | prefix取原点[0:floor(4N/5)]并保留原顺序/时间；E3-a对整个prefix重新forward，三次stride2的奇偶bit随实际prefixN重算。旧独立prefixmatching仅带SHA复用；失败全保留。 |
| 3 输入特征/单位 | 本次输入MBR归一化经纬度与真实有效长度；Chengdu固定lon103.92..104.21、lat30.56..30.79；时间秒只用于支持/文本，selectedTRAIN拟合统计，绝不使用旧全量zscore。 |
| 4 encoder/downsampling | 来源E3-a原全trip RQVAE：hidden64、ch_multi[1,2,2,4]、每级2ResBlocks、三次kernel3 stride2；trip内卷积/全局注意力，不预切不重叠8点块。 |
| 5 token支持/词表 | E3-a ceil(N/8)四整数RQ tuples+三逐层奇偶bit；legacy_answer语法，prefix为独立匹配road序列+换行+legacy答案；codebook局部索引与原Qwen新增token映射固定。 原Qwen词表151669+40024=191693。 |
| 6 RQ/冻结 | 四级残差RQ，各32/64/128/256码、64维、欧氏argmin/残差相减/straight-through，原beta.25 EMA.99。自己的100epoch10%模型全冻结；当前不学习码本，编码恢复codebook hit统计。 |
| 7 decoder/GPS语义 | 当前不执行GPS decoder或LLM生成，GPS评价不适用。来源decoder按真实长度/奇偶上采样，b按块边界和短块padding合回trip，a为全trip；progress增量+经纬度dxdy的selectedTRAIN zscore逆变换/cumsum，路线条件Node2Vec128。无参考轨迹修复。 |
| 8 初始化/模块变化 | 自己的freshseed42 100epoch2600updates 10%tokenizer+passedCPU终态及producer退出；绝不warmstart旧全量权重/codes。当前CPU1 FP32batch1 eval冻结重新forward。 |
| 9 损失公式/权重 | 当前无训练损失、无optimizer，reconstruction/VQ/辅助loss不适用。本次只encoder+RQ取码，不计算decoder重建质量。 |
| 10 同时变化/对照 | 本工序不改变已训练架构/目标。a与b同时有卷积和注意力边界、支持/语法及decoder边界/padding变化，不能归因为单一8点切分；与c差异亦不能以同epoch声称实际token公平。无阶段二赢家/正式假设结论。 |
| 11 超参/账目 | 来源100epoch、512×4有效2048/micro≤64、FP32参数BF16autocast，AdamW1e-4→1e-5cos、10epoch warmup1e-6、betas.9/.999 eps1e-8 wd.01无clip。当前CPU1空CUDA/sharedslot，2048分片、TRAIN26尾453/VAL2尾557。 |
| 12 验证/局限 | 完整来源/producerGit/SHA/选中ID/已passed终态链；exit0、实际argv退出后receipt有效。编码尚运行，独立GPS指纹/ID/grammar/统计消费未完成；不声称重跑RQ/encoder的独立数值认证。 模型终态前99checkpoint仅SHA/metadata、final tensor/optimizer验证，CUDA RNG仅字节格式；旧nativecache训练历史未单独pin，无resume。 |


Notion原方案/执行页/E3-a/E3-b/Porto destination终态完成卡及两预检、Ch E3-a prefix80编码新卡同步。分页18组+91运行=109唯一ID，has_more=false；{'已完成': 84, '失败': 5, '已取消': 1, '运行中': 1}；工程88，pilot10运行68。本轮无源码改动/人工实验派发/新queue，诊断未执行，TEST封存。
