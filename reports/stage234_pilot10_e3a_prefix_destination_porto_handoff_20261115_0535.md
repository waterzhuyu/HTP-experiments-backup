### E3-a 10%交接：Chengdu prefix和destination链完成，Porto native编码接管

<date start="2026-11-15" start-time="05:35" time-zone="Asia/Shanghai" />

Chengdu E3-a prefix80编码04:55:00.939270+08 completed1272.4946892857552秒；独立消费05:01:11.093468+08 passed355.54786319099367秒。固定TRAIN51653/VAL2605，42失败TRAIN prefix保留，28分片SHA通过；RQ tuples315184/15756，不缩原人口分母。destination语料05:09:19.615734+08 completed461.3738825060427秒，54片SHA通过；任务终态05:19:14.533731+08 passed569.8828549087048秒，全54258行text/token/ID/边界/统计重建；其CPU预检05:23:08.279120+08 completed212.33241013996303秒，102 reader边界、两轮完整51653ID各808组尾5通过，监督103306/轮206612两轮，context6989970/轮。1616更新只是未来预算，无1.7B forward/optimizer或实际token公平匹配。

Porto E3-a模型CPU终态05:23:37.228559—05:24:56.257749+08 passed79.02965980581939秒并退出；100epoch2600updates、每epoch298614RQ支持、final=epoch100、615FP32参数/613AdamW槽/2无槽/LR通过，worker核238文件；本轮另核4显式checker源码current/producerGit。前99checkpoint仅SHA/metadata，CUDA RNG仅格式，旧native-cache历史未单独pin，非resume。原CPU队列随后05:25:23.186249+08自动开始其full_native编码，固定TRAIN51377/VAL2422，CPU1 FP32batch1全点重新forward，不复用旧全量codes；真实uv2394336/python2394339与ROOTcwd/父/startticks/空CUDA/线程1及34源码核验，仍running。

05:35:20.046700+08完整snapshot：原CPU recovery活57launch56成功receipt，六个tokenizer全完成退出；tokenizercontroller正常退出6launch，原SFTdownstream失败退出1/0，14/70/89pin一致。8/8GPU空闲但sharedCPUslot被Porto编码持有。已登记microtrace唯一新ID仍未执行，finalreviewSHA2fc8d10662c03484cf14699dbf9ae979d0f78efbfd4bf70bbc039378ac48e077、52源码及原stop须保持；只有当前worker退出+成功receipt、无其他CPUworker/预留且CPUslot/GPU均闲置时单次执行。不抢占/隐藏argv/绕锁/复跑已完成诊断/恢复失败SFT队列。rootcause/release_gate=false。

本轮仅记录原CPU队列的真实交接，不修改源码或手动派发。编码/语料/预检和CPU终态是工程与数据证据，非独立encoder/RQ/FMM数值重放、LLM生成质量或正式假设结论；无完整两轮SFT/VALraw/LLM/GPS质量，TEST封存。继续原CPU66链、microtrace资源交接及E5自身10%SFT/VAL兼容调度和阶段三四七任务/比例/实际tokencompute公平gate。

### Chengdu E3-a prefix80真实编码

固定TRAIN51653/VAL2605，TRAIN51611matched+42unmatched_disconnected、VAL2605matched全部保留；prefix原点2356595/117750、RQ tuples315184/15756。28JSONL片26/2尾453/557 SHA另实核；原uv2354322/python2354335已退出。

ID `stage2_chengdu_e3a_pilot10_prefix80_encoding_seed42_attempt1`；status `completed`；Git `b5830ac84d24f340cb60d982a27705eab1edfece`；seed42；started `2026-11-14T20:33:48.445068+00:00`；finished `2026-11-14T20:55:00.939270+00:00`；elapsed `1272.4946892857552`秒。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3a_pilot10_prefix80_encoding_seed42_attempt1/run.json`；recordSHA `914aab44e37c24ac80737cbbfdfcb0e023be73266f9ada695954ebf98652c87a`（running为快照SHA）；exit0/实际producer退出receiptSHA `d37c21c35456bbd8e9299dd9d6f25b53bc0eb78e52cadc9d8463c3567537feb6`；34源码current/producerGit一致。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage2_pilot10_encode_run --city chengdu --variant E3-a --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3a_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --view prefix80 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_chengdu_prefix80_full_matching_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3a_pilot10_prefix80_encoding_seed42_attempt1
```

### Chengdu E3-a prefix80编码独立消费

全54258 canonical IDs、原prefix GPS指纹/route/support/点数/时间/失败/grammar/码本统计与来源SHA通过；非encoder/RQ/FMM独立数值重放或LLM质量。

ID `stage2_chengdu_e3a_pilot10_prefix80_encoding_terminal_seed42_attempt1`；status `passed`；Git `5ed4629ec417a4d3e233edb38383efeaad3f0613`；seed42；started `2026-11-14T20:55:15.548446+00:00`；finished `2026-11-14T21:01:11.093468+00:00`；elapsed `355.54786319099367`秒。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3a_pilot10_prefix80_encoding_terminal_seed42_attempt1.json`；recordSHA `d5ce4a7396dd48506e8d959a8b89ebb08ef04b6b83816b92e9b7c8261682a0c2`（running为快照SHA）；exit0/实际producer退出receiptSHA `cfe08eca2a53f8ef042ca3fe355dfd29627288a3da7a606e71f29e383a76c240`；35源码current/producerGit一致。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage2_pilot10_encoded_source --city chengdu --variant E3-a --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3a_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --view prefix80 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3a_pilot10_prefix80_encoding_seed42_attempt1 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_chengdu_prefix80_full_matching_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3a_pilot10_prefix80_encoding_terminal_seed42_attempt1.json
```

| 项 | 具体方法与差异 |
| --- | --- |
| 1 样本单位与隔离 | Chengdu冻结TRAIN/VAL内seed42固定整trip floor(N/10)，TRAIN51653/VAL2605；所有变体/任务/视图共用同城ID，原用户隔离，保留每trip原点；TEST封存。 |
| 2 视图构造与对齐 | native使用完整原trip原序列；prefix80先选trip再取原点[0:floor(4N/5)]，重新全prefix forward；独立prefix matching只按SHA复用，Ch TRAIN42失败保留。当前prefix路由和code序列均只来自观测前缀；destination prompt完成后才加载独立road标签，不读端点坐标或全TRAIN class support。 |
| 3 特征/单位/统计 | Chengdu固定MBR lon[103.92,104.21] lat[30.56,30.79]。来源encoder输入MBR归一化lon/lat和真实长度；时间单位秒，GPS逆归一化只用选中TRAIN均值方差，不能读旧全量zscore。当前task/预检只操作自己的文本token或CPU来源合同。 |
| 4 encoder与下采样 | E3-a原全trip RQVAE：hidden64、ch_multi[1,2,2,4]、2ResBlocks/级、三次kernel3 stride2；全trip卷积/注意力，不预切互不重叠8点块。编码长度ceil(N/8)；观测prefix作为独立输入，不能从完整trip的codes截取。 |
| 5 token支持与语法 | 每个全trip latent位置一个四整数RQ tuple，三次stride2奇偶bit用于真实N恢复；legacy_answer文本。prefix条件为独立匹配road序列+换行+legacy codes，destination answer=road+EOS两token，失败保留专有状态。原Qwen词表151669+40024=191693。 |
| 6 quantizer/码本 | 4级残差RQ，码本32/64/128/256，各64维，欧氏最近邻、残差相减、straight-through，beta.25/EMA.99。当前全冻结；编码恢复codebook hit统计。模型终态核每epoch准确支持分母，Porto E3-a为298614。 |
| 7 decoder/GPS重建 | 来源decoder接Node2Vec128路线条件，按全trip真实长度/三奇偶bit上采样，输出progress增量和标准化lon/lat位移；selectedTRAIN zscore逆变换并cumsum。当前编码只执行encoder/RQ，task/预检不运行GPS decoder或LLM生成。 不使用参考GPS修复。 |
| 8 初始化与冻结 | 源tokenizer按原seed42独立初始化、100epoch2600updates完整10%TRAIN，无旧全量模型warmstart。消费只认证自己的city/variant/manifest/model和passed链；原匹配/静态路网允许SHA复用。当前只文本/token/来源或sampler检查，未加载1.7B权重。 |
| 9 loss及权重 | 本工序无训练更新，当前loss不适用。源RQ目标为progress MSE+两维标准化位移MSE及四级累计量化MSE均值+beta.25 commitment，原协议不改变。未来SFT为一个update全部answer+EOS位置CE之和/实际监督token总数；非micro均值，无额外一致性/重建/蒸馏项。本次没有SFT loss结果。 |
| 10 同时变化/对照 | 当前工序不新增模型结构或目标。E3-a与E3-b/c同时改变卷积/注意力边界、latent支持、语法、decoder边界与padding；不能归因为单独8点切分。同epoch/固定cap不保证实际token/compute公平；E3-a未被认定赢家。 |
| 11 超参与实际账目 | 来源100epoch、batch512×4有效2048/micro≤64，FP32参数/BF16训练，AdamW lr1e-4→1e-5cos、10epoch warmup1e-6、betas.9/.999 eps1e-8 wd.01无clip。当前CPU1/空CUDA/sharedslot。编码2048分片/尾；Ch26+2片尾453/557，Po26+2片尾177/374。task1024/尾，Ch51+3片尾453/557，未截断。 actual_budget_matched=false，GPU训练时间不适用于本CPU工序。 |
| 12 对齐/评价/局限 | 全54258 canonical IDs、原prefix GPS指纹/route/support/点数/时间/失败/grammar/码本统计与来源SHA通过；非encoder/RQ/FMM独立数值重放或LLM质量。 独立编码消费只重放ID/原GPS指纹/route/support/grammar/统计/Git/SHA；任务终态重建原Qwen text/token/边界/ID/统计，不重跑encoder/RQ/FMM/logits。模型终态前99checkpoint仅SHA/metadata、最终tensor/optimizer核对、CUDA RNG字节格式，native-cache训练时历史未单独pin；无resume。无VAL质量或正式假设结论。 |

### Chengdu E3-a destination语料

固定TRAIN51653/VAL2605，54parquet片51/3尾453/557 SHA另实核；TRAIN42失败prefix保留。所有target=road+EOS两token，TRAIN/VALprefix均值133.32553772288153/132.66180422264875，contextmax343/324，无截断。先prefix prompt后独立road标签；无1.7B权重forward/optimizer，actual_budget_matched=false。

ID `stage2_chengdu_e3a_pilot10_destination_corpus_seed42_attempt1`；status `completed`；Git `5ed4629ec417a4d3e233edb38383efeaad3f0613`；seed42；started `2026-11-14T21:01:38.242323+00:00`；finished `2026-11-14T21:09:19.615734+00:00`；elapsed `461.3738825060427`秒。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_chengdu_e3a_pilot10_destination_corpus_seed42_attempt1/run.json`；recordSHA `9eaf42a3197c586359c11cf6283b1fd6cba3d1eab391f80e147b196587fce84f`（running为快照SHA）；exit0/实际producer退出receiptSHA `55b50b780315d730a0a42bed6ed58065644c85322cfda1ba48c396cd389f13a9`；41源码current/producerGit一致。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage2_pilot10_task_corpus --city chengdu --variant E3-a --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3a_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3a_pilot10_prefix80_encoding_seed42_attempt1 --task destination --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_chengdu_prefix80_full_matching_seed42_attempt1 --labels /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_destination/stage2_chengdu_full_destination_labels_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_chengdu_e3a_pilot10_destination_corpus_seed42_attempt1
```

| 项 | 具体方法与差异 |
| --- | --- |
| 1 样本单位与隔离 | Chengdu冻结TRAIN/VAL内seed42固定整trip floor(N/10)，TRAIN51653/VAL2605；所有变体/任务/视图共用同城ID，原用户隔离，保留每trip原点；TEST封存。 |
| 2 视图构造与对齐 | native使用完整原trip原序列；prefix80先选trip再取原点[0:floor(4N/5)]，重新全prefix forward；独立prefix matching只按SHA复用，Ch TRAIN42失败保留。当前prefix路由和code序列均只来自观测前缀；destination prompt完成后才加载独立road标签，不读端点坐标或全TRAIN class support。 |
| 3 特征/单位/统计 | Chengdu固定MBR lon[103.92,104.21] lat[30.56,30.79]。来源encoder输入MBR归一化lon/lat和真实长度；时间单位秒，GPS逆归一化只用选中TRAIN均值方差，不能读旧全量zscore。当前task/预检只操作自己的文本token或CPU来源合同。 |
| 4 encoder与下采样 | E3-a原全trip RQVAE：hidden64、ch_multi[1,2,2,4]、2ResBlocks/级、三次kernel3 stride2；全trip卷积/注意力，不预切互不重叠8点块。编码长度ceil(N/8)；观测prefix作为独立输入，不能从完整trip的codes截取。 |
| 5 token支持与语法 | 每个全trip latent位置一个四整数RQ tuple，三次stride2奇偶bit用于真实N恢复；legacy_answer文本。prefix条件为独立匹配road序列+换行+legacy codes，destination answer=road+EOS两token，失败保留专有状态。原Qwen词表151669+40024=191693。 |
| 6 quantizer/码本 | 4级残差RQ，码本32/64/128/256，各64维，欧氏最近邻、残差相减、straight-through，beta.25/EMA.99。当前全冻结；编码恢复codebook hit统计。模型终态核每epoch准确支持分母，Porto E3-a为298614。 |
| 7 decoder/GPS重建 | 来源decoder接Node2Vec128路线条件，按全trip真实长度/三奇偶bit上采样，输出progress增量和标准化lon/lat位移；selectedTRAIN zscore逆变换并cumsum。当前编码只执行encoder/RQ，task/预检不运行GPS decoder或LLM生成。 不使用参考GPS修复。 |
| 8 初始化与冻结 | 源tokenizer按原seed42独立初始化、100epoch2600updates完整10%TRAIN，无旧全量模型warmstart。消费只认证自己的city/variant/manifest/model和passed链；原匹配/静态路网允许SHA复用。当前只文本/token/来源或sampler检查，未加载1.7B权重。 |
| 9 loss及权重 | 本工序无训练更新，当前loss不适用。源RQ目标为progress MSE+两维标准化位移MSE及四级累计量化MSE均值+beta.25 commitment，原协议不改变。未来SFT为一个update全部answer+EOS位置CE之和/实际监督token总数；非micro均值，无额外一致性/重建/蒸馏项。本次没有SFT loss结果。 |
| 10 同时变化/对照 | 当前工序不新增模型结构或目标。E3-a与E3-b/c同时改变卷积/注意力边界、latent支持、语法、decoder边界与padding；不能归因为单独8点切分。同epoch/固定cap不保证实际token/compute公平；E3-a未被认定赢家。 |
| 11 超参与实际账目 | 来源100epoch、batch512×4有效2048/micro≤64，FP32参数/BF16训练，AdamW lr1e-4→1e-5cos、10epoch warmup1e-6、betas.9/.999 eps1e-8 wd.01无clip。当前CPU1/空CUDA/sharedslot。编码2048分片/尾；Ch26+2片尾453/557，Po26+2片尾177/374。task1024/尾，Ch51+3片尾453/557，未截断。 actual_budget_matched=false，GPU训练时间不适用于本CPU工序。 |
| 12 对齐/评价/局限 | 固定TRAIN51653/VAL2605，54parquet片51/3尾453/557 SHA另实核；TRAIN42失败prefix保留。所有target=road+EOS两token，TRAIN/VALprefix均值133.32553772288153/132.66180422264875，contextmax343/324，无截断。先prefix prompt后独立road标签；无1.7B权重forward/optimizer，actual_budget_matched=false。 独立编码消费只重放ID/原GPS指纹/route/support/grammar/统计/Git/SHA；任务终态重建原Qwen text/token/边界/ID/统计，不重跑encoder/RQ/FMM/logits。模型终态前99checkpoint仅SHA/metadata、最终tensor/optimizer核对、CUDA RNG字节格式，native-cache训练时历史未单独pin；无resume。无VAL质量或正式假设结论。 |

### Chengdu E3-a destination任务独立终态

全54258行原Qwen prompt/answer/token/ID/边界/长度/统计独立重建；TRAIN42失败保留。非encoder/RQ/FMM数值重放或LLM质量。

ID `stage2_chengdu_e3a_pilot10_destination_corpus_terminal_seed42_attempt1`；status `passed`；Git `5ed4629ec417a4d3e233edb38383efeaad3f0613`；seed42；started `2026-11-14T21:09:44.651257+00:00`；finished `2026-11-14T21:19:14.533731+00:00`；elapsed `569.8828549087048`秒。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3a_pilot10_destination_corpus_terminal_seed42_attempt1.json`；recordSHA `a21c62d042bd358c46ec6620e0dbccdf69b00314f6e86a0a0a772d4e529822c8`（running为快照SHA）；exit0/实际producer退出receiptSHA `a638f308c5d5790c7d6eb76fe9ec357a2830860c58a77200e90f3e8d65a6294e`；43源码current/producerGit一致。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_task_corpus --city chengdu --variant E3-a --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3a_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3a_pilot10_prefix80_encoding_seed42_attempt1 --task destination --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_chengdu_e3a_pilot10_destination_corpus_seed42_attempt1 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_chengdu_prefix80_full_matching_seed42_attempt1 --labels /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_destination/stage2_chengdu_full_destination_labels_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3a_pilot10_destination_corpus_terminal_seed42_attempt1.json
```

| 项 | 具体方法与差异 |
| --- | --- |
| 1 样本单位与隔离 | Chengdu冻结TRAIN/VAL内seed42固定整trip floor(N/10)，TRAIN51653/VAL2605；所有变体/任务/视图共用同城ID，原用户隔离，保留每trip原点；TEST封存。 |
| 2 视图构造与对齐 | native使用完整原trip原序列；prefix80先选trip再取原点[0:floor(4N/5)]，重新全prefix forward；独立prefix matching只按SHA复用，Ch TRAIN42失败保留。当前prefix路由和code序列均只来自观测前缀；destination prompt完成后才加载独立road标签，不读端点坐标或全TRAIN class support。 |
| 3 特征/单位/统计 | Chengdu固定MBR lon[103.92,104.21] lat[30.56,30.79]。来源encoder输入MBR归一化lon/lat和真实长度；时间单位秒，GPS逆归一化只用选中TRAIN均值方差，不能读旧全量zscore。当前task/预检只操作自己的文本token或CPU来源合同。 |
| 4 encoder与下采样 | E3-a原全trip RQVAE：hidden64、ch_multi[1,2,2,4]、2ResBlocks/级、三次kernel3 stride2；全trip卷积/注意力，不预切互不重叠8点块。编码长度ceil(N/8)；观测prefix作为独立输入，不能从完整trip的codes截取。 |
| 5 token支持与语法 | 每个全trip latent位置一个四整数RQ tuple，三次stride2奇偶bit用于真实N恢复；legacy_answer文本。prefix条件为独立匹配road序列+换行+legacy codes，destination answer=road+EOS两token，失败保留专有状态。原Qwen词表151669+40024=191693。 |
| 6 quantizer/码本 | 4级残差RQ，码本32/64/128/256，各64维，欧氏最近邻、残差相减、straight-through，beta.25/EMA.99。当前全冻结；编码恢复codebook hit统计。模型终态核每epoch准确支持分母，Porto E3-a为298614。 |
| 7 decoder/GPS重建 | 来源decoder接Node2Vec128路线条件，按全trip真实长度/三奇偶bit上采样，输出progress增量和标准化lon/lat位移；selectedTRAIN zscore逆变换并cumsum。当前编码只执行encoder/RQ，task/预检不运行GPS decoder或LLM生成。 不使用参考GPS修复。 |
| 8 初始化与冻结 | 源tokenizer按原seed42独立初始化、100epoch2600updates完整10%TRAIN，无旧全量模型warmstart。消费只认证自己的city/variant/manifest/model和passed链；原匹配/静态路网允许SHA复用。当前只文本/token/来源或sampler检查，未加载1.7B权重。 |
| 9 loss及权重 | 本工序无训练更新，当前loss不适用。源RQ目标为progress MSE+两维标准化位移MSE及四级累计量化MSE均值+beta.25 commitment，原协议不改变。未来SFT为一个update全部answer+EOS位置CE之和/实际监督token总数；非micro均值，无额外一致性/重建/蒸馏项。本次没有SFT loss结果。 |
| 10 同时变化/对照 | 当前工序不新增模型结构或目标。E3-a与E3-b/c同时改变卷积/注意力边界、latent支持、语法、decoder边界与padding；不能归因为单独8点切分。同epoch/固定cap不保证实际token/compute公平；E3-a未被认定赢家。 |
| 11 超参与实际账目 | 来源100epoch、batch512×4有效2048/micro≤64，FP32参数/BF16训练，AdamW lr1e-4→1e-5cos、10epoch warmup1e-6、betas.9/.999 eps1e-8 wd.01无clip。当前CPU1/空CUDA/sharedslot。编码2048分片/尾；Ch26+2片尾453/557，Po26+2片尾177/374。task1024/尾，Ch51+3片尾453/557，未截断。 actual_budget_matched=false，GPU训练时间不适用于本CPU工序。 |
| 12 对齐/评价/局限 | 全54258行原Qwen prompt/answer/token/ID/边界/长度/统计独立重建；TRAIN42失败保留。非encoder/RQ/FMM数值重放或LLM质量。 独立编码消费只重放ID/原GPS指纹/route/support/grammar/统计/Git/SHA；任务终态重建原Qwen text/token/边界/ID/统计，不重跑encoder/RQ/FMM/logits。模型终态前99checkpoint仅SHA/metadata、最终tensor/optimizer核对、CUDA RNG字节格式，native-cache训练时历史未单独pin；无resume。无VAL质量或正式假设结论。 |

### Chengdu E3-a destination SFT CPU预检

102 reader边界、canonical后seed42+epoch两轮完整51653 IDs，每轮808组尾5；监督103306/轮206612两轮，context6989970/轮。1616 updates仅未来预算，无1.7B forward/optimizer，actual_budget_matched=false。

ID `stage2_chengdu_e3a_pilot10_destination_sft_cpu_preflight_seed42_attempt1`；status `completed`；Git `5ed4629ec417a4d3e233edb38383efeaad3f0613`；seed42；started `2026-11-14T21:19:35.949988+00:00`；finished `2026-11-14T21:23:08.279120+00:00`；elapsed `212.33241013996303`秒。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3a_pilot10_destination_sft_cpu_preflight_seed42_attempt1/run.json`；recordSHA `a790fe296a17b6ab5a7fbff51528c8cacdc0e9cb1ae9b90a75e93923c0b606d8`（running为快照SHA）；exit0/实际producer退出receiptSHA `c9ce933908afaf74983153064b6cacd27d6a7f77be9fe5cdf7be83f783100156`；48源码current/producerGit一致。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage2_pilot10_sft_run --city chengdu --variant E3-a --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3a_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3a_pilot10_prefix80_encoding_seed42_attempt1 --task destination --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_chengdu_e3a_pilot10_destination_corpus_seed42_attempt1 --mode preflight --verification /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3a_pilot10_destination_corpus_terminal_seed42_attempt1.json --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_chengdu_prefix80_full_matching_seed42_attempt1 --labels /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_destination/stage2_chengdu_full_destination_labels_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3a_pilot10_destination_sft_cpu_preflight_seed42_attempt1
```

| 项 | 具体方法与差异 |
| --- | --- |
| 1 样本单位与隔离 | Chengdu冻结TRAIN/VAL内seed42固定整trip floor(N/10)，TRAIN51653/VAL2605；所有变体/任务/视图共用同城ID，原用户隔离，保留每trip原点；TEST封存。 |
| 2 视图构造与对齐 | native使用完整原trip原序列；prefix80先选trip再取原点[0:floor(4N/5)]，重新全prefix forward；独立prefix matching只按SHA复用，Ch TRAIN42失败保留。当前prefix路由和code序列均只来自观测前缀；destination prompt完成后才加载独立road标签，不读端点坐标或全TRAIN class support。 |
| 3 特征/单位/统计 | Chengdu固定MBR lon[103.92,104.21] lat[30.56,30.79]。来源encoder输入MBR归一化lon/lat和真实长度；时间单位秒，GPS逆归一化只用选中TRAIN均值方差，不能读旧全量zscore。当前task/预检只操作自己的文本token或CPU来源合同。 |
| 4 encoder与下采样 | E3-a原全trip RQVAE：hidden64、ch_multi[1,2,2,4]、2ResBlocks/级、三次kernel3 stride2；全trip卷积/注意力，不预切互不重叠8点块。编码长度ceil(N/8)；观测prefix作为独立输入，不能从完整trip的codes截取。 |
| 5 token支持与语法 | 每个全trip latent位置一个四整数RQ tuple，三次stride2奇偶bit用于真实N恢复；legacy_answer文本。prefix条件为独立匹配road序列+换行+legacy codes，destination answer=road+EOS两token，失败保留专有状态。原Qwen词表151669+40024=191693。 |
| 6 quantizer/码本 | 4级残差RQ，码本32/64/128/256，各64维，欧氏最近邻、残差相减、straight-through，beta.25/EMA.99。当前全冻结；编码恢复codebook hit统计。模型终态核每epoch准确支持分母，Porto E3-a为298614。 |
| 7 decoder/GPS重建 | 来源decoder接Node2Vec128路线条件，按全trip真实长度/三奇偶bit上采样，输出progress增量和标准化lon/lat位移；selectedTRAIN zscore逆变换并cumsum。当前编码只执行encoder/RQ，task/预检不运行GPS decoder或LLM生成。 不使用参考GPS修复。 |
| 8 初始化与冻结 | 源tokenizer按原seed42独立初始化、100epoch2600updates完整10%TRAIN，无旧全量模型warmstart。消费只认证自己的city/variant/manifest/model和passed链；原匹配/静态路网允许SHA复用。当前只文本/token/来源或sampler检查，未加载1.7B权重。 |
| 9 loss及权重 | 本工序无训练更新，当前loss不适用。源RQ目标为progress MSE+两维标准化位移MSE及四级累计量化MSE均值+beta.25 commitment，原协议不改变。未来SFT为一个update全部answer+EOS位置CE之和/实际监督token总数；非micro均值，无额外一致性/重建/蒸馏项。本次没有SFT loss结果。 |
| 10 同时变化/对照 | 当前工序不新增模型结构或目标。E3-a与E3-b/c同时改变卷积/注意力边界、latent支持、语法、decoder边界与padding；不能归因为单独8点切分。同epoch/固定cap不保证实际token/compute公平；E3-a未被认定赢家。 |
| 11 超参与实际账目 | 来源100epoch、batch512×4有效2048/micro≤64，FP32参数/BF16训练，AdamW lr1e-4→1e-5cos、10epoch warmup1e-6、betas.9/.999 eps1e-8 wd.01无clip。当前CPU1/空CUDA/sharedslot。预检两轮51653ID，每轮808组尾5、micro2/有效64合同；监督103306/轮206612两轮/context6989970/轮，1616仅未来步预算；未来Qwen3-1.7B BF16 LoRA16 alpha32 dropout.05 qkvogateupdown，FP32token/adapter，nonreentrant checkpoint；AdamW5e-4 wd1e-4 clip1、ceil(总步×.05)warmup+linear。 actual_budget_matched=false，GPU训练时间不适用于本CPU工序。 |
| 12 对齐/评价/局限 | 102 reader边界、canonical后seed42+epoch两轮完整51653 IDs，每轮808组尾5；监督103306/轮206612两轮，context6989970/轮。1616 updates仅未来预算，无1.7B forward/optimizer，actual_budget_matched=false。 独立编码消费只重放ID/原GPS指纹/route/support/grammar/统计/Git/SHA；任务终态重建原Qwen text/token/边界/ID/统计，不重跑encoder/RQ/FMM/logits。模型终态前99checkpoint仅SHA/metadata、最终tensor/optimizer核对、CUDA RNG字节格式，native-cache训练时历史未单独pin；无resume。无VAL质量或正式假设结论。 |

### Porto E3-a模型CPU终态

100checkpoint SHA/metadata/coverage、100epoch2600updates、每epoch298614RQ supports、final=epoch100；615参数FP32 CPU加载、613AdamW槽/2无槽、LR通过，worker核238源/产物。此次另核4显式checker源码current/producerGit一致，不声称完整闭包只有4。前99checkpoint仅SHA/metadata、CUDA RNG格式，native-cache训练历史未单独pin，无resume或质量。

ID `stage2_porto_e3a_pilot10_tokenizer_terminal_seed42_attempt1`；status `passed`；Git `5ed4629ec417a4d3e233edb38383efeaad3f0613`；seed42；started `2026-11-14T21:23:37.228559+00:00`；finished `2026-11-14T21:24:56.257749+00:00`；elapsed `79.02965980581939`秒。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3a_pilot10_tokenizer_terminal_seed42_attempt1.json`；recordSHA `f563cf70811c409b66d42dc375237b956495fc1ec38f81e809010a6a83370341`（running为快照SHA）；exit0/实际producer退出receiptSHA `0bdc5ac68150e4e211fd9802f9e3886fde8bfea3d20e6368d9cc5acc4c0a3c03`；4源码current/producerGit一致。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_tokenizer --city porto --variant E3-a --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3a_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3a_pilot10_tokenizer_terminal_seed42_attempt1.json
```

| 项 | 具体方法与差异 |
| --- | --- |
| 1 样本单位与隔离 | Porto冻结TRAIN/VAL内seed42固定整trip floor(N/10)，TRAIN51377/VAL2422；所有变体/任务/视图共用同城ID，原用户隔离，保留每trip原点；TEST封存。 |
| 2 视图构造与对齐 | native使用完整原trip原序列；prefix80先选trip再取原点[0:floor(4N/5)]，重新全prefix forward；独立prefix matching只按SHA复用，Ch TRAIN42失败保留。当前模型认证重放selectedTRAIN IDs/归一化，不产生采样视图。 |
| 3 特征/单位/统计 | Porto固定MBR lon[-8.69,-8.55] lat[41.13,41.19]。来源encoder输入MBR归一化lon/lat和真实长度；时间单位秒，GPS逆归一化只用选中TRAIN均值方差，不能读旧全量zscore。当前task/预检只操作自己的文本token或CPU来源合同。 |
| 4 encoder与下采样 | E3-a原全trip RQVAE：hidden64、ch_multi[1,2,2,4]、2ResBlocks/级、三次kernel3 stride2；全trip卷积/注意力，不预切互不重叠8点块。编码长度ceil(N/8)；观测prefix作为独立输入，不能从完整trip的codes截取。 |
| 5 token支持与语法 | 每个全trip latent位置一个四整数RQ tuple，三次stride2奇偶bit用于真实N恢复；legacy_answer文本。prefix条件为独立匹配road序列+换行+legacy codes，destination answer=road+EOS两token，失败保留专有状态。原Qwen词表151669+11058=162727。 |
| 6 quantizer/码本 | 4级残差RQ，码本32/64/128/256，各64维，欧氏最近邻、残差相减、straight-through，beta.25/EMA.99。当前全冻结；编码恢复codebook hit统计。模型终态核每epoch准确支持分母，Porto E3-a为298614。 |
| 7 decoder/GPS重建 | 来源decoder接Node2Vec128路线条件，按全trip真实长度/三奇偶bit上采样，输出progress增量和标准化lon/lat位移；selectedTRAIN zscore逆变换并cumsum。当前只加载最终原架构状态和optimizer，不训练或评价GPS。 不使用参考GPS修复。 |
| 8 初始化与冻结 | 源tokenizer按原seed42独立初始化、100epoch2600updates完整10%TRAIN，无旧全量模型warmstart。消费只认证自己的city/variant/manifest/model和passed链；原匹配/静态路网允许SHA复用。当前FP32 CPU加载最终model=epoch100与AdamW状态。 |
| 9 loss及权重 | 本工序无训练更新，当前loss不适用。源RQ目标为progress MSE+两维标准化位移MSE及四级累计量化MSE均值+beta.25 commitment，原协议不改变。未来SFT为一个update全部answer+EOS位置CE之和/实际监督token总数；非micro均值，无额外一致性/重建/蒸馏项。本次没有SFT loss结果。 |
| 10 同时变化/对照 | 当前工序不新增模型结构或目标。E3-a与E3-b/c同时改变卷积/注意力边界、latent支持、语法、decoder边界与padding；不能归因为单独8点切分。同epoch/固定cap不保证实际token/compute公平；E3-a未被认定赢家。 |
| 11 超参与实际账目 | 来源100epoch、batch512×4有效2048/micro≤64，FP32参数/BF16训练，AdamW lr1e-4→1e-5cos、10epoch warmup1e-6、betas.9/.999 eps1e-8 wd.01无clip。当前CPU1/空CUDA/sharedslot。编码2048分片/尾；Ch26+2片尾453/557，Po26+2片尾177/374。task1024/尾，Ch51+3片尾453/557，未截断。 actual_budget_matched=false，GPU训练时间不适用于本CPU工序。 |
| 12 对齐/评价/局限 | 100checkpoint SHA/metadata/coverage、100epoch2600updates、每epoch298614RQ supports、final=epoch100；615参数FP32 CPU加载、613AdamW槽/2无槽、LR通过，worker核238源/产物。此次另核4显式checker源码current/producerGit一致，不声称完整闭包只有4。前99checkpoint仅SHA/metadata、CUDA RNG格式，native-cache训练历史未单独pin，无resume或质量。 独立编码消费只重放ID/原GPS指纹/route/support/grammar/统计/Git/SHA；任务终态重建原Qwen text/token/边界/ID/统计，不重跑encoder/RQ/FMM/logits。模型终态前99checkpoint仅SHA/metadata、最终tensor/optimizer核对、CUDA RNG字节格式，native-cache训练时历史未单独pin；无resume。无VAL质量或正式假设结论。 |

### Porto E3-a native真实编码

05:25:23.186249+08原CPU队列自动worker启动；真实uv2394336/python2394339、父1578424/2394336、startticks1128020982/1128020985，ROOTcwd/实际--output/空CUDA/OMP MKL OPENBLAS1已核。固定TRAIN51377/VAL2422、own passed100epoch10%E3-a，CPU1 FP32batch1全原点重新encoder/RQ forward，2048+尾177/374；full_native仅视图名仍10%。记录时仍running，无完成receipt或独立消费。

ID `stage2_porto_e3a_pilot10_full_native_encoding_seed42_attempt1`；status `running`；Git `5ed4629ec417a4d3e233edb38383efeaad3f0613`；seed42；started `2026-11-14T21:25:23.186249+00:00`；finished `尚未结束`；elapsed `尚未完成`秒。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3a_pilot10_full_native_encoding_seed42_attempt1/run.json`；recordSHA `47e9e7d15da2bd52b4494310fbc2253282c6a5d7cfc34f3117ec66fe530c56f7`（running为快照SHA）；exit0/实际producer退出receiptSHA `尚无`；34源码current/producerGit一致。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage2_pilot10_encode_run --city porto --variant E3-a --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3a_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --view full_native --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3a_pilot10_full_native_encoding_seed42_attempt1
```

| 项 | 具体方法与差异 |
| --- | --- |
| 1 样本单位与隔离 | Porto冻结TRAIN/VAL内seed42固定整trip floor(N/10)，TRAIN51377/VAL2422；所有变体/任务/视图共用同城ID，原用户隔离，保留每trip原点；TEST封存。 |
| 2 视图构造与对齐 | native使用完整原trip原序列；prefix80先选trip再取原点[0:floor(4N/5)]，重新全prefix forward；独立prefix matching只按SHA复用，Ch TRAIN42失败保留。当前Porto native原点全保留。 |
| 3 特征/单位/统计 | Porto固定MBR lon[-8.69,-8.55] lat[41.13,41.19]。来源encoder输入MBR归一化lon/lat和真实长度；时间单位秒，GPS逆归一化只用选中TRAIN均值方差，不能读旧全量zscore。当前task/预检只操作自己的文本token或CPU来源合同。 |
| 4 encoder与下采样 | E3-a原全trip RQVAE：hidden64、ch_multi[1,2,2,4]、2ResBlocks/级、三次kernel3 stride2；全trip卷积/注意力，不预切互不重叠8点块。编码长度ceil(N/8)；观测prefix作为独立输入，不能从完整trip的codes截取。 |
| 5 token支持与语法 | 每个全trip latent位置一个四整数RQ tuple，三次stride2奇偶bit用于真实N恢复；legacy_answer文本。prefix条件为独立匹配road序列+换行+legacy codes，destination answer=road+EOS两token，失败保留专有状态。原Qwen词表151669+11058=162727。 |
| 6 quantizer/码本 | 4级残差RQ，码本32/64/128/256，各64维，欧氏最近邻、残差相减、straight-through，beta.25/EMA.99。当前全冻结；编码恢复codebook hit统计。模型终态核每epoch准确支持分母，Porto E3-a为298614。 |
| 7 decoder/GPS重建 | 来源decoder接Node2Vec128路线条件，按全trip真实长度/三奇偶bit上采样，输出progress增量和标准化lon/lat位移；selectedTRAIN zscore逆变换并cumsum。当前编码只执行encoder/RQ，task/预检不运行GPS decoder或LLM生成。 不使用参考GPS修复。 |
| 8 初始化与冻结 | 源tokenizer按原seed42独立初始化、100epoch2600updates完整10%TRAIN，无旧全量模型warmstart。消费只认证自己的city/variant/manifest/model和passed链；原匹配/静态路网允许SHA复用。当前冻结CPU1 FP32 batch1重新编码。 |
| 9 loss及权重 | 本工序无训练更新，当前loss不适用。源RQ目标为progress MSE+两维标准化位移MSE及四级累计量化MSE均值+beta.25 commitment，原协议不改变。未来SFT为一个update全部answer+EOS位置CE之和/实际监督token总数；非micro均值，无额外一致性/重建/蒸馏项。本次没有SFT loss结果。 |
| 10 同时变化/对照 | 当前工序不新增模型结构或目标。E3-a与E3-b/c同时改变卷积/注意力边界、latent支持、语法、decoder边界与padding；不能归因为单独8点切分。同epoch/固定cap不保证实际token/compute公平；E3-a未被认定赢家。 |
| 11 超参与实际账目 | 来源100epoch、batch512×4有效2048/micro≤64，FP32参数/BF16训练，AdamW lr1e-4→1e-5cos、10epoch warmup1e-6、betas.9/.999 eps1e-8 wd.01无clip。当前CPU1/空CUDA/sharedslot。编码2048分片/尾；Ch26+2片尾453/557，Po26+2片尾177/374。task1024/尾，Ch51+3片尾453/557，未截断。 actual_budget_matched=false，GPU训练时间不适用于本CPU工序。 |
| 12 对齐/评价/局限 | 05:25:23.186249+08原CPU队列自动worker启动；真实uv2394336/python2394339、父1578424/2394336、startticks1128020982/1128020985，ROOTcwd/实际--output/空CUDA/OMP MKL OPENBLAS1已核。固定TRAIN51377/VAL2422、own passed100epoch10%E3-a，CPU1 FP32batch1全原点重新encoder/RQ forward，2048+尾177/374；full_native仅视图名仍10%。记录时仍running，无完成receipt或独立消费。 独立编码消费只重放ID/原GPS指纹/route/support/grammar/统计/Git/SHA；任务终态重建原Qwen text/token/边界/ID/统计，不重跑encoder/RQ/FMM/logits。模型终态前99checkpoint仅SHA/metadata、最终tensor/optimizer核对、CUDA RNG字节格式，native-cache训练时历史未单独pin；无resume。无VAL质量或正式假设结论。 |


Notion原方案/执行页/E3-a/Chengdu prefix编码完成卡及6新增实际工序卡同步。分页18组+97运行=115唯一ID，has_more=false；{'已完成': 90, '失败': 5, '已取消': 1, '运行中': 1}；工程94，pilot10运行74。本轮无源码改动/人工实验派发/新queue，诊断未执行，TEST封存。
