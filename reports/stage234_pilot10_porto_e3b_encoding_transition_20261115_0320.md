### Porto E3-b 10%编码与消费完成，原CPU自动交接任务语料

<date start="2026-11-15" start-time="03:20" time-zone="Asia/Shanghai" />

full_native编码 started 2026-11-14T18:41:25.547829+00:00，status completed，finished 2026-11-14T19:12:21.191391+00:00，elapsed 1855.6440299805254秒。固定TRAIN51377/VAL2422全部encoded，missing_match_input=0；原点2211241/101905，RQ tuples1299317/59792；28JSONL片26/2、尾177/374全部SHA另实核。full_native仅视图名，仍10%。 34源码current/producerGit一致。exit0成功receipt及真实producer退出已核。

full_native编码独立终态 started 2026-11-14T19:12:41.847681+00:00，status passed，finished 2026-11-14T19:16:50.832734+00:00，elapsed 248.98785891756415秒。全部53799条canonical ID/原GPS指纹/route/点数/时间/块支持/失败/grammar/码本统计及来源SHA核验；非encoder/RQ/FMM独立数值重放，不是LLM质量。 35源码current/producerGit一致。exit0成功receipt及真实producer退出已核。

given_route任务语料 started 2026-11-14T19:17:19.888747+00:00，status running，finished 尚未完成，elapsed 未完成秒。原CPU队列自动接管；固定TRAIN51377/VAL2422，公开route desc不读旧answer、自己的10%codes目标，原Qwen tokenizer、1024+尾177/374。真实uv2291521/python2291524、ROOTcwd/父/startticks/实际--output/空CUDA/OMP MKL OPENBLAS1核验。未完成、无任务独立终态；无1.7B权重/forward/optimizer。 41源码current/producerGit一致。当前无完成receipt。

六tokenizer全100epoch2600updates完成退出；原tokenizercontroller6launch正常退出，CPU恢复队列42launch41成功receipt仍活，原SFT下游失败退出1/0，14/70/89pin相等。8/8GPU空闲，但sharedCPUslot已被任务占用。microtrace新ID已登记未执行，52pin/reviewSHA与原stop未改；不抢占或重复派发。rootcause/release_gate=false；没有完整两轮SFT/VALraw/LLM/GPS质量，TEST封存。

### Porto E3-b｜10% full_native编码 seed42 attempt1

full_native编码 started 2026-11-14T18:41:25.547829+00:00，status completed，finished 2026-11-14T19:12:21.191391+00:00，elapsed 1855.6440299805254秒。固定TRAIN51377/VAL2422全部encoded，missing_match_input=0；原点2211241/101905，RQ tuples1299317/59792；28JSONL片26/2、尾177/374全部SHA另实核。full_native仅视图名，仍10%。 34源码current/producerGit一致。exit0成功receipt及真实producer退出已核。

ID `stage2_porto_e3b_pilot10_full_native_encoding_seed42_attempt1`；producerGit `a07897c0d2da08ed90bcbef6592280b76c8859d7`；output `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3b_pilot10_full_native_encoding_seed42_attempt1/run.json`；recordSHA `bc0509571eab976619389e2ea55ac5e57471fc9757cf555cb7a36d6ce7c80281`；exit0 receiptSHA `e3aad4eac70f062fb65c6ed835e242169e3a5a289017e1f58f95104bdfac222e`（running仅快照）。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage2_pilot10_encode_run --city porto --variant E3-b --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3b_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --view full_native --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3b_pilot10_full_native_encoding_seed42_attempt1
```

| 项 | 具体方法和来源差异 |
| --- | --- |
| 1 样本单位 | Porto同城seed42固定10%整trip，TRAIN51377/VAL2422，共53799ID；TRAIN/VAL原用户隔离，TEST封存；原单trip点数不缩。 |
| 2 视图/对齐 | own E3-b native全部原点/时间顺序/road occurrence；固定canonical ID，旧匹配与静态路网按SHA复用，不引入多视图训练。full\_native仅视图名。 |
| 3 特征/单位 | 来源encoder使用原城市固定MBR归一化lon/lat、有效长度及观测块ID；Node2Vec128维路线条件供原decoder，时间秒用于support，拟合zscore仅来自选中TRAIN。 |
| 4 encoder/downsampling | hidden64、ch\_multi\[1,2,2,4\]、2ResBlocks/级、3次kernel3 stride2；road occurrence切≤8原点块且尾保留；块内conv/双向注意力、同trip key\_block≤query\_block块间因果，非空块masked pool。 |
| 5 token支持 | 每非空块一个4级RQ tuple；空road保留empty语法。点0 incoming interval0，后点拥有前一时间区间；dur固定expm1(linspace(0,log1p3600,17))。编码2048分片，TRAIN26片尾177、VAL2片尾374。 |
| 6 quantizer | 64维四级RQ32/64/128/256，欧氏argmin、残差相减、straight-through，beta.25/EMA.99；本次模型全冻结，编码恢复codebook\_hit，无新增学习。 |
| 7 decoder/GPS | 模型终态真实CPU原架构状态核验；本次编码不解码GPS。来源块decoder按真实n奇偶上采样/短块padding并合回trip，progress增量+dxdy度的selectedTRAIN zscore逆变换/cumsum；非LLM生成。 |
| 8 初始化/冻结 | 自己freshseed42的100epoch2600update 10%模型，拒绝旧全量权重/codes；终态通过及producer退出后编码CPU1 FP32batch1全冻结重新forward。 |
| 9 原训练loss | 来源L=mean\_points(progress\_delta误差²)+mean\_points\_dims(zscore(dxdy)误差²)+(1/4)Σ\[MSE(sg(z),累计q)+.25MSE(z,sg(累计q))\]；重建按原点均值、RQ按非空块均值，再logical rank均值。本工序不训练、不计算新质量loss。 |
| 10 同时变化 | a→b同时改变卷积/注意力边界、token支持和decoder边界/padding，不归因为单一切分。无新辅助loss或蒸馏；此处仅来源工程/编码。 |
| 11 参数/预算 | 来源100epoch、512×4有效2048/micro≤64、FP32参数BF16autocast，AdamW1e-4→1e-5cos、10epochwarmup1e-6、betas.9/.999 eps1e-8 wd.01无clip。当前CPU1空CUDA/sharedCPUslot，无1.7B forward/optimizer；同epoch不等实际token/compute公平。 |
| 12 验证/局限 | 模型终态100checkpoint SHA/metadata/coverage、final=epoch100、FP32最终参数/完整optimizer槽/LR/RNG格式；前99仅SHA/metadata，CUDA RNG非恢复，nativecache历史未单独pin。编码完成后另需独立GPS指纹/ID/grammar/统计消费；无独立训练/encoder/RQ/FMM数值重放、resume、VAL质量或正式结论。 |



### Porto E3-b｜10% full_native编码独立终态 seed42 attempt1

full_native编码独立终态 started 2026-11-14T19:12:41.847681+00:00，status passed，finished 2026-11-14T19:16:50.832734+00:00，elapsed 248.98785891756415秒。全部53799条canonical ID/原GPS指纹/route/点数/时间/块支持/失败/grammar/码本统计及来源SHA核验；非encoder/RQ/FMM独立数值重放，不是LLM质量。 35源码current/producerGit一致。exit0成功receipt及真实producer退出已核。

ID `stage2_porto_e3b_pilot10_full_native_encoding_terminal_seed42_attempt1`；producerGit `eadba1e108a51f93730f23131cab1e68349f9058`；output `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3b_pilot10_full_native_encoding_terminal_seed42_attempt1.json`；recordSHA `507f4c17314bb0ea634614349bcf8667249e0462d3d6542d0b298e9303136f48`；exit0 receiptSHA `8663f6e95bb4d001c0a7343e27aafa0f3212e3af50f8dcf76ae383c17795fcd7`（running仅快照）。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage2_pilot10_encoded_source --city porto --variant E3-b --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3b_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --view full_native --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3b_pilot10_full_native_encoding_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3b_pilot10_full_native_encoding_terminal_seed42_attempt1.json
```

| 项 | 具体方法和来源差异 |
| --- | --- |
| 1 样本单位 | Porto同城seed42固定10%整trip，TRAIN51377/VAL2422，共53799ID；TRAIN/VAL原用户隔离，TEST封存；原单trip点数不缩。 |
| 2 视图/对齐 | own E3-b native全部原点/时间顺序/road occurrence；固定canonical ID，旧匹配与静态路网按SHA复用，不引入多视图训练。full\_native仅视图名。 |
| 3 特征/单位 | 来源encoder使用原城市固定MBR归一化lon/lat、有效长度及观测块ID；Node2Vec128维路线条件供原decoder，时间秒用于support，拟合zscore仅来自选中TRAIN。 |
| 4 encoder/downsampling | hidden64、ch\_multi\[1,2,2,4\]、2ResBlocks/级、3次kernel3 stride2；road occurrence切≤8原点块且尾保留；块内conv/双向注意力、同trip key\_block≤query\_block块间因果，非空块masked pool。 |
| 5 token支持 | 每非空块一个4级RQ tuple；空road保留empty语法。点0 incoming interval0，后点拥有前一时间区间；dur固定expm1(linspace(0,log1p3600,17))。编码2048分片，TRAIN26片尾177、VAL2片尾374。 |
| 6 quantizer | 64维四级RQ32/64/128/256，欧氏argmin、残差相减、straight-through，beta.25/EMA.99；本工序从原选中GPS独立核对已完成编码的码本命中统计，不重跑encoder/RQ。 |
| 7 decoder/GPS | 模型终态真实CPU原架构状态核验；本次编码不解码GPS。来源块decoder按真实n奇偶上采样/短块padding并合回trip，progress增量+dxdy度的selectedTRAIN zscore逆变换/cumsum；非LLM生成。 |
| 8 初始化/冻结 | 自己freshseed42的100epoch2600update 10%模型，拒绝旧全量权重/codes；本工序消费已完成并退出的编码；不重新forward，编码当时为CPU1 FP32batch1全冻结。 |
| 9 原训练loss | 来源L=mean\_points(progress\_delta误差²)+mean\_points\_dims(zscore(dxdy)误差²)+(1/4)Σ\[MSE(sg(z),累计q)+.25MSE(z,sg(累计q))\]；重建按原点均值、RQ按非空块均值，再logical rank均值。本工序不训练、不计算新质量loss。 |
| 10 同时变化 | a→b同时改变卷积/注意力边界、token支持和decoder边界/padding，不归因为单一切分。无新辅助loss或蒸馏；此处仅来源工程/编码。 |
| 11 参数/预算 | 来源100epoch、512×4有效2048/micro≤64、FP32参数BF16autocast，AdamW1e-4→1e-5cos、10epochwarmup1e-6、betas.9/.999 eps1e-8 wd.01无clip。当前CPU1空CUDA/sharedCPUslot，无1.7B forward/optimizer；同epoch不等实际token/compute公平。 |
| 12 验证/局限 | 模型终态100checkpoint SHA/metadata/coverage、final=epoch100、FP32最终参数/完整optimizer槽/LR/RNG格式；前99仅SHA/metadata，CUDA RNG非恢复，nativecache历史未单独pin。本工序已完成全53799行独立GPS指纹/ID/grammar/统计消费；无独立训练/encoder/RQ/FMM数值重放、resume、VAL质量或正式结论。 |



### Porto E3-b｜10% given_route任务语料 seed42 attempt1

given_route任务语料 started 2026-11-14T19:17:19.888747+00:00，status running，finished 尚未完成，elapsed 未完成秒。原CPU队列自动接管；固定TRAIN51377/VAL2422，公开route desc不读旧answer、自己的10%codes目标，原Qwen tokenizer、1024+尾177/374。真实uv2291521/python2291524、ROOTcwd/父/startticks/实际--output/空CUDA/OMP MKL OPENBLAS1核验。未完成、无任务独立终态；无1.7B权重/forward/optimizer。 41源码current/producerGit一致。当前无完成receipt。

ID `stage2_porto_e3b_pilot10_given_route_corpus_seed42_attempt1`；producerGit `eadba1e108a51f93730f23131cab1e68349f9058`；output `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3b_pilot10_given_route_corpus_seed42_attempt1/run.json`；recordSHA `354fff9d875a7b45f01ce48546adcc99df67b24d93ba0dba4ca80d6a5657a1c2`；exit0 receiptSHA `None`（running仅快照）。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage2_pilot10_task_corpus --city porto --variant E3-b --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3b_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3b_pilot10_full_native_encoding_seed42_attempt1 --task given_route --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3b_pilot10_given_route_corpus_seed42_attempt1
```

| 项 | 本次given_route语料构建的具体方法与差异 |
|---|---|
| 1 样本单位/分母 | 同城seed42固定10%整trip TRAIN51377/VAL2422，canonical顺序；先选trip再构建native视图，原GPS点数不缩，原用户隔离，TEST封存。 |
| 2 视图/对齐 | 消费自己的E3-b全点native编码与passed编码独立终态；每行traj_id对齐共享population，1024行一parquet，预期51/3片、尾177/374，失败保留。 |
| 3 输入/单位 | given_route只读既有公开route desc作为prompt，绝不读取旧answer；本次目标由自己10%codes语法重建，原Qwen tokenizer得到input/labels/answer+EOS边界，无截断。 |
| 4 Encoder/downsampling | 来源E3-b各road occurrence切≤8原点块/尾保留，conv hidden64/channels[1,2,2,4]/2ResBlock每级/3层stride2，块间因果注意与块内双向，每非空块一tuple。此工序不再forward RQ。 |
| 5 Token support | 自己编码的road/stride/n/dur/四级RQ文本目标；共享词表逐token与邻接原子性认证，prompt与answer边界保持因果对齐；不使用全量codes。 |
| 6 Quantizer/codebooks | 来源4层RQ32/64/128/256×64、beta.25/EMA.99，已冻结；语料只消费codes，不更新量化器，不独立重放RQ/FMM数值。 |
| 7 Decoder/GPS语义 | 无GPS解码/参考修复/目的地坐标读取；来源decoder按真实N parity/selectedTRAIN zscore逆变换，当前只构建语言监督文本，无LLM输出质量。 |
| 8 初始化/冻结 | 来源自己的freshseed42、100epoch2600updates10% E3-b及passedCPU模型终态/编码终态。仅加载原Qwen tokenizer，不加载1.7B权重、不做LoRA或optimizer更新。 |
| 9 Loss/权重 | 本工序无训练loss；记录目标token/context分母供后续SFT。来源训练是point-mean progress²+normalized dxdy²与四级平均RQ损失，非本工序新目标变更。 |
| 10 超参数/预算 | CPU1/空CUDA/sharedCPUslot、canonical1024+尾。来源100epoch有效batch2048/micro≤64、FP32/BF16、原AdamW/cosine。此处无训练步数，actual_budget_matched=false，不能以目标长度视作算力公平。 |
| 11 评价/放行 | 完整人口/词表/语法/文本token边界/来源Git/SHA与独立任务终态逐行重建+exit0receipt后，才可做其CPU预检；当前未completed，尚无token统计或SFT放行。 |
| 12 同时变化/局限 | 此为真实10%语料工程，不是RQ/FMM/LLM独立数值重放或生成质量。旧nativecache历史未pin限制保留；原SFT失败/rootcause未定/release_gate=false，无resume，TEST保持封存。 |


Notion原方案/执行页/E3-b/原编码完成卡与新增编码消费、任务语料卡同步。分页18组+82运行=100唯一ID，has_more=false；{'已完成': 75, '失败': 5, '已取消': 1, '运行中': 1}；工程79，pilot10运行59。本轮无源码改动/人工实验派发/新queue，诊断未执行，TEST封存。
