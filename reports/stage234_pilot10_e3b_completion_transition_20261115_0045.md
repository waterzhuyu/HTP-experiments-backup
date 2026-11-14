### 六个10% tokenizer训练全部完成，CPU链继续

<date start="2026-11-15" start-time="00:44" time-zone="Asia/Shanghai" /> 实查两城E3-b各100epoch/2600updates完成，8个历史uv/python/loader PID全部退出；100epoch逐行完整TRAIN51653/51377覆盖与epoch100 checkpoint SHA通过（SHAonly）。Ch末TRAIN loss1.3859474086560881、Po1.2034904620108695仅诊断；GPUh3.864996001381013/3.8207088777531557。两城E3-a/b/c六模型训练完成，不代表阶段二选择或生成质量完成。

Ch E3-a given_route任务终态passed472.783949秒，全54258行原Qwen text/token/ID/边界/统计重建通过。原CPU随后优先接管新完成Ch E3-b：模型终态passed105.129047秒、1075831RQ支持/epoch、615参数613AdamW槽/238文件；00:43已启动自己的native编码，CPU1 FP32 batch1，TRAIN51653/VAL2605全部原点。Ch E3-a预检和Porto E3-a/b终态仍待原队列，不能人工重复。

CPU recovery attempt2活29launch28成功receipt，实际唯一worker是Ch E3-b编码；tokenizercontroller6launch正常退出，原SFTdownstream失败退出1/0；14/70/89源码pin相同。GPU0/4/5/6/7空闲，sharedCPUslot被编码持有，不绕过旧CPU兼容约束启动E5或重跑诊断。原独立GPU诊断已完成replay_difference、根因未定，release_gate=false；两轮SFT/VALraw/LLM/GPS质量仍0、TEST封存。


### 两城E3-b 10%模型完成补记

Chengdu E3-b固定10% tokenizer完成100epoch/2600updates，原uv/python/两个loader均已真实退出；100行epoch日志逐行核每epoch完整51653trip。elapsed13944.259140312672秒、GPU13913.985604971647秒/3.864996001381013GPUh。末TRAIN loss1.3859474086560881、reconstruction1.3762306953364931、RQ0.009716713850715162仅训练诊断，不是VAL/重构质量结论；同epoch非实际token/compute公平。16源码current/producerGit一致。finalmodel SHA ef35603534c91ff94f5f4ec3429149b3523c6c99d0de638be4fd8c674dbf98a0；epoch100 training.pt SHA 05b5e8a20a025f44db17afbfc62f6cd12ce668c243b8f645ca7e639b1000c476 passed（本次SHAonly无tensorreload/resume）。run没有finished_utc，完成和退出在00:44实查确认，不把观测时刻当精确训练结束时刻。

ID `stage2_chengdu_e3b_pilot10_tokenizer_seed42_attempt1`；Git `93dc0558e0557ca025893e7861c851a125052a0b`；输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3b_pilot10_tokenizer_seed42_attempt1`；run SHA `cbf80185b772ac6ee95c491f8b01aae87accafe07a6939aaf0ed5d86fc41fbbb`；epochs.jsonl SHA `b0c33ddbd7ed263194c1a0e3d35b363c964199cb11e700dea07f3e349f8420c9`。单seed42独立初始化，TRAIN51653/VAL2605同城固定population、先整trip抽样再native全原点，TEST封存。

```sh
u v ' ' r u n ' ' - - f r o z e n ' ' p y t h o n ' ' - m ' ' h t p _ r e p r o d u c t i o n . s t a g e 2 _ p i l o t 1 0 _ t r a i n ' ' - - c i t y ' ' c h e n g d u ' ' - - v a r i a n t ' ' E 3 - b ' ' - - m a n i f e s t ' ' / w o r k s p a c e / g u o z u y u / H T P - f u l l - r e p r o d u c t i o n - 2 0 2 6 1 1 1 3 / a r t i f a c t s / p i l o t 1 0 / s t a g e 2 3 4 _ c h e n g d u _ p i l o t 1 0 _ p o p u l a t i o n _ s e e d 4 2 _ a t t e m p t 1 ' ' - - g p u ' ' 4 ' ' - - o u t p u t ' ' / w o r k s p a c e / g u o z u y u / H T P - f u l l - r e p r o d u c t i o n - 2 0 2 6 1 1 1 3 / a r t i f a c t s / r u n s / c h e n g d u / s t a g e 2 _ c h e n g d u _ e 3 b _ p i l o t 1 0 _ t o k e n i z e r _ s e e d 4 2 _ a t t e m p t 1
```

| 方法项 | 本运行的具体实现/差异 |
| --- | --- |
| 样本单元 | 同城固定10%完整trip；每epoch全部选中TRAIN恰好一次，尾批保留 |
| 视图与对齐 | native全部原点/时间/road occurrence，不插值或重排；无多视图训练；旧匹配/static来源带SHA |
| 特征/单位 | 原城市固定MBR归一化lon/lat；road Node2Vec128维；时间秒用于规则，非新encoder特征 |
| Encoder/downsampling | 原hidden64、channels\[1,2,2,4\]、2ResBlocks/级、3次kernel3 stride2。a全trip全局注意力/卷积；b块内卷积，同trip key\_block≤query\_block块间因果，块内双向 |
| Token支持 | a全trip ceil(N/8) latent、全局感受野；b每road occurrence拆≤8原点块，尾块保留，每非空块1tuple；空road仍保留语法内容 |
| Quantizer | 原4层残差RQ、\[32,64,128,256\]×64维、欧氏argmin、残差相减、straight-through、beta=.25、EMA=.99 |
| Decoder/GPS语义 | a原整体序列decoder；b原权重块内decoder、真实n确定奇偶上采样并修复短块padding，按trip索引合回。完整给定路线仅供decoder；全route progress增量+经纬差度，selectedTRAIN z-score，跨块cumsum；此处真实n重构不是LLM生成 |
| 初始化/冻结 | 每组seed42独立原RQVAE构造+静态Node2Vec；全部原网络训练；无旧全量或工程模型warmstart |
| 重构/RQ loss | L=mean\_points(progress\_delta误差²)+mean\_points\_dims(zscore(dxdy)误差²)+(1/4)Σj\[MSE(sg(z),累计qj)+.25MSE(z,sg(累计qj))\]；原点均值重构，a有效latent/b非空块均值RQ，再有效logical rank等均值 |
| 新增loss/同时变化 | 无辅助loss/蒸馏。a→b同时改变卷积边界、注意力因果、token支持、decoder边界与padding；不得归因为单一切分变量 |
| 超参数/预算 | 100epochs、512×4=有效2048、micro≤64并受原点/attention容量约束；100×26=2600更新预算。FP32参数/BF16 autocast；AdamW lr1e-4→1e-5 cosine、10epoch warmup1e-6、betas.9/.999、eps1e-8、wd.01；无clip |
| 评价/接受标准 | 这里只训练诊断；每epoch完整ID与RQ支持分母、checkpoint SHA。自有100epoch完成+真实退出+CPU来源终态后才编码。VAL任务/HTP8与目的地尚待；同epoch不代表实际token/compute匹配；无正式假设结论 |




自己的100epoch模型终态由原CPU队列接管：Ch已passed，Po仍待原队列；无人工重复派发/自动重试，旧SFT工程和原downstream仍failed/stopped，release_gate=false。

### 两城E3-b 10%模型完成补记

Porto E3-b固定10% tokenizer完成100epoch/2600updates，原uv/python/两个loader均已真实退出；100行epoch日志逐行核每epoch完整51377trip。elapsed13781.181130867451秒、GPU13754.551959911361秒/3.8207088777531557GPUh。末TRAIN loss1.2034904620108695、reconstruction1.1202738082538142、RQ0.08321665540885372仅训练诊断，不是VAL/重构质量结论；同epoch非实际token/compute公平。16源码current/producerGit一致。finalmodel SHA 647e0c9fb6e8f16af729966713ca49a01cd0ea653d282e881beb4f7a460292df；epoch100 training.pt SHA 5b537f15a46071181c21f178f12fdee6a06af12f0fe565fd13d44e8418c7373d passed（本次SHAonly无tensorreload/resume）。run没有finished_utc，完成和退出在00:44实查确认，不把观测时刻当精确训练结束时刻。

ID `stage2_porto_e3b_pilot10_tokenizer_seed42_attempt1`；Git `93dc0558e0557ca025893e7861c851a125052a0b`；输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3b_pilot10_tokenizer_seed42_attempt1`；run SHA `6102c5f1c627fb1ad1e82800264ec09bb6ba51d461fc1d61357fa2ae569c1b15`；epochs.jsonl SHA `8346d55ffec1dbf82f02ac06347c8bfe2e3549f2092334ef476cc5462d6ffc88`。单seed42独立初始化，TRAIN51377/VAL2422同城固定population、先整trip抽样再native全原点，TEST封存。

```sh
u v ' ' r u n ' ' - - f r o z e n ' ' p y t h o n ' ' - m ' ' h t p _ r e p r o d u c t i o n . s t a g e 2 _ p i l o t 1 0 _ t r a i n ' ' - - c i t y ' ' p o r t o ' ' - - v a r i a n t ' ' E 3 - b ' ' - - m a n i f e s t ' ' / w o r k s p a c e / g u o z u y u / H T P - f u l l - r e p r o d u c t i o n - 2 0 2 6 1 1 1 3 / a r t i f a c t s / p i l o t 1 0 / s t a g e 2 3 4 _ p o r t o _ p i l o t 1 0 _ p o p u l a t i o n _ s e e d 4 2 _ a t t e m p t 1 ' ' - - g p u ' ' 5 ' ' - - o u t p u t ' ' / w o r k s p a c e / g u o z u y u / H T P - f u l l - r e p r o d u c t i o n - 2 0 2 6 1 1 1 3 / a r t i f a c t s / r u n s / p o r t o / s t a g e 2 _ p o r t o _ e 3 b _ p i l o t 1 0 _ t o k e n i z e r _ s e e d 4 2 _ a t t e m p t 1
```

| 方法项 | 本运行的具体实现/差异 |
| --- | --- |
| 样本单元 | 同城固定10%完整trip；每epoch全部选中TRAIN恰好一次，尾批保留 |
| 视图与对齐 | native全部原点/时间/road occurrence，不插值或重排；无多视图训练；旧匹配/static来源带SHA |
| 特征/单位 | 原城市固定MBR归一化lon/lat；road Node2Vec128维；时间秒用于规则，非新encoder特征 |
| Encoder/downsampling | 原hidden64、channels\[1,2,2,4\]、2ResBlocks/级、3次kernel3 stride2。a全trip全局注意力/卷积；b块内卷积，同trip key\_block≤query\_block块间因果，块内双向 |
| Token支持 | a全trip ceil(N/8) latent、全局感受野；b每road occurrence拆≤8原点块，尾块保留，每非空块1tuple；空road仍保留语法内容 |
| Quantizer | 原4层残差RQ、\[32,64,128,256\]×64维、欧氏argmin、残差相减、straight-through、beta=.25、EMA=.99 |
| Decoder/GPS语义 | a原整体序列decoder；b原权重块内decoder、真实n确定奇偶上采样并修复短块padding，按trip索引合回。完整给定路线仅供decoder；全route progress增量+经纬差度，selectedTRAIN z-score，跨块cumsum；此处真实n重构不是LLM生成 |
| 初始化/冻结 | 每组seed42独立原RQVAE构造+静态Node2Vec；全部原网络训练；无旧全量或工程模型warmstart |
| 重构/RQ loss | L=mean\_points(progress\_delta误差²)+mean\_points\_dims(zscore(dxdy)误差²)+(1/4)Σj\[MSE(sg(z),累计qj)+.25MSE(z,sg(累计qj))\]；原点均值重构，a有效latent/b非空块均值RQ，再有效logical rank等均值 |
| 新增loss/同时变化 | 无辅助loss/蒸馏。a→b同时改变卷积边界、注意力因果、token支持、decoder边界与padding；不得归因为单一切分变量 |
| 超参数/预算 | 100epochs、512×4=有效2048、micro≤64并受原点/attention容量约束；100×26=2600更新预算。FP32参数/BF16 autocast；AdamW lr1e-4→1e-5 cosine、10epoch warmup1e-6、betas.9/.999、eps1e-8、wd.01；无clip |
| 评价/接受标准 | 这里只训练诊断；每epoch完整ID与RQ支持分母、checkpoint SHA。自有100epoch完成+真实退出+CPU来源终态后才编码。VAL任务/HTP8与目的地尚待；同epoch不代表实际token/compute匹配；无正式假设结论 |




自己的100epoch模型终态由原CPU队列接管：Ch已passed，Po仍待原队列；无人工重复派发/自动重试，旧SFT工程和原downstream仍failed/stopped，release_gate=false。

### 任务独立终态完成

Ch E3-a given_route任务终态于00:40:23.664193+08 passed，472.7839491441846秒并真实退出。固定TRAIN51653/VAL2605全54258条原Qwen prompt/answer/text/token/边界/ID/统计重建通过，43源码current/producerGit相同；不是encoder/RQ/FMM数值重放或LLM质量。原CPU随后优先接管新完成的Ch E3-b模型链；Ch E3-a预检仍未派发，不能手动重复。

Git `a88b3f3249d95180c888d37359e505c9c742fd7e`；terminal SHA `eaed96cb5cd14125e7e3212002d5dc674a82e4046dc1d31a0a1b5e78075b74ea`；exit0且真实argv消失receipt SHA `6069fed94c98db4ccf5023b1c63ede44473ee5ae233ac30f00d34350c1a7cc91`。输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3a_pilot10_given_route_corpus_terminal_seed42_attempt1.json`。此前12项方法/命令不变，原SFT暂停状态不变。

### 10% tokenizer CPU终态完成

原CPU自动于00:40:38.856500—00:42:23.985127+08完成模型终态，passed105.1290469225496秒并真实退出。100checkpoint SHA/metadata/coverage、100epoch2600updates及每epoch1075831有效RQ支持通过；最终model=epoch100、615FP32参数、613AdamW槽/2无槽、step2600/finite及100epoch LR核验，worker核238来源/产物。本次另核4显式checker源码current/producerGit一致，不是声称完整闭包只有4文件。前99checkpoint仅SHA/metadata，CUDA RNG格式不代表GPU恢复/resume，旧native-cache训练时未单独pin局限保留。

ID `stage2_chengdu_e3b_pilot10_tokenizer_terminal_seed42_attempt1`；producer Git `c0713516c4b73beccc6cfe5f16b8e5cb9a32c5b6`；输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3b_pilot10_tokenizer_terminal_seed42_attempt1.json`；run/terminal SHA `509a21bcf74a7ab11df80dc44069e935e8e4083e92d973f6ba5d671bf24a3a99`；receipt SHA `e0f03ade556d4bbbe8333ca37ee4aa6334c4d514cbdda93fb86c4f634d9acc65`。来源finalmodel SHA `ef35603534c91ff94f5f4ec3429149b3523c6c99d0de638be4fd8c674dbf98a0`，population run SHA `f5b582f4bc7cbc37d77d5787205b9009e6652b5e378acfb9e61cc1b373a08ab6`。

```sh
uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_tokenizer --city chengdu --variant E3-b --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3b_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3b_pilot10_tokenizer_terminal_seed42_attempt1.json
```

以下12项是来源模型的完整定义；本工序仅冻结认证/编码，不再实施训练loss或更新。

| 方法项 | 本运行的具体实现/差异 |
| --- | --- |
| 样本单元 | 同城固定10%完整trip；每epoch全部选中TRAIN恰好一次，尾批保留 |
| 视图与对齐 | native全部原点/时间/road occurrence，不插值或重排；无多视图训练；旧匹配/static来源带SHA |
| 特征/单位 | 原城市固定MBR归一化lon/lat；road Node2Vec128维；时间秒用于规则，非新encoder特征 |
| Encoder/downsampling | 原hidden64、channels\[1,2,2,4\]、2ResBlocks/级、3次kernel3 stride2。a全trip全局注意力/卷积；b块内卷积，同trip key\_block≤query\_block块间因果，块内双向 |
| Token支持 | a全trip ceil(N/8) latent、全局感受野；b每road occurrence拆≤8原点块，尾块保留，每非空块1tuple；空road仍保留语法内容 |
| Quantizer | 原4层残差RQ、\[32,64,128,256\]×64维、欧氏argmin、残差相减、straight-through、beta=.25、EMA=.99 |
| Decoder/GPS语义 | a原整体序列decoder；b原权重块内decoder、真实n确定奇偶上采样并修复短块padding，按trip索引合回。完整给定路线仅供decoder；全route progress增量+经纬差度，selectedTRAIN z-score，跨块cumsum；此处真实n重构不是LLM生成 |
| 初始化/冻结 | 每组seed42独立原RQVAE构造+静态Node2Vec；全部原网络训练；无旧全量或工程模型warmstart |
| 重构/RQ loss | L=mean\_points(progress\_delta误差²)+mean\_points\_dims(zscore(dxdy)误差²)+(1/4)Σj\[MSE(sg(z),累计qj)+.25MSE(z,sg(累计qj))\]；原点均值重构，a有效latent/b非空块均值RQ，再有效logical rank等均值 |
| 新增loss/同时变化 | 无辅助loss/蒸馏。a→b同时改变卷积边界、注意力因果、token支持、decoder边界与padding；不得归因为单一切分变量 |
| 超参数/预算 | 100epochs、512×4=有效2048、micro≤64并受原点/attention容量约束；100×26=2600更新预算。FP32参数/BF16 autocast；AdamW lr1e-4→1e-5 cosine、10epoch warmup1e-6、betas.9/.999、eps1e-8、wd.01；无clip |
| 评价/接受标准 | 这里只训练诊断；每epoch完整ID与RQ支持分母、checkpoint SHA。自有100epoch完成+真实退出+CPU来源终态后才编码。VAL任务/HTP8与目的地尚待；同epoch不代表实际token/compute匹配；无正式假设结论 |




本工序不训练/无optimizer，不执行GPS解码或1.7B forward。编码逐canonical ID保留原route/GPS指纹/点数/时间及tuple；消费阶段将独立重核语法/统计/来源SHA但不重跑encoder/RQ。种子42、单CPU、空CUDA、sharedCPUslot，由原队列receipt自动接续。

### 10% full_native编码启动

原CPU自动00:43:00.062564+08启动编码，00:44实查uv2126857/python2126860、父1578424/2126857、startticks1126326662/1126326664，ROOTcwd/真实--output/空CUDA/OMP MKL OPENBLAS均1；34源码current/producerGit一致。自己的100epoch10%E3-b+passedCPU终态，固定TRAIN51653/VAL2605，native全部原点、CPU1 FP32 batch1全冻结encoder/RQ，2048+尾453/557、失败保留；full_native不是全量。尚无completed/独立消费/receipt。

ID `stage2_chengdu_e3b_pilot10_full_native_encoding_seed42_attempt1`；producer Git `c0713516c4b73beccc6cfe5f16b8e5cb9a32c5b6`；输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3b_pilot10_full_native_encoding_seed42_attempt1/run.json`；run/terminal SHA `531d8ef69d5dd127e14bcac783ed260f9f1c6fe13586d5305ebb7cf3f34ee3f4`（running快照）；receipt SHA `尚无`。来源finalmodel SHA `ef35603534c91ff94f5f4ec3429149b3523c6c99d0de638be4fd8c674dbf98a0`，population run SHA `f5b582f4bc7cbc37d77d5787205b9009e6652b5e378acfb9e61cc1b373a08ab6`。

```sh
uv run --frozen python -m htp_reproduction.stage2_pilot10_encode_run --city chengdu --variant E3-b --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3b_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --view full_native --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3b_pilot10_full_native_encoding_seed42_attempt1
```

以下12项是来源模型的完整定义；本工序仅冻结认证/编码，不再实施训练loss或更新。

| 方法项 | 本运行的具体实现/差异 |
| --- | --- |
| 样本单元 | 同城固定10%完整trip；每epoch全部选中TRAIN恰好一次，尾批保留 |
| 视图与对齐 | native全部原点/时间/road occurrence，不插值或重排；无多视图训练；旧匹配/static来源带SHA |
| 特征/单位 | 原城市固定MBR归一化lon/lat；road Node2Vec128维；时间秒用于规则，非新encoder特征 |
| Encoder/downsampling | 原hidden64、channels\[1,2,2,4\]、2ResBlocks/级、3次kernel3 stride2。a全trip全局注意力/卷积；b块内卷积，同trip key\_block≤query\_block块间因果，块内双向 |
| Token支持 | a全trip ceil(N/8) latent、全局感受野；b每road occurrence拆≤8原点块，尾块保留，每非空块1tuple；空road仍保留语法内容 |
| Quantizer | 原4层残差RQ、\[32,64,128,256\]×64维、欧氏argmin、残差相减、straight-through、beta=.25、EMA=.99 |
| Decoder/GPS语义 | a原整体序列decoder；b原权重块内decoder、真实n确定奇偶上采样并修复短块padding，按trip索引合回。完整给定路线仅供decoder；全route progress增量+经纬差度，selectedTRAIN z-score，跨块cumsum；此处真实n重构不是LLM生成 |
| 初始化/冻结 | 每组seed42独立原RQVAE构造+静态Node2Vec；全部原网络训练；无旧全量或工程模型warmstart |
| 重构/RQ loss | L=mean\_points(progress\_delta误差²)+mean\_points\_dims(zscore(dxdy)误差²)+(1/4)Σj\[MSE(sg(z),累计qj)+.25MSE(z,sg(累计qj))\]；原点均值重构，a有效latent/b非空块均值RQ，再有效logical rank等均值 |
| 新增loss/同时变化 | 无辅助loss/蒸馏。a→b同时改变卷积边界、注意力因果、token支持、decoder边界与padding；不得归因为单一切分变量 |
| 超参数/预算 | 100epochs、512×4=有效2048、micro≤64并受原点/attention容量约束；100×26=2600更新预算。FP32参数/BF16 autocast；AdamW lr1e-4→1e-5 cosine、10epoch warmup1e-6、betas.9/.999、eps1e-8、wd.01；无clip |
| 评价/接受标准 | 这里只训练诊断；每epoch完整ID与RQ支持分母、checkpoint SHA。自有100epoch完成+真实退出+CPU来源终态后才编码。VAL任务/HTP8与目的地尚待；同epoch不代表实际token/compute匹配；无正式假设结论 |




本工序不训练/无optimizer，不执行GPS解码或1.7B forward。编码逐canonical ID保留原route/GPS指纹/点数/时间及tuple；消费阶段将独立重核语法/统计/来源SHA但不重跑encoder/RQ。种子42、单CPU、空CUDA、sharedCPUslot，由原队列receipt自动接续。

Notion原方案/执行页/E3a/E3b组、两城E3b完成卡与ChE3a任务终态卡及2新实际CPU工序卡已同步；分页18组69运行=87唯一ID，has_more=false，62完成5失败1政策取消1运行；工程标签66/pilot10运行46。无源码修改、手动实验派发、新queue或SFT释放。
