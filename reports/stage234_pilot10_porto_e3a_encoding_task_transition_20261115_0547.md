### Porto E3-a 10% native编码完成与任务交接

<date start="2026-11-15" start-time="05:53" time-zone="Asia/Shanghai" />

Porto E3-a native真实编码：固定TRAIN51377/VAL2422全部encoded，missing_match_input0；原点2211241/101905、RQ tuples298614/13786；28JSONL片26/2尾177/374 SHA另实核，原uv2394336/python2394339退出。full_native仅视图名，仍固定10%。 status=completed；started=2026-11-14T21:25:23.186249+00:00；finished=2026-11-14T21:41:26.544017+00:00；elapsed=963.3582220133394秒。

Porto E3-a native编码独立消费：全53799 canonical IDs/原GPS指纹/route/点数/时间/latent支持/失败/grammar/码本统计和来源SHA核验；非encoder/RQ/FMM独立数值重放或LLM质量。 status=passed；started=2026-11-14T21:42:09.900113+00:00；finished=2026-11-14T21:45:33.254232+00:00；elapsed=203.3569009155035秒。

Porto E3-a given_route语料：只固定TRAIN51377/VAL2422 canonical IDs，1024分片+尾177/374；公开route desc只读不读旧answer，自己的10% E3-a codes为target，原Qwen tokenizer。不加载1.7B权重/forward/optimizer；无截断，actual_budget_matched=false。 status=completed；started=2026-11-14T21:46:13.428910+00:00；finished=2026-11-14T21:51:50.660443+00:00；elapsed=337.23203769512475秒。 TRAIN target均值50.497693520446894/max204、contextmax831；VAL target均值49.535920726672174/max164、contextmax682；54parquet片51/3尾177/374 SHA另实核。

Porto E3-a given_route任务独立终态：对全53799行原Qwen text/token/ID/边界/长度/统计独立重建，非encoder/RQ/FMM数值重放或LLM质量。 status=running；started=2026-11-14T21:52:35.588819+00:00；finished=尚未结束；elapsed=尚未完成秒。 真实进程：[{'pid': 2416575, 'ppid': 1578424, 'start_ticks': 1128184205, 'cwd': '/workspace/guozuyu/HTP-full-reproduction-20261113', 'safe_environment': {'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}}, {'pid': 2416578, 'ppid': 2416575, 'start_ticks': 1128184208, 'cwd': '/workspace/guozuyu/HTP-full-reproduction-20261113', 'safe_environment': {'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}}]；真实--output已核；没有完成receipt，不能提前放行。

实查snapshot 2026-11-14T21:52:35.704412+00:00：原CPU recovery活60launch/59成功receipt；六tokenizer全部100epoch2600updates完成并退出，tokenizercontroller正常退出6launch，原SFTdownstream失败退出1/0，14/70/89pins一致。8/8GPU空闲，sharedCPUslot由当前任务持有。microtrace唯一新ID仍已登记未执行；finalreview SHA2fc8d10662c03484cf14699dbf9ae979d0f78efbfd4bf70bbc039378ac48e077、52源码/原stop保持。只有当前worker退出+成功receipt落盘、无CPUworker/预留且CPUslot/GPU均闲置才能显式单次执行；不抢占/隐藏argv/绕锁/复跑旧诊断/恢复失败队列。rootcause/release_gate=false。

本次仅原CPU队列真实交接记录，无源码修改、人工实验派发、新queue、完整两轮SFT/VAL raw/LLM/GPS质量或正式结论，TEST封存。继续原CPU66链、已登记microtrace资源窗口、E5自身10%SFT/VAL兼容调度及阶段三四七任务/比例/实际tokencompute公平gate。

### Porto E3-a native真实编码

固定TRAIN51377/VAL2422全部encoded，missing_match_input0；原点2211241/101905、RQ tuples298614/13786；28JSONL片26/2尾177/374 SHA另实核，原uv2394336/python2394339退出。full_native仅视图名，仍固定10%。 status=completed；started=2026-11-14T21:25:23.186249+00:00；finished=2026-11-14T21:41:26.544017+00:00；elapsed=963.3582220133394秒。

ID `stage2_porto_e3a_pilot10_full_native_encoding_seed42_attempt1`；Git `5ed4629ec417a4d3e233edb38383efeaad3f0613`；seed42；输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3a_pilot10_full_native_encoding_seed42_attempt1/run.json`；recordSHA `2842e2d2cfc591c7205d0090857199e2cfc4d51073ff4691f16e72c6dae6e2c1`（running为快照）；receiptSHA `0bc8343a21471649414e14ba775d132801fab53f4d6113ec34007fe9c304d5b6`；34源码current/producerGit一致。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage2_pilot10_encode_run --city porto --variant E3-a --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3a_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --view full_native --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3a_pilot10_full_native_encoding_seed42_attempt1
```

### Porto E3-a native编码独立消费

全53799 canonical IDs/原GPS指纹/route/点数/时间/latent支持/失败/grammar/码本统计和来源SHA核验；非encoder/RQ/FMM独立数值重放或LLM质量。 status=passed；started=2026-11-14T21:42:09.900113+00:00；finished=2026-11-14T21:45:33.254232+00:00；elapsed=203.3569009155035秒。

ID `stage2_porto_e3a_pilot10_full_native_encoding_terminal_seed42_attempt1`；Git `31a2d85474735b71d9be835097e968bae57e842a`；seed42；输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3a_pilot10_full_native_encoding_terminal_seed42_attempt1.json`；recordSHA `a92bc4051dedc6cf28bde3a67f964064989551af7449960d83cc94f365f5e350`（running为快照）；receiptSHA `b33a48f755e55b5d597039f153c57abedd2e67fc54e35ec8d3da2076938830fe`；35源码current/producerGit一致。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage2_pilot10_encoded_source --city porto --variant E3-a --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3a_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --view full_native --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3a_pilot10_full_native_encoding_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3a_pilot10_full_native_encoding_terminal_seed42_attempt1.json
```

| 项 | 具体方法与差异 |
| --- | --- |
| 1 样本/隔离 | 冻结Porto TRAIN/VAL内seed42固定整trip floor(N/10)，51377/2422；同城各变体/任务/视图共享固定ID；原点数/用户隔离保留，TEST封存。 |
| 2 视图/对齐 | 当前full_native使用每个选中trip全原点原序列。E3-a重新全trip encoder/RQ forward，非旧全量codes复用。given_route按canonical ID配对公开desc与自己的codes；不读取旧answer。 |
| 3 特征/单位 | 来源encoder输入MBR归一化lon/lat和真实长度；Porto lon[-8.69,-8.55] lat[41.13,41.19]。时间秒、GPS度。拟合/逆GPS统计只选中TRAIN。公开desc含官方per-trip start/duration/road长度名称/cadence，无全TRAIN拟合统计。 |
| 4 encoder/下采样 | 原E3-a全trip RQVAE hidden64、ch_multi[1,2,2,4]、2ResBlocks/级、三次kernel3 stride2，全trip卷积/注意力，非预切独立8点块；latent长ceil(N/8)，全trip感受野。 |
| 5 token支持/语法 | 每latent位置四整数RQ tuple；三次stride2奇偶bit用于真实N恢复，legacy_answer文本。原Qwen词表151669+11058=162727，11029legacy+29扩展；原子/邻接与answer+EOS边界验证，整个assistant prefix masked，无截断。 |
| 6 quantizer/码本 | 四级残差RQ，32/64/128/256码本各64维，欧氏最近邻/残差相减/straight-through，beta.25 EMA.99。当前编码全冻结；消费核码本hit统计但不独立重跑RQ数值。 |
| 7 decoder/GPS语义 | 来源decoder使用Node2Vec128路线条件和真实长度/三奇偶bit上采样，输出progress增量/标准化lonlat位移，选中TRAIN zscore逆变换/cumsum；当前编码/语料/消费不执行GPS decoder或LLM生成，无参考GPS修复。 |
| 8 初始化/冻结 | 源模型93dc0558e0557ca025893e7861c851a125052a0b，freshseed42完整10%100epoch2600updates，无全量warmstart。当前消费自己的passed模型/人口/编码链；CPU1 FP32batch1冻结编码。task仅Qwen tokenizer，未加载1.7B权重。 |
| 9 loss及权重 | 当前无训练，loss不适用。源RQ为progress MSE+两维标准化位移MSE及四级累计量化MSE均值+beta.25 commitment；本工序不改目标。未来SFT按整update实际answer+EOS监督token总数归一化CE，本次无SFT loss结果。 |
| 10 同时变化/对照 | E3-a与E3-b/c同时改变卷积/注意力边界、latent支持、语法、decoder边界、padding，不能归因单独8点切分。当前工序无新增模型变量；同城固定10%配对ID、实际tokencompute尚未配平，未选科学赢家。 |
| 11 超参与账目 | 源100epoch batch512×4有效2048/micro≤64 FP32参数/BF16；AdamW1e-4→1e-5cos、10epochwarmup1e-6、betas.9/.999 eps1e-8 wd.01无clip。当前空CUDA/CPU1/sharedslot；编码2048分片26/2尾177/374，任务1024分片51/3尾177/374。无优化器更新，无GPU训练小时；actual_budget_matched=false。 |
| 12 评价/局限 | 全53799 canonical IDs/原GPS指纹/route/点数/时间/latent支持/失败/grammar/码本统计和来源SHA核验；非encoder/RQ/FMM独立数值重放或LLM质量。 status=passed；started=2026-11-14T21:42:09.900113+00:00；finished=2026-11-14T21:45:33.254232+00:00；elapsed=203.3569009155035秒。 独立消费仅ID/GPS指纹/route/support/grammar/统计/source/Git/SHA；任务终态仅原Qwen text/token/边界/统计重建。非encoder/RQ/FMM/logits数值重放、LLM/GPS质量。源模型前99checkpoint仅SHA/metadata，最终tensor/optimizer核对，CUDA RNG仅格式，训练时native-cache历史未单独pin，无resume。 |

### Porto E3-a given_route语料

只固定TRAIN51377/VAL2422 canonical IDs，1024分片+尾177/374；公开route desc只读不读旧answer，自己的10% E3-a codes为target，原Qwen tokenizer。不加载1.7B权重/forward/optimizer；无截断，actual_budget_matched=false。 status=completed；started=2026-11-14T21:46:13.428910+00:00；finished=2026-11-14T21:51:50.660443+00:00；elapsed=337.23203769512475秒。 TRAIN target均值50.497693520446894/max204、contextmax831；VAL target均值49.535920726672174/max164、contextmax682；54parquet片51/3尾177/374 SHA另实核。

ID `stage2_porto_e3a_pilot10_given_route_corpus_seed42_attempt1`；Git `31a2d85474735b71d9be835097e968bae57e842a`；seed42；输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3a_pilot10_given_route_corpus_seed42_attempt1/run.json`；recordSHA `1b5169ecead1bddc8fcf62d0d6fa7ea9fffd6731b987c8af5661cf20c27c5454`（running为快照）；receiptSHA `a97d5196405249b34335e1f14a39711e350dbaacc2b762b878423b058e48319d`；41源码current/producerGit一致。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage2_pilot10_task_corpus --city porto --variant E3-a --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3a_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3a_pilot10_full_native_encoding_seed42_attempt1 --task given_route --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3a_pilot10_given_route_corpus_seed42_attempt1
```

| 项 | 具体方法与差异 |
| --- | --- |
| 1 样本/隔离 | 冻结Porto TRAIN/VAL内seed42固定整trip floor(N/10)，51377/2422；同城各变体/任务/视图共享固定ID；原点数/用户隔离保留，TEST封存。 |
| 2 视图/对齐 | 当前full_native使用每个选中trip全原点原序列。E3-a重新全trip encoder/RQ forward，非旧全量codes复用。given_route按canonical ID配对公开desc与自己的codes；不读取旧answer。 |
| 3 特征/单位 | 来源encoder输入MBR归一化lon/lat和真实长度；Porto lon[-8.69,-8.55] lat[41.13,41.19]。时间秒、GPS度。拟合/逆GPS统计只选中TRAIN。公开desc含官方per-trip start/duration/road长度名称/cadence，无全TRAIN拟合统计。 |
| 4 encoder/下采样 | 原E3-a全trip RQVAE hidden64、ch_multi[1,2,2,4]、2ResBlocks/级、三次kernel3 stride2，全trip卷积/注意力，非预切独立8点块；latent长ceil(N/8)，全trip感受野。 |
| 5 token支持/语法 | 每latent位置四整数RQ tuple；三次stride2奇偶bit用于真实N恢复，legacy_answer文本。原Qwen词表151669+11058=162727，11029legacy+29扩展；原子/邻接与answer+EOS边界验证，整个assistant prefix masked，无截断。 |
| 6 quantizer/码本 | 四级残差RQ，32/64/128/256码本各64维，欧氏最近邻/残差相减/straight-through，beta.25 EMA.99。当前编码全冻结；消费核码本hit统计但不独立重跑RQ数值。 |
| 7 decoder/GPS语义 | 来源decoder使用Node2Vec128路线条件和真实长度/三奇偶bit上采样，输出progress增量/标准化lonlat位移，选中TRAIN zscore逆变换/cumsum；当前编码/语料/消费不执行GPS decoder或LLM生成，无参考GPS修复。 |
| 8 初始化/冻结 | 源模型93dc0558e0557ca025893e7861c851a125052a0b，freshseed42完整10%100epoch2600updates，无全量warmstart。当前消费自己的passed模型/人口/编码链；CPU1 FP32batch1冻结编码。task仅Qwen tokenizer，未加载1.7B权重。 |
| 9 loss及权重 | 当前无训练，loss不适用。源RQ为progress MSE+两维标准化位移MSE及四级累计量化MSE均值+beta.25 commitment；本工序不改目标。未来SFT按整update实际answer+EOS监督token总数归一化CE，本次无SFT loss结果。 |
| 10 同时变化/对照 | E3-a与E3-b/c同时改变卷积/注意力边界、latent支持、语法、decoder边界、padding，不能归因单独8点切分。当前工序无新增模型变量；同城固定10%配对ID、实际tokencompute尚未配平，未选科学赢家。 |
| 11 超参与账目 | 源100epoch batch512×4有效2048/micro≤64 FP32参数/BF16；AdamW1e-4→1e-5cos、10epochwarmup1e-6、betas.9/.999 eps1e-8 wd.01无clip。当前空CUDA/CPU1/sharedslot；编码2048分片26/2尾177/374，任务1024分片51/3尾177/374。无优化器更新，无GPU训练小时；actual_budget_matched=false。 |
| 12 评价/局限 | 只固定TRAIN51377/VAL2422 canonical IDs，1024分片+尾177/374；公开route desc只读不读旧answer，自己的10% E3-a codes为target，原Qwen tokenizer。不加载1.7B权重/forward/optimizer；无截断，actual_budget_matched=false。 status=completed；started=2026-11-14T21:46:13.428910+00:00；finished=2026-11-14T21:51:50.660443+00:00；elapsed=337.23203769512475秒。 TRAIN target均值50.497693520446894/max204、contextmax831；VAL target均值49.535920726672174/max164、contextmax682；54parquet片51/3尾177/374 SHA另实核。 独立消费仅ID/GPS指纹/route/support/grammar/统计/source/Git/SHA；任务终态仅原Qwen text/token/边界/统计重建。非encoder/RQ/FMM/logits数值重放、LLM/GPS质量。源模型前99checkpoint仅SHA/metadata，最终tensor/optimizer核对，CUDA RNG仅格式，训练时native-cache历史未单独pin，无resume。 |

### Porto E3-a given_route任务独立终态

对全53799行原Qwen text/token/ID/边界/长度/统计独立重建，非encoder/RQ/FMM数值重放或LLM质量。 status=running；started=2026-11-14T21:52:35.588819+00:00；finished=尚未结束；elapsed=尚未完成秒。 真实进程：[{'pid': 2416575, 'ppid': 1578424, 'start_ticks': 1128184205, 'cwd': '/workspace/guozuyu/HTP-full-reproduction-20261113', 'safe_environment': {'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}}, {'pid': 2416578, 'ppid': 2416575, 'start_ticks': 1128184208, 'cwd': '/workspace/guozuyu/HTP-full-reproduction-20261113', 'safe_environment': {'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}}]；真实--output已核；没有完成receipt，不能提前放行。

ID `stage2_porto_e3a_pilot10_given_route_corpus_terminal_seed42_attempt1`；Git `31a2d85474735b71d9be835097e968bae57e842a`；seed42；输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3a_pilot10_given_route_corpus_terminal_seed42_attempt1.json`；recordSHA `95a9d1e164f479fea3c08aa5cbeccad06a78a31e7c4228bab74255afef53c834`（running为快照）；receiptSHA `尚无`；43源码current/producerGit一致。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_task_corpus --city porto --variant E3-a --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3a_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3a_pilot10_full_native_encoding_seed42_attempt1 --task given_route --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3a_pilot10_given_route_corpus_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3a_pilot10_given_route_corpus_terminal_seed42_attempt1.json
```

| 项 | 具体方法与差异 |
| --- | --- |
| 1 样本/隔离 | 冻结Porto TRAIN/VAL内seed42固定整trip floor(N/10)，51377/2422；同城各变体/任务/视图共享固定ID；原点数/用户隔离保留，TEST封存。 |
| 2 视图/对齐 | 当前full_native使用每个选中trip全原点原序列。E3-a重新全trip encoder/RQ forward，非旧全量codes复用。given_route按canonical ID配对公开desc与自己的codes；不读取旧answer。 |
| 3 特征/单位 | 来源encoder输入MBR归一化lon/lat和真实长度；Porto lon[-8.69,-8.55] lat[41.13,41.19]。时间秒、GPS度。拟合/逆GPS统计只选中TRAIN。公开desc含官方per-trip start/duration/road长度名称/cadence，无全TRAIN拟合统计。 |
| 4 encoder/下采样 | 原E3-a全trip RQVAE hidden64、ch_multi[1,2,2,4]、2ResBlocks/级、三次kernel3 stride2，全trip卷积/注意力，非预切独立8点块；latent长ceil(N/8)，全trip感受野。 |
| 5 token支持/语法 | 每latent位置四整数RQ tuple；三次stride2奇偶bit用于真实N恢复，legacy_answer文本。原Qwen词表151669+11058=162727，11029legacy+29扩展；原子/邻接与answer+EOS边界验证，整个assistant prefix masked，无截断。 |
| 6 quantizer/码本 | 四级残差RQ，32/64/128/256码本各64维，欧氏最近邻/残差相减/straight-through，beta.25 EMA.99。当前编码全冻结；消费核码本hit统计但不独立重跑RQ数值。 |
| 7 decoder/GPS语义 | 来源decoder使用Node2Vec128路线条件和真实长度/三奇偶bit上采样，输出progress增量/标准化lonlat位移，选中TRAIN zscore逆变换/cumsum；当前编码/语料/消费不执行GPS decoder或LLM生成，无参考GPS修复。 |
| 8 初始化/冻结 | 源模型93dc0558e0557ca025893e7861c851a125052a0b，freshseed42完整10%100epoch2600updates，无全量warmstart。当前消费自己的passed模型/人口/编码链；CPU1 FP32batch1冻结编码。task仅Qwen tokenizer，未加载1.7B权重。 |
| 9 loss及权重 | 当前无训练，loss不适用。源RQ为progress MSE+两维标准化位移MSE及四级累计量化MSE均值+beta.25 commitment；本工序不改目标。未来SFT按整update实际answer+EOS监督token总数归一化CE，本次无SFT loss结果。 |
| 10 同时变化/对照 | E3-a与E3-b/c同时改变卷积/注意力边界、latent支持、语法、decoder边界、padding，不能归因单独8点切分。当前工序无新增模型变量；同城固定10%配对ID、实际tokencompute尚未配平，未选科学赢家。 |
| 11 超参与账目 | 源100epoch batch512×4有效2048/micro≤64 FP32参数/BF16；AdamW1e-4→1e-5cos、10epochwarmup1e-6、betas.9/.999 eps1e-8 wd.01无clip。当前空CUDA/CPU1/sharedslot；编码2048分片26/2尾177/374，任务1024分片51/3尾177/374。无优化器更新，无GPU训练小时；actual_budget_matched=false。 |
| 12 评价/局限 | 对全53799行原Qwen text/token/ID/边界/长度/统计独立重建，非encoder/RQ/FMM数值重放或LLM质量。 status=running；started=2026-11-14T21:52:35.588819+00:00；finished=尚未结束；elapsed=尚未完成秒。 真实进程：[{'pid': 2416575, 'ppid': 1578424, 'start_ticks': 1128184205, 'cwd': '/workspace/guozuyu/HTP-full-reproduction-20261113', 'safe_environment': {'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}}, {'pid': 2416578, 'ppid': 2416575, 'start_ticks': 1128184208, 'cwd': '/workspace/guozuyu/HTP-full-reproduction-20261113', 'safe_environment': {'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}}]；真实--output已核；没有完成receipt，不能提前放行。 独立消费仅ID/GPS指纹/route/support/grammar/统计/source/Git/SHA；任务终态仅原Qwen text/token/边界/统计重建。非encoder/RQ/FMM/logits数值重放、LLM/GPS质量。源模型前99checkpoint仅SHA/metadata，最终tensor/optimizer核对，CUDA RNG仅格式，训练时native-cache历史未单独pin，无resume。 |


Notion原方案/执行页/E3-a/Porto native编码完成卡及3新增实际工序卡同步。分页18组+100运行=118唯一ID，has_more=false；{'已完成': 93, '失败': 5, '已取消': 1, '运行中': 1}；工程97，pilot10运行77。本轮无源码改动/人工实验派发/新queue，诊断未执行，TEST封存。
