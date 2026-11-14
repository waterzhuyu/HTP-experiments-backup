### Chengdu E3-a 10% 编码与任务交接

<date start="2026-11-15" start-time="00:33" time-zone="Asia/Shanghai" /> 实查：自己的native编码完成1089.575836秒、独立消费passed248.120305秒；TRAIN51653/VAL2605全部保留，28分片SHA通过，RQtuples393926/19671。given_route语料也完成385.135986秒、54parquet片SHA通过，TRAIN/VAL target均值65.011132/64.409981，max204；只是token账目，不是公平预算或LLM质量。

原CPU队列自动接续任务独立终态，真实uv2116034/python2116037，ROOTcwd/父/startticks/实际--output/CPU1空CUDA已核，当前27launch26成功receipt。100epoch模型、编码、消费和任务全部来自同城固定10%自己的E3-a；没有人工重复派发、重试或源码修改。

00:33:00+08完整snapshot：Ch E3-b96epoch2515updates、Po E3-b97epoch2535updates，最新checkpointSHA通过（只SHA、未tensorreload）。CPU恢复队列仍活；tokenizercontroller6launch正常退出，SFT下游失败退出1launch0receipt；14/70/89 pin一致。GPU0/6/7空闲，CPUslot被任务终态持有。已完成独立GPU诊断仍replay_difference，release_gate=false，不能重跑或放行两轮SFT/VAL。TEST封存；无LLM/GPS质量结论。


### 10% full_native编码完成

编码于00:20:16.395346+08完成，1089.5758363679051秒并真实退出；TRAIN51653/VAL2605全encoded、missing_match_input=0；原点2971708/148462，RQ tuples393926/19671。26/2共28 JSONL分片、尾453/557，28片SHA另实核。来源自己的100epoch10%E3-a、全冻结CPU1 FP32 batch1重新encoder forward；full_native仅视图名不是全量。34源码current/producer Git一致；exit0且真实argv消失receipt通过。

ID `stage2_chengdu_e3a_pilot10_full_native_encoding_seed42_attempt1`；Git `fe18c4ecb512d667e9cd56889049f3b218494d82`；输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3a_pilot10_full_native_encoding_seed42_attempt1/run.json`。run/terminal SHA `a4aa19f0a4ba9eae97ac6ffbd4e036a3f57d5674407ce1808a8defadd2679e61`，exit0 receipt SHA `68408cbffda1662fe218aa79beeca3e462d8ea03b388ad0474330978fbc9e962`。机械launch与receipt目录 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/queues/stage2_chengdu_e3a_pilot10_full_native_encoding_seed42_attempt1`。

```sh
uv run --frozen python -m htp_reproduction.stage2_pilot10_encode_run --city chengdu --variant E3-a --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3a_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --view full_native --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3a_pilot10_full_native_encoding_seed42_attempt1
```

| 方法项 | 来源/本次具体实现 | 差异与限制 |
|---|---|---|
| 1 样本单元 | Chengdu冻结TRAIN内部seed42整trip抽floor(N/10)=51653，VAL2605；原用户隔离 | 原GPS点数不缩、TEST封存 |
| 2 视图与对齐 | native全部原点、时间、road occurrence顺序；共用固定canonical ID；旧独立匹配带SHA | full_native是视图名，不是全量人口；无多视图/插值 |
| 3 特征与单位 | 原城市MBR归一化经纬度；静态road Node2Vec128维；时间秒 | GPS重构差分以度为单位；归一化只选中TRAIN；不加新特征 |
| 4 Encoder/downsampling | E3-a整trip全局注意力/卷积；hidden64、channels[1,2,2,4]、2ResBlocks/级、3次kernel3 stride2 | 原E3-a架构，不混用E3-b/c块模型 |
| 5 Token支持 | ceil(N/8)有效latent、全trip感受野；codec保存原ID/点数/route/时间/支持 | 不是一road一tuple或局部8点独立注意力 |
| 6 Quantizer | 4层残差RQ，[32,64,128,256]×64维，欧氏argmin、残差相减、ST、beta=.25、EMA=.99 | 同原模型；本工序无EMA更新 |
| 7 Decoder/GPS语义 | 来源训练为整体序列decoder；给定全route供decoder，预测progress增量和zscore经纬差分，沿trip cumsum，真实N重构 | 本工序不生成GPS，不是LLM输出或oracle生成质量 |
| 8 初始化/冻结 | 来源模型独立seed42原RQVAE训练100epoch，无全量权重warmstart；此处加载自己final model，CPU FP32全冻结 | 静态路网可SHA复用；不继续优化 |
| 9 来源loss | mean点progress误差²+mean点/维zscore(dxdy)误差²+(1/4)Σj[MSE(sg(z),累计qj)+.25MSE(z,sg(累计qj))]；有效latent均值RQ、logical rank等均值 | 此处无训练loss；无新增辅助loss，全部权重不变 |
| 10 同时变化/对照 | 同自己的E3-a训练模型、相同10%人口、selectedTRAIN统计；E3-a→b/c的卷积/注意力/token/decoder边界同时变化 | 不据名称归因为单一切分变量，不作阶段二赢家判断 |
| 11 训练与本次参数 | 来源100epoch2600update、512×4有效2048、micro≤64、FP32/BF16；AdamW1e-4→1e-5 cosine/10epoch1e-6 warmup、betas.9/.999、eps1e-8、wd.01、无clip | 本工序CPU1、空CUDA、sharedCPUslot；编码FP32 batch1、2048+尾；无optimizer/LLMforward |
| 12 评价与接受标准 | own100epoch/覆盖/最终模型/源码Git/SHA/真实producer退出合同；原队列exit0且真实argv消失后receipt放行 | 非独立RQ/FMM数值重放；同epoch不代表实际token/compute公平；无VAL/质量/正式假设结论 |



任务语料的具体接口：canonical TRAIN/VAL先固定ID，given_route只读取旧公开desc，不读取旧answer；自己的E3-a codes组成目标。原Qwen3-1.7B tokenizer完整text→token，无截断，target含EOS，prefix/target边界单独核对。1024行分片加尾；不加载1.7B权重、无LLM forward或optimizer。本工序不执行GPS解码。任务独立终态从原Qwen tokenizer逐行重新构造全54258条prompt/answer/text/token/边界/ID/长度及汇总，认证完整tokenizer语义与Git/SHA；不是encoder/RQ/FMM数值重放。原训练native-cache未单独pin的历史限制保留。同epoch、目标较短或相同cap不证明实际token/compute公平。


### 10% full_native编码独立消费

编码独立消费00:20:49.160062—00:24:57.277619+08，passed248.12030528485775秒，实际producer/consumer均退出。核验全54258条canonical IDs、原GPS指纹、点数/route/support/时间、grammar、码本统计和来源SHA；35源码current/producer Git一致。非独立encoder/RQ/FMM数值重放，不是生成质量。

ID `stage2_chengdu_e3a_pilot10_full_native_encoding_terminal_seed42_attempt1`；Git `a88b3f3249d95180c888d37359e505c9c742fd7e`；输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3a_pilot10_full_native_encoding_terminal_seed42_attempt1.json`。run/terminal SHA `ec730ec442721392ab849b5ec160a519a5b2c0f4f2b1b91b6867d5fedf90141a`，exit0 receipt SHA `3a379a9f8f86731d673cde31caa9b58dabc9ac9b6cb0a9fabec72028f29426be`。机械launch与receipt目录 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/queues/stage2_chengdu_e3a_pilot10_full_native_encoding_terminal_seed42_attempt1`。

```sh
uv run --frozen python -m htp_reproduction.stage2_pilot10_encoded_source --city chengdu --variant E3-a --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3a_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --view full_native --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3a_pilot10_full_native_encoding_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3a_pilot10_full_native_encoding_terminal_seed42_attempt1.json
```

| 方法项 | 来源/本次具体实现 | 差异与限制 |
|---|---|---|
| 1 样本单元 | Chengdu冻结TRAIN内部seed42整trip抽floor(N/10)=51653，VAL2605；原用户隔离 | 原GPS点数不缩、TEST封存 |
| 2 视图与对齐 | native全部原点、时间、road occurrence顺序；共用固定canonical ID；旧独立匹配带SHA | full_native是视图名，不是全量人口；无多视图/插值 |
| 3 特征与单位 | 原城市MBR归一化经纬度；静态road Node2Vec128维；时间秒 | GPS重构差分以度为单位；归一化只选中TRAIN；不加新特征 |
| 4 Encoder/downsampling | E3-a整trip全局注意力/卷积；hidden64、channels[1,2,2,4]、2ResBlocks/级、3次kernel3 stride2 | 原E3-a架构，不混用E3-b/c块模型 |
| 5 Token支持 | ceil(N/8)有效latent、全trip感受野；codec保存原ID/点数/route/时间/支持 | 不是一road一tuple或局部8点独立注意力 |
| 6 Quantizer | 4层残差RQ，[32,64,128,256]×64维，欧氏argmin、残差相减、ST、beta=.25、EMA=.99 | 同原模型；本工序无EMA更新 |
| 7 Decoder/GPS语义 | 来源训练为整体序列decoder；给定全route供decoder，预测progress增量和zscore经纬差分，沿trip cumsum，真实N重构 | 本工序不生成GPS，不是LLM输出或oracle生成质量 |
| 8 初始化/冻结 | 来源模型独立seed42原RQVAE训练100epoch，无全量权重warmstart；此处加载自己final model，CPU FP32全冻结 | 静态路网可SHA复用；不继续优化 |
| 9 来源loss | mean点progress误差²+mean点/维zscore(dxdy)误差²+(1/4)Σj[MSE(sg(z),累计qj)+.25MSE(z,sg(累计qj))]；有效latent均值RQ、logical rank等均值 | 此处无训练loss；无新增辅助loss，全部权重不变 |
| 10 同时变化/对照 | 同自己的E3-a训练模型、相同10%人口、selectedTRAIN统计；E3-a→b/c的卷积/注意力/token/decoder边界同时变化 | 不据名称归因为单一切分变量，不作阶段二赢家判断 |
| 11 训练与本次参数 | 来源100epoch2600update、512×4有效2048、micro≤64、FP32/BF16；AdamW1e-4→1e-5 cosine/10epoch1e-6 warmup、betas.9/.999、eps1e-8、wd.01、无clip | 本工序CPU1、空CUDA、sharedCPUslot；编码FP32 batch1、2048+尾；无optimizer/LLMforward |
| 12 评价与接受标准 | own100epoch/覆盖/最终模型/源码Git/SHA/真实producer退出合同；原队列exit0且真实argv消失后receipt放行 | 非独立RQ/FMM数值重放；同epoch不代表实际token/compute公平；无VAL/质量/正式假设结论 |



任务语料的具体接口：canonical TRAIN/VAL先固定ID，given_route只读取旧公开desc，不读取旧answer；自己的E3-a codes组成目标。原Qwen3-1.7B tokenizer完整text→token，无截断，target含EOS，prefix/target边界单独核对。1024行分片加尾；不加载1.7B权重、无LLM forward或optimizer。本工序不执行GPS解码。任务独立终态从原Qwen tokenizer逐行重新构造全54258条prompt/answer/text/token/边界/ID/长度及汇总，认证完整tokenizer语义与Git/SHA；不是encoder/RQ/FMM数值重放。原训练native-cache未单独pin的历史限制保留。同epoch、目标较短或相同cap不证明实际token/compute公平。


### 10% given_route任务语料

任务语料由原CPU自动00:25:29.937349—00:31:55.072874+08执行，completed385.1359858289361秒且退出。TRAIN51653/VAL2605、51/3共54 parquet片，尾453/557，全部54片SHA另实核，41源码current/producer Git一致。TRAINtarget mean65.01113197684549/max204、contextmax707；VALtarget mean64.40998080614203/max204、contextmax624，无截断。只有tokenizer文本处理，无1.7B forward/optimizer，actual_budget_matched=false。

ID `stage2_chengdu_e3a_pilot10_given_route_corpus_seed42_attempt1`；Git `a88b3f3249d95180c888d37359e505c9c742fd7e`；输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_chengdu_e3a_pilot10_given_route_corpus_seed42_attempt1/run.json`。run/terminal SHA `5c61a599a7eba9b0087fdbd4dc0c419c6abc2fd1a41afed58573d9a3fed1a9eb`，exit0 receipt SHA `7e226e78795e268e41ef767029ccfb11a510b96866f7686ec6f836417d55e587`。机械launch与receipt目录 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/queues/stage2_chengdu_e3a_pilot10_given_route_corpus_seed42_attempt1`。

```sh
uv run --frozen python -m htp_reproduction.stage2_pilot10_task_corpus --city chengdu --variant E3-a --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3a_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3a_pilot10_full_native_encoding_seed42_attempt1 --task given_route --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_chengdu_e3a_pilot10_given_route_corpus_seed42_attempt1
```

| 方法项 | 来源/本次具体实现 | 差异与限制 |
|---|---|---|
| 1 样本单元 | Chengdu冻结TRAIN内部seed42整trip抽floor(N/10)=51653，VAL2605；原用户隔离 | 原GPS点数不缩、TEST封存 |
| 2 视图与对齐 | native全部原点、时间、road occurrence顺序；共用固定canonical ID；旧独立匹配带SHA | full_native是视图名，不是全量人口；无多视图/插值 |
| 3 特征与单位 | 原城市MBR归一化经纬度；静态road Node2Vec128维；时间秒 | GPS重构差分以度为单位；归一化只选中TRAIN；不加新特征 |
| 4 Encoder/downsampling | E3-a整trip全局注意力/卷积；hidden64、channels[1,2,2,4]、2ResBlocks/级、3次kernel3 stride2 | 原E3-a架构，不混用E3-b/c块模型 |
| 5 Token支持 | ceil(N/8)有效latent、全trip感受野；codec保存原ID/点数/route/时间/支持 | 不是一road一tuple或局部8点独立注意力 |
| 6 Quantizer | 4层残差RQ，[32,64,128,256]×64维，欧氏argmin、残差相减、ST、beta=.25、EMA=.99 | 同原模型；本工序无EMA更新 |
| 7 Decoder/GPS语义 | 来源训练为整体序列decoder；给定全route供decoder，预测progress增量和zscore经纬差分，沿trip cumsum，真实N重构 | 本工序不生成GPS，不是LLM输出或oracle生成质量 |
| 8 初始化/冻结 | 来源模型独立seed42原RQVAE训练100epoch，无全量权重warmstart；此处加载自己final model，CPU FP32全冻结 | 静态路网可SHA复用；不继续优化 |
| 9 来源loss | mean点progress误差²+mean点/维zscore(dxdy)误差²+(1/4)Σj[MSE(sg(z),累计qj)+.25MSE(z,sg(累计qj))]；有效latent均值RQ、logical rank等均值 | 此处无训练loss；无新增辅助loss，全部权重不变 |
| 10 同时变化/对照 | 同自己的E3-a训练模型、相同10%人口、selectedTRAIN统计；E3-a→b/c的卷积/注意力/token/decoder边界同时变化 | 不据名称归因为单一切分变量，不作阶段二赢家判断 |
| 11 训练与本次参数 | 来源100epoch2600update、512×4有效2048、micro≤64、FP32/BF16；AdamW1e-4→1e-5 cosine/10epoch1e-6 warmup、betas.9/.999、eps1e-8、wd.01、无clip | 本工序CPU1、空CUDA、sharedCPUslot；编码FP32 batch1、2048+尾；无optimizer/LLMforward |
| 12 评价与接受标准 | own100epoch/覆盖/最终模型/源码Git/SHA/真实producer退出合同；原队列exit0且真实argv消失后receipt放行 | 非独立RQ/FMM数值重放；同epoch不代表实际token/compute公平；无VAL/质量/正式假设结论 |



任务语料的具体接口：canonical TRAIN/VAL先固定ID，given_route只读取旧公开desc，不读取旧answer；自己的E3-a codes组成目标。原Qwen3-1.7B tokenizer完整text→token，无截断，target含EOS，prefix/target边界单独核对。1024行分片加尾；不加载1.7B权重、无LLM forward或optimizer。本工序不执行GPS解码。任务独立终态从原Qwen tokenizer逐行重新构造全54258条prompt/answer/text/token/边界/ID/长度及汇总，认证完整tokenizer语义与Git/SHA；不是encoder/RQ/FMM数值重放。原训练native-cache未单独pin的历史限制保留。同epoch、目标较短或相同cap不证明实际token/compute公平。


### 10% given_route任务独立终态

原CPU自动于00:32:30.880648+08开始任务独立终态，00:33snapshot仍running，尚无passed/receipt。uv2116034/python2116037，父1578424/2116034、startticks1126263723/1126263725，ROOTcwd/真实--output已核验；空CUDA，OMP/MKL/OPENBLAS均1。43源码current/producer Git一致。将逐行重建全54258条text/token/边界/ID/统计；不能提前放行SFT。

ID `stage2_chengdu_e3a_pilot10_given_route_corpus_terminal_seed42_attempt1`；Git `a88b3f3249d95180c888d37359e505c9c742fd7e`；输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3a_pilot10_given_route_corpus_terminal_seed42_attempt1.json`。run/terminal SHA `f19f651a6bb5ce334b7bac74603fbb8f0f6c0609b836e3858687438d1a98f38e`（running快照），exit0 receipt SHA `尚无`。机械launch与receipt目录 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/queues/stage2_chengdu_e3a_pilot10_given_route_corpus_terminal_seed42_attempt1`。

```sh
uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_task_corpus --city chengdu --variant E3-a --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3a_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3a_pilot10_full_native_encoding_seed42_attempt1 --task given_route --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_chengdu_e3a_pilot10_given_route_corpus_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3a_pilot10_given_route_corpus_terminal_seed42_attempt1.json
```

| 方法项 | 来源/本次具体实现 | 差异与限制 |
|---|---|---|
| 1 样本单元 | Chengdu冻结TRAIN内部seed42整trip抽floor(N/10)=51653，VAL2605；原用户隔离 | 原GPS点数不缩、TEST封存 |
| 2 视图与对齐 | native全部原点、时间、road occurrence顺序；共用固定canonical ID；旧独立匹配带SHA | full_native是视图名，不是全量人口；无多视图/插值 |
| 3 特征与单位 | 原城市MBR归一化经纬度；静态road Node2Vec128维；时间秒 | GPS重构差分以度为单位；归一化只选中TRAIN；不加新特征 |
| 4 Encoder/downsampling | E3-a整trip全局注意力/卷积；hidden64、channels[1,2,2,4]、2ResBlocks/级、3次kernel3 stride2 | 原E3-a架构，不混用E3-b/c块模型 |
| 5 Token支持 | ceil(N/8)有效latent、全trip感受野；codec保存原ID/点数/route/时间/支持 | 不是一road一tuple或局部8点独立注意力 |
| 6 Quantizer | 4层残差RQ，[32,64,128,256]×64维，欧氏argmin、残差相减、ST、beta=.25、EMA=.99 | 同原模型；本工序无EMA更新 |
| 7 Decoder/GPS语义 | 来源训练为整体序列decoder；给定全route供decoder，预测progress增量和zscore经纬差分，沿trip cumsum，真实N重构 | 本工序不生成GPS，不是LLM输出或oracle生成质量 |
| 8 初始化/冻结 | 来源模型独立seed42原RQVAE训练100epoch，无全量权重warmstart；此处加载自己final model，CPU FP32全冻结 | 静态路网可SHA复用；不继续优化 |
| 9 来源loss | mean点progress误差²+mean点/维zscore(dxdy)误差²+(1/4)Σj[MSE(sg(z),累计qj)+.25MSE(z,sg(累计qj))]；有效latent均值RQ、logical rank等均值 | 此处无训练loss；无新增辅助loss，全部权重不变 |
| 10 同时变化/对照 | 同自己的E3-a训练模型、相同10%人口、selectedTRAIN统计；E3-a→b/c的卷积/注意力/token/decoder边界同时变化 | 不据名称归因为单一切分变量，不作阶段二赢家判断 |
| 11 训练与本次参数 | 来源100epoch2600update、512×4有效2048、micro≤64、FP32/BF16；AdamW1e-4→1e-5 cosine/10epoch1e-6 warmup、betas.9/.999、eps1e-8、wd.01、无clip | 本工序CPU1、空CUDA、sharedCPUslot；编码FP32 batch1、2048+尾；无optimizer/LLMforward |
| 12 评价与接受标准 | own100epoch/覆盖/最终模型/源码Git/SHA/真实producer退出合同；原队列exit0且真实argv消失后receipt放行 | 非独立RQ/FMM数值重放；同epoch不代表实际token/compute公平；无VAL/质量/正式假设结论 |



任务语料的具体接口：canonical TRAIN/VAL先固定ID，given_route只读取旧公开desc，不读取旧answer；自己的E3-a codes组成目标。原Qwen3-1.7B tokenizer完整text→token，无截断，target含EOS，prefix/target边界单独核对。1024行分片加尾；不加载1.7B权重、无LLM forward或optimizer。本工序不执行GPS解码。任务独立终态从原Qwen tokenizer逐行重新构造全54258条prompt/answer/text/token/边界/ID/长度及汇总，认证完整tokenizer语义与Git/SHA；不是encoder/RQ/FMM数值重放。原训练native-cache未单独pin的历史限制保留。同epoch、目标较短或相同cap不证明实际token/compute公平。


Notion原方案/执行页/E3-a及4真实工序状态已同步；分页18组67运行=85唯一ID，has_more=false，58完成5失败1政策取消3运行；工程标签62，pilot10运行44。仅新增3条实际工序卡。无源码修改、手动派发/重试/新队列或SFT释放。
