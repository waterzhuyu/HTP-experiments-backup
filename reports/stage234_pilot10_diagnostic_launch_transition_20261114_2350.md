## Porto预检完成、E3-a交接与独立回放诊断

实查时间 `2026-11-14T15:57:52.907915+00:00`。Porto destination任务终态passed574.708944秒，完整53799行text/token/边界/ID/统计重建；CPU预检completed173.898137秒，102 reader边界、两轮51377完整ID排列，每轮803组尾49通过。每轮监督102754/context13103918，两轮监督205508；1606更新仅未来预算，没有1.7B forward/optimizer。原CPU恢复队列22launch/22成功receipt。

已按commit45dcdc登记的唯一新ID单次启动 `stage2_chengdu_e3c_pilot10_sft_replay_diagnostic_seed42_attempt1`，生产Git `78497c2a613b0248266aaaf383d455500f74c0d8`，worker于23:51:18.525103+08开始。真实uv2078508/python2078511/ROOTcwd/--gpu0/--output及running run已核。GPU0启动前1MiB/0%、CPU槽空闲、无原CPU worker；共享锁和worker CUDA前再核由现已提交模块执行。当前仍running，未终态；完整更新/差异证据留远端，SFT始终不放行。原engineering/downstream保持failed/stopped退出1launch0receipt，不能当自动retry或resume。

诊断持CPU槽期间，原CPU控制器仍存活并等待；自己完成模型的终态由原CPU队列在诊断退出后接管，不手动重复派发。14/70/89pin及51诊断源码不变。两轮SFT/VALraw/LLM/GPS质量仍0，TEST封存。继续既有训练/CPU链，等待真实差异后再审阅独立修复；E5 SFT/VAL兼容调度、其余阶段三四及实际tokencompute公平和数值gate仍待推进。

chengdu E3-a已completed100epoch2600updates并真实退出，最终model SHA `60b09e13954dd5ae13922a15e3e83ca5d9d827190f90a36ff6e4475235dad585`；CPU终态尚未执行。

porto E3-a已completed100epoch2600updates并真实退出，最终model SHA `d0ac1f81a920418fd1c712a50bf7fd2a5afcd61c2570a4b0d10d1968f0d53334`；CPU终态尚未执行。

| 方法组成 | 来源/Baseline | 本次方法 | 差异/局限 |
|---|---|---|---|
| 1. 样本单元 | 固定seed42整trip10% Porto人口 | TRAIN51377/VAL2422全canonical ID；原用户隔离；TRAIN307/VAL17失败prefix保留 | 同人口、不缩分母、TEST封存 |
| 2. 视图/对齐 | 同一prefix80任务链 | 先选trip再取[0:floor(4N/5)]，独立匹配/open tail重新编码已完成；任务终态逐行重建；预检两轮canonical后seed42+epoch排列 | 不使用未来GPS/endpoint坐标；不重新构造视图 |
| 3. 输入单位 | 原token IDs/answer边界 | 原Qwen tokenizer及所有text/token/长度/ID/来源；没有新GPS物理输入 | 父文件物理读取后按ID选中，非仅10%磁盘字节 |
| 4. Encoder/downsampling | own100epoch10% E3-c；hidden64/ch[1,2,2,4]、3次ceil/2、2ResBlocks/级、2头2层因果块attention | 本次不重跑encoder；只认证模型与来源 | 架构不变，非encoder数值重放 |
| 5. token支持 | 每非空road occurrence四级RQ，空road显式empty；dur固定17边界秒分箱 | destination由已认证prefix构造prompt，再读独立road标签，target road+EOS两token | 原失败prefix保留，不借助端点修复 |
| 6. Quantizer/codebooks | 四级32/64/128/256×64，beta.25/EMA.99 | 仅来源认证，无RQ更新/重放 | 不使用旧全量权重或codes冒充10% |
| 7. Decoder/GPS | 原任务语法 | 未执行decoder/GPS生成、LLM forward或optimizer | 无oracle/LLM/目的地质量结果 |
| 8. 初始化/冻结 | ownfreshseed42 100epoch10%模型passedCPU终态；原Qwen tokenizer | 不新训练1.7B；词表151669+11058=162727，验证原子邻接/完整answer EOS | 未来SFT须freshseed42，禁止工程warmstart |
| 9. reconstruction/VQ loss | 原模型训练诊断另存 | 本次不计算重建/VQ loss | 不适用 |
| 10. 新loss/权重 | 原完整assistant prefix masked | answer+EOS两token；未来CE为整个逻辑update实际监督token mean，本次只边界/账目 | 未实测CE/梯度，无新loss |
| 11. 数据/超参数 | CPU1空CUDA共享CPU槽 | 全53799任务终态；预检102 reader边界、两轮51377 ID，每轮803组尾49；监督102754/轮、205508两轮、context13103918/轮 | 未来micro2/有效64、1606步；lr5e-4/wd1e-4/betas.9,.999/eps1e-8/clip1/5%warmup-linear、LoRA16/32/.05、BF16baseFP32trainable/nonreentrant；本次无训练更新 |
| 12. 评价/局限 | 来源Git/SHA/实际producer退出 | 全text/token/边界/ID/统计重建passed、预检覆盖与账目通过；exit0 receipt | 非RQ/FMM数值重放、实际tokencompute公平、SFT放行或resume。旧nativecache未历史单独pin、前99checkpoint仅SHA/metadata及CUDA RNG格式局限继承 |

### Porto destination任务终态完成

ID `stage2_porto_e3c_pilot10_destination_corpus_terminal_seed42_attempt1`；status `passed`；Git `b6ade42f1e4e96e55ca344d417f421f218c7b236`；started `2026-11-14T15:36:18.945525+00:00`；finished `2026-11-14T15:45:53.654099+00:00`；elapsed `574.7089442238212秒`。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3c_pilot10_destination_corpus_terminal_seed42_attempt1.json`；record SHA `bc446ec14a79c82f380648cf5d75f0dba936db8c8034486606f6f3ac15ef9993`（running仅快照）；源码43项current/producer Git一致。实际producer PIDs `[]`；receipt SHA `c00eda667a031bf6a85cdc5026623b43af4f48698bc4865251bf0f6774a9aa1a`。

```sh
uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_task_corpus --city porto --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3c_pilot10_prefix80_encoding_seed42_attempt1 --task destination --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3c_pilot10_destination_corpus_seed42_attempt1 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_porto_prefix80_full_matching_seed42_attempt1 --labels /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_destination/stage2_porto_full_destination_labels_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3c_pilot10_destination_corpus_terminal_seed42_attempt1.json
```

### Porto destination SFT CPU预检完成

ID `stage2_porto_e3c_pilot10_destination_sft_cpu_preflight_seed42_attempt1`；status `completed`；Git `78497c2a613b0248266aaaf383d455500f74c0d8`；started `2026-11-14T15:46:17.957043+00:00`；finished `2026-11-14T15:49:11.851952+00:00`；elapsed `173.898137178272秒`。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3c_pilot10_destination_sft_cpu_preflight_seed42_attempt1/run.json`；record SHA `d23426f1090f2ecdc2d2328c52b6a47eb85d932f7d1f377efdc394648ce8682b`（running仅快照）；源码48项current/producer Git一致。实际producer PIDs `[]`；receipt SHA `0d960d1c9941ed0ac9ed3e9ad48a1aedf46d2cf988b2c212d8f97936098a8027`。

```sh
uv run --frozen python -m htp_reproduction.stage2_pilot10_sft_run --city porto --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_porto_e3c_pilot10_prefix80_encoding_seed42_attempt1 --task destination --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_porto_e3c_pilot10_destination_corpus_seed42_attempt1 --mode preflight --verification /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3c_pilot10_destination_corpus_terminal_seed42_attempt1.json --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_porto_prefix80_full_matching_seed42_attempt1 --labels /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_destination/stage2_porto_full_destination_labels_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_porto_e3c_pilot10_destination_sft_cpu_preflight_seed42_attempt1
```

### Chengdu E3-c 独立回放诊断单次启动

ID `stage2_chengdu_e3c_pilot10_sft_replay_diagnostic_seed42_attempt1`；status `running`；Git `78497c2a613b0248266aaaf383d455500f74c0d8`；started `2026-11-14T15:51:18.525103+00:00`；finished `run未提供完成时间或仍运行，见elapsed与实查`；elapsed `尚未终态秒`。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/diagnostics/stage2_chengdu_e3c_pilot10_sft_replay_diagnostic_seed42_attempt1/run.json`；record SHA `63aa2fcaa1c39600fe4cacf0bd6ff9c67a276ee0b67f93384ba3edc45ddefbf7`（running仅快照）；源码51项current/producer Git一致。实际producer PIDs `[2078508, 2078511]`；receipt SHA `不适用/尚无`。

```sh
uv run --frozen python -m htp_reproduction.diagnose_pilot10_sft_replay --review /workspace/guozuyu/HTP-full-reproduction-20261113/configs/stage2_pilot10_sft_replay_diagnostic_review_20261114.json --failed-run /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3c_pilot10_given_route_sft_engineering_seed42_attempt1 --gpu 0 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/diagnostics/stage2_chengdu_e3c_pilot10_sft_replay_diagnostic_seed42_attempt1
```

GPU0，启动前1MiB/0%，worker持sharedGPU锁与CPU槽；真实uv2078508/python2078511、父2078507/2078508、startticks1126016452/1126016454，ROOTcwd。登记review SHA `b1a24cda3498a8170e4beaae06e11b41981b302b8062a866df5d61e0711948c1`，51源码一致。原失败/停止冻结凭据未改。启动时CPU22/22成功receipt、无活CPU worker；此短诊断会暂缓新完成模型CPU终态，已在review中明确，不抢占。

命令环境CUDA_VISIBLE_DEVICES=0，OMP/MKL/OPENBLAS=2。机械launch/observation/log/exit位于 `artifacts/queues/stage2_chengdu_e3c_pilot10_sft_replay_diagnostic_seed42_attempt1`；实际state/checkpoint仅远端。当前状态以run与update entered/returned日志为准，尚无终态或原失败根因结论；release_gate=false。

| 项 | 本诊断的可复现方法 / 与原工程的差异 |
|---|---|
| 1. 样本单位与分母 | 固定 seed42 城市 10% 整 trip 人口。重新认证原 failed run 绑定的 own100epoch tokenizer、人口、编码、任务和 passed task terminal；只从 selected TRAIN 选择 64 个最长 context 与 64 个最长 target，canonical index 稳定打破并列，分组 index/ID SHA 必须与旧工程一致。Ch 原工程两组重叠49、唯一79，非全人口训练。 |
| 2. 视图与对齐 | 消费原 given_route native 或 destination prefix 任务链，来自先抽 trip 后构建视图；没有新 GPS 重采样或增删点。两连续 update 与恢复后第二 update 使用完全相同 token 行和顺序。 |
| 3. 输入与单位 | 已认证 Qwen token IDs、attention mask、answer+EOS labels；GPS物理特征不再次计算。selected TRAIN token 分母保持原任务；不读取 TEST，不做 VAL 生成。 |
| 4. Encoder/downsampling | RQ encoder 不参与诊断训练，自己的100epoch10%模型仅作为任务来源认证；继承原 E3 variant，不引入新编码架构。 |
| 5. Token support | 原共享 vocabulary，road/stride/n/dur/RQ tokens 及原 EOS/边界；不截断。沿原长序列两组，非新数据缩减策略。 |
| 6. Quantizer/codebooks | 不更新 RQ codebook；已有 own10% 编码真实来源链仍必需。非 encoder/RQ/FMM 数值重放。 |
| 7. Decoder/GPS | Qwen3-1.7B 仅监督训练与工程 eval；无生成 GPS、端点评分或轨迹修复。 |
| 8. 初始化与冻结 | 每次 build_model 采用原 fresh seed42 BF16 base、FP32 LoRA/added token 参数；r16/alpha32/dropout.05，原 q/k/v/o/gate/up/down targets、原 nonreentrant checkpoint。重建后只恢复本诊断自己的 step1，不把旧失败权重 warm-start 为生产训练。 |
| 9. Loss | 原 answer+EOS 的整个逻辑 update 实际监督 token mean；micro2/有效64、clip1。两例 dense/answer-only eval 延续原方法。诊断不改 dropout/backend/dtype/损失或随机数策略。 |
| 10. 优化与预算 | 原 AdamW lr5e-4/wd1e-4/betas.9,.999/eps1e-8，5%warmup线性scheduler，保留 Ch1616/Po1606 的原预算参数，但只2逻辑/最多3物理 update。不是两轮10%训练，也不是公平预算实验。 |
| 11. 数值评价 | 每个 adapter 记录 dtype/shape/SHA、exact、finite、max abs、原 asymmetric atol2e-6+rtol2e-4×abs(expected) 超阈值元素数及最大比率；loss沿原rtol/atol均2e-4。立即restore用数值状态exact比较；原始module training flags另存，因为原 train_update 自己调用 model.train()。 |
| 12. 同时变化与局限 | 唯一执行改变是添加CPU snapshot/hash/磁盘写入与比较，可能改变wall-time与kernel时序；不声称与旧失败逐位相同。冻结参数/全部buffer只有逐张量byteSHA，adapter/optimizer/scheduler/Python/NumPy/CPU/CUDA RNG完整状态留远端。诊断发现或未发现失配均不能证明原根因或放行SFT/resume。 |


### chengdu E3-a 100epoch真实完成

ID `stage2_chengdu_e3a_pilot10_tokenizer_seed42_attempt1`；status `completed`；Git `93dc0558e0557ca025893e7861c851a125052a0b`；started `2026-11-14T12:49:02.418695+00:00`；finished `run未提供完成时间或仍运行，见elapsed与实查`；elapsed `11317.325908841565秒`。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3a_pilot10_tokenizer_seed42_attempt1/run.json`；record SHA `60aee4c8a04ffb5470ad845d241d56e4edd366b79a5117f58181a2962a91c30e`（running仅快照）；源码16项current/producer Git一致。实际producer PIDs `[]`；receipt SHA `不适用/尚无`。

```sh
u v ' ' r u n ' ' - - f r o z e n ' ' p y t h o n ' ' - m ' ' h t p _ r e p r o d u c t i o n . s t a g e 2 _ p i l o t 1 0 _ t r a i n ' ' - - c i t y ' ' c h e n g d u ' ' - - v a r i a n t ' ' E 3 - a ' ' - - m a n i f e s t ' ' / w o r k s p a c e / g u o z u y u / H T P - f u l l - r e p r o d u c t i o n - 2 0 2 6 1 1 1 3 / a r t i f a c t s / p i l o t 1 0 / s t a g e 2 3 4 _ c h e n g d u _ p i l o t 1 0 _ p o p u l a t i o n _ s e e d 4 2 _ a t t e m p t 1 ' ' - - g p u ' ' 7 ' ' - - o u t p u t ' ' / w o r k s p a c e / g u o z u y u / H T P - f u l l - r e p r o d u c t i o n - 2 0 2 6 1 1 1 3 / a r t i f a c t s / r u n s / c h e n g d u / s t a g e 2 _ c h e n g d u _ e 3 a _ p i l o t 1 0 _ t o k e n i z e r _ s e e d 4 2 _ a t t e m p t 1
```

100epoch/2600updates，每epoch完整51653 TRAIN、freshseed42。elapsed 11317.325908841565秒，GPU秒11283.27154356055，GPU小时3.134242095433486。末TRAIN loss/recon/RQ=1.475150771618176/1.179188302997772/0.2959624672222325，仅训练诊断。final model SHA `60b09e13954dd5ae13922a15e3e83ca5d9d827190f90a36ff6e4475235dad585`，最终checkpointSHA `1877fab27d5a70b1ffd55c3eb2abc3c7f5492045e6c920f625d21a9fb5a76943`。真实worker/loader均退出；自己的CPU模型终态尚未执行，等待诊断释放CPU槽，非生成质量、数值训练重放或resume。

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



### porto E3-a 100epoch真实完成

ID `stage2_porto_e3a_pilot10_tokenizer_seed42_attempt1`；status `completed`；Git `93dc0558e0557ca025893e7861c851a125052a0b`；started `2026-11-14T12:55:35.680644+00:00`；finished `run未提供完成时间或仍运行，见elapsed与实查`；elapsed `10688.427999725565秒`。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3a_pilot10_tokenizer_seed42_attempt1/run.json`；record SHA `b47f97cb898ed2e7127d933e9b5f4122d2b90b91d635917eaa093da5d8e4c2c0`（running仅快照）；源码16项current/producer Git一致。实际producer PIDs `[]`；receipt SHA `不适用/尚无`。

```sh
u v ' ' r u n ' ' - - f r o z e n ' ' p y t h o n ' ' - m ' ' h t p _ r e p r o d u c t i o n . s t a g e 2 _ p i l o t 1 0 _ t r a i n ' ' - - c i t y ' ' p o r t o ' ' - - v a r i a n t ' ' E 3 - a ' ' - - m a n i f e s t ' ' / w o r k s p a c e / g u o z u y u / H T P - f u l l - r e p r o d u c t i o n - 2 0 2 6 1 1 1 3 / a r t i f a c t s / p i l o t 1 0 / s t a g e 2 3 4 _ p o r t o _ p i l o t 1 0 _ p o p u l a t i o n _ s e e d 4 2 _ a t t e m p t 1 ' ' - - g p u ' ' 6 ' ' - - o u t p u t ' ' / w o r k s p a c e / g u o z u y u / H T P - f u l l - r e p r o d u c t i o n - 2 0 2 6 1 1 1 3 / a r t i f a c t s / r u n s / p o r t o / s t a g e 2 _ p o r t o _ e 3 a _ p i l o t 1 0 _ t o k e n i z e r _ s e e d 4 2 _ a t t e m p t 1
```

100epoch/2600updates，每epoch完整51377 TRAIN、freshseed42。elapsed 10688.427999725565秒，GPU秒10662.226219370961，GPU小时2.9617295053808226。末TRAIN loss/recon/RQ=1.1240463364296234/0.9950287801996274/0.12901755498059608，仅训练诊断。final model SHA `d0ac1f81a920418fd1c712a50bf7fd2a5afcd61c2570a4b0d10d1968f0d53334`，最终checkpointSHA `637abf3c0c639b03a6c5bc82409a516c9a5fc1b4d5594c982898f8c1f4cb5883`。真实worker/loader均退出；自己的CPU模型终态尚未执行，等待诊断释放CPU槽，非生成质量、数值训练重放或resume。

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




诊断进展截至 2026-11-14T15:57:52.907915+00:00：GPU执行始于 2026-11-14T15:54:13.212229+00:00；continuous_step1与continuous_step2均returned，loss20.720826983451843/20.66938054561615、监督36873/37337。已保存initial/before_continuous_step2/after_continuous_step2三个状态及SHA；正在重建/恢复，尚无立即恢复或第三步比较结论。原failed权重未用于warmstart，release_gate仍false。


Notion分页18组62运行=80唯一ID，has_more=false；53完成5失败1政策取消3运行。仅新增Porto预检与真实独立诊断两卡，未新增组件卡；无源码修改、新自动队列或SFT释放。
