### 2026-11-15 00:03 交接补记

两城E3-a各自固定10%模型均100epoch/2600updates完成并真实退出；Ch终态已passed97.580374秒（393926RQ支持/epoch、615FP32参数/613AdamW槽、238文件），原CPU队列已启动Ch E3-a全原点native编码，TRAIN51653/VAL2605、CPU1 FP32 batch1。Porto E3-a自己的终态仍待原队列接管，不能人工重复。

独立已审阅GPU诊断完成取证，3物理更新均returned；立即restore已检查4930数值叶exact，但重放后23adapter张量/9358元素超原容差、maxabs9.7081e-6；loss通过。根因仍未定，不放宽阈值，不放行两轮SFT/VAL、不宣称resume。原SFT失败与停止队列保持原状态。

00:02:30+08完整snapshot，Ch E3-b83epoch/2158更新、Po E3-b84epoch/2184更新，最新checkpoint SHA通过（仅SHA未tensorreload/resume）。CPU恢复24launch/23receipt存活；tokenizer controller6launch正常退出，downstream失败退出1/0；14/70/89与诊断51源码pin不变。实际仅两训练+Ch E3-a CPU编码，诊断已退出。TEST封存；无两轮SFT/VALraw/LLM/GPS质量、实际token/compute公平未成立。


### 独立GPU诊断完成：保存到重放差异，SFT不放行

<date start="2026-11-15" start-time="00:03" time-zone="Asia/Shanghai" /> 更新。既有已审阅ID `stage2_chengdu_e3c_pilot10_sft_replay_diagnostic_seed42_attempt1` 单次执行已结束：23:51:18.525103—23:59:25.361920+08，elapsed486.8370444942266秒、GPU312.14965707995秒/0.08670823807776389GPUh；status `diagnostic_completed`、diagnosis `replay_difference`，exit0且真实uv2078508/python2078511及wrapper2078507消失。看板完成只表示诊断取证完成，不表示工程回放通过。原工程失败卡仍失败、downstream仍stopped_requires_review/1launch0receipt并退出；完整两轮SFT/VAL不放行。

producer Git `78497c2a613b0248266aaaf383d455500f74c0d8`；诊断实现 `7dc3322dd0ef274dd7466fe6faac80478181703c`、review commit `45dcdc37802c93fc6ec3f1d48f967c792602d4db`，51源码SHA相等。原review SHA `b1a24cda3498a8170e4beaae06e11b41981b302b8062a866df5d61e0711948c1` 与原stop SHA `b077d8bd170cd795926feb25d0aa77197f872ccc8670b7ec4f751ef017376ca7` 不变；11个证据文件SHA另实核通过。

run `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/diagnostics/stage2_chengdu_e3c_pilot10_sft_replay_diagnostic_seed42_attempt1/run.json` SHA `3546b997e3d654d67831e9ceb0eaaa9261ccb6815587e2294cd355d7cb2a8301`；机械exit0/实际退出receipt SHA `3ff26d7408944379dc7b99153f52a87d430384d1932a363aebb03e8630ec6b60`。原张量/六阶段state仅远端，报告仅小型统计与SHA。

| 检查 | 实际结果 | 能支持的结论 |
|---|---|---|
| 立即restore数值状态 | 4930叶全部exact；raw mode另外记录不一致，train_update本来会model.train() | 已检查数值保存/装载相等；不能据raw mode单独定根因 |
| 三次真实更新 | continuous1/continuous2/restored2均entered并returned | 3物理更新，不是0更新或全两轮SFT |
| Loss | 20.720826983451843 / 20.66938054561615 / 20.66938054561615 | 原loss rtol2e-4/atol2e-4通过，不代表adapter通过 |
| Adapter | 393张量中197非bitwise；23张量/9358元素超原rtol2e-4、atol2e-6 | maxabs9.708106517791748e-6、maxratio4.452307558680435；原阈值未改 |
| 最大差异 | added-token delta [40024,2048]FP32，9331超阈值元素 | expected SHA af144f2a180c1c1d28df214e4e20b870a0a0e65321229cc09d717727b22a00ef；actual 2846911498446604092a3ff88de586c22ced1d935ef1c4cc63a1a1e4582d55fb |
| 后更新完整状态 | optimizer1585叶中394非exact、1超同容差；scheduler/Python/NumPy/CPU/CUDA RNG、冻结参数hash、buffers、mode、trainable布局均exact | 不能把已核状态相等扩展为整个GPU计算确定或原失败根因 |
| 梯度范数 | step2连续57.61838912963867 / restore57.61996841430664 | 捕获真实数值差异，未实施backend/dropout/dtype修改 |

监督token36873/37337/37337，每步64trip、32micro；step1 lr0、step2/replay lr6.172839506172839e-6。两组最长context64+target64，重叠49、唯一79个selectedTRAIN trip。新seed42独立初始化，原失败step1只证据绑定；不从旧失败权重继续训练。原12项方法与具体完整命令保留；六阶段adapter/optimizer/scheduler/RNG和冻结参数/buffer byteSHA落盘。

环境torch2.7.1+cu126/CUDA12.6/cuDNN90501，deterministic_algorithms=false、cudnn_deterministic=false、benchmark=false、matmul TF32=false、cudnn TF32=true、SDPA flash/math/memory-efficient均true、CUBLAS_WORKSPACE_CONFIG未设、CPU threads2、RTX4090。仅记录，没有改backend或放宽阈值。snapshot/hash/I/O会改变时序；现证据没有确定原失败根因，不宣称随机误差、CUDA确定性原因或resume。release_gate/sft_release_allowed/original_failure_root_cause_established均false。禁止重跑此attempt或恢复旧队列。

资源交接：诊断启动前原CPU22launch22receipt、所有CPU worker已退出，GPU0为1MiB/0%；共享GPU锁/CPUslot及worker CUDA前复查。ROOTcwd/argv公开，诊断持CPUslot短暂推迟E3-a终态，无抢占。结束后原CPU恢复队列自行接管Ch E3-a终态与编码，现24launch23成功receipt；未新增queue或改pin源码。


### 模型CPU终态完成

Chengdu E3-a模型终态于23:59:44.921319—次日00:01:22.501276+08 passed，97.58037382736802秒，worker已退出。独立CPU认证100epoch/2600updates、每epoch51653trip及393926有效RQ支持；100checkpoint SHA/metadata/覆盖、final model=epoch100，615个FP32参数张量、613AdamW槽/2无槽、槽step2600/finite与100epoch LR通过。worker核238来源/产物；本次另核4个显式checker源码current/producerGit一致（不是声称只有4个完整依赖）。前99checkpoint仅SHA/metadata、CUDA RNG只格式，无GPU恢复/resume；原训练未单独pin native-cache manifest，当前cache SHA不能补证历史不变。

ID `stage2_chengdu_e3a_pilot10_tokenizer_terminal_seed42_attempt1`；producer Git `78497c2a613b0248266aaaf383d455500f74c0d8`；输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3a_pilot10_tokenizer_terminal_seed42_attempt1.json`。record SHA `7e20cbb01d417d51b2b476e7dd0b71618682ec21cb90283aa7ef1815b0c43706`；receipt SHA `6e3c260a49ef99cdb68db3c8688ad29907363e2cdc35373a69c85ae036ee80f9`。来源模型 `60b09e13954dd5ae13922a15e3e83ca5d9d827190f90a36ff6e4475235dad585`，population run SHA `f5b582f4bc7cbc37d77d5787205b9009e6652b5e378acfb9e61cc1b373a08ab6`。

```sh
uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_tokenizer --city chengdu --variant E3-a --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3a_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3a_pilot10_tokenizer_terminal_seed42_attempt1.json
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
| 9 来源loss | mean点progress误差²+mean点/维zscore(dxdy)误差²+(1/4)Σj[MSE(sg(z),累计qj)+.25MSE(z,sg(累计qj))]；有效latent均值RQ、logical rank等均值 | 此处无训练loss；无新增辅助loss |
| 10 同时变化/对照 | 同自己的E3-a训练模型、相同10%人口、selectedTRAIN统计；E3-a→b/c的卷积/注意力/token/decoder边界同时变化 | 不据名称归因为单一切分变量，不作阶段二赢家判断 |
| 11 训练与本次参数 | 来源100epoch2600update、512×4有效2048、micro≤64、FP32/BF16；AdamW1e-4→1e-5 cosine/10epoch1e-6 warmup、betas.9/.999、eps1e-8、wd.01、无clip | 本工序CPU1、空CUDA、sharedCPUslot；编码FP32 batch1、2048+尾；无optimizer/LLMforward |
| 12 评价与接受标准 | own100epoch/覆盖/最终模型/源码Git/SHA/真实producer退出合同；原队列exit0且真实argv消失后receipt放行 | 非独立RQ/FMM数值重放；同epoch不代表实际token/compute公平；无VAL/质量/正式假设结论 |


### 真实10%编码启动

原CPU recovery attempt2在上一终态exit0/真实producer退出后自动接管编码，worker于2026-11-15 00:02:06.820015+08启动；实际uv2089184/python2089188，父1578424/2089184，startticks1126081351/1126081353，ROOTcwd与真实--output已核；实际environ CUDA_VISIBLE_DEVICES为空、OMP/MKL/OPENBLAS=1。34源码current/producerGit一致。只固定Chengdu TRAIN51653/VAL2605，自己的100epoch10%E3-a+passed终态，CPU1 FP32 batch1重新encoder forward；不复用旧全量codes。2048+尾453/557，原点全部保留、失败保留；尚无整人口completed/消费/receipt。后续仍由原CPU队列独占接管，禁止手动重复或重试。

ID `stage2_chengdu_e3a_pilot10_full_native_encoding_seed42_attempt1`；producer Git `fe18c4ecb512d667e9cd56889049f3b218494d82`；输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3a_pilot10_full_native_encoding_seed42_attempt1/run.json`。record SHA `0d58e436cc05381599d7f9258f047e7ab9a4bcae1e33911a3baf5e74d9b37650`（running快照，非最终SHA）；receipt SHA `尚无`。来源模型 `60b09e13954dd5ae13922a15e3e83ca5d9d827190f90a36ff6e4475235dad585`，population run SHA `f5b582f4bc7cbc37d77d5787205b9009e6652b5e378acfb9e61cc1b373a08ab6`。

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
| 9 来源loss | mean点progress误差²+mean点/维zscore(dxdy)误差²+(1/4)Σj[MSE(sg(z),累计qj)+.25MSE(z,sg(累计qj))]；有效latent均值RQ、logical rank等均值 | 此处无训练loss；无新增辅助loss |
| 10 同时变化/对照 | 同自己的E3-a训练模型、相同10%人口、selectedTRAIN统计；E3-a→b/c的卷积/注意力/token/decoder边界同时变化 | 不据名称归因为单一切分变量，不作阶段二赢家判断 |
| 11 训练与本次参数 | 来源100epoch2600update、512×4有效2048、micro≤64、FP32/BF16；AdamW1e-4→1e-5 cosine/10epoch1e-6 warmup、betas.9/.999、eps1e-8、wd.01、无clip | 本工序CPU1、空CUDA、sharedCPUslot；编码FP32 batch1、2048+尾；无optimizer/LLMforward |
| 12 评价与接受标准 | own100epoch/覆盖/最终模型/源码Git/SHA/真实producer退出合同；原队列exit0且真实argv消失后receipt放行 | 非独立RQ/FMM数值重放；同epoch不代表实际token/compute公平；无VAL/质量/正式假设结论 |


Notion分页18组64运行=82唯一ID，has_more=false；55完成5失败1政策取消3运行。仅新增Ch E3-a终态与编码两条实际记录；诊断完成但重放差异和SFT gate=false保留。仅工程验证标签59条，pilot10运行41条；组件不新增卡。无源码修改、新自动队列或SFT释放。
