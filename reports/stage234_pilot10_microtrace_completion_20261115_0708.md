### 逐micro诊断完成：首个反向传播后已记录梯度差异

<date start="2026-11-15" start-time="07:08" time-zone="Asia/Shanghai" />

唯一ID `stage2_chengdu_e3c_pilot10_sft_microtrace_diagnostic_seed42_attempt1` 已实际单次完成并退出，不能再次执行。06:52:29.907745—07:03:09.119954+08，elapsed639.2123607322574秒、GPU472.8681586775929秒/0.13135226629933136GPUh；status=diagnostic_completed、diagnosis=replay_difference、exit0。wrapper2466627/uv2466628/python2466631全部真实退出；22证据文件SHA另实核、52源码current/producerGit一致，原review/failed/stop/旧已完成诊断来源凭据未变。

实际3物理更新全部returned：loss20.720826983451843/20.66938054561615/20.66938054561615；监督36873/37337/37337，64trip×32micro；lr0/6.172839506172839e-6/相同。独立seed42、本次自己的step1恢复，原失败与已完成旧诊断均未重跑。

立即restore4930数值叶全部exact；两路径32个micro的真实padding后input/attention/labels与ID、所有记录的RNG、每micro标量loss均exact。最早记录差异在micro_backward:0：189累计梯度摘要不同（188个LoRA B及新增token参数），即已在clip/optimizer之前出现；这不能定位具体forward/backward算子。逐micro只有摘要，无逐元素误差。

最终adapter393张量中197非bitwise一致，26张量9632元素超原rtol2e-4/atol2e-6，maxabs9.8496675491333e-6、maxratio4.446220168398322；其中196 LoRA A exact，196 LoRA B均非exact、25张量33元素超阈值，新增token张量9599元素超阈值。loss通过原容差不能替代adapter检查。原SFT工程仍失败、下游仍停止；rootcause/release_gate/sft_release_allowed均false，无resume、完整两轮SFT、VALraw或LLM/GPS质量。

六个10% tokenizer及CPU66链均完成退出；07:08完整/proc+nvidia-smi实查无项目worker或GPU预留，8/8GPU空闲。下一步依据已保存证据设计独立数值定位，不能重跑此次或旧诊断、放宽阈值或恢复旧队列；E5自己的10%SFT/VAL与兼容调度、其余阶段三四七任务/比例/实际token-compute公平gate仍待推进。TEST封存。

### 完成凭据与可复现方法

producerGit `0142cf63b2e2bf1874b67d6448f8d90bd311f6e6`；实现fe4ce504c171d36ae1abbcf56a6b64f2c3c6a857；review提交a46677ac5a13738224035aee4218a99b4fe2e3c3，reviewSHA `2fc8d10662c03484cf14699dbf9ae979d0f78efbfd4bf70bbc039378ac48e077`。此前86相关CPU测试19.44秒通过，无warnings/CLI帮助通过；本次为真实1.7B/CUDA工程取证，不是质量实验。此次监控只读保存的JSON并校验文件SHA，0张量重载/0模型构建/0forward/0optimizer更新，无新attempt或源码变更。

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/diagnostics/stage2_chengdu_e3c_pilot10_sft_microtrace_diagnostic_seed42_attempt1`；runSHA `5351f371ebbc0b8501c9125fb861eebf007c9930c8e32ffe6590000308dd25be`；exit0 completion_receipt SHA `a8ffb4305b2289865aaee1d61162d89c070aaa42c5f163b6073081c89552bb3f`。机械launch/launch_observation/worker.log/exit.json/completion_receipt在 `artifacts/queues/stage2_chengdu_e3c_pilot10_sft_microtrace_diagnostic_seed42_attempt1`；原日志和exit为/tmp文件symlink，保留不删。所有PT、checkpoint、原GPS与token数组仅远端。

```sh
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run --frozen python -m htp_reproduction.diagnose_pilot10_sft_microtrace --review /workspace/guozuyu/HTP-full-reproduction-20261113/configs/stage2_pilot10_sft_microtrace_review_20261115.json --failed-run /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3c_pilot10_given_route_sft_engineering_seed42_attempt1 --gpu 0 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/diagnostics/stage2_chengdu_e3c_pilot10_sft_microtrace_diagnostic_seed42_attempt1
```

以上命令为已执行记录，禁止再执行同ID。

### 逐阶段证据

| 观察边界 | 比较叶数 | 非exact叶 | 超原容差叶/元素 | 最大绝对差 | 最大容差比 |
|---|---|---|---|---|---|
| clip前完整累计梯度 | 393 | 191 | 186 / 5259200 | 0.005859375 | 446.2552712867082 |
| clip后完整梯度 | 393 | 197 | 27 / 19567 | 0.00010048598051071167 | 17.669631732758653 |
| optimizer前named参数/槽/scheduler（不含梯度） | 1983 | 0 | 0 / 0 | 0 | 0 |
| optimizer后named参数/槽/scheduler | 1983 | 591 | 27 / 9679 | 1.0048504918813705e-05 | 4.446220168398322 |

clip前norm连续57.618324279785156、恢复57.6202278137207。clip前已有191个梯度张量非exact、186张量5259200元素超阈值，因此clip/AdamW不是本次最早记录差异的阶段；未证明clip或AdamW独立数值等价。optimizer前参数/槽exact不包含梯度，不与梯度差异矛盾。

实际optimizer对象建立393项唯一name→group/position/serializedslot映射，两路径相同；本次slot0认证对应 `base_model.model.model.embed_tokens.token_adapter.trainable_tokens_delta.default`，group0/position0，FP32 shape[40024,2048]。最终optimizer197 exp_avg+197 exp_avg_sq非exact，仅slot0 exp_avg的47元素超原容差，maxabs1.0048504918813705e-5、maxratio2.9858418477853506。这个身份认证仅针对本次新诊断，不追溯替代旧诊断缺失的映射证据。

第一个micro的token累计梯度expected SHA3422588b030009334eddec209c7893970d23238c3f4ddef712331ffd0a8fb952、actual SHA05801c885fd9f562d8bdabc884b4f790ebfc2c30bc5fe5afe56a093ab589427a；CPUfloat64L2分别2.9647060763684037/2.9642713960923373、maxabs0.5732421875/0.5712890625。标量loss均0.7687985301017761且RNG相同不能证明内部activation或backward算子相同。

每路径102事件；累计梯度摘要非exact数量随offset0/2为189、4/6/8为190、10至62为191。全部梯度finite。最终scheduler/Python/NumPy/CPU/CUDA RNG、冻结参数/buffer哈希、布局与更新后mode在全状态比较中exact；立即restore的raw模式另记不等，core进入update会model.train，不据此定根因。

数值环境：torch2.7.1+cu126/CUDA12.6/cuDNN90501，RTX4090 capability8.9，threads2；deterministic_algorithms/cudnn_deterministic/benchmark=false，matmulTF32=false/cudnnTF32=true，SDPA flash/math/mem_efficient均true，CUBLAS_WORKSPACE_CONFIG未设。仅记录，未改变backend/dropout/dtype/determinism或阈值。

插桩复制/hash/统计/I/O改变时序；首个记录差异不是已证明首个因果算子。没有activation/logits/逐算子定位；不推断“只是随机误差”、CUDA或AdamW根因。不能用本诊断代替完整10%两轮SFT、独立CPU终态或VAL质量。下一步若需新运行，须独立新增模块、测试/先提交、明确新review和ID、资源/历史/锁检查，不能重复现已完成诊断。当前尚未新增这样的运行或队列。

临时摘要脚本最初读取不存在的violations/max_ratio字段，导致其打印的超阈值元素数为0；在任何tracked报告/Notion写入前，按producer真实字段violating_elements/max_tolerance_ratio更正并读回。生产JSON/张量/receipt未修改，无实验attempt变化。

| 项目 | 具体方法及相对变化 |
|---|---|
| 1 样本/分母 | 同城固定10% Chengdu TRAIN51653/VAL2605；选原工程两组64最长context/64最长target，重叠49、唯一79 selectedTRAIN trip，不是51653条两轮训练。VAL/TEST不生成。 |
| 2 视图/顺序 | own100epoch10%E3-c native编码→given_route公开desc+自己的codes→passed文本终态；固定原两组ID与micro顺序。freshseed42，step1原core，连续step2与本诊断step1恢复后的step2新trace，最多3物理更新。 |
| 3 输入/单位 | LLM真实tokenID和attentionmask，prompt labels=-100，完整answer+EOS，不截断。上游GPS度/秒与selectedTRAIN归一化；原始GPS/权重/数组只远端。 |
| 4 encoder | RQ来源E3-c road occurrence连续块；hidden64 ch[1,2,2,4]两ResBlock/级、三stride2，blockcausal k≤q且块内bidirectional，masked块pool；此次不更新RQ。Qwen3-1.7B原backbone。 |
| 5 token支持/语法 | 每非空road occurrence块一个4RQ tuple；stride/n/duration grammar，duration17桶expm1(linspace(0,log1p3600))，point0incoming0后续相邻秒；LLM真实padding后的input/labels shape/dtype/SHA逐micro。Ch词表151669+40024=191693。 |
| 6 量化器 | own10% E3-c四级64维RQ，32/64/128/256、Euclidean/ST beta.25 EMA.99，冻结不学习；无旧full权重冒充。 |
| 7 decoder/输出 | 不生成GPS或质量预测；保留6阶段adapter/optimizer/scheduler/Python NumPy CPU CUDA RNG和frozen参数buffer字节SHA。每路径trace.json及preclip/postclip完整梯度、optimizer前后named状态4PT；大张量只远端。 |
| 8 初始化/冻结 | freshseed42本地Qwen3-1.7B BF16 base冻结、FP32 LoRA/新增token可训；不从原failed权重续训。LoRA r16 alpha32 dropout.05 q/k/v/o/gate/up/down，nonreentrant checkpoint。原backend/dropout/dtype/determinism不改。 |
| 9 损失/梯度 | 完整answer+EOS CE总和/整update实际target数，逐micro记录forward前后/backward后RNG、loss及全部trainable累计梯度SHA/finite/CPUfloat64L2/maxabs/nonzero；真实optimizer参数对象建立name→group/position/serializedslot一一映射，不靠shape推断。 |
| 10 超参/资源 | micro2有效64累积32，原AdamW lr5e-4 wd1e-4 norm/bias0 betas.9/.999 eps1e-8 clip1，5%ceil warmup+linear以1616预算作原工程对照；仅3物理更新上限。threads2 GPU0独占/sharedCPUslot、逐GPU锁、启动前与worker CUDA前idle检查；真实argv预留，不忙卡共跑。 |
| 11 比较/阈值 | 立即restore数值叶exact，rawmode单记(core会model.train)。原rtol2e-4/atol2e-6 adapter/边界比较与loss2e-4/2e-4不变；entered/returned分别记账；逐micro只摘要、clip/optimizer边界逐元素比较。完成后需exit0+实际argv退出+全部证据SHA才立receipt。 |
| 12 同时变化/局限 | 唯一新增变量是观测插桩/复制/hash/统计/I/O，改变时序，不改算法或放宽阈值。无activation/logits/逐算子定位，首个记录差异≠首个因果算子。无论结果如何original_failure_root_cause_established/release_gate/sft_release_allowed均false；旧失败/旧诊断保留不重跑，不恢复旧队列，无resume/质量结论。 |

### 证据文件SHA

| 文件 | SHA256 | 字节 |
|---|---|---|
| `initial.pt` | `1522cd3913cec621af3302c823ed904f4c8d52dc3afa2c557a4906242b3fe924` | 398038697 |
| `immediate_restore_comparison.json` | `e5236fd598247f664cab9cbe77b2e10443280a500eb1bba22dfd05cb73a40add` | 1497458 |
| `replay_all_state_comparison.json` | `e308650ff0a4cddebe7dad1612de8157cbd3268d99a99f71ab39a9c79b8cdbfc` | 1898636 |
| `before_continuous_step2.pt` | `26936e00d32be03a1bc0adc8355a393bb50671468a88e09dc204f7c9f6a82554` | 1193598449 |
| `after_continuous_step2.pt` | `2a529c965b9c915789f7ae2da8053489f50b7942a25ac7021fbe520462e91774` | 1193596869 |
| `replay_adapter_comparison.json` | `37f3b6d4a2fd2d9c75fd238840d22876589763d66e48d550112d53b256118f33` | 268772 |
| `before_restore.pt` | `327c981dded4e4e72642bc19df8e764bd0fc3d5b2ae6345975ae80f1500909bb` | 398042080 |
| `microtrace_comparison.json` | `258ba1a209c3ed653063a226bcad86d00dd3b7c0f33da5cdb2e5375aeca38f08` | 3533551 |
| `after_restored_step2.pt` | `64c5ec7ed0f8473a1f3c50341461b24184cc89f109bd1aa7eaf4773f0841353c` | 1193593645 |
| `after_restore.pt` | `fd720e429194c81c92418179ff73b47f465d89385872afc395680de6aca58e97` | 1193582585 |
| `restored_step2/postclip_gradients.pt` | `16beddf7f8a06c5c52a1e3ea780620d1b28f2ba470def8d3cd656478cd033374` | 397743469 |
| `restored_step2/preclip_gradients.pt` | `0794d599d1abc2792fb66ee0b9648ef51b329ee4ffb62c8a29873733ea30261b` | 397743469 |
| `restored_step2/trace.json` | `933863f10b59a48c461adff086ab4bcd3309c833f55782b2b96b981581d16996` | 5658194 |
| `restored_step2/before_optimizer.pt` | `ce3681109edbec805c870854b4f3446c1b6a9f8330ff84ff1c2fbe2b97b4e76b` | 1193278835 |
| `restored_step2/after_optimizer.pt` | `345d2cc5b95214ea50a92ea9f20f1c56d94708b7c2396247c91bff3c8db4ebe1` | 1193278835 |
| `continuous_step2/postclip_gradients.pt` | `11446f7e94f5697825dfb985578284419ca35390c40f0880a0db95c9c21176bc` | 397743469 |
| `continuous_step2/preclip_gradients.pt` | `c57a27012e40dbe110afe6e70496d82e797520e822ee88723b6eb99b0ae0c0c5` | 397743469 |
| `continuous_step2/trace.json` | `61619536ca9d3876e951a938a7478941f4e6b01610343a0bd3d8c25baf20ebf1` | 5658196 |
| `continuous_step2/before_optimizer.pt` | `ce3681109edbec805c870854b4f3446c1b6a9f8330ff84ff1c2fbe2b97b4e76b` | 1193278835 |
| `continuous_step2/after_optimizer.pt` | `35e1704b7ed7190f9dd3974c8aa31819c3e5cbf51e48a1dfe3110f7b7c7b442d` | 1193278835 |
| `checkpoints/update_000001/checkpoint.json` | `216d17cc5ddbaa3497c572d4c5383a7200f28fb0e2368f91b27fbf77c496ee1c` | 11699 |
| `checkpoints/update_000001/state.pt` | `b02e70f915420ef943ec279b5db1ed0a20c0a179bb19c7ca098d6501ae539812` | 1193302493 |


Notion原方案/执行页/E3-c/原失败卡/已存在microtrace卡同步，无新卡。分页运行100+7，18组+107运行=125唯一ID，has_more=false；101完成5失败1政策取消0运行，工程105/pilot10运行84。
