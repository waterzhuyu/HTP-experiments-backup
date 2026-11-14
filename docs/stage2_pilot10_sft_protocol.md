# 阶段二10% SFT入口协议

2026-11-14。新增独立数据层与preflight/engineering/full入口，覆盖E3-a/b/c各自的given_route和destination。只使用固定10%整trip人口；`full`模式表示完整覆盖这10%的TRAIN两轮，绝不表示恢复原全量。当前仅组件实现与CPU夹具测试，没有实际生产10%预检、1.7B工程检查或SFT，没有新队列/实验卡。自身SFT独立终态和VAL入口仍待适配，不能据此派发生成。

## 来源与人口

必须显式提供city、variant、task、自己的100epoch10% tokenizer、population manifest、encoded artifact、task corpus和passed task terminal；destination还须独立prefix matching与road labels。`load_terminal_pilot10`重新认证自身模型及选中TRAIN归一化，`Pilot10TaskCorpus`认证对应真实编码/语料来源、全输出SHA、原Qwen tokenizer和canonical布局。新数据层要求终态kind/status/city/variant/task/manifest/model proof/源run Git及SHA匹配，两个选中split的全部ID、文本/token重建、边界、失败计数、长度统计与全部来源/产物SHA一致，并核对终态源码与producer Git。

同城所有实验/任务/视图共用`stage234_pilot10_seed42_v1`固定ID：原TRAIN/VAL内部按SHA256(policy|city|split|traj_id)排序取floor(N/10)，再按traj_id升序；seed42。Chengdu TRAIN51653/VAL2605，Porto51377/2422。保留原用户隔离，不宣称路网互斥。先选整trip再构造native/prefix80，不缩每trip点数。原全量RQ权重/answer/token数组不作为本实验来源。旧静态匹配、公开条件及独立标签可带SHA复用，继承其定义和历史cache未单独pin的局限；不补造训练时证据。TEST数据不消费，原TEST索引/原完整文件可能仅在继承来源SHA中出现。

数据层只有选中TRAIN/VAL，SFT只训练TRAIN。selected VAL仅认证来源，没有VAL loss或调参。canonical ID必须逐条等于固定manifest；紧凑Arrow随机读取、默认缓存全部选中token列，也可限制shard缓存。每轮先在canonical索引上用CPU torch.Generator(seed42+epoch)产生完整randperm，再按64分组，保留尾批，不重采样、不按长度截取训练集。

## 表示与任务边界

所有variant使用原Qwen3-1.7B tokenizer和同序共享词表。a沿原三次stride2、ceil(N/8) tuple与三奇偶bit；b按road occurrence内≤8点块加真实点数；c每road occurrence tuple与固定log时间桶。四层RQ码本32/64/128/256、每码64维，来源均为自身100epoch10%冻结模型。本组件只在来源认证时CPU加载RQ，不执行新编码或GPS解码；训练输入为已经独立重建验证的token IDs，无新GPS特征或归一化。

given_route继承原公开route/起始时间/时长/名义cadence条件，answer来自自身native编码；不读旧answer。destination提示仅独立匹配prefix80，答案为road+EOS两token，匹配失败保留提示/标签和完整分母。提示不读取终点坐标/全程时间/未来点数。共享system/user/assistant/think前缀全部mask=-100，仅answer和EOS监督；padding同样mask，不截断。

所有选中TRAIN真实target长度建立独立账目：每轮监督token总量及两轮总量、未padding context总量。given_route不依赖旧全TRAIN长度审计来放行；自己的passed逐行文本/token终态即长度来源。destination要求每条恰好2监督token。训练每轮实际监督token之和必须精确等于该账目。同人口、两轮、有效batch和推理cap不等于跨方案同实际token或算力预算，`actual_budget_matched=false`。

## 模型、loss与预算

固定本地`/workspace/guozuyu/htp_models/Qwen3-1.7B`，BF16 base、SDPA、tied embedding、非重入gradient checkpointing。每个实验重新seed42加载相同base、mean-resizing新增token行并初始化LoRA和TrainableTokens；其余base冻结。LoRA覆盖q/k/v/o/gate/up/down projections，r16、alpha32、dropout0.05，LoRA及新增可训练行FP32。所有base配置和safetensors带SHA；工程和训练完全匹配，不接受换base/词表/任务/人口/model proof/code。

micro batch2，有效batch64；每个update不超过32个micro batches，尾update保留真实行数。损失为整个update所有answer+EOS位置的CE之和除以该update实际监督token数，非逐micro平均；prefix hidden state仍参与梯度传播，只在LM head选监督位置。无额外reconstruction/VQ/consistency loss或loss权重。AdamW lr5e-4、weight_decay1e-4、betas(0.9,0.999)、eps1e-8、clip_grad_norm1；warmup=ceil(总更新×0.05)，随后线性衰减。共享实现冻结在source inventory中。

| 城市 | 选中TRAIN | 每轮更新 | 尾update行数 | 两轮总更新 | 两轮样本访问 |
|---|---:|---:|---:|---:|---:|
| Chengdu | 51653 | 808 | 5 | 1616 | 103306 |
| Porto | 51377 | 803 | 49 | 1606 | 102754 |

这些数字只是未来生产预算，不代表已经训练。继承预算字段`full_samples_over_training`在本入口仅指两轮选中人口访问。

## 三种模式与工程门槛

`preflight`：CPU1线程，CUDA_VISIBLE_DEVICES为空。认证自己的RQ/全部语料终态，核对每个shard边界与首尾行、collator无截断、两轮完整排列/ID digest、最长context64及最长target64选择、实际token账目。可读取CPU RQ权重和哈希1.7B文件，但不加载1.7B模型，不forward/optimizer，无GPU时间。

`engineering`：自己的选中TRAIN上取64个最长context、64个最长target，稳定canonical索引打破tie，两组可重叠，不是正式训练的缩减人口。相同未来总更新预算的scheduler；第一组前2条eval比较dense与answer-only loss，rtol/atol2e-4。更新第一组保存step1全部状态，更新第二组；重新构造base/adapter并恢复step1 optimizer/scheduler/Python/NumPy/CPU/CUDA RNG，再重放第二组。要求adapter全部tensor rtol2e-4/atol2e-6、loss rtol/atol2e-4，新增token行必须真实更新且数值有限。2个逻辑更新、3个物理更新，明确`engineering_only=true`，不代表完成两轮或质量结论。

`full`：必须有自己的completed真实1.7B engineering与passed replay，严格对齐population/model/data order/token账目/配置预算/base与源码SHA，并验证工程产物路径及SHA。正式训练重新seed42初始化，不加载工程adapter作warmstart。两轮每个选中ID各出现一次，记录每update canonical索引与traj_id摘要、样本数、监督token数、LR、loss、梯度/耗时。每500update和每epoch写独立checkpoint（state包含adapter/optimizer/scheduler/RNG及contract），最终单独保存adapter/tokenizer/vocabulary及全部SHA。当前没有生产独立SFT终态，后续需要核对完整步骤、所有checkpoint及final adapter=epoch2才可生成。

GPU模式只有单物理卡显式参数，CUDA_VISIBLE_DEVICES必须完全匹配；共享逐GPU锁，进入execute后先查空闲，来源认证后在CUDA分配前再次查显存≤100MiB且利用率≤1%。外部启动器仍须启动前检查真实/proc声明和共享锁，不把import窗口当空闲。工程/训练GPU线程2。无自动队列、重试、resume、TEST或原全量入口；任何输出目录已存在则拒绝。先提交并clean Git，后实际启动；新worker真实argv/cwd/run.json确认后才写tracked报告。失败输出保留，修复需新提交与独立attempt，不能自动重启。

## 命令模板（当前未执行生产）

权威工作区4090s，准备显式同城同variant的来源路径和独立pilot10输出ID。given_route示例：

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage2_pilot10_sft_run --city chengdu --variant E3-c --task given_route --mode preflight --tokenizer "$PILOT_RQ" --manifest "$PILOT_POPULATION" --encoded "$NATIVE_CODES" --corpus "$PILOT_TASK" --verification "$TASK_TERMINAL" --output "$NEW_PREFLIGHT"
CUDA_VISIBLE_DEVICES="$IDLE_GPU" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --frozen python -m htp_reproduction.stage2_pilot10_sft_run --city chengdu --variant E3-c --task given_route --mode engineering --gpu "$IDLE_GPU" --tokenizer "$PILOT_RQ" --manifest "$PILOT_POPULATION" --encoded "$NATIVE_CODES" --corpus "$PILOT_TASK" --verification "$TASK_TERMINAL" --output "$NEW_ENGINEERING"
CUDA_VISIBLE_DEVICES="$IDLE_GPU" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --frozen python -m htp_reproduction.stage2_pilot10_sft_run --city chengdu --variant E3-c --task given_route --mode full --gpu "$IDLE_GPU" --engineering-run "$NEW_ENGINEERING" --tokenizer "$PILOT_RQ" --manifest "$PILOT_POPULATION" --encoded "$NATIVE_CODES" --corpus "$PILOT_TASK" --verification "$TASK_TERMINAL" --output "$NEW_TWO_EPOCH_PILOT_SFT"
```

destination改用本variant真实prefix80编码，增加`--matching`和`--labels`，不得用native替代。Porto和a/b均用自己的模型/来源，不改变seed或人口策略。生产输出/原tokens/模型仅远端，本地只镜像代码和小报告。

## 12项方法差异表

| 方法组成 | 旧全量SFT | 本10%入口 | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 整trip | 同城固定10%整trip | 数量变化 |
| 视图构造/覆盖 | native或prefix80 | 相同语义，先选ID | 人口变化 |
| 输入特征/单位 | 公开条件+token IDs | 相同文本/秒/编码语义 | 不变 |
| encoder/downsampling | 各variant完整训练来源 | 自身10% RQ；本SFT不改encoder | 参数来源变化 |
| token支持 | a近8点/b≤8点/c road occurrence | 沿各variant原语义 | 不变 |
| quantizer/codebook | 4层32/64/128/256×64 | 相同结构、自身10%参数 | 来源变化 |
| decoder/GPS时间锚点 | SFT不解码GPS | 不解码GPS，不补真值支持 | 不适用、无变化 |
| 初始化/冻结 | Qwen BF16base+FP32 LoRA/token行 | 同初始化，每实验seed42，工程不warmstart | 不变 |
| reconstruction/VQ loss | 无 | 无 | 不适用、无变化 |
| 新loss/权重 | answer+EOS CE/update实际token归一化 | 完全同式，无新loss | 不变 |
| 数据/超参数 | 原TRAIN两轮/有效64 | 选中TRAIN两轮，Ch1616/Po1606更新，其他同配置 | 人口/更新数变化 |
| 评估对齐/指标 | 全量来源终态+工程检查 | 自己的10%任务终态、canonical IDs和token账目；SFT终态待适配 | 来源门槛变化，无质量结论 |

## 验证范围与未完成项

74项相关测试15.26秒通过，1条既有Transformer nested-tensor优化提示。合成Arrow人口检验全部ID、boundary、缓存/损坏、source contract、extra TEST拒绝、真实两城样本数的seed42两轮排列和尾批。真实tiny-Qwen CPU训练65行两轮，每轮64+1，4次更新/130次访问，验证完整步骤、监督token数、LR、epoch checkpoint和精确adapter恢复；共享loss梯度/RNG回放另有CPU测试。CUDA前第二次资源拒绝使用stub，不宣称实测GPU。

两个端到端衔接测试使用上轮真实随机原架构CPU RQ编码与真实Qwen tokenizer，2条TRAIN/1条VAL，实际task writer、独立逐行终态和新SFT reader消费；生产100epoch/城市/cache或FMM/Git认证在夹具中替代。tiny-Qwen训练夹具的task终态/人口为合成，非1.7B生产训练；没有生产10%task、预检、工程、SFT或终态。没有验证GPU恢复或自动resume。自身SFT独立终态、10% VAL及其余阶段三/四仍待实施；公平比较和主指标/数值gate仍需先冻结，不能把组件通过记作小样本质量或正式假设结果。
