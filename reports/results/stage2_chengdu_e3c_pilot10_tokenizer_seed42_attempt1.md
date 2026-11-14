# 阶段二、三、四切换为10%小样本

用户最新确认：后续每个实验只跑10%，暂不做全量。18个原表实验组统一使用configs/stage234_pilot10.json；新协议docs/stage234_pilot10_protocol.md包含完整方法和12项差异表。所有旧全量队列已主动停止，旧ChE3c全量训练取消于21/100epoch、5435更新；epoch21 checkpoint已核验保留，非工程失败、非完成。

固定seed42整trip SHA256抽样，Chengdu TRAIN51653/VAL2605；Porto TRAIN51377/VAL2422。全变体/任务/视图共用同城ID，保留原TRAIN/VAL用户隔离；TEST封存。归一化仅fit选中TRAIN。manifest生产6bcf6aa，两城各15个文件SHA与确定性抽样重放通过，耗时15.017/14.569秒；TRAIN统计覆盖2971708/2211241点。原GPS/数组/权重均留远端。

实际执行：stage2_chengdu_e3c_pilot10_tokenizer_seed42_attempt2，生产Git07f1ae13910b315a8b9ccc34ab61fe66c643c4b5，GPU0；51653条TRAIN、100epoch/2600更新预算，快照2026-11-14T04:13:57.546017+00:00时20更新。新队列queue_stage2_pilot10_20261114_attempt2真实Python PID1193009，launch1，剩余5个tokenizer等待空闲卡；现0/8空闲（GPU0为本任务）。其余阶段的10%适配仍待完成，不代表全部实验已实现。

工程失败保留：两城E3-c pilot10 attempt1在配置深度guard处失败，耗时23.199/21.477秒，均CUDA前、0更新。修复真实Encoder.num_resolution检查并增加两城配置回归，07f1ae1；28测试12.96秒通过、5条原Transformer优化提示。显式E3-c attempt2，其余E3-a/b attempt1；队列遇新失败停止派发，不自动重试。没有覆盖失败输出、继承旧全量权重或声称小样本质量通过。

下一步：持续监控真实10%训练；继续适配自己的10% tokenizer编码、SFT、VAL和阶段三/四，沿原科学比较与泄漏控制。SFT预期Ch1616/Po1606更新，两轮micro2/有效64；并未实际启动。相同epoch或cap不表示相同实际token成本。Notion新看板18组+28运行=46唯一ID，23工程/数据完成、3工程失败、1全量取消、1pilot训练运行；正式假设结论0。

## 本记录

chengdu E3-c｜10% tokenizer attempt1（配置检查失败）

状态：failed；生产Git：6bcf6aa42001de6f99adc110313654618faabef7。

命令：`uv run --frozen python -m htp_reproduction.stage2_pilot10_train --city chengdu --variant E3-c --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --gpu 0 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3c_pilot10_tokenizer_seed42_attempt1`

输出：`/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3c_pilot10_tokenizer_seed42_attempt1`

Notion：https://app.notion.com/p/418c24a261be8197a98de6889f97b063?pvs=204

# 阶段二、三、四统一 10% 小样本协议

2026-11-14 用户明确：每个实验只用10%数据验证，暂不跑全量。此协议覆盖旧全量执行要求；18个原表实验名保持不变。旧结果保持原分母与来源，不重新标作pilot。当前配置为 `configs/stage234_pilot10.json`。

## 数据与选择

抽样单位是一整条trip，不删轨迹内GPS点，不以按时间截短或只跑10%更新代替抽样。在原冻结TRAIN/VAL内部各取floor(N/10)：Chengdu 51653/2605，Porto 51377/2422。原TRAIN/VAL车辆隔离继承；同城道路共享，不声称unseen-road或跨城泛化。TEST不选样、不做新推理或评价。源Parquet只读取traj_id/user_id元数据；完整processed TRAIN pickle会读入以取样，但只选中TRAIN拟合统计。

每条ID构造UTF-8字符串 `stage234_pilot10_seed42_v1|city|split|traj_id`，按SHA256字节升序（ID破同值）选择前floor(N/10)，再按traj_id升序存储。该固定seed42域不会随实验名、任务、视图或源文件顺序改变。所有18组与对照共用同城ID，先选trip再造prefix/采样视图；不得按匹配成功与否重新抽样，失败保留原分母。原prefix须先截floor(4N/5)原GPS独立FMM；逐trip匹配缓存可带SHA复用，不重用看过未来的完整路线代替prefix。

新输出 `artifacts/pilot10/stage234_<city>_pilot10_population_seed42_attempt1` 保存positions/raw_rows/traj_ids三个NPY每split和run.json；数组只留远端。manifest包含原冻结分区与输入SHA、选中计数、TRAIN-only均值/总体标准差、生产Git/命令/耗时。下游重放抽样并核对全部ID/数组SHA。模型输入归一化：原城市固定MBR不变；进度增量、dx/dy（度）的mean/std从选中TRAIN全部点计算，VAL只应用。统计、典型速度、学习边界、probe scaler等均只fit选中TRAIN。

## Tokenizer真实训练入口

`stage2_pilot10_train`支持E3-a/b/c；独立代码保留旧来源pin。E3-a调用原RQVAE整trip encoder三次stride2（有效latent ceil(N/8)，不是预切8点）；E3-b每road occurrence内最多8点块，E3-c每非空road occurrence一块，b/c仍是原Stage2BlockRQVAE。a与b/c的架构/因果/池化/decoder差异沿原stage2方法报告，不归因于唯一切分变量。四层RQ大小32/64/128/256、dim64；原GPS MBR输入、原全路线进度增量和dx/dy目标、原RQ objective不改。原Node2Vec来自静态路网，网络全模块从seed42重新初始化并训练；不加载旧full或工程RQ权重。新归一化只fit10%TRAIN。

原100epoch预算保留；每epoch全部选中TRAIN恰一次，尾样本保留，按seed42+epoch洗牌。logical rank512，最多4 rank/update，有效2048；内存microbatch≤64，点/attention资源阈值沿原stage2训练，单条超限报错而非丢弃。a的RQ分母是实际ceil(N/8) latent，b/c是非空块数；每rank重构按有效点数加权、RQ按有效latent/块加权，再均分当次有效rank数。FP32参数/BF16autocast，原配置optimizer/scheduler（解析后全字典存run），无新增loss/clip/early stopping。两城均26更新/epoch、2600更新总计。每epoch独立training.pt与SHA manifest，最后model.pt；无自动resume/重试。checkpoint只说明训练状态，不能替代独立终态和质量评价。

## SFT、评价与其他实验

统一10%身份同样用于SFT、E5及所有阶段三/四实验，不能从旧full SFT入口旁路。SFT保留2epoch、micro2、GAS32、有效64和原1.7B LoRA/loss协议；Chengdu1616更新（尾5），Porto1606（尾49）。真实1.7B工程检查仍先于各自正式pilot SFT。阶段四保留原7任务/1:1、2:1、1:2同总步数，不能把现有两任务当完成。probe/诊断/生成也只能用对应选中TRAIN/VAL，不允许GT点数/时间修复生成。相同100epoch、2epoch或1024cap不等于同实际token/计算预算；比较须记录实际输入/输出token、同步时间、失败coverage和预设科学指标。

当前真正可启动的是六个E3 tokenizer；pilot10编码/SFT/VAL和阶段三/四适配尚待实现，旧full-only断言保留且不能绕过。所有18组的数据政策已切换，并不代表18组已实现或跑完。小样本选择/调参只能形成探索结论，不作全量/多seed/正式TEST结论。

## 调度与历史

原7队列已核对真实argv/cwd且无活跃子进程后SIGTERM，分别保留policy_change_10pct_20261114.json。旧ChE3c full取消时完成21/100epoch、5435更新，保存取消前run副本和cancellation_10pct_policy.json；原epoch21文件167325961字节，SHA975f88be1f2399e7f2248450a20739200038da97754f3f0ad181d5799f829311。没有删除或覆盖已完成/失败产物，没有恢复或训练此checkpoint。

新queue_stage2_pilot10每30秒调度两城E3-a/b/c，共6个唯一attempt1。只用≤100MiB且≤1%空闲卡，逐GPU共享锁、父进程启动前复查、worker CUDA前复查；/proc真实argv声明GPU即预留。任何输出/launch已存在均不自动重试。新worker真实argv/run.json确认后才提交tracked报告，避免clean-Git导入窗口冲突。原7队列停用属于政策变更，不能按“队列消失”修复。旧全量结果不可作为10%对照。

## 12项方法差异表（相对原阶段二同变体全量）

| 方法组成 | 原全量 | 本轮10% | 变化 |
|---|---|---|---|
| 样本物理单元 | 整trip | 同为整trip，轨迹内部点完整 | 否 |
| 视图构造与覆盖范围 | 全冻结TRAIN/VAL | 选中10%trip，内部视图规则保持 | 是：人口范围 |
| 输入特征与单位 | MBR经纬度；进度增量和dx/dy度 | 同特征；z-score仅选中TRAIN拟合 | 是：统计来源 |
| encoder/downsampling | 对应E3-a/b/c实现 | 同变体实现，a仍原三次stride2 | 否 |
| token 时间/空间支持 | a原stride；broad8；c整road | 与对应变体相同 | 否 |
| quantizer/codebook | 原4层RQ32/64/128/256 dim64 | 相同 | 否 |
| decoder 与输出时间锚点 | 对应原重构/生成协议 | 相同；此次只训练，未GPS生成 | 否 |
| 初始化与冻结模块 | 原constructor+Node2Vec | 同seed42重新初始化，不加载full模型 | 新独立初始化 |
| reconstruction/VQ loss | 点均值重构+RQ均值 | 相同分母加权；a按latent数、b/c按块数 | 否 |
| 新增loss与权重 | 无 | 无，不适用 | 否 |
| 训练数据与超参数 | 全TRAIN100epoch，SFT2epoch | 10%TRAIN同epochs；实际更新数下降 | 是：样本/更新数 |
| 评估对齐与指标 | 完整VAL，TEST未放行 | 10%VAL同指标；TEST封存 | 是：人口/结论范围 |

## 可复现命令

```sh
uv sync --frozen
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen pytest -q tests/test_stage234_pilot10.py tests/test_stage2_training.py tests/test_stage2_native_data.py
uv run --frozen python -m htp_reproduction.stage234_pilot10 --city chengdu --output artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1
uv run --frozen python -m htp_reproduction.stage234_pilot10 --city porto --output artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1
uv run --frozen python -m htp_reproduction.queue_stage2_pilot10 --output artifacts/queues/queue_stage2_pilot10_20261114_attempt1/runtime
```

每个GPU worker的具体CUDA_VISIBLE_DEVICES/manifest/output在其launch.json和run.json记录。当前26项测试13.25秒通过（3条既有Transformer提示），包含真实原RQVAE三变体CPU更新、精确样本数/顺序无关性/不改变原数组和损失分母；不是完整100epoch/GPU或SFT验证。实际运行另记真实产物。

## 工程失败与显式修复

生产6bcf6aa的两城E3-c pilot10 attempt1均在模型构造/CUDA前失败：depth guard把len(ch_multi)=4误当成三个实际下采样阶段；真实Encoder.num_resolution=len(ch_multi)-1=3。无优化器更新，无模型质量结论。两个失败run/log原样保留。修复改为构造真实模型后检查encoder.num_resolution，补两城真实配置回归、原CPU三变体更新仍经过该构造函数。修复先Git提交，再显式E3-c attempt2（b/a仍未运行attempt1）；新queue attempt2遇任一子任务失败停止派发，不自动递增attempt。manifest生产代码不变、ID/统计/SHA不变。
