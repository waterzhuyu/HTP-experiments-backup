# 最新：用户改为10%后主动取消全量续跑

2026-11-14 11:59 +08，21/100epoch、5435更新，原epoch21 checkpoint保留且SHA已核验。取消证据为本run/cancellation_10pct_policy.json；不作为10%训练或完成结果，原方法与历史记录如下。

## 08:48 最新真实进度（2026-11-14 Asia/Shanghai）

14/100epoch、3760更新，epoch15已覆盖446464。worker398399/父uv398396、两个loader与GPU0进程实查相符，训练源码SHA不变。epoch14完整516534唯一TRAIN、9079microbatch、1698.889586秒，loss1.3100441131（recon1.3000729917+RQ0.0099711225）。checkpoint167325961字节、实际SHA `b4c9c5ee322f136df79bff333dfd415e350590bf2b84d6e17e7494a9214a8455` 与manifest一致；未重载tensor/resume。完整快照 `reports/stage3_e5_generation_runtime_snapshot.json`。不是最终质量，以下保留历史。

## 首epoch已完成并核验（2026-11-14 02:14 Asia/Shanghai）

完整516534条TRAIN恰好一次；253updates、1741.133秒，平均训练loss1.924183（recon1.908096+RQ0.016087）。已进入第2/100epoch。checkpoint167325961字节，SHA `f219771612ccd9a26514e6bb447a05d7dbb494235965116849b69a0739688d9a`；620模型state、613optimizer参数可读取，递归2462个tensor浮点全有限；scheduler及所有RNG状态俱在。详见 `reports/stage2_chengdu_e3c_epoch001_verification.json`。未验证resume，不是H2质量结论。以下启动快照保留为历史。

## 当前状态：全量训练运行中

本轮ID `stage2_chengdu_e3c_full_tokenizer_seed42_attempt1`；Git `83ecaeb305a7e41c688956775a059730ea76c19e`（训练实现a9d0227，向量化修复f1467a5）。GPU0，uv398396 / worker398399已用真实argv核验；20/25300 optimizer updates，epoch 1/100，已见40960条不重复TRAIN，loss=1.988451，梯度范数=2.409752，峰值allocated 4509.566MiB。该数值是进度快照，不是最终质量指标。

完整TRAIN 516534条已认证；全量单trip容量预检通过，不删样本。最大单trip padding/cross/self/road计数：`{"padded_points":2967,"cross_pairs":231768,"self_pairs":229276,"road_pairs":19321}`。原初始化encoder SHA256 `e0bbfde6e5158cce790c27db62119383622165e4ec314d059d4d37a96c36c522`；原初始化第一码本 SHA256 `5e744715d51a2fb66b6123840f8bbc867cc8b8b484704a78cc03da7b8be347c2`；道路embedding SHA256 `40ea1f4248cbb6f71ad4cb6ed3df3796820ef7226b53c0c871578b20a127e7ad`。原始初始化、全部可训练；不加载baseline RQ或2步工程checkpoint。

100epoch、seed42、4×512逻辑batch，物理micro≤64且按padding预算拆分；每种loss按自身点数/块数分母累积，尾批不重复。AdamW1e-4/wd.01/betas(.9,.999)/eps1e-8，cosine100epoch、warmup10epoch/1e-6、lr_min1e-5；当前首epoch lr1e-6。BF16/FP32，无clip；不是低预算pilot。8项新增训练控制检查及既有数据/向量化检查共18项通过；2项队列scope/资源门槛检查通过。

源代码/数据SHA、完整解析配置、归一化与进度写入 `reports/results/stage2_chengdu_e3c_full_tokenizer_seed42_attempt1.json` 镜像和远端实时 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3c_full_tokenizer_seed42_attempt1/run.json`。训练日志 `artifacts/queues/stage2_chengdu_e3c_full_tokenizer_seed42_attempt1/worker.log`。每epoch独立保存model/optimizer/scheduler/RNG与SHA；首epoch未完成时没有宣称checkpoint完成。此run完成也不等于H2通过，需后续完整评价。

```sh
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --frozen python -m htp_reproduction.stage2_train --city chengdu --variant E3-c --gpu 0 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3c_full_tokenizer_seed42_attempt1
```


范围：直接执行Notion阶段二新方案，不恢复独立HTP复现。完成本训练只证明新tokenizer完成100epoch；H2还需全VAL/TEST重构、前缀先裁GPS再匹配编码的目的地任务、LLM生成和同预算评价。阶段三/四尚不能据此宣布完成。

## 数据、输入与模型

完整冻结TRAIN：Chengdu516534，Porto513770；VAL26058/24223、TEST60288/59778均不参与本训练。source SHA链和每个trip身份、route SHA、GPS/time/目标长度在运行前认证。native道路出现使用既定earliest对齐，Porto TRAIN有1条多解保留标记，绝不删除；latest敏感性待评价。native缓存不用于prefix。每个epoch验证全部TRAIN恰好出现一次，不丢尾批，不跨split抽样。

整trip内部切非空road occurrence：E3-b每块最多8个原始点，路段边界截断；E3-c每个road occurrence一块，暂不细切。保留所有点，不插值/补点；空路段仍在完整路线条件与后续交错序列内，训练无GPS的空块不产生RQ向量。E3-c时长16桶规则不变，但此重构训练以真实点数/观测位置解码，不能作生成结果。

输入为原固定MBR归一化经纬度：Chengdu lon[103.92,104.21]、lat[30.56,30.79]；Porto按认证原配置，实际范围存run.json。目标保持原TRAIN z-score下的全trip累计progress增量Δp及经纬度偏移dxy（度）；块首不重置Δp。时间是秒，仅定义块时长，不作为新增encoder特征。完整route含原road ID的+1 padding索引、原Node2Vec128和固定MBR道路几何。

encoder hidden64、倍率[1,2,2,4]、每级2个Resnet块、3次kernel3/stride2、原7层注意力，卷积块内，注意力同trip `key_block<=query_block`。每块ceil(n/8)个256维latent有效均值→原256到64线性→RQ4层[32,64,128,256]×64、欧氏距离argmin、原残差/straight-through与beta.25。decoder重复原64到256投影ceil(n/8)次，以真实n的3个奇偶bit恢复点数；原道路4层Transformer、原所有decoder和progress/dxy回归头，块内卷积与padding修复保留。向量化索引等价性已由真实BF16输出和613个参数梯度逐值核验。

## 初始化与冻结

严格从seed42的原RQVAE构造函数初始化，载入同城原Node2Vec road embedding；encoder、RQ、decoder、road embedding/Transformer、回归头全部可训练，没有冻结模块或新增参数。**不载入已经训练100epoch的RQ，也不载入任何2步工程检查权重。** run.json保存原始初始化encoder与第一层码本tensor SHA、道路embedding SHA。原100epoch RQ仅用于已有工程检查和E3-a对照。

## 损失与梯度累积

保持原4×512逻辑trip batch（通常有效batch2048），在单卡用最多64条的物理microbatch累计。随机shuffle后每512条组成一个逻辑rank；只在该rank内部按最大块长/路线长度稳定排序以控制padding，未改变逻辑batch的样本集合。每4个rank才更新一次，最后不足4个rank按实际数量平均。

对逻辑rank r：`L_r = mean_points(Δp误差²) + mean_points_and_2dims(dxy误差²) + mean_blocks(RQ_loss)`。RQ loss为4层前缀量化和的 `[MSE(stopgrad(z),q_≤j)+.25*MSE(z,stopgrad(q_≤j))]` 平均。

micro m反传：`[(P_m/P_r)*L_recon,m + (B_m/B_r)*L_RQ,m]/R`，其中P为真实点数、B为非空块数、R为本次update实际逻辑rank数量。不能直接平均microbatch loss，否则变长样本会改权重。原4GPU也是先各rank内部平均再rank等权平均；这里模拟该归约。dropout随机消耗顺序、shuffle顺序不声称与旧4GPU逐位相同。旧DDP尾部曾重复补齐少量样本，本轮保留真实尾批且不重复；这是明确的训练实现差异，不隐瞒为完全相同。

## 训练预算与资源

100epoch、单seed42，不早停、不做多seed。AdamW与上游一致：lr1e-4、betas(.9,.999)、eps1e-8、weight_decay.01；CosineLRScheduler t_initial100、warmup_t10、warmup_lr_init1e-6、lr_min1e-5、原默认warmup_prefix。每epoch开头scheduler.step(epoch)，首epoch lr1e-6。BF16 autocast、FP32参数、无梯度裁剪；每次更新前检查梯度范数有限。保持原默认cuDNN选项并记实值。DataLoader2个CPU worker、每worker1线程、prefetch2、pin_memory、无drop_last。shuffle每epoch固定42+epoch，便于后续恢复验证。

microbatch策略固定：最多64trip；非空block数×最大block点数≤32768；相应cross-attention对数≤8,000,000、block self-attention对数≤4,000,000；trip数×最大route长度平方≤2,000,000。运行前扫描完整TRAIN确认每条都能单独满足策略；不满足即报错，不丢轨迹。该策略降低padding引起的显存峰值，实际峰值仍须监控，不声称静态估计是严格显存上界。

只有显存≤100MiB/利用率≤1%的卡可启动；逐GPU flock和CUDA分配前复查。GPU0上的Chengdu E3-c先启动；其余变体等待独立空卡，可并行，不能在忙卡上共跑。

## 保存与判定

每5次optimizer更新持久化progress，前3次逐次保存。每epoch检查全TRAIN唯一覆盖，记录loss、真实trip数、码本各层hit histogram、时长、lr和GPU显存。每epoch独立checkpoint目录，含model、optimizer、scheduler、Python/NumPy/Torch/CUDA与shuffle RNG；完成标记带SHA。最后独立model.pt。当前提供完整epoch边界状态但未实现/验证resume，不将其称为已验证可恢复。失败保留所有产物，用独立attempt处理，不能覆盖本次输出。

完成训练的门槛是100epoch、完整分区每epoch零重复/零遗漏、全部loss和更新梯度有限、完整checkpoint链；训练loss不是生成改进证据。E3-a已完成RQ不重跑；后续成对评价须说明旧DDP尾部和随机次序差异、实际平均token数和推理耗时。H2原门槛保持：同平均token或推理预算下E3-c生成平均下降≤5%、目的地不低于E3-a。

命令模板：

```sh
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --frozen python -m htp_reproduction.stage2_train --city chengdu --variant E3-c --gpu 0 --output artifacts/runs/chengdu/stage2_chengdu_e3c_full_tokenizer_seed42_attempt1
```

## 强制方法变化表

| 组成 | 原E3-a资产 | 本轮E3-b/c | 变化 |
| --- | --- | --- | --- |
| 样本单元 | 完整trip | 同trip内路段块 | 内部组织变化 |
| 视图/覆盖 | full_native | 同完整冻结TRAIN，原始点全部覆盖 | 本轮不做prefix |
| 输入/单位 | MBR lon/lat；z-score Δp/dxy | 相同 | 不变 |
| encoder/downsampling | 全局注意力与跨位置卷积 | 同权重形状，块内卷积/块因果/有效latent均值 | 多项同时变化，不能只归因于切分 |
| token支持 | 约每8点latent，原感受野全局 | b≤8点且截路段；c整road occurrence | 变化 |
| quantizer | RQ4×32/64/128/256，dim64、beta.25 | 相同 | 仅量化单元改为块 |
| decoder/时间 | 原整体解码、真实长度 | 原模块分块、padding修复，真实观测支持 | 仅训练重构，未做生成GPS评价 |
| 初始化/冻结 | 原seed42构造与Node2Vec | 相同构造，全部可训练，无RQ暖启动 | 不变 |
| reconstruction/RQ loss | rank内点/latent均值，再rank均值 | rank内点/块均值；micro按两种分母分别加权 | RQ单位变化，累积不改变目标 |
| 新增loss | 无 | 无 | 不变 |
| 数据/超参数 | 全TRAIN、100epoch、4×512、BF16、AdamW/cosine | 相同完整预算；单卡模拟逻辑rank，尾部不重复，微批排序/dropout次序不同 | 明确实现差异 |
| 评估/指标 | 原八指标等 | 本run仅训练日志/全覆盖/有限性；正式生成/理解后续 | 不声称H2已检验 |

