# E-quant 固定 10% 码率与重建对照

两城按 seed42 使用同一固定整 trip TRAIN/VAL，成都 51,653／2,605，Porto 51,377／2,422，TEST 封存。训练程序支持 E3-a、E3-b、E3-c，正式配对在同一固定底座内执行。当前先在已具有其他阶段三对照的 E3-c 上测冻结 RQ 基线。该动作不预定阶段二最终选择。

| 方法组成 | 同一 E3 底座的原 RQ | VQ512 | FSQ512 |
| --- | --- | --- | --- |
| 样本物理单元 | 整 trip；固定支持 | 相同 | 相同 |
| 视图与覆盖 | 原生点与时刻；保留全部选中整 trip | 相同 | 相同 |
| 输入与单位 | 原 E3 GPS 坐标按固定 MBR 归一化，百分比和二维偏移使用选中 TRAIN 的固定均值方差 | 相同 | 相同 |
| encoder/downsampling | E3-a 原三次下采样，每步近似每 8 点；E3-b/c 保留同一 E3 变体的道路块编码和原 stride | 相同；seed42 同一初始 stem | 相同；seed42 同一初始 stem |
| token 支持 | E3-a 原点数支持；E3-b 按同道路 occurrence 的最多 8 点，E3-c 按同道路 occurrence 的原块支持。真实边界与时刻不改 | 对每个同一有效支持输出一个 ID | 对每个同一有效支持输出一个 ID |
| quantizer/codebook | 64 维，4 层 32/64/128/256，26 bits/支持、4 个代码符号 | 原 HTP 单层 512×64 学习码本，欧氏最近邻和 straight-through，9 bits/支持、1 个符号 | 64→3→64 映射，8³ 标量格点，直通 round，按混合进制得到 512 个 ID，9 bits/支持、1 个符号 |
| decoder 与输出时间锚点 | 原预测沿程百分比与二维偏移；冻结 VAL 使用真实道路、支持点数与原时间对齐，按同一道路几何投回 GPS | 相同 | 相同 |
| 初始化与冻结 | 上游构造 seed42 和原 Node2Vec 道路权重，重新训练所有原端到端模块 | 先完整构造基线再替换量化器，编码器和解码器初态相同；训练所有模块 | 同左；FSQ 投影是新增可训练参数 |
| reconstruction/VQ loss | point-mean percent MSE 加二维位移 MSE；四层的 VQ 重构与 0.25 commitment 按原代码 | point-mean 重构原样；单层 VQ 和 0.25 commitment 按原代码 | point-mean 重构原样；量化器损失为零 |
| 额外损失和权重 | 无 | 无 | 无 |
| 训练与超参 | logical rank 512，至多四个 rank 每更新，尾批不重复；100 epochs，每城 2,600 更新。AdamW lr 1e−4、cosine 最小 1e−5、10 epoch warmup 由 1e−6；CUDA BF16 autocast、FP32 参数 | 与原 RQ 一致；保留 1/25/50/75/100 轮状态 | 与 VQ 一致 |
| 对齐与指标 | 完整冻结 VAL 逐 trip 和逐点对齐，GPS、s/l RMSE、每个支持和每条轨迹的名义码率、逐层和 tuple 熵及最大份额 | 相同。重建不使用 LLM；后续生成输入及其实际 token 成本独立记录 | 相同 |

相同训练预算指相同的物理整 trip、每轮集合、optimizer 更新数、重建损失与调度。每个逻辑 rank 的重建按点数、量化项按有效支持数取均值，再对当前更新内的 rank 等权。VQ 与 FSQ 的固定码率同为每支持 9 bit；原 RQ 基线为 26 bit。比较 RQ 时容量和符号数同时改变，VQ 与 FSQ 同码率的差别还包含量化损失和参数化结构。权威 VAL 率失真文件只统计量化通道的逻辑代码数和比特，不是 Qwen 的实测总长度或生成速度。

## 真实 TRAIN 输入与优化路径检查

基于运行 Git `ae8c2a8`，在两城各取固定 TRAIN 的前四个 canonical 原生轨迹。使用对应底座的原形状、路网、点数/块数与实际 AdamW，每个城市×底座×量化器在 CPU 各做一次真实优化。比较 VQ、FSQ 与未替换 RQ 的初始 conv 权重，SHA 均为 `e0bbfde6e5158cce790c27db62119383622165e4ec314d059d4d37a96c36c522`，也与已训练阶段二 E3-c 的初始权重记录一致。两种量化器均更新了共享 encoder；真实输出的单码数均等于实际有效支持数。

| 城市 | E3 底座 | TRAIN 轨迹 | 点 | 每种量化器观察到的支持 | VQ 使用码 | FSQ 使用码 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 成都 | E3-a | 4 | 181 | 24 | 11 | 6 |
| 成都 | E3-b | 4 | 181 | 69 | 12 | 4 |
| 成都 | E3-c | 4 | 181 | 69 | 12 | 4 |
| Porto | E3-a | 4 | 125 | 18 | 11 | 5 |
| Porto | E3-b | 4 | 125 | 90 | 17 | 8 |
| Porto | E3-c | 4 | 125 | 90 | 17 | 8 |

上述使用码数和损失仅用于一次优化的工程检查，正式码本健康指标以完整冻结 VAL 的汇总为准。运行命令如下。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 ionice -c 2 -n 7 uv run --frozen python - <<'PY'
from pathlib import Path
import hashlib,json
import numpy as np
import torch
from htp_reproduction.stage234_pilot10 import PilotNativeDataset
from htp_reproduction.stage3_equant_pilot10_train import (CODE_COUNT, METHODS, VARIANTS, MicrobatchPolicy,
    TrainingCollator, code_statistics, geometry_bank, get_optimizer, models, train_rank)

torch.set_num_threads(1)
device=torch.device('cpu')
for city in ('chengdu','porto'):
    d=PilotNativeDataset(city,Path(f'artifacts/pilot10/stage234_{city}_pilot10_population_seed42_attempt1'),'train')
    cfg=d.source['cfg']
    bank,sizes=geometry_bank(d.source)
    emb=torch.load(d.source['data']/'road_emb_128d.pt',map_location='cpu',weights_only=True)
    source_rows=[d[i] for i in range(4)]
    for variant in VARIANTS:
        group=TrainingCollator(variant,cfg['mbr'],d.source['prepared']['normalization'],bank,sizes,MicrobatchPolicy())(source_rows)
        shared={}
        for method in (None,*METHODS):
            base,model=models(cfg,emb,variant,method)
            before=base.encoder.conv_in.weight.detach().clone()
            digest=hashlib.sha256(before.numpy().tobytes()).hexdigest()
            shared[method]=digest
            if method is not None:
                if digest!=shared[None]:
                    raise ValueError('Common RQ and alternative encoder initializations differ')
                opt=get_optimizer(model.parameters(),cfg['optimizer'])
                histogram=torch.zeros(CODE_COUNT,dtype=torch.long)
                loss=train_rank(model,group,1,device,histogram,amp=False)
                opt.step()
                if torch.equal(before,base.encoder.conv_in.weight) or not np.isfinite(loss):
                    raise ValueError('Real optimizer did not update common encoder')
                stats=code_statistics(histogram.numpy())
                if stats['observed_codes']!=group['total_blocks']:
                    raise ValueError('Single-code support count differs')
                print(json.dumps(dict(city=city,variant=variant,quantizer=method,training_rows=len(group['raw_rows']),
                    physical_points=group['total_points'],supports=stats['observed_codes'],
                    used=stats['used_codes'],loss=loss,shared_initialization=digest)),flush=True)
                del opt
            del model,base
    d.source['evidence'].recheck()
PY
```

## 固定 VAL 评价输出

运行 Git `e9954d5` 的评价程序接受原 RQ 终态或同一底座同预算的 VQ/FSQ 收据。两城 E3-c 的原 RQ 终态已进入 CPU 码率和重建评价。日志与权威运行状态分别为 `artifacts/logs/stage3_<city>_e3c_pilot10_equant_rq_rate_distortion_seed42_20261122_attempt1.log` 和 `artifacts/diagnostics/stage3_<city>_e3c_pilot10_equant_rq_rate_distortion_seed42_20261122_attempt1/run.json`，以实际回执判定终态。VQ 和 FSQ 的完整 GPU 拟合、正式 VAL 对照及生成结果仍待执行。

## RQ 基线首轮失败与重跑

两城首轮均在冻结 VAL 身份校验停止。`PilotNativeDataset` 的 `source.ids` 保留全量父分区，固定 10% 真正请求由选中 `records` 与已认证模型的 canonical VAL ID 给出。首轮未进入解码，无评分。Git `b56f492` 只修正身份比较与最终覆盖检查，原 checkpoint、TRAIN 归一化、验证集、算法和重建指标均沿用。测试提交 `5794c2d` 对比选中和父索引，并与既有量化、解码测试合计 23 项通过。

- chengdu attempt1，Git `e9954d53328d3361c904a43c1b9d3d529d189295`，权威路径 `artifacts/diagnostics/stage3_chengdu_e3c_pilot10_equant_rq_rate_distortion_seed42_20261122_attempt1/run.json`。失败终态 SHA-256 `4567fb81af987926a84d1db802f531251a864c9ecdab265aeb72cd5a31611962`。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 ionice -c 2 -n 7 uv run --frozen python -m htp_reproduction.stage3_equant_pilot10_eval --city chengdu --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --output artifacts/diagnostics/stage3_chengdu_e3c_pilot10_equant_rq_rate_distortion_seed42_20261122_attempt1
```

- chengdu attempt2，Git `b56f492411df8633fd365933aeebb018ca724632`，权威路径 `artifacts/diagnostics/stage3_chengdu_e3c_pilot10_equant_rq_rate_distortion_seed42_20261122_attempt2/run.json`。运行状态以该路径的终态为准。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 ionice -c 2 -n 7 uv run --frozen python -m htp_reproduction.stage3_equant_pilot10_eval --city chengdu --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --output artifacts/diagnostics/stage3_chengdu_e3c_pilot10_equant_rq_rate_distortion_seed42_20261122_attempt2
```

- porto attempt1，Git `e9954d53328d3361c904a43c1b9d3d529d189295`，权威路径 `artifacts/diagnostics/stage3_porto_e3c_pilot10_equant_rq_rate_distortion_seed42_20261122_attempt1/run.json`。失败终态 SHA-256 `ed5f00c386c629d20e38591c7adf3d618c1f1b01319f360ede76b904f293c23c`。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 ionice -c 2 -n 7 uv run --frozen python -m htp_reproduction.stage3_equant_pilot10_eval --city porto --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --output artifacts/diagnostics/stage3_porto_e3c_pilot10_equant_rq_rate_distortion_seed42_20261122_attempt1
```

- porto attempt2，Git `b56f492411df8633fd365933aeebb018ca724632`，权威路径 `artifacts/diagnostics/stage3_porto_e3c_pilot10_equant_rq_rate_distortion_seed42_20261122_attempt2/run.json`。运行状态以该路径的终态为准。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 ionice -c 2 -n 7 uv run --frozen python -m htp_reproduction.stage3_equant_pilot10_eval --city porto --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --output artifacts/diagnostics/stage3_porto_e3c_pilot10_equant_rq_rate_distortion_seed42_20261122_attempt2
```

后续 VQ512/FSQ512 训练使用空闲物理 GPU。当前 CPU 真实一步结果用于验收执行路径，共同 E3-c 底座的正式量化器训练与生成比较待执行。

## 原 RQ 两城冻结 VAL 完成

E3-c 重跑均完成。同一冻结 seed42 10% 整 trip 原生支持，分别覆盖 Chengdu 的 2,605 条与 Porto 的 2,422 条。独立校验原 per-trip 文件 SHA、canonical VAL IDs、逐条代码宽度和比特数，并按点数重新聚合 GPS 和 s/l 的 MSE，重算的 RMSE 与 run 值一致。

| 城市 | VAL trip | 点 | 有效支持 | GPS RMSE (m) | s RMSE (m) | l RMSE (m) | 代码符号/轨迹 | tuple 熵 (bits) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| chengdu | 2605 | 148462 | 51674 | 622.738855 | 224.587235 | 244.826535 | 79.345873 | 14.081492 |
| porto | 2422 | 101905 | 59306 | 351.080374 | 131.635541 | 166.542306 | 97.945500 | 13.713026 |

两城均为每支持 4 个代码符号、名义 26 bit。tuple 熵为 VAL 经验分布统计；生成码率和吞吐需实测。后续将等码率 9-bit 的 VQ 和 FSQ 与原 RQ 同预算配对报告，单次 CPU 更新不计为正式量化器训练。

- `artifacts/diagnostics/stage3_chengdu_e3c_pilot10_equant_rq_rate_distortion_seed42_20261122_attempt2/run.json`，运行 Git `b56f492411df8633fd365933aeebb018ca724632`，SHA-256 `12e613891f1ddec9b3f0016054f85961fbb35e945d42e3c7bebe638013d0b353`。
- `artifacts/diagnostics/stage3_porto_e3c_pilot10_equant_rq_rate_distortion_seed42_20261122_attempt2/run.json`，运行 Git `b56f492411df8633fd365933aeebb018ca724632`，SHA-256 `fd292e43bf100c516b802c1b43a84bc9539e3c99ff11a537715e5f4ca24befb3`。

## E3-a 原生训练和跨机交接

当 4090s 在用时，3090s 可以先执行 VQ512 或 FSQ512 的 100 轮原生全 TRAIN 拟合。两城固定 seed42 输入与训练的 58 个源代码、配置和锁文件已逐项比较，清单摘要 SHA-256 均为 `039ecf48fc787c68d13c6c3ecda75a1958a6542fe2a2cfca0952e5f39db23470`。两城原生输入已通过正式加载，3090s 的训练 revision `d41e767a6e65126b658cc99a523a6c4dbe6d34d9` 已在 4090s 保留为可验证的 Git 对象。训练入口 Git 为 4090s `9cc68e8144182eac980f9b3e6d05966556f65588` 和 3090s `d41e767a6e65126b658cc99a523a6c4dbe6d34d9`。

```sh
bash scripts/run_stage3_equant_pilot10_native.sh --check CITY vq512 GPU ATTEMPT
bash scripts/run_stage3_equant_pilot10_native.sh CITY vq512 GPU ATTEMPT
python3 scripts/transfer_stage3_equant_native_fit.py --native-fit NATIVE_FIT_DIR
bash scripts/run_stage3_equant_pilot10_arm_4090s.sh --native-fit NATIVE_FIT_DIR NATIVE_FIT_SHA --prepare-only CITY E3-a RQ_CORPUS RQ_CORPUS_SHA vq512 0 ATTEMPT
bash scripts/run_stage3_equant_pilot10_arm_4090s.sh --native-fit NATIVE_FIT_DIR NATIVE_FIT_SHA CITY E3-a RQ_CORPUS RQ_CORPUS_SHA vq512 GPU ATTEMPT
```

传输 Git `d859f9451e3686c398865af488294eac2ff495e2` 只接纳完成 100 轮、2,600 更新和真实 GPU 运行的 E3-a VQ/FSQ 拟合，逐个校验 1/25/50/75/100 轮 checkpoint、终态模型和训练账本。接续 Git `1cf5c516666087dd0b8b435429d7b5f5b7090e96` 可以使用同一原生输出的 SHA 先以 CPU 做冻结 VAL 率失真以及共同词表给定路线语料，随后在 GPU 空闲时运行 SFT 与生成。预检核对了两城方法和 RQ 对照输入，且拒绝将 RQ 权重当作 VQ 候选与缺候选时预先评分。正式候选拟合和跨机权重交接仍待获得空闲 GPU。

## 2026-12-01｜E3-a 冻结 VAL 原生率失真与给定路线结果

当前正式比较采用 E3-a。沿用文首十二项方法差异表的 E3-a 设定。两个城市分别从各自原始 TRAIN/VAL 内按 seed 42 选择原生整趟的固定 10%。Porto TRAIN 51,377、VAL 2,422，Chengdu TRAIN 51,653、VAL 2,605。原生率失真在冻结道路、原生点支持及秒级时间上逐轨迹逐原点配对，GPS RMSE 以有效点求均方根。本节的三个量化器都使用各自的端到端训练权重。名义位数按运动码固定宽度计算。模型实际 token 和 GPU 耗时另列。TEST 封存。

给定路线比较以每条冻结请求的公开道路序列为模型条件，生成上限为 256 token，batch 16。相同 Qwen3-1.7B 冻结 BF16 骨干、共享词表与训练课表。两轮 LoRA SFT，microbatch 2、累积 32、有效批 64。AdamW 5e−4，weight decay 1e−4，β 0.9/0.999，ε 1e−8，裁剪 1，5% warmup 后线性衰减。LoRA r16、α32、dropout 0.05，目标 q/k/v/o/gate/up/down。新增词行以 mean resize 初始化。损失为答案与 EOS 位置交叉熵总和除以该步实际监督 token。Porto 每臂 1,606 步和 102,754 次样本曝光。实际 token 数会随量化符号格式变化，VQ512 与 FSQ512 的监督与上下文预算相同。

生成解码以公开路线为锚，点数由生成长度位与运动码数恢复。各臂冻结解码器将沿程与二维偏移映射为 GPS，时间采用 Chengdu 10 秒、Porto 15 秒的固定原生节奏，从相对 0 秒起算。生成失败留在全请求分母。空间指标使用生成几何，速度、停留和点数的扩充直方图保留所有请求。生成给定路线与原生重建的误差各有对应的对齐和分母。

### Porto 三臂正式配对

| 指标 | RQ | VQ512 | FSQ512 |
| --- | ---: | ---: | ---: |
| 原生 GPS RMSE（m） | 193.536 | 246.608 | 198.911 |
| 名义运动码位数／支持 | 26 | 9 | 9 |
| 观察到的联合 tuple／单码数 | 6,836 | 11 | 443 |
| 经验码熵（bit／支持） | 11.5560 | 2.7597 | 8.1653 |
| 给定路线可解码数 | 2,422 / 2,422 | 2,422 / 2,422 | 2,422 / 2,422 |
| 平均输出 token | 49.6284 | 32.5549 | 32.5363 |
| 生成 PR-W（m） | 4.071528 | 4.103353 | 4.008117 |
| 速度 JSD | 0.053183 | 0.081332 | 0.039468 |
| 最长停留 JSD | 0.403868 | 0.487642 | 0.291751 |
| 点数 JSD | 0.0004400 | 0.0000473 | 0.0004527 |
| 每轮 SFT 监督 token | 2,594,420 | 1,698,578 | 1,698,578 |
| 每轮 SFT 未补齐上下文 token | 16,422,589 | 15,526,747 | 15,526,747 |
| 盲推 GPU 小时 | 0.304692 | 0.196437 | 0.209506 |

Porto 在相同 9 bit/支持下，FSQ 相对 VQ 的原生 GPS RMSE 低 47.697 m，生成 PR-W、速度 JSD 和最长停留 JSD 也更低。FSQ 相对 RQ 的原生 GPS RMSE 高 5.375 m，平均生成少 17.0921 token。给定路线覆盖均为 100%。这些结果描述 seed 42 的同城冻结 VAL。

### Chengdu 原生三臂与已评分的生成臂

| 指标 | RQ | VQ512 | FSQ512 |
| --- | ---: | ---: | ---: |
| 原生 GPS RMSE（m） | 363.355 | 414.490 | 401.070 |
| 名义运动码位数／支持 | 26 | 9 | 9 |
| 观察到的联合 tuple／单码数 | 10,984 | 14 | 489 |
| 经验码熵（bit／支持） | 12.8117 | 3.2712 | 8.2980 |

| 指标 | RQ | VQ512 |
| --- | ---: | ---: |
| 给定路线可解码数 | 2,604 / 2,605 | 2,605 / 2,605 |
| 平均输出 token | 66.3309 | 42.6334 |
| 生成 PR-W（m） | 4.105481 | 4.357579 |
| 速度 JSD | 0.026808 | 0.055241 |
| 最长停留 JSD | 0.179272 | 0.362244 |
| 点数 JSD | 0.0042369 | 0.0021795 |

成都 FSQ512 已有原生率失真。完整给定路线配对仍待该臂的 SFT、盲推及评分。现有两臂的覆盖差异是 1 条，运动码、token 用量和生成质量分别由各自报告解释。

### 运行和复现证据

- Porto 完整配对 `artifacts/diagnostics/stage3_equant_porto_e3a_full_pilot10_comparison_seed42_20261122_workflow_attempt1/run.json`，SHA-256 `f43489b41ad8f679ac02599875adde8992777bc89f62a151f628aa54be5298b3`，Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`。命令逐一绑定三份原生与三份生成评分清单。
- Chengdu 原生配对 `artifacts/diagnostics/stage3_equant_chengdu_e3a_vq512_fsq512_vs_rq_native_pair_seed42_20261201_attempt1/run.json`，SHA-256 `79a0cbdf6bbe0e77370c66dab6ce0048606ed4afe9992890bce0131c55781586`，Git `adb6684b86f7e510ecef8a420d42d781df1cf4de`。评分命令与所有输入见该清单。
- [Notion E-quant 记录](https://app.notion.com/p/417c24a261be81faba3ef2bda075e8e7)
- Chengdu rq 生成评分 `artifacts/diagnostics/stage3_equant_chengdu_e3a_rq_pilot10_seed42_20261122_workflow_attempt2_val_score/run.json`，SHA-256 `bef46bb88830fdffe3441a10e307dd54169e2a4b20338a0b1100db8bfb53dfea`，Git `0fa745e012d457cf669bcb3327e2e02da1cb08e2`。完整评分命令与预测指纹位于清单。
- Chengdu vq512 生成评分 `artifacts/diagnostics/stage3_equant_chengdu_e3a_vq512_pilot10_seed42_20261122_workflow_attempt1_val_score/run.json`，SHA-256 `b97e4539f60b92ba495206d45e2f1d208135591535319e0d13ee97a523cdf71b`，Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`。完整评分命令与预测指纹位于清单。

```sh
uv run --frozen python -m htp_reproduction.stage3_equant_pilot10_compare --mode compare --city porto --variant E3-a --rq-corpus artifacts/stage3_tasks/stage3_equant_porto_e3a_rq_given_route_pilot10_seed42_20261122_attempt1 0cbbdb6f71097da683f5a2c9d1f36f8619d52dae844e98d04e31a2815a9abce4 --rq-native artifacts/diagnostics/stage3_porto_e3a_pilot10_equant_rq_rate_distortion_seed42_20261122_attempt1 5fa9c0d331a4cfe76f10697f7d14e175dee3ea401049fef5f471a61823656e2a --rq-generation artifacts/diagnostics/stage3_equant_porto_e3a_rq_pilot10_seed42_20261122_workflow_attempt1_val_score 6add8931044878ab23ee2926e044310f773dbc93c49570a952612b3e93b64012 --vq512-native artifacts/diagnostics/stage3_equant_porto_e3a_vq512_pilot10_seed42_20261122_workflow_attempt1_native_distortion 65de424ecdc63f75ba3c3a2fe9cda1d9b06b85f73cb365f66e47bb06005e1336 --vq512-generation artifacts/diagnostics/stage3_equant_porto_e3a_vq512_pilot10_seed42_20261122_workflow_attempt1_val_score 244aff14592892c196c269ea075c59e550204ac906434c14e82e86eb48ee80cc --fsq512-native artifacts/diagnostics/stage3_equant_porto_e3a_fsq512_pilot10_seed42_20261122_workflow_attempt1_native_distortion d6db754638302219ca4bee51dd4ad98cc53496a8bc19cae34417ab5510fd9979 --fsq512-generation artifacts/diagnostics/stage3_equant_porto_e3a_fsq512_pilot10_seed42_20261122_workflow_attempt1_val_score 191e400db96d1cba023e415eee3619e567ed11040662c1742926f872f6abb4a9 --output artifacts/diagnostics/stage3_equant_porto_e3a_full_pilot10_comparison_seed42_20261122_workflow_attempt1
```

## 2026-12-02｜成都 FSQ512 启动备机训练

3090s GPU 3 使用独立 NVMe 保存本臂的检查点。CPU 预检和工程模式成功，工程重放核对 393 个张量，正式 SFT 的首个优化步已写出。冻结成都 TRAIN 51,653 条，VAL 2,605 条，seed 42，计划 1,616 步。正式训练、独立终验、给定路线 VAL 及三臂比较在同一队列接续，TEST 封存。

- 训练提交 `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`，私有存储启动脚本 `251832b0af84a65fc47c6166f440c5b1c2f9978a`，接续脚本 `611876bbc9b199d20e050a281d7fe60f5203ba61`。
- 挂载只影响本臂进程可见的 `artifacts/runs/chengdu` 与 `artifacts/checks`。实际写入 `/home/guozuyu/htp-private-fsq512-20261202.WeDT4Vou/runs-upper` 和 `/home/guozuyu/htp-private-fsq512-20261202.WeDT4Vou/checks-upper`。原路径用于一致的训练和独立终验。终验后发回正式评分所需的适配器、清单和步账，保留 NVMe 上全部检查点。
- CPU 预检 SHA-256 `eb39f193d225da2d28ab899280dc45c9e4d187bb27a5a39e6ed8319dcd63f3d3`，工程收据 SHA-256 `5320d58145542aea4a1c704b6ab25b2a620885727c9a51e0dab9ee839a5fd98e`。工程状态文件写入 1,205,885,405 字节，文件设备号与共享工作区不同。
- [成都 FSQ512 运行记录](https://app.notion.com/p/429c24a261be815ea5c3d6778549774a)

```sh
bash /home/guozuyu/htp-private-fsq512-20261202.WeDT4Vou/run_fsq512_251832b.sh train /home/guozuyu/htp-private-fsq512-20261202.WeDT4Vou 3 20261122_workflow_attempt154
```

## 2026-12-02｜前 100 步采样核验

3090s GPU 3，正式训练首轮 100 / 1,616 步，实际覆盖 6,400 条不同的冻结 TRAIN trip。逐批重建 seed 42 的索引与 trip ID 顺序，核对实际样本数、有限损失和有限梯度范数。累计 270,645 个监督 token，按 token 加权的训练损失 3.956486。索引序 SHA-256 `d4ede7d5ddb46e1553548bc31ec2b4df28abb1201ebac910af48a4fba50bb87d`，trip ID 序 SHA-256 `67daa01bb9023372950ac03fd65c1e6d31dfbfa86259bb930f85cb8e49310b0b`。

日志 `/home/guozuyu/htp-private-fsq512-20261202.WeDT4Vou/runs-upper/stage3_equant_chengdu_e3a_fsq512_pilot10_seed42_20261122_workflow_attempt154_sft/steps.jsonl` 的前 100 行 SHA-256 `88297d765aa57c3fa2adb97b6e69578b432c9370ec026b7ed0b547a8cfd5db55`。Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。这是步日志的采样核验，首份正式中间检查点计划在第 500 步保存。固定 2,605 条 VAL 待训练终验。TEST 封存。

## 2026-12-02｜成都 FSQ512 验证输入双机核验

两台机器分别用正式生成入口装配冻结成都 VAL。FSQ512 和 RQ 语料指纹、2,605 条请求、211 个输入文件、105 个代码文件、基础权重与 tokenizer 字节完全一致。生成上限为 256 token，计划 batch 16，seed 42。两次核验均未调用推理模型或占用 GPU。适配器加载、正式盲推和评分等待 SFT 终验。

- 复现命令在实验工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - < /workspace/guozuyu/HTP-stage4-val-reports-20261201/scripts/audit_chengdu_fsq512_val_input.py`。
- 双机核验收据 `artifacts/checks/stage3_equant_chengdu_fsq512_dual_host_val_input_seed42_20261202_attempt1.json`，SHA-256 `b741d8971c43be838ae3a49edf20992b9f4775b98fd094cbee310d3b250af3c3`。收据记录两台机器各自的 Git 提交和基础模型文件哈希。
- 输入指纹 `b9879a2ca3094c3f14656c476f0104d330b03e1c83138f45965ed75444510d42`，代码指纹 `62db7a1f24e527a11c6f1e45c72433eca4f9ce46b3a84a0ff1748069540bbd54`。

## 2026-12-02｜准备成都 FSQ512 适配器跨机验证

以已完成的 Porto FSQ512 正式 fit 为参照，在 3090s 与 4090s 间传输并逐个核对 13 个文件，其中 11 个为最终适配器和词表文件，2 个为训练与独立终验清单。4090s 用正式生成入口重建 2,422 条 Porto 冻结 VAL 请求并精确加载适配器。验证模型调用数和 GPU 小时均为 0。成都端仍待训练终验，预检在终验产生前禁止发布其适配器。

- Porto 参照收据 `artifacts/checks/stage3_equant_porto_fsq512_4090s_transport_reference_seed42_20261202_attempt1.json`，SHA-256 `348eef0744fc9de4932b45ec294fec12ec28d916681cb37394cce5f6d86da14d`。参照训练清单 SHA-256 `c393e41a00ce96ffaa8c7968123f6dd6b5038a65abde0457ea853ec879be1a7d`，终验 SHA-256 `c01a089ffed16d0bc6aa3bf931e5c2af36ae7acadd627b061286430ff25e29b3`。
- 传输与 CPU 加载脚本 Git `5fdc84d`，双机续跑 Git `34ad7be76d40a457270d722d518743c30d35c521`。参照执行命令 `python3 -B -u stage_fsq512_adapter.py --porto-reference`。
- 成都接续监控 PID 67554，原 3090s 启动进程 3816375/1273653595 与训练进程 3826190 继续运行。监控等待正式终验后，在 4090s 安装适配器并进行 CPU 等值核验。若 4090s 没有可领取的空卡，3090s 发布通过后也可派发。正式评分在 4090s，TEST 封存。

## 2026-12-02｜成都 FSQ512 第 500 步检查点核验

3090s GPU 3 的首份正式检查点已写入。独立程序重算 `state.pt` 的 SHA-256，与检查点清单和训练清单逐字节绑定，文件 1,205,885,533 字节。前 500 个优化步按冻结训练批序逐批核验，覆盖 32,000 条不同的成都 TRAIN trip，共 1,349,185 个监督 token，按 token 加权的训练损失 1.547096。训练计划 1,616 步，2,605 条冻结 VAL 待正式训练终验，TEST 封存。

- 检查点 `/home/guozuyu/htp-private-fsq512-20261202.WeDT4Vou/runs-upper/stage3_equant_chengdu_e3a_fsq512_pilot10_seed42_20261122_workflow_attempt154_sft/checkpoints/update_000500/state.pt`，SHA-256 `72789f6d31491b15bab7ce03f474a31f6ee05d47d9ae954bcc28704910bf0aa7`，科学工作区 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。
- 索引序 SHA-256 `4e4f11d3c0972ccc30d07d83f665dc33b58c6658b95a4fe367263307b4e11d1d`，trip ID 序 SHA-256 `893983e2723245ee6777451f68146de2123ffc81971c4c9c54a636df24c80e82`。核验收据 `artifacts/checks/stage3_equant_chengdu_fsq512_checkpoint500_seed42_20261202_attempt1.json`。
- 核验脚本 `scripts/audit_chengdu_fsq512_checkpoint500.py`，从科学工作区以 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$fit" "$checkpoint" < "$script"` 执行，`$fit` 与 `$checkpoint` 分别为训练目录及检查点目录，`$script` 为核验脚本路径。

## 2026-12-02｜成都 FSQ512 首轮训练核验

3090s GPU 3 完成第 808 / 1,616 步和首轮 SFT。CPU 复核冻结 TRAIN 语料和全部分片，重建 seed 42 索引，每步比对 trip ID、样本数及真实监督 token。首轮覆盖 51,653 条不同的原生 TRAIN，2,176,242 个监督 token，按监督 token 加权的训练损失 1.270359。检查点 1,205,885,533 字节，逐字节 SHA-256 与首轮账本一致。第二轮仍运行，2,605 条冻结 VAL 等训练终验，TEST 封存。

- 检查点 `/home/guozuyu/htp-private-fsq512-20261202.WeDT4Vou/runs-upper/stage3_equant_chengdu_e3a_fsq512_pilot10_seed42_20261122_workflow_attempt154_sft/checkpoints/epoch_001/state.pt`，SHA-256 `e6b5c538830a4c0159f9aaa1450743966b75daa44abea66d85e7e4b833e192fd`，训练 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。
- 首轮 808 行步日志 SHA-256 `1f36b6c657efcba6db1fa7aed4454a4d7b8254746ae698797a9cb2022b7506f2`。核验收据 `artifacts/checks/stage3_equant_chengdu_fsq512_epoch1_seed42_20261202_attempt1.json`，复现脚本 `scripts/audit_chengdu_fsq512_epoch1.py`，在科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$fit" < "$script"`，参数为训练目录。

## 2026-12-02｜成都 FSQ512 第 1,000 步检查点核验

3090s GPU 3 已保存并通过 CPU 审计的第 1,000 / 1,616 步检查点。以已核验的首轮为起点，从冻结 TRAIN 分片重建第二轮前 192 个优化步。逐批验证 seed 42 索引、trip ID 及真实监督 token，确认第二轮阶段覆盖 12,288 条不同 TRAIN 行程，521,157 个监督 token，按监督 token 加权的第二轮阶段训练损失 0.746935。累计 63,941 次行程曝光、2,697,399 个监督 token。状态 1,205,885,533 字节，与训练及检查点清单一致。

- 3090s 状态文件 `/home/guozuyu/htp-private-fsq512-20261202.WeDT4Vou/runs-upper/stage3_equant_chengdu_e3a_fsq512_pilot10_seed42_20261122_workflow_attempt154_sft/checkpoints/update_001000/state.pt`，SHA-256 `05ea62c626dd95b3e9ae328136ad75849b637f883cb57a99477e5c6af9951331`，训练 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。
- 第二轮前 192 行训练日志 SHA-256 `8390d6d88409371ff61f999f3f3f1774aa010c9a82fe14d8860646a872d52966`。复现脚本 `scripts/audit_chengdu_fsq512_checkpoint1000.py`，在 3090s 科学工作区运行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$fit" < "$script"`。冻结 VAL 2,605 条待终验，TEST 封存。
- 核验收据 `artifacts/checks/stage3_equant_chengdu_fsq512_checkpoint1000_seed42_20261202_attempt1.json`，SHA-256 `853fea692e9df6e651ba2bacdb3b209f39c8c7f7d6a2c428d21578f2624e2e38`。

## 2026-12-02｜成都 FSQ512 第 1,500 步检查点

3090s GPU 3 完成正式第 1,500 / 1,616 步。以已核验首轮为起点，从冻结 TRAIN 分片逐批核对第二轮前 692 个优化步，共 44,288 条不同训练行程、1,866,542 个监督 token。该段按监督 token 加权训练交叉熵 0.723352。累计 95,941 次行程曝光、4,042,784 个监督 token。1,205,885,533 字节状态文件的 SHA-256 与检查点和训练清单一致。剩余 116 步仍在训练，2,605 条冻结 VAL 待训练终验。TEST 封存。

- 状态 `/home/guozuyu/htp-private-fsq512-20261202.WeDT4Vou/runs-upper/stage3_equant_chengdu_e3a_fsq512_pilot10_seed42_20261122_workflow_attempt154_sft/checkpoints/update_001500/state.pt`，SHA-256 `be0c027a13b91a204852842bb996c7245e461dee6e96550dc56e3cc60401bff7`，训练 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。第二轮前 692 步日志 SHA-256 `840d6777221041f089fb1167cbd7e1f8808cae039c61932ec64914fc5d3861c8`。
- 复现脚本 `scripts/audit_chengdu_fsq512_checkpoint1500.py`，在 3090s 科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$fit" < "$script"`。
- 核验收据 `artifacts/checks/stage3_equant_chengdu_fsq512_checkpoint1500_seed42_20261202_attempt1.json`，SHA-256 `44d3bd01b439ec471d7a1c8ce528d84ea6436c89bdbca06349429b0f6ab9dca6`。

## 2026-12-02｜成都 FSQ512 训练及独立终验通过

成都 FSQ512 在 3090s GPU 3 完成原计划 1,616 步、两轮，种子 42。每轮覆盖 51,653 条不同 TRAIN 行程和 2,176,242 个监督 token，累计 103,306 次行程曝光、4,352,484 个监督 token。两轮按真实监督 token 加权交叉熵分别为 1.270359 和 0.718112，训练记录为 6.239891 GPU 小时。训练完成时间为北京时间 08:16:11。独立 CPU 终验复核 261 个来源文件、五个检查点、两轮索引和 trip ID 账本，确认适配器逐元素等于第二轮终态，优化器布局一致，5 个合成 token 的缓存探针输出有限。终验 GPU 小时为 0。

- 正式训练清单 `/home/guozuyu/htp-private-fsq512-20261202.WeDT4Vou/runs-upper/stage3_equant_chengdu_e3a_fsq512_pilot10_seed42_20261122_workflow_attempt154_sft/run.json`，SHA-256 `225ed32d07f5f0027c8877375424d93249d35d44370d95105f2be10d0e00e74c`。独立终验 `/home/guozuyu/htp-private-fsq512-20261202.WeDT4Vou/checks-upper/stage3_equant_chengdu_e3a_fsq512_pilot10_seed42_20261122_workflow_attempt154_sft_terminal.json`，SHA-256 `fd352316f05576210d779112a0b43b8d54f268bacabe3064a65edb43c075de71`，源 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。
- 冻结语料 SHA-256 `c3b04e95e94e3cf2a60e8bc0dac906df8bec477aedfd72087686d7e75d8e1d35`。第二轮检查点 SHA-256 `45cc38e792dfdcafda2f1c9871559b572f081d860a9bf3a912a8113e9a19d47f`。终验入口 `htp_reproduction.verify_stage3_equant_pilot10_sft`，使用相同训练清单 SHA-256 和 `CUDA_VISIBLE_DEVICES='' uv run --frozen`。
- 调度进程 67554 已认证向 4090s 发布的 13 个文件，继续适配器 CPU 加载，再接 2,605 条冻结给定路线 VAL、独立评分和 Chengdu 三臂比较。TEST 封存。
- 训练和终验观察收据 `artifacts/checks/stage3_equant_chengdu_fsq512_full_fit_terminal_observed_seed42_20261202_attempt1.json`，SHA-256 `4e850f4fe101877d1e622d90eed0b7f37fd8a48dbd273f724cf1f762e53592a0`。

### 4090s 已加载终验适配器，双机等待可用 GPU

4090s 用正式给定路线 VAL 入口，在 CPU 上加载独立终验通过的实际成都 FSQ512 适配器。13 个迁移文件逐个核对，252 个来源文件通过验证，模型布局一致，冻结 VAL 2,605 条，输出上限 256 token，实际生成调用与 GPU 小时均为 0。3090s 已发布同一正式 fit 和终验清单，发布字节数 438,209,654。两机训练/终验哈希一致，进程 67554 已进入双机 GPU 队列，优先 4090s。TEST 封存。

- 4090s 实际加载收据 `artifacts/checks/stage3_equant_chengdu_fsq512_4090s_val_ready_seed42_20261202_attempt1.json`，SHA-256 `be18af6934aefabaa69c2ed648f82a40589084a690c9737537d18dd3ef80d386`。传输与加载入口本机 `stage_fsq512_adapter.py`，Git `5fdc84d`，双机调度 Git `34ad7be76d40a457270d722d518743c30d35c521`。

### 成都 FSQ512 给定路线正式 VAL 启动

成都随机骨干训练终验后，调度在 3090s GPU 2 启动正式成都 FSQ512 盲推。北京时间 09:22:44 启动，冻结成都 2,605 条给定路线 VAL、seed 42、batch 16、生成上限 256 token。首批 16 条已生成并通过冻结 VAL ID 指纹校验，3,244 个未填充公共提示 token、654 个实际生成 token，模型批次耗时 7.905935 秒。整个生成完成后在 4090s 独立评分，再与成都 RQ 和 VQ512 配对。TEST 封存。

- 3090s launcher `713003/1276325002`，GPU 进程 713101。实际 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`，fit SHA-256 `225ed32d07f5f0027c8877375424d93249d35d44370d95105f2be10d0e00e74c`，终验 SHA-256 `fd352316f05576210d779112a0b43b8d54f268bacabe3064a65edb43c075de71`，输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/inference/stage3_equant_chengdu_e3a_fsq512_pilot10_seed42_20261122_workflow_attempt1_val`。
- 冻结验证行程 ID SHA-256 `9d70a6dd2fbd163cc6fb887da48f2e07fa9dc6b675d4f78ba177fc9aab629fc6`，首批日志 SHA-256 `2bc3d06404236e7124d123fc5c0dab56121559f852f10e779b8bfc58c08521e9`。在 3090s 科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - < "$script"`，脚本 `scripts/audit_chengdu_fsq512_val_first_batch.py`。
- 首批核验收据 `artifacts/checks/stage3_equant_chengdu_fsq512_val_first_batch_seed42_20261202_attempt1.json`，SHA-256 `26e3602df6e80fb46349ea11549b250d381cd0811bab3274a2af1d1b92274137`。

## 2026-12-02｜两城 E3-a 正式三臂比较完成

成都 FSQ512 在 3090s GPU 2 逐条盲推 2,605 条 `validation`，163 批，生成上限 256，验证 ID 与两份成都对照一致。预测推理 0.371969 GPU 小时，正式训练 6.239891 GPU 小时，分别计量。4090s CPU 独立复查逐条 ID、公共提示、停止标记和批日志后进行解码，全部预测覆盖且 2,605 条均可解码。两城最终比较主机为 4090s，均使用固定 seed 42 的 10% 原生整趟；成都 TRAIN/VAL=51,653/2,605，Porto=51,377/2,422。TEST 封存。

| 城市 | 量化器 | 名义 bit/支持 | 名义 bit/趟 | 量化符号/趟 | 原生 GPS RMSE (m) | 给定路线有效/请求 | 实测生成 token/趟 | 速度 JSD | 最长停留 JSD |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 成都 | 四阶 RQ | 26 | 196.33 | 30.20 | 363.36 | 2,604/2,605 | 66.33 | 0.026808 | 0.179272 |
| 成都 | VQ512 | 9 | 67.96 | 7.55 | 414.49 | 2,605/2,605 | 42.63 | 0.055241 | 0.362244 |
| 成都 | FSQ512 | 9 | 67.96 | 7.55 | 401.07 | 2,605/2,605 | 42.79 | 0.045864 | 0.274702 |
| Porto | 四阶 RQ | 26 | 147.99 | 22.77 | 193.54 | 2,422/2,422 | 49.63 | 0.053183 | 0.403868 |
| Porto | VQ512 | 9 | 51.23 | 5.69 | 246.61 | 2,422/2,422 | 32.55 | 0.081332 | 0.487642 |
| Porto | FSQ512 | 9 | 51.23 | 5.69 | 198.91 | 2,422/2,422 | 32.54 | 0.039468 | 0.291751 |

同 9 bit/支持下，FSQ 在成都用码 489/512、熵 8.2980 bit，VQ 为 14/512、3.2712 bit。Porto FSQ 为 443/512、8.1653 bit，VQ 为 11/512、2.7597 bit。RQ 的城市逐级用码数为成都 22/38/46/53，Porto 25/34/40/55，联合元组熵分别 12.8117 和 11.5560 bit。完整 HTP8、PR Wasserstein、点数 JSD、码本直方图和训练开销保存在两份认证清单。给定路线公共提示与训练日程在城内冻结。成都每轮监督 token RQ 3,358,020、VQ/FSQ 各 2,176,242，Porto 分别为 2,594,420、1,698,578。SFT 的更新和样本配对，实际监督和总上下文 token 随编码布局改变。

同 9 bit 的 FSQ 在两城原生重建 RMSE、码本使用和这两项物理分布指标均优于 VQ，其他生成指标有变化。RQ 原生 GPS RMSE 在两城最低，同时名义码率高于两种替代量化器。成都 FSQ 的速度和停留 JSD 高于 RQ，Porto 两项均低于 RQ。原方案没有数值验收门槛，结果为冻结单 seed 下的率失真与生成比较。量化器参数化和原生量化损失一起变化，RQ 与两种替代项另有码率差异。

- 科学 Git，3090s 推理 `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`，4090s 评分和比较 `85a0737c0c22d586d4474db9c61b0ed9d23996de`。成都 FSQ 推理清单 SHA-256 `32feb70953063b68039a2b981b57d06334a56b94e920d3b33c8c5f12448699bf`，评分 `5854ad96b49c7d3fd801d449eb2705eecdfa297542d47d1e1c612d56d54d46e4`，指标 `ff3a5ca13331bfa2494ff14b92fd1f556a68008ac91bcf90ef9aafa250b1ed46`。
- 成都三臂清单 `artifacts/diagnostics/stage3_equant_chengdu_e3a_full_pilot10_comparison_seed42_20261122_workflow_attempt1/run.json`，SHA-256 `65ce50bf279be2f6a83f99b525a0afbd3232a5c32ce2e1439054cf3d77b357e5`，冻结 VAL ID SHA-256 `9d70a6dd2fbd163cc6fb887da48f2e07fa9dc6b675d4f78ba177fc9aab629fc6`。
- Porto 三臂清单 `artifacts/diagnostics/stage3_equant_porto_e3a_full_pilot10_comparison_seed42_20261122_workflow_attempt1/run.json`，SHA-256 `f43489b41ad8f679ac02599875adde8992777bc89f62a151f628aa54be5298b3`，冻结 VAL ID SHA-256 `249ed1f6e87313ff6e1e66a862b683838b9b3ad1c5218556544cb4ecbe504f0a`。

### 3090s GPU 2 成都 FSQ512 推理

`artifacts/inference/stage3_equant_chengdu_e3a_fsq512_pilot10_seed42_20261122_workflow_attempt1_val/run.json`

```bash
uv run --frozen python -m htp_reproduction.stage3_equant_pilot10_generate --operation infer --gpu 2 --sft-run artifacts/runs/chengdu/stage3_equant_chengdu_e3a_fsq512_pilot10_seed42_20261122_workflow_attempt154_sft --sft-sha256 225ed32d07f5f0027c8877375424d93249d35d44370d95105f2be10d0e00e74c --terminal artifacts/checks/stage3_equant_chengdu_e3a_fsq512_pilot10_seed42_20261122_workflow_attempt154_sft_terminal.json --terminal-sha256 fd352316f05576210d779112a0b43b8d54f268bacabe3064a65edb43c075de71 --output artifacts/inference/stage3_equant_chengdu_e3a_fsq512_pilot10_seed42_20261122_workflow_attempt1_val
```

### 4090s CPU 成都 FSQ512 评分

`artifacts/diagnostics/stage3_equant_chengdu_e3a_fsq512_pilot10_seed42_20261122_workflow_attempt1_val_score/run.json`

```bash
uv run --frozen python -m htp_reproduction.stage3_equant_pilot10_generate --operation score --inference artifacts/inference/stage3_equant_chengdu_e3a_fsq512_pilot10_seed42_20261122_workflow_attempt1_val --inference-sha256 32feb70953063b68039a2b981b57d06334a56b94e920d3b33c8c5f12448699bf --output artifacts/diagnostics/stage3_equant_chengdu_e3a_fsq512_pilot10_seed42_20261122_workflow_attempt1_val_score
```

### 4090s CPU 成都三臂比较

`artifacts/diagnostics/stage3_equant_chengdu_e3a_full_pilot10_comparison_seed42_20261122_workflow_attempt1/run.json`

```bash
uv run --frozen python -m htp_reproduction.stage3_equant_pilot10_compare --mode compare --city chengdu --variant E3-a --rq-corpus artifacts/stage3_tasks/stage3_equant_chengdu_e3a_rq_given_route_pilot10_seed42_20261122_attempt1 f23f401ba6fca750d705bb56f766f86e8eb1118fbaf5b0f525a99b57571daa1c --rq-native artifacts/diagnostics/stage3_chengdu_e3a_pilot10_equant_rq_rate_distortion_seed42_20261122_attempt1 24e990376e9e87906e72ed12ca6b6c182c9f4b364cd8bcc39cdc9331bd8690fb --rq-generation artifacts/diagnostics/stage3_equant_chengdu_e3a_rq_pilot10_seed42_20261122_workflow_attempt2_val_score bef46bb88830fdffe3441a10e307dd54169e2a4b20338a0b1100db8bfb53dfea --vq512-native artifacts/diagnostics/stage3_equant_chengdu_e3a_vq512_pilot10_seed42_20261122_workflow_attempt1_native_distortion 45bb6651a1487512a95f8b0e130924e3eaecddb02a267eaf965534d9605539c2 --vq512-generation artifacts/diagnostics/stage3_equant_chengdu_e3a_vq512_pilot10_seed42_20261122_workflow_attempt1_val_score b97e4539f60b92ba495206d45e2f1d208135591535319e0d13ee97a523cdf71b --fsq512-native artifacts/diagnostics/stage3_equant_chengdu_e3a_fsq512_pilot10_seed42_20261122_workflow_attempt1_native_distortion df2c56f4a037a73f9fdadcf0afef760e9b54d432f3b6f31c25ab6b42bcf494d2 --fsq512-generation artifacts/diagnostics/stage3_equant_chengdu_e3a_fsq512_pilot10_seed42_20261122_workflow_attempt1_val_score 5854ad96b49c7d3fd801d449eb2705eecdfa297542d47d1e1c612d56d54d46e4 --output artifacts/diagnostics/stage3_equant_chengdu_e3a_full_pilot10_comparison_seed42_20261122_workflow_attempt1
```

### 4090s CPU Porto 三臂比较

`artifacts/diagnostics/stage3_equant_porto_e3a_full_pilot10_comparison_seed42_20261122_workflow_attempt1/run.json`

```bash
uv run --frozen python -m htp_reproduction.stage3_equant_pilot10_compare --mode compare --city porto --variant E3-a --rq-corpus artifacts/stage3_tasks/stage3_equant_porto_e3a_rq_given_route_pilot10_seed42_20261122_attempt1 0cbbdb6f71097da683f5a2c9d1f36f8619d52dae844e98d04e31a2815a9abce4 --rq-native artifacts/diagnostics/stage3_porto_e3a_pilot10_equant_rq_rate_distortion_seed42_20261122_attempt1 5fa9c0d331a4cfe76f10697f7d14e175dee3ea401049fef5f471a61823656e2a --rq-generation artifacts/diagnostics/stage3_equant_porto_e3a_rq_pilot10_seed42_20261122_workflow_attempt1_val_score 6add8931044878ab23ee2926e044310f773dbc93c49570a952612b3e93b64012 --vq512-native artifacts/diagnostics/stage3_equant_porto_e3a_vq512_pilot10_seed42_20261122_workflow_attempt1_native_distortion 65de424ecdc63f75ba3c3a2fe9cda1d9b06b85f73cb365f66e47bb06005e1336 --vq512-generation artifacts/diagnostics/stage3_equant_porto_e3a_vq512_pilot10_seed42_20261122_workflow_attempt1_val_score 244aff14592892c196c269ea075c59e550204ac906434c14e82e86eb48ee80cc --fsq512-native artifacts/diagnostics/stage3_equant_porto_e3a_fsq512_pilot10_seed42_20261122_workflow_attempt1_native_distortion d6db754638302219ca4bee51dd4ad98cc53496a8bc19cae34417ab5510fd9979 --fsq512-generation artifacts/diagnostics/stage3_equant_porto_e3a_fsq512_pilot10_seed42_20261122_workflow_attempt1_val_score 191e400db96d1cba023e415eee3619e567ed11040662c1742926f872f6abb4a9 --output artifacts/diagnostics/stage3_equant_porto_e3a_full_pilot10_comparison_seed42_20261122_workflow_attempt1
```
