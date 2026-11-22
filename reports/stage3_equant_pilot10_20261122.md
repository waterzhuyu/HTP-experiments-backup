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
