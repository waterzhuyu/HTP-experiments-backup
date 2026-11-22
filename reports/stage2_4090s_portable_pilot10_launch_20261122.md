# 4090s 阶段二固定 10% 七组放行与重启记录

两城均为固定 seed42 原生整轨迹子集，原用户与 TRAIN/VAL 的已验证隔离保持，TEST 封存。成都 TRAIN/VAL 51,653/2,605，每轮 808 步共 1,616 步；Porto 51,377/2,422，每轮 803 步共 1,606 步。正式预算是轨迹和优化器步数，模型实际监督及上下文 token 依据每臂账本分别计量。

核查时间 2026-11-22 03:53 CST，主机 `4090s`，工作目录 `/workspace/guozuyu/HTP-full-reproduction-20261113`。复制语料的快照 SHA `f8a94199924be097c8a3c89e3c8f9e898548b9db61ef5fb47e3a72055850dcdf`，逐文件 SHA 与 canonical 顺序重放。

| 实验 | GPU | 工程通过及张量最大差 | 正式状态／日志步数 | 每轮监督 token |
| --- | ---: | --- | --- | ---: |
| chengdu E3-a destination | 0 | 通过；0 | running / 1 / 1616 | 103306 |
| chengdu E3-b destination | 2 | 通过；0 | running / 1 / 1616 | 103306 |
| chengdu E3-b given_route | 7 | 通过；0 | running / 10 / 1616 | 8449765 |
| chengdu E3-c destination | 1 | 通过；0 | running / 1 / 1616 | 103306 |
| porto E3-a given_route | 4 | 通过；0 | running / 20 / 1606 | 2594420 |
| porto E3-b given_route | 6 | 通过；0 | running / 1 / 1606 | 12160277 |
| porto E3-c given_route | 5 | 通过；0 | running / 1 / 1606 | 12108002 |

Porto E3-b / E3-c 的正式 attempt1 在写运行目录前由 Git clean guard 拦截。原因是工程结束转正式的瞬间，同一工作树有我正在编写的 E2 代码。两次没有启动优化器，保留 attempt1 日志。提交 E2 代码后，沿用已通过且来源一致的独立 engineering attempt1，在空闲 GPU 6 / 5 启动正式 attempt2，两组实际已完成第一步。

### 受影响的旧日志

- `artifacts/logs/stage2_porto_e3b_given_route_pilot10_portable_math_4090s_seed42_sft_attempt1.log`。
- `artifacts/logs/stage2_porto_e3c_given_route_pilot10_portable_math_4090s_seed42_sft_attempt1.log`。

## chengdu E3-a destination

| 方法组成 | 实际配置与对照 |
| --- | --- |
| 样本物理单元 | 完整 canonical trip；51,653 TRAIN / 2,605 VAL。 |
| 视图构造与覆盖范围 | 同一原生整 trip，先按原始索引取 floor(4N/5) 点前缀，再独立 FMM；先构造前缀条件，再关联完整路线的真值末道路为目标。原前缀匹配失败作为明确输入状态保留。答案一个目标 road ID 加 EOS。 |
| 输入特征与单位 | 冻结 Qwen 输入为实际整数 token ID、attention mask；原 tokenizer 的坐标归一化及道路静态特征保持原值。右补齐，用户/前缀/pad 不计损失。 |
| encoder/downsampling | 原 HTP 整轨迹 CNN/RQ，三次 stride2，既有道路条件；供本运行消费的 producer 编码已完成，本运行只训练 Qwen 适配器。 |
| token 时间/空间支持 | 原生每 code 约 8 连续原点，尾边界由全序列三层奇偶长度位恢复；文本为离散采样类型和完整 RQ4 序列。此为输入前缀使用的编码，输出仅道路 ID+EOS。 |
| quantizer/codebook | 原冻结 RQ4 32/64/128/256，量化维 64，无码本更新。 |
| decoder 与输出时间锚点 | Qwen 拟合有序助手答案及 EOS。当前未执行 GPS 解码或原点／时刻反变换。 |
| 初始化与冻结模块 | 固定 Qwen3-1.7B BF16，源 base 文件逐个 SHA；fresh seed42。只更新 FP32 LoRA r16、alpha32、dropout .05 和 mean-resize 的新增行。冻结轨迹 tokenizer checkpoint 60b09e13954dd5ae13922a15e3e83ca5d9d827190f90a36ff6e4475235dad585。 |
| reconstruction/VQ loss | 不适用，原轨迹 tokenizer 冻结。 |
| 新增 loss 与权重 | 唯一监督目标权重 1，答案+EOS 的交叉熵之和除以整次更新的实际非忽略 label 数。 |
| 训练数据与超参数 | math SDPA，nonreentrant 梯度 checkpoint，AdamW lr5e−4/wd1e−4，β=.9/.999，eps1e−8、clip1、5% warmup 后线性衰减；microbatch2、global64、保留尾批，torch CPU randperm 42+epoch。基础预算 1616 更新。 |
| 评估对齐与指标 | 工程先验证 dense CE 与 answer-only CE，然后保存第一步并逐张量比较连续和恢复的第二步。正式记录每步、全域 TRAIN 覆盖及 checkpoint，VAL 生成/目的地准确率待训练结束。 |

工程 Git `355ee4c2bf1828874986aaa39290dbbf4ed42e62`，回执 `artifacts/checks/stage2_chengdu_e3a_destination_pilot10_portable_math_4090s_seed42_engineering_attempt1/run.json` SHA-256 `547fd0133fd846026fab051a1164c638e03a6b48dbac23515d0202dda0fb45eb`。对实际最重上下文与最重答案各选 64 条，重叠 0 条。两次参考更新加一次回放，393 个适配器张量、超容差 0、最大差 0。

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run --frozen python -m htp_reproduction.stage2_pilot10_portable_sft_run --city chengdu --variant E3-a --task destination --sdpa-backend math --snapshot artifacts/portable_sft/e3_all_tasks_20261121_attempt2/transfer_manifest.json --snapshot-sha256 f8a94199924be097c8a3c89e3c8f9e898548b9db61ef5fb47e3a72055850dcdf --gpu 0 --mode engineering --output artifacts/checks/stage2_chengdu_e3a_destination_pilot10_portable_math_4090s_seed42_engineering_attempt1
```

正式 Git `6efa491354d004064788f90f148f975dbdc9bb38`，当前回执 `artifacts/runs/chengdu/stage2_chengdu_e3a_destination_pilot10_portable_math_4090s_seed42_sft_attempt1/run.json`。精确状态持续写入跑次，末尾自动运行独立 CPU 验收。

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run --frozen python -m htp_reproduction.stage2_pilot10_portable_sft_run --city chengdu --variant E3-a --task destination --sdpa-backend math --snapshot artifacts/portable_sft/e3_all_tasks_20261121_attempt2/transfer_manifest.json --snapshot-sha256 f8a94199924be097c8a3c89e3c8f9e898548b9db61ef5fb47e3a72055850dcdf --gpu 0 --mode full --engineering-run artifacts/checks/stage2_chengdu_e3a_destination_pilot10_portable_math_4090s_seed42_engineering_attempt1 --output artifacts/runs/chengdu/stage2_chengdu_e3a_destination_pilot10_portable_math_4090s_seed42_sft_attempt1
```

## chengdu E3-b destination

| 方法组成 | 实际配置与对照 |
| --- | --- |
| 样本物理单元 | 完整 canonical trip；51,653 TRAIN / 2,605 VAL。 |
| 视图构造与覆盖范围 | 同一原生整 trip，先按原始索引取 floor(4N/5) 点前缀，再独立 FMM；先构造前缀条件，再关联完整路线的真值末道路为目标。原前缀匹配失败作为明确输入状态保留。答案一个目标 road ID 加 EOS。 |
| 输入特征与单位 | 冻结 Qwen 输入为实际整数 token ID、attention mask；原 tokenizer 的坐标归一化及道路静态特征保持原值。右补齐，用户/前缀/pad 不计损失。 |
| encoder/downsampling | 按 road occurrence 切最多 8 点块、保留尾块；三次 stride2；块间因果、块内双向；供本运行消费的 producer 编码已完成，本运行只训练 Qwen 适配器。 |
| token 时间/空间支持 | 每非空块一个 RQ4 tuple、点数 n∈[1,8]、道路 occurrence；空 occurrence 标记，无 tuple。此为输入前缀使用的编码，输出仅道路 ID+EOS。 |
| quantizer/codebook | 原冻结 RQ4 32/64/128/256，量化维 64，无码本更新。 |
| decoder 与输出时间锚点 | Qwen 拟合有序助手答案及 EOS。当前未执行 GPS 解码或原点／时刻反变换。 |
| 初始化与冻结模块 | 固定 Qwen3-1.7B BF16，源 base 文件逐个 SHA；fresh seed42。只更新 FP32 LoRA r16、alpha32、dropout .05 和 mean-resize 的新增行。冻结轨迹 tokenizer checkpoint ef35603534c91ff94f5f4ec3429149b3523c6c99d0de638be4fd8c674dbf98a0。 |
| reconstruction/VQ loss | 不适用，原轨迹 tokenizer 冻结。 |
| 新增 loss 与权重 | 唯一监督目标权重 1，答案+EOS 的交叉熵之和除以整次更新的实际非忽略 label 数。 |
| 训练数据与超参数 | math SDPA，nonreentrant 梯度 checkpoint，AdamW lr5e−4/wd1e−4，β=.9/.999，eps1e−8、clip1、5% warmup 后线性衰减；microbatch2、global64、保留尾批，torch CPU randperm 42+epoch。基础预算 1616 更新。 |
| 评估对齐与指标 | 工程先验证 dense CE 与 answer-only CE，然后保存第一步并逐张量比较连续和恢复的第二步。正式记录每步、全域 TRAIN 覆盖及 checkpoint，VAL 生成/目的地准确率待训练结束。 |

工程 Git `355ee4c2bf1828874986aaa39290dbbf4ed42e62`，回执 `artifacts/checks/stage2_chengdu_e3b_destination_pilot10_portable_math_4090s_seed42_engineering_attempt1/run.json` SHA-256 `68ef0b8a8eebccb0ab58dcea871c8b6d70f8dc6dded8d348302853b2ede65930`。对实际最重上下文与最重答案各选 64 条，重叠 0 条。两次参考更新加一次回放，393 个适配器张量、超容差 0、最大差 0。

```bash
CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run --frozen python -m htp_reproduction.stage2_pilot10_portable_sft_run --city chengdu --variant E3-b --task destination --sdpa-backend math --snapshot artifacts/portable_sft/e3_all_tasks_20261121_attempt2/transfer_manifest.json --snapshot-sha256 f8a94199924be097c8a3c89e3c8f9e898548b9db61ef5fb47e3a72055850dcdf --gpu 2 --mode engineering --output artifacts/checks/stage2_chengdu_e3b_destination_pilot10_portable_math_4090s_seed42_engineering_attempt1
```

正式 Git `6efa491354d004064788f90f148f975dbdc9bb38`，当前回执 `artifacts/runs/chengdu/stage2_chengdu_e3b_destination_pilot10_portable_math_4090s_seed42_sft_attempt1/run.json`。精确状态持续写入跑次，末尾自动运行独立 CPU 验收。

```bash
CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run --frozen python -m htp_reproduction.stage2_pilot10_portable_sft_run --city chengdu --variant E3-b --task destination --sdpa-backend math --snapshot artifacts/portable_sft/e3_all_tasks_20261121_attempt2/transfer_manifest.json --snapshot-sha256 f8a94199924be097c8a3c89e3c8f9e898548b9db61ef5fb47e3a72055850dcdf --gpu 2 --mode full --engineering-run artifacts/checks/stage2_chengdu_e3b_destination_pilot10_portable_math_4090s_seed42_engineering_attempt1 --output artifacts/runs/chengdu/stage2_chengdu_e3b_destination_pilot10_portable_math_4090s_seed42_sft_attempt1
```

## chengdu E3-b given_route

| 方法组成 | 实际配置与对照 |
| --- | --- |
| 样本物理单元 | 完整 canonical trip；51,653 TRAIN / 2,605 VAL。 |
| 视图构造与覆盖范围 | 原始完整 native 视图的原始点与连续道路，保留首尾及不同时长。复用公开完整路线、原条件描述和 cadence 的 given_route prompt；答案是各臂冻结 tokenizer 的全轨迹真实 native 编码加 EOS。 |
| 输入特征与单位 | 冻结 Qwen 输入为实际整数 token ID、attention mask；原 tokenizer 的坐标归一化及道路静态特征保持原值。右补齐，用户/前缀/pad 不计损失。 |
| encoder/downsampling | 按 road occurrence 切最多 8 点块、保留尾块；三次 stride2；块间因果、块内双向；供本运行消费的 producer 编码已完成，本运行只训练 Qwen 适配器。 |
| token 时间/空间支持 | 每非空块一个 RQ4 tuple、点数 n∈[1,8]、道路 occurrence；空 occurrence 标记，无 tuple。 |
| quantizer/codebook | 原冻结 RQ4 32/64/128/256，量化维 64，无码本更新。 |
| decoder 与输出时间锚点 | Qwen 拟合有序助手答案及 EOS。当前未执行 GPS 解码或原点／时刻反变换。 |
| 初始化与冻结模块 | 固定 Qwen3-1.7B BF16，源 base 文件逐个 SHA；fresh seed42。只更新 FP32 LoRA r16、alpha32、dropout .05 和 mean-resize 的新增行。冻结轨迹 tokenizer checkpoint ef35603534c91ff94f5f4ec3429149b3523c6c99d0de638be4fd8c674dbf98a0。 |
| reconstruction/VQ loss | 不适用，原轨迹 tokenizer 冻结。 |
| 新增 loss 与权重 | 唯一监督目标权重 1，答案+EOS 的交叉熵之和除以整次更新的实际非忽略 label 数。 |
| 训练数据与超参数 | math SDPA，nonreentrant 梯度 checkpoint，AdamW lr5e−4/wd1e−4，β=.9/.999，eps1e−8、clip1、5% warmup 后线性衰减；microbatch2、global64、保留尾批，torch CPU randperm 42+epoch。基础预算 1616 更新。 |
| 评估对齐与指标 | 工程先验证 dense CE 与 answer-only CE，然后保存第一步并逐张量比较连续和恢复的第二步。正式记录每步、全域 TRAIN 覆盖及 checkpoint，VAL 生成/目的地准确率待训练结束。 |

工程 Git `355ee4c2bf1828874986aaa39290dbbf4ed42e62`，回执 `artifacts/checks/stage2_chengdu_e3b_given_route_pilot10_portable_math_4090s_seed42_engineering_attempt1/run.json` SHA-256 `a440fc42ace861ba3734d861eb6ee6dde58834188cccef604b1cd0466973822f`。对实际最重上下文与最重答案各选 64 条，重叠 48 条。两次参考更新加一次回放，393 个适配器张量、超容差 0、最大差 0。

```bash
CUDA_VISIBLE_DEVICES=7 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run --frozen python -m htp_reproduction.stage2_pilot10_portable_sft_run --city chengdu --variant E3-b --task given_route --sdpa-backend math --snapshot artifacts/portable_sft/e3_all_tasks_20261121_attempt2/transfer_manifest.json --snapshot-sha256 f8a94199924be097c8a3c89e3c8f9e898548b9db61ef5fb47e3a72055850dcdf --gpu 7 --mode engineering --output artifacts/checks/stage2_chengdu_e3b_given_route_pilot10_portable_math_4090s_seed42_engineering_attempt1
```

正式 Git `6efa491354d004064788f90f148f975dbdc9bb38`，当前回执 `artifacts/runs/chengdu/stage2_chengdu_e3b_given_route_pilot10_portable_math_4090s_seed42_sft_attempt1/run.json`。精确状态持续写入跑次，末尾自动运行独立 CPU 验收。

```bash
CUDA_VISIBLE_DEVICES=7 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run --frozen python -m htp_reproduction.stage2_pilot10_portable_sft_run --city chengdu --variant E3-b --task given_route --sdpa-backend math --snapshot artifacts/portable_sft/e3_all_tasks_20261121_attempt2/transfer_manifest.json --snapshot-sha256 f8a94199924be097c8a3c89e3c8f9e898548b9db61ef5fb47e3a72055850dcdf --gpu 7 --mode full --engineering-run artifacts/checks/stage2_chengdu_e3b_given_route_pilot10_portable_math_4090s_seed42_engineering_attempt1 --output artifacts/runs/chengdu/stage2_chengdu_e3b_given_route_pilot10_portable_math_4090s_seed42_sft_attempt1
```

## chengdu E3-c destination

| 方法组成 | 实际配置与对照 |
| --- | --- |
| 样本物理单元 | 完整 canonical trip；51,653 TRAIN / 2,605 VAL。 |
| 视图构造与覆盖范围 | 同一原生整 trip，先按原始索引取 floor(4N/5) 点前缀，再独立 FMM；先构造前缀条件，再关联完整路线的真值末道路为目标。原前缀匹配失败作为明确输入状态保留。答案一个目标 road ID 加 EOS。 |
| 输入特征与单位 | 冻结 Qwen 输入为实际整数 token ID、attention mask；原 tokenizer 的坐标归一化及道路静态特征保持原值。右补齐，用户/前缀/pad 不计损失。 |
| encoder/downsampling | 每非空道路 occurrence 作为一块，原 CNN 三次 stride2，块间因果、块内双向；供本运行消费的 producer 编码已完成，本运行只训练 Qwen 适配器。 |
| token 时间/空间支持 | 原生完整 RQ4 序列和 16 个秒级时长桶，空 occurrence 显式标志、无 token tuple。此为输入前缀使用的编码，输出仅道路 ID+EOS。 |
| quantizer/codebook | 原冻结 RQ4 32/64/128/256，量化维 64，无码本更新。 |
| decoder 与输出时间锚点 | Qwen 拟合有序助手答案及 EOS。当前未执行 GPS 解码或原点／时刻反变换。 |
| 初始化与冻结模块 | 固定 Qwen3-1.7B BF16，源 base 文件逐个 SHA；fresh seed42。只更新 FP32 LoRA r16、alpha32、dropout .05 和 mean-resize 的新增行。冻结轨迹 tokenizer checkpoint c9f6a97b40464fd7767f70ce2045ab8204f1604529c602e0c5da10f295d4b0a9。 |
| reconstruction/VQ loss | 不适用，原轨迹 tokenizer 冻结。 |
| 新增 loss 与权重 | 唯一监督目标权重 1，答案+EOS 的交叉熵之和除以整次更新的实际非忽略 label 数。 |
| 训练数据与超参数 | math SDPA，nonreentrant 梯度 checkpoint，AdamW lr5e−4/wd1e−4，β=.9/.999，eps1e−8、clip1、5% warmup 后线性衰减；microbatch2、global64、保留尾批，torch CPU randperm 42+epoch。基础预算 1616 更新。 |
| 评估对齐与指标 | 工程先验证 dense CE 与 answer-only CE，然后保存第一步并逐张量比较连续和恢复的第二步。正式记录每步、全域 TRAIN 覆盖及 checkpoint，VAL 生成/目的地准确率待训练结束。 |

工程 Git `355ee4c2bf1828874986aaa39290dbbf4ed42e62`，回执 `artifacts/checks/stage2_chengdu_e3c_destination_pilot10_portable_math_4090s_seed42_engineering_attempt1/run.json` SHA-256 `a84973b5558ccfaeee31fd318601f56f576542b6d975c23ef1b33b7169f3a79c`。对实际最重上下文与最重答案各选 64 条，重叠 0 条。两次参考更新加一次回放，393 个适配器张量、超容差 0、最大差 0。

```bash
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run --frozen python -m htp_reproduction.stage2_pilot10_portable_sft_run --city chengdu --variant E3-c --task destination --sdpa-backend math --snapshot artifacts/portable_sft/e3_all_tasks_20261121_attempt2/transfer_manifest.json --snapshot-sha256 f8a94199924be097c8a3c89e3c8f9e898548b9db61ef5fb47e3a72055850dcdf --gpu 1 --mode engineering --output artifacts/checks/stage2_chengdu_e3c_destination_pilot10_portable_math_4090s_seed42_engineering_attempt1
```

正式 Git `6efa491354d004064788f90f148f975dbdc9bb38`，当前回执 `artifacts/runs/chengdu/stage2_chengdu_e3c_destination_pilot10_portable_math_4090s_seed42_sft_attempt1/run.json`。精确状态持续写入跑次，末尾自动运行独立 CPU 验收。

```bash
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run --frozen python -m htp_reproduction.stage2_pilot10_portable_sft_run --city chengdu --variant E3-c --task destination --sdpa-backend math --snapshot artifacts/portable_sft/e3_all_tasks_20261121_attempt2/transfer_manifest.json --snapshot-sha256 f8a94199924be097c8a3c89e3c8f9e898548b9db61ef5fb47e3a72055850dcdf --gpu 1 --mode full --engineering-run artifacts/checks/stage2_chengdu_e3c_destination_pilot10_portable_math_4090s_seed42_engineering_attempt1 --output artifacts/runs/chengdu/stage2_chengdu_e3c_destination_pilot10_portable_math_4090s_seed42_sft_attempt1
```

## porto E3-a given_route

| 方法组成 | 实际配置与对照 |
| --- | --- |
| 样本物理单元 | 完整 canonical trip；51,377 TRAIN / 2,422 VAL。 |
| 视图构造与覆盖范围 | 原始完整 native 视图的原始点与连续道路，保留首尾及不同时长。复用公开完整路线、原条件描述和 cadence 的 given_route prompt；答案是各臂冻结 tokenizer 的全轨迹真实 native 编码加 EOS。 |
| 输入特征与单位 | 冻结 Qwen 输入为实际整数 token ID、attention mask；原 tokenizer 的坐标归一化及道路静态特征保持原值。右补齐，用户/前缀/pad 不计损失。 |
| encoder/downsampling | 原 HTP 整轨迹 CNN/RQ，三次 stride2，既有道路条件；供本运行消费的 producer 编码已完成，本运行只训练 Qwen 适配器。 |
| token 时间/空间支持 | 原生每 code 约 8 连续原点，尾边界由全序列三层奇偶长度位恢复；文本为离散采样类型和完整 RQ4 序列。 |
| quantizer/codebook | 原冻结 RQ4 32/64/128/256，量化维 64，无码本更新。 |
| decoder 与输出时间锚点 | Qwen 拟合有序助手答案及 EOS。当前未执行 GPS 解码或原点／时刻反变换。 |
| 初始化与冻结模块 | 固定 Qwen3-1.7B BF16，源 base 文件逐个 SHA；fresh seed42。只更新 FP32 LoRA r16、alpha32、dropout .05 和 mean-resize 的新增行。冻结轨迹 tokenizer checkpoint d0ac1f81a920418fd1c712a50bf7fd2a5afcd61c2570a4b0d10d1968f0d53334。 |
| reconstruction/VQ loss | 不适用，原轨迹 tokenizer 冻结。 |
| 新增 loss 与权重 | 唯一监督目标权重 1，答案+EOS 的交叉熵之和除以整次更新的实际非忽略 label 数。 |
| 训练数据与超参数 | math SDPA，nonreentrant 梯度 checkpoint，AdamW lr5e−4/wd1e−4，β=.9/.999，eps1e−8、clip1、5% warmup 后线性衰减；microbatch2、global64、保留尾批，torch CPU randperm 42+epoch。基础预算 1606 更新。 |
| 评估对齐与指标 | 工程先验证 dense CE 与 answer-only CE，然后保存第一步并逐张量比较连续和恢复的第二步。正式记录每步、全域 TRAIN 覆盖及 checkpoint，VAL 生成/目的地准确率待训练结束。 |

工程 Git `355ee4c2bf1828874986aaa39290dbbf4ed42e62`，回执 `artifacts/checks/stage2_porto_e3a_given_route_pilot10_portable_math_4090s_seed42_engineering_attempt1/run.json` SHA-256 `c9d96dcf48c33761475713a68d33bcf4a3799b571eea0457a64b1490dc986a70`。对实际最重上下文与最重答案各选 64 条，重叠 7 条。两次参考更新加一次回放，393 个适配器张量、超容差 0、最大差 0。

```bash
CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run --frozen python -m htp_reproduction.stage2_pilot10_portable_sft_run --city porto --variant E3-a --task given_route --sdpa-backend math --snapshot artifacts/portable_sft/e3_all_tasks_20261121_attempt2/transfer_manifest.json --snapshot-sha256 f8a94199924be097c8a3c89e3c8f9e898548b9db61ef5fb47e3a72055850dcdf --gpu 4 --mode engineering --output artifacts/checks/stage2_porto_e3a_given_route_pilot10_portable_math_4090s_seed42_engineering_attempt1
```

正式 Git `355ee4c2bf1828874986aaa39290dbbf4ed42e62`，当前回执 `artifacts/runs/porto/stage2_porto_e3a_given_route_pilot10_portable_math_4090s_seed42_sft_attempt1/run.json`。精确状态持续写入跑次，末尾自动运行独立 CPU 验收。

```bash
CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run --frozen python -m htp_reproduction.stage2_pilot10_portable_sft_run --city porto --variant E3-a --task given_route --sdpa-backend math --snapshot artifacts/portable_sft/e3_all_tasks_20261121_attempt2/transfer_manifest.json --snapshot-sha256 f8a94199924be097c8a3c89e3c8f9e898548b9db61ef5fb47e3a72055850dcdf --gpu 4 --mode full --engineering-run artifacts/checks/stage2_porto_e3a_given_route_pilot10_portable_math_4090s_seed42_engineering_attempt1 --output artifacts/runs/porto/stage2_porto_e3a_given_route_pilot10_portable_math_4090s_seed42_sft_attempt1
```

## porto E3-b given_route

| 方法组成 | 实际配置与对照 |
| --- | --- |
| 样本物理单元 | 完整 canonical trip；51,377 TRAIN / 2,422 VAL。 |
| 视图构造与覆盖范围 | 原始完整 native 视图的原始点与连续道路，保留首尾及不同时长。复用公开完整路线、原条件描述和 cadence 的 given_route prompt；答案是各臂冻结 tokenizer 的全轨迹真实 native 编码加 EOS。 |
| 输入特征与单位 | 冻结 Qwen 输入为实际整数 token ID、attention mask；原 tokenizer 的坐标归一化及道路静态特征保持原值。右补齐，用户/前缀/pad 不计损失。 |
| encoder/downsampling | 按 road occurrence 切最多 8 点块、保留尾块；三次 stride2；块间因果、块内双向；供本运行消费的 producer 编码已完成，本运行只训练 Qwen 适配器。 |
| token 时间/空间支持 | 每非空块一个 RQ4 tuple、点数 n∈[1,8]、道路 occurrence；空 occurrence 标记，无 tuple。 |
| quantizer/codebook | 原冻结 RQ4 32/64/128/256，量化维 64，无码本更新。 |
| decoder 与输出时间锚点 | Qwen 拟合有序助手答案及 EOS。当前未执行 GPS 解码或原点／时刻反变换。 |
| 初始化与冻结模块 | 固定 Qwen3-1.7B BF16，源 base 文件逐个 SHA；fresh seed42。只更新 FP32 LoRA r16、alpha32、dropout .05 和 mean-resize 的新增行。冻结轨迹 tokenizer checkpoint 647e0c9fb6e8f16af729966713ca49a01cd0ea653d282e881beb4f7a460292df。 |
| reconstruction/VQ loss | 不适用，原轨迹 tokenizer 冻结。 |
| 新增 loss 与权重 | 唯一监督目标权重 1，答案+EOS 的交叉熵之和除以整次更新的实际非忽略 label 数。 |
| 训练数据与超参数 | math SDPA，nonreentrant 梯度 checkpoint，AdamW lr5e−4/wd1e−4，β=.9/.999，eps1e−8、clip1、5% warmup 后线性衰减；microbatch2、global64、保留尾批，torch CPU randperm 42+epoch。基础预算 1606 更新。 |
| 评估对齐与指标 | 工程先验证 dense CE 与 answer-only CE，然后保存第一步并逐张量比较连续和恢复的第二步。正式记录每步、全域 TRAIN 覆盖及 checkpoint，VAL 生成/目的地准确率待训练结束。 |

工程 Git `355ee4c2bf1828874986aaa39290dbbf4ed42e62`，回执 `artifacts/checks/stage2_porto_e3b_given_route_pilot10_portable_math_4090s_seed42_engineering_attempt1/run.json` SHA-256 `342c760f0016ab25bb4bbf1037fa6d4688c8609d626f086a9f2c98eb9ce5bb4d`。对实际最重上下文与最重答案各选 64 条，重叠 27 条。两次参考更新加一次回放，393 个适配器张量、超容差 0、最大差 0。

```bash
CUDA_VISIBLE_DEVICES=6 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run --frozen python -m htp_reproduction.stage2_pilot10_portable_sft_run --city porto --variant E3-b --task given_route --sdpa-backend math --snapshot artifacts/portable_sft/e3_all_tasks_20261121_attempt2/transfer_manifest.json --snapshot-sha256 f8a94199924be097c8a3c89e3c8f9e898548b9db61ef5fb47e3a72055850dcdf --gpu 6 --mode engineering --output artifacts/checks/stage2_porto_e3b_given_route_pilot10_portable_math_4090s_seed42_engineering_attempt1
```

正式 Git `638fd0c9debbf11446b3cdb94ddd20ff853da3f2`，当前回执 `artifacts/runs/porto/stage2_porto_e3b_given_route_pilot10_portable_math_4090s_seed42_sft_attempt2/run.json`。精确状态持续写入跑次，末尾自动运行独立 CPU 验收。

```bash
CUDA_VISIBLE_DEVICES=6 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run --frozen python -m htp_reproduction.stage2_pilot10_portable_sft_run --city porto --variant E3-b --task given_route --sdpa-backend math --snapshot artifacts/portable_sft/e3_all_tasks_20261121_attempt2/transfer_manifest.json --snapshot-sha256 f8a94199924be097c8a3c89e3c8f9e898548b9db61ef5fb47e3a72055850dcdf --gpu 6 --mode full --engineering-run artifacts/checks/stage2_porto_e3b_given_route_pilot10_portable_math_4090s_seed42_engineering_attempt1 --output artifacts/runs/porto/stage2_porto_e3b_given_route_pilot10_portable_math_4090s_seed42_sft_attempt2
```

## porto E3-c given_route

| 方法组成 | 实际配置与对照 |
| --- | --- |
| 样本物理单元 | 完整 canonical trip；51,377 TRAIN / 2,422 VAL。 |
| 视图构造与覆盖范围 | 原始完整 native 视图的原始点与连续道路，保留首尾及不同时长。复用公开完整路线、原条件描述和 cadence 的 given_route prompt；答案是各臂冻结 tokenizer 的全轨迹真实 native 编码加 EOS。 |
| 输入特征与单位 | 冻结 Qwen 输入为实际整数 token ID、attention mask；原 tokenizer 的坐标归一化及道路静态特征保持原值。右补齐，用户/前缀/pad 不计损失。 |
| encoder/downsampling | 每非空道路 occurrence 作为一块，原 CNN 三次 stride2，块间因果、块内双向；供本运行消费的 producer 编码已完成，本运行只训练 Qwen 适配器。 |
| token 时间/空间支持 | 原生完整 RQ4 序列和 16 个秒级时长桶，空 occurrence 显式标志、无 token tuple。 |
| quantizer/codebook | 原冻结 RQ4 32/64/128/256，量化维 64，无码本更新。 |
| decoder 与输出时间锚点 | Qwen 拟合有序助手答案及 EOS。当前未执行 GPS 解码或原点／时刻反变换。 |
| 初始化与冻结模块 | 固定 Qwen3-1.7B BF16，源 base 文件逐个 SHA；fresh seed42。只更新 FP32 LoRA r16、alpha32、dropout .05 和 mean-resize 的新增行。冻结轨迹 tokenizer checkpoint f3140a578b21dca3b11ecfbd4870d277971e469693ad100d585c218d64db91b6。 |
| reconstruction/VQ loss | 不适用，原轨迹 tokenizer 冻结。 |
| 新增 loss 与权重 | 唯一监督目标权重 1，答案+EOS 的交叉熵之和除以整次更新的实际非忽略 label 数。 |
| 训练数据与超参数 | math SDPA，nonreentrant 梯度 checkpoint，AdamW lr5e−4/wd1e−4，β=.9/.999，eps1e−8、clip1、5% warmup 后线性衰减；microbatch2、global64、保留尾批，torch CPU randperm 42+epoch。基础预算 1606 更新。 |
| 评估对齐与指标 | 工程先验证 dense CE 与 answer-only CE，然后保存第一步并逐张量比较连续和恢复的第二步。正式记录每步、全域 TRAIN 覆盖及 checkpoint，VAL 生成/目的地准确率待训练结束。 |

工程 Git `355ee4c2bf1828874986aaa39290dbbf4ed42e62`，回执 `artifacts/checks/stage2_porto_e3c_given_route_pilot10_portable_math_4090s_seed42_engineering_attempt1/run.json` SHA-256 `9bae37b413b2f8179ddb45cc362d4424c0f10f66ab88cad2a9deed39797e9453`。对实际最重上下文与最重答案各选 64 条，重叠 23 条。两次参考更新加一次回放，393 个适配器张量、超容差 0、最大差 0。

```bash
CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run --frozen python -m htp_reproduction.stage2_pilot10_portable_sft_run --city porto --variant E3-c --task given_route --sdpa-backend math --snapshot artifacts/portable_sft/e3_all_tasks_20261121_attempt2/transfer_manifest.json --snapshot-sha256 f8a94199924be097c8a3c89e3c8f9e898548b9db61ef5fb47e3a72055850dcdf --gpu 5 --mode engineering --output artifacts/checks/stage2_porto_e3c_given_route_pilot10_portable_math_4090s_seed42_engineering_attempt1
```

正式 Git `638fd0c9debbf11446b3cdb94ddd20ff853da3f2`，当前回执 `artifacts/runs/porto/stage2_porto_e3c_given_route_pilot10_portable_math_4090s_seed42_sft_attempt2/run.json`。精确状态持续写入跑次，末尾自动运行独立 CPU 验收。

```bash
CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run --frozen python -m htp_reproduction.stage2_pilot10_portable_sft_run --city porto --variant E3-c --task given_route --sdpa-backend math --snapshot artifacts/portable_sft/e3_all_tasks_20261121_attempt2/transfer_manifest.json --snapshot-sha256 f8a94199924be097c8a3c89e3c8f9e898548b9db61ef5fb47e3a72055850dcdf --gpu 5 --mode full --engineering-run artifacts/checks/stage2_porto_e3c_given_route_pilot10_portable_math_4090s_seed42_engineering_attempt1 --output artifacts/runs/porto/stage2_porto_e3c_given_route_pilot10_portable_math_4090s_seed42_sft_attempt2
```
