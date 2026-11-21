# H4 双城七任务冻结 VAL 输入与预算验收

2026-11-22，4090s CPU，固定 10% 整轨迹，seed42。验收目标是三个 E3 变体及所有五个 SFT 组共用同城的冻结 VAL 请求，模型入口只能收到 prompt。源语料、具体原始视图和标签定义见 [理解语料](stage4_pilot10_understanding_corpora_20261122.md)、[起终点语料](stage4_pilot10_od_corpora_20261122.md) 与 [训练输入预检](stage4_pilot10_sft_stream_20261122.md)。

| 方法组成 | 对照 | 本次配置 | 变化 |
| --- | --- | --- | --- |
| 样本物理单元 | 已验收的七项任务 VAL 语料 | 每项任务，一条固定冻结整 trip 请求。按城市、变体、任务与 canonical trip ID 配对。 | 沿用源配置 |
| 视图构造与覆盖 | 已验收的七项任务 VAL 语料 | 给定路线与起终点各用其已验收的条件。目的地和次道路沿用先裁最后 20% 原始 GPS 点再重编码的前缀。三分类沿用原生全序列。没有新增重采样、插值或重配对。 | 沿用源配置 |
| 输入特征与单位 | 已验收的七项任务 VAL 语料 | 继承各任务既有 road、GP/RQ 及文本条件。实际只导出原 Qwen int32 prompt ID、长度、匹配状态及 SHA。张量为 [B,Lmax]，以原 pad ID 左填充，mask 从左侧 0 到有效位置 1，position IDs 对每条序列从 0 开始。 | 新增 prompt-only 张量与验收 |
| encoder/downsampling | 已验收的七项任务 VAL 语料 | 加载经过认证的三个 E3 语料。encoder 层、步长和块支持沿用各变体，不在该流程中重跑轨迹 encoder。 | 沿用源配置 |
| token 时间/空间支持 | 已验收的七项任务 VAL 语料 | 原生道路与 GP token 物理支持沿用具体任务编码。只切既有 assistant prefix 边界，答案尚未进入推理张量。 | 沿用源配置 |
| quantizer/codebook | 已验收的七项任务 VAL 语料 | 沿用各变体已生成的 E3 RQ tuple、整城市共享 Qwen 词表与原特殊 token ID。代码未拟合码本。 | 沿用源配置 |
| decoder 与输出时间锚点 | 已验收的七项任务 VAL 语料 | 无模型输出，未执行 GPS 解码。未来生成端同一任务公平使用从 TRAIN 得到的共用 cap。 | 沿用源配置 |
| 初始化与冻结模块 | 已验收的七项任务 VAL 语料 | CPU 预检不加载 Qwen 模型权重，不执行参数更新。tokenizer 实际加载自对应认证产物，权重初始化和冻结不适用。 | 沿用源配置 |
| reconstruction/VQ loss | 已验收的七项任务 VAL 语料 | 没有训练，不计算重建或 VQ 损失。 | 沿用源配置 |
| 新增 loss 与权重 | 已验收的七项任务 VAL 语料 | 无。 | 沿用源配置 |
| 训练数据与超参数 | 已验收的七项任务 VAL 语料 | seed42 固定 10% TRAIN/VAL。VAL 完全物理重放 batch16，未使用 TEST。生成长度上限只读取完整 TRAIN 的目标 token 最大值。优化器等训练超参不适用。 | 沿用源配置 |
| 评估对齐与指标 | 已验收的七项任务 VAL 语料 | 按 canonical trip ID 比较整城三个变体，每任务所有请求保留。验证准确 prompt、顺序、SHA、mask 与位置、长度预算。未来道路用静态全道路 token 排序，三分类为自由贪心解码，记录无法解析和达到 cap 的结果。 | 新增 prompt-only 张量与验收 |

完成标准为原版提示重新编码与保存的 assistant prefix 精确相等，逐行的 canonical trip ID、词表、长度和 SHA 均一致，不裁剪请求。全部标签和答案文本留在认证评分来源。缺标签样本仍进入推理请求；按任务记录实际评分支持。未调用模型推理。

| 城市 | 每任务请求 | 每变体请求 | 次道路可评分 | 异常停车可评分 | 其余任务可评分（每任务） |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chengdu | 2605 | 18235 | 2480 | 2602 | 2605 |
| Porto | 2422 | 16954 | 2364 | 2422 | 2422 |

全部 105,567 个请求、6,615 个 CPU 推理输入批次均通过，测试 6 项通过。实际训练与模型调用均为 0。每项生成的上限取六个完整 TRAIN 最大答案长度的最大值向上取 256 的倍数，最大均为 717，得到给定路线和起终点共用的上限 768。生成固定采样 temperature 0.7、top-k 20、top-p 0.95、单样本、seed42。两道路任务只读取下一 token logits，完整静态道路词表排序，平分按 road ID；三分类最多生成 8 个 greedy token，记录 cap 和无效回答。相同任务固定 batch 16，输出上限一致，实际 token 成本仍需统计。

成都与 Porto 的 E3-a 第一次打包均在每 token 计算词表大小时手动中止，保留原 run 与 KeyboardInterrupt。独立 Qwen 基准的 200 次词表大小查询为 11.686 秒。第二次将同一校验的词表查询移至每批一次，数据、答案边界、种子、预算和算法规则均沿用。两城重跑已成功。

## 运行与完整记录

运行目录为 `4090s:/workspace/guozuyu/HTP-full-reproduction-20261113`。

| 运行 | 状态 | Git | SHA-256 |
| --- | --- | --- | --- |
| `artifacts/stage4_val_packets/stage4_chengdu_e3a_pilot10_val_prompts_seed42_20261122_attempt1/run.json` | failed | `7ea448252e80c2f22ae16fa4e25f9728c7829b60` | `813c46c402a994e068dea14d0c2df313d1a7a2a4620cc2e44e6c11f871951830` |
| `artifacts/stage4_val_packets/stage4_chengdu_e3a_pilot10_val_prompts_seed42_20261122_attempt2/run.json` | completed | `a2e0bd88375613d5fa38a72435f1ff57e3551e79` | `7299540a264cd2adaf19c21cdbd0f7e53321f3c5d81a9fadaa895c8d04e2ed56` |
| `artifacts/stage4_val_packets/stage4_chengdu_e3b_pilot10_val_prompts_seed42_20261122_attempt1/run.json` | completed | `78f1d5989d08ec36be889ebb0b04c04a272b3c17` | `df5b137c20fd5f6fd0625588a270956938e626c2fa86a03e5952d3e9a1bdabf1` |
| `artifacts/stage4_val_packets/stage4_chengdu_e3c_pilot10_val_prompts_seed42_20261122_attempt1/run.json` | completed | `a2e0bd88375613d5fa38a72435f1ff57e3551e79` | `75bd70de7dc72125fd578a50925283fd5bf52e67ab4adc25df62f3d3d0f34f68` |
| `artifacts/stage4_val_packets/stage4_porto_e3a_pilot10_val_prompts_seed42_20261122_attempt1/run.json` | failed | `7ea448252e80c2f22ae16fa4e25f9728c7829b60` | `9eb8b553dc1b25c846f1b8460d90a0b5f2b1b0400b62a49b07a33763a73bb9ae` |
| `artifacts/stage4_val_packets/stage4_porto_e3a_pilot10_val_prompts_seed42_20261122_attempt2/run.json` | completed | `a2e0bd88375613d5fa38a72435f1ff57e3551e79` | `f5ba108ded6077143c4a2c942102885bbef305c012806e712810b3b7a24445f7` |
| `artifacts/stage4_val_packets/stage4_porto_e3b_pilot10_val_prompts_seed42_20261122_attempt1/run.json` | completed | `78f1d5989d08ec36be889ebb0b04c04a272b3c17` | `b7c0f0b0bce987f0e93c4ea8cfc6b0e062494bed2818e57b0457569e45d86664` |
| `artifacts/stage4_val_packets/stage4_porto_e3c_pilot10_val_prompts_seed42_20261122_attempt1/run.json` | completed | `a2e0bd88375613d5fa38a72435f1ff57e3551e79` | `7c9ae0ca01dd43479c79b2e3a27a53e37077e546a848038df8aaea6af914ecf0` |
| `artifacts/checks/stage4_pilot10_h4_val_preflight_seed42_20261122_attempt1.json` | completed | `18d2a9fe2163083bca4738eec35c6c6780dd00c9` | `ff0560ccf3cc709c3630eb4a0073de6e885198d5acc0860c9e399923200600b4` |

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 ionice -c 2 -n 7 uv run --frozen python -m htp_reproduction.stage4_pilot10_val_packet --city chengdu --variant E3-a --u-verification artifacts/checks/stage4_chengdu_e3a_pilot10_u_corpora_seed42_20261122_attempt1_verified.json --u-verification-sha256 3532b53ed48a66df1b8c1d71afcf80b06e7f0e954a81469ea8277187143f787d --od-verification artifacts/checks/stage4_chengdu_e3a_pilot10_od_corpus_seed42_20261122_attempt1_verified.json --od-verification-sha256 1d8307d9334b5a82d71b5a781272f3ecd3fc53953a3ded097f3c06d3b7bc0711 --output artifacts/stage4_val_packets/stage4_chengdu_e3a_pilot10_val_prompts_seed42_20261122_attempt1
```

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 ionice -c 2 -n 7 uv run --frozen python -m htp_reproduction.stage4_pilot10_val_packet --city chengdu --variant E3-a --u-verification artifacts/checks/stage4_chengdu_e3a_pilot10_u_corpora_seed42_20261122_attempt1_verified.json --u-verification-sha256 3532b53ed48a66df1b8c1d71afcf80b06e7f0e954a81469ea8277187143f787d --od-verification artifacts/checks/stage4_chengdu_e3a_pilot10_od_corpus_seed42_20261122_attempt1_verified.json --od-verification-sha256 1d8307d9334b5a82d71b5a781272f3ecd3fc53953a3ded097f3c06d3b7bc0711 --output artifacts/stage4_val_packets/stage4_chengdu_e3a_pilot10_val_prompts_seed42_20261122_attempt2
```

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 ionice -c 2 -n 7 uv run --frozen python -m htp_reproduction.stage4_pilot10_val_packet --city chengdu --variant E3-b --u-verification artifacts/checks/stage4_chengdu_e3b_pilot10_u_corpora_seed42_20261122_attempt1_verified.json --u-verification-sha256 d9498b1aa61da9195e34712963829fefd5f9731368534d5dfbcdf85bc59cb482 --od-verification artifacts/checks/stage4_chengdu_e3b_pilot10_od_corpus_seed42_20261122_attempt1_verified.json --od-verification-sha256 283b98dbeacb2cacff9bf43a1d272e37507e8e2ee3af9c2f02a4f9acc314754c --output artifacts/stage4_val_packets/stage4_chengdu_e3b_pilot10_val_prompts_seed42_20261122_attempt1
```

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 ionice -c 2 -n 7 uv run --frozen python -m htp_reproduction.stage4_pilot10_val_packet --city chengdu --variant E3-c --u-verification artifacts/checks/stage4_chengdu_e3c_pilot10_u_corpora_seed42_20261122_attempt1_verified.json --u-verification-sha256 22d040a373e43b3bdeaea4c4db20070372ff820627a3be3bd5e0ead1fac275e3 --od-verification artifacts/checks/stage4_chengdu_e3c_pilot10_od_corpus_seed42_20261122_attempt1_verified.json --od-verification-sha256 4767909501227038fc691f14e407498ffb93de77bebeed536ed4a905cabe297a --output artifacts/stage4_val_packets/stage4_chengdu_e3c_pilot10_val_prompts_seed42_20261122_attempt1
```

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 ionice -c 2 -n 7 uv run --frozen python -m htp_reproduction.stage4_pilot10_val_packet --city porto --variant E3-a --u-verification artifacts/checks/stage4_porto_e3a_pilot10_u_corpora_seed42_20261122_attempt1_verified.json --u-verification-sha256 3e99d609aaec2c2bda1782036041a09c251d875ccde5c252f525ff684790b238 --od-verification artifacts/checks/stage4_porto_e3a_pilot10_od_corpus_seed42_20261122_attempt1_verified.json --od-verification-sha256 d48ce9c5755609df1008461e22e5a20b380222a3a487b6d4263a8ca5ff508599 --output artifacts/stage4_val_packets/stage4_porto_e3a_pilot10_val_prompts_seed42_20261122_attempt1
```

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 ionice -c 2 -n 7 uv run --frozen python -m htp_reproduction.stage4_pilot10_val_packet --city porto --variant E3-a --u-verification artifacts/checks/stage4_porto_e3a_pilot10_u_corpora_seed42_20261122_attempt1_verified.json --u-verification-sha256 3e99d609aaec2c2bda1782036041a09c251d875ccde5c252f525ff684790b238 --od-verification artifacts/checks/stage4_porto_e3a_pilot10_od_corpus_seed42_20261122_attempt1_verified.json --od-verification-sha256 d48ce9c5755609df1008461e22e5a20b380222a3a487b6d4263a8ca5ff508599 --output artifacts/stage4_val_packets/stage4_porto_e3a_pilot10_val_prompts_seed42_20261122_attempt2
```

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 ionice -c 2 -n 7 uv run --frozen python -m htp_reproduction.stage4_pilot10_val_packet --city porto --variant E3-b --u-verification artifacts/checks/stage4_porto_e3b_pilot10_u_corpora_seed42_20261122_attempt1_verified.json --u-verification-sha256 5d5384d53798e457fd4f78fab65eda0b035d53b43fe770383cd9557d34d93ef1 --od-verification artifacts/checks/stage4_porto_e3b_pilot10_od_corpus_seed42_20261122_attempt1_verified.json --od-verification-sha256 48296a677fda1a979d8717d36e237ff2e9aafbf9d2c609eeb2aafb27ca54ddfb --output artifacts/stage4_val_packets/stage4_porto_e3b_pilot10_val_prompts_seed42_20261122_attempt1
```

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 ionice -c 2 -n 7 uv run --frozen python -m htp_reproduction.stage4_pilot10_val_packet --city porto --variant E3-c --u-verification artifacts/checks/stage4_porto_e3c_pilot10_u_corpora_seed42_20261122_attempt1_verified.json --u-verification-sha256 963039a68b88caf7e999b789fd6aacc9d91c6094dd718841fac74c190d07a755 --od-verification artifacts/checks/stage4_porto_e3c_pilot10_od_corpus_seed42_20261122_attempt1_verified.json --od-verification-sha256 ffa8bd913420feb12d0d527d55a6dcb68ac325bf24e3288cb197c172576af10b --output artifacts/stage4_val_packets/stage4_porto_e3c_pilot10_val_prompts_seed42_20261122_attempt1
```

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage4_pilot10_val_preflight --packet artifacts/stage4_val_packets/stage4_chengdu_e3a_pilot10_val_prompts_seed42_20261122_attempt2 7299540a264cd2adaf19c21cdbd0f7e53321f3c5d81a9fadaa895c8d04e2ed56 --packet artifacts/stage4_val_packets/stage4_chengdu_e3b_pilot10_val_prompts_seed42_20261122_attempt1 df5b137c20fd5f6fd0625588a270956938e626c2fa86a03e5952d3e9a1bdabf1 --packet artifacts/stage4_val_packets/stage4_chengdu_e3c_pilot10_val_prompts_seed42_20261122_attempt1 75bd70de7dc72125fd578a50925283fd5bf52e67ab4adc25df62f3d3d0f34f68 --packet artifacts/stage4_val_packets/stage4_porto_e3a_pilot10_val_prompts_seed42_20261122_attempt2 f5ba108ded6077143c4a2c942102885bbef305c012806e712810b3b7a24445f7 --packet artifacts/stage4_val_packets/stage4_porto_e3b_pilot10_val_prompts_seed42_20261122_attempt1 b7c0f0b0bce987f0e93c4ea8cfc6b0e062494bed2818e57b0457569e45d86664 --packet artifacts/stage4_val_packets/stage4_porto_e3c_pilot10_val_prompts_seed42_20261122_attempt1 7c9ae0ca01dd43479c79b2e3a27a53e37077e546a848038df8aaea6af914ecf0 --output artifacts/checks/stage4_pilot10_h4_val_preflight_seed42_20261122_attempt1.json
```

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen pytest -q tests/test_stage4_pilot10_val_inputs.py tests/test_verify_stage4_pilot10_joint_sft.py tests/test_stage4_pilot10_joint_sft_run.py tests/test_stage4_pilot10_train_stream.py
```

下一步使用真实训练终态的 adapter 对冻结请求逐项推理，验证实际解码、标签可评分分母和五组对比。当前只验收数据和预算，H4 结论未产生。
