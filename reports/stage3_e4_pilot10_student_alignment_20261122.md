# E4 冻结 START 表征、内容对齐与弱标签范围

两套两条 TRAIN 路线的特征工程回放，以及两城全冻结 TRAIN 学生位置对齐已经完成。当前未执行正式师生拟合或学习效果评估。

| 方法组成 | 实现 |
| --- | --- |
| 样本物理单元 | 整条冻结 trip。每次道路出现对应一个教师向量和一个学生内容位置，重复道路保留各自序列位置。 |
| 视图与覆盖 | START 用未增强 full-native TRAIN 路线，包含没有原始 GPS 点的道路出现。E3-c 给定路线 TRAIN 的提示道路原子与教师路序逐条相同，目标答案的道路序及 EOS 同时核查。 |
| 输入与单位 | 256 维 START 末层隐藏态，输出道路和 CLS 表征。学生道路位置为 0 起始的 prefix token 索引。时间在教师输入中用 Unix 秒和当地分钟、星期，沿前一步认证样本。 |
| 编码与下采样 | START GAT eval 节点表缓存后直接查表，BERT 原算术不变。使用 FP32 teacher 前向，float16 存储。路段位置不开窗或下采样。学生读取共享 Qwen 末层因果状态。 |
| Token 支持 | 所有蒸馏位置必须在公开提示边界内。道路 ID、时间和 RQ 均沿 E3-c。 |
| 量化与码本 | START 连续向量，无独立 VQ；学生 E3-c 内容/韵律词表不变。 |
| 解码与输出锚点 | 本轮没有模型生成或 GPS 解码。正式生成使用学生真实输出，教师特征只作为 TRAIN 目标。 |
| 初始化与冻结 | 工程教师权重仅能在 engineering 模式回放，正式导出绑定完整教师预算和 SHA；教师参数冻结。学生投影和弱标签 head 用 seed42，集成时共享基座、LoRA 和原始任务。 |
| 重建与量化目标 | 共享 SFT answer+EOS 交叉熵，按整次累积更新监督 token 数归一化。E3-c 既有 VQ 与解码器复用。 |
| 新增损失 | baseline 无辅助；distill 为 0.1×逐道路出现 1−cos；distill_weak 同上并加 0.05×弱类型交叉熵，弱 head 读取给定路线道路隐藏态均值。分别按整次更新的道路数和可用弱标 trip 数归一化。next-road 微批无辅助目标。 |
| 数据与超参数 | 两城固定 seed42 10% 整 trip。此次运行为空 CUDA，GPU 小时 0。成都仅 TRAIN 读取 flag，Porto 仅 TRAIN 读取 call_type，两者仅供 distill_weak 训练。 |
| 评估与指标 | 独立 next-road 和给定路线生成。统一排除 travel_type，未打开该评估的标签文件。三个回归测试核对微批归一、有效前缀与弱标签边界；正式理解增量和生成下降 ≤5% 待测。 |

| 城市 | TRAIN trips | 对齐道路位置 | 工程导出特征 | 缓存前后最大差 | VAL next-road 有标签 / 请求 |
| --- | --- | --- | --- | --- | --- |
| Chengdu | 51,653 | 1,315,307 | 236 × 256 | 0 | 2,480 / 2,605 |
| Porto | 51,377 | 2,266,141 | 256 × 256 | 0 | 2,364 / 2,422 |

成都弱标签 TRAIN 计数 13,981 / 37,672。Porto 为 13,028 / 25,564 / 12,785。已随完整输入及沙箱数据在远端核查。运行在 `/workspace/guozuyu/HTP-full-reproduction-20261113`，空 CUDA、OMP/OPENBLAS/MKL 单线程，`nice -n 10`；对齐运行另设 `ARROW_NUM_THREADS=1`。

## chengdu

| 实验 | Git | run.json SHA-256 |
| --- | --- | --- |
| `stage3_chengdu_e4_start_pilot10_frozen_features_engineering_seed42_20261122_attempt1` | `37eee43c154b4e5fc79ce5cd3154c4fad46b130c` | `dd46cf60eeeb517a01215198c1816557796ff6b91e3c42bda716b2bd9c2f7218` |
| `stage3_chengdu_e4_pilot10_student_inputs_seed42_20261122_attempt1` | `b99cfe775562ecbf88a8fd540bf4a964a784384f` | `930567ea22a8e93b33a690152838baf9ce58e9611cfbb8b9603e60d4ae78a62e` |

```bash
uv run --frozen python -m htp_reproduction.stage3_e4_start_pilot10_features --city chengdu --mode engineering --teacher artifacts/checks/stage3_chengdu_e4_start_pilot10_teacher_engineering_seed42_20261122_attempt1 --teacher-sha256 0d2164a2f860647f02ffd832c318b82e193d3917f4f7d47a7bffffda536d1e54 --output artifacts/checks/stage3_chengdu_e4_start_pilot10_frozen_features_engineering_seed42_20261122_attempt1
uv run --frozen python -m htp_reproduction.stage3_e4_pilot10_student_inputs --city chengdu --occurrences artifacts/diagnostics/stage3_chengdu_e4_start_pilot10_teacher_inputs_seed42_20261122_attempt2 --occurrences-sha256 4fa118b4d4670db803f48a61241f42c220ecb90fa612709d63bcdd41ef721ce9 --given artifacts/stage2_tasks/stage2_chengdu_e3c_pilot10_given_route_corpus_seed42_attempt1 --given-proof artifacts/checks/stage2_chengdu_e3c_pilot10_given_route_corpus_terminal_seed42_attempt1.json --given-proof-sha256 b35fc3a55e822777f0076bc51786b6d552494249255ada746937dd11c91e310c --understanding artifacts/stage4_tasks/stage4_chengdu_e3c_pilot10_u_corpora_seed42_20261122_attempt1 --understanding-proof artifacts/checks/stage4_chengdu_e3c_pilot10_u_corpora_seed42_20261122_attempt1_verified.json --understanding-proof-sha256 22d040a373e43b3bdeaea4c4db20070372ff820627a3be3bd5e0ead1fac275e3 --weak artifacts/diagnostics/stage4_chengdu_pilot10_type_labels_seed42_20261122_attempt1 --weak-sha256 48d83d3529a05d2899f9d2860ca79efa19438561c813e263e259ac11a73e572a --output artifacts/stage3_tasks/stage3_chengdu_e4_pilot10_student_inputs_seed42_20261122_attempt1
```

## porto

| 实验 | Git | run.json SHA-256 |
| --- | --- | --- |
| `stage3_porto_e4_start_pilot10_frozen_features_engineering_seed42_20261122_attempt1` | `37eee43c154b4e5fc79ce5cd3154c4fad46b130c` | `16ff84106a7753119da326dc8cd4994edec99d4679dd5da8eb612fc1a36608ba` |
| `stage3_porto_e4_pilot10_student_inputs_seed42_20261122_attempt1` | `b99cfe775562ecbf88a8fd540bf4a964a784384f` | `97635850c956a795e5a011984b507400c30b1d1cd44af1e982be9e9658133edc` |

```bash
uv run --frozen python -m htp_reproduction.stage3_e4_start_pilot10_features --city porto --mode engineering --teacher artifacts/checks/stage3_porto_e4_start_pilot10_teacher_engineering_seed42_20261122_attempt1 --teacher-sha256 6f7191f4136cdb51704f229dfa0b65b357e94b3be4ec717bc274c7ec8599ae64 --output artifacts/checks/stage3_porto_e4_start_pilot10_frozen_features_engineering_seed42_20261122_attempt1
uv run --frozen python -m htp_reproduction.stage3_e4_pilot10_student_inputs --city porto --occurrences artifacts/diagnostics/stage3_porto_e4_start_pilot10_teacher_inputs_seed42_20261122_attempt2 --occurrences-sha256 19e27a69aeaa2751e75f6bdf6b1451d3e0117a8e4410e5b8301125659965fc58 --given artifacts/stage2_tasks/stage2_porto_e3c_pilot10_given_route_corpus_seed42_attempt1 --given-proof artifacts/checks/stage2_porto_e3c_pilot10_given_route_corpus_terminal_seed42_attempt1.json --given-proof-sha256 d7ef671f0fd6e3af5ff0cb5900d025d8c0361fadf710736ab099e19fbbfc4cf8 --understanding artifacts/stage4_tasks/stage4_porto_e3c_pilot10_u_corpora_seed42_20261122_attempt1 --understanding-proof artifacts/checks/stage4_porto_e3c_pilot10_u_corpora_seed42_20261122_attempt1_verified.json --understanding-proof-sha256 963039a68b88caf7e999b789fd6aacc9d91c6094dd718841fac74c190d07a755 --weak artifacts/diagnostics/stage4_porto_pilot10_type_labels_seed42_20261122_attempt1 --weak-sha256 7145e62069b749ea0b2c8eb45476b690b1b1c1a5b61512d643114cf1c0959588 --output artifacts/stage3_tasks/stage3_porto_e4_pilot10_student_inputs_seed42_20261122_attempt1
```

回归测试 `CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --frozen pytest -q tests/test_stage3_e4_pilot10_semantic_loss.py`，3 项通过。

[成都记录](https://app.notion.com/p/41fc24a261be81858decd2176a3a59dd) · [Porto 记录](https://app.notion.com/p/41fc24a261be812a9479ff64e313789a)
