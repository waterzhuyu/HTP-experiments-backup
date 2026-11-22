# 成都 E3-a/b/c 给定道路固定 10% VAL

## 研究问题、样本与源方法

成都 seed42 固定整 trip 10%，TRAIN 51,653、VAL 2,605，TEST 封存。同一完整轨迹请求的公开给定道路提示共 527,680 个有效 token。三 arm 使用各自已认证的冻结 RQ 与两轮 Qwen3-1.7B adapter。原推理采用同公开出发时刻和 cadence、math SDPA、batch16、temperature .7、top-p .95、top-k20、生成 cap768。此次在 CPU 读取已封存输出，保证按相同请求、预算和解码资格评价。

| 组成 | E3-a | E3-b / E3-c |
| --- | --- | --- |
| 样本、视图与输入 | 2,605 条完整 VAL，冻结公开道路和出发条件，不输入参考 GPS。 | 同一行程顺序、真实给定道路、提示与匹配标记。 |
| 编码与 token 支持 | 原 HTP 全轨迹三次 stride2、原长度奇偶码。 | E3-b 路段内最多 8 点；E3-c 路段 occurrence 加 16 桶秒级时长；两组交错序列。 |
| 量化和坐标 | 各自冻结四层 64 维 RQ，码本容量 32/64/128/256。 | 相同容量、各自训练权重和冻结词码。 |
| Decoder 和锚点 | 冻结进度/Cartesian dx/dy 头、选定 TRAIN 归一化，公开 10 s 间隔和原生成长度。 | 相同城市逆变换，用各自生成出的点数或时长确定点和时间；保留失败。 |
| 初始化、损失与超参 | 使用已有真实生成；本轮无新训练、encoder、损失、模型抽样或 GPU 前向。 | 同。各臂原推理设置一致，实际生成 token 和用时不同。 |
| 评估 | HTP8、PR-W 对全部参考与可解码生成几何；速度和最长停车 JSD 含全请求失败质量。 | 同源评分。公共预算按每请求逐轮一枚 token 计，终止让出预算，余数按 seed42 与 trip ID 的 SHA256 排序。截断无 EOS 计失败。 |

## 原预算表现

| 指标 | E3-a | E3-b | E3-c |
| --- | --- | --- | --- |
| 有效轨迹 | 2605 | 2498 | 2506 |
| 每请求输出 token | 65.89021 | 166.65681 | 162.32898 |
| T_Dist | 0.00047560 | 0.00056285 | 0.00036012 |
| S_Dist | 0.00152903 | 0.00441907 | 0.01072443 |
| Radius | 0.00065166 | 0.00064138 | 0.00082694 |
| G_Den | 0.98081940 | 0.97878418 | 0.97889208 |
| G_Pat | 0.64317181 | 0.65486726 | 0.67857143 |
| R_Den | 0.98622613 | 0.98256594 | 0.98379380 |
| R_Pat | 0.80373832 | 0.77777778 | 0.75229358 |
| PR_Dist | 0.03670971 | 0.04653420 | 0.04486985 |
| PR-W（m） | 4.07953984 | 4.52800912 | 4.51923858 |
| 速度 JSD | 0.02730539 | 0.05588413 | 0.04380585 |
| 最长停车 JSD | 0.17739641 | 0.22763153 | 0.21999022 |

E3-b 原预算 107 条失败，其中给定道路不一致 78、格式外壳 16、上限 9、缺 motion a/c/n 标记分别 2/1/1。E3-c 原预算 99 条失败，其中道路 71、格式 14、上限 14。E3-b 原预算首次 CPU 评分因工作区有未提交改动触发 clean Git 检查退出，未生成结果目录。在已清洁的提交下使用同一已封存推理和解码运行新 attempt；GPU 推理和解码均未重跑。

## 同输出预算结果

| 变体 | 原输出 token | 保留 token | 分配范围 | 截断 | 可解码 |
| --- | --- | --- | --- | --- | --- |
| E3-a | 171644 | 171644 | 28–212 | 0 | 2605 |
| E3-b | 434141 | 171644 | 37–67 | 2439 | 163 |
| E3-c | 422867 | 171644 | 37–67 | 2400 | 200 |

E3-b 截断后另有 3 条道路不一致，E3-c 另有 5 条。独立复查全部 18 个原预测/回放 Parquet 的 SHA、2,605 个有序 ID、公开提示长度与路线、逐条实际输出 token、预算分配和 EOS 状态。E3-b/c 的几何分数仅覆盖少量有效轨迹；全请求速度和最长停车 JSD 分别为 0.83538/0.88241 和 0.80575/0.85616，E3-a 为 0.02731/0.17740。按相同输出预算回放，两种交错布局的有效覆盖远低于 E3-a，H2 的生成门槛缺少支持。该证据对齐输出 token，实际训练 token 和 GPU 耗时仍有差异。Porto 的三组目的地还须完成。

## 运行命令

```bash
cd /workspace/guozuyu/HTP-full-reproduction-20261113
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.stage2_pilot10_emitted_token_budget \
  --arm E3-a artifacts/inference/stage2_chengdu_e3a_given_route_pilot10_val_seed42_attempt1 83f4a3f4f73bb55d5ba66d2db8008fb9ace392dd13f0758d2d102a274343b1f3 \
  --arm E3-b artifacts/inference/stage2_chengdu_e3b_given_route_pilot10_val_seed42_20261122_4090s_attempt1 8685c5099524b028862f814a9d305f49f1cf530192702910ae62d695b1fe56f2 \
  --arm E3-c artifacts/inference/stage2_chengdu_e3c_given_route_pilot10_val_seed42_attempt1 8edb51e9395c5e8a4534ac3e0a33ecc0781d9a551883c5a7bd8312a8fa2a0254 \
  --snapshot artifacts/portable_sft/e3_all_tasks_20261121_attempt2/transfer_manifest.json \
  --snapshot-sha256 f8a94199924be097c8a3c89e3c8f9e898548b9db61ef5fb47e3a72055850dcdf \
  --output artifacts/diagnostics/stage2_chengdu_e3_abc_given_route_pilot10_equal_emitted_budget_seed42_20261122_attempt1
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 ionice -c 3 uv run --frozen python -m htp_reproduction.stage2_pilot10_portable_evaluate \
  --mode score \
  --inference-run artifacts/inference/stage2_chengdu_e3b_given_route_pilot10_val_seed42_20261122_4090s_attempt1 \
  --inference-sha256 8685c5099524b028862f814a9d305f49f1cf530192702910ae62d695b1fe56f2 \
  --sft-verification artifacts/checks/stage2_chengdu_e3b_given_route_pilot10_portable_math_4090s_seed42_sft_terminal_attempt1.json \
  --sft-verification-sha256 851949c592730b6396f2679fa7f1c18f71edb3655f3925428c8c051a799e702f \
  --snapshot artifacts/portable_sft/e3_all_tasks_20261121_attempt2/transfer_manifest.json \
  --snapshot-sha256 f8a94199924be097c8a3c89e3c8f9e898548b9db61ef5fb47e3a72055850dcdf \
  --decode-run artifacts/diagnostics/stage2_chengdu_e3b_given_route_pilot10_portable_decode_seed42_20261122_4090s_attempt1 \
  --decode-sha256 4ee98cc0dcb5b3012d0aa0cf1f2ab79df96cf73233a96b8b07f0859116bce7a2 \
  --output artifacts/diagnostics/stage2_chengdu_e3b_given_route_pilot10_portable_score_seed42_20261122_4090s_attempt2
```

- 同预算回放 revision `625cdd4459945c111bf96049c3b9a24ac669408a`，运行收据 `c20a397d6515a1207a380966397520e88c5859424db9d652fac5d2c775811d04`，指标 `b76999d938ae098982c36ba9ce041553bb8aaf2f1dddb0c81eecd8e146a8f330`。
- E3-b 原预算评分 revision `86eda491950510a63b4ecd80b7ebb067930e473c`，运行收据 `6fdc7d1cbe7aea27171bbab25551420923a90a399931af28f59d003e15475535`，指标 `c547ef25c03eabd5537f1b092111364f1fa56ae34c489efcb0cbe05822c1fa01`，复用解码收据 `4ee98cc0dcb5b3012d0aa0cf1f2ab79df96cf73233a96b8b07f0859116bce7a2`。
- E3-a 原预算评分 `artifacts/diagnostics/stage2_chengdu_e3a_given_route_pilot10_portable_score_seed42_20261122_attempt2/metrics.json`，SHA256 `2d7f87bfbd7b784daaa8a6672739b643e7f64ed37676bbc23f4c932b80ee0b07`，revision `d3ef1ef42ef2ac6482227899b105698c29653b9f`。
- E3-c 原预算评分 `artifacts/diagnostics/stage2_chengdu_e3c_given_route_pilot10_portable_score_seed42_20261122_attempt2/metrics.json`，SHA256 `28f5717dbd8d8970c5bb357e9d4994519823b370b81ed12822011e033351eae4`，revision `b9b45aea260b33ec649b6e6587b16030e7d6f792`。

## 同预算下的语法长度审计

给定路线有 R 次道路 occurrence。冻结 E3-b/c 语法容许在同一段列出多个道路 ID。即使把所有道路合在一段，只生成一个四层 RQ tuple 和一个长度标记，最短也需 R+9 个 token（含 EOS）。保持训练主要使用的每道路 occurrence 一个段时，允许其它路段用 empty、仅一个有效 tuple 的下界为 3R+7；若每个路段均有一个 tuple 则为 7R+3。每种 R 用实际 serializer 和 parser 对两变体验证，未更改数据、码本或生成。

| 城市 | 布局 | 请求数 | 低于 R+9 | 低于 3R+7 | 低于 7R+3 |
| --- | --- | --- | --- | --- | --- |
| chengdu | E3-b | 2605 | 94 | 1437 | 2515 |
| chengdu | E3-c | 2605 | 94 | 1418 | 2548 |
| porto | E3-b | 2422 | 1137 | 2417 | 2422 |
| porto | E3-c | 2422 | 1137 | 2417 | 2422 |

R 使用原封存的公开路线。逐行配额由原 `equal_share` 在相同 171,644 / 120,304 城市预算下重算。成都公开道路 occurrence 中位数 22，Porto 40。Porto 有 1,137 / 2,422 条连允许合段的语法最低值也超过逐请求配额，另外多数请求虽有较短的合法表示，已训练模型仍需用更长的序列来表达运动。表中 3R+7 和 7R+3 条件描述常用布局的开销，R+9 是现有语法在完整道路约束下的全局下界。此处没有评价缩短语法后的重建或训练质量。
