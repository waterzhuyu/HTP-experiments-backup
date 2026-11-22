# Porto E3-a/b/c 给定道路生成 · 固定 10% VAL

## 研究问题与样本

固定 Porto 10% 整 trip，TRAIN 51,377，VAL 2,422，seed 42，TEST 封存。冻结三个布局各自的 tokenizer、Qwen3-1.7B 微调 adapter、输入道路和条件，以 E3-a 原输出总量为共同上限对已生成 token 流进行截断、GPS 解码和评分。预设空间生成门槛要求 E3-c 相对 E3-a 的生成指标平均下降不超过 5%，另有防泄漏目的地任务要求。

## 可复现的方法差异

| 方法组成 | E3-a | E3-b / E3-c | 变化 |
| --- | --- | --- | --- |
| 样本物理单元 | 同一完整行程请求 | 同一顺序和全 2,422 个请求 | 相同 |
| 视图与覆盖 | 给定道路完整行程；无截取输入 GPS | 相同 | 相同 |
| 输入特征与单位 | 641,838 个共享公开提示 token；已知路线、出发时刻等，公开 cadence 为 15 s | 逐请求公开输入 token 与道路完全一致 | 相同 |
| 编码器/downsampling | 源 tokenizer 在完整序列三次 stride 2 | 源 E3-b 路内最多 8 点；E3-c 每非空道路 occurrence 一个块、块间因果 | 使用各自冻结模型；本轮无新编码 |
| token 支持 | 原 HTP 格式的固定 8 点降采样支持、长度奇偶码 | E3-b 交错、路界截断、块点数；E3-c 交错、每非空道路块附 16 桶秒级时长 | 是 |
| quantizer/codebook | 64 维 RQ，32/64/128/256、完整四元组 | 相同码本容量、各自训练权重 | 容量相同 |
| decoder 与锚点 | 原 RQ Cartesian dx/dy 和进度，TRAIN 归一化，公开 cadence 还原生成点 | 同源道路逆变换；按各自已生成的点数或时长标记还原锚点 | 语法及时间锚点规则改变 |
| 初始化与冻结 | 冻结源 tokenizer 和已训练两轮 adapter | 相同基座、各自已认证权重，无再训练 | 各自源权重 |
| reconstruction/VQ loss | 闭环评分无训练 | 无训练 | 不适用 |
| 新增 loss | 无 | 无 | 不适用 |
| 超参数 | 原推理 seed 42，batch 16，math SDPA，temperature 0.7，top-p 0.95，top-k 20，生成 cap 768 | 同一采样设置；本次 CPU 后处理无新增采样或 GPU forward | 相同 |
| 评估对齐与指标 | 同 VAL 全分母，聚合 HTP8、PR-W、速度/停车/点数 JSD | 同一原序列与同总保留 token 规则；终止失败保留，空间指标仅有可解码轨迹时计算 | 配对诊断 |

每个臂独立轮转分配 token，每请求每轮一枚，已终止的请求让出预算，最后一轮按 SHA256(seed42 与行程 ID) 决定并列。每臂共保留 120,304 个输出 token（含 EOS，不计 padding）。无 EOS 截断不做真值修补。参考 GPS 在预测封存后使用，空间指标用全部参考和有效生成，物理指标保留失败桶。

## 原生成预算结果

| 指标 | E3-a | E3-b | E3-c |
| --- | --- | --- | --- |
| 有效 GPS | 2422 / 2,422 | 2385 / 2,422 | 2387 / 2,422 |
| 输出 token / 请求 | 49.67135 | 228.94220 | 228.22709 |
| GPU model generate 秒 | 964.50 | 4617.03 | 4504.78 |
| T_Dist | 0.00080332 | 0.00528263 | 0.00514532 |
| S_Dist | 0.01939893 | 0.02201484 | 0.01908815 |
| Radius | 0.00049995 | 0.00252122 | 0.00356708 |
| G_Den | 0.98331955 | 0.97706683 | 0.97644908 |
| G_Pat | 0.70270270 | 0.67857143 | 0.63157895 |
| R_Den | 0.98484172 | 0.97853659 | 0.97904591 |
| R_Pat | 0.85714286 | 0.80373832 | 0.76497696 |
| PR_Dist | 0.03142745 | 0.03402559 | 0.03374849 |
| PR-W（m） | 4.04645903 | 4.18660634 | 4.08705696 |
| 速度 JSD | 0.05225784 | 0.03831837 | 0.03697695 |
| 最长停车 JSD | 0.41156143 | 0.16687225 | 0.17036392 |
| 点数 JSD | 0.00007346 | 0.01863810 | 0.01836217 |

原预算失败：E3-b 给定道路不一致 26、格式外壳无效 7、达到上限 4；E3-c 道路不一致 24、格式外壳无效 7、达到上限 2、缺 content/boundary token 各 1。E3-b/c 输出总数为 554,498/552,766，E3-a 为 120,304；对应推理为 1.288643/1.257329/0.274733 GPU 小时。

## 共同输出预算结果

| 变体 | 原输出 token | 保留 token | 单请求分配最小–最大 | 截断 | 有效 GPS |
| --- | --- | --- | --- | --- | --- |
| E3-a | 120,304 | 120,304 | 28–164 | 0 | 2,422 |
| E3-b | 554,498 | 120,304 | 49–50 | 2,422 | 0 |
| E3-c | 552,766 | 120,304 | 49–50 | 2,422 | 0 |

独立读回核对了三臂全部 18 个原始及回放 Parquet 的 SHA256、发出及分配 token、对齐 ID、公开条件和 EOS。E3-a 的回放 GPS 和原评分逐条相同。E3-b/c 的全失败使空间指标无定义，三项扩展物理 JSD 均约为 1（失败桶保留）。这次固定 VAL 的共同输出 token 回放不支持 H2 的生成质量门槛。当前证据来自已生成序列的预算截断，训练 token 和实测 GPU 时间仍不同。Porto 三臂目的地验证需单独完成。

## 命令与证据

```bash
cd /workspace/guozuyu/HTP-full-reproduction-20261113
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.stage2_pilot10_emitted_token_budget \
  --arm E3-a artifacts/inference/stage2_porto_e3a_given_route_pilot10_val_seed42_20261122_4090s_attempt1 691b982313bb765bc09c4a36d25f054f5154e8374e0b815e2df5d2382c26a359 \
  --arm E3-b artifacts/inference/stage2_porto_e3b_given_route_pilot10_val_seed42_20261122_4090s_attempt1 1e29e4cc4fc9ba35912a240dabacebec50feeba67d6f62c73554e0222b2e5847 \
  --arm E3-c artifacts/inference/stage2_porto_e3c_given_route_pilot10_val_seed42_20261122_4090s_attempt1 503576eb99e04eb6bdbd326e3fbca52187d62e7855510b0297cd89d6396e968b \
  --snapshot artifacts/portable_sft/e3_all_tasks_20261121_attempt2/transfer_manifest.json \
  --snapshot-sha256 f8a94199924be097c8a3c89e3c8f9e898548b9db61ef5fb47e3a72055850dcdf \
  --output artifacts/diagnostics/stage2_porto_e3_given_route_pilot10_equal_emitted_budget_seed42_20261122_attempt1
```

- 回放与评分 revision `b850ad6d4f68e8f398de50dbeeb99f93490bfc82`。运行终态 SHA256 `d980c95f457fb2876dfff55430fa9228abcf7a6ec94e890d3d03a62c05d9ed58`，指标 `7511179275b2bce7b8c4f32adc27fadb43b83f925342abc6e89a29e6f63b48f3`。
- E3-a 原预算：`artifacts/diagnostics/stage2_porto_e3a_given_route_pilot10_portable_score_seed42_20261122_4090s_attempt1/metrics.json`，SHA256 `fc96359f9cab7bb41b525ba44f64d16ce9f6aa1dfeff2326899e2ca0ca35b816`，评分 revision `d8e1ac6a697b02bc8f8295e4a08a1d07292943a5`，解码收据 SHA256 `7b8b1c111aeb83cdbbfd2e4ddbc5ba361e27e225d5bfed908227bc37ae4b8721`。
- E3-b 原预算：`artifacts/diagnostics/stage2_porto_e3b_given_route_pilot10_portable_score_seed42_20261122_4090s_attempt1/metrics.json`，SHA256 `82a9b939824c96065ce6ce060a21693d163e6401da3a69256827648983cd7d51`，评分 revision `b850ad6d4f68e8f398de50dbeeb99f93490bfc82`，解码收据 SHA256 `f83dc818aa3ee2892f4c5412828cd5398b85fccdd325aebb8c69d16a87794fcd`。
- E3-c 原预算：`artifacts/diagnostics/stage2_porto_e3c_given_route_pilot10_portable_score_seed42_20261122_4090s_attempt1/metrics.json`，SHA256 `3ade8d02f6ce616ee0ce09399efeadad3cde5bccafee866462c61f3e6c58116a`，评分 revision `b850ad6d4f68e8f398de50dbeeb99f93490bfc82`，解码收据 SHA256 `0501886979b3e00a42d6d663ee1e1bb5397a301762a160100e6d7afaf3325922`。
- 输出 `artifacts/diagnostics/stage2_porto_e3_given_route_pilot10_equal_emitted_budget_seed42_20261122_attempt1`，CPU 0 GPU 小时。独立核验核对了字节、支持与账本，模型前向不在此轮重放。

## 同预算下的语法长度审计

给定路线有 R 次道路 occurrence。冻结 E3-b/c 语法容许在同一段列出多个道路 ID。即使把所有道路合在一段，只生成一个四层 RQ tuple 和一个长度标记，最短也需 R+9 个 token（含 EOS）。保持训练主要使用的每道路 occurrence 一个段时，允许其它路段用 empty、仅一个有效 tuple 的下界为 3R+7；若每个路段均有一个 tuple 则为 7R+3。每种 R 用实际 serializer 和 parser 对两变体验证，未更改数据、码本或生成。

| 城市 | 布局 | 请求数 | 低于 R+9 | 低于 3R+7 | 低于 7R+3 |
| --- | --- | --- | --- | --- | --- |
| chengdu | E3-b | 2605 | 94 | 1437 | 2515 |
| chengdu | E3-c | 2605 | 94 | 1418 | 2548 |
| porto | E3-b | 2422 | 1137 | 2417 | 2422 |
| porto | E3-c | 2422 | 1137 | 2417 | 2422 |

R 使用原封存的公开路线。逐行配额由原 `equal_share` 在相同 171,644 / 120,304 城市预算下重算。成都公开道路 occurrence 中位数 22，Porto 40。Porto 有 1,137 / 2,422 条连允许合段的语法最低值也超过逐请求配额，另外多数请求虽有较短的合法表示，已训练模型仍需用更长的序列来表达运动。表中 3R+7 和 7R+3 条件描述常用布局的开销，R+9 是现有语法在完整道路约束下的全局下界。此处没有评价缩短语法后的重建或训练质量。
