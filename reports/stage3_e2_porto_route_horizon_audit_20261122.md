# E2 Porto 西区验证流强制收尾审计

该 CPU 快照锁定西区四因子实际验证推理按 canonical trip ID 排列的首 144 / 368 条完整记录。TEST 封存。原运行继续。下列数值适用于该有序前缀，完整验证集评分随后独立做。

| 停止类别 | 记录数 |
| --- | ---: |
| 256 道路出现上限，强制 close | 110 |
| 上限之内，无可行延续，强制 close | 20 |
| close 与延续均可用时选 close | 14 |
| 记录的 EOS 为真 | 144 |
| 记录的 token cap 为真 | 0 |

| 路线质量 | 实际采样输出 | 同输出首次合法 close 反事实 |
| --- | ---: | ---: |
| 平均道路出现次数 | 239.37 | 213.79 |
| 路线精确匹配 | 2.08% | 9.03% |
| 道路多重集 F1 | 14.90% | 20.93% |
| 有向转移多重集 F1 | 13.34% | 19.26% |
| 道路出现次数 MAE | 198.40 | 173.44 |
| 路长 MAE（米） | 21,267.37 | 18,386.29 |

参考平均道路出现 40.97 次，图上最少道路出现平均 31.26 次。生成每条平均重复道路出现 81.75 次，参考为 0.03 次。仅 20 条有更早的可行收尾时刻，110 条强制到顶中为 16 条。因此强制首个可行收尾的离线反事实只缓解了部分过长现象。

| 方法组成 | 运行定义 |
| --- | --- |
| 样本物理单元 | 冻结 Porto 西区 OD 请求及一条实际长度可变的道路 token 输出。 |
| 视图与覆盖 | 输入两个公开端点和区域静态有向图。按请求原序审计已落盘前缀。参考路序只用于离线打分。 |
| 输入与单位 | 静态道路 ID、道路出现次序、米制路长。GPS 和绝对时序不适用。 |
| 编码与下采样 | 使用源 Qwen E2 的实际生成；CPU 沿每条 token 序列按道路边界重放四原子路块。 |
| Token 支持 | 每道路出现 4 个原子。固定 256 路上限，open/close/EOS 共 3 个控制原子，总上限 1,027。 |
| 量化与码本 | 复用原静态共享四因子词表。给定端点通过同一目标图确定性解码因子歧义，候选使用零权重。 |
| 解码与输出锚点 | 重放每道路边界允许的收尾及后继。反事实保留实际输出到首次允许 close 的 token 前缀并附 close/EOS，再解析到相同公开端点。输出审计明细，不重跑 Qwen。 |
| 初始化与冻结 | 源 Qwen3 LoRA 的实际采样输出固定。CPU 不加载权重，不更新模型。 |
| 重建与 VQ 目标 | 不适用。 |
| 新增损失 | 无。 |
| 训练数据与超参数 | 源西区 TRAIN 8,121、VAL 368，seed42。CPU 仅审计已产出 144 条并锁定 JSONL 字节。 |
| 评估与指标 | 统计 EOS、强制上限、可行后继；道路/有向转移计数 F1、精确路序、米和道路出现次数的 MAE。反事实仅用于诊断当前输出。 |

## 实际采样协议

源日志显示 Transformers 4.57.6 继承基座的生成默认值。CPU 以同基座 generation_config 和相同准备方法回放，确认名义 `do_sample=False` 被模型默认值覆盖，实际为 `do_sample=True, temperature=0.6, top_k=20, top_p=0.95, num_beams=1, eos_token_id=151645`。原始道路 ID 对照继续采用同一有效参数。源码和现有推理产物保持原样。

## Porto 原始道路 ID 训练预检

西、东两区各用 8,121 个整 trip。每臂使用同一固定训练顺序、两轮 254 更新及与四因子臂相同的公共提示。西区每轮监督 token 361,482，四因子 1,372,839；东区 343,913，四因子 1,302,563。不同 token 数来自道路表示宽度。CPU 通过每轮样本覆盖和 16 个分片边界核查，GPU 训练未启动。后续沿用 Qwen3 BF16 冻结基座、FP32 LoRA 和新增 token 行，batch64、microbatch2、累积32、学习率 5e-4、5% warmup、LoRA r16/alpha32/dropout .05。完整方法详见相应 Notion 记录。

## 复现命令与证据

CPU 为空 CUDA，OMP、OPENBLAS、MKL 单线程，`nice -n 10`。预检另设 `TOKENIZERS_PARALLELISM=false`。权威工作区为 `/workspace/guozuyu/HTP-full-reproduction-20261113`。

| 运行 | Git | 终态 SHA-256 | 产物 |
| --- | --- | --- | --- |
| 西区路线前缀 | `bb0cc3843b9a76c0e74637d1d14ceaea59fcdc2c` | `ec957cac2279028a2bc694dc205d3703980f2e89a25e572abb7d37b5dd8e714b` | `artifacts/diagnostics/stage3_e2_porto_west_factors_qwen_graph_horizon_snapshot_seed42_20261122_attempt1/run.json` |
| 西区原始 ID 预检 | `002b17000a32e79addf0648267e2282095675aa5` | `7815ac792bc1185f63323bd506a2017fe81c2d20de5c8bcde54da9352158dae6` | `artifacts/checks/stage3_e2_porto_west_raw_qwen_train_preflight_seed42_20261122_attempt1/run.json` |
| 东区原始 ID 预检 | `002b17000a32e79addf0648267e2282095675aa5` | `217b59f75883bd6378831ee5a73949069714e2516ef6f3641d15fba6ac63606e` | `artifacts/checks/stage3_e2_porto_east_raw_qwen_train_preflight_seed42_20261122_attempt1/run.json` |

源推理 Git `4eade1013b7dd61ce78f996a5c4544b8112a8ac9`。预测 JSONL 快照 SHA `78055e0b4908f30ad875ee729e7e6962699de606551b5c5362b380ad3b3ea7df`。

```bash
uv run --frozen python -m htp_reproduction.stage3_e2_route_horizon_audit --mode snapshot --inference artifacts/inference/stage3_e2_porto_west_to_porto_west_factors_qwen_graph_val_seed42_20261122_attempt1 --corpus artifacts/stage3_tasks/stage3_e2_pilot10_qwen_route_corpus_seed42_20261122_attempt1 --conditions artifacts/diagnostics/stage4_porto_pilot10_od_conditions_seed42_20261122_attempt1 --output artifacts/diagnostics/stage3_e2_porto_west_factors_qwen_graph_horizon_snapshot_seed42_20261122_attempt1
uv run --frozen python -m htp_reproduction.stage3_e2_pilot10_route_sft --mode preflight --domain porto_west --representation raw --corpus artifacts/stage3_tasks/stage3_e2_pilot10_qwen_route_corpus_seed42_20261122_attempt1 --corpus-sha256 c193be55d003dad809f079e3302d8d82dff77b462ef8c3d3e11ed19224de6c26 --output artifacts/checks/stage3_e2_porto_west_raw_qwen_train_preflight_seed42_20261122_attempt1
uv run --frozen python -m htp_reproduction.stage3_e2_pilot10_route_sft --mode preflight --domain porto_east --representation raw --corpus artifacts/stage3_tasks/stage3_e2_pilot10_qwen_route_corpus_seed42_20261122_attempt1 --corpus-sha256 c193be55d003dad809f079e3302d8d82dff77b462ef8c3d3e11ed19224de6c26 --output artifacts/checks/stage3_e2_porto_east_raw_qwen_train_preflight_seed42_20261122_attempt1
```

匹配运行入口 `bash scripts/run_e2_porto_region_qwen_arm_20261122.sh porto_west raw --gpu PHYSICAL_GPU ATTEMPT_NUMBER`。

[快照审计](https://app.notion.com/p/41fc24a261be8101a4a2f5408c35dade) · [西区原始 ID](https://app.notion.com/p/41fc24a261be81608395f392f5623c62) · [东区原始 ID](https://app.notion.com/p/41fc24a261be81c3a35df106a4b86ef4)

## Porto 西区完整验证

4090s GPU 3 完成固定 10% VAL 的 368 条请求，seed42，TEST 封存。模型在西区 8,121 条 TRAIN 上跑两轮 254 次更新。所有 368 条输出均合法并命中公开端点。

| 指标 | 实际输出 | 首次允许闭合的诊断回放 |
| --- | ---: | ---: |
| 路线完全相同 | 9/368 | 31/368 |
| 道路出现 F1 | 0.150856 | 0.212896 |
| 有向转移 F1 | 0.135901 | 0.196772 |
| 道路数 MAE | 199.9103 | 174.0190 |
| 路长 MAE（米） | 21756.9139 | 18708.2395 |

286 条在 256 次道路出现时被迫闭合，51 条在终点无可继续时闭合，31 条仍有可行后继时选择闭合。实际输出平均 241.80 次道路出现，真实均值 41.89；53 条曾更早到达允许闭合的状态。诊断回放的误差仍较高。正式比较待原始道路 ID 及跨区对照。推理的实际默认采样见上文，入口未独立设定采样 RNG。

| 产物 | Git | run.json SHA256 |
| --- | --- | --- |
| `artifacts/inference/stage3_e2_porto_west_to_porto_west_factors_qwen_graph_val_seed42_20261122_attempt1` | `4eade1013b7dd61ce78f996a5c4544b8112a8ac9` | `3f85fa01f7644c6476d011644de828ca0e37ca87789a823f76270955c777d4f6` |
| `artifacts/diagnostics/stage3_e2_porto_west_to_porto_west_factors_qwen_graph_val_seed42_20261122_attempt1_scored` | `6dc8a0385072215968fb5683b09f978778de8899` | `b0cd91e1a007ade6b9de02c93fb4ce98ae4fcadd0fb92e197556ea20919379bc` |
| `artifacts/diagnostics/stage3_e2_porto_west_factors_qwen_graph_horizon_terminal_seed42_20261122_attempt1` | `a1a6220b6a28229e29f55d718cc229f25fc1029b` | `4a2e53513b421ae6ec4eb5929fae956133e539175f255445f49cc63bac` |

西区的同一适配器已开始跑东区 773 条 VAL。[Notion 完整记录与运行命令](https://app.notion.com/p/41fc24a261be81d38bcbe17c454f4513)

## Porto 西区原始道路 ID 与四因子的终止配对

两臂使用相同的西区 8,121 条 TRAIN、2 轮 254 次更新、完整 368 条西区 VAL、公开 OD 和目标静态有向图。逐条比较两份终态审计，核对 canonical trip ID、参考道路出现数、参考重复道路出现数和图上最少道路出现数。原始道路 ID 每道路出现 1 个 token，四因子每道路出现 4 个 token。两臂各有 open、close、EOS，统一最多 256 次道路出现，对应 259 和 1,027 个输出 token。适配器与词表分别使用各自终态，基础模型相同。

终态回放读取原始生成 token，在每个道路边界重放允许的后继与闭合。可行闭合是路线上存在通向公开终点的合法解析。首次合法闭合反事实截断同一次输出的前缀并补 close/EOS，随后按原图解码。评分和回放逐条使用相同真实路序与米制静态路长。CPU 没有加载任何权重、训练、GPS 重建或生成新模型输出。两个源推理在 Transformers 4.57.6 下继承同一模型采样配置，实际 do_sample=true、temperature=0.6、top_k=20、top_p=0.95、num_beams=1。seed42 固定数据和训练，源推理没有独立设置采样随机种子。

| 西区 VAL，368 条 | 原始道路 ID | 四因子 |
| --- | ---: | ---: |
| 新增词表 | 10,539 | 28 |
| TRAIN 每轮监督 token | 361,482 | 1,372,839 |
| 实际输出平均 token | 237.44 | 970.18 |
| 合法且到达公开端点 | 368 | 368 |
| 256 次道路出现时强制闭合 | 276 | 286 |
| 无可行后继时强制闭合 | 47 | 51 |
| 尚有可行后继时选择闭合 | 45 | 31 |
| 实际道路出现次数均值 | 234.44 | 241.80 |
| 首次合法闭合反事实道路出现次数均值 | 211.45 | 215.59 |
| 实际完整路序 exact | 18 / 368 | 9 / 368 |
| 首次合法闭合反事实完整路序 exact | 36 / 368 | 31 / 368 |
| 实际道路出现多重集 F1 | 18.72% | 15.09% |
| 实际有向转移多重集 F1 | 17.31% | 13.59% |
| 实际路长 MAE（m） | 17,096.25 | 21,756.91 |

同一实际请求上，5 条两臂均准确、13 条仅原始道路 ID 准确、4 条仅四因子准确、346 条两臂均有路线差异。参考路线平均 41.89 次道路出现，图内最少道路出现平均 31.80 次。两臂均报告 368 个 EOS 和 0 个通用 token-cap，因此需要以图约束回放区分主动闭合和被上限强制闭合。四因子显著缩减新增词表，同时增加监督与生成序列长度。在这份单次西区生成中，原始道路 ID 的路线匹配与长度误差更好。两臂的首次合法闭合反事实仍明显长于参考；东区原始 ID 验证待通用 GPU 资源。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
nice -n 10 ionice -c 3 uv run --frozen python -m htp_reproduction.stage3_e2_route_horizon_audit \
  --mode terminal \
  --inference artifacts/inference/stage3_e2_porto_west_to_porto_west_raw_qwen_graph_val_seed42_20261122_attempt1 \
  --corpus artifacts/stage3_tasks/stage3_e2_pilot10_qwen_route_corpus_seed42_20261122_attempt1 \
  --conditions artifacts/diagnostics/stage4_porto_pilot10_od_conditions_seed42_20261122_attempt1 \
  --output artifacts/diagnostics/stage3_e2_porto_west_raw_qwen_graph_horizon_terminal_seed42_20261122_attempt1
```

原始 ID 回放运行 Git `3cecb870fcdb976a2a8554e33bff49a1a365527a`，终态 SHA-256 `81f2aa5223ccf139f47ba795bcd1a4ce6259093a2711972c6385b22219191b5b`，逐轨迹审计 SHA-256 `fe6100445c371c7d048eecb1fae6dfc5bb10ed3c9ebb46ca51dbd86f294fc657`。原始 ID 与因子评分的 run.json SHA-256 分别为 `11d10882a98003036918bd3607000017dc9624e6636a082dc33c9e011e402b90` 与 `b0cd91e1a007ade6b9de02c93fb4ce98ae4fcadd0fb92e197556ea20919379bc`。两套终态回放逐条 emitted 指标与正式评分一致。
