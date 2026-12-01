# 阶段四条件文本打乱对照

固定两城的 10% 整 trip VAL，seed42，TEST 封存。覆盖给定路线和起终点两个生成任务。每个城市内，按给定路线、起终点顺序，从 NumPy PCG64（SeedSequence([42,城市索引])）抽取置换。接收方保持原 trip ID 与原目标，供体提供完整同任务公开条件。三个变体共用同一次置换；无自配对，且每个变体的每条 prompt 指纹都变化。

CPU 预检用原左填充、attention mask 和 position ID 重放两臂，批 16，每项仍为 768 输出上限。全部 60,324 次输入张量边界通过检查。给定路线置换改变了批次填充槽位，总有效输入 token 数保持一致。起终点填充和有效 token 数均相同。输入和预算的固化由提交 `dfdd188efaa8da4d4251c448827b498e044a4847` 完成。

| 城市 | 每任务每臂请求数 | 给定路线置换尝试 | 起终点置换尝试 | 预检 run.json SHA256 |
| --- | ---: | ---: | ---: | --- |
| Chengdu | 2605 | 1 | 6 | `6b62d7c2ddedeee386ac2bfb2af84e28b7ed7fed288e64250e90c59123b55ad0` |
| Porto | 2422 | 13 | 4 | `a0a31632964a4450db7e0fe913b42c9586a528db35ddbcd54acb51b110fe848a` |

## 执行与评分

两臂从同一个独立核验完成的 H4 训练适配器前向。采样的均匀随机数由接收方 trip ID、城市、任务和 seed42 派生，不因供体变化或其它请求提前结束而改变。temperature .7、top-k 20、top-p .95，BF16 + Math SDPA，固定 EOS 协议。给定路线的 GPS 解码以实际给模型的原路线或供体路线为锚点，起终点任务按实际输出的路线解码。两臂只用原接收方的 GPS、道路和起终点条件评分，报告 HTP8、物理分布、有效覆盖、端点 GPS 误差，OD 另报合法与条件满足率。按指标方向报告绝对和相对退化，分母为原条件指标的绝对值，零分母时相对值记空。

入口提交分别为 `6365969b612ff1f0dfd9670dda96b349b691e6d9`（推理）与 `ee55f3e539b5fa6ad13feaf1c43fdacee28b1f1e`（评分）。CPU 已检查两城两任务三变体的实际输入绑定、种子配对及供体路线锚点。正式评分需要真实 GPU 产物。以下在 4090s 权威工作目录使用各城真实计划、同一个适配器终态和唯一输出目录运行。

```sh
gen="artifacts/inference/$run_name"
CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.stage4_pilot10_condition_infer --task "$task" --variant "$variant" --plan "$plan" --plan-sha256 "$plan_sha" --train-packet "$train_packet" --terminal "$terminal" --terminal-sha256 "$terminal_sha" --gpu "$gpu" --output "$gen"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage4_pilot10_condition_score --inference "$gen" --inference-sha256 "$(sha256sum "$gen/run.json" | cut -d' ' -f1)" --output "$score"
```

[Notion 输入验收](https://app.notion.com/p/41fc24a261be813788ecf047fbdbec39)

## 生产入口升级后的可用置换清单

H4 推理增加随机骨干恢复路径后，用同一冻结公众提示重新执行置换预检。两个城市、两项任务的供体文件与首次运行逐字节一致，预算和输入验收结果一致。正式配对推理读取以下 attempt2 清单。更新后的入口也支持经独立核验的随机和预训练骨干。

| 城市 | 当前计划相对目录 | run.json SHA256 |
| --- | --- | --- |
| Chengdu | `artifacts/checks/stage4_chengdu_pilot10_condition_shuffle_seed42_20261122_attempt2` | `888b1f83476bcc32c95feb48226b27418b693c5a1f20bad367428b26b7c8c63e` |
| Porto | `artifacts/checks/stage4_porto_pilot10_condition_shuffle_seed42_20261122_attempt2` | `4d5583ad6694fb5e295cf3c1780f697268a277e74dcb60d59450897fe8df69b2` |

H4 接入连续输入后更新到 attempt3。双城的四份供体文件、输入预算与 attempt2 一致。当前可用 `run.json` SHA256 为 Chengdu `991542d44cf4174d2d68b1821bdbb8a9accc67f8911b93880e52cadae2cb5cec` 和 Porto `aa30de0f57bcb3e1ffa7422b15c78f4ca7b93378a37d8aaac475306eb7330a94`。

## 2026-12-01｜成都 E3-a 给定路线正式 VAL

检验固定生成器在公开路线被同城供体路线替换时，对真实接收方行程的条件敏感性。两臂同为 2,605 条接收方请求，来自固定原生整趟 10% Chengdu VAL。使用 seed 42 的冻结 attempt3 条件置换，禁止自配对。TRAIN 为对应冻结 51,653 条整趟，原 TRAIN/VAL 用户隔离。测试集封存。

| 方法组成 | 真实路线 | 打乱路线 |
| --- | --- | --- |
| 样本物理单元 | 接收方的完整原生 trip | 同一接收方完整原生 trip |
| 视图构造与覆盖范围 | 给定接收方原始完整道路序列 | 使用同城 VAL 同任务无自配对置换，提供供体的完整公开道路序列，目标继续使用接收方 |
| 输入特征与单位 | 原公开道路 ID 的提示文本，batch 16 左填充，按有效 token 构造注意力掩码和位置 ID | 以相同模板替换路线；单批填充长度依实际道路序列 |
| 编码器与降采样 | 冻结 E3-a 全趟 RQVAE，三层 stride 2，潜空间 64 维 | 复用同一 E3-a 语义，盲推无新增编码训练 |
| Token 时间与空间支持 | 输出完整 RQ tuple 和三层长度位，长 N 的原生视图对应 ceil(N/8) 个潜码位置 | 同一输出支持 |
| 量化器与码本 | 冻结残差量化四阶 32/64/128/256，每层 64 维，逐层最小平方欧氏距离 | 同一码本 |
| 解码器与输出锚点 | 生成点数来自长度位和 tuple 数。沿真实提示路线按去标准化累积沿程插值并叠加经纬度偏移，生成时间从 0 起每 10 秒一点 | 以供体的公开提示路线为解码锚，仍以真实接收方 GPS 评分 |
| 初始化与冻结 | 同一个已通过独立终验的成都 E3-a Joint 1:1 适配器和 BF16 骨干 | 同一冻结适配器、骨干与解码器 |
| 重建/VQ 损失 | 不适用，评估期不训练 | 不适用 |
| 附加损失及权重 | 不适用 | 不适用 |
| 训练数据与超参数 | 共用原 Joint 1:1 训练运行，评估无优化器更新。逐接收方/城市/任务绑定 seed 42 的采样，temperature 0.7、top-k 20、top-p 0.95、上限 768 token、math SDPA | 同一采样流、停止条件和预算 |
| 评估对齐与指标 | 以接收方 trip ID 配对。端点 GPS 均值按有效坐标与真实接收方计算；覆盖率按全部请求，HTP8 及物理分布按冻结协议 | 同一接收方 GPS 与分母，打乱臂同样完整解码 2,605 条 |

| 指标 | 真实路线 | 打乱路线 |
| --- | ---: | ---: |
| 起点 GPS 平均误差（m） | 96.40 | 6506.45 |
| 终点 GPS 平均误差（m） | 164.48 | 6650.48 |
| HTP8 E | 0.077675 | 0.077379 |
| PR Wasserstein（m） | 4.26050 | 4.25683 |
| 可解码覆盖 | 100.00% | 100.00% |

HTP8 聚合 E 是 T_Dist、S_Dist、Radius、PR_Dist 和 1−G_Den、1−G_Pat、1−R_Den、1−R_Pat 的算术平均。空间指标只给有效生成几何分配地理位置，覆盖率按所有冻结请求报告。

打乱路线使起点和终点平均误差增加 6,410.05 m 与 6,486.00 m，HTP8 聚合误差近似持平。该同城对照支持空间端点对给定路线敏感。结论对应冻结 VAL 的给定路线任务。成都起终点与 Porto 两项需各自完成配对。

- 3090s GPU 2 盲推 1.133830 GPU 小时，Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。预检 SHA-256 `991542d44cf4174d2d68b1821bdbb8a9accc67f8911b93880e52cadae2cb5cec`，Joint 1:1 独立终验 SHA-256 `9b4ca6cb627f1c411a0bf60419f726690173adace98a0b0927a1059d6f147c7e`。
- 输入预测与正式盲推命令 `artifacts/inference/stage4_chengdu_e3a_pilot10_joint_1_1_20261122_3090s_workflow_attempt1_condition_given_route_20261122_workflow_attempt1/run.json`，SHA-256 `d650401ce346e5e42dc5458a7c20149e2db63d9188608ea8fbd9cb3c5ef5a417`。
- 4090s CPU 评分 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`，评分 JSON `artifacts/diagnostics/stage4_chengdu_e3a_pilot10_joint_1_1_20261122_3090s_workflow_attempt1_condition_given_route_20261122_workflow_attempt1_scored/run.json`，SHA-256 `e660a6cc9fe70527424603d4b46ce61f750899535079f76b9802cdd8eaea1701`。报告包含全体请求、原始与打乱臂的独立预测、GPS 输出指纹和逐项差值。
- [Notion 成都给定路线对照](https://app.notion.com/p/429c24a261be8164acc9ea163d664660)

```sh
uv run --frozen python -m htp_reproduction.stage4_pilot10_condition_score --inference artifacts/inference/stage4_chengdu_e3a_pilot10_joint_1_1_20261122_3090s_workflow_attempt1_condition_given_route_20261122_workflow_attempt1 --inference-sha256 d650401ce346e5e42dc5458a7c20149e2db63d9188608ea8fbd9cb3c5ef5a417 --output artifacts/diagnostics/stage4_chengdu_e3a_pilot10_joint_1_1_20261122_3090s_workflow_attempt1_condition_given_route_20261122_workflow_attempt1_scored
```

## 2026-12-01｜成都 E3-a 起终点正式 VAL

起终点任务在同城同任务冻结 VAL 交换供体的两个公开端点。接收方仍用相同的完整原生 trip、trip ID 和真实参考。两臂使用同一个已独立验收的 E3-a Joint 1:1 适配器及对应冻结 RQVAE、四层残差码本和骨干。样本、输入张量对齐、逐 trip 随机流与配对预算沿用前述方法。每臂 2,605 个成都 VAL 请求，batch 16 左填充，BF16 math SDPA，temperature 0.7、top-k 20、top-p 0.95，生成上限 768 token，seed 42。评估期无优化、训练损失或新增模型参数，TEST 封存。

起终点任务沿模型输出的道路序列定位几何并解码 GPS，使用 E3-a RQ tuple、长度位和冻结解码器恢复原生点支持及时间锚点。道路匹配、合法性和覆盖率按全部 2,605 个请求与接收方原条件比较。GPS 误差按有效端点配对报告，真实臂 1,161 对，打乱臂 1,082 对。

| 指标 | 真实起终点 | 打乱起终点 |
| --- | ---: | ---: |
| 有效 GPS 覆盖 | 44.57% | 41.54% |
| 合法有向路线 | 39.77% | 36.78% |
| 同时匹配两端道路 | 43.84% | 0.00% |
| 起点 GPS 平均误差（m） | 161.38 | 6454.14 |
| 终点 GPS 平均误差（m） | 193.49 | 6488.76 |
| HTP8 E | 0.182871 | 0.194070 |
| PR Wasserstein（m） | 193.32 | 249.85 |

真实条件使生成同时符合两端道路的比例提高 43.84 个百分点，且起终点平均 GPS 误差较低。打乱使覆盖率下降 3.03 个百分点、HTP8 E 增加 6.12%。结合成都给定路线配对，两个任务的端点对输入条件都敏感。聚合生成误差对起终点置换有反应，对给定路线置换近似持平。该结论适用于固定 seed 的成都 10% VAL，Porto 两项待独立评分。

- 3090s GPU 1 推理用时 5.618103 GPU 小时，Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。计划 SHA-256 `991542d44cf4174d2d68b1821bdbb8a9accc67f8911b93880e52cadae2cb5cec`，VAL 请求包 SHA-256 `7299540a264cd2adaf19c21cdbd0f7e53321f3c5d81a9fadaa895c8d04e2ed56`，适配器终验 SHA-256 `9b4ca6cb627f1c411a0bf60419f726690173adace98a0b0927a1059d6f147c7e`。
- 推理清单 `artifacts/inference/stage4_chengdu_e3a_pilot10_joint_1_1_20261122_3090s_workflow_attempt1_condition_origin_destination_20261122_workflow_attempt1/run.json`，SHA-256 `2d6a901fdf939e97db7e897debf5e34c62d0691c53be2d6b2d8d5325cf50c7dc`。
- 4090s 独立评分 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`，评分清单 `artifacts/diagnostics/stage4_chengdu_e3a_pilot10_joint_1_1_20261122_3090s_workflow_attempt1_condition_origin_destination_20261122_workflow_attempt1_scored/run.json`，SHA-256 `6e9ae266477616d4ffd1727392a32661c2fb5f8542e95860b6f0c8c117bd799e`。复核 22 个原始预测分片和 22 个独立解码分片的 SHA-256，全部通过。
- [Notion 成都起终点对照](https://app.notion.com/p/429c24a261be817e9ca2e798853e6dc8)

```sh
bash scripts/run_stage4_pilot10_condition_4090s.sh --infer-only chengdu E3-a origin_destination joint_1_1 1 20261122_3090s_workflow_attempt1 20261122_workflow_attempt1
bash scripts/run_stage4_pilot10_condition_4090s.sh --score-only chengdu E3-a origin_destination joint_1_1 0 20261122_3090s_workflow_attempt1 20261122_workflow_attempt1
```

## 2026-12-01｜Porto E3-a 给定路线正式 VAL

沿用成都给定路线的冻结条件打乱方法。Porto TRAIN 51,377，VAL 每臂 2,422 个原生整趟。受体 trip ID、真实参考及逐请求随机流固定。真实臂输入接收方路线，打乱臂输入同城同任务无自配对供体的完整公开路线。每臂 641,838 个有效提示 token。两臂使用同一独立终验适配器和冻结 E3-a 码本、解码器。固定 batch 16 左填充、BF16 math SDPA、temperature 0.7、top-k 20、top-p 0.95、输出上限 768 token 和 seed 42。评分沿实际供给路线以长度位和输出 RQ tuple 恢复 GPS，时间从相对 0 秒起按 Porto 15 秒节奏。参考均为真实接收方。无新训练、损失或优化器更新，TEST 封存。

| 指标 | 真实路线 | 打乱路线 |
| --- | ---: | ---: |
| 起点 GPS 平均误差（m） | 33.42 | 2926.49 |
| 终点 GPS 平均误差（m） | 103.16 | 3478.87 |
| 有效 GPS 覆盖 | 100.00% | 100.00% |
| HTP8 E | 0.069127 | 0.064084 |
| PR Wasserstein（m） | 4.07167 | 4.11642 |
| 速度分布 JS | 0.05522 | 0.05466 |

两臂覆盖率和有效 GPS 端点分母均为 2,422。打乱后起点和终点平均误差分别增加 2,893.07 m 与 3,375.70 m，HTP8 E 下降 7.29%。两城给定路线对照都表现出明显的端点误差增量，覆盖率持平。聚合分布误差与逐轨迹端点误差反映不同方向。Porto 起终点对照待完成。

- 4090s GPU 6 推理 0.539463 GPU 小时，CPU 评分 GPU 工时 0，Git 均为 `85a0737c0c22d586d4474db9c61b0ed9d23996de`。
- 冻结计划 SHA-256 `aa30de0f57bcb3e1ffa7422b15c78f4ca7b93378a37d8aaac475306eb7330a94`，VAL 请求包 SHA-256 `f5ba108ded6077143c4a2c942102885bbef305c012806e712810b3b7a24445f7`，适配器终验 SHA-256 `0658893f5e36fbcdb8b1f7edebc075e9af184ca2b1ab887ea959c176f4dd8f04`。
- 推理 `artifacts/inference/stage4_porto_e3a_pilot10_joint_1_1_20261122_3090s_workflow_attempt44_condition_given_route_20261122_workflow_attempt1/run.json`，SHA-256 `cc886d6da336edd31f75247caf51e95c8b5235da96ae01b4ff62833b7d3f050e`。评分 `artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_1_1_20261122_3090s_workflow_attempt44_condition_given_route_20261122_workflow_attempt1_scored/run.json`，SHA-256 `5fa9c070953cebc11815fea592a1654b7b3bdc7c49c93cb709775a4bb6622b40`。20 个原始预测及 20 个解码分片复核通过。
- [Notion Porto 给定路线对照](https://app.notion.com/p/429c24a261be81b4971edc3383bee91b)

```sh
bash scripts/run_stage4_pilot10_condition_4090s.sh --infer-only porto E3-a given_route joint_1_1 6 20261122_3090s_workflow_attempt44 20261122_workflow_attempt1
bash scripts/run_stage4_pilot10_condition_4090s.sh --score-only porto E3-a given_route joint_1_1 0 20261122_3090s_workflow_attempt44 20261122_workflow_attempt1
```

## 2026-12-01｜Porto E3-a 起终点正式 VAL

Porto 固定原生 10% 整趟，TRAIN 51,377，VAL 两臂各 2,422。使用同一个完成独立终验的 E3-a Joint 1:1 适配器。同城同任务使用冻结 seed 42 无自配对置换，打乱臂替换为供体的两个公开端点。接收方 trip ID、参考、采样随机流和固定生成上限 768 token 保留，batch 16，BF16 math SDPA，temperature 0.7、top-k 20、top-p 0.95。两臂各 244,622 个提示 token。冻结 E3-a 按生成道路、RQ tuple 及长度位恢复几何，以 Porto 15 秒节奏重建相对时间，沿原接收方参考评分。评估期无新增训练或损失，TEST 封存。

| 指标 | 真实起终点 | 打乱起终点 |
| --- | ---: | ---: |
| 同时匹配两端道路 | 70.85% | 0.00% |
| 合法有向路线 | 68.04% | 67.67% |
| 有效 GPS 覆盖 | 71.55% | 71.64% |
| 起点 GPS 平均误差（m） | 52.13 | 2885.95 |
| 终点 GPS 平均误差（m） | 119.28 | 3466.82 |
| HTP8 E | 0.095537 | 0.094722 |
| PR Wasserstein（m） | 47.77245 | 69.61964 |

有效覆盖、路线合法性和道路端点匹配均按各臂 2,422 条计算。GPS 误差按各自的有效端点配对计算，真实臂 1,733 对，打乱臂 1,735 对。打乱后同时匹配两端道路的比例降到 0，起点和终点误差分别增加 2.83 km 和 3.35 km。有效覆盖近似持平，HTP8 E 下降 0.85%。

- 3090s GPU 2 推理 4.395213 GPU 小时，Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。原始推理 `artifacts/inference/stage4_porto_e3a_pilot10_joint_1_1_20261122_3090s_workflow_attempt44_condition_origin_destination_20261122_workflow_attempt1/run.json`，SHA-256 `85151cc576a3a5c45d353f04a4108cfcb5b10e4748f39a51847f4056e99e8332`。
- 4090s CPU 独立评分 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`，评分 `artifacts/diagnostics/stage4_porto_e3a_pilot10_joint_1_1_20261122_3090s_workflow_attempt44_condition_origin_destination_20261122_workflow_attempt1_scored/run.json`，SHA-256 `b03f0217acfb012d76b16c0ecf0a9b4faa7ff7b01e0bfda5762e92b6ab2adbf7`。20 份原始预测分片和 20 份解码分片逐件重算 SHA-256 均通过。
- [Notion Porto 起终点对照](https://app.notion.com/p/429c24a261be81b3a042ecd964108ae1)

```sh
bash scripts/run_stage4_pilot10_condition_4090s.sh --infer-only porto E3-a origin_destination joint_1_1 2 20261122_3090s_workflow_attempt44 20261122_workflow_attempt1
bash scripts/run_stage4_pilot10_condition_4090s.sh --score-only porto E3-a origin_destination joint_1_1 0 20261122_3090s_workflow_attempt44 20261122_workflow_attempt1
```

## 四项正式配对汇总

表中每格按真实条件到打乱条件列出。起终点 GPS 误差按有效配对计算，两臂都与相同的真实接收方参考对齐。

| 城市 | 任务 | 每臂请求数 | 起点平均误差（m） | 终点平均误差（m） | 有效 GPS 覆盖 | HTP8 E |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 成都 | 给定路线 | 2,605 | 96.40 → 6506.45 | 164.48 → 6650.48 | 100.00% → 100.00% | 0.077675 → 0.077379 |
| 成都 | 起终点 | 2,605 | 161.38 → 6454.14 | 193.49 → 6488.76 | 44.57% → 41.54% | 0.182871 → 0.194070 |
| Porto | 给定路线 | 2,422 | 33.42 → 2926.49 | 103.16 → 3478.87 | 100.00% → 100.00% | 0.069127 → 0.064084 |
| Porto | 起终点 | 2,422 | 52.13 → 2885.95 | 119.28 → 3466.82 | 71.55% → 71.64% | 0.095537 → 0.094722 |

四个配对的起点与终点平均误差均增加数公里。起终点任务下，同时匹配两端道路的比例在成都从 43.84% 降至 0，Porto 从 70.85% 降至 0。两城给定路线的有效覆盖均为 100%。HTP8 E 在成都起终点上增加 6.12%，其余三个配对中下降。给定路线的端点结果包含供给道路用于 GPS 解码锚点的贡献，起终点任务沿模型输出道路评分。两组指标分别量化逐轨迹条件符合程度和有效轨迹的聚合分布。

四项独立评分合计覆盖 20,108 次生成请求，推理用时 11.686609 GPU 小时。复核同城两任务的适配器、验证请求包、冻结置换及采样预算，并逐件校验 84 份原始预测分片与 84 份解码分片。权威汇总核验 `artifacts/checks/stage4_e3a_pilot10_condition_shuffle_complete_audit_seed42_20261201_attempt1.json`，SHA-256 `c7d03e407d1d3601cda51ec3a179f9240c7d2363165339c479e8e95aae510bc6`。固定 10% VAL、seed 42，TEST 封存。
