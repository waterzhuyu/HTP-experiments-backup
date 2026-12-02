# E5 固定 10% VAL 入口与道路基线

## 固定切分与方法

成都 TRAIN 51,653、VAL 2,605，Porto TRAIN 51,377、VAL 2,422，seed42。样本为完整 trip。VAL 保持同城 canonical trip 顺序，TEST 封存。16 个准备完成的城市、布局、任务组合均通过公开输入验收。布局为 road_only 和规则 gap0/15/30 s。gap60 s 有 TRAIN 成本统计，本次无该布局的 SFT 或 VAL 语料验收。

| 方法组成 | VAL 输入、训练和验证 |
| --- | --- |
| 样本单元与视图 | 给定道路使用完整 native 条件。目的地先按原索引截取前 floor(0.8N)，独立匹配和重编码。 |
| 输入与单位 | 推理只用认证公开 prefix、attention mask 和 position。GPS 原数据是 lon/lat，时间用秒，成都和 Porto 公开 cadence 为 10 s 和 15 s。 |
| 编码器与分块 | E3-c 型路段块在冻结城市投影、原始路段 occurrence、三次 stride 2 的编码器上运行。规则臂在静止/运动和速度突变条件下增加边界，按 gap 抑制相近事件。 |
| token 与量化 | 64 维四层 RQ，码本 32/64/128/256，原始道路 ID 与一个或多个 RQ+16 档秒级时长。空路段保留显式标记。 |
| 解码锚点 | 给定路线先检查实际生成的路线和语法。根据已输出时长桶代表值和公开 cadence 决定时间和点数，CPU FP32 GPS 恢复沿用冻结进度及 Cartesian dx/dy。目的地排序一个新 token 的静态道路分布，无 GPS 解码。 |
| 初始化和冻结 | Qwen3-1.7B BF16 冻结骨干，FP32 LoRA 与新增输入输出 token 行。SFT 和推理都用 math SDPA。道路基线复用逐项认证且语料等价的 E3-c 适配器。 |
| 损失与超参 | 既有配置无新增重建或量化损失。两轮微批2、累积32、有效批64、AdamW LR 0.0005、WD 0.0001、裁剪1，5% warmup 后线性下降。L 为助理样本和 EOS 的 CE 和除以该更新实际监督 token 数。 |
| 评估分母与成本 | batch16、temperature 0.7、top-k20、top-p0.95。共同生成上限取两城已验收的 E5 TRAIN 各布局最大长度，再向上取整到 256 的倍数，即 1,024。目的地推理只保留一个输出位置。 |
| 解码与评分边界 | 推理后复查全部 raw shard 的 SHA、行程顺序、道路、EOS 和 token 帐。GPS 评分保留全部失败，序列封存后才读取参考。按 HTP8、PR-W、速度和停车分布评价，目的地报 Acc@1/5 和距离。共同上限与实际输出账本分别记录。 |

## 16 组 VAL 输入验收

输入预检只构造张量，使用 CPU 1 线程，GPU 0 小时，真实模型前向 0 次。给定道路各城四臂的公开提示数完全一致，成都 527,680、Porto 641,838。目的地前缀经各布局编码，实际 token 数不同。

| 城市 | 布局 | 任务 | VAL | 输入 token | 上限 | run.json SHA256 |
| --- | --- | --- | --- | --- | --- | --- |
| chengdu | road_only | destination | 2605 | 503202 | 1 | `04e1bce9a1c49b68a7b7be7c5c093b48224d1a4582db0430b96684c2de991392` |
| chengdu | road_only | given_route | 2605 | 527680 | 1024 | `ca1d337aedbcbcb250f491e97ce888e53369e66b31d8d39d52004420d0c98a21` |
| chengdu | rule_gap0s | destination | 2605 | 567457 | 1 | `aa498862d95f89359a57824f90f4d89831f59fedf9e6a5fc70fee21c7bec7e49` |
| chengdu | rule_gap0s | given_route | 2605 | 527680 | 1024 | `c0f35b394e05ac946a7a00a5c9d1dff350e4a5531903a4ba242d73d4ce78d1e0` |
| chengdu | rule_gap15s | destination | 2605 | 567017 | 1 | `ef54113d683220e7e35e892301a1e7155079f7e3584b1bdc295741caa50a13a2` |
| chengdu | rule_gap15s | given_route | 2605 | 527680 | 1024 | `c9f9f2c41819399cbf303069685c81df85db61269e963bee9437769ca037cc9c` |
| chengdu | rule_gap30s | destination | 2605 | 540297 | 1 | `d3f39e326ebf3b7da7c9992721c4a0abadaaa5ccce20a573f4094a40e8423a50` |
| chengdu | rule_gap30s | given_route | 2605 | 527680 | 1024 | `12647dd508136fc15771b22d55eae06b2caf1bfb5398e9e559f7f7b80e5436f4` |
| porto | road_only | destination | 2422 | 595548 | 1 | `85ed0b067e413279592e35f79b38a6d58f422aa3a9331470b1b5fb28ec38a147` |
| porto | road_only | given_route | 2422 | 641838 | 1024 | `d67dc61f4f32cb7caec49e2050d4fb9b7818c0ed63951e713ed584228d6dbf15` |
| porto | rule_gap0s | destination | 2422 | 623708 | 1 | `1624f1983e9d27a1204a12e4406716c4c3dcbb595e3b8edf3067044b7c1e0f08` |
| porto | rule_gap0s | given_route | 2422 | 641838 | 1024 | `92a8dbc94016cec87bb85b54c4ca772a188d10a6e952a8acef5f9770a702a30c` |
| porto | rule_gap15s | destination | 2422 | 623708 | 1 | `c001b61cfb857951e53778b6e6e6664541f8e9450ea25ef4ece691ea20c613cd` |
| porto | rule_gap15s | given_route | 2422 | 641838 | 1024 | `d6ec59fdd334e32323043db6c7108b4f996b1f6e00a766c6e87fb07e425b42a5` |
| porto | rule_gap30s | destination | 2422 | 623708 | 1 | `8b8d390592fa5fc850e2aec34f2ee98a27212fa2756e18f45f3d16fe85c84ba1` |
| porto | rule_gap30s | given_route | 2422 | 641838 | 1024 | `2f08cbaf31b0a888778ade0646cc34323659218f8fec6b998e45badfb7f0bf68` |

可复现入口：

```bash
cd /workspace/guozuyu/HTP-full-reproduction-20261113
stem="stage3_${city}_e5_${layout}_pilot10_${task}"
pre="artifacts/checks/${stem}_sft_cpu_preflight_seed42_attempt1"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 ionice -c 3 uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_val --mode preflight --preflight "$pre" --preflight-sha256 "$(sha256sum "$pre/run.json" | cut -d' ' -f1)" --output "artifacts/checks/${stem}_val_input_preflight_seed42_20261122_attempt1"
bash scripts/run_stage3_e5_pilot10_arm_4090s.sh "$city" "$layout" "$task" "$gpu" "$attempt"
```

预检 revision 为 `669ce46e37523a9c95623c810b6c42f137b61fc2` 与 `3df33e7ebaf790beac9235a4adc44c0b27036a43`。在已占用 GPU0 上，第二个入口实测拒绝派发，工程目录未建立。相关测试 60 项通过。

## 道路基线与 E3-c 的等价性

对两城各两任务逐文件核对全 TRAIN 和 VAL 的 Arrow 表，逐行逐列比较所有值，包含 canonical ID、prompt、answer、边界、input_ids 和有效长度。四对数据与整个存储词表逐项相同，各城冻结 RQ checkpoint 的字节指纹也相同。训练复用还检查 Qwen 文件、两轮样本排列及 token 损失账本、math SDPA、实际更新数、最终 adapter 和原 CPU 验收的 SHA256。成都给定道路的旧适配器从 3090s 复制到 4090s，权重与原验收指纹逐文件一致。只迁移 413 MiB 导出目录与训练收据，源设备的历史记录保留。

| 城市 | 任务 | 比对 TRAIN/VAL | 等价收据 SHA256 |
| --- | --- | --- | --- |
| chengdu | destination | 51653 / 2605 | `cf4b35112fbad60b5b2ced9384c7aa25feb9d563fcd2fef31b621355e0ecfd8f` |
| chengdu | given_route | 51653 / 2605 | `f63958418272074ee653bdc62a15a42bffff07d868c2e1342924feb90aa3cdd4` |
| porto | destination | 51377 / 2422 | `582afc75bf133544e23da251a22093477d99c0f49a1e3e1a07e0c4a05ee0b26a` |
| porto | given_route | 51377 / 2422 | `2aea172ca38df94eeaae3d5f7bd4f18dd98cd6d3ea94de48481ebdadf789e870` |

| 已重载适配器 | 只读合成 token 测试 | 原 SFT SHA256 | 重载收据 SHA256 |
| --- | --- | --- | --- |
| chengdu destination | 7 token 有限 logits 与 KV cache | `9c4b284f3a03ea7c2de0052a509aef34aad18ec71606da002cdb0c39251bc9a2` | `c2c2ee92c90d8f04065b88edfe702482a8dfd0163c3c9c800c41283713ca79a7` |
| chengdu given_route | 7 token 有限 logits 与 KV cache | `628d1fe6a9b458c27b71d68dda2c8b29ff5fd197fe14800dcc119e7d36005078` | `e0bc31840b358b9acb460cb7085a94a3c681b4c11c52d065e83b8909cdec328c` |
| porto given_route | 7 token 有限 logits 与 KV cache | `f78955300def6a276d57f0c3c0aa3194f8cc52c1983f544505f0cca05493defd` | `69e9f8299098bac150baa54db9eca5c9f397515da9126224fcf11844cf120469` |

Porto 目的地已有等价语料，旧 E3-c SFT 仍在运行，完整终态待交接。前三组重载均未使用真实 VAL 前向。给定路线将在相同 1,024 上限下重新推理，保留此前 768 上限运行作为独立历史结果。规则细切组需要各自的真实 GPU 回放和训练。

```bash
cd /workspace/guozuyu/HTP-full-reproduction-20261113
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 ionice -c 3 uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_baseline \
  --preflight artifacts/checks/stage3_chengdu_e5_road_only_pilot10_given_route_sft_cpu_preflight_seed42_attempt1 \
  --preflight-sha256 35f26fbab09529795ef87572d2198bbfa6b4494b09743773b5dd23e60902dc4c \
  --snapshot artifacts/portable_sft/e3_all_tasks_20261121_attempt2/transfer_manifest.json \
  --snapshot-sha256 f8a94199924be097c8a3c89e3c8f9e898548b9db61ef5fb47e3a72055850dcdf \
  --output artifacts/checks/stage3_chengdu_e5_road_only_pilot10_given_route_e3c_equivalence_seed42_20261122_attempt1.json
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 ionice -c 3 uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_val \
  --mode adapter_check \
  --preflight artifacts/checks/stage3_chengdu_e5_road_only_pilot10_given_route_sft_cpu_preflight_seed42_attempt1 \
  --preflight-sha256 35f26fbab09529795ef87572d2198bbfa6b4494b09743773b5dd23e60902dc4c \
  --sft-run artifacts/portable_sft/stage3_e5_chengdu_e3c_adapter_3090s_seed42_20261122_attempt1 \
  --sft-sha256 628d1fe6a9b458c27b71d68dda2c8b29ff5fd197fe14800dcc119e7d36005078 \
  --terminal artifacts/checks/stage2_chengdu_e3c_given_route_pilot10_portable_math_3090s_seed42_sft_terminal_attempt1.json \
  --terminal-sha256 a4d1df3f63cd3be0f92319b4e9c1bdf23027402c9d9d03f3f966758c50c3240a \
  --baseline-equivalence artifacts/checks/stage3_chengdu_e5_road_only_pilot10_given_route_e3c_equivalence_seed42_20261122_attempt1.json \
  --baseline-equivalence-sha256 f63958418272074ee653bdc62a15a42bffff07d868c2e1342924feb90aa3cdd4 \
  --output artifacts/checks/stage3_chengdu_e5_road_only_pilot10_given_route_baseline_adapter_check_seed42_20261122_attempt1
bash scripts/run_stage3_e5_baseline_val_4090s.sh "$city" "$task" "$fit" "$terminal" "$gpu" "$attempt"
```

等价与重载 revision `1fe5397`，后续 GPU VAL 启动脚本 revision `21f1527`。围绕已有推理、解码与训练审计的回归测试另有 67 项通过。

## 两城 60 秒切分的独立训练与下游交接

成都和 Porto 的完整 TRAIN CPU 入场分别观察到每轮 1,102,272 和 1,331,062 个有效支持，49,179 和 46,381 条轨迹的 tuple 数相对 gap0 变化。预检覆盖固定 seed42 的 51,653 和 51,377 条整 trip，TEST 封存。预检文件 `artifacts/checks/stage3_<city>_e5_rule_gap60s_pilot10_native_preflight_seed42_20261122_attempt1.json`，成都 SHA-256 `929742296e8e89ad63660325a415c2f0c4784cfb1379693fecb57a9951df3142`，Porto SHA-256 `e7ec16847df29efd8b61ed73ed2a0dba730a263ceef2e0faff057b5634b6afe6`。预检无优化更新。

调度 Git `422c9bb016afb1d75be6296493912fb4ec0ce8be`。两条实际调度于 14:22 CST 启动，进程成都 158931、Porto 158932，日志 `artifacts/logs/launch_stage3_<city>_e5_gap60_pipeline_seed42_20261122_attempt1.log`。设置中每个数字三元组依次为 GPU、现有实验或验证的 PID、进程启动刻度。监控在已有工作结束、卡无 CUDA 进程且显存和利用率通过空闲复查后派发。

```sh
E5_ACTIVE_GPU_HOLDS=0:70448:1191194440,2:4086939:1190221050,5:4120266:1190441990 bash scripts/wait_stage3_e5_gap60_fit_4090s.sh chengdu 0,2,5
E5_ACTIVE_GPU_HOLDS=1:70453:1191194470,4:70443:1191194409,6:4120245:1190441885 bash scripts/wait_stage3_e5_gap60_fit_4090s.sh porto 1,4,6
```

权重通过独立 CPU 终验后，`prepare_stage3_e5_gap60_val_4090s.sh` 使用同一 Gap60 输出准备两条下游链。给定路线从原生整程编码，目的地用 prefix80 独立匹配及目标标签；两者都依次生成可验证的语料、SFT 账本预检和冻结 VAL 提示。原生重建使用真实道路、支持点数和时间的 oracle 条件，输出独立 VAL 率失真记录。SFT 入口复用当时冻结的共同生成上限与预算。用 `--check` 核对了两个城市的 TRAIN 入口与全部 14 个下游输出路径。真实训练、重建及两个 SFT 任务的分数在各自完成后填写。

## 2026-12-01｜已评分的 E5 下游配对

每城固定 seed 42 原生整趟 10%，成都 TRAIN 51,653／VAL 2,605，Porto TRAIN 51,377／VAL 2,422。文首记录早期输入检查，本节纳入后来完成的 60 秒给定路线配对。计划 20 个逻辑工作点包含 16 个独立评分。Porto 的 0/15/30 秒在同任务冻结语料通过逐值等价认证后共享评分。截至 2026-12-02 01:49（北京时间），已核验 11 个独立工作点，含四个道路粒度基线和七个规则工作点。TEST 封存。

| 方法组成 | 道路粒度对照 | 规则切分 |
| --- | --- | --- |
| 样本物理单元 | 完整冻结 trip 或其前缀任务 | 同一整趟 ID 和任务 |
| 视图与覆盖 | 给定路线用完整原生道路，目的地取前 floor(0.8N) 原生点并独立地图匹配 | 同一可见范围，在道路内增加因果规则边界 |
| 输入特征与单位 | MBR 归一化经纬度、秒级时间、原道路顺序 | 相同 GPS；Haversine 米／真实正秒差仅用于切分 |
| 编码与降采样 | E3-c 三次 stride 2 块内编码、块间因果注意力 | 相同结构，使用各布局独立训练权重 |
| Token 支持 | 非空道路出现形成一块，空道路保留 | 停车状态变化（速度≤0.5 m/s）或相邻速度变化≥3 m/s 提出候选。仅观察当前及此前点，闭块至少两点且满足 0/15/30/60 秒布局间隔。换路强制切，重复时间速度未知，保留短尾 |
| 量化与码本 | 每非空块一个 64 维四阶 32/64/128/256 RQ tuple 和 16 档时长 | 相同容量与文法，独立训练权重及实际块数随布局变化 |
| 解码与锚点 | 输出时长桶、公开路线与 cadence 确定点数和时间。冻结解码器还原路径沿程与经纬度偏移 | 同一生成规则，用各布局认证权重。目的地道路排序使用预测道路半弧长点与真实终点的距离 |
| 初始化与冻结 | 认证 E3-c tokenizer 和等价语料 SFT，Qwen3-1.7B 冻结 BF16，FP32 LoRA 和新增词行 | 各布局 tokenizer 独立 seed 42 初始化与训练，SFT 使用同一基座和适配策略 |
| 重建与量化损失 | 原训练按有效点均值计算重建、有效块均值计算量化。下游冻结 tokenizer | 相同公式，实际块数分母随布局变化 |
| 下游损失与权重 | 答案和 EOS 的 CE 之和除以该步监督 token | 相同 CE，无其他损失 |
| 数据与超参 | 两轮、微批 2、累积 32、有效批 64，AdamW 5e−4、权重衰减 1e−4、裁剪 1、5% warmup 后线性衰减、math SDPA | 相同步数与优化合同，实际 SFT 与生成 token 随布局变化 |
| 评估对齐与指标 | 同一 trip ID。给定路线 batch 16 和 1,024 新 token，统计可解码覆盖、HTP8、PR-W 和物理分布。目的地以 1 个位置对全部请求报 Acc@1/5 和距离 | 同一分母和输出预留。给定路线空间指标使用可用几何，单独报告全请求覆盖 |

### 成都给定路线

| 布局 | 可解码 / 2,605 | 实际平均输出 token | PR-W（m） | 速度 JSD | 最长停留 JSD |
| --- | ---: | ---: | ---: | ---: | ---: |
| 道路粒度 | 2,505 | 162.8864 | 4.515716 | 0.043719 | 0.207147 |
| 0 秒 | 2,503 | 199.1063 | 4.565462 | 0.056653 | 0.239650 |
| 15 秒 | 2,500 | 202.0741 | 4.538733 | 0.056891 | 0.238642 |
| 30 秒 | 2,503 | 182.9282 | 4.529957 | 0.055134 | 0.265086 |
| 60 秒 | 2,504 | 165.3397 | 4.496126 | 0.039036 | 0.226855 |

60 秒规则相对道路粒度平均输出增加 2.4534 token，PR-W 降低 0.019589 m，可解码少一趟，最长停留 JSD 增加。0 秒与 15 秒实际输出分别增加 36.2200 和 39.1877 token。30 秒规则实际输出增加 20.0418 token，PR-W 增加 0.014241 m，可解码少两趟，速度 JSD 增加 0.011415，最长停留 JSD 增加 0.057940。

### Porto 目的地

| 布局 | Acc@1 | Acc@5 | 平均距离误差（m） |
| --- | ---: | ---: | ---: |
| 道路粒度 | 23.86% | 50.91% | 420.176 |
| 0/15/30 秒等价工作点 | 25.60% | 51.53% | 418.830 |

0/15/30 秒共享结果相对道路粒度，Acc@1 增加 1.7341 个百分点，Acc@5 增加 0.6193 个百分点，平均距离误差降低 1.346 m。Porto 60 秒目的地仍待评分。

### Porto 给定路线

| 布局 | 可解码 / 2,422 | 实际平均输出 token | PR-W（m） | 速度 JSD | 最长停留 JSD |
| --- | ---: | ---: | ---: | ---: | ---: |
| 道路粒度 | 2,389 | 228.6164 | 4.067591 | 0.037650 | 0.160137 |
| 0/15/30 秒等价工作点 | 2,378 | 243.1210 | 4.254471 | 0.052848 | 0.305299 |

在相同 2,422 个 trip 上，共享规则的可解码轨迹少 11 条（−0.4542 个百分点），平均输出增加 14.5045 token，PR-W 增加 0.186880 m，速度与最长停留 JSD 均上升。JSD 使用 HTP 实现的底数 2 Jensen-Shannon 散度。

### 成都 15 秒目的地

| 布局 | Acc@1 | Acc@5 | 平均距离误差（m） |
| --- | ---: | ---: | ---: |
| 道路粒度 | 10.79% | 23.19% | 3020.339 |
| 15 秒规则 | 2.84% | 6.56% | 6002.036 |

2,605 条冻结 VAL 全部推理并独立评分。输入为同一个 trip 的前 floor(4N/5) 原生点，先独立地图匹配再按道路内规则切分和重编码。模型生成 1 个道路位置的 logits，Acc@1/5 使用道路排行；距离用 Top1 道路半弧长点与该旅程最后一个原生 GPS 的 Haversine 米数。此任务未执行轨迹解码。相对道路粒度，Acc@1 下降 7.95 个百分点、Acc@5 下降 16.62 个百分点，平均距离误差增加 2,981.697 m。两臂用同一冻结 10% 与 seed 42，TEST 封存。

### 剩余独立测点

成都目的地的道路基线已核验，2,605 条 VAL 的 Acc@1 为 10.7869%，Acc@5 为 23.1862%，平均距离误差为 3,020.339 m。剩余成都 0、30、60 秒目的地，以及 Porto 60 秒给定路线和目的地。当前 11 个独立评分可覆盖 15 个逻辑工作点。Porto 0/15/30 秒的共享结果按任务各计一次独立评分。完整矩阵结论在 16 个独立评分齐备后形成。

### 复现与证据

均重新核对原始分母、评分与度量文件 SHA-256、与道路基线的原单位差值。以下确切命令来自权威配对收据。Porto 目的地等价发布 `artifacts/diagnostics/stage3_e5_pilot10_downstream_full_comparison_inputs_seed42_20261201_attempt1/porto_rule_gap0s_destination/equivalence.json`，SHA-256 `b0d0562d4d315b8a4c46684f10058a20553859a8d67381d599b5d10e376d0dc9`。

- chengdu given_route rule_gap0s 正式配对 `artifacts/diagnostics/stage3_e5_chengdu_rule_gap0s_given_route_paired_comparison_seed42_20261201_attempt1.json`，SHA-256 `046f3cccadbb124e723ed383b60bed152182fbbbb92d19c2a444b64d6aca2551`。

```sh
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_downstream_compare --paired-workpoint chengdu rule_gap0s given_route --score chengdu road_only given_route artifacts/diagnostics/stage3_chengdu_e5_road_only_pilot10_given_route_reuse_e3c_math_3090s_seed42_20261122_workflow_attempt1_score 2883e9d15f3ef53e719c9c24a39fa47a80e57f74344b8ef74308455877af9f3b --score chengdu rule_gap0s given_route artifacts/diagnostics/stage3_chengdu_e5_rule_gap0s_pilot10_given_route_math_3090s_seed42_20261122_workflow_attempt1_val_score e0bc4d04b39c36094df3060fda89830550231f65909e45ffe53548bab99ae8a2 --output artifacts/diagnostics/stage3_e5_chengdu_rule_gap0s_given_route_paired_comparison_seed42_20261201_attempt1.json
```

- chengdu given_route rule_gap15s 正式配对 `artifacts/diagnostics/stage3_e5_chengdu_rule_gap15s_given_route_paired_comparison_seed42_20261201_attempt1.json`，SHA-256 `756e02a80437da85b5d33829e53e12d9820b86121ed78694cab5d2ef13496f89`。

```sh
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_downstream_compare --paired-workpoint chengdu rule_gap15s given_route --score chengdu road_only given_route artifacts/diagnostics/stage3_chengdu_e5_road_only_pilot10_given_route_reuse_e3c_math_3090s_seed42_20261122_workflow_attempt1_score 2883e9d15f3ef53e719c9c24a39fa47a80e57f74344b8ef74308455877af9f3b --score chengdu rule_gap15s given_route artifacts/diagnostics/stage3_chengdu_e5_rule_gap15s_pilot10_given_route_math_3090s_seed42_20261122_workflow_attempt1_val_score f6ade07ba21a7e528869677feb330a6a01271de397c8391fe3f88c1c3ab7fd89 --output artifacts/diagnostics/stage3_e5_chengdu_rule_gap15s_given_route_paired_comparison_seed42_20261201_attempt1.json
```

- chengdu given_route rule_gap60s 正式配对 `artifacts/diagnostics/stage3_chengdu_e5_rule_gap60s_given_route_vs_road_only_pilot10_seed42_20261201_attempt1.json`，SHA-256 `a44f04f08164895481e4f5c32b7313c545450b3c3dc61c9d93e0194634a9592d`。

```sh
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_downstream_compare --paired-workpoint chengdu rule_gap60s given_route --score chengdu road_only given_route artifacts/diagnostics/stage3_chengdu_e5_road_only_pilot10_given_route_reuse_e3c_math_3090s_seed42_20261122_workflow_attempt1_score 2883e9d15f3ef53e719c9c24a39fa47a80e57f74344b8ef74308455877af9f3b --score chengdu rule_gap60s given_route artifacts/diagnostics/stage3_chengdu_e5_rule_gap60s_3090s_score_pair_inputs_seed42_20261201_attempt1 3751807c426d87de32008feca7dc6dacdb318877875f4e9854d623c9083a20a7 --output artifacts/diagnostics/stage3_chengdu_e5_rule_gap60s_given_route_vs_road_only_pilot10_seed42_20261201_attempt1.json
```

- porto destination rule_gap0s 正式配对 `artifacts/diagnostics/stage3_e5_porto_rule_gap0s_destination_paired_comparison_seed42_20261201_attempt1.json`，SHA-256 `0108ce0bcdb898b53f2a4a0f6878118989bc36f03d83ac30e64d5496895017aa`。

```sh
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_downstream_compare --paired-workpoint porto rule_gap0s destination --score porto road_only destination artifacts/diagnostics/stage3_porto_e5_road_only_pilot10_destination_reused_e3c_predictions_seed42_20261122_attempt1 5c6bd6088157c78762fcfbcf0f722bc23e2c9dea6924b236e4a9f83fdccc025e --score porto rule_gap0s destination artifacts/diagnostics/stage3_e5_pilot10_downstream_full_comparison_inputs_seed42_20261201_attempt1/porto_rule_gap0s_destination fe99ef16c8c1fbcf412329d001ddc27f71daa5216520e493b243dc683c885f7e --output artifacts/diagnostics/stage3_e5_porto_rule_gap0s_destination_paired_comparison_seed42_20261201_attempt1.json
```

- 成都 30 秒给定路线正式配对 `artifacts/diagnostics/stage3_chengdu_e5_rule_gap30s_given_route_vs_road_only_pilot10_seed42_20261201_attempt1.json`，SHA-256 `ae1715365d38496dc7ddaa681a6e66981283308d55542ad5ab7054919ce08deb`，Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`。

```sh
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_downstream_compare --paired-workpoint chengdu rule_gap30s given_route --score chengdu road_only given_route artifacts/diagnostics/stage3_chengdu_e5_road_only_pilot10_given_route_reuse_e3c_math_3090s_seed42_20261122_workflow_attempt1_score 2883e9d15f3ef53e719c9c24a39fa47a80e57f74344b8ef74308455877af9f3b --score chengdu rule_gap30s given_route artifacts/diagnostics/stage3_e5_pilot10_downstream_full_comparison_inputs_seed42_20261201_attempt1/chengdu_rule_gap30s_given_route 9a71826a978d7210b36f62068195823acf0fccf722b6d67b59db301dfd224547 --output artifacts/diagnostics/stage3_chengdu_e5_rule_gap30s_given_route_vs_road_only_pilot10_seed42_20261201_attempt1.json
```

- Porto 0/15/30 秒给定路线（0 秒作等价代表）正式配对 `artifacts/diagnostics/stage3_porto_e5_rule_gap0s_given_route_vs_road_only_pilot10_seed42_20261201_attempt1.json`，SHA-256 `d1033dee5089f340e01e4962a666fb05c76da7f1874418f8d33579a023fb2c3f`，Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`。

```sh
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_downstream_compare --paired-workpoint porto rule_gap0s given_route --score porto road_only given_route artifacts/diagnostics/stage3_porto_e5_road_only_pilot10_given_route_reuse_e3c_math_3090s_seed42_20261122_workflow_attempt2_score a6fbd01cb74f16629b7edf8e37c0905bf41e3ecf24db836079caabe78067b875 --score porto rule_gap0s given_route artifacts/diagnostics/stage3_e5_pilot10_downstream_full_comparison_inputs_seed42_20261201_attempt1/porto_rule_gap0s_given_route f214553b96d1f3dccf4bc4c18ae9ad4d3e086db591075cd3556fb70d7a7b7dd5 --output artifacts/diagnostics/stage3_porto_e5_rule_gap0s_given_route_vs_road_only_pilot10_seed42_20261201_attempt1.json
```

- Porto 给定路线等价发布 `artifacts/diagnostics/stage3_e5_pilot10_downstream_full_comparison_inputs_seed42_20261201_attempt1/porto_rule_gap0s_given_route/equivalence.json`，SHA-256 `45ec1278c932e3d913f955dcd58d9cdbdfd8bed37362261ce8a0f6cdffb9e087`。

- 成都 15 秒目的地配对 `artifacts/diagnostics/stage3_chengdu_e5_rule_gap15s_destination_vs_road_only_pilot10_seed42_20261202_attempt1.json`，SHA-256 `8a1b3419ab14469dcc0e57291aefb312172a40ba0e478d7c63e0c97575ae1bbc`，Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`。

```sh
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_downstream_compare --paired-workpoint chengdu rule_gap15s destination --score chengdu road_only destination artifacts/diagnostics/stage3_chengdu_e5_road_only_pilot10_destination_reused_e3c_predictions_seed42_20261122_attempt1 6990695dbcd1838eddaa25c35a17c45301f4b834e305351f9c7bebcda20654bb --score chengdu rule_gap15s destination artifacts/diagnostics/stage3_e5_pilot10_downstream_full_comparison_inputs_seed42_20261201_attempt1/chengdu_rule_gap15s_destination 4a0ff83731cb4172864eaab05d8707fadb91a7468ced0b1b3e96bb82564d14c0 --output artifacts/diagnostics/stage3_chengdu_e5_rule_gap15s_destination_vs_road_only_pilot10_seed42_20261202_attempt1.json
```

[Notion E5 切分进度](https://app.notion.com/p/417c24a261be81e9b1caf54481cf0df4)
## 2026-12-02｜Porto 60 秒给定路线第一轮训练核验

4090s GPU 1，正式训练 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`，seed 42。原生固定 10% TRAIN 的 51,377 条不同 trip 全部完成一次曝光。803 步，含 49 条尾批，共 12,319,002 个监督 token，目标 token 加权平均损失 1.387263，历时约 3.1213 GPU 小时。实现沿用本报告的 E5 训练合同。核验逐步日志、冻结的第一轮采样表和检查点元数据一致，索引序 SHA-256 `bf5561cd14c25796577fbe5763d9f9f3c2b528a0ce255a25178297bf97b144bb`，trip ID 序 SHA-256 `83f42cdaf205d51899ef3330290b0bc12dff5f7d1d300f2ce775393f2c3177f5`。

- 文件 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage3_porto_e5_rule_gap60s_pilot10_given_route_math_4090s_seed42_20261122_workflow_attempt6_sft/checkpoints/epoch_001/state.pt`，481,434,205 字节，SHA-256 `ba96867d05376d4caddfbe7cca945798f511dcfd1607338e63421ec892f2edcc`。第二轮训练中，计划 1,606 步。正式 VAL 和评分待终验，TEST 封存。
- [Notion 运行记录](https://app.notion.com/p/429c24a261be812f9bb7f6251917af80)

## 2026-12-02｜3090s 待跑目的地任务的存储路径

3090s 共享训练盘可用约 4.59 GB，当前还有训练检查点写入。独立 NVMe 可用约 119.43 GB。成都 0 秒、成都 30 秒和 Porto 60 秒目的地的 TRAIN 与 VAL 预检在各自隔离目录内通过，冻结源文件 SHA-256 与原作业一致，VAL 预检执行了零次模型调用。挂载只在各自进程内可见，外部共享路径保持原值。

成都 0 秒已接管原排队任务，空卡仍优先选 4090s。若由 3090s 接单，用该机 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2` 的官方脚本和 `uv run --frozen`，保留工程回放、正式训练、独立终验、VAL 推理及 CPU 评分步骤。待启动目录 `/home/guozuyu/htp-private-e5-20261202.UnkGrQxS`，初始候选 attempt201。队列 Git `a9f75b08b97608684dc16b1dae407391841f2095`，运行脚本 SHA-256 `06eca195d283b2e85a707f905af6dcd7d552856c6915abf82e1f17b31fb283d8`。共享目录只发布逐项校验过的适配器和推理评分文件，完整检查点保留在 NVMe。两个其余目的地任务的 NVMe 路径已预检。02:18 CST 两台机器均无空卡，三项均等待 GPU。TEST 封存。

| 待运行目的地配置 | 3090s TRAIN 预检 SHA-256 | 3090s VAL 预检 SHA-256 |
| --- | --- | --- |
| 成都 0 秒 | `5cd05a33f8bcae9feaf1db1e8a8be3759f00c21200b6cc6c47fe9f294c0abe41` | `aa498862d95f89359a57824f90f4d89831f59fedf9e6a5fc70fee21c7bec7e49` |
| 成都 30 秒 | `f25131501874b47fa7ab69b29c97d31fd3f1dbb97441a4ba380db3ecbb0a7f84` | `d3f39e326ebf3b7da7c9992721c4a0abadaaa5ccce20a573f4094a40e8423a50` |
| Porto 60 秒 | `81f16f0d30619ec2744de9da2e40939aee840e2967b823d0be3921c14317e5ec` | `de283ee3540df081f7dfa6f0c132df3b2bed730e7e0bbd1968ae25cec83647a4` |

成都 0 秒的预检命令如下。成都 30 秒与 Porto 60 秒使用各自的隔离路径，分别为 `/home/guozuyu/htp-private-e5-20261202.94CwAZoG` 和 `/home/guozuyu/htp-private-e5-20261202.6PTnLvWO`。预检中的 GPU 号只作参数验证。

```sh
scratch=/home/guozuyu/htp-private-e5-20261202.UnkGrQxS
bash "$scratch/run_e5_private_storage.sh" check "$scratch" chengdu rule_gap0s 0 20261122_workflow_attempt201
```

## 2026-12-02｜第 1,500 步检查点验收

3090s GPU 0。正式训练第二轮已完成 692 次优化器更新，覆盖 44,288 条不同 TRAIN trip 和 88,576 个监督 token。两轮累计 95,941 次样本曝光。用冻结的 51,653 条 TRAIN ID 和 seed 42 加轮次的采样规则重建第二轮的 692 个更新批次，逐批核对索引、trip ID、样本数和训练游标。索引序 SHA-256 `4cdc31f882a997780a3ab96b0a91db641654ff45caaf7a5ff260352200e72ae1`，trip ID 序 SHA-256 `ff84dc8b034a4baff7acc38c98112e0211002e785434403b14800afb975129c3`。

状态文件 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage3_chengdu_e5_rule_gap60s_pilot10_destination_math_3090s_seed42_20261122_workflow_attempt3_sft/checkpoints/update_001500/state.pt`，1,193,302,621 字节，SHA-256 `ac8f3107b8952c64015e0171db7cd64c2417c8a330d0a6344c302dd02eae126e`，Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。完整预算 1,616 步，独立终验后用本机原预检对 2,605 条冻结 VAL 推理及评分。TEST 封存。

- [成都 60 秒目的地 Notion 运行记录](https://app.notion.com/p/429c24a261be8199bc43c165c584eda4)

## 2026-12-02｜三项待跑目的地正式进入双机队列

成都 0 秒、成都 30 秒、Porto 60 秒的目的地训练均已获准从空闲的 4090s 或 3090s 启动。3090s 使用各自已预检的独立 NVMe，训练、独立终验、VAL 推理和 CPU 评分使用同一宿主机已认证的输入。02:39 CST 两台均无空卡，三项等候中。

成都 30 秒和 Porto 60 秒候选 attempt202 / attempt203。调度 Git `c9d72a20f13af9c1928d5b72106f9b6541462215`。交接时核对 Porto 60 秒给定路线已有的 4090s GPU 1 启动凭据，继续由原运行 PID 2793685 / 1272424864 训练，沿用 attempt6。终验后，同一队列会接该给定路线的 VAL。TEST 封存。

## 2026-12-02｜第 1,000 步检查点验收

4090s GPU 1。第二轮前 197 次更新覆盖 12,608 条不同 TRAIN trip 和 3,021,471 个监督 token，两轮累计 63,985 次样本曝光。按冻结 TRAIN ID 和 seed 42 重建第二轮每一步，核对日志索引、trip ID、样本数与保存位置。索引序 SHA-256 `d5dc101d07fab47c934ab1542db6c02b176ce33840baccda257e7aaf74d0c8ba`，trip ID 序 SHA-256 `3e8be7b9c48beffc22c7e13885a40b7a772a333d839daeeb575accb3e99a03c6`。

状态文件 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage3_porto_e5_rule_gap60s_pilot10_given_route_math_4090s_seed42_20261122_workflow_attempt6_sft/checkpoints/update_001000/state.pt`，481,434,205 字节，SHA-256 `ad38711907bf8cb5e251a8a5ec04928f272be518c3ab9a4f6b4dd4dafedb87a9`，Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`。正式训练仍在运行，计划 1,606 步。固定 2,422 条 VAL 待训练终验。TEST 封存。

## 2026-12-02｜正式训练写入完成

02:49:52 CST，3090s GPU 0 完成本次正式 SFT 两轮共 1,616 次更新，103,306 次样本曝光，累计 6.08713 GPU 小时。训练清单 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage3_chengdu_e5_rule_gap60s_pilot10_destination_math_3090s_seed42_20261122_workflow_attempt3_sft/run.json`，SHA-256 `66a76ee66f8e847ac23c38eee9702fde8305a9e277e604bb0c399d9a1bae274f`，Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。02:50:01 启动的独立 CPU 终验已锁定该 SHA，正在核对保存状态和最终适配器。随后在 3090s 执行成都 2,605 条冻结 VAL。TEST 封存。

## 2026-12-02｜独立 SFT 终验通过

03:02:56 CST，3090s 完成独立终验，核对两轮 1,616 步全部采样顺序、五个检查点、393 个适配器张量及优化器布局。最终适配器与第二轮保存一致，CPU 合成前向 logits 有限。TRAIN 每轮 51,653 条不同 trip、103,306 个监督 token；按 token 加权的损失为 5.524003 和 3.375944。正式 GPU 用时 6.08713 小时。

训练清单 SHA-256 `66a76ee66f8e847ac23c38eee9702fde8305a9e277e604bb0c399d9a1bae274f`，终验 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_rule_gap60s_pilot10_destination_math_3090s_seed42_20261122_workflow_attempt3_sft_terminal.json` 的 SHA-256 `622bba6d4f1d28ad79d12a1488802f88f4378f4bb3793e058472758f44048b2f`，epoch 2 状态 SHA-256 `35d64acfb5e1ddb2a24fa1a839b74c45806dc709104aa554ffa6c7932d7334df`，Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。固定成都 2,605 条 VAL 已具备同机执行所需训练输入，等待 GPU。TEST 封存。

## 2026-12-02｜成都 60 秒目的地 VAL 双机就绪

3090s 的已终验适配器和 20 份必要来源文件由 4090s 独立挂载验证。CPU 探针核对 153 份来源文件、冻结 2,605 条 VAL 输入及 7 个合成 token 的 cache 恢复，真实 VAL 模型调用为零。回读的 SFT、终验和 preflight 指纹与 3090s 证据相同。两机目的地规则臂的输入、模型加载、推理和评分路径一致。4090s 额外支持复用道路基线预测的分支，该规则臂不会进入此分支。

4090s 科研 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`，调度 Git `a68044a09c5608e220172d602aded3d595248012`，输入清单 SHA-256 `00f16ea7255f675ac895fecd996bba97f6d7941e37b1a1328280002abaaf5087`，存储脚本 SHA-256 `786a0ce82926febd44be3ce08a55916261f8b3fa97165c12afa0d0cbb50c8304`。CPU 适配器核验 `/home/guozuyu/htp-private-e5-val-20261202.1GBf1Hgv/package/artifacts/checks/stage3_chengdu_e5_rule_gap60s_pilot10_destination_4090s_portable_adapter_check_seed42_20261202_attempt1/run.json`，SHA-256 `802ee6db400aa6b689be14958c953a0a58fd34cff246468f6626b0a9a7b4ef38`。

同一正式验证仅由一个队列接续，空卡优先使用 4090s。后续做独立 CPU 评分并与同城 road-only 配对。03:14 CST 两机均无可用空卡，等待 GPU。TEST 封存。

4090s CPU 核验的执行命令如下。

```sh
scratch=/home/guozuyu/htp-private-e5-val-20261202.1GBf1Hgv
bash "$scratch/run_chengdu_gap60_portable_val.sh" check "$scratch" 0
```

## 2026-12-02｜成都 30 秒目的地工程回放通过

3090s GPU 0，`20261122_workflow_attempt203`。两步工程回放已通过，393 个适配器张量逐值一致，最大绝对差 0。连续与恢复更新的损失均为 22.3903657794。科研 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。工程清单 SHA-256 `90ed5773189db70e2fd4d7e05c71f482ea86747af8f8b1ac5e558ab8930f02b9`，位于 `/home/guozuyu/htp-private-e5-20261202.94CwAZoG/checks-upper/stage3_chengdu_e5_rule_gap30s_pilot10_destination_math_3090s_seed42_20261122_workflow_attempt203_engineering/run.json`。正式进程已开始输入验证，首个正式更新待核验。随后按计划跑 1,616 步及独立终验，VAL 固定 2,605 条。TEST 封存。

```sh
scratch=/home/guozuyu/htp-private-e5-20261202.94CwAZoG
bash "$scratch/run_e5_private_storage.sh" sft-only "$scratch" chengdu rule_gap30s 0 20261122_workflow_attempt203
```

## 2026-12-02｜成都 30 秒目的地正式训练 attempt203

## 固定协议与目标

成都 seed 42 固定 10% 原生整趟，TRAIN 51,653、VAL 2,605。先按原车辆隔离的 TRAIN/VAL 各抽整趟，再构造同一 trip 的目的地视图。冻结 split 与 ID 保持队列全程一致。对比同城道路基线，考察路内分段对道路排序和定位的影响，同时报告两布局不同的原生量化支持数。TEST 封存。

| 方法组成 | 道路基线 | 本次成都 30 秒 | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | 成都固定原生整趟，从同一趟派生观察前缀和独立目的地标签 | 同一冻结 trip 集及任务 | 否 |
| 视图构造与覆盖范围 | 前 floor(0.8N) 个原生点独立匹配，按道路出现分块，无插值、重采样或后续原点输入 | 使用相同 prefix80 及独立匹配。路变必切；路内符合因果事件与最短块规则时再切 | 路内切分 |
| 输入特征与单位 | 冻结成都 MBR 归一化经纬度、有效长度与路内点索引；LoRA 输入为分段道路、RQ 和时长词符 | 同一 GPS 输入与任务词符，路内切分还读取相邻 haversine 米与正时间差秒，得到后向速度 m/s | 分段统计 |
| encoder/downsampling | E3-c 因果三次 stride 2，64 维，每布局独立训练的冻结编码器 | 同一架构，加载该布局自身 100 epoch、2,600 步的最终 Tokenizer 权重 `ceaf62a1d83ac944e5e3e8912e07b4e4a1143bef0b31a9063c9b1f574dc9fe47` | 拟合权重不同 |
| token 时间/空间支持 | 每个非空道路出现一个运动 RQ tuple 并带时长桶，空道路有显式空标记 | 每个非空得到的路内块一个 tuple，仍按原道路出现顺序组织。相邻两段速度必须同一路且有效；其一跨过 0.5 m/s 或差值至少 3 m/s 才提议在当前点前切。前块至少两点且当前点到块起点 ≥30 秒；保留空出现及短末块。时长为 t[stop−1]−t[max(0,start−1)] | 支持范围与数量 |
| quantizer/codebook | 四级平方欧氏距离残差量化，64 维，码本 32/64/128/256；每个支持输出完整四元组 | 相同结构与距离函数。同一布局内特定的码本与编码器已冻结，原生 TRAIN 每轮 1,247,776 个非空支持，对照 1,030,270 | 码本参数与支持数 |
| decoder 与输出时间锚点 | 目的地输出道路 ID；无坐标轨迹解码或生成锚点 | 同为道路排序，未执行 GPS 解码。距离指标采用预测道路静态中点和冻结真实末点坐标，单位 m | 否 |
| 初始化与冻结模块 | 使用已认证并与 road-only 等价的 E3-c 目的地 SFT 适配器，源 SFT SHA-256 `9c4b284f3a03ea7c2de0052a509aef34aad18ec71606da002cdb0c39251bc9a2` | 该规则臂自己的 math SDPA SFT，冻结 Qwen3-1.7B BF16，训练 LoRA 与新增词行 FP32。词表扩展 mean resize，seed 42 | 适配器独立拟合 |
| reconstruction/VQ loss | 目的地 SFT 不适用，Tokenizer 冻结 | 不适用 | 否 |
| 新增 loss 与权重 | 监督目的地道路和 EOS 的交叉熵 | 两个目标词的 CE 之和除以该更新的实际监督 token 数，权重 1。prompt 和 padding 屏蔽，无额外损失或多视图目标 | 无新增目标 |
| 训练数据与超参数 | 使用认证的道路对照，按来源保留已实际执行预算。实际量化次数及计算量未配平 | seed 42 加零基轮次打乱 canonical ID，microbatch 2、累积 32、有效 64，每轮 808 步、尾批 5，2 轮总 1,616 步。AdamW 5e-4、weight decay 1e-4、β .9/.999、ε 1e-8、裁剪 1、5% warmup 后线性衰减。LoRA r16/α32/dropout .05，q/k/v/o/gate/up/down，非重入梯度检查点 | 保留各源实际预算 |
| 评估对齐与指标 | 冻结成都 2,605 VAL 按 trip ID 成对，单位置道路排序，报告 Acc@1/5 与平均末点误差 | 最大输出预留 1，按最后有效 prompt 位置的道路 logits 排全体静态道路，同分用较小 ID。按全部请求和冻结真实标签计分，原单位报告配对差 | 否 |

## 执行、证据与状态

3090s GPU 0，SFT Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`，调度 Git `c9d72a20f13af9c1928d5b72106f9b6541462215`。训练输入预检 SHA-256 `f25131501874b47fa7ab69b29c97d31fd3f1dbb97441a4ba380db3ecbb0a7f84`，验证输入预检 SHA-256 `d3f39e326ebf3b7da7c9992721c4a0abadaaa5ccce20a573f4094a40e8423a50`，前缀预检总计 540,297 token。

```sh
bash /home/guozuyu/htp-private-e5-20261202.94CwAZoG/run_e5_private_storage.sh sft-only /home/guozuyu/htp-private-e5-20261202.94CwAZoG chengdu rule_gap30s 0 20261122_workflow_attempt203
```

工程 `/home/guozuyu/htp-private-e5-20261202.94CwAZoG/checks-upper/stage3_chengdu_e5_rule_gap30s_pilot10_destination_math_3090s_seed42_20261122_workflow_attempt203_engineering/run.json`，SHA-256 `90ed5773189db70e2fd4d7e05c71f482ea86747af8f8b1ac5e558ab8930f02b9`。两步回放的 393 个张量逐值一致，最大差值 0，恢复与连续更新 loss 均为 22.3903657794。正式显卡启动 03:22:47 CST。首步 64 条不同 TRAIN trip、128 个监督 token、loss 22.6213591695，索引与 trip ID 哈希分别为 `e332f53a2c61acc36db3127632169c1ee7c5fe840d0b4720de9f20f9fe3131f0`、`cae37ab0e21231680ec9117d65c1d40872d85659383cfe3b9742acc42f46eb81`。先前的 GPU 占用拒绝未开训，保留原失败日志。

正式输出 `/home/guozuyu/htp-private-e5-20261202.94CwAZoG/chengdu-upper/stage3_chengdu_e5_rule_gap30s_pilot10_destination_math_3090s_seed42_20261122_workflow_attempt203_sft/run.json`，逐步写入同目录 `steps.jsonl`。正式训练、CPU 终验、固定 VAL 和独立评分继续进行。最终比较给出实际值及与道路基线的差值，保留负结果。

[Notion 正式训练记录](https://app.notion.com/p/429c24a261be816c8e0fe6fb6c97d370)

成都 60 秒 VAL 选卡同时核对 GPU 占用和工作区预约锁。03:20 CST，3090s GPU 0 仍持有 30 秒训练预约。独立内存与预约探针分别测试已持锁、未持锁、无文件三种状态，并应用到双机队列。调度 Git `a4c7f38d5c5e1d55a17059dc40b488b70f06a548`。

## 2026-12-02｜成都 30 秒目的地前 100 步核验

3090s GPU 0 的正式训练前 100 / 1,616 步通过独立核验。按 seed 42 重建每步 64 条的冻结 TRAIN 调度，逐批比对样本索引和 trip ID 哈希，覆盖 6,400 条不同的原生轨迹。每步监督 128 个 token，对应每条的目的地道路与 EOS，累计 12,800。训练损失均值 7.829386，第 100 步 6.111763，所有步的损失和梯度范数均有限。

- 科学工作区 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`，CPU 预检 SHA-256 `f25131501874b47fa7ab69b29c97d31fd3f1dbb97441a4ba380db3ecbb0a7f84`。采样顺序 SHA-256 `d4ede7d5ddb46e1553548bc31ec2b4df28abb1201ebac910af48a4fba50bb87d`，trip ID 顺序 SHA-256 `67daa01bb9023372950ac03fd65c1e6d31dfbfa86259bb930f85cb8e49310b0b`。
- 原步日志 `/home/guozuyu/htp-private-e5-20261202.94CwAZoG/chengdu-upper/stage3_chengdu_e5_rule_gap30s_pilot10_destination_math_3090s_seed42_20261122_workflow_attempt203_sft/steps.jsonl`，前 100 行 SHA-256 `c89ba74378334de330f4dd138f5381f93c3d4a4bbec01a6ce4a2df574401689c`。核验脚本 `scripts/audit_chengdu_e5_gap30_destination_first100.py`，在科学工作区以 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "<fit>" < <script>` 执行，`<fit>` 为步日志父目录。
- 核验收据 `artifacts/checks/stage3_e5_chengdu_gap30_destination_first100_seed42_20261202_attempt1.json`。冻结 VAL 2,605 条待正式终验后盲推，TEST 封存。

## 2026-12-02｜Porto 60 秒给定路线第 1,500 步核验

4090s GPU 1 已写入第 1,500 / 1,606 步检查点。逐一校验 51 份 TRAIN 分片和全部原始样本的目标长度，按 seed 42 重建两个 epoch 的实际索引，逐批比对行数、trip ID 和监督 token。首轮 51,377 条，第二轮观察到前 44,608 条，共 95,985 次样本曝光、23,007,806 个监督 token，按 token 加权的训练损失 0.940479。状态文件 481,434,205 字节，SHA-256 与检查点、训练清单一致。

- 状态文件 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage3_porto_e5_rule_gap60s_pilot10_given_route_math_4090s_seed42_20261122_workflow_attempt6_sft/checkpoints/update_001500/state.pt`，SHA-256 `50ba34bfa28ebb3118823580a6439fad125032a59db952fd64b8516de40f6c51`，科学 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`。
- 训练步日志前 1,500 行 SHA-256 `e45fc19c161118adab3aa86fe4a42cb0b8ca1e7af92c0af870f6184237529070`。复现脚本 `scripts/audit_porto_e5_gap60_given_route_checkpoint1500.py`，在科学工作区以 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$fit" < "$script"` 执行。收据 `artifacts/checks/stage3_porto_e5_gap60_given_route_checkpoint1500_seed42_20261202_attempt1.json`。
- 训练终验后接续固定 2,422 条 Porto VAL 给定路线盲推与评分，TEST 封存。

## 2026-12-02｜Porto 60 秒给定路线备机验证准备

4090s 和 3090s 正式验证入口读出同一批 2,422 条冻结请求、641,838 个公开提示 token、上下文容量 40,960 与共同生成上限 1,024。重算两份预检的 33 个非代码来源，逐项 SHA-256 一致。最高目标长度从两城固定 TRAIN 逐布局验证，按 256 向上取整。两份预检的模型调用数和 GPU 小时均为 0。当前适配器仍在 4090s 训练，备机正式验证待原训练终验、准确加载和空卡。

- 为保留各机器的证据，备机 NVMe 路径 `/home/guozuyu/htp-private-e5-val-20261202.HmVToxGj` 仅在验证进程内挂载七份原始清单。备机使用 3090s Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2` 的同一 rule-gap 验证入口。最初的入口在 Python 启动前因 snap 权限退出，已改用同一已安装 uv 的实际二进制。成功版本 `672aa77662167398f8eb8c87aecf7b629dc18087`。
- CPU 预检命令 `python3 -B prepare_porto_gap60_portable_val.py /home/guozuyu/htp-private-e5-val-20261202.HmVToxGj`。备机预检 SHA-256 `7effed1c153e608280420f55397c5cb8d716d1f7a03945fdb92034b1c8dbb7be`，双机核验收据 `artifacts/checks/stage3_porto_e5_gap60_given_route_dual_host_val_input_seed42_20261202_attempt1.json`，TEST 封存。

### 05:07 CST｜Porto 60 秒给定路线完成训练

4090s GPU 1 的 1,606 个优化步和两个完整 TRAIN epoch 已完成。共 102,754 次样本曝光、24,638,004 个监督 token、6.302938 GPU 小时。训练清单 SHA-256 `29ad3db4c9ed8ba7704e14106620f23aa5a9aac02d561d1de4aee26f46e22e64`，科学 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`，路径 `artifacts/runs/porto/stage3_porto_e5_rule_gap60s_pilot10_given_route_math_4090s_seed42_20261122_workflow_attempt6_sft/run.json`。

05:07:24 已核实独立 CPU 终验进程 3375262 正在执行，外层启动器仍为 2793685/1272424864。GPU 1 已无 CUDA 进程，现有启动器在终验期间保留派发锁。原队列接续 4090s 的冻结 2,422 条 VAL。备机适配器准备进程 88116 观察同一终验，在 4090s 正式验证尚未开始时校验 3090s 的准确加载。TEST 封存。

### 05:15 CST｜Porto 60 秒给定路线训练终验通过

正式 SFT 与独立 CPU 终验均已完成。终验重放两轮训练步骤，核验 5 份检查点、优化器布局、最终适配器与第二轮状态一致，并通过 7 token 的合成缓存探针。独立回读确认 11 个适配器文件 SHA-256。训练累计 1,606 步、102,754 次样本曝光、24,638,004 个监督 token，GPU 小时 6.302938。冻结 2,422 条 VAL 接续，TEST 封存。

- 训练清单 `artifacts/runs/porto/stage3_porto_e5_rule_gap60s_pilot10_given_route_math_4090s_seed42_20261122_workflow_attempt6_sft/run.json`，SHA-256 `29ad3db4c9ed8ba7704e14106620f23aa5a9aac02d561d1de4aee26f46e22e64`。
- 终验 `artifacts/checks/stage3_porto_e5_rule_gap60s_pilot10_given_route_math_4090s_seed42_20261122_workflow_attempt6_sft_terminal.json`，SHA-256 `240d08bedb4d053f09b0d7fa2e3a76bfa225d6d9b7e5e55e6eb4da1e07626f3d`，科学 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`。

### 成都 30 秒目的地第 500 步核验

3090s GPU 0 第 500 / 1,616 步独立核验通过。按 seed 42 的冻结课表逐批匹配 32,000 条不同的 TRAIN trip 和 64,000 个监督 token，平均训练损失 5.888434。状态文件 1,193,302,621 字节，SHA-256 `7164420c0f42b33a222800e4f86cee31ad5809b6969e9d36350e083af83bcb0a`，步日志前 500 行 SHA-256 `4cd38876e221de9f00d5bb92ae836cb554dc3a07805e58670b7bf9af5fa67e70`，科学 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。收据 `artifacts/checks/stage3_e5_chengdu_gap30_destination_checkpoint500_seed42_20261202_attempt1.json`，脚本 `scripts/audit_chengdu_e5_gap30_destination_checkpoint500.py`，执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$fit" < "$script"`。

### Porto 60 秒给定路线双机可派发

3090s 私有包 `/home/guozuyu/htp-private-e5-val-20261202.HmVToxGj` 使用原 4090s 正式适配器，回验 13 个新增文件和 159 项已认证来源。同一冻结 2,422 条 VAL，最大输出 1,024，原适配器 7 token 合成缓存探针通过，实际验证模型调用数与 GPU 小时均为 0。备机正式入口 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`，收据 SHA-256 `5045be432db5c1afbe731bdb7d17e3387c8cb6d6accfeae2335c79f33beaa61b`。

接续 Git `04f4f86076418876b27febb4bf2f55d14143d814`，观察进程 92306 已通过双机状态校验，Porto 给定路线优先派发 4090s、可接 3090s。成都 30 秒原训练启动器 3995978/1274048001 继续运行，独立验证仍沿用原计划。TEST 封存。

## 2026-12-02｜成都 60 秒目的地同城配对完成

固定 seed 42 的 2,605 条成都 VAL，一致的 prefix80 与单位置道路排序；全部冻结请求纳入分母。4090s GPU 1 使用经认证的 3090s 正式适配器完成验证，batch 16、163 批、最大 1 token、0.018355 GPU 小时。独立 CPU 评分逐条验证 ID、提示、终止位和批日志。平均误差按预测道路静态半弧长中点到冻结真实末点的 haversine 米数计算。两臂的原训练和实际计算预算各自保留。

| 指标 | 道路基线 | 60 秒切分 | 配对差 |
| --- | ---: | ---: | ---: |
| Acc@1 | 10.79% | 16.39% | +5.60 个百分点 |
| Acc@5 | 23.19% | 34.59% | +11.40 个百分点 |
| 平均末点距离误差 | 3,020.34 m | 943.38 m | −2,076.96 m |

固定 VAL 上三项均改善。该结果对应成都 60 秒目的地，整体切分组的其余工作点仍在运行或排队。TEST 封存。

- 推理 SHA-256 `8b0d4b7722a4deda28d818d9d9dc7715199914e73cef22fad57d1a7c81b8603c`，评分 SHA-256 `fa10481173e535093cf1f4aa45c29d0829dd8b40122f56844440af1b77c9f312`，道路基线 `6990695dbcd1838eddaa25c35a17c45301f4b834e305351f9c7bebcda20654bb`。验证 ID SHA-256 `9d70a6dd2fbd163cc6fb887da48f2e07fa9dc6b675d4f78ba177fc9aab629fc6`。
- 正式配对 `artifacts/diagnostics/stage3_chengdu_e5_rule_gap60s_destination_vs_road_only_pilot10_seed42_20261202_attempt1.json`，SHA-256 `f7872e39322c519135e3e166badd3db1df7f0966f346a64fe31bd5b4ac033253`，科学 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`。独立复核重新哈希 4 份预测产物、两臂评分和指标文件，并逐项复算配对差。核验收据 `artifacts/checks/stage3_chengdu_e5_gap60_destination_pair_audit_seed42_20261202_attempt1.json`。

```bash
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_downstream_compare --paired-workpoint chengdu rule_gap60s destination --score chengdu road_only destination artifacts/diagnostics/stage3_chengdu_e5_road_only_pilot10_destination_reused_e3c_predictions_seed42_20261122_attempt1 6990695dbcd1838eddaa25c35a17c45301f4b834e305351f9c7bebcda20654bb --score chengdu rule_gap60s destination artifacts/diagnostics/stage3_chengdu_e5_rule_gap60s_pilot10_destination_math_3090s_seed42_20261122_workflow_attempt3_val_score fa10481173e535093cf1f4aa45c29d0829dd8b40122f56844440af1b77c9f312 --output artifacts/diagnostics/stage3_chengdu_e5_rule_gap60s_destination_vs_road_only_pilot10_seed42_20261202_attempt1.json
```

## 2026-12-02｜Porto 60 秒目的地正式训练 attempt23

4090s GPU 1 在成都 60 秒目的地验证结束后接续。工程阶段 393 个适配器张量逐值一致，最大差值 0；连续与恢复损失均为 20.5835259557。新臂正式 CUDA 启动为北京时间 05:34:31，首步 64 条不同的训练轨迹，128 个监督 token，训练损失 20.3232287169。先前启动被 GPU 派发检查拒绝的尝试保留日志。当前正式训练、独立终验、VAL 与同城配对按同一队列接续。

| 方法组成 | 道路基线 | Porto 60 秒切分 | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | Porto 原生整趟为分割单位，从同一轨迹派生观察前缀和独立目的地标签。 | 同一冻结整趟及任务。 | 无 |
| 视图构造与覆盖范围 | 前 floor(0.8N) 个原生点独立地图匹配，按道路出现分块。固定原生间隔 15 秒，原点顺序保持。 | 同一前缀和匹配，路变切分，路内增加因果事件切分。无插值与重采样。 | 路内切分 |
| 输入特征与单位 | Porto MBR 逐轴归一 GPS 经纬度，经因果 encoder 得到道路、RQ 和时长词符。模型按有效长度和掩码读前缀。 | 同样输入。切分统计从相邻原生点计算 haversine 距离（米）、正时间差（秒）和后向速度（m/s）。 | 分段统计 |
| Encoder 与降采样 | E3-c 因果三次 stride 2，64 维。道路布局的 tokenizer 已独立拟合并冻结。 | 同架构，使用 100 轮、第 2,600 步的本布局冻结权重 `1c61d8fe527afb2620bcaef2889c1467a9595d21e3194e2b74e72f2f05a21320`。 | 训练权重 |
| Token 时间与空间支持 | 每个非空道路出现一个运动 tuple 和时长桶，空道路单列。 | 每个非空路内块一个 tuple。相邻两个有效速度须同路，跨越 0.5 m/s 或速度差至少 3 m/s 时提出在当前点前切分。前块至少两点，当前点至块起点至少 60 秒。保留短末块和空出现，时长 t[stop−1]−t[max(0,start−1)]。 | 支持范围与数量 |
| Quantizer 与 codebook | 四级平方欧氏距离残差量化，32/64/128/256 个 64 维码向量，输出全部四码。 | 同结构与距离函数，冻结此布局独立训练的码本。实际原生 TRAIN 每轮 1,331,062 个非空支持。 | 码本参数与支持数 |
| Decoder 与输出时间锚点 | 目的地输出道路 ID。GPS 解码及重建时间锚点不适用。 | 同一道路排序。用预测道路静态半弧长中点到冻结真实末点的 haversine 米数评估。 | 无 |
| 初始化与冻结模块 | 道路对照复用已认证的 E3-c 适配器，训练 SHA-256 `6e56bc3f00337b293a52e685f230ab9f5536fdd93af57e91c17cf03140cacff7`，来源实际预算单列。 | 同 Qwen3-1.7B 冻结 BF16，mean resize 新增词表，FP32 新词和 LoRA 可训练。seed 42，math SDPA，独立 SFT。 | 适配器独立拟合 |
| Reconstruction 或 VQ loss | 任务 SFT 不适用，轨迹 tokenizer 与量化器冻结。 | 不适用。 | 无 |
| 新增 loss 与权重 | 监督目的地道路和 EOS。 | 每步按目的地道路与 EOS 的交叉熵和除以实际监督 token，权重 1。prompt 和 padding 屏蔽。 | 无新增损失 |
| 训练数据与超参数 | 同冻结 Porto TRAIN 51,377 趟，实际优化预算和码率按对应来源记录。 | 两轮各 803 步，总 1,606 步、102,754 次任务样本曝光、205,508 个监督 token。seed 42 加零基轮次对 canonical ID 排列，microbatch 2、累积 32、有效批 64、轮末 49。AdamW 5e−4、weight decay 1e−4、β 0.9/0.999、ε 1e−8、裁剪 1、5% warmup 后线性衰减。LoRA r16、α32、dropout 0.05，q/k/v/o/gate/up/down。 | 记录真实预算 |
| 评估对齐与指标 | 同一 Porto VAL 2,422 条，固定 trip ID 配对，输出预留 1，batch 16。报告 Acc@1/5、平均末点距离误差。 | 最后有效提示位对全体静态道路打分，同分按道路 ID，保留全部请求。核验正式终验、冻结请求和评分配对后给出差值，TEST 封存。 | 无 |

- 科学 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`。SFT 输入预检 SHA-256 `1ae48a3b194a61d939492df971f594e9536ff01ba514502d8013f1ca81dcddcb`，VAL 预检 `7b0771c85dc3b6f72644f5cd1bc28439d7185915980ef1592e974ab5a42036bb`，公开提示总计 601,393 token。
- 工程清单 `artifacts/checks/stage3_porto_e5_rule_gap60s_pilot10_destination_math_4090s_seed42_20261122_workflow_attempt23_engineering/run.json`，SHA-256 `ff1ba20800740b4f1b5b39a0d1c5a7b850068f9561ad97edab81ab7f40e84560`。首步索引及 trip ID SHA-256 分别为 `494769a40f3094d615fa8fa06b874a52786e449d3d63fd5e88dc61eb5661a40e` 和 `ca9cdb70928d866bc41edb43733904de4c25f360936ece5a74b4df6e8943de7f`。
- 正式目录 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage3_porto_e5_rule_gap60s_pilot10_destination_math_4090s_seed42_20261122_workflow_attempt23_sft`，总控日志 `artifacts/logs/stage3_porto_e5_rule_gap60s_pilot10_destination_math_4090s_seed42_20261122_workflow_attempt23_sft.launcher.dn86LZWh.log`，启动器 3400616/1274860035，正式 Python 进程 3422249。TEST 封存。

```bash
E5_RULE_HOST=4090s bash scripts/run_stage3_e5_pilot10_arm_4090s.sh --sft-only porto rule_gap60s destination 1 20261122_workflow_attempt23
```

### 成都 E5 30 秒目的地首轮检查点

3090s GPU 0 完成 808 / 1,616 步。按固定 seed 42 重建首轮采样和 trip ID 序，逐步匹配冻结预检与训练日志。首轮 51,653 条不同 TRAIN 行程，末批 5 条，每条监督道路 ID 和 EOS 两个 token，共 103,306 个监督 token。首轮按监督 token 加权交叉熵 5.355082，首轮账本用时 11,064.90 秒。状态文件 1,193,302,621 字节，实际 SHA-256 与检查点清单和训练首轮凭据一致。已进入第二轮，冻结 VAL 2,605 条待终验。TEST 封存。

- 训练 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`，预检 SHA-256 `f25131501874b47fa7ab69b29c97d31fd3f1dbb97441a4ba380db3ecbb0a7f84`。检查点 `/home/guozuyu/htp-private-e5-20261202.94CwAZoG/chengdu-upper/stage3_chengdu_e5_rule_gap30s_pilot10_destination_math_3090s_seed42_20261122_workflow_attempt203_sft/checkpoints/epoch_001/state.pt`，状态 SHA-256 `a15f4ca401caff15d0fc1f90459256aa8c8ae1282b633327ca07eb0d2125dee8`。
- 前 808 步日志 SHA-256 `b871080e18db729633cd31c7508df01f06c8171cc81c382353e7c964a7ed1efd`。复现脚本 `scripts/audit_chengdu_e5_gap30_destination_epoch1.py`，从 3090s 科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$fit" < "$script"`。
- 核验收据 `artifacts/checks/stage3_chengdu_e5_gap30_destination_epoch1_seed42_20261202_attempt1.json`，SHA-256 `3c11c77475f65777b4a1feb1f3949d361c159753963e214c474865e846376b7b`。

### 成都 30 秒目的地的 4090s 验证接续

两机的 30 秒 SFT 预检 SHA-256 `f25131501874b47fa7ab69b29c97d31fd3f1dbb97441a4ba380db3ecbb0a7f84` 和 VAL 输入预检 SHA-256 `d3f39e326ebf3b7da7c9992721c4a0abadaaa5ccce20a573f4094a40e8423a50` 一致。用已通过终验的成都 15 秒目的地适配器实测从 3090s 到 4090s，逐个校验 11 个适配器及词表文件、训练和终验清单。在 4090s Git `85a0737c0c22d586d4474db9c61b0ed9d23996de` 上调用正式 E5 验证入口，CPU 复核 153 个来源、2,605 条冻结 VAL 和 1 token 输出上限。验证模型调用和 GPU 小时均为 0。参照收据 `artifacts/checks/stage3_e5_chengdu_gap30_destination_4090s_private_adapter_check_seed42_20261202_attempt1_gap15_reference/run.json`，SHA-256 `449cd4bd1701f4cc155a3f1bd383d0a2c2eb220ce5981e3fedb76c84c60a6936`。

- 观察命令 `python3 -B -u stage_chengdu_e5_primary.py --follow`，本地进程 `20379`。实际 3090s launcher `3995978/1274048001` 经终验成功才允许在 4090s 发布 adapter 并完成同一 CPU 加载。训练进程 `4039648/1274122922` 继续运行。
- 接续命令 `python3 -B -u resume_e5_validation_on_both_hosts.py --dispatch`，本地进程 `20596`，日志 `dispatch_e5_dual_val.log`。接续 Git `c75c70c8bafae3fe6e1a2aceb5646b8f37099278`，按任务读取就绪凭据的调度 Git `91221dfa0aa303bc6dea17fc636476b5585bfc14`。4090s 适配器检查通过时优先用 4090s，否则 3090s 空卡可维持正式验证。Porto 60 秒给定路线沿用两机已核验的同一适配器，继续等空卡。TEST 封存。

### 成都 E5 30 秒目的地第 1,000 步检查点

3090s GPU 0 完成第 1,000 / 1,616 步。以已核验首轮为起点，逐步重建第二轮前 192 步的冻结索引与 trip ID 顺序，覆盖 12,288 条不同训练行程、24,576 个道路 ID 与 EOS 监督 token。该阶段按监督 token 加权训练交叉熵为 3.162290，累计 63,941 次训练曝光、127,882 个监督 token。训练状态 1,193,302,621 字节，SHA-256 与检查点、训练清单一致。训练继续，冻结 VAL 2,605 条待终验。TEST 封存。

- 状态文件 `/home/guozuyu/htp-private-e5-20261202.94CwAZoG/chengdu-upper/stage3_chengdu_e5_rule_gap30s_pilot10_destination_math_3090s_seed42_20261122_workflow_attempt203_sft/checkpoints/update_001000/state.pt`，SHA-256 `7c11cc32ba26f168f91b79c931e8a289fe50d396336a10c3ec6e0bd79a3f157b`，训练 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。
- 第二轮前 192 步日志 SHA-256 `2c41ae58600f784b06182ae3a21223ba82f0fd4341aa8a73e4ca74e70af12901`。复现脚本 `scripts/audit_chengdu_e5_gap30_destination_checkpoint1000.py`，从 3090s 科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$fit" < "$script"`。
- 核验收据 `artifacts/checks/stage3_chengdu_e5_gap30_destination_checkpoint1000_seed42_20261202_attempt1.json`，SHA-256 `3115888a3f504f0ac3106973316524bc6f79624a42a74ba34c1e97d005d6b9d5`。

### Porto E5 60 秒目的地第 500 步检查点

4090s GPU 1 正式第 500 / 1,606 步检查点通过。用 seed 42 重算冻结 TRAIN 采样及 trip ID 序，与每步记录匹配。前 500 步覆盖 32,000 条不同 TRAIN 行程，64,000 个道路 ID 和 EOS 监督 token。按真实监督 token 加权 TRAIN 交叉熵 4.283279。状态 481,434,205 字节，重算 SHA-256 与训练及检查点清单一致。固定冻结 VAL 2,422 条待训练终验，TEST 封存。

- 状态 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage3_porto_e5_rule_gap60s_pilot10_destination_math_4090s_seed42_20261122_workflow_attempt23_sft/checkpoints/update_000500/state.pt`，SHA-256 `f4ed2d1f4070326d8247dc4312697feba8d2297eebbc63c3b5decac8209e7096`，训练 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`，日志前缀 SHA-256 `1422b137b9ec14f3cdbde6f7a3e60be309abdef9fc573f27eafa321510841e9d`。复现脚本 `scripts/audit_porto_e5_gap60_destination_checkpoint500.py`。

- 在对应科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$fit" < "$script"`。
- 核验收据 `artifacts/checks/stage3_porto_e5_gap60_destination_checkpoint500_seed42_20261202_attempt1.json`，SHA-256 `c5282a3d3af6b29d0563b1426a6797e6c8aa9fa0fb18c544aa26b0b03e67dac7`。

### Porto E5 60 秒给定路线正式 3090s VAL

成都 FSQ512 训练释放 3090s GPU 3 后，已终验的 Porto 60 秒给定路线正式 VAL 于北京时间 08:16:38 进入验证。3090s 使用已认证的同一 SFT 适配器，冻结 Porto VAL 2,422 条，seed 42，batch 16，max_new_tokens 1,024，math SDPA。真实首批完成 16 条行程，验证日志的 ID 指纹与冻结 VAL 前 16 条一致。首批公共提示 4,144 个未填充 token，实际生成 3,626 token，模型批次耗时 30.133815 秒。完整验证及独立评分继续等待结果。TEST 封存。

- 3090s launcher `555724/1275928400`，GPU 进程 556403。正式预测目录 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/inference/stage3_porto_e5_rule_gap60s_pilot10_given_route_math_4090s_seed42_20261122_workflow_attempt6_val`。实际 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`，fit SHA-256 `29ad3db4c9ed8ba7704e14106620f23aa5a9aac02d561d1de4aee26f46e22e64`，终验 SHA-256 `240d08bedb4d053f09b0d7fa2e3a76bfa225d6d9b7e5e55e6eb4da1e07626f3d`。
- 首批日志 SHA-256 `1429f25f9ae22bd1380d52584bb0c7958b94e28415654085f250d5c4e06930b4`。在 3090s 科学工作区运行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - < "$script"`，脚本 `scripts/audit_porto_e5_gap60_given_route_val_first_batch.py`。脚本读取运行时私有包固定预检和共享冻结 VAL ID。
- 首批核验收据 `artifacts/checks/stage3_porto_e5_gap60_given_route_val_first_batch_seed42_20261202_attempt1.json`，SHA-256 `b01096be9a3830719b4b15ae3ddf8b9bdcc024127b7e75059ffdfb69ed15f8e4`。

### Porto E5 60 秒给定路线前 320 条 VAL 核验

3090s GPU 3 的前 20 批共 320 / 2,422 条给定路线请求。核对每批冻结 VAL ID 指纹、累计行程数、提示及生成计数。前 20 批含 84,270 个未填充公共提示 token、121,920 个填充后槽位、72,399 个真实生成 token，模型批次耗时累计 609.389173 秒。冻结验证继续，独立质量评分待全部预测。TEST 封存。

- 冻结 VAL ID SHA-256 `249ed1f6e87313ff6e1e66a862b683838b9b3ad1c5218556544cb4ecbe504f0a`，前 20 行批日志 SHA-256 `bb89b145301501f48544777236597edb76f1bf5ff3bf85f1b71516b9f0273a93`。从 3090s 科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - 20 < "$script"`，脚本 `scripts/audit_porto_e5_gap60_given_route_val_prefix.py`。
- 核验收据 `artifacts/checks/stage3_porto_e5_gap60_given_route_val_prefix320_seed42_20261202_attempt1.json`，SHA-256 `56bcbf2683e80176645a6db2f6e72c8823f1becb548c7a10cc36d83095445536`。

### Porto E5 60 秒给定路线前 640 条 VAL

3090s GPU 3 的前 40 批 640 / 2,422 条逐批核验冻结 VAL ID、提示和真实生成计数。累计 169,322 个未填充公共提示 token、244,528 个填充后槽位及 146,169 个生成 token，模型批次耗时 1,311.754683 秒。验证继续，完整质量指标待独立评分。TEST 封存。

- 前 40 行批日志 SHA-256 `0d80180c124d00d8951589fe3b0f7c5e1d7fa113440c20861a19f46fb716734a`。从 3090s 科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - 40 < "$script"`，脚本 `scripts/audit_porto_e5_gap60_given_route_val_prefix.py`。
- 核验收据 `artifacts/checks/stage3_porto_e5_gap60_given_route_val_prefix640_seed42_20261202_attempt1.json`，SHA-256 `9465ecd779bcb6a926ddfe21a15cb101a00e5ca6b3cf0d232eb0f5421e6fc28d`。

### Porto E5 60 秒目的地首轮检查点

4090s GPU 1 完成首轮 803 / 1,606 步，按 seed 42 重算样本与 trip ID 序，并逐步对比冻结 TRAIN 和每条道路 ID、EOS 监督。首轮覆盖 51,377 条不同训练行程，末批 49 条，共 102,754 个监督 token。按监督 token 加权 TRAIN 交叉熵 3.662682。状态文件 481,434,205 字节，SHA-256 与清单一致。第二轮已开始，冻结 VAL 2,422 条待终验。TEST 封存。

- 状态文件 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage3_porto_e5_rule_gap60s_pilot10_destination_math_4090s_seed42_20261122_workflow_attempt23_sft/checkpoints/epoch_001/state.pt`，SHA-256 `6923316bd03544de26353b79b63acbc86b3463aada6f139ffbc8ef010ea16463`，训练 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`。
- 日志前 803 步 SHA-256 `d2a3227fba53af9eee64cacb45a0d78dc248c83543ed9e4b7dc65d6e9ca9197f`。在 4090s 科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$fit" < "$script"`，脚本 `scripts/audit_porto_e5_gap60_destination_epoch1.py`。
- 核验收据 `artifacts/checks/stage3_porto_e5_gap60_destination_epoch1_seed42_20261202_attempt1.json`，SHA-256 `68d318d7040836d43c378a397b2888e5ebfa4d6fdd7e4f23b494a524069005ef`。

### Porto E5 60 秒给定路线前 1,024 条冻结 VAL

3090s GPU 3 前 64 个已写入日志的批次对应 1,024 条冻结 VAL。逐批核对行程 ID、累计行程数、270,186 个未填充公共提示 token、392,304 个填充后槽位、235,168 个生成 token，批次耗时累计 2,080.071842 秒。运行清单上次周期写入显示 976 条，当前进度以逐批日志和冻结 ID 顺序核验。完整 2,422 条仍在推理，质量指标待独立评分。TEST 封存。

- 前 64 行批日志 SHA-256 `078239ba12a7e65124e2dbc0c50dd646a77d5a09fc8eb0e653fb77f29c66644d`。从 3090s 科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - 64 < "$script"`，脚本 `scripts/audit_porto_e5_gap60_given_route_val_prefix.py`。
- 核验收据 `artifacts/checks/stage3_porto_e5_gap60_given_route_val_prefix1024_seed42_20261202_attempt1.json`，SHA-256 `2e95072330e55018d585989e534e641b2d41c084a463f0c0dd11f59133561a8d`。

### 成都 30 秒及 Porto 60 秒目的地完成独立训练终验

两城按既定的 10% 原生整趟 TRAIN、固定 seed 42、各自路内切分与冻结目的地标签完成两轮。两臂用 `CUDA_VISIBLE_DEVICES='' uv run --frozen python -m htp_reproduction.verify_stage3_e5_pilot10_math_sft --sft-run "$fit" --sft-sha256 "$sha" --output "$receipt"` 独立 CPU 终验通过。每臂沿用自己的正式 fit、冻结 VAL 与同城道路基线。TEST 封存。

| 实验臂 | 实际训练 GPU | 优化步 | 两轮曝光 / 监督 token | 两轮逐 token CE | 训练 GPU 小时 |
| --- | --- | --- | --- | --- | --- |
| 成都 30 秒目的地 | 3090s GPU 0 | 1,616 | 103,306 / 206,612 | 5.355082 / 2.792447 | 6.171664 |
| Porto 60 秒目的地 | 4090s GPU 1 | 1,606 | 102,754 / 205,508 | 3.662682 / 1.970845 | 6.221247 |

- 成都科学 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。运行清单 `/home/guozuyu/htp-private-e5-20261202.94CwAZoG/chengdu-upper/stage3_chengdu_e5_rule_gap30s_pilot10_destination_math_3090s_seed42_20261122_workflow_attempt203_sft/run.json`，SHA-256 `12bbaf817d0469244133ab6a963fa696023431a564ce44aaf5424f0399c3c50d`。终验 `/home/guozuyu/htp-private-e5-20261202.94CwAZoG/checks-upper/stage3_chengdu_e5_rule_gap30s_pilot10_destination_math_3090s_seed42_20261122_workflow_attempt203_sft_terminal.json`，SHA-256 `7b987d90b5dd5cec7e353a6efd8a70b24ebe8c71a80582d4c6ad6863147ea74f`。3090s GPU 3 已接续 2,605 条冻结 VAL，launcher `1172433/1278441714`。
- Porto 科学 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`。运行清单 `artifacts/runs/porto/stage3_porto_e5_rule_gap60s_pilot10_destination_math_4090s_seed42_20261122_workflow_attempt23_sft/run.json`，SHA-256 `bde135a4f6f382d3c53bd1a62a45a4d2b6fde1c15ad474e0852fff6c7a55635c`。终验 `artifacts/checks/stage3_porto_e5_rule_gap60s_pilot10_destination_math_4090s_seed42_20261122_workflow_attempt23_sft_terminal.json`，SHA-256 `08fb9e24ddf0b04201235403edec3ddb554b05e18e913a770ba179e3f8ed6cfc`。冻结 2,422 条 VAL 等待空卡。

### 两项正式 VAL 评分与同城配对

成都 30 秒目的地和 Porto 60 秒给定路线均在 3090s GPU 3 完整推理、3090s CPU 独立评分、4090s CPU 与各自同城道路基线配对。固定 10% 原生整趟、seed 42、batch 16。成都 2,605 条、163 批、上限 1 token；Porto 2,422 条、152 批、上限 1,024 token。独立评分逐条核对冻结 ID、公共提示、停止标记和批日志，纳入全部请求。TEST 封存。两臂训练分别使用 6.171664 与 6.302938 GPU 小时，推理分别使用 0.030395 与 1.425363 GPU 小时。CPU 评分和配对使用 0 GPU 小时。

| 工作点与指标 | 同城 road-only | 规则切分 | 差值 |
| --- | ---: | ---: | ---: |
| 成都 30 秒目的地 Acc@1 | 10.787% | 15.701% | +4.914 个百分点 |
| 成都 30 秒目的地 Acc@5 | 23.186% | 36.353% | +13.167 个百分点 |
| 成都平均末点距离误差 (m) | 3,020.339 | 764.473 | −2,255.866 |
| Porto 60 秒给定路线有效生成 | 2,389/2,422 | 2,384/2,422 | −5 条，−0.206 个百分点 |
| Porto 平均生成 token/趟 | 228.616 | 232.991 | +4.374 |
| Porto PR Wasserstein (m) | 4.067591 | 4.138379 | +0.070788 |
| Porto 速度 JSD | 0.037650 | 0.033963 | −0.003687 |
| Porto 最长停留 JSD | 0.160137 | 0.118758 | −0.041380 |
| Porto 点数 JSD | 0.018250 | 0.013686 | −0.004565 |

成都 30 秒目的地三个指标均改善。Porto 60 秒给定路线的物理分布 JSD 改善，有效覆盖和 PR Wasserstein 变差，规则切分增加生成 token。该工作点保留 38 条未解码请求，完整 HTP8 与各项差值记在配对清单。E5 已核验 14/16 个独立工作点、18/20 个逻辑工作点，余成都 0 秒与 Porto 60 秒的目的地。

- 成都原推理/评分/指标 SHA-256 `0b6be6541c792578f7b37b4981e134f6cf88a2e998e28ac754c1421b48d0d40e` / `b79f8509d6f923190cd4fc11a3cd0c5562e29cde5124e86fca27f19c2a3c3992` / `1b408ca4d0d87c565a419159d4a5529306ad95138d9f835a77d9939563616715`，配对 SHA-256 `0248e47d8f5ee821c08b8e8b6dd0fd34e007c49272515d48cf20e3d53f11ca2e`。
- Porto 原推理/评分/指标 SHA-256 `cfeb62feee6383d7b7fe4d5380b6627d4236e9e7f49c797eba560e123011e1f3` / `160e86ead22d71c9ac90e774c3fe71994d9f9db585bc12d10dee7220619b273f` / `2dc1b29da79fd8a32d32878c29e61fbd67a6fa004aea531ef41b58cff1d277bb`，配对 SHA-256 `e8b0bb6c0cf5348f3ff533bf0ef265b98104d94db96d6cf61c40035376f1ec85`。
- 3090s 科学 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`，4090s 配对 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`。成都使用自己的私有 NVMe 正式 run，Porto 使用 4090s 终验的原适配器，在 3090s 的专用运行目录校验等字节输入。

#### 成都 30 秒目的地推理（3090s GPU 3，NVMe 运行目录）

`artifacts/inference/stage3_chengdu_e5_rule_gap30s_pilot10_destination_math_3090s_seed42_20261122_workflow_attempt203_val/run.json`

```bash
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_val --preflight artifacts/checks/stage3_chengdu_e5_rule_gap30s_pilot10_destination_sft_cpu_preflight_seed42_attempt1 --preflight-sha256 f25131501874b47fa7ab69b29c97d31fd3f1dbb97441a4ba380db3ecbb0a7f84 --sft-run artifacts/runs/chengdu/stage3_chengdu_e5_rule_gap30s_pilot10_destination_math_3090s_seed42_20261122_workflow_attempt203_sft --sft-sha256 12bbaf817d0469244133ab6a963fa696023431a564ce44aaf5424f0399c3c50d --terminal artifacts/checks/stage3_chengdu_e5_rule_gap30s_pilot10_destination_math_3090s_seed42_20261122_workflow_attempt203_sft_terminal.json --terminal-sha256 7b987d90b5dd5cec7e353a6efd8a70b24ebe8c71a80582d4c6ad6863147ea74f --mode infer --gpu 3 --output artifacts/inference/stage3_chengdu_e5_rule_gap30s_pilot10_destination_math_3090s_seed42_20261122_workflow_attempt203_val
```

#### 成都 30 秒目的地独立评分（3090s CPU）

`artifacts/diagnostics/stage3_chengdu_e5_rule_gap30s_pilot10_destination_math_3090s_seed42_20261122_workflow_attempt203_val_score/run.json`

```bash
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_val --preflight artifacts/checks/stage3_chengdu_e5_rule_gap30s_pilot10_destination_sft_cpu_preflight_seed42_attempt1 --preflight-sha256 f25131501874b47fa7ab69b29c97d31fd3f1dbb97441a4ba380db3ecbb0a7f84 --sft-run artifacts/runs/chengdu/stage3_chengdu_e5_rule_gap30s_pilot10_destination_math_3090s_seed42_20261122_workflow_attempt203_sft --sft-sha256 12bbaf817d0469244133ab6a963fa696023431a564ce44aaf5424f0399c3c50d --terminal artifacts/checks/stage3_chengdu_e5_rule_gap30s_pilot10_destination_math_3090s_seed42_20261122_workflow_attempt203_sft_terminal.json --terminal-sha256 7b987d90b5dd5cec7e353a6efd8a70b24ebe8c71a80582d4c6ad6863147ea74f --mode score --inference artifacts/inference/stage3_chengdu_e5_rule_gap30s_pilot10_destination_math_3090s_seed42_20261122_workflow_attempt203_val --inference-sha256 0b6be6541c792578f7b37b4981e134f6cf88a2e998e28ac754c1421b48d0d40e --output artifacts/diagnostics/stage3_chengdu_e5_rule_gap30s_pilot10_destination_math_3090s_seed42_20261122_workflow_attempt203_val_score
```

#### Porto 60 秒给定路线推理（3090s GPU 3，认证跨机运行目录）

`artifacts/inference/stage3_porto_e5_rule_gap60s_pilot10_given_route_math_4090s_seed42_20261122_workflow_attempt6_val/run.json`

```bash
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_val --preflight artifacts/checks/stage3_porto_e5_rule_gap60s_pilot10_given_route_sft_cpu_preflight_seed42_attempt1 --preflight-sha256 9c539a409ea624a43fe871f0627b2e3d8daa8a1b0fde83017d1b43bb31835ac9 --sft-run artifacts/runs/porto/stage3_porto_e5_rule_gap60s_pilot10_given_route_math_4090s_seed42_20261122_workflow_attempt6_sft --sft-sha256 29ad3db4c9ed8ba7704e14106620f23aa5a9aac02d561d1de4aee26f46e22e64 --terminal artifacts/checks/stage3_porto_e5_rule_gap60s_pilot10_given_route_math_4090s_seed42_20261122_workflow_attempt6_sft_terminal.json --terminal-sha256 240d08bedb4d053f09b0d7fa2e3a76bfa225d6d9b7e5e55e6eb4da1e07626f3d --mode infer --gpu 3 --output artifacts/inference/stage3_porto_e5_rule_gap60s_pilot10_given_route_math_4090s_seed42_20261122_workflow_attempt6_val
```

#### Porto 60 秒给定路线独立评分（3090s CPU）

`artifacts/diagnostics/stage3_porto_e5_rule_gap60s_pilot10_given_route_math_4090s_seed42_20261122_workflow_attempt6_val_score/run.json`

```bash
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_val --preflight artifacts/checks/stage3_porto_e5_rule_gap60s_pilot10_given_route_sft_cpu_preflight_seed42_attempt1 --preflight-sha256 9c539a409ea624a43fe871f0627b2e3d8daa8a1b0fde83017d1b43bb31835ac9 --sft-run artifacts/runs/porto/stage3_porto_e5_rule_gap60s_pilot10_given_route_math_4090s_seed42_20261122_workflow_attempt6_sft --sft-sha256 29ad3db4c9ed8ba7704e14106620f23aa5a9aac02d561d1de4aee26f46e22e64 --terminal artifacts/checks/stage3_porto_e5_rule_gap60s_pilot10_given_route_math_4090s_seed42_20261122_workflow_attempt6_sft_terminal.json --terminal-sha256 240d08bedb4d053f09b0d7fa2e3a76bfa225d6d9b7e5e55e6eb4da1e07626f3d --mode score --inference artifacts/inference/stage3_porto_e5_rule_gap60s_pilot10_given_route_math_4090s_seed42_20261122_workflow_attempt6_val --inference-sha256 cfeb62feee6383d7b7fe4d5380b6627d4236e9e7f49c797eba560e123011e1f3 --output artifacts/diagnostics/stage3_porto_e5_rule_gap60s_pilot10_given_route_math_4090s_seed42_20261122_workflow_attempt6_val_score
```

#### 成都 30 秒目的地同城比较（4090s CPU）

`artifacts/diagnostics/stage3_chengdu_e5_rule_gap30s_destination_vs_road_only_pilot10_seed42_20261202_attempt1.json`

```bash
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_downstream_compare --paired-workpoint chengdu rule_gap30s destination --score chengdu road_only destination artifacts/diagnostics/stage3_chengdu_e5_road_only_pilot10_destination_reused_e3c_predictions_seed42_20261122_attempt1 6990695dbcd1838eddaa25c35a17c45301f4b834e305351f9c7bebcda20654bb --score chengdu rule_gap30s destination artifacts/diagnostics/stage3_e5_pilot10_downstream_full_comparison_inputs_seed42_20261201_attempt1/chengdu_rule_gap30s_destination b79f8509d6f923190cd4fc11a3cd0c5562e29cde5124e86fca27f19c2a3c3992 --output artifacts/diagnostics/stage3_chengdu_e5_rule_gap30s_destination_vs_road_only_pilot10_seed42_20261202_attempt1.json
```

#### Porto 60 秒给定路线同城比较（4090s CPU）

`artifacts/diagnostics/stage3_porto_e5_rule_gap60s_given_route_vs_road_only_pilot10_seed42_20261202_attempt1.json`

```bash
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_downstream_compare --paired-workpoint porto rule_gap60s given_route --score porto road_only given_route artifacts/diagnostics/stage3_porto_e5_road_only_pilot10_given_route_reuse_e3c_math_3090s_seed42_20261122_workflow_attempt2_score a6fbd01cb74f16629b7edf8e37c0905bf41e3ecf24db836079caabe78067b875 --score porto rule_gap60s given_route artifacts/diagnostics/stage3_e5_pilot10_downstream_full_comparison_inputs_seed42_20261201_attempt1/porto_rule_gap60s_given_route 160e86ead22d71c9ac90e774c3fe71994d9f9db585bc12d10dee7220619b273f --output artifacts/diagnostics/stage3_porto_e5_rule_gap60s_given_route_vs_road_only_pilot10_seed42_20261202_attempt1.json
```

### 成都 0 秒目的地训练启动

同城道路基线与规则臂使用同一原生整趟抽样。对比道路排序和定位误差，报告实际码率和训练预算。

| 方法组成 | 成都 rule_gap0s 目的地 | 同城对照 |
| --- | --- | --- |
| 样本物理单元 | 同一原生整趟分别派生观察前缀及独立目的地标签 | 同一原始隔离 split 和冻结 seed 42 trip |
| 视图构造与对齐 | 前 floor(0.8N) 个原生点单独匹配，保持原序，无插值。路变切分，路内由因果事件加切 | road-only 只按道路出现切分 |
| 输入特征与单位 | 固定成都 MBR 归一经纬度、有效长度、路内点号。路内事件读取相邻 haversine 米和正时间差秒以计算后向速度 m/s。Qwen 使用道路、RQ 和时长词符 | 同样匹配和物理输入 |
| Encoder／downsampling | 每布局独立拟合的冻结 E3-c 因果三次 stride 2，输出 64 维。此臂 100 轮 2,600 步终态 SHA-256 `2554b201209f0ba124b5e8ed5599c87fee3db879cdcea0351b451f74c9d59a82` | 同一结构，权重来自道路布局 |
| Token 时空支持 | 当相邻有效区间位于同一道路且速度状态跨 0.5 m/s 或速度差至少 3 m/s，提议在当前点前切。前块至少两点、延迟门槛 0 秒。保留短尾和空道路出现。时长 t[stop−1]−t[max(0,start−1)] | 每个非空道路出现一个块，空出现同样标记 |
| Quantizer／codebook | 冻结四级 32/64/128/256、64 维平方欧氏残差码本。每个非空支持一个 RQ4。原生 TRAIN 每轮 1,391,867 个支持 | 同一结构，road-only 每轮 1,030,270 个支持及自有权重 |
| Decoder 与时间锚点 | 输出目的地道路 ID，轨迹 GPS 解码与时间锚点不适用。距离用预测道路静态中点对冻结真实末点坐标，单位 m | 同一 |
| 初始化与冻结模块 | seed 42 独立 SFT，冻结 BF16 Qwen3-1.7B，训练 FP32 LoRA 和新增词行，词表 mean resize。Tokenizer 冻结 | road-only 使用认证且等价的 E3-c 目的地适配器 |
| reconstruction／VQ loss | SFT 不适用 | 同一 |
| 新增 loss 与权重 | 道路与 EOS 的 CE 总和除以一次优化的实际监督 token，权重 1，屏蔽 prompt 和 padding | 同一任务目标 |
| 训练超参 | microbatch 2、累积 32、批 64，尾 5，两轮 1,616 步；每轮 51,653 条、103,306 监督 token 和 11,426,154 非填充上下文 token。采用 seed42+零基轮次排列。AdamW 5e−4、weight decay 1e−4、β .9/.999、ε 1e−8、裁剪 1、5% warmup 后线性衰减。LoRA r16/α32/dropout .05，q/k/v/o/gate/up/down，非重入梯度检查点，math SDPA | 保留来源的实际训练预算与时长 |
| 评估对齐与指标 | 2,605 条同城 VAL，最后有效提示位置对静态道路 logits 排序，同分取较小 ID。上限 1 token，按全部请求算 Acc@1/5 和平均末点误差 | 按同一冻结 trip ID 配对 |

## 已执行与证据

```bash
bash /home/guozuyu/htp-private-e5-20261202.UnkGrQxS/run_e5_private_storage.sh sft-only /home/guozuyu/htp-private-e5-20261202.UnkGrQxS chengdu rule_gap0s 0 20261122_workflow_attempt215
```

正式 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。临时存储和派发 Git `ef982ddeea1917af8639167542b3a62a128c5a20`。TRAIN 预检 SHA-256 `5cd05a33f8bcae9feaf1db1e8a8be3759f00c21200b6cc6c47fe9f294c0abe41`，VAL 预检 `aa498862d95f89359a57824f90f4d89831f59fedf9e6a5fc70fee21c7bec7e49`。

- 工程 `/home/guozuyu/htp-private-e5-20261202.UnkGrQxS/checks-upper/stage3_chengdu_e5_rule_gap0s_pilot10_destination_math_3090s_seed42_20261122_workflow_attempt215_engineering/run.json`，SHA-256 `d9cda719990dad048c769b811ddd1c820090f3e6cbed07ec5a091b666064f9e8`，2 个优化步，393 张量重放最大绝对误差为 0，连续与恢复 loss 均为 22.162448。
- 正式启动器 `1167737/1278436055`。正式首步 64 条、128 个目标 token、CE 22.253938，首行 SHA-256 `c17e9bc838532f3d76d0385c384c444c4eea2681930f5be8c812de832fc7da38`。已观察 7 / 1,616 步。正式终验和冻结 VAL 待完成，TEST 封存。

### Porto 60 秒目的地双机验证候补

3090s CPU 通过原 4090s 第 23 次 fit 的 7 个数据清单、13 个适配器来源文件校验及加载。2,422 条冻结请求，seed 42，生成上限 1，7 个合成缓存探针，正式用量 0。收据 `/home/guozuyu/htp-private-e5-val-20261202.PQcpH74g/package/artifacts/checks/stage3_porto_e5_rule_gap60s_pilot10_destination_3090s_portable_adapter_check_seed42_20261202_attempt1/run.json`，SHA-256 `3d2f96b911c8238f722e7fb95a8bfd877e2ad1c3c5ffabb10f6368adcbe902af`。准备代码 Git `43f19eea0f542f8fb01cfc0612d5b75aa826ffda`，双机调度 Git `8699caaccbee5cdfe2ddc47298148c48a81ae64b`。

```bash
scratch=/home/guozuyu/htp-private-e5-val-20261202.PQcpH74g
python3 -B -u prepare_porto_gap60_portable_val.py "$scratch" --task destination
python3 -B -u prepare_porto_gap60_portable_val.py "$scratch" --task destination --adapter
python3 -B -u dispatch_porto_gap60_destination_val.py --dispatch
```

### 成都 0 秒目的地前 100 步与双机接续

3090s GPU 0 的第 215 次正式训练核验通过前 100 / 1,616 步。按 seed 42 重建整趟 canonical 排列及每批 64 条，逐步比对训练索引和行程 ID，覆盖 6,400 条不同训练行程、12,800 个监督 token。前 100 步按监督 token 加权的交叉熵 7.820692，第 100 步 6.121071。仅为 TRAIN 指标，CPU 审计无正式推理或 GPU 小时。正式 VAL 固定 2,605 条，TEST 封存。

- 科学 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。前 100 行原始日志 SHA-256 `ccd3e69ab1eebbaabac05d9ea09f8b57e02acea15526acd9f4c02bef7914f12b`。4090s 核验收据 `artifacts/checks/stage3_chengdu_e5_rule_gap0s_destination_train_first100_seed42_20261202_attempt1.json`，SHA-256 `884a488f7599186b1464c4ac4cf08ce7439cdbbd54864aef457effd9f510893d`。报告脚本 Git `40db1fb84377dd557a9697f30cd175102bc272d7`。在 3090s 科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$fit" rule_gap0s < audit_chengdu_e5_gap30_destination_first100.py`，`$fit` 为私有正式运行目录。
- 3090s 共享空间实测约 262 MB，正式训练及其检查点写独立 NVMe。接续进程核对双机两个预检文件字节，以及训练 launcher `1167737/1278436055`，使用 `python3 -B -u stage_chengdu_e5_primary.py --follow --layout rule_gap0s` 在训练终验后将适配器同步到 4090s CPU 加载。双机派发命令 `python3 -B -u dispatch_chengdu_gap0_dual_val.py --dispatch`，Git `b68464e47831bc3bc149ad0fad8fde13b16fd2e7`，保持原训练进程。若使用 3090s 完成 VAL，验证及评分先写入独立 NVMe，随后认证归档传至 4090s。发布方案用已完成的成都 30 秒工作点做只读验证，重算并匹配 21 个来源文件及三份已知清单指纹。

## 2026-12-02｜Porto 60 秒目的地完成独立验证与道路对照

固定 10% Porto 原生整趟 51,377 条 TRAIN、2,422 条 VAL，seed 42，TEST 封存。第 23 次 4090s 正式训练的原适配器在 3090s GPU 2 运行，17:23:44 开始、17:26:12 结束。152 个批次覆盖全部冻结请求，batch 16、最多一个输出位置，按最后有效提示位置的 logits 对完整静态道路词表排序。末点距离为预测头名道路的半弧长中点到原始末点的 haversine 米数。全部请求留在主分母，包括 17 条前缀地图匹配失败。未执行 GPS 解码。验证消耗 0.027514 GPU 小时，3090s 独立评分和 4090s 配对评分均为 CPU。

| Porto 目的地 | road-only | 60 秒规则 | 60 秒减 road-only |
| --- | --- | --- | --- |
| Acc@1 | 23.86% | 24.28% | +0.413 个百分点 |
| Acc@5 | 50.91% | 50.78% | −0.124 个百分点 |
| 预测道路中点到真实末点平均距离 | 420.18 m | 427.66 m | +7.48 m |

60 秒规则比同城 road-only 多命中 10 个首选结果，Top-5 少命中 3 个，平均末点距离增加 7.48 m。三个指标方向不一致。矩阵已回读 15／16 个独立工作点（19／20 个逻辑工作点），只剩成都 0 秒目的地。

- 3090s 验证与独立评分 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`，原训练 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`。原训练 1,606 步、6.221247 GPU 小时，终验 SHA-256 `08fb9e24ddf0b04201235403edec3ddb554b05e18e913a770ba179e3f8ed6cfc`，VAL 预检 SHA-256 `1ae48a3b194a61d939492df971f594e9536ff01ba514502d8013f1ca81dcddcb`。
- 原验证 `3090s:artifacts/inference/stage3_porto_e5_rule_gap60s_pilot10_destination_math_4090s_seed42_20261122_workflow_attempt23_val/run.json`，SHA-256 `0d9745bf6bb161120a709cf0229b27217d5884b39fcd6ea334200533c3ea98de`。原独立评分 `3090s:artifacts/diagnostics/stage3_porto_e5_rule_gap60s_pilot10_destination_math_4090s_seed42_20261122_workflow_attempt23_val_score/run.json`，SHA-256 `31282007291834bbab0f847134cacfb292dde33a2aa3c515e5347a43e4267f5f`；指标文件 SHA-256 `0f7af0af9d1371a751c45fe13c3403045eb8eb08617b9e52eda61e2f5e123906`。正式评分验证全部行程 ID、前缀、停止标记与批日志。
- 两臂冻结验证 ID SHA-256 `249ed1f6e87313ff6e1e66a862b683838b9b3ad1c5218556544cb4ecbe504f0a`，road-only 独立评分 SHA-256 `5c6bd6088157c78762fcfbcf0f722bc23e2c9dea6924b236e4a9f83fdccc025e`。以文件 SHA-256 确认原 3090s 评分复制至 4090s 矩阵输入目录 `artifacts/diagnostics/stage3_e5_pilot10_downstream_full_comparison_inputs_seed42_20261201_attempt1/porto_rule_gap60s_destination`。
- 配对证据 `4090s:artifacts/diagnostics/stage3_porto_e5_rule_gap60s_destination_vs_road_only_pilot10_seed42_20261202_attempt1.json`，SHA-256 `049edc7d0e297a6d844bda74f06ad92808043b852e85c75def8e2697425c8680`。配对来自科学 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de` 的 `uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_downstream_compare --paired-workpoint porto rule_gap60s destination`，完整实参绑定在结果 `command` 中。

```bash
scratch=/home/guozuyu/htp-private-e5-val-20261202.PQcpH74g
bash "$scratch/run_porto_gap60_portable_val.sh" infer "$scratch" 2 destination
bash "$scratch/run_porto_gap60_portable_val.sh" score "$scratch" 0 destination
```

### 2026-12-02｜成都 0 秒切分目的地首轮完成并核验

3090s GPU 0 的第 215 次训练通过首轮 808 / 1,616 步核验。按 seed 42 重建冻结 51,653 条原生整趟 TRAIN 的 canonical 排列，与每个优化步的行程顺序、索引哈希、梯度累积及监督分母一致。尾批 5 条，每条监督目标为目的地道路及 EOS 共 2 个 token，实际监督 103,306 个 token。首轮按监督 token 加权交叉熵 **5.530678**，日志记录首轮用时 10,793.54 秒。已进入第二轮，随后在同一冻结 2,605 条 VAL 做目的地评分。TEST 封存。

- 首轮状态 `checkpoints/epoch_001/state.pt` 位于原 NVMe run，1,193,302,621 字节，SHA-256 `1b5e25a496c6fc06aa75a5d7690a8ab6e4954660825b800a3d19b69729bc926c`。验证字节、运行清单和检查点元数据匹配。
- 808 步日志前缀 SHA-256 `a5ae0721053b806ad9d150499b40d91ebcd8d51f059a7535471c059103116da5`。行程序列 SHA-256 `4994bb326fd9a10ebc487eead1fad748e811ac0ebdb58401169976bd6cc3d485`，与已经完成的成都 30 秒臂首轮相同。将 30 秒臂重新通过同一检查入口，公开字段和既有收据逐项一致。
- 4090s 收据 `artifacts/checks/stage3_chengdu_e5_gap0_destination_epoch1_seed42_20261202_attempt1.json`，SHA-256 `ce6d9e752501d6168b8f8454558c451fc957d71a13cdcd02f2f3e16ffd505ed2`。从 3090s 科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$fit" rule_gap0s < audit_chengdu_e5_destination_epoch1.py`，`$fit` 使用收据中训练路径。脚本 Git `83d8949daa5566ac85b19580a58f7f1fb64f6795`，科学 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。

### 2026-12-02｜成都 0 秒切分目的地第 1,000 步核验

3090s GPU 0 第 215 次训练通过 1,000 / 1,616 步核验。冻结成都原生整趟 10% TRAIN 51,653 条，seed 42。按第二轮的 seed 43 采样器逐步重建原索引与轨迹 ID，首 192 步访问 12,288 条轨迹、24,576 个监督 token，按监督 token 加权的 CE 是 **4.433709**。包括已核验的首轮，累计 63,941 次轨迹访问和 127,882 个监督 token。第二轮子序列和监督数与同城 30 秒布局的已归档运行一致，该布局同一段的 TRAIN CE 为 3.162290。冻结 2,605 条 VAL 在原模型训练终验后执行，TEST 封存。

- 第 1,000 步检查点位于私有 NVMe 原训练目录，`checkpoints/update_001000/state.pt` 为 1,193,302,621 字节，SHA-256 `bcffbab9a755e767a691dbc9dcba02d60dc0a56889b9ed62649201727da6dd5c`。文件与原运行清单、元数据匹配，第二轮偏移 12,288 条。
- 第二轮前 192 步日志 SHA-256 `f9749ce6f7598f6265f463db34fc80e0553930a9a6a4e99061051523026946f9`。与成都 30 秒对照共有的原索引和行程序列 SHA-256 分别为 `d2007b23f4b4f6ce3fda2ffc239a8d20174d4ad5b492987d16a4231dc65c80a4` 和 `ba91553eb662cf5e85ba5e2f4c8dfe7bf10ada6a243dd88afb6d20058ccb0a26`。
- 4090s 收据 `artifacts/checks/stage3_chengdu_e5_gap0_destination_checkpoint1000_seed42_20261202_attempt1.json`，SHA-256 `502b2c50235ae21858f78e182847f617974b3d5f1d56cc989d1c7d2773d6e5a5`。在 3090s 科学工作区执行 `CUDA_VISIBLE_DEVICES='' uv run --frozen python - "$fit" rule_gap0s < audit_chengdu_e5_destination_checkpoint1000.py`，`$fit` 使用收据中的原训练目录。核验 Git `5290e7a9d0d39a8e889947fd3bb17fdf0cd460e9`，科学 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。

### 2026-12-02｜成都 0 秒切分目的地训练终验通过，启动冻结 VAL

3090s GPU 0 第 215 次训练于 21:36:36 CST 完成，历时 22109.83 秒，训练用量 6.012127 GPU 小时。两轮各 808 步、51,653 次轨迹访问、103,306 个监督 token，合计 1,616 步、103,306 次轨迹访问及 206,612 个监督 token。按监督 token 加权的 TRAIN CE 第一轮 5.530678、第二轮 4.254033。21:48:03 CST 独立 CPU 终验通过，原 launcher 退出 0。核验全量实际采样顺序、每步与每轮边界、优化器布局及最终适配器与第二轮 checkpoint 一致。

- 正式生产 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`。原训练清单 SHA-256 `9900dd4f4a4839ec5a2141de84a8d374f10527d72ba7eb522f614cd53b4efd36`，1,616 行 `steps.jsonl` SHA-256 `82a73d47e2564ed2f11dea28dc529b27e371d0af78a91f55b41b06b73476a046`。私有 NVMe 终验 `/home/guozuyu/htp-private-e5-20261202.UnkGrQxS/checks-upper/stage3_chengdu_e5_rule_gap0s_pilot10_destination_math_3090s_seed42_20261122_workflow_attempt215_sft_terminal.json`，SHA-256 `7f614038524c3c7b105e34a8c4608f48022b5ceb2339ae0276ff9a827c3113cc`。
- 两机派发前核对两份预检及上述终验。4090s 无空闲 GPU，原 3090s GPU 0 释放后重新通过空闲检测，派发冻结 2,605 条目的地 VAL。启动器 `1968042/1280799854`，归档日志 `artifacts/logs/stage3_chengdu_e5_rule_gap0s_pilot10_destination_math_3090s_seed42_20261122_workflow_attempt215_infer_nvme.launcher.ScL4Rjwa.log`。VAL 保持 batch 16 与一个输出位置，TEST 封存。
- E5 原生率失真独立回读核对两城五布局的 10 个运行清单、10 份逐轨迹记录、2 份冻结 VAL ID 及 1 份汇总。以同一冻结 ID 顺序重算逐原点加权 GPS RMSE、RQ 码率与 Qwen 目标 token 数，23 个文件通过核验。汇总 SHA-256 `5a5eacde9aca115d0028c235062dc5e7f66261a2f44d92c0e4eeb4acfefafc2c`，独立回读 Git `05dca77fd02077628ca9966fbe4cb2cb58d552f7`。

```bash
scratch=/home/guozuyu/htp-private-e5-20261202.UnkGrQxS
bash "$scratch/run_e5_private_storage.sh" infer-only "$scratch" chengdu rule_gap0s 0 20261122_workflow_attempt215
```

## 2026-12-02｜E5 双城五布局正式验证完成

固定原生整趟 10%、seed 42。成都 TRAIN 51,653／VAL 2,605，Porto TRAIN 51,377／VAL 2,422。TEST 封存。 全部 10 个原生率失真工作点和 20 个下游逻辑工作点通过回读。下游含 16 个独立评分，Porto 的 0／15／30 秒分别在给定路线和目的地以冻结语料和模型计划的等价证明共用一个评分。

### 原生率失真

| 城市 | 布局 | RQ bit／原始点 | GPS RMSE（m） | 每趟目标 token |
| --- | --- | --- | --- | --- |
| 成都 | 道路粒度 | 9.050 | 622.74 | 158.61 |
| 成都 | 0 秒 | 12.184 | 745.28 | 192.96 |
| 成都 | 15 秒 | 12.167 | 760.48 | 192.77 |
| 成都 | 30 秒 | 10.941 | 722.41 | 179.34 |
| 成都 | 60 秒 | 9.694 | 666.94 | 165.66 |
| Porto | 道路粒度 | 15.131 | 351.08 | 229.89 |
| Porto | 0 秒 | 17.212 | 383.13 | 246.73 |
| Porto | 15 秒 | 17.212 | 383.13 | 246.73 |
| Porto | 30 秒 | 17.212 | 383.13 | 246.73 |
| Porto | 60 秒 | 15.607 | 363.18 | 233.74 |

原生重建使用真实道路和原始支持点数。名义码率为每趟四层 RQ tuple 数 × 26 bit，再按原始点总数归一。原生重建误差用同一冻结 ID 的全原始点加权。目标 token 数来自实际 Qwen 目标文本，包含布局改变带来的文法开销。

### 目的地

| 城市 | 布局 | Acc@1 | Acc@5 | 平均距离误差（m） |
| --- | --- | --- | --- | --- |
| 成都 | 道路粒度 | 10.79% | 23.19% | 3020.34 |
| 成都 | 0 秒 | 1.57% | 5.60% | 7140.27 |
| 成都 | 15 秒 | 2.84% | 6.56% | 6002.04 |
| 成都 | 30 秒 | 15.70% | 36.35% | 764.47 |
| 成都 | 60 秒 | 16.39% | 34.59% | 943.38 |
| Porto | 道路粒度 | 23.86% | 50.91% | 420.18 |
| Porto | 0 秒 | 25.60% | 51.53% | 418.83 |
| Porto | 15 秒 | 25.60% | 51.53% | 418.83 |
| Porto | 30 秒 | 25.60% | 51.53% | 418.83 |
| Porto | 60 秒 | 24.28% | 50.78% | 427.66 |

成都 0 秒切分目的地相对道路粒度，Acc@1 10.79%→1.57%（−9.213 个百分点），Acc@5 23.19%→5.60%（−17.582 个百分点），平均末点误差 3020.34→7140.27 m（+4119.93 m）。 成都 30 秒和 60 秒都改善了三个目的地指标，30 秒的平均末点误差最低。Porto 0／15／30 秒等价臂三个目的地指标小幅改善，60 秒只提高 Top-1。

### 给定路线

| 城市 | 布局 | GPS 可解码 | 每趟生成 token | PR-W（m） | 速度 JSD | 最长停留 JSD |
| --- | --- | --- | --- | --- | --- | --- |
| 成都 | 道路粒度 | 2505/2605 | 162.89 | 4.5157 | 0.04372 | 0.20715 |
| 成都 | 0 秒 | 2503/2605 | 199.11 | 4.5655 | 0.05665 | 0.23965 |
| 成都 | 15 秒 | 2500/2605 | 202.07 | 4.5387 | 0.05689 | 0.23864 |
| 成都 | 30 秒 | 2503/2605 | 182.93 | 4.5300 | 0.05513 | 0.26509 |
| 成都 | 60 秒 | 2504/2605 | 165.34 | 4.4961 | 0.03904 | 0.22686 |
| Porto | 道路粒度 | 2389/2422 | 228.62 | 4.0676 | 0.03765 | 0.16014 |
| Porto | 0 秒 | 2378/2422 | 243.12 | 4.2545 | 0.05285 | 0.30530 |
| Porto | 15 秒 | 2378/2422 | 243.12 | 4.2545 | 0.05285 | 0.30530 |
| Porto | 30 秒 | 2378/2422 | 243.12 | 4.2545 | 0.05285 | 0.30530 |
| Porto | 60 秒 | 2384/2422 | 232.99 | 4.1384 | 0.03396 | 0.11876 |

PR-W 是真实与生成轨迹中 GPS 点到对应道路的距离分布之间的 Wasserstein 距离，单位为米，速度与最长停留使用全请求 JSD。完整 HTP8 八项、点数分布、有效覆盖及相对同城基线的变化均在矩阵中。两城所有规则布局的有效覆盖均下降，每趟实际生成 token 均增加。成都 60 秒降低 PR-W 和速度 JSD，Porto 60 秒降低速度和最长停留 JSD。

两城四种规则切分的原生 RQ 码率均高于道路粒度，原生 GPS RMSE 在成都增加 7.10%–22.12%，在 Porto 增加 3.45%–9.13%。给定路线的有效覆盖、空间和运动统计，以及目的地的道路排序和末点距离，随城市与布局变化。这些对照不支持把规则细切作为通用替换。 布局之间匹配两轮优化协议和任务输出上限，实际 SFT 上下文及生成 token 开销随布局变化。结论限这两城的 seed 42 冻结 VAL。

### 命令与完整性核验

- 双城矩阵 `4090s:artifacts/diagnostics/stage3_e5_pilot10_downstream_full_comparison_seed42_20261201_attempt1.json`，SHA-256 `09856287d1bbc3e4c36de89c4846ac775a24d123d9a6b5b011854699aeeb0521`，科学 Git `85a0737c0c22d586d4474db9c61b0ed9d23996de`。矩阵保存逐工作点的评分路径、指标和推理清单哈希、两项等价证明和生成矩阵的完整 `command` 实参。
- 原生率失真汇总 `4090s:artifacts/diagnostics/stage3_e5_five_layout_native_val_comparison_seed42_20261126_attempt1.json`，SHA-256 `5a5eacde9aca115d0028c235062dc5e7f66261a2f44d92c0e4eeb4acfefafc2c`，聚合 Git `663166efd010d9a17057615dbcd13acd8f033c3a`。独立验收逐条核对 VAL ID、点和 token 分母、逐原点 GPS RMSE 和 RQ 码率。
- Porto 两份独立等价证明 SHA-256 分别为目的地 `b0d0562d4d315b8a4c46684f10058a20553859a8d67381d599b5d10e376d0dc9`、给定路线 `45ec1278c932e3d913f955dcd58d9cdbdfd8bed37362261ce8a0f6cdffb9e087`。正式矩阵及独立验收均读取实际证明和共享评分三项指纹。
- 成都 0 秒目的地在 3090s GPU 0 于 21:52:08 CST 完成 163 批，覆盖 2,605 条冻结请求，平均 217.83 个输入 token。推理实际使用 0.032006 GPU 小时，SHA-256 `142d92b501ede72f3b3348848e98b92191cd79effa04723bf1cf6793f71dc54a`。这项任务对完整静态道路词表排序，末点误差为头名道路的半弧长点至真实末点的 Haversine 距离。CPU 独立评分在 21:58:24 CST 完成，逐条核对 ID、前缀、停止标记和批日志。评分 Git `5071089c33ce8a966d4d650587ccc1c8f0bba6e2`，评分 SHA-256 `6706d66b5ff48dfdb54a6937b09ce19f9d79ada1b45f76f14fd8017521221783`，指标 SHA-256 `0e4b7fa224eb64ffb9ddbb0800e6b16ca464e157651af9c60659c3e39a7bdecb`。4090s 发布 `artifacts/diagnostics/stage3_chengdu_e5_rule_gap0s_pilot10_destination_math_3090s_seed42_20261122_workflow_attempt215_val_score/run.json` 的字节与 3090s 原件一致。
- 独立验收 Git `05dca77fd02077628ca9966fbe4cb2cb58d552f7`，已实读汇总与底层评分，重算每行至同城道路基线的差值并核验 16 个独立推理指纹。原生汇总与下游矩阵均通过。

```bash
scratch=/home/guozuyu/htp-private-e5-20261202.UnkGrQxS
bash "$scratch/run_e5_private_storage.sh" score-only "$scratch" chengdu rule_gap0s 0 20261122_workflow_attempt215
cd /workspace/guozuyu/HTP-full-reproduction-20261113
CUDA_VISIBLE_DEVICES='' uv run --frozen python /workspace/guozuyu/HTP-stage4-val-reports-20261201/scripts/audit_terminal_e4_e5_h4_results.py
```
