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
