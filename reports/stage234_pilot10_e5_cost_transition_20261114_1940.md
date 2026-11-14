# 真实10% E5成本审计及destination预检交接

## E5具体方法与12项差异


| 项目 | 本组件方法 | 相对旧完整TRAIN E5成本 |
| --- | --- | --- |
| 样本单元 | shared seed42 manifest的固定10%整trip，Ch TRAIN51653，Po TRAIN51377；原TRAIN/VAL用户隔离 | 只改选中整trip人口，不改每条点数 |
| 视图/对齐 | 仅TRAIN full_native；canonical升序traj_id与原raw_row逐行一致，全部点及empty road occurrence保留 | 不扫描VAL/TEST成本行；共享人口认证可能读取父manifest/统计并hash旧来源 |
| 输入/单位 | 原经纬度degree、原时间秒、独立旧匹配的road occurrence；球面距离R=6371008.8m，incoming speed=distance/dt；dt=0速度unknown，无epsilon | 不重新匹配、不缩点；新adapter明确pin当前native cache manifest与输出，不能证明旧训练时cache历史 |
| encoder/downsampling | 不执行encoder；road_only每road occurrence，fixed8每road内连续8点，四个规则布局 | fixed8只是统一duration grammar成本对照，不是已训练E3-b输出 |
| token支持 | 六布局：road_only/fixed8_road/rule_gap0s/15s/30s/60s；empty独立保留；每非空块四个RQ符号+一个dur符号 | 全部用同duration grammar，真实tokenizer原子邻接认证 |
| quantizer/codebooks | 不执行量化、不加载学习到的codes；符号空间32/64/128/256，duration16 | 旧完整RQ文件可能作为父来源hash认证，绝不作为10%训练权重 |
| decoder/GPS重建 | 不执行；只观察原GPS求切分和距离 | 无重建失真、oracle decoder或LLM生成指标 |
| 初始化/冻结 | 原本地Qwen3-1.7B tokenizer语义，pin原JSON/txt/model/jinja；不加载LLM权重，无新模型初始化 | 未来E5训练须另行fresh seed42入口，目前未实现 |
| 重建/VQ loss | 不适用，无forward、loss、optimizer、训练update | 不可当作训练实验 |
| 新loss/权重 | 无；固定规则而非学得边界 | 不调整原阈值、不用VAL选规则 |
| 参数/边界 | stop speed≤0.5m/s状态切换或相邻速度差≥3m/s提议切分；原road内从第3点开始，仅读取≤i观测；在i前切，已闭合块至少2点且t_i-t_start≥0/15/30/60秒；抑制后不回填；道路变化必切，短尾保留 | 与旧configs/stage3_e5_rules.json逐项相等；CPU1、空CUDA、seed42、shared CPU slot flock |
| 核验/指标 | 目标token=3+2×road occurrence+empty+5×非空块（含EOS）；所有trip总量/均值/min/max/p50/90/95/99、总tokens/总km、相对road_only比率与新增块；零距离trip保留，全人口总距离须>0 | target grammar成本不含prompt/padding/实际计算；不是相同SFT token预算 |


成本来自真实选中TRAIN，不是训练/质量。verify重放复用相同规则函数，不声称独立规则算法。每次显式单worker共享CPUslot，没有新增自动队列。

## destination CPU预检具体方法与12项差异

| 项目 | 本次CPU预检具体方法 | 训练差异 |
| --- | --- | --- |
| 样本单元 | 选中TRAIN51653条canonical ID；同city固定10%、seed42 | 无全TRAIN |
| 视图/对齐 | 自己100epoch10%模型的prefix80真实编码、destination语料及passed逐行终态 | 不裁旧全量codes |
| 输入/单位 | 原Qwen tokenizer的prompt/answer token IDs；每trip独立监督边界 | 不读取坐标作为答案 |
| encoder/downsampling | 只认证原架构及来源；没有新encoder forward | 认证性CPU模型加载 |
| token支持 | 原prefix道路/层次RQ/duration语法，42失败prefix保留 | target是road+EOS两token |
| quantizer/codebooks | 32/64/128/256×64来源保持不变 | 不执行新RQ |
| decoder/GPS | 未执行 | 无oracle或GPS输出 |
| 初始化/冻结 | 预检不加载1.7B权重；未来工程与两轮SFT各自freshseed42 | 无工程warmstart |
| 重建/VQ loss | 预检无loss/update | 不适用 |
| 新loss/权重 | 未来sum answer+EOS CE /整update真实监督token；prefix mask=-100 | 本次不计算loss |
| 参数/布局 | CPU1；102 reader边界；seed42+epoch完整两轮排列，各808组尾5；micro2/有效64/1616updates仅未来预算 | 无训练更新 |
| 核验/指标 | 每轮监督103306、两轮206612，context10143644/轮；全51653 ID不丢弃，SHA/来源/边界通过 | actual_budget_matched=false，无LLM质量 |

任务独立终态与原协议逐行重建text/token/边界相同，已全54258行passed；非encoder/RQ/FMM重放。未来SFT的base1.7B/LoRA训练配置仅预算，本次CPU预检没有forward/optimizer。

## 实际完成结果

固定10%人口：Chengdu TRAIN51653，Porto TRAIN51377；只选中TRAIN统计，VAL/TEST成本行不读取。成本和预检不代表训练或质量。

| 布局 | Chengdu目标token总量 | Porto目标token总量 |
| --- | ---: | ---: |
| road_only | 8221960 | 12108002 |
| fixed8_road | 8449765 | 12160277 |
| rule_gap0s | 10029945 | 12989267 |
| rule_gap15s | 10021235 | 12989267 |
| rule_gap30s | 9309490 | 12989267 |
| rule_gap60s | 8581970 | 12319002 |

Chengdu road_only成本8221960与已完成given_route预检每轮监督8221960相符；只是同城市同目标语法的账目核对，不是跨方案实际计算预算配平。

## stage2_chengdu_e3c_pilot10_destination_corpus_terminal_seed42_attempt1

```bash
uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_task_corpus --city chengdu --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3c_pilot10_prefix80_encoding_seed42_attempt1 --task destination --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_chengdu_e3c_pilot10_destination_corpus_seed42_attempt1 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_chengdu_prefix80_full_matching_seed42_attempt1 --labels /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_destination/stage2_chengdu_full_destination_labels_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3c_pilot10_destination_corpus_terminal_seed42_attempt1.json
```

{"status": "passed", "git_revision": "89ae8114d2362eff7839df1babdab3780efaedfe", "started_utc": "2026-11-14T11:20:00.146377+00:00", "finished_utc": "2026-11-14T11:31:22.421125+00:00", "elapsed_seconds": 682.2751724179834, "selected_train_rows": null}

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3c_pilot10_destination_corpus_terminal_seed42_attempt1.json`；manifestSHA `9f54a729fdc7a17a68a12e145bfe18987a17b5a3c756b979d96d8f096f69c32f`；exit0 receiptSHA `b4677a50184cfa24570eb4be238831ab583587d88a6a1797f80e147c42d16dde`。实际进程启动观察、父进程/cwd/start_ticks及最终无argv、全部来源摘要/统计详见同名JSON。

## stage2_chengdu_e3c_pilot10_destination_sft_cpu_preflight_seed42_attempt1

```bash
uv run --frozen python -m htp_reproduction.stage2_pilot10_sft_run --city chengdu --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3c_pilot10_prefix80_encoding_seed42_attempt1 --task destination --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_chengdu_e3c_pilot10_destination_corpus_seed42_attempt1 --mode preflight --verification /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3c_pilot10_destination_corpus_terminal_seed42_attempt1.json --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_chengdu_prefix80_full_matching_seed42_attempt1 --labels /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_destination/stage2_chengdu_full_destination_labels_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3c_pilot10_destination_sft_cpu_preflight_seed42_attempt1
```

{"status": "completed", "git_revision": "87fd9855ff98ae3af7199ef3059fb5f4c3fea815", "started_utc": "2026-11-14T11:31:47.189997+00:00", "finished_utc": "2026-11-14T11:35:37.257817+00:00", "elapsed_seconds": 230.0710956081748, "selected_train_rows": 51653}

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3c_pilot10_destination_sft_cpu_preflight_seed42_attempt1/run.json`；manifestSHA `00ff3ee295f5d3a0494be7700ad4a9beb62d49afc6fb879fa2c0362e4a9d9607`；exit0 receiptSHA `be0ebd73d5a153656dc19b5f2e9977b0e9529471b8a7e47bb9650013bba1ba39`。实际进程启动观察、父进程/cwd/start_ticks及最终无argv、全部来源摘要/统计详见同名JSON。

## stage3_chengdu_e5_pilot10_train_cost_seed42_attempt1

```bash
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_cost --mode build --city chengdu --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --model /workspace/guozuyu/htp_models/Qwen3-1.7B --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_chengdu_e5_pilot10_train_cost_seed42_attempt1
```

{"status": "completed", "git_revision": "d4776f71269608588b572f35e380efbf342f5ce5", "started_utc": "2026-11-14T11:42:47.169806+00:00", "finished_utc": "2026-11-14T11:44:31.814244+00:00", "elapsed_seconds": 104.64443053677678, "selected_train_rows": 51653}

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_chengdu_e5_pilot10_train_cost_seed42_attempt1/run.json`；manifestSHA `9ae971a5074860d79c9a2e80c7cc6f14bd6df508a2db38c110bda4252009354d`；exit0 receiptSHA `fcf38e4bb3beb142c2fcf3e48428c459fb75633f93b2373d9c90a6baf3028b2f`。实际进程启动观察、父进程/cwd/start_ticks及最终无argv、全部来源摘要/统计详见同名JSON。

## stage3_chengdu_e5_pilot10_train_cost_terminal_seed42_attempt1

```bash
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_cost --mode verify --city chengdu --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --model /workspace/guozuyu/htp_models/Qwen3-1.7B --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_pilot10_train_cost_terminal_seed42_attempt1 --run /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_chengdu_e5_pilot10_train_cost_seed42_attempt1
```

{"status": "passed", "git_revision": "d4776f71269608588b572f35e380efbf342f5ce5", "started_utc": "2026-11-14T11:45:53.150695+00:00", "finished_utc": "2026-11-14T11:47:38.380862+00:00", "elapsed_seconds": 105.2301582545042, "selected_train_rows": 51653}

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_pilot10_train_cost_terminal_seed42_attempt1/run.json`；manifestSHA `5369797e406be86df21af821f59846503d8fc201dc2db436e37520eafd71cd9e`；exit0 receiptSHA `a7531a9d19f480b111f3f66807714eb1de9ef8ffec6b52dccb7e21b94a982f09`。实际进程启动观察、父进程/cwd/start_ticks及最终无argv、全部来源摘要/统计详见同名JSON。

## stage3_porto_e5_pilot10_train_cost_seed42_attempt1

```bash
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_cost --mode build --city porto --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --model /workspace/guozuyu/htp_models/Qwen3-1.7B --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_porto_e5_pilot10_train_cost_seed42_attempt1
```

{"status": "completed", "git_revision": "d4776f71269608588b572f35e380efbf342f5ce5", "started_utc": "2026-11-14T11:48:10.305182+00:00", "finished_utc": "2026-11-14T11:49:37.088872+00:00", "elapsed_seconds": 86.78368060663342, "selected_train_rows": 51377}

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_porto_e5_pilot10_train_cost_seed42_attempt1/run.json`；manifestSHA `37c90e30bf5c14ed872b7fc9ab60bf577abb71ba6df545d90d47c286805df815`；exit0 receiptSHA `e0a9ee451898044996f08899f25c3ec1b0aa13ec7f98d74cce1959c86080d2ba`。实际进程启动观察、父进程/cwd/start_ticks及最终无argv、全部来源摘要/统计详见同名JSON。

## stage3_porto_e5_pilot10_train_cost_terminal_seed42_attempt1

```bash
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_cost --mode verify --city porto --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --model /workspace/guozuyu/htp_models/Qwen3-1.7B --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_porto_e5_pilot10_train_cost_terminal_seed42_attempt1 --run /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_porto_e5_pilot10_train_cost_seed42_attempt1
```

{"status": "passed", "git_revision": "d4776f71269608588b572f35e380efbf342f5ce5", "started_utc": "2026-11-14T11:50:51.696327+00:00", "finished_utc": "2026-11-14T11:52:22.063446+00:00", "elapsed_seconds": 90.36711894348264, "selected_train_rows": 51377}

输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_porto_e5_pilot10_train_cost_terminal_seed42_attempt1/run.json`；manifestSHA `4053ae2887ce2c4d153febe9fb9facd8742ec0070887ce179733e4f0e473721e`；exit0 receiptSHA `b4a491394b821bde5ace56de72923b0e0328e9875c3773cb91bdb70c33dc6c5c`。实际进程启动观察、父进程/cwd/start_ticks及最终无argv、全部来源摘要/统计详见同名JSON。

未新增自动队列。四次显式单workerCPU派发均来自先提交登记、共享slot、零历史输出，逐次前项completed/passed+exit0+argv消失才放行；原14/70/89源码pin保持一致。无1.7B工程/SFT/VAL raw/GPS质量。
