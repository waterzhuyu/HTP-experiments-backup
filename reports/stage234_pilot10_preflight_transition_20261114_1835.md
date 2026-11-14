# Chengdu E3-c 10%任务终态、CPU预检和prefix80交接

## 10%实际交接与E5来源组件更新
<date start="2026-11-14" start-time="18:35" time-zone="Asia/Shanghai" />
Chengdu E3-c given_route任务语料独立终态已passed600.363028秒并退出（54258行text/token/ID/边界完整重建，terminal SHA b35fc3a55e822777f0076bc51786b6d552494249255ada746937dd11c91e310c）。随后<mention url="https://app.notion.com/p/418c24a261be819b8d34df452f1b75d2">SFT CPU预检</mention>真实完成198.313753秒：102个分片边界、两轮完整51653 ID排列、尾5；每轮监督8221960、两轮16443920，未来1616更新，尚无1.7B forward/优化器训练。

原CPU recovery队列现7launch/6成功receipt，已于18:31自动启动<mention url="https://app.notion.com/p/418c24a261be8138b0d7de79c802e87a">prefix80真实编码</mention>，uv1703242/python1703245、cwd/父进程/空CUDA/running JSON实核。仅固定TRAIN51653/VAL2605，先选trip再构造前floor(4N/5)观测视图；自己的100epoch10%模型重新forward开放尾块，独立匹配SHA复用，失败保留。三个既有队列接管，禁止重复/重试。

18:32+08 Porto E3-c仍真实训练（最新checkpoint epoch28 SHA5e7d2105a319f040ab29e80dd78698f9267f5984abc370b90ed27ff95839a4e9通过，仅SHA无tensor重载/resume）。0/8GPU空闲，tokenizer2launch/downstream0launch；14/70/89源码pin一致。CPU状态保留的“Commit changes…”为新模块提交前等待信息，提交315d8a0后已自动新派发，并非失败。

<mention url="https://app.notion.com/p/417c24a261be81e9b1caf54481cf0df4">E5切分</mention>新增独立固定10% TRAIN来源、六布局目标成本与原输入重放组件，Git315d8a0c5ea88871c8c3ac7c1dc545608a3be1f0，75测试18.08秒通过、6既有提示、CLIhelp通过。没有生产E5成本运行/模型训练或新队列/组件实验卡；真实Qwen tokenizer与NPZ/flock/Git测试的合成/替代边界已完整记录。旧全TRAIN成本不冒充pilot10。

方法与12项差异、命令/配置/来源/输出/SHA/局限见关联卡与 docs/stage3_e5_pilot10_cost_protocol.md；新小报告 reports/stage234_pilot10_preflight_transition_20261114_1835.json/md、reports/stage3_e5_pilot10_cost_component.json/md。固定10%/seed42、无TEST/full政策不变；仍无真实SFT/VAL raw/LLM/GPS质量或阶段二赢家，目标长度不代表实际token/算力公平预算已满足。继续现有调度，E5及其余阶段三/四10%训练来源、阶段二选择/实际预算/数值gate待做。

## SFT CPU预检方法

| 项目 | 本次方法 | 相对旧全量来源 |
| --- | --- | --- |
| 样本单元 | 固定seed42整trip TRAIN51653/VAL2605；预检只用TRAIN | 10%人口 |
| 视图与对齐 | full_native全部原点；canonical ID到物理51片映射，首尾和102个边界位 | 不截断/不缩点 |
| 输入/单位 | 公共route/起始时间/时长秒/cadence prompt和自身codes的token IDs；prefix/pad mask=-100 | 无旧answer |
| encoder | 仅认证自身100epoch E3-c CPU权重，不新forward编码 | 来源10% |
| token支持 | road occurrence四层tuple+固定log dur，empty保留 | 不变 |
| quantizer | 32/64/128/256×64冻结来源 | 参数来源变 |
| decoder/GPS | 不执行 | 不适用，无质量 |
| 初始化/冻结 | 只重建Qwen tokenizer、hash 1.7B文件；没有加载1.7B权重/adapter | 未来工程/SFT独立seed42 |
| 重建/VQ loss | 无loss/optimizer/update | 不适用 |
| 新loss/权重 | 本预检无；未来answer+EOS CE按整个update真实监督token归一化 | 不适用 |
| 参数/排列 | CPU1空CUDA；两轮seed42+epoch完整randperm，每轮808组、尾5；最长context64与target64预选 | 两轮1616只是未来训练更新预算 |
| 指标/标准 | 全来源/词表/Git/SHA、102边界collator、完整ID排列；每轮监督8221960、两轮16443920；context18665314/轮 | actual_budget_matched=false，无padding/算力等价证明 |

## prefix80编码方法

| 项目 | 本次方法 | 相对全量来源 |
| --- | --- | --- |
| 样本单元 | 固定10% TRAIN51653/VAL2605整trip ID，seed42 | 先抽整trip |
| 视图/对齐 | 原索引[0:floor(4N/5)]；不插值；独立旧prefix匹配与原GPS指纹逐行核对 | 与native分开重新编码，开放尾块不裁codes |
| 输入/单位 | 前缀原经纬度FP32按原MBR归一化，有效长度与road块ID；时间秒仅support | selected TRAIN归一化认证 |
| encoder | 自身100epoch E3-c Stage2BlockRQVAE，全序列上下文/块汇聚 | 同架构10%参数 |
| token支持 | 每非空road occurrence一个tuple，empty保留；incoming interval累积时长固定expm1(linspace(0,log1p(3600),17))分桶 | 无未来点/时长补偿 |
| quantizer | RQ4层32/64/128/256×64，完整tuple；每forward恢复codebook_hit | 冻结自身10%模型 |
| decoder/GPS | 不执行decoder/GPS重建 | 无质量 |
| 初始化/冻结 | 模型eval全部冻结，CPU1 FP32 batch1，无autocast/Qwen | 不warmstart或训练 |
| 重建/VQ loss | 不计算，无optimizer/update | 不适用 |
| 新loss/权重 | 无 | 不适用 |
| 参数/分片 | canonical 2048+尾；失败匹配保留原ID/fingerprint/状态与null codes，工程异常失败停派发 | 原匹配可带SHA复用，无TEST分片消费 |
| 核验/指标 | writer全部行/SHA/tuple/hit统计；完成后另需现队列独立消费核验 | 当前尚未完成，非独立RQ数值重放/LLM质量 |



## stage2_chengdu_e3c_pilot10_given_route_corpus_terminal_seed42_attempt1

{"id": "stage2_chengdu_e3c_pilot10_given_route_corpus_terminal_seed42_attempt1", "path": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3c_pilot10_given_route_corpus_terminal_seed42_attempt1.json", "manifest_sha256": "b35fc3a55e822777f0076bc51786b6d552494249255ada746937dd11c91e310c", "source_code_pins_verified": 43}

```bash
uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_task_corpus --city chengdu --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3c_pilot10_full_native_encoding_seed42_attempt1 --task given_route --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_chengdu_e3c_pilot10_given_route_corpus_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3c_pilot10_given_route_corpus_terminal_seed42_attempt1.json
```

{"status": "passed", "git_revision": "e132b232898b20323ff41289bf8d25e66ad31991", "started_utc": "2026-11-14T10:14:01.166224+00:00", "finished_utc": "2026-11-14T10:24:01.528849+00:00", "elapsed_seconds": 600.3630279898643, "config": null, "budget": null, "training_token_accounting": null}


## stage2_chengdu_e3c_pilot10_given_route_sft_cpu_preflight_seed42_attempt1

{"id": "stage2_chengdu_e3c_pilot10_given_route_sft_cpu_preflight_seed42_attempt1", "path": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3c_pilot10_given_route_sft_cpu_preflight_seed42_attempt1/run.json", "manifest_sha256": "00576c834801ff637bae42be43b058aaeb32aba55ebbb064f0ee7dd398f3d740", "source_code_pins_verified": 48}

```bash
uv run --frozen python -m htp_reproduction.stage2_pilot10_sft_run --city chengdu --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3c_pilot10_full_native_encoding_seed42_attempt1 --task given_route --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_chengdu_e3c_pilot10_given_route_corpus_seed42_attempt1 --mode preflight --verification /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3c_pilot10_given_route_corpus_terminal_seed42_attempt1.json --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3c_pilot10_given_route_sft_cpu_preflight_seed42_attempt1
```

{"status": "completed", "git_revision": "c4192af81cd660da8eac9c2b7c93cd094e4cfbc2", "started_utc": "2026-11-14T10:24:37.951681+00:00", "finished_utc": "2026-11-14T10:27:56.262168+00:00", "elapsed_seconds": 198.31375320628285, "config": {"seed": 42, "epochs": 2, "microbatch": 2, "effective_batch": 64, "gradient_accumulation": 32, "learning_rate": 0.0005, "weight_decay": 0.0001, "betas": [0.9, 0.999], "eps": 1e-08, "max_grad_norm": 1.0, "warmup_ratio": 0.05, "scheduler": "linear", "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], "base_dtype": "bfloat16", "trainable_dtype": "float32", "gradient_checkpointing": "nonreentrant", "resize_mean_resizing": true, "loss": "sum answer+EOS cross entropy / actual supervised tokens across one update", "shuffle": "torch CPU randperm seed42+zero-based epoch; retain incomplete last update"}, "budget": {"samples": 51653, "epochs": 2, "updates_per_epoch": 808, "total_updates": 1616, "final_update_samples": 5, "full_samples_over_training": 103306}, "training_token_accounting": {"rows": 51653, "selected_train_only": true, "all_lengths_from_passed_text_token_terminal": true, "per_epoch_supervised_tokens": 8221960, "two_epoch_supervised_tokens": 16443920, "per_epoch_unpadded_context_tokens": 18665314, "actual_budget_matched": false, "limitation": "Own selected population token ledger; no full-TRAIN cost reuse or cross-method compute equivalence. Actual padding/runtime measured by training/inference separately."}}


## stage2_chengdu_e3c_pilot10_prefix80_encoding_seed42_attempt1

{"id": "stage2_chengdu_e3c_pilot10_prefix80_encoding_seed42_attempt1", "path": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3c_pilot10_prefix80_encoding_seed42_attempt1/run.json", "manifest_sha256": "5c0978c6853d0e078207af6096c530459dcaac585996fca87389ee9f41c404b7", "source_code_pins_verified": 34}

```bash
uv run --frozen python -m htp_reproduction.stage2_pilot10_encode_run --city chengdu --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --view prefix80 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_chengdu_prefix80_full_matching_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3c_pilot10_prefix80_encoding_seed42_attempt1
```

{"status": "running", "git_revision": "315d8a0c5ea88871c8c3ac7c1dc545608a3be1f0", "started_utc": "2026-11-14T10:31:42.445666+00:00", "finished_utc": null, "elapsed_seconds": null, "config": null, "budget": null, "training_token_accounting": null}

完整来源、实际argv/cwd/父进程/start_ticks、receipt与精确SHA见同名JSON。所有历史输出保留，未手动派发或重试；本次源组件不修改原训练/编码/任务/SFT worker。
