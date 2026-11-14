# 2026-11-14 19:25+08 destination任务语料完成与独立终态启动

<date start="2026-11-14" start-time="19:25" time-zone="Asia/Shanghai" /> 真实10%数据交接：Chengdu destination任务语料完成571.043774秒并退出，固定TRAIN51653/VAL2605、54分片SHA另实核，TRAIN42失败prefix全部保留。目标均road+EOS两token；TRAIN/VAL context最大665/666，无截断、actual_budget_matched=false。原CPU恢复队列10launch/9成功receipt，已自动启动独立任务终态uv1742893/python1742896，Git89ae811；全54258行text/token/监督边界/ID/统计及来源核验中，尚无passed。三既有队列接管，不手动派发或重试。

Porto E3-c46/100epoch、1215updates，epoch46SHA b0d653c517e5d233651278e869fff319f13f664521638b889f6e8d95e7945ae6通过（SHAonly，未tensor重载/resume）；tokenizer/CPU/downstream2/10/0launch，14/70/89pin一致，0/8GPU空闲。没有真实SFT训练/VAL raw/LLM/GPS质量或正式结论，TEST封存。E5 10%成本及其余阶段三四适配仍待安全推进。

<mention url="https://app.notion.com/p/418c24a261be8174ad36cf9d0dbfc946">destination语料完成</mention> · <mention url="https://app.notion.com/p/418c24a261be81009cbde77ad83555e5">destination独立终态运行</mention>

## 可复现方法与12项差异

| 项目 | 本次独立终态方法 | 相对旧全量来源 |
| --- | --- | --- |
| 样本单元 | 固定10%整trip TRAIN51653/VAL2605，seed42共享ID | 人口变化 |
| 视图/对齐 | 先抽trip再prefix80；来自自己的重新forward编码，canonical ID1024+尾 | 不裁native codes |
| 输入/单位 | 提示只含独立prefix input_text；Prompt完成后才加载当前split标签traj_ids/road_ids | 不反序列化终点坐标、不读TEST/全TRAIN class support |
| encoder/downsampling | 不重新执行encoder；认证自己100epoch E3-c来源及prefix编码/完成receipt | 参数来源10% |
| token支持 | road occurrence四层tuple与fixed log duration，empty保留；失败提示match_failed | 不未来补全 |
| quantizer | 32/64/128/256×64冻结来源 | 不执行新RQ |
| decoder/GPS | 未执行decoder/GPS重建 | 不适用 |
| 初始化/冻结 | 原Qwen3-1.7B tokenizer与共享词表，原子ID语义；不加载LLM权重 | 无训练 |
| 重建/VQ loss | 无loss/optimizer/update | 不适用 |
| 新loss/权重 | 无；未来SFT只监督road+EOS两个token，prefix mask=-100 | 非实际训练 |
| 参数/布局 | CPU1空CUDA，canonical1024行Parquet+完整尾；无截断；42失败prefix继续保留真road标签 | 完整10%分母 |
| 核验/指标 | 文本/token长度、监督边界、状态/完整ID与全部来源/输出SHA；完成后另须独立文本终态 | 原Qwen tokenizer逐行重建prompt/answer/完整token ID/边界/统计；尚运行，无passed不直接SFT，非预测质量 |

源语料构建方法与此前记录保持一致，区别只有本次只消费已完成的数据并逐行用原tokenizer重建；架构、量化器、训练目标未新增变化。



## stage2_chengdu_e3c_pilot10_destination_corpus_seed42_attempt1

```bash
uv run --frozen python -m htp_reproduction.stage2_pilot10_task_corpus --city chengdu --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3c_pilot10_prefix80_encoding_seed42_attempt1 --task destination --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_chengdu_prefix80_full_matching_seed42_attempt1 --labels /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_destination/stage2_chengdu_full_destination_labels_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_chengdu_e3c_pilot10_destination_corpus_seed42_attempt1
```

{"path": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_chengdu_e3c_pilot10_destination_corpus_seed42_attempt1/run.json", "manifest_sha256": "31ed6bfafd3eb8e43a40aed30b13cc5642bf7d525adb31636d07ddd6eeeadbcd", "source_code_pins_verified": 41}

{"status": "completed", "git_revision": "847738805eea731d605408465d98d79082f81e7d", "started_utc": "2026-11-14T11:09:59.582933+00:00", "finished_utc": "2026-11-14T11:19:30.626151+00:00", "elapsed_seconds": 571.0437738504261, "counts": {"train": 51653, "validation": 2605}}


## stage2_chengdu_e3c_pilot10_destination_corpus_terminal_seed42_attempt1

```bash
uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_task_corpus --city chengdu --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3c_pilot10_prefix80_encoding_seed42_attempt1 --task destination --corpus /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_chengdu_e3c_pilot10_destination_corpus_seed42_attempt1 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_chengdu_prefix80_full_matching_seed42_attempt1 --labels /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_destination/stage2_chengdu_full_destination_labels_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3c_pilot10_destination_corpus_terminal_seed42_attempt1.json
```

{"path": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3c_pilot10_destination_corpus_terminal_seed42_attempt1.json", "manifest_sha256": "da95588456f5e61232c3668f86e7b15f498267919a4dc188a7a24fde58b60987", "source_code_pins_verified": 43}

{"status": "running", "git_revision": "89ae8114d2362eff7839df1babdab3780efaedfe", "started_utc": "2026-11-14T11:20:00.146377+00:00", "finished_utc": null, "elapsed_seconds": null, "counts": null}

完成语料runSHA 31ed6bfafd3eb8e43a40aed30b13cc5642bf7d525adb31636d07ddd6eeeadbcd；exit0 receiptSHA a199ffe0d6d81eef1453f82822e8245548400a89f42606697200948ebd3e9618。实际argv/cwd/父进程/start_ticks、源码pin与每片SHA见同名JSON。独立终态running manifest SHA仅快照，非最终终态SHA。
