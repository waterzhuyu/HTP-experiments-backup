# 10% prefix80编码完成与destination语料交接

## 10% prefix80完成、独立消费通过与destination交接
<date start="2026-11-14" start-time="19:10" time-zone="Asia/Shanghai" />
Chengdu E3-c prefix80编码1803.355829秒真实完成并退出；固定TRAIN51653/VAL2605共54258行，26/2共28分片SHA另实核，尾453/557。TRAIN51611成功+42 unmatched_disconnected、VAL2605成功/0失败，全部保留；RQ tuples863176/43206、原前缀点2356595/117750。run SHA34b3ed9576e0632e5d48e10752eb35cad9a834448db852da7ae40ce5d569ba46；producer315d8a0。

<mention url="https://app.notion.com/p/418c24a261be81f1abdec0073f7f4a6b">prefix80编码独立消费</mention>413.712991秒passed，真实worker退出与exit0 receipt一致；terminal SHA7ed571db0a5b085baa7347b74d1141ef0a295ba92ecc00e1fed53ec7f6f75bab。核对全部ID/原GPS指纹/点数/route/时间/语法/失败和账目，不独立重跑encoder/RQ或FMM，非LLM/GPS质量。

原CPU recovery attempt2已自动启动<mention url="https://app.notion.com/p/418c24a261be8174ad36cf9d0dbfc946">destination任务语料</mention>：19:09:59，uv1732915/python1732918、父1578424/1732915，cwdROOT、空CUDA、CPU1、running JSON实核。生产847738805eea731d605408465d98d79082f81e7d，固定同一10%人口；prefix提示构造完成后才加载独立road标签，不读端点坐标/全TRAIN class support；road+EOS两监督token，42失败prefix保留。任务尚未完成，更未经过自己的独立文本终态，不直接SFT。

19:10+08 Porto E3-c41/100epoch、1080updates，epoch41 checkpoint SHA4c4373d2477518f1b32b3a2f32b7903564867f5941b39780bead25edbaf610e0通过（SHAonly，无tensor重载/resume），0/8GPU空闲。既有三队列launch2/9/0、CPU8成功receipt，14/70/89源码pin一致；无新队列/源码改动/人工重复派发。看板分页18组+39运行=57唯一ID；32完成/4失败/1政策取消/2运行。所有方法、12项差异、命令/配置/来源/SHA/局限见关联卡及reports/stage234_pilot10_prefix_transition_20261114_1910.json/md。

SFT CPU预检已完成但无GPU工程/两轮SFT、VAL raw或LLM/GPS质量，TEST封存。继续原调度；E5已有10%成本组件尚未生产调度，其他阶段三四10%来源、阶段二选择/实际token公平预算/数值gate仍待推进。

## 独立消费12项方法

| 项目 | 本次具体方法 | 相对旧全量来源 |
| --- | --- | --- |
| 样本单元 | 同城seed42固定10% TRAIN51653/VAL2605，共54258 ID | 人口变化 |
| 视图/对齐 | 先选trip，再原索引[0:floor(4N/5)]；独立prefix匹配；全ID与原GPS指纹逐行重建 | 无插值/未来补点 |
| 输入/单位 | 原经纬度degree、秒、prefix route/occurrence；重建fingerprint/点数/时间/失败 | 不读full route/终点标签 |
| encoder/downsampling | 认证自己的100epoch E3-c，核source Git/SHA；本消费不重跑encoder | 参数来源10% |
| token支持 | road occurrence完整tuple，empty保留；incoming interval秒固定log dur0..15 | 开放尾块已由writer重新编码 |
| quantizer | 四层32/64/128/256×64；逐code范围/语法及hit直方图分母重算 | 不独立RQ数值重放 |
| decoder/GPS | 不执行decoder/GPS重建 | 无质量 |
| 初始化/冻结 | 认证CPU冻结FP32来源，未加载Qwen/训练optimizer | 不warmstart |
| 重建/VQ loss | 无 | 不适用 |
| 新loss/权重 | 无 | 不适用 |
| 参数/分片 | CPU1空CUDA；26/2个2048+尾分片，尾453/557；42 TRAIN失败保留，VAL0 | 不丢失败或尾片 |
| 核验/指标 | 完整来源/producer Git/SHA/ID/support/文本语法/统计及分母；passed+exit0且argv退出 | 工程终态，不证明独立encoder数值重放/科学结论 |

## destination语料12项方法

| 项目 | 本次具体方法 | 相对旧全量来源 |
| --- | --- | --- |
| 样本单元 | 固定10%整trip TRAIN51653/VAL2605，seed42共享ID | 人口变化 |
| 视图/对齐 | 先抽trip再prefix80；来自自己的重新forward编码，canonical ID1024+尾 | 不裁native codes |
| 输入/单位 | 提示只含独立prefix input_text；Prompt完成后才加载当前split标签traj_ids/road_ids | 不反序列化终点坐标、不读TEST/全TRAIN class support |
| encoder/downsampling | 本工序不执行；消费自己100epoch E3-c的prefix编码与passed终态 | 参数来源10% |
| token支持 | road occurrence四层tuple与fixed log duration，empty保留；失败提示match_failed | 不未来补全 |
| quantizer | 32/64/128/256×64冻结来源 | 不执行新RQ |
| decoder/GPS | 未执行decoder/GPS重建 | 不适用 |
| 初始化/冻结 | 原Qwen3-1.7B tokenizer与共享词表，原子ID语义；不加载LLM权重 | 无训练 |
| 重建/VQ loss | 无loss/optimizer/update | 不适用 |
| 新loss/权重 | 无；未来SFT只监督road+EOS两个token，prefix mask=-100 | 非实际训练 |
| 参数/布局 | CPU1空CUDA，canonical1024行Parquet+完整尾；无截断；42失败prefix继续保留真road标签 | 完整10%分母 |
| 核验/指标 | 文本/token长度、监督边界、状态/完整ID与全部来源/输出SHA；完成后另须独立文本终态 | 尚运行，不能直接SFT，不是目的地预测质量 |



## stage2_chengdu_e3c_pilot10_prefix80_encoding_seed42_attempt1

```bash
uv run --frozen python -m htp_reproduction.stage2_pilot10_encode_run --city chengdu --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --view prefix80 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_chengdu_prefix80_full_matching_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3c_pilot10_prefix80_encoding_seed42_attempt1
```

{"path": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3c_pilot10_prefix80_encoding_seed42_attempt1/run.json", "manifest_sha256": "34b3ed9576e0632e5d48e10752eb35cad9a834448db852da7ae40ce5d569ba46", "source_code_pins_verified": 34}

{"status": "completed", "git_revision": "315d8a0c5ea88871c8c3ac7c1dc545608a3be1f0", "started_utc": "2026-11-14T10:31:42.445666+00:00", "finished_utc": "2026-11-14T11:01:45.800942+00:00", "elapsed_seconds": 1803.3558293227106, "counts": {"train": 51653, "validation": 2605}}


## stage2_chengdu_e3c_pilot10_prefix80_encoding_terminal_seed42_attempt1

```bash
uv run --frozen python -m htp_reproduction.stage2_pilot10_encoded_source --city chengdu --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --view prefix80 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3c_pilot10_prefix80_encoding_seed42_attempt1 --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_chengdu_prefix80_full_matching_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3c_pilot10_prefix80_encoding_terminal_seed42_attempt1.json
```

{"path": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3c_pilot10_prefix80_encoding_terminal_seed42_attempt1.json", "manifest_sha256": "7ed571db0a5b085baa7347b74d1141ef0a295ba92ecc00e1fed53ec7f6f75bab", "source_code_pins_verified": 35}

{"status": "passed", "git_revision": "847738805eea731d605408465d98d79082f81e7d", "started_utc": "2026-11-14T11:02:20.745245+00:00", "finished_utc": "2026-11-14T11:09:14.455262+00:00", "elapsed_seconds": 413.7129907384515, "counts": {"train": 51653, "validation": 2605}}


## stage2_chengdu_e3c_pilot10_destination_corpus_seed42_attempt1

```bash
uv run --frozen python -m htp_reproduction.stage2_pilot10_task_corpus --city chengdu --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3c_pilot10_prefix80_encoding_seed42_attempt1 --task destination --matching /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_prefix/stage2_chengdu_prefix80_full_matching_seed42_attempt1 --labels /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_destination/stage2_chengdu_full_destination_labels_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_chengdu_e3c_pilot10_destination_corpus_seed42_attempt1
```

{"path": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_tasks/stage2_chengdu_e3c_pilot10_destination_corpus_seed42_attempt1/run.json", "manifest_sha256": "23b7b833b3f88089e95be200353623a869e205376abee9d28cccf3c799473008", "source_code_pins_verified": 41}

{"status": "running", "git_revision": "847738805eea731d605408465d98d79082f81e7d", "started_utc": "2026-11-14T11:09:59.582933+00:00", "finished_utc": null, "elapsed_seconds": null, "counts": null}

实际完整argv/cwd/父进程/start_ticks、receipt与源码pin详见同名JSON；不存在新worker代码或新queue。独立消费与数据语料是工程/数据产物，不是目的地预测质量。
