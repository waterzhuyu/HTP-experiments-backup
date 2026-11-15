# 2026-11-15 14:07 CPU88 independent recovery and first new task

2026-11-15 14:07+08 CPU88独立恢复已实际接管：实现de45615ab455b4618a12bce9448432602911b5e1；明确review/producer Git 3bb747200a0d9d0f8d4add8b5c2f7f3431ef13b9。新queue_stage3_e5_pilot10_cpu_20261115_attempt2于14:04:51+08启动，真实uv2853956/python2853959、ROOTcwd/完整argv/父/start_ticks已核，96源码/config运行pin。旧attempt1仍stopped_requires_review、3launch/2receipt并退出；旧控制器、计划、worker与缺失第三receipt状态未改。

新入口逐种从实际执行entry计算34/45/46/55/57/63完整源码，精确字典认证；不是子集放宽。旧23机械文件SHA不变，前三工序共同316来源文件只读重hash、current+producerGit和真实exit0通过，未加载PT/构建模型/forward/optimizer或重跑consumer。新独立adoption凭据SHA3921ebbdfeac98d28c38149d4f1b6128f475b1b3f1df44b5d11fe4135596933a，位于新controller/reviewed_existing_worker_adoption.json；旧第三completion_receipt继续不存在。两个原成功receipt+一个独立adoption可供新队列依赖验收，其余85ID未改。

14:06:56+08快照：新controller1launch/0新receipt、3已有工序已接纳，已自动启动Chengdu road_only 10% given_route语料，uv2854833/python2854836，14:05:24.700323+08开始，status running。55源码current/producerGit相同，ROOTcwd/实际--output/父/startticks、空CUDA与线程1核验；没有完成receipt或逐行task终态，不提前SFT。八个E5模型均100epoch/2600updates完成并真实exit0；8GPU此快照均1MiB0%。CPUslot由语料worker持有，activation原review未执行，不能争抢现有队列已拥有的CPU工序。

141项相关测试89.78秒全部通过，3条既有Transformer优化提示，CLIhelp通过；新增39项是真实临时Git/字节SHA/proc/pipe/flock/接纳与停止测试，城市/100epoch/模型证据为明确合成fixture。回归含三合成trip随机原架构CPU RQ+真实Qwen tokenizer，不代表生产1.7B/CUDA质量。新恢复controller/测试/接纳凭据不新增实验卡，仅实际新语料工序新增1卡。新失败/未知历史/来源变化仍立即停，不自动重试，不重启旧队列。

原SFT工程失败、numerical rootcause/release/SFT仍false；没有完整两轮SFT/VALraw/LLM/GPS质量，TEST封存。gap60仍未登记派发。原CPU66完成退出；已完成diagnostic/microtrace/保存边界CPU分析/CPUcheckpoint审计不重跑。

| 项目 | 本次语料构建具体方法 |
|---|---|
| 样本单位/划分 | seed42先从冻结TRAIN/VAL内部固定整trip抽10%，Ch TRAIN51653/VAL2605、原用户隔离；同城所有实验共享IDs，TEST封存。 |
| 视图与对齐 | given_route用自己的full_native原点完整视图，canonical ID排列；不缩GPS点数；1024行分片+尾，失败保留。 |
| 输入及单位 | 只读旧公开route desc构造prompt，不读旧answer；目标取own10%认证编码。原encoder输入MBR归一化lonlat/长度，秒时间仅语法，dxy仅decoder训练目标。 |
| Encoder | own100epoch10%E3-c探索架构，三stride2/块attention；本task不再执行encoder，认证来源可能CPU加载模型。 |
| Token支持 | road_only每非空road occurrence一个64维RQ tuple，公开road/stride/n/dur语法保持，实际每条长度由编码决定。 |
| RQ码本 | 4层32/64/128/256，原编码值及语法不改；本task无RQ forward。 |
| Decoder/GPS | 只构建text/token/answer边界，未执行GPS解码或1.7B生成。 |
| 初始化/冻结 | tokenizer模型freshseed42/no旧E3或full warmstart；原Node2Vec road embedding训练可更新；本task不训练模型。 |
| Loss/权重 | 不计算训练loss或optimizer update；未来SFT gate未释放。 |
| 同时变更 | 新恢复只接纳已有passed编码终态；实际task使用原62ce97c4入口与55源码闭包，命令/架构/目标/人口未改。 |
| 执行配置 | CPU1、空CUDA、OMP/MKL/OPENBLAS/RAYON1；原Qwen3-1.7B tokenizer，完整answer+EOS边界，无截断；不是1.7B权重训练。 |
| 验收/局限 | 整人口完成、实际exit0/queue receipt后，再独立重建全部54258行text/token/ID/边界/统计；目前running，无质量或公平实际tokencompute结论。 |

```sh
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_task_corpus --city chengdu --layout road_only --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage3_chengdu_e5_road_only_pilot10_tokenizer_seed42_attempt1 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --cost-run /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5/stage3_chengdu_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_pilot10_train_cost_terminal_seed42_attempt1 --model-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_road_only_pilot10_tokenizer_terminal_seed42_attempt1 --encoded /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5_encoded/stage3_chengdu_e5_road_only_pilot10_full_native_encoding_seed42_attempt1 --task given_route --encoded-terminal /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage3_chengdu_e5_road_only_pilot10_full_native_encoding_terminal_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage3_e5_tasks/stage3_chengdu_e5_road_only_pilot10_given_route_corpus_seed42_attempt1
```

New worker page: https://app.notion.com/p/419c24a261be816580a8eb5ab54eb622?pvs=204
