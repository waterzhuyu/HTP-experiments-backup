# E5 10% SFT reader 与 CPU 预检组件

实现 `6026d052098bf40eced3c82b6d5ff122a5b545ef`；147相关测试116.51秒通过/3既有Transformer提示、CLI帮助通过；63源码闭包。新增2模块+测试+协议，未改任何已有pin。没有生产预检/SFT/VAL、新ID/queue/运行卡。原SFT数值gate仍false。

最新完整监控 2026-11-15T00:26:28.665935+00:00：8 E5训练真实running，GPU0–7预留，无空闲；各自30源码current/producerGit和最新checkpoint SHA核验。CPU66完成退出，tokenizercontroller正常退出6launch，原SFT下游失败退出1/0。旧retired checker SHA不同不当新故障。

| 城市/布局 | epoch | update | GPU |
|---|---:|---:|---:|
|chengdu/road_only|23|615|0|
|porto/road_only|21|565|1|
|chengdu/rule_gap0s|16|430|2|
|porto/rule_gap0s|17|445|3|
|chengdu/rule_gap15s|12|315|4|
|porto/rule_gap15s|12|312|5|
|chengdu/rule_gap30s|6|175|6|
|porto/rule_gap30s|5|150|7|

以上checkpoint仅SHA，不是tensor重载/resume。看板18组115运行=133唯一ID，分页100+15和18，has_more=false；101完成/5失败/1政策取消/8运行，工程105/pilot10运行92。原方案/执行页/E5组已同步，组件不新增卡。

# E5 pilot10 SFT 数据与 CPU 预检

本组件只提供独立的 `VerifiedE5Pilot10TaskDataset` 和 `stage3_e5_pilot10_sft_preflight`。它不提供工程训练、两轮 SFT、SFT 模型终态或 VAL 推理入口。八项 E5 tokenizer 训练正在独立运行；必须各自真实完成 100 epoch、退出并通过已有模型、编码、任务终态，才能使用本入口。已有 SFT 回放数值门槛未通过，`sft_release_allowed=false`、`training_dispatch_allowed=false`；测试不构成生产准入。

## 来源与方法差异（12项）

| 项 | 可复现定义与与既有流程关系 |
|---|---|
| 1 样本与隔离 | 冻结 TRAIN/VAL 内 seed42 抽 floor(N/10) 整 trip，Chengdu 51653/2605，Porto 51377/2422；全方法共享同城 canonical ID。只减少 trip 数，保留原点和失败；TEST 封存。预检只索引 TRAIN，VAL 仅来源/终态认证。 |
| 2 视图与对齐 | given_route 消费 own full_native；destination 消费同 trip 原点 [0:floor(4N/5)] prefix80。先抽 trip 后构建视图，前缀开放尾块由已有 E5 编码重算；本入口不重新构造或编码视图。 |
| 3 特征单位与切分 | 原 E5 encoder 输入 MBR 归一化 lon/lat 和长度；速度仅用于规则边界，dxy 仅 decoder 目标。road_only 或 gap0/15/30/60：incoming Haversine R6371008.8m、真实正 dt 秒，dt0 未知；每 road occurrence 从第三点起，两相邻已知 incoming 速度的停车状态 <=0.5m/s 改变或 abs 跳变 >=3m/s 触发 i 前候选；闭块>=2点且 t_i-t_start>=gap 接受，start=i，抑制不回填；road变化强制切、空块短尾保留。gap非重采样窗口。 |
| 4 Encoder/支持 | 各布局自己的原 E3-c 架构，只是探索固定架构，不是阶段二赢家。每非空规则块一64维 latent；布局同时影响 attention/latent 归属、decoder展开、RQ分母与容量micro划分。fixed8仅成本诊断，不接受为本入口布局。 |
| 5 Quantizer | 原4级 RQ 32/64/128/256码本、dim64，自己的100epoch10%训练模型；不复用其他布局/E3/full权重。预检的已有来源认证会CPU加载own RQ，非LLM forward或新RQ训练。 |
| 6 Decoder/GPS | 原 dxy 目标与选中TRAIN归一化；本组件不执行GPS解码/参考修复/评价，后续仍须独立own来源适配。 |
| 7 文本与监督 | given_route只消费公开route desc与own E5答案；destination先prefix prompt后独立road标签，失败prefix保留，目标road+EOS两token。已passed任务终态逐行重建原Qwen tokenizer的text/token/边界/ID/长度/统计；非RQ/FMM数值重放。Reader完整prompt屏蔽为-100，answer+EOS监督，无截断。 |
| 8 初始化/冻结 | 本预检不构建Qwen1.7B权重、不初始化LoRA/新增token、不更新参数。未来计划固定本地Qwen3-1.7B BF16 base冻结、FP32 LoRA/新增token可训练、seed42独立初始化，不能继承工程权重；该训练入口仍待适配。原RQ训练Node2Vec road embedding freeze=False可训练，预检不改变它。 |
| 9 损失 | 本入口不计算loss。记录原共享未来SFT协议：一个完整update的answer+EOS总CE / 实际监督token数；不新增loss或配权。CPU预检只计算每轮与两轮监督token账目、未padding context账目。 |
| 10 顺序与超参 | canonical ID后每轮seed42+epoch完整排列，计划TRAIN两轮、micro2/有效64，保留尾批；Ch每轮808组尾5、Po803组尾49，1616/1606仅未来更新预算。共享未来配置AdamW lr5e-4/wd1e-4/betas.9,.999/eps1e-8/clip1/5%warmup线性调度，LoRA r16 alpha32 dropout.05 q/k/v/o/gate/up/down，nonreentrant checkpoint，新增embedding mean resize；无实际optimizer。 |
| 11 来源与预检 | 显式city/layout/task/population/cost+cost终态/own100epoch RQ+CPU终态/编码+编码终态/任务+任务终态；拒绝live producer、错来源、旧full及current/producerGit SHA差异。canonical Arrow索引校验全TRAIN ID/长度；读取各物理分片两侧+首尾并collate；重放两轮索引排列与尾批；最长context64和最长target64仅选择/记hash，不执行工程更新。given_route逐ID比对own已认证10%成本NPZ的同布局目标长度；destination只验证2token，不用生成成本替代。 |
| 12 评价、公平与准入 | 输出只是工程预检证据，非oracle/LLM输出/VAL质量。target语法长度相等不含prompt/padding/真实运行计算，不是actual-token/compute公平；同epoch/step也非公平预算。actual_budget_matched/stage2_winner_verified/formal_hypothesis_result均false。原SFT replay失配未定位根因，不放宽原阈值或恢复旧queue。 |

## 命令与资源

在权威 ROOT 使用 frozen uv。下面是参数模板，尖括号需换成已经完成并独立认证的本布局路径；本次未登记或执行生产预检。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_sft_preflight \
  --city chengdu --layout road_only --task given_route \
  --tokenizer <own_100epoch_pilot10_run> --manifest <own_population_directory> \
  --cost-run <own_pilot10_cost_directory> --cost-terminal <passed_cost_directory> \
  --model-terminal <passed_own_model_directory> \
  --encoded <own_native_encoding_directory> --encoded-terminal <passed_encoding_directory> \
  --corpus <own_given_route_corpus_directory> --verification <passed_task_terminal_directory> \
  --output <new_independent_pilot10_preflight_directory>
```

`destination`改用own prefix编码和destination语料，并显式提供 `--matching` 与 `--labels`；given_route禁止这两个参数。全部参数禁缩写，只有CPU入口，没有mode/GPU/训练选项。强制空CUDA、OMP/MKL/OPENBLAS=1及torch线程1，共享CPUslot flock，revision要求Git clean；exclusive输出目录禁止覆盖/重试，失败run.json和部分产物保留。不新增queue，不隐藏ROOTcwd/argv。新的生产运行仍须新ID先登记提交、历史/锁/真实进程复核；本次仅组件验证。

证据包括所有来源与源码SHA/producerGit、固定本地base文件字节SHA（不反序列化LLM权重）、canonical ID/索引/长度摘要、完整两轮排列/尾批、边界读取数、token账目、拟议工程样本选择。启动/结束均保留run.json。任务终态通过不等于独立encoder/RQ数值重放；对早期checkpoint仅SHA/metadata和CUDA RNG格式等上游局限原样继承。

## 测试范围与剩余工作

新测试使用实际Arrow reader和真实Qwen tokenizer；5布局×2task各3条合成trip，真实随机原架构CPU RQ编码→任务writer→逐行文本token终态→新SFT reader。生产人口、100epoch/cost/模型/Git/cache或FMM认证由夹具替代；不是生产模型认证或Qwen1.7B/CUDA训练。另131合成行测试3分片64/64/3、真实collator/标签与两轮64+64+3排列，完整城市规模仅索引模拟。终态字段/证据/规则/ID/边界/失败/成本篡改、输出防重复和失败保留、禁GPU/禁参数缩写均拒绝。新live terminal测试stub detector；已有来源模块真实/proc测试不等于本组件生产启动。相关旧core测试tiny-QwenCPU，不冒充1.7B。

首轮46通过1失败发现argparse将`--mode`缩写成`--model-terminal`，已禁缩写；代码审阅另移除对自身output调用source-live检查（会误判自身），新增exclusive输出/失败保留测试。两问题均在任何生产派发前修正，没有新实验失败/重试。

仍待E5自己的1.7B工程、freshseed42完整10%两轮训练、CPU SFT终态、VAL raw/来源/消费/目的地与GPS评价及兼容调度；必须先解决/认证数值门槛。不要重复已有cost/train/model/encoding/task或本reader/preflight。科学主指标/公平实际token-compute/阶段二选择与其余阶段三四七任务、1:1/2:1/1:2同总步数仍待完成。
