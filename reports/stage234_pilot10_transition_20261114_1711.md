# 2026-11-14 Pilot10 实际训练、核验与编码切换

## 2026-11-14 17:26+08｜10%训练完成并进入真实编码
Chengdu E3-c（stage2_chengdu_e3c_pilot10_tokenizer_seed42_attempt2）已完成100epoch/2600updates，每轮51,653条固定TRAIN；训练进程已退出，生产Git07f1ae13910b315a8b9ccc34ab61fe66c643c4b5，耗时17865.706秒/4.954026GPU小时。末轮loss1.380952/recon1.361036/RQ0.019916仅为训练诊断，无VAL质量结论。最终模型SHA c9f6a97b40464fd7767f70ce2045ab8204f1604529c602e0c5da10f295d4b0a9；epoch100训练状态SHA 7df15069cad3cc6a5abc7dfce5cbd478600251360cdcbb9d4fce854487e5e557。
原tokenizer队列自动将GPU0交给[Porto E3-c pilot10 attempt2](https://app.notion.com/p/418c24a261be81459605c70a0bc26113)：自己的51,377条TRAIN、seed42独立初始化；生产Git33fcd0b18fc8f22d543ac469d5fd3e67c692e3b3。实际uv1558688/python1558691，启动两次idle核验均1MiB/0%；目前0/8可用卡，另外四个a/b训练继续等待。
[Chengdu CPU终态attempt1](https://app.notion.com/p/418c24a261be814880bdd9a962c29bab)因来源软链接路径key与Evidence真实路径key比较失败，27.334秒exit1，旧CPU队列停止。完整源SHA匹配，失败文件/日志/队列state均保留；不是训练失败。修复Git f7bf31e59446c2618607386862b196693bdab9a3只统一Path.resolve()查询，保留完整SHA/producer Git/100epoch合同；真实symlink及错误目标/SHA拒绝测试、相关182测试82.54秒通过（7条既有Transformer提示）。
显式新CPU队列queue_stage2_pilot10_cpu_20261114_attempt2已接管（uv1578421/python1578424，独立queue_stage2_pilot10_cpu_recovery模块）。只对5文件SHA冻结的已审阅旧失败，指定Ch终态attempt2；其余65个阶段ID不变，任何未知历史/新失败立即停止，无自动重试或resume。旧队列勿恢复，新队列勿重复。
[CPU终态attempt2](https://app.notion.com/p/418c24a261be812c8e23f5c3b641ec53)已passed：105.052秒，238来源/产物SHA、100轮覆盖及每轮1,030,270 RQ支持分母通过，final model=epoch100；615参数tensor真实CPU FP32加载，613optimizer槽/2无槽及LR检查通过，child exit0/真实argv退出后receipt通过。前99checkpoint仅SHA/metadata，CUDA RNG仅字节格式，无训练数值重放/GPU恢复/full resume。
队列现已启动[Chengdu full_native真实编码attempt1](https://app.notion.com/p/418c24a261be8104b159f00e7eff1a0d)，uv1599462/python1599465，Git f7bf31e；仅固定TRAIN51653/VAL2605，CPU1线程FP32 batch1、2048分片+尾。17:24实查首个TRAIN2048条已编码，未宣称全人口完成。用自己的10%模型与选中TRAIN归一化，full_native表示完整原始视图，不表示全数据。
看板分页18组+32运行=50唯一ID，has_more=false：25工程/数据完成、4工程失败、1政策取消、2运行；没有SFT/VAL/生成质量结论。方法与12项差异、完整命令/配置/源SHA和事件证据保存在 reports/stage234_pilot10_transition_20261114_1711.json/md、docs/stage2_pilot10_cpu_recovery_20261114.md。
后续维持现有tokenizer+CPU66阶段队列；独立GPU工程/两轮10%SFT/CPU SFT终态/selectedVAL raw/GPS调度仍待实现。阶段三四10%来源、阶段二选择、实际token公平预算和数值gate继续待办；TEST封存。


## 可复现方法与边界

原冻结分区内seed42确定性选中完整trip；ChTRAIN51653/VAL2605、PoTRAIN51377/VAL2422，保留全部内部GPS，原用户隔离，各视图/任务共用ID。各变体独立seed42原constructor，不加载全量训练模型。MBR经纬度、秒、进度增量、dxdy度输入，z-score只fit选中TRAIN。E3-c每非空road occurrence形成一块，块内保留全部点，原块因果encoder/road条件cross-attention/progress mask，3级下采样，hidden64/ch_multi[1,2,2,4]/heads2/Transformer层2/resblocks2/road_dim128/road_layers4/dropout0.1。每块一tuple，4层RQ维64、码本32/64/128/256、beta0.25/decay0.99。

原点均值重构+块均值RQ/commitment，逻辑rank分别归一化后等权平均最多4rank，无新增loss。AdamW、lr1e-4/min1e-5、10epoch warmup起点1e-6、cosine100epoch；FP32参数/BF16autocast，rank512×4有效2048、动态micro≤64、全部尾批保留。精确归一化、原配置、源SHA和命令见同名JSON真实run。编码为自己的100epoch冻结CPUFP32模型，batch1/线程1、native无前缀裁剪、2048+尾，只TRAIN/VAL，保留失败。输出是token语料，不是LLM预测或GPS生成质量；目前无VAL指标或正式H2结论，同epoch不能代表同实际token预算。

| 方法组成 | 原同变体全量 | 当前10% |
| --- | --- | --- |
| 样本物理单元 | 整trip | 整trip，保留全部内部GPS |
| 视图构造与覆盖范围 | 原native | 原TRAIN/VAL内固定10%整trip，所有视图共用ID |
| 输入特征与单位 | MBR经纬度、秒、进度增量、dxdy度 | 同特征，z-score只fit选中TRAIN |
| encoder/downsampling | 原E3-c块encoder | 相同 |
| token时间/空间支持 | 每非空road occurrence一tuple | 相同 |
| quantizer/codebook | 4层RQ32/64/128/256，dim64 | 相同 |
| decoder与时间锚点 | 原条件重构 | 相同，本run未生成GPS |
| 初始化与冻结 | seed42原constructor+静态Node2Vec | 独立同策略，不继承全量权重 |
| reconstruction/VQ loss | 点/块加权原loss | 相同 |
| 新增loss与权重 | 无 | 无，不适用 |
| 训练数据与超参数 | Porto513770/100epoch | 51377/100epoch，预计2600更新，其他相同 |
| 评估对齐与指标 | 全量VAL | 仅2422所选VAL，尚未执行；TEST封存 |

表中城市行为Porto；Ch旧516534、当前51653，同样100epoch/2600updates。本次工程修复的12项差异如下：

# Pilot10 CPU终态路径修复与显式接管

原CPU队列 attempt1 已因 Chengdu E3-c tokenizer terminal attempt1 的 exit1 停止，真实进程已退出；其输出、launch、日志与停机state全部保留，5文件SHA冻结在 configs/stage2_pilot10_cpu_recovery_20261114.json。失败为工程来源路径比较错误，不是模型无效或训练失败。

训练生产记录的 Evidence.check 使用 Path.resolve() 作为来源key；population manifest则保留 artifacts/data_v2/chengdu/traj.parquet 的软链接写法，其目标是 /workspace/guozuyu/htp_data/traj_data/chengdu/traj.parquet。实际目标SHA与训练保存一致，完整producer data_source inventory和当前Evidence也完全相等。只在model source的population子集检查中用同样Path.resolve()进行key查询，未删除任何检查。错误目标、缺失key、错误SHA仍拒绝；不改原population、训练记录/checkpoint或正在运行的训练源码。该checker修改时没有存活下游worker或passed生产下游来源。

新增独立 queue_stage2_pilot10_cpu_recovery 模块，旧queue文件保持不变。固定66阶段不变；仅Chengdu E3-c model terminal指定attempt2，依赖显式指向新ID。历史排除只允许被review config逐字SHA冻结的旧失败输出与worker目录，任何其他历史、修改旧证据、老进程真实argv残留、新失败均停止派发；没有通用自动重试或resume。与旧队列使用相同singleton和CPU slot flock，真实cwd/argv/父进程/start ticks复查，CPU1线程/空CUDA，每30秒调度；只有通过自己的完整100epoch终态后才能编码。GPU工程/SFT/VAL调度仍不在此队列范围。

命令（修复Git提交后实际运行；worker由队列派发）：

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.queue_stage2_pilot10_cpu_recovery --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/queues/queue_stage2_pilot10_cpu_20261114_attempt2/runtime
```

模型terminal读取固定ChTRAIN51653/VAL2605 manifest，重放ID与选中TRAIN归一化；完整100checkpoint SHA/epoch唯一覆盖/各层hit分母，最终model=epoch100，原seed42构造、CPU FP32精确加载/optimizer/LR/RNG验证。无训练更新、无GPS生成、无VAL/LLM质量评价；前99checkpoint只SHA/metadata，CUDA RNG仅字节结构，不能证明resume。历史native-cache manifest未单独pin的局限保留。

|方法组成|原核验/CPU队列|本次|是否变化|
|---|---|---|---|
|样本物理单元|固定10%整trip|相同|否|
|视图构造与覆盖范围|TRAIN/VAL共用ID，native/prefix80|相同|否|
|输入特征与单位|原GPS/秒/进度增量，选中TRAIN normalization|相同|否|
|encoder/downsampling|各自E3-a/b/c原架构|相同|否|
|token时间/空间支持|对应各自变体|相同|否|
|quantizer/codebook|4层32/64/128/256，dim64|相同|否|
|decoder与时间锚点|本核验不生成GPS|相同|否|
|初始化与冻结|加载自己100epoch模型，返回冻结FP32 CPU|相同|否|
|reconstruction/VQ loss|本核验不优化loss|不适用；不改变训练loss|否|
|新增loss与权重|无|无|否|
|训练数据与超参数|100epoch/2600updates/seed42|相同；不重训|否|
|评估对齐与指标|全部SHA/终态合同|仅路径key canonicalize；显式失败历史接管|工程修复|

测试使用3条合成人口与真实原架构CPU单更新，100epoch metadata为夹具；新增实际symlink成功/错误目标/错误SHA拒绝，旧checkpoint损坏检查仍在；调度测试验证仅一个新attempt/精确历史排除/未知历史及真实旧argv拒绝。不能把组件测试当生产终态或科学结论。全部生产终态和后续事件另记 reports/stage234_pilot10_transition_20261114_1711.json/md。

验证命令：`CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen pytest -q tests/test_stage2_pilot10_model_source.py tests/test_queue_stage2_pilot10_cpu_recovery.py tests/test_queue_stage2_pilot10_cpu.py tests/test_stage2_pilot10_encoding.py tests/test_stage2_pilot10_task_corpus.py tests/test_stage2_pilot10_sft.py`。182passed/82.54秒/7条原Transformer提示；新queue CLI帮助通过。首轮79passed/3failed26.02秒为新增fixture局部变量original与模型输出同名冲突，已改为raw_target；未发生新生产attempt。提交前实际/proc核验旧CPU队列和旧verifier均退出，只有原tokenizer队列和Porto训练；原训练14项pin全部未变，新队列66目标未出现任何非审阅历史。


## 实际命令

- stage2_chengdu_e3c_pilot10_tokenizer_seed42_attempt2

```sh
uv run --frozen python -m htp_reproduction.stage2_pilot10_train --city chengdu --variant E3-c --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --gpu 0 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3c_pilot10_tokenizer_seed42_attempt2
```

- stage2_porto_e3c_pilot10_tokenizer_seed42_attempt2

```sh
uv run --frozen python -m htp_reproduction.stage2_pilot10_train --city porto --variant E3-c --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --gpu 0 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/stage2_porto_e3c_pilot10_tokenizer_seed42_attempt2
```

- stage2_chengdu_e3c_pilot10_tokenizer_terminal_seed42_attempt1

```sh
uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_tokenizer --city chengdu --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3c_pilot10_tokenizer_terminal_seed42_attempt1.json
```

- queue_stage2_pilot10_cpu_20261114_attempt2

```sh
uv run --frozen python -m htp_reproduction.queue_stage2_pilot10_cpu_recovery --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/queues/queue_stage2_pilot10_cpu_20261114_attempt2/runtime
```

- stage2_chengdu_e3c_pilot10_tokenizer_terminal_seed42_attempt2

```sh
uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_tokenizer --city chengdu --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_e3c_pilot10_tokenizer_terminal_seed42_attempt2.json
```

- stage2_chengdu_e3c_pilot10_full_native_encoding_seed42_attempt1

```sh
uv run --frozen python -m htp_reproduction.stage2_pilot10_encode_run --city chengdu --variant E3-c --tokenizer /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/stage2_chengdu_e3c_pilot10_tokenizer_seed42_attempt2 --manifest /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --view full_native --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/stage2_encoded/stage2_chengdu_e3c_pilot10_full_native_encoding_seed42_attempt1
```

## 核验快照

UTC 2026-11-14T09:24:41.520016+00:00：Porto 5/100epoch、130updates；0/8空闲GPU。CPU队列2launch、1成功receipt、70源码/配置pin相等。编码分片进度：{"train": {"status": "running", "expected": 51653, "chunk_count": 5, "summary": {"samples": 10240, "encoded": 10240, "missing_match_input": 0, "selected_points": 593194, "rq_tuples": 207338, "status_counts": {"encoded": 10240}}}}。PID仅为本次定位，后续必须重查/proc。

看板分页18+32=50唯一ID，25完成/4失败/1取消/2运行，无组件卡。原方案/执行页/E3-c及四个新运行卡已同步。代码和小报告随后本地逐文件SHA镜像；大数据/权重仅远端。
