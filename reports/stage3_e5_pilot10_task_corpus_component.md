# E5 pilot10任务语料/独立终态组件记录

独立E5 10%任务语料/消费/终态组件 62ce97c4bd1bc986e616ffc2007ad1f4fcd78ceb 已提交；104相关测试120.1秒通过、3既有Transformer提示，两CLI帮助通过。新增5文件，既有14/70/89pin未改。五layout自己的100epoch模型+passed模型/编码终态，canonical1024+尾、先prefix prompt后独立road标签、原Qwen tokenizer逐行text/token核验。无生产E5任务/SFT/VAL或新队列/卡。Porto 76/100epoch、1976updates，epoch76 SHA 911f9e2e5ad8d96ba4e1fabfd36c964d8945a6ccb611e853434e90a328466387 passed（仅SHA，无tensor重载/resume）；三队列2/11/0launch、CPU11receipt、0/8idle。看板18组+45运行=63唯一ID、has_more=false。

实现Git：`62ce97c4bd1bc986e616ffc2007ad1f4fcd78ceb`。记录时间：2026-11-14T12:45:30.481835+00:00。无生产命令/实验attempt。首轮新增32项66.14秒通过；回归包含已有测试，不全计新测试。工程夹具不代表生产模型。

验证命令：
```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen pytest tests/test_stage3_e5_pilot10_task_corpus.py tests/test_stage3_e5_pilot10_encoding.py tests/test_stage3_e5_pilot10_training.py tests/test_stage2_pilot10_task_corpus.py -q
```

# E5 自己的10%任务语料及独立文本/token终态

独立新增 `stage3_e5_pilot10_task_corpus`、`E5Pilot10TaskCorpus` 和 `verify_stage3_e5_pilot10_task_corpus`。支持 road_only、rule_gap0s/15s/30s/60s 五种固定布局，各自 given_route 与 destination 两任务。固定原E3-c仅为探索架构，不是阶段二胜出结果；fixed8仍只作成本诊断。本组件无新队列、自动重试、resume或生产派发。原full入口和正在运行/下游pin住的源码均不改。

来源必须显式同city/layout/manifest/cost-run/cost-terminal/tokenizer/model-terminal/encoded/encoded-terminal：自己的100epoch、2600更新、fresh seed42选中10%模型；自己的passed CPU模型终态；自己的completed编码及passed全选中人口编码消费终态。重新认证模型/成本/人口/选中TRAIN归一化/native-cache和完整来源Git/SHA，并检查每项producer已退出。编码终态必须绑定同模型proof/模型终态、视图、计数、编码manifest SHA和完整源/源码inventory。旧全量、不同城市/布局/人口/视图、重hash源码与producer Git不一致、缺失来源、未passed或仍有真实producer均拒绝。前99 checkpoint仍仅SHA/metadata，CUDA RNG仅字节结构；不补证GPU恢复或数值训练重放。

样本是同城冻结TRAIN/VAL内部seed42固定floor(N/10)整trip：Ch51653/2605，Po51377/2422，保留原用户隔离、所有失败和canonical ID。只在选trip后构建native或prefix80。native使用自己的真实编码；prefix是 `[0:floor(4N/5)]` 及独立matching、自己的开放尾块重编码。此工序不再次encoder forward；先前独立编码reader仍从选中原GPS/匹配重建支持和指纹。TEST文件不打开；旧parent manifest可以含TEST元数据。读取旧公开desc时Arrow扫描parent TRAIN/VAL两列traj_id/desc以选择ID，不读取旧answer，也不以未选中行拟合统计。

原模型输入/架构/训练沿自己的E5训练协议：MBR归一化lon/lat，原三次stride2 encoder与块间因果注意力；非空road或因果规则块一个64维tuple，4层32/64/128/256码本。规则为原速度m/s与停车事件、固定gap0/15/30/60秒；不在本任务工序增加特征、模型或loss。每路空支持保留empty，E5一个road允许多个tuple/时长单元。模型验证会CPU加载原FP32架构/optimizer状态，但无学习或Qwen权重forward。

Given_route沿原官方prompt：公开开始时间、估计行程时间、road序列及描述、城市采样cadence，核编码route与公开desc一致。answer为自己的10% native E5 codes文本，绝不读取parent旧answer。Destination先验证并构造整片prefix prompt，再首次加载独立road标签；label reader仅加载同选中ID的road_id，不访问端点坐标、旧全TRAIN class support或TEST数组。失败prefix保留match_failed prompt及原失败类别，target仍road+EOS两个token。不能拿label或未来GPS修补前缀。

文本由原Qwen3-1.7B tokenizer及共享新增原子token表编码；不加载Qwen模型权重。完整assistant prefix均mask，answer+EOS监督，不截断；超context容量即报错。given_route目标token数必须等于 `3 + 2*road数 + empty-road数 + 5*非空单元数`，destination必须2。canonical顺序1024条parquet一片+尾片，保存prompt/answer/token IDs/边界/失败类别；逐split记录prefix、target、context长度分布和完整样本分母。无训练loss/optimizer/LR/更新/采样解码，也无GPS重建与评价。

独立reader认证自己的model/encoding终态证书、规则、Git源码闭包、所有源和输出SHA、parquet schema、canonical顺序及尾片、语法/token计数/边界和失败账目。独立终态重新从原Qwen tokenizer与自己的已认证编码/公开条件/独立标签生成每行文本及token，逐行精确比对，另比saved tokenizer全vocab/special tokens/backend语义，完整TRAIN/VAL覆盖后才passed。使用相同确定性文本/规则函数，非独立算法实现；不重跑encoder/RQ/FMM数值或LLM logits，不是质量gate。

两个CLI使用CPU1、空CUDA、共享非阻塞CPU槽flock、独立含pilot10的输出目录/run.json；已存在输出拒绝，失败保留。启动时要求Gitclean和已提交代码，结束再次检查来源/代码/producer Git；所有实际启动仍须独立ID登记及队列/历史/资源核验。当前无生产E5模型，不能生产语料；此组件测试不形成实验卡。

## 12项差异表

| 组成 | E3-c pilot10任务语料基线 | E5 pilot10任务语料 | 变化/限制 |
|---|---|---|---|
| 样本单位 | 固定10%整trip、TRAIN/VAL | 同城同IDs | 无缩GPS点数 |
| 视图/对齐 | native或先选trip再prefix80 | 相同、自己的编码/独立匹配 | 不新增采样视图 |
| 输入特征/单位 | 公开条件、独立prefix、原子token | 相同；E5块时长秒 | 不引入未来标签 |
| encoder/downsampling | 自己的原RQ模型，任务工序不forward | 自己的E5 E3-c模型，任务工序不forward | 不适用新增架构 |
| token支持 | road一个tuple/empty | road可有多个因果rule单元/empty | 核心语法差异 |
| quantizer/codebook | 原4层32/64/128/256、64维 | 相同、各layout自己的权重 | 不复用全量权重 |
| decoder/GPS语义 | 不解码GPS | 不解码GPS | 不适用 |
| 初始化/冻结 | 自己10%100epoch模型 | 同，另强制模型及编码passed终态 | 加强来源绑定 |
| reconstruction/VQ loss | 文本工序不计算 | 不计算 | 不适用 |
| 新目标/权重 | prefix mask、answer+EOS | 相同，E5长度语法检查 | 无新loss |
| 超参数/预算 | CPU1、Qwen tokenizer、1024+尾、无截断 | 相同、共享CPU槽 | 实际token/compute未配平 |
| 评价/分母 | 所选全ID、text/token/边界及失败 | 相同+自己的layout/cert/Git | 工程核验；非质量/赢家结论 |

## 命令模板（未执行生产）

共同参数必须展开记录：`--city chengdu --layout rule_gap15s --task destination --manifest artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --cost-run artifacts/stage3_e5/stage3_chengdu_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal artifacts/checks/stage3_chengdu_e5_pilot10_train_cost_terminal_seed42_attempt1 --tokenizer OWN_PILOT10_MODEL --model-terminal OWN_PASSED_MODEL_TERMINAL --encoded OWN_PREFIX80_ENCODING --encoded-terminal OWN_PASSED_ENCODING_TERMINAL --matching OWN_CITY_FROZEN_PREFIX_MATCHING --labels OWN_CITY_FROZEN_DESTINATION_LABELS --model /workspace/guozuyu/htp_models/Qwen3-1.7B`。given_route须改用native来源，不传matching/labels。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_task_corpus COMMON_ARGUMENTS --output artifacts/corpora/NEW_PILOT10_TASK_ID
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.verify_stage3_e5_pilot10_task_corpus COMMON_ARGUMENTS --corpus artifacts/corpora/NEW_PILOT10_TASK_ID --output artifacts/checks/NEW_PILOT10_TASK_TERMINAL_ID
```

测试五layout×两task，各3条合成trip真实随机原架构CPU编码、真实Qwen tokenizer及writer→reader→独立终态；城市人口、生产100epoch模型/成本/Git和native-cache/FMM认证在集成夹具替代。新增encoding终态合同用临时真实Git/文件SHA测试完整来源、wrong-layout/view/status/proof/SHA及重hash源码篡改拒绝；重型模型认证用夹具。原answer设毒、坐标NPZ object数组不可访问、无TEST文件、label首次读取顺序检查、失败分母、重hash文本/边界/ID/统计/语义/cert损坏拒绝；1025条合成文本验证1024+1尾片。不是生产E5训练/编码/语料/SFT或1.7B/CUDA/质量结果。

调度仍待适配：现有被pin住的E3 CPU控制器 `cpu_blockers` 只豁免已知E3 GPU worker；E5训练在ROOT cwd声明真实argv会被当作CPU占用。这可能在其GPU训练阶段阻塞E3 CPU下游。不得隐藏cwd/argv、绕过锁或改运行中源码；尚无兼容E5训练队列，不把这一工程约束改成科学前置条件。后续继续独立E5任务SFT/VAL适配和安全调度方案。


Notion原方案/执行页/E5与E3c/Po摘要已同步；18组+45运行=63唯一ID，has_more=false。新增活producer拒绝单测替代检测函数；既有训练相关测试覆盖真实/proc子进程，不是新E5生产启动。
