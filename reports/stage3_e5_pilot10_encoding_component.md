# E5 pilot10编码/独立消费组件记录

20:26+08：独立E5 10%编码/消费组件 9a4404141cc8a506c34046f829639f77b9e85ce6 已提交；122相关测试45.77秒通过、22既有Transformer提示，两CLI帮助通过。新增5文件，既有14/70/89pin未改。五layout自己的100epoch10%模型+passedCPU终态，CPU1FP32batch1真实native/prefix新编码、独立原输入/Git/SHA消费；只有组件测试，无生产E5训练/编码/终态或新队列/卡。Porto 69/100epoch、1795updates，epoch69 SHA ef18475bf6f3b2b2fddd68821055732aa676e9e43ef5bf7a359cd20dda660a8c passed（仅SHA，无tensor重载/resume）；原三队列2/11/0launch、CPU11receipt、0/8idle。看板18组+45运行=63唯一ID、has_more=false；无SFT/VAL raw/LLM/GPS质量。

实现Git：`9a4404141cc8a506c34046f829639f77b9e85ce6`。本轮无生产命令和产物；模型认证夹具不代表生产模型已存在。

验证命令：
```sh
uv run --frozen pytest -q tests/test_stage3_e5_pilot10_encoding.py tests/test_stage3_e5_encoding.py tests/test_stage2_pilot10_encoding.py tests/test_stage3_e5_pilot10_model_source.py
```

新增30测试15.70秒通过；首轮24通过/6失败7.93秒为临时规则配置漏复制，修正夹具后通过。相关122项含既有E5编码/E3pilot输入/模型来源测试，不能全计新测试。监控后的打印脚本误用git字段导致KeyError，monitor/队列实核输出已经写成；按真实git_head字段重读通过，不是实验失败。

# E5 自己的 10% 模型：真实编码与独立消费

新增 `stage3_e5_pilot10_encoding`、`stage3_e5_pilot10_encode_run`、`stage3_e5_pilot10_encoded_source`。这是待生产的 CPU 编码/来源组件，不是一次 E5 训练、LLM 推理、GPS 重建或质量实验。只支持 road_only 和预先固定 rule_gap0s/15s/30s/60s；fixed8 仍只作成本诊断。E3-c 是探索架构，不是阶段二已经选出的赢家。原 full worker、三条 E3 队列及其源码不修改；本组件没有队列/自动派发/重试/resume。

必须显式提供 city/layout/view、自己的100epoch10% tokenizer、共享人口manifest、自己的已完成10% TRAIN cost与其passed原输入重放终态，以及自己的passed CPU模型终态。模型来源重载、原人口/selectedTRAIN归一化/native-cache/成本/全部训练checkpoint SHA与最终状态验证沿已实现训练协议；CPU终态的完整provenance必须等于重新认证结果，源清单覆盖同一模型来源，完整源码还须对应终态producer Git。错误城市/layout、旧全量来源、未passed终态、不同模型/成本/人口、重哈希代码篡改、仍有producer真实argv均拒绝。前99checkpoint仍仅SHA/metadata、CUDA RNG仅byte格式，不证明数值训练重放、GPU恢复或resume。

在冻结TRAIN/VAL内部固定seed42整trip抽floor(N/10)：Ch51653/2605，Po51377/2422；共用本城canonical IDs和原用户隔离。native保留选中trip全部点。prefix80先选整trip，再取索引 `[0:floor(4N/5)]`，不强行保留未来终点；原native点数仅作来源账目，不进入编码模型。prefix独立匹配的旧静态产物带完整SHA复用，绝不裁剪full-route充当前缀匹配，不读取目的地标签/旧answer/未来GPS。读取旧匹配根manifest中的TEST元数据，不打开TEST分片；Arrow可能物理读到同batch未选行，但只选中ID会转为GPSView/编码，不拟合未选数据。

原GPS lon/lat按原MBR归一化进入encoder，真实长度/有效mask；CPU单线程、FP32、autocast关闭、encoder batch1，全模块eval且所有参数冻结。保持原三次stride2块内encoder、块间因果注意力和4层RQ码本32/64/128/256，每非空块一个64维RQ tuple。native和prefix都重新forward自己的模型，尤其prefix开放尾块不复用native codes。decoder、目标进度/dxdy、optimizer、loss、SFT、Qwen权重均不执行，codebook_hit在推理后恢复；原全量模型不能成为编码来源。

road_only只按road occurrence分块，空road发 `<empty>`。四规则从当前可见GPS的incoming Haversine速度(m/s)判断停车状态≤0.5m/s的改变或速度跳变≥3m/s，dt=0速度未知。第3点起在当前i前切，闭块至少2点且t_i−t_start满足固定0/15/30/60秒gap，road change强制切、短尾保留、不回填被抑制候选。Haversine R=6371008.8m。边界规则仅决定支持域，不加模型特征/损失；prefix只按已见前缀重新算块。保留真实点数、时间秒和零间隔，使用原E5 duration语法，不能加入旧E3-a parity位。

每个split按canonical ID输出2048条JSONL一片，保留尾片。匹配失败保留原trip、原prefix fingerprint、点数/索引/时长、具体失败类别及 `<match_failed>`，codes/route/块支持为null；工程异常不能伪装匹配失败。样本分母始终是完整选中TRAIN/VAL，状态统计区分encoded与missing_match_input。记录全部源/代码/Git/SHA、模型CPU终态证书、规则/config、每片SHA、4层codebook hit/used codes/perplexity/max占比及RQ支持账目；这些仅编码诊断，不是科学质量指标。

独立消费必须producer退出且completed。重新打开同选中原GPS/独立匹配，逐行核canonical IDs、原input SHA、点数/索引/时间、route、按同确定性规则重建的块数/点支持/时长、失败类别、文本语法与tuple、整split统计和所有SHA/producer Git。该消费独立于产物账目，但复用相同规则函数；不独立运行encoder/RQ/FMM数值或验证logits。因此不能把passed叫数值gate、LLM质量、阶段二选择或实际token公平。

两个CLI都要求空CUDA、CPU1、共享CPUslot非阻塞flock和独立pilot10输出目录，输出已存在则拒绝，失败日志保留。成本/训练/模型终态/编码都有独立ID，不接管E3队列的工序。启动前仍须查所有attempt/资源/已有调度，先提交代码；等真实模型100epoch及其CPU终态passed后才能登记/执行编码。CPU槽占用时不手动绕过。没有生产E5编码或消费结果。

## 12项方法差异

| 方法组成 | E3-c pilot10 编码基线 | 本E5 pilot10编码 | 是否变化 |
|---|---|---|---|
| 物理样本 | 同城固定整trip10% | 同IDs/原点 | 否 |
| 视图/对齐 | native；先选trip再prefix80索引 | 相同；前缀独立匹配/开放尾块新forward | 无新增采样视图 |
| 输入/单位 | MBR归一化GPS、真实点数；时间秒用于支持 | 同；速度m/s仅边界 | 边界信号 |
| encoder/downsampling | 原3次stride2、块间因果 | 相同E3-c原架构 | 否 |
| token支持 | 非空road一tuple | road或road内既定因果gap规则 | 核心变化 |
| quantizer/codebook | 4层32/64/128/256、64维 | 相同，自己的layout训练权重 | 来源变化 |
| decoder/GPS时间锚点 | 编码不执行decoder | 不执行decoder/GPS恢复 | 不适用 |
| 初始化/冻结 | 自己的100epoch10%模型全冻结 | 各layout自己的模型+passedCPU终态 | 显式加强终态绑定 |
| reconstruction/VQ loss | 推理不计算loss | 不计算loss | 不适用 |
| 新loss/权重 | 无 | 无 | 否 |
| 超参数/预算 | CPU1/FP32/batch1/2048+尾 | 相同；预算未配平 | 无训练步数/公平声明 |
| 评价对齐/分母 | 选中TRAIN/VAL全ID/语法/失败统计 | 同，加自己的规则/CPU终态/Git来源 | 工程检查；无质量gate |

## 命令模板（未执行生产）

共同参数为 `--city chengdu --layout rule_gap15s --view prefix80 --manifest artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --cost-run artifacts/stage3_e5/stage3_chengdu_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal artifacts/checks/stage3_chengdu_e5_pilot10_train_cost_terminal_seed42_attempt1 --tokenizer OWN_PILOT10_MODEL --model-terminal OWN_PASSED_PILOT10_MODEL_TERMINAL --matching OWN_CITY_FROZEN_PREFIX_MATCHING`。实际命令须展开占位和所有参数并记录；native时不提供matching。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_encode_run COMMON_ARGUMENTS --output artifacts/encoded/NEW_PILOT10_ENCODING_ID
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_encoded_source COMMON_ARGUMENTS --encoded artifacts/encoded/NEW_PILOT10_ENCODING_ID --output artifacts/checks/NEW_PILOT10_ENCODING_TERMINAL_ID
```

工程验证：五layout×native/prefix真实随机原架构CPU forward，decoder禁止调用、未来GPS/标签污染不影响prefix、codebook/RNG保持、失败前缀不forward、零dt与真实rule block IDs；实际3条合成trip的raw parquet/匹配→编码writer→独立consumer，故意无TEST文件。城市规模/100epoch生产来源和Git入口在这个集成夹具替代；2049+1尾批复用一条实际codes只测人口/分片/重哈希篡改拒绝，不声称2050次真实forward。CPU终态绑定用临时真实Git/原文件SHA，重型生产模型来源被fixture替代。以上不形成实验卡、不证明生产100epoch/1.7B/质量。
