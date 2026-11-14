# E5 pilot10训练/模型来源组件记录

20:10+08：独立 E5 10% 训练/CPU模型来源/终态组件 856a2a144dd5f024152b24e9d9e97cbc81015488 已提交。147测试40.53秒通过、8条既有Transformer提示，两CLI帮助通过；仅新增7文件，原14/70/89源码pin未改。支持road_only与0/15/30/60秒规则，各自freshseed42、selectedTRAIN100epoch/2600更新，自己的成本和passed终态绑定、新训练开始时native-cache pin（生产尚未执行）。生产E5训练/模型终态仍0，无新队列/实验卡。Porto 63/100epoch、1640updates，epoch63 SHA d8957b1a4db2f9c431b7435718f8a1e2ce9221df83a7561c8fe0c5c22b2cc47d passed（SHAonly，无tensor重载/resume）；三队列2/11/0launch、CPU11receipt、0/8GPUidle。看板18+45=63唯一ID；无生产SFT/VAL raw/LLM/GPS质量。

实现Git：`856a2a144dd5f024152b24e9d9e97cbc81015488`。本轮无生产命令或实际训练输出，未来命令模板见以下协议。

验证命令：
```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen pytest -q tests/test_stage3_e5_pilot10_training.py tests/test_stage3_e5_pilot10_model_source.py tests/test_stage3_e5_training.py tests/test_stage3_e5_pilot10_cost.py tests/test_stage3_e5_model_source.py
```

首轮48项27.82秒通过；补充真实进程预留/来源存活和checkpoint规则/成本绑定篡改测试后147项40.53秒通过。模型集成的生产规模/成本/Git认证为夹具；100epoch日志、更新数和CUDA RNG合成，实际原架构CPU单次更新。既有原训练/成本/终态单测也列入147项，不能全计为新测试。

# E5 独立 10% 训练与 CPU 模型来源

本组件沿用 E3-c 架构，提供 road_only 和预先固定 rule_gap0s/15s/30s/60s 五种独立训练来源。固定 E3-c 是小样本探索的工作假设，不是阶段二已选赢家。`fixed8_road` 只保留在已完成成本诊断，不能通过这个入口冒充训练 E3-b。没有新增队列，没有任何生产 E5 模型、SFT、VAL 或质量结果；旧全量 worker/断言及现有三队列不改动。实现入口 `stage3_e5_pilot10_training`，消费 `stage3_e5_pilot10_model_source`，CPU 终态 `verify_stage3_e5_pilot10_tokenizer`。

共享 manifest 在原冻结用户隔离 TRAIN/VAL 内，以 seed42 固定整 trip 抽 floor(N/10)。Chengdu TRAIN51653/VAL2605、Porto TRAIN51377/VAL2422，同城所有组共用 IDs；这里只训练选中 TRAIN，不扫描 VAL/TEST 成本行。先选 trip，保留所有 native GPS 点、时间秒、重复道路/空 occurrence、零时间间隔、单点尾块。加载已匹配 full_native/earliest occurrence 的 SHA，重新采用选中 TRAIN 的进度/dxdy 归一化。父全量数据与历史 RQ 可作为传递来源被哈希，绝不加载为初始化权重。

训练必须显式给 city/layout/manifest/本城已完成 pilot10 cost run/其 passed terminal。当前来源、producer Git、完整代码清单、成本 NPZ 全行类型/ID/统计与原选中 GPS 按相同确定性规则重放须通过。终态绑定 build 的 run SHA，拒绝完整数据、错城、不同人口、重哈希篡改和仍有真实 producer argv 的来源。额外记录当前 native-cache run.json 及五个数组 SHA；这是本训练开始时的数据来源约束，不能回填历史 E3-c 训练缺失的 cache pin。

规则沿既有配置：Haversine R=6371008.8m、相邻真实 dt 秒，dt=0 的速度未知且不用 epsilon。incoming speed≤0.5m/s 的停车状态改变，或相邻速度跳变≥3m/s，均可成为候选。从第3点开始，仅观察到当前 i，在 i 前切；已闭块至少2点、t_i−t_start≥预先固定 gap(0/15/30/60s) 才接受；road change 强制切，短尾保留，抑制的候选不事后回填。road_only 为 rule=None 真正只按 road 切分。

原输入为 MBR 归一化经纬度；物理速度仅决定边界，不添加到模型输入/损失。原三次 stride2 块内 encoder、块间因果注意力，非空块一个64维 tuple，四层 RQ 码本32/64/128/256。decoder 按训练真实块点数展开，目标保持原全路径进度增量和 dx/dy，边界不重置。此组件只训练重建，不输出生成 GPS；以后生成必须由 emitted duration/point support 恢复，不能用参考真实长度修复。

seed42 原 RQVAE 构造器独立初始化和原 Node2Vec；所有原模块可训练，拒绝 warmstart 路径，不读工程/全量/其他布局模型。100epoch，原 AdamW lr1e-4、wd0.01、betas(0.9,0.999)、eps1e-8，cosine/warm10/min1e-5，无 clip/early stopping，FP32 参数/CUDA BF16 autocast，原 dropout 保留。512 trip/逻辑rank，最多4rank/update，有效2048；micro≤64且按原内存 policy 分组，单条超限报错不丢弃。seed42+epoch 洗牌，每轮恰好覆盖全部选中 TRAIN；两城均26update/epoch、2600总update，无 DDP 重复尾。相同 epoch/update 不能证明相同 token/计算预算。

若 rank r 有 P_r 有效点/B_r 非空块，micro m 对应 P_m/B_m，本更新实际 rank 数 K：
`L=sum_r sum_m [(P_m/P_r)*(L_percent_m+L_dxy_m)+(B_m/B_r)*L_RQ_m]/K`。
进度为有效点标量 MSE，dxdy 为有效点×2 MSE；原 RQ 权重不变，无新增 loss。每个模型输出的 point mask、codes 支持须等于声明分母；每 epoch 四层 RQ hit 总数必须各等于已核验该 layout 选中 TRAIN 的真实非空块数。

GPU 共用逐卡 flock，初始和首次 CUDA 前都查 nvidia-smi≤100MiB/≤1%，并排除真实 argv 声明该 GPU 的其他本工作区 worker。CPU 输入重放/容量预检用既有 CPU slot 非阻塞锁。只接受 authoritative cwd、显式 CUDA_VISIBLE_DEVICES；输出目录不可存在，失败/部分产物保留，无自动重试、恢复或自动派发。已有三队列不会调度这些新 E5 工序。

每epoch保存原模型/optimizer/scheduler/Python+NumPy+Torch+CUDA+shuffle RNG、规则、代码/数据 SHA 和人口/成本/终态/协议绑定；最终 model.pt 另导出。CPU 消费从自己的100epoch10%产物重载原架构，认证全100 checkpoint SHA/metadata、唯一人口与该 layout RQ 分母、epoch LR、FP32 权重及最终模型=epoch100，完整 optimizer 槽/参数顺序、scheduler、CPU/Python/NumPy RNG格式和CUDA byte格式；前99 checkpoint不tensor加载，无数值训练重放或GPU恢复证明。最终模型=epoch100；仍无 resume 实现。

## 命令模板（尚未生产执行）

先审阅所有历史 attempt、真实资源及来源，提交代码，登记唯一新 ID 后才由独立调度执行。以下 `GPU` 和输出 ID 必须在实际登记时替换，不是可盲目重跑命令。

```sh
CUDA_VISIBLE_DEVICES=GPU OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_training --city chengdu --layout rule_gap15s --manifest artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --cost-run artifacts/stage3_e5/stage3_chengdu_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal artifacts/checks/stage3_chengdu_e5_pilot10_train_cost_terminal_seed42_attempt1 --gpu GPU --output artifacts/runs/chengdu/NEW_INDEPENDENT_PILOT10_ID
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.verify_stage3_e5_pilot10_tokenizer --city chengdu --layout rule_gap15s --manifest artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --cost-run artifacts/stage3_e5/stage3_chengdu_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal artifacts/checks/stage3_chengdu_e5_pilot10_train_cost_terminal_seed42_attempt1 --tokenizer artifacts/runs/chengdu/NEW_INDEPENDENT_PILOT10_ID --output artifacts/checks/NEW_INDEPENDENT_PILOT10_TERMINAL_ID
```

## 12项方法差异

| 方法组成 | E3-c pilot10 baseline | E5 pilot10 | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 同城固定整trip10% | 相同 IDs，原点全保留 | 否 |
| 视图与范围 | native完整trip | 同native，非prefix/降采样 | 否 |
| 输入与单位 | MBR GPS、selectedTRAIN归一化目标 | 相同；m/s规则只用于切分 | 边界信号 |
| encoder/downsampling | 原三stride2、块间因果 | 同原架构 | 否 |
| token支持 | 非空road一tuple | road内因果规则细切，四gap独立 | 核心变化 |
| quantizer | 4层32/64/128/256，64维 | 相同 | 否 |
| decoder/时间锚点 | 训练真实点数；本轮不生成 | 相同，未执行生成解码 | 否 |
| 初始化/冻结 | freshseed42、原Node2Vec、全可训练 | 每layout独立；无warmstart | 否 |
| reconstruction/VQ loss | 点均值重建、块均值RQ | 同公式；块分母随layout变 | 分母变化 |
| 新loss/权重 | 无 | 无 | 否 |
| 数据/超参数 | selectedTRAIN，100epoch，2048 | 相同；实际token未配平 | 分块算力待记 |
| 评估对齐/指标 | selectedVAL任务链已实现，尚无质量 | E5编码/SFT/VAL尚待10%适配 | 待完成 |

组件测试只采用合成3条轨迹、真实原架构 CPU 单次更新/精确重载/forward、五布局与最终 optimizer 检查。城市规模、人口来源、成本与Git认证在模型集成夹具替代；百epoch metadata/步数和CUDA RNG是合成，不代表生产2600更新。另有真实成本 writer→replay→训练输入合同（3条27点、生产认证由夹具替代）、篡改拒绝、临时Git及真实/proc短子进程预留拒绝。量化率/失真、阶段二赢家、数值gate、七任务/混合比例、实际token/算力公平均未由测试放行。
