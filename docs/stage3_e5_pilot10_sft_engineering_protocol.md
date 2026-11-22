# E5 10% SFT 独立工程回放与两轮 CPU 内核验证

本组件新增 `stage3_e5_pilot10_sft_engineering`，复用已提交的 E5 自身 reader/CPU 预检、原 Qwen SFT core 和逐张量回放证据函数，不修改已被运行或来源认证 pin 住的源码。当前只有工程 CLI；`--mode full` 在来源读取、CUDA 初始化和输出建立前无条件拒绝。原 SFT 数值门槛未解决，完整两轮生产入口、自己的 SFT CPU 终态和 VAL 来源仍待后续独立适配，不能称整个 E5 SFT/VAL 链已完成。

## 准入和可复现命令

明确 city/layout/task；自己的固定10%人口、成本及重放终态、100epoch模型及CPU终态、编码及全人口消费终态、任务及逐行文本token终态、已完成CPU预检全部必需。preflight 与当前来源的配置、人口、目标账目、来源 SHA、模型/编码凭据、完整两轮 canonical sampler 必须相同；全部源码与 producer Git 字节核验，活着的来源拒绝。目标长度使用自己的已认证同布局 selected TRAIN NPZ；destination 是 road+EOS 两token。无旧 full 来源门槛。

未来只有明确新独立 ID、无历史输出/launch、先提交的 `configs/<review>.json` 才可执行工程。review 必须包含 `kind=explicit_e5_pilot10_sft_engineering_review`、`reviewed=true`、`new_engineering_id`、`output`、`city/layout/task`、精确当前 `source_code_sha256`、九个来源路径加 matching/labels 的 `source_paths`、`preflight_run`及其run SHA、非空 `review_note`、`automatic_retry_allowed=false`、`sft_release_allowed=false`、`original_numerical_gate_resolved=false`。review 字节也对本次 producer Git 核验；本组件没有创建任何实际 review 或生产 attempt。

示意命令（占位符不是实际运行记录，所有路径必须是权威 ROOT 内自己的已认证来源）：

```sh
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_sft_engineering \
  --city chengdu --layout road_only --task given_route --mode engineering --gpu 0 \
  --manifest <own_population> --cost-run <own_cost> --cost-terminal <own_cost_terminal> \
  --tokenizer <own_100epoch_model> --model-terminal <own_model_terminal> \
  --encoded <own_native_encoding> --encoded-terminal <own_encoding_terminal> \
  --corpus <own_task> --verification <own_task_terminal_directory> \
  --preflight-run <own_completed_preflight> --review configs/<new_review>.json \
  --output artifacts/runs/chengdu/<new_pilot10_engineering_ID>
```

destination 另需 `--matching/--labels`，given_route 禁止这两项。只接受完整参数，无缩写、自动重试、resume 或 TEST 入口。共享逐GPU非阻塞锁；真实 argv 预留和≤100MiB且≤1%在来源认证前/worker CUDA前两次检查。来源认证持共享 CPU 槽、torch1线程，结束释放后GPU工程使用torch2线程；ROOT cwd/argv公开。已有同ID queue 历史会拒绝，因此未来显式 launcher 只能在 worker 已建立 run.json 并确认真实 argv 后补机械 launch 记录，不能先创建同ID历史目录。启动前外层仍须核所有历史、GPU共享锁与实际空闲，不允许绕过任何现有队列拥有的工序。没有自动调度器。

## 十二项方法与同时变化

| 项目 | 精确方法与区别 |
|---|---|
| 1 样本/切分 | 同城seed42固定整trip10%，Ch TRAIN51653/VAL2605、Po TRAIN51377/VAL2422；先选trip再视图，原用户隔离与所有原点保留。仅TRAIN工程取样，VAL不训练，TEST封存。 |
| 2 视图/对齐 | given_route自己的native全点；destination自己的[0:floor(4N/5)]prefix重编码，开放尾块已在上游重做；canonical ID及物理分片由自身reader对齐。 |
| 3 输入/单位 | RQ上游encoder为选中TRAIN统计的MBR归一化lonlat及长度，dxy仅decoder目标；速度只参与规则边界。SFT为公共route/prefix文本token，不额外读目标GPS。 |
| 4 编码/下采样 | 自己的E5五布局road_only、rule_gap0/15/30/60s；gap为已冻结速度事件候选的最短经过时间，不是固定窗口/重采样。fixed8只成本诊断，不在训练入口。 |
| 5 token支持 | 每非空上游规则块一64维tuple；空块/短尾/失败的上游语义保留。工程最长context64与最长target64，稳定canonical ties，记录重叠/唯一trip数，不声称代表完整人口。 |
| 6 量化/词表 | 自己的原E3-c探索架构四RQ32/64/128/256；共用已认证原Qwen tokenizer与新增token行。E3-c不是阶段二赢家。 |
| 7 解码/目标 | SFT answer+EOS；given_route目标为自己的duration/codes文本，destination road+EOS两token。工程不GPS解码、不原始预测、不评价。 |
| 8 初始化/冻结 | 固定本地Qwen3-1.7B BF16 base，freshseed42 resize(mean_resizing=True)+LoRA+新增token FP32行；base冻结，LoRA和新增行可训练；非重入gradient checkpoint。RQ上游Node2Vec road embedding是可训练，不误写冻结。工程重建自己的step1只做一次回放，不继承旧失败权重。 |
| 9 损失 | 原answer-only CE总和/整逻辑update实际answer+EOS token数，prefix labels=-100；不增加loss。前两样本eval dense与answer-only loss按rtol/atol2e-4比较，不代表全梯度等价。 |
| 10 优化/预算 | micro2、有效64、尾批保留；AdamW lr5e-4/wd1e-4/betas.9,.999/eps1e-8、clip1，linear/warmup5%；LoRA r16/alpha32/dropout.05及七投影targets。工程两逻辑三物理更新，用整人口两轮1616/1606步的scheduler预算，但实际不训练这些步。 |
| 11 检查/指标 | 六状态CPU快照、立即恢复除rawmode外数值叶exact；原adapter rtol2e-4/atol2e-6、loss2e-4/2e-4。逐叶shape/dtype/SHA/finite/maxabs/超阈值元素/maxratio和实际entered/returned先落盘再判断失败；不放宽阈值。snapshot/hash/I/O改变时序，不能证明原根因或GPU resume。 |
| 12 比较/局限 | 切分同时改变块attention/latent、decoder支持、RQ分母、micro容量及目标token数；相同epoch/更新数不等于实际token/compute公平。无正式假设/阶段二选择/质量结论，工程通过也不解除原数值gate。 |

## 内核测试边界

`fit_selected_epochs_cpu` 为非CLI组件验证函数，接受新建模型factory，强制CPU、原CONFIG和完整两轮预算、pilot10合同；复用原尾批/步日志/checkpoint内核。测试用65条合成Arrow记录真实64+1两轮，共4update，验证监督分母、完整ID、最终checkpoint重载和新初始化。该函数不是1.7B生产两轮入口，也不接受GPU模型；不以小测试替代原人口训练。

工程测试用tiny-Qwen两层40词表、真实LoRA/新增行/dropout .05和nonreentrant checkpoint、FP32或BF16冻结base/FP32可训练参数。真实两次64行update+自有step1恢复第三步，持久化全部比较证据；注入立即恢复/第三步adapter/第三步异常，检查计数和失败保留。来源人口/城市/100epoch/RQ/cost/Git认证在Arrow fixture替代，idle二次复查用stub，不是生产人口到真实1.7B/CUDA整链结果。既有reader集成测试另用3合成trip的真实随机RQ和原Qwen tokenizer，不是生产编码。

没有实际E5工程、两轮SFT、CPU SFT终态、VAL raw/LLM/GPS质量、新运行卡或队列。已完成原diagnostic/microtrace不复跑，原失败SFT队列保持停止，release_gate=false。下一步是独立数值定位/修复与经验证的生产两轮入口、自己的SFT终态/VAL来源，以及E5 CPU安全交接；不得把当前组件标成生产训练完成。

## Math SDPA 生产入口

旧 `stage3_e5_pilot10_sft_engineering` 仍仅用于旧工程协议，历史运行、代码和结果保留。新增 `stage3_e5_pilot10_math_sft` 复用原 E5 10% 任务、选中人口、预算及损失规范。工程与 full 都使用 math SDPA。每个城市、布局和任务自己做最长上下文和最长目标各 64 条的两次更新加一步恢复。在相同物理 GPU 上通过原 adapter rtol2e−4/atol2e−6、loss rtol/atol2e−4 后，full fresh seed42 实际训练两轮，不加载工程权重。所有 GPS、轨迹与 TEST 约束继承原规定。

```sh
pre=artifacts/checks/stage3_chengdu_e5_road_only_pilot10_given_route_sft_cpu_preflight_seed42_attempt1
sha=$(sha256sum "$pre/run.json" | cut -d' ' -f1)
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 ionice -c 3 uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_math_sft --mode preflight --preflight "$pre" --preflight-sha256 "$sha" --output artifacts/checks/stage3_chengdu_e5_road_only_pilot10_given_route_math_sft_preflight_seed42_20261122_attempt1
```

完整结论由独立 `verify_stage3_e5_pilot10_math_sft` 重新读取训练事件、每轮顺序/目标 token、周期及两轮 checkpoint、优化器形状和最终 adapter，使用合成输入验证缓存输出。该程序需要真实的完整两轮终态，目前尚无此产物。成都 road_only 的新 CPU 输入重建绑定 413 路源产物及代码，确认 51,653 条 TRAIN、两轮 1,616 计划步，0 GPU 小时。预检 `run.json` SHA256 `db3e90eb82e28de792977c6791217b513e47acb445652809e0cdc7513e3799fd`。训练入口 Git `646f9d909666e12f10fc7e70ad742d3fa7e47a17`，终态入口 Git `e4560de0812dcd63fcd9aeddb77d89eda2ddc9bd`。
