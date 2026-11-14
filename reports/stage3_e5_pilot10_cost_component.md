# E5 pilot10来源与TRAIN成本组件记录

实现 `315d8a0c5ea88871c8c3ac7c1dc545608a3be1f0`；75测试18.08秒通过，6既有提示；CLI帮助通过。无实际生产成本扫描或新队列；现有14/70/89源码pin一致。

# E5 固定10% TRAIN来源与切分成本组件

本组件是独立 CPU 数据/成本入口；尚未实际运行生产10%成本扫描，无 E5 训练、编码、SFT、VAL 或质量结果。既有三个队列不派发本模块。它不是阶段二赢家选择、E5训练放行或同实际token预算的gate。旧完整TRAIN成本结果保留历史分母，旧production_dataset/fit_full_e5断言和所有运行中/下游pin的源码不改。

## 12项具体方法与差异

| 项目 | 本组件方法 | 相对旧完整TRAIN E5成本 |
| --- | --- | --- |
| 样本单元 | shared seed42 manifest的固定10%整trip，Ch TRAIN51653，Po TRAIN51377；原TRAIN/VAL用户隔离 | 只改选中整trip人口，不改每条点数 |
| 视图/对齐 | 仅TRAIN full_native；canonical升序traj_id与原raw_row逐行一致，全部点及empty road occurrence保留 | 不扫描VAL/TEST成本行；共享人口认证可能读取父manifest/统计并hash旧来源 |
| 输入/单位 | 原经纬度degree、原时间秒、独立旧匹配的road occurrence；球面距离R=6371008.8m，incoming speed=distance/dt；dt=0速度unknown，无epsilon | 不重新匹配、不缩点；新adapter明确pin当前native cache manifest与输出，不能证明旧训练时cache历史 |
| encoder/downsampling | 不执行encoder；road_only每road occurrence，fixed8每road内连续8点，四个规则布局 | fixed8只是统一duration grammar成本对照，不是已训练E3-b输出 |
| token支持 | 六布局：road_only/fixed8_road/rule_gap0s/15s/30s/60s；empty独立保留；每非空块四个RQ符号+一个dur符号 | 全部用同duration grammar，真实tokenizer原子邻接认证 |
| quantizer/codebooks | 不执行量化、不加载学习到的codes；符号空间32/64/128/256，duration16 | 旧完整RQ文件可能作为父来源hash认证，绝不作为10%训练权重 |
| decoder/GPS重建 | 不执行；只观察原GPS求切分和距离 | 无重建失真、oracle decoder或LLM生成指标 |
| 初始化/冻结 | 原本地Qwen3-1.7B tokenizer语义，pin原JSON/txt/model/jinja；不加载LLM权重，无新模型初始化 | 未来E5训练须另行fresh seed42入口，目前未实现 |
| 重建/VQ loss | 不适用，无forward、loss、optimizer、训练update | 不可当作训练实验 |
| 新loss/权重 | 无；固定规则而非学得边界 | 不调整原阈值、不用VAL选规则 |
| 参数/边界 | stop speed≤0.5m/s状态切换或相邻速度差≥3m/s提议切分；原road内从第3点开始，仅读取≤i观测；在i前切，已闭合块至少2点且t_i-t_start≥0/15/30/60秒；抑制后不回填；道路变化必切，短尾保留 | 与旧configs/stage3_e5_rules.json逐项相等；CPU1、空CUDA、seed42、shared CPU slot flock |
| 核验/指标 | 目标token=3+2×road occurrence+empty+5×非空块（含EOS）；所有trip总量/均值/min/max/p50/90/95/99、总tokens/总km、相对road_only比率与新增块；零距离trip保留，全人口总距离须>0 | target grammar成本不含prompt/padding/实际计算；不是相同SFT token预算 |

## 生产接口（只给模板，本次未执行）

在权威ROOT内，先提交实现、确认新ID无历史输出，且未来经调度准入后才可执行；现有CPU槽忙时非阻塞flock拒绝，锁失败发生在创建输出前，不抢占worker。既有队列不会调用新入口，不能人工绕过它们的已接管工序。该模块没有自动重试、resume、GPU/训练/TEST/全量派发入口。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_cost --mode build --city chengdu --manifest artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --output artifacts/stage3_e5/stage3_chengdu_e5_pilot10_train_cost_seed42_attempt1
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_cost --mode verify --city chengdu --manifest artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --run artifacts/stage3_e5/stage3_chengdu_e5_pilot10_train_cost_seed42_attempt1 --output artifacts/checks/stage3_chengdu_e5_pilot10_train_cost_terminal_seed42_attempt1
```

模型tokenizer默认/workspace/guozuyu/htp_models/Qwen3-1.7B。成本run仅run.json与train_layout_costs.npz；所有数组只留远端。build/verify显式同city/manifest/base路径。验证要求完整精确source-code closure及producer Git字节、全部来源SHA、manifest/选中TRAIN归一化、NPZ字段/类型/全行数据/统计与重新从选中原GPS的规则计算一致；重hash的篡改亦拒绝。重放复用了同一确定性规则函数，不宣称独立规则算法实现或RQ/LLM数值重放。失败产物保留、不可覆盖。只有通过认证才能作为未来公平预算的输入之一。

## 验证证据与局限

命令：`CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen pytest -q tests/test_stage3_e5_pilot10_cost.py tests/test_stage3_e5.py tests/test_verify_stage3_e5_cost.py tests/test_stage234_pilot10.py`。75 passed，18.08秒，6条既有Transformer优化提示；CLI --help通过。一次随后plain python3导入检查缺少uv路径而失败，改用uv run --frozen成功；这不是生产attempt。

新增测试3条合成trip/27原点覆盖重复时间、empty road、单点零距离、完整人口顺序与坏输入拒绝；真实原Qwen tokenizer对全部6布局的dummy RQ符号序列给出与公式相同长度（不是学习codes）；真实NPZ writer→原输入重放reader及重新hash篡改拒绝；真实跨进程flock与临时Git字节认证。writer/reader集成中的城市规模、生产人口/归一化/匹配/Git来源认证与tokenizer proof由夹具替代，不能据此宣称生产10%成本完成。相关旧测试包含真实随机原架构CPU RQ/单更新，仍非E5生产训练。

待做：实际两城选中TRAIN成本审计及消费终态的安全调度；阶段二预先冻结的主指标/选择规则；E5独立10%训练/终态/编码/SFT/VAL来源入口；其余阶段三/四来源及七任务/1:1、2:1、1:2同总步数协议；实际监督token、prompt/padding/计算预算匹配与数值gate。不能把同epoch、同生成cap或此目标长度账目当作公平预算已满足。
