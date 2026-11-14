# 阶段二10% SFT来源与CPU独立终态

2026-11-14。新增独立`Pilot10SftSource`、`verify_stage2_pilot10_sft`和passed终态消费门槛，支持E3-a/b/c × given_route/destination。它认证自己的完整两轮10% SFT，不接受旧全量、未完成、工程两步或其他variant的产物。当前仅组件实现/夹具验证，尚无生产10% SFT或终态；不增加运行卡/队列，不宣称质量、同预算或正式假设结论。

## 人口、方法与显式来源

调用者显式给出city/variant/task、SFT run、自己的100epoch10% tokenizer、population manifest、真实encoded artifact、task corpus和任务passed terminal；destination还须独立prefix matching/road labels，given_route禁止这两项。所有路径位于权威远端artifacts。SFT experiment_id必须等于目录名，output必须等于绝对路径。

统一`stage234_pilot10_seed42_v1`：原冻结TRAIN/VAL内按SHA256(policy|city|split|traj_id)排名抽floor(N/10)整trip，再按traj_id排序。Ch51653/2605，Po51377/2422，所有实验/任务/视图共享同城ID；继承原TRAIN/VAL用户隔离，不宣称road互斥。TEST封存。10%只缩trip数，不缩点数；本组件不拟合统计，模型来源归一化只用选中TRAIN。父原文件与TEST索引可作为来源元数据SHA出现，不构造TEST样本。

重新调用10% SFT自身`authenticate`链：自己的100epoch10% RQ、selected TRAIN归一化、真实编码/语料和passed逐行text/token终态、原Qwen tokenizer、全部来源/产物SHA、producer Git源码字节、同源真实1.7B工程与回放。严格比较全部训练contract、选中人口、token账目、data order、base权重、词表和engineer gate。工程只能认证当前相同任务/模型/人口/code，不能替代两轮训练或作为warmstart。独立认证重新读取来源，不信旧PID或仅status=completed。

表示保持各自原语义：a三次stride2、ceil(N/8)四级tuple和3奇偶bit；b road occurrence内≤8点块+真实n_1..8；c每road occurrence tuple+固定log秒数dur_0..15。四级RQ码本32/64/128/256×64，自己的10%参数FP32冻结；本终态不重新encoder forward或解码GPS。given_route用公开route/start/duration/cadence，answer来自自身native codes；destination先选trip再prefix[0:floor(4N/5)]、独立匹配/开放尾块编码，提示不含未来终点/点数/时长，标签road+EOS；匹配失败保留分母。本组件消费已验证token而不重建FMM或RQ数值。

## 两轮实际步骤审计

SFT共享原Qwen3-1.7B BF16 base、FP32 LoRA/TrainableTokens，r16/alpha32/dropout0.05、q/k/v/o/gate/up/down，mean-resizing新增token行，base其他参数冻结。每次正式10% SFT从seed42独立初始化，非工程权重。micro2/有效64，AdamW lr5e-4、weight_decay1e-4（bias/norm不decay）、betas0.9/0.999、eps1e-8、clip1，ceil(总更新×5%)warmup后线性衰减。prefix及padding mask=-100，仅answer+EOS监督；每个update CE sum除以该update真实监督token总数，无新loss/VQ/reconstruction项。

验证器从自己的完整选中TRAIN canonical IDs和实际target长度重新生成seed42+epoch的两轮完整排列，重放每step样本索引和traj_id摘要，核对microbatch数、尾批、逐step累计覆盖、监督token分母、有限loss/梯度/耗时和LR。各epoch完整唯一ID覆盖、索引/ID顺序摘要、监督token总量及token加权mean loss都必须相等。实际token总量必须等于该run自己的selected TRAIN账目；不能用旧全TRAIN成本冒充。

Ch每轮808更新/尾5，共1616；Po每轮803更新/尾49，共1606。两个城市均需update500/1000/1500及epoch1/2共5个独立checkpoint。日志缺失、额外step、错误分母、LR/ID/顺序/尾批、额外TEST或原全量人口全部拒绝。`full`仅表示完整选中10%两轮；对外审计字段明确selected_sample_visits，避免误作原全量覆盖。

## Checkpoint、参数与CPU加载

要求checkpoint目录清单精确，所有checkpoint.json和state.pt SHA对应，contract与实际progress精确等于步骤重放预期；epoch路径与run记录匹配，latest periodic checkpoint匹配。前期checkpoint只SHA/metadata认证，最终epoch2 payload在确认属于自身目录和SHA后CPU读取。验证最终adapter safetensors每个tensor与epoch2训练状态精确相等，全部FP32、finite，仅LoRA和TrainableTokens；不容许从其他checkpoint或工程adapter换入。

最终optimizer所有参数覆盖及step数、FP32 finite moments、非负second moment、scheduler最终位置/学习率和Python/NumPy/CPU RNG状态均检查。CUDA RNG仅检查非空uint8字节序列格式，不证明GPU可恢复。没有full resume入口或执行验证。

CPU重新构造固定本地Qwen3-1.7B，严格比较实际trainable参数名/形状/dtype/count与训练记录；用真实参数顺序检查AdamW分组/选项、所有moment真实shape/dtype/step及完整scheduler state。LoraConfig逐字段等于固定构造模型保存语义。精确FP32 adapter load，不BF16 merge；检查加载后每个参数逐值相同，再eval、全冻结、关闭gradient checkpointing、启用cache。

final tokenizer/shared vocabulary检查完整文件清单及SHA、全部vocab/ID、新增符号顺序、special tokens、backend JSON、chat_template/padding_side/truncation_side/model_max_length与已认证task tokenizer完全一致，不能只比较vocab_size。

CPU1线程、CUDA_VISIBLE_DEVICES为空；以固定`Trajectory:`和road/四层RQ/t_0/seg/n_1/dur_0/match_failed符号构成合成输入，不读真实trip/label，FP32 adapter+BF16 base/autocast执行一次forward。要求logits形状[1,token数,完整词表]且全部finite，KV cache长度等于输入长度，全模型冻结eval。此probe仅证明加载与接口可用，不是生成、目的地预测、GPS质量或性能评价。

## Passed终态的独立消费

`require_terminal_verification(source,path)`是未来推理的必要门槛。只接受自己kind/status、explicit expected_inputs、SFT ID/路径/Git/runSHA、city/variant/task/model proof/人口/无TEST无全量flags完全一致的passed记录；重新匹配全部训练审计，要求optimizer_layout_verified=true和finite synthetic forward/cache通过，验证全部来源/产物SHA以及verifier Git/源码。只有source构造成功而未CPU terminal passed仍不能推理。记录formal_hypothesis_result=false、actual_budget_matched=false，不把同epoch/cap/人口视作同实际预算。

## 生命周期、命令与输出

先Git提交并保持clean，uv冻结环境。独立terminal JSON以exclusive创建，失败保留exception/traceback，不覆盖、不自动重试；修复先新提交，显式新attempt。无队列、GPU申请、TEST/原全量派发或resume。模型、GPS、原token数组和parquet只留4090s，本地只镜像代码/小报告。生产记录包含完整argv、Git/sourceSHA、显式来源、全部核验结果、时间/耗时/gpu_hours0及局限。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.verify_stage2_pilot10_sft --city chengdu --variant E3-c --task given_route --sft-run "$OWN_TWO_EPOCH_PILOT_SFT" --tokenizer "$OWN_PILOT_RQ" --manifest "$PILOT_POPULATION" --encoded "$OWN_NATIVE_CODES" --corpus "$OWN_PILOT_TASK" --verification "$OWN_TASK_TERMINAL" --output "$NEW_PILOT_SFT_TERMINAL_JSON"
```

destination改用自己的prefix80编码并加`--matching`和`--labels`；Porto及a/b各用自己的来源。当前未执行此生产命令，没有实际完成的SFT可认证。

## 12项方法差异表

| 方法组成 | 旧全量SFT终态 | 本10% SFT终态 | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 全部整trip | 固定10%整trip | 人口变化 |
| 视图构造/覆盖 | native或prefix80 | 同语义、共享固定ID | 人口变化 |
| 输入特征/单位 | 已验证text/token，公开秒数条件 | 相同；probe纯合成符号 | 不变 |
| encoder/downsampling | 各variant全量模型 | 自己100epoch10%模型，终态不重编码 | 来源变化 |
| token支持 | a近8点/b≤8点/c road occurrence | 沿原variant支持，未GPS解码 | 不变 |
| quantizer/codebook | 四级32/64/128/256×64 | 同结构、自己的10%参数 | 来源变化 |
| decoder/时间锚点 | 不在SFT终态解码GPS | 未执行GPS解码/锚点恢复 | 不适用、无变化 |
| 初始化/冻结 | 固定Qwen、FP32 adapter CPU加载 | 同模型，自己的10%adapter；全冻结probe | 来源变化 |
| reconstruction/VQ loss | 不计算 | 不计算 | 不适用、无变化 |
| 新loss/权重 | 无新增；审计answer+EOS CE | 同整update token加权公式 | 不变 |
| 数据/训练超参 | 原TRAIN两轮Ch16142/Po16056 | 选中TRAIN两轮Ch1616/Po1606，其他同配置 | 人口/步数变化 |
| 对齐/指标 | 原全量日志/终态 | 固定ID两轮、精确token/LR/五checkpoint、真实CPU模型加载与合成probe | 认证范围变化，无质量结论 |

## 测试与局限

127项相关测试21.77秒通过，1条既有Transformer优化提示；首轮38项11.18秒通过，无生产attempt。真实tiny-Qwen CPU65行两轮，每轮64+1，实际训练/日志/checkpoint/adapter导出被新source与CPU终态消费，含E3a/c given_route及E3b destination标识控制；原1.7B构造、上游RQ/任务/工程来源、城市人口和Git生产认证在夹具中替代。CUDA RNG人工提供uint8字段，不代表CUDA恢复。

两城实际10%样本数1616/1606步的日志、target和checkpoint schedule为合成元数据，无模型训练；验证500/1000/1500/epoch1/epoch2和真实尾批数字。测试损坏ID/step分母/LR/epoch聚合、终态flag/来源、额外文件/目录、checkpoint contract/progress/SHA、optimizer shape/选项/scheduler、tokenizer backend/template以及最终adapter与epoch2差异均拒绝。现有tiny loss梯度/精确CPU加载及真实RQ/tokenizer任务到SFT reader衔接回归同时通过。

没有生产10% SFT终态、真实1.7B/CUDA验证、真实预测/解码/质量或公平预算结论；历史native-cache训练pin局限继承。10% VAL入口和其余阶段三/四仍待适配；各自模型100epoch之前不生产编码/语料。正式主指标、数值gate和公平比较协议仍须先冻结。
