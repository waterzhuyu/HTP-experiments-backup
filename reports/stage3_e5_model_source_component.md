### E5 完整模型加载与终态核验已实现

<date start="2026-11-14" start-time="07:12" time-zone="Asia/Shanghai" />：Git `5936db8368dcfcc131338d741dfdcdaf8797ce48`，新增独立CPU来源加载器和终态检查入口，101项相关测试通过（12.83秒）。要求完整100epoch/全TRAIN/seed42、自有E5工作点与协议一致；核验100份checkpoint SHA、最终模型=epoch100、原LR调度、optimizer moments及CPU RNG格式，返回全冻结FP32 CPU模型。修改协议或历史checkpoint会被拒绝。

真实原架构一次CPU更新后，保存/重载的E5 codes/text逐值一致。完整加载链的100-manifest测试是合成夹具，**不代表完成100epoch或全量GPU训练**；未产生真实E5终态检查结果，不新增科学运行卡。前99checkpoint只核验manifest/SHA，CUDA RNG只检查字节格式，不声明完整续训已验证。

后续仍需阶段二赢家、公平预算及数值门槛、实际E5训练和完整编码/任务/SFT/质量评估；该来源核验不证明科学gate通过。七个阶段二队列实际存活且源码SHA未变，仍0/8空闲；ChE3c已完成11/100epoch、2910更新（07:12快照），没有新SFT/LLM输出。看板保持18组+23运行=41唯一ID。

完整方法与12项差异表见 <mention url="https://app.notion.com/p/417c24a261be81e9b1caf54481cf0df4">E5 切分</mention>；远端及本地镜像 `docs/stage3_e5_model_source_protocol.md`，组件报告 `reports/stage3_e5_model_source_component.json/md`。



# E5 完整训练模型来源与终态核验

原表实验名 **E5 切分**。新增 `stage3_e5_model_source.py` 和独立CPU入口 `verify_stage3_e5_tokenizer.py`，用于完整训练之后加载正确的冻结模型。**本次只完成代码与工程验证；尚无真实完成的E5训练产物，因此没有执行生产终态检查、没有新增实验运行卡、没有质量或同预算结论。** 训练worker、七个运行中队列及它们固定的源码均未修改。

## 样本、模型与来源

原配置完整Chengdu TRAIN516534/VAL26058/TEST60288、Porto513770/24223/59778，seed42。训练样本为完整native trip，full_native/earliest occurrence；前缀仍必须独立裁GPS/FMM，不能把native缓存切片。此次加载器不构造视图、不读取GPS坐标计算统计、不训练或生成；仅读取必要的元数据/指纹、Node2Vec初始化和自己的checkpoint。

必须显式传入期望的E5Rule或road_only(None)，逐字段匹配run中的规则；错工作点、错城市、非E3-c架构、其他实验kind、running/failed/99epoch/小样本/缺Git均拒绝。未将E3-c选为阶段二赢家：这是当前worker支持的模型接口约束；如果最终赢家不同，需适配。

加载模型继续使用原E3-c架构：MBR归一化经纬度、原TRAIN归一化percent增量/dxdy目标，三个stride2块内encoder和块间因果注意力，非空块一个64维RQ tuple、32/64/128/256四层码本，原decoder与两类回归头。规则仍只决定边界，速度不成为新输入/目标；具体阈值与区间支持见 `docs/stage3_e5_rule_protocol.md`。本组件不运行GPS解码，训练真实点数与生成duration支持不可混用。

## 精确检查链

1. 仅接受本工作区artifacts下的自有产物；先检查完整100epoch、完整城市TRAIN、25300/25100更新、512×4=2048逻辑batch、原micro容量策略/全TRAIN单样本容量通过、FP32参数/BF16训练标记、初始化和权重更新诊断。
2. 重新认证原RQ/corpus/准备分区；逐文件检查训练时的来源/代码SHA、TRAIN processed文件、Node2Vec、全部5个native布局文件及manifest、调用参数、原配置/TRAIN normalization、协议文件路径与SHA。测试不更改这些真实依赖。
3. 读取100条epoch记录和100个完成manifest，要求epoch/步数/完整样本数一致、有限非负loss、loss=recon+quant、正耗时/合理micro数；四层码本hit数组长度正确、非负整数、各层总数一致且非零。逐个检查100个training.pt的SHA。**前99份只核验摘要和SHA，不逐份反序列化或重放训练。**
4. 认证并加载最终model.pt与epoch100的完整payload；最终权重逐key/shape/dtype/值严格一致，next_epoch/step/规则/来源映射一致。重建seed42原构造器并核验encoder首权重和第一codebook的初始化SHA及最终max update；该两处诊断不是独立证明全模型训练历史。
5. 最终权重必须全部有限FP32；严格state_dict加载后，所有模块eval、参数requires_grad=False，CPU上返回。按原模型参数顺序重建AdamW和timm scheduler；重放100个epoch的LR调度（不是训练），比对全部epoch LR、最终scheduler状态和optimizer param groups。每个存在的moment slot核对完整步数、FP32/shape/finite和exp_avg_sq非负。未保存的slot数量如实报告，不虚构moment。
6. Python/NumPy/Torch CPU/shuffle RNG通过其真实setter检查格式并恢复调用者原随机流；CUDA RNG只检查非空CPU byte vector格式，**没有创建CUDA上下文或验证GPU恢复执行**。此组件不能宣称full resume已实现。
7. 返回模型前再次复查所有来源、模型、checkpoint、协议SHA，防止读取过程中变更。整个链条验证的是可信生产记录及产物一致性，**不是独立重放100epoch或每条训练样本的证明**。

加载器返回明确的 `formal_e5_result=False`、`stage2_winner_verified=False`、`actual_budget_matched=False`。协议文件存在或SHA匹配不证明正式gate通过；正式launcher仍需阶段二选择和预算/数值门槛。学习式边界保持未放行。

## CPU入口与产物

仅未来有真实完整E5模型后使用。输出要求独立路径，不覆盖失败或完成检查；CPU CUDA_VISIBLE_DEVICES必须为空，使用uv冻结环境，执行前Git clean。记录解析工作点、Git、命令、模型/协议/来源指纹、实际验证范围、失败堆栈与耗时。示意命令（本次未执行；路径须替换为真实已完成的本轮产物）：

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.verify_stage3_e5_tokenizer --corpus artifacts/corpus/htp_chengdu_full_corpus_seed42 --tokenizer artifacts/runs/chengdu/ACTUAL_COMPLETED_E5_ID --paired-protocol ACTUAL_FROZEN_PROTOCOL --rule rule_gap30s --rules-config configs/stage3_e5_rules.json --output artifacts/checks/ACTUAL_E5_TERMINAL_ATTEMPT.json
```

加载器不拟合参数、不执行optimizer step、无loss计算/decoder target/GPS锚点；初始化重建仅用于核验后严格载入已训练权重。完整训练方法仍见 `docs/stage3_e5_training_protocol.md`。

## 测试证据与限制

相关三文件测试共101项通过（12.83秒，9条upstream nested_tensor配置warning）。覆盖规则/阶段/预算拒绝、100epoch摘要/码本统计损坏、权重与最终payload不一致、LR/optimizer moment损坏、RNG流不扰动、源文件指纹更改。真实原架构CPU做一次AdamW更新后保存/重载，E5 codes/text完全一致；完整加载链的合成100-manifest夹具通过，修改协议或epoch99文件均拒绝。

夹具的100epoch记录/预算为人工构造的工程输入，只有一次真实CPU更新；前99checkpoint是checksum-only测试文件。它们不属于科学实验、不写入实验看板，不代表完整数据/100epoch训练或真实GPU恢复。真实E5模型终态和GPU BF16链待正式模型完成后验证。

## 方法差异表

| 方法组成 | E5训练worker/已有I/O | 本次来源组件 | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 完整冻结trip | 相同身份契约；本次不拟合样本 | 否 |
| 视图构造与覆盖范围 | full_native，prefix另匹配 | 只认证full native来源 | 无新视图 |
| 输入特征与单位 | MBR GPS、秒、原TRAIN目标 | 不改，加载器不计算这些输入 | 否 |
| encoder/downsampling | 原三次stride2、块间因果 | 原架构严格权重加载 | 否 |
| token时间/空间支持 | 期望规则block | 显式期望rule与训练逐字段一致 | 否 |
| quantizer/codebook | RQ4/32,64,128,256/64维 | 同一state，逐epochhit检查 | 否 |
| decoder与输出时间锚点 | 原训练/生成接口 | 本组件不执行GPS解码 | 不适用 |
| 初始化与冻结模块 | 新训练后冻结 | 重建seed42核验再载入，CPU/eval/全冻结 | 加载动作 |
| reconstruction/VQ loss | 原percent+dxy+RQ | 仅核对保存loss摘要，不计算新loss | 不适用 |
| 新增loss与权重 | 无 | 无 | 否 |
| 训练数据与超参数 | 全TRAIN/100epoch/seed42 | 核验相同预算和原LR，无训练 | 执行阶段不同 |
| 评估对齐与指标 | 后续重建/码本/生成 | 仅一致性与完整性检查，无质量指标 | 证据范围不同 |

仍待完成：阶段二赢家与正式E5配对协议/门槛、实际完整E5训练、实际终态、完整导出/任务/SFT/质量与率失真评估；其余阶段三/四保持原计划。
