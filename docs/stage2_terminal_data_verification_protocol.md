# 阶段二完整成本与任务语料终态核验

这是已有实际运行的产物核验和训练读取接口，不增加研究实验ID，不是SFT、LLM生成、GPS解码或H2结论。两城完整冻结数据、单seed42不变。原始数据、token数组、文本parquet、模型权重只在4090s。

## 成本审计

生产实现Git `aecfc7d70b308401216dcbfca629956856e08d2e`；核验实现提交 `99276b632edf132a26cbd2f58e6f1d395ee45510`。Chengdu实际核验运行使用该提交，Porto实际核验运行时HEAD为 `b93fe41084bb8ca0aa874c34d72d24369b96e7df`，核心核验代码未变化。分别全TRAIN516534/513770条。完整数据方法见 `stage2_text_budget_protocol.md`。

重验完整原RQ/corpus/分区/原始数据来源、全部生产代码与uv.lock、基础tokenizer文件、native cache、全部输出SHA。重新加载保存的共同词表，验证全部新增符号的顺序、ID和单独/相连原子性。核验16列完整唯一trip数组，按实际tokenizer校准旧格式每tuple8个文本token、常数4（含EOS）；新格式逐行 target=3+2*道路occurrence数+empty数+5*RQ tuple数。核对context=prefix+target，a tuple数=ceil(native点数/8)，c tuple数=非空道路occurrence数，b tuple数不小于c。完整统计量和attention计数代理值由数组重算，不运行LLM。

| 城市 | a回答token均值 | b回答token均值 | c回答token均值 | b/a | c/a |
|---|---:|---:|---:|---:|---:|
| Chengdu | 65.075089 | 163.858559 | 159.455819 | 2.517992 | 2.450336 |
| Porto | 50.372875 | 236.102783 | 235.080020 | 4.687102 | 4.666798 |

两城全部行核验通过；三组超模型context容量40960的行均0。统计的是真实共享文本tokenizer的长度，b/c临时零码只用于已证明原子符号的计数，未保存为SFT答案。这不是真实新模型生成时长或GPU预算。相同平均token条件当前不成立；原文允许的相同推理预算路径尚须真实模型VAL实测与预先固定的公平比较协议。不能靠相同长度上限、padding、丢点、截断或人为减慢对照宣称匹配。没有据此判定H2质量成立或不成立。

## 任务语料消费与逐条核验

读取端与核验实现Git `ac7bbd921df5ff7bd869a426012adaafe51c7829`。真实Chengdu核验运行使用该提交；Porto核验使用后续 `b93fe41084bb8ca0aa874c34d72d24369b96e7df`，核验源文件相同。源任务语料Git `7f7b2ea15339d891be35b246f31091358b521503`；方法见 `stage2_task_corpus_protocol.md`。

`TaskCorpus` 只接受completed、匹配city/variant/task/seed42、完整三split的manifest；认证所有来源、代码、tokenizer与输出SHA，拒绝缺失/多余文件、越界路径、错误schema、不完整分片、重复或跨split ID、错误词表范围/上下文长度。1024行一片；一个样本仍为完整trip任务，不发生采样。

终态核验重新读取原始完整真实答案；given_route保留官方路线与公共条件，b/c必须join真实编码且路线一致；destination先从prefix构造输入再join独立道路标签。逐条重建prompt/answer，实际tokenizer重编码prefix、answer+EOS和完整串，逐字段比较存盘文本、IDs、边界和match_status。所有split的统计、状态计数和完整唯一ID再次核验。TRAIN通过trip_id join完整成本审计数组，逐行比较prefix、target、context计数；native审计顺序与任务分片顺序可不同，不按行号盲比。完成后重新核对来源与产物指纹。未执行解码。

每个核验输出JSON记录独立命令、HEAD、真实耗时、源experiment ID/源Git、manifest SHA、所有核验产物SHA、每split计数与结论。工程错误保留独立失败JSON/log，禁止覆盖；不把观察超时记成失败。

## SFT数据接口（尚未启动训练）

实现Git `b93fe41084bb8ca0aa874c34d72d24369b96e7df`。`VerifiedTaskDataset` 先验证属于同一源manifest的passed终态报告；given_route必须有完整TRAIN成本交叉核验。每次首次读取分片重验SHA，使用紧凑Arrow token列缓存，默认缓存上限为完整split的已知分片数；只将当前样本转Python list，避免全量Python token对象及随机访问时反复解压全片。可配置较小LRU容量，但正式随机训练应根据实测RAM决定，避免I/O抖动。

实际返回input_ids、attention_mask=1及labels：完整assistant前缀全部-100，实际answer+EOS为原token ID；不把prompt纳入监督。下游TaskCollator右侧用EOS padding，attention=0、labels=-100。所有trip均保留；没有新增模型、loss或优化器。

`full_epoch_update_indices` 用CPU torch.Generator、seed=42+epoch（epoch从0开始）生成完整randperm，一次optimizer update按最多64条分组；尾组保留，不drop_last或复制。计划microbatch2/累积32/2epochs保持，实际训练循环尚未接入，不能据此宣称训练覆盖已经发生。Chengdu每epoch8071次update，末尾54条；Porto每epoch8028次update，末尾42条。梯度归一化、optimizer/scheduler、模型加载、checkpoint与恢复仍须在新训练器实现和验证。

## 逐项差异表

| 方法组成 | 已完成的任务语料/成本审计 | 本次核验与读取接口 | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 完整trip、每任务一行 | 同一完整trip、全部唯一ID | 否 |
| 视图与覆盖范围 | 全native给定路线；prefix80目的地接口 | 读已有真实视图，不重新裁剪/插值/抽样 | 否 |
| 输入特征与单位 | 已保存prompt/answer和int32 token ID | 相同文本/ID；不读取GPS作为模型输入 | 否 |
| encoder/downsampling | 来源中已认证的原/新RQ | 不运行encoder，仅认证来源 | 不适用 |
| token时间/空间支持 | 原RQ全局stride8；新b道路内≤8点；新c道路occurrence | 不改支持；成本核验全行符号计数 | 否 |
| quantizer/codebook | 来源实际完整RQ tuple | 不训练、不重新量化 | 不适用 |
| decoder/时间锚点 | 本步骤未执行解码 | 未执行解码 | 不适用 |
| 初始化/冻结模块 | CPU文本tokenizer，无LLM权重 | 不加载模型、无可训练参数 | 不适用 |
| reconstruction/VQ loss | 无 | 无 | 不适用 |
| 新增loss/权重 | 仅记录未来answer监督边界 | 保持边界，无loss执行 | 否 |
| 训练数据/超参数 | 完整三split，seed42，CPU准备 | 数据相同；提供未来完整shuffle/update分组，尚未训练 | 仅工程接口 |
| 评估对齐/指标 | 唯一ID、token数、源输出SHA | 全行实际重编码、监督边界、按ID成本交叉核验 | 新增独立产物检查 |

测试：终态成本8项；任务读取/核验与已有构造组合31项；SFT读取/完整epoch与任务读取组合22项；改为Arrow缓存后8项SFT读取测试复测通过。全部为代码测试，不新增实验运行记录。新训练、实际推理预算和正式H2仍待完成。
