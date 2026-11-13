# E5 全量实际编码导出与消费检查

原表实验名 **E5 切分**。组件新增 `stage3_e5_encoding.py`、`stage3_e5_encode_run.py` 和 `stage3_e5_encoded_source.py`。本次只有实现及合成工程测试；尚无真实E5完整训练模型，未执行生产导出，不新增实验运行卡或质量结论。原有七个阶段二队列及其固定源码不变。

## 数据与视图

样本为冻结分区的一条trip。Chengdu TRAIN/VAL/TEST=516534/26058/60288，Porto=513770/24223/59778；seed42，仅一套全量分区。每次入口必须导出全部三个split，无row limit、pilot或提前checkpoint参数。完整native使用现成earliest occurrence缓存；五个布局文件及来源须与自己的E5训练一致。重复road以occurrence区别，空road和短/单点块保留。

prefix80先取原GPS索引0..floor(4N/5)-1，再使用现有独立FMM匹配产物；不强加原末点、不插值、不从完整匹配或完整codes裁切。GPSView再次验证选中GPS/秒时间、原索引、ID及selected-input SHA；cpath/opath/occurrence须与该视图匹配。当前开放的最后一个规则块从选中GPS重新编码。未来后缀、目的地标签、完整route、percent/dxy标签不传入encoder。匹配失败仅允许no-candidate/disconnected，统一保留 `<match_failed>`、原ID/选中点数/SHA/失败类别，codes/route/块点数/时长为null；未知工程错误直接失败，不能丢行或转成正常匹配失败。

前缀边界使用所选视图自身的实际时间及已观察匹配。已有FMM可能在这个前缀内部利用整段前缀信息；本组件的因果规则保证给定该匹配时不读取未来后缀，**不声称FMM是逐点在线算法**。

## 实际模型与编码

调用 `load_terminal_e5` 认证自己的100epoch/完整TRAIN/seed42模型、显式expected rule和已固定协议文件（具体终态检查见 `stage3_e5_model_source_protocol.md`）。不以旧E3-c/原RQ checkpoint替代E5模型；road_only也要求它自己的配对完整训练来源。该加载器不证明阶段二赢家或科学放行；若阶段二赢家并非E3-c，当前实现仍需架构适配。

参数全部FP32/eval/frozen；CPU默认1线程，或显式可见的一张物理GPU。编码tensor仅为固定城市MBR归一化GPS `[B,T,2]`、长度和block_ids；时间秒/速度m/s只决定布局。模型沿用原三次stride2块内encoder、块间因果注意力及四层RQ(32/64/128/256，每层64维)，每非空规则子块一个真实完整tuple。量化器codebook_hit在finally恢复，禁用外层autocast；没有optimizer、loss、反向传播、解码或Qwen权重加载。

规则严格复用已冻结 `stage3_e5_rules.json`：停车阈值0.5m/s、速度跳变3m/s、至少2个闭合点，gap=0/15/30/60秒；road_only为None。速度由原观测Haversine米/实际正dt秒得到，dt=0为unknown保留；边界细节见 `stage3_e5_rule_protocol.md`。每点归属一个块；点i拥有进入区间，块[a,b)时长t[b-1]-t[max(0,a-1)]，全块时长和等于该选中视图跨度。无新增输入特征、码本、损失或decoder目标。

序列沿用E5多tuple duration语法：每road occurrence写一次road，随后零个或多个四层code+duration tuple；空road写empty。原16桶duration编码，规则细切不会重复route。逐行检查实际codes与parse后的代码一致、点数和为selected_points、每个实际时长与序列桶一致。整数字段拒绝bool混入，GPS/时间/量化非有限会失败。原GPS大数组不进入本地镜像。

## 容量、完整性与统计

按输入原顺序分组，最多16trip，batch_size×max_selected_length²≤2,000,000，非空块总数×最大块点数≤32,768。超过单trip容量整run失败，禁止静默丢trip或截断。

每2048条一个JSONL shard，最后一片保留全部尾部样本。逐片ID/顺序必须与真实输入一一对应，逐split唯一ID集合严格等于冻结集合；prefix的每类matching状态总数必须与已认证matching run一致。记录实际RQ tuple数量、逐层hit数组、used codes、perplexity=exp(-Σp log p)、最大码占比；分母是该split所有成功编码tuple，匹配失败数及全样本分母另列。统计不是GPS重建、生成质量或同预算比较。

除模型、分区、native、代码、uv.lock、规则/协议指纹，还固定所有matching chunk manifest、原始input.csv和每个输出、static network的manifest/来源/全部文件。导出全部split后重新SHA验证，避免只在读某片时检查、随后错过历史片被改动。所有已写JSONL也再次复查。

`E5EncodedSource`消费器需要调用者刚认证的模型provenance与source，逐字段比对同一模型/规则/协议/视图，验证源码和全部来源SHA。消费每个split时重读每行、校验语法/点数/真实code/时长桶/唯一ID并重新计算全量码本统计，与producer摘要完全比较；迭代器必须耗尽，尾部再复查所有指纹。**这是独立消费遍历的一致性检查，不是重新跑encoder的独立数值复算，也不重新计算真实GPS边界。** 后续任务runner必须耗尽全部split后再标记完成。

## 生产入口（尚未执行）

未来有真实完整E5模型才可运行；将下例占位路径换为本轮真实模型和冻结协议。CPU必须显式CUDA不可见，GPU必须锁定且启动前≤100MiB/≤1%再检查，不抢占他人任务。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage3_e5_encode_run --city chengdu --view prefix80 --tokenizer artifacts/runs/chengdu/ACTUAL_COMPLETED_E5_ID --paired-protocol ACTUAL_FROZEN_PROTOCOL --rule rule_gap30s --rules-config configs/stage3_e5_rules.json --matching artifacts/stage2_matching/stage2_chengdu_prefix80_full_matching_seed42_attempt1 --cpu-threads 1 --output artifacts/stage3_encoding/ACTUAL_E5_PREFIX_EXPORT_ATTEMPT
```

上例matching目录也须按真实run路径核对。full_native移除matching参数。入口只写remote workspace的artifacts，独立attempt目录必须不存在；记录完整Git/命令/解析规则/来源/输出SHA/进度/失败堆栈/CPU或GPU耗时。无自动重试，不覆盖完成或失败产物。代码在实际实验前必须Git提交。CLI --help仅检查入口，不产生实验记录。

## 方法差异表

| 方法组成 | 已有E5训练/I/O | 本次全量导出 | 改变 |
| --- | --- | --- | --- |
| 样本物理单元 | 冻结完整trip训练 | 同trip native或原始prefix80视图 | 增加完整前缀导出 |
| 视图与对齐 | native原occurrence | native不变，prefix独立匹配及hash | prefix禁止native切片 |
| 输入特征/单位 | MBR GPS；秒/速度决定边界 | 相同，仅所选GPS实际入模 | 无新增特征 |
| encoder/downsampling | stride2三次、块间因果 | 同一冻结模型 | 无 |
| token时间/空间支持 | road内规则块 | 相同；前缀开放块重新计算 | 不裁旧codes |
| quantizer/codebooks | 4层32/64/128/256×64 | 同一真实已训练码本 | 无 |
| decoder/输出锚点 | 原percent增量和dxdy | 未执行解码，无生成时间锚点 | 不适用 |
| 初始化/冻结 | seed42完整训练 | 认证终态后全冻结FP32 | 执行阶段不同 |
| reconstruction/VQ loss | 原完整训练目标 | 无loss计算 | 不适用 |
| 新增loss及权重 | 无 | 无 | 无 |
| 训练超参数 | 全TRAIN100epoch | 无训练，完整三个split编码 | 不适用 |
| 评价/指标 | 后续正式质量比较 | 覆盖、文件/码本统计、消费一致性 | 非质量结论 |

测试使用合成少量trip、真实原尺寸CPU encoder和RQ；不代表全数据导出或正式E5实验。需核验的重点包括前缀后缀/标签扰动不影响实际输入和codes、无细切与旧E3-c一致、全失败不forward、异常恢复hit、原生目标污染无影响、全ID/failure分母/容量/语法/SHA/统计损坏拒绝。完整E5训练、生产导出、任务语料/SFT/生成/质量和正式同预算判断仍未完成。
