# E5 完整任务语料与独立终态核验

原表实验名 **E5 切分**。在自己的E5完整模型和实际编码产物之后构建两种独立任务：given_route生成、prefix80目的地预测。本组件新增 `stage3_e5_task_corpus.py`、`stage3_e5_task_source.py`、`verify_stage3_e5_task_corpus.py`。本次仅实现并以合成工程夹具测试，尚无真实E5完整模型/生产语料/生产终态，不新增实验运行卡。没有启动LLM训练或GPS质量实验。

## 数据、来源与两种样本

每行是一条冻结trip；Chengdu TRAIN/VAL/TEST=516534/26058/60288、Porto=513770/24223/59778；seed42，全部三个split，既有完整分区不变。无抽样、row-limit、pilot、删失败或截断模式。每个城市/规则/任务/attempt单独输出，不混入旧E3或取消的HTP复现产物。

先调用已实现的完整E5模型来源认证：明确自己的100epoch模型、规则名/全部阈值、paired protocol路径与SHA（见 `stage3_e5_model_source_protocol.md`）。只有与该模型provenance逐字段一致的完整E5导出可读取；不是把原RQ/旧E3-c权重换个名字当成E5。所有已冻结split/模型/输入/源码/输出都进入证据链。认证会加载RQVAE权重用于检查，但本任务准备不执行RQ forward；不加载Qwen权重。

given_route：读取原始全量语料的 `traj_id,desc` 两列，**不读取或接受旧answer列**。按traj_id关联对应full_native E5行，逐occurrence检查编码route与公开description中的原始route完全一致；保留所有原公开条件（包括日期/时段、道路信息和预计时长），仅将最后任务指令换为与阶段二相同的统一生成请求。答案为自己实际E5 codes序列，可一road occurrence多个duration tuple，空road保留。原条件若本身包含完整trip信息，在此任务中仍作为公开条件；不能将其传到目的地任务。

destination：只读取自己的独立重匹配prefix80导出，前缀原索引是0..floor(4N/5)-1；其重新匹配/重编码/开放尾块支持由已认证导出保证，见 `stage3_e5_encoding_protocol.md`。先验证每行真实codes、route、点数、时长桶、selected_input SHA并生成所有prompt，随后才单独读取按ID排序的目的地road label向量。提示与阶段二完全相同：
```text
Predict the destination road from the observed trajectory prefix.
Observed trajectory: [本行实际E5序列或共同match_failed标记]
Output one road token.
```
不读取原完整description、未来route/GPS/总时长/终点坐标来构造prompt。独立标签沿用完整原匹配opath[-1]，真实终点GPS仅留在远端独立label产物供后续距离评价；本组件不读取它构造token样本。传入自定义labels路径也会原样记录并在终态复核时重用，不暗中换回默认目录。匹配失败统一保留 `<match_failed>`、原ID和类别，仍监督实际独立目的地标签；未见TRAIN类别不丢弃。

## 词表、精度与监督边界

复用阶段二的原Qwen3-1.7B tokenizer、SYSTEM和assistant模板，以及同一有序共享额外词表。原HTP符号/道路token在前，29个共享扩展在后；E5不新增codebook或token种类。检查全部符号单独、重复相邻和整个字母表串接均是atomic，新增ID顺序一致。只保存tokenizer及小词表元数据，不复制LLM权重。

RQVAE输入/结构/初始化不在此处变化：原固定MBR GPS、三次stride2块内encoder/块间因果、4层RQ(32/64/128/256，每层64维)，token支持仍是road内规则块，时间秒及速度m/s只用于切分；规则为停车≤0.5m/s变化或速度跳变≥3m/s、最少2闭合点、gap0/15/30/60秒。当前worker仍支持E3-c架构，正式阶段二赢家若不同须适配。本组件仅消费编码，无可训练参数、optimizer、学习率、训练epoch、损失或decoder；源模型要求全冻结FP32检查，文字处理CPU1线程。

沿用显式assistant prefix（包含固定空think段）+实际answer+`<|im_end|>`。分别tokenize前缀/target，再确认整串恰好为二者拼接；不通过搜索首个think标记确定监督起点。完整prefix全部mask=-100，只监督answer和EOS；后续TaskCollator右padding的attention_mask=0且label=-100。prefix参与未来模型forward不等于监督prompt。本次不计算CE或优化。上限取原Qwen config中的max_position_embeddings；超过容量整run失败，不截断、不丢样本。

用实际tokenizer检查答案长度：given_route精确为3+2×road occurrence数+empty road数+5×非空块数（含EOS）；destination恰为1个road+EOS=2token。多tuple只延长该road的韵律部分，不重复公开route。长度统计是完整保存语料成本，不是实际生成token/时延，不证明公平推理预算。

## 全量写入与读取

导出顺序可能不同于冻结排序ID，关联公开条件/独立标签时必须按ID匹配；保存保持导出原顺序。每1024行一个zstd Parquet，最终不足1024行的尾片完整保留。schema沿用阶段二：traj_id/prompt/answer/input_ids/prefix_tokens/target_tokens/match_status，整数token IDs而非占位code。每split唯一ID集合必须等于全量冻结集合；所有matching状态计数与源导出相同。

run记录自己的kind=`stage3_e5_full_task_corpus`、variant=E5，不伪装成E3-c。记录Git、完整命令、解析规则、自己的模型/协议/导出provenance、原条件和独立标签路径、tokenizer、完整split、所有source/code/output SHA、分区状态/计数、prefix/target/context长度均值/最小最大/分位数、耗时和局限。来源、所有标签输入输出与文件指纹末尾再检查。

`E5TaskCorpus`认证独立的E5 manifest、实际模型/规则/任务/完整分区、全部文件列表和SHA；复用原Parquet schema/ID/显式边界读取实现。逐行检查token范围、context、答案语法/atomic长度与合法matching状态，迭代器耗尽才确认完整覆盖并重新核验指纹。不得只看manifest绿灯。

## 独立终态入口

终态命令必须由调用者显式给期望E5模型/规则/协议，不能仅信待检查语料自己声明的模型。重新认证完整E5模型和export，再独立遍历每个split：
1. 从原base重新构建Qwen共享tokenizer，并与保存的完整词表、special_tokens_map和backend JSON精确比对；核对原context和base文件SHA。
2. 重读公开原desc或记录的独立label路径，重新按ID关联同一真实编码，重建prompt和answer。
3. 对全部行用新构造的base tokenizer重新分词、重建答案边界，与保存的整个Parquet行逐字段完全比较。
4. 重新计算每个split的唯一ID、所有失败类别及prefix/target/context统计；并耗尽语料与编码两条迭代器，拒绝漏片/多片/重复、未消费的尾部。
5. 结束再复查所有源、code、模型和输出SHA，记录实际核验范围和完整分母。

这是一遍独立消费/任务重建，不是独立复算RQ encoder、GPS切分或FMM。源模型完整训练来源认证也不是训练全历史重放。所有数据、token数组、Parquet与模型留4090s。单测中的完整流程使用小型合成三分区和真实原尺寸CPU RQ/Qwen tokenizer，源完整模型与label reader由夹具替代；它不代表真实全量语料/100epoch训练/科学结果。

## 命令（未来真实产物齐备后运行，本次未执行）

先Git提交，uv冻结环境；输出必须为remote artifacts下全新attempt，失败堆栈保留、不覆盖、不自动重试。示意路径ACTUAL_*须换为自己的真实完成产物。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.stage3_e5_task_corpus --city chengdu --task given_route --tokenizer artifacts/runs/chengdu/ACTUAL_E5_MODEL --paired-protocol ACTUAL_FROZEN_PROTOCOL --rule rule_gap30s --rules-config configs/stage3_e5_rules.json --encoded artifacts/stage3_encoding/ACTUAL_E5_NATIVE --model /workspace/guozuyu/htp_models/Qwen3-1.7B --output artifacts/stage3_tasks/ACTUAL_E5_GIVEN_ROUTE_ATTEMPT

CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --frozen python -m htp_reproduction.verify_stage3_e5_task_corpus --corpus artifacts/stage3_tasks/ACTUAL_E5_GIVEN_ROUTE_ATTEMPT --tokenizer artifacts/runs/chengdu/ACTUAL_E5_MODEL --paired-protocol ACTUAL_FROZEN_PROTOCOL --rule rule_gap30s --rules-config configs/stage3_e5_rules.json --output artifacts/checks/ACTUAL_E5_TASK_TERMINAL_ATTEMPT.json
```

destination替换task/独立prefix80 encoded/output，并明确labels路径；Porto替换city及各源产物。生产SFT入口/队列仍待E5适配，不能直接传入固定E3-a/b/c的旧runner。

## 方法差异表

| 方法组成 | 阶段二同任务 | 本次E5语料 | 改变 |
| --- | --- | --- | --- |
| 样本物理单元 | 冻结完整trip及任务 | 同一完整分区trip | 无 |
| 视图与对齐 | native / 原GPS prefix80重匹配 | 同样视图，认证自己的E5编码 | 代码表示 |
| 输入特征与单位 | 相同公开条件/前缀token | 相同；不注入终点GPS/标签 | 无 |
| encoder/downsampling | 对应E3模型编码 | 本组件不forward，源E5沿用原E3-c结构 | 本阶段不适用 |
| token时间/空间支持 | 非空road一tuple或块 | road内规则多tuple/duration | E5变量 |
| quantizer/codebook | 原4层RQ | 同尺寸自己的已训练E5码本 | 自己的权重来源 |
| decoder/输出锚点 | 此准备不解码 | 未执行解码 | 不适用 |
| 初始化/冻结模块 | 准备只加载tokenizer | 模型终态认证全冻结，文字处理 | 无参数更新 |
| reconstruction/VQ loss | 不计算 | 不计算 | 不适用 |
| 新增loss及权重 | 无 | 无 | 无 |
| 训练数据/超参数 | 全三split，后续全TRAIN SFT | 相同，CPU1，无训练 | 不适用 |
| 评价对齐/指标 | 全ID/边界/成本 | 全ID/失败/逐行token重建 | 非质量结论 |

正式E5实验仍需阶段二配置固定、公平预算和数值判据、自己的完整训练与生产导出；完整SFT/生成/GPS质量、率失真和其余阶段三/四尚未完成。工程实现与旧pilot/正式假设结论分开。
