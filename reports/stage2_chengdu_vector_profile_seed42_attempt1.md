## 实际结果：失败，非正式H2

独立ID：`stage2_chengdu_vector_profile_seed42_attempt1`；Git `d7c22d16ba9dd12417208ed13a715e1081423ef6`。完整TRAIN身份核验通过后，E3-b的旧实现forward/backward已执行；新实现首次前向在CUDA BF16→FP32 LayerNorm输出回填处失败。E3-c配对和容量检查均未执行，不能记录耗时改善或质量结论。总wall time 22.100 秒；GPU专用累计计时未持久化，记为未测，不以wall time替代。未执行optimizer更新。

错误：`Index put requires the source and destination dtypes match, got BFloat16 for the destination and Float for the source.`

旧逐块slice-copy自动把FP32转回BF16，新advanced index_put须显式转换。修复遵循旧语义；首轮run.json/log完整保留，重试另开attempt2。前期69项CPU测试没有覆盖CUDA norm升精度，已新增对应回归用例。

来源checkpoint SHA256：`668865ae905e7012829e56ecb51101252e8745d3c08930d816d685792fe52590`；全TRAIN 516534。完整source SHA、配置、选择的64条ID、每条长度和TRAIN normalization均保存在同ID的reports/results JSON；前8条200点轨迹是配对负载，非缩小正式训练。

远端输出：`/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_vector_profile_seed42_attempt1`；日志：`artifacts/queues/stage2_chengdu_vector_profile_seed42_attempt1/worker.log`。

```sh
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --frozen python -m htp_reproduction.stage2_vector_check --city chengdu --gpu 0 --output /workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/stage2_chengdu_vector_profile_seed42_attempt1
```

模型仍为原HTP hidden64、channels[1,2,2,4]、每级2个Resnet块、3次stride2、7层原attention；RQ 4层[32,64,128,256]×64维、beta.25；原Node2Vec128和4层道路Transformer、原percent/dxy头，无新增参数。工程检查全部可求导，optimizer/scheduler/学习率/epoch/clip均不适用（不更新）。


本轮是阶段二工程检查，不是H2训练或质量结论。完整数据、seed42和旧复现停止约束不变。比较基准为Git `d63ba00b37fe06996a35935fa17ffd59b68a37d6` 的逐块编码实现，冻结副本保存在 `tests/stage2_loop_reference.py`，运行前与Git对象逐字校验；原HTP源码未改。

## 改动与不变量

原实现逐trip/逐block提取GPU长度，拼接有效位置，再逐block回填。新实现先对有效点和block起点做张量索引，得到owner/slot/start/length；按trip累计长度构造scatter/gather位置。每个分辨率只建一次注意力mask，两个同分辨率attention复用。索引复制只覆盖真实位置；padding的任意ID/NaN不参与。剩余的动态shape读取次数随分辨率而不是block数量增长。无参数增删，原road encoder、RQ、decoder、损失和dropout均保持。

注意力仍为同trip内 `key_block <= query_block`，块内双向、块间因果，不跨trip。padding query临时允许有效key以免softmax全mask，结果随后丢弃。每层仍保留原TransformerSA的两次norm和外层残差。输出排列、奇偶bit、闭合前缀不变性保持；仍不能把原全轨迹匹配缓存用于prefix任务。

## CPU检查

`tests/test_stage2_vectorization.py`对比冻结参考：不连续输入存储、三条变长trip、singleton/长块、NaN padding；精确比打包metadata和输入梯度。原尺寸TransformerSA及完整encoder在dropout0/.1下同步随机状态，精确比前向，比较每个参数梯度；完整encoder梯度预设atol2e-6/rtol2e-5。已有因果、跨trip、prefix、RQ反传、GPS语法/解码和原collator一致性检查继续执行。

## 真实GPU工程协议

命令：`CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --frozen python -m htp_reproduction.stage2_vector_check --city chengdu --gpu 0 --output artifacts/checks/stage2_chengdu_vector_profile_seed42_attempt1`。

认证完整冻结TRAIN516534条后，按点数降序稳定选最长64条；前8条作配对，前16/32/64条作容量检查，ID和原始行号写run.json。选择不使用标签或TEST。此局部输入仅用于工程负载，正式实验仍须全量。原两城baseline资产不重跑。

两实现共享同一个原100epoch Chengdu RQ参数，所有参数可求导；不执行optimizer更新、无scheduler/clip、没有新增训练权重。BF16 autocast、FP32参数、seed42，每次前向前重置dropout随机状态。初始化轮捕获真实code、percent/dxy、point mask、loss和所有参数梯度：前向必须逐值一致，GPU梯度预设atol2e-5/rtol2e-4，并记录实际最大差和精确相等数量。然后交替运行3轮旧/新forward+backward，以CUDA同步后的wall time中位数比较，模型初始化与CPU拷贝不计入配对耗时。容量检查每个shape预热1次、实测3次，报告峰值allocated显存；尚未包括optimizer状态、数据加载与长期训练开销，不直接当作最终epoch ETA。若容量触顶，保留OOM记录，停止更大的microbatch，不重试或伪称该点完成。

使用逐GPU锁，初始与CUDA分配前都要求显存≤100MiB且利用率≤1%。独立attempt不覆盖旧结果；工程模型不作正式训练初始化。不做GPU间争抢或结束别人任务。

## 方法变化表

| 方法组成 | 参考逐块实现 | 本轮向量化 | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | 完整trip内部路段块 | 相同，工程选择最长TRAIN负载 | 模型单元不变 |
| 视图与覆盖 | full_native全部点 | 相同；无prefix/删点 | 不变 |
| 输入特征与单位 | 固定MBR归一化lon/lat；目标Δp和度单位dxy的TRAIN z-score | 相同 | 不变 |
| encoder/downsampling | 原卷积块内、三次stride2、块因果attention | 相同参数/运算；索引批量复制替换Python循环 | 仅数据组织优化 |
| token支持 | E3-b路段内≤8点；E3-c整road occurrence | 相同 | 不变 |
| quantizer/codebooks | RQ4×[32,64,128,256]，dim64，beta.25 | 相同 | 不变 |
| decoder与时间锚点 | 原模块分块重构，真实点数/原观测锚点 | 相同；此检查未执行生成GPS解码 | 不变 |
| 初始化/冻结 | 同城完整100epoch权重 | 配对共用，全部可求导，无权重更新 | 不变 |
| reconstruction/VQ loss | 有效点Δp MSE+dxy MSE+按块RQ loss | 相同，配对输出与梯度核验 | 不变 |
| 新增loss | 无 | 无 | 不变 |
| 数据/超参数 | seed42、BF16/FP32、dropout.1 | 相同；配对8，容量16/32/64；不执行optimizer | 不变 |
| 评估对齐/指标 | 代码/输出/参数梯度，耗时和峰值显存 | 对同一位置逐值/预设梯度容差比较 | 工程指标，非正式质量 |

正式训练仍需冻结初始化、有效batch与原优化器日程；真实平均token或推理预算匹配、视图内匹配、LLM闭环尚未完成，不据此认定H2成立。

