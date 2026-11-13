# 阶段二完整数据接入、交错语法和生成解码

本文件补充`stage2_causal_blocks.md`。对象仍为原Notion的E3-b/E3-c；实现准备、真实完整数据审计、合成token解码与LLM生成结果分别记录。没有恢复阶段0，未启动多seed或缩小正式数据。

## 完整native布局审计

读取原`cpath/opath/time`及身份元数据，按已有TRAIN/VAL/TEST位置分区逐行覆盖，未读取GPS做模型拟合。将opath连续相同road ID压成观察run，在cpath中分别找严格递增的最早、最晚匹配位置；两者相同才标唯一。loop/重复道路不靠road ID去重。所有无观察的道路仍保留。所有统计分split保存，TEST仅作格式完整性描述，不用于拟合阈值。

代码076c08c；两城共1,200,651条，339.612秒、0GPU小时；无非法行，无丢样本。Chengdu各split均唯一，Porto TRAIN/TEST各1条歧义、VAL0。两条原path_percent都出现非单调及road不一致，不能用它作为无歧义裁决。native缓存同时保存earliest/latest与歧义flag，默认earliest（审计前已定义的确定性规则）；不宣称两条真实occurrence已恢复。不能把这个全轨迹匹配缓存用于prefix。

| TRAIN统计 | Chengdu | Porto |
| --- | --- | --- |
| trip数 | 516534 | 513770 |
| 总点数/总road occurrence数 | 2.257525 | 0.974505 |
| 逐trip点/road比的均值 | 2.383403 | 1.032288 |
| 空road occurrence占比 | 21.6813% | 43.1884% |
| Δt中位数/99分位秒 | 10 / 31 | 15 / 15 |
| E3-a平均RQ tuple | 7.634386 | 5.796609 |
| E3-b平均RQ tuple | 20.860847 | 25.211519 |
| E3-c平均RQ tuple | 19.980299 | 25.006966 |

**上述tuple数不相等，不能当作相同平均token预算。** 描述性结构token计数还没有计入原格式分隔符、自然语言和任务prompt；后续必须用实际扩展词表逐项计数，再冻结公平比较方案。不能用padding或相同max_new_tokens冒充相同有效token数。

Porto按总点/road口径小于1，触发原方案D4短路段处理。已有可选`merge_empty_predecessors`：把零点道路并入之后首个非空路段片段，最后的空尾部单独保留；顺序和所有road ID、所有非空RQ tuple/时长均不变。它减少empty/seg开销，**不会解决RQ tuple数差异**。这是显式序列化策略，不能隐含改动两城定义或宣称预算已匹配；正式配置与消融仍需冻结。

## native缓存与dataset

`stage2_native_cache`核验完整源链/冻结分区、原GPS有限值/点数/time/opath对齐、cpath容量≤512，再保存全raw行的offset、earliest/latest occurrence、ambiguous flag和route SHA。缓存不复制GPS，原始GPS与大文件仅远端。dataset校验缓存SHA和源链、原processed pickle SHA，按完整冻结split读取；每条都校验trip ID、GPS/time/target点数和route SHA，不允许自动缩成有效子集。入口显式要求`view='full_native'`，prefix/parity一律拒绝。

`collate_native`保留原HTP的两维经纬度、固定MBR、TRAIN z_score、原route几何/Node2Vec接口。`percent_dist = p[i]-p[i-1]`且首点相对0；不能在新块开始重置累计比例。dx/dy是经纬度差，单位度，不是米；按原TRAIN统计标准化。切块只改变block_ids/布局，逐点目标不变。归一化先使用原Python双精度MBR差再转FP32，避免先将bounds舍入FP32后相减造成偏差。对照原collator逐tensor检查完全一致，原记录不被原地修改。

## 明确的交错语法

序列为`<traj> (<seg> <road_ID>... (RQ_tuple length_token)+ | <seg> <road_ID>... <empty>)* <end>`。RQ tuple保持4个原码本token，前缀a/b/c/d，对应32/64/128/256；没有把tuple隐含压成一个新词。一个片段可列多个原road ID，为D4预留显式片段表示；未合并时每个seg仅一个road ID。

E3-b长度为`<n_1>`至`<n_8>`，一段可有多个≤8点块；E3-c长度为`<dur_0>`至`<dur_15>`，每个非空片段恰一个RQ tuple。空片段无code、无length，至少有一个非空片段。parser严格检查封套、顺序、码范围、原road词表/512容量与给定路线一致性；不静默修复、不丢非法输出。

## 只由输出token生成时间与GPS

输入仅ID、生成文本、公开起始时间及可选给定路线。真实GPS/时间数组/点数不能传入；输入字段白名单会拒绝。cadence须来自公开条件或TRAIN审计（两城中位数10/15秒），点数上限显式传入，超限报错而不截断。

E3-b采用预测n，整trip按cadence均匀生成时间。E3-c取固定桶代表秒数D，intervals=`floor(D/cadence+.5)`；首个非空块含起点，n至少1，D>0时至少2，时间均匀覆盖[0,D]；之后n=`max(1,intervals)`，时间落在累计区间的1/n至终点。D=0可导致相同时间戳，单独报告duplicate_time_intervals，不借真实时间修复；物理速度指标需明确处理，空间八指标不靠时间变换。

原四层codebook向量求和→原decoder分块输出归一化Δp/dx/dy→按trip拼回→原逆标准化/cumsum/abs/clip/route LineString插值→叠加经纬度偏移。原GPS逆变换代码通过既有AST接口执行。预测progress可能把点分配到该token片段以外的道路，额外报告`segment_road_agreement`；不强行clamp进指定道路后再宣称原回归头不变。给定的完整路线可作为生成decoder条件，但绝不进入prefix的输入缓存。

## 12项差异表

| 组成 | 原HTP/E3-a | 本次新增 | 变化 |
| --- | --- | --- | --- |
| 样本单元 | 完整trip | 同完整trip，所有冻结行验证 | 不缩样本 |
| 视图构造 | 原完整轨迹 | native-only；拒绝prefix缓存 | 新保护，匹配未实现 |
| 特征/单位 | MBR lon/lat；Δp；度偏移 | 原样、同TRAIN归一化 | 不变 |
| encoder/downsampling | 原结构 | 本轮复用上一组件 | 本轮无新模型修改 |
| token支持 | 约8点 | b点数长度；c道路/显式秒 | 语法与时长变化 |
| quantizer | 四层RQ | 同4个token与容量 | 不变 |
| decoder/时间 | 原全轨迹回归/奇偶长度 | 从输出token得到块长度/时间，原GPS逆变换 | 变化；合成端到端测试 |
| 初始化/冻结 | 原已完成RQ | 测试合成seed42权重；未训练模型 | 非质量实验 |
| reconstruction/VQ | 原Δp/dxy/RQ | 原目标tensor完全相同 | 训练数据接口不变 |
| 新增loss | 无 | 无 | 不变 |
| 数据/超参数 | 原完整分区seed42 | 审计/缓存全部行，CPU；无optimizer训练 | 预处理，不是pilot |
| 评估口径 | 原八指标 | 格式/完整性、合成GPS有限、原collation相等 | 没有正式H2结论 |

实际命令、Git、文件SHA、完整行数、检查结果和限制保存在`reports/stage2_native_and_codec.json/md`及NotionE3-b/E3-c卡。还需全量dataset检查、prefix视图内匹配/标签、实际词表预算与LLM训练/生成集成；未完成项不计为正式实验。
