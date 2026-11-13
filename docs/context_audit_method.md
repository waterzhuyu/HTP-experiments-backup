# 全量TRAIN的SFT长度与显存下界审计

本run仅审计允许TRAIN的文本长度，不训练/调用RQ或LLM，不生成GPS，不计算Table1/H1–H4。输入为已冻结用户留出后的train_index；所有允许TRAIN均逐条处理，不抽样、不筛掉长序列。底层parquet包含其他分区，只将TRAIN位置选入审计；核对各TRAIN原始GPS点数和time长度相同。VAL/TEST不用于最长样本选择或显存策略。

三层官方stride2卷积将N依次变为ceil(N/2)，记录每层原长度mod2，最终M=ceil(N/8)。3bits对应官方t类别，M对应完整四层tuple数。为了在100epoch模型尚训练时检查长度，每个tuple临时写成a0/b0/c0/d0；只计算长度，不把这些占位code当作真实编码或导出SFT语料。加载同一Qwen tokenizer、加入全部官方特殊词，逐词验证编码恰为单个ID；因此code数值不影响文本token数。使用原始get_parquet生成相同route/名称/出发时间/真实持续秒/路程/city cadence描述；SFT聊天模板逐字对照原prepare_chat_dataset测试，包含相同system、空think、答案和im_end，不截断、不padding。每chunk2048，CPU，无随机过程，数据切分seed20261113，既不初始化模型也不拟合参数。

完整text逐条分词后保存长度均值/分位数/最大值、目标长度、总词表大小和全部特殊词atomic校验。远端context_lengths.npz保留行位置/ID与长度，最长64个TRAIN位置仅用于后续硬件压力检查；本机/Notion仅聚合数值。不存在可被SFT入口误用的placeholder parquet。推导单个FP32 logits张量大小为microbatch×max_context×vocab×4字节，分别列1/2/4/8/16；它不是总峰值显存，未包含activation、梯度、权重、ZeRO通信缓冲或optimizer，不能单凭此结果宣称某个batch必定能运行。正式默认16×4和2epoch保持，硬件适配必须另行实测并记录。

通过标准为完整TRAIN覆盖、GPS/time长度一致、每个新增词一个ID、原formatter相等与所有统计有限；这是工程审计通过，无生成质量通过阈值。初始化/冻结模块、训练optimizer/loss/epoch、token agreement/probe/检索均不适用。将来完整真实corpus产生后还应比较真实SFT长度与本审计结果，不能用占位内容训练模型。

| 方法组成 | 官方HTP SFT文本 | 本次长度审计 | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 完整native trip | 全允许TRAIN的同一trip | 否 |
| 视图构造与覆盖范围 | 原始整trip，无多视图 | 相同，不抽样 | 否 |
| 输入特征与单位 | route/时间秒/长度/cadence与四层code | 相同条件；code值临时为0 | 内容值替换仅计长度 |
| encoder/downsampling | 已训练encoder三次stride2 | 不调用encoder，只计算相同长度规则 | 执行范围变化 |
| token时间/空间支持 | 约8点/tuple，全局感受野 | 只计tuple数，无表征结论 | 仅长度 |
| quantizer/codebook | 32/64/128/256与真实codes | 不调用量化，验证四层所有词atomic | 无量化执行 |
| decoder与输出时间锚点 | 后续从预测token解码GPS | 未执行解码，无输出时间轴 | 不适用 |
| 初始化与冻结模块 | 基座+LoRA+新词训练 | 仅加载tokenizer，不初始化模型 | 不适用 |
| reconstruction/VQ loss | SFT答案CE | 无loss/梯度 | 不适用 |
| 新增loss与权重 | 无 | 不适用 | 否 |
| 训练数据与超参数 | 全TRAIN2epoch/16×4 | 同分区1次CPU长度遍历，chunk2048 | 仅审计，无训练 |
| 评估对齐与指标 | 真实文本SFT及全TEST生成 | 全TRAIN逐ID长度与显存下界，非质量指标 | 执行范围变化 |
