# 阶段二 E3-b / E3-c：路段切分、因果编码与原 RQ 重构适配

来源：[Notion 阶段二原表](https://app.notion.com/p/416c24a261be813ca2b2d65a55087051)。用户已停止独立HTP复现；本组件不恢复阶段0或H1门槛。E3-a复用两城完成的RQ和完整语料；此处实现E3-b/c需要的编码与重构，**尚不是正式实验完成**。

## 输入和切分

样本仍是一个完整冻结分区内的trip；模型批次可包含多个trip。`x[B,T,2]`为原HTP固定城市MBR归一化的经纬度，不改为速度、局部坐标或多视图特征。有效长度与右侧padding显式给出。时间戳使用秒；不插值、补端点或重排序。非有限坐标/时间和逆序时间报错，不静默丢样本。

`road_blocks`接收所选GPS视图对应的route、逐点road occurrence和时间。occurrence是路线中一次出现的位置，不能用road ID替代，否则重复走同一路会合并。E3-b每个路段出现内最多8个观测点，尾块保留；E3-c一个路段出现只保留一个块，内部暂不细切。无观测点的经过路段保留为empty块，编码器仅处理非空块，序列化时仍须保留empty道路内容。这里没有实现匹配器，也没有从全轨迹匹配缓存截prefix的接口。

每点i分配其已观察的前向到达区间 `[t[i-1],t[i]]`，首点拥有0秒。非空块`[a,b)`的持续时间为`t[b-1]-t[max(0,a-1)]`；各块和严格等于最后时间减首次时间。道路切换区间整体归给新块，不从未来时间补首/尾点支持；第一单点块和相同时间戳允许0秒。该约定不是估计真实道路入/出时刻，生成时必须另报告量化误差。

E3-c秒级16桶事先固定为`expm1(linspace(0,log1p(3600),17))`；右侧边界进入下一桶，超过上界饱和至第15桶，之后审计饱和率。第0桶代表值0；其余是log1p空间中点反变换。没有用TEST拟合桶边界。E3-b点数编码、E3-c由预测时长生成点数/时间锚点、严格交错语法及GPS解码已实现组件接口；具体规则见`docs/stage2_native_and_codec.md`。尚未运行LLM生成，不能用真实长度重构替代生成结果。

## 编码器、量化和解码

所有可训练张量复用原`RQVAE`形状，无额外context Transformer、时长embedding、位置embedding或损失头。encoder仍hidden64、channels倍率[1,2,2,4]、每级2个ResnetBlock、三次kernel3/stride2卷积、原有TransformerSA；所有卷积在每个块内部运行，不跨块。所有原注意力层在同trip内使用`key_block <= query_block`，块内双向，块间因果；不同trip隔离，padding不参与注意力或卷积。当前块可看完本块，因此前缀截止在块中间时必须重切、重编码最后开放块。闭合过去块不读取后续块。

每个块n点经过下采样得到`ceil(n/8)`个256维latent。E3-b块≤8点，因此只有一个；E3-c对这些latent作有效位置均值，压为每块一个256维向量。原256→64线性映射后进入原四层RQ：码本[32,64,128,256]×64维，欧氏距离argmin、残差相减、原训练straight-through，beta=.25。报告完整四层tuple，不能只报第一层。**均值汇聚和卷积边界改变与注意力变化同时发生，不能把差异全归因于交错格式或切分。**

解码时，64维量化和经原64→256投影后重复`ceil(n/8)`次；三次长度奇偶bit从显式n计算，原三次上采样恢复n个点。没有新增可训练位置项。每块解码器条件为其所属trip的完整给定路线：原Node2Vec128维、道路几何线性汇聚、原sinusoidal位置与4层road Transformer。路线编码只供decoder，不送入韵律encoder。decoder沿用原全部权重和dx/dy回归头、全路线progress头；每块局部执行，结果按trip/原始点索引合回。

为避免短块padding污染，适配decoder在attention后归零padding；上采样**先按每行真实奇偶长度截去重复无效尾点，再卷积**。原实现只检查batch最大长度，合成测试发现两点块单独/混批的预测最大差0.19825；修复只在适配层，上游源码与E3-a均未修改。单个8点块无压缩/边界差异时，对照原RQVAE的code和各项loss一致。

这里forward使用真实点数，仅是训练/重构接口。`percent_dist`实际是全路线累计比例的逐点增量 `p[i]-p[i-1]`，首点相对零；每块开始不能重置为该点累计比例。dx/dy是经纬度差（度），按原TRAIN统计标准化。另有`decode_interleaved`只从输出token构造长度/时间并执行原逆变换、跨块cumsum及GPS合成，已做合成输入测试；它不是实际LLM质量结果。

## 目标、初始化和预算

`L = mean_points((percent_hat-percent)^2) + mean_points_dims((dxy_hat-dxy)^2) + (1/4) Σ_j [MSE(stopgrad(z),q_1+…+q_j) + .25 MSE(z,stopgrad(q_1+…+q_j))]`。

重构在每个有效原始点上计算，长度不同的块按点数加权；RQ损失按非空块等权。无辅助目标、style或蒸馏。E3-b/c可strict加载同城完成的100epoch RQ权重，参数形状完全相同；正式初始化/可训练模块、共同token预算、optimizer/epoch/累积配置须在实际训练前冻结，目前不声称已训练。完整数据与单seed42不变：Chengdu516534/26058/60288，Porto513770/24223/59778；沿用已有分区SHA。所有拟合只用TRAIN，VAL选模型，TEST一次冻结评估。

## 强制方法变化表

| 组成 | E3-a / 原HTP | 本组件E3-b/c | 变化 |
| --- | --- | --- | --- |
| 样本物理单元 | 完整trip | 完整trip、内部拆非空块 | trip不变，内部组织变化 |
| 视图构造与覆盖 | 原完整轨迹；prefix须重编码 | 全部点唯一覆盖；匹配必须视图内重做 | 新接口约束；匹配尚未接入 |
| 输入特征与单位 | MBR归一化lon/lat | 相同；时间仅规则时长计算 | encoder特征不变 |
| encoder/downsampling | 全局注意力、跨位置卷积、3次stride2 | 原权重；卷积块内、注意力块间因果、块内汇聚 | 多项同时变化 |
| token支持 | 约8点latent，感受野全局 | b≤8点；c整个road occurrence | 变化 |
| quantizer/codebook | RQ4层32/64/128/256、dim64、beta.25 | 相同 | 不变 |
| decoder/时间锚点 | 原整体序列解码、真实长度重构 | 原权重分块解码、padding修复；已接生成长度/时间与GPS接口 | 变化，已执行合成token的GPS解码，无真实LLM结果 |
| 初始化/冻结 | 已完成100epoch同城模型 | 可无损载入；正式训练策略待冻结 | 检查时全冻结 |
| reconstruction/VQ loss | 原progress/dxy/RQ | 公式相同，RQ分母为块 | 权重不变、单位变化 |
| 新增loss | 无 | 无 | 不变 |
| 数据/超参数 | 两城完整分区seed42 | 正式完整分区不变；本次仅合成CPU检查 | 未执行数据实验 |
| 评估对齐/指标 | HTP八指标 | 正式还需原八指标、目的地、相同token预算 | 本次只工程不变量 |

## 检查与仍需完成

单测使用原尺寸结构、seed42合成权重/输入，CPU FP32；检查未来块干预、未来梯度为0、过去上下文有效、截断闭合块稳定、开放块重算、跨trip/padding不变、边界覆盖和空路段、时长加和、四层RQ反传、真实优化器单步、token重放及原8点特殊情形对照。

`stage2_component_check`加载经SHA认证的两城真实checkpoint，使用29个合成归一化点、3个非空块和合成道路几何/零目标，执行因果性/重构重放检查；恢复RQ hit counters并验证所有620个state tensor和RNG不变。只读取真实原始trip/user元数据，不读取GPS/time列，0GPU小时。这是权重复用兼容性检查，合成loss不是质量指标。

后续：完成全量native缓存和dataset接入核验、视图内map matching、前缀任务标签；接入LLM训练/生成与实际token预算核验。已完成的全量布局审计发现E3-c tuple数明显高于E3-a，不能声称预算已经匹配。冻结E3三组共同训练/平均token预算后全量单seed运行。原NotionH2门槛保留（生成平均下降≤5%，目的地不低于E3-a），目前无H2结论。
