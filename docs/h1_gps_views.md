# H1前缀与奇偶点视图、冻结pattern重编码组件

本组件在两城完整SFT运行期间准备，**不是正式H1实验**。源码 `src/htp_reproduction/h1_views.py`；无CLI、全量数据读取、checkpoint加载、任务标签、probe拟合或实验队列入口。正式H1仍须先完成两城阶段0和Table1检查，并由正式runner验证来源和完整分区。当前只使用合成坐标和随机初始化的原始HTP架构做CPU单测；不把工程检查加入实验看板。

## 原始点选择与时间语义

`make_gps_view(traj_id, lonlat, timestamps_s, view=...)` 的一个输入样本是按原始顺序排列的一整条native trip。lonlat为N×2经纬度度数；timestamps_s为同一N点的秒时间戳。必须有限、经纬范围合法、时间非递减；重复timestamp保留，逆序拒绝，不自动排序/插值/补点/丢样本。生产调用必须读取经过来源SHA验证的原始坐标，不能以完整轨迹解码结果、道路投影点或旧token缓存替代。N至少2是组件非空视图约束；当前官方分区最少20点，因此没有额外筛选数据。

固定规则（索引从0起）：

- `prefix80`：`indices = arange(4*N//5)`，保留floor(0.8N)个点，等价删除最后ceil(0.2N)点。边界按点数而非秒数；不把最后点补回来。该规则落实Notion目的地前缀要求；下一路段任务的标签/事件边界尚待独立定义，不因已有前缀函数声称实现完整下一路段任务。
- `even_points`：`indices = arange(N)[0::2]`。
- `odd_points`：`indices = arange(N)[1::2]`。

奇偶两视图的原始点索引互斥，合并后恰等于native索引集合；不强制共享首点或末点，所以物理起止时间通常不同，N为奇数时点数也不同。原始不等间隔仍保留；若native等间隔Δt，单视图间隔是2Δt。以后检索是同trip ID为正配对，不是声称两视图逐点同时刻；此组件不执行检索、时间对齐或任务评测。不得通过插值或补端点让两视图共享目标点。

返回的 `GPSView` 复制并只读保存所选坐标、所选时间、原native索引、原长度、trip ID和view名。原数组后续变化不会修改视图。重新构造视图会检查索引规则与长度。`input_sha256`覆盖身份/视图/原长度和所选数据字节（little-endian int64/float64）；不包含任何被移除的GPS或时间。它是当前输入指纹，不证明这些点确实来自可信原始分区，也不替代原文件SHA。

## 在量化前截断，不调用完整GPS解码分支

`encode_view_patterns(model, views, fixed_city_mbr, batch_size=64)` 要求模型各模块eval、所有参数requires_grad=False、单一CPU/CUDA device、FP32。函数不移动设备、不变更训练标志；外层仍负责空闲GPU检查、锁和真实训练checkpoint认证。prep单测设置CUDA_VISIBLE_DEVICES为空，0GPU使用。

输入批次按调用顺序保留所有 `(trip ID, view)`；同trip可有两个不同视图，但重复同一身份拒绝。末尾不足batch仍处理，不取静默交集、不丢trip。坐标先转FP32，再按来源checkpoint的城市固定MBR分别归一化，与官方stage2 collator运算顺序一致；不按各视图单独fit归一化、不裁剪到MBR。右pad0，encoder只接收 `B×max(selected_N)×2` 的坐标和 `B` 个所选长度。

**不输入**时间戳、完整长度/持续时间、完整路线、道路投影目标、desc/answer、flag/call_type、目的地或下一路段标签。原长度/点索引/时间仅随结果留作核验，不拼到P特征。按80%规则选择点本身需要知道native点数，这是任务定义，不是未知结束时刻的在线预测协议。

精确调用链为原 `model.encoder(x, lengths)` → `model.rq_pre_quant_linear(valid_latents)` → `model.rq_quant(z)`。不调用 `RQVAE.encode` 包装器，因为后者还接收完整路线、调用road encoder和GPS decoder并计算重构loss，而它们不是pattern代码的输入。未改vendor文件、参数或量化算法；实际原始encoder仍是64→128→128→256、三次stride2、无因果mask的全局注意力，量化前Linear256→64。四层梯度RQ码本32/64/128/256，欧氏最近邻、残差逐层量化，来源本应为已完成阶段0的冻结权重。

下采样有效长度 `M=ceil(selected_N/8)`，保留三个奇偶长度bit。约8点/tuple是下采样率，**每个token仍可能受整个所选视图影响**，不是独立8点块或固定秒窗。前缀视图不会接收被截掉的后缀，但本组件没有给原模型添加块间因果mask，也不能据此声称H2的因果模型已实现。奇偶视图相对native的每token物理支持变化，不按code位置强行对齐。

调用关闭autocast并no_grad。原RQ前向会计算原quantization loss但本组件丢弃该值，不反传或优化；四个codebook_hit诊断buffer在调用后（包括异常退出）恢复原值。所有参数、其他buffer、梯度及CPU RNG在合成测试中保持不变。不存在optimizer、lr、epoch、early stopping或新增损失，相关训练项不适用。

结果每view含有效 `M×4` code、3长度bit与 `P_L1..P_L4` 各64维、P64。`P_Lj = mean_m E_j[code_mj]`，`P=sum_j P_Lj`，位于RQ后投影前；按有效latent等权，无秒数加权，padding不进入均值。三位长度bit和原长度不进入P。逐层向量均保留，不以第一层替代完整tuple。结果含原始索引/时间与输入指纹，仅作远端审计。

本步**未执行GPS解码**，没有预测GPS点、时间锚点、重构米制误差、LLM输出或H1指标。相同视图/批次在CPU上与官方完整encode调用的codes及bits一致；不同硬件、batch形状的浮点归约不保证近邻边界逐位相同，未来真实运行必须固定并记录batch/device/precision。

## R分支与剩余防泄漏工作

本组件只返回P，不提供R或R+P，也不接受完整cpath。完整trip的FMM/map matching可能依赖未来GPS；从旧cpath截取前一段并不能证明因果。目的地/下一路段输入的R必须在截断GPS上独立匹配，奇偶检索每侧也须独立匹配，且匹配器只能接收该视图及静态路网。匹配方法、超参、未匹配处理、路线ID对齐/未来路段标签的定义与来源核验仍未实现/验证；不能将目前P路径的后缀不变性扩展成完整R+P任务无泄漏声明。

还缺正式全量view loader和checkpoint来源认证、阶段0门槛、真实全split重编码产物、view-local道路处理、目的地/next-road标签与probe、检索、拥堵/停车标签、START/TrajCL教师以及H1完整判断。已有完整native来源loader明确拒绝prefix/retrieval缓存，不修改其限制。

## 强制方法变化表

| 方法组成 | 既有完整native HTP特征 | 本视图组件 | 变化/范围 |
|---|---|---|---|
| 样本物理单元 | 完整native trip | 同trip的原始前缀或奇偶点子序列 | 按任务选择子序列 |
| 视图构造与覆盖范围 | 全序列 | 前floor(4N/5)或0::2/1::2，无共享端点补齐 | 时间覆盖/点密度显式改变 |
| 输入特征与单位 | MBR归一化lon/lat度 | 同单位/固定MBR；原时间仅审计 | 不加时间/标签/完整路线 |
| encoder/downsampling | 原三次stride2、全局注意力 | 同原模块，先构造视图再编码 | 只改实际可见点集，不改架构 |
| token时间/空间支持 | 约8点/tuple，完整trip感受野 | 约8个所选点，全局所选视图感受野 | 原始物理支持变化，无固定秒支持 |
| quantizer/codebook | 四层32/64/128/256，64维 | 原算法全部四层，要求冻结 | 不训练，不换EMA/初始化 |
| decoder与输出时间锚点 | 完整wrapper额外解码/算loss | 不调用road/decoder；未执行GPS解码 | 只提取与wrapper一致的P路径 |
| 初始化与冻结模块 | 阶段0 checkpoint | API要求冻结FP32；当前单测随机原架构 | 真checkpoint认证/加载未接入 |
| reconstruction/VQ loss | 原wrapper计算recon/quant | 无recon，原RQ计算quant但丢弃，无优化 | 仅移除与P无关的评测计算 |
| 新增loss与权重 | 无 | 无 | 不适用 |
| 训练数据与超参数 | 完整冻结分区 | 无训练/实际数据；API batch64可显式设置 | 单测不是全量H1 |
| 评估对齐与指标 | trip ID及R/P池化 | trip/view身份、索引、code/bits一致、后缀反事实/状态不变 | 工程证据，不是任务指标 |

## 验证记录

初次专项33项通过（9.11秒），13个警告为原始road Transformer的SiLU不启用nested tensor优化，并非错误。日志 `artifacts/checks/h1_views_component_initial.log` 与JUnit同名.xml保留。覆盖实际官方RQVAE架构和collator的FP32输入/codes/bits对照；1点最短所选视图至不同长度混合批次；完整末批身份；前缀对固定长度后缀坐标/时间的反事实不变；全局完整encoder会随后缀改变的负对照；even视图不受odd点改变；时间只影响审计不影响P；禁止完整cache和route/decoder调用；所有state_dict/CPU RNG不变、异常后hit恢复、模型和输入防误用。均为合成输入，未读取真实GPS或训练checkpoint。

提交后联合运行视图与既有H1组件检查；精确提交、命令、结果、文件SHA见 `reports/h1_view_component_check.json`。测试仅证明该组件覆盖的行为，不能代替真实来源认证或正式H1实验。
