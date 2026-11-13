# H1 全轨迹特征池化组件（尚未运行正式H1）

实现`src/htp_reproduction/h1_features.py`，提交ad7d2ef。只提供纯CPU池化函数，无实验launcher、数据读取或训练入口。18项合成fixture测试通过（5.12秒）；未提取真实数据特征、加载正式checkpoint或拟合probe。这份说明定义组件，不是H1完成报告。阶段0两城完整pipeline/Table1检查仍是正式H1前置；单种子42。

后续接口准备：来源读取见`h1_source_loading.md`；独立原始类型标签、TRAIN-only线性/两层MLP与fixed-class macro-F1见`h1_classification_components.md`。联合74项CPU合成检查通过（5.79秒），尚无真实H1运行或结论。

## 数学定义与对齐

样本是一条完整native trip。输入是官方corpus中该trip的零起始road_seq以及有效四层latent_token；不包含padding。设路线长度为L，latent位置数为M，原始道路Node2Vec表为E_R，训练后四层码本为E_1到E_4。

`R = mean_{i=1..L} E_R[road_i]`，维度128；每次路段出现等权，保留重复路段，道路ID0合法，不减1也不当padding。E_R必须是原始road_emb_128d.pt，不是RQ训练后带padding偏移的road_emb.weight。

`P_Lj = mean_{m=1..M} E_j[code_mj]`，每层64维；`P = sum_{j=1..4} P_Lj`，64维，等价于官方RQ.encode返回的量化向量在有效位置上取均值，位于rq_post_quant_linear之前。不是取第一个码，不是四层向量拼接，也不是encoder的连续z_e。`R+P = concat(R,P)`，192维；分层P_L1至P_L4分别保留供后续probe。不同组输入维数不同，probe参数量必须随实际实验记录，不能仅凭更多参数带来的差异声称信息解耦。

三次stride2使M约为ceil(N/8)，但原encoder有全局注意力；每个位置不是独立8点块。池化按有效latent位置等权，不按秒、点数或道路时长加权。路段和latent序列不做逐位置配对；各自聚合成trip向量后拼接。未追加采样类别t、真实点数、持续时间、类型标签、desc或answer；这不保证编码本身不含这些量的信息。

输入检查要求：原始E_R为有限浮点的N_road×128；四层码本分别32/64/128/256×64。code必须严格为a/b/c/d对应层的官方词，拒绝padding、层错位、越界或缺层。road和trip ID必须为非负整数，拒绝float的隐式截断；trip ID不重复，corpus ID集合与调用方expected_ids完全相等，不取静默交集。结果按expected_ids的显式顺序重排。内部复制为FP32，不修改传入权重。

## 适用范围与防止误用

该函数仅接受`view=full_native`及`travel_type/congestion/abnormal_stop`三类完整轨迹任务。目的地、下一路段、奇偶检索及TTE一律拒绝使用此全缓存接口；先截GPS/构造视图再重新编码的独立提取器尚未实现。用户提供的task/view标签检查不是端到端无泄漏证明；完整trip map matching可能携带未来信息的问题仍须解决。

正式调用方还必须读取并核验真实source checkpoint、四层码本、原Node2Vec、官方corpus、冻结split的SHA及完成状态；纯函数只校验传入数组形状/值/ID，不能辨别伪造的来源说明。新增`h1_sources.py`提供完整native来源读取及SHA/分区/路线对应校验，详见`h1_source_loading.md`；45项合成文件与池化检查通过，尚未运行真实提取。两城阶段0完成检查及正式runner仍待接入。不得把组件测试记为已完成真实特征提取。

## 专项验证

命令：`CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --frozen pytest -q tests/test_h1_features.py`。18 passed in5.12s，代码ad7d2ef。合成fixture用torch.manual_seed(42)初始化官方RQBottleneck，不训练；NumPy池化P与官方encode后均值在atol1e-7/rtol1e-6内相等。另覆盖道路0和重复路段、输入乱序后trip对齐、全部四层保留、权重未修改、非法token/ID、重复/缺失/额外trip、任务/view误用拒绝，以及改变label/条件文本/t类别不改变池化输入的计算结果。尚未运行真实checkpoint集成、全量特征提取或分类/回归/检索评测。

| 方法组成 | Notion H1要求 | 当前组件 | 是否变化/尚缺 |
|---|---|---|---|
| 样本物理单元 | 整trip或按任务构造的视图 | 仅整native trip | 前缀/检索视图未实现 |
| 视图构造与覆盖 | 前缀先截后编码、奇偶视图 | 不构造视图，拒绝上述任务 | 尚缺独立视图管线 |
| 输入特征与单位 | 路段Node2Vec、pattern码本向量 | 无量纲128维R/64维P和各层 | 来源SHA loader已准备，真实提取未运行 |
| encoder/downsampling | 冻结阶段0 RQ | 函数不执行encoder | 只实现后处理 |
| token支持 | 约8点/tuple、全局注意力 | 有效tuple位置等权 | 未改变原编码支持 |
| quantizer/codebook | 四层RQ，分别测 | 四层lookup/均值与求和 | 不更新码本 |
| decoder/GPS与时间锚点 | H1不要求GPS生成 | 未执行解码，无输出时间轴 | 不适用 |
| 初始化/冻结模块 | 已完成阶段0 checkpoint冻结 | 单测仅合成随机fixture | 真实模型尚未接入 |
| reconstruction/VQ loss | 冻结、不优化 | 无loss/梯度 | 不适用 |
| 新增loss与权重 | 线性/两层MLP任务loss | 尚无probe训练 | 待实现 |
| 训练数据与超参 | 冻结全量split、seed42 | 仅2条合成trip单测 | 不冒充实际实验 |
| 评估对齐与指标 | 内容/韵律任务及H1门槛 | ID/张量数值和拒绝逻辑 | 无任何H1质量结论 |
