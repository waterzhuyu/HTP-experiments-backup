# H1完整native特征的来源校验组件

本项是阶段0等待期间的接口准备，不是正式H1实验。`h1_sources.load_full_trip_features(corpus_path, split, task=..., view='full_native')`读取现有冻结产物、在CPU做均值池化并返回数组与来源信息，不写文件、不拟合probe、不运行encoder/decoder或LLM。没有CLI或队列入口。正式runner仍须在两城完整阶段0及Table1检查之后接入，本loader本身不证明这个前置完成。

## 读取与身份对应

仅接受原生完整trip的travel_type/congestion/abnormal_stop任务；prefix、目的地、next-road、奇偶检索及TTE在文件读取前拒绝。对每个调用，只返回一个完整split；没有limit、子集交集或自动丢样本。固定正式人口：Chengdu TRAIN/VAL/TEST为516534/26058/60288；Porto为513770/24223/59778。

1. corpus必须completed、official_frozen_corpus、smoke_rows0、seed42及三个完整计数；工程64行切片不可进入。
2. 来源RQ的run、stage1_config、corpus记录三方city/config/revision对应。要求100epoch、完整TRAIN、world4/global2048、seed42、无smoke，优化步数为100×ceil(TRAIN/2048)。checkpoint实测SHA须同时等于训练、语料及passed终态核验记录。
3. prepared记录必须completed、同city、同完整人数、split_seed20261113，且与corpus保存的数据准备记录逐字段一致。三个index.npy各自SHA须等于prepared及RQ训练冻结SHA。
4. 原始traj.parquet和原始road_emb_128d.pt均须匹配prepared来源SHA。parquet只读取traj_id/user_id/cpath，不读取geometry、timestamp、flag、call_type或语言模型desc/answer。三个index仍是raw parquet位置索引，先验证非负整型/范围/计数、无交叠且完整覆盖raw，再取对应trip ID并按ID升序输出。raw ID唯一、非负整数；TRAIN/VAL用户零交叉。官方TEST可能共享TRAIN用户/道路，不声称用户或道路留出泛化。
5. 指定split的latent_token.pkl必须先通过冻结corpus的SHA再反序列化，仅用于本工作区受信任产物；不接收任意外部pickle。token记录数量及ID集合必须精确等于该split，每条road_seq与raw cpath逐元素一致，保留道路0、重复路段和顺序。
6. 四层码本从正式checkpoint的`rq_quant.codebooks.{0..3}.codebook.weight`读取，必须是浮点tensor，尺寸32/64/128/256×64；R必须读取原始Node2Vec的Nroad×128表，不能误用训练后的带padding偏移road_emb.weight。全部转CPU FP32后进入已有池化函数，检查finite、code层别/范围和ID，结束时重查所有来源SHA，拒绝读取期间变化。

返回traj_ids、七组features（R128、P_L1到P_L4各64、P64、R+P192）及provenance，后者包含source hashes、checkpoint/训练/语料revision、城市/split/task/view、维度、计数、TRAIN/VAL/TEST用户交叠边界。codebook与Node2Vec初始化、冻结构不在此改变；真实数据和返回特征在以后执行时仅留远端。当前未执行真实特征提取。

## 表示语义与方法差异

数学定义完全沿用h1_full_trip_features.md：R为原始道路Node2Vec对cpath每次出现等权均值；P_Lj为有效latent位置对应码本向量等权均值；P为四层均值求和，位于rq_post_quant_linear之前；R+P为拼接。没有追加真实长度、duration、时间类别、标签或条件文本。RQ编码仍三次stride2且全局注意力，约8点/tuple不是局部独立8点块，不按时间加权；路段和latent分别聚合，不做逐位置对齐。

| 方法组成 | 既有H1池化组件 | 新来源校验接口 | 变化 |
|---|---|---|---|
| 样本物理单元 | 完整native trip | 相同，要求完整split | 来源可核验 |
| 视图构造与覆盖 | 仅full_native，拒绝前缀/检索 | 相同，读取前拒绝 | 无新增视图 |
| 输入特征与单位 | 无量纲R/P向量 | 相同，不读标签/GPS/时间 | 来源SHA与身份校验 |
| encoder/downsampling | 冻结RQ三次stride2/全局注意力 | 不运行encoder | 不适用 |
| token时间/空间支持 | 约8点，全局感受野 | 原冻结token不变 | 否 |
| quantizer/codebook | 四层32/64/128/256×64 | 从指定100epoch checkpoint加载 | 不训练 |
| decoder/GPS/时间锚点 | 未执行GPS解码 | 未执行GPS解码 | 不适用 |
| 初始化与冻结模块 | 接收传入数组 | 原Node2Vec及冻结码本，CPU只读 | 明确来源 |
| reconstruction/VQ loss | 无 | 无 | 不适用 |
| 新增loss与权重 | 无probe训练 | 无probe训练 | 不适用 |
| 训练数据与超参数 | 无训练 | 无训练，seed42来源固定 | 不适用 |
| 评估对齐与指标 | trip ID/向量数值 | 文件SHA、全分区、路线对应及池化 | 工程完整性，不是H1指标 |

## 验证范围

命令：`CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run --frozen pytest -q tests/test_h1_sources.py tests/test_h1_features.py`。

45项通过（2.78秒），其中新读取器使用8条合成trip、真实parquet/npy/pickle/torch文件、4层浮点码本，测试内显式替换正式人口常量为4/2/2，生产代码不提供此覆盖参数。不是在8条真实数据上冒充全量读取。测试覆盖三split完整身份/乱序重排、原Node2Vec而非训练road表、文件只读不产生实验、SHA不匹配时不解pickle、运行预算/来源不符拒绝、同SHA元数据下仍检查路线/ID、TRAIN/VAL用户重叠、跨split重复、读取期间变更拒绝以及任务/view边界。旧18项池化数值/官方量化对照也保持通过。

尚缺正式runner的两城阶段0证据核验、真实checkpoint/全量数据集成运行、真实特征输出与标签/probe接口、前缀截后重编码与地图匹配未来信息处理、奇偶视图、START/TrajCL教师及全部H1任务。当前代码与测试不证明这些项目完成，也不改变Notion H1决策门槛。
