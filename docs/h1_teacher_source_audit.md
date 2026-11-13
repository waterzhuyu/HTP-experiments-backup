# H1 冻结教师对照：官方源码与接入约束

本项是等待阶段0 GPU资源期间的依赖准备，不是H1实验。未初始化或训练教师，未提取表征、拟合probe或计算任务指标。正式H1仍须在两城HTP完整复现及Table1检查后开始；seed42，不增加多种子。实验看板仍173条，依赖审计不冒充完成的科学实验。

## 固定来源

| 教师 | 官方来源及固定revision | 4090s只读副本 |
|---|---|---|
| START | [aptx1231/START](https://github.com/aptx1231/START/tree/8e5dfca136b63fab402ea43a9a5bf5fffed5074b)，8e5dfca136b63fab402ea43a9a5bf5fffed5074b | artifacts/upstream_sources/START_8e5dfca |
| TrajCL | [changyanchuan/TrajCL](https://github.com/changyanchuan/TrajCL/tree/fbc98f58c8b46135bf2507cd83c9a1e96ede0ff3)，fbc98f58c8b46135bf2507cd83c9a1e96ede0ff3 | artifacts/upstream_sources/TrajCL_fbc98f5 |

两份checkout均验证revision、工作树干净；17个关键文件SHA记录在`reports/h1_teacher_sources.json`。4090s直连GitHub超时，只终止本次自己的clone进程后，改由本机完成浅克隆并rsync到上述独立目录。未改变HTP vendor、模型、数据或uv.lock，未执行外部训练脚本。3090s原HTP保持只读，其既有未跟踪文件未改动。

已检查两份README及Git跟踪树：README给出先自行预训练再加载checkpoint的流程，当前跟踪树没有.pt/.pth/.ckpt/.safetensors权重。仅据此不能断言其他渠道不存在权重；目前没有取得可核验、与本项目划分一致的教师checkpoint。后续需要在允许TRAIN预训练并记录来源，不能把随机初始化网络或未知数据训练的模型标成已复现教师。

## 数据接入中必须显式处理的差异

| 来源代码 | 原始行为 | 本项目要求及待实现项 |
|---|---|---|
| START `setup_vocab.py`、`porto.json` | merge默认true；读取train/eval/test再合并建词表，按出现频率排序 | 用已冻结TRAIN建词表与频率，保留UNK；不让验证/测试轨迹影响词表统计。该数据接口差异须写入run，不能标成无改动官方默认 |
| START `trans_prob.py` | 转移频率来自train.csv；道路名分支仅BJ/Porto；按seq_len裁剪 | 显式映射当前城市路网与TRAIN路径，审计输入ID/SHA；Chengdu不能伪装成Porto直接跑。序列裁剪规则需在运行前记录覆盖率及方法差异 |
| TrajCL `utils/data_loader.py:read_traj_dataset` | train固定位置[0:200000]，eval按70%–80%，test按80%–100% | 用当前train/validation/test_index显式取样并重置DataFrame索引，禁止静默改成200k训练或另划TEST；保持整trip归属与view继承关系 |
| TrajCL `config.py`、`utils/preprocessing_porto.py` | 内置Porto MBR/文件名，输入Mercator坐标及cell表征 | 记录当前城市坐标转换、单位、固定MBR、100m cell和cell Node2Vec来源；不得把HTP道路Node2Vec当成cell embedding直接加载 |
| 两个教师的下游脚本 | 包含原论文任务/数据路径/输出头 | H1仅冻结encoder，以同一套任务标签、划分和线性/两层MLP评估；不混用官方其他任务分数 |

来源：[START词表构造](https://github.com/aptx1231/START/blob/8e5dfca136b63fab402ea43a9a5bf5fffed5074b/setup_vocab.py)、[START转移统计](https://github.com/aptx1231/START/blob/8e5dfca136b63fab402ea43a9a5bf5fffed5074b/trans_prob.py)、[TrajCL数据读取](https://github.com/changyanchuan/TrajCL/blob/fbc98f58c8b46135bf2507cd83c9a1e96ede0ff3/utils/data_loader.py)、[TrajCL预处理](https://github.com/changyanchuan/TrajCL/blob/fbc98f58c8b46135bf2507cd83c9a1e96ede0ff3/utils/preprocessing_porto.py)。

## 已核对的表征接口与原配置

START的`BERT.forward`返回逐位置hidden state；`BERTDownstream`提供cls/mean等pooling。原Porto配置是256维、6层、8头、seq_len128、batch64、30epoch、lr2e-4，预训练用cls pooling。输入包含road、时间和时间差；`BERTEmbedding.forward`实际读取位置、日内分钟、星期，不使用输入最后一列usr作为embedding。正式H1若按统一均值池化取特征，要明确是否排除CLS和padding，并把与原cls读出差异写入记录；不能把原任务finetune输出当冻结特征。尚未执行任何兼容性测试。来源：[Porto配置](https://github.com/aptx1231/START/blob/8e5dfca136b63fab402ea43a9a5bf5fffed5074b/porto.json)、[编码与pooling实现](https://github.com/aptx1231/START/blob/8e5dfca136b63fab402ea43a9a5bf5fffed5074b/libcity/model/trajectory_embedding/BERT.py)。

TrajCL的`interpret`调用MoCo的encoder_q而非投影头；`DualSTB`对有效cell序列做mask后均值，输出256维。`collate_for_test`从Mercator GPS构造cell embedding和四维空间特征，未接入native时间戳；它是空间轨迹对照，不能写成已建模速度/停车。原配置batch128、最多20epoch、lr1e-3、bad_patience5、mask/subset增强，seed2000需按用户约束改为42并记录。原训练loader不shuffle且drop_last=true；后续不得隐去这些训练预算细节。来源：[TrajCL配置](https://github.com/changyanchuan/TrajCL/blob/fbc98f58c8b46135bf2507cd83c9a1e96ede0ff3/config.py)、[编码入口](https://github.com/changyanchuan/TrajCL/blob/fbc98f58c8b46135bf2507cd83c9a1e96ede0ff3/model/trajcl.py)、[聚合实现](https://github.com/changyanchuan/TrajCL/blob/fbc98f58c8b46135bf2507cd83c9a1e96ede0ff3/model/dual_attention.py)。

## 环境与进入H1前的剩余条件

START原requirements固定torch1.7.1，TrajCL固定torch1.8.1并依赖旧torch-geometric编译扩展、pickle5和traj_dist；与已冻结的HTP环境不同。保留原requirements，单独建立uv管理的教师环境和lock后才测试；不直接pip安装，不修改当前HTP锁文件来兼容教师。兼容性改动、GPU实测、完整预训练及checkpoint验证均未完成。来源：[START依赖](https://github.com/aptx1231/START/blob/8e5dfca136b63fab402ea43a9a5bf5fffed5074b/requirements.txt)、[TrajCL依赖](https://github.com/changyanchuan/TrajCL/blob/fbc98f58c8b46135bf2507cd83c9a1e96ede0ff3/requirements.txt)。

进入正式H1前，还需完成stage0；制定并提交同划分的教师训练/特征提取配置，验证checkpoint真实更新且冻结；实现完整任务标签和probe。目的地/下一路段必须先截原始GPS再重编码，并处理完整trip地图匹配携带未来信息的问题；奇偶检索view不能跨分区。R/P/R+P、各层码本向量、线性/MLP、START/TrajCL均须真实运行后才可给出H1决策，当前来源审计不能代替其中任何结果。
