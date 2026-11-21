# E5 固定10%验证集：冻结重建与率失真

执行8组：Chengdu/Porto × road_only/rule_gap0s/rule_gap15s/rule_gap30s，均为已训练的100epoch、seed42模型。固定原10% TRAIN/VAL身份；不重训，不改变切分或筛选阈值，不开启TEST。基线是每城独立训练的E5 road_only，同一E3-c架构。本轮是描述性重建评估，不能替代生成H2、SFT或学习式边界的门槛。

|方法组成|Baseline：同城road_only|本次：rule_gap0/15/30|是否变化|
|---|---|---|---|
|样本物理单元|完整trip；Ch TRAIN51653/VAL2605、Po51377/2422；评VAL全部原点|同一冻结ID与原点|与baseline相同|
|视图构造与覆盖范围|full_native全原点；不重采样、DTW、截尾|同一原点索引对齐|与baseline相同|
|输入特征与单位|完整4级codes；decoder给真实road occurrence与真实块点数；原MBR和selected TRAIN归一化|同样输入种类与单位；codes和块数来自各自布局|输入格式相同，内容/长度随布局改变；oracle支持|
|encoder/downsampling|E3-c块因果、三stride2、64维|同架构；各自已缓存编码经原输入指纹/支持/SHA核对|架构相同；块边界改变attention支持，无新encoder forward|
|token时间/空间支持|每非空road occurrence一tuple|按冻结速度/停车规则细切，每非空块一tuple|边界、RQ/decoder支持与loss分母同时改变，不能只归因时长|
|quantizer/codebook|4级RQ、32/64/128/256、dim64|相同结构、完整tuple解码；各自独立训练的权重|结构相同、checkpoint不同；本轮冻结|
|decoder与输出时间锚点|decode_blocks按真实点数展开；整trip累计percent增量+dxy，经官方GPS逆变换|同架构/目标/拼接、仍按真实原点索引；块支持由规则决定|decoder支持随布局变，真实点数/路线均为oracle侧信息|
|初始化与冻结模块|来源fresh seed42、100epoch；final eval/frozen|各自fresh seed42、100epoch；final eval/frozen|策略相同，无warm start；本轮0更新|
|reconstruction/VQ loss|来源L_rec+L_RQ，具体原点/块均值与四逻辑rank公式见下|同公式及权重；分块改变块均值分母与micro组合|权重相同，支持变化；本轮仅报target MSE|
|新增loss与权重|无新增loss|无新增loss；本轮无optimizer/梯度|与baseline相同；新增权重不适用|
|训练数据与超参数|原AdamW1e-4/100epoch/有效2048；本轮CPU1/FP32/batch1/GPU0|同TRAIN、seed和训练超参；同CPU评价器|同epoch/step不等于同token/compute；各次持有CPU锁|
|评估对齐与指标|全原点Haversine R6371000m mean/RMSE/P50/90/95/99/max、等trip mean；s/l RMSE；码本used/PPL/max-share；grammar+EOS长度|相同VAL/对齐/分母/评分代码|与baseline相同；s/l端点截断及最近段歧义保留，不能替代GPS误差|

公平与边界：单seed探索，不设事后通过阈值；同时展示rate与distortion，不称等预算。真实percent/dxy回填逆变换只作为数据/解码oracle底线。无SFT生成、TEST、跨城或显著性结论。

数据保护：原GPS、codes、checkpoint始终仅在4090s。产物只含逐trip ID及误差汇总，不保存预测GPS。真值用于评分及明确标注的oracle底线，绝不回填模型预测。使用训练时的geometry_bank归一化顺序。

来源认证：attempt1在任何解码前停止，原因是旧load_model/E5Pilot10EncodedSource重复读取全部100个历史checkpoint；保留原run.json、Git a11cd0e和取消原因。attempt2使用单独的评价消费者，不修改历史训练/认证实现或证书。100epoch/optimizer终态验收作为SHA绑定的历史证据继承，本次不宣称重验历史训练。现场校验终态证书、final权重、原训练/编码代码及Git、manifest确定性选择与用户隔离、归一化绑定、实际VAL数据/native cache/码流SHA，并逐trip重放原输入指纹/规则支持/grammar/码频统计，结束再验实际消费文件。旧终态证书未覆盖VAL pickle，使用准备数据SHA及编码manifest交叉核验；历史来源清单未单列road geometry，本轮额外按准备数据manifest中的rn/edge_info.csv SHA校验并纳入结束复验。既有全数据父模型只作为数据来源链hash，不作为本轮模型加载。

验证：`CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen pytest -q tests/test_e5_pilot10_reconstruction.py tests/test_stage3_e5_io.py tests/test_stage2_rqvae.py`：47 passed，127.12秒，16条既有Transformer nested-tensor优化提示。真实原尺寸模型的cached-code解码与训练forward输出逐值一致，参数/码本buffer不变；独立直线几何、方向/单位、端点与样本分母、错位/越界拒绝测试通过。新评价未修改训练和历史认证模块。

attempt2新增来源清单缺失/变更拒绝测试，相关评价测试重跑5 passed，77.14秒，1条相同既有提示。来源训练具体配置：AdamW lr1e-4、betas(0.9,0.999)、eps1e-8、weight_decay0.01；cosine、100epoch、10epoch warmup起点1e-6、最低1e-5、无gradient clipping，BF16 autocast/FP32参数，4个逻辑rank各512trip，有效2048；本轮没有训练或重选超参。

命令由scripts/run_e5_reconstruction_20261121.sh逐城逐布局串行执行，所有参数写入每个run.json；当前输出artifacts/diagnostics/e5_{city}_{layout}_pilot10_reconstruction_seed42_20261121_attempt3。启动前提交代码/方法/测试，失败保留，脚本遇错停止且不自动重试。完整code闭包、uv.lock、数据/模型SHA、实际Git/时间/命令写入run.json，逐trip误差写per_trip.jsonl。

失败补记：attempt2 (Git76b097e)在任何解码前失败：edge_info.csv软链接已通过准备数据SHA，但额外来源清单未resolve，误判为证书缺少来源。attempt3只修复来源路径比较，加入软链接与未授权额外文件的拒绝测试；模型、指标、数据与超参数均未改变。

## 精确方法补充

上游HTP revision为66b5f0ccb4b685d5a75729c5ae7e1e8b81b68d75。Encoder实际输入为MBR归一化lon/lat张量[B,N,2]，速度只决定规则边界，不作为新输入特征。每个非空块经过三次stride2与块因果上下文得到一个64维latent；四级欧式最近邻残差量化，逐级码本大小32/64/128/256。码本为可训练embedding，经原AdamW更新；配置中的decay字段不能解释为EMA（实际RQBottleneck不接收该参数）。训练straight-through为z+(sum(q)-z).detach()。本次全部冻结，直接对完整tuple查表求和。

规则：R=6371008.8米的incoming Haversine位移除以真实正dt秒，dt=0记未知速度而非停车。路段内从第三个观测点i起，以已观测v_i和v_(i-1)判断停车状态(v<=0.5m/s)切换，或abs(v_i-v_(i-1))>=3m/s；在i之前切块，要求上一块已有至少2点且t_i-t_start>=gap秒，gap取0/15/30；事件被压制后不回溯。道路变化始终切分，空road occurrence与短尾块保留。块[a,b)时长为t_(b-1)-t_max(0,a-1)，保留进入块的时间间隔。时间桶为expm1(linspace(0,log1p(3600),17))的17个边界、16个桶，而不是17桶；输入率使用完整交错grammar与EOS的真实Qwen target长度。每次接受细切增加一个RQ tuple及一个duration，共5个target token。

来源训练损失逐逻辑rank为 L_rec=MSE(p_hat,p)+MSE(dxy_hat,dxy)，分别在有效点与有效点×2坐标求均值；L_RQ=(1/4)sum_(j=1..4)[MSE(stopgrad(z),Q_j)+0.25*MSE(z,stopgrad(Q_j))]，Q_j为前j级码向量之和，MSE覆盖非空块×64维。总loss=(1/4)sum_rank(L_rec+L_RQ)。microbatch按有效点/块在所属rank中的占比加权，再除以4，最后tail不重复样本。与基线相同，无新增loss。本次不调用训练forward；解码输出为每原点一个标准化percent增量及两维dxy，使用selected TRAIN统计反归一化后，沿完整真实路线累计percent并加经纬度偏移，不逐块重置，不在块内重新拟合坐标原点。

绘图环境独立于远端训练环境：tools/e5_plot/pyproject.toml与uv.lock固定Matplotlib3.11.2及传递依赖。完成8组聚合后用`uv run --frozen --directory tools/e5_plot python plot.py`生成PNG/SVG/PDF，仅读取汇总JSON，不接触原GPS/模型；未修改根目录pyproject.toml/uv.lock。

率的边界：这里是原given_route SFT target的token长度，不是完整压缩码流的bit rate；未把额外提供的真实块点数编码成本计入，也不等于prompt+target总context/训练FLOPs。评价s/l使用R6371000米的局部等距近似，与边界规则R6371008.8米保持各自原定义。
