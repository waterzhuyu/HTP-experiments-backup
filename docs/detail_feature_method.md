# E-detail 冻结decoder特征提取（头训练之前）

目的：为局部回归/异方差高斯/AR1细节头提供完全相同的冻结输入，避免重训encoder或改变token混入细节头比较。此阶段0优化步、CPU提取；不执行新头训练或完整GPS评价，不是LLM生成结果。后续头训练/评估和流匹配仍待实现，不能把缓存成功算E-detail假设通过。

来源：同健康road RQ local_motion6+aux1 tokenizer checkpoint及已冻结GPU语料，TRAIN1024/VAL256，官方TRAIN中的用户组隔离探索划分，原始20–200点native trip。整trip上游map matching不重新运行，道路共享限制仍在。复用已经存储的四层code，不在CPU重新编码/重新量化，因此避免连续特征提取遇到的CPU/GPU临界码差异。原码来自完整真实GPS，明确不是生成码。

每条原轨迹仍按同road occurrence切分，保留分开的重复road与EMPTY；逐块验证road、EMPTY状态、duration bin与原corpus一致，按trip index/顺序验证。读取原四个ID对应q=sum_l C_l[code_l]，同duration embedding和road特征喂给冻结原decoder。length_state直接由真实native块点数计算CNN三层stride2的lens/parity；不调用encoder/latent。decoder最终每点hidden64通过hook提取，同时保存冻结percent head的累计fraction和原Cartesian dxy head输出（×30m）。mask有效长度必须等于原点数。

因此本诊断明确使用**oracle原始点数/parity、真实时间锚点和完整GPS编码**，不具备H2 token-only生成的独立性。模型全部eval/frozen，no_grad，CPU float32；CPU decoder数值可能与旧GPU reconstruction细微不同，后续baseline必须用同缓存重新评估，不能直接借用旧GPU数字来做小头配对。

路段几何通过原城市等距近似投影为米制（geometry.project，Chengdu原点104.065/30.675，Porto−8.62/41.16，R6371000m）。在真fraction处按弧长获取前向切向t/左法向n，target_local=(dxy_m/30)^T[t,n]，两维为切向/法向标准化偏移；若点投影到端点，切向偏移仍保留。预测fraction处另算basis_pred，供未来小头输出转回米制Cartesian偏移并叠加到预测road位置；不要用真实fraction构建生成位置。几何重复零长段跳过，内部折点选后段，末点选末段。

每live块保存hidden[n,64]、target_local[n,2]、basis_pred[n,2,2]、fraction_pred[n]、baseline_offset_m[n,2]、reference_gps[n,2]、time[n]、road和gap_ratio[n]。gap_ratio首点=1，后点Δt/cadence（Ch10s/Po15s），必须正；后续AR1在每块重置，不能跨块连续。整个cache按train/validation分开，不拟合归一化或阈值，目标仅用于后续TRAIN loss/VAL指标。EMPTY无hidden，不添加伪点或插值。

另外保存原dxy_head首个Linear64→256参数作为未来三头共同trunk初始化；其余原tokenizer/decoder均保持冻结，尚无新参数训练。features.pkl含私有轨迹，只保留4090s；报告仅含样本/块/点计数、SHA、命令/Git、源checkpoint/corpus/cache元数据和0优化步。

| 方法组成 | 原冻结RQ重构 | 本次缓存提取 | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | native整trip与road块 | 相同1024/256 | 否 |
| 视图构造与覆盖范围 | 全trip，无多视图 | 相同原码，不重新编码 | 否 |
| 输入特征与单位 | local6编码后RQ/road/duration | 直接使用原码；新增局部目标/米制坐标基 | 新增训练准备 |
| encoder/downsampling | CNN stride8+causal context | encoder不执行；decoder同权重，真实length/parity | 原码复用 |
| token时间/空间支持 | live road四码+16时长桶，EMPTY | 相同，严格逐块验证 | 否 |
| quantizer/codebook | 冻结RQ32/64/128/256 | 只lookup并求和，不重选码 | 否 |
| decoder与输出时间锚点 | 原模型、真实point counts/time | 同decoder，提hidden64与旧head输出；不做完整GPS评价 | 新增缓存 |
| 初始化与冻结模块 | 已训练best.pt | 全部eval/no_grad冻结，首层仅保存待用 | 否 |
| reconstruction/VQ loss | 原训练定义 | 不计算优化loss，0更新 | 不适用 |
| 新增loss与权重 | 无 | 无；新头未训练 | 不适用 |
| 训练数据与超参数 | 同源数据/seed42 | batch8 CPU提取，seed42，0epoch/step | 无训练 |
| 评估对齐与指标 | oracle GPS重构 | 码/road/duration/mask/索引对齐与计数SHA | 仅工程准备 |

输出为artifacts/detail_features/detail_features_{city}_seed42，命令CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.detail_data --corpus artifacts/language_data/{city}_road_seed42 --output artifacts/detail_features/detail_features_{city}_seed42。具体头数学定义见detail_head_implementation，头训练方案必须另行冻结后启动。
