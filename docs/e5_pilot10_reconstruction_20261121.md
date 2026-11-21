# E5 固定10%验证集：冻结重建与率失真

执行8组：Chengdu/Porto × road_only/rule_gap0s/rule_gap15s/rule_gap30s，均为已训练的100epoch、seed42模型。固定原10% TRAIN/VAL身份；不重训，不改变切分或筛选阈值，不开启TEST。基线是每城独立训练的E5 road_only，同一E3-c架构。本轮是描述性重建评估，不能替代生成H2、SFT或学习式边界的门槛。

|方法组成|基线与本轮方法|变化|
|---|---|---|
|样本单元|完整trip；Ch TRAIN51653/VAL2605、Po51377/2422；只评选中VAL全部原点|与既有E5相同|
|视图/对齐|full_native全原点，ID及原点索引严格对齐；不重采样、不DTW、不截尾|与既有E5相同|
|输入/单位|冻结FP32 CPU编码产生的完整4级codes；decoder另给真实road occurrence序列与真实块点数；原MBR及selected TRAIN归一化|新增oracle重建评价，不是仅token生成|
|Encoder|原E3-c块因果、三stride2、64维；已有编码通过原输入指纹/支持/SHA重新核对，无新encoder forward|未改变|
|Token支持|每个非空原规则块一tuple；road_only按road，gap0/15/30按已冻结速度/停车规则|组间改变边界、attention支持、RQ与解码支持，不能归因单一时长|
|Quantizer|冻结RQ四级32/64/128/256，dim64；报告逐级used/PPL/max-share，使用完整tuple解码|未改变|
|Decoder/GPS|原decode_blocks按真实点数展开，在整trip串接percent增量/dxy，沿官方逆变换，不在块边界重置；真实点数、路线为oracle侧信息|首次评估这些模型的VAL GPS|
|初始化/冻结|来源seed42独立初始化100epoch；加载各自final模型及通过的CPU模型终态，全部eval/frozen|0参数更新|
|Loss|来源L=原点均值percent MSE+dxy MSE+块均值RQ；本轮无训练loss/权重变化，另报标准化target MSE|只评估|
|新增loss与权重|无新增loss；本轮无优化器、无梯度，所有新增loss权重不适用|与baseline相同|
|训练/资源|来源原AdamW1e-4/100epoch/有效2048；本轮CPU1、FP32、batch1、无optimizer/scheduler、GPU0小时|每次独占既有CPU锁，不占忙卡|
|指标|Haversine R6371000m的全点mean/RMSE/P50/90/95/99/max及等trip mean；同真值匹配有向道路下分别投影预测与真值，s为局部等距近似弧长，l为左法向有符号偏移，报两者RMSE；量化健康与grammar+EOS平均target token|s/l道路端点投影截断和弯道最近段歧义保留，不能替代GPS误差|
|公平/边界|单seed探索，不设事后通过阈值；同时展示rate与distortion，不称等预算。真实percent/dxy回填逆变换作为数据/解码oracle底线，只诊断，不当模型结果|无SFT、生成、TEST、跨城、显著性结论|

数据保护：原GPS、codes、checkpoint始终仅在4090s。产物只含逐trip ID及误差汇总，不保存预测GPS。真值用于评分及明确标注的oracle底线，绝不回填模型预测。使用训练时的geometry_bank归一化顺序。

来源认证：attempt1在任何解码前停止，原因是旧load_model/E5Pilot10EncodedSource重复读取全部100个历史checkpoint；保留原run.json、Git a11cd0e和取消原因。attempt2使用单独的评价消费者，不修改历史训练/认证实现或证书。100epoch/optimizer终态验收作为SHA绑定的历史证据继承，本次不宣称重验历史训练。现场校验终态证书、final权重、原训练/编码代码及Git、manifest确定性选择与用户隔离、归一化绑定、实际VAL数据/native cache/码流SHA，并逐trip重放原输入指纹/规则支持/grammar/码频统计，结束再验实际消费文件。旧终态证书未覆盖VAL pickle，使用准备数据SHA及编码manifest交叉核验；历史来源清单未单列road geometry，本轮额外按准备数据manifest中的rn/edge_info.csv SHA校验并纳入结束复验。既有全数据父模型只作为数据来源链hash，不作为本轮模型加载。

验证：`CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen pytest -q tests/test_e5_pilot10_reconstruction.py tests/test_stage3_e5_io.py tests/test_stage2_rqvae.py`：47 passed，127.12秒，16条既有Transformer nested-tensor优化提示。真实原尺寸模型的cached-code解码与训练forward输出逐值一致，参数/码本buffer不变；独立直线几何、方向/单位、端点与样本分母、错位/越界拒绝测试通过。新评价未修改训练和历史认证模块。

attempt2新增来源清单缺失/变更拒绝测试，相关评价测试重跑5 passed，77.14秒，1条相同既有提示。来源训练具体配置：AdamW lr1e-4、betas(0.9,0.999)、eps1e-8、weight_decay0.01；cosine、100epoch、10epoch warmup起点1e-6、最低1e-5、无gradient clipping，BF16 autocast/FP32参数，4个逻辑rank各512trip，有效2048；本轮没有训练或重选超参。

命令由scripts/run_e5_reconstruction_20261121.sh逐城逐布局串行执行，所有参数写入每个run.json；当前输出artifacts/diagnostics/e5_{city}_{layout}_pilot10_reconstruction_seed42_20261121_attempt3。启动前提交代码/方法/测试，失败保留，脚本遇错停止且不自动重试。完整code闭包、uv.lock、数据/模型SHA、实际Git/时间/命令写入run.json，逐trip误差写per_trip.jsonl。

失败补记：attempt2 (Git76b097e)在任何解码前失败：edge_info.csv软链接已通过准备数据SHA，但额外来源清单未resolve，误判为证书缺少来源。attempt3只修复来源路径比较，加入软链接与未授权额外文件的拒绝测试；模型、指标、数据与超参数均未改变。
