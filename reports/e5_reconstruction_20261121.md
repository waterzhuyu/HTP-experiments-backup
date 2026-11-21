# E5 固定10%验证集率失真结果（2026-11-21）

8组已完成冻结CPU评估；seed42单次探索。数据、方法和12项变更表见 docs/e5_pilot10_reconstruction_20261121.md。
真实路线和块点数是oracle重建输入；没有LLM生成或独立TEST结果。未设事后门槛，不据此放行学习式边界。

结论：在本次固定10% VAL、seed42、真实路线与块点数条件下，三种规则细切均增加target token数，同时提高GPS及s/l重建误差。Chengdu的token数增加13.07%–21.66%、GPS RMSE增加16.01%–22.12%；Porto分别增加7.33%和9.13%。本轮未满足“规则细切明显好于只按路段”的前置条件，不进入学习式边界。阶段二SFT与其余阶段三/四实验仍未完成。

Porto三个gap配置的最终checkpoint SHA与全部汇总指标完全一致，是当前数据下的等价工作点，不能当作三个独立seed复现。

![E5 rate–distortion](e5_rate_distortion_20261121.png)

| 城市 | 布局 | VAL trips | target tokens/trip | Δtokens | GPS RMSE m | ΔGPS RMSE | s RMSE m | l RMSE m | 真目标oracle RMSE m |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|chengdu|road_only|2605|158.607|+0.00%|622.739|+0.00%|224.587|244.827|1.66e-05|
|chengdu|rule_gap0s|2605|192.962|+21.66%|745.276|+19.68%|237.429|306.716|1.66e-05|
|chengdu|rule_gap15s|2605|192.772|+21.54%|760.478|+22.12%|237.901|314.456|1.66e-05|
|chengdu|rule_gap30s|2605|179.336|+13.07%|722.411|+16.01%|234.155|296.136|1.66e-05|
|porto|road_only|2422|229.889|+0.00%|351.080|+0.00%|131.636|166.542|2.36e-05|
|porto|rule_gap0s|2422|246.728|+7.33%|383.128|+9.13%|136.583|184.827|2.36e-05|
|porto|rule_gap15s|2422|246.728|+7.33%|383.128|+9.13%|136.583|184.827|2.36e-05|
|porto|rule_gap30s|2422|246.728|+7.33%|383.128|+9.13%|136.583|184.827|2.36e-05|

## 量化健康

|城市|布局|逐级 used codes|逐级 perplexity|逐级最大码占比|
|---|---|---|---|---|
|chengdu|road_only|22/53/121/255|7.724/27.941/86.342/209.475|25.357%/8.279%/2.284%/1.384%|
|chengdu|rule_gap0s|14/39/124/254|5.874/26.547/85.766/197.358|35.258%/6.646%/3.204%/1.117%|
|chengdu|rule_gap15s|12/35/121/256|6.496/23.653/84.813/200.568|31.867%/10.453%/2.208%/1.627%|
|chengdu|rule_gap30s|11/41/122/253|5.401/25.994/83.028/197.165|35.248%/7.978%/3.526%/1.551%|
|porto|road_only|17/35/89/185|8.818/21.058/69.711/157.245|21.374%/12.702%/3.315%/1.470%|
|porto|rule_gap0s|17/32/76/140|7.211/16.085/49.272/107.478|23.706%/16.201%/4.853%/3.068%|
|porto|rule_gap15s|17/32/76/140|7.211/16.085/49.272/107.478|23.706%/16.201%/4.853%/3.068%|
|porto|rule_gap30s|17/32/76/140|7.211/16.085/49.272/107.478|23.706%/16.201%/4.853%/3.068%|

## 可复现记录与解释边界

所有码率均与既有真实Qwen tokenizer的VAL target长度独立核对；全部对照共用同城canonical trip ID，GPS均值/RMSE、s/l、oracle与码率由逐trip结果按有效点重新汇总核对。
s/l分别在同一真值匹配有向道路的局部米制平面投影；道路端点截断、弯道最近投影歧义仍在，不能代替完整GPS误差。
Porto三个gap模型的最终checkpoint文件SHA相同（由各自认证链核验），全部汇总指标也严格相同，应视为相同采样下的等价规则工作点，不能当独立seed或统计复现。
无跨seed均值/方差，无正式显著性或H2/H4门槛结论。尚需空闲GPU完成SFT数值问题定位、对应SFT及生成/理解评估；其他阶段三/四模块也未因此完成。

### e5_chengdu_road_only_pilot10_reconstruction_seed42_20261121_attempt3

评价Git `22d133cdfb212a61ced91c13c5671c6ad1bac478`；来源模型Git `c08de90ae4ef631d199e080f022a1a57633ea5f4`，checkpoint SHA `c9f6a97b40464fd7767f70ce2045ab8204f1604529c602e0c5da10f295d4b0a9`。
输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/diagnostics/e5_chengdu_road_only_pilot10_reconstruction_seed42_20261121_attempt3`；run SHA `162dd91bc9bd3a2096151d84c783ff0b7bd1363580f7c80ecac6a0a60d4e4538`；CPU总时长 208.40 秒，decode+score 157.96 秒，GPU 0小时。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_reconstruction --city chengdu --layout road_only --tokenizer artifacts/runs/chengdu/stage3_chengdu_e5_road_only_pilot10_tokenizer_seed42_attempt1 --manifest artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --cost-run artifacts/stage3_e5/stage3_chengdu_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal artifacts/checks/stage3_chengdu_e5_pilot10_train_cost_terminal_seed42_attempt1 --model-terminal artifacts/checks/stage3_chengdu_e5_road_only_pilot10_tokenizer_terminal_seed42_attempt1 --encoded artifacts/stage3_e5_encoded/stage3_chengdu_e5_road_only_pilot10_full_native_encoding_seed42_attempt1 --output artifacts/diagnostics/e5_chengdu_road_only_pilot10_reconstruction_seed42_20261121_attempt3
```

### e5_chengdu_rule_gap0s_pilot10_reconstruction_seed42_20261121_attempt3

评价Git `22d133cdfb212a61ced91c13c5671c6ad1bac478`；来源模型Git `57ca4691c86a658f175575b189e056c65c2c8ed3`，checkpoint SHA `2554b201209f0ba124b5e8ed5599c87fee3db879cdcea0351b451f74c9d59a82`。
输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/diagnostics/e5_chengdu_rule_gap0s_pilot10_reconstruction_seed42_20261121_attempt3`；run SHA `9d7dd4e8de5cd815135b5246523293eb2b1c8119ede78d88f092af8e63fe70e2`；CPU总时长 180.36 秒，decode+score 160.14 秒，GPU 0小时。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_reconstruction --city chengdu --layout rule_gap0s --tokenizer artifacts/runs/chengdu/stage3_chengdu_e5_rule_gap0s_pilot10_tokenizer_seed42_attempt1 --manifest artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --cost-run artifacts/stage3_e5/stage3_chengdu_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal artifacts/checks/stage3_chengdu_e5_pilot10_train_cost_terminal_seed42_attempt1 --model-terminal artifacts/checks/stage3_chengdu_e5_rule_gap0s_pilot10_tokenizer_terminal_seed42_attempt1 --encoded artifacts/stage3_e5_encoded/stage3_chengdu_e5_rule_gap0s_pilot10_full_native_encoding_seed42_attempt1 --output artifacts/diagnostics/e5_chengdu_rule_gap0s_pilot10_reconstruction_seed42_20261121_attempt3
```

### e5_chengdu_rule_gap15s_pilot10_reconstruction_seed42_20261121_attempt3

评价Git `22d133cdfb212a61ced91c13c5671c6ad1bac478`；来源模型Git `883b8c0aeff5e1bb2e7f3f1a67745f34ba67a3e7`，checkpoint SHA `502d0d8306f9f932c77c10308b75eafb70126f51899535743500536dd4befe7c`。
输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/diagnostics/e5_chengdu_rule_gap15s_pilot10_reconstruction_seed42_20261121_attempt3`；run SHA `c509a6ed95865b7f7abd5414747051921fe5257ce8797389ac81ed76bd5d632f`；CPU总时长 176.20 秒，decode+score 158.20 秒，GPU 0小时。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_reconstruction --city chengdu --layout rule_gap15s --tokenizer artifacts/runs/chengdu/stage3_chengdu_e5_rule_gap15s_pilot10_tokenizer_seed42_attempt1 --manifest artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --cost-run artifacts/stage3_e5/stage3_chengdu_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal artifacts/checks/stage3_chengdu_e5_pilot10_train_cost_terminal_seed42_attempt1 --model-terminal artifacts/checks/stage3_chengdu_e5_rule_gap15s_pilot10_tokenizer_terminal_seed42_attempt1 --encoded artifacts/stage3_e5_encoded/stage3_chengdu_e5_rule_gap15s_pilot10_full_native_encoding_seed42_attempt1 --output artifacts/diagnostics/e5_chengdu_rule_gap15s_pilot10_reconstruction_seed42_20261121_attempt3
```

### e5_chengdu_rule_gap30s_pilot10_reconstruction_seed42_20261121_attempt3

评价Git `22d133cdfb212a61ced91c13c5671c6ad1bac478`；来源模型Git `a87885317e44375e80fd3175cfd020cc1300a7fe`，checkpoint SHA `ceaf62a1d83ac944e5e3e8912e07b4e4a1143bef0b31a9063c9b1f574dc9fe47`。
输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/diagnostics/e5_chengdu_rule_gap30s_pilot10_reconstruction_seed42_20261121_attempt3`；run SHA `3258b86d2e5614a49ff531319bd8eadf72ca07ff52df717486969adae983b34d`；CPU总时长 172.82 秒，decode+score 154.69 秒，GPU 0小时。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_reconstruction --city chengdu --layout rule_gap30s --tokenizer artifacts/runs/chengdu/stage3_chengdu_e5_rule_gap30s_pilot10_tokenizer_seed42_attempt1 --manifest artifacts/pilot10/stage234_chengdu_pilot10_population_seed42_attempt1 --cost-run artifacts/stage3_e5/stage3_chengdu_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal artifacts/checks/stage3_chengdu_e5_pilot10_train_cost_terminal_seed42_attempt1 --model-terminal artifacts/checks/stage3_chengdu_e5_rule_gap30s_pilot10_tokenizer_terminal_seed42_attempt1 --encoded artifacts/stage3_e5_encoded/stage3_chengdu_e5_rule_gap30s_pilot10_full_native_encoding_seed42_attempt1 --output artifacts/diagnostics/e5_chengdu_rule_gap30s_pilot10_reconstruction_seed42_20261121_attempt3
```

### e5_porto_road_only_pilot10_reconstruction_seed42_20261121_attempt3

评价Git `22d133cdfb212a61ced91c13c5671c6ad1bac478`；来源模型Git `c08de90ae4ef631d199e080f022a1a57633ea5f4`，checkpoint SHA `f3140a578b21dca3b11ecfbd4870d277971e469693ad100d585c218d64db91b6`。
输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/diagnostics/e5_porto_road_only_pilot10_reconstruction_seed42_20261121_attempt3`；run SHA `a06ec8df4bf9d59f2334856be32657d63c79eddd61fa2c65787aa09c708a05d0`；CPU总时长 236.50 秒，decode+score 169.88 秒，GPU 0小时。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_reconstruction --city porto --layout road_only --tokenizer artifacts/runs/porto/stage3_porto_e5_road_only_pilot10_tokenizer_seed42_attempt1 --manifest artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --cost-run artifacts/stage3_e5/stage3_porto_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal artifacts/checks/stage3_porto_e5_pilot10_train_cost_terminal_seed42_attempt1 --model-terminal artifacts/checks/stage3_porto_e5_road_only_pilot10_tokenizer_terminal_seed42_attempt1 --encoded artifacts/stage3_e5_encoded/stage3_porto_e5_road_only_pilot10_full_native_encoding_seed42_attempt1 --output artifacts/diagnostics/e5_porto_road_only_pilot10_reconstruction_seed42_20261121_attempt3
```

### e5_porto_rule_gap0s_pilot10_reconstruction_seed42_20261121_attempt3

评价Git `22d133cdfb212a61ced91c13c5671c6ad1bac478`；来源模型Git `57ca4691c86a658f175575b189e056c65c2c8ed3`，checkpoint SHA `fee176d53bfef06696076af363e2890fdb2439927d03570fdb9bb0ccfdc37897`。
输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/diagnostics/e5_porto_rule_gap0s_pilot10_reconstruction_seed42_20261121_attempt3`；run SHA `d70cd166a1894d76599a480b19d60a930e0738ed3149dc67dcc1d475abe99c32`；CPU总时长 182.59 秒，decode+score 167.39 秒，GPU 0小时。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_reconstruction --city porto --layout rule_gap0s --tokenizer artifacts/runs/porto/stage3_porto_e5_rule_gap0s_pilot10_tokenizer_seed42_attempt1 --manifest artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --cost-run artifacts/stage3_e5/stage3_porto_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal artifacts/checks/stage3_porto_e5_pilot10_train_cost_terminal_seed42_attempt1 --model-terminal artifacts/checks/stage3_porto_e5_rule_gap0s_pilot10_tokenizer_terminal_seed42_attempt1 --encoded artifacts/stage3_e5_encoded/stage3_porto_e5_rule_gap0s_pilot10_full_native_encoding_seed42_attempt1 --output artifacts/diagnostics/e5_porto_rule_gap0s_pilot10_reconstruction_seed42_20261121_attempt3
```

### e5_porto_rule_gap15s_pilot10_reconstruction_seed42_20261121_attempt3

评价Git `22d133cdfb212a61ced91c13c5671c6ad1bac478`；来源模型Git `883b8c0aeff5e1bb2e7f3f1a67745f34ba67a3e7`，checkpoint SHA `fee176d53bfef06696076af363e2890fdb2439927d03570fdb9bb0ccfdc37897`。
输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/diagnostics/e5_porto_rule_gap15s_pilot10_reconstruction_seed42_20261121_attempt3`；run SHA `c3754a52500db9ecc04dd8974de77111ecd7939164eda218261aeddfd60ee1be`；CPU总时长 176.66 秒，decode+score 162.23 秒，GPU 0小时。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_reconstruction --city porto --layout rule_gap15s --tokenizer artifacts/runs/porto/stage3_porto_e5_rule_gap15s_pilot10_tokenizer_seed42_attempt1 --manifest artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --cost-run artifacts/stage3_e5/stage3_porto_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal artifacts/checks/stage3_porto_e5_pilot10_train_cost_terminal_seed42_attempt1 --model-terminal artifacts/checks/stage3_porto_e5_rule_gap15s_pilot10_tokenizer_terminal_seed42_attempt1 --encoded artifacts/stage3_e5_encoded/stage3_porto_e5_rule_gap15s_pilot10_full_native_encoding_seed42_attempt1 --output artifacts/diagnostics/e5_porto_rule_gap15s_pilot10_reconstruction_seed42_20261121_attempt3
```

### e5_porto_rule_gap30s_pilot10_reconstruction_seed42_20261121_attempt3

评价Git `22d133cdfb212a61ced91c13c5671c6ad1bac478`；来源模型Git `a87885317e44375e80fd3175cfd020cc1300a7fe`，checkpoint SHA `fee176d53bfef06696076af363e2890fdb2439927d03570fdb9bb0ccfdc37897`。
输出 `/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/diagnostics/e5_porto_rule_gap30s_pilot10_reconstruction_seed42_20261121_attempt3`；run SHA `8f0b75518d6451cc896e096def7b84f6b234050ee38c0869552a7b05c3fd76c0`；CPU总时长 174.29 秒，decode+score 160.47 秒，GPU 0小时。

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.stage3_e5_pilot10_reconstruction --city porto --layout rule_gap30s --tokenizer artifacts/runs/porto/stage3_porto_e5_rule_gap30s_pilot10_tokenizer_seed42_attempt1 --manifest artifacts/pilot10/stage234_porto_pilot10_population_seed42_attempt1 --cost-run artifacts/stage3_e5/stage3_porto_e5_pilot10_train_cost_seed42_attempt1 --cost-terminal artifacts/checks/stage3_porto_e5_pilot10_train_cost_terminal_seed42_attempt1 --model-terminal artifacts/checks/stage3_porto_e5_rule_gap30s_pilot10_tokenizer_terminal_seed42_attempt1 --encoded artifacts/stage3_e5_encoded/stage3_porto_e5_rule_gap30s_pilot10_full_native_encoding_seed42_attempt1 --output artifacts/diagnostics/e5_porto_rule_gap30s_pilot10_reconstruction_seed42_20261121_attempt3
```


## 本轮实际方法与差异表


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


## 本次进度归档与尚未完成项

历史CPU88项流程已核验完成并补回59张遗漏Notion记录，另修正1张旧运行中记录。本轮8个CPU评价均完成，合计1507.82进程秒、GPU0小时。a11cd0e首次加载因重复认证历史checkpoint主动取消、76b097e首次薄加载因软链接路径比较误报失败，均在解码前退出并保留；实际8组评价Git为22d133cdfb212a61ced91c13c5671c6ad1bac478。

2026-11-21 16:49+08资源核查仍为0/8空闲GPU；既有SFT激活诊断55源码SHA全部一致、输出尚不存在、未派发。下一步入口见reports/sft_next_action_20261121.md。尚未完成阶段二正式SFT/生成与理解评价、其余阶段三模块和阶段四统一多任务；TEST持续封存。