# H2 G-only启动前SFT/生成方法与门槛

先运行真实Qwen3-1.7B工程smoke：固定TRAIN前8trip、VAL前4做NLL/前2做生成，一epoch一次optimizer更新，seed42。之后两城road/road8各使用TRAIN1024、一epoch128次更新，VAL固定前64做NLL和生成。保持用户单seed快速验证。除数据量与步数外smoke/正式pilot同配置；smoke不用于性能选择。预注册工程gate=训练loss/gradient有限、新token行确实更新、全部请求样本生成能严格parse且GPS有限；任何失败如实记录，不作H2通过结论。

### 初始化、损失与优化

base=已校验Qwen3-1.7B本地权重（HF原Git未知，12文件SHA固定），torch2.12.1/transformers5.13.0/peft0.19.1。新token规则及tie契约见h2_generation_method；N(0,.02)seed1042，LoRA r16alpha32dropout.05,q/k/v/o/gate/up/down、seed42，旧base全部冻结。base与forward BF16/SDPA，全部可训LoRA/new-row参数及AdamW状态FP32；gradient checkpoint(use_reentrant=False)，input require grads，CPU4。单GPU，microbatch1，累积8trip，AdamW lr2e−4 wd.01，clip1，恒定lr/无scheduler/无warmup，无early stopping，保留最后一步，不按验证选择checkpoint。随机trip排列用CPUtorch.Generator seed42；deterministic=False；每个运行从base和相同初始化重新开始。

L = (1/B) Σ_trip mean_{answer+EOS tokens} CE(logits[t−1],target[t])，B=本累积组实际trip数。整个prompt和padding标签−100，非思考chat template(enable_thinking=False)。各trip等权，不是所有trip的token全局等权；不对强制road/marker token减权。NLL另外按答案token数加权，避免误称等同训练loss平均。无重构/RQ/aux损失更新，tokenizer全冻结，decoder不参与SFT。最长context4096，超长直接失败，不截断/丢样本。答案格式、输入条件白名单与encoder方法见共享方法。

### 生成与token-only GPS

固定VAL前64（smoke前2），seed42，batch1，temperature=.9,top_p=.95,top_k=0,beams1,repetition_penalty1,max_new_tokens2048，以新`<end>`为停止符。每个实例由给定route构造状态语法，强制合法格式/road顺序；模式码/时长/EMPTY和road8重复块由LLM采样。实际生成token数、单trip耗时（不含GPU GPS解码，包含LM推理/grammar）及峰值显存另报。两种切分只有相同推理上限和优化步数，不声称实际token/计算相同。若2048内未结束，保留原串、记失败，不将截断补齐为成功；分布指标只在成功子集与相同索引真实trip配对，另报成功率/失败数，不能隐去失败。工程gate要求全部成功。

严格使用token-only decoder，没有真实point count/parity/时间锚点，不执行reference interpolation；时长中心/cadence决定点数与锚点。GPS有界性、fraction超界、点数裁剪和速度>60m/s单独记录，不隐式修复。给定route和trip_type是合法任务条件；这不是endpoint-only路线生成，也不是类型理解评估。前缀预测/H4仍待执行。

### 生成指标定义

核对upstream `66b5f0c` 的stage4_evaluation.py，重新实现相同定义，不调用其读取official TEST的main。8指标：T-Dist=整trip haversine总距离分布JSD，S-Dist=相邻点距离JSD，Radius=点到经纬度均值中心的平均haversine距离分布JSD；公里单位。G-Den=100m grid计数cosine，连续重复grid仅计1，严格城市bounds内；G-Pat=最高100个density grid的原定义score（precision=intersection/100，recall=intersection/union，然后调和平均，并非通常分类F1）。R-Den/R-Pat同法按连续去重的generated opath（生成点所属道路）；EMPTY选择会改变它，完整route顺序本身被条件/语法强制，不能说学会路线选择。PR-Dist在源码中实际为point到assigned road最近点haversine距离的JSD，**不是均值**。8指标的generated GPS按原实现round6，real未round。

JSD使用base2、epsilon1e−10，加到各自归一化hist之后；bin边界是real/generated联合min/max外扩1e−6，边界数=min(max(int(log2(Nreal+Ngen))+1,5),50)，实际bins数比边界数少1，常数范围补1e−6。保留这个upstream自适应口径但不将其视为TRAIN拟合的固定分桶。PR额外报全精度分布Wasserstein米及real/generated均值米。

新物理分布用全精度生成GPS和生成timestamps；速度m/s bins=[0,.5,1,2,5,10,15,20,30,40,60,inf]；每trip最大连续停车时长（相邻速度≤.5m/s的连续dt求和，无停车为0）bins=[0,15,30,60,120,300,600,1800,inf]；点数bins=[0,20,40,80,120,160,200,400,800,inf]。固定定义不读取VAL拟合。分母为实际样本/interval数；无speed intervals则null并保留失败语义，不虚构0。报告新JS、平均点数、速度超60比例、城市越界比例。这些是长度/停车代理，与所有停车event分布/物理道路通行时长区别明确。

本轮H2探索比较：road vs road8在新模型同SFT配置下，分别报告8指标方向/相对差值和原始值，不对8个不同量纲直接求平均决定原HTP门槛。没有复现HTP E3-a，原H2正式gate仍“未检验”。这遵循用户跳过复现指令而非伪造baseline。

| 方法组成 | 所选tokenizer训练 | G-only SFT/生成 | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | 整trip由road或road8块构成 | 同trip的route条件→完整交错token答案 | 任务变化 |
| 视图构造与覆盖范围 | native全trip | 同样，无多视图/前缀 | 否 |
| 输入特征与单位 | local6米/秒 | 冻结encoder生成目标；LLM仅city/start/type/route | 是 |
| encoder/downsampling | CNN stride8+causal block context | 全冻结；LLM为Qwen3 28层hidden2048 | 新LM |
| token 时间/空间支持 | RQ4/块+秒时长 | 同checkpoint支持，交错自回归 | 采样方式变化 |
| quantizer/codebook | TRAIN kmeans RQ4 | 全冻结，不更新 | 是 |
| decoder 与输出时间锚点 | oracle真实点数/时间 | 冻结decoder，生成时长中心推n/parity/锚点 | 是 |
| 初始化与冻结模块 | tokenizer从头全训 | tokenizer/base冻结，预训练Qwen+LoRA/new rows随机 | 是 |
| reconstruction/VQ loss | fraction+xy+RQ | 不优化；答案CE | 是 |
| 新增 loss 与权重 | aux1 | aux不更新，CE权重1，无其它 | 是 |
| 训练数据与超参数 | 1024/256,5ep | 1024/64,1ep/128步；smoke8/4/1步 | 是 |
| 评估对齐与指标 | oracle重构/health | 分布8指标+物理分布、真正生成、无参考对齐 | 是 |

记录每run的base-manifest、checkpoint、cache、corpus、adapter SHA，实际Git、GPU、精度、参数数、序列长度、耗时、结果/失败。完整GPS/生成串和adapter只在4090保存。所有前序失败和这次工程失败都进Notion看板。
