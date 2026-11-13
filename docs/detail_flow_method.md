# E-detail 流匹配小头：单seed容量对照（启动前固定）

原方案要求flow matching小头参考。本次实现**块内时间卷积的条件流匹配**，比较已完成AR(1)；它是容量/分布族对照，不是数学上界，也不是原HTP复现。依据 [Lipman等 Flow Matching for Generative Modeling，v2，式22–23](https://arxiv.org/html/2210.02747v2) 的条件高斯线性路径；这里的条件、架构、超参和评价是本项目选择，未称为论文默认配置。

## 数据、输入与模型

复用detail_features_{city}_seed42的完整TRAIN1024/VAL256冻结缓存，SHA保持。样本是native整trip，batch8trip；每trip的每个live road occurrence独立作为一个长度n块，CNN不跨块。隐藏输入h[n,64]来自原RQ lookup/真实点数与parity/原冻结decoder；目标y[n,2]是原fraction处切向、左法向偏移除30m。特征和目标来源/对齐与前6个小头相同，不重新编码。无多视图、无新的标准化或标签，official TEST仍排除；道路在用户划分间共享。geometry严格与cache对齐，等级仅用于评价。

按当前8trip内所有live块pad成[B,max_n,64]，target[B,max_n,2]、mask[B,max_n]。输入v网络为[h, x_t, t]共67通道，Conv1d67→64(k3,pad1)、SiLU、Conv64→64(k3,pad1)、SiLU、Conv64→2(k1)，stride1不降采样，单次速度场感受野5点，非因果（块内flow状态共同演化），不跨块/道路。每层激活和输出均乘mask，padding不进入loss；给padding任意值不得影响有效输出。推理多次ODE后影响范围可超过5点。全网络可训；其它tokenizer/decoder/道路表示冻结。两层conv用PyTorch默认Kaiming-uniform及bias，输出层weight/bias零；独立seed42 fork RNG。不复制原dxy trunk，参数数由run精确记录；因此与AR同时改变初始化、时序架构、分布族和目标，不将改善归因于单一loss。

## 路径与损失

每step对每块独立t~Uniform[0,1)，每有效点及padding分别ε~N(0,I2)，独立训练generator42043；同块共用t。σ_min=0.01（归一化，物理0.3m）。

```text
x_t = (1 - 0.99*t) * epsilon + t*y
u_target = y - 0.99*epsilon
L = mean_{有效点,2坐标} (v_theta(h,x_t,t) - u_target)^2
```

唯一loss权重1；无重构/VQ/蒸馏/分类附加loss。不把FM MSE当作density NLL。终点分布是目标加0.3m高斯平滑的条件路径；不计算连续normalizing-flow密度ODE，NLL明确不适用。

## 预算、生成与评估

两城各一个run，seed42，CPU float32/4线程；TRAIN1024、5epoch/640step、8trip、AdamW lr0.001/wd0.01/betas(0.9,0.999)/eps1e−8/clip1，恒定LR，无earlystop，final checkpoint。每epoch独立shuffle generator42，训练noise独立42043，deterministic_algorithms=False。与AR同样本/步数/优化器，计算量和参数量不同。保存head.pt/state/config及SHA，GPS/features留remote。

抽样：ε0~N(0,I)，显式Euler32步，dt=1/32，t=0,...,31/32；不裁剪生成offset，无自适应步数/重试/挑样。每个batch独立padding、每块独立noise，mask始终置零。主分布评估只取一份seed42042样本，保持VAL顺序。这是一次推理RNG，不是多seed实验；同seed与Gaussian不意味着逐元素共享noise（padding消费顺序不同）。

另用seed42044、4对正负noise做8次ODE的反向配对Monte Carlo均值估计，用于mean8_GPS_RMSE。它不是解析条件均值，不能宣称与AR均值等精度；不使用这8份draw计算主W/ACF或挑选最佳draw。均值误差只作带该限制的保护项。

解码与首轮oracle头相同：真实codes/真实count/parity/native时间，固定原预测fraction及其道路切向基，offset×30m后加到道路位置，输出lon/lat；不声称LLM生成。原Cartesian reference与AR run逐指标字典精确一致才允许比较。全部原8指标/速度停车长度JS/PR-W/横向W与均值方差/ACF1..5/各道路等级方差均报。pointwise/sample/mean8 GPS只适用此oracle点对齐；稀疏等级保留，null相关不当好结果。

预设容量gate：相对同城AR(1)，ACF1绝对误差下降≥5%；横向W、PR-W、速度JS、停车JS、mean8 GPS RMSE各不恶化>5%。未通过则不追加epochs、seed或变门槛，不把流模型称为上界；是否扩展到生成token需按该筛选结果决定。

| 方法组成 | AR(1)对照 | 流匹配小头 | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | native整trip/live块 | 同缓存/顺序 | 否 |
| 视图构造与覆盖范围 | 无多视图 | 相同 | 否 |
| 输入特征与单位 | h64，目标局部offset/30m | h64+flow状态2+t1，目标同单位 | 是 |
| encoder/downsampling | 冻结tokenizer/原decoder | 相同冻结；新head两层k3卷积stride1 | head架构变化 |
| token时间/空间支持 | frozen road RQ4+duration/oracle点数 | 相同 | 否 |
| quantizer/codebook | 冻结RQ32/64/128/256 | 相同lookup | 否 |
| decoder与输出时间锚点 | μσ+正ρ AR递推，真实时间 | 同道路/fraction/时间；Euler32条件流 | 分布与抽样变化 |
| 初始化与冻结模块 | 原dxy trunk+新μ/σ/rho | 新卷积全部scratch，output零；其余同冻结 | 是 |
| reconstruction/VQ loss | 本轮无tokenizer训练 | 相同 | 不适用 |
| 新增loss与权重 | AR归一化NLL | CFM速度MSE，权重1 | 是 |
| 训练数据与超参数 | 1024/256、640步、AdamW、seed42 | 相同预算/优化器，额外noise42043 | 参数量/计算量不同 |
| 评估对齐与指标 | oracle256、解析μ、sample42042 | 同分布评价，均值MC8(seed42044) | 均值估计方法变化 |
