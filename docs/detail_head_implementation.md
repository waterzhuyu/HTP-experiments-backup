# E-detail 数学模块：已实现，尚未进行实验

`detail_head.py`只提供局部坐标基、回归/独立异方差高斯/AR(1)三个小头及条件似然、采样。已另实现detail_data冻结decoder特征提取（见detail_feature_method）；尚未实现训练入口、GPS评估、实验配置，不能将单元测试视为E-detail实验完成。后续接入前必须补完整12项差异表、数据对齐与预注册门槛。

局部坐标基按城市米制投影后的road polyline构建，零长相邻段忽略；fraction先clip[0,1]，累计弧长定位段，正好在内部折点采用后段，终点采用末段。矩阵列为前向单位切向t和左法向n；global offset = [t,n] local offset。对端点最近投影，切向偏移可能不为0，因此两个局部分量都保留。不可将lon/lat度坐标直接传入。

计划使用冻结RQ+decoder输出的每点hidden64；模块为Linear64→256/ReLU→mean2，支持复制原dxy_head首层，mean层零初始化。三个小头共享这些初始参数，初始化独立CPUseed42且不改变外部RNG。输入不包含目标offset。regression仅优化局部两维MSE；gaussian和ar1增加同一Linear256→scale2，初始weight0、bias使sigma=5/30；sigma=clamp(softplus(raw)+0.01,max=100/30)，目标单位为offset_m/30，物理标准差下界0.3m、上界100m。方差界属于显式建模限制，未来报告须包含触界比例。

独立高斯rho=0。AR1每个局部分量有一个全局可训rho=0.99 sigmoid(raw_rho)，初始0.1，只支持非负相关。每个road occurrence重新开始；给定相邻观测间隔/city cadence的ratio g_t>0，alpha_t=rho^g_t，块首alpha=0。标准化残差e_t=(y_t−mu_t)/sigma_t，条件e_t|e_(t−1)~N(alpha_t e_(t−1),1−alpha_t²)。似然包括每点log(sigma_t)和条件方差项：

L = mean_{点,两局部分量}[0.5(e_t−alpha_t e_(t−1))²/(1−alpha_t²) + log sigma_t + 0.5 log(1−alpha_t²) + 0.5 log(2pi)]。

块首按标准正态起步；这是normalized offset的每维平均NLL，若报告米制每维NLL需加log30。不能把不同目标的MSE/NLL数值直接比较。采样依相同递推从独立正态innovation得到e，再输出mu+sigma e，显式传入generator，未来训练seed与采样seed须分别记录。reset用于隔离不同块，禁止跨trip串接；不使用真实future offset作为生成条件。

数学测试检查局部基/折点/重复点的逆变换、不规则间隔AR1条件似然与稠密多元正态精确一致、块首reset后与独立高斯相同，以及共同初始化和RNG隔离。它们尚未证明真实轨迹上的改善。下一步应冻结已有码、原decoder与token支持，只训练小头，分别报告相对原Cartesian回归和匹配局部回归的差异；新局部目标、方差头及AR1的同时变化必须拆开描述。流匹配对照仍未实现。
