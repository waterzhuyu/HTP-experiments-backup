# 显式局部运动输入（第二轮，2026-11-13）

研究问题：第一轮中全球归一化GPS输入对完整tuple和重构影响很弱。只替换输入表示及其必要的第一层投影，检验显式局部空间/时间特征能否使quantized表示携带可用于重构的轨迹内容。Baseline为同城road+kmeans+no_position，不是HTP复现。

## 预定义探索门槛

全部四层PPL>=2、max_share<0.95；GPS oracle RMSE相对baseline不恶化超过5%；冻结内容消融后的GPS RMSE至少恶化5%。三项均满足才称本小样本验证通过。此门槛不证明H2生成或H3语义，也不支持显著性声明。结果不佳时保留负结果，不改门槛。

## 精确输入与支持

样本仍是一条native完整trip，1024 train / 256 validation，固定车辆隔离划分。无多视图、插值、重采样或新增标签。先在完整输入前缀中逐点计算特征，再按road occurrence切分。点i的6维输入依次为：当前road投影fraction s/L；投影残差东西dx/30米；南北dy/30米；log(1+v_i)/log(31)，其中v_i=||project(GPS_i)-project(GPS_(i-1))||/(t_i-t_(i-1))，单位m/s；log(1+Δt_i)/log(31)，Δt为秒；速度有效位。首点v=Δt=valid=0，其余valid=1；Δt必须为正。速度可跨road边界，使用前一个已观测点，不使用未来点。无速度裁剪、训练统计归一化或典型速度除法，因此不是E3'残差韵律实验。投影为geometry.py固定城市原点的局部等距近似，不改数据坐标系。

batch x形状为[该批全部非空road块数, 最大块点数,6]；padding为0，真实length mask。块内三次stride2、mask池化、64维两层因果Transformer保留；绝对块位置仍关闭。Linear(2,64)换为Linear(6,64)，在原所有模块初始化后替换，fork_rng保留共同参数初始化和后续训练shuffle RNG。所有模块从头训练，road embedding沿用原Node2Vec可训练；没有加载已训checkpoint或冻结模块。

每个非空road occurrence输出四层RQ完整tuple（32/64/128/256，dim64），TRAIN-only前4096块残差kmeans初始化不变。每层code及16桶duration各占一个token，空road保持EMPTY。token支持、半开duration语义及真实点数/时间条件同第一轮。四层tuple可精确查表求和，经post和duration embedding后输入原decoder；真实road ID/geometry继续作为条件。输出首点fraction、后续fraction差分及dxdy/30；累计fraction后裁剪用于GPS反变换，loss中不裁剪。

## 目标与训练

L=MSE(pred_percent,target_percent)+MSE(pred_dxy/30,target_dxy/30)+mean_l[MSE(stop(z),cumulative_e_l)+0.25*MSE(z,stop(cumulative_e_l))]。各点重构按有效点取mean，VQ按layer/latent均值；权重均1，commitment=0.25，无新增目标、对比损失、正负样本或多视图一致性。

seed42；5 epochs；batch8整trip；AdamW lr1e-4,wd0.01；clip1；cosine epoch scheduler至1e-5；float32；CPUthreads4；GPU6/7启动前复核空闲；deterministic_algorithms=False。按validation GPS RMSE选择best epoch，正式test不读。只做一次seed，没有跨seed统计。

## 冻结评估

same 256 validation；米制GPS/along-road/offset RMSE、tuple数、逐层used/PPL/max_share、平均token和duration误差。内容消融只把有效点的fraction设0.5、dx/dy/v设0；保留Δt与valid位、length、road、duration和empty槽位。模型与checkpoint冻结，无额外训练；完整tuple agreement分母为所有非空块，同时报各层agreement。为兼容旧结果JSON，该臂仍存储在constant_gps键，但content_intervention字段明确其局部特征操作，并非重新计算全部GPS派生量。shuffle仍按seed42在batch内置换完整tuple。duration-only仍用桶中心/cadence估计点数，裁剪[1,200]，只在评分时线性插值到参考时刻。消融保持时间支持，不是语义标签干预。

## 强制方法变更表

|方法组成|Baseline|本次实验|是否变化|
|---|---|---|---|
|样本物理单元|整trip再切road occurrence|相同|否|
|视图构造与覆盖范围|native原始点，无多视图|相同|否|
|输入特征与单位|MBR归一化lon/lat两维|fraction、dxdy米制缩放、秒级速度/Δt对数、valid六维|是|
|encoder/downsampling|Linear2→64，三次stride2，64维两层因果context，无块位置|Linear6→64，其余相同|仅首投影|
|token时间/空间支持|每个非空road occurrence一个四层tuple及duration|相同|否|
|quantizer/codebook|RQ4，32/64/128/256，dim64|相同|否|
|decoder与输出时间锚点|真实road/duration及点数parity；fraction差分+dxdy|相同|否|
|初始化与冻结模块|所有模块从头可训练；Node2Vec；TRAIN残差kmeans|相同流程，新首投影重初始化；共同模块和shuffle RNG相同|必要首层变化|
|reconstruction/VQ loss|fraction/dxy MSE及累计RQ loss|相同|否|
|新增loss与权重|无|无，不适用|否|
|训练数据与超参数|1024/256，seed42，5ep，AdamW等|相同|否|
|评估对齐与指标|oracle点数；冻结GPS常量干预|主重构对齐相同；干预改为局部特征常量，保留时间列|必要干预变化|

逐run的Git、完整命令、cache SHA、配置、日志、checkpoint、结果保存于artifacts/pilot及reports/results，并同步Notion卡片。prefix map matching、duration非真实路段时间、同城道路重叠和CRS未外查等第一轮局限继续适用。
