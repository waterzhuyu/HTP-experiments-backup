# E5：路段内规则细切快速筛选

Baseline为同城road_local_motion；实验只把mode从road改rule。相同1024train/256val，seed42、5ep、所有超参、局部6维输入、无绝对块位置、RQ4码本及TRAIN-kmeans、decoder和损失均保留。不执行HTP复现或LLM生成。

对每个cpath occurrence的连续观测索引idx，先置cuts=[0]。在块内k=1..n-1，若前一个点是全trip首点则跳过，因为其speed=0仅占位；否则在(speed[k]<=0.5 m/s)与(speed[k-1]<=0.5 m/s)的真假变化，或|speed[k]-speed[k-1]|>=5 m/s时，在k之前切分。speed_i=||project(GPS_i)-project(GPS_(i-1))||/Δt_i；只使用历史和当前点，不用未来点。不设最短块长，允许singleton；EMPTY路段仍保留，不跨road合并。所有原始点覆盖恰好一次，块duration、16桶、原始点数/parity及米制GPS重构与baseline相同。

预定义探索筛选：四层PPL>=2且max_share<0.95；GPS oracle RMSE相对同城road_local_motion降低至少5%，同时平均token数增幅不超过20%。这是成本受限的初筛，不是完整率失真曲线或匹配token预算的正式H2；不改门槛。若初筛不通过不推进学习式边界。

无新增loss或监督标签，所有参数重新训练，共同参数初始化使用seed42。样本/批顺序不变，但切分改变输入块数、kmeans前4096块的物理覆盖、decoder mask和量化目标聚合，必须作为切分的连带变化记录，不能说量化初始数值相同。训练时duration仍是观测支持，非真实路段时间。

|组成|Baseline|本实验|是否变化|
|---|---|---|---|
|样本物理单元|整trip/road occurrence|整trip/规则road子块|块单位变化|
|视图构造覆盖|native原始点|相同，点不增删|否|
|输入特征单位|局部6维，过去差分速度/秒|相同|否|
|encoder/downsampling|三次stride2+因果context无块位置|相同，但块数/length改变|连带变化|
|token支持|每非空road occurrence一个RQ tuple|每规则子块一个tuple，同road可重复|是|
|quantizer/codebook|RQ4、32/64/128/256|结构相同|否|
|decoder/时间锚点|原始点数/真实road/duration|同机制作用于子块|支持改变|
|初始化/冻结|TRAIN-kmeans前4096块，全部可训练|同过程但块集合变化|初始化样本随切分变|
|重构/VQ loss|point MSE+累计RQ|同公式和权重，RQ按新块平均|聚合单位改变|
|新增loss/权重|无|无|否|
|数据与超参|1024/256、5ep、seed42等|相同|否|
|评估指标对齐|原GPS时刻/点数；均值token数和健康|相同原点一一对齐；预算不严格相同|token预算变化|

逐run完整命令、Git、配置、cache hash、JSON、best.pt和日志均记入报告及Notion。验证尚未包含真正的生成八指标、语义或采样鲁棒性。
