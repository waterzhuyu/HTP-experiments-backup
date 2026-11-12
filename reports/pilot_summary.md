# 新方案单种子快速验证

用户要求：跳过HTP复现；seed42快速验证；仅使用空闲GPU6/7并行。

|城市|切分|初始化|量化前位置编码|GPS oracle RMSE(m)|Token/trip|完整tuple|逐层used|健康门槛|
|---|---|---|---|---:|---:|---:|---|---|
|chengdu|road8|train_kmeans|True|104.940|159.50|487|32 / 37 / 64 / 119|True|
|chengdu|road8|uniform|True|110.363|159.50|1|1 / 1 / 1 / 1|False|
|chengdu|road|train_kmeans|True|94.649|153.51|419|31 / 47 / 65 / 123|True|
|chengdu|road|uniform|True|99.018|153.51|1|1 / 1 / 1 / 1|False|
|porto|road8|uniform|True|60.340|228.61|1|1 / 1 / 1 / 1|False|
|porto|road|uniform|True|58.091|227.25|1|1 / 1 / 1 / 1|False|

## 冻结诊断

- pilot_chengdu_road8_kmeans_seed42: constant-GPS tuple agreement=0.9182; shuffle RMSE change=6.21%; constant GPS change=-0.00%; duration-only change=13.13%.
- pilot_chengdu_road_kmeans_seed42: constant-GPS tuple agreement=0.9109; shuffle RMSE change=6.88%; constant GPS change=0.02%; duration-only change=10.53%.

## 解释边界

健康门槛不等同token具有语义、生成或理解效果。主表使用真实点数与时间锚点；duration-only另报。初始化改变与切分改变分别归因。无HTP复现、无多seed、无LLM SFT、无正式test或生成八指标。

时长是观测点的半开支持区间，不是精确道路通行时间；跨越无GPS道路的时间会计入前一观测块。这是当前采样稀疏条件下的重要局限。
