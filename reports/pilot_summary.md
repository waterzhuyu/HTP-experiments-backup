# 新方案单种子快速验证

用户要求：跳过HTP复现；seed42快速验证；仅使用空闲GPU6/7并行。

|城市|切分|输入|初始化|量化前位置编码|运动辅助λ|GPS oracle RMSE(m)|Token/trip|完整tuple|逐层used|健康门槛|
|---|---|---|---|---|---|---:|---:|---:|---|---|
|chengdu|road8|gps|train_kmeans|True|0|104.940|159.50|487|32 / 37 / 64 / 119|True|
|chengdu|road8|gps|uniform|True|0|110.363|159.50|1|1 / 1 / 1 / 1|False|
|chengdu|road|gps|train_kmeans|False|0|98.146|153.51|809|10 / 15 / 41 / 84|True|
|chengdu|road|gps|train_kmeans|True|0|94.649|153.51|419|31 / 47 / 65 / 123|True|
|chengdu|road|local_motion|train_kmeans|False|0|97.381|153.51|1855|24 / 31 / 57 / 86|True|
|chengdu|road|local_motion|train_kmeans|False|1.0|88.117|153.51|1905|14 / 40 / 76 / 123|True|
|chengdu|road|gps|uniform|True|0|99.018|153.51|1|1 / 1 / 1 / 1|False|
|chengdu|rule|local_motion|train_kmeans|False|0|68.381|213.39|5016|29 / 47 / 87 / 153|True|
|porto|road8|gps|train_kmeans|True|0|61.610|228.61|438|32 / 54 / 65 / 106|True|
|porto|road8|gps|uniform|True|0|60.340|228.61|1|1 / 1 / 1 / 1|False|
|porto|road|gps|train_kmeans|False|0|57.165|227.25|583|11 / 28 / 55 / 95|False|
|porto|road|gps|train_kmeans|True|0|63.085|227.25|405|32 / 50 / 72 / 94|True|
|porto|road|local_motion|train_kmeans|False|0|47.320|227.25|3536|29 / 47 / 76 / 136|True|
|porto|road|local_motion|train_kmeans|False|1.0|45.950|227.25|2482|16 / 46 / 80 / 147|True|
|porto|road|gps|uniform|True|0|58.091|227.25|1|1 / 1 / 1 / 1|False|
|porto|rule|local_motion|train_kmeans|False|0|32.474|276.93|2993|23 / 46 / 84 / 147|True|

## 冻结诊断

- pilot_chengdu_road8_kmeans_seed42: content-ablation tuple agreement=0.9182; shuffle RMSE change=6.21%; content-ablation change=-0.00%; duration-only change=13.13%.
- pilot_chengdu_road_kmeans_no_position_seed42: content-ablation tuple agreement=0.8676; shuffle RMSE change=6.20%; content-ablation change=0.07%; duration-only change=8.26%.
- pilot_chengdu_road_kmeans_seed42: content-ablation tuple agreement=0.9109; shuffle RMSE change=6.88%; content-ablation change=0.02%; duration-only change=10.53%.
- pilot_chengdu_road_local_motion_seed42: content-ablation tuple agreement=0.0122; shuffle RMSE change=11.42%; content-ablation change=5.88%; duration-only change=12.05%.
- pilot_chengdu_road_motion_aux_seed42: content-ablation tuple agreement=0.0016; shuffle RMSE change=26.74%; content-ablation change=43.90%; duration-only change=16.74%.
- pilot_porto_road8_kmeans_seed42: content-ablation tuple agreement=0.9242; shuffle RMSE change=2.95%; content-ablation change=0.00%; duration-only change=4.17%.
- pilot_porto_road_kmeans_no_position_seed42: content-ablation tuple agreement=0.8726; shuffle RMSE change=9.71%; content-ablation change=-0.04%; duration-only change=2.32%.
- pilot_porto_road_kmeans_seed42: content-ablation tuple agreement=0.9204; shuffle RMSE change=-0.12%; content-ablation change=0.10%; duration-only change=4.00%.
- pilot_porto_road_local_motion_seed42: content-ablation tuple agreement=0.0054; shuffle RMSE change=66.21%; content-ablation change=49.82%; duration-only change=8.85%.
- pilot_porto_road_motion_aux_seed42: content-ablation tuple agreement=0.0027; shuffle RMSE change=103.30%; content-ablation change=85.93%; duration-only change=0.47%.

## 解释边界

健康门槛不等同token具有语义、生成或理解效果。主表使用真实点数与时间锚点；duration-only另报。初始化改变与切分改变分别归因。无HTP复现、无多seed、无LLM SFT、无正式test或生成八指标。

时长是观测点的半开支持区间，不是精确道路通行时间；跨越无GPS道路的时间会计入前一观测块。这是当前采样稀疏条件下的重要局限。
