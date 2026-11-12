# 新方案单种子快速验证

用户要求：跳过HTP复现；seed42快速验证；按运行时检查的空闲GPU5/6/7并行，实际卡号逐run记录。

|Run|城市|切分|输入|初始化|量化前位置编码|运动辅助λ|GPS oracle RMSE(m)|Token/trip|完整tuple|逐层used|健康门槛|
|---|---|---|---|---|---|---|---:|---:|---:|---|---|
|pilot_chengdu_road8_kmeans_seed42|chengdu|road8|gps|train_kmeans|True|0|104.940|159.50|487|32 / 37 / 64 / 119|True|
|pilot_chengdu_road8_seed42|chengdu|road8|gps|uniform|True|0|110.363|159.50|1|1 / 1 / 1 / 1|False|
|pilot_chengdu_road_absolute_fullprior_seed42|chengdu|road|local_motion|train_kmeans|False|1.0|90.063|153.51|616|2 / 27 / 54 / 81|False|
|pilot_chengdu_road_absolute_prior_seed42|chengdu|road|local_motion|train_kmeans|False|1.0|89.657|153.51|580|2 / 22 / 50 / 76|False|
|pilot_chengdu_road_fsq512_aux_seed42|chengdu|road|local_motion|none|False|1.0|88.252|95.64|335|335|True|
|pilot_chengdu_road_kmeans_no_position_seed42|chengdu|road|gps|train_kmeans|False|0|98.146|153.51|809|10 / 15 / 41 / 84|True|
|pilot_chengdu_road_kmeans_seed42|chengdu|road|gps|train_kmeans|True|0|94.649|153.51|419|31 / 47 / 65 / 123|True|
|pilot_chengdu_road_local_motion_seed42|chengdu|road|local_motion|train_kmeans|False|0|97.381|153.51|1855|24 / 31 / 57 / 86|True|
|pilot_chengdu_road_motion_aux_seed42|chengdu|road|local_motion|train_kmeans|False|1.0|88.117|153.51|1905|14 / 40 / 76 / 123|True|
|pilot_chengdu_road_relative_fullprior_seed42|chengdu|road|local_motion_relative|train_kmeans|False|1.0|90.799|153.51|749|6 / 32 / 58 / 91|False|
|pilot_chengdu_road_relative_prior_seed42|chengdu|road|local_motion_relative|train_kmeans|False|1.0|85.871|153.51|440|4 / 22 / 48 / 77|False|
|pilot_chengdu_road_seed42|chengdu|road|gps|uniform|True|0|99.018|153.51|1|1 / 1 / 1 / 1|False|
|pilot_chengdu_road_vq512_aux_seed42|chengdu|road|local_motion|train_kmeans|False|1.0|93.024|95.64|17|17|True|
|pilot_chengdu_rule_local_motion_seed42|chengdu|rule|local_motion|train_kmeans|False|0|68.381|213.39|5016|29 / 47 / 87 / 153|True|
|pilot_porto_road8_kmeans_seed42|porto|road8|gps|train_kmeans|True|0|61.610|228.61|438|32 / 54 / 65 / 106|True|
|pilot_porto_road8_seed42|porto|road8|gps|uniform|True|0|60.340|228.61|1|1 / 1 / 1 / 1|False|
|pilot_porto_road_absolute_fullprior_seed42|porto|road|local_motion|train_kmeans|False|1.0|48.505|227.25|1770|9 / 45 / 91 / 159|False|
|pilot_porto_road_absolute_prior_seed42|porto|road|local_motion|train_kmeans|False|1.0|39.159|227.25|1979|8 / 45 / 85 / 162|False|
|pilot_porto_road_fsq512_aux_seed42|porto|road|local_motion|none|False|1.0|42.371|153.17|377|377|True|
|pilot_porto_road_kmeans_no_position_seed42|porto|road|gps|train_kmeans|False|0|57.165|227.25|583|11 / 28 / 55 / 95|False|
|pilot_porto_road_kmeans_seed42|porto|road|gps|train_kmeans|True|0|63.085|227.25|405|32 / 50 / 72 / 94|True|
|pilot_porto_road_local_motion_seed42|porto|road|local_motion|train_kmeans|False|0|47.320|227.25|3536|29 / 47 / 76 / 136|True|
|pilot_porto_road_motion_aux_seed42|porto|road|local_motion|train_kmeans|False|1.0|45.950|227.25|2482|16 / 46 / 80 / 147|True|
|pilot_porto_road_relative_fullprior_seed42|porto|road|local_motion_relative|train_kmeans|False|1.0|43.019|227.25|2907|16 / 47 / 92 / 191|True|
|pilot_porto_road_relative_prior_seed42|porto|road|local_motion_relative|train_kmeans|False|1.0|44.154|227.25|2709|14 / 42 / 88 / 167|True|
|pilot_porto_road_seed42|porto|road|gps|uniform|True|0|58.091|227.25|1|1 / 1 / 1 / 1|False|
|pilot_porto_road_vq512_aux_seed42|porto|road|local_motion|train_kmeans|False|1.0|53.465|153.17|3|3|True|
|pilot_porto_rule_local_motion_seed42|porto|rule|local_motion|train_kmeans|False|0|32.474|276.93|2993|23 / 46 / 84 / 147|True|

## 冻结诊断

- pilot_chengdu_road8_kmeans_seed42: content-ablation tuple agreement=0.9182; shuffle RMSE change=6.21%; content-ablation change=-0.00%; duration-only change=13.13%.
- pilot_chengdu_road_absolute_fullprior_seed42: content-ablation tuple agreement=0.0036; shuffle RMSE change=19.51%; content-ablation change=51.22%; duration-only change=11.02%.
- pilot_chengdu_road_absolute_prior_seed42: content-ablation tuple agreement=0.0034; shuffle RMSE change=22.09%; content-ablation change=51.35%; duration-only change=11.43%.
- pilot_chengdu_road_fsq512_aux_seed42: content-ablation tuple agreement=0.0079; shuffle RMSE change=20.30%; content-ablation change=41.56%; duration-only change=17.66%.
- pilot_chengdu_road_kmeans_no_position_seed42: content-ablation tuple agreement=0.8676; shuffle RMSE change=6.20%; content-ablation change=0.07%; duration-only change=8.26%.
- pilot_chengdu_road_kmeans_seed42: content-ablation tuple agreement=0.9109; shuffle RMSE change=6.88%; content-ablation change=0.02%; duration-only change=10.53%.
- pilot_chengdu_road_local_motion_seed42: content-ablation tuple agreement=0.0122; shuffle RMSE change=11.42%; content-ablation change=5.88%; duration-only change=12.05%.
- pilot_chengdu_road_motion_aux_seed42: content-ablation tuple agreement=0.0016; shuffle RMSE change=26.74%; content-ablation change=43.90%; duration-only change=16.74%.
- pilot_chengdu_road_relative_fullprior_seed42: content-ablation tuple agreement=0.0049; shuffle RMSE change=14.43%; content-ablation change=42.36%; duration-only change=16.31%.
- pilot_chengdu_road_relative_prior_seed42: content-ablation tuple agreement=0.0089; shuffle RMSE change=29.26%; content-ablation change=65.22%; duration-only change=15.77%.
- pilot_chengdu_road_vq512_aux_seed42: content-ablation tuple agreement=0.0853; shuffle RMSE change=12.52%; content-ablation change=30.16%; duration-only change=15.34%.
- pilot_porto_road8_kmeans_seed42: content-ablation tuple agreement=0.9242; shuffle RMSE change=2.95%; content-ablation change=0.00%; duration-only change=4.17%.
- pilot_porto_road_absolute_fullprior_seed42: content-ablation tuple agreement=0.0021; shuffle RMSE change=46.10%; content-ablation change=51.91%; duration-only change=10.50%.
- pilot_porto_road_absolute_prior_seed42: content-ablation tuple agreement=0.0003; shuffle RMSE change=89.78%; content-ablation change=132.85%; duration-only change=5.51%.
- pilot_porto_road_fsq512_aux_seed42: content-ablation tuple agreement=0.0131; shuffle RMSE change=68.42%; content-ablation change=100.22%; duration-only change=9.96%.
- pilot_porto_road_kmeans_no_position_seed42: content-ablation tuple agreement=0.8726; shuffle RMSE change=9.71%; content-ablation change=-0.04%; duration-only change=2.32%.
- pilot_porto_road_kmeans_seed42: content-ablation tuple agreement=0.9204; shuffle RMSE change=-0.12%; content-ablation change=0.10%; duration-only change=4.00%.
- pilot_porto_road_local_motion_seed42: content-ablation tuple agreement=0.0054; shuffle RMSE change=66.21%; content-ablation change=49.82%; duration-only change=8.85%.
- pilot_porto_road_motion_aux_seed42: content-ablation tuple agreement=0.0027; shuffle RMSE change=103.30%; content-ablation change=85.93%; duration-only change=0.47%.
- pilot_porto_road_relative_fullprior_seed42: content-ablation tuple agreement=0.0011; shuffle RMSE change=66.95%; content-ablation change=83.56%; duration-only change=9.94%.
- pilot_porto_road_relative_prior_seed42: content-ablation tuple agreement=0.0013; shuffle RMSE change=72.56%; content-ablation change=106.26%; duration-only change=9.74%.
- pilot_porto_road_vq512_aux_seed42: content-ablation tuple agreement=0.1989; shuffle RMSE change=10.90%; content-ablation change=30.96%; duration-only change=2.53%.

## 解释边界

健康门槛不等同token具有语义、生成或理解效果。主表使用真实点数与时间锚点；duration-only另报。初始化改变与切分改变分别归因。无HTP复现、无多seed、无LLM SFT、无正式test或生成八指标。

时长是观测点的半开支持区间，不是精确道路通行时间；跨越无GPS道路的时间会计入前一观测块。这是当前采样稀疏条件下的重要局限。
