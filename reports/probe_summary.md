# 冻结表示探测结果

全部为same exploratory validation、seed42，不是独立确认或HTP复现。正的MAE下降表示改善。

|run|速度MAE下降 R+T+P vs R+T|停车MAE下降|类型macro-F1差|双proxy门槛|
|---|---:|---:|---:|---|
|probe_chengdu_gps_seed42|-0.67%|0.30%|-0.0140|False|
|probe_chengdu_local_motion_seed42|1.62%|-0.41%|+0.0013|False|
|probe_porto_gps_seed42|-2.79%|7.49%|+0.0316|False|
|probe_porto_local_motion_seed42|2.33%|2.51%|+0.0414|False|
