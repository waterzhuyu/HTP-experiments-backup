# probe_chengdu_local_motion_seed42

状态：completed。预定义双运动proxy门槛：False。负结果保留；不能把proxy增量等同语义或LLM任务提升。

Git: 08a5832da781d8e47a8a8574cb5167ffc2444caa

```bash
cd /workspace/guozuyu/HTP-hierarchical-tokenizer
CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.probe --run artifacts/pilot/chengdu_road_local_motion_seed42 --output artifacts/probes/probe_chengdu_local_motion_seed42 --pooling mean
```

|输入组|类型macro-F1|速度MAE m/s|停车比例MAE|
|---|---:|---:|---:|
|constant|0.4286|1.9567|0.0806|
|P|0.5815|1.7584|0.0718|
|Z|0.5881|1.5407|0.0669|
|P_L1|0.5560|1.7783|0.0728|
|P_L2|0.5592|1.8586|0.0786|
|P_L3|0.4921|1.9321|0.0792|
|P_L4|0.5068|1.9906|0.0800|
|R|0.6045|1.5427|0.0810|
|R_T|0.6207|1.1486|0.0695|
|R_P|0.6257|1.3517|0.0727|
|R_T_P|0.6220|1.1300|0.0698|
|R_T_Z|0.6331|1.1054|0.0678|

# 冻结表示探测（新方案，不是HTP复现）

目的：比较同城road+kmeans+no_position的GPS输入模型与local_motion模型，区分道路、时间支持及量化pattern对运动proxy与出行类型的增量。每个冻结checkpoint独立构成一个实验；所有probe种子42，没有多seed。预定义主要筛选：R+T+P对R+T的速度MAE和停车占比MAE都降低至少5%。类型macro-F1提升至少1个百分点单独报告，不用它替代主要运动proxy门槛。

## 样本、特征和标签

缓存中的1024整trip训练、256整trip验证，车辆隔离，same exploratory validation；tokenizer checkpoint此前也用此validation选择，故不是独立确认。official test不用于任何拟合或指标。无视图、重采样、插值、prefix或额外GPS解码。本probe读取的输入仍由原checkpoint配置决定，GPS/局部6维、切分、normalization、encoder三次stride2和因果context完全不改。

- R：原始cache Node2Vec128维，按cpath occurrence（包括EMPTY、重复访问）做均值；不使用训练后road embedding替代。
- T：5维log1p(原始点数、cpath occurrence数、总秒数、相邻Δt秒均值、Δt总体标准差)。它有意控制长度/时长/采样率，不给速度或停车标签。
- P：每个非空road block的完整RQ tuple查表求和得64维，再对整trip的非空块等权均值；没有duration或road ID混入P。
- P_L1..4：对应各层64维codebook向量，非空块等权均值。不能用某一层代替完整tuple结论。
- Z：量化前64维连续context，同样均值，作为连续输入对照。
- 比较constant、R、P、R+P、R+T、R+T+P、R+T+Z、P_L1..4。维数依次为不适用、128、64、192、133、197、197、各64。均值池化不含顺序，是明确受限的线性probe。

监督标签：trip_type为Chengdu flag二类或Porto call_type三类，只用于probe训练/验证，不监督tokenizer；当前不开展使用同一弱标签的E4训练。mean_speed_mps=Σ(v_i Δt_i)/ΣΔt_i，stop_time_fraction=Σ(Δt_i 1[v_i<=0.5m/s])/ΣΔt_i，i从第二个原始点开始；v_i为相邻GPS米制欧氏距离/Δt。它们只是观测运动proxy，不是真实路段拥堵或非路口异常停车语义，也未用自由流/典型速度。

## 拟合与指标

所有tokenizer参数冻结，加载各自best.pt并eval，无dropout、无梯度、无新增量化训练，码本4层32/64/128/256、dim64保持不变。TRAIN-only StandardScaler逐维标准化后，分类用LogisticRegression(C=1,class_weight=balanced,solver=lbfgs,max_iter=2000,tol=1e-4,random_state=42)，相当于带L2的类别平衡交叉熵线性头；两个回归各用Ridge(alpha=10,solver=svd)，目标Σ(y-Xw-b)^2+10||w||²。不搜索超参；validation不参与scaler、probe拟合或模型选择。回归输出不裁剪。constant分别为训练集多数类别和训练均值。

分类报macro-F1、accuracy、balanced accuracy；回归报MAE、RMSE、R²，速度单位m/s，停车比例单位[0,1]。以R+T为主要baseline，报告R+T+P的相对MAE下降与macro-F1绝对百分点差。单seed差值不能称统计显著。

无GPS decode，因此GPS重构loss、时间锚点/插值、新增tokenizer loss、正负样本、epoch和decoder训练均不适用。GPU只提取冻结表示，CPU拟合probe；记录完整经过时间与峰值显存，不把全部时间误认为纯GPU计算。

## 方法差异表（同城GPS模型→local_motion模型的两份probe）

|组成|GPS冻结baseline|local_motion冻结实验|是否变化|
|---|---|---|---|
|样本物理单元|整trip 1024/256|相同|否|
|视图构造覆盖|native，无视图|相同|否|
|输入特征单位|归一化GPS2维|局部fraction、dxdy/30、对数速度/Δt、valid6维|是，源checkpoint变化|
|encoder/downsampling|原CNN三次stride2+因果context，无块位置|同下采样，首层6维投影|仅首投影|
|token支持|整road occurrence完整四层tuple|相同|否|
|quantizer|RQ4，32/64/128/256|相同结构，不同已训权重|权重变化|
|decoder与时间锚点|未执行解码|未执行解码|不适用|
|初始化/冻结|加载GPS best.pt并冻结|加载local_motion best.pt并冻结|checkpoint变化|
|重构/VQ loss|不优化|不优化|不适用|
|新增loss权重|线性分类交叉熵L2 C1；Ridge L2 alpha10|相同|否|
|训练数据超参|1024 probe train，固定超参|相同|否|
|评估对齐指标|256整trip，F1/MAE/RMSE/R²|相同trip一一对应|否|

每个run目录保存run.json（源checkpoint和cache SHA256）、metrics.json、features.npz、probes.pkl；只将小JSON和详细Markdown提交及同步Notion，特征/模型留在4090s。源方法的duration/完整map-matching/CRS/共享道路局限仍适用。


完整解析记录与结果：

```json
{
  "run": {
    "experiment_id": "probe_chengdu_local_motion_seed42",
    "status": "completed",
    "git_revision": "08a5832da781d8e47a8a8574cb5167ffc2444caa",
    "training_revision": "d91e0b00cb8a33dd1e863b063f0c30920e5b0eda",
    "training_config": {
      "experiment_id": "pilot_chengdu_road_local_motion_seed42",
      "kind": "pilot_input_ablation",
      "city": "chengdu",
      "mode": "road",
      "quantizer_init": "train_kmeans",
      "block_position": false,
      "seed": 42,
      "cache": "artifacts/data/chengdu/cache.pkl",
      "output": "artifacts/pilot/chengdu_road_local_motion_seed42",
      "train_size": 1024,
      "val_size": 256,
      "epochs": 5,
      "batch_size": 8,
      "learning_rate": 0.0001,
      "weight_decay": 0.01,
      "gradient_clip": 1,
      "cpu_threads": 4,
      "device": "cuda",
      "feature_mode": "local_motion",
      "git_revision": "d91e0b00cb8a33dd1e863b063f0c30920e5b0eda",
      "cache_sha256": "a096ee9ddc84842c6ad358ca9195367db92736dca845cde849af6aec88242d0c",
      "cuda_visible_devices": "6",
      "torch_version": "2.12.1+cu130",
      "deterministic_algorithms": false,
      "status": "completed",
      "elapsed_seconds": 117.36628319881856
    },
    "checkpoint": "artifacts/pilot/chengdu_road_local_motion_seed42/best.pt",
    "checkpoint_sha256": "91ebf1de8bbf0c8df47aab438f43bf21890043b64c7d7216ced8c0c4d38bcea9",
    "cache_sha256": "a096ee9ddc84842c6ad358ca9195367db92736dca845cde849af6aec88242d0c",
    "seed": 42,
    "cuda_visible_devices": "5",
    "sample_unit": "whole native trip; mean pooled nonempty road-block latents",
    "split": "same 1024 train / 256 validation; exploratory, not independent confirmation",
    "tokenizer_frozen": true,
    "tokenizer_training_added": 0,
    "official_test_records_used": false,
    "classifiers": "StandardScaler(train only)+LogisticRegression(C=1,class_weight=balanced,lbfgs,max_iter=2000,tol=1e-4,seed=42)",
    "regressors": "StandardScaler(train only)+Ridge(alpha=10,solver=svd); no clipping of predictions",
    "targets": "trip label; duration-weighted observed speed m/s; observed interval stop-time fraction v<=0.5m/s",
    "elapsed_seconds": 12.645659917965531
  },
  "results": {
    "metrics": {
      "constant": {
        "trip_type": {
          "macro_f1": 0.42857142857142855,
          "accuracy": 0.75,
          "balanced_accuracy": 0.5
        },
        "mean_speed_mps": {
          "mae": 1.9566740352328194,
          "rmse": 2.534688596065211,
          "r2": -0.007808019829713464
        },
        "stop_time_fraction": {
          "mae": 0.08055457544102348,
          "rmse": 0.09892109139904495,
          "r2": -0.0024048133650149683
        }
      },
      "P": {
        "trip_type": {
          "macro_f1": 0.5814861040307979,
          "accuracy": 0.63671875,
          "balanced_accuracy": 0.6067708333333333
        },
        "mean_speed_mps": {
          "mae": 1.758379635182508,
          "rmse": 2.3248641329903266,
          "r2": 0.15214078804255915
        },
        "stop_time_fraction": {
          "mae": 0.07176227347279568,
          "rmse": 0.09046113387328987,
          "r2": 0.16171943217126694
        }
      },
      "Z": {
        "trip_type": {
          "macro_f1": 0.588071229349925,
          "accuracy": 0.6484375,
          "balanced_accuracy": 0.609375
        },
        "mean_speed_mps": {
          "mae": 1.5407397846320339,
          "rmse": 2.022251919780845,
          "r2": 0.3584963954075655
        },
        "stop_time_fraction": {
          "mae": 0.06692164553869714,
          "rmse": 0.0848537960556192,
          "r2": 0.26242209823723606
        }
      },
      "P_L1": {
        "trip_type": {
          "macro_f1": 0.5560089777596409,
          "accuracy": 0.6015625,
          "balanced_accuracy": 0.5885416666666667
        },
        "mean_speed_mps": {
          "mae": 1.7782945266318468,
          "rmse": 2.3573947129414132,
          "r2": 0.12824750581776156
        },
        "stop_time_fraction": {
          "mae": 0.07279520804599654,
          "rmse": 0.09111139481677967,
          "r2": 0.149624507816443
        }
      },
      "P_L2": {
        "trip_type": {
          "macro_f1": 0.5592484467400255,
          "accuracy": 0.640625,
          "balanced_accuracy": 0.5677083333333333
        },
        "mean_speed_mps": {
          "mae": 1.8585738644367298,
          "rmse": 2.443398594194913,
          "r2": 0.06347963094828502
        },
        "stop_time_fraction": {
          "mae": 0.07863401114843488,
          "rmse": 0.09803172100571915,
          "r2": 0.01553881225509024
        }
      },
      "P_L3": {
        "trip_type": {
          "macro_f1": 0.4921248296444529,
          "accuracy": 0.55078125,
          "balanced_accuracy": 0.5078125
        },
        "mean_speed_mps": {
          "mae": 1.93206401373736,
          "rmse": 2.5180098572822183,
          "r2": 0.0054114846207978795
        },
        "stop_time_fraction": {
          "mae": 0.07918589127869527,
          "rmse": 0.09697812184667584,
          "r2": 0.03658615592384307
        }
      },
      "P_L4": {
        "trip_type": {
          "macro_f1": 0.5068455452356382,
          "accuracy": 0.5625,
          "balanced_accuracy": 0.5260416666666667
        },
        "mean_speed_mps": {
          "mae": 1.9905878380017565,
          "rmse": 2.574362570329637,
          "r2": -0.03960417059859411
        },
        "stop_time_fraction": {
          "mae": 0.08000523154078415,
          "rmse": 0.09816357698177411,
          "r2": 0.012888764149709853
        }
      },
      "R": {
        "trip_type": {
          "macro_f1": 0.6045474268853597,
          "accuracy": 0.65234375,
          "balanced_accuracy": 0.6380208333333333
        },
        "mean_speed_mps": {
          "mae": 1.542668440345669,
          "rmse": 2.0349696048411756,
          "r2": 0.3504023548714693
        },
        "stop_time_fraction": {
          "mae": 0.08100241652105131,
          "rmse": 0.1003800350991723,
          "r2": -0.03219091254516826
        }
      },
      "R_T": {
        "trip_type": {
          "macro_f1": 0.6207407407407407,
          "accuracy": 0.671875,
          "balanced_accuracy": 0.6510416666666667
        },
        "mean_speed_mps": {
          "mae": 1.1486218252761118,
          "rmse": 1.5549687551438893,
          "r2": 0.6207095376021792
        },
        "stop_time_fraction": {
          "mae": 0.06947711579123839,
          "rmse": 0.08735570400405518,
          "r2": 0.2182860162606438
        }
      },
      "R_P": {
        "trip_type": {
          "macro_f1": 0.6257309941520468,
          "accuracy": 0.6875,
          "balanced_accuracy": 0.6458333333333333
        },
        "mean_speed_mps": {
          "mae": 1.3516652256087665,
          "rmse": 1.7707930085155068,
          "r2": 0.5081143130595143
        },
        "stop_time_fraction": {
          "mae": 0.07265726648172953,
          "rmse": 0.09215903988606222,
          "r2": 0.1299559766588141
        }
      },
      "R_T_P": {
        "trip_type": {
          "macro_f1": 0.6220109478536444,
          "accuracy": 0.6796875,
          "balanced_accuracy": 0.6458333333333333
        },
        "mean_speed_mps": {
          "mae": 1.1299741723199035,
          "rmse": 1.5336587596581444,
          "r2": 0.6310342385663292
        },
        "stop_time_fraction": {
          "mae": 0.06976004065071921,
          "rmse": 0.08753850212841358,
          "r2": 0.21501100722511013
        }
      },
      "R_T_Z": {
        "trip_type": {
          "macro_f1": 0.6330625895843287,
          "accuracy": 0.68359375,
          "balanced_accuracy": 0.6640625
        },
        "mean_speed_mps": {
          "mae": 1.1054458360172563,
          "rmse": 1.510410893271522,
          "r2": 0.6421353452086742
        },
        "stop_time_fraction": {
          "mae": 0.06783204443904897,
          "rmse": 0.08495185984180267,
          "r2": 0.260716305922014
        }
      }
    },
    "increment_over_road_time": {
      "mean_speed_mps": 0.01623480639654895,
      "stop_time_fraction": -0.004072202138196701,
      "trip_type_macro_f1": 0.0012702071129037096
    },
    "proxy_gate_passed": false,
    "feature_dimensions": {
      "P": 64,
      "Z": 64,
      "P_L1": 64,
      "P_L2": 64,
      "P_L3": 64,
      "P_L4": 64,
      "R": 128,
      "R_T": 133,
      "R_P": 192,
      "R_T_P": 197,
      "R_T_Z": 197
    },
    "label_counts": {
      "train": {
        "0": 274,
        "1": 750
      },
      "validation": {
        "0": 64,
        "1": 192
      }
    },
    "elapsed_seconds": 12.645659917965531,
    "peak_gpu_memory_mib": 243.666015625
  }
}
```
