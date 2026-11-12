# probe_porto_gps_seed42

状态：completed。预定义双运动proxy门槛：False。负结果保留；不能把proxy增量等同语义或LLM任务提升。

Git: 08a5832da781d8e47a8a8574cb5167ffc2444caa

```bash
cd /workspace/guozuyu/HTP-hierarchical-tokenizer
CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.probe --run artifacts/pilot/porto_road_kmeans_no_position_seed42 --output artifacts/probes/probe_porto_gps_seed42 --pooling mean
```

|输入组|类型macro-F1|速度MAE m/s|停车比例MAE|
|---|---:|---:|---:|
|constant|0.2279|2.3969|0.0690|
|P|0.3722|1.9905|0.0587|
|Z|0.3661|1.9261|0.0585|
|P_L1|0.3329|2.0375|0.0600|
|P_L2|0.4030|2.2092|0.0655|
|P_L3|0.4186|2.1217|0.0645|
|P_L4|0.3509|2.2055|0.0668|
|R|0.4308|1.4990|0.0673|
|R_T|0.4028|0.8097|0.0537|
|R_P|0.4606|0.9955|0.0526|
|R_T_P|0.4344|0.8324|0.0496|
|R_T_Z|0.4477|0.8304|0.0493|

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
    "experiment_id": "probe_porto_gps_seed42",
    "status": "completed",
    "git_revision": "08a5832da781d8e47a8a8574cb5167ffc2444caa",
    "training_revision": "40613bfb51272e32d651af55ab4d27eb174d9a3f",
    "training_config": {
      "experiment_id": "pilot_porto_road_kmeans_no_position_seed42",
      "kind": "pilot_position_ablation",
      "city": "porto",
      "mode": "road",
      "quantizer_init": "train_kmeans",
      "block_position": false,
      "seed": 42,
      "cache": "artifacts/data/porto/cache.pkl",
      "output": "artifacts/pilot/porto_road_kmeans_no_position_seed42",
      "train_size": 1024,
      "val_size": 256,
      "epochs": 5,
      "batch_size": 8,
      "learning_rate": 0.0001,
      "weight_decay": 0.01,
      "gradient_clip": 1,
      "cpu_threads": 4,
      "device": "cuda",
      "git_revision": "40613bfb51272e32d651af55ab4d27eb174d9a3f",
      "cache_sha256": "76e6905e4289604a9cae1e6ea9391f146328374780ea61c678a806b9f9430bda",
      "cuda_visible_devices": "7",
      "torch_version": "2.12.1+cu130",
      "deterministic_algorithms": false,
      "status": "completed",
      "elapsed_seconds": 119.61589478328824
    },
    "checkpoint": "artifacts/pilot/porto_road_kmeans_no_position_seed42/best.pt",
    "checkpoint_sha256": "60310cbae5ecae49d211c3ea6e35804e737fa0d48236e9c8245f82521d57d105",
    "cache_sha256": "76e6905e4289604a9cae1e6ea9391f146328374780ea61c678a806b9f9430bda",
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
    "elapsed_seconds": 12.102161630988121
  },
  "results": {
    "metrics": {
      "constant": {
        "trip_type": {
          "macro_f1": 0.22793487574978577,
          "accuracy": 0.51953125,
          "balanced_accuracy": 0.3333333333333333
        },
        "mean_speed_mps": {
          "mae": 2.396855965934366,
          "rmse": 2.938036515184158,
          "r2": -0.04496689642902174
        },
        "stop_time_fraction": {
          "mae": 0.06901144979830928,
          "rmse": 0.08816519252579516,
          "r2": -1.7872131485408005e-05
        }
      },
      "P": {
        "trip_type": {
          "macro_f1": 0.3722129393605531,
          "accuracy": 0.3984375,
          "balanced_accuracy": 0.38385290556900725
        },
        "mean_speed_mps": {
          "mae": 1.9904897731654125,
          "rmse": 2.509485454117619,
          "r2": 0.237644531613883
        },
        "stop_time_fraction": {
          "mae": 0.05866465298133262,
          "rmse": 0.0747510930428852,
          "r2": 0.28113301869680773
        }
      },
      "Z": {
        "trip_type": {
          "macro_f1": 0.3660896457781598,
          "accuracy": 0.38671875,
          "balanced_accuracy": 0.374956193449726
        },
        "mean_speed_mps": {
          "mae": 1.9260500950543524,
          "rmse": 2.4717356954432725,
          "r2": 0.2604079854727037
        },
        "stop_time_fraction": {
          "mae": 0.058512652469700166,
          "rmse": 0.07516665230956067,
          "r2": 0.2731180938474569
        }
      },
      "P_L1": {
        "trip_type": {
          "macro_f1": 0.33286640504905524,
          "accuracy": 0.35546875,
          "balanced_accuracy": 0.3382522779406143
        },
        "mean_speed_mps": {
          "mae": 2.037471102779167,
          "rmse": 2.564820136664132,
          "r2": 0.20365366827208198
        },
        "stop_time_fraction": {
          "mae": 0.05999543562888096,
          "rmse": 0.07622364149803468,
          "r2": 0.2525316174731228
        }
      },
      "P_L2": {
        "trip_type": {
          "macro_f1": 0.40297063742513145,
          "accuracy": 0.4140625,
          "balanced_accuracy": 0.42211527229089674
        },
        "mean_speed_mps": {
          "mae": 2.2091724486050963,
          "rmse": 2.748608518127706,
          "r2": 0.08543636146839473
        },
        "stop_time_fraction": {
          "mae": 0.0655321252281455,
          "rmse": 0.08115252309894767,
          "r2": 0.15273845538303565
        }
      },
      "P_L3": {
        "trip_type": {
          "macro_f1": 0.4185780851865531,
          "accuracy": 0.44140625,
          "balanced_accuracy": 0.42620255617858205
        },
        "mean_speed_mps": {
          "mae": 2.121697487921673,
          "rmse": 2.6543221314466066,
          "r2": 0.14710530950916922
        },
        "stop_time_fraction": {
          "mae": 0.06447650976905003,
          "rmse": 0.08052756781981692,
          "r2": 0.16573772426560796
        }
      },
      "P_L4": {
        "trip_type": {
          "macro_f1": 0.3509388347096066,
          "accuracy": 0.3828125,
          "balanced_accuracy": 0.35265268573977315
        },
        "mean_speed_mps": {
          "mae": 2.205526707391151,
          "rmse": 2.7646403881668005,
          "r2": 0.0747364560671353
        },
        "stop_time_fraction": {
          "mae": 0.06684351472182995,
          "rmse": 0.08462380177980793,
          "r2": 0.07870544151261072
        }
      },
      "R": {
        "trip_type": {
          "macro_f1": 0.430778878602494,
          "accuracy": 0.4609375,
          "balanced_accuracy": 0.4351490484686292
        },
        "mean_speed_mps": {
          "mae": 1.4989575729037732,
          "rmse": 2.0108517210130334,
          "r2": 0.5105050126604221
        },
        "stop_time_fraction": {
          "mae": 0.06729037407482455,
          "rmse": 0.08765992903057501,
          "r2": 0.011411234631860667
        }
      },
      "R_T": {
        "trip_type": {
          "macro_f1": 0.402777947333907,
          "accuracy": 0.4375,
          "balanced_accuracy": 0.40571834777622023
        },
        "mean_speed_mps": {
          "mae": 0.8097273304085649,
          "rmse": 1.1277407244828574,
          "r2": 0.8460404326500333
        },
        "stop_time_fraction": {
          "mae": 0.05365603190381829,
          "rmse": 0.07070531680811087,
          "r2": 0.35684213279807486
        }
      },
      "R_P": {
        "trip_type": {
          "macro_f1": 0.4605995068282173,
          "accuracy": 0.48828125,
          "balanced_accuracy": 0.46752739900598955
        },
        "mean_speed_mps": {
          "mae": 0.9954619737558468,
          "rmse": 1.3384669768681003,
          "r2": 0.7831280044626798
        },
        "stop_time_fraction": {
          "mae": 0.052609568246237644,
          "rmse": 0.06870361634379325,
          "r2": 0.3927428508399132
        }
      },
      "R_T_P": {
        "trip_type": {
          "macro_f1": 0.43441159250585476,
          "accuracy": 0.46484375,
          "balanced_accuracy": 0.44035738180196254
        },
        "mean_speed_mps": {
          "mae": 0.832357548408305,
          "rmse": 1.1344983262364554,
          "r2": 0.844189804162276
        },
        "stop_time_fraction": {
          "mae": 0.0496362665975137,
          "rmse": 0.064256209841898,
          "r2": 0.4688176311062252
        }
      },
      "R_T_Z": {
        "trip_type": {
          "macro_f1": 0.4476658808069054,
          "accuracy": 0.48046875,
          "balanced_accuracy": 0.4530845121277771
        },
        "mean_speed_mps": {
          "mae": 0.8303936250012303,
          "rmse": 1.1275639592026938,
          "r2": 0.8460886929861382
        },
        "stop_time_fraction": {
          "mae": 0.04927537180303869,
          "rmse": 0.06465516055486041,
          "r2": 0.4622011982135761
        }
      }
    },
    "increment_over_road_time": {
      "mean_speed_mps": -0.027947948833987768,
      "stop_time_fraction": 0.0749173049827887,
      "trip_type_macro_f1": 0.03163364517194778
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
        "0": 302,
        "1": 473,
        "2": 249
      },
      "validation": {
        "0": 64,
        "1": 133,
        "2": 59
      }
    },
    "elapsed_seconds": 12.102161630988121,
    "peak_gpu_memory_mib": 184.3828125
  }
}
```
