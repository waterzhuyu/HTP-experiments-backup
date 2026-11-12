# probe_porto_local_motion_weighted_seed42

状态：completed。预定义双运动proxy门槛：False。负结果保留；不能把proxy增量等同语义或LLM任务提升。

Git: 571052ee51cfeb9009dc57d4aced18d0d81b5436

```bash
cd /workspace/guozuyu/HTP-hierarchical-tokenizer
CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.probe --run artifacts/pilot/porto_road_local_motion_seed42 --output artifacts/probes/probe_porto_local_motion_weighted_seed42 --pooling backward_seconds
```

|输入组|类型macro-F1|速度MAE m/s|停车比例MAE|
|---|---:|---:|---:|
|constant|0.2279|2.3969|0.0690|
|P|0.3641|1.8642|0.0538|
|Z|0.4097|1.5846|0.0423|
|P_L1|0.3562|1.9272|0.0586|
|P_L2|0.3734|2.1529|0.0665|
|P_L3|0.3000|2.3418|0.0684|
|P_L4|0.3503|2.2776|0.0664|
|R|0.3924|1.4399|0.0666|
|R_T|0.4262|0.7774|0.0540|
|R_P|0.4247|1.0992|0.0526|
|R_T_P|0.3866|0.7740|0.0497|
|R_T_Z|0.3954|0.7892|0.0427|

## 本次冻结时间加权probe的精确方法

本run不训练tokenizer；加载指定best.pt，原encoder/quantizer/decoder权重全冻结，不执行GPS decode。整trip样本1024train/256validation，same车辆隔离探索集。速度/停车标签按后向观测区间加权：mean_speed=Σ(v_iΔt_i)/ΣΔt_i，stop_fraction=Σ(Δt_i·1[v_i<=0.5m/s])/ΣΔt_i；i>0，首点不贡献。trip_type仍为flag/call_type，不用于tokenizer监督。

对非空road块B，W_B为终点落入块的后向Δt之和。P是完整4层RQ tuple查表求和64维，再按W_B归一化加权；Z和P_L1..4同样权重。R改为Σ_{i>0}Δt_i·原始Node2Vec(opath_i)/ΣΔt_i，128维；EMPTY不贡献权重。T不变：log1p(点数、cpath数、总秒数、Δt均值/std)。R/P/R+P/R+T/R+T+P/R+T+Z、四层P和constant均比较。R与P使用同一观测时间支持；原均值probe的R包含所有cpath，本run的R定义不同，因此跨pooling增益不能全部归因P。

TRAIN-only StandardScaler；Ridge alpha10/SVD，目标Σ(y−Xw−b)^2+10||w||²；分类balanced LogisticRegression C1/lbfgs/max_iter2000/tol1e-4/random_state42，L2类别平衡交叉熵。没有超参搜索、没有额外tokenizer loss、没有视图或正负样本，回归不裁剪。GPU冻结提取，CPU拟合；输出特征维数与标签分布见JSON。

主要比较为同pooling下R+T+P对R+T的速度和停车MAE，分别要求>=5%下降作为本次次要诊断门槛；分类macro-F1为次要。它不能替换辅助目标实验预注册的原均值probe主要门槛，也不是独立确认、H3语义或token-only生成。真实Δt是额外观测信息；所有decoder目标、输出时间锚点和GPS重构均不适用。

|组成|同checkpoint均值probe|本次时间加权probe|变化|
|---|---|---|---|
|样本物理单元|整trip1024/256|相同|否|
|视图覆盖|native|相同，无重采样|否|
|输入特征与单位|源checkpoint配置|相同|否|
|encoder/downsampling|源CNN三次stride2+因果context|相同并冻结|否|
|token支持|每非空road完整RQ tuple|相同|否|
|quantizer/codebook|RQ4 32/64/128/256 dim64|相同冻结|否|
|decoder和时间锚点|不解码|不解码|不适用|
|初始化/冻结|加载指定best.pt|同一best.pt全冻结|否|
|reconstruction/VQ loss|不优化|不优化|不适用|
|新增loss权重|probe CE/L2和Ridge alpha10|相同|否|
|数据与超参|固定1024/256、seed42|相同|否|
|评估聚合/指标|非空块等权P，cpath等权R|P按W_B，R按同一后向区间权重；原F1/MAE/RMSE/R²|聚合改变|

源checkpoint为辅助模型时，其物理辅助训练需另看源run方法；本probe仍全部冻结、无新增训练。正式test未使用；前缀map matching、CRS和共享道路等原局限保留。


完整解析记录与结果：

```json
{
  "run": {
    "experiment_id": "probe_porto_local_motion_weighted_seed42",
    "status": "completed",
    "git_revision": "571052ee51cfeb9009dc57d4aced18d0d81b5436",
    "training_revision": "d91e0b00cb8a33dd1e863b063f0c30920e5b0eda",
    "training_config": {
      "experiment_id": "pilot_porto_road_local_motion_seed42",
      "kind": "pilot_input_ablation",
      "city": "porto",
      "mode": "road",
      "quantizer_init": "train_kmeans",
      "block_position": false,
      "seed": 42,
      "cache": "artifacts/data/porto/cache.pkl",
      "output": "artifacts/pilot/porto_road_local_motion_seed42",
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
      "cache_sha256": "76e6905e4289604a9cae1e6ea9391f146328374780ea61c678a806b9f9430bda",
      "cuda_visible_devices": "7",
      "torch_version": "2.12.1+cu130",
      "deterministic_algorithms": false,
      "status": "completed",
      "elapsed_seconds": 118.94088149629533
    },
    "checkpoint": "artifacts/pilot/porto_road_local_motion_seed42/best.pt",
    "checkpoint_sha256": "238085311796292bd15a56bf57463bee0bf446bea1524531e5bbf2fd5873e5ed",
    "cache_sha256": "76e6905e4289604a9cae1e6ea9391f146328374780ea61c678a806b9f9430bda",
    "seed": 42,
    "cuda_visible_devices": "5",
    "sample_unit": "whole native trip; pooled nonempty road-block latents",
    "pooling": "backward_seconds",
    "road_pooling": "observed opath weighted by backward seconds; same support as P/Z",
    "split": "same 1024 train / 256 validation; exploratory, not independent confirmation",
    "tokenizer_frozen": true,
    "tokenizer_training_added": 0,
    "official_test_records_used": false,
    "classifiers": "StandardScaler(train only)+LogisticRegression(C=1,class_weight=balanced,lbfgs,max_iter=2000,tol=1e-4,seed=42)",
    "regressors": "StandardScaler(train only)+Ridge(alpha=10,solver=svd); no clipping of predictions",
    "targets": "trip label; duration-weighted observed speed m/s; observed interval stop-time fraction v<=0.5m/s",
    "elapsed_seconds": 13.50279938057065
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
          "macro_f1": 0.3641252613445838,
          "accuracy": 0.40625,
          "balanced_accuracy": 0.3649882120555626
        },
        "mean_speed_mps": {
          "mae": 1.8642012301892303,
          "rmse": 2.3965688132152665,
          "r2": 0.30470683287425837
        },
        "stop_time_fraction": {
          "mae": 0.053768394027880806,
          "rmse": 0.06882404145161915,
          "r2": 0.3906121595437916
        }
      },
      "Z": {
        "trip_type": {
          "macro_f1": 0.4096931644221596,
          "accuracy": 0.43359375,
          "balanced_accuracy": 0.41892934136187926
        },
        "mean_speed_mps": {
          "mae": 1.5845559283707575,
          "rmse": 1.9609856746643137,
          "r2": 0.5344814444549775
        },
        "stop_time_fraction": {
          "mae": 0.04226983142043308,
          "rmse": 0.05394802619312297,
          "r2": 0.625575239511056
        }
      },
      "P_L1": {
        "trip_type": {
          "macro_f1": 0.35617760617760624,
          "accuracy": 0.40234375,
          "balanced_accuracy": 0.35663642687226543
        },
        "mean_speed_mps": {
          "mae": 1.9271920857541787,
          "rmse": 2.455103256167571,
          "r2": 0.2703280036347109
        },
        "stop_time_fraction": {
          "mae": 0.058594990718467826,
          "rmse": 0.07417703326024154,
          "r2": 0.2921318689452217
        }
      },
      "P_L2": {
        "trip_type": {
          "macro_f1": 0.37338976746364333,
          "accuracy": 0.40234375,
          "balanced_accuracy": 0.3791357365872308
        },
        "mean_speed_mps": {
          "mae": 2.1528648321599784,
          "rmse": 2.7222570588227497,
          "r2": 0.1028885087428748
        },
        "stop_time_fraction": {
          "mae": 0.06647145380704127,
          "rmse": 0.08469759594519789,
          "r2": 0.07709795509752881
        }
      },
      "P_L3": {
        "trip_type": {
          "macro_f1": 0.29996392496392493,
          "accuracy": 0.33203125,
          "balanced_accuracy": 0.30071537424068645
        },
        "mean_speed_mps": {
          "mae": 2.3418311790045623,
          "rmse": 3.253716791437268,
          "r2": -0.28158569622962815
        },
        "stop_time_fraction": {
          "mae": 0.06836161177792191,
          "rmse": 0.09630634134903521,
          "r2": -0.1932273798979891
        }
      },
      "P_L4": {
        "trip_type": {
          "macro_f1": 0.3503417012476546,
          "accuracy": 0.37890625,
          "balanced_accuracy": 0.3546140244679495
        },
        "mean_speed_mps": {
          "mae": 2.277640729511961,
          "rmse": 2.869188030283987,
          "r2": 0.0034337498822415435
        },
        "stop_time_fraction": {
          "mae": 0.06641820220803395,
          "rmse": 0.08503281520465447,
          "r2": 0.06977810702985288
        }
      },
      "R": {
        "trip_type": {
          "macro_f1": 0.39235869189697586,
          "accuracy": 0.4140625,
          "balanced_accuracy": 0.39922834097956755
        },
        "mean_speed_mps": {
          "mae": 1.4399390217726529,
          "rmse": 1.9373300371804785,
          "r2": 0.5456449301156678
        },
        "stop_time_fraction": {
          "mae": 0.06662670272160542,
          "rmse": 0.08679935841083736,
          "r2": 0.030726205194189782
        }
      },
      "R_T": {
        "trip_type": {
          "macro_f1": 0.42618266677691724,
          "accuracy": 0.44921875,
          "balanced_accuracy": 0.43573645448366677
        },
        "mean_speed_mps": {
          "mae": 0.7773529351012398,
          "rmse": 1.0586001878877618,
          "r2": 0.8643399140378601
        },
        "stop_time_fraction": {
          "mae": 0.05398752580397603,
          "rmse": 0.07062184242034689,
          "r2": 0.35835985509055013
        }
      },
      "R_P": {
        "trip_type": {
          "macro_f1": 0.4246928943033979,
          "accuracy": 0.45703125,
          "balanced_accuracy": 0.4290579467737139
        },
        "mean_speed_mps": {
          "mae": 1.0992287993894,
          "rmse": 1.4687163871691433,
          "r2": 0.7388656306471166
        },
        "stop_time_fraction": {
          "mae": 0.0526258266840636,
          "rmse": 0.06664716877310782,
          "r2": 0.4285518235531499
        }
      },
      "R_T_P": {
        "trip_type": {
          "macro_f1": 0.3865597073454024,
          "accuracy": 0.421875,
          "balanced_accuracy": 0.38940638141965084
        },
        "mean_speed_mps": {
          "mae": 0.7740407351889786,
          "rmse": 1.0502045176004295,
          "r2": 0.8664831988732877
        },
        "stop_time_fraction": {
          "mae": 0.04971743033685305,
          "rmse": 0.0620679644044919,
          "r2": 0.5043804305778066
        }
      },
      "R_T_Z": {
        "trip_type": {
          "macro_f1": 0.3954074501364453,
          "accuracy": 0.421875,
          "balanced_accuracy": 0.4019801888195064
        },
        "mean_speed_mps": {
          "mae": 0.7891945061112504,
          "rmse": 1.0581453218879704,
          "r2": 0.8644564715521663
        },
        "stop_time_fraction": {
          "mae": 0.04272621067138148,
          "rmse": 0.053467867878913874,
          "r2": 0.632210629332008
        }
      }
    },
    "increment_over_road_time": {
      "mean_speed_mps": 0.0042608701436623875,
      "stop_time_fraction": 0.0790941130109819,
      "trip_type_macro_f1": -0.03962295943151484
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
    "elapsed_seconds": 13.50279938057065,
    "peak_gpu_memory_mib": 184.49462890625
  }
}
```
