# probe_chengdu_local_motion_weighted_seed42

状态：completed。预定义双运动proxy门槛：True。负结果保留；不能把proxy增量等同语义或LLM任务提升。

Git: 571052ee51cfeb9009dc57d4aced18d0d81b5436

```bash
cd /workspace/guozuyu/HTP-hierarchical-tokenizer
CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.probe --run artifacts/pilot/chengdu_road_local_motion_seed42 --output artifacts/probes/probe_chengdu_local_motion_weighted_seed42 --pooling backward_seconds
```

|输入组|类型macro-F1|速度MAE m/s|停车比例MAE|
|---|---:|---:|---:|
|constant|0.4286|1.9567|0.0806|
|P|0.6007|1.7433|0.0655|
|Z|0.5698|1.4237|0.0570|
|P_L1|0.4571|1.7837|0.0668|
|P_L2|0.5902|1.8189|0.0787|
|P_L3|0.4909|1.9320|0.0796|
|P_L4|0.5182|2.0064|0.0790|
|R|0.5899|1.5426|0.0794|
|R_T|0.6289|1.1441|0.0678|
|R_P|0.6463|1.3227|0.0658|
|R_T_P|0.6430|1.0846|0.0611|
|R_T_Z|0.6100|1.0197|0.0546|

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
    "experiment_id": "probe_chengdu_local_motion_weighted_seed42",
    "status": "completed",
    "git_revision": "571052ee51cfeb9009dc57d4aced18d0d81b5436",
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
    "elapsed_seconds": 13.56400297395885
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
          "macro_f1": 0.6006674889356454,
          "accuracy": 0.6640625,
          "balanced_accuracy": 0.6197916666666667
        },
        "mean_speed_mps": {
          "mae": 1.7432814040678095,
          "rmse": 2.2865712575271226,
          "r2": 0.1798409747165035
        },
        "stop_time_fraction": {
          "mae": 0.06548780147079739,
          "rmse": 0.08267929570630297,
          "r2": 0.2997407057106227
        }
      },
      "Z": {
        "trip_type": {
          "macro_f1": 0.5697632839876994,
          "accuracy": 0.6328125,
          "balanced_accuracy": 0.5885416666666667
        },
        "mean_speed_mps": {
          "mae": 1.4236631724155813,
          "rmse": 1.8870571204990876,
          "r2": 0.4414028946734546
        },
        "stop_time_fraction": {
          "mae": 0.056980055715099676,
          "rmse": 0.0710024203992251,
          "r2": 0.48356977518544997
        }
      },
      "P_L1": {
        "trip_type": {
          "macro_f1": 0.45705196182396607,
          "accuracy": 0.5,
          "balanced_accuracy": 0.4791666666666667
        },
        "mean_speed_mps": {
          "mae": 1.7837499763366966,
          "rmse": 2.3430080429156255,
          "r2": 0.13885527211677806
        },
        "stop_time_fraction": {
          "mae": 0.06678387715543405,
          "rmse": 0.08315124483552243,
          "r2": 0.29172346265217364
        }
      },
      "P_L2": {
        "trip_type": {
          "macro_f1": 0.5901787953015604,
          "accuracy": 0.67578125,
          "balanced_accuracy": 0.5963541666666667
        },
        "mean_speed_mps": {
          "mae": 1.8189101265298677,
          "rmse": 2.3976052933869116,
          "r2": 0.09825453725168665
        },
        "stop_time_fraction": {
          "mae": 0.0787224314330453,
          "rmse": 0.0981787646457823,
          "r2": 0.012583292935057222
        }
      },
      "P_L3": {
        "trip_type": {
          "macro_f1": 0.49090909090909085,
          "accuracy": 0.5625,
          "balanced_accuracy": 0.5
        },
        "mean_speed_mps": {
          "mae": 1.93203496693523,
          "rmse": 2.5148787599452347,
          "r2": 0.00788345052484063
        },
        "stop_time_fraction": {
          "mae": 0.07955591598589423,
          "rmse": 0.0982191227949536,
          "r2": 0.011771335247553583
        }
      },
      "P_L4": {
        "trip_type": {
          "macro_f1": 0.5181818181818182,
          "accuracy": 0.5859375,
          "balanced_accuracy": 0.53125
        },
        "mean_speed_mps": {
          "mae": 2.006437500961296,
          "rmse": 2.582011938558636,
          "r2": -0.045791434052832036
        },
        "stop_time_fraction": {
          "mae": 0.07901413306134293,
          "rmse": 0.098239067477817,
          "r2": 0.011369948879362934
        }
      },
      "R": {
        "trip_type": {
          "macro_f1": 0.5899435893864475,
          "accuracy": 0.640625,
          "balanced_accuracy": 0.6197916666666667
        },
        "mean_speed_mps": {
          "mae": 1.542621045220637,
          "rmse": 2.022552333394243,
          "r2": 0.35830578539664093
        },
        "stop_time_fraction": {
          "mae": 0.07938593229819327,
          "rmse": 0.10000532448357394,
          "r2": -0.024499124117536075
        }
      },
      "R_T": {
        "trip_type": {
          "macro_f1": 0.628888306698105,
          "accuracy": 0.67578125,
          "balanced_accuracy": 0.6640625
        },
        "mean_speed_mps": {
          "mae": 1.1441136490411907,
          "rmse": 1.5125526012363875,
          "r2": 0.6411197474291103
        },
        "stop_time_fraction": {
          "mae": 0.06783634312288152,
          "rmse": 0.08660614795646615,
          "r2": 0.23164346387780832
        }
      },
      "R_P": {
        "trip_type": {
          "macro_f1": 0.6463263658383421,
          "accuracy": 0.69921875,
          "balanced_accuracy": 0.6744791666666667
        },
        "mean_speed_mps": {
          "mae": 1.32270611364493,
          "rmse": 1.721969813809654,
          "r2": 0.5348643186820699
        },
        "stop_time_fraction": {
          "mae": 0.06578307773913453,
          "rmse": 0.08238521057209419,
          "r2": 0.304713404044745
        }
      },
      "R_T_P": {
        "trip_type": {
          "macro_f1": 0.6429950654366017,
          "accuracy": 0.6953125,
          "balanced_accuracy": 0.671875
        },
        "mean_speed_mps": {
          "mae": 1.0845700225273172,
          "rmse": 1.454350770259222,
          "r2": 0.6682072295534021
        },
        "stop_time_fraction": {
          "mae": 0.06112765190477293,
          "rmse": 0.07678498506258451,
          "r2": 0.3960264038393907
        }
      },
      "R_T_Z": {
        "trip_type": {
          "macro_f1": 0.6099542915185373,
          "accuracy": 0.671875,
          "balanced_accuracy": 0.6302083333333333
        },
        "mean_speed_mps": {
          "mae": 1.019713296883987,
          "rmse": 1.3778425542666553,
          "r2": 0.702197886496021
        },
        "stop_time_fraction": {
          "mae": 0.05457892498095779,
          "rmse": 0.06845108472523492,
          "r2": 0.5200168250542899
        }
      }
    },
    "increment_over_road_time": {
      "mean_speed_mps": 0.05204345439264124,
      "stop_time_fraction": 0.09889523681953483,
      "trip_type_macro_f1": 0.01410675873849665
    },
    "proxy_gate_passed": true,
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
    "elapsed_seconds": 13.56400297395885,
    "peak_gpu_memory_mib": 243.669921875
  }
}
```
