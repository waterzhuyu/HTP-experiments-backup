# probe_porto_absolute_prior_seed42

状态：completed。预定义双运动proxy门槛：True。负结果保留；不能把proxy增量等同语义或LLM任务提升。

Git: 6185c76abdc8321baf915181d4287c131aec0120

```bash
cd /workspace/guozuyu/HTP-hierarchical-tokenizer
CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.probe --run artifacts/pilot/porto_road_absolute_prior_seed42 --output artifacts/probes/probe_porto_absolute_prior_seed42 --pooling mean
```

|输入组|类型macro-F1|速度MAE m/s|停车比例MAE|
|---|---:|---:|---:|
|constant|0.2279|2.3969|0.0690|
|P|0.3590|0.5708|0.0431|
|Z|0.4271|0.4568|0.0349|
|P_L1|0.2819|1.8246|0.0497|
|P_L2|0.4216|1.0481|0.0591|
|P_L3|0.3606|1.0282|0.0600|
|P_L4|0.2976|1.1259|0.0585|
|R|0.4308|1.4990|0.0673|
|R_T|0.4028|0.8097|0.0537|
|R_P|0.3815|0.5875|0.0447|
|R_T_P|0.3999|0.5302|0.0433|
|R_T_Z|0.4688|0.4365|0.0351|
|R_TS|0.4179|0.8066|0.0564|
|R_TS_P|0.3945|0.5577|0.0448|
|R_TS_Z|0.4801|0.4858|0.0368|

|输入组|相对速度MAE|低速时间比例MAE|
|---|---:|---:|
|constant|0.190590|0.106081|
|P|0.135728|0.061688|
|Z|0.132970|0.054354|
|P_L1|0.150832|0.069864|
|P_L2|0.165566|0.083363|
|P_L3|0.164977|0.088406|
|P_L4|0.167977|0.085892|
|R|0.174174|0.094627|
|R_T|0.129249|0.064095|
|R_P|0.124242|0.059999|
|R_T_P|0.118998|0.055684|
|R_T_Z|0.116711|0.051030|
|R_TS|0.108376|0.063768|
|R_TS_P|0.087925|0.054988|
|R_TS_Z|0.079436|0.048881|

本模型R_TS_P对R_TS的增量子门槛：True；不得代替relative对absolute的配对H3门槛。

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
    "experiment_id": "probe_porto_absolute_prior_seed42",
    "status": "completed",
    "git_revision": "6185c76abdc8321baf915181d4287c131aec0120",
    "training_revision": "a790acbafe25a08660218c3a3b96e49f2ee21a6d",
    "training_config": {
      "experiment_id": "pilot_porto_road_absolute_prior_seed42",
      "kind": "pilot_residual_prior",
      "city": "porto",
      "mode": "road",
      "quantizer_init": "train_kmeans",
      "block_position": false,
      "seed": 42,
      "cache": "artifacts/data/porto/cache.pkl",
      "output": "artifacts/pilot/porto_road_absolute_prior_seed42",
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
      "motion_aux_weight": 1.0,
      "prior_condition": true,
      "prior_path": "artifacts/priors/porto/priors.pkl",
      "git_revision": "a790acbafe25a08660218c3a3b96e49f2ee21a6d",
      "cache_sha256": "76e6905e4289604a9cae1e6ea9391f146328374780ea61c678a806b9f9430bda",
      "prior_sha256": "1a07590b0acdc4162b5966832fdbc1107fe101ea92e6d42a994d6ae485e849f6",
      "cuda_visible_devices": "5",
      "torch_version": "2.12.1+cu130",
      "deterministic_algorithms": false,
      "status": "completed",
      "elapsed_seconds": 128.189280891791
    },
    "checkpoint": "artifacts/pilot/porto_road_absolute_prior_seed42/best.pt",
    "checkpoint_sha256": "59d39a04facd4503c4b0d6587dd2b1d1a3fc6d27ab74d881b5fb3925a455e9c4",
    "cache_sha256": "76e6905e4289604a9cae1e6ea9391f146328374780ea61c678a806b9f9430bda",
    "seed": 42,
    "cuda_visible_devices": "5",
    "prior_sha256": "1a07590b0acdc4162b5966832fdbc1107fe101ea92e6d42a994d6ae485e849f6",
    "sample_unit": "whole native trip; pooled nonempty road-block latents",
    "pooling": "mean",
    "road_pooling": "mean cpath including empty",
    "split": "same 1024 train / 256 validation; exploratory, not independent confirmation",
    "tokenizer_frozen": true,
    "tokenizer_training_added": 0,
    "official_test_records_used": false,
    "classifiers": "StandardScaler(train only)+LogisticRegression(C=1,class_weight=balanced,lbfgs,max_iter=2000,tol=1e-4,seed=42)",
    "regressors": "StandardScaler(train only)+Ridge(alpha=10,solver=svd); no clipping of predictions",
    "targets": "trip label; duration-weighted observed speed m/s; stop fraction v<=0.5m/s; with prior additionally relative mean speed and congestion fraction v<0.5*typical",
    "prior_controls": "R_TS adds backward-time-weighted mean/std typical speed /15 and mean log1p(typical)/log31",
    "elapsed_seconds": 15.397968595847487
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
        },
        "relative_mean_speed": {
          "mae": 0.19058964175259543,
          "rmse": 0.24644475825674364,
          "r2": -0.001431467276315379
        },
        "congestion_fraction": {
          "mae": 0.10608053101384116,
          "rmse": 0.13292131691684297,
          "r2": -0.02908629755779324
        }
      },
      "P": {
        "trip_type": {
          "macro_f1": 0.3589811984708719,
          "accuracy": 0.390625,
          "balanced_accuracy": 0.3612500530988488
        },
        "mean_speed_mps": {
          "mae": 0.5707505917941088,
          "rmse": 0.7832062608862829,
          "r2": 0.9257424774997043
        },
        "stop_time_fraction": {
          "mae": 0.04307829784946908,
          "rmse": 0.059338844168144264,
          "r2": 0.5470068794516506
        },
        "relative_mean_speed": {
          "mae": 0.13572786804207942,
          "rmse": 0.17681911435911307,
          "r2": 0.48448597518568726
        },
        "congestion_fraction": {
          "mae": 0.06168781925553873,
          "rmse": 0.07831113539349065,
          "r2": 0.6428015497290858
        }
      },
      "Z": {
        "trip_type": {
          "macro_f1": 0.4270802027609144,
          "accuracy": 0.46875,
          "balanced_accuracy": 0.42979469330104925
        },
        "mean_speed_mps": {
          "mae": 0.4567698213781264,
          "rmse": 0.6229977581746909,
          "r2": 0.9530147954169694
        },
        "stop_time_fraction": {
          "mae": 0.03494551066231864,
          "rmse": 0.046796173922098824,
          "r2": 0.7182693261242946
        },
        "relative_mean_speed": {
          "mae": 0.1329704852832187,
          "rmse": 0.17510138452173135,
          "r2": 0.4944533660046553
        },
        "congestion_fraction": {
          "mae": 0.05435363527040628,
          "rmse": 0.06946099864433997,
          "r2": 0.7189752497423243
        }
      },
      "P_L1": {
        "trip_type": {
          "macro_f1": 0.2818803418803419,
          "accuracy": 0.28515625,
          "balanced_accuracy": 0.3038940040779916
        },
        "mean_speed_mps": {
          "mae": 1.8246377575649264,
          "rmse": 2.3030547883185393,
          "r2": 0.3579088355014416
        },
        "stop_time_fraction": {
          "mae": 0.049685038007519416,
          "rmse": 0.06573507245820608,
          "r2": 0.44408584397476325
        },
        "relative_mean_speed": {
          "mae": 0.1508316868090277,
          "rmse": 0.19663671678654385,
          "r2": 0.3624543431615077
        },
        "congestion_fraction": {
          "mae": 0.06986376999858818,
          "rmse": 0.08705417274860898,
          "r2": 0.558590464691081
        }
      },
      "P_L2": {
        "trip_type": {
          "macro_f1": 0.42159758050169005,
          "accuracy": 0.4296875,
          "balanced_accuracy": 0.43892238541268425
        },
        "mean_speed_mps": {
          "mae": 1.0480882213269478,
          "rmse": 1.4055458890328933,
          "r2": 0.7608456895014328
        },
        "stop_time_fraction": {
          "mae": 0.059060744513260294,
          "rmse": 0.07749643458732373,
          "r2": 0.2273605380132785
        },
        "relative_mean_speed": {
          "mae": 0.1655661356511417,
          "rmse": 0.21730846869594575,
          "r2": 0.22136241031678228
        },
        "congestion_fraction": {
          "mae": 0.08336288055079312,
          "rmse": 0.10777556417674014,
          "r2": 0.3234449584788158
        }
      },
      "P_L3": {
        "trip_type": {
          "macro_f1": 0.36059527339750624,
          "accuracy": 0.3828125,
          "balanced_accuracy": 0.3693064759356017
        },
        "mean_speed_mps": {
          "mae": 1.0282291269694395,
          "rmse": 1.286693906062091,
          "r2": 0.7995811145551737
        },
        "stop_time_fraction": {
          "mae": 0.059976804682573576,
          "rmse": 0.07725830976909537,
          "r2": 0.23210145198751975
        },
        "relative_mean_speed": {
          "mae": 0.16497732030726503,
          "rmse": 0.21169904508348641,
          "r2": 0.2610418197714869
        },
        "congestion_fraction": {
          "mae": 0.08840569160637918,
          "rmse": 0.10675734370610444,
          "r2": 0.3361682145556858
        }
      },
      "P_L4": {
        "trip_type": {
          "macro_f1": 0.29758148003641566,
          "accuracy": 0.3203125,
          "balanced_accuracy": 0.30312207956331505
        },
        "mean_speed_mps": {
          "mae": 1.1258864358668057,
          "rmse": 1.4649115367427377,
          "r2": 0.7402168652990813
        },
        "stop_time_fraction": {
          "mae": 0.058450164418619055,
          "rmse": 0.07543127664661912,
          "r2": 0.26799110675918203
        },
        "relative_mean_speed": {
          "mae": 0.16797727034181323,
          "rmse": 0.21862148738578935,
          "r2": 0.21192463389611804
        },
        "congestion_fraction": {
          "mae": 0.0858915441416656,
          "rmse": 0.10894145998594428,
          "r2": 0.3087280938680096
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
        },
        "relative_mean_speed": {
          "mae": 0.1741739498897256,
          "rmse": 0.22679279400547445,
          "r2": 0.15191268813779846
        },
        "congestion_fraction": {
          "mae": 0.09462740559012606,
          "rmse": 0.12119608803947447,
          "r2": 0.1444611638543064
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
        },
        "relative_mean_speed": {
          "mae": 0.12924917636582098,
          "rmse": 0.16653740189733549,
          "r2": 0.5426953334198459
        },
        "congestion_fraction": {
          "mae": 0.06409498293600788,
          "rmse": 0.07868245492313301,
          "r2": 0.6394061396153099
        }
      },
      "R_P": {
        "trip_type": {
          "macro_f1": 0.3815101624693608,
          "accuracy": 0.4140625,
          "balanced_accuracy": 0.386213149398921
        },
        "mean_speed_mps": {
          "mae": 0.5874619296417911,
          "rmse": 0.7761428638016072,
          "r2": 0.9270758304832672
        },
        "stop_time_fraction": {
          "mae": 0.044705384383344426,
          "rmse": 0.06261424373805695,
          "r2": 0.495617836427932
        },
        "relative_mean_speed": {
          "mae": 0.1242415553805219,
          "rmse": 0.16343398767371362,
          "r2": 0.5595802179489758
        },
        "congestion_fraction": {
          "mae": 0.05999900054061135,
          "rmse": 0.07735628829018791,
          "r2": 0.6514590815706403
        }
      },
      "R_T_P": {
        "trip_type": {
          "macro_f1": 0.3999158976581944,
          "accuracy": 0.4375,
          "balanced_accuracy": 0.40395281105305636
        },
        "mean_speed_mps": {
          "mae": 0.5301613665076811,
          "rmse": 0.6827222095810226,
          "r2": 0.9435743960012137
        },
        "stop_time_fraction": {
          "mae": 0.04334650605590969,
          "rmse": 0.05754934603556617,
          "r2": 0.5739169802938635
        },
        "relative_mean_speed": {
          "mae": 0.11899804073938777,
          "rmse": 0.15543625871969136,
          "r2": 0.6016299024891298
        },
        "congestion_fraction": {
          "mae": 0.05568384271639153,
          "rmse": 0.06856828272626787,
          "r2": 0.7261523172365305
        }
      },
      "R_T_Z": {
        "trip_type": {
          "macro_f1": 0.4687758864229452,
          "accuracy": 0.5078125,
          "balanced_accuracy": 0.47106975595769085
        },
        "mean_speed_mps": {
          "mae": 0.4364788335134181,
          "rmse": 0.5636275089814325,
          "r2": 0.9615432554368503
        },
        "stop_time_fraction": {
          "mae": 0.035118396613051425,
          "rmse": 0.04679710779680267,
          "r2": 0.7182580814539368
        },
        "relative_mean_speed": {
          "mae": 0.1167113471919135,
          "rmse": 0.15246203568814157,
          "r2": 0.6167294133401322
        },
        "congestion_fraction": {
          "mae": 0.051030475888618934,
          "rmse": 0.06358471306138601,
          "r2": 0.7645124472977115
        }
      },
      "R_TS": {
        "trip_type": {
          "macro_f1": 0.4178632844527968,
          "accuracy": 0.453125,
          "balanced_accuracy": 0.42203031413278963
        },
        "mean_speed_mps": {
          "mae": 0.8065807112794506,
          "rmse": 1.1049735380423755,
          "r2": 0.8521940525229089
        },
        "stop_time_fraction": {
          "mae": 0.05642224843591011,
          "rmse": 0.07409069862140139,
          "r2": 0.2937786852638712
        },
        "relative_mean_speed": {
          "mae": 0.10837638363548188,
          "rmse": 0.1430852357230809,
          "r2": 0.6624238858759379
        },
        "congestion_fraction": {
          "mae": 0.06376831722175072,
          "rmse": 0.0788293294965467,
          "r2": 0.6380586600289784
        }
      },
      "R_TS_P": {
        "trip_type": {
          "macro_f1": 0.39452771575752266,
          "accuracy": 0.42578125,
          "balanced_accuracy": 0.39957746591053905
        },
        "mean_speed_mps": {
          "mae": 0.5576935869696142,
          "rmse": 0.7375829558387543,
          "r2": 0.9341417935297971
        },
        "stop_time_fraction": {
          "mae": 0.04479768575162498,
          "rmse": 0.060003162781195656,
          "r2": 0.5368072780709101
        },
        "relative_mean_speed": {
          "mae": 0.0879252260063265,
          "rmse": 0.11608754310408598,
          "r2": 0.7777952683265574
        },
        "congestion_fraction": {
          "mae": 0.05498752129721306,
          "rmse": 0.06789525281789019,
          "r2": 0.731501821126959
        }
      },
      "R_TS_Z": {
        "trip_type": {
          "macro_f1": 0.4801075268817205,
          "accuracy": 0.515625,
          "balanced_accuracy": 0.4850712586551124
        },
        "mean_speed_mps": {
          "mae": 0.4858156747626774,
          "rmse": 0.6256983446403344,
          "r2": 0.9526065672212115
        },
        "stop_time_fraction": {
          "mae": 0.036807054303697524,
          "rmse": 0.04963117642911645,
          "r2": 0.6830997509909038
        },
        "relative_mean_speed": {
          "mae": 0.07943589964753145,
          "rmse": 0.10624593995036723,
          "r2": 0.8138741264199087
        },
        "congestion_fraction": {
          "mae": 0.04888093728080513,
          "rmse": 0.06085965383212609,
          "r2": 0.7842645672093588
        }
      }
    },
    "increment_over_road_time": {
      "mean_speed_mps": 0.34525938967605674,
      "stop_time_fraction": 0.1921410414096415,
      "trip_type_macro_f1": -0.0028620496757125746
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
      "R_T_Z": 197,
      "R_TS": 136,
      "R_TS_P": 200,
      "R_TS_Z": 200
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
    "elapsed_seconds": 15.397968595847487,
    "peak_gpu_memory_mib": 184.576171875,
    "prior_proxy_increment": {
      "relative_mean_speed": 0.18870492761542723,
      "congestion_fraction": 0.13769841054458032
    },
    "prior_proxy_gate_passed": true
  }
}
```


# 显式运动辅助目标：预注册与实现

动机：局部6维输入已使GPS重构依赖tuple内容，但在R+时间/长度控制后的均值线性probe中，两城速度和停车双proxy均未达到5%增量。当前重构目标可能更偏向路段位置/偏移，而不是运动。Baseline为同城road_local_motion；实验唯一新增一组物理辅助预测头和相应目标，不更改输入、切分、码本、GPS decoder或预算。

## 样本、输入和目标时间支持

整trip、native GPS、1024 train/256 validation、车辆隔离；同一已探索validation，不是独立确认。所有输入仍为fraction、dx/30、dy/30、log1p(v)/log31、log1p(Δt)/log31、valid六维。速度来自相邻GPS的米制欧氏距离/真实秒数。无多视图、重采样、weak-label监督、教师、SFT或test记录使用。

对块B的原始点索引I_B，取I_B^+={i∈I_B:i>0}。每个后向区间(t_(i−1),t_i]归于终点i所在的块。W_B=Σ_i Δt_i，vbar_B=Σ_i v_i Δt_i/W_B，stop_B=Σ_i Δt_i·1[v_i<=0.5m/s]/W_B。目标y_B=[vbar_B/15,stop_B]。首点无过去区间，权重0；仅含首点的块不参与辅助loss。每条trip所有块的W_B恰好等于原始总秒数，目标按W_B聚合可恢复trip速度/停车proxy。跨road和跨无GPS道路的观测区间整体归终点块，不是真实道路通行时间或路段拥堵标签。

辅助目标的后向区间权重W_B与原有duration token的前向半开观测支持不同。W_B和y_B不作为encoder或GPS decoder输入；只用于训练目标、辅助评估及明确标注的时间加权probe。不改变duration token、不增加token数、不把W_B隐式提供给LLM生成。

## 网络、初始化和loss

原三次stride2 CNN、mask池化、64维两层块间因果context、无绝对块位置、四层RQ（32/64/128/256，dim64）不变。新增motion_head=Linear(64,64)→SiLU→Linear(64,2)，输入完整tuple查表求和的量化向量（训练使用原straight-through路径），没有road/duration条件或连续z旁路。GPS decoder仍是post+duration→原解码器、road ID/geometry条件、首fraction与后续差分和dxdy/30回归。辅助head不参与GPS重构。

全部从头训练，无冻结模块；Node2Vec初始化和TRAIN-only前4096块残差kmeans过程相同。共同模块初始化、后续shuffle RNG保持与baseline一致。新增head在CPU fork_rng内使用seed+10000（本次10042），不扰动共同CPU/CUDA RNG。保存的checkpoint包含辅助头，旧checkpoint按默认weight0继续加载。

L_total=L_fraction_MSE+L_dxy_MSE+L_RQ+1.0·L_motion。

L_motion=mean_{B:W_B>0, j∈{speed,stop}} (head(q_B)_j−y_Bj)^2。每个有效块等权、两个目标等权；不是按W_B加权loss。速度除15m/s、停车比例无需缩放；不裁剪预测或速度。L_RQ保持原累计残差MSE及commitment0.25，原重构权重均1。无对比/一致性loss或正负样本。辅助loss的梯度经ST影响encoder，码本沿原RQ目标更新。

固定seed42、5epochs、batch8整trip、AdamW1e-4/weight_decay0.01、clip1、cosine到1e-5、float32、CPU4、deterministic_algorithms=False。仍按validation GPS RMSE选择best epoch，不能因probe好而事后换checkpoint。每城只跑weight1一次，不搜索权重或多seed。

## 预定义门槛及评估

主要门槛同时要求：(1)四层PPL>=2、max_share<0.95；(2)oracle GPS RMSE不比同城road_local_motion恶化>5%；(3)保持之前的整trip均值probe，R+T+P相对R+T的速度MAE和停车比例MAE都至少改善5%。分类macro-F1为次要指标，保留正负结果。辅助head直接预测同一物理proxy是训练目标的可读性检查，不能冒充独立语义泛化或H3证据。

同时单独报告辅助head块级MAE以及按W_B加权的trip MAE，速度乘15回m/s。冻结内容干预、完整tuple/逐层agreement、shuffle和duration-only重构按原标准执行；不能因辅助loss通过而删除这些控制。旧的目标包含原GPS派生值，内容干预只替换encoder输入，目标不变。

## 次要时间加权probe

除原均值probe外，对baseline与辅助模型都运行--pooling backward_seconds。P/Z/各层向量由mean改成Σ_B W_B q_B/Σ_B W_B。为了控制同样的时间加权路线信息，R也改成Σ_{i>0} Δt_i Node2Vec(opath_i)/ΣΔt_i，不包含权重为零的EMPTY道路；T的5个长度/时间特征不变。两种pooling的baseline R定义不同，不能把跨pooling差值完全归因为P；只能在同一pooling、同一R+T控制内比较辅助前后。

probe同样训练1024、验证256；TRAIN-only StandardScaler+Ridge(alpha10,SVD)或balanced LogisticRegression(C1,lbfgs,max_iter2000,seed42)。不改阈值、不搜索超参、不读test、不重新训练tokenizer。加权probe作为预定义次要诊断，不能事后替代均值probe的主要门槛。时间权重是真实观测时刻额外信息，不是仅凭离散token的读出。

## 12项方法差异表

|组成|Baseline road_local_motion|本实验|是否变化|
|---|---|---|---|
|样本物理单元|整trip/road occurrence|相同|否|
|视图与覆盖|native完整观测|相同，无重采样|否|
|输入特征/单位|局部6维|相同，辅助目标不输入网络|否|
|encoder/downsampling|三次stride2、因果context|相同|否|
|token支持|每非空road一个完整RQ tuple+duration|相同；另定义后向辅助目标支持|token不变，目标支持新增|
|quantizer/codebook|RQ4，32/64/128/256|相同|否|
|decoder/时间锚点|真实road/duration/点数parity|相同GPS decoder；新增tuple→2维物理head|增加辅助head|
|初始化/冻结|从头全部可训练；TRAIN-kmeans|共同初始化相同，新增head CPUseed10042|仅新头|
|reconstruction/VQ loss|原fraction/dxy/RQ|相同公式与权重|否|
|新增loss与权重|无|物理目标MSE，lambda=1.0|是|
|训练数据/超参|1024/256、seed42、5ep等|相同|否|
|评估对齐/指标|原点oracle重构、均值probe|相同主指标；加辅助MAE及配对时间加权probe|增加次要诊断|

原有CRS未外查、完整map matching未按前缀重做、同城道路共享和duration非道路真实时间等边界继续适用。每次run先提交代码，再记录完整Git、命令、实际配置、cache/源checkpoint哈希、seed、输出路径与结果。失败和未过gate均入Notion。


# E3'：TRAIN典型速度与绝对/残差输入配对（预注册）

当前选择基线为同城road_motion_aux，绝对局部运动输入、lambda_aux=1。原H3主张相对典型值的韵律更均匀且更有用。本轮先做小样本单seed配对，不宣称完成正式H3确认或生成比较。

## 典型速度拟合：只用1024 TRAIN

沿用冻结cache，TRAIN/validation车辆隔离。road metadata静态道路等级Chengdu取road_type、Porto取highway_type，按原CSV行号对齐cache road_wkt，逐项验证几何列表一致。原timestamp为epoch秒；分别用IANA Asia/Shanghai、Europe/Lisbon转本地时钟，自动处理DST。bin=48·1[星期六/日]+2·hour+floor(minute/30)，展平2×48。观测区间以终点时刻和终点opath路段归组；首点排除。

拟合只接收TRAIN records，不接收validation。验证集只在fit完成后查询coverage/标签，不更新统计。统计拟合排除非有限、Δt<=0、非法road、v<0或v>60m/s；不改tokenizer输入或监督目标中的速度，不剪真实轨迹。记录总样本、排除数和训练row/traj IDs。每组原始均速μ=ΣvΔt/ΣΔt，样本量n为有效观测区间数，不是秒数；shrink(x,n,parent)=n/(n+20)·x+20/(n+20)·parent。

依次拟合全局μ0；每道路等级全时段μc向μ0收缩；每等级×daytype×半小时μcb向μc收缩；每road×daytype×半小时μrb向μcb收缩。最终typical=clip(μrb,1,60)m/s；零样本自动退到parent。道路全未见也按其静态等级回退，未知road ID回退clip后的全局均速。保存road/bin与class/bin计数、road总计数及验证unseen/bin<20比例和平均road分量权重，不能把强回退表解释为精确road交通模式。

另存free-flow proxy：moving v>0.5且<=60的原始观测85%分位数，等级向全局P85、road向等级P85按相同n/(n+20)收缩，clip[1,60]。它不是经外部标定的真实自由流。保存typical/free-flow的96维相对速度曲线和road通行量mid-rank分位数(左rank+右rank+1)/(2·road总数)。这些附加统计本轮不输入tokenizer；不能把未使用的free-flow称为本次归一化。

缓存artifact保存cache SHA256和fit revision；训练/诊断/probe加载时校验当前cache hash，记录prior文件SHA。两个城市各形成一个独立数据审计记录。当前Chengdu子集只约两天、Porto约一年，不能声称学到同质量的长期规律。

## 绝对/残差两组的精确区别

两组都使用同一prior表、相同条件网络、seed42和完整TRAIN-kmeans初始化流程，唯一实验输入变量为第4列速度特征：absolute=log1p(v/(1m/s))/log31；relative=log1p(v/typical(road_i,local_time_i))/log31。其它fraction、dx/30、dy/30、log1p(Δt)/log31、valid列逐点相同；首点v=0依旧输入0。没有重采样、多视图、teacher或weak-label头。

每个road occurrence仍产生一个完整4层RQ tuple（32/64/128/256,dim64）和16桶duration；EMPTY保持。原三次stride2 CNN、池化、两层64维因果context、无绝对块位置不变。速度归一化改变量化前latent，因此TRAIN-kmeans的数值中心会相应改变；同初始化过程不等于相同中心值。

两组decoder均新增已知典型速度条件：按块后向Δt权重平均point typical，除15m/s得c_B；首点singleton无过去权重时用其自身typical/15。GPS latent入口z=post(q)+duration_emb+Linear(1,256)(c_B)。辅助head改为Linear(65,64)→SiLU→Linear(64,2)，输入concat(q,c_B)，仍预测绝对[vbar_B/15,stop_B]，不把辅助目标改成relative。典型值条件不作为单独encoder输入，只有relative组速度分母使用它。源模型新增条件相对旧road_motion_aux是架构变化；必须用本轮absolute-prior为relative-prior对照，不能直接把relative与旧无prior模型的差异归为速度归一化。

所有模块从头训练，无冻结。共享模块初始化保持；两组相同参数shape及相同随机初始化。新增/变长辅助头CPUseed10042，prior_emb CPUseed20042，均在fork_rng中创建，不扰动共享参数或后续shuffle RNG。prior_emb用默认Linear初始化，没有预训练或冻结。数据、road Node2Vec初始化、TRAIN-only前4096块残差kmeans、全部训练超参都与旧aux相同。

## 目标、预算与GPS重构

L=有效点fraction差分MSE+有效点dxdy/30 MSE+原累计RQ loss+1.0·有效块两个物理目标MSE；RQ commitment=0.25，所有原权重不变，block motion目标按真实后向区间时间加权，loss对块等权。不新增一致性、对比、语义损失或正负样本。

每城absolute-prior和relative-prior各一次seed42，1024train/256val、5epochs、batch8、AdamW lr1e-4 wd0.01、clip1、cosine至1e-5、float32、CPU4，deterministic_algorithms=False。依旧按validation GPS RMSE选择best epoch，不能为H3 probe事后换epoch；正式test不用于拟合/选择/指标。

GPS重构仍是给定真实road/duration/原点数parity的oracle重构：首fraction+差分累计，fraction只在地图插值时clip[0,1]，再加米制dxdy偏移并反投影到lon/lat。prior条件额外使用真实观测时刻/Δt聚合，不能称token-only生成；两组完全相同条件，因此只支持配对的输入归一化比较。原duration为前向观测支持，aux/prior为后向区间支持，二者不同；跨无GPS路段区间按观测终点归组，不是真实road旅行时间。

## Probe、主指标和预定义H3 pilot门槛

延续原均值线性probe及R/P/R+P/R+T等全部旧指标，不删除绝对速度、停车与出行类型的退化。增加S为每trip按后向Δt加权的典型速度均值/15、标准差/15、mean(log1p typical)/log31（3维）。R_TS=128维原始Node2Vec cpath均值+T五维+S三维=136维；R_TS_P=200维；R_TS_Z为连续表示对照。S不含真实v、停车或拥堵标签。两组使用同一S和同一R_TS控制，量化P仍对非空road块等权均值。

H3两项主要任务为relative_mean_speed=Σ(v_i/typical_i)Δt_i/ΣΔt_i，以及congestion_fraction=ΣΔt_i·1[v_i<0.5·typical_i]/ΣΔt_i，i>0，均为无单位连续回归。后者是相对TRAIN统计的观测低速比例，不是真实交通拥堵标注；不额外调验证阈值或二值分类阈值。两者没有直接用作辅助head训练目标，辅助head仍为绝对速度/停车。其它weak标签不监督tokenizer。

probe只在1024train拟合StandardScaler+Ridge(alpha10,SVD)或balanced LogisticRegression(C1,lbfgs,max_iter2000,tol1e-4,seed42)，256val评估；无超参搜索、无tokenizer再训练、无GPS decode。报告MAE/RMSE/R²与分类F1。单个probe也报告R_TS_P相对R_TS的增量（>=5%二任务为probe诊断门槛），但这不是最终配对H3门槛。

**最终配对H3 pilot门槛（每城relative对absolute-prior）：**所有层PPL>=2且max_share<0.95；GPS RMSE不恶化>5%；四层PPL几何均值至少提高5%，四层最大码占比的均值不增加；R_TS_P的relative_mean_speed与congestion_fraction MAE都至少降低5%。码使用率/tuple数及绝对运动/分类变化同时报告。任一项不满足即未通过本次pilot；不从单seed短训推翻整个H3，不改门槛追求通过。

## 强制12项差异表（absolute-prior→relative-prior）

|组成|absolute-prior|relative-prior|变化|
|---|---|---|---|
|样本物理单元|整trip/road occurrence|相同|否|
|视图覆盖|native，不重采样|相同|否|
|输入特征单位|速度以1m/s为分母的log1p|速度除TRAIN typical后的log1p|仅速度列归一化|
|encoder/downsampling|6维首投影，三次stride2，因果context|相同|否|
|token支持|每road四层tuple+duration|相同|否|
|quantizer/codebook|RQ4及TRAIN residual-kmeans|同过程但输入latent变，中心随之变|初始化数值连带变化|
|decoder/输出时间|相同典型值条件，真实点数parity|完全相同|否|
|初始化/冻结|全部从头，参数形状/RNG一致|相同|否|
|重构/VQ loss|原fraction/dxy/RQ|相同|否|
|辅助loss权重|绝对速度/停车，lambda1，head带prior|相同，不改监督定义|否|
|训练数据/超参|1024/256、seed42、5ep等|相同|否|
|评估对齐/指标|原GPS点一一对齐，R_TS控制probe|相同prior/标签/样本/线性probe|否|

原CRS、完整map matching前缀依赖、共享道路、同validation多轮探索等限制继续保留。每个数据拟合、训练、冻结诊断和probe都独立记Git/命令/config/seed/hash/路径/结果并进入Notion；checkpoint和GPS留在4090s。


## 本次冻结 probe 的12项差异表
源checkpoint的absolute/relative及prior范围差异见源训练表；以下单独比较当前checkpoint内R_TS与R_TS_P以免混淆。
|组成|R_TS控制|R_TS_P probe|变化|
|---|---|---|---|
|样本物理单元|固定1024/256整trip|完全相同|否|
|视图构造覆盖|native整trip|相同，无重采样|否|
|输入特征单位|原Node2Vec cpath均值128+T5+S3|再拼非空road块q均值64|维数136→200|
|encoder/downsampling|不使用tokenizer特征|源CNN3次stride2+因果context eval冻结|新增冻结特征，网络未更新|
|token支持|不适用|每road完整RQ tuple求和再均值|保持源token支持|
|quantizer/codebook|不适用|冻结RQ4 32/64/128/256 dim64|无码本拟合|
|decoder/时间锚点|未执行GPS解码|未执行GPS解码|不适用|
|初始化/冻结|线性probe从头拟合|相同；源tokenizer全冻结|无tokenizer更新|
|重构/VQ loss|无|无|不适用|
|新增loss权重|Ridge Σ残差²+10||w||²；分类balanced Logistic C1|相同|否|
|训练数据超参|TRAIN-only scaler；SVD Ridge10；分类lbfgs/maxiter2000/tol1e-4/seed42|相同|否|
|评估对齐指标|同256整trip的5任务MAE/RMSE/R²/F1|相同|增加量化特征增量|
模型训练与probe使用同一验证集，属于探索，不是独立确认。完整prior标签为后向时间加权mean(v/typical)与mean(1[v<.5typical])，阈值固定。旧mean speed/stop/type全部保留，回归预测不裁剪；无学习的分类阈值。
