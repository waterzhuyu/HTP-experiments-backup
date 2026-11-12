# probe_chengdu_absolute_prior_seed42

状态：completed。预定义双运动proxy门槛：True。负结果保留；不能把proxy增量等同语义或LLM任务提升。

Git: a790acbafe25a08660218c3a3b96e49f2ee21a6d

```bash
cd /workspace/guozuyu/HTP-hierarchical-tokenizer
CUDA_VISIBLE_DEVICES=6 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.probe --run artifacts/pilot/chengdu_road_absolute_prior_seed42 --output artifacts/probes/probe_chengdu_absolute_prior_seed42 --pooling mean
```

|输入组|类型macro-F1|速度MAE m/s|停车比例MAE|
|---|---:|---:|---:|
|constant|0.4286|1.9567|0.0806|
|P|0.5940|0.6489|0.0470|
|Z|0.6167|0.5697|0.0418|
|P_L1|0.2396|1.8297|0.0800|
|P_L2|0.5816|0.7653|0.0521|
|P_L3|0.5438|0.7892|0.0544|
|P_L4|0.5661|0.8208|0.0571|
|R|0.6045|1.5427|0.0810|
|R_T|0.6207|1.1486|0.0695|
|R_P|0.6265|0.6668|0.0492|
|R_T_P|0.6388|0.6502|0.0468|
|R_T_Z|0.6378|0.5915|0.0422|
|R_TS|0.6069|1.2049|0.0718|
|R_TS_P|0.6312|0.6980|0.0488|
|R_TS_Z|0.6053|0.6566|0.0445|

|输入组|相对速度MAE|低速时间比例MAE|
|---|---:|---:|
|constant|0.205396|0.115975|
|P|0.134618|0.062483|
|Z|0.132451|0.059104|
|P_L1|0.202987|0.114778|
|P_L2|0.137961|0.069248|
|P_L3|0.146188|0.076322|
|P_L4|0.143771|0.073350|
|R|0.193923|0.112366|
|R_T|0.153989|0.092872|
|R_P|0.131019|0.066559|
|R_T_P|0.128509|0.061773|
|R_T_Z|0.128113|0.056869|
|R_TS|0.160869|0.096297|
|R_TS_P|0.102437|0.064330|
|R_TS_Z|0.096023|0.058348|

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
    "experiment_id": "probe_chengdu_absolute_prior_seed42",
    "status": "completed",
    "git_revision": "a790acbafe25a08660218c3a3b96e49f2ee21a6d",
    "training_revision": "a790acbafe25a08660218c3a3b96e49f2ee21a6d",
    "training_config": {
      "experiment_id": "pilot_chengdu_road_absolute_prior_seed42",
      "kind": "pilot_residual_prior",
      "city": "chengdu",
      "mode": "road",
      "quantizer_init": "train_kmeans",
      "block_position": false,
      "seed": 42,
      "cache": "artifacts/data/chengdu/cache.pkl",
      "output": "artifacts/pilot/chengdu_road_absolute_prior_seed42",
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
      "prior_path": "artifacts/priors/chengdu/priors.pkl",
      "git_revision": "a790acbafe25a08660218c3a3b96e49f2ee21a6d",
      "cache_sha256": "a096ee9ddc84842c6ad358ca9195367db92736dca845cde849af6aec88242d0c",
      "prior_sha256": "761f3d25218d54d044283b1908af0d55c81adfacc86fee207a245d0d518dde7e",
      "cuda_visible_devices": "6",
      "torch_version": "2.12.1+cu130",
      "deterministic_algorithms": false,
      "status": "completed",
      "elapsed_seconds": 133.46897788718343
    },
    "checkpoint": "artifacts/pilot/chengdu_road_absolute_prior_seed42/best.pt",
    "checkpoint_sha256": "464243090d4474d7c4c7daf3f01e61bb41969f8f10d3939bfa0511105aa29890",
    "cache_sha256": "a096ee9ddc84842c6ad358ca9195367db92736dca845cde849af6aec88242d0c",
    "seed": 42,
    "cuda_visible_devices": "6",
    "prior_sha256": "761f3d25218d54d044283b1908af0d55c81adfacc86fee207a245d0d518dde7e",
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
    "elapsed_seconds": 15.370487505570054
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
        },
        "relative_mean_speed": {
          "mae": 0.20539618716245583,
          "rmse": 0.26075887975066286,
          "r2": -0.0024887806427753567
        },
        "congestion_fraction": {
          "mae": 0.11597492569886977,
          "rmse": 0.14567790768236216,
          "r2": -0.020370329437085388
        }
      },
      "P": {
        "trip_type": {
          "macro_f1": 0.5940457312394496,
          "accuracy": 0.63671875,
          "balanced_accuracy": 0.6328125
        },
        "mean_speed_mps": {
          "mae": 0.6488811442035055,
          "rmse": 0.8491564602810778,
          "r2": 0.8868892129586342
        },
        "stop_time_fraction": {
          "mae": 0.04701896192920242,
          "rmse": 0.0618268605340695,
          "r2": 0.608420693048773
        },
        "relative_mean_speed": {
          "mae": 0.1346183212870195,
          "rmse": 0.1830157705985814,
          "r2": 0.5061690133512594
        },
        "congestion_fraction": {
          "mae": 0.06248330265106083,
          "rmse": 0.08247259591572982,
          "r2": 0.6729683688532175
        }
      },
      "Z": {
        "trip_type": {
          "macro_f1": 0.6166863987742879,
          "accuracy": 0.6640625,
          "balanced_accuracy": 0.6510416666666667
        },
        "mean_speed_mps": {
          "mae": 0.5696728697814507,
          "rmse": 0.7646255986366542,
          "r2": 0.9082879808007883
        },
        "stop_time_fraction": {
          "mae": 0.041767563864336624,
          "rmse": 0.05581461934600018,
          "r2": 0.6808746682985458
        },
        "relative_mean_speed": {
          "mae": 0.13245061205826214,
          "rmse": 0.18283545908628632,
          "r2": 0.5071416021929821
        },
        "congestion_fraction": {
          "mae": 0.05910436894600877,
          "rmse": 0.07912679531374753,
          "r2": 0.6989645890249971
        }
      },
      "P_L1": {
        "trip_type": {
          "macro_f1": 0.23964872284746414,
          "accuracy": 0.27734375,
          "balanced_accuracy": 0.5182291666666666
        },
        "mean_speed_mps": {
          "mae": 1.8296967641681112,
          "rmse": 2.381180473300059,
          "r2": 0.11056705220275354
        },
        "stop_time_fraction": {
          "mae": 0.07997770784823172,
          "rmse": 0.09832035801978188,
          "r2": 0.009733135230116208
        },
        "relative_mean_speed": {
          "mae": 0.20298670350511452,
          "rmse": 0.25679625461528927,
          "r2": 0.027748373859713182
        },
        "congestion_fraction": {
          "mae": 0.11477795862164805,
          "rmse": 0.14433894217464793,
          "r2": -0.001699524070442493
        }
      },
      "P_L2": {
        "trip_type": {
          "macro_f1": 0.5815626021575678,
          "accuracy": 0.609375,
          "balanced_accuracy": 0.640625
        },
        "mean_speed_mps": {
          "mae": 0.7652910172563031,
          "rmse": 0.9952941339761892,
          "r2": 0.8446069907169355
        },
        "stop_time_fraction": {
          "mae": 0.05208853298081055,
          "rmse": 0.069160904670775,
          "r2": 0.5100106103645897
        },
        "relative_mean_speed": {
          "mae": 0.13796074773261502,
          "rmse": 0.18902420662287772,
          "r2": 0.4732116577341402
        },
        "congestion_fraction": {
          "mae": 0.06924840220670903,
          "rmse": 0.09007139647372632,
          "r2": 0.6099284972690077
        }
      },
      "P_L3": {
        "trip_type": {
          "macro_f1": 0.5437892337084784,
          "accuracy": 0.56640625,
          "balanced_accuracy": 0.6067708333333333
        },
        "mean_speed_mps": {
          "mae": 0.7891636648536777,
          "rmse": 1.0031483986029113,
          "r2": 0.8421447767989355
        },
        "stop_time_fraction": {
          "mae": 0.05439585306079861,
          "rmse": 0.0705982244854096,
          "r2": 0.48943281029372265
        },
        "relative_mean_speed": {
          "mae": 0.14618794574903188,
          "rmse": 0.19433620657508482,
          "r2": 0.44318779024490595
        },
        "congestion_fraction": {
          "mae": 0.0763217175611231,
          "rmse": 0.099612587582967,
          "r2": 0.5229115809511887
        }
      },
      "P_L4": {
        "trip_type": {
          "macro_f1": 0.566137392019745,
          "accuracy": 0.59765625,
          "balanced_accuracy": 0.6171875
        },
        "mean_speed_mps": {
          "mae": 0.8208103602145012,
          "rmse": 1.0396957995919391,
          "r2": 0.8304330662071443
        },
        "stop_time_fraction": {
          "mae": 0.0570831335938721,
          "rmse": 0.07193192666609058,
          "r2": 0.4699598960278709
        },
        "relative_mean_speed": {
          "mae": 0.14377063228939024,
          "rmse": 0.19355117124035465,
          "r2": 0.44767727147507375
        },
        "congestion_fraction": {
          "mae": 0.07335026213764088,
          "rmse": 0.09450336570710073,
          "r2": 0.5705970900087001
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
        },
        "relative_mean_speed": {
          "mae": 0.19392271926631618,
          "rmse": 0.25374830876809173,
          "r2": 0.05069095150910563
        },
        "congestion_fraction": {
          "mae": 0.11236635484429974,
          "rmse": 0.1437885297987882,
          "r2": 0.005925536365582795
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
        },
        "relative_mean_speed": {
          "mae": 0.15398926339933477,
          "rmse": 0.20007405402912812,
          "r2": 0.40982222318224915
        },
        "congestion_fraction": {
          "mae": 0.09287228236147374,
          "rmse": 0.11551125363756794,
          "r2": 0.358466963676048
        }
      },
      "R_P": {
        "trip_type": {
          "macro_f1": 0.6264875982210347,
          "accuracy": 0.67578125,
          "balanced_accuracy": 0.6588541666666667
        },
        "mean_speed_mps": {
          "mae": 0.6667795277270439,
          "rmse": 0.8789383571405717,
          "r2": 0.8788159609139385
        },
        "stop_time_fraction": {
          "mae": 0.049195871170363864,
          "rmse": 0.06329069043698697,
          "r2": 0.5896589063405975
        },
        "relative_mean_speed": {
          "mae": 0.13101945270151272,
          "rmse": 0.1773362926533623,
          "r2": 0.5363432809932016
        },
        "congestion_fraction": {
          "mae": 0.06655927675934234,
          "rmse": 0.08647396130587043,
          "r2": 0.6404650290076286
        }
      },
      "R_T_P": {
        "trip_type": {
          "macro_f1": 0.6388007054673721,
          "accuracy": 0.6875,
          "balanced_accuracy": 0.671875
        },
        "mean_speed_mps": {
          "mae": 0.6502296223793098,
          "rmse": 0.8538692706158155,
          "r2": 0.885630201275855
        },
        "stop_time_fraction": {
          "mae": 0.04679976006662935,
          "rmse": 0.05934144658426054,
          "r2": 0.6392705473035609
        },
        "relative_mean_speed": {
          "mae": 0.12850929505854053,
          "rmse": 0.1713970964564154,
          "r2": 0.5668800096652488
        },
        "congestion_fraction": {
          "mae": 0.06177252844497109,
          "rmse": 0.08207582284300254,
          "r2": 0.6761074774134014
        }
      },
      "R_T_Z": {
        "trip_type": {
          "macro_f1": 0.6378146992672132,
          "accuracy": 0.6953125,
          "balanced_accuracy": 0.6614583333333333
        },
        "mean_speed_mps": {
          "mae": 0.5915215630031616,
          "rmse": 0.8030953208696295,
          "r2": 0.8988274306482059
        },
        "stop_time_fraction": {
          "mae": 0.0421511630052893,
          "rmse": 0.05350807281771988,
          "r2": 0.7067054698293059
        },
        "relative_mean_speed": {
          "mae": 0.12811320944621385,
          "rmse": 0.1710002306233226,
          "r2": 0.5688834452562199
        },
        "congestion_fraction": {
          "mae": 0.056869283554233235,
          "rmse": 0.07747643015524963,
          "r2": 0.7113911564445001
        }
      },
      "R_TS": {
        "trip_type": {
          "macro_f1": 0.6069487812030983,
          "accuracy": 0.65234375,
          "balanced_accuracy": 0.6432291666666667
        },
        "mean_speed_mps": {
          "mae": 1.2048864446583765,
          "rmse": 1.5605709660283356,
          "r2": 0.6179716139480962
        },
        "stop_time_fraction": {
          "mae": 0.07181310844157679,
          "rmse": 0.09350666692239427,
          "r2": 0.10432490556040674
        },
        "relative_mean_speed": {
          "mae": 0.160868807063539,
          "rmse": 0.20943723719501872,
          "r2": 0.35329069731771756
        },
        "congestion_fraction": {
          "mae": 0.0962965320608414,
          "rmse": 0.12609158080298583,
          "r2": 0.2355613970393735
        }
      },
      "R_TS_P": {
        "trip_type": {
          "macro_f1": 0.6312071509155601,
          "accuracy": 0.67578125,
          "balanced_accuracy": 0.6692708333333333
        },
        "mean_speed_mps": {
          "mae": 0.6979923040565268,
          "rmse": 0.9202594617121451,
          "r2": 0.8671537893393162
        },
        "stop_time_fraction": {
          "mae": 0.0488079001381446,
          "rmse": 0.06403377918804755,
          "r2": 0.5799668058686511
        },
        "relative_mean_speed": {
          "mae": 0.10243731272474829,
          "rmse": 0.13556352770653385,
          "r2": 0.7290513252015036
        },
        "congestion_fraction": {
          "mae": 0.06433012007086134,
          "rmse": 0.08765860878300896,
          "r2": 0.6305466756877781
        }
      },
      "R_TS_Z": {
        "trip_type": {
          "macro_f1": 0.6052705354639754,
          "accuracy": 0.65625,
          "balanced_accuracy": 0.6354166666666667
        },
        "mean_speed_mps": {
          "mae": 0.6566191148982155,
          "rmse": 0.8826625404583359,
          "r2": 0.8777868382050754
        },
        "stop_time_fraction": {
          "mae": 0.04446957367267748,
          "rmse": 0.05640179153031419,
          "r2": 0.6741249259877602
        },
        "relative_mean_speed": {
          "mae": 0.09602329905223127,
          "rmse": 0.12956903946278986,
          "r2": 0.7524837103720792
        },
        "congestion_fraction": {
          "mae": 0.05834791928290157,
          "rmse": 0.08016050047352563,
          "r2": 0.6910478148928021
        }
      }
    },
    "increment_over_road_time": {
      "mean_speed_mps": 0.4339045209914898,
      "stop_time_fraction": 0.3264003617068518,
      "trip_type_macro_f1": 0.018059964726631406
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
        "0": 274,
        "1": 750
      },
      "validation": {
        "0": 64,
        "1": 192
      }
    },
    "elapsed_seconds": 15.370487505570054,
    "peak_gpu_memory_mib": 243.75146484375,
    "prior_proxy_increment": {
      "relative_mean_speed": 0.36322451446856185,
      "congestion_fraction": 0.33195808100112345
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
