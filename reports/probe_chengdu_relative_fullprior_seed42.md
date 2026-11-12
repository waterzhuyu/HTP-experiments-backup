# probe_chengdu_relative_fullprior_seed42

状态：completed。预定义双运动proxy门槛：False。负结果保留；不能把proxy增量等同语义或LLM任务提升。

Git: 0ce2399519cce9ce2cbdd5bf148e923a4b61eb50

```bash
cd /workspace/guozuyu/HTP-hierarchical-tokenizer
CUDA_VISIBLE_DEVICES=7 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.probe --run artifacts/pilot/chengdu_road_relative_fullprior_seed42 --output artifacts/probes/probe_chengdu_relative_fullprior_seed42 --pooling mean
```

|输入组|类型macro-F1|速度MAE m/s|停车比例MAE|
|---|---:|---:|---:|
|constant|0.4286|1.9567|0.0806|
|P|0.6389|1.3791|0.0494|
|Z|0.6356|1.3728|0.0441|
|P_L1|0.5942|1.8679|0.0760|
|P_L2|0.5671|1.4566|0.0557|
|P_L3|0.6235|1.5383|0.0575|
|P_L4|0.5304|1.4200|0.0575|
|R|0.6045|1.5427|0.0810|
|R_T|0.6207|1.1486|0.0695|
|R_P|0.6647|1.1710|0.0536|
|R_T_P|0.6613|1.1015|0.0508|
|R_T_Z|0.6428|1.0715|0.0433|
|R_TS|0.6096|0.7589|0.0664|
|R_TS_P|0.6762|0.6531|0.0499|
|R_TS_Z|0.6917|0.5771|0.0422|

|输入组|相对速度MAE|低速时间比例MAE|
|---|---:|---:|
|constant|0.134251|0.104085|
|P|0.083647|0.058540|
|Z|0.075793|0.052181|
|P_L1|0.126627|0.098219|
|P_L2|0.092741|0.063994|
|P_L3|0.089937|0.066595|
|P_L4|0.087976|0.067080|
|R|0.141499|0.105241|
|R_T|0.109668|0.085732|
|R_P|0.088279|0.061565|
|R_T_P|0.084538|0.055333|
|R_T_Z|0.072356|0.049766|
|R_TS|0.109160|0.081156|
|R_TS_P|0.082465|0.054339|
|R_TS_Z|0.071064|0.049088|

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
    "experiment_id": "probe_chengdu_relative_fullprior_seed42",
    "status": "completed",
    "git_revision": "0ce2399519cce9ce2cbdd5bf148e923a4b61eb50",
    "training_revision": "b0b89dd4572e7590ecb0a94731cf62ef1b8633d3",
    "training_config": {
      "experiment_id": "pilot_chengdu_road_relative_fullprior_seed42",
      "kind": "pilot_full_train_residual_prior",
      "city": "chengdu",
      "mode": "road",
      "quantizer_init": "train_kmeans",
      "block_position": false,
      "seed": 42,
      "cache": "artifacts/data/chengdu/cache.pkl",
      "output": "artifacts/pilot/chengdu_road_relative_fullprior_seed42",
      "train_size": 1024,
      "val_size": 256,
      "epochs": 5,
      "batch_size": 8,
      "learning_rate": 0.0001,
      "weight_decay": 0.01,
      "gradient_clip": 1,
      "cpu_threads": 4,
      "device": "cuda",
      "feature_mode": "local_motion_relative",
      "motion_aux_weight": 1.0,
      "prior_condition": true,
      "prior_path": "artifacts/priors_full/chengdu/priors.pkl",
      "git_revision": "b0b89dd4572e7590ecb0a94731cf62ef1b8633d3",
      "cache_sha256": "a096ee9ddc84842c6ad358ca9195367db92736dca845cde849af6aec88242d0c",
      "prior_sha256": "750205501a9ada7b70543dc05c10f73b6a24db3c4f0d77d12e2a770be15707aa",
      "cuda_visible_devices": "6",
      "torch_version": "2.12.1+cu130",
      "deterministic_algorithms": false,
      "status": "completed",
      "elapsed_seconds": 126.33820642344654
    },
    "checkpoint": "artifacts/pilot/chengdu_road_relative_fullprior_seed42/best.pt",
    "checkpoint_sha256": "db2a45c0d32bd3f7b841f063b6e4d17171e1ba830e018a42b38f402c16e78d71",
    "cache_sha256": "a096ee9ddc84842c6ad358ca9195367db92736dca845cde849af6aec88242d0c",
    "seed": 42,
    "cuda_visible_devices": "7",
    "prior_sha256": "750205501a9ada7b70543dc05c10f73b6a24db3c4f0d77d12e2a770be15707aa",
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
    "elapsed_seconds": 15.16996326111257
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
          "mae": 0.13425054397256975,
          "rmse": 0.17346557032736318,
          "r2": -0.0008820974386787306
        },
        "congestion_fraction": {
          "mae": 0.10408495479220728,
          "rmse": 0.1286261407084647,
          "r2": -0.005059624840572097
        }
      },
      "P": {
        "trip_type": {
          "macro_f1": 0.6389404884760922,
          "accuracy": 0.6796875,
          "balanced_accuracy": 0.6822916666666667
        },
        "mean_speed_mps": {
          "mae": 1.379097451900607,
          "rmse": 1.8324995358496636,
          "r2": 0.4732356991471829
        },
        "stop_time_fraction": {
          "mae": 0.049409414365536475,
          "rmse": 0.06655608883208816,
          "r2": 0.5462246188525008
        },
        "relative_mean_speed": {
          "mae": 0.08364679420938617,
          "rmse": 0.11036242947146856,
          "r2": 0.5948658534241167
        },
        "congestion_fraction": {
          "mae": 0.058539829675224156,
          "rmse": 0.07711483626286202,
          "r2": 0.6387488569709532
        }
      },
      "Z": {
        "trip_type": {
          "macro_f1": 0.6355501321944275,
          "accuracy": 0.69921875,
          "balanced_accuracy": 0.6536458333333333
        },
        "mean_speed_mps": {
          "mae": 1.3728120773416803,
          "rmse": 1.7941407423229143,
          "r2": 0.4950578728296171
        },
        "stop_time_fraction": {
          "mae": 0.04407959461878463,
          "rmse": 0.05820121268486472,
          "r2": 0.6530000499532498
        },
        "relative_mean_speed": {
          "mae": 0.0757931807307396,
          "rmse": 0.09888613465831976,
          "r2": 0.6747426293876972
        },
        "congestion_fraction": {
          "mae": 0.05218111147111021,
          "rmse": 0.06777918226010962,
          "r2": 0.7209217454606551
        }
      },
      "P_L1": {
        "trip_type": {
          "macro_f1": 0.5941747162393524,
          "accuracy": 0.70703125,
          "balanced_accuracy": 0.5911458333333333
        },
        "mean_speed_mps": {
          "mae": 1.8679135155448547,
          "rmse": 2.444862062741862,
          "r2": 0.062357441096485666
        },
        "stop_time_fraction": {
          "mae": 0.0760039834708685,
          "rmse": 0.09388953919146514,
          "r2": 0.09697502890044596
        },
        "relative_mean_speed": {
          "mae": 0.12662720814843081,
          "rmse": 0.167511180006115,
          "r2": 0.06665127098513202
        },
        "congestion_fraction": {
          "mae": 0.09821854327121339,
          "rmse": 0.12186298564453818,
          "r2": 0.0978536910046719
        }
      },
      "P_L2": {
        "trip_type": {
          "macro_f1": 0.5670995670995671,
          "accuracy": 0.609375,
          "balanced_accuracy": 0.6041666666666667
        },
        "mean_speed_mps": {
          "mae": 1.456585428392883,
          "rmse": 1.935874395772837,
          "r2": 0.4121277774923594
        },
        "stop_time_fraction": {
          "mae": 0.055670783090097035,
          "rmse": 0.07746425974519618,
          "r2": 0.3852930902164745
        },
        "relative_mean_speed": {
          "mae": 0.09274131677970747,
          "rmse": 0.11919508484534248,
          "r2": 0.5274225019267069
        },
        "congestion_fraction": {
          "mae": 0.06399365617077475,
          "rmse": 0.08500570339005939,
          "r2": 0.5610354194808822
        }
      },
      "P_L3": {
        "trip_type": {
          "macro_f1": 0.6235294117647059,
          "accuracy": 0.6640625,
          "balanced_accuracy": 0.6666666666666667
        },
        "mean_speed_mps": {
          "mae": 1.538300963964347,
          "rmse": 2.0232721055860177,
          "r2": 0.35784898056850745
        },
        "stop_time_fraction": {
          "mae": 0.05747674311969783,
          "rmse": 0.07256526293721623,
          "r2": 0.46058515874509187
        },
        "relative_mean_speed": {
          "mae": 0.08993676270882074,
          "rmse": 0.11559267613908823,
          "r2": 0.5555560678455672
        },
        "congestion_fraction": {
          "mae": 0.06659530722608531,
          "rmse": 0.08404849856567599,
          "r2": 0.5708656612021195
        }
      },
      "P_L4": {
        "trip_type": {
          "macro_f1": 0.5304409171075838,
          "accuracy": 0.59375,
          "balanced_accuracy": 0.546875
        },
        "mean_speed_mps": {
          "mae": 1.4199813076463412,
          "rmse": 1.8882273004054104,
          "r2": 0.440709898397909
        },
        "stop_time_fraction": {
          "mae": 0.057484338423315115,
          "rmse": 0.073478734281257,
          "r2": 0.446919077956601
        },
        "relative_mean_speed": {
          "mae": 0.0879763427766816,
          "rmse": 0.11572739203384662,
          "r2": 0.5545195220459695
        },
        "congestion_fraction": {
          "mae": 0.06708033340730334,
          "rmse": 0.08515214202168586,
          "r2": 0.5595217153778422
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
          "mae": 0.14149907710468468,
          "rmse": 0.1831498996751503,
          "r2": -0.11575724284548428
        },
        "congestion_fraction": {
          "mae": 0.10524082445036204,
          "rmse": 0.13017076077798256,
          "r2": -0.029343282069966392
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
          "mae": 0.10966766580825076,
          "rmse": 0.14365586778980652,
          "r2": 0.3135592069272929
        },
        "congestion_fraction": {
          "mae": 0.08573152285674675,
          "rmse": 0.1053532525830296,
          "r2": 0.32573713019614037
        }
      },
      "R_P": {
        "trip_type": {
          "macro_f1": 0.6646990221584284,
          "accuracy": 0.71484375,
          "balanced_accuracy": 0.6953125
        },
        "mean_speed_mps": {
          "mae": 1.1709572935544499,
          "rmse": 1.5217680528220654,
          "r2": 0.6367333630791844
        },
        "stop_time_fraction": {
          "mae": 0.053647026206456505,
          "rmse": 0.06923452133239735,
          "r2": 0.5089669403627228
        },
        "relative_mean_speed": {
          "mae": 0.08827925030684576,
          "rmse": 0.11501010994504182,
          "r2": 0.560024613235524
        },
        "congestion_fraction": {
          "mae": 0.06156528405508753,
          "rmse": 0.08195187238476548,
          "r2": 0.5920085054965141
        }
      },
      "R_T_P": {
        "trip_type": {
          "macro_f1": 0.6613030107988271,
          "accuracy": 0.7109375,
          "balanced_accuracy": 0.6927083333333333
        },
        "mean_speed_mps": {
          "mae": 1.1014725418554474,
          "rmse": 1.4518693638690554,
          "r2": 0.6693384701749983
        },
        "stop_time_fraction": {
          "mae": 0.050825029530223935,
          "rmse": 0.06505191143247288,
          "r2": 0.566503626271734
        },
        "relative_mean_speed": {
          "mae": 0.08453792461487421,
          "rmse": 0.1096145802911787,
          "r2": 0.6003378732304547
        },
        "congestion_fraction": {
          "mae": 0.05533300636002468,
          "rmse": 0.07547976589873258,
          "r2": 0.6539057074575287
        }
      },
      "R_T_Z": {
        "trip_type": {
          "macro_f1": 0.6427520024469041,
          "accuracy": 0.71484375,
          "balanced_accuracy": 0.6536458333333333
        },
        "mean_speed_mps": {
          "mae": 1.0715150133440987,
          "rmse": 1.4761806069090517,
          "r2": 0.6581720430109361
        },
        "stop_time_fraction": {
          "mae": 0.04332900129060888,
          "rmse": 0.056063126864708115,
          "r2": 0.678026611889716
        },
        "relative_mean_speed": {
          "mae": 0.0723562496080899,
          "rmse": 0.09553347390886796,
          "r2": 0.6964239643462228
        },
        "congestion_fraction": {
          "mae": 0.04976596913952627,
          "rmse": 0.06615605330871849,
          "r2": 0.7341280472779723
        }
      },
      "R_TS": {
        "trip_type": {
          "macro_f1": 0.6095810531981699,
          "accuracy": 0.66796875,
          "balanced_accuracy": 0.6328125
        },
        "mean_speed_mps": {
          "mae": 0.7589400467884821,
          "rmse": 1.037778378391648,
          "r2": 0.8310579248015875
        },
        "stop_time_fraction": {
          "mae": 0.06637615281587554,
          "rmse": 0.08637839090342016,
          "r2": 0.23567940170869994
        },
        "relative_mean_speed": {
          "mae": 0.10916030045169094,
          "rmse": 0.14405016508632504,
          "r2": 0.30978583935805926
        },
        "congestion_fraction": {
          "mae": 0.08115623752712064,
          "rmse": 0.10468827619774,
          "r2": 0.33422199138708075
        }
      },
      "R_TS_P": {
        "trip_type": {
          "macro_f1": 0.6761629875104673,
          "accuracy": 0.72265625,
          "balanced_accuracy": 0.7109375
        },
        "mean_speed_mps": {
          "mae": 0.6530675898620537,
          "rmse": 0.8708628381584055,
          "r2": 0.8810325630092735
        },
        "stop_time_fraction": {
          "mae": 0.04989318017775833,
          "rmse": 0.0640133290994021,
          "r2": 0.5802350500528788
        },
        "relative_mean_speed": {
          "mae": 0.08246542008148186,
          "rmse": 0.10677975917172688,
          "r2": 0.6207424645236803
        },
        "congestion_fraction": {
          "mae": 0.054339403404160436,
          "rmse": 0.07570383027291351,
          "r2": 0.6518478711287373
        }
      },
      "R_TS_Z": {
        "trip_type": {
          "macro_f1": 0.6916900843034925,
          "accuracy": 0.75390625,
          "balanced_accuracy": 0.7057291666666667
        },
        "mean_speed_mps": {
          "mae": 0.5770922051196361,
          "rmse": 0.7803206630551499,
          "r2": 0.9044842912050172
        },
        "stop_time_fraction": {
          "mae": 0.04220552314996309,
          "rmse": 0.05446113773353478,
          "r2": 0.6961643256556003
        },
        "relative_mean_speed": {
          "mae": 0.07106412037953908,
          "rmse": 0.09297965929592095,
          "r2": 0.7124375034229136
        },
        "congestion_fraction": {
          "mae": 0.04908772951179226,
          "rmse": 0.06619954652034847,
          "r2": 0.7337783460583418
        }
      }
    },
    "increment_over_road_time": {
      "mean_speed_mps": 0.04104857001940598,
      "stop_time_fraction": 0.26846373872311247,
      "trip_type_macro_f1": 0.040562270058086436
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
    "elapsed_seconds": 15.16996326111257,
    "peak_gpu_memory_mib": 243.75146484375,
    "prior_proxy_increment": {
      "relative_mean_speed": 0.24454751644828,
      "congestion_fraction": 0.3304346645444056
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


# E3′ full-TRAIN prior 配对神经实验（预注册）

本节覆盖 residual_prior_ablation.md 中“统计只用1024 TRAIN”的范围描述。当前统计由6185c76abdc8321baf915181d4287c131aec0120拟合；成都516534条、Porto513770条，排除整个5% holdout用户集与官方test。具体公式和过滤完全相同，来源见full_prior_scope.md。神经训练仍只用原1024 TRAIN，256 validation，seed42，5ep；不是全量神经训练。

每城absolute-fullprior与relative-fullprior均重新从头训练，同一full prior文件与条件架构；唯一组间变量仍为速度列absolute log1p(v)/log31或relative log1p(v/typical)/log31。模型、loss、初始化流程、辅助头、超参、oracle点数/真实时刻典型值条件、best选择方式、probe方法均沿用residual_prior_ablation.md。相对旧1024-prior版本，仅统计population与查表值改变；后者连带改变relative输入、两组decoder/aux条件、kmeans中心、proxy标签与S特征，不是新损失实验。

Chengdu prior SHA256 750205501a9ada7b70543dc05c10f73b6a24db3c4f0d77d12e2a770be15707aa；Porto 99c97daa213a9e313b65fc4bc735ed987bbcbcda596fe11f159a10b10ef0a301。缓存仍为原车辆隔离split；道路可重叠，不是时间外推，完整map matching仍依赖整trip。

配对H3 pilot门槛保持：relative各层PPL>=2/max_share<.95；GPS RMSE<=1.05×absolute；四层PPL几何均值>=1.05×absolute且四层最大码占比均值不增加；R_TS_P相对速度和低速比例MAE均<=.95×absolute。旧绝对速度/停车/类型指标完整报告。每模型R_TS_P对R_TS的5%双增量只是子门槛。与旧1024-prior相比proxy标签数值改变，不能跨prior版本直接比较MAE优劣或算相对改善；只在同一prior的absolute/relative内配对。

|组成|1024-prior源模型|fullprior源模型|变化|
|---|---|---|---|
|样本物理单元|1024整trip/road occurrence|相同1024|神经样本不变|
|视图覆盖|native|相同|无重采样|
|输入特征单位|local6，absolute或relative速度|同定义，relative分母用fullprior|仅查表值连带变化|
|encoder/downsampling|三次stride2，64维因果context|相同|否|
|token支持|road四层tuple+16桶duration|相同|否|
|quantizer/codebook|RQ32/64/128/256，dim64；TRAIN4096块kmeans|相同流程，relative中心随输入变|数值可能变化|
|decoder/时间锚点|post(q)+duration+prior条件，真实点数parity|相同，prior条件值改变|仍是oracle重构|
|初始化/冻结|从头训练；seed42/10042/20042|同随机初始化|无冻结/新预训练|
|重构/VQ loss|fraction/dxy MSE+原RQ commit.25|相同|否|
|辅助loss|绝对速度/停车MSE，lambda1|相同|否|
|数据/超参|统计1024；模型1024/256、5ep、batch8、AdamW1e-4|仅统计扩大；全部神经超参相同|统计population变化|
|评估对齐/指标|同256原GPS点；R_TS控制probe|同方法；S和相对标签随fullprior更新|只做本prior内配对|

诊断仍无新增训练：四arm共用冻结checkpoint。constant输入将fraction=.5、dx/dy/speed=0，保留dt/valid/road/duration/典型值条件；shuffle只打乱同batch完整tuple；duration-only只换点数，典型值聚合仍使用真实时刻/Δt，因此不能称完全脱离原观测时间的生成。记录精确checkpoint/cache/prior哈希、GPU及两份Git。
