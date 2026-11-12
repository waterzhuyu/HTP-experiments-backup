# probe_chengdu_motion_aux_weighted_seed42

状态：completed。预定义双运动proxy门槛：True。负结果保留；不能把proxy增量等同语义或LLM任务提升。

Git: 571052ee51cfeb9009dc57d4aced18d0d81b5436

```bash
cd /workspace/guozuyu/HTP-hierarchical-tokenizer
CUDA_VISIBLE_DEVICES=6 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.probe --run artifacts/pilot/chengdu_road_motion_aux_seed42 --output artifacts/probes/probe_chengdu_motion_aux_weighted_seed42 --pooling backward_seconds
```

|输入组|类型macro-F1|速度MAE m/s|停车比例MAE|
|---|---:|---:|---:|
|constant|0.4286|1.9567|0.0806|
|P|0.6059|0.3548|0.0342|
|Z|0.6345|0.2143|0.0304|
|P_L1|0.5186|1.3069|0.0476|
|P_L2|0.5811|0.9086|0.0575|
|P_L3|0.5898|0.8323|0.0583|
|P_L4|0.5848|0.9675|0.0580|
|R|0.5899|1.5426|0.0794|
|R_T|0.6289|1.1441|0.0678|
|R_P|0.6059|0.3637|0.0355|
|R_T_P|0.6188|0.3563|0.0350|
|R_T_Z|0.6497|0.2410|0.0306|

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
    "experiment_id": "probe_chengdu_motion_aux_weighted_seed42",
    "status": "completed",
    "git_revision": "571052ee51cfeb9009dc57d4aced18d0d81b5436",
    "training_revision": "571052ee51cfeb9009dc57d4aced18d0d81b5436",
    "training_config": {
      "experiment_id": "pilot_chengdu_road_motion_aux_seed42",
      "kind": "pilot_motion_auxiliary",
      "city": "chengdu",
      "mode": "road",
      "quantizer_init": "train_kmeans",
      "block_position": false,
      "seed": 42,
      "cache": "artifacts/data/chengdu/cache.pkl",
      "output": "artifacts/pilot/chengdu_road_motion_aux_seed42",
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
      "git_revision": "571052ee51cfeb9009dc57d4aced18d0d81b5436",
      "cache_sha256": "a096ee9ddc84842c6ad358ca9195367db92736dca845cde849af6aec88242d0c",
      "cuda_visible_devices": "6",
      "torch_version": "2.12.1+cu130",
      "deterministic_algorithms": false,
      "status": "completed",
      "elapsed_seconds": 121.00341316498816
    },
    "checkpoint": "artifacts/pilot/chengdu_road_motion_aux_seed42/best.pt",
    "checkpoint_sha256": "ae03eef0ea987afa0119c771f5f66b7edf15e6b027a7be75dcf08f6fa4b50b16",
    "cache_sha256": "a096ee9ddc84842c6ad358ca9195367db92736dca845cde849af6aec88242d0c",
    "seed": 42,
    "cuda_visible_devices": "6",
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
    "elapsed_seconds": 14.216846084222198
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
          "macro_f1": 0.6058902275769745,
          "accuracy": 0.640625,
          "balanced_accuracy": 0.65625
        },
        "mean_speed_mps": {
          "mae": 0.35484047290623655,
          "rmse": 0.45872180324449874,
          "r2": 0.9669913810747606
        },
        "stop_time_fraction": {
          "mae": 0.03415600791842331,
          "rmse": 0.04630949678286094,
          "r2": 0.780312438433886
        }
      },
      "Z": {
        "trip_type": {
          "macro_f1": 0.6345149383661814,
          "accuracy": 0.6796875,
          "balanced_accuracy": 0.671875
        },
        "mean_speed_mps": {
          "mae": 0.21428814276386918,
          "rmse": 0.293506921494796,
          "r2": 0.9864865797563497
        },
        "stop_time_fraction": {
          "mae": 0.030407944434256536,
          "rmse": 0.04128030322059363,
          "r2": 0.8254374400488003
        }
      },
      "P_L1": {
        "trip_type": {
          "macro_f1": 0.5186294310188733,
          "accuracy": 0.578125,
          "balanced_accuracy": 0.5364583333333333
        },
        "mean_speed_mps": {
          "mae": 1.306865874344694,
          "rmse": 1.7024738803790374,
          "r2": 0.5453371148590846
        },
        "stop_time_fraction": {
          "mae": 0.047554505705481996,
          "rmse": 0.06431734106697472,
          "r2": 0.5762384886743052
        }
      },
      "P_L2": {
        "trip_type": {
          "macro_f1": 0.5810562856434416,
          "accuracy": 0.61328125,
          "balanced_accuracy": 0.6328125
        },
        "mean_speed_mps": {
          "mae": 0.9086360644645084,
          "rmse": 1.1749947128485425,
          "r2": 0.7834289445429052
        },
        "stop_time_fraction": {
          "mae": 0.05746307365981637,
          "rmse": 0.07460337438001591,
          "r2": 0.42985898084563734
        }
      },
      "P_L3": {
        "trip_type": {
          "macro_f1": 0.5898473733029767,
          "accuracy": 0.62890625,
          "balanced_accuracy": 0.6328125
        },
        "mean_speed_mps": {
          "mae": 0.8323217961355371,
          "rmse": 1.1427420857734674,
          "r2": 0.7951551581030385
        },
        "stop_time_fraction": {
          "mae": 0.05829542538414596,
          "rmse": 0.07484240473441141,
          "r2": 0.4261996468216761
        }
      },
      "P_L4": {
        "trip_type": {
          "macro_f1": 0.5848444641014301,
          "accuracy": 0.61328125,
          "balanced_accuracy": 0.6432291666666667
        },
        "mean_speed_mps": {
          "mae": 0.9675301508053465,
          "rmse": 1.2885524151688825,
          "r2": 0.7395449593680958
        },
        "stop_time_fraction": {
          "mae": 0.05795368643748071,
          "rmse": 0.07099064450829311,
          "r2": 0.4837410629150506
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
          "macro_f1": 0.6058820406646493,
          "accuracy": 0.66015625,
          "balanced_accuracy": 0.6328125
        },
        "mean_speed_mps": {
          "mae": 0.3636996288229064,
          "rmse": 0.46385683610538486,
          "r2": 0.9662482332507581
        },
        "stop_time_fraction": {
          "mae": 0.03553583109690768,
          "rmse": 0.04730417577770156,
          "r2": 0.7707737739067918
        }
      },
      "R_T_P": {
        "trip_type": {
          "macro_f1": 0.618767381358213,
          "accuracy": 0.67578125,
          "balanced_accuracy": 0.6432291666666667
        },
        "mean_speed_mps": {
          "mae": 0.35632574302907666,
          "rmse": 0.44902474753414434,
          "r2": 0.9683721884126314
        },
        "stop_time_fraction": {
          "mae": 0.034962250977613483,
          "rmse": 0.045471628498784264,
          "r2": 0.7881900483970907
        }
      },
      "R_T_Z": {
        "trip_type": {
          "macro_f1": 0.6496686833765486,
          "accuracy": 0.703125,
          "balanced_accuracy": 0.6770833333333333
        },
        "mean_speed_mps": {
          "mae": 0.24101481896956148,
          "rmse": 0.3154096664765042,
          "r2": 0.9843944677105297
        },
        "stop_time_fraction": {
          "mae": 0.030557957098705475,
          "rmse": 0.04029317144166985,
          "r2": 0.8336862147132434
        }
      }
    },
    "increment_over_road_time": {
      "mean_speed_mps": 0.6885573882212744,
      "stop_time_fraction": 0.4846088487658977,
      "trip_type_macro_f1": -0.010120925339892062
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
    "elapsed_seconds": 14.216846084222198,
    "peak_gpu_memory_mib": 243.740234375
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
