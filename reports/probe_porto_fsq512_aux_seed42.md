# probe_porto_fsq512_aux_seed42

状态：completed。预定义双运动proxy门槛：True。负结果保留；不能把proxy增量等同语义或LLM任务提升。

Git: 8339dfaa66b19c9a37da2333e1d97cb3e11fd0e6

```bash
cd /workspace/guozuyu/HTP-hierarchical-tokenizer
CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.probe --run artifacts/pilot/porto_road_fsq512_aux_seed42 --output artifacts/probes/probe_porto_fsq512_aux_seed42 --pooling mean
```

|输入组|类型macro-F1|速度MAE m/s|停车比例MAE|
|---|---:|---:|---:|
|constant|0.2279|2.3969|0.0690|
|P|0.3520|0.6597|0.0485|
|Z|0.4377|0.4503|0.0360|
|P_L1|0.3520|0.6597|0.0485|
|R|0.4308|1.4990|0.0673|
|R_T|0.4028|0.8097|0.0537|
|R_P|0.4164|0.6485|0.0520|
|R_T_P|0.4025|0.5972|0.0472|
|R_T_Z|0.4562|0.4069|0.0368|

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
    "experiment_id": "probe_porto_fsq512_aux_seed42",
    "status": "completed",
    "git_revision": "8339dfaa66b19c9a37da2333e1d97cb3e11fd0e6",
    "training_revision": "8339dfaa66b19c9a37da2333e1d97cb3e11fd0e6",
    "training_config": {
      "experiment_id": "pilot_porto_road_fsq512_aux_seed42",
      "kind": "pilot_quantizer",
      "city": "porto",
      "mode": "road",
      "quantizer_init": "none",
      "block_position": false,
      "seed": 42,
      "cache": "artifacts/data/porto/cache.pkl",
      "output": "artifacts/pilot/porto_road_fsq512_aux_seed42",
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
      "quantizer_type": "fsq",
      "codebook_size": 512,
      "fsq_levels": [
        8,
        8,
        8
      ],
      "git_revision": "8339dfaa66b19c9a37da2333e1d97cb3e11fd0e6",
      "cache_sha256": "76e6905e4289604a9cae1e6ea9391f146328374780ea61c678a806b9f9430bda",
      "prior_sha256": null,
      "cuda_visible_devices": "5",
      "torch_version": "2.12.1+cu130",
      "deterministic_algorithms": false,
      "status": "completed",
      "elapsed_seconds": 125.65939487144351
    },
    "checkpoint": "artifacts/pilot/porto_road_fsq512_aux_seed42/best.pt",
    "checkpoint_sha256": "30c1eb42167236542a4201a725f1120f1dab0daabb6e496031821e5b07a5ed87",
    "cache_sha256": "76e6905e4289604a9cae1e6ea9391f146328374780ea61c678a806b9f9430bda",
    "seed": 42,
    "cuda_visible_devices": "5",
    "prior_sha256": null,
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
    "prior_controls": null,
    "elapsed_seconds": 11.328763475641608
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
          "macro_f1": 0.35198305421753145,
          "accuracy": 0.3515625,
          "balanced_accuracy": 0.40953084512127774
        },
        "mean_speed_mps": {
          "mae": 0.6596875970599787,
          "rmse": 0.8713996083012379,
          "r2": 0.9080772781928415
        },
        "stop_time_fraction": {
          "mae": 0.048479124206376095,
          "rmse": 0.0662126803363783,
          "r2": 0.4359783446476234
        }
      },
      "Z": {
        "trip_type": {
          "macro_f1": 0.43774635861483485,
          "accuracy": 0.4609375,
          "balanced_accuracy": 0.44502078819931185
        },
        "mean_speed_mps": {
          "mae": 0.4503170649365448,
          "rmse": 0.6017319227193553,
          "r2": 0.9561677001363514
        },
        "stop_time_fraction": {
          "mae": 0.03602472593419576,
          "rmse": 0.04851134846696801,
          "r2": 0.6972388578162418
        }
      },
      "P_L1": {
        "trip_type": {
          "macro_f1": 0.35198305421753145,
          "accuracy": 0.3515625,
          "balanced_accuracy": 0.40953084512127774
        },
        "mean_speed_mps": {
          "mae": 0.6596875970599787,
          "rmse": 0.8713996083012379,
          "r2": 0.9080772781928415
        },
        "stop_time_fraction": {
          "mae": 0.048479124206376095,
          "rmse": 0.0662126803363783,
          "r2": 0.4359783446476234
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
          "macro_f1": 0.41643805311095977,
          "accuracy": 0.44921875,
          "balanced_accuracy": 0.4181998959262563
        },
        "mean_speed_mps": {
          "mae": 0.6485270988338652,
          "rmse": 0.8433647630408257,
          "r2": 0.9138968464871582
        },
        "stop_time_fraction": {
          "mae": 0.05195982909619029,
          "rmse": 0.06979226774132097,
          "r2": 0.3733456464228727
        }
      },
      "R_T_P": {
        "trip_type": {
          "macro_f1": 0.40245098039215693,
          "accuracy": 0.4375,
          "balanced_accuracy": 0.40527696359542925
        },
        "mean_speed_mps": {
          "mae": 0.5972201345172456,
          "rmse": 0.7331519948118177,
          "r2": 0.934930690880777
        },
        "stop_time_fraction": {
          "mae": 0.047221257236153225,
          "rmse": 0.061975004759373536,
          "r2": 0.5058639049620288
        }
      },
      "R_T_Z": {
        "trip_type": {
          "macro_f1": 0.45617693171857837,
          "accuracy": 0.48828125,
          "balanced_accuracy": 0.46124049530606176
        },
        "mean_speed_mps": {
          "mae": 0.4068663387346405,
          "rmse": 0.5326028472646102,
          "r2": 0.9656604086930136
        },
        "stop_time_fraction": {
          "mae": 0.036778038309947754,
          "rmse": 0.048498076052772426,
          "r2": 0.6974045024213584
        }
      }
    },
    "increment_over_road_time": {
      "mean_speed_mps": 0.26244290875558607,
      "stop_time_fraction": 0.11992639856782161,
      "trip_type_macro_f1": -0.0003269669417500509
    },
    "proxy_gate_passed": true,
    "feature_dimensions": {
      "P": 64,
      "Z": 64,
      "P_L1": 64,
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
    "elapsed_seconds": 11.328763475641608,
    "peak_gpu_memory_mib": 183.9521484375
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


本记录的单码本方法以以下E-quant节覆盖历史RQ4基线描述；所有源tokenizer模块冻结，未执行GPS解码。

# E-quant：RQ4 → 单VQ512 / FSQ512（预注册）

本轮用同城已通过主要运动proxy门槛的road_motion_aux作RQ控制（实际训练571052e，非HTP复现）。不使用未通过配对H3的relative-prior，两个新模型无prior条件，native局部6维绝对运动输入，aux lambda1。两城各VQ512/FSQ512一次seed42，1024 TRAIN/256探索validation、5ep。旧RQ checkpoint与均值probe直接复用，不重复基线训练，不开展多seed或正式生成。

## 公平口径与容量

|量化器|每非空road pattern token数|pattern词表|名义tuple容量|量化器参数|
|---|---:|---:|---:|---:|
|RQ4(32/64/128/256)|4|480|26 bit|30720|
|VQ512|1|512|9 bit|32768|
|FSQ(8×8×8)|1，三个标量打包成一个ID|512|9 bit|451（64→3→64投影）|

这是相近词表规模、不同率/容量的压缩比较；不是同26-bit容量、相同参数或相同生成推理预算比较。VQ/FSQ二者相同512容量，但瓶颈维数、损失及初始化不一样，这些都是量化方法的组成，不伪称只改一个argmin。理论bit为log2(组合容量)，不是实测熵码率；没有entropy coding。本轮不跑LLM，不宣称生成延迟/质量改善。所有seg、road、duration、pattern ID各按一个逻辑token计数，实际LLM词表尚未接入。

## 样本、支持、网络和解码

固定cache native整trip（20–200点），官方TRAIN内5%用户holdout，split_seed20261113，1024训练/256验证；原始test不进入缓存/拟合/指标。允许相同道路；不声称时间外推；既有整trip map matching未按prefix重跑。无重采样、正负视图或插值训练。

每个road occurrence的连续观测点构成非空block；无点路段用EMPTY，不产生pattern/duration。局部6维输入逐点为fraction、dx/30、dy/30（米制偏移）、log1p(v/(1m/s))/log31、log1p(Δt/1s)/log31、速度有效位；首点v/dt/valid为0。v是相邻GPS固定城市equirectangular投影米距离/真实秒，跨road用前一观测点。padding mask/变长处理与RQ一致。真实时间不作为quantizer新输入。

上游CNN ch64/[1,2,2,4]、每尺度2残差块/attention、三次stride2；mask平均池化256→64；两层64维、4头、FF256的块间因果context，无绝对块位置，输出z64。decoder、road条件与aux head和原RQ完全相同；q64经post64→256加16桶duration embedding，再按ceil(n/8)重复加decoder位置编码；原CNN decoder结合current-road Node2Vec128/geometry，预测fraction首值+差分及dxdy/30。真实原点数及三次下采样parity为oracle；地图插值时fraction clip[0,1]，加米制dxdy偏移反投影并拼接，主GPS指标逐原观测点一一对齐。

单码本序列为 `<traj><seg><road_r><vq_k或fsq_k><dur_d>…<end>`；非空block4 token，EMPTY仍3 token；RQ非空7 token。dur为原前向半开观测支持的16个[1,3600]秒对数桶，末点加Chengdu10s/Porto15s cadence；非真实road旅行时间。序列parse必须显式传匹配schema，词表越界/缺层/缺duration/坏包络一律拒绝；不能用RQ默认parser读取单码本序列。

## 精确量化、初始化和loss

**VQ512**：直接用未改upstream RQBottleneck(base512,dim64,rq_layer1,multi[1],beta.25)。欧氏最近邻，q=e[argmin||z-e||²]，训练ST=z+stopgrad(q−z)。Lq=MSE(stopgrad(z),q)+.25 MSE(z,stopgrad(q))。TRAIN前4096非空block latent做MiniBatchKMeans(K512,seed42,n_init1,batch1024,max_iter50,reassignment_ratio0)，不见validation；原RQ为相同池上的四层顺序残差kmeans。warm-start以eval latent构造，专用DataLoader generator20261113和fork_rng，不改变后续训练shuffle。

**FSQ512**：本地PyTorch适配作者官方JAX公式，source [official fsq.ipynb](https://github.com/google-research/google-research/blob/master/fsq/fsq.ipynb)，论文 [Mentzer et al., ICLR 2024](https://arxiv.org/abs/2309.15505)。设u=Linear64→3(z)，L=(8,8,8)，h=(L−1)(1−.001)/2，o=.5（偶数级数），b=tanh(u+tan(o/h))h−o。注意使用作者listing的tan，不自行替换atanh。r=round(b)，round用straight-through导数1；a=r/floor(L/2)，量化后q=Linear3→64(a)。digit=r+4，packed ID=d0+8d1+64d2，ID范围0..511；逆变换按混合进制取digit后还原a，再过同一project_out。投影含bias，全部可训练，无额外非线性、LayerNorm、白化、校准或kmeans。无学习的码向量表、无commitment/entropy loss，Lq=0。不把论文的防坍缩主张当作本数据已证实，仍实测码使用。

所有共享参数先按原RQ模型顺序构造，再在CPU fork_rng seed30042内替换量化器，保证共同模块初始权重和下一RNG抽样完全一致。FSQ新增投影/单VQ初始表使用30042；VQ表随后被TRAIN-kmeans覆盖。aux head仍CPUseed10042。所有模块从头训练、无冻结或teacher，无prior网络。

共同总损失 L=MSE有效点fraction差分+MSE有效点dxdy/30+Lq+1.0 Laux。Laux=有效block上平均的两维MSE，head Linear64→64 SiLU Linear64→2，只读q，预测后向区间按真实Δt加权的均速/15与停车比例(v<=.5m/s)。首点无过去区间权重0，无有效区间块不参与aux；各有效块等权。RQ的Lq是四个累计code和的上述codebook/commitment loss平均，VQ只有一项，FSQ零项；因此总loss数值不能直接跨量化器当质量指标。

AdamW lr1e-4/wd.01，batch8，5epochs，clip norm1，cosine到1e-5，float32，CPU4，torch deterministic_algorithms=False。seed42；best按同一validation GPS RMSE选epoch，不为probe换epoch。每个run先提交clean Git，记录cache/checkpoint/hash、配置、设备、运行时和峰值显存。

## 评估与预注册门槛

主要比较同城新模型对旧RQ+aux：GPS RMSE不恶化>5%；总逻辑token/trip下降>=20%；单码本PPL>=2且max_share<.95；均值R_T_P probe的速度MAE及停车MAE均不恶化>5%；类型macro-F1下降不超过3pp。六项全部满足才进入后续生成候选；不得以单个指标改善改变门槛。另报R_T_P对R_T的旧双proxy>=5%子门槛，不能替代相对RQ的保留门槛。报告VQ vs FSQ的同容量差值，不从单seed称显著。

probe保持R=原cache Node2Vec cpath均值128；T=log1p(点数、cpath数、总秒、Δt均值/std)5；P=非空块q64均值；Z=量化前context z64均值。FSQ Z特指64→3投影之前，不能误称其3维量化前值；P_L1=唯一完整单码向量，FSQ用反解ID后的project_out，不把三个标量伪造为三层。线性分类TRAIN StandardScaler+balanced Logistic C1/lbfgs/maxiter2000/tol1e-4/seed42，回归TRAIN StandardScaler+Ridge alpha10/SVD；同1024训练256验证，无新tokenizer训练/无GPS decode。labels为Chengdu flag、Porto call_type与后向时间加权mean speed/stop(v<=.5)，只有后两项用于tokenizer aux。保留所有R/P/R_P/R_T/R_T_P/R_T_Z/P_L层指标。

训练指标另报pattern词表、容量bit、参数数、逐层used/PPL/max_share、完整code tuple数、沿路/偏移/GPS RMSE、mean_tokens_per_trip、耗时/显存；所有量化器同原点对齐。冻结干预沿用constant content、同batch完整code置乱、duration-only重构，完整tuple在单码本即该ID；没有额外pass标准。generator评测与严格equal-token-budget SFT在后续完成，不能用oracle重构替代。

|组成|RQ4+aux基线|单VQ512|FSQ512|
|---|---|---|---|
|样本物理单元|整trip/road occurrence|相同|相同|
|视图构造覆盖|native无视图|相同|相同|
|输入特征单位|绝对local6|相同|相同|
|encoder/downsampling|CNN3次stride2+context64|相同|新增量化内部64→3投影|
|token支持|每road四个pattern token|每road一个VQ ID|每road三个标量打包一个ID|
|quantizer/codebook|RQ4 sizes32/64/128/256|单欧氏VQ512|8³固定网格，无learned码表|
|decoder/时间锚点|q64、road/duration、原点数parity|相同|以3→64投影q接相同decoder|
|初始化/冻结|共享seed42、aux10042、残差kmeans|共同权重/RNG相同；单512 kmeans|共同权重/RNG相同；投影30042；无kmeans|
|重构/VQ loss|rec+4层累计Lq均值|相同rec，Lq单项|相同rec，Lq=0|
|辅助loss权重|速度/停车lambda1|相同|相同|
|训练数据/超参|1024/256/5ep/seed42|完全相同|完全相同|
|评估对齐/指标|原GPS点、均值probe、码率|同对齐；仅1层code|同对齐；单packed ID，Z为额外投影前|

CRS外部核验、完整map matching前缀依赖、同validation多轮探索等既有局限保留。FSQ公式/索引/全部码组合、梯度与共享初始化、单码codec错误拒绝、evaluate/probe smoke必须通过后才能启动。


## 冻结probe评估差异表
加载各自训练best.pt，eval且冻结全部encoder/投影/量化器/decoder/aux。只提取表示；不执行GPS解码、不优化tokenizer。P为完整单码ID反解q64的road块等权平均；FSQ三个标量打包后经过其已训3→64投影，P_L1=P，不能虚构P_L2..4；Z是额外FSQ投影前的context64。
|组成|R_T控制|R_T_P probe|变化|
|---|---|---|---|
|样本物理单元|固定1024/256整trip|同一split/sample|否|
|视图构造覆盖|native|相同，无视图|否|
|输入特征单位|Node2Vec cpath均值128+T5|拼P64|133→197维|
|encoder/downsampling|不使用tokenizer特征|源CNN三次stride2/context64全冻结|只增加已训特征|
|token支持|不适用|每road一个VQ/FSQ512 ID|源支持不变|
|quantizer/codebook|不适用|源单码本参数/投影冻结|无新量化训练|
|decoder/时间锚点|未执行GPS解码|未执行GPS解码|不适用|
|初始化/冻结|线性probe从头|线性probe从头，tokenizer冻结|无新增tokenizer初始化|
|重构/VQ loss|无|无|不适用|
|新增loss权重|Ridge L2 alpha10；分类balanced Logistic C1|相同|否|
|训练数据超参|TRAIN-only scaler；SVD Ridge；分类lbfgs/maxiter2000/tol1e-4/seed42|相同1024条|否|
|评估对齐指标|同256整trip，MAE/RMSE/R²/type F1|相同；与旧RQ_R_T_P再配对|只是同validation探索|
labels为后向Δt加权mean speed m/s、stop(v<=.5m/s)比例与原flag/call_type；速度/停车也是源aux监督，不能当作独立语义迁移。回归不裁剪。probe子门槛是R_T_P对R_T双MAE下降>=5%；最终候选门槛还要求对RQ不退化及重构/token/F1等，不能混淆。
