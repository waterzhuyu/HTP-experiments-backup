# detail_chengdu_gaussian_seed42

状态：completed。冻结特征的E-detail小头；oracle点数/时间，非LLM生成

Git：5cf8f2b110901476fa6352c19cd2ae2c1e7d2f7a

输出：`artifacts/detail/detail_chengdu_gaussian_seed42`（4090s）

```bash
cd /workspace/guozuyu/HTP-hierarchical-tokenizer
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.detail_train --config configs/detail_chengdu_gaussian_seed42.json
```

## 解析配置与结果

```json
{
  "run": {
    "experiment_id": "detail_chengdu_gaussian_seed42",
    "kind": "detail_head_pilot",
    "city": "chengdu",
    "head": "gaussian",
    "seed": 42,
    "sample_seed": 42042,
    "features": "artifacts/detail_features/detail_features_chengdu_seed42",
    "output": "artifacts/detail/detail_chengdu_gaussian_seed42",
    "road_info": "/workspace/guozuyu/htp_data/traj_data/chengdu/rn/edge_info.csv",
    "train_size": 1024,
    "val_size": 256,
    "epochs": 5,
    "batch_size": 8,
    "learning_rate": 0.001,
    "weight_decay": 0.01,
    "adam_betas": [
      0.9,
      0.999
    ],
    "adam_eps": 1e-08,
    "gradient_clip": 1.0,
    "cpu_threads": 4,
    "git_revision": "5cf8f2b110901476fa6352c19cd2ae2c1e7d2f7a",
    "status": "completed",
    "features_sha256": "134954db5c898fe703d413c9bb8039d3289ea6369c11fd7b53d5005a56b92602",
    "feature_run": {
      "experiment_id": "detail_features_chengdu_seed42",
      "kind": "detail_frozen_features",
      "status": "completed",
      "git_revision": "6c499aed2af9321c735bf88027f4e69305ab1af0",
      "seed": 42,
      "city": "chengdu",
      "corpus": "artifacts/language_data/chengdu_road_seed42",
      "corpus_sha256": "9d6b89f2c407dfbe41287c85cf842433275bf8742067d0ec8f4d9353664f1a4b",
      "corpus_metadata": {
        "git_revision": "f3b98185830acf37eecd0e3f177c385805b1eb72",
        "status": "completed",
        "seed": 42,
        "city": "chengdu",
        "tokenizer_run": "artifacts/pilot/chengdu_road_motion_aux_seed42",
        "tokenizer_training_revision": "571052ee51cfeb9009dc57d4aced18d0d81b5436",
        "checkpoint_sha256": "ae03eef0ea987afa0119c771f5f66b7edf15e6b027a7be75dcf08f6fa4b50b16",
        "cache_sha256": "a096ee9ddc84842c6ad358ca9195367db92736dca845cde849af6aec88242d0c",
        "tokenizer_config": {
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
        "cuda_visible_devices": "7",
        "sample_unit": "whole native trip, frozen encoder; no GPS decoder in corpus extraction",
        "split": "1024 TRAIN / 256 held-out-user validation; exploratory; official test excluded",
        "prompt_allowlist": [
          "city",
          "departure time",
          "day type",
          "trip type",
          "complete route"
        ],
        "num_roads": 39503,
        "sizes": [
          32,
          64,
          128,
          256
        ],
        "prefixes": [
          "a",
          "b",
          "c",
          "d"
        ],
        "mode": "road",
        "model_updates": 0,
        "elapsed_seconds": 12.079361354932189
      },
      "device": "cpu",
      "optimizer_steps": 0,
      "alignment": "Existing full-trip codes, oracle native point counts/parities/time anchors; no new encoding and no LLM generation",
      "elapsed_seconds": 23.35546207986772
    },
    "road_info_sha256": "8563096dc9d7a98599c48e95693f59f8e6b4553f7a5e213ffaef0d8dd551f39d",
    "road_class_column": "road_type",
    "device": "cpu",
    "torch_version": "2.12.1+cu130",
    "deterministic_algorithms": false,
    "precision": "float32",
    "scheduler": "none",
    "checkpoint_selection": "final epoch; no validation selection",
    "head_configuration": {
      "input_dim": 64,
      "hidden_dim": 256,
      "output_dim": 2,
      "mean_init": "zero",
      "sigma_initial_m": 5.0,
      "sigma_min_m": 0.3,
      "sigma_max_m": 100.0,
      "rho_initial": 0.1,
      "rho_max": 0.99
    },
    "trainable_parameters": 17668,
    "elapsed_seconds": 14.421949051320553
  },
  "metrics": {
    "proposed": {
      "distribution": {
        "htp8": {
          "T_Dist": 0.001040062647875651,
          "S_Dist": 0.0009994520608877773,
          "Radius": 7.215584868745887e-05,
          "G_Den": 0.8992861597922344,
          "G_Pat": 0.42914979757085026,
          "R_Den": 0.9999999999999998,
          "R_Pat": 1.0,
          "PR_Dist": 0.0011257476407248892
        },
        "physical": {
          "speeds_js_fixed": 0.05709130843338593,
          "max_stop_js_fixed": 0.24150905693146787,
          "counts_js_fixed": 0.0,
          "pr_wasserstein_m": 1.2565674338674806,
          "pr_real_mean_m": 7.774462887681196,
          "pr_generated_mean_m": 8.332261352267846,
          "mean_generated_points": 55.17578125,
          "mean_real_points": 55.17578125,
          "generated_speed_over_60mps_fraction": 0.003244646333549643,
          "generated_out_of_bounds_fraction": 0.0
        },
        "samples": 256,
        "metric_alignment": "Oracle native point counts, original time anchors and full-trip source codes; no LLM generation; generated GPS rounded6 only for HTP8",
        "road_metric_caveat": "Both records use the same supplied original opath; road density/pattern and point-count agreement are enforced by this diagnostic"
      },
      "signed_lateral_wasserstein_m": 1.3512505421906482,
      "lateral_real_mean_m": 0.7627209644377557,
      "lateral_predicted_mean_m": 0.8357776963320454,
      "lateral_real_variance_m2": 178.49438055673104,
      "lateral_predicted_variance_m2": 124.82443264729706,
      "within_block_acf_real": {
        "1": {
          "pairs": 9187,
          "correlation": 0.899815718543366
        },
        "2": {
          "pairs": 6091,
          "correlation": 0.8079785192490586
        },
        "3": {
          "pairs": 4181,
          "correlation": 0.7392153682769613
        },
        "4": {
          "pairs": 2905,
          "correlation": 0.7072603483730795
        },
        "5": {
          "pairs": 2018,
          "correlation": 0.6804599939621924
        }
      },
      "within_block_acf_predicted": {
        "1": {
          "pairs": 9187,
          "correlation": 0.03940994494079331
        },
        "2": {
          "pairs": 6091,
          "correlation": 0.009806687624819649
        },
        "3": {
          "pairs": 4181,
          "correlation": -0.01504665923066447
        },
        "4": {
          "pairs": 2905,
          "correlation": 0.028144462128536437
        },
        "5": {
          "pairs": 2018,
          "correlation": 0.0344448874410733
        }
      },
      "acf_absolute_error": {
        "1": 0.8604057736025726,
        "2": 0.798171831624239,
        "3": 0.7542620275076258,
        "4": 0.6791158862445431,
        "5": 0.646015106521119
      },
      "road_class": {
        "['primary', 'primary_link']": {
          "points": 3,
          "sparse": true,
          "real_variance_m2": 11.30916287109926,
          "predicted_variance_m2": 34.32871200605794,
          "real_mean_m": 9.365969688627272,
          "predicted_mean_m": -5.460419454034878,
          "lateral_wasserstein_m": 14.826389142662148
        },
        "['primary', 'secondary']": {
          "points": 7,
          "sparse": true,
          "real_variance_m2": 1.945836412049467,
          "predicted_variance_m2": 42.46966423721404,
          "real_mean_m": 4.693230382088073,
          "predicted_mean_m": 3.0510523898222806,
          "lateral_wasserstein_m": 4.5550543254236135
        },
        "['primary', 'trunk']": {
          "points": 8,
          "sparse": true,
          "real_variance_m2": 4.937056402862136,
          "predicted_variance_m2": 15.471356525601575,
          "real_mean_m": 3.57472228763426,
          "predicted_mean_m": 2.0761959276648736,
          "lateral_wasserstein_m": 1.8685909522587707
        },
        "['residential', 'unclassified']": {
          "points": 9,
          "sparse": true,
          "real_variance_m2": 54.0932342887424,
          "predicted_variance_m2": 35.533236527720334,
          "real_mean_m": 2.5473109406451235,
          "predicted_mean_m": 3.5038419854532514,
          "lateral_wasserstein_m": 2.7295003136225793
        },
        "['secondary', 'secondary_link']": {
          "points": 7,
          "sparse": true,
          "real_variance_m2": 22.887746997923298,
          "predicted_variance_m2": 606.319219439422,
          "real_mean_m": 23.85056484163803,
          "predicted_mean_m": 2.78030557083049,
          "lateral_wasserstein_m": 26.521704296321865
        },
        "['secondary', 'trunk_link']": {
          "points": 2,
          "sparse": true,
          "real_variance_m2": 0.03157523827322282,
          "predicted_variance_m2": 1.5202433172890633,
          "real_mean_m": -1.2249312896087687,
          "predicted_mean_m": -1.7864880067676259,
          "lateral_wasserstein_m": 1.0552872479371533
        },
        "['trunk', 'trunk_link']": {
          "points": 2,
          "sparse": true,
          "real_variance_m2": 6.328563809349054,
          "predicted_variance_m2": 95.4243529056484,
          "real_mean_m": 10.16969378440672,
          "predicted_mean_m": 1.7433721173796828,
          "lateral_wasserstein_m": 8.426321667027038
        },
        "living_street": {
          "points": 7,
          "sparse": true,
          "real_variance_m2": 409.7652467738805,
          "predicted_variance_m2": 1373.3618961046893,
          "real_mean_m": 43.39831414758821,
          "predicted_mean_m": 2.466375590274414,
          "lateral_wasserstein_m": 40.9319385573138
        },
        "motorway_link": {
          "points": 4,
          "sparse": true,
          "real_variance_m2": 284.13530506859234,
          "predicted_variance_m2": 128.3496377167345,
          "real_mean_m": 11.436660637690915,
          "predicted_mean_m": 2.3471103725269713,
          "lateral_wasserstein_m": 9.375143833768073
        },
        "primary": {
          "points": 5934,
          "sparse": false,
          "real_variance_m2": 152.11961424703648,
          "predicted_variance_m2": 128.69726997176687,
          "real_mean_m": 1.2080910389418955,
          "predicted_mean_m": 1.1120082407462377,
          "lateral_wasserstein_m": 1.2174167679485774
        },
        "primary_link": {
          "points": 145,
          "sparse": false,
          "real_variance_m2": 77.96883526393671,
          "predicted_variance_m2": 109.82313055938184,
          "real_mean_m": 3.5270378550229493,
          "predicted_mean_m": -0.33984686795504576,
          "lateral_wasserstein_m": 4.094094245563051
        },
        "residential": {
          "points": 629,
          "sparse": false,
          "real_variance_m2": 117.34620989374578,
          "predicted_variance_m2": 119.1969706932774,
          "real_mean_m": 0.13707657375980703,
          "predicted_mean_m": 0.03580756986282608,
          "lateral_wasserstein_m": 0.7548180897201887
        },
        "secondary": {
          "points": 2728,
          "sparse": false,
          "real_variance_m2": 116.83631293012242,
          "predicted_variance_m2": 138.69810479297294,
          "real_mean_m": 1.1011853600103012,
          "predicted_mean_m": 0.9801995147082914,
          "lateral_wasserstein_m": 1.6091254109604796
        },
        "secondary_link": {
          "points": 125,
          "sparse": false,
          "real_variance_m2": 90.65625925595712,
          "predicted_variance_m2": 143.35468678570305,
          "real_mean_m": 6.093128015296792,
          "predicted_mean_m": 1.017984372648097,
          "lateral_wasserstein_m": 5.1185253156677515
        },
        "tertiary": {
          "points": 2833,
          "sparse": false,
          "real_variance_m2": 364.72207052741913,
          "predicted_variance_m2": 112.42784747462349,
          "real_mean_m": -0.641163619408253,
          "predicted_mean_m": 0.7271741435681055,
          "lateral_wasserstein_m": 2.6650299214478514
        },
        "tertiary_link": {
          "points": 65,
          "sparse": false,
          "real_variance_m2": 58.64054409555017,
          "predicted_variance_m2": 119.05859039667388,
          "real_mean_m": 2.678748243837858,
          "predicted_mean_m": 2.049039936735691,
          "lateral_wasserstein_m": 3.5458241234325025
        },
        "trunk": {
          "points": 1070,
          "sparse": false,
          "real_variance_m2": 67.21393608529239,
          "predicted_variance_m2": 101.38208068786876,
          "real_mean_m": 0.3385292200196707,
          "predicted_mean_m": 0.08034450151035269,
          "lateral_wasserstein_m": 1.9250524591669214
        },
        "trunk_link": {
          "points": 224,
          "sparse": false,
          "real_variance_m2": 102.80827596963785,
          "predicted_variance_m2": 102.64658732368795,
          "real_mean_m": 0.43960249158065484,
          "predicted_mean_m": 0.5229996926419154,
          "lateral_wasserstein_m": 1.594994272710542
        },
        "unclassified": {
          "points": 323,
          "sparse": false,
          "real_variance_m2": 111.36757731172379,
          "predicted_variance_m2": 113.3730344645793,
          "real_mean_m": -0.693333327754404,
          "predicted_mean_m": -0.1960252386184148,
          "lateral_wasserstein_m": 1.5110345105553535
        }
      }
    },
    "frozen_cartesian_baseline": {
      "distribution": {
        "htp8": {
          "T_Dist": 0.0007785444463643963,
          "S_Dist": 0.0009791990050002854,
          "Radius": 7.215584868745887e-05,
          "G_Den": 0.9214273928919827,
          "G_Pat": 0.45901639344262296,
          "R_Den": 0.9999999999999998,
          "R_Pat": 1.0,
          "PR_Dist": 0.02208433815640041
        },
        "physical": {
          "speeds_js_fixed": 0.03321886447380981,
          "max_stop_js_fixed": 0.09152955509538427,
          "counts_js_fixed": 0.0,
          "pr_wasserstein_m": 4.83452796387507,
          "pr_real_mean_m": 7.774462887681196,
          "pr_generated_mean_m": 2.9399349238061236,
          "mean_generated_points": 55.17578125,
          "mean_real_points": 55.17578125,
          "generated_speed_over_60mps_fraction": 0.0031004398298363255,
          "generated_out_of_bounds_fraction": 0.0
        },
        "samples": 256,
        "metric_alignment": "Oracle native point counts, original time anchors and full-trip source codes; no LLM generation; generated GPS rounded6 only for HTP8",
        "road_metric_caveat": "Both records use the same supplied original opath; road density/pattern and point-count agreement are enforced by this diagnostic"
      },
      "signed_lateral_wasserstein_m": 4.777279108832969,
      "lateral_real_mean_m": 0.7627209644377557,
      "lateral_predicted_mean_m": 0.2115274568715829,
      "lateral_real_variance_m2": 178.49438055673104,
      "lateral_predicted_variance_m2": 20.81346782052575,
      "within_block_acf_real": {
        "1": {
          "pairs": 9187,
          "correlation": 0.899815718543366
        },
        "2": {
          "pairs": 6091,
          "correlation": 0.8079785192490586
        },
        "3": {
          "pairs": 4181,
          "correlation": 0.7392153682769613
        },
        "4": {
          "pairs": 2905,
          "correlation": 0.7072603483730795
        },
        "5": {
          "pairs": 2018,
          "correlation": 0.6804599939621924
        }
      },
      "within_block_acf_predicted": {
        "1": {
          "pairs": 9187,
          "correlation": 0.9903168210753251
        },
        "2": {
          "pairs": 6091,
          "correlation": 0.9855763062679608
        },
        "3": {
          "pairs": 4181,
          "correlation": 0.9806774002582289
        },
        "4": {
          "pairs": 2905,
          "correlation": 0.9752670088167014
        },
        "5": {
          "pairs": 2018,
          "correlation": 0.9700716643805238
        }
      },
      "acf_absolute_error": {
        "1": 0.0905011025319592,
        "2": 0.17759778701890216,
        "3": 0.2414620319812676,
        "4": 0.26800666044362187,
        "5": 0.28961167041833147
      },
      "road_class": {
        "['primary', 'primary_link']": {
          "points": 3,
          "sparse": true,
          "real_variance_m2": 11.30916287109926,
          "predicted_variance_m2": 0.25264371981442124,
          "real_mean_m": 9.365969688627272,
          "predicted_mean_m": 1.075863460979302,
          "lateral_wasserstein_m": 8.29010622764797
        },
        "['primary', 'secondary']": {
          "points": 7,
          "sparse": true,
          "real_variance_m2": 1.945836412049467,
          "predicted_variance_m2": 0.06731816567566438,
          "real_mean_m": 4.693230382088073,
          "predicted_mean_m": 1.8641337484681422,
          "lateral_wasserstein_m": 2.8290966336199306
        },
        "['primary', 'trunk']": {
          "points": 8,
          "sparse": true,
          "real_variance_m2": 4.937056402862136,
          "predicted_variance_m2": 0.5748610837460377,
          "real_mean_m": 3.57472228763426,
          "predicted_mean_m": 1.4714036341225318,
          "lateral_wasserstein_m": 2.347200793588191
        },
        "['residential', 'unclassified']": {
          "points": 9,
          "sparse": true,
          "real_variance_m2": 54.0932342887424,
          "predicted_variance_m2": 0.5295887995404702,
          "real_mean_m": 2.5473109406451235,
          "predicted_mean_m": -0.7170959556038369,
          "lateral_wasserstein_m": 7.027281179653571
        },
        "['secondary', 'secondary_link']": {
          "points": 7,
          "sparse": true,
          "real_variance_m2": 22.887746997923298,
          "predicted_variance_m2": 0.5850105688209949,
          "real_mean_m": 23.85056484163803,
          "predicted_mean_m": 13.907738149665054,
          "lateral_wasserstein_m": 9.942826691972977
        },
        "['secondary', 'trunk_link']": {
          "points": 2,
          "sparse": true,
          "real_variance_m2": 0.03157523827322282,
          "predicted_variance_m2": 0.07590638532379837,
          "real_mean_m": -1.2249312896087687,
          "predicted_mean_m": -0.6019442928018501,
          "lateral_wasserstein_m": 0.6229869968069186
        },
        "['trunk', 'trunk_link']": {
          "points": 2,
          "sparse": true,
          "real_variance_m2": 6.328563809349054,
          "predicted_variance_m2": 0.0003506707746105878,
          "real_mean_m": 10.16969378440672,
          "predicted_mean_m": 0.6754352504548495,
          "lateral_wasserstein_m": 9.49425853395187
        },
        "living_street": {
          "points": 7,
          "sparse": true,
          "real_variance_m2": 409.7652467738805,
          "predicted_variance_m2": 4.848500097735574,
          "real_mean_m": 43.39831414758821,
          "predicted_mean_m": 24.049549081264807,
          "lateral_wasserstein_m": 24.720131768468146
        },
        "motorway_link": {
          "points": 4,
          "sparse": true,
          "real_variance_m2": 284.13530506859234,
          "predicted_variance_m2": 2.6382963587171693,
          "real_mean_m": 11.436660637690915,
          "predicted_mean_m": -2.3128314044746787,
          "lateral_wasserstein_m": 13.749492042165594
        },
        "primary": {
          "points": 5934,
          "sparse": false,
          "real_variance_m2": 152.11961424703648,
          "predicted_variance_m2": 20.21478675349097,
          "real_mean_m": 1.2080910389418955,
          "predicted_mean_m": 0.3694973226743598,
          "lateral_wasserstein_m": 5.055048265668946
        },
        "primary_link": {
          "points": 145,
          "sparse": false,
          "real_variance_m2": 77.96883526393671,
          "predicted_variance_m2": 7.026587282408912,
          "real_mean_m": 3.5270378550229493,
          "predicted_mean_m": 0.11941367600718873,
          "lateral_wasserstein_m": 5.583637763710194
        },
        "residential": {
          "points": 629,
          "sparse": false,
          "real_variance_m2": 117.34620989374578,
          "predicted_variance_m2": 28.42915871935957,
          "real_mean_m": 0.13707657375980703,
          "predicted_mean_m": -0.08808823472814742,
          "lateral_wasserstein_m": 4.535315700304321
        },
        "secondary": {
          "points": 2728,
          "sparse": false,
          "real_variance_m2": 116.83631293012242,
          "predicted_variance_m2": 25.33787027499152,
          "real_mean_m": 1.1011853600103012,
          "predicted_mean_m": 0.4403650603643622,
          "lateral_wasserstein_m": 4.101213633352407
        },
        "secondary_link": {
          "points": 125,
          "sparse": false,
          "real_variance_m2": 90.65625925595712,
          "predicted_variance_m2": 20.752064695363575,
          "real_mean_m": 6.093128015296792,
          "predicted_mean_m": 1.8360790309010397,
          "lateral_wasserstein_m": 5.038066352684884
        },
        "tertiary": {
          "points": 2833,
          "sparse": false,
          "real_variance_m2": 364.72207052741913,
          "predicted_variance_m2": 18.527461844189204,
          "real_mean_m": -0.641163619408253,
          "predicted_mean_m": -0.34310452720851947,
          "lateral_wasserstein_m": 5.554112739260433
        },
        "tertiary_link": {
          "points": 65,
          "sparse": false,
          "real_variance_m2": 58.64054409555017,
          "predicted_variance_m2": 14.92271859662607,
          "real_mean_m": 2.678748243837858,
          "predicted_mean_m": 2.0471316535867294,
          "lateral_wasserstein_m": 3.7308715553432097
        },
        "trunk": {
          "points": 1070,
          "sparse": false,
          "real_variance_m2": 67.21393608529239,
          "predicted_variance_m2": 14.424396121272009,
          "real_mean_m": 0.3385292200196707,
          "predicted_mean_m": -0.19405846655214212,
          "lateral_wasserstein_m": 3.0581238363427863
        },
        "trunk_link": {
          "points": 224,
          "sparse": false,
          "real_variance_m2": 102.80827596963785,
          "predicted_variance_m2": 14.901440994268057,
          "real_mean_m": 0.43960249158065484,
          "predicted_mean_m": 0.0702865025287911,
          "lateral_wasserstein_m": 4.1029408600764645
        },
        "unclassified": {
          "points": 323,
          "sparse": false,
          "real_variance_m2": 111.36757731172379,
          "predicted_variance_m2": 11.754698523965892,
          "real_mean_m": -0.693333327754404,
          "predicted_mean_m": 0.4803540569104476,
          "lateral_wasserstein_m": 5.05460282063325
        }
      }
    },
    "mean_gps_rmse_m": 88.3369654497804,
    "sample_gps_rmse_m": 89.04120166514717,
    "frozen_cartesian_gps_rmse_m": 88.11631290573337,
    "local_mean_offset_rmse_m": 13.523607367038132,
    "points": 14125,
    "trips": 256,
    "normalized_nll_per_coordinate": -0.40623484277197747,
    "meter_nll_per_coordinate": 2.994962538890178,
    "rho": [
      0.0,
      0.0
    ],
    "sigma_quantiles_m": [
      0.3558717668056488,
      0.396297090947628,
      6.338909864425659,
      24.613899135589598,
      55.78902053833008
    ],
    "sigma_lower_bound_fraction": 0.0,
    "sigma_upper_bound_fraction": 0.0,
    "sample_seed": 42042,
    "alignment": "Oracle source codes/native counts/parities/time anchors, full256 VAL, frozen route/fraction; not LLM generation",
    "optimizer_steps": 640,
    "checkpoint_sha256": "61f27637c4f80036c97b743f94eb656af0797d3a5b70cf38c07187539b6bc054",
    "elapsed_seconds": 14.421949051320553
  },
  "command": "CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.detail_train --config configs/detail_chengdu_gaussian_seed42.json",
  "output": "artifacts/detail/detail_chengdu_gaussian_seed42",
  "kind": "冻结特征的E-detail小头；oracle点数/时间，非LLM生成"
}
```

## 方法差异

# E-detail：冻结特征上的局部回归 / 异方差高斯 / AR1（训练前冻结）

本轮隔离细节头，不重训tokenizer或LLM。两城各3个head，seed42，使用已完成detail_features缓存；三组共同输入/码本/点数/原percent head完全固定。CPU运行，与GPU上的LLM实验独立。原Cartesian head在同CPU缓存上重建的结果为描述性参照；主要受控比较为新local regression→gaussian→ar1。不是HTP复现，也不是H2自由生成，流匹配上限头与token-only后续解码尚未做。

## 预注册筛选（启动前，不据结果修改）

1. gaussian vs新local regression：采样后GPS的signed lateral Wasserstein和PR Wasserstein都至少降低5%，确定性mean GPS RMSE增幅≤5%。三个子项全满足才入下一步候选。
2. ar1 vs独立gaussian：块内lag1 lateral相关系数的绝对误差至少降低5%，lateral/PR Wasserstein和mean GPS RMSE各增幅≤5%。任一退化/不可评估则未通过；rho≠0本身不是通过证据。
3. 相对变动=(new−old)/max(abs(old),1e−9)。真实或生成侧lag1方差退化或没有pairs时记null，该ACF gate不可通过。其它lag2–5、道路等级方差、8指标、sigma触界与sample GPS RMSE为必须报告的诊断，不事后替换主指标。

这是探索性小样本screening，非正式论文显著性门槛。单seed与一个固定采样流，不追加seed或挑噪声；失败仍记录全部指标。

## 样本与输入

TRAIN1024/VAL256固定原用户分组探索集，官方TEST未进入。每个样本是一条完整native trip；batch8条，变长live road块按原顺序打包，不padding，MSE/NLL在当前batch所有点×2局部分量等权平均，非trip等权。原road/EMPTY/duration与corpus严格匹配；复用原完整GPS的RQ4，读取冻结decoder hidden64，使用真实点数/parity与native时间锚点。详见detail_feature_method的精确提取/局部基/字段定义。无新多视图、无新的数据统计拟合；每块AR1重置，不跨road occurrence/trip串接。

头输入仅hidden[n,64]；监督为真实Cartesian offset旋转到真fraction处切向/左法向后的两维offset/30m。解码时使用原percent head预测fraction处的局部基把mu/sample转回Cartesian米并叠加到预测road位置，fraction只在GPS重建时clip[0,1]。不使用真fraction定位预测GPS。固定fraction/road/point count是真实限制，不能把道路指标或点数相同当新方法成绩。

## 初始化、结构与损失

三组共同trunk Linear64→256/ReLU，复制原dxy_head首层；mean Linear256→2零初始化。仅新trunk/head可训，原encoder/RQ/decoder/percent全部冻结且不在训练图内。regression有17154参数；gaussian多scale Linear256→2（共17668）；ar1再多两个全局rho参数（共17670）。共同参数初始值相同、CPUseed42且不扰乱shuffle RNG。

regression L=mean((mu−y)^2)。gaussian与ar1的sigma=clamp(softplus(raw)+.01,max100/30)，初始5/30（物理sigma0.3–100m）。gaussian rho固定0；ar1每个局部分量rho=.99sigmoid(raw)，初始.1，限制非负。alpha_t=rho^(Δt/city_cadence)，块首alpha=0，Ch cadence10s/Po15s；z_t=(y_t−mu_t)/sigma_t。

L_NLL=mean[0.5(z_t−alpha_t z_(t−1))²/(1−alpha_t²)+log sigma_t+0.5log(1−alpha_t²)+0.5log(2pi)]，含变换Jacobian，块首z_prev=0。总loss只有对应MSE或NLL，权重1；无VQ/重构/蒸馏/辅助目标。每维米制NLL=normalized NLL+log30，只比较概率模型之间的NLL，不与MSE横比。

训练5epoch，每epoch1024/8=128步，总640步；AdamW lr1e−3、wd.01、clip1、恒定LR，无scheduler/earlystop/VAL选epoch，固定最终head。CPU float32、4线程，deterministic_algorithms=False；torch shuffle Generator seed42，每epochrandperm。保存head.pt及SHA、history、原feature/road metadata SHA。独立采样Generator seed42042，每个模型相同VAL顺序，共用同一innovation序列；这是一个固定采样流，不是多训练seed。rho对innovation作递推后输出mu+sigma z。

## 指标与对齐

每个模型同时报告mean与sample GPS点对点二维RMSE，单位米，使用同原native时间锚点；新mean的局部offset RMSE与原Cartesian头RMSE分开。主要分布指标用一次sample（regression sample=mean）。signed lateral通过城市米制几何对每个GPS重新投影到其原assigned road，取最近位置处左法向带符号偏移，按全VAL点等权W1(m)；报告均值/方差。PR-W沿用generation_metrics原定义：经纬度road上的最近投影，再Haversine距离，W1转米；同时报告原HTP8定义及固定bins速度/停车/点数JS。HTP8仅对预测GPS round6，附加物理/局部统计用全精度。不同PR投影定义明确保留，不混称完全相同几何量。

ACF lag1..5只连接同一live road块内相隔k个native观测的lateral偏移；将所有这样的前后值汇总后计算Pearson相关（不先按块去均值），报告pair数及生成/真实相关绝对差。它是观测索引lag，不插值到统一秒网格；时间间隔差异由原time/gap保留，不能泛化为固定秒ACF。生成状态的rho不等于原始lateral观测相关。

道路等级读取同city rn/edge_info.csv（Ch road_type，Po highway_type），逐行geometry必须与feature cache完全相同；缺失为unknown。每等级报告point数、均值、总体方差ddof0及lateral W；不足30点标sparse但不删除。等级仅用于评估分组，不输入head、不用于选择模型。文件SHA记录。

原Cartesian参照和三个新头都共享原opath与point counts，R_Den/R_Pat/点数一致受设定保证。新头相对原Cartesian参照还改变坐标目标、初始化并增加head训练预算，不能把它称严格单因素改善；主要三新头配对控制这些共同改变。采样GPS/targets/features/checkpoint仅留4090，Notion同步聚合指标/方法/原始正负结果。

| 方法组成 | 新local regression | gaussian / ar1 | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | 1024 native整trip，batch8 | 相同 | 否 |
| 视图构造与覆盖范围 | 原完整码与oracle点数/时间 | 相同，无新多视图 | 否 |
| 输入特征与单位 | 冻结hidden64，local目标offset/30m | 相同 | 否 |
| encoder/downsampling | 冻结原CNN/causal context/RQ/decoder；仅新head | 相同主干；增加scale/rho头 | 是，明确参数差 |
| token时间/空间支持 | 原road/RQ4/duration/EMPTY | 相同，token没有变化 | 否 |
| quantizer/codebook | 固定原码与checkpoint | 相同，不重选/不更新 | 否 |
| decoder与输出锚点 | 原fraction+新local mean，oracle native锚点 | 同fraction+local mean/高斯或AR1采样 | 细节分布变 |
| 初始化与冻结模块 | 原trunk复制、mean0、全其它冻结 | 相同共同参数，scale5m/rho.1新增 | 是，新增模块 |
| reconstruction/VQ loss | local MSE1，无VQ | local Gaussian条件NLL1，无VQ | 是，目标函数变 |
| 新增loss与权重 | 无额外辅助loss | scale/Jacobian/AR条件项属于NLL | 是，概率模型 |
| 训练数据与超参数 | 1024/256、5ep640步、seed42 | 完全相同，采样seed42042 | 否 |
| 评估对齐与指标 | native oracle重构、分布/ACF/分等级方差 | 相同，预设配对gate | 否 |


# E-detail 冻结decoder特征提取（头训练之前）

目的：为局部回归/异方差高斯/AR1细节头提供完全相同的冻结输入，避免重训encoder或改变token混入细节头比较。此阶段0优化步、CPU提取；不执行新头训练或完整GPS评价，不是LLM生成结果。后续头训练/评估和流匹配仍待实现，不能把缓存成功算E-detail假设通过。

来源：同健康road RQ local_motion6+aux1 tokenizer checkpoint及已冻结GPU语料，TRAIN1024/VAL256，官方TRAIN中的用户组隔离探索划分，原始20–200点native trip。整trip上游map matching不重新运行，道路共享限制仍在。复用已经存储的四层code，不在CPU重新编码/重新量化，因此避免连续特征提取遇到的CPU/GPU临界码差异。原码来自完整真实GPS，明确不是生成码。

每条原轨迹仍按同road occurrence切分，保留分开的重复road与EMPTY；逐块验证road、EMPTY状态、duration bin与原corpus一致，按trip index/顺序验证。读取原四个ID对应q=sum_l C_l[code_l]，同duration embedding和road特征喂给冻结原decoder。length_state直接由真实native块点数计算CNN三层stride2的lens/parity；不调用encoder/latent。decoder最终每点hidden64通过hook提取，同时保存冻结percent head的累计fraction和原Cartesian dxy head输出（×30m）。mask有效长度必须等于原点数。

因此本诊断明确使用**oracle原始点数/parity、真实时间锚点和完整GPS编码**，不具备H2 token-only生成的独立性。模型全部eval/frozen，no_grad，CPU float32；CPU decoder数值可能与旧GPU reconstruction细微不同，后续baseline必须用同缓存重新评估，不能直接借用旧GPU数字来做小头配对。

路段几何通过原城市等距近似投影为米制（geometry.project，Chengdu原点104.065/30.675，Porto−8.62/41.16，R6371000m）。在真fraction处按弧长获取前向切向t/左法向n，target_local=(dxy_m/30)^T[t,n]，两维为切向/法向标准化偏移；若点投影到端点，切向偏移仍保留。预测fraction处另算basis_pred，供未来小头输出转回米制Cartesian偏移并叠加到预测road位置；不要用真实fraction构建生成位置。几何重复零长段跳过，内部折点选后段，末点选末段。

每live块保存hidden[n,64]、target_local[n,2]、basis_pred[n,2,2]、fraction_pred[n]、baseline_offset_m[n,2]、reference_gps[n,2]、time[n]、road和gap_ratio[n]。gap_ratio首点=1，后点Δt/cadence（Ch10s/Po15s），必须正；后续AR1在每块重置，不能跨块连续。整个cache按train/validation分开，不拟合归一化或阈值，目标仅用于后续TRAIN loss/VAL指标。EMPTY无hidden，不添加伪点或插值。

另外保存原dxy_head首个Linear64→256参数作为未来三头共同trunk初始化；其余原tokenizer/decoder均保持冻结，尚无新参数训练。features.pkl含私有轨迹，只保留4090s；报告仅含样本/块/点计数、SHA、命令/Git、源checkpoint/corpus/cache元数据和0优化步。

| 方法组成 | 原冻结RQ重构 | 本次缓存提取 | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | native整trip与road块 | 相同1024/256 | 否 |
| 视图构造与覆盖范围 | 全trip，无多视图 | 相同原码，不重新编码 | 否 |
| 输入特征与单位 | local6编码后RQ/road/duration | 直接使用原码；新增局部目标/米制坐标基 | 新增训练准备 |
| encoder/downsampling | CNN stride8+causal context | encoder不执行；decoder同权重，真实length/parity | 原码复用 |
| token时间/空间支持 | live road四码+16时长桶，EMPTY | 相同，严格逐块验证 | 否 |
| quantizer/codebook | 冻结RQ32/64/128/256 | 只lookup并求和，不重选码 | 否 |
| decoder与输出时间锚点 | 原模型、真实point counts/time | 同decoder，提hidden64与旧head输出；不做完整GPS评价 | 新增缓存 |
| 初始化与冻结模块 | 已训练best.pt | 全部eval/no_grad冻结，首层仅保存待用 | 否 |
| reconstruction/VQ loss | 原训练定义 | 不计算优化loss，0更新 | 不适用 |
| 新增loss与权重 | 无 | 无；新头未训练 | 不适用 |
| 训练数据与超参数 | 同源数据/seed42 | batch8 CPU提取，seed42，0epoch/step | 无训练 |
| 评估对齐与指标 | oracle GPS重构 | 码/road/duration/mask/索引对齐与计数SHA | 仅工程准备 |

输出为artifacts/detail_features/detail_features_{city}_seed42，命令CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.detail_data --corpus artifacts/language_data/{city}_road_seed42 --output artifacts/detail_features/detail_features_{city}_seed42。具体头数学定义见detail_head_implementation，头训练方案必须另行冻结后启动。


# H2快速生成闭环：启动前方法（2026-11-13）

按用户指令不复现HTP，不做多seed。先补road8绝对local_motion+aux1新方案对照，再做给定路线G-only。这里的road8是新模型按路段截断的最多8点块，不能称原HTP E3-a；因此本轮不宣称原H2相对HTP门槛已满足。既有E-quant/H3失败配置不进入SFT主候选。

## Tokenizer切分对照

baseline为`artifacts/pilot/{city}_road_motion_aux_seed42`，训练Git `571052ee51cfeb9009dc57d4aced18d0d81b5436`；新配置`configs/pilot_{city}_road8_motion_aux.json`只改mode road→road8以及运行名称/路径。保持同cache、seed42、local_motion、无块位置、RQ4、aux1以及全部训练超参。两个城市各一run。这个对照用于后续生成消融，没有单独为重构提升选择SFT配置的门槛；记录GPS/沿路/offset RMSE、token数、逐层PPL/used/maxshare。后续按相同SFT优化步数与相同max_new_tokens上限报告实际token/耗时，不能声称实际计算量或平均token完全相同。

数据沿用official TRAIN中5%用户留出，split seed20261113，1024训练/256验证；20–200点，验证用户与训练不交叉，城市内道路重叠；未用official TEST样本。Parquet batch扫描可能经过test字节但记录被排除。GPS经固定城市原点等距投影到米，静态地图坐标按城市bounds归一化。输入6维[fraction, dx/30, dy/30, log1p(v)/log31, log1p(dt)/log31, valid]，v m/s、dt秒，首点v/dt/valid=0。多视图不适用；仅native。

路段occurrence保持cpath顺序和非连续重访；无观测点路段EMPTY，road8对每个非空occurrence按连续索引8点切，末块保留余点。每点拥有[t_i,t_{i+1})，最后点延长城市cadence（成都10s/Porto15s）；块支持为首点至末点拥有区间末端。不是道路真实行驶时间。

encoder沿用CNN ch64/[1,2,2,4]、2res+attention、3次stride2，mask mean256→64，2层64维4head FF256块间因果Transformer，不加块位置。RQ4词表32/64/128/256，距离及STE沿用vendor，beta=.25；仅TRAIN前4096块latent依次MiniBatchKMeans初始化（seed42,n_init1,batch1024,max_iter50）。一个非空块4个pattern ID+1时长16桶（1..3600秒geomspace），完整语法`<traj><seg><road_r><a_i><b_j><c_k><d_l><dur_m>…<end>`；EMPTY为seg+road+empty。

tokenizer训练decoder将q64投影256+durationEmbedding256并重复ceil(n/8)+位置；仅当前road的原128维Node2Vec+道路几何线性/mean+4层road Transformer。原CNN decoder，fraction增量head64→128→1，xy/30 head64→256→2。训练/原重构评估用真实点数/parity和原锚点；fraction累加后clip[0,1]插道路并加xy米offset、反投影GPS。aux q64→64SiLU→2，预测duration-weighted meanv/15和stop(v≤.5m/s)fraction；后向区间(t[i−1],t[i]]归端点块。loss=MSE_fraction+MSE_xy+RQloss+1*MSE_aux，两维aux元素平均，零时长块排除。所有模块从头训练，road embedding可训，未冻模块。float32, AdamW1e−4/wd.01,batch8,5epochs,clip1,cosine到1e−5,4CPUthreads；deterministic=False；best=最小验证GPS RMSE，同验证探索集。

| 方法组成 | road baseline | road8对照 | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | 整trip minibatch/路段块 | 整trip minibatch/路段内≤8点块 | 块变化 |
| 视图构造与覆盖范围 | native全trip | 相同 | 否 |
| 输入特征与单位 | local6，米/秒 | 相同 | 否 |
| encoder/downsampling | CNN stride8+causal block Transformer | 相同网络；块数量变化 | 无架构变化 |
| token 时间/空间支持 | road occurrence实际观测支持 | occurrence内8点支持，末块余数 | 是 |
| quantizer/codebook | RQ32/64/128/256，TRAIN kmeans | 相同配置、不同分块训练latent | 训练样本变化 |
| decoder 与输出时间锚点 | 训练/原重构真实点数锚点 | 相同；新生成另述 | 否 |
| 初始化与冻结模块 | seed42从头、全训 | 相同策略 | 否 |
| reconstruction/VQ loss | fraction+xy+RQ | 相同 | 否 |
| 新增 loss 与权重 | motion aux1 | 相同 | 否 |
| 训练数据与超参数 | 同cache1024/256、5ep batch8 | 相同 | 否 |
| 评估对齐与指标 | oracle重构、token数、code健康 | 相同；后续单独生成指标 | 否 |

## 冻结语料和真正生成的解码

从上述best.pt冻结提取TRAIN1024/VAL256，每sample保存原index/traj_id、条件、答案token序列；不更新模型、不在提取阶段解码GPS。训练/验证分别生成，语法验证每条。完整语料只存远端，报告保存cache/checkpoint/corpus SHA和两个Git（提取/训练）、城市、mode、每split长度统计。输入条件严格allowlist=city、出发本地时间ISO（成都Asia/Shanghai、PortoEurope/Lisbon）、weekday/weekend、trip_type、真实完整cpath；不给结束时间/观测点数/EMPTY掩码/时长/pattern。给定路线与类型是本任务允许的条件，不用于理解任务。

解码接口`decode_trajectory(text,model,road_wkt,city,mode)`无参考轨迹参数，不调用encoder。查码本得到q，时长桶中心D决定n=max(1,round(D/cadence))，road裁到200，road8裁到8，报告裁剪数。按n计算全部CNN parity。生成时间为block累计D+arange(n)*cadence，前后块直接拼接；EMPTY无点且不额外增加时间（其区间已算在前一观测块）。只有生成时间用于速度。仍使用静态当前road几何/embedding条件；fraction超界先报告再按既有decode clip，横向offset不裁。没有真实时间插值的生成指标。真实目标token解码可作为oracle codec参照，明确不是生成性能。

给定路线语法必须依序覆盖每个route occurrence；road每occurrence一个块；road8可选择重复当前road，最多全局24个额外块（固定数据上限200/8−1），不读取每条真实点数。EMPTY可生成但至少一个非空块；不允许同一occurrence EMPTY和非空混合。生成合法路序属于语法约束，不能作为学会路线选择的证据。

## 新词表与LoRA契约

Qwen3-1.7B来自3090已有目录，12文件SHA列于`reports/qwen3_1.7b_source.sha256`且4090逐项校验通过。未获得原HF Git revision，不臆测。词表新增全部city road ID、480 RQ ID、16时长及4marker，每个都验证单token。以tokenizer原长度判定新ID（可能落在原模型预留padding词行里），所有新ID统一N(0,.02),seed1042；resize mean_resizing=False，输入/output先tie。PEFT0.19.1 `trainable_token_indices={'embed_tokens':new_ids}`自动绑输出行，LoRA r16/alpha32/dropout.05覆盖q/k/v/o/gate/up/down。base frozen，仅LoRA和新词行可训；新词行是替换权重，不是加法残差。`ensure_weight_tying=False`用于LoRA模块参数，与TrainableTokensWrapper内部自动tie机制不同；单测验证未出现在input的新ID获得output梯度、旧词行冻结、新行单一参数、adapter重载恢复logits。

chat template enable_thinking=False，直接拼prompt IDs+answer IDs+native EOS，prompt和pad标签−100；不做字符串定位或截断。后续SFT/GPS生成预算与具体门槛随配置另行预注册，提交后运行。当前此方法文档只授权已明确的切分对照与冻结提取，不提前宣称未运行的SFT结果。

冻结提取相对训练的12项差异：sample/视图/input/encoder/token/quantizer同所选checkpoint；decoder未执行；初始化为best.pt且全冻结；rec/VQ/aux loss均不优化；同cache1024/256,batch8,seed42无optimizer；评估为语法覆盖和token长度，非重构/任务改善。具体每run报告仍展开完整表。
