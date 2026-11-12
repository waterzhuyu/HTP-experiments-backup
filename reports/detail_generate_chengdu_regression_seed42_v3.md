# detail_generate_chengdu_regression_seed42_v3

状态：completed。冻结LLM实际生成token的细节头重解码；不输入真实点数/时间或encoder

Git：5b0ea676a4526c0dd2c38b669e97442418afb376

输出：`artifacts/detail_generation/detail_generate_chengdu_regression_seed42_v3`（4090s）

```bash
cd /workspace/guozuyu/HTP-hierarchical-tokenizer
CUDA_VISIBLE_DEVICES=7 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.detail_generation --config configs/detail_generate_chengdu_regression_seed42_v3.json
```

## 解析配置与结果

```json
{
  "run": {
    "experiment_id": "detail_generate_chengdu_regression_seed42_v3",
    "kind": "detail_generated_pilot",
    "city": "chengdu",
    "head": "regression",
    "seed": 42,
    "sample_seed": 42042,
    "source": "artifacts/language/sft_chengdu_road_seed42",
    "head_run": "artifacts/detail/detail_chengdu_regression_seed42",
    "output": "artifacts/detail_generation/detail_generate_chengdu_regression_seed42_v3",
    "road_info": "/workspace/guozuyu/htp_data/traj_data/chengdu/rn/edge_info.csv",
    "device": "cuda",
    "status": "completed",
    "git_revision": "5b0ea676a4526c0dd2c38b669e97442418afb376",
    "source_run": {
      "experiment_id": "sft_chengdu_road_seed42",
      "kind": "h2_given_route_g_only_pilot",
      "city": "chengdu",
      "seed": 42,
      "base_model": "/workspace/guozuyu/htp_models/Qwen3-1.7B",
      "corpus": "artifacts/language_data/chengdu_road_seed42",
      "output": "artifacts/language/sft_chengdu_road_seed42",
      "train_size": 1024,
      "val_size": 64,
      "generation_samples": 64,
      "epochs": 1,
      "accumulation_steps": 8,
      "learning_rate": 0.0002,
      "max_context": 4096,
      "max_new_tokens": 2048,
      "git_revision": "0088e0507002e0153dbc9146ee06898e9ead3f87",
      "status": "completed",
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
      "corpus_sha256": "9d6b89f2c407dfbe41287c85cf842433275bf8742067d0ec8f4d9353664f1a4b",
      "cuda_visible_devices": "5",
      "torch_version": "2.12.1+cu130",
      "deterministic_algorithms": false,
      "base_file_manifest_sha256": "a3ae656ec42b2fd03262c7e3bd0b4ca0c12cc0443bfe2499c55e33152a814a48",
      "prompt_mask": "All prompt and pad tokens -100; answer and native EOS supervised",
      "generation_seed": 42,
      "base_weights_frozen": true,
      "precision": "BF16 base/forward; FP32 trainable adapter/token rows and optimizer states",
      "vocabulary": {
        "original_model_vocab": 151936,
        "expanded_vocab": 191672,
        "new_token_count": 40003,
        "embedding_init_seed": 1042
      },
      "trainable_parameters": 99358720,
      "total_parameters": 1901313024,
      "max_train_sequence": 802,
      "max_val_sequence": 718,
      "elapsed_seconds": 1177.8428849726915
    },
    "head_training_run": {
      "experiment_id": "detail_chengdu_regression_seed42",
      "kind": "detail_head_pilot",
      "city": "chengdu",
      "head": "regression",
      "seed": 42,
      "sample_seed": 42042,
      "features": "artifacts/detail_features/detail_features_chengdu_seed42",
      "output": "artifacts/detail/detail_chengdu_regression_seed42",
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
      "trainable_parameters": 17154,
      "elapsed_seconds": 13.809536231681705
    },
    "generated_sha256": "6460ad060f89d2c84a225460706e4551a08863a3078102d0faa999b3dd6cd52c",
    "head_sha256": "252b1bf2a33f39ce6c3016636f160a106a9245112af197c1598a6cf3d6894fd6",
    "head_device": "cpu",
    "cuda_visible_devices": "7",
    "precision": "float32",
    "torch_version": "2.12.1+cu130",
    "optimizer_steps": 0,
    "source_baseline_tolerance_m": 0.01,
    "reference_scope": "Full native validation records are accessed only after text-only GPS decoding",
    "elapsed_seconds": 7.393498603254557
  },
  "metrics": {
    "proposed": {
      "distribution": {
        "htp8": {
          "T_Dist": 0.00272277768808522,
          "S_Dist": 0.02061764941371854,
          "Radius": 0.001551595568216236,
          "G_Den": 0.7063846339644553,
          "G_Pat": 0.23048327137546468,
          "R_Den": 0.7856165335340124,
          "R_Pat": 0.42914979757085026,
          "PR_Dist": 0.1908744908772706
        },
        "physical": {
          "speeds_js_fixed": 0.1020938226277347,
          "max_stop_js_fixed": 0.03478330811445668,
          "counts_js_fixed": 0.05815264670637262,
          "pr_wasserstein_m": 6.395290622866867,
          "pr_real_mean_m": 7.4318611318431165,
          "pr_generated_mean_m": 1.0369109262547986,
          "mean_generated_points": 51.75,
          "mean_real_points": 58.828125,
          "generated_speed_over_60mps_fraction": 0.031096059113300493,
          "generated_out_of_bounds_fraction": 0.0
        },
        "samples": 64,
        "metric_alignment": "Unaligned population distributions of generated GPS; HTP8 rounds generated GPS to six decimals, no reference point counts or timestamps used for decoding",
        "road_metric_caveat": "Generated opath at generated points, so EMPTY choices affect density; emitted complete route is given and grammar-enforced"
      },
      "signed_lateral_wasserstein_m": 6.806085209905646,
      "lateral_real": {
        "points": 3765,
        "mean_m": 0.882475789276592,
        "variance_m2": 119.44941331820888,
        "within_road_run_acf": {
          "1": {
            "pairs": 2443,
            "correlation": 0.8674187806051589
          },
          "2": {
            "pairs": 1618,
            "correlation": 0.7676332806845145
          },
          "3": {
            "pairs": 1100,
            "correlation": 0.7190364631977778
          },
          "4": {
            "pairs": 749,
            "correlation": 0.6705228743552613
          },
          "5": {
            "pairs": 520,
            "correlation": 0.6245398550358813
          }
        },
        "road_class": {
          "['primary', 'trunk']": {
            "points": 8,
            "sparse": true,
            "mean_m": 3.57472228763426,
            "variance_m2": 4.937056402862136
          },
          "['residential', 'unclassified']": {
            "points": 9,
            "sparse": true,
            "mean_m": 2.5473109406451235,
            "variance_m2": 54.0932342887424
          },
          "living_street": {
            "points": 7,
            "sparse": true,
            "mean_m": 43.39831414758821,
            "variance_m2": 409.7652467738805
          },
          "primary": {
            "points": 1532,
            "sparse": false,
            "mean_m": 1.9810416192715912,
            "variance_m2": 109.84683343101892
          },
          "primary_link": {
            "points": 17,
            "sparse": true,
            "mean_m": 0.9300360926225189,
            "variance_m2": 88.94292989618236
          },
          "residential": {
            "points": 139,
            "sparse": false,
            "mean_m": -1.0136117780677312,
            "variance_m2": 85.6180932012112
          },
          "secondary": {
            "points": 755,
            "sparse": false,
            "mean_m": 1.2023895309909325,
            "variance_m2": 158.66352730581065
          },
          "secondary_link": {
            "points": 24,
            "sparse": true,
            "mean_m": 4.829481214070228,
            "variance_m2": 67.20865250489514
          },
          "tertiary": {
            "points": 703,
            "sparse": false,
            "mean_m": -1.1706143026282578,
            "variance_m2": 124.54140984754983
          },
          "tertiary_link": {
            "points": 33,
            "sparse": false,
            "mean_m": 2.3756104824558166,
            "variance_m2": 65.7837864551928
          },
          "trunk": {
            "points": 401,
            "sparse": false,
            "mean_m": -0.12191369063636481,
            "variance_m2": 61.42792836722377
          },
          "trunk_link": {
            "points": 69,
            "sparse": false,
            "mean_m": -0.7806125932309322,
            "variance_m2": 70.8311143982049
          },
          "unclassified": {
            "points": 68,
            "sparse": false,
            "mean_m": -1.751177112529028,
            "variance_m2": 63.92452717564189
          }
        }
      },
      "lateral_generated": {
        "points": 3312,
        "mean_m": 1.011265542756842,
        "variance_m2": 0.5822248929329388,
        "within_road_run_acf": {
          "1": {
            "pairs": 2119,
            "correlation": 0.8077430573243621
          },
          "2": {
            "pairs": 1214,
            "correlation": 0.7805087244701567
          },
          "3": {
            "pairs": 652,
            "correlation": 0.8117518978185715
          },
          "4": {
            "pairs": 445,
            "correlation": 0.7648877930220035
          },
          "5": {
            "pairs": 238,
            "correlation": 0.8402448256648006
          }
        },
        "road_class": {
          "['primary', 'primary_link']": {
            "points": 2,
            "sparse": true,
            "mean_m": 0.7367194890908718,
            "variance_m2": 0.016873524449483708
          },
          "['residential', 'unclassified']": {
            "points": 3,
            "sparse": true,
            "mean_m": 1.5348070860489147,
            "variance_m2": 0.00550679814209712
          },
          "living_street": {
            "points": 3,
            "sparse": true,
            "mean_m": 1.191058635738144,
            "variance_m2": 0.0080317382100821
          },
          "primary": {
            "points": 1221,
            "sparse": false,
            "mean_m": 1.0093586436223225,
            "variance_m2": 0.513396472639583
          },
          "primary_link": {
            "points": 31,
            "sparse": false,
            "mean_m": 0.7070702069108399,
            "variance_m2": 0.11412290141039136
          },
          "residential": {
            "points": 159,
            "sparse": false,
            "mean_m": 1.0021850408090591,
            "variance_m2": 0.3924491087627742
          },
          "secondary": {
            "points": 748,
            "sparse": false,
            "mean_m": 1.1095343405535885,
            "variance_m2": 0.7370967205190225
          },
          "secondary_link": {
            "points": 27,
            "sparse": true,
            "mean_m": 1.1185906827197953,
            "variance_m2": 0.22271506239539207
          },
          "tertiary": {
            "points": 665,
            "sparse": false,
            "mean_m": 0.9662631163718668,
            "variance_m2": 0.7291458098781772
          },
          "tertiary_link": {
            "points": 17,
            "sparse": true,
            "mean_m": 0.821205016436573,
            "variance_m2": 0.17340790976849446
          },
          "trunk": {
            "points": 287,
            "sparse": false,
            "mean_m": 0.9203956360629167,
            "variance_m2": 0.33921516624352166
          },
          "trunk_link": {
            "points": 56,
            "sparse": false,
            "mean_m": 0.9418105139200568,
            "variance_m2": 0.9697948387817019
          },
          "unclassified": {
            "points": 93,
            "sparse": false,
            "mean_m": 0.993687210081425,
            "variance_m2": 0.24177800782707864
          }
        }
      },
      "acf_absolute_error": {
        "1": 0.05967572328079673,
        "2": 0.012875443785642204,
        "3": 0.09271543462079368,
        "4": 0.09436491866674224,
        "5": 0.21570497062891936
      },
      "alignment": "Unaligned distributions; ACF within contiguous same-road observation runs, separately in each population; no pointwise GPS RMSE"
    },
    "frozen_cartesian_baseline": {
      "distribution": {
        "htp8": {
          "T_Dist": 0.00272277768808522,
          "S_Dist": 0.0206001270978216,
          "Radius": 0.001551595568216236,
          "G_Den": 0.7074974647198354,
          "G_Pat": 0.2058823529411765,
          "R_Den": 0.7856165335340124,
          "R_Pat": 0.42914979757085026,
          "PR_Dist": 0.09964183751154887
        },
        "physical": {
          "speeds_js_fixed": 0.10230138879321059,
          "max_stop_js_fixed": 0.05823554159352897,
          "counts_js_fixed": 0.05815264670637262,
          "pr_wasserstein_m": 4.935429443853553,
          "pr_real_mean_m": 7.4318611318431165,
          "pr_generated_mean_m": 2.4964316879895647,
          "mean_generated_points": 51.75,
          "mean_real_points": 58.828125,
          "generated_speed_over_60mps_fraction": 0.031096059113300493,
          "generated_out_of_bounds_fraction": 0.0
        },
        "samples": 64,
        "metric_alignment": "Unaligned population distributions of generated GPS; HTP8 rounds generated GPS to six decimals, no reference point counts or timestamps used for decoding",
        "road_metric_caveat": "Generated opath at generated points, so EMPTY choices affect density; emitted complete route is given and grammar-enforced"
      },
      "signed_lateral_wasserstein_m": 4.978136508340967,
      "lateral_real": {
        "points": 3765,
        "mean_m": 0.882475789276592,
        "variance_m2": 119.44941331820888,
        "within_road_run_acf": {
          "1": {
            "pairs": 2443,
            "correlation": 0.8674187806051589
          },
          "2": {
            "pairs": 1618,
            "correlation": 0.7676332806845145
          },
          "3": {
            "pairs": 1100,
            "correlation": 0.7190364631977778
          },
          "4": {
            "pairs": 749,
            "correlation": 0.6705228743552613
          },
          "5": {
            "pairs": 520,
            "correlation": 0.6245398550358813
          }
        },
        "road_class": {
          "['primary', 'trunk']": {
            "points": 8,
            "sparse": true,
            "mean_m": 3.57472228763426,
            "variance_m2": 4.937056402862136
          },
          "['residential', 'unclassified']": {
            "points": 9,
            "sparse": true,
            "mean_m": 2.5473109406451235,
            "variance_m2": 54.0932342887424
          },
          "living_street": {
            "points": 7,
            "sparse": true,
            "mean_m": 43.39831414758821,
            "variance_m2": 409.7652467738805
          },
          "primary": {
            "points": 1532,
            "sparse": false,
            "mean_m": 1.9810416192715912,
            "variance_m2": 109.84683343101892
          },
          "primary_link": {
            "points": 17,
            "sparse": true,
            "mean_m": 0.9300360926225189,
            "variance_m2": 88.94292989618236
          },
          "residential": {
            "points": 139,
            "sparse": false,
            "mean_m": -1.0136117780677312,
            "variance_m2": 85.6180932012112
          },
          "secondary": {
            "points": 755,
            "sparse": false,
            "mean_m": 1.2023895309909325,
            "variance_m2": 158.66352730581065
          },
          "secondary_link": {
            "points": 24,
            "sparse": true,
            "mean_m": 4.829481214070228,
            "variance_m2": 67.20865250489514
          },
          "tertiary": {
            "points": 703,
            "sparse": false,
            "mean_m": -1.1706143026282578,
            "variance_m2": 124.54140984754983
          },
          "tertiary_link": {
            "points": 33,
            "sparse": false,
            "mean_m": 2.3756104824558166,
            "variance_m2": 65.7837864551928
          },
          "trunk": {
            "points": 401,
            "sparse": false,
            "mean_m": -0.12191369063636481,
            "variance_m2": 61.42792836722377
          },
          "trunk_link": {
            "points": 69,
            "sparse": false,
            "mean_m": -0.7806125932309322,
            "variance_m2": 70.8311143982049
          },
          "unclassified": {
            "points": 68,
            "sparse": false,
            "mean_m": -1.751177112529028,
            "variance_m2": 63.92452717564189
          }
        }
      },
      "lateral_generated": {
        "points": 3312,
        "mean_m": -0.2534185918395066,
        "variance_m2": 13.248550008366704,
        "within_road_run_acf": {
          "1": {
            "pairs": 2119,
            "correlation": 0.9798639846619036
          },
          "2": {
            "pairs": 1214,
            "correlation": 0.9659670840917484
          },
          "3": {
            "pairs": 652,
            "correlation": 0.9604086997317994
          },
          "4": {
            "pairs": 445,
            "correlation": 0.9454933883593293
          },
          "5": {
            "pairs": 238,
            "correlation": 0.9196173055184778
          }
        },
        "road_class": {
          "['primary', 'primary_link']": {
            "points": 2,
            "sparse": true,
            "mean_m": 0.1776388831807632,
            "variance_m2": 0.0944970819500186
          },
          "['residential', 'unclassified']": {
            "points": 3,
            "sparse": true,
            "mean_m": 0.8492134852187337,
            "variance_m2": 0.12905485560086513
          },
          "living_street": {
            "points": 3,
            "sparse": true,
            "mean_m": -0.6379606309567187,
            "variance_m2": 4.383567873704673
          },
          "primary": {
            "points": 1221,
            "sparse": false,
            "mean_m": -0.5517687838515931,
            "variance_m2": 11.239088830032749
          },
          "primary_link": {
            "points": 31,
            "sparse": false,
            "mean_m": 0.44453614176825845,
            "variance_m2": 4.091129029021373
          },
          "residential": {
            "points": 159,
            "sparse": false,
            "mean_m": 0.2237165262312336,
            "variance_m2": 12.048501126563862
          },
          "secondary": {
            "points": 748,
            "sparse": false,
            "mean_m": -0.03482334400409261,
            "variance_m2": 18.470905425719586
          },
          "secondary_link": {
            "points": 27,
            "sparse": true,
            "mean_m": -0.6636256876594894,
            "variance_m2": 5.168005328494793
          },
          "tertiary": {
            "points": 665,
            "sparse": false,
            "mean_m": -0.3233781754083971,
            "variance_m2": 12.75372933971877
          },
          "tertiary_link": {
            "points": 17,
            "sparse": true,
            "mean_m": 0.7522010855218517,
            "variance_m2": 6.425728007680389
          },
          "trunk": {
            "points": 287,
            "sparse": false,
            "mean_m": -0.1291644062282065,
            "variance_m2": 11.331873139504259
          },
          "trunk_link": {
            "points": 56,
            "sparse": false,
            "mean_m": 0.659156774586557,
            "variance_m2": 21.803950192760738
          },
          "unclassified": {
            "points": 93,
            "sparse": false,
            "mean_m": 0.32719304086933015,
            "variance_m2": 8.310753616159767
          }
        }
      },
      "acf_absolute_error": {
        "1": 0.11244520405674474,
        "2": 0.19833380340723383,
        "3": 0.24137223653402162,
        "4": 0.274970514004068,
        "5": 0.2950774504825965
      },
      "alignment": "Unaligned distributions; ACF within contiguous same-road observation runs, separately in each population; no pointwise GPS RMSE"
    },
    "successful": 64,
    "requested": 64,
    "source_baseline_max_drift_m": 0.0,
    "mean_generated_tokens": 156.34375,
    "source_mean_generation_seconds": 12.061523435811978,
    "original_llm_runtime_not_remeasured": true,
    "sample_seed": 42042,
    "elapsed_seconds": 7.393498603254557
  },
  "command": "CUDA_VISIBLE_DEVICES=7 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.detail_generation --config configs/detail_generate_chengdu_regression_seed42_v3.json",
  "output": "artifacts/detail_generation/detail_generate_chengdu_regression_seed42_v3",
  "kind": "冻结LLM实际生成token的细节头重解码；不输入真实点数/时间或encoder"
}
```

## 方法差异

# E-detail：真实生成token上的冻结细节头验证（运行前）

oracle-count首轮已观察到随机头改善横向分布，但速度/停车分布变差、ACF误差仍大。本轮检验这些小头在真正生成的token/点数下能否迁移；不重训tokenizer、LLM或细节头，不增加训练seed。两城各regression/Gaussian/AR(1)共6次CPU评估。源为同城`sft_{city}_road_seed42`已保存64条成功生成，使用原顺序和generated_text，三臂使用完全相同文本字节/SHA，不重新抽样LLM。

## 无reference的解码接口

`decode_detail(text,model,road_wkt,city,head,generator)`唯一输入为生成token、冻结模型、静态道路/城市和固定采样RNG。原`decode_trajectory`保持不变：每live road occurrence，duration桶中心秒除城市cadence后round，至少1点、最多200；从生成点数计算decoder各层length/parity，查RQ32/64/128/256码本，从生成road ID读取冻结道路embedding/静态geometry、duration embedding，进入原decoder。EMPTY不产生GPS，支持秒数已经包含在前一个live块。Chengdu10秒、Porto15秒锚点；块起点按duration桶中心累计；无原始GPS、time、count、encoder调用。

用forward hook读取同一次decoder的逐点hidden64和原percent_head增量；cumsum为fraction，重构时clip[0,1]。每个头在同hidden上产生局部切向/法向偏移（单位30m），方向基按**生成fraction**在米投影道路上确定；加到该fraction道路位置，再转lon/lat。独立高斯每点采样；AR(1)每live块重置，点间gap/cadence=1；固定独立CPU generator seed42042，按trip/块/点顺序产生一次采样，不是多seed训练。局部回归仅均值。细节头checkpoint的SHA、训练Git/配置、源feature/corpus SHA全部写入run。

CPU重放原Cartesian decoder作为共同参考；对每条验证point_counts/opath/relative_time/emitted_route与已保存GPU结果完全相同，GPS最大米误差≤0.01（1cm）。这是预设数值容差，失败保留运行并调查，不自动放宽。CPU浮点/六位GPS取整可能改变少量分桶，因此配对采用同次CPU重放baseline；原GPU指标也保留在源run。实际LLM token数及原耗时只引用一次，CPU解码评估总耗时另记，不冒充重新测得的LLM速度。

## 训练与评估

本轮0优化步、无loss、无初始化更新；所有模块eval/frozen，CPU float32、4线程。每头来自上一轮TRAIN1024、640步、seed42、最终checkpoint；没有VAL选epoch。头的训练特征使用oracle原始点数/parity，而这里用生成点数，存在明确训练/推理长度分布差异。训练具体初始化、损失、σ/ρ约束、参数量见detail_training_method，不把三个头的架构和目标差异隐藏。

只有完成text-only GPS解码后才按index取VAL64原始完整reference计分。真实/生成点数不强制相同，不插值、不按真实时间对齐、不报pointwise RMSE。报告原8指标（生成GPS只为该8指标round6），全精度速度/停车/长度JS、PR-W、越界/超速。横向偏移：各自GPS投影到各自opath指定道路最近点，取左法向有符号米；比较总体Wasserstein、均值/方差及道路等级分组方差。道路geometry需与cache逐项相等，road_type/highway_type只用于评估，n<30组标记稀疏，不删除。

ACF：真实/生成分别按**连续相同opath观测段**划分，lag1..5只在段内配对，拼接所有配对后Pearson，不去各段均值，按点索引而非固定秒，不能跨两总体一一对齐。该定义可能合并无观测间隙隔开的同road occurrence，区别于oracle-feature块划分，报告中明确命名within_road_run_acf。两侧各自报告pair数；无方差时null，不把null算好结果。

## 预设迁移gate

先固定再运行：Gaussian相对局部regression的横向W和PR-W各下降至少5%，**同时速度JS和停车JS各不增加超过5%**；AR(1)相对Gaussian的ACF1绝对误差下降至少5%，横向W/PR-W/速度JS/停车JS各不增加超过5%；都要求64/64有效。relative=(new−old)/max(abs(old),1e−9)。不适用oracle mean-GPS保护项，因为本轮无点对齐。该迁移门槛比oracle局部分布gate增加物理保护，依据已知oracle风险预先设定，不混同为原计划的HTP比较。原Cartesian参考仅描述性，不作为相同训练预算的因果对照。

| 方法组成 | 局部regression / Gaussian配对baseline | Gaussian / AR(1)迁移臂 | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | 同64条冻结LLM生成完整trip | 相同文本/顺序 | 否 |
| 视图构造与覆盖范围 | 无多视图，生成完整trip | 相同 | 否 |
| 输入特征与单位 | 生成road/RQ4/duration→hidden64 | 相同 | 否 |
| encoder/downsampling | 不调用encoder，同冻结上采样decoder | 相同 | 否 |
| token时间/空间支持 | 同road occurrence和duration生成点数 | 相同 | 否 |
| quantizer/codebook | 冻结RQ，仅lookup | 相同 | 否 |
| decoder与输出时间锚点 | 同fraction/生成锚点；局部μ或独立采样 | Gaussian随机σ / AR(1)相关噪声 | 细节头变化 |
| 初始化与冻结模块 | 加载上一轮各自最终head，全部冻结 | 相同加载策略，不同已训练head | 是 |
| reconstruction/VQ loss | 本轮无优化 | 相同 | 不适用 |
| 新增loss与权重 | 本轮无loss；原head为MSE/Gaussian NLL | 原head为Gaussian/AR NLL | 训练目标不同，已记录 |
| 训练数据与超参数 | 本轮0步，源head同1024/640步 | 相同，参数数按头不同 | 是 |
| 评估对齐与指标 | 无点对齐的分布/段内ACF/物理gate | 相同 | 否 |

已知完整route由条件提供并由语法强制，不能据道路指标证明路线选择能力。本轮不做flow matching；那是单独待做的容量对照，也不把它预称为数学上界。

## 首次加载失败后的修正

首批6次在head checkpoint载入前失败：保存的resolved config含`torch.__version__`的TorchVersion字符串子类，weights_only加载器拒绝。未生成任何GPS、未修改任何权重；保留原目录/日志并补全失败元数据。修正仅在严格加载上下文中允许已知TorchVersion元数据类型，不启用任意pickle加载；新增使用真实torch版本类型的save/reload回归测试。新配置后缀`_v2`仅改变experiment_id和output，训练源/生成文本/采样RNG/门槛均不变；旧6次失败继续入板。

## v2数值检查失败后的设备对齐

v2六组在1cm预设重放校验处停止，均保留。首条定位：Chengdu CPU相对原GPU最大3.289cm，Porto1.134cm；同checkpoint CUDA重放两城首条均逐坐标完全一致，point_counts相同。**不放宽1cm门槛**。v3显式device=cuda恢复原decoder设备；小头仍在CPU float32计算（hidden复制CPU）并用CPU generator42042，保持与训练实现一致。6组顺序共用空闲GPU7，不与LLM计时生成同卡并行。输出后缀_v3；除decoder设备/版本标记外，checkpoint/源文本/采样RNG/质量gate不变。每条都验证同一1cm容差并报告source_baseline_max_drift_m；这次参考是GPU重放而非上文原计划的CPU参考。GPU小时时长按本次整run保守记账，不假称重新生成LLM文本。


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
