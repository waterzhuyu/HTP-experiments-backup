# htp_chengdu_full_seed42

状态：completed。Git：a1bcba9a3fb217655087647f528b9b0c19391f6f。

RQ训练/工程检查记录；完整SFT、生成及表1比较尚需另行完成。

## 完整运行记录

```json
{
  "experiment_id": "htp_chengdu_full_seed42",
  "run": {
    "experiment_id": "htp_chengdu_full_seed42",
    "status": "completed",
    "city": "chengdu",
    "git_revision": "a1bcba9a3fb217655087647f528b9b0c19391f6f",
    "upstream_revision": "66b5f0ccb4b685d5a75729c5ae7e1e8b81b68d75",
    "started_utc": "2026-11-13T00:42:13.740318+00:00",
    "seed": 42,
    "command": "/workspace/guozuyu/HTP-full-reproduction-20261113/src/htp_reproduction/train_stage1.py --city chengdu --exp-name htp_chengdu_full_seed42 --seed 42 --expected-world-size 4 --data-dir artifacts/data_v2",
    "cuda_visible_devices": "4,5,6,7",
    "world_size": 4,
    "smoke_steps": 0,
    "scope": "full Notion stage0 RQ-VAE",
    "torch_version": "2.7.1+cu126",
    "cuda_version": "12.6",
    "precision": "bf16 autocast, FP32 parameters",
    "output": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/htp_chengdu_full_seed42",
    "cudnn_deterministic": false,
    "cudnn_benchmark": false,
    "data_preparation": {
      "experiment_id": "full_prepare_chengdu_v2",
      "status": "completed",
      "git_revision": "c153edd91fde4b1ffa6ce37e29a252e9386998be",
      "city": "chengdu",
      "split_seed": 20261113,
      "command": "/workspace/guozuyu/HTP-full-reproduction-20261113/src/htp_reproduction/prepare.py --city chengdu --output artifacts/data_v2/chengdu --experiment-id full_prepare_chengdu_v2",
      "source": "/workspace/guozuyu/htp_data/traj_data/chengdu",
      "output": "artifacts/data_v2/chengdu",
      "started_utc": "2026-11-13T00:33:32.497822+00:00",
      "gpu_hours": 0,
      "scope": "Full official TRAIN minus 5% user groups; full official TEST. No subsampling.",
      "source_sha256": {
        "traj.parquet": "73937a301e74f74465dd69bba51f8837d64f35586dbd3459e97cc4bf4df9cd92",
        "traj_rel_info.parquet": "004bbfc41d1e5dfe6d90b616973d818c92b5877881a9618afac6dbcd9cdde714",
        "train_index.npy": "fa665ad3172973ffe9c31c4cd65cc577fd9e0d5a4373e0afc49f479018fc38e4",
        "test_index.npy": "bd626a93a0561b037b18561a68c68cf9de3fb45d83ce23ca5478850c5191c049",
        "rn/edge_info.csv": "8563096dc9d7a98599c48e95693f59f8e6b4553f7a5e213ffaef0d8dd551f39d",
        "rn/edge_graph.csv": "b72d8941e45256ea363407a60722d6ec4b28f20b1cfd43a9ec873c0976311402",
        "road_emb_128d.pt": "40ea1f4248cbb6f71ad4cb6ed3df3796820ef7226b53c0c871578b20a127e7ad",
        "z_score.json": "826ebc4875f7432beb8c09e7b261792e951465fdc992476c6d7b023ee6813714"
      },
      "parquet_engine": "pyarrow (nested-list compatibility fix; upstream fastparquet failed)",
      "counts": {
        "train": 516534,
        "validation": 26058,
        "test": 60288
      },
      "official_train_count": 542592,
      "held_out_user_count": 672,
      "users": {
        "train": 12760,
        "validation": 672,
        "test": 11894
      },
      "train_validation_user_overlap": 0,
      "train_test_user_overlap": 11292,
      "validation_fraction_of_official_train": 0.04802503538570418,
      "split_caveat": "Official TEST is trip-random and may share users/roads with TRAIN; no held-out-user/road test claim. Validation users are disjoint.",
      "road_counts": {
        "train": 29371,
        "validation": 19969,
        "test": 22885
      },
      "lengths": {
        "train": {
          "points_min": 20,
          "points_max": 200,
          "points_mean": 57.59294451091313,
          "route_min": 6,
          "route_max": 139
        },
        "validation": {
          "points_min": 20,
          "points_max": 200,
          "points_mean": 57.117046588379765,
          "route_min": 6,
          "route_max": 125
        },
        "test": {
          "points_min": 20,
          "points_max": 200,
          "points_mean": 57.64657975053078,
          "route_min": 6,
          "route_max": 129
        }
      },
      "output_sha256": {
        "processed_train_traj.pkl": "c4aaa10b652a5a3402bb4c791116aa5d5c6bbd01c0e91808f87b21bd3c81b501",
        "train_index.npy": "0b84368ea28b999a5332ab7cadccb2f75059f6484de90d6c7c8d3f900608abf0",
        "processed_validation_traj.pkl": "994b3478488f669b2a2b1b5b7006ebc85f15f50ee114c04ad850f82fff64534a",
        "validation_index.npy": "e50d909bbd7d633e863c83e1cef2720d7a8ae96a91aac0135c460a71c12fc8af",
        "processed_test_traj.pkl": "b15fd3894eb8b2cc927bf39b473b88e2debb3d2c9045921cfc886a6b0b695ca5",
        "test_index.npy": "bd626a93a0561b037b18561a68c68cf9de3fb45d83ce23ca5478850c5191c049",
        "z_score.json": "e829ce21f1325abbd40c40548642477d9b5366b54f833ba76a74b604e33c8296"
      },
      "normalization": {
        "mean_dx": 3.099768584972282e-06,
        "mean_dy": 2.4912682451276268e-05,
        "std_dx": 7.46151093906064e-05,
        "std_dy": 7.737973420323498e-05,
        "mean_percent_dist": 0.0166683812200564,
        "std_percent_dist": 0.01914363693822756
      },
      "train_validation_road_overlap": 19827,
      "train_test_road_overlap": 22620,
      "elapsed_seconds": 316.59541548229754
    },
    "resolved_config": {
      "data_dir": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/data_v2",
      "city": "chengdu",
      "save_dir": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu",
      "save_per": 1,
      "start_epoch": 0,
      "mbr": {
        "min_lon": 103.92,
        "min_lat": 30.56,
        "max_lon": 104.21,
        "max_lat": 30.79
      },
      "batch_size": 512,
      "optimizer": {
        "opt": "AdamW",
        "lr": 0.0001,
        "sched": "cos",
        "n_epochs": 100,
        "warmup_epoch": 10,
        "warmup_lr_init": 1e-06,
        "lr_min": 1e-05
      },
      "dropout": 0.1,
      "Unet": {
        "coords_in_chs": 2,
        "ch_multi": [
          1,
          2,
          2,
          4
        ],
        "hidden_chs": 64,
        "num_res_blocks": 2,
        "out_chs": 2,
        "nheads": 2,
        "tlayers": 2,
        "road_dim": 128,
        "road_layers": 4
      },
      "RQ_quant": {
        "n_codebooks": 4,
        "base_vocab_size": 256,
        "vocab_multi": [
          8,
          4,
          2,
          1
        ],
        "d_model": 64,
        "decay": 0.99,
        "beta": 0.25
      },
      "num_roads": 39503,
      "args_settings": {
        "seed": 42,
        "city": "chengdu",
        "exp_name": "htp_chengdu_full_seed42"
      }
    },
    "per_rank_batch": 512,
    "effective_batch": 2048,
    "resume_controls": {
      "config": {
        "data_dir": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/data_v2",
        "city": "chengdu",
        "save_dir": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu",
        "save_per": 1,
        "start_epoch": 0,
        "mbr": {
          "min_lon": 103.92,
          "min_lat": 30.56,
          "max_lon": 104.21,
          "max_lat": 30.79
        },
        "batch_size": 512,
        "optimizer": {
          "opt": "AdamW",
          "lr": 0.0001,
          "sched": "cos",
          "n_epochs": 100,
          "warmup_epoch": 10,
          "warmup_lr_init": 1e-06,
          "lr_min": 1e-05
        },
        "dropout": 0.1,
        "Unet": {
          "coords_in_chs": 2,
          "ch_multi": [
            1,
            2,
            2,
            4
          ],
          "hidden_chs": 64,
          "num_res_blocks": 2,
          "out_chs": 2,
          "nheads": 2,
          "tlayers": 2,
          "road_dim": 128,
          "road_layers": 4
        },
        "RQ_quant": {
          "n_codebooks": 4,
          "base_vocab_size": 256,
          "vocab_multi": [
            8,
            4,
            2,
            1
          ],
          "d_model": 64,
          "decay": 0.99,
          "beta": 0.25
        }
      },
      "seed": 42,
      "world_size": 4,
      "smoke_steps": 0
    },
    "source_sha256": {
      "third_party/htp/model/rqvae.py": "8fc38131aff0a1a3cba96a46374fed25754eac780b38a567d760195d43ccd057",
      "third_party/htp/model/unet.py": "b80e72332b8eb0ff4ef6e77e0f922a8cf922657399a69b990acffaaa1e32a577",
      "third_party/htp/model/rq_quant.py": "a57dac0c1b68429c507552191b887538895aa0932d5cbb46c5871cbb007db43e",
      "third_party/htp/dataloader_stage1.py": "5a408b78c7df6e7f8d09a4530a08b659dcebe610aef18a64253a889ddab49460",
      "third_party/htp/stage1_trainer.py": "dc8f3e548b72a4b537bf4d63ccd301d0772659763b451b085d8876869ec76434",
      "third_party/htp/utils.py": "76eaa111f502595259f749f3a1afe702a3f9e396333615904e80a7f1cbacf40a",
      "src/htp_reproduction/train_stage1.py": "426a70ac12042fb1c90734b7c6770ac4e433da55963ab0eb3ff8f8cd4cd4c1ef",
      "uv.lock": "7ed690a672df6ea70a8f2f0feaab620d1cc7d748f7a7580a835f81fca9ed71b2",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/data_v2/chengdu/processed_train_traj.pkl": "c4aaa10b652a5a3402bb4c791116aa5d5c6bbd01c0e91808f87b21bd3c81b501",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/data_v2/chengdu/train_index.npy": "0b84368ea28b999a5332ab7cadccb2f75059f6484de90d6c7c8d3f900608abf0",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/data_v2/chengdu/processed_validation_traj.pkl": "994b3478488f669b2a2b1b5b7006ebc85f15f50ee114c04ad850f82fff64534a",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/data_v2/chengdu/validation_index.npy": "e50d909bbd7d633e863c83e1cef2720d7a8ae96a91aac0135c460a71c12fc8af",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/data_v2/chengdu/processed_test_traj.pkl": "b15fd3894eb8b2cc927bf39b473b88e2debb3d2c9045921cfc886a6b0b695ca5",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/data_v2/chengdu/test_index.npy": "bd626a93a0561b037b18561a68c68cf9de3fb45d83ce23ca5478850c5191c049",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/data_v2/chengdu/z_score.json": "e829ce21f1325abbd40c40548642477d9b5366b54f833ba76a74b604e33c8296"
    },
    "training_dataset_rows": 516534,
    "model_parameters": 13856517,
    "completed_epochs": 100,
    "optimizer_steps": 25300,
    "last_epoch": {
      "epoch": 100,
      "optimizer_steps": 25300,
      "loss": 0.9088239025457103,
      "recon_loss": 0.8047165623295448,
      "quant_loss": 0.10410734048120589,
      "percent_loss": 0.20477465303106743,
      "dxy_loss": 0.5999419086653254,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 105.3823869843036,
      "lr": 1.002220478354208e-05
    },
    "resume_checkpoint": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/htp_chengdu_full_seed42/recovery/epoch_100",
    "training_seconds": 10717.228813590482,
    "peak_memory_mib_per_rank": [
      10619.3359375,
      10668.1953125,
      10626.34375,
      10704.669921875
    ],
    "encoder_max_update_from_seeded_init": 0.09480360150337219,
    "first_codebook_max_update_from_seeded_init": 1.3013180494308472,
    "checkpoint_sha256": "668865ae905e7012829e56ecb51101252e8745d3c08930d816d685792fe52590",
    "elapsed_seconds": 10729.036707924679,
    "gpu_hours": 11.921151897694088
  },
  "analysis_revision": "87ef01c1a52164f4ddbc7fc36fd86db871b5e738",
  "output": "artifacts/runs/chengdu/htp_chengdu_full_seed42",
  "launch": {
    "experiment_id": "htp_chengdu_full_seed42",
    "git_revision": "a1bcba9a3fb217655087647f528b9b0c19391f6f",
    "command": "uv run --frozen accelerate launch --multi_gpu --num_processes 4 --num_machines 1 --mixed_precision bf16 --main_process_port 29671 --num_cpu_threads_per_process 4 -m htp_reproduction.train_stage1 --city chengdu --exp-name htp_chengdu_full_seed42 --seed 42 --expected-world-size 4 --data-dir artifacts/data_v2",
    "environment": {
      "CUDA_VISIBLE_DEVICES": "4,5,6,7",
      "OMP_NUM_THREADS": "4",
      "MKL_NUM_THREADS": "4",
      "TOKENIZERS_PARALLELISM": "false"
    },
    "started_utc": "2026-11-13T00:42:03.455117+00:00",
    "idle_preflight": {
      "0": [
        19044,
        100
      ],
      "1": [
        19024,
        100
      ],
      "2": [
        19028,
        100
      ],
      "3": [
        21165,
        100
      ],
      "4": [
        1,
        0
      ],
      "5": [
        1,
        0
      ],
      "6": [
        1,
        0
      ],
      "7": [
        1,
        0
      ]
    },
    "log": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/logs/htp_chengdu_full_seed42.log",
    "exit_code": 0,
    "elapsed_seconds": 10743.550613608211
  },
  "launcher_attempts": [],
  "checkpoint_check": {
    "check_type": "terminal_RQ_artifact_verification",
    "status": "passed",
    "run": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/htp_chengdu_full_seed42",
    "analysis_revision": "87ef01c1a52164f4ddbc7fc36fd86db871b5e738",
    "device": "cpu",
    "resume_execution_tested": false,
    "training_revision": "a1bcba9a3fb217655087647f528b9b0c19391f6f",
    "completed_epochs": 100,
    "optimizer_steps": 25300,
    "training_rows": 516534,
    "checked_source_hashes": 15,
    "checkpoint_sha256": "668865ae905e7012829e56ecb51101252e8745d3c08930d816d685792fe52590",
    "finite_state_tensors": 620,
    "exactly_matching_state_tensors": 616,
    "reset_diagnostic_buffers": [
      "rq_quant.codebooks.0.codebook_hit",
      "rq_quant.codebooks.1.codebook_hit",
      "rq_quant.codebooks.2.codebook_hit",
      "rq_quant.codebooks.3.codebook_hit"
    ],
    "optimizer_parameter_states": 613,
    "recovery_artifact_sha256": {
      "random_states_0.pkl": "ce3b14154c7a969af793caa7093a070c39d1e9e681fcc4b07ae79361b6b308ea",
      "random_states_1.pkl": "713b6d458753d0896d1538090adcc32a2abfa738f02a08c6865faaefab040112",
      "random_states_2.pkl": "86ef39b554f51a7425410b01945dc61c1474692460a3d4075803a1973922a7ab",
      "random_states_3.pkl": "93283f3e8423cacbd8a5bfa11ffa1e39dd05a9ed3518a1ce3a02f10915329381",
      "custom_checkpoint_0.pkl": "5f2ff81c46396b6fc3f9246aaaa81827ed0553bbcab928d0a7017c9b2033342b",
      "optimizer.bin": "770369b7fe154b35d0667367dd265b62d9fcebf9827845a947ad8bd025384b19",
      "model.safetensors": "3fe2f954a3f68320700ef987607087040d18e620c9500f8ef30e32acffe0e43d"
    },
    "scope": "Checks budgets, frozen sources/data, finite tensors, exact saved weights, optimizer steps and recovery files. Does not execute a resumed optimizer update or measure generation quality.",
    "elapsed_seconds": 6.881784602999687
  },
  "epochs": [
    {
      "epoch": 1,
      "optimizer_steps": 253,
      "loss": 1.9692198129981875,
      "recon_loss": 1.9243559125855034,
      "quant_loss": 0.04486390018077354,
      "percent_loss": 0.9175862704694506,
      "dxy_loss": 1.0067696401135253,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 109.94653814099729,
      "lr": 1e-06
    },
    {
      "epoch": 2,
      "optimizer_steps": 506,
      "loss": 1.822719938434631,
      "recon_loss": 1.7820600757721385,
      "quant_loss": 0.04065986092684592,
      "percent_loss": 0.7817630672996695,
      "dxy_loss": 1.0002970068233286,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 107.48022955842316,
      "lr": 1.09e-05
    },
    {
      "epoch": 3,
      "optimizer_steps": 759,
      "loss": 1.7715594137139,
      "recon_loss": 1.750176073298624,
      "quant_loss": 0.021383341261932972,
      "percent_loss": 0.756618586689116,
      "dxy_loss": 0.9935574856082441,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 105.46397660858929,
      "lr": 2.08e-05
    },
    {
      "epoch": 4,
      "optimizer_steps": 1012,
      "loss": 1.7514507478404893,
      "recon_loss": 1.7172751043860621,
      "quant_loss": 0.03417564121262712,
      "percent_loss": 0.7429179343074678,
      "dxy_loss": 0.974357169254024,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 106.71024870686233,
      "lr": 3.07e-05
    },
    {
      "epoch": 5,
      "optimizer_steps": 1265,
      "loss": 1.7619853613404888,
      "recon_loss": 1.6486880134923656,
      "quant_loss": 0.11329734777818203,
      "percent_loss": 0.6950666721866064,
      "dxy_loss": 0.9536213417180442,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 104.42811170779169,
      "lr": 4.06e-05
    },
    {
      "epoch": 6,
      "optimizer_steps": 1518,
      "loss": 1.7724276533711099,
      "recon_loss": 1.551754879150466,
      "quant_loss": 0.2206727744856842,
      "percent_loss": 0.6165537834756459,
      "dxy_loss": 0.9352010980896328,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 106.51607118360698,
      "lr": 5.0499999999999994e-05
    },
    {
      "epoch": 7,
      "optimizer_steps": 1771,
      "loss": 1.7844812034853834,
      "recon_loss": 1.45996815873229,
      "quant_loss": 0.3245130442819105,
      "percent_loss": 0.5439721114727348,
      "dxy_loss": 0.9159960439907232,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 105.2337659560144,
      "lr": 6.04e-05
    },
    {
      "epoch": 8,
      "optimizer_steps": 2024,
      "loss": 1.7174699035557834,
      "recon_loss": 1.383408328407838,
      "quant_loss": 0.33406157408778375,
      "percent_loss": 0.4870292824718792,
      "dxy_loss": 0.8963790461126524,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 107.2951228953898,
      "lr": 7.03e-05
    },
    {
      "epoch": 9,
      "optimizer_steps": 2277,
      "loss": 1.6018760073561913,
      "recon_loss": 1.3262001835546005,
      "quant_loss": 0.27567582505317073,
      "percent_loss": 0.44924377623518463,
      "dxy_loss": 0.8769564050223988,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 105.51022778265178,
      "lr": 8.02e-05
    },
    {
      "epoch": 10,
      "optimizer_steps": 2530,
      "loss": 1.5165769369470272,
      "recon_loss": 1.278826780116605,
      "quant_loss": 0.23775015578498482,
      "percent_loss": 0.41942195455900766,
      "dxy_loss": 0.8594048249980678,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 105.62522778846323,
      "lr": 9.01e-05
    },
    {
      "epoch": 11,
      "optimizer_steps": 2783,
      "loss": 1.440454558657092,
      "recon_loss": 1.2346536395813636,
      "quant_loss": 0.2058009177210774,
      "percent_loss": 0.39342616516139667,
      "dxy_loss": 0.841227473536499,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 104.82143667899072,
      "lr": 9.779754323328192e-05
    },
    {
      "epoch": 12,
      "optimizer_steps": 3036,
      "loss": 1.3746340248895728,
      "recon_loss": 1.1996573770470298,
      "quant_loss": 0.1749766484904195,
      "percent_loss": 0.37487682717826526,
      "dxy_loss": 0.8247805508111306,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 105.83236408606172,
      "lr": 9.733963460294015e-05
    },
    {
      "epoch": 13,
      "optimizer_steps": 3289,
      "loss": 1.3253437146367764,
      "recon_loss": 1.172284777692184,
      "quant_loss": 0.15305893581817037,
      "percent_loss": 0.3616673293792212,
      "dxy_loss": 0.8106174458392524,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 104.73283856362104,
      "lr": 9.683994186497131e-05
    },
    {
      "epoch": 14,
      "optimizer_steps": 3542,
      "loss": 1.2873800799780684,
      "recon_loss": 1.1493815435722412,
      "quant_loss": 0.13799853671504103,
      "percent_loss": 0.3512372664312129,
      "dxy_loss": 0.7981442754918878,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 104.6452416703105,
      "lr": 9.629895815577916e-05
    },
    {
      "epoch": 15,
      "optimizer_steps": 3795,
      "loss": 1.2557492118343534,
      "recon_loss": 1.1283868813938773,
      "quant_loss": 0.12736233044783823,
      "percent_loss": 0.3413186147514539,
      "dxy_loss": 0.7870682677025852,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 106.24758709035814,
      "lr": 9.571721736097089e-05
    },
    {
      "epoch": 16,
      "optimizer_steps": 4048,
      "loss": 1.2326459875219895,
      "recon_loss": 1.1116094848384028,
      "quant_loss": 0.12103650199153677,
      "percent_loss": 0.3337678896344226,
      "dxy_loss": 0.7778415943794099,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 104.8681379891932,
      "lr": 9.509529358847655e-05
    },
    {
      "epoch": 17,
      "optimizer_steps": 4301,
      "loss": 1.2139133562447997,
      "recon_loss": 1.098451896795171,
      "quant_loss": 0.11546145738820314,
      "percent_loss": 0.32794744033999595,
      "dxy_loss": 0.7705044552624932,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 105.24945241212845,
      "lr": 9.443380060197386e-05
    },
    {
      "epoch": 18,
      "optimizer_steps": 4554,
      "loss": 1.1931878357772299,
      "recon_loss": 1.0826273907432442,
      "quant_loss": 0.11056044562296434,
      "percent_loss": 0.3204330728046979,
      "dxy_loss": 0.7621943177913018,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 106.21895308606327,
      "lr": 9.373339121517747e-05
    },
    {
      "epoch": 19,
      "optimizer_steps": 4807,
      "loss": 1.1774065898576744,
      "recon_loss": 1.0712723612431951,
      "quant_loss": 0.10613422928444247,
      "percent_loss": 0.31546195493385254,
      "dxy_loss": 0.7558104040123257,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 105.92536292038858,
      "lr": 9.299475664759068e-05
    },
    {
      "epoch": 20,
      "optimizer_steps": 5060,
      "loss": 1.1608445912363972,
      "recon_loss": 1.059608303746687,
      "quant_loss": 0.10123628677557343,
      "percent_loss": 0.3105671312144623,
      "dxy_loss": 0.7490411731212036,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 105.2214933373034,
      "lr": 9.221862584235528e-05
    },
    {
      "epoch": 21,
      "optimizer_steps": 5313,
      "loss": 1.145990092587094,
      "recon_loss": 1.0506922983722724,
      "quant_loss": 0.0952977944283264,
      "percent_loss": 0.30733505819037027,
      "dxy_loss": 0.7433572400346575,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 104.68254298903048,
      "lr": 9.140576474687264e-05
    },
    {
      "epoch": 22,
      "optimizer_steps": 5566,
      "loss": 1.1327267505905845,
      "recon_loss": 1.040861376955104,
      "quant_loss": 0.09186537290661938,
      "percent_loss": 0.3036513695191489,
      "dxy_loss": 0.7372100088789529,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 104.90479644015431,
      "lr": 9.055697555690607e-05
    },
    {
      "epoch": 23,
      "optimizer_steps": 5819,
      "loss": 1.118613255530478,
      "recon_loss": 1.0310217331167266,
      "quant_loss": 0.08759152436474331,
      "percent_loss": 0.2997149341544615,
      "dxy_loss": 0.7313067994334481,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 104.67075265571475,
      "lr": 8.967309592491052e-05
    },
    {
      "epoch": 24,
      "optimizer_steps": 6072,
      "loss": 1.1101129496168243,
      "recon_loss": 1.0258380773039204,
      "quant_loss": 0.08427486986864226,
      "percent_loss": 0.2979983469331453,
      "dxy_loss": 0.7278397317695995,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 104.68152287229896,
      "lr": 8.875499813337069e-05
    },
    {
      "epoch": 25,
      "optimizer_steps": 6325,
      "loss": 1.0993208187253107,
      "recon_loss": 1.016972999209943,
      "quant_loss": 0.0823478199423773,
      "percent_loss": 0.2947920331429587,
      "dxy_loss": 0.7221809658608418,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 104.90567004680634,
      "lr": 8.780358823396352e-05
    },
    {
      "epoch": 26,
      "optimizer_steps": 6578,
      "loss": 1.0885394424671242,
      "recon_loss": 1.0091594662590933,
      "quant_loss": 0.07937997437483472,
      "percent_loss": 0.2918070433109174,
      "dxy_loss": 0.7173524244500714,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 104.40931565500796,
      "lr": 8.681980515339464e-05
    },
    {
      "epoch": 27,
      "optimizer_steps": 6831,
      "loss": 1.0815749606007172,
      "recon_loss": 1.0033817083350283,
      "quant_loss": 0.07819325159572565,
      "percent_loss": 0.290242688443232,
      "dxy_loss": 0.7131390200537655,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 104.46762987598777,
      "lr": 8.5804619766791e-05
    },
    {
      "epoch": 28,
      "optimizer_steps": 7084,
      "loss": 1.0722258741205388,
      "recon_loss": 0.9963083858546532,
      "quant_loss": 0.07591748920088935,
      "percent_loss": 0.28780065599107457,
      "dxy_loss": 0.7085077300255478,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 106.23549244366586,
      "lr": 8.475903393956434e-05
    },
    {
      "epoch": 29,
      "optimizer_steps": 7337,
      "loss": 1.0646096179961215,
      "recon_loss": 0.990155482245057,
      "quant_loss": 0.07445413727504699,
      "percent_loss": 0.28559719410397316,
      "dxy_loss": 0.7045582877435231,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 105.36688102968037,
      "lr": 8.368407953869104e-05
    },
    {
      "epoch": 30,
      "optimizer_steps": 7590,
      "loss": 1.0594138186204103,
      "recon_loss": 0.9853200588537299,
      "quant_loss": 0.07409375784513743,
      "percent_loss": 0.2841480744067624,
      "dxy_loss": 0.701171983548775,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 105.64380668103695,
      "lr": 8.258081741438395e-05
    },
    {
      "epoch": 31,
      "optimizer_steps": 7843,
      "loss": 1.0519512229168368,
      "recon_loss": 0.9790368108410138,
      "quant_loss": 0.07291441379122347,
      "percent_loss": 0.2818147344404294,
      "dxy_loss": 0.6972220762091663,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 105.53403435274959,
      "lr": 8.145033635316131e-05
    },
    {
      "epoch": 32,
      "optimizer_steps": 8096,
      "loss": 1.046835236339701,
      "recon_loss": 0.9739865763738692,
      "quant_loss": 0.07284866118428146,
      "percent_loss": 0.28018137235415314,
      "dxy_loss": 0.6938052037841247,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 105.10874914005399,
      "lr": 8.029375200334589e-05
    },
    {
      "epoch": 33,
      "optimizer_steps": 8349,
      "loss": 1.0399454595896567,
      "recon_loss": 0.9676472236634243,
      "quant_loss": 0.0722982350501265,
      "percent_loss": 0.277658877032901,
      "dxy_loss": 0.6899883464980031,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 107.97505616396666,
      "lr": 7.911220577405484e-05
    },
    {
      "epoch": 34,
      "optimizer_steps": 8602,
      "loss": 1.0355364541880228,
      "recon_loss": 0.9636447283001285,
      "quant_loss": 0.07189172505228063,
      "percent_loss": 0.27612571650931955,
      "dxy_loss": 0.6875190107600962,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 105.14084118232131,
      "lr": 7.790686370876671e-05
    },
    {
      "epoch": 35,
      "optimizer_steps": 8855,
      "loss": 1.0304208208803132,
      "recon_loss": 0.9586078395603203,
      "quant_loss": 0.0718129810365469,
      "percent_loss": 0.2741140387363349,
      "dxy_loss": 0.6844938018694225,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 107.06263572536409,
      "lr": 7.667891533457719e-05
    },
    {
      "epoch": 36,
      "optimizer_steps": 9108,
      "loss": 1.0249570117519777,
      "recon_loss": 0.9536136157899034,
      "quant_loss": 0.07134339676455782,
      "percent_loss": 0.27245736681661115,
      "dxy_loss": 0.681156249149986,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 106.02290656417608,
      "lr": 7.542957248827961e-05
    },
    {
      "epoch": 37,
      "optimizer_steps": 9361,
      "loss": 1.018972011187331,
      "recon_loss": 0.9477983494049946,
      "quant_loss": 0.07117366200688446,
      "percent_loss": 0.26992911490585964,
      "dxy_loss": 0.6778692341604723,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 106.68747603148222,
      "lr": 7.416006812042828e-05
    },
    {
      "epoch": 38,
      "optimizer_steps": 9614,
      "loss": 1.0156129294704543,
      "recon_loss": 0.9446465020241003,
      "quant_loss": 0.07096642665491391,
      "percent_loss": 0.2689486884846989,
      "dxy_loss": 0.6756978135688503,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 106.26901689358056,
      "lr": 7.287165507856512e-05
    },
    {
      "epoch": 39,
      "optimizer_steps": 9867,
      "loss": 1.010065828917526,
      "recon_loss": 0.938497910327591,
      "quant_loss": 0.07156791784634939,
      "percent_loss": 0.2666057006054716,
      "dxy_loss": 0.6718922104288938,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 105.58497642166913,
      "lr": 7.156560487081051e-05
    },
    {
      "epoch": 40,
      "optimizer_steps": 10120,
      "loss": 1.0078040121101108,
      "recon_loss": 0.9355221063252023,
      "quant_loss": 0.07228190524746543,
      "percent_loss": 0.2655847591049822,
      "dxy_loss": 0.6699373472349446,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 105.0849403552711,
      "lr": 7.024320641103812e-05
    },
    {
      "epoch": 41,
      "optimizer_steps": 10373,
      "loss": 1.0025515202359248,
      "recon_loss": 0.9307155223938788,
      "quant_loss": 0.07183599842366258,
      "percent_loss": 0.2637792401928675,
      "dxy_loss": 0.666936283172826,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 107.18439655192196,
      "lr": 6.890576474687264e-05
    },
    {
      "epoch": 42,
      "optimizer_steps": 10626,
      "loss": 0.999567764314267,
      "recon_loss": 0.9272321640502794,
      "quant_loss": 0.0723356011548179,
      "percent_loss": 0.26208543106030097,
      "dxy_loss": 0.6651467325776933,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 105.4337468482554,
      "lr": 6.755459977176533e-05
    },
    {
      "epoch": 43,
      "optimizer_steps": 10879,
      "loss": 0.9947536434580686,
      "recon_loss": 0.9220408681824274,
      "quant_loss": 0.07271277485599395,
      "percent_loss": 0.259782160812687,
      "dxy_loss": 0.662258708429902,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 107.11938798055053,
      "lr": 6.619104492241846e-05
    },
    {
      "epoch": 44,
      "optimizer_steps": 11132,
      "loss": 0.9922207235229816,
      "recon_loss": 0.9194869142276025,
      "quant_loss": 0.07273380867695149,
      "percent_loss": 0.2593803630162605,
      "dxy_loss": 0.6601065514469335,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 106.4962402600795,
      "lr": 6.481644586284443e-05
    },
    {
      "epoch": 45,
      "optimizer_steps": 11385,
      "loss": 0.9880349988287146,
      "recon_loss": 0.9154465182614421,
      "quant_loss": 0.07258848103845543,
      "percent_loss": 0.2575843020714083,
      "dxy_loss": 0.6578622174710624,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 110.48658413998783,
      "lr": 6.343215915635762e-05
    },
    {
      "epoch": 46,
      "optimizer_steps": 11638,
      "loss": 0.9833818265336304,
      "recon_loss": 0.9103506360600588,
      "quant_loss": 0.07303119030424023,
      "percent_loss": 0.25509744183171407,
      "dxy_loss": 0.6552531945375586,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 104.68849885091186,
      "lr": 6.20395509268104e-05
    },
    {
      "epoch": 47,
      "optimizer_steps": 11891,
      "loss": 0.98025501204338,
      "recon_loss": 0.9062103137904005,
      "quant_loss": 0.07404469954873262,
      "percent_loss": 0.25371999780945625,
      "dxy_loss": 0.6524903168202388,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 107.41753660328686,
      "lr": 6.0639995510393704e-05
    },
    {
      "epoch": 48,
      "optimizer_steps": 12144,
      "loss": 0.9786671160355859,
      "recon_loss": 0.9041672035050486,
      "quant_loss": 0.07449991389991266,
      "percent_loss": 0.2526739081110172,
      "dxy_loss": 0.6514932946136347,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 104.4457624759525,
      "lr": 5.9234874099333146e-05
    },
    {
      "epoch": 49,
      "optimizer_steps": 12397,
      "loss": 0.9750425149447361,
      "recon_loss": 0.9001821601108129,
      "quant_loss": 0.07486035392100632,
      "percent_loss": 0.2503823575825088,
      "dxy_loss": 0.6497998023810594,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 107.75818991102278,
      "lr": 5.782557337881911e-05
    },
    {
      "epoch": 50,
      "optimizer_steps": 12650,
      "loss": 0.9713369176793004,
      "recon_loss": 0.8961956883254258,
      "quant_loss": 0.07514122993549104,
      "percent_loss": 0.24883127939913113,
      "dxy_loss": 0.6473644089557437,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 104.91687620431185,
      "lr": 5.641348415851577e-05
    },
    {
      "epoch": 51,
      "optimizer_steps": 12903,
      "loss": 0.9669126061347162,
      "recon_loss": 0.8913116372621106,
      "quant_loss": 0.07560096780508167,
      "percent_loss": 0.2464199913849708,
      "dxy_loss": 0.6448916461863536,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 105.63510410860181,
      "lr": 5.5e-05
    },
    {
      "epoch": 52,
      "optimizer_steps": 13156,
      "loss": 0.9626179457653181,
      "recon_loss": 0.8872113470503464,
      "quant_loss": 0.07540660007698498,
      "percent_loss": 0.24467438434364766,
      "dxy_loss": 0.642536963280953,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 104.29130469821393,
      "lr": 5.358651584148423e-05
    },
    {
      "epoch": 53,
      "optimizer_steps": 13409,
      "loss": 0.9626459003437178,
      "recon_loss": 0.8856444629755887,
      "quant_loss": 0.07700143694848176,
      "percent_loss": 0.24390499230488957,
      "dxy_loss": 0.6417394713333002,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 107.11484074033797,
      "lr": 5.21744266211809e-05
    },
    {
      "epoch": 54,
      "optimizer_steps": 13662,
      "loss": 0.9596112663213443,
      "recon_loss": 0.882334200702166,
      "quant_loss": 0.07727706720205871,
      "percent_loss": 0.24181545618553407,
      "dxy_loss": 0.6405187442368669,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 104.0519956368953,
      "lr": 5.076512590066686e-05
    },
    {
      "epoch": 55,
      "optimizer_steps": 13915,
      "loss": 0.9577390297128278,
      "recon_loss": 0.8799309019632491,
      "quant_loss": 0.07780812696181974,
      "percent_loss": 0.24097895177574497,
      "dxy_loss": 0.6389519498046679,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 107.00025412999094,
      "lr": 4.9360004489606314e-05
    },
    {
      "epoch": 56,
      "optimizer_steps": 14168,
      "loss": 0.9552929017972569,
      "recon_loss": 0.876273858511872,
      "quant_loss": 0.07901904193809617,
      "percent_loss": 0.23895742081606342,
      "dxy_loss": 0.6373164368712384,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 104.32779984921217,
      "lr": 4.796044907318961e-05
    },
    {
      "epoch": 57,
      "optimizer_steps": 14421,
      "loss": 0.9515635188035814,
      "recon_loss": 0.8721756778451294,
      "quant_loss": 0.07938784219530731,
      "percent_loss": 0.2370147145548357,
      "dxy_loss": 0.6351609639970681,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 107.88521825708449,
      "lr": 4.65678408436424e-05
    },
    {
      "epoch": 58,
      "optimizer_steps": 14674,
      "loss": 0.9510659790439568,
      "recon_loss": 0.8708893619036014,
      "quant_loss": 0.08017661877477122,
      "percent_loss": 0.23657595127703174,
      "dxy_loss": 0.6343134108621612,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 103.94669401459396,
      "lr": 4.51835541371556e-05
    },
    {
      "epoch": 59,
      "optimizer_steps": 14927,
      "loss": 0.9490960773389802,
      "recon_loss": 0.8677832483067343,
      "quant_loss": 0.08131282878929212,
      "percent_loss": 0.23489021723390568,
      "dxy_loss": 0.6328930304691255,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 105.94503805227578,
      "lr": 4.3808955077581534e-05
    },
    {
      "epoch": 60,
      "optimizer_steps": 15180,
      "loss": 0.9466232913638292,
      "recon_loss": 0.864600708892223,
      "quant_loss": 0.0820225827587334,
      "percent_loss": 0.23344430928173743,
      "dxy_loss": 0.631156398903711,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 103.84816484153271,
      "lr": 4.2445400228234686e-05
    },
    {
      "epoch": 61,
      "optimizer_steps": 15433,
      "loss": 0.9464861881355995,
      "recon_loss": 0.8642470579255711,
      "quant_loss": 0.0822391302910129,
      "percent_loss": 0.2330238763463827,
      "dxy_loss": 0.6312231820798203,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 107.44156576134264,
      "lr": 4.109423525312738e-05
    },
    {
      "epoch": 62,
      "optimizer_steps": 15686,
      "loss": 0.9432337253461243,
      "recon_loss": 0.8598023926905493,
      "quant_loss": 0.0834313320960452,
      "percent_loss": 0.2311596096651592,
      "dxy_loss": 0.6286427834523997,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 104.2225972879678,
      "lr": 3.975679358896189e-05
    },
    {
      "epoch": 63,
      "optimizer_steps": 15939,
      "loss": 0.9397155462281978,
      "recon_loss": 0.855760318782961,
      "quant_loss": 0.08395522734952773,
      "percent_loss": 0.22891013442056451,
      "dxy_loss": 0.6268501838912135,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 114.05419325083494,
      "lr": 3.8434395129189505e-05
    },
    {
      "epoch": 64,
      "optimizer_steps": 16192,
      "loss": 0.9380311789248772,
      "recon_loss": 0.8538211230703965,
      "quant_loss": 0.08421005639928603,
      "percent_loss": 0.22822815596527263,
      "dxy_loss": 0.6255929673259909,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 111.190000327304,
      "lr": 3.7128344921434866e-05
    },
    {
      "epoch": 65,
      "optimizer_steps": 16445,
      "loss": 0.9366727891293439,
      "recon_loss": 0.8514889387391773,
      "quant_loss": 0.08518385094233417,
      "percent_loss": 0.22712661342128462,
      "dxy_loss": 0.6243623255976575,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 107.10449592769146,
      "lr": 3.583993187957173e-05
    },
    {
      "epoch": 66,
      "optimizer_steps": 16698,
      "loss": 0.9360387803537572,
      "recon_loss": 0.8497196664452081,
      "quant_loss": 0.08631911445335437,
      "percent_loss": 0.22624698895298445,
      "dxy_loss": 0.6234726768001737,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 107.11625522747636,
      "lr": 3.45704275117204e-05
    },
    {
      "epoch": 67,
      "optimizer_steps": 16951,
      "loss": 0.9331072202548679,
      "recon_loss": 0.8463096700520384,
      "quant_loss": 0.0867975502985386,
      "percent_loss": 0.22447375883992482,
      "dxy_loss": 0.621835911698021,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 107.16904975287616,
      "lr": 3.3321084665422807e-05
    },
    {
      "epoch": 68,
      "optimizer_steps": 17204,
      "loss": 0.9329237344236713,
      "recon_loss": 0.8453116480540852,
      "quant_loss": 0.08761208648001959,
      "percent_loss": 0.22372822841931236,
      "dxy_loss": 0.6215834202973739,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 106.43394425883889,
      "lr": 3.209313629123329e-05
    },
    {
      "epoch": 69,
      "optimizer_steps": 17457,
      "loss": 0.9322835197561814,
      "recon_loss": 0.8445604056591102,
      "quant_loss": 0.08772311374368404,
      "percent_loss": 0.2236115597041228,
      "dxy_loss": 0.6209488459255385,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 107.48629173822701,
      "lr": 3.088779422594514e-05
    },
    {
      "epoch": 70,
      "optimizer_steps": 17710,
      "loss": 0.9304880648851395,
      "recon_loss": 0.8410302794026763,
      "quant_loss": 0.08945778552663657,
      "percent_loss": 0.22199651201369733,
      "dxy_loss": 0.619033768714181,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 114.09027433209121,
      "lr": 2.970624799665412e-05
    },
    {
      "epoch": 71,
      "optimizer_steps": 17963,
      "loss": 0.9278712019383201,
      "recon_loss": 0.8383490288328276,
      "quant_loss": 0.08952217276682967,
      "percent_loss": 0.22059346996100523,
      "dxy_loss": 0.6177555580619767,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 107.2959846444428,
      "lr": 2.8549663646838717e-05
    },
    {
      "epoch": 72,
      "optimizer_steps": 18216,
      "loss": 0.926017182441097,
      "recon_loss": 0.8356795682030704,
      "quant_loss": 0.09033761364168565,
      "percent_loss": 0.21964900581379654,
      "dxy_loss": 0.616030563243293,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 106.0402779635042,
      "lr": 2.7419182585616056e-05
    },
    {
      "epoch": 73,
      "optimizer_steps": 18469,
      "loss": 0.9250338379102262,
      "recon_loss": 0.83396216372963,
      "quant_loss": 0.09107167404807603,
      "percent_loss": 0.21847797316230333,
      "dxy_loss": 0.6154841907881936,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 120.8701761867851,
      "lr": 2.631592046130896e-05
    },
    {
      "epoch": 74,
      "optimizer_steps": 18722,
      "loss": 0.9250125066918347,
      "recon_loss": 0.8329416450422272,
      "quant_loss": 0.09207086231220853,
      "percent_loss": 0.21818382992398128,
      "dxy_loss": 0.6147578156630512,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 144.94671650603414,
      "lr": 2.5240966060435677e-05
    },
    {
      "epoch": 75,
      "optimizer_steps": 18975,
      "loss": 0.9240356916377667,
      "recon_loss": 0.8311216877147615,
      "quant_loss": 0.09291400287020583,
      "percent_loss": 0.21739290098074396,
      "dxy_loss": 0.6137287863511813,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 106.73190657608211,
      "lr": 2.4195380233209008e-05
    },
    {
      "epoch": 76,
      "optimizer_steps": 19228,
      "loss": 0.923652482362604,
      "recon_loss": 0.8297287630940614,
      "quant_loss": 0.09392372051276002,
      "percent_loss": 0.2166962655548286,
      "dxy_loss": 0.6130324969649786,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 106.31478041782975,
      "lr": 2.3180194846605367e-05
    },
    {
      "epoch": 77,
      "optimizer_steps": 19481,
      "loss": 0.9223631259952139,
      "recon_loss": 0.8278589148530847,
      "quant_loss": 0.0945042115544142,
      "percent_loss": 0.21567979886421101,
      "dxy_loss": 0.612179116945964,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 106.14156495779753,
      "lr": 2.2196411766036492e-05
    },
    {
      "epoch": 78,
      "optimizer_steps": 19734,
      "loss": 0.9215475610004583,
      "recon_loss": 0.8264414126222784,
      "quant_loss": 0.0951061482162108,
      "percent_loss": 0.21494037600550728,
      "dxy_loss": 0.6115010368376381,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 107.4980898797512,
      "lr": 2.124500186662932e-05
    },
    {
      "epoch": 79,
      "optimizer_steps": 19987,
      "loss": 0.9211352440443906,
      "recon_loss": 0.8251543742983709,
      "quant_loss": 0.09598086970920855,
      "percent_loss": 0.21434865500262604,
      "dxy_loss": 0.6108057202086619,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 108.70073707960546,
      "lr": 2.0326904075089492e-05
    },
    {
      "epoch": 80,
      "optimizer_steps": 20240,
      "loss": 0.9196164842415233,
      "recon_loss": 0.823257417488004,
      "quant_loss": 0.09635906670934598,
      "percent_loss": 0.21328555116717052,
      "dxy_loss": 0.6099718664239047,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 105.92782833427191,
      "lr": 1.9443024443093935e-05
    },
    {
      "epoch": 81,
      "optimizer_steps": 20493,
      "loss": 0.9198562471645152,
      "recon_loss": 0.8226189316497019,
      "quant_loss": 0.09723731513933938,
      "percent_loss": 0.2133970236177501,
      "dxy_loss": 0.6092219083558901,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 107.22643966786563,
      "lr": 1.859423525312737e-05
    },
    {
      "epoch": 82,
      "optimizer_steps": 20746,
      "loss": 0.9178466788629298,
      "recon_loss": 0.8204482077020901,
      "quant_loss": 0.09739846992398439,
      "percent_loss": 0.21217086603460106,
      "dxy_loss": 0.6082773410048881,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 105.98103270307183,
      "lr": 1.7781374157644725e-05
    },
    {
      "epoch": 83,
      "optimizer_steps": 20999,
      "loss": 0.9185074743310453,
      "recon_loss": 0.8197257901604468,
      "quant_loss": 0.09878168382457359,
      "percent_loss": 0.21167286404449007,
      "dxy_loss": 0.6080529261306812,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 107.46415501646698,
      "lr": 1.7005243352409334e-05
    },
    {
      "epoch": 84,
      "optimizer_steps": 21252,
      "loss": 0.9177247591522842,
      "recon_loss": 0.818467218708615,
      "quant_loss": 0.09925753947921657,
      "percent_loss": 0.2112632871645948,
      "dxy_loss": 0.6072039320888255,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 105.55701263807714,
      "lr": 1.626660878482253e-05
    },
    {
      "epoch": 85,
      "optimizer_steps": 21505,
      "loss": 0.9164195381134395,
      "recon_loss": 0.8168816014005261,
      "quant_loss": 0.09953793546133362,
      "percent_loss": 0.21043548507711632,
      "dxy_loss": 0.6064461162203385,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 107.88450442440808,
      "lr": 1.556619939802614e-05
    },
    {
      "epoch": 86,
      "optimizer_steps": 21758,
      "loss": 0.9153944850556935,
      "recon_loss": 0.8155195918007802,
      "quant_loss": 0.09987489374818302,
      "percent_loss": 0.2097841667475201,
      "dxy_loss": 0.6057354256569633,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 107.54773361049592,
      "lr": 1.490470641152345e-05
    },
    {
      "epoch": 87,
      "optimizer_steps": 22011,
      "loss": 0.9146850566147816,
      "recon_loss": 0.8141764421825823,
      "quant_loss": 0.10050861369597582,
      "percent_loss": 0.20916196250397226,
      "dxy_loss": 0.6050144800319973,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 110.90558087825775,
      "lr": 1.428278263902913e-05
    },
    {
      "epoch": 88,
      "optimizer_steps": 22264,
      "loss": 0.9144821885546206,
      "recon_loss": 0.8135495433812084,
      "quant_loss": 0.10093264547526365,
      "percent_loss": 0.2088952318069492,
      "dxy_loss": 0.6046543111914231,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 107.98361929692328,
      "lr": 1.3701041844220859e-05
    },
    {
      "epoch": 89,
      "optimizer_steps": 22517,
      "loss": 0.9145989640074756,
      "recon_loss": 0.8128911600753724,
      "quant_loss": 0.10170780402045004,
      "percent_loss": 0.2087166927195349,
      "dxy_loss": 0.6041744683571013,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 106.0399190466851,
      "lr": 1.3160058135028691e-05
    },
    {
      "epoch": 90,
      "optimizer_steps": 22770,
      "loss": 0.9140783143726733,
      "recon_loss": 0.8123777678361523,
      "quant_loss": 0.10170054716967311,
      "percent_loss": 0.20838624107920134,
      "dxy_loss": 0.6039915273901031,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 105.42739940062165,
      "lr": 1.2660365397059856e-05
    },
    {
      "epoch": 91,
      "optimizer_steps": 23023,
      "loss": 0.9137761460344782,
      "recon_loss": 0.8116404165627928,
      "quant_loss": 0.10213572895632902,
      "percent_loss": 0.2078855467790907,
      "dxy_loss": 0.6037548702107116,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 106.19898638501763,
      "lr": 1.2202456766718093e-05
    },
    {
      "epoch": 92,
      "optimizer_steps": 23276,
      "loss": 0.9123710899838345,
      "recon_loss": 0.8103371521112005,
      "quant_loss": 0.10203393765912933,
      "percent_loss": 0.207357279867994,
      "dxy_loss": 0.6029798727143895,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 104.62256209924817,
      "lr": 1.1786784144537568e-05
    },
    {
      "epoch": 93,
      "optimizer_steps": 23529,
      "loss": 0.9123637824661647,
      "recon_loss": 0.8093923071156377,
      "quant_loss": 0.10297147546832269,
      "percent_loss": 0.20704869523997835,
      "dxy_loss": 0.6023436108596711,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 105.39557642303407,
      "lr": 1.1413757749211607e-05
    },
    {
      "epoch": 94,
      "optimizer_steps": 23782,
      "loss": 0.9113653656168889,
      "recon_loss": 0.8086548042980578,
      "quant_loss": 0.10271056046481189,
      "percent_loss": 0.20663804110331027,
      "dxy_loss": 0.602016762546871,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 105.99235219694674,
      "lr": 1.1083745712756372e-05
    },
    {
      "epoch": 95,
      "optimizer_steps": 24035,
      "loss": 0.9109698791984513,
      "recon_loss": 0.8079236338850067,
      "quant_loss": 0.10304624576254089,
      "percent_loss": 0.20634577726658154,
      "dxy_loss": 0.6015778567951188,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 105.73294354602695,
      "lr": 1.0797073717209009e-05
    },
    {
      "epoch": 96,
      "optimizer_steps": 24288,
      "loss": 0.9110470798175797,
      "recon_loss": 0.8076378650698266,
      "quant_loss": 0.10340921536618071,
      "percent_loss": 0.20622204755075835,
      "dxy_loss": 0.6014158179755268,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 104.75343069061637,
      "lr": 1.0554024673218807e-05
    },
    {
      "epoch": 97,
      "optimizer_steps": 24541,
      "loss": 0.9107215588271853,
      "recon_loss": 0.8068377271353492,
      "quant_loss": 0.10388383153722927,
      "percent_loss": 0.20583449265820236,
      "dxy_loss": 0.6010032335642298,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 106.8954944089055,
      "lr": 1.0354838440848501e-05
    },
    {
      "epoch": 98,
      "optimizer_steps": 24794,
      "loss": 0.9097640394222124,
      "recon_loss": 0.8062460341236808,
      "quant_loss": 0.10351800542368955,
      "percent_loss": 0.20548210653804036,
      "dxy_loss": 0.600763928042099,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 105.32611550204456,
      "lr": 1.01997115928614e-05
    },
    {
      "epoch": 99,
      "optimizer_steps": 25047,
      "loss": 0.9090707488210776,
      "recon_loss": 0.8055528635564058,
      "quant_loss": 0.10351788531620748,
      "percent_loss": 0.20523367381908678,
      "dxy_loss": 0.6003191891630648,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 106.26420428790152,
      "lr": 1.0088797220727781e-05
    },
    {
      "epoch": 100,
      "optimizer_steps": 25300,
      "loss": 0.9088239025457103,
      "recon_loss": 0.8047165623295448,
      "quant_loss": 0.10410734048120589,
      "percent_loss": 0.20477465303106743,
      "dxy_loss": 0.5999419086653254,
      "samples_with_ddp_tail_padding": 518144,
      "epoch_seconds": 105.3823869843036,
      "lr": 1.002220478354208e-05
    }
  ]
}
```

## 整体复现协议（上下文，实际执行范围以上述run配置为准）

# 全量 HTP 复现协议（运行前冻结）

用户最新指令恢复 Notion 阶段0前置；先两城完整流程，再 H1–H4。此处“全量”是全部允许 TRAIN、100 epoch RQ-VAE、2 epoch SFT、完整官方 TEST 生成，不是 1024 条 pilot。用户已确认“先全量单种子，沿用此前约束”：阶段0与后续H1–H4先固定seed42，不安排多种子实验。

上游仓库 https://github.com/slzhou-xy/HTP ，main `66b5f0ccb4b685d5a75729c5ae7e1e8b81b68d75`（联网确认）。vendor 不改动；`src/htp_reproduction/` 放封装。论文 https://arxiv.org/html/2605.30014 。论文没有发布精确环境锁，官方库没有 requirements/pyproject；独立建立 uv 环境，使用 PyTorch2.7.1（论文2.7系列），其他实际版本在 pyproject.toml/uv.lock 保存。版本选择不声称与作者私有环境完全相同。

## 数据与完整预处理

原始源 `/workspace/guozuyu/htp_data/traj_data/{city}` 只读；复制源文件 SHA，原始 GPS 不进入本机/Git。官方 train_index/test_index 是 parquet 的位置索引。按 Notion 从官方 TRAIN 留出 5% 验证，采用原 pilot 已冻结的用户组方案：`default_rng(20261113).permutation(unique(user[official_train]))`，前 `ceil(0.05*N_users)` 个用户全部进入验证，其余训练。保持官方 index 顺序，不再截取子集。因此验证轨迹比例不严格等于5%；相对论文90%全训练的偏差明确记录。所有 source trip ID 必须唯一，train/val/test 行不重叠；验证车辆不出现在 TRAIN。官方 TEST 可能与 TRAIN 共享车辆/道路，只用于同城给定路线分布评测，不作车辆或道路留出泛化主张。共享道路是该任务给定条件；后续跨道路/车辆评测应另建分区。

调用未修改的官方 `preprocess_stage1.traj_csv_to_pkl`：样本是整条 native trip；不做多视图、降采样、插值、额外筛选或窗口。geometry 为 lon/lat 度，目标 dx/dy 为相对道路投影点的经纬度偏移（度），目标 percent_dist=`diff([0]+path_percent)`（整条给定路线的无量纲增量）。TRAIN 所有有效点计算均值/总体标准差，VAL/TEST 仅套用 TRAIN z_score；附带生成的 val/test 统计丢弃，不用于训练。保留完整 time_seq，但 RQ 编码器只接收坐标，不接收时间。已有 road_emb_128d.pt 作为官方预处理资产复用，记录 SHA；不是重新训练 Node2Vec，原始 Node2Vec 的训练日志/种子不可追溯。路网是无标签固定图，码本与归一化不会使用 TEST。

## 模型与目标：严格以代码为准

预处理兼容修复：首轮两城使用官方fastparquet读取失败，nested geometry 被读取为None；均在模型/归一化拟合前终止并保留日志。v2改用PyArrow读取嵌套数组，官方`traj_csv_to_pkl`算法不改；验证行号、trip ID和人工两点样本的percent/dxy/均值标准差。v1保留在`artifacts/data/`，v2独立写`artifacts/data_v2/`，不覆盖失败记录。

官方 RQVAE：整条GPS按city固定MBR归一化；pad零+长度mask。三次 stride2 下采样，通道64→128→128→256；encoder 中存在无因果mask的全局注意力。因此“8点token”是下采样率，不是独立8点块，其感受野能跨全轨迹。记录三层奇偶长度bit供decoder恢复精确点数。量化前Linear256→64；RQ四层词表32/64/128/256，欧氏最近邻、均匀初始化，完整tuple四个ID，训练straight-through。**官方代码是可训练梯度码本，不是 EMA**；YAML decay0.99未被该实现使用。

令 z 为有效latent，q_l 为第 l 层选中向量，Q_l=∑_{j≤l}q_j，代码实际 `L_q=mean_l[MSE(sg(z),Q_l)+0.25*MSE(z,sg(Q_l))]`。Residual 从 `z.detach().clone()` 开始逐层减去q，不改官方梯度链。重构 `L_rec=MSE(percent_pred, normalized_percent)+MSE(dxy_pred,normalized_dxy)`，按有效点/维取mean。总loss=`L_rec+L_q`，没有新目标、物理aux或一致性loss。

量化后Linear64→256；decoder三次上采样，交叉注意力读取完整给定路线。道路表示是可训练Node2Vec128、道路几何点线性映射均值、位置编码之和，经4层、4头Transformer（FF512，SiLU，dropout0.1）。percent head 64→128→1 ReLU；dxy head64→256→2 ReLU。训练用真实native点数的长度bit，正式生成由LLM预测bit和tuple个数决定点数，不将TEST真实点数传decoder。GPS使用官方stage3累计percent、Shapely路线插值和经纬度offset反归一化；按官方实现记录其clipping与插值细节后再做生成。当前预处理没有执行GPS解码。

## 训练与代码/论文差异

Stage1从头训练整个RQ-VAE，road embedding也训练。AdamW(lr1e-4, betas默认0.9/0.999, eps1e-8, weight_decay默认0.01)，100epoch，timm cosine，warmup10epoch从1e-6起、最低1e-5，无clip、无early stop，默认最后epoch。BF16 autocast、参数FP32，seed42。源码stage1_main调用accelerate.set_seed，而非utils.set_seed，因此没有额外强制cudnn deterministic=True；实际flags保存run.json。

**batch冲突**：论文每卡256；官方 YAML512，README4进程。按 Notion“官方默认超参”先以每rank512、4rank、全局2048为准；若硬件要求调整，必须先公开记录实际microbatch/accumulation/有效batch与loss权重，不暗中缩小预算。4090与论文A100不同，报告实测时间/显存。保留未改模型与逐step损失；外部封装仅增加运行元数据、全量数据路径与可恢复checkpoint。工程smoke另记，不计入正式100epoch。

Stage2以本地Qwen3-1.7B官方结构加载；模型文件SHA已有审计，HF原始commit缺失须标明。官方新增词包括road、RQ及长度标记；PEFT trainable_token_indices 明确训练这些输入行，LoRA r16/alpha32/dropout0.05覆盖q/k/v/o/gate/up/down。完整默认预算：per-device16×4，有效batch64，2epoch，AdamW lr5e-4、wd1e-4、linear、warmup0.05、clip1、BF16、grad checkpoint、ZeRO2 CPU optimizer offload。正式开始前仍需检查当前依赖对新增词 tied output 的行为和全量上下文显存。

## 评测与门槛

沿用官方stage4八指标，全官方TEST条件逐条生成。HTP只生成采样长度type和pattern序列；road序列在条件中，不是LLM生成目标。PR-Dist是距离分布JSD（非平均距离），越低越好；额外保留PR-Wasserstein米与物理指标，不替代原表。Table1参考：Chengdu T=.00027/GPat=.84360/RPat=.94118/PR=.02955；Porto T=.00020/GPat=.83019/RPat=.92683/PR=.01799。四项各自 `abs(reproduced-reference)/abs(reference)≤0.10` 为阶段0数值匹配gate。验证集用于诊断；不据TEST调参。未达标按 Notion排查版本/种子，仍不匹配就完整公开实际基线。完成前不声称阶段0、H1–H4成立。

## 强制方法变化表

| 方法组成 | 官方 HTP | 本次全量复现 | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 整native trip | 同官方，不截1024 | 否 |
| 视图构造与覆盖范围 | 完整点序列，无多视图 | 相同 | 否 |
| 输入特征与单位 | MBR归一化lon/lat度、路线 | 相同 | 否 |
| encoder/downsampling | 原始Unet，stride2三次，全局注意力 | 原文件直接导入 | 否 |
| token时间/空间支持 | 约每8点一个RQ tuple，但全局感受野 | 相同，不宣称独立块 | 否 |
| quantizer/codebook | 梯度RQ32/64/128/256，64维 | 相同，无kmeans/EMA | 否 |
| decoder与输出时间锚点 | 上采样、长度bit、路线条件percent/dxy | 相同；预处理未解码 | 否 |
| 初始化与冻结模块 | 均匀码本、默认网络初始化、路嵌入训练 | 相同；路嵌入源SHA固定 | 否 |
| reconstruction/VQ loss | percent+dxy+四层累计RQ | 相同 | 否 |
| 新增loss与权重 | 无 | 无 | 否 |
| 训练数据与超参数 | 官方90%TRAIN；100epoch；512×4 | 完整TRAIN再留5%用户组验证；其余默认；uv锁/4090 | 数据验证留出与环境不同 |
| 评估对齐与指标 | 完整TEST，8分布指标 | 相同，额外报告诊断；10%匹配gate来自Notion | 只增加报告 |
