# htp_porto_full_seed42

状态：completed。Git：f158318273cb2add6c187bb2765ca314930c9138。

RQ训练/工程检查记录；完整SFT、生成及表1比较尚需另行完成。

## 完整运行记录

```json
{
  "experiment_id": "htp_porto_full_seed42",
  "run": {
    "experiment_id": "htp_porto_full_seed42",
    "status": "completed",
    "city": "porto",
    "git_revision": "f158318273cb2add6c187bb2765ca314930c9138",
    "upstream_revision": "66b5f0ccb4b685d5a75729c5ae7e1e8b81b68d75",
    "started_utc": "2026-11-13T10:12:01.266629+00:00",
    "seed": 42,
    "command": "/workspace/guozuyu/HTP-full-reproduction-20261113/src/htp_reproduction/train_stage1.py --city porto --exp-name htp_porto_full_seed42 --seed 42 --expected-world-size 4 --data-dir artifacts/data_v2",
    "cuda_visible_devices": "0,1,2,3",
    "world_size": 4,
    "smoke_steps": 0,
    "scope": "full Notion stage0 RQ-VAE",
    "torch_version": "2.7.1+cu126",
    "cuda_version": "12.6",
    "precision": "bf16 autocast, FP32 parameters",
    "output": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/htp_porto_full_seed42",
    "cudnn_deterministic": false,
    "cudnn_benchmark": false,
    "data_preparation": {
      "experiment_id": "full_prepare_porto_v2",
      "status": "completed",
      "git_revision": "c153edd91fde4b1ffa6ce37e29a252e9386998be",
      "city": "porto",
      "split_seed": 20261113,
      "command": "/workspace/guozuyu/HTP-full-reproduction-20261113/src/htp_reproduction/prepare.py --city porto --output artifacts/data_v2/porto --experiment-id full_prepare_porto_v2",
      "source": "/workspace/guozuyu/htp_data/traj_data/porto",
      "output": "artifacts/data_v2/porto",
      "started_utc": "2026-11-13T00:33:32.515297+00:00",
      "gpu_hours": 0,
      "scope": "Full official TRAIN minus 5% user groups; full official TEST. No subsampling.",
      "source_sha256": {
        "traj.parquet": "975b521e929bc248bc5534718a6a043f56d918c546ed6fe5109eb9161bcb45e8",
        "traj_rel_info.parquet": "bb6f744c75887c358b5005dc9687381d145333ebbe80ec9ac91b2f343f47b44a",
        "train_index.npy": "3c833f86cef5ab822d7b67fd8b127e8fa63d46a7ee16876632add0bdd7dabe47",
        "test_index.npy": "d7ef922e342842384617fc8696593452209b56d59260821cb0a8c1dbb7f477f4",
        "rn/edge_info.csv": "021ac689cf64afcd8a695af70a8b21a75139db375e9d59ec4ff458537cf0eaf5",
        "rn/edge_graph.csv": "17e217228dc732ad5805bfe4a82bdcc5e6ae1b78b5ce42ba5fe5d27e40dbcec4",
        "road_emb_128d.pt": "07fc645d4a696b7e1352fe85fd807408e9b5f4dc9ea5144ae9bdbda37e9c63d8",
        "z_score.json": "bc0f46d2386075eb730b41b23abd940c7ad3fec07d7a3efa34d17c6a3b3ed53e"
      },
      "parquet_engine": "pyarrow (nested-list compatibility fix; upstream fastparquet failed)",
      "counts": {
        "train": 513770,
        "validation": 24223,
        "test": 59778
      },
      "official_train_count": 537993,
      "held_out_user_count": 22,
      "users": {
        "train": 417,
        "validation": 22,
        "test": 438
      },
      "train_validation_user_overlap": 0,
      "train_test_user_overlap": 416,
      "validation_fraction_of_official_train": 0.04502474939265009,
      "split_caveat": "Official TEST is trip-random and may share users/roads with TRAIN; no held-out-user/road test claim. Validation users are disjoint.",
      "road_counts": {
        "train": 9864,
        "validation": 7856,
        "test": 8622
      },
      "lengths": {
        "train": {
          "points_min": 20,
          "points_max": 198,
          "points_mean": 42.89518072289157,
          "route_min": 10,
          "route_max": 128
        },
        "validation": {
          "points_min": 20,
          "points_max": 159,
          "points_mean": 42.430582504231516,
          "route_min": 10,
          "route_max": 128
        },
        "test": {
          "points_min": 20,
          "points_max": 171,
          "points_mean": 43.00061895680685,
          "route_min": 10,
          "route_max": 128
        }
      },
      "output_sha256": {
        "processed_train_traj.pkl": "662c6780a7a49b86a63071a7879702ed45b6423fbe265a414b78a790b201b0c5",
        "train_index.npy": "39eae02f4f34b9cde64c90ea747685b45ad24fa59b1933eddb70791f435a430e",
        "processed_validation_traj.pkl": "18887b02980ab21051b833fea621f8bbd0537c7cc2bfb0f3c7c971f3e0d8504d",
        "validation_index.npy": "167adfdd5bb6cb9200b314a224171c8f2a7181888908ff2663dedbf7c60a0bb1",
        "processed_test_traj.pkl": "08f62bc566f640a3c44fdfbc7d54e3d7f58a0a75430b1863b21af1f4e88eef18",
        "test_index.npy": "d7ef922e342842384617fc8696593452209b56d59260821cb0a8c1dbb7f477f4",
        "z_score.json": "dd680ae137f9e141a8a24b232d903ef90e265beb5f98b343bd0fa7018e2fd12f"
      },
      "normalization": {
        "mean_dx": 3.656755127872294e-06,
        "mean_dy": 4.5033012106115625e-06,
        "std_dx": 7.048326651864434e-05,
        "std_dy": 8.792879693029853e-05,
        "mean_percent_dist": 0.022872673448197493,
        "std_percent_dist": 0.019933930945183566
      },
      "train_validation_road_overlap": 7838,
      "train_test_road_overlap": 8589,
      "elapsed_seconds": 296.9570182040334
    },
    "resolved_config": {
      "data_dir": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/data_v2",
      "city": "porto",
      "save_dir": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto",
      "save_per": 1,
      "start_epoch": 0,
      "mbr": {
        "min_lon": -8.69,
        "min_lat": 41.13,
        "max_lon": -8.55,
        "max_lat": 41.19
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
      "num_roads": 10537,
      "args_settings": {
        "seed": 42,
        "city": "porto",
        "exp_name": "htp_porto_full_seed42"
      }
    },
    "per_rank_batch": 512,
    "effective_batch": 2048,
    "resume_controls": {
      "config": {
        "data_dir": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/data_v2",
        "city": "porto",
        "save_dir": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto",
        "save_per": 1,
        "start_epoch": 0,
        "mbr": {
          "min_lon": -8.69,
          "min_lat": 41.13,
          "max_lon": -8.55,
          "max_lat": 41.19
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
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/data_v2/porto/processed_train_traj.pkl": "662c6780a7a49b86a63071a7879702ed45b6423fbe265a414b78a790b201b0c5",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/data_v2/porto/train_index.npy": "39eae02f4f34b9cde64c90ea747685b45ad24fa59b1933eddb70791f435a430e",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/data_v2/porto/processed_validation_traj.pkl": "18887b02980ab21051b833fea621f8bbd0537c7cc2bfb0f3c7c971f3e0d8504d",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/data_v2/porto/validation_index.npy": "167adfdd5bb6cb9200b314a224171c8f2a7181888908ff2663dedbf7c60a0bb1",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/data_v2/porto/processed_test_traj.pkl": "08f62bc566f640a3c44fdfbc7d54e3d7f58a0a75430b1863b21af1f4e88eef18",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/data_v2/porto/test_index.npy": "d7ef922e342842384617fc8696593452209b56d59260821cb0a8c1dbb7f477f4",
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/data_v2/porto/z_score.json": "dd680ae137f9e141a8a24b232d903ef90e265beb5f98b343bd0fa7018e2fd12f"
    },
    "training_dataset_rows": 513770,
    "model_parameters": 10148869,
    "completed_epochs": 100,
    "optimizer_steps": 25100,
    "last_epoch": {
      "epoch": 100,
      "optimizer_steps": 25100,
      "loss": 0.6310827691716502,
      "recon_loss": 0.5434277430473571,
      "quant_loss": 0.08765502608718863,
      "percent_loss": 0.09430903223050068,
      "dxy_loss": 0.4491187108168564,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 129.39901472069323,
      "lr": 1.002220478354208e-05
    },
    "resume_checkpoint": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/htp_porto_full_seed42/recovery/epoch_100",
    "training_seconds": 14229.263611003757,
    "peak_memory_mib_per_rank": [
      10257.033203125,
      10257.681640625,
      10252.24609375,
      10277.0380859375
    ],
    "encoder_max_update_from_seeded_init": 0.04128900170326233,
    "first_codebook_max_update_from_seeded_init": 1.2978988885879517,
    "checkpoint_sha256": "c1102b41e71811d791dd62db45bccb237cb0c44fb7e7e5358fe951015ed4aa8f",
    "elapsed_seconds": 14244.46121324785,
    "gpu_hours": 15.827179125830945
  },
  "analysis_revision": "87415f7f5b778d6816873b15a83b51865d79cf14",
  "output": "artifacts/runs/porto/htp_porto_full_seed42",
  "launch": {
    "experiment_id": "htp_porto_full_seed42",
    "git_revision": "f158318273cb2add6c187bb2765ca314930c9138",
    "command": "uv run --frozen accelerate launch --multi_gpu --num_processes 4 --num_machines 1 --mixed_precision bf16 --main_process_port 29672 --num_cpu_threads_per_process 4 -m htp_reproduction.train_stage1 --city porto --exp-name htp_porto_full_seed42 --seed 42 --expected-world-size 4 --data-dir artifacts/data_v2",
    "environment": {
      "CUDA_VISIBLE_DEVICES": "0,1,2,3",
      "OMP_NUM_THREADS": "4",
      "MKL_NUM_THREADS": "4",
      "TOKENIZERS_PARALLELISM": "false"
    },
    "started_utc": "2026-11-13T10:11:11.501632+00:00",
    "idle_preflight": {
      "0": [
        1,
        0
      ],
      "1": [
        1,
        0
      ],
      "2": [
        1,
        0
      ],
      "3": [
        1,
        0
      ],
      "4": [
        5460,
        79
      ],
      "5": [
        5456,
        70
      ],
      "6": [
        5460,
        90
      ],
      "7": [
        5460,
        97
      ]
    },
    "log": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/logs/htp_porto_full_seed42.log",
    "exit_code": 0,
    "elapsed_seconds": 14298.2062274497
  },
  "launcher_attempts": [],
  "checkpoint_check": {
    "check_type": "terminal_RQ_artifact_verification",
    "status": "passed",
    "run": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/porto/htp_porto_full_seed42",
    "analysis_revision": "87415f7f5b778d6816873b15a83b51865d79cf14",
    "device": "cpu",
    "resume_execution_tested": false,
    "training_revision": "f158318273cb2add6c187bb2765ca314930c9138",
    "completed_epochs": 100,
    "optimizer_steps": 25100,
    "training_rows": 513770,
    "checked_source_hashes": 15,
    "checkpoint_sha256": "c1102b41e71811d791dd62db45bccb237cb0c44fb7e7e5358fe951015ed4aa8f",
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
      "random_states_0.pkl": "eae5fbe58b320aadbc1660661ddeccdbecf4126450839ea90572af0a96f91e09",
      "random_states_1.pkl": "1ff1b45779cac6bb635b1d8f1a889f2b7c42034c38b6b1facebeb0cc2fd34682",
      "random_states_2.pkl": "40b67585b5067477de8223378d90f5f9fabc4b11ab7148a168880c96791231f5",
      "random_states_3.pkl": "1451a1b30ff42e2ac9a32ef57924dd1d43c3bca01de1f60fcc7c683e017e1a19",
      "custom_checkpoint_0.pkl": "5f2ff81c46396b6fc3f9246aaaa81827ed0553bbcab928d0a7017c9b2033342b",
      "optimizer.bin": "86e080d968fc73ef1ae59f89d3dc1a1f8022c163b6747d073c37d44fe48759b0",
      "model.safetensors": "d9d4f73927e5b29a31f3cd2fbc56c2154657cbb0255da9b616881c40291c5c93"
    },
    "scope": "Checks budgets, frozen sources/data, finite tensors, exact saved weights, optimizer steps and recovery files. Does not execute a resumed optimizer update or measure generation quality.",
    "elapsed_seconds": 13.53028810955584
  },
  "artifact_check": {
    "status": "passed",
    "checked_utc": "2026-11-13T15:03:49.497154+00:00",
    "analysis_revision": "87415f7f5b778d6816873b15a83b51865d79cf14",
    "checkpoint_sha256": "c1102b41e71811d791dd62db45bccb237cb0c44fb7e7e5358fe951015ed4aa8f",
    "finite_tensors": 620,
    "source_hashes": 15,
    "epochs": 100,
    "optimizer_steps": 25100,
    "scope": "Independent readback of existing fullRQ completion; no training or resume execution repeated."
  },
  "epochs": [
    {
      "epoch": 1,
      "optimizer_steps": 251,
      "loss": 1.9701183136715832,
      "recon_loss": 1.9263355986055626,
      "quant_loss": 0.04378271787483023,
      "percent_loss": 0.9212748761552264,
      "dxy_loss": 1.0050607215598284,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 155.04133379645646,
      "lr": 1e-06
    },
    {
      "epoch": 2,
      "optimizer_steps": 502,
      "loss": 1.838941820351726,
      "recon_loss": 1.7553241951057161,
      "quant_loss": 0.08361762542782196,
      "percent_loss": 0.7660049086073005,
      "dxy_loss": 0.9893192860234781,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 140.3100155312568,
      "lr": 1.09e-05
    },
    {
      "epoch": 3,
      "optimizer_steps": 753,
      "loss": 1.781201523376176,
      "recon_loss": 1.6097477237541837,
      "quant_loss": 0.1714538003492403,
      "percent_loss": 0.6517030547458337,
      "dxy_loss": 0.9580446674648034,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 158.8938536196947,
      "lr": 2.08e-05
    },
    {
      "epoch": 4,
      "optimizer_steps": 1004,
      "loss": 1.8715942399910246,
      "recon_loss": 1.4728311043811508,
      "quant_loss": 0.3987631359957604,
      "percent_loss": 0.5692229226409676,
      "dxy_loss": 0.9036081807903085,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 140.52729200944304,
      "lr": 3.07e-05
    },
    {
      "epoch": 5,
      "optimizer_steps": 1255,
      "loss": 1.9130006310236882,
      "recon_loss": 1.3642058257325238,
      "quant_loss": 0.5487948049349614,
      "percent_loss": 0.525863507354402,
      "dxy_loss": 0.8383423170126767,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 139.6331885959953,
      "lr": 4.06e-05
    },
    {
      "epoch": 6,
      "optimizer_steps": 1506,
      "loss": 1.779448815194734,
      "recon_loss": 1.2755359259259653,
      "quant_loss": 0.5039128905748466,
      "percent_loss": 0.4941315429500375,
      "dxy_loss": 0.7814043823822561,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 139.0910522248596,
      "lr": 5.0499999999999994e-05
    },
    {
      "epoch": 7,
      "optimizer_steps": 1757,
      "loss": 1.5888626793941178,
      "recon_loss": 1.2087747750291786,
      "quant_loss": 0.3800879078082354,
      "percent_loss": 0.46794675783332124,
      "dxy_loss": 0.7408280184425681,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 138.72624627500772,
      "lr": 6.04e-05
    },
    {
      "epoch": 8,
      "optimizer_steps": 2008,
      "loss": 1.4477330623157472,
      "recon_loss": 1.1581440927735362,
      "quant_loss": 0.28958897144196044,
      "percent_loss": 0.44939512916770114,
      "dxy_loss": 0.7087489620622885,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 138.93060623668134,
      "lr": 7.03e-05
    },
    {
      "epoch": 9,
      "optimizer_steps": 2259,
      "loss": 1.3298453167377715,
      "recon_loss": 1.1220292394379696,
      "quant_loss": 0.20781607878398137,
      "percent_loss": 0.43490932451420095,
      "dxy_loss": 0.6871199143004132,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 138.84127440303564,
      "lr": 8.02e-05
    },
    {
      "epoch": 10,
      "optimizer_steps": 2510,
      "loss": 1.247261811656306,
      "recon_loss": 1.091646266054822,
      "quant_loss": 0.15561554632131083,
      "percent_loss": 0.4221992160813267,
      "dxy_loss": 0.6694470517545107,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 137.5417027398944,
      "lr": 9.01e-05
    },
    {
      "epoch": 11,
      "optimizer_steps": 2761,
      "loss": 1.190643517263382,
      "recon_loss": 1.064803942147479,
      "quant_loss": 0.12583957579120458,
      "percent_loss": 0.4081110544947989,
      "dxy_loss": 0.6566928867324889,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 154.7196613084525,
      "lr": 9.779754323328192e-05
    },
    {
      "epoch": 12,
      "optimizer_steps": 3012,
      "loss": 1.1464032853742046,
      "recon_loss": 1.0241478353263846,
      "quant_loss": 0.12225545173978426,
      "percent_loss": 0.3796573495009981,
      "dxy_loss": 0.6444904861222225,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 147.53667627461255,
      "lr": 9.733963460294015e-05
    },
    {
      "epoch": 13,
      "optimizer_steps": 3263,
      "loss": 1.0864043049365877,
      "recon_loss": 0.9869351787158692,
      "quant_loss": 0.09946912681439009,
      "percent_loss": 0.353420177036785,
      "dxy_loss": 0.6335150020056037,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 139.55198714137077,
      "lr": 9.683994186497131e-05
    },
    {
      "epoch": 14,
      "optimizer_steps": 3514,
      "loss": 1.046659343449243,
      "recon_loss": 0.9586042007245865,
      "quant_loss": 0.08805514446114639,
      "percent_loss": 0.33455607588903835,
      "dxy_loss": 0.624048125280802,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 140.75218933820724,
      "lr": 9.629895815577916e-05
    },
    {
      "epoch": 15,
      "optimizer_steps": 3765,
      "loss": 1.0076454284775305,
      "recon_loss": 0.930493089366719,
      "quant_loss": 0.07715233929633382,
      "percent_loss": 0.3172193057686684,
      "dxy_loss": 0.6132737831527968,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 140.3631361592561,
      "lr": 9.571721736097089e-05
    },
    {
      "epoch": 16,
      "optimizer_steps": 4016,
      "loss": 0.980340152266491,
      "recon_loss": 0.9062861682646778,
      "quant_loss": 0.0740539837049773,
      "percent_loss": 0.29934913380093786,
      "dxy_loss": 0.6069370355620327,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 140.1889824476093,
      "lr": 9.509529358847655e-05
    },
    {
      "epoch": 17,
      "optimizer_steps": 4267,
      "loss": 0.949303141450027,
      "recon_loss": 0.8803239015350304,
      "quant_loss": 0.06897923925082641,
      "percent_loss": 0.2806111374996098,
      "dxy_loss": 0.5997127633526981,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 138.52241077274084,
      "lr": 9.443380060197386e-05
    },
    {
      "epoch": 18,
      "optimizer_steps": 4518,
      "loss": 0.9253631290567823,
      "recon_loss": 0.8596450993383074,
      "quant_loss": 0.06571802909511969,
      "percent_loss": 0.2659494559840852,
      "dxy_loss": 0.5936956428792847,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 135.85370241478086,
      "lr": 9.373339121517747e-05
    },
    {
      "epoch": 19,
      "optimizer_steps": 4769,
      "loss": 0.9012829634060423,
      "recon_loss": 0.8387692841994335,
      "quant_loss": 0.0625136797817283,
      "percent_loss": 0.2522099449399458,
      "dxy_loss": 0.5865593392001205,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 139.6714092362672,
      "lr": 9.299475664759068e-05
    },
    {
      "epoch": 20,
      "optimizer_steps": 5020,
      "loss": 0.886710238943537,
      "recon_loss": 0.8247310113740632,
      "quant_loss": 0.06197922866776645,
      "percent_loss": 0.24289788943956572,
      "dxy_loss": 0.5818331209846227,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 162.0090708360076,
      "lr": 9.221862584235528e-05
    },
    {
      "epoch": 21,
      "optimizer_steps": 5271,
      "loss": 0.8739276807384188,
      "recon_loss": 0.813144806015539,
      "quant_loss": 0.06078287443346474,
      "percent_loss": 0.2354281891834926,
      "dxy_loss": 0.5777166165500524,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 139.91573843732476,
      "lr": 9.140576474687264e-05
    },
    {
      "epoch": 22,
      "optimizer_steps": 5522,
      "loss": 0.8593495140275157,
      "recon_loss": 0.8005175107859995,
      "quant_loss": 0.05883200259218772,
      "percent_loss": 0.2283311430735892,
      "dxy_loss": 0.5721863675639924,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 138.07927763834596,
      "lr": 9.055697555690607e-05
    },
    {
      "epoch": 23,
      "optimizer_steps": 5773,
      "loss": 0.8474669662486034,
      "recon_loss": 0.7901474693975601,
      "quant_loss": 0.05731949680280757,
      "percent_loss": 0.22244390245690288,
      "dxy_loss": 0.5677035666141377,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 139.4225461203605,
      "lr": 8.967309592491052e-05
    },
    {
      "epoch": 24,
      "optimizer_steps": 6024,
      "loss": 0.8366356137620501,
      "recon_loss": 0.7798428500434792,
      "quant_loss": 0.0567927630952155,
      "percent_loss": 0.21697750803365176,
      "dxy_loss": 0.5628653412083705,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 138.3619132246822,
      "lr": 8.875499813337069e-05
    },
    {
      "epoch": 25,
      "optimizer_steps": 6275,
      "loss": 0.8267433411215406,
      "recon_loss": 0.7716695608133339,
      "quant_loss": 0.055073780215445504,
      "percent_loss": 0.2124956827981776,
      "dxy_loss": 0.559173878326834,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 142.07392380200326,
      "lr": 8.780358823396352e-05
    },
    {
      "epoch": 26,
      "optimizer_steps": 6526,
      "loss": 0.8153920384992166,
      "recon_loss": 0.7601792967295742,
      "quant_loss": 0.055212741372624476,
      "percent_loss": 0.20563418081260298,
      "dxy_loss": 0.5545451158427622,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 140.79125020839274,
      "lr": 8.681980515339464e-05
    },
    {
      "epoch": 27,
      "optimizer_steps": 6777,
      "loss": 0.8046687924529452,
      "recon_loss": 0.7474738062021742,
      "quant_loss": 0.05719498664407854,
      "percent_loss": 0.19607118117916156,
      "dxy_loss": 0.551402625067538,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 139.25482742488384,
      "lr": 8.5804619766791e-05
    },
    {
      "epoch": 28,
      "optimizer_steps": 7028,
      "loss": 0.7942532132939989,
      "recon_loss": 0.7360040302058141,
      "quant_loss": 0.05824918351488641,
      "percent_loss": 0.1875662799048946,
      "dxy_loss": 0.5484377502860776,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 137.7963109817356,
      "lr": 8.475903393956434e-05
    },
    {
      "epoch": 29,
      "optimizer_steps": 7279,
      "loss": 0.782382508673041,
      "recon_loss": 0.7234131530580292,
      "quant_loss": 0.058969356720725376,
      "percent_loss": 0.17890917687895763,
      "dxy_loss": 0.544503977307048,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 162.56736757420003,
      "lr": 8.368407953869104e-05
    },
    {
      "epoch": 30,
      "optimizer_steps": 7530,
      "loss": 0.7749292168959203,
      "recon_loss": 0.7152145916959679,
      "quant_loss": 0.0597146250589554,
      "percent_loss": 0.17358123012391694,
      "dxy_loss": 0.5416333608002777,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 138.21689341403544,
      "lr": 8.258081741438395e-05
    },
    {
      "epoch": 31,
      "optimizer_steps": 7781,
      "loss": 0.7654813426543042,
      "recon_loss": 0.7046959770628181,
      "quant_loss": 0.06078536503491886,
      "percent_loss": 0.1670960384862594,
      "dxy_loss": 0.5375999384429825,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 140.95566859841347,
      "lr": 8.145033635316131e-05
    },
    {
      "epoch": 32,
      "optimizer_steps": 8032,
      "loss": 0.7597708035394015,
      "recon_loss": 0.6983803939890576,
      "quant_loss": 0.06139040906056465,
      "percent_loss": 0.1629829164371785,
      "dxy_loss": 0.535397477922924,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 139.00361276976764,
      "lr": 8.029375200334589e-05
    },
    {
      "epoch": 33,
      "optimizer_steps": 8283,
      "loss": 0.7504910153459268,
      "recon_loss": 0.6883025389624782,
      "quant_loss": 0.06218847644652622,
      "percent_loss": 0.1575259094634854,
      "dxy_loss": 0.5307766303598168,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 142.1276965457946,
      "lr": 7.911220577405484e-05
    },
    {
      "epoch": 34,
      "optimizer_steps": 8534,
      "loss": 0.7455330487503948,
      "recon_loss": 0.682851464684266,
      "quant_loss": 0.06268158392513178,
      "percent_loss": 0.15422610821298868,
      "dxy_loss": 0.5286253569907401,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 138.6514142062515,
      "lr": 7.790686370876671e-05
    },
    {
      "epoch": 35,
      "optimizer_steps": 8785,
      "loss": 0.7394540400144114,
      "recon_loss": 0.6763167076733008,
      "quant_loss": 0.0631373323522419,
      "percent_loss": 0.15085580971730184,
      "dxy_loss": 0.5254608981044169,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 141.7081754989922,
      "lr": 7.667891533457719e-05
    },
    {
      "epoch": 36,
      "optimizer_steps": 9036,
      "loss": 0.7350655433191247,
      "recon_loss": 0.6706824614944686,
      "quant_loss": 0.06438308211036056,
      "percent_loss": 0.14764881429384905,
      "dxy_loss": 0.5230336471560941,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 139.03014854341745,
      "lr": 7.542957248827961e-05
    },
    {
      "epoch": 37,
      "optimizer_steps": 9287,
      "loss": 0.7302237127525398,
      "recon_loss": 0.6653704175436165,
      "quant_loss": 0.0648532950048487,
      "percent_loss": 0.14478598935789322,
      "dxy_loss": 0.5205844283341412,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 152.3670542407781,
      "lr": 7.416006812042828e-05
    },
    {
      "epoch": 38,
      "optimizer_steps": 9538,
      "loss": 0.7249803229038458,
      "recon_loss": 0.6592654493225523,
      "quant_loss": 0.06571487301359495,
      "percent_loss": 0.14182487148717343,
      "dxy_loss": 0.5174405778724834,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 155.10420227982104,
      "lr": 7.287165507856512e-05
    },
    {
      "epoch": 39,
      "optimizer_steps": 9789,
      "loss": 0.7211004856573158,
      "recon_loss": 0.6547067246114116,
      "quant_loss": 0.06639376145034316,
      "percent_loss": 0.1394336856085347,
      "dxy_loss": 0.5152730394110262,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 140.84956135973334,
      "lr": 7.156560487081051e-05
    },
    {
      "epoch": 40,
      "optimizer_steps": 10040,
      "loss": 0.717328310547122,
      "recon_loss": 0.6504433253015655,
      "quant_loss": 0.06688498492274746,
      "percent_loss": 0.13719445723758275,
      "dxy_loss": 0.5132488674851527,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 137.56306167133152,
      "lr": 7.024320641103812e-05
    },
    {
      "epoch": 41,
      "optimizer_steps": 10291,
      "loss": 0.7112163885299903,
      "recon_loss": 0.6440571214692051,
      "quant_loss": 0.06715926678992244,
      "percent_loss": 0.13465875513347023,
      "dxy_loss": 0.5093983670332992,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 140.65462871827185,
      "lr": 6.890576474687264e-05
    },
    {
      "epoch": 42,
      "optimizer_steps": 10542,
      "loss": 0.7060341164172883,
      "recon_loss": 0.638897400750107,
      "quant_loss": 0.06713671606419927,
      "percent_loss": 0.13230677712634503,
      "dxy_loss": 0.5065906237796008,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 139.54764434695244,
      "lr": 6.755459977176533e-05
    },
    {
      "epoch": 43,
      "optimizer_steps": 10793,
      "loss": 0.7028339284349723,
      "recon_loss": 0.6356315672160144,
      "quant_loss": 0.06720236127461451,
      "percent_loss": 0.1306225338735547,
      "dxy_loss": 0.5050090330530448,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 143.73069544881582,
      "lr": 6.619104492241846e-05
    },
    {
      "epoch": 44,
      "optimizer_steps": 11044,
      "loss": 0.6991921229310245,
      "recon_loss": 0.6313554041414147,
      "quant_loss": 0.06783671834064552,
      "percent_loss": 0.12887009376459624,
      "dxy_loss": 0.5024853103248722,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 139.57420827448368,
      "lr": 6.481644586284443e-05
    },
    {
      "epoch": 45,
      "optimizer_steps": 11295,
      "loss": 0.6953335941669001,
      "recon_loss": 0.6275589611544552,
      "quant_loss": 0.06777463383616442,
      "percent_loss": 0.127279552605107,
      "dxy_loss": 0.5002794085864527,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 140.1939556002617,
      "lr": 6.343215915635762e-05
    },
    {
      "epoch": 46,
      "optimizer_steps": 11546,
      "loss": 0.6927094287962553,
      "recon_loss": 0.6245428818274305,
      "quant_loss": 0.068166546705383,
      "percent_loss": 0.12594276700035273,
      "dxy_loss": 0.4986001145970299,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 156.34356857649982,
      "lr": 6.20395509268104e-05
    },
    {
      "epoch": 47,
      "optimizer_steps": 11797,
      "loss": 0.6904902913537159,
      "recon_loss": 0.621814057112215,
      "quant_loss": 0.06867623466449192,
      "percent_loss": 0.12464340316851538,
      "dxy_loss": 0.4971706531496637,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 135.5967389717698,
      "lr": 6.0639995510393704e-05
    },
    {
      "epoch": 48,
      "optimizer_steps": 12048,
      "loss": 0.6866743000023868,
      "recon_loss": 0.6183503842448809,
      "quant_loss": 0.06832391510817754,
      "percent_loss": 0.12336890425429163,
      "dxy_loss": 0.4949814804877893,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 138.59463737532496,
      "lr": 5.9234874099333146e-05
    },
    {
      "epoch": 49,
      "optimizer_steps": 12299,
      "loss": 0.682892489065212,
      "recon_loss": 0.6142359007283511,
      "quant_loss": 0.0686565878099773,
      "percent_loss": 0.12192379225386804,
      "dxy_loss": 0.49231210897168315,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 138.66333868727088,
      "lr": 5.782557337881911e-05
    },
    {
      "epoch": 50,
      "optimizer_steps": 12550,
      "loss": 0.6813223753198684,
      "recon_loss": 0.6120055996445546,
      "quant_loss": 0.06931677497774956,
      "percent_loss": 0.12089918474425596,
      "dxy_loss": 0.49110641502645386,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 138.91385670006275,
      "lr": 5.641348415851577e-05
    },
    {
      "epoch": 51,
      "optimizer_steps": 12801,
      "loss": 0.677527962512229,
      "recon_loss": 0.6085513898457189,
      "quant_loss": 0.06897657353104467,
      "percent_loss": 0.11960533409717074,
      "dxy_loss": 0.4889460558375989,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 138.90231548249722,
      "lr": 5.5e-05
    },
    {
      "epoch": 52,
      "optimizer_steps": 13052,
      "loss": 0.6755672631510701,
      "recon_loss": 0.605949733717983,
      "quant_loss": 0.06961752920303924,
      "percent_loss": 0.11858198458544049,
      "dxy_loss": 0.4873677493922739,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 140.1532648690045,
      "lr": 5.358651584148423e-05
    },
    {
      "epoch": 53,
      "optimizer_steps": 13303,
      "loss": 0.672989381321398,
      "recon_loss": 0.6033676476236358,
      "quant_loss": 0.06962173374228743,
      "percent_loss": 0.11764151174797717,
      "dxy_loss": 0.4857261363431752,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 138.5914370995015,
      "lr": 5.21744266211809e-05
    },
    {
      "epoch": 54,
      "optimizer_steps": 13554,
      "loss": 0.6715094542717078,
      "recon_loss": 0.6009647706115389,
      "quant_loss": 0.07054468299228832,
      "percent_loss": 0.11677187436308518,
      "dxy_loss": 0.4841928963820298,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 141.11660775355995,
      "lr": 5.076512590066686e-05
    },
    {
      "epoch": 55,
      "optimizer_steps": 13805,
      "loss": 0.667829521742475,
      "recon_loss": 0.5977918096035125,
      "quant_loss": 0.07003771141913545,
      "percent_loss": 0.11564122769699628,
      "dxy_loss": 0.4821505819361998,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 140.45674965530634,
      "lr": 4.9360004489606314e-05
    },
    {
      "epoch": 56,
      "optimizer_steps": 14056,
      "loss": 0.667671784817935,
      "recon_loss": 0.596697322222816,
      "quant_loss": 0.070974462951322,
      "percent_loss": 0.11508045637186068,
      "dxy_loss": 0.48161686565059114,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 141.78346089832485,
      "lr": 4.796044907318961e-05
    },
    {
      "epoch": 57,
      "optimizer_steps": 14307,
      "loss": 0.6647562195224116,
      "recon_loss": 0.5936267953588668,
      "quant_loss": 0.07112942401512685,
      "percent_loss": 0.11403577437854383,
      "dxy_loss": 0.47959102004529,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 148.02641723491251,
      "lr": 4.65678408436424e-05
    },
    {
      "epoch": 58,
      "optimizer_steps": 14558,
      "loss": 0.6623816379750392,
      "recon_loss": 0.5909238700491498,
      "quant_loss": 0.07145776811141179,
      "percent_loss": 0.1131452080381819,
      "dxy_loss": 0.4777786622484367,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 139.47316845692694,
      "lr": 4.51835541371556e-05
    },
    {
      "epoch": 59,
      "optimizer_steps": 14809,
      "loss": 0.6605628172596137,
      "recon_loss": 0.5890198343422308,
      "quant_loss": 0.07154298299901277,
      "percent_loss": 0.11247459442848229,
      "dxy_loss": 0.4765452396465963,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 142.36744407378137,
      "lr": 4.3808955077581534e-05
    },
    {
      "epoch": 60,
      "optimizer_steps": 15060,
      "loss": 0.658924265924203,
      "recon_loss": 0.5869572711774552,
      "quant_loss": 0.07196699420502224,
      "percent_loss": 0.11159058581607276,
      "dxy_loss": 0.4753666851387556,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 141.023602982983,
      "lr": 4.2445400228234686e-05
    },
    {
      "epoch": 61,
      "optimizer_steps": 15311,
      "loss": 0.6576264124823756,
      "recon_loss": 0.5853996210957904,
      "quant_loss": 0.07222679014729551,
      "percent_loss": 0.111069248803702,
      "dxy_loss": 0.47433037236629727,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 141.12475166097283,
      "lr": 4.109423525312738e-05
    },
    {
      "epoch": 62,
      "optimizer_steps": 15562,
      "loss": 0.6560584690228877,
      "recon_loss": 0.5832532224545915,
      "quant_loss": 0.07280524565552572,
      "percent_loss": 0.11022153364650282,
      "dxy_loss": 0.4730316881995752,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 141.7074105013162,
      "lr": 3.975679358896189e-05
    },
    {
      "epoch": 63,
      "optimizer_steps": 15813,
      "loss": 0.6535583549880412,
      "recon_loss": 0.5806165497260265,
      "quant_loss": 0.07294180538074904,
      "percent_loss": 0.10928484272820303,
      "dxy_loss": 0.47133170765828325,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 140.37983075715601,
      "lr": 3.8434395129189505e-05
    },
    {
      "epoch": 64,
      "optimizer_steps": 16064,
      "loss": 0.6525150275087926,
      "recon_loss": 0.5791451194846773,
      "quant_loss": 0.0733699085064737,
      "percent_loss": 0.10880307199440867,
      "dxy_loss": 0.47034204730474616,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 138.98122048191726,
      "lr": 3.7128344921434866e-05
    },
    {
      "epoch": 65,
      "optimizer_steps": 16315,
      "loss": 0.6522183273418016,
      "recon_loss": 0.5781661914401796,
      "quant_loss": 0.07405213566415339,
      "percent_loss": 0.10833319554112822,
      "dxy_loss": 0.469832995706108,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 142.05986036174,
      "lr": 3.583993187957173e-05
    },
    {
      "epoch": 66,
      "optimizer_steps": 16566,
      "loss": 0.6507336960370798,
      "recon_loss": 0.5764318151896693,
      "quant_loss": 0.07430188065446705,
      "percent_loss": 0.10765385723476154,
      "dxy_loss": 0.4687779578732779,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 144.45217289030552,
      "lr": 3.45704275117204e-05
    },
    {
      "epoch": 67,
      "optimizer_steps": 16817,
      "loss": 0.6481112597354379,
      "recon_loss": 0.5738803803089605,
      "quant_loss": 0.07423087870665043,
      "percent_loss": 0.10678546609305054,
      "dxy_loss": 0.467094913570292,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 147.64377845823765,
      "lr": 3.3321084665422807e-05
    },
    {
      "epoch": 68,
      "optimizer_steps": 17068,
      "loss": 0.6476385506738229,
      "recon_loss": 0.572752550274015,
      "quant_loss": 0.07488600062985581,
      "percent_loss": 0.10623734881470641,
      "dxy_loss": 0.46651520167451455,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 147.3049503415823,
      "lr": 3.209313629123329e-05
    },
    {
      "epoch": 69,
      "optimizer_steps": 17319,
      "loss": 0.6459071872481312,
      "recon_loss": 0.5708898098107829,
      "quant_loss": 0.07501737774902606,
      "percent_loss": 0.10558165540822236,
      "dxy_loss": 0.46530815510754564,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 146.9670022688806,
      "lr": 3.088779422594514e-05
    },
    {
      "epoch": 70,
      "optimizer_steps": 17570,
      "loss": 0.6451559810643177,
      "recon_loss": 0.5695944760900095,
      "quant_loss": 0.07556150568671435,
      "percent_loss": 0.10499440551368126,
      "dxy_loss": 0.4646000702127043,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 143.86382070742548,
      "lr": 2.970624799665412e-05
    },
    {
      "epoch": 71,
      "optimizer_steps": 17821,
      "loss": 0.6433307275591619,
      "recon_loss": 0.5675854068768926,
      "quant_loss": 0.07574531927971963,
      "percent_loss": 0.10427043263418266,
      "dxy_loss": 0.4633149748660654,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 156.2446018308401,
      "lr": 2.8549663646838717e-05
    },
    {
      "epoch": 72,
      "optimizer_steps": 18072,
      "loss": 0.6427147382521534,
      "recon_loss": 0.5662952833975928,
      "quant_loss": 0.07641945535176066,
      "percent_loss": 0.10373754832017944,
      "dxy_loss": 0.46255773581950316,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 170.34526854753494,
      "lr": 2.7419182585616056e-05
    },
    {
      "epoch": 73,
      "optimizer_steps": 18323,
      "loss": 0.6433598659784195,
      "recon_loss": 0.565969262168227,
      "quant_loss": 0.07739060336493876,
      "percent_loss": 0.10349400708103085,
      "dxy_loss": 0.4624752551614051,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 166.0527300313115,
      "lr": 2.631592046130896e-05
    },
    {
      "epoch": 74,
      "optimizer_steps": 18574,
      "loss": 0.6410187405656533,
      "recon_loss": 0.5637820883694873,
      "quant_loss": 0.07723665224069143,
      "percent_loss": 0.10268477982733829,
      "dxy_loss": 0.46109730916550434,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 138.96505125053227,
      "lr": 2.5240966060435677e-05
    },
    {
      "epoch": 75,
      "optimizer_steps": 18825,
      "loss": 0.6405192023491955,
      "recon_loss": 0.5624967644889042,
      "quant_loss": 0.07802243841685859,
      "percent_loss": 0.10212990861252484,
      "dxy_loss": 0.46036685522334037,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 139.73696876689792,
      "lr": 2.4195380233209008e-05
    },
    {
      "epoch": 76,
      "optimizer_steps": 19076,
      "loss": 0.6394939071153739,
      "recon_loss": 0.5612960745435787,
      "quant_loss": 0.07819783233432656,
      "percent_loss": 0.10165062353786719,
      "dxy_loss": 0.45964545091666076,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 138.31633539497852,
      "lr": 2.3180194846605367e-05
    },
    {
      "epoch": 77,
      "optimizer_steps": 19327,
      "loss": 0.6388548131720478,
      "recon_loss": 0.5600464900591934,
      "quant_loss": 0.07880832251918268,
      "percent_loss": 0.10109337927602914,
      "dxy_loss": 0.4589531103156477,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 149.16533956117928,
      "lr": 2.2196411766036492e-05
    },
    {
      "epoch": 78,
      "optimizer_steps": 19578,
      "loss": 0.6379919939069634,
      "recon_loss": 0.558896740683284,
      "quant_loss": 0.07909525296394807,
      "percent_loss": 0.10062732797605821,
      "dxy_loss": 0.4582694125959123,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 138.053476491943,
      "lr": 2.124500186662932e-05
    },
    {
      "epoch": 79,
      "optimizer_steps": 19829,
      "loss": 0.637725627457953,
      "recon_loss": 0.558148269189069,
      "quant_loss": 0.07957735861024534,
      "percent_loss": 0.10025756399470022,
      "dxy_loss": 0.4578907050162673,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 140.73055970296264,
      "lr": 2.0326904075089492e-05
    },
    {
      "epoch": 80,
      "optimizer_steps": 20080,
      "loss": 0.6371835756943045,
      "recon_loss": 0.5568076061656275,
      "quant_loss": 0.08037596882369176,
      "percent_loss": 0.09982906400682441,
      "dxy_loss": 0.4569785422775375,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 139.63242720253766,
      "lr": 1.9443024443093935e-05
    },
    {
      "epoch": 81,
      "optimizer_steps": 20331,
      "loss": 0.6371512576284637,
      "recon_loss": 0.5560627617090347,
      "quant_loss": 0.08108849657246792,
      "percent_loss": 0.09952887333929539,
      "dxy_loss": 0.45653388851073634,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 139.2936732005328,
      "lr": 1.859423525312737e-05
    },
    {
      "epoch": 82,
      "optimizer_steps": 20582,
      "loss": 0.6365358481606639,
      "recon_loss": 0.5552005259639239,
      "quant_loss": 0.08133532256036403,
      "percent_loss": 0.09910590809387752,
      "dxy_loss": 0.4560946184266136,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 139.390608003363,
      "lr": 1.7781374157644725e-05
    },
    {
      "epoch": 83,
      "optimizer_steps": 20833,
      "loss": 0.6358280057213695,
      "recon_loss": 0.5537880537400682,
      "quant_loss": 0.08203995258239398,
      "percent_loss": 0.09862695723415846,
      "dxy_loss": 0.45516109606065597,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 136.91994195990264,
      "lr": 1.7005243352409334e-05
    },
    {
      "epoch": 84,
      "optimizer_steps": 21084,
      "loss": 0.635405667037128,
      "recon_loss": 0.5531788070897657,
      "quant_loss": 0.08222685999930855,
      "percent_loss": 0.09828176391700587,
      "dxy_loss": 0.45489704270524334,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 138.08723989129066,
      "lr": 1.626660878482253e-05
    },
    {
      "epoch": 85,
      "optimizer_steps": 21335,
      "loss": 0.6346164750625413,
      "recon_loss": 0.5521645300773036,
      "quant_loss": 0.08245194487392428,
      "percent_loss": 0.09792261161800637,
      "dxy_loss": 0.45424191822924936,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 140.37207618169487,
      "lr": 1.556619939802614e-05
    },
    {
      "epoch": 86,
      "optimizer_steps": 21586,
      "loss": 0.6345769414507535,
      "recon_loss": 0.5514804432650962,
      "quant_loss": 0.08309649788882154,
      "percent_loss": 0.09760946738886168,
      "dxy_loss": 0.45387097605433596,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 145.13182844407856,
      "lr": 1.490470641152345e-05
    },
    {
      "epoch": 87,
      "optimizer_steps": 21837,
      "loss": 0.6351886164263425,
      "recon_loss": 0.5512456766578305,
      "quant_loss": 0.08394293924904915,
      "percent_loss": 0.0973214971651119,
      "dxy_loss": 0.4539241793739843,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 138.925912136212,
      "lr": 1.428278263902913e-05
    },
    {
      "epoch": 88,
      "optimizer_steps": 22088,
      "loss": 0.6344323169543924,
      "recon_loss": 0.5502753586051948,
      "quant_loss": 0.0841569583566184,
      "percent_loss": 0.0970875754492335,
      "dxy_loss": 0.45318778337116733,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 137.5836546085775,
      "lr": 1.3701041844220859e-05
    },
    {
      "epoch": 89,
      "optimizer_steps": 22339,
      "loss": 0.6340263014533131,
      "recon_loss": 0.5494683835195355,
      "quant_loss": 0.0845579177037297,
      "percent_loss": 0.09677289164369088,
      "dxy_loss": 0.45269549091854894,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 142.24185878038406,
      "lr": 1.3160058135028691e-05
    },
    {
      "epoch": 90,
      "optimizer_steps": 22590,
      "loss": 0.6334744117768162,
      "recon_loss": 0.5486399887270661,
      "quant_loss": 0.08483442204792899,
      "percent_loss": 0.09647195548769012,
      "dxy_loss": 0.4521680339517821,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 138.773559037596,
      "lr": 1.2660365397059856e-05
    },
    {
      "epoch": 91,
      "optimizer_steps": 22841,
      "loss": 0.6333916567829976,
      "recon_loss": 0.5481919116411076,
      "quant_loss": 0.0851997455055139,
      "percent_loss": 0.09621505683428976,
      "dxy_loss": 0.451976854220567,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 140.15594010055065,
      "lr": 1.2202456766718093e-05
    },
    {
      "epoch": 92,
      "optimizer_steps": 23092,
      "loss": 0.6334401036044991,
      "recon_loss": 0.5477557855238953,
      "quant_loss": 0.08568431753145746,
      "percent_loss": 0.09600325039331895,
      "dxy_loss": 0.45175253478179417,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 139.38266223855317,
      "lr": 1.1786784144537568e-05
    },
    {
      "epoch": 93,
      "optimizer_steps": 23343,
      "loss": 0.6329934323332699,
      "recon_loss": 0.5471547112403163,
      "quant_loss": 0.08583872135268503,
      "percent_loss": 0.09580954028464171,
      "dxy_loss": 0.45134517093341187,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 140.49417724087834,
      "lr": 1.1413757749211607e-05
    },
    {
      "epoch": 94,
      "optimizer_steps": 23594,
      "loss": 0.6328091105498166,
      "recon_loss": 0.5465675689784654,
      "quant_loss": 0.08624154184592435,
      "percent_loss": 0.09557254600572396,
      "dxy_loss": 0.4509950228836907,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 135.69796456582844,
      "lr": 1.1083745712756372e-05
    },
    {
      "epoch": 95,
      "optimizer_steps": 23845,
      "loss": 0.631925928105871,
      "recon_loss": 0.5456230665939262,
      "quant_loss": 0.08630286211303743,
      "percent_loss": 0.09528514921694875,
      "dxy_loss": 0.4503379181264881,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 134.2630927078426,
      "lr": 1.0797073717209009e-05
    },
    {
      "epoch": 96,
      "optimizer_steps": 24096,
      "loss": 0.6321463460228832,
      "recon_loss": 0.5454882308840752,
      "quant_loss": 0.08665811451545274,
      "percent_loss": 0.09513268185653297,
      "dxy_loss": 0.4503555497325274,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 135.1657556295395,
      "lr": 1.0554024673218807e-05
    },
    {
      "epoch": 97,
      "optimizer_steps": 24347,
      "loss": 0.6319212505660684,
      "recon_loss": 0.5448188091298024,
      "quant_loss": 0.08710244124332273,
      "percent_loss": 0.0948952068222234,
      "dxy_loss": 0.4499236022036864,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 134.98488823510706,
      "lr": 1.0354838440848501e-05
    },
    {
      "epoch": 98,
      "optimizer_steps": 24598,
      "loss": 0.6320032193010072,
      "recon_loss": 0.5444903879526601,
      "quant_loss": 0.08751283105151111,
      "percent_loss": 0.09473307801789022,
      "dxy_loss": 0.44975730945983255,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 130.49698912352324,
      "lr": 1.01997115928614e-05
    },
    {
      "epoch": 99,
      "optimizer_steps": 24849,
      "loss": 0.6314159175789213,
      "recon_loss": 0.5439049532985782,
      "quant_loss": 0.08751096361988332,
      "percent_loss": 0.09447803310456267,
      "dxy_loss": 0.4494269191031437,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 134.69405410066247,
      "lr": 1.0088797220727781e-05
    },
    {
      "epoch": 100,
      "optimizer_steps": 25100,
      "loss": 0.6310827691716502,
      "recon_loss": 0.5434277430473571,
      "quant_loss": 0.08765502608718863,
      "percent_loss": 0.09430903223050068,
      "dxy_loss": 0.4491187108168564,
      "samples_with_ddp_tail_padding": 514048,
      "epoch_seconds": 129.39901472069323,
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


## Notion 归档

https://app.notion.com/p/417c24a261be81888649f77adf2f45ff

2026-11-13T15:17:21.694175+00:00：按唯一实验ID去重入板；看板180条/180个唯一ID。产物复核详见本报告 artifact_check。两城正式SFT已启动；本记录不代表Table1或H1–H4完成。
