# htp_chengdu_sft_smoke64_1gpu_seed42

## 已核验结果与适用范围

真实Qwen3-1.7B单GPU4、64条TRAIN、max_steps2、micro2×accum32/global64、每批pad765；实际Git d2c3651。2次更新完成，loss18.3927440643，新增token抽查8192标量最大更新0.00054931640625，PyTorch峰值allocated8248.98046875MiB（约8.06GiB，非整卡/reserved占用）。run140.161秒/0.0389336GPU小时，launcher150.018秒/exit0。11个adapter文件SHA一致，396个adapter tensor有限，6项训练来源SHA未变。工程gate通过。

这是两步RQ工程语料上的真实硬件检查，epoch2指64条子集的两轮，绝非完整516534TRAIN两轮完成。未生成GPS、未计算Table1；正式SFT改用100epoch RQ完整语料/动态padding，仍需一张空闲卡。launch时GPU4为1MiB/util0%；后来4–7有外部负载，不能声称机器级独占。已入Notion https://app.notion.com/p/417c24a261be816d9381f41b369dd5d4 。

状态：completed。Git：d2c3651daa76c42adb9b7afa386b0ea3aaa6cbfd。

仅执行完整运行记录kind对应步骤；其他下游步骤仍须分别记录，不能由共享方法说明推断已完成。

## 完整运行记录

```json
{
  "experiment_id": "htp_chengdu_sft_smoke64_1gpu_seed42",
  "run": {
    "experiment_id": "htp_chengdu_sft_smoke64_1gpu_seed42",
    "kind": "official_full_sft",
    "status": "completed",
    "git_revision": "d2c3651daa76c42adb9b7afa386b0ea3aaa6cbfd",
    "seed": 42,
    "city": "chengdu",
    "tokenizer_run": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/htp_chengdu_ddp_smoke_seed42",
    "corpus": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/corpus/htp_chengdu_corpus64_cpu_smoke_seed42",
    "corpus_run": {
      "experiment_id": "htp_chengdu_corpus64_cpu_smoke_seed42",
      "status": "completed",
      "git_revision": "8ded7b65a4fa05a3824170fc872dfe0b5def85be",
      "kind": "official_frozen_corpus",
      "source_run": "artifacts/runs/chengdu/htp_chengdu_ddp_smoke_seed42",
      "output": "artifacts/corpus/htp_chengdu_corpus64_cpu_smoke_seed42",
      "seed": 42,
      "device": "cpu",
      "cuda_visible_devices": "",
      "batch_size": 64,
      "smoke_rows": 64,
      "started_utc": "2026-11-13T02:51:17.694342+00:00",
      "timezone": [
        "CST",
        "CST"
      ],
      "tz_env": null,
      "scope": "CPU/GPU pipeline engineering check",
      "command": "uv run --frozen python -m htp_reproduction.corpus --tokenizer-run artifacts/runs/chengdu/htp_chengdu_ddp_smoke_seed42 --output artifacts/corpus/htp_chengdu_corpus64_cpu_smoke_seed42 --experiment-id htp_chengdu_corpus64_cpu_smoke_seed42 --device cpu --batch-size 64 --smoke-rows 64 --seed 42",
      "city": "chengdu",
      "source_training_revision": "d1b8be74688b4dabce2618e9370f624f03ea0477",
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
      "checkpoint_sha256": "fd984f0e04f1f7ec2fdbc955ae52129f567c74d8d6c34e394bd55fc42f41ec66",
      "config": {
        "RQ_quant": {
          "base_vocab_size": 256,
          "beta": 0.25,
          "d_model": 64,
          "decay": 0.99,
          "n_codebooks": 4,
          "vocab_multi": [
            8,
            4,
            2,
            1
          ]
        },
        "Unet": {
          "ch_multi": [
            1,
            2,
            2,
            4
          ],
          "coords_in_chs": 2,
          "hidden_chs": 64,
          "nheads": 2,
          "num_res_blocks": 2,
          "out_chs": 2,
          "road_dim": 128,
          "road_layers": 4,
          "tlayers": 2
        },
        "args_settings": {
          "city": "chengdu",
          "exp_name": "htp_chengdu_ddp_smoke_seed42",
          "seed": 42
        },
        "batch_size": 512,
        "city": "chengdu",
        "data_dir": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/data_v2",
        "dropout": 0.1,
        "mbr": {
          "max_lat": 30.79,
          "max_lon": 104.21,
          "min_lat": 30.56,
          "min_lon": 103.92
        },
        "num_roads": 39503,
        "optimizer": {
          "lr": 0.0001,
          "lr_min": 1e-05,
          "n_epochs": 1,
          "opt": "AdamW",
          "sched": "cos",
          "warmup_epoch": 10,
          "warmup_lr_init": 1e-06
        },
        "save_dir": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu",
        "save_per": 1,
        "start_epoch": 0
      },
      "splits": {
        "train": {
          "samples": 64,
          "tuple_count_mean": 7.125,
          "target_chars_mean": 358.40625,
          "token_pickle_sha256": "3a49131cc50940064ec29347f48dd942839720b955fb31efd66b8f25c8cbbd83",
          "parquet_sha256": "6d610e335aa0c7609fa148c0bf96cffb9027f0c06c27541472e89e377b9dc882"
        },
        "validation": {
          "samples": 64,
          "tuple_count_mean": 8.15625,
          "target_chars_mean": 406.453125,
          "token_pickle_sha256": "04d0940f500cc60d040611252aed82b2d150f094150c104ba6810d13e2cc667d",
          "parquet_sha256": "926d366b9bda03878e197d19eb8db3613a638c598e62d660cef06c94061b0cf1"
        },
        "test": {
          "samples": 64,
          "tuple_count_mean": 7.6875,
          "target_chars_mean": 384.15625,
          "token_pickle_sha256": "e9a0fe84deaa8bcfbaacc9371cb242ed80cc83af78d7b82d51d7bf7c3746bab7",
          "parquet_sha256": "55a78b8fbffe7becbd4c3e31b6de6e2d33fae2ad59d094b51aad7bb455a31891"
        }
      },
      "elapsed_seconds": 19.46247041784227,
      "gpu_hours": 0
    },
    "base_model": "/workspace/guozuyu/htp_models/Qwen3-1.7B",
    "world_size": 1,
    "smoke_steps": 2,
    "microbatch": 2,
    "effective_batch": 64,
    "batch_plan": {
      "world_size": 1,
      "microbatch": 2,
      "gradient_accumulation_steps": 32,
      "effective_batch": 64,
      "original_world_size": 4,
      "original_microbatch": 16,
      "interpretation": "Keep64 examples per full optimizer update and2epochs; hardware/RNG/reduction order differ, not bitwise reproduction."
    },
    "checkpoint_steps": 0,
    "cuda_visible_devices": "4",
    "memory_audit": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/checks/htp_chengdu_full_train_context_audit",
    "memory_padding": {
      "length": 765,
      "audit_sha256": "4f9067441816d6c48f6f4f6447da1534211ed070454d5edf2cf22680448b9937",
      "method": "Pad every engineering-smoke batch to fullTRAIN maximum; added attention_mask0/labels-100. No truncation or extra loss targets."
    },
    "command": "uv run --frozen python -m htp_reproduction.train_stage2 --experiment-id htp_chengdu_sft_smoke64_1gpu_seed42 --tokenizer-run artifacts/runs/chengdu/htp_chengdu_ddp_smoke_seed42 --corpus artifacts/corpus/htp_chengdu_corpus64_cpu_smoke_seed42 --model /workspace/guozuyu/htp_models/Qwen3-1.7B --microbatch 2 --smoke-steps 2 --memory-audit artifacts/checks/htp_chengdu_full_train_context_audit --seed 42 --expected-world-size 1",
    "started_utc": "2026-11-13T12:01:46.387814+00:00",
    "output": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/sft/htp_chengdu_sft_smoke64_1gpu_seed42",
    "source_sha256": {
      "uv.lock": "7ed690a672df6ea70a8f2f0feaab620d1cc7d748f7a7580a835f81fca9ed71b2",
      "src/htp_reproduction/train_stage2.py": "485d576bc262aab602d2a34836ece3f849993aef83b2d41641f89d9c0d79457b",
      "src/htp_reproduction/runtime.py": "aebbe01f83db5021cf324c4e3c35804e1c02c28dd73a9908d8ed0c57f54ae371",
      "src/htp_reproduction/memory_check.py": "4a02b135f0b551a8ee825cc106867bbfeda3461a19dcc68cc17b8c4226f602b3",
      "third_party/htp/stage2_main.py": "138f9158c664ef6c66b7c466156416a740a0b6a75afdab5c6f8f6575e5e15fdd",
      "third_party/htp/config/ds_config.json": "31dbdc7d7b6d3a963a30cf7f9bec4e81c1de1bc93b7ed5374ddff15e7ebc3da5"
    },
    "base_model_files_sha256": {
      "model.safetensors.index.json": "0d660e94b165eb912669a5249dff44b83188c4777a07ddb9611fb78d91b0578d",
      "model-00001-of-00002.safetensors": "169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5",
      "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
      "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
      "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
      "model-00002-of-00002.safetensors": "912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9",
      "generation_config.json": "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
      "config.json": "1ddb5b89ebc90dcb417a45c213d818577e65976454d29385c8f6140771d95197"
    },
    "corpus_parquet_sha256": {
      "train": "6d610e335aa0c7609fa148c0bf96cffb9027f0c06c27541472e89e377b9dc882",
      "validation": "926d366b9bda03878e197d19eb8db3613a638c598e62d660cef06c94061b0cf1",
      "test": "55a78b8fbffe7becbd4c3e31b6de6e2d33fae2ad59d094b51aad7bb455a31891"
    },
    "runtime": {
      "work": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runtime/htp_chengdu_sft_smoke64_1gpu_seed42/work",
      "city": "chengdu",
      "exp_name": "htp_chengdu_ddp_smoke_seed42",
      "stage2_config": {
        "data_dir": "./traj_dataset",
        "city": "chengdu",
        "training_args": {
          "per_device_train_batch_size": 2,
          "gradient_accumulation_steps": 32,
          "max_steps": 2,
          "num_train_epochs": 2,
          "max_grad_norm": 1.0,
          "warmup_ratio": 0.05,
          "optim": "adamw_torch",
          "lr_scheduler_type": "linear",
          "learning_rate": 0.0005,
          "weight_decay": 0.0001,
          "save_strategy": "epoch",
          "output_dir": "stage2_engineering_smoke",
          "overwrite_output_dir": true,
          "log_level": "info",
          "logging_strategy": "steps",
          "logging_steps": 10,
          "bf16": true,
          "gradient_checkpointing": true,
          "gradient_checkpointing_kwargs": {
            "use_reentrant": false
          },
          "do_train": true,
          "do_eval": false,
          "report_to": [
            "tensorboard"
          ],
          "deepspeed": "/workspace/guozuyu/HTP-full-reproduction-20261113/third_party/htp/config/ds_config.json"
        }
      },
      "tokenizer_run": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runs/chengdu/htp_chengdu_ddp_smoke_seed42",
      "corpus": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/corpus/htp_chengdu_corpus64_cpu_smoke_seed42",
      "data_root": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/data_v2",
      "experiment_work_dir": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runtime/htp_chengdu_sft_smoke64_1gpu_seed42/work/logs/chengdu/htp_chengdu_ddp_smoke_seed42",
      "batch_plan": {
        "world_size": 1,
        "microbatch": 2,
        "gradient_accumulation_steps": 32,
        "effective_batch": 64,
        "original_world_size": 4,
        "original_microbatch": 16,
        "interpretation": "Keep64 examples per full optimizer update and2epochs; hardware/RNG/reduction order differ, not bitwise reproduction."
      }
    },
    "upstream_sft_sha256": "138f9158c664ef6c66b7c466156416a740a0b6a75afdab5c6f8f6575e5e15fdd",
    "loss_normalization": {
      "model_accepts_loss_kwargs": true,
      "average_tokens_across_devices": true,
      "rule": "HF4.57.6 num_items_in_batch over accumulation group, cross-rank token sum; Trainer disables extra DeepSpeed GAS loss scaling."
    },
    "trainable_parameters": 99342336,
    "train_rows": 64,
    "resolved_training_arguments": {
      "output_dir": "logs/chengdu/htp_chengdu_ddp_smoke_seed42/stage2_engineering_smoke",
      "overwrite_output_dir": true,
      "do_train": true,
      "do_eval": false,
      "do_predict": false,
      "eval_strategy": "no",
      "prediction_loss_only": false,
      "per_device_train_batch_size": 2,
      "per_device_eval_batch_size": 8,
      "per_gpu_train_batch_size": null,
      "per_gpu_eval_batch_size": null,
      "gradient_accumulation_steps": 32,
      "eval_accumulation_steps": null,
      "eval_delay": 0,
      "torch_empty_cache_steps": null,
      "learning_rate": 0.0005,
      "weight_decay": 0.0001,
      "adam_beta1": 0.9,
      "adam_beta2": 0.999,
      "adam_epsilon": 1e-08,
      "max_grad_norm": 1.0,
      "num_train_epochs": 2,
      "max_steps": 2,
      "lr_scheduler_type": "linear",
      "lr_scheduler_kwargs": null,
      "warmup_ratio": 0.05,
      "warmup_steps": 0,
      "log_level": "info",
      "log_level_replica": "warning",
      "log_on_each_node": true,
      "logging_dir": "logs/chengdu/htp_chengdu_ddp_smoke_seed42/stage2_engineering_smoke/runs/Nov13_20-01-58_sc-null",
      "logging_strategy": "steps",
      "logging_first_step": false,
      "logging_steps": 10,
      "logging_nan_inf_filter": true,
      "save_strategy": "epoch",
      "save_steps": 500,
      "save_total_limit": null,
      "save_safetensors": true,
      "save_on_each_node": false,
      "save_only_model": false,
      "restore_callback_states_from_checkpoint": false,
      "no_cuda": false,
      "use_cpu": false,
      "use_mps_device": false,
      "seed": 42,
      "data_seed": null,
      "jit_mode_eval": false,
      "bf16": true,
      "fp16": false,
      "fp16_opt_level": "O1",
      "half_precision_backend": "auto",
      "bf16_full_eval": false,
      "fp16_full_eval": false,
      "tf32": null,
      "local_rank": 0,
      "ddp_backend": null,
      "tpu_num_cores": null,
      "tpu_metrics_debug": false,
      "debug": [],
      "dataloader_drop_last": false,
      "eval_steps": null,
      "dataloader_num_workers": 0,
      "dataloader_prefetch_factor": null,
      "past_index": -1,
      "run_name": null,
      "disable_tqdm": false,
      "remove_unused_columns": true,
      "label_names": [
        "labels"
      ],
      "load_best_model_at_end": false,
      "metric_for_best_model": null,
      "greater_is_better": null,
      "ignore_data_skip": false,
      "fsdp": [],
      "fsdp_min_num_params": 0,
      "fsdp_config": {
        "min_num_params": 0,
        "xla": false,
        "xla_fsdp_v2": false,
        "xla_fsdp_grad_ckpt": false
      },
      "fsdp_transformer_layer_cls_to_wrap": null,
      "accelerator_config": {
        "split_batches": false,
        "dispatch_batches": null,
        "even_batches": true,
        "use_seedable_sampler": true,
        "non_blocking": false,
        "gradient_accumulation_kwargs": null
      },
      "parallelism_config": null,
      "deepspeed": "/workspace/guozuyu/HTP-full-reproduction-20261113/third_party/htp/config/ds_config.json",
      "label_smoothing_factor": 0.0,
      "optim": "adamw_torch",
      "optim_args": null,
      "adafactor": false,
      "group_by_length": false,
      "length_column_name": "length",
      "report_to": [
        "tensorboard"
      ],
      "project": "huggingface",
      "trackio_space_id": "trackio",
      "ddp_find_unused_parameters": null,
      "ddp_bucket_cap_mb": null,
      "ddp_broadcast_buffers": null,
      "dataloader_pin_memory": true,
      "dataloader_persistent_workers": false,
      "skip_memory_metrics": true,
      "use_legacy_prediction_loop": false,
      "push_to_hub": false,
      "resume_from_checkpoint": null,
      "hub_model_id": null,
      "hub_strategy": "every_save",
      "hub_token": "<HUB_TOKEN>",
      "hub_private_repo": null,
      "hub_always_push": false,
      "hub_revision": null,
      "gradient_checkpointing": true,
      "gradient_checkpointing_kwargs": {
        "use_reentrant": false
      },
      "include_inputs_for_metrics": false,
      "include_for_metrics": [],
      "eval_do_concat_batches": true,
      "fp16_backend": "auto",
      "push_to_hub_model_id": null,
      "push_to_hub_organization": null,
      "push_to_hub_token": "<PUSH_TO_HUB_TOKEN>",
      "mp_parameters": "",
      "auto_find_batch_size": false,
      "full_determinism": false,
      "torchdynamo": null,
      "ray_scope": "last",
      "ddp_timeout": 1800,
      "torch_compile": false,
      "torch_compile_backend": null,
      "torch_compile_mode": null,
      "include_tokens_per_second": false,
      "include_num_input_tokens_seen": "no",
      "neftune_noise_alpha": null,
      "optim_target_modules": null,
      "batch_eval_metrics": false,
      "eval_on_start": false,
      "use_liger_kernel": false,
      "liger_kernel_config": null,
      "eval_use_gather_object": false,
      "average_tokens_across_devices": true
    },
    "global_step": 2,
    "max_steps": 2,
    "epoch": 2.0,
    "elapsed_seconds": 140.16101592034101,
    "last_log": {
      "train_runtime": 51.8737,
      "train_samples_per_second": 2.468,
      "train_steps_per_second": 0.039,
      "total_flos": 886422194094080.0,
      "train_loss": 18.392744064331055,
      "epoch": 2.0
    },
    "train_result": {
      "train_runtime": 51.8737,
      "train_samples_per_second": 2.468,
      "train_steps_per_second": 0.039,
      "total_flos": 886422194094080.0,
      "train_loss": 18.392744064331055,
      "epoch": 2.0
    },
    "new_token_sample_max_update": {
      "base_model.model.model.embed_tokens.token_adapter.trainable_tokens_delta.default": 0.00054931640625
    },
    "new_token_sample_note": "First8192 scalar parameters per trainable token matrix; update diagnostic, not all-row coverage.",
    "peak_memory_mib_per_rank": [
      8248.98046875
    ],
    "adapter": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/runtime/htp_chengdu_sft_smoke64_1gpu_seed42/work/logs/chengdu/htp_chengdu_ddp_smoke_seed42/stage2_engineering_smoke/saved_lora_model",
    "adapter_sha256": "60a092701c93c9dc8cb1533e21536b121e443b6f4ec56f4608f4f94440d4001e",
    "adapter_files_sha256": {
      "adapter_model.safetensors": "60a092701c93c9dc8cb1533e21536b121e443b6f4ec56f4608f4f94440d4001e",
      "tokenizer_config.json": "4b86891bf35e97e6f1027d787ab0fc1d2f0c2c44aed43557741175a251c392a4",
      "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
      "adapter_config.json": "68182b230372a43d94a277560e3dc55a568f173d5a0bc2c6a34a2e3c33ea661f",
      "training_args.bin": "390aab3532eb355799b96a6caa345bbb826b658db2d9366c1f53ea7c07edff9a",
      "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
      "added_tokens.json": "2d490f08414beba21d29ea040df751e40d0b97bc9215be76689b1bd83e5fead2",
      "chat_template.jinja": "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8",
      "tokenizer.json": "6316bee0535e0ef322dc349510b94b4eea5883037e18956a930bf8f3ae4f9963",
      "README.md": "07c7da319359213ed7d51a7354250e0950158cc33106e141d2c894d0b5a06c15",
      "special_tokens_map.json": "8d900cdc6cedf2c78d4b180125270946ff9746431dfc7b4f606628b3e79b597a"
    },
    "gpu_hours": 0.038933615533428056,
    "launcher_attempts": [
      "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/launches/htp_chengdu_sft_smoke64_1gpu_seed42__initial1gpu.json"
    ],
    "launcher_exit_code": 0
  },
  "analysis_revision": "3813d2b98438c7bb5a48134f90dee048f001c496",
  "output": "artifacts/sft/htp_chengdu_sft_smoke64_1gpu_seed42",
  "launcher_attempts": [
    {
      "experiment_id": "htp_chengdu_sft_smoke64_1gpu_seed42",
      "stage": "sft",
      "attempt": "initial1gpu",
      "git_revision": "d2c3651daa76c42adb9b7afa386b0ea3aaa6cbfd",
      "command": "uv run --frozen torchrun --nnodes 1 --nproc_per_node 1 --master_addr 127.0.0.1 --master_port 29683 -m htp_reproduction.train_stage2 --experiment-id htp_chengdu_sft_smoke64_1gpu_seed42 --tokenizer-run artifacts/runs/chengdu/htp_chengdu_ddp_smoke_seed42 --corpus artifacts/corpus/htp_chengdu_corpus64_cpu_smoke_seed42 --model /workspace/guozuyu/htp_models/Qwen3-1.7B --microbatch 2 --smoke-steps 2 --memory-audit artifacts/checks/htp_chengdu_full_train_context_audit --seed 42 --expected-world-size 1",
      "environment": {
        "CUDA_VISIBLE_DEVICES": "4",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "TOKENIZERS_PARALLELISM": "false",
        "MAX_JOBS": "2",
        "TORCH_EXTENSIONS_DIR": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/torch_extensions",
        "LIBRARY_PATH": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/cuda_link",
        "LD_LIBRARY_PATH": "/workspace/guozuyu/HTP-full-reproduction-20261113/.venv/lib/python3.12/site-packages/nvidia/curand/lib"
      },
      "config": {
        "experiment_id": "htp_chengdu_sft_smoke64_1gpu_seed42",
        "tokenizer_run": "artifacts/runs/chengdu/htp_chengdu_ddp_smoke_seed42",
        "corpus": "artifacts/corpus/htp_chengdu_corpus64_cpu_smoke_seed42",
        "model": "/workspace/guozuyu/htp_models/Qwen3-1.7B",
        "microbatch": 2,
        "smoke_steps": 2,
        "memory_audit": "artifacts/checks/htp_chengdu_full_train_context_audit",
        "seed": 42
      },
      "config_path": "/workspace/guozuyu/HTP-full-reproduction-20261113/configs/sft_chengdu_smoke64_1gpu_seed42.json",
      "config_sha256": "97e34b4fa6dc2690bba8d8d56380bdafc80a1288fe9c3ae270576bff41064fd9",
      "idle_preflight": {
        "0": [
          15964,
          0
        ],
        "1": [
          15064,
          12
        ],
        "2": [
          13652,
          55
        ],
        "3": [
          15090,
          59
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
      "started_utc": "2026-11-13T12:01:42.113165+00:00",
      "log": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/logs/htp_chengdu_sft_smoke64_1gpu_seed42__initial1gpu.log",
      "output": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/sft/htp_chengdu_sft_smoke64_1gpu_seed42",
      "status": "completed",
      "cuda_link_compatibility": {
        "source": "/workspace/guozuyu/HTP-full-reproduction-20261113/.venv/lib/python3.12/site-packages/nvidia/curand/lib/libcurand.so.10",
        "source_sha256": "12411c1e921cd3cac4e0d2f58024a3e6bbb7cea584d5cd768ad908ec762c5545",
        "compiler_link": "/workspace/guozuyu/HTP-full-reproduction-20261113/artifacts/cuda_link/libcurand.so",
        "reason": "System CUDA lacks unversioned libcurand. Link to existing uv-locked nvidia-curand-cu12 wheel; do not install or modify packages."
      },
      "exit_code": 0,
      "elapsed_seconds": 150.0178468003869
    }
  ],
  "artifact_check": {
    "status": "passed",
    "adapter_files": 11,
    "finite_adapter_tensors": 396,
    "source_files": 6,
    "engineering_gate": true,
    "scope": "Real1.7B2update smoke only; no full SFT or generation conclusion."
  }
}
```

# 官方 SFT、合并、生成、GPS 解码与评测

这是共享方法说明；每个 run 只执行其 `kind` 对应步骤。`official_full_sft` 训练语言模型，`official_adapter_merge` 只合并已训练权重，`official_generation` 只生成文本/token，`official_gps_decode` 只解码已有预测，`official_full_evaluation` 只计算指标。失败/preflight run 不算该步骤完成；`smoke_steps>0` 或 `limit>0` 仅工程检查。下列尚未执行的步骤不能从文档存在推断已完成。所有正式实验先固定单种子42，用户已明确不做多种子。

## 输入、学习目标与初始化

样本为整条 native trip，无新视图、窗口、插值或采样对齐。TRAIN/VAL/TEST 沿用 `protocol.md` 的冻结行号分区；语料源与RQ checkpoint SHA一一对应。正式SFT只用完整TRAIN，2epoch；VAL不用于梯度，TEST不用于选超参。输入是官方desc：给定道路ID/名称、出发时间、真实持续时间、路线长度、城市固定采样间隔；道路不是生成目标。答案包含8种长度bit类别与四层完整RQ tuple，非第一层code。RQ为64维、32/64/128/256梯度码本，encoder三次stride2且有全局注意力；此处RQ全冻结。

SFT直接调用未改的 `stage2_main.main` 与其formatter/collator。右padding，tokenize不截断；从第一个 `<think>\n\n</think>\n\n` 模板结束前的所有labels置-100，padding置-100，其余答案和结尾im_end参与标准shifted causal-token cross entropy。即 `L=-sum_valid log p(y_t|context,y_<t)/N_valid`，权重1，无RQ重构、VQ、语义、一致性或物理loss。保留当前锁定Transformers Trainer实际分布式归一化，完整resolved TrainingArguments存run.json。原始SFT/生成system message文字不同，分别沿用原函数，不擅自统一。

Qwen3-1.7B从本机官方结构资产加载BF16；来源HF commit未知，逐文件SHA固定。旧基座冻结，LoRA r16/alpha32/dropout0.05训练q/k/v/o/gate/up/down七类投影；新增特殊词用PEFT trainable_token_indices训练embed_tokens对应行，模型保持输入/输出weight tying。token顺序为4个边界、8个长度、a32/b64/c128/d256、全部道路词；具体词表按city配置。调用原始resize_token_embeddings，当前Transformers默认mean-resizing；不能称为全部新行独立随机初始化（基座embedding含预留padding行）。小结构测试证明新词行更新、旧行固定、共享输出和adapter重载/merge成立，真实1.7B GPU行为须另行实测。

官方默认每卡16、4卡、accum1、有效batch64，2epoch；AdamW lr5e-4/wd1e-4，linear、warmup0.05、clip1；BF16、非reentrant gradient checkpoint、ZeRO2 CPU optimizer offload。用户随后明确允许先推进少卡实验：SFT现支持1/2/4卡，microbatch为16的约数，accum=64/(world_size×microbatch)，完整优化步有效batch固定64、完整TRAIN仍2epoch。当前单卡配置microbatch2、accum32；world/RNG/归约顺序及dropout抽样与四卡不同，不能声称逐位等价。完整epoch尾组可能不足64，按实际监督token归一化。单卡正式配置每500步保存（最多3个恢复checkpoint），而官方按epoch保存；只改变恢复频率，不选TEST checkpoint，无early stopping，最终adapter用于生成。

单卡用torchrun nproc_per_node1显式设置分布式环境，2/4卡仍用Accelerate；不改vendor、模型结构或uv.lock。当前Transformers4.57.6默认average_tokens_across_devices=true；Trainer向支持的模型传入整个累积组的num_items_in_batch，多卡求监督token总数，并为DeepSpeed关闭额外GAS loss缩放。实际Trainer若不接受该loss参数或有效batch不等64即中止。CPU微型Qwen3+PEFT（含可训练新词）测试覆盖不等长样本、mask及最后不足一个累积组的尾批：batch4×accum1与batch1×accum4连续3步、同10条样本，所有可训参数差<2e-6。加runtime/launcher/memory专项共19项通过（11.16秒）；这不代替真实1.7B/DeepSpeed GPU验证。

smoke使用显式max_steps与独立输出，不覆盖正式训练。模型、adapter、语料、源文件和uv.lock SHA固定；恢复须新attempt ID且world等控制字段一致。launcher对所请求的每张卡要求显存≤100MiB且util≤1%，不终止现存进程；各attempt保存精确argv/env/退出码。这个瞬时检查不等于集群调度器的独占预留。

## 输出隔离与GPU互斥

CPUAdam环境预检首次因系统CUDA缺少可供链接的libcurand失败（c45af34，0次优化）；c6483f2新增仅位于artifacts的libcurand.so符号链接，指向uv.lock已经安装的nvidia-curand-cu12/libcurand.so.10，并在SFT launcher记录LIBRARY_PATH/LD_LIBRARY_PATH、源文件SHA。未修改系统CUDA、wheel或uv.lock。JIT缓存隔离在artifacts/torch_extensions，MAX_JOBS=2。系统nvcc12.4、torch2.7.1+cu126的版本组合由当前DeepSpeed接受；CPU257维参数连续3次更新与Torch AdamW比较rtol3e-6/atol1e-7通过，CUDA分配0，11.44秒。该环境单测不代替真实四卡ZeRO2训练，也不是研究实验；两次日志和JUnit均保留。

每个SFT experiment使用独立runtime/work/logs/city/exp实体目录，仅将源stage1_config和指定corpus链接进去；不会将整个RQ目录用作可写SFT输出。因此两个smoke/重试或两种配置不会覆盖彼此的adapter、stage2_config或原RQ数据链接。launcher另用workspace内部逐GPU非阻塞flock协调RQ和SFT/生成，锁持有至子进程退出，并在取得锁后再次检查真实显存/利用率。内部锁无法约束其他用户的外部作业，仍不声称机器级独占调度。

真实1.7B GPU smoke预设64条TRAIN、2次优化、seed42；原四卡16×4配置保留但尚未执行，当前排队的是独立单卡配置microbatch2×accum32。语料来自2步RQ smoke，使用独立64行CPU转换，不使用先前仅4行语料去冒充64样本有效batch。它验证硬件链路，不是正式质量结果。正式SFT使用100epoch RQ对应完整TRAIN，2epoch，不由smoke替代。

该smoke启动前另读取已完成的全TRAIN上下文审计，将每批右padding到已审计最大长度；新增padding的attention_mask=0、labels=-100，不截断、不增加监督token，不改变原64条目标。run.json保存最大长度、审计SHA和TRAIN索引一致校验。此为最大张量形状的硬件检查，不能称为真实最长64条语义训练；是否满足24GiB仍以实测为准。正式SFT禁止此固定padding选项，继续使用原collator的batch内动态padding。

Chengdu完整corpus已经完成。用户少卡指令后改为两个独立队列：single_sft等待1张空闲卡，先执行上述2步最大长度765的smoke；只有终态成功、global_step2、有效batch64、loss有限、新词参数确实更新、loss归一化符合预期且源码SHA未变时，才启动单卡完整SFT。Porto队列独立等待4卡执行原100epoch RQ；资源足够时可与单卡SFT并行。各launcher仍共用逐卡flock并重新查真实显存，避免两个队列重复占卡。失败或未知已存在目录保留、停止依赖步骤等待检查，不自动覆盖重跑；父队列不把工程失败说成HTP质量失败。

## 合并与预测

Porto衔接见`porto_after_rq_queue.md`：完整TRAIN513770、VAL24223、TEST59778；单卡SFT同为micro2/accum32/global64、2epoch，完整更新数16056；工程检查最大padding876，来源100epoch RQ的完整语料前64条（Chengdu工程语料来自两步RQ，来源差异单列）。正式SFT只消费完整语料，后续生成batch16/limit0，CPU解码batch64。通用下游队列以city参数选择独立路径、预算与端口，默认Chengdu行为保持。

合并按原始base+特殊词扩容+PeftModel加载+merge_and_unload，CPU BF16，所有模块eval。adapter所有文件与base所有已审计文件SHA校验。合并前后用不含真实轨迹的固定合成token串检查实际模型logits差异，并报告BF16舍入偏差；保存后重载logits要求rtol=atol=1e-5、共享权重保持。合并不训练、不选择TEST输出。

生成直接使用原始TestDataset/TestCollator，左padding、不截断。每rank16、seed42；原始4rank，现支持1/2/4rank，Chengdu计划用1rank完成全部60288条TEST，limit=0。BF16 model，官方max_new_tokens256、temperature0.7，继承base generation_config的do_sample=true/top_k20/top_p0.95及EOS/pad设置。不加grammar constraint、强制闭合或失败重采样。完整TEST的每个唯一trip必须被尝试；多卡Accelerate默认even_batches可能重复尾部trip，按官方rank gather顺序取第一个有效输出，并报告重复/无效slot、有效唯一覆盖率、截断、缺失t_end和意外道路变动。单卡无跨rank尾部补齐；world改变随机数分配和批次顺序，因此不声称单卡与四卡逐条采样结果相同。seed与采样分布参数不变，不缩小TEST。

单卡后续队列`queue_chengdu_downstream`等待完整SFT及其launcher成功：516534条TRAIN、global64、2epoch、16142更新、seed42、smoke_steps0及finite loss均核对；工程子集或不足预算不能进入全TEST链。随后CPU合并、等待1空闲GPU完整生成、CPU FP32/batch64解码、CPU评测。每步独立run/output/不可覆盖日志；失败停止依赖步骤，保留首个失败，无自动采样重试。各CPU步骤设CUDA_VISIBLE_DEVICES为空及OMP/MKL4线程；合并/解码/评测名称中的1gpu指来源SFT方案，不表示它们占用GPU。队列的completed只说明Chengdu四步骤终止成功，Table1是否匹配仍以评测gate为准，不代表Porto或H1–H4完成。

解析首先调用官方extract_response；额外检查四列code范围、三个二进制长度bit、有效道路范围和位置编码长度上限，防止非法输出进入decoder。不是修复无效文本。官方parser可能接受没有t_end但已有完整p块的输出，仍保留并单独计数；模型若续写road词会被官方parser并入route，此行为不暗中纠正，报告route-change数。每batch原始文本、预测token ID、解析结果、CPU/CUDA RNG原子保存到远端；恢复跳过已完成batch并恢复采样RNG。CPU原子保存/RNG恢复已测，不等于四rank中断恢复实测通过。重启必须同模型/语料/种子/world/batch/源代码SHA。

## GPS 与时间语义

解码仅接收生成tuple、生成长度bits、给定或实际解析出的道路序列；不接收TEST真实GPS、点数或时间。原dataset要求但不用的real_opath以空数组替代。模型用FP32、eval/no_grad，所有参数冻结；封装默认推理batch512（原脚本2048），当前Chengdu单卡链后续解码使用CPU/batch64，硬件及数值顺序差异如实记录。由tuple数M依次遍历反序三个bit，`N=2*N-bit`，恢复预测点数；不强行变成真实点数。

重构直接执行未改vendor中经检查的纯GPS代码块：percent预测反归一化后cumsum，再abs，clip到[0,0.9999999]；不是对每步abs后累加。拼接给定道路LineString，在经纬度平面按归一化路线进度Shapely插值，再加反归一化dx/dy度偏移。按道路累计几何长度searchsorted分配每个点的road ID，未重新做FMM。没有将真实GPS插入结果、将预测时间拉伸到真实时长或事后路线吸附。

官方八指标不要求时间锚点，按整个真实/生成分布比较。补充物理统计中的生成时间固定为index×城市给定cadence（Chengdu10秒、Porto15秒），真实速度用原始timestamp差；不将给定真实duration用于重定时。停止定义速度≤0.5m/s、每trip最长连续停止秒数；固定bins、点数JS、>60m/s比例、出界率保存JSON。它们是额外诊断，不替代官方指标或用于调整TEST超参。

## 指标与通过规则

沿用未改 `stage4_evaluation.py` 全部八函数：T-Dist/S-Dist/Radius/PR-Dist为JSD（base2），G-Den/R-Den cosine，G-Pat/R-Pat原top100实现。仅GENERATED GPS先round6，REAL不round；source geodistance单位km，原JSD继续用km（epsilon与bins依赖该单位），额外PR-W才×1000成米。原Radius是相对均值中心的平均距离，非论文文字的RMS；原pattern recall为I/(2k-I)，precision=I/k，两者调和得到2I/(3k-I)，非通常top-k F1。原grid/road density折叠连续重复；grid过滤出界点。保留这些公开代码行为并明确差异。

完整请求的REAL TEST与有效GEN子集计算官方指标，同时报告分母/漏失数，禁止悄悄只保留相同ID的REAL。Notion四项Table1数值gate各自绝对相对差≤10%；另要求完整TEST唯一ID全部有效解码才声明full-table equivalence。numeric_match与full_test_coverage分开；subset/smoke永不通过全量gate。未匹配先诊断版本/种子差异，再按Notion公开实际基线；不利用TEST反复调参。合并/生成/解码步骤无训练loss，未到评估的run明确“尚未计算最终指标”。

| 方法组成 | 官方HTP完整下游 | 本次封装（以run kind限定执行范围） | 是否变化 |
|---|---|---|---|
| 样本物理单元 | 整native trip | 相同；limit仅工程子集 | 正式无变化 |
| 视图构造与覆盖范围 | 无多视图，整trip | 相同 | 否 |
| 输入特征与单位 | route、时间/持续秒、长度、city cadence、RQ文本 | 相同 | 否 |
| encoder/downsampling | 冻结RQ三次stride2 | 相同checkpoint，仅语料提取时编码 | 否 |
| token时间/空间支持 | 全局感受野，约8点/tuple | 相同完整tuple与长度bits | 否 |
| quantizer/codebook | 四层32/64/128/256 | 冻结不更新 | 否 |
| decoder与输出时间锚点 | 生成长度+原GPS解码；原八指标无时轴 | 同代码；去除未用real_opath；补充固定cadence统计 | 增审计/诊断 |
| 初始化与冻结模块 | Qwen3基座冻结、LoRA+新token行可训 | 原调用；base/adapter SHA与共享权重验证 | 环境明确锁定 |
| reconstruction/VQ loss | SFT仅答案CE；其他步骤无优化 | 相同，无RQ再训练 | 否 |
| 新增loss与权重 | 无 | 无 | 否 |
| 训练数据与超参数 | 官方TRAIN、2epoch、16×4 | 留出验证后完整TRAIN；当前单卡2×accum32，仍global64/2epoch；smoke单列 | 分区/环境/world/累积与保存频率差异已登记 |
| 评估对齐与指标 | 原八分布指标，重复去重 | 保留原函数，增加无效/覆盖率/原始预测/物理诊断 | 增审计，不替换原指标 |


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
