# 初始化对照配对：control_porto_u_projected_patterns_seed42

```json
{
  "analysis_git_revision": "627e80c37a682edc6c7481e714d3e5e35ef13749",
  "experiment_id": "control_porto_u_projected_patterns_seed42",
  "baseline": "h4_type_porto_u_seed42",
  "run_revisions": {
    "control": "c830bbae0987c233a3019216daccf1cab960a0f6",
    "baseline": "1f14e3d2208e84ac4f7d29b157c8a81c9beea8b2"
  },
  "task": "u",
  "variant": "projected_patterns",
  "answer_nll": {
    "control": 0.5355484928004444,
    "baseline": 0.5275667528621852
  },
  "interpretation": "Single-seed same LoRA/new-row adaptation budget; random base frozen, not full-parameter scratch training; no post-hoc quality gate",
  "shared_function_ast_hashes": {
    "resize_and_initialize": "b6241b98fb110af6c2014c8e7f0afebb0aa79f9af2eec44d1f2c1fad5038b931",
    "attach_lora": "9efb3a692b01d4415cc65927416cd255bd85d38a347405f632b3fe17b2f14346",
    "chat_prompt_ids": "929b2bcafd9b23c68e4d3bf8556c4c1c63ae8896691250fd4fd74bbeafa5d7f6",
    "generate": "4f7fd7fcaeb4c05a8fd7b083990e1c8bc194bd805cbf6719d288c45e255acc67",
    "nll": "c5322855d8b5bbd238e58fc1d41e069cc96e6d38fb13acdab52c82d141134332",
    "prepare_rows": "2bfd347e893826aab795b68f0961a424f531be095b9679ac7d24db8bd0ed07d9",
    "type_prompt": "afe8677f1e9079894dd47da1372eb5098b3c35e3ee4bb1e6aaac7897a7b92343",
    "prepare_type_rows": "8cc3091e6b54442278c96193211c2ec391299b56eacfb6a6e56a80aea8d10c83",
    "evaluate_type": "3207693c21b0a14d4922584a938ed849d7e6dac140080f23af8ec07f1c11593e"
  },
  "type_control": {
    "scores": {
      "macro_f1": 0.22793487574978577,
      "accuracy": 0.51953125,
      "balanced_accuracy": 0.3333333333333333
    },
    "train_majority": {
      "macro_f1": 0.22793487574978577,
      "accuracy": 0.51953125,
      "balanced_accuracy": 0.3333333333333333
    },
    "samples": 256,
    "train_classes": [
      0,
      1,
      2
    ],
    "train_class_counts": [
      302,
      473,
      249
    ],
    "validation_class_counts": {
      "0": 64,
      "1": 133,
      "2": 59
    },
    "validation_unseen_class_count": 0,
    "inference": "One-step argmax over numeric class tokens from TRAIN labels; full observed trajectory input; no supplied trip type"
  },
  "type_baseline": {
    "scores": {
      "macro_f1": 0.2681888363823515,
      "accuracy": 0.42578125,
      "balanced_accuracy": 0.31101190476190477
    },
    "train_majority": {
      "macro_f1": 0.22793487574978577,
      "accuracy": 0.51953125,
      "balanced_accuracy": 0.3333333333333333
    },
    "samples": 256,
    "train_classes": [
      0,
      1,
      2
    ],
    "train_class_counts": [
      302,
      473,
      249
    ],
    "validation_class_counts": {
      "0": 64,
      "1": 133,
      "2": 59
    },
    "validation_unseen_class_count": 0,
    "inference": "One-step argmax over numeric class tokens from TRAIN labels; full observed trajectory input; no supplied trip type"
  },
  "type_f1_delta_pp": -4.025396063256576
}
```

所有原始指标与完整方法见同名run报告；没有事后质量gate。原baseline、task、trip总体、配置、128步与参数数已逐项核对。随机base控制仅为相同冻结底座LoRA适应预算，不代表充分训练的随机Transformer；投影只覆盖480个pattern新词行。
