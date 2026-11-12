# paired_continuous_chengdu_u_residual_seed42

预设配对gate：未通过。类型macro-F1 0.428571→0.428571（+0.000pp）。

U仅要求F1严格改善；Joint同时要求生成错误E增幅≤3%和64条均有效。全指标保留，不事后改门槛。相对原token-only，两臂都增加131072参数并改变输入lookup；本配对控制这些变化。

```json
{
  "experiment_id": "continuous_chengdu_u_residual_seed42",
  "baseline": "continuous_chengdu_u_quantized_seed42",
  "city": "chengdu",
  "task": "u",
  "run_revisions": {
    "quantized": "5cf8f2b110901476fa6352c19cd2ae2c1e7d2f7a",
    "residual": "a03f1b2666552788b23f900c1cb6810eae2d5619"
  },
  "analysis_git_revision": "90947798780e1e4e04e91a308fbfb275c2608392",
  "type_quantized": {
    "scores": {
      "macro_f1": 0.42857142857142855,
      "accuracy": 0.75,
      "balanced_accuracy": 0.5
    },
    "train_majority": {
      "macro_f1": 0.42857142857142855,
      "accuracy": 0.75,
      "balanced_accuracy": 0.5
    },
    "samples": 256,
    "train_classes": [
      0,
      1
    ],
    "train_class_counts": [
      274,
      750
    ],
    "validation_class_counts": {
      "0": 64,
      "1": 192
    },
    "validation_unseen_class_count": 0,
    "inference": "Full observed U trajectory; only prompt pattern positions replaced; TRAIN numeric candidates; type absent from prompt",
    "continuous_input": "quantized"
  },
  "type_residual": {
    "scores": {
      "macro_f1": 0.42857142857142855,
      "accuracy": 0.75,
      "balanced_accuracy": 0.5
    },
    "train_majority": {
      "macro_f1": 0.42857142857142855,
      "accuracy": 0.75,
      "balanced_accuracy": 0.5
    },
    "samples": 256,
    "train_classes": [
      0,
      1
    ],
    "train_class_counts": [
      274,
      750
    ],
    "validation_class_counts": {
      "0": 64,
      "1": 192
    },
    "validation_unseen_class_count": 0,
    "inference": "Full observed U trajectory; only prompt pattern positions replaced; TRAIN numeric candidates; type absent from prompt",
    "continuous_input": "residual"
  },
  "type_f1_delta_pp": 0.0,
  "type_gate_passed": false,
  "answer_nll": {
    "quantized": 0.2002090848982334,
    "residual": 0.1861942308023572
  },
  "shared_function_ast_hashes": {
    "generate": "4f7fd7fcaeb4c05a8fd7b083990e1c8bc194bd805cbf6719d288c45e255acc67",
    "mix_rows": "c311d3674c56ad7b91c4b18f0aa534ee49913d0500314531f32d770c3409b713",
    "resize_and_initialize": "b6241b98fb110af6c2014c8e7f0afebb0aa79f9af2eec44d1f2c1fad5038b931",
    "attach_lora": "9efb3a692b01d4415cc65927416cd255bd85d38a347405f632b3fe17b2f14346",
    "make_projector": "68e312a75242cbe36654b417736c84a08f9281cbf6db5fc03390d51b09c668a6",
    "fit_normalization": "c80576d1b154774cd8a39335688042922f8273fdbec563c20bbb2fd9dc1d9833",
    "continuous_forward": "c6afa4f8a84ec5d69bdba5644903a6db2de2edea0815546d389ee33fc76ea082",
    "continuous_nll": "9d535cba80f6f4b02dc24d4c94cf7fb187e336a18734da032604e2e14b118f1d",
    "evaluate_continuous_type": "e559d68e1145e392be54dda323c50b4ed01324732225284e27c5913e026ec4c9"
  },
  "scope": "Single-seed same-position and same-projector comparison; not token-only versus continuous architecture equivalence",
  "generation_gate_passed": null,
  "generation_scope": "Not applicable: U-only performs no GPS decoding",
  "gate_passed": false
}
```
