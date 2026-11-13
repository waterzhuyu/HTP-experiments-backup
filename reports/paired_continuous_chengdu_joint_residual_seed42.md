# paired_continuous_chengdu_joint_residual_seed42

预设配对gate：未通过。类型macro-F1 0.428571→0.428571（+0.000pp）。

U仅要求F1严格改善；Joint同时要求生成错误E增幅≤3%和64条均有效。全指标保留，不事后改门槛。相对原token-only，两臂都增加131072参数并改变输入lookup；本配对控制这些变化。

```json
{
  "experiment_id": "continuous_chengdu_joint_residual_seed42",
  "baseline": "continuous_chengdu_joint_quantized_seed42",
  "city": "chengdu",
  "task": "joint",
  "run_revisions": {
    "quantized": "5b0ea676a4526c0dd2c38b669e97442418afb376",
    "residual": "5b0ea676a4526c0dd2c38b669e97442418afb376"
  },
  "analysis_git_revision": "ca1330a5ba7785a3751d54d879f03f273e88c84f",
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
    "quantized": 1.5940214902945193,
    "residual": 1.7086642159308465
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
  "generation_error_quantized": 0.24599358322294296,
  "generation_error_residual": 0.2507024883696446,
  "generation_error_relative_increase": 0.019142390159152953,
  "all64_valid": true,
  "generation_gate_passed": true,
  "generation_quantized": {
    "requested": 64,
    "successful": 64,
    "valid_rate": 1.0,
    "mean_generated_tokens": 163.46875,
    "mean_generation_seconds": 13.445815758575918,
    "elapsed_seconds": 864.1266514547169,
    "distribution_metrics": {
      "htp8": {
        "T_Dist": 0.0034918844606688154,
        "S_Dist": 0.01871902792955508,
        "Radius": 0.0012417669554669218,
        "G_Den": 0.7079145728277209,
        "G_Pat": 0.16606498194945848,
        "R_Den": 0.803032372646868,
        "R_Pat": 0.45901639344262296,
        "PR_Dist": 0.08052430730452323
      },
      "physical": {
        "speeds_js_fixed": 0.11322182748071458,
        "max_stop_js_fixed": 0.05121326663354278,
        "counts_js_fixed": 0.09570466758485022,
        "pr_wasserstein_m": 4.549075923541498,
        "pr_real_mean_m": 7.4318611318431165,
        "pr_generated_mean_m": 2.88278520830162,
        "mean_generated_points": 56.359375,
        "mean_real_points": 58.828125,
        "generated_speed_over_60mps_fraction": 0.027377928309342364,
        "generated_out_of_bounds_fraction": 0.0
      },
      "samples": 64,
      "metric_alignment": "Unaligned population distributions of generated GPS; HTP8 rounds generated GPS to six decimals, no reference point counts or timestamps used for decoding",
      "road_metric_caveat": "Generated opath at generated points, so EMPTY choices affect density; emitted complete route is given and grammar-enforced"
    },
    "point_count_clipped_blocks": 0,
    "fraction_out_of_range_mean": 0.011921753427559684,
    "failures": []
  },
  "generation_residual": {
    "requested": 64,
    "successful": 64,
    "valid_rate": 1.0,
    "mean_generated_tokens": 158.03125,
    "mean_generation_seconds": 12.600202065979829,
    "elapsed_seconds": 809.6996832434088,
    "distribution_metrics": {
      "htp8": {
        "T_Dist": 0.009066735781928207,
        "S_Dist": 0.022898787976035867,
        "Radius": 0.010865009418096334,
        "G_Den": 0.6964994213698362,
        "G_Pat": 0.18978102189781024,
        "R_Den": 0.7841886402498539,
        "R_Pat": 0.4193548387096775,
        "PR_Dist": 0.05261329600827429
      },
      "physical": {
        "speeds_js_fixed": 0.1225049339127207,
        "max_stop_js_fixed": 0.09052830556428057,
        "counts_js_fixed": 0.06733432500099176,
        "pr_wasserstein_m": 3.820803359592541,
        "pr_real_mean_m": 7.4318611318431165,
        "pr_generated_mean_m": 3.6110577722505757,
        "mean_generated_points": 53.859375,
        "mean_real_points": 58.828125,
        "generated_speed_over_60mps_fraction": 0.03015075376884422,
        "generated_out_of_bounds_fraction": 0.0
      },
      "samples": 64,
      "metric_alignment": "Unaligned population distributions of generated GPS; HTP8 rounds generated GPS to six decimals, no reference point counts or timestamps used for decoding",
      "road_metric_caveat": "Generated opath at generated points, so EMPTY choices affect density; emitted complete route is given and grammar-enforced"
    },
    "point_count_clipped_blocks": 0,
    "fraction_out_of_range_mean": 0.003281044206409467,
    "failures": []
  },
  "gate_passed": false
}
```
