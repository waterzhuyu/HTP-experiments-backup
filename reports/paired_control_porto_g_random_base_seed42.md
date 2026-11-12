# 初始化对照配对：control_porto_g_random_base_seed42

```json
{
  "analysis_git_revision": "510129cd033397a2593bd9bf50491be6160c2421",
  "experiment_id": "control_porto_g_random_base_seed42",
  "baseline": "sft_porto_road_seed42",
  "run_revisions": {
    "control": "5af7efe922c8e3f7d661e33e0cfcf32b2bd4d779",
    "baseline": "0088e0507002e0153dbc9146ee06898e9ead3f87"
  },
  "task": "g",
  "variant": "random_base",
  "answer_nll": {
    "control": 2.7062763377640002,
    "baseline": 1.1773531552046208
  },
  "interpretation": "Single-seed same LoRA/new-row adaptation budget; random base frozen, not full-parameter scratch training; no post-hoc quality gate",
  "shared_function_ast_hashes": {
    "resize_and_initialize": "b6241b98fb110af6c2014c8e7f0afebb0aa79f9af2eec44d1f2c1fad5038b931",
    "attach_lora": "9efb3a692b01d4415cc65927416cd255bd85d38a347405f632b3fe17b2f14346",
    "chat_prompt_ids": "929b2bcafd9b23c68e4d3bf8556c4c1c63ae8896691250fd4fd74bbeafa5d7f6",
    "generate": "4f7fd7fcaeb4c05a8fd7b083990e1c8bc194bd805cbf6719d288c45e255acc67",
    "nll": "c5322855d8b5bbd238e58fc1d41e069cc96e6d38fb13acdab52c82d141134332",
    "prepare_rows": "2bfd347e893826aab795b68f0961a424f531be095b9679ac7d24db8bd0ed07d9"
  },
  "generation_error_control": 0.19597256801228313,
  "generation_error_baseline": 0.21522588585892183,
  "generation_error_relative_increase": -0.08945632989174467,
  "htp8_control": {
    "T_Dist": 0.008044197412017277,
    "S_Dist": 0.018505289035603747,
    "Radius": 0.013971136165040525,
    "G_Den": 0.7931850222540158,
    "G_Pat": 0.3076923076923077,
    "R_Den": 0.8071813812356946,
    "R_Pat": 0.5974025974025975,
    "PR_Dist": 0.03272123007021914
  },
  "htp8_baseline": {
    "T_Dist": 0.001464967027614335,
    "S_Dist": 0.04811808639775036,
    "Radius": 0.01167934369912008,
    "G_Den": 0.799972764316759,
    "G_Pat": 0.3904382470119522,
    "R_Den": 0.75756354184132,
    "R_Pat": 0.42914979757085026,
    "PR_Dist": 0.03766904048777121
  },
  "physical_control": {
    "speeds_js_fixed": 0.035451144845060366,
    "max_stop_js_fixed": 0.031425168399786416,
    "counts_js_fixed": 0.049551791426644884,
    "pr_wasserstein_m": 3.666642056051484,
    "pr_real_mean_m": 5.450653932306899,
    "pr_generated_mean_m": 1.7840121842867358,
    "mean_generated_points": 33.359375,
    "mean_real_points": 41.203125,
    "generated_speed_over_60mps_fraction": 0.0028971511347175277,
    "generated_out_of_bounds_fraction": 0.0
  },
  "physical_baseline": {
    "speeds_js_fixed": 0.08308570348997205,
    "max_stop_js_fixed": 0.14620728903909463,
    "counts_js_fixed": 0.03769831525197037,
    "pr_wasserstein_m": 3.6781611806221863,
    "pr_real_mean_m": 5.450653932306899,
    "pr_generated_mean_m": 1.7724976205200482,
    "mean_generated_points": 43.859375,
    "mean_real_points": 41.203125,
    "generated_speed_over_60mps_fraction": 0.006562158220925993,
    "generated_out_of_bounds_fraction": 0.0
  },
  "tokens_control": 198.578125,
  "tokens_baseline": 197.828125,
  "seconds_control": 12.838049548707204,
  "seconds_baseline": 12.89478569442872
}
```

所有原始指标与完整方法见同名run报告；没有事后质量gate。原baseline、task、trip总体、配置、128步与参数数已逐项核对。随机base控制仅为相同冻结底座LoRA适应预算，不代表充分训练的随机Transformer；投影只覆盖480个pattern新词行。
