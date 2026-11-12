# 初始化对照配对：control_chengdu_g_random_base_seed42

```json
{
  "analysis_git_revision": "3870f1ec9e1fe324d690bf009c89077d8b1c13d1",
  "experiment_id": "control_chengdu_g_random_base_seed42",
  "baseline": "sft_chengdu_road_seed42",
  "run_revisions": {
    "control": "346575441b77cde5b1278132880db04d38be260d",
    "baseline": "0088e0507002e0153dbc9146ee06898e9ead3f87"
  },
  "task": "g",
  "variant": "random_base",
  "answer_nll": {
    "control": 3.275168092674689,
    "baseline": 1.409943316376054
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
  "generation_error_control": 0.2540346290891937,
  "generation_error_baseline": 0.24954627363747467,
  "generation_error_relative_increase": 0.017986064813932886,
  "htp8_control": {
    "T_Dist": 0.00904815066871389,
    "S_Dist": 0.022590977249899544,
    "Radius": 0.02470351405044753,
    "G_Den": 0.6868665533616379,
    "G_Pat": 0.2058823529411765,
    "R_Den": 0.8018592080411838,
    "R_Pat": 0.3904382470119522,
    "PR_Dist": 0.06098075210043924
  },
  "htp8_baseline": {
    "T_Dist": 0.00272277768808522,
    "S_Dist": 0.0206001270978216,
    "Radius": 0.001551595568216236,
    "G_Den": 0.7074974647198354,
    "G_Pat": 0.2058823529411765,
    "R_Den": 0.7856165335340124,
    "R_Pat": 0.42914979757085026,
    "PR_Dist": 0.09964183751154887
  },
  "physical_control": {
    "speeds_js_fixed": 0.1232520619831135,
    "max_stop_js_fixed": 0.07128665085222599,
    "counts_js_fixed": 0.056709408221085514,
    "pr_wasserstein_m": 3.7866727730366256,
    "pr_real_mean_m": 7.4318611318431165,
    "pr_generated_mean_m": 3.6451883588064913,
    "mean_generated_points": 53.140625,
    "mean_real_points": 58.828125,
    "generated_speed_over_60mps_fraction": 0.03086604734791729,
    "generated_out_of_bounds_fraction": 0.0
  },
  "physical_baseline": {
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
  "tokens_control": 160.40625,
  "tokens_baseline": 156.34375,
  "seconds_control": 12.178161562216701,
  "seconds_baseline": 12.061523435811978
}
```

所有原始指标与完整方法见同名run报告；没有事后质量gate。原baseline、task、trip总体、配置、128步与参数数已逐项核对。随机base控制仅为相同冻结底座LoRA适应预算，不代表充分训练的随机Transformer；投影只覆盖480个pattern新词行。
