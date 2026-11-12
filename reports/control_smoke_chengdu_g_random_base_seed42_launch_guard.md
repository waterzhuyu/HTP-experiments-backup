# 随机底座 smoke 启动被 clean-tree guard 拒绝

{
  "experiment_id": "control_smoke_chengdu_g_random_base_seed42_launch_guard",
  "status": "failed",
  "git_revision": "3b946b22cce50e6a10639e0c50a5205a7e4ca14e",
  "seed": 42,
  "optimizer_steps": 0,
  "gpu_hours": 0,
  "reason": "Working tree contained newly generated H4 reports. Clean-tree guard rejected launch before output creation/model initialization. No code/config changes or training occurred.",
  "command": "CUDA_VISIBLE_DEVICES=7 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false uv run python -m hierarchical_tokenizer.language_train --config configs/control_smoke_chengdu_g_random_base_seed42.json",
  "output": "artifacts/logs/control_smoke_chengdu_g_random_base_seed42_launch_guard.log",
  "next_action": "Commit H4 reports and this failed launch record; retry original configuration with fresh log."
}

以下为待执行的具体方法；本次全部尚未执行，结果/初始化/训练/评估字段均不适用（0步）。

# LLM贡献与pattern新词初始化附加对照（启动前）

按原方案附加对照，在两城健康road RQ绝对local6+aux1上，各做G-only与type U-only两项，均同1024样本/128步/seed42，G64、U256验证。对照为已经完成的预训练Qwen3+随机新词行的G-only/U-only。其它数据、模板、mask、LoRA r16、精度、CE、optimizer和GPS decoder完全沿用H2/H4文档。每次仅改变下面一个选项；不从之前adapter接续、不增加epoch/seed。看原始差值与取舍，不另设事后质量阈值，不把单seed差异称统计显著。

## A. 随机base，固定相同适应预算

`base_init=random, token_init=random`：读取同Qwen3-1.7B config，用torch seed42、AutoModelForCausalLM.from_config(dtype BF16,SDPA)初始化全部base参数；使用同28层hidden2048/attention16/kv8/head128等结构及tied input/output，**随后与预训练对照一样冻结base**。仅相同LoRA与新增词行训练128步。因此控制的是“相同LoRA快速适应预算下，预训练base是否有用”，不是全参数从零充分训练的Transformer。这个限制必须随结论给出，不能泛化为随机Transformer本质不行/LLM普遍有效。

原配置文件SHA、随机base初始化seed和所有named_parameters(name,dtype,shape,bytes)的SHA256在resize前记录；没有加载预训练weight文件，base manifest只作为配置来源清单。重新加载random-base adapter时必须以同config/runtime/seed重建并验证这个初始参数SHA，随后resize并加载adapter。所有新ID仍统一N(0,.02),seed1042，LoRA重新seed42；与预训练对照新增行/LoRA初始化完全相同，不把base RNG消耗混进后续初始化。无新可训模块、同城市总参数与可训参数相等。锁定环境torch2.12.1/transformers5.13.0/peft0.19.1；CPU初始化，BF16 base，FP32可训行/LoRA与optimizer。

## B. 只投影初始化pattern行，固定预训练base

`base_init=pretrained, token_init=code_projection`：先执行原统一new-row N(0,.02)seed1042，再仅覆盖480个RQ pattern行。普通词、全部road ID、duration和语法marker行保持随机初始化基线的逐元素值；不更换词表、序列长度或可训参数量。来源为同冻结tokenizer best.pt中的4个codebook weight，完整checkpoint SHA必须与corpus一致。

四个codebook C_l∈R^(K_l×64)，K_l=32/64/128/256。用独立CPUtorch.Generator seed21042采样一个共享P∈R^(64×2048)，P_ij~N(0,1)/sqrt(64)。每个book按行减去其向量均值：X_l=C_l−mean_rows(C_l)；E_l=X_l P；乘单个book级scale 0.02/sqrt(mean(E_l²))。不做逐行单位化。写到对应`<a_i>/<b_j>/<c_k>/<d_l>`的新input/output共享行，之后与其它新词行一起正常可训。projection本身只是初始化计算，不加入模型/optimizer；记录P seed/shape/SHA、每book scale和覆盖行数。退化RMS<1e−12直接失败，不静默随机回退。

此控制同时改变pattern行的相关结构和行范数分布，虽book总体RMS匹配0.02，不能把效果纯归因于“语义”而忽略norm变化。没有投影道路Node2Vec或duration，不声称所有新词都由连续向量初始化。共享P保持同一原code向量空间投影方向；各book单独center/scale改变跨层相对偏置/尺度，方法中明确记录。

## 评估与可复现

G：原8指标+PR Wasserstein+速度/最大stop/点数固定binsJS、有效率、token/延时，64条同索引同2048上限、同seed42采样；不给真实count/时间。U：256条类型macroF1/Acc/balanced Acc/majority，prompt严格不含type，约束下一数字token集合来自TRAIN。G与U分开报告，不以某一侧胜利替代另一侧失败。旧base ordinary numeric label embeddings在random模型里也随机，这是base预训练移除的一部分；新增行则完全匹配。

原始点、视图、local6单位、frozen CNN/causal context、RQ、支持与decoder定义见h2_generation_method；SFT损失与decode/metrics见h2_sft_method，U数据及同预算定义见h4_type_pilot_method。所有权重/特征/GPS只保存4090。

| 方法组成 | 预训练base+random new rows baseline | 本次A / 本次B | 是否变化 |
| --- | --- | --- | --- |
| 样本物理单元 | G trip→tokens 或 U tokens→type | 相同任务分别对照 | 否 |
| 视图构造与覆盖范围 | native整trip、同cache | 相同 | 否 |
| 输入特征与单位 | G条件白名单 / U白名单 | 相同，无标签泄露 | 否 |
| encoder/downsampling | frozen tokenizer+Qwen28层2048 | 相同结构；A base weights随机 | A权重变 |
| token 时间/空间支持 | road/RQ4/duration16 | 相同 | 否 |
| quantizer/codebook | 冻结checkpoint | 相同；B仅读码表初始化新行 | B初始化使用 |
| decoder 与输出时间锚点 | G token-only；U不decode | 完全相同 | 否 |
| 初始化与冻结模块 | pretrained frozen base+random new rows+LoRA | A随机base后冻结；B仅pattern投影，base仍预训练 | 是，分别单变量 |
| reconstruction/VQ loss | 不优化 | 不优化 | 否 |
| 新增 loss 与权重 | answer+EOS per-trip CE1 | 相同 | 否 |
| 训练数据与超参数 | 1024、128步、seed42 | 相同，不追加训练/可训参数 | 否 |
| 评估对齐与指标 | G64/U256固定探索集 | 相同，报告所有正负取舍 | 否 |
